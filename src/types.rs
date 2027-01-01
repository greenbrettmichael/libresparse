//! Core GPU-resident containers: [`DeviceVec`], [`DeviceScalar`], 32-bit [`CsrMatrix`], and
//! 64-bit [`CsrMatrix64`], together with in-place CSR utility kernels.
//!
//! ## Choosing Between [`CsrMatrix`] and [`CsrMatrix64`]
//! - [`CsrMatrix`] stores 0-based `i32` row pointers and column indices (4 bytes per index),
//!   minimizing memory bandwidth for matrices with up to `i32::MAX` (`2,147,483,647`) rows,
//!   columns, and non-zeros.
//! - [`CsrMatrix64`] stores 0-based `i64` row pointers and column indices (8 bytes per index),
//!   enabling giant graphs and finite-element meshes exceeding `2³¹ − 1` non-zeros or dimensions
//!   on 64-bit GPU backends while remaining portable to WebGPU/WGSL via split-`u32` buffer views.
//!
//! Both CSR containers maintain a 64-bit structural fingerprint (`pattern_id`) preserved across
//! numeric value updates (`update_values`, `update_values_device`) and precision casts
//! ([`csr_cast_values`]), allowing symbolic factorizations and SpGEMM/transpose plans to be
//! safely reused across repeated numeric refactorizations.
//!
//! # References
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM, §3.4
//!   (Compressed Sparse Row storage format).

use core::marker::PhantomData;
use core::mem::size_of;
use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::OnceLock;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::descriptors::Uplo;
use crate::error::{LibreSparseError, Result};

/// Standard 1D workgroup size (power of two, valid on CUDA, Vulkan/WGPU, Metal, and CPU).
pub(crate) const WORKGROUP_SIZE: u32 = 256;

/// Maximum 1D grid dimension per launch, safely below the WebGPU/Vulkan limit of 65,535.
pub(crate) const MAX_GRID_BLOCKS: u32 = 32_768;

const DEVICE_PATTERN_BIT: u64 = 1u64 << 63;

static NEXT_PATTERN_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn next_pattern_id() -> u64 {
    DEVICE_PATTERN_BIT | NEXT_PATTERN_ID.fetch_add(1, AtomicOrdering::Relaxed)
}

/// Deterministic 63-bit content fingerprint (top bit 0) for a host-validated CSR sparsity pattern.
///
/// Two `CsrMatrix` instances uploaded from host with identical `(nrows, ncols, row_ptr, col_ind)`
/// share the same `pattern_id`, allowing reuse of cached plans/factorizations across fresh uploads
/// while rejecting mismatched sparsity patterns.
#[inline]
pub(crate) fn hash_csr_pattern(
    nrows: usize,
    ncols: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
) -> u64 {
    // FNV-1a 64-bit over dimensions + row_ptr + col_ind, finalized with SplitMix64 avalanche.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |acc: &mut u64, val: u64| {
        *acc ^= val;
        *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, nrows as u64);
    mix(&mut h, ncols as u64);
    mix(&mut h, col_ind.len() as u64);
    for &rp in row_ptr {
        mix(&mut h, rp as u32 as u64);
    }
    for &ci in col_ind {
        mix(&mut h, ci as u32 as u64);
    }
    // SplitMix64 finalizer for strong bit avalanche across single-entry changes.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    let id = h & !DEVICE_PATTERN_BIT;
    if id == 0 { 1 } else { id }
}

/// Choose the widest 128-bit-aligned CubeCL vectorization factor that evenly divides `n`.
#[inline]
pub(crate) fn best_vector_size<T>(n: usize) -> VectorSize {
    let elem = size_of::<T>();
    if elem <= 4 && n.is_multiple_of(4) {
        4
    } else if elem <= 8 && n.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Returns the uniform hardware plane (warp/subgroup) width when the client supports
/// plane-wide operations and `WORKGROUP_SIZE / plane_dim <= plane_dim` (enabling a
/// single-barrier two-plane block reduction).
#[inline]
pub(crate) fn plane_reduction_dim(client: &Client) -> Option<u32> {
    if !client
        .features()
        .plane
        .contains(cubecl::features::Plane::Ops)
    {
        return None;
    }
    let hw = &client.properties().hardware;
    let p = hw.plane_size_min;
    if p > 1
        && p == hw.plane_size_max
        && p.is_power_of_two()
        && WORKGROUP_SIZE.is_multiple_of(p)
        && (WORKGROUP_SIZE / p) <= p
    {
        Some(p)
    } else {
        None
    }
}

/// Returns `true` when the client supports subgroup (`Plane::Ops`) XOR butterfly reductions
/// across a fixed power-of-two sub-group width `group_size` (e.g., 4, 8, or 16 lanes).
///
/// Unlike [`plane_reduction_dim`], this safely succeeds on backends with variable subgroup widths
/// (such as AMD Mesa RADV with `32..=64` or Intel ANV with `8..=32`) whenever
/// `group_size <= hw.plane_size_min`.
#[inline]
pub(crate) fn supports_subplane_xor(client: &Client, group_size: u32) -> bool {
    if !client
        .features()
        .plane
        .contains(cubecl::features::Plane::Ops)
    {
        return false;
    }
    let hw = &client.properties().hardware;
    let p_min = hw.plane_size_min;
    group_size.is_power_of_two()
        && p_min >= group_size
        && p_min.is_power_of_two()
        && hw.plane_size_max.is_power_of_two()
}

/// Largest power-of-two 1D workgroup size supported by the device up to 1024 threads
/// (`1024` on CUDA / Vulkan SPIR-V, `256` on WebGPU/WGSL).
#[inline]
pub(crate) fn max_fused_workgroup_size(client: &Client) -> u32 {
    let hw = &client.properties().hardware;
    let limit = hw.max_units_per_cube.min(hw.max_cube_dim.0).min(1024);
    if limit >= 1024 {
        1024
    } else if limit >= 512 {
        512
    } else {
        WORKGROUP_SIZE
    }
}

/// Compute a 1D `(CubeCount, CubeDim)` suitable for grid-stride kernels over `n` items.
#[inline]
pub(crate) fn launch_config_1d(n: usize) -> (CubeCount, CubeDim) {
    let blocks = (n as u64)
        .div_ceil(WORKGROUP_SIZE as u64)
        .clamp(1, MAX_GRID_BLOCKS as u64) as u32;
    (
        CubeCount::Static(blocks, 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
    )
}

#[cube(launch_unchecked)]
fn fill_kernel<T: Numeric + CubeElement, N: Size>(
    out: &mut [Vector<T, N>],
    value: InputScalar,
    n_vecs: u32,
) {
    let value = value.get::<T>();
    let v = Vector::<T, N>::new(value);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        out[i] = v;
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn copy_kernel<T: Numeric + CubeElement, N: Size>(
    src: &[Vector<T, N>],
    dst: &mut [Vector<T, N>],
    n_vecs: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        dst[i] = src[i];
        i += stride;
    }
}

/// Zero-fill `n_bytes` (must be a multiple of 4) using a pure `u32` GPU kernel so non-FP64
/// devices never compile an `f64` shader for container zero-initialization.
pub(crate) fn fill_zeros_raw(client: &Client, handle: &Handle, n_bytes: usize) {
    let n_u32 = n_bytes / 4;
    if n_u32 == 0 {
        return;
    }
    let vec_size = best_vector_size::<u32>(n_u32);
    let n_vecs = n_u32 / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        fill_kernel::launch_unchecked::<u32>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            BufferArg::from_raw_parts(handle.clone(), n_u32),
            InputScalar::new(0u32, u32::elem_type_native()),
            n_vecs as u32,
        );
    }
}

/// Copy `n_bytes` (must be a multiple of 4) between device buffers using a pure `u32` GPU kernel.
pub(crate) fn copy_bytes_raw(client: &Client, src: &Handle, dst: &Handle, n_bytes: usize) {
    let n_u32 = n_bytes / 4;
    if n_u32 == 0 {
        return;
    }
    let vec_size = best_vector_size::<u32>(n_u32);
    let n_vecs = n_u32 / vec_size;
    let (cube_count, cube_dim) = launch_config_1d(n_vecs);
    unsafe {
        copy_kernel::launch_unchecked::<u32>(
            client,
            cube_count,
            cube_dim,
            vec_size,
            BufferArg::from_raw_parts(src.clone(), n_u32),
            BufferArg::from_raw_parts(dst.clone(), n_u32),
            n_vecs as u32,
        );
    }
}

#[cube(launch_unchecked)]
fn extract_diag_kernel<F: Float>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    diag: &mut [F],
    nrows: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows as usize;
    while row < limit {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let target = row as i32;
        let mut acc = F::new(0.0_f32);
        let mut idx = start;
        while idx < end {
            if col_ind[idx] == target {
                acc += values[idx];
            }
            idx += 1;
        }
        diag[row] = acc;
        row += stride;
    }
}

/// Contiguous 1D vector of elements of type `T` residing in GPU device memory.
///
/// Commonly used for linear-system right-hand sides `b`, solution vectors `x`, Krylov
/// residuals and search directions, diagonal preconditioner scalings, and GPU-resident index
/// arrays (`DeviceVec<R, i32>` / `DeviceVec<R, u32>`).
///
/// Empty vectors (`len == 0`) allocate a minimal 1-element backing handle internally so
/// WebGPU/WGSL backends never encounter zero-byte buffer bindings.
pub struct DeviceVec<T> {
    handle: Handle,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> DeviceVec<T> {
    /// Returns the logical number of elements in this device vector.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DeviceVec`].
    ///
    /// # Returns
    /// Element count `len`.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this device vector contains zero elements (`self.len() == 0`).
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DeviceVec`].
    ///
    /// # Returns
    /// `true` if empty, `false` otherwise.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Underlying CubeCL buffer handle.
    #[inline]
    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Wrap an existing CubeCL buffer handle of length `len` as a `DeviceVec`.
    #[inline]
    pub(crate) fn from_handle_len(handle: Handle, len: usize) -> Self {
        Self {
            handle,
            len,
            _marker: PhantomData,
        }
    }

    /// Constructs a CubeCL [`BufferArg`] referencing this vector's backing device buffer.
    ///
    /// Commonly used as an escape hatch when launching custom `#[cube]` GPU kernels via
    /// `crate::low_level::cubecl` directly on a `libresparse` vector without copying data.
    ///
    /// # Parameters
    /// - `self`: Reference to this [`DeviceVec`].
    ///
    /// # Returns
    /// A CubeCL [`BufferArg`] with length `self.len().max(1)`.
    #[inline]
    pub fn as_array_arg(&self) -> BufferArg {
        // SAFETY: `self.handle` was allocated with at least `self.len.max(1)` elements of `T`.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len.max(1)) }
    }

    /// Alias for [`Self::as_array_arg`], matching `RawBuf::as_arg`.
    #[inline]
    pub(crate) fn as_arg(&self) -> BufferArg {
        self.as_array_arg()
    }

    /// Wrap an existing device handle as a `DeviceVec` of length `len` (zero allocation).
    #[inline]
    pub(crate) fn from_handle(handle: Handle, len: usize) -> Self {
        Self {
            handle,
            len,
            _marker: PhantomData,
        }
    }
}

impl<T: CubePrimitive + CubeElement> DeviceVec<T> {
    /// Allocates a [`DeviceVec`] on the GPU initialized by uploading a contiguous host slice.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and upload device memory.
    /// - `data`: Host slice of elements to upload (may be empty).
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `data.len()` residing in device memory.
    pub fn from_slice(client: &Client, data: &[T]) -> Self {
        let handle = if data.is_empty() {
            // Allocate a minimal 1-element buffer so backends like WGPU never receive 0-byte buffers.
            client.empty(size_of::<T>())
        } else {
            client.create_from_slice(T::as_bytes(data))
        };
        Self {
            handle,
            len: data.len(),
            _marker: PhantomData,
        }
    }

    /// Allocates an uninitialized [`DeviceVec`] of length `len` in device memory.
    ///
    /// Useful for output buffers that will be immediately overwritten by a GPU kernel without
    /// paying for a redundant zero-fill pass.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate device memory.
    /// - `len`: Number of elements to reserve.
    ///
    /// # Returns
    /// An uninitialized [`DeviceVec`] of length `len` in device memory.
    pub fn uninit(client: &Client, len: usize) -> Self {
        let alloc_elems = len.max(1);
        let handle = client.empty(alloc_elems * size_of::<T>());
        Self {
            handle,
            len,
            _marker: PhantomData,
        }
    }

    /// Overwrites this [`DeviceVec`] in-place from a host slice of identical length.
    ///
    /// Validates `data.len() == self.len()` and recycles the previous device allocation into
    /// CubeCL's memory pool.
    ///
    /// # Parameters
    /// - `self`: Target [`DeviceVec`] to overwrite.
    /// - `client`: CubeCL [`Client`] used to upload the replacement slice.
    /// - `data`: Host slice of length `self.len()`.
    ///
    /// # Returns
    /// `Ok(())` after uploading the new contents.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `data.len() != self.len()`.
    pub fn write_slice(&mut self, client: &Client, data: &[T]) -> Result<()> {
        if data.len() != self.len {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DeviceVec::write_slice",
                expected: self.len,
                actual: data.len(),
            });
        }
        if !data.is_empty() {
            self.handle = client.create_from_slice(T::as_bytes(data));
        }
        Ok(())
    }

    /// Consume the vector and return its underlying CubeCL buffer handle (zero-copy conversion).
    #[inline]
    pub(crate) fn into_handle(self) -> Handle {
        self.handle
    }

    /// Copies the device vector contents back to host memory as a `Vec<T>`.
    ///
    /// Synchronizes the device stream as needed to complete the read-back.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`DeviceVec`] to download.
    /// - `client`: CubeCL [`Client`] used to read device memory.
    ///
    /// # Returns
    /// A host `Vec<T>` containing `self.len()` elements.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if the backend read-back fails or returns
    /// fewer elements than `self.len()`.
    pub fn to_vec(&self, client: &Client) -> Result<Vec<T>> {
        if self.len == 0 {
            return Ok(Vec::new());
        }
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = T::from_bytes(&bytes);
        if slice.len() < self.len {
            return Err(LibreSparseError::DeviceError(format!(
                "short read: expected {} elements, got {}",
                self.len,
                slice.len()
            )));
        }
        Ok(slice[..self.len].to_vec())
    }
}

impl<T: Numeric + CubeElement> DeviceVec<T> {
    /// Allocates a [`DeviceVec`] of length `len` filled with `value` directly on the GPU.
    ///
    /// Uses 128-bit vectorized stores when `len` is suitably aligned, with zero host-to-device
    /// array transfer.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and launch the fill kernel.
    /// - `len`: Number of elements to allocate.
    /// - `value`: Constant fill value written to every element.
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `len` filled with `value`.
    pub fn fill(client: &Client, len: usize, value: T) -> Self {
        if len > 0 && !crate::context::client_supports_float::<T>(client) {
            let host = vec![value; len];
            return Self::from_slice(client, &host);
        }
        let vec = Self::uninit(client, len);
        if len > 0 {
            let vec_size = best_vector_size::<T>(len);
            let n_vecs = len / vec_size;
            let (cube_count, cube_dim) = launch_config_1d(n_vecs);
            unsafe {
                fill_kernel::launch_unchecked::<T>(
                    client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    vec.as_array_arg(),
                    InputScalar::new(value, T::elem_type_native()),
                    n_vecs as u32,
                );
            }
        }
        vec
    }

    /// Allocates a zero-initialized [`DeviceVec`] of length `len` directly on the GPU.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and zero-fill the buffer.
    /// - `len`: Number of elements to allocate.
    ///
    /// # Returns
    /// A zero-initialized [`DeviceVec`] of length `len`.
    pub fn zeros(client: &Client, len: usize) -> Self {
        if len > 0 && !crate::context::client_supports_float::<T>(client) {
            let vec = Self::uninit(client, len);
            fill_zeros_raw(client, &vec.handle, len * size_of::<T>());
            return vec;
        }
        Self::fill(client, len, T::from_int(0))
    }

    /// Zero all elements of this device vector in-place without reallocating.
    pub(crate) fn fill_zero(&mut self, client: &Client) {
        if self.len > 0 {
            if !crate::context::client_supports_float::<T>(client) {
                fill_zeros_raw(client, &self.handle, self.len * size_of::<T>());
                return;
            }
            let vec_size = best_vector_size::<T>(self.len);
            let n_vecs = self.len / vec_size;
            let (cube_count, cube_dim) = launch_config_1d(n_vecs);
            unsafe {
                fill_kernel::launch_unchecked::<T>(
                    client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    self.as_array_arg(),
                    InputScalar::new(T::from_int(0), T::elem_type_native()),
                    n_vecs as u32,
                );
            }
        }
    }

    /// Copies all elements from `src` into `self` entirely on the GPU without host
    /// synchronization.
    ///
    /// # Parameters
    /// - `self`: Destination [`DeviceVec`] in device memory.
    /// - `client`: CubeCL [`Client`] used to enqueue the device copy kernel.
    /// - `src`: Source [`DeviceVec`] of identical length in device memory.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the device-to-device copy (no-op if `len == 0`).
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `self.len() != src.len()`.
    pub fn copy_from(&mut self, client: &Client, src: &Self) -> Result<()> {
        if self.len != src.len {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DeviceVec::copy_from",
                expected: self.len,
                actual: src.len,
            });
        }
        if self.len == 0 {
            return Ok(());
        }
        if !crate::context::client_supports_float::<T>(client) {
            copy_bytes_raw(client, &src.handle, &self.handle, self.len * size_of::<T>());
            return Ok(());
        }
        let vec_size = best_vector_size::<T>(self.len);
        let n_vecs = self.len / vec_size;
        let (cube_count, cube_dim) = launch_config_1d(n_vecs);
        unsafe {
            copy_kernel::launch_unchecked::<T>(
                client,
                cube_count,
                cube_dim,
                vec_size,
                src.as_array_arg(),
                self.as_array_arg(),
                n_vecs as u32,
            );
        }
        Ok(())
    }

    /// Allocates a fresh independent device copy of `self` entirely on the GPU without host
    /// synchronization.
    ///
    /// # Parameters
    /// - `self`: Source [`DeviceVec`] to duplicate on device.
    /// - `client`: CubeCL [`Client`] used to allocate and copy the buffer.
    ///
    /// # Returns
    /// A newly allocated [`DeviceVec`] containing a copy of `self`'s elements.
    pub fn clone_device(&self, client: &Client) -> Self {
        let out = Self::uninit(client, self.len);
        if self.len > 0 {
            if !crate::context::client_supports_float::<T>(client) {
                copy_bytes_raw(client, &self.handle, &out.handle, self.len * size_of::<T>());
                return out;
            }
            let vec_size = best_vector_size::<T>(self.len);
            let n_vecs = self.len / vec_size;
            let (cube_count, cube_dim) = launch_config_1d(n_vecs);
            unsafe {
                copy_kernel::launch_unchecked::<T>(
                    client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    self.as_array_arg(),
                    out.as_array_arg(),
                    n_vecs as u32,
                );
            }
        }
        out
    }
}

/// Single floating-point scalar value residing in GPU device memory.
///
/// Commonly used to keep BLAS-1 reduction outputs (`dot_into`, `nrm2_into`, `inf_norm_into`)
/// and Krylov solver step sizes (`α`, `β`, `ρ`) resident on the GPU across iterations,
/// eliminating host-device synchronization stalls in inner loops (`axpy_device`, `scal_device`,
/// `PcgSolver`, `BiCgStabSolver`).
pub struct DeviceScalar<F: Float> {
    handle: Handle,
    _marker: PhantomData<F>,
}

impl<F: Float> DeviceScalar<F> {
    /// Underlying CubeCL buffer handle (length 1).
    #[inline]
    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Construct a CubeCL [`ArrayArg`] of length 1 referencing this device scalar.
    #[inline]
    pub(crate) fn as_array_arg(&self) -> BufferArg {
        // SAFETY: `self.handle` was allocated with exactly 1 element of `F`.
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), 1) }
    }
}

impl<F: Float + CubeElement> DeviceScalar<F> {
    /// Allocates a [`DeviceScalar`] initialized by uploading `value` from the host.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and upload the scalar.
    /// - `value`: Initial floating-point value.
    ///
    /// # Returns
    /// A [`DeviceScalar`] containing `value` in device memory.
    pub fn from_value(client: &Client, value: F) -> Self {
        let handle = client.create_from_slice(F::as_bytes(&[value]));
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    /// Allocates a [`DeviceScalar`] initialized to `0.0`.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate the scalar.
    ///
    /// # Returns
    /// A [`DeviceScalar`] initialized to `0.0`.
    pub fn zero(client: &Client) -> Self {
        Self::from_value(client, F::new(0.0))
    }

    /// Allocates an uninitialized [`DeviceScalar`] in device memory.
    ///
    /// Useful as an output slot for `dot_into`, `nrm2_into`, or `inf_norm_into`.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate device memory.
    ///
    /// # Returns
    /// An uninitialized [`DeviceScalar`] in device memory.
    pub fn uninit(client: &Client) -> Self {
        let handle = client.empty(size_of::<F>());
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    /// Overwrites this [`DeviceScalar`] by uploading a new host value.
    ///
    /// # Parameters
    /// - `self`: Target [`DeviceScalar`].
    /// - `client`: CubeCL [`Client`] used to upload the replacement scalar.
    /// - `value`: New scalar value.
    pub fn write_value(&mut self, client: &Client, value: F) {
        self.handle = client.create_from_slice(F::as_bytes(&[value]));
    }

    /// Downloads the scalar value from device memory back to the host.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`DeviceScalar`] to read.
    /// - `client`: CubeCL [`Client`] used to read device memory.
    ///
    /// # Returns
    /// The scalar value `F` on the host.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if the backend read-back fails or returns
    /// insufficient bytes.
    pub fn to_host(&self, client: &Client) -> Result<F> {
        crate::context::require_float_support::<F>(client, "to_host")?;
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = F::from_bytes(&bytes);
        slice
            .first()
            .copied()
            .ok_or_else(|| LibreSparseError::DeviceError("short scalar read".to_string()))
    }

    /// Overwrites this [`DeviceScalar`] in-place with `value` via a 1-thread GPU kernel
    /// without reallocating the underlying handle.
    ///
    /// # Parameters
    /// - `self`: Target [`DeviceScalar`].
    /// - `client`: CubeCL [`Client`] used to enqueue the device write.
    /// - `value`: Scalar value to store on device.
    pub fn set(&mut self, client: &Client, value: F) {
        if !crate::context::client_supports_float::<F>(client) {
            self.handle = client.create_from_slice(F::as_bytes(&[value]));
            return;
        }
        unsafe {
            fill_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                1,
                self.as_array_arg(),
                InputScalar::new(value, F::elem_type_native()),
                1u32,
            );
        }
    }

    /// Copies the value from `src` into `self` entirely on the GPU without host synchronization.
    ///
    /// # Parameters
    /// - `self`: Destination [`DeviceScalar`].
    /// - `client`: CubeCL [`Client`] used to enqueue the 1-element device copy.
    /// - `src`: Source [`DeviceScalar`].
    pub fn copy_from(&mut self, client: &Client, src: &Self) {
        if !crate::context::client_supports_float::<F>(client) {
            copy_bytes_raw(client, &src.handle, &self.handle, size_of::<F>());
            return;
        }
        unsafe {
            copy_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                1,
                src.as_array_arg(),
                self.as_array_arg(),
                1u32,
            );
        }
    }

    /// Allocates a fresh device copy of this [`DeviceScalar`] entirely on the GPU without host
    /// synchronization.
    ///
    /// # Parameters
    /// - `self`: Source [`DeviceScalar`].
    /// - `client`: CubeCL [`Client`] used to allocate and copy the scalar.
    ///
    /// # Returns
    /// A newly allocated [`DeviceScalar`] holding a copy of `self`.
    pub fn clone_device(&self, client: &Client) -> Self {
        let mut out = Self::uninit(client);
        out.copy_from(client, self);
        out
    }
}

/// Sparse matrix in 0-based Compressed Sparse Row (CSR) format residing in GPU device memory.
///
/// Represents an `nrows × ncols` matrix with `nnz` stored entries using three device buffers:
/// - `row_ptr` (`i32`, length `nrows + 1`): non-decreasing row offsets with `row_ptr[0] == 0`
///   and `row_ptr[nrows] == nnz`; row `i` occupies index range `row_ptr[i]..row_ptr[i + 1]`.
/// - `col_ind` (`i32`, length `nnz`): 0-based column indices in `0..ncols`.
/// - `values` (`F`, length `nnz`): corresponding floating-point matrix entries.
///
/// Commonly used across all sparse linear algebra operations in `libresparse` (SpMV, SpMM,
/// SpGEMM, triangular solves, incomplete-factorization and AMG preconditioners, iterative Krylov
/// solvers, and sparse direct solvers). Each matrix carries a structural [`Self::pattern_id`]
/// fingerprint that is preserved across numeric-only updates ([`Self::update_values`],
/// [`Self::update_values_device`], [`csr_cast_values`]) so symbolic analyses can be reused.
///
/// For matrices with more than `i32::MAX` rows, columns, or non-zeros, use [`CsrMatrix64`].
///
/// # References
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003, Chapter 3
///   (Compressed Sparse Row storage format).
pub struct CsrMatrix<F: Float> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    pattern_id: u64,
    is_sorted: bool,
    row_ptr: Handle,
    col_ind: Handle,
    values: Handle,
    transpose_plan: OnceLock<Box<crate::spmm::CsrTransposePlan>>,
    _marker: PhantomData<F>,
}

impl<F: Float> CsrMatrix<F> {
    /// Returns the number of rows in the matrix.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix`].
    ///
    /// # Returns
    /// Row count (`nrows`).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns in the matrix.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix`].
    ///
    /// # Returns
    /// Column count (`ncols`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the number of stored non-zero entries (`nnz`).
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix`].
    ///
    /// # Returns
    /// Stored non-zero count (`nnz == row_ptr[nrows]`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Returns the structural sparsity-pattern fingerprint (`u64`) of this matrix.
    ///
    /// Preserved across numeric-only value updates ([`Self::update_values`],
    /// [`Self::update_values_device`], [`Self::clone_device`], and [`csr_cast_values`]) so
    /// sparse direct solvers and preconditioners can verify pattern compatibility and skip
    /// repeated symbolic analysis.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix`].
    ///
    /// # Returns
    /// Non-zero 64-bit pattern identifier.
    #[inline]
    pub fn pattern_id(&self) -> u64 {
        self.pattern_id
    }

    /// Returns `true` if every row's column indices are strictly ascending (sorted and
    /// duplicate-free).
    ///
    /// Some sparse kernels and direct factorizations require or benefit from sorted CSR rows;
    /// unsorted matrices can be canonicalized on the GPU via `CsrMatrix::sort_indices`.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix`].
    ///
    /// # Returns
    /// `true` if all rows have strictly increasing column indices, `false` otherwise.
    #[inline]
    pub fn is_sorted(&self) -> bool {
        self.is_sorted
    }

    /// Device handle for `row_ptr` (`i32`, length `nrows + 1`).
    #[inline]
    pub(crate) fn row_ptr_handle(&self) -> &Handle {
        &self.row_ptr
    }

    /// Device handle for `col_ind` (`i32`, length `nnz`).
    #[inline]
    pub(crate) fn col_ind_handle(&self) -> &Handle {
        &self.col_ind
    }

    /// Device handle for `values` (`F`, length `nnz`).
    #[inline]
    pub(crate) fn values_handle(&self) -> &Handle {
        &self.values
    }

    #[inline]
    pub(crate) fn row_ptr_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.row_ptr.clone(), self.nrows + 1) }
    }

    #[inline]
    pub(crate) fn col_ind_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.col_ind.clone(), self.nnz.max(1)) }
    }

    #[inline]
    pub(crate) fn values_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.values.clone(), self.nnz.max(1)) }
    }

    /// Construct a `CsrMatrix` directly from validated device handles (used by GPU CSR assembly).
    #[inline]
    pub(crate) fn from_raw_parts_unchecked(
        nrows: usize,
        ncols: usize,
        nnz: usize,
        row_ptr: Handle,
        col_ind: Handle,
        values: Handle,
    ) -> Self {
        Self {
            nrows,
            ncols,
            nnz,
            pattern_id: next_pattern_id(),
            is_sorted: true,
            row_ptr,
            col_ind,
            values,
            transpose_plan: OnceLock::new(),
            _marker: PhantomData,
        }
    }

    /// Construct a `CsrMatrix` inheriting an existing `pattern_id` and `is_sorted` flag
    /// (used by [`csr_cast_values`]).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw_parts_with_meta(
        nrows: usize,
        ncols: usize,
        nnz: usize,
        pattern_id: u64,
        is_sorted: bool,
        row_ptr: Handle,
        col_ind: Handle,
        values: Handle,
    ) -> Self {
        Self {
            nrows,
            ncols,
            nnz,
            pattern_id,
            is_sorted,
            row_ptr,
            col_ind,
            values,
            transpose_plan: OnceLock::new(),
            _marker: PhantomData,
        }
    }

    /// Copies only the sparsity pattern `(row_ptr, col_ind)` from device memory back to the host
    /// without transferring numeric `values`.
    ///
    /// Useful for host-side symbolic analysis, fill-reducing ordering (AMD/METIS/RCM), or
    /// graph inspection when numeric values are not needed.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`CsrMatrix`].
    /// - `client`: CubeCL [`Client`] used to read device buffers.
    ///
    /// # Returns
    /// A tuple `(row_ptr, col_ind)` of host `Vec<i32>` arrays with lengths `nrows + 1` and `nnz`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading either device buffer fails.
    pub fn pattern_to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<i32>)> {
        crate::context::require_float_support::<F>(client, "pattern_to_host")?;
        let rp_bytes = client
            .read_one(self.row_ptr.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let row_ptr = i32::from_bytes(&rp_bytes)[..self.nrows + 1].to_vec();
        if self.nnz == 0 {
            return Ok((row_ptr, Vec::new()));
        }
        let ci_bytes = client
            .read_one(self.col_ind.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let col_ind = i32::from_bytes(&ci_bytes)[..self.nnz].to_vec();
        Ok((row_ptr, col_ind))
    }
}

impl<F: Float + CubeElement> CsrMatrix<F> {
    /// Validates 0-based CSR arrays on the host and uploads them to GPU device memory.
    ///
    /// Computes the deterministic structural [`Self::pattern_id`] hash and detects whether every
    /// row's column indices are strictly ascending ([`Self::is_sorted`]).
    ///
    /// # Validation rules
    /// - `row_ptr.len() == nrows + 1`
    /// - `row_ptr[0] == 0`
    /// - `row_ptr` is monotonically non-decreasing
    /// - `row_ptr[nrows] as usize == col_ind.len() == values.len()`
    /// - every `col_ind[k]` satisfies `0 <= col_ind[k] < ncols`
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and upload device buffers.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: Host 0-based CSR row pointer slice of length `nrows + 1`.
    /// - `col_ind`: Host 0-based column index slice of length `nnz`.
    /// - `values`: Host non-zero value slice of length `nnz`.
    ///
    /// # Returns
    /// A validated [`CsrMatrix`] residing in GPU device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if any CSR invariant above is violated.
    pub fn from_host(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
        if row_ptr.len() != nrows + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "row_ptr length {} does not match nrows + 1 ({})",
                row_ptr.len(),
                nrows + 1
            )));
        }
        if row_ptr[0] != 0 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "row_ptr[0] must be 0 for 0-based CSR, got {}",
                row_ptr[0]
            )));
        }
        for i in 0..nrows {
            if row_ptr[i + 1] < row_ptr[i] {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "row_ptr is not non-decreasing at row {}: {} > {}",
                    i,
                    row_ptr[i],
                    row_ptr[i + 1]
                )));
            }
        }
        let nnz = row_ptr[nrows] as usize;
        if col_ind.len() != nnz {
            return Err(LibreSparseError::InvalidCsr(format!(
                "col_ind length {} does not match row_ptr[nrows] ({})",
                col_ind.len(),
                nnz
            )));
        }
        if values.len() != nnz {
            return Err(LibreSparseError::InvalidCsr(format!(
                "values length {} does not match row_ptr[nrows] ({})",
                values.len(),
                nnz
            )));
        }
        let mut is_sorted = true;
        for row in 0..nrows {
            let start = row_ptr[row] as usize;
            let end = row_ptr[row + 1] as usize;
            let mut prev = -1i32;
            for (offset, &col) in col_ind[start..end].iter().enumerate() {
                if col < 0 || (col as usize) >= ncols {
                    let k = start + offset;
                    return Err(LibreSparseError::InvalidCsr(format!(
                        "col_ind[{k}] = {col} is out of bounds for ncols = {ncols}"
                    )));
                }
                if col <= prev {
                    is_sorted = false;
                }
                prev = col;
            }
        }

        let row_ptr_handle = client.create_from_slice(i32::as_bytes(row_ptr));
        let (col_ind_handle, values_handle) = if nnz == 0 {
            (client.empty(size_of::<i32>()), client.empty(size_of::<F>()))
        } else {
            (
                client.create_from_slice(i32::as_bytes(col_ind)),
                client.create_from_slice(F::as_bytes(values)),
            )
        };

        Ok(Self {
            nrows,
            ncols,
            nnz,
            pattern_id: hash_csr_pattern(nrows, ncols, row_ptr, col_ind),
            is_sorted,
            row_ptr: row_ptr_handle,
            col_ind: col_ind_handle,
            values: values_handle,
            transpose_plan: OnceLock::new(),
            _marker: PhantomData,
        })
    }

    /// Validates and uploads a 0-based CSR matrix whose host indices are `usize` (as used by
    /// `sprs`, `faer`, or standard Rust collections).
    ///
    /// Performs checked narrowing of every entry in `row_ptr` and `col_ind` to `i32` before
    /// delegating to [`Self::from_host`], rejecting overflow instead of silently truncating.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and upload device buffers.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: Host `usize` CSR row pointer slice of length `nrows + 1`.
    /// - `col_ind`: Host `usize` column index slice of length `nnz`.
    /// - `values`: Host non-zero value slice of length `nnz`.
    ///
    /// # Returns
    /// A validated [`CsrMatrix`] residing in GPU device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if any pointer or column index exceeds
    /// `i32::MAX` (in which case use [`CsrMatrix64`]) or violates CSR validation rules.
    pub fn from_host_usize(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host_usize")?;
        let mut rp_i32 = Vec::with_capacity(row_ptr.len());
        for (i, &v) in row_ptr.iter().enumerate() {
            let vi = i32::try_from(v).map_err(|_| {
                LibreSparseError::InvalidCsr(format!(
                    "row_ptr[{i}] = {v} exceeds i32::MAX (use CsrMatrix64 for >2^31-1 non-zeros)"
                ))
            })?;
            rp_i32.push(vi);
        }
        let mut ci_i32 = Vec::with_capacity(col_ind.len());
        for (k, &v) in col_ind.iter().enumerate() {
            let vi = i32::try_from(v).map_err(|_| {
                LibreSparseError::InvalidCsr(format!(
                    "col_ind[{k}] = {v} exceeds i32::MAX (use CsrMatrix64 for >2^31-1 columns)"
                ))
            })?;
            ci_i32.push(vi);
        }
        Self::from_host(client, nrows, ncols, &rp_i32, &ci_i32, values)
    }

    /// Extracts the main diagonal of a square [`CsrMatrix`] directly on the GPU.
    ///
    /// Launches one GPU thread per row to scan `row_ptr[i]..row_ptr[i + 1]` and accumulate entries
    /// with `col_ind[k] == i`. Rows without a stored diagonal entry produce `0.0`; duplicate
    /// diagonal entries in the same row are summed.
    ///
    /// # Parameters
    /// - `self`: Square device-resident [`CsrMatrix`] (`nrows == ncols`).
    /// - `client`: CubeCL [`Client`] used to allocate the output vector and launch the
    ///   extraction kernel.
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `self.nrows()` containing the diagonal entries `A[i, i]`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `self.nrows() != self.ncols()`.
    pub fn extract_diagonal(&self, client: &Client) -> Result<DeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "extract_diagonal")?;
        if self.nrows != self.ncols {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrMatrix::extract_diagonal (matrix must be square)",
                expected: self.nrows,
                actual: self.ncols,
            });
        }
        let diag = DeviceVec::uninit(client, self.nrows);
        if self.nrows > 0 {
            let (cube_count, cube_dim) = launch_config_1d(self.nrows);
            unsafe {
                extract_diag_kernel::launch_unchecked::<F>(
                    client,
                    cube_count,
                    cube_dim,
                    self.row_ptr_arg(),
                    self.col_ind_arg(),
                    self.values_arg(),
                    diag.as_array_arg(),
                    self.nrows as u32,
                );
            }
        }
        Ok(diag)
    }

    /// Downloads the complete CSR representation `(row_ptr, col_ind, values)` from GPU device
    /// memory back to the host.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`CsrMatrix`].
    /// - `client`: CubeCL [`Client`] used to read device buffers.
    ///
    /// # Returns
    /// A tuple `(row_ptr, col_ind, values)` of host vectors with lengths `nrows + 1`, `nnz`, and
    /// `nnz`, respectively.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading any device buffer fails.
    pub fn to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
        crate::context::require_float_support::<F>(client, "to_host")?;
        let (row_ptr, col_ind) = self.pattern_to_host(client)?;
        if self.nnz == 0 {
            return Ok((row_ptr, col_ind, Vec::new()));
        }
        let val_bytes = client
            .read_one(self.values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let values = F::from_bytes(&val_bytes)[..self.nnz].to_vec();
        Ok((row_ptr, col_ind, values))
    }

    /// Replaces the non-zero `values` buffer from a host slice while preserving the validated CSR
    /// sparsity structure and [`Self::pattern_id`].
    ///
    /// Allows nonlinear optimization, Newton-Raphson loops, and time-stepping PDE solvers to
    /// update matrix coefficients without re-uploading indices or invalidating cached symbolic
    /// factorizations.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix`] whose values buffer is replaced.
    /// - `client`: CubeCL [`Client`] used to upload the new values.
    /// - `values`: Host slice of length `self.nnz()` aligned with the existing CSR non-zero order.
    ///
    /// # Returns
    /// `Ok(())` after uploading the replacement values (no-op if `self.nnz() == 0`).
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `values.len() != self.nnz()`.
    pub fn update_values(&mut self, client: &Client, values: &[F]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if values.len() != self.nnz {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrMatrix::update_values",
                expected: self.nnz,
                actual: values.len(),
            });
        }
        if self.nnz > 0 {
            self.values = client.create_from_slice(F::as_bytes(values));
        }
        Ok(())
    }

    /// Replaces the non-zero `values` buffer directly from a device-resident [`DeviceVec`] with
    /// zero host copies, preserving the sparsity structure and [`Self::pattern_id`].
    ///
    /// Allocates a fresh device buffer for `self.values` and copies from `values` on the GPU so
    /// subsequent mutations to `values` do not alias `self`.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix`] whose values buffer is replaced.
    /// - `client`: CubeCL [`Client`] used to allocate and copy on device.
    /// - `values`: Source [`DeviceVec`] of length `self.nnz()` in device memory.
    ///
    /// # Returns
    /// `Ok(())` after enqueuing the device-to-device copy (no-op if `self.nnz() == 0`).
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `values.len() != self.nnz()`.
    pub fn update_values_device(&mut self, client: &Client, values: &DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values_device")?;
        if values.len() != self.nnz {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrMatrix::update_values_device",
                expected: self.nnz,
                actual: values.len(),
            });
        }
        if self.nnz > 0 {
            let mut dst = DeviceVec::<F>::uninit(client, self.nnz);
            dst.copy_from(client, values)?;
            self.values = dst.handle;
        }
        Ok(())
    }

    /// Allocates a fresh independent device copy of this [`CsrMatrix`] without host
    /// synchronization.
    ///
    /// Shares the immutable sparsity pattern handles (`row_ptr`, `col_ind`, `pattern_id`,
    /// `is_sorted`) and performs a device-to-device copy of `values` so numeric in-place
    /// modifications (such as [`csr_add_diagonal`] or [`csr_scale_cols`]) on the clone do not
    /// affect `self`.
    ///
    /// # Parameters
    /// - `self`: Source [`CsrMatrix`] in device memory.
    /// - `client`: CubeCL [`Client`] used to allocate and copy the `values` buffer.
    ///
    /// # Returns
    /// A new [`CsrMatrix`] sharing the sparsity pattern with an independent `values` buffer.
    pub fn clone_device(&self, client: &Client) -> Self {
        let values = if self.nnz > 0 {
            let dst = client.empty(self.nnz * core::mem::size_of::<F>());
            if !crate::context::client_supports_float::<F>(client) {
                copy_bytes_raw(
                    client,
                    &self.values,
                    &dst,
                    self.nnz * core::mem::size_of::<F>(),
                );
            } else {
                let (cc, cd) = launch_config_1d(self.nnz);
                unsafe {
                    copy_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        1,
                        self.values_arg(),
                        BufferArg::from_raw_parts(dst.clone(), self.nnz),
                        self.nnz as u32,
                    );
                }
            }
            dst
        } else {
            self.values.clone()
        };
        Self {
            nrows: self.nrows,
            ncols: self.ncols,
            nnz: self.nnz,
            pattern_id: self.pattern_id,
            is_sorted: self.is_sorted,
            row_ptr: self.row_ptr.clone(),
            col_ind: self.col_ind.clone(),
            values,
            transpose_plan: OnceLock::new(),
            _marker: PhantomData,
        }
    }

    /// Lazily build and cache the symbolic [`crate::spmm::CsrTransposePlan`] for this matrix's
    /// immutable sparsity pattern.
    ///
    /// Because `row_ptr` and `col_ind` never mutate on a [`CsrMatrix`] (even across in-place
    /// value updates such as [`Self::update_values`] or [`csr_scale_cols`]), the symbolic
    /// transpose structure and value-gather permutation remain permanently valid for the lifetime
    /// of this matrix.
    pub(crate) fn cached_transpose_plan(
        &self,
        client: &Client,
    ) -> Result<&crate::spmm::CsrTransposePlan> {
        if let Some(plan) = self.transpose_plan.get() {
            return Ok(plan.as_ref());
        }
        let plan = crate::spmm::CsrTransposePlan::analyze(client, self)?;
        Ok(self.transpose_plan.get_or_init(|| Box::new(plan)).as_ref())
    }
}

#[cube(launch_unchecked)]
fn csr_add_diag_scalar_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &mut [F],
    lambda: InputScalar,
    nrows_u32: u32,
) {
    let lambda = lambda.get::<F>();
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let target = row as i32;
        let mut idx = start;
        while idx < end {
            if col_ind[idx] == target {
                values[idx] += lambda;
            }
            idx += 1;
        }
        row += stride;
    }
}

#[cube(launch_unchecked)]
fn csr_add_diag_vec_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &mut [F],
    diag: &[F],
    lambda: InputScalar,
    nrows_u32: u32,
) {
    let lambda = lambda.get::<F>();
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let target = row as i32;
        let shift = lambda * diag[row];
        let mut idx = start;
        while idx < end {
            if col_ind[idx] == target {
                values[idx] += shift;
            }
            idx += 1;
        }
        row += stride;
    }
}

#[cube(launch_unchecked)]
fn csr_scale_cols_kernel<F: Float>(col_ind: &[i32], values: &mut [F], scales: &[F], nnz_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    while idx < nnz {
        let c = col_ind[idx] as usize;
        values[idx] *= scales[c];
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn csr_row_norms_sq_kernel<F: Float>(row_ptr: &[i32], values: &[F], out: &mut [F], nrows_u32: u32) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut acc = F::new(0.0_f32);
        let mut idx = start;
        while idx < end {
            let v = values[idx];
            acc += v * v;
            idx += 1;
        }
        out[row] = acc;
        row += stride;
    }
}

#[cube(launch_unchecked)]
fn csr_cast_values_kernel<Src: Float, Dst: Float>(src: &[Src], dst: &mut [Dst], nnz_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    while idx < nnz {
        dst[idx] = Dst::cast_from(src[idx]);
        idx += stride;
    }
}

/// Adds a diagonal damping shift in-place on the GPU to existing diagonal entries of a square
/// [`CsrMatrix`].
///
/// Updates every stored diagonal entry `(i, i)` in-place without modifying the sparsity pattern
/// or [`CsrMatrix::pattern_id`]:
/// - When `diag` is `Some(d)`: `A[i, i] ← A[i, i] + λ · d[i]`.
/// - When `diag` is `None`: `A[i, i] ← A[i, i] + λ`.
///
/// Note that rows lacking a structurally stored diagonal entry `(i, i)` are left unchanged (no
/// structural fill-in is inserted). Commonly used for Levenberg-Marquardt damping, Tikhonov
/// regularization, and shifted sparse linear/eigenvalue systems.
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to enqueue the GPU diagonal-update kernel.
/// - `a`: Square device-resident [`CsrMatrix`] (`a.nrows() == a.ncols()`) updated in-place.
/// - `lambda`: Scalar damping factor `λ`.
/// - `diag`: Optional [`DeviceVec`] of length `a.nrows()` specifying per-row diagonal weights;
///   pass `None` for a uniform scalar shift `λ I`.
///
/// # Returns
/// `Ok(())` after enqueuing the GPU update (no-op if `a.nrows() == 0` or `a.nnz() == 0`).
///
/// # Errors
/// Returns [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`)
/// or if `diag` is `Some(d)` with `d.len() != a.nrows()`.
pub fn csr_add_diagonal<F: Float + CubeElement>(
    client: &Client,
    a: &mut CsrMatrix<F>,
    lambda: F,
    diag: Option<&DeviceVec<F>>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_add_diagonal")?;
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_add_diagonal (matrix must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let n = a.nrows();
    if let Some(d) = diag {
        if d.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "csr_add_diagonal",
                expected: n,
                actual: d.len(),
            });
        }
        if n > 0 && a.nnz() > 0 {
            let (cc, cd) = launch_config_1d(n);
            unsafe {
                csr_add_diag_vec_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    d.as_array_arg(),
                    InputScalar::new(lambda, F::elem_type_native()),
                    n as u32,
                );
            }
        }
    } else if n > 0 && a.nnz() > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            csr_add_diag_scalar_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                InputScalar::new(lambda, F::elem_type_native()),
                n as u32,
            );
        }
    }
    Ok(())
}

/// Right-scales every column of a [`CsrMatrix`] in-place on the GPU: `A ← A · diag(scales)`,
/// i.e., `A[i, j] ← A[i, j] · scales[j]`.
///
/// Launches a 1D kernel over all `nnz` non-zeros with coalesced reads/writes on `col_ind` and
/// `values`, preserving the sparsity pattern and [`CsrMatrix::pattern_id`]. Commonly used for
/// column equilibration / Jacobian scaling before sparse least-squares or direct solves.
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to enqueue the column-scaling kernel.
/// - `a`: Target [`CsrMatrix`] updated in-place in device memory.
/// - `scales`: Device-resident [`DeviceVec`] of length `a.ncols()` containing column scale
///   factors.
///
/// # Returns
/// `Ok(())` after enqueuing the GPU scaling kernel (no-op if `a.nnz() == 0`).
///
/// # Errors
/// Returns [`LibreSparseError::DimensionMismatch`] if `scales.len() != a.ncols()`.
pub fn csr_scale_cols<F: Float + CubeElement>(
    client: &Client,
    a: &mut CsrMatrix<F>,
    scales: &DeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "csr_scale_cols")?;
    if scales.len() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "csr_scale_cols",
            expected: a.ncols(),
            actual: scales.len(),
        });
    }
    if a.nnz() > 0 {
        let (cc, cd) = launch_config_1d(a.nnz());
        unsafe {
            csr_scale_cols_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.col_ind_arg(),
                a.values_arg(),
                scales.as_array_arg(),
                a.nnz() as u32,
            );
        }
    }
    Ok(())
}

/// Computes the squared Euclidean norm of every row of a [`CsrMatrix`] on the GPU:
/// `out[i] = ∑_j A[i, j]²`.
///
/// Launches one GPU thread per row without atomics. Calling this routine on `Aᵀ` yields exact
/// squared column norms of `A` (useful for column equilibration and normal-equations scaling).
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to allocate the output vector and launch the kernel.
/// - `a`: Device-resident [`CsrMatrix`] of shape `nrows × ncols`.
///
/// # Returns
/// A [`DeviceVec`] of length `a.nrows()` where entry `i` equals the sum of squared non-zeros in
/// row `i` (or `0.0` for empty rows).
pub fn csr_row_norms_sq<F: Float + CubeElement>(client: &Client, a: &CsrMatrix<F>) -> DeviceVec<F> {
    assert!(
        crate::context::client_supports_float::<F>(client),
        "csr_row_norms_sq: f64 is not supported by the active GPU device (missing hardware shaderFloat64)"
    );
    let out = DeviceVec::<F>::uninit(client, a.nrows());
    if a.nrows() > 0 {
        let (cc, cd) = launch_config_1d(a.nrows());
        unsafe {
            csr_row_norms_sq_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.values_arg(),
                out.as_array_arg(),
                a.nrows() as u32,
            );
        }
    }
    out
}

/// Casts a [`CsrMatrix`]'s non-zero values elementwise from scalar type `Src` to `Dst` (e.g.,
/// `f64 → f32`) directly on the GPU while sharing the validated `row_ptr` and `col_ind` buffers
/// with zero index copy.
///
/// Preserves [`CsrMatrix::pattern_id`] and [`CsrMatrix::is_sorted`] so mixed-precision
/// preconditioners and iterative refinement loops can reuse symbolic structures across
/// precisions.
///
/// # Parameters
/// - `client`: CubeCL [`Client`] used to allocate the new values buffer and launch the
///   cast kernel.
/// - `a`: Source [`CsrMatrix`] with scalar type `Src` residing in device memory.
///
/// # Returns
/// A [`CsrMatrix`] of scalar type `Dst` sharing `a`'s index handles and structural metadata.
pub fn csr_cast_values<Src: Float + CubeElement, Dst: Float + CubeElement>(
    client: &Client,
    a: &CsrMatrix<Src>,
) -> CsrMatrix<Dst> {
    assert!(
        crate::context::client_supports_float::<Src>(client)
            && crate::context::client_supports_float::<Dst>(client),
        "csr_cast_values: f64 is not supported by the active GPU device (missing hardware shaderFloat64)"
    );
    let nnz = a.nnz();
    let dst_vals = client.empty(nnz.max(1) * size_of::<Dst>());
    if nnz > 0 {
        let (cc, cd) = launch_config_1d(nnz);
        unsafe {
            csr_cast_values_kernel::launch_unchecked::<Src, Dst>(
                client,
                cc,
                cd,
                a.values_arg(),
                BufferArg::from_raw_parts(dst_vals.clone(), nnz),
                nnz as u32,
            );
        }
    }
    CsrMatrix::from_raw_parts_with_meta(
        a.nrows(),
        a.ncols(),
        nnz,
        a.pattern_id(),
        a.is_sorted(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        dst_vals,
    )
}

fn hash_csr_pattern_i64(nrows: usize, ncols: usize, row_ptr: &[i64], col_ind: &[i64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, nrows as u64);
    mix(&mut h, ncols as u64);
    mix(&mut h, col_ind.len() as u64);
    for &rp in row_ptr {
        mix(&mut h, rp as u64);
    }
    for &ci in col_ind {
        mix(&mut h, ci as u64);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    let id = h & !DEVICE_PATTERN_BIT;
    if id == 0 { 1 } else { id }
}

/// 64-bit-index Compressed Sparse Row (CSR) matrix residing in GPU device memory.
///
/// Stores `row_ptr` (`i64`, length `nrows + 1`), `col_ind` (`i64`, length `nnz`), and `values`
/// (`F`, length `nnz`), enabling matrices whose dimensions or non-zero counts exceed the 32-bit
/// `i32::MAX` limit of [`CsrMatrix`] (roughly `2.1 × 10⁹`) on 64-bit GPU backends (CUDA / Vulkan)
/// while remaining 100% portable on WebGPU/WGSL by exposing split-`u32` buffer views to compute
/// kernels.
///
/// Commonly used for extreme-scale graphs, 3D finite-element meshes, and interoperability with
/// 64-bit sparse libraries (`SuiteSparse` `SuiteSparse_long`, 64-bit MKL/cuSPARSE ILP64, or
/// 64-bit `scipy.sparse` indices). Like [`CsrMatrix`], tracks a structural [`Self::pattern_id`]
/// fingerprint preserved across numeric-only updates ([`Self::update_values`]).
///
/// # References
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003, Chapter 3
///   (Compressed Sparse Row storage format).
#[derive(Debug)]
pub struct CsrMatrix64<F: Float + CubeElement> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    is_sorted: bool,
    pattern_id: u64,
    row_ptr: Handle,
    col_ind: Handle,
    values: Handle,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement> CsrMatrix64<F> {
    /// Validates 0-based 64-bit CSR arrays on the host and uploads them to GPU device memory.
    ///
    /// Computes the deterministic structural [`Self::pattern_id`] hash and detects whether every
    /// row's column indices are strictly ascending ([`Self::is_sorted`]).
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to allocate and upload device buffers.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: Host 0-based 64-bit row pointer slice of length `nrows + 1` with
    ///   `row_ptr[0] == 0`, monotonically non-decreasing, and `row_ptr[nrows] == values.len()`.
    /// - `col_ind`: Host 0-based 64-bit column index slice of length `nnz` with all entries in
    ///   `0..ncols`.
    /// - `values`: Host non-zero value slice of length `nnz`.
    ///
    /// # Returns
    /// A validated [`CsrMatrix64`] residing in GPU device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if any CSR dimension, monotonicity, length, or
    /// column-bound invariant is violated.
    pub fn from_host(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i64],
        col_ind: &[i64],
        values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
        if row_ptr.len() != nrows + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "row_ptr length {} does not match nrows + 1 ({})",
                row_ptr.len(),
                nrows + 1
            )));
        }
        if col_ind.len() != values.len() {
            return Err(LibreSparseError::InvalidCsr(format!(
                "col_ind length {} does not match values length {}",
                col_ind.len(),
                values.len()
            )));
        }
        if row_ptr[0] != 0 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "0-based CSR requires row_ptr[0] == 0, got {}",
                row_ptr[0]
            )));
        }
        let nnz = values.len();
        if row_ptr[nrows] != nnz as i64 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "row_ptr[nrows] ({}) does not match nnz ({nnz})",
                row_ptr[nrows]
            )));
        }
        let mut is_sorted = true;
        let ncols_i64 = ncols as i64;
        for i in 0..nrows {
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            if end < start {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "row_ptr is not monotonic at row {i}: {start} > {end}"
                )));
            }
            let mut prev_col = -1i64;
            for (offset, &col) in col_ind[(start as usize)..(end as usize)].iter().enumerate() {
                let k = (start as usize) + offset;
                if col < 0 || col >= ncols_i64 {
                    return Err(LibreSparseError::InvalidCsr(format!(
                        "col_ind[{k}] = {col} out of bounds [0, {ncols})"
                    )));
                }
                if col <= prev_col {
                    is_sorted = false;
                }
                prev_col = col;
            }
        }

        let row_ptr_handle = client.create_from_slice(i64::as_bytes(row_ptr));
        let col_ind_handle = if col_ind.is_empty() {
            client.create_from_slice(i64::as_bytes(&[0i64]))
        } else {
            client.create_from_slice(i64::as_bytes(col_ind))
        };
        let values_handle = if values.is_empty() {
            client.create_from_slice(F::as_bytes(&[F::new(0.0)]))
        } else {
            client.create_from_slice(F::as_bytes(values))
        };

        Ok(Self {
            nrows,
            ncols,
            nnz,
            is_sorted,
            pattern_id: hash_csr_pattern_i64(nrows, ncols, row_ptr, col_ind),
            row_ptr: row_ptr_handle,
            col_ind: col_ind_handle,
            values: values_handle,
            _marker: PhantomData,
        })
    }

    /// Construct a `CsrMatrix64` directly from device handles (internal / GPU-interop helper).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_raw_parts(
        nrows: usize,
        ncols: usize,
        nnz: usize,
        is_sorted: bool,
        pattern_id: u64,
        row_ptr: Handle,
        col_ind: Handle,
        values: Handle,
    ) -> Self {
        Self {
            nrows,
            ncols,
            nnz,
            is_sorted,
            pattern_id,
            row_ptr,
            col_ind,
            values,
            _marker: PhantomData,
        }
    }

    /// Promotes a 32-bit [`CsrMatrix`] to a 64-bit [`CsrMatrix64`] by widening its indices to
    /// `i64`.
    ///
    /// Downloads `a` to the host, widens `row_ptr` and `col_ind` from `i32` to `i64`, and uploads
    /// the resulting 64-bit CSR arrays back to `client`.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] owning `a` and hosting the returned matrix.
    /// - `a`: Source 32-bit [`CsrMatrix`] in device memory.
    ///
    /// # Returns
    /// An equivalent 64-bit [`CsrMatrix64`] in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if downloading `a` fails, or
    /// [`LibreSparseError::InvalidCsr`] if validation of the promoted arrays fails.
    pub fn from_csr32(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr32")?;
        let (rp32, ci32, vals) = a.to_host(client)?;
        let rp64: Vec<i64> = rp32.into_iter().map(i64::from).collect();
        let ci64: Vec<i64> = ci32.into_iter().map(i64::from).collect();
        Self::from_host(client, a.nrows(), a.ncols(), &rp64, &ci64, &vals)
    }

    /// Performs a checked downcast from [`CsrMatrix64`] to a 32-bit [`CsrMatrix`].
    ///
    /// Verifies that `nrows`, `ncols`, and `nnz` all fit within `i32::MAX`, then converts the
    /// index buffers to `i32` and uploads a validated [`CsrMatrix`].
    ///
    /// # Parameters
    /// - `self`: Source 64-bit [`CsrMatrix64`] in device memory.
    /// - `client`: CubeCL [`Client`] used to read `self` and upload the 32-bit matrix.
    ///
    /// # Returns
    /// An equivalent 32-bit [`CsrMatrix`] in device memory.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `self.nrows()`, `self.ncols()`, or `self.nnz()`
    ///   exceeds `i32::MAX`.
    /// - [`LibreSparseError::DeviceError`] if reading `self` from the device fails.
    pub fn to_csr32(&self, client: &Client) -> Result<CsrMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_csr32")?;
        let max_i32 = i32::MAX as usize;
        if self.nrows > max_i32 || self.ncols > max_i32 || self.nnz > max_i32 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "CsrMatrix64 ({}x{}, nnz={}) exceeds 32-bit CSR index limit ({max_i32})",
                self.nrows, self.ncols, self.nnz
            )));
        }
        let (rp64, ci64, vals) = self.to_host(client)?;
        let rp32: Vec<i32> = rp64.into_iter().map(|v| v as i32).collect();
        let ci32: Vec<i32> = ci64.into_iter().map(|v| v as i32).collect();
        CsrMatrix::from_host(client, self.nrows, self.ncols, &rp32, &ci32, &vals)
    }

    /// Assembles a sorted, duplicate-summed [`CsrMatrix64`] on the GPU from host 64-bit
    /// Coordinate (COO) triplets `(rows[k], cols[k], values[k])`.
    ///
    /// Sorts triplets lexicographically by `(row, col)` on the host, sums entries sharing the
    /// same `(row, col)` coordinate, constructs compressed `i64` row pointers, and uploads the
    /// resulting canonical matrix via [`Self::from_host`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the assembled CSR buffers.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `rows`: Host slice of 0-based `i64` row indices (`0 <= rows[k] < nrows`).
    /// - `cols`: Host slice of 0-based `i64` column indices (`0 <= cols[k] < ncols`).
    /// - `values`: Host slice of non-zero values matching `rows` and `cols` in length.
    ///
    /// # Returns
    /// A sorted, duplicate-free [`CsrMatrix64`] (`is_sorted() == true`) in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if `rows`, `cols`, and `values` differ in length
    /// or if any `(row, col)` index is out of bounds.
    pub fn from_coo_i64(
        client: &Client,
        nrows: usize,
        ncols: usize,
        rows: &[i64],
        cols: &[i64],
        values: &[F],
    ) -> Result<Self>
    where
        F: num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "from_coo_i64")?;
        if rows.len() != cols.len() || rows.len() != values.len() {
            return Err(LibreSparseError::InvalidCsr(format!(
                "COO arrays must have equal length: rows={}, cols={}, values={}",
                rows.len(),
                cols.len(),
                values.len()
            )));
        }
        let nrows_i64 = nrows as i64;
        let ncols_i64 = ncols as i64;
        let mut entries: Vec<(i64, i64, F)> = Vec::with_capacity(rows.len());
        for idx in 0..rows.len() {
            let r = rows[idx];
            let c = cols[idx];
            if r < 0 || r >= nrows_i64 || c < 0 || c >= ncols_i64 {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "COO entry {idx} ({r}, {c}) out of bounds for {nrows}x{ncols}"
                )));
            }
            entries.push((r, c, values[idx]));
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut row_ptr = vec![0i64; nrows + 1];
        let mut col_ind: Vec<i64> = Vec::with_capacity(entries.len());
        let mut out_vals: Vec<F> = Vec::with_capacity(entries.len());

        let mut i = 0usize;
        while i < entries.len() {
            let r = entries[i].0 as usize;
            let c = entries[i].1;
            let mut sum = entries[i].2;
            i += 1;
            while i < entries.len() && entries[i].0 as usize == r && entries[i].1 == c {
                sum += entries[i].2;
                i += 1;
            }
            row_ptr[r + 1] += 1;
            col_ind.push(c);
            out_vals.push(sum);
        }
        for r in 0..nrows {
            row_ptr[r + 1] += row_ptr[r];
        }
        Self::from_host(client, nrows, ncols, &row_ptr, &col_ind, &out_vals)
    }

    /// Expands a host 64-bit triangular-only CSR matrix ([`Uplo::Lower`] or [`Uplo::Upper`]) into
    /// a full symmetric sorted [`CsrMatrix64`] on the GPU.
    ///
    /// Entries outside the selected triangle are ignored; off-diagonal entries inside the triangle
    /// are mirrored to `(j, i)`, and duplicate coordinates are summed via [`Self::from_coo_i64`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the expanded symmetric matrix.
    /// - `n`: Matrix order (`nrows == ncols == n`).
    /// - `uplo`: Which triangle ([`Uplo::Lower`] or [`Uplo::Upper`]) of the input CSR to read and
    ///   mirror.
    /// - `row_ptr`: Host `i64` CSR row pointers of length `n + 1`.
    /// - `col_ind`: Host `i64` column indices of length `values.len()`.
    /// - `values`: Host non-zero values of the triangular CSR input.
    ///
    /// # Returns
    /// A full symmetric sorted `n × n` [`CsrMatrix64`] residing in GPU device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if `row_ptr.len() != n + 1`,
    /// `col_ind.len() != values.len()`, or any column index is out of bounds (`>= n`).
    pub fn from_symmetric_triangle_i64(
        client: &Client,
        n: usize,
        uplo: Uplo,
        row_ptr: &[i64],
        col_ind: &[i64],
        values: &[F],
    ) -> Result<Self>
    where
        F: num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "from_symmetric_triangle_i64")?;
        if row_ptr.len() != n + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "row_ptr length {} != n + 1 ({})",
                row_ptr.len(),
                n + 1
            )));
        }
        if col_ind.len() != values.len() {
            return Err(LibreSparseError::InvalidCsr(format!(
                "col_ind length {} != values length {}",
                col_ind.len(),
                values.len()
            )));
        }
        let mut rows = Vec::with_capacity(values.len() * 2);
        let mut cols = Vec::with_capacity(values.len() * 2);
        let mut vals = Vec::with_capacity(values.len() * 2);
        for i in 0..n {
            let start = row_ptr[i] as usize;
            let end = row_ptr[i + 1] as usize;
            for k in start..end {
                let j = col_ind[k] as usize;
                if j >= n {
                    return Err(LibreSparseError::InvalidCsr(format!(
                        "col_ind[{k}] = {j} out of bounds [0, {n})"
                    )));
                }
                let in_tri = match uplo {
                    Uplo::Lower => j <= i,
                    Uplo::Upper => j >= i,
                };
                if !in_tri {
                    continue;
                }
                rows.push(i as i64);
                cols.push(j as i64);
                vals.push(values[k]);
                if i != j {
                    rows.push(j as i64);
                    cols.push(i as i64);
                    vals.push(values[k]);
                }
            }
        }
        Self::from_coo_i64(client, n, n, &rows, &cols, &vals)
    }

    /// Replaces only the non-zero numeric values from a host slice while preserving the 64-bit
    /// sparsity pattern and [`Self::pattern_id`] (enabling zero-reanalysis refactorization).
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix64`] whose `values` buffer is replaced.
    /// - `client`: CubeCL [`Client`] used to upload the new values.
    /// - `values`: Host slice of length `self.nnz()` aligned with the existing CSR non-zero order.
    ///
    /// # Returns
    /// `Ok(())` after uploading the replacement values (no-op if `self.nnz() == 0`).
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `values.len() != self.nnz()`.
    pub fn update_values(&mut self, client: &Client, values: &[F]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        if values.len() != self.nnz {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrMatrix64::update_values",
                expected: self.nnz,
                actual: values.len(),
            });
        }
        if self.nnz > 0 {
            self.values = client.create_from_slice(F::as_bytes(values));
        }
        Ok(())
    }

    /// Returns the number of rows in the matrix.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix64`].
    ///
    /// # Returns
    /// Row count (`nrows`).
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns in the matrix.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix64`].
    ///
    /// # Returns
    /// Column count (`ncols`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the number of stored non-zero entries (`nnz`).
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix64`].
    ///
    /// # Returns
    /// Stored non-zero count (`nnz`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Returns `true` if every row's column indices are strictly ascending (sorted and
    /// duplicate-free).
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix64`].
    ///
    /// # Returns
    /// `true` if all rows are strictly sorted by column index, `false` otherwise.
    #[inline]
    pub fn is_sorted(&self) -> bool {
        self.is_sorted
    }

    /// Returns the structural sparsity-pattern fingerprint (`u64`) of this 64-bit CSR matrix.
    ///
    /// # Parameters
    /// - `self`: Target [`CsrMatrix64`].
    ///
    /// # Returns
    /// Non-zero 64-bit pattern identifier preserved across [`Self::update_values`].
    #[inline]
    pub fn pattern_id(&self) -> u64 {
        self.pattern_id
    }

    #[inline]
    pub(crate) fn row_ptr_handle(&self) -> &Handle {
        &self.row_ptr
    }

    #[inline]
    pub(crate) fn col_ind_handle(&self) -> &Handle {
        &self.col_ind
    }

    #[inline]
    pub(crate) fn values_handle(&self) -> &Handle {
        &self.values
    }

    #[inline]
    pub(crate) fn row_ptr_u32_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.row_ptr.clone(), (self.nrows + 1) * 2) }
    }

    #[inline]
    pub(crate) fn col_ind_u32_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.col_ind.clone(), self.nnz.max(1) * 2) }
    }

    #[inline]
    pub(crate) fn values_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.values.clone(), self.nnz.max(1)) }
    }

    /// Downloads only the 64-bit sparsity pattern `(row_ptr, col_ind)` from device memory back to
    /// the host without transferring numeric `values`.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`CsrMatrix64`].
    /// - `client`: CubeCL [`Client`] used to read device buffers.
    ///
    /// # Returns
    /// A tuple `(row_ptr, col_ind)` of host `Vec<i64>` arrays with lengths `nrows + 1` and `nnz`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading either device buffer fails.
    pub fn pattern_to_host(&self, client: &Client) -> Result<(Vec<i64>, Vec<i64>)> {
        crate::context::require_float_support::<F>(client, "pattern_to_host")?;
        let rp_bytes = client
            .read_one(self.row_ptr.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let row_ptr = i64::from_bytes(&rp_bytes)[..self.nrows + 1].to_vec();
        if self.nnz == 0 {
            return Ok((row_ptr, Vec::new()));
        }
        let ci_bytes = client
            .read_one(self.col_ind.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let col_ind = i64::from_bytes(&ci_bytes)[..self.nnz].to_vec();
        Ok((row_ptr, col_ind))
    }

    /// Downloads the complete 64-bit CSR representation `(row_ptr, col_ind, values)` from GPU
    /// device memory back to the host.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`CsrMatrix64`].
    /// - `client`: CubeCL [`Client`] used to read device buffers.
    ///
    /// # Returns
    /// A tuple `(row_ptr, col_ind, values)` of host vectors with lengths `nrows + 1`, `nnz`, and
    /// `nnz`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading any device buffer fails.
    pub fn to_host(&self, client: &Client) -> Result<(Vec<i64>, Vec<i64>, Vec<F>)> {
        crate::context::require_float_support::<F>(client, "to_host")?;
        let (row_ptr, col_ind) = self.pattern_to_host(client)?;
        if self.nnz == 0 {
            return Ok((row_ptr, col_ind, Vec::new()));
        }
        let val_bytes = client
            .read_one(self.values.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let values = F::from_bytes(&val_bytes)[..self.nnz].to_vec();
        Ok((row_ptr, col_ind, values))
    }
}

impl<F: Float + CubeElement + num_traits::Float> CsrMatrix<F> {
    /// Expands a host 32-bit triangular-only CSR representation ([`Uplo::Upper`] or
    /// [`Uplo::Lower`]) into a validated full symmetric [`CsrMatrix`] on the GPU with strictly
    /// sorted, duplicate-summed column indices.
    ///
    /// Entries outside the specified triangle are ignored; off-diagonal entries inside the
    /// triangle are mirrored to `(col, row)` and any duplicate coordinates within a row are summed
    /// deterministically before uploading via [`Self::from_host`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the expanded symmetric matrix.
    /// - `n`: Matrix order (`nrows == ncols == n`).
    /// - `uplo`: Which triangle ([`Uplo::Lower`] or [`Uplo::Upper`]) of the input CSR to read and
    ///   mirror.
    /// - `row_ptr`: Host `i32` CSR row pointers of length `n + 1`.
    /// - `col_ind`: Host `i32` column indices of length `values.len()`.
    /// - `values`: Host non-zero values of the triangular CSR input.
    ///
    /// # Returns
    /// A validated full symmetric sorted `n × n` [`CsrMatrix`] (`is_sorted() == true`) in device
    /// memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if `row_ptr.len() != n + 1`,
    /// `col_ind.len() != values.len()`, any column index is out of bounds (`>= n`), or the
    /// resulting expanded CSR fails validation.
    pub fn from_symmetric_triangle(
        client: &Client,
        n: usize,
        uplo: Uplo,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_symmetric_triangle")?;
        if row_ptr.len() != n + 1 {
            return Err(LibreSparseError::InvalidCsr(format!(
                "from_symmetric_triangle: row_ptr length {} != n + 1 ({})",
                row_ptr.len(),
                n + 1
            )));
        }
        if col_ind.len() != values.len() {
            return Err(LibreSparseError::InvalidCsr(format!(
                "from_symmetric_triangle: col_ind length {} != values length {}",
                col_ind.len(),
                values.len()
            )));
        }
        let mut rows: Vec<Vec<(i32, F)>> = vec![Vec::new(); n];
        for i in 0..n {
            let s = row_ptr[i] as usize;
            let e = row_ptr[i + 1] as usize;
            for idx in s..e {
                let j = col_ind[idx] as usize;
                if j >= n {
                    return Err(LibreSparseError::InvalidCsr(format!(
                        "from_symmetric_triangle: col_ind[{idx}] = {j} out of bounds [0, {n})"
                    )));
                }
                let keep = match uplo {
                    Uplo::Lower => j <= i,
                    Uplo::Upper => j >= i,
                };
                if !keep {
                    continue;
                }
                let v = values[idx];
                rows[i].push((j as i32, v));
                if i != j {
                    rows[j].push((i as i32, v));
                }
            }
        }
        let mut full_rp = Vec::with_capacity(n + 1);
        let mut full_ci = Vec::new();
        let mut full_vals = Vec::new();
        full_rp.push(0i32);
        for row in &mut rows {
            row.sort_by_key(|&(c, _)| c);
            // Merge any duplicate columns deterministically.
            let mut k = 0;
            while k < row.len() {
                let c = row[k].0;
                let mut sum = row[k].1;
                k += 1;
                while k < row.len() && row[k].0 == c {
                    sum += row[k].1;
                    k += 1;
                }
                full_ci.push(c);
                full_vals.push(sum);
            }
            full_rp.push(full_ci.len() as i32);
        }
        Self::from_host(client, n, n, &full_rp, &full_ci, &full_vals)
    }
}
