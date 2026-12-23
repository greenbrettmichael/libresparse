//! Device-resident vector, scalar, and CSR sparse matrix containers.

use core::marker::PhantomData;
use core::mem::size_of;
use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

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
pub(crate) fn plane_reduction_dim<R: Runtime>(client: &ComputeClient<R>) -> Option<u32> {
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

/// Largest power-of-two 1D workgroup size supported by the device up to 1024 threads
/// (`1024` on CUDA / Vulkan SPIR-V, `256` on WebGPU/WGSL).
#[inline]
pub(crate) fn max_fused_workgroup_size<R: Runtime>(client: &ComputeClient<R>) -> u32 {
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
    out: &mut Array<Vector<T, N>>,
    value: T,
    n_vecs: u32,
) {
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
    src: &Array<Vector<T, N>>,
    dst: &mut Array<Vector<T, N>>,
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

#[cube(launch_unchecked)]
fn extract_diag_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    diag: &mut Array<F>,
    nrows: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows as usize;
    while row < limit {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let target = row as i32;
        let mut acc = F::new(0.0);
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

/// Dense vector residing in device memory.
pub struct DeviceVec<R: Runtime, T> {
    handle: Handle,
    len: usize,
    _marker: PhantomData<(R, T)>,
}

impl<R: Runtime, T> DeviceVec<R, T> {
    /// Number of elements in the vector.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the vector contains zero elements.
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

    /// Construct a CubeCL [`ArrayArg`] referencing this vector's device buffer.
    #[inline]
    pub fn as_array_arg(&self) -> ArrayArg<R> {
        // SAFETY: `self.handle` was allocated with at least `self.len.max(1)` elements of `T`.
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), self.len.max(1)) }
    }

    /// Alias for [`Self::as_array_arg`], matching `RawBuf::as_arg`.
    #[inline]
    pub(crate) fn as_arg(&self) -> ArrayArg<R> {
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

impl<R: Runtime, T: CubePrimitive + CubeElement> DeviceVec<R, T> {
    /// Allocate a device vector initialized from a host slice.
    pub fn from_slice(client: &ComputeClient<R>, data: &[T]) -> Self {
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

    /// Allocate an uninitialized device vector of length `len`.
    pub fn uninit(client: &ComputeClient<R>, len: usize) -> Self {
        let alloc_elems = len.max(1);
        let handle = client.empty(alloc_elems * size_of::<T>());
        Self {
            handle,
            len,
            _marker: PhantomData,
        }
    }

    /// Overwrite the device vector in-place from a host slice of identical length.
    ///
    /// Validates `data.len() == self.len()` and recycles the previous buffer in the runtime pool.
    pub fn write_slice(&mut self, client: &ComputeClient<R>, data: &[T]) -> Result<()> {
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

    /// Copy the device vector contents back to a host `Vec<T>`.
    pub fn to_vec(&self, client: &ComputeClient<R>) -> Result<Vec<T>> {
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

impl<R: Runtime, T: Numeric + CubeElement> DeviceVec<R, T> {
    /// Allocate a device vector of length `len` filled with `value` directly on device.
    pub fn fill(client: &ComputeClient<R>, len: usize, value: T) -> Self {
        let vec = Self::uninit(client, len);
        if len > 0 {
            let vec_size = best_vector_size::<T>(len);
            let n_vecs = len / vec_size;
            let (cube_count, cube_dim) = launch_config_1d(n_vecs);
            unsafe {
                fill_kernel::launch_unchecked::<T, R>(
                    client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    vec.as_array_arg(),
                    value,
                    n_vecs as u32,
                );
            }
        }
        vec
    }

    /// Allocate a zero-initialized device vector of length `len` directly on device.
    pub fn zeros(client: &ComputeClient<R>, len: usize) -> Self {
        Self::fill(client, len, T::from_int(0))
    }

    /// Zero all elements of this device vector in-place without reallocating.
    pub(crate) fn fill_zero(&mut self, client: &ComputeClient<R>) {
        if self.len > 0 {
            let vec_size = best_vector_size::<T>(self.len);
            let n_vecs = self.len / vec_size;
            let (cube_count, cube_dim) = launch_config_1d(n_vecs);
            unsafe {
                fill_kernel::launch_unchecked::<T, R>(
                    client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    self.as_array_arg(),
                    T::from_int(0),
                    n_vecs as u32,
                );
            }
        }
    }

    /// Copy elements from `src` into `self` entirely on device (no host synchronization).
    pub fn copy_from(&mut self, client: &ComputeClient<R>, src: &Self) -> Result<()> {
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
        let vec_size = best_vector_size::<T>(self.len);
        let n_vecs = self.len / vec_size;
        let (cube_count, cube_dim) = launch_config_1d(n_vecs);
        unsafe {
            copy_kernel::launch_unchecked::<T, R>(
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

    /// Allocate a fresh device copy of this vector entirely on device (no host synchronization).
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Self {
        let out = Self::uninit(client, self.len);
        if self.len > 0 {
            let vec_size = best_vector_size::<T>(self.len);
            let n_vecs = self.len / vec_size;
            let (cube_count, cube_dim) = launch_config_1d(n_vecs);
            unsafe {
                copy_kernel::launch_unchecked::<T, R>(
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

/// Single scalar value residing in device memory.
///
/// Used so reductions (`dot`, `inf_norm`) and iterative solver step sizes (`alpha`, `beta`)
/// stay GPU-resident without forcing host-device synchronization.
pub struct DeviceScalar<R: Runtime, F: Float> {
    handle: Handle,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float> DeviceScalar<R, F> {
    /// Underlying CubeCL buffer handle (length 1).
    #[inline]
    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Construct a CubeCL [`ArrayArg`] of length 1 referencing this device scalar.
    #[inline]
    pub(crate) fn as_array_arg(&self) -> ArrayArg<R> {
        // SAFETY: `self.handle` was allocated with exactly 1 element of `F`.
        unsafe { ArrayArg::from_raw_parts(self.handle.clone(), 1) }
    }
}

impl<R: Runtime, F: Float + CubeElement> DeviceScalar<R, F> {
    /// Allocate a device scalar initialized to `value`.
    pub fn from_value(client: &ComputeClient<R>, value: F) -> Self {
        let handle = client.create_from_slice(F::as_bytes(&[value]));
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    /// Allocate a device scalar initialized to `0.0`.
    pub fn zero(client: &ComputeClient<R>) -> Self {
        Self::from_value(client, F::new(0.0))
    }

    /// Allocate an uninitialized device scalar.
    pub fn uninit(client: &ComputeClient<R>) -> Self {
        let handle = client.empty(size_of::<F>());
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    /// Overwrite the device scalar in-place from a host value.
    pub fn write_value(&mut self, client: &ComputeClient<R>, value: F) {
        self.handle = client.create_from_slice(F::as_bytes(&[value]));
    }

    /// Read the scalar value back to the host.
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<F> {
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = F::from_bytes(&bytes);
        slice
            .first()
            .copied()
            .ok_or_else(|| LibreSparseError::DeviceError("short scalar read".to_string()))
    }

    /// Overwrite the device scalar with `value` on device.
    pub fn set(&mut self, client: &ComputeClient<R>, value: F) {
        unsafe {
            fill_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                1,
                self.as_array_arg(),
                value,
                1u32,
            );
        }
    }

    /// Copy from another [`DeviceScalar`] on device without host synchronization.
    pub fn copy_from(&mut self, client: &ComputeClient<R>, src: &Self) {
        unsafe {
            copy_kernel::launch_unchecked::<F, R>(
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

    /// Allocate a fresh device copy of this scalar without host synchronization.
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Self {
        let mut out = Self::uninit(client);
        out.copy_from(client, self);
        out
    }
}

/// Sparse matrix in 0-based Compressed Sparse Row (CSR) format residing in device memory.
pub struct CsrMatrix<R: Runtime, F: Float> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    pattern_id: u64,
    is_sorted: bool,
    row_ptr: Handle,
    col_ind: Handle,
    values: Handle,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float> CsrMatrix<R, F> {
    /// Number of rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of stored non-zero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Structural sparsity-pattern fingerprint preserved across numeric value updates and casts.
    #[inline]
    pub fn pattern_id(&self) -> u64 {
        self.pattern_id
    }

    /// Returns `true` if every row's column indices are strictly ascending (sorted & duplicate-free).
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
    pub(crate) fn row_ptr_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.row_ptr.clone(), self.nrows + 1) }
    }

    #[inline]
    pub(crate) fn col_ind_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.col_ind.clone(), self.nnz.max(1)) }
    }

    #[inline]
    pub(crate) fn values_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.values.clone(), self.nnz.max(1)) }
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
            _marker: PhantomData,
        }
    }

    /// Copy only the sparsity pattern `(row_ptr, col_ind)` back to host memory without transferring
    /// numeric `values`.
    pub fn pattern_to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i32>, Vec<i32>)> {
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

impl<R: Runtime, F: Float + CubeElement> CsrMatrix<R, F> {
    /// Validate 0-based CSR arrays on the host and upload them to the device.
    ///
    /// # Validation rules
    /// - `row_ptr.len() == nrows + 1`
    /// - `row_ptr[0] == 0`
    /// - `row_ptr` is monotonically non-decreasing
    /// - `row_ptr[nrows] as usize == col_ind.len() == values.len()`
    /// - every `col_ind[k]` satisfies `0 <= col_ind[k] < ncols`
    pub fn from_host(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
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
            _marker: PhantomData,
        })
    }

    /// Validate and upload a 0-based CSR matrix whose host indices are `usize` (as in `sprs`,
    /// `faer`, or standard Rust collections).
    ///
    /// Returns [`LibreSparseError::InvalidCsr`] if any pointer or column index exceeds `i32::MAX`
    /// instead of silently truncating.
    pub fn from_host_usize(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        values: &[F],
    ) -> Result<Self> {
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

    /// Extract the main diagonal of a square CSR matrix on the device.
    ///
    /// Missing diagonal entries produce `0.0`; duplicate entries in the same row are summed.
    pub fn extract_diagonal(&self, client: &ComputeClient<R>) -> Result<DeviceVec<R, F>> {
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
                extract_diag_kernel::launch_unchecked::<F, R>(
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

    /// Copy `(row_ptr, col_ind, values)` back to host memory.
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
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

    /// Replace the non-zero values buffer in-place while preserving the validated CSR structure.
    pub fn update_values(&mut self, client: &ComputeClient<R>, values: &[F]) -> Result<()> {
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

    /// Replace the non-zero values buffer directly from a device-resident vector (zero host copy).
    pub fn update_values_device(
        &mut self,
        client: &ComputeClient<R>,
        values: &DeviceVec<R, F>,
    ) -> Result<()> {
        if values.len() != self.nnz {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrMatrix::update_values_device",
                expected: self.nnz,
                actual: values.len(),
            });
        }
        if self.nnz > 0 {
            let mut dst = DeviceVec::<R, F>::uninit(client, self.nnz);
            dst.copy_from(client, values)?;
            self.values = dst.handle;
        }
        Ok(())
    }

    /// Allocate a fresh device copy of this CSR matrix without host synchronization.
    ///
    /// Shares the immutable sparsity pattern (`row_ptr`, `col_ind`, `pattern_id`) and performs a
    /// device-to-device copy of `values`.
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Self {
        let values = if self.nnz > 0 {
            let dst = client.empty(self.nnz * core::mem::size_of::<F>());
            let (cc, cd) = launch_config_1d(self.nnz);
            unsafe {
                copy_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    1,
                    self.values_arg(),
                    ArrayArg::from_raw_parts(dst.clone(), self.nnz),
                    self.nnz as u32,
                );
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
            _marker: PhantomData,
        }
    }
}

#[cube(launch_unchecked)]
fn csr_add_diag_scalar_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &mut Array<F>,
    lambda: F,
    nrows_u32: u32,
) {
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
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &mut Array<F>,
    diag: &Array<F>,
    lambda: F,
    nrows_u32: u32,
) {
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
fn csr_scale_cols_kernel<F: Float>(
    col_ind: &Array<i32>,
    values: &mut Array<F>,
    scales: &Array<F>,
    nnz_u32: u32,
) {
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
fn csr_row_norms_sq_kernel<F: Float>(
    row_ptr: &Array<i32>,
    values: &Array<F>,
    out: &mut Array<F>,
    nrows_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nrows = nrows_u32 as usize;
    while row < nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut acc = F::new(0.0);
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
fn csr_cast_values_kernel<Src: Float, Dst: Float>(
    src: &Array<Src>,
    dst: &mut Array<Dst>,
    nnz_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    while idx < nnz {
        dst[idx] = Dst::cast_from(src[idx]);
        idx += stride;
    }
}

/// Add a diagonal damping shift in-place on device to existing diagonal entries of a square CSR
/// matrix: `A[i, i] <- A[i, i] + lambda * diag[i]` (or `A[i, i] + lambda` when `diag` is `None`).
pub fn csr_add_diagonal<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut CsrMatrix<R, F>,
    lambda: F,
    diag: Option<&DeviceVec<R, F>>,
) -> Result<()> {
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
                csr_add_diag_vec_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    d.as_array_arg(),
                    lambda,
                    n as u32,
                );
            }
        }
    } else if n > 0 && a.nnz() > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            csr_add_diag_scalar_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                lambda,
                n as u32,
            );
        }
    }
    Ok(())
}

/// Right-scale columns of a CSR matrix in-place on device: `A[i, j] <- A[i, j] * scales[j]`.
pub fn csr_scale_cols<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &mut CsrMatrix<R, F>,
    scales: &DeviceVec<R, F>,
) -> Result<()> {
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
            csr_scale_cols_kernel::launch_unchecked::<F, R>(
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

/// Compute squared Euclidean norm of every row of `a` on device: `out[i] = sum_j A[i, j]^2`.
///
/// Calling this on `A^T` produces exact squared column norms of `A` with zero atomics.
pub fn csr_row_norms_sq<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> DeviceVec<R, F> {
    let out = DeviceVec::<R, F>::uninit(client, a.nrows());
    if a.nrows() > 0 {
        let (cc, cd) = launch_config_1d(a.nrows());
        unsafe {
            csr_row_norms_sq_kernel::launch_unchecked::<F, R>(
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

/// Cast CSR matrix values from `Src` to `Dst` (e.g., `f64 -> f32`) on device, sharing the
/// validated `row_ptr` and `col_ind` buffers with zero index copy.
pub fn csr_cast_values<R: Runtime, Src: Float + CubeElement, Dst: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, Src>,
) -> CsrMatrix<R, Dst> {
    let nnz = a.nnz();
    let dst_vals = client.empty(nnz.max(1) * size_of::<Dst>());
    if nnz > 0 {
        let (cc, cd) = launch_config_1d(nnz);
        unsafe {
            csr_cast_values_kernel::launch_unchecked::<Src, Dst, R>(
                client,
                cc,
                cd,
                a.values_arg(),
                ArrayArg::from_raw_parts(dst_vals.clone(), nnz),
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

/// 64-bit-index CSR matrix on GPU (`row_ptr` of length `nrows + 1`, `col_ind` of length `nnz`),
/// enabling matrices whose `nnz` or dimensions exceed `i32::MAX` on 64-bit GPU backends
/// (CUDA / Vulkan) while remaining 100% portable on WebGPU/WGSL via split-`u32` buffer views.
#[derive(Debug)]
pub struct CsrMatrix64<R: Runtime, F: Float + CubeElement> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    is_sorted: bool,
    pattern_id: u64,
    row_ptr: Handle,
    col_ind: Handle,
    values: Handle,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement> CsrMatrix64<R, F> {
    /// Validate host 64-bit CSR arrays and upload them to the GPU.
    pub fn from_host(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i64],
        col_ind: &[i64],
        values: &[F],
    ) -> Result<Self> {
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
    #[allow(dead_code, clippy::too_many_arguments)]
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

    /// Promote a 32-bit [`CsrMatrix`] to a 64-bit [`CsrMatrix64`].
    pub fn from_csr32(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        let (rp32, ci32, vals) = a.to_host(client)?;
        let rp64: Vec<i64> = rp32.into_iter().map(i64::from).collect();
        let ci64: Vec<i64> = ci32.into_iter().map(i64::from).collect();
        Self::from_host(client, a.nrows(), a.ncols(), &rp64, &ci64, &vals)
    }

    /// Checked downcast from [`CsrMatrix64`] to a 32-bit [`CsrMatrix`], returning
    /// [`LibreSparseError::InvalidCsr`] if `nrows`, `ncols`, or `nnz` exceed `i32::MAX`.
    pub fn to_csr32(&self, client: &ComputeClient<R>) -> Result<CsrMatrix<R, F>> {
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

    /// Assemble a sorted, duplicate-summed [`CsrMatrix64`] from 64-bit COO triplets.
    pub fn from_coo_i64(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        rows: &[i64],
        cols: &[i64],
        values: &[F],
    ) -> Result<Self>
    where
        F: num_traits::Float,
    {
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

    /// Expand a host 64-bit triangular-only CSR matrix (`Uplo::Lower` or `Uplo::Upper`) into a
    /// full symmetric sorted [`CsrMatrix64`].
    pub fn from_symmetric_triangle_i64(
        client: &ComputeClient<R>,
        n: usize,
        uplo: Uplo,
        row_ptr: &[i64],
        col_ind: &[i64],
        values: &[F],
    ) -> Result<Self>
    where
        F: num_traits::Float,
    {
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

    /// Replace only the nonzero numerical values while preserving the sparsity pattern and
    /// `pattern_id` (enabling zero-reanalysis refactorization).
    pub fn update_values(&mut self, client: &ComputeClient<R>, values: &[F]) -> Result<()> {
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

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    #[inline]
    pub fn is_sorted(&self) -> bool {
        self.is_sorted
    }

    #[inline]
    pub fn pattern_id(&self) -> u64 {
        self.pattern_id
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn row_ptr_handle(&self) -> &Handle {
        &self.row_ptr
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn col_ind_handle(&self) -> &Handle {
        &self.col_ind
    }

    #[inline]
    pub(crate) fn values_handle(&self) -> &Handle {
        &self.values
    }

    #[inline]
    pub(crate) fn row_ptr_u32_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.row_ptr.clone(), (self.nrows + 1) * 2) }
    }

    #[inline]
    pub(crate) fn col_ind_u32_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.col_ind.clone(), self.nnz.max(1) * 2) }
    }

    #[inline]
    pub(crate) fn values_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.values.clone(), self.nnz.max(1)) }
    }

    /// Download only `(row_ptr, col_ind)` back to the host.
    pub fn pattern_to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i64>, Vec<i64>)> {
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

    /// Download `(row_ptr, col_ind, values)` back to the host.
    pub fn to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i64>, Vec<i64>, Vec<F>)> {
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

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> CsrMatrix<R, F> {
    /// Expand a host triangular-only CSR representation (either [`Uplo::Upper`] or
    /// [`Uplo::Lower`]) into a validated full symmetric [`CsrMatrix`] on device with
    /// sorted column indices.
    ///
    /// Entries outside the specified triangle are ignored; off-diagonal entries inside the
    /// triangle are mirrored to `(col, row)`.
    pub fn from_symmetric_triangle(
        client: &ComputeClient<R>,
        n: usize,
        uplo: Uplo,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<Self> {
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

