//! Ergonomic GPU context wrapper ([`GpuContext`]), backend/scalar trait aliases, and
//! synchronization helpers.
//!
//! ## `GpuContext` vs. Raw `Client`
//! All `libresparse` kernels accept CubeCL's `&Client` directly so advanced callers
//! can integrate `libresparse` into an existing CubeCL application or drive multiple streams via
//! `StreamPool`. For typical applications, [`GpuContext`] wraps a [`Client`] and
//! implements [`Deref`] (`Target = Client`), providing:
//! - One-line backend initialization (`GpuContext::cuda_default()`, `GpuContext::wgpu()`,
//!   `GpuContext::wgpu_from_setup(...)`) without adding `cubecl` to `Cargo.toml`.
//! - Concise device-container constructors (`vec_from_slice`, `zeros`, `dense_from_col_major`,
//!   `csr_from_host`, `csr_from_coo`, complex and 64-bit CSR builders).
//! - Explicit device synchronization ([`GpuContext::sync`]) and non-blocking command-queue
//!   flushing ([`GpuContext::flush`]).

use core::ops::Deref;

use cubecl::__private::Runtime;
use cubecl::prelude::*;

use crate::complex::{Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec};
use crate::dense::DenseMatrix;
use crate::descriptors::Uplo;
use crate::error::{LibreSparseError, Result};
use crate::radix_sort::coo_to_csr;
use crate::types::{CsrMatrix, DeviceScalar, DeviceVec};

/// Marker trait for any CubeCL GPU runtime backend supported by `libresparse` (such as
/// `CudaRuntime` or `WgpuRuntime`).
///
/// Blanket-implemented for every `R: Runtime` so downstream crates do not need to depend on
/// `cubecl` directly when writing backend-generic helper wrappers.
pub trait Backend: Runtime {}
impl<R: Runtime> Backend for R {}

/// Floating-point scalar type supported by `libresparse` GPU kernels (`f32` and `f64`).
///
/// Blanket-implemented for every type satisfying `cubecl::prelude::Float + CubeElement + num_traits::Float`.
/// Commonly used in generic solver and operator wrappers so callers can stay precision-agnostic
/// without depending directly on `cubecl` or `num_traits`.
pub trait Scalar: Float + CubeElement + num_traits::Float {}
impl<F: Float + CubeElement + num_traits::Float> Scalar for F {}

/// Thin ergonomic wrapper around a CubeCL [`Client`].
///
/// Commonly created once per GPU device at application startup (e.g., via `GpuContext::cuda_default()`
/// or `GpuContext::wgpu()`) and passed by shared reference (`&ctx`) to every `libresparse` solver
/// and BLAS/SpBLAS call. Because [`GpuContext`] implements [`Deref`] with
/// `Target = Client`, `&ctx` coerces seamlessly wherever a `&Client` is
/// expected, while also offering convenient device-container constructors and synchronization
/// helpers without requiring a direct `cubecl` dependency.
#[derive(Clone)]
pub struct GpuContext {
    client: Client,
}

impl core::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuContext").finish_non_exhaustive()
    }
}

impl GpuContext {
    /// Wraps an existing CubeCL [`Client`] in a [`GpuContext`].
    ///
    /// # Parameters
    /// - `client`: Existing CubeCL [`Client`].
    ///
    /// # Returns
    /// A [`GpuContext`] owning `client`.
    #[inline]
    pub fn from_client(client: Client) -> Self {
        Self { client }
    }

    /// Borrows the underlying CubeCL [`Client`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    ///
    /// # Returns
    /// Shared reference to the wrapped [`Client`].
    #[inline]
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Consumes this [`GpuContext`] and returns the underlying CubeCL [`Client`].
    ///
    /// # Parameters
    /// - `self`: Owned GPU context to unwrap.
    ///
    /// # Returns
    /// The underlying [`Client`].
    #[inline]
    pub fn into_client(self) -> Client {
        self.client
    }

    /// Releases unused pooled device buffers back to the underlying GPU allocator.
    ///
    /// Useful after dropping large temporary factorizations or workspaces when VRAM needs to
    /// be reclaimed by other GPU libraries sharing the same device.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    #[inline]
    pub fn memory_cleanup(&self) {
        let _ = self.client.memory_cleanup();
    }

    /// Uploads a host slice into a newly allocated [`DeviceVec`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `data`: Contiguous host slice of elements to upload (may be empty).
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `data.len()` residing in device memory.
    #[inline]
    pub fn vec_from_slice<T: CubePrimitive + CubeElement>(&self, data: &[T]) -> DeviceVec<T> {
        DeviceVec::from_slice(&self.client, data)
    }

    /// Allocates a zero-initialized [`DeviceVec`] of length `len` directly on the GPU.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `len`: Number of elements to allocate and zero-fill.
    ///
    /// # Returns
    /// A zero-initialized [`DeviceVec`] of length `len` in device memory.
    #[inline]
    pub fn zeros<T: Numeric + CubeElement>(&self, len: usize) -> DeviceVec<T> {
        DeviceVec::zeros(&self.client, len)
    }

    /// Allocates a [`DeviceVec`] of length `len` filled with `value` directly on the GPU.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `len`: Number of elements to allocate.
    /// - `value`: Constant fill value written to every element on device.
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `len` filled with `value`.
    #[inline]
    pub fn fill<T: Numeric + CubeElement>(&self, len: usize, value: T) -> DeviceVec<T> {
        DeviceVec::fill(&self.client, len, value)
    }

    /// Uploads a single host floating-point value into a [`DeviceScalar`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `value`: Initial scalar value to upload.
    ///
    /// # Returns
    /// A [`DeviceScalar`] initialized to `value` in device memory.
    #[inline]
    pub fn scalar<F: Float + CubeElement>(&self, value: F) -> DeviceScalar<F> {
        DeviceScalar::from_value(&self.client, value)
    }

    /// Uploads a tightly packed column-major host slice into a [`DenseMatrix`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `data`: Host slice of length `nrows * ncols` stored in column-major order
    ///   (`data[row + col * nrows]`).
    ///
    /// # Returns
    /// A tightly packed (`ld == nrows`) column-major [`DenseMatrix`] on device.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows * ncols` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != nrows * ncols`.
    #[inline]
    pub fn dense_from_col_major<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
        data: &[F],
    ) -> Result<DenseMatrix<F>> {
        DenseMatrix::from_col_major(&self.client, nrows, ncols, data)
    }

    /// Uploads a row-major host slice into a column-major [`DenseMatrix`], transposing layout
    /// on the host during staging.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `data`: Host slice of length `nrows * ncols` stored in row-major order
    ///   (`data[row * ncols + col]`).
    ///
    /// # Returns
    /// A tightly packed (`ld == nrows`) column-major [`DenseMatrix`] on device.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows * ncols` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != nrows * ncols`.
    #[inline]
    pub fn dense_from_row_major<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
        data: &[F],
    ) -> Result<DenseMatrix<F>> {
        DenseMatrix::from_row_major(&self.client, nrows, ncols, data)
    }

    /// Allocates a zero-initialized tightly packed (`ld == nrows`) column-major [`DenseMatrix`]
    /// directly on the GPU.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    ///
    /// # Returns
    /// A zero-initialized [`DenseMatrix`] of shape `nrows × ncols` in device memory.
    #[inline]
    pub fn dense_zeros<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
    ) -> DenseMatrix<F> {
        DenseMatrix::zeros(&self.client, nrows, ncols)
    }

    /// Validates host 0-based 32-bit CSR arrays and uploads them into a [`CsrMatrix`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: Monotonically non-decreasing row offsets of length `nrows + 1` with
    ///   `row_ptr[0] == 0` and `row_ptr[nrows] == nnz`.
    /// - `col_ind`: 0-based column indices of length `nnz` in `0..ncols`.
    /// - `values`: Non-zero numeric values of length `nnz`.
    ///
    /// # Returns
    /// A validated [`CsrMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if any CSR structural or bounds check fails.
    #[inline]
    pub fn csr_from_host<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<CsrMatrix<F>> {
        CsrMatrix::from_host(&self.client, nrows, ncols, row_ptr, col_ind, values)
    }

    /// Validates host 0-based CSR arrays with `usize` indices and uploads them into a 32-bit
    /// [`CsrMatrix`].
    ///
    /// Rejects indices exceeding `i32::MAX` instead of silently truncating.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: 0-based row offsets of length `nrows + 1`.
    /// - `col_ind`: 0-based column indices of length `nnz`.
    /// - `values`: Non-zero numeric values of length `nnz`.
    ///
    /// # Returns
    /// A validated 32-bit [`CsrMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if any index exceeds `i32::MAX` or fails CSR
    /// structural validation.
    #[inline]
    pub fn csr_from_host_usize<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
        row_ptr: &[usize],
        col_ind: &[usize],
        values: &[F],
    ) -> Result<CsrMatrix<F>> {
        CsrMatrix::from_host_usize(&self.client, nrows, ncols, row_ptr, col_ind, values)
    }

    /// Expands a host triangular-only CSR matrix (`Uplo::Lower` or `Uplo::Upper`) into a full,
    /// canonically sorted symmetric [`CsrMatrix`] on device.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `n`: Dimension of the square `n × n` symmetric matrix.
    /// - `uplo`: Triangle supplied by the caller ([`Uplo::Lower`] or [`Uplo::Upper`]); entries
    ///   outside this triangle are ignored and off-diagonal entries inside it are mirrored.
    /// - `row_ptr`: 0-based CSR row offsets of length `n + 1`.
    /// - `col_ind`: 0-based CSR column indices matching `values`.
    /// - `values`: Non-zero numeric values matching `col_ind`.
    ///
    /// # Returns
    /// A full symmetric [`CsrMatrix`] with strictly ascending column indices per row and any
    /// duplicate coordinates deterministically summed.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if lengths are inconsistent or column indices
    /// are out of range `0..n`.
    #[inline]
    pub fn csr_from_symmetric_triangle<F: Scalar>(
        &self,
        n: usize,
        uplo: Uplo,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[F],
    ) -> Result<CsrMatrix<F>> {
        CsrMatrix::from_symmetric_triangle(&self.client, n, uplo, row_ptr, col_ind, values)
    }

    /// Assembles a sorted, duplicate-summed 0-based [`CsrMatrix`] on the GPU from host COO
    /// triplets `(rows, cols, values)` via portable radix sort.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `rows`: 0-based row indices in `0..nrows`.
    /// - `cols`: 0-based column indices in `0..ncols`, same length as `rows`.
    /// - `values`: Triplet values, same length as `rows`.
    ///
    /// # Returns
    /// A canonically sorted [`CsrMatrix`] with duplicate `(row, col)` triplets deterministically
    /// summed in ascending input order.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if array lengths disagree or any coordinate is out of
    ///   bounds.
    /// - [`LibreSparseError::DeviceError`] if reading back the unique-entry count from GPU fails.
    #[inline]
    pub fn csr_from_coo<F: Scalar>(
        &self,
        nrows: usize,
        ncols: usize,
        rows: &[i32],
        cols: &[i32],
        values: &[F],
    ) -> Result<CsrMatrix<F>> {
        coo_to_csr(&self.client, nrows, ncols, rows, cols, values)
    }

    /// Uploads a host slice of [`Complex`] scalars into a split-buffer [`ComplexDeviceVec`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `data`: Host slice of complex numbers (de-interleaved into separate real and imaginary
    ///   device buffers).
    ///
    /// # Returns
    /// A [`ComplexDeviceVec`] of length `data.len()` in device memory.
    #[inline]
    pub fn complex_vec_from_slice<F: Scalar>(&self, data: &[Complex<F>]) -> ComplexDeviceVec<F> {
        ComplexDeviceVec::from_slice(&self.client, data)
    }

    /// Allocates a zero-initialized [`ComplexDeviceVec`] of length `len` directly on the GPU.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `len`: Number of complex elements to allocate.
    ///
    /// # Returns
    /// A zero-initialized [`ComplexDeviceVec`] of length `len`.
    #[inline]
    pub fn complex_zeros<F: Scalar>(&self, len: usize) -> ComplexDeviceVec<F> {
        ComplexDeviceVec::zeros(&self.client, len)
    }

    /// Uploads a column-major host slice of [`Complex`] scalars into a [`ComplexDenseMatrix`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `data`: Column-major host slice of length `nrows * ncols`.
    ///
    /// # Returns
    /// A tightly packed column-major [`ComplexDenseMatrix`] on device.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `nrows * ncols` overflows `usize`.
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != nrows * ncols`.
    #[inline]
    pub fn complex_dense_from_col_major<F: Scalar>(
        &self,
        nrows: usize,
        ncols: usize,
        data: &[Complex<F>],
    ) -> Result<ComplexDenseMatrix<F>> {
        ComplexDenseMatrix::from_col_major(&self.client, nrows, ncols, data)
    }

    /// Allocates a zero-initialized column-major [`ComplexDenseMatrix`] directly on the GPU.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    ///
    /// # Returns
    /// A zero-initialized [`ComplexDenseMatrix`] of shape `nrows × ncols`.
    #[inline]
    pub fn complex_dense_zeros<F: Scalar>(
        &self,
        nrows: usize,
        ncols: usize,
    ) -> ComplexDenseMatrix<F> {
        ComplexDenseMatrix::zeros(&self.client, nrows, ncols)
    }

    /// Validates host 0-based complex CSR arrays and uploads them into a [`ComplexCsrMatrix`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: Monotonically non-decreasing 0-based row offsets of length `nrows + 1`.
    /// - `col_ind`: 0-based column indices of length `nnz` in `0..ncols`.
    /// - `values`: Complex non-zero values of length `nnz`.
    ///
    /// # Returns
    /// A validated [`ComplexCsrMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if CSR structural validation fails.
    #[inline]
    pub fn complex_csr_from_host<F: Scalar>(
        &self,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<ComplexCsrMatrix<F>> {
        ComplexCsrMatrix::from_host(&self.client, nrows, ncols, row_ptr, col_ind, values)
    }

    /// Validates host 0-based 64-bit CSR arrays and uploads them into a [`crate::CsrMatrix64`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: Monotonically non-decreasing 64-bit row offsets of length `nrows + 1` with
    ///   `row_ptr[0] == 0`.
    /// - `col_ind`: 0-based 64-bit column indices of length `nnz` in `0..ncols`.
    /// - `values`: Non-zero numeric values of length `nnz`.
    ///
    /// # Returns
    /// A validated 64-bit [`crate::CsrMatrix64`] residing in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if CSR structural or bounds checks fail.
    #[inline]
    pub fn csr64_from_host<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i64],
        col_ind: &[i64],
        values: &[F],
    ) -> Result<crate::types::CsrMatrix64<F>> {
        crate::types::CsrMatrix64::from_host(&self.client, nrows, ncols, row_ptr, col_ind, values)
    }

    /// Assembles a sorted, duplicate-summed 64-bit [`crate::CsrMatrix64`] from host 64-bit COO
    /// triplets `(rows, cols, values)`.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `rows`: 0-based 64-bit row indices in `0..nrows`.
    /// - `cols`: 0-based 64-bit column indices in `0..ncols`, same length as `rows`.
    /// - `values`: Triplet values, same length as `rows`.
    ///
    /// # Returns
    /// A canonically sorted 64-bit [`crate::CsrMatrix64`] with duplicate coordinates summed.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if slice lengths mismatch or any index is out
    /// of bounds.
    #[inline]
    pub fn csr64_from_coo<F: Scalar>(
        &self,
        nrows: usize,
        ncols: usize,
        rows: &[i64],
        cols: &[i64],
        values: &[F],
    ) -> Result<crate::types::CsrMatrix64<F>> {
        crate::types::CsrMatrix64::from_coo_i64(&self.client, nrows, ncols, rows, cols, values)
    }

    /// Blocks the calling host thread until all previously submitted GPU work on this context
    /// has completed.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    ///
    /// # Returns
    /// `Ok(())` once the device queue is completely drained.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if backend synchronization reports a device
    /// execution fault.
    pub fn sync(&self) -> Result<()> {
        sync_device(&self.client)
    }

    /// Reports whether the active GPU device and backend support native `f64` (FP64) compute.
    ///
    /// Returns `true` on NVIDIA CUDA, AMD HIP/ROCm, and Vulkan SPIR-V adapters that expose
    /// `shaderFloat64`, and `false` on WebGPU/WGSL, Apple Metal, or Vulkan adapters without
    /// hardware FP64 support.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    ///
    /// # Returns
    /// `true` if `f64` kernels can execute on this device; `false` otherwise.
    #[inline]
    pub fn supports_f64(&self) -> bool {
        self.client
            .properties()
            .features
            .supports_type(cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F64))
    }

    /// Flushes all queued GPU commands to the underlying device stream without blocking the
    /// host thread for completion.
    ///
    /// Useful for reducing launch latency before overlapping CPU work with asynchronous GPU
    /// execution.
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    ///
    /// # Returns
    /// `Ok(())` after flushing queued commands.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if the backend fails to submit queued work.
    pub fn flush(&self) -> Result<()> {
        self.client
            .flush()
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))
    }
}

/// Blocks the calling host thread until all previously submitted GPU work on `client` has
/// completed.
///
/// Commonly used around benchmarking timers, before inspecting zero-copy exported GPU buffers
/// from external CUDA/Vulkan/WGPU code, or to surface asynchronous GPU execution errors.
///
/// # Parameters
/// - `client`: CubeCL [`Client`] whose active stream/queue is synchronized.
///
/// # Returns
/// `Ok(())` once all queued device operations have finished.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if the underlying runtime reports a device or
/// execution error during synchronization.
pub fn sync_device(client: &Client) -> Result<()> {
    cubecl::future::block_on(client.sync())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))
}

/// Reports whether `client` supports native GPU compute kernels for scalar type `F`.
///
/// For `f32` (and non-`f64` element types), this constant-folds to `true` at compile time with
/// zero runtime overhead. For `f64`, it queries the device's hardware `FloatKind::F64`
/// (`shaderFloat64`) capability.
#[inline]
pub fn client_supports_float<F: 'static>(client: &Client) -> bool {
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>() {
        client
            .properties()
            .features
            .supports_type(cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F64))
    } else {
        true
    }
}

/// Validates that `client` supports native GPU compute kernels for scalar type `F`.
///
/// Returns [`LibreSparseError::UnsupportedPrecision`] when `F` is `f64` and the active GPU
/// device lacks hardware FP64 (`shaderFloat64`) support. Zero-cost for `f32`.
#[inline]
pub(crate) fn require_float_support<F: 'static>(client: &Client, op: &'static str) -> Result<()> {
    if !client_supports_float::<F>(client) {
        return Err(LibreSparseError::UnsupportedPrecision(format!(
            "{op}: f64 is not supported by the active GPU device (missing hardware shaderFloat64)"
        )));
    }
    Ok(())
}

/// Validates that every GPU rank in `ctx` supports native compute kernels for scalar type `F`.
#[inline]
pub(crate) fn require_mg_float_support<F: 'static>(
    ctx: &crate::distributed::MultiGpuContext,
    op: &'static str,
) -> Result<()> {
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>() && !ctx.supports_f64() {
        return Err(LibreSparseError::UnsupportedPrecision(format!(
            "{op}: f64 is not supported by one or more GPU devices in MultiGpuContext (missing hardware shaderFloat64)"
        )));
    }
    Ok(())
}

impl Deref for GpuContext {
    type Target = Client;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.client
    }
}

impl From<Client> for GpuContext {
    #[inline]
    fn from(client: Client) -> Self {
        Self::from_client(client)
    }
}

#[cfg(feature = "cuda")]
impl GpuContext {
    /// Initializes a CUDA [`GpuContext`] on default device `0`.
    ///
    /// # Returns
    /// A CUDA [`GpuContext`] bound to GPU ordinal `0`.
    pub fn cuda_default() -> Self {
        Self::cuda(0)
    }

    /// Initializes a CUDA [`GpuContext`] on the specified GPU ordinal.
    ///
    /// # Parameters
    /// - `device_index`: 0-based CUDA GPU device ordinal (must be `< cuda_device_count()`).
    ///
    /// # Returns
    /// A CUDA [`GpuContext`] bound to `device_index`.
    pub fn cuda(device_index: usize) -> Self {
        let device = cubecl::cuda::CudaDevice::new(device_index);
        Self::from_client(cubecl::cuda::CudaRuntime::client(&device))
    }
}

#[cfg(feature = "hip")]
impl GpuContext {
    /// Initializes an AMD HIP / ROCm [`GpuContext`] on default device `0`.
    ///
    /// # Returns
    /// A HIP [`GpuContext`] bound to AMD GPU ordinal `0`.
    pub fn hip_default() -> Self {
        Self::hip(0)
    }

    /// Initializes an AMD HIP / ROCm [`GpuContext`] on the specified GPU ordinal.
    ///
    /// # Parameters
    /// - `device_index`: 0-based AMD HIP GPU device ordinal.
    ///
    /// # Returns
    /// A HIP [`GpuContext`] bound to `device_index`.
    pub fn hip(device_index: usize) -> Self {
        let device = cubecl::hip::AmdDevice::new(device_index);
        Self::from_client(cubecl::hip::HipRuntime::client(&device))
    }
}

#[cfg(all(feature = "metal-native", target_vendor = "apple"))]
impl GpuContext {
    /// Initializes a native Apple Metal (`objc2-metal`) [`GpuContext`] on the default Metal GPU.
    ///
    /// Available on Apple platforms (`macOS`, `iOS`) when the `metal-native` feature is enabled.
    /// For cross-platform Metal MSL via `wgpu`, enable the `metal` (`wgpu-msl`) feature and use
    /// [`Self::wgpu`].
    ///
    /// # Returns
    /// A native Metal [`GpuContext`] bound to `MetalDevice::DefaultDevice`.
    pub fn metal_native_default() -> Self {
        Self::metal_native(cubecl::metal::MetalDevice::DefaultDevice)
    }

    /// Initializes a native Apple Metal (`objc2-metal`) [`GpuContext`] on an explicit
    /// [`cubecl::metal::MetalDevice`].
    ///
    /// # Parameters
    /// - `device`: Target [`cubecl::metal::MetalDevice`] selector.
    ///
    /// # Returns
    /// A native Metal [`GpuContext`] bound to `device`.
    pub fn metal_native(device: cubecl::metal::MetalDevice) -> Self {
        Self::from_client(cubecl::metal::MetalRuntime::client(&device))
    }
}

/// Default WGPU command-buffer batch size (`tasks_max`) for `libresparse`.
///
/// CubeCL 0.11 defaults to `32` dispatches per queue submission, which forces frequent
/// `vkQueueSubmit` / Metal command-buffer flushes and triggers `SubmissionLoad` blocking polls on
/// multi-dispatch linear algebra workloads (dense LU/QR, multifrontal sparse Cholesky/LDLᵀ/LU,
/// and iterative solvers issuing 100–600 dispatches per solve). Raising the default to `128`
/// eliminates 3×–5× command-submission overhead on Vulkan SPIR-V and WebGPU/WGSL while preserving
/// CPU/GPU pipelining and honoring any explicit `CUBECL_WGPU_MAX_TASKS` environment override.
#[cfg(feature = "wgpu")]
const DEFAULT_WGPU_MAX_TASKS: usize = 128;

#[cfg(feature = "wgpu")]
fn default_wgpu_runtime_options() -> cubecl::wgpu::RuntimeOptions {
    #[cfg(not(target_family = "wasm"))]
    if std::env::var_os("CUBECL_WGPU_MAX_TASKS").is_some() {
        return cubecl::wgpu::RuntimeOptions::default();
    }
    cubecl::wgpu::RuntimeOptions::with_tasks_max(Some(DEFAULT_WGPU_MAX_TASKS))
        .unwrap_or_else(|_| cubecl::wgpu::RuntimeOptions::default())
}

#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
fn ensure_wgpu_device_initialized(
    device: &cubecl::wgpu::WgpuDevice,
) -> Option<cubecl::wgpu::WgpuSetup> {
    use std::sync::{Mutex, OnceLock};

    if matches!(device.kind, cubecl::wgpu::WgpuDeviceKind::Existing(_)) {
        return None;
    }
    type Cache = Vec<(cubecl::wgpu::WgpuDevice, Option<cubecl::wgpu::WgpuSetup>)>;
    static INITIALIZED: OnceLock<Mutex<Cache>> = OnceLock::new();
    let seen = INITIALIZED.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = seen.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, setup)) = guard.iter().find(|(d, _)| d == device) {
        return setup.clone();
    }
    let setup = cubecl::wgpu::try_init_setup::<cubecl::wgpu::AutoGraphicsApi>(
        device,
        default_wgpu_runtime_options(),
    )
    .ok();
    guard.push((device.clone(), setup.clone()));
    setup
}

#[cfg(feature = "wgpu")]
impl GpuContext {
    /// Initializes a WebGPU / Vulkan SPIR-V / Metal / DX12 [`GpuContext`] on the default adapter.
    ///
    /// # Returns
    /// A WGPU [`GpuContext`] bound to `WgpuDevice::default()`.
    pub fn wgpu() -> Self {
        Self::wgpu_device(cubecl::wgpu::WgpuDevice::default())
    }

    /// Alias for [`Self::wgpu`], initializing a WGPU [`GpuContext`] on the default adapter.
    ///
    /// # Returns
    /// A WGPU [`GpuContext`] bound to `WgpuDevice::default()`.
    pub fn wgpu_default() -> Self {
        Self::wgpu()
    }

    /// Initializes a WGPU [`GpuContext`] on an explicit [`cubecl::wgpu::WgpuDevice`].
    ///
    /// Registers the device with `tasks_max = 128` unless `CUBECL_WGPU_MAX_TASKS` is set or the
    /// device was already registered directly via CubeCL.
    ///
    /// # Parameters
    /// - `device`: Target [`cubecl::wgpu::WgpuDevice`] selector (e.g., discrete GPU, integrated
    ///   GPU, or explicit adapter index).
    ///
    /// # Returns
    /// A WGPU [`GpuContext`] bound to `device`.
    pub fn wgpu_device(device: cubecl::wgpu::WgpuDevice) -> Self {
        #[cfg(not(target_family = "wasm"))]
        let _ = ensure_wgpu_device_initialized(&device);
        Self::from_client(cubecl::wgpu::WgpuRuntime::<cubecl::wgpu::AutoCompiler>::client(&device))
    }

    /// Attaches `libresparse` to an **externally created [`cubecl::wgpu::WgpuSetup`]**, sharing
    /// the caller's `wgpu::Device` and `wgpu::Queue` for zero-copy `wgpu::Buffer` and Vulkan
    /// `VkBuffer` interoperability.
    ///
    /// Must be called at most once per `WgpuSetup`, per `cubecl::wgpu::init_device`
    /// requirements.
    ///
    /// # Parameters
    /// - `setup`: Caller-owned [`cubecl::wgpu::WgpuSetup`] containing the shared `wgpu::Instance`,
    ///   `wgpu::Adapter`, `wgpu::Device`, and `wgpu::Queue`.
    ///
    /// # Returns
    /// A WGPU [`GpuContext`] executing on the caller's `wgpu::Device` / `wgpu::Queue`.
    pub fn wgpu_from_setup(setup: cubecl::wgpu::WgpuSetup) -> Self {
        let dev = cubecl::wgpu::init_device(setup, default_wgpu_runtime_options());
        Self::from_client(cubecl::wgpu::WgpuRuntime::<cubecl::wgpu::AutoCompiler>::client(&dev))
    }

    /// Initializes (or reuses) the default WGPU [`GpuContext`] and returns both the context and
    /// its underlying [`cubecl::wgpu::WgpuSetup`] exposing the shared `wgpu::Device` and
    /// `wgpu::Queue`.
    ///
    /// Commonly used when an application lets `libresparse` select the default graphics adapter
    /// and then needs `&setup.device` / `&setup.queue` for zero-copy `wgpu::Buffer` interop
    /// (`vec_from_wgpu_buffer`, `vec_copy_to_wgpu_buffer`, `adopt_vk_buffer_as_wgpu`).
    ///
    /// # Returns
    /// A tuple `(ctx, setup)` containing the initialized [`GpuContext`] and its
    /// [`cubecl::wgpu::WgpuSetup`].
    #[cfg(not(target_family = "wasm"))]
    pub fn wgpu_with_setup() -> (Self, cubecl::wgpu::WgpuSetup) {
        let dev = cubecl::wgpu::WgpuDevice::default();
        let setup = ensure_wgpu_device_initialized(&dev).unwrap_or_else(|| {
            cubecl::wgpu::init_setup::<cubecl::wgpu::AutoGraphicsApi>(
                &dev,
                default_wgpu_runtime_options(),
            )
        });
        let ctx = Self::from_client(
            cubecl::wgpu::WgpuRuntime::<cubecl::wgpu::AutoCompiler>::client(&dev),
        );
        (ctx, setup)
    }
}

/// Returns `true` when `client` is backed by CUDA or HIP (where workgroup barriers already order
/// CTA-local global memory writes without a device-wide `sync_storage()` / `__threadfence()`).
pub(crate) fn is_cuda_or_hip(client: &Client) -> bool {
    let service = client.service_id().service;
    #[cfg(feature = "cuda")]
    if service
        == core::any::TypeId::of::<<cubecl::cuda::CudaRuntime as cubecl::__private::Runtime>::Server>(
        )
    {
        return true;
    }
    #[cfg(feature = "hip")]
    if service
        == core::any::TypeId::of::<<cubecl::hip::HipRuntime as cubecl::__private::Runtime>::Server>(
        )
    {
        return true;
    }
    let _ = service;
    false
}
