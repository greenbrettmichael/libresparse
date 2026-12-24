//! Ergonomic GPU context wrapper ([`GpuContext`]), backend/scalar trait aliases, and
//! synchronization helpers.
//!
//! ## `GpuContext` vs. Raw `ComputeClient`
//! All `libresparse` kernels accept CubeCL's `&ComputeClient<R>` directly so advanced callers
//! can integrate `libresparse` into an existing CubeCL application or drive multiple streams via
//! `StreamPool`. For typical applications, [`GpuContext`] wraps a `ComputeClient<R>` and
//! implements [`Deref`] (`Target = ComputeClient<R>`), providing:
//! - One-line backend initialization (`GpuContext::cuda_default()`, `GpuContext::wgpu()`,
//!   `GpuContext::wgpu_from_setup(...)`) without adding `cubecl` to `Cargo.toml`.
//! - Concise device-container constructors (`vec_from_slice`, `zeros`, `dense_from_col_major`,
//!   `csr_from_host`, `csr_from_coo`, complex and 64-bit CSR builders).
//! - Explicit device synchronization ([`GpuContext::sync`]) and non-blocking command-queue
//!   flushing ([`GpuContext::flush`]).

use core::ops::Deref;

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
/// Blanket-implemented for every `R: cubecl::prelude::Runtime`. Commonly used in generic
/// function signatures (e.g., `fn solve<R: Backend>(ctx: &GpuContext<R>)`) so downstream
/// crates do not need to import `cubecl` directly.
pub trait Backend: Runtime {}
impl<R: Runtime> Backend for R {}

/// Floating-point scalar type supported by `libresparse` GPU kernels (`f32` and `f64`).
///
/// Blanket-implemented for every type satisfying `cubecl::prelude::Float + CubeElement + num_traits::Float`.
/// Commonly used in generic solver and operator wrappers so callers can stay precision-agnostic
/// without depending directly on `cubecl` or `num_traits`.
pub trait Scalar: Float + CubeElement + num_traits::Float {}
impl<F: Float + CubeElement + num_traits::Float> Scalar for F {}

/// Thin ergonomic wrapper around a CubeCL [`ComputeClient`].
///
/// Commonly created once per GPU device at application startup (e.g., via `GpuContext::cuda_default()`
/// or `GpuContext::wgpu()`) and passed by shared reference (`&ctx`) to every `libresparse` solver
/// and BLAS/SpBLAS call. Because `GpuContext<R>` implements [`Deref`] with
/// `Target = ComputeClient<R>`, `&ctx` coerces seamlessly wherever a `&ComputeClient<R>` is
/// expected, while also offering convenient device-container constructors and synchronization
/// helpers without requiring a direct `cubecl` dependency.
#[derive(Clone)]
pub struct GpuContext<R: Runtime> {
    client: ComputeClient<R>,
}

impl<R: Runtime> core::fmt::Debug for GpuContext<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuContext").finish_non_exhaustive()
    }
}

impl<R: Runtime> GpuContext<R> {
    /// Wraps an existing CubeCL [`ComputeClient`] in a [`GpuContext`].
    ///
    /// # Parameters
    /// - `client`: Existing CubeCL [`ComputeClient`] for runtime `R`.
    ///
    /// # Returns
    /// A [`GpuContext`] owning `client`.
    #[inline]
    pub fn from_client(client: ComputeClient<R>) -> Self {
        Self { client }
    }

    /// Borrows the underlying CubeCL [`ComputeClient`].
    ///
    /// # Parameters
    /// - `self`: Reference to this GPU context.
    ///
    /// # Returns
    /// Shared reference to the wrapped [`ComputeClient`].
    #[inline]
    pub fn client(&self) -> &ComputeClient<R> {
        &self.client
    }

    /// Consumes this [`GpuContext`] and returns the underlying CubeCL [`ComputeClient`].
    ///
    /// # Parameters
    /// - `self`: Owned GPU context to unwrap.
    ///
    /// # Returns
    /// The underlying [`ComputeClient`].
    #[inline]
    pub fn into_client(self) -> ComputeClient<R> {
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
        self.client.memory_cleanup();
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
    pub fn vec_from_slice<T: CubePrimitive + CubeElement>(&self, data: &[T]) -> DeviceVec<R, T> {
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
    pub fn zeros<T: Numeric + CubeElement>(&self, len: usize) -> DeviceVec<R, T> {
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
    pub fn fill<T: Numeric + CubeElement>(&self, len: usize, value: T) -> DeviceVec<R, T> {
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
    pub fn scalar<F: Float + CubeElement>(&self, value: F) -> DeviceScalar<R, F> {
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
    ) -> Result<DenseMatrix<R, F>> {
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
    ) -> Result<DenseMatrix<R, F>> {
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
    ) -> DenseMatrix<R, F> {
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
    ) -> Result<CsrMatrix<R, F>> {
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
    ) -> Result<CsrMatrix<R, F>> {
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
    ) -> Result<CsrMatrix<R, F>> {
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
    ) -> Result<CsrMatrix<R, F>> {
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
    pub fn complex_vec_from_slice<F: Scalar>(
        &self,
        data: &[Complex<F>],
    ) -> ComplexDeviceVec<R, F> {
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
    pub fn complex_zeros<F: Scalar>(&self, len: usize) -> ComplexDeviceVec<R, F> {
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
    ) -> Result<ComplexDenseMatrix<R, F>> {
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
    ) -> ComplexDenseMatrix<R, F> {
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
    ) -> Result<ComplexCsrMatrix<R, F>> {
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
    ) -> Result<crate::types::CsrMatrix64<R, F>> {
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
    ) -> Result<crate::types::CsrMatrix64<R, F>> {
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
/// - `client`: CubeCL [`ComputeClient`] whose active stream/queue is synchronized.
///
/// # Returns
/// `Ok(())` once all queued device operations have finished.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if the underlying runtime reports a device or
/// execution error during synchronization.
pub fn sync_device<R: Runtime>(client: &ComputeClient<R>) -> Result<()> {
    cubecl::future::block_on(client.sync())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))
}

impl<R: Runtime> Deref for GpuContext<R> {
    type Target = ComputeClient<R>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.client
    }
}

impl<R: Runtime> From<ComputeClient<R>> for GpuContext<R> {
    #[inline]
    fn from(client: ComputeClient<R>) -> Self {
        Self::from_client(client)
    }
}

#[cfg(feature = "cuda")]
impl GpuContext<cubecl::cuda::CudaRuntime> {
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

#[cfg(feature = "wgpu")]
impl GpuContext<cubecl::wgpu::WgpuRuntime> {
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
    /// # Parameters
    /// - `device`: Target [`cubecl::wgpu::WgpuDevice`] selector (e.g., discrete GPU, integrated
    ///   GPU, or explicit adapter index).
    ///
    /// # Returns
    /// A WGPU [`GpuContext`] bound to `device`.
    pub fn wgpu_device(device: cubecl::wgpu::WgpuDevice) -> Self {
        Self::from_client(cubecl::wgpu::WgpuRuntime::client(&device))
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
        let dev = cubecl::wgpu::init_device(setup, cubecl::wgpu::RuntimeOptions::default());
        Self::from_client(cubecl::wgpu::WgpuRuntime::client(&dev))
    }

    /// Initializes a fresh WGPU [`GpuContext`] and returns both the context and its underlying
    /// [`cubecl::wgpu::WgpuSetup`] exposing the shared `wgpu::Device` and `wgpu::Queue`.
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
        let setup = cubecl::wgpu::init_setup::<cubecl::wgpu::AutoGraphicsApi>(
            &dev,
            cubecl::wgpu::RuntimeOptions::default(),
        );
        let ctx = Self::from_client(cubecl::wgpu::WgpuRuntime::client(&dev));
        (ctx, setup)
    }
}
