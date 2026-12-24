//! Ergonomic GPU context wrapper and backend/scalar trait aliases.

use core::ops::Deref;

use cubecl::prelude::*;

use crate::complex::{Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec};
use crate::dense::DenseMatrix;
use crate::descriptors::Uplo;
use crate::error::{LibreSparseError, Result};
use crate::radix_sort::coo_to_csr;
use crate::types::{CsrMatrix, DeviceScalar, DeviceVec};

/// Marker trait for any CubeCL GPU backend supported by `libresparse`.
pub trait Backend: Runtime {}
impl<R: Runtime> Backend for R {}

/// Floating-point scalar type supported by `libresparse` GPU kernels (`f32`, `f64`).
pub trait Scalar: Float + CubeElement + num_traits::Float {}
impl<F: Float + CubeElement + num_traits::Float> Scalar for F {}

/// Thin ergonomic wrapper around a CubeCL [`ComputeClient<R>`].
///
/// Implements [`Deref<Target = ComputeClient<R>>`], so `&ctx` can be passed directly anywhere a
/// `&ComputeClient<R>` is expected, while providing one-line backend initialization and
/// device-container constructors without needing a direct `cubecl` dependency.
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
    /// Wrap an existing CubeCL [`ComputeClient<R>`].
    #[inline]
    pub fn from_client(client: ComputeClient<R>) -> Self {
        Self { client }
    }

    /// Borrow the underlying CubeCL [`ComputeClient<R>`].
    #[inline]
    pub fn client(&self) -> &ComputeClient<R> {
        &self.client
    }

    /// Consume the context and return the underlying CubeCL [`ComputeClient<R>`].
    #[inline]
    pub fn into_client(self) -> ComputeClient<R> {
        self.client
    }

    /// Release unused cached buffers back to the device allocator.
    #[inline]
    pub fn memory_cleanup(&self) {
        self.client.memory_cleanup();
    }

    /// Upload a host slice into a [`DeviceVec<R, T>`].
    #[inline]
    pub fn vec_from_slice<T: CubePrimitive + CubeElement>(&self, data: &[T]) -> DeviceVec<R, T> {
        DeviceVec::from_slice(&self.client, data)
    }

    /// Allocate a zero-initialized [`DeviceVec<R, T>`] of length `len`.
    #[inline]
    pub fn zeros<T: Numeric + CubeElement>(&self, len: usize) -> DeviceVec<R, T> {
        DeviceVec::zeros(&self.client, len)
    }

    /// Allocate a [`DeviceVec<R, T>`] of length `len` filled with `value`.
    #[inline]
    pub fn fill<T: Numeric + CubeElement>(&self, len: usize, value: T) -> DeviceVec<R, T> {
        DeviceVec::fill(&self.client, len, value)
    }

    /// Upload a single host scalar into a [`DeviceScalar<R, F>`].
    #[inline]
    pub fn scalar<F: Float + CubeElement>(&self, value: F) -> DeviceScalar<R, F> {
        DeviceScalar::from_value(&self.client, value)
    }

    /// Upload a column-major host slice into a [`DenseMatrix<R, F>`].
    #[inline]
    pub fn dense_from_col_major<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
        data: &[F],
    ) -> Result<DenseMatrix<R, F>> {
        DenseMatrix::from_col_major(&self.client, nrows, ncols, data)
    }

    /// Upload a row-major host slice into a [`DenseMatrix<R, F>`].
    #[inline]
    pub fn dense_from_row_major<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
        data: &[F],
    ) -> Result<DenseMatrix<R, F>> {
        DenseMatrix::from_row_major(&self.client, nrows, ncols, data)
    }

    /// Allocate a zero-initialized [`DenseMatrix<R, F>`].
    #[inline]
    pub fn dense_zeros<F: Float + CubeElement>(
        &self,
        nrows: usize,
        ncols: usize,
    ) -> DenseMatrix<R, F> {
        DenseMatrix::zeros(&self.client, nrows, ncols)
    }

    /// Validate and upload a host 0-based CSR matrix into a [`CsrMatrix<R, F>`].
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

    /// Validate and upload a host 0-based CSR matrix with `usize` indices into a [`CsrMatrix<R, F>`].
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

    /// Expand a host triangular-only CSR matrix into a full symmetric [`CsrMatrix<R, F>`].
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

    /// Assemble a sorted, duplicate-summed [`CsrMatrix<R, F>`] on GPU from host COO triplets.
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

    /// Upload a host slice of [`Complex<F>`] into a [`ComplexDeviceVec<R, F>`].
    #[inline]
    pub fn complex_vec_from_slice<F: Scalar>(
        &self,
        data: &[Complex<F>],
    ) -> ComplexDeviceVec<R, F> {
        ComplexDeviceVec::from_slice(&self.client, data)
    }

    /// Allocate a zero-initialized [`ComplexDeviceVec<R, F>`] of length `len`.
    #[inline]
    pub fn complex_zeros<F: Scalar>(&self, len: usize) -> ComplexDeviceVec<R, F> {
        ComplexDeviceVec::zeros(&self.client, len)
    }

    /// Upload a column-major host slice of [`Complex<F>`] into a [`ComplexDenseMatrix<R, F>`].
    #[inline]
    pub fn complex_dense_from_col_major<F: Scalar>(
        &self,
        nrows: usize,
        ncols: usize,
        data: &[Complex<F>],
    ) -> Result<ComplexDenseMatrix<R, F>> {
        ComplexDenseMatrix::from_col_major(&self.client, nrows, ncols, data)
    }

    /// Allocate a zero-initialized [`ComplexDenseMatrix<R, F>`].
    #[inline]
    pub fn complex_dense_zeros<F: Scalar>(
        &self,
        nrows: usize,
        ncols: usize,
    ) -> ComplexDenseMatrix<R, F> {
        ComplexDenseMatrix::zeros(&self.client, nrows, ncols)
    }

    /// Validate and upload a host 0-based complex CSR matrix into a [`ComplexCsrMatrix<R, F>`].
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

    /// Validate and upload a host 0-based 64-bit CSR matrix into a [`crate::CsrMatrix64`].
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

    /// Assemble a sorted, duplicate-summed 64-bit [`crate::CsrMatrix64`] from host 64-bit COO triplets.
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

    /// Block the host thread until all previously submitted GPU work on this context has completed.
    pub fn sync(&self) -> Result<()> {
        sync_device(&self.client)
    }

    /// Flush all queued GPU commands to the underlying device stream without blocking for completion.
    pub fn flush(&self) -> Result<()> {
        self.client
            .flush()
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))
    }
}

/// Block the host thread until all previously submitted GPU work on `client` has completed.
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
    /// Initialize a CUDA context on device `0`.
    pub fn cuda_default() -> Self {
        Self::cuda(0)
    }

    /// Initialize a CUDA context on device `device_index`.
    pub fn cuda(device_index: usize) -> Self {
        let device = cubecl::cuda::CudaDevice::new(device_index);
        Self::from_client(cubecl::cuda::CudaRuntime::client(&device))
    }
}

#[cfg(feature = "wgpu")]
impl GpuContext<cubecl::wgpu::WgpuRuntime> {
    /// Initialize a WebGPU / Vulkan SPIR-V context on the default adapter.
    pub fn wgpu() -> Self {
        Self::wgpu_device(cubecl::wgpu::WgpuDevice::default())
    }

    /// Initialize a WebGPU / Vulkan SPIR-V context on the default adapter.
    pub fn wgpu_default() -> Self {
        Self::wgpu()
    }

    /// Initialize a WebGPU / Vulkan SPIR-V context on an explicit [`cubecl::wgpu::WgpuDevice`].
    pub fn wgpu_device(device: cubecl::wgpu::WgpuDevice) -> Self {
        Self::from_client(cubecl::wgpu::WgpuRuntime::client(&device))
    }

    /// Attach `libresparse` to an **externally created [`cubecl::wgpu::WgpuSetup`]** (sharing the
    /// caller's `wgpu::Device` and `wgpu::Queue` for zero-copy `wgpu::Buffer` interop).
    ///
    /// Note: call at most once per `WgpuSetup`, per `cubecl::wgpu::init_device` requirements.
    pub fn wgpu_from_setup(setup: cubecl::wgpu::WgpuSetup) -> Self {
        let dev = cubecl::wgpu::init_device(setup, cubecl::wgpu::RuntimeOptions::default());
        Self::from_client(cubecl::wgpu::WgpuRuntime::client(&dev))
    }

    /// Initialize a fresh WGPU context and return both the [`GpuContext`] and its underlying
    /// [`cubecl::wgpu::WgpuSetup`] (exposing the shared `wgpu::Device` and `wgpu::Queue`).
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
