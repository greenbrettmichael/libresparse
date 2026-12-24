//! Zero-copy external GPU buffer export and zero-host-roundtrip device-to-device (D2D)
//! interoperability for CUDA (`CUdeviceptr`), WebGPU (`wgpu::Buffer` + shared `WgpuSetup`),
//! and Vulkan (`VkBuffer`).
//!
//! ## Zero-Copy Export (`CudaBufferView` / `WgpuBufferView`)
//! `libresparse` device containers (`DeviceVec`, `DenseMatrix`, `CsrMatrix`, `CsrMatrix64`,
//! `ComplexDeviceVec`, `ComplexDenseMatrix`) can expose their live GPU allocations directly to
//! external libraries — such as PyTorch, JAX, CuPy (via DLPack or `__cuda_array_interface__`),
//! Ceres GPU, custom CUDA kernels, or external Vulkan/WGPU compute and render pipelines — with
//! **zero copies and zero host round-trips** via pinned RAII resource views.
//!
//! Exporting a view synchronizes pending CubeCL kernels on the container's stream so external
//! consumers immediately see up-to-date bytes, and holds an internal CubeCL resource guard so
//! CubeCL's memory pool cannot reclaim or reuse the GPU allocation until the view is dropped.
//!
//! ## Zero-Host-Roundtrip D2D Import & Write-Back
//! Caller-owned external GPU buffers (`CUdeviceptr`, `wgpu::Buffer`, `VkBuffer`) can be
//! imported into `libresparse` containers or written back directly on the GPU via
//! `cuMemcpyDtoD_v2` (CUDA) or `wgpu::CommandEncoder::copy_buffer_to_buffer` (WGPU/Vulkan),
//! completely avoiding PCIe/host staging transfers.

#[cfg(any(feature = "cuda", feature = "wgpu"))]
use core::any::Any;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
use core::mem::size_of;

#[cfg(any(feature = "cuda", feature = "wgpu"))]
use cubecl::prelude::*;

#[cfg(feature = "cuda")]
use crate::complex::{ComplexDenseMatrix, ComplexDeviceVec};
#[cfg(any(feature = "cuda", feature = "wgpu"))]
use crate::context::sync_device;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
use crate::dense::DenseMatrix;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
use crate::error::{LibreSparseError, Result};
#[cfg(any(feature = "cuda", feature = "wgpu"))]
use crate::types::{CsrMatrix, CsrMatrix64, DeviceVec};

// ============================================================================
// Cross-Backend DLPack-Compatible GPU Buffer Descriptor
// ============================================================================

/// Kind of external GPU memory handle carried by [`GpuBufferDesc`].
///
/// Uses `#[repr(i32)]` so descriptors can cross C/FFI boundaries (e.g., Python/C++ DLPack
/// bridges) without wrapper translation.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMemoryKind {
    /// Raw NVIDIA CUDA device pointer (`CUdeviceptr`, stored in `handle` as `u64`, with
    /// `offset_bytes == 0` because the pointer is already offset-adjusted).
    CudaDevicePtr = 0,
    /// Pointer to a pinned `wgpu::Buffer` handle (`offset_bytes` gives the byte offset inside
    /// the underlying `wgpu::Buffer` slab).
    WgpuBuffer = 1,
    /// Raw Vulkan `VkBuffer` handle (`ash::vk::Buffer` encoded as `u64`).
    VulkanBuffer = 2,
}

/// C-ABI / DLPack-compatible descriptor for an exported GPU memory slice.
///
/// Commonly constructed via `CudaBufferView::as_desc` or `WgpuBufferView::as_desc` and passed
/// across FFI to PyTorch, JAX, CuPy, Ceres GPU, or custom C++/Vulkan/CUDA kernels. The
/// descriptor remains valid only while the originating RAII view guard (`CudaBufferView` or
/// `WgpuBufferView`) is kept alive.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuBufferDesc {
    /// External memory handle kind ([`GpuMemoryKind::CudaDevicePtr`],
    /// [`GpuMemoryKind::WgpuBuffer`], or [`GpuMemoryKind::VulkanBuffer`]).
    pub kind: GpuMemoryKind,
    /// Device ordinal (CUDA GPU index, or `0` for WGPU/Vulkan).
    pub device_id: i32,
    /// Raw handle value (`CUdeviceptr` on CUDA, `VkBuffer` on Vulkan, or `*const wgpu::Buffer`
    /// cast to `u64` on WGPU).
    pub handle: u64,
    /// Byte offset from the start of the underlying allocation (`0` for offset-adjusted CUDA
    /// device pointers; sub-allocation offset on WGPU/Vulkan).
    pub offset_bytes: u64,
    /// Valid accessible byte length of this exported slice.
    pub size_bytes: u64,
}

// ============================================================================
// CUDA Zero-Copy Export & Zero-Host-Roundtrip D2D Interop
// ============================================================================

#[cfg(feature = "cuda")]
mod cuda_driver {
    use core::ffi::{c_char, c_int, c_void};
    use std::sync::OnceLock;

    use crate::error::{LibreSparseError, Result};

    pub type CuResult = c_int;
    pub const CUDA_SUCCESS: CuResult = 0;

    type FnCuInit = unsafe extern "C" fn(u32) -> CuResult;
    type FnCuCtxGetCurrent = unsafe extern "C" fn(*mut *mut c_void) -> CuResult;
    type FnCuCtxSetCurrent = unsafe extern "C" fn(*mut c_void) -> CuResult;
    type FnCuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut *mut c_void, c_int) -> CuResult;
    type FnCuMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> CuResult;
    type FnCuMemFree = unsafe extern "C" fn(u64) -> CuResult;
    type FnCuMemcpyDtoD = unsafe extern "C" fn(u64, u64, usize) -> CuResult;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(u64, *const c_void, usize) -> CuResult;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, u64, usize) -> CuResult;
    type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;

    pub struct CudaDriverApi {
        pub init: FnCuInit,
        pub ctx_get_current: FnCuCtxGetCurrent,
        pub ctx_set_current: FnCuCtxSetCurrent,
        pub device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
        pub mem_alloc: FnCuMemAlloc,
        pub mem_free: FnCuMemFree,
        pub memcpy_dtod: FnCuMemcpyDtoD,
        pub memcpy_htod: FnCuMemcpyHtoD,
        pub memcpy_dtoh: FnCuMemcpyDtoH,
        pub ctx_synchronize: FnCuCtxSynchronize,
    }

    #[cfg(unix)]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    #[cfg(unix)]
    fn load_symbol(lib: *mut c_void, name: &[u8]) -> Result<*mut c_void> {
        let ptr = unsafe { dlsym(lib, name.as_ptr().cast::<c_char>()) };
        if ptr.is_null() {
            let s = core::str::from_utf8(&name[..name.len().saturating_sub(1)]).unwrap_or("?");
            return Err(LibreSparseError::DeviceError(format!(
                "failed to resolve CUDA driver symbol `{s}`"
            )));
        }
        Ok(ptr)
    }

    #[cfg(unix)]
    fn init_api() -> Result<CudaDriverApi> {
        const RTLD_LAZY: c_int = 1;
        let candidates: [&[u8]; 2] = [b"libcuda.so.1\0", b"libcuda.so\0"];
        let mut lib: *mut c_void = core::ptr::null_mut();
        for cand in candidates {
            lib = unsafe { dlopen(cand.as_ptr().cast::<c_char>(), RTLD_LAZY) };
            if !lib.is_null() {
                break;
            }
        }
        if lib.is_null() {
            return Err(LibreSparseError::DeviceError(
                "failed to dlopen libcuda.so.1 for CUDA D2D buffer interop".into(),
            ));
        }
        unsafe {
            Ok(CudaDriverApi {
                init: core::mem::transmute::<*mut c_void, FnCuInit>(load_symbol(
                    lib,
                    b"cuInit\0",
                )?),
                ctx_get_current: core::mem::transmute::<*mut c_void, FnCuCtxGetCurrent>(
                    load_symbol(lib, b"cuCtxGetCurrent\0")?,
                ),
                ctx_set_current: core::mem::transmute::<*mut c_void, FnCuCtxSetCurrent>(
                    load_symbol(lib, b"cuCtxSetCurrent\0")?,
                ),
                device_primary_ctx_retain: core::mem::transmute::<
                    *mut c_void,
                    FnCuDevicePrimaryCtxRetain,
                >(load_symbol(
                    lib,
                    b"cuDevicePrimaryCtxRetain\0",
                )?),
                mem_alloc: core::mem::transmute::<*mut c_void, FnCuMemAlloc>(load_symbol(
                    lib,
                    b"cuMemAlloc_v2\0",
                )?),
                mem_free: core::mem::transmute::<*mut c_void, FnCuMemFree>(load_symbol(
                    lib,
                    b"cuMemFree_v2\0",
                )?),
                memcpy_dtod: core::mem::transmute::<*mut c_void, FnCuMemcpyDtoD>(load_symbol(
                    lib,
                    b"cuMemcpyDtoD_v2\0",
                )?),
                memcpy_htod: core::mem::transmute::<*mut c_void, FnCuMemcpyHtoD>(load_symbol(
                    lib,
                    b"cuMemcpyHtoD_v2\0",
                )?),
                memcpy_dtoh: core::mem::transmute::<*mut c_void, FnCuMemcpyDtoH>(load_symbol(
                    lib,
                    b"cuMemcpyDtoH_v2\0",
                )?),
                ctx_synchronize: core::mem::transmute::<*mut c_void, FnCuCtxSynchronize>(
                    load_symbol(lib, b"cuCtxSynchronize\0")?,
                ),
            })
        }
    }

    #[cfg(not(unix))]
    fn init_api() -> Result<CudaDriverApi> {
        Err(LibreSparseError::DeviceError(
            "dynamic CUDA driver D2D loader is currently implemented for Unix platforms".into(),
        ))
    }

    static API: OnceLock<core::result::Result<CudaDriverApi, String>> = OnceLock::new();

    /// Ensure the calling thread has a current CUDA context (binding the device 0 primary context
    /// if CubeCL initialized CUDA on a separate worker thread).
    pub fn ensure_context(drv: &CudaDriverApi) -> Result<()> {
        let mut ctx: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { (drv.ctx_get_current)(&mut ctx) };
        if rc == CUDA_SUCCESS && !ctx.is_null() {
            return Ok(());
        }
        let rc_init = unsafe { (drv.init)(0) };
        check(rc_init, "cuInit")?;
        let mut primary: *mut c_void = core::ptr::null_mut();
        let rc_retain = unsafe { (drv.device_primary_ctx_retain)(&mut primary, 0) };
        check(rc_retain, "cuDevicePrimaryCtxRetain")?;
        let rc_set = unsafe { (drv.ctx_set_current)(primary) };
        check(rc_set, "cuCtxSetCurrent")?;
        Ok(())
    }

    pub fn api() -> Result<&'static CudaDriverApi> {
        let drv = API
            .get_or_init(|| init_api().map_err(|e| format!("{e}")))
            .as_ref()
            .map_err(|msg| LibreSparseError::DeviceError(msg.clone()))?;
        ensure_context(drv)?;
        Ok(drv)
    }

    #[inline]
    pub fn check(code: CuResult, op: &str) -> Result<()> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(LibreSparseError::DeviceError(format!(
                "CUDA driver call `{op}` failed with error code {code}"
            )))
        }
    }
}

/// Pinned zero-copy RAII view of a CUDA GPU allocation owned by `libresparse`.
///
/// Commonly used to hand live `libresparse` buffers directly to PyTorch, JAX, CuPy (via
/// DLPack or `__cuda_array_interface__`), Ceres GPU, cuSPARSE/cuSOLVER, or custom CUDA C++
/// kernels without copying data through host memory.
///
/// While this guard is alive, CubeCL's memory allocator will not reclaim or reuse the
/// underlying device memory. External callers must finish all GPU work referencing
/// [`Self::cu_device_ptr`] (and synchronize their CUDA stream if different from CubeCL's)
/// before dropping this view or launching further `libresparse` kernels on the container.
#[cfg(feature = "cuda")]
pub struct CudaBufferView {
    ptr: u64,
    size_bytes: u64,
    device_id: i32,
    _guard: Box<dyn Any + Send>,
}

#[cfg(feature = "cuda")]
impl core::fmt::Debug for CudaBufferView {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaBufferView")
            .field("ptr", &format_args!("0x{:x}", self.ptr))
            .field("size_bytes", &self.size_bytes)
            .field("device_id", &self.device_id)
            .finish()
    }
}

#[cfg(feature = "cuda")]
impl CudaBufferView {
    /// Returns the raw CUDA device pointer (`CUdeviceptr`), already adjusted for any CubeCL
    /// sub-allocation offset.
    ///
    /// # Parameters
    /// - `self`: Reference to this pinned [`CudaBufferView`].
    ///
    /// # Returns
    /// Offset-adjusted `CUdeviceptr` as `u64`.
    #[inline]
    pub fn cu_device_ptr(&self) -> u64 {
        self.ptr
    }

    /// Returns the valid accessible byte length of the exported GPU slice.
    ///
    /// # Parameters
    /// - `self`: Reference to this pinned [`CudaBufferView`].
    ///
    /// # Returns
    /// Accessible length in bytes.
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.size_bytes
    }

    /// Returns the CUDA device ordinal on which this buffer resides.
    ///
    /// # Parameters
    /// - `self`: Reference to this pinned [`CudaBufferView`].
    ///
    /// # Returns
    /// 0-based CUDA device ordinal.
    #[inline]
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Builds a C-ABI / DLPack-compatible [`GpuBufferDesc`] describing this pinned CUDA slice.
    ///
    /// The returned descriptor is valid only for the lifetime of `self`.
    ///
    /// # Parameters
    /// - `self`: Reference to this pinned [`CudaBufferView`].
    ///
    /// # Returns
    /// A [`GpuBufferDesc`] with `kind = GpuMemoryKind::CudaDevicePtr` and `offset_bytes = 0`.
    #[inline]
    pub fn as_desc(&self) -> GpuBufferDesc {
        GpuBufferDesc {
            kind: GpuMemoryKind::CudaDevicePtr,
            device_id: self.device_id,
            handle: self.ptr,
            offset_bytes: 0,
            size_bytes: self.size_bytes,
        }
    }
}

#[cfg(feature = "cuda")]
fn export_cuda_handle_unsynced(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    handle: &cubecl::server::Handle,
    logical_bytes: u64,
) -> Result<CudaBufferView> {
    let managed = client
        .get_resource(handle.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("get_resource failed: {e:?}")))?;
    let ptr = managed.resource().ptr;
    let alloc_bytes = managed.resource().size;
    Ok(CudaBufferView {
        ptr,
        size_bytes: logical_bytes.min(alloc_bytes),
        device_id: 0,
        _guard: Box::new(managed),
    })
}

#[cfg(feature = "cuda")]
fn export_cuda_handle(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    handle: &cubecl::server::Handle,
    logical_bytes: u64,
) -> Result<CudaBufferView> {
    // Ensure any pending CubeCL kernels on this buffer are visible to external consumers.
    sync_device(client)?;
    export_cuda_handle_unsynced(client, handle, logical_bytes)
}

/// Exports a [`DeviceVec`] as a zero-copy pinned [`CudaBufferView`] (`CUdeviceptr`).
///
/// Synchronizes `client` before returning so any pending CubeCL kernels writing to `v` are
/// visible to external CUDA consumers.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `v`.
/// - `v`: Device vector to expose without copying.
///
/// # Returns
/// A pinned [`CudaBufferView`] covering `v.len() * size_of::<T>()` bytes.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if synchronizing `client` or pinning the CubeCL
/// resource fails.
#[cfg(feature = "cuda")]
pub fn vec_as_cuda_view<T: CubePrimitive + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    v: &DeviceVec<cubecl::cuda::CudaRuntime, T>,
) -> Result<CudaBufferView> {
    export_cuda_handle(client, v.handle(), (v.len() * size_of::<T>()) as u64)
}

/// Crate-internal unsynced export for callers that have already synchronized `client`.
#[cfg(feature = "cuda")]
pub(crate) fn vec_as_cuda_view_unsynced<T: CubePrimitive + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    v: &DeviceVec<cubecl::cuda::CudaRuntime, T>,
) -> Result<CudaBufferView> {
    export_cuda_handle_unsynced(client, v.handle(), (v.len() * size_of::<T>()) as u64)
}

/// Exports a column-major [`DenseMatrix`] as a zero-copy pinned [`CudaBufferView`]
/// (`CUdeviceptr`).
///
/// Synchronizes `client` before returning. The exported buffer uses column-major layout with
/// leading dimension `m.ld()` and exposes `m.nrows() * m.ncols() * size_of::<F>()` bytes
/// (clamped to the underlying allocation size; intended for tightly packed `ld == nrows`
/// matrices).
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `m`.
/// - `m`: Column-major [`DenseMatrix`] to expose without copying.
///
/// # Returns
/// A pinned [`CudaBufferView`] referencing `m`'s backing CUDA memory.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if synchronizing `client` or pinning the CubeCL
/// resource fails.
#[cfg(feature = "cuda")]
pub fn dense_as_cuda_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    m: &DenseMatrix<cubecl::cuda::CudaRuntime, F>,
) -> Result<CudaBufferView> {
    export_cuda_handle(
        client,
        m.handle(),
        (m.nrows() * m.ncols() * size_of::<F>()) as u64,
    )
}

/// Exports a 32-bit [`CsrMatrix`]'s non-zero `values` buffer as a zero-copy pinned
/// [`CudaBufferView`] (`CUdeviceptr`).
///
/// Synchronizes `client` before returning. Useful for updating or reading sparse numerical
/// entries directly from external CUDA code while preserving the CSR sparsity pattern.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `a`.
/// - `a`: Sparse [`CsrMatrix`] whose `values` buffer is exported.
///
/// # Returns
/// A pinned [`CudaBufferView`] covering `a.nnz() * size_of::<F>()` bytes.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if synchronizing `client` or pinning the CubeCL
/// resource fails.
#[cfg(feature = "cuda")]
pub fn csr_values_as_cuda_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    a: &CsrMatrix<cubecl::cuda::CudaRuntime, F>,
) -> Result<CudaBufferView> {
    export_cuda_handle(client, a.values_handle(), (a.nnz() * size_of::<F>()) as u64)
}

/// Exports a 64-bit [`CsrMatrix64`]'s non-zero `values` buffer as a zero-copy pinned
/// [`CudaBufferView`] (`CUdeviceptr`).
///
/// Synchronizes `client` before returning.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `a`.
/// - `a`: 64-bit sparse [`CsrMatrix64`] whose `values` buffer is exported.
///
/// # Returns
/// A pinned [`CudaBufferView`] covering `a.nnz() * size_of::<F>()` bytes.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if synchronizing `client` or pinning the CubeCL
/// resource fails.
#[cfg(feature = "cuda")]
pub fn csr64_values_as_cuda_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    a: &CsrMatrix64<cubecl::cuda::CudaRuntime, F>,
) -> Result<CudaBufferView> {
    export_cuda_handle(client, a.values_handle(), (a.nnz() * size_of::<F>()) as u64)
}

/// Exports a [`ComplexDeviceVec`]'s split `(re, im)` device buffers as a pair of zero-copy
/// pinned [`CudaBufferView`]s.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `v`.
/// - `v`: Complex device vector whose real and imaginary arrays are exported.
///
/// # Returns
/// A tuple `(re_view, im_view)` of pinned [`CudaBufferView`]s, each covering
/// `v.len() * size_of::<F>()` bytes.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if synchronizing `client` or pinning either
/// buffer fails.
#[cfg(feature = "cuda")]
pub fn complex_vec_as_cuda_views<F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    v: &ComplexDeviceVec<cubecl::cuda::CudaRuntime, F>,
) -> Result<(CudaBufferView, CudaBufferView)> {
    Ok((
        vec_as_cuda_view(client, v.re())?,
        vec_as_cuda_view(client, v.im())?,
    ))
}

/// Exports a [`ComplexDenseMatrix`]'s split `(re, im)` column-major device buffers as a pair
/// of zero-copy pinned [`CudaBufferView`]s.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `m`.
/// - `m`: Complex dense matrix whose real and imaginary arrays are exported.
///
/// # Returns
/// A tuple `(re_view, im_view)` of pinned [`CudaBufferView`]s, each covering
/// `m.nrows() * m.ncols() * size_of::<F>()` bytes.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if synchronizing `client` or pinning either
/// buffer fails.
#[cfg(feature = "cuda")]
pub fn complex_dense_as_cuda_views<F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    m: &ComplexDenseMatrix<cubecl::cuda::CudaRuntime, F>,
) -> Result<(CudaBufferView, CudaBufferView)> {
    Ok((
        dense_as_cuda_view(client, m.re())?,
        dense_as_cuda_view(client, m.im())?,
    ))
}

/// Allocates raw CUDA device memory via `cuMemAlloc_v2` for external interop workflows and
/// tests.
///
/// Allocates at least `4` bytes when `bytes == 0`. Caller is responsible for freeing the
/// returned pointer with [`cuda_device_free`].
///
/// # Parameters
/// - `bytes`: Minimum number of bytes to allocate on the active CUDA context.
///
/// # Returns
/// A non-null raw CUDA device pointer (`CUdeviceptr` as `u64`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if loading `libcuda`, binding the CUDA context,
/// or calling `cuMemAlloc_v2` fails.
#[cfg(feature = "cuda")]
pub fn cuda_device_alloc(bytes: usize) -> Result<u64> {
    let drv = cuda_driver::api()?;
    let mut ptr: u64 = 0;
    let rc = unsafe { (drv.mem_alloc)(&mut ptr, bytes.max(4)) };
    cuda_driver::check(rc, "cuMemAlloc_v2")?;
    Ok(ptr)
}

/// Frees raw CUDA device memory previously allocated on the active CUDA context via
/// `cuMemFree_v2`.
///
/// Passing `dev_ptr == 0` is a safe no-op.
///
/// # Parameters
/// - `dev_ptr`: Raw `CUdeviceptr` returned by [`cuda_device_alloc`] (or `0`).
///
/// # Returns
/// `Ok(())` after freeing the allocation.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if loading the CUDA driver API or calling
/// `cuMemFree_v2` fails.
///
/// # Safety
/// - `dev_ptr` must be either `0` or a valid CUDA device pointer allocated on the active CUDA
///   context that has not already been freed.
/// - No live kernels or views may access `dev_ptr` concurrently or after this call.
#[cfg(feature = "cuda")]
pub unsafe fn cuda_device_free(dev_ptr: u64) -> Result<()> {
    if dev_ptr == 0 {
        return Ok(());
    }
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.mem_free)(dev_ptr) };
    cuda_driver::check(rc, "cuMemFree_v2")
}

/// Performs a zero-host-roundtrip GPU-to-GPU memory copy via `cuMemcpyDtoD_v2`.
///
/// Passing `bytes == 0` is a no-op.
///
/// # Parameters
/// - `dst_ptr`: Destination `CUdeviceptr` in CUDA device memory.
/// - `src_ptr`: Source `CUdeviceptr` in CUDA device memory.
/// - `bytes`: Number of bytes to copy from `src_ptr` to `dst_ptr`.
///
/// # Returns
/// `Ok(())` after `cuMemcpyDtoD_v2` succeeds.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `bytes > 0` and either pointer is `0`, or if
/// loading the CUDA driver API or calling `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `dst_ptr` must be a valid writable CUDA device pointer with at least `bytes` accessible
///   on the active CUDA context.
/// - `src_ptr` must be a valid readable CUDA device pointer with at least `bytes` accessible
///   on the active CUDA context.
/// - The source and destination byte ranges must not overlap, and no concurrent GPU kernels
///   may race on either range.
#[cfg(feature = "cuda")]
pub unsafe fn cuda_memcpy_dtod(dst_ptr: u64, src_ptr: u64, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    if dst_ptr == 0 || src_ptr == 0 {
        return Err(LibreSparseError::DeviceError(
            "null CUdeviceptr passed to cuda_memcpy_dtod".into(),
        ));
    }
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.memcpy_dtod)(dst_ptr, src_ptr, bytes) };
    cuda_driver::check(rc, "cuMemcpyDtoD_v2")
}

/// Copies raw host bytes directly into a caller-owned `CUdeviceptr` via `cuMemcpyHtoD_v2`.
///
/// # Parameters
/// - `dst_ptr`: Destination `CUdeviceptr` in CUDA device memory.
/// - `src`: Source byte slice in host memory (no-op if empty).
///
/// # Returns
/// `Ok(())` after `cuMemcpyHtoD_v2` succeeds.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if loading the CUDA driver API or calling
/// `cuMemcpyHtoD_v2` fails.
///
/// # Safety
/// - `dst_ptr` must be a valid writable CUDA device pointer with at least `src.len()` bytes
///   accessible on the active CUDA context.
/// - No concurrent GPU kernel may race on `[dst_ptr, dst_ptr + src.len())`.
#[cfg(feature = "cuda")]
pub unsafe fn cuda_memcpy_htod(dst_ptr: u64, src: &[u8]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.memcpy_htod)(dst_ptr, src.as_ptr().cast(), src.len()) };
    cuda_driver::check(rc, "cuMemcpyHtoD_v2")
}

/// Copies raw bytes from a caller-owned `CUdeviceptr` into host memory via `cuMemcpyDtoH_v2`.
///
/// # Parameters
/// - `dst`: Destination mutable byte slice in host memory (no-op if empty).
/// - `src_ptr`: Source `CUdeviceptr` in CUDA device memory.
///
/// # Returns
/// `Ok(())` after `cuMemcpyDtoH_v2` succeeds.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if loading the CUDA driver API or calling
/// `cuMemcpyDtoH_v2` fails.
///
/// # Safety
/// - `src_ptr` must be a valid readable CUDA device pointer with at least `dst.len()` bytes
///   accessible on the active CUDA context.
/// - Any prior GPU kernels writing to `[src_ptr, src_ptr + dst.len())` must have completed
///   or be synchronized on the default stream.
#[cfg(feature = "cuda")]
pub unsafe fn cuda_memcpy_dtoh(dst: &mut [u8], src_ptr: u64) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.memcpy_dtoh)(dst.as_mut_ptr().cast(), src_ptr, dst.len()) };
    cuda_driver::check(rc, "cuMemcpyDtoH_v2")
}

/// Synchronizes the active CUDA context via `cuCtxSynchronize`, blocking the calling host
/// thread until all previously submitted CUDA work across all streams in the context finishes.
///
/// # Returns
/// `Ok(())` once the CUDA context is idle.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if loading the CUDA driver API or calling
/// `cuCtxSynchronize` fails.
#[cfg(feature = "cuda")]
pub fn cuda_ctx_synchronize() -> Result<()> {
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.ctx_synchronize)() };
    cuda_driver::check(rc, "cuCtxSynchronize")
}

/// Imports a caller-owned CUDA device buffer (`CUdeviceptr`) into a newly allocated
/// [`DeviceVec`] via GPU-to-GPU `cuMemcpyDtoD_v2` with **zero host round-trips**.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] on the same GPU device as `src_dev_ptr`.
/// - `src_dev_ptr`: Source `CUdeviceptr` pointing to `len` contiguous elements of `T`.
/// - `len`: Number of elements of type `T` to copy.
///
/// # Returns
/// A newly allocated [`DeviceVec`] of length `len` populated from `src_dev_ptr`.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `len > 0` and `src_dev_ptr == 0`, or if
/// CubeCL synchronization, resource pinning, or `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `src_dev_ptr` must point to at least `len * size_of::<T>()` readable bytes in CUDA device
///   memory on the same CUDA device/context as `client`, initialized as valid bit patterns of
///   type `T`.
/// - External producers writing to `src_dev_ptr` must have finished before this call.
#[cfg(feature = "cuda")]
pub unsafe fn vec_from_cuda_ptr<T: Numeric + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    src_dev_ptr: u64,
    len: usize,
) -> Result<DeviceVec<cubecl::cuda::CudaRuntime, T>> {
    let mut dst = DeviceVec::<cubecl::cuda::CudaRuntime, T>::zeros(client, len);
    unsafe { vec_copy_from_cuda_ptr(client, src_dev_ptr, &mut dst)? };
    Ok(dst)
}

/// Copies directly on the GPU from a caller-owned `CUdeviceptr` into an existing [`DeviceVec`]
/// via `cuMemcpyDtoD_v2` with **zero host round-trips**.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `dst`.
/// - `src_dev_ptr`: Source `CUdeviceptr` holding `dst.len()` elements of type `T`.
/// - `dst`: Destination [`DeviceVec`] overwritten in-place.
///
/// # Returns
/// `Ok(())` after the D2D copy completes (no-op if `dst.is_empty()`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `dst` is non-empty and `src_dev_ptr == 0`, or
/// if synchronization, resource pinning, or `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `src_dev_ptr` must point to at least `dst.len() * size_of::<T>()` readable bytes on the
///   same CUDA device as `client`, with valid `T` representations.
/// - `src_dev_ptr` must not alias `dst`'s backing buffer.
#[cfg(feature = "cuda")]
pub unsafe fn vec_copy_from_cuda_ptr<T: CubePrimitive + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    src_dev_ptr: u64,
    dst: &mut DeviceVec<cubecl::cuda::CudaRuntime, T>,
) -> Result<()> {
    let bytes = dst.len() * size_of::<T>();
    if bytes == 0 {
        return Ok(());
    }
    let view = vec_as_cuda_view(client, dst)?;
    unsafe { cuda_memcpy_dtod(view.cu_device_ptr(), src_dev_ptr, bytes) }
}

/// Copies directly on the GPU from a [`DeviceVec`] into a caller-owned `CUdeviceptr` via
/// `cuMemcpyDtoD_v2` with **zero host round-trips**.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `src`.
/// - `src`: Source [`DeviceVec`] residing in device memory.
/// - `dst_dev_ptr`: Destination `CUdeviceptr` with room for `src.len()` elements of type `T`.
///
/// # Returns
/// `Ok(())` after the D2D copy completes (no-op if `src.is_empty()`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `src` is non-empty and `dst_dev_ptr == 0`, or
/// if synchronization, resource pinning, or `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `dst_dev_ptr` must point to at least `src.len() * size_of::<T>()` writable bytes on the
///   same CUDA device as `client`.
/// - `dst_dev_ptr` must not alias `src`'s backing buffer.
#[cfg(feature = "cuda")]
pub unsafe fn vec_copy_to_cuda_ptr<T: CubePrimitive + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    src: &DeviceVec<cubecl::cuda::CudaRuntime, T>,
    dst_dev_ptr: u64,
) -> Result<()> {
    let bytes = src.len() * size_of::<T>();
    if bytes == 0 {
        return Ok(());
    }
    let view = vec_as_cuda_view(client, src)?;
    unsafe { cuda_memcpy_dtod(dst_dev_ptr, view.cu_device_ptr(), bytes) }
}

/// Imports a caller-owned tightly packed column-major CUDA device buffer (`CUdeviceptr`) into
/// a newly allocated [`DenseMatrix`] via GPU-to-GPU `cuMemcpyDtoD_v2` with **zero host
/// round-trips**.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] on the same GPU device as `src_dev_ptr`.
/// - `nrows`: Number of matrix rows.
/// - `ncols`: Number of matrix columns.
/// - `src_dev_ptr`: Source `CUdeviceptr` storing `nrows * ncols` elements in tightly packed
///   column-major order (`ld == nrows`).
///
/// # Returns
/// A tightly packed column-major [`DenseMatrix`] of shape `nrows × ncols` in device memory.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `nrows * ncols > 0` and `src_dev_ptr == 0`,
/// or if synchronization, resource pinning, or `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `src_dev_ptr` must point to at least `nrows * ncols * size_of::<F>()` readable bytes on
///   the same CUDA device as `client`, storing valid `F` values in column-major order.
#[cfg(feature = "cuda")]
pub unsafe fn dense_from_cuda_ptr<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    nrows: usize,
    ncols: usize,
    src_dev_ptr: u64,
) -> Result<DenseMatrix<cubecl::cuda::CudaRuntime, F>> {
    let mut dst = DenseMatrix::<cubecl::cuda::CudaRuntime, F>::zeros(client, nrows, ncols);
    unsafe { dense_copy_from_cuda_ptr(client, src_dev_ptr, &mut dst)? };
    Ok(dst)
}

/// Copies directly on the GPU from a caller-owned tightly packed column-major `CUdeviceptr`
/// into an existing [`DenseMatrix`] (`ld == nrows`) via `cuMemcpyDtoD_v2`.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `dst`.
/// - `src_dev_ptr`: Source `CUdeviceptr` storing `dst.nrows() * dst.ncols()` column-major
///   elements of type `F`.
/// - `dst`: Destination tightly packed [`DenseMatrix`] overwritten in-place.
///
/// # Returns
/// `Ok(())` after the D2D copy completes (no-op if `dst.is_empty()`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `dst` is non-empty and `src_dev_ptr == 0`, or
/// if synchronization, resource pinning, or `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `src_dev_ptr` must point to at least `dst.nrows() * dst.ncols() * size_of::<F>()`
///   readable bytes on the same CUDA device as `client`, and must not alias `dst`.
/// - `dst` should be tightly packed (`dst.ld() == dst.nrows()`).
#[cfg(feature = "cuda")]
pub unsafe fn dense_copy_from_cuda_ptr<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    src_dev_ptr: u64,
    dst: &mut DenseMatrix<cubecl::cuda::CudaRuntime, F>,
) -> Result<()> {
    let bytes = dst.nrows() * dst.ncols() * size_of::<F>();
    if bytes == 0 {
        return Ok(());
    }
    let view = dense_as_cuda_view(client, dst)?;
    unsafe { cuda_memcpy_dtod(view.cu_device_ptr(), src_dev_ptr, bytes) }
}

/// Copies directly on the GPU from a tightly packed column-major [`DenseMatrix`]
/// (`ld == nrows`) into a caller-owned `CUdeviceptr` via `cuMemcpyDtoD_v2`.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `src`.
/// - `src`: Source tightly packed column-major [`DenseMatrix`].
/// - `dst_dev_ptr`: Destination `CUdeviceptr` with room for `src.nrows() * src.ncols()`
///   elements of type `F`.
///
/// # Returns
/// `Ok(())` after the D2D copy completes (no-op if `src.is_empty()`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `src` is non-empty and `dst_dev_ptr == 0`, or
/// if synchronization, resource pinning, or `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `dst_dev_ptr` must point to at least `src.nrows() * src.ncols() * size_of::<F>()`
///   writable bytes on the same CUDA device as `client`, and must not alias `src`.
/// - `src` should be tightly packed (`src.ld() == src.nrows()`).
#[cfg(feature = "cuda")]
pub unsafe fn dense_copy_to_cuda_ptr<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    src: &DenseMatrix<cubecl::cuda::CudaRuntime, F>,
    dst_dev_ptr: u64,
) -> Result<()> {
    let bytes = src.nrows() * src.ncols() * size_of::<F>();
    if bytes == 0 {
        return Ok(());
    }
    let view = dense_as_cuda_view(client, src)?;
    unsafe { cuda_memcpy_dtod(dst_dev_ptr, view.cu_device_ptr(), bytes) }
}

/// Updates a 32-bit [`CsrMatrix`]'s non-zero values directly from a caller-owned `CUdeviceptr`
/// on the GPU with **zero host round-trips**.
///
/// Preserves `a.pattern_id()` and sparsity structure so previously analyzed sparse direct
/// solvers (`SparseCholesky`, `SparseLdlt`, `SparseLu`, `SparseQr`) can immediately call
/// `factorize` without repeating symbolic analysis.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `a`.
/// - `a`: Target [`CsrMatrix`] whose `values` array is overwritten in-place.
/// - `src_values_dev_ptr`: Source `CUdeviceptr` holding `a.nnz()` elements of type `F`.
///
/// # Returns
/// `Ok(())` after the D2D copy completes (no-op if `a.nnz() == 0`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `a.nnz() > 0` and `src_values_dev_ptr == 0`,
/// or if synchronization, resource pinning, or `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `src_values_dev_ptr` must point to at least `a.nnz() * size_of::<F>()` readable bytes on
///   the same CUDA device as `client` and must not alias `a`'s values buffer.
#[cfg(feature = "cuda")]
pub unsafe fn csr_update_values_from_cuda_ptr<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    a: &mut CsrMatrix<cubecl::cuda::CudaRuntime, F>,
    src_values_dev_ptr: u64,
) -> Result<()> {
    let bytes = a.nnz() * size_of::<F>();
    if bytes == 0 {
        return Ok(());
    }
    let view = csr_values_as_cuda_view(client, a)?;
    unsafe { cuda_memcpy_dtod(view.cu_device_ptr(), src_values_dev_ptr, bytes) }
}

/// Updates a 64-bit [`CsrMatrix64`]'s non-zero values directly from a caller-owned
/// `CUdeviceptr` on the GPU with **zero host round-trips**, preserving `pattern_id`.
///
/// # Parameters
/// - `client`: CUDA [`ComputeClient`] owning `a`.
/// - `a`: Target 64-bit [`CsrMatrix64`] whose `values` array is overwritten in-place.
/// - `src_values_dev_ptr`: Source `CUdeviceptr` holding `a.nnz()` elements of type `F`.
///
/// # Returns
/// `Ok(())` after the D2D copy completes (no-op if `a.nnz() == 0`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if `a.nnz() > 0` and `src_values_dev_ptr == 0`,
/// or if synchronization, resource pinning, or `cuMemcpyDtoD_v2` fails.
///
/// # Safety
/// - `src_values_dev_ptr` must point to at least `a.nnz() * size_of::<F>()` readable bytes on
///   the same CUDA device as `client` and must not alias `a`'s values buffer.
#[cfg(feature = "cuda")]
pub unsafe fn csr64_update_values_from_cuda_ptr<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    a: &mut CsrMatrix64<cubecl::cuda::CudaRuntime, F>,
    src_values_dev_ptr: u64,
) -> Result<()> {
    let bytes = a.nnz() * size_of::<F>();
    if bytes == 0 {
        return Ok(());
    }
    let view = csr64_values_as_cuda_view(client, a)?;
    unsafe { cuda_memcpy_dtod(view.cu_device_ptr(), src_values_dev_ptr, bytes) }
}

// ============================================================================
// WGPU & Vulkan Zero-Copy Export + Zero-Host-Roundtrip D2D Interop
// ============================================================================

/// Pinned zero-copy view of a WebGPU / Vulkan (`wgpu::Buffer`) allocation owned by `libresparse`.
///
/// Represents an RAII guard holding CubeCL's managed resource handle pinned in memory so external
/// `wgpu` compute or render pipelines (e.g., Bevy, custom WGSL shaders, or Vulkan pipelines
/// sharing the same `wgpu::Device`) can bind [`Self::wgpu_buffer`] or [`Self::as_binding`]
/// directly with **zero copies and zero host round-trips**.
///
/// Dropping this guard releases CubeCL's memory-pool pin; callers must ensure all external GPU
/// commands referencing the buffer have finished executing before dropping the view.
#[cfg(feature = "wgpu")]
pub struct WgpuBufferView {
    buffer: wgpu::Buffer,
    offset: u64,
    size_bytes: u64,
    _guard: Box<dyn Any + Send>,
}

#[cfg(feature = "wgpu")]
impl core::fmt::Debug for WgpuBufferView {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WgpuBufferView")
            .field("offset", &self.offset)
            .field("size_bytes", &self.size_bytes)
            .finish()
    }
}

#[cfg(feature = "wgpu")]
impl WgpuBufferView {
    /// Returns a shared reference to the underlying `wgpu::Buffer`.
    ///
    /// Note that CubeCL may sub-allocate multiple logical tensors from a single slab buffer;
    /// always combine this buffer with [`Self::offset`] and [`Self::byte_len`] (or use
    /// [`Self::as_binding`]).
    ///
    /// # Parameters
    /// - `self`: Pinned [`WgpuBufferView`].
    ///
    /// # Returns
    /// A reference `&wgpu::Buffer` valid for the lifetime of `self`.
    #[inline]
    pub fn wgpu_buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Returns the starting byte offset of this slice inside [`Self::wgpu_buffer`].
    ///
    /// # Parameters
    /// - `self`: Pinned [`WgpuBufferView`].
    ///
    /// # Returns
    /// Starting byte offset (`u64`) within the backing `wgpu::Buffer`.
    #[inline]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Returns the accessible byte length of this pinned buffer slice.
    ///
    /// # Parameters
    /// - `self`: Pinned [`WgpuBufferView`].
    ///
    /// # Returns
    /// Accessible slice length in bytes (`u64`).
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.size_bytes
    }

    /// Constructs a ready-to-bind [`wgpu::BufferBinding`] covering `[offset, offset + size)`.
    ///
    /// The binding size is rounded up to a multiple of 4 bytes to satisfy WebGPU's storage-buffer
    /// alignment requirement.
    ///
    /// # Parameters
    /// - `self`: Pinned [`WgpuBufferView`].
    ///
    /// # Returns
    /// A [`wgpu::BufferBinding`] referencing this view's sub-range inside [`Self::wgpu_buffer`].
    #[inline]
    pub fn as_binding(&self) -> wgpu::BufferBinding<'_> {
        wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: self.offset,
            size: core::num::NonZeroU64::new(self.size_bytes.next_multiple_of(4)),
        }
    }

    /// Returns a backend-agnostic [`GpuBufferDesc`] describing this pinned `wgpu` buffer slice.
    ///
    /// The [`GpuBufferDesc::handle`] field stores the pointer address of `&self.buffer` cast to
    /// `u64`, which remains valid only while `self` is alive and unmoved.
    ///
    /// # Parameters
    /// - `self`: Pinned [`WgpuBufferView`].
    ///
    /// # Returns
    /// A [`GpuBufferDesc`] with `kind == GpuMemoryKind::WgpuBuffer`, `device_id == 0`,
    /// `offset_bytes == self.offset()`, and `size_bytes == self.byte_len()`.
    #[inline]
    pub fn as_desc(&self) -> GpuBufferDesc {
        GpuBufferDesc {
            kind: GpuMemoryKind::WgpuBuffer,
            device_id: 0,
            handle: (&self.buffer as *const wgpu::Buffer) as usize as u64,
            offset_bytes: self.offset,
            size_bytes: self.size_bytes,
        }
    }
}

#[cfg(feature = "wgpu")]
fn export_wgpu_handle(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    handle: &cubecl::server::Handle,
    logical_bytes: u64,
) -> Result<WgpuBufferView> {
    sync_device(client)?;
    let managed = client
        .get_resource(handle.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("get_resource failed: {e:?}")))?;
    let buffer = managed.resource().buffer.clone();
    let offset = managed.resource().offset;
    let alloc_bytes = managed.resource().size;
    Ok(WgpuBufferView {
        buffer,
        offset,
        size_bytes: logical_bytes.min(alloc_bytes),
        _guard: Box::new(managed),
    })
}

/// Exports a [`DeviceVec`] as a zero-copy pinned [`WgpuBufferView`].
///
/// Synchronizes pending CubeCL commands on `client` and pins `v`'s underlying `wgpu::Buffer`
/// slice so external `wgpu` pipelines can bind it directly with zero copies.
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] owning `v`.
/// - `v`: Device-resident [`DeviceVec`] of length `v.len()` and element type `T`.
///
/// # Returns
/// A pinned [`WgpuBufferView`] covering `v.len() * size_of::<T>()` bytes.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if device synchronization or CubeCL resource
/// extraction fails.
#[cfg(feature = "wgpu")]
pub fn vec_as_wgpu_view<T: CubePrimitive + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    v: &DeviceVec<cubecl::wgpu::WgpuRuntime, T>,
) -> Result<WgpuBufferView> {
    export_wgpu_handle(client, v.handle(), (v.len() * size_of::<T>()) as u64)
}

/// Exports a tightly packed column-major [`DenseMatrix`] as a zero-copy pinned [`WgpuBufferView`].
///
/// Synchronizes pending CubeCL commands on `client` and pins `m`'s underlying `wgpu::Buffer`
/// slice covering `m.nrows() * m.ncols() * size_of::<F>()` bytes.
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] owning `m`.
/// - `m`: Device-resident column-major [`DenseMatrix`].
///
/// # Returns
/// A pinned [`WgpuBufferView`] referencing `m`'s contiguous storage slice.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if device synchronization or CubeCL resource
/// extraction fails.
#[cfg(feature = "wgpu")]
pub fn dense_as_wgpu_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    m: &DenseMatrix<cubecl::wgpu::WgpuRuntime, F>,
) -> Result<WgpuBufferView> {
    export_wgpu_handle(
        client,
        m.handle(),
        (m.nrows() * m.ncols() * size_of::<F>()) as u64,
    )
}

/// Exports a 32-bit [`CsrMatrix`]'s non-zero `values` buffer as a zero-copy pinned
/// [`WgpuBufferView`].
///
/// Synchronizes pending CubeCL commands on `client` and pins the `values` slice (`a.nnz()`
/// elements of type `F`), allowing external `wgpu` shaders to read or update numeric matrix values
/// in-place while preserving sparsity structure.
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] owning `a`.
/// - `a`: Device-resident 32-bit [`CsrMatrix`].
///
/// # Returns
/// A pinned [`WgpuBufferView`] covering `a.nnz() * size_of::<F>()` bytes.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if device synchronization or CubeCL resource
/// extraction fails.
#[cfg(feature = "wgpu")]
pub fn csr_values_as_wgpu_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    a: &CsrMatrix<cubecl::wgpu::WgpuRuntime, F>,
) -> Result<WgpuBufferView> {
    export_wgpu_handle(client, a.values_handle(), (a.nnz() * size_of::<F>()) as u64)
}

/// Exports a 64-bit [`CsrMatrix64`]'s non-zero `values` buffer as a zero-copy pinned
/// [`WgpuBufferView`].
///
/// Synchronizes pending CubeCL commands on `client` and pins the `values` slice (`a.nnz()`
/// elements of type `F`).
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] owning `a`.
/// - `a`: Device-resident 64-bit [`CsrMatrix64`].
///
/// # Returns
/// A pinned [`WgpuBufferView`] covering `a.nnz() * size_of::<F>()` bytes.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if device synchronization or CubeCL resource
/// extraction fails.
#[cfg(feature = "wgpu")]
pub fn csr64_values_as_wgpu_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    a: &CsrMatrix64<cubecl::wgpu::WgpuRuntime, F>,
) -> Result<WgpuBufferView> {
    export_wgpu_handle(client, a.values_handle(), (a.nnz() * size_of::<F>()) as u64)
}

/// Execute a GPU-only buffer-to-buffer copy on `device`/`queue` with zero host round-trips.
///
/// WebGPU forbids `copy_buffer_to_buffer` when `src` and `dst` reference the same underlying
/// `wgpu::Buffer` (which can occur when CubeCL sub-allocates slices from a single slab). In that
/// case, this helper stages through a temporary GPU-only `COPY_SRC | COPY_DST` buffer in the same
/// command encoder, keeping all bytes strictly on GPU.
#[cfg(feature = "wgpu")]
#[allow(clippy::too_many_arguments)]
fn wgpu_copy_d2d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    src: &wgpu::Buffer,
    src_offset: u64,
    dst: &wgpu::Buffer,
    dst_offset: u64,
    bytes: u64,
) {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some(label),
    });
    if src == dst {
        let scratch = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("libresparse_d2d_same_slab_scratch"),
            size: bytes.next_multiple_of(4),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(src, src_offset, &scratch, 0, bytes);
        encoder.copy_buffer_to_buffer(&scratch, 0, dst, dst_offset, bytes);
        queue.submit(Some(encoder.finish()));
    } else {
        encoder.copy_buffer_to_buffer(src, src_offset, dst, dst_offset, bytes);
        queue.submit(Some(encoder.finish()));
    }
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
}

/// Copies directly on the GPU from an external `wgpu::Buffer` (sharing the same `wgpu::Device`
/// and `wgpu::Queue`) into a newly allocated [`DeviceVec`] with **zero host round-trips**.
///
/// Submits a `copy_buffer_to_buffer` command on `queue` and waits for completion. If CubeCL's
/// slab allocator places the new vector in the same underlying `wgpu::Buffer` as `src`, the copy
/// transparently stages through a temporary GPU-only scratch buffer so WebGPU validation rules
/// are satisfied without touching host memory.
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] sharing `device`/`queue`.
/// - `device`: Shared `wgpu::Device` used to create command encoders (and scratch buffer if
///   needed).
/// - `queue`: Shared `wgpu::Queue` used to submit the GPU copy command.
/// - `src`: Source external `wgpu::Buffer` (must include `wgpu::BufferUsages::COPY_SRC` and hold
///   at least `src_offset + len * size_of::<T>()` bytes).
/// - `src_offset`: Byte offset inside `src` (must be 4-byte aligned per WebGPU rules).
/// - `len`: Number of elements of type `T` to copy.
///
/// # Returns
/// A newly allocated [`DeviceVec`] of length `len` populated from `src`.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if CubeCL device synchronization or pinning the
/// destination allocation fails.
#[cfg(feature = "wgpu")]
pub fn vec_from_wgpu_buffer<T: Numeric + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    src_offset: u64,
    len: usize,
) -> Result<DeviceVec<cubecl::wgpu::WgpuRuntime, T>> {
    let dst = DeviceVec::<cubecl::wgpu::WgpuRuntime, T>::zeros(client, len);
    let bytes = (len * size_of::<T>()) as u64;
    if bytes == 0 {
        return Ok(dst);
    }
    let view = vec_as_wgpu_view(client, &dst)?;
    wgpu_copy_d2d(
        device,
        queue,
        "libresparse_vec_from_wgpu_buffer",
        src,
        src_offset,
        view.wgpu_buffer(),
        view.offset(),
        bytes,
    );
    Ok(dst)
}

/// Copies directly on the GPU from a [`DeviceVec`] into an external `wgpu::Buffer` with **zero
/// host round-trips**.
///
/// Submits a device-to-device copy on `queue` and waits for completion, automatically staging
/// through a GPU-only scratch buffer if `src` and `dst` share the same underlying `wgpu::Buffer`.
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] owning `src`.
/// - `device`: Shared `wgpu::Device`.
/// - `queue`: Shared `wgpu::Queue`.
/// - `src`: Source device-resident [`DeviceVec`].
/// - `dst`: Destination external `wgpu::Buffer` (must include `wgpu::BufferUsages::COPY_DST` and
///   have capacity for `dst_offset + src.len() * size_of::<T>()` bytes).
/// - `dst_offset`: 4-byte-aligned byte offset inside `dst`.
///
/// # Returns
/// `Ok(())` once the GPU copy finishes (no-op if `src.is_empty()`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if CubeCL synchronization or pinning `src` fails.
#[cfg(feature = "wgpu")]
pub fn vec_copy_to_wgpu_buffer<T: CubePrimitive + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &DeviceVec<cubecl::wgpu::WgpuRuntime, T>,
    dst: &wgpu::Buffer,
    dst_offset: u64,
) -> Result<()> {
    let bytes = (src.len() * size_of::<T>()) as u64;
    if bytes == 0 {
        return Ok(());
    }
    let view = vec_as_wgpu_view(client, src)?;
    wgpu_copy_d2d(
        device,
        queue,
        "libresparse_vec_copy_to_wgpu_buffer",
        view.wgpu_buffer(),
        view.offset(),
        dst,
        dst_offset,
        bytes,
    );
    Ok(())
}

/// Copies directly on the GPU from an external `wgpu::Buffer` into a newly allocated tightly
/// packed column-major [`DenseMatrix`] with **zero host round-trips**.
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] sharing `device`/`queue`.
/// - `device`: Shared `wgpu::Device`.
/// - `queue`: Shared `wgpu::Queue`.
/// - `nrows`: Number of matrix rows.
/// - `ncols`: Number of matrix columns.
/// - `src`: Source external `wgpu::Buffer` (`COPY_SRC`) storing `nrows * ncols` elements of type
///   `F` in tightly packed column-major order (`ld == nrows`).
/// - `src_offset`: 4-byte-aligned byte offset inside `src`.
///
/// # Returns
/// A newly allocated tightly packed column-major [`DenseMatrix`] of shape `nrows × ncols`.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if CubeCL synchronization or pinning the newly
/// allocated matrix fails.
#[cfg(feature = "wgpu")]
pub fn dense_from_wgpu_buffer<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    nrows: usize,
    ncols: usize,
    src: &wgpu::Buffer,
    src_offset: u64,
) -> Result<DenseMatrix<cubecl::wgpu::WgpuRuntime, F>> {
    let dst = DenseMatrix::<cubecl::wgpu::WgpuRuntime, F>::zeros(client, nrows, ncols);
    let bytes = (nrows * ncols * size_of::<F>()) as u64;
    if bytes == 0 {
        return Ok(dst);
    }
    let view = dense_as_wgpu_view(client, &dst)?;
    wgpu_copy_d2d(
        device,
        queue,
        "libresparse_dense_from_wgpu_buffer",
        src,
        src_offset,
        view.wgpu_buffer(),
        view.offset(),
        bytes,
    );
    Ok(dst)
}

/// Copies directly on the GPU from a tightly packed column-major [`DenseMatrix`] (`ld == nrows`)
/// into an external `wgpu::Buffer` with **zero host round-trips**.
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] owning `src`.
/// - `device`: Shared `wgpu::Device`.
/// - `queue`: Shared `wgpu::Queue`.
/// - `src`: Source tightly packed column-major [`DenseMatrix`].
/// - `dst`: Destination external `wgpu::Buffer` (`COPY_DST`) with capacity for
///   `dst_offset + src.nrows() * src.ncols() * size_of::<F>()` bytes.
/// - `dst_offset`: 4-byte-aligned byte offset inside `dst`.
///
/// # Returns
/// `Ok(())` once the GPU copy finishes (no-op if `src.is_empty()`).
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if CubeCL synchronization or pinning `src` fails.
#[cfg(feature = "wgpu")]
pub fn dense_copy_to_wgpu_buffer<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &DenseMatrix<cubecl::wgpu::WgpuRuntime, F>,
    dst: &wgpu::Buffer,
    dst_offset: u64,
) -> Result<()> {
    let bytes = (src.nrows() * src.ncols() * size_of::<F>()) as u64;
    if bytes == 0 {
        return Ok(());
    }
    let view = dense_as_wgpu_view(client, src)?;
    wgpu_copy_d2d(
        device,
        queue,
        "libresparse_dense_copy_to_wgpu_buffer",
        view.wgpu_buffer(),
        view.offset(),
        dst,
        dst_offset,
        bytes,
    );
    Ok(())
}

/// Wraps an external Vulkan `VkBuffer` handle (`ash::vk::Buffer` raw `u64`) backed by
/// caller-managed `VkDeviceMemory` into a `wgpu::Buffer` on the shared Vulkan `wgpu::Device`.
///
/// Enables zero-copy Vulkan interop with custom `ash` / C++ Vulkan pipelines running on the same
/// logical `VkDevice`.
///
/// # Parameters
/// - `device`: `wgpu::Device` running on the Vulkan HAL backend that shares the `VkDevice` which
///   created `vk_buffer_raw`.
/// - `vk_buffer_raw`: Raw `u64` handle of a valid non-null `ash::vk::Buffer`.
/// - `size_bytes`: Accessible byte length of the Vulkan buffer.
/// - `usage`: `wgpu::BufferUsages` flags matching the `VkBufferUsageFlags` with which
///   `vk_buffer_raw` was created.
///
/// # Returns
/// A `wgpu::Buffer` wrapping `vk_buffer_raw`.
///
/// # Safety
/// - `device` must be backed by the Vulkan HAL and match the `VkDevice` that created
///   `vk_buffer_raw`.
/// - `vk_buffer_raw` must be a valid non-null `VkBuffer` bound to live `VkDeviceMemory` of at
///   least `size_bytes` bytes that remains allocated for the entire lifetime of the returned
///   `wgpu::Buffer`.
/// - Per `wgpu_hal::vulkan::Buffer::from_raw`, `wgpu` takes ownership of the `VkBuffer` handle
///   itself (invoking `vkDestroyBuffer` when the returned `wgpu::Buffer` is dropped), while the
///   caller retains ownership of the underlying `VkDeviceMemory` and must not double-destroy the
///   `VkBuffer`.
#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
pub unsafe fn adopt_vk_buffer_as_wgpu(
    device: &wgpu::Device,
    vk_buffer_raw: u64,
    size_bytes: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    use ash::vk::Handle as VkHandle;
    let raw_buf = ash::vk::Buffer::from_raw(vk_buffer_raw);
    let hal_buf = unsafe { wgpu::hal::vulkan::Buffer::from_raw(raw_buf) };
    unsafe {
        device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(
            hal_buf,
            &wgpu::BufferDescriptor {
                label: Some("libresparse_external_vk_buffer"),
                size: size_bytes,
                usage,
                mapped_at_creation: false,
            },
        )
    }
}

/// Imports an external Vulkan `VkBuffer` (created with `VK_BUFFER_USAGE_TRANSFER_SRC_BIT`) into a
/// newly allocated [`DeviceVec`] via GPU-to-GPU Vulkan command submission with **zero host
/// round-trips**.
///
/// Temporarily adopts `vk_buffer_raw` via [`adopt_vk_buffer_as_wgpu`] and executes
/// [`vec_from_wgpu_buffer`] to copy `len` elements of type `T` on the GPU.
///
/// # Parameters
/// - `client`: WGPU [`ComputeClient`] sharing `device`/`queue`.
/// - `device`: Shared Vulkan-backed `wgpu::Device`.
/// - `queue`: Shared `wgpu::Queue`.
/// - `vk_buffer_raw`: Raw `u64` handle of a valid `ash::vk::Buffer` created with
///   `VK_BUFFER_USAGE_TRANSFER_SRC_BIT`.
/// - `offset`: 4-byte-aligned byte offset inside the Vulkan buffer.
/// - `len`: Number of elements of type `T` to copy.
///
/// # Returns
/// A newly allocated [`DeviceVec`] of length `len` populated from the Vulkan buffer.
///
/// # Errors
/// Returns [`LibreSparseError::DeviceError`] if CubeCL synchronization or pinning the destination
/// vector fails.
///
/// # Safety
/// - All safety preconditions of [`adopt_vk_buffer_as_wgpu`] apply: `device` must match the
///   originating Vulkan `VkDevice`, the backing `VkDeviceMemory` must cover at least
///   `offset + max(len * size_of::<T>(), 4)` readable bytes with valid `T` bit patterns, and
///   `wgpu` takes ownership of (and destroys on drop) the `VkBuffer` handle itself while the
///   caller retains `VkDeviceMemory` ownership.
#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
pub unsafe fn vec_from_vk_buffer<T: Numeric + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    vk_buffer_raw: u64,
    offset: u64,
    len: usize,
) -> Result<DeviceVec<cubecl::wgpu::WgpuRuntime, T>> {
    let bytes = (len * size_of::<T>()) as u64;
    let wrapped = unsafe {
        adopt_vk_buffer_as_wgpu(
            device,
            vk_buffer_raw,
            offset + bytes.max(4),
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
        )
    };
    vec_from_wgpu_buffer(client, device, queue, &wrapped, offset, len)
}
