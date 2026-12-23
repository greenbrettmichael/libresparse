//! Zero-copy external GPU buffer export and zero-host-roundtrip D2D interop for CUDA
//! (`CUdeviceptr`), WebGPU (`wgpu::Buffer` + shared `WgpuSetup`), and Vulkan (`VkBuffer`).
//!
//! ## Zero-Copy Export (`CudaBufferView` / `WgpuBufferView`)
//! `libresparse` device containers (`DeviceVec`, `DenseMatrix`, `CsrMatrix`, `CsrMatrix64`,
//! `ComplexDeviceVec`, `ComplexDenseMatrix`) can expose their live GPU allocations directly to
//! external libraries (Ceres GPU, PyTorch/JAX via DLPack, custom CUDA/Vulkan/WGPU shaders)
//! with **zero copies and zero host round-trips** via pinned RAII resource views. While a view
//! guard is held, CubeCL's memory pool cannot reuse or reclaim the underlying GPU allocation.
//!
//! ## Zero-Host-Roundtrip D2D Import & Write-Back
//! Caller-owned external buffers (`CUdeviceptr`, `wgpu::Buffer`, `VkBuffer`) can be imported into
//! `libresparse` containers or written back directly on the GPU via `cuMemcpyDtoD_v2` (CUDA) or
//! `wgpu::CommandEncoder::copy_buffer_to_buffer` (WGPU/Vulkan), avoiding PCIe/host staging.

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
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMemoryKind {
    /// Raw NVIDIA CUDA device pointer (`CUdeviceptr`, stored as `u64`).
    CudaDevicePtr = 0,
    /// `wgpu::Buffer` pointer/handle (`offset_bytes` relative to the `wgpu::Buffer` base).
    WgpuBuffer = 1,
    /// Raw Vulkan `VkBuffer` handle (`u64`).
    VulkanBuffer = 2,
}

/// C-ABI / DLPack-compatible descriptor for an exported GPU memory slice.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuBufferDesc {
    /// External memory handle kind (`CudaDevicePtr`, `WgpuBuffer`, or `VulkanBuffer`).
    pub kind: GpuMemoryKind,
    /// Device ordinal (CUDA GPU index, or `0` for WGPU/Vulkan).
    pub device_id: i32,
    /// Raw handle value (`CUdeviceptr` on CUDA, `VkBuffer` on Vulkan, or pointer cast on WGPU).
    pub handle: u64,
    /// Byte offset from the start of the underlying allocation (`0` for offset-adjusted CUDA ptrs).
    pub offset_bytes: u64,
    /// Valid accessible byte length of this slice.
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

/// Pinned zero-copy view of a CUDA GPU allocation owned by `libresparse`.
///
/// While this guard is alive, CubeCL's memory allocator will not reclaim or reuse the underlying
/// device memory, allowing external CUDA libraries (Ceres GPU, PyTorch/JAX, custom CUDA kernels)
/// to read or write [`Self::cu_device_ptr()`] directly with **zero copies**.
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
    /// Raw CUDA device pointer (`CUdeviceptr`), already offset-adjusted.
    #[inline]
    pub fn cu_device_ptr(&self) -> u64 {
        self.ptr
    }

    /// Valid byte length of the exported GPU slice.
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.size_bytes
    }

    /// Device ordinal.
    #[inline]
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// DLPack-compatible buffer descriptor.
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

/// Export a [`DeviceVec`] as a zero-copy pinned [`CudaBufferView`] (`CUdeviceptr`).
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

/// Export a column-major [`DenseMatrix`] as a zero-copy pinned [`CudaBufferView`] (`CUdeviceptr`).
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

/// Export a [`CsrMatrix`] values array as a zero-copy pinned [`CudaBufferView`] (`CUdeviceptr`).
#[cfg(feature = "cuda")]
pub fn csr_values_as_cuda_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    a: &CsrMatrix<cubecl::cuda::CudaRuntime, F>,
) -> Result<CudaBufferView> {
    export_cuda_handle(client, a.values_handle(), (a.nnz() * size_of::<F>()) as u64)
}

/// Export a [`CsrMatrix64`] values array as a zero-copy pinned [`CudaBufferView`] (`CUdeviceptr`).
#[cfg(feature = "cuda")]
pub fn csr64_values_as_cuda_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
    a: &CsrMatrix64<cubecl::cuda::CudaRuntime, F>,
) -> Result<CudaBufferView> {
    export_cuda_handle(client, a.values_handle(), (a.nnz() * size_of::<F>()) as u64)
}

/// Export a [`ComplexDeviceVec`] split `(re, im)` buffers as zero-copy pinned [`CudaBufferView`]s.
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

/// Export a [`ComplexDenseMatrix`] split `(re, im)` buffers as zero-copy pinned [`CudaBufferView`]s.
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

/// Allocate raw CUDA device memory (`cuMemAlloc_v2`) for external interop workflows and tests.
#[cfg(feature = "cuda")]
pub fn cuda_device_alloc(bytes: usize) -> Result<u64> {
    let drv = cuda_driver::api()?;
    let mut ptr: u64 = 0;
    let rc = unsafe { (drv.mem_alloc)(&mut ptr, bytes.max(4)) };
    cuda_driver::check(rc, "cuMemAlloc_v2")?;
    Ok(ptr)
}

/// Free raw CUDA device memory previously allocated with [`cuda_device_alloc`] (`cuMemFree_v2`).
///
/// # Safety
/// `dev_ptr` must be a valid CUDA device pointer allocated on the active CUDA context and not
/// already freed.
#[cfg(feature = "cuda")]
pub unsafe fn cuda_device_free(dev_ptr: u64) -> Result<()> {
    if dev_ptr == 0 {
        return Ok(());
    }
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.mem_free)(dev_ptr) };
    cuda_driver::check(rc, "cuMemFree_v2")
}

/// Perform a zero-host-roundtrip GPU-to-GPU copy (`cuMemcpyDtoD_v2`).
///
/// # Safety
/// `dst_ptr` and `src_ptr` must be valid CUDA device pointers with at least `bytes` accessible.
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

/// Copy raw host bytes directly into a caller-owned `CUdeviceptr` (`cuMemcpyHtoD_v2`).
///
/// # Safety
/// `dst_ptr` must be a valid CUDA device pointer with at least `src.len()` bytes accessible.
#[cfg(feature = "cuda")]
pub unsafe fn cuda_memcpy_htod(dst_ptr: u64, src: &[u8]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.memcpy_htod)(dst_ptr, src.as_ptr().cast(), src.len()) };
    cuda_driver::check(rc, "cuMemcpyHtoD_v2")
}

/// Copy raw bytes from a caller-owned `CUdeviceptr` to host (`cuMemcpyDtoH_v2`).
///
/// # Safety
/// `src_ptr` must be a valid CUDA device pointer with at least `dst.len()` bytes accessible.
#[cfg(feature = "cuda")]
pub unsafe fn cuda_memcpy_dtoh(dst: &mut [u8], src_ptr: u64) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.memcpy_dtoh)(dst.as_mut_ptr().cast(), src_ptr, dst.len()) };
    cuda_driver::check(rc, "cuMemcpyDtoH_v2")
}

/// Synchronize the active CUDA context (`cuCtxSynchronize`).
#[cfg(feature = "cuda")]
pub fn cuda_ctx_synchronize() -> Result<()> {
    let drv = cuda_driver::api()?;
    let rc = unsafe { (drv.ctx_synchronize)() };
    cuda_driver::check(rc, "cuCtxSynchronize")
}

/// Import a caller-owned CUDA device buffer (`CUdeviceptr`) into a [`DeviceVec`] via GPU-to-GPU
/// `cuMemcpyDtoD_v2` with **zero host round-trips**.
///
/// # Safety
/// `src_dev_ptr` must point to at least `len * size_of::<T>()` readable bytes in device memory
/// on the same CUDA device as `client`.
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

/// Copy directly from a caller-owned `CUdeviceptr` into an existing [`DeviceVec`] on GPU with
/// **zero host round-trips**.
///
/// # Safety
/// `src_dev_ptr` must point to at least `dst.len() * size_of::<T>()` readable bytes on device.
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

/// Copy directly from a [`DeviceVec`] into a caller-owned `CUdeviceptr` on GPU with **zero host
/// round-trips**.
///
/// # Safety
/// `dst_dev_ptr` must point to at least `src.len() * size_of::<T>()` writable bytes on device.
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

/// Import a caller-owned column-major CUDA device buffer (`CUdeviceptr`) into a [`DenseMatrix`]
/// via GPU-to-GPU `cuMemcpyDtoD_v2` with **zero host round-trips**.
///
/// # Safety
/// `src_dev_ptr` must point to at least `nrows * ncols * size_of::<F>()` readable bytes on device.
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

/// Copy directly from a caller-owned `CUdeviceptr` into an existing [`DenseMatrix`] on GPU.
///
/// # Safety
/// `src_dev_ptr` must point to at least `dst.nrows() * dst.ncols() * size_of::<F>()` readable bytes.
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

/// Copy directly from a [`DenseMatrix`] into a caller-owned `CUdeviceptr` on GPU.
///
/// # Safety
/// `dst_dev_ptr` must point to at least `src.nrows() * src.ncols() * size_of::<F>()` writable bytes.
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

/// Update a [`CsrMatrix`]'s nonzero values directly from a caller-owned `CUdeviceptr` on GPU
/// (zero host round-trips, preserving `pattern_id` for immediate refactorization).
///
/// # Safety
/// `src_values_dev_ptr` must point to at least `a.nnz() * size_of::<F>()` readable bytes on device.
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

/// Update a [`CsrMatrix64`]'s nonzero values directly from a caller-owned `CUdeviceptr` on GPU.
///
/// # Safety
/// `src_values_dev_ptr` must point to at least `a.nnz() * size_of::<F>()` readable bytes on device.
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
/// While this guard is alive, CubeCL's memory pool keeps the buffer slice pinned so external
/// `wgpu` compute/render pipelines can bind [`Self::wgpu_buffer()`] / [`Self::as_binding()`]
/// directly with **zero copies and zero host round-trips**.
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
    /// Underlying `wgpu::Buffer`.
    #[inline]
    pub fn wgpu_buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Byte offset inside [`Self::wgpu_buffer()`].
    #[inline]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Accessible byte length of this slice.
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.size_bytes
    }

    /// Ready-to-bind [`wgpu::BufferBinding`] covering `[offset, offset + size_bytes)`.
    #[inline]
    pub fn as_binding(&self) -> wgpu::BufferBinding<'_> {
        wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: self.offset,
            size: core::num::NonZeroU64::new(self.size_bytes.next_multiple_of(4)),
        }
    }

    /// DLPack-compatible buffer descriptor (`handle` stores the `&wgpu::Buffer` address valid for
    /// the lifetime of `&self`).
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

/// Export a [`DeviceVec`] as a zero-copy pinned [`WgpuBufferView`].
#[cfg(feature = "wgpu")]
pub fn vec_as_wgpu_view<T: CubePrimitive + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    v: &DeviceVec<cubecl::wgpu::WgpuRuntime, T>,
) -> Result<WgpuBufferView> {
    export_wgpu_handle(client, v.handle(), (v.len() * size_of::<T>()) as u64)
}

/// Export a [`DenseMatrix`] as a zero-copy pinned [`WgpuBufferView`].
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

/// Export a [`CsrMatrix`] values array as a zero-copy pinned [`WgpuBufferView`].
#[cfg(feature = "wgpu")]
pub fn csr_values_as_wgpu_view<F: Float + CubeElement>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    a: &CsrMatrix<cubecl::wgpu::WgpuRuntime, F>,
) -> Result<WgpuBufferView> {
    export_wgpu_handle(client, a.values_handle(), (a.nnz() * size_of::<F>()) as u64)
}

/// Export a [`CsrMatrix64`] values array as a zero-copy pinned [`WgpuBufferView`].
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

/// Copy directly on GPU from an external `wgpu::Buffer` (sharing the same `wgpu::Device` /
/// `wgpu::Queue`) into a new [`DeviceVec`] with **zero host round-trips**.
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

/// Copy directly on GPU from a [`DeviceVec`] into an external `wgpu::Buffer` (`COPY_DST`) with
/// **zero host round-trips**.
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

/// Copy directly on GPU from an external `wgpu::Buffer` into a column-major [`DenseMatrix`] with
/// **zero host round-trips**.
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

/// Copy directly on GPU from a [`DenseMatrix`] into an external `wgpu::Buffer` with **zero host
/// round-trips**.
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

/// Wrap an external Vulkan `VkBuffer` handle (`ash::vk::Buffer` raw `u64`) backed by
/// caller-managed `VkDeviceMemory` into a `wgpu::Buffer` on the shared Vulkan `wgpu::Device`.
///
/// # Safety
/// - `device` must be running on the Vulkan backend and match the `VkDevice` that created
///   `vk_buffer_raw`.
/// - `vk_buffer_raw` must be a valid non-null `VkBuffer` whose backing `VkDeviceMemory` remains
///   alive for the lifetime of the returned `wgpu::Buffer`.
/// - Per `wgpu_hal::vulkan::Buffer::from_raw`, `wgpu` takes ownership of the `VkBuffer` handle
///   itself (calling `vkDestroyBuffer` when dropped), while the caller retains ownership of the
///   underlying `VkDeviceMemory`.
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

/// Import a Vulkan `VkBuffer` (with `VK_BUFFER_USAGE_TRANSFER_SRC_BIT`) into a [`DeviceVec`] via
/// GPU-to-GPU Vulkan command submission with **zero host round-trips**.
///
/// # Safety
/// Same safety preconditions as [`adopt_vk_buffer_as_wgpu`]: `wgpu` adopts the `VkBuffer` handle
/// while the caller retains `VkDeviceMemory` ownership.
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
