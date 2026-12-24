//! Context creation/lifecycle and GPU container FFI (`ls_context_*`, `ls_vec_*`, `ls_dense_*`,
//! `ls_csr_*`, `ls_batched_*`).

use core::ffi::c_int;

use libresparse_core::{
    BatchedDenseMatrix, CsrMatrix, DenseMatrix, DeviceVec, GpuContext, cast_dense, cast_vec,
    csr_add_diagonal, csr_cast_values, csr_row_norms_sq, csr_scale_cols, dense_add_diagonal,
};

#[allow(unused_imports)]
use crate::error::LS_ERR_BACKEND_UNAVAILABLE;
use crate::error::{
    FfiError, FfiResult, LS_ERR_DIMENSION_MISMATCH, LsStatus, destroy_handle, ffi_exec, mut_or_err,
    mut_slice_or_err, ref_or_err, slice_or_err, write_out_handle,
};
use crate::types::{
    Backend, FfiScalar, LS_BACKEND_AUTO, LS_BACKEND_CUDA, LS_BACKEND_HIP, LS_BACKEND_METAL,
    LS_BACKEND_METAL_NATIVE, LS_BACKEND_WGPU, LS_BACKEND_WGPU_SPIRV, LS_DTYPE_F32, LS_DTYPE_F64,
    LsBackend, LsBatched, LsContext, LsCsr, LsDense, LsDtype, LsUplo, LsVec, TypedRef, parse_uplo,
};

// ============================================================================
// Context Lifecycle
// ============================================================================

/// Returns `1` if the specified backend was compiled into this library, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn ls_backend_is_available(backend: LsBackend) -> c_int {
    let avail = match backend {
        LS_BACKEND_AUTO => {
            cfg!(feature = "cuda")
                || cfg!(feature = "hip")
                || cfg!(all(feature = "metal-native", target_vendor = "apple"))
                || cfg!(feature = "wgpu")
        }
        LS_BACKEND_CUDA => cfg!(feature = "cuda"),
        LS_BACKEND_WGPU => cfg!(feature = "wgpu"),
        LS_BACKEND_WGPU_SPIRV => cfg!(feature = "wgpu-spirv"),
        LS_BACKEND_HIP => cfg!(feature = "hip"),
        LS_BACKEND_METAL => cfg!(feature = "metal"),
        LS_BACKEND_METAL_NATIVE => cfg!(all(feature = "metal-native", target_vendor = "apple")),
        _ => false,
    };
    i32::from(avail)
}

/// Create a GPU execution context on the requested backend and device index.
///
/// `device_index` selects the GPU device ordinal on CUDA / HIP (`0` = first GPU); pass `0` for WGPU/Metal.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_context_create(
    backend: LsBackend,
    device_index: usize,
    out_ctx: *mut *mut LsContext,
) -> LsStatus {
    ffi_exec(|| {
        if out_ctx.is_null() {
            return Err(FfiError::null("out_ctx"));
        }
        let ctx = match backend {
            LS_BACKEND_AUTO => {
                #[cfg(feature = "cuda")]
                {
                    let c = GpuContext::cuda(device_index);
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: LS_BACKEND_CUDA,
                        supports_f64,
                    }
                }
                #[cfg(all(not(feature = "cuda"), feature = "hip"))]
                {
                    let c = GpuContext::hip(device_index);
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: LS_BACKEND_HIP,
                        supports_f64,
                    }
                }
                #[cfg(all(
                    not(feature = "cuda"),
                    not(feature = "hip"),
                    feature = "metal-native",
                    target_vendor = "apple"
                ))]
                {
                    let _ = device_index;
                    let c = GpuContext::metal_native_default();
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: LS_BACKEND_METAL_NATIVE,
                        supports_f64,
                    }
                }
                #[cfg(all(
                    not(feature = "cuda"),
                    not(feature = "hip"),
                    not(all(feature = "metal-native", target_vendor = "apple")),
                    feature = "wgpu"
                ))]
                {
                    let _ = device_index;
                    let c = GpuContext::wgpu();
                    let supports_f64 = c.supports_f64();
                    let chosen = if cfg!(all(feature = "metal", target_os = "macos")) {
                        LS_BACKEND_METAL
                    } else if cfg!(feature = "wgpu-spirv") {
                        LS_BACKEND_WGPU_SPIRV
                    } else {
                        LS_BACKEND_WGPU
                    };
                    LsContext {
                        ctx: c,
                        backend: chosen,
                        supports_f64,
                    }
                }
                #[cfg(not(any(
                    feature = "cuda",
                    feature = "hip",
                    all(feature = "metal-native", target_vendor = "apple"),
                    feature = "wgpu"
                )))]
                {
                    let _ = device_index;
                    return Err(FfiError::new(
                        LS_ERR_BACKEND_UNAVAILABLE,
                        "no GPU backend enabled at compile time",
                    ));
                }
            }
            LS_BACKEND_CUDA => {
                #[cfg(feature = "cuda")]
                {
                    let c = GpuContext::cuda(device_index);
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: LS_BACKEND_CUDA,
                        supports_f64,
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = device_index;
                    return Err(FfiError::new(
                        LS_ERR_BACKEND_UNAVAILABLE,
                        "CUDA backend was not enabled when building libresparse-capi",
                    ));
                }
            }
            LS_BACKEND_HIP => {
                #[cfg(feature = "hip")]
                {
                    let c = GpuContext::hip(device_index);
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: LS_BACKEND_HIP,
                        supports_f64,
                    }
                }
                #[cfg(not(feature = "hip"))]
                {
                    let _ = device_index;
                    return Err(FfiError::new(
                        LS_ERR_BACKEND_UNAVAILABLE,
                        "HIP/ROCm backend was not enabled when building libresparse-capi",
                    ));
                }
            }
            LS_BACKEND_METAL => {
                #[cfg(feature = "metal")]
                {
                    let _ = device_index;
                    let c = GpuContext::wgpu();
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: LS_BACKEND_METAL,
                        supports_f64,
                    }
                }
                #[cfg(not(feature = "metal"))]
                {
                    let _ = device_index;
                    return Err(FfiError::new(
                        LS_ERR_BACKEND_UNAVAILABLE,
                        "Metal (wgpu-msl) backend was not enabled when building libresparse-capi",
                    ));
                }
            }
            LS_BACKEND_METAL_NATIVE => {
                #[cfg(all(feature = "metal-native", target_vendor = "apple"))]
                {
                    let _ = device_index;
                    let c = GpuContext::metal_native_default();
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: LS_BACKEND_METAL_NATIVE,
                        supports_f64,
                    }
                }
                #[cfg(not(all(feature = "metal-native", target_vendor = "apple")))]
                {
                    let _ = device_index;
                    return Err(FfiError::new(
                        LS_ERR_BACKEND_UNAVAILABLE,
                        "native Metal backend requires an Apple target with the `metal-native` feature enabled",
                    ));
                }
            }
            LS_BACKEND_WGPU => {
                #[cfg(feature = "wgpu")]
                {
                    let _ = device_index;
                    let c = GpuContext::wgpu();
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: if cfg!(feature = "wgpu-spirv") {
                            LS_BACKEND_WGPU_SPIRV
                        } else if cfg!(all(feature = "metal", target_os = "macos")) {
                            LS_BACKEND_METAL
                        } else {
                            LS_BACKEND_WGPU
                        },
                        supports_f64,
                    }
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    let _ = device_index;
                    return Err(FfiError::new(
                        LS_ERR_BACKEND_UNAVAILABLE,
                        "WGPU backend was not enabled when building libresparse-capi",
                    ));
                }
            }
            LS_BACKEND_WGPU_SPIRV => {
                #[cfg(feature = "wgpu-spirv")]
                {
                    let _ = device_index;
                    let c = GpuContext::wgpu();
                    let supports_f64 = c.supports_f64();
                    LsContext {
                        ctx: c,
                        backend: LS_BACKEND_WGPU_SPIRV,
                        supports_f64,
                    }
                }
                #[cfg(not(feature = "wgpu-spirv"))]
                {
                    let _ = device_index;
                    return Err(FfiError::new(
                        LS_ERR_BACKEND_UNAVAILABLE,
                        "WGPU-SPIRV backend was not enabled when building libresparse-capi",
                    ));
                }
            }
            _ => {
                return Err(FfiError::invalid(format!(
                    "invalid ls_backend_t value: {backend}"
                )));
            }
        };
        #[allow(unreachable_code)]
        unsafe {
            write_out_handle(out_ctx, ctx, "out_ctx")
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_context_destroy(ctx: *mut LsContext) {
    unsafe { destroy_handle(ctx) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_context_backend(ctx: *const LsContext) -> LsBackend {
    if ctx.is_null() {
        return -1;
    }
    unsafe { (*ctx).backend }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_context_supports_f64(ctx: *const LsContext) -> c_int {
    if ctx.is_null() {
        return 0;
    }
    i32::from(unsafe { (*ctx).supports_f64 })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_context_sync(ctx: *const LsContext) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.gpu_context()?.sync()?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_context_flush(ctx: *const LsContext) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.gpu_context()?.flush()?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_context_memory_cleanup(ctx: *const LsContext) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.gpu_context()?.memory_cleanup();
        Ok(())
    })
}

// ============================================================================
// DeviceVec (`ls_vec_*`)
// ============================================================================

fn vec_zeros_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext, len: usize) -> FfiResult<LsVec>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    Ok(LsVec::from_typed(ctx.zeros::<F>(len)))
}

fn vec_from_slice_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext, data: &[F]) -> FfiResult<LsVec>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    Ok(LsVec::from_typed(ctx.vec_from_slice(data)))
}

fn vec_write_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    v: &mut LsVec,
    data: &[F],
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let dv = v.borrow_typed_mut("ls_vec_write")?;
    dv.write_slice(ctx, data)?;
    Ok(())
}

fn vec_to_host_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    v: &LsVec,
    out: &mut [F],
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let dv = v.borrow_typed("ls_vec_to_host")?;
    if out.len() != dv.len() {
        return Err(FfiError::new(
            LS_ERR_DIMENSION_MISMATCH,
            format!(
                "ls_vec_to_host output buffer length {} does not match vector length {}",
                out.len(),
                dv.len()
            ),
        ));
    }
    let host = dv.to_vec(ctx)?;
    out.copy_from_slice(&host);
    Ok(())
}

fn vec_copy_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    src: &LsVec,
    dst: &mut LsVec,
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let s = src.borrow_typed("ls_vec_copy")?;
    let d = dst.borrow_typed_mut("ls_vec_copy")?;
    d.copy_from(ctx, s)?;
    Ok(())
}

fn vec_cast_impl<R: Backend>(ctx: &GpuContext, src: &LsVec, dst_dtype: LsDtype) -> FfiResult<LsVec>
where
    LsVec: TypedRef<R, f32, Target = DeviceVec<f32>> + TypedRef<R, f64, Target = DeviceVec<f64>>,
{
    match (src.dtype(), dst_dtype) {
        (LS_DTYPE_F32, LS_DTYPE_F32) => {
            let s = <LsVec as TypedRef<R, f32>>::borrow_typed(src, "ls_vec_cast")?;
            Ok(<LsVec as TypedRef<R, f32>>::from_typed(s.clone_device(ctx)))
        }
        (LS_DTYPE_F64, LS_DTYPE_F64) => {
            let s = <LsVec as TypedRef<R, f64>>::borrow_typed(src, "ls_vec_cast")?;
            Ok(<LsVec as TypedRef<R, f64>>::from_typed(s.clone_device(ctx)))
        }
        (LS_DTYPE_F64, LS_DTYPE_F32) => {
            let s = <LsVec as TypedRef<R, f64>>::borrow_typed(src, "ls_vec_cast")?;
            Ok(<LsVec as TypedRef<R, f32>>::from_typed(
                cast_vec::<f64, f32>(ctx, s),
            ))
        }
        (LS_DTYPE_F32, LS_DTYPE_F64) => {
            let s = <LsVec as TypedRef<R, f32>>::borrow_typed(src, "ls_vec_cast")?;
            Ok(<LsVec as TypedRef<R, f64>>::from_typed(
                cast_vec::<f32, f64>(ctx, s),
            ))
        }
        _ => Err(FfiError::invalid("invalid dtype in ls_vec_cast")),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_create_zeros(
    ctx: *const LsContext,
    dtype: LsDtype,
    len: usize,
    out_vec: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let v = dispatch_ctx_dtype!(ctx, dtype, vec_zeros_impl, len)?;
        unsafe { write_out_handle(out_vec, v, "out_vec") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_from_f64(
    ctx: *const LsContext,
    data: *const f64,
    len: usize,
    out_vec: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let slice = unsafe { slice_or_err(data, len, "data") }?;
        fn run<R: Backend>(c: &GpuContext, s: &[f64]) -> FfiResult<LsVec>
        where
            LsVec: TypedRef<R, f64, Target = DeviceVec<f64>>,
        {
            vec_from_slice_impl::<R, f64>(c, s)
        }
        let v = dispatch_ctx!(ctx, run, slice)?;
        unsafe { write_out_handle(out_vec, v, "out_vec") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_from_f32(
    ctx: *const LsContext,
    data: *const f32,
    len: usize,
    out_vec: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let slice = unsafe { slice_or_err(data, len, "data") }?;
        fn run<R: Backend>(c: &GpuContext, s: &[f32]) -> FfiResult<LsVec>
        where
            LsVec: TypedRef<R, f32, Target = DeviceVec<f32>>,
        {
            vec_from_slice_impl::<R, f32>(c, s)
        }
        let v = dispatch_ctx!(ctx, run, slice)?;
        unsafe { write_out_handle(out_vec, v, "out_vec") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_write_f64(
    ctx: *const LsContext,
    vec: *mut LsVec,
    data: *const f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let vec = unsafe { mut_or_err(vec, "vec") }?;
        let slice = unsafe { slice_or_err(data, len, "data") }?;
        fn run<R: Backend>(c: &GpuContext, v: &mut LsVec, s: &[f64]) -> FfiResult<()>
        where
            LsVec: TypedRef<R, f64, Target = DeviceVec<f64>>,
        {
            vec_write_impl::<R, f64>(c, v, s)
        }
        dispatch_ctx!(ctx, run, vec, slice)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_write_f32(
    ctx: *const LsContext,
    vec: *mut LsVec,
    data: *const f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let vec = unsafe { mut_or_err(vec, "vec") }?;
        let slice = unsafe { slice_or_err(data, len, "data") }?;
        fn run<R: Backend>(c: &GpuContext, v: &mut LsVec, s: &[f32]) -> FfiResult<()>
        where
            LsVec: TypedRef<R, f32, Target = DeviceVec<f32>>,
        {
            vec_write_impl::<R, f32>(c, v, s)
        }
        dispatch_ctx!(ctx, run, vec, slice)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_to_f64(
    ctx: *const LsContext,
    vec: *const LsVec,
    out_data: *mut f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let vec = unsafe { ref_or_err(vec, "vec") }?;
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data") }?;
        fn run<R: Backend>(c: &GpuContext, v: &LsVec, o: &mut [f64]) -> FfiResult<()>
        where
            LsVec: TypedRef<R, f64, Target = DeviceVec<f64>>,
        {
            vec_to_host_impl::<R, f64>(c, v, o)
        }
        dispatch_ctx!(ctx, run, vec, out)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_to_f32(
    ctx: *const LsContext,
    vec: *const LsVec,
    out_data: *mut f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let vec = unsafe { ref_or_err(vec, "vec") }?;
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data") }?;
        fn run<R: Backend>(c: &GpuContext, v: &LsVec, o: &mut [f32]) -> FfiResult<()>
        where
            LsVec: TypedRef<R, f32, Target = DeviceVec<f32>>,
        {
            vec_to_host_impl::<R, f32>(c, v, o)
        }
        dispatch_ctx!(ctx, run, vec, out)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_copy(
    ctx: *const LsContext,
    src: *const LsVec,
    dst: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let src = unsafe { ref_or_err(src, "src") }?;
        let dst = unsafe { mut_or_err(dst, "dst") }?;
        dispatch_ctx_dtype!(ctx, src.dtype(), vec_copy_impl, src, dst)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_cast(
    ctx: *const LsContext,
    src: *const LsVec,
    dst_dtype: LsDtype,
    out_vec: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let src = unsafe { ref_or_err(src, "src") }?;
        let dt = ctx.check_dtype(dst_dtype)?;
        let out = dispatch_ctx!(ctx, vec_cast_impl, src, dt)?;
        unsafe { write_out_handle(out_vec, out, "out_vec") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_len(vec: *const LsVec) -> usize {
    if vec.is_null() {
        return 0;
    }
    unsafe { (*vec).len() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_dtype(vec: *const LsVec) -> LsDtype {
    if vec.is_null() {
        return -1;
    }
    unsafe { (*vec).dtype() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_destroy(vec: *mut LsVec) {
    unsafe { destroy_handle(vec) };
}

// ============================================================================
// DenseMatrix (`ls_dense_*`)
// ============================================================================

fn dense_zeros_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    nrows: usize,
    ncols: usize,
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    Ok(LsDense::from_typed(ctx.dense_zeros::<F>(nrows, ncols)))
}

fn dense_from_col_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    nrows: usize,
    ncols: usize,
    data: &[F],
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    Ok(LsDense::from_typed(
        ctx.dense_from_col_major(nrows, ncols, data)?,
    ))
}

fn dense_from_row_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    nrows: usize,
    ncols: usize,
    data: &[F],
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    Ok(LsDense::from_typed(
        ctx.dense_from_row_major(nrows, ncols, data)?,
    ))
}

fn dense_write_col_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    m: &mut LsDense,
    data: &[F],
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let dm = m.borrow_typed_mut("ls_dense_write_col_major")?;
    dm.write_col_major(ctx, data)?;
    Ok(())
}

fn dense_write_row_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    m: &mut LsDense,
    data: &[F],
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let dm = m.borrow_typed_mut("ls_dense_write_row_major")?;
    dm.write_row_major(ctx, data)?;
    Ok(())
}

fn dense_to_col_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    m: &LsDense,
    out: &mut [F],
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let dm = m.borrow_typed("ls_dense_to_col_major")?;
    let expected = dm.nrows() * dm.ncols();
    if out.len() != expected {
        return Err(FfiError::new(
            LS_ERR_DIMENSION_MISMATCH,
            format!(
                "ls_dense_to_col_major output len {} != nrows*ncols ({expected})",
                out.len()
            ),
        ));
    }
    let host = dm.to_col_major_vec(ctx)?;
    out.copy_from_slice(&host);
    Ok(())
}

fn dense_to_row_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    m: &LsDense,
    out: &mut [F],
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let dm = m.borrow_typed("ls_dense_to_row_major")?;
    let expected = dm.nrows() * dm.ncols();
    if out.len() != expected {
        return Err(FfiError::new(
            LS_ERR_DIMENSION_MISMATCH,
            format!(
                "ls_dense_to_row_major output len {} != nrows*ncols ({expected})",
                out.len()
            ),
        ));
    }
    let host = dm.to_row_major_vec(ctx)?;
    out.copy_from_slice(&host);
    Ok(())
}

fn dense_copy_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    src: &LsDense,
    dst: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let s = src.borrow_typed("ls_dense_copy")?;
    let d = dst.borrow_typed_mut("ls_dense_copy")?;
    d.copy_from(ctx, s)?;
    Ok(())
}

fn dense_cast_impl<R: Backend>(
    ctx: &GpuContext,
    src: &LsDense,
    dst_dtype: LsDtype,
) -> FfiResult<LsDense>
where
    LsDense:
        TypedRef<R, f32, Target = DenseMatrix<f32>> + TypedRef<R, f64, Target = DenseMatrix<f64>>,
{
    match (src.dtype(), dst_dtype) {
        (LS_DTYPE_F32, LS_DTYPE_F32) => {
            let s = <LsDense as TypedRef<R, f32>>::borrow_typed(src, "ls_dense_cast")?;
            Ok(<LsDense as TypedRef<R, f32>>::from_typed(
                s.clone_device(ctx),
            ))
        }
        (LS_DTYPE_F64, LS_DTYPE_F64) => {
            let s = <LsDense as TypedRef<R, f64>>::borrow_typed(src, "ls_dense_cast")?;
            Ok(<LsDense as TypedRef<R, f64>>::from_typed(
                s.clone_device(ctx),
            ))
        }
        (LS_DTYPE_F64, LS_DTYPE_F32) => {
            let s = <LsDense as TypedRef<R, f64>>::borrow_typed(src, "ls_dense_cast")?;
            Ok(<LsDense as TypedRef<R, f32>>::from_typed(cast_dense::<
                f64,
                f32,
            >(
                ctx, s
            )))
        }
        (LS_DTYPE_F32, LS_DTYPE_F64) => {
            let s = <LsDense as TypedRef<R, f32>>::borrow_typed(src, "ls_dense_cast")?;
            Ok(<LsDense as TypedRef<R, f64>>::from_typed(cast_dense::<
                f32,
                f64,
            >(
                ctx, s
            )))
        }
        _ => Err(FfiError::invalid("invalid dtype in ls_dense_cast")),
    }
}

fn dense_add_diag_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    m: &mut LsDense,
    lambda: f64,
    diag_vec: Option<&LsVec>,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let dm = m.borrow_typed_mut("ls_dense_add_diagonal")?;
    let dv = match diag_vec {
        Some(v) => Some(v.borrow_typed("ls_dense_add_diagonal")?),
        None => None,
    };
    dense_add_diagonal(ctx, dm, F::from_f64_val(lambda), dv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_create_zeros(
    ctx: *const LsContext,
    dtype: LsDtype,
    nrows: usize,
    ncols: usize,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let m = dispatch_ctx_dtype!(ctx, dtype, dense_zeros_impl, nrows, ncols)?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_from_col_major_f64(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    data: *const f64,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let slice = unsafe { slice_or_err(data, nrows * ncols, "data") }?;
        fn run<R: Backend>(c: &GpuContext, nr: usize, nc: usize, s: &[f64]) -> FfiResult<LsDense>
        where
            LsDense: TypedRef<R, f64, Target = DenseMatrix<f64>>,
        {
            dense_from_col_impl::<R, f64>(c, nr, nc, s)
        }
        let m = dispatch_ctx!(ctx, run, nrows, ncols, slice)?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_from_col_major_f32(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    data: *const f32,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let slice = unsafe { slice_or_err(data, nrows * ncols, "data") }?;
        fn run<R: Backend>(c: &GpuContext, nr: usize, nc: usize, s: &[f32]) -> FfiResult<LsDense>
        where
            LsDense: TypedRef<R, f32, Target = DenseMatrix<f32>>,
        {
            dense_from_col_impl::<R, f32>(c, nr, nc, s)
        }
        let m = dispatch_ctx!(ctx, run, nrows, ncols, slice)?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_from_row_major_f64(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    data: *const f64,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let slice = unsafe { slice_or_err(data, nrows * ncols, "data") }?;
        fn run<R: Backend>(c: &GpuContext, nr: usize, nc: usize, s: &[f64]) -> FfiResult<LsDense>
        where
            LsDense: TypedRef<R, f64, Target = DenseMatrix<f64>>,
        {
            dense_from_row_impl::<R, f64>(c, nr, nc, s)
        }
        let m = dispatch_ctx!(ctx, run, nrows, ncols, slice)?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_from_row_major_f32(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    data: *const f32,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let slice = unsafe { slice_or_err(data, nrows * ncols, "data") }?;
        fn run<R: Backend>(c: &GpuContext, nr: usize, nc: usize, s: &[f32]) -> FfiResult<LsDense>
        where
            LsDense: TypedRef<R, f32, Target = DenseMatrix<f32>>,
        {
            dense_from_row_impl::<R, f32>(c, nr, nc, s)
        }
        let m = dispatch_ctx!(ctx, run, nrows, ncols, slice)?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_write_col_major_f64(
    ctx: *const LsContext,
    mat: *mut LsDense,
    data: *const f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { mut_or_err(mat, "mat") }?;
        let slice = unsafe { slice_or_err(data, len, "data") }?;
        fn run<R: Backend>(c: &GpuContext, m: &mut LsDense, s: &[f64]) -> FfiResult<()>
        where
            LsDense: TypedRef<R, f64, Target = DenseMatrix<f64>>,
        {
            dense_write_col_impl::<R, f64>(c, m, s)
        }
        dispatch_ctx!(ctx, run, mat, slice)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_write_col_major_f32(
    ctx: *const LsContext,
    mat: *mut LsDense,
    data: *const f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { mut_or_err(mat, "mat") }?;
        let slice = unsafe { slice_or_err(data, len, "data") }?;
        fn run<R: Backend>(c: &GpuContext, m: &mut LsDense, s: &[f32]) -> FfiResult<()>
        where
            LsDense: TypedRef<R, f32, Target = DenseMatrix<f32>>,
        {
            dense_write_col_impl::<R, f32>(c, m, s)
        }
        dispatch_ctx!(ctx, run, mat, slice)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_write_row_major_f64(
    ctx: *const LsContext,
    mat: *mut LsDense,
    data: *const f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { mut_or_err(mat, "mat") }?;
        let slice = unsafe { slice_or_err(data, len, "data") }?;
        fn run<R: Backend>(c: &GpuContext, m: &mut LsDense, s: &[f64]) -> FfiResult<()>
        where
            LsDense: TypedRef<R, f64, Target = DenseMatrix<f64>>,
        {
            dense_write_row_impl::<R, f64>(c, m, s)
        }
        dispatch_ctx!(ctx, run, mat, slice)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_write_row_major_f32(
    ctx: *const LsContext,
    mat: *mut LsDense,
    data: *const f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { mut_or_err(mat, "mat") }?;
        let slice = unsafe { slice_or_err(data, len, "data") }?;
        fn run<R: Backend>(c: &GpuContext, m: &mut LsDense, s: &[f32]) -> FfiResult<()>
        where
            LsDense: TypedRef<R, f32, Target = DenseMatrix<f32>>,
        {
            dense_write_row_impl::<R, f32>(c, m, s)
        }
        dispatch_ctx!(ctx, run, mat, slice)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_to_col_major_f64(
    ctx: *const LsContext,
    mat: *const LsDense,
    out_data: *mut f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { ref_or_err(mat, "mat") }?;
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data") }?;
        fn run<R: Backend>(c: &GpuContext, m: &LsDense, o: &mut [f64]) -> FfiResult<()>
        where
            LsDense: TypedRef<R, f64, Target = DenseMatrix<f64>>,
        {
            dense_to_col_impl::<R, f64>(c, m, o)
        }
        dispatch_ctx!(ctx, run, mat, out)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_to_col_major_f32(
    ctx: *const LsContext,
    mat: *const LsDense,
    out_data: *mut f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { ref_or_err(mat, "mat") }?;
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data") }?;
        fn run<R: Backend>(c: &GpuContext, m: &LsDense, o: &mut [f32]) -> FfiResult<()>
        where
            LsDense: TypedRef<R, f32, Target = DenseMatrix<f32>>,
        {
            dense_to_col_impl::<R, f32>(c, m, o)
        }
        dispatch_ctx!(ctx, run, mat, out)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_to_row_major_f64(
    ctx: *const LsContext,
    mat: *const LsDense,
    out_data: *mut f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { ref_or_err(mat, "mat") }?;
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data") }?;
        fn run<R: Backend>(c: &GpuContext, m: &LsDense, o: &mut [f64]) -> FfiResult<()>
        where
            LsDense: TypedRef<R, f64, Target = DenseMatrix<f64>>,
        {
            dense_to_row_impl::<R, f64>(c, m, o)
        }
        dispatch_ctx!(ctx, run, mat, out)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_to_row_major_f32(
    ctx: *const LsContext,
    mat: *const LsDense,
    out_data: *mut f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { ref_or_err(mat, "mat") }?;
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data") }?;
        fn run<R: Backend>(c: &GpuContext, m: &LsDense, o: &mut [f32]) -> FfiResult<()>
        where
            LsDense: TypedRef<R, f32, Target = DenseMatrix<f32>>,
        {
            dense_to_row_impl::<R, f32>(c, m, o)
        }
        dispatch_ctx!(ctx, run, mat, out)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_copy(
    ctx: *const LsContext,
    src: *const LsDense,
    dst: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let src = unsafe { ref_or_err(src, "src") }?;
        let dst = unsafe { mut_or_err(dst, "dst") }?;
        dispatch_ctx_dtype!(ctx, src.dtype(), dense_copy_impl, src, dst)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_cast(
    ctx: *const LsContext,
    src: *const LsDense,
    dst_dtype: LsDtype,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let src = unsafe { ref_or_err(src, "src") }?;
        let dt = ctx.check_dtype(dst_dtype)?;
        let out = dispatch_ctx!(ctx, dense_cast_impl, src, dt)?;
        unsafe { write_out_handle(out_mat, out, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_add_diagonal(
    ctx: *const LsContext,
    mat: *mut LsDense,
    lambda: f64,
    diag_vec: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let mat = unsafe { mut_or_err(mat, "mat") }?;
        let dv = if diag_vec.is_null() {
            None
        } else {
            Some(unsafe { &*diag_vec })
        };
        dispatch_ctx_dtype!(ctx, mat.dtype(), dense_add_diag_impl, mat, lambda, dv)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_nrows(mat: *const LsDense) -> usize {
    if mat.is_null() {
        return 0;
    }
    match unsafe { &(*mat).inner } {
        crate::types::DenseInner::F32(m) => m.nrows(),
        crate::types::DenseInner::F64(m) => m.nrows(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_ncols(mat: *const LsDense) -> usize {
    if mat.is_null() {
        return 0;
    }
    match unsafe { &(*mat).inner } {
        crate::types::DenseInner::F32(m) => m.ncols(),
        crate::types::DenseInner::F64(m) => m.ncols(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_dtype(mat: *const LsDense) -> LsDtype {
    if mat.is_null() {
        return -1;
    }
    unsafe { (*mat).dtype() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_destroy(mat: *mut LsDense) {
    unsafe { destroy_handle(mat) };
}

// ============================================================================
// CsrMatrix (`ls_csr_*`)
// ============================================================================

fn csr_from_host_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    nrows: usize,
    ncols: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    Ok(LsCsr::from_typed(
        ctx.csr_from_host(nrows, ncols, row_ptr, col_ind, values)?,
    ))
}

fn csr_from_sym_tri_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    n: usize,
    uplo: LsUplo,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let uplo = parse_uplo(uplo)?;
    Ok(LsCsr::from_typed(ctx.csr_from_symmetric_triangle(
        n, uplo, row_ptr, col_ind, values,
    )?))
}

fn csr_from_coo_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    nrows: usize,
    ncols: usize,
    rows: &[i32],
    cols: &[i32],
    values: &[F],
) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    Ok(LsCsr::from_typed(
        ctx.csr_from_coo(nrows, ncols, rows, cols, values)?,
    ))
}

fn csr_update_vals_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    csr: &mut LsCsr,
    values: &[F],
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let m = csr.borrow_typed_mut("ls_csr_update_values")?;
    m.update_values(ctx, values)?;
    Ok(())
}

fn csr_update_vals_dev_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    csr: &mut LsCsr,
    values: &LsVec,
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let m = csr.borrow_typed_mut("ls_csr_update_values_device")?;
    let v = values.borrow_typed("ls_csr_update_values_device")?;
    m.update_values_device(ctx, v)?;
    Ok(())
}

fn csr_sort_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext, csr: &mut LsCsr) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let m = csr.borrow_typed_mut("ls_csr_sort_indices")?;
    m.sort_indices(ctx)?;
    Ok(())
}

fn csr_extract_diag_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    csr: &LsCsr,
) -> FfiResult<LsVec>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let m = csr.borrow_typed("ls_csr_extract_diagonal")?;
    Ok(LsVec::from_typed(m.extract_diagonal(ctx)?))
}

fn csr_add_diag_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    csr: &mut LsCsr,
    lambda: f64,
    diag_vec: Option<&LsVec>,
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let m = csr.borrow_typed_mut("ls_csr_add_diagonal")?;
    let dv = match diag_vec {
        Some(v) => Some(v.borrow_typed("ls_csr_add_diagonal")?),
        None => None,
    };
    csr_add_diagonal(ctx, m, F::from_f64_val(lambda), dv)?;
    Ok(())
}

fn csr_scale_cols_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    csr: &mut LsCsr,
    scales: &LsVec,
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let m = csr.borrow_typed_mut("ls_csr_scale_cols")?;
    let s = scales.borrow_typed("ls_csr_scale_cols")?;
    csr_scale_cols(ctx, m, s)?;
    Ok(())
}

fn csr_row_norms_sq_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    csr: &LsCsr,
    out: &mut LsVec,
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let m = csr.borrow_typed("ls_csr_row_norms_sq")?;
    let o = out.borrow_typed_mut("ls_csr_row_norms_sq")?;
    let norms = csr_row_norms_sq(ctx, m);
    o.copy_from(ctx, &norms)?;
    Ok(())
}

fn csr_cast_impl<R: Backend>(ctx: &GpuContext, src: &LsCsr, dst_dtype: LsDtype) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, f32, Target = CsrMatrix<f32>> + TypedRef<R, f64, Target = CsrMatrix<f64>>,
{
    match (src.dtype(), dst_dtype) {
        (LS_DTYPE_F32, LS_DTYPE_F32) => {
            let s = <LsCsr as TypedRef<R, f32>>::borrow_typed(src, "ls_csr_cast")?;
            Ok(<LsCsr as TypedRef<R, f32>>::from_typed(csr_cast_values::<
                f32,
                f32,
            >(
                ctx, s
            )))
        }
        (LS_DTYPE_F64, LS_DTYPE_F64) => {
            let s = <LsCsr as TypedRef<R, f64>>::borrow_typed(src, "ls_csr_cast")?;
            Ok(<LsCsr as TypedRef<R, f64>>::from_typed(csr_cast_values::<
                f64,
                f64,
            >(
                ctx, s
            )))
        }
        (LS_DTYPE_F64, LS_DTYPE_F32) => {
            let s = <LsCsr as TypedRef<R, f64>>::borrow_typed(src, "ls_csr_cast")?;
            Ok(<LsCsr as TypedRef<R, f32>>::from_typed(csr_cast_values::<
                f64,
                f32,
            >(
                ctx, s
            )))
        }
        (LS_DTYPE_F32, LS_DTYPE_F64) => {
            let s = <LsCsr as TypedRef<R, f32>>::borrow_typed(src, "ls_csr_cast")?;
            Ok(<LsCsr as TypedRef<R, f64>>::from_typed(csr_cast_values::<
                f32,
                f64,
            >(
                ctx, s
            )))
        }
        _ => Err(FfiError::invalid("invalid dtype in ls_csr_cast")),
    }
}

fn csr_to_host_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    csr: &LsCsr,
    out_rp: &mut [i32],
    out_ci: &mut [i32],
    out_vals: &mut [F],
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let m = csr.borrow_typed("ls_csr_to_host")?;
    if out_rp.len() != m.nrows() + 1 || out_ci.len() != m.nnz() || out_vals.len() != m.nnz() {
        return Err(FfiError::new(
            LS_ERR_DIMENSION_MISMATCH,
            "ls_csr_to_host output buffer sizes do not match (nrows+1, nnz, nnz)",
        ));
    }
    let (rp, ci, vals) = m.to_host(ctx)?;
    out_rp.copy_from_slice(&rp);
    out_ci.copy_from_slice(&ci);
    out_vals.copy_from_slice(&vals);
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_from_host_f64(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    values: *const f64,
    nnz: usize,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr") }?;
        let ci = unsafe { slice_or_err(col_ind, nnz, "col_ind") }?;
        let vals = unsafe { slice_or_err(values, nnz, "values") }?;
        fn run<R: Backend>(
            c: &GpuContext,
            nr: usize,
            nc: usize,
            rp: &[i32],
            ci: &[i32],
            v: &[f64],
        ) -> FfiResult<LsCsr>
        where
            LsCsr: TypedRef<R, f64, Target = CsrMatrix<f64>>,
        {
            csr_from_host_impl::<R, f64>(c, nr, nc, rp, ci, v)
        }
        let m = dispatch_ctx!(ctx, run, nrows, ncols, rp, ci, vals)?;
        unsafe { write_out_handle(out_csr, m, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_from_host_f32(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    values: *const f32,
    nnz: usize,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr") }?;
        let ci = unsafe { slice_or_err(col_ind, nnz, "col_ind") }?;
        let vals = unsafe { slice_or_err(values, nnz, "values") }?;
        fn run<R: Backend>(
            c: &GpuContext,
            nr: usize,
            nc: usize,
            rp: &[i32],
            ci: &[i32],
            v: &[f32],
        ) -> FfiResult<LsCsr>
        where
            LsCsr: TypedRef<R, f32, Target = CsrMatrix<f32>>,
        {
            csr_from_host_impl::<R, f32>(c, nr, nc, rp, ci, v)
        }
        let m = dispatch_ctx!(ctx, run, nrows, ncols, rp, ci, vals)?;
        unsafe { write_out_handle(out_csr, m, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_from_symmetric_triangle_f64(
    ctx: *const LsContext,
    n: usize,
    uplo: LsUplo,
    row_ptr: *const i32,
    col_ind: *const i32,
    values: *const f64,
    nnz: usize,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let rp = unsafe { slice_or_err(row_ptr, n + 1, "row_ptr") }?;
        let ci = unsafe { slice_or_err(col_ind, nnz, "col_ind") }?;
        let vals = unsafe { slice_or_err(values, nnz, "values") }?;
        fn run<R: Backend>(
            c: &GpuContext,
            n: usize,
            u: LsUplo,
            rp: &[i32],
            ci: &[i32],
            v: &[f64],
        ) -> FfiResult<LsCsr>
        where
            LsCsr: TypedRef<R, f64, Target = CsrMatrix<f64>>,
        {
            csr_from_sym_tri_impl::<R, f64>(c, n, u, rp, ci, v)
        }
        let m = dispatch_ctx!(ctx, run, n, uplo, rp, ci, vals)?;
        unsafe { write_out_handle(out_csr, m, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_from_symmetric_triangle_f32(
    ctx: *const LsContext,
    n: usize,
    uplo: LsUplo,
    row_ptr: *const i32,
    col_ind: *const i32,
    values: *const f32,
    nnz: usize,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let rp = unsafe { slice_or_err(row_ptr, n + 1, "row_ptr") }?;
        let ci = unsafe { slice_or_err(col_ind, nnz, "col_ind") }?;
        let vals = unsafe { slice_or_err(values, nnz, "values") }?;
        fn run<R: Backend>(
            c: &GpuContext,
            n: usize,
            u: LsUplo,
            rp: &[i32],
            ci: &[i32],
            v: &[f32],
        ) -> FfiResult<LsCsr>
        where
            LsCsr: TypedRef<R, f32, Target = CsrMatrix<f32>>,
        {
            csr_from_sym_tri_impl::<R, f32>(c, n, u, rp, ci, v)
        }
        let m = dispatch_ctx!(ctx, run, n, uplo, rp, ci, vals)?;
        unsafe { write_out_handle(out_csr, m, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_from_coo_f64(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    rows: *const i32,
    cols: *const i32,
    values: *const f64,
    num_triplets: usize,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let r = unsafe { slice_or_err(rows, num_triplets, "rows") }?;
        let c = unsafe { slice_or_err(cols, num_triplets, "cols") }?;
        let v = unsafe { slice_or_err(values, num_triplets, "values") }?;
        fn run<R: Backend>(
            ctx: &GpuContext,
            nr: usize,
            nc: usize,
            r: &[i32],
            c: &[i32],
            v: &[f64],
        ) -> FfiResult<LsCsr>
        where
            LsCsr: TypedRef<R, f64, Target = CsrMatrix<f64>>,
        {
            csr_from_coo_impl::<R, f64>(ctx, nr, nc, r, c, v)
        }
        let m = dispatch_ctx!(ctx, run, nrows, ncols, r, c, v)?;
        unsafe { write_out_handle(out_csr, m, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_from_coo_f32(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    rows: *const i32,
    cols: *const i32,
    values: *const f32,
    num_triplets: usize,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let r = unsafe { slice_or_err(rows, num_triplets, "rows") }?;
        let c = unsafe { slice_or_err(cols, num_triplets, "cols") }?;
        let v = unsafe { slice_or_err(values, num_triplets, "values") }?;
        fn run<R: Backend>(
            ctx: &GpuContext,
            nr: usize,
            nc: usize,
            r: &[i32],
            c: &[i32],
            v: &[f32],
        ) -> FfiResult<LsCsr>
        where
            LsCsr: TypedRef<R, f32, Target = CsrMatrix<f32>>,
        {
            csr_from_coo_impl::<R, f32>(ctx, nr, nc, r, c, v)
        }
        let m = dispatch_ctx!(ctx, run, nrows, ncols, r, c, v)?;
        unsafe { write_out_handle(out_csr, m, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_update_values_f64(
    ctx: *const LsContext,
    csr: *mut LsCsr,
    values: *const f64,
    nnz: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { mut_or_err(csr, "csr") }?;
        let vals = unsafe { slice_or_err(values, nnz, "values") }?;
        fn run<R: Backend>(c: &GpuContext, m: &mut LsCsr, v: &[f64]) -> FfiResult<()>
        where
            LsCsr: TypedRef<R, f64, Target = CsrMatrix<f64>>,
        {
            csr_update_vals_impl::<R, f64>(c, m, v)
        }
        dispatch_ctx!(ctx, run, csr, vals)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_update_values_f32(
    ctx: *const LsContext,
    csr: *mut LsCsr,
    values: *const f32,
    nnz: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { mut_or_err(csr, "csr") }?;
        let vals = unsafe { slice_or_err(values, nnz, "values") }?;
        fn run<R: Backend>(c: &GpuContext, m: &mut LsCsr, v: &[f32]) -> FfiResult<()>
        where
            LsCsr: TypedRef<R, f32, Target = CsrMatrix<f32>>,
        {
            csr_update_vals_impl::<R, f32>(c, m, v)
        }
        dispatch_ctx!(ctx, run, csr, vals)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_update_values_device(
    ctx: *const LsContext,
    csr: *mut LsCsr,
    values: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { mut_or_err(csr, "csr") }?;
        let values = unsafe { ref_or_err(values, "values") }?;
        dispatch_ctx_dtype!(ctx, csr.dtype(), csr_update_vals_dev_impl, csr, values)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_to_host_f64(
    ctx: *const LsContext,
    csr: *const LsCsr,
    out_row_ptr: *mut i32,
    out_col_ind: *mut i32,
    out_values: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { ref_or_err(csr, "csr") }?;
        let nrows = unsafe { ls_csr_nrows(csr) };
        let nnz = unsafe { ls_csr_nnz(csr) };
        let rp = unsafe { mut_slice_or_err(out_row_ptr, nrows + 1, "out_row_ptr") }?;
        let ci = unsafe { mut_slice_or_err(out_col_ind, nnz, "out_col_ind") }?;
        let vals = unsafe { mut_slice_or_err(out_values, nnz, "out_values") }?;
        fn run<R: Backend>(
            c: &GpuContext,
            m: &LsCsr,
            rp: &mut [i32],
            ci: &mut [i32],
            v: &mut [f64],
        ) -> FfiResult<()>
        where
            LsCsr: TypedRef<R, f64, Target = CsrMatrix<f64>>,
        {
            csr_to_host_impl::<R, f64>(c, m, rp, ci, v)
        }
        dispatch_ctx!(ctx, run, csr, rp, ci, vals)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_to_host_f32(
    ctx: *const LsContext,
    csr: *const LsCsr,
    out_row_ptr: *mut i32,
    out_col_ind: *mut i32,
    out_values: *mut f32,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { ref_or_err(csr, "csr") }?;
        let nrows = unsafe { ls_csr_nrows(csr) };
        let nnz = unsafe { ls_csr_nnz(csr) };
        let rp = unsafe { mut_slice_or_err(out_row_ptr, nrows + 1, "out_row_ptr") }?;
        let ci = unsafe { mut_slice_or_err(out_col_ind, nnz, "out_col_ind") }?;
        let vals = unsafe { mut_slice_or_err(out_values, nnz, "out_values") }?;
        fn run<R: Backend>(
            c: &GpuContext,
            m: &LsCsr,
            rp: &mut [i32],
            ci: &mut [i32],
            v: &mut [f32],
        ) -> FfiResult<()>
        where
            LsCsr: TypedRef<R, f32, Target = CsrMatrix<f32>>,
        {
            csr_to_host_impl::<R, f32>(c, m, rp, ci, v)
        }
        dispatch_ctx!(ctx, run, csr, rp, ci, vals)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_sort_indices(ctx: *const LsContext, csr: *mut LsCsr) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { mut_or_err(csr, "csr") }?;
        dispatch_ctx_dtype!(ctx, csr.dtype(), csr_sort_impl, csr)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_cast(
    ctx: *const LsContext,
    src: *const LsCsr,
    dst_dtype: LsDtype,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let src = unsafe { ref_or_err(src, "src") }?;
        let dt = ctx.check_dtype(dst_dtype)?;
        let out = dispatch_ctx!(ctx, csr_cast_impl, src, dt)?;
        unsafe { write_out_handle(out_csr, out, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_extract_diagonal(
    ctx: *const LsContext,
    csr: *const LsCsr,
    out_diag: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { ref_or_err(csr, "csr") }?;
        let d = dispatch_ctx_dtype!(ctx, csr.dtype(), csr_extract_diag_impl, csr)?;
        unsafe { write_out_handle(out_diag, d, "out_diag") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_add_diagonal(
    ctx: *const LsContext,
    csr: *mut LsCsr,
    lambda: f64,
    diag_vec: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { mut_or_err(csr, "csr") }?;
        let dv = if diag_vec.is_null() {
            None
        } else {
            Some(unsafe { &*diag_vec })
        };
        dispatch_ctx_dtype!(ctx, csr.dtype(), csr_add_diag_impl, csr, lambda, dv)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_scale_cols(
    ctx: *const LsContext,
    csr: *mut LsCsr,
    scales: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { mut_or_err(csr, "csr") }?;
        let scales = unsafe { ref_or_err(scales, "scales") }?;
        dispatch_ctx_dtype!(ctx, csr.dtype(), csr_scale_cols_impl, csr, scales)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_row_norms_sq(
    ctx: *const LsContext,
    csr: *const LsCsr,
    out_norms_sq: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let csr = unsafe { ref_or_err(csr, "csr") }?;
        let out_norms_sq = unsafe { mut_or_err(out_norms_sq, "out_norms_sq") }?;
        dispatch_ctx_dtype!(ctx, csr.dtype(), csr_row_norms_sq_impl, csr, out_norms_sq)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_nrows(csr: *const LsCsr) -> usize {
    if csr.is_null() {
        return 0;
    }
    match unsafe { &(*csr).inner } {
        crate::types::CsrInner::F32(m) => m.nrows(),
        crate::types::CsrInner::F64(m) => m.nrows(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_ncols(csr: *const LsCsr) -> usize {
    if csr.is_null() {
        return 0;
    }
    match unsafe { &(*csr).inner } {
        crate::types::CsrInner::F32(m) => m.ncols(),
        crate::types::CsrInner::F64(m) => m.ncols(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_nnz(csr: *const LsCsr) -> usize {
    if csr.is_null() {
        return 0;
    }
    match unsafe { &(*csr).inner } {
        crate::types::CsrInner::F32(m) => m.nnz(),
        crate::types::CsrInner::F64(m) => m.nnz(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_dtype(csr: *const LsCsr) -> LsDtype {
    if csr.is_null() {
        return -1;
    }
    unsafe { (*csr).dtype() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_destroy(csr: *mut LsCsr) {
    unsafe { destroy_handle(csr) };
}

// ============================================================================
// BatchedDenseMatrix (`ls_batched_*`)
// ============================================================================

fn batched_zeros_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    batch_count: usize,
    nrows: usize,
    ncols: usize,
) -> FfiResult<LsBatched>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<F>>,
{
    Ok(LsBatched::from_typed(BatchedDenseMatrix::zeros(
        ctx,
        batch_count,
        nrows,
        ncols,
    )))
}

fn batched_from_slice_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    batch_count: usize,
    nrows: usize,
    ncols: usize,
    data: &[F],
) -> FfiResult<LsBatched>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<F>>,
{
    Ok(LsBatched::from_typed(BatchedDenseMatrix::from_col_major(
        ctx,
        batch_count,
        nrows,
        ncols,
        data,
    )?))
}

fn batched_to_host_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    b: &LsBatched,
    out: &mut [F],
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<F>>,
{
    let bm = b.borrow_typed("ls_batched_to_host")?;
    let expected = bm.batch_count() * bm.nrows() * bm.ncols();
    if out.len() != expected {
        return Err(FfiError::new(
            LS_ERR_DIMENSION_MISMATCH,
            format!(
                "ls_batched_to_host output len {} != batch_count*nrows*ncols ({expected})",
                out.len()
            ),
        ));
    }
    let host = bm.to_col_major_vec(ctx)?;
    out.copy_from_slice(&host);
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_create_zeros(
    ctx: *const LsContext,
    dtype: LsDtype,
    batch_count: usize,
    nrows: usize,
    ncols: usize,
    out_batched: *mut *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let b = dispatch_ctx_dtype!(ctx, dtype, batched_zeros_impl, batch_count, nrows, ncols)?;
        unsafe { write_out_handle(out_batched, b, "out_batched") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_from_col_major_f64(
    ctx: *const LsContext,
    batch_count: usize,
    nrows: usize,
    ncols: usize,
    data: *const f64,
    out_batched: *mut *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let slice = unsafe { slice_or_err(data, batch_count * nrows * ncols, "data") }?;
        fn run<R: Backend>(
            c: &GpuContext,
            bc: usize,
            nr: usize,
            nc: usize,
            s: &[f64],
        ) -> FfiResult<LsBatched>
        where
            LsBatched: TypedRef<R, f64, Target = BatchedDenseMatrix<f64>>,
        {
            batched_from_slice_impl::<R, f64>(c, bc, nr, nc, s)
        }
        let b = dispatch_ctx!(ctx, run, batch_count, nrows, ncols, slice)?;
        unsafe { write_out_handle(out_batched, b, "out_batched") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_from_col_major_f32(
    ctx: *const LsContext,
    batch_count: usize,
    nrows: usize,
    ncols: usize,
    data: *const f32,
    out_batched: *mut *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let slice = unsafe { slice_or_err(data, batch_count * nrows * ncols, "data") }?;
        fn run<R: Backend>(
            c: &GpuContext,
            bc: usize,
            nr: usize,
            nc: usize,
            s: &[f32],
        ) -> FfiResult<LsBatched>
        where
            LsBatched: TypedRef<R, f32, Target = BatchedDenseMatrix<f32>>,
        {
            batched_from_slice_impl::<R, f32>(c, bc, nr, nc, s)
        }
        let b = dispatch_ctx!(ctx, run, batch_count, nrows, ncols, slice)?;
        unsafe { write_out_handle(out_batched, b, "out_batched") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_to_col_major_f64(
    ctx: *const LsContext,
    batched: *const LsBatched,
    out_data: *mut f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let batched = unsafe { ref_or_err(batched, "batched") }?;
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data") }?;
        fn run<R: Backend>(c: &GpuContext, b: &LsBatched, o: &mut [f64]) -> FfiResult<()>
        where
            LsBatched: TypedRef<R, f64, Target = BatchedDenseMatrix<f64>>,
        {
            batched_to_host_impl::<R, f64>(c, b, o)
        }
        dispatch_ctx!(ctx, run, batched, out)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_to_col_major_f32(
    ctx: *const LsContext,
    batched: *const LsBatched,
    out_data: *mut f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let batched = unsafe { ref_or_err(batched, "batched") }?;
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data") }?;
        fn run<R: Backend>(c: &GpuContext, b: &LsBatched, o: &mut [f32]) -> FfiResult<()>
        where
            LsBatched: TypedRef<R, f32, Target = BatchedDenseMatrix<f32>>,
        {
            batched_to_host_impl::<R, f32>(c, b, o)
        }
        dispatch_ctx!(ctx, run, batched, out)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_batch_count(batched: *const LsBatched) -> usize {
    if batched.is_null() {
        return 0;
    }
    match unsafe { &(*batched).inner } {
        crate::types::BatchedInner::F32(b) => b.batch_count(),
        crate::types::BatchedInner::F64(b) => b.batch_count(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_nrows(batched: *const LsBatched) -> usize {
    if batched.is_null() {
        return 0;
    }
    match unsafe { &(*batched).inner } {
        crate::types::BatchedInner::F32(b) => b.nrows(),
        crate::types::BatchedInner::F64(b) => b.nrows(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_ncols(batched: *const LsBatched) -> usize {
    if batched.is_null() {
        return 0;
    }
    match unsafe { &(*batched).inner } {
        crate::types::BatchedInner::F32(b) => b.ncols(),
        crate::types::BatchedInner::F64(b) => b.ncols(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_dtype(batched: *const LsBatched) -> LsDtype {
    if batched.is_null() {
        return -1;
    }
    unsafe { (*batched).dtype() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_destroy(batched: *mut LsBatched) {
    unsafe { destroy_handle(batched) };
}
