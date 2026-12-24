//! C-ABI exports for GPU Tensor Decompositions:
//! `DenseTensor` (`ls_tensor_*`), Tucker/HOSVD/HOOI (`ls_hosvd`, `ls_tucker_*`),
//! CP-ALS & MTTKRP (`ls_mttkrp`, `ls_cp_*`), and Tensor-Train SVD & Rounding (`ls_tt_*`).

use core::ffi::c_int;

use libresparse_core::{
    Backend, CpConfig, CpDecomposition, DenseMatrix, DenseTensor, DeviceVec, GpuContext, Transpose,
    TtConfig, TtTensor, TuckerConfig, TuckerDecomposition, cp_als, hosvd_with_config, mttkrp,
    tt_round, tt_svd, tucker_hooi,
};

use crate::error::{
    FfiError, FfiResult, LsStatus, ffi_exec, mut_slice_or_err, ref_or_err, slice_or_err,
    write_out_handle,
};
use crate::types::{
    CpInner, FfiScalar, LS_DTYPE_F32, LS_DTYPE_F64, LsContext, LsCp, LsCpConfig, LsDense, LsDtype,
    LsTensor, LsTranspose, LsTt, LsTtConfig, LsTucker, LsTuckerConfig, LsVec, TensorInner, TtInner,
    TuckerInner, TypedRef, parse_dtype, parse_transpose,
};

// ============================================================================
// DenseTensor (`ls_tensor_*`)
// ============================================================================

fn tensor_zeros_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    shape: &[usize],
) -> FfiResult<LsTensor>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    Ok(LsTensor::from_typed(DenseTensor::<R, F>::zeros(
        ctx.client(),
        shape,
    )?))
}

fn tensor_from_slice_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    shape: &[usize],
    data: &[F],
    row_major: bool,
) -> FfiResult<LsTensor>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let t = if row_major {
        DenseTensor::<R, F>::from_row_major_slice(ctx.client(), shape, data)?
    } else {
        DenseTensor::<R, F>::from_slice(ctx.client(), shape, data)?
    };
    Ok(LsTensor::from_typed(t))
}

fn tensor_to_slice_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
    out: &mut [F],
    row_major: bool,
) -> FfiResult<()>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let t = tensor.borrow_typed("ls_tensor_to")?;
    if out.len() != t.numel() {
        return Err(FfiError::invalid(format!(
            "output buffer length ({}) does not match tensor numel ({})",
            out.len(),
            t.numel()
        )));
    }
    let host = if row_major {
        t.to_row_major_vec(ctx.client())?
    } else {
        t.to_vec(ctx.client())?
    };
    out.copy_from_slice(&host);
    Ok(())
}

fn tensor_unfold_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
    mode: usize,
) -> FfiResult<LsDense>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let t = tensor.borrow_typed("ls_tensor_unfold")?;
    Ok(LsDense::from_typed(t.unfold(ctx.client(), mode)?))
}

fn tensor_fold_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    mat: &LsDense,
    mode: usize,
    shape: &[usize],
) -> FfiResult<LsTensor>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let m = mat.borrow_typed("ls_tensor_fold")?;
    Ok(LsTensor::from_typed(DenseTensor::<R, F>::fold(
        ctx.client(),
        m,
        mode,
        shape,
    )?))
}

fn tensor_ttm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
    mode: usize,
    mat: &LsDense,
    trans: Transpose,
) -> FfiResult<LsTensor>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let t = tensor.borrow_typed("ls_tensor_ttm")?;
    let m = mat.borrow_typed("ls_tensor_ttm")?;
    Ok(LsTensor::from_typed(t.ttm(ctx.client(), mode, m, trans)?))
}

fn tensor_frob_norm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
) -> FfiResult<f64>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let t = tensor.borrow_typed("ls_tensor_frobenius_norm")?;
    Ok(t.frobenius_norm(ctx.client())?)
}

fn tensor_rel_err_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsTensor,
    b: &LsTensor,
) -> FfiResult<f64>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let ta = a.borrow_typed("ls_tensor_relative_error")?;
    let tb = b.borrow_typed("ls_tensor_relative_error")?;
    Ok(ta.relative_error(ctx.client(), tb)?)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_create_zeros(
    ctx: *const LsContext,
    dtype: LsDtype,
    shape: *const usize,
    ndim: usize,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dtype = parse_dtype(dtype)?;
        let shape = unsafe { slice_or_err(shape, ndim, "shape")? };
        let t = dispatch_ctx_dtype!(ctx, dtype, tensor_zeros_impl, shape)?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_from_f64(
    ctx: *const LsContext,
    shape: *const usize,
    ndim: usize,
    data: *const f64,
    len: usize,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let shape = unsafe { slice_or_err(shape, ndim, "shape")? };
        let data = unsafe { slice_or_err(data, len, "data")? };
        let t = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            tensor_from_slice_impl,
            shape,
            data,
            false
        )?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_from_f32(
    ctx: *const LsContext,
    shape: *const usize,
    ndim: usize,
    data: *const f32,
    len: usize,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let shape = unsafe { slice_or_err(shape, ndim, "shape")? };
        let data = unsafe { slice_or_err(data, len, "data")? };
        let t = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            tensor_from_slice_impl,
            shape,
            data,
            false
        )?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_from_row_major_f64(
    ctx: *const LsContext,
    shape: *const usize,
    ndim: usize,
    data: *const f64,
    len: usize,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let shape = unsafe { slice_or_err(shape, ndim, "shape")? };
        let data = unsafe { slice_or_err(data, len, "data")? };
        let t = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            tensor_from_slice_impl,
            shape,
            data,
            true
        )?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_from_row_major_f32(
    ctx: *const LsContext,
    shape: *const usize,
    ndim: usize,
    data: *const f32,
    len: usize,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let shape = unsafe { slice_or_err(shape, ndim, "shape")? };
        let data = unsafe { slice_or_err(data, len, "data")? };
        let t = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            tensor_from_slice_impl,
            shape,
            data,
            true
        )?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_to_f64(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    out_data: *mut f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data")? };
        dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            tensor_to_slice_impl,
            tensor,
            out,
            false
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_to_f32(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    out_data: *mut f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data")? };
        dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            tensor_to_slice_impl,
            tensor,
            out,
            false
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_to_row_major_f64(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    out_data: *mut f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data")? };
        dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            tensor_to_slice_impl,
            tensor,
            out,
            true
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_to_row_major_f32(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    out_data: *mut f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let out = unsafe { mut_slice_or_err(out_data, len, "out_data")? };
        dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            tensor_to_slice_impl,
            tensor,
            out,
            true
        )
    })
}

fn tensor_shape_ref(tensor: &LsTensor) -> &[usize] {
    match &tensor.inner {
        #[cfg(feature = "cuda")]
        TensorInner::CudaF32(t) => t.shape(),
        #[cfg(feature = "cuda")]
        TensorInner::CudaF64(t) => t.shape(),
        #[cfg(feature = "wgpu")]
        TensorInner::WgpuF32(t) => t.shape(),
        #[cfg(feature = "wgpu")]
        TensorInner::WgpuF64(t) => t.shape(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        TensorInner::_None => &[],
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_ndim(tensor: *const LsTensor, out_ndim: *mut usize) -> LsStatus {
    ffi_exec(|| {
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        if out_ndim.is_null() {
            return Err(FfiError::null("out_ndim"));
        }
        unsafe { *out_ndim = tensor_shape_ref(tensor).len() };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_shape(
    tensor: *const LsTensor,
    out_shape: *mut usize,
    ndim: usize,
) -> LsStatus {
    ffi_exec(|| {
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let s = tensor_shape_ref(tensor);
        if ndim != s.len() {
            return Err(FfiError::invalid(format!(
                "out_shape length ({ndim}) != tensor ndim ({})",
                s.len()
            )));
        }
        let out = unsafe { mut_slice_or_err(out_shape, ndim, "out_shape")? };
        out.copy_from_slice(s);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_numel(
    tensor: *const LsTensor,
    out_numel: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        if out_numel.is_null() {
            return Err(FfiError::null("out_numel"));
        }
        let n: usize = tensor_shape_ref(tensor).iter().product();
        unsafe { *out_numel = n };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_unfold(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    mode: usize,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let mat = dispatch_ctx_dtype!(ctx, tensor.dtype(), tensor_unfold_impl, tensor, mode)?;
        unsafe { write_out_handle(out_mat, mat, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_fold(
    ctx: *const LsContext,
    mat: *const LsDense,
    mode: usize,
    shape: *const usize,
    ndim: usize,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let mat = unsafe { ref_or_err(mat, "mat")? };
        let shape = unsafe { slice_or_err(shape, ndim, "shape")? };
        let t = dispatch_ctx_dtype!(ctx, mat.dtype(), tensor_fold_impl, mat, mode, shape)?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_ttm(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    mode: usize,
    mat: *const LsDense,
    trans: LsTranspose,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let mat = unsafe { ref_or_err(mat, "mat")? };
        let trans = parse_transpose(trans)?;
        let out = dispatch_ctx_dtype!(
            ctx,
            tensor.dtype(),
            tensor_ttm_impl,
            tensor,
            mode,
            mat,
            trans
        )?;
        unsafe { write_out_handle(out_tensor, out, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_frobenius_norm(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    out_norm: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        if out_norm.is_null() {
            return Err(FfiError::null("out_norm"));
        }
        let n = dispatch_ctx_dtype!(ctx, tensor.dtype(), tensor_frob_norm_impl, tensor)?;
        unsafe { *out_norm = n };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_relative_error(
    ctx: *const LsContext,
    a: *const LsTensor,
    b: *const LsTensor,
    out_err: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        if out_err.is_null() {
            return Err(FfiError::null("out_err"));
        }
        let err = dispatch_ctx_dtype!(ctx, a.dtype(), tensor_rel_err_impl, a, b)?;
        unsafe { *out_err = err };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_destroy(tensor: *mut LsTensor) {
    if !tensor.is_null() {
        drop(unsafe { Box::from_raw(tensor) });
    }
}

// ============================================================================
// Tucker / HOSVD / HOOI (`ls_hosvd`, `ls_tucker_*`)
// ============================================================================

fn hosvd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
    cfg: &TuckerConfig,
) -> FfiResult<LsTucker>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
    LsTucker: TypedRef<R, F, Target = TuckerDecomposition<R, F>>,
{
    let t = tensor.borrow_typed("ls_hosvd")?;
    Ok(LsTucker::from_typed(hosvd_with_config(
        ctx.client(),
        t,
        cfg,
    )?))
}

fn tucker_hooi_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
    cfg: &TuckerConfig,
) -> FfiResult<LsTucker>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
    LsTucker: TypedRef<R, F, Target = TuckerDecomposition<R, F>>,
{
    let t = tensor.borrow_typed("ls_tucker_hooi")?;
    Ok(LsTucker::from_typed(tucker_hooi(ctx.client(), t, cfg)?))
}

fn tucker_reconstruct_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tucker: &LsTucker,
) -> FfiResult<LsTensor>
where
    LsTucker: TypedRef<R, F, Target = TuckerDecomposition<R, F>>,
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let td = tucker.borrow_typed("ls_tucker_reconstruct")?;
    Ok(LsTensor::from_typed(td.reconstruct(ctx.client())?))
}

fn tucker_core_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tucker: &LsTucker,
) -> FfiResult<LsTensor>
where
    LsTucker: TypedRef<R, F, Target = TuckerDecomposition<R, F>>,
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let td = tucker.borrow_typed("ls_tucker_core")?;
    Ok(LsTensor::from_typed(td.core.clone_device(ctx.client())))
}

fn tucker_factor_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tucker: &LsTucker,
    mode: usize,
) -> FfiResult<LsDense>
where
    LsTucker: TypedRef<R, F, Target = TuckerDecomposition<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let td = tucker.borrow_typed("ls_tucker_factor")?;
    let f = td.factors.get(mode).ok_or_else(|| {
        FfiError::invalid(format!(
            "mode ({mode}) out of range for {}-way Tucker decomposition",
            td.factors.len()
        ))
    })?;
    Ok(LsDense::from_typed(f.clone_device(ctx.client())))
}

fn build_tucker_config(
    ranks: *const usize,
    ndim: usize,
    config: *const LsTuckerConfig,
) -> FfiResult<TuckerConfig> {
    let rank_vec = if ranks.is_null() && ndim == 0 {
        Vec::new()
    } else {
        unsafe { slice_or_err(ranks, ndim, "ranks")? }.to_vec()
    };
    let c = if config.is_null() {
        crate::types::ls_tucker_config_default()
    } else {
        *unsafe { ref_or_err(config, "config")? }
    };
    Ok(c.to_core(rank_vec))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hosvd(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    ranks: *const usize,
    ndim: usize,
    config: *const LsTuckerConfig,
    out_tucker: *mut *mut LsTucker,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let cfg = build_tucker_config(ranks, ndim, config)?;
        let res = dispatch_ctx_dtype!(ctx, tensor.dtype(), hosvd_impl, tensor, &cfg)?;
        unsafe { write_out_handle(out_tucker, res, "out_tucker") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tucker_hooi(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    ranks: *const usize,
    ndim: usize,
    config: *const LsTuckerConfig,
    out_tucker: *mut *mut LsTucker,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let cfg = build_tucker_config(ranks, ndim, config)?;
        let res = dispatch_ctx_dtype!(ctx, tensor.dtype(), tucker_hooi_impl, tensor, &cfg)?;
        unsafe { write_out_handle(out_tucker, res, "out_tucker") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tucker_reconstruct(
    ctx: *const LsContext,
    tucker: *const LsTucker,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tucker = unsafe { ref_or_err(tucker, "tucker")? };
        let t = dispatch_ctx_dtype!(ctx, tucker.dtype(), tucker_reconstruct_impl, tucker)?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tucker_core(
    ctx: *const LsContext,
    tucker: *const LsTucker,
    out_core: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tucker = unsafe { ref_or_err(tucker, "tucker")? };
        let c = dispatch_ctx_dtype!(ctx, tucker.dtype(), tucker_core_impl, tucker)?;
        unsafe { write_out_handle(out_core, c, "out_core") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tucker_factor(
    ctx: *const LsContext,
    tucker: *const LsTucker,
    mode: usize,
    out_factor: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tucker = unsafe { ref_or_err(tucker, "tucker")? };
        let f = dispatch_ctx_dtype!(ctx, tucker.dtype(), tucker_factor_impl, tucker, mode)?;
        unsafe { write_out_handle(out_factor, f, "out_factor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tucker_ranks(
    tucker: *const LsTucker,
    out_ranks: *mut usize,
    ndim: usize,
) -> LsStatus {
    ffi_exec(|| {
        let tucker = unsafe { ref_or_err(tucker, "tucker")? };
        let ranks: &[usize] = match &tucker.inner {
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF32(t) => t.ranks(),
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF64(t) => t.ranks(),
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF32(t) => t.ranks(),
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF64(t) => t.ranks(),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            TuckerInner::_None => &[],
        };
        if ndim != ranks.len() {
            return Err(FfiError::invalid(format!(
                "out_ranks length ({ndim}) != Tucker ndim ({})",
                ranks.len()
            )));
        }
        let out = unsafe { mut_slice_or_err(out_ranks, ndim, "out_ranks")? };
        out.copy_from_slice(ranks);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tucker_info(
    tucker: *const LsTucker,
    out_iterations: *mut usize,
    out_converged: *mut c_int,
    out_compression_ratio: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let tucker = unsafe { ref_or_err(tucker, "tucker")? };
        let (iters, conv, ratio) = match &tucker.inner {
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF32(t) => (t.iterations, t.converged, t.compression_ratio()),
            #[cfg(feature = "cuda")]
            TuckerInner::CudaF64(t) => (t.iterations, t.converged, t.compression_ratio()),
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF32(t) => (t.iterations, t.converged, t.compression_ratio()),
            #[cfg(feature = "wgpu")]
            TuckerInner::WgpuF64(t) => (t.iterations, t.converged, t.compression_ratio()),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            TuckerInner::_None => (0, false, 1.0),
        };
        unsafe {
            if !out_iterations.is_null() {
                *out_iterations = iters;
            }
            if !out_converged.is_null() {
                *out_converged = c_int::from(conv);
            }
            if !out_compression_ratio.is_null() {
                *out_compression_ratio = ratio;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tucker_destroy(tucker: *mut LsTucker) {
    if !tucker.is_null() {
        drop(unsafe { Box::from_raw(tucker) });
    }
}

// ============================================================================
// CP-ALS & MTTKRP (`ls_mttkrp`, `ls_cp_*`)
// ============================================================================

fn mttkrp_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
    factors: &[&LsDense],
    mode: usize,
) -> FfiResult<LsDense>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let t = tensor.borrow_typed("ls_mttkrp")?;
    let mut owned = Vec::with_capacity(factors.len());
    for f in factors {
        let fm = f.borrow_typed("ls_mttkrp")?;
        owned.push(fm.clone_device(ctx.client()));
    }
    Ok(LsDense::from_typed(mttkrp(ctx.client(), t, &owned, mode)?))
}

fn cp_als_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
    cfg: &CpConfig,
) -> FfiResult<LsCp>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
    LsCp: TypedRef<R, F, Target = CpDecomposition<R, F>>,
{
    let t = tensor.borrow_typed("ls_cp_als")?;
    Ok(LsCp::from_typed(cp_als(ctx.client(), t, cfg)?))
}

fn cp_reconstruct_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    cp: &LsCp,
) -> FfiResult<LsTensor>
where
    LsCp: TypedRef<R, F, Target = CpDecomposition<R, F>>,
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let c = cp.borrow_typed("ls_cp_reconstruct")?;
    Ok(LsTensor::from_typed(c.reconstruct(ctx.client())?))
}

fn cp_weights_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, cp: &LsCp) -> FfiResult<LsVec>
where
    LsCp: TypedRef<R, F, Target = CpDecomposition<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let c = cp.borrow_typed("ls_cp_weights")?;
    Ok(LsVec::from_typed(c.weights.clone_device(ctx.client())))
}

fn cp_factor_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    cp: &LsCp,
    mode: usize,
) -> FfiResult<LsDense>
where
    LsCp: TypedRef<R, F, Target = CpDecomposition<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let c = cp.borrow_typed("ls_cp_factor")?;
    let f = c.factors.get(mode).ok_or_else(|| {
        FfiError::invalid(format!(
            "mode ({mode}) out of range for {}-way CP decomposition",
            c.factors.len()
        ))
    })?;
    Ok(LsDense::from_typed(f.clone_device(ctx.client())))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mttkrp(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    factors: *const *const LsDense,
    num_factors: usize,
    mode: usize,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let ptrs = unsafe { slice_or_err(factors, num_factors, "factors")? };
        let mut refs = Vec::with_capacity(num_factors);
        for &p in ptrs {
            refs.push(unsafe { ref_or_err(p, "factors[i]")? });
        }
        let m = dispatch_ctx_dtype!(ctx, tensor.dtype(), mttkrp_impl, tensor, &refs, mode)?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cp_als(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    config: *const LsCpConfig,
    out_cp: *mut *mut LsCp,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let cfg = CpConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let res = dispatch_ctx_dtype!(ctx, tensor.dtype(), cp_als_impl, tensor, &cfg)?;
        unsafe { write_out_handle(out_cp, res, "out_cp") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cp_reconstruct(
    ctx: *const LsContext,
    cp: *const LsCp,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cp = unsafe { ref_or_err(cp, "cp")? };
        let t = dispatch_ctx_dtype!(ctx, cp.dtype(), cp_reconstruct_impl, cp)?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cp_weights(
    ctx: *const LsContext,
    cp: *const LsCp,
    out_weights: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cp = unsafe { ref_or_err(cp, "cp")? };
        let w = dispatch_ctx_dtype!(ctx, cp.dtype(), cp_weights_impl, cp)?;
        unsafe { write_out_handle(out_weights, w, "out_weights") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cp_factor(
    ctx: *const LsContext,
    cp: *const LsCp,
    mode: usize,
    out_factor: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cp = unsafe { ref_or_err(cp, "cp")? };
        let f = dispatch_ctx_dtype!(ctx, cp.dtype(), cp_factor_impl, cp, mode)?;
        unsafe { write_out_handle(out_factor, f, "out_factor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cp_info(
    cp: *const LsCp,
    out_rank: *mut usize,
    out_iterations: *mut usize,
    out_converged: *mut c_int,
    out_fit: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let cp = unsafe { ref_or_err(cp, "cp")? };
        let (rank, iters, conv, fit) = match &cp.inner {
            #[cfg(feature = "cuda")]
            CpInner::CudaF32(c) => (c.rank(), c.iterations, c.converged, c.fit),
            #[cfg(feature = "cuda")]
            CpInner::CudaF64(c) => (c.rank(), c.iterations, c.converged, c.fit),
            #[cfg(feature = "wgpu")]
            CpInner::WgpuF32(c) => (c.rank(), c.iterations, c.converged, c.fit),
            #[cfg(feature = "wgpu")]
            CpInner::WgpuF64(c) => (c.rank(), c.iterations, c.converged, c.fit),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            CpInner::_None => (0, 0, false, 0.0),
        };
        unsafe {
            if !out_rank.is_null() {
                *out_rank = rank;
            }
            if !out_iterations.is_null() {
                *out_iterations = iters;
            }
            if !out_converged.is_null() {
                *out_converged = c_int::from(conv);
            }
            if !out_fit.is_null() {
                *out_fit = fit;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cp_destroy(cp: *mut LsCp) {
    if !cp.is_null() {
        drop(unsafe { Box::from_raw(cp) });
    }
}

// ============================================================================
// Tensor-Train SVD & Rounding (`ls_tt_*`)
// ============================================================================

fn tt_svd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tensor: &LsTensor,
    cfg: &TtConfig,
) -> FfiResult<LsTt>
where
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
    LsTt: TypedRef<R, F, Target = TtTensor<R, F>>,
{
    let t = tensor.borrow_typed("ls_tt_svd")?;
    Ok(LsTt::from_typed(tt_svd(ctx.client(), t, cfg)?))
}

fn tt_round_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tt: &LsTt,
    cfg: &TtConfig,
) -> FfiResult<LsTt>
where
    LsTt: TypedRef<R, F, Target = TtTensor<R, F>>,
{
    let t = tt.borrow_typed("ls_tt_round")?;
    Ok(LsTt::from_typed(tt_round(ctx.client(), t, cfg)?))
}

fn tt_reconstruct_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tt: &LsTt,
) -> FfiResult<LsTensor>
where
    LsTt: TypedRef<R, F, Target = TtTensor<R, F>>,
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let t = tt.borrow_typed("ls_tt_reconstruct")?;
    Ok(LsTensor::from_typed(t.reconstruct(ctx.client())?))
}

fn tt_frob_norm_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, tt: &LsTt) -> FfiResult<f64>
where
    LsTt: TypedRef<R, F, Target = TtTensor<R, F>>,
{
    let t = tt.borrow_typed("ls_tt_frobenius_norm")?;
    Ok(t.frobenius_norm(ctx.client())?)
}

fn tt_dot_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsTt, b: &LsTt) -> FfiResult<f64>
where
    LsTt: TypedRef<R, F, Target = TtTensor<R, F>>,
{
    let ta = a.borrow_typed("ls_tt_dot")?;
    let tb = b.borrow_typed("ls_tt_dot")?;
    Ok(ta.dot(ctx.client(), tb)?)
}

fn tt_core_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    tt: &LsTt,
    mode: usize,
) -> FfiResult<LsTensor>
where
    LsTt: TypedRef<R, F, Target = TtTensor<R, F>>,
    LsTensor: TypedRef<R, F, Target = DenseTensor<R, F>>,
{
    let t = tt.borrow_typed("ls_tt_core")?;
    let c = t.cores.get(mode).ok_or_else(|| {
        FfiError::invalid(format!(
            "mode ({mode}) out of range for {}-way TT tensor",
            t.cores.len()
        ))
    })?;
    Ok(LsTensor::from_typed(c.clone_device(ctx.client())))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_svd(
    ctx: *const LsContext,
    tensor: *const LsTensor,
    config: *const LsTtConfig,
    out_tt: *mut *mut LsTt,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tensor = unsafe { ref_or_err(tensor, "tensor")? };
        let cfg = if config.is_null() {
            TtConfig::default()
        } else {
            TtConfig::from(*unsafe { ref_or_err(config, "config")? })
        };
        let res = dispatch_ctx_dtype!(ctx, tensor.dtype(), tt_svd_impl, tensor, &cfg)?;
        unsafe { write_out_handle(out_tt, res, "out_tt") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_round(
    ctx: *const LsContext,
    tt: *const LsTt,
    config: *const LsTtConfig,
    out_tt: *mut *mut LsTt,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tt = unsafe { ref_or_err(tt, "tt")? };
        let cfg = if config.is_null() {
            TtConfig::default()
        } else {
            TtConfig::from(*unsafe { ref_or_err(config, "config")? })
        };
        let res = dispatch_ctx_dtype!(ctx, tt.dtype(), tt_round_impl, tt, &cfg)?;
        unsafe { write_out_handle(out_tt, res, "out_tt") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_reconstruct(
    ctx: *const LsContext,
    tt: *const LsTt,
    out_tensor: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tt = unsafe { ref_or_err(tt, "tt")? };
        let t = dispatch_ctx_dtype!(ctx, tt.dtype(), tt_reconstruct_impl, tt)?;
        unsafe { write_out_handle(out_tensor, t, "out_tensor") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_frobenius_norm(
    ctx: *const LsContext,
    tt: *const LsTt,
    out_norm: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tt = unsafe { ref_or_err(tt, "tt")? };
        if out_norm.is_null() {
            return Err(FfiError::null("out_norm"));
        }
        let n = dispatch_ctx_dtype!(ctx, tt.dtype(), tt_frob_norm_impl, tt)?;
        unsafe { *out_norm = n };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_dot(
    ctx: *const LsContext,
    a: *const LsTt,
    b: *const LsTt,
    out_dot: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        if out_dot.is_null() {
            return Err(FfiError::null("out_dot"));
        }
        let d = dispatch_ctx_dtype!(ctx, a.dtype(), tt_dot_impl, a, b)?;
        unsafe { *out_dot = d };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_core(
    ctx: *const LsContext,
    tt: *const LsTt,
    mode: usize,
    out_core: *mut *mut LsTensor,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let tt = unsafe { ref_or_err(tt, "tt")? };
        let c = dispatch_ctx_dtype!(ctx, tt.dtype(), tt_core_impl, tt, mode)?;
        unsafe { write_out_handle(out_core, c, "out_core") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_ranks(
    tt: *const LsTt,
    out_ranks: *mut usize,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let tt = unsafe { ref_or_err(tt, "tt")? };
        let ranks: &[usize] = match &tt.inner {
            #[cfg(feature = "cuda")]
            TtInner::CudaF32(t) => t.ranks(),
            #[cfg(feature = "cuda")]
            TtInner::CudaF64(t) => t.ranks(),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF32(t) => t.ranks(),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF64(t) => t.ranks(),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            TtInner::_None => &[],
        };
        if len != ranks.len() {
            return Err(FfiError::invalid(format!(
                "out_ranks length ({len}) != TT ranks length ({})",
                ranks.len()
            )));
        }
        let out = unsafe { mut_slice_or_err(out_ranks, len, "out_ranks")? };
        out.copy_from_slice(ranks);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_info(
    tt: *const LsTt,
    out_ndim: *mut usize,
    out_max_rank: *mut usize,
    out_compression_ratio: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let tt = unsafe { ref_or_err(tt, "tt")? };
        let (ndim, max_r, ratio) = match &tt.inner {
            #[cfg(feature = "cuda")]
            TtInner::CudaF32(t) => (t.ndim(), t.max_rank(), t.compression_ratio()),
            #[cfg(feature = "cuda")]
            TtInner::CudaF64(t) => (t.ndim(), t.max_rank(), t.compression_ratio()),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF32(t) => (t.ndim(), t.max_rank(), t.compression_ratio()),
            #[cfg(feature = "wgpu")]
            TtInner::WgpuF64(t) => (t.ndim(), t.max_rank(), t.compression_ratio()),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            TtInner::_None => (0, 0, 1.0),
        };
        unsafe {
            if !out_ndim.is_null() {
                *out_ndim = ndim;
            }
            if !out_max_rank.is_null() {
                *out_max_rank = max_r;
            }
            if !out_compression_ratio.is_null() {
                *out_compression_ratio = ratio;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tt_destroy(tt: *mut LsTt) {
    if !tt.is_null() {
        drop(unsafe { Box::from_raw(tt) });
    }
}
