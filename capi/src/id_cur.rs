//! C-ABI exports for GPU Interpolative Decomposition (`ls_interpolative_decomp`, `ls_id_*`)
//! and two-sided CUR Decomposition (`ls_cur_decomp`, `ls_cur_*`).

use libresparse_core::{
    Backend, CurConfig, CurDecomposition, DenseMatrix, DeviceVec, GpuContext, IdConfig, IdSide,
    InterpolativeDecomp, cur_decomp, interpolative_decomp,
};

use crate::error::{
    FfiError, FfiResult, LsStatus, ffi_exec, mut_or_err, mut_slice_or_err, ref_or_err,
    write_out_handle,
};
use crate::types::{
    CurInner, FfiScalar, IdInner, LS_ID_COLUMN, LS_ID_ROW, LsContext, LsCur, LsCurConfig, LsDense,
    LsId, LsIdConfig, LsIdSide, LsVec, TypedRef,
};

// ============================================================================
// Interpolative Decomposition (`ls_interpolative_decomp`, `ls_id_*`)
// ============================================================================

fn id_compute_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    cfg: &IdConfig,
) -> FfiResult<LsId>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsId: TypedRef<R, F, Target = InterpolativeDecomp<R, F>>,
{
    let am = a.borrow_typed("ls_interpolative_decomp")?;
    let res = interpolative_decomp(ctx, am, cfg)?;
    Ok(LsId::from_typed(res))
}

fn id_skeleton_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, id: &LsId) -> FfiResult<LsDense>
where
    LsId: TypedRef<R, F, Target = InterpolativeDecomp<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let inner = id.borrow_typed("ls_id_skeleton")?;
    Ok(LsDense::from_typed(inner.skeleton.clone_device(ctx)))
}

fn id_interp_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, id: &LsId) -> FfiResult<LsDense>
where
    LsId: TypedRef<R, F, Target = InterpolativeDecomp<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let inner = id.borrow_typed("ls_id_interp")?;
    Ok(LsDense::from_typed(inner.interp.clone_device(ctx)))
}

fn id_reconstruct_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    id: &LsId,
) -> FfiResult<LsDense>
where
    LsId: TypedRef<R, F, Target = InterpolativeDecomp<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let inner = id.borrow_typed("ls_id_reconstruct")?;
    let mat = inner.reconstruct(ctx)?;
    Ok(LsDense::from_typed(mat))
}

fn id_apply_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    id: &LsId,
    x: &LsVec,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsId: TypedRef<R, F, Target = InterpolativeDecomp<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let inner = id.borrow_typed("ls_id_apply")?;
    let xv = x.borrow_typed("ls_id_apply (x)")?;
    let yv = y.borrow_typed_mut("ls_id_apply (y)")?;
    inner.apply(ctx, xv, yv)?;
    Ok(())
}

fn id_apply_transpose_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    id: &LsId,
    x: &LsVec,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsId: TypedRef<R, F, Target = InterpolativeDecomp<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let inner = id.borrow_typed("ls_id_apply_transpose")?;
    let xv = x.borrow_typed("ls_id_apply_transpose (x)")?;
    let yv = y.borrow_typed_mut("ls_id_apply_transpose (y)")?;
    inner.apply_transpose(ctx, xv, yv)?;
    Ok(())
}

/// Compute a GPU Column or Row Interpolative Decomposition of a dense matrix `a`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_interpolative_decomp(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsIdConfig,
    out_id: *mut *mut LsId,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = IdConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), id_compute_impl, a, &cfg)?;
        unsafe { write_out_handle(out_id, res, "out_id") }
    })
}

/// Query metadata (`side`, `nrows`, `ncols`, `rank`, `numerical_rank`) of an `ls_id_t`.
/// Any output pointer may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_id_info(
    id: *const LsId,
    out_side: *mut LsIdSide,
    out_nrows: *mut usize,
    out_ncols: *mut usize,
    out_rank: *mut usize,
    out_numerical_rank: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let id = unsafe { ref_or_err(id, "id")? };
        let (side, nrows, ncols, rank, num_rank) = match &id.inner {
            #[cfg(feature = "cuda")]
            IdInner::CudaF32(d) => (d.side, d.nrows(), d.ncols(), d.rank(), d.numerical_rank),
            #[cfg(feature = "cuda")]
            IdInner::CudaF64(d) => (d.side, d.nrows(), d.ncols(), d.rank(), d.numerical_rank),
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF32(d) => (d.side, d.nrows(), d.ncols(), d.rank(), d.numerical_rank),
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF64(d) => (d.side, d.nrows(), d.ncols(), d.rank(), d.numerical_rank),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            IdInner::_None => (IdSide::Column, 0, 0, 0, 0),
        };
        unsafe {
            if !out_side.is_null() {
                *out_side = match side {
                    IdSide::Column => LS_ID_COLUMN,
                    IdSide::Row => LS_ID_ROW,
                };
            }
            if !out_nrows.is_null() {
                *out_nrows = nrows;
            }
            if !out_ncols.is_null() {
                *out_ncols = ncols;
            }
            if !out_rank.is_null() {
                *out_rank = rank;
            }
            if !out_numerical_rank.is_null() {
                *out_numerical_rank = num_rank;
            }
        }
        Ok(())
    })
}

/// Copy the `rank` 0-based skeleton column/row indices out of an `ls_id_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_id_indices(
    id: *const LsId,
    out_indices: *mut usize,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let id = unsafe { ref_or_err(id, "id")? };
        let indices: &[usize] = match &id.inner {
            #[cfg(feature = "cuda")]
            IdInner::CudaF32(d) => &d.indices,
            #[cfg(feature = "cuda")]
            IdInner::CudaF64(d) => &d.indices,
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF32(d) => &d.indices,
            #[cfg(feature = "wgpu")]
            IdInner::WgpuF64(d) => &d.indices,
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            IdInner::_None => &[],
        };
        if len != indices.len() {
            return Err(FfiError::invalid(format!(
                "out_indices length ({len}) != ID rank ({})",
                indices.len()
            )));
        }
        let out = unsafe { mut_slice_or_err(out_indices, len, "out_indices")? };
        out.copy_from_slice(indices);
        Ok(())
    })
}

/// Clone the skeleton matrix (`C` for Column ID, `R` for Row ID) as a new `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_id_skeleton(
    ctx: *const LsContext,
    id: *const LsId,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let id = unsafe { ref_or_err(id, "id")? };
        let mat = dispatch_ctx_dtype!(ctx, id.dtype(), id_skeleton_impl, id)?;
        unsafe { write_out_handle(out_mat, mat, "out_mat") }
    })
}

/// Clone the interpolation matrix (`Z` for Column ID, `X` for Row ID) as a new `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_id_interp(
    ctx: *const LsContext,
    id: *const LsId,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let id = unsafe { ref_or_err(id, "id")? };
        let mat = dispatch_ctx_dtype!(ctx, id.dtype(), id_interp_impl, id)?;
        unsafe { write_out_handle(out_mat, mat, "out_mat") }
    })
}

/// Materialize the dense ID approximation (`C * Z` or `X * R`) as a new `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_id_reconstruct(
    ctx: *const LsContext,
    id: *const LsId,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let id = unsafe { ref_or_err(id, "id")? };
        let mat = dispatch_ctx_dtype!(ctx, id.dtype(), id_reconstruct_impl, id)?;
        unsafe { write_out_handle(out_mat, mat, "out_mat") }
    })
}

/// Apply the low-rank ID operator on GPU: `y <- A_hat * x`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_id_apply(
    ctx: *const LsContext,
    id: *const LsId,
    x: *const LsVec,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let id = unsafe { ref_or_err(id, "id")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, id.dtype(), id_apply_impl, id, x, y)
    })
}

/// Apply the transposed low-rank ID operator on GPU: `y <- A_hat^T * x`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_id_apply_transpose(
    ctx: *const LsContext,
    id: *const LsId,
    x: *const LsVec,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let id = unsafe { ref_or_err(id, "id")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, id.dtype(), id_apply_transpose_impl, id, x, y)
    })
}

/// Destroy an `ls_id_t` handle (safe to call with `NULL`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_id_destroy(id: *mut LsId) {
    if !id.is_null() {
        drop(unsafe { Box::from_raw(id) });
    }
}

// ============================================================================
// CUR Decomposition (`ls_cur_decomp`, `ls_cur_*`)
// ============================================================================

fn cur_compute_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    cfg: &CurConfig,
) -> FfiResult<LsCur>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsCur: TypedRef<R, F, Target = CurDecomposition<R, F>>,
{
    let am = a.borrow_typed("ls_cur_decomp")?;
    let res = cur_decomp(ctx, am, cfg)?;
    Ok(LsCur::from_typed(res))
}

fn cur_c_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, cur: &LsCur) -> FfiResult<LsDense>
where
    LsCur: TypedRef<R, F, Target = CurDecomposition<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let inner = cur.borrow_typed("ls_cur_c")?;
    Ok(LsDense::from_typed(inner.c.clone_device(ctx)))
}

fn cur_u_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, cur: &LsCur) -> FfiResult<LsDense>
where
    LsCur: TypedRef<R, F, Target = CurDecomposition<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let inner = cur.borrow_typed("ls_cur_u")?;
    Ok(LsDense::from_typed(inner.u.clone_device(ctx)))
}

fn cur_r_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, cur: &LsCur) -> FfiResult<LsDense>
where
    LsCur: TypedRef<R, F, Target = CurDecomposition<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let inner = cur.borrow_typed("ls_cur_r")?;
    Ok(LsDense::from_typed(inner.r.clone_device(ctx)))
}

fn cur_reconstruct_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    cur: &LsCur,
) -> FfiResult<LsDense>
where
    LsCur: TypedRef<R, F, Target = CurDecomposition<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let inner = cur.borrow_typed("ls_cur_reconstruct")?;
    let mat = inner.reconstruct(ctx)?;
    Ok(LsDense::from_typed(mat))
}

fn cur_apply_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    cur: &LsCur,
    x: &LsVec,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsCur: TypedRef<R, F, Target = CurDecomposition<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let inner = cur.borrow_typed("ls_cur_apply")?;
    let xv = x.borrow_typed("ls_cur_apply (x)")?;
    let yv = y.borrow_typed_mut("ls_cur_apply (y)")?;
    inner.apply(ctx, xv, yv)?;
    Ok(())
}

fn cur_apply_transpose_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    cur: &LsCur,
    x: &LsVec,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsCur: TypedRef<R, F, Target = CurDecomposition<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let inner = cur.borrow_typed("ls_cur_apply_transpose")?;
    let xv = x.borrow_typed("ls_cur_apply_transpose (x)")?;
    let yv = y.borrow_typed_mut("ls_cur_apply_transpose (y)")?;
    inner.apply_transpose(ctx, xv, yv)?;
    Ok(())
}

/// Compute a GPU two-sided CUR decomposition `A ~= C * U * R` of a dense matrix `a`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_decomp(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsCurConfig,
    out_cur: *mut *mut LsCur,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = CurConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), cur_compute_impl, a, &cfg)?;
        unsafe { write_out_handle(out_cur, res, "out_cur") }
    })
}

/// Query dimensions (`nrows`, `ncols`, `col_rank`, `row_rank`) of an `ls_cur_t`.
/// Any output pointer may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_info(
    cur: *const LsCur,
    out_nrows: *mut usize,
    out_ncols: *mut usize,
    out_col_rank: *mut usize,
    out_row_rank: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let (nrows, ncols, kc, kr) = match &cur.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => (d.nrows(), d.ncols(), d.col_rank(), d.row_rank()),
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => (d.nrows(), d.ncols(), d.col_rank(), d.row_rank()),
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => (d.nrows(), d.ncols(), d.col_rank(), d.row_rank()),
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF64(d) => (d.nrows(), d.ncols(), d.col_rank(), d.row_rank()),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            CurInner::_None => (0, 0, 0, 0),
        };
        unsafe {
            if !out_nrows.is_null() {
                *out_nrows = nrows;
            }
            if !out_ncols.is_null() {
                *out_ncols = ncols;
            }
            if !out_col_rank.is_null() {
                *out_col_rank = kc;
            }
            if !out_row_rank.is_null() {
                *out_row_rank = kr;
            }
        }
        Ok(())
    })
}

/// Copy the `col_rank` 0-based selected column indices out of an `ls_cur_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_col_indices(
    cur: *const LsCur,
    out_indices: *mut usize,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let indices: &[usize] = match &cur.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => &d.col_indices,
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => &d.col_indices,
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => &d.col_indices,
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF64(d) => &d.col_indices,
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            CurInner::_None => &[],
        };
        if len != indices.len() {
            return Err(FfiError::invalid(format!(
                "out_indices length ({len}) != CUR col_rank ({})",
                indices.len()
            )));
        }
        let out = unsafe { mut_slice_or_err(out_indices, len, "out_indices")? };
        out.copy_from_slice(indices);
        Ok(())
    })
}

/// Copy the `row_rank` 0-based selected row indices out of an `ls_cur_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_row_indices(
    cur: *const LsCur,
    out_indices: *mut usize,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let indices: &[usize] = match &cur.inner {
            #[cfg(feature = "cuda")]
            CurInner::CudaF32(d) => &d.row_indices,
            #[cfg(feature = "cuda")]
            CurInner::CudaF64(d) => &d.row_indices,
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF32(d) => &d.row_indices,
            #[cfg(feature = "wgpu")]
            CurInner::WgpuF64(d) => &d.row_indices,
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            CurInner::_None => &[],
        };
        if len != indices.len() {
            return Err(FfiError::invalid(format!(
                "out_indices length ({len}) != CUR row_rank ({})",
                indices.len()
            )));
        }
        let out = unsafe { mut_slice_or_err(out_indices, len, "out_indices")? };
        out.copy_from_slice(indices);
        Ok(())
    })
}

/// Clone the skeleton column matrix `C` (`m x k_c`) as a new `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_c(
    ctx: *const LsContext,
    cur: *const LsCur,
    out_c: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let mat = dispatch_ctx_dtype!(ctx, cur.dtype(), cur_c_impl, cur)?;
        unsafe { write_out_handle(out_c, mat, "out_c") }
    })
}

/// Clone the core linking matrix `U` (`k_c x k_r`) as a new `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_u(
    ctx: *const LsContext,
    cur: *const LsCur,
    out_u: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let mat = dispatch_ctx_dtype!(ctx, cur.dtype(), cur_u_impl, cur)?;
        unsafe { write_out_handle(out_u, mat, "out_u") }
    })
}

/// Clone the skeleton row matrix `R` (`k_r x n`) as a new `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_r(
    ctx: *const LsContext,
    cur: *const LsCur,
    out_r: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let mat = dispatch_ctx_dtype!(ctx, cur.dtype(), cur_r_impl, cur)?;
        unsafe { write_out_handle(out_r, mat, "out_r") }
    })
}

/// Materialize the dense CUR approximation `C * U * R` as a new `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_reconstruct(
    ctx: *const LsContext,
    cur: *const LsCur,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let mat = dispatch_ctx_dtype!(ctx, cur.dtype(), cur_reconstruct_impl, cur)?;
        unsafe { write_out_handle(out_mat, mat, "out_mat") }
    })
}

/// Apply the low-rank CUR operator on GPU: `y <- C * (U * (R * x))`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_apply(
    ctx: *const LsContext,
    cur: *const LsCur,
    x: *const LsVec,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, cur.dtype(), cur_apply_impl, cur, x, y)
    })
}

/// Apply the transposed low-rank CUR operator on GPU: `y <- R^T * (U^T * (C^T * x))`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_apply_transpose(
    ctx: *const LsContext,
    cur: *const LsCur,
    x: *const LsVec,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cur = unsafe { ref_or_err(cur, "cur")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, cur.dtype(), cur_apply_transpose_impl, cur, x, y)
    })
}

/// Destroy an `ls_cur_t` handle (safe to call with `NULL`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cur_destroy(cur: *mut LsCur) {
    if !cur.is_null() {
        drop(unsafe { Box::from_raw(cur) });
    }
}
