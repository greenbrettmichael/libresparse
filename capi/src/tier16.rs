//! C ABI bindings for Specialized GPU Sparse Formats (`SELL-C-sigma`, `Blocked-ELL`) and
//! Overlapping Domain Decomposition (`AdditiveSchwarzPreconditioner` + `k_way_partition_csr`).

use libresparse_core::{
    AdditiveSchwarzPreconditioner, Backend, BlockedEllMatrix, BsrMatrix, CsrMatrix, DenseMatrix,
    DeviceVec, GpuContext, SchwarzConfig, SellCsConfig, SellCsMatrix, Transpose, blocked_ell_spmm,
    blocked_ell_spmv_op, blocked_ell_to_csr, bsr_to_blocked_ell, csr_to_blocked_ell,
    csr_to_sellcs_with_config, k_way_partition_csr, sellcs_spmm, sellcs_spmv_op, sellcs_to_csr,
};

use crate::error::{
    FfiResult, LsStatus, destroy_handle, ffi_exec, mut_or_err, mut_slice_or_err, ref_or_err,
    slice_or_err, write_out_handle,
};
use crate::types::{
    FfiScalar, LsBlockedEll, LsBsr, LsContext, LsCsr, LsDense, LsPrecond, LsSchwarzConfig,
    LsSellCs, LsSellCsConfig, LsTranspose, LsVec, PrecondInner, TypedRef, parse_transpose,
};

// ============================================================================
// Pillar 1a: SELL-C-sigma Format (`ls_sellcs_*`)
// ============================================================================

fn csr_to_sellcs_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: SellCsConfig,
) -> FfiResult<LsSellCs>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsSellCs: TypedRef<R, F, Target = SellCsMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_csr_to_sellcs")?;
    let sell = csr_to_sellcs_with_config(ctx.client(), am, cfg)?;
    Ok(LsSellCs::from_typed(sell))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_to_sellcs(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsSellCsConfig,
    out_sell: *mut *mut LsSellCs,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = if config.is_null() {
            SellCsConfig::default()
        } else {
            SellCsConfig::from(unsafe { *config })
        };
        let sell = dispatch_ctx_dtype!(ctx, a.dtype(), csr_to_sellcs_impl, a, cfg)?;
        unsafe { write_out_handle(out_sell, sell, "out_sell") }
    })
}

fn sellcs_to_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    sell: &LsSellCs,
) -> FfiResult<LsCsr>
where
    LsSellCs: TypedRef<R, F, Target = SellCsMatrix<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let sm = sell.borrow_typed("ls_sellcs_to_csr")?;
    let csr = sellcs_to_csr(ctx.client(), sm)?;
    Ok(LsCsr::from_typed(csr))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sellcs_to_csr(
    ctx: *const LsContext,
    sell: *const LsSellCs,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let sell = unsafe { ref_or_err(sell, "sell")? };
        let csr = dispatch_ctx_dtype!(ctx, sell.dtype(), sellcs_to_csr_impl, sell)?;
        unsafe { write_out_handle(out_csr, csr, "out_csr") }
    })
}

fn sellcs_meta_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    sell: &LsSellCs,
) -> FfiResult<(usize, usize, usize, f64)>
where
    LsSellCs: TypedRef<R, F, Target = SellCsMatrix<R, F>>,
{
    let sm = sell.borrow_typed("ls_sellcs_meta")?;
    Ok((sm.nrows(), sm.ncols(), sm.nnz(), sm.fill_ratio()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sellcs_info(
    ctx: *const LsContext,
    sell: *const LsSellCs,
    out_nrows: *mut usize,
    out_ncols: *mut usize,
    out_nnz: *mut usize,
    out_fill_ratio: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let sell = unsafe { ref_or_err(sell, "sell")? };
        let (nrows, ncols, nnz, fill) =
            dispatch_ctx_dtype!(ctx, sell.dtype(), sellcs_meta_impl, sell)?;
        if !out_nrows.is_null() {
            unsafe { *out_nrows = nrows };
        }
        if !out_ncols.is_null() {
            unsafe { *out_ncols = ncols };
        }
        if !out_nnz.is_null() {
            unsafe { *out_nnz = nnz };
        }
        if !out_fill_ratio.is_null() {
            unsafe { *out_fill_ratio = fill };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sellcs_destroy(sell: *mut LsSellCs) {
    unsafe { destroy_handle(sell) };
}

fn sellcs_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    alpha: f64,
    a: &LsSellCs,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsSellCs: TypedRef<R, F, Target = SellCsMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_sellcs_spmv")?;
    let xv = x.borrow_typed("ls_sellcs_spmv")?;
    let yv = y.borrow_typed_mut("ls_sellcs_spmv")?;
    sellcs_spmv_op(
        ctx.client(),
        trans,
        am,
        xv,
        yv,
        F::from_f64_val(alpha),
        F::from_f64_val(beta),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sellcs_spmv(
    ctx: *const LsContext,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsSellCs,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let trans = parse_transpose(trans)?;
        let a = unsafe { ref_or_err(a, "a")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            sellcs_spmv_impl,
            trans,
            alpha,
            a,
            x,
            beta,
            y
        )
    })
}

fn sellcs_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    a: &LsSellCs,
    b: &LsDense,
    beta: f64,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsSellCs: TypedRef<R, F, Target = SellCsMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_sellcs_spmm")?;
    let bm = b.borrow_typed("ls_sellcs_spmm")?;
    let cm = c.borrow_typed_mut("ls_sellcs_spmm")?;
    sellcs_spmm(
        ctx.client(),
        am,
        bm,
        cm,
        F::from_f64_val(alpha),
        F::from_f64_val(beta),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sellcs_spmm(
    ctx: *const LsContext,
    alpha: f64,
    a: *const LsSellCs,
    b: *const LsDense,
    beta: f64,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        dispatch_ctx_dtype!(ctx, a.dtype(), sellcs_spmm_impl, alpha, a, b, beta, c)
    })
}

// ============================================================================
// Pillar 1b: Blocked-ELL Format (`ls_blocked_ell_*`)
// ============================================================================

fn csr_to_blocked_ell_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    block_size: usize,
) -> FfiResult<LsBlockedEll>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsBlockedEll: TypedRef<R, F, Target = BlockedEllMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_csr_to_blocked_ell")?;
    let bell = csr_to_blocked_ell(ctx.client(), am, block_size)?;
    Ok(LsBlockedEll::from_typed(bell))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_to_blocked_ell(
    ctx: *const LsContext,
    a: *const LsCsr,
    block_size: usize,
    out_bell: *mut *mut LsBlockedEll,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let bell = dispatch_ctx_dtype!(ctx, a.dtype(), csr_to_blocked_ell_impl, a, block_size)?;
        unsafe { write_out_handle(out_bell, bell, "out_bell") }
    })
}

fn bsr_to_blocked_ell_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsBsr,
) -> FfiResult<LsBlockedEll>
where
    LsBsr: TypedRef<R, F, Target = BsrMatrix<R, F>>,
    LsBlockedEll: TypedRef<R, F, Target = BlockedEllMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_bsr_to_blocked_ell")?;
    let bell = bsr_to_blocked_ell(ctx.client(), am)?;
    Ok(LsBlockedEll::from_typed(bell))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_bsr_to_blocked_ell(
    ctx: *const LsContext,
    a: *const LsBsr,
    out_bell: *mut *mut LsBlockedEll,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let bell = dispatch_ctx_dtype!(ctx, a.dtype(), bsr_to_blocked_ell_impl, a)?;
        unsafe { write_out_handle(out_bell, bell, "out_bell") }
    })
}

fn blocked_ell_to_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    bell: &LsBlockedEll,
) -> FfiResult<LsCsr>
where
    LsBlockedEll: TypedRef<R, F, Target = BlockedEllMatrix<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let bm = bell.borrow_typed("ls_blocked_ell_to_csr")?;
    let csr = blocked_ell_to_csr(ctx.client(), bm)?;
    Ok(LsCsr::from_typed(csr))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_blocked_ell_to_csr(
    ctx: *const LsContext,
    bell: *const LsBlockedEll,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let bell = unsafe { ref_or_err(bell, "bell")? };
        let csr = dispatch_ctx_dtype!(ctx, bell.dtype(), blocked_ell_to_csr_impl, bell)?;
        unsafe { write_out_handle(out_csr, csr, "out_csr") }
    })
}

fn blocked_ell_meta_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    bell: &LsBlockedEll,
) -> FfiResult<(usize, usize, usize, usize)>
where
    LsBlockedEll: TypedRef<R, F, Target = BlockedEllMatrix<R, F>>,
{
    let bm = bell.borrow_typed("ls_blocked_ell_info")?;
    Ok((bm.nrows(), bm.ncols(), bm.block_size(), bm.ell_cols()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_blocked_ell_info(
    ctx: *const LsContext,
    bell: *const LsBlockedEll,
    out_nrows: *mut usize,
    out_ncols: *mut usize,
    out_block_size: *mut usize,
    out_ell_cols: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let bell = unsafe { ref_or_err(bell, "bell")? };
        let (nrows, ncols, bs, ell_cols) =
            dispatch_ctx_dtype!(ctx, bell.dtype(), blocked_ell_meta_impl, bell)?;
        if !out_nrows.is_null() {
            unsafe { *out_nrows = nrows };
        }
        if !out_ncols.is_null() {
            unsafe { *out_ncols = ncols };
        }
        if !out_block_size.is_null() {
            unsafe { *out_block_size = bs };
        }
        if !out_ell_cols.is_null() {
            unsafe { *out_ell_cols = ell_cols };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_blocked_ell_destroy(bell: *mut LsBlockedEll) {
    unsafe { destroy_handle(bell) };
}

fn blocked_ell_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    alpha: f64,
    a: &LsBlockedEll,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsBlockedEll: TypedRef<R, F, Target = BlockedEllMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_blocked_ell_spmv")?;
    let xv = x.borrow_typed("ls_blocked_ell_spmv")?;
    let yv = y.borrow_typed_mut("ls_blocked_ell_spmv")?;
    blocked_ell_spmv_op(
        ctx.client(),
        trans,
        am,
        xv,
        yv,
        F::from_f64_val(alpha),
        F::from_f64_val(beta),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_blocked_ell_spmv(
    ctx: *const LsContext,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsBlockedEll,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let trans = parse_transpose(trans)?;
        let a = unsafe { ref_or_err(a, "a")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            blocked_ell_spmv_impl,
            trans,
            alpha,
            a,
            x,
            beta,
            y
        )
    })
}

fn blocked_ell_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    a: &LsBlockedEll,
    b: &LsDense,
    beta: f64,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsBlockedEll: TypedRef<R, F, Target = BlockedEllMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_blocked_ell_spmm")?;
    let bm = b.borrow_typed("ls_blocked_ell_spmm")?;
    let cm = c.borrow_typed_mut("ls_blocked_ell_spmm")?;
    blocked_ell_spmm(
        ctx.client(),
        am,
        bm,
        cm,
        F::from_f64_val(alpha),
        F::from_f64_val(beta),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_blocked_ell_spmm(
    ctx: *const LsContext,
    alpha: f64,
    a: *const LsBlockedEll,
    b: *const LsDense,
    beta: f64,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        dispatch_ctx_dtype!(ctx, a.dtype(), blocked_ell_spmm_impl, alpha, a, b, beta, c)
    })
}

// ============================================================================
// Pillar 2: Multilevel k-Way Partitioning & Overlapping Additive Schwarz
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_k_way_partition_csr(
    n: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    k: usize,
    out_part: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let rp = unsafe { slice_or_err(row_ptr, n + 1, "row_ptr")? };
        let nnz = (*rp.last().unwrap_or(&0)).max(0) as usize;
        let ci = unsafe { slice_or_err(col_ind, nnz, "col_ind")? };
        let out = unsafe { mut_slice_or_err(out_part, n, "out_part")? };
        let part = k_way_partition_csr(n, rp, ci, k)?;
        out.copy_from_slice(&part);
        Ok(())
    })
}

fn precond_schwarz_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: SchwarzConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_schwarz")?;
    let p = AdditiveSchwarzPreconditioner::build(ctx.client(), am, cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Schwarz(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_schwarz(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsSchwarzConfig,
    out_p: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = if config.is_null() {
            SchwarzConfig::default()
        } else {
            SchwarzConfig::try_from(unsafe { *config })?
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_schwarz_impl, a, cfg)?;
        unsafe { write_out_handle(out_p, p, "out_p") }
    })
}
