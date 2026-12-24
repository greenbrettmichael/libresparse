//! C ABI bindings for Tiers 7–11:
//! - Block-sparse & LSQ: BSR (`ls_bsr_*`), rank-revealing `ls_geqp3` / `ls_gelsd`, mixed-precision IR
//! - Multigrid & Flexible Krylov: Algebraic Multigrid (`ls_precond_amg`), `ls_fgmres_solve`, `ls_fcg_solve`, `ls_idrs_solve`
//! - Sparse Spectral: eigensolvers (`ls_lobpcg_solve`, `ls_lanczos_eig`, `ls_arnoldi_eig`) & rSVD
//! - Advanced Preconditioners & Equilibration: (`ls_precond_{iluk,ick,ilut,par_ilu0,par_ic0,spai,ainv}`),
//!   equilibration (`ls_equilibrate_csr`), RCM ordering (`ls_rcm_order_csr`)
//! - Dense LAPACK, Rank Updates & Variable-Batched: `ls_gehrd`, `ls_gees`, `ls_geev`, `ls_dense_ldlt_*`, `ls_cholupdate`,
//!   `ls_qrupdate_rank1`, strided-batched `ls_syevd_strided_batched` / `ls_gesvd_strided_batched`

use core::ffi::c_int;

use libresparse_core::{
    AinvConfig, AinvPreconditioner, AmgConfig, AmgPreconditioner, ArnoldiConfig, Backend,
    BatchedDenseMatrix, BsrMatrix, CsrMatrix, DenseLdlt, DenseMatrix, DeviceVec, DirectSolver,
    EigJob, EquilibrationConfig, FcgConfig, GeevJob, GmresConfig, GpuContext, IckConfig,
    IckPreconditioner, IdrsConfig, IlukConfig, IlukPreconditioner, IlutConfig, IlutPreconditioner,
    LanczosConfig, LobpcgConfig, ParIc0Preconditioner, ParIlu0Preconditioner, ParIluConfig,
    RefinementConfig, RsvdConfig, SchurJob, SpaiConfig, SpaiPreconditioner, SvdJob, Transpose,
    UpdateSign, Uplo, arnoldi_eig, bsr_spmm, bsr_spmv_op, cholupdate, equilibrate_csr, fcg_solve,
    fgmres_solve, gees, geev, gehrd, gelsd, geqp3, gesvd_strided_batched, idrs_solve, lanczos_eig,
    lobpcg_solve, mixed_precision_dense_lu_solve, qrupdate_rank1, rcm_order_csr, rsvd_csr,
    rsvd_dense, syevd_strided_batched,
};

use crate::error::{
    FfiError, FfiResult, LsStatus, destroy_handle, ffi_exec, mut_or_err, mut_slice_or_err,
    ref_or_err, slice_or_err, write_out_handle,
};
use crate::types::{
    FfiScalar, LS_DTYPE_F64, LsAinvConfig, LsAmgConfig, LsArnoldiConfig, LsBatched, LsBsr,
    LsContext, LsCsr, LsDense, LsDenseLdlt, LsEigJob, LsEquilibrationConfig, LsFcgConfig,
    LsGeevJob, LsGmresConfig, LsIdrsConfig, LsIlukConfig, LsIlutConfig, LsInertia, LsLanczosConfig,
    LsLobpcgConfig, LsParIluConfig, LsPrecond, LsRefinementConfig, LsRefinementReport,
    LsRsvdConfig, LsSchurJob, LsSolveReport, LsSpaiConfig, LsSvdJob, LsTranspose, LsUpdateSign,
    LsUplo, LsVec, PrecondInner, TypedRef, parse_eig_job, parse_geev_job, parse_schur_job,
    parse_svd_job, parse_transpose, parse_update_sign, parse_uplo,
};

// ============================================================================
// Tier 7: BSR Block-Sparse (`ls_bsr_*`), `ls_geqp3`, `ls_gelsd`, Mixed-Precision IR
// ============================================================================

fn bsr_create_f32_impl<R: Backend>(
    ctx: &GpuContext<R>,
    num_block_rows: usize,
    num_block_cols: usize,
    block_size: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[f32],
) -> FfiResult<LsBsr>
where
    LsBsr: TypedRef<R, f32, Target = BsrMatrix<R, f32>>,
{
    Ok(LsBsr::from_typed(BsrMatrix::<R, f32>::from_host(
        ctx,
        num_block_rows,
        num_block_cols,
        block_size,
        row_ptr,
        col_ind,
        values,
    )?))
}

fn bsr_create_f64_impl<R: Backend>(
    ctx: &GpuContext<R>,
    num_block_rows: usize,
    num_block_cols: usize,
    block_size: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[f64],
) -> FfiResult<LsBsr>
where
    LsBsr: TypedRef<R, f64, Target = BsrMatrix<R, f64>>,
{
    Ok(LsBsr::from_typed(BsrMatrix::<R, f64>::from_host(
        ctx,
        num_block_rows,
        num_block_cols,
        block_size,
        row_ptr,
        col_ind,
        values,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_bsr_create_f32(
    ctx: *const LsContext,
    num_block_rows: usize,
    num_block_cols: usize,
    block_size: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    values: *const f32,
    out_bsr: *mut *mut LsBsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let rp = unsafe { slice_or_err(row_ptr, num_block_rows + 1, "row_ptr") }?;
        let nblocks = *rp.last().unwrap_or(&0);
        if nblocks < 0 {
            return Err(FfiError::invalid("negative BSR block count"));
        }
        let nb = nblocks as usize;
        let ci = unsafe { slice_or_err(col_ind, nb, "col_ind") }?;
        let vals = unsafe { slice_or_err(values, nb * block_size * block_size, "values") }?;
        let b = dispatch_ctx!(
            ctx,
            bsr_create_f32_impl,
            num_block_rows,
            num_block_cols,
            block_size,
            rp,
            ci,
            vals
        )?;
        unsafe { write_out_handle(out_bsr, b, "out_bsr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_bsr_create_f64(
    ctx: *const LsContext,
    num_block_rows: usize,
    num_block_cols: usize,
    block_size: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    values: *const f64,
    out_bsr: *mut *mut LsBsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let rp = unsafe { slice_or_err(row_ptr, num_block_rows + 1, "row_ptr") }?;
        let nblocks = *rp.last().unwrap_or(&0);
        if nblocks < 0 {
            return Err(FfiError::invalid("negative BSR block count"));
        }
        let nb = nblocks as usize;
        let ci = unsafe { slice_or_err(col_ind, nb, "col_ind") }?;
        let vals = unsafe { slice_or_err(values, nb * block_size * block_size, "values") }?;
        let b = dispatch_ctx!(
            ctx,
            bsr_create_f64_impl,
            num_block_rows,
            num_block_cols,
            block_size,
            rp,
            ci,
            vals
        )?;
        unsafe { write_out_handle(out_bsr, b, "out_bsr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_bsr_destroy(a: *mut LsBsr) {
    unsafe { destroy_handle(a) }
}

fn bsr_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    alpha: f64,
    a: &LsBsr,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsBsr: TypedRef<R, F, Target = BsrMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_bsr_spmv")?;
    let xv = x.borrow_typed("ls_bsr_spmv")?;
    let yv = y.borrow_typed_mut("ls_bsr_spmv")?;
    bsr_spmv_op(
        ctx,
        trans,
        F::from_f64_val(alpha),
        am,
        xv,
        F::from_f64_val(beta),
        yv,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_bsr_spmv(
    ctx: *const LsContext,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsBsr,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let tr = parse_transpose(trans)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { mut_or_err(y, "y") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), bsr_spmv_impl, tr, alpha, a, x, beta, y)
    })
}

fn bsr_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    alpha: f64,
    a: &LsBsr,
    b: &LsDense,
    beta: f64,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsBsr: TypedRef<R, F, Target = BsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_bsr_spmm")?;
    let bm = b.borrow_typed("ls_bsr_spmm")?;
    let cm = c.borrow_typed_mut("ls_bsr_spmm")?;
    bsr_spmm(
        ctx,
        trans,
        F::from_f64_val(alpha),
        am,
        bm,
        F::from_f64_val(beta),
        cm,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_bsr_spmm(
    ctx: *const LsContext,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsBsr,
    b: *const LsDense,
    beta: f64,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let tr = parse_transpose(trans)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), bsr_spmm_impl, tr, alpha, a, b, beta, c)
    })
}

fn geqp3_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &mut LsDense,
    out_jpvt: &mut [usize],
) -> FfiResult<LsVec>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed_mut("ls_geqp3")?;
    let res = geqp3(ctx, am)?;
    if out_jpvt.len() < res.jpvt.len() {
        return Err(FfiError::invalid("out_jpvt buffer too small"));
    }
    out_jpvt[..res.jpvt.len()].copy_from_slice(&res.jpvt);
    Ok(LsVec::from_typed(res.tau))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_geqp3(
    ctx: *const LsContext,
    a: *mut LsDense,
    out_jpvt: *mut usize,
    jpvt_len: usize,
    out_tau: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let jpvt = unsafe { mut_slice_or_err(out_jpvt, jpvt_len, "out_jpvt") }?;
        let tau = dispatch_ctx_dtype!(ctx, a.dtype(), geqp3_impl, a, jpvt)?;
        unsafe { write_out_handle(out_tau, tau, "out_tau") }
    })
}

fn gelsd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsVec,
    rcond: f64,
) -> FfiResult<(LsVec, LsVec, usize)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_gelsd")?;
    let bv = b.borrow_typed("ls_gelsd")?;
    let rc = if rcond > 0.0 { Some(rcond) } else { None };
    let res = gelsd(ctx, am, bv, rc)?;
    Ok((
        LsVec::from_typed(res.x),
        LsVec::from_typed(res.singular_values),
        res.rank,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gelsd(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsVec,
    rcond: f64,
    out_x: *mut *mut LsVec,
    out_s: *mut *mut LsVec,
    out_rank: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let (x, s, rank) = dispatch_ctx_dtype!(ctx, a.dtype(), gelsd_impl, a, b, rcond)?;
        unsafe { write_out_handle(out_x, x, "out_x") }?;
        if !out_s.is_null() {
            unsafe { write_out_handle(out_s, s, "out_s") }?;
        }
        if !out_rank.is_null() {
            unsafe { *out_rank = rank };
        }
        Ok(())
    })
}

fn mp_dense_lu_impl<R: Backend>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &RefinementConfig,
) -> FfiResult<LsRefinementReport>
where
    LsDense: TypedRef<R, f64, Target = DenseMatrix<R, f64>>,
    LsVec: TypedRef<R, f64, Target = DeviceVec<R, f64>>,
{
    let am = a.borrow_typed("ls_mixed_precision_dense_lu_solve")?;
    let bv = b.borrow_typed("ls_mixed_precision_dense_lu_solve")?;
    let xv = x.borrow_typed_mut("ls_mixed_precision_dense_lu_solve")?;
    let rep = mixed_precision_dense_lu_solve(ctx, am, bv, xv, cfg)?;
    Ok(rep.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mixed_precision_dense_lu_solve(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsRefinementConfig,
    out_report: *mut LsRefinementReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let _ = ctx.check_dtype(LS_DTYPE_F64)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = if config.is_null() {
            RefinementConfig::default()
        } else {
            unsafe { *config }.into()
        };
        let rep = dispatch_ctx!(ctx, mp_dense_lu_impl, a, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

// ============================================================================
// Tier 8 & Tier 10: Preconditioners (`AMG`, `ILU(k)`, `IC(k)`, `ILUT`, `ParILU`, `ParIC`, `SPAI`, `AINV`)
// ============================================================================

fn precond_amg_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: AmgConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_amg")?;
    let p = AmgPreconditioner::<R, F>::from_csr_with_config(ctx, am, cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Amg(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_amg(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsAmgConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            AmgConfig::default()
        } else {
            AmgConfig::try_from(unsafe { *config })?
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_amg_impl, a, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

fn precond_iluk_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: IlukConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_iluk")?;
    let p = IlukPreconditioner::<R, F>::from_csr_with_config(ctx, am, &cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Iluk(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_iluk(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsIlukConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            IlukConfig::default()
        } else {
            IlukConfig::try_from(unsafe { *config })?
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_iluk_impl, a, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

fn precond_ick_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: IckConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_ick")?;
    let p = IckPreconditioner::<R, F>::from_csr_with_config(ctx, am, &cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Ick(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_ick(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsIlukConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            IckConfig::default()
        } else {
            IckConfig::try_from(unsafe { *config })?
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_ick_impl, a, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

fn precond_ilut_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: IlutConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_ilut")?;
    let p = IlutPreconditioner::<R, F>::from_csr_with_config(ctx, am, &cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Ilut(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_ilut(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsIlutConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            IlutConfig::default()
        } else {
            IlutConfig::try_from(unsafe { *config })?
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_ilut_impl, a, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

fn precond_par_ilu0_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: ParIluConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_par_ilu0")?;
    let p = ParIlu0Preconditioner::<R, F>::from_csr_with_config(ctx, am, &cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::ParIlu0(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_par_ilu0(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsParIluConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            ParIluConfig::default()
        } else {
            ParIluConfig::try_from(unsafe { *config })?
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_par_ilu0_impl, a, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

fn precond_par_ic0_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: ParIluConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_par_ic0")?;
    let p = ParIc0Preconditioner::<R, F>::from_csr_with_config(ctx, am, &cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::ParIc0(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_par_ic0(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsParIluConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            ParIluConfig::default()
        } else {
            ParIluConfig::try_from(unsafe { *config })?
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_par_ic0_impl, a, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

fn precond_spai_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: SpaiConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_spai")?;
    let p = SpaiPreconditioner::<R, F>::from_csr_with_config(ctx, am, &cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Spai(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_spai(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsSpaiConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            SpaiConfig::default()
        } else {
            unsafe { *config }.into()
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_spai_impl, a, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

fn precond_ainv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: AinvConfig,
) -> FfiResult<LsPrecond>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_precond_ainv")?;
    let p = AinvPreconditioner::<R, F>::from_csr_with_config(ctx, am, &cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Ainv(Box::new(p))))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_ainv(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsAinvConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            AinvConfig::default()
        } else {
            AinvConfig::try_from(unsafe { *config })?
        };
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_ainv_impl, a, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

// ============================================================================
// Tier 8: Extended Krylov Solvers (`FGMRES`, `FCG`, `IDR(s)`)
// ============================================================================

fn fgmres_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &GmresConfig,
) -> FfiResult<LsSolveReport>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + crate::types::VecBorrowWrap<R, F>,
    LsContext: crate::types::ContextBuild<R>,
{
    let am = a.borrow_typed("ls_fgmres_solve")?;
    let bv = b.borrow_typed("ls_fgmres_solve")?;
    let xv = x.borrow_typed_mut("ls_fgmres_solve")?;
    let rep = if let Some(p) = precond {
        let pm = p.borrow_typed("ls_fgmres_solve")?;
        fgmres_solve(ctx, am, pm, bv, xv, cfg)?
    } else {
        fgmres_solve(
            ctx,
            am,
            &libresparse_core::IdentityPreconditioner,
            bv,
            xv,
            cfg,
        )?
    };
    Ok(rep.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_fgmres_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsGmresConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = if config.is_null() {
            GmresConfig::default()
        } else {
            unsafe { *config }.into()
        };
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), fgmres_solve_impl, a, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

fn fcg_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &FcgConfig,
) -> FfiResult<LsSolveReport>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + crate::types::VecBorrowWrap<R, F>,
    LsContext: crate::types::ContextBuild<R>,
{
    let am = a.borrow_typed("ls_fcg_solve")?;
    let bv = b.borrow_typed("ls_fcg_solve")?;
    let xv = x.borrow_typed_mut("ls_fcg_solve")?;
    let rep = if let Some(p) = precond {
        let pm = p.borrow_typed("ls_fcg_solve")?;
        fcg_solve(ctx, am, pm, bv, xv, cfg)?
    } else {
        fcg_solve(
            ctx,
            am,
            &libresparse_core::IdentityPreconditioner,
            bv,
            xv,
            cfg,
        )?
    };
    Ok(rep.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_fcg_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsFcgConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = if config.is_null() {
            FcgConfig::default()
        } else {
            unsafe { *config }.into()
        };
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), fcg_solve_impl, a, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

fn idrs_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IdrsConfig,
) -> FfiResult<LsSolveReport>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + crate::types::VecBorrowWrap<R, F>,
    LsContext: crate::types::ContextBuild<R>,
{
    let am = a.borrow_typed("ls_idrs_solve")?;
    let bv = b.borrow_typed("ls_idrs_solve")?;
    let xv = x.borrow_typed_mut("ls_idrs_solve")?;
    let rep = if let Some(p) = precond {
        let pm = p.borrow_typed("ls_idrs_solve")?;
        idrs_solve(ctx, am, pm, bv, xv, cfg)?
    } else {
        idrs_solve(
            ctx,
            am,
            &libresparse_core::IdentityPreconditioner,
            bv,
            xv,
            cfg,
        )?
    };
    Ok(rep.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_idrs_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIdrsConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = if config.is_null() {
            IdrsConfig::default()
        } else {
            unsafe { *config }.into()
        };
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), idrs_solve_impl, a, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

// ============================================================================
// Tier 9: Sparse Eigensolvers (`LOBPCG`, `Lanczos`, `Arnoldi`) & rSVD
// ============================================================================

fn lobpcg_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    precond: Option<&LsPrecond>,
    cfg: &LobpcgConfig,
    out_eigs: &mut [f64],
) -> FfiResult<(LsDense, usize, bool)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: crate::types::VecBorrowWrap<R, F>,
    LsContext: crate::types::ContextBuild<R>,
{
    let am = a.borrow_typed("ls_lobpcg_solve")?;
    let res = if let Some(p) = precond {
        let pm = p.borrow_typed("ls_lobpcg_solve")?;
        lobpcg_solve(ctx, am, pm, cfg, None, None)?
    } else {
        lobpcg_solve(
            ctx,
            am,
            &libresparse_core::IdentityPreconditioner,
            cfg,
            None,
            None,
        )?
    };
    let k = res.eigenvalues.len().min(out_eigs.len());
    out_eigs[..k].copy_from_slice(&res.eigenvalues[..k]);
    Ok((
        LsDense::from_typed(res.eigenvectors),
        res.eigenvalues.len(),
        res.converged,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_lobpcg_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    precond: *const LsPrecond,
    config: *const LsLobpcgConfig,
    out_eigenvalues: *mut f64,
    eigenvalues_cap: usize,
    out_eigenvectors: *mut *mut LsDense,
    out_converged: *mut c_int,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let cfg = LobpcgConfig::try_from(*unsafe { ref_or_err(config, "config") }?)?;
        let eigs =
            unsafe { mut_slice_or_err(out_eigenvalues, eigenvalues_cap, "out_eigenvalues") }?;
        let (vecs, _k, conv) = dispatch_ctx_dtype!(ctx, a.dtype(), lobpcg_impl, a, p, &cfg, eigs)?;
        if !out_eigenvectors.is_null() {
            unsafe { write_out_handle(out_eigenvectors, vecs, "out_eigenvectors") }?;
        }
        if !out_converged.is_null() {
            unsafe { *out_converged = i32::from(conv) };
        }
        Ok(())
    })
}

fn lanczos_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: &LanczosConfig,
    out_eigs: &mut [f64],
) -> FfiResult<(LsDense, bool)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_lanczos_eig")?;
    let res = lanczos_eig(ctx, am, cfg)?;
    let k = res.eigenvalues.len().min(out_eigs.len());
    out_eigs[..k].copy_from_slice(&res.eigenvalues[..k]);
    Ok((LsDense::from_typed(res.eigenvectors), res.converged))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_lanczos_eig(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsLanczosConfig,
    out_eigenvalues: *mut f64,
    eigenvalues_cap: usize,
    out_eigenvectors: *mut *mut LsDense,
    out_converged: *mut c_int,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = LanczosConfig::try_from(*unsafe { ref_or_err(config, "config") }?)?;
        let eigs =
            unsafe { mut_slice_or_err(out_eigenvalues, eigenvalues_cap, "out_eigenvalues") }?;
        let (vecs, conv) = dispatch_ctx_dtype!(ctx, a.dtype(), lanczos_impl, a, &cfg, eigs)?;
        if !out_eigenvectors.is_null() {
            unsafe { write_out_handle(out_eigenvectors, vecs, "out_eigenvectors") }?;
        }
        if !out_converged.is_null() {
            unsafe { *out_converged = i32::from(conv) };
        }
        Ok(())
    })
}

fn arnoldi_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: &ArnoldiConfig,
    out_re: &mut [f64],
    out_im: &mut [f64],
) -> FfiResult<(LsDense, usize, bool)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_arnoldi_eig")?;
    let res = arnoldi_eig(ctx, am, cfg)?;
    let k = res.eigenvalues_re.len().min(out_re.len()).min(out_im.len());
    out_re[..k].copy_from_slice(&res.eigenvalues_re[..k]);
    out_im[..k].copy_from_slice(&res.eigenvalues_im[..k]);
    Ok((
        LsDense::from_typed(res.eigenvectors),
        res.eigenvalues_re.len(),
        res.converged,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_arnoldi_eig(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsArnoldiConfig,
    out_re: *mut f64,
    out_im: *mut f64,
    cap: usize,
    out_count: *mut usize,
    out_eigenvectors: *mut *mut LsDense,
    out_converged: *mut c_int,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = ArnoldiConfig::try_from(*unsafe { ref_or_err(config, "config") }?)?;
        let re = unsafe { mut_slice_or_err(out_re, cap, "out_re") }?;
        let im = unsafe { mut_slice_or_err(out_im, cap, "out_im") }?;
        let (vecs, count, conv) =
            dispatch_ctx_dtype!(ctx, a.dtype(), arnoldi_impl, a, &cfg, re, im)?;
        if !out_count.is_null() {
            unsafe { *out_count = count };
        }
        if !out_eigenvectors.is_null() {
            unsafe { write_out_handle(out_eigenvectors, vecs, "out_eigenvectors") }?;
        }
        if !out_converged.is_null() {
            unsafe { *out_converged = i32::from(conv) };
        }
        Ok(())
    })
}

fn rsvd_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: &RsvdConfig,
) -> FfiResult<(LsDense, LsVec, LsDense)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_rsvd_csr")?;
    let res = rsvd_csr(ctx, am, cfg)?;
    Ok((
        LsDense::from_typed(res.u),
        LsVec::from_typed(res.singular_values),
        LsDense::from_typed(res.vt),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_rsvd_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsRsvdConfig,
    out_u: *mut *mut LsDense,
    out_s: *mut *mut LsVec,
    out_vt: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg: RsvdConfig = (*unsafe { ref_or_err(config, "config") }?).into();
        let (u, s, vt) = dispatch_ctx_dtype!(ctx, a.dtype(), rsvd_csr_impl, a, &cfg)?;
        unsafe { write_out_handle(out_u, u, "out_u") }?;
        unsafe { write_out_handle(out_s, s, "out_s") }?;
        unsafe { write_out_handle(out_vt, vt, "out_vt") }
    })
}

fn rsvd_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    cfg: &RsvdConfig,
) -> FfiResult<(LsDense, LsVec, LsDense)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_rsvd_dense")?;
    let res = rsvd_dense(ctx, am, cfg)?;
    Ok((
        LsDense::from_typed(res.u),
        LsVec::from_typed(res.singular_values),
        LsDense::from_typed(res.vt),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_rsvd_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsRsvdConfig,
    out_u: *mut *mut LsDense,
    out_s: *mut *mut LsVec,
    out_vt: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg: RsvdConfig = (*unsafe { ref_or_err(config, "config") }?).into();
        let (u, s, vt) = dispatch_ctx_dtype!(ctx, a.dtype(), rsvd_dense_impl, a, &cfg)?;
        unsafe { write_out_handle(out_u, u, "out_u") }?;
        unsafe { write_out_handle(out_s, s, "out_s") }?;
        unsafe { write_out_handle(out_vt, vt, "out_vt") }
    })
}

// ============================================================================
// Tier 10: Equilibration & RCM Ordering
// ============================================================================

fn equilibrate_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: &EquilibrationConfig,
) -> FfiResult<(LsVec, LsVec)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_equilibrate_csr")?;
    let res = equilibrate_csr(ctx, am, cfg)?;
    Ok((
        LsVec::from_typed(res.row_scale),
        LsVec::from_typed(res.col_scale),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_equilibrate_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsEquilibrationConfig,
    out_row_scale: *mut *mut LsVec,
    out_col_scale: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            EquilibrationConfig::default()
        } else {
            EquilibrationConfig::try_from(unsafe { *config })?
        };
        let (dr, dc) = dispatch_ctx_dtype!(ctx, a.dtype(), equilibrate_csr_impl, a, &cfg)?;
        unsafe { write_out_handle(out_row_scale, dr, "out_row_scale") }?;
        unsafe { write_out_handle(out_col_scale, dc, "out_col_scale") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_rcm_order_csr(
    n: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    out_perm: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let rp = unsafe { slice_or_err(row_ptr, n + 1, "row_ptr") }?;
        let nnz = *rp.last().unwrap_or(&0);
        if nnz < 0 {
            return Err(FfiError::invalid("negative nnz in row_ptr"));
        }
        let ci = unsafe { slice_or_err(col_ind, nnz as usize, "col_ind") }?;
        let perm = rcm_order_csr(n, rp, ci)?;
        let out = unsafe { mut_slice_or_err(out_perm, n, "out_perm") }?;
        out.copy_from_slice(&perm);
        Ok(())
    })
}

// ============================================================================
// Tier 11: Dense `gehrd`, `gees`, `geev`, `DenseLdlt`, Rank Updates & Batched Spectral
// ============================================================================

fn gehrd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
) -> FfiResult<(LsDense, LsVec)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_gehrd")?;
    let res = gehrd(ctx, am)?;
    Ok((
        LsDense::from_typed(res.hessenberg),
        LsVec::from_typed(res.tau),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gehrd(
    ctx: *const LsContext,
    a: *const LsDense,
    out_h: *mut *mut LsDense,
    out_tau: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let (h, tau) = dispatch_ctx_dtype!(ctx, a.dtype(), gehrd_impl, a)?;
        unsafe { write_out_handle(out_h, h, "out_h") }?;
        if !out_tau.is_null() {
            unsafe { write_out_handle(out_tau, tau, "out_tau") }?;
        }
        Ok(())
    })
}

fn gees_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    job: SchurJob,
) -> FfiResult<(LsDense, Option<LsDense>, LsVec, LsVec)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_gees")?;
    let res = gees(ctx, am, job)?;
    Ok((
        LsDense::from_typed(res.schur_form),
        res.schur_vectors.map(LsDense::from_typed),
        LsVec::from_typed(res.eigenvalues_re),
        LsVec::from_typed(res.eigenvalues_im),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gees(
    ctx: *const LsContext,
    a: *const LsDense,
    job: LsSchurJob,
    out_t: *mut *mut LsDense,
    out_q: *mut *mut LsDense,
    out_re: *mut *mut LsVec,
    out_im: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let j = parse_schur_job(job)?;
        let (t, q, re, im) = dispatch_ctx_dtype!(ctx, a.dtype(), gees_impl, a, j)?;
        unsafe { write_out_handle(out_t, t, "out_t") }?;
        if !out_q.is_null() {
            if let Some(qm) = q {
                unsafe { write_out_handle(out_q, qm, "out_q") }?;
            } else {
                unsafe { *out_q = core::ptr::null_mut() };
            }
        }
        unsafe { write_out_handle(out_re, re, "out_re") }?;
        unsafe { write_out_handle(out_im, im, "out_im") }
    })
}

fn geev_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    job_vl: GeevJob,
    job_vr: GeevJob,
) -> FfiResult<(LsVec, LsVec, Option<LsDense>, Option<LsDense>)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_geev")?;
    let res = geev(ctx, am, job_vl, job_vr)?;
    Ok((
        LsVec::from_typed(res.eigenvalues_re),
        LsVec::from_typed(res.eigenvalues_im),
        res.left_eigenvectors.map(LsDense::from_typed),
        res.right_eigenvectors.map(LsDense::from_typed),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_geev(
    ctx: *const LsContext,
    a: *const LsDense,
    job_vl: LsGeevJob,
    job_vr: LsGeevJob,
    out_re: *mut *mut LsVec,
    out_im: *mut *mut LsVec,
    out_vl: *mut *mut LsDense,
    out_vr: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let jvl = parse_geev_job(job_vl)?;
        let jvr = parse_geev_job(job_vr)?;
        let (re, im, vl, vr) = dispatch_ctx_dtype!(ctx, a.dtype(), geev_impl, a, jvl, jvr)?;
        unsafe { write_out_handle(out_re, re, "out_re") }?;
        unsafe { write_out_handle(out_im, im, "out_im") }?;
        if !out_vl.is_null() {
            if let Some(m) = vl {
                unsafe { write_out_handle(out_vl, m, "out_vl") }?;
            } else {
                unsafe { *out_vl = core::ptr::null_mut() };
            }
        }
        if !out_vr.is_null() {
            if let Some(m) = vr {
                unsafe { write_out_handle(out_vr, m, "out_vr") }?;
            } else {
                unsafe { *out_vr = core::ptr::null_mut() };
            }
        }
        Ok(())
    })
}

fn dense_ldlt_factor_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    a: &LsDense,
) -> FfiResult<LsDenseLdlt>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsDenseLdlt: TypedRef<R, F, Target = DenseLdlt<R, F>>,
{
    let am = a.borrow_typed("ls_dense_ldlt_factor")?;
    Ok(LsDenseLdlt::from_typed(DenseLdlt::<R, F>::factorize_new(
        ctx, uplo, am,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_ldlt_factor(
    ctx: *const LsContext,
    uplo: LsUplo,
    a: *const LsDense,
    out_solver: *mut *mut LsDenseLdlt,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let s = dispatch_ctx_dtype!(ctx, a.dtype(), dense_ldlt_factor_impl, u, a)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

fn dense_ldlt_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsDenseLdlt,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsDenseLdlt: TypedRef<R, F, Target = DenseLdlt<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_dense_ldlt_solve")?;
    let bv = b.borrow_typed("ls_dense_ldlt_solve")?;
    let xv = x.borrow_typed_mut("ls_dense_ldlt_solve")?;
    DirectSolver::solve(s, ctx, bv, xv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_ldlt_solve(
    ctx: *const LsContext,
    solver: *mut LsDenseLdlt,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), dense_ldlt_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_ldlt_inertia(
    solver: *const LsDenseLdlt,
    out_inertia: *mut LsInertia,
) -> LsStatus {
    ffi_exec(|| {
        let solver = unsafe { ref_or_err(solver, "solver") }?;
        let out = unsafe { mut_or_err(out_inertia, "out_inertia") }?;
        let iner = match &solver.inner {
            #[cfg(feature = "cuda")]
            crate::types::DenseLdltInner::CudaF32(s) => s.inertia(),
            #[cfg(feature = "cuda")]
            crate::types::DenseLdltInner::CudaF64(s) => s.inertia(),
            #[cfg(feature = "wgpu")]
            crate::types::DenseLdltInner::WgpuF32(s) => s.inertia(),
            #[cfg(feature = "wgpu")]
            crate::types::DenseLdltInner::WgpuF64(s) => s.inertia(),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            crate::types::DenseLdltInner::_None => Default::default(),
        };
        *out = iner.into();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_ldlt_destroy(solver: *mut LsDenseLdlt) {
    unsafe { destroy_handle(solver) }
}

fn cholupdate_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    factor: &mut LsDense,
    x: &LsVec,
    sign: UpdateSign,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let fm = factor.borrow_typed_mut("ls_cholupdate")?;
    let xv = x.borrow_typed("ls_cholupdate")?;
    cholupdate(ctx, uplo, fm, xv, sign)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cholupdate(
    ctx: *const LsContext,
    uplo: LsUplo,
    factor: *mut LsDense,
    x: *const LsVec,
    sign: LsUpdateSign,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let s = parse_update_sign(sign)?;
        let factor = unsafe { mut_or_err(factor, "factor") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, factor.dtype(), cholupdate_impl, u, factor, x, s)
    })
}

fn qrupdate_rank1_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    q: &mut LsDense,
    r: &mut LsDense,
    u: &LsVec,
    v: &LsVec,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let qm = q.borrow_typed_mut("ls_qrupdate_rank1")?;
    let rm = r.borrow_typed_mut("ls_qrupdate_rank1")?;
    let uv = u.borrow_typed("ls_qrupdate_rank1")?;
    let vv = v.borrow_typed("ls_qrupdate_rank1")?;
    qrupdate_rank1(ctx, qm, rm, uv, vv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_qrupdate_rank1(
    ctx: *const LsContext,
    q: *mut LsDense,
    r: *mut LsDense,
    u: *const LsVec,
    v: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let q = unsafe { mut_or_err(q, "q") }?;
        let r = unsafe { mut_or_err(r, "r") }?;
        let u = unsafe { ref_or_err(u, "u") }?;
        let v = unsafe { ref_or_err(v, "v") }?;
        dispatch_ctx_dtype!(ctx, q.dtype(), qrupdate_rank1_impl, q, r, u, v)
    })
}

fn syevd_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    job: EigJob,
    a: &LsBatched,
) -> FfiResult<(LsBatched, Option<LsBatched>)>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_syevd_strided_batched")?;
    let res = syevd_strided_batched(ctx, uplo, job, am)?;
    Ok((
        LsBatched::from_typed(res.eigenvalues),
        res.eigenvectors.map(LsBatched::from_typed),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_syevd_strided_batched(
    ctx: *const LsContext,
    uplo: LsUplo,
    job: LsEigJob,
    a: *const LsBatched,
    out_w: *mut *mut LsBatched,
    out_q: *mut *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let j = parse_eig_job(job)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let (w, q) = dispatch_ctx_dtype!(ctx, a.dtype(), syevd_batched_impl, u, j, a)?;
        unsafe { write_out_handle(out_w, w, "out_w") }?;
        if !out_q.is_null() {
            if let Some(qm) = q {
                unsafe { write_out_handle(out_q, qm, "out_q") }?;
            } else {
                unsafe { *out_q = core::ptr::null_mut() };
            }
        }
        Ok(())
    })
}

fn gesvd_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    job: SvdJob,
    a: &LsBatched,
) -> FfiResult<(Option<LsBatched>, LsBatched, Option<LsBatched>)>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_gesvd_strided_batched")?;
    let res = gesvd_strided_batched(ctx, job, am)?;
    Ok((
        res.u.map(LsBatched::from_typed),
        LsBatched::from_typed(res.s),
        res.vt.map(LsBatched::from_typed),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gesvd_strided_batched(
    ctx: *const LsContext,
    job: LsSvdJob,
    a: *const LsBatched,
    out_u: *mut *mut LsBatched,
    out_s: *mut *mut LsBatched,
    out_vt: *mut *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let j = parse_svd_job(job)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let (u, s, vt) = dispatch_ctx_dtype!(ctx, a.dtype(), gesvd_batched_impl, j, a)?;
        unsafe { write_out_handle(out_s, s, "out_s") }?;
        if !out_u.is_null() {
            if let Some(um) = u {
                unsafe { write_out_handle(out_u, um, "out_u") }?;
            } else {
                unsafe { *out_u = core::ptr::null_mut() };
            }
        }
        if !out_vt.is_null() {
            if let Some(vm) = vt {
                unsafe { write_out_handle(out_vt, vm, "out_vt") }?;
            } else {
                unsafe { *out_vt = core::ptr::null_mut() };
            }
        }
        Ok(())
    })
}
