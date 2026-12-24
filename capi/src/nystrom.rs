//! C-ABI exports for Randomized Nyström Low-Rank Approximation and Frangella–Tropp–Udell
//! Nyström-PCG Preconditioning (`ls_nystrom_*`, `ls_precond_nystrom_*`).

use core::ffi::c_void;

use libresparse_core::{
    Client, CsrMatrix, DenseMatrix, DeviceVec, GpuContext, IterativeConfig, LibreSparseError,
    LinearOperator, NystromConfig, NystromPreconditioner, Result as CoreResult, nystrom_approx,
    nystrom_approx_csr, nystrom_approx_dense, nystrom_pcg_solve,
};

use crate::error::{
    FfiError, FfiResult, LS_OK, LsStatus, ffi_exec, mut_or_err, ref_or_err, write_out_handle,
};
use crate::types::{
    Backend, ContextBuild, FfiScalar, LsApplyFn, LsContext, LsCsr, LsDense, LsDtype,
    LsIterativeConfig, LsNystromConfig, LsPrecond, LsSolveReport, LsVec, PrecondInner, TypedRef,
    VecBorrowWrap, parse_dtype,
};

// ============================================================================
// Matrix-Free Callback Operator Adapter
// ============================================================================

struct NystromCallbackOp<R> {
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    _marker: core::marker::PhantomData<R>,
}

impl<R, F> LinearOperator<F> for NystromCallbackOp<R>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
{
    fn nrows(&self) -> usize {
        self.dim
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> CoreResult<()> {
        let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
        let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x);
        let mut y_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_mut(y);
        let status = (self.apply_fn)(
            &ctx_wrap as *const LsContext,
            &x_wrap as *const LsVec,
            &mut y_wrap as *mut LsVec,
            self.user_data,
        );
        if status == LS_OK {
            Ok(())
        } else {
            Err(LibreSparseError::DeviceError(format!(
                "user linear operator callback failed with status {status}"
            )))
        }
    }
}

// ============================================================================
// Randomized Nyström Approximation (`ls_nystrom_approx_*`)
// ============================================================================

fn nystrom_approx_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    cfg: NystromConfig,
) -> FfiResult<(LsVec, LsDense, f64, f64)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let am = a.borrow_typed("ls_nystrom_approx_csr")?;
    let res = nystrom_approx_csr(ctx, am, cfg)?;
    Ok((
        LsVec::from_typed(res.eigenvalues),
        LsDense::from_typed(res.eigenvectors),
        res.tail_eigenvalue,
        res.shift_used,
    ))
}

fn nystrom_approx_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    cfg: NystromConfig,
) -> FfiResult<(LsVec, LsDense, f64, f64)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let am = a.borrow_typed("ls_nystrom_approx_dense")?;
    let res = nystrom_approx_dense(ctx, am, cfg)?;
    Ok((
        LsVec::from_typed(res.eigenvalues),
        LsDense::from_typed(res.eigenvectors),
        res.tail_eigenvalue,
        res.shift_used,
    ))
}

fn nystrom_approx_op_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    cfg: NystromConfig,
) -> FfiResult<(LsVec, LsDense, f64, f64)>
where
    LsContext: ContextBuild<R>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>> + VecBorrowWrap<R, F>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let op = NystromCallbackOp {
        dim,
        apply_fn,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    let res = nystrom_approx(ctx, &op, cfg)?;
    Ok((
        LsVec::from_typed(res.eigenvalues),
        LsDense::from_typed(res.eigenvectors),
        res.tail_eigenvalue,
        res.shift_used,
    ))
}

/// Compute a shifted/truncated randomized Nyström approximation of a square SPSD `ls_csr_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_nystrom_approx_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsNystromConfig,
    out_eigenvalues: *mut *mut LsVec,
    out_eigenvectors: *mut *mut LsDense,
    out_tail_eigenvalue: *mut f64,
    out_shift_used: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = NystromConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let (evals, evecs, tail, shift) =
            dispatch_ctx_dtype!(ctx, a.dtype(), nystrom_approx_csr_impl, a, cfg)?;
        unsafe {
            write_out_handle(out_eigenvalues, evals, "out_eigenvalues")?;
            write_out_handle(out_eigenvectors, evecs, "out_eigenvectors")?;
            if !out_tail_eigenvalue.is_null() {
                *out_tail_eigenvalue = tail;
            }
            if !out_shift_used.is_null() {
                *out_shift_used = shift;
            }
        }
        Ok(())
    })
}

/// Compute a shifted/truncated randomized Nyström approximation of a square SPSD `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_nystrom_approx_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsNystromConfig,
    out_eigenvalues: *mut *mut LsVec,
    out_eigenvectors: *mut *mut LsDense,
    out_tail_eigenvalue: *mut f64,
    out_shift_used: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = NystromConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let (evals, evecs, tail, shift) =
            dispatch_ctx_dtype!(ctx, a.dtype(), nystrom_approx_dense_impl, a, cfg)?;
        unsafe {
            write_out_handle(out_eigenvalues, evals, "out_eigenvalues")?;
            write_out_handle(out_eigenvectors, evecs, "out_eigenvectors")?;
            if !out_tail_eigenvalue.is_null() {
                *out_tail_eigenvalue = tail;
            }
            if !out_shift_used.is_null() {
                *out_shift_used = shift;
            }
        }
        Ok(())
    })
}

/// Compute a shifted/truncated randomized Nyström approximation of a matrix-free SPSD callback operator.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ls_nystrom_approx_op(
    ctx: *const LsContext,
    dtype: LsDtype,
    dim: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    config: *const LsNystromConfig,
    out_eigenvalues: *mut *mut LsVec,
    out_eigenvectors: *mut *mut LsDense,
    out_tail_eigenvalue: *mut f64,
    out_shift_used: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dt = parse_dtype(dtype)?;
        let apply_fn =
            apply_fn.ok_or_else(|| FfiError::invalid("null apply_fn in ls_nystrom_approx_op"))?;
        let cfg = NystromConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let (evals, evecs, tail, shift) = dispatch_ctx_dtype!(
            ctx,
            dt,
            nystrom_approx_op_impl,
            dim,
            apply_fn,
            user_data,
            cfg
        )?;
        unsafe {
            write_out_handle(out_eigenvalues, evals, "out_eigenvalues")?;
            write_out_handle(out_eigenvectors, evecs, "out_eigenvectors")?;
            if !out_tail_eigenvalue.is_null() {
                *out_tail_eigenvalue = tail;
            }
            if !out_shift_used.is_null() {
                *out_shift_used = shift;
            }
        }
        Ok(())
    })
}

// ============================================================================
// Frangella–Tropp–Udell Nyström Preconditioner (`ls_precond_nystrom_*`)
// ============================================================================

fn precond_nystrom_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    mu: f64,
    cfg: NystromConfig,
) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let am = a.borrow_typed("ls_precond_nystrom_from_csr")?;
    let p = NystromPreconditioner::from_csr(ctx, am, mu, cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Nystrom(Box::new(p))))
}

fn precond_nystrom_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    mu: f64,
    cfg: NystromConfig,
) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let am = a.borrow_typed("ls_precond_nystrom_from_dense")?;
    let p = NystromPreconditioner::from_dense(ctx, am, mu, cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Nystrom(Box::new(p))))
}

fn precond_nystrom_op_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    mu: f64,
    cfg: NystromConfig,
) -> FfiResult<LsPrecond>
where
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<F>>,
{
    let op = NystromCallbackOp {
        dim,
        apply_fn,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    let p = NystromPreconditioner::from_operator(ctx, &op, mu, cfg)?;
    Ok(LsPrecond::from_typed(PrecondInner::Nystrom(Box::new(p))))
}

fn precond_nystrom_update_reg_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    precond: &mut LsPrecond,
    new_mu: f64,
) -> FfiResult<()>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<F>>,
{
    let p = precond.borrow_typed_mut("ls_precond_nystrom_update_regularization")?;
    match p {
        PrecondInner::Nystrom(nys) => {
            nys.update_regularization(ctx, new_mu)?;
            Ok(())
        }
        _ => Err(FfiError::invalid(
            "ls_precond_nystrom_update_regularization requires a Nyström preconditioner handle",
        )),
    }
}

/// Build a GPU Frangella–Tropp–Udell Nyström preconditioner from a square SPSD `ls_csr_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_nystrom_from_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    mu: f64,
    config: *const LsNystromConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = NystromConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_nystrom_csr_impl, a, mu, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

/// Build a GPU Frangella–Tropp–Udell Nyström preconditioner from a square SPSD `ls_dense_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_nystrom_from_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    mu: f64,
    config: *const LsNystromConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = NystromConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_nystrom_dense_impl, a, mu, cfg)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

/// Build a GPU Frangella–Tropp–Udell Nyström preconditioner from a matrix-free callback operator.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_nystrom_from_op(
    ctx: *const LsContext,
    dtype: LsDtype,
    dim: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    mu: f64,
    config: *const LsNystromConfig,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dt = parse_dtype(dtype)?;
        let apply_fn = apply_fn
            .ok_or_else(|| FfiError::invalid("null apply_fn in ls_precond_nystrom_from_op"))?;
        let cfg = NystromConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let p = dispatch_ctx_dtype!(
            ctx,
            dt,
            precond_nystrom_op_impl,
            dim,
            apply_fn,
            user_data,
            mu,
            cfg
        )?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

/// Retarget an existing Nyström preconditioner to a new regularization parameter `new_mu` in O(k).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_nystrom_update_regularization(
    ctx: *const LsContext,
    precond: *mut LsPrecond,
    new_mu: f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let precond = unsafe { mut_or_err(precond, "precond")? };
        let dt = precond.dtype();
        dispatch_ctx_dtype!(ctx, dt, precond_nystrom_update_reg_impl, precond, new_mu)
    })
}

// ============================================================================
// One-Call Nyström-PCG Solve (`ls_nystrom_pcg_solve_*`)
// ============================================================================

fn nystrom_pcg_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    mu: f64,
    b: &LsVec,
    x: &mut LsVec,
    nys_cfg: NystromConfig,
    pcg_cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let am = a.borrow_typed("ls_nystrom_pcg_solve_csr a")?;
    let bv = b.borrow_typed("ls_nystrom_pcg_solve_csr b")?;
    let xv = x.borrow_typed_mut("ls_nystrom_pcg_solve_csr x")?;
    let rep = nystrom_pcg_solve(ctx, am, mu, bv, xv, nys_cfg, pcg_cfg)?;
    Ok(LsSolveReport::from(rep))
}

fn nystrom_pcg_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    mu: f64,
    b: &LsVec,
    x: &mut LsVec,
    nys_cfg: NystromConfig,
    pcg_cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let am = a.borrow_typed("ls_nystrom_pcg_solve_dense a")?;
    let bv = b.borrow_typed("ls_nystrom_pcg_solve_dense b")?;
    let xv = x.borrow_typed_mut("ls_nystrom_pcg_solve_dense x")?;
    let rep = nystrom_pcg_solve(ctx, am, mu, bv, xv, nys_cfg, pcg_cfg)?;
    Ok(LsSolveReport::from(rep))
}

/// Solve `(A + mu * I) x = b` for sparse CSR `A` using Frangella–Tropp–Udell Nyström-PCG.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ls_nystrom_pcg_solve_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    mu: f64,
    b: *const LsVec,
    x: *mut LsVec,
    nystrom_config: *const LsNystromConfig,
    pcg_config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let nys_cfg =
            NystromConfig::try_from(*unsafe { ref_or_err(nystrom_config, "nystrom_config")? })?;
        let pcg_cfg = if pcg_config.is_null() {
            IterativeConfig::default()
        } else {
            IterativeConfig::from(unsafe { *pcg_config })
        };
        let rep = dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            nystrom_pcg_csr_impl,
            a,
            mu,
            b,
            x,
            nys_cfg,
            &pcg_cfg
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

/// Solve `(A + mu * I) x = b` for dense `A` using Frangella–Tropp–Udell Nyström-PCG.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ls_nystrom_pcg_solve_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    mu: f64,
    b: *const LsVec,
    x: *mut LsVec,
    nystrom_config: *const LsNystromConfig,
    pcg_config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let nys_cfg =
            NystromConfig::try_from(*unsafe { ref_or_err(nystrom_config, "nystrom_config")? })?;
        let pcg_cfg = if pcg_config.is_null() {
            IterativeConfig::default()
        } else {
            IterativeConfig::from(unsafe { *pcg_config })
        };
        let rep = dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            nystrom_pcg_dense_impl,
            a,
            mu,
            b,
            x,
            nys_cfg,
            &pcg_cfg
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}
