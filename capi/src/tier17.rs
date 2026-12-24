//! C ABI bindings for GPU Optimization & Nonlinear Solvers: Nonlinear Least-Squares (`LevenbergMarquardtSolver`,
//! `DoglegSolver`, `eval_robust_loss_and_weights`), Jacobian-Free Newton–Krylov (`JfnkSolver`),
//! GPU Anderson Acceleration (`AndersonAccelerator`), and GPU ADMM QP (`AdmmQpSolver`).

use core::ffi::c_void;

use libresparse_core::{
    AdmmQpConfig, AdmmQpSolver, AndersonAccelerator, AndersonConfig, Backend, Client, CsrMatrix,
    DenseMatrix, DeviceVec, DoglegConfig, DoglegSolver, GpuContext, JfnkConfig, JfnkSolver,
    LevenbergMarquardtSolver, LibreSparseError, LmConfig, NllsJacobian, NllsProblem,
    NonlinearSystem, Result as CoreResult, eval_robust_loss_and_weights,
};

use crate::error::{
    FfiError, FfiResult, LS_OK, LsStatus, destroy_handle, ffi_exec, mut_or_err, ref_or_err,
    write_out_handle,
};
use crate::types::{
    AndersonInner, ContextBuild, FfiScalar, LsAdmmQp, LsAdmmQpConfig, LsAdmmQpReport, LsAnderson,
    LsAndersonConfig, LsAndersonReport, LsApplyFn, LsContext, LsCsr, LsDense, LsDoglegConfig,
    LsDtype, LsJfnkConfig, LsJfnkJvpFn, LsJfnkReport, LsLmConfig, LsNllsCsrJacFn, LsNllsDenseJacFn,
    LsNllsReport, LsPrecond, LsRobustLossKind, LsVec, PrecondInner, TypedInto, TypedRef,
    VecBorrowWrap, parse_robust_loss,
};

// ============================================================================
// Pillar 1: Robust Loss + Levenberg–Marquardt & Dogleg NLLS
// ============================================================================

fn eval_robust_loss_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    residual: &LsVec,
    block_size: usize,
    loss_kind: LsRobustLossKind,
    loss_delta: f64,
    out_sqrt_weights: &mut LsVec,
) -> FfiResult<f64>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let loss = parse_robust_loss(loss_kind, loss_delta)?;
    let r = residual.borrow_typed("ls_eval_robust_loss_and_weights residual")?;
    let w =
        out_sqrt_weights.borrow_typed_mut("ls_eval_robust_loss_and_weights out_sqrt_weights")?;
    Ok(eval_robust_loss_and_weights(
        ctx.client(),
        r,
        block_size,
        loss,
        w,
    )?)
}

/// Evaluate per-block robust IRLS loss cost and per-element $\sqrt{\rho'(s_b)}$ weights on GPU.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_eval_robust_loss_and_weights(
    ctx: *const LsContext,
    residual: *const LsVec,
    block_size: usize,
    loss_kind: LsRobustLossKind,
    loss_delta: f64,
    out_sqrt_weights: *mut LsVec,
    out_cost: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let residual = unsafe { ref_or_err(residual, "residual")? };
        let out_sqrt_weights = unsafe { mut_or_err(out_sqrt_weights, "out_sqrt_weights")? };
        let out_cost = unsafe { mut_or_err(out_cost, "out_cost")? };
        let dtype = residual.dtype();
        let cost = dispatch_ctx_dtype!(
            ctx,
            dtype,
            eval_robust_loss_impl,
            residual,
            block_size,
            loss_kind,
            loss_delta,
            out_sqrt_weights,
        )?;
        *out_cost = cost;
        Ok(())
    })
}

struct CallbackDenseNllsProblem<R> {
    num_residuals: usize,
    num_params: usize,
    block_size: usize,
    eval_residual: LsApplyFn,
    eval_jacobian: LsNllsDenseJacFn,
    user_data: *mut c_void,
    _marker: core::marker::PhantomData<R>,
}

impl<R, F> NllsProblem<F> for CallbackDenseNllsProblem<R>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
    LsDense: TypedInto<R, F, Target = DenseMatrix<F>>,
{
    fn num_residuals(&self) -> usize {
        self.num_residuals
    }
    fn num_params(&self) -> usize {
        self.num_params
    }
    fn residual_block_size(&self) -> usize {
        self.block_size
    }

    fn eval_residual(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        r: &mut DeviceVec<F>,
    ) -> CoreResult<()> {
        let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
        let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x);
        let mut r_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_mut(r);
        let status = (self.eval_residual)(
            &ctx_wrap as *const LsContext,
            &x_wrap as *const LsVec,
            &mut r_wrap as *mut LsVec,
            self.user_data,
        );
        if status == LS_OK {
            Ok(())
        } else {
            Err(LibreSparseError::DeviceError(format!(
                "NLLS eval_residual callback failed with status {status}"
            )))
        }
    }

    fn eval_jacobian(&mut self, client: &Client, x: &DeviceVec<F>) -> CoreResult<NllsJacobian<F>> {
        let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
        let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x);
        let mut jac_ptr: *mut LsDense = core::ptr::null_mut();
        let status = (self.eval_jacobian)(
            &ctx_wrap as *const LsContext,
            &x_wrap as *const LsVec,
            &mut jac_ptr as *mut *mut LsDense,
            self.user_data,
        );
        if status != LS_OK {
            return Err(LibreSparseError::DeviceError(format!(
                "NLLS eval_jacobian (dense) callback failed with status {status}"
            )));
        }
        if jac_ptr.is_null() {
            return Err(LibreSparseError::InvalidConfig(
                "NLLS eval_jacobian (dense) callback returned null Jacobian handle".into(),
            ));
        }
        let boxed = unsafe { Box::from_raw(jac_ptr) };
        let dense = boxed
            .into_typed("NLLS dense Jacobian")
            .map_err(|e| LibreSparseError::InvalidConfig(e.message))?;
        Ok(NllsJacobian::Dense(dense))
    }
}

struct CallbackCsrNllsProblem<R> {
    num_residuals: usize,
    num_params: usize,
    block_size: usize,
    eval_residual: LsApplyFn,
    eval_jacobian: LsNllsCsrJacFn,
    user_data: *mut c_void,
    _marker: core::marker::PhantomData<R>,
}

impl<R, F> NllsProblem<F> for CallbackCsrNllsProblem<R>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
    LsCsr: TypedInto<R, F, Target = CsrMatrix<F>>,
{
    fn num_residuals(&self) -> usize {
        self.num_residuals
    }
    fn num_params(&self) -> usize {
        self.num_params
    }
    fn residual_block_size(&self) -> usize {
        self.block_size
    }

    fn eval_residual(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        r: &mut DeviceVec<F>,
    ) -> CoreResult<()> {
        let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
        let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x);
        let mut r_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_mut(r);
        let status = (self.eval_residual)(
            &ctx_wrap as *const LsContext,
            &x_wrap as *const LsVec,
            &mut r_wrap as *mut LsVec,
            self.user_data,
        );
        if status == LS_OK {
            Ok(())
        } else {
            Err(LibreSparseError::DeviceError(format!(
                "NLLS eval_residual callback failed with status {status}"
            )))
        }
    }

    fn eval_jacobian(&mut self, client: &Client, x: &DeviceVec<F>) -> CoreResult<NllsJacobian<F>> {
        let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
        let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x);
        let mut jac_ptr: *mut LsCsr = core::ptr::null_mut();
        let status = (self.eval_jacobian)(
            &ctx_wrap as *const LsContext,
            &x_wrap as *const LsVec,
            &mut jac_ptr as *mut *mut LsCsr,
            self.user_data,
        );
        if status != LS_OK {
            return Err(LibreSparseError::DeviceError(format!(
                "NLLS eval_jacobian (CSR) callback failed with status {status}"
            )));
        }
        if jac_ptr.is_null() {
            return Err(LibreSparseError::InvalidConfig(
                "NLLS eval_jacobian (CSR) callback returned null Jacobian handle".into(),
            ));
        }
        let boxed = unsafe { Box::from_raw(jac_ptr) };
        let csr = boxed
            .into_typed("NLLS CSR Jacobian")
            .map_err(|e| LibreSparseError::InvalidConfig(e.message))?;
        Ok(NllsJacobian::Sparse(csr))
    }
}

#[allow(clippy::too_many_arguments)]
fn nlls_lm_dense_impl<R, F>(
    ctx: &GpuContext,
    num_residuals: usize,
    num_params: usize,
    residual_block_size: usize,
    eval_residual: LsApplyFn,
    eval_jacobian: LsNllsDenseJacFn,
    user_data: *mut c_void,
    x: &mut LsVec,
    config: LmConfig,
) -> FfiResult<LsNllsReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>> + VecBorrowWrap<R, F>,
    LsDense: TypedInto<R, F, Target = DenseMatrix<F>>,
{
    let x_vec = x.borrow_typed_mut("ls_nlls_lm_solve_dense x")?;
    let mut problem = CallbackDenseNllsProblem {
        num_residuals,
        num_params,
        block_size: residual_block_size.max(1),
        eval_residual,
        eval_jacobian,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    let solver = LevenbergMarquardtSolver::new(config);
    let report = solver.solve(ctx.client(), &mut problem, x_vec)?;
    Ok(report.into())
}

/// Solve a dense-Jacobian nonlinear least-squares problem on GPU using Levenberg–Marquardt.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_nlls_lm_solve_dense(
    ctx: *const LsContext,
    num_residuals: usize,
    num_params: usize,
    residual_block_size: usize,
    eval_residual: Option<LsApplyFn>,
    eval_jacobian: Option<LsNllsDenseJacFn>,
    user_data: *mut c_void,
    x: *mut LsVec,
    config: *const LsLmConfig,
    out_report: *mut LsNllsReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let eval_residual = eval_residual.ok_or_else(|| FfiError::null("eval_residual"))?;
        let eval_jacobian = eval_jacobian.ok_or_else(|| FfiError::null("eval_jacobian"))?;
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            LmConfig::default()
        } else {
            LmConfig::try_from(unsafe { *config })?
        };
        let dtype = x.dtype();
        let report = dispatch_ctx_dtype!(
            ctx,
            dtype,
            nlls_lm_dense_impl,
            num_residuals,
            num_params,
            residual_block_size,
            eval_residual,
            eval_jacobian,
            user_data,
            x,
            cfg,
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = report };
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn nlls_lm_csr_impl<R, F>(
    ctx: &GpuContext,
    num_residuals: usize,
    num_params: usize,
    residual_block_size: usize,
    eval_residual: LsApplyFn,
    eval_jacobian: LsNllsCsrJacFn,
    user_data: *mut c_void,
    x: &mut LsVec,
    config: LmConfig,
) -> FfiResult<LsNllsReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>> + VecBorrowWrap<R, F>,
    LsCsr: TypedInto<R, F, Target = CsrMatrix<F>>,
{
    let x_vec = x.borrow_typed_mut("ls_nlls_lm_solve_csr x")?;
    let mut problem = CallbackCsrNllsProblem {
        num_residuals,
        num_params,
        block_size: residual_block_size.max(1),
        eval_residual,
        eval_jacobian,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    let solver = LevenbergMarquardtSolver::new(config);
    let report = solver.solve(ctx.client(), &mut problem, x_vec)?;
    Ok(report.into())
}

/// Solve a sparse CSR-Jacobian nonlinear least-squares problem on GPU using Levenberg–Marquardt.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_nlls_lm_solve_csr(
    ctx: *const LsContext,
    num_residuals: usize,
    num_params: usize,
    residual_block_size: usize,
    eval_residual: Option<LsApplyFn>,
    eval_jacobian: Option<LsNllsCsrJacFn>,
    user_data: *mut c_void,
    x: *mut LsVec,
    config: *const LsLmConfig,
    out_report: *mut LsNllsReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let eval_residual = eval_residual.ok_or_else(|| FfiError::null("eval_residual"))?;
        let eval_jacobian = eval_jacobian.ok_or_else(|| FfiError::null("eval_jacobian"))?;
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            LmConfig::default()
        } else {
            LmConfig::try_from(unsafe { *config })?
        };
        let dtype = x.dtype();
        let report = dispatch_ctx_dtype!(
            ctx,
            dtype,
            nlls_lm_csr_impl,
            num_residuals,
            num_params,
            residual_block_size,
            eval_residual,
            eval_jacobian,
            user_data,
            x,
            cfg,
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = report };
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn nlls_dogleg_dense_impl<R, F>(
    ctx: &GpuContext,
    num_residuals: usize,
    num_params: usize,
    residual_block_size: usize,
    eval_residual: LsApplyFn,
    eval_jacobian: LsNllsDenseJacFn,
    user_data: *mut c_void,
    x: &mut LsVec,
    config: DoglegConfig,
) -> FfiResult<LsNllsReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>> + VecBorrowWrap<R, F>,
    LsDense: TypedInto<R, F, Target = DenseMatrix<F>>,
{
    let x_vec = x.borrow_typed_mut("ls_nlls_dogleg_solve_dense x")?;
    let mut problem = CallbackDenseNllsProblem {
        num_residuals,
        num_params,
        block_size: residual_block_size.max(1),
        eval_residual,
        eval_jacobian,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    let solver = DoglegSolver::new(config);
    let report = solver.solve(ctx.client(), &mut problem, x_vec)?;
    Ok(report.into())
}

/// Solve a dense-Jacobian nonlinear least-squares problem on GPU using Powell's Trust-Region Dogleg.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_nlls_dogleg_solve_dense(
    ctx: *const LsContext,
    num_residuals: usize,
    num_params: usize,
    residual_block_size: usize,
    eval_residual: Option<LsApplyFn>,
    eval_jacobian: Option<LsNllsDenseJacFn>,
    user_data: *mut c_void,
    x: *mut LsVec,
    config: *const LsDoglegConfig,
    out_report: *mut LsNllsReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let eval_residual = eval_residual.ok_or_else(|| FfiError::null("eval_residual"))?;
        let eval_jacobian = eval_jacobian.ok_or_else(|| FfiError::null("eval_jacobian"))?;
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            DoglegConfig::default()
        } else {
            DoglegConfig::try_from(unsafe { *config })?
        };
        let dtype = x.dtype();
        let report = dispatch_ctx_dtype!(
            ctx,
            dtype,
            nlls_dogleg_dense_impl,
            num_residuals,
            num_params,
            residual_block_size,
            eval_residual,
            eval_jacobian,
            user_data,
            x,
            cfg,
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = report };
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn nlls_dogleg_csr_impl<R, F>(
    ctx: &GpuContext,
    num_residuals: usize,
    num_params: usize,
    residual_block_size: usize,
    eval_residual: LsApplyFn,
    eval_jacobian: LsNllsCsrJacFn,
    user_data: *mut c_void,
    x: &mut LsVec,
    config: DoglegConfig,
) -> FfiResult<LsNllsReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>> + VecBorrowWrap<R, F>,
    LsCsr: TypedInto<R, F, Target = CsrMatrix<F>>,
{
    let x_vec = x.borrow_typed_mut("ls_nlls_dogleg_solve_csr x")?;
    let mut problem = CallbackCsrNllsProblem {
        num_residuals,
        num_params,
        block_size: residual_block_size.max(1),
        eval_residual,
        eval_jacobian,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    let solver = DoglegSolver::new(config);
    let report = solver.solve(ctx.client(), &mut problem, x_vec)?;
    Ok(report.into())
}

/// Solve a sparse CSR-Jacobian nonlinear least-squares problem on GPU using Powell's Trust-Region Dogleg.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_nlls_dogleg_solve_csr(
    ctx: *const LsContext,
    num_residuals: usize,
    num_params: usize,
    residual_block_size: usize,
    eval_residual: Option<LsApplyFn>,
    eval_jacobian: Option<LsNllsCsrJacFn>,
    user_data: *mut c_void,
    x: *mut LsVec,
    config: *const LsDoglegConfig,
    out_report: *mut LsNllsReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let eval_residual = eval_residual.ok_or_else(|| FfiError::null("eval_residual"))?;
        let eval_jacobian = eval_jacobian.ok_or_else(|| FfiError::null("eval_jacobian"))?;
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            DoglegConfig::default()
        } else {
            DoglegConfig::try_from(unsafe { *config })?
        };
        let dtype = x.dtype();
        let report = dispatch_ctx_dtype!(
            ctx,
            dtype,
            nlls_dogleg_csr_impl,
            num_residuals,
            num_params,
            residual_block_size,
            eval_residual,
            eval_jacobian,
            user_data,
            x,
            cfg,
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = report };
        }
        Ok(())
    })
}

// ============================================================================
// Pillar 2: JFNK & GPU Anderson Acceleration
// ============================================================================

struct CallbackNonlinearSystem<R> {
    dim: usize,
    eval_residual: LsApplyFn,
    eval_jvp: Option<LsJfnkJvpFn>,
    user_data: *mut c_void,
    _marker: core::marker::PhantomData<R>,
}

impl<R, F> NonlinearSystem<F> for CallbackNonlinearSystem<R>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval_residual(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        f_out: &mut DeviceVec<F>,
    ) -> CoreResult<()> {
        let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
        let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x);
        let mut f_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_mut(f_out);
        let status = (self.eval_residual)(
            &ctx_wrap as *const LsContext,
            &x_wrap as *const LsVec,
            &mut f_wrap as *mut LsVec,
            self.user_data,
        );
        if status == LS_OK {
            Ok(())
        } else {
            Err(LibreSparseError::DeviceError(format!(
                "JFNK eval_residual callback failed with status {status}"
            )))
        }
    }

    fn eval_jvp(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        v: &DeviceVec<F>,
        jv_out: &mut DeviceVec<F>,
    ) -> CoreResult<bool> {
        let Some(jvp_fn) = self.eval_jvp else {
            return Ok(false);
        };
        let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
        let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x);
        let v_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(v);
        let mut jv_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_mut(jv_out);
        let status = jvp_fn(
            &ctx_wrap as *const LsContext,
            &x_wrap as *const LsVec,
            &v_wrap as *const LsVec,
            &mut jv_wrap as *mut LsVec,
            self.user_data,
        );
        if status == LS_OK {
            Ok(true)
        } else {
            Err(LibreSparseError::DeviceError(format!(
                "JFNK eval_jvp callback failed with status {status}"
            )))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn jfnk_solve_impl<R, F>(
    ctx: &GpuContext,
    dim: usize,
    eval_residual: LsApplyFn,
    eval_jvp: Option<LsJfnkJvpFn>,
    precond: Option<&LsPrecond>,
    user_data: *mut c_void,
    x: &mut LsVec,
    config: &JfnkConfig,
) -> FfiResult<LsJfnkReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>> + VecBorrowWrap<R, F>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<F>>,
{
    let x_vec = x.borrow_typed_mut("ls_jfnk_solve x")?;
    let mut sys = CallbackNonlinearSystem {
        dim,
        eval_residual,
        eval_jvp,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    let report = if let Some(p_handle) = precond {
        let p = p_handle.borrow_typed("ls_jfnk_solve precond")?;
        JfnkSolver::solve(ctx.client(), &mut sys, p, x_vec, config)?
    } else {
        JfnkSolver::solve_unpreconditioned(ctx.client(), &mut sys, x_vec, config)?
    };
    Ok(report.into())
}

/// Solve a nonlinear system $F(x) = 0$ on GPU using Jacobian-Free Newton–Krylov (JFNK).
///
/// `eval_jvp` and `precond` may be `NULL` (defaults to finite-difference JVP and identity
/// preconditioning).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_jfnk_solve(
    ctx: *const LsContext,
    dim: usize,
    eval_residual: Option<LsApplyFn>,
    eval_jvp: Option<LsJfnkJvpFn>,
    precond: *const LsPrecond,
    user_data: *mut c_void,
    x: *mut LsVec,
    config: *const LsJfnkConfig,
    out_report: *mut LsJfnkReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let eval_residual = eval_residual.ok_or_else(|| FfiError::null("eval_residual"))?;
        let precond = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            JfnkConfig::default()
        } else {
            JfnkConfig::try_from(unsafe { *config })?
        };
        let dtype = x.dtype();
        let report = dispatch_ctx_dtype!(
            ctx,
            dtype,
            jfnk_solve_impl,
            dim,
            eval_residual,
            eval_jvp,
            precond,
            user_data,
            x,
            &cfg,
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = report };
        }
        Ok(())
    })
}

fn anderson_create_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    dim: usize,
    config: AndersonConfig,
) -> FfiResult<LsAnderson>
where
    LsAnderson: TypedRef<R, F, Target = AndersonAccelerator<F>>,
{
    let aa = AndersonAccelerator::new(ctx.client(), dim, config)?;
    Ok(LsAnderson::from_typed(aa))
}

/// Create a GPU Anderson Acceleration handle (`ls_anderson_t`) for fixed-point iteration `x = g(x)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_anderson_create(
    ctx: *const LsContext,
    dtype: LsDtype,
    dim: usize,
    config: *const LsAndersonConfig,
    out_handle: *mut *mut LsAnderson,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let cfg = if config.is_null() {
            AndersonConfig::default()
        } else {
            AndersonConfig::from(unsafe { *config })
        };
        let handle = dispatch_ctx_dtype!(ctx, dtype, anderson_create_impl, dim, cfg)?;
        unsafe { write_out_handle(out_handle, handle, "out_handle") }
    })
}

/// Reset the Anderson history buffer (keeps GPU allocations intact).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_anderson_reset(handle: *mut LsAnderson) -> LsStatus {
    ffi_exec(|| {
        let h = unsafe { mut_or_err(handle, "handle")? };
        match &mut h.inner {
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF32(a) => a.reset(),
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF64(a) => a.reset(),
            #[cfg(feature = "wgpu")]
            AndersonInner::WgpuF32(a) => a.reset(),
            #[cfg(feature = "wgpu")]
            AndersonInner::WgpuF64(a) => a.reset(),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            AndersonInner::_None => {}
        }
        Ok(())
    })
}

/// Query the number of active secant pairs currently stored in the Anderson history buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_anderson_depth(
    handle: *const LsAnderson,
    out_depth: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let h = unsafe { ref_or_err(handle, "handle")? };
        let out_depth = unsafe { mut_or_err(out_depth, "out_depth")? };
        *out_depth = match &h.inner {
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF32(a) => a.depth(),
            #[cfg(feature = "cuda")]
            AndersonInner::CudaF64(a) => a.depth(),
            #[cfg(feature = "wgpu")]
            AndersonInner::WgpuF32(a) => a.depth(),
            #[cfg(feature = "wgpu")]
            AndersonInner::WgpuF64(a) => a.depth(),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            AndersonInner::_None => 0,
        };
        Ok(())
    })
}

fn anderson_step_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    handle: &mut LsAnderson,
    x: &LsVec,
    g_x: &LsVec,
    x_next: &mut LsVec,
) -> FfiResult<f64>
where
    LsAnderson: TypedRef<R, F, Target = AndersonAccelerator<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let aa = handle.borrow_typed_mut("ls_anderson_step handle")?;
    let x_v = x.borrow_typed("ls_anderson_step x")?;
    let gx_v = g_x.borrow_typed("ls_anderson_step g_x")?;
    let xn_v = x_next.borrow_typed_mut("ls_anderson_step x_next")?;
    Ok(aa.step(ctx.client(), x_v, gx_v, xn_v)?)
}

/// Perform one GPU Anderson Acceleration step given `x` and `g_x = g(x)`, writing `x_next`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_anderson_step(
    ctx: *const LsContext,
    handle: *mut LsAnderson,
    x: *const LsVec,
    g_x: *const LsVec,
    x_next: *mut LsVec,
    out_residual: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let handle = unsafe { mut_or_err(handle, "handle")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let g_x = unsafe { ref_or_err(g_x, "g_x")? };
        let x_next = unsafe { mut_or_err(x_next, "x_next")? };
        let dtype = handle.dtype();
        let res = dispatch_ctx_dtype!(ctx, dtype, anderson_step_impl, handle, x, g_x, x_next)?;
        if !out_residual.is_null() {
            unsafe { *out_residual = res };
        }
        Ok(())
    })
}

fn anderson_solve_impl<R, F>(
    ctx: &GpuContext,
    handle: &mut LsAnderson,
    eval_g: LsApplyFn,
    user_data: *mut c_void,
    x: &mut LsVec,
) -> FfiResult<LsAndersonReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsAnderson: TypedRef<R, F, Target = AndersonAccelerator<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>> + VecBorrowWrap<R, F>,
{
    let aa = handle.borrow_typed_mut("ls_anderson_solve handle")?;
    let x_vec = x.borrow_typed_mut("ls_anderson_solve x")?;
    let report = aa.solve(
        ctx.client(),
        |client, x_in, g_out| {
            let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
            let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x_in);
            let mut g_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_mut(g_out);
            let status = eval_g(
                &ctx_wrap as *const LsContext,
                &x_wrap as *const LsVec,
                &mut g_wrap as *mut LsVec,
                user_data,
            );
            if status == LS_OK {
                Ok(())
            } else {
                Err(LibreSparseError::DeviceError(format!(
                    "Anderson eval_g callback failed with status {status}"
                )))
            }
        },
        x_vec,
    )?;
    Ok(report.into())
}

/// Run the full GPU Anderson-accelerated fixed-point loop `x = g(x)` until convergence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_anderson_solve(
    ctx: *const LsContext,
    handle: *mut LsAnderson,
    eval_g: Option<LsApplyFn>,
    user_data: *mut c_void,
    x: *mut LsVec,
    out_report: *mut LsAndersonReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let handle = unsafe { mut_or_err(handle, "handle")? };
        let eval_g = eval_g.ok_or_else(|| FfiError::null("eval_g"))?;
        let x = unsafe { mut_or_err(x, "x")? };
        let dtype = handle.dtype();
        let report = dispatch_ctx_dtype!(
            ctx,
            dtype,
            anderson_solve_impl,
            handle,
            eval_g,
            user_data,
            x
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = report };
        }
        Ok(())
    })
}

/// Destroy an `ls_anderson_t` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_anderson_destroy(handle: *mut LsAnderson) {
    unsafe { destroy_handle(handle) };
}

// ============================================================================
// Pillar 3: GPU ADMM Quadratic Programming Solver (`AdmmQpSolver`)
// ============================================================================

fn admm_qp_setup_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    p: &LsCsr,
    q: &LsVec,
    a: &LsCsr,
    l: &LsVec,
    u: &LsVec,
    config: AdmmQpConfig,
) -> FfiResult<LsAdmmQp>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
    LsAdmmQp: TypedRef<R, F, Target = AdmmQpSolver<F>>,
{
    let p_csr = p.borrow_typed("ls_admm_qp_setup P")?;
    let q_vec = q.borrow_typed("ls_admm_qp_setup q")?;
    let a_csr = a.borrow_typed("ls_admm_qp_setup A")?;
    let l_vec = l.borrow_typed("ls_admm_qp_setup l")?;
    let u_vec = u.borrow_typed("ls_admm_qp_setup u")?;
    let solver = AdmmQpSolver::setup(ctx.client(), p_csr, q_vec, a_csr, l_vec, u_vec, config)?;
    Ok(LsAdmmQp::from_typed(solver))
}

/// Set up a reusable GPU ADMM QP solver (`min 0.5 x^T P x + q^T x  s.t.  l <= A x <= u`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_admm_qp_setup(
    ctx: *const LsContext,
    p: *const LsCsr,
    q: *const LsVec,
    a: *const LsCsr,
    l: *const LsVec,
    u: *const LsVec,
    config: *const LsAdmmQpConfig,
    out_handle: *mut *mut LsAdmmQp,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let p = unsafe { ref_or_err(p, "p")? };
        let q = unsafe { ref_or_err(q, "q")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let l = unsafe { ref_or_err(l, "l")? };
        let u = unsafe { ref_or_err(u, "u")? };
        let cfg = if config.is_null() {
            AdmmQpConfig::default()
        } else {
            AdmmQpConfig::try_from(unsafe { *config })?
        };
        let dtype = p.dtype();
        let handle = dispatch_ctx_dtype!(ctx, dtype, admm_qp_setup_impl, p, q, a, l, u, cfg)?;
        unsafe { write_out_handle(out_handle, handle, "out_handle") }
    })
}

type AdmmQpSolveOutput = (Option<LsVec>, Option<LsVec>, Option<LsVec>, LsAdmmQpReport);

fn admm_qp_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    handle: &mut LsAdmmQp,
    want_x: bool,
    want_z: bool,
    want_y: bool,
) -> FfiResult<AdmmQpSolveOutput>
where
    LsAdmmQp: TypedRef<R, F, Target = AdmmQpSolver<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let solver = handle.borrow_typed_mut("ls_admm_qp_solve handle")?;
    let sol = solver.solve(ctx.client())?;
    let x_out = if want_x {
        Some(LsVec::from_typed(sol.x))
    } else {
        None
    };
    let z_out = if want_z {
        Some(LsVec::from_typed(sol.z))
    } else {
        None
    };
    let y_out = if want_y {
        Some(LsVec::from_typed(sol.y))
    } else {
        None
    };
    Ok((x_out, z_out, y_out, sol.report.into()))
}

/// Solve the configured QP on GPU. Any of `out_x`, `out_z`, `out_y`, `out_report` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_admm_qp_solve(
    ctx: *const LsContext,
    handle: *mut LsAdmmQp,
    out_x: *mut *mut LsVec,
    out_z: *mut *mut LsVec,
    out_y: *mut *mut LsVec,
    out_report: *mut LsAdmmQpReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let handle = unsafe { mut_or_err(handle, "handle")? };
        let dtype = handle.dtype();
        let (x_opt, z_opt, y_opt, report) = dispatch_ctx_dtype!(
            ctx,
            dtype,
            admm_qp_solve_impl,
            handle,
            !out_x.is_null(),
            !out_z.is_null(),
            !out_y.is_null(),
        )?;
        if let Some(xv) = x_opt {
            unsafe { write_out_handle(out_x, xv, "out_x")? };
        }
        if let Some(zv) = z_opt {
            unsafe { write_out_handle(out_z, zv, "out_z")? };
        }
        if let Some(yv) = y_opt {
            unsafe { write_out_handle(out_y, yv, "out_y")? };
        }
        if !out_report.is_null() {
            unsafe { *out_report = report };
        }
        Ok(())
    })
}

fn admm_qp_warm_start_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    handle: &mut LsAdmmQp,
    x0: Option<&LsVec>,
    y0: Option<&LsVec>,
) -> FfiResult<()>
where
    LsAdmmQp: TypedRef<R, F, Target = AdmmQpSolver<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let solver = handle.borrow_typed_mut("ls_admm_qp_warm_start handle")?;
    let x0_v = match x0 {
        Some(v) => Some(v.borrow_typed("ls_admm_qp_warm_start x0")?),
        None => None,
    };
    let y0_v = match y0 {
        Some(v) => Some(v.borrow_typed("ls_admm_qp_warm_start y0")?),
        None => None,
    };
    solver.warm_start(ctx.client(), x0_v, y0_v)?;
    Ok(())
}

/// Warm-start the primal and/or dual iterates on GPU (`x0` and/or `y0` may be `NULL`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_admm_qp_warm_start(
    ctx: *const LsContext,
    handle: *mut LsAdmmQp,
    x0: *const LsVec,
    y0: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let handle = unsafe { mut_or_err(handle, "handle")? };
        let x0_opt = if x0.is_null() {
            None
        } else {
            Some(unsafe { &*x0 })
        };
        let y0_opt = if y0.is_null() {
            None
        } else {
            Some(unsafe { &*y0 })
        };
        let dtype = handle.dtype();
        dispatch_ctx_dtype!(ctx, dtype, admm_qp_warm_start_impl, handle, x0_opt, y0_opt)
    })
}

fn admm_qp_reset_state_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    handle: &mut LsAdmmQp,
) -> FfiResult<()>
where
    LsAdmmQp: TypedRef<R, F, Target = AdmmQpSolver<F>>,
{
    let solver = handle.borrow_typed_mut("ls_admm_qp_reset_state handle")?;
    solver.reset_state(ctx.client());
    Ok(())
}

/// Reset primal/dual iterates to zero on GPU without touching the cached KKT factorization.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_admm_qp_reset_state(
    ctx: *const LsContext,
    handle: *mut LsAdmmQp,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let handle = unsafe { mut_or_err(handle, "handle")? };
        let dtype = handle.dtype();
        dispatch_ctx_dtype!(ctx, dtype, admm_qp_reset_state_impl, handle)
    })
}

fn admm_qp_update_q_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    handle: &mut LsAdmmQp,
    new_q: &LsVec,
) -> FfiResult<()>
where
    LsAdmmQp: TypedRef<R, F, Target = AdmmQpSolver<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let solver = handle.borrow_typed_mut("ls_admm_qp_update_q handle")?;
    let q_v = new_q.borrow_typed("ls_admm_qp_update_q new_q")?;
    solver.update_q(ctx.client(), q_v)?;
    Ok(())
}

/// Update the linear objective vector `q` on GPU (zero KKT refactorization).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_admm_qp_update_q(
    ctx: *const LsContext,
    handle: *mut LsAdmmQp,
    new_q: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let handle = unsafe { mut_or_err(handle, "handle")? };
        let new_q = unsafe { ref_or_err(new_q, "new_q")? };
        let dtype = handle.dtype();
        dispatch_ctx_dtype!(ctx, dtype, admm_qp_update_q_impl, handle, new_q)
    })
}

fn admm_qp_update_bounds_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    handle: &mut LsAdmmQp,
    new_l: &LsVec,
    new_u: &LsVec,
) -> FfiResult<()>
where
    LsAdmmQp: TypedRef<R, F, Target = AdmmQpSolver<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let solver = handle.borrow_typed_mut("ls_admm_qp_update_bounds handle")?;
    let l_v = new_l.borrow_typed("ls_admm_qp_update_bounds new_l")?;
    let u_v = new_u.borrow_typed("ls_admm_qp_update_bounds new_u")?;
    solver.update_bounds(ctx.client(), l_v, u_v)?;
    Ok(())
}

/// Update constraint bounds `(l, u)` on GPU (zero KKT refactorization when constraint classes match).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_admm_qp_update_bounds(
    ctx: *const LsContext,
    handle: *mut LsAdmmQp,
    new_l: *const LsVec,
    new_u: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let handle = unsafe { mut_or_err(handle, "handle")? };
        let new_l = unsafe { ref_or_err(new_l, "new_l")? };
        let new_u = unsafe { ref_or_err(new_u, "new_u")? };
        let dtype = handle.dtype();
        dispatch_ctx_dtype!(ctx, dtype, admm_qp_update_bounds_impl, handle, new_l, new_u)
    })
}

/// Destroy an `ls_admm_qp_t` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_admm_qp_destroy(handle: *mut LsAdmmQp) {
    unsafe { destroy_handle(handle) };
}
