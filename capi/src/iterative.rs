//! Preconditioners (`ls_precond_*`), `CsrTransposePair`, and Krylov iterative solvers
//! (`PCG`, `CGNR`, `BiCGSTAB`, `GMRES`, `MINRES`) with both CSR and zero-copy C callback operators.

use core::ffi::c_void;

use libresparse_core::{
    Backend, BlockJacobiPreconditioner, ComputeClient, CsrMatrix, CsrTransposePair, DeviceVec,
    GmresConfig, GpuContext, Ic0Preconditioner, IdentityPreconditioner, Ilu0Preconditioner,
    IterativeConfig, JacobiPreconditioner, LibreSparseError, LinearOperator, Preconditioner,
    RectangularOperator, Result as CoreResult, bicgstab_solve, cgnr_solve, csr_cast_values,
    gmres_solve, minres_solve, pcg_solve,
};

use crate::error::{
    FfiError, FfiResult, LS_OK, LsStatus, destroy_handle, ffi_exec, mut_or_err, ref_or_err,
    slice_or_err, write_out_handle,
};
use crate::types::{
    CallbackOp, ContextBuild, FfiScalar, LsApplyFn, LsContext, LsCsr, LsCsrTransposePair, LsDtype,
    LsGmresConfig, LsIterativeConfig, LsPrecond, LsSolveReport, LsVec, PrecondInner, TypedRef,
    VecBorrowWrap,
};

// ============================================================================
// Callback Operator Adapters (Zero-Copy Borrowed `LsVec` Stack Wrappers)
// ============================================================================

struct CallbackLinearOp {
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
}

impl<R, F> LinearOperator<R, F> for CallbackLinearOp
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
{
    fn nrows(&self) -> usize {
        self.dim
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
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

struct CallbackRectOp {
    nrows: usize,
    ncols: usize,
    apply_fn: LsApplyFn,
    apply_t_fn: LsApplyFn,
    user_data: *mut c_void,
}

impl<R, F> RectangularOperator<R, F> for CallbackRectOp
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
{
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn ncols(&self) -> usize {
        self.ncols
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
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
                "user forward operator callback failed with status {status}"
            )))
        }
    }

    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
        let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
        let x_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(x);
        let mut y_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_mut(y);
        let status = (self.apply_t_fn)(
            &ctx_wrap as *const LsContext,
            &x_wrap as *const LsVec,
            &mut y_wrap as *mut LsVec,
            self.user_data,
        );
        if status == LS_OK {
            Ok(())
        } else {
            Err(LibreSparseError::DeviceError(format!(
                "user transpose operator callback failed with status {status}"
            )))
        }
    }
}

// ============================================================================
// Preconditioners (`ls_precond_*`)
// ============================================================================

fn precond_identity_impl<R: Backend, F: FfiScalar>(_ctx: &GpuContext<R>) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    Ok(LsPrecond::from_typed(PrecondInner::Identity(
        IdentityPreconditioner,
    )))
}

fn precond_jacobi_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_precond_jacobi_from_csr")?;
    Ok(LsPrecond::from_typed(PrecondInner::Jacobi(
        JacobiPreconditioner::from_csr(ctx, am)?,
    )))
}

fn precond_jacobi_diag_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    diag: &LsVec,
) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let dv = diag.borrow_typed("ls_precond_jacobi_from_diag")?;
    Ok(LsPrecond::from_typed(PrecondInner::Jacobi(
        JacobiPreconditioner::from_diagonal(ctx, dv)?,
    )))
}

fn precond_ic0_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_precond_ic0_from_csr")?;
    Ok(LsPrecond::from_typed(PrecondInner::Ic0(Box::new(
        Ic0Preconditioner::from_csr(ctx, am)?,
    ))))
}

fn precond_ilu0_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_precond_ilu0_from_csr")?;
    Ok(LsPrecond::from_typed(PrecondInner::Ilu0(Box::new(
        Ilu0Preconditioner::from_csr(ctx, am)?,
    ))))
}

fn precond_block_jacobi_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    block_size: usize,
) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_precond_block_jacobi_from_csr")?;
    Ok(LsPrecond::from_typed(PrecondInner::BlockJacobi(
        BlockJacobiPreconditioner::from_csr(ctx, am, block_size)?,
    )))
}

fn precond_callback_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
) -> FfiResult<LsPrecond>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    Ok(LsPrecond::from_typed(PrecondInner::Callback(CallbackOp {
        apply_fn,
        user_data,
    })))
}

fn precond_refactorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    precond: &mut LsPrecond,
    a: &LsCsr,
) -> FfiResult<()>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let p = precond.borrow_typed_mut("ls_precond_refactorize")?;
    let am = a.borrow_typed("ls_precond_refactorize")?;
    match p {
        PrecondInner::Jacobi(j) => {
            *j = JacobiPreconditioner::from_csr(ctx, am)?;
            Ok(())
        }
        PrecondInner::Ic0(ic0) => {
            ic0.refactorize(ctx, am)?;
            Ok(())
        }
        PrecondInner::Ilu0(ilu0) => {
            ilu0.refactorize(ctx, am)?;
            Ok(())
        }
        PrecondInner::BlockJacobi(bj) => {
            bj.refactorize(ctx, am)?;
            Ok(())
        }
        PrecondInner::Identity(_)
        | PrecondInner::Callback(_)
        | PrecondInner::Amg(_)
        | PrecondInner::Iluk(_)
        | PrecondInner::Ick(_)
        | PrecondInner::Ilut(_)
        | PrecondInner::ParIlu0(_)
        | PrecondInner::ParIc0(_)
        | PrecondInner::Spai(_)
        | PrecondInner::Ainv(_)
        | PrecondInner::Schwarz(_)
        | PrecondInner::Nystrom(_) => Err(FfiError::invalid(
            "ls_precond_refactorize is only supported for Jacobi, IC(0), ILU(0), and BlockJacobi preconditioners",
        )),
    }
}

fn precond_apply_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    precond: &LsPrecond,
    r: &LsVec,
    z: &mut LsVec,
) -> FfiResult<()>
where
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
    LsContext: ContextBuild<R>,
{
    let p = precond.borrow_typed("ls_precond_apply")?;
    let rv = r.borrow_typed("ls_precond_apply")?;
    let zv = z.borrow_typed_mut("ls_precond_apply")?;
    p.apply(ctx, rv, zv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_identity(
    ctx: *const LsContext,
    dtype: LsDtype,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let p = dispatch_ctx_dtype!(ctx, dtype, precond_identity_impl)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_jacobi_from_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_jacobi_csr_impl, a)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_jacobi_from_diag(
    ctx: *const LsContext,
    diag: *const LsVec,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let diag = unsafe { ref_or_err(diag, "diag") }?;
        let p = dispatch_ctx_dtype!(ctx, diag.dtype(), precond_jacobi_diag_impl, diag)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_ic0_from_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_ic0_impl, a)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_ilu0_from_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_ilu0_impl, a)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_block_jacobi_from_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    block_size: usize,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), precond_block_jacobi_impl, a, block_size)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_from_callback(
    ctx: *const LsContext,
    dtype: LsDtype,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    out_precond: *mut *mut LsPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let f = apply_fn.ok_or_else(|| FfiError::null("apply_fn"))?;
        let p = dispatch_ctx_dtype!(ctx, dtype, precond_callback_impl, f, user_data)?;
        unsafe { write_out_handle(out_precond, p, "out_precond") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_refactorize(
    ctx: *const LsContext,
    precond: *mut LsPrecond,
    a: *const LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let precond = unsafe { mut_or_err(precond, "precond") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, precond.dtype(), precond_refactorize_impl, precond, a)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_apply(
    ctx: *const LsContext,
    precond: *const LsPrecond,
    r: *const LsVec,
    z: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let precond = unsafe { ref_or_err(precond, "precond") }?;
        let r = unsafe { ref_or_err(r, "r") }?;
        let z = unsafe { mut_or_err(z, "z") }?;
        dispatch_ctx_dtype!(ctx, precond.dtype(), precond_apply_impl, precond, r, z)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_precond_destroy(precond: *mut LsPrecond) {
    unsafe { destroy_handle(precond) };
}

// ============================================================================
// CsrTransposePair (`ls_csr_transpose_pair_*`) for CGNR / Normal Equations
// ============================================================================

fn pair_from_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
) -> FfiResult<LsCsrTransposePair>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsCsrTransposePair: TypedRef<R, F, Target = CsrTransposePair<R, F>>,
{
    let am = a.borrow_typed("ls_csr_transpose_pair_from_csr")?;
    // Clone values handle while reusing index structure cheaply via same-dtype cast
    let owned = csr_cast_values::<R, F, F>(ctx, am);
    Ok(LsCsrTransposePair::from_typed(CsrTransposePair::new(
        ctx, owned,
    )?))
}

fn pair_update_values_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    pair: &mut LsCsrTransposePair,
    values: &[F],
) -> FfiResult<()>
where
    LsCsrTransposePair: TypedRef<R, F, Target = CsrTransposePair<R, F>>,
{
    let p = pair.borrow_typed_mut("ls_csr_transpose_pair_update_values")?;
    p.update_values(ctx, values)?;
    Ok(())
}

fn pair_update_values_device_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    pair: &mut LsCsrTransposePair,
    values: &LsVec,
) -> FfiResult<()>
where
    LsCsrTransposePair: TypedRef<R, F, Target = CsrTransposePair<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let p = pair.borrow_typed_mut("ls_csr_transpose_pair_update_values_device")?;
    let vv = values.borrow_typed("ls_csr_transpose_pair_update_values_device")?;
    p.update_values_device(ctx, vv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_transpose_pair_from_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_pair: *mut *mut LsCsrTransposePair,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), pair_from_csr_impl, a)?;
        unsafe { write_out_handle(out_pair, p, "out_pair") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_transpose_pair_update_values_f64(
    ctx: *const LsContext,
    pair: *mut LsCsrTransposePair,
    values: *const f64,
    nnz: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let pair = unsafe { mut_or_err(pair, "pair") }?;
        let slice = unsafe { slice_or_err(values, nnz, "values") }?;
        fn run<R: Backend>(
            c: &GpuContext<R>,
            p: &mut LsCsrTransposePair,
            v: &[f64],
        ) -> FfiResult<()>
        where
            LsCsrTransposePair: TypedRef<R, f64, Target = CsrTransposePair<R, f64>>,
        {
            pair_update_values_impl::<R, f64>(c, p, v)
        }
        dispatch_ctx!(ctx, run, pair, slice)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_transpose_pair_update_values_f32(
    ctx: *const LsContext,
    pair: *mut LsCsrTransposePair,
    values: *const f32,
    nnz: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let pair = unsafe { mut_or_err(pair, "pair") }?;
        let slice = unsafe { slice_or_err(values, nnz, "values") }?;
        fn run<R: Backend>(
            c: &GpuContext<R>,
            p: &mut LsCsrTransposePair,
            v: &[f32],
        ) -> FfiResult<()>
        where
            LsCsrTransposePair: TypedRef<R, f32, Target = CsrTransposePair<R, f32>>,
        {
            pair_update_values_impl::<R, f32>(c, p, v)
        }
        dispatch_ctx!(ctx, run, pair, slice)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_transpose_pair_update_values_device(
    ctx: *const LsContext,
    pair: *mut LsCsrTransposePair,
    values: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let pair = unsafe { mut_or_err(pair, "pair") }?;
        let values = unsafe { ref_or_err(values, "values") }?;
        dispatch_ctx_dtype!(
            ctx,
            pair.dtype(),
            pair_update_values_device_impl,
            pair,
            values
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_transpose_pair_destroy(pair: *mut LsCsrTransposePair) {
    unsafe { destroy_handle(pair) };
}

// ============================================================================
// Iterative Solver Helpers & Exports (PCG, CGNR, BiCGSTAB, GMRES, MINRES)
// ============================================================================

fn read_iter_cfg(config: *const LsIterativeConfig) -> IterativeConfig {
    if config.is_null() {
        IterativeConfig::default()
    } else {
        IterativeConfig::from(unsafe { *config })
    }
}

fn read_gmres_cfg(config: *const LsGmresConfig) -> GmresConfig {
    if config.is_null() {
        GmresConfig::default()
    } else {
        GmresConfig::from(unsafe { *config })
    }
}

fn opt_precond<'a, R, F>(
    precond: Option<&'a LsPrecond>,
    ctx_name: &str,
) -> FfiResult<Option<&'a PrecondInner<R, F>>>
where
    R: Backend,
    F: FfiScalar,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
{
    match precond {
        Some(p) => Ok(Some(p.borrow_typed(ctx_name)?)),
        None => Ok(None),
    }
}

// --- PCG ---

fn pcg_csr_impl<R, F>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let am = a.borrow_typed("ls_pcg_solve")?;
    let bv = b.borrow_typed("ls_pcg_solve")?;
    let xv = x.borrow_typed_mut("ls_pcg_solve")?;
    let rep = match opt_precond::<R, F>(precond, "ls_pcg_solve")? {
        Some(p) => pcg_solve(ctx, am, p, bv, xv, cfg)?,
        None => pcg_solve(ctx, am, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

#[allow(clippy::too_many_arguments)]
fn pcg_cb_impl<R, F>(
    ctx: &GpuContext<R>,
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let op = CallbackLinearOp {
        dim,
        apply_fn,
        user_data,
    };
    let bv = b.borrow_typed("ls_pcg_solve_callback")?;
    let xv = x.borrow_typed_mut("ls_pcg_solve_callback")?;
    let rep = match opt_precond::<R, F>(precond, "ls_pcg_solve_callback")? {
        Some(p) => pcg_solve(ctx, &op, p, bv, xv, cfg)?,
        None => pcg_solve(ctx, &op, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

// --- CGNR ---

#[allow(clippy::too_many_arguments)]
fn cgnr_pair_impl<R, F>(
    ctx: &GpuContext<R>,
    pair: &LsCsrTransposePair,
    diag_damping: Option<&LsVec>,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsCsrTransposePair: TypedRef<R, F, Target = CsrTransposePair<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let op = pair.borrow_typed("ls_cgnr_solve")?;
    let damp = match diag_damping {
        Some(d) => Some(d.borrow_typed("ls_cgnr_solve")?),
        None => None,
    };
    let bv = b.borrow_typed("ls_cgnr_solve")?;
    let xv = x.borrow_typed_mut("ls_cgnr_solve")?;
    let rep = match opt_precond::<R, F>(precond, "ls_cgnr_solve")? {
        Some(p) => cgnr_solve(ctx, op, damp, p, bv, xv, cfg)?,
        None => cgnr_solve(ctx, op, damp, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

#[allow(clippy::too_many_arguments)]
fn cgnr_cb_impl<R, F>(
    ctx: &GpuContext<R>,
    nrows: usize,
    ncols: usize,
    apply_fn: LsApplyFn,
    apply_t_fn: LsApplyFn,
    user_data: *mut c_void,
    diag_damping: Option<&LsVec>,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let op = CallbackRectOp {
        nrows,
        ncols,
        apply_fn,
        apply_t_fn,
        user_data,
    };
    let damp = match diag_damping {
        Some(d) => Some(d.borrow_typed("ls_cgnr_solve_callback")?),
        None => None,
    };
    let bv = b.borrow_typed("ls_cgnr_solve_callback")?;
    let xv = x.borrow_typed_mut("ls_cgnr_solve_callback")?;
    let rep = match opt_precond::<R, F>(precond, "ls_cgnr_solve_callback")? {
        Some(p) => cgnr_solve(ctx, &op, damp, p, bv, xv, cfg)?,
        None => cgnr_solve(ctx, &op, damp, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

// --- BiCGSTAB ---

fn bicgstab_csr_impl<R, F>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let am = a.borrow_typed("ls_bicgstab_solve")?;
    let bv = b.borrow_typed("ls_bicgstab_solve")?;
    let xv = x.borrow_typed_mut("ls_bicgstab_solve")?;
    let rep = match opt_precond::<R, F>(precond, "ls_bicgstab_solve")? {
        Some(p) => bicgstab_solve(ctx, am, p, bv, xv, cfg)?,
        None => bicgstab_solve(ctx, am, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

#[allow(clippy::too_many_arguments)]
fn bicgstab_cb_impl<R, F>(
    ctx: &GpuContext<R>,
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let op = CallbackLinearOp {
        dim,
        apply_fn,
        user_data,
    };
    let bv = b.borrow_typed("ls_bicgstab_solve_callback")?;
    let xv = x.borrow_typed_mut("ls_bicgstab_solve_callback")?;
    let rep = match opt_precond::<R, F>(precond, "ls_bicgstab_solve_callback")? {
        Some(p) => bicgstab_solve(ctx, &op, p, bv, xv, cfg)?,
        None => bicgstab_solve(ctx, &op, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

// --- GMRES ---

fn gmres_csr_impl<R, F>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &GmresConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let am = a.borrow_typed("ls_gmres_solve")?;
    let bv = b.borrow_typed("ls_gmres_solve")?;
    let xv = x.borrow_typed_mut("ls_gmres_solve")?;
    let rep = match opt_precond::<R, F>(precond, "ls_gmres_solve")? {
        Some(p) => gmres_solve(ctx, am, p, bv, xv, cfg)?,
        None => gmres_solve(ctx, am, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

#[allow(clippy::too_many_arguments)]
fn gmres_cb_impl<R, F>(
    ctx: &GpuContext<R>,
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &GmresConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let op = CallbackLinearOp {
        dim,
        apply_fn,
        user_data,
    };
    let bv = b.borrow_typed("ls_gmres_solve_callback")?;
    let xv = x.borrow_typed_mut("ls_gmres_solve_callback")?;
    let rep = match opt_precond::<R, F>(precond, "ls_gmres_solve_callback")? {
        Some(p) => gmres_solve(ctx, &op, p, bv, xv, cfg)?,
        None => gmres_solve(ctx, &op, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

// --- MINRES ---

fn minres_csr_impl<R, F>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let am = a.borrow_typed("ls_minres_solve")?;
    let bv = b.borrow_typed("ls_minres_solve")?;
    let xv = x.borrow_typed_mut("ls_minres_solve")?;
    let rep = match opt_precond::<R, F>(precond, "ls_minres_solve")? {
        Some(p) => minres_solve(ctx, am, p, bv, xv, cfg)?,
        None => minres_solve(ctx, am, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

#[allow(clippy::too_many_arguments)]
fn minres_cb_impl<R, F>(
    ctx: &GpuContext<R>,
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    precond: Option<&LsPrecond>,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsPrecond: TypedRef<R, F, Target = PrecondInner<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>> + VecBorrowWrap<R, F>,
{
    let op = CallbackLinearOp {
        dim,
        apply_fn,
        user_data,
    };
    let bv = b.borrow_typed("ls_minres_solve_callback")?;
    let xv = x.borrow_typed_mut("ls_minres_solve_callback")?;
    let rep = match opt_precond::<R, F>(precond, "ls_minres_solve_callback")? {
        Some(p) => minres_solve(ctx, &op, p, bv, xv, cfg)?,
        None => minres_solve(ctx, &op, &IdentityPreconditioner, bv, xv, cfg)?,
    };
    Ok(rep.into())
}

// --- Exported C Functions ---

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_pcg_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIterativeConfig,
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
        let cfg = read_iter_cfg(config);
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), pcg_csr_impl, a, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_pcg_solve_callback(
    ctx: *const LsContext,
    dtype: LsDtype,
    dim: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let f = apply_fn.ok_or_else(|| FfiError::null("apply_fn"))?;
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = read_iter_cfg(config);
        let rep =
            dispatch_ctx_dtype!(ctx, dtype, pcg_cb_impl, dim, f, user_data, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cgnr_solve(
    ctx: *const LsContext,
    pair: *const LsCsrTransposePair,
    diag_damping: *const LsVec,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let pair = unsafe { ref_or_err(pair, "pair") }?;
        let damp = if diag_damping.is_null() {
            None
        } else {
            Some(unsafe { &*diag_damping })
        };
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = read_iter_cfg(config);
        let rep =
            dispatch_ctx_dtype!(ctx, pair.dtype(), cgnr_pair_impl, pair, damp, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cgnr_solve_callback(
    ctx: *const LsContext,
    dtype: LsDtype,
    nrows: usize,
    ncols: usize,
    apply_fn: Option<LsApplyFn>,
    apply_t_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    diag_damping: *const LsVec,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let f = apply_fn.ok_or_else(|| FfiError::null("apply_fn"))?;
        let ft = apply_t_fn.ok_or_else(|| FfiError::null("apply_t_fn"))?;
        let damp = if diag_damping.is_null() {
            None
        } else {
            Some(unsafe { &*diag_damping })
        };
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = read_iter_cfg(config);
        let rep = dispatch_ctx_dtype!(
            ctx,
            dtype,
            cgnr_cb_impl,
            nrows,
            ncols,
            f,
            ft,
            user_data,
            damp,
            p,
            b,
            x,
            &cfg
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_bicgstab_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIterativeConfig,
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
        let cfg = read_iter_cfg(config);
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), bicgstab_csr_impl, a, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_bicgstab_solve_callback(
    ctx: *const LsContext,
    dtype: LsDtype,
    dim: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let f = apply_fn.ok_or_else(|| FfiError::null("apply_fn"))?;
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = read_iter_cfg(config);
        let rep = dispatch_ctx_dtype!(
            ctx,
            dtype,
            bicgstab_cb_impl,
            dim,
            f,
            user_data,
            p,
            b,
            x,
            &cfg
        )?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gmres_solve(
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
        let cfg = read_gmres_cfg(config);
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), gmres_csr_impl, a, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gmres_solve_callback(
    ctx: *const LsContext,
    dtype: LsDtype,
    dim: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsGmresConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let f = apply_fn.ok_or_else(|| FfiError::null("apply_fn"))?;
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = read_gmres_cfg(config);
        let rep =
            dispatch_ctx_dtype!(ctx, dtype, gmres_cb_impl, dim, f, user_data, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_minres_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIterativeConfig,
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
        let cfg = read_iter_cfg(config);
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), minres_csr_impl, a, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_minres_solve_callback(
    ctx: *const LsContext,
    dtype: LsDtype,
    dim: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    precond: *const LsPrecond,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let f = apply_fn.ok_or_else(|| FfiError::null("apply_fn"))?;
        let p = if precond.is_null() {
            None
        } else {
            Some(unsafe { &*precond })
        };
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = read_iter_cfg(config);
        let rep =
            dispatch_ctx_dtype!(ctx, dtype, minres_cb_impl, dim, f, user_data, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}
