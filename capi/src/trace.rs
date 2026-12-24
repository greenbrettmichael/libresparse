//! C-ABI exports for GPU stochastic trace and diagonal estimation (`Hutch++`, implicit
//! matrix-function `Hutch++` via SLQ / `expmv`, `XTrace`, and `XDiag`).

use core::ffi::{c_int, c_void};

use libresparse_core::{
    Backend, Client, CsrMatrix, CsrTransposePair, DenseMatrix, DeviceVec, ExpmvConfig, GpuContext,
    HutchppConfig, LibreSparseError, LinearOperator, MatrixFunTraceConfig, MatrixFunction,
    Result as CoreResult, XTraceConfig, hutchpp_trace, hutchpp_trace_expmv, hutchpp_trace_fun,
    xtrace, xtrace_diag, xtrace_diag_nonsym,
};

use crate::error::{
    FfiError, FfiResult, LS_OK, LsStatus, ffi_exec, mut_or_err, ref_or_err, write_out_handle,
};
use crate::types::{
    ContextBuild, FfiScalar, LsApplyFn, LsContext, LsCsr, LsDense, LsDtype, LsExpmvConfig,
    LsHutchppConfig, LsMatfunKind, LsMatfunTraceConfig, LsTraceResult, LsVec, LsXTraceConfig,
    TypedRef, VecBorrowWrap, parse_dtype, parse_matfun_kind,
};

// ============================================================================
// Matrix-Free Callback Operator Adapter
// ============================================================================

struct TraceCallbackOp<R> {
    dim: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    _marker: core::marker::PhantomData<R>,
}

impl<R, F> LinearOperator<F> for TraceCallbackOp<R>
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
// Typed Helper Implementations
// ============================================================================

fn hutchpp_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    cfg: &HutchppConfig,
) -> FfiResult<LsTraceResult>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let am = a.borrow_typed("ls_hutchpp_trace_csr")?;
    Ok(hutchpp_trace(ctx, am, cfg)?.into())
}

fn hutchpp_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    cfg: &HutchppConfig,
) -> FfiResult<LsTraceResult>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let am = a.borrow_typed("ls_hutchpp_trace_dense")?;
    Ok(hutchpp_trace(ctx, am, cfg)?.into())
}

fn hutchpp_op_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    n: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    cfg: &HutchppConfig,
) -> FfiResult<LsTraceResult>
where
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
{
    let op = TraceCallbackOp {
        dim: n,
        apply_fn,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    Ok(hutchpp_trace(ctx, &op, cfg)?.into())
}

fn hutchpp_fun_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    func: MatrixFunction,
    cfg: &MatrixFunTraceConfig,
) -> FfiResult<LsTraceResult>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let am = a.borrow_typed("ls_hutchpp_trace_fun_csr")?;
    Ok(hutchpp_trace_fun(ctx, am, func, cfg)?.into())
}

fn hutchpp_fun_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    func: MatrixFunction,
    cfg: &MatrixFunTraceConfig,
) -> FfiResult<LsTraceResult>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let am = a.borrow_typed("ls_hutchpp_trace_fun_dense")?;
    Ok(hutchpp_trace_fun(ctx, am, func, cfg)?.into())
}

fn hutchpp_expmv_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    t: f64,
    symmetric: bool,
    expmv_cfg: &ExpmvConfig,
    hpp_cfg: &HutchppConfig,
) -> FfiResult<LsTraceResult>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let am = a.borrow_typed("ls_hutchpp_trace_expmv_csr")?;
    Ok(hutchpp_trace_expmv(ctx, am, t, symmetric, expmv_cfg, hpp_cfg)?.into())
}

fn hutchpp_expmv_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    t: f64,
    symmetric: bool,
    expmv_cfg: &ExpmvConfig,
    hpp_cfg: &HutchppConfig,
) -> FfiResult<LsTraceResult>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let am = a.borrow_typed("ls_hutchpp_trace_expmv_dense")?;
    Ok(hutchpp_trace_expmv(ctx, am, t, symmetric, expmv_cfg, hpp_cfg)?.into())
}

fn xtrace_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    cfg: &XTraceConfig,
) -> FfiResult<LsTraceResult>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
{
    let am = a.borrow_typed("ls_xtrace_csr")?;
    Ok(xtrace(ctx, am, cfg)?.into())
}

fn xtrace_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    cfg: &XTraceConfig,
) -> FfiResult<LsTraceResult>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
{
    let am = a.borrow_typed("ls_xtrace_dense")?;
    Ok(xtrace(ctx, am, cfg)?.into())
}

fn xtrace_op_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    n: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    cfg: &XTraceConfig,
) -> FfiResult<LsTraceResult>
where
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
{
    let op = TraceCallbackOp {
        dim: n,
        apply_fn,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    Ok(xtrace(ctx, &op, cfg)?.into())
}

fn xtrace_diag_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    cfg: &XTraceConfig,
) -> FfiResult<(LsTraceResult, LsVec, LsVec)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let am = a.borrow_typed("ls_xtrace_diag_csr")?;
    let res = xtrace_diag(ctx, am, cfg)?;
    let tr = LsTraceResult {
        trace: res.trace,
        std_error: res.trace_std_error,
        low_rank_trace: 0.0,
        residual_trace: 0.0,
        matvecs: res.matvecs,
        sketch_rank: res.sketch_rank,
    };
    Ok((
        tr,
        LsVec::from_typed(res.diag),
        LsVec::from_typed(res.diag_std_error),
    ))
}

fn xtrace_diag_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    cfg: &XTraceConfig,
) -> FfiResult<(LsTraceResult, LsVec, LsVec)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let am = a.borrow_typed("ls_xtrace_diag_dense")?;
    let res = xtrace_diag(ctx, am, cfg)?;
    let tr = LsTraceResult {
        trace: res.trace,
        std_error: res.trace_std_error,
        low_rank_trace: 0.0,
        residual_trace: 0.0,
        matvecs: res.matvecs,
        sketch_rank: res.sketch_rank,
    };
    Ok((
        tr,
        LsVec::from_typed(res.diag),
        LsVec::from_typed(res.diag_std_error),
    ))
}

fn xtrace_diag_op_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    n: usize,
    apply_fn: LsApplyFn,
    user_data: *mut c_void,
    cfg: &XTraceConfig,
) -> FfiResult<(LsTraceResult, LsVec, LsVec)>
where
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F> + TypedRef<R, F, Target = DeviceVec<F>>,
{
    let op = TraceCallbackOp {
        dim: n,
        apply_fn,
        user_data,
        _marker: core::marker::PhantomData::<R>,
    };
    let res = xtrace_diag(ctx, &op, cfg)?;
    let tr = LsTraceResult {
        trace: res.trace,
        std_error: res.trace_std_error,
        low_rank_trace: 0.0,
        residual_trace: 0.0,
        matvecs: res.matvecs,
        sketch_rank: res.sketch_rank,
    };
    Ok((
        tr,
        LsVec::from_typed(res.diag),
        LsVec::from_typed(res.diag_std_error),
    ))
}

fn xtrace_diag_nonsym_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsDense,
    cfg: &XTraceConfig,
) -> FfiResult<(LsTraceResult, LsVec, LsVec)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let am = a.borrow_typed("ls_xtrace_diag_nonsym_dense")?;
    let res = xtrace_diag_nonsym(ctx, am, cfg)?;
    let tr = LsTraceResult {
        trace: res.trace,
        std_error: res.trace_std_error,
        low_rank_trace: 0.0,
        residual_trace: 0.0,
        matvecs: res.matvecs,
        sketch_rank: res.sketch_rank,
    };
    Ok((
        tr,
        LsVec::from_typed(res.diag),
        LsVec::from_typed(res.diag_std_error),
    ))
}

fn xtrace_diag_nonsym_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext,
    a: &LsCsr,
    cfg: &XTraceConfig,
) -> FfiResult<(LsTraceResult, LsVec, LsVec)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<F>>,
{
    let am = a.borrow_typed("ls_xtrace_diag_nonsym_csr")?;
    let pair = CsrTransposePair::new(ctx, am.clone_device(ctx))?;
    let res = xtrace_diag_nonsym(ctx, &pair, cfg)?;
    let tr = LsTraceResult {
        trace: res.trace,
        std_error: res.trace_std_error,
        low_rank_trace: 0.0,
        residual_trace: 0.0,
        matvecs: res.matvecs,
        sketch_rank: res.sketch_rank,
    };
    Ok((
        tr,
        LsVec::from_typed(res.diag),
        LsVec::from_typed(res.diag_std_error),
    ))
}

unsafe fn write_xtrace_diag_outputs(
    tr: LsTraceResult,
    diag: LsVec,
    diag_se: LsVec,
    out_result: *mut LsTraceResult,
    out_diag: *mut *mut LsVec,
    out_diag_se: *mut *mut LsVec,
) -> FfiResult<()> {
    if !out_result.is_null() {
        unsafe { *out_result = tr };
    }
    if !out_diag.is_null() {
        unsafe { write_out_handle(out_diag, diag, "out_diag")? };
    }
    if !out_diag_se.is_null() {
        unsafe { write_out_handle(out_diag_se, diag_se, "out_diag_se")? };
    }
    Ok(())
}

// ============================================================================
// C-ABI Exports
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hutchpp_trace_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsHutchppConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = HutchppConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(ctx, a.dtype(), hutchpp_csr_impl, a, &cfg)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hutchpp_trace_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsHutchppConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = HutchppConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(ctx, a.dtype(), hutchpp_dense_impl, a, &cfg)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hutchpp_trace_op(
    ctx: *const LsContext,
    dtype: LsDtype,
    n: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    config: *const LsHutchppConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dt = parse_dtype(dtype)?;
        let apply_fn = apply_fn.ok_or_else(|| FfiError::invalid("apply_fn must not be NULL"))?;
        let cfg = HutchppConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(ctx, dt, hutchpp_op_impl, n, apply_fn, user_data, &cfg)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hutchpp_trace_fun_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    func_kind: LsMatfunKind,
    param: f64,
    config: *const LsMatfunTraceConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let func = parse_matfun_kind(func_kind, param)?;
        let cfg = MatrixFunTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(ctx, a.dtype(), hutchpp_fun_csr_impl, a, func, &cfg)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hutchpp_trace_fun_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    func_kind: LsMatfunKind,
    param: f64,
    config: *const LsMatfunTraceConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let func = parse_matfun_kind(func_kind, param)?;
        let cfg = MatrixFunTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(ctx, a.dtype(), hutchpp_fun_dense_impl, a, func, &cfg)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hutchpp_trace_expmv_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    t: f64,
    symmetric: c_int,
    expmv_config: *const LsExpmvConfig,
    hutchpp_config: *const LsHutchppConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let ecfg = ExpmvConfig::from(*unsafe { ref_or_err(expmv_config, "expmv_config")? });
        let hcfg =
            HutchppConfig::try_from(*unsafe { ref_or_err(hutchpp_config, "hutchpp_config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            hutchpp_expmv_csr_impl,
            a,
            t,
            symmetric != 0,
            &ecfg,
            &hcfg
        )?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hutchpp_trace_expmv_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    t: f64,
    symmetric: c_int,
    expmv_config: *const LsExpmvConfig,
    hutchpp_config: *const LsHutchppConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let ecfg = ExpmvConfig::from(*unsafe { ref_or_err(expmv_config, "expmv_config")? });
        let hcfg =
            HutchppConfig::try_from(*unsafe { ref_or_err(hutchpp_config, "hutchpp_config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            hutchpp_expmv_dense_impl,
            a,
            t,
            symmetric != 0,
            &ecfg,
            &hcfg
        )?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_xtrace_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsXTraceConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = XTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(ctx, a.dtype(), xtrace_csr_impl, a, &cfg)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_xtrace_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsXTraceConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = XTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(ctx, a.dtype(), xtrace_dense_impl, a, &cfg)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_xtrace_op(
    ctx: *const LsContext,
    dtype: LsDtype,
    n: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    config: *const LsXTraceConfig,
    out_result: *mut LsTraceResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dt = parse_dtype(dtype)?;
        let apply_fn = apply_fn.ok_or_else(|| FfiError::invalid("apply_fn must not be NULL"))?;
        let cfg = XTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let out = unsafe { mut_or_err(out_result, "out_result")? };
        *out = dispatch_ctx_dtype!(ctx, dt, xtrace_op_impl, n, apply_fn, user_data, &cfg)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_xtrace_diag_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsXTraceConfig,
    out_result: *mut LsTraceResult,
    out_diag: *mut *mut LsVec,
    out_diag_se: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = XTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let (tr, diag, se) = dispatch_ctx_dtype!(ctx, a.dtype(), xtrace_diag_csr_impl, a, &cfg)?;
        unsafe { write_xtrace_diag_outputs(tr, diag, se, out_result, out_diag, out_diag_se) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_xtrace_diag_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsXTraceConfig,
    out_result: *mut LsTraceResult,
    out_diag: *mut *mut LsVec,
    out_diag_se: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = XTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let (tr, diag, se) = dispatch_ctx_dtype!(ctx, a.dtype(), xtrace_diag_dense_impl, a, &cfg)?;
        unsafe { write_xtrace_diag_outputs(tr, diag, se, out_result, out_diag, out_diag_se) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_xtrace_diag_op(
    ctx: *const LsContext,
    dtype: LsDtype,
    n: usize,
    apply_fn: Option<LsApplyFn>,
    user_data: *mut c_void,
    config: *const LsXTraceConfig,
    out_result: *mut LsTraceResult,
    out_diag: *mut *mut LsVec,
    out_diag_se: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dt = parse_dtype(dtype)?;
        let apply_fn = apply_fn.ok_or_else(|| FfiError::invalid("apply_fn must not be NULL"))?;
        let cfg = XTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let (tr, diag, se) =
            dispatch_ctx_dtype!(ctx, dt, xtrace_diag_op_impl, n, apply_fn, user_data, &cfg)?;
        unsafe { write_xtrace_diag_outputs(tr, diag, se, out_result, out_diag, out_diag_se) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_xtrace_diag_nonsym_dense(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsXTraceConfig,
    out_result: *mut LsTraceResult,
    out_diag: *mut *mut LsVec,
    out_diag_se: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = XTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let (tr, diag, se) =
            dispatch_ctx_dtype!(ctx, a.dtype(), xtrace_diag_nonsym_dense_impl, a, &cfg)?;
        unsafe { write_xtrace_diag_outputs(tr, diag, se, out_result, out_diag, out_diag_se) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_xtrace_diag_nonsym_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsXTraceConfig,
    out_result: *mut LsTraceResult,
    out_diag: *mut *mut LsVec,
    out_diag_se: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = XTraceConfig::try_from(*unsafe { ref_or_err(config, "config")? })?;
        let (tr, diag, se) =
            dispatch_ctx_dtype!(ctx, a.dtype(), xtrace_diag_nonsym_csr_impl, a, &cfg)?;
        unsafe { write_xtrace_diag_outputs(tr, diag, se, out_result, out_diag, out_diag_se) }
    })
}
