//! C ABI bindings for Control Theory, Matrix Equations & Extended Matrix Functions: Dense linear matrix equations (`sylvester`, `dsylvester`, `lyap`,
//! `lyap_chol`, `dlyap`), Algebraic Riccati Equations (`care`, `dare`), extended matrix functions
//! & Fréchet derivatives (`logm`, `zlogm`, `powm`, `zpowm`, `expm_frechet`), and large-scale
//! sparse low-rank Lyapunov/Sylvester solvers (`lyap_low_rank_eksm`, `lyap_low_rank_adi`,
//! `sylvester_low_rank_eksm`).

use core::ffi::c_int;

use libresparse_core::{
    Backend, ComplexDenseMatrix, CsrMatrix, DenseMatrix, EksmConfig, GpuContext, LogmConfig,
    LowRankAdiConfig, PowmConfig, RiccatiConfig, care, dare, dlyap, dsylvester, expm_frechet, logm,
    lyap, lyap_chol, lyap_low_rank_adi, lyap_low_rank_eksm, powm, sylvester,
    sylvester_low_rank_eksm, zlogm, zpowm,
};

use crate::error::{FfiResult, LsStatus, ffi_exec, ref_or_err, slice_or_err, write_out_handle};
use crate::types::{
    ComplexDenseInner, FfiScalar, LS_DTYPE_F32, LS_DTYPE_F64, LsAdiConfig, LsComplexDense,
    LsContext, LsCsr, LsDense, LsDtype, LsEksmConfig, LsLogmConfig, LsLowRankReport,
    LsRiccatiConfig, LsRiccatiReport, TypedRef,
};

fn complex_dense_dtype(m: &LsComplexDense) -> LsDtype {
    match &m.inner {
        #[cfg(feature = "cuda")]
        ComplexDenseInner::CudaF32(_) => LS_DTYPE_F32,
        #[cfg(feature = "cuda")]
        ComplexDenseInner::CudaF64(_) => LS_DTYPE_F64,
        #[cfg(feature = "wgpu")]
        ComplexDenseInner::WgpuF32(_) => LS_DTYPE_F32,
        #[cfg(feature = "wgpu")]
        ComplexDenseInner::WgpuF64(_) => LS_DTYPE_F64,
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        ComplexDenseInner::_None => LS_DTYPE_F32,
    }
}

// ============================================================================
// Pillar 1: Dense Linear Matrix Equations
// ============================================================================

fn sylvester_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsDense,
    c: &LsDense,
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_sylvester(a)")?;
    let b = b.borrow_typed("ls_sylvester(b)")?;
    let c = c.borrow_typed("ls_sylvester(c)")?;
    Ok(LsDense::from_typed(sylvester(ctx.client(), a, b, c)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sylvester(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsDense,
    c: *const LsDense,
    out_x: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { ref_or_err(c, "c")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), sylvester_impl, a, b, c)?;
        unsafe { write_out_handle(out_x, res, "out_x") }
    })
}

fn dsylvester_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsDense,
    c: &LsDense,
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_dsylvester(a)")?;
    let b = b.borrow_typed("ls_dsylvester(b)")?;
    let c = c.borrow_typed("ls_dsylvester(c)")?;
    Ok(LsDense::from_typed(dsylvester(ctx.client(), a, b, c)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dsylvester(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsDense,
    c: *const LsDense,
    out_x: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { ref_or_err(c, "c")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), dsylvester_impl, a, b, c)?;
        unsafe { write_out_handle(out_x, res, "out_x") }
    })
}

fn lyap_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    q: &LsDense,
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_lyap(a)")?;
    let q = q.borrow_typed("ls_lyap(q)")?;
    Ok(LsDense::from_typed(lyap(ctx.client(), a, q)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_lyap(
    ctx: *const LsContext,
    a: *const LsDense,
    q: *const LsDense,
    out_x: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let q = unsafe { ref_or_err(q, "q")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), lyap_impl, a, q)?;
        unsafe { write_out_handle(out_x, res, "out_x") }
    })
}

fn lyap_chol_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsDense,
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_lyap_chol(a)")?;
    let b = b.borrow_typed("ls_lyap_chol(b)")?;
    Ok(LsDense::from_typed(lyap_chol(ctx.client(), a, b)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_lyap_chol(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsDense,
    out_r: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), lyap_chol_impl, a, b)?;
        unsafe { write_out_handle(out_r, res, "out_r") }
    })
}

fn dlyap_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    q: &LsDense,
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_dlyap(a)")?;
    let q = q.borrow_typed("ls_dlyap(q)")?;
    Ok(LsDense::from_typed(dlyap(ctx.client(), a, q)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dlyap(
    ctx: *const LsContext,
    a: *const LsDense,
    q: *const LsDense,
    out_x: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let q = unsafe { ref_or_err(q, "q")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), dlyap_impl, a, q)?;
        unsafe { write_out_handle(out_x, res, "out_x") }
    })
}

// ============================================================================
// Pillar 2: Algebraic Riccati Equations (CARE & DARE)
// ============================================================================

fn care_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsDense,
    q: &LsDense,
    r: &LsDense,
    cfg: &RiccatiConfig,
) -> FfiResult<(LsDense, LsDense, LsRiccatiReport)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_care(a)")?;
    let b = b.borrow_typed("ls_care(b)")?;
    let q = q.borrow_typed("ls_care(q)")?;
    let r = r.borrow_typed("ls_care(r)")?;
    let res = care(ctx.client(), a, b, q, r, cfg)?;
    Ok((
        LsDense::from_typed(res.x),
        LsDense::from_typed(res.gain),
        LsRiccatiReport {
            residual_norm: res.residual_norm,
            iterations: res.iterations,
            converged: c_int::from(res.converged),
        },
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_care(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsDense,
    q: *const LsDense,
    r: *const LsDense,
    config: *const LsRiccatiConfig,
    out_x: *mut *mut LsDense,
    out_gain: *mut *mut LsDense,
    out_report: *mut LsRiccatiReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let q = unsafe { ref_or_err(q, "q")? };
        let r = unsafe { ref_or_err(r, "r")? };
        let cfg = if config.is_null() {
            RiccatiConfig::default()
        } else {
            RiccatiConfig::try_from(unsafe { *config })?
        };
        let (x, gain, rep) = dispatch_ctx_dtype!(ctx, a.dtype(), care_impl, a, b, q, r, &cfg)?;
        unsafe {
            write_out_handle(out_x, x, "out_x")?;
            if !out_gain.is_null() {
                write_out_handle(out_gain, gain, "out_gain")?;
            }
            if !out_report.is_null() {
                *out_report = rep;
            }
        }
        Ok(())
    })
}

fn dare_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsDense,
    q: &LsDense,
    r: &LsDense,
    cfg: &RiccatiConfig,
) -> FfiResult<(LsDense, LsDense, LsRiccatiReport)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_dare(a)")?;
    let b = b.borrow_typed("ls_dare(b)")?;
    let q = q.borrow_typed("ls_dare(q)")?;
    let r = r.borrow_typed("ls_dare(r)")?;
    let res = dare(ctx.client(), a, b, q, r, cfg)?;
    Ok((
        LsDense::from_typed(res.x),
        LsDense::from_typed(res.gain),
        LsRiccatiReport {
            residual_norm: res.residual_norm,
            iterations: res.iterations,
            converged: c_int::from(res.converged),
        },
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dare(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsDense,
    q: *const LsDense,
    r: *const LsDense,
    config: *const LsRiccatiConfig,
    out_x: *mut *mut LsDense,
    out_gain: *mut *mut LsDense,
    out_report: *mut LsRiccatiReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let q = unsafe { ref_or_err(q, "q")? };
        let r = unsafe { ref_or_err(r, "r")? };
        let cfg = if config.is_null() {
            RiccatiConfig::default()
        } else {
            RiccatiConfig::try_from(unsafe { *config })?
        };
        let (x, gain, rep) = dispatch_ctx_dtype!(ctx, a.dtype(), dare_impl, a, b, q, r, &cfg)?;
        unsafe {
            write_out_handle(out_x, x, "out_x")?;
            if !out_gain.is_null() {
                write_out_handle(out_gain, gain, "out_gain")?;
            }
            if !out_report.is_null() {
                *out_report = rep;
            }
        }
        Ok(())
    })
}

// ============================================================================
// Pillar 3: Extended Matrix Functions & Fréchet Derivatives
// ============================================================================

fn logm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    cfg: &LogmConfig,
) -> FfiResult<(LsDense, usize, usize)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_logm(a)")?;
    let res = logm(ctx.client(), a, cfg)?;
    Ok((
        LsDense::from_typed(res.log),
        res.sqrt_steps,
        res.pade_degree,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_logm(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsLogmConfig,
    out_log: *mut *mut LsDense,
    out_sqrt_steps: *mut usize,
    out_pade_degree: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = if config.is_null() {
            LogmConfig::default()
        } else {
            LogmConfig::from(unsafe { *config })
        };
        let (l, steps, deg) = dispatch_ctx_dtype!(ctx, a.dtype(), logm_impl, a, &cfg)?;
        unsafe {
            write_out_handle(out_log, l, "out_log")?;
            if !out_sqrt_steps.is_null() {
                *out_sqrt_steps = steps;
            }
            if !out_pade_degree.is_null() {
                *out_pade_degree = deg;
            }
        }
        Ok(())
    })
}

fn zlogm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexDense,
    cfg: &LogmConfig,
) -> FfiResult<(LsComplexDense, usize, usize)>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zlogm(a)")?;
    let res = zlogm(ctx.client(), a, cfg)?;
    Ok((
        LsComplexDense::from_typed(res.log),
        res.sqrt_steps,
        res.pade_degree,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zlogm(
    ctx: *const LsContext,
    a: *const LsComplexDense,
    config: *const LsLogmConfig,
    out_log: *mut *mut LsComplexDense,
    out_sqrt_steps: *mut usize,
    out_pade_degree: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = if config.is_null() {
            LogmConfig::default()
        } else {
            LogmConfig::from(unsafe { *config })
        };
        let (l, steps, deg) =
            dispatch_ctx_dtype!(ctx, complex_dense_dtype(a), zlogm_impl, a, &cfg)?;
        unsafe {
            write_out_handle(out_log, l, "out_log")?;
            if !out_sqrt_steps.is_null() {
                *out_sqrt_steps = steps;
            }
            if !out_pade_degree.is_null() {
                *out_pade_degree = deg;
            }
        }
        Ok(())
    })
}

fn powm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    p: f64,
    cfg: &PowmConfig,
) -> FfiResult<(LsDense, usize)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_powm(a)")?;
    let res = powm(ctx.client(), a, p, cfg)?;
    Ok((LsDense::from_typed(res.power), res.sqrt_steps))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_powm(
    ctx: *const LsContext,
    a: *const LsDense,
    p: f64,
    config: *const LsLogmConfig,
    out_pow: *mut *mut LsDense,
    out_sqrt_steps: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = PowmConfig {
            logm: if config.is_null() {
                LogmConfig::default()
            } else {
                LogmConfig::from(unsafe { *config })
            },
        };
        let (pw, steps) = dispatch_ctx_dtype!(ctx, a.dtype(), powm_impl, a, p, &cfg)?;
        unsafe {
            write_out_handle(out_pow, pw, "out_pow")?;
            if !out_sqrt_steps.is_null() {
                *out_sqrt_steps = steps;
            }
        }
        Ok(())
    })
}

fn zpowm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexDense,
    p: f64,
    cfg: &PowmConfig,
) -> FfiResult<(LsComplexDense, usize)>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zpowm(a)")?;
    let res = zpowm(ctx.client(), a, p, cfg)?;
    Ok((LsComplexDense::from_typed(res.power), res.sqrt_steps))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zpowm(
    ctx: *const LsContext,
    a: *const LsComplexDense,
    p: f64,
    config: *const LsLogmConfig,
    out_pow: *mut *mut LsComplexDense,
    out_sqrt_steps: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = PowmConfig {
            logm: if config.is_null() {
                LogmConfig::default()
            } else {
                LogmConfig::from(unsafe { *config })
            },
        };
        let (pw, steps) = dispatch_ctx_dtype!(ctx, complex_dense_dtype(a), zpowm_impl, a, p, &cfg)?;
        unsafe {
            write_out_handle(out_pow, pw, "out_pow")?;
            if !out_sqrt_steps.is_null() {
                *out_sqrt_steps = steps;
            }
        }
        Ok(())
    })
}

fn expm_frechet_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    e: &LsDense,
) -> FfiResult<(LsDense, LsDense, u32)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_expm_frechet(a)")?;
    let e = e.borrow_typed("ls_expm_frechet(e)")?;
    let res = expm_frechet(ctx.client(), a, e)?;
    Ok((
        LsDense::from_typed(res.expm),
        LsDense::from_typed(res.frechet),
        res.squarings,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_expm_frechet(
    ctx: *const LsContext,
    a: *const LsDense,
    e: *const LsDense,
    out_expm: *mut *mut LsDense,
    out_frechet: *mut *mut LsDense,
    out_squarings: *mut u32,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let e = unsafe { ref_or_err(e, "e")? };
        let (ex, fr, sq) = dispatch_ctx_dtype!(ctx, a.dtype(), expm_frechet_impl, a, e)?;
        unsafe {
            if !out_expm.is_null() {
                write_out_handle(out_expm, ex, "out_expm")?;
            }
            write_out_handle(out_frechet, fr, "out_frechet")?;
            if !out_squarings.is_null() {
                *out_squarings = sq;
            }
        }
        Ok(())
    })
}

// ============================================================================
// Pillar 4: Sparse Low-Rank Lyapunov & Sylvester Solvers
// ============================================================================

fn lyap_eksm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    b: &LsDense,
    cfg: &EksmConfig,
) -> FfiResult<(LsDense, LsLowRankReport)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_lyap_low_rank_eksm(a)")?;
    let b = b.borrow_typed("ls_lyap_low_rank_eksm(b)")?;
    let res = lyap_low_rank_eksm(ctx.client(), a, b, cfg)?;
    Ok((
        LsDense::from_typed(res.z),
        LsLowRankReport {
            residual_norm: res.residual_norm,
            iterations: res.iterations,
            rank: res.rank,
            converged: c_int::from(res.converged),
        },
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_lyap_low_rank_eksm(
    ctx: *const LsContext,
    a: *const LsCsr,
    b: *const LsDense,
    config: *const LsEksmConfig,
    out_z: *mut *mut LsDense,
    out_report: *mut LsLowRankReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let cfg = if config.is_null() {
            EksmConfig::default()
        } else {
            EksmConfig::try_from(unsafe { *config })?
        };
        let (z, rep) = dispatch_ctx_dtype!(ctx, a.dtype(), lyap_eksm_impl, a, b, &cfg)?;
        unsafe {
            write_out_handle(out_z, z, "out_z")?;
            if !out_report.is_null() {
                *out_report = rep;
            }
        }
        Ok(())
    })
}

fn lyap_adi_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    b: &LsDense,
    cfg: &LowRankAdiConfig,
) -> FfiResult<(LsDense, LsLowRankReport)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_lyap_low_rank_adi(a)")?;
    let b = b.borrow_typed("ls_lyap_low_rank_adi(b)")?;
    let res = lyap_low_rank_adi(ctx.client(), a, b, cfg)?;
    Ok((
        LsDense::from_typed(res.z),
        LsLowRankReport {
            residual_norm: res.residual_norm,
            iterations: res.iterations,
            rank: res.rank,
            converged: c_int::from(res.converged),
        },
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_lyap_low_rank_adi(
    ctx: *const LsContext,
    a: *const LsCsr,
    b: *const LsDense,
    shifts: *const f64,
    num_shifts: usize,
    config: *const LsAdiConfig,
    out_z: *mut *mut LsDense,
    out_report: *mut LsLowRankReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let shift_vec = if num_shifts == 0 {
            Vec::new()
        } else {
            unsafe { slice_or_err(shifts, num_shifts, "shifts")? }.to_vec()
        };
        let cfg = if config.is_null() {
            LowRankAdiConfig {
                shifts: shift_vec,
                ..Default::default()
            }
        } else {
            unsafe { *config }.into_core(shift_vec)?
        };
        let (z, rep) = dispatch_ctx_dtype!(ctx, a.dtype(), lyap_adi_impl, a, b, &cfg)?;
        unsafe {
            write_out_handle(out_z, z, "out_z")?;
            if !out_report.is_null() {
                *out_report = rep;
            }
        }
        Ok(())
    })
}

fn sylv_eksm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    b: &LsCsr,
    e: &LsDense,
    f: &LsDense,
    cfg: &EksmConfig,
) -> FfiResult<(LsDense, LsDense, LsDense, LsLowRankReport)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_sylvester_low_rank_eksm(a)")?;
    let b = b.borrow_typed("ls_sylvester_low_rank_eksm(b)")?;
    let e = e.borrow_typed("ls_sylvester_low_rank_eksm(e)")?;
    let f = f.borrow_typed("ls_sylvester_low_rank_eksm(f)")?;
    let res = sylvester_low_rank_eksm(ctx.client(), a, b, e, f, cfg)?;
    Ok((
        LsDense::from_typed(res.z_a),
        LsDense::from_typed(res.y),
        LsDense::from_typed(res.z_b),
        LsLowRankReport {
            residual_norm: res.residual_norm,
            iterations: res.iterations,
            rank: res.rank,
            converged: c_int::from(res.converged),
        },
    ))
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ls_sylvester_low_rank_eksm(
    ctx: *const LsContext,
    a: *const LsCsr,
    b: *const LsCsr,
    e: *const LsDense,
    f: *const LsDense,
    config: *const LsEksmConfig,
    out_za: *mut *mut LsDense,
    out_y: *mut *mut LsDense,
    out_zb: *mut *mut LsDense,
    out_report: *mut LsLowRankReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let e = unsafe { ref_or_err(e, "e")? };
        let f = unsafe { ref_or_err(f, "f")? };
        let cfg = if config.is_null() {
            EksmConfig::default()
        } else {
            EksmConfig::try_from(unsafe { *config })?
        };
        let (za, y, zb, rep) =
            dispatch_ctx_dtype!(ctx, a.dtype(), sylv_eksm_impl, a, b, e, f, &cfg)?;
        unsafe {
            write_out_handle(out_za, za, "out_za")?;
            write_out_handle(out_y, y, "out_y")?;
            write_out_handle(out_zb, zb, "out_zb")?;
            if !out_report.is_null() {
                *out_report = rep;
            }
        }
        Ok(())
    })
}
