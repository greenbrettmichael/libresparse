//! Hardware Tensor Core & low-precision mixed-precision (`f16` / `bf16` / `tf32`) C-ABI exports.

use core::ffi::c_int;

use libresparse_core::{
    Backend, CsrMatrix, DenseMatrix, DeviceVec, GpuContext, LowPrecision,
    LowPrecisionRefinementConfig, SparseCholesky, SparseLu, Transpose, csr_sddmm_mixed,
    csr_spmm_mixed, gemm_mixed, mixed_precision_dense_cholesky_lowp_solve,
    mixed_precision_dense_lu_lowp_solve, mixed_precision_sparse_cholesky_lowp_solve,
    mixed_precision_sparse_lu_lowp_solve, supports_tensor_core, tensor_core_capabilities,
};

use crate::error::{FfiResult, LsStatus, ffi_exec, mut_or_err, ref_or_err};
use crate::types::{
    FfiScalar, LS_DTYPE_F32, LsContext, LsCsr, LsDense, LsLowPrecision, LsLowpRefinementConfig,
    LsRefinementReport, LsSparseCholesky, LsSparseLu, LsTensorCoreCapabilities, LsTranspose, LsVec,
    SparseCholeskyInner, SparseLuInner, TypedRef, parse_low_precision,
    parse_optional_low_precision, parse_transpose,
};

// ============================================================================
// Capability Queries
// ============================================================================

fn tc_caps_impl<R: Backend>(ctx: &GpuContext<R>) -> FfiResult<LsTensorCoreCapabilities> {
    Ok(tensor_core_capabilities(ctx.client()).into())
}

fn supports_tc_impl<R: Backend>(ctx: &GpuContext<R>, prec: LowPrecision) -> FfiResult<bool> {
    Ok(supports_tensor_core(ctx.client(), prec))
}

/// Query hardware Tensor Core / cooperative matrix capabilities of `ctx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tensor_core_capabilities(
    ctx: *const LsContext,
    out_caps: *mut LsTensorCoreCapabilities,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let out = unsafe { mut_or_err(out_caps, "out_caps") }?;
        *out = dispatch_ctx!(ctx, tc_caps_impl)?;
        Ok(())
    })
}

/// Returns `1` if `ctx` supports hardware Tensor Core (`f32`-accumulating) MMA for `precision`,
/// or `0` otherwise (including on null/invalid arguments).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_supports_tensor_core(
    ctx: *const LsContext,
    precision: LsLowPrecision,
) -> c_int {
    let Ok(ctx) = (unsafe { ref_or_err(ctx, "ctx") }) else {
        return 0;
    };
    let Ok(prec) = parse_low_precision(precision) else {
        return 0;
    };
    match dispatch_ctx!(ctx, supports_tc_impl, prec) {
        Ok(true) => 1,
        _ => 0,
    }
}

// ============================================================================
// Mixed-Precision Tensor Core GEMM / SpMM / SDDMM (f32 matrices)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn gemm_mixed_impl<R: Backend>(
    ctx: &GpuContext<R>,
    prec: LowPrecision,
    ta: Transpose,
    tb: Transpose,
    alpha: f32,
    a: &LsDense,
    b: &LsDense,
    beta: f32,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, f32, Target = DenseMatrix<R, f32>>,
{
    let am = a.borrow_typed("ls_gemm_mixed a")?;
    let bm = b.borrow_typed("ls_gemm_mixed b")?;
    let cm = c.borrow_typed_mut("ls_gemm_mixed c")?;
    gemm_mixed(ctx.client(), prec, ta, tb, alpha, am, bm, beta, cm)?;
    Ok(())
}

/// Mixed-precision Tensor Core `GEMM` on `f32` dense matrices:
/// `C <- alpha * op(A) * op(B) + beta * C`, casting tiles to `precision` (`f16`/`bf16`/`tf32`) on the fly.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gemm_mixed(
    ctx: *const LsContext,
    precision: LsLowPrecision,
    trans_a: LsTranspose,
    trans_b: LsTranspose,
    alpha: f32,
    a: *const LsDense,
    b: *const LsDense,
    beta: f32,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let prec = parse_low_precision(precision)?;
        let ta = parse_transpose(trans_a)?;
        let tb = parse_transpose(trans_b)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx!(ctx, gemm_mixed_impl, prec, ta, tb, alpha, a, b, beta, c)
    })
}

#[allow(clippy::too_many_arguments)]
fn csr_spmm_mixed_impl<R: Backend>(
    ctx: &GpuContext<R>,
    prec: LowPrecision,
    ta: Transpose,
    alpha: f32,
    a: &LsCsr,
    b: &LsDense,
    beta: f32,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, f32, Target = CsrMatrix<R, f32>>,
    LsDense: TypedRef<R, f32, Target = DenseMatrix<R, f32>>,
{
    let am = a.borrow_typed("ls_csr_spmm_mixed a")?;
    let bm = b.borrow_typed("ls_csr_spmm_mixed b")?;
    let cm = c.borrow_typed_mut("ls_csr_spmm_mixed c")?;
    csr_spmm_mixed(ctx.client(), prec, ta, alpha, am, bm, beta, cm)?;
    Ok(())
}

/// Mixed-precision Tensor Core CSR `SpMM` on `f32` matrices:
/// `C <- alpha * op(A) * B + beta * C`, quantizing tiles to `precision` (`f16`/`bf16`/`tf32`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_spmm_mixed(
    ctx: *const LsContext,
    precision: LsLowPrecision,
    trans_a: LsTranspose,
    alpha: f32,
    a: *const LsCsr,
    b: *const LsDense,
    beta: f32,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let prec = parse_low_precision(precision)?;
        let ta = parse_transpose(trans_a)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx!(ctx, csr_spmm_mixed_impl, prec, ta, alpha, a, b, beta, c)
    })
}

#[allow(clippy::too_many_arguments)]
fn csr_sddmm_mixed_impl<R: Backend>(
    ctx: &GpuContext<R>,
    prec: LowPrecision,
    ta: Transpose,
    tb: Transpose,
    alpha: f32,
    a: &LsDense,
    b: &LsDense,
    beta: f32,
    c: &mut LsCsr,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, f32, Target = DenseMatrix<R, f32>>,
    LsCsr: TypedRef<R, f32, Target = CsrMatrix<R, f32>>,
{
    let am = a.borrow_typed("ls_csr_sddmm_mixed a")?;
    let bm = b.borrow_typed("ls_csr_sddmm_mixed b")?;
    let cm = c.borrow_typed_mut("ls_csr_sddmm_mixed c")?;
    csr_sddmm_mixed(ctx.client(), prec, ta, tb, alpha, am, bm, beta, cm)?;
    Ok(())
}

/// Mixed-precision Tensor Core CSR `SDDMM` on `f32` matrices:
/// `C <- alpha * (op(A) * op(B)) .* spy(C) + beta * C`, quantizing tiles to `precision`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_sddmm_mixed(
    ctx: *const LsContext,
    precision: LsLowPrecision,
    trans_a: LsTranspose,
    trans_b: LsTranspose,
    alpha: f32,
    a: *const LsDense,
    b: *const LsDense,
    beta: f32,
    c: *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let prec = parse_low_precision(precision)?;
        let ta = parse_transpose(trans_a)?;
        let tb = parse_transpose(trans_b)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx!(
            ctx,
            csr_sddmm_mixed_impl,
            prec,
            ta,
            tb,
            alpha,
            a,
            b,
            beta,
            c
        )
    })
}

// ============================================================================
// Sparse Direct Solver Low-Precision Schur Update Configuration
// ============================================================================

/// Configure optional Tensor Core low-precision (`LS_LOWP_NONE` to disable, or
/// `LS_LOWP_F16`/`LS_LOWP_BF16`/`LS_LOWP_TF32`) for `SparseCholesky` (`f32` solvers only).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_set_low_precision(
    solver: *mut LsSparseCholesky,
    precision: LsLowPrecision,
) -> LsStatus {
    ffi_exec(|| {
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let opt = parse_optional_low_precision(precision)?;
        match &mut solver.inner {
            #[cfg(feature = "cuda")]
            SparseCholeskyInner::CudaF32(s) => s.set_low_precision(opt),
            #[cfg(feature = "cuda")]
            SparseCholeskyInner::CudaF64(s) => s.set_low_precision(opt),
            #[cfg(feature = "wgpu")]
            SparseCholeskyInner::WgpuF32(s) => s.set_low_precision(opt),
            #[cfg(feature = "wgpu")]
            SparseCholeskyInner::WgpuF64(s) => s.set_low_precision(opt),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            SparseCholeskyInner::_None => {
                return Err(crate::error::FfiError::invalid("no GPU backend available"));
            }
        }
        Ok(())
    })
}

/// Configure optional Tensor Core low-precision (`LS_LOWP_NONE` to disable, or
/// `LS_LOWP_F16`/`LS_LOWP_BF16`/`LS_LOWP_TF32`) for `SparseLu` (`f32` solvers only).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_set_low_precision(
    solver: *mut LsSparseLu,
    precision: LsLowPrecision,
) -> LsStatus {
    ffi_exec(|| {
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let opt = parse_optional_low_precision(precision)?;
        match &mut solver.inner {
            #[cfg(feature = "cuda")]
            SparseLuInner::CudaF32(s) => s.set_low_precision(opt),
            #[cfg(feature = "cuda")]
            SparseLuInner::CudaF64(s) => s.set_low_precision(opt),
            #[cfg(feature = "wgpu")]
            SparseLuInner::WgpuF32(s) => s.set_low_precision(opt),
            #[cfg(feature = "wgpu")]
            SparseLuInner::WgpuF64(s) => s.set_low_precision(opt),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            SparseLuInner::_None => {
                return Err(crate::error::FfiError::invalid("no GPU backend available"));
            }
        }
        Ok(())
    })
}

// ============================================================================
// Low-Precision Mixed-Precision Iterative Refinement (f16/bf16/tf32 -> f32/f64)
// ============================================================================

fn parse_lowp_cfg_or_default(
    config: *const LsLowpRefinementConfig,
    working_dtype: i32,
) -> FfiResult<LowPrecisionRefinementConfig> {
    if config.is_null() {
        Ok(if working_dtype == LS_DTYPE_F32 {
            LowPrecisionRefinementConfig::for_f32(LowPrecision::Tf32)
        } else {
            LowPrecisionRefinementConfig::for_f64(LowPrecision::Tf32)
        })
    } else {
        LowPrecisionRefinementConfig::try_from(unsafe { *config })
    }
}

fn mp_dense_chol_lowp_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &LowPrecisionRefinementConfig,
) -> FfiResult<LsRefinementReport>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_mixed_precision_dense_cholesky_lowp_solve a")?;
    let bv = b.borrow_typed("ls_mixed_precision_dense_cholesky_lowp_solve b")?;
    let xv = x.borrow_typed_mut("ls_mixed_precision_dense_cholesky_lowp_solve x")?;
    let rep = mixed_precision_dense_cholesky_lowp_solve(ctx.client(), am, bv, xv, cfg)?;
    Ok(rep.into())
}

fn mp_dense_lu_lowp_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &LowPrecisionRefinementConfig,
) -> FfiResult<LsRefinementReport>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_mixed_precision_dense_lu_lowp_solve a")?;
    let bv = b.borrow_typed("ls_mixed_precision_dense_lu_lowp_solve b")?;
    let xv = x.borrow_typed_mut("ls_mixed_precision_dense_lu_lowp_solve x")?;
    let rep = mixed_precision_dense_lu_lowp_solve(ctx.client(), am, bv, xv, cfg)?;
    Ok(rep.into())
}

fn mp_sparse_chol_lowp_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    solver_f32: &mut LsSparseCholesky,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &LowPrecisionRefinementConfig,
) -> FfiResult<LsRefinementReport>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsSparseCholesky: TypedRef<R, f32, Target = SparseCholesky<R, f32>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_mixed_precision_sparse_cholesky_lowp_solve a")?;
    let sf32 =
        solver_f32.borrow_typed_mut("ls_mixed_precision_sparse_cholesky_lowp_solve solver_f32")?;
    let bv = b.borrow_typed("ls_mixed_precision_sparse_cholesky_lowp_solve b")?;
    let xv = x.borrow_typed_mut("ls_mixed_precision_sparse_cholesky_lowp_solve x")?;
    let rep = mixed_precision_sparse_cholesky_lowp_solve(ctx.client(), am, sf32, bv, xv, cfg)?;
    Ok(rep.into())
}

fn mp_sparse_lu_lowp_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    solver_f32: &mut LsSparseLu,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &LowPrecisionRefinementConfig,
) -> FfiResult<LsRefinementReport>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsSparseLu: TypedRef<R, f32, Target = SparseLu<R, f32>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_mixed_precision_sparse_lu_lowp_solve a")?;
    let sf32 = solver_f32.borrow_typed_mut("ls_mixed_precision_sparse_lu_lowp_solve solver_f32")?;
    let bv = b.borrow_typed("ls_mixed_precision_sparse_lu_lowp_solve b")?;
    let xv = x.borrow_typed_mut("ls_mixed_precision_sparse_lu_lowp_solve x")?;
    let rep = mixed_precision_sparse_lu_lowp_solve(ctx.client(), am, sf32, bv, xv, cfg)?;
    Ok(rep.into())
}

/// Solve a dense SPD system `A x = b` (`f32` or `f64`) using a low-precision (`f16`/`bf16`/`tf32`)
/// Tensor Core Cholesky factorization refined to working precision via GMRES-IR or classical IR.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mixed_precision_dense_cholesky_lowp_solve(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsLowpRefinementConfig,
    out_report: *mut LsRefinementReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let dtype = a.dtype();
        let cfg = parse_lowp_cfg_or_default(config, dtype)?;
        let rep = dispatch_ctx_dtype!(ctx, dtype, mp_dense_chol_lowp_impl, a, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

/// Solve a general dense system `A x = b` (`f32` or `f64`) using a low-precision (`f16`/`bf16`/`tf32`)
/// Tensor Core LU factorization refined to working precision via GMRES-IR or classical IR.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mixed_precision_dense_lu_lowp_solve(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsLowpRefinementConfig,
    out_report: *mut LsRefinementReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let dtype = a.dtype();
        let cfg = parse_lowp_cfg_or_default(config, dtype)?;
        let rep = dispatch_ctx_dtype!(ctx, dtype, mp_dense_lu_lowp_impl, a, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

/// Solve a sparse SPD system `A x = b` (`f32` or `f64`) using a pre-analyzed `f32` `SparseCholesky`
/// with low-precision (`f16`/`bf16`/`tf32`) Tensor Core frontal updates and iterative refinement.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mixed_precision_sparse_cholesky_lowp_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    solver_f32: *mut LsSparseCholesky,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsLowpRefinementConfig,
    out_report: *mut LsRefinementReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let solver_f32 = unsafe { mut_or_err(solver_f32, "solver_f32") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let dtype = a.dtype();
        let cfg = parse_lowp_cfg_or_default(config, dtype)?;
        let rep = dispatch_ctx_dtype!(
            ctx,
            dtype,
            mp_sparse_chol_lowp_impl,
            a,
            solver_f32,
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

/// Solve a general sparse system `A x = b` (`f32` or `f64`) using a pre-analyzed `f32` `SparseLu`
/// with low-precision (`f16`/`bf16`/`tf32`) Tensor Core frontal updates and iterative refinement.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mixed_precision_sparse_lu_lowp_solve(
    ctx: *const LsContext,
    a: *const LsCsr,
    solver_f32: *mut LsSparseLu,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsLowpRefinementConfig,
    out_report: *mut LsRefinementReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let solver_f32 = unsafe { mut_or_err(solver_f32, "solver_f32") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let dtype = a.dtype();
        let cfg = parse_lowp_cfg_or_default(config, dtype)?;
        let rep = dispatch_ctx_dtype!(
            ctx,
            dtype,
            mp_sparse_lu_lowp_impl,
            a,
            solver_f32,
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
