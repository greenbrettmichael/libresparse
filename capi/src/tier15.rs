//! C ABI bindings for generic sparse ops, formats, banded & production direct solvers.
//!
//! Covers five solver groups:
//! 1. `cuSPARSE` SparseVec (`gather_vec`, `scatter_vec`, `spvv`, `spvec_axpby`, `spvec_rot`),
//!    multi-RHS `SpSM` (`csr_spsm_op`, `zcsr_spsm`), and `SDDMM` (`csr_sddmm`, `zcsr_sddmm`).
//! 2. Format ecosystem (`CSC`, `COO`, `Sparse<->Dense`, `csr_prune`, `csr_sort_indices`) and
//!    complex sparse parity (`zcsr_transpose`, `zcsr_geam`, `zcsr_spgemm`, `ComplexCscMatrix`,
//!    `ComplexBsrMatrix`, `ComplexCsrMatrix64`).
//! 3. GPU banded direct solvers (`gtsv2_nopivot*`, `gtsv2*`, `zgtsv2*`, `gpsv_strided_batch`,
//!    `zgpsv_strided_batch`).
//! 4. `cuDSS` diagnostics (`memory_estimates`, `factor_nnz`, `extract_diag`, `logdet`), shifted
//!    refactorization (`factorize_shifted`, `factorize_shifted_diag`), built-in IR
//!    (`solve_refined`, `solve_mat_refined`), and exact Takahashi `selected_diag_inv`.
//! 5. Schur complement mode (`SparseSchurSolver`), batched sparse direct solvers
//!    (`BatchedSparseCholesky`, `BatchedSparseLdlt`, `BatchedSparseLu`), and hybrid out-of-core
//!    direct solver (`HybridSparseCholesky`).

use core::ffi::c_int;

use libresparse_core::{
    Backend, BatchedSparseCholesky, BatchedSparseLdlt, BatchedSparseLu, Complex, ComplexBsrMatrix,
    ComplexCscMatrix, ComplexCsrMatrix, ComplexCsrMatrix64, ComplexDenseMatrix, ComplexDeviceVec,
    ComplexOp, CooMatrix, CscMatrix, CsrMatrix, CsrTriangularAnalysis, DenseMatrix, DeviceVec,
    Diag, GpuContext, HybridSparseCholesky, IrConfig, LdltConfig, Ordering, SchurFactorKind,
    SparseCholesky, SparseLdlt, SparseLu, SparseLuConfig, SparseSchurSolver, SparseVec, Transpose,
    Uplo, coo_spmv, csc_spmm, csc_spmv_op, csc_to_csr, csr_prune, csr_sddmm, csr_sort_indices,
    csr_spsm_op, csr_to_coo, csr_to_csc, csr_to_dense, dense_to_csr, gather_vec,
    gpsv_strided_batch, gtsv2, gtsv2_nopivot, gtsv2_nopivot_strided_batch, gtsv2_strided_batch,
    scatter_vec, spvec_axpby, spvec_rot, spvv, zbsr_spmm, zbsr_spmv, zcsc_spmm, zcsc_spmv,
    zcsr_geam, zcsr_sddmm, zcsr_spgemm, zcsr_spmm_i64, zcsr_spmv_i64, zcsr_spsm, zcsr_to_dense,
    zcsr_transpose, zdense_to_csr, zgpsv_strided_batch, zgtsv2, zgtsv2_nopivot,
    zgtsv2_nopivot_strided_batch, zgtsv2_strided_batch,
};

use crate::error::{
    FfiError, FfiResult, LsStatus, c_bool, destroy_handle, ffi_exec, mut_or_err, ref_or_err,
    slice_or_err, write_out_handle,
};
use crate::types::{
    FfiScalar, LS_DTYPE_F32, LS_DTYPE_F64, LsBatchedSparseCholesky, LsBatchedSparseLdlt,
    LsBatchedSparseLu, LsComplex64, LsComplexBsr, LsComplexCsc, LsComplexCsr, LsComplexCsr64,
    LsComplexDense, LsComplexOp, LsComplexVec, LsContext, LsCoo, LsCsc, LsCsr, LsDense, LsDiag,
    LsHybridMemoryConfig, LsHybridSparseCholesky, LsHybridStats, LsInertia, LsIrConfig, LsIrReport,
    LsLdltConfig, LsLogDetResult, LsMemoryEstimate, LsOrdering, LsSchurFactorKind,
    LsSparseCholesky, LsSparseLdlt, LsSparseLu, LsSparseLuConfig, LsSparseSchur, LsSparseVec,
    LsTranspose, LsUplo, LsVec, TypedRef, parse_complex_op, parse_diag, parse_ordering,
    parse_schur_factor_kind, parse_transpose, parse_uplo,
};

#[inline]
fn to_core_complex<F: FfiScalar>(z: LsComplex64) -> Complex<F> {
    Complex::new(F::from_f64_val(z.re), F::from_f64_val(z.im))
}

// ============================================================================
// Pillar 1: cuSPARSE SparseVec, SpSM & SDDMM
// ============================================================================

fn sparse_vec_create_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    size: usize,
    indices: &[i32],
    values: &[F],
) -> FfiResult<LsSparseVec>
where
    LsSparseVec: TypedRef<R, F, Target = SparseVec<R, F>>,
{
    let sv = SparseVec::from_host(ctx.client(), size, indices, values)?;
    Ok(LsSparseVec::from_typed(sv))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_vec_create_f32(
    ctx: *const LsContext,
    size: usize,
    nnz: usize,
    indices: *const i32,
    values: *const f32,
    out_vec: *mut *mut LsSparseVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let idx = unsafe { slice_or_err(indices, nnz, "indices")? };
        let val = unsafe { slice_or_err(values, nnz, "values")? };
        let sv = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            sparse_vec_create_impl,
            size,
            idx,
            val
        )?;
        unsafe { write_out_handle(out_vec, sv, "out_vec") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_vec_create_f64(
    ctx: *const LsContext,
    size: usize,
    nnz: usize,
    indices: *const i32,
    values: *const f64,
    out_vec: *mut *mut LsSparseVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let idx = unsafe { slice_or_err(indices, nnz, "indices")? };
        let val = unsafe { slice_or_err(values, nnz, "values")? };
        let sv = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            sparse_vec_create_impl,
            size,
            idx,
            val
        )?;
        unsafe { write_out_handle(out_vec, sv, "out_vec") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_vec_destroy(vec: *mut LsSparseVec) {
    unsafe { destroy_handle(vec) };
}

fn gather_vec_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    y: &LsVec,
    x: &mut LsSparseVec,
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
    LsSparseVec: TypedRef<R, F, Target = SparseVec<R, F>>,
{
    let y = y.borrow_typed("ls_gather_vec(y)")?;
    let x = x.borrow_typed_mut("ls_gather_vec(x)")?;
    gather_vec(ctx.client(), y, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gather_vec(
    ctx: *const LsContext,
    y: *const LsVec,
    x: *mut LsSparseVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let y = unsafe { ref_or_err(y, "y")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, y.dtype(), gather_vec_impl, y, x)
    })
}

fn scatter_vec_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    x: &LsSparseVec,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseVec: TypedRef<R, F, Target = SparseVec<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let x = x.borrow_typed("ls_scatter_vec(x)")?;
    let y = y.borrow_typed_mut("ls_scatter_vec(y)")?;
    scatter_vec(ctx.client(), x, y)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_scatter_vec(
    ctx: *const LsContext,
    x: *const LsSparseVec,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, y.dtype(), scatter_vec_impl, x, y)
    })
}

fn spvv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    x: &LsSparseVec,
    y: &LsVec,
) -> FfiResult<f64>
where
    LsSparseVec: TypedRef<R, F, Target = SparseVec<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let x = x.borrow_typed("ls_spvv(x)")?;
    let y = y.borrow_typed("ls_spvv(y)")?;
    let v = spvv(ctx.client(), x, y)?;
    Ok(v.to_f64_val())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_spvv(
    ctx: *const LsContext,
    x: *const LsSparseVec,
    y: *const LsVec,
    out_val: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { ref_or_err(y, "y")? };
        let out = unsafe { mut_or_err(out_val, "out_val")? };
        *out = dispatch_ctx_dtype!(ctx, y.dtype(), spvv_impl, x, y)?;
        Ok(())
    })
}

fn spvec_axpby_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    x: &LsSparseVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseVec: TypedRef<R, F, Target = SparseVec<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let x = x.borrow_typed("ls_spvec_axpby(x)")?;
    let y = y.borrow_typed_mut("ls_spvec_axpby(y)")?;
    spvec_axpby(
        ctx.client(),
        F::from_f64_val(alpha),
        x,
        F::from_f64_val(beta),
        y,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_spvec_axpby(
    ctx: *const LsContext,
    alpha: f64,
    x: *const LsSparseVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, y.dtype(), spvec_axpby_impl, alpha, x, beta, y)
    })
}

fn spvec_rot_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    x: &mut LsSparseVec,
    y: &mut LsVec,
    c: f64,
    s: f64,
) -> FfiResult<()>
where
    LsSparseVec: TypedRef<R, F, Target = SparseVec<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let x = x.borrow_typed_mut("ls_spvec_rot(x)")?;
    let y = y.borrow_typed_mut("ls_spvec_rot(y)")?;
    spvec_rot(ctx.client(), x, y, F::from_f64_val(c), F::from_f64_val(s))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_spvec_rot(
    ctx: *const LsContext,
    x: *mut LsSparseVec,
    y: *mut LsVec,
    c: f64,
    s: f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, y.dtype(), spvec_rot_impl, x, y, c, s)
    })
}

#[allow(clippy::too_many_arguments)]
fn csr_spsm_op_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    uplo: Uplo,
    diag: Diag,
    trans: Transpose,
    alpha: f64,
    b: &LsDense,
    x: &mut LsDense,
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csr_spsm_op(a)")?;
    let b = b.borrow_typed("ls_csr_spsm_op(b)")?;
    let x = x.borrow_typed_mut("ls_csr_spsm_op(x)")?;
    csr_spsm_op(
        ctx.client(),
        a,
        uplo,
        diag,
        trans,
        F::from_f64_val(alpha),
        b,
        x,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_spsm_op(
    ctx: *const LsContext,
    a: *const LsCsr,
    uplo: LsUplo,
    diag: LsDiag,
    trans: LsTranspose,
    alpha: f64,
    b: *const LsDense,
    x: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let uplo = parse_uplo(uplo)?;
        let diag = parse_diag(diag)?;
        let trans = parse_transpose(trans)?;
        dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            csr_spsm_op_impl,
            a,
            uplo,
            diag,
            trans,
            alpha,
            b,
            x
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn zcsr_spsm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    uplo: Uplo,
    diag: Diag,
    alpha: LsComplex64,
    b: &LsComplexDense,
    x: &mut LsComplexDense,
) -> FfiResult<()>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zcsr_spsm(a)")?;
    let b = b.borrow_typed("ls_zcsr_spsm(b)")?;
    let x = x.borrow_typed_mut("ls_zcsr_spsm(x)")?;
    let ana = CsrTriangularAnalysis::analyze_complex_csr(ctx.client(), a, uplo)?;
    zcsr_spsm(ctx.client(), &ana, a, diag, to_core_complex(alpha), b, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr_spsm(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    uplo: LsUplo,
    diag: LsDiag,
    alpha: LsComplex64,
    b: *const LsComplexDense,
    x: *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let uplo = parse_uplo(uplo)?;
        let diag = parse_diag(diag)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zcsr_spsm_impl, a, uplo, diag, alpha, b, x)
    })
}

#[allow(clippy::too_many_arguments)]
fn csr_sddmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f64,
    a: &LsDense,
    b: &LsDense,
    beta: f64,
    c: &mut LsCsr,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csr_sddmm(a)")?;
    let b = b.borrow_typed("ls_csr_sddmm(b)")?;
    let c = c.borrow_typed_mut("ls_csr_sddmm(c)")?;
    csr_sddmm(
        ctx.client(),
        trans_a,
        trans_b,
        F::from_f64_val(alpha),
        a,
        b,
        F::from_f64_val(beta),
        c,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_sddmm(
    ctx: *const LsContext,
    trans_a: LsTranspose,
    trans_b: LsTranspose,
    alpha: f64,
    a: *const LsDense,
    b: *const LsDense,
    beta: f64,
    c: *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        let ta = parse_transpose(trans_a)?;
        let tb = parse_transpose(trans_b)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), csr_sddmm_impl, ta, tb, alpha, a, b, beta, c)
    })
}

#[allow(clippy::too_many_arguments)]
fn zcsr_sddmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op_a: ComplexOp,
    op_b: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexDense,
    b: &LsComplexDense,
    beta: LsComplex64,
    c: &mut LsComplexCsr,
) -> FfiResult<()>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zcsr_sddmm(a)")?;
    let b = b.borrow_typed("ls_zcsr_sddmm(b)")?;
    let c = c.borrow_typed_mut("ls_zcsr_sddmm(c)")?;
    zcsr_sddmm(
        ctx.client(),
        op_a,
        op_b,
        to_core_complex(alpha),
        a,
        b,
        to_core_complex(beta),
        c,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr_sddmm(
    ctx: *const LsContext,
    op_a: LsComplexOp,
    op_b: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexDense,
    b: *const LsComplexDense,
    beta: LsComplex64,
    c: *mut LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        let oa = parse_complex_op(op_a)?;
        let ob = parse_complex_op(op_b)?;
        dispatch_ctx_dtype!(
            ctx,
            c.dtype(),
            zcsr_sddmm_impl,
            oa,
            ob,
            alpha,
            a,
            b,
            beta,
            c
        )
    })
}

// ============================================================================
// Pillar 2: Format Ecosystem (CSC / COO / Dense / Prune / Sort) & Complex Parity
// ============================================================================

fn csr_to_csc_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsCsr) -> FfiResult<LsCsc>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsCsc: TypedRef<R, F, Target = CscMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csr_to_csc")?;
    Ok(LsCsc::from_typed(csr_to_csc(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_to_csc(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_csc: *mut *mut LsCsc,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), csr_to_csc_impl, a)?;
        unsafe { write_out_handle(out_csc, res, "out_csc") }
    })
}

fn csc_to_csr_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsCsc) -> FfiResult<LsCsr>
where
    LsCsc: TypedRef<R, F, Target = CscMatrix<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csc_to_csr")?;
    Ok(LsCsr::from_typed(csc_to_csr(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csc_to_csr(
    ctx: *const LsContext,
    a: *const LsCsc,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), csc_to_csr_impl, a)?;
        unsafe { write_out_handle(out_csr, res, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csc_destroy(a: *mut LsCsc) {
    unsafe { destroy_handle(a) };
}

fn csc_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    alpha: f64,
    a: &LsCsc,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsCsc: TypedRef<R, F, Target = CscMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_csc_spmv(a)")?;
    let x = x.borrow_typed("ls_csc_spmv(x)")?;
    let y = y.borrow_typed_mut("ls_csc_spmv(y)")?;
    csc_spmv_op(
        ctx.client(),
        trans,
        F::from_f64_val(alpha),
        a,
        x,
        F::from_f64_val(beta),
        y,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csc_spmv(
    ctx: *const LsContext,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsCsc,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        let t = parse_transpose(trans)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), csc_spmv_impl, t, alpha, a, x, beta, y)
    })
}

fn csc_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    alpha: f64,
    a: &LsCsc,
    b: &LsDense,
    beta: f64,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsCsc: TypedRef<R, F, Target = CscMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csc_spmm(a)")?;
    let b = b.borrow_typed("ls_csc_spmm(b)")?;
    let c = c.borrow_typed_mut("ls_csc_spmm(c)")?;
    csc_spmm(
        ctx.client(),
        trans,
        F::from_f64_val(alpha),
        a,
        b,
        F::from_f64_val(beta),
        c,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csc_spmm(
    ctx: *const LsContext,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsCsc,
    b: *const LsDense,
    beta: f64,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        let t = parse_transpose(trans)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), csc_spmm_impl, t, alpha, a, b, beta, c)
    })
}

fn csr_to_coo_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsCsr) -> FfiResult<LsCoo>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsCoo: TypedRef<R, F, Target = CooMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csr_to_coo")?;
    Ok(LsCoo::from_typed(csr_to_coo(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_to_coo(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_coo: *mut *mut LsCoo,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), csr_to_coo_impl, a)?;
        unsafe { write_out_handle(out_coo, res, "out_coo") }
    })
}

fn coo_to_csr_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsCoo) -> FfiResult<LsCsr>
where
    LsCoo: TypedRef<R, F, Target = CooMatrix<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_coo_to_csr")?;
    Ok(LsCsr::from_typed(a.to_csr(ctx.client())?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_coo_to_csr(
    ctx: *const LsContext,
    a: *const LsCoo,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), coo_to_csr_impl, a)?;
        unsafe { write_out_handle(out_csr, res, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_coo_destroy(a: *mut LsCoo) {
    unsafe { destroy_handle(a) };
}

fn coo_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    a: &LsCoo,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsCoo: TypedRef<R, F, Target = CooMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_coo_spmv(a)")?;
    let x = x.borrow_typed("ls_coo_spmv(x)")?;
    let y = y.borrow_typed_mut("ls_coo_spmv(y)")?;
    coo_spmv(
        ctx.client(),
        F::from_f64_val(alpha),
        a,
        x,
        F::from_f64_val(beta),
        y,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_coo_spmv(
    ctx: *const LsContext,
    alpha: f64,
    a: *const LsCoo,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, a.dtype(), coo_spmv_impl, alpha, a, x, beta, y)
    })
}

fn csr_to_dense_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsCsr) -> FfiResult<LsDense>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csr_to_dense")?;
    Ok(LsDense::from_typed(csr_to_dense(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_to_dense(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_dense: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), csr_to_dense_impl, a)?;
        unsafe { write_out_handle(out_dense, res, "out_dense") }
    })
}

fn dense_to_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    tol: f64,
) -> FfiResult<LsCsr>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_dense_to_csr")?;
    Ok(LsCsr::from_typed(dense_to_csr(
        ctx.client(),
        a,
        F::from_f64_val(tol),
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_to_csr(
    ctx: *const LsContext,
    a: *const LsDense,
    tol: f64,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), dense_to_csr_impl, a, tol)?;
        unsafe { write_out_handle(out_csr, res, "out_csr") }
    })
}

fn zcsr_to_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
) -> FfiResult<LsComplexDense>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zcsr_to_dense")?;
    Ok(LsComplexDense::from_typed(zcsr_to_dense(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr_to_dense(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    out_dense: *mut *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), zcsr_to_dense_impl, a)?;
        unsafe { write_out_handle(out_dense, res, "out_dense") }
    })
}

fn zdense_to_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexDense,
    tol: f64,
) -> FfiResult<LsComplexCsr>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zdense_to_csr")?;
    Ok(LsComplexCsr::from_typed(zdense_to_csr(
        ctx.client(),
        a,
        F::from_f64_val(tol),
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zdense_to_csr(
    ctx: *const LsContext,
    a: *const LsComplexDense,
    tol: f64,
    out_csr: *mut *mut LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), zdense_to_csr_impl, a, tol)?;
        unsafe { write_out_handle(out_csr, res, "out_csr") }
    })
}

fn csr_prune_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    tol: f64,
) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csr_prune")?;
    Ok(LsCsr::from_typed(csr_prune(
        ctx.client(),
        a,
        F::from_f64_val(tol),
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_prune(
    ctx: *const LsContext,
    a: *const LsCsr,
    tol: f64,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), csr_prune_impl, a, tol)?;
        unsafe { write_out_handle(out_csr, res, "out_csr") }
    })
}

fn csr_sorted_copy_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csr_sorted_copy")?;
    Ok(LsCsr::from_typed(csr_sort_indices(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_sorted_copy(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_csr: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), csr_sorted_copy_impl, a)?;
        unsafe { write_out_handle(out_csr, res, "out_csr") }
    })
}

fn zcsr_transpose_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    conj: bool,
) -> FfiResult<LsComplexCsr>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zcsr_transpose")?;
    Ok(LsComplexCsr::from_typed(zcsr_transpose(
        ctx.client(),
        a,
        conj,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr_transpose(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    conj: c_int,
    out_at: *mut *mut LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), zcsr_transpose_impl, a, c_bool(conj))?;
        unsafe { write_out_handle(out_at, res, "out_at") }
    })
}

fn zcsr_geam_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: LsComplex64,
    a: &LsComplexCsr,
    beta: LsComplex64,
    b: &LsComplexCsr,
) -> FfiResult<LsComplexCsr>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zcsr_geam(a)")?;
    let b = b.borrow_typed("ls_zcsr_geam(b)")?;
    Ok(LsComplexCsr::from_typed(zcsr_geam(
        ctx.client(),
        to_core_complex(alpha),
        a,
        to_core_complex(beta),
        b,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr_geam(
    ctx: *const LsContext,
    alpha: LsComplex64,
    a: *const LsComplexCsr,
    beta: LsComplex64,
    b: *const LsComplexCsr,
    out_c: *mut *mut LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), zcsr_geam_impl, alpha, a, beta, b)?;
        unsafe { write_out_handle(out_c, res, "out_c") }
    })
}

fn zcsr_spgemm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    b: &LsComplexCsr,
) -> FfiResult<LsComplexCsr>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zcsr_spgemm(a)")?;
    let b = b.borrow_typed("ls_zcsr_spgemm(b)")?;
    Ok(LsComplexCsr::from_typed(zcsr_spgemm(ctx.client(), a, b)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr_spgemm(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    b: *const LsComplexCsr,
    out_c: *mut *mut LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), zcsr_spgemm_impl, a, b)?;
        unsafe { write_out_handle(out_c, res, "out_c") }
    })
}

fn complex_csc_from_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
) -> FfiResult<LsComplexCsc>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexCsc: TypedRef<R, F, Target = ComplexCscMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_complex_csc_from_csr")?;
    Ok(LsComplexCsc::from_typed(
        ComplexCscMatrix::from_complex_csr(ctx.client(), a)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csc_from_csr(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    out_csc: *mut *mut LsComplexCsc,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), complex_csc_from_csr_impl, a)?;
        unsafe { write_out_handle(out_csc, res, "out_csc") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csc_destroy(a: *mut LsComplexCsc) {
    unsafe { destroy_handle(a) };
}

fn zcsc_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexCsc,
    x: &LsComplexVec,
    beta: LsComplex64,
    y: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexCsc: TypedRef<R, F, Target = ComplexCscMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_zcsc_spmv(a)")?;
    let x = x.borrow_typed("ls_zcsc_spmv(x)")?;
    let y = y.borrow_typed_mut("ls_zcsc_spmv(y)")?;
    zcsc_spmv(
        ctx.client(),
        op,
        to_core_complex(alpha),
        a,
        x,
        to_core_complex(beta),
        y,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsc_spmv(
    ctx: *const LsContext,
    op: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexCsc,
    x: *const LsComplexVec,
    beta: LsComplex64,
    y: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        let cop = parse_complex_op(op)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zcsc_spmv_impl, cop, alpha, a, x, beta, y)
    })
}

fn zcsc_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexCsc,
    b: &LsComplexDense,
    beta: LsComplex64,
    c: &mut LsComplexDense,
) -> FfiResult<()>
where
    LsComplexCsc: TypedRef<R, F, Target = ComplexCscMatrix<R, F>>,
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zcsc_spmm(a)")?;
    let b = b.borrow_typed("ls_zcsc_spmm(b)")?;
    let c = c.borrow_typed_mut("ls_zcsc_spmm(c)")?;
    zcsc_spmm(
        ctx.client(),
        op,
        to_core_complex(alpha),
        a,
        b,
        to_core_complex(beta),
        c,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsc_spmm(
    ctx: *const LsContext,
    op: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexCsc,
    b: *const LsComplexDense,
    beta: LsComplex64,
    c: *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        let cop = parse_complex_op(op)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zcsc_spmm_impl, cop, alpha, a, b, beta, c)
    })
}

#[allow(clippy::too_many_arguments)]
fn complex_bsr_create_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    mb: usize,
    nb: usize,
    bs: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    re: &[F],
    im: &[F],
) -> FfiResult<LsComplexBsr>
where
    LsComplexBsr: TypedRef<R, F, Target = ComplexBsrMatrix<R, F>>,
{
    let vals: Vec<Complex<F>> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    let bsr = ComplexBsrMatrix::from_host(ctx.client(), mb, nb, bs, row_ptr, col_ind, &vals)?;
    Ok(LsComplexBsr::from_typed(bsr))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_bsr_create_f32(
    ctx: *const LsContext,
    mb: usize,
    nb: usize,
    block_size: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    re: *const f32,
    im: *const f32,
    out_bsr: *mut *mut LsComplexBsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let rp = unsafe { slice_or_err(row_ptr, mb + 1, "row_ptr")? };
        let nnzb = *rp.last().unwrap_or(&0) as usize;
        let ci = unsafe { slice_or_err(col_ind, nnzb, "col_ind")? };
        let nvals = nnzb * block_size * block_size;
        let vr = unsafe { slice_or_err(re, nvals, "re")? };
        let vi = unsafe { slice_or_err(im, nvals, "im")? };
        let res = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            complex_bsr_create_impl,
            mb,
            nb,
            block_size,
            rp,
            ci,
            vr,
            vi
        )?;
        unsafe { write_out_handle(out_bsr, res, "out_bsr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_bsr_create_f64(
    ctx: *const LsContext,
    mb: usize,
    nb: usize,
    block_size: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    re: *const f64,
    im: *const f64,
    out_bsr: *mut *mut LsComplexBsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let rp = unsafe { slice_or_err(row_ptr, mb + 1, "row_ptr")? };
        let nnzb = *rp.last().unwrap_or(&0) as usize;
        let ci = unsafe { slice_or_err(col_ind, nnzb, "col_ind")? };
        let nvals = nnzb * block_size * block_size;
        let vr = unsafe { slice_or_err(re, nvals, "re")? };
        let vi = unsafe { slice_or_err(im, nvals, "im")? };
        let res = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            complex_bsr_create_impl,
            mb,
            nb,
            block_size,
            rp,
            ci,
            vr,
            vi
        )?;
        unsafe { write_out_handle(out_bsr, res, "out_bsr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_bsr_destroy(a: *mut LsComplexBsr) {
    unsafe { destroy_handle(a) };
}

fn zbsr_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexBsr,
    x: &LsComplexVec,
    beta: LsComplex64,
    y: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexBsr: TypedRef<R, F, Target = ComplexBsrMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_zbsr_spmv(a)")?;
    let x = x.borrow_typed("ls_zbsr_spmv(x)")?;
    let y = y.borrow_typed_mut("ls_zbsr_spmv(y)")?;
    zbsr_spmv(
        ctx.client(),
        op,
        to_core_complex(alpha),
        a,
        x,
        to_core_complex(beta),
        y,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zbsr_spmv(
    ctx: *const LsContext,
    op: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexBsr,
    x: *const LsComplexVec,
    beta: LsComplex64,
    y: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        let cop = parse_complex_op(op)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zbsr_spmv_impl, cop, alpha, a, x, beta, y)
    })
}

fn zbsr_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexBsr,
    b: &LsComplexDense,
    beta: LsComplex64,
    c: &mut LsComplexDense,
) -> FfiResult<()>
where
    LsComplexBsr: TypedRef<R, F, Target = ComplexBsrMatrix<R, F>>,
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zbsr_spmm(a)")?;
    let b = b.borrow_typed("ls_zbsr_spmm(b)")?;
    let c = c.borrow_typed_mut("ls_zbsr_spmm(c)")?;
    zbsr_spmm(
        ctx.client(),
        op,
        to_core_complex(alpha),
        a,
        b,
        to_core_complex(beta),
        c,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zbsr_spmm(
    ctx: *const LsContext,
    op: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexBsr,
    b: *const LsComplexDense,
    beta: LsComplex64,
    c: *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        let cop = parse_complex_op(op)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zbsr_spmm_impl, cop, alpha, a, b, beta, c)
    })
}

#[allow(clippy::too_many_arguments)]
fn complex_csr64_create_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    nrows: usize,
    ncols: usize,
    row_ptr: &[i64],
    col_ind: &[i64],
    re: &[F],
    im: &[F],
) -> FfiResult<LsComplexCsr64>
where
    LsComplexCsr64: TypedRef<R, F, Target = ComplexCsrMatrix64<R, F>>,
{
    let vals: Vec<Complex<F>> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    let m = ComplexCsrMatrix64::from_host(ctx.client(), nrows, ncols, row_ptr, col_ind, &vals)?;
    Ok(LsComplexCsr64::from_typed(m))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csr64_create_f32(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    nnz: usize,
    row_ptr: *const i64,
    col_ind: *const i64,
    re: *const f32,
    im: *const f32,
    out_csr: *mut *mut LsComplexCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr")? };
        let ci = unsafe { slice_or_err(col_ind, nnz, "col_ind")? };
        let vr = unsafe { slice_or_err(re, nnz, "re")? };
        let vi = unsafe { slice_or_err(im, nnz, "im")? };
        let res = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            complex_csr64_create_impl,
            nrows,
            ncols,
            rp,
            ci,
            vr,
            vi
        )?;
        unsafe { write_out_handle(out_csr, res, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csr64_create_f64(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    nnz: usize,
    row_ptr: *const i64,
    col_ind: *const i64,
    re: *const f64,
    im: *const f64,
    out_csr: *mut *mut LsComplexCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr")? };
        let ci = unsafe { slice_or_err(col_ind, nnz, "col_ind")? };
        let vr = unsafe { slice_or_err(re, nnz, "re")? };
        let vi = unsafe { slice_or_err(im, nnz, "im")? };
        let res = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            complex_csr64_create_impl,
            nrows,
            ncols,
            rp,
            ci,
            vr,
            vi
        )?;
        unsafe { write_out_handle(out_csr, res, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csr64_destroy(a: *mut LsComplexCsr64) {
    unsafe { destroy_handle(a) };
}

fn zcsr64_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexCsr64,
    x: &LsComplexVec,
    beta: LsComplex64,
    y: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexCsr64: TypedRef<R, F, Target = ComplexCsrMatrix64<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_zcsr64_spmv(a)")?;
    let x = x.borrow_typed("ls_zcsr64_spmv(x)")?;
    let y = y.borrow_typed_mut("ls_zcsr64_spmv(y)")?;
    zcsr_spmv_i64(
        ctx.client(),
        op,
        to_core_complex(alpha),
        a,
        x,
        to_core_complex(beta),
        y,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr64_spmv(
    ctx: *const LsContext,
    op: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexCsr64,
    x: *const LsComplexVec,
    beta: LsComplex64,
    y: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        let cop = parse_complex_op(op)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zcsr64_spmv_impl, cop, alpha, a, x, beta, y)
    })
}

fn zcsr64_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexCsr64,
    b: &LsComplexDense,
    beta: LsComplex64,
    c: &mut LsComplexDense,
) -> FfiResult<()>
where
    LsComplexCsr64: TypedRef<R, F, Target = ComplexCsrMatrix64<R, F>>,
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zcsr64_spmm(a)")?;
    let b = b.borrow_typed("ls_zcsr64_spmm(b)")?;
    let c = c.borrow_typed_mut("ls_zcsr64_spmm(c)")?;
    zcsr_spmm_i64(
        ctx.client(),
        op,
        to_core_complex(alpha),
        a,
        b,
        to_core_complex(beta),
        c,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr64_spmm(
    ctx: *const LsContext,
    op: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexCsr64,
    b: *const LsComplexDense,
    beta: LsComplex64,
    c: *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        let cop = parse_complex_op(op)?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zcsr64_spmm_impl, cop, alpha, a, b, beta, c)
    })
}

// ============================================================================
// Pillar 3: GPU Banded Direct Solvers (Tridiagonal & Pentadiagonal)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn gtsv2_nopivot_batch_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    m: usize,
    dl: &LsVec,
    d: &LsVec,
    du: &LsVec,
    x: &mut LsVec,
    batch_count: usize,
    batch_stride: usize,
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let dl = dl.borrow_typed("ls_gtsv2_nopivot(dl)")?;
    let d = d.borrow_typed("ls_gtsv2_nopivot(d)")?;
    let du = du.borrow_typed("ls_gtsv2_nopivot(du)")?;
    let x = x.borrow_typed_mut("ls_gtsv2_nopivot(x)")?;
    if batch_count == 1 && batch_stride == m {
        gtsv2_nopivot(ctx.client(), m, dl, d, du, x)?;
    } else {
        gtsv2_nopivot_strided_batch(ctx.client(), m, dl, d, du, x, batch_count, batch_stride)?;
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gtsv2_nopivot(
    ctx: *const LsContext,
    m: usize,
    dl: *const LsVec,
    d: *const LsVec,
    du: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(
            ctx,
            d.dtype(),
            gtsv2_nopivot_batch_impl,
            m,
            dl,
            d,
            du,
            x,
            1,
            m
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gtsv2_nopivot_strided_batch(
    ctx: *const LsContext,
    m: usize,
    dl: *const LsVec,
    d: *const LsVec,
    du: *const LsVec,
    x: *mut LsVec,
    batch_count: usize,
    batch_stride: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(
            ctx,
            d.dtype(),
            gtsv2_nopivot_batch_impl,
            m,
            dl,
            d,
            du,
            x,
            batch_count,
            batch_stride
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn gtsv2_batch_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    m: usize,
    dl: &LsVec,
    d: &LsVec,
    du: &LsVec,
    x: &mut LsVec,
    batch_count: usize,
    batch_stride: usize,
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let dl = dl.borrow_typed("ls_gtsv2(dl)")?;
    let d = d.borrow_typed("ls_gtsv2(d)")?;
    let du = du.borrow_typed("ls_gtsv2(du)")?;
    let x = x.borrow_typed_mut("ls_gtsv2(x)")?;
    if batch_count == 1 && batch_stride == m {
        gtsv2(ctx.client(), m, dl, d, du, x)?;
    } else {
        gtsv2_strided_batch(ctx.client(), m, dl, d, du, x, batch_count, batch_stride)?;
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gtsv2(
    ctx: *const LsContext,
    m: usize,
    dl: *const LsVec,
    d: *const LsVec,
    du: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, d.dtype(), gtsv2_batch_impl, m, dl, d, du, x, 1, m)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gtsv2_strided_batch(
    ctx: *const LsContext,
    m: usize,
    dl: *const LsVec,
    d: *const LsVec,
    du: *const LsVec,
    x: *mut LsVec,
    batch_count: usize,
    batch_stride: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(
            ctx,
            d.dtype(),
            gtsv2_batch_impl,
            m,
            dl,
            d,
            du,
            x,
            batch_count,
            batch_stride
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn zgtsv2_nopivot_batch_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    m: usize,
    dl: &LsComplexVec,
    d: &LsComplexVec,
    du: &LsComplexVec,
    x: &mut LsComplexVec,
    batch_count: usize,
    batch_stride: usize,
) -> FfiResult<()>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let dl = dl.borrow_typed("ls_zgtsv2_nopivot(dl)")?;
    let d = d.borrow_typed("ls_zgtsv2_nopivot(d)")?;
    let du = du.borrow_typed("ls_zgtsv2_nopivot(du)")?;
    let x = x.borrow_typed_mut("ls_zgtsv2_nopivot(x)")?;
    if batch_count == 1 && batch_stride == m {
        zgtsv2_nopivot(ctx.client(), m, dl, d, du, x)?;
    } else {
        zgtsv2_nopivot_strided_batch(ctx.client(), m, dl, d, du, x, batch_count, batch_stride)?;
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgtsv2_nopivot(
    ctx: *const LsContext,
    m: usize,
    dl: *const LsComplexVec,
    d: *const LsComplexVec,
    du: *const LsComplexVec,
    x: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(
            ctx,
            d.dtype(),
            zgtsv2_nopivot_batch_impl,
            m,
            dl,
            d,
            du,
            x,
            1,
            m
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgtsv2_nopivot_strided_batch(
    ctx: *const LsContext,
    m: usize,
    dl: *const LsComplexVec,
    d: *const LsComplexVec,
    du: *const LsComplexVec,
    x: *mut LsComplexVec,
    batch_count: usize,
    batch_stride: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(
            ctx,
            d.dtype(),
            zgtsv2_nopivot_batch_impl,
            m,
            dl,
            d,
            du,
            x,
            batch_count,
            batch_stride
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn zgtsv2_batch_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    m: usize,
    dl: &LsComplexVec,
    d: &LsComplexVec,
    du: &LsComplexVec,
    x: &mut LsComplexVec,
    batch_count: usize,
    batch_stride: usize,
) -> FfiResult<()>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let dl = dl.borrow_typed("ls_zgtsv2(dl)")?;
    let d = d.borrow_typed("ls_zgtsv2(d)")?;
    let du = du.borrow_typed("ls_zgtsv2(du)")?;
    let x = x.borrow_typed_mut("ls_zgtsv2(x)")?;
    if batch_count == 1 && batch_stride == m {
        zgtsv2(ctx.client(), m, dl, d, du, x)?;
    } else {
        zgtsv2_strided_batch(ctx.client(), m, dl, d, du, x, batch_count, batch_stride)?;
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgtsv2(
    ctx: *const LsContext,
    m: usize,
    dl: *const LsComplexVec,
    d: *const LsComplexVec,
    du: *const LsComplexVec,
    x: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, d.dtype(), zgtsv2_batch_impl, m, dl, d, du, x, 1, m)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgtsv2_strided_batch(
    ctx: *const LsContext,
    m: usize,
    dl: *const LsComplexVec,
    d: *const LsComplexVec,
    du: *const LsComplexVec,
    x: *mut LsComplexVec,
    batch_count: usize,
    batch_stride: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(
            ctx,
            d.dtype(),
            zgtsv2_batch_impl,
            m,
            dl,
            d,
            du,
            x,
            batch_count,
            batch_stride
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn gpsv_batch_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    m: usize,
    ds: &LsVec,
    dl: &LsVec,
    d: &LsVec,
    du: &LsVec,
    dw: &LsVec,
    x: &mut LsVec,
    batch_count: usize,
    batch_stride: usize,
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let ds = ds.borrow_typed("ls_gpsv(ds)")?;
    let dl = dl.borrow_typed("ls_gpsv(dl)")?;
    let d = d.borrow_typed("ls_gpsv(d)")?;
    let du = du.borrow_typed("ls_gpsv(du)")?;
    let dw = dw.borrow_typed("ls_gpsv(dw)")?;
    let x = x.borrow_typed_mut("ls_gpsv(x)")?;
    gpsv_strided_batch(
        ctx.client(),
        m,
        ds,
        dl,
        d,
        du,
        dw,
        x,
        batch_count,
        batch_stride,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gpsv_strided_batch(
    ctx: *const LsContext,
    m: usize,
    ds: *const LsVec,
    dl: *const LsVec,
    d: *const LsVec,
    du: *const LsVec,
    dw: *const LsVec,
    x: *mut LsVec,
    batch_count: usize,
    batch_stride: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let ds = unsafe { ref_or_err(ds, "ds")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let dw = unsafe { ref_or_err(dw, "dw")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(
            ctx,
            d.dtype(),
            gpsv_batch_impl,
            m,
            ds,
            dl,
            d,
            du,
            dw,
            x,
            batch_count,
            batch_stride
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn zgpsv_batch_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    m: usize,
    ds: &LsComplexVec,
    dl: &LsComplexVec,
    d: &LsComplexVec,
    du: &LsComplexVec,
    dw: &LsComplexVec,
    x: &mut LsComplexVec,
    batch_count: usize,
    batch_stride: usize,
) -> FfiResult<()>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let ds = ds.borrow_typed("ls_zgpsv(ds)")?;
    let dl = dl.borrow_typed("ls_zgpsv(dl)")?;
    let d = d.borrow_typed("ls_zgpsv(d)")?;
    let du = du.borrow_typed("ls_zgpsv(du)")?;
    let dw = dw.borrow_typed("ls_zgpsv(dw)")?;
    let x = x.borrow_typed_mut("ls_zgpsv(x)")?;
    zgpsv_strided_batch(
        ctx.client(),
        m,
        ds,
        dl,
        d,
        du,
        dw,
        x,
        batch_count,
        batch_stride,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgpsv_strided_batch(
    ctx: *const LsContext,
    m: usize,
    ds: *const LsComplexVec,
    dl: *const LsComplexVec,
    d: *const LsComplexVec,
    du: *const LsComplexVec,
    dw: *const LsComplexVec,
    x: *mut LsComplexVec,
    batch_count: usize,
    batch_stride: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let ds = unsafe { ref_or_err(ds, "ds")? };
        let dl = unsafe { ref_or_err(dl, "dl")? };
        let d = unsafe { ref_or_err(d, "d")? };
        let du = unsafe { ref_or_err(du, "du")? };
        let dw = unsafe { ref_or_err(dw, "dw")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(
            ctx,
            d.dtype(),
            zgpsv_batch_impl,
            m,
            ds,
            dl,
            d,
            du,
            dw,
            x,
            batch_count,
            batch_stride
        )
    })
}

// ============================================================================
// Pillar 4: cuDSS Diagnostics, Shifted Refactor, Built-in IR & Takahashi Selected Inv
// ============================================================================

// --- SparseCholesky ---

fn chol_mem_est_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    solver: &LsSparseCholesky,
) -> FfiResult<LsMemoryEstimate>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_sparse_cholesky_memory_estimates")?
        .memory_estimates()
        .into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_memory_estimates(
    ctx: *const LsContext,
    solver: *const LsSparseCholesky,
    out_est: *mut LsMemoryEstimate,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_est, "out_est")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), chol_mem_est_impl, solver)?;
        Ok(())
    })
}

fn chol_factor_nnz_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    solver: &LsSparseCholesky,
) -> FfiResult<usize>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_sparse_cholesky_factor_nnz")?
        .factor_nnz())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_factor_nnz(
    ctx: *const LsContext,
    solver: *const LsSparseCholesky,
    out_nnz: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_nnz, "out_nnz")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), chol_factor_nnz_impl, solver)?;
        Ok(())
    })
}

fn chol_extract_diag_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseCholesky,
) -> FfiResult<LsVec>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed("ls_sparse_cholesky_extract_diag")?;
    Ok(LsVec::from_typed(s.extract_diag(ctx.client())?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_extract_diag(
    ctx: *const LsContext,
    solver: *const LsSparseCholesky,
    out_diag: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let res = dispatch_ctx_dtype!(ctx, solver.dtype(), chol_extract_diag_impl, solver)?;
        unsafe { write_out_handle(out_diag, res, "out_diag") }
    })
}

fn chol_logdet_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseCholesky,
) -> FfiResult<LsLogDetResult>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
{
    let s = solver.borrow_typed("ls_sparse_cholesky_logdet")?;
    Ok(s.logdet(ctx.client())?.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_logdet(
    ctx: *const LsContext,
    solver: *const LsSparseCholesky,
    out_logdet: *mut LsLogDetResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_logdet, "out_logdet")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), chol_logdet_impl, solver)?;
        Ok(())
    })
}

fn chol_sel_inv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseCholesky,
) -> FfiResult<LsVec>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed("ls_sparse_cholesky_selected_diag_inv")?;
    Ok(LsVec::from_typed(s.selected_diag_inv(ctx.client())?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_selected_diag_inv(
    ctx: *const LsContext,
    solver: *const LsSparseCholesky,
    out_diag_inv: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let res = dispatch_ctx_dtype!(ctx, solver.dtype(), chol_sel_inv_impl, solver)?;
        unsafe { write_out_handle(out_diag_inv, res, "out_diag_inv") }
    })
}

fn chol_factorize_shifted_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky,
    a: &LsCsr,
    sigma: f64,
) -> FfiResult<()>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky_factorize_shifted(solver)")?;
    let a = a.borrow_typed("ls_sparse_cholesky_factorize_shifted(a)")?;
    s.factorize_shifted(ctx.client(), a, F::from_f64_val(sigma))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_factorize_shifted(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky,
    a: *const LsCsr,
    sigma: f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            chol_factorize_shifted_impl,
            solver,
            a,
            sigma
        )
    })
}

fn chol_factorize_shifted_diag_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky,
    a: &LsCsr,
    d_shift: &LsVec,
) -> FfiResult<()>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky_factorize_shifted_diag(solver)")?;
    let a = a.borrow_typed("ls_sparse_cholesky_factorize_shifted_diag(a)")?;
    let d = d_shift.borrow_typed("ls_sparse_cholesky_factorize_shifted_diag(d_shift)")?;
    s.factorize_shifted_diag(ctx.client(), a, d)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_factorize_shifted_diag(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky,
    a: *const LsCsr,
    d_shift: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let d = unsafe { ref_or_err(d_shift, "d_shift")? };
        dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            chol_factorize_shifted_diag_impl,
            solver,
            a,
            d
        )
    })
}

fn chol_solve_refined_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky,
    a: &LsCsr,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IrConfig,
) -> FfiResult<LsIrReport>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky_solve_refined(solver)")?;
    let a = a.borrow_typed("ls_sparse_cholesky_solve_refined(a)")?;
    let b = b.borrow_typed("ls_sparse_cholesky_solve_refined(b)")?;
    let x = x.borrow_typed_mut("ls_sparse_cholesky_solve_refined(x)")?;
    Ok(s.solve_refined(ctx.client(), a, b, x, cfg)?.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_solve_refined(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky,
    a: *const LsCsr,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIrConfig,
    out_report: *mut LsIrReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            IrConfig::default()
        } else {
            unsafe { (*config).to_core() }
        };
        let rep = dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            chol_solve_refined_impl,
            solver,
            a,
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

fn chol_solve_mat_refined_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky,
    a: &LsCsr,
    b: &LsDense,
    x: &mut LsDense,
    cfg: &IrConfig,
) -> FfiResult<LsIrReport>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky_solve_mat_refined(solver)")?;
    let a = a.borrow_typed("ls_sparse_cholesky_solve_mat_refined(a)")?;
    let b = b.borrow_typed("ls_sparse_cholesky_solve_mat_refined(b)")?;
    let x = x.borrow_typed_mut("ls_sparse_cholesky_solve_mat_refined(x)")?;
    Ok(s.solve_mat_refined(ctx.client(), a, b, x, cfg)?.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_solve_mat_refined(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky,
    a: *const LsCsr,
    b: *const LsDense,
    x: *mut LsDense,
    config: *const LsIrConfig,
    out_report: *mut LsIrReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            IrConfig::default()
        } else {
            unsafe { (*config).to_core() }
        };
        let rep = dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            chol_solve_mat_refined_impl,
            solver,
            a,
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

// --- SparseLdlt ---

fn ldlt_mem_est_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    solver: &LsSparseLdlt,
) -> FfiResult<LsMemoryEstimate>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_sparse_ldlt_memory_estimates")?
        .memory_estimates()
        .into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_memory_estimates(
    ctx: *const LsContext,
    solver: *const LsSparseLdlt,
    out_est: *mut LsMemoryEstimate,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_est, "out_est")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), ldlt_mem_est_impl, solver)?;
        Ok(())
    })
}

fn ldlt_factor_nnz_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    solver: &LsSparseLdlt,
) -> FfiResult<usize>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_sparse_ldlt_factor_nnz")?
        .factor_nnz())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_factor_nnz(
    ctx: *const LsContext,
    solver: *const LsSparseLdlt,
    out_nnz: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_nnz, "out_nnz")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), ldlt_factor_nnz_impl, solver)?;
        Ok(())
    })
}

fn ldlt_logdet_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseLdlt,
) -> FfiResult<LsLogDetResult>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_sparse_ldlt_logdet")?
        .logdet(ctx.client())?
        .into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_logdet(
    ctx: *const LsContext,
    solver: *const LsSparseLdlt,
    out_logdet: *mut LsLogDetResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_logdet, "out_logdet")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), ldlt_logdet_impl, solver)?;
        Ok(())
    })
}

fn ldlt_sel_inv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseLdlt,
) -> FfiResult<LsVec>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed("ls_sparse_ldlt_selected_diag_inv")?;
    Ok(LsVec::from_typed(s.selected_diag_inv(ctx.client())?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_selected_diag_inv(
    ctx: *const LsContext,
    solver: *const LsSparseLdlt,
    out_diag_inv: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let res = dispatch_ctx_dtype!(ctx, solver.dtype(), ldlt_sel_inv_impl, solver)?;
        unsafe { write_out_handle(out_diag_inv, res, "out_diag_inv") }
    })
}

fn ldlt_factorize_shifted_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLdlt,
    a: &LsCsr,
    sigma: f64,
) -> FfiResult<LsInertia>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_ldlt_factorize_shifted(solver)")?;
    let a = a.borrow_typed("ls_sparse_ldlt_factorize_shifted(a)")?;
    Ok(
        s.factorize_shifted(ctx.client(), a, F::from_f64_val(sigma))?
            .into(),
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_factorize_shifted(
    ctx: *const LsContext,
    solver: *mut LsSparseLdlt,
    a: *const LsCsr,
    sigma: f64,
    out_inertia: *mut LsInertia,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let inertia = dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            ldlt_factorize_shifted_impl,
            solver,
            a,
            sigma
        )?;
        if !out_inertia.is_null() {
            unsafe { *out_inertia = inertia };
        }
        Ok(())
    })
}

fn ldlt_solve_refined_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLdlt,
    a: &LsCsr,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IrConfig,
) -> FfiResult<LsIrReport>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_ldlt_solve_refined(solver)")?;
    let a = a.borrow_typed("ls_sparse_ldlt_solve_refined(a)")?;
    let b = b.borrow_typed("ls_sparse_ldlt_solve_refined(b)")?;
    let x = x.borrow_typed_mut("ls_sparse_ldlt_solve_refined(x)")?;
    Ok(s.solve_refined(ctx.client(), a, b, x, cfg)?.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_solve_refined(
    ctx: *const LsContext,
    solver: *mut LsSparseLdlt,
    a: *const LsCsr,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIrConfig,
    out_report: *mut LsIrReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            IrConfig::default()
        } else {
            unsafe { (*config).to_core() }
        };
        let rep = dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            ldlt_solve_refined_impl,
            solver,
            a,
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

// --- SparseLu ---

fn lu_mem_est_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    solver: &LsSparseLu,
) -> FfiResult<LsMemoryEstimate>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_sparse_lu_memory_estimates")?
        .memory_estimates()
        .into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_memory_estimates(
    ctx: *const LsContext,
    solver: *const LsSparseLu,
    out_est: *mut LsMemoryEstimate,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_est, "out_est")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), lu_mem_est_impl, solver)?;
        Ok(())
    })
}

fn lu_factor_nnz_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    solver: &LsSparseLu,
) -> FfiResult<usize>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
{
    Ok(solver.borrow_typed("ls_sparse_lu_factor_nnz")?.factor_nnz())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_factor_nnz(
    ctx: *const LsContext,
    solver: *const LsSparseLu,
    out_nnz: *mut usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_nnz, "out_nnz")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), lu_factor_nnz_impl, solver)?;
        Ok(())
    })
}

fn lu_extract_diag_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseLu,
) -> FfiResult<LsVec>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    Ok(LsVec::from_typed(
        solver
            .borrow_typed("ls_sparse_lu_extract_diag")?
            .extract_diag(ctx.client())?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_extract_diag(
    ctx: *const LsContext,
    solver: *const LsSparseLu,
    out_diag: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let res = dispatch_ctx_dtype!(ctx, solver.dtype(), lu_extract_diag_impl, solver)?;
        unsafe { write_out_handle(out_diag, res, "out_diag") }
    })
}

fn lu_logdet_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseLu,
) -> FfiResult<LsLogDetResult>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_sparse_lu_logdet")?
        .logdet(ctx.client())?
        .into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_logdet(
    ctx: *const LsContext,
    solver: *const LsSparseLu,
    out_logdet: *mut LsLogDetResult,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_logdet, "out_logdet")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), lu_logdet_impl, solver)?;
        Ok(())
    })
}

fn lu_factorize_shifted_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLu,
    a: &LsCsr,
    sigma: f64,
) -> FfiResult<()>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_lu_factorize_shifted(solver)")?;
    let a = a.borrow_typed("ls_sparse_lu_factorize_shifted(a)")?;
    s.factorize_shifted(ctx.client(), a, F::from_f64_val(sigma))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_factorize_shifted(
    ctx: *const LsContext,
    solver: *mut LsSparseLu,
    a: *const LsCsr,
    sigma: f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        dispatch_ctx_dtype!(ctx, a.dtype(), lu_factorize_shifted_impl, solver, a, sigma)
    })
}

fn lu_solve_refined_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLu,
    a: &LsCsr,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &IrConfig,
) -> FfiResult<LsIrReport>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_lu_solve_refined(solver)")?;
    let a = a.borrow_typed("ls_sparse_lu_solve_refined(a)")?;
    let b = b.borrow_typed("ls_sparse_lu_solve_refined(b)")?;
    let x = x.borrow_typed_mut("ls_sparse_lu_solve_refined(x)")?;
    Ok(s.solve_refined(ctx.client(), a, b, x, cfg)?.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_solve_refined(
    ctx: *const LsContext,
    solver: *mut LsSparseLu,
    a: *const LsCsr,
    b: *const LsVec,
    x: *mut LsVec,
    config: *const LsIrConfig,
    out_report: *mut LsIrReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        let cfg = if config.is_null() {
            IrConfig::default()
        } else {
            unsafe { (*config).to_core() }
        };
        let rep =
            dispatch_ctx_dtype!(ctx, a.dtype(), lu_solve_refined_impl, solver, a, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

// ============================================================================
// Pillar 5: Schur Complement, Batched Direct Solvers & Hybrid Out-of-Core
// ============================================================================

// --- SparseSchurSolver ---

fn schur_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    schur_indices: &[usize],
    kind: SchurFactorKind,
    ordering: Ordering,
) -> FfiResult<LsSparseSchur>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsSparseSchur: TypedRef<R, F, Target = SparseSchurSolver<R, F>>,
{
    let a = a.borrow_typed("ls_sparse_schur_analyze")?;
    let s = SparseSchurSolver::analyze(ctx.client(), a, schur_indices, kind, ordering)?;
    Ok(LsSparseSchur::from_typed(s))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_schur_analyze(
    ctx: *const LsContext,
    a: *const LsCsr,
    schur_indices: *const usize,
    num_schur: usize,
    kind: LsSchurFactorKind,
    ordering: LsOrdering,
    out_solver: *mut *mut LsSparseSchur,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let idx = unsafe { slice_or_err(schur_indices, num_schur, "schur_indices")? };
        let k = parse_schur_factor_kind(kind)?;
        let ord = parse_ordering(ordering)?;
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), schur_analyze_impl, a, idx, k, ord)?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn schur_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseSchur,
    a: &LsCsr,
) -> FfiResult<()>
where
    LsSparseSchur: TypedRef<R, F, Target = SparseSchurSolver<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_schur_factorize(solver)")?;
    let a = a.borrow_typed("ls_sparse_schur_factorize(a)")?;
    s.factorize(ctx.client(), a)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_schur_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseSchur,
    a: *const LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        dispatch_ctx_dtype!(ctx, a.dtype(), schur_factorize_impl, solver, a)
    })
}

fn schur_comp_dense_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseSchur,
) -> FfiResult<LsDense>
where
    LsSparseSchur: TypedRef<R, F, Target = SparseSchurSolver<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let s = solver.borrow_typed("ls_sparse_schur_complement_dense")?;
    let d = s.schur_complement_dense()?;
    let host = d.to_col_major_vec(ctx.client())?;
    let cloned = DenseMatrix::from_col_major(ctx.client(), d.nrows(), d.ncols(), &host)?;
    Ok(LsDense::from_typed(cloned))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_schur_complement_dense(
    ctx: *const LsContext,
    solver: *const LsSparseSchur,
    out_schur: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let res = dispatch_ctx_dtype!(ctx, solver.dtype(), schur_comp_dense_impl, solver)?;
        unsafe { write_out_handle(out_schur, res, "out_schur") }
    })
}

fn schur_comp_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &LsSparseSchur,
    tol: f64,
) -> FfiResult<LsCsr>
where
    LsSparseSchur: TypedRef<R, F, Target = SparseSchurSolver<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed("ls_sparse_schur_complement_csr")?;
    Ok(LsCsr::from_typed(s.schur_complement_csr(
        ctx.client(),
        F::from_f64_val(tol),
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_schur_complement_csr(
    ctx: *const LsContext,
    solver: *const LsSparseSchur,
    tol: f64,
    out_schur: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let res = dispatch_ctx_dtype!(ctx, solver.dtype(), schur_comp_csr_impl, solver, tol)?;
        unsafe { write_out_handle(out_schur, res, "out_schur") }
    })
}

fn schur_fwd_elim_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseSchur,
    b: &LsVec,
) -> FfiResult<LsVec>
where
    LsSparseSchur: TypedRef<R, F, Target = SparseSchurSolver<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_schur_forward_eliminate(solver)")?;
    let b = b.borrow_typed("ls_sparse_schur_forward_eliminate(b)")?;
    Ok(LsVec::from_typed(s.forward_eliminate(ctx.client(), b)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_schur_forward_eliminate(
    ctx: *const LsContext,
    solver: *mut LsSparseSchur,
    b: *const LsVec,
    out_rhs_s: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let res = dispatch_ctx_dtype!(ctx, b.dtype(), schur_fwd_elim_impl, solver, b)?;
        unsafe { write_out_handle(out_rhs_s, res, "out_rhs_s") }
    })
}

fn schur_back_sub_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseSchur,
    b: &LsVec,
    x_s: &LsVec,
    x_full: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseSchur: TypedRef<R, F, Target = SparseSchurSolver<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_schur_back_substitute(solver)")?;
    let b = b.borrow_typed("ls_sparse_schur_back_substitute(b)")?;
    let x_s = x_s.borrow_typed("ls_sparse_schur_back_substitute(x_s)")?;
    let x_full = x_full.borrow_typed_mut("ls_sparse_schur_back_substitute(x_full)")?;
    s.back_substitute(ctx.client(), b, x_s, x_full)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_schur_back_substitute(
    ctx: *const LsContext,
    solver: *mut LsSparseSchur,
    b: *const LsVec,
    x_s: *const LsVec,
    x_full: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x_s = unsafe { ref_or_err(x_s, "x_s")? };
        let x_full = unsafe { mut_or_err(x_full, "x_full")? };
        dispatch_ctx_dtype!(ctx, b.dtype(), schur_back_sub_impl, solver, b, x_s, x_full)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_schur_destroy(solver: *mut LsSparseSchur) {
    unsafe { destroy_handle(solver) };
}

// --- BatchedSparseCholesky ---

fn batched_chol_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    template: &LsCsr,
    batch_size: usize,
    ordering: Ordering,
) -> FfiResult<LsBatchedSparseCholesky>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsBatchedSparseCholesky: TypedRef<R, F, Target = BatchedSparseCholesky<R, F>>,
{
    let a = template.borrow_typed("ls_batched_sparse_cholesky_analyze_uniform")?;
    let s = BatchedSparseCholesky::analyze_uniform(ctx.client(), a, batch_size, ordering)?;
    Ok(LsBatchedSparseCholesky::from_typed(s))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_cholesky_analyze_uniform(
    ctx: *const LsContext,
    template: *const LsCsr,
    batch_size: usize,
    ordering: LsOrdering,
    out_solver: *mut *mut LsBatchedSparseCholesky,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let template = unsafe { ref_or_err(template, "template")? };
        let ord = parse_ordering(ordering)?;
        let res = dispatch_ctx_dtype!(
            ctx,
            template.dtype(),
            batched_chol_analyze_impl,
            template,
            batch_size,
            ord
        )?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn batched_chol_is_gpu_uniform_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    solver: &LsBatchedSparseCholesky,
) -> FfiResult<bool>
where
    LsBatchedSparseCholesky: TypedRef<R, F, Target = BatchedSparseCholesky<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_batched_sparse_cholesky_is_gpu_uniform")?
        .is_gpu_uniform_batched())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_cholesky_is_gpu_uniform(
    ctx: *const LsContext,
    solver: *const LsBatchedSparseCholesky,
    out_flag: *mut c_int,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_flag, "out_flag")? };
        let f = dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_chol_is_gpu_uniform_impl,
            solver
        )?;
        *out = c_int::from(f);
        Ok(())
    })
}

fn batched_chol_factorize_batch_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsBatchedSparseCholesky,
    matrices: &[&LsCsr],
) -> FfiResult<()>
where
    LsBatchedSparseCholesky: TypedRef<R, F, Target = BatchedSparseCholesky<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_batched_sparse_cholesky_factorize_batch(solver)")?;
    let mut refs = Vec::with_capacity(matrices.len());
    for m in matrices {
        refs.push(m.borrow_typed("ls_batched_sparse_cholesky_factorize_batch(mat)")?);
    }
    s.factorize_batch(ctx.client(), &refs)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_cholesky_factorize_batch(
    ctx: *const LsContext,
    solver: *mut LsBatchedSparseCholesky,
    matrices: *const *const LsCsr,
    batch_size: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let ptrs = unsafe { slice_or_err(matrices, batch_size, "matrices")? };
        let mut refs = Vec::with_capacity(batch_size);
        for &p in ptrs {
            refs.push(unsafe { ref_or_err(p, "matrices[i]")? });
        }
        dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_chol_factorize_batch_impl,
            solver,
            &refs
        )
    })
}

fn batched_chol_factorize_packed_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsBatchedSparseCholesky,
    packed_vals: &LsVec,
) -> FfiResult<()>
where
    LsBatchedSparseCholesky: TypedRef<R, F, Target = BatchedSparseCholesky<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_batched_sparse_cholesky_factorize_packed(solver)")?;
    let v = packed_vals.borrow_typed("ls_batched_sparse_cholesky_factorize_packed(vals)")?;
    s.factorize_packed_values(ctx.client(), v)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_cholesky_factorize_packed(
    ctx: *const LsContext,
    solver: *mut LsBatchedSparseCholesky,
    packed_values: *const LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let vals = unsafe { ref_or_err(packed_values, "packed_values")? };
        dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_chol_factorize_packed_impl,
            solver,
            vals
        )
    })
}

fn batched_chol_solve_packed_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsBatchedSparseCholesky,
    packed_b: &LsVec,
    packed_x: &mut LsVec,
) -> FfiResult<()>
where
    LsBatchedSparseCholesky: TypedRef<R, F, Target = BatchedSparseCholesky<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_batched_sparse_cholesky_solve_packed(solver)")?;
    let b = packed_b.borrow_typed("ls_batched_sparse_cholesky_solve_packed(b)")?;
    let x = packed_x.borrow_typed_mut("ls_batched_sparse_cholesky_solve_packed(x)")?;
    s.solve_packed(ctx.client(), b, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_cholesky_solve_packed(
    ctx: *const LsContext,
    solver: *mut LsBatchedSparseCholesky,
    packed_b: *const LsVec,
    packed_x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b = unsafe { ref_or_err(packed_b, "packed_b")? };
        let x = unsafe { mut_or_err(packed_x, "packed_x")? };
        dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_chol_solve_packed_impl,
            solver,
            b,
            x
        )
    })
}

fn batched_chol_solve_batch_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsBatchedSparseCholesky,
    rhs: &[&LsVec],
    x: &mut [&mut LsVec],
) -> FfiResult<()>
where
    LsBatchedSparseCholesky: TypedRef<R, F, Target = BatchedSparseCholesky<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_batched_sparse_cholesky_solve_batch(solver)")?;
    let mut b_refs = Vec::with_capacity(rhs.len());
    for r in rhs {
        b_refs.push(r.borrow_typed("ls_batched_sparse_cholesky_solve_batch(rhs)")?);
    }
    let mut x_refs = Vec::with_capacity(x.len());
    for xv in x.iter_mut() {
        x_refs.push(xv.borrow_typed_mut("ls_batched_sparse_cholesky_solve_batch(x)")?);
    }
    s.solve_batch(ctx.client(), &b_refs, &mut x_refs)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_cholesky_solve_batch(
    ctx: *const LsContext,
    solver: *mut LsBatchedSparseCholesky,
    rhs: *const *const LsVec,
    x: *const *mut LsVec,
    batch_size: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b_ptrs = unsafe { slice_or_err(rhs, batch_size, "rhs")? };
        let x_ptrs = unsafe { slice_or_err(x, batch_size, "x")? };
        let mut b_refs = Vec::with_capacity(batch_size);
        for &p in b_ptrs {
            b_refs.push(unsafe { ref_or_err(p, "rhs[i]")? });
        }
        // Check no aliasing pointers in x_ptrs before creating &mut references.
        for i in 0..batch_size {
            if x_ptrs[i].is_null() {
                return Err(FfiError::null("x[i]"));
            }
            for j in (i + 1)..batch_size {
                if x_ptrs[i] == x_ptrs[j] {
                    return Err(FfiError::invalid("aliasing pointers in x batch array"));
                }
            }
        }
        let mut x_refs: Vec<&mut LsVec> = Vec::with_capacity(batch_size);
        for &p in x_ptrs {
            x_refs.push(unsafe { &mut *p });
        }
        dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_chol_solve_batch_impl,
            solver,
            &b_refs,
            &mut x_refs
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_cholesky_destroy(solver: *mut LsBatchedSparseCholesky) {
    unsafe { destroy_handle(solver) };
}

// --- BatchedSparseLdlt ---

fn batched_ldlt_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    template: &LsCsr,
    batch_size: usize,
    ordering: Ordering,
    cfg: LdltConfig,
) -> FfiResult<LsBatchedSparseLdlt>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsBatchedSparseLdlt: TypedRef<R, F, Target = BatchedSparseLdlt<R, F>>,
{
    let a = template.borrow_typed("ls_batched_sparse_ldlt_analyze_uniform")?;
    let s = BatchedSparseLdlt::analyze_uniform(ctx.client(), a, batch_size, ordering, cfg)?;
    Ok(LsBatchedSparseLdlt::from_typed(s))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_ldlt_analyze_uniform(
    ctx: *const LsContext,
    template: *const LsCsr,
    batch_size: usize,
    ordering: LsOrdering,
    config: *const LsLdltConfig,
    out_solver: *mut *mut LsBatchedSparseLdlt,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let template = unsafe { ref_or_err(template, "template")? };
        let ord = parse_ordering(ordering)?;
        let cfg = if config.is_null() {
            LdltConfig::default()
        } else {
            LdltConfig::from(unsafe { *config })
        };
        let res = dispatch_ctx_dtype!(
            ctx,
            template.dtype(),
            batched_ldlt_analyze_impl,
            template,
            batch_size,
            ord,
            cfg
        )?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn batched_ldlt_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsBatchedSparseLdlt,
    matrices: &[&LsCsr],
) -> FfiResult<()>
where
    LsBatchedSparseLdlt: TypedRef<R, F, Target = BatchedSparseLdlt<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_batched_sparse_ldlt_factorize_batch(solver)")?;
    let mut refs = Vec::with_capacity(matrices.len());
    for m in matrices {
        refs.push(m.borrow_typed("ls_batched_sparse_ldlt_factorize_batch(mat)")?);
    }
    let _ = s.factorize_batch(ctx.client(), &refs)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_ldlt_factorize_batch(
    ctx: *const LsContext,
    solver: *mut LsBatchedSparseLdlt,
    matrices: *const *const LsCsr,
    batch_size: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let ptrs = unsafe { slice_or_err(matrices, batch_size, "matrices")? };
        let mut refs = Vec::with_capacity(batch_size);
        for &p in ptrs {
            refs.push(unsafe { ref_or_err(p, "matrices[i]")? });
        }
        dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_ldlt_factorize_impl,
            solver,
            &refs
        )
    })
}

fn batched_ldlt_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsBatchedSparseLdlt,
    rhs: &[&LsVec],
    x: &mut [&mut LsVec],
) -> FfiResult<()>
where
    LsBatchedSparseLdlt: TypedRef<R, F, Target = BatchedSparseLdlt<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_batched_sparse_ldlt_solve_batch(solver)")?;
    let mut b_refs = Vec::with_capacity(rhs.len());
    for r in rhs {
        b_refs.push(r.borrow_typed("ls_batched_sparse_ldlt_solve_batch(rhs)")?);
    }
    let mut x_refs = Vec::with_capacity(x.len());
    for xv in x.iter_mut() {
        x_refs.push(xv.borrow_typed_mut("ls_batched_sparse_ldlt_solve_batch(x)")?);
    }
    s.solve_batch(ctx.client(), &b_refs, &mut x_refs)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_ldlt_solve_batch(
    ctx: *const LsContext,
    solver: *mut LsBatchedSparseLdlt,
    rhs: *const *const LsVec,
    x: *const *mut LsVec,
    batch_size: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b_ptrs = unsafe { slice_or_err(rhs, batch_size, "rhs")? };
        let x_ptrs = unsafe { slice_or_err(x, batch_size, "x")? };
        let mut b_refs = Vec::with_capacity(batch_size);
        for &p in b_ptrs {
            b_refs.push(unsafe { ref_or_err(p, "rhs[i]")? });
        }
        for i in 0..batch_size {
            if x_ptrs[i].is_null() {
                return Err(FfiError::null("x[i]"));
            }
            for j in (i + 1)..batch_size {
                if x_ptrs[i] == x_ptrs[j] {
                    return Err(FfiError::invalid("aliasing pointers in x batch array"));
                }
            }
        }
        let mut x_refs: Vec<&mut LsVec> = Vec::with_capacity(batch_size);
        for &p in x_ptrs {
            x_refs.push(unsafe { &mut *p });
        }
        dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_ldlt_solve_impl,
            solver,
            &b_refs,
            &mut x_refs
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_ldlt_destroy(solver: *mut LsBatchedSparseLdlt) {
    unsafe { destroy_handle(solver) };
}

// --- BatchedSparseLu ---

fn batched_lu_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    template: &LsCsr,
    batch_size: usize,
    cfg: &SparseLuConfig,
) -> FfiResult<LsBatchedSparseLu>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsBatchedSparseLu: TypedRef<R, F, Target = BatchedSparseLu<R, F>>,
{
    let a = template.borrow_typed("ls_batched_sparse_lu_analyze_uniform")?;
    let s = BatchedSparseLu::analyze_uniform(ctx.client(), a, batch_size, cfg)?;
    Ok(LsBatchedSparseLu::from_typed(s))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_lu_analyze_uniform(
    ctx: *const LsContext,
    template: *const LsCsr,
    batch_size: usize,
    config: *const LsSparseLuConfig,
    out_solver: *mut *mut LsBatchedSparseLu,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let template = unsafe { ref_or_err(template, "template")? };
        let cfg = if config.is_null() {
            SparseLuConfig::default()
        } else {
            SparseLuConfig::try_from(unsafe { *config })?
        };
        let res = dispatch_ctx_dtype!(
            ctx,
            template.dtype(),
            batched_lu_analyze_impl,
            template,
            batch_size,
            &cfg
        )?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn batched_lu_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsBatchedSparseLu,
    matrices: &[&LsCsr],
) -> FfiResult<()>
where
    LsBatchedSparseLu: TypedRef<R, F, Target = BatchedSparseLu<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_batched_sparse_lu_factorize_batch(solver)")?;
    let mut refs = Vec::with_capacity(matrices.len());
    for m in matrices {
        refs.push(m.borrow_typed("ls_batched_sparse_lu_factorize_batch(mat)")?);
    }
    s.factorize_batch(ctx.client(), &refs)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_lu_factorize_batch(
    ctx: *const LsContext,
    solver: *mut LsBatchedSparseLu,
    matrices: *const *const LsCsr,
    batch_size: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let ptrs = unsafe { slice_or_err(matrices, batch_size, "matrices")? };
        let mut refs = Vec::with_capacity(batch_size);
        for &p in ptrs {
            refs.push(unsafe { ref_or_err(p, "matrices[i]")? });
        }
        dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_lu_factorize_impl,
            solver,
            &refs
        )
    })
}

fn batched_lu_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsBatchedSparseLu,
    rhs: &[&LsVec],
    x: &mut [&mut LsVec],
) -> FfiResult<()>
where
    LsBatchedSparseLu: TypedRef<R, F, Target = BatchedSparseLu<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_batched_sparse_lu_solve_batch(solver)")?;
    let mut b_refs = Vec::with_capacity(rhs.len());
    for r in rhs {
        b_refs.push(r.borrow_typed("ls_batched_sparse_lu_solve_batch(rhs)")?);
    }
    let mut x_refs = Vec::with_capacity(x.len());
    for xv in x.iter_mut() {
        x_refs.push(xv.borrow_typed_mut("ls_batched_sparse_lu_solve_batch(x)")?);
    }
    s.solve_batch(ctx.client(), &b_refs, &mut x_refs)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_lu_solve_batch(
    ctx: *const LsContext,
    solver: *mut LsBatchedSparseLu,
    rhs: *const *const LsVec,
    x: *const *mut LsVec,
    batch_size: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b_ptrs = unsafe { slice_or_err(rhs, batch_size, "rhs")? };
        let x_ptrs = unsafe { slice_or_err(x, batch_size, "x")? };
        let mut b_refs = Vec::with_capacity(batch_size);
        for &p in b_ptrs {
            b_refs.push(unsafe { ref_or_err(p, "rhs[i]")? });
        }
        for i in 0..batch_size {
            if x_ptrs[i].is_null() {
                return Err(FfiError::null("x[i]"));
            }
            for j in (i + 1)..batch_size {
                if x_ptrs[i] == x_ptrs[j] {
                    return Err(FfiError::invalid("aliasing pointers in x batch array"));
                }
            }
        }
        let mut x_refs: Vec<&mut LsVec> = Vec::with_capacity(batch_size);
        for &p in x_ptrs {
            x_refs.push(unsafe { &mut *p });
        }
        dispatch_ctx_dtype!(
            ctx,
            solver.dtype(),
            batched_lu_solve_impl,
            solver,
            &b_refs,
            &mut x_refs
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_sparse_lu_destroy(solver: *mut LsBatchedSparseLu) {
    unsafe { destroy_handle(solver) };
}

// --- HybridSparseCholesky ---

fn hybrid_chol_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    ordering: Ordering,
    cfg: libresparse_core::HybridMemoryConfig,
) -> FfiResult<LsHybridSparseCholesky>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsHybridSparseCholesky: TypedRef<R, F, Target = HybridSparseCholesky<R, F>>,
{
    let a = a.borrow_typed("ls_hybrid_sparse_cholesky_analyze")?;
    let s = HybridSparseCholesky::analyze_csr(ctx.client(), a, ordering, cfg)?;
    Ok(LsHybridSparseCholesky::from_typed(s))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hybrid_sparse_cholesky_analyze(
    ctx: *const LsContext,
    a: *const LsCsr,
    ordering: LsOrdering,
    config: *const LsHybridMemoryConfig,
    out_solver: *mut *mut LsHybridSparseCholesky,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let ord = parse_ordering(ordering)?;
        let cfg = if config.is_null() {
            libresparse_core::HybridMemoryConfig::default()
        } else {
            unsafe { (*config).to_core() }
        };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), hybrid_chol_analyze_impl, a, ord, cfg)?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn hybrid_chol_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsHybridSparseCholesky,
    a: &LsCsr,
) -> FfiResult<()>
where
    LsHybridSparseCholesky: TypedRef<R, F, Target = HybridSparseCholesky<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_hybrid_sparse_cholesky_factorize(solver)")?;
    let a = a.borrow_typed("ls_hybrid_sparse_cholesky_factorize(a)")?;
    s.factorize(ctx.client(), a)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hybrid_sparse_cholesky_factorize(
    ctx: *const LsContext,
    solver: *mut LsHybridSparseCholesky,
    a: *const LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        dispatch_ctx_dtype!(ctx, a.dtype(), hybrid_chol_factorize_impl, solver, a)
    })
}

fn hybrid_chol_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsHybridSparseCholesky,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsHybridSparseCholesky: TypedRef<R, F, Target = HybridSparseCholesky<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_hybrid_sparse_cholesky_solve(solver)")?;
    let b = b.borrow_typed("ls_hybrid_sparse_cholesky_solve(b)")?;
    let x = x.borrow_typed_mut("ls_hybrid_sparse_cholesky_solve(x)")?;
    s.solve(ctx.client(), b, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hybrid_sparse_cholesky_solve(
    ctx: *const LsContext,
    solver: *mut LsHybridSparseCholesky,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, b.dtype(), hybrid_chol_solve_impl, solver, b, x)
    })
}

fn hybrid_chol_stats_impl<R: Backend, F: FfiScalar>(
    _ctx: &GpuContext<R>,
    solver: &LsHybridSparseCholesky,
) -> FfiResult<LsHybridStats>
where
    LsHybridSparseCholesky: TypedRef<R, F, Target = HybridSparseCholesky<R, F>>,
{
    Ok(solver
        .borrow_typed("ls_hybrid_sparse_cholesky_stats")?
        .stats()
        .into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hybrid_sparse_cholesky_stats(
    ctx: *const LsContext,
    solver: *const LsHybridSparseCholesky,
    out_stats: *mut LsHybridStats,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { ref_or_err(solver, "solver")? };
        let out = unsafe { mut_or_err(out_stats, "out_stats")? };
        *out = dispatch_ctx_dtype!(ctx, solver.dtype(), hybrid_chol_stats_impl, solver)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_hybrid_sparse_cholesky_destroy(solver: *mut LsHybridSparseCholesky) {
    unsafe { destroy_handle(solver) };
}
