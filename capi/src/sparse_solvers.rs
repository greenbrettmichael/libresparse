//! Sparse direct solvers (`SparseCholesky`, `SparseLdlt`, `SparseLu`, `SparseQr`) and
//! mixed-precision iterative refinement FFI.

use core::ffi::c_int;

use libresparse_core::{
    Backend, CsrMatrix, DenseMatrix, DeviceVec, GpuContext, LdltConfig, Ordering, RefinementConfig,
    SparseCholesky, SparseLdlt, SparseLu, SparseLuConfig, SparseQr, Transpose,
    mixed_precision_dense_cholesky_solve, mixed_precision_sparse_cholesky_refine,
    mixed_precision_sparse_cholesky_solve,
};

use crate::error::{
    FfiError, FfiResult, LsStatus, destroy_handle, ffi_exec, mut_or_err, ref_or_err, slice_or_err,
    write_out_handle,
};
use crate::types::{
    FfiScalar, LS_DTYPE_F32, LS_DTYPE_F64, LsContext, LsCsr, LsDense, LsDtype, LsInertia,
    LsLdltConfig, LsOrdering, LsRefinementConfig, LsRefinementReport, LsSparseCholesky,
    LsSparseLdlt, LsSparseLu, LsSparseLuConfig, LsSparseQr, LsTranspose, LsVec,
    SparseCholeskyInner, SparseLdltInner, SparseLuInner, SparseQrInner, TypedRef, parse_ordering,
    parse_transpose,
};

// ============================================================================
// Helper: read CSR host pattern length safely from row_ptr[0..=nrows]
// ============================================================================

unsafe fn read_pattern_slices<'a>(
    nrows: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
) -> FfiResult<(&'a [i32], &'a [i32])> {
    let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr") }?;
    let nnz_i32 = *rp.last().unwrap_or(&0);
    if nnz_i32 < 0 {
        return Err(FfiError::invalid(format!(
            "row_ptr[{nrows}] is negative ({nnz_i32})"
        )));
    }
    let ci = unsafe { slice_or_err(col_ind, nnz_i32 as usize, "col_ind") }?;
    Ok((rp, ci))
}

// ============================================================================
// SparseCholesky (`ls_sparse_cholesky_*`)
// ============================================================================

fn spchol_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    ordering: Ordering,
) -> FfiResult<LsSparseCholesky>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
{
    Ok(LsSparseCholesky::from_typed(
        SparseCholesky::<R, F>::analyze(ctx, n, row_ptr, col_ind, ordering)?,
    ))
}

fn spchol_analyze_csr_impl<R: Backend, Dst: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    ordering: Ordering,
) -> FfiResult<LsSparseCholesky>
where
    LsSparseCholesky: TypedRef<R, Dst, Target = SparseCholesky<R, Dst>>,
    LsCsr:
        TypedRef<R, f32, Target = CsrMatrix<R, f32>> + TypedRef<R, f64, Target = CsrMatrix<R, f64>>,
{
    let solver = match a.dtype() {
        LS_DTYPE_F32 => {
            let am =
                <LsCsr as TypedRef<R, f32>>::borrow_typed(a, "ls_sparse_cholesky_analyze_csr")?;
            SparseCholesky::<R, Dst>::analyze_csr(ctx, am, ordering)?
        }
        LS_DTYPE_F64 => {
            let am =
                <LsCsr as TypedRef<R, f64>>::borrow_typed(a, "ls_sparse_cholesky_analyze_csr")?;
            SparseCholesky::<R, Dst>::analyze_csr(ctx, am, ordering)?
        }
        dt => return Err(FfiError::invalid(format!("invalid CSR dtype: {dt}"))),
    };
    Ok(LsSparseCholesky::from_typed(solver))
}

fn spchol_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky,
    a: &LsCsr,
) -> FfiResult<()>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky_factorize")?;
    let am = a.borrow_typed("ls_sparse_cholesky_factorize")?;
    s.factorize(ctx, am)?;
    Ok(())
}

fn spchol_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky_solve")?;
    let bv = b.borrow_typed("ls_sparse_cholesky_solve")?;
    let xv = x.borrow_typed_mut("ls_sparse_cholesky_solve")?;
    s.solve(ctx, bv, xv)?;
    Ok(())
}

fn spchol_solve_mat_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky,
    b: &LsDense,
    x: &mut LsDense,
) -> FfiResult<()>
where
    LsSparseCholesky: TypedRef<R, F, Target = SparseCholesky<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky_solve_mat")?;
    let bm = b.borrow_typed("ls_sparse_cholesky_solve_mat")?;
    let xm = x.borrow_typed_mut("ls_sparse_cholesky_solve_mat")?;
    s.solve_mat(ctx, bm, xm)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_analyze(
    ctx: *const LsContext,
    dtype: LsDtype,
    n: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    ordering: LsOrdering,
    out_solver: *mut *mut LsSparseCholesky,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let ord = parse_ordering(ordering)?;
        let (rp, ci) = unsafe { read_pattern_slices(n, row_ptr, col_ind) }?;
        let s = dispatch_ctx_dtype!(ctx, dtype, spchol_analyze_impl, n, rp, ci, ord)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_analyze_csr(
    ctx: *const LsContext,
    solver_dtype: LsDtype,
    a: *const LsCsr,
    ordering: LsOrdering,
    out_solver: *mut *mut LsSparseCholesky,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let ord = parse_ordering(ordering)?;
        let s = dispatch_ctx_dtype!(ctx, solver_dtype, spchol_analyze_csr_impl, a, ord)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky,
    a: *const LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), spchol_factorize_impl, solver, a)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_solve(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), spchol_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_solve_mat(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky,
    b: *const LsDense,
    x: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), spchol_solve_mat_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_dim(solver: *const LsSparseCholesky) -> usize {
    if solver.is_null() {
        return 0;
    }
    match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseCholeskyInner::CudaF32(s) => s.dim(),
        #[cfg(feature = "cuda")]
        SparseCholeskyInner::CudaF64(s) => s.dim(),
        #[cfg(feature = "wgpu")]
        SparseCholeskyInner::WgpuF32(s) => s.dim(),
        #[cfg(feature = "wgpu")]
        SparseCholeskyInner::WgpuF64(s) => s.dim(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseCholeskyInner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_dtype(solver: *const LsSparseCholesky) -> LsDtype {
    if solver.is_null() {
        return -1;
    }
    unsafe { (*solver).dtype() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_is_factorized(
    solver: *const LsSparseCholesky,
) -> c_int {
    if solver.is_null() {
        return 0;
    }
    let f = match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseCholeskyInner::CudaF32(s) => s.is_factorized(),
        #[cfg(feature = "cuda")]
        SparseCholeskyInner::CudaF64(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        SparseCholeskyInner::WgpuF32(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        SparseCholeskyInner::WgpuF64(s) => s.is_factorized(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseCholeskyInner::_None => false,
    };
    i32::from(f)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_nnz_l(solver: *const LsSparseCholesky) -> usize {
    if solver.is_null() {
        return 0;
    }
    match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseCholeskyInner::CudaF32(s) => s.symbolic().nnz_l(),
        #[cfg(feature = "cuda")]
        SparseCholeskyInner::CudaF64(s) => s.symbolic().nnz_l(),
        #[cfg(feature = "wgpu")]
        SparseCholeskyInner::WgpuF32(s) => s.symbolic().nnz_l(),
        #[cfg(feature = "wgpu")]
        SparseCholeskyInner::WgpuF64(s) => s.symbolic().nnz_l(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseCholeskyInner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky_destroy(solver: *mut LsSparseCholesky) {
    unsafe { destroy_handle(solver) };
}

// ============================================================================
// SparseLdlt (`ls_sparse_ldlt_*`)
// ============================================================================

fn spldlt_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    ordering: Ordering,
    cfg: LdltConfig,
) -> FfiResult<LsSparseLdlt>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
{
    Ok(LsSparseLdlt::from_typed(
        SparseLdlt::<R, F>::analyze_with_config(ctx, n, row_ptr, col_ind, ordering, cfg)?,
    ))
}

fn spldlt_analyze_csr_impl<R: Backend, Dst: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    ordering: Ordering,
    cfg: LdltConfig,
) -> FfiResult<LsSparseLdlt>
where
    LsSparseLdlt: TypedRef<R, Dst, Target = SparseLdlt<R, Dst>>,
    LsCsr:
        TypedRef<R, f32, Target = CsrMatrix<R, f32>> + TypedRef<R, f64, Target = CsrMatrix<R, f64>>,
{
    let solver = match a.dtype() {
        LS_DTYPE_F32 => {
            let am = <LsCsr as TypedRef<R, f32>>::borrow_typed(a, "ls_sparse_ldlt_analyze_csr")?;
            SparseLdlt::<R, Dst>::analyze_csr_with_config(ctx, am, ordering, cfg)?
        }
        LS_DTYPE_F64 => {
            let am = <LsCsr as TypedRef<R, f64>>::borrow_typed(a, "ls_sparse_ldlt_analyze_csr")?;
            SparseLdlt::<R, Dst>::analyze_csr_with_config(ctx, am, ordering, cfg)?
        }
        dt => return Err(FfiError::invalid(format!("invalid CSR dtype: {dt}"))),
    };
    Ok(LsSparseLdlt::from_typed(solver))
}

fn spldlt_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLdlt,
    a: &LsCsr,
) -> FfiResult<LsInertia>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_ldlt_factorize")?;
    let am = a.borrow_typed("ls_sparse_ldlt_factorize")?;
    let inertia = s.factorize(ctx, am)?;
    Ok(inertia.into())
}

fn spldlt_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLdlt,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_ldlt_solve")?;
    let bv = b.borrow_typed("ls_sparse_ldlt_solve")?;
    let xv = x.borrow_typed_mut("ls_sparse_ldlt_solve")?;
    s.solve(ctx, bv, xv)?;
    Ok(())
}

fn spldlt_solve_mat_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLdlt,
    b: &LsDense,
    x: &mut LsDense,
) -> FfiResult<()>
where
    LsSparseLdlt: TypedRef<R, F, Target = SparseLdlt<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_ldlt_solve_mat")?;
    let bm = b.borrow_typed("ls_sparse_ldlt_solve_mat")?;
    let xm = x.borrow_typed_mut("ls_sparse_ldlt_solve_mat")?;
    s.solve_mat(ctx, bm, xm)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_analyze(
    ctx: *const LsContext,
    dtype: LsDtype,
    n: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    ordering: LsOrdering,
    config: *const LsLdltConfig,
    out_solver: *mut *mut LsSparseLdlt,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let ord = parse_ordering(ordering)?;
        let (rp, ci) = unsafe { read_pattern_slices(n, row_ptr, col_ind) }?;
        let cfg = if config.is_null() {
            LdltConfig::default()
        } else {
            LdltConfig::from(unsafe { *config })
        };
        let s = dispatch_ctx_dtype!(ctx, dtype, spldlt_analyze_impl, n, rp, ci, ord, cfg)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_analyze_csr(
    ctx: *const LsContext,
    solver_dtype: LsDtype,
    a: *const LsCsr,
    ordering: LsOrdering,
    config: *const LsLdltConfig,
    out_solver: *mut *mut LsSparseLdlt,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let ord = parse_ordering(ordering)?;
        let cfg = if config.is_null() {
            LdltConfig::default()
        } else {
            LdltConfig::from(unsafe { *config })
        };
        let s = dispatch_ctx_dtype!(ctx, solver_dtype, spldlt_analyze_csr_impl, a, ord, cfg)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseLdlt,
    a: *const LsCsr,
    out_inertia: *mut LsInertia,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let inertia = dispatch_ctx_dtype!(ctx, solver.dtype(), spldlt_factorize_impl, solver, a)?;
        if !out_inertia.is_null() {
            unsafe { *out_inertia = inertia };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_solve(
    ctx: *const LsContext,
    solver: *mut LsSparseLdlt,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), spldlt_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_solve_mat(
    ctx: *const LsContext,
    solver: *mut LsSparseLdlt,
    b: *const LsDense,
    x: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), spldlt_solve_mat_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_inertia(
    solver: *const LsSparseLdlt,
    out_inertia: *mut LsInertia,
) -> LsStatus {
    ffi_exec(|| {
        let solver = unsafe { ref_or_err(solver, "solver") }?;
        let out = unsafe { mut_or_err(out_inertia, "out_inertia") }?;
        let inertia = match &solver.inner {
            #[cfg(feature = "cuda")]
            SparseLdltInner::CudaF32(s) => s.inertia().into(),
            #[cfg(feature = "cuda")]
            SparseLdltInner::CudaF64(s) => s.inertia().into(),
            #[cfg(feature = "wgpu")]
            SparseLdltInner::WgpuF32(s) => s.inertia().into(),
            #[cfg(feature = "wgpu")]
            SparseLdltInner::WgpuF64(s) => s.inertia().into(),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            SparseLdltInner::_None => LsInertia {
                positive: 0,
                negative: 0,
                zero: 0,
            },
        };
        *out = inertia;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_dim(solver: *const LsSparseLdlt) -> usize {
    if solver.is_null() {
        return 0;
    }
    match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseLdltInner::CudaF32(s) => s.dim(),
        #[cfg(feature = "cuda")]
        SparseLdltInner::CudaF64(s) => s.dim(),
        #[cfg(feature = "wgpu")]
        SparseLdltInner::WgpuF32(s) => s.dim(),
        #[cfg(feature = "wgpu")]
        SparseLdltInner::WgpuF64(s) => s.dim(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseLdltInner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_dtype(solver: *const LsSparseLdlt) -> LsDtype {
    if solver.is_null() {
        return -1;
    }
    unsafe { (*solver).dtype() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_is_factorized(solver: *const LsSparseLdlt) -> c_int {
    if solver.is_null() {
        return 0;
    }
    let f = match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseLdltInner::CudaF32(s) => s.is_factorized(),
        #[cfg(feature = "cuda")]
        SparseLdltInner::CudaF64(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        SparseLdltInner::WgpuF32(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        SparseLdltInner::WgpuF64(s) => s.is_factorized(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseLdltInner::_None => false,
    };
    i32::from(f)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt_destroy(solver: *mut LsSparseLdlt) {
    unsafe { destroy_handle(solver) };
}

// ============================================================================
// SparseLu (`ls_sparse_lu_*`)
// ============================================================================

fn splu_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    cfg: &SparseLuConfig,
) -> FfiResult<LsSparseLu>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
{
    Ok(LsSparseLu::from_typed(
        SparseLu::<R, F>::analyze_with_config(ctx, n, row_ptr, col_ind, cfg)?,
    ))
}

fn splu_analyze_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    cfg: &SparseLuConfig,
) -> FfiResult<LsSparseLu>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_sparse_lu_analyze_csr")?;
    Ok(LsSparseLu::from_typed(
        SparseLu::<R, F>::analyze_csr_with_config(ctx, am, cfg)?,
    ))
}

fn splu_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLu,
    a: &LsCsr,
) -> FfiResult<()>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_lu_factorize")?;
    let am = a.borrow_typed("ls_sparse_lu_factorize")?;
    s.factorize(ctx, am)?;
    Ok(())
}

fn splu_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLu,
    trans: Transpose,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_lu_solve")?;
    let bv = b.borrow_typed("ls_sparse_lu_solve")?;
    let xv = x.borrow_typed_mut("ls_sparse_lu_solve")?;
    s.solve_op(ctx, trans, bv, xv)?;
    Ok(())
}

fn splu_solve_mat_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLu,
    trans: Transpose,
    b: &LsDense,
    x: &mut LsDense,
) -> FfiResult<()>
where
    LsSparseLu: TypedRef<R, F, Target = SparseLu<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_lu_solve_mat")?;
    let bm = b.borrow_typed("ls_sparse_lu_solve_mat")?;
    let xm = x.borrow_typed_mut("ls_sparse_lu_solve_mat")?;
    s.solve_mat_op(ctx, trans, bm, xm)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_analyze(
    ctx: *const LsContext,
    dtype: LsDtype,
    n: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    config: *const LsSparseLuConfig,
    out_solver: *mut *mut LsSparseLu,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let (rp, ci) = unsafe { read_pattern_slices(n, row_ptr, col_ind) }?;
        let cfg = if config.is_null() {
            SparseLuConfig::default()
        } else {
            SparseLuConfig::try_from(unsafe { *config })?
        };
        let s = dispatch_ctx_dtype!(ctx, dtype, splu_analyze_impl, n, rp, ci, &cfg)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_analyze_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    config: *const LsSparseLuConfig,
    out_solver: *mut *mut LsSparseLu,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            SparseLuConfig::default()
        } else {
            SparseLuConfig::try_from(unsafe { *config })?
        };
        let s = dispatch_ctx_dtype!(ctx, a.dtype(), splu_analyze_csr_impl, a, &cfg)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseLu,
    a: *const LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), splu_factorize_impl, solver, a)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_solve(
    ctx: *const LsContext,
    solver: *mut LsSparseLu,
    trans: LsTranspose,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let tr = parse_transpose(trans)?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), splu_solve_impl, solver, tr, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_solve_mat(
    ctx: *const LsContext,
    solver: *mut LsSparseLu,
    trans: LsTranspose,
    b: *const LsDense,
    x: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let tr = parse_transpose(trans)?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), splu_solve_mat_impl, solver, tr, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_dim(solver: *const LsSparseLu) -> usize {
    if solver.is_null() {
        return 0;
    }
    match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseLuInner::CudaF32(s) => s.dim(),
        #[cfg(feature = "cuda")]
        SparseLuInner::CudaF64(s) => s.dim(),
        #[cfg(feature = "wgpu")]
        SparseLuInner::WgpuF32(s) => s.dim(),
        #[cfg(feature = "wgpu")]
        SparseLuInner::WgpuF64(s) => s.dim(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseLuInner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_dtype(solver: *const LsSparseLu) -> LsDtype {
    if solver.is_null() {
        return -1;
    }
    unsafe { (*solver).dtype() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_is_factorized(solver: *const LsSparseLu) -> c_int {
    if solver.is_null() {
        return 0;
    }
    let f = match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseLuInner::CudaF32(s) => s.is_factorized(),
        #[cfg(feature = "cuda")]
        SparseLuInner::CudaF64(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        SparseLuInner::WgpuF32(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        SparseLuInner::WgpuF64(s) => s.is_factorized(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseLuInner::_None => false,
    };
    i32::from(f)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_nnz_lu(solver: *const LsSparseLu) -> usize {
    if solver.is_null() {
        return 0;
    }
    match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseLuInner::CudaF32(s) => s.symbolic().nnz_lu(),
        #[cfg(feature = "cuda")]
        SparseLuInner::CudaF64(s) => s.symbolic().nnz_lu(),
        #[cfg(feature = "wgpu")]
        SparseLuInner::WgpuF32(s) => s.symbolic().nnz_lu(),
        #[cfg(feature = "wgpu")]
        SparseLuInner::WgpuF64(s) => s.symbolic().nnz_lu(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseLuInner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu_destroy(solver: *mut LsSparseLu) {
    unsafe { destroy_handle(solver) };
}

// ============================================================================
// SparseQr (`ls_sparse_qr_*`)
// ============================================================================

fn spqr_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    nrows: usize,
    ncols: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    ordering: Ordering,
) -> FfiResult<LsSparseQr>
where
    LsSparseQr: TypedRef<R, F, Target = SparseQr<R, F>>,
{
    Ok(LsSparseQr::from_typed(SparseQr::<R, F>::analyze(
        ctx, nrows, ncols, row_ptr, col_ind, ordering,
    )?))
}

fn spqr_analyze_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    ordering: Ordering,
) -> FfiResult<LsSparseQr>
where
    LsSparseQr: TypedRef<R, F, Target = SparseQr<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_sparse_qr_analyze_csr")?;
    Ok(LsSparseQr::from_typed(SparseQr::<R, F>::analyze_csr(
        ctx, am, ordering,
    )?))
}

fn spqr_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseQr,
    a: &LsCsr,
) -> FfiResult<()>
where
    LsSparseQr: TypedRef<R, F, Target = SparseQr<R, F>>,
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_qr_factorize")?;
    let am = a.borrow_typed("ls_sparse_qr_factorize")?;
    s.factorize(ctx, am)?;
    Ok(())
}

fn spqr_solve_ls_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseQr,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseQr: TypedRef<R, F, Target = SparseQr<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_qr_solve_ls")?;
    let bv = b.borrow_typed("ls_sparse_qr_solve_ls")?;
    let xv = x.borrow_typed_mut("ls_sparse_qr_solve_ls")?;
    s.solve_ls(ctx, bv, xv)?;
    Ok(())
}

fn spqr_solve_ls_mat_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseQr,
    b: &LsDense,
    x: &mut LsDense,
) -> FfiResult<()>
where
    LsSparseQr: TypedRef<R, F, Target = SparseQr<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_qr_solve_ls_mat")?;
    let bm = b.borrow_typed("ls_sparse_qr_solve_ls_mat")?;
    let xm = x.borrow_typed_mut("ls_sparse_qr_solve_ls_mat")?;
    s.solve_ls_mat(ctx, bm, xm)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_analyze(
    ctx: *const LsContext,
    dtype: LsDtype,
    nrows: usize,
    ncols: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    ordering: LsOrdering,
    out_solver: *mut *mut LsSparseQr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let ord = parse_ordering(ordering)?;
        let (rp, ci) = unsafe { read_pattern_slices(nrows, row_ptr, col_ind) }?;
        let s = dispatch_ctx_dtype!(ctx, dtype, spqr_analyze_impl, nrows, ncols, rp, ci, ord)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_analyze_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    ordering: LsOrdering,
    out_solver: *mut *mut LsSparseQr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let ord = parse_ordering(ordering)?;
        let s = dispatch_ctx_dtype!(ctx, a.dtype(), spqr_analyze_csr_impl, a, ord)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseQr,
    a: *const LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), spqr_factorize_impl, solver, a)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_solve_ls(
    ctx: *const LsContext,
    solver: *mut LsSparseQr,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), spqr_solve_ls_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_solve_ls_mat(
    ctx: *const LsContext,
    solver: *mut LsSparseQr,
    b: *const LsDense,
    x: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), spqr_solve_ls_mat_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_nrows(solver: *const LsSparseQr) -> usize {
    if solver.is_null() {
        return 0;
    }
    match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseQrInner::CudaF32(s) => s.nrows(),
        #[cfg(feature = "cuda")]
        SparseQrInner::CudaF64(s) => s.nrows(),
        #[cfg(feature = "wgpu")]
        SparseQrInner::WgpuF32(s) => s.nrows(),
        #[cfg(feature = "wgpu")]
        SparseQrInner::WgpuF64(s) => s.nrows(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseQrInner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_ncols(solver: *const LsSparseQr) -> usize {
    if solver.is_null() {
        return 0;
    }
    match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseQrInner::CudaF32(s) => s.ncols(),
        #[cfg(feature = "cuda")]
        SparseQrInner::CudaF64(s) => s.ncols(),
        #[cfg(feature = "wgpu")]
        SparseQrInner::WgpuF32(s) => s.ncols(),
        #[cfg(feature = "wgpu")]
        SparseQrInner::WgpuF64(s) => s.ncols(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseQrInner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_dtype(solver: *const LsSparseQr) -> LsDtype {
    if solver.is_null() {
        return -1;
    }
    unsafe { (*solver).dtype() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_is_factorized(solver: *const LsSparseQr) -> c_int {
    if solver.is_null() {
        return 0;
    }
    let f = match unsafe { &(*solver).inner } {
        #[cfg(feature = "cuda")]
        SparseQrInner::CudaF32(s) => s.is_factorized(),
        #[cfg(feature = "cuda")]
        SparseQrInner::CudaF64(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        SparseQrInner::WgpuF32(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        SparseQrInner::WgpuF64(s) => s.is_factorized(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        SparseQrInner::_None => false,
    };
    i32::from(f)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr_destroy(solver: *mut LsSparseQr) {
    unsafe { destroy_handle(solver) };
}

// ============================================================================
// Mixed-Precision Iterative Refinement (f32 factorization + f64 refinement)
// ============================================================================

fn mp_dense_chol_impl<R: Backend>(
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
    let am = a.borrow_typed("ls_mixed_precision_dense_cholesky_solve")?;
    let bv = b.borrow_typed("ls_mixed_precision_dense_cholesky_solve")?;
    let xv = x.borrow_typed_mut("ls_mixed_precision_dense_cholesky_solve")?;
    let rep = mixed_precision_dense_cholesky_solve(ctx, am, bv, xv, cfg)?;
    Ok(rep.into())
}

fn mp_sparse_chol_solve_impl<R: Backend>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    solver_f32: &mut LsSparseCholesky,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &RefinementConfig,
) -> FfiResult<LsRefinementReport>
where
    LsCsr: TypedRef<R, f64, Target = CsrMatrix<R, f64>>,
    LsSparseCholesky: TypedRef<R, f32, Target = SparseCholesky<R, f32>>,
    LsVec: TypedRef<R, f64, Target = DeviceVec<R, f64>>,
{
    let am = a.borrow_typed("ls_mixed_precision_sparse_cholesky_solve")?;
    let sf32 = solver_f32.borrow_typed_mut("ls_mixed_precision_sparse_cholesky_solve")?;
    let bv = b.borrow_typed("ls_mixed_precision_sparse_cholesky_solve")?;
    let xv = x.borrow_typed_mut("ls_mixed_precision_sparse_cholesky_solve")?;
    let rep = mixed_precision_sparse_cholesky_solve(ctx, am, sf32, bv, xv, cfg)?;
    Ok(rep.into())
}

fn mp_sparse_chol_refine_impl<R: Backend>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    solver_f32: &mut LsSparseCholesky,
    b: &LsVec,
    x: &mut LsVec,
    cfg: &RefinementConfig,
) -> FfiResult<LsRefinementReport>
where
    LsCsr: TypedRef<R, f64, Target = CsrMatrix<R, f64>>,
    LsSparseCholesky: TypedRef<R, f32, Target = SparseCholesky<R, f32>>,
    LsVec: TypedRef<R, f64, Target = DeviceVec<R, f64>>,
{
    let am = a.borrow_typed("ls_mixed_precision_sparse_cholesky_refine")?;
    let sf32 = solver_f32.borrow_typed_mut("ls_mixed_precision_sparse_cholesky_refine")?;
    let bv = b.borrow_typed("ls_mixed_precision_sparse_cholesky_refine")?;
    let xv = x.borrow_typed_mut("ls_mixed_precision_sparse_cholesky_refine")?;
    let rep = mixed_precision_sparse_cholesky_refine(ctx, am, sf32, bv, xv, cfg)?;
    Ok(rep.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mixed_precision_dense_cholesky_solve(
    ctx: *const LsContext,
    a_f64: *const LsDense,
    b_f64: *const LsVec,
    x_f64: *mut LsVec,
    config: *const LsRefinementConfig,
    out_report: *mut LsRefinementReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let a = unsafe { ref_or_err(a_f64, "a_f64") }?;
        let b = unsafe { ref_or_err(b_f64, "b_f64") }?;
        let x = unsafe { mut_or_err(x_f64, "x_f64") }?;
        let cfg = if config.is_null() {
            RefinementConfig::default()
        } else {
            RefinementConfig::from(unsafe { *config })
        };
        let rep = dispatch_ctx!(ctx, mp_dense_chol_impl, a, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mixed_precision_sparse_cholesky_solve(
    ctx: *const LsContext,
    a_f64: *const LsCsr,
    solver_f32: *mut LsSparseCholesky,
    b_f64: *const LsVec,
    x_f64: *mut LsVec,
    config: *const LsRefinementConfig,
    out_report: *mut LsRefinementReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let a = unsafe { ref_or_err(a_f64, "a_f64") }?;
        let solver = unsafe { mut_or_err(solver_f32, "solver_f32") }?;
        let b = unsafe { ref_or_err(b_f64, "b_f64") }?;
        let x = unsafe { mut_or_err(x_f64, "x_f64") }?;
        let cfg = if config.is_null() {
            RefinementConfig::default()
        } else {
            RefinementConfig::from(unsafe { *config })
        };
        let rep = dispatch_ctx!(ctx, mp_sparse_chol_solve_impl, a, solver, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mixed_precision_sparse_cholesky_refine(
    ctx: *const LsContext,
    a_f64: *const LsCsr,
    solver_f32: *mut LsSparseCholesky,
    b_f64: *const LsVec,
    x_f64: *mut LsVec,
    config: *const LsRefinementConfig,
    out_report: *mut LsRefinementReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        ctx.check_dtype(LS_DTYPE_F64)?;
        let a = unsafe { ref_or_err(a_f64, "a_f64") }?;
        let solver = unsafe { mut_or_err(solver_f32, "solver_f32") }?;
        let b = unsafe { ref_or_err(b_f64, "b_f64") }?;
        let x = unsafe { mut_or_err(x_f64, "x_f64") }?;
        let cfg = if config.is_null() {
            RefinementConfig::default()
        } else {
            RefinementConfig::from(unsafe { *config })
        };
        let rep = dispatch_ctx!(ctx, mp_sparse_chol_refine_impl, a, solver, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}
