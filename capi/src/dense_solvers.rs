//! Dense direct solvers (Cholesky, QR, LU), symmetric eigensolvers, SVD, and strided-batched
//! dense BLAS/solvers FFI.

use core::ffi::c_int;

use libresparse_core::{
    Backend, BatchedDenseMatrix, BatchedLuPivots, DenseLu, DenseMatrix, DeviceVec, Diag, EigJob,
    GenEigType, GpuContext, Side, SvdJob, Transpose, Uplo, gemm_strided_batched, geqrf,
    geqrf_strided_batched, gesvd, getrf_strided_batched, getrs_strided_batched,
    getrs_vec_strided_batched, lu_solve, lu_solve_mat, ormqr, ormqr_strided_batched, ormqr_vec,
    potrf_strided_batched, potrf_uplo, potrs_strided_batched, potrs_uplo,
    potrs_vec_strided_batched, potrs_vec_uplo, qr_solve, qr_solve_mat, qr_solve_strided_batched,
    syevd, sygvd, syrk_strided_batched, trsm_strided_batched,
};

use crate::error::{
    FfiError, FfiResult, LsStatus, destroy_handle, ffi_exec, mut_or_err, ref_or_err,
    write_out_handle,
};
use crate::types::{
    BackendRef, DenseLuInner, FfiScalar, LsBatched, LsBatchedLuPivots, LsContext, LsDense,
    LsDenseLu, LsDiag, LsDtype, LsEigJob, LsGenEigType, LsSide, LsSvdJob, LsTranspose, LsUplo,
    LsVec, TypedRef, parse_diag, parse_eig_job, parse_gen_eig_type, parse_side, parse_svd_job,
    parse_transpose, parse_uplo,
};

// ============================================================================
// Dense Cholesky (`ls_potrf`, `ls_potrs`, `ls_potrs_vec`)
// ============================================================================

fn potrf_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    a: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed_mut("ls_potrf")?;
    potrf_uplo(ctx, uplo, am)?;
    Ok(())
}

fn potrs_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    factor: &LsDense,
    b: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let fm = factor.borrow_typed("ls_potrs")?;
    let bm = b.borrow_typed_mut("ls_potrs")?;
    potrs_uplo(ctx, uplo, fm, bm)?;
    Ok(())
}

fn potrs_vec_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    factor: &LsDense,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let fm = factor.borrow_typed("ls_potrs_vec")?;
    let xv = x.borrow_typed_mut("ls_potrs_vec")?;
    potrs_vec_uplo(ctx, uplo, fm, xv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_potrf(
    ctx: *const LsContext,
    uplo: LsUplo,
    a: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let a = unsafe { mut_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), potrf_impl, u, a)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_potrs(
    ctx: *const LsContext,
    uplo: LsUplo,
    factor: *const LsDense,
    b: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let factor = unsafe { ref_or_err(factor, "factor") }?;
        let b = unsafe { mut_or_err(b, "b") }?;
        dispatch_ctx_dtype!(ctx, factor.dtype(), potrs_impl, u, factor, b)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_potrs_vec(
    ctx: *const LsContext,
    uplo: LsUplo,
    factor: *const LsDense,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let factor = unsafe { ref_or_err(factor, "factor") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, factor.dtype(), potrs_vec_impl, u, factor, x)
    })
}

// ============================================================================
// Dense QR (`ls_geqrf`, `ls_ormqr`, `ls_ormqr_vec`, `ls_qr_solve`, `ls_qr_solve_mat`)
// ============================================================================

fn geqrf_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &mut LsDense) -> FfiResult<LsVec>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed_mut("ls_geqrf")?;
    Ok(LsVec::from_typed(geqrf(ctx, am)?))
}

fn ormqr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    qr: &LsDense,
    tau: &LsVec,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let qm = qr.borrow_typed("ls_ormqr")?;
    let tv = tau.borrow_typed("ls_ormqr")?;
    let cm = c.borrow_typed_mut("ls_ormqr")?;
    ormqr(ctx, trans, qm, tv, cm)?;
    Ok(())
}

fn ormqr_vec_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    qr: &LsDense,
    tau: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let qm = qr.borrow_typed("ls_ormqr_vec")?;
    let tv = tau.borrow_typed("ls_ormqr_vec")?;
    let xv = x.borrow_typed_mut("ls_ormqr_vec")?;
    ormqr_vec(ctx, trans, qm, tv, xv)?;
    Ok(())
}

fn qr_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsVec,
) -> FfiResult<LsVec>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_qr_solve")?;
    let bv = b.borrow_typed("ls_qr_solve")?;
    Ok(LsVec::from_typed(qr_solve(ctx, am, bv)?))
}

fn qr_solve_mat_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    b: &LsDense,
) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_qr_solve_mat")?;
    let bm = b.borrow_typed("ls_qr_solve_mat")?;
    Ok(LsDense::from_typed(qr_solve_mat(ctx, am, bm)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_geqrf(
    ctx: *const LsContext,
    a: *mut LsDense,
    out_tau: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let tau = dispatch_ctx_dtype!(ctx, a.dtype(), geqrf_impl, a)?;
        unsafe { write_out_handle(out_tau, tau, "out_tau") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_ormqr(
    ctx: *const LsContext,
    trans: LsTranspose,
    qr: *const LsDense,
    tau: *const LsVec,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let tr = parse_transpose(trans)?;
        let qr = unsafe { ref_or_err(qr, "qr") }?;
        let tau = unsafe { ref_or_err(tau, "tau") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, qr.dtype(), ormqr_impl, tr, qr, tau, c)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_ormqr_vec(
    ctx: *const LsContext,
    trans: LsTranspose,
    qr: *const LsDense,
    tau: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let tr = parse_transpose(trans)?;
        let qr = unsafe { ref_or_err(qr, "qr") }?;
        let tau = unsafe { ref_or_err(tau, "tau") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, qr.dtype(), ormqr_vec_impl, tr, qr, tau, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_qr_solve(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsVec,
    out_x: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = dispatch_ctx_dtype!(ctx, a.dtype(), qr_solve_impl, a, b)?;
        unsafe { write_out_handle(out_x, x, "out_x") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_qr_solve_mat(
    ctx: *const LsContext,
    a: *const LsDense,
    b: *const LsDense,
    out_x: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = dispatch_ctx_dtype!(ctx, a.dtype(), qr_solve_mat_impl, a, b)?;
        unsafe { write_out_handle(out_x, x, "out_x") }
    })
}

// ============================================================================
// Dense LU (`ls_lu_solve`, `ls_lu_solve_mat`, `ls_dense_lu_*`)
// ============================================================================

fn lu_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &mut LsDense,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed_mut("ls_lu_solve")?;
    let xv = x.borrow_typed_mut("ls_lu_solve")?;
    lu_solve(ctx, am, xv)?;
    Ok(())
}

fn lu_solve_mat_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &mut LsDense,
    b: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed_mut("ls_lu_solve_mat")?;
    let bm = b.borrow_typed_mut("ls_lu_solve_mat")?;
    lu_solve_mat(ctx, am, bm)?;
    Ok(())
}

fn dense_lu_create_impl<R: Backend, F: FfiScalar>(_ctx: &GpuContext<R>) -> FfiResult<LsDenseLu>
where
    LsDenseLu: TypedRef<R, F, Target = DenseLu<R, F>>,
{
    Ok(LsDenseLu::from_typed(DenseLu::new()))
}

fn dense_lu_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    lu: &mut LsDenseLu,
    a: &LsDense,
) -> FfiResult<()>
where
    LsDenseLu: TypedRef<R, F, Target = DenseLu<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let solver = lu.borrow_typed_mut("ls_dense_lu_factorize")?;
    let am = a.borrow_typed("ls_dense_lu_factorize")?;
    solver.factorize(ctx, am)?;
    Ok(())
}

fn dense_lu_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    lu: &mut LsDenseLu,
    trans: Transpose,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsDenseLu: TypedRef<R, F, Target = DenseLu<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let solver = lu.borrow_typed_mut("ls_dense_lu_solve")?;
    let bv = b.borrow_typed("ls_dense_lu_solve")?;
    let xv = x.borrow_typed_mut("ls_dense_lu_solve")?;
    solver.solve_op(ctx, trans, bv, xv)?;
    Ok(())
}

fn dense_lu_solve_mat_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    lu: &mut LsDenseLu,
    trans: Transpose,
    b: &LsDense,
    x: &mut LsDense,
) -> FfiResult<()>
where
    LsDenseLu: TypedRef<R, F, Target = DenseLu<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let solver = lu.borrow_typed_mut("ls_dense_lu_solve_mat")?;
    let bm = b.borrow_typed("ls_dense_lu_solve_mat")?;
    let xm = x.borrow_typed_mut("ls_dense_lu_solve_mat")?;
    solver.solve_mat_op(ctx, trans, bm, xm)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_lu_solve(
    ctx: *const LsContext,
    a: *mut LsDense,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), lu_solve_impl, a, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_lu_solve_mat(
    ctx: *const LsContext,
    a: *mut LsDense,
    b: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let b = unsafe { mut_or_err(b, "b") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), lu_solve_mat_impl, a, b)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_lu_create(
    ctx: *const LsContext,
    dtype: LsDtype,
    out_lu: *mut *mut LsDenseLu,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let lu = dispatch_ctx_dtype!(ctx, dtype, dense_lu_create_impl)?;
        unsafe { write_out_handle(out_lu, lu, "out_lu") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_lu_factorize(
    ctx: *const LsContext,
    lu: *mut LsDenseLu,
    a: *const LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let lu = unsafe { mut_or_err(lu, "lu") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, lu.dtype(), dense_lu_factorize_impl, lu, a)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_lu_solve(
    ctx: *const LsContext,
    lu: *mut LsDenseLu,
    trans: LsTranspose,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let lu = unsafe { mut_or_err(lu, "lu") }?;
        let tr = parse_transpose(trans)?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, lu.dtype(), dense_lu_solve_impl, lu, tr, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_lu_solve_mat(
    ctx: *const LsContext,
    lu: *mut LsDenseLu,
    trans: LsTranspose,
    b: *const LsDense,
    x: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let lu = unsafe { mut_or_err(lu, "lu") }?;
        let tr = parse_transpose(trans)?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, lu.dtype(), dense_lu_solve_mat_impl, lu, tr, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_lu_dim(lu: *const LsDenseLu) -> usize {
    if lu.is_null() {
        return 0;
    }
    match unsafe { &(*lu).inner } {
        #[cfg(feature = "cuda")]
        DenseLuInner::CudaF32(s) => s.dim(),
        #[cfg(feature = "cuda")]
        DenseLuInner::CudaF64(s) => s.dim(),
        #[cfg(feature = "wgpu")]
        DenseLuInner::WgpuF32(s) => s.dim(),
        #[cfg(feature = "wgpu")]
        DenseLuInner::WgpuF64(s) => s.dim(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        DenseLuInner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_lu_is_factorized(lu: *const LsDenseLu) -> c_int {
    if lu.is_null() {
        return 0;
    }
    let f = match unsafe { &(*lu).inner } {
        #[cfg(feature = "cuda")]
        DenseLuInner::CudaF32(s) => s.is_factorized(),
        #[cfg(feature = "cuda")]
        DenseLuInner::CudaF64(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        DenseLuInner::WgpuF32(s) => s.is_factorized(),
        #[cfg(feature = "wgpu")]
        DenseLuInner::WgpuF64(s) => s.is_factorized(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        DenseLuInner::_None => false,
    };
    i32::from(f)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_lu_destroy(lu: *mut LsDenseLu) {
    unsafe { destroy_handle(lu) };
}

// ============================================================================
// Symmetric Eigensolvers (`ls_syevd`, `ls_sygvd`) & Thin SVD (`ls_gesvd`)
// ============================================================================

fn syevd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    job: EigJob,
    uplo: Uplo,
    a: &LsDense,
) -> FfiResult<(LsVec, Option<LsDense>)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_syevd")?;
    let res = syevd(ctx, job, uplo, am)?;
    Ok((
        LsVec::from_typed(res.eigenvalues),
        res.eigenvectors.map(LsDense::from_typed),
    ))
}

fn sygvd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    itype: GenEigType,
    job: EigJob,
    uplo: Uplo,
    a: &LsDense,
    b: &LsDense,
) -> FfiResult<(LsVec, Option<LsDense>)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_sygvd")?;
    let bm = b.borrow_typed("ls_sygvd")?;
    let res = sygvd(ctx, itype, job, uplo, am, bm)?;
    Ok((
        LsVec::from_typed(res.eigenvalues),
        res.eigenvectors.map(LsDense::from_typed),
    ))
}

fn gesvd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    job: SvdJob,
    a: &LsDense,
) -> FfiResult<(LsVec, Option<LsDense>, Option<LsDense>)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_gesvd")?;
    let res = gesvd(ctx, job, am)?;
    Ok((
        LsVec::from_typed(res.singular_values),
        res.u.map(LsDense::from_typed),
        res.vt.map(LsDense::from_typed),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_syevd(
    ctx: *const LsContext,
    job: LsEigJob,
    uplo: LsUplo,
    a: *const LsDense,
    out_eigenvalues: *mut *mut LsVec,
    out_eigenvectors: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let j = parse_eig_job(job)?;
        let u = parse_uplo(uplo)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        if out_eigenvalues.is_null() {
            return Err(FfiError::null("out_eigenvalues"));
        }
        if j == EigJob::ValuesAndVectors && out_eigenvectors.is_null() {
            return Err(FfiError::null("out_eigenvectors"));
        }
        let (vals, vecs) = dispatch_ctx_dtype!(ctx, a.dtype(), syevd_impl, j, u, a)?;
        unsafe { write_out_handle(out_eigenvalues, vals, "out_eigenvalues") }?;
        if !out_eigenvectors.is_null() {
            if let Some(v) = vecs {
                unsafe { write_out_handle(out_eigenvectors, v, "out_eigenvectors") }?;
            } else {
                unsafe { *out_eigenvectors = core::ptr::null_mut() };
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sygvd(
    ctx: *const LsContext,
    itype: LsGenEigType,
    job: LsEigJob,
    uplo: LsUplo,
    a: *const LsDense,
    b: *const LsDense,
    out_eigenvalues: *mut *mut LsVec,
    out_eigenvectors: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let it = parse_gen_eig_type(itype)?;
        let j = parse_eig_job(job)?;
        let u = parse_uplo(uplo)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        if out_eigenvalues.is_null() {
            return Err(FfiError::null("out_eigenvalues"));
        }
        if j == EigJob::ValuesAndVectors && out_eigenvectors.is_null() {
            return Err(FfiError::null("out_eigenvectors"));
        }
        let (vals, vecs) = dispatch_ctx_dtype!(ctx, a.dtype(), sygvd_impl, it, j, u, a, b)?;
        unsafe { write_out_handle(out_eigenvalues, vals, "out_eigenvalues") }?;
        if !out_eigenvectors.is_null() {
            if let Some(v) = vecs {
                unsafe { write_out_handle(out_eigenvectors, v, "out_eigenvectors") }?;
            } else {
                unsafe { *out_eigenvectors = core::ptr::null_mut() };
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gesvd(
    ctx: *const LsContext,
    job: LsSvdJob,
    a: *const LsDense,
    out_s: *mut *mut LsVec,
    out_u: *mut *mut LsDense,
    out_vt: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let j = parse_svd_job(job)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        if out_s.is_null() {
            return Err(FfiError::null("out_s"));
        }
        if j == SvdJob::Thin && (out_u.is_null() || out_vt.is_null()) {
            return Err(FfiError::null("out_u / out_vt"));
        }
        let (s, u, vt) = dispatch_ctx_dtype!(ctx, a.dtype(), gesvd_impl, j, a)?;
        unsafe { write_out_handle(out_s, s, "out_s") }?;
        if !out_u.is_null() {
            if let Some(um) = u {
                unsafe { write_out_handle(out_u, um, "out_u") }?;
            } else {
                unsafe { *out_u = core::ptr::null_mut() };
            }
        }
        if !out_vt.is_null() {
            if let Some(vtm) = vt {
                unsafe { write_out_handle(out_vt, vtm, "out_vt") }?;
            } else {
                unsafe { *out_vt = core::ptr::null_mut() };
            }
        }
        Ok(())
    })
}

// ============================================================================
// Strided-Batched Dense BLAS & Direct Solvers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn gemm_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f64,
    a: &LsBatched,
    b: &LsBatched,
    beta: f64,
    c: &mut LsBatched,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_gemm_strided_batched")?;
    let bm = b.borrow_typed("ls_gemm_strided_batched")?;
    let cm = c.borrow_typed_mut("ls_gemm_strided_batched")?;
    gemm_strided_batched(
        ctx,
        trans_a,
        trans_b,
        F::from_f64_val(alpha),
        am,
        bm,
        F::from_f64_val(beta),
        cm,
    )?;
    Ok(())
}

fn syrk_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    trans: Transpose,
    alpha: f64,
    a: &LsBatched,
    beta: f64,
    c: &mut LsBatched,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_syrk_strided_batched")?;
    let cm = c.borrow_typed_mut("ls_syrk_strided_batched")?;
    syrk_strided_batched(
        ctx,
        uplo,
        trans,
        F::from_f64_val(alpha),
        am,
        F::from_f64_val(beta),
        cm,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn trsm_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    alpha: f64,
    a: &LsBatched,
    b: &mut LsBatched,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_trsm_strided_batched")?;
    let bm = b.borrow_typed_mut("ls_trsm_strided_batched")?;
    trsm_strided_batched(ctx, side, uplo, trans, diag, F::from_f64_val(alpha), am, bm)?;
    Ok(())
}

fn potrf_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &mut LsBatched,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
{
    let am = a.borrow_typed_mut("ls_potrf_strided_batched")?;
    potrf_strided_batched(ctx, am)?;
    Ok(())
}

fn potrs_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    l: &LsBatched,
    b: &mut LsBatched,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
{
    let lm = l.borrow_typed("ls_potrs_strided_batched")?;
    let bm = b.borrow_typed_mut("ls_potrs_strided_batched")?;
    potrs_strided_batched(ctx, lm, bm)?;
    Ok(())
}

fn potrs_vec_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    l: &LsBatched,
    r: &LsVec,
    z: &mut LsVec,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let lm = l.borrow_typed("ls_potrs_vec_strided_batched")?;
    let rv = r.borrow_typed("ls_potrs_vec_strided_batched")?;
    let zv = z.borrow_typed_mut("ls_potrs_vec_strided_batched")?;
    potrs_vec_strided_batched(ctx, lm, rv, zv)?;
    Ok(())
}

fn getrf_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &mut LsBatched,
) -> FfiResult<LsBatchedLuPivots>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
    LsBatchedLuPivots: BackendRef<R, Target = BatchedLuPivots<R>>,
{
    let am = a.borrow_typed_mut("ls_getrf_strided_batched")?;
    Ok(LsBatchedLuPivots::from_backend(getrf_strided_batched(
        ctx, am,
    )?))
}

fn getrs_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    lu: &LsBatched,
    pivots: &LsBatchedLuPivots,
    b: &mut LsBatched,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
    LsBatchedLuPivots: BackendRef<R, Target = BatchedLuPivots<R>>,
{
    let lum = lu.borrow_typed("ls_getrs_strided_batched")?;
    let piv = pivots.borrow_backend("ls_getrs_strided_batched")?;
    let bm = b.borrow_typed_mut("ls_getrs_strided_batched")?;
    getrs_strided_batched(ctx, trans, lum, piv, bm)?;
    Ok(())
}

fn getrs_vec_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    lu: &LsBatched,
    pivots: &LsBatchedLuPivots,
    r: &LsVec,
    z: &mut LsVec,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
    LsBatchedLuPivots: BackendRef<R, Target = BatchedLuPivots<R>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let lum = lu.borrow_typed("ls_getrs_vec_strided_batched")?;
    let piv = pivots.borrow_backend("ls_getrs_vec_strided_batched")?;
    let rv = r.borrow_typed("ls_getrs_vec_strided_batched")?;
    let zv = z.borrow_typed_mut("ls_getrs_vec_strided_batched")?;
    getrs_vec_strided_batched(ctx, trans, lum, piv, rv, zv)?;
    Ok(())
}

fn geqrf_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &mut LsBatched,
) -> FfiResult<LsVec>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed_mut("ls_geqrf_strided_batched")?;
    Ok(LsVec::from_typed(geqrf_strided_batched(ctx, am)?))
}

fn ormqr_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    side: Side,
    trans: Transpose,
    qr: &LsBatched,
    tau: &LsVec,
    c: &mut LsBatched,
) -> FfiResult<()>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let qm = qr.borrow_typed("ls_ormqr_strided_batched")?;
    let tv = tau.borrow_typed("ls_ormqr_strided_batched")?;
    let cm = c.borrow_typed_mut("ls_ormqr_strided_batched")?;
    ormqr_strided_batched(ctx, side, trans, qm, tv, cm)?;
    Ok(())
}

fn qr_solve_batched_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &mut LsBatched,
    b: &LsBatched,
) -> FfiResult<LsBatched>
where
    LsBatched: TypedRef<R, F, Target = BatchedDenseMatrix<R, F>>,
{
    let am = a.borrow_typed_mut("ls_qr_solve_strided_batched")?;
    let bm = b.borrow_typed("ls_qr_solve_strided_batched")?;
    Ok(LsBatched::from_typed(qr_solve_strided_batched(
        ctx, am, bm,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gemm_strided_batched(
    ctx: *const LsContext,
    trans_a: LsTranspose,
    trans_b: LsTranspose,
    alpha: f64,
    a: *const LsBatched,
    b: *const LsBatched,
    beta: f64,
    c: *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let ta = parse_transpose(trans_a)?;
        let tb = parse_transpose(trans_b)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(
            ctx,
            a.dtype(),
            gemm_batched_impl,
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_syrk_strided_batched(
    ctx: *const LsContext,
    uplo: LsUplo,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsBatched,
    beta: f64,
    c: *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let tr = parse_transpose(trans)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), syrk_batched_impl, u, tr, alpha, a, beta, c)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_trsm_strided_batched(
    ctx: *const LsContext,
    side: LsSide,
    uplo: LsUplo,
    trans: LsTranspose,
    diag: LsDiag,
    alpha: f64,
    a: *const LsBatched,
    b: *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let s = parse_side(side)?;
        let u = parse_uplo(uplo)?;
        let tr = parse_transpose(trans)?;
        let d = parse_diag(diag)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { mut_or_err(b, "b") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), trsm_batched_impl, s, u, tr, d, alpha, a, b)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_potrf_strided_batched(
    ctx: *const LsContext,
    a: *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), potrf_batched_impl, a)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_potrs_strided_batched(
    ctx: *const LsContext,
    l: *const LsBatched,
    b: *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let l = unsafe { ref_or_err(l, "l") }?;
        let b = unsafe { mut_or_err(b, "b") }?;
        dispatch_ctx_dtype!(ctx, l.dtype(), potrs_batched_impl, l, b)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_potrs_vec_strided_batched(
    ctx: *const LsContext,
    l: *const LsBatched,
    r: *const LsVec,
    z: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let l = unsafe { ref_or_err(l, "l") }?;
        let r = unsafe { ref_or_err(r, "r") }?;
        let z = unsafe { mut_or_err(z, "z") }?;
        dispatch_ctx_dtype!(ctx, l.dtype(), potrs_vec_batched_impl, l, r, z)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_getrf_strided_batched(
    ctx: *const LsContext,
    a: *mut LsBatched,
    out_pivots: *mut *mut LsBatchedLuPivots,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let piv = dispatch_ctx_dtype!(ctx, a.dtype(), getrf_batched_impl, a)?;
        unsafe { write_out_handle(out_pivots, piv, "out_pivots") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_getrs_strided_batched(
    ctx: *const LsContext,
    trans: LsTranspose,
    lu: *const LsBatched,
    pivots: *const LsBatchedLuPivots,
    b: *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let tr = parse_transpose(trans)?;
        let lu = unsafe { ref_or_err(lu, "lu") }?;
        let pivots = unsafe { ref_or_err(pivots, "pivots") }?;
        let b = unsafe { mut_or_err(b, "b") }?;
        dispatch_ctx_dtype!(ctx, lu.dtype(), getrs_batched_impl, tr, lu, pivots, b)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_getrs_vec_strided_batched(
    ctx: *const LsContext,
    trans: LsTranspose,
    lu: *const LsBatched,
    pivots: *const LsBatchedLuPivots,
    r: *const LsVec,
    z: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let tr = parse_transpose(trans)?;
        let lu = unsafe { ref_or_err(lu, "lu") }?;
        let pivots = unsafe { ref_or_err(pivots, "pivots") }?;
        let r = unsafe { ref_or_err(r, "r") }?;
        let z = unsafe { mut_or_err(z, "z") }?;
        dispatch_ctx_dtype!(
            ctx,
            lu.dtype(),
            getrs_vec_batched_impl,
            tr,
            lu,
            pivots,
            r,
            z
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_batched_lu_pivots_destroy(pivots: *mut LsBatchedLuPivots) {
    unsafe { destroy_handle(pivots) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_geqrf_strided_batched(
    ctx: *const LsContext,
    a: *mut LsBatched,
    out_tau: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let tau = dispatch_ctx_dtype!(ctx, a.dtype(), geqrf_batched_impl, a)?;
        unsafe { write_out_handle(out_tau, tau, "out_tau") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_ormqr_strided_batched(
    ctx: *const LsContext,
    side: LsSide,
    trans: LsTranspose,
    qr: *const LsBatched,
    tau: *const LsVec,
    c: *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let s = parse_side(side)?;
        let tr = parse_transpose(trans)?;
        let qr = unsafe { ref_or_err(qr, "qr") }?;
        let tau = unsafe { ref_or_err(tau, "tau") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, qr.dtype(), ormqr_batched_impl, s, tr, qr, tau, c)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_qr_solve_strided_batched(
    ctx: *const LsContext,
    a: *mut LsBatched,
    b: *const LsBatched,
    out_x: *mut *mut LsBatched,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = dispatch_ctx_dtype!(ctx, a.dtype(), qr_solve_batched_impl, a, b)?;
        unsafe { write_out_handle(out_x, x, "out_x") }
    })
}
