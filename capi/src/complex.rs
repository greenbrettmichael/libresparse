//! C ABI bindings for Complex Arithmetic (`Complex<f32>` / `Complex<f64>`):
//! - Containers: `ls_complex_vec_*`, `ls_complex_dense_*`, `ls_complex_csr_*`
//! - Complex BLAS & SpMV/SpMM: `ls_zdotc`, `ls_zdotu`, `ls_znrm2`, `ls_zaxpy`, `ls_zscal`,
//!   `ls_zgemv`, `ls_zgemm`, `ls_zcsr_spmv`, `ls_zcsr_spmm`
//! - Complex Dense Solvers & Spectral: `ls_zpotrf`, `ls_zpotrs`, `ls_zpotrs_vec`, `ls_zlu_solve`,
//!   `ls_zqr_solve`, `ls_zheevd`, `ls_zhegvd`, `ls_zgesvd`
//! - Complex Sparse Direct Solvers: `ls_complex_sparse_{cholesky,ldlt,lu,qr}_*`
//! - Complex Preconditioners & Krylov: `ls_complex_precond_*`, `ls_zpcg_solve`, `ls_zgmres_solve`,
//!   `ls_zbicgstab_solve`, `ls_zminres_solve`, `ls_zcocg_solve`, `ls_zcsym_solve`

use libresparse_core::{
    Backend, Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec,
    ComplexIc0Preconditioner, ComplexIdentityPreconditioner, ComplexIlu0Preconditioner,
    ComplexJacobiPreconditioner, ComplexOp, ComplexSparseCholesky, ComplexSparseLdlt,
    ComplexSparseLu, ComplexSparseQr, ComplexSymmetry, DeviceVec, EigJob, GenEigType, GmresConfig,
    GpuContext, IterativeConfig, LdltConfig, Ordering, SparseLuConfig, SvdJob, Uplo, zaxpy,
    zbicgstab_solve, zcocg_solve, zcsr_spmm, zcsr_spmv_op, zcsym_solve, zdotc, zdotu, zgemm, zgemv,
    zgesvd, zgmres_solve, zheevd, zhegvd, zlu_solve, zminres_solve, znrm2, zpcg_solve, zpotrf,
    zpotrs, zpotrs_vec, zqr_solve, zscal,
};

use crate::error::{
    FfiError, FfiResult, LsStatus, destroy_handle, ffi_exec, mut_or_err, mut_slice_or_err,
    ref_or_err, slice_or_err, write_out_handle,
};
use crate::types::{
    ComplexPrecondInner, FfiScalar, LS_DTYPE_F32, LS_DTYPE_F64, LsComplex64, LsComplexCsr,
    LsComplexDense, LsComplexOp, LsComplexPrecond, LsComplexSparseCholesky, LsComplexSparseLdlt,
    LsComplexSparseLu, LsComplexSparseQr, LsComplexSymmetry, LsComplexVec, LsContext, LsDtype,
    LsEigJob, LsGenEigType, LsGmresConfig, LsInertia, LsIterativeConfig, LsLdltConfig, LsOrdering,
    LsSolveReport, LsSparseLuConfig, LsSvdJob, LsUplo, LsVec, TypedRef, parse_complex_op,
    parse_complex_symmetry, parse_eig_job, parse_gen_eig_type, parse_ordering, parse_svd_job,
    parse_uplo,
};

// ============================================================================
// Complex Containers: `LsComplexVec`, `LsComplexDense`, `LsComplexCsr`
// ============================================================================

fn cvec_zeros_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    len: usize,
) -> FfiResult<LsComplexVec>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    Ok(LsComplexVec::from_typed(ComplexDeviceVec::<R, F>::zeros(
        ctx, len,
    )))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_vec_zeros(
    ctx: *const LsContext,
    dtype: LsDtype,
    len: usize,
    out_vec: *mut *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let v = dispatch_ctx_dtype!(ctx, dtype, cvec_zeros_impl, len)?;
        unsafe { write_out_handle(out_vec, v, "out_vec") }
    })
}

fn cvec_create_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    re: &[F],
    im: &[F],
) -> FfiResult<LsComplexVec>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    Ok(LsComplexVec::from_typed(
        ComplexDeviceVec::<R, F>::from_real_imag(ctx, re, im)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_vec_create_f32(
    ctx: *const LsContext,
    re: *const f32,
    im: *const f32,
    len: usize,
    out_vec: *mut *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let re_s = unsafe { slice_or_err(re, len, "re") }?;
        let im_s = unsafe { slice_or_err(im, len, "im") }?;
        let v = dispatch_ctx_fixed!(ctx, LS_DTYPE_F32, f32, cvec_create_impl, re_s, im_s)?;
        unsafe { write_out_handle(out_vec, v, "out_vec") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_vec_create_f64(
    ctx: *const LsContext,
    re: *const f64,
    im: *const f64,
    len: usize,
    out_vec: *mut *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let re_s = unsafe { slice_or_err(re, len, "re") }?;
        let im_s = unsafe { slice_or_err(im, len, "im") }?;
        let v = dispatch_ctx_fixed!(ctx, LS_DTYPE_F64, f64, cvec_create_impl, re_s, im_s)?;
        unsafe { write_out_handle(out_vec, v, "out_vec") }
    })
}

fn cvec_download_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    v: &LsComplexVec,
    out_re: &mut [F],
    out_im: &mut [F],
) -> FfiResult<()>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let cv = v.borrow_typed("ls_complex_vec_download")?;
    let (re, im) = cv.to_real_imag(ctx)?;
    if out_re.len() != re.len() || out_im.len() != im.len() {
        return Err(FfiError::invalid("complex vector download length mismatch"));
    }
    out_re.copy_from_slice(&re);
    out_im.copy_from_slice(&im);
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_vec_download_f32(
    ctx: *const LsContext,
    v: *const LsComplexVec,
    out_re: *mut f32,
    out_im: *mut f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let v = unsafe { ref_or_err(v, "v") }?;
        let re_s = unsafe { mut_slice_or_err(out_re, len, "out_re") }?;
        let im_s = unsafe { mut_slice_or_err(out_im, len, "out_im") }?;
        dispatch_ctx_fixed!(ctx, LS_DTYPE_F32, f32, cvec_download_impl, v, re_s, im_s)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_vec_download_f64(
    ctx: *const LsContext,
    v: *const LsComplexVec,
    out_re: *mut f64,
    out_im: *mut f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let v = unsafe { ref_or_err(v, "v") }?;
        let re_s = unsafe { mut_slice_or_err(out_re, len, "out_re") }?;
        let im_s = unsafe { mut_slice_or_err(out_im, len, "out_im") }?;
        dispatch_ctx_fixed!(ctx, LS_DTYPE_F64, f64, cvec_download_impl, v, re_s, im_s)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_vec_destroy(v: *mut LsComplexVec) {
    unsafe { destroy_handle(v) }
}

fn cdense_zeros_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    nrows: usize,
    ncols: usize,
) -> FfiResult<LsComplexDense>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    Ok(LsComplexDense::from_typed(
        ComplexDenseMatrix::<R, F>::zeros(ctx, nrows, ncols),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_dense_zeros(
    ctx: *const LsContext,
    dtype: LsDtype,
    nrows: usize,
    ncols: usize,
    out_mat: *mut *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let m = dispatch_ctx_dtype!(ctx, dtype, cdense_zeros_impl, nrows, ncols)?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

fn cdense_create_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    nrows: usize,
    ncols: usize,
    re: &[F],
    im: &[F],
) -> FfiResult<LsComplexDense>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    Ok(LsComplexDense::from_typed(
        ComplexDenseMatrix::<R, F>::from_real_imag_col_major(ctx, nrows, ncols, re, im)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_dense_create_f32(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    re_col_major: *const f32,
    im_col_major: *const f32,
    out_mat: *mut *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let n = nrows
            .checked_mul(ncols)
            .ok_or_else(|| FfiError::invalid("size overflow"))?;
        let re_s = unsafe { slice_or_err(re_col_major, n, "re_col_major") }?;
        let im_s = unsafe { slice_or_err(im_col_major, n, "im_col_major") }?;
        let m = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            cdense_create_impl,
            nrows,
            ncols,
            re_s,
            im_s
        )?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_dense_create_f64(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    re_col_major: *const f64,
    im_col_major: *const f64,
    out_mat: *mut *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let n = nrows
            .checked_mul(ncols)
            .ok_or_else(|| FfiError::invalid("size overflow"))?;
        let re_s = unsafe { slice_or_err(re_col_major, n, "re_col_major") }?;
        let im_s = unsafe { slice_or_err(im_col_major, n, "im_col_major") }?;
        let m = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            cdense_create_impl,
            nrows,
            ncols,
            re_s,
            im_s
        )?;
        unsafe { write_out_handle(out_mat, m, "out_mat") }
    })
}

fn cdense_download_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    m: &LsComplexDense,
    out_re: &mut [F],
    out_im: &mut [F],
) -> FfiResult<()>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let cm = m.borrow_typed("ls_complex_dense_download")?;
    let host = cm.to_col_major(ctx)?;
    if out_re.len() != host.len() || out_im.len() != host.len() {
        return Err(FfiError::invalid("complex dense download length mismatch"));
    }
    for (i, z) in host.into_iter().enumerate() {
        out_re[i] = z.re;
        out_im[i] = z.im;
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_dense_download_f32(
    ctx: *const LsContext,
    m: *const LsComplexDense,
    out_re: *mut f32,
    out_im: *mut f32,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let m = unsafe { ref_or_err(m, "m") }?;
        let re_s = unsafe { mut_slice_or_err(out_re, len, "out_re") }?;
        let im_s = unsafe { mut_slice_or_err(out_im, len, "out_im") }?;
        dispatch_ctx_fixed!(ctx, LS_DTYPE_F32, f32, cdense_download_impl, m, re_s, im_s)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_dense_download_f64(
    ctx: *const LsContext,
    m: *const LsComplexDense,
    out_re: *mut f64,
    out_im: *mut f64,
    len: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let m = unsafe { ref_or_err(m, "m") }?;
        let re_s = unsafe { mut_slice_or_err(out_re, len, "out_re") }?;
        let im_s = unsafe { mut_slice_or_err(out_im, len, "out_im") }?;
        dispatch_ctx_fixed!(ctx, LS_DTYPE_F64, f64, cdense_download_impl, m, re_s, im_s)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_dense_destroy(m: *mut LsComplexDense) {
    unsafe { destroy_handle(m) }
}

fn ccsr_create_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    nrows: usize,
    ncols: usize,
    rp: &[i32],
    ci: &[i32],
    re: &[F],
    im: &[F],
) -> FfiResult<LsComplexCsr>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    Ok(LsComplexCsr::from_typed(
        ComplexCsrMatrix::<R, F>::from_csr_real_imag(ctx, nrows, ncols, rp, ci, re, im)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csr_create_f32(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    re: *const f32,
    im: *const f32,
    out_csr: *mut *mut LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr") }?;
        let nnz = *rp.last().unwrap_or(&0);
        if nnz < 0 {
            return Err(FfiError::invalid("negative complex CSR nnz"));
        }
        let nnz_u = nnz as usize;
        let ci = unsafe { slice_or_err(col_ind, nnz_u, "col_ind") }?;
        let re_s = unsafe { slice_or_err(re, nnz_u, "re") }?;
        let im_s = unsafe { slice_or_err(im, nnz_u, "im") }?;
        let c = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F32,
            f32,
            ccsr_create_impl,
            nrows,
            ncols,
            rp,
            ci,
            re_s,
            im_s
        )?;
        unsafe { write_out_handle(out_csr, c, "out_csr") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csr_create_f64(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    row_ptr: *const i32,
    col_ind: *const i32,
    re: *const f64,
    im: *const f64,
    out_csr: *mut *mut LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr") }?;
        let nnz = *rp.last().unwrap_or(&0);
        if nnz < 0 {
            return Err(FfiError::invalid("negative complex CSR nnz"));
        }
        let nnz_u = nnz as usize;
        let ci = unsafe { slice_or_err(col_ind, nnz_u, "col_ind") }?;
        let re_s = unsafe { slice_or_err(re, nnz_u, "re") }?;
        let im_s = unsafe { slice_or_err(im, nnz_u, "im") }?;
        let c = dispatch_ctx_fixed!(
            ctx,
            LS_DTYPE_F64,
            f64,
            ccsr_create_impl,
            nrows,
            ncols,
            rp,
            ci,
            re_s,
            im_s
        )?;
        unsafe { write_out_handle(out_csr, c, "out_csr") }
    })
}

fn ccsr_update_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &mut LsComplexCsr,
    re: &[F],
    im: &[F],
) -> FfiResult<()>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let am = a.borrow_typed_mut("ls_complex_csr_update_values")?;
    let vals: Vec<Complex<F>> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    am.update_values(ctx, &vals)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csr_update_values_f32(
    ctx: *const LsContext,
    a: *mut LsComplexCsr,
    re: *const f32,
    im: *const f32,
    nnz: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let re_s = unsafe { slice_or_err(re, nnz, "re") }?;
        let im_s = unsafe { slice_or_err(im, nnz, "im") }?;
        dispatch_ctx_fixed!(ctx, LS_DTYPE_F32, f32, ccsr_update_impl, a, re_s, im_s)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csr_update_values_f64(
    ctx: *const LsContext,
    a: *mut LsComplexCsr,
    re: *const f64,
    im: *const f64,
    nnz: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { mut_or_err(a, "a") }?;
        let re_s = unsafe { slice_or_err(re, nnz, "re") }?;
        let im_s = unsafe { slice_or_err(im, nnz, "im") }?;
        dispatch_ctx_fixed!(ctx, LS_DTYPE_F64, f64, ccsr_update_impl, a, re_s, im_s)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_csr_destroy(a: *mut LsComplexCsr) {
    unsafe { destroy_handle(a) }
}

// ============================================================================
// Complex BLAS & SpMV / SpMM
// ============================================================================

fn zdotc_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    x: &LsComplexVec,
    y: &LsComplexVec,
) -> FfiResult<LsComplex64>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_zdotc")?;
    let yv = y.borrow_typed("ls_zdotc")?;
    Ok(LsComplex64::from_core(zdotc(ctx, xv, yv)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zdotc(
    ctx: *const LsContext,
    x: *const LsComplexVec,
    y: *const LsComplexVec,
    out_val: *mut LsComplex64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { ref_or_err(y, "y") }?;
        let out = unsafe { mut_or_err(out_val, "out_val") }?;
        *out = dispatch_ctx_dtype!(ctx, x.dtype(), zdotc_impl, x, y)?;
        Ok(())
    })
}

fn zdotu_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    x: &LsComplexVec,
    y: &LsComplexVec,
) -> FfiResult<LsComplex64>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_zdotu")?;
    let yv = y.borrow_typed("ls_zdotu")?;
    Ok(LsComplex64::from_core(zdotu(ctx, xv, yv)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zdotu(
    ctx: *const LsContext,
    x: *const LsComplexVec,
    y: *const LsComplexVec,
    out_val: *mut LsComplex64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { ref_or_err(y, "y") }?;
        let out = unsafe { mut_or_err(out_val, "out_val") }?;
        *out = dispatch_ctx_dtype!(ctx, x.dtype(), zdotu_impl, x, y)?;
        Ok(())
    })
}

fn znrm2_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, x: &LsComplexVec) -> FfiResult<f64>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_znrm2")?;
    Ok(znrm2(ctx, xv)?.to_f64_val())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_znrm2(
    ctx: *const LsContext,
    x: *const LsComplexVec,
    out_val: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let out = unsafe { mut_or_err(out_val, "out_val") }?;
        *out = dispatch_ctx_dtype!(ctx, x.dtype(), znrm2_impl, x)?;
        Ok(())
    })
}

fn zaxpy_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: LsComplex64,
    x: &LsComplexVec,
    y: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_zaxpy")?;
    let yv = y.borrow_typed_mut("ls_zaxpy")?;
    zaxpy(ctx, alpha.to_core::<F>(), xv, yv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zaxpy(
    ctx: *const LsContext,
    alpha: LsComplex64,
    x: *const LsComplexVec,
    y: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { mut_or_err(y, "y") }?;
        dispatch_ctx_dtype!(ctx, x.dtype(), zaxpy_impl, alpha, x, y)
    })
}

fn zscal_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: LsComplex64,
    x: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let xv = x.borrow_typed_mut("ls_zscal")?;
    zscal(ctx, alpha.to_core::<F>(), xv);
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zscal(
    ctx: *const LsContext,
    alpha: LsComplex64,
    x: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, x.dtype(), zscal_impl, alpha, x)
    })
}

fn zgemv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexDense,
    x: &LsComplexVec,
    beta: LsComplex64,
    y: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zgemv")?;
    let xv = x.borrow_typed("ls_zgemv")?;
    let yv = y.borrow_typed_mut("ls_zgemv")?;
    zgemv(
        ctx,
        op,
        alpha.to_core::<F>(),
        am,
        xv,
        beta.to_core::<F>(),
        yv,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgemv(
    ctx: *const LsContext,
    op: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexDense,
    x: *const LsComplexVec,
    beta: LsComplex64,
    y: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let cop = parse_complex_op(op)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { mut_or_err(y, "y") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zgemv_impl, cop, alpha, a, x, beta, y)
    })
}

#[allow(clippy::too_many_arguments)]
fn zgemm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op_a: ComplexOp,
    op_b: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexDense,
    b: &LsComplexDense,
    beta: LsComplex64,
    c: &mut LsComplexDense,
) -> FfiResult<()>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_zgemm")?;
    let bm = b.borrow_typed("ls_zgemm")?;
    let cm = c.borrow_typed_mut("ls_zgemm")?;
    zgemm(
        ctx,
        op_a,
        op_b,
        alpha.to_core::<F>(),
        am,
        bm,
        beta.to_core::<F>(),
        cm,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgemm(
    ctx: *const LsContext,
    op_a: LsComplexOp,
    op_b: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexDense,
    b: *const LsComplexDense,
    beta: LsComplex64,
    c: *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let oa = parse_complex_op(op_a)?;
        let ob = parse_complex_op(op_b)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zgemm_impl, oa, ob, alpha, a, b, beta, c)
    })
}

fn zcsr_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: ComplexOp,
    alpha: LsComplex64,
    a: &LsComplexCsr,
    x: &LsComplexVec,
    beta: LsComplex64,
    y: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zcsr_spmv")?;
    let xv = x.borrow_typed("ls_zcsr_spmv")?;
    let yv = y.borrow_typed_mut("ls_zcsr_spmv")?;
    zcsr_spmv_op(
        ctx,
        op,
        alpha.to_core::<F>(),
        am,
        xv,
        beta.to_core::<F>(),
        yv,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr_spmv(
    ctx: *const LsContext,
    op: LsComplexOp,
    alpha: LsComplex64,
    a: *const LsComplexCsr,
    x: *const LsComplexVec,
    beta: LsComplex64,
    y: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let cop = parse_complex_op(op)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { mut_or_err(y, "y") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zcsr_spmv_impl, cop, alpha, a, x, beta, y)
    })
}

fn zcsr_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: LsComplex64,
    a: &LsComplexCsr,
    b: &LsComplexDense,
    beta: LsComplex64,
    c: &mut LsComplexDense,
) -> FfiResult<()>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_zcsr_spmm")?;
    let bm = b.borrow_typed("ls_zcsr_spmm")?;
    let cm = c.borrow_typed_mut("ls_zcsr_spmm")?;
    zcsr_spmm(ctx, alpha.to_core::<F>(), am, bm, beta.to_core::<F>(), cm)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsr_spmm(
    ctx: *const LsContext,
    alpha: LsComplex64,
    a: *const LsComplexCsr,
    b: *const LsComplexDense,
    beta: LsComplex64,
    c: *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zcsr_spmm_impl, alpha, a, b, beta, c)
    })
}

// ============================================================================
// Complex Dense Direct Solvers & Spectral (`zpotrf`, `zlu_solve`, `zqr_solve`, `zheevd`, `zhegvd`, `zgesvd`)
// ============================================================================

fn zpotrf_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    a: &mut LsComplexDense,
) -> FfiResult<()>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let am = a.borrow_typed_mut("ls_zpotrf")?;
    zpotrf(ctx, uplo, am)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zpotrf(
    ctx: *const LsContext,
    uplo: LsUplo,
    a: *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let a = unsafe { mut_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), zpotrf_impl, u, a)
    })
}

fn zpotrs_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    factor: &LsComplexDense,
    b: &mut LsComplexDense,
) -> FfiResult<()>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let fm = factor.borrow_typed("ls_zpotrs")?;
    let bm = b.borrow_typed_mut("ls_zpotrs")?;
    zpotrs(ctx, uplo, fm, bm)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zpotrs(
    ctx: *const LsContext,
    uplo: LsUplo,
    factor: *const LsComplexDense,
    b: *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let factor = unsafe { ref_or_err(factor, "factor") }?;
        let b = unsafe { mut_or_err(b, "b") }?;
        dispatch_ctx_dtype!(ctx, factor.dtype(), zpotrs_impl, u, factor, b)
    })
}

fn zpotrs_vec_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    factor: &LsComplexDense,
    x: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let fm = factor.borrow_typed("ls_zpotrs_vec")?;
    let xv = x.borrow_typed_mut("ls_zpotrs_vec")?;
    zpotrs_vec(ctx, uplo, fm, xv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zpotrs_vec(
    ctx: *const LsContext,
    uplo: LsUplo,
    factor: *const LsComplexDense,
    x: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let factor = unsafe { ref_or_err(factor, "factor") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, factor.dtype(), zpotrs_vec_impl, u, factor, x)
    })
}

fn zlu_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexDense,
    b: &LsComplexVec,
) -> FfiResult<LsComplexVec>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zlu_solve")?;
    let bv = b.borrow_typed("ls_zlu_solve")?;
    Ok(LsComplexVec::from_typed(zlu_solve(ctx, am, bv)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zlu_solve(
    ctx: *const LsContext,
    a: *const LsComplexDense,
    b: *const LsComplexVec,
    out_x: *mut *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = dispatch_ctx_dtype!(ctx, a.dtype(), zlu_solve_impl, a, b)?;
        unsafe { write_out_handle(out_x, x, "out_x") }
    })
}

fn zqr_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexDense,
    b: &LsComplexVec,
) -> FfiResult<LsComplexVec>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zqr_solve")?;
    let bv = b.borrow_typed("ls_zqr_solve")?;
    Ok(LsComplexVec::from_typed(zqr_solve(ctx, am, bv)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zqr_solve(
    ctx: *const LsContext,
    a: *const LsComplexDense,
    b: *const LsComplexVec,
    out_x: *mut *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = dispatch_ctx_dtype!(ctx, a.dtype(), zqr_solve_impl, a, b)?;
        unsafe { write_out_handle(out_x, x, "out_x") }
    })
}

fn zheevd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: Uplo,
    job: EigJob,
    a: &LsComplexDense,
) -> FfiResult<(LsVec, Option<LsComplexDense>)>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zheevd")?;
    let res = zheevd(ctx, uplo, job, am)?;
    Ok((
        LsVec::from_typed(res.eigenvalues),
        res.eigenvectors.map(LsComplexDense::from_typed),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zheevd(
    ctx: *const LsContext,
    uplo: LsUplo,
    job: LsEigJob,
    a: *const LsComplexDense,
    out_w: *mut *mut LsVec,
    out_q: *mut *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let j = parse_eig_job(job)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let (w, q) = dispatch_ctx_dtype!(ctx, a.dtype(), zheevd_impl, u, j, a)?;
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

fn zhegvd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    itype: GenEigType,
    uplo: Uplo,
    job: EigJob,
    a: &LsComplexDense,
    b: &LsComplexDense,
) -> FfiResult<(LsVec, Option<LsComplexDense>)>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zhegvd")?;
    let bm = b.borrow_typed("ls_zhegvd")?;
    let res = zhegvd(ctx, itype, uplo, job, am, bm)?;
    Ok((
        LsVec::from_typed(res.eigenvalues),
        res.eigenvectors.map(LsComplexDense::from_typed),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zhegvd(
    ctx: *const LsContext,
    itype: LsGenEigType,
    uplo: LsUplo,
    job: LsEigJob,
    a: *const LsComplexDense,
    b: *const LsComplexDense,
    out_w: *mut *mut LsVec,
    out_q: *mut *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let it = parse_gen_eig_type(itype)?;
        let u = parse_uplo(uplo)?;
        let j = parse_eig_job(job)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let (w, q) = dispatch_ctx_dtype!(ctx, a.dtype(), zhegvd_impl, it, u, j, a, b)?;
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

fn zgesvd_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    job: SvdJob,
    a: &LsComplexDense,
) -> FfiResult<(Option<LsComplexDense>, LsVec, Option<LsComplexDense>)>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zgesvd")?;
    let res = zgesvd(ctx, job, am)?;
    Ok((
        res.u.map(LsComplexDense::from_typed),
        LsVec::from_typed(res.s),
        res.vt.map(LsComplexDense::from_typed),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgesvd(
    ctx: *const LsContext,
    job: LsSvdJob,
    a: *const LsComplexDense,
    out_u: *mut *mut LsComplexDense,
    out_s: *mut *mut LsVec,
    out_vh: *mut *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let j = parse_svd_job(job)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let (u, s, vh) = dispatch_ctx_dtype!(ctx, a.dtype(), zgesvd_impl, j, a)?;
        unsafe { write_out_handle(out_s, s, "out_s") }?;
        if !out_u.is_null() {
            if let Some(um) = u {
                unsafe { write_out_handle(out_u, um, "out_u") }?;
            } else {
                unsafe { *out_u = core::ptr::null_mut() };
            }
        }
        if !out_vh.is_null() {
            if let Some(vm) = vh {
                unsafe { write_out_handle(out_vh, vm, "out_vh") }?;
            } else {
                unsafe { *out_vh = core::ptr::null_mut() };
            }
        }
        Ok(())
    })
}

// ============================================================================
// Complex Sparse Direct Solvers (`Cholesky`, `Ldlt`, `Lu`, `Qr`)
// ============================================================================

fn cspchol_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    ordering: Ordering,
) -> FfiResult<LsComplexSparseCholesky>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexSparseCholesky: TypedRef<R, F, Target = ComplexSparseCholesky<R, F>>,
{
    let am = a.borrow_typed("ls_complex_sparse_cholesky_analyze_csr")?;
    Ok(LsComplexSparseCholesky::from_typed(
        ComplexSparseCholesky::<R, F>::analyze_csr(ctx, am, ordering)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_cholesky_analyze_csr(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    ordering: LsOrdering,
    out_solver: *mut *mut LsComplexSparseCholesky,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let ord = parse_ordering(ordering)?;
        let s = dispatch_ctx_dtype!(ctx, a.dtype(), cspchol_analyze_impl, a, ord)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

fn cspchol_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsComplexSparseCholesky,
    a: &LsComplexCsr,
) -> FfiResult<()>
where
    LsComplexSparseCholesky: TypedRef<R, F, Target = ComplexSparseCholesky<R, F>>,
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_complex_sparse_cholesky_factorize")?;
    let am = a.borrow_typed("ls_complex_sparse_cholesky_factorize")?;
    s.factorize(ctx, am)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_cholesky_factorize(
    ctx: *const LsContext,
    solver: *mut LsComplexSparseCholesky,
    a: *const LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), cspchol_factorize_impl, solver, a)
    })
}

fn cspchol_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsComplexSparseCholesky,
    b: &LsComplexVec,
    x: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexSparseCholesky: TypedRef<R, F, Target = ComplexSparseCholesky<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_complex_sparse_cholesky_solve")?;
    let bv = b.borrow_typed("ls_complex_sparse_cholesky_solve")?;
    let xv = x.borrow_typed_mut("ls_complex_sparse_cholesky_solve")?;
    s.solve(ctx, bv, xv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_cholesky_solve(
    ctx: *const LsContext,
    solver: *mut LsComplexSparseCholesky,
    b: *const LsComplexVec,
    x: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), cspchol_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_cholesky_destroy(s: *mut LsComplexSparseCholesky) {
    unsafe { destroy_handle(s) }
}

fn cspldlt_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    ordering: Ordering,
    sym: ComplexSymmetry,
    cfg: LdltConfig,
) -> FfiResult<LsComplexSparseLdlt>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexSparseLdlt: TypedRef<R, F, Target = ComplexSparseLdlt<R, F>>,
{
    let am = a.borrow_typed("ls_complex_sparse_ldlt_analyze_csr")?;
    Ok(LsComplexSparseLdlt::from_typed(
        ComplexSparseLdlt::<R, F>::analyze_csr(ctx, am, sym, ordering, cfg)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_ldlt_analyze_csr(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    ordering: LsOrdering,
    symmetry: LsComplexSymmetry,
    config: *const LsLdltConfig,
    out_solver: *mut *mut LsComplexSparseLdlt,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let ord = parse_ordering(ordering)?;
        let sym = parse_complex_symmetry(symmetry)?;
        let cfg = if config.is_null() {
            LdltConfig::default()
        } else {
            unsafe { *config }.into()
        };
        let s = dispatch_ctx_dtype!(ctx, a.dtype(), cspldlt_analyze_impl, a, ord, sym, cfg)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

fn cspldlt_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsComplexSparseLdlt,
    a: &LsComplexCsr,
) -> FfiResult<Option<LsInertia>>
where
    LsComplexSparseLdlt: TypedRef<R, F, Target = ComplexSparseLdlt<R, F>>,
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_complex_sparse_ldlt_factorize")?;
    let am = a.borrow_typed("ls_complex_sparse_ldlt_factorize")?;
    s.factorize(ctx, am)?;
    Ok(s.inertia().map(Into::into))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_ldlt_factorize(
    ctx: *const LsContext,
    solver: *mut LsComplexSparseLdlt,
    a: *const LsComplexCsr,
    out_inertia: *mut LsInertia,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let iner = dispatch_ctx_dtype!(ctx, solver.dtype(), cspldlt_factorize_impl, solver, a)?;
        if !out_inertia.is_null()
            && let Some(i) = iner
        {
            unsafe { *out_inertia = i };
        }
        Ok(())
    })
}

fn cspldlt_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsComplexSparseLdlt,
    b: &LsComplexVec,
    x: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexSparseLdlt: TypedRef<R, F, Target = ComplexSparseLdlt<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_complex_sparse_ldlt_solve")?;
    let bv = b.borrow_typed("ls_complex_sparse_ldlt_solve")?;
    let xv = x.borrow_typed_mut("ls_complex_sparse_ldlt_solve")?;
    s.solve(ctx, bv, xv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_ldlt_solve(
    ctx: *const LsContext,
    solver: *mut LsComplexSparseLdlt,
    b: *const LsComplexVec,
    x: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), cspldlt_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_ldlt_destroy(s: *mut LsComplexSparseLdlt) {
    unsafe { destroy_handle(s) }
}

fn csplu_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    cfg: &SparseLuConfig,
) -> FfiResult<LsComplexSparseLu>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexSparseLu: TypedRef<R, F, Target = ComplexSparseLu<R, F>>,
{
    let am = a.borrow_typed("ls_complex_sparse_lu_analyze_csr")?;
    Ok(LsComplexSparseLu::from_typed(
        ComplexSparseLu::<R, F>::analyze_csr(ctx, am, cfg.ordering.clone())?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_lu_analyze_csr(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    config: *const LsSparseLuConfig,
    out_solver: *mut *mut LsComplexSparseLu,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let cfg = if config.is_null() {
            SparseLuConfig::default()
        } else {
            SparseLuConfig::try_from(unsafe { *config })?
        };
        let s = dispatch_ctx_dtype!(ctx, a.dtype(), csplu_analyze_impl, a, &cfg)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

fn csplu_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsComplexSparseLu,
    a: &LsComplexCsr,
) -> FfiResult<()>
where
    LsComplexSparseLu: TypedRef<R, F, Target = ComplexSparseLu<R, F>>,
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_complex_sparse_lu_factorize")?;
    let am = a.borrow_typed("ls_complex_sparse_lu_factorize")?;
    s.factorize(ctx, am)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_lu_factorize(
    ctx: *const LsContext,
    solver: *mut LsComplexSparseLu,
    a: *const LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), csplu_factorize_impl, solver, a)
    })
}

fn csplu_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsComplexSparseLu,
    op: ComplexOp,
    b: &LsComplexVec,
    x: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexSparseLu: TypedRef<R, F, Target = ComplexSparseLu<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_complex_sparse_lu_solve")?;
    let bv = b.borrow_typed("ls_complex_sparse_lu_solve")?;
    let xv = x.borrow_typed_mut("ls_complex_sparse_lu_solve")?;
    s.solve_op(ctx, op, bv, xv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_lu_solve(
    ctx: *const LsContext,
    solver: *mut LsComplexSparseLu,
    op: LsComplexOp,
    b: *const LsComplexVec,
    x: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let cop = parse_complex_op(op)?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), csplu_solve_impl, solver, cop, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_lu_destroy(s: *mut LsComplexSparseLu) {
    unsafe { destroy_handle(s) }
}

fn cspqr_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    ordering: Ordering,
) -> FfiResult<LsComplexSparseQr>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexSparseQr: TypedRef<R, F, Target = ComplexSparseQr<R, F>>,
{
    let am = a.borrow_typed("ls_complex_sparse_qr_analyze_csr")?;
    Ok(LsComplexSparseQr::from_typed(
        ComplexSparseQr::<R, F>::analyze_csr(ctx, am, ordering)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_qr_analyze_csr(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    ordering: LsOrdering,
    out_solver: *mut *mut LsComplexSparseQr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let ord = parse_ordering(ordering)?;
        let s = dispatch_ctx_dtype!(ctx, a.dtype(), cspqr_analyze_impl, a, ord)?;
        unsafe { write_out_handle(out_solver, s, "out_solver") }
    })
}

fn cspqr_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsComplexSparseQr,
    a: &LsComplexCsr,
) -> FfiResult<()>
where
    LsComplexSparseQr: TypedRef<R, F, Target = ComplexSparseQr<R, F>>,
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_complex_sparse_qr_factorize")?;
    let am = a.borrow_typed("ls_complex_sparse_qr_factorize")?;
    s.factorize(ctx, am)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_qr_factorize(
    ctx: *const LsContext,
    solver: *mut LsComplexSparseQr,
    a: *const LsComplexCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), cspqr_factorize_impl, solver, a)
    })
}

fn cspqr_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsComplexSparseQr,
    b: &LsComplexVec,
    x: &mut LsComplexVec,
) -> FfiResult<()>
where
    LsComplexSparseQr: TypedRef<R, F, Target = ComplexSparseQr<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_complex_sparse_qr_solve")?;
    let bv = b.borrow_typed("ls_complex_sparse_qr_solve")?;
    let xv = x.borrow_typed_mut("ls_complex_sparse_qr_solve")?;
    s.solve(ctx, bv, xv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_qr_solve(
    ctx: *const LsContext,
    solver: *mut LsComplexSparseQr,
    b: *const LsComplexVec,
    x: *mut LsComplexVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let solver = unsafe { mut_or_err(solver, "solver") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, solver.dtype(), cspqr_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_sparse_qr_destroy(s: *mut LsComplexSparseQr) {
    unsafe { destroy_handle(s) }
}

// ============================================================================
// Complex Preconditioners & Iterative Solvers
// ============================================================================

fn cprecond_id_impl<R: Backend, F: FfiScalar>(_ctx: &GpuContext<R>) -> FfiResult<LsComplexPrecond>
where
    LsComplexPrecond: TypedRef<R, F, Target = ComplexPrecondInner<R, F>>,
{
    Ok(LsComplexPrecond::from_typed(ComplexPrecondInner::Identity(
        ComplexIdentityPreconditioner,
    )))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_precond_identity(
    ctx: *const LsContext,
    dtype: LsDtype,
    out_p: *mut *mut LsComplexPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let p = dispatch_ctx_dtype!(ctx, dtype, cprecond_id_impl)?;
        unsafe { write_out_handle(out_p, p, "out_p") }
    })
}

fn cprecond_jacobi_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
) -> FfiResult<LsComplexPrecond>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexPrecond: TypedRef<R, F, Target = ComplexPrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_complex_precond_jacobi_csr")?;
    Ok(LsComplexPrecond::from_typed(ComplexPrecondInner::Jacobi(
        ComplexJacobiPreconditioner::<R, F>::from_csr(ctx, am)?,
    )))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_precond_jacobi_csr(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    out_p: *mut *mut LsComplexPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), cprecond_jacobi_impl, a)?;
        unsafe { write_out_handle(out_p, p, "out_p") }
    })
}

fn cprecond_ic0_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
) -> FfiResult<LsComplexPrecond>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexPrecond: TypedRef<R, F, Target = ComplexPrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_complex_precond_ic0")?;
    Ok(LsComplexPrecond::from_typed(ComplexPrecondInner::Ic0(
        Box::new(ComplexIc0Preconditioner::<R, F>::from_csr(ctx, am)?),
    )))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_precond_ic0(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    out_p: *mut *mut LsComplexPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), cprecond_ic0_impl, a)?;
        unsafe { write_out_handle(out_p, p, "out_p") }
    })
}

fn cprecond_ilu0_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
) -> FfiResult<LsComplexPrecond>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexPrecond: TypedRef<R, F, Target = ComplexPrecondInner<R, F>>,
{
    let am = a.borrow_typed("ls_complex_precond_ilu0")?;
    Ok(LsComplexPrecond::from_typed(ComplexPrecondInner::Ilu0(
        Box::new(ComplexIlu0Preconditioner::<R, F>::from_csr(ctx, am)?),
    )))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_precond_ilu0(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    out_p: *mut *mut LsComplexPrecond,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let p = dispatch_ctx_dtype!(ctx, a.dtype(), cprecond_ilu0_impl, a)?;
        unsafe { write_out_handle(out_p, p, "out_p") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_complex_precond_destroy(p: *mut LsComplexPrecond) {
    unsafe { destroy_handle(p) }
}

macro_rules! impl_complex_krylov_iter {
    ($fn_name:ident, $impl_name:ident, $core_fn:ident, $name_str:literal) => {
        fn $impl_name<R: Backend, F: FfiScalar>(
            ctx: &GpuContext<R>,
            a: &LsComplexCsr,
            precond: Option<&LsComplexPrecond>,
            b: &LsComplexVec,
            x: &mut LsComplexVec,
            cfg: &IterativeConfig,
        ) -> FfiResult<LsSolveReport>
        where
            LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
            LsComplexPrecond: TypedRef<R, F, Target = ComplexPrecondInner<R, F>>,
            LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
        {
            let am = a.borrow_typed($name_str)?;
            let bv = b.borrow_typed($name_str)?;
            let xv = x.borrow_typed_mut($name_str)?;
            let rep = if let Some(p) = precond {
                let pm = p.borrow_typed($name_str)?;
                $core_fn(ctx, am, pm, bv, xv, cfg)?
            } else {
                $core_fn(ctx, am, &ComplexIdentityPreconditioner, bv, xv, cfg)?
            };
            Ok(rep.into())
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $fn_name(
            ctx: *const LsContext,
            a: *const LsComplexCsr,
            precond: *const LsComplexPrecond,
            b: *const LsComplexVec,
            x: *mut LsComplexVec,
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
                let cfg = if config.is_null() {
                    IterativeConfig::default()
                } else {
                    unsafe { *config }.into()
                };
                let rep = dispatch_ctx_dtype!(ctx, a.dtype(), $impl_name, a, p, b, x, &cfg)?;
                if !out_report.is_null() {
                    unsafe { *out_report = rep };
                }
                Ok(())
            })
        }
    };
}

impl_complex_krylov_iter!(ls_zpcg_solve, zpcg_impl, zpcg_solve, "ls_zpcg_solve");
impl_complex_krylov_iter!(
    ls_zbicgstab_solve,
    zbicgstab_impl,
    zbicgstab_solve,
    "ls_zbicgstab_solve"
);
impl_complex_krylov_iter!(
    ls_zminres_solve,
    zminres_impl,
    zminres_solve,
    "ls_zminres_solve"
);
impl_complex_krylov_iter!(ls_zcocg_solve, zcocg_impl, zcocg_solve, "ls_zcocg_solve");

fn zgmres_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    precond: Option<&LsComplexPrecond>,
    b: &LsComplexVec,
    x: &mut LsComplexVec,
    cfg: &GmresConfig,
) -> FfiResult<LsSolveReport>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexPrecond: TypedRef<R, F, Target = ComplexPrecondInner<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zgmres_solve")?;
    let bv = b.borrow_typed("ls_zgmres_solve")?;
    let xv = x.borrow_typed_mut("ls_zgmres_solve")?;
    let rep = if let Some(p) = precond {
        let pm = p.borrow_typed("ls_zgmres_solve")?;
        zgmres_solve(ctx, am, pm, bv, xv, cfg)?
    } else {
        zgmres_solve(ctx, am, &ComplexIdentityPreconditioner, bv, xv, cfg)?
    };
    Ok(rep.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zgmres_solve(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    precond: *const LsComplexPrecond,
    b: *const LsComplexVec,
    x: *mut LsComplexVec,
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
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), zgmres_impl, a, p, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}

fn zcsym_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    b: &LsComplexVec,
    x: &mut LsComplexVec,
    cfg: &IterativeConfig,
) -> FfiResult<LsSolveReport>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_zcsym_solve")?;
    let bv = b.borrow_typed("ls_zcsym_solve")?;
    let xv = x.borrow_typed_mut("ls_zcsym_solve")?;
    Ok(zcsym_solve(ctx, am, bv, xv, cfg)?.into())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zcsym_solve(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    b: *const LsComplexVec,
    x: *mut LsComplexVec,
    config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        let cfg = if config.is_null() {
            IterativeConfig::default()
        } else {
            unsafe { *config }.into()
        };
        let rep = dispatch_ctx_dtype!(ctx, a.dtype(), zcsym_impl, a, b, x, &cfg)?;
        if !out_report.is_null() {
            unsafe { *out_report = rep };
        }
        Ok(())
    })
}
