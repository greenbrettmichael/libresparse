//! BLAS Level 1/2/3 and sparse CSR algebra FFI (`ls_scal`, `ls_gemm`, `ls_csr_spmv`, `ls_csr_spgemm`, etc.).

use libresparse_core::{
    Backend, CsrMatrix, DenseMatrix, DeviceVec, GpuContext, Transpose, axpby, axpy, csr_geam,
    csr_gram, csr_spgemm, csr_spmm, csr_spmv, csr_spmv_op, csr_transpose, dot, gemm, gemv, iamax,
    inf_norm, nrm2, scal, syrk, trsm, trsv,
};

use crate::error::{
    FfiError, FfiResult, LsStatus, ffi_exec, mut_or_err, ref_or_err, write_out_handle,
};
use crate::types::{
    FfiScalar, LsContext, LsCsr, LsDense, LsDiag, LsSide, LsTranspose, LsUplo, LsVec, TypedRef,
    parse_diag, parse_side, parse_transpose, parse_uplo,
};

// ============================================================================
// BLAS Level 1
// ============================================================================

fn scal_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let xv = x.borrow_typed_mut("ls_scal")?;
    scal(ctx, F::from_f64_val(alpha), xv)?;
    Ok(())
}

fn axpy_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    x: &LsVec,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_axpy")?;
    let yv = y.borrow_typed_mut("ls_axpy")?;
    axpy(ctx, F::from_f64_val(alpha), xv, yv)?;
    Ok(())
}

fn axpby_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_axpby")?;
    let yv = y.borrow_typed_mut("ls_axpby")?;
    axpby(ctx, F::from_f64_val(alpha), xv, F::from_f64_val(beta), yv)?;
    Ok(())
}

fn dot_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, x: &LsVec, y: &LsVec) -> FfiResult<f64>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_dot")?;
    let yv = y.borrow_typed("ls_dot")?;
    let ds = dot(ctx, xv, yv)?;
    Ok(ds.to_host(ctx)?.to_f64_val())
}

fn nrm2_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, x: &LsVec) -> FfiResult<f64>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_nrm2")?;
    Ok(nrm2(ctx, xv)?.to_f64_val())
}

fn inf_norm_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, x: &LsVec) -> FfiResult<f64>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_inf_norm")?;
    let ds = inf_norm(ctx, xv)?;
    Ok(ds.to_host(ctx)?.to_f64_val())
}

fn iamax_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, x: &LsVec) -> FfiResult<(usize, f64)>
where
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let xv = x.borrow_typed("ls_iamax")?;
    let (idx, val) = iamax(ctx, xv)?;
    Ok((idx, val.to_f64_val()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_scal(ctx: *const LsContext, alpha: f64, x: *mut LsVec) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, x.dtype(), scal_impl, alpha, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_axpy(
    ctx: *const LsContext,
    alpha: f64,
    x: *const LsVec,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { mut_or_err(y, "y") }?;
        dispatch_ctx_dtype!(ctx, x.dtype(), axpy_impl, alpha, x, y)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_axpby(
    ctx: *const LsContext,
    alpha: f64,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { mut_or_err(y, "y") }?;
        dispatch_ctx_dtype!(ctx, x.dtype(), axpby_impl, alpha, x, beta, y)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dot(
    ctx: *const LsContext,
    x: *const LsVec,
    y: *const LsVec,
    out_val: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { ref_or_err(y, "y") }?;
        let out = unsafe { mut_or_err(out_val, "out_val") }?;
        *out = dispatch_ctx_dtype!(ctx, x.dtype(), dot_impl, x, y)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_nrm2(
    ctx: *const LsContext,
    x: *const LsVec,
    out_val: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let out = unsafe { mut_or_err(out_val, "out_val") }?;
        *out = dispatch_ctx_dtype!(ctx, x.dtype(), nrm2_impl, x)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_inf_norm(
    ctx: *const LsContext,
    x: *const LsVec,
    out_val: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let out = unsafe { mut_or_err(out_val, "out_val") }?;
        *out = dispatch_ctx_dtype!(ctx, x.dtype(), inf_norm_impl, x)?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_iamax(
    ctx: *const LsContext,
    x: *const LsVec,
    out_index: *mut usize,
    out_abs_val: *mut f64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        if out_index.is_null() && out_abs_val.is_null() {
            return Err(FfiError::null("out_index / out_abs_val"));
        }
        let (idx, val) = dispatch_ctx_dtype!(ctx, x.dtype(), iamax_impl, x)?;
        if !out_index.is_null() {
            unsafe { *out_index = idx };
        }
        if !out_abs_val.is_null() {
            unsafe { *out_abs_val = val };
        }
        Ok(())
    })
}

// ============================================================================
// BLAS Level 2
// ============================================================================

fn gemv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    alpha: f64,
    a: &LsDense,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_gemv")?;
    let xv = x.borrow_typed("ls_gemv")?;
    let yv = y.borrow_typed_mut("ls_gemv")?;
    gemv(
        ctx,
        trans,
        F::from_f64_val(alpha),
        am,
        xv,
        F::from_f64_val(beta),
        yv,
    )?;
    Ok(())
}

fn trsv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: libresparse_core::Uplo,
    trans: Transpose,
    diag: libresparse_core::Diag,
    a: &LsDense,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_trsv")?;
    let xv = x.borrow_typed_mut("ls_trsv")?;
    trsv(ctx, uplo, trans, diag, am, xv)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gemv(
    ctx: *const LsContext,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsDense,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let tr = parse_transpose(trans)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { mut_or_err(y, "y") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), gemv_impl, tr, alpha, a, x, beta, y)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_trsv(
    ctx: *const LsContext,
    uplo: LsUplo,
    trans: LsTranspose,
    diag: LsDiag,
    a: *const LsDense,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let tr = parse_transpose(trans)?;
        let d = parse_diag(diag)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let x = unsafe { mut_or_err(x, "x") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), trsv_impl, u, tr, d, a, x)
    })
}

// ============================================================================
// BLAS Level 3
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn gemm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f64,
    a: &LsDense,
    b: &LsDense,
    beta: f64,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_gemm")?;
    let bm = b.borrow_typed("ls_gemm")?;
    let cm = c.borrow_typed_mut("ls_gemm")?;
    gemm(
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

fn syrk_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    uplo: libresparse_core::Uplo,
    trans: Transpose,
    alpha: f64,
    a: &LsDense,
    beta: f64,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_syrk")?;
    let cm = c.borrow_typed_mut("ls_syrk")?;
    syrk(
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
fn trsm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    side: libresparse_core::Side,
    uplo: libresparse_core::Uplo,
    trans: Transpose,
    diag: libresparse_core::Diag,
    alpha: f64,
    a: &LsDense,
    b: &mut LsDense,
) -> FfiResult<()>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_trsm")?;
    let bm = b.borrow_typed_mut("ls_trsm")?;
    trsm(ctx, side, uplo, trans, diag, F::from_f64_val(alpha), am, bm)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gemm(
    ctx: *const LsContext,
    trans_a: LsTranspose,
    trans_b: LsTranspose,
    alpha: f64,
    a: *const LsDense,
    b: *const LsDense,
    beta: f64,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let ta = parse_transpose(trans_a)?;
        let tb = parse_transpose(trans_b)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), gemm_impl, ta, tb, alpha, a, b, beta, c)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_syrk(
    ctx: *const LsContext,
    uplo: LsUplo,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsDense,
    beta: f64,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let u = parse_uplo(uplo)?;
        let tr = parse_transpose(trans)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), syrk_impl, u, tr, alpha, a, beta, c)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_trsm(
    ctx: *const LsContext,
    side: LsSide,
    uplo: LsUplo,
    trans: LsTranspose,
    diag: LsDiag,
    alpha: f64,
    a: *const LsDense,
    b: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let s = parse_side(side)?;
        let u = parse_uplo(uplo)?;
        let tr = parse_transpose(trans)?;
        let d = parse_diag(diag)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { mut_or_err(b, "b") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), trsm_impl, s, u, tr, d, alpha, a, b)
    })
}

// ============================================================================
// Sparse CSR Algebra
// ============================================================================

fn csr_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans: Transpose,
    alpha: f64,
    a: &LsCsr,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let am = a.borrow_typed("ls_csr_spmv")?;
    let xv = x.borrow_typed("ls_csr_spmv")?;
    let yv = y.borrow_typed_mut("ls_csr_spmv")?;
    match trans {
        Transpose::NoTrans => {
            csr_spmv(
                ctx,
                F::from_f64_val(alpha),
                am,
                xv,
                F::from_f64_val(beta),
                yv,
            )?;
        }
        Transpose::Trans => {
            csr_spmv_op(
                ctx,
                trans,
                F::from_f64_val(alpha),
                am,
                xv,
                F::from_f64_val(beta),
                yv,
            )?;
        }
    }
    Ok(())
}

fn csr_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    trans_a: Transpose,
    alpha: f64,
    a: &LsCsr,
    b: &LsDense,
    beta: f64,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_csr_spmm")?;
    let bm = b.borrow_typed("ls_csr_spmm")?;
    let cm = c.borrow_typed_mut("ls_csr_spmm")?;
    csr_spmm(
        ctx,
        trans_a,
        F::from_f64_val(alpha),
        am,
        bm,
        F::from_f64_val(beta),
        cm,
    )?;
    Ok(())
}

fn csr_transpose_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsCsr) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_csr_transpose")?;
    Ok(LsCsr::from_typed(csr_transpose(ctx, am)?))
}

fn csr_geam_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    a: &LsCsr,
    beta: f64,
    b: &LsCsr,
) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_csr_geam")?;
    let bm = b.borrow_typed("ls_csr_geam")?;
    Ok(LsCsr::from_typed(csr_geam(
        ctx,
        F::from_f64_val(alpha),
        am,
        F::from_f64_val(beta),
        bm,
    )?))
}

fn csr_spgemm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    b: &LsCsr,
) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_csr_spgemm")?;
    let bm = b.borrow_typed("ls_csr_spgemm")?;
    Ok(LsCsr::from_typed(csr_spgemm(ctx, am, bm)?))
}

fn csr_gram_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsCsr) -> FfiResult<LsCsr>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
{
    let am = a.borrow_typed("ls_csr_gram")?;
    Ok(LsCsr::from_typed(csr_gram(ctx, am)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_spmv(
    ctx: *const LsContext,
    trans: LsTranspose,
    alpha: f64,
    a: *const LsCsr,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let tr = parse_transpose(trans)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let x = unsafe { ref_or_err(x, "x") }?;
        let y = unsafe { mut_or_err(y, "y") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), csr_spmv_impl, tr, alpha, a, x, beta, y)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_spmm(
    ctx: *const LsContext,
    trans_a: LsTranspose,
    alpha: f64,
    a: *const LsCsr,
    b: *const LsDense,
    beta: f64,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let ta = parse_transpose(trans_a)?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = unsafe { mut_or_err(c, "c") }?;
        dispatch_ctx_dtype!(ctx, a.dtype(), csr_spmm_impl, ta, alpha, a, b, beta, c)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_transpose(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_at: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let at = dispatch_ctx_dtype!(ctx, a.dtype(), csr_transpose_impl, a)?;
        unsafe { write_out_handle(out_at, at, "out_at") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_geam(
    ctx: *const LsContext,
    alpha: f64,
    a: *const LsCsr,
    beta: f64,
    b: *const LsCsr,
    out_c: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = dispatch_ctx_dtype!(ctx, a.dtype(), csr_geam_impl, alpha, a, beta, b)?;
        unsafe { write_out_handle(out_c, c, "out_c") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_spgemm(
    ctx: *const LsContext,
    a: *const LsCsr,
    b: *const LsCsr,
    out_c: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let b = unsafe { ref_or_err(b, "b") }?;
        let c = dispatch_ctx_dtype!(ctx, a.dtype(), csr_spgemm_impl, a, b)?;
        unsafe { write_out_handle(out_c, c, "out_c") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_gram(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_ata: *mut *mut LsCsr,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx") }?;
        let a = unsafe { ref_or_err(a, "a") }?;
        let ata = dispatch_ctx_dtype!(ctx, a.dtype(), csr_gram_impl, a)?;
        unsafe { write_out_handle(out_ata, ata, "out_ata") }
    })
}
