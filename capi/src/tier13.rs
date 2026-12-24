//! C ABI bindings for Matrix Functions, 64-bit CSR & Zero-Copy GPU Interop: Matrix functions (`expm`, `zexpm`, `sqrtm`, `zsqrtm`, `polar`,
//! `expmv`, `expmv_symmetric`, `zexpmv`), full 64-bit index (`i64`) CSR pipeline and direct
//! solvers (`CsrMatrix64`, `csr_*_i64`, `Sparse*64`), and zero-copy external GPU buffer interop.

use core::ffi::c_int;

use libresparse_core::{
    Backend, Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, CsrMatrix,
    CsrMatrix64, CsrTriangularAnalysis64, DenseMatrix, DeviceVec, Diag, ExpmvConfig, GpuContext,
    LdltConfig, Ordering, PolarConfig, SparseCholesky64, SparseLdlt64, SparseLu64, SparseLuConfig,
    SparseQr64, SqrtmConfig, Transpose, Uplo, csr_geam_i64, csr_spgemm_i64, csr_spmm_i64,
    csr_spmv_op_i64, csr_sptrsv_i64, csr_transpose_i64, expm, expmv, expmv_symmetric, polar, sqrtm,
    zexpm, zexpmv, zsqrtm,
};

#[cfg(feature = "cuda")]
use libresparse_core::{
    csr64_update_values_from_cuda_ptr, csr64_values_as_cuda_view, csr_update_values_from_cuda_ptr,
    csr_values_as_cuda_view, dense_as_cuda_view, dense_copy_to_cuda_ptr, dense_from_cuda_ptr,
    vec_as_cuda_view, vec_copy_to_cuda_ptr, vec_from_cuda_ptr,
};
#[cfg(feature = "wgpu")]
use libresparse_core::{
    csr64_values_as_wgpu_view, csr_values_as_wgpu_view, dense_as_wgpu_view, vec_as_wgpu_view,
};

#[cfg(feature = "cuda")]
use crate::error::LS_ERR_INVALID_ARG;
use crate::error::{
    FfiError, FfiResult, LS_ERR_BACKEND_UNAVAILABLE, LsStatus, destroy_handle, ffi_exec,
    mut_or_err, ref_or_err, slice_or_err, write_out_handle,
};
use crate::types::{
    BackendRef, ComplexDenseInner, ComplexVecInner, ContextInner, Csr64Inner, FfiScalar,
    GpuBufViewInner, LS_DTYPE_F32, LS_DTYPE_F64, LsComplex64, LsComplexCsr, LsComplexDense,
    LsComplexVec, LsContext, LsCsr, LsCsr64, LsDense, LsDiag, LsDtype, LsExpmvConfig,
    LsExpmvReport, LsGpuBufView, LsGpuBufferDesc, LsInertia, LsLdltConfig, LsOrdering,
    LsPolarConfig, LsSparseCholesky64, LsSparseLdlt64, LsSparseLu64, LsSparseLuConfig,
    LsSparseQr64, LsSqrtmConfig, LsTranspose, LsTriAnalysis64, LsUplo, LsVec, TypedRef, parse_diag,
    parse_ordering, parse_transpose, parse_uplo,
};

#[cfg(feature = "cuda")]
use crate::types::CudaRuntime;
#[cfg(feature = "wgpu")]
use crate::types::WgpuRuntime;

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

fn complex_vec_dtype(v: &LsComplexVec) -> LsDtype {
    match &v.inner {
        #[cfg(feature = "cuda")]
        ComplexVecInner::CudaF32(_) => LS_DTYPE_F32,
        #[cfg(feature = "cuda")]
        ComplexVecInner::CudaF64(_) => LS_DTYPE_F64,
        #[cfg(feature = "wgpu")]
        ComplexVecInner::WgpuF32(_) => LS_DTYPE_F32,
        #[cfg(feature = "wgpu")]
        ComplexVecInner::WgpuF64(_) => LS_DTYPE_F64,
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        ComplexVecInner::_None => LS_DTYPE_F32,
    }
}

fn csr64_dtype(csr: &LsCsr64) -> LsDtype {
    match &csr.inner {
        #[cfg(feature = "cuda")]
        Csr64Inner::CudaF32(_) => LS_DTYPE_F32,
        #[cfg(feature = "cuda")]
        Csr64Inner::CudaF64(_) => LS_DTYPE_F64,
        #[cfg(feature = "wgpu")]
        Csr64Inner::WgpuF32(_) => LS_DTYPE_F32,
        #[cfg(feature = "wgpu")]
        Csr64Inner::WgpuF64(_) => LS_DTYPE_F64,
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        Csr64Inner::_None => LS_DTYPE_F32,
    }
}

// ============================================================================
// Pillar 1: Matrix Functions & Sparse Krylov Exponential Actions
// ============================================================================

fn expm_impl<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, a: &LsDense) -> FfiResult<LsDense>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_expm(a)")?;
    Ok(LsDense::from_typed(expm(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_expm(
    ctx: *const LsContext,
    a: *const LsDense,
    out_exp: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, a.dtype(), expm_impl, a)?;
        unsafe { write_out_handle(out_exp, res, "out_exp") }
    })
}

fn zexpm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexDense,
) -> FfiResult<LsComplexDense>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zexpm(a)")?;
    Ok(LsComplexDense::from_typed(zexpm(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zexpm(
    ctx: *const LsContext,
    a: *const LsComplexDense,
    out_exp: *mut *mut LsComplexDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, complex_dense_dtype(a), zexpm_impl, a)?;
        unsafe { write_out_handle(out_exp, res, "out_exp") }
    })
}

fn sqrtm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    cfg: &SqrtmConfig,
) -> FfiResult<(LsDense, LsDense, usize, f64, c_int)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_sqrtm(a)")?;
    let res = sqrtm(ctx.client(), a, cfg)?;
    Ok((
        LsDense::from_typed(res.sqrt),
        LsDense::from_typed(res.inv_sqrt),
        res.iterations,
        res.relative_residual,
        i32::from(res.converged),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sqrtm(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsSqrtmConfig,
    out_sqrt: *mut *mut LsDense,
    out_inv_sqrt: *mut *mut LsDense,
    out_iters: *mut usize,
    out_rel_resid: *mut f64,
    out_converged: *mut c_int,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = if config.is_null() {
            SqrtmConfig::default()
        } else {
            SqrtmConfig::from(unsafe { *config })
        };
        let (s, z, iters, resid, conv) = dispatch_ctx_dtype!(ctx, a.dtype(), sqrtm_impl, a, &cfg)?;
        unsafe {
            write_out_handle(out_sqrt, s, "out_sqrt")?;
            if !out_inv_sqrt.is_null() {
                write_out_handle(out_inv_sqrt, z, "out_inv_sqrt")?;
            }
            if !out_iters.is_null() {
                *out_iters = iters;
            }
            if !out_rel_resid.is_null() {
                *out_rel_resid = resid;
            }
            if !out_converged.is_null() {
                *out_converged = conv;
            }
        }
        Ok(())
    })
}

fn zsqrtm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexDense,
    cfg: &SqrtmConfig,
) -> FfiResult<(LsComplexDense, LsComplexDense, usize, f64, c_int)>
where
    LsComplexDense: TypedRef<R, F, Target = ComplexDenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_zsqrtm(a)")?;
    let res = zsqrtm(ctx.client(), a, cfg)?;
    Ok((
        LsComplexDense::from_typed(res.sqrt),
        LsComplexDense::from_typed(res.inv_sqrt),
        res.iterations,
        res.relative_residual,
        i32::from(res.converged),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zsqrtm(
    ctx: *const LsContext,
    a: *const LsComplexDense,
    config: *const LsSqrtmConfig,
    out_sqrt: *mut *mut LsComplexDense,
    out_inv_sqrt: *mut *mut LsComplexDense,
    out_iters: *mut usize,
    out_rel_resid: *mut f64,
    out_converged: *mut c_int,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = if config.is_null() {
            SqrtmConfig::default()
        } else {
            SqrtmConfig::from(unsafe { *config })
        };
        let (s, z, iters, resid, conv) =
            dispatch_ctx_dtype!(ctx, complex_dense_dtype(a), zsqrtm_impl, a, &cfg)?;
        unsafe {
            write_out_handle(out_sqrt, s, "out_sqrt")?;
            if !out_inv_sqrt.is_null() {
                write_out_handle(out_inv_sqrt, z, "out_inv_sqrt")?;
            }
            if !out_iters.is_null() {
                *out_iters = iters;
            }
            if !out_rel_resid.is_null() {
                *out_rel_resid = resid;
            }
            if !out_converged.is_null() {
                *out_converged = conv;
            }
        }
        Ok(())
    })
}

fn polar_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsDense,
    cfg: &PolarConfig,
) -> FfiResult<(LsDense, LsDense, usize, f64, f64, c_int)>
where
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_polar(a)")?;
    let res = polar(ctx.client(), a, cfg)?;
    Ok((
        LsDense::from_typed(res.u),
        LsDense::from_typed(res.h),
        res.iterations,
        res.orthogonality_error,
        res.reconstruction_error,
        i32::from(res.converged),
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_polar(
    ctx: *const LsContext,
    a: *const LsDense,
    config: *const LsPolarConfig,
    out_u: *mut *mut LsDense,
    out_h: *mut *mut LsDense,
    out_iters: *mut usize,
    out_orth_err: *mut f64,
    out_recon_err: *mut f64,
    out_converged: *mut c_int,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = if config.is_null() {
            PolarConfig::default()
        } else {
            PolarConfig::from(unsafe { *config })
        };
        let (u, h, iters, orth, recon, conv) =
            dispatch_ctx_dtype!(ctx, a.dtype(), polar_impl, a, &cfg)?;
        unsafe {
            write_out_handle(out_u, u, "out_u")?;
            write_out_handle(out_h, h, "out_h")?;
            if !out_iters.is_null() {
                *out_iters = iters;
            }
            if !out_orth_err.is_null() {
                *out_orth_err = orth;
            }
            if !out_recon_err.is_null() {
                *out_recon_err = recon;
            }
            if !out_converged.is_null() {
                *out_converged = conv;
            }
        }
        Ok(())
    })
}

fn expmv_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr,
    t: f64,
    v: &LsVec,
    cfg: &ExpmvConfig,
    symmetric: bool,
) -> FfiResult<(LsVec, LsExpmvReport)>
where
    LsCsr: TypedRef<R, F, Target = CsrMatrix<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_expmv_csr(a)")?;
    let v = v.borrow_typed("ls_expmv_csr(v)")?;
    let res = if symmetric {
        expmv_symmetric(ctx.client(), a, t, v, cfg)?
    } else {
        expmv(ctx.client(), a, t, v, cfg)?
    };
    let report = LsExpmvReport {
        substeps: res.substeps,
        matvecs: res.matvecs,
        error_estimate: res.error_estimate,
        converged: i32::from(res.converged),
    };
    Ok((LsVec::from_typed(res.w), report))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_expmv_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    t: f64,
    v: *const LsVec,
    config: *const LsExpmvConfig,
    out_w: *mut *mut LsVec,
    out_report: *mut LsExpmvReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let v = unsafe { ref_or_err(v, "v")? };
        let cfg = if config.is_null() {
            ExpmvConfig::default()
        } else {
            ExpmvConfig::from(unsafe { *config })
        };
        let (w, report) =
            dispatch_ctx_dtype!(ctx, v.dtype(), expmv_csr_impl, a, t, v, &cfg, false)?;
        unsafe {
            write_out_handle(out_w, w, "out_w")?;
            if !out_report.is_null() {
                *out_report = report;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_expmv_symmetric_csr(
    ctx: *const LsContext,
    a: *const LsCsr,
    t: f64,
    v: *const LsVec,
    config: *const LsExpmvConfig,
    out_w: *mut *mut LsVec,
    out_report: *mut LsExpmvReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let v = unsafe { ref_or_err(v, "v")? };
        let cfg = if config.is_null() {
            ExpmvConfig::default()
        } else {
            ExpmvConfig::from(unsafe { *config })
        };
        let (w, report) = dispatch_ctx_dtype!(ctx, v.dtype(), expmv_csr_impl, a, t, v, &cfg, true)?;
        unsafe {
            write_out_handle(out_w, w, "out_w")?;
            if !out_report.is_null() {
                *out_report = report;
            }
        }
        Ok(())
    })
}

fn zexpmv_csr_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsComplexCsr,
    t: Complex<f64>,
    v: &LsComplexVec,
    cfg: &ExpmvConfig,
) -> FfiResult<(LsComplexVec, LsExpmvReport)>
where
    LsComplexCsr: TypedRef<R, F, Target = ComplexCsrMatrix<R, F>>,
    LsComplexVec: TypedRef<R, F, Target = ComplexDeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_zexpmv_csr(a)")?;
    let v = v.borrow_typed("ls_zexpmv_csr(v)")?;
    let res = zexpmv(ctx.client(), a, t, v, cfg)?;
    let report = LsExpmvReport {
        substeps: res.substeps,
        matvecs: res.matvecs,
        error_estimate: res.error_estimate,
        converged: i32::from(res.converged),
    };
    Ok((LsComplexVec::from_typed(res.w), report))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_zexpmv_csr(
    ctx: *const LsContext,
    a: *const LsComplexCsr,
    t: LsComplex64,
    v: *const LsComplexVec,
    config: *const LsExpmvConfig,
    out_w: *mut *mut LsComplexVec,
    out_report: *mut LsExpmvReport,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let v = unsafe { ref_or_err(v, "v")? };
        let cfg = if config.is_null() {
            ExpmvConfig::default()
        } else {
            ExpmvConfig::from(unsafe { *config })
        };
        let (w, report) = dispatch_ctx_dtype!(
            ctx,
            complex_vec_dtype(v),
            zexpmv_csr_impl,
            a,
            Complex::new(t.re, t.im),
            v,
            &cfg
        )?;
        unsafe {
            write_out_handle(out_w, w, "out_w")?;
            if !out_report.is_null() {
                *out_report = report;
            }
        }
        Ok(())
    })
}

// ============================================================================
// Pillar 2: Full 64-Bit Index (`i64`) CSR Pipeline & Direct Solvers
// ============================================================================

fn csr64_create_f32_impl<R: Backend>(
    ctx: &GpuContext<R>,
    nrows: usize,
    ncols: usize,
    row_ptr: &[i64],
    col_idx: &[i64],
    values: &[f32],
) -> FfiResult<LsCsr64>
where
    LsCsr64: TypedRef<R, f32, Target = CsrMatrix64<R, f32>>,
{
    Ok(LsCsr64::from_typed(ctx.csr64_from_host(
        nrows, ncols, row_ptr, col_idx, values,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_create_f32(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    nnz: usize,
    row_ptr: *const i64,
    col_idx: *const i64,
    values: *const f32,
    out_csr: *mut *mut LsCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr")? };
        let ci = unsafe { slice_or_err(col_idx, nnz, "col_idx")? };
        let vals = unsafe { slice_or_err(values, nnz, "values")? };
        let m = dispatch_ctx!(ctx, csr64_create_f32_impl, nrows, ncols, rp, ci, vals)?;
        unsafe { write_out_handle(out_csr, m, "out_csr") }
    })
}

fn csr64_create_f64_impl<R: Backend>(
    ctx: &GpuContext<R>,
    nrows: usize,
    ncols: usize,
    row_ptr: &[i64],
    col_idx: &[i64],
    values: &[f64],
) -> FfiResult<LsCsr64>
where
    LsCsr64: TypedRef<R, f64, Target = CsrMatrix64<R, f64>>,
{
    Ok(LsCsr64::from_typed(ctx.csr64_from_host(
        nrows, ncols, row_ptr, col_idx, values,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_create_f64(
    ctx: *const LsContext,
    nrows: usize,
    ncols: usize,
    nnz: usize,
    row_ptr: *const i64,
    col_idx: *const i64,
    values: *const f64,
    out_csr: *mut *mut LsCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        ctx.check_dtype(LS_DTYPE_F64)?;
        let rp = unsafe { slice_or_err(row_ptr, nrows + 1, "row_ptr")? };
        let ci = unsafe { slice_or_err(col_idx, nnz, "col_idx")? };
        let vals = unsafe { slice_or_err(values, nnz, "values")? };
        let m = dispatch_ctx!(ctx, csr64_create_f64_impl, nrows, ncols, rp, ci, vals)?;
        unsafe { write_out_handle(out_csr, m, "out_csr") }
    })
}

fn csr64_update_f32_impl<R: Backend>(
    ctx: &GpuContext<R>,
    csr: &mut LsCsr64,
    values: &[f32],
) -> FfiResult<()>
where
    LsCsr64: TypedRef<R, f32, Target = CsrMatrix64<R, f32>>,
{
    let m = csr.borrow_typed_mut("ls_csr64_update_values_f32")?;
    m.update_values(ctx.client(), values)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_update_values_f32(
    ctx: *const LsContext,
    csr: *mut LsCsr64,
    values: *const f32,
    nnz: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let csr = unsafe { mut_or_err(csr, "csr")? };
        let vals = unsafe { slice_or_err(values, nnz, "values")? };
        dispatch_ctx!(ctx, csr64_update_f32_impl, csr, vals)
    })
}

fn csr64_update_f64_impl<R: Backend>(
    ctx: &GpuContext<R>,
    csr: &mut LsCsr64,
    values: &[f64],
) -> FfiResult<()>
where
    LsCsr64: TypedRef<R, f64, Target = CsrMatrix64<R, f64>>,
{
    let m = csr.borrow_typed_mut("ls_csr64_update_values_f64")?;
    m.update_values(ctx.client(), values)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_update_values_f64(
    ctx: *const LsContext,
    csr: *mut LsCsr64,
    values: *const f64,
    nnz: usize,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        ctx.check_dtype(LS_DTYPE_F64)?;
        let csr = unsafe { mut_or_err(csr, "csr")? };
        let vals = unsafe { slice_or_err(values, nnz, "values")? };
        dispatch_ctx!(ctx, csr64_update_f64_impl, csr, vals)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_nrows(csr: *const LsCsr64) -> usize {
    if csr.is_null() {
        return 0;
    }
    match &(unsafe { &*csr }).inner {
        #[cfg(feature = "cuda")]
        Csr64Inner::CudaF32(m) => m.nrows(),
        #[cfg(feature = "cuda")]
        Csr64Inner::CudaF64(m) => m.nrows(),
        #[cfg(feature = "wgpu")]
        Csr64Inner::WgpuF32(m) => m.nrows(),
        #[cfg(feature = "wgpu")]
        Csr64Inner::WgpuF64(m) => m.nrows(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        Csr64Inner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_ncols(csr: *const LsCsr64) -> usize {
    if csr.is_null() {
        return 0;
    }
    match &(unsafe { &*csr }).inner {
        #[cfg(feature = "cuda")]
        Csr64Inner::CudaF32(m) => m.ncols(),
        #[cfg(feature = "cuda")]
        Csr64Inner::CudaF64(m) => m.ncols(),
        #[cfg(feature = "wgpu")]
        Csr64Inner::WgpuF32(m) => m.ncols(),
        #[cfg(feature = "wgpu")]
        Csr64Inner::WgpuF64(m) => m.ncols(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        Csr64Inner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_nnz(csr: *const LsCsr64) -> usize {
    if csr.is_null() {
        return 0;
    }
    match &(unsafe { &*csr }).inner {
        #[cfg(feature = "cuda")]
        Csr64Inner::CudaF32(m) => m.nnz(),
        #[cfg(feature = "cuda")]
        Csr64Inner::CudaF64(m) => m.nnz(),
        #[cfg(feature = "wgpu")]
        Csr64Inner::WgpuF32(m) => m.nnz(),
        #[cfg(feature = "wgpu")]
        Csr64Inner::WgpuF64(m) => m.nnz(),
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        Csr64Inner::_None => 0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_destroy(csr: *mut LsCsr64) {
    unsafe { destroy_handle(csr) };
}

fn csr64_spmv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: Transpose,
    alpha: f64,
    a: &LsCsr64,
    x: &LsVec,
    beta: f64,
    y: &mut LsVec,
) -> FfiResult<()>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_csr64_spmv(a)")?;
    let x = x.borrow_typed("ls_csr64_spmv(x)")?;
    let y = y.borrow_typed_mut("ls_csr64_spmv(y)")?;
    csr_spmv_op_i64(
        ctx.client(),
        op,
        F::from_f64_val(alpha),
        a,
        x,
        F::from_f64_val(beta),
        y,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_spmv(
    ctx: *const LsContext,
    op: LsTranspose,
    alpha: f64,
    a: *const LsCsr64,
    x: *const LsVec,
    beta: f64,
    y: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let op = parse_transpose(op)?;
        let a = unsafe { ref_or_err(a, "a")? };
        let x = unsafe { ref_or_err(x, "x")? };
        let y = unsafe { mut_or_err(y, "y")? };
        dispatch_ctx_dtype!(ctx, y.dtype(), csr64_spmv_impl, op, alpha, a, x, beta, y)
    })
}

fn csr64_spmm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    op: Transpose,
    alpha: f64,
    a: &LsCsr64,
    b: &LsDense,
    beta: f64,
    c: &mut LsDense,
) -> FfiResult<()>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
    LsDense: TypedRef<R, F, Target = DenseMatrix<R, F>>,
{
    let a = a.borrow_typed("ls_csr64_spmm(a)")?;
    let b = b.borrow_typed("ls_csr64_spmm(b)")?;
    let c = c.borrow_typed_mut("ls_csr64_spmm(c)")?;
    csr_spmm_i64(
        ctx.client(),
        op,
        F::from_f64_val(alpha),
        a,
        b,
        F::from_f64_val(beta),
        c,
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_spmm(
    ctx: *const LsContext,
    op: LsTranspose,
    alpha: f64,
    a: *const LsCsr64,
    b: *const LsDense,
    beta: f64,
    c: *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let op = parse_transpose(op)?;
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let c = unsafe { mut_or_err(c, "c")? };
        dispatch_ctx_dtype!(ctx, c.dtype(), csr64_spmm_impl, op, alpha, a, b, beta, c)
    })
}

fn csr64_transpose_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr64,
) -> FfiResult<LsCsr64>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
{
    let a = a.borrow_typed("ls_csr64_transpose(a)")?;
    Ok(LsCsr64::from_typed(csr_transpose_i64(ctx.client(), a)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_transpose(
    ctx: *const LsContext,
    a: *const LsCsr64,
    out_at: *mut *mut LsCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let res = dispatch_ctx_dtype!(ctx, csr64_dtype(a), csr64_transpose_impl, a)?;
        unsafe { write_out_handle(out_at, res, "out_at") }
    })
}

fn csr64_geam_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    alpha: f64,
    a: &LsCsr64,
    beta: f64,
    b: &LsCsr64,
) -> FfiResult<LsCsr64>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
{
    let a = a.borrow_typed("ls_csr64_geam(a)")?;
    let b = b.borrow_typed("ls_csr64_geam(b)")?;
    Ok(LsCsr64::from_typed(csr_geam_i64(
        ctx.client(),
        F::from_f64_val(alpha),
        a,
        F::from_f64_val(beta),
        b,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_geam(
    ctx: *const LsContext,
    alpha: f64,
    a: *const LsCsr64,
    beta: f64,
    b: *const LsCsr64,
    out_c: *mut *mut LsCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let res = dispatch_ctx_dtype!(ctx, csr64_dtype(a), csr64_geam_impl, alpha, a, beta, b)?;
        unsafe { write_out_handle(out_c, res, "out_c") }
    })
}

fn csr64_spgemm_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr64,
    b: &LsCsr64,
) -> FfiResult<LsCsr64>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
{
    let a = a.borrow_typed("ls_csr64_spgemm(a)")?;
    let b = b.borrow_typed("ls_csr64_spgemm(b)")?;
    Ok(LsCsr64::from_typed(csr_spgemm_i64(ctx.client(), a, b)?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_spgemm(
    ctx: *const LsContext,
    a: *const LsCsr64,
    b: *const LsCsr64,
    out_c: *mut *mut LsCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let res = dispatch_ctx_dtype!(ctx, csr64_dtype(a), csr64_spgemm_impl, a, b)?;
        unsafe { write_out_handle(out_c, res, "out_c") }
    })
}

fn tri_analysis64_create_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr64,
    uplo: Uplo,
) -> FfiResult<LsTriAnalysis64>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
    LsTriAnalysis64: BackendRef<R, Target = CsrTriangularAnalysis64<R>>,
{
    let a = a.borrow_typed("ls_tri_analysis64_create(a)")?;
    Ok(LsTriAnalysis64::from_backend(
        CsrTriangularAnalysis64::analyze_csr64(ctx.client(), a, uplo)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tri_analysis64_create(
    ctx: *const LsContext,
    a: *const LsCsr64,
    uplo: LsUplo,
    out_analysis: *mut *mut LsTriAnalysis64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let uplo = parse_uplo(uplo)?;
        let res = dispatch_ctx_dtype!(ctx, csr64_dtype(a), tri_analysis64_create_impl, a, uplo)?;
        unsafe { write_out_handle(out_analysis, res, "out_analysis") }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_tri_analysis64_destroy(analysis: *mut LsTriAnalysis64) {
    unsafe { destroy_handle(analysis) };
}

fn csr64_sptrsv_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr64,
    analysis: &LsTriAnalysis64,
    diag: Diag,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
    LsTriAnalysis64: BackendRef<R, Target = CsrTriangularAnalysis64<R>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let a = a.borrow_typed("ls_csr64_sptrsv(a)")?;
    let an = analysis.borrow_backend("ls_csr64_sptrsv(analysis)")?;
    let b = b.borrow_typed("ls_csr64_sptrsv(b)")?;
    let x = x.borrow_typed_mut("ls_csr64_sptrsv(x)")?;
    csr_sptrsv_i64(ctx.client(), an, diag, a, b, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_sptrsv(
    ctx: *const LsContext,
    a: *const LsCsr64,
    analysis: *const LsTriAnalysis64,
    diag: LsDiag,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let analysis = unsafe { ref_or_err(analysis, "analysis")? };
        let diag = parse_diag(diag)?;
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, x.dtype(), csr64_sptrsv_impl, a, analysis, diag, b, x)
    })
}

// ---- SparseCholesky64 ----

fn chol64_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr64,
    ordering: Ordering,
) -> FfiResult<LsSparseCholesky64>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
    LsSparseCholesky64: TypedRef<R, F, Target = SparseCholesky64<R, F>>,
{
    let a = a.borrow_typed("ls_sparse_cholesky64_analyze(a)")?;
    Ok(LsSparseCholesky64::from_typed(
        SparseCholesky64::analyze_csr64(ctx.client(), a, ordering)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky64_analyze(
    ctx: *const LsContext,
    a: *const LsCsr64,
    ordering: LsOrdering,
    out_solver: *mut *mut LsSparseCholesky64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let ordering = parse_ordering(ordering)?;
        let res = dispatch_ctx_dtype!(ctx, csr64_dtype(a), chol64_analyze_impl, a, ordering)?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn chol64_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky64,
    a: &LsCsr64,
) -> FfiResult<()>
where
    LsSparseCholesky64: TypedRef<R, F, Target = SparseCholesky64<R, F>>,
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky64_factorize(solver)")?;
    let a = a.borrow_typed("ls_sparse_cholesky64_factorize(a)")?;
    s.factorize(ctx.client(), a)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky64_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky64,
    a: *const LsCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        dispatch_ctx_dtype!(ctx, csr64_dtype(a), chol64_factorize_impl, solver, a)
    })
}

fn chol64_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseCholesky64,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseCholesky64: TypedRef<R, F, Target = SparseCholesky64<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_cholesky64_solve(solver)")?;
    let b = b.borrow_typed("ls_sparse_cholesky64_solve(b)")?;
    let x = x.borrow_typed_mut("ls_sparse_cholesky64_solve(x)")?;
    s.solve(ctx.client(), b, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky64_solve(
    ctx: *const LsContext,
    solver: *mut LsSparseCholesky64,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, x.dtype(), chol64_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_cholesky64_destroy(solver: *mut LsSparseCholesky64) {
    unsafe { destroy_handle(solver) };
}

// ---- SparseLdlt64 ----

fn ldlt64_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr64,
    ordering: Ordering,
    cfg: LdltConfig,
) -> FfiResult<LsSparseLdlt64>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
    LsSparseLdlt64: TypedRef<R, F, Target = SparseLdlt64<R, F>>,
{
    let a = a.borrow_typed("ls_sparse_ldlt64_analyze(a)")?;
    Ok(LsSparseLdlt64::from_typed(
        SparseLdlt64::analyze_csr64_with_config(ctx.client(), a, ordering, cfg)?,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt64_analyze(
    ctx: *const LsContext,
    a: *const LsCsr64,
    ordering: LsOrdering,
    config: *const LsLdltConfig,
    out_solver: *mut *mut LsSparseLdlt64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let ordering = parse_ordering(ordering)?;
        let cfg = if config.is_null() {
            LdltConfig::default()
        } else {
            LdltConfig::from(unsafe { *config })
        };
        let res = dispatch_ctx_dtype!(ctx, csr64_dtype(a), ldlt64_analyze_impl, a, ordering, cfg)?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn ldlt64_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLdlt64,
    a: &LsCsr64,
) -> FfiResult<LsInertia>
where
    LsSparseLdlt64: TypedRef<R, F, Target = SparseLdlt64<R, F>>,
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_ldlt64_factorize(solver)")?;
    let a = a.borrow_typed("ls_sparse_ldlt64_factorize(a)")?;
    let inertia = s.factorize(ctx.client(), a)?;
    Ok(LsInertia::from(inertia))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt64_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseLdlt64,
    a: *const LsCsr64,
    out_inertia: *mut LsInertia,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let inertia = dispatch_ctx_dtype!(ctx, csr64_dtype(a), ldlt64_factorize_impl, solver, a)?;
        if !out_inertia.is_null() {
            unsafe { *out_inertia = inertia };
        }
        Ok(())
    })
}

fn ldlt64_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLdlt64,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseLdlt64: TypedRef<R, F, Target = SparseLdlt64<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_ldlt64_solve(solver)")?;
    let b = b.borrow_typed("ls_sparse_ldlt64_solve(b)")?;
    let x = x.borrow_typed_mut("ls_sparse_ldlt64_solve(x)")?;
    s.solve(ctx.client(), b, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt64_solve(
    ctx: *const LsContext,
    solver: *mut LsSparseLdlt64,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, x.dtype(), ldlt64_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_ldlt64_destroy(solver: *mut LsSparseLdlt64) {
    unsafe { destroy_handle(solver) };
}

// ---- SparseLu64 ----

fn lu64_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr64,
    cfg: SparseLuConfig,
) -> FfiResult<LsSparseLu64>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
    LsSparseLu64: TypedRef<R, F, Target = SparseLu64<R, F>>,
{
    let a = a.borrow_typed("ls_sparse_lu64_analyze(a)")?;
    Ok(LsSparseLu64::from_typed(SparseLu64::analyze_csr64(
        ctx.client(),
        a,
        cfg,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu64_analyze(
    ctx: *const LsContext,
    a: *const LsCsr64,
    config: *const LsSparseLuConfig,
    out_solver: *mut *mut LsSparseLu64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let cfg = if config.is_null() {
            SparseLuConfig::default()
        } else {
            SparseLuConfig::try_from(unsafe { *config })?
        };
        let res = dispatch_ctx_dtype!(ctx, csr64_dtype(a), lu64_analyze_impl, a, cfg)?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn lu64_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLu64,
    a: &LsCsr64,
) -> FfiResult<()>
where
    LsSparseLu64: TypedRef<R, F, Target = SparseLu64<R, F>>,
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_lu64_factorize(solver)")?;
    let a = a.borrow_typed("ls_sparse_lu64_factorize(a)")?;
    s.factorize(ctx.client(), a)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu64_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseLu64,
    a: *const LsCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        dispatch_ctx_dtype!(ctx, csr64_dtype(a), lu64_factorize_impl, solver, a)
    })
}

fn lu64_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseLu64,
    op: Transpose,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseLu64: TypedRef<R, F, Target = SparseLu64<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_lu64_solve(solver)")?;
    let b = b.borrow_typed("ls_sparse_lu64_solve(b)")?;
    let x = x.borrow_typed_mut("ls_sparse_lu64_solve(x)")?;
    s.solve_op(ctx.client(), op, b, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu64_solve(
    ctx: *const LsContext,
    solver: *mut LsSparseLu64,
    op: LsTranspose,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let op = parse_transpose(op)?;
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, x.dtype(), lu64_solve_impl, solver, op, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_lu64_destroy(solver: *mut LsSparseLu64) {
    unsafe { destroy_handle(solver) };
}

// ---- SparseQr64 ----

fn qr64_analyze_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    a: &LsCsr64,
    ordering: Ordering,
) -> FfiResult<LsSparseQr64>
where
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
    LsSparseQr64: TypedRef<R, F, Target = SparseQr64<R, F>>,
{
    let a = a.borrow_typed("ls_sparse_qr64_analyze(a)")?;
    Ok(LsSparseQr64::from_typed(SparseQr64::analyze_csr64(
        ctx.client(),
        a,
        ordering,
    )?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr64_analyze(
    ctx: *const LsContext,
    a: *const LsCsr64,
    ordering: LsOrdering,
    out_solver: *mut *mut LsSparseQr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let ordering = parse_ordering(ordering)?;
        let res = dispatch_ctx_dtype!(ctx, csr64_dtype(a), qr64_analyze_impl, a, ordering)?;
        unsafe { write_out_handle(out_solver, res, "out_solver") }
    })
}

fn qr64_factorize_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseQr64,
    a: &LsCsr64,
) -> FfiResult<()>
where
    LsSparseQr64: TypedRef<R, F, Target = SparseQr64<R, F>>,
    LsCsr64: TypedRef<R, F, Target = CsrMatrix64<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_qr64_factorize(solver)")?;
    let a = a.borrow_typed("ls_sparse_qr64_factorize(a)")?;
    s.factorize(ctx.client(), a)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr64_factorize(
    ctx: *const LsContext,
    solver: *mut LsSparseQr64,
    a: *const LsCsr64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let a = unsafe { ref_or_err(a, "a")? };
        dispatch_ctx_dtype!(ctx, csr64_dtype(a), qr64_factorize_impl, solver, a)
    })
}

fn qr64_solve_impl<R: Backend, F: FfiScalar>(
    ctx: &GpuContext<R>,
    solver: &mut LsSparseQr64,
    b: &LsVec,
    x: &mut LsVec,
) -> FfiResult<()>
where
    LsSparseQr64: TypedRef<R, F, Target = SparseQr64<R, F>>,
    LsVec: TypedRef<R, F, Target = DeviceVec<R, F>>,
{
    let s = solver.borrow_typed_mut("ls_sparse_qr64_solve(solver)")?;
    let b = b.borrow_typed("ls_sparse_qr64_solve(b)")?;
    let x = x.borrow_typed_mut("ls_sparse_qr64_solve(x)")?;
    s.solve(ctx.client(), b, x)?;
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr64_solve(
    ctx: *const LsContext,
    solver: *mut LsSparseQr64,
    b: *const LsVec,
    x: *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let solver = unsafe { mut_or_err(solver, "solver")? };
        let b = unsafe { ref_or_err(b, "b")? };
        let x = unsafe { mut_or_err(x, "x")? };
        dispatch_ctx_dtype!(ctx, x.dtype(), qr64_solve_impl, solver, b, x)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_sparse_qr64_destroy(solver: *mut LsSparseQr64) {
    unsafe { destroy_handle(solver) };
}

// ============================================================================
// Pillar 3: Zero-Copy External GPU Buffer Export & D2D Interop
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_export_gpu_buf(
    ctx: *const LsContext,
    v: *const LsVec,
    out_view: *mut *mut LsGpuBufView,
    out_desc: *mut LsGpuBufferDesc,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let v = unsafe { ref_or_err(v, "v")? };

        let view_obj = match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => {
                let view = match v.dtype() {
                    LS_DTYPE_F32 => {
                        let dv = <LsVec as TypedRef<CudaRuntime, f32>>::borrow_typed(
                            v,
                            "ls_vec_export_gpu_buf",
                        )?;
                        vec_as_cuda_view(c.client(), dv)?
                    }
                    _ => {
                        let dv = <LsVec as TypedRef<CudaRuntime, f64>>::borrow_typed(
                            v,
                            "ls_vec_export_gpu_buf",
                        )?;
                        vec_as_cuda_view(c.client(), dv)?
                    }
                };
                let desc = LsGpuBufferDesc::from(view.as_desc());
                LsGpuBufView {
                    inner: GpuBufViewInner::Cuda(view),
                    desc,
                }
            }
            #[cfg(feature = "wgpu")]
            ContextInner::Wgpu(c) => {
                let view = match v.dtype() {
                    LS_DTYPE_F32 => {
                        let dv = <LsVec as TypedRef<WgpuRuntime, f32>>::borrow_typed(
                            v,
                            "ls_vec_export_gpu_buf",
                        )?;
                        vec_as_wgpu_view(c.client(), dv)?
                    }
                    _ => {
                        let dv = <LsVec as TypedRef<WgpuRuntime, f64>>::borrow_typed(
                            v,
                            "ls_vec_export_gpu_buf",
                        )?;
                        vec_as_wgpu_view(c.client(), dv)?
                    }
                };
                let desc = LsGpuBufferDesc::from(view.as_desc());
                LsGpuBufView {
                    inner: GpuBufViewInner::Wgpu(view),
                    desc,
                }
            }
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            ContextInner::_None => {
                return Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "no GPU backend enabled",
                ));
            }
        };

        let desc = view_obj.desc;
        unsafe {
            write_out_handle(out_view, view_obj, "out_view")?;
            if !out_desc.is_null() {
                *out_desc = desc;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_export_gpu_buf(
    ctx: *const LsContext,
    a: *const LsDense,
    out_view: *mut *mut LsGpuBufView,
    out_desc: *mut LsGpuBufferDesc,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };

        let view_obj = match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => {
                let view = match a.dtype() {
                    LS_DTYPE_F32 => {
                        let dm = <LsDense as TypedRef<CudaRuntime, f32>>::borrow_typed(
                            a,
                            "ls_dense_export_gpu_buf",
                        )?;
                        dense_as_cuda_view(c.client(), dm)?
                    }
                    _ => {
                        let dm = <LsDense as TypedRef<CudaRuntime, f64>>::borrow_typed(
                            a,
                            "ls_dense_export_gpu_buf",
                        )?;
                        dense_as_cuda_view(c.client(), dm)?
                    }
                };
                let desc = LsGpuBufferDesc::from(view.as_desc());
                LsGpuBufView {
                    inner: GpuBufViewInner::Cuda(view),
                    desc,
                }
            }
            #[cfg(feature = "wgpu")]
            ContextInner::Wgpu(c) => {
                let view = match a.dtype() {
                    LS_DTYPE_F32 => {
                        let dm = <LsDense as TypedRef<WgpuRuntime, f32>>::borrow_typed(
                            a,
                            "ls_dense_export_gpu_buf",
                        )?;
                        dense_as_wgpu_view(c.client(), dm)?
                    }
                    _ => {
                        let dm = <LsDense as TypedRef<WgpuRuntime, f64>>::borrow_typed(
                            a,
                            "ls_dense_export_gpu_buf",
                        )?;
                        dense_as_wgpu_view(c.client(), dm)?
                    }
                };
                let desc = LsGpuBufferDesc::from(view.as_desc());
                LsGpuBufView {
                    inner: GpuBufViewInner::Wgpu(view),
                    desc,
                }
            }
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            ContextInner::_None => {
                return Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "no GPU backend enabled",
                ));
            }
        };

        let desc = view_obj.desc;
        unsafe {
            write_out_handle(out_view, view_obj, "out_view")?;
            if !out_desc.is_null() {
                *out_desc = desc;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_export_values_gpu_buf(
    ctx: *const LsContext,
    a: *const LsCsr,
    out_view: *mut *mut LsGpuBufView,
    out_desc: *mut LsGpuBufferDesc,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };

        let view_obj = match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => {
                let view = match a.dtype() {
                    LS_DTYPE_F32 => {
                        let m = <LsCsr as TypedRef<CudaRuntime, f32>>::borrow_typed(
                            a,
                            "ls_csr_export_values_gpu_buf",
                        )?;
                        csr_values_as_cuda_view(c.client(), m)?
                    }
                    _ => {
                        let m = <LsCsr as TypedRef<CudaRuntime, f64>>::borrow_typed(
                            a,
                            "ls_csr_export_values_gpu_buf",
                        )?;
                        csr_values_as_cuda_view(c.client(), m)?
                    }
                };
                let desc = LsGpuBufferDesc::from(view.as_desc());
                LsGpuBufView {
                    inner: GpuBufViewInner::Cuda(view),
                    desc,
                }
            }
            #[cfg(feature = "wgpu")]
            ContextInner::Wgpu(c) => {
                let view = match a.dtype() {
                    LS_DTYPE_F32 => {
                        let m = <LsCsr as TypedRef<WgpuRuntime, f32>>::borrow_typed(
                            a,
                            "ls_csr_export_values_gpu_buf",
                        )?;
                        csr_values_as_wgpu_view(c.client(), m)?
                    }
                    _ => {
                        let m = <LsCsr as TypedRef<WgpuRuntime, f64>>::borrow_typed(
                            a,
                            "ls_csr_export_values_gpu_buf",
                        )?;
                        csr_values_as_wgpu_view(c.client(), m)?
                    }
                };
                let desc = LsGpuBufferDesc::from(view.as_desc());
                LsGpuBufView {
                    inner: GpuBufViewInner::Wgpu(view),
                    desc,
                }
            }
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            ContextInner::_None => {
                return Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "no GPU backend enabled",
                ));
            }
        };

        let desc = view_obj.desc;
        unsafe {
            write_out_handle(out_view, view_obj, "out_view")?;
            if !out_desc.is_null() {
                *out_desc = desc;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_export_values_gpu_buf(
    ctx: *const LsContext,
    a: *const LsCsr64,
    out_view: *mut *mut LsGpuBufView,
    out_desc: *mut LsGpuBufferDesc,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        let dt = csr64_dtype(a);

        let view_obj = match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => {
                let view = match dt {
                    LS_DTYPE_F32 => {
                        let m = <LsCsr64 as TypedRef<CudaRuntime, f32>>::borrow_typed(
                            a,
                            "ls_csr64_export_values_gpu_buf",
                        )?;
                        csr64_values_as_cuda_view(c.client(), m)?
                    }
                    _ => {
                        let m = <LsCsr64 as TypedRef<CudaRuntime, f64>>::borrow_typed(
                            a,
                            "ls_csr64_export_values_gpu_buf",
                        )?;
                        csr64_values_as_cuda_view(c.client(), m)?
                    }
                };
                let desc = LsGpuBufferDesc::from(view.as_desc());
                LsGpuBufView {
                    inner: GpuBufViewInner::Cuda(view),
                    desc,
                }
            }
            #[cfg(feature = "wgpu")]
            ContextInner::Wgpu(c) => {
                let view = match dt {
                    LS_DTYPE_F32 => {
                        let m = <LsCsr64 as TypedRef<WgpuRuntime, f32>>::borrow_typed(
                            a,
                            "ls_csr64_export_values_gpu_buf",
                        )?;
                        csr64_values_as_wgpu_view(c.client(), m)?
                    }
                    _ => {
                        let m = <LsCsr64 as TypedRef<WgpuRuntime, f64>>::borrow_typed(
                            a,
                            "ls_csr64_export_values_gpu_buf",
                        )?;
                        csr64_values_as_wgpu_view(c.client(), m)?
                    }
                };
                let desc = LsGpuBufferDesc::from(view.as_desc());
                LsGpuBufView {
                    inner: GpuBufViewInner::Wgpu(view),
                    desc,
                }
            }
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            ContextInner::_None => {
                return Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "no GPU backend enabled",
                ));
            }
        };

        let desc = view_obj.desc;
        unsafe {
            write_out_handle(out_view, view_obj, "out_view")?;
            if !out_desc.is_null() {
                *out_desc = desc;
            }
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gpu_buf_view_desc(
    view: *const LsGpuBufView,
    out_desc: *mut LsGpuBufferDesc,
) -> LsStatus {
    ffi_exec(|| {
        let view = unsafe { ref_or_err(view, "view")? };
        let out_desc = unsafe { mut_or_err(out_desc, "out_desc")? };
        *out_desc = view.desc;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_gpu_buf_view_destroy(view: *mut LsGpuBufView) {
    unsafe { destroy_handle(view) };
}

// ---- CUDA Zero-Host-Roundtrip D2D Import & Write-Back ----

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_from_cuda_ptr(
    ctx: *const LsContext,
    dtype: LsDtype,
    cu_device_ptr: u64,
    len: usize,
    out_vec: *mut *mut LsVec,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dt = ctx.check_dtype(dtype)?;
        match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => {
                let v = match dt {
                    LS_DTYPE_F32 => {
                        let dv =
                            unsafe { vec_from_cuda_ptr::<f32>(c.client(), cu_device_ptr, len)? };
                        <LsVec as TypedRef<CudaRuntime, f32>>::from_typed(dv)
                    }
                    LS_DTYPE_F64 => {
                        let dv =
                            unsafe { vec_from_cuda_ptr::<f64>(c.client(), cu_device_ptr, len)? };
                        <LsVec as TypedRef<CudaRuntime, f64>>::from_typed(dv)
                    }
                    _ => return Err(FfiError::new(LS_ERR_INVALID_ARG, "invalid dtype")),
                };
                unsafe { write_out_handle(out_vec, v, "out_vec") }
            }
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (dt, cu_device_ptr, len, out_vec);
                Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "ls_vec_from_cuda_ptr requires a CUDA context",
                ))
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_vec_copy_to_cuda_ptr(
    ctx: *const LsContext,
    v: *const LsVec,
    dst_cu_device_ptr: u64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let v = unsafe { ref_or_err(v, "v")? };
        match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => match v.dtype() {
                LS_DTYPE_F32 => {
                    let dv = <LsVec as TypedRef<CudaRuntime, f32>>::borrow_typed(
                        v,
                        "ls_vec_copy_to_cuda_ptr",
                    )?;
                    unsafe { vec_copy_to_cuda_ptr(c.client(), dv, dst_cu_device_ptr)? };
                    Ok(())
                }
                _ => {
                    let dv = <LsVec as TypedRef<CudaRuntime, f64>>::borrow_typed(
                        v,
                        "ls_vec_copy_to_cuda_ptr",
                    )?;
                    unsafe { vec_copy_to_cuda_ptr(c.client(), dv, dst_cu_device_ptr)? };
                    Ok(())
                }
            },
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (v, dst_cu_device_ptr);
                Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "ls_vec_copy_to_cuda_ptr requires a CUDA context",
                ))
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_from_cuda_ptr(
    ctx: *const LsContext,
    dtype: LsDtype,
    cu_device_ptr: u64,
    nrows: usize,
    ncols: usize,
    out_mat: *mut *mut LsDense,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let dt = ctx.check_dtype(dtype)?;
        match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => {
                let m = match dt {
                    LS_DTYPE_F32 => {
                        let dm = unsafe {
                            dense_from_cuda_ptr::<f32>(c.client(), nrows, ncols, cu_device_ptr)?
                        };
                        <LsDense as TypedRef<CudaRuntime, f32>>::from_typed(dm)
                    }
                    LS_DTYPE_F64 => {
                        let dm = unsafe {
                            dense_from_cuda_ptr::<f64>(c.client(), nrows, ncols, cu_device_ptr)?
                        };
                        <LsDense as TypedRef<CudaRuntime, f64>>::from_typed(dm)
                    }
                    _ => return Err(FfiError::new(LS_ERR_INVALID_ARG, "invalid dtype")),
                };
                unsafe { write_out_handle(out_mat, m, "out_mat") }
            }
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (dt, cu_device_ptr, nrows, ncols, out_mat);
                Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "ls_dense_from_cuda_ptr requires a CUDA context",
                ))
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_dense_copy_to_cuda_ptr(
    ctx: *const LsContext,
    a: *const LsDense,
    dst_cu_device_ptr: u64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { ref_or_err(a, "a")? };
        match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => match a.dtype() {
                LS_DTYPE_F32 => {
                    let dm = <LsDense as TypedRef<CudaRuntime, f32>>::borrow_typed(
                        a,
                        "ls_dense_copy_to_cuda_ptr",
                    )?;
                    unsafe { dense_copy_to_cuda_ptr(c.client(), dm, dst_cu_device_ptr)? };
                    Ok(())
                }
                _ => {
                    let dm = <LsDense as TypedRef<CudaRuntime, f64>>::borrow_typed(
                        a,
                        "ls_dense_copy_to_cuda_ptr",
                    )?;
                    unsafe { dense_copy_to_cuda_ptr(c.client(), dm, dst_cu_device_ptr)? };
                    Ok(())
                }
            },
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (a, dst_cu_device_ptr);
                Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "ls_dense_copy_to_cuda_ptr requires a CUDA context",
                ))
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr_update_values_from_cuda_ptr(
    ctx: *const LsContext,
    a: *mut LsCsr,
    src_cu_device_ptr: u64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { mut_or_err(a, "a")? };
        match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => match a.dtype() {
                LS_DTYPE_F32 => {
                    let m = <LsCsr as TypedRef<CudaRuntime, f32>>::borrow_typed_mut(
                        a,
                        "ls_csr_update_values_from_cuda_ptr",
                    )?;
                    unsafe { csr_update_values_from_cuda_ptr(c.client(), m, src_cu_device_ptr)? };
                    Ok(())
                }
                _ => {
                    let m = <LsCsr as TypedRef<CudaRuntime, f64>>::borrow_typed_mut(
                        a,
                        "ls_csr_update_values_from_cuda_ptr",
                    )?;
                    unsafe { csr_update_values_from_cuda_ptr(c.client(), m, src_cu_device_ptr)? };
                    Ok(())
                }
            },
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (a, src_cu_device_ptr);
                Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "ls_csr_update_values_from_cuda_ptr requires a CUDA context",
                ))
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_csr64_update_values_from_cuda_ptr(
    ctx: *const LsContext,
    a: *mut LsCsr64,
    src_cu_device_ptr: u64,
) -> LsStatus {
    ffi_exec(|| {
        let ctx = unsafe { ref_or_err(ctx, "ctx")? };
        let a = unsafe { mut_or_err(a, "a")? };
        match &ctx.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => match csr64_dtype(a) {
                LS_DTYPE_F32 => {
                    let m = <LsCsr64 as TypedRef<CudaRuntime, f32>>::borrow_typed_mut(
                        a,
                        "ls_csr64_update_values_from_cuda_ptr",
                    )?;
                    unsafe { csr64_update_values_from_cuda_ptr(c.client(), m, src_cu_device_ptr)? };
                    Ok(())
                }
                _ => {
                    let m = <LsCsr64 as TypedRef<CudaRuntime, f64>>::borrow_typed_mut(
                        a,
                        "ls_csr64_update_values_from_cuda_ptr",
                    )?;
                    unsafe { csr64_update_values_from_cuda_ptr(c.client(), m, src_cu_device_ptr)? };
                    Ok(())
                }
            },
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (a, src_cu_device_ptr);
                Err(FfiError::new(
                    LS_ERR_BACKEND_UNAVAILABLE,
                    "ls_csr64_update_values_from_cuda_ptr requires a CUDA context",
                ))
            }
        }
    })
}
