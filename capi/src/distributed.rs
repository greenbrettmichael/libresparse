//! Multi-GPU & Distributed Linear Algebra (`cuDSS MG` / `cuSPARSE Mg` parity) C-ABI exports.

use core::ffi::{c_int, c_void};

use libresparse_core::{
    Backend, BlockJacobiLocalSolver, DistBlockJacobiPreconditioner, DistIdentityPreconditioner,
    DistJacobiPreconditioner, DistRasPreconditioner, DistributedCsrMatrix, DistributedDenseMatrix,
    DistributedVec, GmresConfig, IterativeConfig, LdltConfig, MpiComm, MultiGpuContext,
    MultiGpuSparseCholesky, MultiGpuSparseLdlt, MultiGpuSparseLu, Ordering, RowPartition, Scalar,
    SolveReport, SparseLuConfig, Transpose, dist_bicgstab_solve, dist_csr_spmm, dist_csr_spmv,
    dist_gmres_solve, dist_pcg_solve,
};
#[cfg(feature = "cuda")]
use libresparse_core::{CudaRuntime, cuda_device_count};
#[cfg(feature = "wgpu")]
use libresparse_core::{WgpuDevice, WgpuRuntime};

use crate::error::{FfiError, FfiResult, LsStatus, ffi_exec, mut_or_err, ref_or_err};
use crate::types::{
    LS_DTYPE_F32, LS_DTYPE_F64, LsDtype, LsGmresConfig, LsInertia, LsIterativeConfig, LsLdltConfig,
    LsOrdering, LsSolveReport, LsSparseLuConfig, LsTranspose, parse_ordering, parse_transpose,
};

// ============================================================================
// C-ABI Preconditioner Kind Enum
// ============================================================================

pub type LsDistPrecond = i32;
pub const LS_DIST_PRECOND_IDENTITY: LsDistPrecond = 0;
pub const LS_DIST_PRECOND_JACOBI: LsDistPrecond = 1;
pub const LS_DIST_PRECOND_BLOCK_JACOBI_IC0: LsDistPrecond = 2;
pub const LS_DIST_PRECOND_BLOCK_JACOBI_ILU0: LsDistPrecond = 3;
pub const LS_DIST_PRECOND_BLOCK_JACOBI_CHOLESKY: LsDistPrecond = 4;
pub const LS_DIST_PRECOND_BLOCK_JACOBI_LU: LsDistPrecond = 5;
pub const LS_DIST_PRECOND_RAS: LsDistPrecond = 6;

// ============================================================================
// Opaque Multi-GPU Handles
// ============================================================================

enum MgContextInner {
    #[cfg(feature = "cuda")]
    Cuda(MultiGpuContext<CudaRuntime>),
    #[cfg(feature = "wgpu")]
    Wgpu(MultiGpuContext<WgpuRuntime>),
}

/// Opaque single-process multi-GPU execution context (`ls_mg_context_t`).
pub struct LsMgContext {
    inner: MgContextInner,
}

enum MgCholInner {
    #[cfg(feature = "cuda")]
    CudaF32(MultiGpuSparseCholesky<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(MultiGpuSparseCholesky<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(MultiGpuSparseCholesky<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu")]
    WgpuF64(MultiGpuSparseCholesky<WgpuRuntime, f64>),
}

/// Opaque multi-GPU multifrontal sparse Cholesky handle (`ls_mg_sparse_cholesky_t`).
pub struct LsMgSparseCholesky {
    inner: MgCholInner,
}

enum MgLdltInner {
    #[cfg(feature = "cuda")]
    CudaF32(MultiGpuSparseLdlt<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(MultiGpuSparseLdlt<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(MultiGpuSparseLdlt<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu")]
    WgpuF64(MultiGpuSparseLdlt<WgpuRuntime, f64>),
}

/// Opaque multi-GPU symmetric indefinite sparse LDL^T handle (`ls_mg_sparse_ldlt_t`).
pub struct LsMgSparseLdlt {
    inner: MgLdltInner,
}

enum MgLuInner {
    #[cfg(feature = "cuda")]
    CudaF32(MultiGpuSparseLu<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(MultiGpuSparseLu<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(MultiGpuSparseLu<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu")]
    WgpuF64(MultiGpuSparseLu<WgpuRuntime, f64>),
}

/// Opaque multi-GPU general non-symmetric sparse LU handle (`ls_mg_sparse_lu_t`).
pub struct LsMgSparseLu {
    inner: MgLuInner,
}

// ============================================================================
// Topology & MPI Discovery
// ============================================================================

/// Query the number of visible NVIDIA CUDA GPUs (`0` if CUDA is disabled or unavailable).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_cuda_device_count(out_count: *mut usize) -> LsStatus {
    ffi_exec(|| {
        let out = unsafe { mut_or_err(out_count, "out_count") }?;
        #[cfg(feature = "cuda")]
        {
            *out = cuda_device_count()?;
        }
        #[cfg(not(feature = "cuda"))]
        {
            *out = 0;
        }
        Ok(())
    })
}

/// Returns `1` if a compatible `libmpi.so` is dynamically loadable on this machine, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn ls_mpi_is_available() -> c_int {
    i32::from(MpiComm::is_available())
}

// ============================================================================
// Multi-GPU Context Lifecycle
// ============================================================================

/// Create a multi-GPU CUDA context on `ordinals[0..num_devices]` (automatic NVLink/PCIe P2P).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_context_create_cuda(
    ordinals: *const usize,
    num_devices: usize,
    out_ctx: *mut *mut LsMgContext,
) -> LsStatus {
    ffi_exec(|| {
        let out = unsafe { mut_or_err(out_ctx, "out_ctx") }?;
        *out = core::ptr::null_mut();
        if num_devices == 0 || ordinals.is_null() {
            return Err(FfiError::invalid(
                "ls_mg_context_create_cuda: ordinals must be non-null and num_devices >= 1",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let slice = unsafe { core::slice::from_raw_parts(ordinals, num_devices) };
            let ctx = MultiGpuContext::from_cuda_ordinals(slice)?;
            *out = Box::into_raw(Box::new(LsMgContext {
                inner: MgContextInner::Cuda(ctx),
            }));
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = ordinals;
            Err(FfiError::invalid(
                "ls_mg_context_create_cuda: library was built without the `cuda` feature",
            ))
        }
    })
}

/// Create a multi-GPU CUDA context spanning all visible NVIDIA GPUs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_context_create_all_cuda(out_ctx: *mut *mut LsMgContext) -> LsStatus {
    ffi_exec(|| {
        let out = unsafe { mut_or_err(out_ctx, "out_ctx") }?;
        *out = core::ptr::null_mut();
        #[cfg(feature = "cuda")]
        {
            let ctx = MultiGpuContext::all_cuda_gpus()?;
            *out = Box::into_raw(Box::new(LsMgContext {
                inner: MgContextInner::Cuda(ctx),
            }));
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(FfiError::invalid(
                "ls_mg_context_create_all_cuda: library was built without the `cuda` feature",
            ))
        }
    })
}

/// Create a multi-GPU WGPU/Vulkan context with `num_devices` ranks on `DefaultDevice`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_context_create_wgpu(
    num_devices: usize,
    out_ctx: *mut *mut LsMgContext,
) -> LsStatus {
    ffi_exec(|| {
        let out = unsafe { mut_or_err(out_ctx, "out_ctx") }?;
        *out = core::ptr::null_mut();
        if num_devices == 0 {
            return Err(FfiError::invalid(
                "ls_mg_context_create_wgpu: num_devices must be >= 1",
            ));
        }
        #[cfg(feature = "wgpu")]
        {
            let devs = vec![WgpuDevice::DefaultDevice; num_devices];
            let ctx = MultiGpuContext::from_wgpu_devices(&devs)?;
            *out = Box::into_raw(Box::new(LsMgContext {
                inner: MgContextInner::Wgpu(ctx),
            }));
            Ok(())
        }
        #[cfg(not(feature = "wgpu"))]
        {
            Err(FfiError::invalid(
                "ls_mg_context_create_wgpu: library was built without the `wgpu` feature",
            ))
        }
    })
}

/// Create a multi-GPU context using the best compiled backend (CUDA if enabled, else WGPU) with
/// `num_devices` ranks (round-robin across available physical GPUs).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_context_create_auto(
    num_devices: usize,
    out_ctx: *mut *mut LsMgContext,
) -> LsStatus {
    ffi_exec(|| {
        let out = unsafe { mut_or_err(out_ctx, "out_ctx") }?;
        *out = core::ptr::null_mut();
        if num_devices == 0 {
            return Err(FfiError::invalid(
                "ls_mg_context_create_auto: num_devices must be >= 1",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let ngpus = cuda_device_count().unwrap_or(1).max(1);
            let ords: Vec<usize> = (0..num_devices).map(|i| i % ngpus).collect();
            let ctx = MultiGpuContext::from_cuda_ordinals(&ords)?;
            *out = Box::into_raw(Box::new(LsMgContext {
                inner: MgContextInner::Cuda(ctx),
            }));
            Ok(())
        }
        #[cfg(all(not(feature = "cuda"), feature = "wgpu"))]
        {
            let devs = vec![WgpuDevice::DefaultDevice; num_devices];
            let ctx = MultiGpuContext::from_wgpu_devices(&devs)?;
            *out = Box::into_raw(Box::new(LsMgContext {
                inner: MgContextInner::Wgpu(ctx),
            }));
            Ok(())
        }
        #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
        Err(FfiError::invalid("no GPU backend compiled"))
    })
}

/// Number of GPU ranks in `ctx` (`0` if `ctx` is null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_context_num_devices(ctx: *const LsMgContext) -> usize {
    let Ok(ctx) = (unsafe { ref_or_err(ctx, "ctx") }) else {
        return 0;
    };
    match &ctx.inner {
        #[cfg(feature = "cuda")]
        MgContextInner::Cuda(c) => c.num_devices(),
        #[cfg(feature = "wgpu")]
        MgContextInner::Wgpu(c) => c.num_devices(),
    }
}

/// Returns `1` if CUDA NVLink/PCIe P2P is active on `ctx`, else `0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_context_cuda_p2p_enabled(ctx: *const LsMgContext) -> c_int {
    let Ok(ctx) = (unsafe { ref_or_err(ctx, "ctx") }) else {
        return 0;
    };
    let enabled = match &ctx.inner {
        #[cfg(feature = "cuda")]
        MgContextInner::Cuda(c) => c.cuda_p2p_enabled(),
        #[cfg(feature = "wgpu")]
        MgContextInner::Wgpu(c) => c.cuda_p2p_enabled(),
    };
    i32::from(enabled)
}

/// Destroy a multi-GPU context handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_context_destroy(ctx: *mut LsMgContext) {
    if !ctx.is_null() {
        unsafe { drop(Box::from_raw(ctx)) };
    }
}

// ============================================================================
// Typed Helper Slices
// ============================================================================

unsafe fn slice_from_void<'a, T>(ptr: *const c_void, len: usize, name: &str) -> FfiResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(FfiError::invalid(format!("null pointer for `{name}`")));
    }
    Ok(unsafe { core::slice::from_raw_parts(ptr.cast::<T>(), len) })
}

unsafe fn slice_from_void_mut<'a, T>(
    ptr: *mut c_void,
    len: usize,
    name: &str,
) -> FfiResult<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(FfiError::invalid(format!("null pointer for `{name}`")));
    }
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr.cast::<T>(), len) })
}

// ============================================================================
// Multi-GPU Sparse Cholesky (`ls_mg_sparse_cholesky_*`)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_cholesky_analyze(
    mg_ctx: *const LsMgContext,
    dtype: LsDtype,
    n: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    ordering: LsOrdering,
    out_solver: *mut *mut LsMgSparseCholesky,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let out = unsafe { mut_or_err(out_solver, "out_solver") }?;
        *out = core::ptr::null_mut();
        let ord: Ordering = parse_ordering(ordering)?;
        if row_ptr.is_null() {
            return Err(FfiError::invalid("null row_ptr"));
        }
        let rp = unsafe { core::slice::from_raw_parts(row_ptr, n + 1) };
        let nnz = *rp.last().unwrap_or(&0) as usize;
        let ci = if nnz == 0 {
            &[]
        } else {
            if col_idx.is_null() {
                return Err(FfiError::invalid("null col_idx"));
            }
            unsafe { core::slice::from_raw_parts(col_idx, nnz) }
        };

        let inner = match (&mg.inner, dtype) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F32) => {
                MgCholInner::CudaF32(MultiGpuSparseCholesky::analyze(c, n, rp, ci, ord)?)
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F64) => {
                MgCholInner::CudaF64(MultiGpuSparseCholesky::analyze(c, n, rp, ci, ord)?)
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F32) => {
                MgCholInner::WgpuF32(MultiGpuSparseCholesky::analyze(c, n, rp, ci, ord)?)
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F64) => {
                MgCholInner::WgpuF64(MultiGpuSparseCholesky::analyze(c, n, rp, ci, ord)?)
            }
            _ => return Err(FfiError::invalid(format!("invalid dtype {dtype}"))),
        };
        *out = Box::into_raw(Box::new(LsMgSparseCholesky { inner }));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_cholesky_factorize(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseCholesky,
    nnz: usize,
    values: *const c_void,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let s = unsafe { mut_or_err(solver, "solver") }?;
        match (&mg.inner, &mut s.inner) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgCholInner::CudaF32(sol)) => {
                let v = unsafe { slice_from_void::<f32>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgCholInner::CudaF64(sol)) => {
                let v = unsafe { slice_from_void::<f64>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgCholInner::WgpuF32(sol)) => {
                let v = unsafe { slice_from_void::<f32>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgCholInner::WgpuF64(sol)) => {
                let v = unsafe { slice_from_void::<f64>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[allow(unreachable_patterns)]
            _ => return Err(FfiError::invalid("context/solver backend mismatch")),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_cholesky_solve(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseCholesky,
    b: *const c_void,
    x: *mut c_void,
) -> LsStatus {
    unsafe { ls_mg_sparse_cholesky_solve_mat(mg_ctx, solver, 1, b, x) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_cholesky_solve_mat(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseCholesky,
    nrhs: usize,
    b: *const c_void,
    x: *mut c_void,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let s = unsafe { mut_or_err(solver, "solver") }?;
        match (&mg.inner, &mut s.inner) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgCholInner::CudaF32(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f32>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f32>(x, len, "x") }?;
                let res = sol.solve_mat(c, nrhs, bv)?;
                xv.copy_from_slice(&res);
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgCholInner::CudaF64(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f64>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f64>(x, len, "x") }?;
                let res = sol.solve_mat(c, nrhs, bv)?;
                xv.copy_from_slice(&res);
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgCholInner::WgpuF32(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f32>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f32>(x, len, "x") }?;
                let res = sol.solve_mat(c, nrhs, bv)?;
                xv.copy_from_slice(&res);
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgCholInner::WgpuF64(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f64>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f64>(x, len, "x") }?;
                let res = sol.solve_mat(c, nrhs, bv)?;
                xv.copy_from_slice(&res);
            }
            #[allow(unreachable_patterns)]
            _ => return Err(FfiError::invalid("context/solver backend mismatch")),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_cholesky_separator_size(
    solver: *const LsMgSparseCholesky,
) -> usize {
    let Ok(s) = (unsafe { ref_or_err(solver, "solver") }) else {
        return 0;
    };
    match &s.inner {
        #[cfg(feature = "cuda")]
        MgCholInner::CudaF32(sol) => sol.separator_size(),
        #[cfg(feature = "cuda")]
        MgCholInner::CudaF64(sol) => sol.separator_size(),
        #[cfg(feature = "wgpu")]
        MgCholInner::WgpuF32(sol) => sol.separator_size(),
        #[cfg(feature = "wgpu")]
        MgCholInner::WgpuF64(sol) => sol.separator_size(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_cholesky_destroy(solver: *mut LsMgSparseCholesky) {
    if !solver.is_null() {
        unsafe { drop(Box::from_raw(solver)) };
    }
}

// ============================================================================
// Multi-GPU Sparse LDL^T (`ls_mg_sparse_ldlt_*`)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_ldlt_analyze(
    mg_ctx: *const LsMgContext,
    dtype: LsDtype,
    n: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    ordering: LsOrdering,
    config: *const LsLdltConfig,
    out_solver: *mut *mut LsMgSparseLdlt,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let out = unsafe { mut_or_err(out_solver, "out_solver") }?;
        *out = core::ptr::null_mut();
        let ord = parse_ordering(ordering)?;
        let cfg: LdltConfig = if config.is_null() {
            LdltConfig::default()
        } else {
            unsafe { *config }.into()
        };
        if row_ptr.is_null() {
            return Err(FfiError::invalid("null row_ptr"));
        }
        let rp = unsafe { core::slice::from_raw_parts(row_ptr, n + 1) };
        let nnz = *rp.last().unwrap_or(&0) as usize;
        let ci = if nnz == 0 {
            &[]
        } else {
            if col_idx.is_null() {
                return Err(FfiError::invalid("null col_idx"));
            }
            unsafe { core::slice::from_raw_parts(col_idx, nnz) }
        };

        let inner = match (&mg.inner, dtype) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F32) => {
                MgLdltInner::CudaF32(MultiGpuSparseLdlt::analyze(c, n, rp, ci, ord, cfg)?)
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F64) => {
                MgLdltInner::CudaF64(MultiGpuSparseLdlt::analyze(c, n, rp, ci, ord, cfg)?)
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F32) => {
                MgLdltInner::WgpuF32(MultiGpuSparseLdlt::analyze(c, n, rp, ci, ord, cfg)?)
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F64) => {
                MgLdltInner::WgpuF64(MultiGpuSparseLdlt::analyze(c, n, rp, ci, ord, cfg)?)
            }
            _ => return Err(FfiError::invalid(format!("invalid dtype {dtype}"))),
        };
        *out = Box::into_raw(Box::new(LsMgSparseLdlt { inner }));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_ldlt_factorize(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseLdlt,
    nnz: usize,
    values: *const c_void,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let s = unsafe { mut_or_err(solver, "solver") }?;
        match (&mg.inner, &mut s.inner) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgLdltInner::CudaF32(sol)) => {
                let v = unsafe { slice_from_void::<f32>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgLdltInner::CudaF64(sol)) => {
                let v = unsafe { slice_from_void::<f64>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgLdltInner::WgpuF32(sol)) => {
                let v = unsafe { slice_from_void::<f32>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgLdltInner::WgpuF64(sol)) => {
                let v = unsafe { slice_from_void::<f64>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[allow(unreachable_patterns)]
            _ => return Err(FfiError::invalid("context/solver backend mismatch")),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_ldlt_solve_mat(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseLdlt,
    nrhs: usize,
    b: *const c_void,
    x: *mut c_void,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let s = unsafe { mut_or_err(solver, "solver") }?;
        match (&mg.inner, &mut s.inner) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgLdltInner::CudaF32(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f32>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f32>(x, len, "x") }?;
                xv.copy_from_slice(&sol.solve_mat(c, nrhs, bv)?);
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgLdltInner::CudaF64(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f64>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f64>(x, len, "x") }?;
                xv.copy_from_slice(&sol.solve_mat(c, nrhs, bv)?);
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgLdltInner::WgpuF32(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f32>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f32>(x, len, "x") }?;
                xv.copy_from_slice(&sol.solve_mat(c, nrhs, bv)?);
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgLdltInner::WgpuF64(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f64>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f64>(x, len, "x") }?;
                xv.copy_from_slice(&sol.solve_mat(c, nrhs, bv)?);
            }
            #[allow(unreachable_patterns)]
            _ => return Err(FfiError::invalid("context/solver backend mismatch")),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_ldlt_solve(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseLdlt,
    b: *const c_void,
    x: *mut c_void,
) -> LsStatus {
    unsafe { ls_mg_sparse_ldlt_solve_mat(mg_ctx, solver, 1, b, x) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_ldlt_inertia(
    solver: *const LsMgSparseLdlt,
    out_inertia: *mut LsInertia,
) -> LsStatus {
    ffi_exec(|| {
        let s = unsafe { ref_or_err(solver, "solver") }?;
        let out = unsafe { mut_or_err(out_inertia, "out_inertia") }?;
        let inertia = match &s.inner {
            #[cfg(feature = "cuda")]
            MgLdltInner::CudaF32(sol) => sol.inertia(),
            #[cfg(feature = "cuda")]
            MgLdltInner::CudaF64(sol) => sol.inertia(),
            #[cfg(feature = "wgpu")]
            MgLdltInner::WgpuF32(sol) => sol.inertia(),
            #[cfg(feature = "wgpu")]
            MgLdltInner::WgpuF64(sol) => sol.inertia(),
        };
        *out = inertia.into();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_ldlt_destroy(solver: *mut LsMgSparseLdlt) {
    if !solver.is_null() {
        unsafe { drop(Box::from_raw(solver)) };
    }
}

// ============================================================================
// Multi-GPU Sparse LU (`ls_mg_sparse_lu_*`)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_lu_analyze(
    mg_ctx: *const LsMgContext,
    dtype: LsDtype,
    n: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    config: *const LsSparseLuConfig,
    out_solver: *mut *mut LsMgSparseLu,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let out = unsafe { mut_or_err(out_solver, "out_solver") }?;
        *out = core::ptr::null_mut();
        let cfg: SparseLuConfig = if config.is_null() {
            SparseLuConfig::default()
        } else {
            SparseLuConfig::try_from(unsafe { *config })?
        };
        let ord = cfg.ordering.clone();
        if row_ptr.is_null() {
            return Err(FfiError::invalid("null row_ptr"));
        }
        let rp = unsafe { core::slice::from_raw_parts(row_ptr, n + 1) };
        let nnz = *rp.last().unwrap_or(&0) as usize;
        let ci = if nnz == 0 {
            &[]
        } else {
            if col_idx.is_null() {
                return Err(FfiError::invalid("null col_idx"));
            }
            unsafe { core::slice::from_raw_parts(col_idx, nnz) }
        };

        let inner = match (&mg.inner, dtype) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F32) => {
                MgLuInner::CudaF32(MultiGpuSparseLu::analyze(c, n, rp, ci, ord, cfg)?)
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F64) => {
                MgLuInner::CudaF64(MultiGpuSparseLu::analyze(c, n, rp, ci, ord, cfg)?)
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F32) => {
                MgLuInner::WgpuF32(MultiGpuSparseLu::analyze(c, n, rp, ci, ord, cfg)?)
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F64) => {
                MgLuInner::WgpuF64(MultiGpuSparseLu::analyze(c, n, rp, ci, ord, cfg)?)
            }
            _ => return Err(FfiError::invalid(format!("invalid dtype {dtype}"))),
        };
        *out = Box::into_raw(Box::new(LsMgSparseLu { inner }));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_lu_factorize(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseLu,
    nnz: usize,
    values: *const c_void,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let s = unsafe { mut_or_err(solver, "solver") }?;
        match (&mg.inner, &mut s.inner) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgLuInner::CudaF32(sol)) => {
                let v = unsafe { slice_from_void::<f32>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgLuInner::CudaF64(sol)) => {
                let v = unsafe { slice_from_void::<f64>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgLuInner::WgpuF32(sol)) => {
                let v = unsafe { slice_from_void::<f32>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgLuInner::WgpuF64(sol)) => {
                let v = unsafe { slice_from_void::<f64>(values, nnz, "values") }?;
                sol.factorize(c, v)?;
            }
            #[allow(unreachable_patterns)]
            _ => return Err(FfiError::invalid("context/solver backend mismatch")),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_lu_solve_mat_op(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseLu,
    trans: LsTranspose,
    nrhs: usize,
    b: *const c_void,
    x: *mut c_void,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        let s = unsafe { mut_or_err(solver, "solver") }?;
        let tr: Transpose = parse_transpose(trans)?;
        match (&mg.inner, &mut s.inner) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgLuInner::CudaF32(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f32>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f32>(x, len, "x") }?;
                xv.copy_from_slice(&sol.solve_mat_op(c, tr, nrhs, bv)?);
            }
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), MgLuInner::CudaF64(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f64>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f64>(x, len, "x") }?;
                xv.copy_from_slice(&sol.solve_mat_op(c, tr, nrhs, bv)?);
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgLuInner::WgpuF32(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f32>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f32>(x, len, "x") }?;
                xv.copy_from_slice(&sol.solve_mat_op(c, tr, nrhs, bv)?);
            }
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), MgLuInner::WgpuF64(sol)) => {
                let len = sol.dim() * nrhs;
                let bv = unsafe { slice_from_void::<f64>(b, len, "b") }?;
                let xv = unsafe { slice_from_void_mut::<f64>(x, len, "x") }?;
                xv.copy_from_slice(&sol.solve_mat_op(c, tr, nrhs, bv)?);
            }
            #[allow(unreachable_patterns)]
            _ => return Err(FfiError::invalid("context/solver backend mismatch")),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_lu_solve(
    mg_ctx: *const LsMgContext,
    solver: *mut LsMgSparseLu,
    b: *const c_void,
    x: *mut c_void,
) -> LsStatus {
    unsafe { ls_mg_sparse_lu_solve_mat_op(mg_ctx, solver, 0, 1, b, x) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_sparse_lu_destroy(solver: *mut LsMgSparseLu) {
    if !solver.is_null() {
        unsafe { drop(Box::from_raw(solver)) };
    }
}

// ============================================================================
// Multi-GPU Distributed SpMV / SpMM / Krylov (`ls_mg_csr_*`, `ls_mg_*_solve`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn mg_spmv_typed<R: Backend, F: Scalar>(
    mg: &MultiGpuContext<R>,
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    alpha: F,
    x: &[F],
    beta: F,
    y: &mut [F],
) -> FfiResult<()> {
    let p = mg.num_devices();
    let mut outs = mg.run_spmd(|rank, client, comm| {
        let part = RowPartition::uniform(n, rank, p)?;
        let a_d = DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, rp, ci, vals)?;
        let x_d = DistributedVec::from_global_host(client, part.clone(), x)?;
        let mut y_d = DistributedVec::from_global_host(client, part, y)?;
        dist_csr_spmv(client, comm, alpha, &a_d, &x_d, beta, &mut y_d)?;
        y_d.gather_global(client, comm)
    })?;
    y.copy_from_slice(&outs.swap_remove(0));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mg_spmm_typed<R: Backend, F: Scalar>(
    mg: &MultiGpuContext<R>,
    n: usize,
    nrhs: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    alpha: F,
    b: &[F],
    beta: F,
    c: &mut [F],
) -> FfiResult<()> {
    let p = mg.num_devices();
    let mut outs = mg.run_spmd(|rank, client, comm| {
        let part = RowPartition::uniform(n, rank, p)?;
        let a_d = DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, rp, ci, vals)?;
        let b_d = DistributedDenseMatrix::from_global_col_major(client, part.clone(), nrhs, b)?;
        let mut c_d = DistributedDenseMatrix::from_global_col_major(client, part, nrhs, c)?;
        dist_csr_spmm(client, comm, alpha, &a_d, &b_d, beta, &mut c_d)?;
        c_d.gather_global_col_major(client, comm)
    })?;
    c.copy_from_slice(&outs.swap_remove(0));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mg_krylov_typed<R: Backend, F: Scalar>(
    mg: &MultiGpuContext<R>,
    method: u8, // 0 = PCG, 1 = GMRES, 2 = BiCGSTAB
    precond_kind: LsDistPrecond,
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    b: &[F],
    x: &mut [F],
    iter_cfg: IterativeConfig,
    gmres_cfg: GmresConfig,
) -> FfiResult<SolveReport> {
    let p = mg.num_devices();
    let mut outs = mg.run_spmd(|rank, client, comm| {
        let part = RowPartition::uniform(n, rank, p)?;
        let a_d = DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, rp, ci, vals)?;
        let b_d = DistributedVec::from_global_host(client, part.clone(), b)?;
        let mut x_d = DistributedVec::from_global_host(client, part, x)?;

        let report = match precond_kind {
            LS_DIST_PRECOND_IDENTITY => match method {
                0 => dist_pcg_solve(
                    client,
                    comm,
                    &a_d,
                    &DistIdentityPreconditioner,
                    &b_d,
                    &mut x_d,
                    iter_cfg,
                )?,
                1 => dist_gmres_solve(
                    client,
                    comm,
                    &a_d,
                    &DistIdentityPreconditioner,
                    &b_d,
                    &mut x_d,
                    gmres_cfg,
                )?,
                _ => dist_bicgstab_solve(
                    client,
                    comm,
                    &a_d,
                    &DistIdentityPreconditioner,
                    &b_d,
                    &mut x_d,
                    iter_cfg,
                )?,
            },
            LS_DIST_PRECOND_JACOBI => {
                let m = DistJacobiPreconditioner::from_distributed_csr(client, &a_d)?;
                match method {
                    0 => dist_pcg_solve(client, comm, &a_d, &m, &b_d, &mut x_d, iter_cfg)?,
                    1 => dist_gmres_solve(client, comm, &a_d, &m, &b_d, &mut x_d, gmres_cfg)?,
                    _ => dist_bicgstab_solve(client, comm, &a_d, &m, &b_d, &mut x_d, iter_cfg)?,
                }
            }
            LS_DIST_PRECOND_BLOCK_JACOBI_IC0
            | LS_DIST_PRECOND_BLOCK_JACOBI_ILU0
            | LS_DIST_PRECOND_BLOCK_JACOBI_CHOLESKY
            | LS_DIST_PRECOND_BLOCK_JACOBI_LU => {
                let mode = match precond_kind {
                    LS_DIST_PRECOND_BLOCK_JACOBI_IC0 => BlockJacobiLocalSolver::Ic0,
                    LS_DIST_PRECOND_BLOCK_JACOBI_ILU0 => BlockJacobiLocalSolver::Ilu0,
                    LS_DIST_PRECOND_BLOCK_JACOBI_CHOLESKY => BlockJacobiLocalSolver::Cholesky,
                    _ => BlockJacobiLocalSolver::Lu,
                };
                let m = DistBlockJacobiPreconditioner::from_distributed_csr(client, &a_d, mode)?;
                match method {
                    0 => dist_pcg_solve(client, comm, &a_d, &m, &b_d, &mut x_d, iter_cfg)?,
                    1 => dist_gmres_solve(client, comm, &a_d, &m, &b_d, &mut x_d, gmres_cfg)?,
                    _ => dist_bicgstab_solve(client, comm, &a_d, &m, &b_d, &mut x_d, iter_cfg)?,
                }
            }
            LS_DIST_PRECOND_RAS => {
                let m = DistRasPreconditioner::from_distributed_csr(client, comm, &a_d)?;
                match method {
                    0 => dist_pcg_solve(client, comm, &a_d, &m, &b_d, &mut x_d, iter_cfg)?,
                    1 => dist_gmres_solve(client, comm, &a_d, &m, &b_d, &mut x_d, gmres_cfg)?,
                    _ => dist_bicgstab_solve(client, comm, &a_d, &m, &b_d, &mut x_d, iter_cfg)?,
                }
            }
            other => {
                return Err(libresparse_core::LibreSparseError::InvalidConfig(format!(
                    "invalid ls_dist_precond_t value: {other}"
                )));
            }
        };
        let sol = x_d.gather_global(client, comm)?;
        Ok((report, sol))
    })?;
    let (report, sol) = outs.swap_remove(0);
    x.copy_from_slice(&sol);
    Ok(report)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_csr_spmv(
    mg_ctx: *const LsMgContext,
    dtype: LsDtype,
    n: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    values: *const c_void,
    alpha: f64,
    x: *const c_void,
    beta: f64,
    y: *mut c_void,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        if row_ptr.is_null() {
            return Err(FfiError::invalid("null row_ptr"));
        }
        let rp = unsafe { core::slice::from_raw_parts(row_ptr, n + 1) };
        let nnz = *rp.last().unwrap_or(&0) as usize;
        let ci = if nnz == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(col_idx, nnz) }
        };
        match (&mg.inner, dtype) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F32) => mg_spmv_typed(
                c,
                n,
                rp,
                ci,
                unsafe { slice_from_void::<f32>(values, nnz, "values") }?,
                alpha as f32,
                unsafe { slice_from_void::<f32>(x, n, "x") }?,
                beta as f32,
                unsafe { slice_from_void_mut::<f32>(y, n, "y") }?,
            ),
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F64) => mg_spmv_typed(
                c,
                n,
                rp,
                ci,
                unsafe { slice_from_void::<f64>(values, nnz, "values") }?,
                alpha,
                unsafe { slice_from_void::<f64>(x, n, "x") }?,
                beta,
                unsafe { slice_from_void_mut::<f64>(y, n, "y") }?,
            ),
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F32) => mg_spmv_typed(
                c,
                n,
                rp,
                ci,
                unsafe { slice_from_void::<f32>(values, nnz, "values") }?,
                alpha as f32,
                unsafe { slice_from_void::<f32>(x, n, "x") }?,
                beta as f32,
                unsafe { slice_from_void_mut::<f32>(y, n, "y") }?,
            ),
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F64) => mg_spmv_typed(
                c,
                n,
                rp,
                ci,
                unsafe { slice_from_void::<f64>(values, nnz, "values") }?,
                alpha,
                unsafe { slice_from_void::<f64>(x, n, "x") }?,
                beta,
                unsafe { slice_from_void_mut::<f64>(y, n, "y") }?,
            ),
            _ => Err(FfiError::invalid(format!("invalid dtype {dtype}"))),
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_csr_spmm(
    mg_ctx: *const LsMgContext,
    dtype: LsDtype,
    n: usize,
    nrhs: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    values: *const c_void,
    alpha: f64,
    b: *const c_void,
    beta: f64,
    c_out: *mut c_void,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        if row_ptr.is_null() {
            return Err(FfiError::invalid("null row_ptr"));
        }
        let rp = unsafe { core::slice::from_raw_parts(row_ptr, n + 1) };
        let nnz = *rp.last().unwrap_or(&0) as usize;
        let ci = if nnz == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(col_idx, nnz) }
        };
        match (&mg.inner, dtype) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F32) => mg_spmm_typed(
                c,
                n,
                nrhs,
                rp,
                ci,
                unsafe { slice_from_void::<f32>(values, nnz, "values") }?,
                alpha as f32,
                unsafe { slice_from_void::<f32>(b, n * nrhs, "b") }?,
                beta as f32,
                unsafe { slice_from_void_mut::<f32>(c_out, n * nrhs, "c") }?,
            ),
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F64) => mg_spmm_typed(
                c,
                n,
                nrhs,
                rp,
                ci,
                unsafe { slice_from_void::<f64>(values, nnz, "values") }?,
                alpha,
                unsafe { slice_from_void::<f64>(b, n * nrhs, "b") }?,
                beta,
                unsafe { slice_from_void_mut::<f64>(c_out, n * nrhs, "c") }?,
            ),
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F32) => mg_spmm_typed(
                c,
                n,
                nrhs,
                rp,
                ci,
                unsafe { slice_from_void::<f32>(values, nnz, "values") }?,
                alpha as f32,
                unsafe { slice_from_void::<f32>(b, n * nrhs, "b") }?,
                beta as f32,
                unsafe { slice_from_void_mut::<f32>(c_out, n * nrhs, "c") }?,
            ),
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F64) => mg_spmm_typed(
                c,
                n,
                nrhs,
                rp,
                ci,
                unsafe { slice_from_void::<f64>(values, nnz, "values") }?,
                alpha,
                unsafe { slice_from_void::<f64>(b, n * nrhs, "b") }?,
                beta,
                unsafe { slice_from_void_mut::<f64>(c_out, n * nrhs, "c") }?,
            ),
            _ => Err(FfiError::invalid(format!("invalid dtype {dtype}"))),
        }
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn ls_mg_krylov_common(
    mg_ctx: *const LsMgContext,
    method: u8,
    dtype: LsDtype,
    precond_kind: LsDistPrecond,
    n: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    values: *const c_void,
    b: *const c_void,
    x: *mut c_void,
    iter_cfg: IterativeConfig,
    gmres_cfg: GmresConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    ffi_exec(|| {
        let mg = unsafe { ref_or_err(mg_ctx, "mg_ctx") }?;
        if row_ptr.is_null() {
            return Err(FfiError::invalid("null row_ptr"));
        }
        let rp = unsafe { core::slice::from_raw_parts(row_ptr, n + 1) };
        let nnz = *rp.last().unwrap_or(&0) as usize;
        let ci = if nnz == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(col_idx, nnz) }
        };
        let rep = match (&mg.inner, dtype) {
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F32) => mg_krylov_typed(
                c,
                method,
                precond_kind,
                n,
                rp,
                ci,
                unsafe { slice_from_void::<f32>(values, nnz, "values") }?,
                unsafe { slice_from_void::<f32>(b, n, "b") }?,
                unsafe { slice_from_void_mut::<f32>(x, n, "x") }?,
                iter_cfg,
                gmres_cfg,
            )?,
            #[cfg(feature = "cuda")]
            (MgContextInner::Cuda(c), LS_DTYPE_F64) => mg_krylov_typed(
                c,
                method,
                precond_kind,
                n,
                rp,
                ci,
                unsafe { slice_from_void::<f64>(values, nnz, "values") }?,
                unsafe { slice_from_void::<f64>(b, n, "b") }?,
                unsafe { slice_from_void_mut::<f64>(x, n, "x") }?,
                iter_cfg,
                gmres_cfg,
            )?,
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F32) => mg_krylov_typed(
                c,
                method,
                precond_kind,
                n,
                rp,
                ci,
                unsafe { slice_from_void::<f32>(values, nnz, "values") }?,
                unsafe { slice_from_void::<f32>(b, n, "b") }?,
                unsafe { slice_from_void_mut::<f32>(x, n, "x") }?,
                iter_cfg,
                gmres_cfg,
            )?,
            #[cfg(feature = "wgpu")]
            (MgContextInner::Wgpu(c), LS_DTYPE_F64) => mg_krylov_typed(
                c,
                method,
                precond_kind,
                n,
                rp,
                ci,
                unsafe { slice_from_void::<f64>(values, nnz, "values") }?,
                unsafe { slice_from_void::<f64>(b, n, "b") }?,
                unsafe { slice_from_void_mut::<f64>(x, n, "x") }?,
                iter_cfg,
                gmres_cfg,
            )?,
            _ => return Err(FfiError::invalid(format!("invalid dtype {dtype}"))),
        };
        if !out_report.is_null() {
            unsafe { *out_report = rep.into() };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_pcg_solve(
    mg_ctx: *const LsMgContext,
    dtype: LsDtype,
    precond_kind: LsDistPrecond,
    n: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    values: *const c_void,
    b: *const c_void,
    x: *mut c_void,
    config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    let cfg: IterativeConfig = if config.is_null() {
        IterativeConfig::default()
    } else {
        unsafe { *config }.into()
    };
    unsafe {
        ls_mg_krylov_common(
            mg_ctx,
            0,
            dtype,
            precond_kind,
            n,
            row_ptr,
            col_idx,
            values,
            b,
            x,
            cfg,
            GmresConfig::default(),
            out_report,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_gmres_solve(
    mg_ctx: *const LsMgContext,
    dtype: LsDtype,
    precond_kind: LsDistPrecond,
    n: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    values: *const c_void,
    b: *const c_void,
    x: *mut c_void,
    config: *const LsGmresConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    let cfg: GmresConfig = if config.is_null() {
        GmresConfig::default()
    } else {
        unsafe { *config }.into()
    };
    unsafe {
        ls_mg_krylov_common(
            mg_ctx,
            1,
            dtype,
            precond_kind,
            n,
            row_ptr,
            col_idx,
            values,
            b,
            x,
            IterativeConfig::default(),
            cfg,
            out_report,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ls_mg_bicgstab_solve(
    mg_ctx: *const LsMgContext,
    dtype: LsDtype,
    precond_kind: LsDistPrecond,
    n: usize,
    row_ptr: *const i32,
    col_idx: *const i32,
    values: *const c_void,
    b: *const c_void,
    x: *mut c_void,
    config: *const LsIterativeConfig,
    out_report: *mut LsSolveReport,
) -> LsStatus {
    let cfg: IterativeConfig = if config.is_null() {
        IterativeConfig::default()
    } else {
        unsafe { *config }.into()
    };
    unsafe {
        ls_mg_krylov_common(
            mg_ctx,
            2,
            dtype,
            precond_kind,
            n,
            row_ptr,
            col_idx,
            values,
            b,
            x,
            cfg,
            GmresConfig::default(),
            out_report,
        )
    }
}
