//! C-ABI enums, POD configuration/report structs, opaque runtime-dispatched handles, and traits.

use core::ffi::{c_int, c_void};

use libresparse_core::{
    Backend, BatchedDenseMatrix, BatchedLuPivots, BlockJacobiPreconditioner, ComputeClient,
    CsrMatrix, CsrTransposePair, DenseLu, DenseMatrix, DeviceVec, Diag, EigJob, GenEigType,
    GmresConfig, GpuContext, Ic0Preconditioner, IdentityPreconditioner, Ilu0Preconditioner,
    Inertia, IterativeConfig, JacobiPreconditioner, LdltConfig, LibreSparseError, Ordering,
    Preconditioner, RefinementConfig, RefinementReport, Result as CoreResult, Scalar, Side,
    SolveReport, SparseCholesky, SparseLdlt, SparseLu, SparseLuConfig, SparseQr, SvdJob,
    Transpose, Uplo,
};

#[cfg(feature = "cuda")]
pub use libresparse_core::CudaRuntime;
#[cfg(feature = "wgpu")]
pub use libresparse_core::WgpuRuntime;

use crate::error::{
    FfiError, FfiResult, LS_ERR_INVALID_ARG, LS_ERR_UNSUPPORTED_PRECISION, LS_OK, LsStatus,
};

// ============================================================================
// C-ABI Fixed-Width Enums (32-bit int ABI for cross-language stability)
// ============================================================================

pub type LsBackend = i32;
pub const LS_BACKEND_AUTO: LsBackend = 0;
pub const LS_BACKEND_CUDA: LsBackend = 1;
pub const LS_BACKEND_WGPU: LsBackend = 2;
pub const LS_BACKEND_WGPU_SPIRV: LsBackend = 3;

pub type LsDtype = i32;
pub const LS_DTYPE_F32: LsDtype = 0;
pub const LS_DTYPE_F64: LsDtype = 1;

pub type LsTranspose = i32;
pub const LS_NO_TRANS: LsTranspose = 0;
pub const LS_TRANS: LsTranspose = 1;

pub type LsUplo = i32;
pub const LS_LOWER: LsUplo = 0;
pub const LS_UPPER: LsUplo = 1;

pub type LsDiag = i32;
pub const LS_NON_UNIT: LsDiag = 0;
pub const LS_UNIT: LsDiag = 1;

pub type LsSide = i32;
pub const LS_LEFT: LsSide = 0;
pub const LS_RIGHT: LsSide = 1;

pub type LsOrdering = i32;
pub const LS_ORDERING_AMD: LsOrdering = 0;
pub const LS_ORDERING_NATURAL: LsOrdering = 1;
pub const LS_ORDERING_NESTED_DISSECTION: LsOrdering = 2;
pub const LS_ORDERING_COLAMD: LsOrdering = 3;
pub const LS_ORDERING_RCM: LsOrdering = 4;

pub type LsEigJob = i32;
pub const LS_EIG_VALUES_ONLY: LsEigJob = 0;
pub const LS_EIG_VALUES_AND_VECTORS: LsEigJob = 1;

pub type LsGenEigType = i32;
pub const LS_GEN_EIG_AX_LAMBDA_BX: LsGenEigType = 1;
pub const LS_GEN_EIG_ABX_LAMBDA_X: LsGenEigType = 2;
pub const LS_GEN_EIG_BAX_LAMBDA_X: LsGenEigType = 3;

pub type LsSvdJob = i32;
pub const LS_SVD_VALUES_ONLY: LsSvdJob = 0;
pub const LS_SVD_THIN_VECTORS: LsSvdJob = 1;

pub fn parse_transpose(v: LsTranspose) -> FfiResult<Transpose> {
    match v {
        LS_NO_TRANS => Ok(Transpose::NoTrans),
        LS_TRANS => Ok(Transpose::Trans),
        _ => Err(FfiError::invalid(format!("invalid ls_transpose_t value: {v}"))),
    }
}

pub fn parse_uplo(v: LsUplo) -> FfiResult<Uplo> {
    match v {
        LS_LOWER => Ok(Uplo::Lower),
        LS_UPPER => Ok(Uplo::Upper),
        _ => Err(FfiError::invalid(format!("invalid ls_uplo_t value: {v}"))),
    }
}

pub fn parse_diag(v: LsDiag) -> FfiResult<Diag> {
    match v {
        LS_NON_UNIT => Ok(Diag::NonUnit),
        LS_UNIT => Ok(Diag::Unit),
        _ => Err(FfiError::invalid(format!("invalid ls_diag_t value: {v}"))),
    }
}

pub fn parse_side(v: LsSide) -> FfiResult<Side> {
    match v {
        LS_LEFT => Ok(Side::Left),
        LS_RIGHT => Ok(Side::Right),
        _ => Err(FfiError::invalid(format!("invalid ls_side_t value: {v}"))),
    }
}

pub fn parse_ordering(v: LsOrdering) -> FfiResult<Ordering> {
    match v {
        LS_ORDERING_AMD => Ok(Ordering::Amd),
        LS_ORDERING_NATURAL => Ok(Ordering::Natural),
        LS_ORDERING_NESTED_DISSECTION => Ok(Ordering::NestedDissection),
        LS_ORDERING_COLAMD => Ok(Ordering::Colamd),
        LS_ORDERING_RCM => Ok(Ordering::Rcm),
        _ => Err(FfiError::invalid(format!("invalid ls_ordering_t value: {v}"))),
    }
}

pub fn parse_eig_job(v: LsEigJob) -> FfiResult<EigJob> {
    match v {
        LS_EIG_VALUES_ONLY => Ok(EigJob::ValuesOnly),
        LS_EIG_VALUES_AND_VECTORS => Ok(EigJob::ValuesAndVectors),
        _ => Err(FfiError::invalid(format!("invalid ls_eig_job_t value: {v}"))),
    }
}

pub fn parse_gen_eig_type(v: LsGenEigType) -> FfiResult<GenEigType> {
    match v {
        LS_GEN_EIG_AX_LAMBDA_BX => Ok(GenEigType::AxEqLambdaBx),
        LS_GEN_EIG_ABX_LAMBDA_X => Ok(GenEigType::AbxEqLambdaX),
        LS_GEN_EIG_BAX_LAMBDA_X => Ok(GenEigType::BaxEqLambdaX),
        _ => Err(FfiError::invalid(format!("invalid ls_gen_eig_type_t value: {v}"))),
    }
}

pub fn parse_svd_job(v: LsSvdJob) -> FfiResult<SvdJob> {
    match v {
        LS_SVD_VALUES_ONLY => Ok(SvdJob::ValuesOnly),
        LS_SVD_THIN_VECTORS => Ok(SvdJob::Thin),
        _ => Err(FfiError::invalid(format!("invalid ls_svd_job_t value: {v}"))),
    }
}

pub fn parse_dtype(v: LsDtype) -> FfiResult<LsDtype> {
    match v {
        LS_DTYPE_F32 | LS_DTYPE_F64 => Ok(v),
        _ => Err(FfiError::invalid(format!("invalid ls_dtype_t value: {v}"))),
    }
}

// ============================================================================
// Scalar Helper Trait (f64 <-> F)
// ============================================================================

pub trait FfiScalar: Scalar {
    fn from_f64_val(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
}

impl FfiScalar for f32 {
    #[inline]
    fn from_f64_val(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn to_f64_val(self) -> f64 {
        self as f64
    }
}

impl FfiScalar for f64 {
    #[inline]
    fn from_f64_val(v: f64) -> Self {
        v
    }
    #[inline]
    fn to_f64_val(self) -> f64 {
        self
    }
}

// ============================================================================
// C-ABI POD Config & Report Structs
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsIterativeConfig {
    pub max_iters: usize,
    pub rtol: f64,
    pub atol: f64,
    pub check_interval: usize,
}

impl From<LsIterativeConfig> for IterativeConfig {
    fn from(c: LsIterativeConfig) -> Self {
        Self {
            max_iters: c.max_iters,
            rtol: c.rtol,
            atol: c.atol,
            check_interval: c.check_interval,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_iterative_config_default() -> LsIterativeConfig {
    let d = IterativeConfig::default();
    LsIterativeConfig {
        max_iters: d.max_iters,
        rtol: d.rtol,
        atol: d.atol,
        check_interval: d.check_interval,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsGmresConfig {
    pub max_iters: usize,
    pub restart: usize,
    pub rtol: f64,
    pub atol: f64,
    pub reorthogonalize: c_int,
}

impl From<LsGmresConfig> for GmresConfig {
    fn from(c: LsGmresConfig) -> Self {
        Self {
            max_iters: c.max_iters,
            restart: c.restart,
            rtol: c.rtol,
            atol: c.atol,
            reorthogonalize: c.reorthogonalize != 0,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_gmres_config_default() -> LsGmresConfig {
    let d = GmresConfig::default();
    LsGmresConfig {
        max_iters: d.max_iters,
        restart: d.restart,
        rtol: d.rtol,
        atol: d.atol,
        reorthogonalize: i32::from(d.reorthogonalize),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsSolveReport {
    pub iterations: usize,
    pub residual_norm: f64,
    pub relative_residual: f64,
    pub converged: c_int,
}

impl From<SolveReport> for LsSolveReport {
    fn from(r: SolveReport) -> Self {
        Self {
            iterations: r.iterations,
            residual_norm: r.residual_norm,
            relative_residual: r.relative_residual,
            converged: i32::from(r.converged),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsRefinementConfig {
    pub max_iters: usize,
    pub rtol: f64,
    pub atol: f64,
}

impl From<LsRefinementConfig> for RefinementConfig {
    fn from(c: LsRefinementConfig) -> Self {
        Self {
            max_iters: c.max_iters,
            rtol: c.rtol,
            atol: c.atol,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_refinement_config_default() -> LsRefinementConfig {
    let d = RefinementConfig::default();
    LsRefinementConfig {
        max_iters: d.max_iters,
        rtol: d.rtol,
        atol: d.atol,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsRefinementReport {
    pub iterations: usize,
    pub residual_norm: f64,
    pub relative_residual: f64,
    pub converged: c_int,
}

impl From<RefinementReport> for LsRefinementReport {
    fn from(r: RefinementReport) -> Self {
        Self {
            iterations: r.iterations,
            residual_norm: r.residual_norm,
            relative_residual: r.relative_residual,
            converged: i32::from(r.converged),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsLdltConfig {
    pub pivot_threshold: f64,
    pub static_reg: f64,
}

impl From<LsLdltConfig> for LdltConfig {
    fn from(c: LsLdltConfig) -> Self {
        Self {
            pivot_threshold: c.pivot_threshold,
            static_reg: c.static_reg,
            ..Default::default()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_ldlt_config_default() -> LsLdltConfig {
    let d = LdltConfig::default();
    LsLdltConfig {
        pivot_threshold: d.pivot_threshold,
        static_reg: d.static_reg,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsInertia {
    pub positive: usize,
    pub negative: usize,
    pub zero: usize,
}

impl From<Inertia> for LsInertia {
    fn from(i: Inertia) -> Self {
        Self {
            positive: i.positive,
            negative: i.negative,
            zero: i.zero,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsSparseLuConfig {
    pub ordering: LsOrdering,
    pub use_matching: c_int,
    pub pivot_perturbation: f64,
}

impl TryFrom<LsSparseLuConfig> for SparseLuConfig {
    type Error = FfiError;
    fn try_from(c: LsSparseLuConfig) -> FfiResult<Self> {
        Ok(Self {
            ordering: parse_ordering(c.ordering)?,
            use_matching: c.use_matching != 0,
            pivot_perturbation: c.pivot_perturbation,
            ..Default::default()
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_sparse_lu_config_default() -> LsSparseLuConfig {
    let d = SparseLuConfig::default();
    let ordering = match d.ordering {
        Ordering::Amd => LS_ORDERING_AMD,
        Ordering::Natural => LS_ORDERING_NATURAL,
        Ordering::NestedDissection => LS_ORDERING_NESTED_DISSECTION,
        Ordering::Colamd => LS_ORDERING_COLAMD,
        Ordering::Rcm => LS_ORDERING_RCM,
        _ => LS_ORDERING_COLAMD,
    };
    LsSparseLuConfig {
        ordering,
        use_matching: i32::from(d.use_matching),
        pivot_perturbation: d.pivot_perturbation,
    }
}

/// C function pointer for custom matrix-free linear operators (`y <- A * x`) and preconditioners
/// (`z <- M^{-1} * r`). Must return `LS_OK` (`0`) on success.
pub type LsApplyFn = extern "C" fn(
    ctx: *const LsContext,
    x: *const LsVec,
    y: *mut LsVec,
    user_data: *mut c_void,
) -> LsStatus;

// ============================================================================
// Generic Handle Extraction Traits (`TypedRef<R, F>` & `BackendRef<R>`)
// ============================================================================

pub trait TypedRef<R: Backend, F: Scalar>: Sized {
    type Target;
    fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target>;
    fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target>;
    fn from_typed(val: Self::Target) -> Self;
}

pub trait BackendRef<R: Backend>: Sized {
    type Target;
    fn borrow_backend(&self, ctx_name: &str) -> FfiResult<&Self::Target>;
    fn from_backend(val: Self::Target) -> Self;
}

pub trait ContextBuild<R: Backend> {
    fn make_context(client: &ComputeClient<R>) -> LsContext;
}

pub trait VecBorrowWrap<R: Backend, F: Scalar> {
    fn wrap_const(v: &DeviceVec<R, F>) -> LsVec;
    fn wrap_mut(v: &mut DeviceVec<R, F>) -> LsVec;
}

// ============================================================================
// Opaque Context Handle (`LsContext`)
// ============================================================================

pub enum ContextInner {
    #[cfg(feature = "cuda")]
    Cuda(GpuContext<CudaRuntime>),
    #[cfg(feature = "wgpu")]
    Wgpu(GpuContext<WgpuRuntime>),
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    _None,
}

/// Opaque GPU execution context handle (`ls_context_t`).
pub struct LsContext {
    pub(crate) inner: ContextInner,
    pub(crate) backend: LsBackend,
    pub(crate) supports_f64: bool,
}

impl LsContext {
    pub fn check_dtype(&self, dtype: LsDtype) -> FfiResult<LsDtype> {
        let dt = parse_dtype(dtype)?;
        if dt == LS_DTYPE_F64 && !self.supports_f64 {
            return Err(FfiError::new(
                LS_ERR_UNSUPPORTED_PRECISION,
                "f64 precision is not supported on this backend (compile with `cuda` or `wgpu-spirv`)",
            ));
        }
        Ok(dt)
    }
}

#[cfg(feature = "cuda")]
impl ContextBuild<CudaRuntime> for LsContext {
    fn make_context(client: &ComputeClient<CudaRuntime>) -> LsContext {
        LsContext {
            inner: ContextInner::Cuda(GpuContext::from_client(client.clone())),
            backend: LS_BACKEND_CUDA,
            supports_f64: true,
        }
    }
}

#[cfg(feature = "wgpu")]
impl ContextBuild<WgpuRuntime> for LsContext {
    fn make_context(client: &ComputeClient<WgpuRuntime>) -> LsContext {
        let supports_f64 = cfg!(feature = "wgpu-spirv");
        LsContext {
            inner: ContextInner::Wgpu(GpuContext::from_client(client.clone())),
            backend: if supports_f64 {
                LS_BACKEND_WGPU_SPIRV
            } else {
                LS_BACKEND_WGPU
            },
            supports_f64,
        }
    }
}

// ============================================================================
// Scoped / Owned Device Vector Handle (`LsVec`)
// ============================================================================

pub enum VecStorage<R: Backend, F: Scalar> {
    Owned(DeviceVec<R, F>),
    BorrowConst(*const DeviceVec<R, F>),
    BorrowMut(*mut DeviceVec<R, F>),
}

impl<R: Backend, F: Scalar> VecStorage<R, F> {
    #[inline]
    pub fn get_ref(&self) -> &DeviceVec<R, F> {
        match self {
            Self::Owned(v) => v,
            Self::BorrowConst(p) => unsafe { &**p },
            Self::BorrowMut(p) => unsafe { &**p },
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> FfiResult<&mut DeviceVec<R, F>> {
        match self {
            Self::Owned(v) => Ok(v),
            Self::BorrowMut(p) => Ok(unsafe { &mut **p }),
            Self::BorrowConst(_) => Err(FfiError::new(
                LS_ERR_INVALID_ARG,
                "attempted to mutate a read-only callback input vector",
            )),
        }
    }
}

pub enum VecInner {
    #[cfg(feature = "cuda")]
    CudaF32(VecStorage<CudaRuntime, f32>),
    #[cfg(feature = "cuda")]
    CudaF64(VecStorage<CudaRuntime, f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(VecStorage<WgpuRuntime, f32>),
    #[cfg(feature = "wgpu")]
    WgpuF64(VecStorage<WgpuRuntime, f64>),
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    _None,
}

/// Opaque GPU vector handle (`ls_vec_t`).
pub struct LsVec {
    pub(crate) inner: VecInner,
}

impl LsVec {
    pub fn dtype(&self) -> LsDtype {
        match &self.inner {
            #[cfg(feature = "cuda")]
            VecInner::CudaF32(_) => LS_DTYPE_F32,
            #[cfg(feature = "cuda")]
            VecInner::CudaF64(_) => LS_DTYPE_F64,
            #[cfg(feature = "wgpu")]
            VecInner::WgpuF32(_) => LS_DTYPE_F32,
            #[cfg(feature = "wgpu")]
            VecInner::WgpuF64(_) => LS_DTYPE_F64,
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            VecInner::_None => LS_DTYPE_F32,
        }
    }

    pub fn len(&self) -> usize {
        match &self.inner {
            #[cfg(feature = "cuda")]
            VecInner::CudaF32(v) => v.get_ref().len(),
            #[cfg(feature = "cuda")]
            VecInner::CudaF64(v) => v.get_ref().len(),
            #[cfg(feature = "wgpu")]
            VecInner::WgpuF32(v) => v.get_ref().len(),
            #[cfg(feature = "wgpu")]
            VecInner::WgpuF64(v) => v.get_ref().len(),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            VecInner::_None => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(feature = "cuda")]
impl TypedRef<CudaRuntime, f32> for LsVec {
    type Target = DeviceVec<CudaRuntime, f32>;
    fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
        match &self.inner {
            VecInner::CudaF32(v) => Ok(v.get_ref()),
            VecInner::CudaF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
            #[cfg(feature = "wgpu")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target> {
        match &mut self.inner {
            VecInner::CudaF32(v) => v.get_mut(),
            VecInner::CudaF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
            #[cfg(feature = "wgpu")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn from_typed(val: Self::Target) -> Self {
        Self {
            inner: VecInner::CudaF32(VecStorage::Owned(val)),
        }
    }
}

#[cfg(feature = "cuda")]
impl TypedRef<CudaRuntime, f64> for LsVec {
    type Target = DeviceVec<CudaRuntime, f64>;
    fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
        match &self.inner {
            VecInner::CudaF64(v) => Ok(v.get_ref()),
            VecInner::CudaF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
            #[cfg(feature = "wgpu")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target> {
        match &mut self.inner {
            VecInner::CudaF64(v) => v.get_mut(),
            VecInner::CudaF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
            #[cfg(feature = "wgpu")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn from_typed(val: Self::Target) -> Self {
        Self {
            inner: VecInner::CudaF64(VecStorage::Owned(val)),
        }
    }
}

#[cfg(feature = "wgpu")]
impl TypedRef<WgpuRuntime, f32> for LsVec {
    type Target = DeviceVec<WgpuRuntime, f32>;
    fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
        match &self.inner {
            VecInner::WgpuF32(v) => Ok(v.get_ref()),
            VecInner::WgpuF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
            #[cfg(feature = "cuda")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target> {
        match &mut self.inner {
            VecInner::WgpuF32(v) => v.get_mut(),
            VecInner::WgpuF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
            #[cfg(feature = "cuda")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn from_typed(val: Self::Target) -> Self {
        Self {
            inner: VecInner::WgpuF32(VecStorage::Owned(val)),
        }
    }
}

#[cfg(feature = "wgpu")]
impl TypedRef<WgpuRuntime, f64> for LsVec {
    type Target = DeviceVec<WgpuRuntime, f64>;
    fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
        match &self.inner {
            VecInner::WgpuF64(v) => Ok(v.get_ref()),
            VecInner::WgpuF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
            #[cfg(feature = "cuda")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target> {
        match &mut self.inner {
            VecInner::WgpuF64(v) => v.get_mut(),
            VecInner::WgpuF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
            #[cfg(feature = "cuda")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn from_typed(val: Self::Target) -> Self {
        Self {
            inner: VecInner::WgpuF64(VecStorage::Owned(val)),
        }
    }
}

#[cfg(feature = "cuda")]
impl VecBorrowWrap<CudaRuntime, f32> for LsVec {
    fn wrap_const(v: &DeviceVec<CudaRuntime, f32>) -> LsVec {
        LsVec {
            inner: VecInner::CudaF32(VecStorage::BorrowConst(v as *const _)),
        }
    }
    fn wrap_mut(v: &mut DeviceVec<CudaRuntime, f32>) -> LsVec {
        LsVec {
            inner: VecInner::CudaF32(VecStorage::BorrowMut(v as *mut _)),
        }
    }
}

#[cfg(feature = "cuda")]
impl VecBorrowWrap<CudaRuntime, f64> for LsVec {
    fn wrap_const(v: &DeviceVec<CudaRuntime, f64>) -> LsVec {
        LsVec {
            inner: VecInner::CudaF64(VecStorage::BorrowConst(v as *const _)),
        }
    }
    fn wrap_mut(v: &mut DeviceVec<CudaRuntime, f64>) -> LsVec {
        LsVec {
            inner: VecInner::CudaF64(VecStorage::BorrowMut(v as *mut _)),
        }
    }
}

#[cfg(feature = "wgpu")]
impl VecBorrowWrap<WgpuRuntime, f32> for LsVec {
    fn wrap_const(v: &DeviceVec<WgpuRuntime, f32>) -> LsVec {
        LsVec {
            inner: VecInner::WgpuF32(VecStorage::BorrowConst(v as *const _)),
        }
    }
    fn wrap_mut(v: &mut DeviceVec<WgpuRuntime, f32>) -> LsVec {
        LsVec {
            inner: VecInner::WgpuF32(VecStorage::BorrowMut(v as *mut _)),
        }
    }
}

#[cfg(feature = "wgpu")]
impl VecBorrowWrap<WgpuRuntime, f64> for LsVec {
    fn wrap_const(v: &DeviceVec<WgpuRuntime, f64>) -> LsVec {
        LsVec {
            inner: VecInner::WgpuF64(VecStorage::BorrowConst(v as *const _)),
        }
    }
    fn wrap_mut(v: &mut DeviceVec<WgpuRuntime, f64>) -> LsVec {
        LsVec {
            inner: VecInner::WgpuF64(VecStorage::BorrowMut(v as *mut _)),
        }
    }
}

// ============================================================================
// Polymorphic Preconditioner Wrapper (`PrecondInner<R, F>`)
// ============================================================================

pub struct CallbackOp {
    pub apply_fn: LsApplyFn,
    pub user_data: *mut c_void,
}

pub enum PrecondInner<R: Backend, F: Scalar> {
    Identity(IdentityPreconditioner),
    Jacobi(JacobiPreconditioner<R, F>),
    Ic0(Box<Ic0Preconditioner<R, F>>),
    Ilu0(Box<Ilu0Preconditioner<R, F>>),
    BlockJacobi(BlockJacobiPreconditioner<R, F>),
    Callback(CallbackOp),
}

impl<R, F> Preconditioner<R, F> for PrecondInner<R, F>
where
    R: Backend,
    F: FfiScalar,
    LsContext: ContextBuild<R>,
    LsVec: VecBorrowWrap<R, F>,
{
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
        match self {
            Self::Identity(p) => p.apply(client, r, z),
            Self::Jacobi(p) => p.apply(client, r, z),
            Self::Ic0(p) => p.apply(client, r, z),
            Self::Ilu0(p) => p.apply(client, r, z),
            Self::BlockJacobi(p) => p.apply(client, r, z),
            Self::Callback(cb) => {
                let ctx_wrap = <LsContext as ContextBuild<R>>::make_context(client);
                let r_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_const(r);
                let mut z_wrap = <LsVec as VecBorrowWrap<R, F>>::wrap_mut(z);
                let status = (cb.apply_fn)(
                    &ctx_wrap as *const LsContext,
                    &r_wrap as *const LsVec,
                    &mut z_wrap as *mut LsVec,
                    cb.user_data,
                );
                if status == LS_OK {
                    Ok(())
                } else {
                    Err(LibreSparseError::DeviceError(format!(
                        "user preconditioner callback failed with status {status}"
                    )))
                }
            }
        }
    }

    fn is_identity(&self) -> bool {
        matches!(self, Self::Identity(_))
    }

    fn jacobi_inv_diag(&self) -> Option<&DeviceVec<R, F>> {
        match self {
            Self::Jacobi(p) => Some(p.inv_diagonal()),
            _ => None,
        }
    }
}

// ============================================================================
// Macro Generating All Runtime-Dispatched Opaque Handles
// ============================================================================

macro_rules! define_typed_handle {
    ($(#[$meta:meta])* pub struct $Name:ident / $EnumName:ident ($Inner:ident);) => {
        pub enum $EnumName {
            #[cfg(feature = "cuda")]
            CudaF32($Inner<CudaRuntime, f32>),
            #[cfg(feature = "cuda")]
            CudaF64($Inner<CudaRuntime, f64>),
            #[cfg(feature = "wgpu")]
            WgpuF32($Inner<WgpuRuntime, f32>),
            #[cfg(feature = "wgpu")]
            WgpuF64($Inner<WgpuRuntime, f64>),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            _None,
        }

        $(#[$meta])*
        pub struct $Name {
            pub(crate) inner: $EnumName,
        }

        #[allow(dead_code)]
        impl $Name {
            pub fn dtype(&self) -> LsDtype {
                match &self.inner {
                    #[cfg(feature = "cuda")]
                    $EnumName::CudaF32(_) => LS_DTYPE_F32,
                    #[cfg(feature = "cuda")]
                    $EnumName::CudaF64(_) => LS_DTYPE_F64,
                    #[cfg(feature = "wgpu")]
                    $EnumName::WgpuF32(_) => LS_DTYPE_F32,
                    #[cfg(feature = "wgpu")]
                    $EnumName::WgpuF64(_) => LS_DTYPE_F64,
                    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
                    $EnumName::_None => LS_DTYPE_F32,
                }
            }
        }

        #[cfg(feature = "cuda")]
        impl TypedRef<CudaRuntime, f32> for $Name {
            type Target = $Inner<CudaRuntime, f32>;
            fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
                match &self.inner {
                    $EnumName::CudaF32(v) => Ok(v),
                    $EnumName::CudaF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "wgpu")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
            fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target> {
                match &mut self.inner {
                    $EnumName::CudaF32(v) => Ok(v),
                    $EnumName::CudaF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "wgpu")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
            fn from_typed(val: Self::Target) -> Self {
                Self { inner: $EnumName::CudaF32(val) }
            }
        }

        #[cfg(feature = "cuda")]
        impl TypedRef<CudaRuntime, f64> for $Name {
            type Target = $Inner<CudaRuntime, f64>;
            fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
                match &self.inner {
                    $EnumName::CudaF64(v) => Ok(v),
                    $EnumName::CudaF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "wgpu")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
            fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target> {
                match &mut self.inner {
                    $EnumName::CudaF64(v) => Ok(v),
                    $EnumName::CudaF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "wgpu")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
            fn from_typed(val: Self::Target) -> Self {
                Self { inner: $EnumName::CudaF64(val) }
            }
        }

        #[cfg(feature = "wgpu")]
        impl TypedRef<WgpuRuntime, f32> for $Name {
            type Target = $Inner<WgpuRuntime, f32>;
            fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
                match &self.inner {
                    $EnumName::WgpuF32(v) => Ok(v),
                    $EnumName::WgpuF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "cuda")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
            fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target> {
                match &mut self.inner {
                    $EnumName::WgpuF32(v) => Ok(v),
                    $EnumName::WgpuF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "cuda")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
            fn from_typed(val: Self::Target) -> Self {
                Self { inner: $EnumName::WgpuF32(val) }
            }
        }

        #[cfg(feature = "wgpu")]
        impl TypedRef<WgpuRuntime, f64> for $Name {
            type Target = $Inner<WgpuRuntime, f64>;
            fn borrow_typed(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
                match &self.inner {
                    $EnumName::WgpuF64(v) => Ok(v),
                    $EnumName::WgpuF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "cuda")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
            fn borrow_typed_mut(&mut self, ctx_name: &str) -> FfiResult<&mut Self::Target> {
                match &mut self.inner {
                    $EnumName::WgpuF64(v) => Ok(v),
                    $EnumName::WgpuF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "cuda")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
            fn from_typed(val: Self::Target) -> Self {
                Self { inner: $EnumName::WgpuF64(val) }
            }
        }
    };
}

define_typed_handle!(
    /// Opaque column-major dense GPU matrix handle (`ls_dense_t`).
    pub struct LsDense / DenseInner(DenseMatrix);
);
define_typed_handle!(
    /// Opaque 0-based CSR sparse GPU matrix handle (`ls_csr_t`).
    pub struct LsCsr / CsrInner(CsrMatrix);
);
define_typed_handle!(
    /// Opaque strided-batched column-major dense GPU matrix handle (`ls_batched_t`).
    pub struct LsBatched / BatchedInner(BatchedDenseMatrix);
);
define_typed_handle!(
    /// Opaque stateful dense LU direct solver handle (`ls_dense_lu_t`).
    pub struct LsDenseLu / DenseLuInner(DenseLu);
);
define_typed_handle!(
    /// Opaque sparse direct SPD Cholesky solver handle (`ls_sparse_cholesky_t`).
    pub struct LsSparseCholesky / SparseCholeskyInner(SparseCholesky);
);
define_typed_handle!(
    /// Opaque sparse direct symmetric indefinite LDL^T solver handle (`ls_sparse_ldlt_t`).
    pub struct LsSparseLdlt / SparseLdltInner(SparseLdlt);
);
define_typed_handle!(
    /// Opaque sparse direct unsymmetric LU solver handle (`ls_sparse_lu_t`).
    pub struct LsSparseLu / SparseLuInner(SparseLu);
);
define_typed_handle!(
    /// Opaque sparse direct multifrontal QR solver handle (`ls_sparse_qr_t`).
    pub struct LsSparseQr / SparseQrInner(SparseQr);
);
define_typed_handle!(
    /// Opaque iterative preconditioner handle (`ls_precond_t`).
    pub struct LsPrecond / PrecondHandleInner(PrecondInner);
);
define_typed_handle!(
    /// Opaque paired `(A, A^T)` CSR operator handle for CGNR (`ls_csr_transpose_pair_t`).
    pub struct LsCsrTransposePair / CsrTransposePairInner(CsrTransposePair);
);

pub enum BatchedLuPivotsInner {
    #[cfg(feature = "cuda")]
    Cuda(BatchedLuPivots<CudaRuntime>),
    #[cfg(feature = "wgpu")]
    Wgpu(BatchedLuPivots<WgpuRuntime>),
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    _None,
}

/// Opaque strided-batched LU pivot table handle (`ls_batched_lu_pivots_t`).
pub struct LsBatchedLuPivots {
    pub(crate) inner: BatchedLuPivotsInner,
}

#[cfg(feature = "cuda")]
impl BackendRef<CudaRuntime> for LsBatchedLuPivots {
    type Target = BatchedLuPivots<CudaRuntime>;
    fn borrow_backend(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
        let _ = ctx_name;
        match &self.inner {
            BatchedLuPivotsInner::Cuda(p) => Ok(p),
            #[cfg(feature = "wgpu")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn from_backend(val: Self::Target) -> Self {
        Self {
            inner: BatchedLuPivotsInner::Cuda(val),
        }
    }
}

#[cfg(feature = "wgpu")]
impl BackendRef<WgpuRuntime> for LsBatchedLuPivots {
    type Target = BatchedLuPivots<WgpuRuntime>;
    fn borrow_backend(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
        let _ = ctx_name;
        match &self.inner {
            BatchedLuPivotsInner::Wgpu(p) => Ok(p),
            #[cfg(feature = "cuda")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn from_backend(val: Self::Target) -> Self {
        Self {
            inner: BatchedLuPivotsInner::Wgpu(val),
        }
    }
}

// ============================================================================
// Runtime Backend + Dtype Dispatch Macros
// ============================================================================

/// Dispatch a generic function `fn<R: Backend>(ctx: &GpuContext<R>, ...)` over the active GPU backend.
#[macro_export]
macro_rules! dispatch_ctx {
    ($ctx:expr, $func:ident $(, $arg:expr)* $(,)?) => {{
        match &$ctx.inner {
            #[cfg(feature = "cuda")]
            $crate::types::ContextInner::Cuda(c) => $func::<$crate::types::CudaRuntime>(c $(, $arg)*),
            #[cfg(feature = "wgpu")]
            $crate::types::ContextInner::Wgpu(c) => $func::<$crate::types::WgpuRuntime>(c $(, $arg)*),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            $crate::types::ContextInner::_None => {
                $(let _ = &$arg;)*
                Err($crate::error::FfiError::new(
                    $crate::error::LS_ERR_BACKEND_UNAVAILABLE,
                    "libresparse-capi was compiled without any GPU backend feature (`cuda` or `wgpu`)",
                ))
            }
        }
    }};
}

/// Dispatch a generic function `fn<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, ...)` over
/// `(backend, dtype)` after validating `dtype` against the context's precision capabilities.
#[macro_export]
macro_rules! dispatch_ctx_dtype {
    ($ctx:expr, $dtype:expr, $func:ident $(, $arg:expr)* $(,)?) => {{
        let dt = $ctx.check_dtype($dtype)?;
        match (&$ctx.inner, dt) {
            #[cfg(feature = "cuda")]
            ($crate::types::ContextInner::Cuda(c), $crate::types::LS_DTYPE_F32) => {
                $func::<$crate::types::CudaRuntime, f32>(c $(, $arg)*)
            }
            #[cfg(feature = "cuda")]
            ($crate::types::ContextInner::Cuda(c), $crate::types::LS_DTYPE_F64) => {
                $func::<$crate::types::CudaRuntime, f64>(c $(, $arg)*)
            }
            #[cfg(feature = "wgpu")]
            ($crate::types::ContextInner::Wgpu(c), $crate::types::LS_DTYPE_F32) => {
                $func::<$crate::types::WgpuRuntime, f32>(c $(, $arg)*)
            }
            #[cfg(feature = "wgpu")]
            ($crate::types::ContextInner::Wgpu(c), $crate::types::LS_DTYPE_F64) => {
                $func::<$crate::types::WgpuRuntime, f64>(c $(, $arg)*)
            }
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            ($crate::types::ContextInner::_None, _) => {
                $(let _ = &$arg;)*
                Err($crate::error::FfiError::new(
                    $crate::error::LS_ERR_BACKEND_UNAVAILABLE,
                    "libresparse-capi was compiled without any GPU backend feature (`cuda` or `wgpu`)",
                ))
            }
            #[cfg(any(feature = "cuda", feature = "wgpu"))]
            _ => Err($crate::error::FfiError::invalid(format!(
                "invalid ls_dtype_t value: {dt}"
            ))),
        }
    }};
}
