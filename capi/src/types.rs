//! C-ABI enums, POD configuration/report structs, opaque runtime-dispatched handles, and traits.

use core::ffi::{c_int, c_void};

use libresparse_core::{
    AdditiveSchwarzPreconditioner, AdmmQpConfig, AdmmQpReport, AdmmQpSolver, AinvConfig,
    AinvPreconditioner, AmgConfig, AmgCycle, AmgMethod, AmgPreconditioner, AmgSmootherKind,
    AndersonAccelerator, AndersonConfig, AndersonReport, ArnoldiConfig, Backend,
    BatchedDenseMatrix, BatchedLuPivots, BatchedSparseCholesky, BatchedSparseLdlt, BatchedSparseLu,
    BlockJacobiPreconditioner, BlockedEllMatrix, BsrMatrix, CareMethod, Client, CoarseSpaceKind,
    Complex, ComplexBsrMatrix, ComplexCscMatrix, ComplexCsrMatrix, ComplexCsrMatrix64,
    ComplexDenseMatrix, ComplexDeviceVec, ComplexIc0Preconditioner, ComplexIdentityPreconditioner,
    ComplexIlu0Preconditioner, ComplexJacobiPreconditioner, ComplexOp, ComplexPreconditioner,
    ComplexSparseCholesky, ComplexSparseLdlt, ComplexSparseLu, ComplexSparseQr, ComplexSymmetry,
    CooMatrix, CpConfig, CpDecomposition, CpInit, CscMatrix, CsrMatrix, CsrMatrix64,
    CsrTransposePair, CsrTriangularAnalysis64, CurConfig, CurCoreMethod, CurDecomposition,
    DenseLdlt, DenseLu, DenseMatrix, DenseTensor, DeviceVec, Diag, DoglegConfig, EigJob,
    EigenTarget, EksmConfig, EquilibrationConfig, EquilibrationMethod, ExpmvConfig, FcgConfig,
    FiniteDiffScheme, ForcingStrategy, GeevJob, GenEigType, GmresConfig, GpuBufferDesc, GpuContext,
    GpuMemoryKind, HutchppConfig, HybridMemoryConfig, HybridSparseCholesky, HybridStats,
    Ic0Preconditioner, IckConfig, IckPreconditioner, IdConfig, IdMethod, IdSide,
    IdentityPreconditioner, IdrsConfig, Ilu0Preconditioner, IlukConfig, IlukPreconditioner,
    IlutConfig, IlutPreconditioner, Inertia, InterpolativeDecomp, IrConfig, IrReport,
    IterativeConfig, JacobiPreconditioner, JfnkConfig, JfnkKrylovMethod, JfnkReport, LanczosConfig,
    LdltConfig, LibreSparseError, LmConfig, LobpcgConfig, LocalSolverKind, LogDetResult,
    LogmConfig, LowPrecision, LowPrecisionRefinementConfig, LowRankAdiConfig, MatrixFunTraceConfig,
    MatrixFunction, MemoryEstimate, NllsLinearSolver, NllsReport, NllsTermination,
    NonSymEigenTarget, NystromConfig, NystromPreconditioner, NystromSketch, Ordering,
    ParIc0Preconditioner, ParIlu0Preconditioner, ParIluApplyMode, ParIluConfig, PolarConfig,
    Preconditioner, ProbeDistribution, QpStatus, RefinementConfig, RefinementReport,
    RefinementStrategy, Result as CoreResult, RiccatiConfig, RobustLoss, RsvdConfig, Scalar,
    SchurFactorKind, SchurJob, SchwarzConfig, SchwarzVariant, SellCsConfig, SellCsMatrix, Side,
    SolveReport, SpaiConfig, SpaiPattern, SpaiPreconditioner, SparseCholesky, SparseCholesky64,
    SparseLdlt, SparseLdlt64, SparseLu, SparseLu64, SparseLuConfig, SparseQr, SparseQr64,
    SparseSchurSolver, SparseVec, SqrtmConfig, SvdJob, TensorCoreCapabilities, TraceResult,
    Transpose, TtConfig, TtTensor, TuckerConfig, TuckerDecomposition, UpdateSign, Uplo,
    XTraceConfig,
};

#[cfg(feature = "cuda")]
pub use libresparse_core::{CudaBufferView, CudaRuntime};
#[cfg(feature = "wgpu")]
pub use libresparse_core::{WgpuBufferView, WgpuRuntime};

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
        _ => Err(FfiError::invalid(format!(
            "invalid ls_transpose_t value: {v}"
        ))),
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
        _ => Err(FfiError::invalid(format!(
            "invalid ls_ordering_t value: {v}"
        ))),
    }
}

pub fn parse_eig_job(v: LsEigJob) -> FfiResult<EigJob> {
    match v {
        LS_EIG_VALUES_ONLY => Ok(EigJob::ValuesOnly),
        LS_EIG_VALUES_AND_VECTORS => Ok(EigJob::ValuesAndVectors),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_eig_job_t value: {v}"
        ))),
    }
}

pub fn parse_gen_eig_type(v: LsGenEigType) -> FfiResult<GenEigType> {
    match v {
        LS_GEN_EIG_AX_LAMBDA_BX => Ok(GenEigType::AxEqLambdaBx),
        LS_GEN_EIG_ABX_LAMBDA_X => Ok(GenEigType::AbxEqLambdaX),
        LS_GEN_EIG_BAX_LAMBDA_X => Ok(GenEigType::BaxEqLambdaX),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_gen_eig_type_t value: {v}"
        ))),
    }
}

pub fn parse_svd_job(v: LsSvdJob) -> FfiResult<SvdJob> {
    match v {
        LS_SVD_VALUES_ONLY => Ok(SvdJob::ValuesOnly),
        LS_SVD_THIN_VECTORS => Ok(SvdJob::Thin),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_svd_job_t value: {v}"
        ))),
    }
}

pub fn parse_dtype(v: LsDtype) -> FfiResult<LsDtype> {
    match v {
        LS_DTYPE_F32 | LS_DTYPE_F64 => Ok(v),
        _ => Err(FfiError::invalid(format!("invalid ls_dtype_t value: {v}"))),
    }
}

// ---- Tier 8-13 C-ABI Enums ----

pub type LsAmgMethod = i32;
pub const LS_AMG_SMOOTHED_AGGREGATION: LsAmgMethod = 0;
pub const LS_AMG_CLASSICAL: LsAmgMethod = 1;

pub type LsAmgCycle = i32;
pub const LS_AMG_CYCLE_V: LsAmgCycle = 0;
pub const LS_AMG_CYCLE_W: LsAmgCycle = 1;
pub const LS_AMG_CYCLE_K: LsAmgCycle = 2;

pub type LsEigenTarget = i32;
pub const LS_EIG_SMALLEST_ALGEBRAIC: LsEigenTarget = 0;
pub const LS_EIG_LARGEST_ALGEBRAIC: LsEigenTarget = 1;
pub const LS_EIG_LARGEST_MAGNITUDE: LsEigenTarget = 2;
pub const LS_EIG_SMALLEST_MAGNITUDE: LsEigenTarget = 3;

pub type LsNonSymEigenTarget = i32;
pub const LS_NSEIG_LARGEST_MAGNITUDE: LsNonSymEigenTarget = 0;
pub const LS_NSEIG_SMALLEST_MAGNITUDE: LsNonSymEigenTarget = 1;
pub const LS_NSEIG_LARGEST_REAL: LsNonSymEigenTarget = 2;
pub const LS_NSEIG_SMALLEST_REAL: LsNonSymEigenTarget = 3;
pub const LS_NSEIG_LARGEST_IMAG: LsNonSymEigenTarget = 4;

pub type LsEquilibrationMethod = i32;
pub const LS_EQUIL_NONE: LsEquilibrationMethod = 0;
pub const LS_EQUIL_RUIZ_INF: LsEquilibrationMethod = 1;
pub const LS_EQUIL_RUIZ_L2: LsEquilibrationMethod = 2;
pub const LS_EQUIL_SINKHORN_L1: LsEquilibrationMethod = 3;
pub const LS_EQUIL_MC64: LsEquilibrationMethod = 4;

pub type LsSchurJob = i32;
pub const LS_SCHUR_ONLY: LsSchurJob = 0;
pub const LS_SCHUR_AND_VECTORS: LsSchurJob = 1;

pub type LsGeevJob = i32;
pub const LS_GEEV_NONE: LsGeevJob = 0;
pub const LS_GEEV_COMPUTE: LsGeevJob = 1;

pub type LsUpdateSign = i32;
pub const LS_UPDATE_ADD: LsUpdateSign = 0;
pub const LS_UPDATE_SUB: LsUpdateSign = 1;

pub type LsComplexOp = i32;
pub const LS_COMPLEX_NO_TRANS: LsComplexOp = 0;
pub const LS_COMPLEX_TRANS: LsComplexOp = 1;
pub const LS_COMPLEX_CONJ_TRANS: LsComplexOp = 2;

pub type LsComplexSymmetry = i32;
pub const LS_COMPLEX_HERMITIAN: LsComplexSymmetry = 0;
pub const LS_COMPLEX_SYMMETRIC: LsComplexSymmetry = 1;

pub type LsGpuMemoryKind = i32;
pub const LS_GPU_MEM_CUDA_PTR: LsGpuMemoryKind = 0;
pub const LS_GPU_MEM_WGPU_BUFFER: LsGpuMemoryKind = 1;
pub const LS_GPU_MEM_VULKAN_BUFFER: LsGpuMemoryKind = 2;

/// C-ABI double-precision complex scalar (`ls_complex64_t`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LsComplex64 {
    pub re: f64,
    pub im: f64,
}

impl LsComplex64 {
    #[inline]
    pub fn to_core<F: FfiScalar>(self) -> Complex<F> {
        Complex::new(F::from_f64_val(self.re), F::from_f64_val(self.im))
    }

    #[inline]
    pub fn from_core<F: FfiScalar>(z: Complex<F>) -> Self {
        Self {
            re: z.re.to_f64_val(),
            im: z.im.to_f64_val(),
        }
    }
}

pub fn parse_amg_method(v: LsAmgMethod) -> FfiResult<AmgMethod> {
    match v {
        LS_AMG_SMOOTHED_AGGREGATION => Ok(AmgMethod::SmoothedAggregation),
        LS_AMG_CLASSICAL => Ok(AmgMethod::Classical),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_amg_method_t value: {v}"
        ))),
    }
}

pub fn parse_amg_cycle(v: LsAmgCycle) -> FfiResult<AmgCycle> {
    match v {
        LS_AMG_CYCLE_V => Ok(AmgCycle::V),
        LS_AMG_CYCLE_W => Ok(AmgCycle::W),
        LS_AMG_CYCLE_K => Ok(AmgCycle::K),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_amg_cycle_t value: {v}"
        ))),
    }
}

pub fn parse_eigen_target(v: LsEigenTarget) -> FfiResult<EigenTarget> {
    match v {
        LS_EIG_SMALLEST_ALGEBRAIC => Ok(EigenTarget::SmallestAlgebraic),
        LS_EIG_LARGEST_ALGEBRAIC => Ok(EigenTarget::LargestAlgebraic),
        LS_EIG_LARGEST_MAGNITUDE => Ok(EigenTarget::LargestMagnitude),
        LS_EIG_SMALLEST_MAGNITUDE => Ok(EigenTarget::SmallestMagnitude),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_eigen_target_t value: {v}"
        ))),
    }
}

pub fn parse_nonsym_eigen_target(v: LsNonSymEigenTarget) -> FfiResult<NonSymEigenTarget> {
    match v {
        LS_NSEIG_LARGEST_MAGNITUDE => Ok(NonSymEigenTarget::LargestMagnitude),
        LS_NSEIG_SMALLEST_MAGNITUDE => Ok(NonSymEigenTarget::SmallestMagnitude),
        LS_NSEIG_LARGEST_REAL => Ok(NonSymEigenTarget::LargestReal),
        LS_NSEIG_SMALLEST_REAL => Ok(NonSymEigenTarget::SmallestReal),
        LS_NSEIG_LARGEST_IMAG => Ok(NonSymEigenTarget::LargestImag),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_nonsym_eigen_target_t value: {v}"
        ))),
    }
}

pub fn parse_equil_method(v: LsEquilibrationMethod) -> FfiResult<EquilibrationMethod> {
    match v {
        LS_EQUIL_NONE => Ok(EquilibrationMethod::None),
        LS_EQUIL_RUIZ_INF => Ok(EquilibrationMethod::RuizInf),
        LS_EQUIL_RUIZ_L2 => Ok(EquilibrationMethod::RuizL2),
        LS_EQUIL_SINKHORN_L1 => Ok(EquilibrationMethod::SinkhornL1),
        LS_EQUIL_MC64 => Ok(EquilibrationMethod::Mc64),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_equil_method_t value: {v}"
        ))),
    }
}

pub fn parse_schur_job(v: LsSchurJob) -> FfiResult<SchurJob> {
    match v {
        LS_SCHUR_ONLY => Ok(SchurJob::SchurOnly),
        LS_SCHUR_AND_VECTORS => Ok(SchurJob::SchurAndVectors),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_schur_job_t value: {v}"
        ))),
    }
}

pub fn parse_geev_job(v: LsGeevJob) -> FfiResult<GeevJob> {
    match v {
        LS_GEEV_NONE => Ok(GeevJob::None),
        LS_GEEV_COMPUTE => Ok(GeevJob::Compute),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_geev_job_t value: {v}"
        ))),
    }
}

pub fn parse_update_sign(v: LsUpdateSign) -> FfiResult<UpdateSign> {
    match v {
        LS_UPDATE_ADD => Ok(UpdateSign::Update),
        LS_UPDATE_SUB => Ok(UpdateSign::Downdate),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_update_sign_t value: {v}"
        ))),
    }
}

pub fn parse_complex_op(v: LsComplexOp) -> FfiResult<ComplexOp> {
    match v {
        LS_COMPLEX_NO_TRANS => Ok(ComplexOp::NoTrans),
        LS_COMPLEX_TRANS => Ok(ComplexOp::Trans),
        LS_COMPLEX_CONJ_TRANS => Ok(ComplexOp::ConjTrans),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_complex_op_t value: {v}"
        ))),
    }
}

pub fn parse_complex_symmetry(v: LsComplexSymmetry) -> FfiResult<ComplexSymmetry> {
    match v {
        LS_COMPLEX_HERMITIAN => Ok(ComplexSymmetry::Hermitian),
        LS_COMPLEX_SYMMETRIC => Ok(ComplexSymmetry::Symmetric),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_complex_symmetry_t value: {v}"
        ))),
    }
}

// ============================================================================
// Scalar Helper Trait (f64 <-> F)
// ============================================================================

pub trait FfiScalar: Scalar {
    fn from_f64_val(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn wrap_const_vec(v: &DeviceVec<Self>, is_cuda: bool) -> LsVec;
    fn wrap_mut_vec(v: &mut DeviceVec<Self>, is_cuda: bool) -> LsVec;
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
    #[inline]
    fn wrap_const_vec(v: &DeviceVec<Self>, is_cuda: bool) -> LsVec {
        #[cfg(feature = "cuda")]
        if is_cuda {
            return LsVec {
                inner: VecInner::CudaF32(VecStorage::BorrowConst(v as *const _)),
            };
        }
        #[cfg(feature = "wgpu")]
        {
            let _ = is_cuda;
            LsVec {
                inner: VecInner::WgpuF32(VecStorage::BorrowConst(v as *const _)),
            }
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = (v, is_cuda);
            unreachable!("no GPU backend enabled")
        }
    }
    #[inline]
    fn wrap_mut_vec(v: &mut DeviceVec<Self>, is_cuda: bool) -> LsVec {
        #[cfg(feature = "cuda")]
        if is_cuda {
            return LsVec {
                inner: VecInner::CudaF32(VecStorage::BorrowMut(v as *mut _)),
            };
        }
        #[cfg(feature = "wgpu")]
        {
            let _ = is_cuda;
            LsVec {
                inner: VecInner::WgpuF32(VecStorage::BorrowMut(v as *mut _)),
            }
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = (v, is_cuda);
            unreachable!("no GPU backend enabled")
        }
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
    #[inline]
    fn wrap_const_vec(v: &DeviceVec<Self>, is_cuda: bool) -> LsVec {
        #[cfg(feature = "cuda")]
        if is_cuda {
            return LsVec {
                inner: VecInner::CudaF64(VecStorage::BorrowConst(v as *const _)),
            };
        }
        #[cfg(feature = "wgpu")]
        {
            let _ = is_cuda;
            LsVec {
                inner: VecInner::WgpuF64(VecStorage::BorrowConst(v as *const _)),
            }
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = (v, is_cuda);
            unreachable!("no GPU backend enabled")
        }
    }
    #[inline]
    fn wrap_mut_vec(v: &mut DeviceVec<Self>, is_cuda: bool) -> LsVec {
        #[cfg(feature = "cuda")]
        if is_cuda {
            return LsVec {
                inner: VecInner::CudaF64(VecStorage::BorrowMut(v as *mut _)),
            };
        }
        #[cfg(feature = "wgpu")]
        {
            let _ = is_cuda;
            LsVec {
                inner: VecInner::WgpuF64(VecStorage::BorrowMut(v as *mut _)),
            }
        }
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = (v, is_cuda);
            unreachable!("no GPU backend enabled")
        }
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

// ---- Low-Precision Tensor Core (f16 / bf16 / tf32) C-ABI Types ----

pub type LsLowPrecision = i32;
pub const LS_LOWP_NONE: LsLowPrecision = -1;
pub const LS_LOWP_F16: LsLowPrecision = 0;
pub const LS_LOWP_BF16: LsLowPrecision = 1;
pub const LS_LOWP_TF32: LsLowPrecision = 2;

pub type LsRefinementStrategy = i32;
pub const LS_REFINEMENT_CLASSICAL: LsRefinementStrategy = 0;
pub const LS_REFINEMENT_GMRES_IR: LsRefinementStrategy = 1;

pub fn parse_low_precision(v: LsLowPrecision) -> FfiResult<LowPrecision> {
    match v {
        LS_LOWP_F16 => Ok(LowPrecision::F16),
        LS_LOWP_BF16 => Ok(LowPrecision::Bf16),
        LS_LOWP_TF32 => Ok(LowPrecision::Tf32),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_low_precision_t value: {v} (expected LS_LOWP_F16, LS_LOWP_BF16, or LS_LOWP_TF32)"
        ))),
    }
}

pub fn parse_optional_low_precision(v: LsLowPrecision) -> FfiResult<Option<LowPrecision>> {
    match v {
        LS_LOWP_NONE => Ok(None),
        other => Ok(Some(parse_low_precision(other)?)),
    }
}

pub fn parse_refinement_strategy(v: LsRefinementStrategy) -> FfiResult<RefinementStrategy> {
    match v {
        LS_REFINEMENT_CLASSICAL => Ok(RefinementStrategy::Classical),
        LS_REFINEMENT_GMRES_IR => Ok(RefinementStrategy::GmresIr),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_refinement_strategy_t value: {v}"
        ))),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LsTensorCoreCapabilities {
    pub f16_f32: c_int,
    pub bf16_f32: c_int,
    pub tf32_f32: c_int,
    pub f16_f16: c_int,
}

impl From<TensorCoreCapabilities> for LsTensorCoreCapabilities {
    fn from(c: TensorCoreCapabilities) -> Self {
        Self {
            f16_f32: i32::from(c.f16_f32),
            bf16_f32: i32::from(c.bf16_f32),
            tf32_f32: i32::from(c.tf32_f32),
            f16_f16: i32::from(c.f16_f16),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsLowpRefinementConfig {
    pub precision: LsLowPrecision,
    pub strategy: LsRefinementStrategy,
    pub equilibrate: c_int,
    pub max_iters: usize,
    pub gmres_restart: usize,
    pub rtol: f64,
    pub atol: f64,
}

impl TryFrom<LsLowpRefinementConfig> for LowPrecisionRefinementConfig {
    type Error = FfiError;
    fn try_from(c: LsLowpRefinementConfig) -> FfiResult<Self> {
        Ok(Self {
            precision: parse_low_precision(c.precision)?,
            strategy: parse_refinement_strategy(c.strategy)?,
            equilibrate: c.equilibrate != 0,
            max_iters: c.max_iters,
            gmres_restart: c.gmres_restart,
            rtol: c.rtol,
            atol: c.atol,
        })
    }
}

fn lowp_cfg_to_ffi(c: LowPrecisionRefinementConfig) -> LsLowpRefinementConfig {
    let precision = match c.precision {
        LowPrecision::F16 => LS_LOWP_F16,
        LowPrecision::Bf16 => LS_LOWP_BF16,
        LowPrecision::Tf32 => LS_LOWP_TF32,
    };
    let strategy = match c.strategy {
        RefinementStrategy::Classical => LS_REFINEMENT_CLASSICAL,
        RefinementStrategy::GmresIr => LS_REFINEMENT_GMRES_IR,
    };
    LsLowpRefinementConfig {
        precision,
        strategy,
        equilibrate: i32::from(c.equilibrate),
        max_iters: c.max_iters,
        gmres_restart: c.gmres_restart,
        rtol: c.rtol,
        atol: c.atol,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_lowp_refinement_config_for_f64(
    precision: LsLowPrecision,
) -> LsLowpRefinementConfig {
    let p = parse_low_precision(precision).unwrap_or(LowPrecision::Tf32);
    lowp_cfg_to_ffi(LowPrecisionRefinementConfig::for_f64(p))
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_lowp_refinement_config_for_f32(
    precision: LsLowPrecision,
) -> LsLowpRefinementConfig {
    let p = parse_low_precision(precision).unwrap_or(LowPrecision::Tf32);
    lowp_cfg_to_ffi(LowPrecisionRefinementConfig::for_f32(p))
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

// ---- Tier 8-13 POD Configs & Reports ----

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsAmgConfig {
    pub method: LsAmgMethod,
    pub cycle: LsAmgCycle,
    pub pre_sweeps: usize,
    pub post_sweeps: usize,
    pub strength_threshold: f64,
    pub chebyshev_degree: usize,
}

impl TryFrom<LsAmgConfig> for AmgConfig {
    type Error = FfiError;
    fn try_from(c: LsAmgConfig) -> FfiResult<Self> {
        let mut cfg = match parse_amg_method(c.method)? {
            AmgMethod::SmoothedAggregation => AmgConfig::smoothed_aggregation(),
            AmgMethod::Classical => AmgConfig::classical(),
        };
        cfg.cycle = parse_amg_cycle(c.cycle)?;
        cfg.pre_sweeps = c.pre_sweeps;
        cfg.post_sweeps = c.post_sweeps;
        cfg.strength_threshold = c.strength_threshold;
        if c.chebyshev_degree > 0 {
            cfg.smoother = AmgSmootherKind::Chebyshev {
                degree: c.chebyshev_degree,
                lower_ratio: 0.08,
            };
        }
        Ok(cfg)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_amg_config_default() -> LsAmgConfig {
    let d = AmgConfig::default();
    LsAmgConfig {
        method: LS_AMG_SMOOTHED_AGGREGATION,
        cycle: LS_AMG_CYCLE_V,
        pre_sweeps: d.pre_sweeps,
        post_sweeps: d.post_sweeps,
        strength_threshold: d.strength_threshold,
        chebyshev_degree: 2,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsFcgConfig {
    pub max_iters: usize,
    pub truncation: usize,
    pub rtol: f64,
    pub atol: f64,
}

impl From<LsFcgConfig> for FcgConfig {
    fn from(c: LsFcgConfig) -> Self {
        Self {
            max_iters: c.max_iters,
            truncation: c.truncation,
            rtol: c.rtol,
            atol: c.atol,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_fcg_config_default() -> LsFcgConfig {
    let d = FcgConfig::default();
    LsFcgConfig {
        max_iters: d.max_iters,
        truncation: d.truncation,
        rtol: d.rtol,
        atol: d.atol,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsIdrsConfig {
    pub max_iters: usize,
    pub s: usize,
    pub rtol: f64,
    pub atol: f64,
    pub angle: f64,
}

impl From<LsIdrsConfig> for IdrsConfig {
    fn from(c: LsIdrsConfig) -> Self {
        Self {
            max_iters: c.max_iters,
            s: c.s,
            rtol: c.rtol,
            atol: c.atol,
            angle: c.angle,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_idrs_config_default() -> LsIdrsConfig {
    let d = IdrsConfig::default();
    LsIdrsConfig {
        max_iters: d.max_iters,
        s: d.s,
        rtol: d.rtol,
        atol: d.atol,
        angle: d.angle,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsLobpcgConfig {
    pub num_eigenvalues: usize,
    pub block_size: usize,
    pub target: LsEigenTarget,
    pub tol: f64,
    pub max_iter: usize,
    pub seed: u64,
}

impl TryFrom<LsLobpcgConfig> for LobpcgConfig {
    type Error = FfiError;
    fn try_from(c: LsLobpcgConfig) -> FfiResult<Self> {
        Ok(LobpcgConfig {
            num_eigenvalues: c.num_eigenvalues,
            block_size: if c.block_size == 0 {
                None
            } else {
                Some(c.block_size)
            },
            target: parse_eigen_target(c.target)?,
            tol: c.tol,
            max_iter: c.max_iter,
            seed: c.seed,
            ..Default::default()
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_lobpcg_config_default(num_eigenvalues: usize) -> LsLobpcgConfig {
    let d = LobpcgConfig::default();
    LsLobpcgConfig {
        num_eigenvalues,
        block_size: 0,
        target: LS_EIG_SMALLEST_ALGEBRAIC,
        tol: d.tol,
        max_iter: d.max_iter,
        seed: d.seed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsLanczosConfig {
    pub num_eigenvalues: usize,
    pub target: LsEigenTarget,
    pub ncv: usize,
    pub tol: f64,
    pub max_restarts: usize,
    pub seed: u64,
}

impl TryFrom<LsLanczosConfig> for LanczosConfig {
    type Error = FfiError;
    fn try_from(c: LsLanczosConfig) -> FfiResult<Self> {
        Ok(Self {
            num_eigenvalues: c.num_eigenvalues,
            target: parse_eigen_target(c.target)?,
            ncv: if c.ncv == 0 { None } else { Some(c.ncv) },
            tol: c.tol,
            max_restarts: c.max_restarts,
            seed: c.seed,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_lanczos_config_default(num_eigenvalues: usize) -> LsLanczosConfig {
    let d = LanczosConfig::default();
    LsLanczosConfig {
        num_eigenvalues,
        target: LS_EIG_LARGEST_MAGNITUDE,
        ncv: 0,
        tol: d.tol,
        max_restarts: d.max_restarts,
        seed: d.seed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsArnoldiConfig {
    pub num_eigenvalues: usize,
    pub target: LsNonSymEigenTarget,
    pub ncv: usize,
    pub tol: f64,
    pub max_restarts: usize,
    pub seed: u64,
}

impl TryFrom<LsArnoldiConfig> for ArnoldiConfig {
    type Error = FfiError;
    fn try_from(c: LsArnoldiConfig) -> FfiResult<Self> {
        Ok(Self {
            num_eigenvalues: c.num_eigenvalues,
            target: parse_nonsym_eigen_target(c.target)?,
            ncv: if c.ncv == 0 { None } else { Some(c.ncv) },
            tol: c.tol,
            max_restarts: c.max_restarts,
            seed: c.seed,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_arnoldi_config_default(num_eigenvalues: usize) -> LsArnoldiConfig {
    let d = ArnoldiConfig::default();
    LsArnoldiConfig {
        num_eigenvalues,
        target: LS_NSEIG_LARGEST_MAGNITUDE,
        ncv: 0,
        tol: d.tol,
        max_restarts: d.max_restarts,
        seed: d.seed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsRsvdConfig {
    pub rank: usize,
    pub oversampling: usize,
    pub power_iters: usize,
    pub seed: u64,
}

impl From<LsRsvdConfig> for RsvdConfig {
    fn from(c: LsRsvdConfig) -> Self {
        Self {
            rank: c.rank,
            oversampling: c.oversampling,
            power_iters: c.power_iters,
            seed: c.seed,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_rsvd_config_default(rank: usize) -> LsRsvdConfig {
    let d = RsvdConfig::new(rank);
    LsRsvdConfig {
        rank: d.rank,
        oversampling: d.oversampling,
        power_iters: d.power_iters,
        seed: d.seed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsIlukConfig {
    pub fill_level: usize,
    pub ordering: LsOrdering,
    pub use_par_factor: c_int,
    pub par_sweeps: usize,
    pub diag_shift: f64,
}

impl TryFrom<LsIlukConfig> for IlukConfig {
    type Error = FfiError;
    fn try_from(c: LsIlukConfig) -> FfiResult<Self> {
        Ok(Self {
            fill_level: c.fill_level,
            ordering: parse_ordering(c.ordering)?,
            use_par_factor: c.use_par_factor != 0,
            par_sweeps: c.par_sweeps,
            diag_shift: c.diag_shift,
        })
    }
}

impl TryFrom<LsIlukConfig> for IckConfig {
    type Error = FfiError;
    fn try_from(c: LsIlukConfig) -> FfiResult<Self> {
        Ok(Self {
            fill_level: c.fill_level,
            ordering: parse_ordering(c.ordering)?,
            use_par_factor: c.use_par_factor != 0,
            par_sweeps: c.par_sweeps,
            diag_shift: c.diag_shift,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_iluk_config_default() -> LsIlukConfig {
    let d = IlukConfig::default();
    LsIlukConfig {
        fill_level: d.fill_level,
        ordering: LS_ORDERING_NATURAL,
        use_par_factor: i32::from(d.use_par_factor),
        par_sweeps: d.par_sweeps,
        diag_shift: d.diag_shift,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsIlutConfig {
    pub drop_tol: f64,
    pub max_fill_per_row: usize,
    pub pivot_tol: f64,
    pub ordering: LsOrdering,
    pub equilibration: LsEquilibrationMethod,
}

impl TryFrom<LsIlutConfig> for IlutConfig {
    type Error = FfiError;
    fn try_from(c: LsIlutConfig) -> FfiResult<Self> {
        Ok(Self {
            drop_tol: c.drop_tol,
            max_fill_per_row: c.max_fill_per_row,
            pivot_tol: c.pivot_tol,
            ordering: parse_ordering(c.ordering)?,
            equilibration: parse_equil_method(c.equilibration)?,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_ilut_config_default() -> LsIlutConfig {
    let d = IlutConfig::default();
    LsIlutConfig {
        drop_tol: d.drop_tol,
        max_fill_per_row: d.max_fill_per_row,
        pivot_tol: d.pivot_tol,
        ordering: LS_ORDERING_NATURAL,
        equilibration: LS_EQUIL_NONE,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsParIluConfig {
    pub sweeps: usize,
    pub jacobi_apply_sweeps: usize,
    pub diag_shift: f64,
    pub ordering: LsOrdering,
}

impl TryFrom<LsParIluConfig> for ParIluConfig {
    type Error = FfiError;
    fn try_from(c: LsParIluConfig) -> FfiResult<Self> {
        Ok(Self {
            sweeps: c.sweeps,
            apply_mode: if c.jacobi_apply_sweeps == 0 {
                ParIluApplyMode::ExactSpTrsv
            } else {
                ParIluApplyMode::JacobiIter {
                    sweeps: c.jacobi_apply_sweeps,
                }
            },
            diag_shift: c.diag_shift,
            ordering: parse_ordering(c.ordering)?,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_par_ilu_config_default() -> LsParIluConfig {
    let d = ParIluConfig::default();
    LsParIluConfig {
        sweeps: d.sweeps,
        jacobi_apply_sweeps: 0,
        diag_shift: d.diag_shift,
        ordering: LS_ORDERING_NATURAL,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsSpaiConfig {
    pub power_of_a: usize,
    pub regularization: f64,
}

impl From<LsSpaiConfig> for SpaiConfig {
    fn from(c: LsSpaiConfig) -> Self {
        Self {
            pattern: if c.power_of_a <= 1 {
                SpaiPattern::SparsityOfA
            } else {
                SpaiPattern::PowerOfA(c.power_of_a)
            },
            regularization: c.regularization,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_spai_config_default() -> LsSpaiConfig {
    let d = SpaiConfig::default();
    LsSpaiConfig {
        power_of_a: 1,
        regularization: d.regularization,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsAinvConfig {
    pub drop_tol: f64,
    pub max_nnz_per_col: usize,
    pub symmetric: c_int,
    pub ordering: LsOrdering,
}

impl TryFrom<LsAinvConfig> for AinvConfig {
    type Error = FfiError;
    fn try_from(c: LsAinvConfig) -> FfiResult<Self> {
        Ok(Self {
            drop_tol: c.drop_tol,
            max_nnz_per_col: c.max_nnz_per_col,
            symmetric: c.symmetric != 0,
            ordering: parse_ordering(c.ordering)?,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_ainv_config_default() -> LsAinvConfig {
    let d = AinvConfig::default();
    LsAinvConfig {
        drop_tol: d.drop_tol,
        max_nnz_per_col: d.max_nnz_per_col,
        symmetric: i32::from(d.symmetric),
        ordering: LS_ORDERING_NATURAL,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsEquilibrationConfig {
    pub method: LsEquilibrationMethod,
    pub max_iters: usize,
    pub tol: f64,
    pub symmetric: c_int,
}

impl TryFrom<LsEquilibrationConfig> for EquilibrationConfig {
    type Error = FfiError;
    fn try_from(c: LsEquilibrationConfig) -> FfiResult<Self> {
        Ok(Self {
            method: parse_equil_method(c.method)?,
            max_iters: c.max_iters,
            tol: c.tol,
            symmetric: c.symmetric != 0,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_equilibration_config_default() -> LsEquilibrationConfig {
    let d = EquilibrationConfig::default();
    LsEquilibrationConfig {
        method: LS_EQUIL_RUIZ_INF,
        max_iters: d.max_iters,
        tol: d.tol,
        symmetric: i32::from(d.symmetric),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsSqrtmConfig {
    pub max_iters: usize,
    pub tol: f64,
    pub determinantal_scaling: c_int,
}

impl From<LsSqrtmConfig> for SqrtmConfig {
    fn from(c: LsSqrtmConfig) -> Self {
        Self {
            max_iters: c.max_iters,
            tol: c.tol,
            determinantal_scaling: c.determinantal_scaling != 0,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_sqrtm_config_default() -> LsSqrtmConfig {
    let d = SqrtmConfig::default();
    LsSqrtmConfig {
        max_iters: d.max_iters,
        tol: d.tol,
        determinantal_scaling: i32::from(d.determinantal_scaling),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsPolarConfig {
    pub max_iters: usize,
    pub tol: f64,
    pub initial_lower_bound: f64,
}

impl From<LsPolarConfig> for PolarConfig {
    fn from(c: LsPolarConfig) -> Self {
        Self {
            max_iters: c.max_iters,
            tol: c.tol,
            initial_lower_bound: c.initial_lower_bound,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_polar_config_default() -> LsPolarConfig {
    let d = PolarConfig::default();
    LsPolarConfig {
        max_iters: d.max_iters,
        tol: d.tol,
        initial_lower_bound: d.initial_lower_bound,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsExpmvConfig {
    pub krylov_dim: usize,
    pub tol: f64,
    pub max_substeps: usize,
    pub norm_hint: f64,
}

impl From<LsExpmvConfig> for ExpmvConfig {
    fn from(c: LsExpmvConfig) -> Self {
        Self {
            krylov_dim: c.krylov_dim,
            tol: c.tol,
            max_substeps: c.max_substeps,
            norm_hint: c.norm_hint,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_expmv_config_default() -> LsExpmvConfig {
    let d = ExpmvConfig::default();
    LsExpmvConfig {
        krylov_dim: d.krylov_dim,
        tol: d.tol,
        max_substeps: d.max_substeps,
        norm_hint: d.norm_hint,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsExpmvReport {
    pub substeps: usize,
    pub matvecs: usize,
    pub error_estimate: f64,
    pub converged: c_int,
}

// --- Tier 14: Control Theory, Matrix Equations & Sparse Low-Rank Solvers ---

pub type LsCareMethod = i32;
pub const LS_CARE_AUTO: LsCareMethod = 0;
pub const LS_CARE_SCHUR: LsCareMethod = 1;
pub const LS_CARE_SIGN_FUNCTION: LsCareMethod = 2;

pub fn parse_care_method(v: LsCareMethod) -> FfiResult<CareMethod> {
    match v {
        LS_CARE_AUTO => Ok(CareMethod::Auto),
        LS_CARE_SCHUR => Ok(CareMethod::Schur),
        LS_CARE_SIGN_FUNCTION => Ok(CareMethod::SignFunction),
        _ => Err(FfiError::invalid(format!("invalid ls_care_method_t: {v}"))),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsRiccatiConfig {
    pub care_method: LsCareMethod,
    pub tol: f64,
    pub max_iters: usize,
    pub newton_polish_steps: usize,
}

impl TryFrom<LsRiccatiConfig> for RiccatiConfig {
    type Error = FfiError;
    fn try_from(c: LsRiccatiConfig) -> FfiResult<Self> {
        Ok(Self {
            care_method: parse_care_method(c.care_method)?,
            tol: c.tol,
            max_iters: c.max_iters,
            newton_polish_steps: c.newton_polish_steps,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_riccati_config_default() -> LsRiccatiConfig {
    let d = RiccatiConfig::default();
    LsRiccatiConfig {
        care_method: LS_CARE_AUTO,
        tol: d.tol,
        max_iters: d.max_iters,
        newton_polish_steps: d.newton_polish_steps,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsRiccatiReport {
    pub residual_norm: f64,
    pub iterations: usize,
    pub converged: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsLogmConfig {
    pub max_sqrt_steps: usize,
    pub theta: f64,
    pub sqrt_tol: f64,
    pub sqrt_max_iters: usize,
}

impl From<LsLogmConfig> for LogmConfig {
    fn from(c: LsLogmConfig) -> Self {
        Self {
            max_sqrt_steps: c.max_sqrt_steps,
            theta: c.theta,
            sqrt_tol: c.sqrt_tol,
            sqrt_max_iters: c.sqrt_max_iters,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_logm_config_default() -> LsLogmConfig {
    let d = LogmConfig::default();
    LsLogmConfig {
        max_sqrt_steps: d.max_sqrt_steps,
        theta: d.theta,
        sqrt_tol: d.sqrt_tol,
        sqrt_max_iters: d.sqrt_max_iters,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsEksmConfig {
    pub tol: f64,
    pub max_iters: usize,
    pub trunc_tol: f64,
    pub max_rank: usize,
    pub symmetric_negative_definite: c_int,
    pub ordering: LsOrdering,
}

impl TryFrom<LsEksmConfig> for EksmConfig {
    type Error = FfiError;
    fn try_from(c: LsEksmConfig) -> FfiResult<Self> {
        Ok(Self {
            tol: c.tol,
            max_iters: c.max_iters,
            trunc_tol: c.trunc_tol,
            max_rank: c.max_rank,
            symmetric_negative_definite: c.symmetric_negative_definite != 0,
            ordering: parse_ordering(c.ordering)?,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_eksm_config_default() -> LsEksmConfig {
    let d = EksmConfig::default();
    LsEksmConfig {
        tol: d.tol,
        max_iters: d.max_iters,
        trunc_tol: d.trunc_tol,
        max_rank: d.max_rank,
        symmetric_negative_definite: i32::from(d.symmetric_negative_definite),
        ordering: LS_ORDERING_AMD,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsAdiConfig {
    pub tol: f64,
    pub max_iters: usize,
    pub num_auto_shifts: usize,
    pub trunc_tol: f64,
    pub max_rank: usize,
    pub symmetric_negative_definite: c_int,
    pub ordering: LsOrdering,
}

impl LsAdiConfig {
    pub fn into_core(self, shifts: Vec<f64>) -> FfiResult<LowRankAdiConfig> {
        Ok(LowRankAdiConfig {
            tol: self.tol,
            max_iters: self.max_iters,
            shifts,
            num_auto_shifts: self.num_auto_shifts,
            trunc_tol: self.trunc_tol,
            max_rank: self.max_rank,
            symmetric_negative_definite: self.symmetric_negative_definite != 0,
            ordering: parse_ordering(self.ordering)?,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_adi_config_default() -> LsAdiConfig {
    let d = LowRankAdiConfig::default();
    LsAdiConfig {
        tol: d.tol,
        max_iters: d.max_iters,
        num_auto_shifts: d.num_auto_shifts,
        trunc_tol: d.trunc_tol,
        max_rank: d.max_rank,
        symmetric_negative_definite: i32::from(d.symmetric_negative_definite),
        ordering: LS_ORDERING_AMD,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsLowRankReport {
    pub residual_norm: f64,
    pub iterations: usize,
    pub rank: usize,
    pub converged: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsGpuBufferDesc {
    pub kind: LsGpuMemoryKind,
    pub device_id: i32,
    pub handle: u64,
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

impl From<GpuBufferDesc> for LsGpuBufferDesc {
    fn from(d: GpuBufferDesc) -> Self {
        Self {
            kind: match d.kind {
                GpuMemoryKind::CudaDevicePtr => LS_GPU_MEM_CUDA_PTR,
                GpuMemoryKind::WgpuBuffer => LS_GPU_MEM_WGPU_BUFFER,
                GpuMemoryKind::VulkanBuffer => LS_GPU_MEM_VULKAN_BUFFER,
            },
            device_id: d.device_id,
            handle: d.handle,
            offset_bytes: d.offset_bytes,
            size_bytes: d.size_bytes,
        }
    }
}

// --- Tier 15 POD structs & enums ---

pub type LsSchurFactorKind = i32;
pub const LS_SCHUR_CHOLESKY: LsSchurFactorKind = 0;
pub const LS_SCHUR_LDLT: LsSchurFactorKind = 1;
pub const LS_SCHUR_LU: LsSchurFactorKind = 2;

pub fn parse_schur_factor_kind(v: LsSchurFactorKind) -> FfiResult<SchurFactorKind> {
    match v {
        LS_SCHUR_CHOLESKY => Ok(SchurFactorKind::Cholesky),
        LS_SCHUR_LDLT => Ok(SchurFactorKind::Ldlt),
        LS_SCHUR_LU => Ok(SchurFactorKind::Lu),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_schur_factor_kind_t value: {v}"
        ))),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsMemoryEstimate {
    pub host_bytes: usize,
    pub device_bytes: usize,
    pub factor_bytes: usize,
    pub workspace_bytes: usize,
}

impl From<MemoryEstimate> for LsMemoryEstimate {
    fn from(m: MemoryEstimate) -> Self {
        Self {
            host_bytes: m.host_bytes,
            device_bytes: m.device_bytes,
            factor_bytes: m.factor_bytes,
            workspace_bytes: m.workspace_bytes,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsLogDetResult {
    pub sign: f64,
    pub log_abs_det: f64,
}

impl From<LogDetResult> for LsLogDetResult {
    fn from(r: LogDetResult) -> Self {
        Self {
            sign: r.sign,
            log_abs_det: r.log_abs_det,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsIrConfig {
    pub max_steps: usize,
    pub rtol: f64,
}

impl LsIrConfig {
    pub fn to_core(&self) -> IrConfig {
        IrConfig {
            max_steps: self.max_steps,
            rtol: self.rtol,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_ir_config_default() -> LsIrConfig {
    let d = IrConfig::default();
    LsIrConfig {
        max_steps: d.max_steps,
        rtol: d.rtol,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsIrReport {
    pub steps: usize,
    pub initial_rel_residual: f64,
    pub final_rel_residual: f64,
    pub converged: c_int,
}

impl From<IrReport> for LsIrReport {
    fn from(r: IrReport) -> Self {
        Self {
            steps: r.steps,
            initial_rel_residual: r.initial_rel_residual,
            final_rel_residual: r.final_rel_residual,
            converged: c_int::from(r.converged),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsHybridMemoryConfig {
    pub device_memory_limit_bytes: usize,
    pub enable_hybrid_mode: c_int,
}

impl LsHybridMemoryConfig {
    pub fn to_core(&self) -> HybridMemoryConfig {
        HybridMemoryConfig {
            device_memory_limit_bytes: self.device_memory_limit_bytes,
            enable_hybrid_mode: self.enable_hybrid_mode != 0,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_hybrid_memory_config_default() -> LsHybridMemoryConfig {
    let d = HybridMemoryConfig::default();
    LsHybridMemoryConfig {
        device_memory_limit_bytes: d.device_memory_limit_bytes,
        enable_hybrid_mode: c_int::from(d.enable_hybrid_mode),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsHybridStats {
    pub used_hybrid_mode: c_int,
    pub num_slabs: usize,
    pub peak_device_bytes: usize,
    pub host_staged_bytes: usize,
}

impl From<HybridStats> for LsHybridStats {
    fn from(s: HybridStats) -> Self {
        Self {
            used_hybrid_mode: c_int::from(s.used_hybrid_mode),
            num_slabs: s.num_slabs,
            peak_device_bytes: s.peak_device_bytes,
            host_staged_bytes: s.host_staged_bytes,
        }
    }
}

// --- Tier 16 POD structs & enums ---

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsSellCsConfig {
    pub slice_size: usize,
    pub sigma: usize,
}

impl From<LsSellCsConfig> for SellCsConfig {
    fn from(c: LsSellCsConfig) -> Self {
        Self {
            slice_size: c.slice_size,
            sigma: c.sigma,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_sellcs_config_default() -> LsSellCsConfig {
    let d = SellCsConfig::default();
    LsSellCsConfig {
        slice_size: d.slice_size,
        sigma: d.sigma,
    }
}

pub type LsSchwarzVariant = i32;
pub const LS_SCHWARZ_RESTRICTED: LsSchwarzVariant = 0;
pub const LS_SCHWARZ_ADDITIVE: LsSchwarzVariant = 1;
pub const LS_SCHWARZ_SCALED_ADDITIVE: LsSchwarzVariant = 2;

pub fn parse_schwarz_variant(v: LsSchwarzVariant) -> FfiResult<SchwarzVariant> {
    match v {
        LS_SCHWARZ_RESTRICTED => Ok(SchwarzVariant::Restricted),
        LS_SCHWARZ_ADDITIVE => Ok(SchwarzVariant::Additive),
        LS_SCHWARZ_SCALED_ADDITIVE => Ok(SchwarzVariant::ScaledAdditive),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_schwarz_variant_t value: {v}"
        ))),
    }
}

pub type LsLocalSolverKind = i32;
pub const LS_LOCAL_SOLVER_AUTO: LsLocalSolverKind = 0;
pub const LS_LOCAL_SOLVER_CHOLESKY: LsLocalSolverKind = 1;
pub const LS_LOCAL_SOLVER_LU: LsLocalSolverKind = 2;

pub fn parse_local_solver_kind(v: LsLocalSolverKind) -> FfiResult<LocalSolverKind> {
    match v {
        LS_LOCAL_SOLVER_AUTO => Ok(LocalSolverKind::Auto),
        LS_LOCAL_SOLVER_CHOLESKY => Ok(LocalSolverKind::Cholesky),
        LS_LOCAL_SOLVER_LU => Ok(LocalSolverKind::Lu),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_local_solver_kind_t value: {v}"
        ))),
    }
}

pub type LsCoarseSpaceKind = i32;
pub const LS_COARSE_NONE: LsCoarseSpaceKind = 0;
pub const LS_COARSE_NICOLAIDES: LsCoarseSpaceKind = 1;
pub const LS_COARSE_SPECTRAL: LsCoarseSpaceKind = 2;
pub const LS_COARSE_SCHUR_INTERFACE: LsCoarseSpaceKind = 3;

pub fn parse_coarse_space_kind(v: LsCoarseSpaceKind) -> FfiResult<CoarseSpaceKind> {
    match v {
        LS_COARSE_NONE => Ok(CoarseSpaceKind::None),
        LS_COARSE_NICOLAIDES => Ok(CoarseSpaceKind::Nicolaides),
        LS_COARSE_SPECTRAL => Ok(CoarseSpaceKind::Spectral),
        LS_COARSE_SCHUR_INTERFACE => Ok(CoarseSpaceKind::SchurInterface),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_coarse_space_kind_t value: {v}"
        ))),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsSchwarzConfig {
    pub num_subdomains: usize,
    pub overlap: usize,
    pub variant: LsSchwarzVariant,
    pub local_solver: LsLocalSolverKind,
    pub coarse_space: LsCoarseSpaceKind,
    pub coarse_modes_per_subdomain: usize,
    pub multiplicative_coarse: c_int,
    pub use_gpu_batched: c_int,
}

impl TryFrom<LsSchwarzConfig> for SchwarzConfig {
    type Error = FfiError;
    fn try_from(c: LsSchwarzConfig) -> FfiResult<Self> {
        Ok(Self {
            num_subdomains: c.num_subdomains,
            overlap: c.overlap,
            variant: parse_schwarz_variant(c.variant)?,
            local_solver: parse_local_solver_kind(c.local_solver)?,
            coarse_space: parse_coarse_space_kind(c.coarse_space)?,
            coarse_modes_per_subdomain: c.coarse_modes_per_subdomain,
            multiplicative_coarse: c.multiplicative_coarse != 0,
            use_gpu_batched: c.use_gpu_batched != 0,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_schwarz_config_default() -> LsSchwarzConfig {
    let d = SchwarzConfig::default();
    LsSchwarzConfig {
        num_subdomains: d.num_subdomains,
        overlap: d.overlap,
        variant: match d.variant {
            SchwarzVariant::Restricted => LS_SCHWARZ_RESTRICTED,
            SchwarzVariant::Additive => LS_SCHWARZ_ADDITIVE,
            SchwarzVariant::ScaledAdditive => LS_SCHWARZ_SCALED_ADDITIVE,
        },
        local_solver: match d.local_solver {
            LocalSolverKind::Auto => LS_LOCAL_SOLVER_AUTO,
            LocalSolverKind::Cholesky => LS_LOCAL_SOLVER_CHOLESKY,
            LocalSolverKind::Lu => LS_LOCAL_SOLVER_LU,
        },
        coarse_space: match d.coarse_space {
            CoarseSpaceKind::None => LS_COARSE_NONE,
            CoarseSpaceKind::Nicolaides => LS_COARSE_NICOLAIDES,
            CoarseSpaceKind::Spectral => LS_COARSE_SPECTRAL,
            CoarseSpaceKind::SchurInterface => LS_COARSE_SCHUR_INTERFACE,
        },
        coarse_modes_per_subdomain: d.coarse_modes_per_subdomain,
        multiplicative_coarse: c_int::from(d.multiplicative_coarse),
        use_gpu_batched: c_int::from(d.use_gpu_batched),
    }
}

// ============================================================================
// Tier 17: GPU Nonlinear Least-Squares, JFNK, Anderson Acceleration, ADMM QP
// ============================================================================

pub type LsRobustLossKind = i32;
pub const LS_LOSS_TRIVIAL: LsRobustLossKind = 0;
pub const LS_LOSS_HUBER: LsRobustLossKind = 1;
pub const LS_LOSS_CAUCHY: LsRobustLossKind = 2;
pub const LS_LOSS_SOFT_L1: LsRobustLossKind = 3;
pub const LS_LOSS_ARCTAN: LsRobustLossKind = 4;
pub const LS_LOSS_TUKEY: LsRobustLossKind = 5;

pub fn parse_robust_loss(kind: LsRobustLossKind, delta: f64) -> FfiResult<RobustLoss> {
    match kind {
        LS_LOSS_TRIVIAL => Ok(RobustLoss::Trivial),
        LS_LOSS_HUBER => Ok(RobustLoss::Huber(delta)),
        LS_LOSS_CAUCHY => Ok(RobustLoss::Cauchy(delta)),
        LS_LOSS_SOFT_L1 => Ok(RobustLoss::SoftL1(delta)),
        LS_LOSS_ARCTAN => Ok(RobustLoss::Arctan(delta)),
        LS_LOSS_TUKEY => Ok(RobustLoss::Tukey(delta)),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_robust_loss_kind_t value: {kind}"
        ))),
    }
}

pub type LsNllsLinearSolver = i32;
pub const LS_NLLS_LINEAR_AUTO: LsNllsLinearSolver = 0;
pub const LS_NLLS_LINEAR_DENSE_CHOLESKY: LsNllsLinearSolver = 1;
pub const LS_NLLS_LINEAR_DENSE_QR: LsNllsLinearSolver = 2;
pub const LS_NLLS_LINEAR_SPARSE_CHOLESKY: LsNllsLinearSolver = 3;
pub const LS_NLLS_LINEAR_SPARSE_QR: LsNllsLinearSolver = 4;
pub const LS_NLLS_LINEAR_LSQR: LsNllsLinearSolver = 5;
pub const LS_NLLS_LINEAR_LSMR: LsNllsLinearSolver = 6;

pub fn parse_nlls_linear_solver(v: LsNllsLinearSolver) -> FfiResult<NllsLinearSolver> {
    match v {
        LS_NLLS_LINEAR_AUTO => Ok(NllsLinearSolver::Auto),
        LS_NLLS_LINEAR_DENSE_CHOLESKY => Ok(NllsLinearSolver::DenseCholesky),
        LS_NLLS_LINEAR_DENSE_QR => Ok(NllsLinearSolver::DenseQr),
        LS_NLLS_LINEAR_SPARSE_CHOLESKY => Ok(NllsLinearSolver::SparseCholesky),
        LS_NLLS_LINEAR_SPARSE_QR => Ok(NllsLinearSolver::SparseQr),
        LS_NLLS_LINEAR_LSQR => Ok(NllsLinearSolver::Lsqr),
        LS_NLLS_LINEAR_LSMR => Ok(NllsLinearSolver::Lsmr),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_nlls_linear_solver_t value: {v}"
        ))),
    }
}

pub type LsNllsTermination = i32;
pub const LS_NLLS_TERM_GRAD_TOL: LsNllsTermination = 0;
pub const LS_NLLS_TERM_STEP_TOL: LsNllsTermination = 1;
pub const LS_NLLS_TERM_COST_TOL: LsNllsTermination = 2;
pub const LS_NLLS_TERM_MAX_ITERS: LsNllsTermination = 3;
pub const LS_NLLS_TERM_NUMERICAL_FAILURE: LsNllsTermination = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsLmConfig {
    pub max_iters: usize,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub cost_tol: f64,
    pub initial_lambda: f64,
    pub min_lambda: f64,
    pub max_lambda: f64,
    pub max_inner_rejections: usize,
    pub jacobi_scaling: c_int,
    pub min_diagonal: f64,
    pub max_diagonal: f64,
    pub loss_kind: LsRobustLossKind,
    pub loss_delta: f64,
    pub linear_solver: LsNllsLinearSolver,
    pub ordering: LsOrdering,
    pub linear_rtol: f64,
    pub linear_max_iters: usize,
}

impl TryFrom<LsLmConfig> for LmConfig {
    type Error = FfiError;
    fn try_from(c: LsLmConfig) -> FfiResult<Self> {
        Ok(Self {
            max_iters: c.max_iters,
            grad_tol: c.grad_tol,
            step_tol: c.step_tol,
            cost_tol: c.cost_tol,
            initial_lambda: c.initial_lambda,
            min_lambda: c.min_lambda,
            max_lambda: c.max_lambda,
            max_inner_rejections: c.max_inner_rejections,
            jacobi_scaling: c.jacobi_scaling != 0,
            min_diagonal: c.min_diagonal,
            max_diagonal: c.max_diagonal,
            loss: parse_robust_loss(c.loss_kind, c.loss_delta)?,
            linear_solver: parse_nlls_linear_solver(c.linear_solver)?,
            ordering: parse_ordering(c.ordering)?,
            linear_rtol: c.linear_rtol,
            linear_max_iters: c.linear_max_iters,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_lm_config_default() -> LsLmConfig {
    let d = LmConfig::default();
    LsLmConfig {
        max_iters: d.max_iters,
        grad_tol: d.grad_tol,
        step_tol: d.step_tol,
        cost_tol: d.cost_tol,
        initial_lambda: d.initial_lambda,
        min_lambda: d.min_lambda,
        max_lambda: d.max_lambda,
        max_inner_rejections: d.max_inner_rejections,
        jacobi_scaling: c_int::from(d.jacobi_scaling),
        min_diagonal: d.min_diagonal,
        max_diagonal: d.max_diagonal,
        loss_kind: LS_LOSS_TRIVIAL,
        loss_delta: 1.0,
        linear_solver: LS_NLLS_LINEAR_AUTO,
        ordering: LS_ORDERING_AMD,
        linear_rtol: d.linear_rtol,
        linear_max_iters: d.linear_max_iters,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsDoglegConfig {
    pub max_iters: usize,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub cost_tol: f64,
    pub initial_radius: f64,
    pub min_radius: f64,
    pub max_radius: f64,
    pub eta: f64,
    pub max_inner_rejections: usize,
    pub gn_reg: f64,
    pub jacobi_scaling: c_int,
    pub min_diagonal: f64,
    pub max_diagonal: f64,
    pub loss_kind: LsRobustLossKind,
    pub loss_delta: f64,
    pub linear_solver: LsNllsLinearSolver,
    pub ordering: LsOrdering,
    pub linear_rtol: f64,
    pub linear_max_iters: usize,
}

impl TryFrom<LsDoglegConfig> for DoglegConfig {
    type Error = FfiError;
    fn try_from(c: LsDoglegConfig) -> FfiResult<Self> {
        Ok(Self {
            max_iters: c.max_iters,
            grad_tol: c.grad_tol,
            step_tol: c.step_tol,
            cost_tol: c.cost_tol,
            initial_radius: c.initial_radius,
            min_radius: c.min_radius,
            max_radius: c.max_radius,
            eta: c.eta,
            max_inner_rejections: c.max_inner_rejections,
            gn_reg: c.gn_reg,
            jacobi_scaling: c.jacobi_scaling != 0,
            min_diagonal: c.min_diagonal,
            max_diagonal: c.max_diagonal,
            loss: parse_robust_loss(c.loss_kind, c.loss_delta)?,
            linear_solver: parse_nlls_linear_solver(c.linear_solver)?,
            ordering: parse_ordering(c.ordering)?,
            linear_rtol: c.linear_rtol,
            linear_max_iters: c.linear_max_iters,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_dogleg_config_default() -> LsDoglegConfig {
    let d = DoglegConfig::default();
    LsDoglegConfig {
        max_iters: d.max_iters,
        grad_tol: d.grad_tol,
        step_tol: d.step_tol,
        cost_tol: d.cost_tol,
        initial_radius: d.initial_radius,
        min_radius: d.min_radius,
        max_radius: d.max_radius,
        eta: d.eta,
        max_inner_rejections: d.max_inner_rejections,
        gn_reg: d.gn_reg,
        jacobi_scaling: c_int::from(d.jacobi_scaling),
        min_diagonal: d.min_diagonal,
        max_diagonal: d.max_diagonal,
        loss_kind: LS_LOSS_TRIVIAL,
        loss_delta: 1.0,
        linear_solver: LS_NLLS_LINEAR_AUTO,
        ordering: LS_ORDERING_AMD,
        linear_rtol: d.linear_rtol,
        linear_max_iters: d.linear_max_iters,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsNllsReport {
    pub converged: c_int,
    pub termination: LsNllsTermination,
    pub iterations: usize,
    pub residual_evals: usize,
    pub jacobian_evals: usize,
    pub linear_solves: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
    pub grad_norm: f64,
    pub final_trust_param: f64,
}

impl From<NllsReport> for LsNllsReport {
    fn from(r: NllsReport) -> Self {
        Self {
            converged: c_int::from(r.converged),
            termination: match r.termination {
                NllsTermination::GradientTol => LS_NLLS_TERM_GRAD_TOL,
                NllsTermination::StepTol => LS_NLLS_TERM_STEP_TOL,
                NllsTermination::CostTol => LS_NLLS_TERM_COST_TOL,
                NllsTermination::MaxIters => LS_NLLS_TERM_MAX_ITERS,
                NllsTermination::NumericalFailure => LS_NLLS_TERM_NUMERICAL_FAILURE,
            },
            iterations: r.iterations,
            residual_evals: r.residual_evals,
            jacobian_evals: r.jacobian_evals,
            linear_solves: r.linear_solves,
            initial_cost: r.initial_cost,
            final_cost: r.final_cost,
            grad_norm: r.grad_norm,
            final_trust_param: r.final_trust_param,
        }
    }
}

pub type LsForcingStrategy = i32;
pub const LS_FORCING_FIXED: LsForcingStrategy = 0;
pub const LS_FORCING_CHOICE1: LsForcingStrategy = 1;
pub const LS_FORCING_CHOICE2: LsForcingStrategy = 2;

pub type LsJfnkKrylov = i32;
pub const LS_JFNK_GMRES: LsJfnkKrylov = 0;
pub const LS_JFNK_FGMRES: LsJfnkKrylov = 1;
pub const LS_JFNK_BICGSTAB: LsJfnkKrylov = 2;

pub type LsFdScheme = i32;
pub const LS_FD_FORWARD: LsFdScheme = 0;
pub const LS_FD_CENTRAL: LsFdScheme = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsJfnkConfig {
    pub max_iters: usize,
    pub atol: f64,
    pub rtol: f64,
    pub step_tol: f64,
    pub forcing_strategy: LsForcingStrategy,
    pub forcing_eta_0: f64,
    pub forcing_eta_max: f64,
    pub forcing_gamma: f64,
    pub forcing_alpha: f64,
    pub krylov_method: LsJfnkKrylov,
    pub krylov_restart: usize,
    pub max_krylov_iters: usize,
    pub fd_scheme: LsFdScheme,
    pub fd_eps: f64,
    pub max_line_search_steps: usize,
    pub armijo_c1: f64,
    pub min_alpha: f64,
    pub precond_refresh_interval: usize,
}

impl TryFrom<LsJfnkConfig> for JfnkConfig {
    type Error = FfiError;
    fn try_from(c: LsJfnkConfig) -> FfiResult<Self> {
        let forcing = match c.forcing_strategy {
            LS_FORCING_FIXED => ForcingStrategy::Fixed(c.forcing_eta_0),
            LS_FORCING_CHOICE1 => ForcingStrategy::Choice1 {
                eta_max: c.forcing_eta_max,
                eta_0: c.forcing_eta_0,
            },
            LS_FORCING_CHOICE2 => ForcingStrategy::Choice2 {
                gamma: c.forcing_gamma,
                alpha: c.forcing_alpha,
                eta_max: c.forcing_eta_max,
                eta_0: c.forcing_eta_0,
            },
            v => {
                return Err(FfiError::invalid(format!(
                    "invalid ls_forcing_strategy_t value: {v}"
                )));
            }
        };
        let krylov = match c.krylov_method {
            LS_JFNK_GMRES => JfnkKrylovMethod::Gmres {
                restart: c.krylov_restart.max(1),
            },
            LS_JFNK_FGMRES => JfnkKrylovMethod::Fgmres {
                restart: c.krylov_restart.max(1),
            },
            LS_JFNK_BICGSTAB => JfnkKrylovMethod::BiCgStab,
            v => {
                return Err(FfiError::invalid(format!(
                    "invalid ls_jfnk_krylov_t value: {v}"
                )));
            }
        };
        let fd_scheme = match c.fd_scheme {
            LS_FD_FORWARD => FiniteDiffScheme::Forward,
            LS_FD_CENTRAL => FiniteDiffScheme::Central,
            v => {
                return Err(FfiError::invalid(format!(
                    "invalid ls_fd_scheme_t value: {v}"
                )));
            }
        };
        Ok(Self {
            max_iters: c.max_iters,
            atol: c.atol,
            rtol: c.rtol,
            step_tol: c.step_tol,
            forcing,
            krylov,
            max_krylov_iters: c.max_krylov_iters,
            fd_scheme,
            fd_eps: if c.fd_eps > 0.0 { Some(c.fd_eps) } else { None },
            max_line_search_steps: c.max_line_search_steps,
            armijo_c1: c.armijo_c1,
            min_alpha: c.min_alpha,
            precond_refresh_interval: c.precond_refresh_interval,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_jfnk_config_default() -> LsJfnkConfig {
    let d = JfnkConfig::default();
    LsJfnkConfig {
        max_iters: d.max_iters,
        atol: d.atol,
        rtol: d.rtol,
        step_tol: d.step_tol,
        forcing_strategy: LS_FORCING_CHOICE2,
        forcing_eta_0: 0.5,
        forcing_eta_max: 0.9,
        forcing_gamma: 0.9,
        forcing_alpha: 2.0,
        krylov_method: LS_JFNK_GMRES,
        krylov_restart: 30,
        max_krylov_iters: d.max_krylov_iters,
        fd_scheme: LS_FD_FORWARD,
        fd_eps: 0.0,
        max_line_search_steps: d.max_line_search_steps,
        armijo_c1: d.armijo_c1,
        min_alpha: d.min_alpha,
        precond_refresh_interval: d.precond_refresh_interval,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsJfnkReport {
    pub converged: c_int,
    pub iterations: usize,
    pub function_evals: usize,
    pub jvp_evals: usize,
    pub linear_iters: usize,
    pub initial_residual: f64,
    pub final_residual: f64,
    pub final_step_norm: f64,
}

impl From<JfnkReport> for LsJfnkReport {
    fn from(r: JfnkReport) -> Self {
        Self {
            converged: c_int::from(r.converged),
            iterations: r.iterations,
            function_evals: r.function_evals,
            jvp_evals: r.jvp_evals,
            linear_iters: r.linear_iters,
            initial_residual: r.initial_residual,
            final_residual: r.final_residual,
            final_step_norm: r.final_step_norm,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsAndersonConfig {
    pub history: usize,
    pub beta: f64,
    pub reg: f64,
    pub max_cond: f64,
    pub safeguard_factor: f64,
    pub restart_interval: usize,
    pub max_iters: usize,
    pub atol: f64,
    pub rtol: f64,
}

impl From<LsAndersonConfig> for AndersonConfig {
    fn from(c: LsAndersonConfig) -> Self {
        Self {
            history: c.history,
            beta: c.beta,
            reg: c.reg,
            max_cond: c.max_cond,
            safeguard_factor: if c.safeguard_factor > 0.0 {
                Some(c.safeguard_factor)
            } else {
                None
            },
            restart_interval: if c.restart_interval > 0 {
                Some(c.restart_interval)
            } else {
                None
            },
            max_iters: c.max_iters,
            atol: c.atol,
            rtol: c.rtol,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_anderson_config_default() -> LsAndersonConfig {
    let d = AndersonConfig::default();
    LsAndersonConfig {
        history: d.history,
        beta: d.beta,
        reg: d.reg,
        max_cond: d.max_cond,
        safeguard_factor: d.safeguard_factor.unwrap_or(0.0),
        restart_interval: d.restart_interval.unwrap_or(0),
        max_iters: d.max_iters,
        atol: d.atol,
        rtol: d.rtol,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsAndersonReport {
    pub converged: c_int,
    pub iterations: usize,
    pub initial_residual: f64,
    pub final_residual: f64,
    pub restarts: usize,
    pub safeguard_fallbacks: usize,
}

impl From<AndersonReport> for LsAndersonReport {
    fn from(r: AndersonReport) -> Self {
        Self {
            converged: c_int::from(r.converged),
            iterations: r.iterations,
            initial_residual: r.initial_residual,
            final_residual: r.final_residual,
            restarts: r.restarts,
            safeguard_fallbacks: r.safeguard_fallbacks,
        }
    }
}

pub type LsQpStatus = i32;
pub const LS_QP_SOLVED: LsQpStatus = 0;
pub const LS_QP_SOLVED_INACCURATE: LsQpStatus = 1;
pub const LS_QP_PRIMAL_INFEASIBLE: LsQpStatus = 2;
pub const LS_QP_DUAL_INFEASIBLE: LsQpStatus = 3;
pub const LS_QP_MAX_ITERS_REACHED: LsQpStatus = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsAdmmQpConfig {
    pub max_iters: usize,
    pub eps_abs: f64,
    pub eps_rel: f64,
    pub eps_prim_inf: f64,
    pub eps_dual_inf: f64,
    pub alpha: f64,
    pub rho: f64,
    pub rho_min: f64,
    pub rho_max: f64,
    pub sigma: f64,
    pub adaptive_rho: c_int,
    pub adaptive_rho_tolerance: f64,
    pub check_interval: usize,
    pub scaling_iters: usize,
    pub polish: c_int,
    pub polish_delta: f64,
    pub polish_refine_iter: usize,
    pub ordering: LsOrdering,
}

impl TryFrom<LsAdmmQpConfig> for AdmmQpConfig {
    type Error = FfiError;
    fn try_from(c: LsAdmmQpConfig) -> FfiResult<Self> {
        Ok(Self {
            max_iters: c.max_iters,
            eps_abs: c.eps_abs,
            eps_rel: c.eps_rel,
            eps_prim_inf: c.eps_prim_inf,
            eps_dual_inf: c.eps_dual_inf,
            alpha: c.alpha,
            rho: c.rho,
            rho_min: c.rho_min,
            rho_max: c.rho_max,
            sigma: c.sigma,
            adaptive_rho: c.adaptive_rho != 0,
            adaptive_rho_tolerance: c.adaptive_rho_tolerance,
            check_interval: c.check_interval,
            scaling_iters: c.scaling_iters,
            polish: c.polish != 0,
            polish_delta: c.polish_delta,
            polish_refine_iter: c.polish_refine_iter,
            ordering: parse_ordering(c.ordering)?,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_admm_qp_config_default() -> LsAdmmQpConfig {
    let d = AdmmQpConfig::default();
    LsAdmmQpConfig {
        max_iters: d.max_iters,
        eps_abs: d.eps_abs,
        eps_rel: d.eps_rel,
        eps_prim_inf: d.eps_prim_inf,
        eps_dual_inf: d.eps_dual_inf,
        alpha: d.alpha,
        rho: d.rho,
        rho_min: d.rho_min,
        rho_max: d.rho_max,
        sigma: d.sigma,
        adaptive_rho: c_int::from(d.adaptive_rho),
        adaptive_rho_tolerance: d.adaptive_rho_tolerance,
        check_interval: d.check_interval,
        scaling_iters: d.scaling_iters,
        polish: c_int::from(d.polish),
        polish_delta: d.polish_delta,
        polish_refine_iter: d.polish_refine_iter,
        ordering: LS_ORDERING_AMD,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsAdmmQpReport {
    pub status: LsQpStatus,
    pub iterations: usize,
    pub rho_updates: usize,
    pub obj_val: f64,
    pub prim_res: f64,
    pub dual_res: f64,
    pub polished: c_int,
}

impl From<AdmmQpReport> for LsAdmmQpReport {
    fn from(r: AdmmQpReport) -> Self {
        Self {
            status: match r.status {
                QpStatus::Solved => LS_QP_SOLVED,
                QpStatus::SolvedInaccurate => LS_QP_SOLVED_INACCURATE,
                QpStatus::PrimalInfeasible => LS_QP_PRIMAL_INFEASIBLE,
                QpStatus::DualInfeasible => LS_QP_DUAL_INFEASIBLE,
                QpStatus::MaxItersReached => LS_QP_MAX_ITERS_REACHED,
            },
            iterations: r.iterations,
            rho_updates: r.rho_updates,
            obj_val: r.obj_val,
            prim_res: r.prim_res,
            dual_res: r.dual_res,
            polished: c_int::from(r.polished),
        }
    }
}

/// C function pointer for NLLS dense Jacobian assembly (`out_jac` receives a freshly allocated
/// `ls_dense_t*` whose ownership transfers to libresparse).
pub type LsNllsDenseJacFn = extern "C" fn(
    ctx: *const LsContext,
    x: *const LsVec,
    out_jac: *mut *mut LsDense,
    user_data: *mut c_void,
) -> LsStatus;

/// C function pointer for NLLS sparse CSR Jacobian assembly (`out_jac` receives a freshly
/// allocated `ls_csr_t*` whose ownership transfers to libresparse).
pub type LsNllsCsrJacFn = extern "C" fn(
    ctx: *const LsContext,
    x: *const LsVec,
    out_jac: *mut *mut LsCsr,
    user_data: *mut c_void,
) -> LsStatus;

/// Optional C function pointer for analytic JFNK Jacobian-vector products (`jv <- J(x) v`).
pub type LsJfnkJvpFn = extern "C" fn(
    ctx: *const LsContext,
    x: *const LsVec,
    v: *const LsVec,
    jv: *mut LsVec,
    user_data: *mut c_void,
) -> LsStatus;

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

pub trait TypedInto<R: Backend, F: Scalar>: Sized {
    type Target;
    fn into_typed(self, ctx_name: &str) -> FfiResult<Self::Target>;
}

pub trait BackendRef<R: Backend>: Sized {
    type Target;
    fn borrow_backend(&self, ctx_name: &str) -> FfiResult<&Self::Target>;
    fn from_backend(val: Self::Target) -> Self;
}

pub trait ContextBuild<R: Backend> {
    fn make_context(client: &Client) -> LsContext;
}

pub trait VecBorrowWrap<R: Backend, F: Scalar> {
    fn wrap_const(v: &DeviceVec<F>) -> LsVec;
    fn wrap_mut(v: &mut DeviceVec<F>) -> LsVec;
}

// ============================================================================
// Opaque Context Handle (`LsContext`)
// ============================================================================

pub enum ContextInner {
    #[cfg(feature = "cuda")]
    Cuda(GpuContext),
    #[cfg(feature = "wgpu")]
    Wgpu(GpuContext),
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    _None,
}

/// Opaque GPU execution context handle (`ls_context_t`).
pub struct LsContext {
    pub(crate) inner: ContextInner,
    pub(crate) backend: LsBackend,
    pub(crate) supports_f64: bool,
}

#[inline]
pub fn is_cuda_backend<R: Backend>() -> bool {
    #[cfg(feature = "cuda")]
    {
        core::any::TypeId::of::<R>() == core::any::TypeId::of::<CudaRuntime>()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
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

    pub fn gpu_context(&self) -> FfiResult<&GpuContext> {
        match &self.inner {
            #[cfg(feature = "cuda")]
            ContextInner::Cuda(c) => Ok(c),
            #[cfg(feature = "wgpu")]
            ContextInner::Wgpu(c) => Ok(c),
            #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
            ContextInner::_None => Err(FfiError::new(
                LS_ERR_BACKEND_UNAVAILABLE,
                "libresparse-capi was compiled without any GPU backend feature (`cuda` or `wgpu`)",
            )),
        }
    }

    #[inline]
    pub fn from_client_for_backend(client: &Client, is_cuda: bool) -> LsContext {
        #[cfg(feature = "cuda")]
        if is_cuda {
            return LsContext {
                inner: ContextInner::Cuda(GpuContext::from_client(client.clone())),
                backend: LS_BACKEND_CUDA,
                supports_f64: true,
            };
        }
        #[cfg(feature = "wgpu")]
        {
            let _ = is_cuda;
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
        #[cfg(not(feature = "wgpu"))]
        {
            let _ = (client, is_cuda);
            unreachable!("no GPU backend enabled")
        }
    }
}

#[cfg(feature = "cuda")]
impl ContextBuild<CudaRuntime> for LsContext {
    fn make_context(client: &Client) -> LsContext {
        LsContext {
            inner: ContextInner::Cuda(GpuContext::from_client(client.clone())),
            backend: LS_BACKEND_CUDA,
            supports_f64: true,
        }
    }
}

#[cfg(feature = "wgpu")]
impl ContextBuild<WgpuRuntime> for LsContext {
    fn make_context(client: &Client) -> LsContext {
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

pub enum VecStorage<F: Scalar> {
    Owned(DeviceVec<F>),
    BorrowConst(*const DeviceVec<F>),
    BorrowMut(*mut DeviceVec<F>),
}

impl<F: Scalar> VecStorage<F> {
    #[inline]
    pub fn get_ref(&self) -> &DeviceVec<F> {
        match self {
            Self::Owned(v) => v,
            Self::BorrowConst(p) => unsafe { &**p },
            Self::BorrowMut(p) => unsafe { &**p },
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> FfiResult<&mut DeviceVec<F>> {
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
    CudaF32(VecStorage<f32>),
    #[cfg(feature = "cuda")]
    CudaF64(VecStorage<f64>),
    #[cfg(feature = "wgpu")]
    WgpuF32(VecStorage<f32>),
    #[cfg(feature = "wgpu")]
    WgpuF64(VecStorage<f64>),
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
    type Target = DeviceVec<f32>;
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
    type Target = DeviceVec<f64>;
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
    type Target = DeviceVec<f32>;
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
    type Target = DeviceVec<f64>;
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
    fn wrap_const(v: &DeviceVec<f32>) -> LsVec {
        LsVec {
            inner: VecInner::CudaF32(VecStorage::BorrowConst(v as *const _)),
        }
    }
    fn wrap_mut(v: &mut DeviceVec<f32>) -> LsVec {
        LsVec {
            inner: VecInner::CudaF32(VecStorage::BorrowMut(v as *mut _)),
        }
    }
}

#[cfg(feature = "cuda")]
impl VecBorrowWrap<CudaRuntime, f64> for LsVec {
    fn wrap_const(v: &DeviceVec<f64>) -> LsVec {
        LsVec {
            inner: VecInner::CudaF64(VecStorage::BorrowConst(v as *const _)),
        }
    }
    fn wrap_mut(v: &mut DeviceVec<f64>) -> LsVec {
        LsVec {
            inner: VecInner::CudaF64(VecStorage::BorrowMut(v as *mut _)),
        }
    }
}

#[cfg(feature = "wgpu")]
impl VecBorrowWrap<WgpuRuntime, f32> for LsVec {
    fn wrap_const(v: &DeviceVec<f32>) -> LsVec {
        LsVec {
            inner: VecInner::WgpuF32(VecStorage::BorrowConst(v as *const _)),
        }
    }
    fn wrap_mut(v: &mut DeviceVec<f32>) -> LsVec {
        LsVec {
            inner: VecInner::WgpuF32(VecStorage::BorrowMut(v as *mut _)),
        }
    }
}

#[cfg(feature = "wgpu")]
impl VecBorrowWrap<WgpuRuntime, f64> for LsVec {
    fn wrap_const(v: &DeviceVec<f64>) -> LsVec {
        LsVec {
            inner: VecInner::WgpuF64(VecStorage::BorrowConst(v as *const _)),
        }
    }
    fn wrap_mut(v: &mut DeviceVec<f64>) -> LsVec {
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
    pub is_cuda: bool,
}

pub type LsNystromSketch = i32;
pub const LS_NYSTROM_GAUSSIAN: LsNystromSketch = 0;
pub const LS_NYSTROM_SRHT: LsNystromSketch = 1;

pub fn parse_nystrom_sketch(v: LsNystromSketch) -> FfiResult<NystromSketch> {
    match v {
        LS_NYSTROM_GAUSSIAN => Ok(NystromSketch::Gaussian),
        LS_NYSTROM_SRHT => Ok(NystromSketch::Srht),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_nystrom_sketch_t value: {v}"
        ))),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsNystromConfig {
    pub rank: usize,
    pub oversampling: usize,
    /// Negative value (< 0.0) selects the adaptive machine-precision shift.
    pub shift: f64,
    pub power_iters: usize,
    pub sketch: LsNystromSketch,
    pub seed: u64,
}

impl TryFrom<LsNystromConfig> for NystromConfig {
    type Error = FfiError;
    fn try_from(c: LsNystromConfig) -> FfiResult<Self> {
        Ok(Self {
            rank: c.rank,
            oversampling: c.oversampling,
            shift: if c.shift < 0.0 { None } else { Some(c.shift) },
            power_iters: c.power_iters,
            sketch: parse_nystrom_sketch(c.sketch)?,
            seed: c.seed,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_nystrom_config_default(rank: usize) -> LsNystromConfig {
    let d = NystromConfig::new(rank);
    LsNystromConfig {
        rank: d.rank,
        oversampling: d.oversampling,
        shift: -1.0,
        power_iters: d.power_iters,
        sketch: LS_NYSTROM_GAUSSIAN,
        seed: d.seed,
    }
}

// ---- GPU Tensor Decomposition C-ABI Configs ----

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsTuckerConfig {
    /// `< 0.0` disables adaptive tolerance truncation and uses explicit `ranks`.
    pub rel_tol: f64,
    pub max_iters: usize,
    pub tol: f64,
    pub use_rsvd: c_int,
    pub oversampling: usize,
    pub power_iters: usize,
    pub seed: u64,
}

impl LsTuckerConfig {
    pub fn to_core(self, ranks: Vec<usize>) -> TuckerConfig {
        TuckerConfig {
            ranks,
            rel_tol: if self.rel_tol < 0.0 {
                None
            } else {
                Some(self.rel_tol)
            },
            max_iters: self.max_iters,
            tol: self.tol,
            use_rsvd: self.use_rsvd != 0,
            oversampling: self.oversampling,
            power_iters: self.power_iters,
            seed: self.seed,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_tucker_config_default() -> LsTuckerConfig {
    let d = TuckerConfig::new(Vec::new());
    LsTuckerConfig {
        rel_tol: -1.0,
        max_iters: d.max_iters,
        tol: d.tol,
        use_rsvd: 0,
        oversampling: d.oversampling,
        power_iters: d.power_iters,
        seed: d.seed,
    }
}

pub type LsCpInit = i32;
pub const LS_CP_INIT_HOSVD: LsCpInit = 0;
pub const LS_CP_INIT_RANDOM: LsCpInit = 1;

pub fn parse_cp_init(v: LsCpInit) -> FfiResult<CpInit> {
    match v {
        LS_CP_INIT_HOSVD => Ok(CpInit::Hosvd),
        LS_CP_INIT_RANDOM => Ok(CpInit::Random),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_cp_init_t value: {v}"
        ))),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsCpConfig {
    pub rank: usize,
    pub max_iters: usize,
    pub tol: f64,
    pub init: LsCpInit,
    pub regularization: f64,
    pub seed: u64,
}

impl TryFrom<LsCpConfig> for CpConfig {
    type Error = FfiError;
    fn try_from(c: LsCpConfig) -> FfiResult<Self> {
        Ok(Self {
            rank: c.rank,
            max_iters: c.max_iters,
            tol: c.tol,
            init: parse_cp_init(c.init)?,
            regularization: c.regularization,
            seed: c.seed,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_cp_config_default(rank: usize) -> LsCpConfig {
    let d = CpConfig::new(rank);
    LsCpConfig {
        rank: d.rank,
        max_iters: d.max_iters,
        tol: d.tol,
        init: LS_CP_INIT_HOSVD,
        regularization: d.regularization,
        seed: d.seed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsTtConfig {
    pub rel_tol: f64,
    /// `0` = uncapped bond ranks.
    pub max_rank: usize,
    pub use_rsvd: c_int,
    pub oversampling: usize,
    pub power_iters: usize,
    pub seed: u64,
}

impl From<LsTtConfig> for TtConfig {
    fn from(c: LsTtConfig) -> Self {
        Self {
            rel_tol: c.rel_tol,
            max_rank: if c.max_rank == 0 {
                None
            } else {
                Some(c.max_rank)
            },
            max_ranks: Vec::new(),
            use_rsvd: c.use_rsvd != 0,
            oversampling: c.oversampling,
            power_iters: c.power_iters,
            seed: c.seed,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_tt_config_default(rel_tol: f64) -> LsTtConfig {
    let d = TtConfig::with_rel_tol(rel_tol);
    LsTtConfig {
        rel_tol: d.rel_tol,
        max_rank: 0,
        use_rsvd: 0,
        oversampling: d.oversampling,
        power_iters: d.power_iters,
        seed: d.seed,
    }
}

// ---- GPU Interpolative Decomposition (ID) & CUR C-ABI Configs ----

pub type LsIdSide = i32;
pub const LS_ID_COLUMN: LsIdSide = 0;
pub const LS_ID_ROW: LsIdSide = 1;

pub fn parse_id_side(v: LsIdSide) -> FfiResult<IdSide> {
    match v {
        LS_ID_COLUMN => Ok(IdSide::Column),
        LS_ID_ROW => Ok(IdSide::Row),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_id_side_t value: {v}"
        ))),
    }
}

pub type LsIdMethod = i32;
pub const LS_ID_DIRECT: LsIdMethod = 0;
pub const LS_ID_RANDOMIZED: LsIdMethod = 1;

pub fn parse_id_method(v: LsIdMethod) -> FfiResult<IdMethod> {
    match v {
        LS_ID_DIRECT => Ok(IdMethod::Direct),
        LS_ID_RANDOMIZED => Ok(IdMethod::Randomized),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_id_method_t value: {v}"
        ))),
    }
}

pub type LsCurCoreMethod = i32;
pub const LS_CUR_LEAST_SQUARES: LsCurCoreMethod = 0;
pub const LS_CUR_INTERSECTION: LsCurCoreMethod = 1;

pub fn parse_cur_core_method(v: LsCurCoreMethod) -> FfiResult<CurCoreMethod> {
    match v {
        LS_CUR_LEAST_SQUARES => Ok(CurCoreMethod::LeastSquares),
        LS_CUR_INTERSECTION => Ok(CurCoreMethod::Intersection),
        _ => Err(FfiError::invalid(format!(
            "invalid ls_cur_core_method_t value: {v}"
        ))),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsIdConfig {
    pub rank: usize,
    pub side: LsIdSide,
    pub method: LsIdMethod,
    pub oversampling: usize,
    pub power_iters: usize,
    /// `< 0.0` disables adaptive tolerance truncation (uses fixed `rank`).
    pub tol: f64,
    pub seed: u64,
}

impl TryFrom<LsIdConfig> for IdConfig {
    type Error = FfiError;
    fn try_from(c: LsIdConfig) -> FfiResult<Self> {
        Ok(Self {
            rank: c.rank,
            side: parse_id_side(c.side)?,
            method: parse_id_method(c.method)?,
            oversampling: c.oversampling,
            power_iters: c.power_iters,
            tol: if c.tol < 0.0 { None } else { Some(c.tol) },
            seed: c.seed,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_id_config_default(rank: usize) -> LsIdConfig {
    let d = IdConfig::new(rank);
    LsIdConfig {
        rank: d.rank,
        side: LS_ID_COLUMN,
        method: LS_ID_RANDOMIZED,
        oversampling: d.oversampling,
        power_iters: d.power_iters,
        tol: -1.0,
        seed: d.seed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsCurConfig {
    pub col_rank: usize,
    /// `0` defaults to `col_rank`.
    pub row_rank: usize,
    pub method: LsIdMethod,
    pub core_method: LsCurCoreMethod,
    pub oversampling: usize,
    pub power_iters: usize,
    /// `< 0.0` disables adaptive tolerance truncation.
    pub tol: f64,
    /// `< 0.0` uses default `max(k_c, k_r) * eps`.
    pub rcond: f64,
    pub seed: u64,
}

impl TryFrom<LsCurConfig> for CurConfig {
    type Error = FfiError;
    fn try_from(c: LsCurConfig) -> FfiResult<Self> {
        let row_rank = if c.row_rank == 0 {
            c.col_rank
        } else {
            c.row_rank
        };
        Ok(Self {
            col_rank: c.col_rank,
            row_rank,
            method: parse_id_method(c.method)?,
            core_method: parse_cur_core_method(c.core_method)?,
            oversampling: c.oversampling,
            power_iters: c.power_iters,
            tol: if c.tol < 0.0 { None } else { Some(c.tol) },
            rcond: if c.rcond < 0.0 { None } else { Some(c.rcond) },
            seed: c.seed,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_cur_config_default(rank: usize) -> LsCurConfig {
    let d = CurConfig::new(rank);
    LsCurConfig {
        col_rank: d.col_rank,
        row_rank: d.row_rank,
        method: LS_ID_RANDOMIZED,
        core_method: LS_CUR_LEAST_SQUARES,
        oversampling: d.oversampling,
        power_iters: d.power_iters,
        tol: -1.0,
        rcond: -1.0,
        seed: d.seed,
    }
}

// ============================================================================
// Stochastic Trace & Diagonal Estimation (`Hutch++` / `XTrace` / `XDiag`)
// ============================================================================

pub type LsProbeDist = i32;
pub const LS_PROBE_RADEMACHER: LsProbeDist = 0;
pub const LS_PROBE_GAUSSIAN: LsProbeDist = 1;
pub const LS_PROBE_SPHERE: LsProbeDist = 2;

pub fn parse_probe_dist(d: LsProbeDist) -> FfiResult<ProbeDistribution> {
    match d {
        LS_PROBE_RADEMACHER => Ok(ProbeDistribution::Rademacher),
        LS_PROBE_GAUSSIAN => Ok(ProbeDistribution::Gaussian),
        LS_PROBE_SPHERE => Ok(ProbeDistribution::Sphere),
        other => Err(FfiError::invalid(format!(
            "invalid ls_probe_dist_t value: {other}"
        ))),
    }
}

pub type LsMatfunKind = i32;
pub const LS_MATFUN_LOG: LsMatfunKind = 0;
pub const LS_MATFUN_EXP: LsMatfunKind = 1;
pub const LS_MATFUN_INV: LsMatfunKind = 2;
pub const LS_MATFUN_SQRT: LsMatfunKind = 3;
pub const LS_MATFUN_POW: LsMatfunKind = 4;
pub const LS_MATFUN_ENTROPY: LsMatfunKind = 5;

pub fn parse_matfun_kind(kind: LsMatfunKind, param: f64) -> FfiResult<MatrixFunction> {
    match kind {
        LS_MATFUN_LOG => Ok(MatrixFunction::Log),
        LS_MATFUN_EXP => {
            if !param.is_finite() {
                return Err(FfiError::invalid(format!(
                    "LS_MATFUN_EXP requires finite param t (got {param})"
                )));
            }
            Ok(MatrixFunction::Exp(param))
        }
        LS_MATFUN_INV => Ok(MatrixFunction::Inv),
        LS_MATFUN_SQRT => Ok(MatrixFunction::Sqrt),
        LS_MATFUN_POW => {
            if !param.is_finite() {
                return Err(FfiError::invalid(format!(
                    "LS_MATFUN_POW requires finite param p (got {param})"
                )));
            }
            Ok(MatrixFunction::Pow(param))
        }
        LS_MATFUN_ENTROPY => Ok(MatrixFunction::Entropy),
        other => Err(FfiError::invalid(format!(
            "invalid ls_matfun_kind_t value: {other}"
        ))),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsHutchppConfig {
    pub sketch_dim: usize,
    pub num_probes: usize,
    pub power_iters: usize,
    pub distribution: LsProbeDist,
    pub seed: u64,
}

impl TryFrom<LsHutchppConfig> for HutchppConfig {
    type Error = FfiError;
    fn try_from(c: LsHutchppConfig) -> FfiResult<Self> {
        Ok(Self {
            sketch_dim: c.sketch_dim,
            num_probes: c.num_probes,
            power_iters: c.power_iters,
            distribution: parse_probe_dist(c.distribution)?,
            seed: c.seed,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_hutchpp_config_default(total_matvecs: usize) -> LsHutchppConfig {
    let d = HutchppConfig::from_budget(total_matvecs);
    LsHutchppConfig {
        sketch_dim: d.sketch_dim,
        num_probes: d.num_probes,
        power_iters: d.power_iters,
        distribution: LS_PROBE_RADEMACHER,
        seed: d.seed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsMatfunTraceConfig {
    pub hutchpp: LsHutchppConfig,
    pub lanczos_steps: usize,
    /// `< 0`: auto-select based on function; `0`: sketch `A * S`; `> 0`: sketch `f(A) * S`.
    pub sketch_function: c_int,
}

impl TryFrom<LsMatfunTraceConfig> for MatrixFunTraceConfig {
    type Error = FfiError;
    fn try_from(c: LsMatfunTraceConfig) -> FfiResult<Self> {
        let sketch_function = if c.sketch_function < 0 {
            None
        } else {
            Some(c.sketch_function != 0)
        };
        Ok(Self {
            hutchpp: HutchppConfig::try_from(c.hutchpp)?,
            lanczos_steps: c.lanczos_steps,
            sketch_function,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_matfun_trace_config_default(
    sketch_dim: usize,
    num_probes: usize,
    lanczos_steps: usize,
) -> LsMatfunTraceConfig {
    let d = MatrixFunTraceConfig::with_dims(sketch_dim, num_probes, lanczos_steps);
    LsMatfunTraceConfig {
        hutchpp: LsHutchppConfig {
            sketch_dim: d.hutchpp.sketch_dim,
            num_probes: d.hutchpp.num_probes,
            power_iters: d.hutchpp.power_iters,
            distribution: LS_PROBE_RADEMACHER,
            seed: d.hutchpp.seed,
        },
        lanczos_steps: d.lanczos_steps,
        sketch_function: -1,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsXTraceConfig {
    pub num_samples: usize,
    pub distribution: LsProbeDist,
    pub seed: u64,
}

impl TryFrom<LsXTraceConfig> for XTraceConfig {
    type Error = FfiError;
    fn try_from(c: LsXTraceConfig) -> FfiResult<Self> {
        Ok(Self {
            num_samples: c.num_samples,
            distribution: parse_probe_dist(c.distribution)?,
            seed: c.seed,
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_xtrace_config_default(num_samples: usize) -> LsXTraceConfig {
    let d = XTraceConfig::new(num_samples);
    LsXTraceConfig {
        num_samples: d.num_samples,
        distribution: LS_PROBE_SPHERE,
        seed: d.seed,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ls_xdiag_config_default(num_samples: usize) -> LsXTraceConfig {
    let d = XTraceConfig::for_diag(num_samples);
    LsXTraceConfig {
        num_samples: d.num_samples,
        distribution: LS_PROBE_RADEMACHER,
        seed: d.seed,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LsTraceResult {
    pub trace: f64,
    pub std_error: f64,
    pub low_rank_trace: f64,
    pub residual_trace: f64,
    pub matvecs: usize,
    pub sketch_rank: usize,
}

impl From<TraceResult> for LsTraceResult {
    fn from(r: TraceResult) -> Self {
        Self {
            trace: r.trace,
            std_error: r.std_error,
            low_rank_trace: r.low_rank_trace,
            residual_trace: r.residual_trace,
            matvecs: r.matvecs,
            sketch_rank: r.sketch_rank,
        }
    }
}

pub enum PrecondInner<F: Scalar> {
    Identity(IdentityPreconditioner),
    Jacobi(JacobiPreconditioner<F>),
    Ic0(Box<Ic0Preconditioner<F>>),
    Ilu0(Box<Ilu0Preconditioner<F>>),
    BlockJacobi(BlockJacobiPreconditioner<F>),
    Amg(Box<AmgPreconditioner<F>>),
    Iluk(Box<IlukPreconditioner<F>>),
    Ick(Box<IckPreconditioner<F>>),
    Ilut(Box<IlutPreconditioner<F>>),
    ParIlu0(Box<ParIlu0Preconditioner<F>>),
    ParIc0(Box<ParIc0Preconditioner<F>>),
    Spai(Box<SpaiPreconditioner<F>>),
    Ainv(Box<AinvPreconditioner<F>>),
    Schwarz(Box<AdditiveSchwarzPreconditioner<F>>),
    Nystrom(Box<NystromPreconditioner<F>>),
    Callback(CallbackOp),
}

impl<F> Preconditioner<F> for PrecondInner<F>
where
    F: FfiScalar,
{
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> CoreResult<()> {
        match self {
            Self::Identity(p) => p.apply(client, r, z),
            Self::Jacobi(p) => p.apply(client, r, z),
            Self::Ic0(p) => p.apply(client, r, z),
            Self::Ilu0(p) => p.apply(client, r, z),
            Self::BlockJacobi(p) => p.apply(client, r, z),
            Self::Amg(p) => p.apply(client, r, z),
            Self::Iluk(p) => p.apply(client, r, z),
            Self::Ick(p) => p.apply(client, r, z),
            Self::Ilut(p) => p.apply(client, r, z),
            Self::ParIlu0(p) => p.apply(client, r, z),
            Self::ParIc0(p) => p.apply(client, r, z),
            Self::Spai(p) => p.apply(client, r, z),
            Self::Ainv(p) => p.apply(client, r, z),
            Self::Schwarz(p) => p.apply(client, r, z),
            Self::Nystrom(p) => p.apply(client, r, z),
            Self::Callback(cb) => {
                let ctx_wrap = LsContext::from_client_for_backend(client, cb.is_cuda);
                let r_wrap = F::wrap_const_vec(r, cb.is_cuda);
                let mut z_wrap = F::wrap_mut_vec(z, cb.is_cuda);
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

    fn jacobi_inv_diag(&self) -> Option<&DeviceVec<F>> {
        match self {
            Self::Jacobi(p) => Some(p.inv_diagonal()),
            _ => None,
        }
    }
}

pub enum ComplexPrecondInner<F: Scalar> {
    Identity(ComplexIdentityPreconditioner),
    Jacobi(ComplexJacobiPreconditioner<F>),
    Ic0(Box<ComplexIc0Preconditioner<F>>),
    Ilu0(Box<ComplexIlu0Preconditioner<F>>),
}

impl<F: FfiScalar> ComplexPreconditioner<F> for ComplexPrecondInner<F> {
    fn apply(
        &self,
        client: &Client,
        r: &ComplexDeviceVec<F>,
        z: &mut ComplexDeviceVec<F>,
    ) -> CoreResult<()> {
        match self {
            Self::Identity(p) => p.apply(client, r, z),
            Self::Jacobi(p) => p.apply(client, r, z),
            Self::Ic0(p) => p.apply(client, r, z),
            Self::Ilu0(p) => p.apply(client, r, z),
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
            CudaF32($Inner<f32>),
            #[cfg(feature = "cuda")]
            CudaF64($Inner<f64>),
            #[cfg(feature = "wgpu")]
            WgpuF32($Inner<f32>),
            #[cfg(feature = "wgpu")]
            WgpuF64($Inner<f64>),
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
            type Target = $Inner<f32>;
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
            type Target = $Inner<f64>;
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
            type Target = $Inner<f32>;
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
            type Target = $Inner<f64>;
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
        #[cfg(feature = "cuda")]
        impl TypedInto<CudaRuntime, f32> for $Name {
            type Target = $Inner<f32>;
            fn into_typed(self, ctx_name: &str) -> FfiResult<Self::Target> {
                match self.inner {
                    $EnumName::CudaF32(v) => Ok(v),
                    $EnumName::CudaF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "wgpu")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
        }

        #[cfg(feature = "cuda")]
        impl TypedInto<CudaRuntime, f64> for $Name {
            type Target = $Inner<f64>;
            fn into_typed(self, ctx_name: &str) -> FfiResult<Self::Target> {
                match self.inner {
                    $EnumName::CudaF64(v) => Ok(v),
                    $EnumName::CudaF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "wgpu")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
        }

        #[cfg(feature = "wgpu")]
        impl TypedInto<WgpuRuntime, f32> for $Name {
            type Target = $Inner<f32>;
            fn into_typed(self, ctx_name: &str) -> FfiResult<Self::Target> {
                match self.inner {
                    $EnumName::WgpuF32(v) => Ok(v),
                    $EnumName::WgpuF64(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "cuda")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
            }
        }

        #[cfg(feature = "wgpu")]
        impl TypedInto<WgpuRuntime, f64> for $Name {
            type Target = $Inner<f64>;
            fn into_typed(self, ctx_name: &str) -> FfiResult<Self::Target> {
                match self.inner {
                    $EnumName::WgpuF64(v) => Ok(v),
                    $EnumName::WgpuF32(_) => Err(FfiError::dtype_mismatch(ctx_name)),
                    #[cfg(feature = "cuda")]
                    _ => Err(FfiError::backend_mismatch(ctx_name)),
                }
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
define_typed_handle!(
    /// Opaque 0-based BSR block-sparse GPU matrix handle (`ls_bsr_t`).
    pub struct LsBsr / BsrInner(BsrMatrix);
);
define_typed_handle!(
    /// Opaque stateful dense symmetric indefinite LDL^T solver handle (`ls_dense_ldlt_t`).
    pub struct LsDenseLdlt / DenseLdltInner(DenseLdlt);
);
define_typed_handle!(
    /// Opaque complex GPU vector handle (`ls_complex_vec_t`).
    pub struct LsComplexVec / ComplexVecInner(ComplexDeviceVec);
);
define_typed_handle!(
    /// Opaque column-major complex dense GPU matrix handle (`ls_complex_dense_t`).
    pub struct LsComplexDense / ComplexDenseInner(ComplexDenseMatrix);
);
define_typed_handle!(
    /// Opaque 0-based complex CSR sparse GPU matrix handle (`ls_complex_csr_t`).
    pub struct LsComplexCsr / ComplexCsrInner(ComplexCsrMatrix);
);
define_typed_handle!(
    /// Opaque complex iterative preconditioner handle (`ls_complex_precond_t`).
    pub struct LsComplexPrecond / ComplexPrecondHandleInner(ComplexPrecondInner);
);
define_typed_handle!(
    /// Opaque complex sparse direct Hermitian Cholesky solver handle (`ls_complex_sparse_cholesky_t`).
    pub struct LsComplexSparseCholesky / ComplexSparseCholeskyInner(ComplexSparseCholesky);
);
define_typed_handle!(
    /// Opaque complex sparse direct Hermitian/symmetric LDL^T solver handle (`ls_complex_sparse_ldlt_t`).
    pub struct LsComplexSparseLdlt / ComplexSparseLdltInner(ComplexSparseLdlt);
);
define_typed_handle!(
    /// Opaque complex sparse direct general LU solver handle (`ls_complex_sparse_lu_t`).
    pub struct LsComplexSparseLu / ComplexSparseLuInner(ComplexSparseLu);
);
define_typed_handle!(
    /// Opaque complex sparse direct multifrontal QR solver handle (`ls_complex_sparse_qr_t`).
    pub struct LsComplexSparseQr / ComplexSparseQrInner(ComplexSparseQr);
);
define_typed_handle!(
    /// Opaque 64-bit-index CSR sparse GPU matrix handle (`ls_csr64_t`).
    pub struct LsCsr64 / Csr64Inner(CsrMatrix64);
);
pub enum TriAnalysis64Inner {
    #[cfg(feature = "cuda")]
    Cuda(CsrTriangularAnalysis64),
    #[cfg(feature = "wgpu")]
    Wgpu(CsrTriangularAnalysis64),
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    _None,
}

/// Opaque 64-bit-index CSR triangular level-set analysis handle (`ls_tri_analysis64_t`).
pub struct LsTriAnalysis64 {
    pub(crate) inner: TriAnalysis64Inner,
}

#[cfg(feature = "cuda")]
impl BackendRef<CudaRuntime> for LsTriAnalysis64 {
    type Target = CsrTriangularAnalysis64;
    fn borrow_backend(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
        let _ = ctx_name;
        match &self.inner {
            TriAnalysis64Inner::Cuda(a) => Ok(a),
            #[cfg(feature = "wgpu")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn from_backend(val: Self::Target) -> Self {
        Self {
            inner: TriAnalysis64Inner::Cuda(val),
        }
    }
}

#[cfg(feature = "wgpu")]
impl BackendRef<WgpuRuntime> for LsTriAnalysis64 {
    type Target = CsrTriangularAnalysis64;
    fn borrow_backend(&self, ctx_name: &str) -> FfiResult<&Self::Target> {
        let _ = ctx_name;
        match &self.inner {
            TriAnalysis64Inner::Wgpu(a) => Ok(a),
            #[cfg(feature = "cuda")]
            _ => Err(FfiError::backend_mismatch(ctx_name)),
        }
    }
    fn from_backend(val: Self::Target) -> Self {
        Self {
            inner: TriAnalysis64Inner::Wgpu(val),
        }
    }
}
define_typed_handle!(
    /// Opaque 64-bit-index sparse direct Cholesky solver handle (`ls_sparse_cholesky64_t`).
    pub struct LsSparseCholesky64 / SparseCholesky64Inner(SparseCholesky64);
);
define_typed_handle!(
    /// Opaque 64-bit-index sparse direct LDL^T solver handle (`ls_sparse_ldlt64_t`).
    pub struct LsSparseLdlt64 / SparseLdlt64Inner(SparseLdlt64);
);
define_typed_handle!(
    /// Opaque 64-bit-index sparse direct LU solver handle (`ls_sparse_lu64_t`).
    pub struct LsSparseLu64 / SparseLu64Inner(SparseLu64);
);
define_typed_handle!(
    /// Opaque 64-bit-index sparse direct QR solver handle (`ls_sparse_qr64_t`).
    pub struct LsSparseQr64 / SparseQr64Inner(SparseQr64);
);
define_typed_handle!(
    /// Opaque sparse vector handle (`ls_sparse_vec_t`).
    pub struct LsSparseVec / SparseVecInner(SparseVec);
);
define_typed_handle!(
    /// Opaque 0-based CSC sparse GPU matrix handle (`ls_csc_t`).
    pub struct LsCsc / CscInner(CscMatrix);
);
define_typed_handle!(
    /// Opaque 0-based COO sparse GPU matrix handle (`ls_coo_t`).
    pub struct LsCoo / CooInner(CooMatrix);
);
define_typed_handle!(
    /// Opaque 0-based complex CSC sparse GPU matrix handle (`ls_complex_csc_t`).
    pub struct LsComplexCsc / ComplexCscInner(ComplexCscMatrix);
);
define_typed_handle!(
    /// Opaque 0-based complex BSR block-sparse GPU matrix handle (`ls_complex_bsr_t`).
    pub struct LsComplexBsr / ComplexBsrInner(ComplexBsrMatrix);
);
define_typed_handle!(
    /// Opaque 64-bit-index complex CSR sparse GPU matrix handle (`ls_complex_csr64_t`).
    pub struct LsComplexCsr64 / ComplexCsr64Inner(ComplexCsrMatrix64);
);
define_typed_handle!(
    /// Opaque sparse Schur complement direct solver handle (`ls_sparse_schur_t`).
    pub struct LsSparseSchur / SparseSchurInner(SparseSchurSolver);
);
define_typed_handle!(
    /// Opaque batched sparse Cholesky direct solver handle (`ls_batched_sparse_cholesky_t`).
    pub struct LsBatchedSparseCholesky / BatchedSparseCholeskyInner(BatchedSparseCholesky);
);
define_typed_handle!(
    /// Opaque batched sparse LDL^T direct solver handle (`ls_batched_sparse_ldlt_t`).
    pub struct LsBatchedSparseLdlt / BatchedSparseLdltInner(BatchedSparseLdlt);
);
define_typed_handle!(
    /// Opaque batched sparse LU direct solver handle (`ls_batched_sparse_lu_t`).
    pub struct LsBatchedSparseLu / BatchedSparseLuInner(BatchedSparseLu);
);
define_typed_handle!(
    /// Opaque hybrid host-device / out-of-core sparse Cholesky solver handle (`ls_hybrid_sparse_cholesky_t`).
    pub struct LsHybridSparseCholesky / HybridSparseCholeskyInner(HybridSparseCholesky);
);
define_typed_handle!(
    /// Opaque GPU `SELL-C-sigma` sparse matrix handle (`ls_sellcs_t`).
    pub struct LsSellCs / SellCsInner(SellCsMatrix);
);
define_typed_handle!(
    /// Opaque GPU `Blocked-ELL` block-sparse matrix handle (`ls_blocked_ell_t`).
    pub struct LsBlockedEll / BlockedEllInner(BlockedEllMatrix);
);
define_typed_handle!(
    /// Opaque GPU Anderson Accelerator handle (`ls_anderson_t`).
    pub struct LsAnderson / AndersonInner(AndersonAccelerator);
);
define_typed_handle!(
    /// Opaque GPU ADMM Quadratic Programming solver handle (`ls_admm_qp_t`).
    pub struct LsAdmmQp / AdmmQpInner(AdmmQpSolver);
);
define_typed_handle!(
    /// Opaque GPU N-way dense tensor handle (`ls_tensor_t`).
    pub struct LsTensor / TensorInner(DenseTensor);
);
define_typed_handle!(
    /// Opaque GPU Tucker decomposition handle (`ls_tucker_t`).
    pub struct LsTucker / TuckerInner(TuckerDecomposition);
);
define_typed_handle!(
    /// Opaque GPU CP-ALS decomposition handle (`ls_cp_t`).
    pub struct LsCp / CpInner(CpDecomposition);
);
define_typed_handle!(
    /// Opaque GPU Tensor-Train (TT) decomposition handle (`ls_tt_t`).
    pub struct LsTt / TtInner(TtTensor);
);
define_typed_handle!(
    /// Opaque GPU Interpolative Decomposition handle (`ls_id_t`).
    pub struct LsId / IdInner(InterpolativeDecomp);
);
define_typed_handle!(
    /// Opaque GPU CUR decomposition handle (`ls_cur_t`).
    pub struct LsCur / CurInner(CurDecomposition);
);

/// Pinned zero-copy external GPU buffer view guard (`ls_gpu_buf_view_t`).
pub enum GpuBufViewInner {
    #[cfg(feature = "cuda")]
    Cuda(CudaBufferView),
    #[cfg(feature = "wgpu")]
    Wgpu(WgpuBufferView),
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    _None,
}

/// Opaque zero-copy GPU buffer view guard handle (`ls_gpu_buf_view_t`).
pub struct LsGpuBufView {
    #[allow(dead_code)]
    pub(crate) inner: GpuBufViewInner,
    pub(crate) desc: LsGpuBufferDesc,
}

pub enum BatchedLuPivotsInner {
    #[cfg(feature = "cuda")]
    Cuda(BatchedLuPivots),
    #[cfg(feature = "wgpu")]
    Wgpu(BatchedLuPivots),
    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    _None,
}

/// Opaque strided-batched LU pivot table handle (`ls_batched_lu_pivots_t`).
pub struct LsBatchedLuPivots {
    pub(crate) inner: BatchedLuPivotsInner,
}

#[cfg(feature = "cuda")]
impl BackendRef<CudaRuntime> for LsBatchedLuPivots {
    type Target = BatchedLuPivots;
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
    type Target = BatchedLuPivots;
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

/// Dispatch a generic function `fn<R: Backend, F: FfiScalar>(ctx: &GpuContext<R>, ...)` for a
/// compile-time fixed scalar type (`f32` or `f64`).
#[macro_export]
macro_rules! dispatch_ctx_fixed {
    ($ctx:expr, $dtype_const:expr, $scalar:ty, $func:ident $(, $arg:expr)* $(,)?) => {{
        $ctx.check_dtype($dtype_const)?;
        match &$ctx.inner {
            #[cfg(feature = "cuda")]
            $crate::types::ContextInner::Cuda(c) => {
                $func::<$crate::types::CudaRuntime, $scalar>(c $(, $arg)*)
            }
            #[cfg(feature = "wgpu")]
            $crate::types::ContextInner::Wgpu(c) => {
                $func::<$crate::types::WgpuRuntime, $scalar>(c $(, $arg)*)
            }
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
