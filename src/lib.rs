//! `libresparse` — Portable GPU dense, sparse, spectral, complex, optimization, and distributed
//! linear algebra library built on [CubeCL](https://github.com/tracel-ai/cubecl).
//!
//! Full user guide, interactive benchmark figures, and language-binding API references:
//! - [Documentation Site & Benchmarks](../../)
//! - [C / C++ ABI API Reference (`libresparse.h`)](../../api-c/)
//! - [Python & Zero-Copy DLPack API Reference](../../api-python/)
//!
//! Hosted mirror: <https://greenbrettmichael.github.io/libresparse/>
//!
//! ## Getting Started
//! Start with [`GpuContext`] (no direct `cubecl` dependency required) or import [`prelude`]:
//!
//! ```rust,no_run
//! use libresparse::prelude::*;
//!
//! fn solve_spd(ctx: &GpuContext) -> libresparse::Result<Vec<f64>> {
//!     let a = ctx.csr_from_host(2, 2, &[0, 2, 4], &[0, 1, 0, 1], &[4.0_f64, 1.0, 1.0, 3.0])?;
//!     let b = ctx.vec_from_slice(&[1.0_f64, 2.0]);
//!     let mut x = ctx.zeros::<f64>(2);
//!
//!     let mut solver = SparseCholesky::analyze_csr(ctx, &a, Ordering::Amd)?;
//!     solver.factorize(ctx, &a)?;
//!     solver.solve(ctx, &b, &mut x)?;
//!     x.to_vec(ctx)
//! }
//! ```
//!
//! ## Module Domains
//! - **Context, Backends & Zero-Copy Interop**: [`GpuContext`], [`sync_device`], [`Backend`],
//!   [`Scalar`], [`Client`], [`GpuBufferDesc`], [`GpuMemoryKind`],
//!   [`MatrixMarketSymmetry`], and feature-gated `CudaDevice`/`CudaRuntime` (`cuda`),
//!   `WgpuDevice`/`WgpuRuntime` (`wgpu`).
//! - **Dense, Batched & Tensor Cores**: [`DenseMatrix`], [`DenseView`], [`DenseViewMut`],
//!   [`BatchedDenseMatrix`], [`VariableBatchedMatrix`], BLAS L1/L2/L3 ([`scal`], [`axpy`],
//!   [`dot`], [`nrm2`], [`gemv`], [`trsv`], [`gemm`], [`syrk`], [`trsm`]), dense direct
//!   ([`DenseCholesky`], [`DenseLu`], [`DenseLdlt`], [`potrf`], [`getrf`], [`sytrf`], [`geqrf`],
//!   [`geqp3`], [`gelsd`]), low-rank updates ([`cholupdate`], [`qrupdate_rank1`],
//!   [`qr_insert_col`]), strided & variable-size batched kernels, mixed-precision refinement
//!   ([`mixed_precision_dense_cholesky_solve`], [`mixed_precision_dense_lu_solve`]), and low-precision
//!   Tensor Core acceleration ([`LowPrecision`], [`TensorCoreCapabilities`], [`gemm_mixed`],
//!   [`gemm_f16`], [`gemm_bf16`], [`csr_spmm_mixed`], [`csr_sddmm_mixed`]).
//! - **Sparse Formats, SpBLAS & Solvers**: [`CsrMatrix`], [`CsrMatrix64`], [`CscMatrix`],
//!   [`CooMatrix`], [`BsrMatrix`], [`VbsrMatrix`], [`SellCsMatrix`], [`BlockedEllMatrix`],
//!   [`SparseVec`], [`csr_spmv`], [`csr_spmm`], [`csr_spgemm`], [`csr_geam`], [`csr_sptrsv`],
//!   [`csr_spsm`], [`csr_sddmm`], [`coo_to_csr`], [`radix_sort_u32_pairs`]; sparse direct
//!   solvers ([`SparseCholesky`], [`SparseLdlt`], [`SparseLu`], [`SparseQr`], 64-bit `*64`,
//!   [`BatchedSparseCholesky`], [`SparseSchurSolver`], [`HybridSparseCholesky`], banded
//!   [`gtsv2`]/[`gpsv_strided_batch`]); and Krylov solvers ([`PcgSolver`], [`GmresSolver`],
//!   [`FgmresSolver`], [`FcgSolver`], [`BiCgStabSolver`], [`MinresSolver`], [`CgnrSolver`],
//!   [`LsqrSolver`], [`LsmrSolver`], [`IdrsSolver`]).
//! - **Preconditioners, AMG & Ordering**: [`AmgPreconditioner`], [`AdditiveSchwarzPreconditioner`],
//!   [`ParIc0Preconditioner`], [`ParIlu0Preconditioner`], [`Ic0Preconditioner`],
//!   [`Ilu0Preconditioner`], [`IckPreconditioner`], [`IlukPreconditioner`], [`IlutPreconditioner`],
//!   [`SpaiPreconditioner`], [`AinvPreconditioner`], [`BsrIc0Preconditioner`],
//!   [`BsrIlu0Preconditioner`], [`BlockSchurEliminator`], [`NystromPreconditioner`],
//!   [`Ordering`], [`rcm_order`], [`multicolor_order`], [`gpu_graph_coloring`],
//!   [`equilibrate_csr`], [`mc64_matching`].
//! - **Spectral, Randomized, Tensors & Stochastic Trace**: dense [`syevd`], [`sygvd`], [`gesvd`],
//!   [`gehrd`], [`gees`], [`geev`], [`syevd_strided_batched`], [`gesvd_strided_batched`]; sparse
//!   [`lobpcg_solve`], [`lanczos_eig`], [`arnoldi_eig`], [`shift_invert_sym_eig`],
//!   [`shift_invert_nonsym_eig`]; randomized [`rsvd_csr`], [`rsvd_dense`], [`nystrom_approx`],
//!   [`nystrom_pcg_solve`], [`interpolative_decomp`], [`cur_decomp`]; tensor decompositions
//!   ([`DenseTensor`], [`hosvd`], [`tucker_hooi`], [`cp_als`], [`tt_svd`], [`tt_round`]); and
//!   stochastic trace/diagonal estimators ([`hutchpp_trace`], [`hutchpp_trace_fun`],
//!   [`hutchpp_trace_expmv`], [`xtrace`], [`xtrace_diag`], [`xtrace_diag_nonsym`]).
//! - **Complex Arithmetic (`Complex<f32>` / `Complex<f64>`)**: [`Complex`], [`Complex32`],
//!   [`Complex64`], [`ComplexDeviceVec`], [`ComplexDenseMatrix`], [`ComplexCsrMatrix`],
//!   [`ComplexCsrMatrix64`], [`ComplexBsrMatrix`], [`ComplexCscMatrix`], complex BLAS/SpBLAS
//!   ([`zgemm`], [`zherk`], [`ztrsm`], [`zcsr_spmv`], [`zcsr_spmm`], [`zcsr_spgemm`]), complex
//!   dense direct & spectral ([`zpotrf`], [`zgetrf`], [`zgeqrf`], [`zheevd`], [`zhegvd`],
//!   [`zgesvd`]), complex sparse direct ([`ComplexSparseCholesky`], [`ComplexSparseLdlt`],
//!   [`ComplexSparseLu`], [`ComplexSparseQr`]), and complex Krylov ([`zpcg_solve`],
//!   [`zgmres_solve`], [`zbicgstab_solve`], [`zminres_solve`], [`zcocg_solve`], [`zcsym_solve`]).
//! - **Matrix Functions & Control Theory**: [`expm`], [`zexpm`], [`expm_frechet`], [`expmv`],
//!   [`expmv_symmetric`], [`zexpmv`], [`sqrtm`], [`zsqrtm`], [`polar`], [`logm`], [`zlogm`],
//!   [`powm`], [`zpowm`], [`sylvester`], [`dsylvester`], [`lyap`], [`lyap_chol`], [`dlyap`],
//!   [`care`], [`dare`], [`lyap_low_rank_eksm`], [`lyap_low_rank_adi`],
//!   [`sylvester_low_rank_eksm`].
//! - **Optimization & Nonlinear Solvers**: [`LevenbergMarquardtSolver`], [`DoglegSolver`],
//!   [`RobustLoss`], [`eval_robust_loss_and_weights`], [`JfnkSolver`], [`AndersonAccelerator`],
//!   and [`AdmmQpSolver`].
//! - **Multi-GPU & Distributed Linear Algebra**: [`distributed`] module, [`Communicator`],
//!   [`SingleRankComm`], [`InProcessComm`], [`MpiComm`], [`MultiGpuContext`],
//!   [`DistributedCsrMatrix`], [`dist_csr_spmv`], [`dist_csr_spmm`], [`dist_pcg_solve`],
//!   [`dist_gmres_solve`], [`dist_bicgstab_solve`], [`DistributedSparseCholesky`],
//!   [`DistributedSparseLdlt`], [`DistributedSparseLu`], [`MultiGpuSparseCholesky`],
//!   [`MultiGpuSparseLdlt`], [`MultiGpuSparseLu`].
//! - **Advanced / Low-Level Escape Hatches**: [`low_level`] (custom kernel scratch buffers,
//!   symbolic ordering internals, multi-stream pool, and the raw `cubecl` crate).

// CubeCL 0.11 switched `#[cube]` kernel parameters from `Array<T>` to `&[T]` / `&mut [T]` and
// exposes kernel bodies to Clippy, triggering Rust std slice suggestions (`slice.swap`,
// `copy_from_slice`, `for v in slice`, `a[i] *= x`, by-value `Slice` in `cmma::load`) that are
// invalid or unsupported inside CubeCL GPU kernel IR.
#![allow(
    clippy::assign_op_pattern,
    clippy::manual_swap,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::needless_borrow
)]

mod admm_qp;
mod amg;
mod banded;
mod batched;
mod blas1;
mod blas2;
mod blas3;
mod bsr;
mod cholesky;
mod complex;
mod complex_dense;
mod complex_krylov;
mod complex_sparse;
mod complex_spectral;
mod context;
mod csr64;
mod dense;
mod descriptors;
pub mod distributed;
mod eigen;
mod equilibration;
mod error;
mod geev;
mod geqp3;
mod gpu_interop;
mod id_cur;
mod ilu_fill;
mod interop;
mod krylov;
mod krylov_eigen;
mod krylov_ext;
mod lobpcg;
mod lu;
mod mat_eq;
mod matfun;
mod nlls;
mod nonlinear;
mod nystrom;
mod ordering;
mod par_ilu;
mod pcg;
mod precond;
mod qr;
mod radix_sort;
mod rank_updates;
mod refinement;
mod riccati;
mod rsvd;
mod schwarz;
mod shift_invert;
mod smoothers;
mod spai;
mod sparse_cholesky;
mod sparse_direct;
mod sparse_formats;
mod sparse_ldlt;
mod sparse_lu;
mod sparse_lyap;
mod sparse_ops;
mod sparse_qr;
mod spectral_common;
mod spgemm;
mod spmm;
mod spmv;
mod sptrsv;
mod stream;
mod svd;
mod symbolic;
mod sytrf;
mod tensor;
mod tensor_core;
mod trace;
mod traits;
mod two_stage;
mod types;
mod vbatched;
mod vbsr;

// ----------------------------------------------------------------------------
// Context, Backend & Scalar Ergonomics
// ----------------------------------------------------------------------------
pub use context::{Backend, GpuContext, Scalar, client_supports_float, sync_device};
pub use cubecl::client::Client;
#[cfg(feature = "cuda")]
pub use cubecl::cuda::{CudaDevice, CudaRuntime};
#[cfg(feature = "hip")]
pub use cubecl::hip::{AmdDevice, HipRuntime};
#[cfg(all(feature = "metal-native", target_vendor = "apple"))]
pub use cubecl::metal::{MetalDevice, MetalRuntime};
#[cfg(feature = "wgpu")]
pub use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

// ----------------------------------------------------------------------------
// Core Error, Descriptors, Containers & Traits
// ----------------------------------------------------------------------------
pub use batched::{
    BatchedCholeskyStatus, BatchedDenseMatrix, BatchedLuPivots, BatchedLuStatus,
    gemm_strided_batched, geqrf_strided_batched, getrf_strided_batched,
    getrf_strided_batched_device_status, getrs_strided_batched, getrs_vec_strided_batched,
    ormqr_strided_batched, potrf_strided_batched, potrf_strided_batched_device_status,
    potrs_strided_batched, potrs_vec_strided_batched, qr_solve_strided_batched,
    syrk_strided_batched, trsm_strided_batched,
};
pub use bsr::{
    BsrIc0Preconditioner, BsrIlu0Preconditioner, BsrMatrix, BsrSpgemmPlan, BsrTriangularAnalysis,
    bsr_gram, bsr_spgemm, bsr_spmm, bsr_spmv, bsr_spmv_op, bsr_sptrsv, bsr_transpose,
};
pub use dense::{DenseMatrix, DenseView, DenseViewMut, cast_dense, dense_add_diagonal};
pub use descriptors::{Diag, Side, Transpose, Uplo};
pub use error::{LibreSparseError, Result};
pub use interop::MatrixMarketSymmetry;
pub use traits::{DirectSolver, LinearOperator, Preconditioner, RectangularOperator};
pub use types::{
    CsrMatrix, CsrMatrix64, DeviceScalar, DeviceVec, csr_add_diagonal, csr_cast_values,
    csr_row_norms_sq, csr_scale_cols,
};
pub use vbsr::{
    BlockSchurEliminator, SchurCsrPlan, SchurLinearOperator, VbsrMatrix, vbsr_spmv, vbsr_spmv_op,
};

// ----------------------------------------------------------------------------
// BLAS L1/L2/L3 & Sparse Algebra
// ----------------------------------------------------------------------------
pub use blas1::{
    axpby, axpy, axpy_device, cast_vec, cast_vec_into, dot, dot_into, iamax, inf_norm,
    inf_norm_into, nrm2, nrm2_into, scal, scal_device,
};
pub use blas2::{gemv, trsv};
pub use blas3::{gemm, gemm_view, syrk, syrk_view, trsm, trsm_view};
pub use radix_sort::{
    coo_to_csr, coo_to_csr_device, radix_sort_u32_pairs, radix_sort_u32_pairs_device,
};
pub use spgemm::{CsrGeamPlan, CsrSpgemmPlan, csr_geam, csr_gram, csr_spgemm};
pub use spmm::{CsrTransposePlan, csr_spmm, csr_spmv_op, csr_transpose};
pub use spmv::{csr_spmv, csr_spmv_i64};
pub use sptrsv::{CsrTriangularAnalysis, csr_sptrsv};

// ----------------------------------------------------------------------------
// Dense Direct Solvers, Eigensolvers & SVD
// ----------------------------------------------------------------------------
pub use cholesky::{
    CholeskyStatus, DenseCholesky, potrf, potrf_device_status, potrf_uplo,
    potrf_uplo_device_status, potrs, potrs_uplo, potrs_vec, potrs_vec_uplo,
};
pub use eigen::{EigJob, EigenResult, GenEigType, syevd, sygvd};
pub use geqp3::{
    Geqp3Result, QrPivotedSolveMatResult, QrPivotedSolveResult, geqp3, qr_pivoted_solve,
    qr_pivoted_solve_mat,
};
pub use lu::{
    DenseLu, LuPivots, LuStatus, getrf, getrf_device_status, getrs, getrs_vec, lu_solve,
    lu_solve_mat,
};
pub use qr::{geqrf, ormqr, ormqr_vec, qr_solve, qr_solve_mat};
pub use svd::{GelsdMatResult, GelsdResult, SvdJob, SvdResult, gelsd, gelsd_mat, gesvd};

// ----------------------------------------------------------------------------
// Iterative Solvers, Smoothers & Preconditioners
// ----------------------------------------------------------------------------
pub use amg::{
    AmgConfig, AmgCycle, AmgHierarchyStats, AmgMethod, AmgPreconditioner, AmgSmootherKind,
    CoarseSolverKind,
};
pub use ilu_fill::{
    IckConfig, IckPreconditioner, IlukConfig, IlukPreconditioner, IlutConfig, IlutPreconditioner,
};
pub use krylov::{
    BiCgStabSolver, CgnrSolver, CsrTransposePair, GmresConfig, GmresSolver, MinresSolver,
    bicgstab_solve, cgnr_solve, gmres_solve, minres_solve,
};
pub use krylov_ext::{
    FcgConfig, FcgSolver, FgmresSolver, IdrsConfig, IdrsSolver, LsmrSolver, LsqrSolver, fcg_solve,
    fgmres_solve, idrs_solve, lsmr_solve, lsqr_solve,
};
pub use par_ilu::{ParIc0Preconditioner, ParIlu0Preconditioner, ParIluApplyMode, ParIluConfig};
pub use pcg::{
    IdentityPreconditioner, IterativeConfig, JacobiPreconditioner, PcgSolver, SolveReport,
    pcg_solve,
};
pub use precond::{BlockJacobiPreconditioner, Ic0Preconditioner, Ilu0Preconditioner};
pub use smoothers::{
    ChebyshevConfig, ChebyshevSmoother, GraphColoring, L1JacobiSmoother, MulticolorGsConfig,
    MulticolorGsSmoother, Smoother, SweepDirection, estimate_spectral_radius, gpu_graph_coloring,
};
pub use spai::{AinvConfig, AinvPreconditioner, SpaiConfig, SpaiPattern, SpaiPreconditioner};

// ----------------------------------------------------------------------------
// Sparse Direct Solvers, Orderings, Equilibration & Mixed-Precision Refinement
// ----------------------------------------------------------------------------
pub use equilibration::{
    EquilibrationConfig, EquilibrationMethod, EquilibrationResult, Mc64Result, equilibrate_csr,
    mc64_matching, mc64_matching_csr,
};
pub use ordering::{
    Ordering, csr_bandwidth_and_profile, csr_permute, csr_permute_symmetric, k_way_partition,
    k_way_partition_csr, multicolor_order, rcm_order, rcm_order_csr,
};
pub use refinement::{
    RefinementConfig, RefinementReport, mixed_precision_dense_cholesky_solve,
    mixed_precision_dense_lu_solve, mixed_precision_gmres_ir_refine,
    mixed_precision_sparse_cholesky_refine, mixed_precision_sparse_cholesky_solve,
    mixed_precision_sparse_ldlt_refine, mixed_precision_sparse_ldlt_solve,
    mixed_precision_sparse_lu_refine, mixed_precision_sparse_lu_solve,
};
pub use sparse_cholesky::SparseCholesky;
pub use sparse_ldlt::{Inertia, LdltConfig, LdltInertiaStatus, SparseLdlt};
pub use sparse_lu::{SparseLu, SparseLuConfig, SymbolicLu};
pub use sparse_qr::{SparseQr, SymbolicQr};
pub use symbolic::{SupernodeConfig, SymbolicCholesky};

// ----------------------------------------------------------------------------
// Sparse Iterative Eigensolvers & Randomized / Truncated SVD
// ----------------------------------------------------------------------------
pub use krylov_eigen::{
    ArnoldiConfig, LanczosConfig, arnoldi_eig, lanczos_eig, lanczos_eig_b_inner,
};
pub use lobpcg::{LobpcgConfig, lobpcg_solve, lobpcg_solve_generalized};
pub use nystrom::{
    NystromApprox, NystromConfig, NystromPreconditioner, NystromSketch, ShiftedOperator,
    nystrom_approx, nystrom_approx_csr, nystrom_approx_dense, nystrom_pcg_solve,
};
pub use rsvd::{
    RsvdConfig, TruncatedSvdResult, rsvd_csr, rsvd_csr_pair, rsvd_dense, rsvd_operator,
};
pub use shift_invert::{
    ShiftInvertNonSymConfig, ShiftInvertNonSymOperator, ShiftInvertSymConfig,
    ShiftInvertSymOperator, shift_invert_nonsym_eig, shift_invert_nonsym_eig_with_operator,
    shift_invert_sym_eig, shift_invert_sym_eig_with_operator,
};
pub use spectral_common::{EigenTarget, NonSymEigenResult, NonSymEigenTarget, SparseEigenResult};

// ----------------------------------------------------------------------------
// Dense LAPACK, Rank Updates & Variable-Batched Completeness
// ----------------------------------------------------------------------------
pub use geev::{GeevJob, GeevResult, GehrdResult, SchurJob, SchurResult, gees, geev, gehrd, orghr};
pub use rank_updates::{
    UpdateSign, cholupdate, cholupdate_rank_k, qr_append_row, qr_delete_col, qr_delete_row,
    qr_insert_col, qrupdate_rank1,
};
pub use sytrf::{DenseLdlt, SytrfPivots, sytrf, sytrf_solve, sytrf_solve_mat, sytrs, sytrs_vec};
pub use vbatched::{
    BatchedEigenResult, BatchedSvdResult, VariableBatchedMatrix, VariableBatchedPivots,
    VariableBatchedStatus, VariableBatchedTau, gemm_vbatched, geqrf_vbatched,
    gesvd_strided_batched, getrf_vbatched, getrf_vbatched_device_status, getrs_vbatched,
    ormqr_vbatched, potrf_vbatched, potrf_vbatched_device_status, potrs_vbatched,
    qr_solve_vbatched, syevd_strided_batched, trsm_vbatched,
};

// ----------------------------------------------------------------------------
// Complex Arithmetic (Complex<f32> / Complex<f64>)
// ----------------------------------------------------------------------------
pub use complex::{
    Complex, Complex32, Complex64, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec,
    ComplexLinearOperator, ComplexOp, ComplexPreconditioner, ComplexSparseHost,
    ComplexSparseRealImagHost, ComplexSymmetry, zaxpby, zaxpy, zconj, zcsr_spmm, zcsr_spmv,
    zcsr_spmv_op, zcsr_sptrsv, zdotc, zdotu, zdscal, zgemm, zgemv, zherk, ziamax, znrm2, zscal,
    zsyrk, ztrsm, ztrsv,
};
pub use complex_dense::{
    ComplexDenseCholesky, ComplexDenseLu, ComplexDenseQr, zgeqrf, zgetrf, zgetrs, zgetrs_vec,
    zlu_solve, zlu_solve_mat, zormqr, zpotrf, zpotrs, zpotrs_vec, zqr_solve, zqr_solve_mat, zunmqr,
};
pub use complex_krylov::{
    ComplexBiCgStabSolver, ComplexCocgSolver, ComplexCsymSolver, ComplexGmresSolver,
    ComplexIc0Preconditioner, ComplexIdentityPreconditioner, ComplexIlu0Preconditioner,
    ComplexJacobiPreconditioner, ComplexMinresSolver, ComplexPcgSolver, zbicgstab_solve,
    zcocg_solve, zcsym_solve, zgmres_solve, zminres_solve, zpcg_solve,
};
pub use complex_sparse::{
    ComplexSparseCholesky, ComplexSparseLdlt, ComplexSparseLu, ComplexSparseQr,
};
pub use complex_spectral::{ComplexEigenResult, ComplexSvdResult, zgesvd, zheevd, zhegvd};

// ----------------------------------------------------------------------------
// Matrix Functions, 64-bit Sparse Pipeline & Zero-Copy GPU Interop
// ----------------------------------------------------------------------------
pub use csr64::{
    CsrTriangularAnalysis64, SparseCholesky64, SparseLdlt64, SparseLu64, SparseQr64, csr_geam_i64,
    csr_spgemm_i64, csr_spmm_i64, csr_spmv_op_i64, csr_sptrsv_i64, csr_transpose_i64,
};
#[cfg(feature = "cuda")]
pub use gpu_interop::{
    CudaBufferView, complex_dense_as_cuda_views, complex_vec_as_cuda_views,
    csr_update_values_from_cuda_ptr, csr_values_as_cuda_view, csr64_update_values_from_cuda_ptr,
    csr64_values_as_cuda_view, cuda_ctx_synchronize, cuda_device_alloc, cuda_device_free,
    cuda_memcpy_dtod, cuda_memcpy_dtoh, cuda_memcpy_htod, dense_as_cuda_view,
    dense_copy_from_cuda_ptr, dense_copy_to_cuda_ptr, dense_from_cuda_ptr, vec_as_cuda_view,
    vec_copy_from_cuda_ptr, vec_copy_to_cuda_ptr, vec_from_cuda_ptr,
};
pub use gpu_interop::{GpuBufferDesc, GpuMemoryKind};
#[cfg(feature = "wgpu")]
pub use gpu_interop::{
    WgpuBufferView, csr_values_as_wgpu_view, csr64_values_as_wgpu_view, dense_as_wgpu_view,
    dense_copy_to_wgpu_buffer, dense_from_wgpu_buffer, vec_as_wgpu_view, vec_copy_to_wgpu_buffer,
    vec_from_wgpu_buffer,
};
#[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
pub use gpu_interop::{adopt_vk_buffer_as_wgpu, vec_from_vk_buffer};
pub use matfun::{
    ComplexExpmvResult, ComplexLogmResult, ComplexPowmResult, ComplexSqrtmResult,
    ExpmFrechetResult, ExpmvConfig, ExpmvResult, LogmConfig, LogmResult, PolarConfig, PolarResult,
    PowmConfig, PowmResult, SqrtmConfig, SqrtmResult, expm, expm_frechet, expmv, expmv_symmetric,
    logm, polar, powm, sqrtm, zexpm, zexpmv, zlogm, zpowm, zsqrtm,
};

// ----------------------------------------------------------------------------
// Control Theory, Matrix Equations & Sparse Low-Rank Solvers
// ----------------------------------------------------------------------------
pub use mat_eq::{dlyap, dsylvester, lyap, lyap_chol, sylvester};
pub use riccati::{CareMethod, RiccatiConfig, RiccatiResult, care, dare};
pub use sparse_lyap::{
    EksmConfig, LowRankAdiConfig, LowRankLyapResult, LowRankSylvesterResult, lyap_low_rank_adi,
    lyap_low_rank_eksm, sylvester_low_rank_eksm,
};

// ----------------------------------------------------------------------------
// Complete cuSPARSE & cuDSS Drop-In Parity
// ----------------------------------------------------------------------------
pub use banded::{
    gpsv_strided_batch, gtsv2, gtsv2_nopivot, gtsv2_nopivot_strided_batch, gtsv2_strided_batch,
    zgpsv_strided_batch, zgtsv2, zgtsv2_nopivot, zgtsv2_nopivot_strided_batch,
    zgtsv2_strided_batch,
};
pub use sparse_direct::{
    BatchedSparseCholesky, BatchedSparseLdlt, BatchedSparseLu, HybridMemoryConfig,
    HybridSparseCholesky, HybridStats, IrConfig, IrReport, LogDetResult, MemoryEstimate,
    SchurFactorKind, SparseSchurSolver,
};
pub use sparse_ops::{
    ComplexBsrMatrix, ComplexCscMatrix, ComplexCsrMatrix64, ComplexSparseCholesky64,
    ComplexSparseLdlt64, ComplexSparseLu64, ComplexSparseQr64, CooMatrix, CscMatrix, SparseVec,
    bsr_spsm, coo_spmv, coo_to_csr_i64, csc_spmm, csc_spmv, csc_spmv_op, csc_to_csr, csr_prune,
    csr_sddmm, csr_sort_indices, csr_spsm, csr_spsm_i64, csr_spsm_op, csr_to_coo, csr_to_csc,
    csr_to_dense, dense_to_csr, gather_vec, scatter_vec, spvec_axpby, spvec_rot, spvv, zbsr_spmm,
    zbsr_spmv, zcoo_to_csr, zcsc_spmm, zcsc_spmv, zcsr_geam, zcsr_sddmm, zcsr_spgemm,
    zcsr_spmm_i64, zcsr_spmv_i64, zcsr_spsm, zcsr_spsm_i64, zcsr_sptrsv_i64, zcsr_to_dense,
    zcsr_transpose, zdense_to_csr,
};

// ----------------------------------------------------------------------------
// Specialized GPU Sparse Formats & Overlapping Domain Decomposition
// ----------------------------------------------------------------------------
pub use schwarz::{
    AdditiveSchwarzPreconditioner, CoarseSpaceKind, LocalSolverKind, SchwarzConfig, SchwarzVariant,
};
pub use sparse_formats::{
    BlockedEllMatrix, SellCsConfig, SellCsMatrix, blocked_ell_spmm, blocked_ell_spmv,
    blocked_ell_spmv_op, blocked_ell_to_csr, bsr_to_blocked_ell, csr_to_blocked_ell, csr_to_sellcs,
    csr_to_sellcs_with_config, sellcs_spmm, sellcs_spmv, sellcs_spmv_op, sellcs_to_csr,
};

// ----------------------------------------------------------------------------
// GPU Optimization & Nonlinear Solvers
// ----------------------------------------------------------------------------
pub use admm_qp::{AdmmQpConfig, AdmmQpReport, AdmmQpSolution, AdmmQpSolver, QP_INFTY, QpStatus};
pub use nlls::{
    BlockSchurMethod, BlockSchurNormalEquations, BlockSchurProblem, DoglegConfig, DoglegSolver,
    LevenbergMarquardtSolver, LmConfig, NllsJacobian, NllsLinearSolver, NllsProblem, NllsReport,
    NllsTermination, RobustLoss, eval_robust_loss_and_weights,
};
pub use nonlinear::{
    AndersonAccelerator, AndersonConfig, AndersonReport, FiniteDiffScheme, ForcingStrategy,
    JfnkConfig, JfnkKrylovMethod, JfnkReport, JfnkSolver, NonlinearSystem,
};

// ----------------------------------------------------------------------------
// GPU Tensor Decompositions (DenseTensor, Tucker/HOSVD/HOOI, CP-ALS, TT-SVD)
// ----------------------------------------------------------------------------
pub use tensor::{
    CpConfig, CpDecomposition, CpInit, DenseTensor, TtConfig, TtTensor, TuckerConfig,
    TuckerDecomposition, cp_als, hosvd, hosvd_with_config, mttkrp, tt_round, tt_svd, tucker_hooi,
};

// ----------------------------------------------------------------------------
// GPU Interpolative Decomposition (ID) & CUR Matrix Factorizations
// ----------------------------------------------------------------------------
pub use id_cur::{
    CurConfig, CurCoreMethod, CurDecomposition, IdConfig, IdMethod, IdSide, InterpolativeDecomp,
    cur_decomp, interpolative_decomp,
};

// ----------------------------------------------------------------------------
// Stochastic Trace & Diagonal Estimation (Hutch++ / XTrace / XDiag)
// ----------------------------------------------------------------------------
pub use trace::{
    HutchppConfig, MatrixFunTraceConfig, MatrixFunction, ProbeDistribution, TraceResult,
    XTraceConfig, XTraceDiagResult, hutchpp_trace, hutchpp_trace_expmv, hutchpp_trace_fun,
    hutchpp_trace_fun_with, xtrace, xtrace_diag, xtrace_diag_nonsym,
};

// ----------------------------------------------------------------------------
// Low-Precision Tensor Core Mixed-Precision (f16 / bf16 / tf32)
// ----------------------------------------------------------------------------
pub use tensor_core::{
    LowPrecision, LowPrecisionRefinementConfig, RefinementStrategy, TensorCoreCapabilities, bf16,
    csr_sddmm_bf16, csr_sddmm_f16, csr_sddmm_mixed, csr_spmm_bf16, csr_spmm_f16, csr_spmm_mixed,
    f16, gemm_bf16, gemm_bf16_out_bf16, gemm_f16, gemm_f16_out_f16, gemm_mixed,
    mixed_precision_dense_cholesky_lowp_solve, mixed_precision_dense_lu_lowp_solve,
    mixed_precision_sparse_cholesky_lowp_solve, mixed_precision_sparse_lu_lowp_solve,
    supports_tensor_core, tensor_core_capabilities, tf32,
};

// ----------------------------------------------------------------------------
// Multi-GPU & Distributed Linear Algebra (cuDSS MG / cuSPARSE Mg Parity)
// ----------------------------------------------------------------------------
pub use distributed::{
    BlockJacobiLocalSolver, Communicator, DistBlockJacobiPreconditioner,
    DistIdentityPreconditioner, DistJacobiPreconditioner, DistRasPreconditioner,
    DistributedCsrMatrix, DistributedDenseMatrix, DistributedLinearOperator,
    DistributedPreconditioner, DistributedSparseCholesky, DistributedSparseLdlt,
    DistributedSparseLu, DistributedVec, DomainDecompositionPlan, HaloExchangePlan, InProcessComm,
    MpiComm, MultiGpuContext, MultiGpuSparseCholesky, MultiGpuSparseLdlt, MultiGpuSparseLu,
    RowPartition, SingleRankComm, dist_axpy, dist_bicgstab_solve, dist_csr_spmm, dist_csr_spmv,
    dist_dot, dist_gmres_solve, dist_nrm2, dist_pcg_solve, dist_scal,
};
#[cfg(feature = "cuda")]
pub use distributed::{cuda_device_count, cuda_peer_matrix};

// ----------------------------------------------------------------------------
// Curated Prelude & Low-Level Escape Hatch
// ----------------------------------------------------------------------------

/// Curated re-exports of the most commonly used `libresparse` types, traits, solvers, and
/// functions for quick, ergonomic imports (`use libresparse::prelude::*;`).
///
/// Includes:
/// - **Context & Backends**: [`GpuContext`], [`Backend`], [`Scalar`], [`sync_device`], and
///   feature-gated CUDA/WGPU device and buffer-view types.
/// - **Containers & Descriptors**: [`DeviceVec`], [`DeviceScalar`], [`DenseMatrix`],
///   [`DenseView`], [`DenseViewMut`], [`CsrMatrix`], [`CsrMatrix64`], [`CscMatrix`],
///   [`CooMatrix`], [`BsrMatrix`], [`VbsrMatrix`], [`SellCsMatrix`], [`BlockedEllMatrix`],
///   [`SparseVec`], [`DenseTensor`], [`Complex`], [`Transpose`], [`Uplo`], [`Diag`], [`Side`],
///   [`LibreSparseError`], and [`Result`].
/// - **Traits & Solvers**: [`LinearOperator`], [`Preconditioner`], [`RectangularOperator`],
///   [`DirectSolver`], dense & sparse direct factorizations, Krylov solvers, preconditioners,
///   smoothers, spectral/randomized decompositions, matrix functions, control-theory solvers,
///   nonlinear/QP optimization, Tensor Core mixed-precision kernels, and multi-GPU/distributed
///   primitives.
///
/// For minimal namespace pollution in library crates, prefer importing specific items from the
/// crate root (e.g., `use libresparse::{GpuContext, CsrMatrix, SparseCholesky};`).
pub mod prelude {
    pub use crate::context::{Backend, GpuContext, Scalar, sync_device};
    #[cfg(feature = "hip")]
    pub use crate::{AmdDevice, HipRuntime};
    #[cfg(feature = "cuda")]
    pub use crate::{CudaBufferView, CudaDevice, CudaRuntime};
    #[cfg(all(feature = "metal-native", target_vendor = "apple"))]
    pub use crate::{MetalDevice, MetalRuntime};
    #[cfg(feature = "wgpu")]
    pub use crate::{WgpuBufferView, WgpuDevice, WgpuRuntime};

    pub use crate::{
        AdditiveSchwarzPreconditioner, AdmmQpConfig, AdmmQpReport, AdmmQpSolution, AdmmQpSolver,
        AinvConfig, AinvPreconditioner, AmgConfig, AmgCycle, AmgHierarchyStats, AmgMethod,
        AmgPreconditioner, AmgSmootherKind, AndersonAccelerator, AndersonConfig, AndersonReport,
        ArnoldiConfig, BatchedEigenResult, BatchedSparseCholesky, BatchedSparseLdlt,
        BatchedSparseLu, BatchedSvdResult, BiCgStabSolver, BlockJacobiPreconditioner,
        BlockSchurEliminator, BlockSchurMethod, BlockSchurNormalEquations, BlockSchurProblem,
        BlockedEllMatrix, BsrIc0Preconditioner, BsrIlu0Preconditioner, BsrMatrix, BsrSpgemmPlan,
        BsrTriangularAnalysis, CareMethod, CgnrSolver, ChebyshevConfig, ChebyshevSmoother,
        CoarseSolverKind, CoarseSpaceKind, Complex, Complex32, Complex64, ComplexBiCgStabSolver,
        ComplexBsrMatrix, ComplexCocgSolver, ComplexCscMatrix, ComplexCsrMatrix,
        ComplexCsrMatrix64, ComplexCsymSolver, ComplexDenseCholesky, ComplexDenseLu,
        ComplexDenseMatrix, ComplexDenseQr, ComplexDeviceVec, ComplexEigenResult,
        ComplexExpmvResult, ComplexGmresSolver, ComplexIc0Preconditioner,
        ComplexIdentityPreconditioner, ComplexIlu0Preconditioner, ComplexJacobiPreconditioner,
        ComplexLinearOperator, ComplexLogmResult, ComplexMinresSolver, ComplexOp, ComplexPcgSolver,
        ComplexPowmResult, ComplexPreconditioner, ComplexSparseCholesky, ComplexSparseCholesky64,
        ComplexSparseLdlt, ComplexSparseLdlt64, ComplexSparseLu, ComplexSparseLu64,
        ComplexSparseQr, ComplexSparseQr64, ComplexSqrtmResult, ComplexSvdResult, ComplexSymmetry,
        CooMatrix, CpConfig, CpDecomposition, CpInit, CscMatrix, CsrMatrix, CsrMatrix64,
        CsrTransposePair, CsrTriangularAnalysis64, CurConfig, CurCoreMethod, CurDecomposition,
        DenseCholesky, DenseLdlt, DenseLu, DenseMatrix, DenseTensor, DenseView, DenseViewMut,
        DeviceScalar, DeviceVec, Diag, DirectSolver, DoglegConfig, DoglegSolver, EigenTarget,
        EksmConfig, EquilibrationConfig, EquilibrationMethod, EquilibrationResult,
        ExpmFrechetResult, ExpmvConfig, ExpmvResult, FcgConfig, FcgSolver, FgmresSolver,
        FiniteDiffScheme, ForcingStrategy, GeevJob, GeevResult, GehrdResult, GelsdMatResult,
        GelsdResult, GenEigType, Geqp3Result, GmresConfig, GmresSolver, GpuBufferDesc,
        GpuMemoryKind, GraphColoring, HutchppConfig, HybridMemoryConfig, HybridSparseCholesky,
        HybridStats, Ic0Preconditioner, IckConfig, IckPreconditioner, IdConfig, IdMethod, IdSide,
        IdentityPreconditioner, IdrsConfig, IdrsSolver, Ilu0Preconditioner, IlukConfig,
        IlukPreconditioner, IlutConfig, IlutPreconditioner, Inertia, InterpolativeDecomp, IrConfig,
        IrReport, IterativeConfig, JacobiPreconditioner, JfnkConfig, JfnkKrylovMethod, JfnkReport,
        JfnkSolver, L1JacobiSmoother, LanczosConfig, LdltConfig, LevenbergMarquardtSolver,
        LibreSparseError, LinearOperator, LmConfig, LobpcgConfig, LocalSolverKind, LogDetResult,
        LogmConfig, LogmResult, LowPrecision, LowPrecisionRefinementConfig, LowRankAdiConfig,
        LowRankLyapResult, LowRankSylvesterResult, LsmrSolver, LsqrSolver, MatrixFunTraceConfig,
        MatrixFunction, MatrixMarketSymmetry, Mc64Result, MemoryEstimate, MinresSolver,
        MulticolorGsConfig, MulticolorGsSmoother, NllsJacobian, NllsLinearSolver, NllsProblem,
        NllsReport, NllsTermination, NonSymEigenResult, NonSymEigenTarget, NonlinearSystem,
        NystromApprox, NystromConfig, NystromPreconditioner, NystromSketch, Ordering,
        ParIc0Preconditioner, ParIlu0Preconditioner, ParIluApplyMode, ParIluConfig, PcgSolver,
        PolarConfig, PolarResult, PowmConfig, PowmResult, Preconditioner, ProbeDistribution,
        QP_INFTY, QpStatus, QrPivotedSolveMatResult, QrPivotedSolveResult, RectangularOperator,
        RefinementConfig, RefinementReport, RefinementStrategy, Result, RiccatiConfig,
        RiccatiResult, RobustLoss, RsvdConfig, SchurCsrPlan, SchurFactorKind, SchurJob,
        SchurLinearOperator, SchurResult, SchwarzConfig, SchwarzVariant, SellCsConfig,
        SellCsMatrix, ShiftInvertNonSymConfig, ShiftInvertNonSymOperator, ShiftInvertSymConfig,
        ShiftInvertSymOperator, ShiftedOperator, Side, Smoother, SolveReport, SpaiConfig,
        SpaiPattern, SpaiPreconditioner, SparseCholesky, SparseCholesky64, SparseEigenResult,
        SparseLdlt, SparseLdlt64, SparseLu, SparseLu64, SparseLuConfig, SparseQr, SparseQr64,
        SparseSchurSolver, SparseVec, SqrtmConfig, SqrtmResult, SweepDirection, SymbolicLu,
        SymbolicQr, SytrfPivots, TensorCoreCapabilities, TraceResult, Transpose,
        TruncatedSvdResult, TtConfig, TtTensor, TuckerConfig, TuckerDecomposition, UpdateSign,
        Uplo, VariableBatchedMatrix, VariableBatchedPivots, VariableBatchedStatus,
        VariableBatchedTau, VbsrMatrix, XTraceConfig, XTraceDiagResult, arnoldi_eig, bf16,
        bicgstab_solve, blocked_ell_spmm, blocked_ell_spmv, blocked_ell_spmv_op,
        blocked_ell_to_csr, bsr_gram, bsr_spgemm, bsr_spmm, bsr_spmv, bsr_spmv_op, bsr_spsm,
        bsr_sptrsv, bsr_to_blocked_ell, bsr_transpose, care, cgnr_solve, cholupdate,
        cholupdate_rank_k, coo_spmv, coo_to_csr_i64, cp_als, csc_spmm, csc_spmv, csc_spmv_op,
        csc_to_csr, csr_bandwidth_and_profile, csr_geam_i64, csr_permute, csr_permute_symmetric,
        csr_prune, csr_sddmm, csr_sddmm_bf16, csr_sddmm_f16, csr_sddmm_mixed, csr_sort_indices,
        csr_spgemm_i64, csr_spmm_bf16, csr_spmm_f16, csr_spmm_i64, csr_spmm_mixed, csr_spmv_op_i64,
        csr_spsm, csr_spsm_i64, csr_spsm_op, csr_sptrsv_i64, csr_to_blocked_ell, csr_to_coo,
        csr_to_csc, csr_to_dense, csr_to_sellcs, csr_to_sellcs_with_config, csr_transpose_i64,
        cur_decomp, dare, dense_to_csr, dlyap, dsylvester, equilibrate_csr,
        estimate_spectral_radius, eval_robust_loss_and_weights, expm, expm_frechet, expmv,
        expmv_symmetric, f16, fcg_solve, fgmres_solve, gather_vec, gees, geev, gehrd, gelsd,
        gelsd_mat, gemm_bf16, gemm_bf16_out_bf16, gemm_f16, gemm_f16_out_f16, gemm_mixed,
        gemm_vbatched, gemm_view, geqp3, geqrf_vbatched, gesvd_strided_batched, getrf_vbatched,
        getrf_vbatched_device_status, getrs_vbatched, gmres_solve, gpsv_strided_batch,
        gpu_graph_coloring, gtsv2, gtsv2_nopivot, gtsv2_nopivot_strided_batch, gtsv2_strided_batch,
        hosvd, hosvd_with_config, hutchpp_trace, hutchpp_trace_expmv, hutchpp_trace_fun,
        hutchpp_trace_fun_with, idrs_solve, interpolative_decomp, k_way_partition,
        k_way_partition_csr, lanczos_eig, lanczos_eig_b_inner, lobpcg_solve,
        lobpcg_solve_generalized, logm, lsmr_solve, lsqr_solve, lyap, lyap_chol, lyap_low_rank_adi,
        lyap_low_rank_eksm, mc64_matching, mc64_matching_csr, minres_solve,
        mixed_precision_dense_cholesky_lowp_solve, mixed_precision_dense_lu_lowp_solve,
        mixed_precision_dense_lu_solve, mixed_precision_gmres_ir_refine,
        mixed_precision_sparse_cholesky_lowp_solve, mixed_precision_sparse_ldlt_refine,
        mixed_precision_sparse_ldlt_solve, mixed_precision_sparse_lu_lowp_solve,
        mixed_precision_sparse_lu_refine, mixed_precision_sparse_lu_solve, mttkrp,
        multicolor_order, nystrom_approx, nystrom_approx_csr, nystrom_approx_dense,
        nystrom_pcg_solve, orghr, ormqr_vbatched, pcg_solve, polar, potrf_vbatched,
        potrf_vbatched_device_status, potrs_vbatched, powm, qr_append_row, qr_delete_col,
        qr_delete_row, qr_insert_col, qr_pivoted_solve, qr_pivoted_solve_mat, qr_solve_vbatched,
        qrupdate_rank1, rcm_order, rcm_order_csr, rsvd_csr, rsvd_csr_pair, rsvd_dense,
        rsvd_operator, scatter_vec, sellcs_spmm, sellcs_spmv, sellcs_spmv_op, sellcs_to_csr,
        shift_invert_nonsym_eig, shift_invert_nonsym_eig_with_operator, shift_invert_sym_eig,
        shift_invert_sym_eig_with_operator, spvec_axpby, spvec_rot, spvv, sqrtm,
        supports_tensor_core, syevd_strided_batched, sygvd, sylvester, sylvester_low_rank_eksm,
        syrk_view, sytrf, sytrf_solve, sytrf_solve_mat, sytrs, sytrs_vec, tensor_core_capabilities,
        tf32, trsm_vbatched, trsm_view, tt_round, tt_svd, tucker_hooi, vbsr_spmv, vbsr_spmv_op,
        xtrace, xtrace_diag, xtrace_diag_nonsym, zaxpby, zaxpy, zbicgstab_solve, zbsr_spmm,
        zbsr_spmv, zcocg_solve, zconj, zcoo_to_csr, zcsc_spmm, zcsc_spmv, zcsr_geam, zcsr_sddmm,
        zcsr_spgemm, zcsr_spmm, zcsr_spmm_i64, zcsr_spmv, zcsr_spmv_i64, zcsr_spmv_op, zcsr_spsm,
        zcsr_spsm_i64, zcsr_sptrsv, zcsr_sptrsv_i64, zcsr_to_dense, zcsr_transpose, zcsym_solve,
        zdense_to_csr, zdotc, zdotu, zdscal, zexpm, zexpmv, zgemm, zgemv, zgeqrf, zgesvd, zgetrf,
        zgetrs, zgetrs_vec, zgmres_solve, zgpsv_strided_batch, zgtsv2, zgtsv2_nopivot,
        zgtsv2_nopivot_strided_batch, zgtsv2_strided_batch, zheevd, zhegvd, zherk, ziamax, zlogm,
        zlu_solve, zlu_solve_mat, zminres_solve, znrm2, zormqr, zpcg_solve, zpotrf, zpotrs,
        zpotrs_vec, zpowm, zqr_solve, zqr_solve_mat, zscal, zsqrtm, zsyrk, ztrsm, ztrsv, zunmqr,
    };
    pub use crate::{
        BlockJacobiLocalSolver, Communicator, DistBlockJacobiPreconditioner,
        DistIdentityPreconditioner, DistJacobiPreconditioner, DistRasPreconditioner,
        DistributedCsrMatrix, DistributedDenseMatrix, DistributedLinearOperator,
        DistributedPreconditioner, DistributedSparseCholesky, DistributedSparseLdlt,
        DistributedSparseLu, DistributedVec, DomainDecompositionPlan, HaloExchangePlan,
        InProcessComm, MpiComm, MultiGpuContext, MultiGpuSparseCholesky, MultiGpuSparseLdlt,
        MultiGpuSparseLu, RowPartition, SingleRankComm, dist_axpy, dist_bicgstab_solve,
        dist_csr_spmm, dist_csr_spmv, dist_dot, dist_gmres_solve, dist_nrm2, dist_pcg_solve,
        dist_scal,
    };
    #[cfg(feature = "cuda")]
    pub use crate::{cuda_device_count, cuda_peer_matrix};
}

/// Advanced building blocks and low-level escape hatches for custom GPU algorithms.
///
/// Exposed separately from [`prelude`] for users writing custom iterative solvers,
/// preconditioners, symbolic analyzers, or multi-stream CubeCL pipelines:
/// - **Fused BLAS-1 & Krylov Helpers**: `DotScratch`, `dot_into_with_scratch`,
///   `hadamard_mul`, `add_diag_sq_mul`, `compute_alpha`, `compute_beta`, `pcg_update_x_r`,
///   and `pcg_update_p` for allocation-free, zero-host-sync GPU iteration loops.
/// - **Graph Ordering & Partitioning**: `amd_order`, `colamd_order`,
///   `nested_dissection_order`, `rcm_order`, `k_way_partition`, `multicolor_order`,
///   `gpu_graph_coloring`, and `estimate_spectral_radius`.
/// - **Multi-Stream Concurrency**: `StreamPool` and `multi_stream_supported` for
///   device-side cross-stream synchronization without host stalls.
/// - **Symbolic Cholesky Internals**: `SymbolicCholesky`, `SupernodeConfig`,
///   `elimination_tree`, `postorder_etree`, and `column_counts`.
/// - **Raw CubeCL Access**: Re-exports the underlying [`cubecl`] crate so callers can launch
///   custom `#[cube]` kernels directly on [`DeviceVec::as_array_arg`] /
///   [`DenseMatrix::as_array_arg`] handles without pinning a separate `cubecl` version.
pub mod low_level {
    pub use crate::blas1::{
        DotScratch, add_diag_sq_mul, compute_alpha, compute_beta, dot_into_with_scratch,
        hadamard_mul, pcg_update_p, pcg_update_x_r,
    };
    pub use crate::ordering::{
        amd_order, colamd_order, csr_bandwidth_and_profile, k_way_partition, k_way_partition_csr,
        multicolor_order, nested_dissection_order, rcm_order, rcm_order_csr,
    };
    pub use crate::smoothers::{estimate_spectral_radius, gpu_graph_coloring};
    pub use crate::stream::{StreamPool, multi_stream_supported};
    pub use crate::symbolic::{
        SupernodeConfig, SymbolicCholesky, column_counts, elimination_tree, postorder_etree,
    };
    pub use cubecl;
}

/// Temporary doc-hidden profiling toggle for capturing per-stage hardware breakdowns.
#[doc(hidden)]
pub fn set_spectral_profile(on: bool) {
    two_stage::SPECTRAL_PROFILE.store(on, std::sync::atomic::Ordering::Relaxed);
}
