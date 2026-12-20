//! `libresparse` — Portable GPU dense and sparse matrix linear solver library built on [CubeCL](https://github.com/tracel-ai/cubecl).
//!
//! ## Tier 1 — Iterative / Sparse-Vector Core (`cuBLAS L1` + `cuSPARSE SpMV`)
//! - Device containers: [`DeviceVec`], [`DeviceScalar`], and 0-based [`CsrMatrix`]
//! - BLAS Level-1 primitives: [`scal`], [`scal_device`], [`axpy`], [`axpy_device`], [`dot`],
//!   [`dot_into`], [`inf_norm`], [`inf_norm_into`], [`iamax`], and fused PCG kernels
//! - Deterministic CSR SpMV: [`csr_spmv`]
//! - Preconditioned Conjugate Gradient: [`pcg_solve`], [`LinearOperator`], [`Preconditioner`],
//!   [`IdentityPreconditioner`], [`JacobiPreconditioner`], [`PcgConfig`], and [`PcgReport`]
//!
//! ## Tier 2 — Dense Direct Solvers (`cuSOLVER Dense` + `cuBLAS L2/L3`)
//! - Column-major dense container & descriptors: [`DenseMatrix`], [`Transpose`], [`Uplo`],
//!   [`Diag`], [`Side`]
//! - BLAS Level-2: [`gemv`], [`trsv`]
//! - BLAS Level-3: [`gemm`], [`syrk`], [`trsm`]
//! - Blocked Dense Cholesky: [`potrf`], [`potrf_device_status`], [`CholeskyStatus`], [`potrs`],
//!   [`potrs_vec`]
//! - Blocked Householder QR: [`geqrf`], [`ormqr`], [`ormqr_vec`], [`qr_solve`], [`qr_solve_mat`]
//!
//! ## Tier 3 — Sparse Direct SPD Cholesky (`cuDSS` + `CUB` Radix Sort)
//! - Portable GPU radix sort & deterministic COO-to-CSR assembly: [`radix_sort_u32_pairs`],
//!   [`radix_sort_u32_pairs_device`], [`coo_to_csr`], [`coo_to_csr_device`]
//! - Level-scheduled GPU CSR sparse triangular solve: [`CsrTriangularAnalysis`], [`csr_sptrsv`]
//! - Pure-Rust CPU symbolic analysis & AMD fill-reducing ordering: [`Ordering`], [`SupernodeConfig`],
//!   [`SymbolicCholesky`], [`amd_order`]
//! - GPU supernodal / multifrontal sparse direct SPD Cholesky solver: [`SparseCholesky`]
//!
//! ## Tier 4 — Ceres & Iterative Completeness
//! - GPU CSR transpose, transpose SpMV & SpMM: [`csr_transpose`], [`CsrTransposePlan`],
//!   [`csr_spmv_op`], [`csr_spmm`]
//! - Strided-batched dense BLAS & LAPACK: [`BatchedDenseMatrix`], [`BatchedCholeskyStatus`],
//!   [`gemm_strided_batched`], [`syrk_strided_batched`], [`potrf_strided_batched`],
//!   [`potrf_strided_batched_device_status`], [`trsm_strided_batched`],
//!   [`potrs_strided_batched`], [`potrs_vec_strided_batched`]
//! - GPU preconditioners: [`Ic0Preconditioner`], [`Ilu0Preconditioner`],
//!   [`BlockJacobiPreconditioner`]
//! - Krylov solvers: [`RectangularOperator`], [`CsrTransposePair`], [`KrylovConfig`],
//!   [`GmresConfig`], [`KrylovReport`], [`cgnr_solve`], [`bicgstab_solve`], [`gmres_solve`],
//!   [`minres_solve`]
//! - Mixed-precision iterative refinement & LM device helpers: [`RefinementConfig`],
//!   [`RefinementReport`], [`mixed_precision_dense_cholesky_solve`],
//!   [`mixed_precision_sparse_cholesky_solve`], [`mixed_precision_sparse_cholesky_refine`],
//!   [`cast_vec`], [`cast_vec_into`], [`cast_dense`], [`csr_cast_values`],
//!   [`dense_add_diagonal`], [`csr_add_diagonal`], [`csr_scale_cols`], [`csr_row_norms_sq`],
//!   [`axpby`], [`nrm2`], [`nrm2_into`]

//! ## Tier 5 — General Direct Solvers, Sparse Algebra & Ecosystem Completeness
//! - Upper-triangle dense Cholesky & triangular symmetric CSR ingestion: [`potrf_uplo`],
//!   [`potrf_uplo_device_status`], [`potrs_uplo`], [`potrs_vec_uplo`],
//!   [`CsrMatrix::from_symmetric_triangle`]
//! - 64-bit index (`i64`) CSR container & SpMV: [`CsrMatrix64`], [`csr_spmv_i64`]
//! - Block-Sparse Row (`BSR`) container & kernels: [`BsrMatrix`], [`bsr_spmv`], [`bsr_spmv_op`],
//!   [`bsr_transpose`]
//! - Sparse matrix algebra: [`csr_geam`], [`CsrGeamPlan`], [`csr_spgemm`], [`CsrSpgemmPlan`],
//!   [`csr_gram`]
//! - Multilevel Nested Dissection fill-reducing ordering: [`Ordering::NestedDissection`],
//!   [`nested_dissection_order`]
//! - Sparse symmetric indefinite $L D L^T$ multifrontal GPU solver with Bunch–Kaufman pivoting &
//!   exact inertia: [`SparseLdlt`], [`LdltConfig`], [`Inertia`], [`LdltInertiaStatus`]
//! - Dense LU with partial pivoting: [`getrf`], [`getrf_device_status`], [`LuStatus`],
//!   [`LuPivots`], [`getrs`], [`getrs_vec`], [`lu_solve`], [`lu_solve_mat`]
//! - Dense Symmetric Eigensolver & Thin SVD: [`syevd`], [`EigJob`], [`EigenResult`], [`gesvd`],
//!   [`SvdJob`], [`SvdResult`]

pub mod batched;
pub mod blas1;
pub mod blas2;
pub mod blas3;
pub mod bsr;
pub mod cholesky;
pub mod dense;
pub mod eigen;
pub mod error;
pub mod krylov;
pub mod lu;
pub mod ordering;
pub mod pcg;
pub mod precond;
pub mod qr;
pub mod radix_sort;
pub mod refinement;
pub mod sparse_cholesky;
pub mod sparse_ldlt;
pub mod spgemm;
pub mod spmm;
pub mod spmv;
pub mod sptrsv;
pub mod stream;
pub mod svd;
pub mod symbolic;
pub mod types;

pub use batched::{
    BatchedCholeskyStatus, BatchedDenseMatrix, gemm_strided_batched, potrf_strided_batched,
    potrf_strided_batched_device_status, potrs_strided_batched, potrs_vec_strided_batched,
    syrk_strided_batched, trsm_strided_batched,
};
pub use blas1::{
    DotScratch, add_diag_sq_mul, axpby, axpy, axpy_device, cast_vec, cast_vec_into, compute_alpha,
    compute_beta, dot, dot_into, dot_into_with_scratch, hadamard_mul, iamax, inf_norm,
    inf_norm_into, nrm2, nrm2_into, pcg_update_p, pcg_update_x_r, scal, scal_device,
};
pub use blas2::{gemv, trsv};
pub use blas3::{gemm, syrk, trsm};
pub use bsr::{BsrMatrix, bsr_spmv, bsr_spmv_op, bsr_transpose};
pub use cholesky::{
    CholeskyStatus, potrf, potrf_device_status, potrf_uplo, potrf_uplo_device_status, potrs,
    potrs_uplo, potrs_vec, potrs_vec_uplo,
};
pub use dense::{DenseMatrix, Diag, Side, Transpose, Uplo, cast_dense, dense_add_diagonal};
pub use eigen::{EigJob, EigenResult, syevd};
pub use error::{LibreSparseError, Result};
pub use krylov::{
    CsrTransposePair, GmresConfig, KrylovConfig, KrylovReport, RectangularOperator, bicgstab_solve,
    cgnr_solve, gmres_solve, minres_solve,
};
pub use lu::{LuPivots, LuStatus, getrf, getrf_device_status, getrs, getrs_vec, lu_solve, lu_solve_mat};
pub use ordering::nested_dissection_order;
pub use pcg::{
    IdentityPreconditioner, JacobiPreconditioner, LinearOperator, PcgConfig, PcgReport,
    Preconditioner, pcg_solve,
};
pub use precond::{BlockJacobiPreconditioner, Ic0Preconditioner, Ilu0Preconditioner};
pub use qr::{geqrf, ormqr, ormqr_vec, qr_solve, qr_solve_mat};
pub use radix_sort::{
    coo_to_csr, coo_to_csr_device, radix_sort_u32_pairs, radix_sort_u32_pairs_device,
};
pub use refinement::{
    RefinementConfig, RefinementReport, mixed_precision_dense_cholesky_solve,
    mixed_precision_sparse_cholesky_refine, mixed_precision_sparse_cholesky_solve,
};
pub use sparse_cholesky::SparseCholesky;
pub use sparse_ldlt::{Inertia, LdltConfig, LdltInertiaStatus, SparseLdlt};
pub use spgemm::{CsrGeamPlan, CsrSpgemmPlan, csr_geam, csr_gram, csr_spgemm};
pub use spmm::{CsrTransposePlan, csr_spmm, csr_spmv_op, csr_transpose};
pub use spmv::{csr_spmv, csr_spmv_i64};
pub use sptrsv::{CsrTriangularAnalysis, csr_sptrsv};
pub use stream::{StreamPool, multi_stream_supported};
pub use svd::{SvdJob, SvdResult, gesvd};
pub use symbolic::{Ordering, SupernodeConfig, SymbolicCholesky, amd_order};
pub use types::{
    CsrMatrix, CsrMatrix64, DeviceScalar, DeviceVec, csr_add_diagonal, csr_cast_values,
    csr_row_norms_sq, csr_scale_cols,
};

/// Re-export `cubecl` so downstream users can reference runtimes, clients, and numeric traits.
pub use cubecl;
