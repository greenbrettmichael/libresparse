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

pub mod blas1;
pub mod blas2;
pub mod blas3;
pub mod cholesky;
pub mod dense;
pub mod error;
pub mod pcg;
pub mod qr;
pub mod spmv;
pub mod types;

pub use blas1::{
    DotScratch, axpy, axpy_device, compute_alpha, compute_beta, dot, dot_into,
    dot_into_with_scratch, hadamard_mul, iamax, inf_norm, inf_norm_into, pcg_update_p,
    pcg_update_x_r, scal, scal_device,
};
pub use blas2::{gemv, trsv};
pub use blas3::{gemm, syrk, trsm};
pub use cholesky::{CholeskyStatus, potrf, potrf_device_status, potrs, potrs_vec};
pub use dense::{DenseMatrix, Diag, Side, Transpose, Uplo};
pub use error::{LibreSparseError, Result};
pub use pcg::{
    IdentityPreconditioner, JacobiPreconditioner, LinearOperator, PcgConfig, PcgReport,
    Preconditioner, pcg_solve,
};
pub use qr::{geqrf, ormqr, ormqr_vec, qr_solve, qr_solve_mat};
pub use spmv::csr_spmv;
pub use types::{CsrMatrix, DeviceScalar, DeviceVec};

/// Re-export `cubecl` so downstream users can reference runtimes, clients, and numeric traits.
pub use cubecl;
