//! `libresparse` — Portable GPU dense and sparse matrix linear solver library built on [CubeCL](https://github.com/tracel-ai/cubecl).
//!
//! Tier 1 provides the device-resident sparse/vector core:
//! - Device containers: [`DeviceVec`], [`DeviceScalar`], and 0-based [`CsrMatrix`]
//! - BLAS Level-1 primitives: [`scal`], [`scal_device`], [`axpy`], [`axpy_device`], [`dot`],
//!   [`dot_into`], [`inf_norm`], [`inf_norm_into`], [`iamax`], and fused PCG kernels
//! - Deterministic CSR SpMV: [`csr_spmv`]
//! - Preconditioned Conjugate Gradient: [`pcg_solve`], [`LinearOperator`], [`Preconditioner`],
//!   [`IdentityPreconditioner`], [`JacobiPreconditioner`], [`PcgConfig`], and [`PcgReport`]

pub mod blas1;
pub mod error;
pub mod pcg;
pub mod spmv;
pub mod types;

pub use blas1::{
    DotScratch, axpy, axpy_device, compute_alpha, compute_beta, dot, dot_into,
    dot_into_with_scratch, hadamard_mul, iamax, inf_norm, inf_norm_into, pcg_update_p,
    pcg_update_x_r, scal, scal_device,
};
pub use error::{LibreSparseError, Result};
pub use pcg::{
    IdentityPreconditioner, JacobiPreconditioner, LinearOperator, PcgConfig, PcgReport,
    Preconditioner, pcg_solve,
};
pub use spmv::csr_spmv;
pub use types::{CsrMatrix, DeviceScalar, DeviceVec};

/// Re-export `cubecl` so downstream users can reference runtimes, clients, and numeric traits.
pub use cubecl;
