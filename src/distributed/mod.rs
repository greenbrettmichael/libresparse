//! Multi-GPU & distributed linear algebra (`cuDSS MG` / `cuSPARSE Mg` parity).
//!
//! - [`comm`]: [`Communicator`], [`SingleRankComm`], [`InProcessComm`] (with automatic CUDA
//!   NVLink/PCIe P2P fast path), dynamically loaded [`MpiComm`] (OpenMPI & MPICH ABIs, zero
//!   compile-time MPI dependency), and [`MultiGpuContext`].
//! - [`spblas`]: 1D row-partitioned [`RowPartition`], [`DistributedVec`],
//!   [`DistributedDenseMatrix`], [`DistributedCsrMatrix`], [`HaloExchangePlan`], distributed
//!   BLAS-1 (`dist_dot`, `dist_nrm2`, `dist_axpy`, `dist_scal`), `dist_csr_spmv`, `dist_csr_spmm`,
//!   distributed preconditioners ([`DistIdentityPreconditioner`], [`DistJacobiPreconditioner`],
//!   [`DistBlockJacobiPreconditioner`], [`DistRasPreconditioner`]), and distributed Krylov solvers
//!   (`dist_pcg_solve`, `dist_gmres_solve`, `dist_bicgstab_solve`).
//! - [`direct`]: Exact multilevel Nested Dissection [`DomainDecompositionPlan`], distributed
//!   multifrontal direct solvers ([`DistributedSparseCholesky`], [`DistributedSparseLdlt`] with
//!   exact global Sylvester [`Inertia`](crate::Inertia), [`DistributedSparseLu`] with Hopcroft–Karp
//!   matching and transpose solves), and single-process multi-GPU wrappers
//!   ([`MultiGpuSparseCholesky`], [`MultiGpuSparseLdlt`], [`MultiGpuSparseLu`]).

pub mod comm;
pub mod direct;
pub mod spblas;

pub use comm::{Communicator, InProcessComm, MpiComm, MultiGpuContext, SingleRankComm};
#[cfg(feature = "cuda")]
pub use comm::{cuda_device_count, cuda_peer_matrix};

pub use direct::{
    DistributedSparseCholesky, DistributedSparseLdlt, DistributedSparseLu, DomainDecompositionPlan,
    MultiGpuSparseCholesky, MultiGpuSparseLdlt, MultiGpuSparseLu,
};

pub use spblas::{
    BlockJacobiLocalSolver, DistBlockJacobiPreconditioner, DistIdentityPreconditioner,
    DistJacobiPreconditioner, DistRasPreconditioner, DistributedCsrMatrix, DistributedDenseMatrix,
    DistributedLinearOperator, DistributedPreconditioner, DistributedVec, HaloExchangePlan,
    RowPartition, dist_axpy, dist_bicgstab_solve, dist_csr_spmm, dist_csr_spmv, dist_dot,
    dist_gmres_solve, dist_nrm2, dist_pcg_solve, dist_scal,
};
