//! Multi-GPU and distributed sparse linear algebra (`cuDSS MG` and `cuSPARSE Mg` parity).
//!
//! This module scales `libresparse`'s sparse iterative and direct solvers across multiple GPUs on a
//! single workstation or across multi-node HPC clusters, using a uniform SPMD (Single Program,
//! Multiple Data) programming model parameterized by the [`Communicator`] abstraction.
//!
//! # Execution Modes: Single-Node Multi-GPU vs. Multi-Node MPI
//!
//! 1. **Single-node multi-GPU (zero MPI boilerplate)**: Pair [`MultiGpuContext`] with
//!    [`InProcessComm`] to orchestrate `P = 2..8` GPUs inside a single Rust process using scoped
//!    OS threads and a low-latency hybrid spin-then-yield barrier. On CUDA systems with peer
//!    connectivity (NVLink or a shared PCIe root complex), `MultiGpuContext::from_cuda_ordinals`
//!    and `MultiGpuContext::all_cuda_gpus` automatically probe `cuDeviceCanAccessPeer`, enable
//!    `cuCtxEnablePeerAccess`, and route halo `Alltoallv` transfers directly over device-to-device
//!    `cuMemcpyPeerAsync` with zero host staging. On Vulkan/WGPU or non-P2P topologies, the same
//!    API transparently falls back to host-staged transfers.
//! 2. **Multi-node HPC clusters (MPI)**: Use [`MpiComm`] to dynamically load `libmpi.so` at
//!    runtime (supporting both OpenMPI pointer-handle and MPICH / Intel MPI integer-handle ABIs
//!    with zero compile-time MPI dependency or `build.rs` linkage). Each MPI rank owns one GPU
//!    client and calls the exact same distributed SpBLAS, Krylov, and direct solver APIs.
//! 3. **Single-GPU baseline**: [`SingleRankComm`] implements [`Communicator`] for `size == 1` with
//!    zero synchronization or transfer overhead, allowing distributed code paths to run unchanged
//!    on a single GPU.
//!
//! # Module Organization
//!
//! - [`comm`]: Communication backends and multi-GPU execution orchestration: [`Communicator`],
//!   [`SingleRankComm`], [`InProcessComm`], [`MpiComm`], [`MultiGpuContext`], and (when the `cuda`
//!   feature is enabled) CUDA topology probes `cuda_device_count` and `cuda_peer_matrix`.
//! - [`spblas`]: 1D contiguous row-partitioned data structures ([`RowPartition`],
//!   [`DistributedVec`], [`DistributedDenseMatrix`], [`DistributedCsrMatrix`]), precomputed
//!   sparse ghost-entry communication plans ([`HaloExchangePlan`]), distributed BLAS-1
//!   ([`dist_dot`], [`dist_nrm2`], [`dist_axpy`], [`dist_scal`]), communication-hiding
//!   [`dist_csr_spmv`] and [`dist_csr_spmm`], distributed preconditioners
//!   ([`DistIdentityPreconditioner`], [`DistJacobiPreconditioner`],
//!   [`DistBlockJacobiPreconditioner`] with [`BlockJacobiLocalSolver`], and
//!   [`DistRasPreconditioner`]), and distributed Krylov solvers ([`dist_pcg_solve`],
//!   [`dist_gmres_solve`], [`dist_bicgstab_solve`]).
//! - [`direct`]: Exact non-overlapping Schur-complement domain decomposition direct solvers:
//!   recursive multilevel Nested Dissection vertex separator partitioning
//!   ([`DomainDecompositionPlan`]), SPMD distributed multifrontal direct solvers
//!   ([`DistributedSparseCholesky`], [`DistributedSparseLdlt`] with exact global Sylvester
//!   [`Inertia`](crate::Inertia), and [`DistributedSparseLu`] with global Hopcroft–Karp maximum
//!   matching and transpose solves), plus ergonomic single-process multi-GPU facades
//!   ([`MultiGpuSparseCholesky`], [`MultiGpuSparseLdlt`], [`MultiGpuSparseLu`]).
//!
//! # Algorithmic Highlights
//!
//! - **Communication-hiding SpMV**: [`DistributedCsrMatrix`] splits each rank's owned rows into an
//!   on-rank diagonal block `A_diag` and an off-rank block `A_off` indexed into a compact ghost
//!   vector. During [`dist_csr_spmv`], outgoing halo entries are packed on GPU, local
//!   `A_diag x_local` executes asynchronously on the GPU while peer halo entries are exchanged via
//!   CUDA P2P or `Alltoallv`, and `A_off x_halo` is accumulated once remote data arrives.
//! - **Distributed Krylov & Schwarz Preconditioning**: [`dist_pcg_solve`], [`dist_gmres_solve`]
//!   (using batched single-collective CGS2 orthogonalization to reduce global latency), and
//!   [`dist_bicgstab_solve`] compose with communication-free [`DistBlockJacobiPreconditioner`] or
//!   1-layer overlapping Restricted Additive Schwarz ([`DistRasPreconditioner`]).
//! - **Exact Schur-Complement Direct Solvers**: [`DomainDecompositionPlan`] partitions the
//!   symmetrized graph into `P` strictly decoupled interior subdomains `Ω_0, …, Ω_{P-1}` separated
//!   by a global vertex separator `Γ`. Each GPU concurrently factorizes its interior block `A_pp`
//!   and forms its Schur contribution `ΔS_p = -C_p A_pp⁻¹ B_p`; the global Schur complement
//!   `S_Γ = A_ΓΓ + Σ_p ΔS_p` is reduced across ranks, factorized densely on GPU, and used to solve
//!   for interface unknowns `x_Γ` followed by embarrassingly parallel per-GPU interior
//!   back-substitution.
//!
//! # References
//!
//! - Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003 (Ch. 11: Parallel
//!   Implementations).
//! - B. Smith, P. Bjørstad, and W. Gropp, *Domain Decomposition: Parallel Multilevel Methods for
//!   Elliptic Partial Differential Equations*, Cambridge University Press, 1996.
//! - A. Toselli and O. Widlund, *Domain Decomposition Methods — Algorithms and Theory*, Springer,
//!   2005.
//! - X.-C. Cai and M. Sarkis, "A restricted additive Schwarz preconditioner for general sparse
//!   linear systems," *SIAM J. Sci. Comput.*, 21(2):792–797, 1999.
//! - A. George, "Nested dissection of a regular finite element mesh," *SIAM J. Numer. Anal.*,
//!   10(2):345–363, 1973.
//! - P. R. Amestoy, I. S. Duff, J.-Y. L'Excellent, and J. Koster, "A fully asynchronous
//!   multifrontal solver using distributed dynamic scheduling," *SIAM J. Matrix Anal. Appl.*,
//!   23(1):15–41, 2001 (MUMPS).
//! - X. S. Li and J. W. Demmel, "SuperLU_DIST: A scalable distributed-memory sparse direct solver
//!   for unsymmetric linear systems," *ACM Trans. Math. Softw.*, 29(2):110–140, 2003.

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
