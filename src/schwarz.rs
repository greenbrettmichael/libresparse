//! GPU Overlapping Domain Decomposition Preconditioners ([`AdditiveSchwarzPreconditioner`]).
//!
//! Implements 1-level and 2-level **Restricted Additive Schwarz (`RAS`)**, classical symmetric
//! **Additive Schwarz (`AS`)**, and partition-of-unity **Scaled Additive Schwarz (`ScaledAdditive`)**
//! domain decomposition preconditioners on the GPU:
//!
//! - **Partitioning & algebraic overlap**: partitions the symmetric adjacency graph of `A` using
//!   multilevel k-way graph partitioning ([`k_way_partition_csr`](crate::k_way_partition_csr)) into
//!   non-overlapping cores `Ω_i⁰`, then expands each subdomain by `δ >= 0` BFS hops into
//!   overlapping regions `Ω_i^δ`.
//! - **Parallel GPU local subdomain solves**: solves all subdomain subproblems `A_i⁻¹` in parallel
//!   on the GPU using either strided-batched dense Cholesky/LU (when `use_gpu_batched` is enabled
//!   and the maximum extended subdomain size is `<= 64`) or a single block-diagonal
//!   [`SparseCholesky`] / [`SparseLu`] factorization across all subdomains simultaneously.
//! - **Zero-atomic GPU transfers**: restriction and gathered prolongation execute via read-only
//!   gather kernels with zero floating-point atomics (portable across CUDA and WebGPU/WGSL).
//! - **Optional 2-level coarse-space correction**:
//!   - [`CoarseSpaceKind::Nicolaides`]: piecewise-constant Galerkin coarse grid (1 DOF per
//!     subdomain).
//!   - [`CoarseSpaceKind::Spectral`]: local subdomain spectral (GenEO-style) coarse space
//!     targeting high-contrast coefficient jumps (e.g., `10⁶×`) and strong anisotropy where AMG
//!     can degrade.
//!   - [`CoarseSpaceKind::SchurInterface`]: subdomain-interface Schur complement condensation
//!     powered by [`SparseSchurSolver`].
//!
//! # Solver Pairing
//!
//! - [`SchwarzVariant::Restricted`] (`RAS`): non-symmetric but typically converges fastest; pair
//!   with [`gmres_solve`](crate::gmres_solve), [`fgmres_solve`](crate::fgmres_solve),
//!   [`bicgstab_solve`](crate::bicgstab_solve), or [`idrs_solve`](crate::idrs_solve).
//! - [`SchwarzVariant::Additive`] (`AS`) and [`SchwarzVariant::ScaledAdditive`]: symmetric
//!   positive-definite when `A` is SPD (including with additive or symmetrized multiplicative
//!   2-level coarse correction); pair with [`pcg_solve`](crate::pcg_solve).
//!
//! # References
//!
//! - X.-C. Cai and M. Sarkis, "A Restricted Additive Schwarz Preconditioner for General Sparse
//!   Linear Systems," *SIAM Journal on Scientific Computing*, 21(2):792–797, 1999.
//! - A. Toselli and O. Widlund, *Domain Decomposition Methods — Algorithms and Theory*, Springer
//!   Series in Computational Mathematics, Vol. 34, 2005.
//! - M. Dryja and O. B. Widlund, "An Additive Variant of the Schwarz Alternating Method for the
//!   Case of Many Subregions," Technical Report 339, Courant Institute, NYU, 1987.
//! - R. A. Nicolaides, "Deflation of Conjugate Gradients with Applications to Boundary Value
//!   Problems," *SIAM Journal on Numerical Analysis*, 24(2):355–365, 1987.
//! - E. Efstathiou and M. J. Gander, "Why Restricted Additive Schwarz Converges Faster than
//!   Additive Schwarz," *BIT Numerical Mathematics*, 43(5):945–959, 2003.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

use cubecl::prelude::*;

use crate::batched::{
    BatchedDenseMatrix, BatchedLuPivots, getrf_strided_batched, getrs_vec_strided_batched,
    potrf_strided_batched, potrs_vec_strided_batched,
};
use crate::blas1::axpy;
use crate::cholesky::DenseCholesky;
use crate::dense::DenseMatrix;
use crate::descriptors::{Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::lu::DenseLu;
use crate::ordering::{Ordering, k_way_partition_csr, symmetric_adj_from_csr};
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_direct::{SchurFactorKind, SparseSchurSolver};
use crate::sparse_lu::SparseLu;
use crate::spmv::csr_spmv;
use crate::traits::Preconditioner;
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE};

const MAX_GRID_X: usize = 32_768;
const BATCHED_DENSE_THRESHOLD: usize = 64;
const SCHUR_EXACT_INTERFACE_MAX: usize = 384;

#[inline]
fn grid_2d_for_threads(total_threads: usize, block_size: u32) -> (CubeCount, CubeDim) {
    let blocks = total_threads.div_ceil(block_size as usize).max(1);
    let gx = blocks.clamp(1, MAX_GRID_X);
    let gy = blocks.div_ceil(gx).max(1);
    (
        CubeCount::Static(gx as u32, gy as u32, 1),
        CubeDim::new_1d(block_size),
    )
}

/// Overlapping Schwarz restriction and prolongation variant for [`AdditiveSchwarzPreconditioner`].
///
/// Controls how overlapping subdomain solutions are combined back onto the global vector and
/// whether the preconditioner preserves symmetry for [`pcg_solve`](crate::pcg_solve).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchwarzVariant {
    /// **Restricted Additive Schwarz (`RAS`)** (Cai & Sarkis, 1999).
    ///
    /// Applies `M⁻¹ = ∑_i R_{i,0}ᵀ A_i⁻¹ R_{i,δ}`: restricts over the full overlapping subdomain
    /// `Ω_i^δ` and prolongates strictly onto the non-overlapping core `Ω_i⁰`. Non-symmetric, but
    /// eliminates overlap double-counting and typically converges faster than classical AS; pair
    /// with [`gmres_solve`](crate::gmres_solve), [`fgmres_solve`](crate::fgmres_solve),
    /// [`bicgstab_solve`](crate::bicgstab_solve), or [`idrs_solve`](crate::idrs_solve).
    Restricted,
    /// Classical symmetric **Additive Schwarz (`AS`)** (Dryja & Widlund, 1987).
    ///
    /// Applies `M⁻¹ = ∑_i R_{i,δ}ᵀ A_i⁻¹ R_{i,δ}`: sums contributions across all overlapping
    /// subdomains containing each vertex. Strictly SPD when `A` is SPD, making it directly
    /// compatible with [`pcg_solve`](crate::pcg_solve).
    Additive,
    /// Symmetric **Partition-of-Unity Scaled Additive Schwarz**.
    ///
    /// Applies `M⁻¹ = ∑_i D_i R_{i,δ}ᵀ A_i⁻¹ R_{i,δ} D_i` where
    /// `D_i = diag(1 / sqrt(mult(v)))` and `mult(v)` is the number of overlapping subdomains
    /// containing vertex `v`. Preserves SPD symmetry for [`pcg_solve`](crate::pcg_solve) while
    /// preventing overlap overshooting.
    ScaledAdditive,
}

/// Local direct solver backend for inverting subdomain matrices `A_i` in
/// [`AdditiveSchwarzPreconditioner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalSolverKind {
    /// Automatically attempts Cholesky factorization first (exploiting symmetry and positive
    /// definiteness when possible) and transparently falls back to partial-pivoted LU if `A` is
    /// nonsymmetric or indefinite.
    Auto,
    /// Forces Cholesky factorization (`L Lᵀ`) via batched dense or block-diagonal
    /// [`SparseCholesky`]; requires every subdomain block `A_i` to be SPD.
    Cholesky,
    /// Forces partial-pivoted LU factorization (`P A_i = L U`) via batched dense or block-diagonal
    /// [`SparseLu`]; works for general nonsymmetric or indefinite systems.
    Lu,
}

/// Optional 2-level coarse-space correction strategy for [`AdditiveSchwarzPreconditioner`].
///
/// A 1-level overlapping Schwarz preconditioner propagates information only across neighboring
/// subdomains per iteration, so iteration counts grow with the number of subdomains. Adding a
/// 2-level coarse space couples all subdomains globally for scalable convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarseSpaceKind {
    /// 1-level overlapping Schwarz with no coarse-grid correction.
    None,
    /// 2-level **Nicolaides** piecewise-constant Galerkin coarse space (1 coarse DOF per subdomain
    /// core `Ω_i⁰`). Cheap to build and effective for scalar elliptic PDEs.
    Nicolaides,
    /// 2-level **Spectral (GenEO-style)** coarse space capturing the smoothest local subdomain
    /// Neumann modes via shifted power iteration. Targets high-contrast coefficient jumps and
    /// strong anisotropy where piecewise-constant coarse spaces or standard AMG lose scalability.
    Spectral,
    /// 2-level **Schur Interface** condensation built from subdomain boundary vertices.
    ///
    /// Uses an exact [`SparseSchurSolver`] interface Schur complement when the interface size is
    /// small (`<= 384`), and otherwise constructs an interface-face plus interior-aggregate
    /// Galerkin coarse space.
    SchurInterface,
}

/// Configuration parameters for constructing an [`AdditiveSchwarzPreconditioner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchwarzConfig {
    /// Target number of subdomains (`0` selects an automatic heuristic `(n / 64).clamp(2, 64).min(n)`).
    pub num_subdomains: usize,
    /// Algebraic graph overlap depth `δ >= 0` (`0` = non-overlapping block Jacobi, `1` = 1-hop
    /// overlap, `2` = 2-hop overlap). Larger overlap improves convergence at the cost of larger
    /// local subdomain solves.
    pub overlap: usize,
    /// Overlapping Schwarz restriction/prolongation variant ([`SchwarzVariant::Restricted`],
    /// [`SchwarzVariant::Additive`], or [`SchwarzVariant::ScaledAdditive`]).
    pub variant: SchwarzVariant,
    /// Local subdomain direct solver backend ([`LocalSolverKind::Auto`],
    /// [`LocalSolverKind::Cholesky`], or [`LocalSolverKind::Lu`]).
    pub local_solver: LocalSolverKind,
    /// Optional 2-level coarse-space correction ([`CoarseSpaceKind::None`],
    /// [`CoarseSpaceKind::Nicolaides`], [`CoarseSpaceKind::Spectral`], or
    /// [`CoarseSpaceKind::SchurInterface`]).
    pub coarse_space: CoarseSpaceKind,
    /// Number of smooth local spectral modes extracted per subdomain when
    /// `coarse_space == CoarseSpaceKind::Spectral` (default `2`).
    pub coarse_modes_per_subdomain: usize,
    /// If `true`, applies the 2-level Galerkin coarse-grid correction multiplicatively (hybrid
    /// 2-level) instead of additively.
    ///
    /// When `variant != SchwarzVariant::Restricted`, a symmetrized coarse-fine-coarse
    /// multiplicative correction is applied automatically to preserve SPD symmetry for
    /// [`pcg_solve`](crate::pcg_solve).
    pub multiplicative_coarse: bool,
    /// If `true` (default), prefers GPU strided-batched dense Cholesky/LU whenever the largest
    /// extended subdomain size satisfies `max |Ω_i^δ| <= 64`; otherwise uses a single
    /// block-diagonal [`SparseCholesky`] or [`SparseLu`] solve.
    pub use_gpu_batched: bool,
}

impl Default for SchwarzConfig {
    fn default() -> Self {
        Self {
            num_subdomains: 0,
            overlap: 1,
            variant: SchwarzVariant::Restricted,
            local_solver: LocalSolverKind::Auto,
            coarse_space: CoarseSpaceKind::Nicolaides,
            coarse_modes_per_subdomain: 2,
            multiplicative_coarse: false,
            use_gpu_batched: true,
        }
    }
}

// ============================================================================
// GPU Gather / Scatter Kernels (Zero Atomics, WebGPU/WGSL-Safe)
// ============================================================================

/// Restrict global vector `r` (`n`) into packed extended subdomain vector `r_ext` (`total_ext` or
/// padded `num_sub * pad_n`): `r_ext[i] = if src[i] >= 0 { weights[i] * r[src[i]] } else { 0 }`.
/// Storage buffers: 4 (`r`, `src_idx`, `weights`, `r_ext`).
#[cube(launch_unchecked)]
fn schwarz_restrict_kernel<F: Float + CubeElement>(
    r: &Array<F>,
    src_idx: &Array<i32>,
    weights: &Array<F>,
    r_ext: &mut Array<F>,
    out_len: u32,
) {
    let tid = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if tid >= out_len as usize {
        terminate!();
    }
    let g = src_idx[tid];
    if g >= 0i32 {
        r_ext[tid] = weights[tid] * r[g as usize];
    } else {
        r_ext[tid] = F::new(0.0);
    }
}

/// Zero-atomic gathered prolongation from subdomain solution `x_ext` into global `z` (`n`).
/// Each global DOF `v` sums over `prolong_rp[v] .. prolong_rp[v + 1]` (exact length `1` for RAS,
/// small overlap multiplicity `1..4` for AS / ScaledAdditive).
/// Storage buffers: 5 (`x_ext`, `prolong_rp`, `prolong_src`, `prolong_w`, `z`).
#[cube(launch_unchecked)]
fn schwarz_prolong_gather_kernel<F: Float + CubeElement>(
    x_ext: &Array<F>,
    prolong_rp: &Array<i32>,
    prolong_src: &Array<i32>,
    prolong_w: &Array<F>,
    z: &mut Array<F>,
    n: u32,
) {
    let v = ((CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * CUBE_DIM_X + UNIT_POS_X) as usize;
    if v >= n as usize {
        terminate!();
    }
    let s = prolong_rp[v] as usize;
    let e = prolong_rp[v + 1] as usize;
    let mut acc = F::new(0.0);
    let mut k = s;
    while k < e {
        let src = prolong_src[k] as usize;
        acc += prolong_w[k] * x_ext[src];
        k += 1;
    }
    z[v] = acc;
}

// ============================================================================
// Internal Solver Enums
// ============================================================================

enum LocalSubdomainSolver<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    BatchedDenseCholesky {
        factors: BatchedDenseMatrix<R, F>,
        #[allow(dead_code)]
        pad_n: usize,
        #[allow(dead_code)]
        num_sub: usize,
    },
    BatchedDenseLu {
        factors: BatchedDenseMatrix<R, F>,
        pivots: BatchedLuPivots<R>,
        #[allow(dead_code)]
        pad_n: usize,
        #[allow(dead_code)]
        num_sub: usize,
    },
    BlockSparseCholesky {
        solver: Box<Mutex<SparseCholesky<R, F>>>,
        #[allow(dead_code)]
        total_ext: usize,
    },
    BlockSparseLu {
        solver: Box<Mutex<SparseLu<R, F>>>,
        #[allow(dead_code)]
        total_ext: usize,
    },
}

enum CoarseSolverFactor<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    DenseChol(Mutex<DenseCholesky<R, F>>),
    DenseLu(Mutex<DenseLu<R, F>>),
    SparseChol(Box<Mutex<SparseCholesky<R, F>>>),
    SparseLu(Box<Mutex<SparseLu<R, F>>>),
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> CoarseSolverFactor<R, F> {
    fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        match self {
            Self::DenseChol(s) => s
                .lock()
                .expect("coarse DenseCholesky mutex poisoned")
                .solve(client, b, x),
            Self::DenseLu(s) => s
                .lock()
                .expect("coarse DenseLu mutex poisoned")
                .solve(client, b, x),
            Self::SparseChol(s) => s
                .lock()
                .expect("coarse SparseCholesky mutex poisoned")
                .solve(client, b, x),
            Self::SparseLu(s) => s
                .lock()
                .expect("coarse SparseLu mutex poisoned")
                .solve(client, b, x),
        }
    }
}

struct GalerkinCoarse<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    r0: CsrMatrix<R, F>,
    p0: CsrMatrix<R, F>,
    a0_solver: CoarseSolverFactor<R, F>,
    a_ref: Option<CsrMatrix<R, F>>,
    nc: usize,
    multiplicative: bool,
    symmetric: bool,
}

enum CoarseCorrection<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    None,
    Galerkin(Box<GalerkinCoarse<R, F>>),
    ExactSchurInterface {
        schur: Box<Mutex<SparseSchurSolver<R, F>>>,
        s_solver: CoarseSolverFactor<R, F>,
        n_schur: usize,
    },
}

// ============================================================================
// AdditiveSchwarzPreconditioner
// ============================================================================

/// GPU 1-level / 2-level Overlapping Domain Decomposition Preconditioner (`RAS` / `AS` /
/// `ScaledAdditive`) implementing [`Preconditioner`].
///
/// Decomposes the graph of `A` into overlapping subdomains `Ω_i^δ`, solves all local subdomain
/// problems `A_i⁻¹` concurrently on the GPU (via strided-batched dense Cholesky/LU for small
/// subdomains or a single block-diagonal sparse direct solve for larger subdomains), transfers
/// residuals and updates using zero-atomic gather kernels, and optionally adds a 2-level global
/// coarse-space correction ([`CoarseSpaceKind`]).
///
/// # Solver Pairing
///
/// - [`SchwarzVariant::Restricted`] (`RAS`): non-symmetric; pair with
///   [`gmres_solve`](crate::gmres_solve), [`fgmres_solve`](crate::fgmres_solve),
///   [`bicgstab_solve`](crate::bicgstab_solve), or [`idrs_solve`](crate::idrs_solve).
/// - [`SchwarzVariant::Additive`] (`AS`) and [`SchwarzVariant::ScaledAdditive`]: SPD when `A` is
///   SPD (including with additive or symmetrized multiplicative 2-level coarse correction); pair
///   with [`pcg_solve`](crate::pcg_solve).
///
/// # References
///
/// - X.-C. Cai and M. Sarkis, "A Restricted Additive Schwarz Preconditioner for General Sparse
///   Linear Systems," *SIAM Journal on Scientific Computing*, 21(2):792–797, 1999.
/// - A. Toselli and O. Widlund, *Domain Decomposition Methods — Algorithms and Theory*, Springer,
///   2005.
/// - M. Dryja and O. B. Widlund, "An Additive Variant of the Schwarz Alternating Method for the
///   Case of Many Subregions," Technical Report 339, Courant Institute, NYU, 1987.
/// - R. A. Nicolaides, "Deflation of Conjugate Gradients with Applications to Boundary Value
///   Problems," *SIAM Journal on Numerical Analysis*, 24(2):355–365, 1987.
/// - E. Efstathiou and M. J. Gander, "Why Restricted Additive Schwarz Converges Faster than
///   Additive Schwarz," *BIT Numerical Mathematics*, 43(5):945–959, 2003.
pub struct AdditiveSchwarzPreconditioner<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    n: usize,
    config: SchwarzConfig,
    num_subdomains: usize,
    subdomain_core_sizes: Vec<usize>,
    subdomain_ext_sizes: Vec<usize>,
    /// Restriction gather map from global `r` to extended/padded subdomain buffer.
    restrict_src: DeviceVec<R, i32>,
    restrict_w: DeviceVec<R, F>,
    ext_buf_len: usize,
    /// Zero-atomic prolongation gather map from extended/padded buffer back to global `z`.
    prolong_rp: DeviceVec<R, i32>,
    prolong_src: DeviceVec<R, i32>,
    prolong_w: DeviceVec<R, F>,
    /// Parallel GPU local subdomain solver.
    local_solver: LocalSubdomainSolver<R, F>,
    /// Optional 2-level coarse correction.
    coarse: CoarseCorrection<R, F>,
    coarse_dim: usize,
    used_cholesky: bool,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> AdditiveSchwarzPreconditioner<R, F> {
    /// Builds a 1-level or 2-level overlapping Schwarz preconditioner for a square sparse matrix.
    ///
    /// Performs the following setup stages:
    /// 1. Partitions the symmetric adjacency graph of `a` into non-overlapping subdomain cores
    ///    `Ω_i⁰` via [`k_way_partition_csr`](crate::k_way_partition_csr).
    /// 2. Expands each core by `config.overlap` BFS hops into overlapping sets `Ω_i^δ`.
    /// 3. Extracts and factors all local subdomain blocks `A_i` in parallel on the GPU using
    ///    strided-batched dense Cholesky/LU when `config.use_gpu_batched && max |Ω_i^δ| <= 64`,
    ///    or a single block-diagonal [`SparseCholesky`] / [`SparseLu`] solver otherwise.
    /// 4. Builds zero-atomic GPU restriction and gathered prolongation index/weight maps matching
    ///    `config.variant`.
    /// 5. Optionally constructs and factors the 2-level coarse correction specified by
    ///    `config.coarse_space`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate buffers and factor subdomain/coarse
    ///   operators on the GPU.
    /// - `a`: Non-empty square `n × n` sparse matrix in CSR format.
    /// - `config`: Subdomain partitioning, overlap, variant, local solver, and coarse-space
    ///   configuration.
    ///
    /// # Returns
    ///
    /// A constructed [`AdditiveSchwarzPreconditioner`] ready for [`Preconditioner::apply`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidConfig`] if `a` is empty (`a.nrows() == 0`).
    /// - [`LibreSparseError::NumericalBreakdown`] or other factorization/device errors if
    ///   explicit [`LocalSolverKind::Cholesky`] fails on a non-SPD subdomain block, or if LU /
    ///   coarse-space factorization or GPU memory transfer fails.
    pub fn build(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: SchwarzConfig,
    ) -> Result<Self> {
        let n = a.nrows();
        if a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AdditiveSchwarzPreconditioner::build (matrix must be square)",
                expected: n,
                actual: a.ncols(),
            });
        }
        if n == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "AdditiveSchwarzPreconditioner::build: matrix must be non-empty".into(),
            ));
        }

        let (rp, ci, vals) = a.to_host(client)?;
        let adj = symmetric_adj_from_csr(n, &rp, &ci);

        let num_sub = if config.num_subdomains == 0 {
            (n / 64).clamp(2, 64).min(n)
        } else {
            config.num_subdomains.clamp(1, n)
        };

        let part = k_way_partition_csr(n, &rp, &ci, num_sub)?;
        let actual_sub = part.iter().copied().max().map(|m| m + 1).unwrap_or(1);

        // 1. Collect non-overlapping core sets Ω_i^0.
        let mut cores: Vec<Vec<usize>> = vec![Vec::new(); actual_sub];
        for (v, &p) in part.iter().enumerate() {
            cores[p].push(v);
        }

        // 2. Grow δ-hop algebraic overlap halos Ω_i^δ via BFS on symmetric adjacency graph.
        let mut ext_sets: Vec<Vec<usize>> = Vec::with_capacity(actual_sub);
        let mut visited_stamp = vec![0usize; n];
        let mut stamp = 0usize;
        let mut q = VecDeque::new();
        for core in &cores {
            stamp += 1;
            let mut ext = core.clone();
            q.clear();
            for &v in core {
                visited_stamp[v] = stamp;
                q.push_back((v, 0usize));
            }
            while let Some((u, depth)) = q.pop_front() {
                if depth >= config.overlap {
                    continue;
                }
                for &nbr in &adj[u] {
                    if visited_stamp[nbr] != stamp {
                        visited_stamp[nbr] = stamp;
                        ext.push(nbr);
                        q.push_back((nbr, depth + 1));
                    }
                }
            }
            ext.sort_unstable();
            ext_sets.push(ext);
        }

        let subdomain_core_sizes: Vec<usize> = cores.iter().map(Vec::len).collect();
        let subdomain_ext_sizes: Vec<usize> = ext_sets.iter().map(Vec::len).collect();
        let max_ext = subdomain_ext_sizes.iter().copied().max().unwrap_or(0);
        let total_ext: usize = subdomain_ext_sizes.iter().sum();

        // Multiplicity of each global DOF across overlapping subdomains.
        let mut mult = vec![0usize; n];
        for ext in &ext_sets {
            for &v in ext {
                mult[v] += 1;
            }
        }

        // Decide whether to attempt Cholesky vs LU.
        let try_chol = match config.local_solver {
            LocalSolverKind::Cholesky => true,
            LocalSolverKind::Lu => false,
            LocalSolverKind::Auto => looks_spd(n, &rp, &ci, &vals),
        };

        // 3. Build local subdomain solver (either GPU strided-batched dense or block-diagonal sparse).
        let use_batched_dense = config.use_gpu_batched && max_ext <= BATCHED_DENSE_THRESHOLD;
        let (local_solver, ext_buf_len, restrict_src_host, restrict_w_host, slot_of_node, used_cholesky) =
            if use_batched_dense {
                let pad_n = max_ext.max(1);
                let buf_len = actual_sub * pad_n;
                let mut r_src = vec![-1i32; buf_len];
                let mut r_w = vec![F::new(0.0); buf_len];
                let mut node_slots: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n]; // (sub_id, slot_in_buf)

                // Pack column-major dense blocks (identity-padded in rows n_i..pad_n).
                let mut batched_data = vec![F::new(0.0); actual_sub * pad_n * pad_n];
                let mut g2l = vec![usize::MAX; n];
                for (sid, ext) in ext_sets.iter().enumerate() {
                    let sub_n = ext.len();
                    for (li, &g) in ext.iter().enumerate() {
                        g2l[g] = li;
                        let slot = sid * pad_n + li;
                        r_src[slot] = g as i32;
                        r_w[slot] = match config.variant {
                            SchwarzVariant::ScaledAdditive => {
                                let m = (mult[g].max(1)) as f64;
                                F::from(1.0 / m.sqrt()).unwrap_or_else(|| F::new(1.0))
                            }
                            _ => F::new(1.0),
                        };
                        node_slots[g].push((sid, slot));
                    }
                    let mat_off = sid * pad_n * pad_n;
                    for (li, &g) in ext.iter().enumerate() {
                        let rs = rp[g] as usize;
                        let re = rp[g + 1] as usize;
                        for k in rs..re {
                            let c = ci[k] as usize;
                            let lj = g2l[c];
                            if lj != usize::MAX {
                                // Column-major: mat_off + lj * pad_n + li
                                batched_data[mat_off + lj * pad_n + li] = vals[k];
                            }
                        }
                    }
                    for d in sub_n..pad_n {
                        batched_data[mat_off + d * pad_n + d] = F::new(1.0);
                    }
                    for &g in ext {
                        g2l[g] = usize::MAX;
                    }
                }

                let (solver, is_chol) = if try_chol {
                    let mut bmat = BatchedDenseMatrix::from_col_major(
                        client,
                        actual_sub,
                        pad_n,
                        pad_n,
                        &batched_data,
                    )?;
                    match potrf_strided_batched(client, &mut bmat) {
                        Ok(()) => (
                            LocalSubdomainSolver::BatchedDenseCholesky {
                                factors: bmat,
                                pad_n,
                                num_sub: actual_sub,
                            },
                            true,
                        ),
                        Err(e) if config.local_solver == LocalSolverKind::Auto => {
                            let _ = e;
                            let mut bmat_lu = BatchedDenseMatrix::from_col_major(
                                client,
                                actual_sub,
                                pad_n,
                                pad_n,
                                &batched_data,
                            )?;
                            let pivots = getrf_strided_batched(client, &mut bmat_lu)?;
                            (
                                LocalSubdomainSolver::BatchedDenseLu {
                                    factors: bmat_lu,
                                    pivots,
                                    pad_n,
                                    num_sub: actual_sub,
                                },
                                false,
                            )
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    let mut bmat_lu = BatchedDenseMatrix::from_col_major(
                        client,
                        actual_sub,
                        pad_n,
                        pad_n,
                        &batched_data,
                    )?;
                    let pivots = getrf_strided_batched(client, &mut bmat_lu)?;
                    (
                        LocalSubdomainSolver::BatchedDenseLu {
                            factors: bmat_lu,
                            pivots,
                            pad_n,
                            num_sub: actual_sub,
                        },
                        false,
                    )
                };

                (solver, buf_len, r_src, r_w, node_slots, is_chol)
            } else {
                // Block-diagonal CSR matrix A_blk = diag(A_0, ..., A_{p-1}) of size total_ext.
                let mut r_src = Vec::with_capacity(total_ext);
                let mut r_w = Vec::with_capacity(total_ext);
                let mut node_slots: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
                let mut blk_rp = Vec::with_capacity(total_ext + 1);
                let mut blk_ci = Vec::new();
                let mut blk_vals = Vec::new();
                blk_rp.push(0i32);

                let mut g2l = vec![usize::MAX; n];
                let mut row_off = 0usize;
                for (sid, ext) in ext_sets.iter().enumerate() {
                    for (li, &g) in ext.iter().enumerate() {
                        g2l[g] = li;
                        let slot = row_off + li;
                        r_src.push(g as i32);
                        r_w.push(match config.variant {
                            SchwarzVariant::ScaledAdditive => {
                                let m = (mult[g].max(1)) as f64;
                                F::from(1.0 / m.sqrt()).unwrap_or_else(|| F::new(1.0))
                            }
                            _ => F::new(1.0),
                        });
                        node_slots[g].push((sid, slot));
                    }
                    for &g in ext {
                        let rs = rp[g] as usize;
                        let re = rp[g + 1] as usize;
                        for k in rs..re {
                            let c = ci[k] as usize;
                            let lj = g2l[c];
                            if lj != usize::MAX {
                                blk_ci.push((row_off + lj) as i32);
                                blk_vals.push(vals[k]);
                            }
                        }
                        blk_rp.push(blk_ci.len() as i32);
                    }
                    for &g in ext {
                        g2l[g] = usize::MAX;
                    }
                    row_off += ext.len();
                }

                let a_blk = CsrMatrix::from_host(
                    client,
                    total_ext,
                    total_ext,
                    &blk_rp,
                    &blk_ci,
                    &blk_vals,
                )?;

                let (solver, is_chol) = if try_chol {
                    let mut chol = SparseCholesky::analyze_csr(client, &a_blk, Ordering::Amd)?;
                    match chol.factorize(client, &a_blk) {
                        Ok(()) => (
                            LocalSubdomainSolver::BlockSparseCholesky {
                                solver: Box::new(Mutex::new(chol)),
                                total_ext,
                            },
                            true,
                        ),
                        Err(e) if config.local_solver == LocalSolverKind::Auto => {
                            let _ = e;
                            let mut lu = SparseLu::analyze_csr(client, &a_blk, Ordering::Colamd)?;
                            lu.factorize(client, &a_blk)?;
                            (
                                LocalSubdomainSolver::BlockSparseLu {
                                    solver: Box::new(Mutex::new(lu)),
                                    total_ext,
                                },
                                false,
                            )
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    let mut lu = SparseLu::analyze_csr(client, &a_blk, Ordering::Colamd)?;
                    lu.factorize(client, &a_blk)?;
                    (
                        LocalSubdomainSolver::BlockSparseLu {
                            solver: Box::new(Mutex::new(lu)),
                            total_ext,
                        },
                        false,
                    )
                };

                (solver, total_ext, r_src, r_w, node_slots, is_chol)
            };

        // 4. Build zero-atomic prolongation gather CSR map for each global vertex v in 0..n.
        let mut p_rp = Vec::with_capacity(n + 1);
        let mut p_src = Vec::new();
        let mut p_w = Vec::new();
        p_rp.push(0i32);
        for v in 0..n {
            let owner = part[v];
            match config.variant {
                SchwarzVariant::Restricted => {
                    for &(sid, slot) in &slot_of_node[v] {
                        if sid == owner {
                            p_src.push(slot as i32);
                            p_w.push(F::new(1.0));
                            break;
                        }
                    }
                }
                SchwarzVariant::Additive => {
                    for &(_, slot) in &slot_of_node[v] {
                        p_src.push(slot as i32);
                        p_w.push(F::new(1.0));
                    }
                }
                SchwarzVariant::ScaledAdditive => {
                    let w = F::from(1.0 / (mult[v].max(1) as f64).sqrt())
                        .unwrap_or_else(|| F::new(1.0));
                    for &(_, slot) in &slot_of_node[v] {
                        p_src.push(slot as i32);
                        p_w.push(w);
                    }
                }
            }
            p_rp.push(p_src.len() as i32);
        }

        let restrict_src = DeviceVec::from_slice(client, &restrict_src_host);
        let restrict_w = DeviceVec::from_slice(client, &restrict_w_host);
        let prolong_rp = DeviceVec::from_slice(client, &p_rp);
        let prolong_src = DeviceVec::from_slice(client, &p_src);
        let prolong_w = DeviceVec::from_slice(client, &p_w);

        // 5. Build optional 2-level coarse space correction.
        let (coarse, coarse_dim) = build_coarse_correction(
            client,
            a,
            n,
            &rp,
            &ci,
            &vals,
            &adj,
            &part,
            &cores,
            config,
            used_cholesky,
        )?;

        Ok(Self {
            n,
            config,
            num_subdomains: actual_sub,
            subdomain_core_sizes,
            subdomain_ext_sizes,
            restrict_src,
            restrict_w,
            ext_buf_len,
            prolong_rp,
            prolong_src,
            prolong_w,
            local_solver,
            coarse,
            coarse_dim,
            used_cholesky,
        })
    }

    /// Returns the dimension `n` of the preconditioned `n × n` matrix.
    ///
    /// # Returns
    ///
    /// Number of rows/columns `n`.
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Returns the number of subdomains constructed by multilevel graph partitioning.
    ///
    /// # Returns
    ///
    /// Actual subdomain count (may be smaller than requested if the graph has fewer vertices).
    pub fn num_subdomains(&self) -> usize {
        self.num_subdomains
    }

    /// Returns the algebraic graph overlap depth `δ`.
    ///
    /// # Returns
    ///
    /// Non-negative BFS hop depth (`0` = block Jacobi, `1` = 1-hop overlap, etc.).
    pub fn overlap(&self) -> usize {
        self.config.overlap
    }

    /// Returns the dimension of the 2-level coarse space (`0` for 1-level Schwarz).
    ///
    /// # Returns
    ///
    /// Number of coarse degrees of freedom `n_c` (or `0` when [`CoarseSpaceKind::None`] is used).
    pub fn coarse_dim(&self) -> usize {
        self.coarse_dim
    }

    /// Returns the non-overlapping core size `|Ω_i⁰|` of each subdomain.
    ///
    /// # Returns
    ///
    /// Slice of length `self.num_subdomains()` whose entries sum to `self.nrows()`.
    pub fn subdomain_core_sizes(&self) -> &[usize] {
        &self.subdomain_core_sizes
    }

    /// Returns the extended overlapping size `|Ω_i^δ|` of each subdomain.
    ///
    /// # Returns
    ///
    /// Slice of length `self.num_subdomains()` with `ext_size >= core_size` for every subdomain.
    pub fn subdomain_ext_sizes(&self) -> &[usize] {
        &self.subdomain_ext_sizes
    }

    /// Returns whether SPD Cholesky factorization was selected for local subdomain solves.
    ///
    /// # Returns
    ///
    /// `true` if local blocks were factored with Cholesky (`L Lᵀ`), or `false` if LU was used.
    pub fn uses_cholesky(&self) -> bool {
        self.used_cholesky
    }

    /// Apply only the 1-level fine overlapping Schwarz operator `M_fine⁻¹ r -> z`.
    fn apply_fine(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let r_ext = DeviceVec::<R, F>::uninit(client, self.ext_buf_len);
        let (c_res, d_res) = grid_2d_for_threads(self.ext_buf_len, WORKGROUP_SIZE);
        unsafe {
            schwarz_restrict_kernel::launch_unchecked::<F, R>(
                client,
                c_res,
                d_res,
                r.as_arg(),
                self.restrict_src.as_arg(),
                self.restrict_w.as_arg(),
                r_ext.as_arg(),
                self.ext_buf_len as u32,
            );
        }

        let mut x_ext = DeviceVec::<R, F>::uninit(client, self.ext_buf_len);
        match &self.local_solver {
            LocalSubdomainSolver::BatchedDenseCholesky { factors, .. } => {
                potrs_vec_strided_batched(client, factors, &r_ext, &mut x_ext)?;
            }
            LocalSubdomainSolver::BatchedDenseLu {
                factors, pivots, ..
            } => {
                getrs_vec_strided_batched(
                    client,
                    Transpose::NoTrans,
                    factors,
                    pivots,
                    &r_ext,
                    &mut x_ext,
                )?;
            }
            LocalSubdomainSolver::BlockSparseCholesky { solver, .. } => {
                solver
                    .lock()
                    .expect("block sparse Cholesky mutex poisoned")
                    .solve(client, &r_ext, &mut x_ext)?;
            }
            LocalSubdomainSolver::BlockSparseLu { solver, .. } => {
                solver
                    .lock()
                    .expect("block sparse LU mutex poisoned")
                    .solve(client, &r_ext, &mut x_ext)?;
            }
        }

        let (c_pro, d_pro) = grid_2d_for_threads(self.n, WORKGROUP_SIZE);
        unsafe {
            schwarz_prolong_gather_kernel::launch_unchecked::<F, R>(
                client,
                c_pro,
                d_pro,
                x_ext.as_arg(),
                self.prolong_rp.as_arg(),
                self.prolong_src.as_arg(),
                self.prolong_w.as_arg(),
                z.as_arg(),
                self.n as u32,
            );
        }
        Ok(())
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for AdditiveSchwarzPreconditioner<R, F>
{
    /// Applies the 1-level or 2-level overlapping Schwarz preconditioner `z = M⁻¹ r` on the GPU.
    ///
    /// Executes the fine-level overlapping subdomain solves via zero-atomic restriction and
    /// gathered prolongation kernels, and (when configured) combines them with the 2-level
    /// Galerkin coarse-space or Schur-interface correction (additively or multiplicatively;
    /// symmetrized coarse-fine-coarse when `multiplicative_coarse` is `true` and
    /// `variant != SchwarzVariant::Restricted`).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to run GPU kernels and local/coarse solves.
    /// - `r`: Input residual vector of length `n`.
    /// - `z`: Output preconditioned vector of length `n`, overwritten with `M⁻¹ r`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    /// - Errors propagated from the underlying local or coarse-level direct solvers.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AdditiveSchwarzPreconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }

        match &self.coarse {
            CoarseCorrection::None => self.apply_fine(client, r, z),
            CoarseCorrection::Galerkin(g) => {
                let GalerkinCoarse {
                    r0,
                    p0,
                    a0_solver,
                    a_ref,
                    nc,
                    multiplicative,
                    symmetric,
                } = g.as_ref();
                if !*multiplicative {
                    // Additive 2-level: z = M_fine^{-1} r + P_0 A_0^{-1} R_0 r
                    self.apply_fine(client, r, z)?;
                    let mut rc = DeviceVec::<R, F>::uninit(client, *nc);
                    csr_spmv(client, F::new(1.0), r0, r, F::new(0.0), &mut rc)?;
                    let mut xc = DeviceVec::<R, F>::uninit(client, *nc);
                    a0_solver.solve(client, &rc, &mut xc)?;
                    csr_spmv(client, F::new(1.0), p0, &xc, F::new(1.0), z)?;
                    Ok(())
                } else {
                    // Multiplicative (hybrid) 2-level:
                    //   z0 = P_0 A_0^{-1} R_0 r
                    //   r1 = r - A z0
                    //   z1 = z0 + M_fine^{-1} r1
                    //   (if symmetric: add post-coarse correction on r - A z1)
                    let a_mat = a_ref.as_ref().expect("multiplicative coarse holds A");
                    let mut rc = DeviceVec::<R, F>::uninit(client, *nc);
                    let mut xc = DeviceVec::<R, F>::uninit(client, *nc);
                    csr_spmv(client, F::new(1.0), r0, r, F::new(0.0), &mut rc)?;
                    a0_solver.solve(client, &rc, &mut xc)?;
                    csr_spmv(client, F::new(1.0), p0, &xc, F::new(0.0), z)?;

                    let mut r1 = r.clone_device(client);
                    csr_spmv(client, F::new(-1.0), a_mat, z, F::new(1.0), &mut r1)?;

                    let mut z_fine = DeviceVec::<R, F>::uninit(client, self.n);
                    self.apply_fine(client, &r1, &mut z_fine)?;
                    axpy(client, F::new(1.0), &z_fine, z)?;

                    if *symmetric {
                        let mut r2 = r.clone_device(client);
                        csr_spmv(client, F::new(-1.0), a_mat, z, F::new(1.0), &mut r2)?;
                        csr_spmv(client, F::new(1.0), r0, &r2, F::new(0.0), &mut rc)?;
                        a0_solver.solve(client, &rc, &mut xc)?;
                        csr_spmv(client, F::new(1.0), p0, &xc, F::new(1.0), z)?;
                    }
                    Ok(())
                }
            }
            CoarseCorrection::ExactSchurInterface {
                schur,
                s_solver,
                n_schur,
            } => {
                // Exact 2-level interface Schur solve via SparseSchurSolver:
                //   g_s = r2 - A21 A11^{-1} r1
                //   z2 = S^{-1} g_s
                //   z1 = A11^{-1} (r1 - A12 z2)
                let mut guard = schur.lock().expect("SparseSchurSolver mutex poisoned");
                let g_s = guard.forward_eliminate(client, r)?;
                let mut z2 = DeviceVec::<R, F>::uninit(client, *n_schur);
                s_solver.solve(client, &g_s, &mut z2)?;
                guard.back_substitute(client, r, &z2, z)?;
                Ok(())
            }
        }
    }
}

// ============================================================================
// Setup Helpers (SPD Heuristic, Coarse Basis & Galerkin Assembly)
// ============================================================================

fn looks_spd<F: num_traits::Float>(n: usize, rp: &[i32], ci: &[i32], vals: &[F]) -> bool {
    let zero = F::zero();
    for r in 0..n {
        let rs = rp[r] as usize;
        let re = rp[r + 1] as usize;
        let mut diag = zero;
        for k in rs..re {
            let c = ci[k] as usize;
            if c == r {
                diag = vals[k];
            } else if c > r {
                // Quick symmetry check on partner entry (c, r).
                let cs = rp[c] as usize;
                let ce = rp[c + 1] as usize;
                let mut found = false;
                if let Ok(pos) = ci[cs..ce].binary_search(&(r as i32)) {
                    let v1 = vals[k].to_f64().unwrap_or(0.0);
                    let v2 = vals[cs + pos].to_f64().unwrap_or(0.0);
                    let scale = v1.abs().max(v2.abs()).max(1.0);
                    if (v1 - v2).abs() <= 1e-6 * scale {
                        found = true;
                    }
                }
                if !found {
                    return false;
                }
            }
        }
        if diag <= zero {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn build_coarse_correction<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    adj: &[Vec<usize>],
    part: &[usize],
    cores: &[Vec<usize>],
    config: SchwarzConfig,
    is_spd: bool,
) -> Result<(CoarseCorrection<R, F>, usize)> {
    match config.coarse_space {
        CoarseSpaceKind::None => Ok((CoarseCorrection::None, 0)),
        CoarseSpaceKind::Nicolaides => {
            // 1 orthonormalized constant vector per subdomain core.
            let mut basis: Vec<Vec<(usize, f64)>> = Vec::with_capacity(cores.len());
            for core in cores {
                if core.is_empty() {
                    continue;
                }
                let inv_sqrt = 1.0 / (core.len() as f64).sqrt();
                basis.push(core.iter().map(|&v| (v, inv_sqrt)).collect());
            }
            build_galerkin_coarse(client, a, n, rp, ci, vals, &basis, config, is_spd)
        }
        CoarseSpaceKind::Spectral => {
            let modes = config.coarse_modes_per_subdomain.max(1);
            let mut basis: Vec<Vec<(usize, f64)>> = Vec::with_capacity(cores.len() * modes);
            let mut g2l = vec![usize::MAX; n];
            for core in cores {
                let m = core.len();
                if m == 0 {
                    continue;
                }
                let k_local = modes.min(m);
                let local_vecs = compute_local_spectral_modes(core, rp, ci, vals, &mut g2l, k_local);
                for vec_l in local_vecs {
                    let mut col = Vec::with_capacity(m);
                    for (li, &g) in core.iter().enumerate() {
                        col.push((g, vec_l[li]));
                    }
                    basis.push(col);
                }
            }
            build_galerkin_coarse(client, a, n, rp, ci, vals, &basis, config, is_spd)
        }
        CoarseSpaceKind::SchurInterface => {
            // Identify subdomain interface vertices Γ = {v | ∃ u ∈ adj(v): part[u] != part[v]}.
            let mut is_iface = vec![false; n];
            let mut iface_nodes = Vec::new();
            for v in 0..n {
                if adj[v].iter().any(|&u| part[u] != part[v]) {
                    is_iface[v] = true;
                    iface_nodes.push(v);
                }
            }
            if iface_nodes.is_empty() || iface_nodes.len() == n {
                return Ok((CoarseCorrection::None, 0));
            }

            if iface_nodes.len() <= SCHUR_EXACT_INTERFACE_MAX {
                // Exact Schur complement condensation via Tier 15 SparseSchurSolver!
                let kind = if is_spd {
                    SchurFactorKind::Cholesky
                } else {
                    SchurFactorKind::Lu
                };
                let mut schur = SparseSchurSolver::analyze(
                    client,
                    a,
                    &iface_nodes,
                    kind,
                    if is_spd { Ordering::Amd } else { Ordering::Colamd },
                )?;
                schur.factorize(client, a)?;
                let n_schur = iface_nodes.len();
                let s_solver = {
                    let s_dense = schur.schur_complement_dense()?;
                    if is_spd {
                        match DenseCholesky::factorize_new(client, Uplo::Lower, s_dense) {
                            Ok(c) => CoarseSolverFactor::DenseChol(Mutex::new(c)),
                            Err(_) => CoarseSolverFactor::DenseLu(Mutex::new(
                                DenseLu::factorize_new(client, s_dense)?,
                            )),
                        }
                    } else {
                        CoarseSolverFactor::DenseLu(Mutex::new(DenseLu::factorize_new(
                            client, s_dense,
                        )?))
                    }
                };
                return Ok((
                    CoarseCorrection::ExactSchurInterface {
                        schur: Box::new(Mutex::new(schur)),
                        s_solver,
                        n_schur,
                    },
                    n_schur,
                ));
            }

            // Large interface (|Γ| > SCHUR_EXACT_INTERFACE_MAX): build an interface-edge
            // aggregate coarse space (1 mode per subdomain core + 1 mode per subdomain interface
            // face Γ_{ij}) and solve via Galerkin coarse operator.
            let mut face_groups: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for &v in &iface_nodes {
                let p = part[v];
                let mut min_nbr = usize::MAX;
                for &u in &adj[v] {
                    if part[u] != p && part[u] < min_nbr {
                        min_nbr = part[u];
                    }
                }
                let key = if p < min_nbr { (p, min_nbr) } else { (min_nbr, p) };
                face_groups.entry(key).or_default().push(v);
            }
            let mut basis: Vec<Vec<(usize, f64)>> =
                Vec::with_capacity(cores.len() + face_groups.len());
            for (_, nodes) in face_groups {
                if !nodes.is_empty() {
                    let w = 1.0 / (nodes.len() as f64).sqrt();
                    basis.push(nodes.iter().map(|&v| (v, w)).collect());
                }
            }
            // Add interior-only aggregate per subdomain so basis stays full-rank & linearly independent.
            for core in cores {
                let interior: Vec<usize> = core.iter().copied().filter(|&v| !is_iface[v]).collect();
                if !interior.is_empty() {
                    let w = 1.0 / (interior.len() as f64).sqrt();
                    basis.push(interior.iter().map(|&v| (v, w)).collect());
                }
            }
            build_galerkin_coarse(client, a, n, rp, ci, vals, &basis, config, is_spd)
        }
    }
}

/// Compute `k_local` smoothest orthonormal local subdomain modes via damped Jacobi / power
/// smoothing of the local symmetric Neumann matrix (always includes the constant mode for `k >= 1`,
/// plus smooth low-energy channel modes capturing high-contrast jumps).
fn compute_local_spectral_modes<F: num_traits::Float>(
    core: &[usize],
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    g2l: &mut [usize],
    k_local: usize,
) -> Vec<Vec<f64>> {
    let m = core.len();
    for (li, &g) in core.iter().enumerate() {
        g2l[g] = li;
    }

    // Build symmetric local Neumann operator A_neu (row-sum zero on interior edges) and max-row bound.
    let mut loc_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    let mut diag_neu = vec![0.0f64; m];
    let mut gershgorin_max = 1.0f64;

    for (li, &g) in core.iter().enumerate() {
        let rs = rp[g] as usize;
        let re = rp[g + 1] as usize;
        let mut off_sum = 0.0f64;
        let mut off_abs = 0.0f64;
        for k in rs..re {
            let c = ci[k] as usize;
            let lj = g2l[c];
            if lj != usize::MAX && lj != li {
                let v = vals[k].to_f64().unwrap_or(0.0);
                loc_adj[li].push((lj, v));
                off_sum += v;
                off_abs += v.abs();
            }
        }
        let d = (-off_sum).abs().max(off_abs).max(1e-12);
        diag_neu[li] = d;
        gershgorin_max = gershgorin_max.max(d + off_abs);
    }

    for &g in core {
        g2l[g] = usize::MAX;
    }

    // Mode 0: normalized constant vector.
    let mut modes: Vec<Vec<f64>> = Vec::with_capacity(k_local);
    let inv_sqrt = 1.0 / (m as f64).sqrt();
    modes.push(vec![inv_sqrt; m]);

    // Additional modes 1..k_local: smooth orthogonal vectors obtained by shifted power iteration
    // v <- (I - ω D^{-1} A_neu) v (amplifies eigenvalues near 0, i.e., smooth high-contrast islands!).
    let omega = 0.65f64;
    let mut tmp = vec![0.0f64; m];
    for mode_idx in 1..k_local {
        // Deterministic linearly independent seed (smooth cosine / linear gradient).
        let mut v: Vec<f64> = (0..m)
            .map(|i| {
                let t = (i as f64 + 0.5) / (m as f64);
                (std::f64::consts::PI * (mode_idx as f64) * t).cos()
            })
            .collect();
        orthogonalize_against(&mut v, &modes);
        if !normalize_vec(&mut v) {
            continue;
        }
        for _ in 0..16 {
            for i in 0..m {
                let mut av = diag_neu[i] * v[i];
                for &(j, w) in &loc_adj[i] {
                    av += w * v[j];
                }
                let inv_d = 1.0 / diag_neu[i].max(1e-12);
                tmp[i] = v[i] - omega * inv_d * av;
            }
            v.copy_from_slice(&tmp);
            orthogonalize_against(&mut v, &modes);
            if !normalize_vec(&mut v) {
                break;
            }
        }
        // Final Gram-Schmidt + check norm.
        orthogonalize_against(&mut v, &modes);
        if normalize_vec(&mut v) {
            modes.push(v);
        }
    }

    let _ = gershgorin_max;
    modes
}

fn orthogonalize_against(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for b in basis {
            let dot: f64 = v.iter().zip(b.iter()).map(|(a, b)| a * b).sum();
            for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                *vi -= dot * bi;
            }
        }
    }
}

fn normalize_vec(v: &mut [f64]) -> bool {
    let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if nrm <= 1e-12 {
        return false;
    }
    let inv = 1.0 / nrm;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

/// Assemble GPU `R_0` (`nc × n`), `P_0 = R_0^T` (`n × nc`), and factored Galerkin coarse operator
/// `A_0 = R_0 A P_0` (`nc × nc`).
#[allow(clippy::too_many_arguments)]
fn build_galerkin_coarse<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
    basis: &[Vec<(usize, f64)>],
    config: SchwarzConfig,
    is_spd: bool,
) -> Result<(CoarseCorrection<R, F>, usize)> {
    let nc = basis.len();
    if nc == 0 {
        return Ok((CoarseCorrection::None, 0));
    }

    let _ = a;
    // Build R_0 (nc × n CSR) and P_0 = R_0^T (n × nc CSR).
    let mut r0_rp = Vec::with_capacity(nc + 1);
    let mut r0_ci = Vec::new();
    let mut r0_vals = Vec::new();
    let mut p0_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    r0_rp.push(0i32);
    for (c_id, col) in basis.iter().enumerate() {
        let mut sorted = col.clone();
        sorted.sort_unstable_by_key(|&(v, _)| v);
        for &(v, w) in &sorted {
            r0_ci.push(v as i32);
            r0_vals.push(F::from(w).unwrap_or_else(|| F::new(0.0)));
            p0_rows[v].push((c_id, w));
        }
        r0_rp.push(r0_ci.len() as i32);
    }

    let mut p0_rp = Vec::with_capacity(n + 1);
    let mut p0_ci = Vec::new();
    let mut p0_vals = Vec::new();
    p0_rp.push(0i32);
    for row in &mut p0_rows {
        row.sort_unstable_by_key(|&(c, _)| c);
        for &(c, w) in row.iter() {
            p0_ci.push(c as i32);
            p0_vals.push(F::from(w).unwrap_or_else(|| F::new(0.0)));
        }
        p0_rp.push(p0_ci.len() as i32);
    }

    let r0 = CsrMatrix::from_host(client, nc, n, &r0_rp, &r0_ci, &r0_vals)?;
    let p0 = CsrMatrix::from_host(client, n, nc, &p0_rp, &p0_ci, &p0_vals)?;

    // Assemble exact Galerkin matrix A_0 = R_0 A P_0 in O(nnz(A) * modes_per_row).
    let a0_solver = if nc <= 256 {
        let mut a0_dense = vec![0.0f64; nc * nc]; // column-major
        for (i_c, col_i) in basis.iter().enumerate() {
            for &(u, wi) in col_i {
                let rs = rp[u] as usize;
                let re = rp[u + 1] as usize;
                for k in rs..re {
                    let v = ci[k] as usize;
                    let a_uv = vals[k].to_f64().unwrap_or(0.0);
                    for &(j_c, wj) in &p0_rows[v] {
                        a0_dense[j_c * nc + i_c] += wi * a_uv * wj;
                    }
                }
            }
        }
        let a0_f: Vec<F> = a0_dense
            .into_iter()
            .map(|x| F::from(x).unwrap_or_else(|| F::new(0.0)))
            .collect();
        let a0_mat = DenseMatrix::from_col_major(client, nc, nc, &a0_f)?;
        if is_spd {
            match DenseCholesky::factorize_new(client, Uplo::Lower, &a0_mat) {
                Ok(c) => CoarseSolverFactor::DenseChol(Mutex::new(c)),
                Err(_) => CoarseSolverFactor::DenseLu(Mutex::new(DenseLu::factorize_new(
                    client, &a0_mat,
                )?)),
            }
        } else {
            CoarseSolverFactor::DenseLu(Mutex::new(DenseLu::factorize_new(client, &a0_mat)?))
        }
    } else {
        let mut a0_rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nc];
        for (i_c, col_i) in basis.iter().enumerate() {
            for &(u, wi) in col_i {
                let rs = rp[u] as usize;
                let re = rp[u + 1] as usize;
                for k in rs..re {
                    let v = ci[k] as usize;
                    let a_uv = vals[k].to_f64().unwrap_or(0.0);
                    for &(j_c, wj) in &p0_rows[v] {
                        *a0_rows[i_c].entry(j_c).or_insert(0.0) += wi * a_uv * wj;
                    }
                }
            }
        }
        let mut a0_rp = Vec::with_capacity(nc + 1);
        let mut a0_ci = Vec::new();
        let mut a0_vals = Vec::new();
        a0_rp.push(0i32);
        for row in &a0_rows {
            for (&j_c, &v) in row {
                if v != 0.0 {
                    a0_ci.push(j_c as i32);
                    a0_vals.push(F::from(v).unwrap_or_else(|| F::new(0.0)));
                }
            }
            a0_rp.push(a0_ci.len() as i32);
        }
        let a0_csr = CsrMatrix::from_host(client, nc, nc, &a0_rp, &a0_ci, &a0_vals)?;
        if is_spd {
            let mut c = SparseCholesky::analyze_csr(client, &a0_csr, Ordering::Amd)?;
            match c.factorize(client, &a0_csr) {
                Ok(()) => CoarseSolverFactor::SparseChol(Box::new(Mutex::new(c))),
                Err(_) => {
                    let mut lu = SparseLu::analyze_csr(client, &a0_csr, Ordering::Colamd)?;
                    lu.factorize(client, &a0_csr)?;
                    CoarseSolverFactor::SparseLu(Box::new(Mutex::new(lu)))
                }
            }
        } else {
            let mut lu = SparseLu::analyze_csr(client, &a0_csr, Ordering::Colamd)?;
            lu.factorize(client, &a0_csr)?;
            CoarseSolverFactor::SparseLu(Box::new(Mutex::new(lu)))
        }
    };

    let a_ref = if config.multiplicative_coarse {
        Some(CsrMatrix::from_host(client, n, n, rp, ci, vals)?)
    } else {
        None
    };

    Ok((
        CoarseCorrection::Galerkin(Box::new(GalerkinCoarse {
            r0,
            p0,
            a0_solver,
            a_ref,
            nc,
            multiplicative: config.multiplicative_coarse,
            symmetric: config.variant != SchwarzVariant::Restricted,
        })),
        nc,
    ))
}
