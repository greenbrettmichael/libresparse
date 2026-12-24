//! GPU Algebraic Multigrid (`AMG`) preconditioner supporting **Smoothed Aggregation** and
//! **Classical Ruge–Stüben** coarsening.
//!
//! Algebraic Multigrid achieves mesh-independent `O(N)` convergence on large 2D/3D elliptic PDEs,
//! structural mechanics, elasticity, and finite-element discretizations by combining fine-grid
//! high-frequency smoothing with recursive coarse-grid corrections:
//!
//! - **Coarsening & interpolation**:
//!   - [`AmgMethod::SmoothedAggregation`]: symmetric strength-of-connection filtering, GPU parallel
//!     MIS-2 aggregation (Bell–Dalton–Olson), exact near-nullspace tracking across levels without
//!     floating-point atomics, and optional damped-Jacobi prolongator smoothing
//!     `P = (I - ω D_f⁻¹ A_f) P_0`.
//!   - [`AmgMethod::Classical`]: Ruge–Stüben strength-of-connection filtering, GPU PMIS C/F
//!     splitting, and direct interpolation.
//! - **Galerkin coarse operators**: `A_c = Pᵀ A P` assembled on GPU via [`crate::csr_transpose`]
//!   and reusable [`CsrSpgemmPlan`]s so [`AmgPreconditioner::refactorize`] updates numerical values
//!   across the entire hierarchy without rebuilding aggregates or sparsity patterns.
//! - **Multigrid cycles**:
//!   - [`AmgCycle::V`] and [`AmgCycle::W`]: linear, symmetric positive-definite cycles when paired
//!     with SPD smoothers on an SPD matrix — directly compatible with [`pcg_solve`](crate::pcg_solve).
//!   - [`AmgCycle::K`]: Notay's nonlinear 2-step Krylov-accelerated K-cycle — pair with flexible
//!     solvers [`fcg_solve`](crate::fcg_solve) or [`fgmres_solve`](crate::fgmres_solve).
//! - **GPU smoothers & coarse solvers**: Chebyshev polynomial, ℓ₁-Jacobi, or multicolored
//!   Gauss-Seidel/SOR smoothers; exact GPU coarse solves via [`potrf`](crate::potrf)/[`potrs_vec`](crate::potrs_vec),
//!   [`SparseCholesky`], or [`getrf`](crate::getrf)/[`getrs_vec`](crate::getrs_vec) fallback.
//!
//! # References
//!
//! - P. Vaněk, J. Mandel, and M. Brezina, "Algebraic Multigrid by Smoothed Aggregation for Second
//!   and Fourth Order Elliptic Problems," *Computing*, 56(3):179–196, 1996.
//! - N. Bell, S. Dalton, and L. N. Olson, "Exposing Fine-Grained Parallelism in Algebraic Multigrid
//!   Methods," *SIAM Journal on Scientific Computing*, 34(4):C123–C152, 2012.
//! - J. W. Ruge and K. Stüben, "Algebraic Multigrid," in *Multigrid Methods*, Frontiers in Applied
//!   Mathematics, Vol. 3, SIAM, 1987, pp. 73–130.
//! - H. De Sterck, U. M. Yang, and J. J. Heys, "Reducing Complexity in Parallel Algebraic
//!   Multigrid Preconditioners," *SIAM Journal on Matrix Analysis and Applications*,
//!   27(4):1019–1039, 2006.
//! - Y. Notay and P. S. Vassilevski, "Recursive Krylov-Based Multigrid Cycles," *Numerical Linear
//!   Algebra with Applications*, 15(5):473–487, 2008.

use core::mem::size_of;
use std::sync::Mutex;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{axpy, dot, nrm2, scal};
use crate::cholesky::{potrf, potrs_vec};
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::lu::{LuPivots, getrf, getrs_vec};
use crate::ordering::Ordering;
use crate::radix_sort::exclusive_scan_u32;
use crate::smoothers::{
    ChebyshevConfig, ChebyshevSmoother, L1JacobiSmoother, MulticolorGsConfig, MulticolorGsSmoother,
    Smoother, SweepDirection, estimate_spectral_radius, f64_to_f, zero_vec_in_place,
};
use crate::sparse_cholesky::SparseCholesky;
use crate::spgemm::{CsrSpgemmPlan, csr_geam, csr_spgemm};
use crate::spmm::{CsrTransposePlan, csr_transpose};
use crate::spmv::csr_spmv;
use crate::traits::Preconditioner;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

// ============================================================================
// Configuration & Diagnostics Types
// ============================================================================

/// Algebraic multigrid coarsening and prolongation strategy for [`AmgPreconditioner`].
///
/// Both strategies construct symmetric Galerkin coarse operators `A_c = Pᵀ A P` on the GPU.
/// When combined with [`AmgCycle::V`] or [`AmgCycle::W`] and an SPD smoother on an SPD matrix,
/// either method produces an SPD preconditioner suitable for [`pcg_solve`](crate::pcg_solve).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmgMethod {
    /// Smoothed Aggregation AMG (Vaněk–Mandel–Brezina with Bell–Dalton–Olson GPU MIS-2 parallel
    /// aggregation).
    ///
    /// Groups strongly connected DOFs into distance-2 aggregates, builds a piecewise-constant
    /// tentative prolongator `P_0` preserving the tracked near-nullspace vector, and (when
    /// [`AmgConfig::smooth_prolongator`] is `true`) applies one damped-Jacobi smoothing step
    /// `P = (I - ω D_f⁻¹ A_f) P_0`. Recommended default for SPD elliptic PDEs and FEM systems.
    SmoothedAggregation,
    /// Classical Ruge–Stüben AMG with GPU PMIS (Parallel Modified Independent Set) C/F splitting
    /// and direct interpolation.
    ///
    /// Selects coarse (C) and fine (F) points in parallel on the strength graph and interpolates
    /// F-points from their strong C-point neighbors. Well suited to M-matrix discretizations and
    /// anisotropic diffusion problems.
    Classical,
}

/// Multigrid cycle traversal strategy for [`AmgPreconditioner`].
///
/// Controls how coarse-grid corrections are recursively invoked at each level and determines
/// whether the resulting preconditioner is linear/SPD or nonlinear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmgCycle {
    /// Standard V-cycle: 1 coarse-grid recursion per level.
    ///
    /// Lowest per-application cost. Produces a symmetric positive-definite preconditioner for SPD
    /// matrices (with symmetric pre/post smoothing), ideal for [`pcg_solve`](crate::pcg_solve).
    V,
    /// W-cycle: 2 coarse-grid recursions per intermediate level.
    ///
    /// Stronger coarse-grid correction than a V-cycle at moderate extra cost. Remains linear and
    /// SPD for SPD matrices, directly compatible with [`pcg_solve`](crate::pcg_solve).
    W,
    /// Notay's nonlinear K-cycle: 2-step flexible Krylov (FCG/GCR) acceleration on each
    /// intermediate coarse level.
    ///
    /// Significantly improves robustness for unsmoothed aggregation, high-contrast coefficients,
    /// or difficult PDEs, but makes the preconditioner nonlinear (variable between outer steps).
    /// Must be paired with a flexible Krylov solver such as [`fcg_solve`](crate::fcg_solve) or
    /// [`fgmres_solve`](crate::fgmres_solve).
    K,
}

/// Smoother choice for pre- and post-smoothing on all non-coarsest levels of [`AmgPreconditioner`].
///
/// All three smoother options preserve symmetry of V- and W-cycles on SPD matrices:
/// `Chebyshev` and `L1Jacobi` are inherently symmetric, while `MulticolorGs` runs forward sweeps
/// during pre-smoothing and backward sweeps during post-smoothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AmgSmootherKind {
    /// 1st-kind polynomial Chebyshev smoother ([`ChebyshevSmoother`]).
    ///
    /// Pure SpMV-only execution with zero triangular solves and zero host synchronization per
    /// cycle; SPD on SPD matrices and well suited for both CUDA and WebGPU backends.
    Chebyshev {
        /// Chebyshev polynomial degree (`>= 1`; typical: `2` or `3`).
        degree: usize,
        /// Lower spectral interval ratio `lower_ratio × λ̂_max` in `(0, 1)` (typical: `0.05..0.30`,
        /// default `0.08`).
        lower_ratio: f64,
    },
    /// Unconditionally convergent ℓ₁-Jacobi smoother ([`L1JacobiSmoother`]).
    ///
    /// Pure SpMV-only and strictly SPD on SPD matrices without spectral-radius estimation.
    L1Jacobi {
        /// Positive damping factor `ω > 0` (`1.0` is unconditionally convergent for SPD matrices).
        damping: f64,
    },
    /// Parallel multicolored Gauss-Seidel / SOR smoother ([`MulticolorGsSmoother`]).
    ///
    /// Runs forward color sweeps during pre-smoothing and backward color sweeps during
    /// post-smoothing so the combined V/W-cycle remains symmetric positive-definite for SPD `A`.
    MulticolorGs {
        /// Relaxation parameter `ω` in `(0, 2)` (`1.0` = Gauss-Seidel, `> 1.0` = SOR).
        omega: f64,
    },
}

/// Direct solver backend selected automatically for the coarsest level of [`AmgPreconditioner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarseSolverKind {
    /// Dense GPU Cholesky factorization via [`potrf`](crate::potrf) and [`potrs_vec`](crate::potrs_vec)
    /// (used when the coarsest dimension is at most [`AmgConfig::dense_coarse_threshold`] and the
    /// coarse operator is SPD).
    DenseCholesky,
    /// Sparse multifrontal GPU Cholesky factorization via [`SparseCholesky`] with AMD ordering
    /// (used when the coarsest dimension exceeds [`AmgConfig::dense_coarse_threshold`] and the
    /// coarse operator is SPD).
    SparseCholesky,
    /// Dense GPU LU factorization with partial pivoting via [`getrf`](crate::getrf) and
    /// [`getrs_vec`](crate::getrs_vec), used automatically as a fallback if Cholesky fails on a
    /// non-SPD or nearly singular coarse operator.
    DenseLu,
}

/// Configuration parameters for constructing an [`AmgPreconditioner`].
///
/// Use [`AmgConfig::smoothed_aggregation`] (also [`Default::default`]) or [`AmgConfig::classical`]
/// as starting presets and override individual fields as needed.
#[derive(Debug, Clone, Copy)]
pub struct AmgConfig {
    /// Coarsening and prolongation strategy ([`AmgMethod::SmoothedAggregation`] or
    /// [`AmgMethod::Classical`]).
    pub method: AmgMethod,
    /// Multigrid cycle type ([`AmgCycle::V`], [`AmgCycle::W`], or [`AmgCycle::K`]).
    pub cycle: AmgCycle,
    /// Smoother applied on every non-coarsest level.
    pub smoother: AmgSmootherKind,
    /// Number of pre-smoothing sweeps per level (0 disables pre-smoothing).
    pub pre_sweeps: usize,
    /// Number of post-smoothing sweeps per level (0 disables post-smoothing). For SPD V/W-cycles
    /// with [`pcg_solve`](crate::pcg_solve), set `pre_sweeps == post_sweeps`.
    pub post_sweeps: usize,
    /// Strength-of-connection threshold `θ` in `[0, 1)`.
    ///
    /// In [`AmgMethod::SmoothedAggregation`], entry `(i, j)` is strong when
    /// `A[i, j]² >= θ² |A[i, i]| |A[j, j]|` (typical: `0.0`–`0.08`). In [`AmgMethod::Classical`],
    /// entry `(i, j)` is strong when `-A[i, j] >= θ max_{k != i}(-A[i, k])` (typical: `0.25`).
    pub strength_threshold: f64,
    /// Whether to apply one damped-Jacobi prolongator smoothing step
    /// `P = (I - ω D_f⁻¹ A_f) P_0` in [`AmgMethod::SmoothedAggregation`] mode.
    ///
    /// Setting this to `false` yields pure unsmoothed aggregation (often paired with
    /// [`AmgCycle::K`]). Ignored in [`AmgMethod::Classical`] mode.
    pub smooth_prolongator: bool,
    /// Maximum number of hierarchy levels, including finest and coarsest (`>= 1`).
    pub max_levels: usize,
    /// Coarsening stops once the current level dimension satisfies `n <= max_coarse_size` (`>= 1`).
    pub max_coarse_size: usize,
    /// Dimension threshold below which the coarsest operator is solved with GPU
    /// [`CoarseSolverKind::DenseCholesky`] rather than [`CoarseSolverKind::SparseCholesky`].
    pub dense_coarse_threshold: usize,
}

impl Default for AmgConfig {
    fn default() -> Self {
        Self::smoothed_aggregation()
    }
}

impl AmgConfig {
    /// Returns the recommended Smoothed Aggregation preset for SPD elliptic PDEs and FEM systems.
    ///
    /// Uses [`AmgMethod::SmoothedAggregation`], [`AmgCycle::V`], degree-2 Chebyshev smoothing
    /// (`lower_ratio = 0.08`), 1 pre/post sweep, `strength_threshold = 0.08`, smoothed
    /// prolongators, `max_levels = 12`, `max_coarse_size = 128`, and
    /// `dense_coarse_threshold = 256`.
    ///
    /// # Returns
    ///
    /// Default Smoothed Aggregation [`AmgConfig`].
    pub fn smoothed_aggregation() -> Self {
        Self {
            method: AmgMethod::SmoothedAggregation,
            cycle: AmgCycle::V,
            smoother: AmgSmootherKind::Chebyshev {
                degree: 2,
                lower_ratio: 0.08,
            },
            pre_sweeps: 1,
            post_sweeps: 1,
            strength_threshold: 0.08,
            smooth_prolongator: true,
            max_levels: 12,
            max_coarse_size: 128,
            dense_coarse_threshold: 256,
        }
    }

    /// Returns the recommended Classical Ruge–Stüben PMIS preset.
    ///
    /// Uses [`AmgMethod::Classical`], [`AmgCycle::V`], degree-2 Chebyshev smoothing
    /// (`lower_ratio = 0.08`), 1 pre/post sweep, `strength_threshold = 0.25`, `max_levels = 12`,
    /// `max_coarse_size = 128`, and `dense_coarse_threshold = 256`.
    ///
    /// # Returns
    ///
    /// Default Classical Ruge–Stüben [`AmgConfig`].
    pub fn classical() -> Self {
        Self {
            method: AmgMethod::Classical,
            cycle: AmgCycle::V,
            smoother: AmgSmootherKind::Chebyshev {
                degree: 2,
                lower_ratio: 0.08,
            },
            pre_sweeps: 1,
            post_sweeps: 1,
            strength_threshold: 0.25,
            smooth_prolongator: false,
            max_levels: 12,
            max_coarse_size: 128,
            dense_coarse_threshold: 256,
        }
    }

    fn validate(&self) -> Result<()> {
        if !self.strength_threshold.is_finite()
            || self.strength_threshold < 0.0
            || self.strength_threshold >= 1.0
        {
            return Err(LibreSparseError::InvalidConfig(format!(
                "AmgConfig::strength_threshold must be in [0, 1), got {}",
                self.strength_threshold
            )));
        }
        if self.max_levels == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "AmgConfig::max_levels must be >= 1".to_string(),
            ));
        }
        if self.max_coarse_size == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "AmgConfig::max_coarse_size must be >= 1".to_string(),
            ));
        }
        match self.smoother {
            AmgSmootherKind::Chebyshev {
                degree,
                lower_ratio,
            } => {
                if degree == 0 {
                    return Err(LibreSparseError::InvalidConfig(
                        "AmgSmootherKind::Chebyshev degree must be >= 1".to_string(),
                    ));
                }
                if !lower_ratio.is_finite() || lower_ratio <= 0.0 || lower_ratio >= 1.0 {
                    return Err(LibreSparseError::InvalidConfig(format!(
                        "AmgSmootherKind::Chebyshev lower_ratio must be in (0, 1), got {lower_ratio}"
                    )));
                }
            }
            AmgSmootherKind::L1Jacobi { damping } => {
                if !damping.is_finite() || damping <= 0.0 {
                    return Err(LibreSparseError::InvalidConfig(format!(
                        "AmgSmootherKind::L1Jacobi damping must be > 0, got {damping}"
                    )));
                }
            }
            AmgSmootherKind::MulticolorGs { omega } => {
                if !omega.is_finite() || omega <= 0.0 || omega >= 2.0 {
                    return Err(LibreSparseError::InvalidConfig(format!(
                        "AmgSmootherKind::MulticolorGs omega must be in (0, 2), got {omega}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Diagnostic summary of a constructed [`AmgPreconditioner`] hierarchy.
///
/// Useful for inspecting coarsening rates, memory overhead (grid and operator complexity), and
/// the coarsest-level direct solver backend.
#[derive(Debug, Clone)]
pub struct AmgHierarchyStats {
    /// Total number of levels in the hierarchy (finest = level `0`, coarsest = `num_levels - 1`).
    pub num_levels: usize,
    /// Matrix dimension `n_l` at each level `l = 0..num_levels`.
    pub level_dims: Vec<usize>,
    /// Nonzero count `nnz(A_l)` at each level `l = 0..num_levels`.
    pub level_nnz: Vec<usize>,
    /// Grid complexity `(∑_l n_l) / n_0` measuring total unknowns across all levels relative to
    /// the finest level (`1.0` for a single-level hierarchy).
    pub grid_complexity: f64,
    /// Operator complexity `(∑_l nnz(A_l)) / nnz(A_0)` measuring total matrix storage and
    /// approximate work per V-cycle relative to one fine-level SpMV.
    pub operator_complexity: f64,
    /// Direct solver backend selected for the coarsest level `num_levels - 1`.
    pub coarse_solver: CoarseSolverKind,
}

// ============================================================================
// GPU Kernels: Strength, MIS-2 Aggregation, PMIS, Prolongator & Dense Scatter
// ============================================================================

#[cube(launch_unchecked)]
fn u32_to_i32_amg_kernel(src: &Array<u32>, dst: &mut Array<i32>, len_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while i < len {
        dst[i] = src[i] as i32;
        i += stride;
    }
}

/// Count symmetric SA strong off-diagonal neighbors per row:
/// `A[i,j]^2 >= theta^2 * |A[i,i]| * |A[j,j]|` for `j != i`.
#[cube(launch_unchecked)]
fn sa_strength_count_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    diag: &Array<F>,
    counts: &mut Array<u32>,
    theta_sq: F,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while row < n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let di = F::abs(diag[row]);
        let mut cnt = 0u32;
        let mut p = start;
        while p < end {
            let col = col_ind[p] as usize;
            if col != row {
                let v = values[p];
                let dj = F::abs(diag[col]);
                if v * v >= theta_sq * di * dj && F::abs(v) > F::new(0.0) {
                    cnt += 1u32;
                }
            }
            p += 1;
        }
        counts[row] = cnt;
        row += stride;
    }
    if ABSOLUTE_POS == 0 {
        counts[n] = 0u32;
    }
}

/// Populate symmetric SA strong off-diagonal column indices.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn sa_strength_fill_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    diag: &Array<F>,
    s_row_ptr: &Array<i32>,
    s_col_ind: &mut Array<i32>,
    theta_sq: F,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while row < n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let di = F::abs(diag[row]);
        let mut out = s_row_ptr[row] as usize;
        let mut p = start;
        while p < end {
            let col = col_ind[p] as usize;
            if col != row {
                let v = values[p];
                let dj = F::abs(diag[col]);
                if v * v >= theta_sq * di * dj && F::abs(v) > F::new(0.0) {
                    s_col_ind[out] = col as i32;
                    out += 1;
                }
            }
            p += 1;
        }
        row += stride;
    }
}

/// Count Ruge–Stüben classical strong off-diagonal neighbors per row:
/// `-A[i,j] >= theta * max_{k != i}(-A[i,k])` (falling back to `|A[i,j]|` when no negative
/// off-diagonals exist).
#[cube(launch_unchecked)]
fn classical_strength_count_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    counts: &mut Array<u32>,
    theta: F,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let zero = F::new(0.0);

    while row < n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut max_neg = zero;
        let mut max_abs = zero;
        let mut p = start;
        while p < end {
            let col = col_ind[p] as usize;
            if col != row {
                let v = values[p];
                let neg = -v;
                if neg > max_neg {
                    max_neg = neg;
                }
                let av = F::abs(v);
                if av > max_abs {
                    max_abs = av;
                }
            }
            p += 1;
        }

        let mut cnt = 0u32;
        if max_neg > zero {
            let thresh = theta * max_neg;
            let mut q = start;
            while q < end {
                let col = col_ind[q] as usize;
                if col != row && (-values[q]) >= thresh {
                    cnt += 1u32;
                }
                q += 1;
            }
        } else if max_abs > zero {
            let thresh = theta * max_abs;
            let mut q = start;
            while q < end {
                let col = col_ind[q] as usize;
                if col != row && F::abs(values[q]) >= thresh {
                    cnt += 1u32;
                }
                q += 1;
            }
        }
        counts[row] = cnt;
        row += stride;
    }
    if ABSOLUTE_POS == 0 {
        counts[n] = 0u32;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn classical_strength_fill_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    s_row_ptr: &Array<i32>,
    s_col_ind: &mut Array<i32>,
    theta: F,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let zero = F::new(0.0);

    while row < n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut max_neg = zero;
        let mut max_abs = zero;
        let mut p = start;
        while p < end {
            let col = col_ind[p] as usize;
            if col != row {
                let v = values[p];
                let neg = -v;
                if neg > max_neg {
                    max_neg = neg;
                }
                let av = F::abs(v);
                if av > max_abs {
                    max_abs = av;
                }
            }
            p += 1;
        }

        let mut out = s_row_ptr[row] as usize;
        if max_neg > zero {
            let thresh = theta * max_neg;
            let mut q = start;
            while q < end {
                let col = col_ind[q] as usize;
                if col != row && (-values[q]) >= thresh {
                    s_col_ind[out] = col as i32;
                    out += 1;
                }
                q += 1;
            }
        } else if max_abs > zero {
            let thresh = theta * max_abs;
            let mut q = start;
            while q < end {
                let col = col_ind[q] as usize;
                if col != row && F::abs(values[q]) >= thresh {
                    s_col_ind[out] = col as i32;
                    out += 1;
                }
                q += 1;
            }
        }
        row += stride;
    }
}

/// Initialize Bell–Dalton–Olson MIS-2 packed `(state << 30) | (deg6 << 24) | hash24` keys.
/// Isolated vertices (`s_deg == 0`) start as `OUT` (`state = 0`) so they don't seed trivial
/// aggregates; connected vertices start as `UNDECIDED` (`state = 1`).
#[cube(launch_unchecked)]
fn mis2_init_keys_kernel(
    s_row_ptr: &Array<i32>,
    keys: &mut Array<u32>,
    ids: &mut Array<u32>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while i < n {
        let deg = (s_row_ptr[i + 1] - s_row_ptr[i]) as u32;
        let mut h = (i as u32) ^ 0x9e37_79b9u32;
        h ^= h >> 16u32;
        h *= 0x85eb_ca6bu32;
        h ^= h >> 13u32;
        h *= 0xc2b2_ae35u32;
        h ^= h >> 16u32;

        let mut deg_clamped = deg;
        if deg_clamped > 63u32 {
            deg_clamped = 63u32;
        }
        let mut state = 0u32;
        if deg > 0u32 {
            state = 1u32;
        }
        keys[i] = (state << 30u32) | (deg_clamped << 24u32) | (h & 0x00FF_FFFFu32);
        ids[i] = i as u32;
        i += stride;
    }
}

/// 1-hop max propagation over `{i} U N_S(i)` for `(key, id)` pairs (6 storage buffers).
#[cube(launch_unchecked)]
fn mis2_propagate_max_kernel(
    s_row_ptr: &Array<i32>,
    s_col_ind: &Array<i32>,
    key_in: &Array<u32>,
    id_in: &Array<u32>,
    key_out: &mut Array<u32>,
    id_out: &mut Array<u32>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while i < n {
        let mut best_k = key_in[i];
        let mut best_id = id_in[i];
        let start = s_row_ptr[i] as usize;
        let end = s_row_ptr[i + 1] as usize;
        let mut p = start;
        while p < end {
            let nb = s_col_ind[p] as usize;
            let nk = key_in[nb];
            let nid = id_in[nb];
            if nk > best_k || (nk == best_k && nid > best_id) {
                best_k = nk;
                best_id = nid;
            }
            p += 1;
        }
        key_out[i] = best_k;
        id_out[i] = best_id;
        i += stride;
    }
}

/// Update MIS-2 vertex states from 2-hop propagated maximum `(key2, id2)`.
#[cube(launch_unchecked)]
fn mis2_update_state_kernel(
    key_cur: &mut Array<u32>,
    key_2hop: &Array<u32>,
    id_2hop: &Array<u32>,
    remaining: &mut Array<Atomic<u32>>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while i < n {
        let k = key_cur[i];
        let state = k >> 30u32;
        if state == 1u32 {
            let low = k & 0x3FFF_FFFFu32;
            let state2 = key_2hop[i] >> 30u32;
            if id_2hop[i] == (i as u32) {
                // Local maximum across distance-2 neighborhood -> IN (state 2).
                key_cur[i] = (2u32 << 30u32) | low;
            } else if state2 == 2u32 {
                // Within distance 2 of an IN root -> OUT (state 0).
                key_cur[i] = low;
            } else {
                remaining[0].fetch_add(1u32);
            }
        }
        i += stride;
    }
}

/// Extract `is_root[i] = 1` if `state == 2` (`IN`), else `0`.
#[cube(launch_unchecked)]
fn extract_in_flags_kernel(keys: &Array<u32>, flags: &mut Array<u32>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let mut f = 0u32;
        if (keys[i] >> 30u32) == 2u32 {
            f = 1u32;
        }
        flags[i] = f;
        i += stride;
    }
    if ABSOLUTE_POS == 0 {
        flags[n] = 0u32;
    }
}

/// Initialize `agg_id[i] = scanned[i]` for `IN` roots, else `-1`.
#[cube(launch_unchecked)]
fn init_agg_ids_kernel(
    keys: &Array<u32>,
    scanned: &Array<u32>,
    agg_id: &mut Array<i32>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        if (keys[i] >> 30u32) == 2u32 {
            agg_id[i] = scanned[i] as i32;
        } else {
            agg_id[i] = -1i32;
        }
        i += stride;
    }
}

/// Double-buffered aggregate attachment pass: every unaggregated vertex joins its strongest
/// strongly-connected neighbor that already belongs to an aggregate (7 storage buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn agg_attach_strongest_kernel<F: Float>(
    a_row_ptr: &Array<i32>,
    a_col_ind: &Array<i32>,
    a_values: &Array<F>,
    s_row_ptr: &Array<i32>,
    s_col_ind: &Array<i32>,
    agg_in: &Array<i32>,
    agg_out: &mut Array<i32>,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while row < n {
        let cur = agg_in[row];
        if cur >= 0i32 {
            agg_out[row] = cur;
        } else {
            let ss = s_row_ptr[row] as usize;
            let se = s_row_ptr[row + 1] as usize;
            let as_ = a_row_ptr[row] as usize;
            let ae = a_row_ptr[row + 1] as usize;

            let mut best_agg = cur;
            let mut best_w = F::new(-1.0);
            let mut ps = ss;
            let mut pa = as_;
            while ps < se {
                let col = s_col_ind[ps];
                let cand = agg_in[col as usize];
                if cand >= 0i32 {
                    // Advance pa in sorted/unsorted A row to fetch |A[row, col]|.
                    let mut w = F::new(0.0);
                    let mut found = false;
                    while pa < ae && !found {
                        if a_col_ind[pa] == col {
                            w = F::abs(a_values[pa]);
                            found = true;
                        } else if a_col_ind[pa] < col {
                            pa += 1;
                        } else {
                            // Unsorted fallback scan.
                            let mut q = as_;
                            while q < ae {
                                if a_col_ind[q] == col {
                                    w = F::abs(a_values[q]);
                                    q = ae;
                                } else {
                                    q += 1;
                                }
                            }
                            found = true;
                        }
                    }
                    if w > best_w || (w == best_w && (best_agg < 0i32 || cand < best_agg)) {
                        best_w = w;
                        best_agg = cand;
                    }
                }
                ps += 1;
            }
            agg_out[row] = best_agg;
        }
        row += stride;
    }
}

/// Count tentative prolongator entries per row (`1` if `agg_id[i] >= 0`, else `0`).
#[cube(launch_unchecked)]
fn p0_count_kernel(agg_id: &Array<i32>, counts: &mut Array<u32>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let mut c = 0u32;
        if agg_id[i] >= 0i32 {
            c = 1u32;
        }
        counts[i] = c;
        i += stride;
    }
    if ABSOLUTE_POS == 0 {
        counts[n] = 0u32;
    }
}

/// Fill unnormalized tentative prolongator `P_0`: `col = agg_id[i]`, `val = B[i]`.
#[cube(launch_unchecked)]
fn p0_fill_unnorm_kernel<F: Float>(
    agg_id: &Array<i32>,
    b_vec: &Array<F>,
    p0_row_ptr: &Array<i32>,
    p0_col_ind: &mut Array<i32>,
    p0_values: &mut Array<F>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let agg = agg_id[i];
        if agg >= 0i32 {
            let pos = p0_row_ptr[i] as usize;
            p0_col_ind[pos] = agg;
            p0_values[pos] = b_vec[i];
        }
        i += stride;
    }
}

/// Deterministic per-aggregate L2 norm of `B` via `P_0^T` rows (zero float atomics!):
/// `b_coarse[k] = sqrt(sum_{i in A_k} val^2)`.
#[cube(launch_unchecked)]
fn aggregate_norms_kernel<F: Float>(
    p0t_row_ptr: &Array<i32>,
    p0t_values: &Array<F>,
    b_coarse: &mut Array<F>,
    num_aggs_u32: u32,
) {
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let num_aggs = num_aggs_u32 as usize;
    while k < num_aggs {
        let start = p0t_row_ptr[k] as usize;
        let end = p0t_row_ptr[k + 1] as usize;
        let mut sum = F::new(0.0);
        let mut p = start;
        while p < end {
            let v = p0t_values[p];
            sum += v * v;
            p += 1;
        }
        b_coarse[k] = F::sqrt(sum);
        k += stride;
    }
}

/// Normalize `P_0` columns in-place by `1 / b_coarse[col]`.
#[cube(launch_unchecked)]
fn p0_normalize_kernel<F: Float>(
    p0_col_ind: &Array<i32>,
    p0_values: &mut Array<F>,
    b_coarse: &Array<F>,
    nnz_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nnz = nnz_u32 as usize;
    let zero = F::new(0.0);
    while idx < nnz {
        let col = p0_col_ind[idx] as usize;
        let norm = b_coarse[col];
        if norm > zero {
            p0_values[idx] = p0_values[idx] / norm;
        } else {
            p0_values[idx] = zero;
        }
        idx += stride;
    }
}

/// Count filtered matrix `A_f` entries per row: `1` (diagonal) + strong off-diagonal degree.
#[cube(launch_unchecked)]
fn filtered_count_kernel(s_row_ptr: &Array<i32>, counts: &mut Array<u32>, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        counts[i] = 1u32 + (s_row_ptr[i + 1] - s_row_ptr[i]) as u32;
        i += stride;
    }
    if ABSOLUTE_POS == 0 {
        counts[n] = 0u32;
    }
}

/// Build sorted filtered matrix `A_f` (keeping strong off-diagonals `S[i]` and lumping weak
/// off-diagonals onto `diag[i]` to preserve `A_f B = A B`) plus `inv_d_f[i] = 1 / A_f[i,i]`.
/// Uses 8 storage buffers (`a_row_ptr, a_col_ind, a_values, s_row_ptr, af_row_ptr, af_col_ind,
/// af_values, inv_d_f`) by checking `A[i,j]^2 >= theta_sq * |d_i| * |d_j|` — wait, we can pass
/// `s_col_ind` instead of `diag`! Let's check:
/// 1. `a_row_ptr`, 2. `a_col_ind`, 3. `a_values`, 4. `b_vec`,
/// 5. `s_row_ptr`, 6. `s_col_ind`, 7. `af_row_ptr`, 8. `af_col_ind`?
/// That's 10 if we include `af_values` and `inv_d_f`. To stay strictly `<= 8` storage buffers:
/// - Pass A (`filtered_fill_cols_kernel`, 4 buffers): merge `s_col_ind` with `row` -> `af_col_ind`!
/// - Pass B (`filtered_fill_vals_kernel`, 8 buffers): scan `A[row]` against `af_col_ind[row]`
///   to write `af_values` and `inv_d_f`!
#[cube(launch_unchecked)]
fn filtered_fill_cols_kernel(
    s_row_ptr: &Array<i32>,
    s_col_ind: &Array<i32>,
    af_row_ptr: &Array<i32>,
    af_col_ind: &mut Array<i32>,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while row < n {
        let ss = s_row_ptr[row] as usize;
        let se = s_row_ptr[row + 1] as usize;
        let mut out = af_row_ptr[row] as usize;
        let row_i32 = row as i32;
        let mut diag_inserted = false;
        let mut p = ss;
        while p < se {
            let c = s_col_ind[p];
            if !diag_inserted && c > row_i32 {
                af_col_ind[out] = row_i32;
                out += 1;
                diag_inserted = true;
            }
            af_col_ind[out] = c;
            out += 1;
            p += 1;
        }
        if !diag_inserted {
            af_col_ind[out] = row_i32;
        }
        row += stride;
    }
}

/// Fill filtered matrix values `af_values` and `inv_d_f` (8 storage buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn filtered_fill_vals_kernel<F: Float>(
    a_row_ptr: &Array<i32>,
    a_col_ind: &Array<i32>,
    a_values: &Array<F>,
    b_vec: &Array<F>,
    af_row_ptr: &Array<i32>,
    af_col_ind: &Array<i32>,
    af_values: &mut Array<F>,
    inv_d_f: &mut Array<F>,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let zero = F::new(0.0);
    let one = F::new(1.0);
    let tenth = F::new(0.1);

    while row < n {
        let as_ = a_row_ptr[row] as usize;
        let ae = a_row_ptr[row + 1] as usize;
        let fs = af_row_ptr[row] as usize;
        let fe = af_row_ptr[row + 1] as usize;
        let row_i32 = row as i32;
        let bi = b_vec[row];

        // Zero initialize af_values[fs..fe].
        let mut pf = fs;
        let mut diag_pos = fs;
        while pf < fe {
            af_values[pf] = zero;
            if af_col_ind[pf] == row_i32 {
                diag_pos = pf;
            }
            pf += 1;
        }

        let mut a_diag = zero;
        let mut weak_lump = zero;
        let mut pa = as_;
        while pa < ae {
            let col = a_col_ind[pa];
            let val = a_values[pa];
            if col == row_i32 {
                a_diag += val;
            } else {
                // Binary search `col` in sorted `af_col_ind[fs..fe]`.
                let mut lo = fs;
                let mut hi = fe;
                let mut found_pos = fe;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let mc = af_col_ind[mid];
                    if mc == col {
                        found_pos = mid;
                        lo = hi;
                    } else if mc < col {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if found_pos < fe {
                    af_values[found_pos] = val;
                } else if bi != zero {
                    weak_lump += val * (b_vec[col as usize] / bi);
                }
            }
            pa += 1;
        }

        let mut d_eff = a_diag + weak_lump;
        if F::abs(d_eff) < tenth * F::abs(a_diag) || d_eff * a_diag <= zero {
            d_eff = a_diag;
        }
        af_values[diag_pos] = d_eff;
        if d_eff != zero {
            inv_d_f[row] = one / d_eff;
        } else {
            inv_d_f[row] = zero;
        }

        row += stride;
    }
}

/// Transform `A_f` in-place into Jacobi smoother matrix `M_s = I - omega * D_f^{-1} * A_f`.
#[cube(launch_unchecked)]
fn build_jacobi_smoother_matrix_kernel<F: Float + CubeElement>(
    af_row_ptr: &Array<i32>,
    af_col_ind: &Array<i32>,
    af_values: &mut Array<F>,
    inv_d_f: &Array<F>,
    omega: F,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let one = F::new(1.0);

    while row < n {
        let start = af_row_ptr[row] as usize;
        let end = af_row_ptr[row + 1] as usize;
        let inv_d = inv_d_f[row];
        let row_i32 = row as i32;
        let mut p = start;
        while p < end {
            if af_col_ind[p] == row_i32 {
                af_values[p] = one - omega * inv_d * af_values[p];
            } else {
                af_values[p] = -omega * inv_d * af_values[p];
            }
            p += 1;
        }
        row += stride;
    }
}

/// Initialize PMIS keys: `(state << 30) | (weight8 << 22) | hash22`.
/// Isolated vertices (`s_deg == 0 && w == 0`) start as `F` (`0`); others start `UNDECIDED` (`1`).
#[cube(launch_unchecked)]
fn pmis_init_keys_kernel(
    s_row_ptr: &Array<i32>,
    st_row_ptr: &Array<i32>,
    keys: &mut Array<u32>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let s_deg = (s_row_ptr[i + 1] - s_row_ptr[i]) as u32;
        let w = (st_row_ptr[i + 1] - st_row_ptr[i]) as u32;
        let mut w_clamped = w;
        if w_clamped > 255u32 {
            w_clamped = 255u32;
        }
        let mut h = (i as u32) ^ 0x9e37_79b9u32;
        h ^= h >> 16u32;
        h *= 0x85eb_ca6bu32;
        h ^= h >> 13u32;
        h *= 0xc2b2_ae35u32;
        h ^= h >> 16u32;

        let mut state = 0u32;
        if s_deg > 0u32 || w > 0u32 {
            state = 1u32;
        }
        keys[i] = (state << 30u32) | (w_clamped << 22u32) | (h & 0x003F_FFFFu32);
        i += stride;
    }
}

/// PMIS Step 1: every `UNDECIDED` vertex strictly beating all `UNDECIDED` neighbors in `S_sym`
/// becomes a `C`-point (`state = 2`). Double-buffered `keys_in` -> `keys_out`.
#[cube(launch_unchecked)]
fn pmis_mark_c_kernel(
    sym_row_ptr: &Array<i32>,
    sym_col_ind: &Array<i32>,
    keys_in: &Array<u32>,
    keys_out: &mut Array<u32>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while i < n {
        let ki = keys_in[i];
        let state = ki >> 30u32;
        if state != 1u32 {
            keys_out[i] = ki;
        } else {
            let start = sym_row_ptr[i] as usize;
            let end = sym_row_ptr[i + 1] as usize;
            let mut is_max = true;
            let mut p = start;
            while p < end {
                let nb = sym_col_ind[p] as usize;
                if nb != i {
                    let kj = keys_in[nb];
                    if (kj >> 30u32) == 1u32 && (kj > ki || (kj == ki && nb > i)) {
                        is_max = false;
                    }
                }
                p += 1;
            }
            if is_max {
                keys_out[i] = (2u32 << 30u32) | (ki & 0x3FFF_FFFFu32);
            } else {
                keys_out[i] = ki;
            }
        }
        i += stride;
    }
}

/// PMIS Step 2: every `UNDECIDED` vertex with a `C`-point in its strong dependency list `S[i]`
/// (or in `S_sym[i]` if it has no `S[i]` entries) becomes an `F`-point (`state = 0`).
#[cube(launch_unchecked)]
fn pmis_mark_f_kernel(
    s_row_ptr: &Array<i32>,
    s_col_ind: &Array<i32>,
    keys_in: &Array<u32>,
    keys_out: &mut Array<u32>,
    remaining: &mut Array<Atomic<u32>>,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while i < n {
        let ki = keys_in[i];
        let state = ki >> 30u32;
        if state != 1u32 {
            keys_out[i] = ki;
        } else {
            let start = s_row_ptr[i] as usize;
            let end = s_row_ptr[i + 1] as usize;
            let mut has_c = false;
            let mut p = start;
            while p < end {
                let nb = s_col_ind[p] as usize;
                if (keys_in[nb] >> 30u32) == 2u32 {
                    has_c = true;
                    p = end;
                } else {
                    p += 1;
                }
            }
            if has_c {
                keys_out[i] = ki & 0x3FFF_FFFFu32; // state = 0 (F)
            } else {
                keys_out[i] = ki;
                remaining[0].fetch_add(1u32);
            }
        }
        i += stride;
    }
}

/// Count classical direct interpolation entries per row (`1` for C-points, `|C_i|` for F-points).
#[cube(launch_unchecked)]
fn classical_p_count_kernel(
    s_row_ptr: &Array<i32>,
    s_col_ind: &Array<i32>,
    c_idx: &Array<i32>,
    counts: &mut Array<u32>,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while row < n {
        if c_idx[row] >= 0i32 {
            counts[row] = 1u32;
        } else {
            let ss = s_row_ptr[row] as usize;
            let se = s_row_ptr[row + 1] as usize;
            let mut cnt = 0u32;
            let mut p = ss;
            while p < se {
                let col = s_col_ind[p] as usize;
                if c_idx[col] >= 0i32 {
                    cnt += 1u32;
                }
                p += 1;
            }
            counts[row] = cnt;
        }
        row += stride;
    }
    if ABSOLUTE_POS == 0 {
        counts[n] = 0u32;
    }
}

/// Pass 1 of classical P fill (5 buffers): write sorted coarse column indices `p_col_ind`
/// (monotonic because `s_col_ind` is sorted and `c_idx` is strictly increasing!).
#[cube(launch_unchecked)]
fn classical_p_cols_kernel(
    s_row_ptr: &Array<i32>,
    s_col_ind: &Array<i32>,
    c_idx: &Array<i32>,
    p_row_ptr: &Array<i32>,
    p_col_ind: &mut Array<i32>,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    while row < n {
        let mut out = p_row_ptr[row] as usize;
        let ci = c_idx[row];
        if ci >= 0i32 {
            p_col_ind[out] = ci;
        } else {
            let ss = s_row_ptr[row] as usize;
            let se = s_row_ptr[row + 1] as usize;
            let mut p = ss;
            while p < se {
                let cc = c_idx[s_col_ind[p] as usize];
                if cc >= 0i32 {
                    p_col_ind[out] = cc;
                    out += 1;
                }
                p += 1;
            }
        }
        row += stride;
    }
}

/// Pass 2 of classical P fill (8 buffers): compute Ruge–Stüben direct interpolation weights
/// `p_values` for every row `i`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn classical_p_vals_kernel<F: Float>(
    a_row_ptr: &Array<i32>,
    a_col_ind: &Array<i32>,
    a_values: &Array<F>,
    s_row_ptr: &Array<i32>,
    s_col_ind: &Array<i32>,
    c_idx: &Array<i32>,
    p_row_ptr: &Array<i32>,
    p_values: &mut Array<F>,
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let zero = F::new(0.0);
    let one = F::new(1.0);

    while row < n {
        let ps_out = p_row_ptr[row] as usize;
        if c_idx[row] >= 0i32 {
            p_values[ps_out] = one;
        } else {
            let pe_out = p_row_ptr[row + 1] as usize;
            if pe_out > ps_out {
                let as_ = a_row_ptr[row] as usize;
                let ae = a_row_ptr[row + 1] as usize;
                let ss = s_row_ptr[row] as usize;
                let se = s_row_ptr[row + 1] as usize;
                let row_i32 = row as i32;

                let mut diag = zero;
                let mut sum_c_neg = zero;
                let mut sum_s_neg = zero;
                let mut sum_c_pos = zero;
                let mut sum_s_pos = zero;
                let mut sum_weak = zero;

                let mut pa = as_;
                while pa < ae {
                    let col = a_col_ind[pa];
                    let val = a_values[pa];
                    if col == row_i32 {
                        diag += val;
                    } else {
                        // Binary search `col` in sorted `s_col_ind[ss..se]`.
                        let mut lo = ss;
                        let mut hi = se;
                        let mut is_strong = false;
                        while lo < hi {
                            let mid = lo + (hi - lo) / 2;
                            let mc = s_col_ind[mid];
                            if mc == col {
                                is_strong = true;
                                lo = hi;
                            } else if mc < col {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        if is_strong {
                            let is_c = c_idx[col as usize] >= 0i32;
                            if val < zero {
                                sum_s_neg += val;
                                if is_c {
                                    sum_c_neg += val;
                                }
                            } else if val > zero {
                                sum_s_pos += val;
                                if is_c {
                                    sum_c_pos += val;
                                }
                            }
                        } else {
                            sum_weak += val;
                        }
                    }
                    pa += 1;
                }

                let mut alpha = zero;
                if sum_c_neg != zero {
                    alpha = sum_s_neg / sum_c_neg;
                }
                let mut beta = zero;
                let mut d_eff = diag + sum_weak;
                if sum_c_pos != zero {
                    beta = sum_s_pos / sum_c_pos;
                } else {
                    d_eff += sum_s_pos;
                }
                if F::abs(d_eff) < F::new(0.1) * F::abs(diag) {
                    d_eff = diag;
                }

                // Emit weights in the exact `s_col_ind` C-point order matching `classical_p_cols_kernel`.
                let mut out = ps_out;
                let mut ps = ss;
                while ps < se {
                    let col = s_col_ind[ps];
                    if c_idx[col as usize] >= 0i32 {
                        // Lookup A[row, col].
                        let mut val = zero;
                        let mut q = as_;
                        while q < ae {
                            if a_col_ind[q] == col {
                                val = a_values[q];
                                q = ae;
                            } else {
                                q += 1;
                            }
                        }
                        let mut w = zero;
                        if d_eff != zero {
                            if val < zero {
                                w = -alpha * val / d_eff;
                            } else if val > zero {
                                w = -beta * val / d_eff;
                            }
                        }
                        p_values[out] = w;
                        out += 1;
                    }
                    ps += 1;
                }
            }
        }
        row += stride;
    }
}

/// Scatter a small CSR matrix directly into a zero-initialized column-major `DenseMatrix`.
#[cube(launch_unchecked)]
fn csr_to_dense_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    values: &Array<F>,
    dense: &mut Array<F>,
    n_u32: u32,
    ld_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    while row < n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut p = start;
        while p < end {
            let col = col_ind[p] as usize;
            dense[row + col * ld] = values[p];
            p += 1;
        }
        row += stride;
    }
}

// ============================================================================
// Internal Level & Coarse Solver Structures
// ============================================================================

enum LevelSmoother<R: Runtime, F: Float> {
    Chebyshev(ChebyshevSmoother<R, F>),
    L1Jacobi(L1JacobiSmoother<R, F>),
    MulticolorGs(MulticolorGsSmoother<R, F>),
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LevelSmoother<R, F> {
    fn build(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        kind: AmgSmootherKind,
    ) -> Result<Self> {
        match kind {
            AmgSmootherKind::Chebyshev {
                degree,
                lower_ratio,
            } => {
                let cfg = ChebyshevConfig {
                    degree,
                    lower_ratio,
                    ..ChebyshevConfig::default()
                };
                Ok(Self::Chebyshev(ChebyshevSmoother::from_csr_for_amg(
                    client, a, cfg,
                )?))
            }
            AmgSmootherKind::L1Jacobi { damping } => Ok(Self::L1Jacobi(
                L1JacobiSmoother::from_csr_with_damping(client, a, damping)?,
            )),
            AmgSmootherKind::MulticolorGs { omega } => {
                let cfg = MulticolorGsConfig {
                    omega,
                    ..MulticolorGsConfig::default()
                };
                Ok(Self::MulticolorGs(MulticolorGsSmoother::from_csr_for_amg(
                    client, a, cfg,
                )?))
            }
        }
    }

    fn update_values(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        match self {
            Self::Chebyshev(s) => s.update_values(client, a),
            Self::L1Jacobi(s) => s.update_values(client, a),
            Self::MulticolorGs(s) => s.update_values(client, a),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn smooth(
        &self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        sweeps: usize,
        zero_initial: bool,
        direction: SweepDirection,
    ) -> Result<()> {
        match self {
            Self::Chebyshev(s) => s.smooth(client, a, b, x, sweeps, zero_initial, direction),
            Self::L1Jacobi(s) => s.smooth(client, a, b, x, sweeps, zero_initial, direction),
            Self::MulticolorGs(s) => s.smooth(client, a, b, x, sweeps, zero_initial, direction),
        }
    }
}

enum CoarseSolver<R: Runtime, F: Float + CubeElement> {
    DenseCholesky(DenseMatrix<R, F>),
    SparseCholesky(Box<Mutex<SparseCholesky<R, F>>>),
    DenseLu {
        factor: DenseMatrix<R, F>,
        pivots: LuPivots<R>,
    },
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> CoarseSolver<R, F> {
    fn kind(&self) -> CoarseSolverKind {
        match self {
            Self::DenseCholesky(_) => CoarseSolverKind::DenseCholesky,
            Self::SparseCholesky(_) => CoarseSolverKind::SparseCholesky,
            Self::DenseLu { .. } => CoarseSolverKind::DenseLu,
        }
    }

    fn build(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        dense_threshold: usize,
    ) -> Result<Self> {
        let n = a.nrows();
        if n == 0 {
            return Ok(Self::DenseCholesky(DenseMatrix::zeros(client, 0, 0)));
        }
        if n <= dense_threshold {
            let mut dense = csr_to_dense(client, a);
            let backup = dense.clone_device(client);
            if potrf(client, &mut dense).is_ok() {
                return Ok(Self::DenseCholesky(dense));
            }
            // Fallback to DenseLu if coarse operator is indefinite / near-singular.
            let mut lu_mat = backup;
            let pivots = getrf(client, &mut lu_mat)?;
            return Ok(Self::DenseLu {
                factor: lu_mat,
                pivots,
            });
        }

        // Larger coarse level: use SparseCholesky (AMD), falling back to DenseLu if non-SPD.
        let mut sp = SparseCholesky::analyze_csr(client, a, Ordering::Amd)?;
        if sp.factorize(client, a).is_ok() {
            Ok(Self::SparseCholesky(Box::new(Mutex::new(sp))))
        } else {
            let mut lu_mat = csr_to_dense(client, a);
            let pivots = getrf(client, &mut lu_mat)?;
            Ok(Self::DenseLu {
                factor: lu_mat,
                pivots,
            })
        }
    }

    fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        match self {
            Self::DenseCholesky(factor) => {
                x.copy_from(client, b)?;
                potrs_vec(client, factor, x)
            }
            Self::SparseCholesky(sp) => {
                let mut guard = sp.lock().map_err(|_| {
                    LibreSparseError::DeviceError("AMG coarse SparseCholesky lock poisoned".into())
                })?;
                guard.solve(client, b, x)
            }
            Self::DenseLu { factor, pivots } => {
                x.copy_from(client, b)?;
                getrs_vec(client, Transpose::NoTrans, factor, pivots, x)
            }
        }
    }
}

fn csr_to_dense<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
) -> DenseMatrix<R, F> {
    let n = a.nrows();
    let dense = DenseMatrix::<R, F>::zeros(client, n, n);
    if n > 0 && a.nnz() > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            csr_to_dense_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                dense.as_array_arg(),
                n as u32,
                dense.ld() as u32,
            );
        }
    }
    dense
}

fn read_u32_at<R: Runtime>(client: &ComputeClient<R>, buf: &Handle, idx: usize) -> Result<u32> {
    let bytes = client
        .read_one(buf.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let slice = u32::from_bytes(&bytes);
    slice.get(idx).copied().ok_or_else(|| {
        LibreSparseError::DeviceError(format!(
            "short u32 read at index {idx} (len {})",
            slice.len()
        ))
    })
}

/// Strength graph `S` stored as 0-based CSR indices (off-diagonals only).
struct StrengthGraph {
    row_ptr: Handle,
    col_ind: Handle,
    nnz: usize,
}

fn build_strength_graph<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    method: AmgMethod,
    theta: f64,
) -> Result<StrengthGraph> {
    let n = a.nrows();
    let counts = client.empty((n + 1) * size_of::<u32>());
    let (cc, cd) = launch_config_1d(n);

    match method {
        AmgMethod::SmoothedAggregation => {
            let diag = a.extract_diagonal(client)?;
            let theta_sq = f64_to_f::<F>(theta * theta);
            unsafe {
                sa_strength_count_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    diag.as_array_arg(),
                    ArrayArg::from_raw_parts(counts.clone(), n + 1),
                    theta_sq,
                    n as u32,
                );
            }
            let scanned = client.empty((n + 1) * size_of::<u32>());
            exclusive_scan_u32(client, &counts, &scanned, n + 1);
            let s_nnz = read_u32_at(client, &scanned, n)? as usize;

            let s_row_ptr = client.empty((n + 1) * size_of::<i32>());
            let (cc1, cd1) = launch_config_1d(n + 1);
            unsafe {
                u32_to_i32_amg_kernel::launch_unchecked::<R>(
                    client,
                    cc1,
                    cd1,
                    ArrayArg::from_raw_parts(scanned, n + 1),
                    ArrayArg::from_raw_parts(s_row_ptr.clone(), n + 1),
                    (n + 1) as u32,
                );
            }
            let s_col_ind = client.empty(s_nnz.max(1) * size_of::<i32>());
            if s_nnz > 0 {
                unsafe {
                    sa_strength_fill_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        diag.as_array_arg(),
                        ArrayArg::from_raw_parts(s_row_ptr.clone(), n + 1),
                        ArrayArg::from_raw_parts(s_col_ind.clone(), s_nnz),
                        theta_sq,
                        n as u32,
                    );
                }
            }
            Ok(StrengthGraph {
                row_ptr: s_row_ptr,
                col_ind: s_col_ind,
                nnz: s_nnz,
            })
        }
        AmgMethod::Classical => {
            let theta_f = f64_to_f::<F>(theta);
            unsafe {
                classical_strength_count_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.values_arg(),
                    ArrayArg::from_raw_parts(counts.clone(), n + 1),
                    theta_f,
                    n as u32,
                );
            }
            let scanned = client.empty((n + 1) * size_of::<u32>());
            exclusive_scan_u32(client, &counts, &scanned, n + 1);
            let s_nnz = read_u32_at(client, &scanned, n)? as usize;

            let s_row_ptr = client.empty((n + 1) * size_of::<i32>());
            let (cc1, cd1) = launch_config_1d(n + 1);
            unsafe {
                u32_to_i32_amg_kernel::launch_unchecked::<R>(
                    client,
                    cc1,
                    cd1,
                    ArrayArg::from_raw_parts(scanned, n + 1),
                    ArrayArg::from_raw_parts(s_row_ptr.clone(), n + 1),
                    (n + 1) as u32,
                );
            }
            let s_col_ind = client.empty(s_nnz.max(1) * size_of::<i32>());
            if s_nnz > 0 {
                unsafe {
                    classical_strength_fill_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.values_arg(),
                        ArrayArg::from_raw_parts(s_row_ptr.clone(), n + 1),
                        ArrayArg::from_raw_parts(s_col_ind.clone(), s_nnz),
                        theta_f,
                        n as u32,
                    );
                }
            }
            Ok(StrengthGraph {
                row_ptr: s_row_ptr,
                col_ind: s_col_ind,
                nnz: s_nnz,
            })
        }
    }
}

type SaProlongator<R, F> = (CsrMatrix<R, F>, DeviceVec<R, F>);

/// Build SA-AMG prolongator `P` and next-level near-nullspace vector `B_coarse` on GPU via
/// Bell–Dalton–Olson MIS-2 parallel aggregation + optional Jacobi prolongator smoothing.
fn build_sa_prolongator<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    s: &StrengthGraph,
    b_fine: &DeviceVec<R, F>,
    smooth_prolongator: bool,
) -> Result<Option<SaProlongator<R, F>>> {
    let n = a.nrows();
    if s.nnz == 0 {
        return Ok(None);
    }
    let (cc, cd) = launch_config_1d(n);

    // 1. GPU MIS-2 parallel aggregation.
    let key0 = client.empty(n * size_of::<u32>());
    let id0 = client.empty(n * size_of::<u32>());
    let key1 = client.empty(n * size_of::<u32>());
    let id1 = client.empty(n * size_of::<u32>());
    let key2 = client.empty(n * size_of::<u32>());
    let id2 = client.empty(n * size_of::<u32>());

    unsafe {
        mis2_init_keys_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(s.row_ptr.clone(), n + 1),
            ArrayArg::from_raw_parts(key0.clone(), n),
            ArrayArg::from_raw_parts(id0.clone(), n),
            n as u32,
        );
    }

    for _ in 0..64 {
        let rem_buf = client.create_from_slice(u32::as_bytes(&[0u32]));
        unsafe {
            // Hop 1: key0 -> key1
            mis2_propagate_max_kernel::launch_unchecked::<R>(
                client,
                cc.clone(),
                cd,
                ArrayArg::from_raw_parts(s.row_ptr.clone(), n + 1),
                ArrayArg::from_raw_parts(s.col_ind.clone(), s.nnz.max(1)),
                ArrayArg::from_raw_parts(key0.clone(), n),
                ArrayArg::from_raw_parts(id0.clone(), n),
                ArrayArg::from_raw_parts(key1.clone(), n),
                ArrayArg::from_raw_parts(id1.clone(), n),
                n as u32,
            );
            // Hop 2: key1 -> key2
            mis2_propagate_max_kernel::launch_unchecked::<R>(
                client,
                cc.clone(),
                cd,
                ArrayArg::from_raw_parts(s.row_ptr.clone(), n + 1),
                ArrayArg::from_raw_parts(s.col_ind.clone(), s.nnz.max(1)),
                ArrayArg::from_raw_parts(key1.clone(), n),
                ArrayArg::from_raw_parts(id1.clone(), n),
                ArrayArg::from_raw_parts(key2.clone(), n),
                ArrayArg::from_raw_parts(id2.clone(), n),
                n as u32,
            );
            // State update
            mis2_update_state_kernel::launch_unchecked::<R>(
                client,
                cc.clone(),
                cd,
                ArrayArg::from_raw_parts(key0.clone(), n),
                ArrayArg::from_raw_parts(key2.clone(), n),
                ArrayArg::from_raw_parts(id2.clone(), n),
                ArrayArg::from_raw_parts(rem_buf.clone(), 1),
                n as u32,
            );
        }
        let rem = read_u32_at(client, &rem_buf, 0)?;
        if rem == 0 {
            break;
        }
    }

    // 2. Number MIS-2 roots via exclusive scan.
    let flags = client.empty((n + 1) * size_of::<u32>());
    let scanned = client.empty((n + 1) * size_of::<u32>());
    unsafe {
        extract_in_flags_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(key0.clone(), n),
            ArrayArg::from_raw_parts(flags.clone(), n + 1),
            n as u32,
        );
    }
    exclusive_scan_u32(client, &flags, &scanned, n + 1);
    let num_aggs = read_u32_at(client, &scanned, n)? as usize;
    if num_aggs == 0 || num_aggs >= n {
        return Ok(None);
    }

    // 3. Assign roots & attach distance-1 and distance-2 strong neighbors (3 passes).
    let mut agg_a = client.empty(n * size_of::<i32>());
    let mut agg_b = client.empty(n * size_of::<i32>());
    unsafe {
        init_agg_ids_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(key0, n),
            ArrayArg::from_raw_parts(scanned, n + 1),
            ArrayArg::from_raw_parts(agg_a.clone(), n),
            n as u32,
        );
    }
    for _ in 0..3 {
        unsafe {
            agg_attach_strongest_kernel::launch_unchecked::<F, R>(
                client,
                cc.clone(),
                cd,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                ArrayArg::from_raw_parts(s.row_ptr.clone(), n + 1),
                ArrayArg::from_raw_parts(s.col_ind.clone(), s.nnz.max(1)),
                ArrayArg::from_raw_parts(agg_a.clone(), n),
                ArrayArg::from_raw_parts(agg_b.clone(), n),
                n as u32,
            );
        }
        core::mem::swap(&mut agg_a, &mut agg_b);
    }

    // 4. Construct tentative prolongator P_0 and orthonormalize columns against near-nullspace B.
    let p0_counts = client.empty((n + 1) * size_of::<u32>());
    let p0_scanned = client.empty((n + 1) * size_of::<u32>());
    unsafe {
        p0_count_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(agg_a.clone(), n),
            ArrayArg::from_raw_parts(p0_counts.clone(), n + 1),
            n as u32,
        );
    }
    exclusive_scan_u32(client, &p0_counts, &p0_scanned, n + 1);
    let p0_nnz = read_u32_at(client, &p0_scanned, n)? as usize;
    if p0_nnz == 0 {
        return Ok(None);
    }

    let p0_row_ptr = client.empty((n + 1) * size_of::<i32>());
    let (cc1, cd1) = launch_config_1d(n + 1);
    unsafe {
        u32_to_i32_amg_kernel::launch_unchecked::<R>(
            client,
            cc1,
            cd1,
            ArrayArg::from_raw_parts(p0_scanned, n + 1),
            ArrayArg::from_raw_parts(p0_row_ptr.clone(), n + 1),
            (n + 1) as u32,
        );
    }
    let p0_col_ind = client.empty(p0_nnz * size_of::<i32>());
    let p0_values = client.empty(p0_nnz * size_of::<F>());
    unsafe {
        p0_fill_unnorm_kernel::launch_unchecked::<F, R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(agg_a, n),
            b_fine.as_array_arg(),
            ArrayArg::from_raw_parts(p0_row_ptr.clone(), n + 1),
            ArrayArg::from_raw_parts(p0_col_ind.clone(), p0_nnz),
            ArrayArg::from_raw_parts(p0_values.clone(), p0_nnz),
            n as u32,
        );
    }
    let p0 = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        n, num_aggs, p0_nnz, p0_row_ptr, p0_col_ind, p0_values,
    );

    // Compute exact deterministic aggregate norms via P_0^T (zero float atomics).
    let p0_t = csr_transpose(client, &p0)?;
    let b_coarse = DeviceVec::<R, F>::uninit(client, num_aggs);
    let (cc_a, cd_a) = launch_config_1d(num_aggs);
    unsafe {
        aggregate_norms_kernel::launch_unchecked::<F, R>(
            client,
            cc_a,
            cd_a,
            p0_t.row_ptr_arg(),
            p0_t.values_arg(),
            b_coarse.as_array_arg(),
            num_aggs as u32,
        );
    }
    let (cc_p0, cd_p0) = launch_config_1d(p0_nnz);
    unsafe {
        p0_normalize_kernel::launch_unchecked::<F, R>(
            client,
            cc_p0,
            cd_p0,
            p0.col_ind_arg(),
            p0.values_arg(),
            b_coarse.as_array_arg(),
            p0_nnz as u32,
        );
    }

    if !smooth_prolongator {
        return Ok(Some((p0, b_coarse)));
    }

    // 5. Jacobi prolongator smoothing: P = (I - omega * D_f^{-1} * A_f) * P_0.
    let af_counts = client.empty((n + 1) * size_of::<u32>());
    let af_scanned = client.empty((n + 1) * size_of::<u32>());
    unsafe {
        filtered_count_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(s.row_ptr.clone(), n + 1),
            ArrayArg::from_raw_parts(af_counts.clone(), n + 1),
            n as u32,
        );
    }
    exclusive_scan_u32(client, &af_counts, &af_scanned, n + 1);
    let af_nnz = read_u32_at(client, &af_scanned, n)? as usize;

    let af_row_ptr = client.empty((n + 1) * size_of::<i32>());
    let (cc1, cd1) = launch_config_1d(n + 1);
    unsafe {
        u32_to_i32_amg_kernel::launch_unchecked::<R>(
            client,
            cc1,
            cd1,
            ArrayArg::from_raw_parts(af_scanned, n + 1),
            ArrayArg::from_raw_parts(af_row_ptr.clone(), n + 1),
            (n + 1) as u32,
        );
    }
    let af_col_ind = client.empty(af_nnz.max(1) * size_of::<i32>());
    let af_values = client.empty(af_nnz.max(1) * size_of::<F>());
    let inv_d_f = DeviceVec::<R, F>::uninit(client, n);

    unsafe {
        filtered_fill_cols_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(s.row_ptr.clone(), n + 1),
            ArrayArg::from_raw_parts(s.col_ind.clone(), s.nnz.max(1)),
            ArrayArg::from_raw_parts(af_row_ptr.clone(), n + 1),
            ArrayArg::from_raw_parts(af_col_ind.clone(), af_nnz.max(1)),
            n as u32,
        );
        filtered_fill_vals_kernel::launch_unchecked::<F, R>(
            client,
            cc.clone(),
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            b_fine.as_array_arg(),
            ArrayArg::from_raw_parts(af_row_ptr.clone(), n + 1),
            ArrayArg::from_raw_parts(af_col_ind.clone(), af_nnz.max(1)),
            ArrayArg::from_raw_parts(af_values.clone(), af_nnz.max(1)),
            inv_d_f.as_array_arg(),
            n as u32,
        );
    }

    let a_f = CsrMatrix::<R, F>::from_raw_parts_unchecked(
        n, n, af_nnz, af_row_ptr, af_col_ind, af_values,
    );
    let lam_max = estimate_spectral_radius(client, &a_f, &inv_d_f, 10)?;
    let omega = (4.0 / (3.0 * lam_max.max(0.5))).clamp(0.1, 1.0);

    unsafe {
        build_jacobi_smoother_matrix_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a_f.row_ptr_arg(),
            a_f.col_ind_arg(),
            a_f.values_arg(),
            inv_d_f.as_array_arg(),
            f64_to_f::<F>(omega),
            n as u32,
        );
    }

    let p = csr_spgemm(client, &a_f, &p0)?;
    Ok(Some((p, b_coarse)))
}

/// Build Classical Ruge–Stüben PMIS prolongator `P` on GPU.
fn build_classical_prolongator<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    s: &StrengthGraph,
) -> Result<Option<CsrMatrix<R, F>>> {
    let n = a.nrows();
    if s.nnz == 0 {
        return Ok(None);
    }
    let (cc, cd) = launch_config_1d(n);

    // Transpose S on GPU to obtain strong-transpose weights `w[i] = |S^T[i]|` and symmetrized S_sym.
    let dummy_s_vals = client.create_from_slice(f32::as_bytes(&vec![1.0f32; s.nnz.max(1)]));
    let s_csr = CsrMatrix::<R, f32>::from_raw_parts_unchecked(
        n,
        n,
        s.nnz,
        s.row_ptr.clone(),
        s.col_ind.clone(),
        dummy_s_vals,
    );
    let st_plan = CsrTransposePlan::analyze(client, &s_csr)?;
    let st_csr = st_plan.transpose(client, &s_csr)?;
    let sym_csr = csr_geam(client, 1.0f32, &s_csr, 1.0f32, &st_csr)?;

    let keys_a = client.empty(n * size_of::<u32>());
    let keys_b = client.empty(n * size_of::<u32>());
    unsafe {
        pmis_init_keys_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            s_csr.row_ptr_arg(),
            st_csr.row_ptr_arg(),
            ArrayArg::from_raw_parts(keys_a.clone(), n),
            n as u32,
        );
    }

    for _ in 0..64 {
        let rem_buf = client.create_from_slice(u32::as_bytes(&[0u32]));
        unsafe {
            pmis_mark_c_kernel::launch_unchecked::<R>(
                client,
                cc.clone(),
                cd,
                sym_csr.row_ptr_arg(),
                sym_csr.col_ind_arg(),
                ArrayArg::from_raw_parts(keys_a.clone(), n),
                ArrayArg::from_raw_parts(keys_b.clone(), n),
                n as u32,
            );
            pmis_mark_f_kernel::launch_unchecked::<R>(
                client,
                cc.clone(),
                cd,
                s_csr.row_ptr_arg(),
                s_csr.col_ind_arg(),
                ArrayArg::from_raw_parts(keys_b.clone(), n),
                ArrayArg::from_raw_parts(keys_a.clone(), n),
                ArrayArg::from_raw_parts(rem_buf.clone(), 1),
                n as u32,
            );
        }
        let rem = read_u32_at(client, &rem_buf, 0)?;
        if rem == 0 {
            break;
        }
    }

    // Number C-points via exclusive scan.
    let flags = client.empty((n + 1) * size_of::<u32>());
    let scanned = client.empty((n + 1) * size_of::<u32>());
    unsafe {
        extract_in_flags_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(keys_a.clone(), n),
            ArrayArg::from_raw_parts(flags.clone(), n + 1),
            n as u32,
        );
    }
    exclusive_scan_u32(client, &flags, &scanned, n + 1);
    let n_c = read_u32_at(client, &scanned, n)? as usize;
    if n_c == 0 || n_c >= n {
        return Ok(None);
    }

    let c_idx = client.empty(n * size_of::<i32>());
    unsafe {
        init_agg_ids_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            ArrayArg::from_raw_parts(keys_a, n),
            ArrayArg::from_raw_parts(scanned, n + 1),
            ArrayArg::from_raw_parts(c_idx.clone(), n),
            n as u32,
        );
    }

    // Build classical direct interpolation P.
    let p_counts = client.empty((n + 1) * size_of::<u32>());
    let p_scanned = client.empty((n + 1) * size_of::<u32>());
    unsafe {
        classical_p_count_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            s_csr.row_ptr_arg(),
            s_csr.col_ind_arg(),
            ArrayArg::from_raw_parts(c_idx.clone(), n),
            ArrayArg::from_raw_parts(p_counts.clone(), n + 1),
            n as u32,
        );
    }
    exclusive_scan_u32(client, &p_counts, &p_scanned, n + 1);
    let p_nnz = read_u32_at(client, &p_scanned, n)? as usize;
    if p_nnz == 0 {
        return Ok(None);
    }

    let p_row_ptr = client.empty((n + 1) * size_of::<i32>());
    let (cc1, cd1) = launch_config_1d(n + 1);
    unsafe {
        u32_to_i32_amg_kernel::launch_unchecked::<R>(
            client,
            cc1,
            cd1,
            ArrayArg::from_raw_parts(p_scanned, n + 1),
            ArrayArg::from_raw_parts(p_row_ptr.clone(), n + 1),
            (n + 1) as u32,
        );
    }
    let p_col_ind = client.empty(p_nnz * size_of::<i32>());
    let p_values = client.empty(p_nnz * size_of::<F>());

    unsafe {
        classical_p_cols_kernel::launch_unchecked::<R>(
            client,
            cc.clone(),
            cd,
            s_csr.row_ptr_arg(),
            s_csr.col_ind_arg(),
            ArrayArg::from_raw_parts(c_idx.clone(), n),
            ArrayArg::from_raw_parts(p_row_ptr.clone(), n + 1),
            ArrayArg::from_raw_parts(p_col_ind.clone(), p_nnz),
            n as u32,
        );
        classical_p_vals_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            s_csr.row_ptr_arg(),
            s_csr.col_ind_arg(),
            ArrayArg::from_raw_parts(c_idx, n),
            ArrayArg::from_raw_parts(p_row_ptr.clone(), n + 1),
            ArrayArg::from_raw_parts(p_values.clone(), p_nnz),
            n as u32,
        );
    }

    Ok(Some(CsrMatrix::from_raw_parts_unchecked(
        n, n_c, p_nnz, p_row_ptr, p_col_ind, p_values,
    )))
}

struct AmgLevel<R: Runtime, F: Float> {
    a: CsrMatrix<R, F>,
    p: CsrMatrix<R, F>,
    r: CsrMatrix<R, F>,
    ap_plan: CsrSpgemmPlan<R>,
    rap_plan: CsrSpgemmPlan<R>,
    ap_buf: CsrMatrix<R, F>,
    smoother: LevelSmoother<R, F>,
    // Pre-allocated zero-allocation cycle workspace handles:
    res: Handle,
    coarse_rhs: Handle,
    coarse_x: Handle,
    // Extra W/K-cycle coarse buffers (allocated once when W or K cycle is configured):
    coarse_aux1: Handle,
    coarse_aux2: Handle,
    coarse_aux3: Handle,
    coarse_aux4: Handle,
    coarse_aux5: Handle,
}

// ============================================================================
// AmgPreconditioner Public API
// ============================================================================

/// Portable GPU Algebraic Multigrid (`AMG`) preconditioner implementing [`Preconditioner`].
///
/// Builds a multilevel hierarchy `A_0, A_1, ..., A_{L-1}` directly on the GPU using either
/// **Smoothed Aggregation** ([`AmgMethod::SmoothedAggregation`]) or **Classical Ruge–Stüben PMIS**
/// ([`AmgMethod::Classical`]), with Galerkin coarse operators `A_{l+1} = P_lᵀ A_l P_l`,
/// GPU-native smoothers (Chebyshev, ℓ₁-Jacobi, or multicolored Gauss-Seidel/SOR), and exact GPU
/// coarse solves (`DenseCholesky`, `SparseCholesky`, or `DenseLu` fallback).
///
/// # Solver Pairing
///
/// - With [`AmgCycle::V`] or [`AmgCycle::W`] and `pre_sweeps == post_sweeps` on an SPD matrix `A`,
///   the preconditioner is linear and strictly SPD — pair with [`pcg_solve`](crate::pcg_solve).
/// - With [`AmgCycle::K`] (Notay's nonlinear Krylov K-cycle), the operator varies across outer
///   iterations — pair with flexible Krylov solvers [`fcg_solve`](crate::fcg_solve) or
///   [`fgmres_solve`](crate::fgmres_solve).
/// - Also usable as a right preconditioner in [`gmres_solve`](crate::gmres_solve) for symmetric or
///   mildly nonsymmetric elliptic systems.
///
/// All level residual and coarse-grid work vectors are pre-allocated during setup so
/// [`Preconditioner::apply`] performs **zero GPU memory allocations**.
///
/// # References
///
/// - P. Vaněk, J. Mandel, and M. Brezina, "Algebraic Multigrid by Smoothed Aggregation for Second
///   and Fourth Order Elliptic Problems," *Computing*, 56(3):179–196, 1996.
/// - N. Bell, S. Dalton, and L. N. Olson, "Exposing Fine-Grained Parallelism in Algebraic Multigrid
///   Methods," *SIAM Journal on Scientific Computing*, 34(4):C123–C152, 2012.
/// - J. W. Ruge and K. Stüben, "Algebraic Multigrid," in *Multigrid Methods*, SIAM, 1987.
/// - H. De Sterck, U. M. Yang, and J. J. Heys, "Reducing Complexity in Parallel Algebraic
///   Multigrid Preconditioners," *SIAM Journal on Matrix Analysis and Applications*,
///   27(4):1019–1039, 2006.
/// - Y. Notay and P. S. Vassilevski, "Recursive Krylov-Based Multigrid Cycles," *Numerical Linear
///   Algebra with Applications*, 15(5):473–487, 2008.
pub struct AmgPreconditioner<R: Runtime, F: Float + CubeElement> {
    n: usize,
    config: AmgConfig,
    levels: Vec<AmgLevel<R, F>>,
    coarse_a: CsrMatrix<R, F>,
    coarse_solver: CoarseSolver<R, F>,
    stats: AmgHierarchyStats,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> AmgPreconditioner<R, F> {
    /// Constructs an AMG preconditioner using the default Smoothed Aggregation configuration
    /// ([`AmgConfig::smoothed_aggregation`]).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to build the hierarchy on GPU.
    /// - `a`: Square `n × n` sparse system matrix in CSR format (typically SPD).
    ///
    /// # Returns
    ///
    /// A fully constructed [`AmgPreconditioner`] ready for [`Preconditioner::apply`].
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] or factorization errors from the coarsest-level direct
    ///   solver if GPU setup or coarse factorization fails.
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        Self::from_csr_with_config(client, a, AmgConfig::default())
    }

    /// Constructs an AMG preconditioner with a custom [`AmgConfig`].
    ///
    /// Repeatedly computes the strength-of-connection graph, builds the prolongator `P_l` (via
    /// GPU MIS-2 Smoothed Aggregation with near-nullspace tracking or GPU PMIS Classical
    /// Ruge–Stüben), forms the Galerkin coarse matrix `A_{l+1} = P_lᵀ A_l P_l` with reusable
    /// [`CsrSpgemmPlan`]s, and constructs the level smoother until `max_levels` is reached,
    /// `n_l <= max_coarse_size`, or coarsening stalls (`n_{l+1} > 0.85 * n_l`). The coarsest
    /// operator is then factored directly on the GPU.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU setup kernels and allocate hierarchy
    ///   storage.
    /// - `a`: Square `n × n` sparse system matrix in CSR format.
    /// - `config`: AMG hierarchy, cycle, smoother, and coarse-solver configuration.
    ///
    /// # Returns
    ///
    /// A constructed [`AmgPreconditioner`] with pre-allocated zero-allocation cycle workspaces.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config` has an invalid `strength_threshold`
    ///   (outside `[0, 1)`), `max_levels == 0`, `max_coarse_size == 0`, or invalid smoother
    ///   parameters.
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] or coarse-level factorization errors (e.g.,
    ///   [`LibreSparseError::NumericalBreakdown`]) if GPU kernels or coarse direct factorization
    ///   fail.
    pub fn from_csr_with_config(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        config: AmgConfig,
    ) -> Result<Self> {
        config.validate()?;
        let n0 = a.nrows();
        if a.ncols() != n0 {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AmgPreconditioner::from_csr (matrix must be square)",
                expected: n0,
                actual: a.ncols(),
            });
        }

        // Shallow handle clone of fine matrix A_0.
        let mut cur_a = CsrMatrix::<R, F>::from_raw_parts_unchecked(
            a.nrows(),
            a.ncols(),
            a.nnz(),
            a.row_ptr_handle().clone(),
            a.col_ind_handle().clone(),
            a.values_handle().clone(),
        );
        let mut cur_b = DeviceVec::<R, F>::fill(client, n0, F::new(1.0));

        let mut levels = Vec::new();
        let mut level_dims = vec![n0];
        let mut level_nnz = vec![a.nnz()];

        let need_wk = config.cycle != AmgCycle::V;

        while levels.len() + 1 < config.max_levels && cur_a.nrows() > config.max_coarse_size {
            let n = cur_a.nrows();
            let s = build_strength_graph(client, &cur_a, config.method, config.strength_threshold)?;

            let prolong_opt = match config.method {
                AmgMethod::SmoothedAggregation => {
                    build_sa_prolongator(client, &cur_a, &s, &cur_b, config.smooth_prolongator)?
                }
                AmgMethod::Classical => build_classical_prolongator(client, &cur_a, &s)?.map(|p| {
                    let nc = p.ncols();
                    (p, DeviceVec::<R, F>::fill(client, nc, F::new(1.0)))
                }),
            };

            let Some((p, next_b)) = prolong_opt else {
                break;
            };
            let nc = p.ncols();
            // Stop coarsening if coarsening stalled (too few DOFs eliminated).
            if nc == 0 || (nc as f64) > 0.85 * (n as f64) {
                break;
            }

            // Galerkin triple product on GPU: R = P^T, AP = A * P, A_c = R * AP.
            let r = csr_transpose(client, &p)?;
            let ap_plan = CsrSpgemmPlan::analyze(client, &cur_a, &p)?;
            let ap_buf = ap_plan.compute(client, &cur_a, &p)?;
            let rap_plan = CsrSpgemmPlan::analyze(client, &r, &ap_buf)?;
            let next_a = rap_plan.compute(client, &r, &ap_buf)?;

            let smoother = LevelSmoother::build(client, &cur_a, config.smoother)?;

            let res = client.empty(n.max(1) * size_of::<F>());
            let coarse_rhs = client.empty(nc.max(1) * size_of::<F>());
            let coarse_x = client.empty(nc.max(1) * size_of::<F>());
            let aux_size = if need_wk {
                nc.max(1) * size_of::<F>()
            } else {
                size_of::<F>()
            };
            let coarse_aux1 = client.empty(aux_size);
            let coarse_aux2 = client.empty(aux_size);
            let coarse_aux3 = client.empty(aux_size);
            let coarse_aux4 = client.empty(aux_size);
            let coarse_aux5 = client.empty(aux_size);

            levels.push(AmgLevel {
                a: cur_a,
                p,
                r,
                ap_plan,
                rap_plan,
                ap_buf,
                smoother,
                res,
                coarse_rhs,
                coarse_x,
                coarse_aux1,
                coarse_aux2,
                coarse_aux3,
                coarse_aux4,
                coarse_aux5,
            });

            level_dims.push(nc);
            level_nnz.push(next_a.nnz());
            cur_a = next_a;
            cur_b = next_b;
        }

        let coarse_solver = CoarseSolver::build(client, &cur_a, config.dense_coarse_threshold)?;

        let total_dims: usize = level_dims.iter().sum();
        let total_nnz: usize = level_nnz.iter().sum();
        let grid_complexity = if n0 > 0 {
            total_dims as f64 / n0 as f64
        } else {
            1.0
        };
        let operator_complexity = if a.nnz() > 0 {
            total_nnz as f64 / a.nnz() as f64
        } else {
            1.0
        };

        let stats = AmgHierarchyStats {
            num_levels: level_dims.len(),
            level_dims,
            level_nnz,
            grid_complexity,
            operator_complexity,
            coarse_solver: coarse_solver.kind(),
        };

        Ok(Self {
            n: n0,
            config,
            levels,
            coarse_a: cur_a,
            coarse_solver,
            stats,
        })
    }

    /// Recomputes Galerkin coarse operators `A_{l+1} = P_lᵀ A_l P_l`, level smoothers, and the
    /// coarsest direct factorization when fine-level matrix values change with a fixed sparsity
    /// pattern.
    ///
    /// Reuses the existing prolongators `P_l`, restrictions `R_l = P_lᵀ`, and symbolic
    /// [`CsrSpgemmPlan`]s across all levels, avoiding the cost of rebuilding aggregates or
    /// sparsity patterns during nonlinear/time-stepping solves.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to run value-update kernels and coarse factorization.
    /// - `a`: Updated `n × n` fine-level sparse matrix in CSR format with the same sparsity
    ///   pattern (and `nnz`) as the matrix used during construction.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `a.nrows() != n` or `a.ncols() != n`.
    /// - [`LibreSparseError::InvalidCsr`] if `a.nnz()` differs from the original fine-level matrix
    ///   (for hierarchies with at least 2 levels).
    /// - [`LibreSparseError::DeviceError`] or coarse-level factorization / smoother update errors
    ///   (such as [`LibreSparseError::NumericalBreakdown`]) if numerical updates fail.
    pub fn refactorize(&mut self, client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<()> {
        if a.nrows() != self.n || a.ncols() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AmgPreconditioner::refactorize",
                expected: self.n,
                actual: a.nrows(),
            });
        }
        if self.levels.is_empty() {
            self.coarse_a = CsrMatrix::from_raw_parts_unchecked(
                a.nrows(),
                a.ncols(),
                a.nnz(),
                a.row_ptr_handle().clone(),
                a.col_ind_handle().clone(),
                a.values_handle().clone(),
            );
            self.coarse_solver =
                CoarseSolver::build(client, &self.coarse_a, self.config.dense_coarse_threshold)?;
            self.stats.coarse_solver = self.coarse_solver.kind();
            return Ok(());
        }

        if a.nnz() != self.levels[0].a.nnz() {
            return Err(LibreSparseError::InvalidCsr(format!(
                "AmgPreconditioner::refactorize: nnz mismatch (expected {}, got {})",
                self.levels[0].a.nnz(),
                a.nnz()
            )));
        }
        self.levels[0].a = CsrMatrix::from_raw_parts_unchecked(
            a.nrows(),
            a.ncols(),
            a.nnz(),
            a.row_ptr_handle().clone(),
            a.col_ind_handle().clone(),
            a.values_handle().clone(),
        );

        let num_fine = self.levels.len();
        for l in 0..num_fine {
            let (left, right) = self.levels.split_at_mut(l + 1);
            let lvl = &mut left[l];
            lvl.smoother.update_values(client, &lvl.a)?;
            lvl.ap_plan
                .update_values(client, &lvl.a, &lvl.p, &mut lvl.ap_buf)?;
            if !right.is_empty() {
                lvl.rap_plan
                    .update_values(client, &lvl.r, &lvl.ap_buf, &mut right[0].a)?;
            } else {
                lvl.rap_plan
                    .update_values(client, &lvl.r, &lvl.ap_buf, &mut self.coarse_a)?;
            }
        }

        self.coarse_solver =
            CoarseSolver::build(client, &self.coarse_a, self.config.dense_coarse_threshold)?;
        self.stats.coarse_solver = self.coarse_solver.kind();
        Ok(())
    }

    /// Returns diagnostic statistics of the constructed AMG hierarchy.
    ///
    /// # Returns
    ///
    /// Reference to [`AmgHierarchyStats`] containing level dimensions, nonzero counts, grid and
    /// operator complexities, and the active coarsest-level solver backend.
    #[inline]
    pub fn stats(&self) -> &AmgHierarchyStats {
        &self.stats
    }

    /// Returns the total number of levels in the hierarchy (finest plus all coarse levels).
    ///
    /// # Returns
    ///
    /// Level count `L >= 1`.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.stats.num_levels
    }

    /// Returns the active [`AmgConfig`] used to build this preconditioner.
    ///
    /// # Returns
    ///
    /// Copy of the [`AmgConfig`].
    #[inline]
    pub fn config(&self) -> AmgConfig {
        self.config
    }

    /// Recursive multigrid cycle on level `lvl_idx`, solving `A_l x_l ≈ b_l`
    /// starting from zero initial guess.
    fn run_cycle(
        &self,
        client: &ComputeClient<R>,
        lvl_idx: usize,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if lvl_idx == self.levels.len() {
            return self.coarse_solver.solve(client, b, x);
        }

        let lvl = &self.levels[lvl_idx];
        let n = lvl.a.nrows();
        let nc = lvl.p.ncols();

        // 1. Pre-smoothing from zero initial guess.
        if self.config.pre_sweeps > 0 {
            lvl.smoother.smooth(
                client,
                &lvl.a,
                b,
                x,
                self.config.pre_sweeps,
                true,
                SweepDirection::Forward,
            )?;
        } else {
            zero_vec_in_place(client, x);
        }

        // 2. Residual: r = b - A * x.
        let mut r = DeviceVec::<R, F>::from_handle(lvl.res.clone(), n);
        r.copy_from(client, b)?;
        csr_spmv(client, F::new(-1.0), &lvl.a, x, F::new(1.0), &mut r)?;

        // 3. Restriction: b_c = R * r.
        let mut b_c = DeviceVec::<R, F>::from_handle(lvl.coarse_rhs.clone(), nc);
        csr_spmv(client, F::new(1.0), &lvl.r, &r, F::new(0.0), &mut b_c)?;

        // 4. Coarse solve according to cycle type (V, W, or K).
        let mut e_c = DeviceVec::<R, F>::from_handle(lvl.coarse_x.clone(), nc);
        let next_is_coarsest = lvl_idx + 1 == self.levels.len();

        match self.config.cycle {
            AmgCycle::V => {
                self.run_cycle(client, lvl_idx + 1, &b_c, &mut e_c)?;
            }
            AmgCycle::W => {
                self.run_cycle(client, lvl_idx + 1, &b_c, &mut e_c)?;
                if !next_is_coarsest {
                    let a_next = &self.levels[lvl_idx + 1].a;
                    let mut r_c = DeviceVec::<R, F>::from_handle(lvl.coarse_aux1.clone(), nc);
                    let mut delta_c = DeviceVec::<R, F>::from_handle(lvl.coarse_aux2.clone(), nc);
                    r_c.copy_from(client, &b_c)?;
                    csr_spmv(client, F::new(-1.0), a_next, &e_c, F::new(1.0), &mut r_c)?;
                    self.run_cycle(client, lvl_idx + 1, &r_c, &mut delta_c)?;
                    axpy(client, F::new(1.0), &delta_c, &mut e_c)?;
                }
            }
            AmgCycle::K => {
                if next_is_coarsest {
                    self.run_cycle(client, lvl_idx + 1, &b_c, &mut e_c)?;
                } else {
                    // Notay's 2-step FCG/GCR K-cycle on level `lvl_idx + 1`.
                    let a_next = &self.levels[lvl_idx + 1].a;
                    let mut c1 = DeviceVec::<R, F>::from_handle(lvl.coarse_aux1.clone(), nc);
                    let mut v1 = DeviceVec::<R, F>::from_handle(lvl.coarse_aux2.clone(), nc);
                    let mut t = DeviceVec::<R, F>::from_handle(lvl.coarse_aux3.clone(), nc);
                    let mut c2 = DeviceVec::<R, F>::from_handle(lvl.coarse_aux4.clone(), nc);
                    let mut v2 = DeviceVec::<R, F>::from_handle(lvl.coarse_aux5.clone(), nc);

                    self.run_cycle(client, lvl_idx + 1, &b_c, &mut c1)?;
                    csr_spmv(client, F::new(1.0), a_next, &c1, F::new(0.0), &mut v1)?;
                    let rho1 = dot(client, &c1, &v1)?
                        .to_host(client)?
                        .to_f64()
                        .unwrap_or(0.0);
                    let alpha1 = dot(client, &c1, &b_c)?
                        .to_host(client)?
                        .to_f64()
                        .unwrap_or(0.0);
                    let norm_b = nrm2(client, &b_c)?.to_f64().unwrap_or(0.0);

                    if rho1 <= 1e-30 || !rho1.is_finite() {
                        e_c.copy_from(client, &c1)?;
                    } else {
                        let s1 = alpha1 / rho1;
                        t.copy_from(client, &b_c)?;
                        axpy(client, f64_to_f::<F>(-s1), &v1, &mut t)?;
                        let norm_t = nrm2(client, &t)?.to_f64().unwrap_or(0.0);
                        if norm_t <= 0.25 * norm_b {
                            e_c.copy_from(client, &c1)?;
                            scal(client, f64_to_f::<F>(s1), &mut e_c)?;
                        } else {
                            self.run_cycle(client, lvl_idx + 1, &t, &mut c2)?;
                            csr_spmv(client, F::new(1.0), a_next, &c2, F::new(0.0), &mut v2)?;
                            let gamma = dot(client, &c2, &v1)?
                                .to_host(client)?
                                .to_f64()
                                .unwrap_or(0.0);
                            let beta = dot(client, &c2, &v2)?
                                .to_host(client)?
                                .to_f64()
                                .unwrap_or(0.0);
                            let alpha2 = dot(client, &c2, &t)?
                                .to_host(client)?
                                .to_f64()
                                .unwrap_or(0.0);
                            let rho2 = beta - (gamma * gamma) / rho1;
                            if rho2 > 1e-30 && rho2.is_finite() {
                                let w1 = s1 - (gamma * alpha2) / (rho1 * rho2);
                                let w2 = alpha2 / rho2;
                                e_c.copy_from(client, &c1)?;
                                scal(client, f64_to_f::<F>(w1), &mut e_c)?;
                                axpy(client, f64_to_f::<F>(w2), &c2, &mut e_c)?;
                            } else {
                                e_c.copy_from(client, &c1)?;
                                scal(client, f64_to_f::<F>(s1), &mut e_c)?;
                            }
                        }
                    }
                }
            }
        }

        // 5. Prolongation & correction: x <- x + P * e_c.
        csr_spmv(client, F::new(1.0), &lvl.p, &e_c, F::new(1.0), x)?;

        // 6. Post-smoothing (backward sweep preserves V/W-cycle symmetry for MulticolorGs).
        if self.config.post_sweeps > 0 {
            lvl.smoother.smooth(
                client,
                &lvl.a,
                b,
                x,
                self.config.post_sweeps,
                false,
                SweepDirection::Backward,
            )?;
        }

        Ok(())
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> Preconditioner<R, F>
    for AmgPreconditioner<R, F>
{
    /// Applies one multigrid cycle (`V`, `W`, or Notay `K`) starting from a zero initial guess to
    /// compute `z = M⁻¹ r` with zero GPU memory allocations.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to run smoothers, SpMVs, and coarse solves.
    /// - `r`: Input residual vector of length `n`.
    /// - `z`: Output preconditioned vector of length `n`, overwritten with the AMG cycle result.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    /// - Errors propagated from level smoothers, SpMV, or the coarsest-level direct solver.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AmgPreconditioner::apply",
                expected: self.n,
                actual: z.len(),
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        self.run_cycle(client, 0, r, z)
    }
}
