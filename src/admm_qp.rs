//! GPU ADMM / Primal-Dual Quadratic Programming Solver (OSQP-style).
//!
//! Solves sparse convex quadratic programs (QPs) of the form:
//!
//! ```text
//! min   ½ xᵀ P x + qᵀ x
//! s.t.  l ≤ A x ≤ u
//! ```
//!
//! where `P ∈ ℝ^(n × n)` is symmetric positive semidefinite (CSR), `q ∈ ℝⁿ`,
//! `A ∈ ℝ^(m × n)` (CSR), and `l, u ∈ (ℝ ∪ {±∞})ᵐ`.
//!
//! ## Architecture & GPU Features
//! - **Modified Ruiz KKT equilibration** (`D`, `E`, `c`) reducing condition numbers and
//!   accelerating ADMM convergence on poorly scaled QPs.
//! - **Single symmetric quasi-definite (SQD) KKT [`SparseLdlt`] factorization** of
//!   `[[P̄ + σ I, Āᵀ], [Ā, -R⁻¹]]` with zero-reanalysis
//!   [`SparseLdlt::factorize_shifted_diag`] on adaptive `ρ` updates.
//! - **Fused zero-SpMV over-relaxed ADMM GPU iterations** (`z̃ = z + R⁻¹(ν - y)`) with
//!   **zero per-iteration host synchronization** (residuals checked every `check_interval`
//!   iterations).
//! - **Primal & dual Farkas infeasibility certificates** ([`QpStatus::PrimalInfeasible`],
//!   [`QpStatus::DualInfeasible`]).
//! - **Warm-starting** ([`AdmmQpSolver::warm_start`]) and **zero-refactorization parametric
//!   updates** ([`AdmmQpSolver::update_q`], [`AdmmQpSolver::update_bounds`]) for rolling-
//!   horizon MPC and sequential QP (SQP) loops.
//! - **Optional active-set KKT solution polishing** (`polish: true`) using [`SparseLdlt`]
//!   and [`SparseLdlt::solve_refined`] for high-accuracy (`< 10⁻⁹`) solutions.
//!
//! ## Typical Applications
//! Model Predictive Control (MPC), robotics trajectory optimization and rigid-body contact /
//! friction-cone QPs, Markowitz portfolio optimization, support vector machines / LASSO /
//! elastic-net estimation, optimal power flow, and inner QP subproblems in Sequential
//! Quadratic Programming (SQP).
//!
//! ## References
//! - B. Stellato, G. Banjac, P. Goulart, A. Bemporad & S. Boyd (2020), *OSQP: An Operator
//!   Splitting Solver for Quadratic Programs*, Mathematical Programming Computation 12(4),
//!   637–672.
//! - S. Boyd, N. Parikh, E. Chu, B. Peleato & J. Eckstein (2011), *Distributed Optimization
//!   and Statistical Learning via the Alternating Direction Method of Multipliers*,
//!   Foundations and Trends in Machine Learning 3(1), 1–122.
//! - D. Ruiz (2001), *A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in
//!   Matrices*, Technical Report RAL-TR-2001-034, Rutherford Appleton Laboratory.

use cubecl::prelude::*;

use crate::blas1::{dot, inf_norm};
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::ordering::Ordering;
use crate::sparse_direct::IrConfig;
use crate::sparse_ldlt::{LdltConfig, SparseLdlt};
use crate::spmm::{csr_spmv_op, csr_transpose};
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

/// Magnitude threshold above which a constraint bound is treated as infinite (`±∞`).
///
/// Any lower bound `l_i <= -QP_INFTY` (or `-∞`) is treated as unbounded below, and any
/// upper bound `u_i >= QP_INFTY` (or `+∞`) is treated as unbounded above. Constraints
/// unbounded on both sides are classified as loose (inactive) constraints.
pub const QP_INFTY: f64 = 1e20;
const EQ_TOL: f64 = 1e-6;
const RHO_EQ_MULT: f64 = 1e3;
const RHO_LOOSE_VAL: f64 = 1e-6;

// ============================================================================
// Scalar Helpers & GPU Kernels
// ============================================================================

#[inline]
fn f_from_f64<F: Float>(v: f64) -> F {
    F::new(v as f32) + F::new((v - (v as f32) as f64) as f32)
}

#[inline]
fn f_to_f64<F: num_traits::Float>(v: F) -> f64 {
    v.to_f64().unwrap_or(0.0)
}

/// Elementwise `out[i] = a[i] * b[i]`.
#[cube(launch_unchecked)]
fn mul_vec_kernel<F: Float + CubeElement>(a: &[F], b: &[F], out: &mut [F], n_u32: u32) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = a[i] * b[i];
        i += stride;
    }
}

/// Elementwise `out[i] = scale * a[i] * b[i]`.
#[cube(launch_unchecked)]
fn scaled_mul_vec_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    out: &mut [F],
    scale: InputScalar,
    n_u32: u32,
) {
    let scale = scale.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = scale * a[i] * b[i];
        i += stride;
    }
}

/// Build the `(n + m)` KKT right-hand side on GPU:
/// - `rhs[0..n]   = sigma * x[i] - q_bar[i]`
/// - `rhs[n..n+m] = z[j] - rho_inv[j] * y[j]`
#[cube(launch_unchecked)]
fn admm_build_rhs_x_kernel<F: Float + CubeElement>(
    x: &[F],
    q_bar: &[F],
    rhs: &mut [F],
    sigma: InputScalar,
    n_u32: u32,
) {
    let sigma = sigma.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        rhs[i] = sigma * x[i] - q_bar[i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn admm_build_rhs_z_kernel<F: Float + CubeElement>(
    z: &[F],
    y: &[F],
    rho_inv: &[F],
    rhs: &mut [F],
    n_u32: u32,
    m_u32: u32,
) {
    let n = n_u32 as usize;
    let m = m_u32 as usize;
    let mut j = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while j < m {
        rhs[n + j] = z[j] - rho_inv[j] * y[j];
        j += stride;
    }
}

/// Fused over-relaxed primal update:
/// `x[i] = alpha * sol[i] + (1 - alpha) * x[i]`
#[cube(launch_unchecked)]
fn admm_update_x_kernel<F: Float + CubeElement>(
    sol: &[F],
    x: &mut [F],
    alpha: InputScalar,
    one_minus_alpha: InputScalar,
    n_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let one_minus_alpha = one_minus_alpha.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        x[i] = alpha * sol[i] + one_minus_alpha * x[i];
        i += stride;
    }
}

/// Fused zero-SpMV slack & dual update (<= 7 storage buffers, WebGPU/WGSL safe):
/// - `nu = sol[n + j]`
/// - `z_tilde = z_old + rho_inv * (nu - y_old)`
/// - `z_relax = alpha * z_tilde + (1 - alpha) * z_old`
/// - `z_new = clamp(z_relax + rho_inv * y_old, l_bar, u_bar)`
/// - `y_new = y_old + rho * (z_relax - z_new)`
///
/// Notice `rho_inv` is derived in-register as `1 / rho` to stay well under the 8-buffer WGSL limit!
#[cube(launch_unchecked)]
fn admm_update_zy_kernel<F: Float + CubeElement>(
    sol: &[F],
    rho: &[F],
    l_bar: &[F],
    u_bar: &[F],
    z: &mut [F],
    y: &mut [F],
    alpha: InputScalar,
    one_minus_alpha: InputScalar,
    n_u32: u32,
    m_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let one_minus_alpha = one_minus_alpha.get::<F>();
    let n = n_u32 as usize;
    let m = m_u32 as usize;
    let mut j = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let one = F::new(1.0_f32);
    while j < m {
        let r = rho[j];
        let r_inv = one / r;
        let z_old = z[j];
        let y_old = y[j];
        let nu = sol[n + j];
        let z_tilde = z_old + r_inv * (nu - y_old);
        let z_relax = alpha * z_tilde + one_minus_alpha * z_old;
        let mut z_new = z_relax + r_inv * y_old;
        let lo = l_bar[j];
        let hi = u_bar[j];
        if z_new < lo {
            z_new = lo;
        }
        if z_new > hi {
            z_new = hi;
        }
        z[j] = z_new;
        y[j] = y_old + r * (z_relax - z_new);
        j += stride;
    }
}

/// Elementwise `out[i] = a[i] - b[i]`.
#[cube(launch_unchecked)]
fn sub_vec_kernel<F: Float + CubeElement>(a: &[F], b: &[F], out: &mut [F], n_u32: u32) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = a[i] - b[i];
        i += stride;
    }
}

/// Elementwise `out[i] = a[i] + b[i] + c[i]`.
#[cube(launch_unchecked)]
fn sum3_vec_kernel<F: Float + CubeElement>(a: &[F], b: &[F], c: &[F], out: &mut [F], n_u32: u32) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = a[i] + b[i] + c[i];
        i += stride;
    }
}

/// Build scaled bounds `out[i] = e[i] * bound[i]` clamping infinities to `±1e25` so
/// `z_new < lo` / `z_new > hi` stays finite and NaN-free in `f32`/`f64`.
#[cube(launch_unchecked)]
fn scale_bounds_kernel<F: Float + CubeElement>(
    e: &[F],
    bound: &[F],
    out: &mut [F],
    inf_thresh: InputScalar,
    inf_clamp: InputScalar,
    m_u32: u32,
) {
    let inf_thresh = inf_thresh.get::<F>();
    let inf_clamp = inf_clamp.get::<F>();
    let m = m_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let neg_thresh = -inf_thresh;
    let neg_clamp = -inf_clamp;
    while i < m {
        let b = bound[i];
        if b >= inf_thresh {
            out[i] = inf_clamp;
        } else if b <= neg_thresh {
            out[i] = neg_clamp;
        } else {
            out[i] = e[i] * b;
        }
        i += stride;
    }
}

fn launch_mul_vec<F: Float + CubeElement>(
    client: &Client,
    a: &DeviceVec<F>,
    b: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        mul_vec_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            out.as_array_arg(),
            n as u32,
        );
    }
}

fn launch_scaled_mul_vec<F: Float + CubeElement>(
    client: &Client,
    a: &DeviceVec<F>,
    b: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
    scale: F,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        scaled_mul_vec_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            out.as_array_arg(),
            InputScalar::new(scale, F::elem_type_native()),
            n as u32,
        );
    }
}

fn launch_sub_vec<F: Float + CubeElement>(
    client: &Client,
    a: &DeviceVec<F>,
    b: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        sub_vec_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            out.as_array_arg(),
            n as u32,
        );
    }
}

fn launch_sum3_vec<F: Float + CubeElement>(
    client: &Client,
    a: &DeviceVec<F>,
    b: &DeviceVec<F>,
    c: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        sum3_vec_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            c.as_array_arg(),
            out.as_array_arg(),
            n as u32,
        );
    }
}

// ============================================================================
// Public Types
// ============================================================================

/// Termination status of [`AdmmQpSolver::solve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QpStatus {
    /// Converged to primal and dual optimality within `eps_abs` and `eps_rel`.
    Solved,
    /// Reached `max_iters` with acceptable accuracy (within `10×` of requested primal and dual
    /// tolerances).
    SolvedInaccurate,
    /// Primal problem is infeasible; a Farkas dual ray certificate `δy` satisfying
    /// `Aᵀ δy ≈ 0` and `uᵀ (δy)_+ + lᵀ (δy)_- < 0` was detected.
    PrimalInfeasible,
    /// Dual problem is infeasible (primal objective is unbounded below); a Farkas primal ray
    /// certificate `δx` satisfying `P δx ≈ 0`, `qᵀ δx < 0`, and bound-consistent `A δx` was
    /// detected.
    DualInfeasible,
    /// Reached `max_iters` without satisfying optimality or infeasibility criteria.
    MaxItersReached,
}

/// Configuration for [`AdmmQpSolver`].
///
/// Controls convergence tolerances, ADMM over-relaxation and step-size adaptation, Ruiz KKT
/// equilibration, optional active-set KKT polishing, and sparse LDLᵀ fill-reducing ordering.
#[derive(Debug, Clone)]
pub struct AdmmQpConfig {
    /// Maximum number of ADMM iterations per [`AdmmQpSolver::solve`] call (default: `4000`).
    pub max_iters: usize,
    /// Absolute primal and dual residual tolerance `ε_abs` (default: `1e-4`).
    pub eps_abs: f64,
    /// Relative primal and dual residual tolerance `ε_rel` (default: `1e-4`).
    pub eps_rel: f64,
    /// Farkas primal infeasibility certificate tolerance `ε_prim_inf` (default: `1e-5`).
    pub eps_prim_inf: f64,
    /// Farkas dual infeasibility certificate tolerance `ε_dual_inf` (default: `1e-5`).
    pub eps_dual_inf: f64,
    /// ADMM over-relaxation parameter `α ∈ (0, 2)` (OSQP default: `1.6`).
    pub alpha: f64,
    /// Initial ADMM penalty step size `ρ > 0` for inequality constraints (default: `0.1`).
    /// Equality constraints use `10³ · ρ`, clamped to `[rho_min, rho_max]`.
    pub rho: f64,
    /// Lower bound on `ρ` during adaptive updates (default: `1e-6`).
    pub rho_min: f64,
    /// Upper bound on `ρ` during adaptive updates (default: `1e6`).
    pub rho_max: f64,
    /// Primal KKT regularization `σ > 0` added to `P̄ + σ I` (default: `1e-6`).
    pub sigma: f64,
    /// Enable adaptive `ρ` updates using zero-reanalysis
    /// [`SparseLdlt::factorize_shifted_diag`] (default: `true`).
    pub adaptive_rho: bool,
    /// Hysteresis ratio threshold for triggering a `ρ` update and KKT refactorization
    /// (default: `5.0`).
    pub adaptive_rho_tolerance: f64,
    /// Number of ADMM iterations between host-synchronized convergence, infeasibility, and
    /// adaptive-`ρ` checks (zero host sync between checks; default: `25`).
    pub check_interval: usize,
    /// Number of modified Ruiz KKT equilibration sweeps (`0` disables scaling; default: `10`).
    pub scaling_iters: usize,
    /// Enable active-set KKT solution polishing via [`SparseLdlt`] and iterative refinement
    /// after ADMM terminates (default: `false`).
    pub polish: bool,
    /// Diagonal regularization `δ` used in the regularized active-set polishing KKT matrix
    /// (default: `1e-6`).
    pub polish_delta: f64,
    /// Number of iterative refinement steps during active-set polishing (default: `3`).
    pub polish_refine_iter: usize,
    /// Fill-reducing ordering for the SQD KKT [`SparseLdlt`] factorization
    /// (default: [`Ordering::Amd`]).
    pub ordering: Ordering,
}

impl Default for AdmmQpConfig {
    fn default() -> Self {
        Self {
            max_iters: 4000,
            eps_abs: 1e-4,
            eps_rel: 1e-4,
            eps_prim_inf: 1e-5,
            eps_dual_inf: 1e-5,
            alpha: 1.6,
            rho: 0.1,
            rho_min: 1e-6,
            rho_max: 1e6,
            sigma: 1e-6,
            adaptive_rho: true,
            adaptive_rho_tolerance: 5.0,
            check_interval: 25,
            scaling_iters: 10,
            polish: false,
            polish_delta: 1e-6,
            polish_refine_iter: 3,
            ordering: Ordering::Amd,
        }
    }
}

impl AdmmQpConfig {
    fn validate(&self) -> Result<()> {
        if self.max_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "AdmmQpConfig::max_iters must be >= 1".into(),
            ));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 2.0 {
            return Err(LibreSparseError::InvalidConfig(
                "AdmmQpConfig::alpha must be in (0, 2)".into(),
            ));
        }
        if !self.rho.is_finite() || self.rho <= 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "AdmmQpConfig::rho must be > 0".into(),
            ));
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "AdmmQpConfig::sigma must be > 0".into(),
            ));
        }
        if self.check_interval == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "AdmmQpConfig::check_interval must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Convergence diagnostics returned by [`AdmmQpSolver::solve`].
#[derive(Debug, Clone, Copy)]
pub struct AdmmQpReport {
    /// Termination status ([`QpStatus`]).
    pub status: QpStatus,
    /// Number of ADMM iterations executed during this `solve` call.
    pub iterations: usize,
    /// Number of adaptive-`ρ` numeric KKT refactorizations performed during this `solve` call.
    pub rho_updates: usize,
    /// Final unscaled quadratic objective value `½ xᵀ P x + qᵀ x` (`+∞` when
    /// [`QpStatus::PrimalInfeasible`], `-∞` when [`QpStatus::DualInfeasible`]).
    pub obj_val: f64,
    /// Final unscaled primal residual infinity-norm `‖A x - z‖_∞`.
    pub prim_res: f64,
    /// Final unscaled dual residual infinity-norm `‖P x + q + Aᵀ y‖_∞`.
    pub dual_res: f64,
    /// `true` if active-set KKT polishing ran, satisfied feasibility/sign checks, and improved
    /// (or matched) the ADMM KKT residuals.
    pub polished: bool,
}

/// Solution bundle returned by [`AdmmQpSolver::solve`].
///
/// Holds the unscaled GPU-resident primal variables, constraint slacks, dual multipliers, and
/// solver convergence report.
pub struct AdmmQpSolution<F: Float> {
    /// Optimal primal solution `x ∈ ℝⁿ` (unscaled, GPU-resident).
    pub x: DeviceVec<F>,
    /// Optimal slack vector `z ≈ A x ∈ ℝᵐ` satisfying `l ≤ z ≤ u` (unscaled, GPU-resident).
    pub z: DeviceVec<F>,
    /// Optimal dual multiplier vector `y ∈ ℝᵐ` (unscaled, GPU-resident).
    pub y: DeviceVec<F>,
    /// Termination status, objective value, and primal/dual residual diagnostics.
    pub report: AdmmQpReport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConstraintType {
    Loose,
    Equality,
    Inequality,
}

// ============================================================================
// Host CSR Helper Structures for Equilibration, KKT Assembly & Polishing
// ============================================================================

struct HostCsr {
    nrows: usize,
    ncols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    vals: Vec<f64>,
}

impl HostCsr {
    fn from_device<F: Float + CubeElement + num_traits::Float>(
        client: &Client,
        mat: &CsrMatrix<F>,
    ) -> Result<Self> {
        let (rp, ci, vs) = mat.to_host(client)?;
        let row_ptr = rp.into_iter().map(|v| v as usize).collect();
        let col_idx = ci.into_iter().map(|v| v as usize).collect();
        let vals = vs.into_iter().map(f_to_f64).collect();
        Ok(Self {
            nrows: mat.nrows(),
            ncols: mat.ncols(),
            row_ptr,
            col_idx,
            vals,
        })
    }
}

/// Symmetrize a host CSR matrix `P`: if `P` is already full symmetric, `0.5*(P + P^T)` is exact;
/// if only upper or lower triangle was provided, detect that and mirror it cleanly.
fn canonicalize_symmetric_p(p: &HostCsr) -> HostCsr {
    let n = p.nrows;
    let mut has_strict_upper = false;
    let mut has_strict_lower = false;
    for r in 0..n {
        for &c in &p.col_idx[p.row_ptr[r]..p.row_ptr[r + 1]] {
            if c > r {
                has_strict_upper = true;
            } else if c < r {
                has_strict_lower = true;
            }
        }
    }
    let only_one_triangle = has_strict_upper ^ has_strict_lower;

    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for r in 0..n {
        for idx in p.row_ptr[r]..p.row_ptr[r + 1] {
            let c = p.col_idx[idx];
            let v = p.vals[idx];
            if r == c {
                rows[r].push((c, v));
            } else if only_one_triangle {
                rows[r].push((c, v));
                rows[c].push((r, v));
            } else {
                rows[r].push((c, 0.5 * v));
                rows[c].push((r, 0.5 * v));
            }
        }
    }

    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::new();
    let mut vals = Vec::new();
    row_ptr.push(0);
    for mut row in rows {
        row.sort_unstable_by_key(|&(c, _)| c);
        let mut i = 0;
        while i < row.len() {
            let c = row[i].0;
            let mut sum = row[i].1;
            i += 1;
            while i < row.len() && row[i].0 == c {
                sum += row[i].1;
                i += 1;
            }
            col_idx.push(c);
            vals.push(sum);
        }
        row_ptr.push(col_idx.len());
    }

    HostCsr {
        nrows: n,
        ncols: n,
        row_ptr,
        col_idx,
        vals,
    }
}

/// Build the base `(n + m) x (n + m)` symmetric KKT CSR matrix:
/// `K_base = [[P_bar + sigma*I, A_bar^T], [A_bar, 0*I_m]]`
/// with explicit diagonal entries on all `n + m` rows so `SparseLdlt::factorize_shifted_diag`
/// can set `-1 / rho_i` on the bottom-right block with zero reanalysis.
fn build_kkt_base_csr<F: Float + CubeElement>(
    client: &Client,
    p_bar: &HostCsr,
    a_bar: &HostCsr,
    sigma: f64,
) -> Result<CsrMatrix<F>> {
    let n = p_bar.nrows;
    let m = a_bar.nrows;
    let dim = n + m;

    // Transpose A_bar into row lists for upper-right block A_bar^T.
    let mut at_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for r in 0..m {
        for idx in a_bar.row_ptr[r]..a_bar.row_ptr[r + 1] {
            let c = a_bar.col_idx[idx];
            at_rows[c].push((n + r, a_bar.vals[idx]));
        }
    }

    let mut row_ptr = Vec::with_capacity(dim + 1);
    let mut col_idx = Vec::new();
    let mut vals = Vec::new();
    row_ptr.push(0i32);

    // Top n rows: P_bar + sigma * I, then A_bar^T
    for (r, at_row) in at_rows.iter().enumerate().take(n) {
        let mut entries: Vec<(usize, f64)> = Vec::new();
        let mut saw_diag = false;
        for idx in p_bar.row_ptr[r]..p_bar.row_ptr[r + 1] {
            let c = p_bar.col_idx[idx];
            let mut v = p_bar.vals[idx];
            if c == r {
                v += sigma;
                saw_diag = true;
            }
            entries.push((c, v));
        }
        if !saw_diag {
            entries.push((r, sigma));
        }
        entries.extend_from_slice(at_row);
        entries.sort_unstable_by_key(|&(c, _)| c);
        for (c, v) in entries {
            col_idx.push(c as i32);
            vals.push(f_from_f64::<F>(v));
        }
        row_ptr.push(col_idx.len() as i32);
    }

    // Bottom m rows: A_bar, then explicit 0.0 diagonal at column n + r
    for r in 0..m {
        let mut entries: Vec<(usize, f64)> =
            Vec::with_capacity((a_bar.row_ptr[r + 1] - a_bar.row_ptr[r]) + 1);
        for idx in a_bar.row_ptr[r]..a_bar.row_ptr[r + 1] {
            entries.push((a_bar.col_idx[idx], a_bar.vals[idx]));
        }
        entries.push((n + r, 0.0));
        entries.sort_unstable_by_key(|&(c, _)| c);
        for (c, v) in entries {
            col_idx.push(c as i32);
            vals.push(f_from_f64::<F>(v));
        }
        row_ptr.push(col_idx.len() as i32);
    }

    CsrMatrix::from_host(client, dim, dim, &row_ptr, &col_idx, &vals)
}

/// Modified Ruiz KKT equilibration (OSQP Section 5.1).
/// Returns `(d, e, c, p_bar, a_bar)` where `P_bar = c D P D` and `A_bar = E A D`.
fn ruiz_equilibrate_qp(
    p: &HostCsr,
    a: &HostCsr,
    q_host: &[f64],
    scaling_iters: usize,
) -> (Vec<f64>, Vec<f64>, f64, HostCsr, HostCsr) {
    let n = p.nrows;
    let m = a.nrows;
    let mut d = vec![1.0_f64; n];
    let mut e = vec![1.0_f64; m];
    let mut c = 1.0_f64;

    let mut p_vals = p.vals.clone();
    let mut a_vals = a.vals.clone();
    let mut q_bar = q_host.to_vec();

    let min_scale = 1e-4_f64;
    let max_scale = 1e4_f64;

    let clamp_delta = |v: f64| -> f64 {
        if !v.is_finite() || v < min_scale {
            1.0
        } else {
            v.min(max_scale)
        }
    };

    for _ in 0..scaling_iters {
        let mut dx = vec![0.0_f64; n];
        let mut dz = vec![0.0_f64; m];

        // Row/col infinity norms of P_bar (symmetric).
        for (r, dx_r) in dx.iter_mut().enumerate().take(n) {
            let mut row_max = 0.0_f64;
            for &pv in &p_vals[p.row_ptr[r]..p.row_ptr[r + 1]] {
                row_max = row_max.max(pv.abs());
            }
            *dx_r = (*dx_r).max(row_max);
        }
        // Row and column infinity norms of A_bar.
        for (r, dz_r) in dz.iter_mut().enumerate().take(m) {
            let mut row_max = 0.0_f64;
            let s = a.row_ptr[r];
            let e_idx = a.row_ptr[r + 1];
            for (&av_raw, &col) in a_vals[s..e_idx].iter().zip(&a.col_idx[s..e_idx]) {
                let av = av_raw.abs();
                row_max = row_max.max(av);
                if av > dx[col] {
                    dx[col] = av;
                }
            }
            *dz_r = row_max;
        }

        for j in 0..n {
            let s = 1.0 / clamp_delta(dx[j]).sqrt();
            dx[j] = s;
            d[j] *= s;
            q_bar[j] *= s;
        }
        for i in 0..m {
            let s = 1.0 / clamp_delta(dz[i]).sqrt();
            dz[i] = s;
            e[i] *= s;
        }

        // Rescale P_bar <- diag(dx) * P_bar * diag(dx)
        for (r, &dr) in dx.iter().enumerate().take(n) {
            let s = p.row_ptr[r];
            let e_idx = p.row_ptr[r + 1];
            for (pv, &col) in p_vals[s..e_idx].iter_mut().zip(&p.col_idx[s..e_idx]) {
                *pv *= dr * dx[col];
            }
        }
        // Rescale A_bar <- diag(dz) * A_bar * diag(dx)
        for (r, &er) in dz.iter().enumerate().take(m) {
            let s = a.row_ptr[r];
            let e_idx = a.row_ptr[r + 1];
            for (av, &col) in a_vals[s..e_idx].iter_mut().zip(&a.col_idx[s..e_idx]) {
                *av *= er * dx[col];
            }
        }

        // Cost scaling scalar c: mean of P_bar row inf-norms vs ||q_bar||_inf.
        let mut sum_p_norm = 0.0_f64;
        for r in 0..n {
            let mut row_max = 0.0_f64;
            for &pv in &p_vals[p.row_ptr[r]..p.row_ptr[r + 1]] {
                row_max = row_max.max(pv.abs());
            }
            sum_p_norm += row_max;
        }
        let mean_p = if n > 0 { sum_p_norm / (n as f64) } else { 0.0 };
        let q_inf = q_bar.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let gamma = clamp_delta(mean_p.max(q_inf));
        let inv_gamma = 1.0 / gamma;
        c *= inv_gamma;
        for v in &mut p_vals {
            *v *= inv_gamma;
        }
        for v in &mut q_bar {
            *v *= inv_gamma;
        }
    }

    let p_bar = HostCsr {
        nrows: p.nrows,
        ncols: p.ncols,
        row_ptr: p.row_ptr.clone(),
        col_idx: p.col_idx.clone(),
        vals: p_vals,
    };
    let a_bar = HostCsr {
        nrows: a.nrows,
        ncols: a.ncols,
        row_ptr: a.row_ptr.clone(),
        col_idx: a.col_idx.clone(),
        vals: a_vals,
    };
    (d, e, c, p_bar, a_bar)
}

fn classify_constraints(l: &[f64], u: &[f64]) -> Result<Vec<ConstraintType>> {
    let mut types = Vec::with_capacity(l.len());
    for (&li, &ui) in l.iter().zip(u.iter()) {
        if li > ui + 1e-12 {
            return Err(LibreSparseError::InvalidConfig(format!(
                "AdmmQpSolver: inconsistent constraint bounds l={li} > u={ui}"
            )));
        }
        let lo_inf = li <= -QP_INFTY || !li.is_finite();
        let hi_inf = ui >= QP_INFTY || !ui.is_finite();
        let ct = if lo_inf && hi_inf {
            ConstraintType::Loose
        } else if !lo_inf && !hi_inf && (ui - li).abs() <= EQ_TOL {
            ConstraintType::Equality
        } else {
            ConstraintType::Inequality
        };
        types.push(ct);
    }
    Ok(types)
}

fn build_rho_vectors<F: Float + CubeElement>(
    client: &Client,
    base_rho: f64,
    rho_min: f64,
    rho_max: f64,
    ctypes: &[ConstraintType],
    n: usize,
) -> (DeviceVec<F>, DeviceVec<F>, DeviceVec<F>) {
    let m = ctypes.len();
    let mut rho_h = Vec::with_capacity(m);
    let mut rho_inv_h = Vec::with_capacity(m);
    let mut diag_shift_h = vec![F::new(0.0); n + m];
    for (i, &ct) in ctypes.iter().enumerate() {
        let r = match ct {
            ConstraintType::Loose => RHO_LOOSE_VAL.max(rho_min),
            ConstraintType::Equality => (base_rho * RHO_EQ_MULT).clamp(rho_min, rho_max),
            ConstraintType::Inequality => base_rho.clamp(rho_min, rho_max),
        };
        let r_inv = 1.0 / r;
        rho_h.push(f_from_f64::<F>(r));
        rho_inv_h.push(f_from_f64::<F>(r_inv));
        diag_shift_h[n + i] = f_from_f64::<F>(-r_inv);
    }
    (
        DeviceVec::from_slice(client, &rho_h),
        DeviceVec::from_slice(client, &rho_inv_h),
        DeviceVec::from_slice(client, &diag_shift_h),
    )
}

// ============================================================================
// AdmmQpSolver
// ============================================================================

/// GPU OSQP-style ADMM primal-dual quadratic programming solver.
///
/// Solves sparse convex quadratic programs `min ½ xᵀ P x + qᵀ x` subject to `l ≤ A x ≤ u`.
/// [`Self::setup`] performs modified Ruiz KKT equilibration, assembles the symmetric
/// quasi-definite (SQD) KKT matrix, and runs symbolic plus initial numeric [`SparseLdlt`]
/// factorization once. Subsequent [`Self::solve`] calls reuse this factorization and support
/// warm-starting ([`Self::warm_start`]) and zero-refactorization parametric updates
/// ([`Self::update_q`], [`Self::update_bounds`]) for rolling-horizon MPC, robotics trajectory
/// optimization, portfolio optimization, and Sequential Quadratic Programming (SQP).
pub struct AdmmQpSolver<F: Float + CubeElement> {
    n: usize,
    m: usize,
    config: AdmmQpConfig,
    /// Original unscaled matrices on GPU (used for unscaled residual evaluation & objective).
    p_orig: CsrMatrix<F>,
    a_orig: CsrMatrix<F>,
    at_orig: CsrMatrix<F>,
    /// Original unscaled host copies (for active-set KKT polishing if enabled).
    p_orig_host: HostCsr,
    a_orig_host: HostCsr,
    /// Unscaled vectors on GPU and host bounds.
    q_orig: DeviceVec<F>,
    l_orig_host: Vec<f64>,
    u_orig_host: Vec<f64>,
    /// Equilibration scaling vectors `D, D⁻¹ ∈ ℝⁿ`, `E, E⁻¹ ∈ ℝᵐ`, and cost scalar `c`.
    d_dev: DeviceVec<F>,
    d_inv_dev: DeviceVec<F>,
    e_dev: DeviceVec<F>,
    e_inv_dev: DeviceVec<F>,
    c_scale: f64,
    c_inv_scale: f64,
    /// Scaled linear cost and bounds on GPU.
    q_bar: DeviceVec<F>,
    l_bar: DeviceVec<F>,
    u_bar: DeviceVec<F>,
    /// Base KKT matrix `[[P_bar + sigma I, A_bar^T], [A_bar, 0]]` + persistent `SparseLdlt`.
    kkt_base: CsrMatrix<F>,
    kkt_solver: SparseLdlt<F>,
    /// Per-constraint classification & current `ρ` schedule.
    ctypes: Vec<ConstraintType>,
    rho_scalar: f64,
    rho_vec: DeviceVec<F>,
    rho_inv_vec: DeviceVec<F>,
    diag_shift: DeviceVec<F>,
    /// Persistent scaled ADMM state `(x̄, z̄, ȳ)` enabling warm-starting.
    x_bar: DeviceVec<F>,
    z_bar: DeviceVec<F>,
    y_bar: DeviceVec<F>,
    /// Reusable GPU work buffers (zero allocations during ADMM loop).
    kkt_rhs: DeviceVec<F>,
    kkt_sol: DeviceVec<F>,
    x_unscaled: DeviceVec<F>,
    z_unscaled: DeviceVec<F>,
    y_unscaled: DeviceVec<F>,
    x_prev_unscaled: DeviceVec<F>,
    y_prev_unscaled: DeviceVec<F>,
    delta_x: DeviceVec<F>,
    delta_y: DeviceVec<F>,
    ax_buf: DeviceVec<F>,
    px_buf: DeviceVec<F>,
    aty_buf: DeviceVec<F>,
    r_prim_buf: DeviceVec<F>,
    r_dual_buf: DeviceVec<F>,
}

type PolishedSolution<F> = (DeviceVec<F>, DeviceVec<F>, DeviceVec<F>, f64, f64);

impl<F: Float + CubeElement + num_traits::Float> AdmmQpSolver<F> {
    /// Set up a GPU ADMM QP solver for `min ½ xᵀ P x + qᵀ x` subject to `l ≤ A x ≤ u`.
    ///
    /// Canonicalizes `P` to full symmetric CSR (accepting full symmetric or upper/lower
    /// triangular input), classifies each constraint as loose, equality (`|u_i - l_i| ≤ 1e-6`),
    /// or inequality, applies `config.scaling_iters` sweeps of modified Ruiz equilibration,
    /// builds the SQD KKT matrix `[[P̄ + σ I, Āᵀ], [Ā, -R⁻¹]]`, and runs symbolic + initial
    /// numeric [`SparseLdlt`] factorization.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `p`: Square `n × n` symmetric positive-semidefinite CSR Hessian matrix `P` (full
    ///   symmetric or upper/lower triangle).
    /// - `q`: Length-`n` linear cost vector `q`.
    /// - `a`: Sparse `m × n` CSR linear constraint matrix `A`.
    /// - `l`: Length-`m` lower constraint bounds (`l_i ≤ -QP_INFTY` or `-∞` treated as
    ///   unbounded below).
    /// - `u`: Length-`m` upper constraint bounds (`u_i ≥ QP_INFTY` or `+∞` treated as
    ///   unbounded above).
    /// - `config`: Solver configuration ([`AdmmQpConfig`]).
    ///
    /// # Returns
    /// An initialized [`AdmmQpSolver`] ready for repeated [`Self::solve`], [`Self::warm_start`],
    /// [`Self::update_q`], and [`Self::update_bounds`] calls.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation (`max_iters == 0`,
    ///   `alpha ∉ (0, 2)`, `rho <= 0`, `sigma <= 0`, `check_interval == 0`) or if any
    ///   constraint has inconsistent bounds (`l_i > u_i + 1e-12`).
    /// - [`LibreSparseError::DimensionMismatch`] if `p` is not square, `a.ncols() != n`,
    ///   `q.len() != n`, `l.len() != m`, or `u.len() != m`.
    /// - Propagates any [`SparseLdlt`] analysis/factorization or GPU transfer error.
    ///
    /// # References
    /// - B. Stellato, G. Banjac, P. Goulart, A. Bemporad & S. Boyd (2020), *OSQP: An Operator
    ///   Splitting Solver for Quadratic Programs*, Mathematical Programming Computation 12(4),
    ///   637–672.
    /// - D. Ruiz (2001), *A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in
    ///   Matrices*, Technical Report RAL-TR-2001-034.
    pub fn setup(
        client: &Client,
        p: &CsrMatrix<F>,
        q: &DeviceVec<F>,
        a: &CsrMatrix<F>,
        l: &DeviceVec<F>,
        u: &DeviceVec<F>,
        config: AdmmQpConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "setup")?;
        config.validate()?;
        let n = p.nrows();
        let m = a.nrows();
        if p.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AdmmQpSolver::setup (P must be square)",
                expected: n,
                actual: p.ncols(),
            });
        }
        if a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AdmmQpSolver::setup (A ncols)",
                expected: n,
                actual: a.ncols(),
            });
        }
        if q.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AdmmQpSolver::setup (q)",
                expected: n,
                actual: q.len(),
            });
        }
        if l.len() != m || u.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AdmmQpSolver::setup (l/u)",
                expected: m,
                actual: l.len().max(u.len()),
            });
        }

        let p_raw = HostCsr::from_device(client, p)?;
        let p_orig_host = canonicalize_symmetric_p(&p_raw);
        let a_orig_host = HostCsr::from_device(client, a)?;

        // Rebuild canonical full symmetric P on GPU so SpMV P*x is exact even if user passed triangle.
        let p_rp: Vec<i32> = p_orig_host.row_ptr.iter().map(|&v| v as i32).collect();
        let p_ci: Vec<i32> = p_orig_host.col_idx.iter().map(|&v| v as i32).collect();
        let p_vs: Vec<F> = p_orig_host
            .vals
            .iter()
            .map(|&v| f_from_f64::<F>(v))
            .collect();
        let p_orig = CsrMatrix::from_host(client, n, n, &p_rp, &p_ci, &p_vs)?;

        let a_rp: Vec<i32> = a_orig_host.row_ptr.iter().map(|&v| v as i32).collect();
        let a_ci: Vec<i32> = a_orig_host.col_idx.iter().map(|&v| v as i32).collect();
        let a_vs: Vec<F> = a_orig_host
            .vals
            .iter()
            .map(|&v| f_from_f64::<F>(v))
            .collect();
        let a_orig = CsrMatrix::from_host(client, m, n, &a_rp, &a_ci, &a_vs)?;
        let at_orig = if m > 0 && n > 0 {
            csr_transpose(client, &a_orig)?
        } else {
            CsrMatrix::from_host(client, n, m, &vec![0i32; n + 1], &[], &[])?
        };

        let q_host: Vec<f64> = q.to_vec(client)?.into_iter().map(f_to_f64).collect();
        let l_orig_host: Vec<f64> = l.to_vec(client)?.into_iter().map(f_to_f64).collect();
        let u_orig_host: Vec<f64> = u.to_vec(client)?.into_iter().map(f_to_f64).collect();

        let ctypes = classify_constraints(&l_orig_host, &u_orig_host)?;

        let (d_host, e_host, c_scale, p_bar_host, a_bar_host) =
            ruiz_equilibrate_qp(&p_orig_host, &a_orig_host, &q_host, config.scaling_iters);
        let c_inv_scale = 1.0 / c_scale;

        let d_dev = DeviceVec::from_slice(
            client,
            &d_host
                .iter()
                .map(|&v| f_from_f64::<F>(v))
                .collect::<Vec<F>>(),
        );
        let d_inv_dev = DeviceVec::from_slice(
            client,
            &d_host
                .iter()
                .map(|&v| f_from_f64::<F>(1.0 / v))
                .collect::<Vec<F>>(),
        );
        let e_dev = DeviceVec::from_slice(
            client,
            &e_host
                .iter()
                .map(|&v| f_from_f64::<F>(v))
                .collect::<Vec<F>>(),
        );
        let e_inv_dev = DeviceVec::from_slice(
            client,
            &e_host
                .iter()
                .map(|&v| f_from_f64::<F>(1.0 / v))
                .collect::<Vec<F>>(),
        );

        let mut q_orig = DeviceVec::<F>::zeros(client, n);
        q_orig.copy_from(client, q)?;

        let mut q_bar = DeviceVec::<F>::zeros(client, n);
        launch_scaled_mul_vec(
            client,
            &d_dev,
            &q_orig,
            &mut q_bar,
            f_from_f64::<F>(c_scale),
        );

        let l_bar = DeviceVec::<F>::zeros(client, m);
        let u_bar = DeviceVec::<F>::zeros(client, m);
        if m > 0 {
            let (cc1, cd1) = launch_config_1d(m);
            let (cc2, cd2) = launch_config_1d(m);
            let inf_thresh = f_from_f64::<F>(QP_INFTY);
            let inf_clamp = f_from_f64::<F>(1e30);
            unsafe {
                scale_bounds_kernel::launch_unchecked::<F>(
                    client,
                    cc1,
                    cd1,
                    e_dev.as_array_arg(),
                    l.as_array_arg(),
                    l_bar.as_array_arg(),
                    InputScalar::new(inf_thresh, F::elem_type_native()),
                    InputScalar::new(inf_clamp, F::elem_type_native()),
                    m as u32,
                );
                scale_bounds_kernel::launch_unchecked::<F>(
                    client,
                    cc2,
                    cd2,
                    e_dev.as_array_arg(),
                    u.as_array_arg(),
                    u_bar.as_array_arg(),
                    InputScalar::new(inf_thresh, F::elem_type_native()),
                    InputScalar::new(inf_clamp, F::elem_type_native()),
                    m as u32,
                );
            }
        }

        let rho_scalar = config.rho.clamp(config.rho_min, config.rho_max);
        let (rho_vec, rho_inv_vec, diag_shift) = build_rho_vectors(
            client,
            rho_scalar,
            config.rho_min,
            config.rho_max,
            &ctypes,
            n,
        );

        // Build base SQD KKT CSR matrix and perform symbolic + initial numeric SparseLdlt.
        let kkt_base = build_kkt_base_csr(client, &p_bar_host, &a_bar_host, config.sigma)?;
        let ldlt_cfg = LdltConfig {
            zero_pivot_tol: 1e-13,
            ..LdltConfig::default()
        };
        let mut kkt_solver = SparseLdlt::analyze_csr_with_config(
            client,
            &kkt_base,
            config.ordering.clone(),
            ldlt_cfg,
        )?;
        kkt_solver.factorize_shifted_diag(client, &kkt_base, &diag_shift)?;

        Ok(Self {
            n,
            m,
            config,
            p_orig,
            a_orig,
            at_orig,
            p_orig_host,
            a_orig_host,
            q_orig,
            l_orig_host,
            u_orig_host,
            d_dev,
            d_inv_dev,
            e_dev,
            e_inv_dev,
            c_scale,
            c_inv_scale,
            q_bar,
            l_bar,
            u_bar,
            kkt_base,
            kkt_solver,
            ctypes,
            rho_scalar,
            rho_vec,
            rho_inv_vec,
            diag_shift,
            x_bar: DeviceVec::zeros(client, n),
            z_bar: DeviceVec::zeros(client, m),
            y_bar: DeviceVec::zeros(client, m),
            kkt_rhs: DeviceVec::zeros(client, n + m),
            kkt_sol: DeviceVec::zeros(client, n + m),
            x_unscaled: DeviceVec::zeros(client, n),
            z_unscaled: DeviceVec::zeros(client, m),
            y_unscaled: DeviceVec::zeros(client, m),
            x_prev_unscaled: DeviceVec::zeros(client, n),
            y_prev_unscaled: DeviceVec::zeros(client, m),
            delta_x: DeviceVec::zeros(client, n),
            delta_y: DeviceVec::zeros(client, m),
            ax_buf: DeviceVec::zeros(client, m),
            px_buf: DeviceVec::zeros(client, n),
            aty_buf: DeviceVec::zeros(client, n),
            r_prim_buf: DeviceVec::zeros(client, m),
            r_dual_buf: DeviceVec::zeros(client, n),
        })
    }

    /// Return the number of primal decision variables `n`.
    ///
    /// # Returns
    /// The primal dimension `n`.
    #[inline]
    pub fn num_vars(&self) -> usize {
        self.n
    }

    /// Return the number of linear constraints `m`.
    ///
    /// # Returns
    /// The constraint dimension `m`.
    #[inline]
    pub fn num_constraints(&self) -> usize {
        self.m
    }

    /// Warm-start the internal ADMM state from unscaled primal `x0` and/or dual `y0` iterates
    /// with zero KKT refactorization.
    ///
    /// Transforms `x0` into scaled coordinates `x̄ = D⁻¹ x₀`, `z̄ = E (A x₀)` and `y0` into
    /// `ȳ = c E⁻¹ y₀` on GPU. Passing `None` leaves the corresponding component unchanged.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `x0`: Optional unscaled primal warm-start vector of length `self.num_vars()`.
    /// - `y0`: Optional unscaled dual multiplier warm-start vector of length
    ///   `self.num_constraints()`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x0` does not have length `n` or `y0`
    ///   does not have length `m`.
    /// - Propagates any GPU SpMV error when computing `A x₀`.
    pub fn warm_start(
        &mut self,
        client: &Client,
        x0: Option<&DeviceVec<F>>,
        y0: Option<&DeviceVec<F>>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "warm_start")?;
        if let Some(x) = x0 {
            if x.len() != self.n {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "AdmmQpSolver::warm_start (x0)",
                    expected: self.n,
                    actual: x.len(),
                });
            }
            // x_bar = D^{-1} x
            launch_mul_vec(client, &self.d_inv_dev, x, &mut self.x_bar);
            // z_bar = E (A x)
            if self.m > 0 {
                csr_spmv_op(
                    client,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &self.a_orig,
                    x,
                    F::new(0.0),
                    &mut self.ax_buf,
                )?;
                launch_mul_vec(client, &self.e_dev, &self.ax_buf, &mut self.z_bar);
            }
        }
        if let Some(y) = y0 {
            if y.len() != self.m {
                return Err(LibreSparseError::DimensionMismatch {
                    context: "AdmmQpSolver::warm_start (y0)",
                    expected: self.m,
                    actual: y.len(),
                });
            }
            // y_bar = c * E^{-1} y
            if self.m > 0 {
                launch_scaled_mul_vec(
                    client,
                    &self.e_inv_dev,
                    y,
                    &mut self.y_bar,
                    f_from_f64::<F>(self.c_scale),
                );
            }
        }
        Ok(())
    }

    /// Reset internal primal, slack, and dual ADMM iterates (`x̄`, `z̄`, `ȳ`) to zero on GPU
    /// without re-factorizing the KKT matrix.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    pub fn reset_state(&mut self, client: &Client) {
        self.x_bar.fill_zero(client);
        self.z_bar.fill_zero(client);
        self.y_bar.fill_zero(client);
    }

    /// Update the linear cost vector `q` on GPU with **zero KKT refactorization**.
    ///
    /// Re-scales `q̄ = c D q` using the cached Ruiz equilibration factors, making repeated
    /// parametric solves in rolling-horizon MPC and SQP loops inexpensive.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `new_q`: New unscaled linear cost vector of length `self.num_vars()`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `new_q.len() != self.num_vars()`.
    /// - Propagates any GPU device-copy error.
    pub fn update_q(&mut self, client: &Client, new_q: &DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_q")?;
        if new_q.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AdmmQpSolver::update_q",
                expected: self.n,
                actual: new_q.len(),
            });
        }
        self.q_orig.copy_from(client, new_q)?;
        launch_scaled_mul_vec(
            client,
            &self.d_dev,
            &self.q_orig,
            &mut self.q_bar,
            f_from_f64::<F>(self.c_scale),
        );
        Ok(())
    }

    /// Update the lower and upper constraint bounds `(l, u)` on GPU.
    ///
    /// Performs **zero KKT refactorization** whenever per-constraint classifications
    /// (equality vs. inequality vs. loose) remain unchanged. If any constraint changes type,
    /// automatically updates `ρ_i` and re-factorizes the diagonal shift via zero-reanalysis
    /// [`SparseLdlt::factorize_shifted_diag`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `new_l`: New unscaled lower bound vector of length `self.num_constraints()`.
    /// - `new_u`: New unscaled upper bound vector of length `self.num_constraints()`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `new_l.len() != m` or `new_u.len() != m`.
    /// - [`LibreSparseError::InvalidConfig`] if any constraint has inconsistent bounds
    ///   (`new_l[i] > new_u[i] + 1e-12`).
    /// - Propagates any [`SparseLdlt`] numeric refactorization or GPU transfer error.
    pub fn update_bounds(
        &mut self,
        client: &Client,
        new_l: &DeviceVec<F>,
        new_u: &DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_bounds")?;
        if new_l.len() != self.m || new_u.len() != self.m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AdmmQpSolver::update_bounds",
                expected: self.m,
                actual: new_l.len().max(new_u.len()),
            });
        }
        self.l_orig_host = new_l.to_vec(client)?.into_iter().map(f_to_f64).collect();
        self.u_orig_host = new_u.to_vec(client)?.into_iter().map(f_to_f64).collect();
        let new_ctypes = classify_constraints(&self.l_orig_host, &self.u_orig_host)?;

        if self.m > 0 {
            let (cc1, cd1) = launch_config_1d(self.m);
            let (cc2, cd2) = launch_config_1d(self.m);
            let inf_thresh = f_from_f64::<F>(QP_INFTY);
            let inf_clamp = f_from_f64::<F>(1e30);
            unsafe {
                scale_bounds_kernel::launch_unchecked::<F>(
                    client,
                    cc1,
                    cd1,
                    self.e_dev.as_array_arg(),
                    new_l.as_array_arg(),
                    self.l_bar.as_array_arg(),
                    InputScalar::new(inf_thresh, F::elem_type_native()),
                    InputScalar::new(inf_clamp, F::elem_type_native()),
                    self.m as u32,
                );
                scale_bounds_kernel::launch_unchecked::<F>(
                    client,
                    cc2,
                    cd2,
                    self.e_dev.as_array_arg(),
                    new_u.as_array_arg(),
                    self.u_bar.as_array_arg(),
                    InputScalar::new(inf_thresh, F::elem_type_native()),
                    InputScalar::new(inf_clamp, F::elem_type_native()),
                    self.m as u32,
                );
            }
        }

        if new_ctypes != self.ctypes {
            self.ctypes = new_ctypes;
            let (rv, rinv, ds) = build_rho_vectors(
                client,
                self.rho_scalar,
                self.config.rho_min,
                self.config.rho_max,
                &self.ctypes,
                self.n,
            );
            self.rho_vec = rv;
            self.rho_inv_vec = rinv;
            self.diag_shift = ds;
            self.kkt_solver
                .factorize_shifted_diag(client, &self.kkt_base, &self.diag_shift)?;
        }
        Ok(())
    }

    /// Solve the convex quadratic program on GPU using over-relaxed ADMM.
    ///
    /// ## Algorithm
    /// Runs up to `config.max_iters` zero-allocation, zero-SpMV over-relaxed ADMM iterations
    /// in Ruiz-equilibrated coordinates:
    /// 1. Assembles the `(n + m)` KKT right-hand side on GPU and solves the SQD KKT system via
    ///    the cached [`SparseLdlt`] factorization.
    /// 2. Applies fused GPU over-relaxed updates to `(x̄, z̄, ȳ)` using the zero-SpMV identity
    ///    `z̃ = z + R⁻¹(ν - y)` and box projection onto `[l̄, ū]`.
    /// 3. Every `config.check_interval` iterations (and on the final iteration), unscales
    ///    `(x, z, y)` and evaluates unscaled primal (`‖A x - z‖_∞`) and dual
    ///    (`‖P x + q + Aᵀ y‖_∞`) residuals, tests Farkas primal/dual infeasibility
    ///    certificates, and optionally adapts `ρ` with zero-reanalysis
    ///    [`SparseLdlt::factorize_shifted_diag`].
    /// 4. If `config.polish` is enabled and ADMM reached [`QpStatus::Solved`] or
    ///    [`QpStatus::SolvedInaccurate`], attempts active-set KKT polishing via [`SparseLdlt`]
    ///    plus [`SparseLdlt::solve_refined`], accepting the polished solution only when dual
    ///    signs are consistent and residuals improve (or match to machine precision).
    ///
    /// The internal scaled ADMM state `(x̄, z̄, ȳ)` persists after `solve` returns, so
    /// subsequent calls after [`Self::update_q`] or [`Self::update_bounds`] automatically
    /// warm-start unless [`Self::reset_state`] is called.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    ///
    /// # Returns
    /// An [`AdmmQpSolution`] containing unscaled GPU vectors `x`, `z`, `y`, and an
    /// [`AdmmQpReport`] with termination status, iteration count, `ρ` updates, objective
    /// value, residuals, and polishing flag.
    ///
    /// # Errors
    /// Propagates any [`SparseLdlt`] solve/refactorization, GPU SpMV, dot-product, or
    /// host-transfer error.
    ///
    /// # References
    /// - B. Stellato, G. Banjac, P. Goulart, A. Bemporad & S. Boyd (2020), *OSQP: An Operator
    ///   Splitting Solver for Quadratic Programs*, Mathematical Programming Computation 12(4),
    ///   637–672.
    /// - G. Banjac, P. Goulart, B. Stellato & S. Boyd (2019), *Infeasibility Detection in the
    ///   Alternating Direction Method of Multipliers for Convex Optimization*, Journal of
    ///   Optimization Theory and Applications 183, 490–519.
    pub fn solve(&mut self, client: &Client) -> Result<AdmmQpSolution<F>> {
        crate::context::require_float_support::<F>(client, "solve")?;
        if self.n == 0 {
            return Ok(AdmmQpSolution {
                x: DeviceVec::zeros(client, 0),
                z: DeviceVec::zeros(client, self.m),
                y: DeviceVec::zeros(client, self.m),
                report: AdmmQpReport {
                    status: QpStatus::Solved,
                    iterations: 0,
                    rho_updates: 0,
                    obj_val: 0.0,
                    prim_res: 0.0,
                    dual_res: 0.0,
                    polished: false,
                },
            });
        }

        let alpha = f_from_f64::<F>(self.config.alpha);
        let one_minus_alpha = f_from_f64::<F>(1.0 - self.config.alpha);
        let sigma = f_from_f64::<F>(self.config.sigma);

        let mut status = QpStatus::MaxItersReached;
        let mut iterations = 0usize;
        let mut rho_updates = 0usize;
        let mut prim_res = f64::INFINITY;
        let mut dual_res = f64::INFINITY;
        let mut obj_val = 0.0;

        let check_every = self.config.check_interval;

        for iter in 1..=self.config.max_iters {
            iterations = iter;
            let will_check = iter % check_every == 0 || iter == self.config.max_iters;

            // Snapshot previous unscaled (x, y) right before a check iteration so we can compute
            // exact Farkas ray increments delta_x = x^k - x^{k-1}, delta_y = y^k - y^{k-1}.
            if will_check {
                launch_mul_vec(client, &self.d_dev, &self.x_bar, &mut self.x_prev_unscaled);
                if self.m > 0 {
                    launch_scaled_mul_vec(
                        client,
                        &self.e_dev,
                        &self.y_bar,
                        &mut self.y_prev_unscaled,
                        f_from_f64::<F>(self.c_inv_scale),
                    );
                }
            }

            // 1. Build KKT RHS on GPU (zero host sync).
            {
                let (cc, cd) = launch_config_1d(self.n);
                unsafe {
                    admm_build_rhs_x_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        self.x_bar.as_array_arg(),
                        self.q_bar.as_array_arg(),
                        self.kkt_rhs.as_array_arg(),
                        InputScalar::new(sigma, F::elem_type_native()),
                        self.n as u32,
                    );
                }
            }
            if self.m > 0 {
                let (cc, cd) = launch_config_1d(self.m);
                unsafe {
                    admm_build_rhs_z_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        self.z_bar.as_array_arg(),
                        self.y_bar.as_array_arg(),
                        self.rho_inv_vec.as_array_arg(),
                        self.kkt_rhs.as_array_arg(),
                        self.n as u32,
                        self.m as u32,
                    );
                }
            }

            // 2. Solve SQD KKT system on GPU via cached SparseLdlt (zero host sync).
            self.kkt_solver
                .solve(client, &self.kkt_rhs, &mut self.kkt_sol)?;

            // 3. Fused over-relaxed primal x update + zero-SpMV slack z & dual y update.
            {
                let (cc, cd) = launch_config_1d(self.n);
                unsafe {
                    admm_update_x_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        self.kkt_sol.as_array_arg(),
                        self.x_bar.as_array_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(one_minus_alpha, F::elem_type_native()),
                        self.n as u32,
                    );
                }
            }
            if self.m > 0 {
                let (cc, cd) = launch_config_1d(self.m);
                unsafe {
                    admm_update_zy_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        self.kkt_sol.as_array_arg(),
                        self.rho_vec.as_array_arg(),
                        self.l_bar.as_array_arg(),
                        self.u_bar.as_array_arg(),
                        self.z_bar.as_array_arg(),
                        self.y_bar.as_array_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(one_minus_alpha, F::elem_type_native()),
                        self.n as u32,
                        self.m as u32,
                    );
                }
            }

            if !will_check {
                continue;
            }

            // Unscale x, z, y and compute unscaled residuals on GPU.
            let (rp, rd, eps_p, eps_d, p_scale, d_scale) = self.eval_unscaled_residuals(client)?;
            prim_res = rp;
            dual_res = rd;

            if rp <= eps_p && rd <= eps_d {
                status = QpStatus::Solved;
                break;
            }

            // Check Farkas primal/dual infeasibility certificates using delta_x, delta_y.
            if self.check_primal_infeasibility(client)? {
                status = QpStatus::PrimalInfeasible;
                break;
            }
            if self.check_dual_infeasibility(client)? {
                status = QpStatus::DualInfeasible;
                break;
            }

            // Adaptive rho update using Tier 15 zero-reanalysis factorize_shifted_diag.
            if self.config.adaptive_rho && self.m > 0 && iter < self.config.max_iters {
                let norm_p = rp / p_scale.max(1e-10);
                let norm_d = rd / d_scale.max(1e-10);
                if norm_p > 0.0 && norm_d > 0.0 && norm_p.is_finite() && norm_d.is_finite() {
                    let ratio = (norm_p / norm_d).sqrt();
                    let rho_new =
                        (self.rho_scalar * ratio).clamp(self.config.rho_min, self.config.rho_max);
                    let tol = self.config.adaptive_rho_tolerance.max(1.01);
                    if rho_new > self.rho_scalar * tol || rho_new < self.rho_scalar / tol {
                        self.rho_scalar = rho_new;
                        let (rv, rinv, ds) = build_rho_vectors(
                            client,
                            self.rho_scalar,
                            self.config.rho_min,
                            self.config.rho_max,
                            &self.ctypes,
                            self.n,
                        );
                        self.rho_vec = rv;
                        self.rho_inv_vec = rinv;
                        self.diag_shift = ds;
                        self.kkt_solver.factorize_shifted_diag(
                            client,
                            &self.kkt_base,
                            &self.diag_shift,
                        )?;
                        rho_updates += 1;
                    }
                }
            }

            if iter == self.config.max_iters && rp <= 10.0 * eps_p && rd <= 10.0 * eps_d {
                status = QpStatus::SolvedInaccurate;
            }
        }

        // Compute final unscaled solution & objective.
        let mut x_out = DeviceVec::<F>::zeros(client, self.n);
        let mut z_out = DeviceVec::<F>::zeros(client, self.m);
        let mut y_out = DeviceVec::<F>::zeros(client, self.m);
        x_out.copy_from(client, &self.x_unscaled)?;
        z_out.copy_from(client, &self.z_unscaled)?;
        y_out.copy_from(client, &self.y_unscaled)?;

        let mut polished = false;
        if self.config.polish
            && matches!(status, QpStatus::Solved | QpStatus::SolvedInaccurate)
            && let Ok(Some((xp, zp, yp, rp_pol, rd_pol))) =
                self.try_polish(client, &x_out, &y_out, prim_res, dual_res)
        {
            x_out = xp;
            z_out = zp;
            y_out = yp;
            prim_res = rp_pol;
            dual_res = rd_pol;
            polished = true;
            status = QpStatus::Solved;
            // Sync warm-start buffers to the polished solution.
            let _ = self.warm_start(client, Some(&x_out), Some(&y_out));
        }

        if matches!(
            status,
            QpStatus::Solved | QpStatus::SolvedInaccurate | QpStatus::MaxItersReached
        ) {
            obj_val = self.eval_objective(client, &x_out)?;
        } else if status == QpStatus::PrimalInfeasible {
            obj_val = f64::INFINITY;
        } else if status == QpStatus::DualInfeasible {
            obj_val = f64::NEG_INFINITY;
        }

        Ok(AdmmQpSolution {
            x: x_out,
            z: z_out,
            y: y_out,
            report: AdmmQpReport {
                status,
                iterations,
                rho_updates,
                obj_val,
                prim_res,
                dual_res,
                polished,
            },
        })
    }

    fn eval_unscaled_residuals(
        &mut self,
        client: &Client,
    ) -> Result<(f64, f64, f64, f64, f64, f64)> {
        // x = D x_bar, z = E^{-1} z_bar, y = c^{-1} E y_bar
        launch_mul_vec(client, &self.d_dev, &self.x_bar, &mut self.x_unscaled);
        if self.m > 0 {
            launch_mul_vec(client, &self.e_inv_dev, &self.z_bar, &mut self.z_unscaled);
            launch_scaled_mul_vec(
                client,
                &self.e_dev,
                &self.y_bar,
                &mut self.y_unscaled,
                f_from_f64::<F>(self.c_inv_scale),
            );
        }

        // Primal residual: r_prim = A x - z
        let (prim_res, prim_scale) = if self.m > 0 {
            csr_spmv_op(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                &self.a_orig,
                &self.x_unscaled,
                F::new(0.0),
                &mut self.ax_buf,
            )?;
            launch_sub_vec(client, &self.ax_buf, &self.z_unscaled, &mut self.r_prim_buf);
            let rp = f_to_f64(inf_norm(client, &self.r_prim_buf)?.to_host(client)?);
            let ax_inf = f_to_f64(inf_norm(client, &self.ax_buf)?.to_host(client)?);
            let z_inf = f_to_f64(inf_norm(client, &self.z_unscaled)?.to_host(client)?);
            (rp, ax_inf.max(z_inf))
        } else {
            (0.0, 0.0)
        };

        // Dual residual: r_dual = P x + q + A^T y
        csr_spmv_op(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.p_orig,
            &self.x_unscaled,
            F::new(0.0),
            &mut self.px_buf,
        )?;
        if self.m > 0 {
            csr_spmv_op(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                &self.at_orig,
                &self.y_unscaled,
                F::new(0.0),
                &mut self.aty_buf,
            )?;
        } else {
            self.aty_buf.fill_zero(client);
        }
        launch_sum3_vec(
            client,
            &self.px_buf,
            &self.q_orig,
            &self.aty_buf,
            &mut self.r_dual_buf,
        );

        let dual_res = f_to_f64(inf_norm(client, &self.r_dual_buf)?.to_host(client)?);
        let px_inf = f_to_f64(inf_norm(client, &self.px_buf)?.to_host(client)?);
        let aty_inf = f_to_f64(inf_norm(client, &self.aty_buf)?.to_host(client)?);
        let q_inf = f_to_f64(inf_norm(client, &self.q_orig)?.to_host(client)?);
        let dual_scale = px_inf.max(aty_inf).max(q_inf);

        let eps_p = self.config.eps_abs + self.config.eps_rel * prim_scale;
        let eps_d = self.config.eps_abs + self.config.eps_rel * dual_scale;

        Ok((prim_res, dual_res, eps_p, eps_d, prim_scale, dual_scale))
    }

    fn eval_objective(&mut self, client: &Client, x: &DeviceVec<F>) -> Result<f64> {
        csr_spmv_op(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.p_orig,
            x,
            F::new(0.0),
            &mut self.px_buf,
        )?;
        let xpx = f_to_f64(dot(client, x, &self.px_buf)?.to_host(client)?);
        let qx = f_to_f64(dot(client, &self.q_orig, x)?.to_host(client)?);
        Ok(0.5 * xpx + qx)
    }

    /// Farkas primal infeasibility certificate check on `δy = y^k - y^(k-1)`.
    fn check_primal_infeasibility(&mut self, client: &Client) -> Result<bool> {
        if self.m == 0 {
            return Ok(false);
        }
        launch_sub_vec(
            client,
            &self.y_unscaled,
            &self.y_prev_unscaled,
            &mut self.delta_y,
        );
        let dy_inf = f_to_f64(inf_norm(client, &self.delta_y)?.to_host(client)?);
        if dy_inf <= 1e-12 || !dy_inf.is_finite() {
            return Ok(false);
        }

        csr_spmv_op(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.at_orig,
            &self.delta_y,
            F::new(0.0),
            &mut self.aty_buf,
        )?;
        let at_dy_inf = f_to_f64(inf_norm(client, &self.aty_buf)?.to_host(client)?);
        if at_dy_inf > self.config.eps_prim_inf * dy_inf {
            return Ok(false);
        }

        // Compute u^T (dy)_+ + l^T (dy)_- carefully ignoring zero entries.
        let dy_host: Vec<f64> = self
            .delta_y
            .to_vec(client)?
            .into_iter()
            .map(f_to_f64)
            .collect();
        let mut support = 0.0_f64;
        for (i, &v) in dy_host.iter().enumerate().take(self.m) {
            if v > 1e-15 * dy_inf {
                if self.u_orig_host[i] >= QP_INFTY || !self.u_orig_host[i].is_finite() {
                    return Ok(false);
                }
                support += self.u_orig_host[i] * v;
            } else if v < -1e-15 * dy_inf {
                if self.l_orig_host[i] <= -QP_INFTY || !self.l_orig_host[i].is_finite() {
                    return Ok(false);
                }
                support += self.l_orig_host[i] * v;
            }
        }
        Ok(support < -self.config.eps_prim_inf * dy_inf)
    }

    /// Farkas dual infeasibility certificate check on δx = x^(k) − x^(k−1).
    fn check_dual_infeasibility(&mut self, client: &Client) -> Result<bool> {
        launch_sub_vec(
            client,
            &self.x_unscaled,
            &self.x_prev_unscaled,
            &mut self.delta_x,
        );
        let dx_inf = f_to_f64(inf_norm(client, &self.delta_x)?.to_host(client)?);
        if dx_inf <= 1e-12 || !dx_inf.is_finite() {
            return Ok(false);
        }

        let q_dx = f_to_f64(dot(client, &self.q_orig, &self.delta_x)?.to_host(client)?);
        if q_dx >= -self.config.eps_dual_inf * dx_inf {
            return Ok(false);
        }

        csr_spmv_op(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.p_orig,
            &self.delta_x,
            F::new(0.0),
            &mut self.px_buf,
        )?;
        let p_dx_inf = f_to_f64(inf_norm(client, &self.px_buf)?.to_host(client)?);
        if p_dx_inf > self.config.eps_dual_inf * dx_inf {
            return Ok(false);
        }

        if self.m > 0 {
            csr_spmv_op(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                &self.a_orig,
                &self.delta_x,
                F::new(0.0),
                &mut self.ax_buf,
            )?;
            let a_dx_host: Vec<f64> = self
                .ax_buf
                .to_vec(client)?
                .into_iter()
                .map(f_to_f64)
                .collect();
            let tol = self.config.eps_dual_inf * dx_inf;
            for (i, &v) in a_dx_host.iter().enumerate().take(self.m) {
                if self.u_orig_host[i] < QP_INFTY && self.u_orig_host[i].is_finite() && v > tol {
                    return Ok(false);
                }
                if self.l_orig_host[i] > -QP_INFTY && self.l_orig_host[i].is_finite() && v < -tol {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Active-set KKT solution polishing via [`SparseLdlt`] + iterative refinement.
    fn try_polish(
        &mut self,
        client: &Client,
        x_admm: &DeviceVec<F>,
        y_admm: &DeviceVec<F>,
        admm_prim_res: f64,
        admm_dual_res: f64,
    ) -> Result<Option<PolishedSolution<F>>> {
        let y_host: Vec<f64> = y_admm.to_vec(client)?.into_iter().map(f_to_f64).collect();
        let q_host: Vec<f64> = self
            .q_orig
            .to_vec(client)?
            .into_iter()
            .map(f_to_f64)
            .collect();
        let _ = x_admm;

        // Identify active constraints (equalities + lower-active y < -tol + upper-active y > tol).
        let active_tol = 1e-8_f64;
        let mut active_rows: Vec<(usize, f64, i8)> = Vec::new(); // (row, rhs_val, sign: -1 lower, +1 upper, 0 eq)
        for (i, &yi) in y_host.iter().enumerate().take(self.m) {
            match self.ctypes[i] {
                ConstraintType::Loose => {}
                ConstraintType::Equality => {
                    active_rows.push((i, self.l_orig_host[i], 0));
                }
                ConstraintType::Inequality => {
                    let lo_fin = self.l_orig_host[i] > -QP_INFTY && self.l_orig_host[i].is_finite();
                    let hi_fin = self.u_orig_host[i] < QP_INFTY && self.u_orig_host[i].is_finite();
                    if lo_fin && yi < -active_tol {
                        active_rows.push((i, self.l_orig_host[i], -1));
                    } else if hi_fin && yi > active_tol {
                        active_rows.push((i, self.u_orig_host[i], 1));
                    }
                }
            }
        }

        let n = self.n;
        let ma = active_rows.len();
        let dim = n + ma;
        let delta = self.config.polish_delta.max(1e-12);

        // Build unregularized active KKT matrix `K_exact` (for IR) and regularized `K_reg` (for LDL^T).
        let mut at_active: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (ai, &(row, _, _)) in active_rows.iter().enumerate() {
            for idx in self.a_orig_host.row_ptr[row]..self.a_orig_host.row_ptr[row + 1] {
                let c = self.a_orig_host.col_idx[idx];
                at_active[c].push((n + ai, self.a_orig_host.vals[idx]));
            }
        }

        let mut rp = Vec::with_capacity(dim + 1);
        let mut ci = Vec::new();
        let mut vals_exact = Vec::new();
        let mut vals_reg = Vec::new();
        rp.push(0i32);

        for (r, at_row) in at_active.iter().enumerate().take(n) {
            let mut entries: Vec<(usize, f64)> = Vec::new();
            let mut saw_diag = false;
            for idx in self.p_orig_host.row_ptr[r]..self.p_orig_host.row_ptr[r + 1] {
                let c = self.p_orig_host.col_idx[idx];
                if c == r {
                    saw_diag = true;
                }
                entries.push((c, self.p_orig_host.vals[idx]));
            }
            if !saw_diag {
                entries.push((r, 0.0));
            }
            entries.extend_from_slice(at_row);
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                ci.push(c as i32);
                vals_exact.push(f_from_f64::<F>(v));
                vals_reg.push(f_from_f64::<F>(if c == r { v + delta } else { v }));
            }
            rp.push(ci.len() as i32);
        }

        for (ai, &(row, _, _)) in active_rows.iter().enumerate() {
            let mut entries: Vec<(usize, f64)> = Vec::new();
            for idx in self.a_orig_host.row_ptr[row]..self.a_orig_host.row_ptr[row + 1] {
                entries.push((self.a_orig_host.col_idx[idx], self.a_orig_host.vals[idx]));
            }
            entries.push((n + ai, 0.0));
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                ci.push(c as i32);
                vals_exact.push(f_from_f64::<F>(v));
                vals_reg.push(f_from_f64::<F>(if c == n + ai { -delta } else { v }));
            }
            rp.push(ci.len() as i32);
        }

        let k_exact = CsrMatrix::<F>::from_host(client, dim, dim, &rp, &ci, &vals_exact)?;
        let k_reg = CsrMatrix::<F>::from_host(client, dim, dim, &rp, &ci, &vals_reg)?;

        let mut rhs_h = Vec::with_capacity(dim);
        for &qv in &q_host {
            rhs_h.push(f_from_f64::<F>(-qv));
        }
        for &(_, bv, _) in &active_rows {
            rhs_h.push(f_from_f64::<F>(bv));
        }
        let rhs_dev = DeviceVec::from_slice(client, &rhs_h);
        let mut sol_dev = DeviceVec::<F>::zeros(client, dim);

        let ldlt_cfg = LdltConfig {
            zero_pivot_tol: 1e-12,
            ..LdltConfig::default()
        };
        let mut pol_solver = match SparseLdlt::analyze_csr_with_config(
            client,
            &k_reg,
            self.config.ordering.clone(),
            ldlt_cfg,
        ) {
            Ok(s) => s,
            Err(_) => return Ok(None),
        };
        if pol_solver.factorize(client, &k_reg).is_err() {
            return Ok(None);
        }

        let ir_cfg = IrConfig {
            max_steps: self.config.polish_refine_iter.max(1),
            rtol: 1e-13,
        };
        let _ = pol_solver.solve_refined(client, &k_exact, &rhs_dev, &mut sol_dev, &ir_cfg)?;

        let sol_h: Vec<f64> = sol_dev.to_vec(client)?.into_iter().map(f_to_f64).collect();
        if sol_h.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }

        let x_pol_f: Vec<F> = sol_h[..n].iter().map(|&v| f_from_f64::<F>(v)).collect();
        let x_pol = DeviceVec::from_slice(client, &x_pol_f);

        // Reconstruct full y_pol and verify dual sign consistency.
        let mut y_pol_h = vec![0.0_f64; self.m];
        for (ai, &(row, _, sign)) in active_rows.iter().enumerate() {
            let yi = sol_h[n + ai];
            // Check dual feasibility (allow small numerical tolerance).
            if sign < 0 && yi > 1e-6 {
                return Ok(None);
            }
            if sign > 0 && yi < -1e-6 {
                return Ok(None);
            }
            y_pol_h[row] = yi;
        }
        let y_pol = DeviceVec::from_slice(
            client,
            &y_pol_h
                .iter()
                .map(|&v| f_from_f64::<F>(v))
                .collect::<Vec<F>>(),
        );

        // Compute z_pol = A x_pol and check box feasibility & KKT residuals.
        let mut ax_pol = DeviceVec::<F>::zeros(client, self.m);
        if self.m > 0 {
            csr_spmv_op(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                &self.a_orig,
                &x_pol,
                F::new(0.0),
                &mut ax_pol,
            )?;
        }
        let ax_pol_h: Vec<f64> = ax_pol.to_vec(client)?.into_iter().map(f_to_f64).collect();
        let mut z_pol_h = vec![0.0_f64; self.m];
        let mut prim_res_pol = 0.0_f64;
        for i in 0..self.m {
            let mut zi = ax_pol_h[i];
            if self.l_orig_host[i] > -QP_INFTY && zi < self.l_orig_host[i] {
                zi = self.l_orig_host[i];
            }
            if self.u_orig_host[i] < QP_INFTY && zi > self.u_orig_host[i] {
                zi = self.u_orig_host[i];
            }
            z_pol_h[i] = zi;
            prim_res_pol = prim_res_pol.max((ax_pol_h[i] - zi).abs());
        }
        let z_pol = DeviceVec::from_slice(
            client,
            &z_pol_h
                .iter()
                .map(|&v| f_from_f64::<F>(v))
                .collect::<Vec<F>>(),
        );

        // Dual residual P x_pol + q + A^T y_pol
        csr_spmv_op(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.p_orig,
            &x_pol,
            F::new(0.0),
            &mut self.px_buf,
        )?;
        if self.m > 0 {
            csr_spmv_op(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                &self.at_orig,
                &y_pol,
                F::new(0.0),
                &mut self.aty_buf,
            )?;
        } else {
            self.aty_buf.fill_zero(client);
        }
        launch_sum3_vec(
            client,
            &self.px_buf,
            &self.q_orig,
            &self.aty_buf,
            &mut self.r_dual_buf,
        );
        let dual_res_pol = f_to_f64(inf_norm(client, &self.r_dual_buf)?.to_host(client)?);

        // Accept polished solution if it improves (or matches to machine precision) both residuals.
        let admm_max = admm_prim_res.max(admm_dual_res);
        let pol_max = prim_res_pol.max(dual_res_pol);
        if pol_max <= admm_max + 1e-12 && prim_res_pol <= admm_prim_res.max(1e-8) {
            Ok(Some((x_pol, z_pol, y_pol, prim_res_pol, dual_res_pol)))
        } else {
            Ok(None)
        }
    }
}
