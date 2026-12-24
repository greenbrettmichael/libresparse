//! GPU Nonlinear Least-Squares Solvers (**Levenberg–Marquardt** & **Trust-Region Dogleg**)
//! with built-in GPU IRLS robust loss kernels, Jacobi column scaling, and pluggable linear
//! subproblem backends.
//!
//! Solves nonlinear least-squares problems of the form:
//!
//! ```text
//! min_{x ∈ ℝⁿ}  ½ ∑_{b=0}^{B-1} ρ(‖r_b(x)‖₂²)
//! ```
//!
//! where `r(x) ∈ ℝᵐ` is partitioned into `B = m / k` residual blocks of size `k ≥ 1` and
//! `ρ(·)` is a [`RobustLoss`] function (`Trivial`, `Huber`, `Cauchy`, `SoftL1`, `Arctan`,
//! or `Tukey`) handled via GPU Iteratively Reweighted Least Squares (IRLS).
//!
//! ## Pluggable Linear Subproblem Backends
//! - [`NllsLinearSolver::DenseCholesky`]: GPU `gemm` normal equations + `potrf`/`potrs_vec`.
//! - [`NllsLinearSolver::DenseQr`]: GPU augmented Householder QR ([`qr_solve`]).
//! - [`NllsLinearSolver::SparseCholesky`]: Cached GPU [`CsrTransposePlan`] +
//!   [`CsrSpgemmPlan`] + zero-reanalysis [`SparseCholesky::factorize_shifted_diag`].
//! - [`NllsLinearSolver::SparseQr`]: Augmented GPU [`SparseQr`] least squares.
//! - [`NllsLinearSolver::Lsqr`] / [`NllsLinearSolver::Lsmr`]: Matrix-free damped Krylov
//!   solvers ([`LsqrSolver`] / [`LsmrSolver`]).
//! - [`BlockSchurMethod`] (`DenseSchur`, `SparseSchur`, `IterativeSchur`) via
//!   [`BlockSchurEliminator`] for Ceres-style Bundle Adjustment and SLAM normal equations.
//!
//! ## Typical Applications
//! Bundle adjustment and visual/LiDAR SLAM, camera calibration, pose-graph optimization,
//! nonlinear curve/model fitting with outlier rejection, inverse kinematics, and parameter
//! estimation in scientific and engineering models.
//!
//! ## References
//! - J. Nocedal & S. J. Wright (2006), *Numerical Optimization* (2nd ed.), Chapters 4 & 10,
//!   Springer.
//! - K. Madsen, H. B. Nielsen & O. Tingleff (2004), *Methods for Non-Linear Least Squares
//!   Problems* (2nd ed.), Technical University of Denmark.
//! - M. J. D. Powell (1970), *A New Algorithm for Unconstrained Optimization*, Nonlinear
//!   Programming, Academic Press.
//! - B. Triggs, P. F. McLauchlan, R. I. Hartley & A. W. Fitzgibbon (2000), *Bundle
//!   Adjustment — A Modern Synthesis*, Vision Algorithms: Theory and Practice, LNCS 1883.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::JacobiPreconditioner;
use crate::blas1::{axpby, dot, nrm2, scal};
use crate::blas2::gemv;
use crate::blas3::gemm;
use crate::cholesky::{potrf, potrs_vec};
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::krylov_ext::{LsmrSolver, LsqrSolver};
use crate::ordering::Ordering;
use crate::pcg::{IdentityPreconditioner, IterativeConfig, pcg_solve};
use crate::qr::qr_solve;
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_qr::SparseQr;
use crate::spgemm::CsrSpgemmPlan;
use crate::spmm::{CsrTransposePlan, csr_spmv_op};
use crate::spmv::csr_spmv;
use crate::traits::RectangularOperator;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};
use crate::vbsr::{BlockSchurEliminator, SchurCsrPlan, VbsrMatrix};

// ============================================================================
// GPU Helper Kernels (IRLS Robust Loss, Column Norms, Diagonal Damping)
// ============================================================================

/// Robust loss code constants passed into GPU kernels.
const LOSS_TRIVIAL: u32 = 0;
const LOSS_HUBER: u32 = 1;
const LOSS_CAUCHY: u32 = 2;
const LOSS_SOFT_L1: u32 = 3;
const LOSS_ARCTAN: u32 = 4;
const LOSS_TUKEY: u32 = 5;

/// SPIR-V `f64`-safe natural logarithm for `x >= 1` using exact power-of-two range reduction
/// and degree-19 `atanh` series (full 53-bit IEEE `f64` accuracy using only `+,-,*,/,sqrt`).
#[cube]
fn ln_ge_one<F: Float + CubeElement>(x: F, ln2: F) -> F {
    let one = F::new(1.0);
    let two = F::new(2.0);
    let half = F::new(0.5);
    let sixteen = F::new(16.0);
    let inv16 = F::new(0.0625);
    let mut t = x;
    let mut k = F::new(0.0);
    let mut guard: u32 = 0u32;
    while t >= sixteen && guard < 260u32 {
        t *= inv16;
        k += F::new(4.0);
        guard += 1u32;
    }
    let mut guard2: u32 = 0u32;
    while t >= two && guard2 < 8u32 {
        t *= half;
        k += one;
        guard2 += 1u32;
    }
    let sqrt2 = F::sqrt(two);
    if t > sqrt2 {
        t *= half;
        k += one;
    }
    let z = (t - one) / (t + one);
    let z2 = z * z;
    let mut p = one / F::new(19.0);
    p = p * z2 + one / F::new(17.0);
    p = p * z2 + one / F::new(15.0);
    p = p * z2 + one / F::new(13.0);
    p = p * z2 + one / F::new(11.0);
    p = p * z2 + one / F::new(9.0);
    p = p * z2 + one / F::new(7.0);
    p = p * z2 + one / F::new(5.0);
    p = p * z2 + one / F::new(3.0);
    p = p * z2 + one;
    k * ln2 + two * z * p
}

/// SPIR-V `f64`-safe arctangent for `u >= 0` using reciprocal + triple half-angle reduction
/// and degree-15 alternating Taylor series (full 53-bit IEEE `f64` accuracy).
#[cube]
fn atan_nonneg<F: Float + CubeElement>(u: F, half_pi: F) -> F {
    let one = F::new(1.0);
    let inverted = u > one;
    let v0 = if inverted { one / u } else { u };
    let v1 = v0 / (one + F::sqrt(one + v0 * v0));
    let v2 = v1 / (one + F::sqrt(one + v1 * v1));
    let v3 = v2 / (one + F::sqrt(one + v2 * v2));
    let w = v3 * v3;
    let mut p = -one / F::new(15.0);
    p = p * w + one / F::new(13.0);
    p = p * w - one / F::new(11.0);
    p = p * w + one / F::new(9.0);
    p = p * w - one / F::new(7.0);
    p = p * w + one / F::new(5.0);
    p = p * w - one / F::new(3.0);
    p = p * w + one;
    let ang = F::new(8.0) * v3 * p;
    if inverted { half_pi - ang } else { ang }
}

/// Compute per-block robust loss `(1/2) ρ(s_b)` and per-element IRLS scale factors
/// `w_i = √(ρ'(s_b))` where `s_b = Σ_{j=0}^{k−1} r_{b·k + j}²`, while fusing
/// the workgroup tree reduction of `Σ_b (1/2) ρ(s_b)` directly into shared memory.
///
/// Uses `#[comptime]` specialization on `loss_kind` (zero runtime branching) and
/// `use_native_transcendentals` (hardware `ln`/`atan` on `f32`, SPIR-V-safe 53-bit
/// arithmetic+`sqrt` polynomials on `f64`).
#[cube(launch_unchecked)]
fn irls_robust_loss_kernel<F: Float + CubeElement>(
    r: &Array<F>,
    out_partial_costs: &mut Array<F>,
    out_sqrt_w: &mut Array<F>,
    num_blocks: u32,
    block_size: u32,
    delta_sq: F,
    ln2: F,
    half_pi: F,
    #[comptime] loss_kind: u32,
    #[comptime] use_native_transcendentals: bool,
) {
    let tid = UNIT_POS_X as usize;
    let wg_dim = CUBE_DIM_X as usize;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let nb = num_blocks as usize;
    let bs = block_size as usize;

    let half = F::new(0.5);
    let one = F::new(1.0);
    let two = F::new(2.0);
    let zero = F::new(0.0);
    let inv_ds = one / delta_sq;
    let delta = F::sqrt(delta_sq);
    let third = one / F::new(3.0);

    let mut local_cost = zero;
    let mut b = ABSOLUTE_POS;
    while b < nb {
        let base = b * bs;
        let mut s = zero;
        for j in 0..bs {
            let v = r[base + j];
            s += v * v;
        }

        let mut rho = s;
        let mut rho_prime = one;

        if comptime!(loss_kind == LOSS_HUBER) {
            if s > delta_sq {
                let sq_s = F::sqrt(s);
                rho = two * delta * sq_s - delta_sq;
                rho_prime = delta / sq_s;
            }
        } else if comptime!(loss_kind == LOSS_CAUCHY) {
            let t = one + s * inv_ds;
            if comptime!(use_native_transcendentals) {
                rho = delta_sq * F::ln(t);
            } else {
                rho = delta_sq * ln_ge_one::<F>(t, ln2);
            }
            rho_prime = one / t;
        } else if comptime!(loss_kind == LOSS_SOFT_L1) {
            let t = F::sqrt(one + s * inv_ds);
            rho = two * delta_sq * (t - one);
            rho_prime = one / t;
        } else if comptime!(loss_kind == LOSS_ARCTAN) {
            let u = s * inv_ds;
            if comptime!(use_native_transcendentals) {
                rho = delta_sq * F::atan(u);
            } else {
                rho = delta_sq * atan_nonneg::<F>(u, half_pi);
            }
            rho_prime = one / (one + u * u);
        } else if comptime!(loss_kind == LOSS_TUKEY) {
            if s <= delta_sq {
                let t = one - s * inv_ds;
                let t2 = t * t;
                rho = delta_sq * third * (one - t2 * t);
                rho_prime = t2;
            } else {
                rho = delta_sq * third;
                rho_prime = zero;
            }
        }

        local_cost += half * rho;
        let sw = if comptime!(loss_kind == LOSS_TRIVIAL) {
            one
        } else if rho_prime > zero {
            F::sqrt(rho_prime)
        } else {
            zero
        };
        for j in 0..bs {
            out_sqrt_w[base + j] = sw;
        }
        b += stride;
    }

    let mut smem = SharedMemory::<F>::new(256usize);
    smem[tid] = local_cost;
    sync_cube();

    let mut offset = wg_dim / 2usize;
    while offset > 0usize {
        if tid < offset {
            smem[tid] = smem[tid] + smem[tid + offset];
        }
        sync_cube();
        offset /= 2usize;
    }
    if tid == 0usize {
        out_partial_costs[CUBE_POS_X as usize] = smem[0usize];
    }
}

/// Check on GPU whether every row `r` of a square CSR matrix contains an explicit diagonal entry `r`.
/// Writes `1u32` into `missing_flag[0]` if any row lacks its diagonal (idempotent, atomic-free).
#[cube(launch_unchecked)]
fn check_csr_full_diag_kernel(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    missing_flag: &mut Array<u32>,
    nrows: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = nrows as usize;
    while r < n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let target = r as i32;
        let mut found: u32 = 0u32;
        for k in start..end {
            if col_ind[k] == target {
                found = 1u32;
            }
        }
        if found == 0u32 {
            missing_flag[0usize] = 1u32;
        }
        r += stride;
    }
}

/// Elementwise multiply: `dst[i] = a[i] * b[i]`.
#[cube(launch_unchecked)]
fn elem_mul_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
    dst: &mut Array<F>,
    len: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = len as usize;
    while i < n {
        dst[i] = a[i] * b[i];
        i += stride;
    }
}

/// Scale rows of a column-major dense matrix `src` (`m x n`): `dst[r + c*m] = w[r] * src[r + c*m]`.
#[cube(launch_unchecked)]
fn scale_dense_rows_kernel<F: Float + CubeElement>(
    src: &Array<F>,
    row_w: &Array<F>,
    dst: &mut Array<F>,
    nrows: u32,
    ncols: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows as usize;
    let total = m * (ncols as usize);
    while idx < total {
        let r = idx % m;
        dst[idx] = row_w[r] * src[idx];
        idx += stride;
    }
}

/// Scale rows of a CSR matrix (`nrows` rows): `dst_vals[k] = row_w[row] * src_vals[k]`.
#[cube(launch_unchecked)]
fn scale_csr_rows_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    src_vals: &Array<F>,
    row_w: &Array<F>,
    dst_vals: &mut Array<F>,
    nrows: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows as usize;
    while r < m {
        let w = row_w[r];
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        for k in start..end {
            dst_vals[k] = w * src_vals[k];
        }
        r += stride;
    }
}

/// Compute column 2-norms squared (clamped to `[min_diag, max_diag]`) of column-major `m x n` dense matrix.
#[cube(launch_unchecked)]
fn dense_col_norms_sq_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    out_d2: &mut Array<F>,
    nrows: u32,
    ncols: u32,
    min_d2: F,
    max_d2: F,
) {
    let mut c = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows as usize;
    let n = ncols as usize;
    while c < n {
        let base = c * m;
        let mut s = F::new(0.0);
        for r in 0..m {
            let v = a[base + r];
            s += v * v;
        }
        if s < min_d2 {
            s = min_d2;
        }
        if s > max_d2 {
            s = max_d2;
        }
        out_d2[c] = s;
        c += stride;
    }
}

/// Compute row 2-norms squared of a CSR matrix (pass `J^T` to obtain column norms of `J` with zero atomics!).
#[cube(launch_unchecked)]
fn csr_row_norms_sq_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    vals: &Array<F>,
    out_d2: &mut Array<F>,
    nrows: u32,
    min_d2: F,
    max_d2: F,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows as usize;
    while r < m {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let mut s = F::new(0.0);
        for k in start..end {
            let v = vals[k];
            s += v * v;
        }
        if s < min_d2 {
            s = min_d2;
        }
        if s > max_d2 {
            s = max_d2;
        }
        out_d2[r] = s;
        r += stride;
    }
}

/// Add diagonal damping to column-major dense matrix: `a[i + i*n] += lambda * d2[i]`.
#[cube(launch_unchecked)]
fn add_dense_diag_scaled_kernel<F: Float + CubeElement>(
    a: &mut Array<F>,
    d2: &Array<F>,
    lambda: F,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        a[i + i * n] += lambda * d2[i];
        i += stride;
    }
}

/// Compute `out[i] = sqrt(lambda * d2[i])` for QR/LSQR/LSMR diagonal damping.
#[cube(launch_unchecked)]
fn sqrt_scaled_vec_kernel<F: Float + CubeElement>(
    d2: &Array<F>,
    out: &mut Array<F>,
    lambda: F,
    len: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = len as usize;
    while i < n {
        let v = lambda * d2[i];
        out[i] = if v > F::new(0.0) {
            F::sqrt(v)
        } else {
            F::new(0.0)
        };
        i += stride;
    }
}

/// Build augmented `(m + n) x n` column-major dense matrix `[J_w; diag(damp)]` and RHS `[-r_w; 0]`.
#[cube(launch_unchecked)]
fn build_augmented_dense_kernel<F: Float + CubeElement>(
    jw: &Array<F>,
    damp: &Array<F>,
    aug: &mut Array<F>,
    m_u32: u32,
    n_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let mn = m + n;
    let total = mn * n;
    while idx < total {
        let r = idx % mn;
        let c = idx / mn;
        if r < m {
            aug[idx] = jw[r + c * m];
        } else if r - m == c {
            aug[idx] = damp[c];
        } else {
            aug[idx] = F::new(0.0);
        }
        idx += stride;
    }
}

/// Build augmented `(m + n)` RHS `[-r_w; 0]`.
#[cube(launch_unchecked)]
fn build_augmented_rhs_kernel<F: Float + CubeElement>(
    rw: &Array<F>,
    rhs: &mut Array<F>,
    m_u32: u32,
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = m_u32 as usize;
    let mn = m + (n_u32 as usize);
    while i < mn {
        if i < m {
            rhs[i] = -rw[i];
        } else {
            rhs[i] = F::new(0.0);
        }
        i += stride;
    }
}

/// Add diagonal damping to packed symmetric `C_k` diagonal blocks (`c_meta`: `[val_off, vec_off, dim]`).
#[cube(launch_unchecked)]
fn add_packed_c_diag_kernel<F: Float + CubeElement>(
    src_c: &Array<F>,
    diag_c: &Array<F>,
    c_meta: &Array<u32>,
    dst_c: &mut Array<F>,
    lambda: F,
    num_c_blocks: u32,
) {
    let blk = ABSOLUTE_POS;
    if blk >= num_c_blocks as usize {
        terminate!();
    }
    let val_off = c_meta[blk * 3] as usize;
    let vec_off = c_meta[blk * 3 + 1] as usize;
    let dim = c_meta[blk * 3 + 2] as usize;
    let nn = dim * dim;
    for k in 0..nn {
        dst_c[val_off + k] = src_c[val_off + k];
    }
    for d in 0..dim {
        dst_c[val_off + d * dim + d] += lambda * diag_c[vec_off + d];
    }
}

/// Split a concatenated `[n_b + n_c]` vector into `(x_b, x_c)` or combine `(dx_b, dx_c)` into `dx`.
#[cube(launch_unchecked)]
fn concat_two_vecs_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
    dst: &mut Array<F>,
    na_u32: u32,
    nb_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let na = na_u32 as usize;
    let total = na + (nb_u32 as usize);
    while i < total {
        if i < na {
            dst[i] = a[i];
        } else {
            dst[i] = b[i - na];
        }
        i += stride;
    }
}

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Robust M-estimator loss function `ρ(s)` applied to squared block residual norms
/// `s = ‖r_b‖₂²` via GPU Iteratively Reweighted Least Squares (IRLS).
///
/// The robust nonlinear least-squares objective is
/// `Φ(x) = (1/2) Σ_b ρ(‖r_b(x)‖₂²)`, where each residual block `r_b ∈ ℝ^k` (for example,
/// `k = 1` for scalar residuals or `k = 2` for 2D image reprojection residuals) is weighted
/// by `w_b = √(ρ'(s_b))` during each Gauss–Newton / Levenberg–Marquardt step.
///
/// # Common Use Cases
///
/// - Downweighting mismatched feature correspondences in visual SLAM and Bundle Adjustment.
/// - Outlier-resistant sensor calibration, ICP registration, and robust nonlinear regression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RobustLoss {
    /// Standard unweighted least squares: `ρ(s) = s`, `ρ'(s) = 1`.
    Trivial,
    /// Huber loss with threshold `δ > 0`:
    /// quadratic `ρ(s) = s` for `‖r_b‖₂ ≤ δ`, and linear `ρ(s) = 2 δ √s − δ²` for `‖r_b‖₂ > δ`.
    /// Convex, continuously differentiable, and moderately outlier-resistant.
    Huber(f64),
    /// Cauchy (Lorentzian) loss with scale `δ > 0`:
    /// `ρ(s) = δ² ln(1 + s / δ²)`, `ρ'(s) = 1 / (1 + s / δ²)`.
    /// Strongly suppresses large outliers while remaining smooth everywhere.
    Cauchy(f64),
    /// Soft-L1 (pseudo-Huber) smooth loss with scale `δ > 0`:
    /// `ρ(s) = 2 δ² (√(1 + s / δ²) − 1)`, `ρ'(s) = 1 / √(1 + s / δ²)`.
    /// Strictly convex `C^∞` approximation to the Huber loss.
    SoftL1(f64),
    /// Arctan robust loss with scale `δ > 0`:
    /// `ρ(s) = δ² arctan(s / δ²)`, `ρ'(s) = 1 / (1 + (s / δ²)²)`.
    /// Bounded loss with strong outlier attenuation.
    Arctan(f64),
    /// Redescending Tukey biweight loss with cutoff `δ > 0`:
    /// `ρ(s) = (δ² / 3) (1 − (1 − s / δ²)³)` for `‖r_b‖₂ ≤ δ`, and constant `δ² / 3`
    /// with zero weight `ρ'(s) = 0` for `‖r_b‖₂ > δ` (hard outlier rejection).
    Tukey(f64),
}

impl RobustLoss {
    fn to_kernel_params(self) -> Result<(u32, f64)> {
        match self {
            Self::Trivial => Ok((LOSS_TRIVIAL, 1.0)),
            Self::Huber(d) => validate_delta("Huber", d).map(|d| (LOSS_HUBER, d * d)),
            Self::Cauchy(d) => validate_delta("Cauchy", d).map(|d| (LOSS_CAUCHY, d * d)),
            Self::SoftL1(d) => validate_delta("SoftL1", d).map(|d| (LOSS_SOFT_L1, d * d)),
            Self::Arctan(d) => validate_delta("Arctan", d).map(|d| (LOSS_ARCTAN, d * d)),
            Self::Tukey(d) => validate_delta("Tukey", d).map(|d| (LOSS_TUKEY, d * d)),
        }
    }
}

fn validate_delta(name: &str, delta: f64) -> Result<f64> {
    if !delta.is_finite() || delta <= 0.0 {
        return Err(LibreSparseError::InvalidConfig(format!(
            "RobustLoss::{name} requires finite delta > 0, got {delta}"
        )));
    }
    Ok(delta)
}

/// Evaluate the robust IRLS objective cost and per-residual square-root weights on GPU.
///
/// Groups the `m`-element residual vector into `m / block_size` contiguous blocks
/// `r_b ∈ ℝ^k` (`k = block_size`), computes `s_b = ‖r_b‖₂²`, accumulates the total robust
/// objective `(1/2) Σ_b ρ(s_b)` via a fused shared-memory workgroup tree reduction, and
/// writes the per-element IRLS scale factor `√(ρ'(s_b))` into `out_sqrt_weights`.
///
/// Uses hardware `ln`/`atan` on `f32` and SPIR-V-safe 53-bit polynomial approximations
/// on `f64` for full portability across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
///
/// # Parameters
///
/// - `client`: CubeCL GPU compute client.
/// - `residual`: Device residual vector `r ∈ ℝ^m`.
/// - `block_size`: Number of scalar residuals `k ≥ 1` per robust loss block (must evenly
///   divide `residual.len()` when `m > 0`).
/// - `loss`: [`RobustLoss`] M-estimator kernel and scale parameter `δ`.
/// - `out_sqrt_weights`: Pre-allocated output device vector of length `m` receiving
///   `√(ρ'(‖r_b‖₂²))` for every element belonging to block `b`.
///
/// # Returns
///
/// The scalar robust objective value `(1/2) Σ_b ρ(‖r_b‖₂²)` as `f64` (or `0.0` when
/// `residual` is empty).
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `block_size == 0`, `residual.len()` is not a
///   multiple of `block_size`, or `loss` has a non-finite or non-positive scale `δ`.
/// - [`LibreSparseError::DimensionMismatch`] if `out_sqrt_weights.len() != residual.len()`.
/// - GPU device-to-host transfer errors while summing partial workgroup reductions.
///
/// # References
///
/// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon (2000),
///   *Bundle Adjustment — A Modern Synthesis*, Vision Algorithms: Theory and Practice,
///   LNCS 1883, 298–372.
/// - S. Agarwal, K. Mierle, et al., *Ceres Solver* (IRLS robust loss formulation).
pub fn eval_robust_loss_and_weights<R, F>(
    client: &ComputeClient<R>,
    residual: &DeviceVec<R, F>,
    block_size: usize,
    loss: RobustLoss,
    out_sqrt_weights: &mut DeviceVec<R, F>,
) -> Result<f64>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
{
    let m = residual.len();
    if m == 0 {
        return Ok(0.0);
    }
    if block_size == 0 || !m.is_multiple_of(block_size) {
        return Err(LibreSparseError::InvalidConfig(format!(
            "residual length ({m}) must be a multiple of block_size ({block_size})"
        )));
    }
    if out_sqrt_weights.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "eval_robust_loss_and_weights out_sqrt_weights",
            expected: m,
            actual: out_sqrt_weights.len(),
        });
    }
    let (kind, delta_sq) = loss.to_kernel_params()?;
    let num_blocks = m / block_size;
    let wg_size: usize = 256;
    let num_wg = num_blocks.div_ceil(wg_size).clamp(1, 1024);
    let partial_costs = DeviceVec::<R, F>::uninit(client, num_wg);
    let use_native_transcendentals = std::mem::size_of::<F>() == 4;
    let cc = CubeCount::Static(num_wg as u32, 1, 1);
    let cd = CubeDim::new_1d(wg_size as u32);
    unsafe {
        irls_robust_loss_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            residual.as_array_arg(),
            partial_costs.as_array_arg(),
            out_sqrt_weights.as_array_arg(),
            num_blocks as u32,
            block_size as u32,
            F::from(delta_sq).unwrap_or_else(|| F::new(1.0)),
            F::from(std::f64::consts::LN_2).unwrap_or_else(|| F::new(std::f32::consts::LN_2)),
            F::from(std::f64::consts::FRAC_PI_2)
                .unwrap_or_else(|| F::new(std::f32::consts::FRAC_PI_2)),
            kind,
            use_native_transcendentals,
        );
    }
    let partials = partial_costs.to_vec(client)?;
    let mut sum = 0.0f64;
    for v in partials {
        sum += num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0);
    }
    Ok(sum)
}

/// Pluggable linear subproblem backend for [`LevenbergMarquardtSolver`] and [`DoglegSolver`].
///
/// Controls how the damped Gauss–Newton / Levenberg–Marquardt step
/// `min_{Δx} ‖J_w Δx + r_w‖₂² + λ ‖D^(1/2) Δx‖₂²` is solved at each inner trial step.
///
/// # Common Use Cases
///
/// - [`Self::Auto`]: sensible default matching the [`NllsJacobian`] representation returned
///   by [`NllsProblem::eval_jacobian`].
/// - [`Self::DenseQr`] / [`Self::SparseQr`]: preferred for severely ill-conditioned
///   Jacobians where forming normal equations `J_wᵀ J_w` would square the condition number.
/// - [`Self::Lsqr`] / [`Self::Lsmr`]: large-scale or matrix-free inverse problems where
///   direct factorizations are memory-prohibitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NllsLinearSolver {
    /// Automatically choose [`Self::DenseCholesky`] for [`NllsJacobian::Dense`],
    /// [`Self::SparseCholesky`] for [`NllsJacobian::Sparse`], and [`Self::Lsmr`] for
    /// [`NllsJacobian::Operator`].
    Auto,
    /// Dense normal equations `(J_wᵀ J_w + λ D) Δx = −J_wᵀ r_w` solved via GPU Cholesky
    /// (`potrf` / `potrs_vec`). Compatible with [`NllsJacobian::Dense`].
    DenseCholesky,
    /// Dense augmented QR on the stacked `(m + n) × n` system `[J_w; √λ D^(1/2)]` via GPU
    /// `qr_solve`. Avoids squaring the condition number; compatible with [`NllsJacobian::Dense`].
    DenseQr,
    /// Sparse normal equations via cached [`CsrTransposePlan`], [`CsrSpgemmPlan`], and
    /// zero-reanalysis [`SparseCholesky::factorize_shifted_diag`]. Compatible with
    /// [`NllsJacobian::Sparse`].
    SparseCholesky,
    /// Augmented sparse QR via [`SparseQr`] on `[J_w; √λ D^(1/2)]`, doubling the effective
    /// condition-number range compared to normal equations. Compatible with
    /// [`NllsJacobian::Sparse`].
    SparseQr,
    /// Matrix-free damped [`LsqrSolver`] with diagonal Jacobi preconditioning. Compatible
    /// with any [`NllsJacobian`] variant (`Dense`, `Sparse`, or `Operator`).
    Lsqr,
    /// Matrix-free damped [`LsmrSolver`] with diagonal Jacobi preconditioning. Compatible
    /// with any [`NllsJacobian`] variant (`Dense`, `Sparse`, or `Operator`).
    Lsmr,
}

/// Reduced Schur-complement subproblem strategy for [`LevenbergMarquardtSolver::solve_block_schur`].
///
/// Determines how the reduced primary (camera/pose) Schur complement system
/// `S Δx_B = g_S`, where `S = B_λ − E C_λ⁻¹ Eᵀ`, is formed and solved after eliminating
/// the block-diagonal secondary (landmark/point) variables via [`BlockSchurEliminator`].
///
/// # Common Use Cases
///
/// - [`Self::DenseSchur`]: small-to-medium camera counts (`n_b` up to a few thousand) with
///   dense co-visibility graphs.
/// - [`Self::SparseSchur`]: large-scale Bundle Adjustment and pose-graph SLAM with sparse
///   camera co-visibility.
/// - [`Self::IterativeSchur`]: very large BA problems where explicitly forming `S` is too
///   expensive in memory or time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockSchurMethod {
    /// Explicit dense Schur complement `S = B − E C⁻¹ Eᵀ` solved via GPU Cholesky
    /// (`potrf` / `potrs_vec`). Corresponds to Ceres `DENSE_SCHUR`.
    DenseSchur,
    /// Explicit sparse CSR Schur complement `S` assembled with a cached `SchurCsrPlan` and
    /// solved via cached [`SparseCholesky`]. Corresponds to Ceres `SPARSE_SCHUR`.
    SparseSchur,
    /// Matrix-free Schur complement operator [`BlockSchurEliminator::as_linear_operator`]
    /// solved with Jacobi-preconditioned GPU Conjugate Gradient (`pcg_solve`). Corresponds
    /// to Ceres `ITERATIVE_SCHUR`.
    IterativeSchur,
}

/// Termination reason reported in [`NllsReport::termination`] by
/// [`LevenbergMarquardtSolver`] and [`DoglegSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NllsTermination {
    /// Converged: Euclidean 2-norm of the robust gradient satisfies `‖g‖₂ ≤ grad_tol`
    /// (where `g = Jᵀ W r`).
    GradientTol,
    /// Converged: trial step length satisfies `‖Δx‖₂ ≤ step_tol · (‖x‖₂ + step_tol)`.
    StepTol,
    /// Converged: relative cost reduction satisfies
    /// `|Δcost| / max(cost, 1) ≤ cost_tol`.
    CostTol,
    /// Reached `max_iters` outer iterations without triggering a convergence criterion.
    MaxIters,
    /// Inner retries failed to find an acceptable step (damping `λ` hit `max_lambda` in LM,
    /// or trust-region radius `Δ` collapsed below `min_radius` in Dogleg).
    NumericalFailure,
}

/// Configuration for [`LevenbergMarquardtSolver`].
///
/// Controls stopping tolerances, Nielsen smooth damping schedule (`λ`), Jacobi column
/// scaling (`D`), robust IRLS loss function, linear subproblem backend, sparse ordering,
/// and iterative Krylov tolerances.
///
/// # Common Use Cases
///
/// - Curve fitting, parameter estimation, and inverse modeling with dense or sparse
///   Jacobians.
/// - Large-scale Bundle Adjustment and SLAM using [`LevenbergMarquardtSolver::solve_block_schur`]
///   combined with robust losses such as [`RobustLoss::Huber`] or [`RobustLoss::Cauchy`].
#[derive(Debug, Clone)]
pub struct LmConfig {
    /// Maximum number of nonlinear outer iterations (default: `100`).
    pub max_iters: usize,
    /// Euclidean 2-norm gradient tolerance `‖Jᵀ W r‖₂ ≤ grad_tol` (default: `1e-10`).
    pub grad_tol: f64,
    /// Relative step-size tolerance `‖Δx‖₂ ≤ step_tol · (‖x‖₂ + step_tol)` (default: `1e-10`).
    pub step_tol: f64,
    /// Relative cost reduction tolerance `|Δcost| / max(cost, 1) ≤ cost_tol` (default: `1e-10`).
    pub cost_tol: f64,
    /// Initial damping parameter `λ₀` (default: `1e-3`). Clamped into `[min_lambda, max_lambda]`.
    pub initial_lambda: f64,
    /// Lower clamp `λ_min` on the damping parameter `λ` (default: `1e-12`).
    pub min_lambda: f64,
    /// Upper limit `λ_max` on the damping parameter before declaring
    /// [`NllsTermination::NumericalFailure`] (default: `1e12`).
    pub max_lambda: f64,
    /// Maximum number of inner rejected trial steps (damping increases) per outer iteration
    /// (default: `15`).
    pub max_inner_rejections: usize,
    /// Enable GPU Jacobi column scaling `D_j = clamp(‖(J_w)_{:,j}‖₂², min_diagonal, max_diagonal)`
    /// (default: `true`). When `false`, identity damping `D = I` is used.
    pub jacobi_scaling: bool,
    /// Lower clamp for Jacobi diagonal entries `D_j` (default: `1e-6`).
    pub min_diagonal: f64,
    /// Upper clamp for Jacobi diagonal entries `D_j` (default: `1e16`).
    pub max_diagonal: f64,
    /// Robust IRLS loss function `ρ(s)` applied to residual blocks (default: [`RobustLoss::Trivial`]).
    pub loss: RobustLoss,
    /// Pluggable linear subproblem backend (default: [`NllsLinearSolver::Auto`]).
    pub linear_solver: NllsLinearSolver,
    /// Fill-reducing ordering for sparse direct solvers (`SparseCholesky`, `SparseQr`,
    /// `SparseSchur`; default: [`Ordering::Amd`]).
    pub ordering: Ordering,
    /// Relative tolerance for iterative linear subproblem solvers (`Lsqr`, `Lsmr`,
    /// `IterativeSchur`; default: `1e-6`).
    pub linear_rtol: f64,
    /// Maximum Krylov iterations for iterative linear subproblem solvers (`Lsqr`, `Lsmr`,
    /// `IterativeSchur`; default: `500`).
    pub linear_max_iters: usize,
}

impl Default for LmConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            grad_tol: 1e-10,
            step_tol: 1e-10,
            cost_tol: 1e-10,
            initial_lambda: 1e-3,
            min_lambda: 1e-12,
            max_lambda: 1e12,
            max_inner_rejections: 15,
            jacobi_scaling: true,
            min_diagonal: 1e-6,
            max_diagonal: 1e16,
            loss: RobustLoss::Trivial,
            linear_solver: NllsLinearSolver::Auto,
            ordering: Ordering::Amd,
            linear_rtol: 1e-6,
            linear_max_iters: 500,
        }
    }
}

/// Configuration for [`DoglegSolver`] (Powell's Trust-Region Dogleg).
///
/// Controls stopping tolerances, trust-region radius bounds (`Δ`), step acceptance
/// threshold (`η`), Gauss–Newton fallback regularization, Jacobi column scaling, robust
/// IRLS loss function, linear subproblem backend, sparse ordering, and iterative Krylov
/// tolerances.
///
/// # Common Use Cases
///
/// - Nonlinear least-squares problems where trial step rejections are frequent and
///   reusing a single Gauss–Newton factorization per outer iteration saves substantial
///   factorization time compared to Levenberg–Marquardt.
/// - Robust curve fitting, calibration, and dense or sparse inverse problems.
#[derive(Debug, Clone)]
pub struct DoglegConfig {
    /// Maximum number of nonlinear outer iterations (default: `100`).
    pub max_iters: usize,
    /// Euclidean 2-norm gradient tolerance `‖Jᵀ W r‖₂ ≤ grad_tol` (default: `1e-10`).
    pub grad_tol: f64,
    /// Relative step-size tolerance `‖Δx‖₂ ≤ step_tol · (‖x‖₂ + step_tol)` (default: `1e-10`).
    pub step_tol: f64,
    /// Relative cost reduction tolerance `|Δcost| / max(cost, 1) ≤ cost_tol` (default: `1e-10`).
    pub cost_tol: f64,
    /// Initial trust-region radius `Δ₀` in the scaled `D`-norm (default: `1e2`).
    pub initial_radius: f64,
    /// Minimum trust-region radius `Δ_min` below which [`NllsTermination::NumericalFailure`]
    /// is reported (default: `1e-12`).
    pub min_radius: f64,
    /// Maximum trust-region radius `Δ_max` (default: `1e12`).
    pub max_radius: f64,
    /// Step acceptance threshold `η` (`ρ > η` accepts the trial step; default: `1e-4`).
    pub eta: f64,
    /// Maximum number of inner trust-region radius shrink retries per outer iteration
    /// (default: `20`).
    pub max_inner_rejections: usize,
    /// Small regularization added to `Jᵀ W J` when computing the Gauss–Newton step
    /// `p_gn` (retried with `100×` larger regularization up to 5 times if singular;
    /// default: `1e-10`).
    pub gn_reg: f64,
    /// Enable GPU Jacobi column scaling `D_j = clamp(‖(J_w)_{:,j}‖₂², min_diagonal, max_diagonal)`
    /// for the ellipsoidal trust-region metric `‖p‖_D = √(pᵀ D p)` (default: `true`).
    pub jacobi_scaling: bool,
    /// Lower clamp for Jacobi diagonal entries `D_j` (default: `1e-6`).
    pub min_diagonal: f64,
    /// Upper clamp for Jacobi diagonal entries `D_j` (default: `1e16`).
    pub max_diagonal: f64,
    /// Robust IRLS loss function `ρ(s)` applied to residual blocks (default: [`RobustLoss::Trivial`]).
    pub loss: RobustLoss,
    /// Pluggable linear subproblem backend for computing the Gauss–Newton step `p_gn`
    /// (default: [`NllsLinearSolver::Auto`]).
    pub linear_solver: NllsLinearSolver,
    /// Fill-reducing ordering for sparse direct solvers (`SparseCholesky`, `SparseQr`;
    /// default: [`Ordering::Amd`]).
    pub ordering: Ordering,
    /// Relative tolerance for iterative linear subproblem solvers (`Lsqr`, `Lsmr`;
    /// default: `1e-6`).
    pub linear_rtol: f64,
    /// Maximum Krylov iterations for iterative linear subproblem solvers (`Lsqr`, `Lsmr`;
    /// default: `500`).
    pub linear_max_iters: usize,
}

impl Default for DoglegConfig {
    fn default() -> Self {
        Self {
            max_iters: 100,
            grad_tol: 1e-10,
            step_tol: 1e-10,
            cost_tol: 1e-10,
            initial_radius: 1e2,
            min_radius: 1e-12,
            max_radius: 1e12,
            eta: 1e-4,
            max_inner_rejections: 20,
            gn_reg: 1e-10,
            jacobi_scaling: true,
            min_diagonal: 1e-6,
            max_diagonal: 1e16,
            loss: RobustLoss::Trivial,
            linear_solver: NllsLinearSolver::Auto,
            ordering: Ordering::Amd,
            linear_rtol: 1e-6,
            linear_max_iters: 500,
        }
    }
}

/// Convergence and diagnostic report returned by [`LevenbergMarquardtSolver`] and
/// [`DoglegSolver`].
#[derive(Debug, Clone)]
pub struct NllsReport {
    /// `true` if the solver stopped due to [`NllsTermination::GradientTol`],
    /// [`NllsTermination::StepTol`], or [`NllsTermination::CostTol`].
    pub converged: bool,
    /// Specific stopping condition recorded upon exit.
    pub termination: NllsTermination,
    /// Number of nonlinear outer iterations completed.
    pub iterations: usize,
    /// Total residual (or cost) evaluations performed, including rejected trial steps.
    pub residual_evals: usize,
    /// Total Jacobian (or normal-equation) evaluations performed.
    pub jacobian_evals: usize,
    /// Total linear subproblem solves performed, including rejected damping retries.
    pub linear_solves: usize,
    /// Initial robust objective cost `(1/2) Σ_b ρ(‖r_b(x₀)‖₂²)`.
    pub initial_cost: f64,
    /// Final robust objective cost `(1/2) Σ_b ρ(‖r_b(x*)‖₂²)`.
    pub final_cost: f64,
    /// Final Euclidean 2-norm of the weighted gradient `‖Jᵀ W r‖₂`.
    pub grad_norm: f64,
    /// Final trust parameter: damping `λ` for [`LevenbergMarquardtSolver`] or trust-region
    /// radius `Δ` for [`DoglegSolver`].
    pub final_trust_param: f64,
}

// ============================================================================
// Problem Traits
// ============================================================================

/// Jacobian representation returned by [`NllsProblem::eval_jacobian`].
///
/// Allows a single [`LevenbergMarquardtSolver`] or [`DoglegSolver`] interface to operate
/// seamlessly across dense, sparse CSR, and matrix-free operator Jacobians.
pub enum NllsJacobian<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    /// Dense `m × n` column-major Jacobian matrix on GPU.
    Dense(DenseMatrix<R, F>),
    /// Sparse `m × n` CSR Jacobian matrix on GPU.
    Sparse(CsrMatrix<R, F>),
    /// Matrix-free `m × n` rectangular operator supporting `J v` and `Jᵀ u` on GPU.
    Operator(Box<dyn RectangularOperator<R, F>>),
}

/// User-supplied GPU nonlinear least-squares problem for [`LevenbergMarquardtSolver`] and
/// [`DoglegSolver`].
///
/// Represents the objective `min_x (1/2) Σ_b ρ(‖r_b(x)‖₂²)` with residual vector
/// `r(x) ∈ ℝ^m` and Jacobian `J(x) = ∂r/∂x ∈ ℝ^(m × n)`.
///
/// # Common Use Cases
///
/// - Nonlinear curve fitting, parameter identification, and model calibration.
/// - Image registration, point-cloud alignment, and pose-graph optimization.
/// - Large-scale PDE-constrained inverse problems using matrix-free operators.
pub trait NllsProblem<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    /// Return the total number of scalar residuals `m`.
    fn num_residuals(&self) -> usize;

    /// Return the number of optimization parameters `n`.
    fn num_params(&self) -> usize;

    /// Return the residual block size `k ≥ 1` for grouped robust loss evaluation
    /// (default: `1`).
    ///
    /// Must evenly divide [`Self::num_residuals`]. For example, use `2` for 2D pixel
    /// reprojection errors `(u, v)` or `3` for 3D point residuals.
    fn residual_block_size(&self) -> usize {
        1
    }

    /// Evaluate the residual vector `r(x) ∈ ℝ^m` on GPU at parameter vector `x ∈ ℝ^n`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `x`: Current parameter vector of length `n` on GPU.
    /// - `r`: Output device vector of length `m` overwritten with `r(x)`.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success.
    ///
    /// # Errors
    ///
    /// Returns any user-defined or GPU error encountered while evaluating `r(x)`.
    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        r: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Evaluate the Jacobian `J(x) = ∂r/∂x ∈ ℝ^(m × n)` on GPU at parameter vector `x`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `x`: Current parameter vector of length `n` on GPU.
    ///
    /// # Returns
    ///
    /// An [`NllsJacobian`] (`Dense`, `Sparse`, or `Operator`) representing `J(x)`.
    ///
    /// # Errors
    ///
    /// Returns any user-defined or GPU error encountered while assembling `J(x)`.
    fn eval_jacobian(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
    ) -> Result<NllsJacobian<R, F>>;
}

/// Partitioned normal-equations block structure for Ceres-style Bundle Adjustment and
/// SLAM Schur-complement nonlinear least squares.
///
/// Represents the 2×2 block normal system
///
/// ```text
/// [ B   E ] [ Δx_B ] = −[ g_B ]
/// [ Eᵀ  C ] [ Δx_C ]    [ g_C ]
/// ```
///
/// where `B ∈ ℝ^(n_b × n_b)` is the primary (camera/pose) block, `C ∈ ℝ^(n_c × n_c)` is a
/// block-diagonal secondary (landmark/point) block, and `E ∈ ℝ^(n_b × n_c)` is the sparse
/// variable-block coupling matrix.
///
/// # Common Use Cases
///
/// - Visual Structure-from-Motion (SfM) and Bundle Adjustment (6- or 9-DOF cameras coupled
///   to 3-DOF 3D landmarks).
/// - Visual-inertial and LiDAR SLAM with landmark marginalization.
pub struct BlockSchurNormalEquations<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    /// Upper-left primary (camera/pose) block `B ∈ ℝ^(n_b × n_b)` in CSR format with an
    /// explicit diagonal entry in every row (required for LM damping `B + λ diag(d_B)`).
    pub b_csr: CsrMatrix<R, F>,
    /// Off-diagonal coupling block `E ∈ ℝ^(n_b × n_c)` in variable block sparse row
    /// (`VbsrMatrix`) format.
    pub e: VbsrMatrix<R, F>,
    /// Packed symmetric diagonal secondary (landmark) blocks `C_k` concatenated in
    /// column-major order (matching [`BlockSchurEliminator::factorize_c`]).
    pub c_diag_blocks: DeviceVec<R, F>,
    /// Primary block gradient `g_B = J_Bᵀ W r ∈ ℝ^(n_b)` (the solver negates this to form
    /// the right-hand side `−g_B`).
    pub g_b: DeviceVec<R, F>,
    /// Secondary block gradient `g_C = J_Cᵀ W r ∈ ℝ^(n_c)` (the solver negates this to form
    /// the right-hand side `−g_C`).
    pub g_c: DeviceVec<R, F>,
    /// Diagonal scaling `d_B ∈ ℝ^(n_b)` for Levenberg–Marquardt damping
    /// `B_λ = B + λ diag(d_B)`.
    pub diag_b: DeviceVec<R, F>,
    /// Diagonal scaling `d_C ∈ ℝ^(n_c)` for Levenberg–Marquardt damping
    /// `C_λ = C + λ diag(d_C)`.
    pub diag_c: DeviceVec<R, F>,
    /// Per-block dimensions `[d_0, d_1, ...]` of each diagonal block `C_k` (summing to
    /// `n_c`), used to pack GPU metadata for diagonal damping of `C_k`.
    pub c_block_dims: Vec<usize>,
}

/// User-supplied GPU Bundle Adjustment / block-Schur nonlinear least-squares problem for
/// [`LevenbergMarquardtSolver::solve_block_schur`].
///
/// Partitions the optimization state as `x = [x_B; x_C] ∈ ℝ^(n_b + n_c)` so the solver
/// can eliminate the block-diagonal `C` variables on GPU via [`BlockSchurEliminator`] and
/// solve only the reduced `n_b × n_b` Schur complement system.
///
/// # Common Use Cases
///
/// - Large-scale Bundle Adjustment (BAL datasets, photogrammetry, SfM).
/// - Landmark-based SLAM and sensor-network localization.
pub trait BlockSchurProblem<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    /// Return the total number of primary (camera/pose) degrees of freedom `n_b`.
    fn n_b(&self) -> usize;

    /// Return the total number of secondary (landmark/point) degrees of freedom `n_c`.
    fn n_c(&self) -> usize;

    /// Evaluate the scalar robust objective cost `(1/2) Σ_b ρ(‖r_b(x)‖₂²)` at
    /// `x = [x_B; x_C]`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `x`: Combined parameter vector `[x_B; x_C]` of length `n_b + n_c` on GPU.
    ///
    /// # Returns
    ///
    /// Scalar objective value as `f64`.
    ///
    /// # Errors
    ///
    /// Returns any user-defined or GPU error encountered during cost evaluation.
    fn eval_cost(&mut self, client: &ComputeClient<R>, x: &DeviceVec<R, F>) -> Result<f64>;

    /// Assemble the partitioned normal equations `(B, E, C, g_B, g_C, d_B, d_C)` on GPU at
    /// `x = [x_B; x_C]`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `x`: Combined parameter vector `[x_B; x_C]` of length `n_b + n_c` on GPU.
    ///
    /// # Returns
    ///
    /// A [`BlockSchurNormalEquations`] struct ready for GPU damping and Schur elimination.
    ///
    /// # Errors
    ///
    /// Returns any user-defined or GPU error encountered during normal-equation assembly.
    fn eval_normal_equations(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
    ) -> Result<BlockSchurNormalEquations<R, F>>;
}

// ============================================================================
// Internal Helper Operators & Cached Sparse Normal-Equations Plan
// ============================================================================

struct WeightedRectOp<'a, R: Runtime, F: Float + CubeElement + num_traits::Float> {
    inner: &'a dyn RectangularOperator<R, F>,
    sqrt_w: &'a DeviceVec<R, F>,
    tmp_m: std::cell::RefCell<DeviceVec<R, F>>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> RectangularOperator<R, F>
    for WeightedRectOp<'_, R, F>
{
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let mut tmp = self.tmp_m.borrow_mut();
        self.inner.apply(client, x, &mut tmp)?;
        elem_mul_gpu(client, &tmp, self.sqrt_w, y);
        Ok(())
    }
    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let mut tmp = self.tmp_m.borrow_mut();
        elem_mul_gpu(client, x, self.sqrt_w, &mut tmp);
        self.inner.apply_transpose(client, &tmp, y)
    }
}

struct WeightedCsrOp<'a, R: Runtime, F: Float + CubeElement + num_traits::Float> {
    a: &'a CsrMatrix<R, F>,
    at: &'a CsrMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> RectangularOperator<R, F>
    for WeightedCsrOp<'_, R, F>
{
    fn nrows(&self) -> usize {
        self.a.nrows()
    }
    fn ncols(&self) -> usize {
        self.a.ncols()
    }
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        csr_spmv(client, F::new(1.0), self.a, x, F::new(0.0), y)
    }
    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        csr_spmv(client, F::new(1.0), self.at, x, F::new(0.0), y)
    }
}

struct DenseRectOp<'a, R: Runtime, F: Float + CubeElement + num_traits::Float> {
    a: &'a DenseMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> RectangularOperator<R, F>
    for DenseRectOp<'_, R, F>
{
    fn nrows(&self) -> usize {
        self.a.nrows()
    }
    fn ncols(&self) -> usize {
        self.a.ncols()
    }
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            self.a,
            x,
            F::new(0.0),
            y,
        )
    }
    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            self.a,
            x,
            F::new(0.0),
            y,
        )
    }
}

/// Cached GPU symbolic plans for fixed-sparsity sparse normal equations `H = J_wᵀ J_w + λ D`.
struct CachedSparseNormalPlan<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    j_nnz: usize,
    t_plan: CsrTransposePlan<R>,
    gram_plan: CsrSpgemmPlan<R>,
    jt: CsrMatrix<R, F>,
    h: CsrMatrix<R, F>,
    /// True if every diagonal entry `(i, i)` is present in `h` so `factorize_shifted_diag` is exact.
    has_full_diag: bool,
    chol: SparseCholesky<R, F>,
}

fn f_to_f64<F: num_traits::Float>(v: F) -> f64 {
    num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0)
}

fn f64_to_f<F: Float + num_traits::Float>(v: f64) -> F {
    F::from(v).unwrap_or_else(|| F::new(0.0))
}

fn elem_mul_gpu<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &DeviceVec<R, F>,
    b: &DeviceVec<R, F>,
    dst: &mut DeviceVec<R, F>,
) {
    let n = a.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        elem_mul_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            dst.as_array_arg(),
            n as u32,
        );
    }
}

fn scale_dense_rows<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DenseMatrix<R, F>,
    row_w: &DeviceVec<R, F>,
) -> DenseMatrix<R, F> {
    let m = src.nrows();
    let n = src.ncols();
    let dst = DenseMatrix::<R, F>::uninit(client, m, n);
    let total = m * n;
    if total > 0 {
        let (cc, cd) = launch_config_1d(total);
        unsafe {
            scale_dense_rows_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                src.as_array_arg(),
                row_w.as_array_arg(),
                dst.as_array_arg(),
                m as u32,
                n as u32,
            );
        }
    }
    dst
}

fn scale_csr_rows<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &CsrMatrix<R, F>,
    row_w: &DeviceVec<R, F>,
) -> Result<CsrMatrix<R, F>> {
    let m = src.nrows();
    let nnz = src.nnz();
    let dst_vals = DeviceVec::<R, F>::uninit(client, nnz.max(1));
    if m > 0 && nnz > 0 {
        let (cc, cd) = launch_config_1d(m);
        unsafe {
            scale_csr_rows_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                src.row_ptr_arg(),
                src.values_arg(),
                row_w.as_array_arg(),
                dst_vals.as_array_arg(),
                m as u32,
            );
        }
    }
    Ok(CsrMatrix::from_raw_parts_with_meta(
        src.nrows(),
        src.ncols(),
        nnz,
        src.pattern_id(),
        src.is_sorted(),
        src.row_ptr_handle().clone(),
        src.col_ind_handle().clone(),
        dst_vals.into_handle(),
    ))
}

/// Fast GPU row-scaling of a CSR matrix directly into a reusable `CsrMatrix` whose sparsity matches `src`.
fn scale_csr_rows_into<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &CsrMatrix<R, F>,
    row_w: &DeviceVec<R, F>,
    dst: &mut CsrMatrix<R, F>,
) {
    let m = src.nrows();
    if m == 0 || src.nnz() == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(m);
    unsafe {
        scale_csr_rows_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            src.row_ptr_arg(),
            src.values_arg(),
            row_w.as_array_arg(),
            dst.values_arg(),
            m as u32,
        );
    }
}

/// Ensure a square CSR matrix has explicit diagonal entries in every row (inserting `0.0` where absent)
/// so `factorize_shifted_diag` can add arbitrary diagonal damping on GPU with zero reanalysis.
fn ensure_csr_full_diagonal<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: CsrMatrix<R, F>,
) -> Result<(CsrMatrix<R, F>, bool)> {
    let n = a.nrows();
    if n == 0 {
        return Ok((a, true));
    }
    let missing_flag = DeviceVec::<R, u32>::zeros(client, 1);
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        check_csr_full_diag_kernel::launch_unchecked::<R>(
            client,
            cc,
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            missing_flag.as_array_arg(),
            n as u32,
        );
    }
    if missing_flag.to_vec(client)?[0] == 0 {
        return Ok((a, true));
    }
    let (rp, ci, vals) = a.to_host(client)?;
    let mut nrp = Vec::with_capacity(n + 1);
    let mut nci = Vec::with_capacity(ci.len() + n);
    let mut nvals = Vec::with_capacity(vals.len() + n);
    nrp.push(0i32);
    for i in 0..n {
        let s = rp[i] as usize;
        let e = rp[i + 1] as usize;
        let mut inserted = false;
        for k in s..e {
            let c = ci[k] as usize;
            if !inserted && c > i {
                nci.push(i as i32);
                nvals.push(F::new(0.0));
                inserted = true;
            }
            if c == i {
                inserted = true;
            }
            nci.push(ci[k]);
            nvals.push(vals[k]);
        }
        if !inserted {
            nci.push(i as i32);
            nvals.push(F::new(0.0));
        }
        nrp.push(nci.len() as i32);
    }
    Ok((
        CsrMatrix::from_host(client, n, n, &nrp, &nci, &nvals)?,
        false,
    ))
}

/// Build augmented `(m + n) x n` sparse CSR matrix `[J_w; diag(damp)]` for `SparseQr`.
fn build_augmented_sparse_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    jw: &CsrMatrix<R, F>,
    damp: &DeviceVec<R, F>,
) -> Result<CsrMatrix<R, F>> {
    let m = jw.nrows();
    let n = jw.ncols();
    let (mut rp, mut ci, mut vals) = jw.to_host(client)?;
    let damp_h = damp.to_vec(client)?;
    rp.reserve(n);
    ci.reserve(n);
    vals.reserve(n);
    for (j, &dj) in damp_h.iter().enumerate().take(n) {
        ci.push(j as i32);
        vals.push(dj);
        rp.push(ci.len() as i32);
    }
    CsrMatrix::from_host(client, m + n, n, &rp, &ci, &vals)
}

fn compute_diag_scaling_dense<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    jw: &DenseMatrix<R, F>,
    jacobi: bool,
    min_d: f64,
    max_d: f64,
) -> DeviceVec<R, F> {
    let n = jw.ncols();
    if !jacobi {
        return DeviceVec::from_slice(client, &vec![F::new(1.0); n]);
    }
    let out = DeviceVec::<R, F>::uninit(client, n);
    if n > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            dense_col_norms_sq_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                jw.as_array_arg(),
                out.as_array_arg(),
                jw.nrows() as u32,
                n as u32,
                f64_to_f(min_d),
                f64_to_f(max_d),
            );
        }
    }
    out
}

fn compute_diag_scaling_csr_transpose<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    jwt: &CsrMatrix<R, F>,
    jacobi: bool,
    min_d: f64,
    max_d: f64,
) -> DeviceVec<R, F> {
    let n = jwt.nrows();
    if !jacobi {
        return DeviceVec::from_slice(client, &vec![F::new(1.0); n]);
    }
    let out = DeviceVec::<R, F>::uninit(client, n);
    if n > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            csr_row_norms_sq_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                jwt.row_ptr_arg(),
                jwt.values_arg(),
                out.as_array_arg(),
                n as u32,
                f64_to_f(min_d),
                f64_to_f(max_d),
            );
        }
    }
    out
}

fn sqrt_scaled_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    d2: &DeviceVec<R, F>,
    lambda: f64,
) -> DeviceVec<R, F> {
    let n = d2.len();
    let out = DeviceVec::<R, F>::uninit(client, n);
    if n > 0 {
        let (cc, cd) = launch_config_1d(n);
        unsafe {
            sqrt_scaled_vec_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                d2.as_array_arg(),
                out.as_array_arg(),
                f64_to_f(lambda),
                n as u32,
            );
        }
    }
    out
}

fn weighted_inner_product<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    w: &DeviceVec<R, F>,
    a: &DeviceVec<R, F>,
    b: &DeviceVec<R, F>,
) -> Result<f64> {
    let n = a.len();
    if n == 0 {
        return Ok(0.0);
    }
    let mut tmp = DeviceVec::<R, F>::uninit(client, n);
    elem_mul_gpu(client, w, a, &mut tmp);
    let s = dot(client, &tmp, b)?.to_host(client)?;
    Ok(f_to_f64(s))
}

fn resolve_linear_solver<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    requested: NllsLinearSolver,
    jac: &NllsJacobian<R, F>,
) -> Result<NllsLinearSolver> {
    let resolved = match requested {
        NllsLinearSolver::Auto => match jac {
            NllsJacobian::Dense(_) => NllsLinearSolver::DenseCholesky,
            NllsJacobian::Sparse(_) => NllsLinearSolver::SparseCholesky,
            NllsJacobian::Operator(_) => NllsLinearSolver::Lsmr,
        },
        other => other,
    };
    match (resolved, jac) {
        (NllsLinearSolver::DenseCholesky | NllsLinearSolver::DenseQr, NllsJacobian::Dense(_)) => {
            Ok(resolved)
        }
        (
            NllsLinearSolver::SparseCholesky | NllsLinearSolver::SparseQr,
            NllsJacobian::Sparse(_),
        ) => Ok(resolved),
        (NllsLinearSolver::Lsqr | NllsLinearSolver::Lsmr, _) => Ok(resolved),
        _ => Err(LibreSparseError::InvalidConfig(format!(
            "NllsLinearSolver::{resolved:?} is incompatible with the Jacobian type returned by eval_jacobian"
        ))),
    }
}

/// Prepared weighted Jacobian state at the current accepted iterate `x_k`, allowing multiple
/// damping trials (`λ₁, λ₂, …`) without recomputing `J_w`, `J_wᵀ J_w`, or `g`.
#[allow(clippy::large_enum_variant)]
enum PreparedIteration<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    Dense {
        jw: DenseMatrix<R, F>,
        /// Optional precomputed normal matrix `H = J_wᵀ J_w` (formed once for `DenseCholesky`).
        h: Option<DenseMatrix<R, F>>,
        d2: DeviceVec<R, F>,
        g: DeviceVec<R, F>,
    },
    Sparse {
        jw: CsrMatrix<R, F>,
        jwt: Option<CsrMatrix<R, F>>,
        d2: DeviceVec<R, F>,
        g: DeviceVec<R, F>,
        /// True when `cached_sparse` holds the current `H = J_wᵀ J_w`.
        uses_cached_h: bool,
    },
    Operator {
        d2: DeviceVec<R, F>,
        g: DeviceVec<R, F>,
    },
}

#[allow(clippy::too_many_arguments)]
fn prepare_iteration<R, F>(
    client: &ComputeClient<R>,
    jac: &NllsJacobian<R, F>,
    sqrt_w: &DeviceVec<R, F>,
    rw: &DeviceVec<R, F>,
    solver_kind: NllsLinearSolver,
    jacobi_scaling: bool,
    min_diag: f64,
    max_diag: f64,
    ordering: Ordering,
    cached_sparse: &mut Option<CachedSparseNormalPlan<R, F>>,
) -> Result<PreparedIteration<R, F>>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
{
    match jac {
        NllsJacobian::Dense(j_mat) => {
            let n = j_mat.ncols();
            let jw = scale_dense_rows(client, j_mat, sqrt_w);
            let d2 = compute_diag_scaling_dense(client, &jw, jacobi_scaling, min_diag, max_diag);
            let mut g = DeviceVec::<R, F>::zeros(client, n);
            gemv(
                client,
                Transpose::Trans,
                F::new(1.0),
                &jw,
                rw,
                F::new(0.0),
                &mut g,
            )?;
            let h = if solver_kind == NllsLinearSolver::DenseCholesky {
                let mut h_mat = DenseMatrix::<R, F>::zeros(client, n, n);
                gemm(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &jw,
                    &jw,
                    F::new(0.0),
                    &mut h_mat,
                )?;
                Some(h_mat)
            } else {
                None
            };
            Ok(PreparedIteration::Dense { jw, h, d2, g })
        }
        NllsJacobian::Sparse(j_csr) => {
            let n = j_csr.ncols();
            let jw = scale_csr_rows(client, j_csr, sqrt_w)?;

            if solver_kind == NllsLinearSolver::SparseCholesky {
                let need_reanalyze = match cached_sparse.as_ref() {
                    Some(c) => c.j_nnz != jw.nnz() || !c.has_full_diag,
                    None => true,
                };
                if need_reanalyze {
                    let t_plan = CsrTransposePlan::analyze(client, &jw)?;
                    let jt = t_plan.transpose(client, &jw)?;
                    let gram_plan = CsrSpgemmPlan::analyze(client, &jt, &jw)?;
                    let h_raw = gram_plan.compute(client, &jt, &jw)?;
                    let (h, has_full_diag) = ensure_csr_full_diagonal(client, h_raw)?;
                    let chol = SparseCholesky::analyze_csr(client, &h, ordering)?;
                    *cached_sparse = Some(CachedSparseNormalPlan {
                        j_nnz: jw.nnz(),
                        t_plan,
                        gram_plan,
                        jt,
                        h,
                        has_full_diag,
                        chol,
                    });
                } else if let Some(c) = cached_sparse.as_mut() {
                    c.t_plan.update_values(client, &jw, &mut c.jt)?;
                    c.gram_plan.update_values(client, &c.jt, &jw, &mut c.h)?;
                }
                let c = cached_sparse.as_ref().unwrap();
                let d2 = compute_diag_scaling_csr_transpose(
                    client,
                    &c.jt,
                    jacobi_scaling,
                    min_diag,
                    max_diag,
                );
                let mut g = DeviceVec::<R, F>::zeros(client, n);
                csr_spmv(client, F::new(1.0), &c.jt, rw, F::new(0.0), &mut g)?;
                Ok(PreparedIteration::Sparse {
                    jw,
                    jwt: None,
                    d2,
                    g,
                    uses_cached_h: true,
                })
            } else {
                let t_plan = CsrTransposePlan::analyze(client, &jw)?;
                let jwt = t_plan.transpose(client, &jw)?;
                let d2 = compute_diag_scaling_csr_transpose(
                    client,
                    &jwt,
                    jacobi_scaling,
                    min_diag,
                    max_diag,
                );
                let mut g = DeviceVec::<R, F>::zeros(client, n);
                csr_spmv(client, F::new(1.0), &jwt, rw, F::new(0.0), &mut g)?;
                Ok(PreparedIteration::Sparse {
                    jw,
                    jwt: Some(jwt),
                    d2,
                    g,
                    uses_cached_h: false,
                })
            }
        }
        NllsJacobian::Operator(op) => {
            let n = op.ncols();
            let mut g = DeviceVec::<R, F>::zeros(client, n);
            let mut wrw = DeviceVec::<R, F>::uninit(client, rw.len());
            elem_mul_gpu(client, rw, sqrt_w, &mut wrw);
            op.apply_transpose(client, &wrw, &mut g)?;
            // Matrix-free operator: use identity scaling (column norms aren't explicitly exposed).
            let d2 = DeviceVec::from_slice(client, &vec![F::new(1.0); n]);
            Ok(PreparedIteration::Operator { d2, g })
        }
    }
}

/// Apply `y = J_w p` using the prepared iteration data.
fn apply_jw<R, F>(
    client: &ComputeClient<R>,
    jac: &NllsJacobian<R, F>,
    prep: &PreparedIteration<R, F>,
    sqrt_w: &DeviceVec<R, F>,
    p: &DeviceVec<R, F>,
    out_m: &mut DeviceVec<R, F>,
) -> Result<()>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
{
    match (prep, jac) {
        (PreparedIteration::Dense { jw, .. }, _) => gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            jw,
            p,
            F::new(0.0),
            out_m,
        ),
        (PreparedIteration::Sparse { jw, .. }, _) => {
            csr_spmv(client, F::new(1.0), jw, p, F::new(0.0), out_m)
        }
        (PreparedIteration::Operator { .. }, NllsJacobian::Operator(op)) => {
            let mut tmp = DeviceVec::<R, F>::uninit(client, out_m.len());
            op.apply(client, p, &mut tmp)?;
            elem_mul_gpu(client, &tmp, sqrt_w, out_m);
            Ok(())
        }
        _ => unreachable!(),
    }
}

/// Solve the damped normal / augmented least-squares step:
/// `min_{Δx} ‖J_w Δx + r_w‖₂² + λ ‖diag(d_2)^(1/2) Δx‖₂²`.
#[allow(clippy::too_many_arguments)]
fn solve_damped_step<R, F>(
    client: &ComputeClient<R>,
    jac: &NllsJacobian<R, F>,
    prep: &PreparedIteration<R, F>,
    sqrt_w: &DeviceVec<R, F>,
    rw: &DeviceVec<R, F>,
    lambda: f64,
    solver_kind: NllsLinearSolver,
    ordering: Ordering,
    linear_rtol: f64,
    linear_max_iters: usize,
    cached_sparse: &mut Option<CachedSparseNormalPlan<R, F>>,
    dx: &mut DeviceVec<R, F>,
) -> Result<()>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
{
    match (solver_kind, prep) {
        (NllsLinearSolver::DenseCholesky, PreparedIteration::Dense { h, d2, g, .. }) => {
            let n = g.len();
            let h_src = h.as_ref().expect("DenseCholesky requires precomputed H");
            let mut h_damp = DenseMatrix::<R, F>::uninit(client, n, n);
            h_damp.copy_from(client, h_src)?;
            if lambda > 0.0 {
                let (cc, cd) = launch_config_1d(n);
                unsafe {
                    add_dense_diag_scaled_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        h_damp.as_array_arg(),
                        d2.as_array_arg(),
                        f64_to_f(lambda),
                        n as u32,
                    );
                }
            }
            potrf(client, &mut h_damp)?;
            dx.copy_from(client, g)?;
            scal(client, F::new(-1.0), dx)?;
            potrs_vec(client, &h_damp, dx)?;
            Ok(())
        }
        (NllsLinearSolver::DenseQr, PreparedIteration::Dense { jw, d2, .. }) => {
            let m = jw.nrows();
            let n = jw.ncols();
            let damp = sqrt_scaled_vec(client, d2, lambda);
            let aug = DenseMatrix::<R, F>::uninit(client, m + n, n);
            let (cc, cd) = launch_config_1d((m + n) * n);
            unsafe {
                build_augmented_dense_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    jw.as_array_arg(),
                    damp.as_array_arg(),
                    aug.as_array_arg(),
                    m as u32,
                    n as u32,
                );
            }
            let rhs = DeviceVec::<R, F>::uninit(client, m + n);
            let (cc_r, cd_r) = launch_config_1d(m + n);
            unsafe {
                build_augmented_rhs_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_r,
                    cd_r,
                    rw.as_array_arg(),
                    rhs.as_array_arg(),
                    m as u32,
                    n as u32,
                );
            }
            let sol = qr_solve(client, &aug, &rhs)?;
            dx.copy_from(client, &sol)?;
            Ok(())
        }
        (
            NllsLinearSolver::SparseCholesky,
            PreparedIteration::Sparse {
                d2,
                g,
                uses_cached_h: true,
                ..
            },
        ) => {
            let c = cached_sparse
                .as_mut()
                .expect("SparseCholesky plan must be cached");
            let mut diag_shift = DeviceVec::<R, F>::uninit(client, d2.len());
            diag_shift.copy_from(client, d2)?;
            scal(client, f64_to_f(lambda), &mut diag_shift)?;
            c.chol.factorize_shifted_diag(client, &c.h, &diag_shift)?;
            let mut neg_g = DeviceVec::<R, F>::uninit(client, g.len());
            neg_g.copy_from(client, g)?;
            scal(client, F::new(-1.0), &mut neg_g)?;
            c.chol.solve(client, &neg_g, dx)?;
            Ok(())
        }
        (NllsLinearSolver::SparseQr, PreparedIteration::Sparse { jw, d2, .. }) => {
            let m = jw.nrows();
            let n = jw.ncols();
            let damp = sqrt_scaled_vec(client, d2, lambda);
            let aug = build_augmented_sparse_csr(client, jw, &damp)?;
            let rhs = DeviceVec::<R, F>::uninit(client, m + n);
            let (cc_r, cd_r) = launch_config_1d(m + n);
            unsafe {
                build_augmented_rhs_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_r,
                    cd_r,
                    rw.as_array_arg(),
                    rhs.as_array_arg(),
                    m as u32,
                    n as u32,
                );
            }
            let mut sqr = SparseQr::analyze_csr(client, &aug, ordering)?;
            sqr.factorize(client, &aug)?;
            sqr.solve_ls(client, &rhs, dx)?;
            Ok(())
        }
        (NllsLinearSolver::Lsqr | NllsLinearSolver::Lsmr, _) => {
            let m = rw.len();
            let n = dx.len();
            let d2 = match prep {
                PreparedIteration::Dense { d2, .. }
                | PreparedIteration::Sparse { d2, .. }
                | PreparedIteration::Operator { d2, .. } => d2,
            };
            let damp = if lambda > 0.0 {
                Some(sqrt_scaled_vec(client, d2, lambda))
            } else {
                None
            };
            let mut neg_rw = DeviceVec::<R, F>::uninit(client, m);
            neg_rw.copy_from(client, rw)?;
            scal(client, F::new(-1.0), &mut neg_rw)?;
            // Zero initial guess for damped step.
            let zeros = DeviceVec::<R, F>::zeros(client, n);
            dx.copy_from(client, &zeros)?;
            let kcfg = IterativeConfig {
                max_iters: linear_max_iters,
                rtol: linear_rtol,
                atol: 0.0,
                check_interval: 5,
            };
            let id = IdentityPreconditioner;
            match (prep, jac) {
                (PreparedIteration::Dense { jw, .. }, _) => {
                    let op = DenseRectOp { a: jw };
                    if solver_kind == NllsLinearSolver::Lsqr {
                        let mut s = LsqrSolver::<R, F>::new(client, m, n);
                        let _ = s.solve(client, &op, &id, damp.as_ref(), &neg_rw, dx, &kcfg)?;
                    } else {
                        let mut s = LsmrSolver::<R, F>::new(client, m, n);
                        let _ = s.solve(client, &op, &id, damp.as_ref(), &neg_rw, dx, &kcfg)?;
                    }
                }
                (
                    PreparedIteration::Sparse {
                        jw, jwt: Some(jwt), ..
                    },
                    _,
                ) => {
                    let op = WeightedCsrOp { a: jw, at: jwt };
                    if solver_kind == NllsLinearSolver::Lsqr {
                        let mut s = LsqrSolver::<R, F>::new(client, m, n);
                        let _ = s.solve(client, &op, &id, damp.as_ref(), &neg_rw, dx, &kcfg)?;
                    } else {
                        let mut s = LsmrSolver::<R, F>::new(client, m, n);
                        let _ = s.solve(client, &op, &id, damp.as_ref(), &neg_rw, dx, &kcfg)?;
                    }
                }
                (PreparedIteration::Operator { .. }, NllsJacobian::Operator(inner_op)) => {
                    let op = WeightedRectOp {
                        inner: inner_op.as_ref(),
                        sqrt_w,
                        tmp_m: std::cell::RefCell::new(DeviceVec::zeros(client, m)),
                    };
                    if solver_kind == NllsLinearSolver::Lsqr {
                        let mut s = LsqrSolver::<R, F>::new(client, m, n);
                        let _ = s.solve(client, &op, &id, damp.as_ref(), &neg_rw, dx, &kcfg)?;
                    } else {
                        let mut s = LsmrSolver::<R, F>::new(client, m, n);
                        let _ = s.solve(client, &op, &id, damp.as_ref(), &neg_rw, dx, &kcfg)?;
                    }
                }
                _ => unreachable!(),
            }
            Ok(())
        }
        _ => Err(LibreSparseError::InvalidConfig(
            "mismatched linear solver and prepared Jacobian state".to_string(),
        )),
    }
}

// ============================================================================
// 1. Levenberg-Marquardt Solver
// ============================================================================

/// Turnkey GPU **Levenberg–Marquardt** nonlinear least-squares solver.
///
/// Minimizes `(1/2) Σ_b ρ(‖r_b(x)‖₂²)` on GPU using Iteratively Reweighted Least Squares
/// (IRLS) for robust losses, optional Jacobi column scaling `D`, Nielsen's smooth damping
/// update (`factor = max(1/3, 1 − (2 ρ − 1)³)` on acceptance, `λ ← λ ν, ν ← 2 ν` on
/// rejection), and pluggable dense, sparse, matrix-free (`LSQR` / `LSMR`), or Ceres-style
/// [`BlockSchurEliminator`] linear subproblem solvers.
///
/// Reuses the weighted Jacobian `J_w`, gradient `g = J_wᵀ r_w`, and normal matrix
/// `H = J_wᵀ J_w` (plus cached sparse symbolic plans for fixed sparsity patterns) across
/// inner damping retries so rejected trial steps incur zero extra Jacobian evaluations or
/// symbolic factorizations.
///
/// # Common Use Cases
///
/// - Nonlinear curve fitting, parameter estimation, and scientific inverse problems.
/// - Robust outlier-resistant sensor calibration, ICP registration, and pose-graph SLAM.
/// - Large-scale Bundle Adjustment via [`Self::solve_block_schur`].
///
/// # References
///
/// - K. Levenberg (1944), *A Method for the Solution of Certain Non-Linear Problems in
///   Least Squares*, Quart. Appl. Math. 2(2), 164–168.
/// - D. W. Marquardt (1963), *An Algorithm for Least-Squares Estimation of Nonlinear
///   Parameters*, J. Soc. Indust. Appl. Math. 11(2), 431–441.
/// - K. Madsen, H. B. Nielsen, and O. Tingleff (2004), *Methods for Non-Linear Least
///   Squares Problems* (2nd ed.), DTU Informatics.
pub struct LevenbergMarquardtSolver {
    config: LmConfig,
}

impl LevenbergMarquardtSolver {
    /// Create a new GPU Levenberg–Marquardt solver with the given [`LmConfig`].
    ///
    /// # Parameters
    ///
    /// - `config`: [`LmConfig`] specifying stopping tolerances, damping schedule, robust
    ///   loss, linear subproblem backend, and Jacobi scaling options.
    ///
    /// # Returns
    ///
    /// A configured [`LevenbergMarquardtSolver`] instance ready to call [`Self::solve`] or
    /// [`Self::solve_block_schur`].
    pub fn new(config: LmConfig) -> Self {
        Self { config }
    }

    /// Solve a general GPU nonlinear least-squares problem (`Dense`, `Sparse`, or
    /// `Operator` Jacobian) starting from `x`, updating `x` in place to the converged
    /// parameter vector.
    ///
    /// At each outer iteration:
    /// 1. Evaluates the robust cost and IRLS square-root weights via
    ///    [`eval_robust_loss_and_weights`] and scales `r_w = √w ⊙ r`, `J_w = diag(√w) J`.
    /// 2. Checks the Euclidean 2-norm gradient stopping criterion `‖J_wᵀ r_w‖₂ ≤ grad_tol`.
    /// 3. Solves the damped subproblem `min_{Δx} ‖J_w Δx + r_w‖₂² + λ ‖D^(1/2) Δx‖₂²` using
    ///    the configured [`NllsLinearSolver`], retrying up to `max_inner_rejections` times
    ///    with increasing `λ` until a trial step achieves positive gain ratio `ρ > 0`.
    /// 4. Updates `λ` via Nielsen's smooth schedule and checks step and cost tolerances.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `problem`: User problem implementing [`NllsProblem`].
    /// - `x`: Initial parameter guess of length `problem.num_params()` on GPU, overwritten
    ///   in place with the best accepted iterate.
    ///
    /// # Returns
    ///
    /// An [`NllsReport`] detailing convergence status, termination reason, outer iteration
    /// and evaluation counts, initial and final robust costs, final gradient 2-norm, and
    /// final damping parameter `λ`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::EmptyInput`] if `problem.num_residuals() == 0` or
    ///   `problem.num_params() == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != problem.num_params()`.
    /// - [`LibreSparseError::InvalidConfig`] if `config.linear_solver` is incompatible with
    ///   the [`NllsJacobian`] variant returned by [`NllsProblem::eval_jacobian`], or if
    ///   robust loss / residual block parameters are invalid.
    /// - Errors propagated from `problem.eval_residual`, `problem.eval_jacobian`, or
    ///   underlying GPU BLAS/sparse operations.
    ///
    /// # References
    ///
    /// - K. Madsen, H. B. Nielsen, and O. Tingleff (2004), *Methods for Non-Linear Least
    ///   Squares Problems* (2nd ed.), DTU Informatics.
    /// - J. Nocedal and S. J. Wright (2006), *Numerical Optimization* (2nd ed.), Chapter 10,
    ///   Springer.
    pub fn solve<R, F, P>(
        &self,
        client: &ComputeClient<R>,
        problem: &mut P,
        x: &mut DeviceVec<R, F>,
    ) -> Result<NllsReport>
    where
        R: Runtime,
        F: Float + CubeElement + num_traits::Float,
        P: NllsProblem<R, F> + ?Sized,
    {
        let m = problem.num_residuals();
        let n = problem.num_params();
        let bs = problem.residual_block_size();
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput(
                "LevenbergMarquardtSolver::solve",
            ));
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LevenbergMarquardtSolver::solve x length",
                expected: n,
                actual: x.len(),
            });
        }

        let cfg = &self.config;
        let mut r = DeviceVec::<R, F>::zeros(client, m);
        let mut r_trial = DeviceVec::<R, F>::zeros(client, m);
        let mut sqrt_w = DeviceVec::<R, F>::zeros(client, m);
        let mut sqrt_w_trial = DeviceVec::<R, F>::zeros(client, m);
        let mut rw = DeviceVec::<R, F>::zeros(client, m);
        let mut jp = DeviceVec::<R, F>::zeros(client, m);
        let mut dx = DeviceVec::<R, F>::zeros(client, n);
        let mut x_trial = DeviceVec::<R, F>::zeros(client, n);

        problem.eval_residual(client, x, &mut r)?;
        let mut residual_evals = 1usize;
        let mut jacobian_evals = 0usize;
        let mut linear_solves = 0usize;

        let mut cost = eval_robust_loss_and_weights(client, &r, bs, cfg.loss, &mut sqrt_w)?;
        let initial_cost = cost;
        let mut lambda = cfg.initial_lambda.clamp(cfg.min_lambda, cfg.max_lambda);
        let mut nu = 2.0f64; // Nielsen smooth damping growth factor
        let mut cached_sparse: Option<CachedSparseNormalPlan<R, F>> = None;
        let mut grad_norm = f64::INFINITY;

        for iter in 0..cfg.max_iters {
            elem_mul_gpu(client, &r, &sqrt_w, &mut rw);
            let jac = problem.eval_jacobian(client, x)?;
            jacobian_evals += 1;
            let solver_kind = resolve_linear_solver(cfg.linear_solver, &jac)?;
            let prep = prepare_iteration(
                client,
                &jac,
                &sqrt_w,
                &rw,
                solver_kind,
                cfg.jacobi_scaling,
                cfg.min_diagonal,
                cfg.max_diagonal,
                cfg.ordering.clone(),
                &mut cached_sparse,
            )?;
            let (g_vec, d2_vec) = match &prep {
                PreparedIteration::Dense { g, d2, .. }
                | PreparedIteration::Sparse { g, d2, .. }
                | PreparedIteration::Operator { g, d2 } => (g, d2),
            };
            grad_norm = f_to_f64(nrm2(client, g_vec)?);
            if grad_norm <= cfg.grad_tol {
                return Ok(NllsReport {
                    converged: true,
                    termination: NllsTermination::GradientTol,
                    iterations: iter,
                    residual_evals,
                    jacobian_evals,
                    linear_solves,
                    initial_cost,
                    final_cost: cost,
                    grad_norm,
                    final_trust_param: lambda,
                });
            }

            let mut accepted = false;
            for _reject in 0..cfg.max_inner_rejections {
                linear_solves += 1;
                let step_res = solve_damped_step(
                    client,
                    &jac,
                    &prep,
                    &sqrt_w,
                    &rw,
                    lambda,
                    solver_kind,
                    cfg.ordering.clone(),
                    cfg.linear_rtol,
                    cfg.linear_max_iters,
                    &mut cached_sparse,
                    &mut dx,
                );
                if step_res.is_err() {
                    lambda = (lambda * nu).min(cfg.max_lambda);
                    nu *= 2.0;
                    if lambda >= cfg.max_lambda {
                        break;
                    }
                    continue;
                }

                let dx_norm = f_to_f64(nrm2(client, &dx)?);
                let x_norm = f_to_f64(nrm2(client, x)?);
                if dx_norm <= cfg.step_tol * (x_norm + cfg.step_tol) {
                    return Ok(NllsReport {
                        converged: true,
                        termination: NllsTermination::StepTol,
                        iterations: iter + 1,
                        residual_evals,
                        jacobian_evals,
                        linear_solves,
                        initial_cost,
                        final_cost: cost,
                        grad_norm,
                        final_trust_param: lambda,
                    });
                }

                // Exact quadratic model predicted decrease:
                // pred = -g^T dx - 0.5 * ||J_w dx||_2^2  (always > 0 for damped GN step)
                apply_jw(client, &jac, &prep, &sqrt_w, &dx, &mut jp)?;
                let g_dot_dx = f_to_f64(dot(client, g_vec, &dx)?.to_host(client)?);
                let jp_norm = f_to_f64(nrm2(client, &jp)?);
                let mut pred = -g_dot_dx - 0.5 * jp_norm * jp_norm;
                if pred <= 0.0 {
                    // Fallback to Nielsen identity: 0.5 * dx^T (lambda * D * dx - g)
                    let dx_d_dx = weighted_inner_product(client, d2_vec, &dx, &dx)?;
                    pred = 0.5 * (lambda * dx_d_dx - g_dot_dx);
                }

                // Evaluate candidate x_trial = x + dx
                x_trial.copy_from(client, x)?;
                axpby(client, F::new(1.0), &dx, F::new(1.0), &mut x_trial)?;
                problem.eval_residual(client, &x_trial, &mut r_trial)?;
                residual_evals += 1;
                let trial_cost = eval_robust_loss_and_weights(
                    client,
                    &r_trial,
                    bs,
                    cfg.loss,
                    &mut sqrt_w_trial,
                )?;

                let actual_red = cost - trial_cost;
                let rho = if pred > 0.0 {
                    actual_red / pred
                } else if actual_red > 0.0 {
                    1.0
                } else {
                    -1.0
                };

                if trial_cost.is_finite() && rho > 0.0 {
                    // Accept step!
                    let rel_cost_change = actual_red.abs() / cost.max(1.0);
                    x.copy_from(client, &x_trial)?;
                    std::mem::swap(&mut r, &mut r_trial);
                    std::mem::swap(&mut sqrt_w, &mut sqrt_w_trial);
                    cost = trial_cost;
                    // Nielsen smooth damping update
                    let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).clamp(cfg.min_lambda, cfg.max_lambda);
                    nu = 2.0;
                    accepted = true;

                    if rel_cost_change <= cfg.cost_tol {
                        return Ok(NllsReport {
                            converged: true,
                            termination: NllsTermination::CostTol,
                            iterations: iter + 1,
                            residual_evals,
                            jacobian_evals,
                            linear_solves,
                            initial_cost,
                            final_cost: cost,
                            grad_norm,
                            final_trust_param: lambda,
                        });
                    }
                    break;
                } else {
                    lambda = (lambda * nu).min(cfg.max_lambda);
                    nu *= 2.0;
                    if lambda >= cfg.max_lambda {
                        break;
                    }
                }
            }

            if !accepted {
                return Ok(NllsReport {
                    converged: false,
                    termination: NllsTermination::NumericalFailure,
                    iterations: iter + 1,
                    residual_evals,
                    jacobian_evals,
                    linear_solves,
                    initial_cost,
                    final_cost: cost,
                    grad_norm,
                    final_trust_param: lambda,
                });
            }
        }

        Ok(NllsReport {
            converged: false,
            termination: NllsTermination::MaxIters,
            iterations: cfg.max_iters,
            residual_evals,
            jacobian_evals,
            linear_solves,
            initial_cost,
            final_cost: cost,
            grad_norm,
            final_trust_param: lambda,
        })
    }

    /// Solve a Ceres-style Bundle Adjustment / SLAM [`BlockSchurProblem`] using GPU
    /// [`BlockSchurEliminator`] (`DenseSchur`, `SparseSchur`, or `IterativeSchur`).
    ///
    /// At each outer iteration, assembles the partitioned normal equations `(B, E, C, g_B, g_C)`
    /// via [`BlockSchurProblem::eval_normal_equations`], checks the Euclidean 2-norm gradient
    /// `√(‖g_B‖₂² + ‖g_C‖₂²) ≤ grad_tol`, and solves the damped Schur complement system
    ///
    /// `(B_λ − E C_λ⁻¹ Eᵀ) Δx_B = −g_B + E C_λ⁻¹ g_C`,
    /// `Δx_C = C_λ⁻¹ (−g_C − Eᵀ Δx_B)`
    ///
    /// on GPU using the chosen [`BlockSchurMethod`] (caching the symbolic
    /// [`BlockSchurEliminator`] and, for [`BlockSchurMethod::SparseSchur`], the CSR Schur
    /// plan and [`SparseCholesky`] symbolic analysis across iterations). Updates damping `λ`
    /// with Nielsen's smooth schedule.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `problem`: User problem implementing [`BlockSchurProblem`].
    /// - `x`: Initial combined parameter vector `[x_B; x_C]` of length
    ///   `problem.n_b() + problem.n_c()` on GPU, updated in place to the best accepted iterate.
    /// - `method`: [`BlockSchurMethod`] selecting dense Cholesky (`DenseSchur`), sparse
    ///   Cholesky (`SparseSchur`), or matrix-free Jacobi-PCG (`IterativeSchur`) on the
    ///   reduced Schur complement.
    ///
    /// # Returns
    ///
    /// An [`NllsReport`] detailing convergence status, termination reason, outer iteration
    /// and evaluation counts, initial and final robust costs, final gradient 2-norm, and
    /// final damping parameter `λ`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::EmptyInput`] if `problem.n_b() == 0` or `problem.n_c() == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != problem.n_b() + problem.n_c()`.
    /// - Errors propagated from `problem.eval_cost`, `problem.eval_normal_equations`,
    ///   [`BlockSchurEliminator`], or underlying GPU BLAS/sparse operations.
    ///
    /// # References
    ///
    /// - B. Triggs, P. F. McLauchlan, R. I. Hartley, and A. W. Fitzgibbon (2000),
    ///   *Bundle Adjustment — A Modern Synthesis*, LNCS 1883, 298–372.
    /// - S. Agarwal, N. Snavely, S. M. Seitz, and R. Szeliski (2010), *Bundle Adjustment
    ///   in the Large*, ECCV 2010, LNCS 6312, 29–42.
    pub fn solve_block_schur<R, F, P>(
        &self,
        client: &ComputeClient<R>,
        problem: &mut P,
        x: &mut DeviceVec<R, F>,
        method: BlockSchurMethod,
    ) -> Result<NllsReport>
    where
        R: Runtime,
        F: Float + CubeElement + num_traits::Float,
        P: BlockSchurProblem<R, F> + ?Sized,
    {
        let n_b = problem.n_b();
        let n_c = problem.n_c();
        let n = n_b + n_c;
        if n_b == 0 || n_c == 0 {
            return Err(LibreSparseError::EmptyInput(
                "LevenbergMarquardtSolver::solve_block_schur",
            ));
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "solve_block_schur x length",
                expected: n,
                actual: x.len(),
            });
        }

        let cfg = &self.config;
        let mut cost = problem.eval_cost(client, x)?;
        let initial_cost = cost;
        let mut residual_evals = 1usize;
        let mut jacobian_evals = 0usize;
        let mut linear_solves = 0usize;
        let mut lambda = cfg.initial_lambda.clamp(cfg.min_lambda, cfg.max_lambda);
        let mut nu = 2.0f64;
        let mut grad_norm = f64::INFINITY;

        let mut eliminator: Option<BlockSchurEliminator<R, F>> = None;
        let mut schur_csr_plan: Option<SchurCsrPlan<R>> = None;
        let mut schur_csr: Option<CsrMatrix<R, F>> = None;
        let mut sparse_schur_chol: Option<SparseCholesky<R, F>> = None;
        let mut c_meta_gpu: Option<Handle> = None;

        let mut g_s = DeviceVec::<R, F>::zeros(client, n_b);
        let mut dx_b = DeviceVec::<R, F>::zeros(client, n_b);
        let mut dx_c = DeviceVec::<R, F>::zeros(client, n_c);
        let dx = DeviceVec::<R, F>::zeros(client, n);
        let mut x_trial = DeviceVec::<R, F>::zeros(client, n);
        let mut neg_gb = DeviceVec::<R, F>::zeros(client, n_b);
        let mut neg_gc = DeviceVec::<R, F>::zeros(client, n_c);

        for iter in 0..cfg.max_iters {
            let neq = problem.eval_normal_equations(client, x)?;
            jacobian_evals += 1;

            if eliminator.is_none() {
                eliminator = Some(BlockSchurEliminator::analyze(client, &neq.e)?);
                let mut meta_u32 = Vec::with_capacity(neq.c_block_dims.len() * 3);
                let mut val_off = 0u32;
                let mut vec_off = 0u32;
                for &d in &neq.c_block_dims {
                    meta_u32.push(val_off);
                    meta_u32.push(vec_off);
                    meta_u32.push(d as u32);
                    val_off += (d * d) as u32;
                    vec_off += d as u32;
                }
                c_meta_gpu = Some(client.create_from_slice(u32::as_bytes(&meta_u32)));
            }
            let elim = eliminator.as_mut().unwrap();
            let c_meta_h = c_meta_gpu.as_ref().unwrap();
            let num_c_blocks = neq.c_block_dims.len();

            let gb_n = f_to_f64(nrm2(client, &neq.g_b)?);
            let gc_n = f_to_f64(nrm2(client, &neq.g_c)?);
            grad_norm = gb_n.hypot(gc_n);
            if grad_norm <= cfg.grad_tol {
                return Ok(NllsReport {
                    converged: true,
                    termination: NllsTermination::GradientTol,
                    iterations: iter,
                    residual_evals,
                    jacobian_evals,
                    linear_solves,
                    initial_cost,
                    final_cost: cost,
                    grad_norm,
                    final_trust_param: lambda,
                });
            }

            neg_gb.copy_from(client, &neq.g_b)?;
            scal(client, F::new(-1.0), &mut neg_gb)?;
            neg_gc.copy_from(client, &neq.g_c)?;
            scal(client, F::new(-1.0), &mut neg_gc)?;

            let c_damped = DeviceVec::<R, F>::uninit(client, neq.c_diag_blocks.len());
            let mut accepted = false;

            for _reject in 0..cfg.max_inner_rejections {
                linear_solves += 1;

                // 1. Damp C blocks on GPU: C_damped = C + lambda * diag(diag_c)
                let (cc_c, cd_c) = launch_config_1d(num_c_blocks);
                let c_meta_arg =
                    unsafe { ArrayArg::from_raw_parts(c_meta_h.clone(), num_c_blocks * 3) };
                unsafe {
                    add_packed_c_diag_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_c,
                        cd_c,
                        neq.c_diag_blocks.as_array_arg(),
                        neq.diag_c.as_array_arg(),
                        c_meta_arg,
                        c_damped.as_array_arg(),
                        f64_to_f(lambda),
                        num_c_blocks as u32,
                    );
                }

                // 2. Damp B CSR on host/GPU: B_damped = B + lambda * diag(diag_b)
                let (brp, bci, mut bvals) = neq.b_csr.to_host(client)?;
                let diag_b_h = neq.diag_b.to_vec(client)?;
                let lam_f: F = f64_to_f(lambda);
                for i in 0..n_b {
                    let s = brp[i] as usize;
                    let e = brp[i + 1] as usize;
                    for k in s..e {
                        if bci[k] as usize == i {
                            bvals[k] += lam_f * diag_b_h[i];
                            break;
                        }
                    }
                }
                let b_damped = CsrMatrix::from_host(client, n_b, n_b, &brp, &bci, &bvals)?;

                // 3. Factor C_damped and eliminate RHS
                let step_ok = (|| -> Result<()> {
                    elim.factorize_c(client, &c_damped, &neq.e)?;
                    elim.eliminate_rhs(client, &neq.e, &neg_gb, &neg_gc, &mut g_s)?;
                    match method {
                        BlockSchurMethod::DenseSchur => {
                            let b_dense = crate::sparse_ops::csr_to_dense(client, &b_damped)?;
                            let mut s_dense = DenseMatrix::<R, F>::zeros(client, n_b, n_b);
                            elim.eliminate_dense(client, Some(&b_dense), &mut s_dense)?;
                            potrf(client, &mut s_dense)?;
                            dx_b.copy_from(client, &g_s)?;
                            potrs_vec(client, &s_dense, &mut dx_b)?;
                        }
                        BlockSchurMethod::SparseSchur => {
                            if schur_csr_plan.is_none() {
                                let plan = elim.build_csr_plan(client, Some((&brp, &bci)))?;
                                let s_mat = plan.allocate_schur_csr::<F>(client)?;
                                sparse_schur_chol = Some(SparseCholesky::analyze_csr(
                                    client,
                                    &s_mat,
                                    cfg.ordering.clone(),
                                )?);
                                schur_csr = Some(s_mat);
                                schur_csr_plan = Some(plan);
                            }
                            let plan = schur_csr_plan.as_ref().unwrap();
                            let s_mat = schur_csr.as_mut().unwrap();
                            elim.eliminate_csr(client, plan, Some(&b_damped), s_mat)?;
                            let chol = sparse_schur_chol.as_mut().unwrap();
                            chol.factorize(client, s_mat)?;
                            chol.solve(client, &g_s, &mut dx_b)?;
                        }
                        BlockSchurMethod::IterativeSchur => {
                            let schur_op = elim.as_linear_operator(client, &b_damped, &neq.e);
                            let precond = JacobiPreconditioner::from_csr(client, &b_damped)?;
                            let zeros_b = DeviceVec::<R, F>::zeros(client, n_b);
                            dx_b.copy_from(client, &zeros_b)?;
                            let kcfg = IterativeConfig {
                                max_iters: cfg.linear_max_iters,
                                rtol: cfg.linear_rtol,
                                atol: 0.0,
                                check_interval: 5,
                            };
                            let _ = pcg_solve(client, &schur_op, &precond, &g_s, &mut dx_b, &kcfg)?;
                        }
                    }
                    elim.back_substitute(client, &neq.e, &dx_b, &mut dx_c)?;
                    Ok(())
                })();

                if step_ok.is_err() {
                    lambda = (lambda * nu).min(cfg.max_lambda);
                    nu *= 2.0;
                    if lambda >= cfg.max_lambda {
                        break;
                    }
                    continue;
                }

                // Concatenate dx = [dx_b; dx_c] on GPU
                let (cc_cat, cd_cat) = launch_config_1d(n);
                unsafe {
                    concat_two_vecs_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_cat,
                        cd_cat,
                        dx_b.as_array_arg(),
                        dx_c.as_array_arg(),
                        dx.as_array_arg(),
                        n_b as u32,
                        n_c as u32,
                    );
                }

                let dx_norm = f_to_f64(nrm2(client, &dx)?);
                let x_norm = f_to_f64(nrm2(client, x)?);
                if dx_norm <= cfg.step_tol * (x_norm + cfg.step_tol) {
                    return Ok(NllsReport {
                        converged: true,
                        termination: NllsTermination::StepTol,
                        iterations: iter + 1,
                        residual_evals,
                        jacobian_evals,
                        linear_solves,
                        initial_cost,
                        final_cost: cost,
                        grad_norm,
                        final_trust_param: lambda,
                    });
                }

                // Exact LM predicted reduction: 0.5 * (lambda * dx^T D dx - g^T dx)
                let gb_dot = f_to_f64(dot(client, &neq.g_b, &dx_b)?.to_host(client)?);
                let gc_dot = f_to_f64(dot(client, &neq.g_c, &dx_c)?.to_host(client)?);
                let dxb_d = weighted_inner_product(client, &neq.diag_b, &dx_b, &dx_b)?;
                let dxc_d = weighted_inner_product(client, &neq.diag_c, &dx_c, &dx_c)?;
                let pred = 0.5 * (lambda * (dxb_d + dxc_d) - (gb_dot + gc_dot));

                x_trial.copy_from(client, x)?;
                axpby(client, F::new(1.0), &dx, F::new(1.0), &mut x_trial)?;
                let trial_cost = problem.eval_cost(client, &x_trial)?;
                residual_evals += 1;

                let actual_red = cost - trial_cost;
                let rho = if pred > 0.0 {
                    actual_red / pred
                } else if actual_red > 0.0 {
                    1.0
                } else {
                    -1.0
                };

                if trial_cost.is_finite() && rho > 0.0 {
                    let rel_cost = actual_red.abs() / cost.max(1.0);
                    x.copy_from(client, &x_trial)?;
                    cost = trial_cost;
                    let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).clamp(cfg.min_lambda, cfg.max_lambda);
                    nu = 2.0;
                    accepted = true;
                    if rel_cost <= cfg.cost_tol {
                        return Ok(NllsReport {
                            converged: true,
                            termination: NllsTermination::CostTol,
                            iterations: iter + 1,
                            residual_evals,
                            jacobian_evals,
                            linear_solves,
                            initial_cost,
                            final_cost: cost,
                            grad_norm,
                            final_trust_param: lambda,
                        });
                    }
                    break;
                } else {
                    lambda = (lambda * nu).min(cfg.max_lambda);
                    nu *= 2.0;
                    if lambda >= cfg.max_lambda {
                        break;
                    }
                }
            }

            if !accepted {
                return Ok(NllsReport {
                    converged: false,
                    termination: NllsTermination::NumericalFailure,
                    iterations: iter + 1,
                    residual_evals,
                    jacobian_evals,
                    linear_solves,
                    initial_cost,
                    final_cost: cost,
                    grad_norm,
                    final_trust_param: lambda,
                });
            }
        }

        Ok(NllsReport {
            converged: false,
            termination: NllsTermination::MaxIters,
            iterations: cfg.max_iters,
            residual_evals,
            jacobian_evals,
            linear_solves,
            initial_cost,
            final_cost: cost,
            grad_norm,
            final_trust_param: lambda,
        })
    }
}

// ============================================================================
// 2. Trust-Region Dogleg Solver (Powell's Dogleg)
// ============================================================================

/// Turnkey GPU **Trust-Region Dogleg** nonlinear least-squares solver (Powell's Dogleg).
///
/// Minimizes `(1/2) Σ_b ρ(‖r_b(x)‖₂²)` on GPU by computing the Cauchy steepest-descent
/// step `p_u` and Gauss–Newton step `p_gn` once per outer iteration, then interpolating
/// along the piecewise-linear dogleg path inside the ellipsoidal trust region
/// `‖p‖_D = √(pᵀ D p) ≤ Δ` with **zero extra linear factorizations** during inner radius
/// shrinks.
///
/// If the Gauss–Newton factorization is singular, the solver automatically retries with
/// `100×` larger diagonal regularization `gn_reg` up to 5 times before falling back to the
/// Cauchy step `p_u`. Trust-region radius updates follow Nocedal & Wright Algorithm 4.1
/// (`ρ < 0.25` shrinks `Δ ← 0.25 ‖p‖_D`; `ρ > 0.75` on the boundary doubles `Δ`).
///
/// # Common Use Cases
///
/// - Nonlinear least-squares problems with expensive linear factorizations where avoiding
///   refactorization on rejected trial steps improves wall-clock throughput.
/// - Robust curve fitting, sensor calibration, and sparse or matrix-free inverse problems.
///
/// # References
///
/// - M. J. D. Powell (1970), *A Hybrid Method for Nonlinear Equations*, in Numerical Methods
///   for Nonlinear Algebraic Equations, Gordon and Breach, 87–114.
/// - J. Nocedal and S. J. Wright (2006), *Numerical Optimization* (2nd ed.), Algorithm 4.1
///   and Section 4.1 (Dogleg Method), Springer.
pub struct DoglegSolver {
    config: DoglegConfig,
}

impl DoglegSolver {
    /// Create a new GPU Trust-Region Dogleg solver with the given [`DoglegConfig`].
    ///
    /// # Parameters
    ///
    /// - `config`: [`DoglegConfig`] specifying stopping tolerances, trust-region radius
    ///   bounds, acceptance threshold `η`, robust loss, linear subproblem backend, and
    ///   Jacobi scaling options.
    ///
    /// # Returns
    ///
    /// A configured [`DoglegSolver`] instance ready to call [`Self::solve`].
    pub fn new(config: DoglegConfig) -> Self {
        Self { config }
    }

    /// Solve a GPU nonlinear least-squares problem (`Dense`, `Sparse`, or `Operator`
    /// Jacobian) using Powell's Trust-Region Dogleg method, updating `x` in place to the
    /// converged parameter vector.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `problem`: User problem implementing [`NllsProblem`].
    /// - `x`: Initial parameter guess of length `problem.num_params()` on GPU, overwritten
    ///   in place with the best accepted iterate.
    ///
    /// # Returns
    ///
    /// An [`NllsReport`] detailing convergence status, termination reason, outer iteration
    /// and evaluation counts, initial and final robust costs, final gradient 2-norm, and
    /// final trust-region radius `Δ`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::EmptyInput`] if `problem.num_residuals() == 0` or
    ///   `problem.num_params() == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != problem.num_params()`.
    /// - [`LibreSparseError::InvalidConfig`] if `config.linear_solver` is incompatible with
    ///   the [`NllsJacobian`] variant returned by [`NllsProblem::eval_jacobian`], or if
    ///   robust loss / residual block parameters are invalid.
    /// - Errors propagated from `problem.eval_residual`, `problem.eval_jacobian`, or
    ///   underlying GPU BLAS/sparse operations.
    ///
    /// # References
    ///
    /// - M. J. D. Powell (1970), *A Hybrid Method for Nonlinear Equations*, in Numerical
    ///   Methods for Nonlinear Algebraic Equations, Gordon and Breach, 87–114.
    /// - J. Nocedal and S. J. Wright (2006), *Numerical Optimization* (2nd ed.), Chapter 4
    ///   and Chapter 10, Springer.
    pub fn solve<R, F, P>(
        &self,
        client: &ComputeClient<R>,
        problem: &mut P,
        x: &mut DeviceVec<R, F>,
    ) -> Result<NllsReport>
    where
        R: Runtime,
        F: Float + CubeElement + num_traits::Float,
        P: NllsProblem<R, F> + ?Sized,
    {
        let m = problem.num_residuals();
        let n = problem.num_params();
        let bs = problem.residual_block_size();
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("DoglegSolver::solve"));
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "DoglegSolver::solve x length",
                expected: n,
                actual: x.len(),
            });
        }

        let cfg = &self.config;
        let mut r = DeviceVec::<R, F>::zeros(client, m);
        let mut r_trial = DeviceVec::<R, F>::zeros(client, m);
        let mut sqrt_w = DeviceVec::<R, F>::zeros(client, m);
        let mut sqrt_w_trial = DeviceVec::<R, F>::zeros(client, m);
        let mut rw = DeviceVec::<R, F>::zeros(client, m);
        let mut jg = DeviceVec::<R, F>::zeros(client, m);
        let mut jp = DeviceVec::<R, F>::zeros(client, m);

        let mut p_gn = DeviceVec::<R, F>::zeros(client, n);
        let mut p_u = DeviceVec::<R, F>::zeros(client, n);
        let mut diff = DeviceVec::<R, F>::zeros(client, n);
        let mut p = DeviceVec::<R, F>::zeros(client, n);
        let mut x_trial = DeviceVec::<R, F>::zeros(client, n);

        problem.eval_residual(client, x, &mut r)?;
        let mut residual_evals = 1usize;
        let mut jacobian_evals = 0usize;
        let mut linear_solves = 0usize;

        let mut cost = eval_robust_loss_and_weights(client, &r, bs, cfg.loss, &mut sqrt_w)?;
        let initial_cost = cost;
        let mut radius = cfg.initial_radius.clamp(cfg.min_radius, cfg.max_radius);
        let mut cached_sparse: Option<CachedSparseNormalPlan<R, F>> = None;
        let mut grad_norm = f64::INFINITY;

        for iter in 0..cfg.max_iters {
            elem_mul_gpu(client, &r, &sqrt_w, &mut rw);
            let jac = problem.eval_jacobian(client, x)?;
            jacobian_evals += 1;
            let solver_kind = resolve_linear_solver(cfg.linear_solver, &jac)?;
            let prep = prepare_iteration(
                client,
                &jac,
                &sqrt_w,
                &rw,
                solver_kind,
                cfg.jacobi_scaling,
                cfg.min_diagonal,
                cfg.max_diagonal,
                cfg.ordering.clone(),
                &mut cached_sparse,
            )?;
            let (g_vec, d2_vec) = match &prep {
                PreparedIteration::Dense { g, d2, .. }
                | PreparedIteration::Sparse { g, d2, .. }
                | PreparedIteration::Operator { g, d2 } => (g, d2),
            };
            grad_norm = f_to_f64(nrm2(client, g_vec)?);
            if grad_norm <= cfg.grad_tol {
                return Ok(NllsReport {
                    converged: true,
                    termination: NllsTermination::GradientTol,
                    iterations: iter,
                    residual_evals,
                    jacobian_evals,
                    linear_solves,
                    initial_cost,
                    final_cost: cost,
                    grad_norm,
                    final_trust_param: radius,
                });
            }

            // 1. Compute steepest-descent (Cauchy) step: p_u = -alpha_u * g, alpha_u = ||g||^2 / ||J_w g||^2
            apply_jw(client, &jac, &prep, &sqrt_w, g_vec, &mut jg)?;
            let jg_norm = f_to_f64(nrm2(client, &jg)?);
            let alpha_u = if jg_norm > 1e-30 {
                (grad_norm * grad_norm) / (jg_norm * jg_norm)
            } else {
                1.0
            };
            p_u.copy_from(client, g_vec)?;
            scal(client, f64_to_f(-alpha_u), &mut p_u)?;
            let pu_d_norm = weighted_inner_product(client, d2_vec, &p_u, &p_u)?
                .max(0.0)
                .sqrt();

            // 2. Compute Gauss-Newton step p_gn once (with tiny fallback reg if singular)
            linear_solves += 1;
            let mut reg = cfg.gn_reg;
            let mut gn_ok = false;
            for _ in 0..5 {
                if solve_damped_step(
                    client,
                    &jac,
                    &prep,
                    &sqrt_w,
                    &rw,
                    reg,
                    solver_kind,
                    cfg.ordering.clone(),
                    cfg.linear_rtol,
                    cfg.linear_max_iters,
                    &mut cached_sparse,
                    &mut p_gn,
                )
                .is_ok()
                {
                    gn_ok = true;
                    break;
                }
                reg = if reg <= 0.0 { 1e-8 } else { reg * 1e2 };
                linear_solves += 1;
            }
            if !gn_ok {
                // Fall back to Cauchy step if Gauss-Newton failed completely
                p_gn.copy_from(client, &p_u)?;
            }

            let pgn_d_norm = weighted_inner_product(client, d2_vec, &p_gn, &p_gn)?
                .max(0.0)
                .sqrt();
            // diff = p_gn - p_u
            diff.copy_from(client, &p_gn)?;
            axpby(client, F::new(-1.0), &p_u, F::new(1.0), &mut diff)?;
            let a_quad = weighted_inner_product(client, d2_vec, &diff, &diff)?;
            let b_quad = weighted_inner_product(client, d2_vec, &p_u, &diff)?;
            let c_base = pu_d_norm * pu_d_norm;

            // 3. Inner trust-region loop (ZERO extra linear solves on shrink!)
            let mut accepted = false;
            for _reject in 0..cfg.max_inner_rejections {
                let on_boundary: bool;
                let step_d_norm: f64;
                if pgn_d_norm <= radius {
                    p.copy_from(client, &p_gn)?;
                    on_boundary = false;
                    step_d_norm = pgn_d_norm;
                } else if pu_d_norm >= radius {
                    let s = if pu_d_norm > 0.0 {
                        radius / pu_d_norm
                    } else {
                        0.0
                    };
                    p.copy_from(client, &p_u)?;
                    scal(client, f64_to_f(s), &mut p)?;
                    on_boundary = true;
                    step_d_norm = radius;
                } else {
                    // Solve a_quad * tau^2 + 2 * b_quad * tau + (c_base - radius^2) = 0 for tau in [0, 1]
                    let disc = (b_quad * b_quad - a_quad * (c_base - radius * radius)).max(0.0);
                    let tau = if a_quad > 1e-30 {
                        ((-b_quad + disc.sqrt()) / a_quad).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    p.copy_from(client, &p_u)?;
                    axpby(client, f64_to_f(tau), &diff, F::new(1.0), &mut p)?;
                    on_boundary = true;
                    step_d_norm = radius;
                }

                let p_norm = f_to_f64(nrm2(client, &p)?);
                let x_norm = f_to_f64(nrm2(client, x)?);
                if p_norm <= cfg.step_tol * (x_norm + cfg.step_tol) {
                    return Ok(NllsReport {
                        converged: true,
                        termination: NllsTermination::StepTol,
                        iterations: iter + 1,
                        residual_evals,
                        jacobian_evals,
                        linear_solves,
                        initial_cost,
                        final_cost: cost,
                        grad_norm,
                        final_trust_param: radius,
                    });
                }

                // Predicted reduction: -g^T p - 0.5 ||J_w p||_2^2
                apply_jw(client, &jac, &prep, &sqrt_w, &p, &mut jp)?;
                let g_dot_p = f_to_f64(dot(client, g_vec, &p)?.to_host(client)?);
                let jp_norm = f_to_f64(nrm2(client, &jp)?);
                let pred = -g_dot_p - 0.5 * jp_norm * jp_norm;

                x_trial.copy_from(client, x)?;
                axpby(client, F::new(1.0), &p, F::new(1.0), &mut x_trial)?;
                problem.eval_residual(client, &x_trial, &mut r_trial)?;
                residual_evals += 1;
                let trial_cost = eval_robust_loss_and_weights(
                    client,
                    &r_trial,
                    bs,
                    cfg.loss,
                    &mut sqrt_w_trial,
                )?;

                let actual_red = cost - trial_cost;
                let rho = if pred > 0.0 {
                    actual_red / pred
                } else if actual_red > 0.0 {
                    1.0
                } else {
                    -1.0
                };

                // Update trust-region radius (Nocedal & Wright Algorithm 4.1)
                if rho < 0.25 {
                    radius = (0.25 * step_d_norm).max(cfg.min_radius);
                } else if rho > 0.75 && on_boundary {
                    radius = (2.0 * radius).min(cfg.max_radius);
                }

                if trial_cost.is_finite() && rho > cfg.eta {
                    let rel_cost_change = actual_red.abs() / cost.max(1.0);
                    x.copy_from(client, &x_trial)?;
                    std::mem::swap(&mut r, &mut r_trial);
                    std::mem::swap(&mut sqrt_w, &mut sqrt_w_trial);
                    cost = trial_cost;
                    accepted = true;
                    if rel_cost_change <= cfg.cost_tol {
                        return Ok(NllsReport {
                            converged: true,
                            termination: NllsTermination::CostTol,
                            iterations: iter + 1,
                            residual_evals,
                            jacobian_evals,
                            linear_solves,
                            initial_cost,
                            final_cost: cost,
                            grad_norm,
                            final_trust_param: radius,
                        });
                    }
                    break;
                }

                if radius <= cfg.min_radius {
                    break;
                }
            }

            if !accepted {
                return Ok(NllsReport {
                    converged: false,
                    termination: NllsTermination::NumericalFailure,
                    iterations: iter + 1,
                    residual_evals,
                    jacobian_evals,
                    linear_solves,
                    initial_cost,
                    final_cost: cost,
                    grad_norm,
                    final_trust_param: radius,
                });
            }
        }

        Ok(NllsReport {
            converged: false,
            termination: NllsTermination::MaxIters,
            iterations: cfg.max_iters,
            residual_evals,
            jacobian_evals,
            linear_solves,
            initial_cost,
            final_cost: cost,
            grad_norm,
            final_trust_param: radius,
        })
    }
}

// Keep `scale_csr_rows_into` and `csr_spmv_op` available for future zero-alloc Jacobian updates.
#[allow(dead_code)]
fn _keep_helpers_wired<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    w: &DeviceVec<R, F>,
    dst: &mut CsrMatrix<R, F>,
    x: &DeviceVec<R, F>,
    y: &mut DeviceVec<R, F>,
) -> Result<()> {
    scale_csr_rows_into(client, a, w, dst);
    csr_spmv_op(
        client,
        Transpose::NoTrans,
        F::new(1.0),
        a,
        x,
        F::new(0.0),
        y,
    )
}
