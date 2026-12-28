//! Continuous-time and discrete-time Algebraic Riccati Equation solvers ([`care`], [`dare`]).
//!
//! Conventions follow SLICOT, MATLAB (`care`/`icare`, `dare`/`idare`), and optimal LQR /
//! Kalman-filtering control standards:
//! - [`care`]: solves the continuous-time Algebraic Riccati Equation (CARE)
//!   `Aᵀ X + X A - X B R⁻¹ Bᵀ X + Q = 0`
//!   for the unique stabilizing symmetric positive-semidefinite solution `X` and optimal
//!   state-feedback gain `K = R⁻¹ Bᵀ X`, supporting:
//!   - **Laub's Hamiltonian Schur method** ([`CareMethod::Schur`]): real Schur decomposition
//!     of the `2n × 2n` Hamiltonian matrix `H` via [`gees`], invariant subspace reordering
//!     (`Re(λ) < 0`), and GPU LU extraction `U₁₁ᵀ X = U₂₁ᵀ`.
//!   - **Matrix Sign Function iteration** ([`CareMethod::SignFunction`]): 100% GPU-resident
//!     Roberts/Byers determinantal-scaled Newton sign iteration on `H` via [`getrf`]/[`getrs`]
//!     and GPU overdetermined QR solve ([`qr_solve_mat`]).
//!   - Optional **Newton–Kleinman defect-correction polish** via [`lyap`].
//! - [`dare`]: solves the discrete-time Algebraic Riccati Equation (DARE)
//!   `Aᵀ X A - X - (Aᵀ X B)(R + Bᵀ X B)⁻¹(Bᵀ X A) + Q = 0`
//!   and optimal state-feedback gain `K = (R + Bᵀ X B)⁻¹ Bᵀ X A` via the 100% GPU-resident
//!   **Structure-Preserving Doubling Algorithm (SDA)**, achieving quadratic convergence in
//!   `O(n³)` GPU BLAS-3/LAPACK work per doubling step.
//!
//! ## Typical Applications
//! Infinite-horizon Linear Quadratic Regulator (LQR) synthesis, steady-state continuous and
//! discrete Kalman–Bucy filter design (dual Riccati equation with `(Aᵀ, Cᵀ)`), LQG control,
//! H₂/H∞ robust control, and terminal cost-to-go computation for Model Predictive Control (MPC).
//!
//! All GPU kernels are 100% portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! ## References
//! - A. J. Laub (1979), *A Schur Method for Solving Algebraic Riccati Equations*, IEEE
//!   Transactions on Automatic Control 24(6), 913–921.
//! - J. D. Roberts (1980), *Linear Model Reduction and Solution of the Algebraic Riccati
//!   Equation by Use of the Sign Function*, International Journal of Control 32(4), 677–687.
//! - D. L. Kleinman (1968), *On an Iterative Technique for Riccati Equation Computations*,
//!   IEEE Transactions on Automatic Control 13(1), 114–115.
//! - E. K.-W. Chu, H.-Y. Fan, W.-W. Lin & C.-S. Wang (2004), *Structure-Preserving
//!   Algorithms for Periodic Discrete-Time Algebraic Riccati Equations*, International
//!   Journal of Control 77(8), 767–788.
//! - C.-H. Guo (2001), *Nonsymmetric Algebraic Riccati Equations and Wiener–Hopf
//!   Factorization for M-Matrices*, SIAM Journal on Matrix Analysis and Applications 23(1).
//! - W.-W. Lin & S.-F. Xu (2006), *Convergence Analysis of Structure-Preserving Doubling
//!   Algorithms for Riccati-Type Matrix Equations*, SIAM J. Matrix Anal. Appl. 28(1), 26–39.
//! - B. N. Datta (2004), *Numerical Methods for Linear Control Systems*, Elsevier Academic
//!   Press.

use core::mem::size_of;

use cubecl::prelude::*;

use crate::blas1::{block_reduce_sum, cube_exp_bounded, cube_ln_pos, plane_reduce_params};
use crate::blas3::{gemm, gemm_submatrix};
use crate::cholesky::{potrf_uplo, potrs_uplo};
use crate::dense::DenseMatrix;
use crate::descriptors::{Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::geev::{SchurJob, gees};
use crate::lu::{getrf, getrf_device_status, getrs};
use crate::mat_eq::{lyap, symmetrize_dense_gpu, symmetrize_dense_into_gpu};
use crate::qr::qr_solve_mat;
use crate::spectral_common::{
    cpu_reorder_real_schur_select, dense_to_f64_col_major, dense_transpose_gpu,
    extract_schur_eigenvalues, f64_col_major_to_dense,
};
use crate::types::{DeviceVec, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// Public Configuration & Result Types
// ============================================================================

/// Algorithm selection for solving the continuous-time Algebraic Riccati Equation ([`care`]).
///
/// Used to trade off high-accuracy Schur invariant-subspace extraction (ideal for small to
/// medium LQR/Kalman-filter state dimensions) against 100% GPU-resident BLAS-3/LAPACK
/// sign-function iteration (better suited to larger dense state-space models).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CareMethod {
    /// Automatically choose [`CareMethod::Schur`] for small problems (`n <= 128`) and
    /// [`CareMethod::SignFunction`] for larger problems (`n > 128`).
    #[default]
    Auto,
    /// Laub's (1979) `2n × 2n` Hamiltonian real Schur invariant-subspace method.
    ///
    /// Computes the real Schur form of `H` via [`gees`], reorders all open left-half-plane
    /// eigenvalues (`Re(λ) < 0`) to the top-left `n × n` block, and extracts `X` from
    /// `U₁₁ᵀ X = U₂₁ᵀ`.
    Schur,
    /// Roberts (1980) / Byers (1987) 100% GPU-resident Matrix Sign Function iteration.
    ///
    /// Applies determinantal-scaled Newton iteration `W_{k+1} = ½ (γ_k W_k + γ_k⁻¹ W_k⁻¹)`
    /// to the `2n × 2n` Hamiltonian `H`, then solves the resulting overdetermined `2n × n`
    /// linear least-squares system via GPU QR ([`qr_solve_mat`]).
    SignFunction,
}

/// Configuration options for continuous- and discrete-time Algebraic Riccati Equation solvers
/// ([`care`] and [`dare`]).
///
/// Controls algorithm selection (for CARE), convergence tolerance, iteration budget, and
/// optional Newton–Kleinman defect-correction polishing for high-precision LQR, Kalman
/// filtering, and MPC terminal-cost synthesis.
#[derive(Debug, Clone)]
pub struct RiccatiConfig {
    /// Solver method for [`care`] (ignored by [`dare`], which always uses GPU SDA).
    /// Default: [`CareMethod::Auto`].
    pub care_method: CareMethod,
    /// Relative convergence tolerance on iterates and Riccati residual. When `<= 0.0`,
    /// defaults to `1e-12` (`f64`) or `1e-5` (`f32`).
    pub tol: f64,
    /// Maximum iterations for iterative solvers (Matrix Sign Function in [`care`] or SDA in
    /// [`dare`]). Default: `100`.
    pub max_iters: usize,
    /// Maximum Newton–Kleinman defect-correction polish iterations after the initial CARE
    /// solve (`0` disables polishing; skipped automatically when the residual already
    /// satisfies `tol`). Ignored by [`dare`]. Default: `2`.
    pub newton_polish_steps: usize,
}

impl Default for RiccatiConfig {
    fn default() -> Self {
        Self {
            care_method: CareMethod::Auto,
            tol: 0.0,
            max_iters: 100,
            newton_polish_steps: 2,
        }
    }
}

/// Solution bundle returned by [`care`] and [`dare`].
///
/// Contains the stabilizing symmetric cost-to-go (or error-covariance) matrix `X`, the
/// corresponding optimal state-feedback gain `K` for LQR/Kalman-filtering controllers, and
/// convergence diagnostics.
pub struct RiccatiResult<F: Float> {
    /// Stabilizing symmetric positive-semidefinite solution matrix `X ∈ ℝ^(n × n)`.
    pub x: DenseMatrix<F>,
    /// Optimal state-feedback gain matrix `K ∈ ℝ^(m × n)` (`K = R⁻¹ Bᵀ X` for [`care`],
    /// `K = (R + Bᵀ X B)⁻¹ Bᵀ X A` for [`dare`], or `0 × n` when `m == 0`).
    pub gain: DenseMatrix<F>,
    /// Relative Riccati equation residual norm `‖R(X)‖_F / max(‖Q‖_F, ‖X‖_F, 1)`.
    pub residual_norm: f64,
    /// Number of solver iterations performed (Sign Function / SDA iterations, `1` for Schur,
    /// or `0` when `n == 0`).
    pub iterations: usize,
    /// `true` if the solver converged within tolerance.
    pub converged: bool,
}

// ============================================================================
// Portable GPU Helper Kernels
// ============================================================================

/// Assemble the `2n × 2n` Hamiltonian matrix `H = [[A, -G], [-Q, -Aᵀ]]` in column-major
/// layout on GPU.
#[cube(launch_unchecked)]
fn assemble_hamiltonian_kernel<F: Float + CubeElement>(
    a: &[F],
    g: &[F],
    q: &[F],
    h: &mut [F],
    n_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let n2 = 2 * n;
    let total = n2 * n2;
    while idx < total {
        let r = idx % n2;
        let c = idx / n2;
        let val = if r < n && c < n {
            a[r + c * n]
        } else if r < n && c >= n {
            -g[r + (c - n) * n]
        } else if r >= n && c < n {
            -q[(r - n) + c * n]
        } else {
            // Bottom-right block is -A^T: entry (r-n, c-n) = -A[c-n, r-n].
            -a[(c - n) + (r - n) * n]
        };
        h[idx] = val;
        idx += stride;
    }
}

/// Extract the `2n × n` least-squares system from `W = sign(H)`:
/// `L = [W₁₂; W₂₂ + I]`, `R = -[W₁₁ + I; W₂₁]`.
#[cube(launch_unchecked)]
fn extract_sign_ls_kernel<F: Float + CubeElement>(
    w: &[F],
    lhs: &mut [F],
    rhs: &mut [F],
    n_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let n2 = 2 * n;
    let total = n2 * n;
    while idx < total {
        let r = idx % n2;
        let c = idx / n2;
        if r < n {
            // Top half: L[r, c] = W[r, c + n], R[r, c] = -(W[r, c] + delta_{r,c})
            lhs[idx] = w[r + (c + n) * n2];
            let mut rv = w[r + c * n2];
            if r == c {
                rv += F::new(1.0_f32);
            }
            rhs[idx] = -rv;
        } else {
            // Bottom half: r2 = r - n; L[r, c] = W[r, c + n] + delta_{r2,c}, R[r, c] = -W[r, c]
            let r2 = r - n;
            let mut lv = w[r + (c + n) * n2];
            if r2 == c {
                lv += F::new(1.0_f32);
            }
            lhs[idx] = lv;
            rhs[idx] = -w[r + c * n2];
        }
        idx += stride;
    }
}

/// Set an `n × n` column-major matrix to the identity matrix `I_n`.
#[cube(launch_unchecked)]
fn riccati_set_eye_kernel<F: Float + CubeElement>(a: &mut [F], n_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        a[idx] = if r == c {
            F::new(1.0_f32)
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

/// Elementwise `y = alpha * x + beta * y`.
#[cube(launch_unchecked)]
fn riccati_axpby_kernel<F: Float + CubeElement>(
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    total_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        y[idx] = alpha * x[idx] + beta * y[idx];
        idx += stride;
    }
}

/// Add scalar `shift` to the diagonal of an `n × n` column-major matrix in place.
#[cube(launch_unchecked)]
fn riccati_add_diag_kernel<F: Float + CubeElement>(a: &mut [F], shift: InputScalar, n_u32: u32) {
    let shift = shift.get::<F>();
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        a[i + i * n] += shift;
        i += stride;
    }
}

/// GPU-side determinantal scaling for CARE Matrix Sign Function:
/// computes `(c_w, c_inv) = (0.5 * gamma, 0.5 / gamma)` with `gamma = |det(W)|^(-1 / (2n))`
/// from the diagonal of `w_lu`, writing `scale_out = [c_w, c_inv, singular]`.
/// Runs as a single CTA of `WORKGROUP_SIZE` threads (zero host sync).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn riccati_det_scale_kernel<F: Float + CubeElement>(
    w_lu: &[F],
    scale_out: &mut [F],
    inv_neg_n2: InputScalar,
    min_g: InputScalar,
    max_g: InputScalar,
    n2_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let inv_neg_n2 = inv_neg_n2.get::<F>();
    let min_g = min_g.get::<F>();
    let max_g = max_g.get::<F>();
    let n2 = n2_u32 as usize;

    let mut i = UNIT_POS_X as usize;
    let mut log_acc = F::new(0.0_f32);
    let mut bad_acc = F::new(0.0_f32);
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    while i < n2 {
        let d = F::abs(w_lu[i + i * n2]);
        if d > zero {
            log_acc += cube_ln_pos::<F>(d);
        } else {
            bad_acc += one;
        }
        i += block_size;
    }

    let sum_log: F = block_reduce_sum::<F>(log_acc, block_size, use_plane, num_warps);
    let sum_bad: F = block_reduce_sum::<F>(bad_acc, block_size, use_plane, num_warps);

    if UNIT_POS_X == 0 {
        let half = F::new(0.5_f32);
        let singular = if sum_bad > zero { one } else { zero };
        let mut c_w = half;
        let mut c_inv = half;
        if singular == zero {
            let g = cube_exp_bounded::<F>(sum_log * inv_neg_n2);
            if g > min_g && g < max_g {
                c_w = half * g;
                c_inv = half / g;
            }
        }
        scale_out[0] = c_w;
        scale_out[1] = c_inv;
        scale_out[2] = singular;
    }
}

/// Fused sign-function update + convergence norms:
/// `w <- scale_buf[0] * w + scale_buf[1] * w_inv` while accumulating `||w_new - w_old||_F^2`
/// (`partials[0..num_blocks]`), `||w_new||_F^2` (`partials[num_blocks..2*num_blocks]`),
/// and propagating `partials[2*num_blocks] = scale_buf[2]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn riccati_axpby_scale_buf_diff_nrm2_kernel<F: Float + CubeElement>(
    w_inv: &[F],
    w: &mut [F],
    scale_buf: &[F],
    partials: &mut [F],
    total_u32: u32,
    num_blocks_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let c_w = scale_buf[0];
    let c_inv = scale_buf[1];
    let mut diff_acc = F::new(0.0_f32);
    let mut norm_acc = F::new(0.0_f32);
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;

    while idx < total {
        let w_old = w[idx];
        let w_new = c_w * w_old + c_inv * w_inv[idx];
        w[idx] = w_new;
        let d = w_new - w_old;
        diff_acc += d * d;
        norm_acc += w_new * w_new;
        idx += stride;
    }

    let diff_sum = block_reduce_sum::<F>(diff_acc, block_size, use_plane, num_warps);
    let norm_sum = block_reduce_sum::<F>(norm_acc, block_size, use_plane, num_warps);
    if UNIT_POS == 0 {
        let nb = num_blocks_u32 as usize;
        let bid = CUBE_POS;
        partials[bid] = diff_sum;
        partials[nb + bid] = norm_sum;
        if bid == 0 {
            partials[2 * nb] = scale_buf[2];
        }
    }
}

/// Pack two `n × n` column-major matrices `[A | G]` into a single `n × 2n` column-major buffer
/// so both solves `M_k^{-1} A_k` and `M_k^{-1} G_k` execute in a single `getrs` call.
#[cube(launch_unchecked)]
fn riccati_pack_two_cols_kernel<F: Float + CubeElement>(
    a: &[F],
    g: &[F],
    ag: &mut [F],
    total_u32: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        ag[idx] = a[idx];
        ag[total + idx] = g[idx];
        idx += stride;
    }
}

/// Single-pass DARE convergence norm reduction: computes `||h_next - h_k||_F^2`, `||h_next||_F^2`,
/// `||a_next||_F^2`, and propagates LU singularity status (`lu_info[0] != 0`) in one host sync.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn dare_convergence_norms_kernel<F: Float + CubeElement>(
    h_next: &[F],
    h_k: &[F],
    a_next: &[F],
    lu_info: &[i32],
    partials: &mut [F],
    total_u32: u32,
    num_blocks_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut diff_acc = F::new(0.0_f32);
    let mut h_acc = F::new(0.0_f32);
    let mut a_acc = F::new(0.0_f32);
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;

    while idx < total {
        let hn = h_next[idx];
        let d = hn - h_k[idx];
        let an = a_next[idx];
        diff_acc += d * d;
        h_acc += hn * hn;
        a_acc += an * an;
        idx += stride;
    }

    let diff_sum = block_reduce_sum::<F>(diff_acc, block_size, use_plane, num_warps);
    let h_sum = block_reduce_sum::<F>(h_acc, block_size, use_plane, num_warps);
    let a_sum = block_reduce_sum::<F>(a_acc, block_size, use_plane, num_warps);
    if UNIT_POS == 0 {
        let nb = num_blocks_u32 as usize;
        let bid = CUBE_POS;
        partials[bid] = diff_sum;
        partials[nb + bid] = h_sum;
        partials[2 * nb + bid] = a_sum;
        if bid == 0 {
            partials[3 * nb] = if lu_info[0] != 0i32 {
                F::new(1.0_f32)
            } else {
                F::new(0.0_f32)
            };
        }
    }
}

/// Partial sum of squares for Frobenius norm `||A||_F^2`.
#[cube(launch_unchecked)]
fn riccati_fro_sq_kernel<F: Float + CubeElement>(
    a: &[F],
    partials: &mut [F],
    total_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut acc = F::new(0.0_f32);
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        let v = a[idx];
        acc += v * v;
        idx += stride;
    }
    let reduced = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS == 0 {
        partials[CUBE_POS] = reduced;
    }
}

/// Single-pass dual Frobenius norm reduction for two same-size matrices `||A||_F^2` and `||B||_F^2`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn riccati_dual_fro_sq_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    partials: &mut [F],
    total_u32: u32,
    num_blocks_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut acc_a = F::new(0.0_f32);
    let mut acc_b = F::new(0.0_f32);
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let total = total_u32 as usize;
    while idx < total {
        let va = a[idx];
        let vb = b[idx];
        acc_a += va * va;
        acc_b += vb * vb;
        idx += stride;
    }
    let red_a = block_reduce_sum::<F>(acc_a, block_size, use_plane, num_warps);
    let red_b = block_reduce_sum::<F>(acc_b, block_size, use_plane, num_warps);
    if UNIT_POS == 0 {
        let nb = num_blocks_u32 as usize;
        let bid = CUBE_POS;
        partials[bid] = red_a;
        partials[nb + bid] = red_b;
    }
}

#[inline]
fn f_from<F: Float + CubeElement + num_traits::Float>(v: f64) -> F {
    <F as num_traits::NumCast>::from(v).unwrap_or_else(|| F::new(0.0))
}

fn dense_set_eye_into_gpu<F: Float + CubeElement>(client: &Client, out: &mut DenseMatrix<F>) {
    let n = out.nrows();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        riccati_set_eye_kernel::launch_unchecked::<F>(client, cc, cd, out.as_array_arg(), n as u32);
    }
}

fn dense_axpby_gpu<F: Float + CubeElement>(
    client: &Client,
    alpha: F,
    x: &DenseMatrix<F>,
    beta: F,
    y: &mut DenseMatrix<F>,
) {
    let total = y.nrows() * y.ncols();
    if total == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        riccati_axpby_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            x.as_array_arg(),
            y.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            total as u32,
        );
    }
}

fn dense_fro_norm_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<f64> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok(0.0);
    }
    let (use_plane, num_warps) = plane_reduce_params(client);
    let num_blocks = total.div_ceil(WORKGROUP_SIZE as usize).clamp(1, 256);
    let partials = DeviceVec::<F>::uninit(client, num_blocks);
    unsafe {
        riccati_fro_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(num_blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.as_array_arg(),
            partials.as_array_arg(),
            total as u32,
            WORKGROUP_SIZE as usize,
            use_plane,
            num_warps,
        );
    }
    let host = partials.to_vec(client)?;
    let sum_sq: f64 = host
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .sum();
    Ok(sum_sq.max(0.0).sqrt())
}

fn dense_dual_fro_norms_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
) -> Result<(f64, f64)> {
    let total = a.nrows() * a.ncols();
    if total == 0 {
        return Ok((0.0, 0.0));
    }
    let (use_plane, num_warps) = plane_reduce_params(client);
    let num_blocks = total.div_ceil(WORKGROUP_SIZE as usize).clamp(1, 256);
    let partials = DeviceVec::<F>::uninit(client, 2 * num_blocks);
    unsafe {
        riccati_dual_fro_sq_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(num_blocks as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            a.as_array_arg(),
            b.as_array_arg(),
            partials.as_array_arg(),
            total as u32,
            num_blocks as u32,
            WORKGROUP_SIZE as usize,
            use_plane,
            num_warps,
        );
    }
    let host = partials.to_vec(client)?;
    let sum_a: f64 = host[..num_blocks]
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
        .sum();
    let sum_b: f64 = host[num_blocks..2 * num_blocks]
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
        .sum();
    Ok((sum_a.max(0.0).sqrt(), sum_b.max(0.0).sqrt()))
}

/// Compute CARE residual matrix `R(X) = Aᵀ X + X A - X G X + Q` on GPU and its relative norm.
fn care_residual_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    g: &DenseMatrix<F>,
    q: &DenseMatrix<F>,
    x: &DenseMatrix<F>,
    q_norm: f64,
) -> Result<(DenseMatrix<F>, f64)> {
    let n = a.nrows();
    let one = F::new(1.0);
    let zero = F::new(0.0);

    // res = Q + A^T X + X A - X (G X)
    let mut res = q.clone_device(client);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        a,
        x,
        one,
        &mut res,
    )?;
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        x,
        a,
        one,
        &mut res,
    )?;
    let mut gx = DenseMatrix::<F>::uninit(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        g,
        x,
        zero,
        &mut gx,
    )?;
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(-1.0),
        x,
        &gx,
        one,
        &mut res,
    )?;
    let res_sym = symmetrize_dense_gpu(client, &res);
    let (r_norm, x_norm) = dense_dual_fro_norms_gpu(client, &res_sym, x)?;
    let scale = q_norm.max(x_norm).max(1.0);
    Ok((res_sym, r_norm / scale))
}

/// Compute DARE residual norm `‖Aᵀ X A - X - (Aᵀ X B)(R + Bᵀ X B)⁻¹(Bᵀ X A) + Q‖_F / scale`
/// and optimal gain `K = (R + Bᵀ X B)⁻¹ Bᵀ X A` on GPU.
fn dare_gain_and_residual_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    q: &DenseMatrix<F>,
    r_mat: &DenseMatrix<F>,
    x: &DenseMatrix<F>,
    q_norm: f64,
) -> Result<(DenseMatrix<F>, f64)> {
    let n = a.nrows();
    let m = b.ncols();
    let one = F::new(1.0);
    let zero = F::new(0.0);

    // XB = X * B (`n x m`)
    let mut xb = DenseMatrix::<F>::uninit(client, n, m);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        x,
        b,
        zero,
        &mut xb,
    )?;

    // S = R + B^T * XB (`m x m`, SPD)
    let mut s_mat = r_mat.clone_device(client);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        b,
        &xb,
        one,
        &mut s_mat,
    )?;
    let mut s_sym = symmetrize_dense_gpu(client, &s_mat);

    // rhs = B^T * X * A = (XB)^T * A (`m x n`)
    let mut btxa = DenseMatrix::<F>::uninit(client, m, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        &xb,
        a,
        zero,
        &mut btxa,
    )?;

    // Solve S * K = B^T X A via Cholesky (fallback to LU if mildly ill-conditioned).
    let mut gain = btxa.clone_device(client);
    if potrf_uplo(client, Uplo::Lower, &mut s_sym).is_ok() {
        potrs_uplo(client, Uplo::Lower, &s_sym, &mut gain)?;
    } else {
        let mut s_lu = symmetrize_dense_gpu(client, &s_mat);
        let piv = getrf(client, &mut s_lu)?;
        getrs(client, Transpose::NoTrans, &s_lu, &piv, &mut gain)?;
    }

    // res = Q - X + A^T * (X * A) - (B^T X A)^T * K
    let mut xa = DenseMatrix::<F>::uninit(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        one,
        x,
        a,
        zero,
        &mut xa,
    )?;
    let mut res = q.clone_device(client);
    dense_axpby_gpu(client, F::new(-1.0), x, one, &mut res);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        one,
        a,
        &xa,
        one,
        &mut res,
    )?;
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(-1.0),
        &btxa,
        &gain,
        one,
        &mut res,
    )?;

    let (r_norm, x_norm) = dense_dual_fro_norms_gpu(client, &res, x)?;
    let scale = q_norm.max(x_norm).max(1.0);
    Ok((gain, r_norm / scale))
}

// ============================================================================
// CARE Sub-Solvers: Laub Hamiltonian Schur & GPU Matrix Sign Function
// ============================================================================

fn care_schur_solve<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    h: &DenseMatrix<F>,
    n: usize,
) -> Result<DenseMatrix<F>> {
    let n2 = 2 * n;
    let schur = gees(client, h, SchurJob::SchurAndVectors)?;
    let u_dev = schur
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces U");

    let mut s_h = dense_to_f64_col_major(client, &schur.schur_form)?;
    let mut u_h = dense_to_f64_col_major(client, u_dev)?;

    let (eigs_re, _) = extract_schur_eigenvalues(n2, &s_h);
    let select: Vec<bool> = eigs_re.iter().map(|&re| re < 0.0).collect();
    let kept = cpu_reorder_real_schur_select(n2, &mut s_h, &mut u_h, &select);
    if kept != n {
        return Err(LibreSparseError::InvalidConfig(format!(
            "care (Schur): Hamiltonian has {kept} eigenvalues in open LHP (expected {n}); \
             system may not be stabilizable/detectable or has imaginary-axis eigenvalues"
        )));
    }

    // Extract U11^T (`n x n`) and U21^T (`n x n`) to solve U11^T * X = U21^T on GPU.
    let mut u11_t = vec![0.0_f64; n * n];
    let mut u21_t = vec![0.0_f64; n * n];
    for c in 0..n {
        for r in 0..n {
            // U11[r, c] = u_h[r + c * n2] -> U11^T[c, r] = u11_t[c + r * n]
            u11_t[c + r * n] = u_h[r + c * n2];
            // U21[r, c] = u_h[(r + n) + c * n2] -> U21^T[c, r] = u21_t[c + r * n]
            u21_t[c + r * n] = u_h[(r + n) + c * n2];
        }
    }

    let mut lhs = f64_col_major_to_dense::<F>(client, n, n, &u11_t)?;
    let mut x = f64_col_major_to_dense::<F>(client, n, n, &u21_t)?;
    let piv = getrf(client, &mut lhs)?;
    getrs(client, Transpose::NoTrans, &lhs, &piv, &mut x)?;
    Ok(symmetrize_dense_gpu(client, &x))
}

fn care_sign_function_solve<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    h: &DenseMatrix<F>,
    n: usize,
    tol: f64,
    max_iters: usize,
) -> Result<(DenseMatrix<F>, usize, bool)> {
    let n2 = 2 * n;
    let total = n2 * n2;
    let w = h.clone_device(client);

    // Preallocate per-iteration GPU scratch buffers once outside the loop.
    let mut w_lu = DenseMatrix::<F>::uninit(client, n2, n2);
    let mut w_inv = DenseMatrix::<F>::uninit(client, n2, n2);
    let (use_plane, num_warps) = plane_reduce_params(client);
    let num_blocks = total.div_ceil(WORKGROUP_SIZE as usize).clamp(1, 256);
    let scale_buf = DeviceVec::<F>::uninit(client, 3);
    let partials = DeviceVec::<F>::uninit(client, 2 * num_blocks + 1);
    let inv_neg_n2 = f_from::<F>(-1.0 / (n2 as f64));
    let min_g = f_from::<F>(1e-6);
    let max_g = f_from::<F>(1e6);

    let mut converged = false;
    let mut iters = 0usize;

    for k in 0..max_iters {
        iters = k + 1;

        w_lu.copy_from(client, &w)?;
        let (piv, status) = getrf_device_status(client, &mut w_lu)?;

        // GPU-side determinantal scaling: gamma = |det(W)|^(-1 / (2n)), zero host sync.
        unsafe {
            riccati_det_scale_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                w_lu.as_array_arg(),
                scale_buf.as_array_arg(),
                InputScalar::new(inv_neg_n2, F::elem_type_native()),
                InputScalar::new(min_g, F::elem_type_native()),
                InputScalar::new(max_g, F::elem_type_native()),
                n2 as u32,
                WORKGROUP_SIZE as usize,
                use_plane,
                num_warps,
            );
        }

        dense_set_eye_into_gpu(client, &mut w_inv);
        getrs(client, Transpose::NoTrans, &w_lu, &piv, &mut w_inv)?;

        // Fused w <- c_w * w + c_inv * w_inv + ||w_new - w_old||_F^2 + ||w_new||_F^2 + singular.
        unsafe {
            riccati_axpby_scale_buf_diff_nrm2_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_blocks as u32, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                w_inv.as_array_arg(),
                w.as_array_arg(),
                scale_buf.as_array_arg(),
                partials.as_array_arg(),
                total as u32,
                num_blocks as u32,
                WORKGROUP_SIZE as usize,
                use_plane,
                num_warps,
            );
        }

        // Single host sync per iteration.
        let host = partials.to_vec(client)?;
        let diff_sq: f64 = host[..num_blocks]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
            .sum();
        let norm_sq: f64 = host[num_blocks..2 * num_blocks]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
            .sum();
        let singular_flag = num_traits::ToPrimitive::to_f64(&host[2 * num_blocks]).unwrap_or(1.0);
        if singular_flag != 0.0 || !diff_sq.is_finite() || !norm_sq.is_finite() {
            status.check(client)?;
        }

        let diff = diff_sq.max(0.0).sqrt();
        let w_norm = norm_sq.max(0.0).sqrt().max(1.0);
        if diff / w_norm <= tol {
            converged = true;
            break;
        }
    }

    // Form overdetermined 2n x n least-squares system:
    //   [ W12; W22 + I ] * X = -[ W11 + I; W21 ]
    let lhs = DenseMatrix::<F>::uninit(client, n2, n);
    let rhs = DenseMatrix::<F>::uninit(client, n2, n);
    let (cc, cd) = launch_config_1d(n2 * n);
    unsafe {
        extract_sign_ls_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            w.as_array_arg(),
            lhs.as_array_arg(),
            rhs.as_array_arg(),
            n as u32,
        );
    }

    let x_raw = qr_solve_mat(client, &lhs, &rhs)?;
    let x = symmetrize_dense_gpu(client, &x_raw);
    Ok((x, iters, converged))
}

// ============================================================================
// Public API: `care` and `dare`
// ============================================================================

/// Solve the continuous-time Algebraic Riccati Equation (CARE) for the unique stabilizing
/// symmetric positive-semidefinite solution `X` and optimal LQR state-feedback gain `K`.
///
/// Solves:
///
/// ```text
/// Aᵀ X + X A - X B R⁻¹ Bᵀ X + Q = 0,     K = R⁻¹ Bᵀ X
/// ```
///
/// where `A, Q ∈ ℝ^(n × n)` (`Q = Qᵀ ≽ 0`), `B ∈ ℝ^(n × m)`, and `R ∈ ℝ^(m × m)`
/// (`R = Rᵀ ≻ 0`), with `(A, B)` stabilizable and `(A, Q^(1/2))` detectable.
///
/// ## Algorithm
/// 1. Symmetrizes `Q` and `R` on GPU, computes `R⁻¹ Bᵀ` via Cholesky ([`potrf_uplo`] /
///    [`potrs_uplo`]), and forms the symmetric control Gramian `G = B R⁻¹ Bᵀ` (or `G = 0`
///    when `m == 0`).
/// 2. Assembles the `2n × 2n` Hamiltonian matrix `H = [[A, -G], [-Q, -Aᵀ]]` on GPU.
/// 3. Dispatches to either:
///    - **Laub's Hamiltonian Schur method** ([`CareMethod::Schur`], default for `n <= 128`):
///      real Schur decomposition of `H` via [`gees`], invariant-subspace reordering of the
///      `n` open left-half-plane eigenvalues (`Re(λ) < 0`), and GPU LU solve `U₁₁ᵀ X = U₂₁ᵀ`.
///    - **Matrix Sign Function iteration** ([`CareMethod::SignFunction`], default for
///      `n > 128`): determinantal-scaled Newton iteration `W_{k+1} = ½(γ_k W_k + γ_k⁻¹ W_k⁻¹)`
///      on GPU until convergence to `sign(H)`, followed by a `2n × n` GPU QR least-squares
///      solve ([`qr_solve_mat`]).
/// 4. If the relative residual exceeds `tol` and `config.newton_polish_steps > 0`, applies
///    **Newton–Kleinman defect-correction polishing** by solving the closed-loop Lyapunov
///    equation `A_clᵀ ΔX + ΔX A_cl + R(X) = 0` (`A_cl = A - G X`) via [`lyap`].
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `n × n` continuous-time state matrix `A`.
/// - `b`: Dense `n × m` input/control matrix `B` (`m == 0` reduces to a continuous Lyapunov
///   problem).
/// - `q`: Square `n × n` symmetric positive-semidefinite state-cost matrix `Q` (symmetrized
///   on GPU as `½(Q + Qᵀ)`).
/// - `r_mat`: Square `m × m` symmetric positive-definite input-cost matrix `R` (symmetrized
///   on GPU as `½(R + Rᵀ)`).
/// - `config`: Solver options ([`RiccatiConfig`]) controlling method selection, tolerance,
///   iteration budget, and Newton–Kleinman polishing steps.
///
/// # Returns
/// A [`RiccatiResult`] containing the stabilizing symmetric matrix `x` (`n × n`), optimal
/// gain `gain` (`m × n`), relative Frobenius residual norm, iteration count, and convergence
/// flag.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n`, `b` does not have `n`
///   rows, `q` is not `n × n`, or `r_mat` is not `m × m`.
/// - [`LibreSparseError::NotPositiveDefinite`] if `r_mat` fails Cholesky factorization.
/// - [`LibreSparseError::InvalidConfig`] in [`CareMethod::Schur`] if the Hamiltonian `H`
///   does not have exactly `n` eigenvalues in the open left half-plane (e.g., unstabilizable
///   or undetectable system, or eigenvalues on the imaginary axis).
/// - [`LibreSparseError::SingularMatrix`] if LU factorization fails during Schur extraction
///   or Matrix Sign Function iteration.
/// - Propagates any GPU BLAS/LAPACK or host-transfer error.
///
/// # References
/// - A. J. Laub (1979), *A Schur Method for Solving Algebraic Riccati Equations*, IEEE
///   Transactions on Automatic Control 24(6), 913–921.
/// - J. D. Roberts (1980), *Linear Model Reduction and Solution of the Algebraic Riccati
///   Equation by Use of the Sign Function*, International Journal of Control 32(4), 677–687.
/// - D. L. Kleinman (1968), *On an Iterative Technique for Riccati Equation Computations*,
///   IEEE Transactions on Automatic Control 13(1), 114–115.
/// - B. N. Datta (2004), *Numerical Methods for Linear Control Systems*, Elsevier.
pub fn care<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    q: &DenseMatrix<F>,
    r_mat: &DenseMatrix<F>,
    config: &RiccatiConfig,
) -> Result<RiccatiResult<F>> {
    crate::context::require_float_support::<F>(client, "care")?;
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "care: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "care: B must have n rows",
            expected: n,
            actual: b.nrows(),
        });
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "care: Q must be n x n",
            expected: n * n,
            actual: q.nrows() * q.ncols(),
        });
    }
    if r_mat.nrows() != m || r_mat.ncols() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "care: R must be m x m",
            expected: m * m,
            actual: r_mat.nrows() * r_mat.ncols(),
        });
    }
    if n == 0 {
        return Ok(RiccatiResult {
            x: DenseMatrix::zeros(client, 0, 0),
            gain: DenseMatrix::zeros(client, m, 0),
            residual_norm: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-12
    } else {
        1e-5
    };
    let one = F::new(1.0);
    let zero = F::new(0.0);

    let q_sym = symmetrize_dense_gpu(client, q);
    let q_norm = dense_fro_norm_gpu(client, &q_sym)?;

    // Compute R^{-1} B^T (`m x n`) and G = B R^{-1} B^T (`n x n`, symmetric).
    let (r_inv_bt, g_sym) = if m == 0 {
        (
            DenseMatrix::<F>::zeros(client, 0, n),
            DenseMatrix::<F>::zeros(client, n, n),
        )
    } else {
        let mut r_chol = symmetrize_dense_gpu(client, r_mat);
        potrf_uplo(client, Uplo::Lower, &mut r_chol)?;
        let mut r_inv_bt = dense_transpose_gpu(client, b);
        potrs_uplo(client, Uplo::Lower, &r_chol, &mut r_inv_bt)?;

        let mut g_raw = DenseMatrix::<F>::uninit(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            b,
            &r_inv_bt,
            zero,
            &mut g_raw,
        )?;
        (r_inv_bt, symmetrize_dense_gpu(client, &g_raw))
    };

    // Assemble 2n x 2n Hamiltonian H = [A, -G; -Q, -A^T] on GPU.
    let n2 = 2 * n;
    let h = DenseMatrix::<F>::uninit(client, n2, n2);
    let (cc, cd) = launch_config_1d(n2 * n2);
    unsafe {
        assemble_hamiltonian_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            g_sym.as_array_arg(),
            q_sym.as_array_arg(),
            h.as_array_arg(),
            n as u32,
        );
    }

    let method = match config.care_method {
        CareMethod::Auto => {
            if n <= 128 {
                CareMethod::Schur
            } else {
                CareMethod::SignFunction
            }
        }
        other => other,
    };

    let (mut x, iterations, mut converged) = match method {
        CareMethod::Schur | CareMethod::Auto => (care_schur_solve(client, &h, n)?, 1usize, true),
        CareMethod::SignFunction => {
            care_sign_function_solve(client, &h, n, tol, config.max_iters.max(1))?
        }
    };

    let (mut res_mat, mut rel_res) = care_residual_gpu(client, a, &g_sym, &q_sym, &x, q_norm)?;

    // Optional Kleinman-Newton defect-correction polish:
    //   A_cl = A - G * X
    //   A_cl^T * dX + dX * A_cl + R(X) = 0  (solved via `lyap(A_cl^T, R(X))`)
    if rel_res > tol && config.newton_polish_steps > 0 {
        for _ in 0..config.newton_polish_steps {
            let mut a_cl = a.clone_device(client);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(-1.0),
                &g_sym,
                &x,
                one,
                &mut a_cl,
            )?;
            let a_cl_t = dense_transpose_gpu(client, &a_cl);
            let Ok(dx) = lyap(client, &a_cl_t, &res_mat) else {
                break;
            };
            let mut x_cand = x.clone_device(client);
            dense_axpby_gpu(client, one, &dx, one, &mut x_cand);
            let x_cand = symmetrize_dense_gpu(client, &x_cand);
            let (cand_res_mat, cand_rel_res) =
                care_residual_gpu(client, a, &g_sym, &q_sym, &x_cand, q_norm)?;
            if cand_rel_res < rel_res {
                x = x_cand;
                res_mat = cand_res_mat;
                rel_res = cand_rel_res;
                if rel_res <= tol {
                    break;
                }
            } else {
                break;
            }
        }
    }

    // Optimal feedback gain K = R^{-1} B^T X (`m x n`).
    let mut gain = DenseMatrix::<F>::uninit(client, m, n);
    if m > 0 {
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &r_inv_bt,
            &x,
            zero,
            &mut gain,
        )?;
    }

    if rel_res <= tol * 100.0 {
        converged = true;
    }

    Ok(RiccatiResult {
        x,
        gain,
        residual_norm: rel_res,
        iterations,
        converged,
    })
}

/// Solve the discrete-time Algebraic Riccati Equation (DARE) for the unique stabilizing
/// symmetric positive-semidefinite solution `X` and optimal discrete-time LQR gain `K`.
///
/// Solves:
///
/// ```text
/// Aᵀ X A - X - (Aᵀ X B)(R + Bᵀ X B)⁻¹(Bᵀ X A) + Q = 0,
/// K = (R + Bᵀ X B)⁻¹ Bᵀ X A
/// ```
///
/// where `A, Q ∈ ℝ^(n × n)` (`Q = Qᵀ ≽ 0`), `B ∈ ℝ^(n × m)`, and `R ∈ ℝ^(m × m)`
/// (`R = Rᵀ ≻ 0`), with `(A, B)` d-stabilizable and `(A, Q^(1/2))` d-detectable.
///
/// ## Algorithm
/// Uses the 100% GPU-resident **Structure-Preserving Doubling Algorithm (SDA)**:
/// 1. Symmetrizes `Q` and `R` on GPU and forms `G₀ = B R⁻¹ Bᵀ` via Cholesky
///    ([`potrf_uplo`] / [`potrs_uplo`]), initializing `A₀ = A` and `H₀ = Q`. (When `m == 0`,
///    `G₀ = 0` and SDA reduces to a discrete-time Lyapunov iteration.)
/// 2. At each iteration `k`, forms `M_k = I + G_k H_k`, factorizes `M_k` via GPU LU
///    ([`getrf`]), solves `P_k = M_k⁻¹ A_k` and `W_G = M_k⁻¹ G_k` ([`getrs`]), and applies
///    the quadratically convergent doubling updates:
///    - `A_{k+1} = A_k P_k`
///    - `H_{k+1} = H_k + A_kᵀ H_k P_k` (symmetrized)
///    - `G_{k+1} = G_k + A_k W_G A_kᵀ` (symmetrized)
/// 3. Terminates when `‖H_{k+1} - H_k‖_F / max(‖H_{k+1}‖_F, 1) ≤ tol` and
///    `‖A_{k+1}‖_F ≤ √tol` (or `H` is stationary), then computes `K` by solving
///    `(R + Bᵀ X B) K = Bᵀ X A` via GPU Cholesky (with LU fallback) and evaluates the
///    exact relative Frobenius DARE residual on GPU.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `n × n` discrete-time state transition matrix `A`.
/// - `b`: Dense `n × m` input/control matrix `B` (`m == 0` reduces to a discrete Lyapunov
///   problem).
/// - `q`: Square `n × n` symmetric positive-semidefinite state-cost matrix `Q` (symmetrized
///   on GPU as `½(Q + Qᵀ)`).
/// - `r_mat`: Square `m × m` symmetric positive-definite input-cost matrix `R` (symmetrized
///   on GPU as `½(R + Rᵀ)`).
/// - `config`: Solver options ([`RiccatiConfig`]) controlling convergence tolerance and
///   maximum SDA iterations (`care_method` and `newton_polish_steps` are unused by `dare`).
///
/// # Returns
/// A [`RiccatiResult`] containing the stabilizing symmetric matrix `x` (`n × n`), optimal
/// gain `gain` (`m × n`), relative Frobenius residual norm, SDA iteration count, and
/// convergence flag.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n`, `b` does not have `n`
///   rows, `q` is not `n × n`, or `r_mat` is not `m × m`.
/// - [`LibreSparseError::NotPositiveDefinite`] if `r_mat` fails Cholesky factorization.
/// - [`LibreSparseError::SingularMatrix`] if `I + G_k H_k` or `R + Bᵀ X B` is singular
///   during LU factorization.
/// - Propagates any GPU BLAS/LAPACK or host-transfer error.
///
/// # References
/// - E. K.-W. Chu, H.-Y. Fan, W.-W. Lin & C.-S. Wang (2004), *Structure-Preserving
///   Algorithms for Periodic Discrete-Time Algebraic Riccati Equations*, International
///   Journal of Control 77(8), 767–788.
/// - T.-M. Huang, R.-C. Li & W.-W. Lin (2018), *Structure-Preserving Doubling Algorithms
///   for Nonlinear Matrix Equations*, SIAM.
pub fn dare<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    q: &DenseMatrix<F>,
    r_mat: &DenseMatrix<F>,
    config: &RiccatiConfig,
) -> Result<RiccatiResult<F>> {
    crate::context::require_float_support::<F>(client, "dare")?;
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dare: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dare: B must have n rows",
            expected: n,
            actual: b.nrows(),
        });
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dare: Q must be n x n",
            expected: n * n,
            actual: q.nrows() * q.ncols(),
        });
    }
    if r_mat.nrows() != m || r_mat.ncols() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dare: R must be m x m",
            expected: m * m,
            actual: r_mat.nrows() * r_mat.ncols(),
        });
    }
    if n == 0 {
        return Ok(RiccatiResult {
            x: DenseMatrix::zeros(client, 0, 0),
            gain: DenseMatrix::zeros(client, m, 0),
            residual_norm: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    let is_f64 = size_of::<F>() >= 8;
    let tol = if config.tol > 0.0 {
        config.tol
    } else if is_f64 {
        1e-12
    } else {
        1e-5
    };
    let max_iters = config.max_iters.max(1);
    let one = F::new(1.0);
    let zero = F::new(0.0);

    let q_sym = symmetrize_dense_gpu(client, q);
    let q_norm = dense_fro_norm_gpu(client, &q_sym)?;
    let r_sym = symmetrize_dense_gpu(client, r_mat);

    // G_0 = B R^{-1} B^T (`n x n`, symmetric PSD)
    let mut g_k = if m == 0 {
        DenseMatrix::<F>::zeros(client, n, n)
    } else {
        let mut r_chol = r_sym.clone_device(client);
        potrf_uplo(client, Uplo::Lower, &mut r_chol)?;
        let mut r_inv_bt = dense_transpose_gpu(client, b);
        potrs_uplo(client, Uplo::Lower, &r_chol, &mut r_inv_bt)?;
        let mut g_raw = DenseMatrix::<F>::uninit(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            b,
            &r_inv_bt,
            zero,
            &mut g_raw,
        )?;
        symmetrize_dense_gpu(client, &g_raw)
    };

    let mut a_k = a.clone_device(client);
    let mut h_k = q_sym.clone_device(client);

    // Preallocate all GPU scratch buffers once outside the SDA loop.
    let total = n * n;
    let mut m_lu = DenseMatrix::<F>::uninit(client, n, n);
    let mut ag_buf = DenseMatrix::<F>::uninit(client, n, 2 * n);
    let tmp_n = DenseMatrix::<F>::uninit(client, n, n);
    let mut a_next = DenseMatrix::<F>::uninit(client, n, n);
    let mut h_work = DenseMatrix::<F>::uninit(client, n, n);
    let mut h_next = DenseMatrix::<F>::uninit(client, n, n);
    let mut g_work = DenseMatrix::<F>::uninit(client, n, n);
    let mut g_next = DenseMatrix::<F>::uninit(client, n, n);

    let (use_plane, num_warps) = plane_reduce_params(client);
    let num_blocks = total.div_ceil(WORKGROUP_SIZE as usize).clamp(1, 256);
    let partials = DeviceVec::<F>::uninit(client, 3 * num_blocks + 1);
    let (cc_d, cd_d) = launch_config_1d(n);
    let (cc_pack, cd_pack) = launch_config_1d(total);

    let mut converged = false;
    let mut iters = 0usize;

    for k in 0..max_iters {
        iters = k + 1;

        // M_k = I + G_k * H_k
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &g_k,
            &h_k,
            zero,
            &mut m_lu,
        )?;
        unsafe {
            riccati_add_diag_kernel::launch_unchecked::<F>(
                client,
                cc_d.clone(),
                cd_d,
                m_lu.as_array_arg(),
                InputScalar::new(one, F::elem_type_native()),
                n as u32,
            );
        }

        let (piv, status) = getrf_device_status(client, &mut m_lu)?;

        // Pack [A_k | G_k] into `ag_buf` (`n x 2n`) and solve M_k * [P_k | W_G] = [A_k | G_k]
        // in a single batched-width `getrs` call.
        unsafe {
            riccati_pack_two_cols_kernel::launch_unchecked::<F>(
                client,
                cc_pack.clone(),
                cd_pack,
                a_k.as_array_arg(),
                g_k.as_array_arg(),
                ag_buf.as_array_arg(),
                total as u32,
            );
        }
        getrs(client, Transpose::NoTrans, &m_lu, &piv, &mut ag_buf)?;

        // A_{k+1} = A_k * P_k  (P_k sits in left n x n half of ag_buf at offset 0)
        gemm_submatrix(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n,
            n,
            n,
            one,
            a_k.raw_buf(),
            0,
            a_k.ld(),
            ag_buf.raw_buf(),
            0,
            ag_buf.ld(),
            zero,
            a_next.raw_buf(),
            0,
            a_next.ld(),
        );

        // H_{k+1} = H_k + A_k^T * (H_k * P_k)
        gemm_submatrix(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n,
            n,
            n,
            one,
            h_k.raw_buf(),
            0,
            h_k.ld(),
            ag_buf.raw_buf(),
            0,
            ag_buf.ld(),
            zero,
            tmp_n.raw_buf(),
            0,
            tmp_n.ld(),
        );
        h_work.copy_from(client, &h_k)?;
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            &a_k,
            &tmp_n,
            one,
            &mut h_work,
        )?;
        symmetrize_dense_into_gpu(client, &h_work, &mut h_next);

        // G_{k+1} = G_k + (A_k * W_G) * A_k^T  (W_G sits in right n x n half of ag_buf at offset total)
        gemm_submatrix(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n,
            n,
            n,
            one,
            a_k.raw_buf(),
            0,
            a_k.ld(),
            ag_buf.raw_buf(),
            total,
            ag_buf.ld(),
            zero,
            tmp_n.raw_buf(),
            0,
            tmp_n.ld(),
        );
        g_work.copy_from(client, &g_k)?;
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            one,
            &tmp_n,
            &a_k,
            one,
            &mut g_work,
        )?;
        symmetrize_dense_into_gpu(client, &g_work, &mut g_next);

        // Single-pass reduction for ||h_next - h_k||_F^2, ||h_next||_F^2, ||a_next||_F^2, and lu_info.
        unsafe {
            dare_convergence_norms_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(num_blocks as u32, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                h_next.as_array_arg(),
                h_k.as_array_arg(),
                a_next.as_array_arg(),
                BufferArg::from_raw_parts(status.handle().clone(), 1),
                partials.as_array_arg(),
                total as u32,
                num_blocks as u32,
                WORKGROUP_SIZE as usize,
                use_plane,
                num_warps,
            );
        }

        // Single host sync per iteration.
        let host = partials.to_vec(client)?;
        let diff_sq: f64 = host[..num_blocks]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
            .sum();
        let h_sq: f64 = host[num_blocks..2 * num_blocks]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
            .sum();
        let a_sq: f64 = host[2 * num_blocks..3 * num_blocks]
            .iter()
            .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
            .sum();
        let singular_flag = num_traits::ToPrimitive::to_f64(&host[3 * num_blocks]).unwrap_or(1.0);
        if singular_flag != 0.0 || !diff_sq.is_finite() || !h_sq.is_finite() || !a_sq.is_finite() {
            status.check(client)?;
        }

        let diff_h = diff_sq.max(0.0).sqrt();
        let h_norm = h_sq.max(0.0).sqrt().max(1.0);
        let a_norm = a_sq.max(0.0).sqrt();

        core::mem::swap(&mut a_k, &mut a_next);
        core::mem::swap(&mut h_k, &mut h_next);
        core::mem::swap(&mut g_k, &mut g_next);

        if diff_h / h_norm <= tol && (a_norm <= tol.sqrt() || diff_h == 0.0) {
            converged = true;
            break;
        }
    }

    let (gain, rel_res) = if m == 0 {
        // Pure discrete Lyapunov fallback residual: ||A^T X A - X + Q||_F / scale
        let mut xa = DenseMatrix::<F>::uninit(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            one,
            &h_k,
            a,
            zero,
            &mut xa,
        )?;
        let mut res = q_sym.clone_device(client);
        dense_axpby_gpu(client, F::new(-1.0), &h_k, one, &mut res);
        gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            one,
            a,
            &xa,
            one,
            &mut res,
        )?;
        let (r_norm, x_norm) = dense_dual_fro_norms_gpu(client, &res, &h_k)?;
        (
            DenseMatrix::zeros(client, 0, n),
            r_norm / q_norm.max(x_norm).max(1.0),
        )
    } else {
        dare_gain_and_residual_gpu(client, a, b, &q_sym, &r_sym, &h_k, q_norm)?
    };

    if rel_res <= tol * 100.0 {
        converged = true;
    }

    Ok(RiccatiResult {
        x: h_k,
        gain,
        residual_norm: rel_res,
        iterations: iters,
        converged,
    })
}
