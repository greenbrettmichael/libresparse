//! Nonlinear system solvers and fixed-point accelerators on GPU: Jacobian-Free
//! Newton–Krylov ([`JfnkSolver`]) and Anderson Acceleration ([`AndersonAccelerator`]).
//!
//! - [`JfnkSolver`]: Solves large nonlinear systems `F(x) = 0` on GPU without explicitly
//!   forming or storing the Jacobian `J(x) = ∂F/∂x`. Evaluates directional finite-difference
//!   Jacobian–vector products (forward or central, with Pernice–Walker perturbation `ε`,
//!   plus an optional analytic JVP override via [`NonlinearSystem::eval_jvp`]), adapts inner
//!   Krylov tolerances via Eisenstat–Walker forcing terms ([`ForcingStrategy::Choice1`] and
//!   [`ForcingStrategy::Choice2`]), globalizes Newton steps with safeguarded Armijo
//!   quadratic–cubic backtracking line search, and accepts any `libresparse`
//!   [`Preconditioner`] (AMG, ParILU0, ILUT, Additive Schwarz, lagging `SparseLu`, etc.)
//!   with configurable refresh intervals.
//! - [`AndersonAccelerator`]: GPU-resident Anderson mixing `AA(m)` for fixed-point problems
//!   `x = g(x)` (equivalently `f(x) = g(x) - x = 0`). Maintains an incremental GPU thin QR
//!   factorization `ΔF = Q R` updated via CGS2 orthogonalization and Givens column deletion,
//!   solves the small `m × m` Tikhonov-regularized least-squares subproblem in `f64`
//!   without squaring `κ(ΔF)`, and supports condition-number column pruning, damping `β`,
//!   step safeguarding, and periodic restarts.
//!
//! ## Typical Applications
//! - **JFNK**: Coupled multiphysics and steady/implicit-time nonlinear PDEs (Navier–Stokes,
//!   radiation hydrodynamics, reactive transport, hyperelasticity, phase-field models) where
//!   assembling an exact analytical Jacobian is expensive or impractical.
//! - **Anderson Acceleration**: Self-consistent field (SCF) / Kohn–Sham DFT electronic
//!   structure loops, Picard fixed-point iterations for nonlinear elliptic PDEs, proximal
//!   splitting / Douglas–Rachford / ADMM acceleration, and coupled fluid–structure
//!   interaction (FSI) fixed-point coupling.
//!
//! ## References
//! - D. A. Knoll & D. E. Keyes (2004), *Jacobian-Free Newton–Krylov Methods: A Survey of
//!   Approaches and Applications*, Journal of Computational Physics 193(2), 357–397.
//! - S. C. Eisenstat & H. F. Walker (1996), *Choosing the Forcing Terms in an Inexact
//!   Newton Method*, SIAM Journal on Scientific Computing 17(1), 16–32.
//! - M. Pernice & H. F. Walker (1998), *NITSOL: A Newton Iterative Solver for Nonlinear
//!   Systems*, SIAM Journal on Scientific Computing 19(1), 302–318.
//! - D. G. Anderson (1965), *Iterative Procedures for Nonlinear Integral Equations*, Journal
//!   of the ACM 12(4), 547–560.
//! - H. F. Walker & P. Ni (2011), *Anderson Acceleration for Fixed-Point Iterations*, SIAM
//!   Journal on Numerical Analysis 49(4), 1715–1735.

use core::cell::RefCell;

use cubecl::prelude::*;

use crate::blas1::nrm2;
use crate::blas2::gemv_submatrix;
use crate::blas3::gemm_view;
use crate::dense::{DenseMatrix, DenseView, RawBuf};
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::krylov::{BiCgStabSolver, GmresConfig, GmresSolver};
use crate::krylov_ext::FgmresSolver;
use crate::pcg::{IdentityPreconditioner, IterativeConfig};
use crate::traits::{LinearOperator, Preconditioner};
use crate::types::{DeviceVec, launch_config_1d};

fn gemv_view<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans: Transpose,
    alpha: F,
    a: DenseView<'_, F>,
    x: &DeviceVec<F>,
    beta: F,
    y: &mut DeviceVec<F>,
) -> Result<()> {
    gemv_submatrix(
        client,
        trans,
        a.nrows(),
        a.ncols(),
        alpha,
        a.raw_buf(),
        a.linear_offset(),
        a.ld(),
        RawBuf::new(x.handle(), x.len()),
        0,
        beta,
        RawBuf::new(y.handle(), y.len()),
        0,
    );
    Ok(())
}

// ============================================================================
// Scalar & GPU Kernels
// ============================================================================

#[inline]
fn f_from_f64<F: Float>(v: f64) -> F {
    F::new(v as f32) + F::new((v - (v as f32) as f64) as f32)
}

#[inline]
fn f_to_f64<F: num_traits::Float>(v: F) -> f64 {
    v.to_f64().unwrap_or(0.0)
}

#[inline]
fn machine_eps<F: num_traits::Float>() -> f64 {
    f_to_f64(F::epsilon()).max(1e-16)
}

/// Elementwise `out[i] = a[i] + alpha * b[i]`.
#[cube(launch_unchecked)]
fn linear_comb_1d_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    out: &mut [F],
    alpha: InputScalar,
    n_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = a[i] + alpha * b[i];
        i += stride;
    }
}

/// Elementwise `out[i] = inv_denom * (hi[i] - lo[i])`.
#[cube(launch_unchecked)]
fn fd_diff_1d_kernel<F: Float + CubeElement>(
    hi: &[F],
    lo: &[F],
    out: &mut [F],
    inv_denom: InputScalar,
    n_u32: u32,
) {
    let inv_denom = inv_denom.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = inv_denom * (hi[i] - lo[i]);
        i += stride;
    }
}

/// Elementwise `out[i] = alpha * a[i] + beta * b[i]`.
#[cube(launch_unchecked)]
fn axpby_into_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    out: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = alpha * a[i] + beta * b[i];
        i += stride;
    }
}

/// Elementwise `out[i] = scale * src[i]`.
#[cube(launch_unchecked)]
fn scale_copy_kernel<F: Float + CubeElement>(
    src: &[F],
    out: &mut [F],
    scale: InputScalar,
    n_u32: u32,
) {
    let scale = scale.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = scale * src[i];
        i += stride;
    }
}

/// Write vector `src` (length `n`) scaled by `scale` into column `col` of column-major dense
/// matrix `mat` with leading dimension `ld`.
#[cube(launch_unchecked)]
fn write_col_scaled_kernel<F: Float + CubeElement>(
    src: &[F],
    mat: &mut [F],
    scale: InputScalar,
    col_offset_u32: u32,
    n_u32: u32,
) {
    let scale = scale.get::<F>();
    let n = n_u32 as usize;
    let off = col_offset_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        mat[off + i] = scale * src[i];
        i += stride;
    }
}

/// Copy columns `1..ncols` left by one column (`dst[:, j] = src[:, j + 1]`) for column-major
/// dense buffers with leading dimension `ld`.
#[cube(launch_unchecked)]
fn shift_cols_left_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    n_u32: u32,
    ld_u32: u32,
    dst_ncols_u32: u32,
) {
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let total = n * (dst_ncols_u32 as usize);
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let row = idx % n;
        let col = idx / n;
        dst[row + col * ld] = src[row + (col + 1) * ld];
        idx += stride;
    }
}

fn launch_linear_comb<F: Float + CubeElement>(
    client: &Client,
    a: &DeviceVec<F>,
    b: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
    alpha: F,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        linear_comb_1d_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            out.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            n as u32,
        );
    }
}

fn launch_fd_diff<F: Float + CubeElement>(
    client: &Client,
    hi: &DeviceVec<F>,
    lo: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
    inv_denom: F,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        fd_diff_1d_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            hi.as_array_arg(),
            lo.as_array_arg(),
            out.as_array_arg(),
            InputScalar::new(inv_denom, F::elem_type_native()),
            n as u32,
        );
    }
}

fn launch_axpby_into<F: Float + CubeElement>(
    client: &Client,
    a: &DeviceVec<F>,
    b: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
    alpha: F,
    beta: F,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        axpby_into_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            out.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            n as u32,
        );
    }
}

fn launch_scale_copy<F: Float + CubeElement>(
    client: &Client,
    src: &DeviceVec<F>,
    out: &mut DeviceVec<F>,
    scale: F,
) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        scale_copy_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            out.as_array_arg(),
            InputScalar::new(scale, F::elem_type_native()),
            n as u32,
        );
    }
}

fn write_col_scaled<F: Float + CubeElement>(
    client: &Client,
    src: &DeviceVec<F>,
    mat: &mut DenseMatrix<F>,
    col: usize,
    scale: F,
) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let off = col * mat.ld();
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        write_col_scaled_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            mat.as_array_arg(),
            InputScalar::new(scale, F::elem_type_native()),
            off as u32,
            n as u32,
        );
    }
}

fn shift_cols_left<F: Float + CubeElement>(
    client: &Client,
    mat: &mut DenseMatrix<F>,
    scratch: &mut DenseMatrix<F>,
    ncols_before: usize,
) -> Result<()> {
    if ncols_before <= 1 {
        return Ok(());
    }
    let n = mat.nrows();
    let dst_cols = ncols_before - 1;
    let total = n * dst_cols;
    if total == 0 {
        return Ok(());
    }
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        shift_cols_left_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            mat.as_array_arg(),
            scratch.as_array_arg(),
            n as u32,
            mat.ld() as u32,
            dst_cols as u32,
        );
    }
    let src_view = scratch.submatrix(0, 0, n, dst_cols)?;
    let mut dst_view = mat.submatrix_mut(0, 0, n, dst_cols)?;
    dst_view.copy_from(client, src_view)?;
    Ok(())
}

// ============================================================================
// Part 1: Jacobian-Free Newton–Krylov (JFNK)
// ============================================================================

/// Nonlinear system `F(x) = 0` evaluated on GPU for [`JfnkSolver`].
///
/// Implementors provide residual evaluation on GPU (`eval_residual`) and may optionally supply
/// an exact analytical Jacobian–vector product (`eval_jvp`) or a lagging preconditioner update
/// hook (`update_preconditioner`). Commonly used for steady and implicit-time PDEs
/// (Navier–Stokes, reactive transport, hyperelasticity, phase-field models) and large-scale
/// multiphysics equilibrium problems.
pub trait NonlinearSystem<F: Float + CubeElement + num_traits::Float> {
    /// Return the state and residual vector dimension `n` (`x, F(x) ∈ ℝⁿ`).
    ///
    /// # Returns
    /// The problem dimension `n`.
    fn dim(&self) -> usize;

    /// Evaluate the nonlinear residual `F(x)` on GPU and write it into `f_out`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `x`: Current state iterate `x` of length `self.dim()`.
    /// - `f_out`: Output buffer of length `self.dim()` overwritten with `F(x)`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// Propagates any user-defined or GPU execution error encountered during evaluation.
    fn eval_residual(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        f_out: &mut DeviceVec<F>,
    ) -> Result<()>;

    /// Optional analytic Jacobian–vector product `J(x) v` evaluated on GPU.
    ///
    /// When implemented, avoids finite-difference truncation and cancellation error inside the
    /// inner Krylov solver.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `x`: Linearization point `x` of length `self.dim()`.
    /// - `v`: Direction vector `v` of length `self.dim()`.
    /// - `jv_out`: Output buffer of length `self.dim()` overwritten with `J(x) v` when
    ///   returning `Ok(true)`.
    ///
    /// # Returns
    /// `Ok(true)` if `jv_out` was populated analytically, or `Ok(false)` (default) to let
    /// [`JfnkSolver`] compute the directional finite-difference JVP automatically.
    ///
    /// # Errors
    /// Propagates any user-defined or GPU execution error.
    fn eval_jvp(
        &mut self,
        _client: &Client,
        _x: &DeviceVec<F>,
        _v: &DeviceVec<F>,
        _jv_out: &mut DeviceVec<F>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Optional hook invoked whenever [`JfnkSolver`] requests a preconditioner refresh.
    ///
    /// Typical implementations re-assemble or refactorize a lagging Jacobian preconditioner
    /// (e.g., ILU, AMG, or sparse LU) every `JfnkConfig::precond_refresh_interval` outer
    /// Newton iterations.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `x`: Current outer Newton iterate `x_k`.
    /// - `f`: Current residual vector `F(x_k)`.
    /// - `iter`: Zero-based outer Newton iteration index `k`.
    ///
    /// # Returns
    /// `Ok(())` on success (default no-op).
    ///
    /// # Errors
    /// Propagates any preconditioner assembly or factorization error.
    fn update_preconditioner(
        &mut self,
        _client: &Client,
        _x: &DeviceVec<F>,
        _f: &DeviceVec<F>,
        _iter: usize,
    ) -> Result<()> {
        Ok(())
    }
}

/// Eisenstat–Walker inexact Newton forcing-term strategy controlling the inner Krylov
/// termination tolerance `‖J(x_k) s_k + F(x_k)‖₂ ≤ η_k ‖F(x_k)‖₂`.
///
/// Adapts `η_k` automatically as the nonlinear residual decreases to prevent oversolving the
/// linear Newton system far from the solution while recovering superlinear or quadratic
/// convergence near the root.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ForcingStrategy {
    /// Constant forcing term `η_k = η` (clamped to `[1e-12, 0.99]`).
    Fixed(f64),
    /// Eisenstat–Walker Choice 1:
    /// `η_k = |‖F_k‖₂ - ‖F_{k-1} + J_{k-1} s_{k-1}‖₂| / ‖F_{k-1}‖₂`
    /// with golden-ratio safeguard `η_k >= η_{k-1}^((1 + √5)/2)` when the safeguard exceeds `0.1`.
    Choice1 {
        /// Upper cap `η_max` on the forcing term (e.g., `0.9`).
        eta_max: f64,
        /// Initial forcing term `η₀` used on the first Newton step (e.g., `0.5`).
        eta_0: f64,
    },
    /// Eisenstat–Walker Choice 2 (default):
    /// `η_k = γ · (‖F_k‖₂ / ‖F_{k-1}‖₂)^α`
    /// with safeguard `η_k >= γ · η_{k-1}^α` when the safeguard exceeds `0.1`.
    Choice2 {
        /// Scaling multiplier `γ ∈ (0, 1]` (default: `0.9`).
        gamma: f64,
        /// Convergence order exponent `α ∈ (1, 2]` (default: `2.0` for quadratic convergence).
        alpha: f64,
        /// Upper cap `η_max` on the forcing term (default: `0.9`).
        eta_max: f64,
        /// Initial forcing term `η₀` used on the first Newton step (default: `0.5`).
        eta_0: f64,
    },
}

impl Default for ForcingStrategy {
    fn default() -> Self {
        Self::Choice2 {
            gamma: 0.9,
            alpha: 2.0,
            eta_max: 0.9,
            eta_0: 0.5,
        }
    }
}

/// Inner Krylov linear solver used at each outer JFNK Newton step to solve
/// `J(x_k) s_k = -F(x_k)` approximately to relative tolerance `η_k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JfnkKrylovMethod {
    /// Restarted right-preconditioned GMRES(`restart`).
    Gmres {
        /// Arnoldi Krylov subspace restart dimension `m` (clamped to `[1, min(n, max_krylov_iters)]`).
        restart: usize,
    },
    /// Restarted Flexible GMRES(`restart`), supporting variable or nonlinear inner
    /// preconditioners (e.g., nested iterative solves).
    Fgmres {
        /// Flexible Arnoldi restart dimension `m` (clamped to `[1, min(n, max_krylov_iters)]`).
        restart: usize,
    },
    /// Right-preconditioned BiCGSTAB (short-recurrence, constant memory; useful when GMRES
    /// basis storage is prohibitive).
    BiCgStab,
}

impl Default for JfnkKrylovMethod {
    fn default() -> Self {
        Self::Gmres { restart: 30 }
    }
}

/// Directional finite-difference approximation for the Jacobian–vector product `J(x) v`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FiniteDiffScheme {
    /// First-order forward difference `(F(x + ε v) - F(x)) / ε` (1 residual evaluation per
    /// JVP; Pernice–Walker `ε` uses `√ε_mach`).
    #[default]
    Forward,
    /// Second-order central difference `(F(x + ε v) - F(x - ε v)) / (2 ε)` (2 residual
    /// evaluations per JVP; Pernice–Walker `ε` uses `ε_mach^(1/3)`, higher accuracy in `f32`
    /// or under strong nonlinear curvature).
    Central,
}

/// Configuration for [`JfnkSolver`].
///
/// Controls outer Newton convergence tolerances, Eisenstat–Walker forcing terms, inner Krylov
/// solver selection, directional finite-difference perturbation settings, Armijo backtracking
/// line search parameters, and lagging preconditioner refresh cadence.
#[derive(Debug, Clone, Copy)]
pub struct JfnkConfig {
    /// Maximum outer Newton iterations (default: `50`).
    pub max_iters: usize,
    /// Absolute residual norm stopping tolerance `‖F(x)‖₂ ≤ atol` (default: `1e-10`).
    pub atol: f64,
    /// Relative residual norm stopping tolerance `‖F(x)‖₂ ≤ rtol · ‖F(x₀)‖₂` (default: `1e-8`).
    pub rtol: f64,
    /// Step-size stopping tolerance `‖α s‖₂ ≤ step_tol · (1 + ‖x‖₂)` (triggered when
    /// `‖F(x)‖₂ ≤ 10 · max(atol, rtol · ‖F(x₀)‖₂)`; default: `1e-12`).
    pub step_tol: f64,
    /// Eisenstat–Walker forcing-term policy (default: [`ForcingStrategy::Choice2`]).
    pub forcing: ForcingStrategy,
    /// Inner Krylov solver (default: [`JfnkKrylovMethod::Gmres`] with `restart = 30`).
    pub krylov: JfnkKrylovMethod,
    /// Maximum inner Krylov iterations per Newton step (default: `200`).
    pub max_krylov_iters: usize,
    /// Directional finite-difference scheme (default: [`FiniteDiffScheme::Forward`]).
    pub fd_scheme: FiniteDiffScheme,
    /// Optional fixed finite-difference perturbation `ε > 0`. When `None` (default), uses the
    /// Pernice–Walker formula `ε = c · √(1 + ‖x‖₂) / ‖v‖₂`, where `c = √ε_mach` for
    /// [`FiniteDiffScheme::Forward`] and `c = ε_mach^(1/3)` for [`FiniteDiffScheme::Central`].
    pub fd_eps: Option<f64>,
    /// Maximum backtracking line-search trials per Newton step (default: `12`).
    pub max_line_search_steps: usize,
    /// Armijo sufficient-decrease constant `c₁ ∈ (0, 1)` on the merit function
    /// `φ(α) = ½ ‖F(x + α s)‖₂²` (default: `1e-4`).
    pub armijo_c1: f64,
    /// Minimum line-search step fraction `α_min` (default: `1e-6`).
    pub min_alpha: f64,
    /// Invoke [`NonlinearSystem::update_preconditioner`] every `precond_refresh_interval`
    /// outer Newton iterations (`0` disables refreshes; default: `1`).
    pub precond_refresh_interval: usize,
}

impl Default for JfnkConfig {
    fn default() -> Self {
        Self {
            max_iters: 50,
            atol: 1e-10,
            rtol: 1e-8,
            step_tol: 1e-12,
            forcing: ForcingStrategy::default(),
            krylov: JfnkKrylovMethod::default(),
            max_krylov_iters: 200,
            fd_scheme: FiniteDiffScheme::Forward,
            fd_eps: None,
            max_line_search_steps: 12,
            armijo_c1: 1e-4,
            min_alpha: 1e-6,
            precond_refresh_interval: 1,
        }
    }
}

impl JfnkConfig {
    fn validate(&self) -> Result<()> {
        if self.max_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "JfnkConfig::max_iters must be >= 1".into(),
            ));
        }
        if self.max_krylov_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "JfnkConfig::max_krylov_iters must be >= 1".into(),
            ));
        }
        if !self.atol.is_finite() || self.atol < 0.0 || !self.rtol.is_finite() || self.rtol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "JfnkConfig tolerances must be finite and >= 0".into(),
            ));
        }
        if let Some(eps) = self.fd_eps
            && (!eps.is_finite() || eps <= 0.0)
        {
            return Err(LibreSparseError::InvalidConfig(
                "JfnkConfig::fd_eps must be finite and > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Convergence report returned by [`JfnkSolver::solve`] and
/// [`JfnkSolver::solve_unpreconditioned`].
#[derive(Debug, Clone, Copy)]
pub struct JfnkReport {
    /// `true` if the residual norm met `max(atol, rtol · ‖F(x₀)‖₂)` or the step-size
    /// stopping criterion was satisfied with residual within `10×` of the target tolerance.
    pub converged: bool,
    /// Number of outer Newton iterations executed.
    pub iterations: usize,
    /// Total calls to [`NonlinearSystem::eval_residual`] (including finite-difference JVPs
    /// and Armijo backtracking line-search trials).
    pub function_evals: usize,
    /// Total Jacobian–vector products evaluated inside the inner Krylov solver.
    pub jvp_evals: usize,
    /// Total inner Krylov iterations accumulated across all outer Newton steps.
    pub linear_iters: usize,
    /// Initial residual Euclidean norm `‖F(x₀)‖₂`.
    pub initial_residual: f64,
    /// Final residual Euclidean norm `‖F(x*)‖₂`.
    pub final_residual: f64,
    /// Euclidean norm `‖α s‖₂` of the final accepted damped Newton step.
    pub final_step_norm: f64,
}

/// Internal matrix-free [`LinearOperator`] wrapping a [`NonlinearSystem`] at a fixed point `x`.
struct FiniteDiffJvpOp<'a, F: Float + CubeElement + num_traits::Float, S> {
    n: usize,
    x: &'a DeviceVec<F>,
    x_norm: f64,
    f_x: &'a DeviceVec<F>,
    scheme: FiniteDiffScheme,
    fd_eps: Option<f64>,
    state: RefCell<JvpScratch<'a, F, S>>,
}

struct JvpScratch<'a, F: Float + CubeElement + num_traits::Float, S> {
    system: &'a mut S,
    x_pert: &'a mut DeviceVec<F>,
    f_plus: &'a mut DeviceVec<F>,
    f_minus: Option<&'a mut DeviceVec<F>>,
    function_evals: usize,
    jvp_evals: usize,
}

impl<'a, F, S> LinearOperator<F> for FiniteDiffJvpOp<'a, F, S>
where
    F: Float + CubeElement + num_traits::Float,
    S: NonlinearSystem<F>,
{
    fn nrows(&self) -> usize {
        self.n
    }

    fn apply(&self, client: &Client, v: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        let mut st = self.state.borrow_mut();
        st.jvp_evals += 1;

        // Allow optional analytic JVP override.
        if st.system.eval_jvp(client, self.x, v, y)? {
            return Ok(());
        }

        let v_norm = f_to_f64(nrm2(client, v)?);
        if v_norm == 0.0 || !v_norm.is_finite() {
            y.fill_zero(client);
            return Ok(());
        }

        let eps = match self.fd_eps {
            Some(e) => e,
            None => {
                // Pernice–Walker (1998) perturbation scaling.
                let sqrt_eps = match self.scheme {
                    FiniteDiffScheme::Forward => machine_eps::<F>().sqrt(),
                    FiniteDiffScheme::Central => machine_eps::<F>().cbrt(),
                };
                sqrt_eps * (1.0 + self.x_norm).sqrt() / v_norm
            }
        };
        let eps_f = f_from_f64::<F>(eps);

        // Evaluate F(x + eps * v)
        let JvpScratch {
            system,
            x_pert,
            f_plus,
            f_minus,
            function_evals,
            ..
        } = &mut *st;

        launch_linear_comb(client, self.x, v, x_pert, eps_f);
        system.eval_residual(client, x_pert, f_plus)?;
        *function_evals += 1;

        match self.scheme {
            FiniteDiffScheme::Forward => {
                let inv_eps = f_from_f64::<F>(1.0 / eps);
                launch_fd_diff(client, f_plus, self.f_x, y, inv_eps);
            }
            FiniteDiffScheme::Central => {
                let fm = f_minus
                    .as_deref_mut()
                    .expect("central FD scratch allocated when scheme == Central");
                launch_linear_comb(client, self.x, v, x_pert, f_from_f64::<F>(-eps));
                system.eval_residual(client, x_pert, fm)?;
                *function_evals += 1;
                let inv_2eps = f_from_f64::<F>(0.5 / eps);
                launch_fd_diff(client, f_plus, fm, y, inv_2eps);
            }
        }
        Ok(())
    }
}

/// GPU Jacobian-Free Newton–Krylov (JFNK) solver for large-scale nonlinear systems
/// `F(x) = 0`.
///
/// Solves coupled nonlinear algebraic and discretized PDE systems on GPU without forming or
/// storing the Jacobian matrix `J(x) = ∂F/∂x`. Commonly used for steady and implicit-time
/// multiphysics PDEs (Navier–Stokes, reactive transport, radiation hydrodynamics,
/// hyperelasticity, phase-field models).
pub struct JfnkSolver;

impl JfnkSolver {
    /// Solve `F(x) = 0` on GPU starting from initial guess `x` using a right preconditioner
    /// `precond`.
    ///
    /// ## Algorithm
    /// 1. Evaluates `F(x₀)` and sets target tolerance `tol = max(atol, rtol · ‖F(x₀)‖₂)`.
    /// 2. At each outer Newton iteration `k`:
    ///    - Refreshes the preconditioner via [`NonlinearSystem::update_preconditioner`] every
    ///      `config.precond_refresh_interval` iterations (when non-zero).
    ///    - Solves the inexact Newton linear system `J(x_k) s_k = -F(x_k)` to relative
    ///      tolerance `η_k` using [`JfnkKrylovMethod`] (`Gmres`, `Fgmres`, or `BiCgStab`),
    ///      evaluating matrix–vector products via [`NonlinearSystem::eval_jvp`] if provided or
    ///      directional finite differences ([`FiniteDiffScheme::Forward`] /
    ///      [`FiniteDiffScheme::Central`]) with Pernice–Walker perturbation scaling otherwise.
    ///    - Globalizes `s_k` with safeguarded Armijo backtracking line search (quadratic on
    ///      first backtrack, cubic thereafter) on `φ(α) = ½ ‖F(x_k + α s_k)‖₂²`.
    ///    - Updates the Eisenstat–Walker forcing term `η_{k+1}` per `config.forcing`.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `system`: User-supplied [`NonlinearSystem`] implementing `F(x)` (and optionally
    ///   analytic JVPs and preconditioner updates).
    /// - `precond`: Right [`Preconditioner`] applied inside the inner Krylov solver.
    /// - `x`: Initial guess vector of length `system.dim()`, overwritten in place with the
    ///   final iterate.
    /// - `config`: Solver configuration ([`JfnkConfig`]).
    ///
    /// # Returns
    /// A [`JfnkReport`] summarizing convergence status, outer Newton iterations, residual
    /// evaluations, JVP evaluations, inner Krylov iterations, and initial/final residual norms.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation (`max_iters == 0`,
    ///   `max_krylov_iters == 0`, negative/non-finite `atol`/`rtol`, or non-positive/non-finite
    ///   `fd_eps`).
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != system.dim()`.
    /// - Propagates any residual evaluation, JVP, preconditioner, inner Krylov, or GPU error.
    ///
    /// # References
    /// - D. A. Knoll & D. E. Keyes (2004), *Jacobian-Free Newton–Krylov Methods: A Survey of
    ///   Approaches and Applications*, Journal of Computational Physics 193(2), 357–397.
    /// - S. C. Eisenstat & H. F. Walker (1996), *Choosing the Forcing Terms in an Inexact
    ///   Newton Method*, SIAM Journal on Scientific Computing 17(1), 16–32.
    /// - M. Pernice & H. F. Walker (1998), *NITSOL: A Newton Iterative Solver for Nonlinear
    ///   Systems*, SIAM Journal on Scientific Computing 19(1), 302–318.
    pub fn solve<F, S, P>(
        client: &Client,
        system: &mut S,
        precond: &P,
        x: &mut DeviceVec<F>,
        config: &JfnkConfig,
    ) -> Result<JfnkReport>
    where
        F: Float + CubeElement + num_traits::Float,
        S: NonlinearSystem<F>,
        P: Preconditioner<F>,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = system.dim();
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "JfnkSolver::solve (x)",
                expected: n,
                actual: x.len(),
            });
        }
        if n == 0 {
            return Ok(JfnkReport {
                converged: true,
                iterations: 0,
                function_evals: 0,
                jvp_evals: 0,
                linear_iters: 0,
                initial_residual: 0.0,
                final_residual: 0.0,
                final_step_norm: 0.0,
            });
        }

        let mut f = DeviceVec::<F>::zeros(client, n);
        let mut rhs = DeviceVec::<F>::zeros(client, n);
        let mut step = DeviceVec::<F>::zeros(client, n);
        let mut x_trial = DeviceVec::<F>::zeros(client, n);
        let mut f_trial = DeviceVec::<F>::zeros(client, n);
        let mut x_pert = DeviceVec::<F>::uninit(client, n);
        let mut f_plus = DeviceVec::<F>::uninit(client, n);
        let mut f_minus = if config.fd_scheme == FiniteDiffScheme::Central {
            Some(DeviceVec::<F>::uninit(client, n))
        } else {
            None
        };

        let mut function_evals = 0usize;
        let mut jvp_evals = 0usize;
        let mut linear_iters = 0usize;

        system.eval_residual(client, x, &mut f)?;
        function_evals += 1;

        let initial_residual = f_to_f64(nrm2(client, &f)?);
        let mut cur_res = initial_residual;
        let target_tol = config.atol.max(config.rtol * initial_residual);

        if cur_res <= target_tol {
            return Ok(JfnkReport {
                converged: true,
                iterations: 0,
                function_evals,
                jvp_evals,
                linear_iters,
                initial_residual,
                final_residual: cur_res,
                final_step_norm: 0.0,
            });
        }

        // Pre-allocate reusable Krylov workspace once across all Newton iterations.
        let mut gmres_ws = match config.krylov {
            JfnkKrylovMethod::Gmres { restart } => {
                let m = restart.max(1).min(n).min(config.max_krylov_iters);
                Some(GmresSolver::<F>::new(client, n, m))
            }
            _ => None,
        };
        let mut fgmres_ws = match config.krylov {
            JfnkKrylovMethod::Fgmres { restart } => {
                let m = restart.max(1).min(n).min(config.max_krylov_iters);
                Some(FgmresSolver::<F>::new(client, n, m))
            }
            _ => None,
        };
        let mut bicg_ws = match config.krylov {
            JfnkKrylovMethod::BiCgStab => Some(BiCgStabSolver::<F>::new(client, n)),
            _ => None,
        };

        let mut eta = match config.forcing {
            ForcingStrategy::Fixed(e) => e.clamp(1e-12, 0.99),
            ForcingStrategy::Choice1 { eta_0, .. } => eta_0.clamp(1e-12, 0.99),
            ForcingStrategy::Choice2 { eta_0, .. } => eta_0.clamp(1e-12, 0.99),
        };
        let mut final_step_norm = 0.0;
        let mut iterations = 0usize;

        for iter in 0..config.max_iters {
            iterations = iter + 1;

            if config.precond_refresh_interval > 0 && iter % config.precond_refresh_interval == 0 {
                system.update_preconditioner(client, x, &f, iter)?;
            }

            // rhs = -F(x)
            launch_scale_copy(client, &f, &mut rhs, F::new(-1.0));
            step.fill_zero(client);

            let x_norm = f_to_f64(nrm2(client, x)?);

            let lin_atol = 0.1 * target_tol;
            let lin_rtol = eta.clamp(1e-12, 0.99);

            let (lin_iters, lin_res) = {
                let op = FiniteDiffJvpOp {
                    n,
                    x,
                    x_norm,
                    f_x: &f,
                    scheme: config.fd_scheme,
                    fd_eps: config.fd_eps,
                    state: RefCell::new(JvpScratch {
                        system,
                        x_pert: &mut x_pert,
                        f_plus: &mut f_plus,
                        f_minus: f_minus.as_mut(),
                        function_evals: 0,
                        jvp_evals: 0,
                    }),
                };

                let rep = match config.krylov {
                    JfnkKrylovMethod::Gmres { restart } => {
                        let gcfg = GmresConfig {
                            max_iters: config.max_krylov_iters,
                            restart: restart.max(1),
                            rtol: lin_rtol,
                            atol: lin_atol,
                            reorthogonalize: true,
                        };
                        gmres_ws
                            .as_mut()
                            .unwrap()
                            .solve(client, &op, precond, &rhs, &mut step, &gcfg)?
                    }
                    JfnkKrylovMethod::Fgmres { restart } => {
                        let gcfg = GmresConfig {
                            max_iters: config.max_krylov_iters,
                            restart: restart.max(1),
                            rtol: lin_rtol,
                            atol: lin_atol,
                            reorthogonalize: true,
                        };
                        fgmres_ws
                            .as_mut()
                            .unwrap()
                            .solve(client, &op, precond, &rhs, &mut step, &gcfg)?
                    }
                    JfnkKrylovMethod::BiCgStab => {
                        let icfg = IterativeConfig {
                            max_iters: config.max_krylov_iters,
                            rtol: lin_rtol,
                            atol: lin_atol,
                            check_interval: 1,
                        };
                        bicg_ws
                            .as_mut()
                            .unwrap()
                            .solve(client, &op, precond, &rhs, &mut step, &icfg)?
                    }
                };

                let st = op.state.borrow();
                function_evals += st.function_evals;
                jvp_evals += st.jvp_evals;
                (rep.iterations, rep.residual_norm)
            };
            linear_iters += lin_iters;

            let step_norm = f_to_f64(nrm2(client, &step)?);
            if step_norm == 0.0 || !step_norm.is_finite() {
                break;
            }

            // Safeguarded Armijo backtracking line search with quadratic/cubic interpolation.
            // Merit function phi(alpha) = 0.5 * ||F(x + alpha * s)||_2^2.
            // Directional derivative phi'(0) = F(x)^T (J s) ~ -||F(x)||_2^2.
            let phi0 = 0.5 * cur_res * cur_res;
            let dphi0 = -(cur_res * cur_res);
            let mut alpha = 1.0_f64;
            let mut alpha_prev = 1.0_f64;
            let mut phi_prev = phi0;
            let mut accepted = false;
            let mut next_res = cur_res;

            for ls_step in 0..=config.max_line_search_steps {
                launch_linear_comb(client, x, &step, &mut x_trial, f_from_f64::<F>(alpha));
                system.eval_residual(client, &x_trial, &mut f_trial)?;
                function_evals += 1;

                next_res = f_to_f64(nrm2(client, &f_trial)?);
                let phi = 0.5 * next_res * next_res;

                // Sufficient decrease: ||F(x + alpha s)|| <= (1 - c1 * alpha * (1 - eta)) ||F(x)||
                // Equivalent Armijo test on phi(alpha) <= phi(0) + c1 * alpha * dphi0.
                if next_res.is_finite() && phi <= phi0 + config.armijo_c1 * alpha * dphi0 {
                    accepted = true;
                    break;
                }
                if ls_step == config.max_line_search_steps || alpha <= config.min_alpha {
                    // Accept if residual still decreased at all.
                    if next_res.is_finite() && next_res < cur_res {
                        accepted = true;
                    }
                    break;
                }

                // Safeguarded quadratic (first backtrack) or cubic (subsequent) step selection.
                let alpha_new = if ls_step == 0 || !phi.is_finite() {
                    if phi.is_finite() {
                        let denom = 2.0 * (phi - phi0 - dphi0 * alpha);
                        if denom > 0.0 {
                            -dphi0 * alpha * alpha / denom
                        } else {
                            0.5 * alpha
                        }
                    } else {
                        0.5 * alpha
                    }
                } else {
                    cubic_backtrack(alpha, phi, alpha_prev, phi_prev, phi0, dphi0)
                };
                alpha_prev = alpha;
                phi_prev = phi;
                alpha = alpha_new
                    .clamp(0.1 * alpha, 0.5 * alpha)
                    .max(config.min_alpha);
            }

            if !accepted {
                // Take the smallest step if it stayed finite, otherwise stop.
                if !next_res.is_finite() {
                    break;
                }
            }

            let prev_res = cur_res;
            x.copy_from(client, &x_trial)?;
            f.copy_from(client, &f_trial)?;
            cur_res = next_res;
            final_step_norm = alpha * step_norm;

            if cur_res <= target_tol {
                return Ok(JfnkReport {
                    converged: true,
                    iterations,
                    function_evals,
                    jvp_evals,
                    linear_iters,
                    initial_residual,
                    final_residual: cur_res,
                    final_step_norm,
                });
            }

            if final_step_norm <= config.step_tol * (1.0 + x_norm) && cur_res <= 10.0 * target_tol {
                return Ok(JfnkReport {
                    converged: true,
                    iterations,
                    function_evals,
                    jvp_evals,
                    linear_iters,
                    initial_residual,
                    final_residual: cur_res,
                    final_step_norm,
                });
            }

            // Update Eisenstat–Walker forcing term eta_k.
            eta = update_forcing_term(config.forcing, eta, prev_res, cur_res, lin_res, target_tol);
        }

        Ok(JfnkReport {
            converged: cur_res <= target_tol,
            iterations,
            function_evals,
            jvp_evals,
            linear_iters,
            initial_residual,
            final_residual: cur_res,
            final_step_norm,
        })
    }

    /// Convenience wrapper around [`Self::solve`] using [`IdentityPreconditioner`].
    ///
    /// Solves `F(x) = 0` on GPU without preconditioning.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `system`: User-supplied [`NonlinearSystem`] implementing `F(x)`.
    /// - `x`: Initial guess vector of length `system.dim()`, overwritten in place with the
    ///   final iterate.
    /// - `config`: Solver configuration ([`JfnkConfig`]).
    ///
    /// # Returns
    /// A [`JfnkReport`] summarizing convergence status, iterations, evaluations, and residuals.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != system.dim()`.
    /// - Propagates any residual evaluation, JVP, Krylov, or GPU error.
    ///
    /// # References
    /// - D. A. Knoll & D. E. Keyes (2004), *Jacobian-Free Newton–Krylov Methods: A Survey of
    ///   Approaches and Applications*, Journal of Computational Physics 193(2), 357–397.
    pub fn solve_unpreconditioned<F, S>(
        client: &Client,
        system: &mut S,
        x: &mut DeviceVec<F>,
        config: &JfnkConfig,
    ) -> Result<JfnkReport>
    where
        F: Float + CubeElement + num_traits::Float,
        S: NonlinearSystem<F>,
    {
        crate::context::require_float_support::<F>(client, "solve_unpreconditioned")?;
        let id = IdentityPreconditioner;
        Self::solve(client, system, &id, x, config)
    }
}

fn cubic_backtrack(a1: f64, f1: f64, a0: f64, f0: f64, phi0: f64, dphi0: f64) -> f64 {
    let d1 = f1 - phi0 - dphi0 * a1;
    let d0 = f0 - phi0 - dphi0 * a0;
    let denom = a1 * a1 * a0 * a0 * (a1 - a0);
    if denom.abs() < 1e-30 || !denom.is_finite() {
        return 0.5 * a1;
    }
    let a = (a0 * a0 * d1 - a1 * a1 * d0) / denom;
    let b = (-a0 * a0 * a0 * d1 + a1 * a1 * a1 * d0) / denom;
    let disc = b * b - 3.0 * a * dphi0;
    if disc < 0.0 || !disc.is_finite() {
        return 0.5 * a1;
    }
    if a.abs() < 1e-30 {
        if b.abs() < 1e-30 {
            return 0.5 * a1;
        }
        return -dphi0 / (2.0 * b);
    }
    (-b + disc.sqrt()) / (3.0 * a)
}

fn update_forcing_term(
    strategy: ForcingStrategy,
    eta_prev: f64,
    prev_res: f64,
    cur_res: f64,
    lin_res: f64,
    target_tol: f64,
) -> f64 {
    let denom = prev_res.max(1e-30);
    let raw = match strategy {
        ForcingStrategy::Fixed(e) => return e.clamp(1e-12, 0.99),
        ForcingStrategy::Choice1 { eta_max, .. } => {
            let mut e = (cur_res - lin_res).abs() / denom;
            let safeguard = eta_prev.powf(0.5 * (1.0 + 5.0_f64.sqrt()));
            if safeguard > 0.1 {
                e = e.max(safeguard);
            }
            e.min(eta_max)
        }
        ForcingStrategy::Choice2 {
            gamma,
            alpha,
            eta_max,
            ..
        } => {
            let mut e = gamma * (cur_res / denom).powf(alpha);
            let safeguard = gamma * eta_prev.powf(alpha);
            if safeguard > 0.1 {
                e = e.max(safeguard);
            }
            e.min(eta_max)
        }
    };
    // Prevent over-solving on the final step while staying accurate.
    let oversolve_guard = 0.5 * target_tol / cur_res.max(1e-30);
    raw.max(oversolve_guard.min(0.5)).clamp(1e-12, 0.99)
}

// ============================================================================
// Part 2: GPU-Resident Anderson Acceleration AA(m)
// ============================================================================

/// Configuration for [`AndersonAccelerator`] (`AA(m)`).
///
/// Controls history window depth, Picard mixing/damping, Tikhonov regularization,
/// QR condition-number pruning, safeguarding, periodic restarts, and stopping tolerances
/// for GPU-accelerated fixed-point iteration `x = g(x)`.
///
/// # Common Use Cases
///
/// - Accelerating self-consistent field (SCF / DFT) and Kohn–Sham density mixing loops
///   (Pulay DIIS).
/// - Accelerating proximal splitting, ADMM, Douglas–Rachford, and monotone operator
///   fixed-point iterations.
/// - Accelerating partitioned multiphysics and fluid–structure interaction (FSI) coupling
///   loops.
#[derive(Debug, Clone, Copy)]
pub struct AndersonConfig {
    /// Anderson history window depth `m` (default: `10`).
    ///
    /// Number of past difference pairs `(Δf_j, Δg_j)` retained in the least-squares
    /// mixing subproblem. Setting `history = 0` degenerates to pure damped Picard
    /// iteration `x_{k+1} = (1 − β) x_k + β g(x_k)`.
    pub history: usize,
    /// Mixing / damping parameter `β ∈ (0, 2]` (default: `1.0`).
    ///
    /// Typical values lie in `(0, 1]` (under-relaxation for stability), while values in
    /// `(1, 2]` apply over-relaxation. Must be finite and in `(0, 2]`.
    pub beta: f64,
    /// Tikhonov regularization parameter `λ ≥ 0` (default: `1e-10`).
    ///
    /// Regularizes the small `k × k` least-squares subproblem
    /// `min_γ ‖ΔF γ − f_k‖₂² + λ ‖γ‖₂²` (equivalently `min_γ ‖R γ − c‖₂² + λ ‖γ‖₂²`)
    /// to prevent coefficient blow-up when recent residual differences are nearly
    /// collinear. Setting `0.0` solves the unregularized triangular system directly.
    pub reg: f64,
    /// Maximum tolerated condition number of the QR factor `R` (default: `1e12`).
    ///
    /// Whenever the estimated condition number `κ(R)` exceeds `max_cond` and more than
    /// one history column is active, the oldest column is removed via Givens QR column
    /// deletion until `κ(R) ≤ max_cond`. Must be finite and `≥ 1.0`.
    pub max_cond: f64,
    /// Optional safeguarding factor against explosive steps or residual growth
    /// (default: `Some(10.0)`).
    ///
    /// When `Some(c)`, if the current residual norm satisfies `‖f_k‖₂ > c · max(best_res, 1e-30)`
    /// or the extrapolated step norm satisfies `‖x_{k+1} − x_k‖₂ > c · (‖f_k‖₂ + 1e-14)`,
    /// the accelerator clears stale history and falls back to a damped Picard step.
    /// Set to `None` to disable safeguarding.
    pub safeguard_factor: Option<f64>,
    /// Optional periodic restart interval `K` (default: `None`).
    ///
    /// When `Some(k)` with `k > 0`, clears the accumulated QR history every `k` calls
    /// to [`AndersonAccelerator::step`].
    pub restart_interval: Option<usize>,
    /// Maximum fixed-point evaluations performed by [`AndersonAccelerator::solve`]
    /// (default: `200`).
    pub max_iters: usize,
    /// Absolute fixed-point residual tolerance `‖g(x) − x‖₂ ≤ atol` for
    /// [`AndersonAccelerator::solve`] (default: `1e-10`).
    pub atol: f64,
    /// Relative fixed-point residual tolerance `‖g(x) − x‖₂ ≤ rtol · ‖g(x₀) − x₀‖₂` for
    /// [`AndersonAccelerator::solve`] (default: `1e-8`).
    pub rtol: f64,
}

impl Default for AndersonConfig {
    fn default() -> Self {
        Self {
            history: 10,
            beta: 1.0,
            reg: 1e-10,
            max_cond: 1e12,
            safeguard_factor: Some(10.0),
            restart_interval: None,
            max_iters: 200,
            atol: 1e-10,
            rtol: 1e-8,
        }
    }
}

impl AndersonConfig {
    fn validate(&self) -> Result<()> {
        if !self.beta.is_finite() || self.beta <= 0.0 || self.beta > 2.0 {
            return Err(LibreSparseError::InvalidConfig(
                "AndersonConfig::beta must be finite and in (0, 2]".into(),
            ));
        }
        if !self.reg.is_finite() || self.reg < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "AndersonConfig::reg must be finite and >= 0".into(),
            ));
        }
        if !self.max_cond.is_finite() || self.max_cond < 1.0 {
            return Err(LibreSparseError::InvalidConfig(
                "AndersonConfig::max_cond must be finite and >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Convergence report returned by [`AndersonAccelerator::solve`].
#[derive(Debug, Clone, Copy)]
pub struct AndersonReport {
    /// `true` if `‖g(x) − x‖₂ ≤ max(atol, rtol · ‖g(x₀) − x₀‖₂)` was reached within `max_iters`.
    pub converged: bool,
    /// Number of fixed-point map evaluations `g(x)` performed.
    pub iterations: usize,
    /// Initial fixed-point residual norm `‖g(x₀) − x₀‖₂`.
    pub initial_residual: f64,
    /// Final fixed-point residual norm `‖g(x) − x‖₂` at termination.
    pub final_residual: f64,
    /// Number of periodic history restarts triggered during the solve.
    pub restarts: usize,
    /// Number of safeguarding fallbacks to damped Picard steps triggered during the solve.
    pub safeguard_fallbacks: usize,
}

/// GPU-resident Anderson Acceleration `AA(m)` for fixed-point problems `x = g(x)`.
///
/// Accelerates slowly converging fixed-point iterations `x_{k+1} = g(x_k)` by computing
/// an optimal affine combination of the last `m` iterates that minimizes the linearized
/// fixed-point residual `f(x) = g(x) − x` in the Euclidean 2-norm:
///
/// `min_γ ‖ΔF_k γ − f_k‖₂² + λ ‖γ‖₂²`
///
/// followed by the damped mixing update
///
/// `x_{k+1} = (1 − β) (x_k − ΔX_k γ) + β (g_k − ΔG_k γ) = (1 − β) x_k + β g_k − ΔG_k γ + (1 − β) ΔF_k γ`.
///
/// Supports both:
/// - **Incremental stepping** via [`Self::step`] inside user-driven SCF/DFT, proximal
///   splitting, or coupled multiphysics loops; and
/// - **Turnkey solving** via [`Self::solve`] for any GPU fixed-point map closure.
///
/// Internally maintains an incremental GPU thin QR factorization `ΔF = Q R` (`Q` in
/// `n × m` column-major GPU memory, `R` in `f64` host memory) updated with two-pass
/// Classical Gram–Schmidt (`CGS2`) orthogonalization and Givens QR column deletion when
/// sliding the history window or pruning ill-conditioned columns.
///
/// # Common Use Cases
///
/// - Self-consistent field (SCF) and Kohn–Sham DFT density mixing (Pulay DIIS).
/// - Accelerating proximal gradient, ADMM, and operator-splitting iterations.
/// - Partitioned multiphysics coupling (fluid–structure, thermal–mechanical, neutronics).
///
/// # References
///
/// - D. G. Anderson (1965), *Iterative Procedures for Nonlinear Integral Equations*,
///   Journal of the ACM 12(4), 547–560.
/// - H. F. Walker and P. Ni (2011), *Anderson Acceleration for Fixed-Point Iterations*,
///   SIAM Journal on Numerical Analysis 49(4), 1715–1735.
/// - A. Toth and C. T. Kelley (2015), *Convergence Analysis for Anderson Acceleration*,
///   SIAM Journal on Numerical Analysis 53(2), 805–819.
pub struct AndersonAccelerator<F: Float> {
    n: usize,
    config: AndersonConfig,
    /// Active history column count `0 <= depth <= m`.
    depth: usize,
    /// Total calls to `step` since creation or `reset`.
    step_count: usize,
    /// Whether a previous iterate `x_{k−1}` has been recorded (`true` after the first step).
    has_prev: bool,
    x_prev: DeviceVec<F>,
    f_prev: DeviceVec<F>,
    g_prev: DeviceVec<F>,
    /// Column-major history of `ΔF` (`n × m`, active cols `0..depth`).
    df_hist: DenseMatrix<F>,
    /// Column-major history of `ΔG` (`n × m`, active cols `0..depth`).
    dg_hist: DenseMatrix<F>,
    /// Orthonormal basis `Q` of `ΔF = Q R` (`n × m`, active cols `0..depth`).
    q_df: DenseMatrix<F>,
    /// Scratch matrix (`n × m`) for Givens `Q * U` updates and column shifts.
    mat_scratch: DenseMatrix<F>,
    /// Host `f64` upper-triangular factor `R` stored column-major with leading dimension `m`.
    r_host: Vec<f64>,
    /// Reusable device scratch vectors.
    f_curr: DeviceVec<F>,
    delta_f: DeviceVec<F>,
    delta_g: DeviceVec<F>,
    q_work: DeviceVec<F>,
    /// Small device vector of length `m` for `Qᵀ v` / `γ` transfers.
    small_vec: DeviceVec<F>,
    small_vec2: DeviceVec<F>,
    /// Small device matrix (`m × m`) for Givens orthogonal rotation `U`.
    rot_mat: DenseMatrix<F>,
    /// Best residual norm seen so far (for safeguarding).
    best_res: f64,
    /// Diagnostic counters.
    restarts: usize,
    safeguard_fallbacks: usize,
}

impl<F: Float + CubeElement + num_traits::Float> AndersonAccelerator<F> {
    /// Allocate a GPU-resident Anderson accelerator for fixed-point vectors of dimension `n`.
    ///
    /// Pre-allocates the `n × max(history, 1)` GPU history matrices (`ΔF`, `ΔG`, `Q`, and
    /// scratch workspace) and reusable device vectors so subsequent [`Self::step`] calls
    /// avoid bulk allocations.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `n`: State vector dimension.
    /// - `config`: [`AndersonConfig`] controlling history depth, damping, regularization,
    ///   QR conditioning, safeguarding, and tolerances.
    ///
    /// # Returns
    ///
    /// A freshly initialized [`AndersonAccelerator`] with empty history (`depth == 0`).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config.beta` is not finite or outside
    ///   `(0, 2]`, `config.reg` is not finite or `< 0`, or `config.max_cond` is not finite
    ///   or `< 1`.
    ///
    /// # References
    ///
    /// - H. F. Walker and P. Ni (2011), *Anderson Acceleration for Fixed-Point Iterations*,
    ///   SIAM Journal on Numerical Analysis 49(4), 1715–1735.
    pub fn new(client: &Client, n: usize, config: AndersonConfig) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "new")?;
        config.validate()?;
        let m = config.history.max(1);
        Ok(Self {
            n,
            config,
            depth: 0,
            step_count: 0,
            has_prev: false,
            x_prev: DeviceVec::zeros(client, n),
            f_prev: DeviceVec::zeros(client, n),
            g_prev: DeviceVec::zeros(client, n),
            df_hist: DenseMatrix::zeros(client, n, m),
            dg_hist: DenseMatrix::zeros(client, n, m),
            q_df: DenseMatrix::zeros(client, n, m),
            mat_scratch: DenseMatrix::zeros(client, n, m),
            r_host: vec![0.0; m * m],
            f_curr: DeviceVec::zeros(client, n),
            delta_f: DeviceVec::zeros(client, n),
            delta_g: DeviceVec::zeros(client, n),
            q_work: DeviceVec::zeros(client, n),
            small_vec: DeviceVec::zeros(client, m),
            small_vec2: DeviceVec::zeros(client, m),
            rot_mat: DenseMatrix::zeros(client, m, m),
            best_res: f64::INFINITY,
            restarts: 0,
            safeguard_fallbacks: 0,
        })
    }

    /// Clear accumulated QR history and previous-iterate state (explicit restart).
    ///
    /// Resets the active history depth to `0`, clears the host `R` factor, forgets the
    /// previous `(x, f, g)` snapshot, and resets `best_res` to `+∞` so the next
    /// [`Self::step`] begins with a fresh damped Picard step.
    pub fn reset(&mut self) {
        self.depth = 0;
        self.has_prev = false;
        self.r_host.fill(0.0);
        self.best_res = f64::INFINITY;
    }

    /// Return the current active history depth (`0 ≤ depth ≤ history`).
    #[inline]
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Return the state vector dimension `n` configured at construction.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Perform one GPU Anderson acceleration update given iterate `x` and fixed-point image
    /// `g_x = g(x)`, writing the extrapolated iterate into `x_next`.
    ///
    /// Forms the fixed-point residual `f_k = g(x_k) − x_k` and its 2-norm `‖f_k‖₂` on GPU,
    /// updates the sliding thin QR factorization `ΔF = Q R` via two-pass Classical
    /// Gram–Schmidt (`CGS2`) and Givens column deletion (also pruning oldest columns whenever
    /// `κ(R) > max_cond`), solves the small `k × k` Tikhonov-regularized least-squares
    /// subproblem `min_γ ‖R γ − Qᵀ f_k‖₂² + λ ‖γ‖₂²` in `f64` on host, and assembles
    /// `x_{k+1} = (1 − β) x_k + β g_k − ΔG γ + (1 − β) ΔF γ` on GPU.
    ///
    /// If `restart_interval` triggers or `safeguard_factor` detects excessive residual growth
    /// or an overly large extrapolated step, the history is cleared and a damped Picard step
    /// `(1 − β) x_k + β g_k` is emitted instead.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `x`: Current iterate vector `x_k` of length `n` on GPU.
    /// - `g_x`: Fixed-point evaluation `g(x_k)` of length `n` on GPU.
    /// - `x_next`: Output device vector of length `n` receiving the next iterate `x_{k+1}`.
    ///
    /// # Returns
    ///
    /// The Euclidean 2-norm `‖g(x_k) − x_k‖₂` of the current fixed-point residual (or `0.0`
    /// when `n == 0`).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `x`, `g_x`, or `x_next` does not have
    ///   length `self.dim()`.
    /// - GPU buffer, BLAS, or device-transfer errors propagated from underlying CubeCL ops.
    ///
    /// # References
    ///
    /// - H. F. Walker and P. Ni (2011), *Anderson Acceleration for Fixed-Point Iterations*,
    ///   SIAM Journal on Numerical Analysis 49(4), 1715–1735.
    /// - A. Toth and C. T. Kelley (2015), *Convergence Analysis for Anderson Acceleration*,
    ///   SIAM Journal on Numerical Analysis 53(2), 805–819.
    pub fn step(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        g_x: &DeviceVec<F>,
        x_next: &mut DeviceVec<F>,
    ) -> Result<f64> {
        crate::context::require_float_support::<F>(client, "step")?;
        if x.len() != self.n || g_x.len() != self.n || x_next.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AndersonAccelerator::step",
                expected: self.n,
                actual: x.len(),
            });
        }
        if self.n == 0 {
            return Ok(0.0);
        }

        // f_curr = g(x) - x
        launch_axpby_into(client, g_x, x, &mut self.f_curr, F::new(1.0), F::new(-1.0));
        let res_norm = f_to_f64(nrm2(client, &self.f_curr)?);

        // Periodic restart check.
        if let Some(interval) = self.config.restart_interval
            && interval > 0
            && self.step_count > 0
            && self.step_count.is_multiple_of(interval)
            && self.depth > 0
        {
            self.depth = 0;
            self.r_host.fill(0.0);
            self.restarts += 1;
        }

        // Safeguard check against explosive residual growth.
        if let Some(factor) = self.config.safeguard_factor
            && self.best_res.is_finite()
            && res_norm > factor * self.best_res.max(1e-30)
            && self.depth > 0
        {
            self.depth = 0;
            self.r_host.fill(0.0);
            self.safeguard_fallbacks += 1;
        }
        if res_norm < self.best_res {
            self.best_res = res_norm;
        }

        let m = self.config.history;
        let beta = self.config.beta;

        // First call or m == 0: pure damped Picard step x_next = (1 - beta) x + beta g(x).
        if !self.has_prev || m == 0 {
            launch_axpby_into(
                client,
                x,
                g_x,
                x_next,
                f_from_f64::<F>(1.0 - beta),
                f_from_f64::<F>(beta),
            );
            self.x_prev.copy_from(client, x)?;
            self.f_prev.copy_from(client, &self.f_curr)?;
            self.g_prev.copy_from(client, g_x)?;
            self.has_prev = true;
            self.step_count += 1;
            return Ok(res_norm);
        }

        // Compute delta_f = f_curr - f_prev, delta_g = g_x - g_prev on GPU.
        launch_axpby_into(
            client,
            &self.f_curr,
            &self.f_prev,
            &mut self.delta_f,
            F::new(1.0),
            F::new(-1.0),
        );
        launch_axpby_into(
            client,
            g_x,
            &self.g_prev,
            &mut self.delta_g,
            F::new(1.0),
            F::new(-1.0),
        );

        // Save current state as prev for next call before updating history.
        self.x_prev.copy_from(client, x)?;
        self.f_prev.copy_from(client, &self.f_curr)?;
        self.g_prev.copy_from(client, g_x)?;
        self.step_count += 1;

        // If window is full, delete oldest column (col 0) via Givens QR column deletion.
        if self.depth == m {
            self.delete_oldest_column(client)?;
        }

        // Append (delta_f, delta_g) to history and update incremental thin QR (Q_df, R_host).
        let df_norm = f_to_f64(nrm2(client, &self.delta_f)?);
        if df_norm > 1e-30 && df_norm.is_finite() {
            self.append_column_qr(client)?;
        }

        // Condition-number pruning: drop oldest column while cond(R) > max_cond.
        while self.depth > 1 && self.estimate_r_cond() > self.config.max_cond {
            self.delete_oldest_column(client)?;
        }

        if self.depth == 0 {
            launch_axpby_into(
                client,
                x,
                g_x,
                x_next,
                f_from_f64::<F>(1.0 - beta),
                f_from_f64::<F>(beta),
            );
            return Ok(res_norm);
        }

        let k = self.depth;
        // Project f_curr onto Q_df[:, 0..k]: c = Q^T f_curr (single GPU gemv).
        let q_view = self.q_df.submatrix(0, 0, self.n, k)?;
        let c_host = {
            let mut c_sub = DeviceVec::<F>::zeros(client, k);
            gemv_view(
                client,
                Transpose::Trans,
                F::new(1.0),
                q_view,
                &self.f_curr,
                F::new(0.0),
                &mut c_sub,
            )?;
            let raw = c_sub.to_vec(client)?;
            raw.into_iter().map(f_to_f64).collect::<Vec<f64>>()
        };

        // Solve tiny k x k Tikhonov-regularized least squares min ||R gamma - c||^2 + reg ||gamma||^2.
        let gamma = solve_regularized_upper_tri(
            &self.r_host,
            self.config.history.max(1),
            k,
            &c_host,
            self.config.reg,
        );

        let gamma_dev = DeviceVec::<F>::from_slice(
            client,
            &gamma
                .iter()
                .map(|&v| f_from_f64::<F>(v))
                .collect::<Vec<F>>(),
        );

        // Compute x_next = (1 - beta) x + beta g_x - delta_G * gamma + (1 - beta) * delta_F * gamma.
        launch_axpby_into(
            client,
            x,
            g_x,
            x_next,
            f_from_f64::<F>(1.0 - beta),
            f_from_f64::<F>(beta),
        );
        let dg_view = self.dg_hist.submatrix(0, 0, self.n, k)?;
        gemv_view(
            client,
            Transpose::NoTrans,
            F::new(-1.0),
            dg_view,
            &gamma_dev,
            F::new(1.0),
            x_next,
        )?;
        if (1.0 - beta).abs() > 1e-15 {
            let df_view = self.df_hist.submatrix(0, 0, self.n, k)?;
            gemv_view(
                client,
                Transpose::NoTrans,
                f_from_f64::<F>(1.0 - beta),
                df_view,
                &gamma_dev,
                F::new(1.0),
                x_next,
            )?;
        }

        // Step-size safeguard: if ||x_next - x|| > safeguard_factor * ||f_curr||, fall back.
        if let Some(factor) = self.config.safeguard_factor {
            launch_axpby_into(
                client,
                x_next,
                x,
                &mut self.q_work,
                F::new(1.0),
                F::new(-1.0),
            );
            let step_norm = f_to_f64(nrm2(client, &self.q_work)?);
            if !step_norm.is_finite() || step_norm > factor * (res_norm + 1e-14) {
                launch_axpby_into(
                    client,
                    x,
                    g_x,
                    x_next,
                    f_from_f64::<F>(1.0 - beta),
                    f_from_f64::<F>(beta),
                );
                self.depth = 0;
                self.r_host.fill(0.0);
                self.safeguard_fallbacks += 1;
            }
        }

        Ok(res_norm)
    }

    /// Solve the fixed-point problem `x = g(x)` on GPU using Anderson Acceleration `AA(m)`.
    ///
    /// Resets the accelerator's internal history and counters, then iteratively evaluates
    /// `g_x = g(x)` and advances `x` via [`Self::step`] until either the residual norm
    /// satisfies `‖g(x) − x‖₂ ≤ max(atol, rtol · ‖g(x₀) − x₀‖₂)` (accepting `g(x)` as the
    /// final iterate) or `config.max_iters` evaluations have been performed.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL GPU compute client.
    /// - `g_map`: Fixed-point map closure `(client, x, g_x) -> Result<()>` writing `g(x)`
    ///   into `g_x` on GPU.
    /// - `x`: Initial guess vector of length `self.dim()` on GPU, overwritten in place with
    ///   the converged fixed point (or last iterate if `max_iters` is reached).
    ///
    /// # Returns
    ///
    /// An [`AndersonReport`] summarizing convergence status, fixed-point evaluation count,
    /// initial and final residual 2-norms, restarts, and safeguard fallbacks. When
    /// `self.dim() == 0`, returns immediately with `converged = true` and `iterations = 0`.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != self.dim()`.
    /// - Any error returned by `g_map` or underlying GPU operations.
    ///
    /// # References
    ///
    /// - D. G. Anderson (1965), *Iterative Procedures for Nonlinear Integral Equations*,
    ///   Journal of the ACM 12(4), 547–560.
    /// - H. F. Walker and P. Ni (2011), *Anderson Acceleration for Fixed-Point Iterations*,
    ///   SIAM Journal on Numerical Analysis 49(4), 1715–1735.
    pub fn solve<G>(
        &mut self,
        client: &Client,
        mut g_map: G,
        x: &mut DeviceVec<F>,
    ) -> Result<AndersonReport>
    where
        G: FnMut(&Client, &DeviceVec<F>, &mut DeviceVec<F>) -> Result<()>,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        if x.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AndersonAccelerator::solve",
                expected: self.n,
                actual: x.len(),
            });
        }
        self.reset();
        self.step_count = 0;
        self.restarts = 0;
        self.safeguard_fallbacks = 0;

        if self.n == 0 {
            return Ok(AndersonReport {
                converged: true,
                iterations: 0,
                initial_residual: 0.0,
                final_residual: 0.0,
                restarts: 0,
                safeguard_fallbacks: 0,
            });
        }

        let mut g_x = DeviceVec::<F>::zeros(client, self.n);
        let mut x_next = DeviceVec::<F>::zeros(client, self.n);

        let mut initial_residual = 0.0;
        let mut final_residual = 0.0;
        let mut iterations = 0usize;

        for iter in 0..self.config.max_iters {
            g_map(client, x, &mut g_x)?;
            let res = self.step(client, x, &g_x, &mut x_next)?;
            iterations = iter + 1;
            if iter == 0 {
                initial_residual = res;
            }
            final_residual = res;
            let tol = self.config.atol.max(self.config.rtol * initial_residual);
            if res <= tol {
                // Accept the fixed-point image g(x) as final iterate since ||g(x) - x|| <= tol.
                x.copy_from(client, &g_x)?;
                return Ok(AndersonReport {
                    converged: true,
                    iterations,
                    initial_residual,
                    final_residual,
                    restarts: self.restarts,
                    safeguard_fallbacks: self.safeguard_fallbacks,
                });
            }
            x.copy_from(client, &x_next)?;
        }

        Ok(AndersonReport {
            converged: false,
            iterations,
            initial_residual,
            final_residual,
            restarts: self.restarts,
            safeguard_fallbacks: self.safeguard_fallbacks,
        })
    }

    /// Append `self.delta_f` and `self.delta_g` at column `k = self.depth`, updating `Q_df` and
    /// `R_host` via Classical Gram–Schmidt with reorthogonalization (CGS2) on GPU.
    fn append_column_qr(&mut self, client: &Client) -> Result<()> {
        let k = self.depth;
        let ld_r = self.config.history.max(1);

        // Store raw delta_f, delta_g at column k.
        write_col_scaled(client, &self.delta_f, &mut self.df_hist, k, F::new(1.0));
        write_col_scaled(client, &self.delta_g, &mut self.dg_hist, k, F::new(1.0));

        // Orthogonalize q_work = delta_f against Q_df[:, 0..k] using CGS2.
        self.q_work.copy_from(client, &self.delta_f)?;
        for row in 0..ld_r {
            self.r_host[row + k * ld_r] = 0.0;
        }

        if k > 0 {
            let q_view = self.q_df.submatrix(0, 0, self.n, k)?;
            let mut h1 = DeviceVec::<F>::zeros(client, k);
            let mut h2 = DeviceVec::<F>::zeros(client, k);

            // Pass 1
            gemv_view(
                client,
                Transpose::Trans,
                F::new(1.0),
                q_view,
                &self.q_work,
                F::new(0.0),
                &mut h1,
            )?;
            gemv_view(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                q_view,
                &h1,
                F::new(1.0),
                &mut self.q_work,
            )?;

            // Pass 2 (DGKS reorthogonalization)
            gemv_view(
                client,
                Transpose::Trans,
                F::new(1.0),
                q_view,
                &self.q_work,
                F::new(0.0),
                &mut h2,
            )?;
            gemv_view(
                client,
                Transpose::NoTrans,
                F::new(-1.0),
                q_view,
                &h2,
                F::new(1.0),
                &mut self.q_work,
            )?;

            let h1_host = h1.to_vec(client)?;
            let h2_host = h2.to_vec(client)?;
            for row in 0..k {
                self.r_host[row + k * ld_r] = f_to_f64(h1_host[row]) + f_to_f64(h2_host[row]);
            }
        }

        let r_kk = f_to_f64(nrm2(client, &self.q_work)?);
        if r_kk <= 1e-15 * f_to_f64(nrm2(client, &self.delta_f)?).max(1e-30) || !r_kk.is_finite() {
            // Numerically linearly dependent column: ignore instead of corrupting Q.
            return Ok(());
        }

        self.r_host[k + k * ld_r] = r_kk;
        write_col_scaled(
            client,
            &self.q_work,
            &mut self.q_df,
            k,
            f_from_f64::<F>(1.0 / r_kk),
        );
        self.depth = k + 1;
        Ok(())
    }

    /// Delete the oldest column (column 0) from `df_hist`, `dg_hist`, `q_df`, and `r_host`
    /// using Givens rotations (`qr_delete_col`) to maintain `ΔF = Q R` cleanly.
    fn delete_oldest_column(&mut self, client: &Client) -> Result<()> {
        let k = self.depth;
        if k == 0 {
            return Ok(());
        }
        if k == 1 {
            self.depth = 0;
            self.r_host.fill(0.0);
            return Ok(());
        }

        let ld_r = self.config.history.max(1);
        let new_k = k - 1;

        // Shift columns of df_hist and dg_hist left by 1 on GPU.
        shift_cols_left(client, &mut self.df_hist, &mut self.mat_scratch, k)?;
        shift_cols_left(client, &mut self.dg_hist, &mut self.mat_scratch, k)?;

        // Shift columns of R left by 1 -> upper Hessenberg (k x new_k) in r_sub.
        let mut h = vec![0.0_f64; k * new_k];
        for j in 0..new_k {
            for i in 0..k {
                h[i + j * k] = self.r_host[i + (j + 1) * ld_r];
            }
        }

        // Accumulate orthogonal rotation U (k x k) such that U^T H is upper triangular,
        // so Q_new = (Q * U)[:, 0..new_k].
        let mut u = vec![0.0_f64; k * k];
        for i in 0..k {
            u[i + i * k] = 1.0;
        }

        for j in 0..new_k {
            let a = h[j + j * k];
            let b = h[(j + 1) + j * k];
            if b.abs() == 0.0 {
                continue;
            }
            let r = a.hypot(b);
            let c = a / r;
            let s = b / r;

            // Apply Givens on left to rows (j, j+1) of H for cols j..new_k.
            for col in j..new_k {
                let t0 = h[j + col * k];
                let t1 = h[(j + 1) + col * k];
                h[j + col * k] = c * t0 + s * t1;
                h[(j + 1) + col * k] = -s * t0 + c * t1;
            }
            h[(j + 1) + j * k] = 0.0;

            // Apply Givens on right to columns (j, j+1) of U: U <- U * G^T
            for row in 0..k {
                let u0 = u[row + j * k];
                let u1 = u[row + (j + 1) * k];
                u[row + j * k] = c * u0 + s * u1;
                u[row + (j + 1) * k] = -s * u0 + c * u1;
            }
        }

        // Write updated (new_k x new_k) upper triangular R back to r_host.
        self.r_host.fill(0.0);
        for j in 0..new_k {
            for i in 0..=j {
                self.r_host[i + j * ld_r] = h[i + j * k];
            }
        }

        // Upload U[:, 0..new_k] (k x new_k) to GPU and compute Q_new = Q[:, 0..k] * U[:, 0..new_k].
        let mut u_trunc = Vec::with_capacity(k * new_k);
        for col in 0..new_k {
            for row in 0..k {
                u_trunc.push(f_from_f64::<F>(u[row + col * k]));
            }
        }
        let u_dev = DenseMatrix::<F>::from_col_major(client, k, new_k, &u_trunc)?;

        let q_old_view = self.q_df.submatrix(0, 0, self.n, k)?;
        let mut q_tmp_view = self.mat_scratch.submatrix_mut(0, 0, self.n, new_k)?;
        gemm_view(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            q_old_view,
            u_dev.as_view(),
            F::new(0.0),
            &mut q_tmp_view,
        )?;
        let mut q_dst_view = self.q_df.submatrix_mut(0, 0, self.n, new_k)?;
        q_dst_view.copy_from(client, self.mat_scratch.submatrix(0, 0, self.n, new_k)?)?;

        let _ = (&self.small_vec, &self.small_vec2, &self.rot_mat);
        self.depth = new_k;
        Ok(())
    }

    /// Estimate condition number of the active `k × k` upper-triangular factor `R` via
    /// diagonal ratio + triangular inverse norm bound (fast `O(k²)` on host).
    fn estimate_r_cond(&self) -> f64 {
        let k = self.depth;
        if k <= 1 {
            return 1.0;
        }
        let ld = self.config.history.max(1);
        let mut max_diag = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        for i in 0..k {
            let d = self.r_host[i + i * ld].abs();
            max_diag = max_diag.max(d);
            min_diag = min_diag.min(d);
        }
        if min_diag <= 1e-30 {
            return f64::INFINITY;
        }
        // Compute ||R||_F * ||R^{-1}||_F for a tighter condition estimate than diagonal ratio alone.
        let mut r_frob_sq = 0.0;
        for j in 0..k {
            for i in 0..=j {
                let v = self.r_host[i + j * ld];
                r_frob_sq += v * v;
            }
        }
        let mut rinv_frob_sq = 0.0;
        let mut col = vec![0.0_f64; k];
        for j in 0..k {
            col.fill(0.0);
            col[j] = 1.0;
            for i in (0..=j).rev() {
                let mut s = col[i];
                for (p, &cp) in col.iter().enumerate().take(j + 1).skip(i + 1) {
                    s -= self.r_host[i + p * ld] * cp;
                }
                let diag = self.r_host[i + i * ld];
                if diag.abs() <= 1e-30 {
                    return f64::INFINITY;
                }
                col[i] = s / diag;
                rinv_frob_sq += col[i] * col[i];
            }
        }
        let est = (r_frob_sq * rinv_frob_sq).sqrt() / (k as f64);
        est.max(max_diag / min_diag)
    }
}

/// Solve `min_γ ‖R γ − c‖₂² + λ ‖γ‖₂²` for small `k × k` upper-triangular `R` (stored
/// column-major with leading dimension `ld_r`) using `f64` Householder QR on the stacked
/// `(2k) × k` system `[R; √λ I]`.
fn solve_regularized_upper_tri(
    r_host: &[f64],
    ld_r: usize,
    k: usize,
    c: &[f64],
    reg: f64,
) -> Vec<f64> {
    if k == 0 {
        return Vec::new();
    }
    if reg <= 0.0 {
        // Direct back-substitution on R gamma = c.
        let mut x = c[..k].to_vec();
        for i in (0..k).rev() {
            let mut s = x[i];
            for j in (i + 1)..k {
                s -= r_host[i + j * ld_r] * x[j];
            }
            let diag = r_host[i + i * ld_r];
            x[i] = if diag.abs() > 1e-30 { s / diag } else { 0.0 };
        }
        return x;
    }

    // Scale regularization relative to ||R||_F^2 / k so reg is dimensionless-friendly when small,
    // while honoring user reg directly as sqrt(reg) * I.
    let sqrt_reg = reg.sqrt();
    let m = 2 * k;
    let mut a = vec![0.0_f64; m * k];
    let mut b = vec![0.0_f64; m];
    for j in 0..k {
        for i in 0..=j {
            a[i + j * m] = r_host[i + j * ld_r];
        }
        a[(k + j) + j * m] = sqrt_reg;
        b[j] = c[j];
    }

    // Householder QR on m x k matrix `a` and RHS `b`.
    for col in 0..k {
        let mut norm_sq = 0.0;
        for row in col..m {
            let v = a[row + col * m];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm <= 1e-30 {
            continue;
        }
        let x0 = a[col + col * m];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let alpha = -sign * norm;
        let v0 = x0 - alpha;
        let mut v_norm_sq = v0 * v0;
        for row in (col + 1)..m {
            let v = a[row + col * m];
            v_norm_sq += v * v;
        }
        if v_norm_sq <= 1e-30 {
            continue;
        }
        let tau = 2.0 / v_norm_sq;
        a[col + col * m] = alpha;
        // Apply reflector to remaining columns.
        for j in (col + 1)..k {
            let mut dot_val = v0 * a[col + j * m];
            for row in (col + 1)..m {
                dot_val += a[row + col * m] * a[row + j * m];
            }
            let factor = tau * dot_val;
            a[col + j * m] -= factor * v0;
            for row in (col + 1)..m {
                a[row + j * m] -= factor * a[row + col * m];
            }
        }
        // Apply reflector to RHS b.
        let mut dot_b = v0 * b[col];
        for row in (col + 1)..m {
            dot_b += a[row + col * m] * b[row];
        }
        let factor_b = tau * dot_b;
        b[col] -= factor_b * v0;
        for row in (col + 1)..m {
            b[row] -= factor_b * a[row + col * m];
        }
    }

    // Back-substitute upper triangular k x k system.
    let mut gamma = vec![0.0_f64; k];
    for i in (0..k).rev() {
        let mut s = b[i];
        for j in (i + 1)..k {
            s -= a[i + j * m] * gamma[j];
        }
        let diag = a[i + i * m];
        gamma[i] = if diag.abs() > 1e-30 { s / diag } else { 0.0 };
    }
    gamma
}
