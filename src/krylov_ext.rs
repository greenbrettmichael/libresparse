//! Tier 7 Least-Squares & Flexible Krylov iterative solvers:
//! - [`LsqrSolver`] / [`lsqr_solve`]: Preconditioned Paige–Saunders **LSQR** for damped rectangular
//!   least squares $\min_x \|A x - b\|_2^2 + \|\operatorname{diag}(d) x\|_2^2$ via $M$-preconditioned
//!   Golub–Kahan bidiagonalization (never forms $A^T A$ or squares $\kappa(A)$).
//! - [`LsmrSolver`] / [`lsmr_solve`]: Preconditioned Fong–Saunders **LSMR** minimizing
//!   $\|A^T r - D^2 x\|_{M^{-1}}$ monotonically at every iteration.
//! - [`FgmresSolver`] / [`fgmres_solve`]: Flexible restarted **FGMRES(m)** permitting variable or
//!   nonlinear preconditioners $M_j$ across iterations.
//! - [`FcgSolver`] / [`fcg_solve`]: Notay's truncated Flexible Conjugate Gradient **FCG(m_max)**
//!   for SPD systems with variable preconditioners.
//! - [`IdrsSolver`] / [`idrs_solve`]: Sonneveld–van Gijzen right-preconditioned **IDR(s)** with
//!   Sleijpen–van der Vorst $\omega$-stabilization for general non-symmetric systems.

use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{DotScratch, axpy, dot_into_with_scratch, scal};
use crate::blas2::gemv;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::krylov::GmresConfig;
use crate::pcg::{IterativeConfig, SolveReport};
use crate::traits::{LinearOperator, Preconditioner, RectangularOperator};
use crate::types::{DeviceScalar, DeviceVec, launch_config_1d};

// ============================================================================
// Helper Kernels & Utilities
// ============================================================================

#[inline]
fn f_from_f64<F: Float>(v: f64) -> F {
    F::new(v as f32) + F::new((v - (v as f32) as f64) as f32)
}

#[inline]
fn f_to_f64<F: num_traits::Float>(v: F) -> f64 {
    v.to_f64().unwrap_or(0.0)
}

fn dot_f64_scratch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
    y: &DeviceVec<R, F>,
    out: &mut DeviceScalar<R, F>,
    scratch: &mut DotScratch<R, F>,
) -> Result<f64> {
    dot_into_with_scratch(client, x, y, out, scratch)?;
    Ok(f_to_f64(out.to_host(client)?))
}

#[cube(launch_unchecked)]
fn fill_zero_kernel<F: Float + CubeElement>(dst: &mut Array<F>, n_u32: u32) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let zero = F::new(0.0);
    while i < n {
        dst[i] = zero;
        i += stride;
    }
}

fn zero_vec<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    dst: &mut DeviceVec<R, F>,
) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        fill_zero_kernel::launch_unchecked::<F, R>(client, cc, cd, dst.as_array_arg(), n as u32);
    }
}

/// Elementwise `dst[i] = alpha * src[i]`.
#[cube(launch_unchecked)]
fn scale_copy_1d_kernel<F: Float + CubeElement>(
    src: &Array<F>,
    dst: &mut Array<F>,
    alpha: F,
    n_u32: u32,
) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        dst[i] = alpha * src[i];
        i += stride;
    }
}

/// Elementwise `y[i] = a * x[i] + b * y[i]`.
#[cube(launch_unchecked)]
fn axpby_1d_kernel<F: Float + CubeElement>(
    x: &Array<F>,
    y: &mut Array<F>,
    a: F,
    b: F,
    n_u32: u32,
) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        y[i] = a * x[i] + b * y[i];
        i += stride;
    }
}

/// Elementwise `y[i] = alpha * d[i] * x[i] + beta * y[i]` (diagonal damping operator `D * x`).
#[cube(launch_unchecked)]
fn diag_mul_axpby_kernel<F: Float + CubeElement>(
    d: &Array<F>,
    x: &Array<F>,
    y: &mut Array<F>,
    alpha: F,
    beta: F,
    n_u32: u32,
) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        if beta == F::new(0.0) {
            y[i] = alpha * d[i] * x[i];
        } else {
            y[i] = alpha * d[i] * x[i] + beta * y[i];
        }
        i += stride;
    }
}

/// Copy `src` (`n`) scaled by `scale` into column `col_offset = col * n` of dense matrix `dst`.
#[cube(launch_unchecked)]
fn write_scaled_col_kernel<F: Float + CubeElement>(
    src: &Array<F>,
    dst: &mut Array<F>,
    scale: F,
    col_offset_u32: u32,
    n_u32: u32,
) {
    let n = n_u32 as usize;
    let off = col_offset_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        dst[off + i] = scale * src[i];
        i += stride;
    }
}

/// Copy column `col_offset = col * n` of dense matrix `src` into `dst` (`n`).
#[cube(launch_unchecked)]
fn read_col_kernel<F: Float + CubeElement>(
    src: &Array<F>,
    dst: &mut Array<F>,
    col_offset_u32: u32,
    n_u32: u32,
) {
    let n = n_u32 as usize;
    let off = col_offset_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        dst[i] = src[off + i];
        i += stride;
    }
}

/// In-place `y[i] = x[i] + alpha * y[i]`.
fn xpby<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    x: &DeviceVec<R, F>,
    beta: F,
    y: &mut DeviceVec<R, F>,
) {
    let n = y.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        axpby_1d_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            x.as_array_arg(),
            y.as_array_arg(),
            F::new(1.0),
            beta,
            n as u32,
        );
    }
}

fn scale_copy<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DeviceVec<R, F>,
    alpha: F,
    dst: &mut DeviceVec<R, F>,
) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        scale_copy_1d_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            dst.as_array_arg(),
            alpha,
            n as u32,
        );
    }
}

fn diag_mul_axpby<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    d: &DeviceVec<R, F>,
    x: &DeviceVec<R, F>,
    alpha: F,
    beta: F,
    y: &mut DeviceVec<R, F>,
) {
    let n = y.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        diag_mul_axpby_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            d.as_array_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            alpha,
            beta,
            n as u32,
        );
    }
}

// ============================================================================
// 1. Preconditioned LSQR (Paige & Saunders, 1982)
// ============================================================================

/// Workspace-reusable preconditioned **LSQR** solver for rectangular / damped least-squares
/// problems $\min_x \|A x - b\|_2^2 + \|\operatorname{diag}(d) x\|_2^2$.
///
/// Uses $M$-preconditioned Golub–Kahan bidiagonalization (requiring an SPD preconditioner `M` or
/// [`IdentityPreconditioner`](crate::IdentityPreconditioner)), never forms $A^T A$, and avoids
/// squaring the condition number $\kappa(A)$.
pub struct LsqrSolver<R: Runtime, F: Float> {
    nrows: usize,
    ncols: usize,
    scratch_m: DotScratch<R, F>,
    scratch_n: DotScratch<R, F>,
    scalar_tmp: DeviceScalar<R, F>,
    u: DeviceVec<R, F>,       // m
    u_d: DeviceVec<R, F>,     // n (for optional diagonal damping D)
    au: DeviceVec<R, F>,      // m scratch
    v: DeviceVec<R, F>,       // n
    v_tilde: DeviceVec<R, F>, // n (= M^{-1} v)
    g: DeviceVec<R, F>,       // n scratch
    z: DeviceVec<R, F>,       // n scratch
    w: DeviceVec<R, F>,       // n search direction
}

impl<R: Runtime, F: Float + CubeElement> LsqrSolver<R, F> {
    /// Pre-allocate an LSQR workspace for `m x n` rectangular operators.
    pub fn new(client: &ComputeClient<R>, nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            scratch_m: DotScratch::<R, F>::new(client, nrows.max(1)),
            scratch_n: DotScratch::<R, F>::new(client, ncols.max(1)),
            scalar_tmp: DeviceScalar::<R, F>::zero(client),
            u: DeviceVec::uninit(client, nrows),
            u_d: DeviceVec::uninit(client, ncols),
            au: DeviceVec::uninit(client, nrows),
            v: DeviceVec::uninit(client, ncols),
            v_tilde: DeviceVec::uninit(client, ncols),
            g: DeviceVec::uninit(client, ncols),
            z: DeviceVec::uninit(client, ncols),
            w: DeviceVec::uninit(client, ncols),
        }
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LsqrSolver<R, F> {
    /// Solve $\min_x \|A x - b\|_2^2 + \|\operatorname{diag}(d) x\|_2^2$ (when `diag_damp` is
    /// `Some(d)`) or $\min_x \|A x - b\|_2^2$ (when `diag_damp` is `None`).
    ///
    /// Converges when **either** the augmented residual $\|r\|_2 \le \max(\text{atol}, \text{rtol}
    /// \|b\|_2)$ (consistent systems) **or** the normal-equation gradient
    /// $\|A^T r - D^2 x\|_2 \le \max(\text{atol}, \text{rtol} \|A^T b\|_2)$ (inconsistent
    /// least-squares systems).
    #[allow(clippy::too_many_arguments)]
    pub fn solve<A, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &A,
        precond: &P,
        diag_damp: Option<&DeviceVec<R, F>>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        A: RectangularOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
        config.validate()?;
        let m = self.nrows;
        let n = self.ncols;
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("LsqrSolver::solve"));
        }
        if op.nrows() != m || op.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsqrSolver::solve operator dims",
                expected: m,
                actual: op.nrows(),
            });
        }
        if b.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsqrSolver::solve b length",
                expected: m,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsqrSolver::solve x length",
                expected: n,
                actual: x.len(),
            });
        }
        if let Some(d) = diag_damp
            && d.len() != n
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsqrSolver::solve diag_damp length",
                expected: n,
                actual: d.len(),
            });
        }

        let b_norm =
            dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch_m)?.sqrt();
        op.apply_transpose(client, b, &mut self.g)?;
        let atb_norm = dot_f64_scratch(
            client,
            &self.g,
            &self.g,
            &mut self.scalar_tmp,
            &mut self.scratch_n,
        )?
        .sqrt();
        let tol_r = config.atol.max(config.rtol * b_norm);
        let tol_n = config.atol.max(config.rtol * atb_norm);

        // Initial augmented residual: u = b - A x_0, u_d = -D x_0.
        op.apply(client, x, &mut self.au)?;
        self.u.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.au, &mut self.u)?;

        let mut beta_sq = dot_f64_scratch(
            client,
            &self.u,
            &self.u,
            &mut self.scalar_tmp,
            &mut self.scratch_m,
        )?;
        if let Some(d) = diag_damp {
            diag_mul_axpby(client, d, x, F::new(-1.0), F::new(0.0), &mut self.u_d);
            beta_sq += dot_f64_scratch(
                client,
                &self.u_d,
                &self.u_d,
                &mut self.scalar_tmp,
                &mut self.scratch_n,
            )?;
        }
        let beta1 = beta_sq.sqrt();

        // Check initial normal residual as well.
        op.apply_transpose(client, &self.u, &mut self.g)?;
        if let Some(d) = diag_damp {
            diag_mul_axpby(client, d, &self.u_d, F::new(1.0), F::new(1.0), &mut self.g);
        }
        let init_grad = dot_f64_scratch(
            client,
            &self.g,
            &self.g,
            &mut self.scalar_tmp,
            &mut self.scratch_n,
        )?
        .sqrt();

        if beta1 <= tol_r || init_grad <= tol_n {
            let rel = if atb_norm > 0.0 {
                init_grad / atb_norm
            } else {
                init_grad
            };
            return Ok(SolveReport {
                converged: true,
                iterations: 0,
                residual_norm: init_grad,
                initial_residual_norm: init_grad,
                relative_residual: rel,
            });
        }

        // Normalize u_1 = r_0 / beta_1.
        let inv_beta1 = f_from_f64::<F>(1.0 / beta1);
        scal(client, inv_beta1, &mut self.u)?;
        if diag_damp.is_some() {
            scal(client, inv_beta1, &mut self.u_d)?;
        }
        // g currently holds A^T r_0 + D r_{d,0} -> scale by 1/beta_1 to get A^T u_1 + D u_{d,1}.
        scal(client, inv_beta1, &mut self.g)?;

        precond.apply(client, &self.g, &mut self.z)?;
        let alpha1_sq = dot_f64_scratch(
            client,
            &self.g,
            &self.z,
            &mut self.scalar_tmp,
            &mut self.scratch_n,
        )?;
        if !alpha1_sq.is_finite() || alpha1_sq < 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!("LSQR preconditioner is not SPD (<g, M^-1 g> = {alpha1_sq:e})"),
            });
        }
        let mut alpha = alpha1_sq.sqrt();
        if alpha == 0.0 {
            let rel = if atb_norm > 0.0 {
                init_grad / atb_norm
            } else {
                init_grad
            };
            return Ok(SolveReport {
                converged: init_grad <= tol_n,
                iterations: 0,
                residual_norm: init_grad,
                initial_residual_norm: init_grad,
                relative_residual: rel,
            });
        }

        let inv_a1 = f_from_f64::<F>(1.0 / alpha);
        scale_copy(client, &self.g, inv_a1, &mut self.v);
        scale_copy(client, &self.z, inv_a1, &mut self.v_tilde);
        self.w.copy_from(client, &self.v_tilde)?;

        let mut phibar = beta1;
        let mut rhobar = alpha;
        let mut last_grad = init_grad;

        for iter in 1..=config.max_iters {
            // 1. u <- A v_tilde - alpha * u  (and u_d <- D v_tilde - alpha * u_d).
            op.apply(client, &self.v_tilde, &mut self.au)?;
            xpby(client, &self.au, f_from_f64::<F>(-alpha), &mut self.u);
            let mut b_sq = dot_f64_scratch(
                client,
                &self.u,
                &self.u,
                &mut self.scalar_tmp,
                &mut self.scratch_m,
            )?;
            if let Some(d) = diag_damp {
                diag_mul_axpby(
                    client,
                    d,
                    &self.v_tilde,
                    F::new(1.0),
                    f_from_f64::<F>(-alpha),
                    &mut self.u_d,
                );
                b_sq += dot_f64_scratch(
                    client,
                    &self.u_d,
                    &self.u_d,
                    &mut self.scalar_tmp,
                    &mut self.scratch_n,
                )?;
            }
            let beta = b_sq.sqrt();
            if beta > 0.0 {
                let inv_b = f_from_f64::<F>(1.0 / beta);
                scal(client, inv_b, &mut self.u)?;
                if diag_damp.is_some() {
                    scal(client, inv_b, &mut self.u_d)?;
                }
            }

            // 2. g <- A^T u + D u_d - beta * v; z = M^{-1} g; alpha = sqrt(<g, z>).
            op.apply_transpose(client, &self.u, &mut self.g)?;
            if let Some(d) = diag_damp {
                diag_mul_axpby(client, d, &self.u_d, F::new(1.0), F::new(1.0), &mut self.g);
            }
            axpy(client, f_from_f64::<F>(-beta), &self.v, &mut self.g)?;
            precond.apply(client, &self.g, &mut self.z)?;
            let a_sq = dot_f64_scratch(
                client,
                &self.g,
                &self.z,
                &mut self.scalar_tmp,
                &mut self.scratch_n,
            )?;
            if !a_sq.is_finite() || a_sq < 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("LSQR preconditioner breakdown (<g, M^-1 g> = {a_sq:e})"),
                });
            }
            alpha = a_sq.sqrt();
            if alpha > 0.0 {
                let inv_a = f_from_f64::<F>(1.0 / alpha);
                scale_copy(client, &self.g, inv_a, &mut self.v);
                scale_copy(client, &self.z, inv_a, &mut self.v_tilde);
            }

            // 3. Givens plane rotation.
            let rho = rhobar.hypot(beta);
            if rho == 0.0 {
                break;
            }
            let cs = rhobar / rho;
            let sn = beta / rho;
            let theta = sn * alpha;
            rhobar = -cs * alpha;
            let phi = cs * phibar;
            phibar *= sn;

            // 4. Update x and w.
            axpy(client, f_from_f64::<F>(phi / rho), &self.w, x)?;
            xpby(client, &self.v_tilde, f_from_f64::<F>(-theta / rho), &mut self.w);

            let est_r = phibar.abs();
            let est_n = (phibar * alpha * cs).abs();
            last_grad = est_n;

            let check_due =
                iter % config.check_interval == 0 || est_r <= tol_r || est_n <= tol_n || alpha == 0.0 || beta == 0.0;
            if check_due && (est_r <= tol_r || est_n <= tol_n || alpha == 0.0 || beta == 0.0) {
                // Verify exact true residual and normal residual on GPU.
                op.apply(client, x, &mut self.au)?;
                let mut r_sq = 0.0f64;
                // au <- b - A x
                xpby(client, b, F::new(-1.0), &mut self.au);
                r_sq += dot_f64_scratch(
                    client,
                    &self.au,
                    &self.au,
                    &mut self.scalar_tmp,
                    &mut self.scratch_m,
                )?;
                op.apply_transpose(client, &self.au, &mut self.g)?;
                if let Some(d) = diag_damp {
                    // z = -D x, g += D * (-D x) = -D^2 x
                    diag_mul_axpby(client, d, x, F::new(-1.0), F::new(0.0), &mut self.z);
                    r_sq += dot_f64_scratch(
                        client,
                        &self.z,
                        &self.z,
                        &mut self.scalar_tmp,
                        &mut self.scratch_n,
                    )?;
                    diag_mul_axpby(client, d, &self.z, F::new(1.0), F::new(1.0), &mut self.g);
                }
                let true_r = r_sq.sqrt();
                let true_n = dot_f64_scratch(
                    client,
                    &self.g,
                    &self.g,
                    &mut self.scalar_tmp,
                    &mut self.scratch_n,
                )?
                .sqrt();
                last_grad = true_n;
                if true_r <= tol_r || true_n <= tol_n || alpha == 0.0 || beta == 0.0 {
                    let converged = true_r <= tol_r || true_n <= tol_n;
                    let rel = if atb_norm > 0.0 {
                        true_n / atb_norm
                    } else {
                        true_n
                    };
                    return Ok(SolveReport {
                        converged,
                        iterations: iter,
                        residual_norm: true_n,
                        initial_residual_norm: init_grad,
                        relative_residual: rel,
                    });
                }
            }
        }

        let rel = if atb_norm > 0.0 {
            last_grad / atb_norm
        } else {
            last_grad
        };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: last_grad,
            initial_residual_norm: init_grad,
            relative_residual: rel,
        })
    }
}

/// Convenience wrapper allocating a temporary [`LsqrSolver`] workspace and solving
/// $\min_x \|A x - b\|_2^2 + \|\operatorname{diag}(d) x\|_2^2$ via preconditioned **LSQR**.
#[allow(clippy::too_many_arguments)]
pub fn lsqr_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    diag_damp: Option<&DeviceVec<R, F>>,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: RectangularOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
    let mut solver = LsqrSolver::<R, F>::new(client, op.nrows(), op.ncols());
    solver.solve(client, op, precond, diag_damp, b, x, config)
}

// ============================================================================
// 2. Preconditioned LSMR (Fong & Saunders, 2011)
// ============================================================================

/// Workspace-reusable preconditioned **LSMR** solver (Fong & Saunders, 2011) for damped
/// rectangular least-squares problems $\min_x \|A x - b\|_2^2 + \|\operatorname{diag}(d) x\|_2^2$.
///
/// Minimizes the normal-equation residual $\|A^T r - D^2 x\|_{M^{-1}}$ monotonically at every
/// iteration and typically terminates sooner and more smoothly than LSQR on inconsistent systems.
pub struct LsmrSolver<R: Runtime, F: Float> {
    nrows: usize,
    ncols: usize,
    scratch_m: DotScratch<R, F>,
    scratch_n: DotScratch<R, F>,
    scalar_tmp: DeviceScalar<R, F>,
    u: DeviceVec<R, F>,
    u_d: DeviceVec<R, F>,
    au: DeviceVec<R, F>,
    v: DeviceVec<R, F>,
    v_tilde: DeviceVec<R, F>,
    g: DeviceVec<R, F>,
    z: DeviceVec<R, F>,
    h: DeviceVec<R, F>,
    hbar: DeviceVec<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> LsmrSolver<R, F> {
    /// Pre-allocate an LSMR workspace for `m x n` rectangular operators.
    pub fn new(client: &ComputeClient<R>, nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            scratch_m: DotScratch::<R, F>::new(client, nrows.max(1)),
            scratch_n: DotScratch::<R, F>::new(client, ncols.max(1)),
            scalar_tmp: DeviceScalar::<R, F>::zero(client),
            u: DeviceVec::uninit(client, nrows),
            u_d: DeviceVec::uninit(client, ncols),
            au: DeviceVec::uninit(client, nrows),
            v: DeviceVec::uninit(client, ncols),
            v_tilde: DeviceVec::uninit(client, ncols),
            g: DeviceVec::uninit(client, ncols),
            z: DeviceVec::uninit(client, ncols),
            h: DeviceVec::uninit(client, ncols),
            hbar: DeviceVec::uninit(client, ncols),
        }
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LsmrSolver<R, F> {
    /// Solve $\min_x \|A x - b\|_2^2 + \|\operatorname{diag}(d) x\|_2^2$ via preconditioned LSMR.
    #[allow(clippy::too_many_arguments)]
    pub fn solve<A, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &A,
        precond: &P,
        diag_damp: Option<&DeviceVec<R, F>>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        A: RectangularOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
        config.validate()?;
        let m = self.nrows;
        let n = self.ncols;
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("LsmrSolver::solve"));
        }
        if op.nrows() != m || op.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsmrSolver::solve operator dims",
                expected: m,
                actual: op.nrows(),
            });
        }
        if b.len() != m || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsmrSolver::solve vector lengths",
                expected: if b.len() != m { m } else { n },
                actual: if b.len() != m { b.len() } else { x.len() },
            });
        }
        if let Some(d) = diag_damp
            && d.len() != n
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsmrSolver::solve diag_damp length",
                expected: n,
                actual: d.len(),
            });
        }

        let b_norm =
            dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch_m)?.sqrt();
        op.apply_transpose(client, b, &mut self.g)?;
        let atb_norm = dot_f64_scratch(
            client,
            &self.g,
            &self.g,
            &mut self.scalar_tmp,
            &mut self.scratch_n,
        )?
        .sqrt();
        let tol_r = config.atol.max(config.rtol * b_norm);
        let tol_n = config.atol.max(config.rtol * atb_norm);

        // Initial augmented residual.
        op.apply(client, x, &mut self.au)?;
        self.u.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.au, &mut self.u)?;

        let mut beta_sq = dot_f64_scratch(
            client,
            &self.u,
            &self.u,
            &mut self.scalar_tmp,
            &mut self.scratch_m,
        )?;
        if let Some(d) = diag_damp {
            diag_mul_axpby(client, d, x, F::new(-1.0), F::new(0.0), &mut self.u_d);
            beta_sq += dot_f64_scratch(
                client,
                &self.u_d,
                &self.u_d,
                &mut self.scalar_tmp,
                &mut self.scratch_n,
            )?;
        }
        let beta1 = beta_sq.sqrt();

        op.apply_transpose(client, &self.u, &mut self.g)?;
        if let Some(d) = diag_damp {
            diag_mul_axpby(client, d, &self.u_d, F::new(1.0), F::new(1.0), &mut self.g);
        }
        let init_grad = dot_f64_scratch(
            client,
            &self.g,
            &self.g,
            &mut self.scalar_tmp,
            &mut self.scratch_n,
        )?
        .sqrt();

        if beta1 <= tol_r || init_grad <= tol_n {
            let rel = if atb_norm > 0.0 {
                init_grad / atb_norm
            } else {
                init_grad
            };
            return Ok(SolveReport {
                converged: true,
                iterations: 0,
                residual_norm: init_grad,
                initial_residual_norm: init_grad,
                relative_residual: rel,
            });
        }

        let inv_beta1 = f_from_f64::<F>(1.0 / beta1);
        scal(client, inv_beta1, &mut self.u)?;
        if diag_damp.is_some() {
            scal(client, inv_beta1, &mut self.u_d)?;
        }
        scal(client, inv_beta1, &mut self.g)?;

        precond.apply(client, &self.g, &mut self.z)?;
        let alpha1_sq = dot_f64_scratch(
            client,
            &self.g,
            &self.z,
            &mut self.scalar_tmp,
            &mut self.scratch_n,
        )?;
        if !alpha1_sq.is_finite() || alpha1_sq < 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!("LSMR preconditioner is not SPD (<g, M^-1 g> = {alpha1_sq:e})"),
            });
        }
        let mut alpha = alpha1_sq.sqrt();
        if alpha == 0.0 {
            let rel = if atb_norm > 0.0 {
                init_grad / atb_norm
            } else {
                init_grad
            };
            return Ok(SolveReport {
                converged: init_grad <= tol_n,
                iterations: 0,
                residual_norm: init_grad,
                initial_residual_norm: init_grad,
                relative_residual: rel,
            });
        }

        let inv_a1 = f_from_f64::<F>(1.0 / alpha);
        scale_copy(client, &self.g, inv_a1, &mut self.v);
        scale_copy(client, &self.z, inv_a1, &mut self.v_tilde);
        self.h.copy_from(client, &self.v_tilde)?;
        zero_vec(client, &mut self.hbar);

        let mut alphabar = alpha;
        let mut zetabar = alpha * beta1;
        let mut rho = 1.0f64;
        let mut rhobar = 1.0f64;
        let mut cbar = 1.0f64;
        let mut sbar = 0.0f64;
        let mut last_grad = init_grad;

        for iter in 1..=config.max_iters {
            // 1. Bidiagonalization step.
            op.apply(client, &self.v_tilde, &mut self.au)?;
            xpby(client, &self.au, f_from_f64::<F>(-alpha), &mut self.u);
            let mut b_sq = dot_f64_scratch(
                client,
                &self.u,
                &self.u,
                &mut self.scalar_tmp,
                &mut self.scratch_m,
            )?;
            if let Some(d) = diag_damp {
                diag_mul_axpby(
                    client,
                    d,
                    &self.v_tilde,
                    F::new(1.0),
                    f_from_f64::<F>(-alpha),
                    &mut self.u_d,
                );
                b_sq += dot_f64_scratch(
                    client,
                    &self.u_d,
                    &self.u_d,
                    &mut self.scalar_tmp,
                    &mut self.scratch_n,
                )?;
            }
            let beta = b_sq.sqrt();
            if beta > 0.0 {
                let inv_b = f_from_f64::<F>(1.0 / beta);
                scal(client, inv_b, &mut self.u)?;
                if diag_damp.is_some() {
                    scal(client, inv_b, &mut self.u_d)?;
                }
            }

            op.apply_transpose(client, &self.u, &mut self.g)?;
            if let Some(d) = diag_damp {
                diag_mul_axpby(client, d, &self.u_d, F::new(1.0), F::new(1.0), &mut self.g);
            }
            axpy(client, f_from_f64::<F>(-beta), &self.v, &mut self.g)?;
            precond.apply(client, &self.g, &mut self.z)?;
            let a_sq = dot_f64_scratch(
                client,
                &self.g,
                &self.z,
                &mut self.scalar_tmp,
                &mut self.scratch_n,
            )?;
            if !a_sq.is_finite() || a_sq < 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("LSMR preconditioner breakdown (<g, M^-1 g> = {a_sq:e})"),
                });
            }
            alpha = a_sq.sqrt();
            if alpha > 0.0 {
                let inv_a = f_from_f64::<F>(1.0 / alpha);
                scale_copy(client, &self.g, inv_a, &mut self.v);
                scale_copy(client, &self.z, inv_a, &mut self.v_tilde);
            }

            // 2. First plane rotation P_k (QR of B_k).
            let rho_old = rho;
            rho = alphabar.hypot(beta);
            if rho == 0.0 {
                break;
            }
            let c = alphabar / rho;
            let s = beta / rho;
            let theta_new = s * alpha;
            alphabar = c * alpha;

            // 3. Second plane rotation Pbar_k (QR of R_k^T).
            let rhobar_old = rhobar;
            let thetabar = sbar * rho;
            let rhobar_tmp = cbar * rho;
            rhobar = rhobar_tmp.hypot(theta_new);
            if rhobar == 0.0 {
                break;
            }
            cbar = rhobar_tmp / rhobar;
            sbar = theta_new / rhobar;
            let zeta = cbar * zetabar;
            zetabar *= -sbar;

            // 4. Update hbar, x, h.
            let hbar_coeff = -(thetabar * rho) / (rho_old * rhobar_old);
            xpby(client, &self.h, f_from_f64::<F>(hbar_coeff), &mut self.hbar);
            axpy(client, f_from_f64::<F>(zeta / (rho * rhobar)), &self.hbar, x)?;
            xpby(
                client,
                &self.v_tilde,
                f_from_f64::<F>(-theta_new / rho),
                &mut self.h,
            );

            let est_n = zetabar.abs();
            last_grad = est_n;

            if est_n <= tol_n || alpha == 0.0 || beta == 0.0 {
                op.apply(client, x, &mut self.au)?;
                xpby(client, b, F::new(-1.0), &mut self.au);
                let mut r_sq = dot_f64_scratch(
                    client,
                    &self.au,
                    &self.au,
                    &mut self.scalar_tmp,
                    &mut self.scratch_m,
                )?;
                op.apply_transpose(client, &self.au, &mut self.g)?;
                if let Some(d) = diag_damp {
                    diag_mul_axpby(client, d, x, F::new(-1.0), F::new(0.0), &mut self.z);
                    r_sq += dot_f64_scratch(
                        client,
                        &self.z,
                        &self.z,
                        &mut self.scalar_tmp,
                        &mut self.scratch_n,
                    )?;
                    diag_mul_axpby(client, d, &self.z, F::new(1.0), F::new(1.0), &mut self.g);
                }
                let true_r = r_sq.sqrt();
                let true_n = dot_f64_scratch(
                    client,
                    &self.g,
                    &self.g,
                    &mut self.scalar_tmp,
                    &mut self.scratch_n,
                )?
                .sqrt();
                last_grad = true_n;
                if true_r <= tol_r || true_n <= tol_n || alpha == 0.0 || beta == 0.0 {
                    let converged = true_r <= tol_r || true_n <= tol_n;
                    let rel = if atb_norm > 0.0 {
                        true_n / atb_norm
                    } else {
                        true_n
                    };
                    return Ok(SolveReport {
                        converged,
                        iterations: iter,
                        residual_norm: true_n,
                        initial_residual_norm: init_grad,
                        relative_residual: rel,
                    });
                }
            }
        }

        let rel = if atb_norm > 0.0 {
            last_grad / atb_norm
        } else {
            last_grad
        };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: last_grad,
            initial_residual_norm: init_grad,
            relative_residual: rel,
        })
    }
}

/// Convenience wrapper allocating a temporary [`LsmrSolver`] workspace and solving
/// $\min_x \|A x - b\|_2^2 + \|\operatorname{diag}(d) x\|_2^2$ via preconditioned **LSMR**.
#[allow(clippy::too_many_arguments)]
pub fn lsmr_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    diag_damp: Option<&DeviceVec<R, F>>,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: RectangularOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
    let mut solver = LsmrSolver::<R, F>::new(client, op.nrows(), op.ncols());
    solver.solve(client, op, precond, diag_damp, b, x, config)
}

// ============================================================================
// 3. Flexible Restarted GMRES — FGMRES(m) (Saad, 1993)
// ============================================================================

/// Workspace-reusable **Flexible GMRES(m)** (`FGMRES`, Saad 1993) solver.
///
/// Unlike [`GmresSolver`](crate::GmresSolver), `FgmresSolver` stores both the Arnoldi basis `V`
/// (`n × (m + 1)`) and the preconditioned search directions `Z` (`n × m`, where $z_j = M_j^{-1} v_j$),
/// enabling variable, inner-iterative, or nonlinear preconditioners across iterations.
pub struct FgmresSolver<R: Runtime, F: Float> {
    dim: usize,
    max_restart: usize,
    scratch: DotScratch<R, F>,
    scalar_tmp: DeviceScalar<R, F>,
    v_basis: DenseMatrix<R, F>,
    z_basis: DenseMatrix<R, F>,
    r: DeviceVec<R, F>,
    w: DeviceVec<R, F>,
    z: DeviceVec<R, F>,
    h_handle: Handle,
    dh_handle: Handle,
    h_mat: Vec<f64>,
    cs: Vec<f64>,
    sn: Vec<f64>,
    g: Vec<f64>,
    y_host: Vec<f64>,
    y_f: Vec<F>,
}

impl<R: Runtime, F: Float + CubeElement> FgmresSolver<R, F> {
    /// Allocate a reusable FGMRES workspace for `n x n` linear systems up to restart `max_restart`.
    pub fn new(client: &ComputeClient<R>, n: usize, max_restart: usize) -> Self {
        let cap = max_restart.max(1);
        Self {
            dim: n,
            max_restart: cap,
            scratch: DotScratch::<R, F>::new(client, n.max(1)),
            scalar_tmp: DeviceScalar::<R, F>::zero(client),
            v_basis: DenseMatrix::uninit(client, n, cap + 1),
            z_basis: DenseMatrix::uninit(client, n, cap),
            r: DeviceVec::uninit(client, n),
            w: DeviceVec::uninit(client, n),
            z: DeviceVec::uninit(client, n),
            h_handle: client.empty((cap + 1) * size_of::<F>()),
            dh_handle: client.empty((cap + 1) * size_of::<F>()),
            h_mat: vec![0.0f64; (cap + 1) * cap],
            cs: vec![0.0f64; cap],
            sn: vec![0.0f64; cap],
            g: vec![0.0f64; cap + 1],
            y_host: vec![0.0f64; cap],
            y_f: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn max_restart(&self) -> usize {
        self.max_restart
    }

    fn ensure_restart_capacity(&mut self, client: &ComputeClient<R>, m: usize) {
        if m <= self.max_restart {
            return;
        }
        self.max_restart = m;
        self.v_basis = DenseMatrix::uninit(client, self.dim, m + 1);
        self.z_basis = DenseMatrix::uninit(client, self.dim, m);
        self.h_handle = client.empty((m + 1) * size_of::<F>());
        self.dh_handle = client.empty((m + 1) * size_of::<F>());
        self.h_mat.resize((m + 1) * m, 0.0);
        self.cs.resize(m, 0.0);
        self.sn.resize(m, 0.0);
        self.g.resize(m + 1, 0.0);
        self.y_host.resize(m, 0.0);
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> FgmresSolver<R, F> {
    /// Solve `A x = b` with a possibly variable preconditioner `precond` using Flexible GMRES(m).
    pub fn solve<A, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &A,
        precond: &P,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &GmresConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
        if config.max_iters == 0 || config.restart == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "GmresConfig::max_iters and restart must be >= 1".into(),
            ));
        }
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("FgmresSolver::solve"));
        }
        if op.nrows() != n || b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "FgmresSolver::solve dims",
                expected: n,
                actual: if op.nrows() != n {
                    op.nrows()
                } else if b.len() != n {
                    b.len()
                } else {
                    x.len()
                },
            });
        }

        let m = config.restart.min(n).min(config.max_iters);
        self.ensure_restart_capacity(client, m);

        let b_norm =
            dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);
        let (cc_n, cd_n) = launch_config_1d(n);

        let mut total_iters = 0usize;
        let mut last_resid;
        let mut initial_r_norm: Option<f64> = None;

        loop {
            op.apply(client, x, &mut self.w)?;
            self.r.copy_from(client, b)?;
            axpy(client, F::new(-1.0), &self.w, &mut self.r)?;

            let beta = dot_f64_scratch(
                client,
                &self.r,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
            let init_r = *initial_r_norm.get_or_insert(beta);
            last_resid = beta;
            if beta <= tol {
                let rel = if b_norm > 0.0 { beta / b_norm } else { beta };
                return Ok(SolveReport {
                    converged: true,
                    iterations: total_iters,
                    residual_norm: beta,
                    initial_residual_norm: init_r,
                    relative_residual: rel,
                });
            }
            if total_iters >= config.max_iters {
                break;
            }

            // V[:, 0] = r / beta
            unsafe {
                write_scaled_col_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.r.as_array_arg(),
                    self.v_basis.as_array_arg(),
                    f_from_f64::<F>(1.0 / beta),
                    0u32,
                    n as u32,
                );
            }

            self.h_mat[..(m + 1) * m].fill(0.0);
            self.g[..(m + 1)].fill(0.0);
            self.g[0] = beta;

            let mut k_done = 0usize;
            let mut converged_in_cycle = false;

            for j in 0..m {
                if total_iters >= config.max_iters {
                    break;
                }
                total_iters += 1;
                k_done = j + 1;

                // r <- V[:, j]; z = M_j^{-1} r; Z[:, j] = z; w = A z.
                unsafe {
                    read_col_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.v_basis.as_array_arg(),
                        self.r.as_array_arg(),
                        (j * n) as u32,
                        n as u32,
                    );
                }
                precond.apply(client, &self.r, &mut self.z)?;
                unsafe {
                    write_scaled_col_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.z.as_array_arg(),
                        self.z_basis.as_array_arg(),
                        F::new(1.0),
                        (j * n) as u32,
                        n as u32,
                    );
                }
                op.apply(client, &self.z, &mut self.w)?;

                // BLAS-2 CGS / CGS2 orthogonalization against V[:, 0..=j].
                let v_sub = self.v_basis.prefix_cols_view(j + 1);
                let mut h_col = DeviceVec::<R, F>::from_handle(self.h_handle.clone(), j + 1);
                gemv(
                    client,
                    Transpose::Trans,
                    F::new(1.0),
                    &v_sub,
                    &self.w,
                    F::new(0.0),
                    &mut h_col,
                )?;
                gemv(
                    client,
                    Transpose::NoTrans,
                    F::new(-1.0),
                    &v_sub,
                    &h_col,
                    F::new(1.0),
                    &mut self.w,
                )?;
                if config.reorthogonalize {
                    let mut dh_col = DeviceVec::<R, F>::from_handle(self.dh_handle.clone(), j + 1);
                    gemv(
                        client,
                        Transpose::Trans,
                        F::new(1.0),
                        &v_sub,
                        &self.w,
                        F::new(0.0),
                        &mut dh_col,
                    )?;
                    gemv(
                        client,
                        Transpose::NoTrans,
                        F::new(-1.0),
                        &v_sub,
                        &dh_col,
                        F::new(1.0),
                        &mut self.w,
                    )?;
                    axpy(client, F::new(1.0), &dh_col, &mut h_col)?;
                }

                let h_host = h_col.to_vec(client)?;
                for (i, &val) in h_host.iter().enumerate() {
                    self.h_mat[i + j * (m + 1)] = f_to_f64(val);
                }
                let w_norm = dot_f64_scratch(
                    client,
                    &self.w,
                    &self.w,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt();
                self.h_mat[(j + 1) + j * (m + 1)] = w_norm;

                if w_norm > 0.0 {
                    unsafe {
                        write_scaled_col_kernel::launch_unchecked::<F, R>(
                            client,
                            cc_n.clone(),
                            cd_n,
                            self.w.as_array_arg(),
                            self.v_basis.as_array_arg(),
                            f_from_f64::<F>(1.0 / w_norm),
                            ((j + 1) * n) as u32,
                            n as u32,
                        );
                    }
                }

                // Apply previous Givens rotations to H[:, j].
                for i in 0..j {
                    let hi = self.h_mat[i + j * (m + 1)];
                    let hi1 = self.h_mat[(i + 1) + j * (m + 1)];
                    self.h_mat[i + j * (m + 1)] = self.cs[i] * hi + self.sn[i] * hi1;
                    self.h_mat[(i + 1) + j * (m + 1)] = -self.sn[i] * hi + self.cs[i] * hi1;
                }
                let hjj = self.h_mat[j + j * (m + 1)];
                let hj1j = self.h_mat[(j + 1) + j * (m + 1)];
                let r_giv = hjj.hypot(hj1j);
                if r_giv == 0.0 {
                    self.cs[j] = 1.0;
                    self.sn[j] = 0.0;
                } else {
                    self.cs[j] = hjj / r_giv;
                    self.sn[j] = hj1j / r_giv;
                }
                self.h_mat[j + j * (m + 1)] = r_giv;
                self.h_mat[(j + 1) + j * (m + 1)] = 0.0;

                let gj = self.g[j];
                self.g[j] = self.cs[j] * gj;
                self.g[j + 1] = -self.sn[j] * gj;

                last_resid = self.g[j + 1].abs();
                if last_resid <= tol || w_norm == 0.0 {
                    converged_in_cycle = true;
                    break;
                }
            }

            if k_done > 0 {
                // Back-solve upper triangular H[0..k_done, 0..k_done] y = g[0..k_done].
                self.y_host[..k_done].fill(0.0);
                for i in (0..k_done).rev() {
                    let mut sum = self.g[i];
                    for c in (i + 1)..k_done {
                        sum -= self.h_mat[i + c * (m + 1)] * self.y_host[c];
                    }
                    let diag = self.h_mat[i + i * (m + 1)];
                    self.y_host[i] = if diag.abs() > 0.0 { sum / diag } else { 0.0 };
                }
                self.y_f.clear();
                self.y_f
                    .extend(self.y_host[..k_done].iter().map(|&v| f_from_f64::<F>(v)));
                let y_dev = DeviceVec::<R, F>::from_slice(client, &self.y_f);
                let z_sub = self.z_basis.prefix_cols_view(k_done);
                // x <- x + Z[:, 0..k_done] * y
                gemv(
                    client,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &z_sub,
                    &y_dev,
                    F::new(1.0),
                    x,
                )?;
            }

            if converged_in_cycle && last_resid <= tol {
                // Loop back once to verify true residual ||b - A x||_2.
                continue;
            }
            if total_iters >= config.max_iters {
                // Compute true final residual.
                op.apply(client, x, &mut self.w)?;
                self.r.copy_from(client, b)?;
                axpy(client, F::new(-1.0), &self.w, &mut self.r)?;
                last_resid = dot_f64_scratch(
                    client,
                    &self.r,
                    &self.r,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt();
                break;
            }
        }

        let init_r = initial_r_norm.unwrap_or(last_resid);
        let rel = if b_norm > 0.0 {
            last_resid / b_norm
        } else {
            last_resid
        };
        Ok(SolveReport {
            converged: last_resid <= tol,
            iterations: total_iters,
            residual_norm: last_resid,
            initial_residual_norm: init_r,
            relative_residual: rel,
        })
    }
}

/// Convenience wrapper for restarted **Flexible GMRES(m)** (`FGMRES`, Saad 1993).
pub fn fgmres_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &GmresConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("fgmres_solve"));
    }
    let m = config.restart.min(n).min(config.max_iters.max(1));
    let mut solver = FgmresSolver::<R, F>::new(client, n, m);
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 4. Truncated Flexible Conjugate Gradient — FCG(m_max) (Notay, 2000)
// ============================================================================

/// Configuration for Notay's truncated Flexible Conjugate Gradient ([`FcgSolver`] / [`fcg_solve`]).
#[derive(Debug, Clone, Copy)]
pub struct FcgConfig {
    /// Maximum number of iterations.
    pub max_iters: usize,
    /// Number of previous search directions retained for A-orthogonalization (`m_max >= 1`,
    /// default `10`; `1` corresponds to Polak–Ribière / IPC-CG).
    pub truncation: usize,
    /// Relative residual tolerance: `||r||_2 <= max(atol, rtol * ||b||_2)`.
    pub rtol: f64,
    /// Absolute residual tolerance floor.
    pub atol: f64,
}

impl Default for FcgConfig {
    fn default() -> Self {
        Self {
            max_iters: 1_000,
            truncation: 10,
            rtol: 1e-8,
            atol: 0.0,
        }
    }
}

impl FcgConfig {
    fn validate(&self) -> Result<()> {
        if self.max_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "FcgConfig::max_iters must be >= 1".into(),
            ));
        }
        if self.truncation == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "FcgConfig::truncation must be >= 1".into(),
            ));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 || !self.atol.is_finite() || self.atol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "FcgConfig tolerances must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }
}

/// Workspace-reusable truncated **Flexible Conjugate Gradient** (`FCG(m_max)`, Notay 2000) solver
/// for SPD systems with variable or inexact preconditioners.
///
/// Uses BLAS-2 `gemv` orthogonalization against a ring buffer of up to `truncation` previous
/// `(d_j, A d_j)` pairs on GPU.
pub struct FcgSolver<R: Runtime, F: Float> {
    dim: usize,
    max_trunc: usize,
    scratch: DotScratch<R, F>,
    scalar_tmp: DeviceScalar<R, F>,
    d_hist: DenseMatrix<R, F>,
    q_hist: DenseMatrix<R, F>,
    r: DeviceVec<R, F>,
    z: DeviceVec<R, F>,
    d: DeviceVec<R, F>,
    q: DeviceVec<R, F>,
    coeffs_handle: Handle,
    dq_dots: Vec<f64>,
    coeffs_f: Vec<F>,
}

impl<R: Runtime, F: Float + CubeElement> FcgSolver<R, F> {
    /// Pre-allocate an FCG workspace for `n x n` SPD systems with truncation window `max_trunc`.
    pub fn new(client: &ComputeClient<R>, n: usize, max_trunc: usize) -> Self {
        let cap = max_trunc.max(1);
        Self {
            dim: n,
            max_trunc: cap,
            scratch: DotScratch::<R, F>::new(client, n.max(1)),
            scalar_tmp: DeviceScalar::<R, F>::zero(client),
            d_hist: DenseMatrix::uninit(client, n, cap),
            q_hist: DenseMatrix::uninit(client, n, cap),
            r: DeviceVec::uninit(client, n),
            z: DeviceVec::uninit(client, n),
            d: DeviceVec::uninit(client, n),
            q: DeviceVec::uninit(client, n),
            coeffs_handle: client.empty(cap * size_of::<F>()),
            dq_dots: vec![0.0f64; cap],
            coeffs_f: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    fn ensure_trunc_capacity(&mut self, client: &ComputeClient<R>, trunc: usize) {
        if trunc <= self.max_trunc {
            return;
        }
        self.max_trunc = trunc;
        self.d_hist = DenseMatrix::uninit(client, self.dim, trunc);
        self.q_hist = DenseMatrix::uninit(client, self.dim, trunc);
        self.coeffs_handle = client.empty(trunc * size_of::<F>());
        self.dq_dots.resize(trunc, 0.0);
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> FcgSolver<R, F> {
    /// Solve SPD `A x = b` with a possibly variable preconditioner using truncated `FCG(m_max)`.
    pub fn solve<A, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &A,
        precond: &P,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &FcgConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
        config.validate()?;
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("FcgSolver::solve"));
        }
        if op.nrows() != n || b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "FcgSolver::solve dims",
                expected: n,
                actual: if op.nrows() != n {
                    op.nrows()
                } else if b.len() != n {
                    b.len()
                } else {
                    x.len()
                },
            });
        }

        let trunc = config.truncation.min(n).max(1);
        self.ensure_trunc_capacity(client, trunc);

        let b_norm =
            dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);
        let (cc_n, cd_n) = launch_config_1d(n);

        // r = b - A x
        op.apply(client, x, &mut self.q)?;
        self.r.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.q, &mut self.r)?;
        let r0_norm = dot_f64_scratch(
            client,
            &self.r,
            &self.r,
            &mut self.scalar_tmp,
            &mut self.scratch,
        )?
        .sqrt();
        if r0_norm <= tol {
            let rel = if b_norm > 0.0 {
                r0_norm / b_norm
            } else {
                r0_norm
            };
            return Ok(SolveReport {
                converged: true,
                iterations: 0,
                residual_norm: r0_norm,
                initial_residual_norm: r0_norm,
                relative_residual: rel,
            });
        }

        let mut hist_len = 0usize;
        let mut last_resid = r0_norm;

        for iter in 0..config.max_iters {
            precond.apply(client, &self.r, &mut self.z)?;
            self.d.copy_from(client, &self.z)?;

            // A-orthogonalize d against stored (d_j, q_j) pairs in two BLAS-2 GEMV launches.
            if hist_len > 0 {
                let q_sub = self.q_hist.prefix_cols_view(hist_len);
                let d_sub = self.d_hist.prefix_cols_view(hist_len);
                let mut dots_dev =
                    DeviceVec::<R, F>::from_handle(self.coeffs_handle.clone(), hist_len);
                gemv(
                    client,
                    Transpose::Trans,
                    F::new(1.0),
                    &q_sub,
                    &self.z,
                    F::new(0.0),
                    &mut dots_dev,
                )?;
                let dots_host = dots_dev.to_vec(client)?;
                self.coeffs_f.clear();
                for (j, &dot_v) in dots_host.iter().enumerate() {
                    let dq = self.dq_dots[j];
                    let beta_j = if dq.abs() > 0.0 {
                        f_to_f64(dot_v) / dq
                    } else {
                        0.0
                    };
                    self.coeffs_f.push(f_from_f64::<F>(beta_j));
                }
                let coeffs_dev = DeviceVec::<R, F>::from_slice(client, &self.coeffs_f);
                gemv(
                    client,
                    Transpose::NoTrans,
                    F::new(-1.0),
                    &d_sub,
                    &coeffs_dev,
                    F::new(1.0),
                    &mut self.d,
                )?;
            }

            op.apply(client, &self.d, &mut self.q)?;
            let dq = dot_f64_scratch(
                client,
                &self.d,
                &self.q,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            if !dq.is_finite() || dq <= 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter + 1,
                    reason: format!("FCG operator is not SPD (<d, A d> = {dq:e})"),
                });
            }
            let dr = dot_f64_scratch(
                client,
                &self.d,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            let alpha = dr / dq;

            axpy(client, f_from_f64::<F>(alpha), &self.d, x)?;
            axpy(client, f_from_f64::<F>(-alpha), &self.q, &mut self.r)?;

            last_resid = dot_f64_scratch(
                client,
                &self.r,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
            if last_resid <= tol {
                let rel = if b_norm > 0.0 {
                    last_resid / b_norm
                } else {
                    last_resid
                };
                return Ok(SolveReport {
                    converged: true,
                    iterations: iter + 1,
                    residual_norm: last_resid,
                    initial_residual_norm: r0_norm,
                    relative_residual: rel,
                });
            }

            // Store (d, q, dq) in ring buffer slot `iter % trunc`.
            let slot = iter % trunc;
            self.dq_dots[slot] = dq;
            unsafe {
                write_scaled_col_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.d.as_array_arg(),
                    self.d_hist.as_array_arg(),
                    F::new(1.0),
                    (slot * n) as u32,
                    n as u32,
                );
                write_scaled_col_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.q.as_array_arg(),
                    self.q_hist.as_array_arg(),
                    F::new(1.0),
                    (slot * n) as u32,
                    n as u32,
                );
            }
            if hist_len < trunc {
                hist_len += 1;
            }
        }

        let rel = if b_norm > 0.0 {
            last_resid / b_norm
        } else {
            last_resid
        };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: last_resid,
            initial_residual_norm: r0_norm,
            relative_residual: rel,
        })
    }
}

/// Convenience wrapper for truncated **Flexible Conjugate Gradient** (`FCG(m_max)`, Notay 2000).
pub fn fcg_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &FcgConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("fcg_solve"));
    }
    let mut solver = FcgSolver::<R, F>::new(client, n, config.truncation.min(n).max(1));
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 5. Right-Preconditioned IDR(s) (Sonneveld & van Gijzen, 2008)
// ============================================================================

/// Configuration for right-preconditioned **IDR(s)** ([`IdrsSolver`] / [`idrs_solve`]).
#[derive(Debug, Clone, Copy)]
pub struct IdrsConfig {
    /// Maximum number of matrix-vector products / iterations.
    pub max_iters: usize,
    /// Shadow space dimension `s` (default `4`; typical values `2..=8`).
    pub s: usize,
    /// Relative residual tolerance: `||r||_2 <= max(atol, rtol * ||b||_2)`.
    pub rtol: f64,
    /// Absolute residual tolerance floor.
    pub atol: f64,
    /// Sleijpen–van der Vorst $\omega$-stabilization angle threshold $\kappa \in [0, 1]$
    /// (default `0.7`).
    pub angle: f64,
}

impl Default for IdrsConfig {
    fn default() -> Self {
        Self {
            max_iters: 1_000,
            s: 4,
            rtol: 1e-8,
            atol: 0.0,
            angle: 0.7,
        }
    }
}

impl IdrsConfig {
    fn validate(&self) -> Result<()> {
        if self.max_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "IdrsConfig::max_iters must be >= 1".into(),
            ));
        }
        if self.s == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "IdrsConfig::s must be >= 1".into(),
            ));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 || !self.atol.is_finite() || self.atol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "IdrsConfig tolerances must be finite and >= 0".into(),
            ));
        }
        if !self.angle.is_finite() || self.angle < 0.0 || self.angle > 1.0 {
            return Err(LibreSparseError::InvalidConfig(
                "IdrsConfig::angle must be in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

/// Small host dense LU solve for `k x k` lower/general matrix `M[r + c * s]` (`k <= s`).
fn solve_small_dense(a: &[f64], b: &[f64], s: usize, k_start: usize) -> Option<Vec<f64>> {
    let dim = s - k_start;
    let mut mat = vec![0.0f64; dim * dim];
    let mut rhs = vec![0.0f64; dim];
    for i in 0..dim {
        rhs[i] = b[k_start + i];
        for j in 0..dim {
            mat[i * dim + j] = a[(k_start + i) + (k_start + j) * s];
        }
    }
    // Partial-pivoting Gaussian elimination.
    for p in 0..dim {
        let mut best_r = p;
        let mut best_v = mat[p * dim + p].abs();
        for r in (p + 1)..dim {
            let v = mat[r * dim + p].abs();
            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }
        if best_v < 1e-30 {
            return None;
        }
        if best_r != p {
            for c in p..dim {
                mat.swap(p * dim + c, best_r * dim + c);
            }
            rhs.swap(p, best_r);
        }
        let piv = mat[p * dim + p];
        for r in (p + 1)..dim {
            let fac = mat[r * dim + p] / piv;
            mat[r * dim + p] = 0.0;
            for c in (p + 1)..dim {
                mat[r * dim + c] -= fac * mat[p * dim + c];
            }
            rhs[r] -= fac * rhs[p];
        }
    }
    let mut sol = vec![0.0f64; dim];
    for i in (0..dim).rev() {
        let mut sum = rhs[i];
        for c in (i + 1)..dim {
            sum -= mat[i * dim + c] * sol[c];
        }
        sol[i] = sum / mat[i * dim + i];
    }
    Some(sol)
}

/// Deterministic splitmix64 PRNG for constructing well-conditioned orthonormal shadow space `P`.
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Workspace-reusable right-preconditioned **IDR(s)** (Sonneveld & van Gijzen, 2008) solver for
/// general non-symmetric linear systems `A x = b`.
///
/// Requires only `O(s)` workspace vectors (`s = 4` default) and often converges faster and more
/// reliably than BiCGSTAB on strongly non-symmetric convection-diffusion and circuit matrices.
pub struct IdrsSolver<R: Runtime, F: Float> {
    dim: usize,
    max_s: usize,
    scratch: DotScratch<R, F>,
    scalar_tmp: DeviceScalar<R, F>,
    p_mat: DenseMatrix<R, F>, // n x s (orthonormal shadow basis)
    g_mat: DenseMatrix<R, F>, // n x s
    u_mat: DenseMatrix<R, F>, // n x s
    r: DeviceVec<R, F>,
    v: DeviceVec<R, F>,
    t: DeviceVec<R, F>,
    z: DeviceVec<R, F>,
    s_handle: Handle,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> IdrsSolver<R, F> {
    /// Pre-allocate an IDR(s) workspace for `n x n` linear systems up to shadow dimension `max_s`.
    pub fn new(client: &ComputeClient<R>, n: usize, max_s: usize) -> Self {
        let cap = max_s.max(1);
        let p_mat = Self::build_shadow_basis(client, n, cap);
        Self {
            dim: n,
            max_s: cap,
            scratch: DotScratch::<R, F>::new(client, n.max(1)),
            scalar_tmp: DeviceScalar::<R, F>::zero(client),
            p_mat,
            g_mat: DenseMatrix::zeros(client, n, cap),
            u_mat: DenseMatrix::zeros(client, n, cap),
            r: DeviceVec::uninit(client, n),
            v: DeviceVec::uninit(client, n),
            t: DeviceVec::uninit(client, n),
            z: DeviceVec::uninit(client, n),
            s_handle: client.empty(cap * size_of::<F>()),
        }
    }

    fn build_shadow_basis(client: &ComputeClient<R>, n: usize, s: usize) -> DenseMatrix<R, F> {
        let s_eff = s.min(n.max(1));
        let mut cols = vec![0.0f64; n * s];
        for j in 0..s {
            for i in 0..n {
                let bits = splitmix64(((j as u64 + 1) << 32) ^ (i as u64 + 17));
                let u = ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                cols[i + j * n] = 2.0 * u - 1.0;
            }
            // Modified Gram–Schmidt against previous columns (for j < s_eff).
            if j < s_eff {
                for prev in 0..j {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot += cols[i + prev * n] * cols[i + j * n];
                    }
                    for i in 0..n {
                        cols[i + j * n] -= dot * cols[i + prev * n];
                    }
                }
                let mut nrm = 0.0f64;
                for i in 0..n {
                    nrm += cols[i + j * n] * cols[i + j * n];
                }
                nrm = nrm.sqrt();
                if nrm > 0.0 {
                    for i in 0..n {
                        cols[i + j * n] /= nrm;
                    }
                }
            }
        }
        let cols_f: Vec<F> = cols.into_iter().map(f_from_f64::<F>).collect();
        DenseMatrix::from_col_major(client, n, s, &cols_f)
            .expect("valid shadow basis matrix dimensions")
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    fn ensure_s_capacity(&mut self, client: &ComputeClient<R>, s: usize) {
        if s <= self.max_s {
            return;
        }
        self.max_s = s;
        self.p_mat = Self::build_shadow_basis(client, self.dim, s);
        self.g_mat = DenseMatrix::zeros(client, self.dim, s);
        self.u_mat = DenseMatrix::zeros(client, self.dim, s);
        self.s_handle = client.empty(s * size_of::<F>());
    }

    /// Solve general non-symmetric `A x = b` via right-preconditioned **IDR(s)**.
    pub fn solve<A, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &A,
        precond: &P,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &IdrsConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
        config.validate()?;
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("IdrsSolver::solve"));
        }
        if op.nrows() != n || b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "IdrsSolver::solve dims",
                expected: n,
                actual: if op.nrows() != n {
                    op.nrows()
                } else if b.len() != n {
                    b.len()
                } else {
                    x.len()
                },
            });
        }

        let s = config.s.min(n).max(1);
        self.ensure_s_capacity(client, s);

        let b_norm =
            dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);
        let (cc_n, cd_n) = launch_config_1d(n);

        // r = b - A x
        op.apply(client, x, &mut self.t)?;
        self.r.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.t, &mut self.r)?;
        let r0_norm = dot_f64_scratch(
            client,
            &self.r,
            &self.r,
            &mut self.scalar_tmp,
            &mut self.scratch,
        )?
        .sqrt();
        if r0_norm <= tol {
            let rel = if b_norm > 0.0 {
                r0_norm / b_norm
            } else {
                r0_norm
            };
            return Ok(SolveReport {
                converged: true,
                iterations: 0,
                residual_norm: r0_norm,
                initial_residual_norm: r0_norm,
                relative_residual: rel,
            });
        }

        // Zero G and U columns 0..s.
        let zero_col = DeviceVec::<R, F>::zeros(client, n);
        for j in 0..s {
            unsafe {
                write_scaled_col_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    zero_col.as_array_arg(),
                    self.g_mat.as_array_arg(),
                    F::new(0.0),
                    (j * n) as u32,
                    n as u32,
                );
                write_scaled_col_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    zero_col.as_array_arg(),
                    self.u_mat.as_array_arg(),
                    F::new(0.0),
                    (j * n) as u32,
                    n as u32,
                );
            }
        }

        let p_sub = self.p_mat.prefix_cols_view(s);
        let mut m_mat = vec![0.0f64; s * s];
        for i in 0..s {
            m_mat[i + i * s] = 1.0;
        }
        let mut f_vec = vec![0.0f64; s];
        let mut omega = 1.0f64;
        let mut iter = 0usize;
        let mut r_norm = r0_norm;

        while r_norm > tol && iter < config.max_iters {
            // f = P^T r
            let mut f_dev = DeviceVec::<R, F>::from_handle(self.s_handle.clone(), s);
            gemv(
                client,
                Transpose::Trans,
                F::new(1.0),
                &p_sub,
                &self.r,
                F::new(0.0),
                &mut f_dev,
            )?;
            let f_host = f_dev.to_vec(client)?;
            for i in 0..s {
                f_vec[i] = f_to_f64(f_host[i]);
            }

            for k in 0..s {
                if iter >= config.max_iters || r_norm <= tol {
                    break;
                }

                // Solve M[k..s, k..s] c = f[k..s].
                let Some(c_sol) = solve_small_dense(&m_mat, &f_vec, s, k) else {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "IDR(s) encountered singular small shadow matrix M".into(),
                    });
                };

                // v = r - sum_{i=k}^{s-1} c[i - k] * G[:, i]
                self.v.copy_from(client, &self.r)?;
                for (offset, &ci) in c_sol.iter().enumerate() {
                    if ci != 0.0 {
                        let col = k + offset;
                        unsafe {
                            read_col_kernel::launch_unchecked::<F, R>(
                                client,
                                cc_n.clone(),
                                cd_n,
                                self.g_mat.as_array_arg(),
                                self.t.as_array_arg(),
                                (col * n) as u32,
                                n as u32,
                            );
                        }
                        axpy(client, f_from_f64::<F>(-ci), &self.t, &mut self.v)?;
                    }
                }

                // Right preconditioning: z = M^{-1} v.
                precond.apply(client, &self.v, &mut self.z)?;

                // U[:, k] = omega * z + sum_{i=k}^{s-1} c[i - k] * U[:, i]
                scale_copy(client, &self.z, f_from_f64::<F>(omega), &mut self.v);
                for (offset, &ci) in c_sol.iter().enumerate() {
                    if ci != 0.0 {
                        let col = k + offset;
                        unsafe {
                            read_col_kernel::launch_unchecked::<F, R>(
                                client,
                                cc_n.clone(),
                                cd_n,
                                self.u_mat.as_array_arg(),
                                self.t.as_array_arg(),
                                (col * n) as u32,
                                n as u32,
                            );
                        }
                        axpy(client, f_from_f64::<F>(ci), &self.t, &mut self.v)?;
                    }
                }
                // Now self.v holds new U[:, k]; compute new G[:, k] = A * U[:, k].
                op.apply(client, &self.v, &mut self.t)?;
                iter += 1;

                // Bi-orthogonalize G[:, k] and U[:, k] against previous columns 0..k.
                // First compute p_g = P^T * G[:, k] (`self.t`).
                let mut pg_dev = DeviceVec::<R, F>::from_handle(self.s_handle.clone(), s);
                gemv(
                    client,
                    Transpose::Trans,
                    F::new(1.0),
                    &p_sub,
                    &self.t,
                    F::new(0.0),
                    &mut pg_dev,
                )?;
                let mut pg_col: Vec<f64> = pg_dev.to_vec(client)?.into_iter().map(f_to_f64).collect();

                for i in 0..k {
                    let mii = m_mat[i + i * s];
                    if mii.abs() < 1e-30 {
                        continue;
                    }
                    let alpha = pg_col[i] / mii;
                    if alpha != 0.0 {
                        // G[:, k] -= alpha * G[:, i]
                        unsafe {
                            read_col_kernel::launch_unchecked::<F, R>(
                                client,
                                cc_n.clone(),
                                cd_n,
                                self.g_mat.as_array_arg(),
                                self.z.as_array_arg(),
                                (i * n) as u32,
                                n as u32,
                            );
                        }
                        axpy(client, f_from_f64::<F>(-alpha), &self.z, &mut self.t)?;
                        // U[:, k] -= alpha * U[:, i]
                        unsafe {
                            read_col_kernel::launch_unchecked::<F, R>(
                                client,
                                cc_n.clone(),
                                cd_n,
                                self.u_mat.as_array_arg(),
                                self.z.as_array_arg(),
                                (i * n) as u32,
                                n as u32,
                            );
                        }
                        axpy(client, f_from_f64::<F>(-alpha), &self.z, &mut self.v)?;
                        for row in i..s {
                            pg_col[row] -= alpha * m_mat[row + i * s];
                        }
                    }
                }

                // Store updated U[:, k] (`self.v`), G[:, k] (`self.t`), and column k of M.
                unsafe {
                    write_scaled_col_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.v.as_array_arg(),
                        self.u_mat.as_array_arg(),
                        F::new(1.0),
                        (k * n) as u32,
                        n as u32,
                    );
                    write_scaled_col_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.t.as_array_arg(),
                        self.g_mat.as_array_arg(),
                        F::new(1.0),
                        (k * n) as u32,
                        n as u32,
                    );
                }
                for row in 0..k {
                    m_mat[row + k * s] = 0.0;
                }
                for row in k..s {
                    m_mat[row + k * s] = pg_col[row];
                }

                let mkk = m_mat[k + k * s];
                if mkk.abs() < 1e-30 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "IDR(s) encountered zero diagonal pivot M[k, k]".into(),
                    });
                }
                let beta = f_vec[k] / mkk;
                axpy(client, f_from_f64::<F>(-beta), &self.t, &mut self.r)?;
                axpy(client, f_from_f64::<F>(beta), &self.v, x)?;

                r_norm = dot_f64_scratch(
                    client,
                    &self.r,
                    &self.r,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt();
                if r_norm <= tol {
                    break;
                }
                if k + 1 < s {
                    for row in (k + 1)..s {
                        f_vec[row] -= beta * m_mat[row + k * s];
                    }
                }
            }

            if r_norm <= tol || iter >= config.max_iters {
                break;
            }

            // Now r is in G_{j+1}: compute new omega via Sleijpen–van der Vorst stabilization.
            precond.apply(client, &self.r, &mut self.z)?;
            op.apply(client, &self.z, &mut self.t)?;
            iter += 1;

            let t_norm = dot_f64_scratch(
                client,
                &self.t,
                &self.t,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
            if t_norm == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "IDR(s) encountered zero ||A M^-1 r||_2 during omega update".into(),
                });
            }
            let ts = dot_f64_scratch(
                client,
                &self.t,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            let rho = ts / (t_norm * r_norm);
            omega = ts / (t_norm * t_norm);
            if rho.abs() < config.angle && rho != 0.0 {
                omega *= config.angle / rho.abs();
            }
            if omega == 0.0 || !omega.is_finite() {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("IDR(s) breakdown: invalid omega = {omega:e}"),
                });
            }

            axpy(client, f_from_f64::<F>(-omega), &self.t, &mut self.r)?;
            axpy(client, f_from_f64::<F>(omega), &self.z, x)?;
            r_norm = dot_f64_scratch(
                client,
                &self.r,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
        }

        let rel = if b_norm > 0.0 {
            r_norm / b_norm
        } else {
            r_norm
        };
        Ok(SolveReport {
            converged: r_norm <= tol,
            iterations: iter,
            residual_norm: r_norm,
            initial_residual_norm: r0_norm,
            relative_residual: rel,
        })
    }
}

/// Convenience wrapper for right-preconditioned **IDR(s)** (Sonneveld & van Gijzen, 2008).
pub fn idrs_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &IdrsConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("idrs_solve"));
    }
    let mut solver = IdrsSolver::<R, F>::new(client, n, config.s.min(n).max(1));
    solver.solve(client, op, precond, b, x, config)
}
