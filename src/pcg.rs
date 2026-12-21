//! Preconditioned Conjugate Gradient (PCG) solver, canonical iterative configuration/report types,
//! and basic preconditioners ([`IdentityPreconditioner`], [`JacobiPreconditioner`]).

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{
    DotScratch, axpy, dot_into_with_scratch, hadamard_mul, pcg_update_p_from_rho,
    pcg_update_x_r_from_scalars, pcg_update_x_r_identity_dot, pcg_update_x_r_jacobi_dot,
};
use crate::error::{LibreSparseError, Result};
use crate::spmv::csr_spmv_and_dot;
use crate::traits::{LinearOperator, Preconditioner};
use crate::types::{CsrMatrix, DeviceScalar, DeviceVec, launch_config_1d};

#[cube(launch_unchecked)]
fn zero_u32_kernel(flag: &mut Array<u32>) {
    if ABSOLUTE_POS == 0 {
        flag[0] = 0u32;
    }
}

/// No-op identity preconditioner (`z <- r`).
#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityPreconditioner;

impl<R: Runtime, F: Float + CubeElement> Preconditioner<R, F> for IdentityPreconditioner {
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        z.copy_from(client, r)
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        r: &crate::dense::DenseMatrix<R, F>,
        z: &mut crate::dense::DenseMatrix<R, F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        z.copy_from(client, r)
    }

    #[inline]
    fn is_identity(&self) -> bool {
        true
    }
}

#[cube(launch_unchecked)]
fn invert_diag_kernel<F: Float>(
    diag: &Array<F>,
    inv_diag: &mut Array<F>,
    zero_flag: &mut Array<u32>,
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    let zero = F::new(0.0);
    let one = F::new(1.0);

    while i < limit {
        let d = diag[i];
        if d == zero {
            zero_flag[0] = 1u32;
            inv_diag[i] = zero;
        } else {
            inv_diag[i] = one / d;
        }
        i += stride;
    }
}

/// Diagonal (Jacobi) preconditioner `M = diag(A)`, applying `z_i <- r_i / A_{ii}`.
pub struct JacobiPreconditioner<R: Runtime, F: Float> {
    inv_diag: DeviceVec<R, F>,
}

impl<R: Runtime, F: Float> JacobiPreconditioner<R, F> {
    /// Construct a Jacobi preconditioner directly from a pre-computed device inverse diagonal.
    pub fn from_inv_diagonal(inv_diag: DeviceVec<R, F>) -> Self {
        Self { inv_diag }
    }

    /// Borrow the underlying device inverse-diagonal vector.
    #[inline]
    pub fn inv_diagonal(&self) -> &DeviceVec<R, F> {
        &self.inv_diag
    }
}

impl<R: Runtime, F: Float + CubeElement> JacobiPreconditioner<R, F> {
    /// Extract the diagonal of a square [`CsrMatrix`] and invert it on the device.
    ///
    /// Returns [`LibreSparseError::NumericalBreakdown`] if any diagonal entry is zero.
    pub fn from_csr(client: &ComputeClient<R>, a: &CsrMatrix<R, F>) -> Result<Self> {
        let diag = a.extract_diagonal(client)?;
        Self::from_diagonal(client, &diag)
    }

    /// Build a Jacobi preconditioner by inverting a device diagonal vector on the device.
    ///
    /// Returns [`LibreSparseError::NumericalBreakdown`] if any diagonal entry is zero.
    pub fn from_diagonal(client: &ComputeClient<R>, diag: &DeviceVec<R, F>) -> Result<Self> {
        let n = diag.len();
        let inv_diag = DeviceVec::uninit(client, n);
        if n == 0 {
            return Ok(Self { inv_diag });
        }

        let flag_handle = client.create_from_slice(u32::as_bytes(&[0u32]));
        let (cube_count, cube_dim) = launch_config_1d(n);
        unsafe {
            invert_diag_kernel::launch_unchecked::<F, R>(
                client,
                cube_count,
                cube_dim,
                diag.as_array_arg(),
                inv_diag.as_array_arg(),
                ArrayArg::from_raw_parts(flag_handle.clone(), 1),
                n as u32,
            );
        }

        let flag_bytes = client
            .read_one(flag_handle)
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let has_zero = *u32::from_bytes(&flag_bytes).first().unwrap_or(&0) != 0;
        if has_zero {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: "JacobiPreconditioner encountered a zero diagonal entry".to_string(),
            });
        }

        Ok(Self { inv_diag })
    }
}

impl<R: Runtime, F: Float + CubeElement> Preconditioner<R, F> for JacobiPreconditioner<R, F> {
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        hadamard_mul(client, &self.inv_diag, r, z)
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        r: &crate::dense::DenseMatrix<R, F>,
        z: &mut crate::dense::DenseMatrix<R, F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::dense::dense_scale_rows_vec(client, &self.inv_diag, r, z)
    }

    #[inline]
    fn jacobi_inv_diag(&self) -> Option<&DeviceVec<R, F>> {
        Some(&self.inv_diag)
    }
}

/// Canonical configuration for iterative linear solvers (`pcg_solve`, `cgnr_solve`,
/// `bicgstab_solve`, and `minres_solve`).
#[derive(Debug, Clone, Copy)]
pub struct IterativeConfig {
    /// Maximum number of iterations.
    pub max_iters: usize,
    /// Relative residual tolerance: converges when `||r||_2 <= max(atol, rtol * ||b||_2)`.
    pub rtol: f64,
    /// Absolute residual tolerance floor: converges when `||r||_2 <= max(atol, rtol * ||b||_2)`.
    pub atol: f64,
    /// Iterations between host convergence checks (for `pcg_solve` and `cgnr_solve`). Must be `>= 1`.
    pub check_interval: usize,
}

impl Default for IterativeConfig {
    fn default() -> Self {
        Self {
            max_iters: 1_000,
            rtol: 1e-8,
            atol: 0.0,
            check_interval: 10,
        }
    }
}

impl IterativeConfig {
    /// Validate configuration parameters before launching an iterative solver.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.check_interval == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "IterativeConfig::check_interval must be >= 1".to_string(),
            ));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "IterativeConfig::rtol must be finite and >= 0".to_string(),
            ));
        }
        if !self.atol.is_finite() || self.atol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "IterativeConfig::atol must be finite and >= 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Convergence summary returned by all iterative linear solvers (`pcg_solve`, `cgnr_solve`,
/// `bicgstab_solve`, `gmres_solve`, and `minres_solve`).
#[must_use = "check report.converged or call .into_result()?"]
#[derive(Debug, Clone, Copy)]
pub struct SolveReport {
    /// `true` if the stopping tolerance was satisfied.
    pub converged: bool,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Final Euclidean residual norm `||r_k||_2`.
    pub residual_norm: f64,
    /// Initial Euclidean residual norm `||b - A x_0||_2`.
    pub initial_residual_norm: f64,
    /// Final relative residual norm `||r_k||_2 / ||b||_2` (or `||r_k||_2` if `||b||_2 == 0`).
    pub relative_residual: f64,
}

impl SolveReport {
    /// Convert a non-converged report into [`LibreSparseError::NonConvergence`].
    pub fn into_result(self) -> Result<Self> {
        if self.converged {
            Ok(self)
        } else {
            Err(LibreSparseError::NonConvergence {
                iterations: self.iterations,
                residual_norm: self.residual_norm,
            })
        }
    }
}

/// Workspace-reusable Preconditioned Conjugate Gradient (PCG) solver.
///
/// Pre-allocates all GPU working vectors, reduction scratch buffers, and device-resident scalars
/// once in [`PcgSolver::new`] so repeated calls to [`PcgSolver::solve`] (e.g., inside nonlinear
/// optimization, time-stepping, or interior-point loops) perform **zero GPU allocations**.
pub struct PcgSolver<R: Runtime, F: Float> {
    dim: usize,
    scratch: DotScratch<R, F>,
    r: DeviceVec<R, F>,
    z: DeviceVec<R, F>,
    p: DeviceVec<R, F>,
    ap: DeviceVec<R, F>,
    rho: DeviceScalar<R, F>,
    rho_new: DeviceScalar<R, F>,
    pap: DeviceScalar<R, F>,
    rr: DeviceScalar<R, F>,
    bb: DeviceScalar<R, F>,
    breakdown_flag: Handle,
}

impl<R: Runtime, F: Float + CubeElement> PcgSolver<R, F> {
    /// Allocate a reusable PCG GPU workspace for `n x n` linear systems.
    pub fn new(client: &ComputeClient<R>, n: usize) -> Self {
        Self {
            dim: n,
            scratch: DotScratch::<R, F>::new(client, n),
            r: DeviceVec::<R, F>::uninit(client, n),
            z: DeviceVec::<R, F>::uninit(client, n),
            p: DeviceVec::<R, F>::uninit(client, n),
            ap: DeviceVec::<R, F>::uninit(client, n),
            rho: DeviceScalar::<R, F>::uninit(client),
            rho_new: DeviceScalar::<R, F>::uninit(client),
            pap: DeviceScalar::<R, F>::uninit(client),
            rr: DeviceScalar::<R, F>::uninit(client),
            bb: DeviceScalar::<R, F>::uninit(client),
            breakdown_flag: client.create_from_slice(u32::as_bytes(&[0u32])),
        }
    }

    /// Problem dimension `n` this workspace was allocated for.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> PcgSolver<R, F> {
    /// Solve the symmetric positive-definite linear system `A x = b` reusing this workspace with
    /// **zero GPU allocations**.
    ///
    /// `x` serves as both the initial guess on entry and the computed solution on exit.
    pub fn solve<Op, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &Op,
        precond: &P,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        Op: LinearOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
        config.validate()?;

        let n = self.dim;
        if op.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "PcgSolver::solve (operator nrows vs workspace dim)",
                expected: n,
                actual: op.nrows(),
            });
        }
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "PcgSolver::solve (b vs operator nrows)",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "PcgSolver::solve (x vs operator nrows)",
                expected: n,
                actual: x.len(),
            });
        }
        if n == 0 {
            return Ok(SolveReport {
                converged: true,
                iterations: 0,
                residual_norm: 0.0,
                initial_residual_norm: 0.0,
                relative_residual: 0.0,
            });
        }

        // Compute ||b||_2.
        dot_into_with_scratch(client, b, b, &mut self.bb, &mut self.scratch)?;
        let bb_host = self
            .bb
            .to_host(client)?
            .to_f64()
            .ok_or_else(|| LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: "failed to convert ||b||^2 to f64".to_string(),
            })?;
        if !bb_host.is_finite() || bb_host < 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!("non-finite or negative ||b||^2 = {bb_host}"),
            });
        }
        let b_norm = bb_host.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);

        // r_0 = b - A x_0
        op.apply(client, x, &mut self.ap)?;
        self.r.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.ap, &mut self.r)?;

        dot_into_with_scratch(client, &self.r, &self.r, &mut self.rr, &mut self.scratch)?;
        let rr0 = self
            .rr
            .to_host(client)?
            .to_f64()
            .ok_or_else(|| LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: "failed to convert ||r_0||^2 to f64".to_string(),
            })?;
        if !rr0.is_finite() || rr0 < 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!("non-finite or negative ||r_0||^2 = {rr0}"),
            });
        }
        let initial_residual_norm = rr0.sqrt();
        if initial_residual_norm <= tol || config.max_iters == 0 {
            let rel = if b_norm > 0.0 {
                initial_residual_norm / b_norm
            } else {
                initial_residual_norm
            };
            return Ok(SolveReport {
                converged: initial_residual_norm <= tol,
                iterations: 0,
                residual_norm: initial_residual_norm,
                initial_residual_norm,
                relative_residual: rel,
            });
        }

        // z_0 = M^{-1} r_0, p_0 = z_0, rho_0 = <r_0, z_0>
        precond.apply(client, &self.r, &mut self.z)?;
        self.p.copy_from(client, &self.z)?;
        dot_into_with_scratch(client, &self.r, &self.z, &mut self.rho, &mut self.scratch)?;

        // Reset breakdown flag in-place on device (zero allocation).
        unsafe {
            zero_u32_kernel::launch_unchecked::<R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                ArrayArg::from_raw_parts(self.breakdown_flag.clone(), 1),
            );
        }
        let mut last_residual_norm = initial_residual_norm;

        let csr_fast = op.as_csr();
        let is_identity = precond.is_identity();
        let jacobi_diag = precond.jacobi_inv_diag();

        for iter in 1..=config.max_iters {
            // Fused q = A p and pap = <p, A p>.
            if let Some(csr) = csr_fast {
                csr_spmv_and_dot(
                    client,
                    csr,
                    &self.p,
                    &mut self.ap,
                    &mut self.pap,
                    &mut self.scratch,
                )?;
            } else {
                op.apply(client, &self.p, &mut self.ap)?;
                dot_into_with_scratch(
                    client,
                    &self.p,
                    &self.ap,
                    &mut self.pap,
                    &mut self.scratch,
                )?;
            }

            let should_check = iter % config.check_interval == 0 || iter == config.max_iters;
            let rr_opt = if should_check {
                Some(&mut self.rr)
            } else {
                None
            };

            // Fused alpha = rho / pap (with non-SPD breakdown check), x/r update, z = M^{-1} r,
            // and rho_new = <r, z> (plus rr = <r, r> on convergence-check iterations).
            if is_identity {
                pcg_update_x_r_identity_dot(
                    client,
                    &self.rho,
                    &self.pap,
                    &self.breakdown_flag,
                    &self.p,
                    &self.ap,
                    x,
                    &mut self.r,
                    &mut self.z,
                    &mut self.rho_new,
                    rr_opt,
                    &mut self.scratch,
                )?;
            } else if let Some(inv_diag) = jacobi_diag {
                if inv_diag.len() != self.r.len() {
                    return Err(LibreSparseError::DimensionMismatch {
                        context: "JacobiPreconditioner (inv_diag vs r)",
                        expected: self.r.len(),
                        actual: inv_diag.len(),
                    });
                }
                pcg_update_x_r_jacobi_dot(
                    client,
                    &self.rho,
                    &self.pap,
                    &self.breakdown_flag,
                    &self.p,
                    &self.ap,
                    inv_diag,
                    x,
                    &mut self.r,
                    &mut self.z,
                    &mut self.rho_new,
                    rr_opt,
                    &mut self.scratch,
                )?;
            } else {
                pcg_update_x_r_from_scalars(
                    client,
                    &self.rho,
                    &self.pap,
                    &self.breakdown_flag,
                    &self.p,
                    &self.ap,
                    x,
                    &mut self.r,
                )?;
                if let Some(rr_out) = rr_opt {
                    dot_into_with_scratch(client, &self.r, &self.r, rr_out, &mut self.scratch)?;
                }
                precond.apply(client, &self.r, &mut self.z)?;
                dot_into_with_scratch(
                    client,
                    &self.r,
                    &self.z,
                    &mut self.rho_new,
                    &mut self.scratch,
                )?;
            }

            if should_check {
                let reads = client.read(vec![
                    self.rr.handle().clone(),
                    self.breakdown_flag.clone(),
                ]);
                let broke = *u32::from_bytes(&reads[1]).first().unwrap_or(&0) != 0;
                if broke {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "non-positive curvature (p^T A p <= 0) — matrix is not SPD"
                            .to_string(),
                    });
                }
                let rr_val = *F::from_bytes(&reads[0]).first().ok_or_else(|| {
                    LibreSparseError::DeviceError("short residual norm read".to_string())
                })?;
                let rr_host = rr_val.to_f64().unwrap_or(f64::NAN);
                if !rr_host.is_finite() || rr_host < 0.0 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: format!(
                            "non-finite or negative ||r||^2 ({rr_host}) — matrix may not be SPD"
                        ),
                    });
                }
                let r_norm = rr_host.sqrt();
                last_residual_norm = r_norm;

                if r_norm <= tol {
                    let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
                    return Ok(SolveReport {
                        converged: true,
                        iterations: iter,
                        residual_norm: r_norm,
                        initial_residual_norm,
                        relative_residual: rel,
                    });
                }
                if iter == config.max_iters {
                    break;
                }
            }

            // Fused beta = rho_new / rho and p <- z + beta * p.
            pcg_update_p_from_rho(client, &self.rho_new, &self.rho, &self.z, &mut self.p)?;

            // Swap device scalar handles with zero GPU overhead.
            core::mem::swap(&mut self.rho, &mut self.rho_new);
        }

        let rel = if b_norm > 0.0 {
            last_residual_norm / b_norm
        } else {
            last_residual_norm
        };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: last_residual_norm,
            initial_residual_norm,
            relative_residual: rel,
        })
    }
}

/// Solve the symmetric positive-definite linear system `A x = b` using Preconditioned Conjugate
/// Gradient (PCG) with device-resident scalars and fused GPU update kernels.
///
/// `x` serves as both the initial guess on entry and the computed solution on exit.
/// For repeated solves of the same dimension `n`, prefer [`PcgSolver`] to avoid reallocating
/// GPU workspace buffers on every call.
pub fn pcg_solve<R, F, Op, P>(
    client: &ComputeClient<R>,
    op: &Op,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
    config.validate()?;
    let n = op.nrows();
    if b.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "pcg_solve (b vs operator nrows)",
            expected: n,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "pcg_solve (x vs operator nrows)",
            expected: n,
            actual: x.len(),
        });
    }
    if n == 0 {
        return Ok(SolveReport {
            converged: true,
            iterations: 0,
            residual_norm: 0.0,
            initial_residual_norm: 0.0,
            relative_residual: 0.0,
        });
    }
    let mut solver = PcgSolver::<R, F>::new(client, n);
    solver.solve(client, op, precond, b, x, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iterative_config_default_is_valid() {
        let cfg = IterativeConfig::default();
        assert!(cfg.validate().is_ok());
        assert!(cfg.max_iters > 0);
        assert!(cfg.rtol > 0.0);
        assert!(cfg.atol >= 0.0);
        assert!(cfg.check_interval >= 1);
    }

    #[test]
    fn solve_report_into_result_converts_non_convergence() {
        let ok_report = SolveReport {
            converged: true,
            iterations: 12,
            residual_norm: 1e-9,
            initial_residual_norm: 1.0,
            relative_residual: 1e-9,
        };
        assert!(ok_report.into_result().is_ok());

        let fail_report = SolveReport {
            converged: false,
            iterations: 100,
            residual_norm: 1e-2,
            initial_residual_norm: 1.0,
            relative_residual: 1e-2,
        };
        assert!(matches!(
            fail_report.into_result(),
            Err(LibreSparseError::NonConvergence {
                iterations: 100,
                ..
            })
        ));
    }
}
