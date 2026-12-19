//! Preconditioned Conjugate Gradient (PCG) solver, operator traits, and preconditioners.

use cubecl::prelude::*;

use crate::blas1::{
    DotScratch, axpy, compute_alpha_checked, compute_beta, dot_into_with_scratch, hadamard_mul,
    pcg_update_p, pcg_update_x_r,
};
use crate::error::{LibreSparseError, Result};
use crate::spmv::csr_spmv;
use crate::types::{CsrMatrix, DeviceScalar, DeviceVec, launch_config_1d};

/// Symmetric linear operator `y <- A * x` usable by iterative solvers.
pub trait LinearOperator<R: Runtime, F: Float> {
    /// Dimension `n` of the square `n x n` operator.
    fn nrows(&self) -> usize;

    /// Apply the operator: overwrite `y` with `A * x`.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;
}

impl<R: Runtime, F: Float + CubeElement> LinearOperator<R, F> for CsrMatrix<R, F> {
    #[inline]
    fn nrows(&self) -> usize {
        CsrMatrix::nrows(self)
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        if self.nrows() != self.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LinearOperator::apply (CsrMatrix must be square)",
                expected: self.nrows(),
                actual: self.ncols(),
            });
        }
        csr_spmv(client, F::new(1.0), self, x, F::new(0.0), y)
    }
}

/// Symmetric positive-definite preconditioner `z <- M^{-1} * r`.
pub trait Preconditioner<R: Runtime, F: Float> {
    /// Apply the preconditioner: overwrite `z` with `M^{-1} * r`.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()>;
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
}

#[cube(launch)]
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
        invert_diag_kernel::launch::<F, R>(
            client,
            cube_count,
            cube_dim,
            diag.as_array_arg(),
            inv_diag.as_array_arg(),
            unsafe { ArrayArg::from_raw_parts(flag_handle.clone(), 1) },
            n as u32,
        );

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
}

/// Configuration for [`pcg_solve`].
#[derive(Debug, Clone, Copy)]
pub struct PcgConfig {
    /// Maximum number of PCG iterations.
    pub max_iters: usize,
    /// Relative residual tolerance: converges when `||r||_2 <= max(atol, rtol * ||b||_2)`.
    pub rtol: f64,
    /// Absolute residual tolerance: converges when `||r||_2 <= max(atol, rtol * ||b||_2)`.
    pub atol: f64,
    /// Sync the residual norm to the host only once every `check_interval` iterations
    /// (and on the final iteration). Must be `>= 1`.
    pub check_interval: usize,
}

impl Default for PcgConfig {
    fn default() -> Self {
        Self {
            max_iters: 1_000,
            rtol: 1e-6,
            atol: 0.0,
            check_interval: 10,
        }
    }
}

/// Convergence summary returned by [`pcg_solve`].
#[derive(Debug, Clone, Copy)]
pub struct PcgReport {
    /// `true` if the stopping tolerance was satisfied.
    pub converged: bool,
    /// Number of PCG iterations executed.
    pub iterations: usize,
    /// Final Euclidean residual norm `||r_k||_2`.
    pub residual_norm: f64,
    /// Initial Euclidean residual norm `||b - A x_0||_2`.
    pub initial_residual_norm: f64,
}

impl PcgReport {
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

/// Solve the symmetric positive-definite linear system `A x = b` using Preconditioned Conjugate
/// Gradient (PCG) with device-resident scalars and fused GPU update kernels.
///
/// `x` serves as both the initial guess on entry and the computed solution on exit.
/// Between periodic convergence checks (every `config.check_interval` iterations), the solver
/// performs zero host-device synchronizations and zero device memory allocations.
pub fn pcg_solve<R, F, Op, P>(
    client: &ComputeClient<R>,
    op: &Op,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &PcgConfig,
) -> Result<PcgReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<R, F>,
    P: Preconditioner<R, F>,
{
    if config.check_interval == 0 {
        return Err(LibreSparseError::InvalidConfig(
            "check_interval must be >= 1".to_string(),
        ));
    }
    if !config.rtol.is_finite() || config.rtol < 0.0 {
        return Err(LibreSparseError::InvalidConfig(
            "rtol must be finite and >= 0".to_string(),
        ));
    }
    if !config.atol.is_finite() || config.atol < 0.0 {
        return Err(LibreSparseError::InvalidConfig(
            "atol must be finite and >= 0".to_string(),
        ));
    }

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
        return Ok(PcgReport {
            converged: true,
            iterations: 0,
            residual_norm: 0.0,
            initial_residual_norm: 0.0,
        });
    }

    let mut scratch = DotScratch::<R, F>::new(client, n);

    // Pre-allocate all working vectors and device-resident scalars once.
    let mut r = DeviceVec::<R, F>::uninit(client, n);
    let mut z = DeviceVec::<R, F>::uninit(client, n);
    let mut p = DeviceVec::<R, F>::uninit(client, n);
    let mut ap = DeviceVec::<R, F>::uninit(client, n);

    let mut rho = DeviceScalar::<R, F>::uninit(client);
    let mut rho_new = DeviceScalar::<R, F>::uninit(client);
    let mut pap = DeviceScalar::<R, F>::uninit(client);
    let mut alpha = DeviceScalar::<R, F>::uninit(client);
    let mut beta = DeviceScalar::<R, F>::uninit(client);
    let mut rr = DeviceScalar::<R, F>::uninit(client);
    let mut bb = DeviceScalar::<R, F>::uninit(client);

    // Compute ||b||_2.
    dot_into_with_scratch(client, b, b, &mut bb, &mut scratch)?;
    let bb_host = bb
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
    op.apply(client, x, &mut ap)?;
    r.copy_from(client, b)?;
    axpy(client, F::new(-1.0), &ap, &mut r)?;

    dot_into_with_scratch(client, &r, &r, &mut rr, &mut scratch)?;
    let rr0 = rr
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
        return Ok(PcgReport {
            converged: initial_residual_norm <= tol,
            iterations: 0,
            residual_norm: initial_residual_norm,
            initial_residual_norm,
        });
    }

    // z_0 = M^{-1} r_0, p_0 = z_0, rho_0 = <r_0, z_0>
    precond.apply(client, &r, &mut z)?;
    p.copy_from(client, &z)?;
    dot_into_with_scratch(client, &r, &z, &mut rho, &mut scratch)?;

    let breakdown_flag = client.create_from_slice(u32::as_bytes(&[0u32]));
    let mut last_residual_norm = initial_residual_norm;

    for iter in 1..=config.max_iters {
        // q = A p
        op.apply(client, &p, &mut ap)?;
        // pap = <p, A p>
        dot_into_with_scratch(client, &p, &ap, &mut pap, &mut scratch)?;
        // alpha = rho / pap (purely on device, records non-positive curvature into breakdown_flag)
        compute_alpha_checked(client, &rho, &pap, &mut alpha, &breakdown_flag);
        // x <- x + alpha * p, r <- r - alpha * ap (fused, purely on device)
        pcg_update_x_r(client, &alpha, &p, &ap, x, &mut r)?;

        let should_check = iter % config.check_interval == 0 || iter == config.max_iters;
        if should_check {
            dot_into_with_scratch(client, &r, &r, &mut rr, &mut scratch)?;
            let reads = client.read(vec![rr.handle().clone(), breakdown_flag.clone()]);
            let broke = *u32::from_bytes(&reads[1]).first().unwrap_or(&0) != 0;
            if broke {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "non-positive curvature (p^T A p <= 0) — matrix is not SPD".to_string(),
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
                return Ok(PcgReport {
                    converged: true,
                    iterations: iter,
                    residual_norm: r_norm,
                    initial_residual_norm,
                });
            }
            if iter == config.max_iters {
                break;
            }
        }

        // z = M^{-1} r
        precond.apply(client, &r, &mut z)?;
        // rho_new = <r, z>
        dot_into_with_scratch(client, &r, &z, &mut rho_new, &mut scratch)?;
        // beta = rho_new / rho (purely on device)
        compute_beta(client, &rho_new, &rho, &mut beta);
        // p <- z + beta * p (fused, purely on device)
        pcg_update_p(client, &beta, &z, &mut p)?;

        // Swap device scalar handles with zero GPU overhead.
        core::mem::swap(&mut rho, &mut rho_new);
    }

    Ok(PcgReport {
        converged: false,
        iterations: config.max_iters,
        residual_norm: last_residual_norm,
        initial_residual_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg_config_default_is_valid() {
        let cfg = PcgConfig::default();
        assert!(cfg.max_iters > 0);
        assert!(cfg.rtol > 0.0);
        assert!(cfg.atol >= 0.0);
        assert!(cfg.check_interval >= 1);
    }

    #[test]
    fn pcg_report_into_result_converts_non_convergence() {
        let ok_report = PcgReport {
            converged: true,
            iterations: 12,
            residual_norm: 1e-9,
            initial_residual_norm: 1.0,
        };
        assert!(ok_report.into_result().is_ok());

        let fail_report = PcgReport {
            converged: false,
            iterations: 100,
            residual_norm: 1e-2,
            initial_residual_norm: 1.0,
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
