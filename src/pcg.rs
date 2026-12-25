//! Preconditioned Conjugate Gradient (PCG) solver, canonical iterative configuration and
//! convergence report types, and lightweight baseline preconditioners.
//!
//! # Contents
//! - [`PcgSolver`] and [`pcg_solve`]: GPU-native Preconditioned Conjugate Gradient for symmetric
//!   positive-definite (SPD) linear systems `A x = b` with device-resident scalars, fused update
//!   kernels, and zero per-solve GPU allocations when reusing [`PcgSolver`].
//! - [`IterativeConfig`] and [`SolveReport`]: Shared configuration and convergence telemetry types
//!   reused across [`PcgSolver`], [`CgnrSolver`](crate::CgnrSolver),
//!   [`BiCgStabSolver`](crate::BiCgStabSolver), [`MinresSolver`](crate::MinresSolver),
//!   [`LsqrSolver`](crate::LsqrSolver), and [`LsmrSolver`](crate::LsmrSolver).
//! - [`IdentityPreconditioner`] and [`JacobiPreconditioner`]: Zero-setup baseline and diagonal
//!   preconditioners with specialized fused fast paths inside [`PcgSolver`].
//!
//! # References
//! - M. R. Hestenes and E. Stiefel (1952), *Methods of Conjugate Gradients for Solving Linear
//!   Systems*, Journal of Research of the National Bureau of Standards, 49(6):409–436.
//! - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Chapters 6 & 9.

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
fn zero_u32_kernel(flag: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        flag[0] = 0u32;
    }
}

/// No-op identity preconditioner (`M = I`, applying `z ← r`).
///
/// # Usage and Pairing
/// Use `IdentityPreconditioner` as an unpreconditioned baseline, for already well-conditioned
/// systems, or when benchmarking the speedup of a stronger preconditioner. It pairs with every
/// Krylov solver in `libresparse` ([`PcgSolver`], [`MinresSolver`](crate::MinresSolver),
/// [`GmresSolver`](crate::GmresSolver), [`FgmresSolver`](crate::FgmresSolver),
/// [`BiCgStabSolver`](crate::BiCgStabSolver), [`IdrsSolver`](crate::IdrsSolver),
/// [`CgnrSolver`](crate::CgnrSolver), [`LsqrSolver`](crate::LsqrSolver),
/// [`LsmrSolver`](crate::LsmrSolver), and [`FcgSolver`](crate::FcgSolver)).
///
/// Because [`Preconditioner::is_identity`] returns `true`, [`PcgSolver`],
/// [`LsqrSolver`](crate::LsqrSolver), and [`LsmrSolver`](crate::LsmrSolver) automatically take
/// fused GPU fast paths that avoid redundant vector copies and extra kernel launches.
#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityPreconditioner;

impl<F: Float + CubeElement> Preconditioner<F> for IdentityPreconditioner {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        z.copy_from(client, r)
    }

    fn apply_mat(
        &self,
        client: &Client,
        r: &crate::dense::DenseMatrix<F>,
        z: &mut crate::dense::DenseMatrix<F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        z.copy_from(client, r)
    }

    #[inline]
    fn is_identity(&self) -> bool {
        true
    }
}

#[cube(launch_unchecked)]
fn invert_diag_kernel<F: Float>(diag: &[F], inv_diag: &mut [F], zero_flag: &mut [u32], n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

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

/// Diagonal (Jacobi) preconditioner `M = diag(A)`, applying `z_i ← r_i / A_{ii}`.
///
/// # Usage and Pairing
/// `JacobiPreconditioner` is the lightest-weight algebraic preconditioner: `O(n)` memory,
/// `O(n)` setup, and a single elementwise multiply per Krylov iteration. It is most effective on
/// diagonally dominant or poorly scaled sparse systems where row/column equilibration accounts for
/// most of the ill-conditioning.
///
/// Pairs with:
/// - [`PcgSolver`] and [`MinresSolver`](crate::MinresSolver) when all diagonal entries satisfy
///   `A_{ii} > 0` (making `M` SPD). Inside [`PcgSolver`], [`Preconditioner::jacobi_inv_diag`]
///   activates a fused GPU update + Jacobi scaling + dot-product kernel.
/// - [`GmresSolver`](crate::GmresSolver), [`FgmresSolver`](crate::FgmresSolver),
///   [`BiCgStabSolver`](crate::BiCgStabSolver), and [`IdrsSolver`](crate::IdrsSolver) for general
///   non-symmetric systems with nonzero diagonal.
/// - [`CgnrSolver`](crate::CgnrSolver), [`LsqrSolver`](crate::LsqrSolver), and
///   [`LsmrSolver`](crate::LsmrSolver) when constructed from the diagonal of `Aᵀ A + D²`.
///
/// For coupled multi-DOF systems (elasticity, bundle adjustment) or elliptic PDEs where diagonal
/// scaling is insufficient, prefer [`BlockJacobiPreconditioner`](crate::BlockJacobiPreconditioner),
/// [`Ic0Preconditioner`](crate::Ic0Preconditioner), [`Ilu0Preconditioner`](crate::Ilu0Preconditioner),
/// or [`AmgPreconditioner`](crate::AmgPreconditioner).
///
/// # References
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 9.2.
pub struct JacobiPreconditioner<F: Float> {
    inv_diag: DeviceVec<F>,
}

impl<F: Float> JacobiPreconditioner<F> {
    /// Construct a Jacobi preconditioner directly from a pre-computed device inverse-diagonal
    /// vector `d_inv` where `d_inv[i] = 1 / M_{ii}`.
    ///
    /// # Parameters
    /// - `inv_diag`: Device vector containing the pre-inverted diagonal entries `1 / M_{ii}`.
    ///
    /// # Returns
    /// A [`JacobiPreconditioner`] wrapping `inv_diag` with zero GPU launches or copies.
    pub fn from_inv_diagonal(inv_diag: DeviceVec<F>) -> Self {
        Self { inv_diag }
    }

    /// Borrow the underlying device inverse-diagonal vector `1 / M_{ii}`.
    ///
    /// # Returns
    /// Shared reference to the stored [`DeviceVec`] of inverse diagonal entries.
    #[inline]
    pub fn inv_diagonal(&self) -> &DeviceVec<F> {
        &self.inv_diag
    }
}

impl<F: Float + CubeElement> JacobiPreconditioner<F> {
    /// Extract the main diagonal of a square [`CsrMatrix`] and invert it on the device to form
    /// `M⁻¹ = diag(A)⁻¹`.
    ///
    /// # Algorithm
    /// Calls [`CsrMatrix::extract_diagonal`] on the GPU and delegates elementwise inversion and
    /// zero-diagonal checking to [`Self::from_diagonal`].
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 9.2.
    ///
    /// # Parameters
    /// - `client`: Compute client used to launch diagonal extraction and inversion kernels.
    /// - `a`: Square sparse matrix `A` in CSR format whose diagonal entries must all be nonzero.
    ///
    /// # Returns
    /// A [`JacobiPreconditioner`] storing `1 / A_{ii}` on the device.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (from diagonal extraction).
    /// - [`LibreSparseError::NumericalBreakdown`] if any diagonal entry is zero (or missing).
    /// - [`LibreSparseError::DeviceError`] if reading back the zero-diagonal status flag fails.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        let diag = a.extract_diagonal(client)?;
        Self::from_diagonal(client, &diag)
    }

    /// Build a Jacobi preconditioner by inverting a device diagonal vector `diag` on the GPU.
    ///
    /// # Algorithm
    /// Launches a 1-D GPU kernel that computes `inv_diag[i] = 1 / diag[i]` for every `i < n` and
    /// sets a device flag if any entry equals zero, then reads back the 4-byte flag to validate
    /// non-singularity.
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 9.2.
    ///
    /// # Parameters
    /// - `client`: Compute client used to allocate `inv_diag` and run the inversion kernel.
    /// - `diag`: Device vector containing diagonal entries `M_{ii}` of length `n`.
    ///
    /// # Returns
    /// A [`JacobiPreconditioner`] storing `1 / diag[i]` on the device (or an empty vector if
    /// `diag.len() == 0`).
    ///
    /// # Errors
    /// - [`LibreSparseError::NumericalBreakdown`] if any entry `diag[i] == 0`.
    /// - [`LibreSparseError::DeviceError`] if reading back the zero-diagonal status flag fails.
    pub fn from_diagonal(client: &Client, diag: &DeviceVec<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_diagonal")?;
        let n = diag.len();
        let inv_diag = DeviceVec::uninit(client, n);
        if n == 0 {
            return Ok(Self { inv_diag });
        }

        let flag_handle = client.create_from_slice(u32::as_bytes(&[0u32]));
        let (cube_count, cube_dim) = launch_config_1d(n);
        unsafe {
            invert_diag_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                diag.as_array_arg(),
                inv_diag.as_array_arg(),
                BufferArg::from_raw_parts(flag_handle.clone(), 1),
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

impl<F: Float + CubeElement> Preconditioner<F> for JacobiPreconditioner<F> {
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        hadamard_mul(client, &self.inv_diag, r, z)
    }

    fn apply_mat(
        &self,
        client: &Client,
        r: &crate::dense::DenseMatrix<F>,
        z: &mut crate::dense::DenseMatrix<F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        crate::dense::dense_scale_rows_vec(client, &self.inv_diag, r, z)
    }

    #[inline]
    fn jacobi_inv_diag(&self) -> Option<&DeviceVec<F>> {
        Some(&self.inv_diag)
    }
}

/// Canonical stopping and monitoring configuration shared across iterative linear solvers.
///
/// Used by [`PcgSolver`] / [`pcg_solve`], [`CgnrSolver`](crate::CgnrSolver) /
/// [`cgnr_solve`](crate::cgnr_solve), [`BiCgStabSolver`](crate::BiCgStabSolver) /
/// [`bicgstab_solve`](crate::bicgstab_solve), [`MinresSolver`](crate::MinresSolver) /
/// [`minres_solve`](crate::minres_solve), [`LsqrSolver`](crate::LsqrSolver) /
/// [`lsqr_solve`](crate::lsqr_solve), and [`LsmrSolver`](crate::LsmrSolver) /
/// [`lsmr_solve`](crate::lsmr_solve).
///
/// Solvers stop once the Euclidean residual satisfies `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)` (or the
/// corresponding normal-equation gradient tolerance for inconsistent least-squares problems in
/// LSQR/LSMR), or after `max_iters` iterations.
#[derive(Debug, Clone, Copy)]
pub struct IterativeConfig {
    /// Maximum number of Krylov iterations allowed (default: `1_000`). Setting `0` returns
    /// immediately after evaluating the initial residual norm.
    pub max_iters: usize,
    /// Relative residual tolerance: converges when `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`. Must be
    /// finite and `≥ 0.0` (default: `1e-8`).
    pub rtol: f64,
    /// Absolute residual tolerance floor: converges when `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
    /// Useful when `‖b‖₂ ≈ 0` or a fixed physical accuracy floor is required. Must be finite and
    /// `≥ 0.0` (default: `0.0`).
    pub atol: f64,
    /// Number of iterations between host convergence/breakdown checks in solvers with
    /// device-resident inner loops ([`PcgSolver`], [`CgnrSolver`](crate::CgnrSolver), and
    /// [`LsqrSolver`](crate::LsqrSolver)). Larger values amortize GPU-to-host synchronization
    /// latency at the cost of up to `check_interval - 1` extra iterations. Must be `≥ 1`
    /// (default: `10`).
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

/// Convergence telemetry returned by all iterative linear solvers.
///
/// Returned by [`PcgSolver`], [`CgnrSolver`](crate::CgnrSolver),
/// [`BiCgStabSolver`](crate::BiCgStabSolver), [`GmresSolver`](crate::GmresSolver),
/// [`MinresSolver`](crate::MinresSolver), [`LsqrSolver`](crate::LsqrSolver),
/// [`LsmrSolver`](crate::LsmrSolver), [`FgmresSolver`](crate::FgmresSolver),
/// [`FcgSolver`](crate::FcgSolver), and [`IdrsSolver`](crate::IdrsSolver) (and their convenience
/// functions). Reaching `max_iters` without satisfying the tolerance returns `Ok(SolveReport)`
/// with `converged == false` so callers can inspect the achieved residual; call
/// [`Self::into_result`] to treat non-convergence as an error.
#[must_use = "check report.converged or call .into_result()?"]
#[derive(Debug, Clone, Copy)]
pub struct SolveReport {
    /// `true` if the configured stopping tolerance was satisfied before exceeding `max_iters`.
    pub converged: bool,
    /// Total number of Krylov iterations (or matrix-vector products for IDR(s)) executed.
    pub iterations: usize,
    /// Final Euclidean residual norm `‖r_k‖₂` (or normal-equation gradient norm
    /// `‖Aᵀ r_k - D² x_k‖₂` for LSQR/LSMR).
    pub residual_norm: f64,
    /// Initial Euclidean residual norm `‖b - A x_0‖₂` (or initial normal-equation gradient norm
    /// for LSQR/LSMR) before any Krylov steps.
    pub initial_residual_norm: f64,
    /// Final relative residual norm `‖r_k‖₂ / ‖b‖₂` (or `‖r_k‖₂` when `‖b‖₂ == 0`; relative to
    /// `‖Aᵀ b‖₂` for LSQR/LSMR).
    pub relative_residual: f64,
}

impl SolveReport {
    /// Convert a non-converged report into [`LibreSparseError::NonConvergence`].
    ///
    /// # Returns
    /// `Ok(self)` if `self.converged` is `true`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::NonConvergence`] carrying `self.iterations` and
    /// `self.residual_norm` if `self.converged` is `false`.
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

/// Workspace-reusable Preconditioned Conjugate Gradient (**PCG**) solver for symmetric
/// positive-definite (SPD) linear systems `A x = b`.
///
/// # Usage and Pairing
/// `PcgSolver` is the method of choice for large sparse **SPD** systems—such as Poisson and
/// elliptic PDE discretizations, linear elasticity stiffness matrices, graph Laplacians,
/// covariance/Gaussian process systems, and SPD Newton/interior-point steps.
///
/// Must be paired with a **fixed, symmetric positive-definite (SPD)** preconditioner `M`, such as:
/// - [`IdentityPreconditioner`] or [`JacobiPreconditioner`] (positive diagonal) — both trigger
///   fused GPU update + preconditioning + dot-product fast paths inside [`Self::solve`].
/// - [`BlockJacobiPreconditioner`](crate::BlockJacobiPreconditioner) for coupled multi-DOF blocks.
/// - [`Ic0Preconditioner`](crate::Ic0Preconditioner),
///   [`IckPreconditioner`](crate::IckPreconditioner),
///   [`ParIc0Preconditioner`](crate::ParIc0Preconditioner), or
///   [`BsrIc0Preconditioner`](crate::BsrIc0Preconditioner) for incomplete Cholesky preconditioning.
/// - Symmetric V-cycle or W-cycle [`AmgPreconditioner`](crate::AmgPreconditioner) for elliptic
///   PDEs.
///
/// For SPD systems with **variable or nonlinear** preconditioners (e.g., AMG K-cycles or inner
/// Krylov solvers), use [`FcgSolver`](crate::FcgSolver). For **symmetric indefinite** systems,
/// use [`MinresSolver`](crate::MinresSolver). For **general non-symmetric** systems, use
/// [`GmresSolver`](crate::GmresSolver), [`BiCgStabSolver`](crate::BiCgStabSolver), or
/// [`IdrsSolver`](crate::IdrsSolver).
///
/// Pre-allocates all GPU working vectors, reduction scratch buffers, and device-resident scalars
/// once in [`PcgSolver::new`] so repeated calls to [`PcgSolver::solve`] (e.g., inside nonlinear
/// optimization, time-stepping, or interior-point loops) perform **zero GPU allocations**.
///
/// # References
/// - M. R. Hestenes and E. Stiefel (1952), *Methods of Conjugate Gradients for Solving Linear
///   Systems*, Journal of Research of the National Bureau of Standards, 49(6):409–436.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Chapters 6 & 9.
pub struct PcgSolver<F: Float> {
    dim: usize,
    scratch: DotScratch<F>,
    r: DeviceVec<F>,
    z: DeviceVec<F>,
    p: DeviceVec<F>,
    ap: DeviceVec<F>,
    rho: DeviceScalar<F>,
    rho_new: DeviceScalar<F>,
    pap: DeviceScalar<F>,
    rr: DeviceScalar<F>,
    bb: DeviceScalar<F>,
    breakdown_flag: Handle,
}

impl<F: Float + CubeElement> PcgSolver<F> {
    /// Allocate a reusable PCG GPU workspace for `n × n` linear systems.
    ///
    /// # Parameters
    /// - `client`: Compute client used to allocate working vectors, dot-product reduction scratch,
    ///   and device-resident scalar buffers.
    /// - `n`: System dimension (`op.nrows()`).
    ///
    /// # Returns
    /// An initialized [`PcgSolver`] ready for zero-allocation calls to [`Self::solve`].
    pub fn new(client: &Client, n: usize) -> Self {
        Self {
            dim: n,
            scratch: DotScratch::<F>::new(client, n),
            r: DeviceVec::<F>::uninit(client, n),
            z: DeviceVec::<F>::uninit(client, n),
            p: DeviceVec::<F>::uninit(client, n),
            ap: DeviceVec::<F>::uninit(client, n),
            rho: DeviceScalar::<F>::uninit(client),
            rho_new: DeviceScalar::<F>::uninit(client),
            pap: DeviceScalar::<F>::uninit(client),
            rr: DeviceScalar::<F>::uninit(client),
            bb: DeviceScalar::<F>::uninit(client),
            breakdown_flag: client.create_from_slice(u32::as_bytes(&[0u32])),
        }
    }

    /// Problem dimension `n` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected system size `n` for `op`, `b`, and `x`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl<F: Float + CubeElement + num_traits::Float> PcgSolver<F> {
    /// Solve the symmetric positive-definite linear system `A x = b` reusing this workspace with
    /// **zero GPU allocations**.
    ///
    /// # Algorithm
    /// Implements the Hestenes–Stiefel Preconditioned Conjugate Gradient recurrence for
    /// `M⁻¹ A x = M⁻¹ b`:
    ///
    /// - `r_0 = b - A x_0`, `z_0 = M⁻¹ r_0`, `p_0 = z_0`, `ρ_0 = ⟨r_0, z_0⟩`
    /// - `α_k = ρ_k / ⟨p_k, A p_k⟩`
    /// - `x_{k+1} = x_k + α_k p_k`, `r_{k+1} = r_k - α_k A p_k`
    /// - `z_{k+1} = M⁻¹ r_{k+1}`, `ρ_{k+1} = ⟨r_{k+1}, z_{k+1}⟩`
    /// - `β_k = ρ_{k+1} / ρ_k`, `p_{k+1} = z_{k+1} + β_k p_k`
    ///
    /// All step scalars (`ρ_k`, `ρ_{k+1}`, `⟨p_k, A p_k⟩`) remain resident in device memory across
    /// iterations. When `op.as_csr()` returns `Some`, `q = A p` and `⟨p, q⟩` are fused into a
    /// single SpMV+dot launch; when `precond` is identity or Jacobi, the `x`/`r` update,
    /// preconditioning, and `ρ_{k+1}` reduction are fused. Convergence (`‖r_k‖₂ ≤ max(atol,
    /// rtol · ‖b‖₂)`) and non-SPD breakdown (`⟨p_k, A p_k⟩ ≤ 0`) are checked on the host every
    /// `config.check_interval` iterations (and on `config.max_iters`).
    ///
    /// # References
    /// - M. R. Hestenes and E. Stiefel (1952), *Methods of Conjugate Gradients for Solving Linear
    ///   Systems*, Journal of Research of the National Bureau of Standards, 49(6):409–436.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Chapters 6 & 9.
    ///
    /// # Parameters
    /// - `client`: Compute client used to launch GPU kernels and read convergence checks.
    /// - `op`: Symmetric positive-definite `n × n` linear operator `A` implementing
    ///   [`LinearOperator`].
    /// - `precond`: Fixed SPD preconditioner `M` implementing [`Preconditioner`].
    /// - `b`: Right-hand side vector of length `n` on the device.
    /// - `x`: Initial guess vector of length `n` on entry; overwritten in-place with the computed
    ///   solution on exit.
    /// - `config`: Iteration budget, relative/absolute tolerances, and host check interval.
    ///
    /// # Returns
    /// A [`SolveReport`] reporting convergence status, iterations executed, and Euclidean residual
    /// norms (`converged == true` immediately if `n == 0` or `‖r_0‖₂ ≤ max(atol, rtol · ‖b‖₂)`).
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::DimensionMismatch`] if `op.nrows()`, `b.len()`, `x.len()`, or a
    ///   Jacobi inverse-diagonal vector length does not match `self.dim`.
    /// - [`LibreSparseError::NumericalBreakdown`] if `‖b‖₂²` or `‖r_k‖₂²` is non-finite/negative
    ///   or non-positive curvature `⟨p_k, A p_k⟩ ≤ 0` is detected (indicating `A` is not SPD).
    /// - [`LibreSparseError::DeviceError`] or errors propagated from `op.apply` / `precond.apply`.
    pub fn solve<Op, P>(
        &mut self,
        client: &Client,
        op: &Op,
        precond: &P,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        Op: LinearOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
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
        let bb_host = self.bb.to_host(client)?.to_f64().ok_or_else(|| {
            LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: "failed to convert ||b||^2 to f64".to_string(),
            }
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
        let rr0 = self.rr.to_host(client)?.to_f64().ok_or_else(|| {
            LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: "failed to convert ||r_0||^2 to f64".to_string(),
            }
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
            zero_u32_kernel::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(self.breakdown_flag.clone(), 1),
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
                dot_into_with_scratch(client, &self.p, &self.ap, &mut self.pap, &mut self.scratch)?;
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
                let reads = client
                    .read(vec![self.rr.handle().clone(), self.breakdown_flag.clone()])
                    .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
                let rr_val = *F::from_bytes(&reads[0]).first().ok_or_else(|| {
                    LibreSparseError::DeviceError("short residual norm read".to_string())
                })?;
                let rr_host = rr_val.to_f64().unwrap_or(f64::NAN);
                let broke = *u32::from_bytes(&reads[1]).first().unwrap_or(&0) != 0;

                // If PCG already converged before this `check_interval` tick, `p^T A p` may
                // underflow to 0 in `f32` (with `alpha = 0`, leaving `x` and `r` intact). Accept
                // convergence when the finite residual is already within `tol`.
                if rr_host.is_finite() && rr_host >= 0.0 {
                    let r_norm = rr_host.sqrt();
                    last_residual_norm = r_norm;
                    if r_norm <= tol {
                        let rel = if b_norm > 0.0 {
                            r_norm / b_norm
                        } else {
                            r_norm
                        };
                        return Ok(SolveReport {
                            converged: true,
                            iterations: iter,
                            residual_norm: r_norm,
                            initial_residual_norm,
                            relative_residual: rel,
                        });
                    }
                }
                if broke {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "non-positive curvature (p^T A p <= 0) — matrix is not SPD"
                            .to_string(),
                    });
                }
                if !rr_host.is_finite() || rr_host < 0.0 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: format!(
                            "non-finite or negative ||r||^2 ({rr_host}) — matrix may not be SPD"
                        ),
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

/// Solves a symmetric positive-definite (SPD) linear system `A x = b` using Preconditioned
/// Conjugate Gradient (PCG).
///
/// Convenience one-shot wrapper around [`PcgSolver::new`] and [`PcgSolver::solve`]. For
/// repeated solves of the same dimension `n` (such as time-stepping loops or nonlinear
/// Newton iterations), construct a [`PcgSolver`] once to reuse its GPU workspace with zero
/// allocations per solve.
///
/// # Algorithm
///
/// Runs the standard Hestenes–Stiefel PCG iteration on the SPD operator `A` with SPD
/// preconditioner `M` (solving `M⁻¹ A x = M⁻¹ b` implicitly in the `M`-inner product):
///
/// - Uses device-resident scalars (`ρ`, `ρ_new`, `pᵀ q`, `‖r‖₂²`) and fused vector update
///   kernels so that each iteration requires zero host synchronization except every
///   `config.check_interval` steps (and on the final iteration).
/// - Checks stopping criterion `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)` in the unpreconditioned
///   Euclidean norm and returns early with `iterations == 0` when `n == 0` or the initial
///   guess already satisfies the tolerance.
/// - Detects loss of positive definiteness (`pᵀ A p ≤ 0` or non-finite residual norms) and
///   reports [`LibreSparseError::NumericalBreakdown`].
///
/// # References
///
/// - M. R. Hestenes and E. Stiefel, *"Methods of Conjugate Gradients for Solving Linear
///   Systems"*, Journal of Research of the National Bureau of Standards, 49(6):409–436, 1952.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM, 2003,
///   Algorithm 9.1 (Preconditioned Conjugate Gradient).
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate temporary workspace and launch kernels.
/// - `op`: Symmetric positive-definite [`LinearOperator`] representing `A` (`n × n`).
/// - `precond`: Symmetric positive-definite [`Preconditioner`] approximating `A⁻¹` (e.g.,
///   [`IdentityPreconditioner`], [`JacobiPreconditioner`], [`crate::BlockJacobiPreconditioner`],
///   [`crate::Ic0Preconditioner`], [`crate::IckPreconditioner`], or [`crate::AmgPreconditioner`]).
/// - `b`: Right-hand side device vector of length `n`.
/// - `x`: Initial guess on entry; overwritten in place with the approximate solution on exit.
/// - `config`: Stopping tolerances, iteration limit, and residual check cadence
///   ([`IterativeConfig`]).
///
/// # Returns
///
/// A [`SolveReport`] containing convergence status, iteration count, and initial/final/relative
/// Euclidean residual norms. If `n == 0`, returns immediately with `converged = true` and
/// `iterations = 0`. Reaching `config.max_iters` without convergence returns
/// `Ok(SolveReport { converged: false, .. })`; call [`SolveReport::into_result`] if you want
/// non-convergence converted to [`LibreSparseError::NonConvergence`].
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or `x.len() != op.nrows()`,
///   or if `op`/`precond` reject the vector lengths.
/// - [`LibreSparseError::NumericalBreakdown`] if non-positive curvature `pᵀ A p ≤ 0` or a
///   non-finite residual norm is encountered (indicating `A` or `M` is not SPD).
/// - [`LibreSparseError::DeviceError`] if a device scalar readback fails.
pub fn pcg_solve<F, Op, P>(
    client: &Client,
    op: &Op,
    precond: &P,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    Op: LinearOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "pcg_solve")?;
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
    let mut solver = PcgSolver::<F>::new(client, n);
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
