//! Shift-and-Invert spectral transformation operators and interior sparse eigensolvers.
//!
//! Standard Krylov methods converge rapidly to extremal eigenvalues but slowly to interior or
//! tightly clustered eigenvalues. Applying the shift-and-invert spectral transformation
//! `M = (A - σ B)⁻¹ B` (or `(A - σ I)⁻¹` when `B = I`) maps eigenvalues `λ` of `A x = λ B x`
//! closest to the target shift `σ` to the largest-magnitude, well-separated eigenvalues
//! `μ = 1 / (λ - σ)` of `M` while preserving the exact eigenvectors `x`.
//!
//! # Solvers & Operators
//! - **Symmetric interior / buckling / vibration modes** ([`ShiftInvertSymOperator`],
//!   [`shift_invert_sym_eig`], [`shift_invert_sym_eig_with_operator`]):
//!   Factorizes the shifted symmetric indefinite matrix `(A - σ B)` via GPU [`SparseLdlt`]
//!   (exposing exact Sylvester [`Inertia`] for eigenvalue counting in intervals `[σ₁, σ₂]`),
//!   coupled with `B`-inner-product Thick-Restart Lanczos ([`lanczos_eig_b_inner`]).
//! - **Non-symmetric interior modes** ([`ShiftInvertNonSymOperator`],
//!   [`shift_invert_nonsym_eig`], [`shift_invert_nonsym_eig_with_operator`]):
//!   Factorizes `(A - σ B)` via GPU [`SparseLu`], coupled with Krylov–Schur Arnoldi
//!   ([`arnoldi_eig`]), recovering both real and complex-conjugate interior eigenpairs near `σ`.
//!
//! # References
//! - Ericsson, T., & Ruhe, A. (1980). The spectral transformation Lanczos method for the
//!   numerical solution of large sparse generalized symmetric eigenvalue problems. *Mathematics
//!   of Computation*, 35(152), 1251–1268.
//! - Saad, Y. (2011). *Numerical Methods for Large Eigenvalue Problems* (2nd ed.), §8.3. SIAM.
//! - Lehoucq, R. B., Sorensen, D. C., & Yang, C. (1998). *ARPACK Users' Guide*. SIAM.

use std::sync::Mutex;

use cubecl::prelude::*;

use crate::blas1::{axpy, dot, nrm2, scal};
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::krylov_eigen::{ArnoldiConfig, LanczosConfig, arnoldi_eig, lanczos_eig_b_inner};
use crate::ordering::Ordering;
use crate::sparse_ldlt::{Inertia, LdltConfig, SparseLdlt};
use crate::sparse_lu::{SparseLu, SparseLuConfig};
use crate::spectral_common::{
    EigenTarget, NonSymEigenResult, NonSymEigenTarget, SparseEigenResult, f64_to_scalar,
    gather_dense_cols, scalar_eps,
};
use crate::spgemm::csr_geam;
use crate::spmm::csr_spmm;
use crate::spmv::csr_spmv;
use crate::traits::LinearOperator;
use crate::types::{CsrMatrix, DeviceVec};

/// Construct an `n x n` sparse identity matrix on GPU in sorted CSR format.
fn sparse_identity<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    n: usize,
) -> Result<CsrMatrix<R, F>> {
    let row_ptr: Vec<i32> = (0..=n).map(|i| i as i32).collect();
    let col_ind: Vec<i32> = (0..n).map(|i| i as i32).collect();
    let values = vec![F::new(1.0); n];
    CsrMatrix::from_host(client, n, n, &row_ptr, &col_ind, &values)
}

/// Build the shifted sparse CSR matrix `A - sigma * B` (or `A - sigma * I` when `b` is `None`).
fn build_shifted_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: Option<&CsrMatrix<R, F>>,
    sigma: f64,
) -> Result<CsrMatrix<R, F>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "shift-and-invert (A must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if let Some(b_mat) = b {
        if b_mat.nrows() != n || b_mat.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "shift-and-invert (B must match A dimensions)",
                expected: n,
                actual: b_mat.nrows(),
            });
        }
        csr_geam(client, F::new(1.0), a, f64_to_scalar(-sigma), b_mat)
    } else if sigma == 0.0 {
        let eye = sparse_identity::<R, F>(client, n)?;
        csr_geam(client, F::new(1.0), a, F::new(0.0), &eye)
    } else {
        let eye = sparse_identity::<R, F>(client, n)?;
        csr_geam(client, F::new(1.0), a, f64_to_scalar(-sigma), &eye)
    }
}

// ============================================================================
// Symmetric Shift-and-Invert Operator & Solver (SparseLdlt + Lanczos)
// ============================================================================

/// Configuration for [`shift_invert_sym_eig`] and [`shift_invert_sym_eig_with_operator`].
///
/// Configures the target shift `σ`, number of interior symmetric eigenpairs, inner Lanczos
/// parameters, and the underlying sparse symmetric indefinite [`SparseLdlt`] factorization.
#[derive(Debug, Clone)]
pub struct ShiftInvertSymConfig {
    /// Number of eigenvalues closest to [`Self::sigma`] to compute (`1 <= k <= n`).
    pub num_eigenvalues: usize,
    /// Real spectral shift `σ`. Eigenvalues `λ` closest to `σ` are mapped to the largest-magnitude
    /// eigenvalues `μ = 1 / (λ - σ)` of `(A - σ B)⁻¹ B`. Avoid choosing `σ` identically equal to
    /// an eigenvalue so `(A - σ B)` remains nonsingular.
    pub sigma: f64,
    /// Optional Krylov subspace dimension `m` passed to [`LanczosConfig::ncv`].
    pub ncv: Option<usize>,
    /// Relative residual convergence tolerance on the original eigenproblem:
    /// `‖A xⱼ - λⱼ B xⱼ‖₂ ≤ tol_eff · (1 + |λⱼ|)` (where `tol_eff = max(tol, 8 · ε)`).
    pub tol: f64,
    /// Maximum number of Thick-Restart Lanczos cycles.
    pub max_restarts: usize,
    /// Fill-reducing permutation ordering for the [`SparseLdlt`] factorization of `(A - σ B)`.
    pub ordering: Ordering,
    /// [`SparseLdlt`] Bunch–Kaufman pivoting and supernode configuration.
    pub ldlt_config: LdltConfig,
    /// Deterministic PRNG seed for the inner Lanczos starting vector.
    pub seed: u64,
}

impl Default for ShiftInvertSymConfig {
    fn default() -> Self {
        Self {
            num_eigenvalues: 6,
            sigma: 0.0,
            ncv: None,
            tol: 1.0e-8,
            max_restarts: 100,
            ordering: Ordering::Amd,
            ldlt_config: LdltConfig::default(),
            seed: 0x6a09_e667_f3bc_c908,
        }
    }
}

/// Reusable symmetric shift-and-invert linear operator `M = (A - σ B)⁻¹ B` (or `(A - σ I)⁻¹`
/// when `B` is `None`), backed by a factored GPU [`SparseLdlt`].
///
/// Designed for computing interior eigenvalues, structural vibration modes (`K φ = ω² M φ`),
/// finite-element buckling loads, and quantum excited states near a target energy `σ`. Implements
/// [`LinearOperator`] (including BLAS-3 [`LinearOperator::apply_mat`] via [`SparseLdlt::solve_mat`])
/// so it can be passed directly to [`shift_invert_sym_eig_with_operator`], [`lanczos_eig_b_inner`],
/// or custom iterative pipelines. Also exposes exact Sylvester [`Inertia`] of `(A - σ B)` for
/// spectrum slicing (counting how many eigenvalues lie in any interval `[σ₁, σ₂]`).
pub struct ShiftInvertSymOperator<'a, R: Runtime, F: Float + CubeElement> {
    n: usize,
    sigma: f64,
    b: Option<&'a CsrMatrix<R, F>>,
    solver: Mutex<SparseLdlt<R, F>>,
    inertia: Inertia,
}

impl<'a, R: Runtime, F: Float + CubeElement + num_traits::Float> ShiftInvertSymOperator<'a, R, F> {
    /// Form the shifted sparse matrix `(A - σ B)` (or `(A - σ I)` when `b` is `None`), perform
    /// symbolic fill-reducing analysis, and compute its GPU symmetric indefinite `L D Lᵀ`
    /// factorization.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to form the shifted matrix and run [`SparseLdlt`].
    /// - `a`: Symmetric square `n × n` sparse [`CsrMatrix`] on device.
    /// - `b`: Optional symmetric positive-definite `n × n` mass matrix [`CsrMatrix`] (`None` for
    ///   standard problem `A x = λ x`).
    /// - `sigma`: Real spectral shift `σ`.
    /// - `ordering`: Fill-reducing permutation ([`Ordering`]) for [`SparseLdlt`].
    /// - `ldlt_config`: Pivoting and supernode configuration ([`LdltConfig`]).
    ///
    /// # Returns
    /// A factored [`ShiftInvertSymOperator`] ready for repeated `apply` / `apply_mat` solves and
    /// Sylvester inertia inspection.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b` does not match `a`'s
    ///   dimensions.
    /// - Propagates [`SparseLdlt`] symbolic/numeric factorization errors (e.g.,
    ///   [`LibreSparseError::SingularMatrix`] if `σ` hits an exact eigenvalue or `(A - σ B)` is
    ///   numerically singular).
    ///
    /// # References
    /// - Ericsson, T., & Ruhe, A. (1980). The spectral transformation Lanczos method.
    ///   *Mathematics of Computation*, 35(152), 1251–1268.
    pub fn new(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: Option<&'a CsrMatrix<R, F>>,
        sigma: f64,
        ordering: Ordering,
        ldlt_config: LdltConfig,
    ) -> Result<Self> {
        let shifted = build_shifted_csr(client, a, b, sigma)?;
        let mut solver =
            SparseLdlt::analyze_csr_with_config(client, &shifted, ordering, ldlt_config)?;
        solver.factorize(client, &shifted)?;
        let inertia = solver.inertia();
        Ok(Self {
            n: a.nrows(),
            sigma,
            b,
            solver: Mutex::new(solver),
            inertia,
        })
    }

    /// Return the real spectral shift `σ` used to construct this operator.
    #[inline]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Return the exact Sylvester [`Inertia`] `(n_pos, n_neg, n_zero)` of `(A - σ B)`.
    ///
    /// By Sylvester's Law of Inertia, when `B` is symmetric positive definite, `inertia().n_neg`
    /// equals the exact number of eigenvalues of `A x = λ B x` strictly less than `σ`. Evaluating
    /// inertia at two shifts `σ₁ < σ₂` yields the exact eigenvalue count in `[σ₁, σ₂)` as
    /// `inertia(σ₂).n_neg - inertia(σ₁).n_neg`.
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LinearOperator<R, F>
    for ShiftInvertSymOperator<'_, R, F>
{
    fn nrows(&self) -> usize {
        self.n
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let mut solver = self
            .solver
            .lock()
            .map_err(|_| LibreSparseError::InvalidConfig("SparseLdlt mutex poisoned".into()))?;
        if let Some(b_mat) = self.b {
            let mut tmp = DeviceVec::<R, F>::zeros(client, self.n);
            csr_spmv(client, F::new(1.0), b_mat, x, F::new(0.0), &mut tmp)?;
            solver.solve(client, &tmp, y)
        } else {
            solver.solve(client, x, y)
        }
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        let mut solver = self
            .solver
            .lock()
            .map_err(|_| LibreSparseError::InvalidConfig("SparseLdlt mutex poisoned".into()))?;
        if let Some(b_mat) = self.b {
            let mut tmp = DenseMatrix::<R, F>::zeros(client, self.n, x.ncols());
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                b_mat,
                x,
                F::new(0.0),
                &mut tmp,
            )?;
            solver.solve_mat(client, &tmp, y)
        } else {
            solver.solve_mat(client, x, y)
        }
    }
}

/// Compute `k` interior eigenvalues of a symmetric standard (`A x = λ x`) or generalized
/// (`A x = λ B x`, `B` SPD) sparse matrix closest to real shift `config.sigma` via
/// **Shift-and-Invert Thick-Restart Lanczos** backed by GPU [`SparseLdlt`].
///
/// Eigenvalues are returned sorted in ascending order of `|λⱼ - σ|`, with exact original-problem
/// residuals `‖A xⱼ - λⱼ B xⱼ‖₂`.
///
/// # Algorithm
/// 1. Constructs a [`ShiftInvertSymOperator`] by assembling `(A - σ B)` and computing its sparse
///    symmetric indefinite `L D Lᵀ` factorization on GPU.
/// 2. Delegates to [`shift_invert_sym_eig_with_operator`], which runs `B`-inner-product
///    Thick-Restart Lanczos ([`lanczos_eig_b_inner`]) targeting [`EigenTarget::LargestMagnitude`]
///    on `M = (A - σ B)⁻¹ B`, maps transformed eigenvalues back via exact Rayleigh quotients
///    `(xᵀ A x) / (xᵀ B x)` (with `σ + 1 / μ` fallback), and sorts by `|λ - σ|`.
///
/// # Parameters
/// - `client`: CubeCL compute client used for sparse factorization, Lanczos iterations, and
///   residual evaluation.
/// - `a`: Symmetric square `n × n` sparse [`CsrMatrix`] on device.
/// - `b`: Optional symmetric positive-definite `n × n` mass matrix [`CsrMatrix`] (`None` for
///   standard problem `A x = λ x`).
/// - `config`: Shift-and-invert configuration ([`ShiftInvertSymConfig`]) specifying
///   `num_eigenvalues`, `sigma`, `ncv`, `tol`, `max_restarts`, `ordering`, `ldlt_config`, and
///   `seed`.
///
/// # Returns
/// A [`SparseEigenResult`] containing the `k` eigenvalues closest to `config.sigma` (sorted by
/// ascending `|λⱼ - σ|`), `B`-orthonormal eigenvectors `X` (`Xᵀ B X = Iₖ`, or `Xᵀ X = Iₖ` when
/// `b` is `None`), exact residuals `‖A xⱼ - λⱼ B xⱼ‖₂`, and convergence statistics.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b` does not match `a`'s
///   dimensions.
/// - [`LibreSparseError::InvalidConfig`] if `num_eigenvalues == 0` or `num_eigenvalues > n`.
/// - Propagates [`SparseLdlt`] factorization errors (e.g., [`LibreSparseError::SingularMatrix`]
///   if `σ` coincides with an eigenvalue of `(A, B)`).
///
/// # References
/// - Ericsson, T., & Ruhe, A. (1980). The spectral transformation Lanczos method for the
///   numerical solution of large sparse generalized symmetric eigenvalue problems. *Mathematics
///   of Computation*, 35(152), 1251–1268.
/// - Saad, Y. (2011). *Numerical Methods for Large Eigenvalue Problems* (2nd ed.), §8.3. SIAM.
pub fn shift_invert_sym_eig<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: Option<&CsrMatrix<R, F>>,
    config: &ShiftInvertSymConfig,
) -> Result<SparseEigenResult<R, F>> {
    let op = ShiftInvertSymOperator::new(
        client,
        a,
        b,
        config.sigma,
        config.ordering.clone(),
        config.ldlt_config,
    )?;
    shift_invert_sym_eig_with_operator(client, a, b, &op, config)
}

/// Compute `k` interior symmetric eigenpairs near `op.sigma()` using an already-factored
/// [`ShiftInvertSymOperator`].
///
/// Identical to [`shift_invert_sym_eig`] except it reuses an existing `L D Lᵀ` factorization of
/// `(A - σ B)`, allowing callers to inspect [`ShiftInvertSymOperator::inertia`] beforehand (for
/// spectrum slicing) or run multiple Lanczos solves against the same shift without re-factorizing.
///
/// # Algorithm
/// Runs [`lanczos_eig_b_inner`] on `op` targeting [`EigenTarget::LargestMagnitude`] with tightened
/// inner tolerance (`0.02 * eff_tol`, floored at `4 · ε`) to compensate for back-transformation
/// residual amplification, recovers original eigenvalues via exact Rayleigh quotients
/// `(xᵀ A x) / (xᵀ B x)`, evaluates exact residuals `‖A xⱼ - λⱼ B xⱼ‖₂`, and sorts eigenpairs in
/// ascending order of `|λⱼ - σ|`.
///
/// # Parameters
/// - `client`: CubeCL compute client used for Lanczos iterations and residual evaluation.
/// - `a`: Original symmetric `n × n` sparse [`CsrMatrix`] on device.
/// - `b`: Optional symmetric positive-definite `n × n` mass matrix [`CsrMatrix`] matching the one
///   used to construct `op` (`None` for standard problems).
/// - `op`: Pre-factored [`ShiftInvertSymOperator`] representing `(A - σ B)⁻¹ B`.
/// - `config`: Solver configuration ([`ShiftInvertSymConfig`]); `op.sigma()` takes precedence as
///   the active shift, while `num_eigenvalues`, `ncv`, `tol`, `max_restarts`, and `seed` control
///   the Lanczos run.
///
/// # Returns
/// A [`SparseEigenResult`] with eigenvalues sorted by ascending `|λⱼ - op.sigma()|`,
/// `B`-orthonormal eigenvectors, exact original-problem residual 2-norms, and telemetry.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `num_eigenvalues == 0`, `num_eigenvalues > n`, or
///   internal solver state is invalid.
/// - [`LibreSparseError::DimensionMismatch`] if `b` or `op` dimensions do not match `a`.
///
/// # References
/// - Ericsson, T., & Ruhe, A. (1980). The spectral transformation Lanczos method.
///   *Mathematics of Computation*, 35(152), 1251–1268.
/// - Saad, Y. (2011). *Numerical Methods for Large Eigenvalue Problems* (2nd ed.), §8.3. SIAM.
pub fn shift_invert_sym_eig_with_operator<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: Option<&CsrMatrix<R, F>>,
    op: &ShiftInvertSymOperator<'_, R, F>,
    config: &ShiftInvertSymConfig,
) -> Result<SparseEigenResult<R, F>> {
    let n = a.nrows();
    let k = config.num_eigenvalues;
    let sigma = op.sigma();
    let eps = scalar_eps::<F>();
    let eff_tol = config.tol.max(eps * 8.0);

    // Run Thick-Restart Lanczos in the B-inner product for LargestMagnitude mu = 1/(lambda - sigma).
    // Back-transformed residual scales by ||A - sigma B||, so tighten inner_tol by 0.02x.
    let inner_tol = (eff_tol * 0.02).max(eps * 4.0);
    let lanczos_cfg = LanczosConfig {
        num_eigenvalues: k,
        target: EigenTarget::LargestMagnitude,
        ncv: config.ncv,
        tol: inner_tol,
        max_restarts: config.max_restarts,
        seed: config.seed,
    };
    let b_dyn: Option<&dyn LinearOperator<R, F>> = b.map(|m| m as &dyn LinearOperator<R, F>);
    let res = lanczos_eig_b_inner(client, op, b_dyn, &lanczos_cfg)?;

    // Back-transform eigenvalues via exact Rayleigh quotient (x^T A x) / (x^T B x) (falling back
    // to sigma + 1/mu if needed) and evaluate exact original-problem residuals ||A x - lambda B x||_2.
    let mut cur_x = DeviceVec::<R, F>::zeros(client, n);
    let mut ax = DeviceVec::<R, F>::zeros(client, n);
    let mut bx = DeviceVec::<R, F>::zeros(client, n);

    let mut raw_evals = Vec::with_capacity(k);
    let mut raw_res = Vec::with_capacity(k);
    for (j, &mu) in res.eigenvalues.iter().enumerate() {
        res.eigenvectors.copy_col_to_vec(client, j, &mut cur_x)?;
        csr_spmv(client, F::new(1.0), a, &cur_x, F::new(0.0), &mut ax)?;
        let num_s = dot(client, &cur_x, &ax)?.to_host(client)?;
        let num = num_traits::ToPrimitive::to_f64(&num_s).unwrap_or(0.0);
        let denom = if let Some(b_mat) = b {
            csr_spmv(client, F::new(1.0), b_mat, &cur_x, F::new(0.0), &mut bx)?;
            let ds = dot(client, &cur_x, &bx)?.to_host(client)?;
            num_traits::ToPrimitive::to_f64(&ds).unwrap_or(0.0)
        } else {
            let ds = dot(client, &cur_x, &cur_x)?.to_host(client)?;
            num_traits::ToPrimitive::to_f64(&ds).unwrap_or(0.0)
        };
        let lam = if denom.abs() > 1.0e-300 {
            num / denom
        } else if mu.abs() > 1.0e-300 {
            sigma + 1.0 / mu
        } else {
            sigma
        };
        if b.is_some() {
            axpy(client, f64_to_scalar(-lam), &bx, &mut ax)?;
        } else {
            axpy(client, f64_to_scalar(-lam), &cur_x, &mut ax)?;
        }
        let rnrm = num_traits::ToPrimitive::to_f64(&nrm2(client, &ax)?).unwrap_or(0.0);
        raw_evals.push(lam);
        raw_res.push(rnrm);
    }

    // Sort eigenpairs by distance |lambda - sigma| ascending.
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&i, &j| {
        (raw_evals[i] - sigma)
            .abs()
            .total_cmp(&(raw_evals[j] - sigma).abs())
    });

    let eigenvalues: Vec<f64> = order.iter().map(|&i| raw_evals[i]).collect();
    let residual_norms: Vec<f64> = order.iter().map(|&i| raw_res[i]).collect();
    let eigenvectors = gather_dense_cols(client, &res.eigenvectors, &order)?;

    let mut num_converged = 0usize;
    for j in 0..k {
        if residual_norms[j] <= eff_tol * (1.0 + eigenvalues[j].abs()) {
            num_converged += 1;
        }
    }
    let converged = num_converged >= k;

    Ok(SparseEigenResult {
        eigenvalues,
        eigenvectors,
        residual_norms,
        converged,
        num_converged,
        iterations: res.iterations,
        matvecs: res.matvecs,
    })
}

// ============================================================================
// Non-Symmetric Shift-and-Invert Operator & Solver (SparseLu + Krylov-Schur)
// ============================================================================

/// Configuration for [`shift_invert_nonsym_eig`] and
/// [`shift_invert_nonsym_eig_with_operator`].
///
/// Configures the target shift `σ`, number of interior non-symmetric eigenpairs, inner
/// Krylov–Schur Arnoldi parameters, and the underlying GPU [`SparseLu`] factorization.
#[derive(Debug, Clone)]
pub struct ShiftInvertNonSymConfig {
    /// Number of eigenvalues closest to [`Self::sigma`] to compute (`1 <= k <= n`).
    ///
    /// Note: if the `k`-th closest eigenvalue belongs to a complex conjugate pair, `k + 1`
    /// eigenpairs are returned so conjugate pairs are never split.
    pub num_eigenvalues: usize,
    /// Real spectral shift `σ`. Eigenvalues `λ` closest to `σ` are mapped to the largest-magnitude
    /// eigenvalues `μ = 1 / (λ - σ)` of `(A - σ B)⁻¹ B`.
    pub sigma: f64,
    /// Optional Krylov subspace dimension `m` passed to [`ArnoldiConfig::ncv`].
    pub ncv: Option<usize>,
    /// Relative residual convergence tolerance on the original eigenproblem:
    /// `‖A xⱼ - λⱼ B xⱼ‖₂ ≤ tol_eff · (1 + |λⱼ|)` (where `tol_eff = max(tol, 16 · ε)`).
    pub tol: f64,
    /// Maximum number of Krylov–Schur restart cycles.
    pub max_restarts: usize,
    /// [`SparseLu`] symbolic/numeric factorization configuration (fill-reducing ordering, pivot
    /// threshold, and supernode tuning).
    pub lu_config: SparseLuConfig,
    /// Deterministic PRNG seed for the inner Arnoldi starting vector.
    pub seed: u64,
}

impl Default for ShiftInvertNonSymConfig {
    fn default() -> Self {
        Self {
            num_eigenvalues: 6,
            sigma: 0.0,
            ncv: None,
            tol: 1.0e-8,
            max_restarts: 150,
            lu_config: SparseLuConfig::default(),
            seed: 0xbb67_ae85_84ca_a73b,
        }
    }
}

/// Reusable non-symmetric shift-and-invert linear operator `M = (A - σ B)⁻¹ B` (or `(A - σ I)⁻¹`
/// when `B` is `None`), backed by a factored GPU [`SparseLu`].
///
/// Designed for computing interior eigenvalues and stability modes of general non-symmetric
/// sparse operators — such as hydrodynamic / aeroelastic linear stability (Orr–Sommerfeld,
/// linearized Navier–Stokes), damped structural dynamics, convection–diffusion operators, and
/// power-system small-signal stability — near a real shift `σ`. Implements [`LinearOperator`]
/// (including BLAS-3 [`LinearOperator::apply_mat`] via [`SparseLu::solve_mat`]) so the sparse LU
/// factorization can be reused across [`shift_invert_nonsym_eig_with_operator`], [`arnoldi_eig`],
/// or custom iterative solvers.
pub struct ShiftInvertNonSymOperator<'a, R: Runtime, F: Float + CubeElement> {
    n: usize,
    sigma: f64,
    b: Option<&'a CsrMatrix<R, F>>,
    solver: Mutex<SparseLu<R, F>>,
}

impl<'a, R: Runtime, F: Float + CubeElement + num_traits::Float>
    ShiftInvertNonSymOperator<'a, R, F>
{
    /// Form the shifted sparse matrix `(A - σ B)` (or `(A - σ I)` when `b` is `None`), perform
    /// symbolic fill-reducing analysis, and compute its GPU sparse `L U` factorization.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client used to form the shifted matrix and run [`SparseLu`].
    /// - `a`: General square `n × n` sparse [`CsrMatrix`] on device.
    /// - `b`: Optional square `n × n` mass/descriptor matrix [`CsrMatrix`] (`None` for standard
    ///   problem `A x = λ x`).
    /// - `sigma`: Real spectral shift `σ`.
    /// - `lu_config`: Configuration ([`SparseLuConfig`]) for [`SparseLu`].
    ///
    /// # Returns
    /// A factored [`ShiftInvertNonSymOperator`] ready for repeated `apply` / `apply_mat` solves.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b` does not match `a`'s
    ///   dimensions.
    /// - Propagates [`SparseLu`] symbolic/numeric factorization errors (e.g.,
    ///   [`LibreSparseError::SingularMatrix`] if `(A - σ B)` is singular).
    ///
    /// # References
    /// - Saad, Y. (2011). *Numerical Methods for Large Eigenvalue Problems* (2nd ed.), §8.3. SIAM.
    /// - Lehoucq, R. B., Sorensen, D. C., & Yang, C. (1998). *ARPACK Users' Guide*. SIAM.
    pub fn new(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: Option<&'a CsrMatrix<R, F>>,
        sigma: f64,
        lu_config: &SparseLuConfig,
    ) -> Result<Self> {
        let shifted = build_shifted_csr(client, a, b, sigma)?;
        let mut solver = SparseLu::analyze_csr_with_config(client, &shifted, lu_config)?;
        solver.factorize(client, &shifted)?;
        Ok(Self {
            n: a.nrows(),
            sigma,
            b,
            solver: Mutex::new(solver),
        })
    }

    /// Return the real spectral shift `σ` used to construct this operator.
    #[inline]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> LinearOperator<R, F>
    for ShiftInvertNonSymOperator<'_, R, F>
{
    fn nrows(&self) -> usize {
        self.n
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let mut solver = self
            .solver
            .lock()
            .map_err(|_| LibreSparseError::InvalidConfig("SparseLu mutex poisoned".into()))?;
        if let Some(b_mat) = self.b {
            let mut tmp = DeviceVec::<R, F>::zeros(client, self.n);
            csr_spmv(client, F::new(1.0), b_mat, x, F::new(0.0), &mut tmp)?;
            solver.solve(client, &tmp, y)
        } else {
            solver.solve(client, x, y)
        }
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        let mut solver = self
            .solver
            .lock()
            .map_err(|_| LibreSparseError::InvalidConfig("SparseLu mutex poisoned".into()))?;
        if let Some(b_mat) = self.b {
            let mut tmp = DenseMatrix::<R, F>::zeros(client, self.n, x.ncols());
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                b_mat,
                x,
                F::new(0.0),
                &mut tmp,
            )?;
            solver.solve_mat(client, &tmp, y)
        } else {
            solver.solve_mat(client, x, y)
        }
    }
}

/// Compute `k` interior eigenvalues of a general non-symmetric standard (`A x = λ x`) or
/// generalized (`A x = λ B x`) sparse matrix closest to real shift `config.sigma` via
/// **Shift-and-Invert Krylov–Schur Arnoldi** backed by GPU [`SparseLu`].
///
/// Eigenvalues are returned sorted in ascending order of `|λⱼ - σ|` (keeping complex conjugate
/// pairs intact in LAPACK `dgeev` real/imaginary column packing), with exact original-problem
/// residuals `‖A xⱼ - λⱼ B xⱼ‖₂`.
///
/// # Algorithm
/// 1. Constructs a [`ShiftInvertNonSymOperator`] by assembling `(A - σ B)` and computing its GPU
///    [`SparseLu`] factorization.
/// 2. Delegates to [`shift_invert_nonsym_eig_with_operator`], which runs [`arnoldi_eig`] targeting
///    [`NonSymEigenTarget::LargestMagnitude`] on `M = (A - σ B)⁻¹ B`, maps transformed eigenvalues
///    back via `λ = σ + 1 / μ` (negating the imaginary eigenvector column for conjugate pairs to
///    preserve `Im(λ) > 0` LAPACK packing), sorts by `|λ - σ|`, and evaluates exact residuals.
///
/// # Parameters
/// - `client`: CubeCL compute client used for sparse LU factorization, Arnoldi iterations, and
///   residual evaluation.
/// - `a`: General square `n × n` sparse [`CsrMatrix`] on device.
/// - `b`: Optional square `n × n` mass/descriptor matrix [`CsrMatrix`] (`None` for standard
///   problem `A x = λ x`).
/// - `config`: Shift-and-invert configuration ([`ShiftInvertNonSymConfig`]) specifying
///   `num_eigenvalues`, `sigma`, `ncv`, `tol`, `max_restarts`, `lu_config`, and `seed`.
///
/// # Returns
/// A [`NonSymEigenResult`] containing the `k` (or `k + 1` if a conjugate pair straddles index
/// `k - 1`) interior eigenvalues closest to `config.sigma`, eigenvectors in LAPACK `dgeev` column
/// packing, exact original-problem residual 2-norms, and convergence telemetry.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b` does not match `a`'s
///   dimensions.
/// - [`LibreSparseError::InvalidConfig`] if `num_eigenvalues == 0` or `num_eigenvalues > n`.
/// - Propagates [`SparseLu`] factorization errors (e.g., [`LibreSparseError::SingularMatrix`] if
///   `(A - σ B)` is singular).
///
/// # References
/// - Saad, Y. (2011). *Numerical Methods for Large Eigenvalue Problems* (2nd ed.), §8.3. SIAM.
/// - Stewart, G. W. (2001). A Krylov–Schur algorithm for large eigenproblems. *SIAM Journal on
///   Matrix Analysis and Applications*, 23(3), 601–614.
/// - Lehoucq, R. B., Sorensen, D. C., & Yang, C. (1998). *ARPACK Users' Guide*. SIAM.
pub fn shift_invert_nonsym_eig<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: Option<&CsrMatrix<R, F>>,
    config: &ShiftInvertNonSymConfig,
) -> Result<NonSymEigenResult<R, F>> {
    let op = ShiftInvertNonSymOperator::new(client, a, b, config.sigma, &config.lu_config)?;
    shift_invert_nonsym_eig_with_operator(client, a, b, &op, config)
}

/// Compute `k` interior non-symmetric eigenpairs near `op.sigma()` using an already-factored
/// [`ShiftInvertNonSymOperator`].
///
/// Identical to [`shift_invert_nonsym_eig`] except it reuses an existing GPU [`SparseLu`]
/// factorization of `(A - σ B)`, avoiding redundant symbolic analysis and numeric factorization
/// across repeated solves at the same shift `σ`.
///
/// # Algorithm
/// Runs [`arnoldi_eig`] on `op` targeting [`NonSymEigenTarget::LargestMagnitude`] with tightened
/// inner tolerance (`0.02 * eff_tol`, floored at `8 · ε`), back-transforms `λ = σ + 1 / μ` (using
/// `(μ_r - i μ_i) / (μ_r² + μ_i²)` and negating the imaginary eigenvector column for conjugate
/// pairs so `Im(λ) > 0` comes first), sorts eigenpairs by ascending `|λ - σ|`, and evaluates
/// exact residuals `‖A xⱼ - λⱼ B xⱼ‖₂` on the original pencil.
///
/// # Parameters
/// - `client`: CubeCL compute client used for Arnoldi iterations and residual evaluation.
/// - `a`: Original general `n × n` sparse [`CsrMatrix`] on device.
/// - `b`: Optional `n × n` mass/descriptor matrix [`CsrMatrix`] matching the one used to build
///   `op` (`None` for standard problems).
/// - `op`: Pre-factored [`ShiftInvertNonSymOperator`] representing `(A - σ B)⁻¹ B`.
/// - `config`: Solver configuration ([`ShiftInvertNonSymConfig`]); `op.sigma()` is used as the
///   active shift, while `num_eigenvalues`, `ncv`, `tol`, `max_restarts`, and `seed` configure
///   the inner Krylov–Schur run.
///
/// # Returns
/// A [`NonSymEigenResult`] with eigenvalues sorted by ascending `|λ - op.sigma()|`, eigenvectors
/// in LAPACK `dgeev` column packing, exact original-problem residuals, and telemetry.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `num_eigenvalues == 0`, `num_eigenvalues > n`, or
///   internal solver state is invalid.
/// - [`LibreSparseError::DimensionMismatch`] if `b` or `op` dimensions do not match `a`.
///
/// # References
/// - Saad, Y. (2011). *Numerical Methods for Large Eigenvalue Problems* (2nd ed.), §8.3. SIAM.
/// - Stewart, G. W. (2001). A Krylov–Schur algorithm for large eigenproblems. *SIAM Journal on
///   Matrix Analysis and Applications*, 23(3), 601–614.
pub fn shift_invert_nonsym_eig_with_operator<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: Option<&CsrMatrix<R, F>>,
    op: &ShiftInvertNonSymOperator<'_, R, F>,
    config: &ShiftInvertNonSymConfig,
) -> Result<NonSymEigenResult<R, F>> {
    let n = a.nrows();
    let sigma = op.sigma();
    let eps = scalar_eps::<F>();
    let eff_tol = config.tol.max(eps * 16.0);

    let inner_tol = (eff_tol * 0.02).max(eps * 8.0);
    let arnoldi_cfg = ArnoldiConfig {
        num_eigenvalues: config.num_eigenvalues,
        target: NonSymEigenTarget::LargestMagnitude,
        ncv: config.ncv,
        tol: inner_tol,
        max_restarts: config.max_restarts,
        seed: config.seed,
    };
    let mut res = arnoldi_eig(client, op, &arnoldi_cfg)?;
    let k_ret = res.eigenvalues_re.len();

    // Back-transform mu -> lambda = sigma + 1 / mu.
    // For complex pairs (mu_r + i*mu_i), 1/(mu_r + i*mu_i) = (mu_r - i*mu_i) / (mu_r^2 + mu_i^2),
    // so flipping the imaginary eigenvector column v_i -> -v_i preserves `im[j] > 0` LAPACK packing!
    let mut lam_re = vec![0.0f64; k_ret];
    let mut lam_im = vec![0.0f64; k_ret];
    let mut tmp_col = DeviceVec::<R, F>::zeros(client, n);
    let mut idx = 0usize;
    while idx < k_ret {
        let mr = res.eigenvalues_re[idx];
        let mi = res.eigenvalues_im[idx];
        if mi > 0.0 && idx + 1 < k_ret {
            let denom = mr * mr + mi * mi;
            let (lr, li) = if denom > 1.0e-300 {
                (sigma + mr / denom, mi / denom)
            } else {
                (sigma, 0.0)
            };
            lam_re[idx] = lr;
            lam_im[idx] = li;
            lam_re[idx + 1] = lr;
            lam_im[idx + 1] = -li;
            // Negate imaginary column v_i so (v_r + i*(-v_i)) corresponds to lr + i*li.
            res.eigenvectors
                .copy_col_to_vec(client, idx + 1, &mut tmp_col)?;
            scal(client, F::new(-1.0), &mut tmp_col)?;
            res.eigenvectors
                .copy_vec_to_col(client, idx + 1, &tmp_col)?;
            idx += 2;
        } else {
            lam_re[idx] = if mr.abs() > 1.0e-300 {
                sigma + 1.0 / mr
            } else {
                sigma
            };
            lam_im[idx] = 0.0;
            idx += 1;
        }
    }

    // Sort eigenpairs (keeping conjugate pairs intact) by |lambda - sigma| ascending.
    let mut blocks: Vec<(usize, usize, f64)> = Vec::new();
    {
        let mut i = 0usize;
        while i < k_ret {
            let dist = (lam_re[i] - sigma).hypot(lam_im[i]);
            if lam_im[i] > 0.0 && i + 1 < k_ret {
                blocks.push((i, 2, dist));
                i += 2;
            } else {
                blocks.push((i, 1, dist));
                i += 1;
            }
        }
    }
    blocks.sort_by(|a, b| a.2.total_cmp(&b.2));

    let mut perm = Vec::with_capacity(k_ret);
    let mut sorted_re = Vec::with_capacity(k_ret);
    let mut sorted_im = Vec::with_capacity(k_ret);
    for &(start, sz, _) in &blocks {
        for off in 0..sz {
            perm.push(start + off);
            sorted_re.push(lam_re[start + off]);
            sorted_im.push(lam_im[start + off]);
        }
    }
    let eigenvectors = gather_dense_cols(client, &res.eigenvectors, &perm)?;

    // Evaluate exact original-problem residuals ||A x - lambda B x||_2.
    let mut residual_norms = vec![0.0f64; k_ret];
    let mut xr = DeviceVec::<R, F>::zeros(client, n);
    let mut xi = DeviceVec::<R, F>::zeros(client, n);
    let mut axr = DeviceVec::<R, F>::zeros(client, n);
    let mut axi = DeviceVec::<R, F>::zeros(client, n);
    let mut bxr = DeviceVec::<R, F>::zeros(client, n);
    let mut bxi = DeviceVec::<R, F>::zeros(client, n);

    let mut num_converged = 0usize;
    let mut i = 0usize;
    while i < k_ret {
        let re = sorted_re[i];
        let im = sorted_im[i];
        let mag = re.hypot(im);
        let thresh = eff_tol * (1.0 + mag);
        if im > 0.0 && i + 1 < k_ret {
            eigenvectors.copy_col_to_vec(client, i, &mut xr)?;
            eigenvectors.copy_col_to_vec(client, i + 1, &mut xi)?;
            csr_spmv(client, F::new(1.0), a, &xr, F::new(0.0), &mut axr)?;
            csr_spmv(client, F::new(1.0), a, &xi, F::new(0.0), &mut axi)?;
            if let Some(b_mat) = b {
                csr_spmv(client, F::new(1.0), b_mat, &xr, F::new(0.0), &mut bxr)?;
                csr_spmv(client, F::new(1.0), b_mat, &xi, F::new(0.0), &mut bxi)?;
                axpy(client, f64_to_scalar(-re), &bxr, &mut axr)?;
                axpy(client, f64_to_scalar(im), &bxi, &mut axr)?;
                axpy(client, f64_to_scalar(-im), &bxr, &mut axi)?;
                axpy(client, f64_to_scalar(-re), &bxi, &mut axi)?;
            } else {
                axpy(client, f64_to_scalar(-re), &xr, &mut axr)?;
                axpy(client, f64_to_scalar(im), &xi, &mut axr)?;
                axpy(client, f64_to_scalar(-im), &xr, &mut axi)?;
                axpy(client, f64_to_scalar(-re), &xi, &mut axi)?;
            }
            let nr = num_traits::ToPrimitive::to_f64(&nrm2(client, &axr)?).unwrap_or(0.0);
            let ni = num_traits::ToPrimitive::to_f64(&nrm2(client, &axi)?).unwrap_or(0.0);
            let rnrm = nr.hypot(ni);
            residual_norms[i] = rnrm;
            residual_norms[i + 1] = rnrm;
            if rnrm <= thresh {
                num_converged += 2;
            }
            i += 2;
        } else {
            eigenvectors.copy_col_to_vec(client, i, &mut xr)?;
            csr_spmv(client, F::new(1.0), a, &xr, F::new(0.0), &mut axr)?;
            if let Some(b_mat) = b {
                csr_spmv(client, F::new(1.0), b_mat, &xr, F::new(0.0), &mut bxr)?;
                axpy(client, f64_to_scalar(-re), &bxr, &mut axr)?;
            } else {
                axpy(client, f64_to_scalar(-re), &xr, &mut axr)?;
            }
            let rnrm = num_traits::ToPrimitive::to_f64(&nrm2(client, &axr)?).unwrap_or(0.0);
            residual_norms[i] = rnrm;
            if rnrm <= thresh {
                num_converged += 1;
            }
            i += 1;
        }
    }

    Ok(NonSymEigenResult {
        eigenvalues_re: sorted_re,
        eigenvalues_im: sorted_im,
        eigenvectors,
        residual_norms,
        converged: num_converged >= k_ret,
        num_converged,
        iterations: res.iterations,
        matvecs: res.matvecs,
    })
}
