//! Shift-and-Invert spectral transformation operators and interior sparse eigensolvers:
//!
//! - **Symmetric interior eigenvalues** ([`ShiftInvertSymOperator`] & [`shift_invert_sym_eig`]):
//!   reuses [`SparseLdlt`] on the shifted indefinite matrix $(A - \sigma B)$ (exposing exact
//!   Sylvester [`Inertia`] for eigenvalue counting around $\sigma$) coupled with $B$-inner-product
//!   Thick-Restart Lanczos ([`lanczos_eig_b_inner`]).
//! - **Non-symmetric interior eigenvalues** ([`ShiftInvertNonSymOperator`] &
//!   [`shift_invert_nonsym_eig`]): reuses [`SparseLu`] on $(A - \sigma B)$ coupled with
//!   Krylov–Schur Arnoldi ([`arnoldi_eig`]).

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

/// Configuration for [`shift_invert_sym_eig`].
#[derive(Debug, Clone)]
pub struct ShiftInvertSymConfig {
    /// Number of eigenvalues closest to [`Self::sigma`] to compute.
    pub num_eigenvalues: usize,
    /// Real spectral shift $\sigma$. Eigenvalues closest to $\sigma$ are mapped to the largest
    /// magnitude eigenvalues $\mu = 1 / (\lambda - \sigma)$ of $(A - \sigma B)^{-1} B$.
    pub sigma: f64,
    /// Optional Krylov subspace dimension `m` (passed to [`LanczosConfig::ncv`]).
    pub ncv: Option<usize>,
    /// Relative residual convergence tolerance on the original problem:
    /// $\|A x_j - \lambda_j B x_j\|_2 \le \text{tol} \cdot (1 + |\lambda_j|)$.
    pub tol: f64,
    /// Maximum number of Thick-Restart Lanczos cycles.
    pub max_restarts: usize,
    /// Fill-reducing ordering for the [`SparseLdlt`] factorization of $(A - \sigma B)$.
    pub ordering: Ordering,
    /// [`SparseLdlt`] pivoting and supernode configuration.
    pub ldlt_config: LdltConfig,
    /// Deterministic PRNG seed for the Lanczos starting vector.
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

/// Reusable symmetric shift-and-invert linear operator $M = (A - \sigma B)^{-1} B$ (or
/// $(A - \sigma I)^{-1}$ when `B` is `None`), backed by a factored GPU [`SparseLdlt`].
///
/// Implements [`LinearOperator`] (including BLAS-3 [`LinearOperator::apply_mat`] via
/// [`SparseLdlt::solve_mat`]) and exposes Sylvester [`Inertia`] of $(A - \sigma B)$ for exact
/// eigenvalue counting in intervals $[\sigma_1, \sigma_2]$.
pub struct ShiftInvertSymOperator<'a, R: Runtime, F: Float + CubeElement> {
    n: usize,
    sigma: f64,
    b: Option<&'a CsrMatrix<R, F>>,
    solver: Mutex<SparseLdlt<R, F>>,
    inertia: Inertia,
}

impl<'a, R: Runtime, F: Float + CubeElement + num_traits::Float> ShiftInvertSymOperator<'a, R, F> {
    /// Form $(A - \sigma B)$ (or $(A - \sigma I)$ when `b` is `None`), perform symbolic analysis,
    /// and compute its GPU symmetric indefinite $L D L^T$ factorization.
    pub fn new(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        b: Option<&'a CsrMatrix<R, F>>,
        sigma: f64,
        ordering: Ordering,
        ldlt_config: LdltConfig,
    ) -> Result<Self> {
        let shifted = build_shifted_csr(client, a, b, sigma)?;
        let mut solver = SparseLdlt::analyze_csr_with_config(client, &shifted, ordering, ldlt_config)?;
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

    /// Real shift $\sigma$ used to build this operator.
    #[inline]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Exact Sylvester inertia `(n_pos, n_neg, n_zero)` of $(A - \sigma B)$.
    ///
    /// When $B$ is SPD, `inertia().n_neg` equals the exact number of eigenvalues of $A x = \lambda B x$
    /// strictly less than $\sigma$.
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
            csr_spmm(client, Transpose::NoTrans, F::new(1.0), b_mat, x, F::new(0.0), &mut tmp)?;
            solver.solve_mat(client, &tmp, y)
        } else {
            solver.solve_mat(client, x, y)
        }
    }
}

/// Compute `k` interior eigenvalues of a symmetric standard ($A x = \lambda x$) or generalized
/// ($A x = \lambda B x$, $B$ SPD) sparse matrix closest to shift `config.sigma` via
/// **Shift-and-Invert Thick-Restart Lanczos** backed by [`SparseLdlt`].
///
/// Eigenvalues are returned sorted in ascending order of $|\lambda_j - \sigma|$, with exact
/// original-problem residuals $\|A x_j - \lambda_j B x_j\|_2$.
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

/// Same as [`shift_invert_sym_eig`] using an already-factored [`ShiftInvertSymOperator`]
/// (allowing callers to inspect [`ShiftInvertSymOperator::inertia`] or reuse the factorization).
pub fn shift_invert_sym_eig_with_operator<R: Runtime, F: Float + CubeElement + num_traits::Float>(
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

/// Configuration for [`shift_invert_nonsym_eig`].
#[derive(Debug, Clone)]
pub struct ShiftInvertNonSymConfig {
    /// Number of eigenvalues closest to [`Self::sigma`] to compute.
    pub num_eigenvalues: usize,
    /// Real spectral shift $\sigma$.
    pub sigma: f64,
    /// Optional Krylov subspace dimension `m` (passed to [`ArnoldiConfig::ncv`]).
    pub ncv: Option<usize>,
    /// Relative residual convergence tolerance on the original problem:
    /// $\|A x_j - \lambda_j B x_j\|_2 \le \text{tol} \cdot (1 + |\lambda_j|)$.
    pub tol: f64,
    /// Maximum number of Krylov–Schur restart cycles.
    pub max_restarts: usize,
    /// [`SparseLu`] symbolic/numeric factorization configuration.
    pub lu_config: SparseLuConfig,
    /// Deterministic PRNG seed for the Arnoldi starting vector.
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

/// Reusable non-symmetric shift-and-invert linear operator $M = (A - \sigma B)^{-1} B$ (or
/// $(A - \sigma I)^{-1}$ when `B` is `None`), backed by a factored GPU [`SparseLu`].
///
/// Implements [`LinearOperator`] (including BLAS-3 [`LinearOperator::apply_mat`] via
/// [`SparseLu::solve_mat`]).
pub struct ShiftInvertNonSymOperator<'a, R: Runtime, F: Float + CubeElement> {
    n: usize,
    sigma: f64,
    b: Option<&'a CsrMatrix<R, F>>,
    solver: Mutex<SparseLu<R, F>>,
}

impl<'a, R: Runtime, F: Float + CubeElement + num_traits::Float>
    ShiftInvertNonSymOperator<'a, R, F>
{
    /// Form $(A - \sigma B)$ (or $(A - \sigma I)$ when `b` is `None`), perform symbolic analysis,
    /// and compute its GPU sparse $L U$ factorization.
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

    /// Real shift $\sigma$ used to build this operator.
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
            csr_spmm(client, Transpose::NoTrans, F::new(1.0), b_mat, x, F::new(0.0), &mut tmp)?;
            solver.solve_mat(client, &tmp, y)
        } else {
            solver.solve_mat(client, x, y)
        }
    }
}

/// Compute `k` interior eigenvalues of a general non-symmetric standard ($A x = \lambda x$) or
/// generalized ($A x = \lambda B x$) sparse matrix closest to real shift `config.sigma` via
/// **Shift-and-Invert Krylov–Schur Arnoldi** backed by [`SparseLu`].
///
/// Eigenvalues are returned sorted in ascending order of $|\lambda_j - \sigma|$ (keeping complex
/// conjugate pairs intact in LAPACK `dgeev` packing), with exact original-problem residuals
/// $\|A x_j - \lambda_j B x_j\|_2$.
pub fn shift_invert_nonsym_eig<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    b: Option<&CsrMatrix<R, F>>,
    config: &ShiftInvertNonSymConfig,
) -> Result<NonSymEigenResult<R, F>> {
    let op = ShiftInvertNonSymOperator::new(client, a, b, config.sigma, &config.lu_config)?;
    shift_invert_nonsym_eig_with_operator(client, a, b, &op, config)
}

/// Same as [`shift_invert_nonsym_eig`] using an already-factored [`ShiftInvertNonSymOperator`].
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
            res.eigenvectors.copy_col_to_vec(client, idx + 1, &mut tmp_col)?;
            scal(client, F::new(-1.0), &mut tmp_col)?;
            res.eigenvectors.copy_vec_to_col(client, idx + 1, &tmp_col)?;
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
