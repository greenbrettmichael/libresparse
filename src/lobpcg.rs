//! Preconditioned block eigensolver (**LOBPCG** — Locally Optimal Block Preconditioned Conjugate
//! Gradient) for large symmetric standard (`A x = λ x`) and generalized (`A x = λ B x`, `B` SPD)
//! sparse or matrix-free eigenvalue problems.
//!
//! # Algorithm & Implementation
//! Uses the stabilized Duersch–Shao–Yang–Gu (2018) basis-orthogonalization formulation of
//! Knyazev's LOBPCG (2001):
//! - **Rayleigh–Ritz over `[X, W, P]`**: At each iteration, forms preconditioned residuals
//!   `W = M⁻¹ (A X - B X Λ)` and minimizes (or maximizes) the Rayleigh quotient over the
//!   three-block search subspace `span(X, W, P)`, where `P` is the implicit conjugate search
//!   direction from the previous iteration.
//! - **Stabilized `B`-orthonormalization**: Combines explicit two-pass Classical Gram–Schmidt
//!   (CGS2) `B`-orthogonalization with adaptive SVQB `B`-orthonormalization and rank dropping
//!   (Stathopoulos & Wu 2002; Hetmaniuk & Lehoucq 2006; Duersch et al. 2018), preventing
//!   singular-Gram Cholesky breakdowns near convergence even in `f32`.
//! - **Soft locking & deflation constraints**: Converged columns are soft-locked (skipping
//!   preconditioner and `A` matvecs while remaining in the Rayleigh–Ritz subspace), and optional
//!   `B`-orthogonal deflation constraints `Y` allow computing eigenpairs orthogonal to known
//!   nullspaces or previously computed modes.
//! - **GPU-resident BLAS-3 workspace**: Stores `[X, W, P]` contiguously so projection
//!   `H_S = Sᵀ A S` and basis rotations execute as single BLAS-3 `gemm` calls, with zero
//!   redundant `B`-matrix copies or multiplies when `B = I`.
//!
//! # References
//! - Knyazev, A. V. (2001). Toward the optimal preconditioned eigensolver: Locally optimal block
//!   preconditioned conjugate gradient method. *SIAM Journal on Scientific Computing*, 23(2),
//!   517–541.
//! - Hetmaniuk, U., & Lehoucq, R. (2006). Basis selection in LOBPCG. *Journal of Computational
//!   Physics*, 218(1), 324–332.
//! - Duersch, J. A., Shao, M., Yang, C., & Gu, M. (2018). A robust and efficient implementation
//!   of LOBPCG. *SIAM Journal on Scientific Computing*, 40(5), C655–C676.
//! - Stathopoulos, A., & Wu, K. (2002). A block orthogonalization procedure with constant
//!   synchronization requirements. *SIAM Journal on Scientific Computing*, 23(6), 2165–2182.

use cubecl::prelude::*;

use crate::blas3::{gemm, gemm_view};
use crate::dense::{DenseMatrix, DenseView, DenseViewMut};
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::spectral_common::{
    EigenTarget, SparseEigenResult, compute_block_residual, cpu_sym_eigen, dense_col_norms,
    dense_to_f64_col_major, f64_col_major_to_dense, gather_dense_cols, random_gaussian_matrix,
    scalar_eps,
};
use crate::traits::{LinearOperator, Preconditioner};

/// Configuration for [`lobpcg_solve`] and [`lobpcg_solve_generalized`].
///
/// Controls how many extremal symmetric eigenpairs are sought, the working block size (including
/// optional guard vectors for clustered spectra), convergence tolerance, soft locking, and
/// deterministic random initialization.
#[derive(Debug, Clone)]
pub struct LobpcgConfig {
    /// Number of eigenpairs `k` to compute (`1 <= k <= n - n_constraints`).
    pub num_eigenvalues: usize,
    /// Optional working block size `b >= num_eigenvalues`.
    ///
    /// Adding 2–4 extra guard vectors (`b = k + 4`) accelerates convergence on tightly clustered
    /// or degenerate eigenvalues. Defaults to `None` (uses `num_eigenvalues`).
    pub block_size: Option<usize>,
    /// Extremal end of the real spectrum to target: must be [`EigenTarget::SmallestAlgebraic`]
    /// or [`EigenTarget::LargestAlgebraic`].
    ///
    /// For magnitude-based or interior targets, use [`crate::lanczos_eig`] or
    /// [`crate::shift_invert_sym_eig`].
    pub target: EigenTarget,
    /// Relative residual convergence tolerance: eigenpair `j` is considered converged when
    /// `‖A xⱼ - λⱼ B xⱼ‖₂ ≤ tol_eff · (1 + |λⱼ|)` (where `tol_eff = max(tol, 4 · ε)`).
    pub tol: f64,
    /// Maximum number of LOBPCG outer iterations.
    pub max_iter: usize,
    /// Deterministic PRNG seed used to generate initial Gaussian search vectors when `x0` is
    /// `None` (or has fewer than `block_size` columns).
    pub seed: u64,
    /// Enable soft locking of converged columns to skip redundant preconditioner and operator
    /// applications on already-converged eigenpairs while retaining them in the Rayleigh–Ritz
    /// subspace.
    pub locking: bool,
}

impl Default for LobpcgConfig {
    fn default() -> Self {
        Self {
            num_eigenvalues: 6,
            block_size: None,
            target: EigenTarget::SmallestAlgebraic,
            tol: 1.0e-8,
            max_iter: 500,
            seed: 0x517c_c1b7_2722_0a95,
            locking: true,
        }
    }
}

/// Apply optional SPD mass matrix `B` to a block `X`, returning `None` for standard problems ($B = I$).
fn apply_b_block_opt<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    b_op: Option<&dyn LinearOperator<R, F>>,
    x: &DenseMatrix<R, F>,
) -> Result<Option<DenseMatrix<R, F>>> {
    match b_op {
        Some(b) => {
            let mut bx = DenseMatrix::<R, F>::uninit(client, x.nrows(), x.ncols());
            b.apply_mat(client, x, &mut bx)?;
            Ok(Some(bx))
        }
        None => Ok(None),
    }
}

/// Compute `C = X^T * Y` (`x.ncols() x y.ncols()`) on GPU from zero-copy views and read back as host `f64`.
fn small_gram_views_f64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: DenseView<'_, R, F>,
    y: DenseView<'_, R, F>,
) -> Result<Vec<f64>> {
    let m = x.ncols();
    let n = y.ncols();
    if m == 0 || n == 0 {
        return Ok(Vec::new());
    }
    let mut g = DenseMatrix::<R, F>::zeros(client, m, n);
    {
        let mut g_view = g.as_view_mut();
        gemm_view(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            x,
            y,
            F::new(0.0),
            &mut g_view,
        )?;
    }
    dense_to_f64_col_major(client, &g)
}

/// Project `V` orthogonal to a $B$-orthonormal basis `U` (with `BU = B * U`, or `BU = U` when `B = I`)
/// via one CGS pass: `coeff = BU^T * V`, `V <- V - U * coeff`, and optionally apply the exact same
/// linear update to `AV` and `BV` (skipped when `B = I`).
#[allow(clippy::too_many_arguments)]
fn project_out_b_ortho_views<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    u: DenseView<'_, R, F>,
    au: Option<DenseView<'_, R, F>>,
    bu: DenseView<'_, R, F>,
    v: &mut DenseViewMut<'_, R, F>,
    av: Option<&mut DenseViewMut<'_, R, F>>,
    bv: Option<&mut DenseViewMut<'_, R, F>>,
) -> Result<()> {
    let ku = u.ncols();
    let kv = v.ncols();
    if ku == 0 || kv == 0 {
        return Ok(());
    }
    let mut coeff = DenseMatrix::<R, F>::zeros(client, ku, kv);
    {
        let mut c_view = coeff.as_view_mut();
        let v_ro = v.as_view();
        gemm_view(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::new(1.0),
            bu,
            v_ro,
            F::new(0.0),
            &mut c_view,
        )?;
    }
    gemm_view(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(-1.0),
        u,
        coeff.as_view(),
        F::new(1.0),
        v,
    )?;
    if let (Some(au_v), Some(av_v)) = (au, av) {
        gemm_view(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(-1.0),
            au_v,
            coeff.as_view(),
            F::new(1.0),
            av_v,
        )?;
    }
    if let Some(bv_v) = bv {
        gemm_view(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(-1.0),
            bu,
            coeff.as_view(),
            F::new(1.0),
            bv_v,
        )?;
    }
    Ok(())
}

/// SVQB $B$-orthonormalization of `(V, AV, BV)` (Stathopoulos–Wu 2002 / Duersch et al. 2018).
///
/// When `bv` is `None` (standard $B = I$), computes $G = V^T V$ directly and skips all `BV` work.
/// Returns `(V_out, AV_out, BV_out, well_conditioned)` where `well_conditioned` indicates whether
/// the kept correlation eigenvalues had $\sigma_{\min} / \sigma_{\max} \ge 10^{-4}$ (no 2nd pass needed).
#[allow(clippy::type_complexity)]
fn svqb_b_orthonormalize_opt<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    v: &DenseMatrix<R, F>,
    av: Option<&DenseMatrix<R, F>>,
    bv: Option<&DenseMatrix<R, F>>,
    tau_drop: f64,
) -> Result<(
    DenseMatrix<R, F>,
    Option<DenseMatrix<R, F>>,
    Option<DenseMatrix<R, F>>,
    bool,
)> {
    let n = v.nrows();
    let m = v.ncols();
    if m == 0 {
        return Ok((
            DenseMatrix::<R, F>::zeros(client, n, 0),
            av.map(|_| DenseMatrix::<R, F>::zeros(client, n, 0)),
            bv.map(|_| DenseMatrix::<R, F>::zeros(client, n, 0)),
            true,
        ));
    }

    let bv_ref = bv.unwrap_or(v);
    let g = small_gram_views_f64(client, v.as_view(), bv_ref.as_view())?;

    let mut diag_max = 0.0f64;
    for i in 0..m {
        diag_max = diag_max.max(g[i + i * m]);
    }
    let diag_floor = (diag_max * tau_drop).max(1.0e-300);
    let mut alive = Vec::with_capacity(m);
    let mut inv_sqrt_d = Vec::with_capacity(m);
    for i in 0..m {
        let d = g[i + i * m];
        if d > diag_floor && d.is_finite() {
            alive.push(i);
            inv_sqrt_d.push(1.0 / d.sqrt());
        }
    }
    let ma = alive.len();
    if ma == 0 {
        return Ok((
            DenseMatrix::<R, F>::zeros(client, n, 0),
            av.map(|_| DenseMatrix::<R, F>::zeros(client, n, 0)),
            bv.map(|_| DenseMatrix::<R, F>::zeros(client, n, 0)),
            true,
        ));
    }

    let mut corr = vec![0.0f64; ma * ma];
    for jc in 0..ma {
        let j = alive[jc];
        for ic in 0..ma {
            let i = alive[ic];
            corr[ic + jc * ma] = inv_sqrt_d[ic] * g[i + j * m] * inv_sqrt_d[jc];
        }
    }

    let (evals, evecs) = cpu_sym_eigen(ma, &corr);
    let sigma_max = evals.last().copied().unwrap_or(0.0);
    if sigma_max <= 0.0 || !sigma_max.is_finite() {
        return Ok((
            DenseMatrix::<R, F>::zeros(client, n, 0),
            av.map(|_| DenseMatrix::<R, F>::zeros(client, n, 0)),
            bv.map(|_| DenseMatrix::<R, F>::zeros(client, n, 0)),
            true,
        ));
    }
    let sigma_floor = (sigma_max * tau_drop).max(1.0e-300);
    let keep: Vec<usize> = (0..ma).filter(|&idx| evals[idx] > sigma_floor).collect();
    let mk = keep.len();
    if mk == 0 {
        return Ok((
            DenseMatrix::<R, F>::zeros(client, n, 0),
            av.map(|_| DenseMatrix::<R, F>::zeros(client, n, 0)),
            bv.map(|_| DenseMatrix::<R, F>::zeros(client, n, 0)),
            true,
        ));
    }
    let sigma_min_kept = evals[keep[0]];
    let well_conditioned = sigma_min_kept >= sigma_max * 1.0e-4;

    let mut t_host = vec![0.0f64; m * mk];
    for (out_c, &eig_idx) in keep.iter().enumerate() {
        let inv_s = 1.0 / evals[eig_idx].sqrt();
        for ic in 0..ma {
            let orig_r = alive[ic];
            t_host[orig_r + out_c * m] = inv_sqrt_d[ic] * evecs[ic + eig_idx * ma] * inv_s;
        }
    }
    let t_dev = f64_col_major_to_dense::<R, F>(client, m, mk, &t_host)?;

    let mut v_out = DenseMatrix::<R, F>::uninit(client, n, mk);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        v,
        &t_dev,
        F::new(0.0),
        &mut v_out,
    )?;

    let av_out = if let Some(av_m) = av {
        let mut out = DenseMatrix::<R, F>::uninit(client, n, mk);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            av_m,
            &t_dev,
            F::new(0.0),
            &mut out,
        )?;
        Some(out)
    } else {
        None
    };

    let bv_out = if let Some(bv_m) = bv {
        let mut out = DenseMatrix::<R, F>::uninit(client, n, mk);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            bv_m,
            &t_dev,
            F::new(0.0),
            &mut out,
        )?;
        Some(out)
    } else {
        None
    };

    Ok((v_out, av_out, bv_out, well_conditioned))
}

/// Solve the standard symmetric sparse eigenvalue problem `A x = λ x` via **LOBPCG**
/// (Locally Optimal Block Preconditioned Conjugate Gradient).
///
/// Works directly with any [`LinearOperator`] (including [`crate::CsrMatrix`], [`crate::BsrMatrix`],
/// [`DenseMatrix`], or custom matrix-free operators) and any [`Preconditioner`] (including
/// [`crate::AmgPreconditioner`], [`crate::Ic0Preconditioner`], [`crate::JacobiPreconditioner`],
/// [`crate::NystromPreconditioner`], and [`crate::IdentityPreconditioner`]).
///
/// Delegates to [`lobpcg_solve_generalized`] with `b_op = None`.
///
/// # Algorithm
/// Performs Knyazev's LOBPCG block iteration over `[X, W, P]` with stabilized Duersch–Shao–Yang–Gu
/// (2018) CGS2 + adaptive SVQB orthonormalization, soft locking of converged columns, and exact
/// final Rayleigh-quotient and residual evaluation.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate buffers and launch GPU kernels.
/// - `a`: Symmetric `n × n` linear operator (`LinearOperator`).
/// - `precond`: Symmetric positive-definite preconditioner approximating `(A - λ I)⁻¹` or `A⁻¹`
///   (use [`crate::IdentityPreconditioner`] for unpreconditioned LOBPCG).
/// - `config`: Solver settings ([`LobpcgConfig`]); `config.target` must be
///   [`EigenTarget::SmallestAlgebraic`] or [`EigenTarget::LargestAlgebraic`].
/// - `x0`: Optional `n × b₀` initial eigenvector guesses on device. If `b₀ < block_size`,
///   remaining columns are filled with deterministic Gaussian vectors; if `b₀ > block_size`, the
///   first `block_size` columns are used.
/// - `constraints`: Optional `n × m_c` deflation subspace on device; all iterates and returned
///   eigenvectors are maintained orthogonal to `span(constraints)` (e.g., to deflate known
///   rigid-body / constant nullspace modes).
///
/// # Returns
/// A [`SparseEigenResult`] with the `k` extremal eigenvalues (ordered by `config.target`),
/// Euclidean-orthonormal eigenvectors `V` (`n × k`, `Vᵀ V = Iₖ`), exact residual 2-norms
/// `‖A xⱼ - λⱼ xⱼ‖₂`, and iteration/matvec counts.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `n == 0`, `num_eigenvalues == 0`, `config.target` is
///   not `SmallestAlgebraic` or `LargestAlgebraic`, `k` exceeds `n - n_constraints`, or `k`
///   linearly independent initial vectors cannot be constructed.
/// - [`LibreSparseError::DimensionMismatch`] if `x0` or `constraints` does not have `n` rows.
///
/// # References
/// - Knyazev, A. V. (2001). Toward the optimal preconditioned eigensolver: Locally optimal block
///   preconditioned conjugate gradient method. *SIAM Journal on Scientific Computing*, 23(2),
///   517–541.
/// - Hetmaniuk, U., & Lehoucq, R. (2006). Basis selection in LOBPCG. *Journal of Computational
///   Physics*, 218(1), 324–332.
/// - Duersch, J. A., Shao, M., Yang, C., & Gu, M. (2018). A robust and efficient implementation
///   of LOBPCG. *SIAM Journal on Scientific Computing*, 40(5), C655–C676.
pub fn lobpcg_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &dyn LinearOperator<R, F>,
    precond: &dyn Preconditioner<R, F>,
    config: &LobpcgConfig,
    x0: Option<&DenseMatrix<R, F>>,
    constraints: Option<&DenseMatrix<R, F>>,
) -> Result<SparseEigenResult<R, F>> {
    lobpcg_solve_generalized(client, a, None, precond, config, x0, constraints)
}

/// Solve the generalized symmetric-definite sparse eigenvalue problem `A x = λ B x`
/// (`A` symmetric, `B` symmetric positive-definite — or standard `A x = λ x` when `b_op` is
/// `None`) via **LOBPCG** (Locally Optimal Block Preconditioned Conjugate Gradient).
///
/// Returned eigenvectors are `B`-orthonormal (`Xᵀ B X = Iₖ`) and `B`-orthogonal to `constraints`
/// (`Yᵀ B X = 0`) when `constraints` is provided.
///
/// # Algorithm
/// 1. `B`-orthonormalizes any deflation constraints `Y` via two-pass SVQB, builds and
///    `B`-orthonormalizes the initial block `X` (`n × block_size`) against `Y`, and rotates `X`
///    by an initial Rayleigh–Ritz solve.
/// 2. At each outer iteration:
///    - Evaluates block residuals `R = A X - B X Λ` and identifies active (unlocked) columns.
///    - Applies `precond` to active columns (`W = M⁻¹ R_active`), performs CGS2 `B`-orthogonalization
///      against `[Y, X]`, and `B`-orthonormalizes `W` with adaptive SVQB (dropping near-dependent
///      directions).
///    - Computes `A W` (the single `A` block matvec per iteration) and `B`-orthogonalizes the
///      previous conjugate direction block `P` against `[Y, X, W]` with zero extra matvecs.
///    - Forms the small projected matrix `H_S = Sᵀ A S` over the contiguous workspace
///      `S = [X, W, P]` in a single GPU `gemm`, solves the small symmetric eigenproblem in `f64`,
///      and updates `X`, `A X`, `B X`, `P`, `A P`, `B P` via GPU `gemm`.
///    - In `f32`, refreshes `A X` and `B X` every 25 iterations to eliminate recursive drift.
/// 3. Computes exact final Rayleigh quotients `(xⱼᵀ A xⱼ) / (xⱼᵀ B xⱼ)` and true residual 2-norms
///    `‖A xⱼ - λⱼ B xⱼ‖₂` on the returned `k` eigenpairs.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate buffers and launch GPU kernels.
/// - `a`: Symmetric `n × n` operator `A`.
/// - `b_op`: Optional symmetric positive-definite `n × n` mass/metric operator `B` (`None` for
///   standard `A x = λ x`).
/// - `precond`: Symmetric positive-definite preconditioner for `A` (or shifted `A - σ B`).
/// - `config`: Solver configuration ([`LobpcgConfig`]).
/// - `x0`: Optional `n × b₀` initial eigenvector guesses on device.
/// - `constraints`: Optional `n × m_c` deflation subspace on device; returned eigenvectors satisfy
///   `Yᵀ B X = 0`.
///
/// # Returns
/// A [`SparseEigenResult`] containing the `k` extremal generalized eigenvalues, `B`-orthonormal
/// eigenvectors `X` (`n × k`, `Xᵀ B X = Iₖ`), exact residual 2-norms `‖A xⱼ - λⱼ B xⱼ‖₂`, and
/// convergence statistics.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `n == 0`, `num_eigenvalues == 0`, `config.target` is
///   not `SmallestAlgebraic` or `LargestAlgebraic`, `k` exceeds `n - n_constraints`, or `k`
///   linearly independent initial vectors cannot be constructed.
/// - [`LibreSparseError::DimensionMismatch`] if `b_op`, `x0`, or `constraints` does not have
///   `n` rows.
///
/// # References
/// - Knyazev, A. V. (2001). Toward the optimal preconditioned eigensolver: Locally optimal block
///   preconditioned conjugate gradient method. *SIAM Journal on Scientific Computing*, 23(2),
///   517–541.
/// - Hetmaniuk, U., & Lehoucq, R. (2006). Basis selection in LOBPCG. *Journal of Computational
///   Physics*, 218(1), 324–332.
/// - Duersch, J. A., Shao, M., Yang, C., & Gu, M. (2018). A robust and efficient implementation
///   of LOBPCG. *SIAM Journal on Scientific Computing*, 40(5), C655–C676.
pub fn lobpcg_solve_generalized<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &dyn LinearOperator<R, F>,
    b_op: Option<&dyn LinearOperator<R, F>>,
    precond: &dyn Preconditioner<R, F>,
    config: &LobpcgConfig,
    x0: Option<&DenseMatrix<R, F>>,
    constraints: Option<&DenseMatrix<R, F>>,
) -> Result<SparseEigenResult<R, F>> {
    let n = a.nrows();
    let k = config.num_eigenvalues;
    if n == 0 || k == 0 {
        return Err(LibreSparseError::InvalidConfig(
            "lobpcg requires matrix dimension n > 0 and num_eigenvalues > 0".to_string(),
        ));
    }
    if !matches!(
        config.target,
        EigenTarget::SmallestAlgebraic | EigenTarget::LargestAlgebraic
    ) {
        return Err(LibreSparseError::InvalidConfig(format!(
            "lobpcg supports EigenTarget::SmallestAlgebraic or LargestAlgebraic (got {:?}); use lanczos_eig or shift_invert_sym_eig for magnitude/interior targets",
            config.target
        )));
    }
    if let Some(b) = b_op
        && b.nrows() != n
    {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lobpcg_solve_generalized (B dim)",
            expected: n,
            actual: b.nrows(),
        });
    }

    let eps = scalar_eps::<F>();
    let tau_svqb = if core::mem::size_of::<F>() <= 4 {
        1.0e-5
    } else {
        1.0e-11
    };

    // 1. Orthonormalize optional deflation constraints Y with respect to B.
    let (y_ortho, by_ortho) = if let Some(y_in) = constraints {
        if y_in.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "lobpcg constraints nrows",
                expected: n,
                actual: y_in.nrows(),
            });
        }
        if y_in.ncols() > 0 {
            let by_raw = apply_b_block_opt(client, b_op, y_in)?;
            let (yo, _, byo, _) =
                svqb_b_orthonormalize_opt(client, y_in, None, by_raw.as_ref(), tau_svqb)?;
            let (yo, _, byo, _) =
                svqb_b_orthonormalize_opt(client, &yo, None, byo.as_ref(), tau_svqb)?;
            (Some(yo), byo)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    let n_constraints = y_ortho.as_ref().map_or(0, |m| m.ncols());
    let avail_dim = n.saturating_sub(n_constraints);
    if k > avail_dim {
        return Err(LibreSparseError::InvalidConfig(format!(
            "lobpcg requested num_eigenvalues={k} exceeds available deflated dimension {avail_dim} (n={n}, constraints={n_constraints})"
        )));
    }

    let block_size = config.block_size.unwrap_or(k).max(k).min(avail_dim);
    let sign = match config.target {
        EigenTarget::SmallestAlgebraic => 1.0f64,
        EigenTarget::LargestAlgebraic => -1.0f64,
        _ => unreachable!(),
    };

    // 2. Build initial block X (n x block_size), orthogonalize against Y, and B-orthonormalize.
    let mut x = if let Some(x_init) = x0 {
        if x_init.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "lobpcg initial guess x0 nrows",
                expected: n,
                actual: x_init.nrows(),
            });
        }
        if x_init.ncols() >= block_size {
            let cols: Vec<usize> = (0..block_size).collect();
            gather_dense_cols(client, x_init, &cols)?
        } else {
            let mut full = random_gaussian_matrix::<R, F>(client, n, block_size, config.seed);
            let mut dst_view = full.submatrix_mut(0, 0, n, x_init.ncols())?;
            dst_view.copy_from(client, x_init.as_view())?;
            full
        }
    } else {
        random_gaussian_matrix::<R, F>(client, n, block_size, config.seed)
    };

    let mut matvecs = 0usize;
    let mut bx = apply_b_block_opt(client, b_op, &x)?;
    if let Some(ref yo) = y_ortho {
        let byo_view = by_ortho.as_ref().unwrap_or(yo).as_view();
        for _ in 0..2 {
            let mut xv = x.as_view_mut();
            let mut bxv = bx.as_mut().map(|m| m.as_view_mut());
            project_out_b_ortho_views(
                client,
                yo.as_view(),
                None,
                byo_view,
                &mut xv,
                None,
                bxv.as_mut(),
            )?;
        }
    }
    let (mut x, _, mut bx, _) = svqb_b_orthonormalize_opt(client, &x, None, bx.as_ref(), tau_svqb)?;
    if x.ncols() < block_size {
        let deficit = block_size - x.ncols();
        let mut extra =
            random_gaussian_matrix::<R, F>(client, n, deficit, config.seed ^ 0x9e37_79b9_7f4a_7c15);
        let mut b_extra = apply_b_block_opt(client, b_op, &extra)?;
        for _ in 0..2 {
            if let Some(ref yo) = y_ortho {
                let byo_view = by_ortho.as_ref().unwrap_or(yo).as_view();
                let mut ev = extra.as_view_mut();
                let mut bev = b_extra.as_mut().map(|m| m.as_view_mut());
                project_out_b_ortho_views(
                    client,
                    yo.as_view(),
                    None,
                    byo_view,
                    &mut ev,
                    None,
                    bev.as_mut(),
                )?;
            }
            let bx_view = bx.as_ref().unwrap_or(&x).as_view();
            let mut ev = extra.as_view_mut();
            let mut bev = b_extra.as_mut().map(|m| m.as_view_mut());
            project_out_b_ortho_views(
                client,
                x.as_view(),
                None,
                bx_view,
                &mut ev,
                None,
                bev.as_mut(),
            )?;
        }
        let (extra, _, b_extra, _) =
            svqb_b_orthonormalize_opt(client, &extra, None, b_extra.as_ref(), tau_svqb)?;
        let cur_b = x.ncols();
        let new_b = cur_b + extra.ncols();
        let mut x_comb = DenseMatrix::<R, F>::zeros(client, n, new_b);
        if cur_b > 0 {
            x_comb
                .submatrix_mut(0, 0, n, cur_b)?
                .copy_from(client, x.as_view())?;
        }
        if extra.ncols() > 0 {
            x_comb
                .submatrix_mut(0, cur_b, n, extra.ncols())?
                .copy_from(client, extra.as_view())?;
        }
        let bx_comb = if b_op.is_some() {
            let mut comb = DenseMatrix::<R, F>::zeros(client, n, new_b);
            if let Some(ref bxm) = bx
                && cur_b > 0
            {
                comb.submatrix_mut(0, 0, n, cur_b)?
                    .copy_from(client, bxm.as_view())?;
            }
            if let Some(ref bem) = b_extra
                && extra.ncols() > 0
            {
                comb.submatrix_mut(0, cur_b, n, extra.ncols())?
                    .copy_from(client, bem.as_view())?;
            }
            Some(comb)
        } else {
            None
        };
        let (xo, _, bxo, _) =
            svqb_b_orthonormalize_opt(client, &x_comb, None, bx_comb.as_ref(), tau_svqb)?;
        x = xo;
        bx = bxo;
    }

    let b_dim = x.ncols();
    if b_dim < k {
        return Err(LibreSparseError::InvalidConfig(format!(
            "lobpcg could not construct {k} linearly independent initial vectors (got {b_dim})"
        )));
    }

    // Initial AX = A * X and initial Rayleigh-Ritz rotation.
    let mut ax = DenseMatrix::<R, F>::uninit(client, n, b_dim);
    a.apply_mat(client, &x, &mut ax)?;
    matvecs += b_dim;

    let mut lambdas = {
        let mut h_xx = small_gram_views_f64(client, x.as_view(), ax.as_view())?;
        if sign < 0.0 {
            for v in &mut h_xx {
                *v = -*v;
            }
        }
        let (evals, evecs) = cpu_sym_eigen(b_dim, &h_xx);
        let c_dev = f64_col_major_to_dense::<R, F>(client, b_dim, b_dim, &evecs)?;

        let mut x_rot = DenseMatrix::<R, F>::uninit(client, n, b_dim);
        let mut ax_rot = DenseMatrix::<R, F>::uninit(client, n, b_dim);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            &x,
            &c_dev,
            F::new(0.0),
            &mut x_rot,
        )?;
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            &ax,
            &c_dev,
            F::new(0.0),
            &mut ax_rot,
        )?;
        if let Some(ref bxm) = bx {
            let mut bx_rot = DenseMatrix::<R, F>::uninit(client, n, b_dim);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                bxm,
                &c_dev,
                F::new(0.0),
                &mut bx_rot,
            )?;
            bx = Some(bx_rot);
        }
        x = x_rot;
        ax = ax_rot;
        evals.into_iter().map(|v| sign * v).collect::<Vec<f64>>()
    };

    // Pre-allocated contiguous subspace workspace S = [X, W, P] (n x 3*b_dim), AS, and optional BS.
    let max_s = 3 * b_dim;
    let mut s_buf = DenseMatrix::<R, F>::uninit(client, n, max_s);
    let mut as_buf = DenseMatrix::<R, F>::uninit(client, n, max_s);
    let mut bs_buf = b_op.map(|_| DenseMatrix::<R, F>::uninit(client, n, max_s));
    let mut r_mat = DenseMatrix::<R, F>::uninit(client, n, b_dim);

    // Conjugate search direction state (empty on iteration 0).
    type SearchDirTriple<R, F> = (
        DenseMatrix<R, F>,
        DenseMatrix<R, F>,
        Option<DenseMatrix<R, F>>,
    );
    let mut p_opt: Option<SearchDirTriple<R, F>> = None;

    let mut iterations = 0usize;
    let mut converged = false;
    let mut num_converged = 0usize;
    let eff_tol = config.tol.max(eps * 4.0);

    for iter in 0..config.max_iter {
        // 1. Compute block residual R = AX - BX * diag(lambdas) and column 2-norms in 2 launches.
        {
            let bx_ref = bx.as_ref().unwrap_or(&x);
            compute_block_residual(client, &ax, bx_ref, &lambdas, &mut r_mat)?;
        }
        let res_norms = dense_col_norms(client, &r_mat)?;

        let mut active_cols = Vec::with_capacity(b_dim);
        let mut conv_k = 0usize;
        for j in 0..b_dim {
            let threshold = eff_tol * (1.0 + lambdas[j].abs());
            let is_conv = res_norms[j] <= threshold;
            if j < k && is_conv {
                conv_k += 1;
            }
            if !config.locking || !is_conv {
                active_cols.push(j);
            }
        }
        num_converged = conv_k;
        if conv_k >= k {
            converged = true;
            iterations = iter;
            break;
        }
        if active_cols.is_empty() {
            active_cols = (0..k).collect();
        }
        iterations = iter + 1;

        // 2. Apply preconditioner to active residual columns: W = M^{-1} R_active.
        let r_act = if active_cols.len() == b_dim {
            r_mat.clone_device(client)
        } else {
            gather_dense_cols(client, &r_mat, &active_cols)?
        };
        let mut w = DenseMatrix::<R, F>::zeros(client, n, r_act.ncols());
        precond.apply_mat(client, &r_act, &mut w)?;

        // 3. Explicit CGS2 B-orthogonalization of W against [Y, X] + adaptive SVQB.
        for _ in 0..2 {
            if let Some(ref yo) = y_ortho {
                let byo_view = by_ortho.as_ref().unwrap_or(yo).as_view();
                let mut wv = w.as_view_mut();
                project_out_b_ortho_views(
                    client,
                    yo.as_view(),
                    None,
                    byo_view,
                    &mut wv,
                    None,
                    None,
                )?;
            }
            let bx_view = bx.as_ref().unwrap_or(&x).as_view();
            let mut wv = w.as_view_mut();
            project_out_b_ortho_views(client, x.as_view(), None, bx_view, &mut wv, None, None)?;
        }
        let bw_raw = apply_b_block_opt(client, b_op, &w)?;
        let (mut w, _, mut bw, w_well_cond) =
            svqb_b_orthonormalize_opt(client, &w, None, bw_raw.as_ref(), tau_svqb)?;
        if w.ncols() > 0 && !w_well_cond {
            if let Some(ref yo) = y_ortho {
                let byo_view = by_ortho.as_ref().unwrap_or(yo).as_view();
                let mut wv = w.as_view_mut();
                let mut bwv = bw.as_mut().map(|m| m.as_view_mut());
                project_out_b_ortho_views(
                    client,
                    yo.as_view(),
                    None,
                    byo_view,
                    &mut wv,
                    None,
                    bwv.as_mut(),
                )?;
            }
            let bx_view = bx.as_ref().unwrap_or(&x).as_view();
            let mut wv = w.as_view_mut();
            let mut bwv = bw.as_mut().map(|m| m.as_view_mut());
            project_out_b_ortho_views(
                client,
                x.as_view(),
                None,
                bx_view,
                &mut wv,
                None,
                bwv.as_mut(),
            )?;
            let (w2, _, bw2, _) =
                svqb_b_orthonormalize_opt(client, &w, None, bw.as_ref(), tau_svqb)?;
            w = w2;
            bw = bw2;
        }
        let m_w = w.ncols();
        if m_w == 0 {
            break;
        }

        // Compute AW = A * W (the ONLY matvec block of A per LOBPCG iteration!).
        let mut aw = DenseMatrix::<R, F>::uninit(client, n, m_w);
        a.apply_mat(client, &w, &mut aw)?;
        matvecs += m_w;

        // Pack [X, W] into contiguous workspace S[:, 0..b_dim+m_w], AS[:, 0..b_dim+m_w], (and BS).
        let xw_cols = b_dim + m_w;
        s_buf
            .submatrix_mut(0, 0, n, b_dim)?
            .copy_from(client, x.as_view())?;
        s_buf
            .submatrix_mut(0, b_dim, n, m_w)?
            .copy_from(client, w.as_view())?;
        as_buf
            .submatrix_mut(0, 0, n, b_dim)?
            .copy_from(client, ax.as_view())?;
        as_buf
            .submatrix_mut(0, b_dim, n, m_w)?
            .copy_from(client, aw.as_view())?;
        if let Some(ref mut bsb) = bs_buf {
            if let Some(ref bxm) = bx {
                bsb.submatrix_mut(0, 0, n, b_dim)?
                    .copy_from(client, bxm.as_view())?;
            }
            if let Some(ref bwm) = bw {
                bsb.submatrix_mut(0, b_dim, n, m_w)?
                    .copy_from(client, bwm.as_view())?;
            }
        }

        // 4. Explicit CGS2 B-orthogonalization of P against contiguous [X, W] + adaptive SVQB (0 matvecs!).
        let m_p = if let Some((mut p, mut ap, mut bp)) = p_opt.take() {
            if p.ncols() > 0 {
                let xw_view = s_buf.submatrix(0, 0, n, xw_cols)?;
                let axw_view = as_buf.submatrix(0, 0, n, xw_cols)?;
                let bxw_view = bs_buf
                    .as_ref()
                    .unwrap_or(&s_buf)
                    .submatrix(0, 0, n, xw_cols)?;
                for _ in 0..2 {
                    if let Some(ref yo) = y_ortho {
                        let byo_view = by_ortho.as_ref().unwrap_or(yo).as_view();
                        let mut pv = p.as_view_mut();
                        let mut bpv = bp.as_mut().map(|m| m.as_view_mut());
                        project_out_b_ortho_views(
                            client,
                            yo.as_view(),
                            None,
                            byo_view,
                            &mut pv,
                            None,
                            bpv.as_mut(),
                        )?;
                    }
                    let mut pv = p.as_view_mut();
                    let mut apv = ap.as_view_mut();
                    let mut bpv = bp.as_mut().map(|m| m.as_view_mut());
                    project_out_b_ortho_views(
                        client,
                        xw_view,
                        Some(axw_view),
                        bxw_view,
                        &mut pv,
                        Some(&mut apv),
                        bpv.as_mut(),
                    )?;
                }
                let (mut p_o, ap_o_opt, mut bp_o, p_well_cond) =
                    svqb_b_orthonormalize_opt(client, &p, Some(&ap), bp.as_ref(), tau_svqb)?;
                if p_o.ncols() > 0 {
                    let mut ap_o = ap_o_opt.expect("ap provided");
                    if !p_well_cond {
                        let mut pv = p_o.as_view_mut();
                        let mut apv = ap_o.as_view_mut();
                        let mut bpv = bp_o.as_mut().map(|m| m.as_view_mut());
                        project_out_b_ortho_views(
                            client,
                            xw_view,
                            Some(axw_view),
                            bxw_view,
                            &mut pv,
                            Some(&mut apv),
                            bpv.as_mut(),
                        )?;
                        let (p2, ap2_opt, bp2, _) = svqb_b_orthonormalize_opt(
                            client,
                            &p_o,
                            Some(&ap_o),
                            bp_o.as_ref(),
                            tau_svqb,
                        )?;
                        p_o = p2;
                        ap_o = ap2_opt.expect("ap provided");
                        bp_o = bp2;
                    }
                    let mp = p_o.ncols();
                    if mp > 0 {
                        s_buf
                            .submatrix_mut(0, xw_cols, n, mp)?
                            .copy_from(client, p_o.as_view())?;
                        as_buf
                            .submatrix_mut(0, xw_cols, n, mp)?
                            .copy_from(client, ap_o.as_view())?;
                        if let (Some(bsb), Some(bpm)) = (bs_buf.as_mut(), bp_o.as_ref()) {
                            bsb.submatrix_mut(0, xw_cols, n, mp)?
                                .copy_from(client, bpm.as_view())?;
                        }
                    }
                    mp
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };

        let m_s = xw_cols + m_p;

        // 5. Single-GEMM Rayleigh-Ritz projection: H_S = S^T * AS (m_s x m_s) with 1 host sync!
        let mut h_s = small_gram_views_f64(
            client,
            s_buf.submatrix(0, 0, n, m_s)?,
            as_buf.submatrix(0, 0, n, m_s)?,
        )?;
        // Symmetrize & apply sign for LargestAlgebraic.
        for j in 0..m_s {
            h_s[j + j * m_s] *= sign;
            for i in (j + 1)..m_s {
                let sym = 0.5 * sign * (h_s[i + j * m_s] + h_s[j + i * m_s]);
                h_s[i + j * m_s] = sym;
                h_s[j + i * m_s] = sym;
            }
        }

        let (evals_s, evecs_s) = cpu_sym_eigen(m_s, &h_s);
        for j in 0..b_dim {
            lambdas[j] = sign * evals_s[j];
        }

        // 6. Single-GEMM updates:
        //    X_new = S * C_X (m_s x b_dim),  P_new = [W, P] * C_WP ((m_w + m_p) x b_dim).
        let n_wp = m_w + m_p;
        let mut c_x_host = vec![0.0f64; m_s * b_dim];
        let mut c_wp_host = vec![0.0f64; n_wp * b_dim];
        for j in 0..b_dim {
            for i in 0..m_s {
                c_x_host[i + j * m_s] = evecs_s[i + j * m_s];
            }
            for i in 0..n_wp {
                c_wp_host[i + j * n_wp] = evecs_s[(b_dim + i) + j * m_s];
            }
        }
        let c_x_dev = f64_col_major_to_dense::<R, F>(client, m_s, b_dim, &c_x_host)?;
        let c_wp_dev = f64_col_major_to_dense::<R, F>(client, n_wp, b_dim, &c_wp_host)?;

        let s_all = s_buf.submatrix(0, 0, n, m_s)?;
        let as_all = as_buf.submatrix(0, 0, n, m_s)?;
        let wp_view = s_buf.submatrix(0, b_dim, n, n_wp)?;
        let awp_view = as_buf.submatrix(0, b_dim, n, n_wp)?;

        let mut x_new = DenseMatrix::<R, F>::uninit(client, n, b_dim);
        let mut ax_new = DenseMatrix::<R, F>::uninit(client, n, b_dim);
        let mut p_new = DenseMatrix::<R, F>::uninit(client, n, b_dim);
        let mut ap_new = DenseMatrix::<R, F>::uninit(client, n, b_dim);

        {
            let mut xv = x_new.as_view_mut();
            gemm_view(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                s_all,
                c_x_dev.as_view(),
                F::new(0.0),
                &mut xv,
            )?;
            let mut axv = ax_new.as_view_mut();
            gemm_view(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                as_all,
                c_x_dev.as_view(),
                F::new(0.0),
                &mut axv,
            )?;
            let mut pv = p_new.as_view_mut();
            gemm_view(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                wp_view,
                c_wp_dev.as_view(),
                F::new(0.0),
                &mut pv,
            )?;
            let mut apv = ap_new.as_view_mut();
            gemm_view(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::new(1.0),
                awp_view,
                c_wp_dev.as_view(),
                F::new(0.0),
                &mut apv,
            )?;
        }

        let (bx_new, bp_new) = if let Some(ref bsb) = bs_buf {
            let bs_all = bsb.submatrix(0, 0, n, m_s)?;
            let bwp_view = bsb.submatrix(0, b_dim, n, n_wp)?;
            let mut bxn = DenseMatrix::<R, F>::uninit(client, n, b_dim);
            let mut bpn = DenseMatrix::<R, F>::uninit(client, n, b_dim);
            {
                let mut bxv = bxn.as_view_mut();
                gemm_view(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    bs_all,
                    c_x_dev.as_view(),
                    F::new(0.0),
                    &mut bxv,
                )?;
                let mut bpv = bpn.as_view_mut();
                gemm_view(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::new(1.0),
                    bwp_view,
                    c_wp_dev.as_view(),
                    F::new(0.0),
                    &mut bpv,
                )?;
            }
            (Some(bxn), Some(bpn))
        } else {
            (None, None)
        };

        x = x_new;
        ax = ax_new;
        bx = bx_new;

        // Periodically refresh AX and BX in f32 (every 25 iterations) to prevent recursive drift.
        if core::mem::size_of::<F>() <= 4 && (iter + 1).is_multiple_of(25) {
            let (xo, _, _, _) = svqb_b_orthonormalize_opt(client, &x, None, bx.as_ref(), tau_svqb)?;
            if xo.ncols() == b_dim {
                x = xo;
                bx = apply_b_block_opt(client, b_op, &x)?;
                a.apply_mat(client, &x, &mut ax)?;
                matvecs += b_dim;
            }
        }

        p_opt = Some((p_new, ap_new, bp_new));
    }

    // Extract the requested `k` eigenvectors and compute exact final Rayleigh quotients & residuals.
    let cols_k: Vec<usize> = (0..k).collect();
    let x_k = gather_dense_cols(client, &x, &cols_k)?;
    let bx_k = apply_b_block_opt(client, b_op, &x_k)?;
    let mut ax_k = DenseMatrix::<R, F>::uninit(client, n, k);
    a.apply_mat(client, &x_k, &mut ax_k)?;
    matvecs += k;

    let bx_k_ref = bx_k.as_ref().unwrap_or(&x_k);
    let mut exact_evals = Vec::with_capacity(k);
    let g_ax = small_gram_views_f64(client, x_k.as_view(), ax_k.as_view())?;
    let g_bx = small_gram_views_f64(client, x_k.as_view(), bx_k_ref.as_view())?;
    for j in 0..k {
        let denom = g_bx[j + j * k];
        let lam = if denom.abs() > 1.0e-300 {
            g_ax[j + j * k] / denom
        } else {
            lambdas[j]
        };
        exact_evals.push(lam);
    }

    let mut final_res = DenseMatrix::<R, F>::uninit(client, n, k);
    compute_block_residual(client, &ax_k, bx_k_ref, &exact_evals, &mut final_res)?;
    let residual_norms = dense_col_norms(client, &final_res)?;

    let mut final_conv = 0usize;
    for j in 0..k {
        if residual_norms[j] <= eff_tol * (1.0 + exact_evals[j].abs()) {
            final_conv += 1;
        }
    }
    if final_conv >= k {
        converged = true;
    }
    num_converged = final_conv.max(num_converged.min(k));

    Ok(SparseEigenResult {
        eigenvalues: exact_evals,
        eigenvectors: x_k,
        residual_norms,
        converged,
        num_converged,
        iterations,
        matvecs,
    })
}
