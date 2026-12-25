//! Portable GPU Krylov iterative linear solvers for normal equations, general non-symmetric
//! systems, and symmetric indefinite systems.
//!
//! # Solvers
//! - [`CgnrSolver`] / [`cgnr_solve`]: Preconditioned Conjugate Gradient on the Normal Equations
//!   (CGNR) for damped least-squares systems `(Jᵀ J + D²) x = Jᵀ b` using paired CSR transpose
//!   operators ([`CsrTransposePair`]).
//! - [`BiCgStabSolver`] / [`bicgstab_solve`]: Short-recurrence right-preconditioned BiCGSTAB for
//!   general non-symmetric systems `A x = b` with `O(n)` memory footprint.
//! - [`GmresSolver`] / [`gmres_solve`]: Restarted right-preconditioned `GMRES(m)` using BLAS-2
//!   Classical Gram-Schmidt with reorthogonalization (CGS2 / DGKS) for robust convergence on
//!   general non-symmetric systems `A x = b`.
//! - [`MinresSolver`] / [`minres_solve`]: Preconditioned MINRES via 3-term Lanczos recurrence and
//!   Givens QR factorization for symmetric indefinite systems `A x = b` (such as KKT, saddle-point,
//!   and Helmholtz problems) paired with an SPD preconditioner `M`.
//!
//! All workspace structs pre-allocate GPU working vectors so repeated solves execute with zero
//! per-iteration GPU allocations across CUDA, Vulkan SPIR-V, and WebGPU/WGSL backends.
//!
//! # References
//! - Y. Saad and M. H. Schultz (1986), *GMRES: A Generalized Minimal Residual Algorithm for
//!   Solving Nonsymmetric Linear Systems*, SIAM J. Sci. Stat. Comput., 7(3):856–869.
//! - H. A. van der Vorst (1992), *Bi-CGSTAB: A Fast and Smoothly Converging Variant of Bi-CG
//!   for the Solution of Nonsymmetric Linear Systems*, SIAM J. Sci. Stat. Comput., 13(2):631–644.
//! - C. C. Paige and M. A. Saunders (1975), *Solution of Sparse Indefinite Systems of Linear
//!   Equations*, SIAM J. Numer. Anal., 12(4):617–629.
//! - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM.

use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{DotScratch, add_diag_sq_mul, axpy, dot_into_with_scratch, scal};
use crate::blas2::gemv;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::pcg::{IterativeConfig, PcgSolver, SolveReport};
use crate::spmm::CsrTransposePlan;
use crate::spmv::csr_spmv;
use crate::traits::{LinearOperator, Preconditioner, RectangularOperator};
use crate::types::{CsrMatrix, DeviceScalar, DeviceVec, best_vector_size, launch_config_1d};

// ============================================================================
// CSR Transpose Pair & GMRES Config
// ============================================================================

/// Paired `(A, Aᵀ)` CSR operator implementing [`RectangularOperator`] for atomic-free forward
/// and transpose sparse matrix-vector and matrix-matrix products.
///
/// # Usage and Pairing
/// Designed for rectangular and least-squares Krylov solvers—[`CgnrSolver`],
/// [`LsqrSolver`](crate::LsqrSolver), and [`LsmrSolver`](crate::LsmrSolver)—as well as nonlinear
/// least-squares optimizers ([`LevenbergMarquardtSolver`](crate::LevenbergMarquardtSolver),
/// [`DoglegSolver`](crate::DoglegSolver)) where both `y = A x` and `y = Aᵀ x` are evaluated at
/// every iteration.
///
/// Storing `Aᵀ` explicitly in CSR format avoids floating-point atomics during transpose SpMV and
/// SpMM, ensuring deterministic execution across CUDA, Vulkan, and WebGPU backends. Retaining the
/// precomputed [`CsrTransposePlan`] allows [`Self::update_values`] and
/// [`Self::update_values_device`] to refresh `Aᵀ` in a single coalesced GPU gather launch with
/// zero re-sorting or allocations when the sparsity pattern is fixed across nonlinear steps.
pub struct CsrTransposePair<F: Float> {
    a: CsrMatrix<F>,
    a_t: CsrMatrix<F>,
    plan: CsrTransposePlan,
}

impl<F: Float + CubeElement> CsrTransposePair<F> {
    /// Analyze the sparsity pattern of `a` and materialize its explicit CSR transpose `Aᵀ` on the
    /// GPU.
    ///
    /// # Parameters
    /// - `client`: Compute client used for GPU buffer allocation and transpose kernel launches.
    /// - `a`: Ownership of the source `m × n` sparse matrix `A` in CSR format.
    ///
    /// # Returns
    /// A [`CsrTransposePair`] containing both `A`, `Aᵀ`, and the reusable [`CsrTransposePlan`].
    ///
    /// # Errors
    /// Propagates any [`LibreSparseError`] returned by [`CsrTransposePlan::analyze`] or
    /// [`CsrTransposePlan::transpose`] (such as [`LibreSparseError::InvalidCsr`] or
    /// [`LibreSparseError::DeviceError`]).
    pub fn new(client: &Client, a: CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "new")?;
        let plan = CsrTransposePlan::analyze(client, &a)?;
        let a_t = plan.transpose(client, &a)?;
        Ok(Self { a, a_t, plan })
    }

    /// Update the numeric values of `A` from a host slice and refresh `Aᵀ` on the GPU in a single
    /// coalesced gather launch (zero allocations).
    ///
    /// # Parameters
    /// - `client`: Compute client used for uploading values and launching the transpose gather.
    /// - `values`: Host slice of length `A.nnz()` containing updated nonzero entries in the exact
    ///   CSR ordering of `A`.
    ///
    /// # Returns
    /// `Ok(())` once both `A` and `Aᵀ` hold the updated numeric values.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `values.len() != A.nnz()`, or propagates
    /// device errors from [`CsrMatrix::update_values`] or [`CsrTransposePlan::update_values`].
    pub fn update_values(&mut self, client: &Client, values: &[F]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
        self.a.update_values(client, values)?;
        self.plan.update_values(client, &self.a, &mut self.a_t)
    }

    /// Update the numeric values of `A` from a device vector and refresh `Aᵀ` on the GPU in a
    /// single coalesced gather launch (zero host-device transfers or allocations).
    ///
    /// # Parameters
    /// - `client`: Compute client used for device copies and the transpose gather kernel.
    /// - `values`: Device vector of length `A.nnz()` containing updated nonzero entries in the
    ///   exact CSR ordering of `A`.
    ///
    /// # Returns
    /// `Ok(())` once both `A` and `Aᵀ` hold the updated numeric values.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DimensionMismatch`] if `values.len() != A.nnz()`, or propagates
    /// errors from [`CsrMatrix::update_values_device`] or [`CsrTransposePlan::update_values`].
    pub fn update_values_device(&mut self, client: &Client, values: &DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values_device")?;
        self.a.update_values_device(client, values)?;
        self.plan.update_values(client, &self.a, &mut self.a_t)
    }

    /// Borrow the forward `m × n` CSR matrix `A`.
    ///
    /// # Returns
    /// Shared reference to the stored [`CsrMatrix`] `A`.
    #[inline]
    pub fn matrix(&self) -> &CsrMatrix<F> {
        &self.a
    }

    /// Borrow the materialized `n × m` transpose CSR matrix `Aᵀ`.
    ///
    /// # Returns
    /// Shared reference to the stored [`CsrMatrix`] `Aᵀ`.
    #[inline]
    pub fn transpose_matrix(&self) -> &CsrMatrix<F> {
        &self.a_t
    }
}

impl<F: Float + CubeElement + num_traits::Float> RectangularOperator<F> for CsrTransposePair<F> {
    #[inline]
    fn nrows(&self) -> usize {
        self.a.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.a.ncols()
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        csr_spmv(client, F::new(1.0), &self.a, x, F::new(0.0), y)
    }

    fn apply_transpose(
        &self,
        client: &Client,
        x: &DeviceVec<F>,
        y: &mut DeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply_transpose")?;
        csr_spmv(client, F::new(1.0), &self.a_t, x, F::new(0.0), y)
    }

    fn apply_mat(&self, client: &Client, x: &DenseMatrix<F>, y: &mut DenseMatrix<F>) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        crate::spmm::csr_spmm(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.a,
            x,
            F::new(0.0),
            y,
        )
    }

    fn apply_transpose_mat(
        &self,
        client: &Client,
        x: &DenseMatrix<F>,
        y: &mut DenseMatrix<F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_transpose_mat")?;
        crate::spmm::csr_spmm(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.a_t,
            x,
            F::new(0.0),
            y,
        )
    }
}

/// Configuration for restarted right-preconditioned GMRES ([`GmresSolver`] / [`gmres_solve`])
/// and Flexible GMRES ([`FgmresSolver`](crate::FgmresSolver) / [`fgmres_solve`](crate::fgmres_solve)).
///
/// Controls the total Arnoldi iteration budget, Krylov subspace restart length `m`, stopping
/// tolerances `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`, and whether two-pass Classical Gram–Schmidt
/// reorthogonalization (CGS2 / DGKS) is applied.
#[derive(Debug, Clone, Copy)]
pub struct GmresConfig {
    /// Maximum total Arnoldi iterations (matrix-vector products) across all restart cycles.
    /// Must be `≥ 1` (default: `1_000`).
    pub max_iters: usize,
    /// Krylov subspace restart dimension `m` (must be `≥ 1`; default: `30`). Larger values
    /// reduce stagnation on non-normal or indefinite systems at the cost of `O(n · m)` basis
    /// memory (`O(2 n · m)` for FGMRES) and `O(n · m²)` orthogonalization work per cycle.
    pub restart: usize,
    /// Relative residual tolerance: converges when `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`. Must be
    /// finite and `≥ 0.0` (default: `1e-8`).
    pub rtol: f64,
    /// Absolute residual tolerance floor: converges when `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
    /// Must be finite and `≥ 0.0` (default: `0.0`).
    pub atol: f64,
    /// Enable a second Classical Gram–Schmidt orthogonalization pass (CGS2 / Daniel–Gragg–
    /// Kaufman–Stewart) to preserve machine-precision Arnoldi basis orthogonality (default:
    /// `true`). Disabling halves BLAS-2 `gemv` orthogonalization cost at the risk of loss of
    /// orthogonality on ill-conditioned problems.
    pub reorthogonalize: bool,
}

impl Default for GmresConfig {
    fn default() -> Self {
        Self {
            max_iters: 1_000,
            restart: 30,
            rtol: 1e-8,
            atol: 0.0,
            reorthogonalize: true,
        }
    }
}

impl GmresConfig {
    fn validate(&self) -> Result<()> {
        if self.max_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "GmresConfig::max_iters must be >= 1".into(),
            ));
        }
        if self.restart == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "GmresConfig::restart must be >= 1".into(),
            ));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "GmresConfig::rtol must be finite and >= 0".into(),
            ));
        }
        if !self.atol.is_finite() || self.atol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "GmresConfig::atol must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Fused Krylov Helper Kernels
// ============================================================================

/// Zero-fill a device vector in-place (safe even if previous contents contain NaN).
#[cube(launch_unchecked)]
fn fill_zero_kernel<F: Float + CubeElement>(dst: &mut [F], n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    let z = F::new(0.0_f32);
    while i < limit {
        dst[i] = z;
        i += stride;
    }
}

fn zero_vec_in_place<F: Float + CubeElement>(client: &Client, dst: &mut DeviceVec<F>) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        fill_zero_kernel::launch_unchecked::<F>(client, cc, cd, dst.as_array_arg(), n as u32);
    }
}

/// BiCGSTAB fused search-direction update: `p[i] = r[i] + beta * (p[i] - omega * v[i])`.
#[cube(launch_unchecked)]
fn bicgstab_update_p_kernel<F: Float + CubeElement, N: Size>(
    r: &[Vector<F, N>],
    v: &[Vector<F, N>],
    p: &mut [Vector<F, N>],
    beta: InputScalar,
    omega: InputScalar,
    n_vecs: u32,
) {
    let beta = beta.get::<F>();
    let omega = omega.get::<F>();
    let vb = Vector::<F, N>::new(beta);
    let vo = Vector::<F, N>::new(omega);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        p[i] = r[i] + vb * (p[i] - vo * v[i]);
        i += stride;
    }
}

/// BiCGSTAB fused `s = r - alpha * v`.
#[cube(launch_unchecked)]
fn bicgstab_compute_s_kernel<F: Float + CubeElement, N: Size>(
    r: &[Vector<F, N>],
    v: &[Vector<F, N>],
    s: &mut [Vector<F, N>],
    alpha: InputScalar,
    n_vecs: u32,
) {
    let alpha = alpha.get::<F>();
    let va = Vector::<F, N>::new(alpha);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        s[i] = r[i] - va * v[i];
        i += stride;
    }
}

/// BiCGSTAB fused solution and residual update:
/// `x[i] += alpha * y[i] + omega * z[i]` and `r[i] = s[i] - omega * t[i]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bicgstab_update_x_r_kernel<F: Float + CubeElement, N: Size>(
    y: &[Vector<F, N>],
    z: &[Vector<F, N>],
    s: &[Vector<F, N>],
    t: &[Vector<F, N>],
    x: &mut [Vector<F, N>],
    r: &mut [Vector<F, N>],
    alpha: InputScalar,
    omega: InputScalar,
    n_vecs: u32,
) {
    let alpha = alpha.get::<F>();
    let omega = omega.get::<F>();
    let va = Vector::<F, N>::new(alpha);
    let vo = Vector::<F, N>::new(omega);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        x[i] = x[i] + va * y[i] + vo * z[i];
        r[i] = s[i] - vo * t[i];
        i += stride;
    }
}

/// Copy scaled vector `scale * src` into column `col` of column-major `dst` (`ld = nrows`).
#[cube(launch_unchecked)]
fn write_scaled_dense_col_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    scale: InputScalar,
    col_off_u32: u32,
    n_u32: u32,
) {
    let scale = scale.get::<F>();
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let col_off = col_off_u32 as usize;
    let n = n_u32 as usize;
    while i < n {
        dst[col_off + i] = scale * src[i];
        i += stride;
    }
}

/// Copy column `col` of column-major `src` into vector `dst`.
#[cube(launch_unchecked)]
fn read_dense_col_kernel<F: Float>(src: &[F], dst: &mut [F], col_off_u32: u32, n_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let col_off = col_off_u32 as usize;
    let n = n_u32 as usize;
    while i < n {
        dst[i] = src[col_off + i];
        i += stride;
    }
}

/// MINRES fused direction + solution update:
/// `w_new = (y - oldeps * w1 - delta * w2) * inv_gamma`, `x += phi * w_new`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn minres_update_w_x_kernel<F: Float + CubeElement, N: Size>(
    y: &[Vector<F, N>],
    w1: &[Vector<F, N>],
    w2: &[Vector<F, N>],
    w_out: &mut [Vector<F, N>],
    x: &mut [Vector<F, N>],
    oldeps: InputScalar,
    delta: InputScalar,
    inv_gamma: InputScalar,
    phi: InputScalar,
    n_vecs: u32,
) {
    let oldeps = oldeps.get::<F>();
    let delta = delta.get::<F>();
    let inv_gamma = inv_gamma.get::<F>();
    let phi = phi.get::<F>();
    let ve = Vector::<F, N>::new(oldeps);
    let vd = Vector::<F, N>::new(delta);
    let vig = Vector::<F, N>::new(inv_gamma);
    let vp = Vector::<F, N>::new(phi);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        let wn = (y[i] - ve * w1[i] - vd * w2[i]) * vig;
        w_out[i] = wn;
        x[i] = x[i] + vp * wn;
        i += stride;
    }
}

/// Compute `out = scale * src`.
#[cube(launch_unchecked)]
fn scale_copy_kernel<F: Float + CubeElement, N: Size>(
    src: &[Vector<F, N>],
    dst: &mut [Vector<F, N>],
    scale: InputScalar,
    n_vecs: u32,
) {
    let scale = scale.get::<F>();
    let vs = Vector::<F, N>::new(scale);
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n_vecs as usize;
    while i < limit {
        dst[i] = vs * src[i];
        i += stride;
    }
}

/// Helper: dot product returning `f64` using preallocated scratch (zero GPU allocations).
fn dot_f64_scratch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DeviceVec<F>,
    b: &DeviceVec<F>,
    out: &mut DeviceScalar<F>,
    scratch: &mut DotScratch<F>,
) -> Result<f64> {
    dot_into_with_scratch(client, a, b, out, scratch)?;
    let v = out.to_host(client)?;
    Ok(num_traits::ToPrimitive::to_f64(&v).unwrap_or(f64::NAN))
}

#[inline]
fn f_from_f64<F: Float + num_traits::Float>(v: f64) -> F {
    <F as num_traits::NumCast>::from(v).unwrap_or_else(|| F::new(0.0))
}

#[inline]
fn f_to_f64<F: Float + num_traits::Float>(v: F) -> f64 {
    num_traits::ToPrimitive::to_f64(&v).unwrap_or(f64::NAN)
}

// ============================================================================
// 1. CGNR (Conjugate Gradient on Normal Equations: (J^T J + D^2) x = J^T b)
// ============================================================================

struct NormalEquationsOp<'a, F: Float, O: RectangularOperator<F> + ?Sized> {
    op: &'a O,
    diag_damping: Option<&'a DeviceVec<F>>,
    tmp_handle: Handle,
}

impl<F: Float + CubeElement, O: RectangularOperator<F> + ?Sized> LinearOperator<F>
    for NormalEquationsOp<'_, F, O>
{
    #[inline]
    fn nrows(&self) -> usize {
        self.op.ncols()
    }

    fn apply(&self, client: &Client, x: &DeviceVec<F>, y: &mut DeviceVec<F>) -> Result<()> {
        let mut tmp = DeviceVec::<F>::from_handle(self.tmp_handle.clone(), self.op.nrows());
        self.op.apply(client, x, &mut tmp)?;
        self.op.apply_transpose(client, &tmp, y)?;
        if let Some(d) = self.diag_damping {
            add_diag_sq_mul(client, d, x, y)?;
        }
        Ok(())
    }
}

/// Workspace-reusable Preconditioned Conjugate Gradient on the Normal Equations (**CGNR**)
/// solver for rectangular and damped least-squares systems:
///
/// `(Jᵀ J + diag(d)²) x = Jᵀ b`
///
/// # Usage and Pairing
/// Use `CgnrSolver` for well-to-moderately conditioned overdetermined least-squares problems and
/// Tikhonov-regularized / Levenberg–Marquardt / Gauss–Newton trust-region subproblems where
/// explicitly forming the normal matrix `Jᵀ J` is too dense or expensive. Because CGNR implicitly
/// applies `Jᵀ J + D²` via [`PcgSolver`], it benefits from `PcgSolver`'s device-resident scalar
/// inner loop and periodic host checks. For severely ill-conditioned rectangular systems where
/// squaring `κ(J)` causes stagnation, prefer [`LsqrSolver`](crate::LsqrSolver) or
/// [`LsmrSolver`](crate::LsmrSolver).
///
/// Pairs with any [`RectangularOperator`] (especially [`CsrTransposePair`] for atomic-free
/// forward/transpose SpMV) and a **fixed, symmetric positive-definite (SPD)** preconditioner on
/// `ℝⁿ` such as [`IdentityPreconditioner`](crate::IdentityPreconditioner),
/// [`JacobiPreconditioner`](crate::JacobiPreconditioner) (using column norms of `J` plus `d²`),
/// or [`BlockJacobiPreconditioner`](crate::BlockJacobiPreconditioner).
///
/// Pre-allocates the residual temporary, projected right-hand side `Jᵀ b`, and inner [`PcgSolver`]
/// buffers once in [`Self::new`] so repeated solves execute with **zero GPU allocations**.
///
/// # References
/// - M. R. Hestenes and E. Stiefel (1952), *Methods of Conjugate Gradients for Solving Linear
///   Systems*, J. Res. Natl. Bur. Stand., 49(6):409–436.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 8.3.
pub struct CgnrSolver<F: Float> {
    nrows: usize,
    ncols: usize,
    rhs: DeviceVec<F>,
    tmp: DeviceVec<F>,
    pcg: PcgSolver<F>,
}

impl<F: Float + CubeElement> CgnrSolver<F> {
    /// Allocate a reusable CGNR GPU workspace for `nrows × ncols` rectangular operators.
    ///
    /// # Parameters
    /// - `client`: Compute client used to allocate working vectors and the inner [`PcgSolver`].
    /// - `nrows`: Number of rows `m` of the rectangular operator `J`.
    /// - `ncols`: Number of columns `n` of the rectangular operator `J`.
    ///
    /// # Returns
    /// A [`CgnrSolver`] pre-allocated for `(nrows, ncols)` systems.
    pub fn new(client: &Client, nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            rhs: DeviceVec::<F>::uninit(client, ncols),
            tmp: DeviceVec::<F>::uninit(client, nrows),
            pcg: PcgSolver::<F>::new(client, ncols),
        }
    }

    /// Number of rows `m` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected row dimension `m` of `op` and length of `b`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected column dimension `n` of `op` and length of `x` (and optional `diag_damping`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<F: Float + CubeElement + num_traits::Float> CgnrSolver<F> {
    /// Solve the normal equations `(Jᵀ J + diag(d)²) x = Jᵀ b` reusing this workspace with
    /// **zero GPU allocations**.
    ///
    /// # Algorithm
    /// Forms the projected right-hand side `rhs = Jᵀ b` on the device, constructs a matrix-free
    /// symmetric positive-(semi)definite operator `y = Jᵀ (J x) + d² ⊙ x`, and solves the
    /// resulting `n × n` SPD system using the embedded [`PcgSolver`]. Stopping tolerances in
    /// `config` are applied to the normal-equation residual `‖Jᵀ b - (Jᵀ J + D²) x_k‖₂` relative
    /// to `‖Jᵀ b‖₂`.
    ///
    /// # References
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 8.3.
    ///
    /// # Parameters
    /// - `client`: Compute client used to launch GPU kernels.
    /// - `op`: Rectangular `m × n` Jacobian / design operator `J` implementing
    ///   [`RectangularOperator`].
    /// - `diag_damping`: Optional diagonal damping vector `d` of length `n` contributing
    ///   `diag(d)² x` (Levenberg–Marquardt / Tikhonov regularization); pass `None` for undamped
    ///   normal equations `Jᵀ J x = Jᵀ b`.
    /// - `precond`: Fixed SPD preconditioner `M` on `ℝⁿ` approximating `Jᵀ J + diag(d)²`.
    /// - `b`: Right-hand side vector of length `m` on the device.
    /// - `x`: Initial guess vector of length `n` on entry; overwritten in-place with the computed
    ///   solution on exit.
    /// - `config`: Iteration limit, relative/absolute normal-equation tolerances, and check
    ///   interval.
    ///
    /// # Returns
    /// A [`SolveReport`] summarizing convergence on the normal equations.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::EmptyInput`] if `nrows == 0` or `ncols == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op`, `b`, `x`, or `diag_damping` dimensions
    ///   do not match the workspace.
    /// - [`LibreSparseError::NumericalBreakdown`] if `Jᵀ J + D²` is singular along a search
    ///   direction (`pᵀ (Jᵀ J + D²) p ≤ 0`) or produces non-finite norms.
    /// - [`LibreSparseError::DeviceError`] or errors propagated from `op` or `precond`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve<O, P>(
        &mut self,
        client: &Client,
        op: &O,
        diag_damping: Option<&DeviceVec<F>>,
        precond: &P,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        O: RectangularOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let m = self.nrows;
        let n = self.ncols;
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("CgnrSolver::solve"));
        }
        if op.nrows() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CgnrSolver::solve (op.nrows vs workspace nrows)",
                expected: m,
                actual: op.nrows(),
            });
        }
        if op.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CgnrSolver::solve (op.ncols vs workspace ncols)",
                expected: n,
                actual: op.ncols(),
            });
        }
        if b.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CgnrSolver::solve (b length vs op.nrows)",
                expected: m,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CgnrSolver::solve (x length vs op.ncols)",
                expected: n,
                actual: x.len(),
            });
        }
        if let Some(d) = diag_damping
            && d.len() != n
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CgnrSolver::solve (diag_damping length vs op.ncols)",
                expected: n,
                actual: d.len(),
            });
        }

        // Form rhs = J^T b into pre-allocated buffer.
        op.apply_transpose(client, b, &mut self.rhs)?;

        let normal_op = NormalEquationsOp {
            op,
            diag_damping,
            tmp_handle: self.tmp.handle().clone(),
        };

        self.pcg
            .solve(client, &normal_op, precond, &self.rhs, x, config)
    }
}

/// Solve the normal equations `(Jᵀ J + diag(d)²) x = Jᵀ b` using Preconditioned Conjugate
/// Gradient on the Normal Equations (**CGNR**).
///
/// Convenience wrapper that allocates a temporary [`CgnrSolver`] workspace and calls
/// [`CgnrSolver::solve`]. For repeated solves of the same shape `(m, n)`, prefer reusing a
/// [`CgnrSolver`] to avoid per-call GPU allocations.
///
/// # Algorithm
/// Projects `rhs = Jᵀ b` and applies [`PcgSolver`] matrix-free to the SPD operator
/// `Jᵀ J + diag(d)²` without forming `Jᵀ J` explicitly.
///
/// # References
/// - M. R. Hestenes and E. Stiefel (1952), *Methods of Conjugate Gradients for Solving Linear
///   Systems*, J. Res. Natl. Bur. Stand., 49(6):409–436.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 8.3.
///
/// # Parameters
/// - `client`: Compute client used for GPU buffer allocation and kernel launches.
/// - `op`: Rectangular `m × n` operator `J` implementing [`RectangularOperator`].
/// - `diag_damping`: Optional diagonal damping vector `d` of length `n` (contributes `diag(d)² x`).
/// - `precond`: Fixed SPD preconditioner `M` on `ℝⁿ`.
/// - `b`: Right-hand side vector of length `m`.
/// - `x`: Initial guess vector of length `n` on entry; overwritten with the computed solution on
///   exit.
/// - `config`: Iteration limit, relative/absolute normal-equation tolerances, and check interval.
///
/// # Returns
/// A [`SolveReport`] reporting convergence status, iterations executed, and normal-equation
/// residual norms.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
/// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0` or `op.ncols() == 0`.
/// - [`LibreSparseError::DimensionMismatch`] if `b`, `x`, or `diag_damping` lengths do not match
///   `op`.
/// - Propagates [`LibreSparseError::NumericalBreakdown`], [`LibreSparseError::DeviceError`], and
///   operator/preconditioner errors from [`CgnrSolver::solve`].
#[allow(clippy::too_many_arguments)]
pub fn cgnr_solve<F, O, P>(
    client: &Client,
    op: &O,
    diag_damping: Option<&DeviceVec<F>>,
    precond: &P,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    O: RectangularOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "cgnr_solve")?;
    config.validate()?;
    let m = op.nrows();
    let n = op.ncols();
    if m == 0 || n == 0 {
        return Err(LibreSparseError::EmptyInput("cgnr_solve"));
    }
    if b.len() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "cgnr_solve b length vs op.nrows",
            expected: m,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "cgnr_solve x length vs op.ncols",
            expected: n,
            actual: x.len(),
        });
    }
    if let Some(d) = diag_damping
        && d.len() != n
    {
        return Err(LibreSparseError::DimensionMismatch {
            context: "cgnr_solve diag_damping length vs op.ncols",
            expected: n,
            actual: d.len(),
        });
    }

    let mut solver = CgnrSolver::<F>::new(client, m, n);
    solver.solve(client, op, diag_damping, precond, b, x, config)
}

// ============================================================================
// 2. Right-Preconditioned BiCGSTAB (General Non-Symmetric A x = b)
// ============================================================================

/// Workspace-reusable right-preconditioned **BiCGSTAB** (Bi-Conjugate Gradient Stabilized) solver
/// for general non-symmetric linear systems `A x = b`.
///
/// # Usage and Pairing
/// `BiCgStabSolver` is a short-recurrence Krylov solver with constant `O(n)` memory (8 working
/// vectors) and constant per-iteration work (2 operator applies and 2 preconditioner applies),
/// making it an attractive low-memory alternative to [`GmresSolver`] for large non-symmetric sparse
/// systems (e.g., convection-diffusion, CFD, electromagnetics, drift-diffusion). When BiCGSTAB
/// exhibits irregular residual spikes or breakdown on strongly non-normal matrices, consider
/// [`IdrsSolver`](crate::IdrsSolver) (still low-memory) or restarted [`GmresSolver`].
///
/// Pairs with any square [`LinearOperator`] and a fixed right preconditioner `M`—typically
/// [`Ilu0Preconditioner`](crate::Ilu0Preconditioner),
/// [`IlukPreconditioner`](crate::IlukPreconditioner),
/// [`IlutPreconditioner`](crate::IlutPreconditioner),
/// [`ParIlu0Preconditioner`](crate::ParIlu0Preconditioner),
/// [`JacobiPreconditioner`](crate::JacobiPreconditioner), or
/// [`SpaiPreconditioner`](crate::SpaiPreconditioner).
///
/// Pre-allocates all 8 working vectors and reduction scratch once in [`BiCgStabSolver::new`] so
/// repeated calls to [`BiCgStabSolver::solve`] execute with **zero GPU allocations**.
///
/// # References
/// - H. A. van der Vorst (1992), *Bi-CGSTAB: A Fast and Smoothly Converging Variant of Bi-CG
///   for the Solution of Nonsymmetric Linear Systems*, SIAM J. Sci. Stat. Comput., 13(2):631–644.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 7.4.2.
pub struct BiCgStabSolver<F: Float> {
    dim: usize,
    scratch: DotScratch<F>,
    scalar_tmp: DeviceScalar<F>,
    r: DeviceVec<F>,
    r_hat: DeviceVec<F>,
    p: DeviceVec<F>,
    v: DeviceVec<F>,
    y: DeviceVec<F>,
    s: DeviceVec<F>,
    z: DeviceVec<F>,
    t: DeviceVec<F>,
}

impl<F: Float + CubeElement> BiCgStabSolver<F> {
    /// Allocate a reusable BiCGSTAB GPU workspace for `n × n` linear systems.
    ///
    /// # Parameters
    /// - `client`: Compute client used to allocate the 8 working vectors and dot-product scratch.
    /// - `n`: System dimension (`op.nrows()`).
    ///
    /// # Returns
    /// An initialized [`BiCgStabSolver`] workspace for zero-allocation [`Self::solve`] calls.
    pub fn new(client: &Client, n: usize) -> Self {
        Self {
            dim: n,
            scratch: DotScratch::<F>::new(client, n),
            scalar_tmp: DeviceScalar::<F>::zero(client),
            r: DeviceVec::<F>::uninit(client, n),
            r_hat: DeviceVec::<F>::uninit(client, n),
            p: DeviceVec::<F>::uninit(client, n),
            v: DeviceVec::<F>::uninit(client, n),
            y: DeviceVec::<F>::uninit(client, n),
            s: DeviceVec::<F>::uninit(client, n),
            z: DeviceVec::<F>::uninit(client, n),
            t: DeviceVec::<F>::uninit(client, n),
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

impl<F: Float + CubeElement + num_traits::Float> BiCgStabSolver<F> {
    /// Solve a general non-symmetric linear system `A x = b` using right-preconditioned BiCGSTAB,
    /// reusing this workspace with **zero GPU allocations**.
    ///
    /// # Algorithm
    /// Implements van der Vorst's right-preconditioned BiCGSTAB for `(A M⁻¹) (M x) = b` with
    /// shadow residual `r̂ = r_0 = b - A x_0`:
    ///
    /// 1. `ρ_k = ⟨r̂, r_{k-1}⟩`, `β = (ρ_k / ρ_{k-1}) (α / ω)`,
    ///    `p_k = r_{k-1} + β (p_{k-1} - ω v_{k-1})`
    /// 2. `y = M⁻¹ p_k`, `v = A y`, `α = ρ_k / ⟨r̂, v⟩`, `s = r_{k-1} - α v` (early exit if
    ///    `‖s‖₂ ≤ max(atol, rtol · ‖b‖₂)`)
    /// 3. `z = M⁻¹ s`, `t = A z`, `ω = ⟨t, s⟩ / ⟨t, t⟩`
    /// 4. Fused GPU update `x_k = x_{k-1} + α y + ω z`, `r_k = s - ω t`, stopping when
    ///    `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
    ///
    /// Because right preconditioning is used, `‖r_k‖₂` directly tracks the true unpreconditioned
    /// residual norm.
    ///
    /// # References
    /// - H. A. van der Vorst (1992), *Bi-CGSTAB: A Fast and Smoothly Converging Variant of Bi-CG
    ///   for the Solution of Nonsymmetric Linear Systems*, SIAM J. Sci. Stat. Comput., 13(2):631–644.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 7.4.2.
    ///
    /// # Parameters
    /// - `client`: Compute client used to launch GPU kernels and scalar reductions.
    /// - `op`: Square `n × n` linear operator `A` implementing [`LinearOperator`].
    /// - `precond`: Fixed right preconditioner `M` implementing [`Preconditioner`].
    /// - `b`: Right-hand side vector of length `n` on the device.
    /// - `x`: Initial guess vector of length `n` on entry; overwritten in-place with the computed
    ///   solution on exit.
    /// - `config`: Iteration limit and relative/absolute residual tolerances (`check_interval` is
    ///   validated but BiCGSTAB checks residual norms every iteration).
    ///
    /// # Returns
    /// A [`SolveReport`] reporting convergence status, iterations executed, and Euclidean residual
    /// norms.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::EmptyInput`] if `self.dim == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op.nrows()`, `b.len()`, or `x.len()` does not
    ///   match `self.dim`.
    /// - [`LibreSparseError::NumericalBreakdown`] if `ρ == 0`, `⟨r̂, v⟩ == 0`, `⟨t, t⟩ == 0`, or
    ///   `ω == 0` (or non-finite) occurs before convergence.
    /// - [`LibreSparseError::DeviceError`] or errors propagated from `op.apply` / `precond.apply`.
    pub fn solve<A, P>(
        &mut self,
        client: &Client,
        op: &A,
        precond: &P,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("BiCgStabSolver::solve"));
        }
        if op.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BiCgStabSolver::solve (operator nrows vs workspace dim)",
                expected: n,
                actual: op.nrows(),
            });
        }
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BiCgStabSolver::solve b",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "BiCgStabSolver::solve x",
                expected: n,
                actual: x.len(),
            });
        }

        let b_norm = dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);

        // r = b - A * x (reuse self.v for A * x, zero allocations).
        op.apply(client, x, &mut self.v)?;
        self.r.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.v, &mut self.r)?;

        let mut r_norm = dot_f64_scratch(
            client,
            &self.r,
            &self.r,
            &mut self.scalar_tmp,
            &mut self.scratch,
        )?
        .sqrt();
        let initial_r_norm = r_norm;
        if r_norm <= tol {
            let rel = if b_norm > 0.0 {
                r_norm / b_norm
            } else {
                r_norm
            };
            return Ok(SolveReport {
                converged: true,
                iterations: 0,
                residual_norm: r_norm,
                initial_residual_norm: initial_r_norm,
                relative_residual: rel,
            });
        }

        self.r_hat.copy_from(client, &self.r)?;

        let vec_size = best_vector_size::<F>(n);
        let n_vecs = n / vec_size;
        let (cc, cd) = launch_config_1d(n_vecs);

        let mut rho_prev = 1.0f64;
        let mut alpha = 1.0f64;
        let mut omega = 1.0f64;

        for iter in 1..=config.max_iters {
            let rho = dot_f64_scratch(
                client,
                &self.r_hat,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            if !rho.is_finite() || rho.abs() == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("BiCGSTAB rho breakdown (rho = {rho:e})"),
                });
            }

            let beta = (rho / rho_prev) * (alpha / omega);
            if iter == 1 {
                self.p.copy_from(client, &self.r)?;
            } else {
                unsafe {
                    bicgstab_update_p_kernel::launch_unchecked::<F>(
                        client,
                        cc.clone(),
                        cd,
                        vec_size,
                        self.r.as_array_arg(),
                        self.v.as_array_arg(),
                        self.p.as_array_arg(),
                        InputScalar::new(f_from_f64::<F>(beta), F::elem_type_native()),
                        InputScalar::new(f_from_f64::<F>(omega), F::elem_type_native()),
                        n_vecs as u32,
                    );
                }
            }

            precond.apply(client, &self.p, &mut self.y)?;
            op.apply(client, &self.y, &mut self.v)?;

            let sigma = dot_f64_scratch(
                client,
                &self.r_hat,
                &self.v,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            if !sigma.is_finite() || sigma.abs() == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("BiCGSTAB <r_hat, v> breakdown ({sigma:e})"),
                });
            }
            alpha = rho / sigma;

            unsafe {
                bicgstab_compute_s_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    vec_size,
                    self.r.as_array_arg(),
                    self.v.as_array_arg(),
                    self.s.as_array_arg(),
                    InputScalar::new(f_from_f64::<F>(alpha), F::elem_type_native()),
                    n_vecs as u32,
                );
            }

            let s_norm = dot_f64_scratch(
                client,
                &self.s,
                &self.s,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
            if s_norm <= tol {
                axpy(client, f_from_f64::<F>(alpha), &self.y, x)?;
                let rel = if b_norm > 0.0 {
                    s_norm / b_norm
                } else {
                    s_norm
                };
                return Ok(SolveReport {
                    converged: true,
                    iterations: iter,
                    residual_norm: s_norm,
                    initial_residual_norm: initial_r_norm,
                    relative_residual: rel,
                });
            }

            precond.apply(client, &self.s, &mut self.z)?;
            op.apply(client, &self.z, &mut self.t)?;

            let tt = dot_f64_scratch(
                client,
                &self.t,
                &self.t,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            if !tt.is_finite() || tt == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("BiCGSTAB <t, t> breakdown ({tt:e})"),
                });
            }
            let ts = dot_f64_scratch(
                client,
                &self.t,
                &self.s,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            omega = ts / tt;

            unsafe {
                bicgstab_update_x_r_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    vec_size,
                    self.y.as_array_arg(),
                    self.z.as_array_arg(),
                    self.s.as_array_arg(),
                    self.t.as_array_arg(),
                    x.as_array_arg(),
                    self.r.as_array_arg(),
                    InputScalar::new(f_from_f64::<F>(alpha), F::elem_type_native()),
                    InputScalar::new(f_from_f64::<F>(omega), F::elem_type_native()),
                    n_vecs as u32,
                );
            }

            r_norm = dot_f64_scratch(
                client,
                &self.r,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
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
                    initial_residual_norm: initial_r_norm,
                    relative_residual: rel,
                });
            }
            if !omega.is_finite() || omega.abs() == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("BiCGSTAB omega breakdown (omega = {omega:e})"),
                });
            }
            rho_prev = rho;
        }

        let rel = if b_norm > 0.0 {
            r_norm / b_norm
        } else {
            r_norm
        };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: r_norm,
            initial_residual_norm: initial_r_norm,
            relative_residual: rel,
        })
    }
}

/// Solves a general non-symmetric linear system `A x = b` using right-preconditioned
/// **BiCGSTAB** (Bi-Conjugate Gradient Stabilized).
///
/// Convenience one-shot wrapper around [`BiCgStabSolver::new`] and [`BiCgStabSolver::solve`].
/// For repeated solves of the same dimension `n`, prefer reusing a [`BiCgStabSolver`] to avoid
/// per-call GPU workspace allocations.
///
/// # Algorithm
///
/// Applies van der Vorst's right-preconditioned BiCGSTAB iteration with fixed shadow residual
/// `r̂₀ = r₀ = b - A x₀`, interleaving BiCG steps (`α`) with minimal-residual degree-1 polynomial
/// stabilization (`ω`) using fused GPU vector update kernels (`p`, `s`, and `(x, r)`). Each
/// iteration performs two operator applications `A ·` and two preconditioner applications `M⁻¹ ·`
/// and checks the true residual norm `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)` at both the half-step
/// (`s`) and full step (`r`).
///
/// # References
///
/// - H. A. van der Vorst, *"Bi-CGSTAB: A Fast and Smoothly Converging Variant of Bi-CG for the
///   Solution of Nonsymmetric Linear Systems"*, SIAM J. Sci. Stat. Comput., 13(2):631–644, 1992.
/// - Y. Saad, *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM, 2003,
///   Algorithm 7.7 (Preconditioned BiCGSTAB).
///
/// # Parameters
///
/// - `client`: CubeCL compute client used for temporary workspace allocation and kernel launches.
/// - `op`: Square `n × n` [`LinearOperator`] representing `A` (no transpose required).
/// - `precond`: Right [`Preconditioner`] `M⁻¹` (e.g., [`crate::Ilu0Preconditioner`],
///   [`crate::IlukPreconditioner`], [`crate::IlutPreconditioner`], or [`crate::SpaiPreconditioner`]).
/// - `b`: Right-hand side vector of length `n`.
/// - `x`: Initial guess on entry; overwritten in place with the approximate solution on exit.
/// - `config`: Iteration limit and stopping tolerances ([`IterativeConfig`]).
///
/// # Returns
///
/// A [`SolveReport`] with convergence status, iteration count, and residual norms. Reaching
/// `config.max_iters` without satisfying the tolerance returns `Ok(SolveReport { converged: false, .. })`.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
/// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0`.
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or `x.len() != op.nrows()`.
/// - [`LibreSparseError::NumericalBreakdown`] if `ρ = ⟨r̂₀, r⟩`, `⟨r̂₀, v⟩`, `⟨t, t⟩`, or `ω`
///   vanishes or becomes non-finite.
/// - [`LibreSparseError::DeviceError`] if a device reduction readback fails.
pub fn bicgstab_solve<F, A, P>(
    client: &Client,
    op: &A,
    precond: &P,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "bicgstab_solve")?;
    config.validate()?;
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("bicgstab_solve"));
    }
    if b.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bicgstab_solve b",
            expected: n,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "bicgstab_solve x",
            expected: n,
            actual: x.len(),
        });
    }

    let mut solver = BiCgStabSolver::<F>::new(client, n);
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 3. Restarted Right-Preconditioned GMRES(m) with BLAS-2 CGS2
// ============================================================================

/// Workspace-reusable restarted right-preconditioned **GMRES(m)** solver with BLAS-2 CGS2
/// orthogonalization.
///
/// Generalized Minimal Residual method minimizing the true Euclidean residual norm
/// `‖b - A x‖₂` over the right-preconditioned Krylov subspace
/// `x₀ + M⁻¹ K_m(A M⁻¹, r₀)` in cycles of length `m` (configured via [`GmresConfig::restart`]).
///
/// # When to Use
///
/// - **Matrix class**: General non-symmetric, indefinite, or strongly non-normal square linear
///   systems `A x = b` (convection-diffusion, Navier–Stokes, circuit simulation, Jacobian
///   solves in Newton–Krylov methods) where monotone residual reduction and robustness against
///   BiCG breakdown are required.
/// - **Preconditioning**: Uses **right** preconditioning (`A M⁻¹ u = b`, `x = M⁻¹ u`), so the
///   Arnoldi residual norm tracks the true unpreconditioned residual `‖b - A x‖₂` directly.
///   Pairs well with [`crate::Ilu0Preconditioner`], [`crate::IlukPreconditioner`],
///   [`crate::IlutPreconditioner`], [`crate::SpaiPreconditioner`], [`crate::AinvPreconditioner`],
///   or [`crate::AmgPreconditioner`]. If your preconditioner varies across iterations (e.g., an
///   inner Krylov solve), use [`crate::FgmresSolver`] instead.
/// - **Memory & workspace reuse**: Stores `m + 1` dense basis vectors (`n × (max_restart + 1)`)
///   on the GPU along with host Hessenberg/Givens buffers. Pre-allocate once via
///   [`GmresSolver::new`] and call [`GmresSolver::solve`] repeatedly; if a later call requests
///   a larger effective restart `m > max_restart`, the basis grows once and is reused thereafter.
///   If `O(n · m)` basis memory is prohibitive, consider [`BiCgStabSolver`] or
///   [`crate::IdrsSolver`].
///
/// # References
///
/// - Y. Saad and M. H. Schultz, *"GMRES: A Generalized Minimal Residual Algorithm for Solving
///   Nonsymmetric Linear Systems"*, SIAM J. Sci. Stat. Comput., 7(3):856–869, 1986.
/// - L. Giraud, J. Langou, and M. Rozložník, *"The Loss of Orthogonality in the Gram-Schmidt
///   Orthogonalization Process"*, Computers & Mathematics with Applications, 50(7):1069–1075,
///   2005 (CGS2 / DGKS reorthogonalization).
pub struct GmresSolver<F: Float> {
    dim: usize,
    max_restart: usize,
    scratch: DotScratch<F>,
    scalar_tmp: DeviceScalar<F>,
    v_basis: DenseMatrix<F>,
    r: DeviceVec<F>,
    w: DeviceVec<F>,
    z: DeviceVec<F>,
    h_handle: Handle,
    dh_handle: Handle,
    h_mat: Vec<f64>,
    cs: Vec<f64>,
    sn: Vec<f64>,
    g: Vec<f64>,
    y_host: Vec<f64>,
    y_f: Vec<F>,
}

impl<F: Float + CubeElement> GmresSolver<F> {
    /// Allocates a reusable GMRES workspace for `n × n` linear systems up to restart dimension
    /// `max_restart`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate the dense Krylov basis `V`
    ///   (`n × (max_restart.max(1) + 1)`), auxiliary GPU vectors, and reduction scratch.
    /// - `n`: Matrix and vector dimension.
    /// - `max_restart`: Initial Krylov basis capacity `m` (clamped to at least `1`; automatically
    ///   expanded on demand if a later [`GmresSolver::solve`] uses a larger restart).
    ///
    /// # Returns
    ///
    /// A new [`GmresSolver`] holding pre-allocated GPU and host buffers.
    pub fn new(client: &Client, n: usize, max_restart: usize) -> Self {
        let cap = max_restart.max(1);
        Self {
            dim: n,
            max_restart: cap,
            scratch: DotScratch::<F>::new(client, n),
            scalar_tmp: DeviceScalar::<F>::zero(client),
            v_basis: DenseMatrix::<F>::uninit(client, n, cap + 1),
            r: DeviceVec::<F>::uninit(client, n),
            w: DeviceVec::<F>::uninit(client, n),
            z: DeviceVec::<F>::uninit(client, n),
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

    /// Returns the problem dimension `n` this workspace was allocated for.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the current Krylov basis restart capacity `max_restart`.
    #[inline]
    pub fn max_restart(&self) -> usize {
        self.max_restart
    }

    fn ensure_restart_capacity(&mut self, client: &Client, m: usize) {
        if m <= self.max_restart {
            return;
        }
        self.max_restart = m;
        self.v_basis = DenseMatrix::<F>::uninit(client, self.dim, m + 1);
        self.h_handle = client.empty((m + 1) * size_of::<F>());
        self.dh_handle = client.empty((m + 1) * size_of::<F>());
        self.h_mat.resize((m + 1) * m, 0.0);
        self.cs.resize(m, 0.0);
        self.sn.resize(m, 0.0);
        self.g.resize(m + 1, 0.0);
        self.y_host.resize(m, 0.0);
    }
}

impl<F: Float + CubeElement + num_traits::Float> GmresSolver<F> {
    /// Solves a general non-symmetric linear system `A x = b` via restarted right-preconditioned
    /// **GMRES(m)**, reusing this Krylov basis workspace.
    ///
    /// # Algorithm
    ///
    /// Each outer restart cycle of length `m = min(config.restart, n, config.max_iters)`:
    ///
    /// 1. Computes the true residual `r = b - A x` and initializes `V[:, 0] = r / β`, `g = β e₁`.
    /// 2. For `j = 0 .. m`, applies `z = M⁻¹ V[:, j]` and `w = A z`, then orthogonalizes `w`
    ///    against `V[:, 0..=j]` using two BLAS-2 `gemv` calls (Classical Gram–Schmidt), plus a
    ///    second CGS2 pass when `config.reorthogonalize` is enabled to maintain machine-precision
    ///    orthogonality.
    /// 3. Maintains the upper Hessenberg QR factorization on the host via incremental Givens
    ///    rotations (`f64` arithmetic), tracking the Arnoldi residual estimate `|g_{j+1}|`.
    /// 4. Back-substitutes `R y = g` and updates `x ← x + M⁻¹ (V[:, 0..k] y)` via a single BLAS-2
    ///    `gemv` and one preconditioner application.
    /// 5. When the Arnoldi estimate reaches `tol = max(atol, rtol · ‖b‖₂)`, explicitly verifies
    ///    the true residual `‖b - A x‖₂`. If Arnoldi converges below `tol` twice in a row without
    ///    the verified true residual improving by at least 5% (indicating floating-point or
    ///    finite-difference noise floor stagnation), exits cleanly with `converged = false`
    ///    instead of wasting remaining restart cycles.
    ///
    /// # References
    ///
    /// - Y. Saad and M. H. Schultz, *"GMRES: A Generalized Minimal Residual Algorithm for Solving
    ///   Nonsymmetric Linear Systems"*, SIAM J. Sci. Stat. Comput., 7(3):856–869, 1986.
    /// - Y. Saad, *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM, 2003,
    ///   Section 9.3.2 (Right-Preconditioned GMRES).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: Square `n × n` [`LinearOperator`] representing `A`.
    /// - `precond`: Stationary right [`Preconditioner`] approximating `A⁻¹`.
    /// - `b`: Right-hand side device vector of length `n`.
    /// - `x`: Initial guess on entry; overwritten in place with the computed solution on exit.
    /// - `config`: Restart size, iteration budget, tolerances, and reorthogonalization toggle
    ///   ([`GmresConfig`]).
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] reporting convergence, total Arnoldi steps (operator applications inside
    /// cycles), and verified Euclidean residual norms.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::EmptyInput`] if `self.dim() == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op.nrows()`, `b.len()`, or `x.len()` does
    ///   not equal `self.dim()`.
    /// - [`LibreSparseError::DeviceError`] if a device readback fails.
    pub fn solve<A, P>(
        &mut self,
        client: &Client,
        op: &A,
        precond: &P,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &GmresConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("GmresSolver::solve"));
        }
        if op.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "GmresSolver::solve (operator nrows vs workspace dim)",
                expected: n,
                actual: op.nrows(),
            });
        }
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "GmresSolver::solve b",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "GmresSolver::solve x",
                expected: n,
                actual: x.len(),
            });
        }

        let m = config.restart.min(n).min(config.max_iters);
        self.ensure_restart_capacity(client, m);

        let b_norm = dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);

        let (cc_n, cd_n) = launch_config_1d(n);

        let mut total_iters = 0usize;
        let mut last_resid;
        let mut initial_r_norm: Option<f64> = None;
        let mut cached_beta: Option<f64> = None;
        let mut prev_verified_r: Option<f64> = None;

        loop {
            let beta = if let Some(b_cached) = cached_beta.take() {
                b_cached
            } else {
                // Compute true residual r = b - A * x.
                op.apply(client, x, &mut self.w)?;
                self.r.copy_from(client, b)?;
                axpy(client, F::new(-1.0), &self.w, &mut self.r)?;

                dot_f64_scratch(
                    client,
                    &self.r,
                    &self.r,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt()
            };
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

            // V[:, 0] = r / beta.
            unsafe {
                write_scaled_dense_col_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.r.as_array_arg(),
                    self.v_basis.as_array_arg(),
                    InputScalar::new(f_from_f64::<F>(1.0 / beta), F::elem_type_native()),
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

                // Read V[:, j] -> r, apply right preconditioner z = M^{-1} r, then w = A * z.
                unsafe {
                    read_dense_col_kernel::launch_unchecked::<F>(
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
                op.apply(client, &self.z, &mut self.w)?;

                // BLAS-2 CGS / CGS2 orthogonalization against V[:, 0..=j].
                let v_sub = self.v_basis.prefix_cols_view(j + 1);
                let mut h_col = DeviceVec::<F>::from_handle(self.h_handle.clone(), j + 1);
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
                    let mut dh_col = DeviceVec::<F>::from_handle(self.dh_handle.clone(), j + 1);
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
                        write_scaled_dense_col_kernel::launch_unchecked::<F>(
                            client,
                            cc_n.clone(),
                            cd_n,
                            self.w.as_array_arg(),
                            self.v_basis.as_array_arg(),
                            InputScalar::new(f_from_f64::<F>(1.0 / w_norm), F::elem_type_native()),
                            ((j + 1) * n) as u32,
                            n as u32,
                        );
                    }
                }

                // Apply previous Givens rotations to column j of H.
                for i in 0..j {
                    let hi = self.h_mat[i + j * (m + 1)];
                    let hi1 = self.h_mat[(i + 1) + j * (m + 1)];
                    self.h_mat[i + j * (m + 1)] = self.cs[i] * hi + self.sn[i] * hi1;
                    self.h_mat[(i + 1) + j * (m + 1)] = -self.sn[i] * hi + self.cs[i] * hi1;
                }

                // Compute new Givens rotation eliminating H[j+1, j].
                let hjj = self.h_mat[j + j * (m + 1)];
                let hj1j = self.h_mat[(j + 1) + j * (m + 1)];
                let denom = hjj.hypot(hj1j);
                if denom == 0.0 {
                    self.cs[j] = 1.0;
                    self.sn[j] = 0.0;
                } else {
                    self.cs[j] = hjj / denom;
                    self.sn[j] = hj1j / denom;
                }
                self.h_mat[j + j * (m + 1)] = self.cs[j] * hjj + self.sn[j] * hj1j;
                self.h_mat[(j + 1) + j * (m + 1)] = 0.0;

                let gj = self.g[j];
                self.g[j] = self.cs[j] * gj;
                self.g[j + 1] = -self.sn[j] * gj;

                last_resid = self.g[j + 1].abs();
                if last_resid <= tol || w_norm == 0.0 {
                    converged_in_cycle = last_resid <= tol;
                    break;
                }
            }

            // Back-substitute upper triangular H[0..k_done, 0..k_done] y = g[0..k_done].
            self.y_host[..k_done].fill(0.0);
            for i in (0..k_done).rev() {
                let mut sum = self.g[i];
                for col in (i + 1)..k_done {
                    sum -= self.h_mat[i + col * (m + 1)] * self.y_host[col];
                }
                let diag = self.h_mat[i + i * (m + 1)];
                if diag.abs() > 0.0 {
                    self.y_host[i] = sum / diag;
                }
            }

            // Reconstruct x <- x + M^{-1} (V[:, 0..k_done] * y) via 1 BLAS-2 gemv.
            self.y_f.clear();
            self.y_f
                .extend(self.y_host[..k_done].iter().map(|&v| f_from_f64::<F>(v)));
            let y_dev = DeviceVec::<F>::from_slice(client, &self.y_f);
            let v_sub = self.v_basis.prefix_cols_view(k_done);
            gemv(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                &v_sub,
                &y_dev,
                F::new(0.0),
                &mut self.r,
            )?;
            precond.apply(client, &self.r, &mut self.z)?;
            axpy(client, F::new(1.0), &self.z, x)?;

            if converged_in_cycle {
                // Verify true residual once on exit.
                op.apply(client, x, &mut self.w)?;
                self.r.copy_from(client, b)?;
                axpy(client, F::new(-1.0), &self.w, &mut self.r)?;
                let true_r = dot_f64_scratch(
                    client,
                    &self.r,
                    &self.r,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt();
                last_resid = true_r;
                if true_r <= tol {
                    let rel = if b_norm > 0.0 {
                        true_r / b_norm
                    } else {
                        true_r
                    };
                    return Ok(SolveReport {
                        converged: true,
                        iterations: total_iters,
                        residual_norm: true_r,
                        initial_residual_norm: init_r,
                        relative_residual: rel,
                    });
                }
                // Detect true-residual stagnation at the operator's floating-point / FD noise floor:
                // if Arnoldi converged below `tol` twice without the verified residual improving by
                // at least 5%, stop restarting instead of burning max_iters wasted cycles.
                if let Some(prev_r) = prev_verified_r
                    && true_r >= 0.95 * prev_r
                {
                    break;
                }
                prev_verified_r = Some(true_r);
                cached_beta = Some(true_r);
            }
        }

        let rel = if b_norm > 0.0 {
            last_resid / b_norm
        } else {
            last_resid
        };
        Ok(SolveReport {
            converged: false,
            iterations: total_iters,
            residual_norm: last_resid,
            initial_residual_norm: initial_r_norm.unwrap_or(last_resid),
            relative_residual: rel,
        })
    }
}

/// Solves a general non-symmetric linear system `A x = b` using restarted right-preconditioned
/// **GMRES(m)** with BLAS-2 Classical Gram–Schmidt (`CGS2` / DGKS reorthogonalization).
///
/// Convenience one-shot wrapper around [`GmresSolver::new`] and [`GmresSolver::solve`]. For
/// repeated solves of the same dimension `n`, prefer reusing a [`GmresSolver`] so the dense
/// `n × (m + 1)` Krylov basis `V` is allocated only once.
///
/// # Algorithm
///
/// Minimizes the true Euclidean residual `‖b - A x‖₂` over the right-preconditioned Krylov
/// subspace `x₀ + M⁻¹ K_m(A M⁻¹, r₀)` in restart cycles of length
/// `m = min(config.restart, n, config.max_iters)`. Uses BLAS-2 `gemv` CGS (with optional
/// second CGS2 pass controlled by [`GmresConfig::reorthogonalize`]), incremental host Givens QR
/// on the upper Hessenberg matrix, true-residual verification upon convergence, and noise-floor
/// stagnation detection.
///
/// # References
///
/// - Y. Saad and M. H. Schultz, *"GMRES: A Generalized Minimal Residual Algorithm for Solving
///   Nonsymmetric Linear Systems"*, SIAM J. Sci. Stat. Comput., 7(3):856–869, 1986.
/// - L. Giraud, J. Langou, and M. Rozložník, *"The Loss of Orthogonality in the Gram-Schmidt
///   Orthogonalization Process"*, Computers & Mathematics with Applications, 50(7):1069–1075,
///   2005.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used for workspace allocation and kernel dispatch.
/// - `op`: Square `n × n` [`LinearOperator`] representing `A`.
/// - `precond`: Stationary right [`Preconditioner`] `M⁻¹`.
/// - `b`: Right-hand side device vector of length `n`.
/// - `x`: Initial guess on entry; overwritten in place with the approximate solution on exit.
/// - `config`: Restart size, iteration budget, tolerances, and reorthogonalization flag
///   ([`GmresConfig`]).
///
/// # Returns
///
/// A [`SolveReport`] reporting convergence, iteration count, and verified Euclidean residual norms.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
/// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0`.
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or `x.len() != op.nrows()`.
/// - [`LibreSparseError::DeviceError`] if a device readback fails.
pub fn gmres_solve<F, A, P>(
    client: &Client,
    op: &A,
    precond: &P,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &GmresConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "gmres_solve")?;
    config.validate()?;
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("gmres_solve"));
    }
    if b.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gmres_solve b",
            expected: n,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gmres_solve x",
            expected: n,
            actual: x.len(),
        });
    }

    let m = config.restart.min(n).min(config.max_iters);
    let mut solver = GmresSolver::<F>::new(client, n, m);
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 4. Preconditioned MINRES (Symmetric Indefinite A x = b)
// ============================================================================

/// Workspace-reusable preconditioned **MINRES** (Minimal Residual) solver for symmetric
/// (possibly **indefinite**) linear systems `A x = b`.
///
/// Minimizes the preconditioned residual norm `‖M⁻¹/² (b - A x)‖₂` over the Krylov subspace
/// using a short three-term symmetric Lanczos recurrence (`O(n)` memory, zero restart required)
/// coupled with an incremental Givens QR factorization of the tridiagonal Lanczos matrix.
///
/// # When to Use
///
/// - **Matrix class**: Symmetric indefinite linear systems `A = Aᵀ` where PCG fails due to
///   negative or zero curvature — classic examples include KKT / saddle-point systems (Stokes
///   and Navier–Stokes flow, constrained optimization, mixed finite elements), shifted
///   Helmholtz / Maxwell operators, and symmetric shift-invert spectral steps. Also works on
///   SPD systems when a monotone residual-norm guarantee is desired.
/// - **Preconditioner requirement**: The preconditioner `M` **must be symmetric positive
///   definite (SPD)** so that `⟨r, M⁻¹ r⟩ > 0` defines a valid inner product for the symmetric
///   Lanczos process. Pairs directly with [`crate::IdentityPreconditioner`],
///   [`crate::JacobiPreconditioner`] (with strictly positive diagonal),
///   [`crate::BlockJacobiPreconditioner`], [`crate::Ic0Preconditioner`],
///   [`crate::IckPreconditioner`], or an SPD block-diagonal Schur-complement preconditioner.
///   Do **not** pass an indefinite or non-symmetric preconditioner (such as ILU); use
///   [`GmresSolver`] or [`BiCgStabSolver`] if non-symmetric preconditioning is needed.
/// - **Workspace reuse**: Pre-allocates all 8 Lanczos/direction vectors and reduction scratch
///   once in [`MinresSolver::new`] so repeated calls to [`MinresSolver::solve`] execute with
///   **zero GPU allocations**.
///
/// # References
///
/// - C. C. Paige and M. A. Saunders, *"Solution of Sparse Indefinite Systems of Linear
///   Equations"*, SIAM J. Numer. Anal., 12(4):617–629, 1975.
/// - H. C. Elman, D. J. Silvester, and A. J. Wathen, *Finite Elements and Fast Iterative
///   Solvers* (2nd ed.), Oxford University Press, 2014, Section 4.1 (Preconditioned MINRES).
pub struct MinresSolver<F: Float> {
    dim: usize,
    scratch: DotScratch<F>,
    scalar_tmp: DeviceScalar<F>,
    r1: DeviceVec<F>,
    r2: DeviceVec<F>,
    y: DeviceVec<F>,
    v: DeviceVec<F>,
    w: DeviceVec<F>,
    w1: DeviceVec<F>,
    w2: DeviceVec<F>,
    ax: DeviceVec<F>,
}

impl<F: Float + CubeElement> MinresSolver<F> {
    /// Allocates a reusable MINRES workspace for `n × n` symmetric linear systems.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate GPU workspace vectors and scratch.
    /// - `n`: Matrix and vector dimension.
    ///
    /// # Returns
    ///
    /// A new [`MinresSolver`] ready for repeated zero-allocation calls to [`MinresSolver::solve`].
    pub fn new(client: &Client, n: usize) -> Self {
        Self {
            dim: n,
            scratch: DotScratch::<F>::new(client, n),
            scalar_tmp: DeviceScalar::<F>::zero(client),
            r1: DeviceVec::<F>::uninit(client, n),
            r2: DeviceVec::<F>::uninit(client, n),
            y: DeviceVec::<F>::uninit(client, n),
            v: DeviceVec::<F>::uninit(client, n),
            w: DeviceVec::<F>::uninit(client, n),
            w1: DeviceVec::<F>::uninit(client, n),
            w2: DeviceVec::<F>::uninit(client, n),
            ax: DeviceVec::<F>::uninit(client, n),
        }
    }

    /// Returns the problem dimension `n` this workspace was allocated for.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl<F: Float + CubeElement + num_traits::Float> MinresSolver<F> {
    /// Solves a symmetric (possibly indefinite) linear system `A x = b` with an SPD preconditioner
    /// `M`, reusing this workspace with **zero GPU allocations**.
    ///
    /// # Algorithm
    ///
    /// Implements Paige–Saunders preconditioned MINRES:
    ///
    /// 1. Computes initial residual `r₀ = b - A x₀` and `β₁ = √⟨r₀, M⁻¹ r₀⟩`.
    /// 2. At each iteration `k`, advances the `M⁻¹`-preconditioned symmetric three-term Lanczos
    ///    recurrence (`v_k = y / β_k`, `y ← A v_k - (β_k / β_{k-1}) r_{k-1} - (α_k / β_k) r_k`,
    ///    `β_{k+1} = √⟨r_{k+1}, M⁻¹ r_{k+1}⟩`) with zero-copy buffer pointer swaps.
    /// 3. Applies incremental Givens rotations (`f64` host arithmetic) to QR-factor the
    ///    `(k + 1) × k` tridiagonal Lanczos matrix and updates the direction vector `w_k` and
    ///    iterate `x_k` in a single fused vectorized GPU kernel.
    /// 4. Monitors the Givens residual estimate `|φ̄_k|`; whenever `|φ̄_k| ≤ tol` (or exact
    ///    Lanczos termination `β_{k+1} == 0`), computes and verifies the exact Euclidean
    ///    residual `‖b - A x‖₂` before returning converged.
    ///
    /// # References
    ///
    /// - C. C. Paige and M. A. Saunders, *"Solution of Sparse Indefinite Systems of Linear
    ///   Equations"*, SIAM J. Numer. Anal., 12(4):617–629, 1975.
    /// - Y. Saad, *Iterative Methods for Sparse Linear Systems* (2nd ed.), SIAM, 2003,
    ///   Section 6.8 (MINRES).
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: Symmetric (possibly indefinite) `n × n` [`LinearOperator`] representing `A`.
    /// - `precond`: Symmetric positive-definite [`Preconditioner`] `M⁻¹`.
    /// - `b`: Right-hand side device vector of length `n`.
    /// - `x`: Initial guess on entry; overwritten in place with the approximate solution on exit.
    /// - `config`: Iteration limit and stopping tolerances ([`IterativeConfig`]).
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] reporting convergence, iteration count, and residual norms (verified in
    /// the Euclidean `L₂` norm upon convergence or exact Lanczos breakdown).
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::EmptyInput`] if `self.dim() == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op.nrows()`, `b.len()`, or `x.len()` does
    ///   not equal `self.dim()`.
    /// - [`LibreSparseError::NumericalBreakdown`] if `⟨r, M⁻¹ r⟩ ≤ 0` (at initialization) or
    ///   `< 0` / non-finite during iteration (indicating `M` is not SPD), or if the Givens
    ///   tridiagonal pivot `γ == 0`.
    /// - [`LibreSparseError::DeviceError`] if a device reduction readback fails.
    pub fn solve<A, P>(
        &mut self,
        client: &Client,
        op: &A,
        precond: &P,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("MinresSolver::solve"));
        }
        if op.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MinresSolver::solve (operator nrows vs workspace dim)",
                expected: n,
                actual: op.nrows(),
            });
        }
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MinresSolver::solve b",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "MinresSolver::solve x",
                expected: n,
                actual: x.len(),
            });
        }

        let b_norm = dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);

        // r0 = b - A * x
        op.apply(client, x, &mut self.y)?;
        self.r1.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.y, &mut self.r1)?;

        let r0_norm = dot_f64_scratch(
            client,
            &self.r1,
            &self.r1,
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

        precond.apply(client, &self.r1, &mut self.y)?;
        let beta1_sq = dot_f64_scratch(
            client,
            &self.r1,
            &self.y,
            &mut self.scalar_tmp,
            &mut self.scratch,
        )?;
        if !beta1_sq.is_finite() || beta1_sq <= 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: 0,
                reason: format!("MINRES preconditioner is not SPD (<r, M^-1 r> = {beta1_sq:e})"),
            });
        }
        let beta1 = beta1_sq.sqrt();

        self.r2.copy_from(client, &self.r1)?;
        zero_vec_in_place(client, &mut self.w);
        zero_vec_in_place(client, &mut self.w1);
        zero_vec_in_place(client, &mut self.w2);

        let vec_size = best_vector_size::<F>(n);
        let n_vecs = n / vec_size;
        let (cc, cd) = launch_config_1d(n_vecs);

        let mut oldb = 0.0f64;
        let mut beta = beta1;
        let mut dbar = 0.0f64;
        let mut epsln = 0.0f64;
        let mut phibar = beta1;
        let mut cs = -1.0f64;
        let mut sn = 0.0f64;
        let mut last_resid = r0_norm;

        for iter in 1..=config.max_iters {
            // v = (1 / beta) * y
            unsafe {
                scale_copy_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    vec_size,
                    self.y.as_array_arg(),
                    self.v.as_array_arg(),
                    InputScalar::new(f_from_f64::<F>(1.0 / beta), F::elem_type_native()),
                    n_vecs as u32,
                );
            }

            // y = A * v
            op.apply(client, &self.v, &mut self.y)?;
            if iter > 1 {
                axpy(
                    client,
                    f_from_f64::<F>(-(beta / oldb)),
                    &self.r1,
                    &mut self.y,
                )?;
            }
            let alfa = dot_f64_scratch(
                client,
                &self.v,
                &self.y,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            axpy(
                client,
                f_from_f64::<F>(-(alfa / beta)),
                &self.r2,
                &mut self.y,
            )?;

            // Rotate r1 <- r2, r2 <- y (swap buffers without extra copy).
            core::mem::swap(&mut self.r1, &mut self.r2);
            core::mem::swap(&mut self.r2, &mut self.y);

            precond.apply(client, &self.r2, &mut self.y)?;
            oldb = beta;
            let beta_sq = dot_f64_scratch(
                client,
                &self.r2,
                &self.y,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            if !beta_sq.is_finite() || beta_sq < 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("MINRES preconditioner breakdown (<r, M^-1 r> = {beta_sq:e})"),
                });
            }
            beta = beta_sq.sqrt();

            // Givens QR update.
            let oldeps = epsln;
            let delta = cs * dbar + sn * alfa;
            let gbar = sn * dbar - cs * alfa;
            epsln = sn * beta;
            dbar = -cs * beta;

            let gamma = gbar.hypot(beta);
            if gamma == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "MINRES encountered singular tridiagonal pivot (gamma == 0)".into(),
                });
            }
            cs = gbar / gamma;
            sn = beta / gamma;
            let phi = cs * phibar;
            phibar *= sn;

            // Rotate w1 <- w2, w2 <- w, compute new w and update x in one fused launch.
            core::mem::swap(&mut self.w1, &mut self.w2);
            core::mem::swap(&mut self.w2, &mut self.w);
            unsafe {
                minres_update_w_x_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    vec_size,
                    self.v.as_array_arg(),
                    self.w1.as_array_arg(),
                    self.w2.as_array_arg(),
                    self.w.as_array_arg(),
                    x.as_array_arg(),
                    InputScalar::new(f_from_f64::<F>(oldeps), F::elem_type_native()),
                    InputScalar::new(f_from_f64::<F>(delta), F::elem_type_native()),
                    InputScalar::new(f_from_f64::<F>(1.0 / gamma), F::elem_type_native()),
                    InputScalar::new(f_from_f64::<F>(phi), F::elem_type_native()),
                    n_vecs as u32,
                );
            }

            last_resid = phibar.abs();
            if last_resid <= tol || beta == 0.0 {
                // Compute exact Euclidean residual ||b - A x||_2 to confirm convergence.
                op.apply(client, x, &mut self.ax)?;
                axpy(client, F::new(-1.0), b, &mut self.ax)?;
                scal(client, F::new(-1.0), &mut self.ax)?;
                let true_r = dot_f64_scratch(
                    client,
                    &self.ax,
                    &self.ax,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt();
                last_resid = true_r;
                if true_r <= tol || beta == 0.0 {
                    let rel = if b_norm > 0.0 {
                        true_r / b_norm
                    } else {
                        true_r
                    };
                    return Ok(SolveReport {
                        converged: true_r <= tol,
                        iterations: iter,
                        residual_norm: true_r,
                        initial_residual_norm: r0_norm,
                        relative_residual: rel,
                    });
                }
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

/// Solves a symmetric (possibly **indefinite**) linear system `A x = b` with an SPD
/// preconditioner `M` using Paige–Saunders **MINRES** (Minimal Residual).
///
/// Convenience one-shot wrapper around [`MinresSolver::new`] and [`MinresSolver::solve`]. For
/// repeated solves of the same dimension `n`, prefer reusing a [`MinresSolver`] to avoid
/// per-call GPU workspace allocations.
///
/// # Algorithm
///
/// Executes the `M⁻¹`-preconditioned three-term symmetric Lanczos recurrence paired with
/// incremental Givens QR rotations on the tridiagonal projection matrix and a fused GPU kernel
/// updating the search direction `w_k` and iterate `x_k`, minimizing `‖M⁻¹/² (b - A x)‖₂`
/// without restarting. Confirms convergence against the exact Euclidean residual `‖b - A x‖₂`
/// before returning.
///
/// # References
///
/// - C. C. Paige and M. A. Saunders, *"Solution of Sparse Indefinite Systems of Linear
///   Equations"*, SIAM J. Numer. Anal., 12(4):617–629, 1975.
/// - H. C. Elman, D. J. Silvester, and A. J. Wathen, *Finite Elements and Fast Iterative
///   Solvers* (2nd ed.), Oxford University Press, 2014, Section 4.1.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used for temporary workspace allocation and kernel launches.
/// - `op`: Symmetric (possibly indefinite) `n × n` [`LinearOperator`] representing `A`.
/// - `precond`: Symmetric positive-definite [`Preconditioner`] `M⁻¹`.
/// - `b`: Right-hand side device vector of length `n`.
/// - `x`: Initial guess on entry; overwritten in place with the approximate solution on exit.
/// - `config`: Iteration limit and stopping tolerances ([`IterativeConfig`]).
///
/// # Returns
///
/// A [`SolveReport`] reporting convergence, iteration count, and residual norms.
///
/// # Errors
///
/// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
/// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0`.
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or `x.len() != op.nrows()`.
/// - [`LibreSparseError::NumericalBreakdown`] if `⟨r, M⁻¹ r⟩ ≤ 0` (at initialization) or `< 0` /
///   non-finite during iteration (indicating `M` is not SPD), or if the Givens pivot `γ == 0`.
/// - [`LibreSparseError::DeviceError`] if a device reduction readback fails.
pub fn minres_solve<F, A, P>(
    client: &Client,
    op: &A,
    precond: &P,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "minres_solve")?;
    config.validate()?;
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("minres_solve"));
    }
    if b.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "minres_solve b",
            expected: n,
            actual: b.len(),
        });
    }
    if x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "minres_solve x",
            expected: n,
            actual: x.len(),
        });
    }

    let mut solver = MinresSolver::<F>::new(client, n);
    solver.solve(client, op, precond, b, x, config)
}
