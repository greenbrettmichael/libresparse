//! Portable GPU Krylov iterative linear solvers:
//! - [`cgnr_solve`]: Preconditioned CGNR for least-squares normal equations $(J^T J + D^2) x = J^T b$
//! - [`bicgstab_solve`]: Right-preconditioned BiCGSTAB for general non-symmetric $A x = b$
//! - [`gmres_solve`]: Right-preconditioned restarted `GMRES(m)` using BLAS-2 CGS2 orthogonalization
//! - [`minres_solve`]: Preconditioned MINRES for symmetric indefinite systems $A x = b$
//!
//! All solvers reuse [`LinearOperator`], [`Preconditioner`], [`RectangularOperator`],
//! [`IterativeConfig`], and [`SolveReport`], execute inner iterations on device with zero
//! per-iteration GPU allocations, and run portably across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.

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

/// Paired `(A, A^T)` CSR operator for fast atomic-free forward and transpose SpMV (e.g., CGNR).
///
/// Retains the [`CsrTransposePlan`] so updating numeric values across nonlinear Levenberg-Marquardt
/// steps requires a single coalesced gather kernel with zero sorting or allocations.
pub struct CsrTransposePair<R: Runtime, F: Float> {
    a: CsrMatrix<R, F>,
    a_t: CsrMatrix<R, F>,
    plan: CsrTransposePlan<R>,
}

impl<R: Runtime, F: Float + CubeElement> CsrTransposePair<R, F> {
    /// Build a `(A, A^T)` pair on GPU from CSR matrix `a`.
    pub fn new(client: &ComputeClient<R>, a: CsrMatrix<R, F>) -> Result<Self> {
        let plan = CsrTransposePlan::analyze(client, &a)?;
        let a_t = plan.transpose(client, &a)?;
        Ok(Self { a, a_t, plan })
    }

    /// Update the numeric values of `A` from host and refresh `A^T` on GPU in one gather launch.
    pub fn update_values(&mut self, client: &ComputeClient<R>, values: &[F]) -> Result<()> {
        self.a.update_values(client, values)?;
        self.plan.update_values(client, &self.a, &mut self.a_t)
    }

    /// Update the numeric values of `A` from device and refresh `A^T` in one gather launch.
    pub fn update_values_device(
        &mut self,
        client: &ComputeClient<R>,
        values: &DeviceVec<R, F>,
    ) -> Result<()> {
        self.a.update_values_device(client, values)?;
        self.plan.update_values(client, &self.a, &mut self.a_t)
    }

    #[inline]
    pub fn matrix(&self) -> &CsrMatrix<R, F> {
        &self.a
    }

    #[inline]
    pub fn transpose_matrix(&self) -> &CsrMatrix<R, F> {
        &self.a_t
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> RectangularOperator<R, F>
    for CsrTransposePair<R, F>
{
    #[inline]
    fn nrows(&self) -> usize {
        self.a.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.a.ncols()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        csr_spmv(client, F::new(1.0), &self.a, x, F::new(0.0), y)
    }

    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        csr_spmv(client, F::new(1.0), &self.a_t, x, F::new(0.0), y)
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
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
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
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

/// Configuration for restarted right-preconditioned [`gmres_solve`] and [`GmresSolver`].
#[derive(Debug, Clone, Copy)]
pub struct GmresConfig {
    /// Maximum total Arnoldi iterations across all restarts.
    pub max_iters: usize,
    /// Krylov subspace restart dimension `m` (e.g., `30` or `50`).
    pub restart: usize,
    /// Relative residual tolerance: `||r||_2 <= max(atol, rtol * ||b||_2)`.
    pub rtol: f64,
    /// Absolute residual tolerance floor.
    pub atol: f64,
    /// Enable second Classical Gram-Schmidt pass (CGS2 / DGKS) for machine-precision orthogonality.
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
fn fill_zero_kernel<F: Float + CubeElement>(dst: &mut Array<F>, n: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    let z = F::new(0.0);
    while i < limit {
        dst[i] = z;
        i += stride;
    }
}

fn zero_vec_in_place<R: Runtime, F: Float + CubeElement>(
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

/// BiCGSTAB fused search-direction update: `p[i] = r[i] + beta * (p[i] - omega * v[i])`.
#[cube(launch_unchecked)]
fn bicgstab_update_p_kernel<F: Float + CubeElement, N: Size>(
    r: &Array<Vector<F, N>>,
    v: &Array<Vector<F, N>>,
    p: &mut Array<Vector<F, N>>,
    beta: F,
    omega: F,
    n_vecs: u32,
) {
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
    r: &Array<Vector<F, N>>,
    v: &Array<Vector<F, N>>,
    s: &mut Array<Vector<F, N>>,
    alpha: F,
    n_vecs: u32,
) {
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
    y: &Array<Vector<F, N>>,
    z: &Array<Vector<F, N>>,
    s: &Array<Vector<F, N>>,
    t: &Array<Vector<F, N>>,
    x: &mut Array<Vector<F, N>>,
    r: &mut Array<Vector<F, N>>,
    alpha: F,
    omega: F,
    n_vecs: u32,
) {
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
    src: &Array<F>,
    dst: &mut Array<F>,
    scale: F,
    col_off_u32: u32,
    n_u32: u32,
) {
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
fn read_dense_col_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    col_off_u32: u32,
    n_u32: u32,
) {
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
    y: &Array<Vector<F, N>>,
    w1: &Array<Vector<F, N>>,
    w2: &Array<Vector<F, N>>,
    w_out: &mut Array<Vector<F, N>>,
    x: &mut Array<Vector<F, N>>,
    oldeps: F,
    delta: F,
    inv_gamma: F,
    phi: F,
    n_vecs: u32,
) {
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
    src: &Array<Vector<F, N>>,
    dst: &mut Array<Vector<F, N>>,
    scale: F,
    n_vecs: u32,
) {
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
fn dot_f64_scratch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DeviceVec<R, F>,
    b: &DeviceVec<R, F>,
    out: &mut DeviceScalar<R, F>,
    scratch: &mut DotScratch<R, F>,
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

struct NormalEquationsOp<'a, R: Runtime, F: Float, O: RectangularOperator<R, F> + ?Sized> {
    op: &'a O,
    diag_damping: Option<&'a DeviceVec<R, F>>,
    tmp_handle: Handle,
}

impl<R: Runtime, F: Float + CubeElement, O: RectangularOperator<R, F> + ?Sized> LinearOperator<R, F>
    for NormalEquationsOp<'_, R, F, O>
{
    #[inline]
    fn nrows(&self) -> usize {
        self.op.ncols()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let mut tmp = DeviceVec::<R, F>::from_handle(self.tmp_handle.clone(), self.op.nrows());
        self.op.apply(client, x, &mut tmp)?;
        self.op.apply_transpose(client, &tmp, y)?;
        if let Some(d) = self.diag_damping {
            add_diag_sq_mul(client, d, x, y)?;
        }
        Ok(())
    }
}

/// Workspace-reusable CGNR solver for normal equations `(J^T J + diag(d)^2) x = J^T b`.
///
/// Pre-allocates the residual temporary, projected right-hand side `J^T b`, and inner
/// [`PcgSolver`] buffers once so repeated nonlinear Levenberg-Marquardt / Gauss-Newton solves
/// execute with **zero GPU allocations**.
pub struct CgnrSolver<R: Runtime, F: Float> {
    nrows: usize,
    ncols: usize,
    rhs: DeviceVec<R, F>,
    tmp: DeviceVec<R, F>,
    pcg: PcgSolver<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> CgnrSolver<R, F> {
    /// Allocate a reusable CGNR workspace for `nrows x ncols` rectangular operators.
    pub fn new(client: &ComputeClient<R>, nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            rhs: DeviceVec::<R, F>::uninit(client, ncols),
            tmp: DeviceVec::<R, F>::uninit(client, nrows),
            pcg: PcgSolver::<R, F>::new(client, ncols),
        }
    }

    /// Number of rows `m` this workspace was allocated for.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` this workspace was allocated for.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> CgnrSolver<R, F> {
    /// Solve `(J^T J + diag(d)^2) x = J^T b` reusing this workspace with **zero GPU allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn solve<O, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &O,
        diag_damping: Option<&DeviceVec<R, F>>,
        precond: &P,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        O: RectangularOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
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

/// Solve the normal equations `(J^T J + diag(d)^2) x = J^T b` using Preconditioned Conjugate
/// Gradient on the Normal Equations (**CGNR**).
///
/// For repeated solves of the same shape `(m, n)`, prefer [`CgnrSolver`] to avoid reallocating
/// GPU workspace buffers on every call.
#[allow(clippy::too_many_arguments)]
pub fn cgnr_solve<R, F, O, P>(
    client: &ComputeClient<R>,
    op: &O,
    diag_damping: Option<&DeviceVec<R, F>>,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    O: RectangularOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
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

    let mut solver = CgnrSolver::<R, F>::new(client, m, n);
    solver.solve(client, op, diag_damping, precond, b, x, config)
}

// ============================================================================
// 2. Right-Preconditioned BiCGSTAB (General Non-Symmetric A x = b)
// ============================================================================

/// Workspace-reusable right-preconditioned **BiCGSTAB** solver for general non-symmetric `A x = b`.
///
/// Pre-allocates all 8 working vectors and reduction scratch once in [`BiCgStabSolver::new`] so
/// repeated calls to [`BiCgStabSolver::solve`] execute with **zero GPU allocations**.
pub struct BiCgStabSolver<R: Runtime, F: Float> {
    dim: usize,
    scratch: DotScratch<R, F>,
    scalar_tmp: DeviceScalar<R, F>,
    r: DeviceVec<R, F>,
    r_hat: DeviceVec<R, F>,
    p: DeviceVec<R, F>,
    v: DeviceVec<R, F>,
    y: DeviceVec<R, F>,
    s: DeviceVec<R, F>,
    z: DeviceVec<R, F>,
    t: DeviceVec<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> BiCgStabSolver<R, F> {
    /// Allocate a reusable BiCGSTAB workspace for `n x n` linear systems.
    pub fn new(client: &ComputeClient<R>, n: usize) -> Self {
        Self {
            dim: n,
            scratch: DotScratch::<R, F>::new(client, n),
            scalar_tmp: DeviceScalar::<R, F>::zero(client),
            r: DeviceVec::<R, F>::uninit(client, n),
            r_hat: DeviceVec::<R, F>::uninit(client, n),
            p: DeviceVec::<R, F>::uninit(client, n),
            v: DeviceVec::<R, F>::uninit(client, n),
            y: DeviceVec::<R, F>::uninit(client, n),
            s: DeviceVec::<R, F>::uninit(client, n),
            z: DeviceVec::<R, F>::uninit(client, n),
            t: DeviceVec::<R, F>::uninit(client, n),
        }
    }

    /// Problem dimension `n` this workspace was allocated for.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> BiCgStabSolver<R, F> {
    /// Solve a general non-symmetric linear system `A x = b` reusing this workspace with
    /// **zero GPU allocations**.
    pub fn solve<A, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &A,
        precond: &P,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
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

        let b_norm =
            dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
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
            let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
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
                    bicgstab_update_p_kernel::launch_unchecked::<F, R>(
                        client,
                        cc.clone(),
                        cd,
                        vec_size,
                        self.r.as_array_arg(),
                        self.v.as_array_arg(),
                        self.p.as_array_arg(),
                        f_from_f64::<F>(beta),
                        f_from_f64::<F>(omega),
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
                bicgstab_compute_s_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    vec_size,
                    self.r.as_array_arg(),
                    self.v.as_array_arg(),
                    self.s.as_array_arg(),
                    f_from_f64::<F>(alpha),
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
                let rel = if b_norm > 0.0 { s_norm / b_norm } else { s_norm };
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
                bicgstab_update_x_r_kernel::launch_unchecked::<F, R>(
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
                    f_from_f64::<F>(alpha),
                    f_from_f64::<F>(omega),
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
                let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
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

        let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: r_norm,
            initial_residual_norm: initial_r_norm,
            relative_residual: rel,
        })
    }
}

/// Solve a general non-symmetric linear system `A x = b` using right-preconditioned **BiCGSTAB**.
///
/// For repeated solves of the same dimension `n`, prefer [`BiCgStabSolver`] to reuse GPU
/// workspace buffers with zero allocations per solve.
pub fn bicgstab_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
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

    let mut solver = BiCgStabSolver::<R, F>::new(client, n);
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 3. Restarted Right-Preconditioned GMRES(m) with BLAS-2 CGS2
// ============================================================================

/// Workspace-reusable restarted right-preconditioned **GMRES(m)** solver with BLAS-2 CGS2
/// orthogonalization.
///
/// Pre-allocates the dense Krylov basis `V` (`n × (max_restart + 1)`), working vectors, and
/// host Hessenberg/Givens buffers once in [`GmresSolver::new`]. If a subsequent [`GmresSolver::solve`]
/// requests a larger effective restart dimension than `max_restart`, the basis automatically grows
/// once and is reused thereafter.
pub struct GmresSolver<R: Runtime, F: Float> {
    dim: usize,
    max_restart: usize,
    scratch: DotScratch<R, F>,
    scalar_tmp: DeviceScalar<R, F>,
    v_basis: DenseMatrix<R, F>,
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

impl<R: Runtime, F: Float + CubeElement> GmresSolver<R, F> {
    /// Allocate a reusable GMRES workspace for `n x n` linear systems up to restart dimension
    /// `max_restart`.
    pub fn new(client: &ComputeClient<R>, n: usize, max_restart: usize) -> Self {
        let cap = max_restart.max(1);
        Self {
            dim: n,
            max_restart: cap,
            scratch: DotScratch::<R, F>::new(client, n),
            scalar_tmp: DeviceScalar::<R, F>::zero(client),
            v_basis: DenseMatrix::<R, F>::uninit(client, n, cap + 1),
            r: DeviceVec::<R, F>::uninit(client, n),
            w: DeviceVec::<R, F>::uninit(client, n),
            z: DeviceVec::<R, F>::uninit(client, n),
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

    /// Problem dimension `n` this workspace was allocated for.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Current Krylov basis restart capacity `max_restart`.
    #[inline]
    pub fn max_restart(&self) -> usize {
        self.max_restart
    }

    fn ensure_restart_capacity(&mut self, client: &ComputeClient<R>, m: usize) {
        if m <= self.max_restart {
            return;
        }
        self.max_restart = m;
        self.v_basis = DenseMatrix::<R, F>::uninit(client, self.dim, m + 1);
        self.h_handle = client.empty((m + 1) * size_of::<F>());
        self.dh_handle = client.empty((m + 1) * size_of::<F>());
        self.h_mat.resize((m + 1) * m, 0.0);
        self.cs.resize(m, 0.0);
        self.sn.resize(m, 0.0);
        self.g.resize(m + 1, 0.0);
        self.y_host.resize(m, 0.0);
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> GmresSolver<R, F> {
    /// Solve a general non-symmetric linear system `A x = b` reusing this Krylov basis workspace.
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

        let b_norm =
            dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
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
                write_scaled_dense_col_kernel::launch_unchecked::<F, R>(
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

                // Read V[:, j] -> r, apply right preconditioner z = M^{-1} r, then w = A * z.
                unsafe {
                    read_dense_col_kernel::launch_unchecked::<F, R>(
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
                    let mut dh_col =
                        DeviceVec::<R, F>::from_handle(self.dh_handle.clone(), j + 1);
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
                        write_scaled_dense_col_kernel::launch_unchecked::<F, R>(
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
            let y_dev = DeviceVec::<R, F>::from_slice(client, &self.y_f);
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
                    let rel = if b_norm > 0.0 { true_r / b_norm } else { true_r };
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

/// Solve a general non-symmetric linear system `A x = b` using restarted right-preconditioned
/// **GMRES(m)** with BLAS-2 Classical Gram-Schmidt (`CGS2` / DGKS reorthogonalization).
///
/// For repeated solves of the same dimension `n`, prefer [`GmresSolver`] to reuse the dense
/// Krylov basis `V` across calls.
pub fn gmres_solve<R, F, A, P>(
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
    let mut solver = GmresSolver::<R, F>::new(client, n, m);
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 4. Preconditioned MINRES (Symmetric Indefinite A x = b)
// ============================================================================

/// Workspace-reusable preconditioned **MINRES** solver for symmetric (possibly indefinite)
/// linear systems `A x = b`.
///
/// Pre-allocates all Lanczos vectors and reduction scratch once in [`MinresSolver::new`] so
/// repeated calls to [`MinresSolver::solve`] execute with **zero GPU allocations**.
pub struct MinresSolver<R: Runtime, F: Float> {
    dim: usize,
    scratch: DotScratch<R, F>,
    scalar_tmp: DeviceScalar<R, F>,
    r1: DeviceVec<R, F>,
    r2: DeviceVec<R, F>,
    y: DeviceVec<R, F>,
    v: DeviceVec<R, F>,
    w: DeviceVec<R, F>,
    w1: DeviceVec<R, F>,
    w2: DeviceVec<R, F>,
    ax: DeviceVec<R, F>,
}

impl<R: Runtime, F: Float + CubeElement> MinresSolver<R, F> {
    /// Allocate a reusable MINRES workspace for `n x n` linear systems.
    pub fn new(client: &ComputeClient<R>, n: usize) -> Self {
        Self {
            dim: n,
            scratch: DotScratch::<R, F>::new(client, n),
            scalar_tmp: DeviceScalar::<R, F>::zero(client),
            r1: DeviceVec::<R, F>::uninit(client, n),
            r2: DeviceVec::<R, F>::uninit(client, n),
            y: DeviceVec::<R, F>::uninit(client, n),
            v: DeviceVec::<R, F>::uninit(client, n),
            w: DeviceVec::<R, F>::uninit(client, n),
            w1: DeviceVec::<R, F>::uninit(client, n),
            w2: DeviceVec::<R, F>::uninit(client, n),
            ax: DeviceVec::<R, F>::uninit(client, n),
        }
    }

    /// Problem dimension `n` this workspace was allocated for.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> MinresSolver<R, F> {
    /// Solve a symmetric (possibly indefinite) linear system `A x = b` reusing this workspace with
    /// **zero GPU allocations**.
    pub fn solve<A, P>(
        &mut self,
        client: &ComputeClient<R>,
        op: &A,
        precond: &P,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<R, F> + ?Sized,
        P: Preconditioner<R, F> + ?Sized,
    {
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

        let b_norm =
            dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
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
                reason: format!(
                    "MINRES preconditioner is not SPD (<r, M^-1 r> = {beta1_sq:e})"
                ),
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
                scale_copy_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    vec_size,
                    self.y.as_array_arg(),
                    self.v.as_array_arg(),
                    f_from_f64::<F>(1.0 / beta),
                    n_vecs as u32,
                );
            }

            // y = A * v
            op.apply(client, &self.v, &mut self.y)?;
            if iter > 1 {
                axpy(client, f_from_f64::<F>(-(beta / oldb)), &self.r1, &mut self.y)?;
            }
            let alfa = dot_f64_scratch(
                client,
                &self.v,
                &self.y,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            axpy(client, f_from_f64::<F>(-(alfa / beta)), &self.r2, &mut self.y)?;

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
                    reason: format!(
                        "MINRES preconditioner breakdown (<r, M^-1 r> = {beta_sq:e})"
                    ),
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
                minres_update_w_x_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    vec_size,
                    self.v.as_array_arg(),
                    self.w1.as_array_arg(),
                    self.w2.as_array_arg(),
                    self.w.as_array_arg(),
                    x.as_array_arg(),
                    f_from_f64::<F>(oldeps),
                    f_from_f64::<F>(delta),
                    f_from_f64::<F>(1.0 / gamma),
                    f_from_f64::<F>(phi),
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
                    let rel = if b_norm > 0.0 { true_r / b_norm } else { true_r };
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

/// Solve a symmetric (possibly **indefinite**) linear system `A x = b` with an SPD preconditioner
/// `M` using Paige–Saunders **MINRES** (3-term Lanczos recurrence + Givens QR update).
///
/// For repeated solves of the same dimension `n`, prefer [`MinresSolver`] to reuse GPU workspace
/// buffers with zero allocations per solve.
pub fn minres_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<R, F> + ?Sized,
    P: Preconditioner<R, F> + ?Sized,
{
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

    let mut solver = MinresSolver::<R, F>::new(client, n);
    solver.solve(client, op, precond, b, x, config)
}
