//! Portable GPU Krylov iterative linear solvers:
//! - [`cgnr_solve`]: Preconditioned CGNR for least-squares normal equations $(J^T J + D^2) x = J^T b$
//! - [`bicgstab_solve`]: Right-preconditioned BiCGSTAB for general non-symmetric $A x = b$
//! - [`gmres_solve`]: Right-preconditioned restarted `GMRES(m)` using BLAS-2 CGS2 orthogonalization
//! - [`minres_solve`]: Preconditioned MINRES for symmetric indefinite systems $A x = b$
//!
//! All solvers reuse [`LinearOperator`] and [`Preconditioner`] from [`crate::pcg`], execute inner
//! iterations on device with zero per-iteration GPU allocations, and run portably across CUDA,
//! Vulkan SPIR-V, and WebGPU/WGSL.

use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{
    DotScratch, add_diag_sq_mul, axpy, dot_into_with_scratch, nrm2, scal,
};
use crate::blas2::gemv;
use crate::dense::{DenseMatrix, Transpose};
use crate::error::{LibreSparseError, Result};
use crate::pcg::{LinearOperator, PcgConfig, Preconditioner, pcg_solve};
use crate::spmm::CsrTransposePlan;
use crate::spmv::csr_spmv;
use crate::types::{CsrMatrix, DeviceScalar, DeviceVec, best_vector_size, launch_config_1d};

// ============================================================================
// Traits, Configs & Reports
// ============================================================================

/// Rectangular linear operator supporting both forward ($A x$) and transpose ($A^T y$) action.
pub trait RectangularOperator<R: Runtime, F: Float> {
    /// Number of rows `m` of `A`.
    fn nrows(&self) -> usize;

    /// Number of columns `n` of `A`.
    fn ncols(&self) -> usize;

    /// Forward action: overwrite `y` (length `m`) with `A * x` (length `n`).
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;

    /// Transpose action: overwrite `y` (length `n`) with `A^T * x` (length `m`).
    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()>;
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> RectangularOperator<R, F>
    for DenseMatrix<R, F>
{
    #[inline]
    fn nrows(&self) -> usize {
        DenseMatrix::nrows(self)
    }

    #[inline]
    fn ncols(&self) -> usize {
        DenseMatrix::ncols(self)
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        gemv(client, Transpose::NoTrans, F::new(1.0), self, x, F::new(0.0), y)
    }

    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        gemv(client, Transpose::Trans, F::new(1.0), self, x, F::new(0.0), y)
    }
}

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
        let plan = CsrTransposePlan::analyze(client, &a);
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
}

/// Configuration for [`cgnr_solve`], [`bicgstab_solve`], and [`minres_solve`].
#[derive(Debug, Clone, Copy)]
pub struct KrylovConfig {
    /// Maximum number of iterations.
    pub max_iters: usize,
    /// Relative residual tolerance: `||r||_2 <= max(atol, rtol * ||b||_2)`.
    pub rtol: f64,
    /// Absolute residual tolerance floor.
    pub atol: f64,
    /// Iterations between host convergence checks (for CGNR; BiCGSTAB/MINRES check scalar norms).
    pub check_interval: usize,
}

impl Default for KrylovConfig {
    fn default() -> Self {
        Self {
            max_iters: 1_000,
            rtol: 1e-8,
            atol: 0.0,
            check_interval: 10,
        }
    }
}

impl KrylovConfig {
    fn validate(&self) -> Result<()> {
        if self.max_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "KrylovConfig::max_iters must be >= 1".into(),
            ));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "KrylovConfig::rtol must be finite and >= 0".into(),
            ));
        }
        if !self.atol.is_finite() || self.atol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "KrylovConfig::atol must be finite and >= 0".into(),
            ));
        }
        if self.check_interval == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "KrylovConfig::check_interval must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Configuration for restarted right-preconditioned [`gmres_solve`].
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

/// Convergence report returned by Tier 4 Krylov solvers.
#[derive(Debug, Clone, Copy)]
pub struct KrylovReport {
    /// Number of iterations executed.
    pub iterations: usize,
    /// Final Euclidean residual norm `||r||_2`.
    pub residual_norm: f64,
    /// Relative residual norm `||r||_2 / ||b||_2` (or `||r||_2` if `||b||_2 == 0`).
    pub relative_residual: f64,
    /// Whether convergence tolerance was met.
    pub converged: bool,
}

impl KrylovReport {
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

// ============================================================================
// Fused Krylov Helper Kernels
// ============================================================================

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

struct NormalEquationsOp<'a, R: Runtime, F: Float, O: RectangularOperator<R, F>> {
    op: &'a O,
    diag_damping: Option<&'a DeviceVec<R, F>>,
    tmp_handle: Handle,
}

impl<R: Runtime, F: Float + CubeElement, O: RectangularOperator<R, F>> LinearOperator<R, F>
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

/// Solve the normal equations `(J^T J + diag(d)^2) x = J^T b` using Preconditioned Conjugate
/// Gradient on the Normal Equations (**CGNR**, matching Ceres Solver's `CUDA_CGNR`).
///
/// Never forms `J^T J` explicitly; inner iterations execute via [`pcg_solve`] with zero GPU
/// allocations and zero host sync between `check_interval` iterations.
#[allow(clippy::too_many_arguments)]
pub fn cgnr_solve<R, F, O, P>(
    client: &ComputeClient<R>,
    op: &O,
    diag_damping: Option<&DeviceVec<R, F>>,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &KrylovConfig,
) -> Result<KrylovReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    O: RectangularOperator<R, F>,
    P: Preconditioner<R, F>,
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

    // Form rhs = J^T b on device.
    let mut rhs = DeviceVec::<R, F>::uninit(client, n);
    op.apply_transpose(client, b, &mut rhs)?;

    let tmp_handle = client.empty(m * size_of::<F>());
    let normal_op = NormalEquationsOp {
        op,
        diag_damping,
        tmp_handle,
    };

    let pcg_cfg = PcgConfig {
        max_iters: config.max_iters,
        rtol: config.rtol,
        atol: config.atol,
        check_interval: config.check_interval,
    };
    let report = pcg_solve(client, &normal_op, precond, &rhs, x, &pcg_cfg)?;
    let rel = if report.initial_residual_norm > 0.0 {
        report.residual_norm / report.initial_residual_norm
    } else {
        report.residual_norm
    };
    Ok(KrylovReport {
        iterations: report.iterations,
        residual_norm: report.residual_norm,
        relative_residual: rel,
        converged: report.converged,
    })
}

// ============================================================================
// 2. Right-Preconditioned BiCGSTAB (General Non-Symmetric A x = b)
// ============================================================================

/// Solve a general non-symmetric linear system `A x = b` using right-preconditioned **BiCGSTAB**.
///
/// Inner iterations perform zero GPU allocations and fuse vector updates (`p`, `s`, `x`, `r`)
/// to minimize global memory bandwidth.
pub fn bicgstab_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &KrylovConfig,
) -> Result<KrylovReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<R, F>,
    P: Preconditioner<R, F>,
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

    let mut scratch = DotScratch::<R, F>::new(client, n);
    let mut scalar_tmp = DeviceScalar::<R, F>::zero(client);

    let b_norm = f_to_f64(nrm2(client, b)?);
    let tol = config.atol.max(config.rtol * b_norm);

    // r = b - A * x
    let mut r = DeviceVec::<R, F>::uninit(client, n);
    op.apply(client, x, &mut r)?;
    // r = b - r  =>  r <- -1 * r + b
    let mut tmp_b = b.clone_device(client);
    axpy(client, F::new(-1.0), &r, &mut tmp_b)?;
    r.copy_from(client, &tmp_b)?;

    let mut r_norm = dot_f64_scratch(client, &r, &r, &mut scalar_tmp, &mut scratch)?.sqrt();
    if r_norm <= tol {
        let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
        return Ok(KrylovReport {
            iterations: 0,
            residual_norm: r_norm,
            relative_residual: rel,
            converged: true,
        });
    }

    let r_hat = r.clone_device(client);
    let mut p = DeviceVec::<R, F>::zeros(client, n);
    let mut v = DeviceVec::<R, F>::zeros(client, n);
    let mut y = DeviceVec::<R, F>::uninit(client, n);
    let s = DeviceVec::<R, F>::uninit(client, n);
    let mut z = DeviceVec::<R, F>::uninit(client, n);
    let mut t = DeviceVec::<R, F>::uninit(client, n);

    let vec_size = best_vector_size::<F>(n);
    let n_vecs = n / vec_size;
    let (cc, cd) = launch_config_1d(n_vecs);

    let mut rho_prev = 1.0f64;
    let mut alpha = 1.0f64;
    let mut omega = 1.0f64;

    for iter in 1..=config.max_iters {
        let rho = dot_f64_scratch(client, &r_hat, &r, &mut scalar_tmp, &mut scratch)?;
        if !rho.is_finite() || rho.abs() == 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: iter,
                reason: format!("BiCGSTAB rho breakdown (rho = {rho:e})"),
            });
        }

        let beta = (rho / rho_prev) * (alpha / omega);
        if iter == 1 {
            p.copy_from(client, &r)?;
        } else {
            unsafe {
                bicgstab_update_p_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    vec_size,
                    r.as_array_arg(),
                    v.as_array_arg(),
                    p.as_array_arg(),
                    f_from_f64::<F>(beta),
                    f_from_f64::<F>(omega),
                    n_vecs as u32,
                );
            }
        }

        precond.apply(client, &p, &mut y)?;
        op.apply(client, &y, &mut v)?;

        let sigma = dot_f64_scratch(client, &r_hat, &v, &mut scalar_tmp, &mut scratch)?;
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
                r.as_array_arg(),
                v.as_array_arg(),
                s.as_array_arg(),
                f_from_f64::<F>(alpha),
                n_vecs as u32,
            );
        }

        let s_norm = dot_f64_scratch(client, &s, &s, &mut scalar_tmp, &mut scratch)?.sqrt();
        if s_norm <= tol {
            axpy(client, f_from_f64::<F>(alpha), &y, x)?;
            let rel = if b_norm > 0.0 { s_norm / b_norm } else { s_norm };
            return Ok(KrylovReport {
                iterations: iter,
                residual_norm: s_norm,
                relative_residual: rel,
                converged: true,
            });
        }

        precond.apply(client, &s, &mut z)?;
        op.apply(client, &z, &mut t)?;

        let tt = dot_f64_scratch(client, &t, &t, &mut scalar_tmp, &mut scratch)?;
        if !tt.is_finite() || tt == 0.0 {
            return Err(LibreSparseError::NumericalBreakdown {
                iteration: iter,
                reason: format!("BiCGSTAB <t, t> breakdown ({tt:e})"),
            });
        }
        let ts = dot_f64_scratch(client, &t, &s, &mut scalar_tmp, &mut scratch)?;
        omega = ts / tt;

        unsafe {
            bicgstab_update_x_r_kernel::launch_unchecked::<F, R>(
                client,
                cc.clone(),
                cd,
                vec_size,
                y.as_array_arg(),
                z.as_array_arg(),
                s.as_array_arg(),
                t.as_array_arg(),
                x.as_array_arg(),
                r.as_array_arg(),
                f_from_f64::<F>(alpha),
                f_from_f64::<F>(omega),
                n_vecs as u32,
            );
        }

        r_norm = dot_f64_scratch(client, &r, &r, &mut scalar_tmp, &mut scratch)?.sqrt();
        if r_norm <= tol {
            let rel = if b_norm > 0.0 { r_norm / b_norm } else { r_norm };
            return Ok(KrylovReport {
                iterations: iter,
                residual_norm: r_norm,
                relative_residual: rel,
                converged: true,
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
    Ok(KrylovReport {
        iterations: config.max_iters,
        residual_norm: r_norm,
        relative_residual: rel,
        converged: false,
    })
}

// ============================================================================
// 3. Restarted Right-Preconditioned GMRES(m) with BLAS-2 CGS2
// ============================================================================

/// Solve a general non-symmetric linear system `A x = b` using restarted right-preconditioned
/// **GMRES(m)** with BLAS-2 Classical Gram-Schmidt (`CGS2` / DGKS reorthogonalization).
///
/// Stores the Krylov basis `V` as a contiguous column-major [`DenseMatrix`] of shape `n × (m + 1)`
/// so orthogonalization and solution reconstruction execute via coalesced BLAS-2 [`gemv`] calls
/// instead of $O(m^2)$ scalar dot/axpy launches.
pub fn gmres_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &GmresConfig,
) -> Result<KrylovReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<R, F>,
    P: Preconditioner<R, F>,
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
    let mut scratch = DotScratch::<R, F>::new(client, n);
    let mut scalar_tmp = DeviceScalar::<R, F>::zero(client);

    let b_norm = f_to_f64(nrm2(client, b)?);
    let tol = config.atol.max(config.rtol * b_norm);

    let v_basis = DenseMatrix::<R, F>::uninit(client, n, m + 1);
    let mut r = DeviceVec::<R, F>::uninit(client, n);
    let mut w = DeviceVec::<R, F>::uninit(client, n);
    let mut z = DeviceVec::<R, F>::uninit(client, n);
    let h_handle = client.empty((m + 1) * size_of::<F>());
    let dh_handle = client.empty((m + 1) * size_of::<F>());

    let (cc_n, cd_n) = launch_config_1d(n);

    // Host Hessenberg (column-major (m + 1) x m) & Givens storage.
    let mut h_mat = vec![0.0f64; (m + 1) * m];
    let mut cs = vec![0.0f64; m];
    let mut sn = vec![0.0f64; m];
    let mut g = vec![0.0f64; m + 1];

    let mut total_iters = 0usize;
    let mut last_resid;

    loop {
        // Compute true residual r = b - A * x.
        op.apply(client, x, &mut w)?;
        r.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &w, &mut r)?;

        let beta = dot_f64_scratch(client, &r, &r, &mut scalar_tmp, &mut scratch)?.sqrt();
        last_resid = beta;
        if beta <= tol {
            let rel = if b_norm > 0.0 { beta / b_norm } else { beta };
            return Ok(KrylovReport {
                iterations: total_iters,
                residual_norm: beta,
                relative_residual: rel,
                converged: true,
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
                r.as_array_arg(),
                v_basis.as_array_arg(),
                f_from_f64::<F>(1.0 / beta),
                0u32,
                n as u32,
            );
        }

        h_mat.fill(0.0);
        g.fill(0.0);
        g[0] = beta;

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
                    v_basis.as_array_arg(),
                    r.as_array_arg(),
                    (j * n) as u32,
                    n as u32,
                );
            }
            precond.apply(client, &r, &mut z)?;
            op.apply(client, &z, &mut w)?;

            // BLAS-2 CGS / CGS2 orthogonalization against V[:, 0..=j].
            let v_sub = v_basis.prefix_cols_view(j + 1);
            let mut h_col = DeviceVec::<R, F>::from_handle(h_handle.clone(), j + 1);
            gemv(
                client,
                Transpose::Trans,
                F::new(1.0),
                &v_sub,
                &w,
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
                &mut w,
            )?;

            if config.reorthogonalize {
                let mut dh_col = DeviceVec::<R, F>::from_handle(dh_handle.clone(), j + 1);
                gemv(
                    client,
                    Transpose::Trans,
                    F::new(1.0),
                    &v_sub,
                    &w,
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
                    &mut w,
                )?;
                axpy(client, F::new(1.0), &dh_col, &mut h_col)?;
            }

            let h_host = h_col.to_vec(client)?;
            for (i, &val) in h_host.iter().enumerate() {
                h_mat[i + j * (m + 1)] = f_to_f64(val);
            }
            let w_norm = dot_f64_scratch(client, &w, &w, &mut scalar_tmp, &mut scratch)?.sqrt();
            h_mat[(j + 1) + j * (m + 1)] = w_norm;

            if w_norm > 0.0 {
                unsafe {
                    write_scaled_dense_col_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        w.as_array_arg(),
                        v_basis.as_array_arg(),
                        f_from_f64::<F>(1.0 / w_norm),
                        ((j + 1) * n) as u32,
                        n as u32,
                    );
                }
            }

            // Apply previous Givens rotations to column j of H.
            for i in 0..j {
                let hi = h_mat[i + j * (m + 1)];
                let hi1 = h_mat[(i + 1) + j * (m + 1)];
                h_mat[i + j * (m + 1)] = cs[i] * hi + sn[i] * hi1;
                h_mat[(i + 1) + j * (m + 1)] = -sn[i] * hi + cs[i] * hi1;
            }

            // Compute new Givens rotation eliminating H[j+1, j].
            let hjj = h_mat[j + j * (m + 1)];
            let hj1j = h_mat[(j + 1) + j * (m + 1)];
            let denom = hjj.hypot(hj1j);
            if denom == 0.0 {
                cs[j] = 1.0;
                sn[j] = 0.0;
            } else {
                cs[j] = hjj / denom;
                sn[j] = hj1j / denom;
            }
            h_mat[j + j * (m + 1)] = cs[j] * hjj + sn[j] * hj1j;
            h_mat[(j + 1) + j * (m + 1)] = 0.0;

            let gj = g[j];
            g[j] = cs[j] * gj;
            g[j + 1] = -sn[j] * gj;

            last_resid = g[j + 1].abs();
            if last_resid <= tol || w_norm == 0.0 {
                converged_in_cycle = last_resid <= tol;
                break;
            }
        }

        // Back-substitute upper triangular H[0..k_done, 0..k_done] y = g[0..k_done].
        let mut y_host = vec![0.0f64; k_done];
        for i in (0..k_done).rev() {
            let mut sum = g[i];
            for col in (i + 1)..k_done {
                sum -= h_mat[i + col * (m + 1)] * y_host[col];
            }
            let diag = h_mat[i + i * (m + 1)];
            if diag.abs() > 0.0 {
                y_host[i] = sum / diag;
            }
        }

        // Reconstruct x <- x + M^{-1} (V[:, 0..k_done] * y) via 1 BLAS-2 gemv.
        let y_f: Vec<F> = y_host.iter().map(|&v| f_from_f64::<F>(v)).collect();
        let y_dev = DeviceVec::<R, F>::from_slice(client, &y_f);
        let v_sub = v_basis.prefix_cols_view(k_done);
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &v_sub,
            &y_dev,
            F::new(0.0),
            &mut r,
        )?;
        precond.apply(client, &r, &mut z)?;
        axpy(client, F::new(1.0), &z, x)?;

        if converged_in_cycle {
            // Verify true residual once on exit.
            op.apply(client, x, &mut w)?;
            r.copy_from(client, b)?;
            axpy(client, F::new(-1.0), &w, &mut r)?;
            let true_r = dot_f64_scratch(client, &r, &r, &mut scalar_tmp, &mut scratch)?.sqrt();
            if true_r <= tol {
                let rel = if b_norm > 0.0 { true_r / b_norm } else { true_r };
                return Ok(KrylovReport {
                    iterations: total_iters,
                    residual_norm: true_r,
                    relative_residual: rel,
                    converged: true,
                });
            }
        }
    }

    let rel = if b_norm > 0.0 {
        last_resid / b_norm
    } else {
        last_resid
    };
    Ok(KrylovReport {
        iterations: total_iters,
        residual_norm: last_resid,
        relative_residual: rel,
        converged: false,
    })
}

// ============================================================================
// 4. Preconditioned MINRES (Symmetric Indefinite A x = b)
// ============================================================================

/// Solve a symmetric (possibly **indefinite**) linear system `A x = b` with an SPD preconditioner
/// `M` using Paige–Saunders **MINRES** (3-term Lanczos recurrence + Givens QR update).
pub fn minres_solve<R, F, A, P>(
    client: &ComputeClient<R>,
    op: &A,
    precond: &P,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
    config: &KrylovConfig,
) -> Result<KrylovReport>
where
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<R, F>,
    P: Preconditioner<R, F>,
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

    let mut scratch = DotScratch::<R, F>::new(client, n);
    let mut scalar_tmp = DeviceScalar::<R, F>::zero(client);

    let b_norm = f_to_f64(nrm2(client, b)?);
    let tol = config.atol.max(config.rtol * b_norm);

    // r0 = b - A * x
    let mut r1 = DeviceVec::<R, F>::uninit(client, n);
    let mut y = DeviceVec::<R, F>::uninit(client, n);
    op.apply(client, x, &mut y)?;
    r1.copy_from(client, b)?;
    axpy(client, F::new(-1.0), &y, &mut r1)?;

    let r0_norm = dot_f64_scratch(client, &r1, &r1, &mut scalar_tmp, &mut scratch)?.sqrt();
    if r0_norm <= tol {
        let rel = if b_norm > 0.0 {
            r0_norm / b_norm
        } else {
            r0_norm
        };
        return Ok(KrylovReport {
            iterations: 0,
            residual_norm: r0_norm,
            relative_residual: rel,
            converged: true,
        });
    }

    precond.apply(client, &r1, &mut y)?;
    let beta1_sq = dot_f64_scratch(client, &r1, &y, &mut scalar_tmp, &mut scratch)?;
    if !beta1_sq.is_finite() || beta1_sq <= 0.0 {
        return Err(LibreSparseError::NumericalBreakdown {
            iteration: 0,
            reason: format!(
                "MINRES preconditioner is not SPD (<r, M^-1 r> = {beta1_sq:e})"
            ),
        });
    }
    let beta1 = beta1_sq.sqrt();

    let mut r2 = r1.clone_device(client);
    let v = DeviceVec::<R, F>::uninit(client, n);
    let mut w = DeviceVec::<R, F>::zeros(client, n);
    let mut w1 = DeviceVec::<R, F>::zeros(client, n);
    let mut w2 = DeviceVec::<R, F>::zeros(client, n);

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
                y.as_array_arg(),
                v.as_array_arg(),
                f_from_f64::<F>(1.0 / beta),
                n_vecs as u32,
            );
        }

        // y = A * v
        op.apply(client, &v, &mut y)?;
        if iter > 1 {
            axpy(client, f_from_f64::<F>(-(beta / oldb)), &r1, &mut y)?;
        }
        let alfa = dot_f64_scratch(client, &v, &y, &mut scalar_tmp, &mut scratch)?;
        axpy(client, f_from_f64::<F>(-(alfa / beta)), &r2, &mut y)?;

        // Rotate r1 <- r2, r2 <- y (swap buffers without extra copy).
        core::mem::swap(&mut r1, &mut r2);
        core::mem::swap(&mut r2, &mut y);

        precond.apply(client, &r2, &mut y)?;
        oldb = beta;
        let beta_sq = dot_f64_scratch(client, &r2, &y, &mut scalar_tmp, &mut scratch)?;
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
        core::mem::swap(&mut w1, &mut w2);
        core::mem::swap(&mut w2, &mut w);
        unsafe {
            minres_update_w_x_kernel::launch_unchecked::<F, R>(
                client,
                cc.clone(),
                cd,
                vec_size,
                v.as_array_arg(),
                w1.as_array_arg(),
                w2.as_array_arg(),
                w.as_array_arg(),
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
            let mut ax = DeviceVec::<R, F>::uninit(client, n);
            op.apply(client, x, &mut ax)?;
            axpy(client, F::new(-1.0), b, &mut ax)?;
            scal(client, F::new(-1.0), &mut ax)?;
            let true_r = dot_f64_scratch(client, &ax, &ax, &mut scalar_tmp, &mut scratch)?.sqrt();
            last_resid = true_r;
            if true_r <= tol || beta == 0.0 {
                let rel = if b_norm > 0.0 { true_r / b_norm } else { true_r };
                return Ok(KrylovReport {
                    iterations: iter,
                    residual_norm: true_r,
                    relative_residual: rel,
                    converged: true_r <= tol,
                });
            }
        }
    }

    let rel = if b_norm > 0.0 {
        last_resid / b_norm
    } else {
        last_resid
    };
    Ok(KrylovReport {
        iterations: config.max_iters,
        residual_norm: last_resid,
        relative_residual: rel,
        converged: false,
    })
}
