//! Comprehensive Tier 17 integration tests for `libresparse`:
//! - Pillar 1: GPU Nonlinear Least-Squares (`LevenbergMarquardtSolver`, `DoglegSolver`,
//!   `eval_robust_loss_and_weights`, all 6 `RobustLoss` kernels, `DenseCholesky`/`DenseQr`/
//!   `SparseCholesky`/`SparseQr`/`Lsqr`/`Lsmr`, matrix-free `RectangularOperator` Jacobians,
//!   and Ceres-style `BlockSchurProblem` with `DenseSchur`/`SparseSchur`/`IterativeSchur`).
//! - Pillar 2: Jacobian-Free Newton–Krylov (`JfnkSolver` with `Choice1`/`Choice2`/`Fixed`,
//!   `Forward`/`Central` FD, analytic JVP override, `Gmres`/`Fgmres`/`BiCgStab`, and pluggable
//!   GPU preconditioners `AmgPreconditioner`, `ParIlu0Preconditioner`,
//!   `AdditiveSchwarzPreconditioner`, lagging `SparseLu`) & GPU Anderson Acceleration
//!   (`AndersonAccelerator` `.step()` & `.solve()`).
//! - Pillar 3: GPU ADMM Quadratic Programming Solver (`AdmmQpSolver` — box & equality QPs,
//!   sparse 2D optimal-control QP, `polish: true` active-set KKT polishing, `warm_start`,
//!   zero-refactorization `update_q`/`update_bounds`, and `PrimalInfeasible`/`DualInfeasible`
//!   Farkas certificate detection).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use std::cell::RefCell;
use std::rc::Rc;

use cubecl::prelude::*;
use libresparse::{
    AdditiveSchwarzPreconditioner, AdmmQpConfig, AdmmQpSolver, AmgPreconditioner,
    AndersonAccelerator, AndersonConfig, BlockSchurMethod, BlockSchurNormalEquations,
    BlockSchurProblem, CoarseSpaceKind, CsrMatrix, DenseMatrix, DeviceVec, DoglegConfig,
    DoglegSolver, FiniteDiffScheme, ForcingStrategy, JfnkConfig, JfnkKrylovMethod, JfnkSolver,
    LevenbergMarquardtSolver, LmConfig, LocalSolverKind, NllsJacobian, NllsLinearSolver,
    NllsProblem, NonlinearSystem, Ordering, ParIlu0Preconditioner, Preconditioner, QpStatus,
    RectangularOperator, Result, RobustLoss, SchwarzConfig, SchwarzVariant, SparseCholesky,
    SparseLu, VbsrMatrix, eval_robust_loss_and_weights,
};

trait TestFloat: Float + CubeElement + num_traits::Float {
    fn from_f64(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn is_f64() -> bool;
}

impl TestFloat for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64_val(self) -> f64 {
        self as f64
    }
    fn is_f64() -> bool {
        false
    }
}

impl TestFloat for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64_val(self) -> f64 {
        self
    }
    fn is_f64() -> bool {
        true
    }
}

#[cfg(feature = "wgpu")]
fn shared_wgpu_client() -> ComputeClient<cubecl::wgpu::WgpuRuntime> {
    use std::sync::OnceLock;
    static CLIENT: OnceLock<ComputeClient<cubecl::wgpu::WgpuRuntime>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::default())
        })
        .clone()
}

fn vec_to_f64<R: Runtime, F: TestFloat>(client: &ComputeClient<R>, v: &DeviceVec<R, F>) -> Vec<f64> {
    v.to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn rel_l2_err(got: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0;
    let mut den = 0.0;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let d = g - e;
        num += d * d;
        den += e * e;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

// ============================================================================
// Pillar 1 Helpers: Extended Rosenbrock, Outlier Exponential Fit, Block-Schur BA
// ============================================================================

#[derive(Clone, Copy)]
enum RosenbrockJacKind {
    Dense,
    Sparse,
    Operator,
}

struct RosenbrockOp {
    x_host: Vec<f64>,
    n: usize,
}

impl<R: Runtime, F: TestFloat> RectangularOperator<R, F> for RosenbrockOp {
    fn nrows(&self) -> usize {
        self.n
    }
    fn ncols(&self) -> usize {
        self.n
    }
    fn apply(
        &self,
        client: &ComputeClient<R>,
        v: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let vh = vec_to_f64(client, v);
        let mut yh = vec![0.0_f64; self.n];
        for p in 0..(self.n / 2) {
            let i0 = 2 * p;
            let i1 = i0 + 1;
            let x0 = self.x_host[i0];
            yh[i0] = -20.0 * x0 * vh[i0] + 10.0 * vh[i1];
            yh[i1] = -vh[i0];
        }
        let yf: Vec<F> = yh.into_iter().map(F::from_f64).collect();
        let tmp = DeviceVec::from_slice(client, &yf);
        y.copy_from(client, &tmp)
    }
    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        u: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let uh = vec_to_f64(client, u);
        let mut yh = vec![0.0_f64; self.n];
        for p in 0..(self.n / 2) {
            let i0 = 2 * p;
            let i1 = i0 + 1;
            let x0 = self.x_host[i0];
            yh[i0] = -20.0 * x0 * uh[i0] - uh[i1];
            yh[i1] = 10.0 * uh[i0];
        }
        let yf: Vec<F> = yh.into_iter().map(F::from_f64).collect();
        let tmp = DeviceVec::from_slice(client, &yf);
        y.copy_from(client, &tmp)
    }
}

/// Extended Rosenbrock NLLS problem ($m = n = 2k$, global minimum at $x^* = (1, \dots, 1)$).
struct ExtendedRosenbrock {
    n: usize,
    jac_kind: RosenbrockJacKind,
}

impl<R: Runtime, F: TestFloat> NllsProblem<R, F> for ExtendedRosenbrock {
    fn num_residuals(&self) -> usize {
        self.n
    }
    fn num_params(&self) -> usize {
        self.n
    }
    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        r: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let xh = vec_to_f64(client, x);
        let mut rh = vec![0.0_f64; self.n];
        for p in 0..(self.n / 2) {
            let i0 = 2 * p;
            let i1 = i0 + 1;
            rh[i0] = 10.0 * (xh[i1] - xh[i0] * xh[i0]);
            rh[i1] = 1.0 - xh[i0];
        }
        let rf: Vec<F> = rh.into_iter().map(F::from_f64).collect();
        let tmp = DeviceVec::from_slice(client, &rf);
        r.copy_from(client, &tmp)
    }
    fn eval_jacobian(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
    ) -> Result<NllsJacobian<R, F>> {
        let xh = vec_to_f64(client, x);
        match self.jac_kind {
            RosenbrockJacKind::Dense => {
                // Column-major m x n
                let mut col_major = vec![F::from_f64(0.0); self.n * self.n];
                for p in 0..(self.n / 2) {
                    let i0 = 2 * p;
                    let i1 = i0 + 1;
                    let x0 = xh[i0];
                    col_major[i0 * self.n + i0] = F::from_f64(-20.0 * x0);
                    col_major[i1 * self.n + i0] = F::from_f64(10.0);
                    col_major[i0 * self.n + i1] = F::from_f64(-1.0);
                }
                let dm = DenseMatrix::from_col_major(client, self.n, self.n, &col_major)?;
                Ok(NllsJacobian::Dense(dm))
            }
            RosenbrockJacKind::Sparse => {
                let mut rp = Vec::with_capacity(self.n + 1);
                let mut ci = Vec::new();
                let mut vals = Vec::new();
                rp.push(0i32);
                for p in 0..(self.n / 2) {
                    let i0 = 2 * p;
                    let i1 = i0 + 1;
                    let x0 = xh[i0];
                    // Row i0: (-20*x0 at i0, 10 at i1)
                    ci.push(i0 as i32);
                    vals.push(F::from_f64(-20.0 * x0));
                    ci.push(i1 as i32);
                    vals.push(F::from_f64(10.0));
                    rp.push(ci.len() as i32);
                    // Row i1: (-1 at i0)
                    ci.push(i0 as i32);
                    vals.push(F::from_f64(-1.0));
                    rp.push(ci.len() as i32);
                }
                let csr = CsrMatrix::from_host(client, self.n, self.n, &rp, &ci, &vals)?;
                Ok(NllsJacobian::Sparse(csr))
            }
            RosenbrockJacKind::Operator => Ok(NllsJacobian::Operator(Box::new(RosenbrockOp {
                x_host: xh,
                n: self.n,
            }))),
        }
    }
}

/// Nonlinear exponential fit $y_i = a e^{b t_i}$ with gross outliers for testing robust losses.
struct ExponentialFitProblem {
    t: Vec<f64>,
    y: Vec<f64>,
}

impl<R: Runtime, F: TestFloat> NllsProblem<R, F> for ExponentialFitProblem {
    fn num_residuals(&self) -> usize {
        self.t.len()
    }
    fn num_params(&self) -> usize {
        2
    }
    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        r: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let xh = vec_to_f64(client, x);
        let (a, b) = (xh[0], xh[1]);
        let rf: Vec<F> = self
            .t
            .iter()
            .zip(self.y.iter())
            .map(|(&ti, &yi)| F::from_f64(a * (b * ti).exp() - yi))
            .collect();
        let tmp = DeviceVec::from_slice(client, &rf);
        r.copy_from(client, &tmp)
    }
    fn eval_jacobian(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
    ) -> Result<NllsJacobian<R, F>> {
        let xh = vec_to_f64(client, x);
        let (a, b) = (xh[0], xh[1]);
        let m = self.t.len();
        let mut col_major = vec![F::from_f64(0.0); m * 2];
        for (i, &ti) in self.t.iter().enumerate() {
            let e = (b * ti).exp();
            col_major[i] = F::from_f64(e);
            col_major[m + i] = F::from_f64(a * ti * e);
        }
        let dm = DenseMatrix::from_col_major(client, m, 2, &col_major)?;
        Ok(NllsJacobian::Dense(dm))
    }
}

/// Synthetic 2D Bundle Adjustment / Pose-Landmark `BlockSchurProblem`:
/// - `num_cams` cameras (each 2 DOF)
/// - `num_pts` landmarks (each 2 DOF)
/// - Nonlinear observations: `r_{ij}(c_i, p_j) = (p_j - c_i) + eps * (p_j - c_i)^2 - z_{ij}`
/// - Weak prior on camera poses to fix gauge freedom.
struct SyntheticBaProblem {
    num_cams: usize,
    num_pts: usize,
    eps: f64,
    obs: Vec<(usize, usize, [f64; 2])>,
    cam_prior: Vec<[f64; 2]>,
    prior_weight: f64,
}

impl SyntheticBaProblem {
    fn new(num_cams: usize, num_pts: usize) -> (Self, Vec<f64>, Vec<f64>) {
        let mut cam_true = Vec::with_capacity(num_cams);
        for i in 0..num_cams {
            let ang = 2.0 * std::f64::consts::PI * (i as f64) / (num_cams as f64);
            cam_true.push([2.0 * ang.cos(), 2.0 * ang.sin()]);
        }
        let mut pt_true = Vec::with_capacity(num_pts);
        for j in 0..num_pts {
            let ang = 2.0 * std::f64::consts::PI * (j as f64) / (num_pts as f64) + 0.3;
            let r = 0.8 + 0.4 * ((j % 3) as f64);
            pt_true.push([r * ang.cos(), r * ang.sin()]);
        }
        let eps = 0.05;
        let mut obs = Vec::new();
        for (i, cam) in cam_true.iter().enumerate() {
            // Each camera observes a cyclic window of 5 landmarks
            for k in 0..5 {
                let j = (i * 2 + k) % num_pts;
                let dx = pt_true[j][0] - cam[0];
                let dy = pt_true[j][1] - cam[1];
                let z = [dx + eps * dx * dx, dy + eps * dy * dy];
                obs.push((i, j, z));
            }
        }
        let mut x_true = Vec::with_capacity(2 * (num_cams + num_pts));
        for c in &cam_true {
            x_true.extend_from_slice(c);
        }
        for p in &pt_true {
            x_true.extend_from_slice(p);
        }
        // Perturbed initial guess
        let mut x_init = x_true.clone();
        for (idx, v) in x_init.iter_mut().enumerate() {
            let s = if idx % 2 == 0 { 0.15 } else { -0.12 };
            *v += s * (1.0 + 0.1 * ((idx % 5) as f64));
        }
        let prob = Self {
            num_cams,
            num_pts,
            eps,
            obs,
            cam_prior: cam_true,
            prior_weight: 0.5,
        };
        (prob, x_true, x_init)
    }
}

impl<R: Runtime, F: TestFloat> BlockSchurProblem<R, F> for SyntheticBaProblem {
    fn n_b(&self) -> usize {
        self.num_cams * 2
    }
    fn n_c(&self) -> usize {
        self.num_pts * 2
    }
    fn eval_cost(&mut self, client: &ComputeClient<R>, x: &DeviceVec<R, F>) -> Result<f64> {
        let xh = vec_to_f64(client, x);
        let nb = self.num_cams * 2;
        let mut cost = 0.0;
        for &(i, j, z) in &self.obs {
            let cx = xh[2 * i];
            let cy = xh[2 * i + 1];
            let px = xh[nb + 2 * j];
            let py = xh[nb + 2 * j + 1];
            let dx = px - cx;
            let dy = py - cy;
            let rx = dx + self.eps * dx * dx - z[0];
            let ry = dy + self.eps * dy * dy - z[1];
            cost += 0.5 * (rx * rx + ry * ry);
        }
        for i in 0..self.num_cams {
            let rx = self.prior_weight * (xh[2 * i] - self.cam_prior[i][0]);
            let ry = self.prior_weight * (xh[2 * i + 1] - self.cam_prior[i][1]);
            cost += 0.5 * (rx * rx + ry * ry);
        }
        Ok(cost)
    }
    fn eval_normal_equations(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
    ) -> Result<BlockSchurNormalEquations<R, F>> {
        let xh = vec_to_f64(client, x);
        let nb = self.num_cams * 2;
        let nc = self.num_pts * 2;

        // B is block-diagonal 2x2 per camera, C is block-diagonal 2x2 per landmark
        let mut b_blocks = vec![[0.0_f64; 4]; self.num_cams];
        let mut c_blocks = vec![[0.0_f64; 4]; self.num_pts];
        let mut g_b = vec![0.0_f64; nb];
        let mut g_c = vec![0.0_f64; nc];

        // E blocks keyed by (cam, pt)
        let mut e_rows: Vec<Vec<(usize, [f64; 4])>> = vec![Vec::new(); self.num_cams];

        for &(i, j, z) in &self.obs {
            let cx = xh[2 * i];
            let cy = xh[2 * i + 1];
            let px = xh[nb + 2 * j];
            let py = xh[nb + 2 * j + 1];
            let dx = px - cx;
            let dy = py - cy;
            let rx = dx + self.eps * dx * dx - z[0];
            let ry = dy + self.eps * dy * dy - z[1];

            let jx = 1.0 + 2.0 * self.eps * dx; // drx/dpx = +jx, drx/dcx = -jx
            let jy = 1.0 + 2.0 * self.eps * dy; // dry/dpy = +jy, dry/dcy = -jy

            b_blocks[i][0] += jx * jx;
            b_blocks[i][3] += jy * jy;
            c_blocks[j][0] += jx * jx;
            c_blocks[j][3] += jy * jy;

            g_b[2 * i] += -jx * rx;
            g_b[2 * i + 1] += -jy * ry;
            g_c[2 * j] += jx * rx;
            g_c[2 * j + 1] += jy * ry;

            // E_{ij} = J_c^T J_p = diag(-jx^2, -jy^2) (row-major 2x2)
            let blk = [-jx * jx, 0.0, 0.0, -jy * jy];
            if let Some(entry) = e_rows[i].iter_mut().find(|(col, _)| *col == j) {
                for (dst, &src) in entry.1.iter_mut().zip(blk.iter()) {
                    *dst += src;
                }
            } else {
                e_rows[i].push((j, blk));
            }
        }

        // Camera prior
        let pw2 = self.prior_weight * self.prior_weight;
        for i in 0..self.num_cams {
            b_blocks[i][0] += pw2;
            b_blocks[i][3] += pw2;
            g_b[2 * i] += pw2 * (xh[2 * i] - self.cam_prior[i][0]);
            g_b[2 * i + 1] += pw2 * (xh[2 * i + 1] - self.cam_prior[i][1]);
        }

        // Build B CSR (explicit diagonal)
        let mut brp = Vec::with_capacity(nb + 1);
        let mut bci = Vec::new();
        let mut bvals = Vec::new();
        let mut diag_b = Vec::with_capacity(nb);
        brp.push(0i32);
        for (i, &blk) in b_blocks.iter().enumerate() {
            let r0 = 2 * i;
            let r1 = r0 + 1;
            bci.push(r0 as i32);
            bvals.push(F::from_f64(blk[0]));
            bci.push(r1 as i32);
            bvals.push(F::from_f64(blk[1]));
            brp.push(bci.len() as i32);

            bci.push(r0 as i32);
            bvals.push(F::from_f64(blk[2]));
            bci.push(r1 as i32);
            bvals.push(F::from_f64(blk[3]));
            brp.push(bci.len() as i32);

            diag_b.push(F::from_f64(blk[0].max(1e-6)));
            diag_b.push(F::from_f64(blk[3].max(1e-6)));
        }
        let b_csr = CsrMatrix::from_host(client, nb, nb, &brp, &bci, &bvals)?;

        // Build E VbsrMatrix (2x2 blocks, sorted by block column)
        let row_block_sizes = vec![2usize; self.num_cams];
        let col_block_sizes = vec![2usize; self.num_pts];
        let mut block_row_ptr = Vec::with_capacity(self.num_cams + 1);
        let mut block_col_ind = Vec::new();
        let mut e_vals = Vec::new();
        block_row_ptr.push(0i32);
        for row_entries in &mut e_rows {
            row_entries.sort_by_key(|(c, _)| *c);
            for &(col, blk) in row_entries.iter() {
                block_col_ind.push(col as i32);
                for &v in &blk {
                    e_vals.push(F::from_f64(v));
                }
            }
            block_row_ptr.push(block_col_ind.len() as i32);
        }
        let e = VbsrMatrix::from_host(
            client,
            &row_block_sizes,
            &col_block_sizes,
            &block_row_ptr,
            &block_col_ind,
            &e_vals,
        )?;

        // Packed C diagonal blocks (2x2 row-major per landmark)
        let mut c_packed = Vec::with_capacity(self.num_pts * 4);
        let mut diag_c = Vec::with_capacity(nc);
        for blk in &c_blocks {
            for &v in blk {
                c_packed.push(F::from_f64(v));
            }
            diag_c.push(F::from_f64(blk[0].max(1e-6)));
            diag_c.push(F::from_f64(blk[3].max(1e-6)));
        }

        Ok(BlockSchurNormalEquations {
            b_csr,
            e,
            c_diag_blocks: DeviceVec::from_slice(client, &c_packed),
            g_b: DeviceVec::from_slice(
                client,
                &g_b.into_iter().map(F::from_f64).collect::<Vec<F>>(),
            ),
            g_c: DeviceVec::from_slice(
                client,
                &g_c.into_iter().map(F::from_f64).collect::<Vec<F>>(),
            ),
            diag_b: DeviceVec::from_slice(client, &diag_b),
            diag_c: DeviceVec::from_slice(client, &diag_c),
            c_block_dims: vec![2usize; self.num_pts],
        })
    }
}

// ============================================================================
// Pillar 2 Helpers: 2D Nonlinear Bratu PDE & Lagging SparseLu Preconditioner
// ============================================================================

/// 2D 5-point Dirichlet Laplacian CSR on `nx x ny` grid (with `h = 1 / (nx + 1)` scaling).
fn laplacian_2d_host(nx: usize, ny: usize) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let h = 1.0 / ((nx + 1) as f64);
    let inv_h2 = 1.0 / (h * h);
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let row = iy * nx + ix;
            if iy > 0 {
                ci.push((row - nx) as i32);
                vals.push(-inv_h2);
            }
            if ix > 0 {
                ci.push((row - 1) as i32);
                vals.push(-inv_h2);
            }
            ci.push(row as i32);
            vals.push(4.0 * inv_h2);
            if ix + 1 < nx {
                ci.push((row + 1) as i32);
                vals.push(-inv_h2);
            }
            if iy + 1 < ny {
                ci.push((row + nx) as i32);
                vals.push(-inv_h2);
            }
            rp.push(ci.len() as i32);
        }
    }
    (rp, ci, vals)
}

/// 2D Nonlinear Bratu PDE: $F(u) = A u - \lambda e^u - f = 0$ with known manufactured solution
/// $u^*(x, y) = \sin(\pi x)\sin(\pi y)$ on an `nx x ny` interior grid.
struct Bratu2dSystem<R: Runtime, F: TestFloat> {
    nx: usize,
    ny: usize,
    lambda: f64,
    rp: Vec<i32>,
    ci: Vec<i32>,
    a_vals: Vec<f64>,
    rhs_f: Vec<f64>,
    u_true: Vec<f64>,
    use_analytic_jvp: bool,
    /// Optional lagging `SparseLu` updated via `update_preconditioner` hook.
    lagging_lu: Option<Rc<RefCell<SparseLu<R, F>>>>,
    precond_refreshes: usize,
}

impl<R: Runtime, F: TestFloat> Bratu2dSystem<R, F> {
    fn new(nx: usize, ny: usize, lambda: f64) -> Self {
        let (rp, ci, a_vals) = laplacian_2d_host(nx, ny);
        let n = nx * ny;
        let h = 1.0 / ((nx + 1) as f64);
        let mut u_true = vec![0.0_f64; n];
        for iy in 0..ny {
            let y = ((iy + 1) as f64) * h;
            for ix in 0..nx {
                let x = ((ix + 1) as f64) * h;
                u_true[iy * nx + ix] = (std::f64::consts::PI * x).sin()
                    * (std::f64::consts::PI * y).sin();
            }
        }
        // Compute f = A u_true - lambda * exp(u_true)
        let mut rhs_f = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum = 0.0;
            for k in (rp[i] as usize)..(rp[i + 1] as usize) {
                sum += a_vals[k] * u_true[ci[k] as usize];
            }
            rhs_f[i] = sum - lambda * u_true[i].exp();
        }
        Self {
            nx,
            ny,
            lambda,
            rp,
            ci,
            a_vals,
            rhs_f,
            u_true,
            use_analytic_jvp: false,
            lagging_lu: None,
            precond_refreshes: 0,
        }
    }

    fn build_jacobian_csr(
        &self,
        client: &ComputeClient<R>,
        u_host: &[f64],
    ) -> Result<CsrMatrix<R, F>> {
        let n = self.nx * self.ny;
        let mut vals = Vec::with_capacity(self.a_vals.len());
        for (i, &ui) in u_host.iter().enumerate().take(n) {
            for k in (self.rp[i] as usize)..(self.rp[i + 1] as usize) {
                let col = self.ci[k] as usize;
                let mut v = self.a_vals[k];
                if col == i {
                    v -= self.lambda * ui.exp();
                }
                vals.push(F::from_f64(v));
            }
        }
        CsrMatrix::from_host(client, n, n, &self.rp, &self.ci, &vals)
    }
}

impl<R: Runtime, F: TestFloat> NonlinearSystem<R, F> for Bratu2dSystem<R, F> {
    fn dim(&self) -> usize {
        self.nx * self.ny
    }
    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        f_out: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let n = self.dim();
        let xh = vec_to_f64(client, x);
        let mut fh = vec![F::from_f64(0.0); n];
        for i in 0..n {
            let mut sum = 0.0;
            for k in (self.rp[i] as usize)..(self.rp[i + 1] as usize) {
                sum += self.a_vals[k] * xh[self.ci[k] as usize];
            }
            fh[i] = F::from_f64(sum - self.lambda * xh[i].clamp(-20.0, 20.0).exp() - self.rhs_f[i]);
        }
        let tmp = DeviceVec::from_slice(client, &fh);
        f_out.copy_from(client, &tmp)
    }
    fn eval_jvp(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        v: &DeviceVec<R, F>,
        jv_out: &mut DeviceVec<R, F>,
    ) -> Result<bool> {
        if !self.use_analytic_jvp {
            return Ok(false);
        }
        let n = self.dim();
        let xh = vec_to_f64(client, x);
        let vh = vec_to_f64(client, v);
        let mut out = vec![F::from_f64(0.0); n];
        for i in 0..n {
            let mut sum = 0.0;
            for k in (self.rp[i] as usize)..(self.rp[i + 1] as usize) {
                sum += self.a_vals[k] * vh[self.ci[k] as usize];
            }
            out[i] = F::from_f64(sum - self.lambda * xh[i].clamp(-20.0, 20.0).exp() * vh[i]);
        }
        let tmp = DeviceVec::from_slice(client, &out);
        jv_out.copy_from(client, &tmp)?;
        Ok(true)
    }
    fn update_preconditioner(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        _f: &DeviceVec<R, F>,
        _iter: usize,
    ) -> Result<()> {
        self.precond_refreshes += 1;
        if let Some(lu_rc) = &self.lagging_lu {
            let xh = vec_to_f64(client, x);
            let j_csr = self.build_jacobian_csr(client, &xh)?;
            lu_rc.borrow_mut().factorize(client, &j_csr)?;
        }
        Ok(())
    }
}

/// Thin `Preconditioner` adapter around a lagging `Rc<RefCell<SparseLu>>`.
struct LaggingSparseLuPrecond<R: Runtime, F: TestFloat> {
    lu: Rc<RefCell<SparseLu<R, F>>>,
}

impl<R: Runtime, F: TestFloat> Preconditioner<R, F> for LaggingSparseLuPrecond<R, F> {
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.lu.borrow_mut().solve(client, r, z)
    }
}

// ============================================================================
// Pillar 1 Test Suite: NLLS (LM, Dogleg, Robust Losses, Block-Schur)
// ============================================================================

fn check_pillar1_nlls<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-6 } else { 5e-3 };
    let grad_tol = if F::is_f64() { 1e-9 } else { 1e-4 };
    let step_tol = if F::is_f64() { 1e-9 } else { 1e-5 };

    // 1. Direct verification of eval_robust_loss_and_weights for all 6 losses (block_size = 2)
    let r_host = [
        F::from_f64(0.3),
        F::from_f64(0.4), // s = 0.25
        F::from_f64(3.0),
        F::from_f64(4.0), // s = 25.0 (outlier)
    ];
    let r_dev = DeviceVec::from_slice(client, &r_host);
    let mut sqrt_w = DeviceVec::<R, F>::zeros(client, 4);

    let loss_cases: &[(RobustLoss, f64)] = &[
        (RobustLoss::Trivial, 0.5 * (0.25 + 25.0)),
        (RobustLoss::Huber(1.0), 0.5 * (0.25 + (2.0 * 5.0 - 1.0))),
        (RobustLoss::Cauchy(1.0), 0.5 * ((1.25_f64).ln() + (26.0_f64).ln())),
        (
            RobustLoss::SoftL1(1.0),
            0.5 * (2.0 * (1.25_f64.sqrt() - 1.0) + 2.0 * (26.0_f64.sqrt() - 1.0)),
        ),
        (
            RobustLoss::Arctan(1.0),
            0.5 * (0.25_f64.atan() + 25.0_f64.atan()),
        ),
        (
            RobustLoss::Tukey(2.0),
            // d^2 = 4: block 0 s=0.25 <= 4 -> (4/3)*(1 - (1 - 0.25/4)^3); block 1 s=25 > 4 -> 4/3
            0.5 * ((4.0 / 3.0) * (1.0 - (1.0 - 0.25 / 4.0_f64).powi(3)) + 4.0 / 3.0),
        ),
    ];
    for &(loss, expected_cost) in loss_cases {
        let got_cost =
            eval_robust_loss_and_weights(client, &r_dev, 2, loss, &mut sqrt_w).unwrap();
        let w_h = vec_to_f64(client, &sqrt_w);
        assert!(
            (got_cost - expected_cost).abs() < if F::is_f64() { 1e-10 } else { 1e-4 },
            "loss {loss:?}: got_cost={got_cost}, expected={expected_cost}"
        );
        // Same weight within each block
        assert!((w_h[0] - w_h[1]).abs() < 1e-5);
        assert!((w_h[2] - w_h[3]).abs() < 1e-5);
        if matches!(loss, RobustLoss::Tukey(_)) {
            assert!(w_h[2].abs() < 1e-6, "Tukey outlier weight must be 0");
        } else if !matches!(loss, RobustLoss::Trivial) {
            assert!(w_h[2] < w_h[0], "Robust loss {loss:?} must downweight outlier");
        }
    }

    // 2. Extended Rosenbrock across ALL 6 linear backends in LevenbergMarquardtSolver
    let n_ros = 8;
    let x0_ros: Vec<F> = (0..n_ros)
        .map(|i| F::from_f64(if i % 2 == 0 { -1.2 } else { 1.0 }))
        .collect();
    let x_expected_ros = vec![1.0_f64; n_ros];

    let lm_backends = [
        (RosenbrockJacKind::Dense, NllsLinearSolver::DenseCholesky),
        (RosenbrockJacKind::Dense, NllsLinearSolver::DenseQr),
        (RosenbrockJacKind::Sparse, NllsLinearSolver::SparseCholesky),
        (RosenbrockJacKind::Sparse, NllsLinearSolver::SparseQr),
        (RosenbrockJacKind::Operator, NllsLinearSolver::Lsqr),
        (RosenbrockJacKind::Operator, NllsLinearSolver::Lsmr),
    ];
    for (jkind, lsolver) in lm_backends {
        let mut prob = ExtendedRosenbrock {
            n: n_ros,
            jac_kind: jkind,
        };
        let mut x = DeviceVec::from_slice(client, &x0_ros);
        let solver = LevenbergMarquardtSolver::new(LmConfig {
            max_iters: 80,
            grad_tol,
            step_tol,
            cost_tol: if F::is_f64() { 1e-12 } else { 1e-7 },
            linear_solver: lsolver,
            linear_rtol: if F::is_f64() { 1e-9 } else { 1e-5 },
            ..LmConfig::default()
        });
        let rep = solver.solve(client, &mut prob, &mut x).unwrap();
        assert!(
            rep.converged,
            "LM ({lsolver:?}) failed to converge: {rep:?}"
        );
        let xh = vec_to_f64(client, &x);
        let err = max_abs_diff(&xh, &x_expected_ros);
        assert!(
            err < tol,
            "LM ({lsolver:?}) max err={err} > {tol} (final_cost={})",
            rep.final_cost
        );
    }

    // 3. Trust-Region DoglegSolver across DenseCholesky, SparseCholesky, Lsmr
    let dogleg_backends = [
        (RosenbrockJacKind::Dense, NllsLinearSolver::DenseCholesky),
        (RosenbrockJacKind::Sparse, NllsLinearSolver::SparseCholesky),
        (RosenbrockJacKind::Operator, NllsLinearSolver::Lsmr),
    ];
    for (jkind, lsolver) in dogleg_backends {
        let mut prob = ExtendedRosenbrock {
            n: n_ros,
            jac_kind: jkind,
        };
        let mut x = DeviceVec::from_slice(client, &x0_ros);
        let solver = DoglegSolver::new(DoglegConfig {
            max_iters: 100,
            grad_tol,
            step_tol,
            cost_tol: if F::is_f64() { 1e-12 } else { 1e-7 },
            initial_radius: 1.0,
            linear_solver: lsolver,
            linear_rtol: if F::is_f64() { 1e-9 } else { 1e-5 },
            ..DoglegConfig::default()
        });
        let rep = solver.solve(client, &mut prob, &mut x).unwrap();
        assert!(
            rep.converged,
            "Dogleg ({lsolver:?}) failed to converge: {rep:?}"
        );
        let xh = vec_to_f64(client, &x);
        let err = max_abs_diff(&xh, &x_expected_ros);
        assert!(err < tol, "Dogleg ({lsolver:?}) max err={err} > {tol}");
        // Verify Dogleg computes at most 1 linear solve per outer iteration (except tiny reg fallback)
        assert!(
            rep.linear_solves <= rep.iterations + 5,
            "Dogleg should avoid extra linear solves on radius shrinks: solves={} iters={}",
            rep.linear_solves,
            rep.iterations
        );
    }

    // 4. Outlier robustness test: exponential curve y = 2.0 * exp(0.5 * t) with 15% gross outliers
    let m_pts = 40;
    let (a_true, b_true) = (2.0_f64, 0.5_f64);
    let mut t_vec = Vec::with_capacity(m_pts);
    let mut y_vec = Vec::with_capacity(m_pts);
    for i in 0..m_pts {
        let ti = (i as f64) / ((m_pts - 1) as f64) * 2.0;
        let mut yi = a_true * (b_true * ti).exp();
        if i % 7 == 3 {
            yi += 50.0; // Gross outlier!
        }
        t_vec.push(ti);
        y_vec.push(yi);
    }

    // Trivial loss should be badly corrupted by the +50 outliers
    let mut prob_triv = ExponentialFitProblem {
        t: t_vec.clone(),
        y: y_vec.clone(),
    };
    let mut x_triv = DeviceVec::from_slice(client, &[F::from_f64(1.5), F::from_f64(0.3)]);
    let lm_triv = LevenbergMarquardtSolver::new(LmConfig {
        loss: RobustLoss::Trivial,
        ..LmConfig::default()
    });
    let _ = lm_triv.solve(client, &mut prob_triv, &mut x_triv).unwrap();
    let xh_triv = vec_to_f64(client, &x_triv);
    let err_triv = (xh_triv[0] - a_true).abs().max((xh_triv[1] - b_true).abs());
    assert!(
        err_triv > 0.5,
        "Expected Trivial loss to be corrupted by outliers, got {xh_triv:?}"
    );

    // Every robust loss should resist the outliers and recover (2.0, 0.5) accurately
    let robust_losses = [
        (RobustLoss::Huber(0.5), 0.15),
        (RobustLoss::Cauchy(0.5), 0.05),
        (RobustLoss::SoftL1(0.5), 0.15),
        (RobustLoss::Arctan(0.5), 0.05),
        (RobustLoss::Tukey(1.5), 0.02),
    ];
    for (loss, max_param_err) in robust_losses {
        let mut prob = ExponentialFitProblem {
            t: t_vec.clone(),
            y: y_vec.clone(),
        };
        let mut x = DeviceVec::from_slice(client, &[F::from_f64(1.7), F::from_f64(0.4)]);
        let solver = LevenbergMarquardtSolver::new(LmConfig {
            max_iters: 100,
            grad_tol: if F::is_f64() { 1e-8 } else { 1e-4 },
            step_tol: if F::is_f64() { 1e-8 } else { 1e-4 },
            cost_tol: if F::is_f64() { 1e-10 } else { 1e-6 },
            loss,
            ..LmConfig::default()
        });
        let rep = solver.solve(client, &mut prob, &mut x).unwrap();
        let xh = vec_to_f64(client, &x);
        let err = (xh[0] - a_true).abs().max((xh[1] - b_true).abs());
        assert!(
            err < max_param_err,
            "RobustLoss::{loss:?} failed outlier rejection: got {xh:?}, err={err} >= {max_param_err} (rep={rep:?})"
        );
    }

    // 5. Bundle Adjustment BlockSchurProblem across DenseSchur, SparseSchur, IterativeSchur
    let (ba_template, x_ba_true, x_ba_init) = SyntheticBaProblem::new(6, 12);
    let x_ba_init_f: Vec<F> = x_ba_init.iter().map(|&v| F::from_f64(v)).collect();

    for method in [
        BlockSchurMethod::DenseSchur,
        BlockSchurMethod::SparseSchur,
        BlockSchurMethod::IterativeSchur,
    ] {
        let mut ba = SyntheticBaProblem {
            num_cams: ba_template.num_cams,
            num_pts: ba_template.num_pts,
            eps: ba_template.eps,
            obs: ba_template.obs.clone(),
            cam_prior: ba_template.cam_prior.clone(),
            prior_weight: ba_template.prior_weight,
        };
        let mut x = DeviceVec::from_slice(client, &x_ba_init_f);
        let solver = LevenbergMarquardtSolver::new(LmConfig {
            max_iters: 50,
            grad_tol: if F::is_f64() { 1e-8 } else { 1e-3 },
            step_tol: if F::is_f64() { 1e-8 } else { 1e-4 },
            cost_tol: if F::is_f64() { 1e-12 } else { 1e-7 },
            linear_rtol: if F::is_f64() { 1e-8 } else { 1e-4 },
            linear_max_iters: 200,
            ..LmConfig::default()
        });
        let rep = solver.solve_block_schur(client, &mut ba, &mut x, method).unwrap();
        assert!(
            rep.converged,
            "BlockSchur ({method:?}) failed to converge: {rep:?}"
        );
        let xh = vec_to_f64(client, &x);
        let err = max_abs_diff(&xh, &x_ba_true);
        let ba_tol = if F::is_f64() { 1e-5 } else { 5e-3 };
        assert!(
            err < ba_tol,
            "BlockSchur ({method:?}) err={err} >= {ba_tol} (final_cost={})",
            rep.final_cost
        );
    }
}

// ============================================================================
// Pillar 2 Test Suite: JFNK & Anderson Acceleration
// ============================================================================

fn check_pillar2_nonlinear<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let nx = 10;
    let ny = 10;
    let n = nx * ny;
    let lambda = 1.5;
    let sol_tol = if F::is_f64() { 1e-6 } else { 5e-3 };
    let atol = if F::is_f64() { 1e-9 } else { 1e-4 };
    let rtol = if F::is_f64() { 1e-8 } else { 1e-4 };

    // 1. Unpreconditioned JFNK (Choice2, Forward FD, GMRES)
    let mut sys = Bratu2dSystem::<R, F>::new(nx, ny, lambda);
    let mut u = DeviceVec::<R, F>::zeros(client, n);
    let cfg_unprec = JfnkConfig {
        max_iters: 30,
        atol,
        rtol,
        forcing: ForcingStrategy::default(),
        krylov: JfnkKrylovMethod::Gmres { restart: 30 },
        max_krylov_iters: 250,
        fd_scheme: FiniteDiffScheme::Forward,
        ..JfnkConfig::default()
    };
    let rep_unprec = JfnkSolver::solve_unpreconditioned(client, &mut sys, &mut u, &cfg_unprec).unwrap();
    assert!(rep_unprec.converged, "Unpreconditioned JFNK failed: {rep_unprec:?}");
    let err_unprec = rel_l2_err(&vec_to_f64(client, &u), &sys.u_true);
    assert!(err_unprec < sol_tol, "Unpreconditioned JFNK err={err_unprec}");

    // 2. Choice1 + Central FD + FGMRES + AMG Preconditioner (should use far fewer Krylov iters)
    let mut sys_amg = Bratu2dSystem::<R, F>::new(nx, ny, lambda);
    let j0_csr = sys_amg.build_jacobian_csr(client, &vec![0.0; n]).unwrap();
    let amg = AmgPreconditioner::from_csr(client, &j0_csr).unwrap();
    let mut u_amg = DeviceVec::<R, F>::zeros(client, n);
    let cfg_amg = JfnkConfig {
        max_iters: 30,
        atol,
        rtol,
        forcing: ForcingStrategy::Choice1 {
            eta_max: 0.9,
            eta_0: 0.5,
        },
        krylov: JfnkKrylovMethod::Fgmres { restart: 25 },
        max_krylov_iters: 100,
        fd_scheme: FiniteDiffScheme::Central,
        ..JfnkConfig::default()
    };
    let rep_amg = JfnkSolver::solve(client, &mut sys_amg, &amg, &mut u_amg, &cfg_amg).unwrap();
    assert!(rep_amg.converged, "AMG-preconditioned JFNK failed: {rep_amg:?}");
    assert!(
        rel_l2_err(&vec_to_f64(client, &u_amg), &sys_amg.u_true) < sol_tol,
        "AMG JFNK accuracy failed"
    );
    assert!(
        rep_amg.linear_iters < rep_unprec.linear_iters,
        "AMG should reduce JFNK linear iters: amg={} vs unprec={}",
        rep_amg.linear_iters,
        rep_unprec.linear_iters
    );

    // 3. ParILU(0) Preconditioner + BiCGSTAB + Analytic JVP override
    let mut sys_ilu = Bratu2dSystem::<R, F>::new(nx, ny, lambda);
    sys_ilu.use_analytic_jvp = true;
    let par_ilu = ParIlu0Preconditioner::from_csr(client, &j0_csr).unwrap();
    let mut u_ilu = DeviceVec::<R, F>::zeros(client, n);
    let cfg_ilu = JfnkConfig {
        max_iters: 30,
        atol,
        rtol,
        forcing: ForcingStrategy::Fixed(1e-3),
        krylov: JfnkKrylovMethod::BiCgStab,
        max_krylov_iters: 150,
        ..JfnkConfig::default()
    };
    let rep_ilu = JfnkSolver::solve(client, &mut sys_ilu, &par_ilu, &mut u_ilu, &cfg_ilu).unwrap();
    assert!(rep_ilu.converged, "ParILU0+BiCGSTAB JFNK failed: {rep_ilu:?}");
    assert!(rel_l2_err(&vec_to_f64(client, &u_ilu), &sys_ilu.u_true) < sol_tol);

    // 4. Additive Schwarz (2-level RAS) Preconditioner
    let mut sys_ras = Bratu2dSystem::<R, F>::new(nx, ny, lambda);
    let ras = AdditiveSchwarzPreconditioner::build(
        client,
        &j0_csr,
        SchwarzConfig {
            num_subdomains: 4,
            overlap: 1,
            variant: SchwarzVariant::Restricted,
            local_solver: LocalSolverKind::Auto,
            coarse_space: CoarseSpaceKind::Nicolaides,
            coarse_modes_per_subdomain: 1,
            multiplicative_coarse: false,
            use_gpu_batched: true,
        },
    )
    .unwrap();
    let mut u_ras = DeviceVec::<R, F>::zeros(client, n);
    let rep_ras = JfnkSolver::solve(client, &mut sys_ras, &ras, &mut u_ras, &cfg_unprec).unwrap();
    assert!(rep_ras.converged, "RAS-preconditioned JFNK failed: {rep_ras:?}");
    assert!(rel_l2_err(&vec_to_f64(client, &u_ras), &sys_ras.u_true) < sol_tol);

    // 5. Lagging SparseLu Preconditioner refreshed via update_preconditioner hook
    let mut sys_lu = Bratu2dSystem::<R, F>::new(nx, ny, lambda);
    let mut lu = SparseLu::analyze_csr(client, &j0_csr, Ordering::Amd).unwrap();
    lu.factorize(client, &j0_csr).unwrap();
    let lu_rc = Rc::new(RefCell::new(lu));
    sys_lu.lagging_lu = Some(Rc::clone(&lu_rc));
    let lu_prec = LaggingSparseLuPrecond { lu: lu_rc };
    let mut u_lu = DeviceVec::<R, F>::zeros(client, n);
    let cfg_lu = JfnkConfig {
        max_iters: 20,
        atol,
        rtol,
        precond_refresh_interval: 2,
        krylov: JfnkKrylovMethod::Gmres { restart: 15 },
        max_krylov_iters: 40,
        ..JfnkConfig::default()
    };
    let rep_lu = JfnkSolver::solve(client, &mut sys_lu, &lu_prec, &mut u_lu, &cfg_lu).unwrap();
    assert!(rep_lu.converged, "Lagging SparseLu JFNK failed: {rep_lu:?}");
    assert!(sys_lu.precond_refreshes >= 1, "Expected update_preconditioner hook to fire");
    assert!(rel_l2_err(&vec_to_f64(client, &u_lu), &sys_lu.u_true) < sol_tol);

    // 6. GPU Anderson Acceleration on fixed-point Bratu map: u = g(u) = A^{-1}(lambda * exp(u) + f)
    // Use lambda = 4.0 (stronger nonlinearity where Picard is slow and AA shines!)
    let bratu_fp = Bratu2dSystem::<R, F>::new(nx, ny, 4.0);
    let a_vals_f: Vec<F> = bratu_fp.a_vals.iter().map(|&v| F::from_f64(v)).collect();
    let a_csr = CsrMatrix::from_host(client, n, n, &bratu_fp.rp, &bratu_fp.ci, &a_vals_f).unwrap();
    let mut a_chol = SparseCholesky::analyze_csr(client, &a_csr, Ordering::Amd).unwrap();
    a_chol.factorize(client, &a_csr).unwrap();

    let mut eval_g = |cl: &ComputeClient<R>, x: &DeviceVec<R, F>, g_out: &mut DeviceVec<R, F>| -> Result<()> {
        let xh = vec_to_f64(cl, x);
        let rhs_f: Vec<F> = (0..n)
            .map(|i| F::from_f64(bratu_fp.lambda * xh[i].clamp(-20.0, 20.0).exp() + bratu_fp.rhs_f[i]))
            .collect();
        let rhs_dev = DeviceVec::from_slice(cl, &rhs_f);
        a_chol.solve(cl, &rhs_dev, g_out)
    };

    // Pure Picard (history = 0, beta = 0.5)
    let mut picard = AndersonAccelerator::<R, F>::new(
        client,
        n,
        AndersonConfig {
            history: 0,
            beta: 0.5,
            max_iters: 200,
            atol,
            rtol,
            ..AndersonConfig::default()
        },
    )
    .unwrap();
    let mut u_picard = DeviceVec::<R, F>::zeros(client, n);
    let rep_pic = picard.solve(client, &mut eval_g, &mut u_picard).unwrap();
    assert!(rep_pic.converged, "Picard baseline failed: {rep_pic:?}");

    // Anderson AA(8)
    let mut aa = AndersonAccelerator::<R, F>::new(
        client,
        n,
        AndersonConfig {
            history: 8,
            beta: 1.0,
            reg: if F::is_f64() { 1e-12 } else { 1e-7 },
            max_iters: 100,
            atol,
            rtol,
            restart_interval: Some(25),
            ..AndersonConfig::default()
        },
    )
    .unwrap();
    let mut u_aa = DeviceVec::<R, F>::zeros(client, n);
    let rep_aa = aa.solve(client, &mut eval_g, &mut u_aa).unwrap();
    assert!(rep_aa.converged, "Anderson AA(8) failed: {rep_aa:?}");
    assert!(
        rel_l2_err(&vec_to_f64(client, &u_aa), &bratu_fp.u_true) < sol_tol,
        "Anderson solution mismatch"
    );
    assert!(
        rep_aa.iterations < rep_pic.iterations,
        "Anderson AA(8) should converge faster than Picard: aa={} vs picard={}",
        rep_aa.iterations,
        rep_pic.iterations
    );

    // Test incremental .step() & .reset()
    aa.reset();
    assert_eq!(aa.depth(), 0);
    let mut x_inc = DeviceVec::<R, F>::zeros(client, n);
    let mut g_inc = DeviceVec::<R, F>::zeros(client, n);
    let mut x_next = DeviceVec::<R, F>::zeros(client, n);
    let mut last_res = f64::INFINITY;
    for _ in 0..30 {
        eval_g(client, &x_inc, &mut g_inc).unwrap();
        last_res = aa.step(client, &x_inc, &g_inc, &mut x_next).unwrap();
        x_inc.copy_from(client, &x_next).unwrap();
        if last_res <= atol {
            break;
        }
    }
    assert!(
        last_res < if F::is_f64() { 1e-6 } else { 1e-3 },
        "Incremental AA.step() did not converge: last_res={last_res}"
    );
}

// ============================================================================
// Pillar 3 Test Suite: GPU ADMM QP Solver (OSQP-Style)
// ============================================================================

fn check_pillar3_admm_qp<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let sol_tol = if F::is_f64() { 1e-4 } else { 3e-3 };

    // 1. Classic OSQP benchmark problem:
    // min 0.5 * x^T [[4, 1], [1, 2]] x + [1, 1]^T x
    // s.t. x1 + x2 = 1, 0 <= x1 <= 0.7, 0 <= x2 <= 0.7
    // Exact optimum: x* = (0.3, 0.7), obj* = 1.88
    let p_csr = CsrMatrix::from_host(
        client,
        2,
        2,
        &[0, 2, 4],
        &[0, 1, 0, 1],
        &[
            F::from_f64(4.0),
            F::from_f64(1.0),
            F::from_f64(1.0),
            F::from_f64(2.0),
        ],
    )
    .unwrap();
    let a_csr = CsrMatrix::from_host(
        client,
        3,
        2,
        &[0, 2, 3, 4],
        &[0, 1, 0, 1],
        &[
            F::from_f64(1.0),
            F::from_f64(1.0),
            F::from_f64(1.0),
            F::from_f64(1.0),
        ],
    )
    .unwrap();
    let q_dev = DeviceVec::from_slice(client, &[F::from_f64(1.0), F::from_f64(1.0)]);
    let l_dev = DeviceVec::from_slice(
        client,
        &[F::from_f64(1.0), F::from_f64(0.0), F::from_f64(0.0)],
    );
    let u_dev = DeviceVec::from_slice(
        client,
        &[F::from_f64(1.0), F::from_f64(0.7), F::from_f64(0.7)],
    );

    let cfg_small = AdmmQpConfig {
        eps_abs: if F::is_f64() { 1e-7 } else { 1e-4 },
        eps_rel: if F::is_f64() { 1e-7 } else { 1e-4 },
        polish: F::is_f64(),
        ..AdmmQpConfig::default()
    };
    let mut qp = AdmmQpSolver::setup(client, &p_csr, &q_dev, &a_csr, &l_dev, &u_dev, cfg_small).unwrap();
    let sol = qp.solve(client).unwrap();
    assert_eq!(sol.report.status, QpStatus::Solved, "Small QP report: {:?}", sol.report);
    let xh = vec_to_f64(client, &sol.x);
    assert!(
        max_abs_diff(&xh, &[0.3, 0.7]) < sol_tol,
        "Small QP x={xh:?}, expected [0.3, 0.7]"
    );
    assert!(
        (sol.report.obj_val - 1.88).abs() < sol_tol,
        "Small QP obj={}, expected 1.88",
        sol.report.obj_val
    );
    if F::is_f64() {
        assert!(sol.report.polished, "Expected active-set KKT polish to succeed in f64");
        assert!(
            sol.report.prim_res < 1e-9 && sol.report.dual_res < 1e-9,
            "Polished KKT residuals not machine-tight: prim={} dual={}",
            sol.report.prim_res,
            sol.report.dual_res
        );
    }

    // 2. Sparse 2D Poisson optimal-control QP (N = 12x12 = 144, box constraints + polishing +
    //    warm-start + zero-refactorization update_q / update_bounds)
    let nx = 12;
    let ny = 12;
    let n = nx * ny;
    let (p_rp, p_ci, p_v_raw) = laplacian_2d_host(nx, ny);
    // Scale P down by h^2 so eigenvalues are O(1) and add 0.1*I
    let h = 1.0 / ((nx + 1) as f64);
    let h2 = h * h;
    let mut p_vals = Vec::with_capacity(p_v_raw.len());
    for i in 0..n {
        for k in (p_rp[i] as usize)..(p_rp[i + 1] as usize) {
            let mut v = p_v_raw[k] * h2;
            if p_ci[k] as usize == i {
                v += 0.1;
            }
            p_vals.push(F::from_f64(v));
        }
    }
    let p_2d = CsrMatrix::from_host(client, n, n, &p_rp, &p_ci, &p_vals).unwrap();
    // Constraint matrix A = I_n (box constraints l <= x <= u)
    let a_rp: Vec<i32> = (0..=n).map(|i| i as i32).collect();
    let a_ci: Vec<i32> = (0..n).map(|i| i as i32).collect();
    let a_vals: Vec<F> = vec![F::from_f64(1.0); n];
    let a_2d = CsrMatrix::from_host(client, n, n, &a_rp, &a_ci, &a_vals).unwrap();

    let q_2d_h: Vec<F> = (0..n)
        .map(|i| F::from_f64(-((i as f64) / (n as f64) * 6.0 - 3.0)))
        .collect();
    let l_2d_h: Vec<F> = vec![F::from_f64(-0.5); n];
    let u_2d_h: Vec<F> = vec![F::from_f64(0.5); n];
    let q_2d = DeviceVec::from_slice(client, &q_2d_h);
    let l_2d = DeviceVec::from_slice(client, &l_2d_h);
    let u_2d = DeviceVec::from_slice(client, &u_2d_h);

    let cfg_2d = AdmmQpConfig {
        max_iters: 3000,
        eps_abs: if F::is_f64() { 1e-6 } else { 1e-4 },
        eps_rel: if F::is_f64() { 1e-6 } else { 1e-4 },
        check_interval: 10,
        polish: F::is_f64(),
        ..AdmmQpConfig::default()
    };
    let mut qp_2d = AdmmQpSolver::setup(client, &p_2d, &q_2d, &a_2d, &l_2d, &u_2d, cfg_2d).unwrap();
    let sol_cold = qp_2d.solve(client).unwrap();
    assert_eq!(
        sol_cold.report.status,
        QpStatus::Solved,
        "2D QP cold solve failed: {:?}",
        sol_cold.report
    );
    let x_cold_h = vec_to_f64(client, &sol_cold.x);
    for &xi in &x_cold_h {
        assert!(
            (-0.5 - 1e-3..=0.5 + 1e-3).contains(&xi),
            "Box constraint violated: {xi}"
        );
    }
    if F::is_f64() {
        assert!(sol_cold.report.polished, "Expected 2D QP polish to succeed");
        assert!(
            sol_cold.report.prim_res < 1e-9 && sol_cold.report.dual_res < 1e-9,
            "2D QP polished residuals too large: {:?}",
            sol_cold.report
        );
    }

    // Zero-refactorization parametric MPC update (small perturbation in q and u) + warm_start
    let q_2d_new_h: Vec<F> = (0..n)
        .map(|i| F::from_f64(-((i as f64) / (n as f64) * 6.0 - 3.0) + 0.01))
        .collect();
    let u_2d_new_h: Vec<F> = vec![F::from_f64(0.505); n];
    let q_2d_new = DeviceVec::from_slice(client, &q_2d_new_h);
    let u_2d_new = DeviceVec::from_slice(client, &u_2d_new_h);

    qp_2d.update_q(client, &q_2d_new).unwrap();
    qp_2d.update_bounds(client, &l_2d, &u_2d_new).unwrap();
    qp_2d.warm_start(client, Some(&sol_cold.x), Some(&sol_cold.y)).unwrap();
    let sol_warm = qp_2d.solve(client).unwrap();
    assert_eq!(
        sol_warm.report.status,
        QpStatus::Solved,
        "Warm-started parametric QP failed: {:?}",
        sol_warm.report
    );
    // Compare against a cold solve of the exact same perturbed QP
    qp_2d.reset_state(client);
    let sol_perturbed_cold = qp_2d.solve(client).unwrap();
    assert_eq!(sol_perturbed_cold.report.status, QpStatus::Solved);
    assert!(
        sol_warm.report.iterations <= sol_perturbed_cold.report.iterations,
        "Warm-started solve should not exceed cold iters on same perturbed QP: warm={} cold={}",
        sol_warm.report.iterations,
        sol_perturbed_cold.report.iterations
    );
    assert!(
        max_abs_diff(&vec_to_f64(client, &sol_warm.x), &vec_to_f64(client, &sol_perturbed_cold.x))
            < sol_tol,
        "Warm and cold solutions on perturbed QP should match"
    );

    // 3. Primal infeasibility certificate: x1 + x2 >= 2 and x1 + x2 <= 1
    let p_id = CsrMatrix::from_host(
        client,
        2,
        2,
        &[0, 1, 2],
        &[0, 1],
        &[F::from_f64(1.0), F::from_f64(1.0)],
    )
    .unwrap();
    let a_pinf = CsrMatrix::from_host(
        client,
        2,
        2,
        &[0, 2, 4],
        &[0, 1, 0, 1],
        &[
            F::from_f64(1.0),
            F::from_f64(1.0),
            F::from_f64(1.0),
            F::from_f64(1.0),
        ],
    )
    .unwrap();
    let q_zero = DeviceVec::from_slice(client, &[F::from_f64(0.0), F::from_f64(0.0)]);
    let l_pinf = DeviceVec::from_slice(client, &[F::from_f64(2.0), F::from_f64(-1e30)]);
    let u_pinf = DeviceVec::from_slice(client, &[F::from_f64(1e30), F::from_f64(1.0)]);
    let mut qp_pinf = AdmmQpSolver::setup(
        client,
        &p_id,
        &q_zero,
        &a_pinf,
        &l_pinf,
        &u_pinf,
        AdmmQpConfig::default(),
    )
    .unwrap();
    let sol_pinf = qp_pinf.solve(client).unwrap();
    assert_eq!(
        sol_pinf.report.status,
        QpStatus::PrimalInfeasible,
        "Expected PrimalInfeasible, got {:?}",
        sol_pinf.report
    );

    // 4. Dual infeasibility (unbounded below): min -x1 - x2 s.t. x1 >= 0, x2 >= 0, P = 0
    let p_zero = CsrMatrix::from_host(client, 2, 2, &[0, 0, 0], &[], &[] as &[F]).unwrap();
    let a_dinf = CsrMatrix::from_host(
        client,
        2,
        2,
        &[0, 1, 2],
        &[0, 1],
        &[F::from_f64(1.0), F::from_f64(1.0)],
    )
    .unwrap();
    let q_neg = DeviceVec::from_slice(client, &[F::from_f64(-1.0), F::from_f64(-1.0)]);
    let l_dinf = DeviceVec::from_slice(client, &[F::from_f64(0.0), F::from_f64(0.0)]);
    let u_dinf = DeviceVec::from_slice(client, &[F::from_f64(1e30), F::from_f64(1e30)]);
    let mut qp_dinf = AdmmQpSolver::setup(
        client,
        &p_zero,
        &q_neg,
        &a_dinf,
        &l_dinf,
        &u_dinf,
        AdmmQpConfig::default(),
    )
    .unwrap();
    let sol_dinf = qp_dinf.solve(client).unwrap();
    assert_eq!(
        sol_dinf.report.status,
        QpStatus::DualInfeasible,
        "Expected DualInfeasible, got {:?}",
        sol_dinf.report
    );
}

// ============================================================================
// Multi-Backend Test Harness
// ============================================================================

macro_rules! tier17_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn pillar1_nlls() {
                let client = $get_client;
                check_pillar1_nlls::<$runtime, $float>(&client);
            }

            #[test]
            fn pillar2_nonlinear() {
                let client = $get_client;
                check_pillar2_nonlinear::<$runtime, $float>(&client);
            }

            #[test]
            fn pillar3_admm_qp() {
                let client = $get_client;
                check_pillar3_admm_qp::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
tier17_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f64
);

#[cfg(feature = "cuda")]
tier17_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f32
);

#[cfg(feature = "wgpu-spirv")]
tier17_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    shared_wgpu_client(),
    f64
);

#[cfg(feature = "wgpu")]
tier17_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    shared_wgpu_client(),
    f32
);
