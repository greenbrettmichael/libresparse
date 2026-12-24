//! Integration tests for GPU Nonlinear Least-Squares (`nlls`: `LevenbergMarquardtSolver`,
//! `DoglegSolver`, `eval_robust_loss_and_weights`, and `BlockSchurProblem`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod suite {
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

    pub trait TestFloat: Float + CubeElement + num_traits::Float {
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
            .get_or_init(|| cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::default()))
            .clone()
    }

    fn vec_to_f64<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        v: &DeviceVec<R, F>,
    ) -> Vec<f64> {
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
            (
                RobustLoss::Cauchy(1.0),
                0.5 * ((1.25_f64).ln() + (26.0_f64).ln()),
            ),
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
                assert!(
                    w_h[2] < w_h[0],
                    "Robust loss {loss:?} must downweight outlier"
                );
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
            let rep = solver
                .solve_block_schur(client, &mut ba, &mut x, method)
                .unwrap();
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

    pub fn check_nlls<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar1_nlls::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn nlls_lm_dogleg_robust_and_block_schur() {
                let client = $get_client;
                suite::check_nlls::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f64
);

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f32
);

#[cfg(feature = "wgpu-spirv")]
backend_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    common::shared_wgpu_client(),
    f64
);

#[cfg(feature = "wgpu")]
backend_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    common::shared_wgpu_client(),
    f32
);
