//! Integration tests for Jacobian-Free Newton–Krylov (`JfnkSolver`) and GPU Anderson Acceleration
//! (`AndersonAccelerator`) in `nonlinear`.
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
                    u_true[iy * nx + ix] =
                        (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin();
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
                fh[i] =
                    F::from_f64(sum - self.lambda * xh[i].clamp(-20.0, 20.0).exp() - self.rhs_f[i]);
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
        let rep_unprec =
            JfnkSolver::solve_unpreconditioned(client, &mut sys, &mut u, &cfg_unprec).unwrap();
        assert!(
            rep_unprec.converged,
            "Unpreconditioned JFNK failed: {rep_unprec:?}"
        );
        let err_unprec = rel_l2_err(&vec_to_f64(client, &u), &sys.u_true);
        assert!(
            err_unprec < sol_tol,
            "Unpreconditioned JFNK err={err_unprec}"
        );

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
        assert!(
            rep_amg.converged,
            "AMG-preconditioned JFNK failed: {rep_amg:?}"
        );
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
        let rep_ilu =
            JfnkSolver::solve(client, &mut sys_ilu, &par_ilu, &mut u_ilu, &cfg_ilu).unwrap();
        assert!(
            rep_ilu.converged,
            "ParILU0+BiCGSTAB JFNK failed: {rep_ilu:?}"
        );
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
        let rep_ras =
            JfnkSolver::solve(client, &mut sys_ras, &ras, &mut u_ras, &cfg_unprec).unwrap();
        assert!(
            rep_ras.converged,
            "RAS-preconditioned JFNK failed: {rep_ras:?}"
        );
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
        assert!(
            sys_lu.precond_refreshes >= 1,
            "Expected update_preconditioner hook to fire"
        );
        assert!(rel_l2_err(&vec_to_f64(client, &u_lu), &sys_lu.u_true) < sol_tol);

        // 6. GPU Anderson Acceleration on fixed-point Bratu map: u = g(u) = A^{-1}(lambda * exp(u) + f)
        // Use lambda = 4.0 (stronger nonlinearity where Picard is slow and AA shines!)
        let bratu_fp = Bratu2dSystem::<R, F>::new(nx, ny, 4.0);
        let a_vals_f: Vec<F> = bratu_fp.a_vals.iter().map(|&v| F::from_f64(v)).collect();
        let a_csr =
            CsrMatrix::from_host(client, n, n, &bratu_fp.rp, &bratu_fp.ci, &a_vals_f).unwrap();
        let mut a_chol = SparseCholesky::analyze_csr(client, &a_csr, Ordering::Amd).unwrap();
        a_chol.factorize(client, &a_csr).unwrap();

        let mut eval_g = |cl: &ComputeClient<R>,
                          x: &DeviceVec<R, F>,
                          g_out: &mut DeviceVec<R, F>|
         -> Result<()> {
            let xh = vec_to_f64(cl, x);
            let rhs_f: Vec<F> = (0..n)
                .map(|i| {
                    F::from_f64(
                        bratu_fp.lambda * xh[i].clamp(-20.0, 20.0).exp() + bratu_fp.rhs_f[i],
                    )
                })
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

    pub fn check_nonlinear<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar2_nonlinear::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn jfnk_and_anderson() {
                let client = $get_client;
                suite::check_nonlinear::<$runtime, $float>(&client);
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
