//! Integration tests for GPU ADMM Quadratic Programming Solver (`admm_qp`: `AdmmQpSolver`,
//! polishing, warm-starting, bound updates, and infeasibility detection).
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
    // Pillar 3 Test Suite: GPU ADMM QP Solver (OSQP-Style)
    // ============================================================================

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
        let mut qp =
            AdmmQpSolver::setup(client, &p_csr, &q_dev, &a_csr, &l_dev, &u_dev, cfg_small).unwrap();
        let sol = qp.solve(client).unwrap();
        assert_eq!(
            sol.report.status,
            QpStatus::Solved,
            "Small QP report: {:?}",
            sol.report
        );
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
            assert!(
                sol.report.polished,
                "Expected active-set KKT polish to succeed in f64"
            );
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
        let mut qp_2d =
            AdmmQpSolver::setup(client, &p_2d, &q_2d, &a_2d, &l_2d, &u_2d, cfg_2d).unwrap();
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
        qp_2d
            .warm_start(client, Some(&sol_cold.x), Some(&sol_cold.y))
            .unwrap();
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
            max_abs_diff(
                &vec_to_f64(client, &sol_warm.x),
                &vec_to_f64(client, &sol_perturbed_cold.x)
            ) < sol_tol,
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

    pub fn check_admm_qp<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar3_admm_qp::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn admm_qp() {
                let client = $get_client;
                suite::check_admm_qp::<$runtime, $float>(&client);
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
