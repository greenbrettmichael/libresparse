//! Integration tests for Krylov iterative solvers (`krylov`, `krylov_ext`), classic sparse
//! preconditioners (`precond`: `Ic0`, `Ilu0`, `BlockJacobi`), and mixed-precision iterative
//! refinement (`refinement`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod krylov_core_suite {
    use cubecl::prelude::*;
    use libresparse::{
        BatchedDenseMatrix, BlockJacobiPreconditioner, CsrMatrix, CsrTransposePair,
        CsrTransposePlan, DenseMatrix, DeviceScalar, DeviceVec, Diag, GmresConfig,
        Ic0Preconditioner, IdentityPreconditioner, Ilu0Preconditioner, IterativeConfig,
        JacobiPreconditioner, LibreSparseError, Side, Transpose, Uplo, axpby, bicgstab_solve,
        cgnr_solve, csr_add_diagonal, csr_row_norms_sq, csr_scale_cols, csr_spmm, csr_spmv_op,
        csr_transpose, dense_add_diagonal, gemm_strided_batched, gmres_solve, minres_solve, nrm2,
        nrm2_into, pcg_solve, potrf_strided_batched, potrs_strided_batched,
        potrs_vec_strided_batched, syrk_strided_batched, trsm_strided_batched,
    };

    pub trait TestFloat: Float + CubeElement + num_traits::Float {
        fn from_f64_lossy(v: f64) -> Self;
        fn to_f64_val(self) -> f64;
        fn is_f64() -> bool;
    }

    impl TestFloat for f32 {
        fn from_f64_lossy(v: f64) -> Self {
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
        fn from_f64_lossy(v: f64) -> Self {
            v
        }
        fn to_f64_val(self) -> f64 {
            self
        }
        fn is_f64() -> bool {
            true
        }
    }

    fn splitmix64(seed: u64) -> u64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn det_val(seed: u64) -> f64 {
        let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn build_poisson_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        diag_shift: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let r = y * nx + x;
                if y > 0 {
                    ci.push((r - nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if x > 0 {
                    ci.push((r - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                ci.push(r as i32);
                vals.push(F::from_f64_lossy(4.0 + diag_shift));
                if x + 1 < nx {
                    ci.push((r + 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y + 1 < ny {
                    ci.push((r + nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    /// Non-symmetric 2D convection-diffusion CSR matrix (`diag = 4 + shift`, asymmetric off-diagonals).
    fn build_conv_diff_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        conv_x: f64,
        conv_y: f64,
        diag_shift: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let r = y * nx + x;
                if y > 0 {
                    ci.push((r - nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0 - conv_y));
                }
                if x > 0 {
                    ci.push((r - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0 - conv_x));
                }
                ci.push(r as i32);
                vals.push(F::from_f64_lossy(4.0 + diag_shift));
                if x + 1 < nx {
                    ci.push((r + 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0 + conv_x));
                }
                if y + 1 < ny {
                    ci.push((r + nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0 + conv_y));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    /// Symmetric indefinite saddle-point / shifted 2D matrix: alternating positive & negative signs
    /// with strong off-diagonal coupling so eigenvalues span both signs.
    fn build_symmetric_indefinite<F: TestFloat>(n: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for i in 0..n {
            if i >= 2 {
                ci.push((i - 2) as i32);
                vals.push(F::from_f64_lossy(0.35));
            }
            if i >= 1 {
                ci.push((i - 1) as i32);
                vals.push(F::from_f64_lossy(-0.8));
            }
            let d = if i % 2 == 0 { 3.5 } else { -3.2 };
            ci.push(i as i32);
            vals.push(F::from_f64_lossy(d));
            if i + 1 < n {
                ci.push((i + 1) as i32);
                vals.push(F::from_f64_lossy(-0.8));
            }
            if i + 2 < n {
                ci.push((i + 2) as i32);
                vals.push(F::from_f64_lossy(0.35));
            }
            rp.push(ci.len() as i32);
        }
        (rp, ci, vals)
    }

    /// Build a rectangular overdetermined sparse Jacobian `J` (`m × n`, `m > n`) with full column rank.
    fn build_rect_jacobian<F: TestFloat>(m: usize, n: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let mut rp = Vec::with_capacity(m + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for r in 0..m {
            let mut cols = Vec::new();
            let c0 = r % n;
            cols.push(c0);
            let c1 = (r * 3 + 1) % n;
            if !cols.contains(&c1) {
                cols.push(c1);
            }
            let c2 = (r * 7 + 5) % n;
            if !cols.contains(&c2) {
                cols.push(c2);
            }
            cols.sort_unstable();
            for &c in &cols {
                let v = if c == c0 {
                    2.5 + 0.3 * det_val((r * 31 + c) as u64)
                } else {
                    0.5 * det_val((r * 37 + c + 11) as u64)
                };
                ci.push(c as i32);
                vals.push(F::from_f64_lossy(v));
            }
            rp.push(ci.len() as i32);
        }
        (rp, ci, vals)
    }

    fn rel_err(got: &[f64], expected: &[f64]) -> f64 {
        assert_eq!(got.len(), expected.len());
        let mut num = 0.0;
        let mut den = 0.0;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            let d = g - e;
            num += d * d;
            den += e * e;
        }
        num.sqrt() / den.sqrt().max(1e-30)
    }

    pub fn check_precond_and_krylov<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let _tol = if F::is_f64() { 1e-10 } else { 1e-4 };
        // ------------------------------------------------------------------------
        // 3. GPU Preconditioners: IC(0), ILU(0), Block-Jacobi + Krylov Solvers
        // ------------------------------------------------------------------------
        {
            // 3a. IC(0) + PCG on 2D Poisson (must converge in far fewer iters than unpreconditioned PCG)
            let (n, rp, ci, vals) = build_poisson_2d::<F>(20, 20, 0.01);
            let mut a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 42)))
                .collect();
            let b_d = DeviceVec::from_slice(client, &b_h);

            let mut ic0 = Ic0Preconditioner::from_csr(client, &a).unwrap();
            let cfg = IterativeConfig {
                max_iters: 500,
                rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
                atol: 0.0,
                check_interval: 5,
            };
            let mut x_ic0 = DeviceVec::zeros(client, n);
            let rep_ic0 = pcg_solve(client, &a, &ic0, &b_d, &mut x_ic0, &cfg).unwrap();
            assert!(rep_ic0.converged, "IC(0)-PCG did not converge: {rep_ic0:?}");

            let mut x_id = DeviceVec::zeros(client, n);
            let rep_id =
                pcg_solve(client, &a, &IdentityPreconditioner, &b_d, &mut x_id, &cfg).unwrap();
            assert!(rep_id.converged);
            assert!(
                rep_ic0.iterations < rep_id.iterations,
                "IC(0) ({}) should use fewer iters than Identity ({})",
                rep_ic0.iterations,
                rep_id.iterations
            );

            // Verify csr_add_diagonal + IC(0) refactorize (zero-alloc)
            csr_add_diagonal(client, &mut a, F::from_f64_lossy(0.5), None).unwrap();
            ic0.refactorize(client, &a).unwrap();
            let mut x_ic0_2 = DeviceVec::zeros(client, n);
            let rep_ic0_2 = pcg_solve(client, &a, &ic0, &b_d, &mut x_ic0_2, &cfg).unwrap();
            assert!(rep_ic0_2.converged);

            // 3b. Block-Jacobi (block_size = 6, including partial tail block: 400 % 6 = 4)
            let mut bj = BlockJacobiPreconditioner::from_csr(client, &a, 6).unwrap();
            let mut x_bj = DeviceVec::zeros(client, n);
            let rep_bj = pcg_solve(client, &a, &bj, &b_d, &mut x_bj, &cfg).unwrap();
            assert!(rep_bj.converged, "BlockJacobi-PCG failed: {rep_bj:?}");
            bj.refactorize(client, &a).unwrap();
            let mut x_bj2 = DeviceVec::zeros(client, n);
            let rep_bj2 = pcg_solve(client, &a, &bj, &b_d, &mut x_bj2, &cfg).unwrap();
            assert!(rep_bj2.converged);
        }

        // ------------------------------------------------------------------------
        // 4. Non-Symmetric Solvers: BiCGSTAB & GMRES(m) with ILU(0)
        // ------------------------------------------------------------------------
        {
            let (n, rp, ci, vals) = build_conv_diff_2d::<F>(16, 16, 0.35, -0.25, 0.05);
            let mut a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let x_true_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 31415)))
                .collect();
            let x_true_d = DeviceVec::from_slice(client, &x_true_h);
            let mut b_d = DeviceVec::zeros(client, n);
            libresparse::csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &a,
                &x_true_d,
                F::from_f64_lossy(0.0),
                &mut b_d,
            )
            .unwrap();

            let mut ilu0 = Ilu0Preconditioner::from_csr(client, &a).unwrap();

            // BiCGSTAB + ILU(0)
            let mut x_bi = DeviceVec::zeros(client, n);
            let kcfg = IterativeConfig {
                max_iters: 200,
                rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
                atol: 0.0,
                check_interval: 5,
            };
            let rep_bi = bicgstab_solve(client, &a, &ilu0, &b_d, &mut x_bi, &kcfg).unwrap();
            assert!(rep_bi.converged, "ILU(0)-BiCGSTAB failed: {rep_bi:?}");
            let got_bi: Vec<f64> = x_bi
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let exp_x: Vec<f64> = x_true_h.iter().map(|v| v.to_f64_val()).collect();
            assert!(
                rel_err(&got_bi, &exp_x) < if F::is_f64() { 1e-8 } else { 5e-4 },
                "BiCGSTAB rel_err = {}",
                rel_err(&got_bi, &exp_x)
            );

            // GMRES(20) + ILU(0)
            let mut x_gm = DeviceVec::zeros(client, n);
            let gcfg = GmresConfig {
                max_iters: 200,
                restart: 20,
                rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
                atol: 0.0,
                reorthogonalize: true,
            };
            let rep_gm = gmres_solve(client, &a, &ilu0, &b_d, &mut x_gm, &gcfg).unwrap();
            assert!(rep_gm.converged, "ILU(0)-GMRES failed: {rep_gm:?}");
            let got_gm: Vec<f64> = x_gm
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            assert!(
                rel_err(&got_gm, &exp_x) < if F::is_f64() { 1e-8 } else { 5e-4 },
                "GMRES rel_err = {}",
                rel_err(&got_gm, &exp_x)
            );

            // Verify ILU(0) refactorize after diagonal update
            csr_add_diagonal(client, &mut a, F::from_f64_lossy(0.25), None).unwrap();
            ilu0.refactorize(client, &a).unwrap();
            let mut x_gm2 = DeviceVec::zeros(client, n);
            let rep_gm2 = gmres_solve(client, &a, &ilu0, &b_d, &mut x_gm2, &gcfg).unwrap();
            assert!(rep_gm2.converged);
        }

        // ------------------------------------------------------------------------
        // 5. CGNR (Normal Equations (J^T J + D^2) x = J^T b) & MINRES (Indefinite)
        // ------------------------------------------------------------------------
        {
            let m = 180;
            let n = 60;
            let (rp, ci, vals) = build_rect_jacobian::<F>(m, n);
            let j_csr = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
            let pair = CsrTransposePair::new(client, j_csr).unwrap();

            let d_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(0.2 + 0.01 * (i % 7) as f64))
                .collect();
            let d_d = DeviceVec::from_slice(client, &d_h);

            let b_h: Vec<F> = (0..m)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 27182)))
                .collect();
            let b_d = DeviceVec::from_slice(client, &b_h);
            let mut x_d = DeviceVec::zeros(client, n);
            let kcfg = IterativeConfig {
                max_iters: 400,
                rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
                atol: 0.0,
                check_interval: 5,
            };
            let rep = cgnr_solve(
                client,
                &pair,
                Some(&d_d),
                &IdentityPreconditioner,
                &b_d,
                &mut x_d,
                &kcfg,
            )
            .unwrap();
            assert!(rep.converged, "CGNR failed: {rep:?}");

            // Verify normal equation residual ||(J^T J + D^2) x - J^T b|| / ||J^T b||
            let x_h: Vec<f64> = x_d
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let mut jx = vec![0.0f64; m];
            for r in 0..m {
                for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                    jx[r] += vals[p].to_f64_val() * x_h[ci[p] as usize];
                }
            }
            let mut lhs = vec![0.0f64; n];
            let mut rhs = vec![0.0f64; n];
            for r in 0..m {
                for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                    let c = ci[p] as usize;
                    let v = vals[p].to_f64_val();
                    lhs[c] += v * jx[r];
                    rhs[c] += v * b_h[r].to_f64_val();
                }
            }
            for c in 0..n {
                let dc = d_h[c].to_f64_val();
                lhs[c] += dc * dc * x_h[c];
            }
            assert!(
                rel_err(&lhs, &rhs) < if F::is_f64() { 1e-8 } else { 5e-4 },
                "CGNR normal equation rel_err = {}",
                rel_err(&lhs, &rhs)
            );

            // MINRES on symmetric INDEFINITE matrix
            let n_ind = 128;
            let (irp, ici, ivals) = build_symmetric_indefinite::<F>(n_ind);
            let a_ind = CsrMatrix::from_host(client, n_ind, n_ind, &irp, &ici, &ivals).unwrap();
            let x_ind_true: Vec<F> = (0..n_ind)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 6022)))
                .collect();
            let x_ind_true_d = DeviceVec::from_slice(client, &x_ind_true);
            let mut b_ind_d = DeviceVec::zeros(client, n_ind);
            libresparse::csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &a_ind,
                &x_ind_true_d,
                F::from_f64_lossy(0.0),
                &mut b_ind_d,
            )
            .unwrap();
            let mut x_minres = DeviceVec::zeros(client, n_ind);
            let rep_m = minres_solve(
                client,
                &a_ind,
                &IdentityPreconditioner,
                &b_ind_d,
                &mut x_minres,
                &kcfg,
            )
            .unwrap();
            assert!(
                rep_m.converged,
                "MINRES failed on indefinite system: {rep_m:?}"
            );
            let got_m: Vec<f64> = x_minres
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let exp_m: Vec<f64> = x_ind_true.iter().map(|v| v.to_f64_val()).collect();
            assert!(
                rel_err(&got_m, &exp_m) < if F::is_f64() { 1e-8 } else { 5e-4 },
                "MINRES rel_err = {}",
                rel_err(&got_m, &exp_m)
            );
        }
    }

    /// Mixed-precision (`f32` factor + `f64` residual) iterative refinement tests on `f64` backends.
    #[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
    fn run_mixed_precision_suite<R: Runtime>(client: &ComputeClient<R>) {
        use libresparse::{
            Ordering, RefinementConfig, SparseCholesky, mixed_precision_dense_cholesky_solve,
            mixed_precision_sparse_cholesky_solve,
        };

        // 1. Dense SPD mixed-precision Cholesky solve (128x128)
        let n = 128;
        let mut a_h = vec![0.0f64; n * n];
        for j in 0..n {
            for i in 0..n {
                if i == j {
                    a_h[i + j * n] = (n as f64) * 0.5 + 10.0;
                } else {
                    let v = 0.05 * det_val(((i.min(j)) * 131 + i.max(j)) as u64);
                    a_h[i + j * n] = v;
                }
            }
        }
        let a_d = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
        let x_true: Vec<f64> = (0..n).map(|i| det_val(i as u64 + 4242)).collect();
        let mut b_h = vec![0.0f64; n];
        for j in 0..n {
            for i in 0..n {
                b_h[i] += a_h[i + j * n] * x_true[j];
            }
        }
        let b_d = DeviceVec::from_slice(client, &b_h);
        let mut x_d = DeviceVec::zeros(client, n);
        let cfg = RefinementConfig {
            max_iters: 10,
            rtol: 1e-12,
            atol: 0.0,
        };
        let rep = mixed_precision_dense_cholesky_solve(client, &a_d, &b_d, &mut x_d, &cfg).unwrap();
        assert!(
            rep.converged && rep.relative_residual < 1e-12,
            "mixed_precision_dense_cholesky_solve failed: {rep:?}"
        );
        let x_got = x_d.to_vec(client).unwrap();
        assert!(rel_err(&x_got, &x_true) < 1e-11);

        // 2. Sparse SPD mixed-precision Cholesky solve (32x32 2D Poisson = 1024 unknowns)
        let (sn, srp, sci, svals) = build_poisson_2d::<f64>(32, 32, 0.01);
        let sa_d = CsrMatrix::from_host(client, sn, sn, &srp, &sci, &svals).unwrap();
        let mut solver_f32 =
            SparseCholesky::<R, f32>::analyze(client, sn, &srp, &sci, Ordering::Amd).unwrap();
        let sx_true: Vec<f64> = (0..sn).map(|i| det_val(i as u64 + 8080)).collect();
        let sx_true_d = DeviceVec::from_slice(client, &sx_true);
        let mut sb_d = DeviceVec::zeros(client, sn);
        libresparse::csr_spmv(client, 1.0f64, &sa_d, &sx_true_d, 0.0f64, &mut sb_d).unwrap();
        let mut sx_d = DeviceVec::zeros(client, sn);
        let srep = mixed_precision_sparse_cholesky_solve(
            client,
            &sa_d,
            &mut solver_f32,
            &sb_d,
            &mut sx_d,
            &cfg,
        )
        .unwrap();
        assert!(
            srep.converged && srep.relative_residual < 1e-12,
            "mixed_precision_sparse_cholesky_solve failed: {srep:?}"
        );
        let sx_got = sx_d.to_vec(client).unwrap();
        assert!(rel_err(&sx_got, &sx_true) < 1e-10);
    }

    #[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
    pub fn check_mixed_prec_cholesky<R: Runtime>(client: &ComputeClient<R>) {
        run_mixed_precision_suite::<R>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod krylov_ext_suite {
    use std::cell::Cell;

    use cubecl::prelude::*;
    use libresparse::{
        BlockSchurEliminator, CsrMatrix, CsrTransposePair, DenseMatrix, DeviceVec, FcgConfig,
        FcgSolver, FgmresSolver, GmresConfig, IdentityPreconditioner, IdrsConfig, IdrsSolver,
        Ilu0Preconditioner, IterativeConfig, JacobiPreconditioner, LibreSparseError,
        LinearOperator, LsmrSolver, LsqrSolver, Ordering, Preconditioner, SparseCholesky,
        Transpose, VbsrMatrix, fcg_solve, fgmres_solve, gelsd, gelsd_mat, gemv, geqp3, idrs_solve,
        lsmr_solve, lsqr_solve, ormqr, pcg_solve, potrf, potrs_vec, qr_pivoted_solve,
        qr_pivoted_solve_mat, vbsr_spmv, vbsr_spmv_op,
    };
    #[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
    use libresparse::{
        DenseLu, LdltConfig, RefinementConfig, SparseLdlt, SparseLu, SparseLuConfig,
        mixed_precision_dense_lu_solve, mixed_precision_gmres_ir_refine,
        mixed_precision_sparse_ldlt_solve, mixed_precision_sparse_lu_solve,
    };

    pub trait TestFloat: Float + CubeElement + num_traits::Float {
        fn from_f64_lossy(v: f64) -> Self;
        fn to_f64_val(self) -> f64;
        fn is_f64() -> bool;
    }

    impl TestFloat for f32 {
        fn from_f64_lossy(v: f64) -> Self {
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
        fn from_f64_lossy(v: f64) -> Self {
            v
        }
        fn to_f64_val(self) -> f64 {
            self
        }
        fn is_f64() -> bool {
            true
        }
    }

    fn splitmix64(seed: u64) -> u64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn det_val(seed: u64) -> f64 {
        let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn rel_err<F: TestFloat>(got: &[F], expected: &[F]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&a, &b) in got.iter().zip(expected.iter()) {
            let d = a.to_f64_val() - b.to_f64_val();
            num += d * d;
            den += b.to_f64_val() * b.to_f64_val();
        }
        let den = den.sqrt();
        if den > 0.0 {
            num.sqrt() / den
        } else {
            num.sqrt()
        }
    }

    /// Build a 2D convection-diffusion nonsymmetric CSR matrix (`nx * ny`).
    fn build_convdiff_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        conv: f64,
    ) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((i - nx, -1.0 - conv));
                }
                if x > 0 {
                    entries.push((i - 1, -1.0 - 0.5 * conv));
                }
                entries.push((i, 4.5 + 1.5 * conv));
                if x + 1 < nx {
                    entries.push((i + 1, -1.0 + 0.5 * conv));
                }
                if y + 1 < ny {
                    entries.push((i + nx, -1.0 + conv));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_ind.push(c as i32);
                    values.push(F::from_f64_lossy(v));
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
        (row_ptr, col_ind, values)
    }

    /// Build a 2D SPD Poisson CSR matrix (`nx * ny`) with diagonal shift `diag_add`.
    fn build_spd_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        diag_add: f64,
    ) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((i - nx, -1.0));
                }
                if x > 0 {
                    entries.push((i - 1, -1.0));
                }
                entries.push((i, 4.0 + diag_add));
                if x + 1 < nx {
                    entries.push((i + 1, -1.0));
                }
                if y + 1 < ny {
                    entries.push((i + nx, -1.0));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_ind.push(c as i32);
                    values.push(F::from_f64_lossy(v));
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
        (row_ptr, col_ind, values)
    }

    /// Build a symmetric indefinite 2D Helmholtz-like CSR matrix (negative & positive diagonal blocks).
    #[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
    fn build_indefinite_2d<F: TestFloat>(nx: usize, ny: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((i - nx, -1.0));
                }
                if x > 0 {
                    entries.push((i - 1, -1.0));
                }
                let d = if (x + y) % 2 == 0 { 5.2 } else { -4.8 };
                entries.push((i, d));
                if x + 1 < nx {
                    entries.push((i + 1, -1.0));
                }
                if y + 1 < ny {
                    entries.push((i + nx, -1.0));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_ind.push(c as i32);
                    values.push(F::from_f64_lossy(v));
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
        (row_ptr, col_ind, values)
    }

    /// Variable preconditioner that intentionally perturbs its diagonal scaling every call
    /// (tests FGMRES & FCG resilience to non-stationary preconditioners).
    struct VariableDiagPrecond<R: Runtime, F: Float + CubeElement> {
        n: usize,
        inv_diag_a: DeviceVec<R, F>,
        inv_diag_b: DeviceVec<R, F>,
        step: Cell<usize>,
    }

    impl<R: Runtime, F: TestFloat> Preconditioner<R, F> for VariableDiagPrecond<R, F> {
        fn apply(
            &self,
            client: &ComputeClient<R>,
            r: &DeviceVec<R, F>,
            z: &mut DeviceVec<R, F>,
        ) -> libresparse::Result<()> {
            let s = self.step.get();
            self.step.set(s + 1);
            let d = if s.is_multiple_of(2) {
                &self.inv_diag_a
            } else {
                &self.inv_diag_b
            };
            let rv = r.to_vec(client)?;
            let dv = d.to_vec(client)?;
            let zv: Vec<F> = (0..self.n)
                .map(|i| F::from_f64_lossy(rv[i].to_f64_val() * dv[i].to_f64_val()))
                .collect();
            z.write_slice(client, &zv)
        }
    }

    // ============================================================================
    // 2. Least-Squares & Flexible Krylov Solvers (LSQR, LSMR, FGMRES, FCG, IDR(s))
    // ============================================================================

    fn test_krylov_ext_solvers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let rtol = if F::is_f64() { 1e-10 } else { 1e-4 };
        let tol = if F::is_f64() { 1e-8 } else { 2e-3 };

        // 2A. Overdetermined inconsistent rectangular system with diagonal damping: LSQR & LSMR.
        let m = 90usize;
        let n = 30usize;
        let mut rp = vec![0i32];
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        let mut a_dense = vec![0.0f64; m * n];
        for r in 0..m {
            // Structured sparse Jacobian with 5–6 entries per row + full column rank.
            let mut cols = vec![
                r % n,
                (r + 1) % n,
                (r * 3 + 2) % n,
                (r * 7 + 5) % n,
                (r * 11 + 1) % n,
            ];
            cols.sort_unstable();
            cols.dedup();
            for &c in &cols {
                let v = if c == r % n {
                    2.5 + 0.5 * det_val(100 + (r * 31 + c) as u64)
                } else {
                    0.6 * det_val(200 + (r * 31 + c) as u64)
                };
                ci.push(c as i32);
                vals.push(F::from_f64_lossy(v));
                a_dense[r * n + c] = v;
            }
            rp.push(ci.len() as i32);
        }
        let a_csr = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
        let pair = CsrTransposePair::new(client, a_csr).unwrap();

        let b_host: Vec<F> = (0..m)
            .map(|i| F::from_f64_lossy(det_val(300 + i as u64)))
            .collect();
        let d_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(0.5 + 0.1 * (i as f64 % 5.0)))
            .collect();
        let b_dev = DeviceVec::from_slice(client, &b_host);
        let d_dev = DeviceVec::from_slice(client, &d_host);

        // Compute exact damped normal-equations solution (A^T A + D^2) x = A^T b via dense Cholesky.
        let mut ata = vec![F::new(0.0); n * n];
        let mut atb = vec![F::new(0.0); n];
        for c in 0..n {
            let mut s_b = 0.0;
            for r in 0..m {
                s_b += a_dense[r * n + c] * b_host[r].to_f64_val();
            }
            atb[c] = F::from_f64_lossy(s_b);
            for r2 in 0..n {
                let mut s = 0.0;
                for r in 0..m {
                    s += a_dense[r * n + r2] * a_dense[r * n + c];
                }
                if r2 == c {
                    let dv = d_host[c].to_f64_val();
                    s += dv * dv;
                }
                ata[r2 + c * n] = F::from_f64_lossy(s);
            }
        }
        let mut ata_mat = DenseMatrix::from_col_major(client, n, n, &ata).unwrap();
        potrf(client, &mut ata_mat).unwrap();
        let mut x_ref_dev = DeviceVec::from_slice(client, &atb);
        potrs_vec(client, &ata_mat, &mut x_ref_dev).unwrap();
        let x_ref = x_ref_dev.to_vec(client).unwrap();

        // Build diagonal preconditioner approximating diag(A^T A + D^2).
        let diag_inv: Vec<F> = (0..n)
            .map(|j| F::from_f64_lossy(1.0 / ata[j + j * n].to_f64_val()))
            .collect();
        let jacobi_like = VariableDiagPrecond {
            n,
            inv_diag_a: DeviceVec::from_slice(client, &diag_inv),
            inv_diag_b: DeviceVec::from_slice(client, &diag_inv),
            step: Cell::new(0),
        };

        let cfg = IterativeConfig {
            max_iters: 400,
            rtol,
            atol: 0.0,
            check_interval: 1,
        };

        // LSQR (preconditioned + damped)
        let mut x_lsqr = DeviceVec::zeros(client, n);
        let rep_lsqr = lsqr_solve(
            client,
            &pair,
            &jacobi_like,
            Some(&d_dev),
            &b_dev,
            &mut x_lsqr,
            &cfg,
        )
        .expect("lsqr_solve");
        assert!(rep_lsqr.converged, "LSQR did not converge: {rep_lsqr:?}");
        let got_lsqr = x_lsqr.to_vec(client).unwrap();
        assert!(
            rel_err(&got_lsqr, &x_ref) < tol,
            "LSQR err = {:e}",
            rel_err(&got_lsqr, &x_ref)
        );

        // LSMR (preconditioned + damped, workspace reusable)
        let mut lsmr = LsmrSolver::<R, F>::new(client, m, n);
        let mut x_lsmr = DeviceVec::zeros(client, n);
        let rep_lsmr = lsmr
            .solve(
                client,
                &pair,
                &jacobi_like,
                Some(&d_dev),
                &b_dev,
                &mut x_lsmr,
                &cfg,
            )
            .expect("lsmr_solve");
        assert!(rep_lsmr.converged, "LSMR did not converge: {rep_lsmr:?}");
        let got_lsmr = x_lsmr.to_vec(client).unwrap();
        assert!(
            rel_err(&got_lsmr, &x_ref) < tol,
            "LSMR err = {:e}",
            rel_err(&got_lsmr, &x_ref)
        );

        // Undamped LSQR & LSMR reuse check.
        let mut lsqr = LsqrSolver::<R, F>::new(client, m, n);
        let mut x_u1 = DeviceVec::zeros(client, n);
        let mut x_u2 = DeviceVec::zeros(client, n);
        let r1 = lsqr
            .solve(
                client,
                &pair,
                &IdentityPreconditioner,
                None,
                &b_dev,
                &mut x_u1,
                &cfg,
            )
            .unwrap();
        let r2 = lsmr_solve(
            client,
            &pair,
            &IdentityPreconditioner,
            None,
            &b_dev,
            &mut x_u2,
            &cfg,
        )
        .unwrap();
        assert!(r1.converged && r2.converged, "undamped LSQR/LSMR failed");
        assert!(
            rel_err(&x_u1.to_vec(client).unwrap(), &x_u2.to_vec(client).unwrap()) < tol,
            "undamped LSQR vs LSMR mismatch"
        );

        // 2B. FGMRES with a genuinely variable preconditioner on non-symmetric convection-diffusion.
        let (cd_rp, cd_ci, cd_vals) = build_convdiff_2d::<F>(10, 10, 0.8);
        let n_cd = 100usize;
        let cd_mat = CsrMatrix::from_host(client, n_cd, n_cd, &cd_rp, &cd_ci, &cd_vals).unwrap();
        let x_true_cd: Vec<F> = (0..n_cd)
            .map(|i| F::from_f64_lossy(det_val(1100 + i as u64)))
            .collect();
        let x_true_dev = DeviceVec::from_slice(client, &x_true_cd);
        let mut b_cd = DeviceVec::zeros(client, n_cd);
        cd_mat.apply(client, &x_true_dev, &mut b_cd).unwrap();

        let diag_a: Vec<F> = (0..n_cd).map(|_| F::from_f64_lossy(0.18)).collect();
        let diag_b: Vec<F> = (0..n_cd)
            .map(|i| F::from_f64_lossy(0.15 + 0.06 * ((i % 3) as f64 / 2.0)))
            .collect();
        let var_precond = VariableDiagPrecond {
            n: n_cd,
            inv_diag_a: DeviceVec::from_slice(client, &diag_a),
            inv_diag_b: DeviceVec::from_slice(client, &diag_b),
            step: Cell::new(0),
        };

        let gmres_cfg = GmresConfig {
            max_iters: 300,
            restart: 25,
            rtol,
            atol: 0.0,
            reorthogonalize: true,
        };
        let mut x_fgmres = DeviceVec::zeros(client, n_cd);
        let rep_fg = fgmres_solve(
            client,
            &cd_mat,
            &var_precond,
            &b_cd,
            &mut x_fgmres,
            &gmres_cfg,
        )
        .expect("fgmres_solve");
        assert!(rep_fg.converged, "FGMRES did not converge: {rep_fg:?}");
        assert!(
            rel_err(&x_fgmres.to_vec(client).unwrap(), &x_true_cd) < tol,
            "FGMRES err = {:e}",
            rel_err(&x_fgmres.to_vec(client).unwrap(), &x_true_cd)
        );

        // Workspace-reusable FgmresSolver auto-growing restart.
        let mut fg_ws = FgmresSolver::<R, F>::new(client, n_cd, 10);
        let mut x_fg2 = DeviceVec::zeros(client, n_cd);
        let rep_fg2 = fg_ws
            .solve(client, &cd_mat, &var_precond, &b_cd, &mut x_fg2, &gmres_cfg)
            .unwrap();
        assert!(rep_fg2.converged);

        // 2C. FCG with a genuinely variable SPD preconditioner on 2D SPD Poisson.
        let (sp_rp, sp_ci, sp_vals) = build_spd_2d::<F>(10, 10, 0.5);
        let sp_mat = CsrMatrix::from_host(client, n_cd, n_cd, &sp_rp, &sp_ci, &sp_vals).unwrap();
        let mut b_sp = DeviceVec::zeros(client, n_cd);
        sp_mat.apply(client, &x_true_dev, &mut b_sp).unwrap();

        let fcg_cfg = FcgConfig {
            max_iters: 300,
            truncation: 8,
            rtol,
            atol: 0.0,
        };
        let mut x_fcg = DeviceVec::zeros(client, n_cd);
        let rep_fcg = fcg_solve(client, &sp_mat, &var_precond, &b_sp, &mut x_fcg, &fcg_cfg)
            .expect("fcg_solve");
        assert!(rep_fcg.converged, "FCG did not converge: {rep_fcg:?}");
        assert!(
            rel_err(&x_fcg.to_vec(client).unwrap(), &x_true_cd) < tol,
            "FCG err = {:e}",
            rel_err(&x_fcg.to_vec(client).unwrap(), &x_true_cd)
        );
        let mut fcg_ws = FcgSolver::<R, F>::new(client, n_cd, 4);
        let mut x_fcg2 = DeviceVec::zeros(client, n_cd);
        assert!(
            fcg_ws
                .solve(client, &sp_mat, &var_precond, &b_sp, &mut x_fcg2, &fcg_cfg)
                .unwrap()
                .converged
        );

        // 2D. IDR(s) with Jacobi and ILU(0) preconditioners on non-symmetric convection-diffusion.
        let jac = JacobiPreconditioner::from_csr(client, &cd_mat).unwrap();
        let ilu = Ilu0Preconditioner::from_csr(client, &cd_mat).unwrap();
        let idrs_cfg = IdrsConfig {
            max_iters: 300,
            s: 4,
            rtol,
            atol: 0.0,
            angle: 0.7,
        };
        let mut x_idrs = DeviceVec::zeros(client, n_cd);
        let rep_idrs =
            idrs_solve(client, &cd_mat, &jac, &b_cd, &mut x_idrs, &idrs_cfg).expect("idrs_solve");
        assert!(rep_idrs.converged, "IDR(4)+Jacobi failed: {rep_idrs:?}");
        assert!(
            rel_err(&x_idrs.to_vec(client).unwrap(), &x_true_cd) < tol,
            "IDR(4) err = {:e}",
            rel_err(&x_idrs.to_vec(client).unwrap(), &x_true_cd)
        );

        let mut idrs_ws = IdrsSolver::<R, F>::new(client, n_cd, 2);
        let mut x_idrs2 = DeviceVec::zeros(client, n_cd);
        let rep_idrs2 = idrs_ws
            .solve(client, &cd_mat, &ilu, &b_cd, &mut x_idrs2, &idrs_cfg)
            .expect("IdrsSolver+ILU0");
        assert!(rep_idrs2.converged, "IDR(4)+ILU0 failed: {rep_idrs2:?}");
        assert!(
            rel_err(&x_idrs2.to_vec(client).unwrap(), &x_true_cd) < tol,
            "IDR(4)+ILU0 err = {:e}",
            rel_err(&x_idrs2.to_vec(client).unwrap(), &x_true_cd)
        );
    }

    // ============================================================================
    // 3. Mixed-Precision IR for DenseLu, SparseLdlt, SparseLu & GMRES-IR (f64)
    // ============================================================================

    #[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
    fn test_mixed_precision_refinement<R: Runtime>(client: &ComputeClient<R>) {
        let cfg = RefinementConfig {
            max_iters: 15,
            rtol: 1e-12,
            atol: 0.0,
        };

        // 3A. mixed_precision_dense_lu_solve on non-symmetric dense n = 64.
        let n = 64usize;
        let mut a_col = vec![0.0f64; n * n];
        for c in 0..n {
            for r in 0..n {
                a_col[r + c * n] = if r == c {
                    8.0 + 0.1 * (r as f64)
                } else {
                    0.3 * det_val(5000 + (r * 73 + c) as u64)
                };
            }
        }
        let a_dense = DenseMatrix::from_col_major(client, n, n, &a_col).unwrap();
        let x_true: Vec<f64> = (0..n).map(|i| det_val(5500 + i as u64)).collect();
        let x_true_dev = DeviceVec::from_slice(client, &x_true);
        let mut b_dev = DeviceVec::zeros(client, n);
        gemv(
            client,
            Transpose::NoTrans,
            1.0f64,
            &a_dense,
            &x_true_dev,
            0.0f64,
            &mut b_dev,
        )
        .unwrap();

        let mut x_lu = DeviceVec::zeros(client, n);
        let rep_lu = mixed_precision_dense_lu_solve(client, &a_dense, &b_dev, &mut x_lu, &cfg)
            .expect("mixed_precision_dense_lu_solve");
        assert!(rep_lu.converged, "dense LU IR failed: {rep_lu:?}");
        assert!(rep_lu.relative_residual < 1e-12);
        assert!(rel_err(&x_lu.to_vec(client).unwrap(), &x_true) < 1e-11);

        // 3B. mixed_precision_sparse_ldlt_solve on symmetric INDEFINITE 12x12 grid.
        let (ind_rp, ind_ci, ind_vals) = build_indefinite_2d::<f64>(12, 12);
        let n_sp = 144usize;
        let a_ind = CsrMatrix::from_host(client, n_sp, n_sp, &ind_rp, &ind_ci, &ind_vals).unwrap();
        let x_sp_true: Vec<f64> = (0..n_sp).map(|i| det_val(6100 + i as u64)).collect();
        let x_sp_dev = DeviceVec::from_slice(client, &x_sp_true);
        let mut b_ind = DeviceVec::zeros(client, n_sp);
        a_ind.apply(client, &x_sp_dev, &mut b_ind).unwrap();

        let mut ldlt_f32 = SparseLdlt::<R, f32>::analyze_with_config(
            client,
            n_sp,
            &ind_rp,
            &ind_ci,
            Ordering::Amd,
            LdltConfig::default(),
        )
        .unwrap();
        let mut x_ldlt = DeviceVec::zeros(client, n_sp);
        let rep_ldlt = mixed_precision_sparse_ldlt_solve(
            client,
            &a_ind,
            &mut ldlt_f32,
            &b_ind,
            &mut x_ldlt,
            &cfg,
        )
        .expect("mixed_precision_sparse_ldlt_solve");
        assert!(rep_ldlt.converged, "SparseLdlt IR failed: {rep_ldlt:?}");
        assert!(rep_ldlt.relative_residual < 1e-12);
        assert!(rel_err(&x_ldlt.to_vec(client).unwrap(), &x_sp_true) < 1e-11);

        // 3C. mixed_precision_sparse_lu_solve on non-symmetric convection-diffusion 12x12 grid.
        let (lu_rp, lu_ci, lu_vals) = build_convdiff_2d::<f64>(12, 12, 1.2);
        let a_lu = CsrMatrix::from_host(client, n_sp, n_sp, &lu_rp, &lu_ci, &lu_vals).unwrap();
        let mut b_lu = DeviceVec::zeros(client, n_sp);
        a_lu.apply(client, &x_sp_dev, &mut b_lu).unwrap();

        let mut slu_f32 = SparseLu::<R, f32>::analyze_with_config(
            client,
            n_sp,
            &lu_rp,
            &lu_ci,
            &SparseLuConfig::default(),
        )
        .unwrap();
        let mut x_slu = DeviceVec::zeros(client, n_sp);
        let rep_slu =
            mixed_precision_sparse_lu_solve(client, &a_lu, &mut slu_f32, &b_lu, &mut x_slu, &cfg)
                .expect("mixed_precision_sparse_lu_solve");
        assert!(rep_slu.converged, "SparseLu IR failed: {rep_slu:?}");
        assert!(rep_slu.relative_residual < 1e-12);
        assert!(rel_err(&x_slu.to_vec(client).unwrap(), &x_sp_true) < 1e-11);

        // 3D. Carson–Higham GMRES-IR on an ill-conditioned dense matrix (kappa ~ 1e6) using DenseLu<R, f32>.
        let m_ill = 32usize;
        let mut u_col = vec![0.0f64; m_ill * m_ill];
        for c in 0..m_ill {
            for r in 0..m_ill {
                u_col[r + c * m_ill] = if r == c {
                    // Geometrically graded diagonal spanning [1, 1e6].
                    10.0f64.powf(6.0 * (c as f64) / ((m_ill - 1) as f64))
                } else if r > c {
                    0.2 * det_val(8000 + (r * 41 + c) as u64)
                } else {
                    0.15 * det_val(8500 + (r * 41 + c) as u64)
                };
            }
        }
        let a_ill = DenseMatrix::from_col_major(client, m_ill, m_ill, &u_col).unwrap();
        let a_ill_f32 = libresparse::cast_dense::<R, f64, f32>(client, &a_ill);
        let mut dlu_f32 = DenseLu::<R, f32>::new();
        dlu_f32.factorize(client, &a_ill_f32).unwrap();

        let x_ill_true: Vec<f64> = (0..m_ill).map(|i| det_val(9100 + i as u64)).collect();
        let x_ill_dev = DeviceVec::from_slice(client, &x_ill_true);
        let mut b_ill = DeviceVec::zeros(client, m_ill);
        a_ill.apply(client, &x_ill_dev, &mut b_ill).unwrap();

        let mut x_gir = DeviceVec::zeros(client, m_ill);
        let gir_cfg = RefinementConfig {
            max_iters: 20,
            rtol: 1e-12,
            atol: 0.0,
        };
        let rep_gir = mixed_precision_gmres_ir_refine(
            client,
            &a_ill,
            &mut dlu_f32,
            &b_ill,
            &mut x_gir,
            &gir_cfg,
        )
        .expect("mixed_precision_gmres_ir_refine");
        assert!(rep_gir.converged, "GMRES-IR failed: {rep_gir:?}");
        assert!(rep_gir.relative_residual < 1e-11);
    }

    pub fn check_krylov_ext<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_krylov_ext_solvers::<R, F>(client);
    }
    #[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
    pub fn check_mixed_prec_lu_ldlt_gmres_ir<R: Runtime>(client: &ComputeClient<R>) {
        test_mixed_precision_refinement::<R>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn precond_and_krylov_core() {
                let client = $get_client;
                krylov_core_suite::check_precond_and_krylov::<$runtime, $float>(&client);
            }

            #[test]
            fn krylov_ext_lsqr_lsmr_fgmres_fcg_idrs() {
                let client = $get_client;
                krylov_ext_suite::check_krylov_ext::<$runtime, $float>(&client);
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

#[cfg(feature = "cuda")]
#[test]
fn cuda_mixed_precision_refinement() {
    use cubecl::Runtime;
    let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
    krylov_core_suite::check_mixed_prec_cholesky(&client);
    krylov_ext_suite::check_mixed_prec_lu_ldlt_gmres_ir(&client);
}

#[cfg(feature = "wgpu-spirv")]
#[test]
fn wgpu_spirv_mixed_precision_refinement() {
    let client = common::shared_wgpu_client();
    krylov_core_suite::check_mixed_prec_cholesky(&client);
    krylov_ext_suite::check_mixed_prec_lu_ldlt_gmres_ir(&client);
}
