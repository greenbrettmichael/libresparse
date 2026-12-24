//! Multi-backend integration tests for randomized Nyström low-rank approximation
//! (`nystrom_approx`, `nystrom_approx_csr`, `nystrom_approx_dense`) and the
//! Frangella–Tropp–Udell Nyström-PCG preconditioner (`NystromPreconditioner`,
//! `ShiftedOperator`, `nystrom_pcg_solve`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

use common::TestFloat;
use cubecl::prelude::*;
use libresparse::Transpose;
use libresparse::{
    CsrMatrix, DenseMatrix, DeviceVec, EigJob, IdentityPreconditioner, IterativeConfig,
    LibreSparseError, LinearOperator, NystromConfig, NystromPreconditioner, NystromSketch,
    Preconditioner, Result as CoreResult, ShiftedOperator, axpy, gemv, nystrom_approx,
    nystrom_approx_csr, nystrom_approx_dense, nystrom_pcg_solve, pcg_solve, syevd,
};

/// Deterministic host column-major low-rank SPSD matrix `A = V * diag(lambdas) * V^T`
/// where `V` (`n x r`) has orthonormal columns built via Modified Gram–Schmidt.
fn make_low_rank_spsd_host(n: usize, lambdas: &[f64], seed: u64) -> Vec<f64> {
    let r = lambdas.len();
    let mut state = seed;
    let mut next_f64 = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    };
    let mut v = vec![0.0f64; n * r];
    for col in 0..r {
        for row in 0..n {
            v[row + col * n] = next_f64();
        }
        // 2 passes of MGS for machine-precision orthonormality.
        for _ in 0..2 {
            for prev in 0..col {
                let mut dot = 0.0;
                for row in 0..n {
                    dot += v[row + prev * n] * v[row + col * n];
                }
                for row in 0..n {
                    v[row + col * n] -= dot * v[row + prev * n];
                }
            }
            let mut nrm = 0.0;
            for row in 0..n {
                nrm += v[row + col * n] * v[row + col * n];
            }
            let inv = 1.0 / nrm.sqrt();
            for row in 0..n {
                v[row + col * n] *= inv;
            }
        }
    }
    let mut a = vec![0.0f64; n * n];
    for c in 0..n {
        for row in 0..n {
            let mut acc = 0.0;
            for (j, &lam) in lambdas.iter().enumerate() {
                acc += lam * v[row + j * n] * v[c + j * n];
            }
            a[row + c * n] = acc;
        }
    }
    a
}

/// Deterministic 1D RBF kernel matrix `K_{ij} = exp(-(x_i - x_j)^2 / (2 * sigma^2))`.
fn make_rbf_kernel_host(n: usize, sigma: f64) -> Vec<f64> {
    let xs: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut k = vec![0.0f64; n * n];
    for c in 0..n {
        for r in 0..n {
            let d = xs[r] - xs[c];
            k[r + c * n] = (-d * d * inv_2s2).exp();
        }
    }
    k
}

/// 2D 5-point Poisson Laplacian on an `nx x ny` grid with optional high-contrast diagonal spikes
/// on the first `num_spikes` DOFs (classic SPD problem with outlier modes).
fn make_spiked_laplacian_csr<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    num_spikes: usize,
    spike_scale: f64,
) -> CsrMatrix<R, F> {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut vals = Vec::new();
    row_ptr.push(0i32);
    for gy in 0..ny {
        for gx in 0..nx {
            let row = gy * nx + gx;
            if gy > 0 {
                col_ind.push((row - nx) as i32);
                vals.push(F::from_f64(-1.0));
            }
            if gx > 0 {
                col_ind.push((row - 1) as i32);
                vals.push(F::from_f64(-1.0));
            }
            let mut diag = 4.0;
            if row < num_spikes {
                diag += spike_scale * ((num_spikes - row) as f64);
            }
            col_ind.push(row as i32);
            vals.push(F::from_f64(diag));
            if gx + 1 < nx {
                col_ind.push((row + 1) as i32);
                vals.push(F::from_f64(-1.0));
            }
            if gy + 1 < ny {
                col_ind.push((row + nx) as i32);
                vals.push(F::from_f64(-1.0));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &row_ptr, &col_ind, &vals).unwrap()
}

fn check_orthonormal<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    u: &DenseMatrix<R, F>,
    tol: f64,
) {
    let n = u.nrows();
    let k = u.ncols();
    let u_host: Vec<f64> = u
        .to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let mut err_sq = 0.0;
    for c in 0..k {
        for r in 0..k {
            let mut dot = 0.0;
            for i in 0..n {
                dot += u_host[i + r * n] * u_host[i + c * n];
            }
            let expected = if r == c { 1.0 } else { 0.0 };
            let diff = dot - expected;
            err_sq += diff * diff;
        }
    }
    let err = err_sq.sqrt();
    assert!(
        err < tol,
        "U^T U not orthonormal: ||U^T U - I||_F = {err:.3e} >= {tol:.3e}"
    );
}

fn frob_rel_err(a: &[f64], b: &[f64]) -> f64 {
    let num = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt();
    let den = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    num / den.max(1e-30)
}

/// 1. Exact low-rank SPSD recovery for both Gaussian and SRHT (power-of-2 and non-power-of-2 n).
fn check_exact_low_rank_gaussian_and_srht<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let lambdas: Vec<f64> = (0..10).map(|i| 100.0 * (0.65_f64).powi(i)).collect();
    let rank = lambdas.len();
    let (ortho_tol, recon_tol, eig_tol, apply_tol) = if F::is_f64() {
        (1e-11, 1e-10, 1e-10, 1e-11)
    } else {
        (1e-4, 2e-3, 2e-3, 1e-4)
    };

    for &n in &[128usize, 150usize] {
        let a_host = make_low_rank_spsd_host(n, &lambdas, 0x1234_5678 + n as u64);
        let a_vals: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_vals).unwrap();

        for &sketch in &[NystromSketch::Gaussian, NystromSketch::Srht] {
            let cfg = NystromConfig::new(rank)
                .with_oversampling(8)
                .with_sketch(sketch)
                .with_seed(42 + n as u64);
            let approx = nystrom_approx_dense(client, &a_dev, cfg).unwrap();

            assert_eq!(approx.nrows(), n);
            assert_eq!(approx.rank(), rank);
            check_orthonormal(client, &approx.eigenvectors, ortho_tol);

            // Eigenvalues match true spectrum in descending order.
            for (i, (&got, &want)) in approx
                .eigenvalues_host
                .iter()
                .zip(lambdas.iter())
                .enumerate()
            {
                let rel = (got - want).abs() / want;
                assert!(
                    rel < eig_tol,
                    "n={n} sketch={sketch:?} eig[{i}]: got={got}, want={want}, rel={rel:.3e}"
                );
            }

            // Reconstructed dense matrix matches A.
            let a_hat = approx.reconstruct_dense(client).unwrap();
            let a_hat_host: Vec<f64> = a_hat
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            let rel = frob_rel_err(&a_host, &a_hat_host);
            assert!(
                rel < recon_tol,
                "n={n} sketch={sketch:?} recon rel err = {rel:.3e} >= {recon_tol:.3e}"
            );

            // approx.apply(x) matches a_hat * x.
            let x_host: Vec<F> = (0..n)
                .map(|i| F::from_f64(((i as f64) * 0.37).sin()))
                .collect();
            let x_dev = DeviceVec::from_slice(client, &x_host);
            let mut y_approx = DeviceVec::<R, F>::uninit(client, n);
            let mut y_ref = DeviceVec::<R, F>::uninit(client, n);
            approx.apply(client, &x_dev, &mut y_approx).unwrap();
            gemv(
                client,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &a_hat,
                &x_dev,
                F::from_f64(0.0),
                &mut y_ref,
            )
            .unwrap();
            let ya: Vec<f64> = y_approx
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            let yr: Vec<f64> = y_ref
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            let apply_err = frob_rel_err(&yr, &ya);
            assert!(
                apply_err < apply_tol,
                "n={n} sketch={sketch:?} apply rel err = {apply_err:.3e}"
            );
        }
    }
}

/// 2. RBF kernel spectral decay accuracy vs exact `syevd` + power iteration improvement.
fn check_rbf_kernel_and_power_iters<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let n = 128;
    let k_host = make_rbf_kernel_host(n, 0.12);
    let k_vals: Vec<F> = k_host.iter().map(|&v| F::from_f64(v)).collect();
    let k_dev = DenseMatrix::from_col_major(client, n, n, &k_vals).unwrap();

    // Exact eigenvalues (ascending from syevd -> reverse for descending).
    let exact = syevd(client, EigJob::ValuesOnly, libresparse::Uplo::Lower, &k_dev).unwrap();
    let mut exact_desc: Vec<f64> = exact
        .eigenvalues
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    exact_desc.reverse();

    for &sketch in &[NystromSketch::Gaussian, NystromSketch::Srht] {
        let approx = nystrom_approx_dense(
            client,
            &k_dev,
            NystromConfig::new(24)
                .with_oversampling(8)
                .with_sketch(sketch)
                .with_seed(1337),
        )
        .unwrap();

        // Top 10 eigenvalues of smooth RBF kernel should be accurate to < 1e-4 (f32) / 1e-6 (f64).
        let eig_tol = if F::is_f64() { 1e-6 } else { 5e-4 };
        for (i, &exact_val) in exact_desc.iter().enumerate().take(10) {
            let rel = (approx.eigenvalues_host[i] - exact_val).abs() / exact_val;
            assert!(
                rel < eig_tol,
                "RBF {sketch:?} eig[{i}]: got={}, exact={exact_val}, rel={rel:.3e}",
                approx.eigenvalues_host[i],
            );
        }

        // Reconstruction error should be tiny since RBF spectrum decays exponentially.
        let k_hat = approx.reconstruct_dense(client).unwrap();
        let k_hat_host: Vec<f64> = k_hat
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let rel = frob_rel_err(&k_host, &k_hat_host);
        let recon_tol = if F::is_f64() { 1e-6 } else { 1e-3 };
        assert!(rel < recon_tol, "RBF {sketch:?} recon err = {rel:.3e}");
    }

    // Power-law slow decay: verify power_iters = 2 strictly improves reconstruction error over 0.
    let slow_lambdas: Vec<f64> = (1..=n).map(|i| 1.0 / (i as f64).powf(1.2)).collect();
    let s_host = make_low_rank_spsd_host(n, &slow_lambdas, 0xCAFE_BABE);
    let s_vals: Vec<F> = s_host.iter().map(|&v| F::from_f64(v)).collect();
    let s_dev = DenseMatrix::from_col_major(client, n, n, &s_vals).unwrap();

    let a0 = nystrom_approx_dense(
        client,
        &s_dev,
        NystromConfig::new(12).with_power_iters(0).with_seed(99),
    )
    .unwrap();
    let a2 = nystrom_approx_dense(
        client,
        &s_dev,
        NystromConfig::new(12).with_power_iters(2).with_seed(99),
    )
    .unwrap();
    let h0: Vec<f64> = a0
        .reconstruct_dense(client)
        .unwrap()
        .to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let h2: Vec<f64> = a2
        .reconstruct_dense(client)
        .unwrap()
        .to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let e0 = frob_rel_err(&s_host, &h0);
    let e2 = frob_rel_err(&s_host, &h2);
    assert!(
        e2 < e0,
        "power_iters=2 should improve slow-decay error: e2={e2:.3e} vs e0={e0:.3e}"
    );
}

/// 3. Explicit zero-shift on a rank-deficient matrix triggers eigendecomposition fallback safely.
fn check_zero_shift_rank_deficient_fallback<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let n = 96;
    let lambdas = [50.0, 20.0, 10.0, 5.0, 2.0, 1.0];
    let a_host = make_low_rank_spsd_host(n, &lambdas, 0xFACE_0001);
    let a_vals: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, n, n, &a_vals).unwrap();

    // Rank 14 > true rank 6 with shift = Some(0.0) -> B is singular of rank 6.
    let approx = nystrom_approx_dense(
        client,
        &a_dev,
        NystromConfig::new(14).with_shift(Some(0.0)).with_seed(777),
    )
    .unwrap();

    assert!(
        approx
            .eigenvalues_host
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
    );
    let tol = if F::is_f64() { 1e-9 } else { 2e-3 };
    for (i, &want) in lambdas.iter().enumerate() {
        let rel = (approx.eigenvalues_host[i] - want).abs() / want;
        assert!(rel < tol, "rank-deficient eig[{i}] rel={rel:.3e}");
    }
    let a_hat: Vec<f64> = approx
        .reconstruct_dense(client)
        .unwrap()
        .to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let rel = frob_rel_err(&a_host, &a_hat);
    assert!(rel < tol, "rank-deficient recon rel={rel:.3e}");
}

/// 4. Frangella–Tropp–Udell Nyström-PCG on ill-conditioned Kernel Ridge Regression `(K + mu*I)x = b`.
fn check_nystrom_pcg_kernel_ridge<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let n = 256;
    let k_host = make_rbf_kernel_host(n, 0.15);
    let k_vals: Vec<F> = k_host.iter().map(|&v| F::from_f64(v)).collect();
    let k_dev = DenseMatrix::from_col_major(client, n, n, &k_vals).unwrap();

    let (mu, tol) = if F::is_f64() {
        (1.0e-6, 1.0e-10)
    } else {
        (1.0e-4, 5.0e-5)
    };
    let op = ShiftedOperator::new(&k_dev, mu);

    // Plant known solution x_true and compute b = (K + mu I) x_true.
    let x_true_host: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).cos()).collect();
    let x_true_f: Vec<F> = x_true_host.iter().map(|&v| F::from_f64(v)).collect();
    let x_true_dev = DeviceVec::from_slice(client, &x_true_f);
    let mut b_dev = DeviceVec::<R, F>::uninit(client, n);
    op.apply(client, &x_true_dev, &mut b_dev).unwrap();

    let pcg_cfg = IterativeConfig {
        max_iters: 400,
        rtol: tol,
        ..Default::default()
    };

    // Baseline: unpreconditioned PCG.
    let mut x_unpre = DeviceVec::<R, F>::zeros(client, n);
    let rep_unpre = pcg_solve(
        client,
        &op,
        &IdentityPreconditioner,
        &b_dev,
        &mut x_unpre,
        &pcg_cfg,
    )
    .unwrap();

    // Nyström-PCG with both Gaussian and SRHT sketches.
    for &sketch in &[NystromSketch::Gaussian, NystromSketch::Srht] {
        let nys_cfg = NystromConfig::new(28).with_sketch(sketch).with_seed(2026);
        let precond = NystromPreconditioner::from_dense(client, &k_dev, mu, nys_cfg).unwrap();
        let d_eff = precond.effective_dimension();
        assert!(d_eff > 1.0 && d_eff < 28.0, "unexpected d_eff={d_eff}");

        let mut x_nys = DeviceVec::<R, F>::zeros(client, n);
        let rep_nys = pcg_solve(client, &op, &precond, &b_dev, &mut x_nys, &pcg_cfg).unwrap();
        assert!(
            rep_nys.converged,
            "Nyström-PCG ({sketch:?}) did not converge: iters={}, rel_res={:.3e}",
            rep_nys.iterations, rep_nys.relative_residual
        );
        assert!(
            rep_nys.iterations <= 20,
            "Nyström-PCG ({sketch:?}) took too many iterations: {} (unprecond={})",
            rep_nys.iterations,
            rep_unpre.iterations
        );
        assert!(
            rep_nys.iterations * 3 < rep_unpre.iterations.max(30),
            "Nyström-PCG ({sketch:?}) should beat unpreconditioned PCG dramatically: {} vs {}",
            rep_nys.iterations,
            rep_unpre.iterations
        );

        let x_got: Vec<f64> = x_nys
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let x_err = frob_rel_err(&x_true_host, &x_got);
        let sol_tol = if F::is_f64() { 1e-7 } else { 2e-2 };
        assert!(
            x_err < sol_tol,
            "Nyström-PCG ({sketch:?}) solution rel err = {x_err:.3e}"
        );
    }

    // One-call convenience helper `nystrom_pcg_solve`.
    let mut x_one = DeviceVec::<R, F>::zeros(client, n);
    let rep_one = nystrom_pcg_solve(
        client,
        &k_dev,
        mu,
        &b_dev,
        &mut x_one,
        NystromConfig::new(28).with_seed(2026),
        &pcg_cfg,
    )
    .unwrap();
    assert!(rep_one.converged && rep_one.iterations <= 20);
}

/// 5. Sparse CSR Nyström preconditioner, regularization sweep (`update_regularization`), and `mu = 0`.
fn check_sparse_csr_and_regularization_sweep<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let a = make_spiked_laplacian_csr::<R, F>(client, 16, 16, 8, 500.0);
    let n = a.nrows();
    let approx = nystrom_approx_csr(client, &a, NystromConfig::new(24).with_seed(101)).unwrap();
    assert!(approx.eigenvalues_host[0] > 1000.0);

    let mut precond = approx.into_preconditioner(client, 1.0e-1).unwrap();
    let x_true_host: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.11).sin() + 0.5).collect();
    let x_true_f: Vec<F> = x_true_host.iter().map(|&v| F::from_f64(v)).collect();
    let x_true_dev = DeviceVec::from_slice(client, &x_true_f);

    let tol = if F::is_f64() { 1e-10 } else { 1e-4 };
    let pcg_cfg = IterativeConfig {
        max_iters: 300,
        rtol: tol,
        ..Default::default()
    };

    // Sweep mu = 0.1, 1e-3, 0.0 (unshifted SPD!) reusing the SAME Nyström sketch!
    for &mu in &[1.0e-1, 1.0e-3, 0.0] {
        precond.update_regularization(client, mu).unwrap();
        assert!((precond.mu() - mu).abs() < 1e-15);

        let op = ShiftedOperator::new(&a, mu);
        let mut b = DeviceVec::<R, F>::uninit(client, n);
        op.apply(client, &x_true_dev, &mut b).unwrap();

        let mut x = DeviceVec::<R, F>::zeros(client, n);
        let rep = pcg_solve(client, &op, &precond, &b, &mut x, &pcg_cfg).unwrap();
        assert!(
            rep.converged,
            "CSR Nyström-PCG failed at mu={mu}: iters={}, rel_res={:.3e}",
            rep.iterations, rep.relative_residual
        );

        let x_got: Vec<f64> = x
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let err = frob_rel_err(&x_true_host, &x_got);
        let sol_tol = if F::is_f64() { 1e-8 } else { 1e-2 };
        assert!(err < sol_tol, "CSR Nyström-PCG err={err:.3e} at mu={mu}");
    }
}

/// Custom matrix-free SPD operator: `A x = V * (V^T x) + delta * x` (never forms n x n matrix).
struct MatrixFreeGramOp<R: Runtime, F: Float> {
    v: DenseMatrix<R, F>, // n x r
    delta: f64,
}

impl<R: Runtime, F: TestFloat> LinearOperator<R, F> for MatrixFreeGramOp<R, F> {
    fn nrows(&self) -> usize {
        self.v.nrows()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
        let r = self.v.ncols();
        let mut tmp = DeviceVec::<R, F>::uninit(client, r);
        gemv(
            client,
            Transpose::Trans,
            F::from_f64(1.0),
            &self.v,
            x,
            F::from_f64(0.0),
            &mut tmp,
        )?;
        gemv(
            client,
            Transpose::NoTrans,
            F::from_f64(1.0),
            &self.v,
            &tmp,
            F::from_f64(0.0),
            y,
        )?;
        if self.delta != 0.0 {
            axpy(client, F::from_f64(self.delta), x, y)?;
        }
        Ok(())
    }
}

/// 6. Matrix-free `LinearOperator` Nyström approximation, Nyström-PCG, and `apply_mat` consistency.
fn check_matrix_free_operator_and_apply_mat<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let n = 160;
    let r = 10;
    // Build V (n x r) with scaled columns so A = V V^T + 0.01 I has strong top-10 eigenvalues.
    let mut v_host = vec![0.0f64; n * r];
    for j in 0..r {
        let scale = 10.0 / ((j + 1) as f64);
        for i in 0..n {
            v_host[i + j * n] = scale * (((i + 1) * (j + 2)) as f64 * 0.13).sin();
        }
    }
    let v_f: Vec<F> = v_host.iter().map(|&x| F::from_f64(x)).collect();
    let v_dev = DenseMatrix::from_col_major(client, n, r, &v_f).unwrap();
    let op = MatrixFreeGramOp {
        v: v_dev,
        delta: 1.0e-2,
    };

    let approx = nystrom_approx(
        client,
        &op,
        NystromConfig::new(14)
            .with_sketch(NystromSketch::Srht)
            .with_seed(55),
    )
    .unwrap();
    assert_eq!(approx.nrows(), n);
    assert_eq!(approx.rank(), 14);
    assert!(approx.eigenvalues_host[0] > 100.0);

    let mu = 1.0e-3;
    let precond = approx.into_preconditioner(client, mu).unwrap();

    // Verify apply_mat matches column-by-column apply.
    let nrhs = 5;
    let r_host: Vec<F> = (0..(n * nrhs))
        .map(|i| F::from_f64(((i as f64) * 0.27).sin()))
        .collect();
    let r_mat = DenseMatrix::from_col_major(client, n, nrhs, &r_host).unwrap();
    let mut z_mat = DenseMatrix::<R, F>::uninit(client, n, nrhs);
    precond.apply_mat(client, &r_mat, &mut z_mat).unwrap();
    let z_mat_host: Vec<f64> = z_mat
        .to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();

    let mut z_col = DeviceVec::<R, F>::uninit(client, n);
    let mat_tol = if F::is_f64() { 1e-12 } else { 1e-5 };
    for j in 0..nrhs {
        let r_col = DeviceVec::from_slice(client, &r_host[j * n..(j + 1) * n]);
        precond.apply(client, &r_col, &mut z_col).unwrap();
        let zc: Vec<f64> = z_col
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let err = frob_rel_err(&zc, &z_mat_host[j * n..(j + 1) * n]);
        assert!(err < mat_tol, "apply_mat col {j} mismatch: {err:.3e}");
    }

    // Solve (op + mu*I)x = b with matrix-free Nyström-PCG.
    let shifted = ShiftedOperator::new(&op, mu);
    let x_true: Vec<F> = (0..n)
        .map(|i| F::from_f64(((i as f64) * 0.07).cos()))
        .collect();
    let x_true_dev = DeviceVec::from_slice(client, &x_true);
    let mut b = DeviceVec::<R, F>::uninit(client, n);
    shifted.apply(client, &x_true_dev, &mut b).unwrap();

    let mut x = DeviceVec::<R, F>::zeros(client, n);
    let rep = pcg_solve(
        client,
        &shifted,
        &precond,
        &b,
        &mut x,
        &IterativeConfig {
            max_iters: 100,
            rtol: if F::is_f64() { 1e-10 } else { 1e-4 },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        rep.converged && rep.iterations <= 15,
        "matrix-free Nyström-PCG: converged={}, iters={}",
        rep.converged,
        rep.iterations
    );
}

/// 7. Edge cases: zero matrix, full rank (`rank == n`), and invalid configurations.
fn check_edge_cases_and_validation<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    // Zero matrix: returns zero eigenvalues and identity preconditioner for mu > 0.
    let n = 32;
    let zero_mat = DenseMatrix::<R, F>::zeros(client, n, n);
    let approx = nystrom_approx_dense(client, &zero_mat, NystromConfig::new(8)).unwrap();
    assert!(approx.eigenvalues_host.iter().all(|&v| v == 0.0));
    assert_eq!(approx.tail_eigenvalue, 0.0);

    // mu == 0 on zero matrix must reject cleanly.
    let zero_approx2 = nystrom_approx_dense(client, &zero_mat, NystromConfig::new(8)).unwrap();
    assert!(matches!(
        zero_approx2.into_preconditioner(client, 0.0),
        Err(LibreSparseError::InvalidConfig(_))
    ));

    // mu > 0 on zero matrix acts as identity preconditioner.
    let pre = approx.into_preconditioner(client, 1.0).unwrap();
    let r_vals: Vec<F> = (0..n).map(|i| F::from_f64((i + 1) as f64)).collect();
    let r_dev = DeviceVec::from_slice(client, &r_vals);
    let mut z_dev = DeviceVec::<R, F>::uninit(client, n);
    pre.apply(client, &r_dev, &mut z_dev).unwrap();
    let z_host: Vec<f64> = z_dev
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let r_f64: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
    assert!(frob_rel_err(&r_f64, &z_host) < 1e-6);

    // Full rank (rank == n) on a small SPD matrix.
    let n_small = 16;
    let lams: Vec<f64> = (1..=n_small).rev().map(|i| i as f64).collect();
    let a_host = make_low_rank_spsd_host(n_small, &lams, 0xABCD);
    let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, n_small, n_small, &a_f).unwrap();
    let full = nystrom_approx_dense(client, &a_dev, NystromConfig::new(n_small)).unwrap();
    let full_hat: Vec<f64> = full
        .reconstruct_dense(client)
        .unwrap()
        .to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let full_tol = if F::is_f64() { 1e-10 } else { 1e-4 };
    assert!(frob_rel_err(&a_host, &full_hat) < full_tol);

    // Validation errors.
    assert!(matches!(
        nystrom_approx_dense(client, &a_dev, NystromConfig::new(0)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        nystrom_approx_dense(client, &a_dev, NystromConfig::new(n_small + 1)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        nystrom_approx_dense(client, &a_dev, NystromConfig::new(4).with_shift(Some(-1.0))),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        NystromPreconditioner::from_dense(client, &a_dev, -0.5, NystromConfig::new(4)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
}

backend_tests!(
    test_nystrom_exact_low_rank_gaussian_and_srht => check_exact_low_rank_gaussian_and_srht,
    test_nystrom_rbf_kernel_and_power_iters => check_rbf_kernel_and_power_iters,
    test_nystrom_zero_shift_rank_deficient_fallback => check_zero_shift_rank_deficient_fallback,
    test_nystrom_pcg_kernel_ridge => check_nystrom_pcg_kernel_ridge,
    test_nystrom_sparse_csr_and_regularization_sweep => check_sparse_csr_and_regularization_sweep,
    test_nystrom_matrix_free_operator_and_apply_mat => check_matrix_free_operator_and_apply_mat,
    test_nystrom_edge_cases_and_validation => check_edge_cases_and_validation,
);
