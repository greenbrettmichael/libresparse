//! Multi-backend integration tests for GPU stochastic trace and diagonal estimation
//! (`hutchpp_trace`, `hutchpp_trace_fun`, `hutchpp_trace_fun_with`, `hutchpp_trace_expmv`,
//! `xtrace`, `xtrace_diag`, `xtrace_diag_nonsym`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

use common::TestFloat;
use cubecl::prelude::*;
use libresparse::{
    CsrMatrix, CsrTransposePair, DenseMatrix, DeviceVec, EigJob, ExpmvConfig, HutchppConfig,
    LibreSparseError, LinearOperator, MatrixFunTraceConfig, MatrixFunction, ProbeDistribution,
    Result as CoreResult, XTraceConfig, expm, hutchpp_trace, hutchpp_trace_expmv,
    hutchpp_trace_fun, hutchpp_trace_fun_with, syevd, xtrace, xtrace_diag, xtrace_diag_nonsym,
};

/// Deterministic orthonormal `n x r` host matrix (column-major) via 2-pass MGS.
fn make_orthonormal_host(n: usize, r: usize, seed: u64) -> Vec<f64> {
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
    v
}

/// Deterministic symmetric matrix `A = V * diag(lambdas) * V^T` (column-major).
fn make_sym_spectral_host(n: usize, lambdas: &[f64], seed: u64) -> Vec<f64> {
    let r = lambdas.len();
    let v = make_orthonormal_host(n, r, seed);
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

/// Deterministic non-symmetric low-rank matrix `A = U * diag(sigmas) * V^T` (column-major).
fn make_nonsym_low_rank_host(n: usize, sigmas: &[f64], seed: u64) -> Vec<f64> {
    let r = sigmas.len();
    let u = make_orthonormal_host(n, r, seed);
    let v = make_orthonormal_host(n, r, seed.wrapping_add(0x1234_5678_9ABC_DEF0));
    let mut a = vec![0.0f64; n * n];
    for c in 0..n {
        for row in 0..n {
            let mut acc = 0.0;
            for (j, &sig) in sigmas.iter().enumerate() {
                acc += sig * u[row + j * n] * v[c + j * n];
            }
            a[row + c * n] = acc;
        }
    }
    a
}

/// Deterministic 1D RBF kernel matrix `K_{ij} = exp(-(x_i - x_j)^2 / (2 * sigma^2)) + shift * I`.
fn make_rbf_host(n: usize, sigma: f64, shift: f64) -> Vec<f64> {
    let xs: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut k = vec![0.0f64; n * n];
    for c in 0..n {
        for r in 0..n {
            let d = xs[r] - xs[c];
            let mut val = (-d * d * inv_2s2).exp();
            if r == c {
                val += shift;
            }
            k[r + c * n] = val;
        }
    }
    k
}

/// 2D 5-point SPD Laplacian + diagonal shift `shift * I` in CSR format.
fn make_laplacian_csr<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    shift: f64,
) -> (CsrMatrix<R, F>, Vec<f64>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut vals = Vec::new();
    let mut diag_exact = vec![0.0f64; n];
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
            let d = 4.0 + shift;
            diag_exact[row] = d;
            col_ind.push(row as i32);
            vals.push(F::from_f64(d));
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
    let csr = CsrMatrix::from_host(client, n, n, &row_ptr, &col_ind, &vals).unwrap();
    (csr, diag_exact)
}

fn host_diag(n: usize, a: &[f64]) -> Vec<f64> {
    (0..n).map(|i| a[i + i * n]).collect()
}

fn host_trace(n: usize, a: &[f64]) -> f64 {
    (0..n).map(|i| a[i + i * n]).sum()
}

fn vec_rel_err(exact: &[f64], est: &[f64]) -> f64 {
    let num: f64 = exact
        .iter()
        .zip(est.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let den: f64 = exact.iter().map(|&a| a * a).sum::<f64>().sqrt().max(1e-30);
    num / den
}

/// Custom matrix-free operator: `y = D * x + U * (Lambda * (U^T * x))` (diagonal + low-rank).
struct MatrixFreeDiagPlusLowRank<R: Runtime, F: Float> {
    n: usize,
    diag: Vec<f64>,
    u_dev: DenseMatrix<R, F>,
    lams: Vec<f64>,
}

impl<R: Runtime, F: TestFloat> LinearOperator<R, F> for MatrixFreeDiagPlusLowRank<R, F> {
    fn nrows(&self) -> usize {
        self.n
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> CoreResult<()> {
        let x_host: Vec<f64> = x
            .to_vec(client)?
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let u_host: Vec<f64> = self
            .u_dev
            .to_col_major_vec(client)?
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let r = self.lams.len();
        let mut coeffs = vec![0.0f64; r];
        for j in 0..r {
            let mut dot = 0.0;
            for i in 0..self.n {
                dot += u_host[i + j * self.n] * x_host[i];
            }
            coeffs[j] = self.lams[j] * dot;
        }
        let mut y_host = vec![F::from_f64(0.0); self.n];
        for i in 0..self.n {
            let mut acc = self.diag[i] * x_host[i];
            for (j, &c) in coeffs.iter().enumerate() {
                acc += u_host[i + j * self.n] * c;
            }
            y_host[i] = F::from_f64(acc);
        }
        let y_new = DeviceVec::from_slice(client, &y_host);
        y.copy_from(client, &y_new)
    }
}

// ============================================================================
// Test 1: Hutch++ exact low-rank (sym & nonsym) and variance reduction
// ============================================================================

fn check_hutchpp_exact_low_rank_and_variance_reduction<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
) {
    let n = 96;
    let r = 10;
    let lams: Vec<f64> = (0..r).map(|i| 10.0 * (0.7_f64).powi(i as i32)).collect();
    let a_sym = make_sym_spectral_host(n, &lams, 0x101);
    let exact_tr: f64 = lams.iter().sum();
    let a_f: Vec<F> = a_sym.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, n, n, &a_f).unwrap();

    let exact_tol = if F::is_f64() { 1e-10 } else { 1e-4 };
    for dist in [
        ProbeDistribution::Rademacher,
        ProbeDistribution::Gaussian,
        ProbeDistribution::Sphere,
    ] {
        let cfg = HutchppConfig::new(r + 4, 8).with_distribution(dist);
        let res = hutchpp_trace(client, &a_dev, &cfg).unwrap();
        let rel = (res.trace - exact_tr).abs() / exact_tr.abs();
        assert!(
            rel < exact_tol,
            "Hutch++ sym low-rank ({dist:?}) rel_err={rel:e} (got {}, exact {exact_tr})",
            res.trace
        );
        assert!(
            res.std_error < exact_tol * exact_tr.abs(),
            "Hutch++ sym low-rank ({dist:?}) std_error={:e} not ~0",
            res.std_error
        );
        assert_eq!(res.matvecs, 2 * (r + 4) + 8);
    }

    // Exact low-rank non-symmetric matrix: Hutch++ also recovers exact tr(A).
    let a_ns = make_nonsym_low_rank_host(n, &lams, 0x202);
    let exact_ns_tr = host_trace(n, &a_ns);
    let a_ns_f: Vec<F> = a_ns.iter().map(|&v| F::from_f64(v)).collect();
    let a_ns_dev = DenseMatrix::from_col_major(client, n, n, &a_ns_f).unwrap();
    let res_ns = hutchpp_trace(client, &a_ns_dev, &HutchppConfig::new(r + 4, 8)).unwrap();
    let ns_err = (res_ns.trace - exact_ns_tr).abs() / exact_tr.abs();
    assert!(
        ns_err < exact_tol,
        "Hutch++ nonsym low-rank err={ns_err:e} (got {}, exact {exact_ns_tr})",
        res_ns.trace
    );

    // Smooth decaying RBF kernel: Hutch++ beats plain Hutchinson at the same 60-matvec budget.
    let n_rbf = 128;
    let rbf = make_rbf_host(n_rbf, 0.15, 0.01);
    let exact_rbf_tr = host_trace(n_rbf, &rbf);
    let rbf_f: Vec<F> = rbf.iter().map(|&v| F::from_f64(v)).collect();
    let rbf_dev = DenseMatrix::from_col_major(client, n_rbf, n_rbf, &rbf_f).unwrap();

    let hpp = hutchpp_trace(client, &rbf_dev, &HutchppConfig::from_budget(60)).unwrap();
    let plain = hutchpp_trace(client, &rbf_dev, &HutchppConfig::new(0, 60)).unwrap();
    let hpp_err = (hpp.trace - exact_rbf_tr).abs() / exact_rbf_tr;
    let plain_err = (plain.trace - exact_rbf_tr).abs() / exact_rbf_tr;
    assert_eq!(hpp.matvecs, 60);
    assert_eq!(plain.matvecs, 60);
    assert!(
        hpp_err < 1e-3,
        "Hutch++ RBF rel_err={hpp_err:e} too large (got {}, exact {exact_rbf_tr})",
        hpp.trace
    );
    assert!(
        hpp.std_error < plain.std_error * 0.2,
        "Hutch++ SE ({:e}) should be << plain Hutchinson SE ({:e}); errs {hpp_err:e} vs {plain_err:e}",
        hpp.std_error,
        plain.std_error
    );
}

// ============================================================================
// Test 2: Hutch++ implicit matrix-function traces (SLQ & expmv)
// ============================================================================

fn check_hutchpp_matrix_function_slq_and_expmv<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
) {
    // 1. Dense SPD matrix with known eigenvalues (constructed spectrally so exact tr(f(A)) is known).
    // Keep all eigenvalues > 1.2 so ln(lambda) does not suffer severe positive/negative cancellation.
    let n = 64;
    let lams: Vec<f64> = (0..n)
        .map(|i| 1.25 + 8.0 * (-(i as f64) / 8.0).exp())
        .collect();
    let a_host = make_sym_spectral_host(n, &lams, 0x303);
    let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, n, n, &a_f).unwrap();

    let cfg = MatrixFunTraceConfig::with_dims(20, 20, 25);
    let funcs = [
        (MatrixFunction::Log, 3e-2),
        (MatrixFunction::Exp(0.2), 2e-2),
        (MatrixFunction::Inv, 5e-2),
        (MatrixFunction::Sqrt, 3e-2),
        (MatrixFunction::Pow(2.0), 2e-2),
        (MatrixFunction::Entropy, 4e-2),
    ];
    for (func, tol) in funcs {
        let exact: f64 = lams.iter().map(|&x| func.eval(x)).sum();
        let abs_sum: f64 = lams.iter().map(|&x| func.eval(x).abs()).sum();
        let res = hutchpp_trace_fun(client, &a_dev, func, &cfg).unwrap();
        let rel = (res.trace - exact).abs() / abs_sum.max(1.0);
        assert!(
            rel < tol,
            "hutchpp_trace_fun({func:?}) rel_err={rel:e} >= {tol:e} (got {}, exact {exact}, |sum|={abs_sum})",
            res.trace
        );
    }

    // Custom closure f(x) = 1 / (1 + x).
    let exact_custom: f64 = lams.iter().map(|&x| 1.0 / (1.0 + x)).sum();
    let res_custom = hutchpp_trace_fun_with(client, &a_dev, |x| 1.0 / (1.0 + x), &cfg).unwrap();
    let rel_custom = (res_custom.trace - exact_custom).abs() / exact_custom.abs();
    assert!(
        rel_custom < 5e-2,
        "hutchpp_trace_fun_with custom rel_err={rel_custom:e} (got {}, exact {exact_custom})",
        res_custom.trace
    );

    // 2. Sparse CSR 2D SPD Laplacian: logdet via Hutch++ SLQ vs exact syevd eigenvalues.
    let (lap_csr, _) = make_laplacian_csr::<R, F>(client, 8, 8, 1.0);
    let lap_dense = libresparse::csr_to_dense(client, &lap_csr).unwrap();
    let eig = syevd(
        client,
        EigJob::ValuesOnly,
        libresparse::Uplo::Lower,
        &lap_dense,
    )
    .unwrap();
    let lap_lams: Vec<f64> = eig
        .eigenvalues
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let exact_logdet: f64 = lap_lams.iter().map(|&x| x.ln()).sum();
    let res_logdet = hutchpp_trace_fun(
        client,
        &lap_csr,
        MatrixFunction::Log,
        &MatrixFunTraceConfig::with_dims(16, 20, 25),
    )
    .unwrap();
    let logdet_rel = (res_logdet.trace - exact_logdet).abs() / exact_logdet.abs();
    assert!(
        logdet_rel < 2e-2,
        "CSR Laplacian logdet rel_err={logdet_rel:e} (got {}, exact {exact_logdet})",
        res_logdet.trace
    );

    // 3. hutchpp_trace_expmv on symmetric AND non-symmetric matrices compared against dense expm.
    let n_exp = 32;
    let mut ns_host =
        make_nonsym_low_rank_host(n_exp, &[1.2, 0.9, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04], 0x404);
    // Add slight diagonal shift so exp(t A) has non-trivial full-rank + low-rank part.
    for i in 0..n_exp {
        ns_host[i + i * n_exp] -= 0.1;
    }
    let t = 0.5;
    let ns_scaled_f: Vec<F> = ns_host.iter().map(|&v| F::from_f64(t * v)).collect();
    let ns_scaled_dev = DenseMatrix::from_col_major(client, n_exp, n_exp, &ns_scaled_f).unwrap();
    let exp_exact_mat = expm(client, &ns_scaled_dev).unwrap();
    let exp_exact_host: Vec<f64> = exp_exact_mat
        .to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let exact_expm_tr = host_trace(n_exp, &exp_exact_host);

    let ns_f: Vec<F> = ns_host.iter().map(|&v| F::from_f64(v)).collect();
    let ns_dev = DenseMatrix::from_col_major(client, n_exp, n_exp, &ns_f).unwrap();
    let expmv_cfg = ExpmvConfig {
        krylov_dim: 16,
        tol: if F::is_f64() { 1e-9 } else { 1e-4 },
        ..Default::default()
    };
    let res_expmv = hutchpp_trace_expmv(
        client,
        &ns_dev,
        t,
        false,
        &expmv_cfg,
        &HutchppConfig::new(12, 20),
    )
    .unwrap();
    let expmv_rel = (res_expmv.trace - exact_expm_tr).abs() / exact_expm_tr.abs();
    assert!(
        expmv_rel < 8e-2,
        "hutchpp_trace_expmv nonsym rel_err={expmv_rel:e} (got {}, exact {exact_expm_tr}, se={:e})",
        res_expmv.trace,
        res_expmv.std_error
    );
    assert!(
        (res_expmv.trace - exact_expm_tr).abs() <= 3.5 * res_expmv.std_error + 1e-6,
        "hutchpp_trace_expmv nonsym error exceeds 3.5*SE"
    );
    assert!(res_expmv.matvecs > 0);
}

// ============================================================================
// Test 3: XTrace exact low-rank, exact c*I zero-variance, decaying & nonsym
// ============================================================================

fn check_xtrace_exact_low_rank_identity_and_nonsym<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
) {
    let exact_tol = if F::is_f64() { 1e-10 } else { 1e-4 };

    // 1. Exact low-rank symmetric matrix (r = 10 < s = 16) -> exact trace & ~0 SE.
    let n = 96;
    let r = 10;
    let lams: Vec<f64> = (0..r).map(|i| 12.0 * (0.75_f64).powi(i as i32)).collect();
    let a_host = make_sym_spectral_host(n, &lams, 0x505);
    let exact_tr: f64 = lams.iter().sum();
    let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, n, n, &a_f).unwrap();

    for dist in [
        ProbeDistribution::Sphere,
        ProbeDistribution::Gaussian,
        ProbeDistribution::Rademacher,
    ] {
        let res = xtrace(
            client,
            &a_dev,
            &XTraceConfig::new(16).with_distribution(dist),
        )
        .unwrap();
        let rel = (res.trace - exact_tr).abs() / exact_tr;
        assert!(
            rel < exact_tol,
            "XTrace low-rank ({dist:?}) rel_err={rel:e} (got {}, exact {exact_tr})",
            res.trace
        );
        assert_eq!(res.sketch_rank, r);
        assert_eq!(res.matvecs, 16 + r);
    }

    // 2. Scaled identity A = 3.5 * I -> Sphere & Gaussian XTrace achieve exact zero variance!
    let n_id = 128;
    let c_val = 3.5;
    let mut id_host = vec![F::from_f64(0.0); n_id * n_id];
    for i in 0..n_id {
        id_host[i + i * n_id] = F::from_f64(c_val);
    }
    let id_dev = DenseMatrix::from_col_major(client, n_id, n_id, &id_host).unwrap();
    let exact_id_tr = c_val * (n_id as f64);
    for dist in [ProbeDistribution::Sphere, ProbeDistribution::Gaussian] {
        let res = xtrace(
            client,
            &id_dev,
            &XTraceConfig::new(16).with_distribution(dist),
        )
        .unwrap();
        let rel = (res.trace - exact_id_tr).abs() / exact_id_tr;
        assert!(
            rel < exact_tol,
            "XTrace c*I ({dist:?}) rel_err={rel:e} (got {}, exact {exact_id_tr})",
            res.trace
        );
        assert!(
            res.std_error < exact_tol * exact_id_tr,
            "XTrace c*I ({dist:?}) SE={:e} not ~0",
            res.std_error
        );
    }

    // 3. Decaying RBF kernel: XTrace matches or beats Hutch++ at the same 60-matvec budget.
    let n_rbf = 128;
    let rbf = make_rbf_host(n_rbf, 0.15, 0.01);
    let exact_rbf_tr = host_trace(n_rbf, &rbf);
    let rbf_f: Vec<F> = rbf.iter().map(|&v| F::from_f64(v)).collect();
    let rbf_dev = DenseMatrix::from_col_major(client, n_rbf, n_rbf, &rbf_f).unwrap();
    let xt = xtrace(client, &rbf_dev, &XTraceConfig::from_budget(60)).unwrap();
    let xt_rel = (xt.trace - exact_rbf_tr).abs() / exact_rbf_tr;
    assert!(
        xt_rel < 1e-4,
        "XTrace RBF rel_err={xt_rel:e} too large (got {}, exact {exact_rbf_tr})",
        xt.trace
    );
    assert!(xt.matvecs <= 60);

    // 4. Non-symmetric exact low-rank matrix (r = 10 < s = 16) -> exact trace!
    let ns_lr_host = make_nonsym_low_rank_host(n, &lams, 0x606);
    let exact_ns_lr_tr = host_trace(n, &ns_lr_host);
    let ns_lr_f: Vec<F> = ns_lr_host.iter().map(|&v| F::from_f64(v)).collect();
    let ns_lr_dev = DenseMatrix::from_col_major(client, n, n, &ns_lr_f).unwrap();
    let xt_ns_lr = xtrace(client, &ns_lr_dev, &XTraceConfig::new(16)).unwrap();
    let ns_lr_rel = (xt_ns_lr.trace - exact_ns_lr_tr).abs() / exact_tr;
    assert!(
        ns_lr_rel < exact_tol,
        "XTrace nonsym low-rank rel_err={ns_lr_rel:e} (got {}, exact {exact_ns_lr_tr})",
        xt_ns_lr.trace
    );

    // 5. Full-rank non-symmetric low-rank + diagonal shift: XTrace recovers trace within ~2% and 3.5*SE.
    let mut ns_host = ns_lr_host;
    for i in 0..n {
        ns_host[i + i * n] += 2.0;
    }
    let exact_ns_tr = host_trace(n, &ns_host);
    let ns_f: Vec<F> = ns_host.iter().map(|&v| F::from_f64(v)).collect();
    let ns_dev = DenseMatrix::from_col_major(client, n, n, &ns_f).unwrap();
    let xt_ns = xtrace(client, &ns_dev, &XTraceConfig::new(24)).unwrap();
    let ns_rel = (xt_ns.trace - exact_ns_tr).abs() / exact_ns_tr.abs();
    assert!(
        ns_rel < 2e-2,
        "XTrace nonsym shifted rel_err={ns_rel:e} (got {}, exact {exact_ns_tr}, se={:e})",
        xt_ns.trace,
        xt_ns.std_error
    );
    assert!(
        (xt_ns.trace - exact_ns_tr).abs() <= 4.0 * xt_ns.std_error + 1e-6,
        "XTrace nonsym error exceeds 4*SE (err={:e}, se={:e})",
        (xt_ns.trace - exact_ns_tr).abs(),
        xt_ns.std_error
    );
}

// ============================================================================
// Test 4: XTrace+XDiag (symmetric, non-symmetric, CSR, and matrix-free)
// ============================================================================

fn check_xtrace_diag_sym_nonsym_and_matrix_free<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
) {
    let exact_tol = if F::is_f64() { 1e-10 } else { 1e-4 };

    // 1. Exact low-rank symmetric matrix -> exact trace AND exact diag!
    let n = 96;
    let r = 10;
    let lams: Vec<f64> = (0..r).map(|i| 8.0 * (0.8_f64).powi(i)).collect();
    let a_host = make_sym_spectral_host(n, &lams, 0x707);
    let exact_tr = host_trace(n, &a_host);
    let exact_diag = host_diag(n, &a_host);
    let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, n, n, &a_f).unwrap();

    let res = xtrace_diag(client, &a_dev, &XTraceConfig::for_diag(16)).unwrap();
    let est_diag: Vec<f64> = res
        .diag
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let est_se: Vec<f64> = res
        .diag_std_error
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let tr_rel = (res.trace - exact_tr).abs() / exact_tr;
    let diag_rel = vec_rel_err(&exact_diag, &est_diag);
    assert!(
        tr_rel < exact_tol,
        "xtrace_diag low-rank trace rel={tr_rel:e}"
    );
    assert!(
        diag_rel < exact_tol,
        "xtrace_diag low-rank diag rel={diag_rel:e}"
    );
    assert!(est_se.iter().all(|&v| v < exact_tol * exact_tr));

    // 2. Smooth RBF kernel: XDiag recovers diagonal accurately with moderate sample count.
    let n_rbf = 128;
    let rbf = make_rbf_host(n_rbf, 0.15, 0.05);
    let exact_rbf_diag = host_diag(n_rbf, &rbf);
    let exact_rbf_tr = host_trace(n_rbf, &rbf);
    let rbf_f: Vec<F> = rbf.iter().map(|&v| F::from_f64(v)).collect();
    let rbf_dev = DenseMatrix::from_col_major(client, n_rbf, n_rbf, &rbf_f).unwrap();
    let rbf_res = xtrace_diag(client, &rbf_dev, &XTraceConfig::for_diag(32)).unwrap();
    let rbf_diag: Vec<f64> = rbf_res
        .diag
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let rbf_diag_rel = vec_rel_err(&exact_rbf_diag, &rbf_diag);
    let rbf_tr_rel = (rbf_res.trace - exact_rbf_tr).abs() / exact_rbf_tr;
    assert!(
        rbf_diag_rel < 5e-2,
        "xtrace_diag RBF diag rel={rbf_diag_rel:e}"
    );
    assert!(
        rbf_tr_rel < 1e-2,
        "xtrace_diag RBF trace rel={rbf_tr_rel:e}"
    );

    // 3. Non-symmetric low-rank matrix (DenseMatrix & CsrTransposePair) via xtrace_diag_nonsym.
    let ns_host = make_nonsym_low_rank_host(n, &lams, 0x808);
    let ns_exact_diag = host_diag(n, &ns_host);
    let ns_exact_tr = host_trace(n, &ns_host);
    let ns_f: Vec<F> = ns_host.iter().map(|&v| F::from_f64(v)).collect();
    let ns_dev = DenseMatrix::from_col_major(client, n, n, &ns_f).unwrap();
    let ns_res = xtrace_diag_nonsym(client, &ns_dev, &XTraceConfig::for_diag(16)).unwrap();
    let ns_diag: Vec<f64> = ns_res
        .diag
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    assert!(
        vec_rel_err(&ns_exact_diag, &ns_diag) < exact_tol,
        "xtrace_diag_nonsym low-rank diag rel={:e}",
        vec_rel_err(&ns_exact_diag, &ns_diag)
    );
    assert!(
        (ns_res.trace - ns_exact_tr).abs() / exact_tr < exact_tol,
        "xtrace_diag_nonsym low-rank trace err"
    );

    // Non-symmetric sparse CSR via CsrTransposePair (asymmetric tridiagonal).
    let n_sp = 64;
    let mut rp = Vec::with_capacity(n_sp + 1);
    let mut ci = Vec::new();
    let mut vv = Vec::new();
    let mut sp_diag_exact = Vec::with_capacity(n_sp);
    rp.push(0i32);
    for i in 0..n_sp {
        if i > 0 {
            ci.push((i - 1) as i32);
            vv.push(F::from_f64(-0.3));
        }
        let d = 5.0 + 0.1 * (i as f64);
        sp_diag_exact.push(d);
        ci.push(i as i32);
        vv.push(F::from_f64(d));
        if i + 1 < n_sp {
            ci.push((i + 1) as i32);
            vv.push(F::from_f64(-0.8));
        }
        rp.push(ci.len() as i32);
    }
    let sp_csr = CsrMatrix::from_host(client, n_sp, n_sp, &rp, &ci, &vv).unwrap();
    let sp_pair = CsrTransposePair::new(client, sp_csr).unwrap();
    let sp_res = xtrace_diag_nonsym(client, &sp_pair, &XTraceConfig::for_diag(28)).unwrap();
    let sp_diag_est: Vec<f64> = sp_res
        .diag
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let sp_tr_exact: f64 = sp_diag_exact.iter().sum();
    assert!(
        (sp_res.trace - sp_tr_exact).abs() / sp_tr_exact < 5e-2,
        "CsrTransposePair nonsym trace got {}, exact {sp_tr_exact}",
        sp_res.trace
    );
    assert!(
        vec_rel_err(&sp_diag_exact, &sp_diag_est) < 0.2,
        "CsrTransposePair nonsym diag rel={:e}",
        vec_rel_err(&sp_diag_exact, &sp_diag_est)
    );

    // 4. Custom matrix-free LinearOperator: D + U * Lambda * U^T.
    let n_mf = 64;
    let r_mf = 6;
    let mf_diag: Vec<f64> = (0..n_mf).map(|i| 1.0 + 0.02 * (i as f64)).collect();
    let mf_lams = vec![20.0, 15.0, 10.0, 7.0, 5.0, 3.0];
    let mf_u_host = make_orthonormal_host(n_mf, r_mf, 0x909);
    let mf_u_f: Vec<F> = mf_u_host.iter().map(|&v| F::from_f64(v)).collect();
    let mf_op = MatrixFreeDiagPlusLowRank {
        n: n_mf,
        diag: mf_diag.clone(),
        u_dev: DenseMatrix::from_col_major(client, n_mf, r_mf, &mf_u_f).unwrap(),
        lams: mf_lams.clone(),
    };
    let mut mf_exact_diag = mf_diag.clone();
    for i in 0..n_mf {
        for (j, &lam) in mf_lams.iter().enumerate() {
            let uij = mf_u_host[i + j * n_mf];
            mf_exact_diag[i] += lam * uij * uij;
        }
    }
    let mf_exact_tr: f64 = mf_exact_diag.iter().sum();

    let mf_hpp = hutchpp_trace(client, &mf_op, &HutchppConfig::new(10, 24)).unwrap();
    let mf_xt = xtrace_diag(client, &mf_op, &XTraceConfig::for_diag(20)).unwrap();
    let mf_hpp_rel = (mf_hpp.trace - mf_exact_tr).abs() / mf_exact_tr;
    assert!(
        mf_hpp_rel < 4e-2,
        "Matrix-free Hutch++ rel_err={mf_hpp_rel:e} (got {}, exact {mf_exact_tr}, se={:e})",
        mf_hpp.trace,
        mf_hpp.std_error
    );
    let mf_xt_rel = (mf_xt.trace - mf_exact_tr).abs() / mf_exact_tr;
    assert!(
        mf_xt_rel < 4e-2,
        "Matrix-free XTrace rel_err={mf_xt_rel:e} (got {}, exact {mf_exact_tr}, se={:e})",
        mf_xt.trace,
        mf_xt.trace_std_error
    );
    assert!(
        (mf_xt.trace - mf_exact_tr).abs() <= 3.5 * mf_xt.trace_std_error + 1e-6,
        "Matrix-free XTrace error exceeds 3.5*SE"
    );
    let mf_diag_est: Vec<f64> = mf_xt
        .diag
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    assert!(
        vec_rel_err(&mf_exact_diag, &mf_diag_est) < 0.18,
        "Matrix-free XDiag rel={:e}",
        vec_rel_err(&mf_exact_diag, &mf_diag_est)
    );
}

// ============================================================================
// Test 5: Edge cases & config validation
// ============================================================================

fn check_trace_edge_cases_and_validation<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let exact_tol = if F::is_f64() { 1e-11 } else { 1e-5 };

    // 1. Exact fallback when sketch_dim >= n or num_samples >= n.
    let n = 16;
    let a_host = make_rbf_host(n, 0.25, 0.5);
    let exact_tr = host_trace(n, &a_host);
    let exact_diag = host_diag(n, &a_host);
    let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, n, n, &a_f).unwrap();

    let hpp_exact = hutchpp_trace(client, &a_dev, &HutchppConfig::new(n + 4, 4)).unwrap();
    assert_eq!(hpp_exact.matvecs, n);
    assert_eq!(hpp_exact.std_error, 0.0);
    assert!((hpp_exact.trace - exact_tr).abs() / exact_tr < exact_tol);

    let xt_exact = xtrace(client, &a_dev, &XTraceConfig::new(n + 2)).unwrap();
    assert_eq!(xt_exact.matvecs, n);
    assert_eq!(xt_exact.std_error, 0.0);
    assert!((xt_exact.trace - exact_tr).abs() / exact_tr < exact_tol);

    let xd_exact = xtrace_diag(client, &a_dev, &XTraceConfig::for_diag(n)).unwrap();
    assert_eq!(xd_exact.matvecs, n);
    assert_eq!(xd_exact.trace_std_error, 0.0);
    let xd_diag: Vec<f64> = xd_exact
        .diag
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    assert!(vec_rel_err(&exact_diag, &xd_diag) < exact_tol);

    // 2. Zero matrix -> exact zero trace, zero diag, sketch_rank == 0.
    let z_dev = DenseMatrix::<R, F>::zeros(client, 24, 24);
    let z_hpp = hutchpp_trace(client, &z_dev, &HutchppConfig::new(6, 6)).unwrap();
    assert_eq!(z_hpp.trace, 0.0);
    let z_xd = xtrace_diag(client, &z_dev, &XTraceConfig::for_diag(8)).unwrap();
    assert_eq!(z_xd.trace, 0.0);
    assert_eq!(z_xd.sketch_rank, 0);

    // 3. Validation errors.
    let empty = DenseMatrix::<R, F>::zeros(client, 0, 0);
    assert!(matches!(
        hutchpp_trace(client, &empty, &HutchppConfig::new(4, 4)),
        Err(LibreSparseError::EmptyInput(_))
    ));
    assert!(matches!(
        hutchpp_trace(client, &a_dev, &HutchppConfig::new(0, 0)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        xtrace(client, &a_dev, &XTraceConfig::new(0)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        hutchpp_trace_fun(
            client,
            &a_dev,
            MatrixFunction::Log,
            &MatrixFunTraceConfig::with_dims(4, 4, 0)
        ),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        hutchpp_trace_expmv(
            client,
            &a_dev,
            f64::NAN,
            true,
            &ExpmvConfig::default(),
            &HutchppConfig::new(4, 4)
        ),
        Err(LibreSparseError::InvalidConfig(_))
    ));

    // Non-square RectangularOperator rejected by xtrace_diag_nonsym.
    let rect = DenseMatrix::<R, F>::zeros(client, 16, 12);
    assert!(matches!(
        xtrace_diag_nonsym(client, &rect, &XTraceConfig::for_diag(4)),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));

    // Non-finite f(theta): Log of negative-definite matrix returns NumericalBreakdown.
    let mut neg_host = vec![F::from_f64(0.0); n * n];
    for i in 0..n {
        neg_host[i + i * n] = F::from_f64(-2.0);
    }
    let neg_dev = DenseMatrix::from_col_major(client, n, n, &neg_host).unwrap();
    assert!(matches!(
        hutchpp_trace_fun(
            client,
            &neg_dev,
            MatrixFunction::Log,
            &MatrixFunTraceConfig::with_dims(4, 4, 8)
        ),
        Err(LibreSparseError::NumericalBreakdown { .. })
    ));
}

backend_tests!(
    test_hutchpp_exact_low_rank_and_variance_reduction => check_hutchpp_exact_low_rank_and_variance_reduction,
    test_hutchpp_matrix_function_slq_and_expmv => check_hutchpp_matrix_function_slq_and_expmv,
    test_xtrace_exact_low_rank_identity_and_nonsym => check_xtrace_exact_low_rank_identity_and_nonsym,
    test_xtrace_diag_sym_nonsym_and_matrix_free => check_xtrace_diag_sym_nonsym_and_matrix_free,
    test_trace_edge_cases_and_validation => check_trace_edge_cases_and_validation,
);
