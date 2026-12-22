//! Comprehensive Tier 11 integration tests for `libresparse`:
//! - Pillar 1: Non-Symmetric Dense Eigensolver (`geev`), Real Schur (`gees`), and Blocked
//!   Householder Hessenberg Reduction (`gehrd` / `orghr`)
//! - Pillar 2: Blocked Dense Symmetric Indefinite Factorization (`sytrf` / `sytrs` / `sytrs_vec` /
//!   `sytrf_solve` / `sytrf_solve_mat` / `DenseLdlt`) with Bunch–Kaufman pivoting & exact `Inertia`
//! - Pillar 3: Low-Rank Cholesky Updates/Downdates (`cholupdate`, `cholupdate_rank_k`) & QR
//!   Updates (`qrupdate_rank1`, `qr_insert_col`, `qr_delete_col`, `qr_append_row`, `qr_delete_row`)
//! - Pillar 4: Variable-Size Batched BLAS/LAPACK (`VariableBatchedMatrix`, `gemm_vbatched`,
//!   `trsm_vbatched`, `potrf_vbatched`/`potrs_vbatched`, `getrf_vbatched`/`getrs_vbatched`,
//!   `geqrf_vbatched`/`ormqr_vbatched`/`qr_solve_vbatched`) & Strided-Batched Spectral Solvers
//!   (`syevd_strided_batched`, `gesvd_strided_batched`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::{
    BatchedDenseMatrix, DenseLdlt, DenseMatrix, DeviceVec, Diag, DirectSolver, EigJob, GeevJob,
    Inertia, SchurJob, Side, SvdJob, Transpose, UpdateSign, Uplo, VariableBatchedMatrix,
    cholupdate, cholupdate_rank_k, gees, geev, gehrd, gemm_vbatched, geqrf, geqrf_vbatched,
    gesvd_strided_batched, getrf_vbatched, getrs_vbatched, orghr, ormqr, ormqr_vbatched,
    potrf_uplo, potrf_vbatched, potrf_vbatched_device_status, potrs_vbatched, qr_append_row,
    qr_delete_col, qr_delete_row, qr_insert_col, qr_solve_vbatched, qrupdate_rank1,
    syevd_strided_batched, sytrf, sytrf_solve, sytrf_solve_mat, sytrs, sytrs_vec, trsm_vbatched,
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

fn matmul_col_major(m: usize, n: usize, k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for j in 0..n {
        for p in 0..k {
            let bpj = b[p + j * k];
            for i in 0..m {
                c[i + j * m] += a[i + p * m] * bpj;
            }
        }
    }
    c
}

fn transpose_col_major(m: usize, n: usize, a: &[f64]) -> Vec<f64> {
    let mut at = vec![0.0f64; n * m];
    for j in 0..n {
        for i in 0..m {
            at[j + i * n] = a[i + j * m];
        }
    }
    at
}

fn frob_norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn ortho_error_cols(m: usize, k: usize, q: &[f64]) -> f64 {
    let qt = transpose_col_major(m, k, q);
    let qtq = matmul_col_major(k, k, m, &qt, q);
    let mut err_sq = 0.0f64;
    for j in 0..k {
        for i in 0..k {
            let target = if i == j { 1.0 } else { 0.0 };
            let d = qtq[i + j * k] - target;
            err_sq += d * d;
        }
    }
    err_sq.sqrt()
}

fn dense_to_f64<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    m: &DenseMatrix<R, F>,
) -> Vec<f64> {
    m.to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(|x| x.to_f64_val())
        .collect()
}

fn vec_to_f64<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    v: &DeviceVec<R, F>,
) -> Vec<f64> {
    v.to_vec(client)
        .unwrap()
        .into_iter()
        .map(|x| x.to_f64_val())
        .collect()
}

fn make_random_dense<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    m: usize,
    n: usize,
    seed_base: u64,
) -> (DenseMatrix<R, F>, Vec<f64>) {
    let mut data_f64 = Vec::with_capacity(m * n);
    let mut data_f = Vec::with_capacity(m * n);
    for idx in 0..(m * n) {
        let v = det_val(seed_base.wrapping_add(idx as u64 * 17 + 3));
        data_f64.push(v);
        data_f.push(F::from_f64(v));
    }
    let mat = DenseMatrix::from_col_major(client, m, n, &data_f).unwrap();
    (mat, data_f64)
}

fn make_spd<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    n: usize,
    seed_base: u64,
    diag_shift: f64,
) -> (DenseMatrix<R, F>, Vec<f64>) {
    let mut b = vec![0.0f64; n * n];
    for (idx, v) in b.iter_mut().enumerate() {
        *v = det_val(seed_base + idx as u64 * 13 + 7) / (n as f64).sqrt();
    }
    let bt = transpose_col_major(n, n, &b);
    let mut a = matmul_col_major(n, n, n, &bt, &b);
    for i in 0..n {
        a[i + i * n] += diag_shift;
    }
    let af: Vec<F> = a.iter().map(|&v| F::from_f64(v)).collect();
    let mat = DenseMatrix::from_col_major(client, n, n, &af).unwrap();
    (mat, a)
}

// ============================================================================
// Pillar 1: gehrd / orghr / gees / geev
// ============================================================================

fn check_gehrd_gees_geev<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1.0e-11 } else { 2.0e-4 };

    // 1. GPU blocked gehrd + orghr on n = 100 (multi-panel nb = 32)
    {
        let n = 100;
        let (a_dev, a_f64) = make_random_dense::<R, F>(client, n, n, 1101);
        let h_res = gehrd(client, &a_dev).unwrap();
        let q_dev = orghr(client, &h_res).unwrap();

        let h_raw = dense_to_f64(client, &h_res.hessenberg);
        let q = dense_to_f64(client, &q_dev);
        // Extract upper Hessenberg H (zero below first subdiagonal).
        let mut h = vec![0.0f64; n * n];
        for j in 0..n {
            for i in 0..=(j + 1).min(n - 1) {
                h[i + j * n] = h_raw[i + j * n];
            }
        }
        let oerr = ortho_error_cols(n, n, &q);
        assert!(
            oerr < tol * (n as f64).sqrt(),
            "orghr orthogonality failed: {oerr}"
        );
        let qt = transpose_col_major(n, n, &q);
        let qh = matmul_col_major(n, n, n, &q, &h);
        let recon = matmul_col_major(n, n, n, &qh, &qt);
        let rel = frob_diff(&a_f64, &recon) / frob_norm(&a_f64);
        assert!(
            rel < tol * (n as f64).sqrt(),
            "gehrd reconstruction failed: {rel}"
        );
    }

    // 2. gees on small (n = 28) and large GPU-Hessenberg + multi-shift AED (n = 140)
    for &n in &[28usize, 140usize] {
        let (a_dev, a_f64) = make_random_dense::<R, F>(client, n, n, 2200 + n as u64);
        let schur = gees(client, &a_dev, SchurJob::SchurAndVectors).unwrap();
        let t = dense_to_f64(client, &schur.schur_form);
        let q = dense_to_f64(client, schur.schur_vectors.as_ref().unwrap());
        let wr = vec_to_f64(client, &schur.eigenvalues_re);
        let wi = vec_to_f64(client, &schur.eigenvalues_im);

        // Verify quasi-upper-triangular structure: zero strictly below first subdiagonal,
        // and no two consecutive nonzero subdiagonals.
        for j in 0..n {
            for i in (j + 2)..n {
                assert!(
                    t[i + j * n].abs() < tol,
                    "T[{i},{j}] = {} not zero (n={n})",
                    t[i + j * n]
                );
            }
        }
        let mut i = 0usize;
        while i + 2 < n {
            if t[(i + 1) + i * n].abs() > tol {
                assert!(
                    t[(i + 2) + (i + 1) * n].abs() < tol,
                    "consecutive subdiagonals nonzero at i={i} (n={n})"
                );
                i += 2;
            } else {
                i += 1;
            }
        }

        // Orthogonality & reconstruction A = Q T Q^T
        let oerr = ortho_error_cols(n, n, &q);
        assert!(
            oerr < tol * (n as f64),
            "gees Q ortho failed (n={n}): {oerr}"
        );
        let qt = transpose_col_major(n, n, &q);
        let q_t = matmul_col_major(n, n, n, &q, &t);
        let recon = matmul_col_major(n, n, n, &q_t, &qt);
        let rel = frob_diff(&a_f64, &recon) / frob_norm(&a_f64);
        assert!(
            rel < tol * (n as f64),
            "gees reconstruction failed (n={n}): {rel}"
        );

        // Trace check: sum(wr) == trace(A) and sum(wi) == 0 (conjugate pairs)
        let trace_a: f64 = (0..n).map(|k| a_f64[k + k * n]).sum();
        let sum_wr: f64 = wr.iter().sum();
        let sum_wi: f64 = wi.iter().sum();
        assert!(
            (trace_a - sum_wr).abs() < tol * (n as f64) * frob_norm(&a_f64).max(1.0),
            "gees trace mismatch (n={n}): {trace_a} vs {sum_wr}"
        );
        assert!(sum_wi.abs() < tol * (n as f64), "sum(wi) != 0: {sum_wi}");
    }

    // 2b. GPU-resident multi-shift Francis QR + AED (`n = 512 >= GPU_SCHUR_MIN_N`) for `gees` & `geev`
    {
        let n = 512usize;
        let (a_dev, a_f64) = make_random_dense::<R, F>(client, n, n, 2900);
        let schur = gees(client, &a_dev, SchurJob::SchurAndVectors).unwrap();
        let t = dense_to_f64(client, &schur.schur_form);
        let q_dev = schur.schur_vectors.as_ref().unwrap();
        let wr = vec_to_f64(client, &schur.eigenvalues_re);
        let wi = vec_to_f64(client, &schur.eigenvalues_im);

        // Quasi-upper-triangular structure: zero below first subdiagonal, no consecutive 2x2 subdiags.
        for j in 0..n {
            for i in (j + 2)..n {
                assert!(
                    t[i + j * n].abs() < tol,
                    "GPU gees T[{i},{j}] = {} not zero (n={n})",
                    t[i + j * n]
                );
            }
        }
        let mut i = 0usize;
        while i + 2 < n {
            if t[(i + 1) + i * n].abs() > tol {
                assert!(
                    t[(i + 2) + (i + 1) * n].abs() < tol,
                    "GPU gees consecutive subdiagonals nonzero at i={i} (n={n})"
                );
                i += 2;
            } else {
                i += 1;
            }
        }

        // Verify Q^T Q = I and Q T Q^T = A on GPU via BLAS-3 `gemm` (fast even in debug builds).
        let mut qtq_dev = DenseMatrix::<R, F>::zeros(client, n, n);
        libresparse::gemm(
            client,
            Transpose::Trans,
            Transpose::NoTrans,
            F::from_f64(1.0),
            q_dev,
            q_dev,
            F::from_f64(0.0),
            &mut qtq_dev,
        )
        .unwrap();
        let qtq = dense_to_f64(client, &qtq_dev);
        let mut oerr_sq = 0.0f64;
        for j in 0..n {
            for r in 0..n {
                let d = qtq[r + j * n] - if r == j { 1.0 } else { 0.0 };
                oerr_sq += d * d;
            }
        }
        let oerr = oerr_sq.sqrt();
        assert!(
            oerr < tol * (n as f64),
            "GPU gees Q orthogonality failed (n={n}): {oerr}"
        );

        let mut qt_prod = DenseMatrix::<R, F>::zeros(client, n, n);
        libresparse::gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::from_f64(1.0),
            q_dev,
            &schur.schur_form,
            F::from_f64(0.0),
            &mut qt_prod,
        )
        .unwrap();
        let mut recon_dev = DenseMatrix::<R, F>::zeros(client, n, n);
        libresparse::gemm(
            client,
            Transpose::NoTrans,
            Transpose::Trans,
            F::from_f64(1.0),
            &qt_prod,
            q_dev,
            F::from_f64(0.0),
            &mut recon_dev,
        )
        .unwrap();
        let recon = dense_to_f64(client, &recon_dev);
        let a_norm = frob_norm(&a_f64);
        let rel = frob_diff(&a_f64, &recon) / a_norm;
        assert!(
            rel < tol * (n as f64),
            "GPU gees reconstruction failed (n={n}): {rel}"
        );
        let trace_a: f64 = (0..n).map(|k| a_f64[k + k * n]).sum();
        let sum_wr: f64 = wr.iter().sum();
        let sum_wi: f64 = wi.iter().sum();
        assert!(
            (trace_a - sum_wr).abs() < tol * (n as f64) * a_norm,
            "GPU gees trace mismatch (n={n}): {trace_a} vs {sum_wr}"
        );
        assert!(sum_wi.abs() < tol * (n as f64), "GPU gees sum(wi) != 0: {sum_wi}");

        // Verify GPU `geev` (eigenvalues-only + right eigenvectors) on n = 512.
        let ev_only = geev(client, &a_dev, GeevJob::None, GeevJob::None).unwrap();
        let ev_wr = vec_to_f64(client, &ev_only.eigenvalues_re);
        let ev_sum_wr: f64 = ev_wr.iter().sum();
        assert!(
            (trace_a - ev_sum_wr).abs() < tol * (n as f64) * a_norm,
            "GPU geev (vals-only) trace mismatch (n={n}): {trace_a} vs {ev_sum_wr}"
        );

        let ev_vr = geev(client, &a_dev, GeevJob::None, GeevJob::Compute).unwrap();
        let vr_dev = ev_vr.right_eigenvectors.as_ref().unwrap();
        let mut avr_dev = DenseMatrix::<R, F>::zeros(client, n, n);
        libresparse::gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::from_f64(1.0),
            &a_dev,
            vr_dev,
            F::from_f64(0.0),
            &mut avr_dev,
        )
        .unwrap();
        let avr = dense_to_f64(client, &avr_dev);
        let vr = dense_to_f64(client, vr_dev);
        let g_wr = vec_to_f64(client, &ev_vr.eigenvalues_re);
        let g_wi = vec_to_f64(client, &ev_vr.eigenvalues_im);
        let ev_tol = if F::is_f64() {
            1.0e-10 * (n as f64)
        } else {
            2.0e-3 * (n as f64).sqrt()
        };
        let mut j = 0usize;
        while j < n {
            if g_wi[j] == 0.0 {
                let mut err_sq = 0.0;
                for r in 0..n {
                    let d = avr[r + j * n] - g_wr[j] * vr[r + j * n];
                    err_sq += d * d;
                }
                let rel_j = err_sq.sqrt() / a_norm;
                assert!(
                    rel_j < ev_tol,
                    "GPU geev real right eigenpair {j} residual too large (n={n}): {rel_j}"
                );
                j += 1;
            } else {
                let mut err_sq = 0.0;
                for r in 0..n {
                    let lv_re = g_wr[j] * vr[r + j * n] - g_wi[j] * vr[r + (j + 1) * n];
                    let lv_im = g_wr[j] * vr[r + (j + 1) * n] + g_wi[j] * vr[r + j * n];
                    err_sq += (avr[r + j * n] - lv_re).powi(2)
                        + (avr[r + (j + 1) * n] - lv_im).powi(2);
                }
                let rel_j = err_sq.sqrt() / a_norm;
                assert!(
                    rel_j < ev_tol,
                    "GPU geev complex right eigenpair {j} residual too large (n={n}): {rel_j}"
                );
                j += 2;
            }
        }
    }

    // 3. geev left & right eigenvectors on well-conditioned, non-normal, and badly-scaled matrices
    for &(n, scaled) in &[(24usize, false), (24usize, true), (128usize, false)] {
        let mut a_f64 = vec![0.0f64; n * n];
        for j in 0..n {
            for i in 0..n {
                let mut v = det_val(3300 + (i * n + j) as u64 * 19 + n as u64);
                if scaled {
                    // Badly scaled similarity transform D A D^{-1} testing Parlett-Reinsch balancing!
                    let si = 2.0f64.powi(((i % 7) as i32) * 2 - 6);
                    let sj = 2.0f64.powi(((j % 7) as i32) * 2 - 6);
                    v *= si / sj;
                }
                a_f64[i + j * n] = v;
            }
        }
        let af: Vec<F> = a_f64.iter().map(|&v| F::from_f64(v)).collect();
        let a_dev = DenseMatrix::from_col_major(client, n, n, &af).unwrap();
        let res = geev(client, &a_dev, GeevJob::Compute, GeevJob::Compute).unwrap();

        let wr = vec_to_f64(client, &res.eigenvalues_re);
        let wi = vec_to_f64(client, &res.eigenvalues_im);
        let vr = dense_to_f64(client, res.right_eigenvectors.as_ref().unwrap());
        let vl = dense_to_f64(client, res.left_eigenvectors.as_ref().unwrap());
        let a_norm = frob_norm(&a_f64).max(1.0);
        let ev_tol = if F::is_f64() {
            1.0e-10 * (n as f64)
        } else if scaled {
            5.0e-3 * (n as f64).sqrt()
        } else {
            1.0e-3 * (n as f64).sqrt()
        };

        // Check right eigenvectors: A v_R = lambda v_R
        let mut j = 0usize;
        while j < n {
            if wi[j] == 0.0 {
                let mut err_sq = 0.0;
                for i in 0..n {
                    let mut av = 0.0;
                    for k in 0..n {
                        av += a_f64[i + k * n] * vr[k + j * n];
                    }
                    let d = av - wr[j] * vr[i + j * n];
                    err_sq += d * d;
                }
                let rel = err_sq.sqrt() / a_norm;
                assert!(
                    rel < ev_tol,
                    "geev real right eigenpair {j} residual too large (n={n}, scaled={scaled}): {rel}"
                );
                j += 1;
            } else {
                // Complex conjugate pair (j, j+1): v = vr[:, j] + i * vr[:, j+1]
                let mut err_sq = 0.0;
                for i in 0..n {
                    let mut av_re = 0.0;
                    let mut av_im = 0.0;
                    for k in 0..n {
                        av_re += a_f64[i + k * n] * vr[k + j * n];
                        av_im += a_f64[i + k * n] * vr[k + (j + 1) * n];
                    }
                    let lv_re = wr[j] * vr[i + j * n] - wi[j] * vr[i + (j + 1) * n];
                    let lv_im = wr[j] * vr[i + (j + 1) * n] + wi[j] * vr[i + j * n];
                    err_sq += (av_re - lv_re).powi(2) + (av_im - lv_im).powi(2);
                }
                let rel = err_sq.sqrt() / a_norm;
                assert!(
                    rel < ev_tol,
                    "geev complex right eigenpair {j} residual too large (n={n}, scaled={scaled}): {rel}"
                );
                j += 2;
            }
        }

        // Check left eigenvectors: v_L^H A = lambda v_L^H  <=>  A^T conj(v_L) = lambda conj(v_L)
        let mut j = 0usize;
        while j < n {
            if wi[j] == 0.0 {
                let mut err_sq = 0.0;
                for i in 0..n {
                    let mut atv = 0.0;
                    for k in 0..n {
                        atv += a_f64[k + i * n] * vl[k + j * n];
                    }
                    let d = atv - wr[j] * vl[i + j * n];
                    err_sq += d * d;
                }
                let rel = err_sq.sqrt() / a_norm;
                assert!(
                    rel < ev_tol,
                    "geev real left eigenpair {j} residual too large (n={n}, scaled={scaled}): {rel}"
                );
                j += 1;
            } else {
                // v_L = u + i w => conj(v_L) = u - i w; A^T (u - i w) = (wr + i wi)(u - i w)
                // Re: A^T u = wr * u + wi * w
                // Im: -A^T w = wi * u - wr * w  =>  A^T w = wr * w - wi * u
                let mut err_sq = 0.0;
                for i in 0..n {
                    let mut atu = 0.0;
                    let mut atw = 0.0;
                    for k in 0..n {
                        atu += a_f64[k + i * n] * vl[k + j * n];
                        atw += a_f64[k + i * n] * vl[k + (j + 1) * n];
                    }
                    let r_re = atu - (wr[j] * vl[i + j * n] + wi[j] * vl[i + (j + 1) * n]);
                    let r_im = atw - (wr[j] * vl[i + (j + 1) * n] - wi[j] * vl[i + j * n]);
                    err_sq += r_re * r_re + r_im * r_im;
                }
                let rel = err_sq.sqrt() / a_norm;
                assert!(
                    rel < ev_tol,
                    "geev complex left eigenpair {j} residual too large (n={n}, scaled={scaled}): {rel}"
                );
                j += 2;
            }
        }
    }
}

// ============================================================================
// Pillar 2: sytrf / sytrs / DenseLdlt
// ============================================================================

fn check_sytrf_and_dense_ldlt<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1.0e-11 } else { 5.0e-4 };

    // 1. Multi-panel KKT saddle-point matrix (n = 140: 90 positive, 50 negative, ZERO bottom-right block
    //    forcing extensive 2x2 Bunch-Kaufman pivots!) tested for BOTH Uplo::Lower and Uplo::Upper!
    let n_pos = 90usize;
    let n_neg = 50usize;
    let n = n_pos + n_neg;
    let mut kkt = vec![0.0f64; n * n];
    // Top-left SPD block H (n_pos x n_pos)
    for j in 0..n_pos {
        for i in 0..n_pos {
            let v = if i == j {
                5.0 + 0.01 * (i as f64)
            } else {
                0.02 * det_val(4400 + (i.min(j) * n + i.max(j)) as u64)
            };
            kkt[i + j * n] = v;
        }
    }
    // Off-diagonal constraint block B (n_neg x n_pos) with full row rank, bottom-right block = 0!
    for r in 0..n_neg {
        for c in 0..n_pos {
            let v = if c == r {
                2.5
            } else {
                0.05 * det_val(5500 + (r * n_pos + c) as u64)
            };
            kkt[(n_pos + r) + c * n] = v;
            kkt[c + (n_pos + r) * n] = v;
        }
    }
    let kkt_f: Vec<F> = kkt.iter().map(|&v| F::from_f64(v)).collect();
    let kkt_dev = DenseMatrix::from_col_major(client, n, n, &kkt_f).unwrap();

    // Multi-RHS ground truth B = A * X_true
    let nrhs = 12usize;
    let mut x_true = vec![0.0f64; n * nrhs];
    for (idx, v) in x_true.iter_mut().enumerate() {
        *v = det_val(6600 + idx as u64 * 11);
    }
    let b_f64 = matmul_col_major(n, nrhs, n, &kkt, &x_true);
    let b_f: Vec<F> = b_f64.iter().map(|&v| F::from_f64(v)).collect();
    let b_dev = DenseMatrix::from_col_major(client, n, nrhs, &b_f).unwrap();

    for &uplo in &[Uplo::Lower, Uplo::Upper] {
        let mut fac = kkt_dev.clone_device(client);
        let piv = sytrf(client, uplo, &mut fac).unwrap();
        assert_eq!(
            piv.inertia(),
            Inertia {
                positive: n_pos,
                negative: n_neg,
                zero: 0,
            },
            "KKT inertia mismatch for {uplo:?}"
        );
        assert!(!piv.is_singular());

        let mut x_mat = b_dev.clone_device(client);
        sytrs(client, uplo, &fac, &piv, &mut x_mat).unwrap();
        let x_got = dense_to_f64(client, &x_mat);
        let rel = frob_diff(&x_got, &x_true) / frob_norm(&x_true);
        assert!(
            rel < tol * (n as f64),
            "sytrs multi-RHS failed ({uplo:?}): {rel}"
        );

        // Single-RHS via sytrs_vec & sytrf_solve & DenseLdlt DirectSolver trait
        let b0_f: Vec<F> = b_f[..n].to_vec();
        let b0_dev = DeviceVec::from_slice(client, &b0_f);
        let mut x0_dev = b0_dev.clone_device(client);
        sytrs_vec(client, uplo, &fac, &piv, &mut x0_dev).unwrap();
        let x0_got = vec_to_f64(client, &x0_dev);
        let rel0 = frob_diff(&x0_got, &x_true[..n]) / frob_norm(&x_true[..n]);
        assert!(rel0 < tol * (n as f64), "sytrs_vec failed ({uplo:?}): {rel0}");

        let (x_conv, in_conv) = sytrf_solve(client, uplo, &kkt_dev, &b0_dev).unwrap();
        assert_eq!(in_conv, piv.inertia());
        let rel_c = frob_diff(&vec_to_f64(client, &x_conv), &x_true[..n]) / frob_norm(&x_true[..n]);
        assert!(rel_c < tol * (n as f64), "sytrf_solve failed ({uplo:?}): {rel_c}");

        let (xm_conv, _) = sytrf_solve_mat(client, uplo, &kkt_dev, &b_dev).unwrap();
        let rel_m = frob_diff(&dense_to_f64(client, &xm_conv), &x_true) / frob_norm(&x_true);
        assert!(rel_m < tol * (n as f64), "sytrf_solve_mat failed ({uplo:?}): {rel_m}");

        let mut solver = DenseLdlt::factorize_new(client, uplo, &kkt_dev).unwrap();
        assert_eq!(solver.inertia(), piv.inertia());
        let mut x_trait = DeviceVec::<R, F>::zeros(client, n);
        solver.solve(client, &b0_dev, &mut x_trait).unwrap();
        let rel_t = frob_diff(&vec_to_f64(client, &x_trait), &x_true[..n]) / frob_norm(&x_true[..n]);
        assert!(rel_t < tol * (n as f64), "DenseLdlt::solve failed ({uplo:?}): {rel_t}");
    }

    // 1b. Pure zero-diagonal symmetric indefinite matrix (n = 80) forcing 2x2 pivots in BOTH Lower & Upper!
    {
        let m = 80usize;
        let half = m / 2;
        let mut z_f64 = vec![0.0f64; m * m];
        for r in 0..half {
            for c in 0..half {
                let v = if r == c {
                    3.0
                } else {
                    0.05 * det_val(6800 + (r * half + c) as u64)
                };
                z_f64[(half + r) + c * m] = v;
                z_f64[c + (half + r) * m] = v;
            }
        }
        let zf: Vec<F> = z_f64.iter().map(|&v| F::from_f64(v)).collect();
        let z_dev = DenseMatrix::from_col_major(client, m, m, &zf).unwrap();
        let xt: Vec<f64> = (0..m).map(|i| det_val(6900 + i as u64)).collect();
        let bt = matmul_col_major(m, 1, m, &z_f64, &xt);
        let bt_dev = DeviceVec::from_slice(client, &bt.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            let mut fac = z_dev.clone_device(client);
            let piv = sytrf(client, uplo, &mut fac).unwrap();
            assert_eq!(
                piv.inertia(),
                Inertia {
                    positive: half,
                    negative: half,
                    zero: 0,
                },
                "zero-diag inertia mismatch ({uplo:?})"
            );
            assert!(
                piv.ipiv().iter().any(|&p| p < 0),
                "expected 2x2 pivots on zero-diag matrix ({uplo:?})"
            );
            let mut x_out = bt_dev.clone_device(client);
            sytrs_vec(client, uplo, &fac, &piv, &mut x_out).unwrap();
            let rel = frob_diff(&vec_to_f64(client, &x_out), &xt) / frob_norm(&xt);
            assert!(rel < tol * (m as f64), "zero-diag sytrs_vec failed ({uplo:?}): {rel}");
        }
    }

    // 2. Singular matrix detection & exact zero-inertia count
    {
        let m = 16usize;
        let mut s_f64 = vec![0.0f64; m * m];
        for i in 0..m {
            s_f64[i + i * m] = if i < 6 {
                3.0
            } else if i < 11 {
                -2.0
            } else {
                0.0
            };
        }
        let sf: Vec<F> = s_f64.iter().map(|&v| F::from_f64(v)).collect();
        let mut s_dev = DenseMatrix::from_col_major(client, m, m, &sf).unwrap();
        let piv = sytrf(client, Uplo::Lower, &mut s_dev).unwrap();
        assert!(piv.is_singular());
        assert_eq!(piv.first_zero_pivot(), 12);
        assert_eq!(
            piv.inertia(),
            Inertia {
                positive: 6,
                negative: 5,
                zero: 5,
            }
        );
        let mut rhs = DeviceVec::<R, F>::from_slice(client, &vec![F::from_f64(1.0); m]);
        assert!(sytrs_vec(client, Uplo::Lower, &s_dev, &piv, &mut rhs).is_err());
    }
}

// ============================================================================
// Pillar 3: Cholesky & QR Low-Rank Updates
// ============================================================================

fn check_rank_updates<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1.0e-11 } else { 5.0e-4 };

    // 1. cholupdate (Lower & Upper, Update & Downdate) + cholupdate_rank_k
    let n = 140usize;
    let (a_dev, a_f64) = make_spd::<R, F>(client, n, 7701, 10.0);
    let x_f64: Vec<f64> = (0..n).map(|i| 0.15 * det_val(7800 + i as u64)).collect();
    let x_f: Vec<F> = x_f64.iter().map(|&v| F::from_f64(v)).collect();
    let x_dev = DeviceVec::from_slice(client, &x_f);

    for &uplo in &[Uplo::Lower, Uplo::Upper] {
        let mut fac = a_dev.clone_device(client);
        potrf_uplo(client, uplo, &mut fac).unwrap();

        // Rank-1 update: A + x x^T
        cholupdate(client, uplo, &mut fac, &x_dev, UpdateSign::Update).unwrap();
        let f_up = dense_to_f64(client, &fac);
        let recon_up = reconstruct_chol(n, uplo, &f_up);
        let mut target_up = a_f64.clone();
        for j in 0..n {
            for i in 0..n {
                target_up[i + j * n] += x_f64[i] * x_f64[j];
            }
        }
        let rel_up = frob_diff(&recon_up, &target_up) / frob_norm(&target_up);
        assert!(
            rel_up < tol * (n as f64).sqrt(),
            "cholupdate Update failed ({uplo:?}): {rel_up}"
        );

        // Rank-1 downdate back to A!
        cholupdate(client, uplo, &mut fac, &x_dev, UpdateSign::Downdate).unwrap();
        let f_dn = dense_to_f64(client, &fac);
        let recon_dn = reconstruct_chol(n, uplo, &f_dn);
        let rel_dn = frob_diff(&recon_dn, &a_f64) / frob_norm(&a_f64);
        assert!(
            rel_dn < tol * (n as f64),
            "cholupdate Downdate failed ({uplo:?}): {rel_dn}"
        );

        // Non-SPD downdate must error cleanly
        let huge_f: Vec<F> = (0..n).map(|_| F::from_f64(100.0)).collect();
        let huge_dev = DeviceVec::from_slice(client, &huge_f);
        let mut fac_bad = fac.clone_device(client);
        assert!(cholupdate(client, uplo, &mut fac_bad, &huge_dev, UpdateSign::Downdate).is_err());

        // Rank-k update + downdate (k = 6)
        let k = 6usize;
        let (v_dev, v_f64) = make_random_dense::<R, F>(client, n, k, 7900);
        let mut fac_k = fac.clone_device(client);
        cholupdate_rank_k(client, uplo, &mut fac_k, &v_dev, UpdateSign::Update).unwrap();
        let vt = transpose_col_major(n, k, &v_f64);
        let vvt = matmul_col_major(n, n, k, &v_f64, &vt);
        let target_k: Vec<f64> = a_f64.iter().zip(vvt.iter()).map(|(a, b)| a + b).collect();
        let recon_k = reconstruct_chol(n, uplo, &dense_to_f64(client, &fac_k));
        let rel_k = frob_diff(&recon_k, &target_k) / frob_norm(&target_k);
        assert!(
            rel_k < tol * (n as f64),
            "cholupdate_rank_k Update failed ({uplo:?}): {rel_k}"
        );

        cholupdate_rank_k(client, uplo, &mut fac_k, &v_dev, UpdateSign::Downdate).unwrap();
        let recon_k0 = reconstruct_chol(n, uplo, &dense_to_f64(client, &fac_k));
        let rel_k0 = frob_diff(&recon_k0, &a_f64) / frob_norm(&a_f64);
        assert!(
            rel_k0 < tol * (n as f64),
            "cholupdate_rank_k Downdate failed ({uplo:?}): {rel_k0}"
        );
    }

    // 2. QR updates: qrupdate_rank1, qr_insert_col, qr_delete_col, qr_append_row, qr_delete_row
    //    Test BOTH full Q (m x m) and thin Q (m x n) on rectangular m = 96, n = 48!
    let m = 96usize;
    let n_qr = 48usize;
    let (a_qr_dev, a_qr_f64) = make_random_dense::<R, F>(client, m, n_qr, 8100);
    let mut qr_raw = a_qr_dev.clone_device(client);
    let tau = geqrf(client, &mut qr_raw).unwrap();
    let qr_raw_f64 = dense_to_f64(client, &qr_raw);

    // Build explicit full Q (m x m) and R_full (m x n)
    let mut eye_m = vec![F::from_f64(0.0); m * m];
    for i in 0..m {
        eye_m[i + i * m] = F::from_f64(1.0);
    }
    let mut q_full = DenseMatrix::from_col_major(client, m, m, &eye_m).unwrap();
    ormqr(client, Transpose::NoTrans, &qr_raw, &tau, &mut q_full).unwrap();
    let mut r_full_f = vec![F::from_f64(0.0); m * n_qr];
    for j in 0..n_qr {
        for i in 0..=j {
            r_full_f[i + j * m] = F::from_f64(qr_raw_f64[i + j * m]);
        }
    }
    let r_full = DenseMatrix::from_col_major(client, m, n_qr, &r_full_f).unwrap();

    // Build explicit thin Q (m x n) and R_thin (n x n)
    let q_full_f64 = dense_to_f64(client, &q_full);
    let q_thin_f: Vec<F> = q_full_f64[..m * n_qr]
        .iter()
        .map(|&v| F::from_f64(v))
        .collect();
    let q_thin = DenseMatrix::from_col_major(client, m, n_qr, &q_thin_f).unwrap();
    let mut r_thin_f = vec![F::from_f64(0.0); n_qr * n_qr];
    for j in 0..n_qr {
        for i in 0..=j {
            r_thin_f[i + j * n_qr] = F::from_f64(qr_raw_f64[i + j * m]);
        }
    }
    let r_thin = DenseMatrix::from_col_major(client, n_qr, n_qr, &r_thin_f).unwrap();

    // 2a. qrupdate_rank1 (both full and thin Q!)
    let u_f64: Vec<f64> = (0..m).map(|i| det_val(8200 + i as u64)).collect();
    let v_f64: Vec<f64> = (0..n_qr).map(|i| det_val(8300 + i as u64)).collect();
    let u_dev = DeviceVec::from_slice(client, &u_f64.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>());
    let v_dev = DeviceVec::from_slice(client, &v_f64.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>());
    let mut target_r1 = a_qr_f64.clone();
    for j in 0..n_qr {
        for i in 0..m {
            target_r1[i + j * m] += u_f64[i] * v_f64[j];
        }
    }
    for (label, q_src, r_src) in [("full", &q_full, &r_full), ("thin", &q_thin, &r_thin)] {
        let mut q_up = q_src.clone_device(client);
        let mut r_up = r_src.clone_device(client);
        qrupdate_rank1(client, &mut q_up, &mut r_up, &u_dev, &v_dev).unwrap();
        verify_qr_factors(
            client,
            &q_up,
            &r_up,
            &target_r1,
            m,
            n_qr,
            tol * (m as f64),
            &format!("qrupdate_rank1({label})"),
        );
    }

    // 2b. qr_insert_col (both full and thin Q, inserting at column 17)
    let ins_pos = 17usize;
    let col_f64: Vec<f64> = (0..m).map(|i| det_val(8400 + i as u64)).collect();
    let col_dev = DeviceVec::from_slice(client, &col_f64.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>());
    let mut target_ins = vec![0.0f64; m * (n_qr + 1)];
    for j in 0..(n_qr + 1) {
        for i in 0..m {
            target_ins[i + j * m] = if j < ins_pos {
                a_qr_f64[i + j * m]
            } else if j == ins_pos {
                col_f64[i]
            } else {
                a_qr_f64[i + (j - 1) * m]
            };
        }
    }
    for (label, q_src, r_src) in [("full", &q_full, &r_full), ("thin", &q_thin, &r_thin)] {
        let mut q_ins = q_src.clone_device(client);
        let r_ins = qr_insert_col(client, &mut q_ins, r_src, ins_pos, &col_dev).unwrap();
        verify_qr_factors(
            client,
            &q_ins,
            &r_ins,
            &target_ins,
            m,
            n_qr + 1,
            tol * (m as f64),
            &format!("qr_insert_col({label})"),
        );
    }

    // 2c. qr_delete_col (both full and thin Q, deleting column 11)
    let del_col = 11usize;
    let mut target_delc = vec![0.0f64; m * (n_qr - 1)];
    for j in 0..(n_qr - 1) {
        let src_j = if j < del_col { j } else { j + 1 };
        for i in 0..m {
            target_delc[i + j * m] = a_qr_f64[i + src_j * m];
        }
    }
    for (label, q_src, r_src) in [("full", &q_full, &r_full), ("thin", &q_thin, &r_thin)] {
        let mut q_dc = q_src.clone_device(client);
        let r_dc = qr_delete_col(client, &mut q_dc, r_src, del_col).unwrap();
        verify_qr_factors(
            client,
            &q_dc,
            &r_dc,
            &target_delc,
            m,
            n_qr - 1,
            tol * (m as f64),
            &format!("qr_delete_col({label})"),
        );
    }

    // 2d. qr_append_row (both full and thin Q)
    let row_f64: Vec<f64> = (0..n_qr).map(|j| det_val(8500 + j as u64)).collect();
    let row_dev = DeviceVec::from_slice(client, &row_f64.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>());
    let mut target_app = vec![0.0f64; (m + 1) * n_qr];
    for j in 0..n_qr {
        for i in 0..m {
            target_app[i + j * (m + 1)] = a_qr_f64[i + j * m];
        }
        target_app[m + j * (m + 1)] = row_f64[j];
    }
    for (label, q_src, r_src) in [("full", &q_full, &r_full), ("thin", &q_thin, &r_thin)] {
        let (q_ar, r_ar) = qr_append_row(client, q_src, r_src, &row_dev).unwrap();
        verify_qr_factors(
            client,
            &q_ar,
            &r_ar,
            &target_app,
            m + 1,
            n_qr,
            tol * (m as f64),
            &format!("qr_append_row({label})"),
        );
    }

    // 2e. qr_delete_row (full Q, deleting row 23)
    let del_row = 23usize;
    let mut target_delr = vec![0.0f64; (m - 1) * n_qr];
    for j in 0..n_qr {
        for i in 0..(m - 1) {
            let src_i = if i < del_row { i } else { i + 1 };
            target_delr[i + j * (m - 1)] = a_qr_f64[src_i + j * m];
        }
    }
    let (q_dr, r_dr) = qr_delete_row(client, &q_full, &r_full, del_row).unwrap();
    verify_qr_factors(
        client,
        &q_dr,
        &r_dr,
        &target_delr,
        m - 1,
        n_qr,
        tol * (m as f64),
        "qr_delete_row(full)",
    );
}

fn reconstruct_chol(n: usize, uplo: Uplo, fac: &[f64]) -> Vec<f64> {
    let mut tri = vec![0.0f64; n * n];
    match uplo {
        Uplo::Lower => {
            for j in 0..n {
                for i in j..n {
                    tri[i + j * n] = fac[i + j * n];
                }
            }
            let lt = transpose_col_major(n, n, &tri);
            matmul_col_major(n, n, n, &tri, &lt)
        }
        Uplo::Upper => {
            for j in 0..n {
                for i in 0..=j {
                    tri[i + j * n] = fac[i + j * n];
                }
            }
            let ut = transpose_col_major(n, n, &tri);
            matmul_col_major(n, n, n, &ut, &tri)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_qr_factors<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    q_dev: &DenseMatrix<R, F>,
    r_dev: &DenseMatrix<R, F>,
    target: &[f64],
    m: usize,
    n: usize,
    tol: f64,
    label: &str,
) {
    let p = q_dev.ncols();
    assert_eq!(q_dev.nrows(), m, "{label}: Q nrows mismatch");
    assert_eq!(r_dev.nrows(), p, "{label}: R nrows mismatch");
    assert_eq!(r_dev.ncols(), n, "{label}: R ncols mismatch");

    let q = dense_to_f64(client, q_dev);
    let r = dense_to_f64(client, r_dev);
    let oerr = ortho_error_cols(m, p, &q);
    assert!(oerr < tol, "{label}: Q orthogonality error {oerr}");
    // Check R is upper triangular
    for j in 0..n {
        for i in (j + 1)..p {
            assert!(
                r[i + j * p].abs() < tol * frob_norm(&r).max(1.0),
                "{label}: R[{i},{j}] = {} not zero",
                r[i + j * p]
            );
        }
    }
    let qr = matmul_col_major(m, n, p, &q, &r);
    let rel = frob_diff(&qr, target) / frob_norm(target).max(1.0);
    assert!(rel < tol, "{label}: Q*R reconstruction error {rel}");
}

// ============================================================================
// Pillar 4a: Variable-Size Batched BLAS/LAPACK
// ============================================================================

fn check_vbatched<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1.0e-11 } else { 8.0e-4 };

    // 1. gemm_vbatched across heterogeneous sizes spanning multiple buckets & all 4 transpose modes
    let gemm_specs: &[(usize, usize, usize)] = &[
        (3, 4, 5),
        (7, 5, 9),
        (16, 16, 16),
        (24, 19, 31),
        (40, 35, 28),
        (68, 52, 64),
    ];
    for &(ta, tb) in &[
        (Transpose::NoTrans, Transpose::NoTrans),
        (Transpose::Trans, Transpose::NoTrans),
        (Transpose::NoTrans, Transpose::Trans),
        (Transpose::Trans, Transpose::Trans),
    ] {
        let mut a_blocks_f = Vec::new();
        let mut b_blocks_f = Vec::new();
        let mut c_blocks_f = Vec::new();
        let mut a_blocks_64 = Vec::new();
        let mut b_blocks_64 = Vec::new();
        let mut c_blocks_64 = Vec::new();

        for (bi, &(m, n, k)) in gemm_specs.iter().enumerate() {
            let (am, an) = if ta == Transpose::NoTrans { (m, k) } else { (k, m) };
            let (bm, bn) = if tb == Transpose::NoTrans { (k, n) } else { (n, k) };
            let af64: Vec<f64> = (0..(am * an))
                .map(|i| det_val(9000 + (bi * 5000 + i) as u64))
                .collect();
            let bf64: Vec<f64> = (0..(bm * bn))
                .map(|i| det_val(95000 + (bi * 5000 + i) as u64))
                .collect();
            let cf64: Vec<f64> = (0..(m * n))
                .map(|i| det_val(190000 + (bi * 5000 + i) as u64))
                .collect();
            a_blocks_f.push((am, an, af64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()));
            b_blocks_f.push((bm, bn, bf64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()));
            c_blocks_f.push((m, n, cf64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()));
            a_blocks_64.push(af64);
            b_blocks_64.push(bf64);
            c_blocks_64.push(cf64);
        }

        let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f
            .iter()
            .map(|(r, c, v)| (*r, *c, v.as_slice()))
            .collect();
        let b_refs: Vec<(usize, usize, &[F])> = b_blocks_f
            .iter()
            .map(|(r, c, v)| (*r, *c, v.as_slice()))
            .collect();
        let c_refs: Vec<(usize, usize, &[F])> = c_blocks_f
            .iter()
            .map(|(r, c, v)| (*r, *c, v.as_slice()))
            .collect();

        let va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
        let vb = VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();
        let mut vc = VariableBatchedMatrix::from_host_blocks(client, &c_refs).unwrap();
        let alpha = 1.25f64;
        let beta = -0.5f64;
        gemm_vbatched(
            client,
            ta,
            tb,
            F::from_f64(alpha),
            &va,
            &vb,
            F::from_f64(beta),
            &mut vc,
        )
        .unwrap();

        let got_blocks = vc.to_host_blocks(client).unwrap();
        for (bi, &(m, n, k)) in gemm_specs.iter().enumerate() {
            let a_op = if ta == Transpose::NoTrans {
                a_blocks_64[bi].clone()
            } else {
                transpose_col_major(k, m, &a_blocks_64[bi])
            };
            let b_op = if tb == Transpose::NoTrans {
                b_blocks_64[bi].clone()
            } else {
                transpose_col_major(n, k, &b_blocks_64[bi])
            };
            let prod = matmul_col_major(m, n, k, &a_op, &b_op);
            let expected: Vec<f64> = prod
                .iter()
                .zip(c_blocks_64[bi].iter())
                .map(|(p, c)| alpha * p + beta * c)
                .collect();
            let got: Vec<f64> = got_blocks[bi].2.iter().map(|x| x.to_f64_val()).collect();
            let rel = frob_diff(&got, &expected) / frob_norm(&expected).max(1.0);
            assert!(
                rel < tol * (k as f64).sqrt(),
                "gemm_vbatched ({ta:?},{tb:?}) block {bi} failed: {rel}"
            );
        }
    }

    // 2. trsm_vbatched across ALL 16 Side x Uplo x Transpose x Diag modes, spanning Smem16,
    //    Panel32, Panel64 (including multi-col-tile n > 32), and General (m > 64), plus
    //    alpha = 1.0, alpha != 1.0, and alpha == 0.0.
    let trsm_sizes: &[(usize, usize)] = &[
        (4, 3),
        (9, 7),
        (16, 35),
        (17, 12),
        (33, 40),
        (54, 36),
        (64, 18),
        (72, 20),
        (112, 24),
    ];
    let mut mode_idx = 0usize;
    for &side in &[Side::Left, Side::Right] {
        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            for &trans in &[Transpose::NoTrans, Transpose::Trans] {
                for &diag in &[Diag::NonUnit, Diag::Unit] {
                    let alpha = if mode_idx.is_multiple_of(2) {
                        1.0f64
                    } else {
                        1.75f64
                    };
                    mode_idx += 1;
                    let mut a_blocks_f = Vec::new();
                    let mut b_blocks_f = Vec::new();
                    let mut x_true_all = Vec::new();
                    for (bi, &(m, n)) in trsm_sizes.iter().enumerate() {
                        let k_dim = if side == Side::Left { m } else { n };
                        let mut a = vec![0.0f64; k_dim * k_dim];
                        for j in 0..k_dim {
                            for i in 0..k_dim {
                                if i == j {
                                    a[i + j * k_dim] = if diag == Diag::Unit { 1.0 } else { 3.5 };
                                } else if (uplo == Uplo::Lower && i > j)
                                    || (uplo == Uplo::Upper && i < j)
                                {
                                    a[i + j * k_dim] = 0.05
                                        * det_val(
                                            210000 + (bi * 6000 + i * k_dim + j) as u64,
                                        );
                                }
                            }
                        }
                        let x: Vec<f64> = (0..(m * n))
                            .map(|i| det_val(250000 + (bi * 4000 + i) as u64))
                            .collect();
                        let a_op = if trans == Transpose::NoTrans {
                            a.clone()
                        } else {
                            transpose_col_major(k_dim, k_dim, &a)
                        };
                        let ax = if side == Side::Left {
                            matmul_col_major(m, n, m, &a_op, &x)
                        } else {
                            matmul_col_major(m, n, n, &x, &a_op)
                        };
                        let b: Vec<f64> = ax.iter().map(|&v| v / alpha).collect();
                        a_blocks_f.push((
                            k_dim,
                            k_dim,
                            a.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                        ));
                        b_blocks_f.push((
                            m,
                            n,
                            b.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                        ));
                        x_true_all.push(x);
                    }
                    let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f
                        .iter()
                        .map(|(r, c, v)| (*r, *c, v.as_slice()))
                        .collect();
                    let b_refs: Vec<(usize, usize, &[F])> = b_blocks_f
                        .iter()
                        .map(|(r, c, v)| (*r, *c, v.as_slice()))
                        .collect();
                    let va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
                    let mut vb = VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();
                    trsm_vbatched(
                        client,
                        side,
                        uplo,
                        trans,
                        diag,
                        F::from_f64(alpha),
                        &va,
                        &mut vb,
                    )
                    .unwrap();
                    let got_blocks = vb.to_host_blocks(client).unwrap();
                    for (bi, x_true) in x_true_all.iter().enumerate() {
                        let got: Vec<f64> = got_blocks[bi].2.iter().map(|v| v.to_f64_val()).collect();
                        let rel = frob_diff(&got, x_true) / frob_norm(x_true);
                        assert!(
                            rel < tol * 60.0,
                            "trsm_vbatched ({side:?},{uplo:?},{trans:?},{diag:?},alpha={alpha}) block {bi} ({:?}) failed: {rel}",
                            trsm_sizes[bi]
                        );
                    }

                    // Verify alpha == 0.0 zeroes B cleanly across all tiers on both Left and Right.
                    if uplo == Uplo::Lower && trans == Transpose::NoTrans && diag == Diag::NonUnit {
                        let mut vb_zero =
                            VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();
                        trsm_vbatched(
                            client,
                            side,
                            uplo,
                            trans,
                            diag,
                            F::from_f64(0.0),
                            &va,
                            &mut vb_zero,
                        )
                        .unwrap();
                        for (bi, (_, _, vals)) in
                            vb_zero.to_host_blocks(client).unwrap().iter().enumerate()
                        {
                            let norm = frob_norm(
                                &vals.iter().map(|v| v.to_f64_val()).collect::<Vec<_>>(),
                            );
                            assert_eq!(
                                norm, 0.0,
                                "trsm_vbatched alpha=0 ({side:?}) block {bi} not zero: {norm}"
                            );
                        }
                    }
                }
            }
        }
    }

    // 3. potrf_vbatched + potrs_vbatched (Lower & Upper) across Smem16, Smem32, Smem48, Smem64
    //    (RFP half-crossing + tail remainders 1/2/3), and General (n > 64), plus non-SPD 1-based
    //    failure detection across every tier.
    let sq_sizes: &[usize] = &[3, 8, 16, 17, 32, 33, 48, 54, 63, 64, 72, 97, 127];
    for &uplo in &[Uplo::Lower, Uplo::Upper] {
        let mut a_blocks_f = Vec::new();
        let mut b_blocks_f = Vec::new();
        let mut x_true_all = Vec::new();
        for (bi, &n) in sq_sizes.iter().enumerate() {
            let (_, a64) = make_spd::<R, F>(client, n, 300000 + bi as u64 * 10000, 4.0);
            let nrhs = (bi % 4) + 1;
            let x64: Vec<f64> = (0..(n * nrhs))
                .map(|i| det_val(360000 + (bi * 1000 + i) as u64))
                .collect();
            let b64 = matmul_col_major(n, nrhs, n, &a64, &x64);
            a_blocks_f.push((
                n,
                n,
                a64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            ));
            b_blocks_f.push((
                n,
                nrhs,
                b64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            ));
            x_true_all.push(x64);
        }
        let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f
            .iter()
            .map(|(r, c, v)| (*r, *c, v.as_slice()))
            .collect();
        let b_refs: Vec<(usize, usize, &[F])> = b_blocks_f
            .iter()
            .map(|(r, c, v)| (*r, *c, v.as_slice()))
            .collect();
        let mut va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
        let mut vb = VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();
        potrf_vbatched(client, uplo, &mut va).unwrap();
        potrs_vbatched(client, uplo, &va, &mut vb).unwrap();
        let got_blocks = vb.to_host_blocks(client).unwrap();
        for (bi, x_true) in x_true_all.iter().enumerate() {
            let got: Vec<f64> = got_blocks[bi].2.iter().map(|v| v.to_f64_val()).collect();
            let rel = frob_diff(&got, x_true) / frob_norm(x_true);
            assert!(
                rel < tol * (sq_sizes[bi] as f64),
                "potrf/potrs_vbatched ({uplo:?}) block {bi} (n={}) failed: {rel}",
                sq_sizes[bi]
            );
        }

        // Dedicated Smem48-only batch (no 49..64 blocks) to exercise unmerged VbatPotrfTier::Smem48.
        {
            let s48_sizes = [37usize, 45usize, 48usize];
            let mut a48_f = Vec::new();
            let mut b48_f = Vec::new();
            let mut x48_all = Vec::new();
            for (bi, &n) in s48_sizes.iter().enumerate() {
                let (_, a64) = make_spd::<R, F>(client, n, 380000 + bi as u64 * 10000, 4.0);
                let x64: Vec<f64> = (0..(n * 2))
                    .map(|i| det_val(390000 + (bi * 1000 + i) as u64))
                    .collect();
                let b64 = matmul_col_major(n, 2, n, &a64, &x64);
                a48_f.push((
                    n,
                    n,
                    a64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                b48_f.push((
                    n,
                    2,
                    b64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                x48_all.push(x64);
            }
            let a_r: Vec<(usize, usize, &[F])> = a48_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let b_r: Vec<(usize, usize, &[F])> = b48_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let mut va48 = VariableBatchedMatrix::from_host_blocks(client, &a_r).unwrap();
            let mut vb48 = VariableBatchedMatrix::from_host_blocks(client, &b_r).unwrap();
            potrf_vbatched(client, uplo, &mut va48).unwrap();
            potrs_vbatched(client, uplo, &va48, &mut vb48).unwrap();
            let got48 = vb48.to_host_blocks(client).unwrap();
            for (bi, x_true) in x48_all.iter().enumerate() {
                let got: Vec<f64> = got48[bi].2.iter().map(|v| v.to_f64_val()).collect();
                let rel = frob_diff(&got, x_true) / frob_norm(x_true);
                assert!(
                    rel < tol * (s48_sizes[bi] as f64),
                    "potrf/potrs_vbatched Smem48 ({uplo:?}) block {bi} failed: {rel}"
                );
            }
        }

        // Exact 1-based non-SPD failure detection across Smem16, Smem32, Smem64, L2Panel96, and L2Panel128.
        {
            // (n, fail_1based_or_0)
            let fail_specs: &[(usize, i32)] = &[
                (6, 5),    // Smem16 tail failure
                (12, 0),   // Smem16 valid SPD in same warp
                (20, 11),  // Smem32 mid-block failure
                (40, 35),  // Smem64/48 past RFP half boundary
                (58, 57),  // Smem64 tail failure (rem = 2)
                (70, 42),  // L2Panel96 failure
                (110, 99), // L2Panel128 failure
            ];
            let mut blocks_f = Vec::new();
            for &(n, fail_idx) in fail_specs {
                let mut mat = vec![0.0f64; n * n];
                for i in 0..n {
                    mat[i + i * n] = if fail_idx > 0 && i + 1 == fail_idx as usize {
                        -1.0
                    } else {
                        4.0
                    };
                }
                blocks_f.push((
                    n,
                    n,
                    mat.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
            }
            let refs: Vec<(usize, usize, &[F])> = blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let mut va_fail = VariableBatchedMatrix::from_host_blocks(client, &refs).unwrap();
            let status = potrf_vbatched_device_status(client, uplo, &mut va_fail).unwrap();
            let info = status.read_info(client).unwrap();
            for (bi, &(n, expected)) in fail_specs.iter().enumerate() {
                assert_eq!(
                    info[bi], expected,
                    "potrf_vbatched_device_status ({uplo:?}) block {bi} (n={n}) expected info={expected}, got {}",
                    info[bi]
                );
            }
            assert!(
                status.check_spd(client).is_err(),
                "expected check_spd to return Err for non-SPD batch ({uplo:?})"
            );
        }
    }

    // 4. getrf_vbatched + getrs_vbatched (NoTrans & Trans) on heterogeneous general nonsingular blocks
    {
        let mut a_blocks_f = Vec::new();
        let mut b_nt_f = Vec::new();
        let mut b_tr_f = Vec::new();
        let mut x_true_all = Vec::new();
        for (bi, &n) in sq_sizes.iter().enumerate() {
            let mut a64: Vec<f64> = (0..(n * n))
                .map(|i| det_val(400000 + (bi * 10000 + i) as u64))
                .collect();
            // Swap rows to ensure pivoting is exercised!
            for c in 0..n {
                a64.swap(c * n, (n - 1) + c * n);
            }
            for i in 0..n {
                a64[((i + 1) % n) + i * n] += 3.0;
            }
            let nrhs = (bi % 3) + 1;
            let x64: Vec<f64> = (0..(n * nrhs))
                .map(|i| det_val(460000 + (bi * 1000 + i) as u64))
                .collect();
            let b_nt = matmul_col_major(n, nrhs, n, &a64, &x64);
            let at64 = transpose_col_major(n, n, &a64);
            let b_tr = matmul_col_major(n, nrhs, n, &at64, &x64);
            a_blocks_f.push((n, n, a64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()));
            b_nt_f.push((n, nrhs, b_nt.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()));
            b_tr_f.push((n, nrhs, b_tr.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()));
            x_true_all.push(x64);
        }
        let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f.iter().map(|(r, c, v)| (*r, *c, v.as_slice())).collect();
        let b_nt_refs: Vec<(usize, usize, &[F])> = b_nt_f.iter().map(|(r, c, v)| (*r, *c, v.as_slice())).collect();
        let b_tr_refs: Vec<(usize, usize, &[F])> = b_tr_f.iter().map(|(r, c, v)| (*r, *c, v.as_slice())).collect();
        let mut va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
        let mut vb_nt = VariableBatchedMatrix::from_host_blocks(client, &b_nt_refs).unwrap();
        let mut vb_tr = VariableBatchedMatrix::from_host_blocks(client, &b_tr_refs).unwrap();
        let pivs = getrf_vbatched(client, &mut va).unwrap();
        getrs_vbatched(client, Transpose::NoTrans, &va, &pivs, &mut vb_nt).unwrap();
        getrs_vbatched(client, Transpose::Trans, &va, &pivs, &mut vb_tr).unwrap();
        let got_nt = vb_nt.to_host_blocks(client).unwrap();
        let got_tr = vb_tr.to_host_blocks(client).unwrap();
        for (bi, x_true) in x_true_all.iter().enumerate() {
            let g1: Vec<f64> = got_nt[bi].2.iter().map(|v| v.to_f64_val()).collect();
            let g2: Vec<f64> = got_tr[bi].2.iter().map(|v| v.to_f64_val()).collect();
            let r1 = frob_diff(&g1, x_true) / frob_norm(x_true);
            let r2 = frob_diff(&g2, x_true) / frob_norm(x_true);
            assert!(r1 < tol * (sq_sizes[bi] as f64), "getrs_vbatched NoTrans block {bi}: {r1}");
            assert!(r2 < tol * (sq_sizes[bi] as f64), "getrs_vbatched Trans block {bi}: {r2}");
        }
    }

    // 5. geqrf_vbatched + ormqr_vbatched + qr_solve_vbatched on heterogeneous overdetermined blocks
    {
        let qr_specs: &[(usize, usize, usize)] = &[(6, 4, 2), (14, 9, 3), (28, 16, 4), (48, 30, 2)];
        let mut a_blocks_f = Vec::new();
        let mut b_blocks_f = Vec::new();
        let mut x_true_all = Vec::new();
        for (bi, &(m, n, nrhs)) in qr_specs.iter().enumerate() {
            let mut a64: Vec<f64> = (0..(m * n))
                .map(|i| det_val(500000 + (bi * 10000 + i) as u64))
                .collect();
            for j in 0..n {
                a64[j + j * m] += 2.5;
            }
            let x64: Vec<f64> = (0..(n * nrhs))
                .map(|i| det_val(560000 + (bi * 1000 + i) as u64))
                .collect();
            let b64 = matmul_col_major(m, nrhs, n, &a64, &x64);
            a_blocks_f.push((m, n, a64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()));
            b_blocks_f.push((m, nrhs, b64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()));
            x_true_all.push(x64);
        }
        let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f.iter().map(|(r, c, v)| (*r, *c, v.as_slice())).collect();
        let b_refs: Vec<(usize, usize, &[F])> = b_blocks_f.iter().map(|(r, c, v)| (*r, *c, v.as_slice())).collect();
        let va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
        let vb = VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();

        // Test geqrf_vbatched + ormqr_vbatched roundtrip (Q * Q^T * b = b)
        let mut qr_a = va.clone_device(client);
        let tau = geqrf_vbatched(client, &mut qr_a).unwrap();
        let mut qb = vb.clone_device(client);
        ormqr_vbatched(client, Transpose::Trans, &qr_a, &tau, &mut qb).unwrap();
        ormqr_vbatched(client, Transpose::NoTrans, &qr_a, &tau, &mut qb).unwrap();
        let qb_blocks = qb.to_host_blocks(client).unwrap();
        for (bi, (_, _, bf)) in b_blocks_f.iter().enumerate() {
            let orig: Vec<f64> = bf.iter().map(|v| v.to_f64_val()).collect();
            let got: Vec<f64> = qb_blocks[bi].2.iter().map(|v| v.to_f64_val()).collect();
            let rel = frob_diff(&got, &orig) / frob_norm(&orig);
            assert!(rel < tol * 40.0, "ormqr_vbatched roundtrip block {bi} failed: {rel}");
        }

        // Test qr_solve_vbatched
        let vx = qr_solve_vbatched(client, &va, &vb).unwrap();
        let x_blocks = vx.to_host_blocks(client).unwrap();
        for (bi, x_true) in x_true_all.iter().enumerate() {
            let got: Vec<f64> = x_blocks[bi].2.iter().map(|v| v.to_f64_val()).collect();
            let rel = frob_diff(&got, x_true) / frob_norm(x_true);
            assert!(
                rel < tol * (qr_specs[bi].0 as f64),
                "qr_solve_vbatched block {bi} failed: {rel}"
            );
        }
    }
}

// ============================================================================
// Pillar 4b: Strided-Batched Spectral Solvers (syevd & gesvd)
// ============================================================================

fn check_batched_spectral<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1.0e-11 } else { 1.0e-3 };

    // 1. syevd_strided_batched across tiny (3x3, 4x4), SMEM (8x8, 16x16, 32x32), and fallback (40x40)
    for &(nb, n, uplo) in &[
        (64usize, 3usize, Uplo::Lower),
        (48, 4, Uplo::Upper),
        (32, 8, Uplo::Lower),
        (16, 16, Uplo::Upper),
        (8, 32, Uplo::Lower),
        (3, 40, Uplo::Lower),
    ] {
        let mut all_a_f64 = Vec::with_capacity(nb * n * n);
        let mut all_a_f = Vec::with_capacity(nb * n * n);
        for b in 0..nb {
            let mut blk = vec![0.0f64; n * n];
            for j in 0..n {
                for i in 0..=j {
                    let v = det_val(600000 + (b * 2000 + i * n + j) as u64);
                    blk[i + j * n] = v;
                    blk[j + i * n] = v;
                }
            }
            for &v in &blk {
                all_a_f64.push(v);
                all_a_f.push(F::from_f64(v));
            }
        }
        let a_dev = BatchedDenseMatrix::from_col_major(client, nb, n, n, &all_a_f).unwrap();
        let res = syevd_strided_batched(client, uplo, EigJob::ValuesAndVectors, &a_dev).unwrap();
        let res_vals = syevd_strided_batched(client, uplo, EigJob::ValuesOnly, &a_dev).unwrap();
        assert!(res_vals.eigenvectors.is_none());

        let vals_all: Vec<f64> = res
            .eigenvalues
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect();
        let vals_only: Vec<f64> = res_vals
            .eigenvalues
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect();
        let vecs_all: Vec<f64> = res
            .eigenvectors
            .as_ref()
            .unwrap()
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect();

        for b in 0..nb {
            let a_b = &all_a_f64[b * n * n..(b + 1) * n * n];
            let w_b = &vals_all[b * n..(b + 1) * n];
            let w_o = &vals_only[b * n..(b + 1) * n];
            let v_b = &vecs_all[b * n * n..(b + 1) * n * n];

            // Ascending order + ValuesOnly agreement
            for i in 1..n {
                assert!(w_b[i] >= w_b[i - 1] - tol, "syevd_batched unsorted (n={n}, b={b})");
            }
            let w_diff = frob_diff(w_b, w_o) / frob_norm(w_b).max(1.0);
            assert!(w_diff < tol * (n as f64), "ValuesOnly mismatch (n={n}, b={b}): {w_diff}");

            // Orthogonality & reconstruction A = V diag(w) V^T
            let oerr = ortho_error_cols(n, n, v_b);
            assert!(oerr < tol * (n as f64), "syevd_batched ortho (n={n}, b={b}): {oerr}");
            let mut vd = vec![0.0f64; n * n];
            for j in 0..n {
                for i in 0..n {
                    vd[i + j * n] = v_b[i + j * n] * w_b[j];
                }
            }
            let vt = transpose_col_major(n, n, v_b);
            let recon = matmul_col_major(n, n, n, &vd, &vt);
            let rel = frob_diff(&recon, a_b) / frob_norm(a_b).max(1.0);
            assert!(rel < tol * (n as f64), "syevd_batched recon (n={n}, b={b}): {rel}");
        }
    }

    // 2. gesvd_strided_batched across tiny (3x3, 4x3, 3x4), SMEM (8x6, 6x8, 16x16, 24x16), and fallback (36x20)
    //    including a rank-deficient matrix at batch index 0!
    for &(nb, m, n) in &[
        (48usize, 3usize, 3usize),
        (32, 4, 3),
        (32, 3, 4),
        (16, 8, 6),
        (16, 6, 8),
        (12, 16, 16),
        (8, 24, 16),
        (2, 36, 20),
    ] {
        let k = m.min(n);
        let mut all_a_f64 = Vec::with_capacity(nb * m * n);
        let mut all_a_f = Vec::with_capacity(nb * m * n);
        for b in 0..nb {
            let mut blk = vec![0.0f64; m * n];
            if b == 0 {
                // Rank-1 matrix to exercise singular-vector orthonormal completion!
                for j in 0..n {
                    for i in 0..m {
                        blk[i + j * m] = det_val(700000 + i as u64) * det_val(700500 + j as u64);
                    }
                }
            } else {
                for (idx, v) in blk.iter_mut().enumerate() {
                    *v = det_val(710000 + (b * 2000 + idx) as u64);
                }
            }
            for &v in &blk {
                all_a_f64.push(v);
                all_a_f.push(F::from_f64(v));
            }
        }
        let a_dev = BatchedDenseMatrix::from_col_major(client, nb, m, n, &all_a_f).unwrap();
        let res = gesvd_strided_batched(client, SvdJob::Thin, &a_dev).unwrap();
        let res_vo = gesvd_strided_batched(client, SvdJob::ValuesOnly, &a_dev).unwrap();
        assert!(res_vo.u.is_none() && res_vo.vt.is_none());

        let s_all: Vec<f64> = res
            .s
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect();
        let s_vo: Vec<f64> = res_vo
            .s
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect();
        let u_all: Vec<f64> = res
            .u
            .as_ref()
            .unwrap()
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect();
        let vt_all: Vec<f64> = res
            .vt
            .as_ref()
            .unwrap()
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect();

        for b in 0..nb {
            let a_b = &all_a_f64[b * m * n..(b + 1) * m * n];
            let s_b = &s_all[b * k..(b + 1) * k];
            let s_o = &s_vo[b * k..(b + 1) * k];
            let u_b = &u_all[b * m * k..(b + 1) * m * k];
            let vt_b = &vt_all[b * k * n..(b + 1) * k * n];

            // Descending non-negative singular values + ValuesOnly match
            for i in 0..k {
                assert!(s_b[i] >= -tol, "negative singular value ({m}x{n}, b={b}): {}", s_b[i]);
                if i > 0 {
                    assert!(s_b[i] <= s_b[i - 1] + tol, "unsorted singular values ({m}x{n}, b={b})");
                }
            }
            let s_diff = frob_diff(s_b, s_o) / frob_norm(s_b).max(1.0);
            assert!(s_diff < tol * (k as f64), "SVD ValuesOnly mismatch ({m}x{n}, b={b}): {s_diff}");

            // U^T U = I_k, Vt * Vt^T = I_k
            let u_oerr = ortho_error_cols(m, k, u_b);
            let v_b = transpose_col_major(k, n, vt_b);
            let v_oerr = ortho_error_cols(n, k, &v_b);
            assert!(u_oerr < tol * (m as f64), "SVD U ortho ({m}x{n}, b={b}): {u_oerr}");
            assert!(v_oerr < tol * (n as f64), "SVD V ortho ({m}x{n}, b={b}): {v_oerr}");

            // Reconstruction A = U diag(s) Vt
            let mut us = vec![0.0f64; m * k];
            for j in 0..k {
                for i in 0..m {
                    us[i + j * m] = u_b[i + j * m] * s_b[j];
                }
            }
            let recon = matmul_col_major(m, n, k, &us, vt_b);
            let rel = frob_diff(&recon, a_b) / frob_norm(a_b).max(1.0);
            assert!(rel < tol * (m.max(n) as f64), "SVD recon ({m}x{n}, b={b}): {rel}");
        }
    }
}

macro_rules! tier11_suite {
    ($mod_name:ident, $runtime:ty, $device:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn gehrd_gees_geev() {
                let client = <$runtime>::client(&$device);
                check_gehrd_gees_geev::<$runtime, $float>(&client);
            }

            #[test]
            fn sytrf_and_dense_ldlt() {
                let client = <$runtime>::client(&$device);
                check_sytrf_and_dense_ldlt::<$runtime, $float>(&client);
            }

            #[test]
            fn rank_updates() {
                let client = <$runtime>::client(&$device);
                check_rank_updates::<$runtime, $float>(&client);
            }

            #[test]
            fn vbatched_blas_lapack() {
                let client = <$runtime>::client(&$device);
                check_vbatched::<$runtime, $float>(&client);
            }

            #[test]
            fn batched_spectral() {
                let client = <$runtime>::client(&$device);
                check_batched_spectral::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
tier11_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaDevice::new(0),
    f64
);

#[cfg(feature = "cuda")]
tier11_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaDevice::new(0),
    f32
);

#[cfg(feature = "wgpu-spirv")]
tier11_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    cubecl::wgpu::WgpuDevice::default(),
    f64
);

#[cfg(feature = "wgpu")]
tier11_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    cubecl::wgpu::WgpuDevice::default(),
    f32
);
