//! Integration tests for `dense`, `blas2`, `blas3`, `cholesky`, and `qr`.
//!
//! Runs the full suite on:
//! - CUDA (`f32` and `f64`) when `--features cuda` is enabled
//! - WGPU (`f32`) when `--features wgpu` is enabled
//! - WGPU Vulkan SPIR-V (`f32` and `f64`) when `--features wgpu-spirv` is enabled

use cubecl::prelude::*;
use libresparse::{
    DenseMatrix, DeviceVec, Diag, IdentityPreconditioner, IterativeConfig, LibreSparseError, Side,
    Transpose, Uplo, gemm, gemv, geqrf, ormqr, ormqr_vec, pcg_solve, potrf, potrf_device_status,
    potrf_uplo_device_status, potrs, potrs_vec, qr_solve, qr_solve_mat, syrk, trsm, trsv,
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

/// Deterministic pseudo-random value in `[-1, 1]` using SplitMix64.
fn det_val(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

fn gen_col_major<F: TestFloat>(nrows: usize, ncols: usize, seed: u64) -> (Vec<f64>, Vec<F>) {
    let mut f64_data = Vec::with_capacity(nrows * ncols);
    let mut f_data = Vec::with_capacity(nrows * ncols);
    for idx in 0..(nrows * ncols) {
        let v = det_val(seed.wrapping_mul(1_000_003).wrapping_add(idx as u64));
        f64_data.push(v);
        f_data.push(F::from_f64_lossy(v));
    }
    (f64_data, f_data)
}

fn gen_vec<F: TestFloat>(len: usize, seed: u64) -> (Vec<f64>, Vec<F>) {
    gen_col_major::<F>(len, 1, seed)
}

/// Build a well-conditioned `n x n` SPD matrix: `A = B^T B / n + diag_boost * I`.
fn build_spd_col_major<F: TestFloat>(n: usize, seed: u64, diag_boost: f64) -> (Vec<f64>, Vec<F>) {
    let (b, _) = gen_col_major::<F>(n, n, seed);
    let mut a64 = vec![0.0f64; n * n];
    let inv_n = 1.0 / (n.max(1) as f64);
    for col in 0..n {
        for row in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += b[k + row * n] * b[k + col * n];
            }
            let val = sum * inv_n + if row == col { diag_boost } else { 0.0 };
            a64[row + col * n] = val;
        }
    }
    let af: Vec<F> = a64.iter().map(|&v| F::from_f64_lossy(v)).collect();
    (a64, af)
}

/// Build a well-conditioned triangular matrix with sentinel poison in the inactive triangle
/// (and on the diagonal if `diag == Diag::Unit`).
fn build_triangular_col_major<F: TestFloat>(
    n: usize,
    uplo: Uplo,
    diag: Diag,
    seed: u64,
) -> (Vec<f64>, Vec<F>) {
    let mut clean64 = vec![0.0f64; n * n];
    let mut poisoned = vec![F::from_f64_lossy(0.0); n * n];
    let scale = 0.25 / (n as f64).sqrt().max(1.0);
    for col in 0..n {
        for row in 0..n {
            let active = match uplo {
                Uplo::Lower => row >= col,
                Uplo::Upper => row <= col,
            };
            if !active {
                clean64[row + col * n] = 0.0;
                // Deliberately poison inactive triangle to verify kernels never read it.
                poisoned[row + col * n] = F::from_f64_lossy(9999.0);
            } else if row == col {
                match diag {
                    Diag::Unit => {
                        clean64[row + col * n] = 1.0;
                        // Poison diagonal to verify Unit kernels never read it.
                        poisoned[row + col * n] = F::from_f64_lossy(-7777.0);
                    }
                    Diag::NonUnit => {
                        let sign = if (row + seed as usize).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        };
                        let d = sign * (1.5 + 0.5 * det_val(seed + row as u64).abs());
                        clean64[row + col * n] = d;
                        poisoned[row + col * n] = F::from_f64_lossy(d);
                    }
                }
            } else {
                let v = scale * det_val(seed.wrapping_mul(997) + (row + col * n) as u64);
                clean64[row + col * n] = v;
                poisoned[row + col * n] = F::from_f64_lossy(v);
            }
        }
    }
    (clean64, poisoned)
}

#[allow(clippy::too_many_arguments)]
fn cpu_gemm(
    trans_a: Transpose,
    trans_b: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    for col in 0..n {
        for row in 0..m {
            let mut acc = 0.0;
            for p in 0..k {
                let av = match trans_a {
                    Transpose::NoTrans => a[row + p * lda],
                    Transpose::Trans => a[p + row * lda],
                };
                let bv = match trans_b {
                    Transpose::NoTrans => b[p + col * ldb],
                    Transpose::Trans => b[col + p * ldb],
                };
                acc += av * bv;
            }
            let idx = row + col * ldc;
            if beta == 0.0 {
                c[idx] = alpha * acc;
            } else {
                c[idx] = alpha * acc + beta * c[idx];
            }
        }
    }
}

fn rel_inf_err<F: TestFloat>(got: &[F], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut max_err = 0.0f64;
    let mut max_ref = 1.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let gv = g.to_f64_val();
        assert!(gv.is_finite(), "non-finite output value: {gv}");
        max_err = max_err.max((gv - e).abs());
        max_ref = max_ref.max(e.abs());
    }
    max_err / max_ref
}

// ============================================================================
// Suite 1: DenseMatrix container & LinearOperator
// ============================================================================

fn test_dense_container<F: TestFloat>(client: &Client) {
    let m = 13;
    let n = 9;
    let (_, col_f) = gen_col_major::<F>(m, n, 11);

    let mat = DenseMatrix::from_col_major(client, m, n, &col_f).unwrap();
    assert_eq!(mat.nrows(), m);
    assert_eq!(mat.ncols(), n);
    assert_eq!(mat.ld(), m);

    let got_col = mat.to_col_major_vec(client).unwrap();
    assert_eq!(got_col, col_f);

    // Row-major roundtrip
    let got_row = mat.to_row_major_vec(client).unwrap();
    let mat_from_row = DenseMatrix::from_row_major(client, m, n, &got_row).unwrap();
    let got_col2 = mat_from_row.to_col_major_vec(client).unwrap();
    assert_eq!(got_col2, col_f);

    // Explicit ld > nrows + copy_from + clone_device
    let ld = m + 7;
    let mut padded = vec![F::from_f64_lossy(-999.0); ld * n];
    for col in 0..n {
        for row in 0..m {
            padded[row + col * ld] = col_f[row + col * m];
        }
    }
    let mat_ld = DenseMatrix::from_col_major_ld(client, m, n, ld, &padded).unwrap();
    assert_eq!(mat_ld.ld(), ld);
    assert_eq!(mat_ld.to_col_major_vec(client).unwrap(), col_f);

    let mut dst = DenseMatrix::zeros(client, m, n);
    dst.copy_from(client, &mat_ld).unwrap();
    assert_eq!(dst.to_col_major_vec(client).unwrap(), col_f);

    let cloned = mat_ld.clone_device(client);
    assert_eq!(cloned.ld(), m);
    assert_eq!(cloned.to_col_major_vec(client).unwrap(), col_f);

    // Identity matrix
    let id = DenseMatrix::<F>::identity(client, 19);
    let id_host = id.to_col_major_vec(client).unwrap();
    for col in 0..19 {
        for row in 0..19 {
            let expected = if row == col { 1.0 } else { 0.0 };
            assert_eq!(id_host[row + col * 19].to_f64_val(), expected);
        }
    }

    // Error handling
    assert!(DenseMatrix::<F>::from_col_major_ld(client, 5, 3, 4, &[]).is_err());

    // DenseMatrix implements LinearOperator -> works with pcg_solve!
    let n_spd = 40;
    let (a64, af) = build_spd_col_major::<F>(n_spd, 99, 2.0);
    let a_dev = DenseMatrix::from_col_major(client, n_spd, n_spd, &af).unwrap();
    let (x_true64, _) = gen_vec::<F>(n_spd, 101);
    let mut b64 = vec![0.0; n_spd];
    cpu_gemm(
        Transpose::NoTrans,
        Transpose::NoTrans,
        n_spd,
        1,
        n_spd,
        1.0,
        &a64,
        n_spd,
        &x_true64,
        n_spd,
        0.0,
        &mut b64,
        n_spd,
    );
    let bf: Vec<F> = b64.iter().map(|&v| F::from_f64_lossy(v)).collect();
    let b_dev = DeviceVec::from_slice(client, &bf);
    let mut x_dev = DeviceVec::zeros(client, n_spd);
    let cfg = IterativeConfig {
        max_iters: 200,
        rtol: if F::is_f64() { 1e-11 } else { 1e-5 },
        atol: 0.0,
        check_interval: 5,
    };
    let report = pcg_solve(
        client,
        &a_dev,
        &IdentityPreconditioner,
        &b_dev,
        &mut x_dev,
        &cfg,
    )
    .unwrap();
    assert!(report.converged);
    let tol = if F::is_f64() { 1e-9 } else { 1e-3 };
    assert!(rel_inf_err(&x_dev.to_vec(client).unwrap(), &x_true64) < tol);
}

// ============================================================================
// Suite 2: BLAS-2 gemv & trsv
// ============================================================================

fn test_gemv<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-12 } else { 1e-5 };

    for &(m, n) in &[(1, 1), (17, 29), (300, 197), (512, 260), (1024, 1024)] {
        let (a64, af) = gen_col_major::<F>(m, n, 200 + (m * 31 + n) as u64);
        let a_dev = DenseMatrix::from_col_major(client, m, n, &af).unwrap();

        for &trans in &[Transpose::NoTrans, Transpose::Trans] {
            let (x_len, y_len) = match trans {
                Transpose::NoTrans => (n, m),
                Transpose::Trans => (m, n),
            };
            let (x64, xf) = gen_vec::<F>(x_len, 301);
            let (y0_64, y0_f) = gen_vec::<F>(y_len, 307);

            let x_dev = DeviceVec::from_slice(client, &xf);

            // General alpha, beta != 0
            let alpha = -1.75;
            let beta = 0.625;
            let mut y_dev = DeviceVec::from_slice(client, &y0_f);
            gemv(
                client,
                trans,
                F::from_f64_lossy(alpha),
                &a_dev,
                &x_dev,
                F::from_f64_lossy(beta),
                &mut y_dev,
            )
            .unwrap();

            let mut expected = y0_64.clone();
            cpu_gemm(
                trans,
                Transpose::NoTrans,
                y_len,
                1,
                x_len,
                alpha,
                &a64,
                m,
                &x64,
                x_len,
                beta,
                &mut expected,
                y_len,
            );
            let err = rel_inf_err(&y_dev.to_vec(client).unwrap(), &expected);
            assert!(err < tol, "gemv {trans:?} {m}x{n} err={err:e}");

            // NaN-safe beta == 0 overwrite
            let nan_vec = vec![F::from_f64_lossy(f64::NAN); y_len];
            let mut y_nan = DeviceVec::from_slice(client, &nan_vec);
            gemv(
                client,
                trans,
                F::from_f64_lossy(2.0),
                &a_dev,
                &x_dev,
                F::from_f64_lossy(0.0),
                &mut y_nan,
            )
            .unwrap();
            let mut exp_zero = vec![0.0; y_len];
            cpu_gemm(
                trans,
                Transpose::NoTrans,
                y_len,
                1,
                x_len,
                2.0,
                &a64,
                m,
                &x64,
                x_len,
                0.0,
                &mut exp_zero,
                y_len,
            );
            let err0 = rel_inf_err(&y_nan.to_vec(client).unwrap(), &exp_zero);
            assert!(err0 < tol, "gemv beta=0 {trans:?} {m}x{n} err={err0:e}");
        }
    }
}

fn test_trsv<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    for &n in &[1usize, 17, 32, 33, 97, 160] {
        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            for &trans in &[Transpose::NoTrans, Transpose::Trans] {
                for &diag in &[Diag::NonUnit, Diag::Unit] {
                    let (a64, af) = build_triangular_col_major::<F>(n, uplo, diag, 400 + n as u64);
                    let (x_true64, _) = gen_vec::<F>(n, 450 + n as u64);
                    let mut b64 = vec![0.0; n];
                    cpu_gemm(
                        trans,
                        Transpose::NoTrans,
                        n,
                        1,
                        n,
                        1.0,
                        &a64,
                        n,
                        &x_true64,
                        n,
                        0.0,
                        &mut b64,
                        n,
                    );
                    let bf: Vec<F> = b64.iter().map(|&v| F::from_f64_lossy(v)).collect();

                    let a_dev = DenseMatrix::from_col_major(client, n, n, &af).unwrap();
                    let mut x_dev = DeviceVec::from_slice(client, &bf);
                    trsv(client, uplo, trans, diag, &a_dev, &mut x_dev).unwrap();

                    let err = rel_inf_err(&x_dev.to_vec(client).unwrap(), &x_true64);
                    assert!(
                        err < tol,
                        "trsv n={n} {uplo:?} {trans:?} {diag:?} err={err:e}"
                    );
                }
            }
        }
    }
}

// ============================================================================
// Suite 3: BLAS-3 gemm, syrk, trsm
// ============================================================================

fn test_gemm<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-12 } else { 1e-4 };

    let shapes = [
        (1, 1, 1),
        (17, 23, 19),
        (64, 64, 64),
        (131, 97, 73),
        (132, 260, 52),
        (195, 140, 80),
        (256, 256, 128),
        (33, 29, 0), // k == 0 edge case
    ];

    for &(m, n, k) in &shapes {
        for &trans_a in &[Transpose::NoTrans, Transpose::Trans] {
            for &trans_b in &[Transpose::NoTrans, Transpose::Trans] {
                let (ar, ac) = match trans_a {
                    Transpose::NoTrans => (m, k),
                    Transpose::Trans => (k, m),
                };
                let (br, bc) = match trans_b {
                    Transpose::NoTrans => (k, n),
                    Transpose::Trans => (n, k),
                };
                let (a64, af) = gen_col_major::<F>(ar, ac, 500 + (m * 7 + n) as u64);
                let (b64, bf) = gen_col_major::<F>(br, bc, 600 + (k * 11 + n) as u64);
                let (c0_64, c0_f) = gen_col_major::<F>(m, n, 700 + (m + n) as u64);

                let a_dev = DenseMatrix::from_col_major(client, ar, ac, &af).unwrap();
                let b_dev = DenseMatrix::from_col_major(client, br, bc, &bf).unwrap();

                // General alpha, beta
                let alpha = 1.375;
                let beta = -0.75;
                let mut c_dev = DenseMatrix::from_col_major(client, m, n, &c0_f).unwrap();
                gemm(
                    client,
                    trans_a,
                    trans_b,
                    F::from_f64_lossy(alpha),
                    &a_dev,
                    &b_dev,
                    F::from_f64_lossy(beta),
                    &mut c_dev,
                )
                .unwrap();

                let mut expected = c0_64.clone();
                cpu_gemm(
                    trans_a,
                    trans_b,
                    m,
                    n,
                    k,
                    alpha,
                    &a64,
                    ar.max(1),
                    &b64,
                    br.max(1),
                    beta,
                    &mut expected,
                    m,
                );
                let err = rel_inf_err(&c_dev.to_col_major_vec(client).unwrap(), &expected);
                assert!(
                    err < tol,
                    "gemm {trans_a:?}/{trans_b:?} ({m},{n},{k}) err={err:e}"
                );

                // NaN-safe beta == 0
                let nan_c = vec![F::from_f64_lossy(f64::NAN); m * n];
                let mut c_nan = DenseMatrix::from_col_major(client, m, n, &nan_c).unwrap();
                gemm(
                    client,
                    trans_a,
                    trans_b,
                    F::from_f64_lossy(-2.0),
                    &a_dev,
                    &b_dev,
                    F::from_f64_lossy(0.0),
                    &mut c_nan,
                )
                .unwrap();
                let mut exp0 = vec![0.0; m * n];
                cpu_gemm(
                    trans_a,
                    trans_b,
                    m,
                    n,
                    k,
                    -2.0,
                    &a64,
                    ar.max(1),
                    &b64,
                    br.max(1),
                    0.0,
                    &mut exp0,
                    m,
                );
                let err0 = rel_inf_err(&c_nan.to_col_major_vec(client).unwrap(), &exp0);
                assert!(
                    err0 < tol,
                    "gemm beta=0 {trans_a:?}/{trans_b:?} ({m},{n},{k}) err={err0:e}"
                );
            }
        }
    }
}

fn test_syrk<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-12 } else { 1e-4 };
    let sentinel = 4242.5;

    for &(n, k) in &[(1, 3), (37, 29), (64, 48), (135, 70)] {
        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            for &trans in &[Transpose::NoTrans, Transpose::Trans] {
                let (ar, ac) = match trans {
                    Transpose::NoTrans => (n, k),
                    Transpose::Trans => (k, n),
                };
                let (a64, af) = gen_col_major::<F>(ar, ac, 800 + (n * 13 + k) as u64);
                let (mut c0_64, mut c0_f) = gen_col_major::<F>(n, n, 850 + n as u64);

                // Seed opposite triangle with a distinctive sentinel to confirm syrk leaves it untouched.
                for col in 0..n {
                    for row in 0..n {
                        let inactive = match uplo {
                            Uplo::Lower => row < col,
                            Uplo::Upper => row > col,
                        };
                        if inactive {
                            c0_64[row + col * n] = sentinel;
                            c0_f[row + col * n] = F::from_f64_lossy(sentinel);
                        }
                    }
                }

                let a_dev = DenseMatrix::from_col_major(client, ar, ac, &af).unwrap();
                let mut c_dev = DenseMatrix::from_col_major(client, n, n, &c0_f).unwrap();

                let alpha = -1.25;
                let beta = 0.875;
                syrk(
                    client,
                    uplo,
                    trans,
                    F::from_f64_lossy(alpha),
                    &a_dev,
                    F::from_f64_lossy(beta),
                    &mut c_dev,
                )
                .unwrap();

                let mut full_expected = c0_64.clone();
                let trans_b = match trans {
                    Transpose::NoTrans => Transpose::Trans,
                    Transpose::Trans => Transpose::NoTrans,
                };
                cpu_gemm(
                    trans,
                    trans_b,
                    n,
                    n,
                    k,
                    alpha,
                    &a64,
                    ar,
                    &a64,
                    ar,
                    beta,
                    &mut full_expected,
                    n,
                );
                // Restore sentinel on inactive triangle in reference.
                for col in 0..n {
                    for row in 0..n {
                        let inactive = match uplo {
                            Uplo::Lower => row < col,
                            Uplo::Upper => row > col,
                        };
                        if inactive {
                            full_expected[row + col * n] = sentinel;
                        }
                    }
                }

                let got = c_dev.to_col_major_vec(client).unwrap();
                let err = rel_inf_err(&got, &full_expected);
                assert!(err < tol, "syrk {uplo:?}/{trans:?} ({n},{k}) err={err:e}");
            }
        }
    }
}

fn test_trsm<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    for &(m, n) in &[(73usize, 45usize), (260usize, 132usize)] {
        for &side in &[Side::Left, Side::Right] {
            let a_dim = match side {
                Side::Left => m,
                Side::Right => n,
            };
            for &uplo in &[Uplo::Lower, Uplo::Upper] {
                for &trans in &[Transpose::NoTrans, Transpose::Trans] {
                    for &diag in &[Diag::NonUnit, Diag::Unit] {
                        let (a64, af) =
                            build_triangular_col_major::<F>(a_dim, uplo, diag, 900 + a_dim as u64);
                        let (x_true64, _) = gen_col_major::<F>(m, n, 950 + m as u64);
                        let alpha = -2.25;

                        // Construct B such that op(A) * X = alpha * B (Left) or X * op(A) = alpha * B (Right)
                        // => B = (1 / alpha) * (op(A) * X) or (1 / alpha) * (X * op(A)).
                        let mut b64 = vec![0.0; m * n];
                        match side {
                            Side::Left => cpu_gemm(
                                trans,
                                Transpose::NoTrans,
                                m,
                                n,
                                m,
                                1.0 / alpha,
                                &a64,
                                m,
                                &x_true64,
                                m,
                                0.0,
                                &mut b64,
                                m,
                            ),
                            Side::Right => cpu_gemm(
                                Transpose::NoTrans,
                                trans,
                                m,
                                n,
                                n,
                                1.0 / alpha,
                                &x_true64,
                                m,
                                &a64,
                                n,
                                0.0,
                                &mut b64,
                                m,
                            ),
                        }
                        let bf: Vec<F> = b64.iter().map(|&v| F::from_f64_lossy(v)).collect();

                        let a_dev = DenseMatrix::from_col_major(client, a_dim, a_dim, &af).unwrap();
                        let mut b_dev = DenseMatrix::from_col_major(client, m, n, &bf).unwrap();

                        trsm(
                            client,
                            side,
                            uplo,
                            trans,
                            diag,
                            F::from_f64_lossy(alpha),
                            &a_dev,
                            &mut b_dev,
                        )
                        .unwrap();

                        let err = rel_inf_err(&b_dev.to_col_major_vec(client).unwrap(), &x_true64);
                        assert!(
                            err < tol,
                            "trsm ({m}x{n}) {side:?} {uplo:?} {trans:?} {diag:?} err={err:e}"
                        );
                    }
                }
            }
        }
    }

    // NaN-safe alpha == 0
    let (_, af) = build_triangular_col_major::<F>(35, Uplo::Lower, Diag::NonUnit, 999);
    let a_dev = DenseMatrix::from_col_major(client, 35, 35, &af).unwrap();
    let mut b_nan =
        DenseMatrix::from_col_major(client, 35, 19, &[F::from_f64_lossy(f64::NAN); 35 * 19])
            .unwrap();
    trsm(
        client,
        Side::Left,
        Uplo::Lower,
        Transpose::NoTrans,
        Diag::NonUnit,
        F::from_f64_lossy(0.0),
        &a_dev,
        &mut b_nan,
    )
    .unwrap();
    for v in b_nan.to_col_major_vec(client).unwrap() {
        assert_eq!(v.to_f64_val(), 0.0);
    }
}

// ============================================================================
// Suite 4: Blocked Dense Cholesky (potrf, potrf_device_status, potrs, potrs_vec)
// ============================================================================

fn test_cholesky<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 1e-3 };
    let sentinel = 1337.25;

    for &n in &[1usize, 19, 32, 33, 95, 160] {
        let (a64, mut af) = build_spd_col_major::<F>(n, 1100 + n as u64, 1.5);
        // Seed strictly upper triangle with sentinel to confirm potrf never touches it.
        for col in 0..n {
            for row in 0..col {
                af[row + col * n] = F::from_f64_lossy(sentinel);
            }
        }

        let mut l_dev = DenseMatrix::from_col_major(client, n, n, &af).unwrap();
        potrf(client, &mut l_dev).unwrap();

        let l_host = l_dev.to_col_major_vec(client).unwrap();
        // Verify strictly upper triangle untouched and extract L.
        let mut l64 = vec![0.0; n * n];
        for col in 0..n {
            for row in 0..n {
                if row < col {
                    assert_eq!(
                        l_host[row + col * n].to_f64_val(),
                        sentinel,
                        "potrf modified strictly upper triangle at ({row},{col})"
                    );
                } else {
                    l64[row + col * n] = l_host[row + col * n].to_f64_val();
                }
            }
        }

        // Verify L * L^T == A
        let mut llt = vec![0.0; n * n];
        cpu_gemm(
            Transpose::NoTrans,
            Transpose::Trans,
            n,
            n,
            n,
            1.0,
            &l64,
            n,
            &l64,
            n,
            0.0,
            &mut llt,
            n,
        );
        let llt_f: Vec<F> = llt.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let fac_err = rel_inf_err(&llt_f, &a64);
        assert!(fac_err < tol, "potrf n={n} ||L L^T - A|| err={fac_err:e}");

        // Single-RHS potrs_vec
        let (x_true64, _) = gen_vec::<F>(n, 1200 + n as u64);
        let mut b64 = vec![0.0; n];
        cpu_gemm(
            Transpose::NoTrans,
            Transpose::NoTrans,
            n,
            1,
            n,
            1.0,
            &a64,
            n,
            &x_true64,
            n,
            0.0,
            &mut b64,
            n,
        );
        let bf: Vec<F> = b64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let mut x_dev = DeviceVec::from_slice(client, &bf);
        potrs_vec(client, &l_dev, &mut x_dev).unwrap();
        let vec_err = rel_inf_err(&x_dev.to_vec(client).unwrap(), &x_true64);
        assert!(vec_err < tol, "potrs_vec n={n} err={vec_err:e}");

        // Multi-RHS potrs (nrhs = 41 exercises multi-block trsm columns)
        let nrhs = 41;
        let (xmat_true64, _) = gen_col_major::<F>(n, nrhs, 1300 + n as u64);
        let mut bmat64 = vec![0.0; n * nrhs];
        cpu_gemm(
            Transpose::NoTrans,
            Transpose::NoTrans,
            n,
            nrhs,
            n,
            1.0,
            &a64,
            n,
            &xmat_true64,
            n,
            0.0,
            &mut bmat64,
            n,
        );
        let bmat_f: Vec<F> = bmat64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let mut xmat_dev = DenseMatrix::from_col_major(client, n, nrhs, &bmat_f).unwrap();
        potrs(client, &l_dev, &mut xmat_dev).unwrap();
        let mat_err = rel_inf_err(&xmat_dev.to_col_major_vec(client).unwrap(), &xmat_true64);
        assert!(mat_err < tol, "potrs n={n} err={mat_err:e}");
    }

    // Exercise batched-trtri + ping-pong GEMM potrs fast path (both macro_blk=256 and 512)
    // with non-multiple-of-64 sizes and non-multiple-of-4 RHS counts.
    for &(n, nrhs) in &[(300usize, 17usize), (1040usize, 17usize)] {
        let mut a_host = vec![F::from_f64_lossy(0.0); n * n];
        for c in 0..n {
            for r in 0..n {
                let val = if r == c {
                    (n as f64) * 0.25 + 8.0 + ((r % 7) as f64) * 0.5
                } else {
                    let diff = (r as f64 - c as f64).abs();
                    0.5 / (1.0 + diff * diff)
                };
                a_host[r + c * n] = F::from_f64_lossy(val);
            }
        }
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
        let (x_true64, x_true_f) = gen_col_major::<F>(n, nrhs, 1350 + n as u64);
        let x_true_dev = DenseMatrix::from_col_major(client, n, nrhs, &x_true_f).unwrap();
        let mut b_dev = DenseMatrix::zeros(client, n, nrhs);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::from_f64_lossy(1.0),
            &a_dev,
            &x_true_dev,
            F::from_f64_lossy(0.0),
            &mut b_dev,
        )
        .unwrap();
        let mut l_dev = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
        potrf(client, &mut l_dev).unwrap();
        potrs(client, &l_dev, &mut b_dev).unwrap();
        let mat_err = rel_inf_err(&b_dev.to_col_major_vec(client).unwrap(), &x_true64);
        assert!(
            mat_err < tol,
            "potrs(Lower) n={n} nrhs={nrhs} err={mat_err:e}"
        );
    }

    // Non-SPD pivot detection across panels (1-based pivots: 1, 17, 33, 75)
    let n_bad = 96;
    for &bad_pivot in &[1usize, 17, 33, 75] {
        let (_, mut af) = build_spd_col_major::<F>(n_bad, 1400, 2.0);
        // Zero out diagonal at 0-based index `bad_pivot - 1` (and flip sign to ensure non-SPD).
        let idx = bad_pivot - 1;
        af[idx + idx * n_bad] = F::from_f64_lossy(-0.5);
        // Also corrupt a later pivot to verify potrf reports the FIRST failing pivot!
        if bad_pivot < n_bad {
            let later = n_bad - 1;
            af[later + later * n_bad] = F::from_f64_lossy(-10.0);
        }

        let mut a_dev = DenseMatrix::from_col_major(client, n_bad, n_bad, &af).unwrap();
        let err = potrf(client, &mut a_dev).unwrap_err();
        match err {
            LibreSparseError::NotPositiveDefinite { pivot } => {
                assert_eq!(
                    pivot, bad_pivot,
                    "expected first non-SPD pivot {bad_pivot}, got {pivot}"
                );
            }
            other => panic!("expected NotPositiveDefinite, got {other:?}"),
        }

        // Also check device-resident status API directly.
        let mut a_dev2 = DenseMatrix::from_col_major(client, n_bad, n_bad, &af).unwrap();
        let status = potrf_device_status(client, &mut a_dev2).unwrap();
        assert_eq!(status.read_info(client).unwrap(), bad_pivot as i32);
    }

    // Indefinite Schur complement: all initial diagonals are +1, but A = [[1, 2], [2, 1]]
    // embedded in a 65x65 identity matrix at indices (31, 32) -> fails at pivot 33 (2nd panel)!
    let n_schur = 65;
    let mut schur = vec![F::from_f64_lossy(0.0); n_schur * n_schur];
    for i in 0..n_schur {
        schur[i + i * n_schur] = F::from_f64_lossy(1.0);
    }
    schur[32 + 31 * n_schur] = F::from_f64_lossy(2.0);
    schur[31 + 32 * n_schur] = F::from_f64_lossy(2.0);
    let mut s_dev = DenseMatrix::from_col_major(client, n_schur, n_schur, &schur).unwrap();
    match potrf(client, &mut s_dev) {
        Err(LibreSparseError::NotPositiveDefinite { pivot }) => assert_eq!(pivot, 33),
        other => panic!("expected NotPositiveDefinite at pivot 33, got {other:?}"),
    }
}

// ============================================================================
// Suite 5: Blocked Householder QR (geqrf, ormqr, ormqr_vec, qr_solve, qr_solve_mat)
// ============================================================================

fn test_qr<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    // Factor & verify orthogonality (Q^T Q = I) and reconstruction (Q R = A) across shapes.
    for &(m, n) in &[(1, 1), (19, 19), (65, 65), (130, 97), (45, 110)] {
        let (a64, af) = gen_col_major::<F>(m, n, 2000 + (m * 17 + n) as u64);
        let mut qr_dev = DenseMatrix::from_col_major(client, m, n, &af).unwrap();
        let tau = geqrf(client, &mut qr_dev).unwrap();
        assert_eq!(tau.len(), m.min(n));

        // Form explicit m x m orthogonal factor Q = Q * I_m.
        let mut q_dev = DenseMatrix::<F>::identity(client, m);
        ormqr(client, Transpose::NoTrans, &qr_dev, &tau, &mut q_dev).unwrap();

        let q_host = q_dev.to_col_major_vec(client).unwrap();
        let q64: Vec<f64> = q_host.iter().map(|v| v.to_f64_val()).collect();

        // Check Q^T * Q == I_m
        let mut qtq = vec![0.0; m * m];
        cpu_gemm(
            Transpose::Trans,
            Transpose::NoTrans,
            m,
            m,
            m,
            1.0,
            &q64,
            m,
            &q64,
            m,
            0.0,
            &mut qtq,
            m,
        );
        let mut max_orth_err = 0.0f64;
        for col in 0..m {
            for row in 0..m {
                let target = if row == col { 1.0 } else { 0.0 };
                max_orth_err = max_orth_err.max((qtq[row + col * m] - target).abs());
            }
        }
        assert!(
            max_orth_err < tol,
            "QR orthogonality ({m}x{n}) max_err={max_orth_err:e}"
        );

        // Extract upper-trapezoidal R (m x n) from qr_dev and verify Q * R == A.
        let qr_host = qr_dev.to_col_major_vec(client).unwrap();
        let mut r64 = vec![0.0; m * n];
        for col in 0..n {
            for row in 0..m {
                if row <= col {
                    r64[row + col * m] = qr_host[row + col * m].to_f64_val();
                }
            }
        }
        let mut recon = vec![0.0; m * n];
        cpu_gemm(
            Transpose::NoTrans,
            Transpose::NoTrans,
            m,
            n,
            m,
            1.0,
            &q64,
            m,
            &r64,
            m,
            0.0,
            &mut recon,
            m,
        );
        let recon_f: Vec<F> = recon.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let recon_err = rel_inf_err(&recon_f, &a64);
        assert!(
            recon_err < tol,
            "QR reconstruction ({m}x{n}) ||Q R - A|| err={recon_err:e}"
        );

        // Verify ormqr(Trans) followed by ormqr(NoTrans) is identity on a matrix and a vector.
        let (c64, cf) = gen_col_major::<F>(m, 23, 2100);
        let mut c_dev = DenseMatrix::from_col_major(client, m, 23, &cf).unwrap();
        ormqr(client, Transpose::Trans, &qr_dev, &tau, &mut c_dev).unwrap();
        ormqr(client, Transpose::NoTrans, &qr_dev, &tau, &mut c_dev).unwrap();
        let rt_err = rel_inf_err(&c_dev.to_col_major_vec(client).unwrap(), &c64);
        assert!(rt_err < tol, "ormqr roundtrip ({m}x{n}) err={rt_err:e}");

        let (v64, vf) = gen_vec::<F>(m, 2200);
        let mut v_dev = DeviceVec::from_slice(client, &vf);
        ormqr_vec(client, Transpose::Trans, &qr_dev, &tau, &mut v_dev).unwrap();
        ormqr_vec(client, Transpose::NoTrans, &qr_dev, &tau, &mut v_dev).unwrap();
        let vrt_err = rel_inf_err(&v_dev.to_vec(client).unwrap(), &v64);
        assert!(
            vrt_err < tol,
            "ormqr_vec roundtrip ({m}x{n}) err={vrt_err:e}"
        );
    }

    // Least-squares solve: square (73x73) and overdetermined (160x73) with non-zero residual.
    for &(m, n) in &[(73usize, 73usize), (160, 73)] {
        let (mut a64, _) = gen_col_major::<F>(m, n, 2300 + m as u64);
        // Boost diagonal of top n x n block to ensure full column rank & good conditioning.
        for i in 0..n {
            a64[i + i * m] += 4.0;
        }
        let af: Vec<F> = a64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let a_dev = DenseMatrix::from_col_major(client, m, n, &af).unwrap();

        let (x_true64, _) = gen_vec::<F>(n, 2400);
        let mut b64 = vec![0.0; m];
        cpu_gemm(
            Transpose::NoTrans,
            Transpose::NoTrans,
            m,
            1,
            n,
            1.0,
            &a64,
            m,
            &x_true64,
            n,
            0.0,
            &mut b64,
            m,
        );

        // Add an orthogonal perturbation r_perp when overdetermined? Even simpler: verify normal
        // equations A^T (A x - b) = 0 on arbitrary b AND exact x_true recovery on consistent b!
        let bf: Vec<F> = b64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let b_dev = DeviceVec::from_slice(client, &bf);
        let x_sol = qr_solve(client, &a_dev, &b_dev).unwrap();
        let sol_err = rel_inf_err(&x_sol.to_vec(client).unwrap(), &x_true64);
        assert!(
            sol_err < tol,
            "qr_solve ({m}x{n}) consistent err={sol_err:e}"
        );

        // Overdetermined inconsistent RHS: verify normal equations A^T (A x - b) == 0.
        if m > n {
            let (b_arb64, b_arb_f) = gen_vec::<F>(m, 2500);
            let b_arb_dev = DeviceVec::from_slice(client, &b_arb_f);
            let x_ls = qr_solve(client, &a_dev, &b_arb_dev).unwrap();
            let x_ls64: Vec<f64> = x_ls
                .to_vec(client)
                .unwrap()
                .iter()
                .map(|v| v.to_f64_val())
                .collect();
            let mut resid = b_arb64.clone();
            cpu_gemm(
                Transpose::NoTrans,
                Transpose::NoTrans,
                m,
                1,
                n,
                1.0,
                &a64,
                m,
                &x_ls64,
                n,
                -1.0,
                &mut resid,
                m,
            );
            let mut at_r = vec![0.0; n];
            cpu_gemm(
                Transpose::Trans,
                Transpose::NoTrans,
                n,
                1,
                m,
                1.0,
                &a64,
                m,
                &resid,
                m,
                0.0,
                &mut at_r,
                n,
            );
            let max_normal = at_r.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            assert!(
                max_normal < tol * 10.0,
                "qr_solve normal eq residual ({m}x{n}) = {max_normal:e}"
            );
        }

        // Multi-RHS qr_solve_mat (nrhs = 19)
        let nrhs = 19;
        let (xm_true64, _) = gen_col_major::<F>(n, nrhs, 2600);
        let mut bm64 = vec![0.0; m * nrhs];
        cpu_gemm(
            Transpose::NoTrans,
            Transpose::NoTrans,
            m,
            nrhs,
            n,
            1.0,
            &a64,
            m,
            &xm_true64,
            n,
            0.0,
            &mut bm64,
            m,
        );
        let bm_f: Vec<F> = bm64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let bm_dev = DenseMatrix::from_col_major(client, m, nrhs, &bm_f).unwrap();
        let xm_sol = qr_solve_mat(client, &a_dev, &bm_dev).unwrap();
        let m_err = rel_inf_err(&xm_sol.to_col_major_vec(client).unwrap(), &xm_true64);
        assert!(m_err < tol, "qr_solve_mat ({m}x{n}) err={m_err:e}");
    }

    // Tall TSQR + two-level wide WY test (m = 1600 >= TSQR_MIN_M, n = 150 > NB=64) + wide ormqr.
    {
        let (m, n) = (1600usize, 150usize);
        let (a64, af) = gen_col_major::<F>(m, n, 2700);
        let mut qr_dev = DenseMatrix::from_col_major(client, m, n, &af).unwrap();
        let tau = geqrf(client, &mut qr_dev).unwrap();

        // Check wide ormqr (cn = 160 > 128) roundtrip: Q * (Q^T * C) == C.
        let cn = 160usize;
        let (c64, cf) = gen_col_major::<F>(m, cn, 2750);
        let mut c_dev = DenseMatrix::from_col_major(client, m, cn, &cf).unwrap();
        ormqr(client, Transpose::Trans, &qr_dev, &tau, &mut c_dev).unwrap();
        ormqr(client, Transpose::NoTrans, &qr_dev, &tau, &mut c_dev).unwrap();
        let rt_err = rel_inf_err(&c_dev.to_col_major_vec(client).unwrap(), &c64);
        assert!(rt_err < tol, "tall wide ormqr roundtrip err={rt_err:e}");

        // Check Q_thin = Q * [I_n; 0] orthogonality and Q_thin * R == A.
        let mut eye_n = vec![F::from_f64_lossy(0.0); m * n];
        for i in 0..n {
            eye_n[i + i * m] = F::from_f64_lossy(1.0);
        }
        let mut q_dev = DenseMatrix::from_col_major(client, m, n, &eye_n).unwrap();
        ormqr(client, Transpose::NoTrans, &qr_dev, &tau, &mut q_dev).unwrap();
        let q64: Vec<f64> = q_dev
            .to_col_major_vec(client)
            .unwrap()
            .iter()
            .map(|v| v.to_f64_val())
            .collect();

        let mut qtq = vec![0.0; n * n];
        cpu_gemm(
            Transpose::Trans,
            Transpose::NoTrans,
            n,
            n,
            m,
            1.0,
            &q64,
            m,
            &q64,
            m,
            0.0,
            &mut qtq,
            n,
        );
        let mut max_orth = 0.0f64;
        for col in 0..n {
            for row in 0..n {
                let target = if row == col { 1.0 } else { 0.0 };
                max_orth = max_orth.max((qtq[row + col * n] - target).abs());
            }
        }
        assert!(
            max_orth < tol,
            "tall TSQR orthogonality max_err={max_orth:e}"
        );

        let qr_host = qr_dev.to_col_major_vec(client).unwrap();
        let mut r64 = vec![0.0; n * n];
        for col in 0..n {
            for row in 0..=col {
                r64[row + col * n] = qr_host[row + col * m].to_f64_val();
            }
        }
        let mut recon = vec![0.0; m * n];
        cpu_gemm(
            Transpose::NoTrans,
            Transpose::NoTrans,
            m,
            n,
            n,
            1.0,
            &q64,
            m,
            &r64,
            n,
            0.0,
            &mut recon,
            m,
        );
        let recon_f: Vec<F> = recon.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let recon_err = rel_inf_err(&recon_f, &a64);
        assert!(
            recon_err < tol,
            "tall TSQR reconstruction ||Q R - A|| err={recon_err:e}"
        );
    }

    // Tall-skinny single-macro-panel CholeskyQR2 regression test (m = 512 >= CHOLQR_MIN_M,
    // n = 64 == macro_nb > QR_BLOCK_SIZE, trailing_cols == 0 => need_macro_t == false).
    {
        let (m, n) = (512usize, 64usize);
        let (a64, af) = gen_col_major::<F>(m, n, 2850);
        let mut qr_dev = DenseMatrix::from_col_major(client, m, n, &af).unwrap();
        let tau = geqrf(client, &mut qr_dev).unwrap();

        let qr_host = qr_dev.to_col_major_vec(client).unwrap();
        let mut r_mat = vec![F::from_f64_lossy(0.0); m * n];
        for col in 0..n {
            for row in 0..=col {
                r_mat[row + col * m] = qr_host[row + col * m];
            }
        }
        let mut recon_dev = DenseMatrix::from_col_major(client, m, n, &r_mat).unwrap();
        ormqr(client, Transpose::NoTrans, &qr_dev, &tau, &mut recon_dev).unwrap();
        let recon_err = rel_inf_err(&recon_dev.to_col_major_vec(client).unwrap(), &a64);
        assert!(
            recon_err < tol,
            "tall-skinny CholeskyQR2 (512x64) ||Q R - A|| err={recon_err:e}"
        );
    }

    // Zero column & rank-deficient edge cases (both small and tall TSQR paths).
    for &(m, n) in &[(40usize, 35usize), (1600, 64)] {
        let mut z_col = vec![F::from_f64_lossy(0.0); m * n];
        let mut z64 = vec![0.0f64; m * n];
        for col in 0..n {
            if col != 5 && col != 33 {
                for row in 0..m {
                    let v = det_val(3000 + (row + col * m) as u64);
                    z_col[row + col * m] = F::from_f64_lossy(v);
                    z64[row + col * m] = v;
                }
            }
        }
        let mut z_dev = DenseMatrix::from_col_major(client, m, n, &z_col).unwrap();
        let tau_z = geqrf(client, &mut z_dev).unwrap();
        for v in tau_z.to_vec(client).unwrap() {
            assert!(v.to_f64_val().is_finite());
        }
        let qr_z = z_dev.to_col_major_vec(client).unwrap();
        for v in &qr_z {
            assert!(v.to_f64_val().is_finite());
        }
        if m == 1600 {
            // Verify Q * R == A even with exact zero columns on the TSQR path!
            let mut r_mat = vec![F::from_f64_lossy(0.0); m * n];
            for col in 0..n {
                for row in 0..=col {
                    r_mat[row + col * m] = qr_z[row + col * m];
                }
            }
            let mut recon_dev = DenseMatrix::from_col_major(client, m, n, &r_mat).unwrap();
            ormqr(client, Transpose::NoTrans, &z_dev, &tau_z, &mut recon_dev).unwrap();
            let err = rel_inf_err(&recon_dev.to_col_major_vec(client).unwrap(), &z64);
            assert!(err < tol, "tall rank-deficient TSQR ||QR-A|| err={err:e}");
        }
    }

    // CholeskyQR2 fallback stress tests (m = 512 >= CHOLQR_MIN_M, n = 128 = 2 macro-panels):
    // 1. Severely ill-conditioned columns (10^-10..1) -> CholeskyQR2 fails cond check & falls back
    // 2. Duplicate columns (rank-deficient) -> CholeskyQR2 fails SPD check & falls back
    // 3. Near-overflow scale (1e20 in f32, 1e160 in f64) -> A^T A overflows, CholeskyQR2 falls back
    {
        let (m, n) = (512usize, 128usize);
        let overflow_scale = if F::is_f64() { 1e160_f64 } else { 1e20_f64 };
        for case in 0..3 {
            let (mut a64, _) = gen_col_major::<F>(m, n, 3500 + case * 100);
            match case {
                0 => {
                    // Geometric column scaling spanning 1e-10..1 + linear dependency perturbation.
                    for col in 0..n {
                        let scale = 10.0_f64.powf(-10.0 * (col as f64) / ((n - 1) as f64));
                        for row in 0..m {
                            a64[row + col * m] *= scale;
                        }
                    }
                }
                1 => {
                    // Duplicate columns across both macro-panels.
                    for &dup_col in &[7usize, 19, 63, 64, 95, 120] {
                        for row in 0..m {
                            a64[row + dup_col * m] = a64[row + (dup_col - 1) * m];
                        }
                    }
                }
                _ => {
                    // Scale entries so A^T A overflows while A itself is finite.
                    for v in &mut a64 {
                        *v *= overflow_scale;
                    }
                }
            }
            let af: Vec<F> = a64.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let a64_exact: Vec<f64> = af.iter().map(|v| v.to_f64_val()).collect();
            let mut qr_dev = DenseMatrix::from_col_major(client, m, n, &af).unwrap();
            let tau = geqrf(client, &mut qr_dev).unwrap();

            let qr_host = qr_dev.to_col_major_vec(client).unwrap();
            assert!(
                tau.to_vec(client)
                    .unwrap()
                    .iter()
                    .all(|v| v.to_f64_val().is_finite()),
                "QR fallback case {case}: non-finite tau"
            );
            assert!(
                qr_host.iter().all(|v| v.to_f64_val().is_finite()),
                "QR fallback case {case}: non-finite R/V"
            );

            // Verify Q * R == A via ormqr (handles huge scale without f64 overflow).
            let mut r_mat = vec![F::from_f64_lossy(0.0); m * n];
            for col in 0..n {
                for row in 0..=col {
                    r_mat[row + col * m] = qr_host[row + col * m];
                }
            }
            let mut recon_dev = DenseMatrix::from_col_major(client, m, n, &r_mat).unwrap();
            ormqr(client, Transpose::NoTrans, &qr_dev, &tau, &mut recon_dev).unwrap();
            let recon_err = rel_inf_err(&recon_dev.to_col_major_vec(client).unwrap(), &a64_exact);
            assert!(
                recon_err < tol,
                "QR fallback case {case} ||Q R - A|| err={recon_err:e}"
            );

            // Verify orthogonality of Q^T * (Q * C) == C on a 64-column RHS.
            let (c64, cf) = gen_col_major::<F>(m, 64, 3900 + case * 17);
            let mut c_dev = DenseMatrix::from_col_major(client, m, 64, &cf).unwrap();
            ormqr(client, Transpose::NoTrans, &qr_dev, &tau, &mut c_dev).unwrap();
            ormqr(client, Transpose::Trans, &qr_dev, &tau, &mut c_dev).unwrap();
            let rt_err = rel_inf_err(&c_dev.to_col_major_vec(client).unwrap(), &c64);
            assert!(
                rt_err < tol,
                "QR fallback case {case} ormqr roundtrip err={rt_err:e}"
            );
        }
    }
}

/// Verifies all large-matrix `gemm` and `syrk` fast paths (`tile64_vec4`, `tile128_vec4`,
/// Split-K, and compact triangular dispatch) across `n ∈ {256, 512, 1024, 1536}` and all
/// transpose / uplo / beta combinations via exact sampled CPU dot products plus full
/// inactive-triangle sentinel preservation.
fn test_gemm_syrk_large_fast_paths<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 2e-4 };
    let sentinel = 4242.5;

    let sample_coords = |n: usize| -> Vec<(usize, usize)> {
        let mut pts = Vec::with_capacity(200);
        // Corners, tile boundaries, and diagonal-straddling vec4 quads
        for &r in &[0, 1, 2, 3, 63, 64, 127, 128, n / 2, n - 4, n - 2, n - 1] {
            if r < n {
                pts.push((r, r));
                if r + 1 < n {
                    pts.push((r + 1, r));
                    pts.push((r, r + 1));
                }
                if r + 3 < n {
                    pts.push((r + 3, r));
                    pts.push((r, r + 3));
                }
            }
        }
        // Strided interior points across every tile
        for i in 0..96usize {
            let r = (i * 97 + 13) % n;
            let c = (i * 193 + 29) % n;
            pts.push((r, c));
        }
        pts
    };

    for &n in &[256usize, 512, 1024, 1536] {
        let k = n;
        let pts = sample_coords(n);
        let (a64, af) = gen_col_major::<F>(n, k, 9100 + n as u64);
        let (b64, bf) = gen_col_major::<F>(k, n, 9200 + n as u64);
        let (c0_64, c0_f) = gen_col_major::<F>(n, n, 9300 + n as u64);

        let a_dev = DenseMatrix::from_col_major(client, n, k, &af).unwrap();
        let b_dev = DenseMatrix::from_col_major(client, k, n, &bf).unwrap();

        // GEMM: all 4 transpose combinations, both (alpha=1, beta=0) and (alpha=1.25, beta=-0.5)
        for &trans_a in &[Transpose::NoTrans, Transpose::Trans] {
            for &trans_b in &[Transpose::NoTrans, Transpose::Trans] {
                for &(alpha, beta) in &[(1.0, 0.0), (1.25, -0.5)] {
                    let mut c_dev = if beta == 0.0 {
                        let nan_c = vec![F::from_f64_lossy(f64::NAN); n * n];
                        DenseMatrix::from_col_major(client, n, n, &nan_c).unwrap()
                    } else {
                        DenseMatrix::from_col_major(client, n, n, &c0_f).unwrap()
                    };
                    gemm(
                        client,
                        trans_a,
                        trans_b,
                        F::from_f64_lossy(alpha),
                        &a_dev,
                        &b_dev,
                        F::from_f64_lossy(beta),
                        &mut c_dev,
                    )
                    .unwrap();
                    let got = c_dev.to_col_major_vec(client).unwrap();
                    let mut max_err = 0.0f64;
                    let mut max_ref = 1.0f64;
                    for &(row, col) in &pts {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            let av = match trans_a {
                                Transpose::NoTrans => a64[row + p * n],
                                Transpose::Trans => a64[p + row * n],
                            };
                            let bv = match trans_b {
                                Transpose::NoTrans => b64[p + col * n],
                                Transpose::Trans => b64[col + p * n],
                            };
                            acc += av * bv;
                        }
                        let exp = if beta == 0.0 {
                            alpha * acc
                        } else {
                            alpha * acc + beta * c0_64[row + col * n]
                        };
                        let gv = got[row + col * n].to_f64_val();
                        assert!(gv.is_finite(), "large gemm non-finite at ({row},{col})");
                        max_err = max_err.max((gv - exp).abs());
                        max_ref = max_ref.max(exp.abs());
                    }
                    let err = max_err / max_ref;
                    assert!(
                        err < tol,
                        "large gemm n={n} {trans_a:?}/{trans_b:?} beta={beta} err={err:e}"
                    );
                }
            }
        }

        // SYRK: all 4 (uplo, trans) combinations, both beta=0 and beta=-0.5
        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            for &trans in &[Transpose::NoTrans, Transpose::Trans] {
                for &(alpha, beta) in &[(1.0, 0.0), (1.25, -0.5)] {
                    let mut c_init = c0_f.clone();
                    for col in 0..n {
                        for row in 0..n {
                            let inactive = match uplo {
                                Uplo::Lower => row < col,
                                Uplo::Upper => row > col,
                            };
                            if inactive {
                                c_init[row + col * n] = F::from_f64_lossy(sentinel);
                            } else if beta == 0.0 {
                                c_init[row + col * n] = F::from_f64_lossy(f64::NAN);
                            }
                        }
                    }
                    let mut c_dev = DenseMatrix::from_col_major(client, n, n, &c_init).unwrap();
                    syrk(
                        client,
                        uplo,
                        trans,
                        F::from_f64_lossy(alpha),
                        &a_dev,
                        F::from_f64_lossy(beta),
                        &mut c_dev,
                    )
                    .unwrap();
                    let got = c_dev.to_col_major_vec(client).unwrap();

                    // Check sampled active entries AND verify untouched triangle sentinels.
                    let mut max_err = 0.0f64;
                    let mut max_ref = 1.0f64;
                    for &(row, col) in &pts {
                        let inactive = match uplo {
                            Uplo::Lower => row < col,
                            Uplo::Upper => row > col,
                        };
                        let gv = got[row + col * n].to_f64_val();
                        if inactive {
                            assert_eq!(
                                gv, sentinel,
                                "large syrk n={n} {uplo:?}/{trans:?} corrupted inactive ({row},{col})"
                            );
                        } else {
                            let mut acc = 0.0f64;
                            for p in 0..k {
                                let av = match trans {
                                    Transpose::NoTrans => a64[row + p * n],
                                    Transpose::Trans => a64[p + row * n],
                                };
                                let bv = match trans {
                                    Transpose::NoTrans => a64[col + p * n],
                                    Transpose::Trans => a64[p + col * n],
                                };
                                acc += av * bv;
                            }
                            let exp = if beta == 0.0 {
                                alpha * acc
                            } else {
                                alpha * acc + beta * c0_64[row + col * n]
                            };
                            assert!(gv.is_finite(), "large syrk non-finite at ({row},{col})");
                            max_err = max_err.max((gv - exp).abs());
                            max_ref = max_ref.max(exp.abs());
                        }
                    }
                    let err = max_err / max_ref;
                    assert!(
                        err < tol,
                        "large syrk n={n} {uplo:?}/{trans:?} beta={beta} err={err:e}"
                    );
                }
            }
        }
    }

    // Exercise `f32` `jb = 128` Cholesky fast path (`potrf_128 + trtri_128 + trmm_*_128_vec4`)
    // across all backends (CUDA, WGPU-SPIRV, WGPU/WGSL) for both Lower and Upper triangles.
    if !F::is_f64() {
        let n = 1152usize;
        let sentinel = 777.5;
        let mut a_orig = vec![F::from_f64_lossy(0.0); n * n];
        for col in 0..n {
            for row in 0..n {
                let v = if row == col {
                    (n as f64) * 2.0 + 10.0
                } else {
                    let lo = row.min(col);
                    let hi = row.max(col);
                    (((lo * 131 + hi * 17 + 7) % 97) as f64 - 48.0) * 1e-3
                };
                a_orig[row + col * n] = F::from_f64_lossy(v);
            }
        }
        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            let mut af = a_orig.clone();
            for col in 0..n {
                for row in 0..n {
                    let inactive = match uplo {
                        Uplo::Lower => row < col,
                        Uplo::Upper => row > col,
                    };
                    if inactive {
                        af[row + col * n] = F::from_f64_lossy(sentinel);
                    }
                }
            }
            let mut a_dev = DenseMatrix::from_col_major(client, n, n, &af).unwrap();
            let status = potrf_uplo_device_status(client, uplo, &mut a_dev).unwrap();
            assert_eq!(status.read_info(client).unwrap(), 0);
            let got = a_dev.to_col_major_vec(client).unwrap();
            let mut max_err = 0.0f64;
            let mut max_ref = 0.0f64;
            for col in (0..n).step_by(24) {
                for row in (0..n).step_by(24) {
                    let inactive = match uplo {
                        Uplo::Lower => row < col,
                        Uplo::Upper => row > col,
                    };
                    if inactive {
                        assert_eq!(
                            got[row + col * n].to_f64_val(),
                            sentinel,
                            "large potrf n={n} {uplo:?} modified opposite triangle at ({row},{col})"
                        );
                    }
                    let mut acc = 0.0f64;
                    let kmax = row.min(col);
                    for k in 0..=kmax {
                        acc += match uplo {
                            Uplo::Lower => {
                                got[row + k * n].to_f64_val() * got[col + k * n].to_f64_val()
                            }
                            Uplo::Upper => {
                                got[k + row * n].to_f64_val() * got[k + col * n].to_f64_val()
                            }
                        };
                    }
                    let av = a_orig[row + col * n].to_f64_val();
                    max_err = max_err.max((acc - av).abs());
                    max_ref = max_ref.max(av.abs());
                }
            }
            let rel = max_err / max_ref;
            assert!(rel < 1e-4, "large potrf n={n} {uplo:?} rel err={rel:e}");
        }
    }
}

fn run_dense_blas_cholesky_qr_suite<F: TestFloat>(client: &Client) {
    test_dense_container::<F>(client);
    test_gemv::<F>(client);
    test_trsv::<F>(client);
    test_gemm::<F>(client);
    test_syrk::<F>(client);
    test_gemm_syrk_large_fast_paths::<F>(client);
    test_trsm::<F>(client);
    test_cholesky::<F>(client);
    test_qr::<F>(client);
}

mod upper_cholesky_sym_csr {
    use cubecl::prelude::*;

    use libresparse::{
        CsrMatrix, DenseMatrix, DeviceVec, Uplo, csr_spmv, potrf_uplo, potrf_uplo_device_status,
        potrs_uplo, potrs_vec_uplo,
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
        for (a, b) in got.iter().zip(expected.iter()) {
            let d = a.to_f64_val() - b.to_f64_val();
            num += d * d;
            let bv = b.to_f64_val();
            den += bv * bv;
        }
        num.sqrt() / den.sqrt().max(1e-30)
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
        rp.push(0);
        for iy in 0..ny {
            for ix in 0..nx {
                let r = iy * nx + ix;
                let mut entries = Vec::with_capacity(5);
                if iy > 0 {
                    entries.push((r - nx, -1.0));
                }
                if ix > 0 {
                    entries.push((r - 1, -1.0));
                }
                entries.push((r, 4.0 + diag_shift));
                if ix + 1 < nx {
                    entries.push((r + 1, -1.0));
                }
                if iy + 1 < ny {
                    entries.push((r + nx, -1.0));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(F::from_f64_lossy(v));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    // ------------------------------------------------------------------------------------------------
    // 1. Uplo::Upper Dense Cholesky + CsrMatrix::from_symmetric_triangle
    // ------------------------------------------------------------------------------------------------
    fn test_upper_cholesky_and_symmetric_csr<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

        for &n in &[25usize, 129, 260] {
            // Build SPD A = B^T B + 2*I, store upper triangle with poison NaN-free garbage in lower.
            let mut a_full = vec![0.0f64; n * n];
            for j in 0..n {
                for i in 0..=j {
                    let mut sum = 0.0;
                    for k in 0..4 {
                        sum += det_val((i * 31 + k * 7 + 1) as u64)
                            * det_val((j * 31 + k * 7 + 1) as u64);
                    }
                    if i == j {
                        sum += 3.0 + (i % 5) as f64 * 0.25;
                    }
                    a_full[i + j * n] = sum;
                    a_full[j + i * n] = sum;
                }
            }
            let mut a_upper_only: Vec<F> = vec![F::from_f64_lossy(0.0); n * n];
            for j in 0..n {
                for i in 0..n {
                    a_upper_only[i + j * n] = if i <= j {
                        F::from_f64_lossy(a_full[i + j * n])
                    } else {
                        F::from_f64_lossy(-9999.0) // must not be read!
                    };
                }
            }

            let mut a_dev = DenseMatrix::from_col_major(client, n, n, &a_upper_only).unwrap();
            let status = potrf_uplo_device_status(client, Uplo::Upper, &mut a_dev).unwrap();
            assert_eq!(status.read_info(client).unwrap(), 0);

            // Single RHS solve via potrs_vec_uplo
            let x_true: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 42)))
                .collect();
            let mut b_host = vec![0.0f64; n];
            for j in 0..n {
                for i in 0..n {
                    b_host[i] += a_full[i + j * n] * x_true[j].to_f64_val();
                }
            }
            let b_f: Vec<F> = b_host.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let mut x_dev = DeviceVec::from_slice(client, &b_f);
            potrs_vec_uplo(client, Uplo::Upper, &a_dev, &mut x_dev).unwrap();
            let x_got = x_dev.to_vec(client).unwrap();
            assert!(
                rel_err(&x_got, &x_true) < tol,
                "potrs_vec_uplo(Upper) n={n} rel_err={}",
                rel_err(&x_got, &x_true)
            );

            // Multi-RHS solve via potrs_uplo (both small nrhs=5 and batched-trtri nrhs=17)
            for &nrhs in &[5usize, 17usize] {
                let x_mat_true: Vec<F> = (0..n * nrhs)
                    .map(|i| F::from_f64_lossy(det_val(i as u64 + 1000 + nrhs as u64)))
                    .collect();
                let mut b_mat = vec![F::from_f64_lossy(0.0); n * nrhs];
                for col in 0..nrhs {
                    for j in 0..n {
                        let xj = x_mat_true[j + col * n].to_f64_val();
                        for i in 0..n {
                            let prev = b_mat[i + col * n].to_f64_val();
                            b_mat[i + col * n] = F::from_f64_lossy(prev + a_full[i + j * n] * xj);
                        }
                    }
                }
                let mut x_mat_dev = DenseMatrix::from_col_major(client, n, nrhs, &b_mat).unwrap();
                potrs_uplo(client, Uplo::Upper, &a_dev, &mut x_mat_dev).unwrap();
                let x_mat_got = x_mat_dev.to_col_major_vec(client).unwrap();
                assert!(
                    rel_err(&x_mat_got, &x_mat_true) < tol,
                    "potrs_uplo(Upper) n={n} nrhs={nrhs} rel_err={}",
                    rel_err(&x_mat_got, &x_mat_true)
                );
            }
        }

        // Large non-multiple-of-64/512 Uplo::Upper potrs_uplo (exercises macro_blk=512 in f32).
        {
            let n = 1040usize;
            let nrhs = 17usize;
            let mut a_host = vec![F::from_f64_lossy(0.0); n * n];
            for j in 0..n {
                for i in 0..n {
                    let val = if i == j {
                        (n as f64) * 0.25 + 8.0 + ((i % 7) as f64) * 0.5
                    } else {
                        let diff = (i as f64 - j as f64).abs();
                        0.5 / (1.0 + diff * diff)
                    };
                    a_host[i + j * n] = F::from_f64_lossy(val);
                }
            }
            let a_dev_full = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
            let x_true: Vec<F> = (0..n * nrhs)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 2000)))
                .collect();
            let x_true_dev = DenseMatrix::from_col_major(client, n, nrhs, &x_true).unwrap();
            let mut b_dev = DenseMatrix::zeros(client, n, nrhs);
            libresparse::gemm(
                client,
                libresparse::Transpose::NoTrans,
                libresparse::Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &a_dev_full,
                &x_true_dev,
                F::from_f64_lossy(0.0),
                &mut b_dev,
            )
            .unwrap();
            let mut u_dev = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
            let status = potrf_uplo_device_status(client, Uplo::Upper, &mut u_dev).unwrap();
            assert_eq!(status.read_info(client).unwrap(), 0);
            potrs_uplo(client, Uplo::Upper, &u_dev, &mut b_dev).unwrap();
            let x_got = b_dev.to_col_major_vec(client).unwrap();
            assert!(
                rel_err(&x_got, &x_true) < tol,
                "potrs_uplo(Upper) n={n} nrhs={nrhs} rel_err={}",
                rel_err(&x_got, &x_true)
            );
        }

        // Non-SPD detection for Uplo::Upper
        let bad = DenseMatrix::from_col_major(
            client,
            3,
            3,
            &[
                F::from_f64_lossy(2.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(-1.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(4.0),
            ],
        )
        .unwrap();
        let mut bad_mut = bad.clone_device(client);
        assert!(potrf_uplo(client, Uplo::Upper, &mut bad_mut).is_err());

        // CsrMatrix::from_symmetric_triangle (both Lower and Upper)
        let (n, full_rp, full_ci, full_vals) = build_poisson_2d::<F>(10, 10, 0.25);
        let mut lo_rp = vec![0i32];
        let mut lo_ci = Vec::new();
        let mut lo_vals = Vec::new();
        let mut up_rp = vec![0i32];
        let mut up_ci = Vec::new();
        let mut up_vals = Vec::new();
        for r in 0..n {
            for idx in full_rp[r] as usize..full_rp[r + 1] as usize {
                let c = full_ci[idx] as usize;
                let v = full_vals[idx];
                if c <= r {
                    lo_ci.push(c as i32);
                    lo_vals.push(v);
                }
                if c >= r {
                    up_ci.push(c as i32);
                    up_vals.push(v);
                }
            }
            lo_rp.push(lo_ci.len() as i32);
            up_rp.push(up_ci.len() as i32);
        }

        let a_full = CsrMatrix::from_host(client, n, n, &full_rp, &full_ci, &full_vals).unwrap();
        let a_from_lo =
            CsrMatrix::from_symmetric_triangle(client, n, Uplo::Lower, &lo_rp, &lo_ci, &lo_vals)
                .unwrap();
        let a_from_up =
            CsrMatrix::from_symmetric_triangle(client, n, Uplo::Upper, &up_rp, &up_ci, &up_vals)
                .unwrap();
        assert_eq!(a_from_lo.nnz(), a_full.nnz());
        assert_eq!(a_from_up.nnz(), a_full.nnz());

        let x_vec: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 77)))
            .collect();
        let x_dev = DeviceVec::from_slice(client, &x_vec);
        let mut y_ref = DeviceVec::zeros(client, n);
        let mut y_lo = DeviceVec::zeros(client, n);
        let mut y_up = DeviceVec::zeros(client, n);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a_full,
            &x_dev,
            F::from_f64_lossy(0.0),
            &mut y_ref,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a_from_lo,
            &x_dev,
            F::from_f64_lossy(0.0),
            &mut y_lo,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a_from_up,
            &x_dev,
            F::from_f64_lossy(0.0),
            &mut y_up,
        )
        .unwrap();
        assert!(
            rel_err(
                &y_lo.to_vec(client).unwrap(),
                &y_ref.to_vec(client).unwrap()
            ) < tol
        );
        assert!(
            rel_err(
                &y_up.to_vec(client).unwrap(),
                &y_ref.to_vec(client).unwrap()
            ) < tol
        );
    }

    pub fn check_upper_cholesky_and_symmetric_csr<F: TestFloat>(client: &Client) {
        test_upper_cholesky_and_symmetric_csr::<F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn dense_blas_cholesky_qr() {
                let client = $get_client;
                run_dense_blas_cholesky_qr_suite::<$float>(&client);
            }

            #[test]
            fn upper_cholesky_and_symmetric_csr() {
                let client = $get_client;
                upper_cholesky_sym_csr::check_upper_cholesky_and_symmetric_csr::<$float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    libresparse::GpuContext::cuda_default().into_client(),
    f64
);

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    libresparse::GpuContext::cuda_default().into_client(),
    f32
);

#[cfg(feature = "wgpu-spirv")]
backend_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    crate::common::shared_wgpu_client(),
    f64
);

#[cfg(feature = "wgpu")]
backend_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    crate::common::shared_wgpu_client(),
    f32
);

#[cfg(all(feature = "metal-native", target_vendor = "apple"))]
backend_suite!(
    metal_native_f32,
    cubecl::metal::MetalRuntime,
    libresparse::GpuContext::metal_native_default().into_client(),
    f32
);
