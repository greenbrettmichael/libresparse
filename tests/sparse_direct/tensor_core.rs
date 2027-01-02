//! Multi-backend integration tests for low-precision Tensor Core mixed-precision
//! (`f16` / `bf16` / `tf32`) GEMM, SpMM, SDDMM, and dense/sparse iterative refinement.

use crate::common::TestFloat;
use cubecl::prelude::*;
use libresparse::{
    CsrMatrix, DenseMatrix, DeviceVec, LibreSparseError, LowPrecision,
    LowPrecisionRefinementConfig, Ordering, RefinementStrategy, SparseCholesky, SparseLu,
    Transpose, bf16, csr_sddmm_bf16, csr_sddmm_f16, csr_sddmm_mixed, csr_spmm_bf16, csr_spmm_f16,
    csr_spmm_mixed, f16, gemm_bf16, gemm_bf16_out_bf16, gemm_f16, gemm_f16_out_f16, gemm_mixed,
    mixed_precision_dense_cholesky_lowp_solve, mixed_precision_dense_lu_lowp_solve,
    mixed_precision_sparse_cholesky_lowp_solve, mixed_precision_sparse_lu_lowp_solve,
    supports_tensor_core, tensor_core_capabilities,
};

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 16) as usize) % bound
    }
}

fn rel_frob_err_f32(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(g.is_finite(), "non-finite output element: {g}");
        let d = (g as f64) - e;
        num += d * d;
        den += e * e;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

#[allow(clippy::too_many_arguments)]
fn host_gemm_f64(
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
            let mut sum = 0.0f64;
            for p in 0..k {
                let va = match trans_a {
                    Transpose::NoTrans => a[row + p * lda],
                    Transpose::Trans => a[p + row * lda],
                };
                let vb = match trans_b {
                    Transpose::NoTrans => b[p + col * ldb],
                    Transpose::Trans => b[col + p * ldb],
                };
                sum += va * vb;
            }
            let idx = row + col * ldc;
            c[idx] = alpha * sum + beta * c[idx];
        }
    }
}

/// Build a deterministic CSR matrix with ~`avg_deg` sorted nonzeros per row.
fn make_random_csr(
    nrows: usize,
    ncols: usize,
    avg_deg: usize,
    seed: u64,
) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let mut rng = Lcg::new(seed);
    let mut row_ptr = Vec::with_capacity(nrows + 1);
    let mut col_ind = Vec::new();
    let mut vals = Vec::new();
    row_ptr.push(0i32);
    for _ in 0..nrows {
        let deg = (avg_deg / 2 + rng.next_usize(avg_deg.max(1) + 1)).min(ncols);
        let mut cols = Vec::with_capacity(deg);
        while cols.len() < deg {
            let c = rng.next_usize(ncols);
            if !cols.contains(&c) {
                cols.push(c);
            }
        }
        cols.sort_unstable();
        for c in cols {
            col_ind.push(c as i32);
            vals.push(rng.next_f64());
        }
        row_ptr.push(col_ind.len() as i32);
    }
    (row_ptr, col_ind, vals)
}

/// Build a 2D `nx x ny` 5-point SPD Poisson CSR matrix (with optional diagonal scaling).
fn make_poisson_2d_csr(
    nx: usize,
    ny: usize,
    diag_scale: Option<&[f64]>,
) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut vals = Vec::new();
    row_ptr.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let i = iy * nx + ix;
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push((i - nx, -1.0));
            }
            if ix > 0 {
                entries.push((i - 1, -1.0));
            }
            entries.push((i, 4.25));
            if ix + 1 < nx {
                entries.push((i + 1, -1.0));
            }
            if iy + 1 < ny {
                entries.push((i + nx, -1.0));
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            let si = diag_scale.map_or(1.0, |d| d[i]);
            for (c, v) in entries {
                let sc = diag_scale.map_or(1.0, |d| d[c]);
                col_ind.push(c as i32);
                vals.push(si * v * sc);
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (row_ptr, col_ind, vals)
}

/// Build a 2D `nx x ny` nonsymmetric convection-diffusion CSR matrix.
fn make_convdiff_2d_csr(nx: usize, ny: usize) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut vals = Vec::new();
    row_ptr.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let i = iy * nx + ix;
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push((i - nx, -1.25));
            }
            if ix > 0 {
                entries.push((i - 1, -1.45));
            }
            entries.push((i, 4.5));
            if ix + 1 < nx {
                entries.push((i + 1, -0.55));
            }
            if iy + 1 < ny {
                entries.push((i + nx, -0.75));
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                col_ind.push(c as i32);
                vals.push(v);
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (row_ptr, col_ind, vals)
}

fn check_capabilities(client: &Client, expect_cuda_tc: bool) {
    let caps = tensor_core_capabilities(client);
    assert_eq!(
        caps.f16_f32,
        supports_tensor_core(client, LowPrecision::F16)
    );
    assert_eq!(
        caps.bf16_f32,
        supports_tensor_core(client, LowPrecision::Bf16)
    );
    assert_eq!(
        caps.tf32_f32,
        supports_tensor_core(client, LowPrecision::Tf32)
    );
    assert_eq!(caps.any(), caps.f16_f32 || caps.bf16_f32 || caps.tf32_f32);
    if expect_cuda_tc {
        assert!(
            caps.f16_f32,
            "CUDA SM >= 8.0 should support f16 Tensor Cores"
        );
        assert!(
            caps.bf16_f32,
            "CUDA SM >= 8.0 should support bf16 Tensor Cores"
        );
        assert!(
            caps.tf32_f32,
            "CUDA SM >= 8.0 should support tf32 Tensor Cores"
        );
    }
}

fn check_gemm_mixed(client: &Client) {
    let mut rng = Lcg::new(0xDEAD_BEEF_1234_5678);

    // Test both non-multiple-of-16 (64x64 WMMA kernel) and >=128 (128x128 WMMA kernel).
    let shapes = [(53usize, 67usize, 41usize), (160usize, 144usize, 96usize)];
    let precisions = [
        (LowPrecision::F16, 4.0e-3f64),
        (LowPrecision::Bf16, 2.5e-2f64),
        (LowPrecision::Tf32, 3.0e-3f64),
    ];
    let trans_pairs = [
        (Transpose::NoTrans, Transpose::NoTrans),
        (Transpose::NoTrans, Transpose::Trans),
        (Transpose::Trans, Transpose::NoTrans),
        (Transpose::Trans, Transpose::Trans),
    ];

    for &(m, n, k) in &shapes {
        for &(prec, tol) in &precisions {
            for &(ta, tb) in &trans_pairs {
                let (ar, ac) = match ta {
                    Transpose::NoTrans => (m, k),
                    Transpose::Trans => (k, m),
                };
                let (br, bc) = match tb {
                    Transpose::NoTrans => (k, n),
                    Transpose::Trans => (n, k),
                };
                let a_f64: Vec<f64> = (0..ar * ac).map(|_| rng.next_f64()).collect();
                let b_f64: Vec<f64> = (0..br * bc).map(|_| rng.next_f64()).collect();
                let c0_f64: Vec<f64> = (0..m * n).map(|_| rng.next_f64()).collect();

                let a_f32: Vec<f32> = a_f64.iter().map(|&v| v as f32).collect();
                let b_f32: Vec<f32> = b_f64.iter().map(|&v| v as f32).collect();
                let c0_f32: Vec<f32> = c0_f64.iter().map(|&v| v as f32).collect();

                let a_dev = DenseMatrix::from_col_major(client, ar, ac, &a_f32).unwrap();
                let b_dev = DenseMatrix::from_col_major(client, br, bc, &b_f32).unwrap();

                for &(alpha, beta) in &[(1.25f32, 0.0f32), (-0.75f32, 0.5f32)] {
                    let mut c_dev = DenseMatrix::from_col_major(client, m, n, &c0_f32).unwrap();
                    gemm_mixed(
                        client, prec, ta, tb, alpha, &a_dev, &b_dev, beta, &mut c_dev,
                    )
                    .unwrap();
                    let got = c_dev.to_col_major_vec(client).unwrap();

                    let mut expected = c0_f64.clone();
                    host_gemm_f64(
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha as f64,
                        &a_f64,
                        ar,
                        &b_f64,
                        br,
                        beta as f64,
                        &mut expected,
                        m,
                    );
                    let err = rel_frob_err_f32(&got, &expected);
                    assert!(
                        err < tol,
                        "gemm_mixed({prec:?}, {ta:?}, {tb:?}, {m}x{n}x{k}, beta={beta}) relerr={err:.3e} >= {tol:.3e}"
                    );
                }
            }
        }
    }
}

fn check_gemm_native_f16_bf16(client: &Client, test_bf16: bool) {
    let mut rng = Lcg::new(0x1122_3344_5566_7788);
    // Cover scalar unaligned (<64), medium aligned (64x64 / 8x8x8 fast), and large >=768x768
    // shapes (`g128 >= 32`) exercising both 128x128 `vec8` (full & boundary) and `vec4` paths.
    let shapes = [
        (45usize, 59usize, 37usize),
        (144usize, 136usize, 80usize),
        (768usize, 768usize, 96usize),
        (776usize, 772usize, 68usize),
    ];

    for &(m, n, k) in &shapes {
        let is_large = m >= 512;
        let trans_pairs: &[(Transpose, Transpose)] = &[
            (Transpose::NoTrans, Transpose::NoTrans),
            (Transpose::NoTrans, Transpose::Trans),
            (Transpose::Trans, Transpose::NoTrans),
            (Transpose::Trans, Transpose::Trans),
        ];
        for &(ta, tb) in trans_pairs {
            let (ar, ac) = match ta {
                Transpose::NoTrans => (m, k),
                Transpose::Trans => (k, m),
            };
            let (br, bc) = match tb {
                Transpose::NoTrans => (k, n),
                Transpose::Trans => (n, k),
            };
            let a_f64: Vec<f64> = (0..ar * ac).map(|_| rng.next_f64()).collect();
            let b_f64: Vec<f64> = (0..br * bc).map(|_| rng.next_f64()).collect();
            let c0_f64: Vec<f64> = (0..m * n).map(|_| rng.next_f64()).collect();

            let (alpha, beta) =
                if is_large && matches!((ta, tb), (Transpose::NoTrans, Transpose::NoTrans)) {
                    (1.0f32, 0.0f32)
                } else {
                    (1.0f32, 0.5f32)
                };

            let mut expected = c0_f64.clone();
            host_gemm_f64(
                ta,
                tb,
                m,
                n,
                k,
                alpha as f64,
                &a_f64,
                ar,
                &b_f64,
                br,
                beta as f64,
                &mut expected,
                m,
            );

            // Native f16 -> f32 and f16 -> f16
            let a_h: Vec<f16> = a_f64.iter().map(|&v| f16::from_f64(v)).collect();
            let b_h: Vec<f16> = b_f64.iter().map(|&v| f16::from_f64(v)).collect();
            let c0_f32: Vec<f32> = c0_f64.iter().map(|&v| v as f32).collect();
            let c0_h: Vec<f16> = c0_f64.iter().map(|&v| f16::from_f64(v)).collect();

            let a_dev = DenseMatrix::from_col_major(client, ar, ac, &a_h).unwrap();
            let b_dev = DenseMatrix::from_col_major(client, br, bc, &b_h).unwrap();
            let mut c_f32 = DenseMatrix::from_col_major(client, m, n, &c0_f32).unwrap();
            gemm_f16(client, ta, tb, alpha, &a_dev, &b_dev, beta, &mut c_f32).unwrap();
            let got_f32 = c_f32.to_col_major_vec(client).unwrap();
            let err_f16 = rel_frob_err_f32(&got_f32, &expected);
            assert!(
                err_f16 < 5.0e-3,
                "gemm_f16({ta:?}, {tb:?}, {m}x{n}x{k}, beta={beta}) relerr={err_f16:.3e}"
            );

            let mut c_h = DenseMatrix::from_col_major(client, m, n, &c0_h).unwrap();
            gemm_f16_out_f16(client, ta, tb, alpha, &a_dev, &b_dev, beta, &mut c_h).unwrap();
            let got_h: Vec<f32> = c_h
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(f16::to_f32)
                .collect();
            let err_f16_out = rel_frob_err_f32(&got_h, &expected);
            assert!(
                err_f16_out < 5.0e-3,
                "gemm_f16_out_f16({ta:?}, {tb:?}, {m}x{n}x{k}, beta={beta}) relerr={err_f16_out:.3e}"
            );

            if test_bf16 {
                let a_bf: Vec<bf16> = a_f64.iter().map(|&v| bf16::from_f64(v)).collect();
                let b_bf: Vec<bf16> = b_f64.iter().map(|&v| bf16::from_f64(v)).collect();
                let c0_bf: Vec<bf16> = c0_f64.iter().map(|&v| bf16::from_f64(v)).collect();

                let a_dev = DenseMatrix::from_col_major(client, ar, ac, &a_bf).unwrap();
                let b_dev = DenseMatrix::from_col_major(client, br, bc, &b_bf).unwrap();
                let mut c_f32 = DenseMatrix::from_col_major(client, m, n, &c0_f32).unwrap();
                gemm_bf16(client, ta, tb, alpha, &a_dev, &b_dev, beta, &mut c_f32).unwrap();
                let got_f32 = c_f32.to_col_major_vec(client).unwrap();
                let err_bf16 = rel_frob_err_f32(&got_f32, &expected);
                assert!(
                    err_bf16 < 3.0e-2,
                    "gemm_bf16({ta:?}, {tb:?}, {m}x{n}x{k}, beta={beta}) relerr={err_bf16:.3e}"
                );

                let mut c_bf = DenseMatrix::from_col_major(client, m, n, &c0_bf).unwrap();
                gemm_bf16_out_bf16(client, ta, tb, alpha, &a_dev, &b_dev, beta, &mut c_bf).unwrap();
                let got_bf: Vec<f32> = c_bf
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let err_bf16_out = rel_frob_err_f32(&got_bf, &expected);
                assert!(
                    err_bf16_out < 3.0e-2,
                    "gemm_bf16_out_bf16({ta:?}, {tb:?}, {m}x{n}x{k}, beta={beta}) relerr={err_bf16_out:.3e}"
                );
            }
        }
    }
}

fn check_csr_spmm_mixed_and_native(client: &Client, test_bf16: bool) {
    let mut rng = Lcg::new(0xCAFE_BABE_9988_7766);
    let m = 75usize;
    let k = 61usize;
    let (rp, ci, vals_f64) = make_random_csr(m, k, 12, 0xA1B2_C3D4);
    let vals_f32: Vec<f32> = vals_f64.iter().map(|&v| v as f32).collect();
    let a_f32 = CsrMatrix::from_host(client, m, k, &rp, &ci, &vals_f32).unwrap();

    for &n in &[19usize, 72usize] {
        for &trans_a in &[Transpose::NoTrans, Transpose::Trans] {
            let (out_m, in_k) = match trans_a {
                Transpose::NoTrans => (m, k),
                Transpose::Trans => (k, m),
            };
            let b_f64: Vec<f64> = (0..in_k * n).map(|_| rng.next_f64()).collect();
            let c0_f64: Vec<f64> = (0..out_m * n).map(|_| rng.next_f64()).collect();
            let b_f32: Vec<f32> = b_f64.iter().map(|&v| v as f32).collect();
            let c0_f32: Vec<f32> = c0_f64.iter().map(|&v| v as f32).collect();

            let b_dev = DenseMatrix::from_col_major(client, in_k, n, &b_f32).unwrap();

            for &(alpha, beta) in &[(1.5f32, 0.0f32), (-0.8f32, 0.4f32)] {
                let mut expected = vec![0.0f64; out_m * n];
                for idx in 0..out_m * n {
                    expected[idx] = (beta as f64) * c0_f64[idx];
                }
                for row in 0..m {
                    for p in rp[row] as usize..rp[row + 1] as usize {
                        let col = ci[p] as usize;
                        let v = vals_f64[p];
                        for j in 0..n {
                            match trans_a {
                                Transpose::NoTrans => {
                                    expected[row + j * out_m] +=
                                        (alpha as f64) * v * b_f64[col + j * in_k];
                                }
                                Transpose::Trans => {
                                    expected[col + j * out_m] +=
                                        (alpha as f64) * v * b_f64[row + j * in_k];
                                }
                            }
                        }
                    }
                }

                for &(prec, tol) in &[
                    (LowPrecision::F16, 4.0e-3f64),
                    (LowPrecision::Bf16, 2.5e-2f64),
                    (LowPrecision::Tf32, 3.0e-3f64),
                ] {
                    let mut c_dev = DenseMatrix::from_col_major(client, out_m, n, &c0_f32).unwrap();
                    csr_spmm_mixed(
                        client, prec, trans_a, alpha, &a_f32, &b_dev, beta, &mut c_dev,
                    )
                    .unwrap();
                    let got = c_dev.to_col_major_vec(client).unwrap();
                    let err = rel_frob_err_f32(&got, &expected);
                    assert!(
                        err < tol,
                        "csr_spmm_mixed({prec:?}, {trans_a:?}, n={n}, beta={beta}) relerr={err:.3e} >= {tol:.3e}"
                    );
                }

                if matches!(trans_a, Transpose::NoTrans) {
                    let vals_h: Vec<f16> = vals_f64.iter().map(|&v| f16::from_f64(v)).collect();
                    let b_h: Vec<f16> = b_f64.iter().map(|&v| f16::from_f64(v)).collect();
                    let a_h = CsrMatrix::from_host(client, m, k, &rp, &ci, &vals_h).unwrap();
                    let b_h_dev = DenseMatrix::from_col_major(client, in_k, n, &b_h).unwrap();
                    let mut c_dev = DenseMatrix::from_col_major(client, out_m, n, &c0_f32).unwrap();
                    csr_spmm_f16(client, trans_a, alpha, &a_h, &b_h_dev, beta, &mut c_dev).unwrap();
                    let got = c_dev.to_col_major_vec(client).unwrap();
                    let err = rel_frob_err_f32(&got, &expected);
                    assert!(
                        err < 4.0e-3,
                        "csr_spmm_f16(n={n}, beta={beta}) relerr={err:.3e}"
                    );

                    if test_bf16 {
                        let vals_bf: Vec<bf16> =
                            vals_f64.iter().map(|&v| bf16::from_f64(v)).collect();
                        let b_bf: Vec<bf16> = b_f64.iter().map(|&v| bf16::from_f64(v)).collect();
                        let a_bf = CsrMatrix::from_host(client, m, k, &rp, &ci, &vals_bf).unwrap();
                        let b_bf_dev = DenseMatrix::from_col_major(client, in_k, n, &b_bf).unwrap();
                        let mut c_dev =
                            DenseMatrix::from_col_major(client, out_m, n, &c0_f32).unwrap();
                        csr_spmm_bf16(client, trans_a, alpha, &a_bf, &b_bf_dev, beta, &mut c_dev)
                            .unwrap();
                        let got = c_dev.to_col_major_vec(client).unwrap();
                        let err = rel_frob_err_f32(&got, &expected);
                        assert!(
                            err < 2.5e-2,
                            "csr_spmm_bf16(n={n}, beta={beta}) relerr={err:.3e}"
                        );
                    }
                }
            }
        }
    }
}

fn check_csr_sddmm_mixed_and_native(client: &Client, test_bf16: bool) {
    let mut rng = Lcg::new(0x55AA_33CC_1122_9900);
    let shapes = [(37usize, 45usize, 53usize), (80usize, 96usize, 64usize)];

    for &(m, n, k) in &shapes {
        let (rp, ci, c0_f64) = make_random_csr(m, n, 14, 0x4242 + (m as u64));
        let c0_f32: Vec<f32> = c0_f64.iter().map(|&v| v as f32).collect();

        for &(ta, tb) in &[
            (Transpose::NoTrans, Transpose::NoTrans),
            (Transpose::NoTrans, Transpose::Trans),
            (Transpose::Trans, Transpose::NoTrans),
            (Transpose::Trans, Transpose::Trans),
        ] {
            let (ar, ac) = match ta {
                Transpose::NoTrans => (m, k),
                Transpose::Trans => (k, m),
            };
            let (br, bc) = match tb {
                Transpose::NoTrans => (k, n),
                Transpose::Trans => (n, k),
            };
            let a_f64: Vec<f64> = (0..ar * ac).map(|_| rng.next_f64()).collect();
            let b_f64: Vec<f64> = (0..br * bc).map(|_| rng.next_f64()).collect();
            let a_f32: Vec<f32> = a_f64.iter().map(|&v| v as f32).collect();
            let b_f32: Vec<f32> = b_f64.iter().map(|&v| v as f32).collect();
            let a_dev = DenseMatrix::from_col_major(client, ar, ac, &a_f32).unwrap();
            let b_dev = DenseMatrix::from_col_major(client, br, bc, &b_f32).unwrap();

            for &(alpha, beta) in &[(1.25f32, 0.0f32), (-0.5f32, 0.75f32)] {
                let mut expected = vec![0.0f64; c0_f64.len()];
                for row in 0..m {
                    for p in rp[row] as usize..rp[row + 1] as usize {
                        let col = ci[p] as usize;
                        let mut dot = 0.0f64;
                        for t in 0..k {
                            let va = match ta {
                                Transpose::NoTrans => a_f64[row + t * ar],
                                Transpose::Trans => a_f64[t + row * ar],
                            };
                            let vb = match tb {
                                Transpose::NoTrans => b_f64[t + col * br],
                                Transpose::Trans => b_f64[col + t * br],
                            };
                            dot += va * vb;
                        }
                        expected[p] = (alpha as f64) * dot + (beta as f64) * c0_f64[p];
                    }
                }

                for &(prec, tol) in &[
                    (LowPrecision::F16, 4.0e-3f64),
                    (LowPrecision::Bf16, 2.5e-2f64),
                    (LowPrecision::Tf32, 3.0e-3f64),
                ] {
                    let mut c_dev = CsrMatrix::from_host(client, m, n, &rp, &ci, &c0_f32).unwrap();
                    csr_sddmm_mixed(
                        client, prec, ta, tb, alpha, &a_dev, &b_dev, beta, &mut c_dev,
                    )
                    .unwrap();
                    let (_, _, got) = c_dev.to_host(client).unwrap();
                    let err = rel_frob_err_f32(&got, &expected);
                    assert!(
                        err < tol,
                        "csr_sddmm_mixed({prec:?}, {ta:?}, {tb:?}, {m}x{n}x{k}, beta={beta}) relerr={err:.3e} >= {tol:.3e}"
                    );
                }

                if matches!(ta, Transpose::NoTrans) && matches!(tb, Transpose::Trans) {
                    let a_h: Vec<f16> = a_f64.iter().map(|&v| f16::from_f64(v)).collect();
                    let b_h: Vec<f16> = b_f64.iter().map(|&v| f16::from_f64(v)).collect();
                    let a_h_dev = DenseMatrix::from_col_major(client, ar, ac, &a_h).unwrap();
                    let b_h_dev = DenseMatrix::from_col_major(client, br, bc, &b_h).unwrap();
                    let mut c_dev = CsrMatrix::from_host(client, m, n, &rp, &ci, &c0_f32).unwrap();
                    csr_sddmm_f16(client, ta, tb, alpha, &a_h_dev, &b_h_dev, beta, &mut c_dev)
                        .unwrap();
                    let (_, _, got) = c_dev.to_host(client).unwrap();
                    let err = rel_frob_err_f32(&got, &expected);
                    assert!(err < 4.0e-3, "csr_sddmm_f16 relerr={err:.3e}");

                    if test_bf16 {
                        let a_bf: Vec<bf16> = a_f64.iter().map(|&v| bf16::from_f64(v)).collect();
                        let b_bf: Vec<bf16> = b_f64.iter().map(|&v| bf16::from_f64(v)).collect();
                        let a_bf_dev = DenseMatrix::from_col_major(client, ar, ac, &a_bf).unwrap();
                        let b_bf_dev = DenseMatrix::from_col_major(client, br, bc, &b_bf).unwrap();
                        let mut c_dev =
                            CsrMatrix::from_host(client, m, n, &rp, &ci, &c0_f32).unwrap();
                        csr_sddmm_bf16(
                            client, ta, tb, alpha, &a_bf_dev, &b_bf_dev, beta, &mut c_dev,
                        )
                        .unwrap();
                        let (_, _, got) = c_dev.to_host(client).unwrap();
                        let err = rel_frob_err_f32(&got, &expected);
                        assert!(err < 2.5e-2, "csr_sddmm_bf16 relerr={err:.3e}");
                    }
                }
            }
        }
    }
}

fn check_dense_lowp_refinement<F: TestFloat>(client: &Client) {
    let n = 192usize;
    let mut rng = Lcg::new(0x9988_7766_5544_3322);

    // Build a poorly-scaled SPD matrix A = D * (M^T M / n + 0.5 I) * D where D spans [1e-2, 1e2].
    // Without equilibration this would underflow/overflow f16; equilibration makes it smooth.
    let m_raw: Vec<f64> = (0..n * n).map(|_| rng.next_f64()).collect();
    let scales: Vec<f64> = (0..n)
        .map(|i| 10.0f64.powf(-2.0 + 4.0 * (i as f64) / ((n - 1) as f64)))
        .collect();
    let mut spd_f64 = vec![0.0f64; n * n];
    for c in 0..n {
        for r in 0..=c {
            let mut dot = 0.0f64;
            for p in 0..n {
                dot += m_raw[p + r * n] * m_raw[p + c * n];
            }
            let mut v = dot / (n as f64);
            if r == c {
                v += 0.5;
            }
            let sv = scales[r] * v * scales[c];
            spd_f64[r + c * n] = sv;
            spd_f64[c + r * n] = sv;
        }
    }
    let x_true: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let mut b_spd = vec![0.0f64; n];
    for c in 0..n {
        for r in 0..n {
            b_spd[r] += spd_f64[r + c * n] * x_true[c];
        }
    }

    let a_spd_dev = DenseMatrix::from_col_major(
        client,
        n,
        n,
        &spd_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
    )
    .unwrap();
    let b_spd_dev = DeviceVec::from_slice(
        client,
        &b_spd.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
    );

    let tol_check = if F::is_f64() { 1e-11f64 } else { 5e-5f64 };

    for &prec in &[LowPrecision::F16, LowPrecision::Bf16, LowPrecision::Tf32] {
        for &strat in &[RefinementStrategy::GmresIr, RefinementStrategy::Classical] {
            let mut cfg = if F::is_f64() {
                LowPrecisionRefinementConfig::for_f64(prec)
            } else {
                LowPrecisionRefinementConfig::for_f32(prec)
            };
            cfg.strategy = strat;

            let mut x_dev = DeviceVec::<F>::zeros(client, n);
            let report = mixed_precision_dense_cholesky_lowp_solve(
                client, &a_spd_dev, &b_spd_dev, &mut x_dev, &cfg,
            )
            .unwrap();
            assert!(
                report.converged && report.relative_residual < tol_check,
                "dense_cholesky_lowp(F64={}, {prec:?}, {strat:?}) failed: {report:?}",
                F::is_f64()
            );
            let x_got: Vec<f64> = x_dev
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(F::to_f64_val)
                .collect();
            let err_num: f64 = x_got
                .iter()
                .zip(&x_true)
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            let err_den: f64 = x_true.iter().map(|b| b * b).sum();
            let rel_err = (err_num / err_den).sqrt();
            let x_tol: f64 = if F::is_f64() { 1e-7 } else { 5e-3 };
            assert!(
                rel_err < x_tol,
                "dense_cholesky_lowp solution error too large: {rel_err:.3e}"
            );
        }
    }

    // Nonsymmetric dense LU test (with strong off-diagonal + row scaling).
    let mut lu_f64 = vec![0.0f64; n * n];
    for c in 0..n {
        for r in 0..n {
            let mut v = rng.next_f64() / (n as f64).sqrt();
            if r == c {
                v += 3.0;
            }
            lu_f64[r + c * n] = scales[r] * v;
        }
    }
    let mut b_lu = vec![0.0f64; n];
    for c in 0..n {
        for r in 0..n {
            b_lu[r] += lu_f64[r + c * n] * x_true[c];
        }
    }
    let a_lu_dev = DenseMatrix::from_col_major(
        client,
        n,
        n,
        &lu_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
    )
    .unwrap();
    let b_lu_dev = DeviceVec::from_slice(
        client,
        &b_lu.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
    );

    for &prec in &[LowPrecision::F16, LowPrecision::Bf16, LowPrecision::Tf32] {
        let cfg = if F::is_f64() {
            LowPrecisionRefinementConfig::for_f64(prec)
        } else {
            LowPrecisionRefinementConfig::for_f32(prec)
        };
        let mut x_dev = DeviceVec::<F>::zeros(client, n);
        let report =
            mixed_precision_dense_lu_lowp_solve(client, &a_lu_dev, &b_lu_dev, &mut x_dev, &cfg)
                .unwrap();
        assert!(
            report.converged && report.relative_residual < tol_check,
            "dense_lu_lowp(F64={}, {prec:?}) failed: {report:?}",
            F::is_f64()
        );
    }
}

fn check_sparse_lowp_refinement<F: TestFloat>(client: &Client) {
    let nx = 16usize;
    let ny = 16usize;
    let n = nx * ny;
    let mut rng = Lcg::new(0x1357_2468_ABCD_EF01);

    // Poorly-scaled 2D SPD Poisson matrix.
    let scales: Vec<f64> = (0..n)
        .map(|i| 10.0f64.powf(-1.5 + 3.0 * (i as f64) / ((n - 1) as f64)))
        .collect();
    let (rp, ci, vals) = make_poisson_2d_csr(nx, ny, Some(&scales));
    let x_true: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let mut b_spd = vec![0.0f64; n];
    for r in 0..n {
        for p in rp[r] as usize..rp[r + 1] as usize {
            b_spd[r] += vals[p] * x_true[ci[p] as usize];
        }
    }

    let a_dev = CsrMatrix::from_host(
        client,
        n,
        n,
        &rp,
        &ci,
        &vals.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
    )
    .unwrap();
    let b_dev = DeviceVec::from_slice(
        client,
        &b_spd.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
    );
    let mut solver_f32 = SparseCholesky::<f32>::analyze_csr(client, &a_dev, Ordering::Amd).unwrap();

    let tol_check = if F::is_f64() { 1e-11f64 } else { 5e-5f64 };
    for &prec in &[LowPrecision::F16, LowPrecision::Bf16, LowPrecision::Tf32] {
        let cfg = if F::is_f64() {
            LowPrecisionRefinementConfig::for_f64(prec)
        } else {
            LowPrecisionRefinementConfig::for_f32(prec)
        };
        let mut x_dev = DeviceVec::<F>::zeros(client, n);
        let report = mixed_precision_sparse_cholesky_lowp_solve(
            client,
            &a_dev,
            &mut solver_f32,
            &b_dev,
            &mut x_dev,
            &cfg,
        )
        .unwrap();
        assert_eq!(solver_f32.low_precision(), None);
        assert!(
            report.converged && report.relative_residual < tol_check,
            "sparse_cholesky_lowp(F64={}, {prec:?}) failed: {report:?}",
            F::is_f64()
        );
    }

    // Nonsymmetric 2D convection-diffusion SparseLu low-precision refinement.
    let (rp_lu, ci_lu, vals_lu) = make_convdiff_2d_csr(nx, ny);
    let mut b_lu = vec![0.0f64; n];
    for r in 0..n {
        for p in rp_lu[r] as usize..rp_lu[r + 1] as usize {
            b_lu[r] += vals_lu[p] * x_true[ci_lu[p] as usize];
        }
    }
    let a_lu_dev = CsrMatrix::from_host(
        client,
        n,
        n,
        &rp_lu,
        &ci_lu,
        &vals_lu.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
    )
    .unwrap();
    let b_lu_dev = DeviceVec::from_slice(
        client,
        &b_lu.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
    );
    let mut lu_solver_f32 =
        SparseLu::<f32>::analyze(client, n, &rp_lu, &ci_lu, Ordering::Amd).unwrap();

    for &prec in &[LowPrecision::F16, LowPrecision::Bf16, LowPrecision::Tf32] {
        let cfg = if F::is_f64() {
            LowPrecisionRefinementConfig::for_f64(prec)
        } else {
            LowPrecisionRefinementConfig::for_f32(prec)
        };
        let mut x_dev = DeviceVec::<F>::zeros(client, n);
        let report = mixed_precision_sparse_lu_lowp_solve(
            client,
            &a_lu_dev,
            &mut lu_solver_f32,
            &b_lu_dev,
            &mut x_dev,
            &cfg,
        )
        .unwrap();
        assert_eq!(lu_solver_f32.low_precision(), None);
        assert!(
            report.converged && report.relative_residual < tol_check,
            "sparse_lu_lowp(F64={}, {prec:?}) failed: {report:?}",
            F::is_f64()
        );
    }
}

fn check_validation_errors(client: &Client) {
    let a = DenseMatrix::<f32>::zeros(client, 8, 6);
    let b = DenseMatrix::<f32>::zeros(client, 5, 4);
    let mut c = DenseMatrix::<f32>::zeros(client, 8, 4);
    assert!(matches!(
        gemm_mixed(
            client,
            LowPrecision::F16,
            Transpose::NoTrans,
            Transpose::NoTrans,
            1.0,
            &a,
            &b,
            0.0,
            &mut c
        ),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));

    // Non-SPD matrix fails dense Cholesky lowp solve.
    let neg_eye = DenseMatrix::from_col_major(
        client,
        4,
        4,
        &[
            -2.0f32, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, -2.0,
        ],
    )
    .unwrap();
    let rhs = DeviceVec::from_slice(client, &[1.0f32; 4]);
    let mut sol = DeviceVec::<f32>::zeros(client, 4);
    let cfg = LowPrecisionRefinementConfig::for_f32(LowPrecision::F16);
    assert!(matches!(
        mixed_precision_dense_cholesky_lowp_solve(client, &neg_eye, &rhs, &mut sol, &cfg),
        Err(LibreSparseError::NotPositiveDefinite { .. })
    ));
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;

    fn client() -> Client {
        libresparse::GpuContext::cuda_default().into_client()
    }

    #[test]
    fn test_capabilities() {
        check_capabilities(&client(), true);
    }

    #[test]
    fn test_gemm_mixed() {
        check_gemm_mixed(&client());
    }

    #[test]
    fn test_gemm_native_f16_bf16() {
        check_gemm_native_f16_bf16(&client(), true);
    }

    #[test]
    fn test_csr_spmm_mixed_and_native() {
        check_csr_spmm_mixed_and_native(&client(), true);
    }

    #[test]
    fn test_csr_sddmm_mixed_and_native() {
        check_csr_sddmm_mixed_and_native(&client(), true);
    }

    #[test]
    fn test_validation_errors() {
        check_validation_errors(&client());
    }
}

#[cfg(feature = "wgpu")]
mod wgpu_backend {
    use super::*;

    #[test]
    fn test_capabilities() {
        check_capabilities(&crate::common::shared_wgpu_client(), false);
    }

    #[test]
    fn test_gemm_mixed() {
        check_gemm_mixed(&crate::common::shared_wgpu_client());
    }

    #[test]
    fn test_gemm_native_f16() {
        let client = crate::common::shared_wgpu_client();
        let test_bf16 = supports_tensor_core(&client, LowPrecision::Bf16);
        check_gemm_native_f16_bf16(&client, test_bf16);
    }

    #[test]
    fn test_csr_spmm_mixed_and_native() {
        let client = crate::common::shared_wgpu_client();
        let test_bf16 = supports_tensor_core(&client, LowPrecision::Bf16);
        check_csr_spmm_mixed_and_native(&client, test_bf16);
    }

    #[test]
    fn test_csr_sddmm_mixed_and_native() {
        let client = crate::common::shared_wgpu_client();
        let test_bf16 = supports_tensor_core(&client, LowPrecision::Bf16);
        check_csr_sddmm_mixed_and_native(&client, test_bf16);
    }

    #[test]
    fn test_validation_errors() {
        check_validation_errors(&crate::common::shared_wgpu_client());
    }
}

backend_tests!(
    test_dense_lowp_refinement => check_dense_lowp_refinement,
    test_sparse_lowp_refinement => check_sparse_lowp_refinement,
);
