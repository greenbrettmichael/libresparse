//! Integration tests for sparse matrix algebra and format operations (`spmm`, `spgemm`,
//! `sparse_ops`: CSR transpose, SpMM, GeAM, SpGEMM, Gram, SpVec, SpSM, SDDMM, CSC/COO/Dense
//! conversions, pruning, and complex sparse operations).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

mod spmm_transpose_suite {
    use cubecl::prelude::*;
    use libresparse::{
        CsrMatrix, CsrTransposePlan, DenseMatrix, DeviceVec, Transpose, csr_row_norms_sq,
        csr_scale_cols, csr_spmm, csr_spmv_op, csr_transpose,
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

    pub fn check_transpose_and_spmm<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-10 } else { 1e-4 };
        // ------------------------------------------------------------------------
        // 1. CSR Transpose, CsrTransposePlan::update_values, csr_spmv_op, csr_spmm
        // ------------------------------------------------------------------------
        {
            let m = 45;
            let n = 27;
            let (rp, ci, vals) = build_rect_jacobian::<F>(m, n);
            let a = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
            let a_t = csr_transpose(client, &a).unwrap();
            assert_eq!(a_t.nrows(), n);
            assert_eq!(a_t.ncols(), m);
            assert_eq!(a_t.nnz(), a.nnz());

            // Verify transpose via SpMV: y = alpha * A^T x + beta * y
            let x_h: Vec<F> = (0..m)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 101)))
                .collect();
            let y0_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 201)))
                .collect();
            let x_d = DeviceVec::from_slice(client, &x_h);
            let mut y_d = DeviceVec::from_slice(client, &y0_h);
            let alpha = F::from_f64_lossy(1.7);
            let beta = F::from_f64_lossy(-0.4);
            csr_spmv_op(client, Transpose::Trans, alpha, &a, &x_d, beta, &mut y_d).unwrap();

            let mut expected = vec![0.0f64; n];
            for j in 0..n {
                expected[j] = beta.to_f64_val() * y0_h[j].to_f64_val();
            }
            for r in 0..m {
                for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                    let c = ci[p] as usize;
                    expected[c] += alpha.to_f64_val() * vals[p].to_f64_val() * x_h[r].to_f64_val();
                }
            }
            let got: Vec<f64> = y_d
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            assert!(
                rel_err(&got, &expected) < tol,
                "csr_spmv_op(Trans) rel_err = {}",
                rel_err(&got, &expected)
            );

            // Verify CsrTransposePlan::update_values with new numeric values
            let plan = CsrTransposePlan::analyze(client, &a).unwrap();
            let mut a_t2 = plan.transpose(client, &a).unwrap();
            let vals2: Vec<F> = vals
                .iter()
                .enumerate()
                .map(|(i, v)| F::from_f64_lossy(v.to_f64_val() * 2.0 + 0.1 * (i % 5) as f64))
                .collect();
            let mut a2 = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals2).unwrap();
            plan.update_values(client, &a2, &mut a_t2).unwrap();
            let mut y2_d = DeviceVec::zeros(client, n);
            libresparse::csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &a_t2,
                &x_d,
                F::from_f64_lossy(0.0),
                &mut y2_d,
            )
            .unwrap();
            let mut exp2 = vec![0.0f64; n];
            for r in 0..m {
                for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                    exp2[ci[p] as usize] += vals2[p].to_f64_val() * x_h[r].to_f64_val();
                }
            }
            let got2: Vec<f64> = y2_d
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            assert!(rel_err(&got2, &exp2) < tol);

            // Test csr_scale_cols + csr_row_norms_sq on A^T
            let scales_h: Vec<F> = (0..n)
                .map(|j| F::from_f64_lossy(1.0 + 0.1 * j as f64))
                .collect();
            let scales_d = DeviceVec::from_slice(client, &scales_h);
            csr_scale_cols(client, &mut a2, &scales_d).unwrap();
            plan.update_values(client, &a2, &mut a_t2).unwrap();
            let col_norms_sq = csr_row_norms_sq(client, &a_t2).to_vec(client).unwrap();
            let mut exp_norms = vec![0.0f64; n];
            for r in 0..m {
                for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                    let c = ci[p] as usize;
                    let sv = vals2[p].to_f64_val() * scales_h[c].to_f64_val();
                    exp_norms[c] += sv * sv;
                }
            }
            let got_norms: Vec<f64> = col_norms_sq.into_iter().map(|v| v.to_f64_val()).collect();
            assert!(rel_err(&got_norms, &exp_norms) < tol);

            // Verify csr_spmm for NoTrans and Trans across col counts 1, 3, 4, 8, 13
            for &ncols_b in &[1usize, 3, 4, 8, 13] {
                let b_h: Vec<F> = (0..n * ncols_b)
                    .map(|i| F::from_f64_lossy(det_val(i as u64 + 777)))
                    .collect();
                let c0_h: Vec<F> = (0..m * ncols_b)
                    .map(|i| F::from_f64_lossy(det_val(i as u64 + 888)))
                    .collect();
                let b_d = DenseMatrix::from_col_major(client, n, ncols_b, &b_h).unwrap();
                let mut c_d = DenseMatrix::from_col_major(client, m, ncols_b, &c0_h).unwrap();
                let al = F::from_f64_lossy(1.25);
                let be = F::from_f64_lossy(0.5);
                csr_spmm(client, Transpose::NoTrans, al, &a, &b_d, be, &mut c_d).unwrap();

                let mut c_exp = vec![0.0f64; m * ncols_b];
                for col in 0..ncols_b {
                    for row in 0..m {
                        let mut acc = 0.0;
                        for p in (rp[row] as usize)..(rp[row + 1] as usize) {
                            acc +=
                                vals[p].to_f64_val() * b_h[ci[p] as usize + col * n].to_f64_val();
                        }
                        c_exp[row + col * m] = al.to_f64_val() * acc
                            + be.to_f64_val() * c0_h[row + col * m].to_f64_val();
                    }
                }
                let c_got: Vec<f64> = c_d
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                assert!(
                    rel_err(&c_got, &c_exp) < tol,
                    "csr_spmm(NoTrans, ncols={ncols_b}) rel_err = {}",
                    rel_err(&c_got, &c_exp)
                );
            }

            // High-degree matrix (avg_nnz >= 28) exercising sub-warp SpMM path
            let hd_m = 48;
            let hd_k = 48;
            let hd_n = 12;
            let mut hd_rp = vec![0i32];
            let mut hd_ci = Vec::new();
            let mut hd_vals = Vec::new();
            for r in 0..hd_m {
                for c in 0..hd_k {
                    if (r + c) % 3 != 0 {
                        hd_ci.push(c as i32);
                        hd_vals.push(F::from_f64_lossy(det_val((r * 97 + c) as u64)));
                    }
                }
                hd_rp.push(hd_ci.len() as i32);
            }
            let hd_a = CsrMatrix::from_host(client, hd_m, hd_k, &hd_rp, &hd_ci, &hd_vals).unwrap();
            let b_h: Vec<F> = (0..hd_k * hd_n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 999)))
                .collect();
            let b_d = DenseMatrix::from_col_major(client, hd_k, hd_n, &b_h).unwrap();
            let mut c_d = DenseMatrix::zeros(client, hd_m, hd_n);
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &hd_a,
                &b_d,
                F::from_f64_lossy(0.0),
                &mut c_d,
            )
            .unwrap();
            let mut c_exp = vec![0.0f64; hd_m * hd_n];
            for col in 0..hd_n {
                for row in 0..hd_m {
                    let mut acc = 0.0;
                    for p in (hd_rp[row] as usize)..(hd_rp[row + 1] as usize) {
                        acc += hd_vals[p].to_f64_val()
                            * b_h[hd_ci[p] as usize + col * hd_k].to_f64_val();
                    }
                    c_exp[row + col * hd_m] = acc;
                }
            }
            let c_got: Vec<f64> = c_d
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            assert!(rel_err(&c_got, &c_exp) < tol);
        }
    }
}

mod spgemm_geam_suite {
    use cubecl::prelude::*;

    use libresparse::{
        CsrGeamPlan, CsrMatrix, CsrSpgemmPlan, DeviceVec, csr_geam, csr_gram, csr_spgemm, csr_spmv,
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

    // ------------------------------------------------------------------------------------------------
    // 4. Sparse Matrix Algebra (csr_geam, csr_spgemm, csr_gram + large-row overflow path)
    // ------------------------------------------------------------------------------------------------
    fn test_spgemm_and_geam<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

        // Build two rectangular sparse matrices A (40 x 55) and B (40 x 55) for GEAM,
        // and C_rhs (55 x 35) for SpGEMM.
        let make_sparse =
            |m: usize, n: usize, seed: u64, deg: usize| -> (Vec<i32>, Vec<i32>, Vec<F>, Vec<f64>) {
                let mut rp = Vec::with_capacity(m + 1);
                let mut ci = Vec::new();
                let mut vals = Vec::new();
                let mut dense = vec![0.0f64; m * n];
                rp.push(0);
                for r in 0..m {
                    let mut cols = Vec::new();
                    for t in 0..deg {
                        let c = (splitmix64(seed + (r * 131 + t * 17) as u64) as usize) % n;
                        if !cols.contains(&c) {
                            cols.push(c);
                        }
                    }
                    cols.sort_unstable();
                    for c in cols {
                        let v = det_val(seed + (r * 997 + c * 13) as u64);
                        ci.push(c as i32);
                        vals.push(F::from_f64_lossy(v));
                        dense[r + c * m] = v;
                    }
                    rp.push(ci.len() as i32);
                }
                (rp, ci, vals, dense)
            };

        let (m, k, n) = (40usize, 55usize, 35usize);
        let (a_rp, a_ci, a_vals, a_dense) = make_sparse(m, k, 11, 7);
        let (b_rp, b_ci, b_vals, b_dense) = make_sparse(m, k, 22, 6);
        let (c_rp, c_ci, c_vals, c_dense) = make_sparse(k, n, 33, 6);

        let a_dev = CsrMatrix::from_host(client, m, k, &a_rp, &a_ci, &a_vals).unwrap();
        let b_dev = CsrMatrix::from_host(client, m, k, &b_rp, &b_ci, &b_vals).unwrap();
        let c_dev = CsrMatrix::from_host(client, k, n, &c_rp, &c_ci, &c_vals).unwrap();

        // 4a. csr_geam & CsrGeamPlan reuse
        let alpha = F::from_f64_lossy(2.5);
        let beta = F::from_f64_lossy(-1.25);
        let sum_mat = csr_geam(client, alpha, &a_dev, beta, &b_dev).unwrap();
        let plan = CsrGeamPlan::analyze(client, &a_dev, &b_dev).unwrap();
        let mut sum_reuse = plan.compute(client, alpha, &a_dev, beta, &b_dev).unwrap();
        plan.update_values(client, alpha, &a_dev, beta, &b_dev, &mut sum_reuse)
            .unwrap();

        let x_k: Vec<F> = (0..k)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 700)))
            .collect();
        let x_k_dev = DeviceVec::from_slice(client, &x_k);
        let mut y_got = DeviceVec::zeros(client, m);
        let mut y_reuse = DeviceVec::zeros(client, m);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &sum_mat,
            &x_k_dev,
            F::from_f64_lossy(0.0),
            &mut y_got,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &sum_reuse,
            &x_k_dev,
            F::from_f64_lossy(0.0),
            &mut y_reuse,
        )
        .unwrap();

        let mut y_ref = vec![F::from_f64_lossy(0.0); m];
        for r in 0..m {
            let mut s = 0.0;
            for j in 0..k {
                s += (2.5 * a_dense[r + j * m] - 1.25 * b_dense[r + j * m]) * x_k[j].to_f64_val();
            }
            y_ref[r] = F::from_f64_lossy(s);
        }
        assert!(rel_err(&y_got.to_vec(client).unwrap(), &y_ref) < tol);
        assert!(rel_err(&y_reuse.to_vec(client).unwrap(), &y_ref) < tol);

        // 4b. csr_spgemm & CsrSpgemmPlan reuse
        let prod = csr_spgemm(client, &a_dev, &c_dev).unwrap();
        let sp_plan = CsrSpgemmPlan::analyze(client, &a_dev, &c_dev).unwrap();
        let mut prod_reuse = sp_plan.compute(client, &a_dev, &c_dev).unwrap();
        sp_plan
            .update_values(client, &a_dev, &c_dev, &mut prod_reuse)
            .unwrap();

        let x_n: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 800)))
            .collect();
        let x_n_dev = DeviceVec::from_slice(client, &x_n);
        let mut p_got = DeviceVec::zeros(client, m);
        let mut p_reuse = DeviceVec::zeros(client, m);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &prod,
            &x_n_dev,
            F::from_f64_lossy(0.0),
            &mut p_got,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &prod_reuse,
            &x_n_dev,
            F::from_f64_lossy(0.0),
            &mut p_reuse,
        )
        .unwrap();

        let mut p_ref = vec![F::from_f64_lossy(0.0); m];
        for r in 0..m {
            let mut s = 0.0;
            for col in 0..n {
                let mut dot = 0.0;
                for t in 0..k {
                    dot += a_dense[r + t * m] * c_dense[t + col * k];
                }
                s += dot * x_n[col].to_f64_val();
            }
            p_ref[r] = F::from_f64_lossy(s);
        }
        assert!(rel_err(&p_got.to_vec(client).unwrap(), &p_ref) < tol);
        assert!(rel_err(&p_reuse.to_vec(client).unwrap(), &p_ref) < tol);

        // 4c. csr_gram (A^T * A)
        let gram = csr_gram(client, &a_dev).unwrap();
        let mut g_got = DeviceVec::zeros(client, k);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &gram,
            &x_k_dev,
            F::from_f64_lossy(0.0),
            &mut g_got,
        )
        .unwrap();
        let mut g_ref = vec![F::from_f64_lossy(0.0); k];
        let mut ax = vec![0.0f64; m];
        for r in 0..m {
            for j in 0..k {
                ax[r] += a_dense[r + j * m] * x_k[j].to_f64_val();
            }
        }
        for j in 0..k {
            let mut s = 0.0;
            for r in 0..m {
                s += a_dense[r + j * m] * ax[r];
            }
            g_ref[j] = F::from_f64_lossy(s);
        }
        assert!(rel_err(&g_got.to_vec(client).unwrap(), &g_ref) < tol);

        // 4d. Wide-row SpGEMM overflow test (> 832 unique columns in row 0 -> global hash fallback!)
        let big_n = 900usize;
        let wide_a_rp = vec![0i32, 45, 46];
        let mut wide_a_ci = Vec::new();
        let mut wide_a_vals = Vec::new();
        for t in 0..45i32 {
            wide_a_ci.push(t);
            wide_a_vals.push(F::from_f64_lossy(1.0 + 0.01 * t as f64));
        }
        wide_a_ci.push(0);
        wide_a_vals.push(F::from_f64_lossy(2.0));

        let mut wide_b_rp = vec![0i32];
        let mut wide_b_ci = Vec::new();
        let mut wide_b_vals = Vec::new();
        for r in 0..45 {
            for c in (r * 20)..((r + 1) * 20).min(big_n) {
                wide_b_ci.push(c as i32);
                wide_b_vals.push(F::from_f64_lossy(0.5 + 0.001 * c as f64));
            }
            wide_b_rp.push(wide_b_ci.len() as i32);
        }
        let wa = CsrMatrix::from_host(client, 2, 45, &wide_a_rp, &wide_a_ci, &wide_a_vals).unwrap();
        let wb =
            CsrMatrix::from_host(client, 45, big_n, &wide_b_rp, &wide_b_ci, &wide_b_vals).unwrap();
        let wc = csr_spgemm(client, &wa, &wb).unwrap();
        assert_eq!(wc.nnz(), big_n + 20);
        // Also verify CsrSpgemmPlan on the wide-row overflow matrix.
        let wide_plan = CsrSpgemmPlan::analyze(client, &wa, &wb).unwrap();
        let mut wc_plan = wide_plan.compute(client, &wa, &wb).unwrap();
        wide_plan
            .update_values(client, &wa, &wb, &mut wc_plan)
            .unwrap();
        assert_eq!(wc_plan.nnz(), big_n + 20);
        let x_big: Vec<F> = (0..big_n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 1234)))
            .collect();
        let x_big_dev = DeviceVec::from_slice(client, &x_big);
        let mut wy_one = DeviceVec::zeros(client, 2);
        let mut wy_plan = DeviceVec::zeros(client, 2);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &wc,
            &x_big_dev,
            F::from_f64_lossy(0.0),
            &mut wy_one,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &wc_plan,
            &x_big_dev,
            F::from_f64_lossy(0.0),
            &mut wy_plan,
        )
        .unwrap();
        assert!(
            rel_err(
                &wy_plan.to_vec(client).unwrap(),
                &wy_one.to_vec(client).unwrap()
            ) < tol
        );

        // 4e. Plan reuse with DIFFERENT numeric values on the same sparsity pattern
        let a2_vals: Vec<F> = a_vals
            .iter()
            .enumerate()
            .map(|(i, _)| F::from_f64_lossy(det_val(i as u64 + 5555)))
            .collect();
        let c2_vals: Vec<F> = c_vals
            .iter()
            .enumerate()
            .map(|(i, _)| F::from_f64_lossy(det_val(i as u64 + 9999)))
            .collect();
        let a2_dev = CsrMatrix::from_host(client, m, k, &a_rp, &a_ci, &a2_vals).unwrap();
        let c2_dev = CsrMatrix::from_host(client, k, n, &c_rp, &c_ci, &c2_vals).unwrap();
        sp_plan
            .update_values(client, &a2_dev, &c2_dev, &mut prod_reuse)
            .unwrap();
        let prod2_ref = csr_spgemm(client, &a2_dev, &c2_dev).unwrap();
        let mut p2_got = DeviceVec::zeros(client, m);
        let mut p2_ref = DeviceVec::zeros(client, m);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &prod_reuse,
            &x_n_dev,
            F::from_f64_lossy(0.0),
            &mut p2_got,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &prod2_ref,
            &x_n_dev,
            F::from_f64_lossy(0.0),
            &mut p2_ref,
        )
        .unwrap();
        assert!(
            rel_err(
                &p2_got.to_vec(client).unwrap(),
                &p2_ref.to_vec(client).unwrap()
            ) < tol
        );

        // 4f. Unsorted B + empty rows with CsrSpgemmPlan::analyze & update_values
        let mut c_unsorted_ci = c_ci.clone();
        let mut c_unsorted_vals = c_vals.clone();
        for r in 0..k {
            let s = c_rp[r] as usize;
            let e = c_rp[r + 1] as usize;
            c_unsorted_ci[s..e].reverse();
            c_unsorted_vals[s..e].reverse();
        }
        let c_unsorted_dev =
            CsrMatrix::from_host(client, k, n, &c_rp, &c_unsorted_ci, &c_unsorted_vals).unwrap();
        assert!(!c_unsorted_dev.is_sorted());
        // Insert an empty row at row 0 and at the end of A.
        let mut a_emp_rp = vec![0i32, 0i32];
        for &p in &a_rp[1..] {
            a_emp_rp.push(p);
        }
        a_emp_rp.push(*a_rp.last().unwrap());
        let a_emp_dev = CsrMatrix::from_host(client, m + 2, k, &a_emp_rp, &a_ci, &a_vals).unwrap();
        let uns_plan = CsrSpgemmPlan::analyze(client, &a_emp_dev, &c_unsorted_dev).unwrap();
        let mut uns_prod = uns_plan
            .compute(client, &a_emp_dev, &c_unsorted_dev)
            .unwrap();
        uns_plan
            .update_values(client, &a_emp_dev, &c_unsorted_dev, &mut uns_prod)
            .unwrap();
        let uns_ref = csr_spgemm(client, &a_emp_dev, &c_unsorted_dev).unwrap();
        let mut u_got = DeviceVec::zeros(client, m + 2);
        let mut u_ref = DeviceVec::zeros(client, m + 2);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &uns_prod,
            &x_n_dev,
            F::from_f64_lossy(0.0),
            &mut u_got,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &uns_ref,
            &x_n_dev,
            F::from_f64_lossy(0.0),
            &mut u_ref,
        )
        .unwrap();
        assert!(
            rel_err(
                &u_got.to_vec(client).unwrap(),
                &u_ref.to_vec(client).unwrap()
            ) < tol
        );

        // 4g. Skewed matrix triggering speculative Pass 1 retry (pass1_cap < max_cap -> retry at max_cap)
        let sk_m = 64usize;
        let sk_k = 80usize;
        let sk_n = 80usize;
        let mut sk_a_rp = vec![0i32];
        let mut sk_a_ci = Vec::new();
        let mut sk_a_vals = Vec::new();
        // Row 0 hits all 80 rows of B; rows 1..64 each have 1 entry (avg nnz/row ~ 2.2 -> pass1_cap=32).
        for t in 0..sk_k {
            sk_a_ci.push(t as i32);
            sk_a_vals.push(F::from_f64_lossy(det_val(t as u64 + 10)));
        }
        sk_a_rp.push(sk_a_ci.len() as i32);
        for r in 1..sk_m {
            sk_a_ci.push((r % sk_k) as i32);
            sk_a_vals.push(F::from_f64_lossy(det_val(r as u64 + 200)));
            sk_a_rp.push(sk_a_ci.len() as i32);
        }
        let mut sk_b_rp = vec![0i32];
        let mut sk_b_ci = Vec::new();
        let mut sk_b_vals = Vec::new();
        for r in 0..sk_k {
            sk_b_ci.push(r as i32);
            sk_b_vals.push(F::from_f64_lossy(det_val(r as u64 + 500)));
            sk_b_rp.push(sk_b_ci.len() as i32);
        }
        let sk_a =
            CsrMatrix::from_host(client, sk_m, sk_k, &sk_a_rp, &sk_a_ci, &sk_a_vals).unwrap();
        let sk_b =
            CsrMatrix::from_host(client, sk_k, sk_n, &sk_b_rp, &sk_b_ci, &sk_b_vals).unwrap();
        let sk_c = csr_spgemm(client, &sk_a, &sk_b).unwrap();
        assert_eq!(sk_c.nnz(), sk_k + (sk_m - 1));
        let sk_plan = CsrSpgemmPlan::analyze(client, &sk_a, &sk_b).unwrap();
        let mut sk_c_plan = sk_plan.compute(client, &sk_a, &sk_b).unwrap();
        sk_plan
            .update_values(client, &sk_a, &sk_b, &mut sk_c_plan)
            .unwrap();
        let x_sk: Vec<F> = (0..sk_n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 3333)))
            .collect();
        let x_sk_dev = DeviceVec::from_slice(client, &x_sk);
        let mut sy_one = DeviceVec::zeros(client, sk_m);
        let mut sy_plan = DeviceVec::zeros(client, sk_m);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &sk_c,
            &x_sk_dev,
            F::from_f64_lossy(0.0),
            &mut sy_one,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &sk_c_plan,
            &x_sk_dev,
            F::from_f64_lossy(0.0),
            &mut sy_plan,
        )
        .unwrap();
        assert!(
            rel_err(
                &sy_plan.to_vec(client).unwrap(),
                &sy_one.to_vec(client).unwrap()
            ) < tol
        );
    }

    pub fn check_spgemm_and_geam<F: TestFloat>(client: &Client) {
        test_spgemm_and_geam::<F>(client);
    }
}

mod sparse_ops_ext_suite {
    use cubecl::prelude::*;
    use libresparse::{
        BsrMatrix, BsrTriangularAnalysis, Complex, ComplexBsrMatrix, ComplexCscMatrix,
        ComplexCsrMatrix, ComplexCsrMatrix64, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp,
        ComplexSparseCholesky64, ComplexSparseLdlt64, ComplexSparseLu64, ComplexSparseQr64,
        ComplexSymmetry, CooMatrix, CscMatrix, CsrMatrix, CsrMatrix64, CsrTriangularAnalysis,
        CsrTriangularAnalysis64, DenseMatrix, DeviceVec, Diag, Ordering, SparseVec, Transpose,
        Uplo, bsr_spsm, coo_spmv, coo_to_csr_i64, csc_spmm, csc_spmv, csc_spmv_op, csc_to_csr,
        csr_prune, csr_sddmm, csr_sort_indices, csr_spmm, csr_spmv, csr_spsm, csr_spsm_i64,
        csr_spsm_op, csr_to_coo, csr_to_csc, csr_to_dense, dense_to_csr, gather_vec, scatter_vec,
        spvec_axpby, spvec_rot, spvv, zbsr_spmm, zbsr_spmv, zcoo_to_csr, zcsc_spmm, zcsc_spmv,
        zcsr_geam, zcsr_sddmm, zcsr_spgemm, zcsr_spmm_i64, zcsr_spmv, zcsr_spmv_i64, zcsr_spsm,
        zcsr_spsm_i64, zcsr_sptrsv_i64, zcsr_to_dense, zcsr_transpose, zdense_to_csr,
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

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    }

    fn rel_err_slice(got: &[f64], expected: &[f64]) -> f64 {
        assert_eq!(got.len(), expected.len());
        let mut num = 0.0;
        let mut den = 0.0;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            num += (g - e) * (g - e);
            den += e * e;
        }
        num.sqrt() / den.sqrt().max(1e-30)
    }

    fn max_abs_diff(got: &[f64], expected: &[f64]) -> f64 {
        assert_eq!(got.len(), expected.len());
        got.iter()
            .zip(expected.iter())
            .map(|(&g, &e)| (g - e).abs())
            .fold(0.0_f64, f64::max)
    }

    fn vec_to_f64<F: TestFloat>(client: &Client, v: &DeviceVec<F>) -> Vec<f64> {
        v.to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect()
    }

    fn dense_to_f64<F: TestFloat>(client: &Client, m: &DenseMatrix<F>) -> Vec<f64> {
        m.to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect()
    }

    /// Build a 2D 5-point SPD grid Laplacian of size `(gx * gy)` with diagonal shift `shift`.
    fn build_2d_spd_grid(
        gx: usize,
        gy: usize,
        shift: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
        let n = gx * gy;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0);
        for y in 0..gy {
            for x in 0..gx {
                let id = y * gx + x;
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((id - gx, -1.0));
                }
                if x > 0 {
                    entries.push((id - 1, -1.0));
                }
                entries.push((id, 4.0 + shift));
                if x + 1 < gx {
                    entries.push((id + 1, -1.0));
                }
                if y + 1 < gy {
                    entries.push((id + gx, -1.0));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(v);
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    // ============================================================================
    // Pillar 1: SpVec, SpSM (CSR / CSR64 / Complex / BSR), SDDMM (Real & Complex)
    // ============================================================================

    fn check_pillar1_spvec_spsm_sddmm<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };
        let mut seed = 0x1501_u64;

        // --- 1A. SparseVec: gather, scatter, spvv, spvec_axpby, spvec_rot ---
        {
            let n = 128usize;
            let indices: Vec<i32> = vec![0, 5, 17, 33, 64, 99, 120, 127];
            let x_vals_f64: Vec<f64> = (0..indices.len()).map(|_| lcg(&mut seed)).collect();
            let y_dense_f64: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();

            let x_vals: Vec<F> = x_vals_f64.iter().map(|&v| F::from_f64(v)).collect();
            let y_vals: Vec<F> = y_dense_f64.iter().map(|&v| F::from_f64(v)).collect();
            let mut spx = SparseVec::from_host(client, n, &indices, &x_vals).unwrap();
            let mut y_dev = DeviceVec::from_slice(client, &y_vals);

            // spvv
            let got_dot = spvv(client, &spx, &y_dev).unwrap().to_f64_val();
            let exp_dot: f64 = indices
                .iter()
                .zip(x_vals_f64.iter())
                .map(|(&idx, &xv)| xv * y_dense_f64[idx as usize])
                .sum();
            assert!(
                (got_dot - exp_dot).abs() <= tol * (1.0 + exp_dot.abs()),
                "spvv mismatch: got={got_dot}, exp={exp_dot}"
            );

            // gather_vec
            let mut g_sp =
                SparseVec::from_host(client, n, &indices, &vec![F::from_f64(0.0); indices.len()])
                    .unwrap();
            gather_vec(client, &y_dev, &mut g_sp).unwrap();
            let (_, g_vals) = g_sp.to_host(client).unwrap();
            let g_f64: Vec<f64> = g_vals.into_iter().map(TestFloat::to_f64_val).collect();
            let exp_g: Vec<f64> = indices.iter().map(|&i| y_dense_f64[i as usize]).collect();
            assert!(rel_err_slice(&g_f64, &exp_g) < tol, "gather_vec failed");

            // scatter_vec
            let mut sc_dense = DeviceVec::from_slice(client, &y_vals);
            scatter_vec(client, &spx, &mut sc_dense).unwrap();
            let sc_got = vec_to_f64(client, &sc_dense);
            let mut sc_exp = y_dense_f64.clone();
            for (&idx, &xv) in indices.iter().zip(x_vals_f64.iter()) {
                sc_exp[idx as usize] = xv;
            }
            assert!(rel_err_slice(&sc_got, &sc_exp) < tol, "scatter_vec failed");

            // spvec_axpby
            let alpha = 2.25;
            let beta = -0.75;
            spvec_axpby(
                client,
                F::from_f64(alpha),
                &spx,
                F::from_f64(beta),
                &mut y_dev,
            )
            .unwrap();
            let axpby_got = vec_to_f64(client, &y_dev);
            let mut axpby_exp: Vec<f64> = y_dense_f64.iter().map(|&v| beta * v).collect();
            for (&idx, &xv) in indices.iter().zip(x_vals_f64.iter()) {
                axpby_exp[idx as usize] += alpha * xv;
            }
            assert!(
                rel_err_slice(&axpby_got, &axpby_exp) < tol,
                "spvec_axpby failed"
            );

            // spvec_rot (Givens rotation)
            let theta = 0.6_f64;
            let (c, s) = (theta.cos(), theta.sin());
            let y_before = vec_to_f64(client, &y_dev);
            spvec_rot(client, &mut spx, &mut y_dev, F::from_f64(c), F::from_f64(s)).unwrap();
            let (_, x_rot_vals) = spx.to_host(client).unwrap();
            let x_rot: Vec<f64> = x_rot_vals.into_iter().map(TestFloat::to_f64_val).collect();
            let y_rot = vec_to_f64(client, &y_dev);
            let mut exp_x_rot = vec![0.0; indices.len()];
            let mut exp_y_rot = y_before.clone();
            for (k, &idx) in indices.iter().enumerate() {
                let xi = x_vals_f64[k];
                let yi = y_before[idx as usize];
                exp_x_rot[k] = c * xi + s * yi;
                exp_y_rot[idx as usize] = -s * xi + c * yi;
            }
            assert!(
                rel_err_slice(&x_rot, &exp_x_rot) < tol,
                "spvec_rot x failed"
            );
            assert!(
                rel_err_slice(&y_rot, &exp_y_rot) < tol,
                "spvec_rot y failed"
            );
        }

        // --- 1B. Multi-RHS CSR SpSM (Lower/Upper, Unit/NonUnit, Trans, CSR64, Complex, BSR) ---
        {
            let (n, rp_full, ci_full, vals_full) = build_2d_spd_grid(6, 6, 2.0);
            // Extract lower and upper triangular matrices
            let mut l_rp = vec![0i32; n + 1];
            let mut l_ci = Vec::new();
            let mut l_val = Vec::new();
            let mut u_rp = vec![0i32; n + 1];
            let mut u_ci = Vec::new();
            let mut u_val = Vec::new();
            for i in 0..n {
                for k in (rp_full[i] as usize)..(rp_full[i + 1] as usize) {
                    let c = ci_full[k] as usize;
                    let v = vals_full[k];
                    if c <= i {
                        l_ci.push(c as i32);
                        l_val.push(if c == i { 3.5 } else { 0.4 * v });
                    }
                    if c >= i {
                        u_ci.push(c as i32);
                        u_val.push(if c == i { 3.5 } else { 0.4 * v });
                    }
                }
                l_rp[i + 1] = l_ci.len() as i32;
                u_rp[i + 1] = u_ci.len() as i32;
            }

            let l_f: Vec<F> = l_val.iter().map(|&v| F::from_f64(v)).collect();
            let u_f: Vec<F> = u_val.iter().map(|&v| F::from_f64(v)).collect();
            let l_csr = CsrMatrix::from_host(client, n, n, &l_rp, &l_ci, &l_f).unwrap();
            let u_csr = CsrMatrix::from_host(client, n, n, &u_rp, &u_ci, &u_f).unwrap();
            let l_ana = CsrTriangularAnalysis::analyze_csr(client, &l_csr, Uplo::Lower).unwrap();
            let u_ana = CsrTriangularAnalysis::analyze_csr(client, &u_csr, Uplo::Upper).unwrap();

            for &nrhs in &[1usize, 3, 7] {
                let x_true_f64: Vec<f64> = (0..n * nrhs).map(|_| lcg(&mut seed)).collect();
                let x_true: Vec<F> = x_true_f64.iter().map(|&v| F::from_f64(v)).collect();
                let x_true_mat = DenseMatrix::from_col_major(client, n, nrhs, &x_true).unwrap();

                // Lower NonUnit with alpha = 1.5: L * X = alpha * B => B = (1/alpha) * L * X_true
                let alpha = 1.5;
                let mut b_mat = DenseMatrix::zeros(client, n, nrhs);
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::from_f64(1.0 / alpha),
                    &l_csr,
                    &x_true_mat,
                    F::from_f64(0.0),
                    &mut b_mat,
                )
                .unwrap();
                let mut x_out = DenseMatrix::zeros(client, n, nrhs);
                csr_spsm(
                    client,
                    &l_ana,
                    &l_csr,
                    Diag::NonUnit,
                    F::from_f64(alpha),
                    &b_mat,
                    &mut x_out,
                )
                .unwrap();
                let got = dense_to_f64(client, &x_out);
                assert!(
                    rel_err_slice(&got, &x_true_f64) < tol,
                    "csr_spsm Lower nrhs={nrhs} failed: err={:.3e}",
                    rel_err_slice(&got, &x_true_f64)
                );

                // Upper NonUnit via csr_spsm
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::from_f64(1.0),
                    &u_csr,
                    &x_true_mat,
                    F::from_f64(0.0),
                    &mut b_mat,
                )
                .unwrap();
                csr_spsm(
                    client,
                    &u_ana,
                    &u_csr,
                    Diag::NonUnit,
                    F::from_f64(1.0),
                    &b_mat,
                    &mut x_out,
                )
                .unwrap();
                let got_u = dense_to_f64(client, &x_out);
                assert!(
                    rel_err_slice(&got_u, &x_true_f64) < tol,
                    "csr_spsm Upper nrhs={nrhs} failed"
                );

                // csr_spsm_op with Transpose::Trans on L (L^T X = B, where L^T == U)
                csr_spsm_op(
                    client,
                    &l_csr,
                    Uplo::Lower,
                    Diag::NonUnit,
                    Transpose::Trans,
                    F::from_f64(1.0),
                    &b_mat,
                    &mut x_out,
                )
                .unwrap();
                let got_lt = dense_to_f64(client, &x_out);
                assert!(
                    rel_err_slice(&got_lt, &x_true_f64) < tol,
                    "csr_spsm_op Trans nrhs={nrhs} failed"
                );
            }

            // csr_spsm_i64
            let l_rp64: Vec<i64> = l_rp.iter().map(|&v| v as i64).collect();
            let l_ci64: Vec<i64> = l_ci.iter().map(|&v| v as i64).collect();
            let l_csr64 = CsrMatrix64::from_host(client, n, n, &l_rp64, &l_ci64, &l_f).unwrap();
            let ana64 =
                CsrTriangularAnalysis64::analyze_csr64(client, &l_csr64, Uplo::Lower).unwrap();
            let nrhs = 5usize;
            let x_true_f64: Vec<f64> = (0..n * nrhs).map(|_| lcg(&mut seed)).collect();
            let x_true: Vec<F> = x_true_f64.iter().map(|&v| F::from_f64(v)).collect();
            let x_true_mat = DenseMatrix::from_col_major(client, n, nrhs, &x_true).unwrap();
            let mut b_mat = DenseMatrix::zeros(client, n, nrhs);
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &l_csr,
                &x_true_mat,
                F::from_f64(0.0),
                &mut b_mat,
            )
            .unwrap();
            let mut x64_out = DenseMatrix::zeros(client, n, nrhs);
            csr_spsm_i64(
                client,
                &ana64,
                &l_csr64,
                Diag::NonUnit,
                F::from_f64(1.0),
                &b_mat,
                &mut x64_out,
            )
            .unwrap();
            assert!(
                rel_err_slice(&dense_to_f64(client, &x64_out), &x_true_f64) < tol,
                "csr_spsm_i64 failed"
            );

            // zcsr_spsm
            let l_zvals: Vec<Complex<F>> = l_val
                .iter()
                .enumerate()
                .map(|(k, &v)| {
                    Complex::new(F::from_f64(v), F::from_f64(0.15 * ((k % 5) as f64 - 2.0)))
                })
                .collect();
            let lz_csr = ComplexCsrMatrix::from_host(client, n, n, &l_rp, &l_ci, &l_zvals).unwrap();
            let lz_ana =
                CsrTriangularAnalysis::analyze_complex_csr(client, &lz_csr, Uplo::Lower).unwrap();
            let zx_re: Vec<f64> = (0..n * nrhs).map(|_| lcg(&mut seed)).collect();
            let zx_im: Vec<f64> = (0..n * nrhs).map(|_| lcg(&mut seed)).collect();
            let zx_mat = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                n,
                nrhs,
                &zx_re.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &zx_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let mut zb_mat = ComplexDenseMatrix::zeros(client, n, nrhs);
            libresparse::zcsr_spmm(
                client,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &lz_csr,
                &zx_mat,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut zb_mat,
            )
            .unwrap();
            let mut zx_out = ComplexDenseMatrix::zeros(client, n, nrhs);
            zcsr_spsm(
                client,
                &lz_ana,
                &lz_csr,
                Diag::NonUnit,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &zb_mat,
                &mut zx_out,
            )
            .unwrap();
            assert!(
                rel_err_slice(&dense_to_f64(client, zx_out.re()), &zx_re) < tol,
                "zcsr_spsm re failed"
            );
            assert!(
                rel_err_slice(&dense_to_f64(client, zx_out.im()), &zx_im) < tol,
                "zcsr_spsm im failed"
            );

            // bsr_spsm (block_size = 3, mb = 6 -> n = 18)
            let mb = 6usize;
            let bs = 3usize;
            let nb = mb * bs;
            let mut b_rp = vec![0i32; mb + 1];
            let mut b_ci = Vec::new();
            let mut b_vals = Vec::new();
            for br in 0..mb {
                if br > 0 {
                    b_ci.push((br - 1) as i32);
                    for r in 0..bs {
                        for c in 0..bs {
                            b_vals.push(F::from_f64(0.1 * ((r + c) as f64 - 1.5)));
                        }
                    }
                }
                b_ci.push(br as i32);
                // Lower triangular diagonal block
                for r in 0..bs {
                    for c in 0..bs {
                        let v = if c == r {
                            4.0
                        } else if c < r {
                            -0.5
                        } else {
                            0.0
                        };
                        b_vals.push(F::from_f64(v));
                    }
                }
                b_rp[br + 1] = b_ci.len() as i32;
            }
            let bsr = BsrMatrix::from_host(client, mb, mb, bs, &b_rp, &b_ci, &b_vals).unwrap();
            let bsr_ana = BsrTriangularAnalysis::analyze_bsr(client, &bsr, Uplo::Lower).unwrap();
            let bx_true_f64: Vec<f64> = (0..nb * 4).map(|_| lcg(&mut seed)).collect();
            let bx_true = DenseMatrix::from_col_major(
                client,
                nb,
                4,
                &bx_true_f64
                    .iter()
                    .map(|&v| F::from_f64(v))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let mut bb_mat = DenseMatrix::zeros(client, nb, 4);
            libresparse::bsr_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &bsr,
                &bx_true,
                F::from_f64(0.0),
                &mut bb_mat,
            )
            .unwrap();
            let mut bx_out = DenseMatrix::zeros(client, nb, 4);
            bsr_spsm(
                client,
                &bsr_ana,
                &bsr,
                Diag::NonUnit,
                F::from_f64(1.0),
                &bb_mat,
                &mut bx_out,
            )
            .unwrap();
            assert!(
                rel_err_slice(&dense_to_f64(client, &bx_out), &bx_true_f64) < tol,
                "bsr_spsm failed"
            );
        }

        // --- 1C. SDDMM (Real small-K & large-K across Transpose combos, plus Complex) ---
        {
            let m = 24usize;
            let n = 20usize;
            let mut rp = vec![0i32; m + 1];
            let mut ci = Vec::new();
            for i in 0..m {
                for j in 0..n {
                    if (i * 7 + j * 13) % 5 == 0 {
                        ci.push(j as i32);
                    }
                }
                rp[i + 1] = ci.len() as i32;
            }
            let nnz = ci.len();
            let c0_f64: Vec<f64> = (0..nnz).map(|_| lcg(&mut seed)).collect();

            for &(k, ta, tb, alpha, beta) in &[
                (8usize, Transpose::NoTrans, Transpose::NoTrans, 1.75, 0.0),
                (32usize, Transpose::NoTrans, Transpose::NoTrans, 1.0, 0.0),
                (64usize, Transpose::NoTrans, Transpose::NoTrans, 1.0, 0.0),
                (96usize, Transpose::NoTrans, Transpose::NoTrans, 1.0, 0.0),
                (64usize, Transpose::NoTrans, Transpose::Trans, 1.75, 0.5),
                (48usize, Transpose::Trans, Transpose::NoTrans, 1.75, -0.25),
                (40usize, Transpose::Trans, Transpose::Trans, 1.75, 0.0),
            ] {
                let (am, an) = match ta {
                    Transpose::NoTrans => (m, k),
                    Transpose::Trans => (k, m),
                };
                let (bm, bn) = match tb {
                    Transpose::NoTrans => (k, n),
                    Transpose::Trans => (n, k),
                };
                let a_h: Vec<f64> = (0..am * an).map(|_| lcg(&mut seed)).collect();
                let b_h: Vec<f64> = (0..bm * bn).map(|_| lcg(&mut seed)).collect();
                let a_dev = DenseMatrix::from_col_major(
                    client,
                    am,
                    an,
                    &a_h.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                )
                .unwrap();
                let b_dev = DenseMatrix::from_col_major(
                    client,
                    bm,
                    bn,
                    &b_h.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                )
                .unwrap();
                let mut c_csr = CsrMatrix::from_host(
                    client,
                    m,
                    n,
                    &rp,
                    &ci,
                    &c0_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                )
                .unwrap();
                csr_sddmm(
                    client,
                    ta,
                    tb,
                    F::from_f64(alpha),
                    &a_dev,
                    &b_dev,
                    F::from_f64(beta),
                    &mut c_csr,
                )
                .unwrap();
                let (_, _, got_f) = c_csr.to_host(client).unwrap();
                let got: Vec<f64> = got_f.into_iter().map(TestFloat::to_f64_val).collect();
                let mut exp = vec![0.0; nnz];
                for r in 0..m {
                    for idx in (rp[r] as usize)..(rp[r + 1] as usize) {
                        let col = ci[idx] as usize;
                        let mut acc = 0.0;
                        for p in 0..k {
                            let av = match ta {
                                Transpose::NoTrans => a_h[p * m + r],
                                Transpose::Trans => a_h[r * k + p],
                            };
                            let bv = match tb {
                                Transpose::NoTrans => b_h[col * k + p],
                                Transpose::Trans => b_h[p * n + col],
                            };
                            acc += av * bv;
                        }
                        exp[idx] = alpha * acc + beta * c0_f64[idx];
                    }
                }
                assert!(
                    rel_err_slice(&got, &exp) < tol,
                    "csr_sddmm k={k} alpha={alpha} beta={beta} failed: err={:.3e}",
                    rel_err_slice(&got, &exp)
                );
            }

            // Ring-buffer wraparound regression test (`20×20 = 400 > ring_cap=256`) for
            // `csr_sptrsv` and `csr_spsm` (`nrhs = 16`).
            {
                let (gn, grp, gci, gvals) = build_2d_spd_grid(20, 20, 2.0);
                let mut l_rp = vec![0i32; gn + 1];
                let mut l_ci = Vec::new();
                let mut l_val = Vec::new();
                for i in 0..gn {
                    for idx in (grp[i] as usize)..(grp[i + 1] as usize) {
                        let c = gci[idx] as usize;
                        if c <= i {
                            l_ci.push(c as i32);
                            l_val.push(if c == i { 3.5 } else { 0.35 * gvals[idx] });
                        }
                    }
                    l_rp[i + 1] = l_ci.len() as i32;
                }
                let l_f: Vec<F> = l_val.iter().map(|&v| F::from_f64(v)).collect();
                let l_csr = CsrMatrix::from_host(client, gn, gn, &l_rp, &l_ci, &l_f).unwrap();
                let l_ana =
                    CsrTriangularAnalysis::analyze_csr(client, &l_csr, Uplo::Lower).unwrap();

                let nrhs = 16usize;
                let x_true_f64: Vec<f64> = (0..gn * nrhs).map(|_| lcg(&mut seed)).collect();
                let x_true: Vec<F> = x_true_f64.iter().map(|&v| F::from_f64(v)).collect();
                let x_true_mat = DenseMatrix::from_col_major(client, gn, nrhs, &x_true).unwrap();
                let mut b_mat = DenseMatrix::zeros(client, gn, nrhs);
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::from_f64(1.0),
                    &l_csr,
                    &x_true_mat,
                    F::from_f64(0.0),
                    &mut b_mat,
                )
                .unwrap();

                // Single-RHS SpTRSV via ring wraparound
                let b_col0_f64 = dense_to_f64(client, &b_mat);
                let b_vec = DeviceVec::from_slice(
                    client,
                    &b_col0_f64[..gn]
                        .iter()
                        .map(|&v| F::from_f64(v))
                        .collect::<Vec<_>>(),
                );
                let mut x_vec = DeviceVec::<F>::zeros(client, gn);
                libresparse::csr_sptrsv(client, &l_csr, &l_ana, Diag::NonUnit, &b_vec, &mut x_vec)
                    .unwrap();
                let got_v = vec_to_f64(client, &x_vec);
                assert!(
                    rel_err_slice(&got_v, &x_true_f64[..gn]) < tol,
                    "csr_sptrsv 20x20 ring wraparound failed: err={:.3e}",
                    rel_err_slice(&got_v, &x_true_f64[..gn])
                );

                // Multi-RHS SpSM (nrhs = 16) via ring wraparound
                let mut x_out = DenseMatrix::zeros(client, gn, nrhs);
                csr_spsm(
                    client,
                    &l_ana,
                    &l_csr,
                    Diag::NonUnit,
                    F::from_f64(1.0),
                    &b_mat,
                    &mut x_out,
                )
                .unwrap();
                let got_m = dense_to_f64(client, &x_out);
                assert!(
                    rel_err_slice(&got_m, &x_true_f64) < tol,
                    "csr_spsm 20x20 nrhs=16 ring wraparound failed: err={:.3e}",
                    rel_err_slice(&got_m, &x_true_f64)
                );
            }

            // Complex SDDMM: (NoTrans, ConjTrans) with non-zero complex alpha & beta
            let k = 36usize;
            let a_re: Vec<f64> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let a_im: Vec<f64> = (0..m * k).map(|_| lcg(&mut seed)).collect();
            let b_re: Vec<f64> = (0..n * k).map(|_| lcg(&mut seed)).collect();
            let b_im: Vec<f64> = (0..n * k).map(|_| lcg(&mut seed)).collect();
            let c0_im: Vec<f64> = (0..nnz).map(|_| lcg(&mut seed)).collect();

            let za = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                m,
                k,
                &a_re.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &a_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let zb = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                n,
                k,
                &b_re.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &b_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let mut zc = ComplexCsrMatrix::from_csr_real_imag(
                client,
                m,
                n,
                &rp,
                &ci,
                &c0_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &c0_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let (ar, ai) = (1.2, -0.4);
            let (br, bi) = (0.3, 0.7);
            zcsr_sddmm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::ConjTrans,
                Complex::new(F::from_f64(ar), F::from_f64(ai)),
                &za,
                &zb,
                Complex::new(F::from_f64(br), F::from_f64(bi)),
                &mut zc,
            )
            .unwrap();
            let (_, _, got_z) = zc.to_host(client).unwrap();
            let got_zr: Vec<f64> = got_z.iter().map(|z| z.re.to_f64_val()).collect();
            let got_zi: Vec<f64> = got_z.iter().map(|z| z.im.to_f64_val()).collect();
            let mut exp_zr = vec![0.0; nnz];
            let mut exp_zi = vec![0.0; nnz];
            for r in 0..m {
                for idx in (rp[r] as usize)..(rp[r + 1] as usize) {
                    let col = ci[idx] as usize;
                    let mut pr = 0.0;
                    let mut pi = 0.0;
                    for p in 0..k {
                        let xr = a_re[p * m + r];
                        let xi = a_im[p * m + r];
                        // B^H[p, col] = conj(B[col, p])
                        let yr = b_re[p * n + col];
                        let yi = -b_im[p * n + col];
                        pr += xr * yr - xi * yi;
                        pi += xr * yi + xi * yr;
                    }
                    exp_zr[idx] = (ar * pr - ai * pi) + (br * c0_f64[idx] - bi * c0_im[idx]);
                    exp_zi[idx] = (ar * pi + ai * pr) + (br * c0_im[idx] + bi * c0_f64[idx]);
                }
            }
            assert!(
                rel_err_slice(&got_zr, &exp_zr) < tol,
                "zcsr_sddmm re failed"
            );
            assert!(
                rel_err_slice(&got_zi, &exp_zi) < tol,
                "zcsr_sddmm im failed"
            );
        }
    }

    // ============================================================================
    // Pillar 2: Format Ecosystem (CSC/COO/Dense/Prune/Sort) & Complex Parity
    // ============================================================================

    fn check_pillar2_formats_and_complex_parity<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };
        let mut seed = 0x1502_u64;

        // --- 2A. CSC, COO, Sparse<->Dense, Prune, Sort ---
        {
            let m = 18usize;
            let n = 15usize;
            let mut d_host = vec![0.0f64; m * n];
            for j in 0..n {
                for i in 0..m {
                    if (i * 5 + j * 3) % 4 == 0 {
                        let v = lcg(&mut seed);
                        d_host[j * m + i] = if v.abs() < 0.2 { 0.5 } else { v };
                    }
                }
            }
            let d_dev = DenseMatrix::from_col_major(
                client,
                m,
                n,
                &d_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();

            // dense_to_csr -> csr_to_dense round-trip
            let csr = dense_to_csr(client, &d_dev, F::from_f64(0.0)).unwrap();
            let d_back = csr_to_dense(client, &csr).unwrap();
            assert!(
                max_abs_diff(&dense_to_f64(client, &d_back), &d_host) < tol,
                "dense_to_csr / csr_to_dense roundtrip failed"
            );

            // csr_to_csc -> csc_to_csr + csc_spmv / csc_spmv_op / csc_spmm
            let csc: CscMatrix<F> = csr_to_csc(client, &csr).unwrap();
            let csr_back = csc_to_csr(client, &csc).unwrap();
            let d_from_csc = csr_to_dense(client, &csr_back).unwrap();
            assert!(
                max_abs_diff(&dense_to_f64(client, &d_from_csc), &d_host) < tol,
                "csr_to_csc / csc_to_csr roundtrip failed"
            );

            let x_f64: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
            let x_dev = DeviceVec::from_slice(
                client,
                &x_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let mut y_csr = DeviceVec::zeros(client, m);
            let mut y_csc = DeviceVec::zeros(client, m);
            csr_spmv(
                client,
                F::from_f64(1.3),
                &csr,
                &x_dev,
                F::from_f64(0.0),
                &mut y_csr,
            )
            .unwrap();
            csc_spmv(
                client,
                F::from_f64(1.3),
                &csc,
                &x_dev,
                F::from_f64(0.0),
                &mut y_csc,
            )
            .unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &y_csc), &vec_to_f64(client, &y_csr)) < tol,
                "csc_spmv failed"
            );

            // csc_spmv_op(Trans) vs dense A^T * w
            let w_f64: Vec<f64> = (0..m).map(|_| lcg(&mut seed)).collect();
            let w_dev = DeviceVec::from_slice(
                client,
                &w_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let mut yt_csc = DeviceVec::zeros(client, n);
            csc_spmv_op(
                client,
                Transpose::Trans,
                F::from_f64(1.0),
                &csc,
                &w_dev,
                F::from_f64(0.0),
                &mut yt_csc,
            )
            .unwrap();
            let mut exp_yt = vec![0.0; n];
            for j in 0..n {
                for i in 0..m {
                    exp_yt[j] += d_host[j * m + i] * w_f64[i];
                }
            }
            assert!(
                rel_err_slice(&vec_to_f64(client, &yt_csc), &exp_yt) < tol,
                "csc_spmv_op Trans failed"
            );

            // csc_spmm
            let b_f64: Vec<f64> = (0..n * 4).map(|_| lcg(&mut seed)).collect();
            let b_dev = DenseMatrix::from_col_major(
                client,
                n,
                4,
                &b_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let mut c_csr = DenseMatrix::zeros(client, m, 4);
            let mut c_csc = DenseMatrix::zeros(client, m, 4);
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &csr,
                &b_dev,
                F::from_f64(0.0),
                &mut c_csr,
            )
            .unwrap();
            csc_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &csc,
                &b_dev,
                F::from_f64(0.0),
                &mut c_csc,
            )
            .unwrap();
            assert!(
                rel_err_slice(&dense_to_f64(client, &c_csc), &dense_to_f64(client, &c_csr)) < tol,
                "csc_spmm failed"
            );

            // csr_to_coo, coo_spmv, CooMatrix::to_csr, coo_to_csr_i64
            let coo: CooMatrix<F> = csr_to_coo(client, &csr).unwrap();
            let mut y_coo = DeviceVec::zeros(client, m);
            coo_spmv(
                client,
                F::from_f64(1.3),
                &coo,
                &x_dev,
                F::from_f64(0.0),
                &mut y_coo,
            )
            .unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &y_coo), &vec_to_f64(client, &y_csr)) < tol,
                "coo_spmv failed"
            );
            let (coo_r, coo_c, coo_v) = coo.to_host(client).unwrap();
            let r64: Vec<i64> = coo_r.iter().map(|&v| v as i64).collect();
            let c64: Vec<i64> = coo_c.iter().map(|&v| v as i64).collect();
            let csr64_from_coo = coo_to_csr_i64(client, m, n, &r64, &c64, &coo_v).unwrap();
            assert_eq!(csr64_from_coo.nnz(), csr.nnz());

            // csr_prune (threshold = 0.5)
            let pruned = csr_prune(client, &csr, F::from_f64(0.5)).unwrap();
            let (_, _, pv) = pruned.to_host(client).unwrap();
            for &v in &pv {
                assert!(
                    v.to_f64_val().abs() > 0.5 - 1e-6,
                    "csr_prune left entry <= tol"
                );
            }
            let exp_count = d_host.iter().filter(|&&v| v.abs() > 0.5).count();
            assert_eq!(pruned.nnz(), exp_count, "csr_prune nnz count mismatch");

            // csr_sort_indices (unsorted columns + duplicates)
            let u_rp = vec![0i32, 3, 5];
            let u_ci = vec![2i32, 0, 2, 1, 0];
            let u_vals: Vec<F> = [1.0, 2.0, 3.0, 4.0, 5.0]
                .iter()
                .map(|&v| F::from_f64(v))
                .collect();
            let unsorted = CsrMatrix::from_host(client, 2, 3, &u_rp, &u_ci, &u_vals).unwrap();
            let sorted = csr_sort_indices(client, &unsorted).unwrap();
            let (s_rp, s_ci, s_vals) = sorted.to_host(client).unwrap();
            assert_eq!(s_rp, vec![0, 2, 4]);
            assert_eq!(s_ci, vec![0, 2, 0, 1]);
            let s_f64: Vec<f64> = s_vals.into_iter().map(TestFloat::to_f64_val).collect();
            assert!(
                max_abs_diff(&s_f64, &[2.0, 4.0, 5.0, 4.0]) < tol,
                "csr_sort_indices failed"
            );
        }

        // --- 2B. Complex Sparse Parity (zcsr_transpose, zcsr_geam, zcsr_spgemm, zcoo/zdense, ComplexCsc, ComplexBsr, ComplexCsrMatrix64 + 64-bit direct solvers) ---
        {
            let n = 10usize;
            let mut a_re = vec![0.0f64; n * n];
            let mut a_im = vec![0.0f64; n * n];
            let mut b_re = vec![0.0f64; n * n];
            let mut b_im = vec![0.0f64; n * n];
            for j in 0..n {
                for i in 0..n {
                    if (i + 2 * j) % 3 == 0 || i == j {
                        a_re[j * n + i] = lcg(&mut seed);
                        a_im[j * n + i] = lcg(&mut seed);
                    }
                    if (2 * i + j) % 3 == 0 || i == j {
                        b_re[j * n + i] = lcg(&mut seed);
                        b_im[j * n + i] = lcg(&mut seed);
                    }
                }
            }
            let za_d = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                n,
                n,
                &a_re.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &a_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let zb_d = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                n,
                n,
                &b_re.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &b_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();

            // zdense_to_csr <-> zcsr_to_dense
            let za_csr = zdense_to_csr(client, &za_d, F::from_f64(0.0)).unwrap();
            let zb_csr = zdense_to_csr(client, &zb_d, F::from_f64(0.0)).unwrap();
            let za_back = zcsr_to_dense(client, &za_csr).unwrap();
            assert!(max_abs_diff(&dense_to_f64(client, za_back.re()), &a_re) < tol);
            assert!(max_abs_diff(&dense_to_f64(client, za_back.im()), &a_im) < tol);

            // zcsr_transpose (conj = true => A^H)
            let za_h = zcsr_transpose(client, &za_csr, true).unwrap();
            let za_h_d = zcsr_to_dense(client, &za_h).unwrap();
            let mut exp_ah_re = vec![0.0; n * n];
            let mut exp_ah_im = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    exp_ah_re[j * n + i] = a_re[i * n + j];
                    exp_ah_im[j * n + i] = -a_im[i * n + j];
                }
            }
            assert!(
                max_abs_diff(&dense_to_f64(client, za_h_d.re()), &exp_ah_re) < tol,
                "zcsr_transpose re failed"
            );
            assert!(
                max_abs_diff(&dense_to_f64(client, za_h_d.im()), &exp_ah_im) < tol,
                "zcsr_transpose im failed"
            );

            // zcsr_geam
            let alpha = Complex::new(F::from_f64(1.5), F::from_f64(-0.5));
            let beta = Complex::new(F::from_f64(-0.25), F::from_f64(0.75));
            let zc_geam = zcsr_geam(client, alpha, &za_csr, beta, &zb_csr).unwrap();
            let zc_geam_d = zcsr_to_dense(client, &zc_geam).unwrap();
            let mut exp_gr = vec![0.0; n * n];
            let mut exp_gi = vec![0.0; n * n];
            for idx in 0..n * n {
                exp_gr[idx] =
                    (1.5 * a_re[idx] - (-0.5) * a_im[idx]) + (-0.25 * b_re[idx] - 0.75 * b_im[idx]);
                exp_gi[idx] =
                    (1.5 * a_im[idx] + (-0.5) * a_re[idx]) + (-0.25 * b_im[idx] + 0.75 * b_re[idx]);
            }
            assert!(
                rel_err_slice(&dense_to_f64(client, zc_geam_d.re()), &exp_gr) < tol,
                "zcsr_geam re failed"
            );
            assert!(
                rel_err_slice(&dense_to_f64(client, zc_geam_d.im()), &exp_gi) < tol,
                "zcsr_geam im failed"
            );

            // zcsr_spgemm (3M Gauss)
            let zc_prod = zcsr_spgemm(client, &za_csr, &zb_csr).unwrap();
            let zc_prod_d = zcsr_to_dense(client, &zc_prod).unwrap();
            let mut exp_pr = vec![0.0; n * n];
            let mut exp_pi = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    let mut sr = 0.0;
                    let mut si = 0.0;
                    for p in 0..n {
                        let ar = a_re[p * n + i];
                        let ai = a_im[p * n + i];
                        let br = b_re[j * n + p];
                        let bi = b_im[j * n + p];
                        sr += ar * br - ai * bi;
                        si += ar * bi + ai * br;
                    }
                    exp_pr[j * n + i] = sr;
                    exp_pi[j * n + i] = si;
                }
            }
            assert!(
                rel_err_slice(&dense_to_f64(client, zc_prod_d.re()), &exp_pr) < tol,
                "zcsr_spgemm re failed"
            );
            assert!(
                rel_err_slice(&dense_to_f64(client, zc_prod_d.im()), &exp_pi) < tol,
                "zcsr_spgemm im failed"
            );

            // zcoo_to_csr with duplicate entry merging
            let zcoo = zcoo_to_csr(
                client,
                2,
                2,
                &[0, 0, 1],
                &[1, 1, 0],
                &[
                    Complex::new(F::from_f64(1.0), F::from_f64(2.0)),
                    Complex::new(F::from_f64(3.0), F::from_f64(-1.0)),
                    Complex::new(F::from_f64(-2.0), F::from_f64(4.0)),
                ],
            )
            .unwrap();
            let (zrp, zci, zv) = zcoo.to_host(client).unwrap();
            assert_eq!(zrp, vec![0, 1, 2]);
            assert_eq!(zci, vec![1, 0]);
            assert!(
                (zv[0].re.to_f64_val() - 4.0).abs() < tol
                    && (zv[0].im.to_f64_val() - 1.0).abs() < tol
            );

            // ComplexCscMatrix (zcsc_spmv & zcsc_spmm across NoTrans/Trans/ConjTrans)
            let zcsc = ComplexCscMatrix::from_complex_csr(client, &za_csr).unwrap();
            let vx_re: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
            let vx_im: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
            let vx = ComplexDeviceVec::from_real_imag(
                client,
                &vx_re.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &vx_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let mut vy_csr = ComplexDeviceVec::zeros(client, n);
            let mut vy_csc = ComplexDeviceVec::zeros(client, n);
            zcsr_spmv(
                client,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &za_csr,
                &vx,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut vy_csr,
            )
            .unwrap();
            zcsc_spmv(
                client,
                ComplexOp::NoTrans,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &zcsc,
                &vx,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut vy_csc,
            )
            .unwrap();
            assert!(
                rel_err_slice(
                    &vec_to_f64(client, vy_csc.re()),
                    &vec_to_f64(client, vy_csr.re())
                ) < tol
            );
            assert!(
                rel_err_slice(
                    &vec_to_f64(client, vy_csc.im()),
                    &vec_to_f64(client, vy_csr.im())
                ) < tol
            );

            let mut zmm_csc = ComplexDenseMatrix::zeros(client, n, n);
            zcsc_spmm(
                client,
                ComplexOp::ConjTrans,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &zcsc,
                &zb_d,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut zmm_csc,
            )
            .unwrap();
            let mut zmm_ref = ComplexDenseMatrix::zeros(client, n, n);
            libresparse::zcsr_spmm(
                client,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &za_h,
                &zb_d,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut zmm_ref,
            )
            .unwrap();
            assert!(
                rel_err_slice(
                    &dense_to_f64(client, zmm_csc.re()),
                    &dense_to_f64(client, zmm_ref.re())
                ) < tol
            );
            assert!(
                rel_err_slice(
                    &dense_to_f64(client, zmm_csc.im()),
                    &dense_to_f64(client, zmm_ref.im())
                ) < tol
            );

            // ComplexBsrMatrix (zbsr_spmv & zbsr_spmm)
            let mb = 3usize;
            let bs = 2usize;
            let zbsr_vals: Vec<Complex<F>> = (0..mb * bs * bs)
                .map(|_| Complex::new(F::from_f64(lcg(&mut seed)), F::from_f64(lcg(&mut seed))))
                .collect();
            let zbsr = ComplexBsrMatrix::from_host(
                client,
                mb,
                mb,
                bs,
                &[0, 1, 2, 3],
                &[0, 1, 2],
                &zbsr_vals,
            )
            .unwrap();
            let bx = ComplexDeviceVec::from_real_imag(
                client,
                &(0..mb * bs)
                    .map(|_| F::from_f64(lcg(&mut seed)))
                    .collect::<Vec<_>>(),
                &(0..mb * bs)
                    .map(|_| F::from_f64(lcg(&mut seed)))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let mut by = ComplexDeviceVec::zeros(client, mb * bs);
            zbsr_spmv(
                client,
                ComplexOp::NoTrans,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &zbsr,
                &bx,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut by,
            )
            .unwrap();
            let bm = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                mb * bs,
                2,
                &(0..mb * bs * 2)
                    .map(|_| F::from_f64(lcg(&mut seed)))
                    .collect::<Vec<_>>(),
                &(0..mb * bs * 2)
                    .map(|_| F::from_f64(lcg(&mut seed)))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let mut bcm = ComplexDenseMatrix::zeros(client, mb * bs, 2);
            zbsr_spmm(
                client,
                ComplexOp::NoTrans,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &zbsr,
                &bm,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut bcm,
            )
            .unwrap();
            // Verify block-diagonal action on column 0 of bm
            let bm_re = dense_to_f64(client, bm.re());
            let bm_im = dense_to_f64(client, bm.im());
            let bc_re = dense_to_f64(client, bcm.re());
            let bc_im = dense_to_f64(client, bcm.im());
            for blk in 0..mb {
                for r in 0..bs {
                    let mut er = 0.0;
                    let mut ei = 0.0;
                    for c in 0..bs {
                        let v = zbsr_vals[blk * bs * bs + r * bs + c];
                        let vr = v.re.to_f64_val();
                        let vi = v.im.to_f64_val();
                        let xr = bm_re[blk * bs + c];
                        let xi = bm_im[blk * bs + c];
                        er += vr * xr - vi * xi;
                        ei += vr * xi + vi * xr;
                    }
                    assert!(
                        (bc_re[blk * bs + r] - er).abs() < tol,
                        "zbsr_spmm re mismatch"
                    );
                    assert!(
                        (bc_im[blk * bs + r] - ei).abs() < tol,
                        "zbsr_spmm im mismatch"
                    );
                }
            }

            // ComplexCsrMatrix64 ops + ComplexSparse{Cholesky,Ldlt,Lu,Qr}64
            let (gn, grp, gci, gval) = build_2d_spd_grid(4, 4, 3.0);
            let grp64: Vec<i64> = grp.iter().map(|&v| v as i64).collect();
            let gci64: Vec<i64> = gci.iter().map(|&v| v as i64).collect();
            // Hermitian positive definite 64-bit matrix: real diagonal, skew-symmetric imag off-diagonal
            let mut h_vals = Vec::with_capacity(gval.len());
            for i in 0..gn {
                for k in (grp[i] as usize)..(grp[i + 1] as usize) {
                    let c = gci[k] as usize;
                    let im = if i < c {
                        0.25
                    } else if i > c {
                        -0.25
                    } else {
                        0.0
                    };
                    h_vals.push(Complex::new(F::from_f64(gval[k]), F::from_f64(im)));
                }
            }
            let h64 =
                ComplexCsrMatrix64::from_host(client, gn, gn, &grp64, &gci64, &h_vals).unwrap();
            let gx_re: Vec<f64> = (0..gn).map(|_| lcg(&mut seed)).collect();
            let gx_im: Vec<f64> = (0..gn).map(|_| lcg(&mut seed)).collect();
            let gx = ComplexDeviceVec::from_real_imag(
                client,
                &gx_re.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                &gx_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let mut gb = ComplexDeviceVec::zeros(client, gn);
            zcsr_spmv_i64(
                client,
                ComplexOp::NoTrans,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &h64,
                &gx,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut gb,
            )
            .unwrap();

            // zcsr_spmm_i64
            let gmat = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                gn,
                2,
                &(0..gn * 2)
                    .map(|_| F::from_f64(lcg(&mut seed)))
                    .collect::<Vec<_>>(),
                &(0..gn * 2)
                    .map(|_| F::from_f64(lcg(&mut seed)))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let mut gmat_out = ComplexDenseMatrix::zeros(client, gn, 2);
            zcsr_spmm_i64(
                client,
                ComplexOp::NoTrans,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &h64,
                &gmat,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut gmat_out,
            )
            .unwrap();

            // zcsr_sptrsv_i64 & zcsr_spsm_i64 on lower part of h64
            let mut hl_rp = vec![0i64; gn + 1];
            let mut hl_ci = Vec::new();
            let mut hl_v = Vec::new();
            for i in 0..gn {
                for k in (grp[i] as usize)..(grp[i + 1] as usize) {
                    if gci[k] as usize <= i {
                        hl_ci.push(gci[k] as i64);
                        hl_v.push(h_vals[k]);
                    }
                }
                hl_rp[i + 1] = hl_ci.len() as i64;
            }
            let hl64 =
                ComplexCsrMatrix64::from_host(client, gn, gn, &hl_rp, &hl_ci, &hl_v).unwrap();
            let hl_ana =
                CsrTriangularAnalysis64::analyze_csr64(client, hl64.re_csr64(), Uplo::Lower)
                    .unwrap();
            let mut hlb = ComplexDeviceVec::zeros(client, gn);
            zcsr_spmv_i64(
                client,
                ComplexOp::NoTrans,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &hl64,
                &gx,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut hlb,
            )
            .unwrap();
            let mut hlx = ComplexDeviceVec::zeros(client, gn);
            zcsr_sptrsv_i64(client, &hl_ana, &hl64, Diag::NonUnit, &hlb, &mut hlx).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, hlx.re()), &gx_re) < tol,
                "zcsr_sptrsv_i64 failed"
            );
            let mut hlm_b = ComplexDenseMatrix::zeros(client, gn, 2);
            zcsr_spmm_i64(
                client,
                ComplexOp::NoTrans,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &hl64,
                &gmat,
                Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
                &mut hlm_b,
            )
            .unwrap();
            let mut hlm_x = ComplexDenseMatrix::zeros(client, gn, 2);
            zcsr_spsm_i64(
                client,
                &hl_ana,
                &hl64,
                Diag::NonUnit,
                Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
                &hlm_b,
                &mut hlm_x,
            )
            .unwrap();
            assert!(
                rel_err_slice(
                    &dense_to_f64(client, hlm_x.re()),
                    &dense_to_f64(client, gmat.re())
                ) < tol,
                "zcsr_spsm_i64 failed"
            );

            // ComplexSparseCholesky64
            let mut zchol64 =
                ComplexSparseCholesky64::analyze_csr64(client, &h64, Ordering::Amd).unwrap();
            zchol64.factorize(client, &h64).unwrap();
            let mut gx_sol = ComplexDeviceVec::zeros(client, gn);
            zchol64.solve(client, &gb, &mut gx_sol).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, gx_sol.re()), &gx_re) < tol,
                "ComplexSparseCholesky64 re failed"
            );
            assert!(
                rel_err_slice(&vec_to_f64(client, gx_sol.im()), &gx_im) < tol,
                "ComplexSparseCholesky64 im failed"
            );

            // ComplexSparseLdlt64
            let mut zldlt64 = ComplexSparseLdlt64::analyze_csr64(
                client,
                &h64,
                Ordering::Amd,
                ComplexSymmetry::Hermitian,
            )
            .unwrap();
            zldlt64.factorize(client, &h64).unwrap();
            zldlt64.solve(client, &gb, &mut gx_sol).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, gx_sol.re()), &gx_re) < tol,
                "ComplexSparseLdlt64 failed"
            );

            // ComplexSparseLu64
            let mut zlu64 = ComplexSparseLu64::analyze_csr64(client, &h64, Ordering::Amd).unwrap();
            zlu64.factorize(client, &h64).unwrap();
            zlu64.solve(client, &gb, &mut gx_sol).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, gx_sol.re()), &gx_re) < tol,
                "ComplexSparseLu64 failed"
            );

            // ComplexSparseQr64
            let mut zqr64 =
                ComplexSparseQr64::analyze_csr64(client, &h64, Ordering::Colamd).unwrap();
            zqr64.factorize(client, &h64).unwrap();
            zqr64.solve(client, &gb, &mut gx_sol).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, gx_sol.re()), &gx_re) < tol * 10.0,
                "ComplexSparseQr64 failed"
            );
        }
    }

    pub fn check_spvec_spsm_sddmm<F: TestFloat>(client: &Client) {
        check_pillar1_spvec_spsm_sddmm::<F>(client);
    }
    pub fn check_conversions_and_complex_sparse<F: TestFloat>(client: &Client) {
        check_pillar2_formats_and_complex_parity::<F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn csr_transpose_and_spmm() {
                let client = $get_client;
                spmm_transpose_suite::check_transpose_and_spmm::<$float>(&client);
            }

            #[test]
            fn spgemm_and_geam() {
                let client = $get_client;
                spgemm_geam_suite::check_spgemm_and_geam::<$float>(&client);
            }

            #[test]
            fn spvec_spsm_sddmm() {
                let client = $get_client;
                sparse_ops_ext_suite::check_spvec_spsm_sddmm::<$float>(&client);
            }

            #[test]
            fn conversions_and_complex_sparse() {
                let client = $get_client;
                sparse_ops_ext_suite::check_conversions_and_complex_sparse::<$float>(&client);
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
