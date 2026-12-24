//! Integration tests for dense linear matrix equations (`mat_eq`), continuous & discrete
//! algebraic Riccati equations (`riccati`), and sparse low-rank Lyapunov/Sylvester solvers
//! (`sparse_lyap`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod suite {
    use cubecl::prelude::*;
    use libresparse::{
        CareMethod, Complex, ComplexDenseMatrix, CsrMatrix, DenseMatrix, EksmConfig, GeevJob,
        LogmConfig, LowRankAdiConfig, Ordering, PowmConfig, RiccatiConfig, Transpose, care, dare,
        dlyap, dsylvester, expm, expm_frechet, geev, gemm, logm, lyap, lyap_chol,
        lyap_low_rank_adi, lyap_low_rank_eksm, powm, sylvester, sylvester_low_rank_eksm, zexpm,
        zgemm, zlogm, zpowm,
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

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    }

    fn dense_from_f64<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        col_major: &[f64],
    ) -> DenseMatrix<R, F> {
        let data: Vec<F> = col_major.iter().map(|&v| F::from_f64(v)).collect();
        DenseMatrix::from_col_major(client, nrows, ncols, &data).unwrap()
    }

    fn dense_to_f64<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        m: &DenseMatrix<R, F>,
    ) -> Vec<f64> {
        m.to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect()
    }

    fn fro_norm(v: &[f64]) -> f64 {
        v.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }

    fn fro_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    fn matmul_host(m: usize, k: usize, n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0_f64; m * n];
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

    fn transpose_host(m: usize, n: usize, a: &[f64]) -> Vec<f64> {
        let mut at = vec![0.0_f64; m * n];
        for j in 0..n {
            for i in 0..m {
                at[j + i * n] = a[i + j * m];
            }
        }
        at
    }

    fn sym_err_host(n: usize, a: &[f64]) -> f64 {
        let mut err2 = 0.0_f64;
        for j in 0..n {
            for i in 0..n {
                let d = a[i + j * n] - a[j + i * n];
                err2 += d * d;
            }
        }
        err2.sqrt() / fro_norm(a).max(1.0)
    }

    /// Build a 2D negative Dirichlet Laplacian `-L + beta * convection` of size `gx * gy` in CSR.
    /// When `convection == 0.0`, `-A` is strictly SPD (all eigenvalues of `A` in `(-8, 0)`).
    fn neg_laplacian_2d_csr<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        gx: usize,
        gy: usize,
        convection: f64,
    ) -> (CsrMatrix<R, F>, Vec<f64>) {
        let n = gx * gy;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::with_capacity(5 * n);
        let mut vals = Vec::with_capacity(5 * n);
        let mut dense = vec![0.0_f64; n * n];
        rp.push(0i32);
        for y in 0..gy {
            for x in 0..gx {
                let i = y * gx + x;
                let mut push = |j: usize, v: f64| {
                    ci.push(j as i32);
                    vals.push(F::from_f64(v));
                    dense[i + j * n] = v;
                };
                if y > 0 {
                    push(i - gx, 1.0 - convection);
                }
                if x > 0 {
                    push(i - 1, 1.0 + convection);
                }
                push(i, -4.0);
                if x + 1 < gx {
                    push(i + 1, 1.0 - convection);
                }
                if y + 1 < gy {
                    push(i + gx, 1.0 + convection);
                }
                rp.push(ci.len() as i32);
            }
        }
        let csr = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        (csr, dense)
    }

    // ============================================================================
    // Pillar 1 Tests: Dense Matrix Equations
    // ============================================================================

    fn check_pillar1_mat_eq<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 1e-4 };
        let mut rng = 0x1401_0001u64;

        // 1. Sylvester: A X + X B = C (rectangular 12 x 9 with complex eigenvalues)
        {
            let (m, n) = (12, 9);
            let mut a_h = vec![0.0; m * m];
            let mut b_h = vec![0.0; n * n];
            let mut c_h = vec![0.0; m * n];
            for j in 0..m {
                for i in 0..m {
                    a_h[i + j * m] = 0.4 * lcg_next(&mut rng);
                }
                a_h[j + j * m] -= 3.5; // shift to LHP
            }
            // Add skew component so A has complex conjugate eigenvalues (2x2 Schur blocks).
            for i in 0..m - 1 {
                a_h[i + (i + 1) * m] += 1.2;
                a_h[(i + 1) + i * m] -= 1.2;
            }
            for j in 0..n {
                for i in 0..n {
                    b_h[i + j * n] = 0.4 * lcg_next(&mut rng);
                }
                b_h[j + j * n] -= 2.5;
            }
            for i in 0..n - 1 {
                b_h[i + (i + 1) * n] += 0.9;
                b_h[(i + 1) + i * n] -= 0.9;
            }
            for v in &mut c_h {
                *v = lcg_next(&mut rng);
            }

            let a = dense_from_f64::<R, F>(client, m, m, &a_h);
            let b = dense_from_f64::<R, F>(client, n, n, &b_h);
            let c = dense_from_f64::<R, F>(client, m, n, &c_h);
            let x = sylvester(client, &a, &b, &c).unwrap();
            let x_h = dense_to_f64(client, &x);

            let ax = matmul_host(m, m, n, &a_h, &x_h);
            let xb = matmul_host(m, n, n, &x_h, &b_h);
            let lhs: Vec<f64> = ax.iter().zip(xb.iter()).map(|(u, v)| u + v).collect();
            let rel = fro_diff(&lhs, &c_h) / fro_norm(&c_h);
            assert!(rel < tol, "sylvester rel_err={rel:.3e} (tol={tol:.3e})");
        }

        // 2. Discrete Sylvester: A X B + X = C (10 x 8 with complex eigenvalues)
        {
            let (m, n) = (10, 8);
            let mut a_h = vec![0.0; m * m];
            let mut b_h = vec![0.0; n * n];
            let mut c_h = vec![0.0; m * n];
            for j in 0..m {
                for i in 0..m {
                    a_h[i + j * m] = 0.12 * lcg_next(&mut rng);
                }
                a_h[j + j * m] += 0.3;
            }
            for i in 0..m - 1 {
                a_h[i + (i + 1) * m] += 0.25;
                a_h[(i + 1) + i * m] -= 0.25;
            }
            for j in 0..n {
                for i in 0..n {
                    b_h[i + j * n] = 0.12 * lcg_next(&mut rng);
                }
                b_h[j + j * n] += 0.25;
            }
            for v in &mut c_h {
                *v = lcg_next(&mut rng);
            }

            let a = dense_from_f64::<R, F>(client, m, m, &a_h);
            let b = dense_from_f64::<R, F>(client, n, n, &b_h);
            let c = dense_from_f64::<R, F>(client, m, n, &c_h);
            let x = dsylvester(client, &a, &b, &c).unwrap();
            let x_h = dense_to_f64(client, &x);

            let ax = matmul_host(m, m, n, &a_h, &x_h);
            let axb = matmul_host(m, n, n, &ax, &b_h);
            let lhs: Vec<f64> = axb.iter().zip(x_h.iter()).map(|(u, v)| u + v).collect();
            let rel = fro_diff(&lhs, &c_h) / fro_norm(&c_h);
            assert!(rel < tol, "dsylvester rel_err={rel:.3e} (tol={tol:.3e})");
        }

        // 3. Continuous Lyapunov: A X + X A^T + Q = 0 (both symmetric and nonsymmetric Q)
        // 4. Hammarling Cholesky-factor Lyapunov: A (R^T R) + (R^T R) A^T + B B^T = 0
        {
            let (n, p) = (14, 5);
            let mut a_h = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    a_h[i + j * n] = 0.3 * lcg_next(&mut rng);
                }
                a_h[j + j * n] -= 4.0;
            }
            for i in 0..n - 1 {
                a_h[i + (i + 1) * n] += 1.0;
                a_h[(i + 1) + i * n] -= 1.0;
            }
            let mut b_h = vec![0.0; n * p];
            for v in &mut b_h {
                *v = lcg_next(&mut rng);
            }
            let bt_h = transpose_host(n, p, &b_h);
            let q_h = matmul_host(n, p, n, &b_h, &bt_h); // Q = B B^T (symmetric PSD, rank 5)

            let a = dense_from_f64::<R, F>(client, n, n, &a_h);
            let b = dense_from_f64::<R, F>(client, n, p, &b_h);
            let q = dense_from_f64::<R, F>(client, n, n, &q_h);

            let x = lyap(client, &a, &q).unwrap();
            let x_h = dense_to_f64(client, &x);
            assert!(sym_err_host(n, &x_h) < tol, "lyap symmetry violation");
            let at_h = transpose_host(n, n, &a_h);
            let ax = matmul_host(n, n, n, &a_h, &x_h);
            let xat = matmul_host(n, n, n, &x_h, &at_h);
            let res: Vec<f64> = (0..n * n).map(|i| ax[i] + xat[i] + q_h[i]).collect();
            let rel = fro_norm(&res) / fro_norm(&q_h);
            assert!(rel < tol, "lyap rel_err={rel:.3e} (tol={tol:.3e})");

            // Hammarling lyap_chol
            let r_fac = lyap_chol(client, &a, &b).unwrap();
            let r_h = dense_to_f64(client, &r_fac);
            // Verify upper triangular with non-negative diagonal.
            for c in 0..n {
                assert!(r_h[c + c * n] >= -1e-12, "lyap_chol negative diagonal");
                for row in (c + 1)..n {
                    assert!(
                        r_h[row + c * n].abs() <= 1e-12,
                        "lyap_chol strict lower entry nonzero: {}",
                        r_h[row + c * n]
                    );
                }
            }
            let rt_h = transpose_host(n, n, &r_h);
            let x_chol = matmul_host(n, n, n, &rt_h, &r_h);
            let diff_lyap = fro_diff(&x_chol, &x_h) / fro_norm(&x_h);
            assert!(
                diff_lyap < tol * 20.0,
                "lyap_chol vs lyap diff={diff_lyap:.3e}"
            );
            let ax_c = matmul_host(n, n, n, &a_h, &x_chol);
            let xat_c = matmul_host(n, n, n, &x_chol, &at_h);
            let res_c: Vec<f64> = (0..n * n).map(|i| ax_c[i] + xat_c[i] + q_h[i]).collect();
            let rel_c = fro_norm(&res_c) / fro_norm(&q_h);
            assert!(
                rel_c < tol * 20.0,
                "lyap_chol rel_err={rel_c:.3e} (tol={:.3e})",
                tol * 20.0
            );

            // Nonsymmetric Q test for lyap
            let mut q_ns = vec![0.0; n * n];
            for v in &mut q_ns {
                *v = lcg_next(&mut rng);
            }
            let q_ns_dev = dense_from_f64::<R, F>(client, n, n, &q_ns);
            let x_ns = lyap(client, &a, &q_ns_dev).unwrap();
            let x_ns_h = dense_to_f64(client, &x_ns);
            let ax_ns = matmul_host(n, n, n, &a_h, &x_ns_h);
            let xat_ns = matmul_host(n, n, n, &x_ns_h, &at_h);
            let res_ns: Vec<f64> = (0..n * n).map(|i| ax_ns[i] + xat_ns[i] + q_ns[i]).collect();
            let rel_ns = fro_norm(&res_ns) / fro_norm(&q_ns);
            assert!(rel_ns < tol, "lyap nonsym Q rel_err={rel_ns:.3e}");
        }

        // 5. Discrete (Stein) Lyapunov: A X A^T - X + Q = 0
        {
            let n = 14;
            let mut a_h = vec![0.0; n * n];
            let mut g_h = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    a_h[i + j * n] = 0.08 * lcg_next(&mut rng);
                    g_h[i + j * n] = lcg_next(&mut rng);
                }
                a_h[j + j * n] += 0.35;
            }
            for i in 0..n - 1 {
                a_h[i + (i + 1) * n] += 0.2;
                a_h[(i + 1) + i * n] -= 0.2;
            }
            let gt_h = transpose_host(n, n, &g_h);
            let q_h = matmul_host(n, n, n, &g_h, &gt_h);

            let a = dense_from_f64::<R, F>(client, n, n, &a_h);
            let q = dense_from_f64::<R, F>(client, n, n, &q_h);
            let x = dlyap(client, &a, &q).unwrap();
            let x_h = dense_to_f64(client, &x);
            assert!(sym_err_host(n, &x_h) < tol, "dlyap symmetry violation");

            let at_h = transpose_host(n, n, &a_h);
            let ax = matmul_host(n, n, n, &a_h, &x_h);
            let axat = matmul_host(n, n, n, &ax, &at_h);
            let res: Vec<f64> = (0..n * n).map(|i| axat[i] - x_h[i] + q_h[i]).collect();
            let rel = fro_norm(&res) / fro_norm(&q_h);
            assert!(rel < tol, "dlyap rel_err={rel:.3e} (tol={tol:.3e})");
        }
    }

    // ============================================================================
    // Pillar 2 Tests: Algebraic Riccati Equations (CARE & DARE)
    // ============================================================================

    fn check_pillar2_riccati<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-10 } else { 2e-4 };
        let mut rng = 0x1402_0002u64;

        // 1. CARE on an UNSTABLE open-loop system (n=12, m=4), verifying Schur vs SignFunction.
        {
            let (n, m) = (12, 4);
            let mut a_h = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    a_h[i + j * n] = 0.25 * lcg_next(&mut rng);
                }
                // Make several open-loop modes unstable (positive diagonal entries).
                a_h[j + j * n] += if j < 4 { 0.8 } else { -1.2 };
            }
            // Make (A, B) strongly stabilizable: identity-like coupling on unstable states + random.
            let mut b_h = vec![0.0; n * m];
            for j in 0..m {
                for i in 0..n {
                    b_h[i + j * n] = 0.3 * lcg_next(&mut rng);
                }
                b_h[j + j * n] += 2.0;
            }
            // Q = I + 0.2 * C^T C (SPD), R = 2 * I + 0.1 * D^T D (SPD)
            let mut q_h = vec![0.0; n * n];
            for i in 0..n {
                q_h[i + i * n] = 1.5;
            }
            let mut r_h = vec![0.0; m * m];
            for i in 0..m {
                r_h[i + i * m] = 2.0;
                if i + 1 < m {
                    r_h[i + (i + 1) * m] = 0.2;
                    r_h[(i + 1) + i * m] = 0.2;
                }
            }

            let a = dense_from_f64::<R, F>(client, n, n, &a_h);
            let b = dense_from_f64::<R, F>(client, n, m, &b_h);
            let q = dense_from_f64::<R, F>(client, n, n, &q_h);
            let r = dense_from_f64::<R, F>(client, m, m, &r_h);

            let cfg_schur = RiccatiConfig {
                care_method: CareMethod::Schur,
                ..Default::default()
            };
            let cfg_sign = RiccatiConfig {
                care_method: CareMethod::SignFunction,
                ..Default::default()
            };

            let res_schur = care(client, &a, &b, &q, &r, &cfg_schur).unwrap();
            let res_sign = care(client, &a, &b, &q, &r, &cfg_sign).unwrap();

            assert!(res_schur.converged, "care(Schur) did not converge");
            assert!(res_sign.converged, "care(SignFunction) did not converge");
            assert!(
                res_schur.residual_norm < tol,
                "care(Schur) res={:.3e}",
                res_schur.residual_norm
            );
            assert!(
                res_sign.residual_norm < tol,
                "care(SignFunction) res={:.3e}",
                res_sign.residual_norm
            );

            let x_schur_h = dense_to_f64(client, &res_schur.x);
            let x_sign_h = dense_to_f64(client, &res_sign.x);
            let k_schur_h = dense_to_f64(client, &res_schur.gain);
            let k_sign_h = dense_to_f64(client, &res_sign.gain);

            assert!(sym_err_host(n, &x_schur_h) < tol);
            assert!(sym_err_host(n, &x_sign_h) < tol);

            let diff_x = fro_diff(&x_schur_h, &x_sign_h) / fro_norm(&x_schur_h);
            let diff_k = fro_diff(&k_schur_h, &k_sign_h) / fro_norm(&k_schur_h);
            assert!(
                diff_x < tol * 10.0,
                "care Schur vs Sign X diff={diff_x:.3e}"
            );
            assert!(
                diff_k < tol * 10.0,
                "care Schur vs Sign K diff={diff_k:.3e}"
            );

            // Verify closed-loop A_cl = A - B * K is Hurwitz-stable (all Re(lambda) < 0)!
            let mut a_cl = a.clone_device(client);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(-1.0),
                &b,
                &res_sign.gain,
                F::from_f64(1.0),
                &mut a_cl,
            )
            .unwrap();
            let eig = geev(client, &a_cl, GeevJob::None, GeevJob::None).unwrap();
            let eigs_re = eig.eigenvalues_re.to_vec(client).unwrap();
            for re_f in eigs_re {
                let re = re_f.to_f64_val();
                assert!(
                    re < -1e-4,
                    "CARE closed-loop eigenvalue not Hurwitz-stable: Re(lambda)={re}"
                );
            }
        }

        // 2. DARE on an UNSTABLE discrete open-loop system (n=12, m=4) via GPU SDA.
        {
            let (n, m) = (12, 4);
            let mut a_h = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    a_h[i + j * n] = 0.1 * lcg_next(&mut rng);
                }
                // Several modes outside the unit circle (|lambda| > 1.2).
                a_h[j + j * n] += if j < 4 { 1.25 } else { 0.6 };
            }
            let mut b_h = vec![0.0; n * m];
            for j in 0..m {
                for i in 0..n {
                    b_h[i + j * n] = 0.25 * lcg_next(&mut rng);
                }
                b_h[j + j * n] += 1.5;
            }
            let mut q_h = vec![0.0; n * n];
            for i in 0..n {
                q_h[i + i * n] = 1.0;
            }
            let mut r_h = vec![0.0; m * m];
            for i in 0..m {
                r_h[i + i * m] = 1.5;
            }

            let a = dense_from_f64::<R, F>(client, n, n, &a_h);
            let b = dense_from_f64::<R, F>(client, n, m, &b_h);
            let q = dense_from_f64::<R, F>(client, n, n, &q_h);
            let r = dense_from_f64::<R, F>(client, m, m, &r_h);

            let res = dare(client, &a, &b, &q, &r, &RiccatiConfig::default()).unwrap();
            assert!(res.converged, "dare(SDA) did not converge");
            assert!(
                res.residual_norm < tol,
                "dare(SDA) res={:.3e} (tol={tol:.3e})",
                res.residual_norm
            );
            let x_h = dense_to_f64(client, &res.x);
            assert!(sym_err_host(n, &x_h) < tol);

            // Verify closed-loop A_cl = A - B * K is Schur-stable (all |lambda| < 1)!
            let mut a_cl = a.clone_device(client);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(-1.0),
                &b,
                &res.gain,
                F::from_f64(1.0),
                &mut a_cl,
            )
            .unwrap();
            let eig = geev(client, &a_cl, GeevJob::None, GeevJob::None).unwrap();
            let eigs_re = eig.eigenvalues_re.to_vec(client).unwrap();
            let eigs_im = eig.eigenvalues_im.to_vec(client).unwrap();
            for (re_f, im_f) in eigs_re.into_iter().zip(eigs_im.into_iter()) {
                let mag = re_f.to_f64_val().hypot(im_f.to_f64_val());
                assert!(
                    mag < 1.0 - 1e-4,
                    "DARE closed-loop eigenvalue not Schur-stable: |lambda|={mag}"
                );
            }
        }
    }

    // ============================================================================
    // Pillar 4 Tests: Large-Scale Sparse Low-Rank Lyapunov & Sylvester
    // ============================================================================

    fn check_pillar4_sparse_lyap<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-8 } else { 2e-3 };
        let mut rng = 0x1404_0004u64;

        // 1. SPD (-A): 2D 8x8 negative Dirichlet Laplacian (n=64), p=2 RHS columns.
        //    Compare EKSM (Cholesky) vs LRCF-ADI (Cholesky + auto Wachspress shifts).
        {
            let (gx, gy) = (8, 8);
            let n = gx * gy;
            let p = 2;
            let (a_csr, a_dense) = neg_laplacian_2d_csr::<R, F>(client, gx, gy, 0.0);
            let mut b_h = vec![0.0; n * p];
            for v in &mut b_h {
                *v = lcg_next(&mut rng);
            }
            let b_dev = dense_from_f64::<R, F>(client, n, p, &b_h);
            let bt_h = transpose_host(n, p, &b_h);
            let bbt_h = matmul_host(n, p, n, &b_h, &bt_h);
            let bbt_norm = fro_norm(&bbt_h);
            let at_dense = transpose_host(n, n, &a_dense);

            let eksm_cfg = EksmConfig {
                tol: if F::is_f64() { 1e-10 } else { 5e-4 },
                max_iters: 30,
                symmetric_negative_definite: true,
                ordering: Ordering::Amd,
                ..Default::default()
            };
            let eksm_res = lyap_low_rank_eksm(client, &a_csr, &b_dev, &eksm_cfg).unwrap();
            assert!(
                eksm_res.converged,
                "EKSM(Cholesky) did not converge (res={:.3e})",
                eksm_res.residual_norm
            );
            assert!(eksm_res.rank > 0 && eksm_res.rank < n);

            let z_eksm = dense_to_f64(client, &eksm_res.z);
            let zt_eksm = transpose_host(n, eksm_res.rank, &z_eksm);
            let x_eksm = matmul_host(n, eksm_res.rank, n, &z_eksm, &zt_eksm);
            let ax = matmul_host(n, n, n, &a_dense, &x_eksm);
            let xat = matmul_host(n, n, n, &x_eksm, &at_dense);
            let res_eksm: Vec<f64> = (0..n * n).map(|i| ax[i] + xat[i] + bbt_h[i]).collect();
            let true_rel_eksm = fro_norm(&res_eksm) / bbt_norm;
            assert!(
                true_rel_eksm < tol,
                "EKSM(Cholesky) true rel_err={true_rel_eksm:.3e} (reported={:.3e})",
                eksm_res.residual_norm
            );

            // LRCF-ADI (Cholesky + auto Wachspress shifts)
            let adi_cfg = LowRankAdiConfig {
                tol: if F::is_f64() { 1e-10 } else { 5e-4 },
                max_iters: 40,
                num_auto_shifts: 12,
                symmetric_negative_definite: true,
                ordering: Ordering::Amd,
                ..Default::default()
            };
            let adi_res = lyap_low_rank_adi(client, &a_csr, &b_dev, &adi_cfg).unwrap();
            assert!(
                adi_res.converged,
                "ADI(Cholesky) did not converge (res={:.3e})",
                adi_res.residual_norm
            );
            let z_adi = dense_to_f64(client, &adi_res.z);
            let zt_adi = transpose_host(n, adi_res.rank, &z_adi);
            let x_adi = matmul_host(n, adi_res.rank, n, &z_adi, &zt_adi);
            let ax_a = matmul_host(n, n, n, &a_dense, &x_adi);
            let xat_a = matmul_host(n, n, n, &x_adi, &at_dense);
            let res_adi: Vec<f64> = (0..n * n).map(|i| ax_a[i] + xat_a[i] + bbt_h[i]).collect();
            let true_rel_adi = fro_norm(&res_adi) / bbt_norm;
            assert!(
                true_rel_adi < tol,
                "ADI(Cholesky) true rel_err={true_rel_adi:.3e} (reported={:.3e})",
                adi_res.residual_norm
            );

            let agree = fro_diff(&x_eksm, &x_adi) / fro_norm(&x_eksm);
            assert!(agree < tol * 5.0, "EKSM vs ADI agreement={agree:.3e}");
        }

        // 2. Nonsymmetric convection-diffusion (SparseLu path for both EKSM and ADI).
        {
            let (gx, gy) = (7, 7);
            let n = gx * gy;
            let p = 2;
            let (a_csr, a_dense) = neg_laplacian_2d_csr::<R, F>(client, gx, gy, 0.25);
            let mut b_h = vec![0.0; n * p];
            for v in &mut b_h {
                *v = lcg_next(&mut rng);
            }
            let b_dev = dense_from_f64::<R, F>(client, n, p, &b_h);
            let bt_h = transpose_host(n, p, &b_h);
            let bbt_h = matmul_host(n, p, n, &b_h, &bt_h);
            let bbt_norm = fro_norm(&bbt_h);
            let at_dense = transpose_host(n, n, &a_dense);

            let eksm_cfg = EksmConfig {
                tol: if F::is_f64() { 1e-10 } else { 5e-4 },
                max_iters: 30,
                symmetric_negative_definite: false,
                ordering: Ordering::Amd,
                ..Default::default()
            };
            let eksm_res = lyap_low_rank_eksm(client, &a_csr, &b_dev, &eksm_cfg).unwrap();
            assert!(eksm_res.converged, "EKSM(LU) did not converge");
            let z_e = dense_to_f64(client, &eksm_res.z);
            let zt_e = transpose_host(n, eksm_res.rank, &z_e);
            let x_e = matmul_host(n, eksm_res.rank, n, &z_e, &zt_e);
            let ax = matmul_host(n, n, n, &a_dense, &x_e);
            let xat = matmul_host(n, n, n, &x_e, &at_dense);
            let res_e: Vec<f64> = (0..n * n).map(|i| ax[i] + xat[i] + bbt_h[i]).collect();
            let true_rel = fro_norm(&res_e) / bbt_norm;
            assert!(true_rel < tol, "EKSM(LU) true rel_err={true_rel:.3e}");

            let adi_cfg = LowRankAdiConfig {
                tol: if F::is_f64() { 1e-10 } else { 5e-4 },
                max_iters: 45,
                num_auto_shifts: 12,
                symmetric_negative_definite: false,
                ordering: Ordering::Amd,
                ..Default::default()
            };
            let adi_res = lyap_low_rank_adi(client, &a_csr, &b_dev, &adi_cfg).unwrap();
            assert!(adi_res.converged, "ADI(LU) did not converge");
            let z_a = dense_to_f64(client, &adi_res.z);
            let zt_a = transpose_host(n, adi_res.rank, &z_a);
            let x_a = matmul_host(n, adi_res.rank, n, &z_a, &zt_a);
            let agree = fro_diff(&x_e, &x_a) / fro_norm(&x_e);
            assert!(
                agree < tol * 10.0,
                "nonsym EKSM vs ADI agreement={agree:.3e}"
            );
        }

        // 3. Coupled Sparse Low-Rank Sylvester EKSM: A X + X B + E F^T = 0 (n_A=49, n_B=36, p=2).
        {
            let (na, nb, p) = (49, 36, 2);
            let (a_csr, a_dense) = neg_laplacian_2d_csr::<R, F>(client, 7, 7, 0.2);
            let (b_csr, b_dense) = neg_laplacian_2d_csr::<R, F>(client, 6, 6, -0.15);
            let mut e_h = vec![0.0; na * p];
            let mut f_h = vec![0.0; nb * p];
            for v in &mut e_h {
                *v = lcg_next(&mut rng);
            }
            for v in &mut f_h {
                *v = lcg_next(&mut rng);
            }
            let e_dev = dense_from_f64::<R, F>(client, na, p, &e_h);
            let f_dev = dense_from_f64::<R, F>(client, nb, p, &f_h);
            let ft_h = transpose_host(nb, p, &f_h);
            let eft_h = matmul_host(na, p, nb, &e_h, &ft_h);
            let eft_norm = fro_norm(&eft_h);

            let cfg = EksmConfig {
                tol: if F::is_f64() { 1e-10 } else { 5e-4 },
                max_iters: 30,
                symmetric_negative_definite: false,
                ordering: Ordering::Amd,
                ..Default::default()
            };
            let res =
                sylvester_low_rank_eksm(client, &a_csr, &b_csr, &e_dev, &f_dev, &cfg).unwrap();
            assert!(
                res.converged,
                "sylvester_low_rank_eksm did not converge (res={:.3e})",
                res.residual_norm
            );
            let r = res.rank;
            assert!(r > 0 && r < na.min(nb));

            let za = dense_to_f64(client, &res.z_a);
            let ym = dense_to_f64(client, &res.y);
            let zb = dense_to_f64(client, &res.z_b);
            let zbt = transpose_host(nb, r, &zb);
            let zay = matmul_host(na, r, r, &za, &ym);
            let x_rec = matmul_host(na, r, nb, &zay, &zbt);

            let ax = matmul_host(na, na, nb, &a_dense, &x_rec);
            let xb = matmul_host(na, nb, nb, &x_rec, &b_dense);
            let resid: Vec<f64> = (0..na * nb).map(|i| ax[i] + xb[i] + eft_h[i]).collect();
            let true_rel = fro_norm(&resid) / eft_norm;
            assert!(
                true_rel < tol,
                "sylvester_low_rank_eksm true rel_err={true_rel:.3e} (reported={:.3e})",
                res.residual_norm
            );
        }
    }

    pub fn check_mat_eq<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar1_mat_eq::<R, F>(client);
    }
    pub fn check_riccati<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar2_riccati::<R, F>(client);
    }
    pub fn check_sparse_lyap<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar4_sparse_lyap::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn dense_matrix_equations() {
                let client = $get_client;
                suite::check_mat_eq::<$runtime, $float>(&client);
            }

            #[test]
            fn algebraic_riccati() {
                let client = $get_client;
                suite::check_riccati::<$runtime, $float>(&client);
            }

            #[test]
            fn sparse_low_rank_lyap_sylvester() {
                let client = $get_client;
                suite::check_sparse_lyap::<$runtime, $float>(&client);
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
