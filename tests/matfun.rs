//! Integration tests for dense and sparse matrix functions (`matfun`: `expm`, `zexpm`, `sqrtm`,
//! `zsqrtm`, `polar`, `expmv`, `expmv_symmetric`, `zexpmv`, `logm`, `zlogm`, `powm`, `zpowm`, and
//! `expm_frechet`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod expm_sqrtm_polar_suite {
    use cubecl::prelude::*;
    use libresparse::{
        Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, CsrMatrix, CsrMatrix64,
        CsrTriangularAnalysis64, DenseMatrix, DeviceVec, Diag, ExpmvConfig, LdltConfig, Ordering,
        PolarConfig, SparseCholesky64, SparseLdlt64, SparseLu64, SparseLuConfig, SparseQr64,
        SqrtmConfig, Transpose, Uplo, csr_geam_i64, csr_spgemm_i64, csr_spmm_i64, csr_spmv_op_i64,
        csr_sptrsv_i64, csr_transpose_i64, expm, expmv, expmv_symmetric, gemm, polar, sqrtm, zexpm,
        zexpmv, zgemm, zsqrtm,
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

    fn mat_fro_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    fn mat_fro_norm(a: &[f64]) -> f64 {
        a.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Build a 2D 5-point Dirichlet Laplacian of size `gx * gy` in i64 CSR.
    fn laplacian_2d_i64<F: TestFloat>(gx: usize, gy: usize) -> (usize, Vec<i64>, Vec<i64>, Vec<F>) {
        let n = gx * gy;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(5 * n);
        let mut values = Vec::with_capacity(5 * n);
        row_ptr.push(0i64);
        for y in 0..gy {
            for x in 0..gx {
                let i = y * gx + x;
                if y > 0 {
                    col_idx.push((i - gx) as i64);
                    values.push(F::from_f64(-1.0));
                }
                if x > 0 {
                    col_idx.push((i - 1) as i64);
                    values.push(F::from_f64(-1.0));
                }
                col_idx.push(i as i64);
                values.push(F::from_f64(4.0));
                if x + 1 < gx {
                    col_idx.push((i + 1) as i64);
                    values.push(F::from_f64(-1.0));
                }
                if y + 1 < gy {
                    col_idx.push((i + gx) as i64);
                    values.push(F::from_f64(-1.0));
                }
                row_ptr.push(col_idx.len() as i64);
            }
        }
        (n, row_ptr, col_idx, values)
    }

    // ============================================================================
    // Pillar 1: Matrix Functions & Sparse Krylov Exponential Actions
    // ============================================================================

    fn check_expm_and_zexpm<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-10 } else { 2e-4 };

        // 1. Real expm: 2x2 rotation exp(theta * [0, -1; 1, 0]) = [cos t, -sin t; sin t, cos t]
        let theta = 1.25_f64;
        let rot_col: Vec<F> = vec![
            F::from_f64(0.0),
            F::from_f64(theta),
            F::from_f64(-theta),
            F::from_f64(0.0),
        ];
        let a_rot = DenseMatrix::<R, F>::from_col_major(client, 2, 2, &rot_col).unwrap();
        let e_rot = expm(client, &a_rot)
            .unwrap()
            .to_col_major_vec(client)
            .unwrap();
        let expected = [theta.cos(), theta.sin(), -theta.sin(), theta.cos()];
        for i in 0..4 {
            let err = (e_rot[i].to_f64_val() - expected[i]).abs();
            assert!(err < tol, "expm rotation err[{i}] = {err}");
        }

        // 2. Real expm: exp(A) * exp(-A) = I on non-normal 24x24 with large norm (triggers squaring)
        let n = 24;
        let mut seed = 0x1357_9BDFu64;
        let mut a_data = vec![F::from_f64(0.0); n * n];
        let mut neg_a_data = vec![F::from_f64(0.0); n * n];
        for j in 0..n {
            for i in 0..n {
                let v = if i == j {
                    -0.25 + 0.1 * lcg_next(&mut seed)
                } else if i < j {
                    0.6 * lcg_next(&mut seed)
                } else {
                    0.15 * lcg_next(&mut seed)
                };
                a_data[j * n + i] = F::from_f64(v);
                neg_a_data[j * n + i] = F::from_f64(-v);
            }
        }
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_data).unwrap();
        let neg_a = DenseMatrix::<R, F>::from_col_major(client, n, n, &neg_a_data).unwrap();
        let ea = expm(client, &a).unwrap();
        let ema = expm(client, &neg_a).unwrap();
        let mut prod = DenseMatrix::<R, F>::zeros(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::from_f64(1.0),
            &ea,
            &ema,
            F::from_f64(0.0),
            &mut prod,
        )
        .unwrap();
        let prod_h: Vec<f64> = prod
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let mut eye = vec![0.0; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        let rel_err = mat_fro_diff(&prod_h, &eye) / (n as f64).sqrt();
        let inv_tol = if F::is_f64() { 1e-9 } else { 5e-3 };
        assert!(rel_err < inv_tol, "expm(A)*expm(-A) rel err = {rel_err}");

        // 3. Complex zexpm: skew-Hermitian A = -i * H => U = exp(-i H) must be unitary (U^H U = I)
        let m = 16;
        let mut h_re = vec![F::from_f64(0.0); m * m];
        let mut h_im = vec![F::from_f64(0.0); m * m];
        for j in 0..m {
            for i in 0..=j {
                let r = 0.4 * lcg_next(&mut seed);
                let im = if i == j {
                    0.0
                } else {
                    0.3 * lcg_next(&mut seed)
                };
                // -i * (r + i*im) = im - i*r; Hermitian H => H[j,i] = conj(H[i,j])
                h_re[j * m + i] = F::from_f64(im);
                h_im[j * m + i] = F::from_f64(-r);
                if i != j {
                    // -i * (r - i*im) = -im - i*r
                    h_re[i * m + j] = F::from_f64(-im);
                    h_im[i * m + j] = F::from_f64(-r);
                }
            }
        }
        let skew_h =
            ComplexDenseMatrix::<R, F>::from_real_imag_col_major(client, m, m, &h_re, &h_im)
                .unwrap();
        let u = zexpm(client, &skew_h).unwrap();
        let mut uh_u = ComplexDenseMatrix::<R, F>::zeros(client, m, m);
        zgemm(
            client,
            libresparse::ComplexOp::ConjTrans,
            libresparse::ComplexOp::NoTrans,
            Complex::new(F::from_f64(1.0), F::from_f64(0.0)),
            &u,
            &u,
            Complex::new(F::from_f64(0.0), F::from_f64(0.0)),
            &mut uh_u,
        )
        .unwrap();
        let uh_u_h = uh_u.to_col_major(client).unwrap();
        let mut max_err = 0.0_f64;
        for j in 0..m {
            for i in 0..m {
                let target_re = if i == j { 1.0 } else { 0.0 };
                let z = uh_u_h[j * m + i];
                let d =
                    ((z.re.to_f64_val() - target_re).powi(2) + z.im.to_f64_val().powi(2)).sqrt();
                max_err = max_err.max(d);
            }
        }
        let z_tol = if F::is_f64() { 1e-10 } else { 2e-3 };
        assert!(max_err < z_tol, "zexpm unitarity error = {max_err}");
    }

    fn check_sqrtm_and_polar<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let n = 20;
        let mut seed = 0xCAFE_BABEu64;
        let mut a_host = vec![0.0_f64; n * n];
        for j in 0..n {
            for i in 0..n {
                a_host[j * n + i] = if i == j {
                    5.0 + 2.0 * (i as f64) / (n as f64)
                } else {
                    0.12 * lcg_next(&mut seed)
                };
            }
        }
        let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_f).unwrap();

        // 1. Real sqrtm (non-symmetric, eigenvalues in right half-plane)
        let scfg = SqrtmConfig {
            max_iters: 40,
            tol: if F::is_f64() { 1e-12 } else { 1e-5 },
            determinantal_scaling: true,
        };
        let sres = sqrtm(client, &a, &scfg).unwrap();
        let s_tol = if F::is_f64() { 1e-10 } else { 5e-4 };
        assert!(sres.converged, "sqrtm did not converge");
        assert!(
            sres.relative_residual < s_tol,
            "sqrtm residual = {}",
            sres.relative_residual
        );

        // Check S * Z = I
        let mut sz = DenseMatrix::<R, F>::zeros(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::from_f64(1.0),
            &sres.sqrt,
            &sres.inv_sqrt,
            F::from_f64(0.0),
            &mut sz,
        )
        .unwrap();
        let sz_h: Vec<f64> = sz
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let mut eye = vec![0.0; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        let sz_err = mat_fro_diff(&sz_h, &eye) / (n as f64).sqrt();
        assert!(
            sz_err < s_tol,
            "sqrtm S*Z - I err = {sz_err} (iters={}, rel_res={}, sz[0,0]={}, sz[1,0]={}, sz[0,1]={})",
            sres.iterations,
            sres.relative_residual,
            sz_h[0],
            sz_h[1],
            sz_h[n]
        );

        // 2. Complex zsqrtm on diagonally dominant complex matrix
        let m = 12;
        let mut cre = vec![F::from_f64(0.0); m * m];
        let mut cim = vec![F::from_f64(0.0); m * m];
        for j in 0..m {
            for i in 0..m {
                if i == j {
                    cre[j * m + i] = F::from_f64(4.0 + 0.5 * i as f64);
                    cim[j * m + i] = F::from_f64(0.3 * lcg_next(&mut seed));
                } else {
                    cre[j * m + i] = F::from_f64(0.1 * lcg_next(&mut seed));
                    cim[j * m + i] = F::from_f64(0.1 * lcg_next(&mut seed));
                }
            }
        }
        let ca =
            ComplexDenseMatrix::<R, F>::from_real_imag_col_major(client, m, m, &cre, &cim).unwrap();
        let zsres = zsqrtm(client, &ca, &scfg).unwrap();
        assert!(zsres.converged, "zsqrtm did not converge");
        assert!(
            zsres.relative_residual < s_tol,
            "zsqrtm residual = {}",
            zsres.relative_residual
        );

        // 3. Polar decomposition A = U H (tall rectangular 32 x 16, moderately ill-conditioned)
        let pm = 32;
        let pn = 16;
        let mut p_data = vec![F::from_f64(0.0); pm * pn];
        for j in 0..pn {
            // Vary column scales across 3 orders of magnitude to exercise QDWH QR + Cholesky branches
            let col_scale = 10.0_f64.powf(-(j as f64) * 2.0 / (pn as f64));
            for i in 0..pm {
                let v = if i == j {
                    1.5
                } else {
                    0.25 * lcg_next(&mut seed)
                };
                p_data[j * pm + i] = F::from_f64(v * col_scale);
            }
        }
        let pa = DenseMatrix::<R, F>::from_col_major(client, pm, pn, &p_data).unwrap();
        let pcfg = PolarConfig {
            max_iters: 12,
            tol: if F::is_f64() { 1e-12 } else { 1e-5 },
            initial_lower_bound: 0.0,
        };
        let pres = polar(client, &pa, &pcfg).unwrap();
        let p_tol = if F::is_f64() { 1e-10 } else { 1e-3 };
        assert!(pres.converged, "polar did not converge");
        assert!(
            pres.orthogonality_error < p_tol,
            "polar orth err = {}",
            pres.orthogonality_error
        );
        assert!(
            pres.reconstruction_error < p_tol,
            "polar recon err = {}",
            pres.reconstruction_error
        );
        // Verify H is symmetric
        let h_h = pres.h.to_col_major_vec(client).unwrap();
        for j in 0..pn {
            for i in 0..pn {
                let asym = (h_h[j * pn + i].to_f64_val() - h_h[i * pn + j].to_f64_val()).abs();
                assert!(asym < p_tol, "polar H asymmetry at ({i},{j}) = {asym}");
            }
        }
    }

    fn check_expmv_and_zexpmv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        // 1. Symmetric 2D Laplacian 6x6 (n = 36): compare expmv & expmv_symmetric vs dense expm!
        let (n, rp64, ci64, vals) = laplacian_2d_i64::<F>(6, 6);
        let rp32: Vec<i32> = rp64.iter().map(|&x| x as i32).collect();
        let ci32: Vec<i32> = ci64.iter().map(|&x| x as i32).collect();
        let csr32 = CsrMatrix::<R, F>::from_host(client, n, n, &rp32, &ci32, &vals).unwrap();
        let csr64 = CsrMatrix64::<R, F>::from_host(client, n, n, &rp64, &ci64, &vals).unwrap();

        let t = -0.35_f64;
        let mut dense_ta = vec![F::from_f64(0.0); n * n];
        for r in 0..n {
            for p in (rp32[r] as usize)..(rp32[r + 1] as usize) {
                let c = ci32[p] as usize;
                dense_ta[c * n + r] = F::from_f64(t * vals[p].to_f64_val());
            }
        }
        let d_ta = DenseMatrix::<R, F>::from_col_major(client, n, n, &dense_ta).unwrap();
        let exp_ta = expm(client, &d_ta).unwrap();

        let v_host: Vec<F> = (0..n)
            .map(|i| F::from_f64(((i as f64) * 0.37).sin()))
            .collect();
        let v = DeviceVec::<R, F>::from_slice(client, &v_host);

        // Reference w_ref = exp(t A) * v
        let mut w_ref_vec = DeviceVec::<R, F>::zeros(client, n);
        libresparse::gemv(
            client,
            Transpose::NoTrans,
            F::from_f64(1.0),
            &exp_ta,
            &v,
            F::from_f64(0.0),
            &mut w_ref_vec,
        )
        .unwrap();
        let w_ref: Vec<f64> = w_ref_vec
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let ref_norm = mat_fro_norm(&w_ref);

        let cfg = ExpmvConfig {
            krylov_dim: 16,
            tol: if F::is_f64() { 1e-11 } else { 1e-5 },
            max_substeps: 200,
            norm_hint: 0.0,
        };
        let tol = if F::is_f64() { 1e-9 } else { 5e-4 };

        // General Arnoldi expmv on CsrMatrix
        let res_arn = expmv(client, &csr32, t, &v, &cfg).unwrap();
        assert!(res_arn.converged, "expmv (Arnoldi) did not converge");
        let w_arn: Vec<f64> = res_arn
            .w
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let err_arn = mat_fro_diff(&w_arn, &w_ref) / ref_norm;
        assert!(err_arn < tol, "expmv (Arnoldi) rel err = {err_arn}");

        // Symmetric Lanczos expmv_symmetric directly on CsrMatrix64!
        let res_lan = expmv_symmetric(client, &csr64, t, &v, &cfg).unwrap();
        assert!(
            res_lan.converged,
            "expmv_symmetric (CsrMatrix64) did not converge"
        );
        let w_lan: Vec<f64> = res_lan
            .w
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let err_lan = mat_fro_diff(&w_lan, &w_ref) / ref_norm;
        assert!(
            err_lan < tol,
            "expmv_symmetric (CsrMatrix64) rel err = {err_lan}"
        );

        // 2. Complex zexpmv: Schrödinger time evolution w = exp(-i * dt * H) * psi
        // H = real symmetric Laplacian (Hermitian) => ||w||_2 must equal ||psi||_2!
        let im_zeros = vec![F::from_f64(0.0); vals.len()];
        let h_csr = ComplexCsrMatrix::<R, F>::from_csr_real_imag(
            client, n, n, &rp32, &ci32, &vals, &im_zeros,
        )
        .unwrap();
        let psi_re: Vec<F> = (0..n)
            .map(|i| F::from_f64(((i as f64) * 0.23).cos()))
            .collect();
        let psi_im: Vec<F> = (0..n)
            .map(|i| F::from_f64(((i as f64) * 0.41).sin()))
            .collect();
        let psi = ComplexDeviceVec::<R, F>::from_real_imag(client, &psi_re, &psi_im).unwrap();
        let psi_norm: f64 = psi_re
            .iter()
            .zip(psi_im.iter())
            .map(|(r, im)| r.to_f64_val().powi(2) + im.to_f64_val().powi(2))
            .sum::<f64>()
            .sqrt();

        let zres = zexpmv(client, &h_csr, Complex::new(0.0, -0.5), &psi, &cfg).unwrap();
        assert!(zres.converged, "zexpmv did not converge");
        let (wre, wim) = zres.w.to_real_imag(client).unwrap();
        let w_norm: f64 = wre
            .iter()
            .zip(wim.iter())
            .map(|(r, im)| r.to_f64_val().powi(2) + im.to_f64_val().powi(2))
            .sum::<f64>()
            .sqrt();
        let norm_err = (w_norm - psi_norm).abs() / psi_norm;
        assert!(
            norm_err < tol,
            "zexpmv unitary norm conservation err = {norm_err}"
        );
    }

    pub fn check_expm<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_expm_and_zexpm::<R, F>(client);
    }
    pub fn check_sqrtm_polar<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_sqrtm_and_polar::<R, F>(client);
    }
    pub fn check_expmv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_expmv_and_zexpmv::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod logm_powm_frechet_suite {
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
    // Pillar 3 Tests: logm, zlogm, powm, zpowm, expm_frechet
    // ============================================================================

    fn check_pillar3_matfun_ext<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };
        let mut rng = 0x1403_0003u64;

        // 1. Real logm: exp(log(A)) = A for nonsymmetric right-half-plane A (n=12).
        {
            let n = 12;
            let mut a_h = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    a_h[i + j * n] = 0.25 * lcg_next(&mut rng);
                }
                a_h[j + j * n] += 3.5;
            }
            for i in 0..n - 1 {
                a_h[i + (i + 1) * n] += 0.7;
                a_h[(i + 1) + i * n] -= 0.7;
            }
            let a = dense_from_f64::<R, F>(client, n, n, &a_h);
            let lr = logm(client, &a, &LogmConfig::default()).unwrap();
            let rec = expm(client, &lr.log).unwrap();
            let rec_h = dense_to_f64(client, &rec);
            let rel = fro_diff(&rec_h, &a_h) / fro_norm(&a_h);
            assert!(rel < tol, "logm roundtrip exp(log(A)) rel_err={rel:.3e}");

            // 2. Real powm: p = 0, 3, -2, 0.5, -0.5, 1/3, 2.7
            let pcfg = PowmConfig::default();

            // p = 1/3 => (A^{1/3})^3 == A
            let p_third = powm(client, &a, 1.0 / 3.0, &pcfg).unwrap();
            let mut sq = DenseMatrix::<R, F>::zeros(client, n, n);
            let mut cube = DenseMatrix::<R, F>::zeros(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &p_third.power,
                &p_third.power,
                F::from_f64(0.0),
                &mut sq,
            )
            .unwrap();
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &sq,
                &p_third.power,
                F::from_f64(0.0),
                &mut cube,
            )
            .unwrap();
            let cube_h = dense_to_f64(client, &cube);
            let rel_third = fro_diff(&cube_h, &a_h) / fro_norm(&a_h);
            assert!(rel_third < tol * 5.0, "powm(1/3)^3 rel_err={rel_third:.3e}");

            // p = 2.7 and p = -0.7 => A^{2.7} * A^{-0.7} == A^2
            let p_27 = powm(client, &a, 2.7, &pcfg).unwrap();
            let p_m07 = powm(client, &a, -0.7, &pcfg).unwrap();
            let p_2 = powm(client, &a, 2.0, &pcfg).unwrap();
            let mut prod = DenseMatrix::<R, F>::zeros(client, n, n);
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &p_27.power,
                &p_m07.power,
                F::from_f64(0.0),
                &mut prod,
            )
            .unwrap();
            let prod_h = dense_to_f64(client, &prod);
            let p2_h = dense_to_f64(client, &p_2.power);
            let rel_27 = fro_diff(&prod_h, &p2_h) / fro_norm(&p2_h);
            assert!(
                rel_27 < tol * 20.0,
                "powm(2.7)*powm(-0.7) vs powm(2) rel_err={rel_27:.3e}"
            );

            // p = -2 => A^{-2} * A^2 == I
            let p_m2 = powm(client, &a, -2.0, &pcfg).unwrap();
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &p_m2.power,
                &p_2.power,
                F::from_f64(0.0),
                &mut prod,
            )
            .unwrap();
            let mut eye_h = vec![0.0; n * n];
            for i in 0..n {
                eye_h[i + i * n] = 1.0;
            }
            let prod_h = dense_to_f64(client, &prod);
            let rel_m2 = fro_diff(&prod_h, &eye_h) / (n as f64).sqrt();
            assert!(rel_m2 < tol * 20.0, "powm(-2)*powm(2) rel_err={rel_m2:.3e}");

            // p = 0.5 and p = -0.5 => A^{0.5} * A^{-0.5} == I
            let p_half = powm(client, &a, 0.5, &pcfg).unwrap();
            let p_mhalf = powm(client, &a, -0.5, &pcfg).unwrap();
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &p_half.power,
                &p_mhalf.power,
                F::from_f64(0.0),
                &mut prod,
            )
            .unwrap();
            let prod_h = dense_to_f64(client, &prod);
            let rel_half = fro_diff(&prod_h, &eye_h) / (n as f64).sqrt();
            assert!(
                rel_half < tol * 5.0,
                "powm(0.5)*powm(-0.5) rel_err={rel_half:.3e}"
            );
        }

        // 3. Complex zlogm & zpowm (n=8)
        {
            let n = 8;
            let mut a_c = Vec::with_capacity(n * n);
            for j in 0..n {
                for i in 0..n {
                    let re = 0.2 * lcg_next(&mut rng) + if i == j { 3.0 } else { 0.0 };
                    let im = 0.2 * lcg_next(&mut rng) + if i == j { 0.5 } else { 0.0 };
                    a_c.push(Complex::new(F::from_f64(re), F::from_f64(im)));
                }
            }
            let a_dev = ComplexDenseMatrix::from_col_major(client, n, n, &a_c).unwrap();
            let zlr = zlogm(client, &a_dev, &LogmConfig::default()).unwrap();
            let zrec = zexpm(client, &zlr.log).unwrap();
            let zrec_h = zrec.to_col_major(client).unwrap();
            let mut err2 = 0.0_f64;
            let mut norm2 = 0.0_f64;
            for (u, v) in zrec_h.iter().zip(a_c.iter()) {
                let dr = u.re.to_f64_val() - v.re.to_f64_val();
                let di = u.im.to_f64_val() - v.im.to_f64_val();
                err2 += dr * dr + di * di;
                norm2 += v.re.to_f64_val().powi(2) + v.im.to_f64_val().powi(2);
            }
            let rel = (err2 / norm2).sqrt();
            assert!(rel < tol, "zlogm roundtrip rel_err={rel:.3e}");

            // zpowm(1/3)^3 == A
            let zp = zpowm(client, &a_dev, 1.0 / 3.0, &PowmConfig::default()).unwrap();
            let mut zsq = ComplexDenseMatrix::<R, F>::zeros(client, n, n);
            let mut zcube = ComplexDenseMatrix::<R, F>::zeros(client, n, n);
            zgemm(
                client,
                libresparse::ComplexOp::NoTrans,
                libresparse::ComplexOp::NoTrans,
                Complex::one(),
                &zp.power,
                &zp.power,
                Complex::zero(),
                &mut zsq,
            )
            .unwrap();
            zgemm(
                client,
                libresparse::ComplexOp::NoTrans,
                libresparse::ComplexOp::NoTrans,
                Complex::one(),
                &zsq,
                &zp.power,
                Complex::zero(),
                &mut zcube,
            )
            .unwrap();
            let zcube_h = zcube.to_col_major(client).unwrap();
            let mut err2 = 0.0_f64;
            for (u, v) in zcube_h.iter().zip(a_c.iter()) {
                let dr = u.re.to_f64_val() - v.re.to_f64_val();
                let di = u.im.to_f64_val() - v.im.to_f64_val();
                err2 += dr * dr + di * di;
            }
            let rel_zp = (err2 / norm2).sqrt();
            assert!(rel_zp < tol * 5.0, "zpowm(1/3)^3 rel_err={rel_zp:.3e}");
        }

        // 4. expm_frechet verified against exact 2n x 2n block-triangular exponential identity
        //    exp([A, E; 0, A]) = [exp(A), L_exp(A, E); 0, exp(A)] across multiple norm regimes.
        for &scale in &[0.15_f64, 1.8_f64, 7.5_f64] {
            let n = 10;
            let mut a_h = vec![0.0; n * n];
            let mut e_h = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    a_h[i + j * n] = (scale / (n as f64).sqrt()) * lcg_next(&mut rng);
                    e_h[i + j * n] = 0.5 * lcg_next(&mut rng);
                }
            }
            let a = dense_from_f64::<R, F>(client, n, n, &a_h);
            let e = dense_from_f64::<R, F>(client, n, n, &e_h);
            let res = expm_frechet(client, &a, &e).unwrap();

            // Build 2n x 2n block-triangular M = [A, E; 0, A]
            let n2 = 2 * n;
            let mut m_h = vec![0.0; n2 * n2];
            for c in 0..n {
                for r in 0..n {
                    m_h[r + c * n2] = a_h[r + c * n];
                    m_h[r + (c + n) * n2] = e_h[r + c * n];
                    m_h[(r + n) + (c + n) * n2] = a_h[r + c * n];
                }
            }
            let m_dev = dense_from_f64::<R, F>(client, n2, n2, &m_h);
            let exp_m = expm(client, &m_dev).unwrap();
            let exp_m_h = dense_to_f64(client, &exp_m);

            let mut ref_exp = vec![0.0; n * n];
            let mut ref_frechet = vec![0.0; n * n];
            for c in 0..n {
                for r in 0..n {
                    ref_exp[r + c * n] = exp_m_h[r + c * n2];
                    ref_frechet[r + c * n] = exp_m_h[r + (c + n) * n2];
                }
            }

            let got_exp = dense_to_f64(client, &res.expm);
            let got_frechet = dense_to_f64(client, &res.frechet);
            let rel_e = fro_diff(&got_exp, &ref_exp) / fro_norm(&ref_exp);
            let rel_l = fro_diff(&got_frechet, &ref_frechet) / fro_norm(&ref_frechet);
            assert!(
                rel_e < tol * 5.0,
                "expm_frechet(scale={scale}) expm rel_err={rel_e:.3e}"
            );
            assert!(
                rel_l < tol * 10.0,
                "expm_frechet(scale={scale}) frechet rel_err={rel_l:.3e}"
            );
        }
    }

    pub fn check_logm_powm_frechet<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar3_matfun_ext::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn expm_and_zexpm() {
                let client = $get_client;
                expm_sqrtm_polar_suite::check_expm::<$runtime, $float>(&client);
            }

            #[test]
            fn sqrtm_and_polar() {
                let client = $get_client;
                expm_sqrtm_polar_suite::check_sqrtm_polar::<$runtime, $float>(&client);
            }

            #[test]
            fn expmv_and_zexpmv() {
                let client = $get_client;
                expm_sqrtm_polar_suite::check_expmv::<$runtime, $float>(&client);
            }

            #[test]
            fn logm_powm_and_expm_frechet() {
                let client = $get_client;
                logm_powm_frechet_suite::check_logm_powm_frechet::<$runtime, $float>(&client);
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
