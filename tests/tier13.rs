//! Comprehensive Tier 13 integration tests for `libresparse`:
//! - Pillar 1: Matrix Functions & Sparse Krylov Exponential Actions
//!   (`expm`, `zexpm`, `sqrtm`, `zsqrtm`, `polar`, `expmv`, `expmv_symmetric`, `zexpmv`)
//! - Pillar 2: Full 64-Bit Index (`i64`) Sparse Pipeline & Direct Solvers
//!   (`CsrMatrix64`, `csr_spmv_op_i64`, `csr_spmm_i64`, `csr_transpose_i64`, `csr_geam_i64`,
//!   `csr_spgemm_i64`, `CsrTriangularAnalysis64` + `csr_sptrsv_i64`, `SparseCholesky64`,
//!   `SparseLdlt64`, `SparseLu64`, `SparseQr64`)
//! - Pillar 3: Zero-Copy External GPU Buffer Export & D2D Interop
//!   (CUDA `CUdeviceptr` views & `cuMemcpyDtoD_v2`, WGPU `wgpu::Buffer` views & shared `WgpuSetup`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, CsrMatrix, CsrMatrix64,
    CsrTriangularAnalysis64, DenseMatrix, DeviceVec, Diag, ExpmvConfig, LdltConfig, Ordering,
    PolarConfig, SparseCholesky64, SparseLdlt64, SparseLu64, SparseLuConfig, SparseQr64,
    SqrtmConfig, Transpose, Uplo, csr_geam_i64, csr_spgemm_i64, csr_spmm_i64, csr_spmv_op_i64,
    csr_sptrsv_i64, csr_transpose_i64, expm, expmv, expmv_symmetric, gemm, polar, sqrtm, zexpm,
    zexpmv, zgemm, zsqrtm,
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
            let im = if i == j { 0.0 } else { 0.3 * lcg_next(&mut seed) };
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
        ComplexDenseMatrix::<R, F>::from_real_imag_col_major(client, m, m, &h_re, &h_im).unwrap();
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
            let d = ((z.re.to_f64_val() - target_re).powi(2) + z.im.to_f64_val().powi(2)).sqrt();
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
            let v = if i == j { 1.5 } else { 0.25 * lcg_next(&mut seed) };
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
    let h_csr =
        ComplexCsrMatrix::<R, F>::from_csr_real_imag(client, n, n, &rp32, &ci32, &vals, &im_zeros)
            .unwrap();
    let psi_re: Vec<F> = (0..n).map(|i| F::from_f64(((i as f64) * 0.23).cos())).collect();
    let psi_im: Vec<F> = (0..n).map(|i| F::from_f64(((i as f64) * 0.41).sin())).collect();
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
    assert!(norm_err < tol, "zexpmv unitary norm conservation err = {norm_err}");
}

// ============================================================================
// Pillar 2: Full 64-Bit Index (`i64`) Sparse Pipeline & Direct Solvers
// ============================================================================

fn check_csr64_algebra_and_sptrsv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    // 1. Construct via from_coo_i64 with unsorted + duplicate entries
    let rows = vec![0i64, 2, 0, 1, 2, 0, 1, 3, 3, 2];
    let cols = vec![0i64, 2, 1, 1, 1, 0, 2, 3, 0, 3];
    let vals: Vec<F> = [2.0, 5.0, -1.0, 4.0, -0.5, 1.0, 2.0, 6.0, 0.25, -1.5]
        .iter()
        .map(|&v| F::from_f64(v))
        .collect();
    let a64 = CsrMatrix64::<R, F>::from_coo_i64(client, 4, 4, &rows, &cols, &vals).unwrap();
    assert!(a64.is_sorted());
    assert_eq!(a64.nnz(), 9); // (0,0) merged 2+1=3

    // Build exact dense reference A_ref
    let mut a_ref = [0.0_f64; 16];
    for k in 0..rows.len() {
        a_ref[cols[k] as usize * 4 + rows[k] as usize] += vals[k].to_f64_val();
    }

    // 2. SpMV NoTrans and Trans
    let x_h = [1.0_f64, -2.0, 3.0, 0.5];
    let x_f: Vec<F> = x_h.iter().map(|&v| F::from_f64(v)).collect();
    let x = DeviceVec::<R, F>::from_slice(client, &x_f);
    let mut y = DeviceVec::<R, F>::zeros(client, 4);
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &a64,
        &x,
        F::from_f64(0.0),
        &mut y,
    )
    .unwrap();
    let y_h = y.to_vec(client).unwrap();
    for r in 0..4 {
        let mut expected = 0.0;
        for c in 0..4 {
            expected += a_ref[c * 4 + r] * x_h[c];
        }
        assert!(
            (y_h[r].to_f64_val() - expected).abs() < tol,
            "csr_spmv_op_i64 NoTrans row {r}"
        );
    }

    csr_spmv_op_i64(
        client,
        Transpose::Trans,
        F::from_f64(1.0),
        &a64,
        &x,
        F::from_f64(0.0),
        &mut y,
    )
    .unwrap();
    let yt_h = y.to_vec(client).unwrap();
    for c in 0..4 {
        let mut expected = 0.0;
        for r in 0..4 {
            expected += a_ref[c * 4 + r] * x_h[r];
        }
        assert!(
            (yt_h[c].to_f64_val() - expected).abs() < tol,
            "csr_spmv_op_i64 Trans col {c}"
        );
    }

    // 3. SpMM (NoTrans & Trans) with 4x3 dense B
    let b_h: Vec<f64> = (0..12).map(|k| (k as f64) * 0.5 - 2.0).collect();
    let b_f: Vec<F> = b_h.iter().map(|&v| F::from_f64(v)).collect();
    let b = DenseMatrix::<R, F>::from_col_major(client, 4, 3, &b_f).unwrap();
    let mut c = DenseMatrix::<R, F>::zeros(client, 4, 3);
    csr_spmm_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.5),
        &a64,
        &b,
        F::from_f64(0.0),
        &mut c,
    )
    .unwrap();
    let c_h = c.to_col_major_vec(client).unwrap();
    for j in 0..3 {
        for i in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a_ref[k * 4 + i] * b_h[j * 4 + k];
            }
            assert!(
                (c_h[j * 4 + i].to_f64_val() - 1.5 * sum).abs() < tol,
                "csr_spmm_i64 NoTrans ({i},{j})"
            );
        }
    }

    // 4. Transpose + GEAM (A + A^T) + SpGEMM (A * A^T)
    let at64 = csr_transpose_i64(client, &a64).unwrap();
    let sum64 = csr_geam_i64(client, F::from_f64(1.0), &a64, F::from_f64(2.0), &at64).unwrap();
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &sum64,
        &x,
        F::from_f64(0.0),
        &mut y,
    )
    .unwrap();
    let y_sum = y.to_vec(client).unwrap();
    for i in 0..4 {
        let mut expected = 0.0;
        for j in 0..4 {
            expected += (a_ref[j * 4 + i] + 2.0 * a_ref[i * 4 + j]) * x_h[j];
        }
        assert!(
            (y_sum[i].to_f64_val() - expected).abs() < tol,
            "csr_geam_i64 row {i}"
        );
    }

    let prod64 = csr_spgemm_i64(client, &a64, &at64).unwrap();
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &prod64,
        &x,
        F::from_f64(0.0),
        &mut y,
    )
    .unwrap();
    let y_prod = y.to_vec(client).unwrap();
    for i in 0..4 {
        let mut expected = 0.0;
        for j in 0..4 {
            let mut aat_ij = 0.0;
            for k in 0..4 {
                aat_ij += a_ref[k * 4 + i] * a_ref[k * 4 + j];
            }
            expected += aat_ij * x_h[j];
        }
        assert!(
            (y_prod[i].to_f64_val() - expected).abs() < tol,
            "csr_spgemm_i64 row {i}"
        );
    }

    // 5. Lower & Upper triangular 64-bit SpTRSV
    let l_rp = vec![0i64, 1, 3, 5, 7, 10];
    let l_ci = vec![0i64, 0, 1, 0, 2, 1, 3, 0, 2, 4];
    let l_vals: Vec<F> = [2.0, -0.5, 3.0, 0.25, 4.0, -1.0, 2.5, 0.5, -0.25, 5.0]
        .iter()
        .map(|&v| F::from_f64(v))
        .collect();
    let l64 = CsrMatrix64::<R, F>::from_host(client, 5, 5, &l_rp, &l_ci, &l_vals).unwrap();
    let lan = CsrTriangularAnalysis64::analyze_csr64(client, &l64, Uplo::Lower).unwrap();

    let x_true_h = [1.0_f64, -2.0, 3.0, -4.0, 5.0];
    let x_true_f: Vec<F> = x_true_h.iter().map(|&v| F::from_f64(v)).collect();
    let x_true = DeviceVec::<R, F>::from_slice(client, &x_true_f);
    let mut b_tri = DeviceVec::<R, F>::zeros(client, 5);
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &l64,
        &x_true,
        F::from_f64(0.0),
        &mut b_tri,
    )
    .unwrap();
    let mut x_sol = DeviceVec::<R, F>::zeros(client, 5);
    csr_sptrsv_i64(client, &lan, Diag::NonUnit, &l64, &b_tri, &mut x_sol).unwrap();
    let x_sol_h = x_sol.to_vec(client).unwrap();
    for i in 0..5 {
        assert!(
            (x_sol_h[i].to_f64_val() - x_true_h[i]).abs() < tol,
            "csr_sptrsv_i64 Lower err[{i}]"
        );
    }

    // Upper triangular = L^T
    let u64 = csr_transpose_i64(client, &l64).unwrap();
    let uan = CsrTriangularAnalysis64::analyze_csr64(client, &u64, Uplo::Upper).unwrap();
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &u64,
        &x_true,
        F::from_f64(0.0),
        &mut b_tri,
    )
    .unwrap();
    csr_sptrsv_i64(client, &uan, Diag::NonUnit, &u64, &b_tri, &mut x_sol).unwrap();
    let xu_h = x_sol.to_vec(client).unwrap();
    for i in 0..5 {
        assert!(
            (xu_h[i].to_f64_val() - x_true_h[i]).abs() < tol,
            "csr_sptrsv_i64 Upper err[{i}]"
        );
    }
}

fn check_csr64_direct_solvers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

    // 1. SparseCholesky64 on 8x8 2D Laplacian (n = 64) + update_values zero-reanalysis refactor!
    let (n, rp64, ci64, vals) = laplacian_2d_i64::<F>(8, 8);
    let mut a64 = CsrMatrix64::<R, F>::from_host(client, n, n, &rp64, &ci64, &vals).unwrap();
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21).sin() + 1.0).collect();
    let x_true_f: Vec<F> = x_true.iter().map(|&v| F::from_f64(v)).collect();
    let x_true_d = DeviceVec::<R, F>::from_slice(client, &x_true_f);
    let mut b_d = DeviceVec::<R, F>::zeros(client, n);
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &a64,
        &x_true_d,
        F::from_f64(0.0),
        &mut b_d,
    )
    .unwrap();

    let mut chol64 = SparseCholesky64::<R, F>::analyze_csr64(client, &a64, Ordering::Amd).unwrap();
    chol64.factorize(client, &a64).unwrap();
    let mut x_d = DeviceVec::<R, F>::zeros(client, n);
    chol64.solve(client, &b_d, &mut x_d).unwrap();
    let x_h: Vec<f64> = x_d
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let rel = mat_fro_diff(&x_h, &x_true) / mat_fro_norm(&x_true);
    assert!(rel < tol, "SparseCholesky64 rel err = {rel}");

    // Update values (scale by 2.0) and refactorize WITHOUT re-analyzing
    let vals2: Vec<F> = vals.iter().map(|&v| F::from_f64(2.0 * v.to_f64_val())).collect();
    a64.update_values(client, &vals2).unwrap();
    chol64.factorize(client, &a64).unwrap();
    chol64.solve(client, &b_d, &mut x_d).unwrap();
    let x2_h: Vec<f64> = x_d
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let x_half: Vec<f64> = x_true.iter().map(|&v| 0.5 * v).collect();
    let rel2 = mat_fro_diff(&x2_h, &x_half) / mat_fro_norm(&x_half);
    assert!(rel2 < tol, "SparseCholesky64 refactorized rel err = {rel2}");

    // 2. SparseLdlt64 on symmetric indefinite (shifted Laplacian A - 5.5 I)
    let mut indef_vals = vals.clone();
    for r in 0..n {
        for p in (rp64[r] as usize)..(rp64[r + 1] as usize) {
            if ci64[p] as usize == r {
                indef_vals[p] = F::from_f64(indef_vals[p].to_f64_val() - 5.5);
            }
        }
    }
    let a_indef = CsrMatrix64::<R, F>::from_host(client, n, n, &rp64, &ci64, &indef_vals).unwrap();
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &a_indef,
        &x_true_d,
        F::from_f64(0.0),
        &mut b_d,
    )
    .unwrap();
    let mut ldlt64 = SparseLdlt64::<R, F>::analyze_csr64_with_config(
        client,
        &a_indef,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .unwrap();
    let inertia = ldlt64.factorize(client, &a_indef).unwrap();
    assert!(inertia.positive > 0 && inertia.negative > 0 && inertia.zero == 0);
    ldlt64.solve(client, &b_d, &mut x_d).unwrap();
    let x_ldlt: Vec<f64> = x_d
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let rel_ldlt = mat_fro_diff(&x_ldlt, &x_true) / mat_fro_norm(&x_true);
    assert!(rel_ldlt < tol, "SparseLdlt64 rel err = {rel_ldlt}");

    // 3. SparseLu64 on non-symmetric convection-diffusion
    let mut nonsym_vals = vals.clone();
    for r in 0..n {
        for p in (rp64[r] as usize)..(rp64[r + 1] as usize) {
            let c = ci64[p] as usize;
            if c > r {
                nonsym_vals[p] = F::from_f64(nonsym_vals[p].to_f64_val() - 0.35);
            } else if c < r {
                nonsym_vals[p] = F::from_f64(nonsym_vals[p].to_f64_val() + 0.25);
            }
        }
    }
    let a_ns = CsrMatrix64::<R, F>::from_host(client, n, n, &rp64, &ci64, &nonsym_vals).unwrap();
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &a_ns,
        &x_true_d,
        F::from_f64(0.0),
        &mut b_d,
    )
    .unwrap();
    let mut lu64 =
        SparseLu64::<R, F>::analyze_csr64(client, &a_ns, SparseLuConfig::default()).unwrap();
    lu64.factorize(client, &a_ns).unwrap();
    lu64.solve(client, &b_d, &mut x_d).unwrap();
    let x_lu: Vec<f64> = x_d
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let rel_lu = mat_fro_diff(&x_lu, &x_true) / mat_fro_norm(&x_true);
    assert!(rel_lu < tol, "SparseLu64 rel err = {rel_lu}");

    // Also test Transpose solve A^T x = b
    csr_spmv_op_i64(
        client,
        Transpose::Trans,
        F::from_f64(1.0),
        &a_ns,
        &x_true_d,
        F::from_f64(0.0),
        &mut b_d,
    )
    .unwrap();
    lu64.solve_op(client, Transpose::Trans, &b_d, &mut x_d)
        .unwrap();
    let x_lut: Vec<f64> = x_d
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let rel_lut = mat_fro_diff(&x_lut, &x_true) / mat_fro_norm(&x_true);
    assert!(rel_lut < tol, "SparseLu64 Trans rel err = {rel_lut}");

    // 4. SparseQr64 on overdetermined rectangular matrix (m = 48, k = 32)
    let m_qr = 48usize;
    let k_qr = 32usize;
    let mut q_rp = Vec::with_capacity(m_qr + 1);
    let mut q_ci = Vec::new();
    let mut q_vals = Vec::new();
    q_rp.push(0i64);
    for r in 0..m_qr {
        let c0 = r % k_qr;
        let c1 = (r + 1) % k_qr;
        let mut pairs = if c0 < c1 {
            vec![(c0, 3.0_f64), (c1, -0.7_f64)]
        } else {
            vec![(c1, -0.7_f64), (c0, 3.0_f64)]
        };
        if r >= k_qr {
            let c2 = (r + 3) % k_qr;
            if !pairs.iter().any(|&(c, _)| c == c2) {
                pairs.push((c2, 0.5));
                pairs.sort_by_key(|&(c, _)| c);
            }
        }
        for (c, v) in pairs {
            q_ci.push(c as i64);
            q_vals.push(F::from_f64(v));
        }
        q_rp.push(q_ci.len() as i64);
    }
    let a_qr = CsrMatrix64::<R, F>::from_host(client, m_qr, k_qr, &q_rp, &q_ci, &q_vals).unwrap();
    let xq_true: Vec<f64> = (0..k_qr).map(|i| 1.0 + 0.1 * i as f64).collect();
    let xq_true_f: Vec<F> = xq_true.iter().map(|&v| F::from_f64(v)).collect();
    let xq_true_d = DeviceVec::<R, F>::from_slice(client, &xq_true_f);
    let mut bq_d = DeviceVec::<R, F>::zeros(client, m_qr);
    csr_spmv_op_i64(
        client,
        Transpose::NoTrans,
        F::from_f64(1.0),
        &a_qr,
        &xq_true_d,
        F::from_f64(0.0),
        &mut bq_d,
    )
    .unwrap();
    let mut qr64 = SparseQr64::<R, F>::analyze_csr64(client, &a_qr, Ordering::Colamd).unwrap();
    qr64.factorize(client, &a_qr).unwrap();
    let mut xq_d = DeviceVec::<R, F>::zeros(client, k_qr);
    qr64.solve(client, &bq_d, &mut xq_d).unwrap();
    let xq_h: Vec<f64> = xq_d
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let rel_qr = mat_fro_diff(&xq_h, &xq_true) / mat_fro_norm(&xq_true);
    assert!(rel_qr < tol, "SparseQr64 overdetermined rel err = {rel_qr}");
}

// ============================================================================
// Pillar 3: Zero-Copy External GPU Buffer Interop (CUDA & WGPU)
// ============================================================================

#[cfg(feature = "cuda")]
fn check_cuda_zero_copy_interop<F: TestFloat>(
    client: &ComputeClient<cubecl::cuda::CudaRuntime>,
) {
    use libresparse::{
        GpuMemoryKind, complex_dense_as_cuda_views, complex_vec_as_cuda_views,
        csr_update_values_from_cuda_ptr, csr_values_as_cuda_view,
        csr64_update_values_from_cuda_ptr, csr64_values_as_cuda_view, cuda_ctx_synchronize,
        cuda_device_alloc, cuda_device_free, cuda_memcpy_dtoh, cuda_memcpy_htod,
        dense_as_cuda_view, dense_copy_to_cuda_ptr, dense_from_cuda_ptr, vec_as_cuda_view,
        vec_copy_to_cuda_ptr, vec_from_cuda_ptr,
    };

    let n = 64usize;
    let host_in: Vec<F> = (0..n).map(|i| F::from_f64(1.5 * i as f64 - 10.0)).collect();
    let nbytes = n * core::mem::size_of::<F>();

    // 1. Allocate external CUDA pointer, upload via driver API, import via D2D (no host staging)
    let ext_in = cuda_device_alloc(nbytes).unwrap();
    let ext_out = cuda_device_alloc(nbytes).unwrap();
    let src_bytes = unsafe {
        core::slice::from_raw_parts(host_in.as_ptr().cast::<u8>(), nbytes)
    };
    unsafe { cuda_memcpy_htod(ext_in, src_bytes).unwrap() };
    cuda_ctx_synchronize().unwrap();

    let v = unsafe { vec_from_cuda_ptr::<F>(client, ext_in, n).unwrap() };

    // 2. Export zero-copy CUDA buffer view and verify descriptor + direct driver readback
    let view = vec_as_cuda_view(client, &v).unwrap();
    let desc = view.as_desc();
    assert_eq!(desc.kind, GpuMemoryKind::CudaDevicePtr);
    assert_eq!(desc.size_bytes as usize, nbytes);
    assert_eq!(desc.handle, view.cu_device_ptr());
    assert_ne!(desc.handle, 0);

    let mut readback = vec![F::from_f64(0.0); n];
    let dst_bytes = unsafe {
        core::slice::from_raw_parts_mut(readback.as_mut_ptr().cast::<u8>(), nbytes)
    };
    unsafe { cuda_memcpy_dtoh(dst_bytes, view.cu_device_ptr()).unwrap() };
    drop(view);
    for i in 0..n {
        assert_eq!(readback[i].to_f64_val(), host_in[i].to_f64_val());
    }

    // 3. Write back from DeviceVec directly to external CUDA pointer via D2D
    unsafe { vec_copy_to_cuda_ptr(client, &v, ext_out).unwrap() };
    let mut readback2 = vec![F::from_f64(0.0); n];
    let dst_bytes2 = unsafe {
        core::slice::from_raw_parts_mut(readback2.as_mut_ptr().cast::<u8>(), nbytes)
    };
    unsafe { cuda_memcpy_dtoh(dst_bytes2, ext_out).unwrap() };
    for i in 0..n {
        assert_eq!(readback2[i].to_f64_val(), host_in[i].to_f64_val());
    }

    // 4. DenseMatrix D2D import/export + view
    let dm = unsafe { dense_from_cuda_ptr::<F>(client, 8, 8, ext_in).unwrap() };
    let dview = dense_as_cuda_view(client, &dm).unwrap();
    assert_eq!(dview.byte_len() as usize, nbytes);
    drop(dview);
    unsafe { dense_copy_to_cuda_ptr(client, &dm, ext_out).unwrap() };

    // 5. CSR & CSR64 in-place D2D values update from external CUdeviceptr
    let rp32 = vec![0i32, 2, 4];
    let ci32 = vec![0i32, 1, 0, 1];
    let init_vals: Vec<F> = vec![F::from_f64(1.0); 4];
    let mut csr32 = CsrMatrix::<RCuda, F>::from_host(client, 2, 2, &rp32, &ci32, &init_vals).unwrap();
    let c32_view = csr_values_as_cuda_view(client, &csr32).unwrap();
    assert_eq!(c32_view.byte_len() as usize, 4 * core::mem::size_of::<F>());
    drop(c32_view);
    unsafe { csr_update_values_from_cuda_ptr(client, &mut csr32, ext_in).unwrap() };

    let rp64 = vec![0i64, 2, 4];
    let ci64 = vec![0i64, 1, 0, 1];
    let mut csr64 =
        CsrMatrix64::<RCuda, F>::from_host(client, 2, 2, &rp64, &ci64, &init_vals).unwrap();
    let c64_view = csr64_values_as_cuda_view(client, &csr64).unwrap();
    assert_eq!(c64_view.byte_len() as usize, 4 * core::mem::size_of::<F>());
    drop(c64_view);
    unsafe { csr64_update_values_from_cuda_ptr(client, &mut csr64, ext_in).unwrap() };

    // 6. Complex views
    let cv = ComplexDeviceVec::<RCuda, F>::zeros(client, 8);
    let (vr, vi) = complex_vec_as_cuda_views(client, &cv).unwrap();
    assert_eq!(vr.byte_len() as usize, 8 * core::mem::size_of::<F>());
    assert_eq!(vi.byte_len() as usize, 8 * core::mem::size_of::<F>());
    let cd = ComplexDenseMatrix::<RCuda, F>::zeros(client, 4, 4);
    let (dr, di) = complex_dense_as_cuda_views(client, &cd).unwrap();
    assert_eq!(dr.byte_len() as usize, 16 * core::mem::size_of::<F>());
    assert_eq!(di.byte_len() as usize, 16 * core::mem::size_of::<F>());

    unsafe {
        cuda_device_free(ext_in).unwrap();
        cuda_device_free(ext_out).unwrap();
    }
}

#[cfg(feature = "cuda")]
type RCuda = cubecl::cuda::CudaRuntime;

#[cfg(feature = "wgpu")]
fn shared_wgpu_client_and_setup() -> &'static (
    ComputeClient<cubecl::wgpu::WgpuRuntime>,
    cubecl::wgpu::WgpuSetup,
) {
    static SHARED: std::sync::OnceLock<(
        ComputeClient<cubecl::wgpu::WgpuRuntime>,
        cubecl::wgpu::WgpuSetup,
    )> = std::sync::OnceLock::new();
    SHARED.get_or_init(|| {
        let (ctx, setup) = libresparse::GpuContext::<cubecl::wgpu::WgpuRuntime>::wgpu_with_setup();
        (ctx.client().clone(), setup)
    })
}

#[cfg(feature = "wgpu")]
fn check_wgpu_zero_copy_interop<F: TestFloat>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    setup: &cubecl::wgpu::WgpuSetup,
) {
    use libresparse::{
        GpuMemoryKind, csr_values_as_wgpu_view, csr64_values_as_wgpu_view, dense_as_wgpu_view,
        dense_copy_to_wgpu_buffer, dense_from_wgpu_buffer, vec_as_wgpu_view,
        vec_copy_to_wgpu_buffer, vec_from_wgpu_buffer,
    };

    let n = 32usize;
    let host_in: Vec<F> = (0..n).map(|i| F::from_f64(2.0 * i as f64 + 1.0)).collect();
    let nbytes = (n * core::mem::size_of::<F>()) as u64;

    let v = DeviceVec::<cubecl::wgpu::WgpuRuntime, F>::from_slice(client, &host_in);
    let view = vec_as_wgpu_view(client, &v).unwrap();
    let desc = view.as_desc();
    assert_eq!(desc.kind, GpuMemoryKind::WgpuBuffer);
    assert_eq!(desc.size_bytes, nbytes);
    assert_ne!(desc.handle, 0);

    // Zero-host-roundtrip D2D copy into a new DeviceVec via WgpuBufferView's wgpu::Buffer
    let v_copy = vec_from_wgpu_buffer::<F>(
        client,
        &setup.device,
        &setup.queue,
        view.wgpu_buffer(),
        view.offset(),
        n,
    )
    .unwrap();
    drop(view);
    let back = v_copy.to_vec(client).unwrap();
    for i in 0..n {
        assert_eq!(back[i].to_f64_val(), host_in[i].to_f64_val());
    }

    // Write back into another libresparse buffer's underlying wgpu::Buffer via D2D
    let v_dst = DeviceVec::<cubecl::wgpu::WgpuRuntime, F>::zeros(client, n);
    let dst_view = vec_as_wgpu_view(client, &v_dst).unwrap();
    vec_copy_to_wgpu_buffer(
        client,
        &setup.device,
        &setup.queue,
        &v,
        dst_view.wgpu_buffer(),
        dst_view.offset(),
    )
    .unwrap();
    drop(dst_view);
    let back2 = v_dst.to_vec(client).unwrap();
    for i in 0..n {
        assert_eq!(back2[i].to_f64_val(), host_in[i].to_f64_val());
    }

    // DenseMatrix & CSR/CSR64 views + D2D
    let dm = DenseMatrix::<cubecl::wgpu::WgpuRuntime, F>::from_col_major(client, 4, 8, &host_in)
        .unwrap();
    let dview = dense_as_wgpu_view(client, &dm).unwrap();
    let dm2 = dense_from_wgpu_buffer::<F>(
        client,
        &setup.device,
        &setup.queue,
        4,
        8,
        dview.wgpu_buffer(),
        dview.offset(),
    )
    .unwrap();
    drop(dview);
    let dm_dst = DenseMatrix::<cubecl::wgpu::WgpuRuntime, F>::zeros(client, 4, 8);
    let dm_dst_view = dense_as_wgpu_view(client, &dm_dst).unwrap();
    dense_copy_to_wgpu_buffer(
        client,
        &setup.device,
        &setup.queue,
        &dm2,
        dm_dst_view.wgpu_buffer(),
        dm_dst_view.offset(),
    )
    .unwrap();
    drop(dm_dst_view);
    let dm_back = dm_dst.to_col_major_vec(client).unwrap();
    for i in 0..n {
        assert_eq!(dm_back[i].to_f64_val(), host_in[i].to_f64_val());
    }

    let rp32 = vec![0i32, 2, 4];
    let ci32 = vec![0i32, 1, 0, 1];
    let vals = vec![F::from_f64(1.0); 4];
    let csr32 =
        CsrMatrix::<cubecl::wgpu::WgpuRuntime, F>::from_host(client, 2, 2, &rp32, &ci32, &vals)
            .unwrap();
    let c32v = csr_values_as_wgpu_view(client, &csr32).unwrap();
    assert_eq!(c32v.byte_len() as usize, 4 * core::mem::size_of::<F>());
    drop(c32v);

    let rp64 = vec![0i64, 2, 4];
    let ci64 = vec![0i64, 1, 0, 1];
    let csr64 =
        CsrMatrix64::<cubecl::wgpu::WgpuRuntime, F>::from_host(client, 2, 2, &rp64, &ci64, &vals)
            .unwrap();
    let c64v = csr64_values_as_wgpu_view(client, &csr64).unwrap();
    assert_eq!(c64v.byte_len() as usize, 4 * core::mem::size_of::<F>());
}

// ============================================================================
// Multi-Backend Test Matrix (CUDA f64/f32, WGPU-SPIRV f64, WGPU f32)
// ============================================================================

macro_rules! tier13_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn matfun_expm_and_zexpm() {
                let client = $get_client;
                check_expm_and_zexpm::<$runtime, $float>(&client);
            }

            #[test]
            fn matfun_sqrtm_and_polar() {
                let client = $get_client;
                check_sqrtm_and_polar::<$runtime, $float>(&client);
            }

            #[test]
            fn matfun_expmv_and_zexpmv() {
                let client = $get_client;
                check_expmv_and_zexpmv::<$runtime, $float>(&client);
            }

            #[test]
            fn csr64_algebra_and_sptrsv() {
                let client = $get_client;
                check_csr64_algebra_and_sptrsv::<$runtime, $float>(&client);
            }

            #[test]
            fn csr64_direct_solvers() {
                let client = $get_client;
                check_csr64_direct_solvers::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
tier13_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f64
);

#[cfg(feature = "cuda")]
tier13_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f32
);

#[cfg(feature = "cuda")]
#[test]
fn cuda_zero_copy_interop_f64_and_f32() {
    let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
    check_cuda_zero_copy_interop::<f64>(&client);
    check_cuda_zero_copy_interop::<f32>(&client);
}

#[cfg(feature = "wgpu-spirv")]
tier13_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    shared_wgpu_client_and_setup().0.clone(),
    f64
);

#[cfg(feature = "wgpu")]
tier13_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    shared_wgpu_client_and_setup().0.clone(),
    f32
);

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_zero_copy_interop_f32() {
    let (client, setup) = shared_wgpu_client_and_setup();
    check_wgpu_zero_copy_interop::<f32>(client, setup);
}

#[cfg(feature = "wgpu-spirv")]
#[test]
fn wgpu_spirv_zero_copy_interop_f64() {
    let (client, setup) = shared_wgpu_client_and_setup();
    check_wgpu_zero_copy_interop::<f64>(client, setup);
}
