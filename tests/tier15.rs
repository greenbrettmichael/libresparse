//! Comprehensive Tier 15 integration tests for `libresparse`:
//! - Pillar 1: `cuSPARSE` 12.x Sparse Vectors (`SpVec`), Multi-RHS `SpSM` (CSR/CSR64/Complex/BSR),
//!   and `SDDMM` (Real & Complex)
//! - Pillar 2: Format Ecosystem (`CSC`, `COO`, `SparseToDense`, `DenseToSparse`, `csr_prune`,
//!   `csr_sort_indices`) and Complex Sparse Parity (`zcsr_transpose`, `zcsr_geam`, `zcsr_spgemm`,
//!   `ComplexCsrMatrix64`, `ComplexBsrMatrix`, `ComplexSparse{Cholesky,Ldlt,Lu,Qr}64`)
//! - Pillar 3: GPU Banded Direct Solvers (Real & Complex Tridiagonal `gtsv2`/`gtsv2_nopivot` +
//!   Strided-Batched + Pentadiagonal `gpsv_strided_batch`)
//! - Pillar 4: `cuDSS` Diagnostics (`memory_estimates`, `factor_nnz`, `extract_diag`, `logdet`),
//!   Shifted Refactorization, Same-Precision Iterative Refinement, and Takahashi Selected Inversion
//!   (`selected_diag_inv`)
//! - Pillar 5: `cuDSS` General Sparse Schur Complement (`SparseSchurSolver`), Batched Sparse
//!   Direct Solvers (`BatchedSparse{Cholesky,Ldlt,Lu}`), and Hybrid Out-of-Core Supernode Mode
//!   (`HybridSparseCholesky`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::{
    BatchedSparseCholesky, BatchedSparseLdlt, BatchedSparseLu, BsrMatrix, BsrTriangularAnalysis,
    Complex, ComplexBsrMatrix, ComplexCscMatrix, ComplexCsrMatrix, ComplexCsrMatrix64,
    ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, ComplexSparseCholesky64,
    ComplexSparseLdlt64, ComplexSparseLu64, ComplexSparseQr64, ComplexSymmetry, CooMatrix,
    CscMatrix, CsrMatrix, CsrMatrix64, CsrTriangularAnalysis, CsrTriangularAnalysis64, DenseMatrix,
    DeviceVec, Diag, HybridMemoryConfig, HybridSparseCholesky, IrConfig, LdltConfig, Ordering,
    SchurFactorKind, SparseCholesky, SparseLdlt, SparseLu, SparseLuConfig, SparseSchurSolver,
    SparseVec, Transpose, Uplo, bsr_spsm, coo_spmv, coo_to_csr_i64, csc_spmm, csc_spmv,
    csc_spmv_op, csc_to_csr, csr_prune, csr_sddmm, csr_sort_indices, csr_spmm, csr_spmv,
    csr_spsm, csr_spsm_i64, csr_spsm_op, csr_to_coo, csr_to_csc, csr_to_dense, dense_to_csr,
    gather_vec, gpsv_strided_batch, gtsv2, gtsv2_nopivot, gtsv2_nopivot_strided_batch,
    gtsv2_strided_batch, lu_solve, scatter_vec, spvec_axpby, spvec_rot, spvv, zbsr_spmm,
    zbsr_spmv, zcoo_to_csr, zcsc_spmm, zcsc_spmv, zcsr_geam, zcsr_sddmm, zcsr_spgemm,
    zcsr_spmm_i64, zcsr_spmv, zcsr_spmv_i64, zcsr_spsm, zcsr_spsm_i64, zcsr_sptrsv_i64,
    zcsr_to_dense, zcsr_transpose, zdense_to_csr, zgpsv_strided_batch, zgtsv2, zgtsv2_nopivot,
    zgtsv2_nopivot_strided_batch, zgtsv2_strided_batch,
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

fn vec_to_f64<R: Runtime, F: TestFloat>(client: &ComputeClient<R>, v: &DeviceVec<R, F>) -> Vec<f64> {
    v.to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect()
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

/// Build a 2D 5-point SPD grid Laplacian of size `(gx * gy)` with diagonal shift `shift`.
fn build_2d_spd_grid(gx: usize, gy: usize, shift: f64) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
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

/// Build a host dense matrix from CSR (col-major, n x n) and compute exact dense `(sign, log_abs_det, inv_diag)`.
fn dense_lu_reference(n: usize, rp: &[i32], ci: &[i32], vals: &[f64]) -> (f64, f64, Vec<f64>) {
    let mut a = vec![0.0f64; n * n]; // row-major for simplicity
    for i in 0..n {
        for k in (rp[i] as usize)..(rp[i + 1] as usize) {
            a[i * n + ci[k] as usize] += vals[k];
        }
    }
    // Full Gaussian elimination with partial pivoting on augmented [A | I]
    let mut aug = vec![0.0f64; n * 2 * n];
    for i in 0..n {
        for j in 0..n {
            aug[i * 2 * n + j] = a[i * n + j];
        }
        aug[i * 2 * n + n + i] = 1.0;
    }
    let mut sign = 1.0f64;
    let mut log_abs = 0.0f64;
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_abs = aug[k * 2 * n + k].abs();
        for i in (k + 1)..n {
            let v = aug[i * 2 * n + k].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = i;
            }
        }
        assert!(piv_abs > 1e-14, "singular reference matrix at col {k}");
        if piv_row != k {
            sign = -sign;
            for j in k..(2 * n) {
                aug.swap(k * 2 * n + j, piv_row * 2 * n + j);
            }
        }
        let piv = aug[k * 2 * n + k];
        if piv < 0.0 {
            sign = -sign;
        }
        log_abs += piv.abs().ln();
        let inv_p = 1.0 / piv;
        for j in k..(2 * n) {
            aug[k * 2 * n + j] *= inv_p;
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            let f = aug[i * 2 * n + k];
            if f != 0.0 {
                for j in k..(2 * n) {
                    aug[i * 2 * n + j] -= f * aug[k * 2 * n + j];
                }
            }
        }
    }
    let inv_diag: Vec<f64> = (0..n).map(|i| aug[i * 2 * n + n + i]).collect();
    (sign, log_abs, inv_diag)
}

fn csr_matvec_host(n: usize, rp: &[i32], ci: &[i32], vals: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0;
        for k in (rp[i] as usize)..(rp[i + 1] as usize) {
            s += vals[k] * x[ci[k] as usize];
        }
        y[i] = s;
    }
    y
}

// ============================================================================
// Pillar 1: SpVec, SpSM (CSR / CSR64 / Complex / BSR), SDDMM (Real & Complex)
// ============================================================================

fn check_pillar1_spvec_spsm_sddmm<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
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
        let mut g_sp = SparseVec::from_host(client, n, &indices, &vec![F::from_f64(0.0); indices.len()]).unwrap();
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
        spvec_axpby(client, F::from_f64(alpha), &spx, F::from_f64(beta), &mut y_dev).unwrap();
        let axpby_got = vec_to_f64(client, &y_dev);
        let mut axpby_exp: Vec<f64> = y_dense_f64.iter().map(|&v| beta * v).collect();
        for (&idx, &xv) in indices.iter().zip(x_vals_f64.iter()) {
            axpby_exp[idx as usize] += alpha * xv;
        }
        assert!(rel_err_slice(&axpby_got, &axpby_exp) < tol, "spvec_axpby failed");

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
        assert!(rel_err_slice(&x_rot, &exp_x_rot) < tol, "spvec_rot x failed");
        assert!(rel_err_slice(&y_rot, &exp_y_rot) < tol, "spvec_rot y failed");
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
        let ana64 = CsrTriangularAnalysis64::analyze_csr64(client, &l_csr64, Uplo::Lower).unwrap();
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
            .map(|(k, &v)| Complex::new(F::from_f64(v), F::from_f64(0.15 * ((k % 5) as f64 - 2.0))))
            .collect();
        let lz_csr = ComplexCsrMatrix::from_host(client, n, n, &l_rp, &l_ci, &l_zvals).unwrap();
        let lz_ana = CsrTriangularAnalysis::analyze_complex_csr(client, &lz_csr, Uplo::Lower).unwrap();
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
        assert!(rel_err_slice(&dense_to_f64(client, zx_out.re()), &zx_re) < tol, "zcsr_spsm re failed");
        assert!(rel_err_slice(&dense_to_f64(client, zx_out.im()), &zx_im) < tol, "zcsr_spsm im failed");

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
            &bx_true_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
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

        for &(k, ta, tb, beta) in &[
            (8usize, Transpose::NoTrans, Transpose::NoTrans, 0.0),
            (64usize, Transpose::NoTrans, Transpose::Trans, 0.5),
            (48usize, Transpose::Trans, Transpose::NoTrans, -0.25),
            (40usize, Transpose::Trans, Transpose::Trans, 0.0),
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
            let alpha = 1.75;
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
                "csr_sddmm k={k} failed: err={:.3e}",
                rel_err_slice(&got, &exp)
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
        assert!(rel_err_slice(&got_zr, &exp_zr) < tol, "zcsr_sddmm re failed");
        assert!(rel_err_slice(&got_zi, &exp_zi) < tol, "zcsr_sddmm im failed");
    }
}

// ============================================================================
// Pillar 2: Format Ecosystem (CSC/COO/Dense/Prune/Sort) & Complex Parity
// ============================================================================

fn check_pillar2_formats_and_complex_parity<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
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
        let csc: CscMatrix<R, F> = csr_to_csc(client, &csr).unwrap();
        let csr_back = csc_to_csr(client, &csc).unwrap();
        let d_from_csc = csr_to_dense(client, &csr_back).unwrap();
        assert!(
            max_abs_diff(&dense_to_f64(client, &d_from_csc), &d_host) < tol,
            "csr_to_csc / csc_to_csr roundtrip failed"
        );

        let x_f64: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let x_dev = DeviceVec::from_slice(client, &x_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let mut y_csr = DeviceVec::zeros(client, m);
        let mut y_csc = DeviceVec::zeros(client, m);
        csr_spmv(client, F::from_f64(1.3), &csr, &x_dev, F::from_f64(0.0), &mut y_csr).unwrap();
        csc_spmv(client, F::from_f64(1.3), &csc, &x_dev, F::from_f64(0.0), &mut y_csc).unwrap();
        assert!(
            rel_err_slice(&vec_to_f64(client, &y_csc), &vec_to_f64(client, &y_csr)) < tol,
            "csc_spmv failed"
        );

        // csc_spmv_op(Trans) vs dense A^T * w
        let w_f64: Vec<f64> = (0..m).map(|_| lcg(&mut seed)).collect();
        let w_dev = DeviceVec::from_slice(client, &w_f64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let mut yt_csc = DeviceVec::zeros(client, n);
        csc_spmv_op(client, Transpose::Trans, F::from_f64(1.0), &csc, &w_dev, F::from_f64(0.0), &mut yt_csc).unwrap();
        let mut exp_yt = vec![0.0; n];
        for j in 0..n {
            for i in 0..m {
                exp_yt[j] += d_host[j * m + i] * w_f64[i];
            }
        }
        assert!(rel_err_slice(&vec_to_f64(client, &yt_csc), &exp_yt) < tol, "csc_spmv_op Trans failed");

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
        csr_spmm(client, Transpose::NoTrans, F::from_f64(1.0), &csr, &b_dev, F::from_f64(0.0), &mut c_csr).unwrap();
        csc_spmm(client, Transpose::NoTrans, F::from_f64(1.0), &csc, &b_dev, F::from_f64(0.0), &mut c_csc).unwrap();
        assert!(
            rel_err_slice(&dense_to_f64(client, &c_csc), &dense_to_f64(client, &c_csr)) < tol,
            "csc_spmm failed"
        );

        // csr_to_coo, coo_spmv, CooMatrix::to_csr, coo_to_csr_i64
        let coo: CooMatrix<R, F> = csr_to_coo(client, &csr).unwrap();
        let mut y_coo = DeviceVec::zeros(client, m);
        coo_spmv(client, F::from_f64(1.3), &coo, &x_dev, F::from_f64(0.0), &mut y_coo).unwrap();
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
            assert!(v.to_f64_val().abs() > 0.5 - 1e-6, "csr_prune left entry <= tol");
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
        assert!(max_abs_diff(&s_f64, &[2.0, 4.0, 5.0, 4.0]) < tol, "csr_sort_indices failed");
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
        assert!(max_abs_diff(&dense_to_f64(client, za_h_d.re()), &exp_ah_re) < tol, "zcsr_transpose re failed");
        assert!(max_abs_diff(&dense_to_f64(client, za_h_d.im()), &exp_ah_im) < tol, "zcsr_transpose im failed");

        // zcsr_geam
        let alpha = Complex::new(F::from_f64(1.5), F::from_f64(-0.5));
        let beta = Complex::new(F::from_f64(-0.25), F::from_f64(0.75));
        let zc_geam = zcsr_geam(client, alpha, &za_csr, beta, &zb_csr).unwrap();
        let zc_geam_d = zcsr_to_dense(client, &zc_geam).unwrap();
        let mut exp_gr = vec![0.0; n * n];
        let mut exp_gi = vec![0.0; n * n];
        for idx in 0..n * n {
            exp_gr[idx] = (1.5 * a_re[idx] - (-0.5) * a_im[idx]) + (-0.25 * b_re[idx] - 0.75 * b_im[idx]);
            exp_gi[idx] = (1.5 * a_im[idx] + (-0.5) * a_re[idx]) + (-0.25 * b_im[idx] + 0.75 * b_re[idx]);
        }
        assert!(rel_err_slice(&dense_to_f64(client, zc_geam_d.re()), &exp_gr) < tol, "zcsr_geam re failed");
        assert!(rel_err_slice(&dense_to_f64(client, zc_geam_d.im()), &exp_gi) < tol, "zcsr_geam im failed");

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
        assert!(rel_err_slice(&dense_to_f64(client, zc_prod_d.re()), &exp_pr) < tol, "zcsr_spgemm re failed");
        assert!(rel_err_slice(&dense_to_f64(client, zc_prod_d.im()), &exp_pi) < tol, "zcsr_spgemm im failed");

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
        assert!((zv[0].re.to_f64_val() - 4.0).abs() < tol && (zv[0].im.to_f64_val() - 1.0).abs() < tol);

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
        assert!(rel_err_slice(&vec_to_f64(client, vy_csc.re()), &vec_to_f64(client, vy_csr.re())) < tol);
        assert!(rel_err_slice(&vec_to_f64(client, vy_csc.im()), &vec_to_f64(client, vy_csr.im())) < tol);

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
        assert!(rel_err_slice(&dense_to_f64(client, zmm_csc.re()), &dense_to_f64(client, zmm_ref.re())) < tol);
        assert!(rel_err_slice(&dense_to_f64(client, zmm_csc.im()), &dense_to_f64(client, zmm_ref.im())) < tol);

        // ComplexBsrMatrix (zbsr_spmv & zbsr_spmm)
        let mb = 3usize;
        let bs = 2usize;
        let zbsr_vals: Vec<Complex<F>> = (0..mb * bs * bs)
            .map(|_| Complex::new(F::from_f64(lcg(&mut seed)), F::from_f64(lcg(&mut seed))))
            .collect();
        let zbsr = ComplexBsrMatrix::from_host(client, mb, mb, bs, &[0, 1, 2, 3], &[0, 1, 2], &zbsr_vals).unwrap();
        let bx = ComplexDeviceVec::from_real_imag(
            client,
            &(0..mb * bs).map(|_| F::from_f64(lcg(&mut seed))).collect::<Vec<_>>(),
            &(0..mb * bs).map(|_| F::from_f64(lcg(&mut seed))).collect::<Vec<_>>(),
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
            &(0..mb * bs * 2).map(|_| F::from_f64(lcg(&mut seed))).collect::<Vec<_>>(),
            &(0..mb * bs * 2).map(|_| F::from_f64(lcg(&mut seed))).collect::<Vec<_>>(),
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
                assert!((bc_re[blk * bs + r] - er).abs() < tol, "zbsr_spmm re mismatch");
                assert!((bc_im[blk * bs + r] - ei).abs() < tol, "zbsr_spmm im mismatch");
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
        let h64 = ComplexCsrMatrix64::from_host(client, gn, gn, &grp64, &gci64, &h_vals).unwrap();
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
            &(0..gn * 2).map(|_| F::from_f64(lcg(&mut seed))).collect::<Vec<_>>(),
            &(0..gn * 2).map(|_| F::from_f64(lcg(&mut seed))).collect::<Vec<_>>(),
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
        let hl64 = ComplexCsrMatrix64::from_host(client, gn, gn, &hl_rp, &hl_ci, &hl_v).unwrap();
        let hl_ana = CsrTriangularAnalysis64::analyze_csr64(client, hl64.re_csr64(), Uplo::Lower).unwrap();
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
        assert!(rel_err_slice(&vec_to_f64(client, hlx.re()), &gx_re) < tol, "zcsr_sptrsv_i64 failed");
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
        assert!(rel_err_slice(&dense_to_f64(client, hlm_x.re()), &dense_to_f64(client, gmat.re())) < tol, "zcsr_spsm_i64 failed");

        // ComplexSparseCholesky64
        let mut zchol64 = ComplexSparseCholesky64::analyze_csr64(client, &h64, Ordering::Amd).unwrap();
        zchol64.factorize(client, &h64).unwrap();
        let mut gx_sol = ComplexDeviceVec::zeros(client, gn);
        zchol64.solve(client, &gb, &mut gx_sol).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, gx_sol.re()), &gx_re) < tol, "ComplexSparseCholesky64 re failed");
        assert!(rel_err_slice(&vec_to_f64(client, gx_sol.im()), &gx_im) < tol, "ComplexSparseCholesky64 im failed");

        // ComplexSparseLdlt64
        let mut zldlt64 = ComplexSparseLdlt64::analyze_csr64(client, &h64, Ordering::Amd, ComplexSymmetry::Hermitian).unwrap();
        zldlt64.factorize(client, &h64).unwrap();
        zldlt64.solve(client, &gb, &mut gx_sol).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, gx_sol.re()), &gx_re) < tol, "ComplexSparseLdlt64 failed");

        // ComplexSparseLu64
        let mut zlu64 = ComplexSparseLu64::analyze_csr64(client, &h64, Ordering::Amd).unwrap();
        zlu64.factorize(client, &h64).unwrap();
        zlu64.solve(client, &gb, &mut gx_sol).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, gx_sol.re()), &gx_re) < tol, "ComplexSparseLu64 failed");

        // ComplexSparseQr64
        let mut zqr64 = ComplexSparseQr64::analyze_csr64(client, &h64, Ordering::Colamd).unwrap();
        zqr64.factorize(client, &h64).unwrap();
        zqr64.solve(client, &gb, &mut gx_sol).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, gx_sol.re()), &gx_re) < tol * 10.0, "ComplexSparseQr64 failed");
    }
}

// ============================================================================
// Pillar 3: GPU Banded Direct Solvers (Tridiagonal + Pentadiagonal)
// ============================================================================

fn check_pillar3_banded_solvers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };
    let mut seed = 0x1503_u64;

    // --- 3A. Real Tridiagonal No-Pivot: SMEM PCR (m=64, B=4), Global PCR (m=512, B=4), Batched Thomas (m=48, B=96) ---
    for &(m, batch) in &[(64usize, 4usize), (512usize, 4usize), (48usize, 96usize)] {
        let total = m * batch;
        let mut dl = vec![0.0f64; total];
        let mut d = vec![0.0f64; total];
        let mut du = vec![0.0f64; total];
        let mut x_true = vec![0.0f64; total];
        let mut rhs = vec![0.0f64; total];
        for b in 0..batch {
            let off = b * m;
            for i in 0..m {
                dl[off + i] = if i > 0 { 0.3 * lcg(&mut seed) } else { 0.0 };
                du[off + i] = if i + 1 < m { 0.3 * lcg(&mut seed) } else { 0.0 };
                d[off + i] = 4.0 + 0.5 * lcg(&mut seed).abs();
                x_true[off + i] = lcg(&mut seed);
            }
            for i in 0..m {
                let mut s = d[off + i] * x_true[off + i];
                if i > 0 {
                    s += dl[off + i] * x_true[off + i - 1];
                }
                if i + 1 < m {
                    s += du[off + i] * x_true[off + i + 1];
                }
                rhs[off + i] = s;
            }
        }
        let dl_v = DeviceVec::from_slice(client, &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let d_v = DeviceVec::from_slice(client, &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let du_v = DeviceVec::from_slice(client, &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let mut x_v = DeviceVec::from_slice(client, &rhs.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());

        gtsv2_nopivot_strided_batch(client, m, &dl_v, &d_v, &du_v, &mut x_v, batch, m).unwrap();
        let got = vec_to_f64(client, &x_v);
        assert!(
            rel_err_slice(&got, &x_true) < tol,
            "gtsv2_nopivot_strided_batch m={m} B={batch} failed: err={:.3e}",
            rel_err_slice(&got, &x_true)
        );
    }

    // Single-system gtsv2_nopivot
    {
        let m = 128usize;
        let dl: Vec<f64> = (0..m).map(|i| if i > 0 { -1.0 } else { 0.0 }).collect();
        let d: Vec<f64> = vec![3.5; m];
        let du: Vec<f64> = (0..m).map(|i| if i + 1 < m { -1.0 } else { 0.0 }).collect();
        let x_true: Vec<f64> = (0..m).map(|_| lcg(&mut seed)).collect();
        let rhs: Vec<f64> = (0..m)
            .map(|i| {
                d[i] * x_true[i]
                    + if i > 0 { dl[i] * x_true[i - 1] } else { 0.0 }
                    + if i + 1 < m { du[i] * x_true[i + 1] } else { 0.0 }
            })
            .collect();
        let mut x_v = DeviceVec::from_slice(client, &rhs.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        gtsv2_nopivot(
            client,
            m,
            &DeviceVec::from_slice(client, &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &DeviceVec::from_slice(client, &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &DeviceVec::from_slice(client, &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &mut x_v,
        )
        .unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, &x_v), &x_true) < tol, "gtsv2_nopivot failed");
    }

    // --- 3B. Pivoted Tridiagonal with ZERO diagonal entries ---
    {
        let m = 32usize;
        let batch = 6usize;
        let total = m * batch;
        let mut dl = vec![0.0f64; total];
        let mut d = vec![0.0f64; total];
        let mut du = vec![0.0f64; total];
        let mut x_true = vec![0.0f64; total];
        let mut rhs = vec![0.0f64; total];
        for b in 0..batch {
            let off = b * m;
            for i in 0..m {
                dl[off + i] = if i > 0 { 1.5 } else { 0.0 };
                du[off + i] = if i + 1 < m { -1.2 } else { 0.0 };
                // Zero out every 4th diagonal entry (non-singular because off-diagonals are non-zero!)
                d[off + i] = if i % 4 == 0 && i + 1 < m { 0.0 } else { 2.0 + 0.1 * (i as f64) };
                x_true[off + i] = lcg(&mut seed);
            }
            for i in 0..m {
                let mut s = d[off + i] * x_true[off + i];
                if i > 0 {
                    s += dl[off + i] * x_true[off + i - 1];
                }
                if i + 1 < m {
                    s += du[off + i] * x_true[off + i + 1];
                }
                rhs[off + i] = s;
            }
        }
        let dl_v = DeviceVec::from_slice(client, &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let d_v = DeviceVec::from_slice(client, &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let du_v = DeviceVec::from_slice(client, &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let mut x_v = DeviceVec::from_slice(client, &rhs.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());

        gtsv2_strided_batch(client, m, &dl_v, &d_v, &du_v, &mut x_v, batch, m).unwrap();
        assert!(
            rel_err_slice(&vec_to_f64(client, &x_v), &x_true) < tol * 10.0,
            "gtsv2_strided_batch with zero diagonals failed"
        );

        // Single-system pivoted gtsv2
        let mut x1 = DeviceVec::from_slice(client, &rhs[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        gtsv2(
            client,
            m,
            &DeviceVec::from_slice(client, &dl[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &DeviceVec::from_slice(client, &d[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &DeviceVec::from_slice(client, &du[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &mut x1,
        )
        .unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, &x1), &x_true[..m]) < tol * 10.0, "gtsv2 failed");
    }

    // --- 3C. Complex Tridiagonal (No-Pivot & Pivoted with Zero Diagonals) ---
    {
        let m = 40usize;
        let batch = 5usize;
        let total = m * batch;
        let mut dlr = vec![0.0; total];
        let mut dli = vec![0.0; total];
        let mut dr = vec![0.0; total];
        let mut di = vec![0.0; total];
        let mut dur = vec![0.0; total];
        let mut dui = vec![0.0; total];
        let mut xr = vec![0.0; total];
        let mut xi = vec![0.0; total];
        let mut br = vec![0.0; total];
        let mut bi = vec![0.0; total];
        for b in 0..batch {
            let off = b * m;
            for i in 0..m {
                if i > 0 {
                    dlr[off + i] = 0.25 * lcg(&mut seed);
                    dli[off + i] = 0.25 * lcg(&mut seed);
                }
                if i + 1 < m {
                    dur[off + i] = 0.25 * lcg(&mut seed);
                    dui[off + i] = 0.25 * lcg(&mut seed);
                }
                dr[off + i] = 4.5;
                di[off + i] = 0.8 * lcg(&mut seed);
                xr[off + i] = lcg(&mut seed);
                xi[off + i] = lcg(&mut seed);
            }
            for i in 0..m {
                let mut sr = dr[off + i] * xr[off + i] - di[off + i] * xi[off + i];
                let mut si = dr[off + i] * xi[off + i] + di[off + i] * xr[off + i];
                if i > 0 {
                    sr += dlr[off + i] * xr[off + i - 1] - dli[off + i] * xi[off + i - 1];
                    si += dlr[off + i] * xi[off + i - 1] + dli[off + i] * xr[off + i - 1];
                }
                if i + 1 < m {
                    sr += dur[off + i] * xr[off + i + 1] - dui[off + i] * xi[off + i + 1];
                    si += dur[off + i] * xi[off + i + 1] + dui[off + i] * xr[off + i + 1];
                }
                br[off + i] = sr;
                bi[off + i] = si;
            }
        }
        let zdl = ComplexDeviceVec::from_real_imag(
            client,
            &dlr.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &dli.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let zd = ComplexDeviceVec::from_real_imag(
            client,
            &dr.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &di.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let zdu = ComplexDeviceVec::from_real_imag(
            client,
            &dur.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &dui.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut zx = ComplexDeviceVec::from_real_imag(
            client,
            &br.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &bi.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        zgtsv2_nopivot_strided_batch(client, m, &zdl, &zd, &zdu, &mut zx, batch, m).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, zx.re()), &xr) < tol, "zgtsv2_nopivot_strided_batch re failed");
        assert!(rel_err_slice(&vec_to_f64(client, zx.im()), &xi) < tol, "zgtsv2_nopivot_strided_batch im failed");

        // Single-system zgtsv2_nopivot & zgtsv2
        let zdl1 = ComplexDeviceVec::from_real_imag(
            client,
            &dlr[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &dli[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let zd1 = ComplexDeviceVec::from_real_imag(
            client,
            &dr[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &di[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let zdu1 = ComplexDeviceVec::from_real_imag(
            client,
            &dur[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &dui[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut zx1 = ComplexDeviceVec::from_real_imag(
            client,
            &br[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &bi[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        zgtsv2_nopivot(client, m, &zdl1, &zd1, &zdu1, &mut zx1).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, zx1.re()), &xr[..m]) < tol, "zgtsv2_nopivot failed");

        let mut zx_piv = ComplexDeviceVec::from_real_imag(
            client,
            &br.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &bi.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        zgtsv2_strided_batch(client, m, &zdl, &zd, &zdu, &mut zx_piv, batch, m).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, zx_piv.re()), &xr) < tol, "zgtsv2_strided_batch failed");

        let mut zx1_piv = ComplexDeviceVec::from_real_imag(
            client,
            &br[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &bi[..m].iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        zgtsv2(client, m, &zdl1, &zd1, &zdu1, &mut zx1_piv).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, zx1_piv.re()), &xr[..m]) < tol, "zgtsv2 failed");
    }

    // --- 3D. Real & Complex Batched Pentadiagonal (`gpsv_strided_batch`, `zgpsv_strided_batch`) ---
    {
        let m = 48usize;
        let batch = 8usize;
        let total = m * batch;
        let mut ds = vec![0.0; total];
        let mut dl = vec![0.0; total];
        let mut d = vec![0.0; total];
        let mut du = vec![0.0; total];
        let mut dw = vec![0.0; total];
        let mut x_true = vec![0.0; total];
        let mut rhs = vec![0.0; total];
        for b in 0..batch {
            let off = b * m;
            for i in 0..m {
                ds[off + i] = if i >= 2 { 0.15 * lcg(&mut seed) } else { 0.0 };
                dl[off + i] = if i >= 1 { 0.3 * lcg(&mut seed) } else { 0.0 };
                d[off + i] = 8.0 + 0.5 * lcg(&mut seed).abs();
                du[off + i] = if i + 1 < m { 0.3 * lcg(&mut seed) } else { 0.0 };
                dw[off + i] = if i + 2 < m { 0.15 * lcg(&mut seed) } else { 0.0 };
                x_true[off + i] = lcg(&mut seed);
            }
            for i in 0..m {
                let mut s = d[off + i] * x_true[off + i];
                if i >= 2 {
                    s += ds[off + i] * x_true[off + i - 2];
                }
                if i >= 1 {
                    s += dl[off + i] * x_true[off + i - 1];
                }
                if i + 1 < m {
                    s += du[off + i] * x_true[off + i + 1];
                }
                if i + 2 < m {
                    s += dw[off + i] * x_true[off + i + 2];
                }
                rhs[off + i] = s;
            }
        }
        let mut x_v = DeviceVec::from_slice(client, &rhs.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        gpsv_strided_batch(
            client,
            m,
            &DeviceVec::from_slice(client, &ds.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &DeviceVec::from_slice(client, &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &DeviceVec::from_slice(client, &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &DeviceVec::from_slice(client, &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &DeviceVec::from_slice(client, &dw.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>()),
            &mut x_v,
            batch,
            m,
        )
        .unwrap();
        assert!(
            rel_err_slice(&vec_to_f64(client, &x_v), &x_true) < tol,
            "gpsv_strided_batch failed"
        );

        // Complex pentadiagonal
        let zero_im = vec![F::from_f64(0.0); total];
        let zds = ComplexDeviceVec::from_real_imag(client, &ds.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(), &zero_im).unwrap();
        let zdl = ComplexDeviceVec::from_real_imag(client, &dl.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(), &zero_im).unwrap();
        let zd_im: Vec<f64> = (0..total).map(|_| 0.4 * lcg(&mut seed)).collect();
        let zd = ComplexDeviceVec::from_real_imag(
            client,
            &d.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &zd_im.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let zdu = ComplexDeviceVec::from_real_imag(client, &du.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(), &zero_im).unwrap();
        let zdw = ComplexDeviceVec::from_real_imag(client, &dw.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(), &zero_im).unwrap();
        let xi_true: Vec<f64> = (0..total).map(|_| lcg(&mut seed)).collect();
        let mut zbr = vec![0.0; total];
        let mut zbi = vec![0.0; total];
        for b in 0..batch {
            let off = b * m;
            for i in 0..m {
                let mut sr = d[off + i] * x_true[off + i] - zd_im[off + i] * xi_true[off + i];
                let mut si = d[off + i] * xi_true[off + i] + zd_im[off + i] * x_true[off + i];
                if i >= 2 {
                    sr += ds[off + i] * x_true[off + i - 2];
                    si += ds[off + i] * xi_true[off + i - 2];
                }
                if i >= 1 {
                    sr += dl[off + i] * x_true[off + i - 1];
                    si += dl[off + i] * xi_true[off + i - 1];
                }
                if i + 1 < m {
                    sr += du[off + i] * x_true[off + i + 1];
                    si += du[off + i] * xi_true[off + i + 1];
                }
                if i + 2 < m {
                    sr += dw[off + i] * x_true[off + i + 2];
                    si += dw[off + i] * xi_true[off + i + 2];
                }
                zbr[off + i] = sr;
                zbi[off + i] = si;
            }
        }
        let mut zx = ComplexDeviceVec::from_real_imag(
            client,
            &zbr.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            &zbi.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        zgpsv_strided_batch(client, m, &zds, &zdl, &zd, &zdu, &zdw, &mut zx, batch, m).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, zx.re()), &x_true) < tol, "zgpsv_strided_batch re failed");
        assert!(rel_err_slice(&vec_to_f64(client, zx.im()), &xi_true) < tol, "zgpsv_strided_batch im failed");
    }
}

// ============================================================================
// Pillar 4: cuDSS Diagnostics, Shifted Refactor, IR & Takahashi Selected Inv
// ============================================================================

fn check_pillar4_cudss_diagnostics_shift_ir_takahashi<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };
    let mut seed = 0x1504_u64;

    // --- 4A. SparseCholesky: diagnostics, logdet, shifted, IR, Takahashi selected_diag_inv ---
    {
        let (n, rp, ci, vals) = build_2d_spd_grid(6, 6, 1.25);
        let (ref_sign, ref_logdet, ref_inv_diag) = dense_lu_reference(n, &rp, &ci, &vals);
        let a = CsrMatrix::from_host(
            client,
            n,
            n,
            &rp,
            &ci,
            &vals.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut chol = SparseCholesky::analyze_csr(client, &a, Ordering::Amd).unwrap();
        let est = chol.memory_estimates();
        assert!(est.factor_bytes > 0 && est.device_bytes >= est.factor_bytes);
        assert!(chol.factor_nnz() >= n);
        assert_eq!(chol.perm().len(), n);
        assert_eq!(chol.inv_perm().len(), n);

        chol.factorize(client, &a).unwrap();

        let diag = vec_to_f64(client, &chol.extract_diag(client).unwrap());
        assert_eq!(diag.len(), n);
        assert!(diag.iter().all(|&d| d > 0.0));

        let ld = chol.logdet(client).unwrap();
        assert_eq!(ld.sign, ref_sign);
        assert!(
            (ld.log_abs_det - ref_logdet).abs() < tol * (1.0 + ref_logdet.abs()),
            "SparseCholesky::logdet got={} expected={}",
            ld.log_abs_det,
            ref_logdet
        );

        // Takahashi selected_diag_inv vs exact dense A^{-1} diagonal!
        let got_inv_diag = vec_to_f64(client, &chol.selected_diag_inv(client).unwrap());
        assert!(
            rel_err_slice(&got_inv_diag, &ref_inv_diag) < tol,
            "SparseCholesky::selected_diag_inv failed: err={:.3e}",
            rel_err_slice(&got_inv_diag, &ref_inv_diag)
        );

        // solve_refined & solve_mat_refined
        let x_true: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let b_host = csr_matvec_host(n, &rp, &ci, &vals, &x_true);
        let b_dev = DeviceVec::from_slice(client, &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let mut x_dev = DeviceVec::zeros(client, n);
        let rep = chol
            .solve_refined(client, &a, &b_dev, &mut x_dev, &IrConfig::default())
            .unwrap();
        assert!(rep.final_rel_residual < tol, "Cholesky solve_refined residual={:.3e}", rep.final_rel_residual);
        assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol);

        let nrhs = 3usize;
        let xm_true: Vec<f64> = (0..n * nrhs).map(|_| lcg(&mut seed)).collect();
        let xm_dev = DenseMatrix::from_col_major(
            client,
            n,
            nrhs,
            &xm_true.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut bm_dev = DenseMatrix::zeros(client, n, nrhs);
        csr_spmm(client, Transpose::NoTrans, F::from_f64(1.0), &a, &xm_dev, F::from_f64(0.0), &mut bm_dev).unwrap();
        let mut xm_out = DenseMatrix::zeros(client, n, nrhs);
        let mrep = chol
            .solve_mat_refined(client, &a, &bm_dev, &mut xm_out, &IrConfig::default())
            .unwrap();
        assert!(mrep.final_rel_residual < tol);
        assert!(rel_err_slice(&dense_to_f64(client, &xm_out), &xm_true) < tol);

        // factorize_shifted(A + sigma * I) without mutating A!
        let sigma = 2.5;
        chol.factorize_shifted(client, &a, F::from_f64(sigma)).unwrap();
        let b_shifted: Vec<f64> = (0..n).map(|i| b_host[i] + sigma * x_true[i]).collect();
        let bs_dev = DeviceVec::from_slice(client, &b_shifted.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        chol.solve(client, &bs_dev, &mut x_dev).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol, "factorize_shifted failed");

        // factorize_shifted_diag(A + diag(d))
        let d_shift: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * (i as f64)).collect();
        let d_shift_dev = DeviceVec::from_slice(client, &d_shift.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        chol.factorize_shifted_diag(client, &a, &d_shift_dev).unwrap();
        let b_dshifted: Vec<f64> = (0..n).map(|i| b_host[i] + d_shift[i] * x_true[i]).collect();
        let bds_dev = DeviceVec::from_slice(client, &b_dshifted.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        chol.solve(client, &bds_dev, &mut x_dev).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol, "factorize_shifted_diag failed");

        // Verify original `a` was NOT mutated
        let (_, _, a_vals_after) = a.to_host(client).unwrap();
        let a_after_f64: Vec<f64> = a_vals_after.into_iter().map(TestFloat::to_f64_val).collect();
        assert!(max_abs_diff(&a_after_f64, &vals) < tol, "factorize_shifted mutated input A!");
    }

    // --- 4B. SparseLdlt: indefinite symmetric (triggers 2x2 BK pivots + equilibration), logdet, Takahashi selected_diag_inv, shifted, IR ---
    {
        let (n, rp, ci, mut vals) = build_2d_spd_grid(5, 5, 0.0);
        // Make strongly indefinite with some tiny/zero diagonals to force 2x2 Bunch-Kaufman pivots!
        for i in 0..n {
            for k in (rp[i] as usize)..(rp[i + 1] as usize) {
                if ci[k] as usize == i {
                    vals[k] = match i % 5 {
                        0 => 0.0,
                        1 => -3.5,
                        2 => 2.5,
                        3 => -1.5,
                        _ => 4.2,
                    };
                }
            }
        }
        let (ref_sign, ref_logdet, ref_inv_diag) = dense_lu_reference(n, &rp, &ci, &vals);
        let a = CsrMatrix::from_host(
            client,
            n,
            n,
            &rp,
            &ci,
            &vals.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let cfg = LdltConfig {
            equilibration: libresparse::EquilibrationMethod::RuizInf,
            ..Default::default()
        };
        let mut ldlt = SparseLdlt::analyze_csr_with_config(client, &a, Ordering::Amd, cfg).unwrap();
        assert!(ldlt.memory_estimates().factor_bytes > 0);
        assert!(ldlt.factor_nnz() >= n);
        let _inertia = ldlt.factorize(client, &a).unwrap();

        let ld = ldlt.logdet(client).unwrap();
        assert_eq!(ld.sign, ref_sign, "SparseLdlt::logdet sign mismatch");
        assert!(
            (ld.log_abs_det - ref_logdet).abs() < tol * (1.0 + ref_logdet.abs()),
            "SparseLdlt::logdet got={} expected={}",
            ld.log_abs_det,
            ref_logdet
        );

        let got_inv_diag = vec_to_f64(client, &ldlt.selected_diag_inv(client).unwrap());
        assert!(
            rel_err_slice(&got_inv_diag, &ref_inv_diag) < tol * 10.0,
            "SparseLdlt::selected_diag_inv (with 2x2 BK + equilibration) failed: err={:.3e}",
            rel_err_slice(&got_inv_diag, &ref_inv_diag)
        );

        let x_true: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let b_host = csr_matvec_host(n, &rp, &ci, &vals, &x_true);
        let b_dev = DeviceVec::from_slice(client, &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let mut x_dev = DeviceVec::zeros(client, n);
        let rep = ldlt
            .solve_refined(client, &a, &b_dev, &mut x_dev, &IrConfig::default())
            .unwrap();
        assert!(rep.final_rel_residual < tol * 10.0);
        assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol * 10.0);

        let sigma = 1.75;
        ldlt.factorize_shifted(client, &a, F::from_f64(sigma)).unwrap();
        let b_sh: Vec<f64> = (0..n).map(|i| b_host[i] + sigma * x_true[i]).collect();
        let bsh_dev = DeviceVec::from_slice(client, &b_sh.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        ldlt.solve(client, &bsh_dev, &mut x_dev).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol * 10.0);
    }

    // --- 4C. SparseLu: unsymmetric diagnostics, logdet (with equilibration & partial pivots), shifted, IR ---
    {
        let (n, rp, ci, mut vals) = build_2d_spd_grid(5, 5, 1.0);
        for i in 0..n {
            for k in (rp[i] as usize)..(rp[i + 1] as usize) {
                let c = ci[k] as usize;
                if c > i {
                    vals[k] = -1.6;
                } else if c < i {
                    vals[k] = 0.7;
                } else if i % 3 == 0 {
                    vals[k] = -vals[k];
                }
            }
        }
        let (ref_sign, ref_logdet, _) = dense_lu_reference(n, &rp, &ci, &vals);
        let a = CsrMatrix::from_host(
            client,
            n,
            n,
            &rp,
            &ci,
            &vals.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let cfg = SparseLuConfig {
            equilibration: libresparse::EquilibrationMethod::RuizInf,
            ..Default::default()
        };
        let mut lu = SparseLu::analyze_csr_with_config(client, &a, &cfg).unwrap();
        assert!(lu.memory_estimates().factor_bytes > 0);
        assert!(lu.factor_nnz() >= n);
        assert_eq!(lu.row_perm().len(), n);
        assert_eq!(lu.col_perm().len(), n);
        lu.factorize(client, &a).unwrap();

        let _u_diag = lu.extract_diag(client).unwrap();
        let ld = lu.logdet(client).unwrap();
        assert_eq!(ld.sign, ref_sign, "SparseLu::logdet sign mismatch");
        assert!(
            (ld.log_abs_det - ref_logdet).abs() < tol * (1.0 + ref_logdet.abs()),
            "SparseLu::logdet got={} expected={}",
            ld.log_abs_det,
            ref_logdet
        );

        let x_true: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let b_host = csr_matvec_host(n, &rp, &ci, &vals, &x_true);
        let b_dev = DeviceVec::from_slice(client, &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        let mut x_dev = DeviceVec::zeros(client, n);
        let rep = lu
            .solve_refined(client, &a, &b_dev, &mut x_dev, &IrConfig::default())
            .unwrap();
        assert!(rep.final_rel_residual < tol * 10.0);
        assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol * 10.0);

        let sigma = 2.0;
        lu.factorize_shifted(client, &a, F::from_f64(sigma)).unwrap();
        let b_sh: Vec<f64> = (0..n).map(|i| b_host[i] + sigma * x_true[i]).collect();
        let bsh_dev = DeviceVec::from_slice(client, &b_sh.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());
        lu.solve(client, &bsh_dev, &mut x_dev).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol * 10.0);
    }
}

// ============================================================================
// Pillar 5: Schur Complement Mode, Batched Direct Solvers & Hybrid Out-of-Core
// ============================================================================

fn check_pillar5_schur_batched_hybrid<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };
    let mut seed = 0x1505_u64;

    // --- 5A. SparseSchurSolver across Cholesky, Ldlt, Lu ---
    {
        let (n, rp, ci, vals) = build_2d_spd_grid(6, 6, 1.5);
        let a = CsrMatrix::from_host(
            client,
            n,
            n,
            &rp,
            &ci,
            &vals.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        // Choose boundary / interface Schur DOFs (non-contiguous indices!)
        let schur_idx: Vec<usize> = vec![0, 5, 11, 17, 23, 29, 30, 35];
        let x_true: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let b_host = csr_matvec_host(n, &rp, &ci, &vals, &x_true);
        let b_dev = DeviceVec::from_slice(client, &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());

        for &kind in &[SchurFactorKind::Cholesky, SchurFactorKind::Ldlt, SchurFactorKind::Lu] {
            let mut schur =
                SparseSchurSolver::analyze(client, &a, &schur_idx, kind, Ordering::Amd).unwrap();
            schur.factorize(client, &a).unwrap();

            let s_dense = schur.schur_complement_dense().unwrap();
            let s_csr = schur.schur_complement_csr(client, F::from_f64(0.0)).unwrap();
            let s_from_csr = csr_to_dense(client, &s_csr).unwrap();
            assert!(
                max_abs_diff(&dense_to_f64(client, s_dense), &dense_to_f64(client, &s_from_csr)) < tol,
                "schur_complement_csr != schur_complement_dense for {kind:?}"
            );

            // Split substructuring solve:
            //   1) rhs_s = b_2 - A_{21} A_{11}^{-1} b_1
            //   2) S * x_2 = rhs_s
            //   3) x_1 = A_{11}^{-1} (b_1 - A_{12} x_2) -> full x
            let s_host = s_dense.to_col_major_vec(client).unwrap();
            let mut x_s = schur.forward_eliminate(client, &b_dev).unwrap();
            let mut s_copy =
                DenseMatrix::from_col_major(client, schur_idx.len(), schur_idx.len(), &s_host)
                    .unwrap();
            lu_solve(client, &mut s_copy, &mut x_s).unwrap();
            let mut x_full = DeviceVec::zeros(client, n);
            schur.back_substitute(client, &b_dev, &x_s, &mut x_full).unwrap();

            assert!(
                rel_err_slice(&vec_to_f64(client, &x_full), &x_true) < tol,
                "SparseSchurSolver ({kind:?}) split solve failed: err={:.3e}",
                rel_err_slice(&vec_to_f64(client, &x_full), &x_true)
            );
        }
    }

    // --- 5B. BatchedSparseCholesky (GPU-uniform + packed fast path + non-uniform), BatchedSparseLdlt, BatchedSparseLu ---
    {
        let (n, rp, ci, base_vals) = build_2d_spd_grid(6, 6, 1.0);
        let batch = 16usize;
        let nnz = base_vals.len();

        let mut matrices = Vec::with_capacity(batch);
        let mut rhs_vecs = Vec::with_capacity(batch);
        let mut x_trues = Vec::with_capacity(batch);
        let mut packed_vals_h = Vec::with_capacity(batch * nnz);
        let mut packed_rhs_h = Vec::with_capacity(batch * n);

        for b in 0..batch {
            let shift = 0.5 + 0.35 * (b as f64);
            let mut v = base_vals.clone();
            for i in 0..n {
                for k in (rp[i] as usize)..(rp[i + 1] as usize) {
                    if ci[k] as usize == i {
                        v[k] += shift;
                    }
                }
            }
            let vf: Vec<F> = v.iter().map(|&x| F::from_f64(x)).collect();
            packed_vals_h.extend_from_slice(&vf);
            matrices.push(CsrMatrix::from_host(client, n, n, &rp, &ci, &vf).unwrap());

            let xt: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
            let bh = csr_matvec_host(n, &rp, &ci, &v, &xt);
            let bf: Vec<F> = bh.iter().map(|&x| F::from_f64(x)).collect();
            packed_rhs_h.extend_from_slice(&bf);
            rhs_vecs.push(DeviceVec::from_slice(client, &bf));
            x_trues.push(xt);
        }

        let mat_refs: Vec<&CsrMatrix<R, F>> = matrices.iter().collect();
        let rhs_refs: Vec<&DeviceVec<R, F>> = rhs_vecs.iter().collect();
        let mut bchol = BatchedSparseCholesky::analyze_uniform(client, &matrices[0], batch, Ordering::Amd).unwrap();
        assert!(
            bchol.is_gpu_uniform_batched(),
            "6x6 2D grid should use true GPU-uniform batched kernel path"
        );
        bchol.factorize_batch(client, &mat_refs).unwrap();
        let mut x_outs: Vec<DeviceVec<R, F>> = (0..batch).map(|_| DeviceVec::zeros(client, n)).collect();
        let mut x_mut_refs: Vec<&mut DeviceVec<R, F>> = x_outs.iter_mut().collect();
        bchol.solve_batch(client, &rhs_refs, &mut x_mut_refs).unwrap();
        for b in 0..batch {
            let got = vec_to_f64(client, &x_outs[b]);
            assert!(
                rel_err_slice(&got, &x_trues[b]) < tol,
                "BatchedSparseCholesky uniform batch[{b}] failed: err={:.3e}",
                rel_err_slice(&got, &x_trues[b])
            );
        }

        // Packed fast-path (zero per-system copy loops)
        let packed_vals = DeviceVec::from_slice(client, &packed_vals_h);
        let packed_rhs = DeviceVec::from_slice(client, &packed_rhs_h);
        let mut packed_x = DeviceVec::zeros(client, batch * n);
        bchol.factorize_packed_values(client, &packed_vals).unwrap();
        bchol.solve_packed(client, &packed_rhs, &mut packed_x).unwrap();
        let got_packed = vec_to_f64(client, &packed_x);
        for b in 0..batch {
            assert!(
                rel_err_slice(&got_packed[b * n..(b + 1) * n], &x_trues[b]) < tol,
                "BatchedSparseCholesky packed batch[{b}] failed"
            );
        }

        // Non-uniform batch (different sizes: 4x4 grid + 6x6 grid)
        let (n2, rp2, ci2, v2) = build_2d_spd_grid(4, 4, 2.0);
        let m2 = CsrMatrix::from_host(
            client,
            n2,
            n2,
            &rp2,
            &ci2,
            &v2.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>(),
        )
        .unwrap();
        let xt2: Vec<f64> = (0..n2).map(|_| lcg(&mut seed)).collect();
        let b2 = DeviceVec::from_slice(
            client,
            &csr_matvec_host(n2, &rp2, &ci2, &v2, &xt2)
                .iter()
                .map(|&x| F::from_f64(x))
                .collect::<Vec<_>>(),
        );
        let mut nu_chol =
            BatchedSparseCholesky::analyze_non_uniform(client, &[&matrices[0], &m2], Ordering::Amd)
                .unwrap();
        nu_chol.factorize_batch(client, &[&matrices[0], &m2]).unwrap();
        let mut nu_x0 = DeviceVec::zeros(client, n);
        let mut nu_x1 = DeviceVec::zeros(client, n2);
        nu_chol
            .solve_batch(client, &[&rhs_vecs[0], &b2], &mut [&mut nu_x0, &mut nu_x1])
            .unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, &nu_x0), &x_trues[0]) < tol);
        assert!(rel_err_slice(&vec_to_f64(client, &nu_x1), &xt2) < tol);

        // BatchedSparseLdlt & BatchedSparseLu
        let mut bldlt = BatchedSparseLdlt::analyze_uniform(
            client,
            &matrices[0],
            4,
            Ordering::Amd,
            LdltConfig::default(),
        )
        .unwrap();
        let inertias = bldlt.factorize_batch(client, &mat_refs[..4]).unwrap();
        assert_eq!(inertias.len(), 4);
        let mut lx: Vec<DeviceVec<R, F>> = (0..4).map(|_| DeviceVec::zeros(client, n)).collect();
        let mut lx_refs: Vec<&mut DeviceVec<R, F>> = lx.iter_mut().collect();
        bldlt.solve_batch(client, &rhs_refs[..4], &mut lx_refs).unwrap();
        for b in 0..4 {
            assert!(rel_err_slice(&vec_to_f64(client, &lx[b]), &x_trues[b]) < tol);
        }

        let mut blu = BatchedSparseLu::analyze_uniform(
            client,
            &matrices[0],
            4,
            &SparseLuConfig::default(),
        )
        .unwrap();
        blu.factorize_batch(client, &mat_refs[..4]).unwrap();
        let mut lux: Vec<DeviceVec<R, F>> = (0..4).map(|_| DeviceVec::zeros(client, n)).collect();
        let mut lux_refs: Vec<&mut DeviceVec<R, F>> = lux.iter_mut().collect();
        blu.solve_batch(client, &rhs_refs[..4], &mut lux_refs).unwrap();
        for b in 0..4 {
            assert!(rel_err_slice(&vec_to_f64(client, &lux[b]), &x_trues[b]) < tol);
        }
    }

    // --- 5C. HybridSparseCholesky (InVram & Forced Out-of-Core Slab Streaming) ---
    {
        let (n, rp, ci, vals) = build_2d_spd_grid(12, 12, 0.5);
        let a = CsrMatrix::from_host(
            client,
            n,
            n,
            &rp,
            &ci,
            &vals.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
        )
        .unwrap();
        let x_true: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let b_host = csr_matvec_host(n, &rp, &ci, &vals, &x_true);
        let b_dev = DeviceVec::from_slice(client, &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>());

        // Forced OutOfCore with tiny VRAM budget (4 KiB)
        let ooc_cfg = HybridMemoryConfig {
            device_memory_limit_bytes: 4096,
            enable_hybrid_mode: true,
        };
        let mut hybrid =
            HybridSparseCholesky::analyze_csr(client, &a, Ordering::Amd, ooc_cfg).unwrap();
        let st = hybrid.stats();
        assert!(st.used_hybrid_mode, "Expected HybridSparseCholesky used_hybrid_mode == true");
        assert!(st.num_slabs >= 2, "Expected >= 2 host slabs, got {}", st.num_slabs);
        hybrid.factorize(client, &a).unwrap();
        let mut x_ooc = DeviceVec::zeros(client, n);
        hybrid.solve(client, &b_dev, &mut x_ooc).unwrap();
        assert!(
            rel_err_slice(&vec_to_f64(client, &x_ooc), &x_true) < tol,
            "HybridSparseCholesky OutOfCore solve failed: err={:.3e}",
            rel_err_slice(&vec_to_f64(client, &x_ooc), &x_true)
        );

        // InVram mode (large budget)
        let vram_cfg = HybridMemoryConfig {
            device_memory_limit_bytes: 256 * 1024 * 1024,
            enable_hybrid_mode: true,
        };
        let mut invram =
            HybridSparseCholesky::analyze_csr(client, &a, Ordering::Amd, vram_cfg).unwrap();
        assert!(!invram.stats().used_hybrid_mode);
        invram.factorize(client, &a).unwrap();
        let mut x_vram = DeviceVec::zeros(client, n);
        invram.solve(client, &b_dev, &mut x_vram).unwrap();
        assert!(rel_err_slice(&vec_to_f64(client, &x_vram), &x_true) < tol);
    }
}

// ============================================================================
// Multi-Backend Test Harness (CUDA, WGPU-SPIRV, WGPU/WGSL)
// ============================================================================

#[cfg(feature = "wgpu")]
fn shared_wgpu_client() -> ComputeClient<cubecl::wgpu::WgpuRuntime> {
    cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::default())
}

macro_rules! tier15_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn pillar1_spvec_spsm_sddmm() {
                let client = $get_client;
                check_pillar1_spvec_spsm_sddmm::<$runtime, $float>(&client);
            }

            #[test]
            fn pillar2_formats_and_complex_parity() {
                let client = $get_client;
                check_pillar2_formats_and_complex_parity::<$runtime, $float>(&client);
            }

            #[test]
            fn pillar3_banded_solvers() {
                let client = $get_client;
                check_pillar3_banded_solvers::<$runtime, $float>(&client);
            }

            #[test]
            fn pillar4_cudss_diagnostics_shift_ir_takahashi() {
                let client = $get_client;
                check_pillar4_cudss_diagnostics_shift_ir_takahashi::<$runtime, $float>(&client);
            }

            #[test]
            fn pillar5_schur_batched_hybrid() {
                let client = $get_client;
                check_pillar5_schur_batched_hybrid::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
tier15_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f64
);

#[cfg(feature = "cuda")]
tier15_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f32
);

#[cfg(feature = "wgpu-spirv")]
tier15_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    shared_wgpu_client(),
    f64
);

#[cfg(feature = "wgpu")]
tier15_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    shared_wgpu_client(),
    f32
);
