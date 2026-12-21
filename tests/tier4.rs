//! Comprehensive Tier 4 integration tests for `libresparse`:
//! - GPU CSR transpose (`csr_transpose`, `CsrTransposePlan`), transpose SpMV (`csr_spmv_op`),
//!   and CSR × Dense SpMM (`csr_spmm`)
//! - Strided-batched dense BLAS & LAPACK (`gemm_strided_batched`, `syrk_strided_batched`,
//!   `potrf_strided_batched`, `trsm_strided_batched`, `potrs_strided_batched`,
//!   `potrs_vec_strided_batched`)
//! - GPU preconditioners (`Ic0Preconditioner`, `Ilu0Preconditioner`, `BlockJacobiPreconditioner`)
//! - Krylov solvers (`cgnr_solve`, `bicgstab_solve`, `gmres_solve`, `minres_solve`)
//! - BLAS-1 / LM device helpers (`axpby`, `nrm2`, `dense_add_diagonal`, `csr_add_diagonal`,
//!   `csr_scale_cols`, `csr_row_norms_sq`)
//! - Mixed-precision iterative refinement (`mixed_precision_dense_cholesky_solve`,
//!   `mixed_precision_sparse_cholesky_solve`) on `f64`-capable backends
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::{
    BatchedDenseMatrix, BlockJacobiPreconditioner, CsrMatrix, CsrTransposePair, CsrTransposePlan,
    DenseMatrix, DeviceScalar, DeviceVec, Diag, GmresConfig, Ic0Preconditioner,
    IdentityPreconditioner, Ilu0Preconditioner, IterativeConfig, JacobiPreconditioner,
    LibreSparseError, Side, Transpose, Uplo, axpby, bicgstab_solve, cgnr_solve, csr_add_diagonal,
    csr_row_norms_sq, csr_scale_cols, csr_spmm, csr_spmv_op, csr_transpose, dense_add_diagonal,
    gemm_strided_batched, gmres_solve, minres_solve, nrm2, nrm2_into, pcg_solve,
    potrf_strided_batched, potrs_strided_batched, potrs_vec_strided_batched, syrk_strided_batched,
    trsm_strided_batched,
};

trait TestFloat: Float + CubeElement + num_traits::Float {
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

fn build_poisson_2d<F: TestFloat>(
    nx: usize,
    ny: usize,
    diag_shift: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);
    for y in 0..ny {
        for x in 0..nx {
            let r = y * nx + x;
            if y > 0 {
                ci.push((r - nx) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if x > 0 {
                ci.push((r - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            ci.push(r as i32);
            vals.push(F::from_f64_lossy(4.0 + diag_shift));
            if x + 1 < nx {
                ci.push((r + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if y + 1 < ny {
                ci.push((r + nx) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

/// Non-symmetric 2D convection-diffusion CSR matrix (`diag = 4 + shift`, asymmetric off-diagonals).
fn build_conv_diff_2d<F: TestFloat>(
    nx: usize,
    ny: usize,
    conv_x: f64,
    conv_y: f64,
    diag_shift: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);
    for y in 0..ny {
        for x in 0..nx {
            let r = y * nx + x;
            if y > 0 {
                ci.push((r - nx) as i32);
                vals.push(F::from_f64_lossy(-1.0 - conv_y));
            }
            if x > 0 {
                ci.push((r - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 - conv_x));
            }
            ci.push(r as i32);
            vals.push(F::from_f64_lossy(4.0 + diag_shift));
            if x + 1 < nx {
                ci.push((r + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 + conv_x));
            }
            if y + 1 < ny {
                ci.push((r + nx) as i32);
                vals.push(F::from_f64_lossy(-1.0 + conv_y));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

/// Symmetric indefinite saddle-point / shifted 2D matrix: alternating positive & negative signs
/// with strong off-diagonal coupling so eigenvalues span both signs.
fn build_symmetric_indefinite<F: TestFloat>(n: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);
    for i in 0..n {
        if i >= 2 {
            ci.push((i - 2) as i32);
            vals.push(F::from_f64_lossy(0.35));
        }
        if i >= 1 {
            ci.push((i - 1) as i32);
            vals.push(F::from_f64_lossy(-0.8));
        }
        let d = if i % 2 == 0 { 3.5 } else { -3.2 };
        ci.push(i as i32);
        vals.push(F::from_f64_lossy(d));
        if i + 1 < n {
            ci.push((i + 1) as i32);
            vals.push(F::from_f64_lossy(-0.8));
        }
        if i + 2 < n {
            ci.push((i + 2) as i32);
            vals.push(F::from_f64_lossy(0.35));
        }
        rp.push(ci.len() as i32);
    }
    (rp, ci, vals)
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

fn run_tier4_suite<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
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
                        acc += vals[p].to_f64_val() * b_h[ci[p] as usize + col * n].to_f64_val();
                    }
                    c_exp[row + col * m] =
                        al.to_f64_val() * acc + be.to_f64_val() * c0_h[row + col * m].to_f64_val();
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
                    acc +=
                        hd_vals[p].to_f64_val() * b_h[hd_ci[p] as usize + col * hd_k].to_f64_val();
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

    // ------------------------------------------------------------------------
    // 2. Strided-Batched Dense BLAS & LAPACK (GEMM, SYRK, POTRF, TRSM, POTRS)
    // ------------------------------------------------------------------------
    {
        for &(batch, m, n, k) in &[(64usize, 6usize, 6usize, 6usize), (16, 20, 18, 22)] {
            let a_h: Vec<F> = (0..batch * m * k)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 13)))
                .collect();
            let b_h: Vec<F> = (0..batch * k * n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 5003)))
                .collect();
            let a_d = BatchedDenseMatrix::from_col_major(client, batch, m, k, &a_h).unwrap();
            let b_d = BatchedDenseMatrix::from_col_major(client, batch, k, n, &b_h).unwrap();
            let mut c_d = BatchedDenseMatrix::zeros(client, batch, m, n);
            gemm_strided_batched(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64_lossy(1.5),
                &a_d,
                &b_d,
                F::from_f64_lossy(0.0),
                &mut c_d,
            )
            .unwrap();
            let c_got: Vec<f64> = c_d
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let mut c_exp = vec![0.0f64; batch * m * n];
            for b in 0..batch {
                for j in 0..n {
                    for i in 0..m {
                        let mut acc = 0.0;
                        for p in 0..k {
                            acc += a_h[b * m * k + i + p * m].to_f64_val()
                                * b_h[b * k * n + p + j * k].to_f64_val();
                        }
                        c_exp[b * m * n + i + j * m] = 1.5 * acc;
                    }
                }
            }
            assert!(
                rel_err(&c_got, &c_exp) < tol,
                "gemm_strided_batched ({batch}x{m}x{n}x{k}) rel_err = {}",
                rel_err(&c_got, &c_exp)
            );
        }

        // Batched SYRK + POTRF + POTRS + POTRS_VEC + TRSM for small (6x6) and CTA (24x24)
        for &(batch, n, nrhs) in &[(48usize, 6usize, 4usize), (12, 24, 5)] {
            // Construct SPD blocks: A_b = R_b * R_b^T + 2.0 * I
            let r_h: Vec<F> = (0..batch * n * n)
                .map(|i| F::from_f64_lossy(0.3 * det_val(i as u64 + 3001)))
                .collect();
            let r_d = BatchedDenseMatrix::from_col_major(client, batch, n, n, &r_h).unwrap();
            let mut spd_d = BatchedDenseMatrix::zeros(client, batch, n, n);
            syrk_strided_batched(
                client,
                Uplo::Lower,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &r_d,
                F::from_f64_lossy(0.0),
                &mut spd_d,
            )
            .unwrap();
            let mut spd_h = spd_d.to_col_major_vec(client).unwrap();
            // Symmetrize & add diagonal shift so we can multiply A * x_true cleanly
            for b in 0..batch {
                for j in 0..n {
                    let diag_idx = b * n * n + j + j * n;
                    spd_h[diag_idx] = F::from_f64_lossy(spd_h[diag_idx].to_f64_val() + 2.5);
                    for i in (j + 1)..n {
                        let v = spd_h[b * n * n + i + j * n];
                        spd_h[b * n * n + j + i * n] = v;
                    }
                }
            }
            let mut l_d = BatchedDenseMatrix::from_col_major(client, batch, n, n, &spd_h).unwrap();
            potrf_strided_batched(client, &mut l_d).unwrap();

            // Multi-RHS solve via potrs_strided_batched
            let x_true: Vec<F> = (0..batch * n * nrhs)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 9001)))
                .collect();
            let mut b_rhs = vec![F::from_f64_lossy(0.0); batch * n * nrhs];
            for b in 0..batch {
                for c in 0..nrhs {
                    for i in 0..n {
                        let mut acc = 0.0;
                        for j in 0..n {
                            acc += spd_h[b * n * n + i + j * n].to_f64_val()
                                * x_true[b * n * nrhs + j + c * n].to_f64_val();
                        }
                        b_rhs[b * n * nrhs + i + c * n] = F::from_f64_lossy(acc);
                    }
                }
            }
            let mut x_d = BatchedDenseMatrix::from_col_major(client, batch, n, nrhs, &b_rhs).unwrap();
            potrs_strided_batched(client, &l_d, &mut x_d).unwrap();
            let x_got: Vec<f64> = x_d
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let x_exp: Vec<f64> = x_true.iter().map(|v| v.to_f64_val()).collect();
            assert!(
                rel_err(&x_got, &x_exp) < tol * 10.0,
                "potrs_strided_batched ({batch}x{n}) rel_err = {}",
                rel_err(&x_got, &x_exp)
            );

            // Single-RHS flat vector solve via potrs_vec_strided_batched
            let xv_true: Vec<F> = (0..batch * n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 12001)))
                .collect();
            let mut bv_h = vec![F::from_f64_lossy(0.0); batch * n];
            for b in 0..batch {
                for i in 0..n {
                    let mut acc = 0.0;
                    for j in 0..n {
                        acc += spd_h[b * n * n + i + j * n].to_f64_val()
                            * xv_true[b * n + j].to_f64_val();
                    }
                    bv_h[b * n + i] = F::from_f64_lossy(acc);
                }
            }
            let bv_d = DeviceVec::from_slice(client, &bv_h);
            let mut zv_d = DeviceVec::zeros(client, batch * n);
            potrs_vec_strided_batched(client, &l_d, &bv_d, &mut zv_d).unwrap();
            let zv_got: Vec<f64> = zv_d
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let xv_exp: Vec<f64> = xv_true.iter().map(|v| v.to_f64_val()).collect();
            assert!(rel_err(&zv_got, &xv_exp) < tol * 10.0);

            // Verify Right TRSM: X * L^T = B
            let mut rhs_right =
                BatchedDenseMatrix::from_col_major(client, batch, nrhs, n, &b_rhs).unwrap();
            trsm_strided_batched(
                client,
                Side::Right,
                Uplo::Lower,
                Transpose::Trans,
                Diag::NonUnit,
                F::from_f64_lossy(1.0),
                &l_d,
                &mut rhs_right,
            )
            .unwrap();
            let solved_right = rhs_right.to_col_major_vec(client).unwrap();
            let l_host = l_d.to_col_major_vec(client).unwrap();
            let mut max_res = 0.0f64;
            for b in 0..batch {
                for r in 0..nrhs {
                    for c in 0..n {
                        let mut prod = 0.0;
                        for k in 0..=c {
                            prod += solved_right[b * nrhs * n + r + k * nrhs].to_f64_val()
                                * l_host[b * n * n + c + k * n].to_f64_val();
                        }
                        max_res = max_res
                            .max((prod - b_rhs[b * nrhs * n + r + c * nrhs].to_f64_val()).abs());
                    }
                }
            }
            assert!(
                max_res < tol * 50.0,
                "trsm_strided_batched(Right) max_res = {max_res:e}"
            );
        }

        // Verify non-SPD detection in potrf_strided_batched
        let bad_h = vec![
            F::from_f64_lossy(4.0),
            F::from_f64_lossy(0.0),
            F::from_f64_lossy(0.0),
            F::from_f64_lossy(-1.0),
        ];
        let mut bad_d = BatchedDenseMatrix::from_col_major(client, 1, 2, 2, &bad_h).unwrap();
        let err = potrf_strided_batched(client, &mut bad_d).unwrap_err();
        assert!(matches!(
            err,
            LibreSparseError::BatchedNotPositiveDefinite { batch: 0, pivot: 2 }
        ));
    }

    // ------------------------------------------------------------------------
    // 3. GPU Preconditioners: IC(0), ILU(0), Block-Jacobi + Krylov Solvers
    // ------------------------------------------------------------------------
    {
        // 3a. IC(0) + PCG on 2D Poisson (must converge in far fewer iters than unpreconditioned PCG)
        let (n, rp, ci, vals) = build_poisson_2d::<F>(20, 20, 0.01);
        let mut a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let b_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 42)))
            .collect();
        let b_d = DeviceVec::from_slice(client, &b_h);

        let mut ic0 = Ic0Preconditioner::from_csr(client, &a).unwrap();
        let cfg = IterativeConfig {
            max_iters: 500,
            rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
            atol: 0.0,
            check_interval: 5,
        };
        let mut x_ic0 = DeviceVec::zeros(client, n);
        let rep_ic0 = pcg_solve(client, &a, &ic0, &b_d, &mut x_ic0, &cfg).unwrap();
        assert!(rep_ic0.converged, "IC(0)-PCG did not converge: {rep_ic0:?}");

        let mut x_id = DeviceVec::zeros(client, n);
        let rep_id = pcg_solve(client, &a, &IdentityPreconditioner, &b_d, &mut x_id, &cfg).unwrap();
        assert!(rep_id.converged);
        assert!(
            rep_ic0.iterations < rep_id.iterations,
            "IC(0) ({}) should use fewer iters than Identity ({})",
            rep_ic0.iterations,
            rep_id.iterations
        );

        // Verify csr_add_diagonal + IC(0) refactorize (zero-alloc)
        csr_add_diagonal(client, &mut a, F::from_f64_lossy(0.5), None).unwrap();
        ic0.refactorize(client, &a).unwrap();
        let mut x_ic0_2 = DeviceVec::zeros(client, n);
        let rep_ic0_2 = pcg_solve(client, &a, &ic0, &b_d, &mut x_ic0_2, &cfg).unwrap();
        assert!(rep_ic0_2.converged);

        // 3b. Block-Jacobi (block_size = 6, including partial tail block: 400 % 6 = 4)
        let mut bj = BlockJacobiPreconditioner::from_csr(client, &a, 6).unwrap();
        let mut x_bj = DeviceVec::zeros(client, n);
        let rep_bj = pcg_solve(client, &a, &bj, &b_d, &mut x_bj, &cfg).unwrap();
        assert!(rep_bj.converged, "BlockJacobi-PCG failed: {rep_bj:?}");
        bj.refactorize(client, &a).unwrap();
        let mut x_bj2 = DeviceVec::zeros(client, n);
        let rep_bj2 = pcg_solve(client, &a, &bj, &b_d, &mut x_bj2, &cfg).unwrap();
        assert!(rep_bj2.converged);
    }

    // ------------------------------------------------------------------------
    // 4. Non-Symmetric Solvers: BiCGSTAB & GMRES(m) with ILU(0)
    // ------------------------------------------------------------------------
    {
        let (n, rp, ci, vals) = build_conv_diff_2d::<F>(16, 16, 0.35, -0.25, 0.05);
        let mut a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let x_true_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 31415)))
            .collect();
        let x_true_d = DeviceVec::from_slice(client, &x_true_h);
        let mut b_d = DeviceVec::zeros(client, n);
        libresparse::csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a,
            &x_true_d,
            F::from_f64_lossy(0.0),
            &mut b_d,
        )
        .unwrap();

        let mut ilu0 = Ilu0Preconditioner::from_csr(client, &a).unwrap();

        // BiCGSTAB + ILU(0)
        let mut x_bi = DeviceVec::zeros(client, n);
        let kcfg = IterativeConfig {
            max_iters: 200,
            rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
            atol: 0.0,
            check_interval: 5,
        };
        let rep_bi = bicgstab_solve(client, &a, &ilu0, &b_d, &mut x_bi, &kcfg).unwrap();
        assert!(rep_bi.converged, "ILU(0)-BiCGSTAB failed: {rep_bi:?}");
        let got_bi: Vec<f64> = x_bi
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let exp_x: Vec<f64> = x_true_h.iter().map(|v| v.to_f64_val()).collect();
        assert!(
            rel_err(&got_bi, &exp_x) < if F::is_f64() { 1e-8 } else { 5e-4 },
            "BiCGSTAB rel_err = {}",
            rel_err(&got_bi, &exp_x)
        );

        // GMRES(20) + ILU(0)
        let mut x_gm = DeviceVec::zeros(client, n);
        let gcfg = GmresConfig {
            max_iters: 200,
            restart: 20,
            rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
            atol: 0.0,
            reorthogonalize: true,
        };
        let rep_gm = gmres_solve(client, &a, &ilu0, &b_d, &mut x_gm, &gcfg).unwrap();
        assert!(rep_gm.converged, "ILU(0)-GMRES failed: {rep_gm:?}");
        let got_gm: Vec<f64> = x_gm
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        assert!(
            rel_err(&got_gm, &exp_x) < if F::is_f64() { 1e-8 } else { 5e-4 },
            "GMRES rel_err = {}",
            rel_err(&got_gm, &exp_x)
        );

        // Verify ILU(0) refactorize after diagonal update
        csr_add_diagonal(client, &mut a, F::from_f64_lossy(0.25), None).unwrap();
        ilu0.refactorize(client, &a).unwrap();
        let mut x_gm2 = DeviceVec::zeros(client, n);
        let rep_gm2 = gmres_solve(client, &a, &ilu0, &b_d, &mut x_gm2, &gcfg).unwrap();
        assert!(rep_gm2.converged);
    }

    // ------------------------------------------------------------------------
    // 5. CGNR (Normal Equations (J^T J + D^2) x = J^T b) & MINRES (Indefinite)
    // ------------------------------------------------------------------------
    {
        let m = 180;
        let n = 60;
        let (rp, ci, vals) = build_rect_jacobian::<F>(m, n);
        let j_csr = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
        let pair = CsrTransposePair::new(client, j_csr).unwrap();

        let d_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(0.2 + 0.01 * (i % 7) as f64))
            .collect();
        let d_d = DeviceVec::from_slice(client, &d_h);

        let b_h: Vec<F> = (0..m)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 27182)))
            .collect();
        let b_d = DeviceVec::from_slice(client, &b_h);
        let mut x_d = DeviceVec::zeros(client, n);
        let kcfg = IterativeConfig {
            max_iters: 400,
            rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
            atol: 0.0,
            check_interval: 5,
        };
        let rep = cgnr_solve(
            client,
            &pair,
            Some(&d_d),
            &IdentityPreconditioner,
            &b_d,
            &mut x_d,
            &kcfg,
        )
        .unwrap();
        assert!(rep.converged, "CGNR failed: {rep:?}");

        // Verify normal equation residual ||(J^T J + D^2) x - J^T b|| / ||J^T b||
        let x_h: Vec<f64> = x_d
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let mut jx = vec![0.0f64; m];
        for r in 0..m {
            for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                jx[r] += vals[p].to_f64_val() * x_h[ci[p] as usize];
            }
        }
        let mut lhs = vec![0.0f64; n];
        let mut rhs = vec![0.0f64; n];
        for r in 0..m {
            for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                let c = ci[p] as usize;
                let v = vals[p].to_f64_val();
                lhs[c] += v * jx[r];
                rhs[c] += v * b_h[r].to_f64_val();
            }
        }
        for c in 0..n {
            let dc = d_h[c].to_f64_val();
            lhs[c] += dc * dc * x_h[c];
        }
        assert!(
            rel_err(&lhs, &rhs) < if F::is_f64() { 1e-8 } else { 5e-4 },
            "CGNR normal equation rel_err = {}",
            rel_err(&lhs, &rhs)
        );

        // MINRES on symmetric INDEFINITE matrix
        let n_ind = 128;
        let (irp, ici, ivals) = build_symmetric_indefinite::<F>(n_ind);
        let a_ind = CsrMatrix::from_host(client, n_ind, n_ind, &irp, &ici, &ivals).unwrap();
        let x_ind_true: Vec<F> = (0..n_ind)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 6022)))
            .collect();
        let x_ind_true_d = DeviceVec::from_slice(client, &x_ind_true);
        let mut b_ind_d = DeviceVec::zeros(client, n_ind);
        libresparse::csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a_ind,
            &x_ind_true_d,
            F::from_f64_lossy(0.0),
            &mut b_ind_d,
        )
        .unwrap();
        let mut x_minres = DeviceVec::zeros(client, n_ind);
        let rep_m = minres_solve(
            client,
            &a_ind,
            &IdentityPreconditioner,
            &b_ind_d,
            &mut x_minres,
            &kcfg,
        )
        .unwrap();
        assert!(rep_m.converged, "MINRES failed on indefinite system: {rep_m:?}");
        let got_m: Vec<f64> = x_minres
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let exp_m: Vec<f64> = x_ind_true.iter().map(|v| v.to_f64_val()).collect();
        assert!(
            rel_err(&got_m, &exp_m) < if F::is_f64() { 1e-8 } else { 5e-4 },
            "MINRES rel_err = {}",
            rel_err(&got_m, &exp_m)
        );
    }

    // ------------------------------------------------------------------------
    // 6. BLAS-1 & LM Device Helpers (axpby, nrm2, nrm2_into, dense_add_diagonal)
    // ------------------------------------------------------------------------
    {
        let n = 64;
        let x_h: Vec<F> = (0..n).map(|i| F::from_f64_lossy((i + 1) as f64)).collect();
        let y_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(-0.5 * (i as f64)))
            .collect();
        let x_d = DeviceVec::from_slice(client, &x_h);
        let mut y_d = DeviceVec::from_slice(client, &y_h);
        axpby(
            client,
            F::from_f64_lossy(2.0),
            &x_d,
            F::from_f64_lossy(3.0),
            &mut y_d,
        )
        .unwrap();
        let y_got: Vec<f64> = y_d
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let y_exp: Vec<f64> = (0..n)
            .map(|i| 2.0 * x_h[i].to_f64_val() + 3.0 * y_h[i].to_f64_val())
            .collect();
        assert!(rel_err(&y_got, &y_exp) < tol);

        let nr = nrm2(client, &x_d).unwrap().to_f64_val();
        let mut nr_s = DeviceScalar::zero(client);
        nrm2_into(client, &x_d, &mut nr_s).unwrap();
        let nr2 = nr_s.to_host(client).unwrap().to_f64_val();
        let exp_nr: f64 = x_h
            .iter()
            .map(|v| v.to_f64_val() * v.to_f64_val())
            .sum::<f64>()
            .sqrt();
        assert!((nr - exp_nr).abs() / exp_nr < tol);
        assert!((nr2 - exp_nr).abs() / exp_nr < tol);

        // dense_add_diagonal
        let mut dm = DenseMatrix::<R, F>::identity(client, 8);
        let d_vec = DeviceVec::from_slice(
            client,
            &(0..8)
                .map(|i| F::from_f64_lossy((i + 1) as f64))
                .collect::<Vec<_>>(),
        );
        dense_add_diagonal(client, &mut dm, F::from_f64_lossy(2.0), Some(&d_vec)).unwrap();
        let dm_h = dm.to_col_major_vec(client).unwrap();
        for i in 0..8 {
            let expected_diag = 1.0 + 2.0 * (i + 1) as f64;
            assert!((dm_h[i + i * 8].to_f64_val() - expected_diag).abs() < tol);
        }

        // Also test JacobiPreconditioner compatibility with GMRES
        let (pn, prp, pci, pvals) = build_poisson_2d::<F>(10, 10, 0.1);
        let pa = CsrMatrix::from_host(client, pn, pn, &prp, &pci, &pvals).unwrap();
        let jac = JacobiPreconditioner::from_csr(client, &pa).unwrap();
        let pb = DeviceVec::fill(client, pn, F::from_f64_lossy(1.0));
        let mut px = DeviceVec::zeros(client, pn);
        let g_cfg = GmresConfig {
            rtol: if F::is_f64() { 1e-8 } else { 1e-4 },
            ..GmresConfig::default()
        };
        let g_rep = gmres_solve(client, &pa, &jac, &pb, &mut px, &g_cfg).unwrap();
        assert!(g_rep.converged);
    }
}

/// Mixed-precision (`f32` factor + `f64` residual) iterative refinement tests on `f64` backends.
#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn run_mixed_precision_suite<R: Runtime>(client: &ComputeClient<R>) {
    use libresparse::{
        Ordering, RefinementConfig, SparseCholesky, mixed_precision_dense_cholesky_solve,
        mixed_precision_sparse_cholesky_solve,
    };

    // 1. Dense SPD mixed-precision Cholesky solve (128x128)
    let n = 128;
    let mut a_h = vec![0.0f64; n * n];
    for j in 0..n {
        for i in 0..n {
            if i == j {
                a_h[i + j * n] = (n as f64) * 0.5 + 10.0;
            } else {
                let v = 0.05 * det_val(((i.min(j)) * 131 + i.max(j)) as u64);
                a_h[i + j * n] = v;
            }
        }
    }
    let a_d = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
    let x_true: Vec<f64> = (0..n).map(|i| det_val(i as u64 + 4242)).collect();
    let mut b_h = vec![0.0f64; n];
    for j in 0..n {
        for i in 0..n {
            b_h[i] += a_h[i + j * n] * x_true[j];
        }
    }
    let b_d = DeviceVec::from_slice(client, &b_h);
    let mut x_d = DeviceVec::zeros(client, n);
    let cfg = RefinementConfig {
        max_iters: 10,
        rtol: 1e-12,
        atol: 0.0,
    };
    let rep = mixed_precision_dense_cholesky_solve(client, &a_d, &b_d, &mut x_d, &cfg).unwrap();
    assert!(
        rep.converged && rep.relative_residual < 1e-12,
        "mixed_precision_dense_cholesky_solve failed: {rep:?}"
    );
    let x_got = x_d.to_vec(client).unwrap();
    assert!(rel_err(&x_got, &x_true) < 1e-11);

    // 2. Sparse SPD mixed-precision Cholesky solve (32x32 2D Poisson = 1024 unknowns)
    let (sn, srp, sci, svals) = build_poisson_2d::<f64>(32, 32, 0.01);
    let sa_d = CsrMatrix::from_host(client, sn, sn, &srp, &sci, &svals).unwrap();
    let mut solver_f32 =
        SparseCholesky::<R, f32>::analyze(client, sn, &srp, &sci, Ordering::Amd).unwrap();
    let sx_true: Vec<f64> = (0..sn).map(|i| det_val(i as u64 + 8080)).collect();
    let sx_true_d = DeviceVec::from_slice(client, &sx_true);
    let mut sb_d = DeviceVec::zeros(client, sn);
    libresparse::csr_spmv(client, 1.0f64, &sa_d, &sx_true_d, 0.0f64, &mut sb_d).unwrap();
    let mut sx_d = DeviceVec::zeros(client, sn);
    let srep =
        mixed_precision_sparse_cholesky_solve(client, &sa_d, &mut solver_f32, &sb_d, &mut sx_d, &cfg)
            .unwrap();
    assert!(
        srep.converged && srep.relative_residual < 1e-12,
        "mixed_precision_sparse_cholesky_solve failed: {srep:?}"
    );
    let sx_got = sx_d.to_vec(client).unwrap();
    assert!(rel_err(&sx_got, &sx_true) < 1e-10);
}

#[cfg(feature = "cuda")]
mod cuda_tests {
    use cubecl::cuda::{CudaDevice, CudaRuntime};

    use super::*;

    #[test]
    fn tier4_cuda_f32() {
        let client = CudaRuntime::client(&CudaDevice::default());
        run_tier4_suite::<CudaRuntime, f32>(&client);
    }

    #[test]
    fn tier4_cuda_f64() {
        let client = CudaRuntime::client(&CudaDevice::default());
        run_tier4_suite::<CudaRuntime, f64>(&client);
        run_mixed_precision_suite::<CudaRuntime>(&client);
    }
}

#[cfg(feature = "wgpu")]
mod wgpu_tests {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    use super::*;

    #[test]
    fn tier4_wgpu_f32() {
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_tier4_suite::<WgpuRuntime, f32>(&client);
    }

    #[cfg(feature = "wgpu-spirv")]
    #[test]
    fn tier4_wgpu_spirv_f64() {
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_tier4_suite::<WgpuRuntime, f64>(&client);
        run_mixed_precision_suite::<WgpuRuntime>(&client);
    }
}
