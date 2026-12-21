//! Comprehensive Tier 5 integration tests for `libresparse`:
//! - Upper-triangle dense Cholesky (`potrf_uplo`, `potrf_uplo_device_status`, `potrs_uplo`,
//!   `potrs_vec_uplo`) & triangular symmetric CSR ingestion (`CsrMatrix::from_symmetric_triangle`)
//! - 64-bit index CSR container & SpMV (`CsrMatrix64`, `csr_spmv_i64`, `LinearOperator`)
//! - Block-Sparse Row (`BsrMatrix`, `bsr_spmv`, `bsr_spmv_op`, `bsr_transpose`, CSR<->BSR)
//! - Sparse matrix algebra (`csr_geam`, `CsrGeamPlan`, `csr_spgemm`, `CsrSpgemmPlan`, `csr_gram`)
//! - Multilevel Nested Dissection ordering (`Ordering::NestedDissection`, `nested_dissection_order`)
//! - Sparse symmetric indefinite L D L^T solver (`SparseLdlt`, `LdltConfig`, `Inertia`)
//! - Dense LU with partial pivoting (`getrf`, `getrs`, `getrs_vec`, `lu_solve`, `lu_solve_mat`)
//! - Dense symmetric eigensolver (`syevd`) & Dense thin SVD (`gesvd`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::low_level::nested_dissection_order;
use libresparse::{
    BsrMatrix, CsrGeamPlan, CsrMatrix, CsrMatrix64, CsrSpgemmPlan, DenseMatrix, DeviceVec, EigJob,
    IdentityPreconditioner, Inertia, IterativeConfig, JacobiPreconditioner, LdltConfig, Ordering,
    SparseCholesky, SparseLdlt, SvdJob, SymbolicCholesky, Transpose, Uplo, bsr_spmv, bsr_spmv_op,
    bsr_transpose, csr_geam, csr_gram, csr_spgemm, csr_spmv, csr_spmv_i64, gemm, gesvd, getrf,
    getrf_device_status, getrs, getrs_vec, lu_solve, lu_solve_mat, pcg_solve, potrf_uplo,
    potrf_uplo_device_status, potrs_uplo, potrs_vec_uplo, syevd,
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

fn build_grid_3d_pattern(nx: usize, ny: usize, nz: usize) -> (usize, Vec<i32>, Vec<i32>) {
    let n = nx * ny * nz;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    rp.push(0);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let r = (iz * ny + iy) * nx + ix;
                let mut cols = vec![r];
                if ix > 0 {
                    cols.push(r - 1);
                }
                if ix + 1 < nx {
                    cols.push(r + 1);
                }
                if iy > 0 {
                    cols.push(r - nx);
                }
                if iy + 1 < ny {
                    cols.push(r + nx);
                }
                if iz > 0 {
                    cols.push(r - nx * ny);
                }
                if iz + 1 < nz {
                    cols.push(r + nx * ny);
                }
                cols.sort_unstable();
                for c in cols {
                    ci.push(c as i32);
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci)
}

// ------------------------------------------------------------------------------------------------
// 1. Uplo::Upper Dense Cholesky + CsrMatrix::from_symmetric_triangle
// ------------------------------------------------------------------------------------------------
fn test_upper_cholesky_and_symmetric_csr<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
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
        let x_true: Vec<F> = (0..n).map(|i| F::from_f64_lossy(det_val(i as u64 + 42))).collect();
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

        // Multi-RHS solve via potrs_uplo
        let nrhs = 5usize;
        let x_mat_true: Vec<F> = (0..n * nrhs)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 1000)))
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
            "potrs_uplo(Upper) n={n} rel_err={}",
            rel_err(&x_mat_got, &x_mat_true)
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

    let x_vec: Vec<F> = (0..n).map(|i| F::from_f64_lossy(det_val(i as u64 + 77))).collect();
    let x_dev = DeviceVec::from_slice(client, &x_vec);
    let mut y_ref = DeviceVec::zeros(client, n);
    let mut y_lo = DeviceVec::zeros(client, n);
    let mut y_up = DeviceVec::zeros(client, n);
    csr_spmv(client, F::from_f64_lossy(1.0), &a_full, &x_dev, F::from_f64_lossy(0.0), &mut y_ref)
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
    assert!(rel_err(&y_lo.to_vec(client).unwrap(), &y_ref.to_vec(client).unwrap()) < tol);
    assert!(rel_err(&y_up.to_vec(client).unwrap(), &y_ref.to_vec(client).unwrap()) < tol);
}

// ------------------------------------------------------------------------------------------------
// 2. 64-bit index CSR (CsrMatrix64) + csr_spmv_i64 + PCG
// ------------------------------------------------------------------------------------------------
fn test_csr64<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };
    let (n, rp32, ci32, vals) = build_poisson_2d::<F>(16, 16, 0.1);
    let rp64: Vec<i64> = rp32.iter().map(|&v| v as i64).collect();
    let ci64: Vec<i64> = ci32.iter().map(|&v| v as i64).collect();

    let a32 = CsrMatrix::from_host(client, n, n, &rp32, &ci32, &vals).unwrap();
    let a64 = CsrMatrix64::from_host(client, n, n, &rp64, &ci64, &vals).unwrap();

    let x_host: Vec<F> = (0..n).map(|i| F::from_f64_lossy(det_val(i as u64 + 123))).collect();
    let x_dev = DeviceVec::from_slice(client, &x_host);
    let mut y32 = DeviceVec::from_slice(client, &x_host);
    let mut y64 = DeviceVec::from_slice(client, &x_host);

    let alpha = F::from_f64_lossy(1.75);
    let beta = F::from_f64_lossy(-0.5);
    csr_spmv(client, alpha, &a32, &x_dev, beta, &mut y32).unwrap();
    csr_spmv_i64(client, alpha, &a64, &x_dev, beta, &mut y64).unwrap();
    assert!(rel_err(&y64.to_vec(client).unwrap(), &y32.to_vec(client).unwrap()) < tol);

    // Solve SPD system via PCG directly on CsrMatrix64 (LinearOperator impl)
    let mut b_dev = DeviceVec::zeros(client, n);
    csr_spmv_i64(
        client,
        F::from_f64_lossy(1.0),
        &a64,
        &x_dev,
        F::from_f64_lossy(0.0),
        &mut b_dev,
    )
    .unwrap();
    let mut x_sol = DeviceVec::zeros(client, n);
    let cfg = IterativeConfig {
        max_iters: 500,
        rtol: if F::is_f64() { 1e-11 } else { 1e-5 },
        atol: 0.0,
        ..IterativeConfig::default()
    };
    let rep = pcg_solve(client, &a64, &IdentityPreconditioner, &b_dev, &mut x_sol, &cfg).unwrap();
    assert!(rep.converged, "PCG on CsrMatrix64 did not converge: {rep:?}");
    assert!(rel_err(&x_sol.to_vec(client).unwrap(), &x_host) < tol * 10.0);
}

// ------------------------------------------------------------------------------------------------
// 3. Block-Sparse Row (BSR)
// ------------------------------------------------------------------------------------------------
fn test_bsr<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    for &b in &[1usize, 3, 4, 5, 6, 8] {
        let mb = 14usize;
        let nb = 12usize;
        let mut rp = Vec::with_capacity(mb + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for br in 0..mb {
            let mut cols = Vec::new();
            for offset in 0..3 {
                let bc = (br * 2 + offset * 3) % nb;
                if !cols.contains(&bc) {
                    cols.push(bc);
                }
            }
            cols.sort_unstable();
            for bc in cols {
                ci.push(bc as i32);
                for bi in 0..b {
                    for bj in 0..b {
                        let v = det_val(((br * 97 + bc * 31 + bi * 13 + bj) as u64) + 555);
                        vals.push(F::from_f64_lossy(v));
                    }
                }
            }
            rp.push(ci.len() as i32);
        }

        let bsr = BsrMatrix::from_host(client, mb, nb, b, &rp, &ci, &vals).unwrap();
        let csr = bsr.to_csr(client).unwrap();
        let bsr_rt = BsrMatrix::from_csr(client, &csr, b).unwrap();
        assert_eq!(bsr_rt.nnzb(), bsr.nnzb());

        // Compare bsr_spmv (NoTrans) vs CSR SpMV
        let x_host: Vec<F> = (0..nb * b)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 888)))
            .collect();
        let x_dev = DeviceVec::from_slice(client, &x_host);
        let mut y_bsr = DeviceVec::zeros(client, mb * b);
        let mut y_csr = DeviceVec::zeros(client, mb * b);
        bsr_spmv(
            client,
            F::from_f64_lossy(1.25),
            &bsr,
            &x_dev,
            F::from_f64_lossy(0.0),
            &mut y_bsr,
        )
        .unwrap();
        csr_spmv(
            client,
            F::from_f64_lossy(1.25),
            &csr,
            &x_dev,
            F::from_f64_lossy(0.0),
            &mut y_csr,
        )
        .unwrap();
        assert!(
            rel_err(&y_bsr.to_vec(client).unwrap(), &y_csr.to_vec(client).unwrap()) < tol,
            "bsr_spmv b={b} mismatch"
        );

        // Compare bsr_spmv_op(Trans) & bsr_transpose vs reference
        let bsr_t = bsr_transpose(client, &bsr).unwrap();
        let yt_x_host: Vec<F> = (0..mb * b)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 999)))
            .collect();
        let yt_x_dev = DeviceVec::from_slice(client, &yt_x_host);
        let mut z_op = DeviceVec::zeros(client, nb * b);
        let mut z_tr = DeviceVec::zeros(client, nb * b);
        bsr_spmv_op(
            client,
            Transpose::Trans,
            F::from_f64_lossy(1.0),
            &bsr,
            &yt_x_dev,
            F::from_f64_lossy(0.0),
            &mut z_op,
        )
        .unwrap();
        bsr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &bsr_t,
            &yt_x_dev,
            F::from_f64_lossy(0.0),
            &mut z_tr,
        )
        .unwrap();
        assert!(
            rel_err(&z_op.to_vec(client).unwrap(), &z_tr.to_vec(client).unwrap()) < tol,
            "bsr_spmv_op(Trans) vs bsr_transpose b={b} mismatch"
        );
    }

    // PCG directly on SPD BsrMatrix (b = 3)
    let (n, rp, ci, vals) = build_poisson_2d::<F>(12, 12, 0.2); // 144 = 48 * 3
    let a_csr = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
    let a_bsr = BsrMatrix::from_csr(client, &a_csr, 3).unwrap();
    let x_true: Vec<F> = (0..n).map(|i| F::from_f64_lossy(det_val(i as u64 + 321))).collect();
    let x_true_dev = DeviceVec::from_slice(client, &x_true);
    let mut b_dev = DeviceVec::zeros(client, n);
    bsr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a_bsr,
        &x_true_dev,
        F::from_f64_lossy(0.0),
        &mut b_dev,
    )
    .unwrap();
    let mut x_sol = DeviceVec::zeros(client, n);
    let cfg = IterativeConfig {
        max_iters: 400,
        rtol: if F::is_f64() { 1e-11 } else { 1e-5 },
        atol: 0.0,
        ..IterativeConfig::default()
    };
    let jac = JacobiPreconditioner::from_csr(client, &a_csr).unwrap();
    let rep = pcg_solve(client, &a_bsr, &jac, &b_dev, &mut x_sol, &cfg).unwrap();
    assert!(rep.converged);
    assert!(rel_err(&x_sol.to_vec(client).unwrap(), &x_true) < tol * 10.0);
}

// ------------------------------------------------------------------------------------------------
// 4. Sparse Matrix Algebra (csr_geam, csr_spgemm, csr_gram + large-row overflow path)
// ------------------------------------------------------------------------------------------------
fn test_spgemm_and_geam<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    // Build two rectangular sparse matrices A (40 x 55) and B (40 x 55) for GEAM,
    // and C_rhs (55 x 35) for SpGEMM.
    let make_sparse = |m: usize, n: usize, seed: u64, deg: usize| -> (Vec<i32>, Vec<i32>, Vec<F>, Vec<f64>) {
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

    let x_k: Vec<F> = (0..k).map(|i| F::from_f64_lossy(det_val(i as u64 + 700))).collect();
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

    let x_n: Vec<F> = (0..n).map(|i| F::from_f64_lossy(det_val(i as u64 + 800))).collect();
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

    // 4d. Wide-row SpGEMM overflow test (> 512 unique columns in row 0 -> global hash fallback!)
    let big_n = 700usize;
    let wide_a_rp = vec![0i32, 35, 36];
    let mut wide_a_ci = Vec::new();
    let mut wide_a_vals = Vec::new();
    for t in 0..35i32 {
        wide_a_ci.push(t);
        wide_a_vals.push(F::from_f64_lossy(1.0 + 0.01 * t as f64));
    }
    wide_a_ci.push(0);
    wide_a_vals.push(F::from_f64_lossy(2.0));

    let mut wide_b_rp = vec![0i32];
    let mut wide_b_ci = Vec::new();
    let mut wide_b_vals = Vec::new();
    for r in 0..35 {
        for c in (r * 20)..((r + 1) * 20).min(big_n) {
            wide_b_ci.push(c as i32);
            wide_b_vals.push(F::from_f64_lossy(0.5 + 0.001 * c as f64));
        }
        wide_b_rp.push(wide_b_ci.len() as i32);
    }
    let wa = CsrMatrix::from_host(client, 2, 35, &wide_a_rp, &wide_a_ci, &wide_a_vals).unwrap();
    let wb = CsrMatrix::from_host(client, 35, big_n, &wide_b_rp, &wide_b_ci, &wide_b_vals).unwrap();
    let wc = csr_spgemm(client, &wa, &wb).unwrap();
    assert_eq!(wc.nnz(), big_n + 20);
}

// ------------------------------------------------------------------------------------------------
// 5. Multilevel Nested Dissection ordering
// ------------------------------------------------------------------------------------------------
fn test_nested_dissection<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 1e-3 };

    // 5a. Permutation validity on disconnected graph
    let adj = vec![
        vec![1],
        vec![0, 2],
        vec![1],
        vec![4, 5],
        vec![3, 5],
        vec![3, 4],
        vec![],
    ];
    let perm = nested_dissection_order(7, &adj);
    let mut seen = [false; 7];
    for &p in &perm {
        assert!(p < 7 && !seen[p]);
        seen[p] = true;
    }

    // 5b. 3D grid fill reduction: NestedDissection vs Amd on 20x20x20 = 8000 vertices
    let (n3d, rp3d, ci3d) = build_grid_3d_pattern(20, 20, 20);
    let sym_amd = SymbolicCholesky::analyze(n3d, &rp3d, &ci3d, Ordering::Amd).unwrap();
    let sym_nd =
        SymbolicCholesky::analyze(n3d, &rp3d, &ci3d, Ordering::NestedDissection).unwrap();
    assert!(
        sym_nd.nnz_l() < sym_amd.nnz_l(),
        "Expected NestedDissection nnz_l ({}) < AMD nnz_l ({}) on 20x20x20 3D grid",
        sym_nd.nnz_l(),
        sym_amd.nnz_l()
    );

    // 5c. End-to-end SparseCholesky solve with Ordering::NestedDissection
    let (n, rp, ci, vals) = build_poisson_2d::<F>(20, 20, 0.1);
    let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
    let mut chol =
        SparseCholesky::<R, F>::analyze(client, n, &rp, &ci, Ordering::NestedDissection).unwrap();
    chol.factorize(client, &a).unwrap();
    let x_true: Vec<F> = (0..n).map(|i| F::from_f64_lossy(det_val(i as u64 + 600))).collect();
    let x_true_dev = DeviceVec::from_slice(client, &x_true);
    let mut b_dev = DeviceVec::zeros(client, n);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a,
        &x_true_dev,
        F::from_f64_lossy(0.0),
        &mut b_dev,
    )
    .unwrap();
    let mut x_sol = DeviceVec::zeros(client, n);
    chol.solve(client, &b_dev, &mut x_sol).unwrap();
    assert!(rel_err(&x_sol.to_vec(client).unwrap(), &x_true) < tol);
}

// ------------------------------------------------------------------------------------------------
// 6. Sparse Symmetric Indefinite L D L^T (SparseLdlt)
// ------------------------------------------------------------------------------------------------
fn test_sparse_ldlt<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

    // 6a. SPD 2D Poisson: inertia == (n, 0, 0)
    let (n_spd, rp_spd, ci_spd, vals_spd) = build_poisson_2d::<F>(16, 16, 0.25);
    let a_spd = CsrMatrix::from_host(client, n_spd, n_spd, &rp_spd, &ci_spd, &vals_spd).unwrap();
    let mut ldlt_spd =
        SparseLdlt::<R, F>::analyze(client, n_spd, &rp_spd, &ci_spd, Ordering::Amd).unwrap();
    let inertia_spd = ldlt_spd.factorize(client, &a_spd).unwrap();
    assert_eq!(
        inertia_spd,
        Inertia {
            positive: n_spd,
            negative: 0,
            zero: 0,
        }
    );
    let x_true: Vec<F> = (0..n_spd)
        .map(|i| F::from_f64_lossy(det_val(i as u64 + 111)))
        .collect();
    let x_true_dev = DeviceVec::from_slice(client, &x_true);
    let mut b_dev = DeviceVec::zeros(client, n_spd);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a_spd,
        &x_true_dev,
        F::from_f64_lossy(0.0),
        &mut b_dev,
    )
    .unwrap();
    let mut x_sol = DeviceVec::zeros(client, n_spd);
    ldlt_spd.solve(client, &b_dev, &mut x_sol).unwrap();
    assert!(rel_err(&x_sol.to_vec(client).unwrap(), &x_true) < tol);

    // 6b. Saddle-point / KKT system with exact ZEROS on constraint diagonal:
    // K = [[H, B^T], [B, 0]] where H is m x m SPD (tridiagonal + shift) and B is p x m full rank!
    // Sylvester's law of inertia guarantees inertia(K) == (m, p, 0)!
    let m_primal = 72usize;
    let p_dual = 24usize;
    let n_kkt = m_primal + p_dual;
    let mut kkt_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_kkt];
    // H block: SPD tridiagonal
    for i in 0..m_primal {
        kkt_rows[i].push((i, 4.0 + 0.1 * (i % 7) as f64));
        if i + 1 < m_primal {
            kkt_rows[i].push((i + 1, -0.5));
            kkt_rows[i + 1].push((i, -0.5));
        }
    }
    // B block: each constraint c couples primal variables 3*c, 3*c+1, 3*c+2 (full row rank!)
    for c in 0..p_dual {
        let row_c = m_primal + c;
        for t in 0..3 {
            let col_p = 3 * c + t;
            let v = 1.0 + 0.3 * (t as f64) + 0.05 * ((c + t) % 5) as f64;
            kkt_rows[row_c].push((col_p, v));
            kkt_rows[col_p].push((row_c, v));
        }
        // Explicit zero diagonal entry on constraint block (forces 2x2 Bunch-Kaufman or delayed Schur!)
        kkt_rows[row_c].push((row_c, 0.0));
    }
    let mut kkt_rp = Vec::with_capacity(n_kkt + 1);
    let mut kkt_ci = Vec::new();
    let mut kkt_vals = Vec::new();
    kkt_rp.push(0i32);
    for row in &mut kkt_rows {
        row.sort_by_key(|&(c, _)| c);
        for &(c, v) in row.iter() {
            kkt_ci.push(c as i32);
            kkt_vals.push(F::from_f64_lossy(v));
        }
        kkt_rp.push(kkt_ci.len() as i32);
    }

    let kkt_csr = CsrMatrix::from_host(client, n_kkt, n_kkt, &kkt_rp, &kkt_ci, &kkt_vals).unwrap();
    let mut ldlt_kkt =
        SparseLdlt::<R, F>::analyze(client, n_kkt, &kkt_rp, &kkt_ci, Ordering::Amd).unwrap();
    let inertia_kkt = ldlt_kkt.factorize(client, &kkt_csr).unwrap();
    assert_eq!(
        inertia_kkt,
        Inertia {
            positive: m_primal,
            negative: p_dual,
            zero: 0,
        },
        "KKT saddle-point inertia mismatch: {inertia_kkt:?}"
    );

    let x_kkt_true: Vec<F> = (0..n_kkt)
        .map(|i| F::from_f64_lossy(det_val(i as u64 + 222)))
        .collect();
    let x_kkt_dev = DeviceVec::from_slice(client, &x_kkt_true);
    let mut b_kkt = DeviceVec::zeros(client, n_kkt);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &kkt_csr,
        &x_kkt_dev,
        F::from_f64_lossy(0.0),
        &mut b_kkt,
    )
    .unwrap();
    let mut x_kkt_sol = DeviceVec::zeros(client, n_kkt);
    ldlt_kkt.solve(client, &b_kkt, &mut x_kkt_sol).unwrap();
    assert!(
        rel_err(&x_kkt_sol.to_vec(client).unwrap(), &x_kkt_true) < tol,
        "KKT solve rel_err={}",
        rel_err(&x_kkt_sol.to_vec(client).unwrap(), &x_kkt_true)
    );

    // Multi-RHS solve_mat on KKT system
    let nrhs = 4usize;
    let x_mat_true: Vec<F> = (0..n_kkt * nrhs)
        .map(|i| F::from_f64_lossy(det_val(i as u64 + 333)))
        .collect();
    let mut b_mat_host = vec![F::from_f64_lossy(0.0); n_kkt * nrhs];
    for col in 0..nrhs {
        let xc = DeviceVec::from_slice(client, &x_mat_true[col * n_kkt..(col + 1) * n_kkt]);
        let mut bc = DeviceVec::zeros(client, n_kkt);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &kkt_csr,
            &xc,
            F::from_f64_lossy(0.0),
            &mut bc,
        )
        .unwrap();
        let bc_h = bc.to_vec(client).unwrap();
        b_mat_host[col * n_kkt..(col + 1) * n_kkt].copy_from_slice(&bc_h);
    }
    let b_mat_dev = DenseMatrix::from_col_major(client, n_kkt, nrhs, &b_mat_host).unwrap();
    let mut x_mat_out = DenseMatrix::zeros(client, n_kkt, nrhs);
    ldlt_kkt.solve_mat(client, &b_mat_dev, &mut x_mat_out).unwrap();
    assert!(rel_err(&x_mat_out.to_col_major_vec(client).unwrap(), &x_mat_true) < tol);

    let mut x_mat_dev = DenseMatrix::from_col_major(client, n_kkt, nrhs, &b_mat_host).unwrap();
    ldlt_kkt.solve_mat_in_place(client, &mut x_mat_dev).unwrap();
    assert!(rel_err(&x_mat_dev.to_col_major_vec(client).unwrap(), &x_mat_true) < tol);

    // 6c. Strictly singular matrix: zero pivot detected without static_reg, regularized with static_reg
    let sing_rp = vec![0i32, 2, 4, 5];
    let sing_ci = vec![0, 1, 0, 1, 2];
    let sing_vals = vec![
        F::from_f64_lossy(1.0),
        F::from_f64_lossy(1.0),
        F::from_f64_lossy(1.0),
        F::from_f64_lossy(1.0),
        F::from_f64_lossy(-2.0),
    ];
    let sing_a = CsrMatrix::from_host(client, 3, 3, &sing_rp, &sing_ci, &sing_vals).unwrap();
    let mut ldlt_sing = SparseLdlt::<R, F>::analyze_with_config(
        client,
        3,
        &sing_rp,
        &sing_ci,
        Ordering::Natural,
        LdltConfig::default(),
    )
    .unwrap();
    let inertia_sing = ldlt_sing.factorize(client, &sing_a).unwrap();
    assert_eq!(inertia_sing.zero, 1, "Expected 1 zero pivot: {inertia_sing:?}");

    let mut ldlt_reg = SparseLdlt::<R, F>::analyze_with_config(
        client,
        3,
        &sing_rp,
        &sing_ci,
        Ordering::Natural,
        LdltConfig {
            static_reg: 1e-4,
            ..LdltConfig::default()
        },
    )
    .unwrap();
    let inertia_reg = ldlt_reg.factorize(client, &sing_a).unwrap();
    assert_eq!(inertia_reg.zero, 0, "Expected regularized non-zero pivots: {inertia_reg:?}");

    // 6d. Larger indefinite 2D Helmholtz 48x48 (n = 2304, diag = 4.0 - 0.55 = 3.45 -> many
    // negative eigenvalues, medium supernodes > 32 cols exercising batched BK-medium,
    // batched offdiag_tiled, batched schur_32, and batched solve kernels).
    let (n_helm, rp_helm, ci_helm, vals_helm) = build_poisson_2d::<F>(48, 48, -0.55);
    let a_helm =
        CsrMatrix::from_host(client, n_helm, n_helm, &rp_helm, &ci_helm, &vals_helm).unwrap();
    let mut ldlt_helm = SparseLdlt::<R, F>::analyze(
        client,
        n_helm,
        &rp_helm,
        &ci_helm,
        Ordering::NestedDissection,
    )
    .unwrap();
    let inertia_helm = ldlt_helm.factorize(client, &a_helm).unwrap();
    assert_eq!(inertia_helm.positive + inertia_helm.negative + inertia_helm.zero, n_helm);
    assert!(
        inertia_helm.negative > 50 && inertia_helm.positive > 100,
        "Expected strongly indefinite Helmholtz inertia, got {inertia_helm:?}"
    );
    let x_helm_true: Vec<F> = (0..n_helm)
        .map(|i| F::from_f64_lossy(det_val(i as u64 + 777)))
        .collect();
    let x_helm_dev = DeviceVec::from_slice(client, &x_helm_true);
    let mut b_helm = DeviceVec::zeros(client, n_helm);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a_helm,
        &x_helm_dev,
        F::from_f64_lossy(0.0),
        &mut b_helm,
    )
    .unwrap();
    let mut x_helm_sol = DeviceVec::zeros(client, n_helm);
    ldlt_helm.solve(client, &b_helm, &mut x_helm_sol).unwrap();
    let helm_tol = if F::is_f64() { 1e-9 } else { 5e-2 };
    let helm_err = rel_err(&x_helm_sol.to_vec(client).unwrap(), &x_helm_true);
    assert!(
        helm_err < helm_tol,
        "Helmholtz 48x48 solve rel_err={helm_err} (tol={helm_tol})"
    );
}

// ------------------------------------------------------------------------------------------------
// 7. Dense LU with partial pivoting (getrf / getrs / getrs_vec / lu_solve / lu_solve_mat)
// ------------------------------------------------------------------------------------------------
fn test_dense_lu<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 1e-3 };

    for &n in &[17usize, 70, 195, 577] {
        // Non-symmetric matrix with ZERO diagonal (forces partial pivoting on every step!).
        let mut a_host = vec![F::from_f64_lossy(0.0); n * n];
        for j in 0..n {
            for i in 0..n {
                let v = if i == j {
                    0.0
                } else if (i + 1) % n == j {
                    4.0 + det_val((i * 19 + j) as u64)
                } else {
                    0.15 * det_val((i * 131 + j * 17 + 7) as u64)
                };
                a_host[i + j * n] = F::from_f64_lossy(v);
            }
        }
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();

        let x_true: Vec<F> = (0..n).map(|i| F::from_f64_lossy(det_val(i as u64 + 404))).collect();
        let mut b_nt = vec![0.0f64; n];
        let mut b_tr = vec![0.0f64; n];
        for j in 0..n {
            for i in 0..n {
                b_nt[i] += a_host[i + j * n].to_f64_val() * x_true[j].to_f64_val();
                b_tr[j] += a_host[i + j * n].to_f64_val() * x_true[i].to_f64_val();
            }
        }
        let b_nt_dev = DeviceVec::from_slice(
            client,
            &b_nt.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        let b_tr_dev = DeviceVec::from_slice(
            client,
            &b_tr.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );

        // lu_solve convenience wrapper (in-place)
        let mut a_lu_copy = a_dev.clone_device(client);
        let mut x_sol_nt = b_nt_dev.clone_device(client);
        lu_solve(client, &mut a_lu_copy, &mut x_sol_nt).unwrap();
        assert!(
            rel_err(&x_sol_nt.to_vec(client).unwrap(), &x_true) < tol,
            "lu_solve n={n} rel_err={}",
            rel_err(&x_sol_nt.to_vec(client).unwrap(), &x_true)
        );

        // getrf + getrs_vec(Trans)
        let mut lu = a_dev.clone_device(client);
        let piv = getrf(client, &mut lu).unwrap();
        let mut x_tr = b_tr_dev.clone_device(client);
        getrs_vec(client, Transpose::Trans, &lu, &piv, &mut x_tr).unwrap();
        assert!(
            rel_err(&x_tr.to_vec(client).unwrap(), &x_true) < tol,
            "getrs_vec(Trans) n={n} rel_err={}",
            rel_err(&x_tr.to_vec(client).unwrap(), &x_true)
        );

        // Multi-RHS getrs + lu_solve_mat
        let nrhs = 6usize;
        let x_mat_true: Vec<F> = (0..n * nrhs)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 505)))
            .collect();
        let mut b_mat = vec![F::from_f64_lossy(0.0); n * nrhs];
        for col in 0..nrhs {
            for j in 0..n {
                let xj = x_mat_true[j + col * n].to_f64_val();
                for i in 0..n {
                    let prev = b_mat[i + col * n].to_f64_val();
                    b_mat[i + col * n] =
                        F::from_f64_lossy(prev + a_host[i + j * n].to_f64_val() * xj);
                }
            }
        }
        let b_mat_dev = DenseMatrix::from_col_major(client, n, nrhs, &b_mat).unwrap();
        let mut a_lu_mat_copy = a_dev.clone_device(client);
        let mut x_mat_sol = b_mat_dev.clone_device(client);
        lu_solve_mat(client, &mut a_lu_mat_copy, &mut x_mat_sol).unwrap();
        assert!(rel_err(&x_mat_sol.to_col_major_vec(client).unwrap(), &x_mat_true) < tol);

        let mut x_mat_getrs = b_mat_dev.clone_device(client);
        getrs(client, Transpose::NoTrans, &lu, &piv, &mut x_mat_getrs).unwrap();
        assert!(rel_err(&x_mat_getrs.to_col_major_vec(client).unwrap(), &x_mat_true) < tol);
    }

    // Singular matrix detection (powers of 2 so elimination yields an exact 0.0 pivot in IEEE-754)
    let mut sing = DenseMatrix::from_col_major(
        client,
        3,
        3,
        &[
            F::from_f64_lossy(1.0),
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(4.0),
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(4.0),
            F::from_f64_lossy(8.0),
            F::from_f64_lossy(0.0),
            F::from_f64_lossy(1.0),
            F::from_f64_lossy(1.0),
        ],
    )
    .unwrap();
    let (_, status) = getrf_device_status(client, &mut sing).unwrap();
    assert!(status.read_info(client).unwrap() > 0);
}

// ------------------------------------------------------------------------------------------------
// 8. Dense Symmetric Eigensolver (syevd)
// ------------------------------------------------------------------------------------------------
fn test_syevd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

    for &n in &[1usize, 2, 16, 70, 150, 512] {
        // Build symmetric matrix with repeated/clustered + negative/positive eigenvalues
        let mut a_sym = vec![0.0f64; n * n];
        if n == 16 {
            // Exact known spectrum with repeated eigenvalues {-3, -3, 0, 0, 1, 1, 1, ...}
            let mut evals_known = vec![0.0f64; n];
            evals_known[0] = -3.0;
            evals_known[1] = -3.0;
            evals_known[2] = 0.0;
            evals_known[3] = 0.0;
            evals_known[4] = 1.0;
            evals_known[5] = 1.0;
            evals_known[6] = 1.0;
            for (i, slot) in evals_known.iter_mut().enumerate().skip(7) {
                *slot = (i as f64) * 0.75;
            }
            // Start diagonal, apply 4 deterministic Householder reflections Q = H1 H2 H3 H4.
            for i in 0..n {
                a_sym[i + i * n] = evals_known[i];
            }
            for step in 0..4 {
                let mut v: Vec<f64> = (0..n).map(|i| det_val((step * 100 + i + 1) as u64)).collect();
                let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
                for x in &mut v {
                    *x /= norm;
                }
                // A <- (I - 2vv^T) A (I - 2vv^T)
                let mut av = vec![0.0f64; n];
                for j in 0..n {
                    for i in 0..n {
                        av[i] += a_sym[i + j * n] * v[j];
                    }
                }
                let vav: f64 = v.iter().zip(av.iter()).map(|(a, b)| a * b).sum();
                for j in 0..n {
                    for i in 0..n {
                        a_sym[i + j * n] += -2.0 * (v[i] * av[j] + av[i] * v[j]) + 4.0 * vav * v[i] * v[j];
                    }
                }
            }
        } else {
            for j in 0..n {
                for i in 0..=j {
                    let v = det_val((i * 199 + j * 37 + 9) as u64);
                    a_sym[i + j * n] = v;
                    a_sym[j + i * n] = v;
                }
            }
        }

        // Test both Lower and Upper (putting garbage in unread triangle)
        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            if n >= 150 && uplo == Uplo::Upper {
                continue; // keep test runtime brisk
            }
            let mut a_in = vec![F::from_f64_lossy(0.0); n * n];
            for j in 0..n {
                for i in 0..n {
                    let keep = match uplo {
                        Uplo::Lower => i >= j,
                        Uplo::Upper => i <= j,
                    };
                    a_in[i + j * n] = if keep {
                        F::from_f64_lossy(a_sym[i + j * n])
                    } else {
                        F::from_f64_lossy(12345.0)
                    };
                }
            }
            let a_dev = DenseMatrix::from_col_major(client, n, n, &a_in).unwrap();

            let res_v = syevd(client, EigJob::ValuesAndVectors, uplo, &a_dev).unwrap();
            let evals = res_v.eigenvalues.to_vec(client).unwrap();
            let q_dev = res_v.eigenvectors.unwrap();
            let q = q_dev.to_col_major_vec(client).unwrap();

            // Eigenvalues ascending
            for i in 1..n {
                assert!(
                    evals[i - 1].to_f64_val() <= evals[i].to_f64_val() + 1e-6,
                    "syevd eigenvalues not sorted at i={i}"
                );
            }

            // ValuesOnly matches ValuesAndVectors
            let res_n = syevd(client, EigJob::ValuesOnly, uplo, &a_dev).unwrap();
            assert!(res_n.eigenvectors.is_none());
            let evals_n = res_n.eigenvalues.to_vec(client).unwrap();
            assert!(rel_err(&evals_n, &evals) < tol);

            // Check ||Q^T Q - I||_max and ||A Q - Q Lambda||_F / (||A||_F + 1)
            let mut max_orth = 0.0f64;
            let rel_res;
            if n > 150 {
                let mut qtq = DenseMatrix::<R, F>::zeros(client, n, n);
                gemm(
                    client,
                    Transpose::Trans,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &q_dev,
                    &q_dev,
                    F::from_f64_lossy(0.0),
                    &mut qtq,
                )
                .unwrap();
                let qtq_h = qtq.to_col_major_vec(client).unwrap();
                for c2 in 0..n {
                    for c1 in 0..n {
                        let target = if c1 == c2 { 1.0 } else { 0.0 };
                        max_orth = max_orth.max((qtq_h[c1 + c2 * n].to_f64_val() - target).abs());
                    }
                }
                let a_full_f: Vec<F> = a_sym.iter().map(|&v| F::from_f64_lossy(v)).collect();
                let a_full_dev = DenseMatrix::from_col_major(client, n, n, &a_full_f).unwrap();
                let mut aq_dev = DenseMatrix::<R, F>::zeros(client, n, n);
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a_full_dev,
                    &q_dev,
                    F::from_f64_lossy(0.0),
                    &mut aq_dev,
                )
                .unwrap();
                let aq_h = aq_dev.to_col_major_vec(client).unwrap();
                let mut res_sq = 0.0f64;
                let mut a_sq = 0.0f64;
                for v in &a_sym {
                    a_sq += v * v;
                }
                for col in 0..n {
                    let lam = evals[col].to_f64_val();
                    for row in 0..n {
                        let diff = aq_h[row + col * n].to_f64_val()
                            - lam * q[row + col * n].to_f64_val();
                        res_sq += diff * diff;
                    }
                }
                rel_res = res_sq.sqrt() / a_sq.sqrt().max(1.0);
            } else {
                for c1 in 0..n {
                    for c2 in 0..=c1 {
                        let mut dot = 0.0;
                        for r in 0..n {
                            dot += q[r + c1 * n].to_f64_val() * q[r + c2 * n].to_f64_val();
                        }
                        let target = if c1 == c2 { 1.0 } else { 0.0 };
                        max_orth = max_orth.max((dot - target).abs());
                    }
                }
                let mut res_sq = 0.0f64;
                let mut a_sq = 0.0f64;
                for v in &a_sym {
                    a_sq += v * v;
                }
                for col in 0..n {
                    let lam = evals[col].to_f64_val();
                    for row in 0..n {
                        let mut aq = 0.0;
                        for k in 0..n {
                            aq += a_sym[row + k * n] * q[k + col * n].to_f64_val();
                        }
                        let diff = aq - lam * q[row + col * n].to_f64_val();
                        res_sq += diff * diff;
                    }
                }
                rel_res = res_sq.sqrt() / a_sq.sqrt().max(1.0);
            }
            assert!(
                max_orth < tol,
                "syevd n={n} uplo={uplo:?} orthogonality error={max_orth} rel_res={rel_res}"
            );
            assert!(
                rel_res < tol,
                "syevd n={n} uplo={uplo:?} residual={rel_res}"
            );
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 9. Dense Thin SVD (gesvd)
// ------------------------------------------------------------------------------------------------
fn test_gesvd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

    let shapes = [
        (1usize, 1usize, false, false),
        (16, 16, false, false),
        (75, 75, false, false),
        (140, 140, false, false),
        (200, 45, false, false), // tall -> Chan's R-SVD
        (40, 150, false, false), // wide -> transpose + Chan's R-SVD
        (32, 32, true, false),   // rank-deficient (rank 10)
        (12, 12, false, true),   // all-zero matrix
    ];

    for &(m, n, rank_def, all_zero) in &shapes {
        let k = m.min(n);
        let mut a_f64 = vec![0.0f64; m * n];
        if all_zero {
            // keep zeros
        } else if rank_def {
            let r = 10usize;
            for j in 0..n {
                for i in 0..m {
                    let mut s = 0.0;
                    for p in 0..r {
                        s += det_val((i * 41 + p * 7 + 3) as u64)
                            * det_val((j * 59 + p * 11 + 5) as u64);
                    }
                    a_f64[i + j * m] = s;
                }
            }
        } else {
            for j in 0..n {
                for i in 0..m {
                    a_f64[i + j * m] = det_val((i * 257 + j * 13 + 19) as u64);
                }
            }
        }
        let a_f: Vec<F> = a_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let a_dev = DenseMatrix::from_col_major(client, m, n, &a_f).unwrap();

        let res = gesvd(client, SvdJob::Thin, &a_dev).unwrap();
        let s = res.singular_values.to_vec(client).unwrap();
        let u = res.u.unwrap().to_col_major_vec(client).unwrap();
        let vt = res.vt.unwrap().to_col_major_vec(client).unwrap();

        // Singular values non-negative and descending
        for i in 0..k {
            assert!(s[i].to_f64_val() >= -1e-7);
            if i > 0 {
                assert!(s[i - 1].to_f64_val() + 1e-6 >= s[i].to_f64_val());
            }
        }

        // ValuesOnly matches Thin
        let res_v = gesvd(client, SvdJob::ValuesOnly, &a_dev).unwrap();
        assert!(res_v.u.is_none() && res_v.vt.is_none());
        let s_v = res_v.singular_values.to_vec(client).unwrap();
        if !all_zero {
            assert!(rel_err(&s_v, &s) < tol);
        }

        // U^T U = I_k
        let mut max_u_orth = 0.0f64;
        for c1 in 0..k {
            for c2 in 0..=c1 {
                let mut dot = 0.0;
                for r in 0..m {
                    dot += u[r + c1 * m].to_f64_val() * u[r + c2 * m].to_f64_val();
                }
                let tgt = if c1 == c2 { 1.0 } else { 0.0 };
                max_u_orth = max_u_orth.max((dot - tgt).abs());
            }
        }
        assert!(
            max_u_orth < tol,
            "gesvd {m}x{n} U orthogonality error={max_u_orth}"
        );

        // Vt * Vt^T = I_k
        let mut max_v_orth = 0.0f64;
        for r1 in 0..k {
            for r2 in 0..=r1 {
                let mut dot = 0.0;
                for c in 0..n {
                    dot += vt[r1 + c * k].to_f64_val() * vt[r2 + c * k].to_f64_val();
                }
                let tgt = if r1 == r2 { 1.0 } else { 0.0 };
                max_v_orth = max_v_orth.max((dot - tgt).abs());
            }
        }
        assert!(
            max_v_orth < tol,
            "gesvd {m}x{n} Vt orthogonality error={max_v_orth}"
        );

        // ||A - U * diag(S) * Vt||_F / (||A||_F + 1)
        let mut err_sq = 0.0f64;
        let mut a_sq = 0.0f64;
        for j in 0..n {
            for i in 0..m {
                let mut recon = 0.0;
                for p in 0..k {
                    recon += u[i + p * m].to_f64_val()
                        * s[p].to_f64_val()
                        * vt[p + j * k].to_f64_val();
                }
                let aij = a_f64[i + j * m];
                a_sq += aij * aij;
                let diff = aij - recon;
                err_sq += diff * diff;
            }
        }
        let rel_recon = err_sq.sqrt() / a_sq.sqrt().max(1.0);
        assert!(
            rel_recon < tol,
            "gesvd {m}x{n} (rank_def={rank_def}, zero={all_zero}) recon error={rel_recon}"
        );
    }
}

fn run_tier5_suite<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    test_upper_cholesky_and_symmetric_csr::<R, F>(client);
    test_csr64::<R, F>(client);
    test_bsr::<R, F>(client);
    test_spgemm_and_geam::<R, F>(client);
    test_nested_dissection::<R, F>(client);
    test_sparse_ldlt::<R, F>(client);
    test_dense_lu::<R, F>(client);
    test_syevd::<R, F>(client);
    test_gesvd::<R, F>(client);
}

#[cfg(feature = "cuda")]
mod cuda_tests {
    use cubecl::cuda::{CudaDevice, CudaRuntime};

    use super::*;

    #[test]
    fn tier5_cuda_f32() {
        let client = CudaRuntime::client(&CudaDevice::default());
        run_tier5_suite::<CudaRuntime, f32>(&client);
    }

    #[test]
    fn tier5_cuda_f64() {
        let client = CudaRuntime::client(&CudaDevice::default());
        run_tier5_suite::<CudaRuntime, f64>(&client);
    }
}

#[cfg(feature = "wgpu")]
mod wgpu_tests {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    use super::*;

    #[test]
    fn tier5_wgpu_f32() {
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_tier5_suite::<WgpuRuntime, f32>(&client);
    }

    #[cfg(feature = "wgpu-spirv")]
    #[test]
    fn tier5_wgpu_spirv_f64() {
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_tier5_suite::<WgpuRuntime, f64>(&client);
    }
}
