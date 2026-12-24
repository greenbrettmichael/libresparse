//! Integration tests for 64-bit index sparse matrices, algebra, and direct solvers (`csr64`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod csr64_basic_suite {
    use cubecl::prelude::*;
    use libresparse::low_level::nested_dissection_order;
    use libresparse::{
        BsrMatrix, CsrGeamPlan, CsrMatrix, CsrMatrix64, CsrSpgemmPlan, DenseMatrix, DeviceVec,
        EigJob, IdentityPreconditioner, Inertia, IterativeConfig, JacobiPreconditioner, LdltConfig,
        Ordering, SparseCholesky, SparseLdlt, SvdJob, SymbolicCholesky, Transpose, Uplo, bsr_spmv,
        bsr_spmv_op, bsr_transpose, csr_geam, csr_gram, csr_spgemm, csr_spmv, csr_spmv_i64, gemm,
        gesvd, getrf, getrf_device_status, getrs, getrs_vec, lu_solve, lu_solve_mat, pcg_solve,
        potrf_uplo, potrf_uplo_device_status, potrs_uplo, potrs_vec_uplo, syevd,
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
    // 2. 64-bit index CSR (CsrMatrix64) + csr_spmv_i64 + PCG
    // ------------------------------------------------------------------------------------------------
    fn test_csr64<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };
        let (n, rp32, ci32, vals) = build_poisson_2d::<F>(16, 16, 0.1);
        let rp64: Vec<i64> = rp32.iter().map(|&v| v as i64).collect();
        let ci64: Vec<i64> = ci32.iter().map(|&v| v as i64).collect();

        let a32 = CsrMatrix::from_host(client, n, n, &rp32, &ci32, &vals).unwrap();
        let a64 = CsrMatrix64::from_host(client, n, n, &rp64, &ci64, &vals).unwrap();

        let x_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 123)))
            .collect();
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
        let rep = pcg_solve(
            client,
            &a64,
            &IdentityPreconditioner,
            &b_dev,
            &mut x_sol,
            &cfg,
        )
        .unwrap();
        assert!(
            rep.converged,
            "PCG on CsrMatrix64 did not converge: {rep:?}"
        );
        assert!(rel_err(&x_sol.to_vec(client).unwrap(), &x_host) < tol * 10.0);
    }

    pub fn check_csr64_spmv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_csr64::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod csr64_full_suite {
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

        let mut chol64 =
            SparseCholesky64::<R, F>::analyze_csr64(client, &a64, Ordering::Amd).unwrap();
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
        let vals2: Vec<F> = vals
            .iter()
            .map(|&v| F::from_f64(2.0 * v.to_f64_val()))
            .collect();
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
        let a_indef =
            CsrMatrix64::<R, F>::from_host(client, n, n, &rp64, &ci64, &indef_vals).unwrap();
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
        let a_ns =
            CsrMatrix64::<R, F>::from_host(client, n, n, &rp64, &ci64, &nonsym_vals).unwrap();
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
        let a_qr =
            CsrMatrix64::<R, F>::from_host(client, m_qr, k_qr, &q_rp, &q_ci, &q_vals).unwrap();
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

    pub fn check_algebra_and_sptrsv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_csr64_algebra_and_sptrsv::<R, F>(client);
    }
    pub fn check_direct_solvers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_csr64_direct_solvers::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn csr64_spmv() {
                let client = $get_client;
                csr64_basic_suite::check_csr64_spmv::<$runtime, $float>(&client);
            }

            #[test]
            fn csr64_algebra_and_sptrsv() {
                let client = $get_client;
                csr64_full_suite::check_algebra_and_sptrsv::<$runtime, $float>(&client);
            }

            #[test]
            fn csr64_direct_solvers() {
                let client = $get_client;
                csr64_full_suite::check_direct_solvers::<$runtime, $float>(&client);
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
