//! Integration tests for dense eigensolvers and SVD (`eigen`: `syevd`, `sygvd`; `svd`: `gesvd`;
//! `geev`: `gehrd`, `orghr`, `gees`, `geev`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod syevd_gesvd_suite {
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
                    let mut v: Vec<f64> = (0..n)
                        .map(|i| det_val((step * 100 + i + 1) as u64))
                        .collect();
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
                            a_sym[i + j * n] +=
                                -2.0 * (v[i] * av[j] + av[i] * v[j]) + 4.0 * vav * v[i] * v[j];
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
                            max_orth =
                                max_orth.max((qtq_h[c1 + c2 * n].to_f64_val() - target).abs());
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

    pub fn check_syevd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_syevd::<R, F>(client);
    }
    pub fn check_gesvd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_gesvd::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod sygvd_suite {
    use cubecl::prelude::*;
    use libresparse::low_level::colamd_order;
    use libresparse::{
        BatchedDenseMatrix, CsrMatrix, DenseMatrix, DeviceVec, DirectSolver, EigJob, GenEigType,
        LibreSparseError, Ordering, Side, SparseLu, SparseLuConfig, SparseQr, Transpose, Uplo,
        geqrf_strided_batched, getrf_strided_batched, getrf_strided_batched_device_status,
        getrs_strided_batched, getrs_vec_strided_batched, ormqr_strided_batched,
        qr_solve_strided_batched, sygvd,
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

    fn csr_matvec_host(
        nrows: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        vals: &[f64],
        x: &[f64],
    ) -> Vec<f64> {
        let mut y = vec![0.0; nrows];
        for r in 0..nrows {
            let mut s = 0.0;
            for k in (row_ptr[r] as usize)..(row_ptr[r + 1] as usize) {
                s += vals[k] * x[col_ind[k] as usize];
            }
            y[r] = s;
        }
        y
    }

    fn csr_matvec_trans_host(
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        vals: &[f64],
        x: &[f64],
    ) -> Vec<f64> {
        let mut y = vec![0.0; ncols];
        for r in 0..nrows {
            let xr = x[r];
            for k in (row_ptr[r] as usize)..(row_ptr[r + 1] as usize) {
                y[col_ind[k] as usize] += vals[k] * xr;
            }
        }
        y
    }

    /// Build a 2D nonsymmetric convection-diffusion CSR matrix on an `nx x ny` grid.
    fn build_convdiff_2d(
        nx: usize,
        ny: usize,
        bx: f64,
        by: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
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
                    entries.push((r - nx, -1.0 - by));
                }
                if ix > 0 {
                    entries.push((r - 1, -1.0 - bx));
                }
                entries.push((r, 4.5 + bx.abs() + by.abs()));
                if ix + 1 < nx {
                    entries.push((r + 1, -1.0 + bx));
                }
                if iy + 1 < ny {
                    entries.push((r + nx, -1.0 + by));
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

    /// Build a 3D nonsymmetric convection-diffusion CSR matrix on an `nx x ny x nz` grid.
    fn build_convdiff_3d(nx: usize, ny: usize, nz: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
        let n = nx * ny * nz;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let r = (iz * ny + iy) * nx + ix;
                    let mut entries = Vec::with_capacity(7);
                    if iz > 0 {
                        entries.push((r - nx * ny, -1.3));
                    }
                    if iy > 0 {
                        entries.push((r - nx, -1.2));
                    }
                    if ix > 0 {
                        entries.push((r - 1, -1.1));
                    }
                    entries.push((r, 7.2));
                    if ix + 1 < nx {
                        entries.push((r + 1, -0.7));
                    }
                    if iy + 1 < ny {
                        entries.push((r + nx, -0.6));
                    }
                    if iz + 1 < nz {
                        entries.push((r + nx * ny, -0.5));
                    }
                    entries.sort_by_key(|&(c, _)| c);
                    for (c, v) in entries {
                        ci.push(c as i32);
                        vals.push(v);
                    }
                    rp.push(ci.len() as i32);
                }
            }
        }
        (n, rp, ci, vals)
    }

    /// Build a sparse full-column-rank rectangular least-squares matrix (`m > n`) from a 2D grid's
    /// directed edge-incidence matrix stacked on top of diagonal anchor rows.
    fn build_rect_grid_ls(nx: usize, ny: usize) -> (usize, usize, Vec<i32>, Vec<i32>, Vec<f64>) {
        let n = nx * ny;
        let mut rp = Vec::new();
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0);

        // Horizontal edges
        for iy in 0..ny {
            for ix in 0..(nx - 1) {
                let u = iy * nx + ix;
                let v = u + 1;
                let w = 1.0 + 0.1 * det_val((u as u64) * 31 + 7);
                ci.push(u as i32);
                vals.push(-w);
                ci.push(v as i32);
                vals.push(w);
                rp.push(ci.len() as i32);
            }
        }
        // Vertical edges
        for iy in 0..(ny - 1) {
            for ix in 0..nx {
                let u = iy * nx + ix;
                let v = u + nx;
                let w = 1.0 + 0.1 * det_val((u as u64) * 47 + 19);
                ci.push(u as i32);
                vals.push(-w);
                ci.push(v as i32);
                vals.push(w);
                rp.push(ci.len() as i32);
            }
        }
        // Diagonal anchor rows (every node anchored so A has full column rank n)
        for u in 0..n {
            let w = 0.8 + 0.3 * det_val((u as u64) * 13 + 3).abs();
            ci.push(u as i32);
            vals.push(w);
            rp.push(ci.len() as i32);
        }
        // Extra 3-node coupling rows for extra rectangular overdetermination
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                let a = iy * nx + ix;
                let b = a + 1;
                let c = a + nx;
                ci.push(a as i32);
                vals.push(0.4);
                ci.push(b as i32);
                vals.push(-0.25);
                ci.push(c as i32);
                vals.push(0.35);
                rp.push(ci.len() as i32);
            }
        }

        let m = rp.len() - 1;
        (m, n, rp, ci, vals)
    }

    fn matmul_col_major(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
        let mut c = vec![0.0; m * n];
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

    fn transpose_col_major(a: &[f64], m: usize, n: usize) -> Vec<f64> {
        let mut at = vec![0.0; n * m];
        for j in 0..n {
            for i in 0..m {
                at[j + i * n] = a[i + j * m];
            }
        }
        at
    }

    fn frob_norm(a: &[f64]) -> f64 {
        a.iter().map(|&v| v * v).sum::<f64>().sqrt()
    }

    fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    // ============================================================================
    // 1. Dense Generalized Symmetric-Definite Eigensolver (sygvd)
    // ============================================================================

    fn test_sygvd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-9 } else { 2e-3 };

        // n = 0 edge case
        let a0 = DenseMatrix::<R, F>::zeros(client, 0, 0);
        let b0 = DenseMatrix::<R, F>::zeros(client, 0, 0);
        let res0 = sygvd(
            client,
            GenEigType::AxEqLambdaBx,
            EigJob::ValuesAndVectors,
            Uplo::Lower,
            &a0,
            &b0,
        )
        .expect("sygvd n=0");
        assert_eq!(res0.eigenvalues.len(), 0);
        assert_eq!(res0.eigenvectors.as_ref().unwrap().nrows(), 0);

        // Non-SPD B must return NotPositiveDefinite
        let a_bad = DenseMatrix::from_col_major(
            client,
            2,
            2,
            &[
                F::from_f64_lossy(2.0),
                F::from_f64_lossy(0.5),
                F::from_f64_lossy(0.5),
                F::from_f64_lossy(3.0),
            ],
        )
        .unwrap();
        let b_bad = DenseMatrix::from_col_major(
            client,
            2,
            2,
            &[
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(2.0),
                F::from_f64_lossy(2.0),
                F::from_f64_lossy(1.0),
            ],
        )
        .unwrap();
        let err = sygvd(
            client,
            GenEigType::AxEqLambdaBx,
            EigJob::ValuesOnly,
            Uplo::Lower,
            &a_bad,
            &b_bad,
        );
        assert!(
            matches!(err, Err(LibreSparseError::NotPositiveDefinite { .. })),
            "expected NotPositiveDefinite for indefinite B"
        );

        for &n in &[1usize, 8, 64, 128] {
            // Build symmetric A and well-conditioned SPD B = M^T M + (n*0.25) I.
            let mut a_sym = vec![0.0f64; n * n];
            let mut m_raw = vec![0.0f64; n * n];
            for j in 0..n {
                for i in 0..n {
                    m_raw[i + j * n] =
                        det_val((i as u64) * 131 + (j as u64) * 977 + (n as u64) * 17)
                            / (n as f64).sqrt();
                    if i <= j {
                        let v = det_val((i as u64) * 53 + (j as u64) * 293 + (n as u64) * 7);
                        a_sym[i + j * n] = v;
                        a_sym[j + i * n] = v;
                    }
                }
            }
            let mt = transpose_col_major(&m_raw, n, n);
            let mut b_spd = matmul_col_major(&mt, &m_raw, n, n, n);
            for i in 0..n {
                b_spd[i + i * n] += 2.0;
            }

            // Only test all 6 (itype x uplo) on n <= 64, and a representative set on n = 128 to keep test crisp.
            let combos: Vec<(GenEigType, Uplo)> = if n <= 64 {
                vec![
                    (GenEigType::AxEqLambdaBx, Uplo::Lower),
                    (GenEigType::AxEqLambdaBx, Uplo::Upper),
                    (GenEigType::AbxEqLambdaX, Uplo::Lower),
                    (GenEigType::AbxEqLambdaX, Uplo::Upper),
                    (GenEigType::BaxEqLambdaX, Uplo::Lower),
                    (GenEigType::BaxEqLambdaX, Uplo::Upper),
                ]
            } else {
                vec![
                    (GenEigType::AxEqLambdaBx, Uplo::Lower),
                    (GenEigType::AbxEqLambdaX, Uplo::Upper),
                    (GenEigType::BaxEqLambdaX, Uplo::Lower),
                ]
            };

            for (itype, uplo) in combos {
                // Corrupt the unreferenced triangle to verify sygvd only reads `uplo`.
                let mut a_in = a_sym.clone();
                let mut b_in = b_spd.clone();
                for j in 0..n {
                    for i in 0..n {
                        let unref = match uplo {
                            Uplo::Lower => i < j,
                            Uplo::Upper => i > j,
                        };
                        if unref {
                            a_in[i + j * n] = 9999.0;
                            b_in[i + j * n] = -9999.0;
                        }
                    }
                }

                let a_dev = DenseMatrix::from_col_major(
                    client,
                    n,
                    n,
                    &a_in
                        .iter()
                        .map(|&v| F::from_f64_lossy(v))
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let b_dev = DenseMatrix::from_col_major(
                    client,
                    n,
                    n,
                    &b_in
                        .iter()
                        .map(|&v| F::from_f64_lossy(v))
                        .collect::<Vec<_>>(),
                )
                .unwrap();

                let res = sygvd(
                    client,
                    itype,
                    EigJob::ValuesAndVectors,
                    uplo,
                    &a_dev,
                    &b_dev,
                )
                .unwrap_or_else(|e| panic!("sygvd failed n={n} {itype:?} {uplo:?}: {e}"));
                let w: Vec<f64> = res
                    .eigenvalues
                    .to_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let x: Vec<f64> = res
                    .eigenvectors
                    .as_ref()
                    .unwrap()
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();

                // Check ascending order of eigenvalues
                for i in 1..n {
                    assert!(
                        w[i] >= w[i - 1] - tol,
                        "sygvd eigenvalues unsorted n={n} {itype:?} {uplo:?}: {} > {}",
                        w[i - 1],
                        w[i]
                    );
                }

                // Build X * diag(w)
                let mut x_lam = vec![0.0; n * n];
                for j in 0..n {
                    for i in 0..n {
                        x_lam[i + j * n] = x[i + j * n] * w[j];
                    }
                }

                let (lhs, rhs) = match itype {
                    GenEigType::AxEqLambdaBx => {
                        let ax = matmul_col_major(&a_sym, &x, n, n, n);
                        let bx_lam = matmul_col_major(&b_spd, &x_lam, n, n, n);
                        (ax, bx_lam)
                    }
                    GenEigType::AbxEqLambdaX => {
                        let bx = matmul_col_major(&b_spd, &x, n, n, n);
                        let abx = matmul_col_major(&a_sym, &bx, n, n, n);
                        (abx, x_lam)
                    }
                    GenEigType::BaxEqLambdaX => {
                        let ax = matmul_col_major(&a_sym, &x, n, n, n);
                        let bax = matmul_col_major(&b_spd, &ax, n, n, n);
                        (bax, x_lam)
                    }
                };
                let rel_res =
                    frob_diff(&lhs, &rhs) / (frob_norm(&lhs).max(frob_norm(&rhs)).max(1.0));
                assert!(
                    rel_res < tol,
                    "sygvd residual failed n={n} {itype:?} {uplo:?}: rel_res={rel_res:e} (tol={tol:e})"
                );

                // Check B-orthogonality
                let xt = transpose_col_major(&x, n, n);
                let mut eye = vec![0.0; n * n];
                for i in 0..n {
                    eye[i + i * n] = 1.0;
                }
                let ortho_err = match itype {
                    GenEigType::AxEqLambdaBx | GenEigType::AbxEqLambdaX => {
                        let bx = matmul_col_major(&b_spd, &x, n, n, n);
                        let xtbx = matmul_col_major(&xt, &bx, n, n, n);
                        frob_diff(&xtbx, &eye) / (n as f64).sqrt()
                    }
                    GenEigType::BaxEqLambdaX => {
                        // X^T B^{-1} X = I  <=>  X X^T = B
                        let xxt = matmul_col_major(&x, &xt, n, n, n);
                        frob_diff(&xxt, &b_spd) / frob_norm(&b_spd).max(1.0)
                    }
                };
                assert!(
                    ortho_err < tol,
                    "sygvd B-orthogonality failed n={n} {itype:?} {uplo:?}: err={ortho_err:e}"
                );

                // Spot-check ValuesOnly agrees with ValuesAndVectors on n=8
                if n == 8 && uplo == Uplo::Lower {
                    let res_vo =
                        sygvd(client, itype, EigJob::ValuesOnly, uplo, &a_dev, &b_dev).unwrap();
                    assert!(res_vo.eigenvectors.is_none());
                    let w_vo: Vec<f64> = res_vo
                        .eigenvalues
                        .to_vec(client)
                        .unwrap()
                        .into_iter()
                        .map(|v| v.to_f64_val())
                        .collect();
                    let diff = frob_diff(&w, &w_vo) / frob_norm(&w).max(1.0);
                    assert!(
                        diff < tol,
                        "sygvd ValuesOnly mismatch n={n} {itype:?}: diff={diff:e}"
                    );
                }
            }
        }
    }

    pub fn check_sygvd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_sygvd::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod geev_suite {
    use cubecl::prelude::*;
    use libresparse::{
        BatchedDenseMatrix, DenseLdlt, DenseMatrix, DeviceVec, Diag, DirectSolver, EigJob, GeevJob,
        Inertia, SchurJob, Side, SvdJob, Transpose, UpdateSign, Uplo, VariableBatchedMatrix,
        cholupdate, cholupdate_rank_k, gees, geev, gehrd, gemm_vbatched, geqrf, geqrf_vbatched,
        gesvd_strided_batched, getrf_vbatched, getrs_vbatched, orghr, ormqr, ormqr_vbatched,
        potrf_uplo, potrf_vbatched, potrf_vbatched_device_status, potrs_vbatched, qr_append_row,
        qr_delete_col, qr_delete_row, qr_insert_col, qr_solve_vbatched, qrupdate_rank1,
        syevd_strided_batched, sytrf, sytrf_solve, sytrf_solve_mat, sytrs, sytrs_vec,
        trsm_vbatched,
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

    fn matmul_col_major(m: usize, n: usize, k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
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

    fn transpose_col_major(m: usize, n: usize, a: &[f64]) -> Vec<f64> {
        let mut at = vec![0.0f64; n * m];
        for j in 0..n {
            for i in 0..m {
                at[j + i * n] = a[i + j * m];
            }
        }
        at
    }

    fn frob_norm(a: &[f64]) -> f64 {
        a.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    fn ortho_error_cols(m: usize, k: usize, q: &[f64]) -> f64 {
        let qt = transpose_col_major(m, k, q);
        let qtq = matmul_col_major(k, k, m, &qt, q);
        let mut err_sq = 0.0f64;
        for j in 0..k {
            for i in 0..k {
                let target = if i == j { 1.0 } else { 0.0 };
                let d = qtq[i + j * k] - target;
                err_sq += d * d;
            }
        }
        err_sq.sqrt()
    }

    fn dense_to_f64<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        m: &DenseMatrix<R, F>,
    ) -> Vec<f64> {
        m.to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect()
    }

    fn vec_to_f64<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        v: &DeviceVec<R, F>,
    ) -> Vec<f64> {
        v.to_vec(client)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f64_val())
            .collect()
    }

    fn make_random_dense<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        m: usize,
        n: usize,
        seed_base: u64,
    ) -> (DenseMatrix<R, F>, Vec<f64>) {
        let mut data_f64 = Vec::with_capacity(m * n);
        let mut data_f = Vec::with_capacity(m * n);
        for idx in 0..(m * n) {
            let v = det_val(seed_base.wrapping_add(idx as u64 * 17 + 3));
            data_f64.push(v);
            data_f.push(F::from_f64(v));
        }
        let mat = DenseMatrix::from_col_major(client, m, n, &data_f).unwrap();
        (mat, data_f64)
    }

    fn make_spd<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        n: usize,
        seed_base: u64,
        diag_shift: f64,
    ) -> (DenseMatrix<R, F>, Vec<f64>) {
        let mut b = vec![0.0f64; n * n];
        for (idx, v) in b.iter_mut().enumerate() {
            *v = det_val(seed_base + idx as u64 * 13 + 7) / (n as f64).sqrt();
        }
        let bt = transpose_col_major(n, n, &b);
        let mut a = matmul_col_major(n, n, n, &bt, &b);
        for i in 0..n {
            a[i + i * n] += diag_shift;
        }
        let af: Vec<F> = a.iter().map(|&v| F::from_f64(v)).collect();
        let mat = DenseMatrix::from_col_major(client, n, n, &af).unwrap();
        (mat, a)
    }

    // ============================================================================
    // Pillar 1: gehrd / orghr / gees / geev
    // ============================================================================

    fn check_gehrd_gees_geev<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1.0e-11 } else { 2.0e-4 };

        // 1. GPU blocked gehrd + orghr on n = 100 (multi-panel nb = 32)
        {
            let n = 100;
            let (a_dev, a_f64) = make_random_dense::<R, F>(client, n, n, 1101);
            let h_res = gehrd(client, &a_dev).unwrap();
            let q_dev = orghr(client, &h_res).unwrap();

            let h_raw = dense_to_f64(client, &h_res.hessenberg);
            let q = dense_to_f64(client, &q_dev);
            // Extract upper Hessenberg H (zero below first subdiagonal).
            let mut h = vec![0.0f64; n * n];
            for j in 0..n {
                for i in 0..=(j + 1).min(n - 1) {
                    h[i + j * n] = h_raw[i + j * n];
                }
            }
            let oerr = ortho_error_cols(n, n, &q);
            assert!(
                oerr < tol * (n as f64).sqrt(),
                "orghr orthogonality failed: {oerr}"
            );
            let qt = transpose_col_major(n, n, &q);
            let qh = matmul_col_major(n, n, n, &q, &h);
            let recon = matmul_col_major(n, n, n, &qh, &qt);
            let rel = frob_diff(&a_f64, &recon) / frob_norm(&a_f64);
            assert!(
                rel < tol * (n as f64).sqrt(),
                "gehrd reconstruction failed: {rel}"
            );
        }

        // 2. gees on small (n = 28) and large GPU-Hessenberg + multi-shift AED (n = 140)
        for &n in &[28usize, 140usize] {
            let (a_dev, a_f64) = make_random_dense::<R, F>(client, n, n, 2200 + n as u64);
            let schur = gees(client, &a_dev, SchurJob::SchurAndVectors).unwrap();
            let t = dense_to_f64(client, &schur.schur_form);
            let q = dense_to_f64(client, schur.schur_vectors.as_ref().unwrap());
            let wr = vec_to_f64(client, &schur.eigenvalues_re);
            let wi = vec_to_f64(client, &schur.eigenvalues_im);

            // Verify quasi-upper-triangular structure: zero strictly below first subdiagonal,
            // and no two consecutive nonzero subdiagonals.
            for j in 0..n {
                for i in (j + 2)..n {
                    assert!(
                        t[i + j * n].abs() < tol,
                        "T[{i},{j}] = {} not zero (n={n})",
                        t[i + j * n]
                    );
                }
            }
            let mut i = 0usize;
            while i + 2 < n {
                if t[(i + 1) + i * n].abs() > tol {
                    assert!(
                        t[(i + 2) + (i + 1) * n].abs() < tol,
                        "consecutive subdiagonals nonzero at i={i} (n={n})"
                    );
                    i += 2;
                } else {
                    i += 1;
                }
            }

            // Orthogonality & reconstruction A = Q T Q^T
            let oerr = ortho_error_cols(n, n, &q);
            assert!(
                oerr < tol * (n as f64),
                "gees Q ortho failed (n={n}): {oerr}"
            );
            let qt = transpose_col_major(n, n, &q);
            let q_t = matmul_col_major(n, n, n, &q, &t);
            let recon = matmul_col_major(n, n, n, &q_t, &qt);
            let rel = frob_diff(&a_f64, &recon) / frob_norm(&a_f64);
            assert!(
                rel < tol * (n as f64),
                "gees reconstruction failed (n={n}): {rel}"
            );

            // Trace check: sum(wr) == trace(A) and sum(wi) == 0 (conjugate pairs)
            let trace_a: f64 = (0..n).map(|k| a_f64[k + k * n]).sum();
            let sum_wr: f64 = wr.iter().sum();
            let sum_wi: f64 = wi.iter().sum();
            assert!(
                (trace_a - sum_wr).abs() < tol * (n as f64) * frob_norm(&a_f64).max(1.0),
                "gees trace mismatch (n={n}): {trace_a} vs {sum_wr}"
            );
            assert!(sum_wi.abs() < tol * (n as f64), "sum(wi) != 0: {sum_wi}");
        }

        // 2b. GPU-resident multi-shift Francis QR + AED (`n = 512 >= GPU_SCHUR_MIN_N`) for `gees` & `geev`
        {
            let n = 512usize;
            let (a_dev, a_f64) = make_random_dense::<R, F>(client, n, n, 2900);
            let schur = gees(client, &a_dev, SchurJob::SchurAndVectors).unwrap();
            let t = dense_to_f64(client, &schur.schur_form);
            let q_dev = schur.schur_vectors.as_ref().unwrap();
            let wr = vec_to_f64(client, &schur.eigenvalues_re);
            let wi = vec_to_f64(client, &schur.eigenvalues_im);

            // Quasi-upper-triangular structure: zero below first subdiagonal, no consecutive 2x2 subdiags.
            for j in 0..n {
                for i in (j + 2)..n {
                    assert!(
                        t[i + j * n].abs() < tol,
                        "GPU gees T[{i},{j}] = {} not zero (n={n})",
                        t[i + j * n]
                    );
                }
            }
            let mut i = 0usize;
            while i + 2 < n {
                if t[(i + 1) + i * n].abs() > tol {
                    assert!(
                        t[(i + 2) + (i + 1) * n].abs() < tol,
                        "GPU gees consecutive subdiagonals nonzero at i={i} (n={n})"
                    );
                    i += 2;
                } else {
                    i += 1;
                }
            }

            // Verify Q^T Q = I and Q T Q^T = A on GPU via BLAS-3 `gemm` (fast even in debug builds).
            let mut qtq_dev = DenseMatrix::<R, F>::zeros(client, n, n);
            libresparse::gemm(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                F::from_f64(1.0),
                q_dev,
                q_dev,
                F::from_f64(0.0),
                &mut qtq_dev,
            )
            .unwrap();
            let qtq = dense_to_f64(client, &qtq_dev);
            let mut oerr_sq = 0.0f64;
            for j in 0..n {
                for r in 0..n {
                    let d = qtq[r + j * n] - if r == j { 1.0 } else { 0.0 };
                    oerr_sq += d * d;
                }
            }
            let oerr = oerr_sq.sqrt();
            assert!(
                oerr < tol * (n as f64),
                "GPU gees Q orthogonality failed (n={n}): {oerr}"
            );

            let mut qt_prod = DenseMatrix::<R, F>::zeros(client, n, n);
            libresparse::gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(1.0),
                q_dev,
                &schur.schur_form,
                F::from_f64(0.0),
                &mut qt_prod,
            )
            .unwrap();
            let mut recon_dev = DenseMatrix::<R, F>::zeros(client, n, n);
            libresparse::gemm(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                F::from_f64(1.0),
                &qt_prod,
                q_dev,
                F::from_f64(0.0),
                &mut recon_dev,
            )
            .unwrap();
            let recon = dense_to_f64(client, &recon_dev);
            let a_norm = frob_norm(&a_f64);
            let rel = frob_diff(&a_f64, &recon) / a_norm;
            assert!(
                rel < tol * (n as f64),
                "GPU gees reconstruction failed (n={n}): {rel}"
            );
            let trace_a: f64 = (0..n).map(|k| a_f64[k + k * n]).sum();
            let sum_wr: f64 = wr.iter().sum();
            let sum_wi: f64 = wi.iter().sum();
            assert!(
                (trace_a - sum_wr).abs() < tol * (n as f64) * a_norm,
                "GPU gees trace mismatch (n={n}): {trace_a} vs {sum_wr}"
            );
            assert!(
                sum_wi.abs() < tol * (n as f64),
                "GPU gees sum(wi) != 0: {sum_wi}"
            );

            // Verify GPU `geev` (eigenvalues-only + right eigenvectors) on n = 512.
            let ev_only = geev(client, &a_dev, GeevJob::None, GeevJob::None).unwrap();
            let ev_wr = vec_to_f64(client, &ev_only.eigenvalues_re);
            let ev_sum_wr: f64 = ev_wr.iter().sum();
            assert!(
                (trace_a - ev_sum_wr).abs() < tol * (n as f64) * a_norm,
                "GPU geev (vals-only) trace mismatch (n={n}): {trace_a} vs {ev_sum_wr}"
            );

            let ev_vr = geev(client, &a_dev, GeevJob::None, GeevJob::Compute).unwrap();
            let vr_dev = ev_vr.right_eigenvectors.as_ref().unwrap();
            let mut avr_dev = DenseMatrix::<R, F>::zeros(client, n, n);
            libresparse::gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &a_dev,
                vr_dev,
                F::from_f64(0.0),
                &mut avr_dev,
            )
            .unwrap();
            let avr = dense_to_f64(client, &avr_dev);
            let vr = dense_to_f64(client, vr_dev);
            let g_wr = vec_to_f64(client, &ev_vr.eigenvalues_re);
            let g_wi = vec_to_f64(client, &ev_vr.eigenvalues_im);
            let ev_tol = if F::is_f64() {
                1.0e-10 * (n as f64)
            } else {
                2.0e-3 * (n as f64).sqrt()
            };
            let mut j = 0usize;
            while j < n {
                if g_wi[j] == 0.0 {
                    let mut err_sq = 0.0;
                    for r in 0..n {
                        let d = avr[r + j * n] - g_wr[j] * vr[r + j * n];
                        err_sq += d * d;
                    }
                    let rel_j = err_sq.sqrt() / a_norm;
                    assert!(
                        rel_j < ev_tol,
                        "GPU geev real right eigenpair {j} residual too large (n={n}): {rel_j}"
                    );
                    j += 1;
                } else {
                    let mut err_sq = 0.0;
                    for r in 0..n {
                        let lv_re = g_wr[j] * vr[r + j * n] - g_wi[j] * vr[r + (j + 1) * n];
                        let lv_im = g_wr[j] * vr[r + (j + 1) * n] + g_wi[j] * vr[r + j * n];
                        err_sq += (avr[r + j * n] - lv_re).powi(2)
                            + (avr[r + (j + 1) * n] - lv_im).powi(2);
                    }
                    let rel_j = err_sq.sqrt() / a_norm;
                    assert!(
                        rel_j < ev_tol,
                        "GPU geev complex right eigenpair {j} residual too large (n={n}): {rel_j}"
                    );
                    j += 2;
                }
            }
        }

        // 3. geev left & right eigenvectors on well-conditioned, non-normal, and badly-scaled matrices
        for &(n, scaled) in &[(24usize, false), (24usize, true), (128usize, false)] {
            let mut a_f64 = vec![0.0f64; n * n];
            for j in 0..n {
                for i in 0..n {
                    let mut v = det_val(3300 + (i * n + j) as u64 * 19 + n as u64);
                    if scaled {
                        // Badly scaled similarity transform D A D^{-1} testing Parlett-Reinsch balancing!
                        let si = 2.0f64.powi(((i % 7) as i32) * 2 - 6);
                        let sj = 2.0f64.powi(((j % 7) as i32) * 2 - 6);
                        v *= si / sj;
                    }
                    a_f64[i + j * n] = v;
                }
            }
            let af: Vec<F> = a_f64.iter().map(|&v| F::from_f64(v)).collect();
            let a_dev = DenseMatrix::from_col_major(client, n, n, &af).unwrap();
            let res = geev(client, &a_dev, GeevJob::Compute, GeevJob::Compute).unwrap();

            let wr = vec_to_f64(client, &res.eigenvalues_re);
            let wi = vec_to_f64(client, &res.eigenvalues_im);
            let vr = dense_to_f64(client, res.right_eigenvectors.as_ref().unwrap());
            let vl = dense_to_f64(client, res.left_eigenvectors.as_ref().unwrap());
            let a_norm = frob_norm(&a_f64).max(1.0);
            let ev_tol = if F::is_f64() {
                1.0e-10 * (n as f64)
            } else if scaled {
                5.0e-3 * (n as f64).sqrt()
            } else {
                1.0e-3 * (n as f64).sqrt()
            };

            // Check right eigenvectors: A v_R = lambda v_R
            let mut j = 0usize;
            while j < n {
                if wi[j] == 0.0 {
                    let mut err_sq = 0.0;
                    for i in 0..n {
                        let mut av = 0.0;
                        for k in 0..n {
                            av += a_f64[i + k * n] * vr[k + j * n];
                        }
                        let d = av - wr[j] * vr[i + j * n];
                        err_sq += d * d;
                    }
                    let rel = err_sq.sqrt() / a_norm;
                    assert!(
                        rel < ev_tol,
                        "geev real right eigenpair {j} residual too large (n={n}, scaled={scaled}): {rel}"
                    );
                    j += 1;
                } else {
                    // Complex conjugate pair (j, j+1): v = vr[:, j] + i * vr[:, j+1]
                    let mut err_sq = 0.0;
                    for i in 0..n {
                        let mut av_re = 0.0;
                        let mut av_im = 0.0;
                        for k in 0..n {
                            av_re += a_f64[i + k * n] * vr[k + j * n];
                            av_im += a_f64[i + k * n] * vr[k + (j + 1) * n];
                        }
                        let lv_re = wr[j] * vr[i + j * n] - wi[j] * vr[i + (j + 1) * n];
                        let lv_im = wr[j] * vr[i + (j + 1) * n] + wi[j] * vr[i + j * n];
                        err_sq += (av_re - lv_re).powi(2) + (av_im - lv_im).powi(2);
                    }
                    let rel = err_sq.sqrt() / a_norm;
                    assert!(
                        rel < ev_tol,
                        "geev complex right eigenpair {j} residual too large (n={n}, scaled={scaled}): {rel}"
                    );
                    j += 2;
                }
            }

            // Check left eigenvectors: v_L^H A = lambda v_L^H  <=>  A^T conj(v_L) = lambda conj(v_L)
            let mut j = 0usize;
            while j < n {
                if wi[j] == 0.0 {
                    let mut err_sq = 0.0;
                    for i in 0..n {
                        let mut atv = 0.0;
                        for k in 0..n {
                            atv += a_f64[k + i * n] * vl[k + j * n];
                        }
                        let d = atv - wr[j] * vl[i + j * n];
                        err_sq += d * d;
                    }
                    let rel = err_sq.sqrt() / a_norm;
                    assert!(
                        rel < ev_tol,
                        "geev real left eigenpair {j} residual too large (n={n}, scaled={scaled}): {rel}"
                    );
                    j += 1;
                } else {
                    // v_L = u + i w => conj(v_L) = u - i w; A^T (u - i w) = (wr + i wi)(u - i w)
                    // Re: A^T u = wr * u + wi * w
                    // Im: -A^T w = wi * u - wr * w  =>  A^T w = wr * w - wi * u
                    let mut err_sq = 0.0;
                    for i in 0..n {
                        let mut atu = 0.0;
                        let mut atw = 0.0;
                        for k in 0..n {
                            atu += a_f64[k + i * n] * vl[k + j * n];
                            atw += a_f64[k + i * n] * vl[k + (j + 1) * n];
                        }
                        let r_re = atu - (wr[j] * vl[i + j * n] + wi[j] * vl[i + (j + 1) * n]);
                        let r_im = atw - (wr[j] * vl[i + (j + 1) * n] - wi[j] * vl[i + j * n]);
                        err_sq += r_re * r_re + r_im * r_im;
                    }
                    let rel = err_sq.sqrt() / a_norm;
                    assert!(
                        rel < ev_tol,
                        "geev complex left eigenpair {j} residual too large (n={n}, scaled={scaled}): {rel}"
                    );
                    j += 2;
                }
            }
        }
    }

    pub fn check_geev<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_gehrd_gees_geev::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn syevd() {
                let client = $get_client;
                syevd_gesvd_suite::check_syevd::<$runtime, $float>(&client);
            }

            #[test]
            fn gesvd() {
                let client = $get_client;
                syevd_gesvd_suite::check_gesvd::<$runtime, $float>(&client);
            }

            #[test]
            fn sygvd() {
                let client = $get_client;
                sygvd_suite::check_sygvd::<$runtime, $float>(&client);
            }

            #[test]
            fn gehrd_gees_geev() {
                let client = $get_client;
                geev_suite::check_geev::<$runtime, $float>(&client);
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
