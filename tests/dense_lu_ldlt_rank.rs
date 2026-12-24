//! Integration tests for dense LU (`lu`), pivoted QR & SVD least squares (`geqp3`, `svd::gelsd`),
//! dense symmetric indefinite Bunch–Kaufman (`sytrf`, `DenseLdlt`), and low-rank Cholesky/QR
//! updates (`rank_updates`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod dense_lu_suite {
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

            let x_true: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 404)))
                .collect();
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
                &b_nt
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            let b_tr_dev = DeviceVec::from_slice(
                client,
                &b_tr
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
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

    pub fn check_dense_lu<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_dense_lu::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod geqp3_gelsd_suite {
    use std::cell::Cell;

    use cubecl::prelude::*;
    use libresparse::{
        BlockSchurEliminator, CsrMatrix, CsrTransposePair, DenseMatrix, DeviceVec, FcgConfig,
        FcgSolver, FgmresSolver, GmresConfig, IdentityPreconditioner, IdrsConfig, IdrsSolver,
        Ilu0Preconditioner, IterativeConfig, JacobiPreconditioner, LibreSparseError,
        LinearOperator, LsmrSolver, LsqrSolver, Ordering, Preconditioner, SparseCholesky,
        Transpose, VbsrMatrix, fcg_solve, fgmres_solve, gelsd, gelsd_mat, gemv, geqp3, idrs_solve,
        lsmr_solve, lsqr_solve, ormqr, pcg_solve, potrf, potrs_vec, qr_pivoted_solve,
        qr_pivoted_solve_mat, vbsr_spmv, vbsr_spmv_op,
    };
    #[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
    use libresparse::{
        DenseLu, LdltConfig, RefinementConfig, SparseLdlt, SparseLu, SparseLuConfig,
        mixed_precision_dense_lu_solve, mixed_precision_gmres_ir_refine,
        mixed_precision_sparse_ldlt_solve, mixed_precision_sparse_lu_solve,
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
        for (&a, &b) in got.iter().zip(expected.iter()) {
            let d = a.to_f64_val() - b.to_f64_val();
            num += d * d;
            den += b.to_f64_val() * b.to_f64_val();
        }
        let den = den.sqrt();
        if den > 0.0 {
            num.sqrt() / den
        } else {
            num.sqrt()
        }
    }

    /// Build a 2D convection-diffusion nonsymmetric CSR matrix (`nx * ny`).
    fn build_convdiff_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        conv: f64,
    ) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((i - nx, -1.0 - conv));
                }
                if x > 0 {
                    entries.push((i - 1, -1.0 - 0.5 * conv));
                }
                entries.push((i, 4.5 + 1.5 * conv));
                if x + 1 < nx {
                    entries.push((i + 1, -1.0 + 0.5 * conv));
                }
                if y + 1 < ny {
                    entries.push((i + nx, -1.0 + conv));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_ind.push(c as i32);
                    values.push(F::from_f64_lossy(v));
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
        (row_ptr, col_ind, values)
    }

    /// Build a 2D SPD Poisson CSR matrix (`nx * ny`) with diagonal shift `diag_add`.
    fn build_spd_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        diag_add: f64,
    ) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((i - nx, -1.0));
                }
                if x > 0 {
                    entries.push((i - 1, -1.0));
                }
                entries.push((i, 4.0 + diag_add));
                if x + 1 < nx {
                    entries.push((i + 1, -1.0));
                }
                if y + 1 < ny {
                    entries.push((i + nx, -1.0));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_ind.push(c as i32);
                    values.push(F::from_f64_lossy(v));
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
        (row_ptr, col_ind, values)
    }

    /// Build a symmetric indefinite 2D Helmholtz-like CSR matrix (negative & positive diagonal blocks).
    #[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
    fn build_indefinite_2d<F: TestFloat>(nx: usize, ny: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((i - nx, -1.0));
                }
                if x > 0 {
                    entries.push((i - 1, -1.0));
                }
                let d = if (x + y) % 2 == 0 { 5.2 } else { -4.8 };
                entries.push((i, d));
                if x + 1 < nx {
                    entries.push((i + 1, -1.0));
                }
                if y + 1 < ny {
                    entries.push((i + nx, -1.0));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_ind.push(c as i32);
                    values.push(F::from_f64_lossy(v));
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
        (row_ptr, col_ind, values)
    }

    /// Variable preconditioner that intentionally perturbs its diagonal scaling every call
    /// (tests FGMRES & FCG resilience to non-stationary preconditioners).
    struct VariableDiagPrecond<R: Runtime, F: Float + CubeElement> {
        n: usize,
        inv_diag_a: DeviceVec<R, F>,
        inv_diag_b: DeviceVec<R, F>,
        step: Cell<usize>,
    }

    impl<R: Runtime, F: TestFloat> Preconditioner<R, F> for VariableDiagPrecond<R, F> {
        fn apply(
            &self,
            client: &ComputeClient<R>,
            r: &DeviceVec<R, F>,
            z: &mut DeviceVec<R, F>,
        ) -> libresparse::Result<()> {
            let s = self.step.get();
            self.step.set(s + 1);
            let d = if s.is_multiple_of(2) {
                &self.inv_diag_a
            } else {
                &self.inv_diag_b
            };
            let rv = r.to_vec(client)?;
            let dv = d.to_vec(client)?;
            let zv: Vec<F> = (0..self.n)
                .map(|i| F::from_f64_lossy(rv[i].to_f64_val() * dv[i].to_f64_val()))
                .collect();
            z.write_slice(client, &zv)
        }
    }

    // ============================================================================
    // 4. Rank-Revealing Dense Least Squares (`geqp3`, `qr_pivoted_solve`, `gelsd`)
    // ============================================================================

    fn test_geqp3_and_gelsd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

        // 4A. geqp3 factorization on multi-panel tall matrix (m = 96, n = 48, spans > 1 NB=32 panel).
        let (m, n) = (96usize, 48usize);
        let a_host: Vec<F> = (0..m * n)
            .map(|i| F::from_f64_lossy(det_val(12000 + i as u64)))
            .collect();
        let a_orig = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();
        let mut qr = a_orig.clone_device(client);
        let res = geqp3(client, &mut qr).expect("geqp3 tall");
        assert_eq!(res.jpvt.len(), n);

        // Verify jpvt is a valid permutation of 0..n.
        let mut seen = vec![false; n];
        for &p in &res.jpvt {
            assert!(p < n && !seen[p], "invalid jpvt permutation");
            seen[p] = true;
        }

        // Reconstruct Q * R via ormqr(NoTrans, R_padded) and compare with A * P.
        let qr_host = qr.to_col_major_vec(client).unwrap();
        let mut r_padded = vec![F::new(0.0); m * n];
        for c in 0..n {
            for r in 0..=c.min(m - 1) {
                r_padded[r + c * m] = qr_host[r + c * m];
            }
        }
        // Check non-increasing diagonal magnitudes of R.
        for i in 0..(n - 1) {
            let d0 = qr_host[i + i * m].to_f64_val().abs();
            let d1 = qr_host[(i + 1) + (i + 1) * m].to_f64_val().abs();
            assert!(
                d0 + 1e-5 >= d1,
                "geqp3 R diagonal not non-increasing at {i}: |R[{i},{i}]|={d0:e} < {d1:e}"
            );
        }

        let mut q_times_r = DenseMatrix::from_col_major(client, m, n, &r_padded).unwrap();
        ormqr(client, Transpose::NoTrans, &qr, &res.tau, &mut q_times_r).unwrap();
        let qr_recon = q_times_r.to_col_major_vec(client).unwrap();

        let mut ap_host = vec![F::new(0.0); m * n];
        for (j, &orig_c) in res.jpvt.iter().enumerate() {
            for r in 0..m {
                ap_host[r + j * m] = a_host[r + orig_c * m];
            }
        }
        assert!(
            rel_err(&qr_recon, &ap_host) < tol,
            "geqp3 ||AP - QR||/||A|| = {:e}",
            rel_err(&qr_recon, &ap_host)
        );

        // 4B. Rank-deficient matrix (m = 64, n = 40, exact rank = 15): test geqp3, qr_pivoted_solve, gelsd.
        let (mr, nr, true_rank) = (64usize, 40usize, 15usize);
        let mut u_fac = vec![0.0f64; mr * true_rank];
        let mut v_fac = vec![0.0f64; true_rank * nr];
        for (i, val) in u_fac.iter_mut().enumerate() {
            *val = det_val(15000 + i as u64);
        }
        for (i, val) in v_fac.iter_mut().enumerate() {
            *val = det_val(17000 + i as u64);
        }
        let mut a_rd_col = vec![F::new(0.0); mr * nr];
        for c in 0..nr {
            for r in 0..mr {
                let mut s = 0.0;
                for p in 0..true_rank {
                    s += u_fac[r + p * mr] * v_fac[p + c * true_rank];
                }
                a_rd_col[r + c * mr] = F::from_f64_lossy(s);
            }
        }
        let a_rd = DenseMatrix::from_col_major(client, mr, nr, &a_rd_col).unwrap();
        let b_rd_host: Vec<F> = (0..mr)
            .map(|i| F::from_f64_lossy(det_val(19000 + i as u64)))
            .collect();
        let b_rd = DeviceVec::from_slice(client, &b_rd_host);
        let rcond = Some(if F::is_f64() { 1e-10 } else { 1e-4 });

        let qrp = qr_pivoted_solve(client, &a_rd, &b_rd, rcond).expect("qr_pivoted_solve");
        assert_eq!(
            qrp.rank, true_rank,
            "qr_pivoted_solve detected rank {} != {true_rank}",
            qrp.rank
        );

        let gsd = gelsd(client, &a_rd, &b_rd, rcond).expect("gelsd rank-deficient");
        assert_eq!(
            gsd.rank, true_rank,
            "gelsd detected rank {} != {true_rank}",
            gsd.rank
        );

        // Both qr_pivoted_solve and gelsd must achieve identical minimal residual ||A x - b||_2,
        // normal residual A^T (A x - b) == 0, and gelsd must have <= 2-norm of x!
        let mut r_qrp = b_rd.clone_device(client);
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &a_rd,
            &qrp.x,
            F::new(-1.0),
            &mut r_qrp,
        )
        .unwrap();
        let mut r_gsd = b_rd.clone_device(client);
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &a_rd,
            &gsd.x,
            F::new(-1.0),
            &mut r_gsd,
        )
        .unwrap();

        let mut at_r_qrp = DeviceVec::zeros(client, nr);
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &a_rd,
            &r_qrp,
            F::new(0.0),
            &mut at_r_qrp,
        )
        .unwrap();
        let mut at_r_gsd = DeviceVec::zeros(client, nr);
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &a_rd,
            &r_gsd,
            F::new(0.0),
            &mut at_r_gsd,
        )
        .unwrap();

        let norm_vec = |v: &[F]| -> f64 {
            v.iter()
                .map(|&x| x.to_f64_val() * x.to_f64_val())
                .sum::<f64>()
                .sqrt()
        };
        let res_qrp = norm_vec(&r_qrp.to_vec(client).unwrap());
        let res_gsd = norm_vec(&r_gsd.to_vec(client).unwrap());
        assert!(
            (res_qrp - res_gsd).abs() / res_gsd.max(1.0) < tol,
            "residual mismatch: qrp={res_qrp:e}, gelsd={res_gsd:e}"
        );
        let b_nrm = norm_vec(&b_rd_host);
        let at_tol = if F::is_f64() { 1e-10 } else { 2e-3 };
        assert!(
            norm_vec(&at_r_qrp.to_vec(client).unwrap()) / b_nrm < at_tol,
            "qr_pivoted_solve normal residual too large"
        );
        assert!(
            norm_vec(&at_r_gsd.to_vec(client).unwrap()) / b_nrm < at_tol,
            "gelsd normal residual too large"
        );

        let x_qrp_norm = norm_vec(&qrp.x.to_vec(client).unwrap());
        let x_gsd_norm = norm_vec(&gsd.x.to_vec(client).unwrap());
        assert!(
            x_gsd_norm <= x_qrp_norm * (1.0 + 1e-4),
            "gelsd solution should be minimum-norm: ||x_gsd||={x_gsd_norm:e} > ||x_qrp||={x_qrp_norm:e}"
        );

        // 4C. Multi-RHS rank-deficient qr_pivoted_solve_mat and gelsd_mat.
        let nrhs = 3usize;
        let b_mat_host: Vec<F> = (0..mr * nrhs)
            .map(|i| F::from_f64_lossy(det_val(21000 + i as u64)))
            .collect();
        let b_mat = DenseMatrix::from_col_major(client, mr, nrhs, &b_mat_host).unwrap();
        let qrp_m = qr_pivoted_solve_mat(client, &a_rd, &b_mat, rcond).unwrap();
        let gsd_m = gelsd_mat(client, &a_rd, &b_mat, rcond).unwrap();
        assert_eq!(qrp_m.rank, true_rank);
        assert_eq!(gsd_m.rank, true_rank);

        // 4D. Underdetermined (m = 20, n = 45) minimum-norm gelsd: A x == b exactly!
        let (mu, nu) = (20usize, 45usize);
        let a_u_host: Vec<F> = (0..mu * nu)
            .map(|i| F::from_f64_lossy(det_val(25000 + i as u64)))
            .collect();
        let a_u = DenseMatrix::from_col_major(client, mu, nu, &a_u_host).unwrap();
        let b_u_host: Vec<F> = (0..mu)
            .map(|i| F::from_f64_lossy(det_val(27000 + i as u64)))
            .collect();
        let b_u = DeviceVec::from_slice(client, &b_u_host);

        let gsd_u = gelsd(client, &a_u, &b_u, None).expect("gelsd underdetermined");
        assert_eq!(gsd_u.rank, mu);
        let mut ax_u = DeviceVec::zeros(client, mu);
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &a_u,
            &gsd_u.x,
            F::new(0.0),
            &mut ax_u,
        )
        .unwrap();
        assert!(
            rel_err(&ax_u.to_vec(client).unwrap(), &b_u_host) < tol,
            "underdetermined gelsd ||Ax - b||/||b|| = {:e}",
            rel_err(&ax_u.to_vec(client).unwrap(), &b_u_host)
        );
    }

    pub fn check_geqp3_and_gelsd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_geqp3_and_gelsd::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod sytrf_rank_suite {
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
    // Pillar 2: sytrf / sytrs / DenseLdlt
    // ============================================================================

    fn check_sytrf_and_dense_ldlt<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1.0e-11 } else { 5.0e-4 };

        // 1. Multi-panel KKT saddle-point matrix (n = 140: 90 positive, 50 negative, ZERO bottom-right block
        //    forcing extensive 2x2 Bunch-Kaufman pivots!) tested for BOTH Uplo::Lower and Uplo::Upper!
        let n_pos = 90usize;
        let n_neg = 50usize;
        let n = n_pos + n_neg;
        let mut kkt = vec![0.0f64; n * n];
        // Top-left SPD block H (n_pos x n_pos)
        for j in 0..n_pos {
            for i in 0..n_pos {
                let v = if i == j {
                    5.0 + 0.01 * (i as f64)
                } else {
                    0.02 * det_val(4400 + (i.min(j) * n + i.max(j)) as u64)
                };
                kkt[i + j * n] = v;
            }
        }
        // Off-diagonal constraint block B (n_neg x n_pos) with full row rank, bottom-right block = 0!
        for r in 0..n_neg {
            for c in 0..n_pos {
                let v = if c == r {
                    2.5
                } else {
                    0.05 * det_val(5500 + (r * n_pos + c) as u64)
                };
                kkt[(n_pos + r) + c * n] = v;
                kkt[c + (n_pos + r) * n] = v;
            }
        }
        let kkt_f: Vec<F> = kkt.iter().map(|&v| F::from_f64(v)).collect();
        let kkt_dev = DenseMatrix::from_col_major(client, n, n, &kkt_f).unwrap();

        // Multi-RHS ground truth B = A * X_true
        let nrhs = 12usize;
        let mut x_true = vec![0.0f64; n * nrhs];
        for (idx, v) in x_true.iter_mut().enumerate() {
            *v = det_val(6600 + idx as u64 * 11);
        }
        let b_f64 = matmul_col_major(n, nrhs, n, &kkt, &x_true);
        let b_f: Vec<F> = b_f64.iter().map(|&v| F::from_f64(v)).collect();
        let b_dev = DenseMatrix::from_col_major(client, n, nrhs, &b_f).unwrap();

        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            let mut fac = kkt_dev.clone_device(client);
            let piv = sytrf(client, uplo, &mut fac).unwrap();
            assert_eq!(
                piv.inertia(),
                Inertia {
                    positive: n_pos,
                    negative: n_neg,
                    zero: 0,
                },
                "KKT inertia mismatch for {uplo:?}"
            );
            assert!(!piv.is_singular());

            let mut x_mat = b_dev.clone_device(client);
            sytrs(client, uplo, &fac, &piv, &mut x_mat).unwrap();
            let x_got = dense_to_f64(client, &x_mat);
            let rel = frob_diff(&x_got, &x_true) / frob_norm(&x_true);
            assert!(
                rel < tol * (n as f64),
                "sytrs multi-RHS failed ({uplo:?}): {rel}"
            );

            // Single-RHS via sytrs_vec & sytrf_solve & DenseLdlt DirectSolver trait
            let b0_f: Vec<F> = b_f[..n].to_vec();
            let b0_dev = DeviceVec::from_slice(client, &b0_f);
            let mut x0_dev = b0_dev.clone_device(client);
            sytrs_vec(client, uplo, &fac, &piv, &mut x0_dev).unwrap();
            let x0_got = vec_to_f64(client, &x0_dev);
            let rel0 = frob_diff(&x0_got, &x_true[..n]) / frob_norm(&x_true[..n]);
            assert!(
                rel0 < tol * (n as f64),
                "sytrs_vec failed ({uplo:?}): {rel0}"
            );

            let (x_conv, in_conv) = sytrf_solve(client, uplo, &kkt_dev, &b0_dev).unwrap();
            assert_eq!(in_conv, piv.inertia());
            let rel_c =
                frob_diff(&vec_to_f64(client, &x_conv), &x_true[..n]) / frob_norm(&x_true[..n]);
            assert!(
                rel_c < tol * (n as f64),
                "sytrf_solve failed ({uplo:?}): {rel_c}"
            );

            let (xm_conv, _) = sytrf_solve_mat(client, uplo, &kkt_dev, &b_dev).unwrap();
            let rel_m = frob_diff(&dense_to_f64(client, &xm_conv), &x_true) / frob_norm(&x_true);
            assert!(
                rel_m < tol * (n as f64),
                "sytrf_solve_mat failed ({uplo:?}): {rel_m}"
            );

            let mut solver = DenseLdlt::factorize_new(client, uplo, &kkt_dev).unwrap();
            assert_eq!(solver.inertia(), piv.inertia());
            let mut x_trait = DeviceVec::<R, F>::zeros(client, n);
            solver.solve(client, &b0_dev, &mut x_trait).unwrap();
            let rel_t =
                frob_diff(&vec_to_f64(client, &x_trait), &x_true[..n]) / frob_norm(&x_true[..n]);
            assert!(
                rel_t < tol * (n as f64),
                "DenseLdlt::solve failed ({uplo:?}): {rel_t}"
            );
        }

        // 1b. Pure zero-diagonal symmetric indefinite matrix (n = 80) forcing 2x2 pivots in BOTH Lower & Upper!
        {
            let m = 80usize;
            let half = m / 2;
            let mut z_f64 = vec![0.0f64; m * m];
            for r in 0..half {
                for c in 0..half {
                    let v = if r == c {
                        3.0
                    } else {
                        0.05 * det_val(6800 + (r * half + c) as u64)
                    };
                    z_f64[(half + r) + c * m] = v;
                    z_f64[c + (half + r) * m] = v;
                }
            }
            let zf: Vec<F> = z_f64.iter().map(|&v| F::from_f64(v)).collect();
            let z_dev = DenseMatrix::from_col_major(client, m, m, &zf).unwrap();
            let xt: Vec<f64> = (0..m).map(|i| det_val(6900 + i as u64)).collect();
            let bt = matmul_col_major(m, 1, m, &z_f64, &xt);
            let bt_dev = DeviceVec::from_slice(
                client,
                &bt.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            for &uplo in &[Uplo::Lower, Uplo::Upper] {
                let mut fac = z_dev.clone_device(client);
                let piv = sytrf(client, uplo, &mut fac).unwrap();
                assert_eq!(
                    piv.inertia(),
                    Inertia {
                        positive: half,
                        negative: half,
                        zero: 0,
                    },
                    "zero-diag inertia mismatch ({uplo:?})"
                );
                assert!(
                    piv.ipiv().iter().any(|&p| p < 0),
                    "expected 2x2 pivots on zero-diag matrix ({uplo:?})"
                );
                let mut x_out = bt_dev.clone_device(client);
                sytrs_vec(client, uplo, &fac, &piv, &mut x_out).unwrap();
                let rel = frob_diff(&vec_to_f64(client, &x_out), &xt) / frob_norm(&xt);
                assert!(
                    rel < tol * (m as f64),
                    "zero-diag sytrs_vec failed ({uplo:?}): {rel}"
                );
            }
        }

        // 2. Singular matrix detection & exact zero-inertia count
        {
            let m = 16usize;
            let mut s_f64 = vec![0.0f64; m * m];
            for i in 0..m {
                s_f64[i + i * m] = if i < 6 {
                    3.0
                } else if i < 11 {
                    -2.0
                } else {
                    0.0
                };
            }
            let sf: Vec<F> = s_f64.iter().map(|&v| F::from_f64(v)).collect();
            let mut s_dev = DenseMatrix::from_col_major(client, m, m, &sf).unwrap();
            let piv = sytrf(client, Uplo::Lower, &mut s_dev).unwrap();
            assert!(piv.is_singular());
            assert_eq!(piv.first_zero_pivot(), 12);
            assert_eq!(
                piv.inertia(),
                Inertia {
                    positive: 6,
                    negative: 5,
                    zero: 5,
                }
            );
            let mut rhs = DeviceVec::<R, F>::from_slice(client, &vec![F::from_f64(1.0); m]);
            assert!(sytrs_vec(client, Uplo::Lower, &s_dev, &piv, &mut rhs).is_err());
        }
    }

    // ============================================================================
    // Pillar 3: Cholesky & QR Low-Rank Updates
    // ============================================================================

    fn check_rank_updates<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1.0e-11 } else { 5.0e-4 };

        // 1. cholupdate (Lower & Upper, Update & Downdate) + cholupdate_rank_k
        let n = 140usize;
        let (a_dev, a_f64) = make_spd::<R, F>(client, n, 7701, 10.0);
        let x_f64: Vec<f64> = (0..n).map(|i| 0.15 * det_val(7800 + i as u64)).collect();
        let x_f: Vec<F> = x_f64.iter().map(|&v| F::from_f64(v)).collect();
        let x_dev = DeviceVec::from_slice(client, &x_f);

        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            let mut fac = a_dev.clone_device(client);
            potrf_uplo(client, uplo, &mut fac).unwrap();

            // Rank-1 update: A + x x^T
            cholupdate(client, uplo, &mut fac, &x_dev, UpdateSign::Update).unwrap();
            let f_up = dense_to_f64(client, &fac);
            let recon_up = reconstruct_chol(n, uplo, &f_up);
            let mut target_up = a_f64.clone();
            for j in 0..n {
                for i in 0..n {
                    target_up[i + j * n] += x_f64[i] * x_f64[j];
                }
            }
            let rel_up = frob_diff(&recon_up, &target_up) / frob_norm(&target_up);
            assert!(
                rel_up < tol * (n as f64).sqrt(),
                "cholupdate Update failed ({uplo:?}): {rel_up}"
            );

            // Rank-1 downdate back to A!
            cholupdate(client, uplo, &mut fac, &x_dev, UpdateSign::Downdate).unwrap();
            let f_dn = dense_to_f64(client, &fac);
            let recon_dn = reconstruct_chol(n, uplo, &f_dn);
            let rel_dn = frob_diff(&recon_dn, &a_f64) / frob_norm(&a_f64);
            assert!(
                rel_dn < tol * (n as f64),
                "cholupdate Downdate failed ({uplo:?}): {rel_dn}"
            );

            // Non-SPD downdate must error cleanly
            let huge_f: Vec<F> = (0..n).map(|_| F::from_f64(100.0)).collect();
            let huge_dev = DeviceVec::from_slice(client, &huge_f);
            let mut fac_bad = fac.clone_device(client);
            assert!(
                cholupdate(client, uplo, &mut fac_bad, &huge_dev, UpdateSign::Downdate).is_err()
            );

            // Rank-k update + downdate (k = 6)
            let k = 6usize;
            let (v_dev, v_f64) = make_random_dense::<R, F>(client, n, k, 7900);
            let mut fac_k = fac.clone_device(client);
            cholupdate_rank_k(client, uplo, &mut fac_k, &v_dev, UpdateSign::Update).unwrap();
            let vt = transpose_col_major(n, k, &v_f64);
            let vvt = matmul_col_major(n, n, k, &v_f64, &vt);
            let target_k: Vec<f64> = a_f64.iter().zip(vvt.iter()).map(|(a, b)| a + b).collect();
            let recon_k = reconstruct_chol(n, uplo, &dense_to_f64(client, &fac_k));
            let rel_k = frob_diff(&recon_k, &target_k) / frob_norm(&target_k);
            assert!(
                rel_k < tol * (n as f64),
                "cholupdate_rank_k Update failed ({uplo:?}): {rel_k}"
            );

            cholupdate_rank_k(client, uplo, &mut fac_k, &v_dev, UpdateSign::Downdate).unwrap();
            let recon_k0 = reconstruct_chol(n, uplo, &dense_to_f64(client, &fac_k));
            let rel_k0 = frob_diff(&recon_k0, &a_f64) / frob_norm(&a_f64);
            assert!(
                rel_k0 < tol * (n as f64),
                "cholupdate_rank_k Downdate failed ({uplo:?}): {rel_k0}"
            );
        }

        // 2. QR updates: qrupdate_rank1, qr_insert_col, qr_delete_col, qr_append_row, qr_delete_row
        //    Test BOTH full Q (m x m) and thin Q (m x n) on rectangular m = 96, n = 48!
        let m = 96usize;
        let n_qr = 48usize;
        let (a_qr_dev, a_qr_f64) = make_random_dense::<R, F>(client, m, n_qr, 8100);
        let mut qr_raw = a_qr_dev.clone_device(client);
        let tau = geqrf(client, &mut qr_raw).unwrap();
        let qr_raw_f64 = dense_to_f64(client, &qr_raw);

        // Build explicit full Q (m x m) and R_full (m x n)
        let mut eye_m = vec![F::from_f64(0.0); m * m];
        for i in 0..m {
            eye_m[i + i * m] = F::from_f64(1.0);
        }
        let mut q_full = DenseMatrix::from_col_major(client, m, m, &eye_m).unwrap();
        ormqr(client, Transpose::NoTrans, &qr_raw, &tau, &mut q_full).unwrap();
        let mut r_full_f = vec![F::from_f64(0.0); m * n_qr];
        for j in 0..n_qr {
            for i in 0..=j {
                r_full_f[i + j * m] = F::from_f64(qr_raw_f64[i + j * m]);
            }
        }
        let r_full = DenseMatrix::from_col_major(client, m, n_qr, &r_full_f).unwrap();

        // Build explicit thin Q (m x n) and R_thin (n x n)
        let q_full_f64 = dense_to_f64(client, &q_full);
        let q_thin_f: Vec<F> = q_full_f64[..m * n_qr]
            .iter()
            .map(|&v| F::from_f64(v))
            .collect();
        let q_thin = DenseMatrix::from_col_major(client, m, n_qr, &q_thin_f).unwrap();
        let mut r_thin_f = vec![F::from_f64(0.0); n_qr * n_qr];
        for j in 0..n_qr {
            for i in 0..=j {
                r_thin_f[i + j * n_qr] = F::from_f64(qr_raw_f64[i + j * m]);
            }
        }
        let r_thin = DenseMatrix::from_col_major(client, n_qr, n_qr, &r_thin_f).unwrap();

        // 2a. qrupdate_rank1 (both full and thin Q!)
        let u_f64: Vec<f64> = (0..m).map(|i| det_val(8200 + i as u64)).collect();
        let v_f64: Vec<f64> = (0..n_qr).map(|i| det_val(8300 + i as u64)).collect();
        let u_dev = DeviceVec::from_slice(
            client,
            &u_f64.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>(),
        );
        let v_dev = DeviceVec::from_slice(
            client,
            &v_f64.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>(),
        );
        let mut target_r1 = a_qr_f64.clone();
        for j in 0..n_qr {
            for i in 0..m {
                target_r1[i + j * m] += u_f64[i] * v_f64[j];
            }
        }
        for (label, q_src, r_src) in [("full", &q_full, &r_full), ("thin", &q_thin, &r_thin)] {
            let mut q_up = q_src.clone_device(client);
            let mut r_up = r_src.clone_device(client);
            qrupdate_rank1(client, &mut q_up, &mut r_up, &u_dev, &v_dev).unwrap();
            verify_qr_factors(
                client,
                &q_up,
                &r_up,
                &target_r1,
                m,
                n_qr,
                tol * (m as f64),
                &format!("qrupdate_rank1({label})"),
            );
        }

        // 2b. qr_insert_col (both full and thin Q, inserting at column 17)
        let ins_pos = 17usize;
        let col_f64: Vec<f64> = (0..m).map(|i| det_val(8400 + i as u64)).collect();
        let col_dev = DeviceVec::from_slice(
            client,
            &col_f64.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>(),
        );
        let mut target_ins = vec![0.0f64; m * (n_qr + 1)];
        for j in 0..(n_qr + 1) {
            for i in 0..m {
                target_ins[i + j * m] = if j < ins_pos {
                    a_qr_f64[i + j * m]
                } else if j == ins_pos {
                    col_f64[i]
                } else {
                    a_qr_f64[i + (j - 1) * m]
                };
            }
        }
        for (label, q_src, r_src) in [("full", &q_full, &r_full), ("thin", &q_thin, &r_thin)] {
            let mut q_ins = q_src.clone_device(client);
            let r_ins = qr_insert_col(client, &mut q_ins, r_src, ins_pos, &col_dev).unwrap();
            verify_qr_factors(
                client,
                &q_ins,
                &r_ins,
                &target_ins,
                m,
                n_qr + 1,
                tol * (m as f64),
                &format!("qr_insert_col({label})"),
            );
        }

        // 2c. qr_delete_col (both full and thin Q, deleting column 11)
        let del_col = 11usize;
        let mut target_delc = vec![0.0f64; m * (n_qr - 1)];
        for j in 0..(n_qr - 1) {
            let src_j = if j < del_col { j } else { j + 1 };
            for i in 0..m {
                target_delc[i + j * m] = a_qr_f64[i + src_j * m];
            }
        }
        for (label, q_src, r_src) in [("full", &q_full, &r_full), ("thin", &q_thin, &r_thin)] {
            let mut q_dc = q_src.clone_device(client);
            let r_dc = qr_delete_col(client, &mut q_dc, r_src, del_col).unwrap();
            verify_qr_factors(
                client,
                &q_dc,
                &r_dc,
                &target_delc,
                m,
                n_qr - 1,
                tol * (m as f64),
                &format!("qr_delete_col({label})"),
            );
        }

        // 2d. qr_append_row (both full and thin Q)
        let row_f64: Vec<f64> = (0..n_qr).map(|j| det_val(8500 + j as u64)).collect();
        let row_dev = DeviceVec::from_slice(
            client,
            &row_f64.iter().map(|&x| F::from_f64(x)).collect::<Vec<_>>(),
        );
        let mut target_app = vec![0.0f64; (m + 1) * n_qr];
        for j in 0..n_qr {
            for i in 0..m {
                target_app[i + j * (m + 1)] = a_qr_f64[i + j * m];
            }
            target_app[m + j * (m + 1)] = row_f64[j];
        }
        for (label, q_src, r_src) in [("full", &q_full, &r_full), ("thin", &q_thin, &r_thin)] {
            let (q_ar, r_ar) = qr_append_row(client, q_src, r_src, &row_dev).unwrap();
            verify_qr_factors(
                client,
                &q_ar,
                &r_ar,
                &target_app,
                m + 1,
                n_qr,
                tol * (m as f64),
                &format!("qr_append_row({label})"),
            );
        }

        // 2e. qr_delete_row (full Q, deleting row 23)
        let del_row = 23usize;
        let mut target_delr = vec![0.0f64; (m - 1) * n_qr];
        for j in 0..n_qr {
            for i in 0..(m - 1) {
                let src_i = if i < del_row { i } else { i + 1 };
                target_delr[i + j * (m - 1)] = a_qr_f64[src_i + j * m];
            }
        }
        let (q_dr, r_dr) = qr_delete_row(client, &q_full, &r_full, del_row).unwrap();
        verify_qr_factors(
            client,
            &q_dr,
            &r_dr,
            &target_delr,
            m - 1,
            n_qr,
            tol * (m as f64),
            "qr_delete_row(full)",
        );
    }

    fn reconstruct_chol(n: usize, uplo: Uplo, fac: &[f64]) -> Vec<f64> {
        let mut tri = vec![0.0f64; n * n];
        match uplo {
            Uplo::Lower => {
                for j in 0..n {
                    for i in j..n {
                        tri[i + j * n] = fac[i + j * n];
                    }
                }
                let lt = transpose_col_major(n, n, &tri);
                matmul_col_major(n, n, n, &tri, &lt)
            }
            Uplo::Upper => {
                for j in 0..n {
                    for i in 0..=j {
                        tri[i + j * n] = fac[i + j * n];
                    }
                }
                let ut = transpose_col_major(n, n, &tri);
                matmul_col_major(n, n, n, &ut, &tri)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_qr_factors<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        q_dev: &DenseMatrix<R, F>,
        r_dev: &DenseMatrix<R, F>,
        target: &[f64],
        m: usize,
        n: usize,
        tol: f64,
        label: &str,
    ) {
        let p = q_dev.ncols();
        assert_eq!(q_dev.nrows(), m, "{label}: Q nrows mismatch");
        assert_eq!(r_dev.nrows(), p, "{label}: R nrows mismatch");
        assert_eq!(r_dev.ncols(), n, "{label}: R ncols mismatch");

        let q = dense_to_f64(client, q_dev);
        let r = dense_to_f64(client, r_dev);
        let oerr = ortho_error_cols(m, p, &q);
        assert!(oerr < tol, "{label}: Q orthogonality error {oerr}");
        // Check R is upper triangular
        for j in 0..n {
            for i in (j + 1)..p {
                assert!(
                    r[i + j * p].abs() < tol * frob_norm(&r).max(1.0),
                    "{label}: R[{i},{j}] = {} not zero",
                    r[i + j * p]
                );
            }
        }
        let qr = matmul_col_major(m, n, p, &q, &r);
        let rel = frob_diff(&qr, target) / frob_norm(target).max(1.0);
        assert!(rel < tol, "{label}: Q*R reconstruction error {rel}");
    }

    pub fn check_sytrf_and_ldlt<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_sytrf_and_dense_ldlt::<R, F>(client);
    }
    pub fn check_rank_upd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_rank_updates::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn dense_lu() {
                let client = $get_client;
                dense_lu_suite::check_dense_lu::<$runtime, $float>(&client);
            }

            #[test]
            fn geqp3_and_gelsd() {
                let client = $get_client;
                geqp3_gelsd_suite::check_geqp3_and_gelsd::<$runtime, $float>(&client);
            }

            #[test]
            fn sytrf_and_dense_ldlt() {
                let client = $get_client;
                sytrf_rank_suite::check_sytrf_and_ldlt::<$runtime, $float>(&client);
            }

            #[test]
            fn rank_updates() {
                let client = $get_client;
                sytrf_rank_suite::check_rank_upd::<$runtime, $float>(&client);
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
