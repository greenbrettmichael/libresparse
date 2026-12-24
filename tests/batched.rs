//! Integration tests for strided-batched and variable-size batched dense BLAS, LAPACK, and
//! spectral solvers (`batched`, `vbatched`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod strided_blas_chol_suite {
    use cubecl::prelude::*;
    use libresparse::{
        BatchedDenseMatrix, BlockJacobiPreconditioner, CsrMatrix, CsrTransposePair,
        CsrTransposePlan, DenseMatrix, DeviceScalar, DeviceVec, Diag, GmresConfig,
        Ic0Preconditioner, IdentityPreconditioner, Ilu0Preconditioner, IterativeConfig,
        JacobiPreconditioner, LibreSparseError, Side, Transpose, Uplo, axpby, bicgstab_solve,
        cgnr_solve, csr_add_diagonal, csr_row_norms_sq, csr_scale_cols, csr_spmm, csr_spmv_op,
        csr_transpose, dense_add_diagonal, gemm_strided_batched, gmres_solve, minres_solve, nrm2,
        nrm2_into, pcg_solve, potrf_strided_batched, potrs_strided_batched,
        potrs_vec_strided_batched, syrk_strided_batched, trsm_strided_batched,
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

    pub fn check_strided_blas_cholesky<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-10 } else { 1e-4 };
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
                let mut l_d =
                    BatchedDenseMatrix::from_col_major(client, batch, n, n, &spd_h).unwrap();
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
                let mut x_d =
                    BatchedDenseMatrix::from_col_major(client, batch, n, nrhs, &b_rhs).unwrap();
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
                            max_res = max_res.max(
                                (prod - b_rhs[b * nrhs * n + r + c * nrhs].to_f64_val()).abs(),
                            );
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
    }
}

#[allow(dead_code, unused_imports)]
mod strided_lu_qr_suite {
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
    // 2. Strided-Batched Dense LU (getrf/getrs/getrs_vec_strided_batched)
    // ============================================================================

    fn test_batched_lu<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

        // Test both SMEM small-batch path (n <= 32) and general global-memory path (n = 48).
        for &(n, batch, nrhs) in &[
            (3usize, 32usize, 1usize),
            (6, 48, 5),
            (9, 24, 3),
            (16, 16, 7),
            (32, 12, 19),
            (48, 6, 4),
        ] {
            let mut a_host = vec![0.0f64; batch * n * n];
            let mut b_host = vec![0.0f64; batch * n * nrhs];
            for b in 0..batch {
                for j in 0..n {
                    for i in 0..n {
                        let mut v =
                            det_val((b as u64) * 9973 + (j as u64) * 131 + (i as u64) * 17 + 5);
                        // Put strong off-diagonal pivots on row (j+1)%n so pivoting is heavily exercised!
                        if i == (j + 1) % n {
                            v += 3.5 * (if (b + j) % 2 == 0 { 1.0 } else { -1.0 });
                        }
                        a_host[b * n * n + i + j * n] = v;
                    }
                }
                for j in 0..nrhs {
                    for i in 0..n {
                        b_host[b * n * nrhs + i + j * n] =
                            det_val((b as u64) * 4099 + (j as u64) * 271 + (i as u64) * 31 + 11);
                    }
                }
            }

            let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let b_f: Vec<F> = b_host.iter().map(|&v| F::from_f64_lossy(v)).collect();

            let mut a_dev = BatchedDenseMatrix::from_col_major(client, batch, n, n, &a_f).unwrap();
            let piv = getrf_strided_batched(client, &mut a_dev).unwrap_or_else(|e| {
                panic!("getrf_strided_batched failed n={n} batch={batch}: {e}")
            });

            for trans in [Transpose::NoTrans, Transpose::Trans] {
                let mut x_dev =
                    BatchedDenseMatrix::from_col_major(client, batch, n, nrhs, &b_f).unwrap();
                getrs_strided_batched(client, trans, &a_dev, &piv, &mut x_dev).unwrap();
                let x_host: Vec<f64> = x_dev
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();

                for b in 0..batch {
                    let ab = &a_host[b * n * n..(b + 1) * n * n];
                    let bb = &b_host[b * n * nrhs..(b + 1) * n * nrhs];
                    let xb = &x_host[b * n * nrhs..(b + 1) * n * nrhs];
                    let op_a = match trans {
                        Transpose::NoTrans => ab.to_vec(),
                        Transpose::Trans => transpose_col_major(ab, n, n),
                    };
                    let ax = matmul_col_major(&op_a, xb, n, nrhs, n);
                    let err = frob_diff(&ax, bb) / frob_norm(bb).max(1.0);
                    assert!(
                        err < tol,
                        "getrs_strided_batched n={n} batch={batch} b={b} {trans:?} err={err:e}"
                    );
                }
            }

            // Test single-RHS getrs_vec_strided_batched (both NoTrans and Trans)
            let mut rhs_vec_host = vec![0.0f64; batch * n];
            for b in 0..batch {
                for i in 0..n {
                    rhs_vec_host[b * n + i] = b_host[b * n * nrhs + i];
                }
            }
            let rhs_vec_f: Vec<F> = rhs_vec_host.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let r_vec = DeviceVec::from_slice(client, &rhs_vec_f);
            let mut x_vec = DeviceVec::zeros(client, batch * n);
            for trans in [Transpose::NoTrans, Transpose::Trans] {
                getrs_vec_strided_batched(client, trans, &a_dev, &piv, &r_vec, &mut x_vec).unwrap();
                let x_host: Vec<f64> = x_vec
                    .to_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                for b in 0..batch {
                    let ab = &a_host[b * n * n..(b + 1) * n * n];
                    let bb = &rhs_vec_host[b * n..(b + 1) * n];
                    let xb = &x_host[b * n..(b + 1) * n];
                    let op_a = match trans {
                        Transpose::NoTrans => ab.to_vec(),
                        Transpose::Trans => transpose_col_major(ab, n, n),
                    };
                    let ax = matmul_col_major(&op_a, xb, n, 1, n);
                    let err = frob_diff(&ax, bb) / frob_norm(bb).max(1.0);
                    assert!(
                        err < tol,
                        "getrs_vec_strided_batched n={n} b={b} {trans:?} err={err:e}"
                    );
                }
            }
        }

        // Singular matrix detection in batch (both small n=6 and large n=40)
        for &(n, batch, bad_b, bad_col) in &[(6usize, 8usize, 5usize, 3usize), (40, 4, 2, 17)] {
            let mut a_host = vec![F::from_f64_lossy(0.0); batch * n * n];
            for b in 0..batch {
                for i in 0..n {
                    a_host[b * n * n + i + i * n] = F::from_f64_lossy(2.0);
                }
            }
            // Zero out column `bad_col` in matrix `bad_b`
            for i in 0..n {
                a_host[bad_b * n * n + i + bad_col * n] = F::from_f64_lossy(0.0);
            }
            let mut a_dev =
                BatchedDenseMatrix::from_col_major(client, batch, n, n, &a_host).unwrap();
            let (_piv, status) = getrf_strided_batched_device_status(client, &mut a_dev).unwrap();
            let codes = status.to_vec(client).unwrap();
            for (b, &code) in codes.iter().enumerate() {
                if b == bad_b {
                    assert_eq!(
                        code as usize,
                        bad_col + 1,
                        "expected singular at batch {bad_b} col {} (n={n}), got {code}",
                        bad_col + 1
                    );
                } else {
                    assert_eq!(
                        code, 0,
                        "expected non-singular batch {b} (n={n}), got {code}"
                    );
                }
            }
            let check_err = status.check(client);
            assert!(
                matches!(check_err, Err(LibreSparseError::SingularMatrix { pivot }) if pivot == bad_col + 1),
                "expected SingularMatrix, got {check_err:?}"
            );
        }
    }

    // ============================================================================
    // 3. Strided-Batched Dense QR (geqrf / ormqr / qr_solve_strided_batched)
    // ============================================================================

    fn test_batched_qr<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

        // Exercises both SMEM path (m<=32 && n<=32) and general global path (40x40, 48x20).
        for &(m, n, batch, nrhs) in &[
            (6usize, 4usize, 24usize, 3usize),
            (16, 8, 16, 5),
            (32, 16, 8, 4),
            (12, 12, 16, 3),
            (40, 40, 4, 3),
            (48, 20, 6, 4),
        ] {
            let mut a_host = vec![0.0f64; batch * m * n];
            let mut b_host = vec![0.0f64; batch * m * nrhs];
            for b in 0..batch {
                for j in 0..n {
                    for i in 0..m {
                        let mut v =
                            det_val((b as u64) * 7919 + (j as u64) * 353 + (i as u64) * 29 + 1);
                        if i == j {
                            v += 2.5;
                        }
                        a_host[b * m * n + i + j * m] = v;
                    }
                }
                for j in 0..nrhs {
                    for i in 0..m {
                        b_host[b * m * nrhs + i + j * m] =
                            det_val((b as u64) * 3571 + (j as u64) * 199 + (i as u64) * 41 + 9);
                    }
                }
            }
            let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let b_f: Vec<F> = b_host.iter().map(|&v| F::from_f64_lossy(v)).collect();

            // 1. geqrf + explicit Q via ormqr(Left, NoTrans, I_m) -> verify Q^T Q = I & Q R = A
            let mut qr_dev = BatchedDenseMatrix::from_col_major(client, batch, m, n, &a_f).unwrap();
            let tau = geqrf_strided_batched(client, &mut qr_dev).unwrap();

            let mut eye_m = vec![F::from_f64_lossy(0.0); batch * m * m];
            for b in 0..batch {
                for i in 0..m {
                    eye_m[b * m * m + i + i * m] = F::from_f64_lossy(1.0);
                }
            }
            let mut q_dev =
                BatchedDenseMatrix::from_col_major(client, batch, m, m, &eye_m).unwrap();
            ormqr_strided_batched(
                client,
                Side::Left,
                Transpose::NoTrans,
                &qr_dev,
                &tau,
                &mut q_dev,
            )
            .unwrap();

            let qr_host: Vec<f64> = qr_dev
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let q_host: Vec<f64> = q_dev
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();

            let mut eye_f64 = vec![0.0; m * m];
            for i in 0..m {
                eye_f64[i + i * m] = 1.0;
            }
            for b in 0..batch {
                let qb = &q_host[b * m * m..(b + 1) * m * m];
                let qtb = transpose_col_major(qb, m, m);
                let qtq = matmul_col_major(&qtb, qb, m, m, m);
                let ortho_err = frob_diff(&qtq, &eye_f64) / (m as f64).sqrt();
                assert!(
                    ortho_err < tol,
                    "batched QR Q^T Q != I at {m}x{n} b={b}: err={ortho_err:e}"
                );

                // Extract upper-trapezoidal R (m x n)
                let mut rb = vec![0.0; m * n];
                for j in 0..n {
                    for i in 0..=j.min(m - 1) {
                        rb[i + j * m] = qr_host[b * m * n + i + j * m];
                    }
                }
                let recon = matmul_col_major(qb, &rb, m, n, m);
                let ab = &a_host[b * m * n..(b + 1) * m * n];
                let recon_err = frob_diff(&recon, ab) / frob_norm(ab).max(1.0);
                assert!(
                    recon_err < tol,
                    "batched QR Q*R != A at {m}x{n} b={b}: err={recon_err:e}"
                );
            }

            // 2. Check all 4 ormqr Side x Transpose modes on representative shape (m=16,n=8 and m=48,n=20)
            if m == 16 || m == 48 {
                // Left Trans: Q^T * (Q * C) == C
                let mut c_dev =
                    BatchedDenseMatrix::from_col_major(client, batch, m, nrhs, &b_f).unwrap();
                ormqr_strided_batched(
                    client,
                    Side::Left,
                    Transpose::NoTrans,
                    &qr_dev,
                    &tau,
                    &mut c_dev,
                )
                .unwrap();
                ormqr_strided_batched(
                    client,
                    Side::Left,
                    Transpose::Trans,
                    &qr_dev,
                    &tau,
                    &mut c_dev,
                )
                .unwrap();
                let c_rt = c_dev.to_col_major_vec(client).unwrap();
                let err_l = rel_err(&c_rt, &b_f);
                assert!(err_l < tol, "ormqr Left roundtrip {m}x{n}: err={err_l:e}");

                // Right NoTrans + Right Trans: (D * Q) * Q^T == D  (D is nrhs x m)
                let d_f: Vec<F> = (0..(batch * nrhs * m))
                    .map(|k| F::from_f64_lossy(det_val(k as u64 * 61 + 13)))
                    .collect();
                let mut d_dev =
                    BatchedDenseMatrix::from_col_major(client, batch, nrhs, m, &d_f).unwrap();
                ormqr_strided_batched(
                    client,
                    Side::Right,
                    Transpose::NoTrans,
                    &qr_dev,
                    &tau,
                    &mut d_dev,
                )
                .unwrap();
                ormqr_strided_batched(
                    client,
                    Side::Right,
                    Transpose::Trans,
                    &qr_dev,
                    &tau,
                    &mut d_dev,
                )
                .unwrap();
                let d_rt = d_dev.to_col_major_vec(client).unwrap();
                let err_r = rel_err(&d_rt, &d_f);
                assert!(err_r < tol, "ormqr Right roundtrip {m}x{n}: err={err_r:e}");
            }

            // 3. qr_solve_strided_batched: check A_b^T (A_b X_b - B_b) = 0 (and A_b X_b = B_b if m == n)
            let mut a_dev = BatchedDenseMatrix::from_col_major(client, batch, m, n, &a_f).unwrap();
            let b_dev = BatchedDenseMatrix::from_col_major(client, batch, m, nrhs, &b_f).unwrap();
            let x_dev = qr_solve_strided_batched(client, &mut a_dev, &b_dev).unwrap();
            let x_host: Vec<f64> = x_dev
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();

            for b in 0..batch {
                let ab = &a_host[b * m * n..(b + 1) * m * n];
                let bb = &b_host[b * m * nrhs..(b + 1) * m * nrhs];
                let xb = &x_host[b * n * nrhs..(b + 1) * n * nrhs];
                let ax = matmul_col_major(ab, xb, m, nrhs, n);
                if m == n {
                    let err = frob_diff(&ax, bb) / frob_norm(bb).max(1.0);
                    assert!(
                        err < tol,
                        "qr_solve_strided_batched square {m}x{n} b={b}: err={err:e}"
                    );
                } else {
                    let r: Vec<f64> = ax.iter().zip(bb.iter()).map(|(&u, &v)| u - v).collect();
                    let at = transpose_col_major(ab, m, n);
                    let atr = matmul_col_major(&at, &r, n, nrhs, m);
                    let opt = frob_norm(&atr) / (frob_norm(ab) * frob_norm(bb).max(1.0));
                    assert!(
                        opt < tol,
                        "qr_solve_strided_batched LS {m}x{n} b={b}: normal-eq opt={opt:e}"
                    );
                }
            }
        }
    }

    pub fn check_batched_lu<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_batched_lu::<R, F>(client);
    }
    pub fn check_batched_qr<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_batched_qr::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod vbatched_and_spectral_suite {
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
    // Pillar 4a: Variable-Size Batched BLAS/LAPACK
    // ============================================================================

    fn check_vbatched<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1.0e-11 } else { 8.0e-4 };

        // 1. gemm_vbatched across heterogeneous sizes spanning multiple buckets & all 4 transpose modes
        let gemm_specs: &[(usize, usize, usize)] = &[
            (3, 4, 5),
            (7, 5, 9),
            (16, 16, 16),
            (24, 19, 31),
            (40, 35, 28),
            (68, 52, 64),
        ];
        for &(ta, tb) in &[
            (Transpose::NoTrans, Transpose::NoTrans),
            (Transpose::Trans, Transpose::NoTrans),
            (Transpose::NoTrans, Transpose::Trans),
            (Transpose::Trans, Transpose::Trans),
        ] {
            let mut a_blocks_f = Vec::new();
            let mut b_blocks_f = Vec::new();
            let mut c_blocks_f = Vec::new();
            let mut a_blocks_64 = Vec::new();
            let mut b_blocks_64 = Vec::new();
            let mut c_blocks_64 = Vec::new();

            for (bi, &(m, n, k)) in gemm_specs.iter().enumerate() {
                let (am, an) = if ta == Transpose::NoTrans {
                    (m, k)
                } else {
                    (k, m)
                };
                let (bm, bn) = if tb == Transpose::NoTrans {
                    (k, n)
                } else {
                    (n, k)
                };
                let af64: Vec<f64> = (0..(am * an))
                    .map(|i| det_val(9000 + (bi * 5000 + i) as u64))
                    .collect();
                let bf64: Vec<f64> = (0..(bm * bn))
                    .map(|i| det_val(95000 + (bi * 5000 + i) as u64))
                    .collect();
                let cf64: Vec<f64> = (0..(m * n))
                    .map(|i| det_val(190000 + (bi * 5000 + i) as u64))
                    .collect();
                a_blocks_f.push((
                    am,
                    an,
                    af64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                b_blocks_f.push((
                    bm,
                    bn,
                    bf64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                c_blocks_f.push((
                    m,
                    n,
                    cf64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                a_blocks_64.push(af64);
                b_blocks_64.push(bf64);
                c_blocks_64.push(cf64);
            }

            let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let b_refs: Vec<(usize, usize, &[F])> = b_blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let c_refs: Vec<(usize, usize, &[F])> = c_blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();

            let va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
            let vb = VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();
            let mut vc = VariableBatchedMatrix::from_host_blocks(client, &c_refs).unwrap();
            let alpha = 1.25f64;
            let beta = -0.5f64;
            gemm_vbatched(
                client,
                ta,
                tb,
                F::from_f64(alpha),
                &va,
                &vb,
                F::from_f64(beta),
                &mut vc,
            )
            .unwrap();

            let got_blocks = vc.to_host_blocks(client).unwrap();
            for (bi, &(m, n, k)) in gemm_specs.iter().enumerate() {
                let a_op = if ta == Transpose::NoTrans {
                    a_blocks_64[bi].clone()
                } else {
                    transpose_col_major(k, m, &a_blocks_64[bi])
                };
                let b_op = if tb == Transpose::NoTrans {
                    b_blocks_64[bi].clone()
                } else {
                    transpose_col_major(n, k, &b_blocks_64[bi])
                };
                let prod = matmul_col_major(m, n, k, &a_op, &b_op);
                let expected: Vec<f64> = prod
                    .iter()
                    .zip(c_blocks_64[bi].iter())
                    .map(|(p, c)| alpha * p + beta * c)
                    .collect();
                let got: Vec<f64> = got_blocks[bi].2.iter().map(|x| x.to_f64_val()).collect();
                let rel = frob_diff(&got, &expected) / frob_norm(&expected).max(1.0);
                assert!(
                    rel < tol * (k as f64).sqrt(),
                    "gemm_vbatched ({ta:?},{tb:?}) block {bi} failed: {rel}"
                );
            }
        }

        // 2. trsm_vbatched across ALL 16 Side x Uplo x Transpose x Diag modes, spanning Smem16,
        //    Panel32, Panel64 (including multi-col-tile n > 32), and General (m > 64), plus
        //    alpha = 1.0, alpha != 1.0, and alpha == 0.0.
        let trsm_sizes: &[(usize, usize)] = &[
            (4, 3),
            (9, 7),
            (16, 35),
            (17, 12),
            (33, 40),
            (54, 36),
            (64, 18),
            (72, 20),
            (112, 24),
        ];
        let mut mode_idx = 0usize;
        for &side in &[Side::Left, Side::Right] {
            for &uplo in &[Uplo::Lower, Uplo::Upper] {
                for &trans in &[Transpose::NoTrans, Transpose::Trans] {
                    for &diag in &[Diag::NonUnit, Diag::Unit] {
                        let alpha = if mode_idx.is_multiple_of(2) {
                            1.0f64
                        } else {
                            1.75f64
                        };
                        mode_idx += 1;
                        let mut a_blocks_f = Vec::new();
                        let mut b_blocks_f = Vec::new();
                        let mut x_true_all = Vec::new();
                        for (bi, &(m, n)) in trsm_sizes.iter().enumerate() {
                            let k_dim = if side == Side::Left { m } else { n };
                            let mut a = vec![0.0f64; k_dim * k_dim];
                            for j in 0..k_dim {
                                for i in 0..k_dim {
                                    if i == j {
                                        a[i + j * k_dim] =
                                            if diag == Diag::Unit { 1.0 } else { 3.5 };
                                    } else if (uplo == Uplo::Lower && i > j)
                                        || (uplo == Uplo::Upper && i < j)
                                    {
                                        a[i + j * k_dim] = 0.05
                                            * det_val(210000 + (bi * 6000 + i * k_dim + j) as u64);
                                    }
                                }
                            }
                            let x: Vec<f64> = (0..(m * n))
                                .map(|i| det_val(250000 + (bi * 4000 + i) as u64))
                                .collect();
                            let a_op = if trans == Transpose::NoTrans {
                                a.clone()
                            } else {
                                transpose_col_major(k_dim, k_dim, &a)
                            };
                            let ax = if side == Side::Left {
                                matmul_col_major(m, n, m, &a_op, &x)
                            } else {
                                matmul_col_major(m, n, n, &x, &a_op)
                            };
                            let b: Vec<f64> = ax.iter().map(|&v| v / alpha).collect();
                            a_blocks_f.push((
                                k_dim,
                                k_dim,
                                a.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                            ));
                            b_blocks_f.push((
                                m,
                                n,
                                b.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                            ));
                            x_true_all.push(x);
                        }
                        let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f
                            .iter()
                            .map(|(r, c, v)| (*r, *c, v.as_slice()))
                            .collect();
                        let b_refs: Vec<(usize, usize, &[F])> = b_blocks_f
                            .iter()
                            .map(|(r, c, v)| (*r, *c, v.as_slice()))
                            .collect();
                        let va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
                        let mut vb =
                            VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();
                        trsm_vbatched(
                            client,
                            side,
                            uplo,
                            trans,
                            diag,
                            F::from_f64(alpha),
                            &va,
                            &mut vb,
                        )
                        .unwrap();
                        let got_blocks = vb.to_host_blocks(client).unwrap();
                        for (bi, x_true) in x_true_all.iter().enumerate() {
                            let got: Vec<f64> =
                                got_blocks[bi].2.iter().map(|v| v.to_f64_val()).collect();
                            let rel = frob_diff(&got, x_true) / frob_norm(x_true);
                            assert!(
                                rel < tol * 60.0,
                                "trsm_vbatched ({side:?},{uplo:?},{trans:?},{diag:?},alpha={alpha}) block {bi} ({:?}) failed: {rel}",
                                trsm_sizes[bi]
                            );
                        }

                        // Verify alpha == 0.0 zeroes B cleanly across all tiers on both Left and Right.
                        if uplo == Uplo::Lower
                            && trans == Transpose::NoTrans
                            && diag == Diag::NonUnit
                        {
                            let mut vb_zero =
                                VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();
                            trsm_vbatched(
                                client,
                                side,
                                uplo,
                                trans,
                                diag,
                                F::from_f64(0.0),
                                &va,
                                &mut vb_zero,
                            )
                            .unwrap();
                            for (bi, (_, _, vals)) in
                                vb_zero.to_host_blocks(client).unwrap().iter().enumerate()
                            {
                                let norm = frob_norm(
                                    &vals.iter().map(|v| v.to_f64_val()).collect::<Vec<_>>(),
                                );
                                assert_eq!(
                                    norm, 0.0,
                                    "trsm_vbatched alpha=0 ({side:?}) block {bi} not zero: {norm}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 3. potrf_vbatched + potrs_vbatched (Lower & Upper) across Smem16, Smem32, Smem48, Smem64
        //    (RFP half-crossing + tail remainders 1/2/3), and General (n > 64), plus non-SPD 1-based
        //    failure detection across every tier.
        let sq_sizes: &[usize] = &[3, 8, 16, 17, 32, 33, 48, 54, 63, 64, 72, 97, 127];
        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            let mut a_blocks_f = Vec::new();
            let mut b_blocks_f = Vec::new();
            let mut x_true_all = Vec::new();
            for (bi, &n) in sq_sizes.iter().enumerate() {
                let (_, a64) = make_spd::<R, F>(client, n, 300000 + bi as u64 * 10000, 4.0);
                let nrhs = (bi % 4) + 1;
                let x64: Vec<f64> = (0..(n * nrhs))
                    .map(|i| det_val(360000 + (bi * 1000 + i) as u64))
                    .collect();
                let b64 = matmul_col_major(n, nrhs, n, &a64, &x64);
                a_blocks_f.push((
                    n,
                    n,
                    a64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                b_blocks_f.push((
                    n,
                    nrhs,
                    b64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                x_true_all.push(x64);
            }
            let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let b_refs: Vec<(usize, usize, &[F])> = b_blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let mut va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
            let mut vb = VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();
            potrf_vbatched(client, uplo, &mut va).unwrap();
            potrs_vbatched(client, uplo, &va, &mut vb).unwrap();
            let got_blocks = vb.to_host_blocks(client).unwrap();
            for (bi, x_true) in x_true_all.iter().enumerate() {
                let got: Vec<f64> = got_blocks[bi].2.iter().map(|v| v.to_f64_val()).collect();
                let rel = frob_diff(&got, x_true) / frob_norm(x_true);
                assert!(
                    rel < tol * (sq_sizes[bi] as f64),
                    "potrf/potrs_vbatched ({uplo:?}) block {bi} (n={}) failed: {rel}",
                    sq_sizes[bi]
                );
            }

            // Dedicated Smem48-only batch (no 49..64 blocks) to exercise unmerged VbatPotrfTier::Smem48.
            {
                let s48_sizes = [37usize, 45usize, 48usize];
                let mut a48_f = Vec::new();
                let mut b48_f = Vec::new();
                let mut x48_all = Vec::new();
                for (bi, &n) in s48_sizes.iter().enumerate() {
                    let (_, a64) = make_spd::<R, F>(client, n, 380000 + bi as u64 * 10000, 4.0);
                    let x64: Vec<f64> = (0..(n * 2))
                        .map(|i| det_val(390000 + (bi * 1000 + i) as u64))
                        .collect();
                    let b64 = matmul_col_major(n, 2, n, &a64, &x64);
                    a48_f.push((
                        n,
                        n,
                        a64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                    ));
                    b48_f.push((
                        n,
                        2,
                        b64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                    ));
                    x48_all.push(x64);
                }
                let a_r: Vec<(usize, usize, &[F])> = a48_f
                    .iter()
                    .map(|(r, c, v)| (*r, *c, v.as_slice()))
                    .collect();
                let b_r: Vec<(usize, usize, &[F])> = b48_f
                    .iter()
                    .map(|(r, c, v)| (*r, *c, v.as_slice()))
                    .collect();
                let mut va48 = VariableBatchedMatrix::from_host_blocks(client, &a_r).unwrap();
                let mut vb48 = VariableBatchedMatrix::from_host_blocks(client, &b_r).unwrap();
                potrf_vbatched(client, uplo, &mut va48).unwrap();
                potrs_vbatched(client, uplo, &va48, &mut vb48).unwrap();
                let got48 = vb48.to_host_blocks(client).unwrap();
                for (bi, x_true) in x48_all.iter().enumerate() {
                    let got: Vec<f64> = got48[bi].2.iter().map(|v| v.to_f64_val()).collect();
                    let rel = frob_diff(&got, x_true) / frob_norm(x_true);
                    assert!(
                        rel < tol * (s48_sizes[bi] as f64),
                        "potrf/potrs_vbatched Smem48 ({uplo:?}) block {bi} failed: {rel}"
                    );
                }
            }

            // Exact 1-based non-SPD failure detection across Smem16, Smem32, Smem64, L2Panel96, and L2Panel128.
            {
                // (n, fail_1based_or_0)
                let fail_specs: &[(usize, i32)] = &[
                    (6, 5),    // Smem16 tail failure
                    (12, 0),   // Smem16 valid SPD in same warp
                    (20, 11),  // Smem32 mid-block failure
                    (40, 35),  // Smem64/48 past RFP half boundary
                    (58, 57),  // Smem64 tail failure (rem = 2)
                    (70, 42),  // L2Panel96 failure
                    (110, 99), // L2Panel128 failure
                ];
                let mut blocks_f = Vec::new();
                for &(n, fail_idx) in fail_specs {
                    let mut mat = vec![0.0f64; n * n];
                    for i in 0..n {
                        mat[i + i * n] = if fail_idx > 0 && i + 1 == fail_idx as usize {
                            -1.0
                        } else {
                            4.0
                        };
                    }
                    blocks_f.push((
                        n,
                        n,
                        mat.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                    ));
                }
                let refs: Vec<(usize, usize, &[F])> = blocks_f
                    .iter()
                    .map(|(r, c, v)| (*r, *c, v.as_slice()))
                    .collect();
                let mut va_fail = VariableBatchedMatrix::from_host_blocks(client, &refs).unwrap();
                let status = potrf_vbatched_device_status(client, uplo, &mut va_fail).unwrap();
                let info = status.read_info(client).unwrap();
                for (bi, &(n, expected)) in fail_specs.iter().enumerate() {
                    assert_eq!(
                        info[bi], expected,
                        "potrf_vbatched_device_status ({uplo:?}) block {bi} (n={n}) expected info={expected}, got {}",
                        info[bi]
                    );
                }
                assert!(
                    status.check_spd(client).is_err(),
                    "expected check_spd to return Err for non-SPD batch ({uplo:?})"
                );
            }
        }

        // 4. getrf_vbatched + getrs_vbatched (NoTrans & Trans) on heterogeneous general nonsingular blocks
        {
            let mut a_blocks_f = Vec::new();
            let mut b_nt_f = Vec::new();
            let mut b_tr_f = Vec::new();
            let mut x_true_all = Vec::new();
            for (bi, &n) in sq_sizes.iter().enumerate() {
                let mut a64: Vec<f64> = (0..(n * n))
                    .map(|i| det_val(400000 + (bi * 10000 + i) as u64))
                    .collect();
                // Swap rows to ensure pivoting is exercised!
                for c in 0..n {
                    a64.swap(c * n, (n - 1) + c * n);
                }
                for i in 0..n {
                    a64[((i + 1) % n) + i * n] += 3.0;
                }
                let nrhs = (bi % 3) + 1;
                let x64: Vec<f64> = (0..(n * nrhs))
                    .map(|i| det_val(460000 + (bi * 1000 + i) as u64))
                    .collect();
                let b_nt = matmul_col_major(n, nrhs, n, &a64, &x64);
                let at64 = transpose_col_major(n, n, &a64);
                let b_tr = matmul_col_major(n, nrhs, n, &at64, &x64);
                a_blocks_f.push((
                    n,
                    n,
                    a64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                b_nt_f.push((
                    n,
                    nrhs,
                    b_nt.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                b_tr_f.push((
                    n,
                    nrhs,
                    b_tr.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                x_true_all.push(x64);
            }
            let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let b_nt_refs: Vec<(usize, usize, &[F])> = b_nt_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let b_tr_refs: Vec<(usize, usize, &[F])> = b_tr_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let mut va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
            let mut vb_nt = VariableBatchedMatrix::from_host_blocks(client, &b_nt_refs).unwrap();
            let mut vb_tr = VariableBatchedMatrix::from_host_blocks(client, &b_tr_refs).unwrap();
            let pivs = getrf_vbatched(client, &mut va).unwrap();
            getrs_vbatched(client, Transpose::NoTrans, &va, &pivs, &mut vb_nt).unwrap();
            getrs_vbatched(client, Transpose::Trans, &va, &pivs, &mut vb_tr).unwrap();
            let got_nt = vb_nt.to_host_blocks(client).unwrap();
            let got_tr = vb_tr.to_host_blocks(client).unwrap();
            for (bi, x_true) in x_true_all.iter().enumerate() {
                let g1: Vec<f64> = got_nt[bi].2.iter().map(|v| v.to_f64_val()).collect();
                let g2: Vec<f64> = got_tr[bi].2.iter().map(|v| v.to_f64_val()).collect();
                let r1 = frob_diff(&g1, x_true) / frob_norm(x_true);
                let r2 = frob_diff(&g2, x_true) / frob_norm(x_true);
                assert!(
                    r1 < tol * (sq_sizes[bi] as f64),
                    "getrs_vbatched NoTrans block {bi}: {r1}"
                );
                assert!(
                    r2 < tol * (sq_sizes[bi] as f64),
                    "getrs_vbatched Trans block {bi}: {r2}"
                );
            }
        }

        // 5. geqrf_vbatched + ormqr_vbatched + qr_solve_vbatched on heterogeneous overdetermined blocks
        {
            let qr_specs: &[(usize, usize, usize)] =
                &[(6, 4, 2), (14, 9, 3), (28, 16, 4), (48, 30, 2)];
            let mut a_blocks_f = Vec::new();
            let mut b_blocks_f = Vec::new();
            let mut x_true_all = Vec::new();
            for (bi, &(m, n, nrhs)) in qr_specs.iter().enumerate() {
                let mut a64: Vec<f64> = (0..(m * n))
                    .map(|i| det_val(500000 + (bi * 10000 + i) as u64))
                    .collect();
                for j in 0..n {
                    a64[j + j * m] += 2.5;
                }
                let x64: Vec<f64> = (0..(n * nrhs))
                    .map(|i| det_val(560000 + (bi * 1000 + i) as u64))
                    .collect();
                let b64 = matmul_col_major(m, nrhs, n, &a64, &x64);
                a_blocks_f.push((
                    m,
                    n,
                    a64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                b_blocks_f.push((
                    m,
                    nrhs,
                    b64.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                ));
                x_true_all.push(x64);
            }
            let a_refs: Vec<(usize, usize, &[F])> = a_blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let b_refs: Vec<(usize, usize, &[F])> = b_blocks_f
                .iter()
                .map(|(r, c, v)| (*r, *c, v.as_slice()))
                .collect();
            let va = VariableBatchedMatrix::from_host_blocks(client, &a_refs).unwrap();
            let vb = VariableBatchedMatrix::from_host_blocks(client, &b_refs).unwrap();

            // Test geqrf_vbatched + ormqr_vbatched roundtrip (Q * Q^T * b = b)
            let mut qr_a = va.clone_device(client);
            let tau = geqrf_vbatched(client, &mut qr_a).unwrap();
            let mut qb = vb.clone_device(client);
            ormqr_vbatched(client, Transpose::Trans, &qr_a, &tau, &mut qb).unwrap();
            ormqr_vbatched(client, Transpose::NoTrans, &qr_a, &tau, &mut qb).unwrap();
            let qb_blocks = qb.to_host_blocks(client).unwrap();
            for (bi, (_, _, bf)) in b_blocks_f.iter().enumerate() {
                let orig: Vec<f64> = bf.iter().map(|v| v.to_f64_val()).collect();
                let got: Vec<f64> = qb_blocks[bi].2.iter().map(|v| v.to_f64_val()).collect();
                let rel = frob_diff(&got, &orig) / frob_norm(&orig);
                assert!(
                    rel < tol * 40.0,
                    "ormqr_vbatched roundtrip block {bi} failed: {rel}"
                );
            }

            // Test qr_solve_vbatched
            let vx = qr_solve_vbatched(client, &va, &vb).unwrap();
            let x_blocks = vx.to_host_blocks(client).unwrap();
            for (bi, x_true) in x_true_all.iter().enumerate() {
                let got: Vec<f64> = x_blocks[bi].2.iter().map(|v| v.to_f64_val()).collect();
                let rel = frob_diff(&got, x_true) / frob_norm(x_true);
                assert!(
                    rel < tol * (qr_specs[bi].0 as f64),
                    "qr_solve_vbatched block {bi} failed: {rel}"
                );
            }
        }
    }

    // ============================================================================
    // Pillar 4b: Strided-Batched Spectral Solvers (syevd & gesvd)
    // ============================================================================

    fn check_batched_spectral<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1.0e-11 } else { 1.0e-3 };

        // 1. syevd_strided_batched across tiny (3x3, 4x4), SMEM (8x8, 16x16, 32x32), and fallback (40x40)
        for &(nb, n, uplo) in &[
            (64usize, 3usize, Uplo::Lower),
            (48, 4, Uplo::Upper),
            (32, 8, Uplo::Lower),
            (16, 16, Uplo::Upper),
            (8, 32, Uplo::Lower),
            (3, 40, Uplo::Lower),
        ] {
            let mut all_a_f64 = Vec::with_capacity(nb * n * n);
            let mut all_a_f = Vec::with_capacity(nb * n * n);
            for b in 0..nb {
                let mut blk = vec![0.0f64; n * n];
                for j in 0..n {
                    for i in 0..=j {
                        let v = det_val(600000 + (b * 2000 + i * n + j) as u64);
                        blk[i + j * n] = v;
                        blk[j + i * n] = v;
                    }
                }
                for &v in &blk {
                    all_a_f64.push(v);
                    all_a_f.push(F::from_f64(v));
                }
            }
            let a_dev = BatchedDenseMatrix::from_col_major(client, nb, n, n, &all_a_f).unwrap();
            let res =
                syevd_strided_batched(client, uplo, EigJob::ValuesAndVectors, &a_dev).unwrap();
            let res_vals = syevd_strided_batched(client, uplo, EigJob::ValuesOnly, &a_dev).unwrap();
            assert!(res_vals.eigenvectors.is_none());

            let vals_all: Vec<f64> = res
                .eigenvalues
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f64_val())
                .collect();
            let vals_only: Vec<f64> = res_vals
                .eigenvalues
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f64_val())
                .collect();
            let vecs_all: Vec<f64> = res
                .eigenvectors
                .as_ref()
                .unwrap()
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f64_val())
                .collect();

            for b in 0..nb {
                let a_b = &all_a_f64[b * n * n..(b + 1) * n * n];
                let w_b = &vals_all[b * n..(b + 1) * n];
                let w_o = &vals_only[b * n..(b + 1) * n];
                let v_b = &vecs_all[b * n * n..(b + 1) * n * n];

                // Ascending order + ValuesOnly agreement
                for i in 1..n {
                    assert!(
                        w_b[i] >= w_b[i - 1] - tol,
                        "syevd_batched unsorted (n={n}, b={b})"
                    );
                }
                let w_diff = frob_diff(w_b, w_o) / frob_norm(w_b).max(1.0);
                assert!(
                    w_diff < tol * (n as f64),
                    "ValuesOnly mismatch (n={n}, b={b}): {w_diff}"
                );

                // Orthogonality & reconstruction A = V diag(w) V^T
                let oerr = ortho_error_cols(n, n, v_b);
                assert!(
                    oerr < tol * (n as f64),
                    "syevd_batched ortho (n={n}, b={b}): {oerr}"
                );
                let mut vd = vec![0.0f64; n * n];
                for j in 0..n {
                    for i in 0..n {
                        vd[i + j * n] = v_b[i + j * n] * w_b[j];
                    }
                }
                let vt = transpose_col_major(n, n, v_b);
                let recon = matmul_col_major(n, n, n, &vd, &vt);
                let rel = frob_diff(&recon, a_b) / frob_norm(a_b).max(1.0);
                assert!(
                    rel < tol * (n as f64),
                    "syevd_batched recon (n={n}, b={b}): {rel}"
                );
            }
        }

        // 2. gesvd_strided_batched across tiny (3x3, 4x3, 3x4), SMEM (8x6, 6x8, 16x16, 24x16), and fallback (36x20)
        //    including a rank-deficient matrix at batch index 0!
        for &(nb, m, n) in &[
            (48usize, 3usize, 3usize),
            (32, 4, 3),
            (32, 3, 4),
            (16, 8, 6),
            (16, 6, 8),
            (12, 16, 16),
            (8, 24, 16),
            (2, 36, 20),
        ] {
            let k = m.min(n);
            let mut all_a_f64 = Vec::with_capacity(nb * m * n);
            let mut all_a_f = Vec::with_capacity(nb * m * n);
            for b in 0..nb {
                let mut blk = vec![0.0f64; m * n];
                if b == 0 {
                    // Rank-1 matrix to exercise singular-vector orthonormal completion!
                    for j in 0..n {
                        for i in 0..m {
                            blk[i + j * m] =
                                det_val(700000 + i as u64) * det_val(700500 + j as u64);
                        }
                    }
                } else {
                    for (idx, v) in blk.iter_mut().enumerate() {
                        *v = det_val(710000 + (b * 2000 + idx) as u64);
                    }
                }
                for &v in &blk {
                    all_a_f64.push(v);
                    all_a_f.push(F::from_f64(v));
                }
            }
            let a_dev = BatchedDenseMatrix::from_col_major(client, nb, m, n, &all_a_f).unwrap();
            let res = gesvd_strided_batched(client, SvdJob::Thin, &a_dev).unwrap();
            let res_vo = gesvd_strided_batched(client, SvdJob::ValuesOnly, &a_dev).unwrap();
            assert!(res_vo.u.is_none() && res_vo.vt.is_none());

            let s_all: Vec<f64> = res
                .s
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f64_val())
                .collect();
            let s_vo: Vec<f64> = res_vo
                .s
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f64_val())
                .collect();
            let u_all: Vec<f64> = res
                .u
                .as_ref()
                .unwrap()
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f64_val())
                .collect();
            let vt_all: Vec<f64> = res
                .vt
                .as_ref()
                .unwrap()
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f64_val())
                .collect();

            for b in 0..nb {
                let a_b = &all_a_f64[b * m * n..(b + 1) * m * n];
                let s_b = &s_all[b * k..(b + 1) * k];
                let s_o = &s_vo[b * k..(b + 1) * k];
                let u_b = &u_all[b * m * k..(b + 1) * m * k];
                let vt_b = &vt_all[b * k * n..(b + 1) * k * n];

                // Descending non-negative singular values + ValuesOnly match
                for i in 0..k {
                    assert!(
                        s_b[i] >= -tol,
                        "negative singular value ({m}x{n}, b={b}): {}",
                        s_b[i]
                    );
                    if i > 0 {
                        assert!(
                            s_b[i] <= s_b[i - 1] + tol,
                            "unsorted singular values ({m}x{n}, b={b})"
                        );
                    }
                }
                let s_diff = frob_diff(s_b, s_o) / frob_norm(s_b).max(1.0);
                assert!(
                    s_diff < tol * (k as f64),
                    "SVD ValuesOnly mismatch ({m}x{n}, b={b}): {s_diff}"
                );

                // U^T U = I_k, Vt * Vt^T = I_k
                let u_oerr = ortho_error_cols(m, k, u_b);
                let v_b = transpose_col_major(k, n, vt_b);
                let v_oerr = ortho_error_cols(n, k, &v_b);
                assert!(
                    u_oerr < tol * (m as f64),
                    "SVD U ortho ({m}x{n}, b={b}): {u_oerr}"
                );
                assert!(
                    v_oerr < tol * (n as f64),
                    "SVD V ortho ({m}x{n}, b={b}): {v_oerr}"
                );

                // Reconstruction A = U diag(s) Vt
                let mut us = vec![0.0f64; m * k];
                for j in 0..k {
                    for i in 0..m {
                        us[i + j * m] = u_b[i + j * m] * s_b[j];
                    }
                }
                let recon = matmul_col_major(m, n, k, &us, vt_b);
                let rel = frob_diff(&recon, a_b) / frob_norm(a_b).max(1.0);
                assert!(
                    rel < tol * (m.max(n) as f64),
                    "SVD recon ({m}x{n}, b={b}): {rel}"
                );
            }
        }
    }

    pub fn check_vbatched_blas_lapack<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_vbatched::<R, F>(client);
    }
    pub fn check_strided_batched_spectral<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_batched_spectral::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn strided_batched_blas_cholesky() {
                let client = $get_client;
                strided_blas_chol_suite::check_strided_blas_cholesky::<$runtime, $float>(&client);
            }

            #[test]
            fn strided_batched_lu() {
                let client = $get_client;
                strided_lu_qr_suite::check_batched_lu::<$runtime, $float>(&client);
            }

            #[test]
            fn strided_batched_qr() {
                let client = $get_client;
                strided_lu_qr_suite::check_batched_qr::<$runtime, $float>(&client);
            }

            #[test]
            fn vbatched_blas_lapack() {
                let client = $get_client;
                vbatched_and_spectral_suite::check_vbatched_blas_lapack::<$runtime, $float>(
                    &client,
                );
            }

            #[test]
            fn batched_spectral() {
                let client = $get_client;
                vbatched_and_spectral_suite::check_strided_batched_spectral::<$runtime, $float>(
                    &client,
                );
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
