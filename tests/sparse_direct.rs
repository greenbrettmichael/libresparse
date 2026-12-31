//! Integration tests for sparse direct solvers (`sparse_ldlt`, `sparse_lu`, `sparse_qr`, and
//! `sparse_direct`: diagnostics, shifted refactorization, iterative refinement, Takahashi selected
//! inversion, `SparseSchurSolver`, `BatchedSparse*`, and `HybridSparseCholesky`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

mod sparse_ldlt_suite {
    use cubecl::prelude::*;

    use libresparse::{
        CsrMatrix, DenseMatrix, DeviceVec, Inertia, LdltConfig, Ordering, SparseLdlt, csr_spmv,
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

    // ------------------------------------------------------------------------------------------------
    // 6. Sparse Symmetric Indefinite L D L^T (SparseLdlt)
    // ------------------------------------------------------------------------------------------------
    fn test_sparse_ldlt<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

        // 6a. SPD 2D Poisson: inertia == (n, 0, 0)
        let (n_spd, rp_spd, ci_spd, vals_spd) = build_poisson_2d::<F>(16, 16, 0.25);
        let a_spd =
            CsrMatrix::from_host(client, n_spd, n_spd, &rp_spd, &ci_spd, &vals_spd).unwrap();
        let mut ldlt_spd =
            SparseLdlt::<F>::analyze(client, n_spd, &rp_spd, &ci_spd, Ordering::Amd).unwrap();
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

        let kkt_csr =
            CsrMatrix::from_host(client, n_kkt, n_kkt, &kkt_rp, &kkt_ci, &kkt_vals).unwrap();
        let mut ldlt_kkt =
            SparseLdlt::<F>::analyze(client, n_kkt, &kkt_rp, &kkt_ci, Ordering::Amd).unwrap();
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
        ldlt_kkt
            .solve_mat(client, &b_mat_dev, &mut x_mat_out)
            .unwrap();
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
        let mut ldlt_sing = SparseLdlt::<F>::analyze_with_config(
            client,
            3,
            &sing_rp,
            &sing_ci,
            Ordering::Natural,
            LdltConfig::default(),
        )
        .unwrap();
        let inertia_sing = ldlt_sing.factorize(client, &sing_a).unwrap();
        assert_eq!(
            inertia_sing.zero, 1,
            "Expected 1 zero pivot: {inertia_sing:?}"
        );

        let mut ldlt_reg = SparseLdlt::<F>::analyze_with_config(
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
        assert_eq!(
            inertia_reg.zero, 0,
            "Expected regularized non-zero pivots: {inertia_reg:?}"
        );

        // 6d. Larger indefinite 2D Helmholtz 48x48 (n = 2304, diag = 4.0 - 0.55 = 3.45 -> many
        // negative eigenvalues, medium supernodes > 32 cols exercising batched BK-medium,
        // batched offdiag_tiled, batched schur_32, and batched solve kernels).
        let (n_helm, rp_helm, ci_helm, vals_helm) = build_poisson_2d::<F>(48, 48, -0.55);
        let a_helm =
            CsrMatrix::from_host(client, n_helm, n_helm, &rp_helm, &ci_helm, &vals_helm).unwrap();
        let mut ldlt_helm = SparseLdlt::<F>::analyze(
            client,
            n_helm,
            &rp_helm,
            &ci_helm,
            Ordering::NestedDissection,
        )
        .unwrap();
        let inertia_helm = ldlt_helm.factorize(client, &a_helm).unwrap();
        assert_eq!(
            inertia_helm.positive + inertia_helm.negative + inertia_helm.zero,
            n_helm
        );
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

        // 6e. 96x96 indefinite 2D Helmholtz (n = 9216) exercising packed-triangle SMEM BK,
        // fused ext_smem_panel, extended small_ext_panel Schur fusion, and single-CTA upper_solve.
        let (n96, rp96, ci96, vals96) = build_poisson_2d::<F>(96, 96, -0.5);
        let a96 = CsrMatrix::from_host(client, n96, n96, &rp96, &ci96, &vals96).unwrap();
        let mut ldlt96 = SparseLdlt::<F>::analyze_csr(client, &a96, Ordering::Auto).unwrap();
        let inertia96 = ldlt96.factorize(client, &a96).unwrap();
        assert_eq!(
            inertia96.positive + inertia96.negative + inertia96.zero,
            n96
        );
        let x96_true: Vec<F> = (0..n96)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 9601)))
            .collect();
        let x96_dev = DeviceVec::from_slice(client, &x96_true);
        let mut b96 = DeviceVec::zeros(client, n96);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a96,
            &x96_dev,
            F::from_f64_lossy(0.0),
            &mut b96,
        )
        .unwrap();
        let mut x96_sol = DeviceVec::zeros(client, n96);
        ldlt96.solve(client, &b96, &mut x96_sol).unwrap();
        let err96 = rel_err(&x96_sol.to_vec(client).unwrap(), &x96_true);
        let tol96 = if F::is_f64() { 1e-8 } else { 5e-2 };
        assert!(
            err96 < tol96,
            "Helmholtz 96x96 solve rel_err={err96} (tol={tol96})"
        );
    }

    pub fn check_sparse_ldlt<F: TestFloat>(client: &Client) {
        test_sparse_ldlt::<F>(client);
    }
}

mod sparse_lu_qr_suite {
    use cubecl::prelude::*;
    use libresparse::low_level::colamd_order;
    use libresparse::{
        CsrMatrix, DenseMatrix, DeviceVec, DirectSolver, LibreSparseError, Ordering, SparseLu,
        SparseLuConfig, SparseQr, Transpose,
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

    fn frob_norm(a: &[f64]) -> f64 {
        a.iter().map(|&v| v * v).sum::<f64>().sqrt()
    }

    // ============================================================================
    // 4. COLAMD Ordering & Sparse Direct Unsymmetric LU (SparseLu)
    // ============================================================================

    fn solve_via_direct_trait<F: Float + CubeElement, S: DirectSolver<F>>(
        solver: &mut S,
        client: &Client,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
    ) {
        solver.solve(client, b, x).expect("DirectSolver::solve");
    }

    fn test_sparse_lu<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-10 } else { 5e-3 };

        // 4a. Direct check of colamd_order on a rectangular matrix
        {
            let (m, n, rp, ci, _) = build_rect_grid_ls(6, 5);
            let perm = colamd_order(m, n, &rp, &ci);
            assert_eq!(perm.len(), n);
            let mut seen = vec![false; n];
            for &p in &perm {
                assert!(p < n && !seen[p], "colamd_order returned invalid perm");
                seen[p] = true;
            }
        }

        // 4b. Nonsymmetric 2D convection-diffusion across all orderings + large-supernode path (30x30)
        //     and 3D convection-diffusion (8x8x8).
        struct LuCase {
            label: &'static str,
            n: usize,
            rp: Vec<i32>,
            ci: Vec<i32>,
            vals_f64: Vec<f64>,
            orderings: Vec<Ordering>,
        }
        let cases = {
            let (n1, rp1, ci1, v1) = build_convdiff_2d(12, 12, 0.85, -0.65);
            let (n2, rp2, ci2, v2) = build_convdiff_2d(30, 30, 0.75, 0.55); // triggers large supernodes (ncols > 32)
            let (n3, rp3, ci3, v3) = build_convdiff_3d(8, 8, 8);
            vec![
                LuCase {
                    label: "2d_12x12",
                    n: n1,
                    rp: rp1,
                    ci: ci1,
                    vals_f64: v1,
                    orderings: vec![
                        Ordering::Colamd,
                        Ordering::Amd,
                        Ordering::NestedDissection,
                        Ordering::Natural,
                    ],
                },
                LuCase {
                    label: "2d_30x30_large",
                    n: n2,
                    rp: rp2,
                    ci: ci2,
                    vals_f64: v2,
                    orderings: vec![Ordering::Amd, Ordering::NestedDissection],
                },
                LuCase {
                    label: "3d_8x8x8",
                    n: n3,
                    rp: rp3,
                    ci: ci3,
                    vals_f64: v3,
                    orderings: vec![Ordering::Amd],
                },
            ]
        };

        for LuCase {
            label,
            n,
            rp,
            ci,
            vals_f64,
            orderings,
        } in &cases
        {
            let n = *n;
            let vals_f: Vec<F> = vals_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let a_dev = CsrMatrix::from_host(client, n, n, rp, ci, &vals_f).unwrap();

            let x_true_f64: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 73 + 11)).collect();
            let b_notrans_f64 = csr_matvec_host(n, rp, ci, vals_f64, &x_true_f64);
            let b_trans_f64 = csr_matvec_trans_host(n, n, rp, ci, vals_f64, &x_true_f64);

            let b_nt_dev = DeviceVec::from_slice(
                client,
                &b_notrans_f64
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            let b_t_dev = DeviceVec::from_slice(
                client,
                &b_trans_f64
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            let x_true_f: Vec<F> = x_true_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();

            for ord in orderings {
                let mut solver = SparseLu::<F>::analyze_csr(client, &a_dev, ord.clone())
                    .unwrap_or_else(|e| panic!("SparseLu::analyze_csr {label} {ord:?}: {e}"));
                assert_eq!(solver.symbolic().matched_count(), n);

                // Verify calling solve before factorize returns NotFactorized
                let mut x_dev = DeviceVec::zeros(client, n);
                let pre_err = solver.solve(client, &b_nt_dev, &mut x_dev);
                assert!(matches!(pre_err, Err(LibreSparseError::NotFactorized(_))));

                solver
                    .factorize(client, &a_dev)
                    .unwrap_or_else(|e| panic!("SparseLu::factorize {label} {ord:?}: {e}"));

                // Single-RHS NoTrans via DirectSolver trait
                solve_via_direct_trait(&mut solver, client, &b_nt_dev, &mut x_dev);
                let x_got = x_dev.to_vec(client).unwrap();
                let err_nt = rel_err(&x_got, &x_true_f);
                assert!(
                    err_nt < tol,
                    "SparseLu {label} {ord:?} NoTrans err={err_nt:e} (tol={tol:e})"
                );

                // Single-RHS Trans
                solver
                    .solve_op(client, Transpose::Trans, &b_t_dev, &mut x_dev)
                    .unwrap();
                let x_got_t = x_dev.to_vec(client).unwrap();
                let err_t = rel_err(&x_got_t, &x_true_f);
                assert!(
                    err_t < tol,
                    "SparseLu {label} {ord:?} Trans err={err_t:e} (tol={tol:e})"
                );

                // Multi-RHS (nrhs = 4) for both NoTrans and Trans
                let nrhs = 4usize;
                let mut x_mat_true = vec![0.0f64; n * nrhs];
                let mut b_mat_nt = vec![0.0f64; n * nrhs];
                let mut b_mat_t = vec![0.0f64; n * nrhs];
                for col in 0..nrhs {
                    let xc: Vec<f64> = (0..n)
                        .map(|i| det_val((col as u64) * 5003 + (i as u64) * 37 + 19))
                        .collect();
                    let b_nt = csr_matvec_host(n, rp, ci, vals_f64, &xc);
                    let b_tr = csr_matvec_trans_host(n, n, rp, ci, vals_f64, &xc);
                    for i in 0..n {
                        x_mat_true[i + col * n] = xc[i];
                        b_mat_nt[i + col * n] = b_nt[i];
                        b_mat_t[i + col * n] = b_tr[i];
                    }
                }
                let x_mat_true_f: Vec<F> =
                    x_mat_true.iter().map(|&v| F::from_f64_lossy(v)).collect();
                let b_mat_nt_dev = DenseMatrix::from_col_major(
                    client,
                    n,
                    nrhs,
                    &b_mat_nt
                        .iter()
                        .map(|&v| F::from_f64_lossy(v))
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let b_mat_t_dev = DenseMatrix::from_col_major(
                    client,
                    n,
                    nrhs,
                    &b_mat_t
                        .iter()
                        .map(|&v| F::from_f64_lossy(v))
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let mut x_mat_dev = DenseMatrix::zeros(client, n, nrhs);

                solver
                    .solve_mat(client, &b_mat_nt_dev, &mut x_mat_dev)
                    .unwrap();
                let err_mnt = rel_err(&x_mat_dev.to_col_major_vec(client).unwrap(), &x_mat_true_f);
                assert!(
                    err_mnt < tol,
                    "SparseLu {label} {ord:?} multi-RHS NoTrans err={err_mnt:e}"
                );

                solver
                    .solve_mat_op(client, Transpose::Trans, &b_mat_t_dev, &mut x_mat_dev)
                    .unwrap();
                let err_mt = rel_err(&x_mat_dev.to_col_major_vec(client).unwrap(), &x_mat_true_f);
                assert!(
                    err_mt < tol,
                    "SparseLu {label} {ord:?} multi-RHS Trans err={err_mt:e}"
                );
            }
        }

        // 4b2. 96x96 nonsymmetric 2D convection-diffusion (n = 9216) exercising fused ext_smem_panel,
        // ext_step_panel, fused swp_trsm_gemm, schur16, extended small_ext_panel, and single-CTA upper_solve.
        {
            let (n, rp, ci, vals_f64) = build_convdiff_2d(96, 96, 0.25, -0.15);
            let vals_f: Vec<F> = vals_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals_f).unwrap();
            let mut solver = SparseLu::<F>::analyze_csr(client, &a, Ordering::Auto).unwrap();
            solver.factorize(client, &a).unwrap();

            let x_true_f64: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 17 + 9607)).collect();
            let x_true_f: Vec<F> = x_true_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let b_nt_f: Vec<F> = csr_matvec_host(n, &rp, &ci, &vals_f64, &x_true_f64)
                .into_iter()
                .map(F::from_f64_lossy)
                .collect();
            let b_t_f: Vec<F> = csr_matvec_trans_host(n, n, &rp, &ci, &vals_f64, &x_true_f64)
                .into_iter()
                .map(F::from_f64_lossy)
                .collect();

            let b_nt_dev = DeviceVec::from_slice(client, &b_nt_f);
            let mut x_dev = DeviceVec::zeros(client, n);
            solver.solve(client, &b_nt_dev, &mut x_dev).unwrap();
            let err_nt = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
            let tol96 = if F::is_f64() { 1e-9 } else { 5e-3 };
            assert!(
                err_nt < tol96,
                "SparseLu 2d_96x96 NoTrans err={err_nt:e} (tol={tol96:e})"
            );

            let b_t_dev = DeviceVec::from_slice(client, &b_t_f);
            solver
                .solve_op(client, Transpose::Trans, &b_t_dev, &mut x_dev)
                .unwrap();
            let err_t = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
            assert!(
                err_t < tol96,
                "SparseLu 2d_96x96 Trans err={err_t:e} (tol={tol96:e})"
            );
        }

        // 4b3. Dense 112x112 non-diagonally-dominant matrix (`k_s = 112, m_off = 0`) exercising
        // multi-step `batched_snode_lu_ext_root_panel_kernel` (`j0 = 0, 32` + finish `j0 = 64`)
        // with heavy partial pivoting across left and trailing columns.
        {
            let n = 112usize;
            let mut rp = Vec::with_capacity(n + 1);
            let mut ci = Vec::with_capacity(n * n);
            let mut vals_f64 = Vec::with_capacity(n * n);
            rp.push(0);
            for i in 0..n {
                for j in 0..n {
                    ci.push(j as i32);
                    // Non-diagonally-dominant pseudo-random entries with strong off-diagonal pivots.
                    let base = det_val((i * 131 + j * 17 + 7) as u64);
                    let v = if j == (i + 37) % n {
                        base + 4.5
                    } else if i == j {
                        base * 0.2
                    } else {
                        base * 0.5
                    };
                    vals_f64.push(v);
                }
                rp.push(ci.len() as i32);
            }
            let vals_f: Vec<F> = vals_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals_f).unwrap();
            let mut solver = SparseLu::<F>::analyze_csr(client, &a, Ordering::Natural).unwrap();
            solver.factorize(client, &a).unwrap();

            let x_true_f64: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 23 + 1121)).collect();
            let x_true_f: Vec<F> = x_true_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let b_nt_f: Vec<F> = csr_matvec_host(n, &rp, &ci, &vals_f64, &x_true_f64)
                .into_iter()
                .map(F::from_f64_lossy)
                .collect();
            let b_t_f: Vec<F> = csr_matvec_trans_host(n, n, &rp, &ci, &vals_f64, &x_true_f64)
                .into_iter()
                .map(F::from_f64_lossy)
                .collect();

            let b_nt_dev = DeviceVec::from_slice(client, &b_nt_f);
            let mut x_dev = DeviceVec::zeros(client, n);
            solver.solve(client, &b_nt_dev, &mut x_dev).unwrap();
            let err_nt = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
            let tol112 = if F::is_f64() { 1e-10 } else { 1e-3 };
            assert!(
                err_nt < tol112,
                "SparseLu dense 112x112 NoTrans err={err_nt:e} (tol={tol112:e})"
            );

            let b_t_dev = DeviceVec::from_slice(client, &b_t_f);
            solver
                .solve_op(client, Transpose::Trans, &b_t_dev, &mut x_dev)
                .unwrap();
            let err_t = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
            assert!(
                err_t < tol112,
                "SparseLu dense 112x112 Trans err={err_t:e} (tol={tol112:e})"
            );
        }

        // 4c. Zero-diagonal row-permuted matrix requiring Hopcroft-Karp matching!
        //     Take 2D 10x10 convdiff and cyclically shift every row by +1 so diagonal is identically 0.
        {
            let (n, rp_orig, ci_orig, v_orig) = build_convdiff_2d(10, 10, 0.4, -0.3);
            let mut rp = Vec::with_capacity(n + 1);
            let mut ci = Vec::with_capacity(ci_orig.len());
            let mut vals = Vec::with_capacity(v_orig.len());
            rp.push(0);
            for new_r in 0..n {
                // Original row `(new_r + 3) % n` placed at `new_r` (no diagonal self-loop!)
                let old_r = (new_r + 3) % n;
                for k in (rp_orig[old_r] as usize)..(rp_orig[old_r + 1] as usize) {
                    ci.push(ci_orig[k]);
                    vals.push(v_orig[k]);
                }
                rp.push(ci.len() as i32);
            }
            let vals_f: Vec<F> = vals.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let a_dev = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals_f).unwrap();

            let x_true: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 193 + 5)).collect();
            let b_host = csr_matvec_host(n, &rp, &ci, &vals, &x_true);
            let b_dev = DeviceVec::from_slice(
                client,
                &b_host
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            let mut x_dev = DeviceVec::zeros(client, n);

            let mut solver = SparseLu::<F>::analyze_csr(client, &a_dev, Ordering::Colamd).unwrap();
            assert_eq!(solver.symbolic().matched_count(), n);
            solver.factorize(client, &a_dev).unwrap();
            solver.solve(client, &b_dev, &mut x_dev).unwrap();
            let err = rel_err(
                &x_dev.to_vec(client).unwrap(),
                &x_true
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            assert!(
                err < tol,
                "SparseLu zero-diagonal Hopcroft-Karp solve err={err:e}"
            );

            // Refactorize with updated values (scaled by 2.5 + shifted entries)
            let vals2: Vec<f64> = vals
                .iter()
                .enumerate()
                .map(|(k, &v)| v * (1.5 + 0.01 * ((k % 7) as f64)))
                .collect();
            let vals2_f: Vec<F> = vals2.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let mut a_dev_mut = a_dev;
            a_dev_mut.update_values(client, &vals2_f).unwrap();
            let b2_host = csr_matvec_host(n, &rp, &ci, &vals2, &x_true);
            let b2_dev = DeviceVec::from_slice(
                client,
                &b2_host
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            solver.factorize(client, &a_dev_mut).unwrap();
            solver.solve(client, &b2_dev, &mut x_dev).unwrap();
            let err2 = rel_err(
                &x_dev.to_vec(client).unwrap(),
                &x_true
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            assert!(err2 < tol, "SparseLu refactorize err={err2:e}");
        }

        // 4d. Singular matrix detection & static pivot_perturbation recovery
        {
            // 4x4 diagonal matrix with a zero on diagonal (2, 2)
            let rp = [0i32, 1, 2, 3, 4];
            let ci = [0i32, 1, 2, 3];
            let vals = [
                F::from_f64_lossy(2.0),
                F::from_f64_lossy(3.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(5.0),
            ];
            let a_sing = CsrMatrix::from_host(client, 4, 4, &rp, &ci, &vals).unwrap();

            let mut solver =
                SparseLu::<F>::analyze_csr(client, &a_sing, Ordering::Natural).unwrap();
            let fac_res = solver.factorize(client, &a_sing);
            assert!(
                matches!(fac_res, Err(LibreSparseError::SingularMatrix { .. })),
                "expected SingularMatrix for zero diagonal, got {fac_res:?}"
            );

            let cfg = SparseLuConfig {
                ordering: Ordering::Natural,
                pivot_perturbation: 1e-4,
                ..SparseLuConfig::default()
            };
            let mut solver_pert =
                SparseLu::<F>::analyze_csr_with_config(client, &a_sing, &cfg).unwrap();
            solver_pert
                .factorize(client, &a_sing)
                .expect("pivot_perturbation should prevent exact singularity");
            let b = DeviceVec::from_slice(
                client,
                &[
                    F::from_f64_lossy(2.0),
                    F::from_f64_lossy(6.0),
                    F::from_f64_lossy(0.0),
                    F::from_f64_lossy(10.0),
                ],
            );
            let mut x = DeviceVec::zeros(client, 4);
            solver_pert.solve(client, &b, &mut x).unwrap();
            let xh: Vec<f64> = x
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            assert!(
                (xh[0] - 1.0).abs() < 1e-3
                    && (xh[1] - 2.0).abs() < 1e-3
                    && (xh[3] - 2.0).abs() < 1e-3
            );
        }
    }

    // ============================================================================
    // 5. Sparse Direct Multifrontal Householder QR (SparseQr)
    // ============================================================================

    fn test_sparse_qr<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-9 } else { 5e-3 };

        // 5a. Overdetermined rectangular least squares:
        //     - 6x5 grid (m=109, n=30): exercises small SMEM fronts
        //     - 14x14 grid (m=731, n=196): triggers large fronts (h > 32 || w > 32) exercising Tier-2 geqrf/ormqr!
        for &(nx, ny, ords) in &[
            (
                6usize,
                5usize,
                &[
                    Ordering::Colamd,
                    Ordering::Amd,
                    Ordering::NestedDissection,
                    Ordering::Natural,
                ][..],
            ),
            (14, 14, &[Ordering::Colamd, Ordering::NestedDissection][..]),
        ] {
            let (m, n, rp, ci, vals_f64) = build_rect_grid_ls(nx, ny);
            let vals_f: Vec<F> = vals_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let a_dev = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals_f).unwrap();
            let a_frob = vals_f64.iter().map(|&v| v * v).sum::<f64>().sqrt();

            // Consistent RHS b_exact = A * x_true, and inconsistent RHS b_ls = A * x_true + noise
            let x_true: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 101 + 7)).collect();
            let b_exact = csr_matvec_host(m, &rp, &ci, &vals_f64, &x_true);
            let b_ls: Vec<f64> = b_exact
                .iter()
                .enumerate()
                .map(|(i, &v)| v + 0.5 * det_val(i as u64 * 257 + 33))
                .collect();

            let b_exact_dev = DeviceVec::from_slice(
                client,
                &b_exact
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            let b_ls_dev = DeviceVec::from_slice(
                client,
                &b_ls
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            let x_true_f: Vec<F> = x_true.iter().map(|&v| F::from_f64_lossy(v)).collect();

            for ord in ords {
                let mut qr = SparseQr::<F>::analyze_csr(client, &a_dev, ord.clone())
                    .unwrap_or_else(|e| panic!("SparseQr::analyze_csr {nx}x{ny} {ord:?}: {e}"));
                if nx == 14 {
                    assert!(
                        qr.symbolic().max_front_height() > 32
                            || qr.symbolic().max_front_width() > 32,
                        "expected large fronts on 14x14 grid to exercise Tier-2 QR path"
                    );
                }
                qr.factorize(client, &a_dev)
                    .unwrap_or_else(|e| panic!("SparseQr::factorize {nx}x{ny} {ord:?}: {e}"));

                // Consistent solve recovers x_true exactly
                let mut x_dev = DeviceVec::zeros(client, n);
                qr.solve_ls(client, &b_exact_dev, &mut x_dev).unwrap();
                let err_exact = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
                assert!(
                    err_exact < tol,
                    "SparseQr consistent {nx}x{ny} {ord:?} err={err_exact:e} (tol={tol:e})"
                );

                // Inconsistent least-squares solve satisfies normal-equation optimality A^T (A x - b) = 0
                qr.solve_ls(client, &b_ls_dev, &mut x_dev).unwrap();
                let x_ls: Vec<f64> = x_dev
                    .to_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let ax = csr_matvec_host(m, &rp, &ci, &vals_f64, &x_ls);
                let r: Vec<f64> = ax.iter().zip(b_ls.iter()).map(|(&u, &v)| u - v).collect();
                let atr = csr_matvec_trans_host(m, n, &rp, &ci, &vals_f64, &r);
                let opt = frob_norm(&atr) / (a_frob * frob_norm(&b_ls).max(1.0));
                assert!(
                    opt < tol,
                    "SparseQr LS normal-eq {nx}x{ny} {ord:?} opt={opt:e} (tol={tol:e})"
                );

                // Multi-RHS least-squares (nrhs = 3)
                let nrhs = 3usize;
                let mut b_mat_host = vec![0.0; m * nrhs];
                for col in 0..nrhs {
                    for i in 0..m {
                        b_mat_host[i + col * m] =
                            det_val((col as u64) * 9001 + (i as u64) * 43 + 17);
                    }
                }
                let b_mat_dev = DenseMatrix::from_col_major(
                    client,
                    m,
                    nrhs,
                    &b_mat_host
                        .iter()
                        .map(|&v| F::from_f64_lossy(v))
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                let mut x_mat_dev = DenseMatrix::zeros(client, n, nrhs);
                qr.solve_ls_mat(client, &b_mat_dev, &mut x_mat_dev).unwrap();
                let x_mat_host: Vec<f64> = x_mat_dev
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                for col in 0..nrhs {
                    let xc = &x_mat_host[col * n..(col + 1) * n];
                    let bc = &b_mat_host[col * m..(col + 1) * m];
                    let axc = csr_matvec_host(m, &rp, &ci, &vals_f64, xc);
                    let rc: Vec<f64> = axc.iter().zip(bc.iter()).map(|(&u, &v)| u - v).collect();
                    let atrc = csr_matvec_trans_host(m, n, &rp, &ci, &vals_f64, &rc);
                    let opt_c = frob_norm(&atrc) / (a_frob * frob_norm(bc).max(1.0));
                    assert!(
                        opt_c < tol,
                        "SparseQr solve_ls_mat {nx}x{ny} {ord:?} col={col} opt={opt_c:e}"
                    );
                }

                // Test apply_qt + apply_q orthogonality (Q_1^T Q_1 = I_n) and projection on small 6x5
                if nx == 6 && matches!(ord, Ordering::Colamd) {
                    let mut eye_n = vec![F::from_f64_lossy(0.0); n * n];
                    for i in 0..n {
                        eye_n[i + i * n] = F::from_f64_lossy(1.0);
                    }
                    let eye_n_dev = DenseMatrix::from_col_major(client, n, n, &eye_n).unwrap();
                    let q1_dev = qr.apply_q_mat(client, &eye_n_dev).unwrap();
                    let qtq_dev = qr.apply_qt_mat(client, &q1_dev).unwrap();
                    let qtq_host = qtq_dev.to_col_major_vec(client).unwrap();
                    let ortho_err = rel_err(&qtq_host, &eye_n);
                    assert!(
                        ortho_err < tol,
                        "SparseQr Q_1^T Q_1 != I_n: err={ortho_err:e}"
                    );

                    // Also verify step-by-step apply_qt + solve_r matches solve_ls
                    let c_vec = qr.apply_qt(client, &b_exact_dev).unwrap();
                    let mut x_step = DeviceVec::zeros(client, n);
                    qr.solve_r(client, &c_vec, &mut x_step).unwrap();
                    let step_err = rel_err(&x_step.to_vec(client).unwrap(), &x_true_f);
                    assert!(step_err < tol, "SparseQr apply_qt+solve_r err={step_err:e}");

                    // Verify Q_1 (Q_1^T b_exact) == b_exact (since b_exact is in range(A) = range(Q_1))
                    let proj = qr.apply_q(client, &c_vec).unwrap();
                    let proj_err = rel_err(
                        &proj.to_vec(client).unwrap(),
                        &b_exact
                            .iter()
                            .map(|&v| F::from_f64_lossy(v))
                            .collect::<Vec<_>>(),
                    );
                    assert!(
                        proj_err < tol,
                        "SparseQr Q_1 Q_1^T b_exact != b_exact: err={proj_err:e}"
                    );
                }
            }
        }

        // 5b. Square nonsymmetric system via SparseQr + DirectSolver trait + refactorize
        {
            let (n, rp, ci, vals_f64) = build_convdiff_2d(10, 10, 0.9, -0.5);
            let vals_f: Vec<F> = vals_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let mut a_dev = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals_f).unwrap();
            let x_true: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 149 + 23)).collect();
            let b_host = csr_matvec_host(n, &rp, &ci, &vals_f64, &x_true);
            let b_dev = DeviceVec::from_slice(
                client,
                &b_host
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            );
            let mut x_dev = DeviceVec::zeros(client, n);

            let mut qr = SparseQr::<F>::analyze_csr(client, &a_dev, Ordering::Colamd).unwrap();
            qr.factorize(client, &a_dev).unwrap();
            solve_via_direct_trait(&mut qr, client, &b_dev, &mut x_dev);
            let x_true_f: Vec<F> = x_true.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let err = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
            assert!(err < tol, "SparseQr square DirectSolver err={err:e}");

            // Refactorize with updated values
            let vals2: Vec<f64> = vals_f64.iter().map(|&v| v * 1.75).collect();
            let vals2_f: Vec<F> = vals2.iter().map(|&v| F::from_f64_lossy(v)).collect();
            a_dev.update_values(client, &vals2_f).unwrap();
            let b2 = csr_matvec_host(n, &rp, &ci, &vals2, &x_true);
            let b2_dev = DeviceVec::from_slice(
                client,
                &b2.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
            );
            qr.factorize(client, &a_dev).unwrap();
            qr.solve_ls(client, &b2_dev, &mut x_dev).unwrap();
            let err2 = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
            assert!(err2 < tol, "SparseQr refactorize err={err2:e}");
        }

        // 5c. Rank-deficient rectangular matrix returns SingularMatrix on solve_r / solve_ls
        {
            // 4x3 matrix with column 1 identically zero (via zero value)
            let rp = [0i32, 2, 4, 5, 6];
            let ci = [0i32, 1, 1, 2, 0, 2];
            let vals = [
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(2.0),
                F::from_f64_lossy(3.0),
                F::from_f64_lossy(4.0),
            ];
            let a_rd = CsrMatrix::from_host(client, 4, 3, &rp, &ci, &vals).unwrap();
            let mut qr = SparseQr::<F>::analyze_csr(client, &a_rd, Ordering::Natural).unwrap();
            qr.factorize(client, &a_rd).unwrap();
            let b = DeviceVec::from_slice(
                client,
                &[
                    F::from_f64_lossy(1.0),
                    F::from_f64_lossy(2.0),
                    F::from_f64_lossy(3.0),
                    F::from_f64_lossy(4.0),
                ],
            );
            let mut x = DeviceVec::zeros(client, 3);
            let res = qr.solve_ls(client, &b, &mut x);
            assert!(
                matches!(res, Err(LibreSparseError::SingularMatrix { .. })),
                "expected SingularMatrix for rank-deficient SparseQr, got {res:?}"
            );
        }
    }

    pub fn check_sparse_lu<F: TestFloat>(client: &Client) {
        test_sparse_lu::<F>(client);
    }
    pub fn check_sparse_qr<F: TestFloat>(client: &Client) {
        test_sparse_qr::<F>(client);
    }
}

mod sparse_direct_ext_suite {
    use cubecl::prelude::*;
    use libresparse::{
        BatchedSparseCholesky, BatchedSparseLdlt, BatchedSparseLu, CsrMatrix, DenseMatrix,
        DeviceVec, HybridMemoryConfig, HybridSparseCholesky, IrConfig, LdltConfig, Ordering,
        SchurFactorKind, SparseCholesky, SparseLdlt, SparseLu, SparseLuConfig, SparseSchurSolver,
        Transpose, csr_spmm, csr_to_dense, lu_solve,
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

    fn vec_to_f64<F: TestFloat>(client: &Client, v: &DeviceVec<F>) -> Vec<f64> {
        v.to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect()
    }

    fn dense_to_f64<F: TestFloat>(client: &Client, m: &DenseMatrix<F>) -> Vec<f64> {
        m.to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect()
    }

    /// Build a 2D 5-point SPD grid Laplacian of size `(gx * gy)` with diagonal shift `shift`.
    fn build_2d_spd_grid(
        gx: usize,
        gy: usize,
        shift: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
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
    // Pillar 4: cuDSS Diagnostics, Shifted Refactor, IR & Takahashi Selected Inv
    // ============================================================================

    fn check_pillar4_cudss_diagnostics_shift_ir_takahashi<F: TestFloat>(client: &Client) {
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
            let b_dev = DeviceVec::from_slice(
                client,
                &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let mut x_dev = DeviceVec::zeros(client, n);
            let rep = chol
                .solve_refined(client, &a, &b_dev, &mut x_dev, &IrConfig::default())
                .unwrap();
            assert!(
                rep.final_rel_residual < tol,
                "Cholesky solve_refined residual={:.3e}",
                rep.final_rel_residual
            );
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
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64(1.0),
                &a,
                &xm_dev,
                F::from_f64(0.0),
                &mut bm_dev,
            )
            .unwrap();
            let mut xm_out = DenseMatrix::zeros(client, n, nrhs);
            let mrep = chol
                .solve_mat_refined(client, &a, &bm_dev, &mut xm_out, &IrConfig::default())
                .unwrap();
            assert!(mrep.final_rel_residual < tol);
            assert!(rel_err_slice(&dense_to_f64(client, &xm_out), &xm_true) < tol);

            // factorize_shifted(A + sigma * I) without mutating A!
            let sigma = 2.5;
            chol.factorize_shifted(client, &a, F::from_f64(sigma))
                .unwrap();
            let b_shifted: Vec<f64> = (0..n).map(|i| b_host[i] + sigma * x_true[i]).collect();
            let bs_dev = DeviceVec::from_slice(
                client,
                &b_shifted
                    .iter()
                    .map(|&v| F::from_f64(v))
                    .collect::<Vec<_>>(),
            );
            chol.solve(client, &bs_dev, &mut x_dev).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol,
                "factorize_shifted failed"
            );

            // factorize_shifted_diag(A + diag(d))
            let d_shift: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * (i as f64)).collect();
            let d_shift_dev = DeviceVec::from_slice(
                client,
                &d_shift.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            chol.factorize_shifted_diag(client, &a, &d_shift_dev)
                .unwrap();
            let b_dshifted: Vec<f64> = (0..n).map(|i| b_host[i] + d_shift[i] * x_true[i]).collect();
            let bds_dev = DeviceVec::from_slice(
                client,
                &b_dshifted
                    .iter()
                    .map(|&v| F::from_f64(v))
                    .collect::<Vec<_>>(),
            );
            chol.solve(client, &bds_dev, &mut x_dev).unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol,
                "factorize_shifted_diag failed"
            );

            // Verify original `a` was NOT mutated
            let (_, _, a_vals_after) = a.to_host(client).unwrap();
            let a_after_f64: Vec<f64> = a_vals_after
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            assert!(
                max_abs_diff(&a_after_f64, &vals) < tol,
                "factorize_shifted mutated input A!"
            );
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
            let mut ldlt =
                SparseLdlt::analyze_csr_with_config(client, &a, Ordering::Amd, cfg).unwrap();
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
            let b_dev = DeviceVec::from_slice(
                client,
                &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let mut x_dev = DeviceVec::zeros(client, n);
            let rep = ldlt
                .solve_refined(client, &a, &b_dev, &mut x_dev, &IrConfig::default())
                .unwrap();
            assert!(rep.final_rel_residual < tol * 10.0);
            assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol * 10.0);

            let sigma = 1.75;
            ldlt.factorize_shifted(client, &a, F::from_f64(sigma))
                .unwrap();
            let b_sh: Vec<f64> = (0..n).map(|i| b_host[i] + sigma * x_true[i]).collect();
            let bsh_dev = DeviceVec::from_slice(
                client,
                &b_sh.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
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
            let b_dev = DeviceVec::from_slice(
                client,
                &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            let mut x_dev = DeviceVec::zeros(client, n);
            let rep = lu
                .solve_refined(client, &a, &b_dev, &mut x_dev, &IrConfig::default())
                .unwrap();
            assert!(rep.final_rel_residual < tol * 10.0);
            assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol * 10.0);

            let sigma = 2.0;
            lu.factorize_shifted(client, &a, F::from_f64(sigma))
                .unwrap();
            let b_sh: Vec<f64> = (0..n).map(|i| b_host[i] + sigma * x_true[i]).collect();
            let bsh_dev = DeviceVec::from_slice(
                client,
                &b_sh.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            lu.solve(client, &bsh_dev, &mut x_dev).unwrap();
            assert!(rel_err_slice(&vec_to_f64(client, &x_dev), &x_true) < tol * 10.0);
        }
    }

    // ============================================================================
    // Pillar 5: Schur Complement Mode, Batched Direct Solvers & Hybrid Out-of-Core
    // ============================================================================

    fn check_pillar5_schur_batched_hybrid<F: TestFloat>(client: &Client) {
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
            let b_dev = DeviceVec::from_slice(
                client,
                &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );

            for &kind in &[
                SchurFactorKind::Cholesky,
                SchurFactorKind::Ldlt,
                SchurFactorKind::Lu,
            ] {
                let mut schur =
                    SparseSchurSolver::analyze(client, &a, &schur_idx, kind, Ordering::Amd)
                        .unwrap();
                schur.factorize(client, &a).unwrap();

                let s_dense = schur.schur_complement_dense().unwrap();
                let s_csr = schur
                    .schur_complement_csr(client, F::from_f64(0.0))
                    .unwrap();
                let s_from_csr = csr_to_dense(client, &s_csr).unwrap();
                assert!(
                    max_abs_diff(
                        &dense_to_f64(client, s_dense),
                        &dense_to_f64(client, &s_from_csr)
                    ) < tol,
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
                schur
                    .back_substitute(client, &b_dev, &x_s, &mut x_full)
                    .unwrap();

                assert!(
                    rel_err_slice(&vec_to_f64(client, &x_full), &x_true) < tol,
                    "SparseSchurSolver ({kind:?}) split solve failed: err={:.3e}",
                    rel_err_slice(&vec_to_f64(client, &x_full), &x_true)
                );
            }
        }

        // --- 5A-ext. SparseSchurSolver edge cases & invariants ---
        {
            // (1) Out-of-order schur_indices + exact S agreement across Cholesky/Ldlt/Lu +
            //     repeated factorize after update_values() + all Ordering variants.
            let (n, rp, ci, vals) = build_2d_spd_grid(6, 6, 1.5);
            let schur_idx: Vec<usize> = vec![35, 0, 29, 5, 17, 11, 30, 23];
            let n2 = schur_idx.len();
            let n1 = n - n2;
            let vals_f: Vec<F> = vals.iter().map(|&v| F::from_f64(v)).collect();
            let mut a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals_f).unwrap();

            // Compute reference S from Lu, then compare Cholesky & Ldlt element-wise.
            let mut ref_lu = SparseSchurSolver::analyze(
                client,
                &a,
                &schur_idx,
                SchurFactorKind::Lu,
                Ordering::Amd,
            )
            .unwrap();
            ref_lu.factorize(client, &a).unwrap();
            let s_ref = dense_to_f64(client, ref_lu.schur_complement_dense().unwrap());

            let custom_perm: Vec<usize> = (0..n1).rev().collect();
            for ord in [
                Ordering::Natural,
                Ordering::Amd,
                Ordering::NestedDissection,
                Ordering::Auto,
                Ordering::Rcm,
                Ordering::Custom(custom_perm),
            ] {
                for &kind in &[SchurFactorKind::Cholesky, SchurFactorKind::Ldlt] {
                    let mut schur =
                        SparseSchurSolver::analyze(client, &a, &schur_idx, kind, ord.clone())
                            .unwrap();
                    assert_eq!(schur.interior_dim(), n1);
                    assert_eq!(schur.schur_dim(), n2);
                    schur.factorize(client, &a).unwrap();
                    let s_got = dense_to_f64(client, schur.schur_complement_dense().unwrap());
                    assert!(
                        max_abs_diff(&s_got, &s_ref) < tol,
                        "S mismatch vs LU for {kind:?}/{ord:?}: diff={:.3e}",
                        max_abs_diff(&s_got, &s_ref)
                    );
                }
            }

            // Repeated factorize after update_values() (shift diagonal by +2.5).
            let mut vals_shifted = vals.clone();
            for i in 0..n {
                for k in (rp[i] as usize)..(rp[i + 1] as usize) {
                    if ci[k] as usize == i {
                        vals_shifted[k] += 2.5;
                    }
                }
            }
            let x_true: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
            let b_shifted = csr_matvec_host(n, &rp, &ci, &vals_shifted, &x_true);
            let b_sh_dev = DeviceVec::from_slice(
                client,
                &b_shifted
                    .iter()
                    .map(|&v| F::from_f64(v))
                    .collect::<Vec<_>>(),
            );
            let mut chol_rep = SparseSchurSolver::analyze(
                client,
                &a,
                &schur_idx,
                SchurFactorKind::Cholesky,
                Ordering::Amd,
            )
            .unwrap();
            let mut ldlt_rep = SparseSchurSolver::analyze(
                client,
                &a,
                &schur_idx,
                SchurFactorKind::Ldlt,
                Ordering::Amd,
            )
            .unwrap();
            let mut lu_rep = SparseSchurSolver::analyze(
                client,
                &a,
                &schur_idx,
                SchurFactorKind::Lu,
                Ordering::Amd,
            )
            .unwrap();
            chol_rep.factorize(client, &a).unwrap();
            ldlt_rep.factorize(client, &a).unwrap();
            lu_rep.factorize(client, &a).unwrap();

            let vals_sh_f: Vec<F> = vals_shifted.iter().map(|&v| F::from_f64(v)).collect();
            a.update_values(client, &vals_sh_f).unwrap();
            chol_rep.factorize(client, &a).unwrap();
            ldlt_rep.factorize(client, &a).unwrap();
            lu_rep.factorize(client, &a).unwrap();
            let s_lu_sh = dense_to_f64(client, lu_rep.schur_complement_dense().unwrap());
            for (name, solver) in [("Cholesky", &mut chol_rep), ("Ldlt", &mut ldlt_rep)] {
                let s_cur = dense_to_f64(client, solver.schur_complement_dense().unwrap());
                assert!(
                    max_abs_diff(&s_cur, &s_lu_sh) < tol,
                    "repeated factorize S mismatch for {name}"
                );
                let s_host = solver
                    .schur_complement_dense()
                    .unwrap()
                    .to_col_major_vec(client)
                    .unwrap();
                let mut x_s = solver.forward_eliminate(client, &b_sh_dev).unwrap();
                let mut s_copy = DenseMatrix::from_col_major(client, n2, n2, &s_host).unwrap();
                lu_solve(client, &mut s_copy, &mut x_s).unwrap();
                let mut x_full = DeviceVec::zeros(client, n);
                solver
                    .back_substitute(client, &b_sh_dev, &x_s, &mut x_full)
                    .unwrap();
                assert!(
                    rel_err_slice(&vec_to_f64(client, &x_full), &x_true) < tol,
                    "repeated factorize split solve failed for {name}"
                );
            }

            // (2) Indefinite symmetric KKT/saddle-point matrix with zero diagonal entries in A_11
            //     (forces 2x2 Bunch-Kaufman pivots inside SparseLdlt Schur mode).
            let n_indef = 16usize;
            let mut rows_indef: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_indef];
            let mut add_sym = |r: usize, c: usize, v: f64| {
                rows_indef[r].push((c, v));
                if r != c {
                    rows_indef[c].push((r, v));
                }
            };
            // Pairs (0,1), (2,3), (4,5) have zero diagonal & strong off-diagonal -> 2x2 pivots!
            for p in 0..3 {
                add_sym(2 * p, 2 * p + 1, 2.5 + 0.3 * (p as f64));
            }
            // Remaining interior rows 6..12 with negative & positive diagonals.
            for i in 6..12 {
                let diag = if i % 2 == 0 { -3.5 } else { 4.2 };
                add_sym(i, i, diag);
            }
            // Cross couplings inside A_11 and between A_11 and Schur set I_2 = [12, 13, 14, 15].
            add_sym(0, 6, 0.7);
            add_sym(1, 7, -0.6);
            add_sym(2, 8, 0.5);
            add_sym(3, 9, -0.8);
            add_sym(4, 10, 0.9);
            add_sym(5, 11, -0.4);
            add_sym(6, 7, 0.5);
            add_sym(8, 9, -0.5);
            add_sym(10, 11, 0.6);
            for j in 0..4 {
                add_sym(12 + j, 12 + j, 5.0 + (j as f64));
                add_sym(2 * (j % 3), 12 + j, 0.8 - 0.1 * (j as f64));
                add_sym(6 + j, 12 + j, -0.7);
                if j + 1 < 4 {
                    add_sym(12 + j, 12 + j + 1, 0.3);
                }
            }
            let mut rp_in = vec![0i32; n_indef + 1];
            let mut ci_in = Vec::new();
            let mut v_in = Vec::new();
            for r in 0..n_indef {
                rows_indef[r].sort_by_key(|&(c, _)| c);
                for &(c, v) in &rows_indef[r] {
                    ci_in.push(c as i32);
                    v_in.push(v);
                }
                rp_in[r + 1] = ci_in.len() as i32;
            }
            let a_in = CsrMatrix::from_host(
                client,
                n_indef,
                n_indef,
                &rp_in,
                &ci_in,
                &v_in.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let schur_in = vec![12, 13, 14, 15];
            let x_in_true: Vec<f64> = (0..n_indef).map(|_| lcg(&mut seed)).collect();
            let b_in_h = csr_matvec_host(n_indef, &rp_in, &ci_in, &v_in, &x_in_true);
            let b_in_dev = DeviceVec::from_slice(
                client,
                &b_in_h.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );

            let mut s_in_ldlt = SparseSchurSolver::analyze(
                client,
                &a_in,
                &schur_in,
                SchurFactorKind::Ldlt,
                Ordering::Natural,
            )
            .unwrap();
            s_in_ldlt.factorize(client, &a_in).unwrap();
            let mut s_in_lu = SparseSchurSolver::analyze(
                client,
                &a_in,
                &schur_in,
                SchurFactorKind::Lu,
                Ordering::Natural,
            )
            .unwrap();
            s_in_lu.factorize(client, &a_in).unwrap();
            assert!(
                max_abs_diff(
                    &dense_to_f64(client, s_in_ldlt.schur_complement_dense().unwrap()),
                    &dense_to_f64(client, s_in_lu.schur_complement_dense().unwrap()),
                ) < tol * 10.0,
                "Indefinite LDLT Schur complement differs from LU"
            );
            let s_in_host = s_in_ldlt
                .schur_complement_dense()
                .unwrap()
                .to_col_major_vec(client)
                .unwrap();
            let mut x_s_in = s_in_ldlt.forward_eliminate(client, &b_in_dev).unwrap();
            let mut s_in_copy = DenseMatrix::from_col_major(client, 4, 4, &s_in_host).unwrap();
            lu_solve(client, &mut s_in_copy, &mut x_s_in).unwrap();
            let mut x_in_full = DeviceVec::zeros(client, n_indef);
            s_in_ldlt
                .back_substitute(client, &b_in_dev, &x_s_in, &mut x_in_full)
                .unwrap();
            assert!(
                rel_err_slice(&vec_to_f64(client, &x_in_full), &x_in_true) < tol * 10.0,
                "Indefinite LDLT split solve failed"
            );

            // (3) Disconnected interior components (one connected to I_2, one isolated) +
            //     completely decoupled A_12 = 0 case.
            let n_dc = 12usize;
            let mut rows_dc: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_dc];
            let mut add_dc = |r: usize, c: usize, v: f64| {
                rows_dc[r].push((c, v));
                if r != c {
                    rows_dc[c].push((r, v));
                }
            };
            // Component 0..4 isolated interior chain; Component 4..8 connects to Schur 8..12.
            for i in 0..n_dc {
                add_dc(i, i, 4.0 + 0.1 * (i as f64));
            }
            for i in 0..3 {
                add_dc(i, i + 1, -0.5);
            }
            for i in 4..7 {
                add_dc(i, i + 1, -0.5);
            }
            add_dc(7, 8, -0.6);
            add_dc(6, 9, -0.4);
            for i in 8..11 {
                add_dc(i, i + 1, -0.3);
            }
            let mut rp_dc = vec![0i32; n_dc + 1];
            let mut ci_dc = Vec::new();
            let mut v_dc = Vec::new();
            for r in 0..n_dc {
                rows_dc[r].sort_by_key(|&(c, _)| c);
                for &(c, v) in &rows_dc[r] {
                    ci_dc.push(c as i32);
                    v_dc.push(v);
                }
                rp_dc[r + 1] = ci_dc.len() as i32;
            }
            let a_dc = CsrMatrix::from_host(
                client,
                n_dc,
                n_dc,
                &rp_dc,
                &ci_dc,
                &v_dc.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let x_dc_true: Vec<f64> = (0..n_dc).map(|_| lcg(&mut seed)).collect();
            let b_dc_h = csr_matvec_host(n_dc, &rp_dc, &ci_dc, &v_dc, &x_dc_true);
            let b_dc_dev = DeviceVec::from_slice(
                client,
                &b_dc_h.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );
            // Case 3a: mixed connected/isolated interior (schur = 8..12)
            // Case 3b: completely decoupled A_12 = 0 (schur = 0..4)
            for schur_dc in [vec![8, 9, 10, 11], vec![0, 1, 2, 3]] {
                for &kind in &[
                    SchurFactorKind::Cholesky,
                    SchurFactorKind::Ldlt,
                    SchurFactorKind::Lu,
                ] {
                    let mut sch =
                        SparseSchurSolver::analyze(client, &a_dc, &schur_dc, kind, Ordering::Amd)
                            .unwrap();
                    sch.factorize(client, &a_dc).unwrap();
                    let sh = sch
                        .schur_complement_dense()
                        .unwrap()
                        .to_col_major_vec(client)
                        .unwrap();
                    let mut xs = sch.forward_eliminate(client, &b_dc_dev).unwrap();
                    let mut sc =
                        DenseMatrix::from_col_major(client, schur_dc.len(), schur_dc.len(), &sh)
                            .unwrap();
                    lu_solve(client, &mut sc, &mut xs).unwrap();
                    let mut xf = DeviceVec::zeros(client, n_dc);
                    sch.back_substitute(client, &b_dc_dev, &xs, &mut xf)
                        .unwrap();
                    assert!(
                        rel_err_slice(&vec_to_f64(client, &xf), &x_dc_true) < tol,
                        "Disconnected Schur ({kind:?}, schur={schur_dc:?}) failed"
                    );
                }
            }

            // (4) Extreme sizes: n2 = 1, n1 = 1, and n2 = 280 (> max_snode_cols = 256).
            for schur_ext in [vec![n - 1], (1..n).collect::<Vec<usize>>()] {
                let (n_e, rp_e, ci_e, v_e) = build_2d_spd_grid(6, 6, 1.5);
                let a_e = CsrMatrix::from_host(
                    client,
                    n_e,
                    n_e,
                    &rp_e,
                    &ci_e,
                    &v_e.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                )
                .unwrap();
                let x_e: Vec<f64> = (0..n_e).map(|_| lcg(&mut seed)).collect();
                let b_e = csr_matvec_host(n_e, &rp_e, &ci_e, &v_e, &x_e);
                let b_e_dev = DeviceVec::from_slice(
                    client,
                    &b_e.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                );
                for &kind in &[SchurFactorKind::Cholesky, SchurFactorKind::Ldlt] {
                    let mut sch =
                        SparseSchurSolver::analyze(client, &a_e, &schur_ext, kind, Ordering::Amd)
                            .unwrap();
                    sch.factorize(client, &a_e).unwrap();
                    let sh = sch
                        .schur_complement_dense()
                        .unwrap()
                        .to_col_major_vec(client)
                        .unwrap();
                    let mut xs = sch.forward_eliminate(client, &b_e_dev).unwrap();
                    let mut sc =
                        DenseMatrix::from_col_major(client, schur_ext.len(), schur_ext.len(), &sh)
                            .unwrap();
                    lu_solve(client, &mut sc, &mut xs).unwrap();
                    let mut xf = DeviceVec::zeros(client, n_e);
                    sch.back_substitute(client, &b_e_dev, &xs, &mut xf).unwrap();
                    assert!(
                        rel_err_slice(&vec_to_f64(client, &xf), &x_e) < tol,
                        "Extreme size Schur ({kind:?}, n2={}) failed",
                        schur_ext.len()
                    );
                }
            }

            // n2 = 280 (> default max_snode_cols = 256) verifies s_root is never split.
            {
                let (n_big, rp_b, ci_b, v_b) = build_2d_spd_grid(18, 18, 2.0);
                let a_b = CsrMatrix::from_host(
                    client,
                    n_big,
                    n_big,
                    &rp_b,
                    &ci_b,
                    &v_b.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                )
                .unwrap();
                let schur_big: Vec<usize> = ((n_big - 280)..n_big).collect();
                let x_b: Vec<f64> = (0..n_big).map(|_| lcg(&mut seed)).collect();
                let b_b = csr_matvec_host(n_big, &rp_b, &ci_b, &v_b, &x_b);
                let b_b_dev = DeviceVec::from_slice(
                    client,
                    &b_b.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
                );
                for &kind in &[SchurFactorKind::Cholesky, SchurFactorKind::Ldlt] {
                    let mut sch =
                        SparseSchurSolver::analyze(client, &a_b, &schur_big, kind, Ordering::Amd)
                            .unwrap();
                    sch.factorize(client, &a_b).unwrap();
                    let sh = sch
                        .schur_complement_dense()
                        .unwrap()
                        .to_col_major_vec(client)
                        .unwrap();
                    let mut xs = sch.forward_eliminate(client, &b_b_dev).unwrap();
                    let mut sc = DenseMatrix::from_col_major(client, 280, 280, &sh).unwrap();
                    lu_solve(client, &mut sc, &mut xs).unwrap();
                    let mut xf = DeviceVec::zeros(client, n_big);
                    sch.back_substitute(client, &b_b_dev, &xs, &mut xf).unwrap();
                    assert!(
                        rel_err_slice(&vec_to_f64(client, &xf), &x_b) < tol * 2.0,
                        "Large n2=280 Schur ({kind:?}) failed"
                    );
                }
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

            let mat_refs: Vec<&CsrMatrix<F>> = matrices.iter().collect();
            let rhs_refs: Vec<&DeviceVec<F>> = rhs_vecs.iter().collect();
            let mut bchol =
                BatchedSparseCholesky::analyze_uniform(client, &matrices[0], batch, Ordering::Amd)
                    .unwrap();
            assert!(
                bchol.is_gpu_uniform_batched(),
                "6x6 2D grid should use true GPU-uniform batched kernel path"
            );
            bchol.factorize_batch(client, &mat_refs).unwrap();
            let mut x_outs: Vec<DeviceVec<F>> =
                (0..batch).map(|_| DeviceVec::zeros(client, n)).collect();
            let mut x_mut_refs: Vec<&mut DeviceVec<F>> = x_outs.iter_mut().collect();
            bchol
                .solve_batch(client, &rhs_refs, &mut x_mut_refs)
                .unwrap();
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
            bchol
                .solve_packed(client, &packed_rhs, &mut packed_x)
                .unwrap();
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
            let mut nu_chol = BatchedSparseCholesky::analyze_non_uniform(
                client,
                &[&matrices[0], &m2],
                Ordering::Amd,
            )
            .unwrap();
            nu_chol
                .factorize_batch(client, &[&matrices[0], &m2])
                .unwrap();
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
            let mut lx: Vec<DeviceVec<F>> = (0..4).map(|_| DeviceVec::zeros(client, n)).collect();
            let mut lx_refs: Vec<&mut DeviceVec<F>> = lx.iter_mut().collect();
            bldlt
                .solve_batch(client, &rhs_refs[..4], &mut lx_refs)
                .unwrap();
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
            let mut lux: Vec<DeviceVec<F>> = (0..4).map(|_| DeviceVec::zeros(client, n)).collect();
            let mut lux_refs: Vec<&mut DeviceVec<F>> = lux.iter_mut().collect();
            blu.solve_batch(client, &rhs_refs[..4], &mut lux_refs)
                .unwrap();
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
            let b_dev = DeviceVec::from_slice(
                client,
                &b_host.iter().map(|&v| F::from_f64(v)).collect::<Vec<_>>(),
            );

            // Forced OutOfCore with tiny VRAM budget (4 KiB)
            let ooc_cfg = HybridMemoryConfig {
                device_memory_limit_bytes: 4096,
                enable_hybrid_mode: true,
            };
            let mut hybrid =
                HybridSparseCholesky::analyze_csr(client, &a, Ordering::Amd, ooc_cfg).unwrap();
            let st = hybrid.stats();
            assert!(
                st.used_hybrid_mode,
                "Expected HybridSparseCholesky used_hybrid_mode == true"
            );
            assert!(
                st.num_slabs >= 2,
                "Expected >= 2 host slabs, got {}",
                st.num_slabs
            );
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

    pub fn check_diagnostics_shift_ir_takahashi<F: TestFloat>(client: &Client) {
        check_pillar4_cudss_diagnostics_shift_ir_takahashi::<F>(client);
    }
    pub fn check_schur_batched_hybrid<F: TestFloat>(client: &Client) {
        check_pillar5_schur_batched_hybrid::<F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn sparse_ldlt() {
                let client = $get_client;
                sparse_ldlt_suite::check_sparse_ldlt::<$float>(&client);
            }

            #[test]
            fn sparse_lu() {
                let client = $get_client;
                sparse_lu_qr_suite::check_sparse_lu::<$float>(&client);
            }

            #[test]
            fn sparse_qr() {
                let client = $get_client;
                sparse_lu_qr_suite::check_sparse_qr::<$float>(&client);
            }

            #[test]
            fn diagnostics_shift_ir_takahashi() {
                let client = $get_client;
                sparse_direct_ext_suite::check_diagnostics_shift_ir_takahashi::<$float>(&client);
            }

            #[test]
            fn schur_batched_hybrid() {
                let client = $get_client;
                sparse_direct_ext_suite::check_schur_batched_hybrid::<$float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    libresparse::GpuContext::cuda_default().into_client(),
    f64
);

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    libresparse::GpuContext::cuda_default().into_client(),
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
