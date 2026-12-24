//! Integration tests for Block-Sparse Row (`bsr`) and Variable-Block Sparse Row / GPU Schur
//! Complement Elimination (`vbsr`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod bsr_basic_suite {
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
                rel_err(
                    &y_bsr.to_vec(client).unwrap(),
                    &y_csr.to_vec(client).unwrap()
                ) < tol,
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
        let x_true: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 321)))
            .collect();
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

    pub fn check_bsr_spmv_transpose<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_bsr::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod bsr_algebra_suite {
    use cubecl::prelude::*;
    use libresparse::{
        AmgConfig, AmgCycle, AmgPreconditioner, AmgSmootherKind, BsrIc0Preconditioner,
        BsrIlu0Preconditioner, BsrMatrix, BsrSpgemmPlan, BsrTriangularAnalysis, ChebyshevConfig,
        ChebyshevSmoother, CoarseSolverKind, CsrMatrix, DenseMatrix, DeviceVec, Diag, FcgConfig,
        GmresConfig, IdentityPreconditioner, IterativeConfig, L1JacobiSmoother, LibreSparseError,
        MulticolorGsConfig, MulticolorGsSmoother, Preconditioner, Smoother, SweepDirection,
        Transpose, Uplo, bicgstab_solve, bsr_gram, bsr_spgemm, bsr_spmm, bsr_spmv, bsr_sptrsv,
        csr_gram, csr_spgemm, csr_spmv, estimate_spectral_radius, fcg_solve, fgmres_solve,
        gmres_solve, gpu_graph_coloring, nrm2, pcg_solve,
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
        assert_eq!(got.len(), expected.len());
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (g, e) in got.iter().zip(expected.iter()) {
            let diff = g.to_f64_val() - e.to_f64_val();
            num += diff * diff;
            den += e.to_f64_val() * e.to_f64_val();
        }
        num.sqrt() / den.sqrt().max(1e-30)
    }

    /// Build a 2D 5-point anisotropic / variable-coefficient SPD Poisson CSR matrix on an `nx x ny`
    /// grid (Dirichlet boundary conditions).
    fn build_2d_poisson<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        nx: usize,
        ny: usize,
        kx: f64,
        ky: f64,
        diag_shift: f64,
    ) -> CsrMatrix<R, F> {
        let n = nx * ny;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::with_capacity(5 * n);
        let mut vals = Vec::with_capacity(5 * n);
        rp.push(0i32);

        for iy in 0..ny {
            for ix in 0..nx {
                let row = iy * nx + ix;
                let mut entries = Vec::with_capacity(5);
                if iy > 0 {
                    entries.push(((iy - 1) * nx + ix, -ky));
                }
                if ix > 0 {
                    entries.push((iy * nx + (ix - 1), -kx));
                }
                entries.push((row, 2.0 * (kx + ky) + diag_shift));
                if ix + 1 < nx {
                    entries.push((iy * nx + (ix + 1), -kx));
                }
                if iy + 1 < ny {
                    entries.push(((iy + 1) * nx + ix, -ky));
                }
                entries.sort_unstable_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(F::from_f64_lossy(v));
                }
                rp.push(ci.len() as i32);
            }
        }
        CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
    }

    /// Build a 3D 7-point SPD Poisson CSR matrix on an `nx x ny x nz` grid.
    fn build_3d_poisson<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> CsrMatrix<R, F> {
        let n = nx * ny * nz;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::with_capacity(7 * n);
        let mut vals = Vec::with_capacity(7 * n);
        rp.push(0i32);

        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let row = (iz * ny + iy) * nx + ix;
                    let mut entries = Vec::with_capacity(7);
                    if iz > 0 {
                        entries.push((((iz - 1) * ny + iy) * nx + ix, -1.0));
                    }
                    if iy > 0 {
                        entries.push(((iz * ny + (iy - 1)) * nx + ix, -1.0));
                    }
                    if ix > 0 {
                        entries.push(((iz * ny + iy) * nx + (ix - 1), -1.0));
                    }
                    entries.push((row, 6.0));
                    if ix + 1 < nx {
                        entries.push(((iz * ny + iy) * nx + (ix + 1), -1.0));
                    }
                    if iy + 1 < ny {
                        entries.push(((iz * ny + (iy + 1)) * nx + ix, -1.0));
                    }
                    if iz + 1 < nz {
                        entries.push((((iz + 1) * ny + iy) * nx + ix, -1.0));
                    }
                    entries.sort_unstable_by_key(|&(c, _)| c);
                    for (c, v) in entries {
                        ci.push(c as i32);
                        vals.push(F::from_f64_lossy(v));
                    }
                    rp.push(ci.len() as i32);
                }
            }
        }
        CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
    }

    /// Build a coupled multi-DOF 2D block-SPD BSR matrix (e.g., 2D vector PDE / elasticity stencil)
    /// with `nx x ny` nodes and `b x b` blocks per node.
    fn build_block_2d_spd<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        nx: usize,
        ny: usize,
        b: usize,
        scale: f64,
    ) -> BsrMatrix<R, F> {
        let mb = nx * ny;
        let b2 = b * b;
        let mut rp = Vec::with_capacity(mb + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);

        // Off-diagonal symmetric coupling block K_off (negative definite-like).
        let mut k_off = vec![0.0f64; b2];
        for r in 0..b {
            for c in 0..b {
                k_off[r * b + c] = if r == c {
                    -scale
                } else {
                    -0.15 * scale / (b as f64)
                };
            }
        }
        // Diagonal SPD block K_diag = 4.5 * I + cross-DOF coupling (strictly block diagonally dominant).
        let mut k_diag = vec![0.0f64; b2];
        for r in 0..b {
            for c in 0..b {
                k_diag[r * b + c] = if r == c {
                    (4.6 + 0.2 * (r as f64)) * scale
                } else {
                    0.25 * scale / (b as f64)
                };
            }
        }

        for iy in 0..ny {
            for ix in 0..nx {
                let brow = iy * nx + ix;
                let mut nbs = Vec::with_capacity(5);
                if iy > 0 {
                    nbs.push(((iy - 1) * nx + ix, false));
                }
                if ix > 0 {
                    nbs.push((iy * nx + (ix - 1), false));
                }
                nbs.push((brow, true));
                if ix + 1 < nx {
                    nbs.push((iy * nx + (ix + 1), false));
                }
                if iy + 1 < ny {
                    nbs.push(((iy + 1) * nx + ix, false));
                }
                nbs.sort_unstable_by_key(|&(c, _)| c);
                for (c, is_diag) in nbs {
                    ci.push(c as i32);
                    let blk = if is_diag { &k_diag } else { &k_off };
                    for &v in blk {
                        vals.push(F::from_f64_lossy(v));
                    }
                }
                rp.push(ci.len() as i32);
            }
        }

        BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap()
    }

    /// Build a non-symmetric block-structured 2D convection-diffusion BSR matrix.
    fn build_block_2d_nonsym<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        nx: usize,
        ny: usize,
        b: usize,
        conv: f64,
    ) -> BsrMatrix<R, F> {
        let mb = nx * ny;
        let mut rp = Vec::with_capacity(mb + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);

        for iy in 0..ny {
            for ix in 0..nx {
                let brow = iy * nx + ix;
                let mut nbs: Vec<(usize, f64)> = Vec::with_capacity(5);
                if iy > 0 {
                    nbs.push(((iy - 1) * nx + ix, -1.0 - conv));
                }
                if ix > 0 {
                    nbs.push((iy * nx + (ix - 1), -1.0 - 0.5 * conv));
                }
                nbs.push((brow, 4.5 + 1.5 * conv));
                if ix + 1 < nx {
                    nbs.push((iy * nx + (ix + 1), -1.0 + 0.5 * conv));
                }
                if iy + 1 < ny {
                    nbs.push(((iy + 1) * nx + ix, -1.0 + conv));
                }
                nbs.sort_unstable_by_key(|&(c, _)| c);
                for (c, w) in nbs {
                    ci.push(c as i32);
                    for r in 0..b {
                        for col in 0..b {
                            let v = if r == col {
                                w
                            } else if c == brow {
                                if r < col { 0.35 } else { -0.15 }
                            } else if r < col {
                                -0.08
                            } else {
                                0.05
                            };
                            vals.push(F::from_f64_lossy(v));
                        }
                    }
                }
                rp.push(ci.len() as i32);
            }
        }

        BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap()
    }

    fn build_rhs_from_true<R: Runtime, F: TestFloat>(
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
        seed: u64,
    ) -> (Vec<F>, DeviceVec<R, F>) {
        let n = a.nrows();
        let x_true_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(seed + i as u64)))
            .collect();
        let x_true = DeviceVec::from_slice(client, &x_true_host);
        let mut b = DeviceVec::zeros(client, n);
        csr_spmv(client, F::new(1.0), a, &x_true, F::new(0.0), &mut b).unwrap();
        (x_true_host, b)
    }

    // ============================================================================
    // 5. BSR SpMM Tests
    // ============================================================================

    fn check_bsr_spmm<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

        for &b_sz in &[1usize, 3, 4, 6, 10] {
            let a = build_block_2d_nonsym::<R, F>(client, 5, 4, b_sz, 0.25);
            let a_csr = a.to_csr(client).unwrap();
            let m = a.nrows();
            let k = a.ncols();

            for &nrhs in &[1usize, 3, 4, 7] {
                let b_host: Vec<F> = (0..k * nrhs)
                    .map(|i| F::from_f64_lossy(det_val(800 + (b_sz * 100 + i) as u64)))
                    .collect();
                let b_mat = DenseMatrix::from_col_major(client, k, nrhs, &b_host).unwrap();

                // Test NoTrans with beta = 0 overwriting NaN!
                let nan_host = vec![F::from_f64_lossy(f64::NAN); m * nrhs];
                let mut c_bsr = DenseMatrix::from_col_major(client, m, nrhs, &nan_host).unwrap();
                let mut c_csr = DenseMatrix::zeros(client, m, nrhs);

                let alpha = F::from_f64_lossy(1.75);
                bsr_spmm(
                    client,
                    Transpose::NoTrans,
                    alpha,
                    &a,
                    &b_mat,
                    F::new(0.0),
                    &mut c_bsr,
                )
                .unwrap();
                libresparse::csr_spmm(
                    client,
                    Transpose::NoTrans,
                    alpha,
                    &a_csr,
                    &b_mat,
                    F::new(0.0),
                    &mut c_csr,
                )
                .unwrap();

                let got = c_bsr.to_col_major_vec(client).unwrap();
                let exp = c_csr.to_col_major_vec(client).unwrap();
                assert!(
                    rel_err(&got, &exp) < tol,
                    "bsr_spmm NoTrans b={b_sz} nrhs={nrhs} err={}",
                    rel_err(&got, &exp)
                );

                // Test Trans with non-zero beta!
                let beta = F::from_f64_lossy(-0.6);
                bsr_spmm(
                    client,
                    Transpose::Trans,
                    alpha,
                    &a,
                    &b_mat,
                    beta,
                    &mut c_bsr,
                )
                .unwrap();
                libresparse::csr_spmm(
                    client,
                    Transpose::Trans,
                    alpha,
                    &a_csr,
                    &b_mat,
                    beta,
                    &mut c_csr,
                )
                .unwrap();
                let got_t = c_bsr.to_col_major_vec(client).unwrap();
                let exp_t = c_csr.to_col_major_vec(client).unwrap();
                assert!(
                    rel_err(&got_t, &exp_t) < tol,
                    "bsr_spmm Trans b={b_sz} nrhs={nrhs} err={}",
                    rel_err(&got_t, &exp_t)
                );
            }
        }
    }

    // ============================================================================
    // 6. BSR SpTRSV Tests (All 4 Uplo x Diag combinations)
    // ============================================================================

    fn check_bsr_sptrsv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

        for &b_sz in &[1usize, 3, 4, 6] {
            let base = build_block_2d_spd::<R, F>(client, 10, 10, b_sz, 1.0);
            let (rp, ci, vals) = base.to_host(client).unwrap();
            let mb = base.num_block_rows();
            let b2 = b_sz * b_sz;
            let n = base.nrows();

            let x_true_host: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(900 + i as u64)))
                .collect();
            let x_true = DeviceVec::from_slice(client, &x_true_host);

            for &uplo in &[Uplo::Lower, Uplo::Upper] {
                for &diag in &[Diag::NonUnit, Diag::Unit] {
                    // Extract exact triangular BSR matrix matching (uplo, diag).
                    let mut t_rp = Vec::with_capacity(mb + 1);
                    let mut t_ci = Vec::new();
                    let mut t_vals = Vec::new();
                    t_rp.push(0i32);

                    for brow in 0..mb {
                        for blk in rp[brow] as usize..rp[brow + 1] as usize {
                            let bcol = ci[blk] as usize;
                            let keep = match uplo {
                                Uplo::Lower => bcol <= brow,
                                Uplo::Upper => bcol >= brow,
                            };
                            if !keep {
                                continue;
                            }
                            t_ci.push(bcol as i32);
                            let src = &vals[blk * b2..(blk + 1) * b2];
                            let off_scale = if diag == Diag::Unit {
                                F::from_f64_lossy(0.2)
                            } else {
                                F::from_f64_lossy(1.0)
                            };
                            if bcol == brow {
                                for r in 0..b_sz {
                                    for c in 0..b_sz {
                                        let v = if r == c {
                                            if diag == Diag::Unit {
                                                F::from_f64_lossy(1.0)
                                            } else {
                                                src[r * b_sz + c]
                                            }
                                        } else if (uplo == Uplo::Lower && c < r)
                                            || (uplo == Uplo::Upper && c > r)
                                        {
                                            src[r * b_sz + c] * off_scale
                                        } else {
                                            F::new(0.0)
                                        };
                                        t_vals.push(v);
                                    }
                                }
                            } else {
                                for &v in src {
                                    t_vals.push(v * off_scale);
                                }
                            }
                        }
                        t_rp.push(t_ci.len() as i32);
                    }

                    let t_mat =
                        BsrMatrix::from_host(client, mb, mb, b_sz, &t_rp, &t_ci, &t_vals).unwrap();
                    let mut rhs = DeviceVec::zeros(client, n);
                    bsr_spmv(client, F::new(1.0), &t_mat, &x_true, F::new(0.0), &mut rhs).unwrap();

                    let analysis =
                        BsrTriangularAnalysis::analyze_bsr(client, &t_mat, uplo).unwrap();
                    let mut x = DeviceVec::zeros(client, n);
                    bsr_sptrsv(client, &analysis, diag, &t_mat, &rhs, &mut x).unwrap();

                    let err = rel_err(&x.to_vec(client).unwrap(), &x_true_host);
                    assert!(err < tol, "bsr_sptrsv b={b_sz} {uplo:?} {diag:?} err={err}");
                }
            }
        }
    }

    // ============================================================================
    // 7. BSR-IC(0) & BSR-ILU(0) Preconditioner Tests
    // ============================================================================

    fn check_bsr_preconditioners<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-9 } else { 1e-4 };
        let pcg_cfg = IterativeConfig {
            max_iters: 300,
            rtol: tol,
            atol: 0.0,
            check_interval: 2,
        };

        for &b_sz in &[3usize, 4] {
            // --- BSR-IC(0) with PCG ---
            let a_spd = build_block_2d_spd::<R, F>(client, 16, 16, b_sz, 1.0);
            let n = a_spd.nrows();
            let x_true_host: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(1100 + i as u64)))
                .collect();
            let x_true = DeviceVec::from_slice(client, &x_true_host);
            let mut rhs = DeviceVec::zeros(client, n);
            bsr_spmv(client, F::new(1.0), &a_spd, &x_true, F::new(0.0), &mut rhs).unwrap();

            let mut x_id = DeviceVec::zeros(client, n);
            let rep_id = pcg_solve(
                client,
                &a_spd,
                &IdentityPreconditioner,
                &rhs,
                &mut x_id,
                &pcg_cfg,
            )
            .unwrap();

            let mut bsr_ic0 = BsrIc0Preconditioner::from_bsr(client, &a_spd).unwrap();
            let mut x_ic0 = DeviceVec::zeros(client, n);
            let rep_ic0 = pcg_solve(client, &a_spd, &bsr_ic0, &rhs, &mut x_ic0, &pcg_cfg).unwrap();
            assert!(rep_ic0.converged, "BSR-IC(0) PCG b={b_sz} failed");
            assert!(
                rep_ic0.iterations * 2 < rep_id.iterations,
                "BSR-IC(0) ({}) should dramatically beat unpreconditioned ({})",
                rep_ic0.iterations,
                rep_id.iterations
            );
            assert!(rel_err(&x_ic0.to_vec(client).unwrap(), &x_true_host) < tol * 50.0);

            // Refactorize with scaled SPD matrix.
            let a_spd2 = build_block_2d_spd::<R, F>(client, 16, 16, b_sz, 2.5);
            let mut rhs2 = DeviceVec::zeros(client, n);
            bsr_spmv(
                client,
                F::new(1.0),
                &a_spd2,
                &x_true,
                F::new(0.0),
                &mut rhs2,
            )
            .unwrap();
            bsr_ic0.refactorize(client, &a_spd2).unwrap();
            let mut x_ic0_2 = DeviceVec::zeros(client, n);
            let rep_ic0_2 =
                pcg_solve(client, &a_spd2, &bsr_ic0, &rhs2, &mut x_ic0_2, &pcg_cfg).unwrap();
            assert!(rep_ic0_2.converged);
            assert!(rel_err(&x_ic0_2.to_vec(client).unwrap(), &x_true_host) < tol * 50.0);

            // --- BSR-ILU(0) with GMRES and BiCGSTAB ---
            let a_ns = build_block_2d_nonsym::<R, F>(client, 14, 14, b_sz, 0.35);
            let n_ns = a_ns.nrows();
            let xns_true_host: Vec<F> = (0..n_ns)
                .map(|i| F::from_f64_lossy(det_val(1200 + i as u64)))
                .collect();
            let xns_true = DeviceVec::from_slice(client, &xns_true_host);
            let mut rhs_ns = DeviceVec::zeros(client, n_ns);
            bsr_spmv(
                client,
                F::new(1.0),
                &a_ns,
                &xns_true,
                F::new(0.0),
                &mut rhs_ns,
            )
            .unwrap();

            let mut bsr_ilu0 = BsrIlu0Preconditioner::from_bsr(client, &a_ns).unwrap();
            let mut x_gmres = DeviceVec::zeros(client, n_ns);
            let rep_g = gmres_solve(
                client,
                &a_ns,
                &bsr_ilu0,
                &rhs_ns,
                &mut x_gmres,
                &GmresConfig {
                    restart: 30,
                    max_iters: 150,
                    rtol: tol,
                    atol: 0.0,
                    reorthogonalize: true,
                },
            )
            .unwrap();
            assert!(rep_g.converged, "BSR-ILU(0) GMRES b={b_sz} failed");
            assert!(rel_err(&x_gmres.to_vec(client).unwrap(), &xns_true_host) < tol * 50.0);

            let mut x_bicg = DeviceVec::zeros(client, n_ns);
            let rep_b =
                bicgstab_solve(client, &a_ns, &bsr_ilu0, &rhs_ns, &mut x_bicg, &pcg_cfg).unwrap();
            assert!(rep_b.converged, "BSR-ILU(0) BiCGSTAB b={b_sz} failed");
            assert!(rel_err(&x_bicg.to_vec(client).unwrap(), &xns_true_host) < tol * 50.0);

            // Refactorize BSR-ILU(0).
            let a_ns2 = build_block_2d_nonsym::<R, F>(client, 14, 14, b_sz, 0.55);
            let mut rhs_ns2 = DeviceVec::zeros(client, n_ns);
            bsr_spmv(
                client,
                F::new(1.0),
                &a_ns2,
                &xns_true,
                F::new(0.0),
                &mut rhs_ns2,
            )
            .unwrap();
            bsr_ilu0.refactorize(client, &a_ns2).unwrap();
            let mut x_g2 = DeviceVec::zeros(client, n_ns);
            let rep_g2 = gmres_solve(
                client,
                &a_ns2,
                &bsr_ilu0,
                &rhs_ns2,
                &mut x_g2,
                &GmresConfig {
                    restart: 30,
                    max_iters: 150,
                    rtol: tol,
                    atol: 0.0,
                    reorthogonalize: true,
                },
            )
            .unwrap();
            assert!(rep_g2.converged);
            assert!(rel_err(&x_g2.to_vec(client).unwrap(), &xns_true_host) < tol * 50.0);
        }

        // Non-SPD check for BsrIc0Preconditioner
        let neg_diag = BsrMatrix::<R, F>::from_host(
            client,
            1,
            1,
            2,
            &[0, 1],
            &[0],
            &[
                F::from_f64_lossy(-2.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(2.0),
            ],
        )
        .unwrap();
        assert!(matches!(
            BsrIc0Preconditioner::from_bsr(client, &neg_diag),
            Err(LibreSparseError::NotPositiveDefinite { .. })
        ));
    }

    // ============================================================================
    // 8. BSR SpGEMM & Gram Tests (Sorted, Unsorted, Plan Reuse)
    // ============================================================================

    fn check_bsr_spgemm_and_gram<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

        for &b_sz in &[2usize, 3, 4, 6] {
            let a = build_block_2d_nonsym::<R, F>(client, 5, 4, b_sz, 0.2);
            let b = build_block_2d_spd::<R, F>(client, 5, 4, b_sz, 1.3);

            let plan = BsrSpgemmPlan::analyze(client, &a, &b).unwrap();
            let mut c_bsr = plan.compute(client, &a, &b).unwrap();

            let a_csr = a.to_csr(client).unwrap();
            let b_csr = b.to_csr(client).unwrap();
            let c_csr_ref = csr_spgemm(client, &a_csr, &b_csr).unwrap();
            let c_from_bsr = c_bsr.to_csr(client).unwrap();

            // Compare via SpMV on deterministic probe vector to verify mathematical equality regardless
            // of explicit stored zeros inside dense blocks.
            let probe: Vec<F> = (0..b.ncols())
                .map(|i| F::from_f64_lossy(det_val(1400 + i as u64)))
                .collect();
            let x = DeviceVec::from_slice(client, &probe);
            let mut y_bsr = DeviceVec::zeros(client, a.nrows());
            let mut y_csr = DeviceVec::zeros(client, a.nrows());
            let mut y_from = DeviceVec::zeros(client, a.nrows());
            bsr_spmv(client, F::new(1.0), &c_bsr, &x, F::new(0.0), &mut y_bsr).unwrap();
            csr_spmv(client, F::new(1.0), &c_csr_ref, &x, F::new(0.0), &mut y_csr).unwrap();
            csr_spmv(
                client,
                F::new(1.0),
                &c_from_bsr,
                &x,
                F::new(0.0),
                &mut y_from,
            )
            .unwrap();
            assert!(
                rel_err(
                    &y_bsr.to_vec(client).unwrap(),
                    &y_csr.to_vec(client).unwrap()
                ) < tol,
                "bsr_spgemm b={b_sz} mismatch"
            );
            assert!(
                rel_err(
                    &y_from.to_vec(client).unwrap(),
                    &y_csr.to_vec(client).unwrap()
                ) < tol
            );

            // Test zero-allocation update_values with modified B.
            let b2 = build_block_2d_spd::<R, F>(client, 5, 4, b_sz, 2.7);
            plan.update_values(client, &a, &b2, &mut c_bsr).unwrap();
            let b2_csr = b2.to_csr(client).unwrap();
            let c2_ref = csr_spgemm(client, &a_csr, &b2_csr).unwrap();
            bsr_spmv(client, F::new(1.0), &c_bsr, &x, F::new(0.0), &mut y_bsr).unwrap();
            csr_spmv(client, F::new(1.0), &c2_ref, &x, F::new(0.0), &mut y_csr).unwrap();
            assert!(
                rel_err(
                    &y_bsr.to_vec(client).unwrap(),
                    &y_csr.to_vec(client).unwrap()
                ) < tol,
                "BsrSpgemmPlan::update_values b={b_sz} mismatch"
            );

            // Test bsr_gram (A^T A).
            let g_bsr = bsr_gram(client, &a).unwrap();
            let g_csr = csr_gram(client, &a_csr).unwrap();
            bsr_spmv(client, F::new(1.0), &g_bsr, &x, F::new(0.0), &mut y_bsr).unwrap();
            csr_spmv(client, F::new(1.0), &g_csr, &x, F::new(0.0), &mut y_csr).unwrap();
            assert!(
                rel_err(
                    &y_bsr.to_vec(client).unwrap(),
                    &y_csr.to_vec(client).unwrap()
                ) < tol,
                "bsr_gram b={b_sz} mismatch"
            );
        }

        // Test rectangular BSR SpGEMM with unsorted col_ind in B!
        let b_sz = 3;
        let b2 = b_sz * b_sz;
        let a_vals: Vec<F> = (0..3 * b2)
            .map(|i| F::from_f64_lossy(det_val(1500 + i as u64)))
            .collect();
        let a_rect =
            BsrMatrix::from_host(client, 2, 3, b_sz, &[0, 2, 3], &[0, 2, 1], &a_vals).unwrap();
        // Unsorted col_ind in row 0 of B: [2, 0]
        let b_vals: Vec<F> = (0..4 * b2)
            .map(|i| F::from_f64_lossy(det_val(1600 + i as u64)))
            .collect();
        let b_unsorted =
            BsrMatrix::from_host(client, 3, 4, b_sz, &[0, 2, 3, 4], &[2, 0, 3, 1], &b_vals)
                .unwrap();
        let c_rect = bsr_spgemm(client, &a_rect, &b_unsorted).unwrap();
        assert_eq!(c_rect.num_block_rows(), 2);
        assert_eq!(c_rect.num_block_cols(), 4);

        let c_ref = csr_spgemm(
            client,
            &a_rect.to_csr(client).unwrap(),
            &b_unsorted.to_csr(client).unwrap(),
        )
        .unwrap();
        let x = DeviceVec::from_slice(
            client,
            &(0..12)
                .map(|i| F::from_f64_lossy(det_val(1700 + i as u64)))
                .collect::<Vec<_>>(),
        );
        let mut y1 = DeviceVec::zeros(client, 6);
        let mut y2 = DeviceVec::zeros(client, 6);
        bsr_spmv(client, F::new(1.0), &c_rect, &x, F::new(0.0), &mut y1).unwrap();
        csr_spmv(client, F::new(1.0), &c_ref, &x, F::new(0.0), &mut y2).unwrap();
        assert!(rel_err(&y1.to_vec(client).unwrap(), &y2.to_vec(client).unwrap()) < tol);
    }

    pub fn check_spmm<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_bsr_spmm::<R, F>(client);
    }
    pub fn check_sptrsv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_bsr_sptrsv::<R, F>(client);
    }
    pub fn check_precond<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_bsr_preconditioners::<R, F>(client);
    }
    pub fn check_spgemm_gram<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_bsr_spgemm_and_gram::<R, F>(client);
    }
}

#[allow(dead_code, unused_imports)]
mod vbsr_schur_suite {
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
    // 1. VBSR & GPU Schur Complement Elimination Tests
    // ============================================================================

    fn test_vbsr_spmv_and_schur<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

        // 1A. Heterogeneous rectangular VBSR SpMV (NoTrans & Trans) + update_values.
        let rb = [2usize, 5, 3, 6];
        let cb = [3usize, 4, 2, 5];
        let block_row_ptr = [0i32, 2, 4, 6, 8];
        let block_col_ind = [0i32, 2, 1, 3, 0, 3, 1, 2];

        let nrows: usize = rb.iter().sum();
        let ncols: usize = cb.iter().sum();
        let mut vals = Vec::new();
        let mut dense_ref = vec![0.0f64; nrows * ncols]; // row-major reference
        let mut r_off = 0usize;
        let mut seed = 100u64;
        for bi in 0..rb.len() {
            let rs = rb[bi];
            for &bj_i32 in
                &block_col_ind[block_row_ptr[bi] as usize..block_row_ptr[bi + 1] as usize]
            {
                let bj = bj_i32 as usize;
                let cs = cb[bj];
                let c_off: usize = cb[..bj].iter().sum();
                for lr in 0..rs {
                    for lc in 0..cs {
                        seed += 1;
                        let v = det_val(seed);
                        vals.push(F::from_f64_lossy(v));
                        dense_ref[(r_off + lr) * ncols + (c_off + lc)] = v;
                    }
                }
            }
            r_off += rs;
        }

        let mut vbsr =
            VbsrMatrix::<R, F>::from_host(client, &rb, &cb, &block_row_ptr, &block_col_ind, &vals)
                .expect("VbsrMatrix::from_host");

        let x_host: Vec<F> = (0..ncols)
            .map(|i| F::from_f64_lossy(det_val(500 + i as u64)))
            .collect();
        let y0_host: Vec<F> = (0..nrows)
            .map(|i| F::from_f64_lossy(det_val(700 + i as u64)))
            .collect();
        let x_dev = DeviceVec::from_slice(client, &x_host);
        let mut y_dev = DeviceVec::from_slice(client, &y0_host);

        vbsr_spmv(
            client,
            F::from_f64_lossy(1.5),
            &vbsr,
            &x_dev,
            F::from_f64_lossy(-0.5),
            &mut y_dev,
        )
        .expect("vbsr_spmv");
        let y_got = y_dev.to_vec(client).unwrap();
        let y_exp: Vec<F> = (0..nrows)
            .map(|r| {
                let mut s = 0.0;
                for c in 0..ncols {
                    s += dense_ref[r * ncols + c] * x_host[c].to_f64_val();
                }
                F::from_f64_lossy(1.5 * s - 0.5 * y0_host[r].to_f64_val())
            })
            .collect();
        assert!(
            rel_err(&y_got, &y_exp) < tol,
            "vbsr_spmv NoTrans err = {:e}",
            rel_err(&y_got, &y_exp)
        );

        // Trans SpMV: z = 2.0 * A^T * y0
        let y0_dev = DeviceVec::from_slice(client, &y0_host);
        let mut z_dev = DeviceVec::zeros(client, ncols);
        vbsr_spmv_op(
            client,
            Transpose::Trans,
            F::from_f64_lossy(2.0),
            &vbsr,
            &y0_dev,
            F::new(0.0),
            &mut z_dev,
        )
        .expect("vbsr_spmv_op Trans");
        let z_got = z_dev.to_vec(client).unwrap();
        let z_exp: Vec<F> = (0..ncols)
            .map(|c| {
                let mut s = 0.0;
                for r in 0..nrows {
                    s += dense_ref[r * ncols + c] * y0_host[r].to_f64_val();
                }
                F::from_f64_lossy(2.0 * s)
            })
            .collect();
        assert!(
            rel_err(&z_got, &z_exp) < tol,
            "vbsr_spmv Trans err = {:e}",
            rel_err(&z_got, &z_exp)
        );

        // Scale values in-place via update_values and verify Trans reflects new values immediately.
        let vals2: Vec<F> = vals
            .iter()
            .map(|&v| F::from_f64_lossy(v.to_f64_val() * 0.5))
            .collect();
        vbsr.update_values(client, &vals2).unwrap();
        vbsr_spmv_op(
            client,
            Transpose::Trans,
            F::from_f64_lossy(2.0),
            &vbsr,
            &y0_dev,
            F::new(0.0),
            &mut z_dev,
        )
        .unwrap();
        let z_got2 = z_dev.to_vec(client).unwrap();
        let z_exp2: Vec<F> = z_exp
            .iter()
            .map(|&v| F::from_f64_lossy(v.to_f64_val() * 0.5))
            .collect();
        assert!(
            rel_err(&z_got2, &z_exp2) < tol,
            "vbsr update_values Trans err = {:e}",
            rel_err(&z_got2, &z_exp2)
        );

        // 1B. Full 2x2 Block Bundle-Adjustment Schur Complement (DENSE_SCHUR, SPARSE_SCHUR, ITERATIVE_SCHUR).
        let b_sizes = [6usize, 9, 6, 9, 6, 9]; // 6 heterogeneous cameras -> n_b = 45
        let c_sizes = [3usize, 3, 4, 3, 3, 4, 3, 3, 4, 3, 3, 4]; // 12 heterogeneous landmarks -> n_c = 40
        let n_b: usize = b_sizes.iter().sum();
        let n_c: usize = c_sizes.iter().sum();
        let n_tot = n_b + n_c;

        // Sparse visibility graph E (each camera observes 6–8 landmarks).
        let mut e_rp = vec![0i32];
        let mut e_ci = Vec::new();
        let mut e_vals = Vec::new();
        let mut e_dense = vec![0.0f64; n_b * n_c]; // row-major n_b x n_c
        let mut seed_e = 9001u64;
        for bi in 0..b_sizes.len() {
            let r0: usize = b_sizes[..bi].iter().sum();
            let rb_sz = b_sizes[bi];
            for bj in 0..c_sizes.len() {
                if (bi + bj) % 2 == 0 || (bi * 3 + bj) % 5 == 0 {
                    e_ci.push(bj as i32);
                    let c0: usize = c_sizes[..bj].iter().sum();
                    let cb_sz = c_sizes[bj];
                    for lr in 0..rb_sz {
                        for lc in 0..cb_sz {
                            seed_e += 1;
                            let v = 0.25 * det_val(seed_e);
                            e_vals.push(F::from_f64_lossy(v));
                            e_dense[(r0 + lr) * n_c + (c0 + lc)] = v;
                        }
                    }
                }
            }
            e_rp.push(e_ci.len() as i32);
        }
        let e_vbsr =
            VbsrMatrix::<R, F>::from_host(client, &b_sizes, &c_sizes, &e_rp, &e_ci, &e_vals)
                .unwrap();

        // Build SPD block-diagonal C (strongly diagonally dominant so full joint system is well-conditioned SPD).
        let mut c_flat = Vec::new();
        let mut c_dense = vec![0.0f64; n_c * n_c];
        for (k, &dim) in c_sizes.iter().enumerate() {
            let c0: usize = c_sizes[..k].iter().sum();
            let mut blk = vec![0.0f64; dim * dim];
            for i in 0..dim {
                for j in 0..=i {
                    let v = if i == j {
                        8.0 + 0.5 * (k as f64 % 3.0)
                    } else {
                        0.3 * det_val(2000 + (k * 37 + i * 7 + j) as u64)
                    };
                    blk[i * dim + j] = v;
                    blk[j * dim + i] = v;
                    c_dense[(c0 + i) * n_c + (c0 + j)] = v;
                    c_dense[(c0 + j) * n_c + (c0 + i)] = v;
                }
            }
            for &v in &blk {
                c_flat.push(F::from_f64_lossy(v));
            }
        }
        let c_dev = DeviceVec::from_slice(client, &c_flat);

        // Build SPD block-diagonal B (stored as both DenseMatrix and CsrMatrix).
        let mut b_col_major = vec![0.0f64; n_b * n_b];
        let mut b_rp = vec![0i32];
        let mut b_ci = Vec::new();
        let mut b_csr_vals = Vec::new();
        for (bi, &dim) in b_sizes.iter().enumerate() {
            let r0: usize = b_sizes[..bi].iter().sum();
            let mut blk = vec![0.0f64; dim * dim];
            for i in 0..dim {
                for j in 0..=i {
                    let v = if i == j {
                        12.0 + 0.2 * (bi as f64)
                    } else {
                        0.2 * det_val(4000 + (bi * 97 + i * 11 + j) as u64)
                    };
                    blk[i * dim + j] = v;
                    blk[j * dim + i] = v;
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    let v = blk[i * dim + j];
                    b_col_major[(r0 + i) + (r0 + j) * n_b] = v;
                    b_ci.push((r0 + j) as i32);
                    b_csr_vals.push(F::from_f64_lossy(v));
                }
                b_rp.push(b_ci.len() as i32);
            }
        }
        let b_dense_f: Vec<F> = b_col_major.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let b_dense = DenseMatrix::from_col_major(client, n_b, n_b, &b_dense_f).unwrap();
        let b_csr = CsrMatrix::from_host(client, n_b, n_b, &b_rp, &b_ci, &b_csr_vals).unwrap();

        // Assemble full joint matrix H = [[B, E], [E^T, C]] to compute ground truth via dense Cholesky.
        let mut h_col = vec![F::new(0.0); n_tot * n_tot];
        for c in 0..n_b {
            for r in 0..n_b {
                h_col[r + c * n_tot] = F::from_f64_lossy(b_col_major[r + c * n_b]);
            }
        }
        for r in 0..n_b {
            for c in 0..n_c {
                let v = F::from_f64_lossy(e_dense[r * n_c + c]);
                h_col[r + (n_b + c) * n_tot] = v;
                h_col[(n_b + c) + r * n_tot] = v;
            }
        }
        for r in 0..n_c {
            for c in 0..n_c {
                h_col[(n_b + r) + (n_b + c) * n_tot] = F::from_f64_lossy(c_dense[r * n_c + c]);
            }
        }

        let g_b_host: Vec<F> = (0..n_b)
            .map(|i| F::from_f64_lossy(det_val(6000 + i as u64)))
            .collect();
        let g_c_host: Vec<F> = (0..n_c)
            .map(|i| F::from_f64_lossy(det_val(7000 + i as u64)))
            .collect();
        let mut g_full = Vec::with_capacity(n_tot);
        g_full.extend_from_slice(&g_b_host);
        g_full.extend_from_slice(&g_c_host);

        let mut h_mat = DenseMatrix::from_col_major(client, n_tot, n_tot, &h_col).unwrap();
        potrf(client, &mut h_mat).expect("joint H SPD potrf");
        let mut x_ref_dev = DeviceVec::from_slice(client, &g_full);
        potrs_vec(client, &h_mat, &mut x_ref_dev).unwrap();
        let x_ref = x_ref_dev.to_vec(client).unwrap();
        let dx_b_ref = &x_ref[..n_b];
        let dx_c_ref = &x_ref[n_b..];

        let g_b_dev = DeviceVec::from_slice(client, &g_b_host);
        let g_c_dev = DeviceVec::from_slice(client, &g_c_host);
        let mut g_s_dev = DeviceVec::zeros(client, n_b);

        let mut elim = BlockSchurEliminator::analyze(client, &e_vbsr).expect("Schur analyze");
        elim.factorize_c(client, &c_dev, &e_vbsr)
            .expect("factorize_c");
        elim.eliminate_rhs(client, &e_vbsr, &g_b_dev, &g_c_dev, &mut g_s_dev)
            .expect("eliminate_rhs");

        // Mode 1: DENSE_SCHUR
        let mut s_dense = DenseMatrix::zeros(client, n_b, n_b);
        elim.eliminate_dense(client, Some(&b_dense), &mut s_dense)
            .expect("eliminate_dense");
        potrf(client, &mut s_dense).expect("dense Schur potrf");
        let mut dx_b_dense = g_s_dev.clone_device(client);
        potrs_vec(client, &s_dense, &mut dx_b_dense).unwrap();
        let mut dx_c_dense = DeviceVec::zeros(client, n_c);
        elim.back_substitute(client, &e_vbsr, &dx_b_dense, &mut dx_c_dense)
            .expect("back_substitute dense");
        let got_b = dx_b_dense.to_vec(client).unwrap();
        let got_c = dx_c_dense.to_vec(client).unwrap();
        assert!(
            rel_err(&got_b, dx_b_ref) < tol,
            "DENSE_SCHUR dx_b err = {:e}",
            rel_err(&got_b, dx_b_ref)
        );
        assert!(
            rel_err(&got_c, dx_c_ref) < tol,
            "DENSE_SCHUR dx_c err = {:e}",
            rel_err(&got_c, dx_c_ref)
        );

        // Mode 2: SPARSE_SCHUR
        let csr_plan = elim
            .build_csr_plan(client, Some((&b_rp, &b_ci)))
            .expect("build_csr_plan");
        let mut s_csr = csr_plan
            .allocate_schur_csr::<F>(client)
            .expect("allocate_schur_csr");
        elim.eliminate_csr(client, &csr_plan, Some(&b_csr), &mut s_csr)
            .expect("eliminate_csr");
        let mut chol = SparseCholesky::analyze_csr(client, &s_csr, Ordering::Amd)
            .expect("SparseCholesky analyze");
        chol.factorize(client, &s_csr)
            .expect("SparseCholesky factorize");
        let mut dx_b_sparse = DeviceVec::zeros(client, n_b);
        chol.solve(client, &g_s_dev, &mut dx_b_sparse)
            .expect("SparseCholesky solve");
        let mut dx_c_sparse = DeviceVec::zeros(client, n_c);
        elim.back_substitute(client, &e_vbsr, &dx_b_sparse, &mut dx_c_sparse)
            .unwrap();
        let got_bs = dx_b_sparse.to_vec(client).unwrap();
        let got_cs = dx_c_sparse.to_vec(client).unwrap();
        assert!(
            rel_err(&got_bs, dx_b_ref) < tol,
            "SPARSE_SCHUR dx_b err = {:e}",
            rel_err(&got_bs, dx_b_ref)
        );
        assert!(
            rel_err(&got_cs, dx_c_ref) < tol,
            "SPARSE_SCHUR dx_c err = {:e}",
            rel_err(&got_cs, dx_c_ref)
        );

        // Mode 3: ITERATIVE_SCHUR (matrix-free SchurLinearOperator -> PCG)
        let mut dx_b_iter = DeviceVec::zeros(client, n_b);
        {
            let schur_op = elim.as_linear_operator(client, &b_csr, &e_vbsr);
            let cfg = IterativeConfig {
                max_iters: 200,
                rtol: if F::is_f64() { 1e-12 } else { 1e-5 },
                atol: 0.0,
                check_interval: 1,
            };
            let rep = pcg_solve(
                client,
                &schur_op,
                &IdentityPreconditioner,
                &g_s_dev,
                &mut dx_b_iter,
                &cfg,
            )
            .expect("ITERATIVE_SCHUR pcg_solve");
            assert!(
                rep.converged,
                "ITERATIVE_SCHUR PCG did not converge: {rep:?}"
            );
        }
        let mut dx_c_iter = DeviceVec::zeros(client, n_c);
        elim.back_substitute(client, &e_vbsr, &dx_b_iter, &mut dx_c_iter)
            .unwrap();
        let got_bi = dx_b_iter.to_vec(client).unwrap();
        let got_ci = dx_c_iter.to_vec(client).unwrap();
        let iter_tol = if F::is_f64() { 1e-10 } else { 1e-3 };
        assert!(
            rel_err(&got_bi, dx_b_ref) < iter_tol,
            "ITERATIVE_SCHUR dx_b err = {:e}",
            rel_err(&got_bi, dx_b_ref)
        );
        assert!(
            rel_err(&got_ci, dx_c_ref) < iter_tol,
            "ITERATIVE_SCHUR dx_c err = {:e}",
            rel_err(&got_ci, dx_c_ref)
        );

        // Non-SPD C block detection: corrupt block 3 diagonal to negative.
        let mut c_bad = c_flat.clone();
        let bad_off: usize = c_sizes[..3].iter().map(|&d| d * d).sum();
        c_bad[bad_off] = F::from_f64_lossy(-5.0);
        let c_bad_dev = DeviceVec::from_slice(client, &c_bad);
        let err = elim.factorize_c(client, &c_bad_dev, &e_vbsr);
        assert!(
            matches!(err, Err(LibreSparseError::NotPositiveDefinite { pivot: 4 })),
            "expected NotPositiveDefinite at block 4, got {err:?}"
        );
    }

    pub fn check_vbsr_and_schur<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        test_vbsr_spmv_and_schur::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn bsr_spmv_and_transpose() {
                let client = $get_client;
                bsr_basic_suite::check_bsr_spmv_transpose::<$runtime, $float>(&client);
            }

            #[test]
            fn bsr_spmm() {
                let client = $get_client;
                bsr_algebra_suite::check_spmm::<$runtime, $float>(&client);
            }

            #[test]
            fn bsr_sptrsv() {
                let client = $get_client;
                bsr_algebra_suite::check_sptrsv::<$runtime, $float>(&client);
            }

            #[test]
            fn bsr_ic0_ilu0() {
                let client = $get_client;
                bsr_algebra_suite::check_precond::<$runtime, $float>(&client);
            }

            #[test]
            fn bsr_spgemm_and_gram() {
                let client = $get_client;
                bsr_algebra_suite::check_spgemm_gram::<$runtime, $float>(&client);
            }

            #[test]
            fn vbsr_and_block_schur() {
                let client = $get_client;
                vbsr_schur_suite::check_vbsr_and_schur::<$runtime, $float>(&client);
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
