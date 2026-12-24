//! Integration tests for specialized GPU sparse matrix formats (`sparse_formats`:
//! `SellCsMatrix` / `SELL-C-σ` and `BlockedEllMatrix`).
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

#[allow(dead_code, unused_imports)]
mod suite {
    use cubecl::prelude::*;
    use libresparse::{
        AdditiveSchwarzPreconditioner, BlockedEllMatrix, BsrMatrix, CoarseSpaceKind, CsrMatrix,
        DenseMatrix, DeviceVec, GmresConfig, IterativeConfig, LocalSolverKind, SchwarzConfig,
        SchwarzVariant, SellCsConfig, SellCsMatrix, Transpose, blocked_ell_spmm, blocked_ell_spmv,
        blocked_ell_spmv_op, blocked_ell_to_csr, bsr_to_blocked_ell, csr_spmm, csr_spmv,
        csr_spmv_op, csr_to_blocked_ell, csr_to_sellcs, csr_to_sellcs_with_config, gmres_solve,
        k_way_partition_csr, pcg_solve, sellcs_spmm, sellcs_spmv, sellcs_spmv_op, sellcs_to_csr,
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

    #[cfg(feature = "wgpu")]
    fn shared_wgpu_client() -> ComputeClient<cubecl::wgpu::WgpuRuntime> {
        use std::sync::OnceLock;
        static CLIENT: OnceLock<ComputeClient<cubecl::wgpu::WgpuRuntime>> = OnceLock::new();
        CLIENT
            .get_or_init(|| cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::default()))
            .clone()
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
            let d = g - e;
            num += d * d;
            den += e * e;
        }
        if den == 0.0 {
            num.sqrt()
        } else {
            (num / den).sqrt()
        }
    }

    /// 2D 5-point SPD Dirichlet Laplacian on `nx × ny` grid.
    fn poisson_2d_csr<F: TestFloat>(nx: usize, ny: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for iy in 0..ny {
            for ix in 0..nx {
                let row = iy * nx + ix;
                if iy > 0 {
                    ci.push((row - nx) as i32);
                    vals.push(F::from_f64(-1.0));
                }
                if ix > 0 {
                    ci.push((row - 1) as i32);
                    vals.push(F::from_f64(-1.0));
                }
                ci.push(row as i32);
                vals.push(F::from_f64(4.0));
                if ix + 1 < nx {
                    ci.push((row + 1) as i32);
                    vals.push(F::from_f64(-1.0));
                }
                if iy + 1 < ny {
                    ci.push((row + nx) as i32);
                    vals.push(F::from_f64(-1.0));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    /// 2D high-contrast variable-coefficient elliptic PDE (`-div(kappa(x,y) grad u) = f`)
    /// with horizontal high-conductivity channels (`kappa = contrast`) crossing subdomain boundaries.
    fn high_contrast_2d_csr<F: TestFloat>(
        nx: usize,
        ny: usize,
        contrast: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let kappa = |ix: usize, iy: usize| -> f64 {
            // Two horizontal high-conductivity channels spanning the full domain width.
            if (iy >= ny / 4 && iy < ny / 4 + 2) || (iy >= 3 * ny / 4 && iy < 3 * ny / 4 + 2) {
                let _ = ix;
                contrast
            } else {
                1.0
            }
        };
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for iy in 0..ny {
            for ix in 0..nx {
                let row = iy * nx + ix;
                let k0 = kappa(ix, iy);
                let mut diag = 0.0;
                let mut entries = Vec::with_capacity(5);
                if iy > 0 {
                    let w = 0.5 * (k0 + kappa(ix, iy - 1));
                    entries.push((row - nx, -w));
                    diag += w;
                } else {
                    diag += k0; // Dirichlet boundary
                }
                if ix > 0 {
                    let w = 0.5 * (k0 + kappa(ix - 1, iy));
                    entries.push((row - 1, -w));
                    diag += w;
                } else {
                    diag += k0;
                }
                if ix + 1 < nx {
                    let w = 0.5 * (k0 + kappa(ix + 1, iy));
                    entries.push((row + 1, -w));
                    diag += w;
                } else {
                    diag += k0;
                }
                if iy + 1 < ny {
                    let w = 0.5 * (k0 + kappa(ix, iy + 1));
                    entries.push((row + nx, -w));
                    diag += w;
                } else {
                    diag += k0;
                }
                entries.push((row, diag));
                entries.sort_unstable_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(F::from_f64(v));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    /// 2D non-symmetric upwind convection-diffusion PDE (`-Δu + c_x u_x + c_y u_y = f`).
    fn convection_diffusion_2d_csr<F: TestFloat>(
        nx: usize,
        ny: usize,
        cx: f64,
        cy: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for iy in 0..ny {
            for ix in 0..nx {
                let row = iy * nx + ix;
                if iy > 0 {
                    ci.push((row - nx) as i32);
                    vals.push(F::from_f64(-1.0 - cy));
                }
                if ix > 0 {
                    ci.push((row - 1) as i32);
                    vals.push(F::from_f64(-1.0 - cx));
                }
                ci.push(row as i32);
                vals.push(F::from_f64(4.0 + cx + cy));
                if ix + 1 < nx {
                    ci.push((row + 1) as i32);
                    vals.push(F::from_f64(-1.0));
                }
                if iy + 1 < ny {
                    ci.push((row + nx) as i32);
                    vals.push(F::from_f64(-1.0));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    /// Skewed power-law rectangular CSR matrix (mix of short rows of degree 2 and long hub rows of degree 40).
    fn skewed_powerlaw_csr<F: TestFloat>(
        nrows: usize,
        ncols: usize,
        seed: u64,
    ) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let mut st = seed;
        let mut rp = Vec::with_capacity(nrows + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for r in 0..nrows {
            let deg = if r % 29 == 0 {
                40.min(ncols)
            } else if r % 7 == 0 {
                12.min(ncols)
            } else {
                2.min(ncols)
            };
            let mut cols = Vec::with_capacity(deg);
            for j in 0..deg {
                let c = (r * 13 + j * 7 + (r % 5)) % ncols;
                if !cols.contains(&c) {
                    cols.push(c);
                }
            }
            cols.sort_unstable();
            for c in cols {
                ci.push(c as i32);
                let mut v = lcg(&mut st);
                if v.abs() < 0.1 {
                    v = 0.5;
                }
                vals.push(F::from_f64(v));
            }
            rp.push(ci.len() as i32);
        }
        (rp, ci, vals)
    }

    /// Build a random block-sparse CSR matrix with `num_block_rows × num_block_cols` blocks of size `b`,
    /// trimmed to exact logical dimensions `(nrows, ncols)`.
    fn block_sparse_csr<F: TestFloat>(
        nrows: usize,
        ncols: usize,
        b: usize,
        blocks_per_row: usize,
        seed: u64,
    ) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let mut st = seed;
        let mbr = nrows.div_ceil(b);
        let mbc = ncols.div_ceil(b);
        let mut row_bcols: Vec<Vec<usize>> = Vec::with_capacity(mbr);
        for br in 0..mbr {
            let mut bcs = Vec::new();
            for k in 0..blocks_per_row.min(mbc) {
                let bc = (br * 3 + k * 5 + 1) % mbc;
                if !bcs.contains(&bc) {
                    bcs.push(bc);
                }
            }
            bcs.sort_unstable();
            row_bcols.push(bcs);
        }

        let mut rp = Vec::with_capacity(nrows + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for r in 0..nrows {
            let br = r / b;
            for &bc in &row_bcols[br] {
                let c_start = bc * b;
                let c_end = (c_start + b).min(ncols);
                for c in c_start..c_end {
                    let mut v = lcg(&mut st);
                    if v.abs() < 0.05 {
                        v = 0.25;
                    }
                    ci.push(c as i32);
                    vals.push(F::from_f64(v));
                }
            }
            rp.push(ci.len() as i32);
        }
        (rp, ci, vals)
    }

    fn check_pillar1_sellcs<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

        // 1. Skewed power-law rectangular matrix: verify sigma sorting improves fill ratio and
        //    SpMV (NoTrans/Trans) + SpMM + round-trip to_csr match CSR exactly.
        let nrows = 260;
        let ncols = 211;
        let (rp, ci, vals) = skewed_powerlaw_csr::<F>(nrows, ncols, 0x5E11_C501);
        let a_csr = CsrMatrix::from_host(client, nrows, ncols, &rp, &ci, &vals).unwrap();

        let sell_unsorted = csr_to_sellcs_with_config(
            client,
            &a_csr,
            SellCsConfig {
                slice_size: 32,
                sigma: 1,
            },
        )
        .unwrap();
        let sell_sorted = csr_to_sellcs_with_config(
            client,
            &a_csr,
            SellCsConfig {
                slice_size: 32,
                sigma: 256,
            },
        )
        .unwrap();
        let sell_default = csr_to_sellcs(client, &a_csr).unwrap();

        assert!(
            sell_sorted.fill_ratio() < sell_unsorted.fill_ratio(),
            "SELL-C-256 fill_ratio ({:.3}) should be strictly smaller than SELL-C-1 ({:.3}) on skewed rows",
            sell_sorted.fill_ratio(),
            sell_unsorted.fill_ratio()
        );
        assert_eq!(sell_sorted.nrows(), nrows);
        assert_eq!(sell_sorted.ncols(), ncols);
        assert_eq!(sell_sorted.nnz(), a_csr.nnz());

        // Round-trip SELL-C-σ -> CSR matches original CSR.
        let rt_csr = sellcs_to_csr(client, &sell_sorted).unwrap();
        let (rt_rp, rt_ci, rt_vals) = rt_csr.to_host(client).unwrap();
        assert_eq!(rt_rp, rp);
        assert_eq!(rt_ci, ci);
        let orig_f64: Vec<f64> = vals.iter().map(|v| v.to_f64_val()).collect();
        let rt_f64: Vec<f64> = rt_vals.iter().map(|v| v.to_f64_val()).collect();
        assert!(rel_err_slice(&rt_f64, &orig_f64) < tol);

        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let x_host: Vec<F> = (0..ncols).map(|_| F::from_f64(lcg(&mut st))).collect();
        let y0_host: Vec<F> = (0..nrows).map(|_| F::from_f64(lcg(&mut st))).collect();
        let x_dev = DeviceVec::from_slice(client, &x_host);

        for (label, sell) in [
            ("sigma=1", &sell_unsorted),
            ("sigma=256", &sell_sorted),
            ("default", &sell_default),
        ] {
            // SpMV with alpha=1.5, beta=0.0 and alpha=-0.75, beta=0.4
            for (alpha, beta) in [(1.5, 0.0), (-0.75, 0.4)] {
                let mut y_ref = DeviceVec::from_slice(client, &y0_host);
                let mut y_got = DeviceVec::from_slice(client, &y0_host);
                csr_spmv(
                    client,
                    F::from_f64(alpha),
                    &a_csr,
                    &x_dev,
                    F::from_f64(beta),
                    &mut y_ref,
                )
                .unwrap();
                sellcs_spmv(
                    client,
                    sell,
                    &x_dev,
                    &mut y_got,
                    F::from_f64(alpha),
                    F::from_f64(beta),
                )
                .unwrap();
                let r_f64: Vec<f64> = y_ref
                    .to_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let g_f64: Vec<f64> = y_got
                    .to_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let err = rel_err_slice(&g_f64, &r_f64);
                assert!(
                    err < tol,
                    "sellcs_spmv ({label}, alpha={alpha}, beta={beta}) rel_err = {err:e}"
                );
            }

            // Transpose SpMV
            let xt_dev = DeviceVec::from_slice(client, &y0_host);
            let yt0_host: Vec<F> = (0..ncols).map(|_| F::from_f64(lcg(&mut st))).collect();
            let mut yt_ref = DeviceVec::from_slice(client, &yt0_host);
            let mut yt_got = DeviceVec::from_slice(client, &yt0_host);
            csr_spmv_op(
                client,
                Transpose::Trans,
                F::from_f64(1.2),
                &a_csr,
                &xt_dev,
                F::from_f64(-0.3),
                &mut yt_ref,
            )
            .unwrap();
            sellcs_spmv_op(
                client,
                Transpose::Trans,
                sell,
                &xt_dev,
                &mut yt_got,
                F::from_f64(1.2),
                F::from_f64(-0.3),
            )
            .unwrap();
            let r_f64: Vec<f64> = yt_ref
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let g_f64: Vec<f64> = yt_got
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            assert!(rel_err_slice(&g_f64, &r_f64) < tol);

            // SpMM across k = 1, 5, 16
            for k in [1usize, 5, 16] {
                let b_data: Vec<F> = (0..ncols * k).map(|_| F::from_f64(lcg(&mut st))).collect();
                let c0_data: Vec<F> = (0..nrows * k).map(|_| F::from_f64(lcg(&mut st))).collect();
                let b_mat = DenseMatrix::from_col_major(client, ncols, k, &b_data).unwrap();
                let mut c_ref = DenseMatrix::from_col_major(client, nrows, k, &c0_data).unwrap();
                let mut c_got = DenseMatrix::from_col_major(client, nrows, k, &c0_data).unwrap();
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::from_f64(1.3),
                    &a_csr,
                    &b_mat,
                    F::from_f64(0.5),
                    &mut c_ref,
                )
                .unwrap();
                sellcs_spmm(
                    client,
                    sell,
                    &b_mat,
                    &mut c_got,
                    F::from_f64(1.3),
                    F::from_f64(0.5),
                )
                .unwrap();
                let r_f64: Vec<f64> = c_ref
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let g_f64: Vec<f64> = c_got
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let err = rel_err_slice(&g_f64, &r_f64);
                assert!(err < tol, "sellcs_spmm ({label}, k={k}) rel_err = {err:e}");
            }
        }

        // 2. LinearOperator integration inside PCG on 2D SPD Poisson.
        let (n, prp, pci, pvals) = poisson_2d_csr::<F>(16, 16);
        let p_csr = CsrMatrix::from_host(client, n, n, &prp, &pci, &pvals).unwrap();
        let p_sell = SellCsMatrix::from_csr(client, &p_csr).unwrap();
        let x_true_host: Vec<F> = (0..n)
            .map(|i| F::from_f64(((i % 11) as f64 - 5.0) * 0.2))
            .collect();
        let x_true = DeviceVec::from_slice(client, &x_true_host);
        let mut b_dev = DeviceVec::zeros(client, n);
        csr_spmv(
            client,
            F::from_f64(1.0),
            &p_csr,
            &x_true,
            F::from_f64(0.0),
            &mut b_dev,
        )
        .unwrap();
        let mut x_sol = DeviceVec::zeros(client, n);
        let cfg = IterativeConfig {
            max_iters: 300,
            rtol: if F::is_f64() { 1e-10 } else { 1e-5 },
            atol: 0.0,
            ..IterativeConfig::default()
        };
        let report = pcg_solve(
            client,
            &p_sell,
            &libresparse::IdentityPreconditioner,
            &b_dev,
            &mut x_sol,
            &cfg,
        )
        .unwrap();
        assert!(
            report.converged,
            "PCG with SellCsMatrix operator did not converge"
        );
        let got_f64: Vec<f64> = x_sol
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let exp_f64: Vec<f64> = x_true_host.iter().map(|v| v.to_f64_val()).collect();
        assert!(rel_err_slice(&got_f64, &exp_f64) < if F::is_f64() { 1e-8 } else { 1e-3 });
    }

    fn check_pillar1_blocked_ell<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-11 } else { 1e-4 };
        let mut st = 0xB10C_E110_5678u64;

        // Test both exact-multiple and non-multiple dimensions, and both general (b=4, 8) and
        // SMEM-tiled16 (b=16, 32) SpMM kernels.
        for &(nrows, ncols, b, bpr) in &[
            (32usize, 32usize, 4usize, 3usize),
            (48, 40, 8, 2),
            (37, 53, 16, 2),
            (64, 64, 16, 3),
            (64, 96, 32, 2),
        ] {
            let (rp, ci, vals) = block_sparse_csr::<F>(nrows, ncols, b, bpr, 0xCAFE + nrows as u64);
            let a_csr = CsrMatrix::from_host(client, nrows, ncols, &rp, &ci, &vals).unwrap();
            let bell = csr_to_blocked_ell(client, &a_csr, b).unwrap();
            assert_eq!(bell.nrows(), nrows);
            assert_eq!(bell.ncols(), ncols);
            assert_eq!(bell.block_size(), b);

            // Round-trip BlockedEll -> CSR.
            let rt_csr = blocked_ell_to_csr(client, &bell).unwrap();
            let (rt_rp, rt_ci, rt_vals) = rt_csr.to_host(client).unwrap();
            assert_eq!(
                rt_rp, rp,
                "BlockedEll round-trip row_ptr mismatch for b={b}"
            );
            assert_eq!(
                rt_ci, ci,
                "BlockedEll round-trip col_ind mismatch for b={b}"
            );
            let orig_f64: Vec<f64> = vals.iter().map(|v| v.to_f64_val()).collect();
            let rt_f64: Vec<f64> = rt_vals.iter().map(|v| v.to_f64_val()).collect();
            assert!(rel_err_slice(&rt_f64, &orig_f64) < tol);

            // SpMV (alpha/beta)
            let x_host: Vec<F> = (0..ncols).map(|_| F::from_f64(lcg(&mut st))).collect();
            let y0_host: Vec<F> = (0..nrows).map(|_| F::from_f64(lcg(&mut st))).collect();
            let x_dev = DeviceVec::from_slice(client, &x_host);
            for (alpha, beta) in [(1.0, 0.0), (-0.8, 0.35)] {
                let mut y_ref = DeviceVec::from_slice(client, &y0_host);
                let mut y_got = DeviceVec::from_slice(client, &y0_host);
                csr_spmv(
                    client,
                    F::from_f64(alpha),
                    &a_csr,
                    &x_dev,
                    F::from_f64(beta),
                    &mut y_ref,
                )
                .unwrap();
                blocked_ell_spmv(
                    client,
                    &bell,
                    &x_dev,
                    &mut y_got,
                    F::from_f64(alpha),
                    F::from_f64(beta),
                )
                .unwrap();
                let r_f64: Vec<f64> = y_ref
                    .to_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let g_f64: Vec<f64> = y_got
                    .to_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let err = rel_err_slice(&g_f64, &r_f64);
                assert!(
                    err < tol,
                    "blocked_ell_spmv (b={b}, nrows={nrows}) rel_err = {err:e}"
                );
            }

            // Transpose SpMV
            let xt_dev = DeviceVec::from_slice(client, &y0_host);
            let yt0_host: Vec<F> = (0..ncols).map(|_| F::from_f64(lcg(&mut st))).collect();
            let mut yt_ref = DeviceVec::from_slice(client, &yt0_host);
            let mut yt_got = DeviceVec::from_slice(client, &yt0_host);
            csr_spmv_op(
                client,
                Transpose::Trans,
                F::from_f64(0.9),
                &a_csr,
                &xt_dev,
                F::from_f64(0.25),
                &mut yt_ref,
            )
            .unwrap();
            blocked_ell_spmv_op(
                client,
                Transpose::Trans,
                &bell,
                &xt_dev,
                &mut yt_got,
                F::from_f64(0.9),
                F::from_f64(0.25),
            )
            .unwrap();
            let r_f64: Vec<f64> = yt_ref
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let g_f64: Vec<f64> = yt_got
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            assert!(rel_err_slice(&g_f64, &r_f64) < tol);

            // SpMM across k = 1, 7, 37 (exercises tiled16 partial-tile edges and general path)
            for k in [1usize, 7, 37] {
                let b_data: Vec<F> = (0..ncols * k).map(|_| F::from_f64(lcg(&mut st))).collect();
                let c0_data: Vec<F> = (0..nrows * k).map(|_| F::from_f64(lcg(&mut st))).collect();
                let b_mat = DenseMatrix::from_col_major(client, ncols, k, &b_data).unwrap();
                let mut c_ref = DenseMatrix::from_col_major(client, nrows, k, &c0_data).unwrap();
                let mut c_got = DenseMatrix::from_col_major(client, nrows, k, &c0_data).unwrap();
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::from_f64(1.1),
                    &a_csr,
                    &b_mat,
                    F::from_f64(-0.4),
                    &mut c_ref,
                )
                .unwrap();
                blocked_ell_spmm(
                    client,
                    &bell,
                    &b_mat,
                    &mut c_got,
                    F::from_f64(1.1),
                    F::from_f64(-0.4),
                )
                .unwrap();
                let r_f64: Vec<f64> = c_ref
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let g_f64: Vec<f64> = c_got
                    .to_col_major_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let err = rel_err_slice(&g_f64, &r_f64);
                assert!(
                    err < tol,
                    "blocked_ell_spmm (b={b}, nrows={nrows}, ncols={ncols}, k={k}) rel_err = {err:e}"
                );
            }
        }

        // Verify BsrMatrix -> BlockedEllMatrix direct GPU conversion and from_host round-trip.
        let b = 4usize;
        let mb = 8usize;
        let (rp, ci, vals) = block_sparse_csr::<F>(mb * b, mb * b, b, 3, 0xB520_1234);
        let a_csr = CsrMatrix::from_host(client, mb * b, mb * b, &rp, &ci, &vals).unwrap();
        let a_bsr = BsrMatrix::from_csr(client, &a_csr, b).unwrap();
        let bell_from_bsr = bsr_to_blocked_ell(client, &a_bsr).unwrap();
        let (ell_ci, ell_vals) = bell_from_bsr.to_host(client).unwrap();
        let bell_rebuilt = BlockedEllMatrix::from_host(
            client,
            bell_from_bsr.nrows(),
            bell_from_bsr.ncols(),
            bell_from_bsr.block_size(),
            bell_from_bsr.ell_cols(),
            &ell_ci,
            &ell_vals,
        )
        .unwrap();
        let x_host: Vec<F> = (0..mb * b).map(|_| F::from_f64(lcg(&mut st))).collect();
        let x_dev = DeviceVec::from_slice(client, &x_host);
        let mut y_ref = DeviceVec::zeros(client, mb * b);
        let mut y_bsr = DeviceVec::zeros(client, mb * b);
        let mut y_reb = DeviceVec::zeros(client, mb * b);
        csr_spmv(
            client,
            F::from_f64(1.0),
            &a_csr,
            &x_dev,
            F::from_f64(0.0),
            &mut y_ref,
        )
        .unwrap();
        blocked_ell_spmv(
            client,
            &bell_from_bsr,
            &x_dev,
            &mut y_bsr,
            F::from_f64(1.0),
            F::from_f64(0.0),
        )
        .unwrap();
        blocked_ell_spmv(
            client,
            &bell_rebuilt,
            &x_dev,
            &mut y_reb,
            F::from_f64(1.0),
            F::from_f64(0.0),
        )
        .unwrap();
        let r_f64: Vec<f64> = y_ref
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let b_f64: Vec<f64> = y_bsr
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let h_f64: Vec<f64> = y_reb
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        assert!(rel_err_slice(&b_f64, &r_f64) < tol);
        assert!(rel_err_slice(&h_f64, &r_f64) < tol);
    }

    pub fn check_sellcs<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar1_sellcs::<R, F>(client);
    }
    pub fn check_blocked_ell<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar1_blocked_ell::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn sellcs() {
                let client = $get_client;
                suite::check_sellcs::<$runtime, $float>(&client);
            }

            #[test]
            fn blocked_ell() {
                let client = $get_client;
                suite::check_blocked_ell::<$runtime, $float>(&client);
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
