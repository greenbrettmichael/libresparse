//! Integration tests for multilevel `k`-way graph partitioning and overlapping domain
//! decomposition preconditioners (`schwarz`: `AdditiveSchwarzPreconditioner`).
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

    fn check_pillar2_schwarz<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let rtol = if F::is_f64() { 1e-9 } else { 1e-4 };
        let sol_tol = if F::is_f64() { 1e-7 } else { 5e-3 };

        // 1. Multilevel k-way partitioning sanity on 16×16 2D grid.
        let (n, rp, ci, vals) = poisson_2d_csr::<F>(16, 16);
        let part = k_way_partition_csr(n, &rp, &ci, 8).unwrap();
        assert_eq!(part.len(), n);
        let mut counts = [0usize; 8];
        for &p in &part {
            assert!(p < 8);
            counts[p] += 1;
        }
        for (pid, &cnt) in counts.iter().enumerate() {
            assert!(
                (16..=48).contains(&cnt),
                "partition {pid} unbalanced: size={cnt}"
            );
        }

        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let x_true_host: Vec<F> = (0..n)
            .map(|i| F::from_f64(((i as f64) * 0.13).sin() + 0.5))
            .collect();
        let x_true = DeviceVec::from_slice(client, &x_true_host);
        let mut b = DeviceVec::zeros(client, n);
        csr_spmv(
            client,
            F::from_f64(1.0),
            &a,
            &x_true,
            F::from_f64(0.0),
            &mut b,
        )
        .unwrap();
        let exp_f64: Vec<f64> = x_true_host.iter().map(|v| v.to_f64_val()).collect();

        // 2. Test all variants & coarse spaces on SPD 2D Poisson (both BatchedDense & BlockSparse paths).
        let iter_cfg = IterativeConfig {
            max_iters: 200,
            rtol,
            atol: 0.0,
            check_interval: 1,
        };
        let gmres_cfg = GmresConfig {
            restart: 40,
            max_iters: 200,
            rtol,
            atol: 0.0,
            ..GmresConfig::default()
        };

        // 2a. Symmetric ScaledAdditive + Nicolaides (BatchedDense) with PCG.
        let prec_scaled_nic = AdditiveSchwarzPreconditioner::build(
            client,
            &a,
            SchwarzConfig {
                num_subdomains: 8,
                overlap: 1,
                variant: SchwarzVariant::ScaledAdditive,
                local_solver: LocalSolverKind::Auto,
                coarse_space: CoarseSpaceKind::Nicolaides,
                coarse_modes_per_subdomain: 2,
                multiplicative_coarse: false,
                use_gpu_batched: true,
            },
        )
        .unwrap();
        assert!(prec_scaled_nic.uses_cholesky());
        assert_eq!(prec_scaled_nic.coarse_dim(), 8);
        let mut x = DeviceVec::zeros(client, n);
        let rep_nic = pcg_solve(client, &a, &prec_scaled_nic, &b, &mut x, &iter_cfg).unwrap();
        assert!(rep_nic.converged, "ScaledAdditive+Nicolaides PCG failed");
        let got: Vec<f64> = x
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        assert!(rel_err_slice(&got, &exp_f64) < sol_tol);

        // 2b. Symmetric Additive + Multiplicative (Symmetrized) Nicolaides (BlockSparse path) with PCG.
        let prec_add_mult = AdditiveSchwarzPreconditioner::build(
            client,
            &a,
            SchwarzConfig {
                num_subdomains: 4,
                overlap: 2,
                variant: SchwarzVariant::Additive,
                local_solver: LocalSolverKind::Cholesky,
                coarse_space: CoarseSpaceKind::Nicolaides,
                coarse_modes_per_subdomain: 2,
                multiplicative_coarse: true,
                use_gpu_batched: false,
            },
        )
        .unwrap();
        let mut x = DeviceVec::zeros(client, n);
        let rep_mult = pcg_solve(client, &a, &prec_add_mult, &b, &mut x, &iter_cfg).unwrap();
        assert!(
            rep_mult.converged,
            "Additive+Multiplicative(BlockSparse) PCG failed"
        );
        let got: Vec<f64> = x
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        assert!(rel_err_slice(&got, &exp_f64) < sol_tol);

        // 2c. Restricted Additive Schwarz (RAS) + Spectral coarse with GMRES.
        let prec_ras_spec = AdditiveSchwarzPreconditioner::build(
            client,
            &a,
            SchwarzConfig {
                num_subdomains: 8,
                overlap: 1,
                variant: SchwarzVariant::Restricted,
                local_solver: LocalSolverKind::Auto,
                coarse_space: CoarseSpaceKind::Spectral,
                coarse_modes_per_subdomain: 2,
                multiplicative_coarse: false,
                use_gpu_batched: true,
            },
        )
        .unwrap();
        let mut x = DeviceVec::zeros(client, n);
        let rep_ras = gmres_solve(client, &a, &prec_ras_spec, &b, &mut x, &gmres_cfg).unwrap();
        assert!(rep_ras.converged, "RAS+Spectral GMRES failed");
        let got: Vec<f64> = x
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        assert!(rel_err_slice(&got, &exp_f64) < sol_tol);

        // 2d. Exact SchurInterface coarse space (converges in 1-2 PCG iterations!).
        let prec_schur = AdditiveSchwarzPreconditioner::build(
            client,
            &a,
            SchwarzConfig {
                num_subdomains: 4,
                overlap: 0,
                variant: SchwarzVariant::Additive,
                local_solver: LocalSolverKind::Cholesky,
                coarse_space: CoarseSpaceKind::SchurInterface,
                coarse_modes_per_subdomain: 1,
                multiplicative_coarse: false,
                use_gpu_batched: true,
            },
        )
        .unwrap();
        let mut x = DeviceVec::zeros(client, n);
        let rep_schur = pcg_solve(client, &a, &prec_schur, &b, &mut x, &iter_cfg).unwrap();
        assert!(
            rep_schur.converged && rep_schur.iterations <= 3,
            "SchurInterface expected <= 3 PCG iters, got {} (converged={})",
            rep_schur.iterations,
            rep_schur.converged
        );
        let got: Vec<f64> = x
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        assert!(rel_err_slice(&got, &exp_f64) < sol_tol);

        // 3. High-contrast discontinuous-coefficient 2D PDE (1e6 contrast on f64, 1e3 on f32):
        //    verify 2-level Spectral Schwarz converges cleanly and uses fewer iterations than 1-level.
        let contrast = if F::is_f64() { 1e6 } else { 1e3 };
        let (nhc, hrp, hci, hvals) = high_contrast_2d_csr::<F>(20, 20, contrast);
        let a_hc = CsrMatrix::from_host(client, nhc, nhc, &hrp, &hci, &hvals).unwrap();
        let xhc_true_host: Vec<F> = (0..nhc)
            .map(|i| F::from_f64(((i as f64) * 0.07).cos() + 1.0))
            .collect();
        let xhc_true = DeviceVec::from_slice(client, &xhc_true_host);
        let mut b_hc = DeviceVec::zeros(client, nhc);
        csr_spmv(
            client,
            F::from_f64(1.0),
            &a_hc,
            &xhc_true,
            F::from_f64(0.0),
            &mut b_hc,
        )
        .unwrap();

        let prec_1lvl = AdditiveSchwarzPreconditioner::build(
            client,
            &a_hc,
            SchwarzConfig {
                num_subdomains: 16,
                overlap: 1,
                variant: SchwarzVariant::ScaledAdditive,
                local_solver: LocalSolverKind::Cholesky,
                coarse_space: CoarseSpaceKind::None,
                coarse_modes_per_subdomain: 1,
                multiplicative_coarse: false,
                use_gpu_batched: true,
            },
        )
        .unwrap();
        let prec_2lvl_spec = AdditiveSchwarzPreconditioner::build(
            client,
            &a_hc,
            SchwarzConfig {
                num_subdomains: 16,
                overlap: 1,
                variant: SchwarzVariant::ScaledAdditive,
                local_solver: LocalSolverKind::Cholesky,
                coarse_space: CoarseSpaceKind::Spectral,
                coarse_modes_per_subdomain: 3,
                multiplicative_coarse: false,
                use_gpu_batched: true,
            },
        )
        .unwrap();
        let hc_cfg = IterativeConfig {
            max_iters: 250,
            rtol: if F::is_f64() { 1e-8 } else { 1e-4 },
            atol: 0.0,
            ..IterativeConfig::default()
        };
        let mut x1 = DeviceVec::zeros(client, nhc);
        let rep1 = pcg_solve(client, &a_hc, &prec_1lvl, &b_hc, &mut x1, &hc_cfg).unwrap();
        let mut x2 = DeviceVec::zeros(client, nhc);
        let rep2 = pcg_solve(client, &a_hc, &prec_2lvl_spec, &b_hc, &mut x2, &hc_cfg).unwrap();
        assert!(
            rep2.converged,
            "2-level Spectral Schwarz did not converge on high-contrast PDE (iters={}, res={:e})",
            rep2.iterations, rep2.residual_norm
        );
        assert!(
            !rep1.converged || rep2.iterations < rep1.iterations,
            "2-level Spectral ({} iters) should outperform 1-level ({} iters, conv={}) on high-contrast PDE",
            rep2.iterations,
            rep1.iterations,
            rep1.converged
        );

        // 4. Non-symmetric convection-diffusion PDE: LocalSolverKind::Auto selects LU + RAS + GMRES.
        let (ncd, crp, cci, cvals) = convection_diffusion_2d_csr::<F>(16, 16, 4.0, 2.5);
        let a_cd = CsrMatrix::from_host(client, ncd, ncd, &crp, &cci, &cvals).unwrap();
        let xcd_true_host: Vec<F> = (0..ncd)
            .map(|i| F::from_f64(((i % 13) as f64) * 0.1 + 0.2))
            .collect();
        let xcd_true = DeviceVec::from_slice(client, &xcd_true_host);
        let mut b_cd = DeviceVec::zeros(client, ncd);
        csr_spmv(
            client,
            F::from_f64(1.0),
            &a_cd,
            &xcd_true,
            F::from_f64(0.0),
            &mut b_cd,
        )
        .unwrap();

        let prec_ns = AdditiveSchwarzPreconditioner::build(
            client,
            &a_cd,
            SchwarzConfig {
                num_subdomains: 8,
                overlap: 1,
                variant: SchwarzVariant::Restricted,
                local_solver: LocalSolverKind::Auto,
                coarse_space: CoarseSpaceKind::Nicolaides,
                coarse_modes_per_subdomain: 1,
                multiplicative_coarse: false,
                use_gpu_batched: true,
            },
        )
        .unwrap();
        assert!(
            !prec_ns.uses_cholesky(),
            "non-symmetric matrix must select LU local solver"
        );
        let mut x_cd = DeviceVec::zeros(client, ncd);
        let rep_cd = gmres_solve(client, &a_cd, &prec_ns, &b_cd, &mut x_cd, &gmres_cfg).unwrap();
        assert!(rep_cd.converged, "Non-symmetric RAS+GMRES failed");
        let got_cd: Vec<f64> = x_cd
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let exp_cd: Vec<f64> = xcd_true_host.iter().map(|v| v.to_f64_val()).collect();
        assert!(rel_err_slice(&got_cd, &exp_cd) < sol_tol);
    }

    pub fn check_schwarz<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        check_pillar2_schwarz::<R, F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn k_way_partition_and_additive_schwarz() {
                let client = $get_client;
                suite::check_schwarz::<$runtime, $float>(&client);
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
