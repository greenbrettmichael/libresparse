//! Tier 16 GPU benchmark suite for `libresparse`:
//! Specialized GPU Sparse Formats (`SELL-C-σ`, `Blocked-ELL`) & Overlapping Domain Decomposition
//! (`AdditiveSchwarzPreconditioner`).
//!
//! Workloads (matched identically in `benches/tier16_cuda_baseline.cpp`):
//! 1. Pillar 1a — `SELL-C-σ` vs CSR (`SpMV` & `SpMM K=32`):
//!    - 3D 27-point FEM stencil `48x48x48` (`n = 110,592`, `~2.90M` nnz)
//!    - Skewed power-law matrix (`n = 131,072`, `~2.1M` nnz, row degrees 2..512)
//! 2. Pillar 1b — `Blocked-ELL` vs CSR (`SpMV` & `SpMM K=32, 64`):
//!    - Block-sparse `b = 16`, `n = 32,768` (`2,048` block rows, 4 blocks/row = `2.10M` nnz)
//!    - Block-sparse `b = 32`, `n = 32,768` (`1,024` block rows, 4 blocks/row = `4.19M` nnz)
//! 3. Pillar 2 — 1-level & 2-level Overlapping Domain Decomposition (`AdditiveSchwarzPreconditioner`):
//!    - High-contrast 2D heterogeneous elliptic PDE (`10^6` contrast on `f64`, `10^3` on `f32`,
//!      `128x128`, `n = 16,384`): Jacobi, AMG, 1-level Schwarz, 2-level Spectral Schwarz (PCG),
//!      and 2-level RAS + Spectral (GMRES).
//!
//! Run sequentially across backends:
//! - `cargo bench --bench tier16 --features cuda`
//! - `cargo bench --bench tier16 --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench tier16 --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    AdditiveSchwarzPreconditioner, AmgConfig, AmgPreconditioner, CoarseSpaceKind, CsrMatrix,
    DenseMatrix, DeviceVec, GmresConfig, IterativeConfig, JacobiPreconditioner, LocalSolverKind,
    SchwarzConfig, SchwarzVariant, SellCsConfig, Transpose, blocked_ell_spmm, blocked_ell_spmv,
    csr_spmm, csr_spmv, csr_to_blocked_ell, csr_to_sellcs_with_config, gmres_solve, pcg_solve,
    sellcs_spmm, sellcs_spmv,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
    fn from_f64_lossy(v: f64) -> Self {
        v
    }
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

fn bench_gpu<R: Runtime, F: FnMut()>(
    client: &ComputeClient<R>,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let _ = cubecl::future::block_on(client.sync());
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        let _ = cubecl::future::block_on(client.sync());
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median_ms(times)
}

#[inline]
fn lcg(st: &mut u64) -> f64 {
    *st = st
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*st >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    u * 2.0 - 1.0
}

fn fem_3d_27pt_csr<F: BenchFloat>(
    nx: usize,
    ny: usize,
    nz: usize,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny * nz;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(n * 27);
    let mut vals = Vec::with_capacity(n * 27);
    rp.push(0i32);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let row = (iz * ny + iy) * nx + ix;
                let mut diag_val = 0.0f64;
                let mut entries: Vec<(usize, f64)> = Vec::with_capacity(27);
                for dz in -1isize..=1 {
                    let jz = iz as isize + dz;
                    if jz < 0 || jz >= nz as isize {
                        continue;
                    }
                    for dy in -1isize..=1 {
                        let jy = iy as isize + dy;
                        if jy < 0 || jy >= ny as isize {
                            continue;
                        }
                        for dx in -1isize..=1 {
                            let jx = ix as isize + dx;
                            if jx < 0 || jx >= nx as isize {
                                continue;
                            }
                            let col = ((jz as usize) * ny + (jy as usize)) * nx + (jx as usize);
                            if col != row {
                                let dist2 = (dx * dx + dy * dy + dz * dz) as f64;
                                let w = -1.0 / dist2;
                                entries.push((col, w));
                                diag_val -= w;
                            }
                        }
                    }
                }
                entries.push((row, diag_val + 1.0));
                entries.sort_unstable_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(F::from_f64_lossy(v));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

fn skewed_powerlaw_csr<F: BenchFloat>(n: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut st = 0x5E11_C500_0001u64;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(n * 18);
    let mut vals = Vec::with_capacity(n * 18);
    rp.push(0i32);
    for r in 0..n {
        let deg = if r % 128 == 0 {
            256
        } else if r % 32 == 0 {
            64
        } else if r % 8 == 0 {
            20
        } else {
            4 + (r % 5)
        };
        let mut cols = Vec::with_capacity(deg);
        let stride = 997usize;
        for j in 0..deg {
            cols.push((r + j * stride) % n);
        }
        cols.sort_unstable();
        cols.dedup();
        for c in cols {
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(lcg(&mut st)));
        }
        rp.push(ci.len() as i32);
    }
    (rp, ci, vals)
}

fn block_sparse_csr<F: BenchFloat>(
    n: usize,
    b: usize,
    blocks_per_row: usize,
) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mb = n / b;
    let mut st = 0xB10C_E110_0001u64;
    let mut row_bcols: Vec<Vec<usize>> = Vec::with_capacity(mb);
    for br in 0..mb {
        let mut bcs = Vec::with_capacity(blocks_per_row);
        for k in 0..blocks_per_row {
            bcs.push((br + k * 37) % mb);
        }
        bcs.sort_unstable();
        bcs.dedup();
        row_bcols.push(bcs);
    }
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(n * blocks_per_row * b);
    let mut vals = Vec::with_capacity(n * blocks_per_row * b);
    rp.push(0i32);
    for r in 0..n {
        let br = r / b;
        for &bc in &row_bcols[br] {
            for lc in 0..b {
                ci.push((bc * b + lc) as i32);
                vals.push(F::from_f64_lossy(lcg(&mut st)));
            }
        }
        rp.push(ci.len() as i32);
    }
    (rp, ci, vals)
}

fn high_contrast_2d_csr<F: BenchFloat>(
    nx: usize,
    ny: usize,
    contrast: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut kappa = vec![1.0f64; n];
    for iy in 0..ny {
        for ix in 0..nx {
            let stripe = (iy % 8 == 3 && ix % 10 != 0) || (ix % 10 == 4 && iy >= 3 && iy + 3 < ny);
            if stripe {
                kappa[iy * nx + ix] = contrast;
            }
        }
    }
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(n * 5);
    let mut vals = Vec::with_capacity(n * 5);
    rp.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let i = iy * nx + ix;
            let ki = kappa[i];
            let mut diag = 0.0f64;
            let mut entries = Vec::with_capacity(5);
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let jx = ix as isize + dx;
                let jy = iy as isize + dy;
                if jx >= 0 && jx < nx as isize && jy >= 0 && jy < ny as isize {
                    let j = (jy as usize) * nx + (jx as usize);
                    let kj = kappa[j];
                    let w = 2.0 * ki * kj / (ki + kj);
                    entries.push((j, -w));
                    diag += w;
                } else {
                    diag += ki;
                }
            }
            entries.push((i, diag));
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                ci.push(c as i32);
                vals.push(F::from_f64_lossy(v));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn run_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend_name: &str) {
    println!(
        "\n====================================================================\n\
         Tier 16 Benchmark — backend: {backend_name}, dtype: {}\n\
         ====================================================================",
        F::NAME
    );

    // ------------------------------------------------------------------------
    // 1. Pillar 1a: SELL-C-sigma vs CSR (3D 48^3 FEM + Skewed Power-Law)
    // ------------------------------------------------------------------------
    {
        let (n, rp, ci, vals) = fem_3d_27pt_csr::<F>(48, 48, 48);
        let nnz = ci.len();
        let csr = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let t_conv = Instant::now();
        let sell = csr_to_sellcs_with_config(
            client,
            &csr,
            SellCsConfig {
                slice_size: 32,
                sigma: 256,
            },
        )
        .unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let conv_ms = t_conv.elapsed().as_secs_f64() * 1e3;

        let x = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(1.0); n]);
        let mut y = DeviceVec::zeros(client, n);
        let csr_spmv_ms = bench_gpu(client, 3, 15, || {
            csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &csr,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
        });
        let sell_spmv_ms = bench_gpu(client, 3, 15, || {
            sellcs_spmv(
                client,
                &sell,
                &x,
                &mut y,
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(0.0),
            )
            .unwrap();
        });

        let k_rhs = 32;
        let b_mat =
            DenseMatrix::from_col_major(client, n, k_rhs, &vec![F::from_f64_lossy(0.5); n * k_rhs])
                .unwrap();
        let mut c_mat = DenseMatrix::zeros(client, n, k_rhs);
        let csr_spmm_ms = bench_gpu(client, 2, 10, || {
            csr_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &csr,
                &b_mat,
                F::from_f64_lossy(0.0),
                &mut c_mat,
            )
            .unwrap();
        });
        let sell_spmm_ms = bench_gpu(client, 2, 10, || {
            sellcs_spmm(
                client,
                &sell,
                &b_mat,
                &mut c_mat,
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(0.0),
            )
            .unwrap();
        });

        println!(
            "[P1a FEM 48^3 n={n} nnz={nnz}] fill={:.3} conv={conv_ms:.2}ms | \
             SpMV: CSR={csr_spmv_ms:.3}ms SELL={sell_spmv_ms:.3}ms ({:.2}x) | \
             SpMM(K=32): CSR={csr_spmm_ms:.3}ms SELL={sell_spmm_ms:.3}ms ({:.2}x)",
            sell.fill_ratio(),
            csr_spmv_ms / sell_spmv_ms,
            csr_spmm_ms / sell_spmm_ms,
        );
    }

    {
        let n = 131_072;
        let (rp, ci, vals) = skewed_powerlaw_csr::<F>(n);
        let nnz = ci.len();
        let csr = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let sell_s1 = csr_to_sellcs_with_config(
            client,
            &csr,
            SellCsConfig {
                slice_size: 32,
                sigma: 1,
            },
        )
        .unwrap();
        let sell_s512 = csr_to_sellcs_with_config(
            client,
            &csr,
            SellCsConfig {
                slice_size: 32,
                sigma: 512,
            },
        )
        .unwrap();
        let x = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(1.0); n]);
        let mut y = DeviceVec::zeros(client, n);

        let csr_ms = bench_gpu(client, 3, 15, || {
            csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &csr,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
        });
        let s1_ms = bench_gpu(client, 3, 15, || {
            sellcs_spmv(
                client,
                &sell_s1,
                &x,
                &mut y,
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(0.0),
            )
            .unwrap();
        });
        let s512_ms = bench_gpu(client, 3, 15, || {
            sellcs_spmv(
                client,
                &sell_s512,
                &x,
                &mut y,
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(0.0),
            )
            .unwrap();
        });
        println!(
            "[P1a Skewed n={n} nnz={nnz}] fill(σ=1)={:.2} -> fill(σ=512)={:.2} | \
             SpMV: CSR={csr_ms:.3}ms SELL(σ=1)={s1_ms:.3}ms SELL(σ=512)={s512_ms:.3}ms ({:.2}x vs CSR)",
            sell_s1.fill_ratio(),
            sell_s512.fill_ratio(),
            csr_ms / s512_ms,
        );
    }

    // ------------------------------------------------------------------------
    // 2. Pillar 1b: Blocked-ELL vs CSR (b=16 and b=32, SpMV & SpMM K=32, 64)
    // ------------------------------------------------------------------------
    for b in [16usize, 32] {
        let n = 32_768;
        let (rp, ci, vals) = block_sparse_csr::<F>(n, b, 4);
        let nnz = ci.len();
        let csr = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let t_conv = Instant::now();
        let bell = csr_to_blocked_ell(client, &csr, b).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let conv_ms = t_conv.elapsed().as_secs_f64() * 1e3;

        let x = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(1.0); n]);
        let mut y = DeviceVec::zeros(client, n);
        let csr_spmv_ms = bench_gpu(client, 3, 15, || {
            csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &csr,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
        });
        let bell_spmv_ms = bench_gpu(client, 3, 15, || {
            blocked_ell_spmv(
                client,
                &bell,
                &x,
                &mut y,
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(0.0),
            )
            .unwrap();
        });

        let mut spmm_str = String::new();
        for k_rhs in [32usize, 64] {
            let b_mat = DenseMatrix::from_col_major(
                client,
                n,
                k_rhs,
                &vec![F::from_f64_lossy(0.5); n * k_rhs],
            )
            .unwrap();
            let mut c_mat = DenseMatrix::zeros(client, n, k_rhs);
            let csr_spmm_ms = bench_gpu(client, 2, 10, || {
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &csr,
                    &b_mat,
                    F::from_f64_lossy(0.0),
                    &mut c_mat,
                )
                .unwrap();
            });
            let bell_spmm_ms = bench_gpu(client, 2, 10, || {
                blocked_ell_spmm(
                    client,
                    &bell,
                    &b_mat,
                    &mut c_mat,
                    F::from_f64_lossy(1.0),
                    F::from_f64_lossy(0.0),
                )
                .unwrap();
            });
            spmm_str.push_str(&format!(
                " | SpMM(K={k_rhs}): CSR={csr_spmm_ms:.3}ms BELL={bell_spmm_ms:.3}ms ({:.2}x)",
                csr_spmm_ms / bell_spmm_ms
            ));
        }

        println!(
            "[P1b Blocked-ELL b={b} n={n} nnz={nnz}] conv={conv_ms:.2}ms | \
             SpMV: CSR={csr_spmv_ms:.3}ms BELL={bell_spmv_ms:.3}ms ({:.2}x){spmm_str}",
            csr_spmv_ms / bell_spmv_ms
        );
    }

    // ------------------------------------------------------------------------
    // 3. Pillar 2: Overlapping Additive Schwarz on High-Contrast 128x128 PDE
    // ------------------------------------------------------------------------
    {
        let contrast = if F::NAME == "f64" { 1e6 } else { 1e3 };
        let rtol = if F::NAME == "f64" { 1e-8 } else { 1e-4 };
        let (n, rp, ci, vals) = high_contrast_2d_csr::<F>(128, 128, contrast);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let x_true_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(((i as f64) * 0.031).sin() + 1.0))
            .collect();
        let x_true = DeviceVec::from_slice(client, &x_true_h);
        let mut b = DeviceVec::zeros(client, n);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a,
            &x_true,
            F::from_f64_lossy(0.0),
            &mut b,
        )
        .unwrap();
        let _ = cubecl::future::block_on(client.sync());

        let pcg_cfg = IterativeConfig {
            max_iters: 1000,
            rtol,
            atol: 0.0,
            check_interval: 5,
        };

        // Jacobi (1 warmup build+solve to exclude CubeCL JIT compilation)
        let _ = JacobiPreconditioner::from_csr(client, &a).unwrap();
        let t0 = Instant::now();
        let jac = JacobiPreconditioner::from_csr(client, &a).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let setup_jac = t0.elapsed().as_secs_f64() * 1e3;
        let mut x = DeviceVec::zeros(client, n);
        let _ = pcg_solve(client, &a, &jac, &b, &mut x, &pcg_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let mut x = DeviceVec::zeros(client, n);
        let t1 = Instant::now();
        let rep_jac = pcg_solve(client, &a, &jac, &b, &mut x, &pcg_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let solve_jac = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "[P2 HighContrast 128x128 κ={contrast:e}] Jacobi+PCG: setup={setup_jac:.2}ms solve={solve_jac:.2}ms iters={} conv={}",
            rep_jac.iterations, rep_jac.converged
        );

        // AMG (1 warmup build+solve)
        let amg_warm =
            AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        let mut x_w = DeviceVec::zeros(client, n);
        let _ = pcg_solve(client, &a, &amg_warm, &b, &mut x_w, &pcg_cfg).unwrap();
        drop(amg_warm);
        let _ = cubecl::future::block_on(client.sync());
        let t0 = Instant::now();
        let amg =
            AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let setup_amg = t0.elapsed().as_secs_f64() * 1e3;
        let mut x = DeviceVec::zeros(client, n);
        let t1 = Instant::now();
        let rep_amg = pcg_solve(client, &a, &amg, &b, &mut x, &pcg_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let solve_amg = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "[P2 HighContrast 128x128 κ={contrast:e}] AMG+PCG:    setup={setup_amg:.2}ms solve={solve_amg:.2}ms iters={} conv={}",
            rep_amg.iterations, rep_amg.converged
        );

        // 1-level ScaledAdditive Schwarz (64 subdomains, overlap=1)
        let sw1_cfg = SchwarzConfig {
            num_subdomains: 64,
            overlap: 1,
            variant: SchwarzVariant::ScaledAdditive,
            local_solver: LocalSolverKind::Cholesky,
            coarse_space: CoarseSpaceKind::None,
            coarse_modes_per_subdomain: 1,
            multiplicative_coarse: false,
            use_gpu_batched: true,
        };
        let sw1_warm = AdditiveSchwarzPreconditioner::build(client, &a, sw1_cfg).unwrap();
        let mut x_w = DeviceVec::zeros(client, n);
        let _ = pcg_solve(client, &a, &sw1_warm, &b, &mut x_w, &pcg_cfg).unwrap();
        drop(sw1_warm);
        let _ = cubecl::future::block_on(client.sync());
        let t0 = Instant::now();
        let sw1 = AdditiveSchwarzPreconditioner::build(client, &a, sw1_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let setup_sw1 = t0.elapsed().as_secs_f64() * 1e3;
        let mut x = DeviceVec::zeros(client, n);
        let t1 = Instant::now();
        let rep_sw1 = pcg_solve(client, &a, &sw1, &b, &mut x, &pcg_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let solve_sw1 = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "[P2 HighContrast 128x128 κ={contrast:e}] Schwarz-1L: setup={setup_sw1:.2}ms solve={solve_sw1:.2}ms iters={} conv={}",
            rep_sw1.iterations, rep_sw1.converged
        );

        // 2-level Spectral Schwarz (64 subdomains, overlap=1, 4 modes/sub) + PCG
        let sw2_cfg = SchwarzConfig {
            num_subdomains: 64,
            overlap: 1,
            variant: SchwarzVariant::ScaledAdditive,
            local_solver: LocalSolverKind::Cholesky,
            coarse_space: CoarseSpaceKind::Spectral,
            coarse_modes_per_subdomain: 4,
            multiplicative_coarse: false,
            use_gpu_batched: true,
        };
        let sw2_warm = AdditiveSchwarzPreconditioner::build(client, &a, sw2_cfg).unwrap();
        let mut x_w = DeviceVec::zeros(client, n);
        let _ = pcg_solve(client, &a, &sw2_warm, &b, &mut x_w, &pcg_cfg).unwrap();
        drop(sw2_warm);
        let _ = cubecl::future::block_on(client.sync());
        let t0 = Instant::now();
        let sw2 = AdditiveSchwarzPreconditioner::build(client, &a, sw2_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let setup_sw2 = t0.elapsed().as_secs_f64() * 1e3;
        let mut x = DeviceVec::zeros(client, n);
        let t1 = Instant::now();
        let rep_sw2 = pcg_solve(client, &a, &sw2, &b, &mut x, &pcg_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let solve_sw2 = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "[P2 HighContrast 128x128 κ={contrast:e}] Schwarz-2L(Spectral)+PCG: setup={setup_sw2:.2}ms solve={solve_sw2:.2}ms iters={} conv={}",
            rep_sw2.iterations, rep_sw2.converged
        );

        // 2-level RAS + Spectral + GMRES(60)
        let ras_cfg = SchwarzConfig {
            num_subdomains: 64,
            overlap: 1,
            variant: SchwarzVariant::Restricted,
            local_solver: LocalSolverKind::Cholesky,
            coarse_space: CoarseSpaceKind::Spectral,
            coarse_modes_per_subdomain: 4,
            multiplicative_coarse: false,
            use_gpu_batched: true,
        };
        let gmres_cfg = GmresConfig {
            restart: 60,
            max_iters: 600,
            rtol,
            atol: 0.0,
            ..GmresConfig::default()
        };
        let ras_warm = AdditiveSchwarzPreconditioner::build(client, &a, ras_cfg).unwrap();
        let mut x_w = DeviceVec::zeros(client, n);
        let _ = gmres_solve(client, &a, &ras_warm, &b, &mut x_w, &gmres_cfg).unwrap();
        drop(ras_warm);
        let _ = cubecl::future::block_on(client.sync());
        let t0 = Instant::now();
        let ras2 = AdditiveSchwarzPreconditioner::build(client, &a, ras_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let setup_ras = t0.elapsed().as_secs_f64() * 1e3;
        let mut x = DeviceVec::zeros(client, n);
        let t1 = Instant::now();
        let rep_ras = gmres_solve(client, &a, &ras2, &b, &mut x, &gmres_cfg).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let solve_ras = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "[P2 HighContrast 128x128 κ={contrast:e}] RAS-2L(Spectral)+GMRES:   setup={setup_ras:.2}ms solve={solve_ras:.2}ms iters={} conv={}",
            rep_ras.iterations, rep_ras.converged
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = libresparse::CudaRuntime::client(&libresparse::CudaDevice::new(0));
        run_suite::<libresparse::CudaRuntime, f32>(&client, "CUDA");
        run_suite::<libresparse::CudaRuntime, f64>(&client, "CUDA");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let client = libresparse::WgpuRuntime::client(&libresparse::WgpuDevice::default());
        run_suite::<libresparse::WgpuRuntime, f32>(&client, "WGPU-SPIRV");
        run_suite::<libresparse::WgpuRuntime, f64>(&client, "WGPU-SPIRV");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let client = libresparse::WgpuRuntime::client(&libresparse::WgpuDevice::default());
        run_suite::<libresparse::WgpuRuntime, f32>(&client, "WGPU (WGSL)");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!("Enable `--features cuda`, `--features wgpu-spirv`, or `--features wgpu`.");
    }
}
