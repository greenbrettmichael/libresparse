//! Tier 8 scaled GPU benchmark suite for `libresparse` matching
//! `benches/tier8_cuda_baseline.cpp` on identical workloads:
//! 1. BSR Algebra & Preconditioners (`b = 3, 4`):
//!    - `bsr_spmm` (`256×256` block grid, `nrhs = 8, 32`)
//!    - `bsr_sptrsv` (`256×256` block grid, Lower NonUnit)
//!    - `BsrIc0Preconditioner` refactorize + PCG (`128×128` block grid)
//!    - `BsrIlu0Preconditioner` refactorize + GMRES(30) (`128×128` block grid)
//!    - `BsrSpgemmPlan::update_values` & `bsr_gram` (`128×128` block grid)
//! 2. GPU-Native Smoothers (`512×512` 2D Poisson, `n = 262,144`):
//!    - `gpu_graph_coloring`, `L1JacobiSmoother`, `ChebyshevSmoother`, `MulticolorGsSmoother`
//! 3. Algebraic Multigrid (`AmgPreconditioner`):
//!    - 2D Poisson scaling (`256² = 65K`, `512² = 262K`, `768² = 590K`): SA-AMG & Classical PMIS
//!      setup, refactorize, PCG solve time & mesh-independent iteration count
//!    - 3D Poisson (`48³ = 111K`, `64³ = 262K`): SA-AMG (Chebyshev & Multicolor-GS) PCG
//!
//! Run with:
//! - `cargo bench --bench tier8 --features cuda`
//! - `cargo bench --bench tier8 --features wgpu-spirv`
//! - `cargo bench --bench tier8 --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    AmgConfig, AmgPreconditioner, AmgSmootherKind, BsrIc0Preconditioner, BsrIlu0Preconditioner,
    BsrMatrix, BsrSpgemmPlan, BsrTriangularAnalysis, ChebyshevConfig, ChebyshevSmoother, CsrMatrix,
    DenseMatrix, DeviceVec, Diag, GmresConfig, GmresSolver, IterativeConfig, L1JacobiSmoother,
    MulticolorGsConfig, MulticolorGsSmoother, PcgSolver, Preconditioner, Transpose, Uplo, bsr_gram,
    bsr_spmm, bsr_spmv, bsr_sptrsv, csr_spmv, gpu_graph_coloring,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
    fn is_f64() -> bool;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn is_f64() -> bool {
        false
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
    fn from_f64_lossy(v: f64) -> Self {
        v
    }
    fn is_f64() -> bool {
        true
    }
}

fn median_secs(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

fn sync_device<R: Runtime>(client: &ComputeClient<R>) {
    cubecl::future::block_on(client.sync()).expect("device sync failed");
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

fn build_poisson_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(4.0));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_poisson_3d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let n = g * g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i32);
    let g2 = g * g;
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let u = z * g2 + y * g + x;
                if z > 0 {
                    ci.push((u - g2) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y > 0 {
                    ci.push((u - g) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if x > 0 {
                    ci.push((u - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                ci.push(u as i32);
                vals.push(F::from_f64_lossy(6.0));
                if x + 1 < g {
                    ci.push((u + 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y + 1 < g {
                    ci.push((u + g) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if z + 1 < g {
                    ci.push((u + g2) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_block_2d_spd<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
    b: usize,
) -> BsrMatrix<R, F> {
    let mb = g * g;
    let b2 = b * b;
    let mut k_off = vec![F::from_f64_lossy(0.0); b2];
    let mut k_diag = vec![F::from_f64_lossy(0.0); b2];
    for r in 0..b {
        for c in 0..b {
            k_off[r * b + c] = if r == c {
                F::from_f64_lossy(-1.0)
            } else {
                F::from_f64_lossy(-0.15 / (b as f64))
            };
            k_diag[r * b + c] = if r == c {
                F::from_f64_lossy(4.6 + 0.2 * (r as f64))
            } else {
                F::from_f64_lossy(0.25 / (b as f64))
            };
        }
    }

    let mut rp = Vec::with_capacity(mb + 1);
    let mut ci = Vec::with_capacity(5 * mb);
    let mut vals = Vec::with_capacity(5 * mb * b2);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.extend_from_slice(&k_off);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.extend_from_slice(&k_off);
            }
            ci.push(u as i32);
            vals.extend_from_slice(&k_diag);
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.extend_from_slice(&k_off);
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.extend_from_slice(&k_off);
            }
            rp.push(ci.len() as i32);
        }
    }
    BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap()
}

fn build_block_2d_lower<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
    b: usize,
) -> BsrMatrix<R, F> {
    let mb = g * g;
    let b2 = b * b;
    let mut k_off = vec![F::from_f64_lossy(0.0); b2];
    let mut k_diag = vec![F::from_f64_lossy(0.0); b2];
    for r in 0..b {
        for c in 0..b {
            k_off[r * b + c] = if r == c {
                F::from_f64_lossy(-0.35)
            } else {
                F::from_f64_lossy(-0.05 / (b as f64))
            };
            k_diag[r * b + c] = if r == c {
                F::from_f64_lossy(2.2 + 0.1 * (r as f64))
            } else if c < r {
                F::from_f64_lossy(0.1 / (b as f64))
            } else {
                F::from_f64_lossy(0.0)
            };
        }
    }

    let mut rp = Vec::with_capacity(mb + 1);
    let mut ci = Vec::with_capacity(3 * mb);
    let mut vals = Vec::with_capacity(3 * mb * b2);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.extend_from_slice(&k_off);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.extend_from_slice(&k_off);
            }
            ci.push(u as i32);
            vals.extend_from_slice(&k_diag);
            rp.push(ci.len() as i32);
        }
    }
    BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap()
}

fn build_block_2d_nonsym<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
    b: usize,
    conv: f64,
) -> BsrMatrix<R, F> {
    let mb = g * g;
    let b2 = b * b;
    let make_blk = |w: f64, is_diag: bool| -> Vec<F> {
        let mut blk = vec![F::from_f64_lossy(0.0); b2];
        for r in 0..b {
            for c in 0..b {
                let v = if r == c {
                    w
                } else if is_diag {
                    if r < c { 0.35 } else { -0.15 }
                } else if r < c {
                    -0.08
                } else {
                    0.05
                };
                blk[r * b + c] = F::from_f64_lossy(v);
            }
        }
        blk
    };
    let k_s = make_blk(-1.0 - conv, false);
    let k_w = make_blk(-1.0 - 0.5 * conv, false);
    let k_d = make_blk(4.5 + 1.5 * conv, true);
    let k_e = make_blk(-1.0 + 0.5 * conv, false);
    let k_n = make_blk(-1.0 + conv, false);

    let mut rp = Vec::with_capacity(mb + 1);
    let mut ci = Vec::with_capacity(5 * mb);
    let mut vals = Vec::with_capacity(5 * mb * b2);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.extend_from_slice(&k_s);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.extend_from_slice(&k_w);
            }
            ci.push(u as i32);
            vals.extend_from_slice(&k_d);
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.extend_from_slice(&k_e);
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.extend_from_slice(&k_n);
            }
            rp.push(ci.len() as i32);
        }
    }
    BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap()
}

fn bench_bsr_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n--- [1] BSR Algebra & Preconditioners ({backend} {}) ---",
        F::NAME
    );
    let tol = if F::is_f64() { 1e-8 } else { 1e-4 };

    for &b_sz in &[3usize, 4usize] {
        // 1a. BSR SpMM on 256x256 block grid (mb=65,536, nnzb=326,656)
        let a256 = build_block_2d_spd::<R, F>(client, 256, b_sz);
        let n256 = a256.nrows();
        let nnz256 = a256.nnzb() * b_sz * b_sz;

        for &nrhs in &[8usize, 32usize] {
            let b_host: Vec<F> = (0..n256 * nrhs)
                .map(|i| F::from_f64_lossy(det_val(10 + i as u64)))
                .collect();
            let b_mat = DenseMatrix::from_col_major(client, n256, nrhs, &b_host).unwrap();
            let mut c_mat = DenseMatrix::<R, F>::zeros(client, n256, nrhs);

            for _ in 0..3 {
                bsr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &a256,
                    &b_mat,
                    F::new(0.0),
                    &mut c_mat,
                )
                .unwrap();
            }
            sync_device(client);

            let mut times = Vec::with_capacity(9);
            for _ in 0..9 {
                let t0 = Instant::now();
                bsr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &a256,
                    &b_mat,
                    F::new(0.0),
                    &mut c_mat,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let ms = median_secs(times) * 1e3;
            let gflops = (2.0 * (nnz256 as f64) * (nrhs as f64)) / (ms * 1e6);
            println!(
                "  bsr_spmm   b={b_sz} 256x256 nrhs={nrhs:<2} (n={n256:<6} nnz={nnz256:<7}): {ms:7.3} ms  ({gflops:6.1} GFLOP/s)"
            );
        }
        drop(a256);

        // 1b. BSR SpTRSV (Lower NonUnit) on 256x256 block grid
        let l256 = build_block_2d_lower::<R, F>(client, 256, b_sz);
        let analysis = BsrTriangularAnalysis::analyze_bsr(client, &l256, Uplo::Lower).unwrap();
        let rhs_host: Vec<F> = (0..n256)
            .map(|i| F::from_f64_lossy(det_val(50 + i as u64)))
            .collect();
        let rhs = DeviceVec::from_slice(client, &rhs_host);
        let mut x = DeviceVec::<R, F>::zeros(client, n256);
        for _ in 0..3 {
            bsr_sptrsv(client, &analysis, Diag::NonUnit, &l256, &rhs, &mut x).unwrap();
        }
        sync_device(client);
        let mut times = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            bsr_sptrsv(client, &analysis, Diag::NonUnit, &l256, &rhs, &mut x).unwrap();
            sync_device(client);
            times.push(t0.elapsed().as_secs_f64());
        }
        let ms = median_secs(times) * 1e3;
        println!(
            "  bsr_sptrsv b={b_sz} 256x256 Lower NonUnit (levels={:<3}): {ms:7.3} ms",
            analysis.num_levels()
        );
        drop(analysis);
        drop(l256);

        // 1c. BSR-IC(0) refactorize + PCG on 128x128 block grid
        let a128 = build_block_2d_spd::<R, F>(client, 128, b_sz);
        let n128 = a128.nrows();
        let x_true = DeviceVec::from_slice(
            client,
            &(0..n128)
                .map(|i| F::from_f64_lossy(det_val(100 + i as u64)))
                .collect::<Vec<_>>(),
        );
        let mut b128 = DeviceVec::<R, F>::zeros(client, n128);
        bsr_spmv(client, F::new(1.0), &a128, &x_true, F::new(0.0), &mut b128).unwrap();

        let mut bsr_ic0 = BsrIc0Preconditioner::from_bsr(client, &a128).unwrap();
        sync_device(client);
        let mut ref_times = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            bsr_ic0.refactorize(client, &a128).unwrap();
            sync_device(client);
            ref_times.push(t0.elapsed().as_secs_f64());
        }
        let ref_ms = median_secs(ref_times) * 1e3;

        let pcg_cfg = IterativeConfig {
            max_iters: 500,
            rtol: tol,
            atol: 0.0,
            check_interval: 5,
        };
        let mut pcg = PcgSolver::<R, F>::new(client, n128);
        let mut x_sol = DeviceVec::<R, F>::zeros(client, n128);
        // Warmup
        let _ = pcg
            .solve(client, &a128, &bsr_ic0, &b128, &mut x_sol, &pcg_cfg)
            .unwrap();
        sync_device(client);
        let mut solve_times = Vec::with_capacity(5);
        let mut iters = 0;
        for _ in 0..5 {
            x_sol = DeviceVec::<R, F>::zeros(client, n128);
            sync_device(client);
            let t0 = Instant::now();
            let rep = pcg
                .solve(client, &a128, &bsr_ic0, &b128, &mut x_sol, &pcg_cfg)
                .unwrap();
            sync_device(client);
            iters = rep.iterations;
            assert!(rep.converged, "BSR-IC(0) PCG did not converge");
            solve_times.push(t0.elapsed().as_secs_f64());
        }
        let solve_ms = median_secs(solve_times) * 1e3;
        println!(
            "  bsr_ic0    b={b_sz} 128x128 (n={n128:<5}): refactor={ref_ms:7.3} ms | PCG={solve_ms:7.3} ms ({iters} iters)"
        );
        drop(bsr_ic0);

        // 1d. BSR-ILU(0) refactorize + GMRES(30) on 128x128 non-symmetric grid
        let a_ns = build_block_2d_nonsym::<R, F>(client, 128, b_sz, 0.35);
        let mut b_ns = DeviceVec::<R, F>::zeros(client, n128);
        bsr_spmv(client, F::new(1.0), &a_ns, &x_true, F::new(0.0), &mut b_ns).unwrap();
        let mut bsr_ilu0 = BsrIlu0Preconditioner::from_bsr(client, &a_ns).unwrap();
        sync_device(client);
        let mut ilu_ref_times = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            bsr_ilu0.refactorize(client, &a_ns).unwrap();
            sync_device(client);
            ilu_ref_times.push(t0.elapsed().as_secs_f64());
        }
        let ilu_ref_ms = median_secs(ilu_ref_times) * 1e3;

        let gmres_cfg = GmresConfig {
            restart: 30,
            max_iters: 300,
            rtol: tol,
            atol: 0.0,
            reorthogonalize: true,
        };
        let mut gmres = GmresSolver::<R, F>::new(client, n128, 30);
        let mut xg = DeviceVec::<R, F>::zeros(client, n128);
        let _ = gmres
            .solve(client, &a_ns, &bsr_ilu0, &b_ns, &mut xg, &gmres_cfg)
            .unwrap();
        sync_device(client);
        let mut g_times = Vec::with_capacity(5);
        let mut g_iters = 0;
        for _ in 0..5 {
            xg = DeviceVec::<R, F>::zeros(client, n128);
            sync_device(client);
            let t0 = Instant::now();
            let rep = gmres
                .solve(client, &a_ns, &bsr_ilu0, &b_ns, &mut xg, &gmres_cfg)
                .unwrap();
            sync_device(client);
            g_iters = rep.iterations;
            assert!(rep.converged, "BSR-ILU(0) GMRES did not converge");
            g_times.push(t0.elapsed().as_secs_f64());
        }
        let g_ms = median_secs(g_times) * 1e3;
        println!(
            "  bsr_ilu0   b={b_sz} 128x128 (n={n128:<5}): refactor={ilu_ref_ms:7.3} ms | GMRES(30)={g_ms:7.3} ms ({g_iters} iters)"
        );
        drop(bsr_ilu0);

        // 1e. BSR SpGEMM numeric (plan reuse) & bsr_gram on 128x128
        let plan = BsrSpgemmPlan::analyze(client, &a128, &a128).unwrap();
        let mut c_bsr = plan.compute(client, &a128, &a128).unwrap();
        sync_device(client);
        let mut spg_times = Vec::with_capacity(7);
        for _ in 0..7 {
            let t0 = Instant::now();
            plan.update_values(client, &a128, &a128, &mut c_bsr)
                .unwrap();
            sync_device(client);
            spg_times.push(t0.elapsed().as_secs_f64());
        }
        let spg_ms = median_secs(spg_times) * 1e3;

        let t0 = Instant::now();
        let _gram = bsr_gram(client, &a_ns).unwrap();
        sync_device(client);
        let gram_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "  bsr_spgemm b={b_sz} 128x128 (C nnzb={:<6}): numeric={spg_ms:7.3} ms | bsr_gram(full)={gram_ms:7.3} ms",
            c_bsr.nnzb()
        );
    }
}

fn bench_smoothers_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n--- [2] GPU-Native Smoothers on 512x512 2D Poisson ({backend} {}) ---",
        F::NAME
    );
    let a = build_poisson_2d::<R, F>(client, 512);
    let n = a.nrows();
    let b = DeviceVec::from_slice(
        client,
        &(0..n)
            .map(|i| F::from_f64_lossy(det_val(200 + i as u64)))
            .collect::<Vec<_>>(),
    );
    let mut x = DeviceVec::<R, F>::zeros(client, n);

    // Warm up JIT for graph coloring
    let _ = gpu_graph_coloring(client, &a).unwrap();
    sync_device(client);
    let mut color_times = Vec::with_capacity(5);
    let mut num_colors = 0;
    for _ in 0..5 {
        let t0 = Instant::now();
        let coloring = gpu_graph_coloring(client, &a).unwrap();
        sync_device(client);
        num_colors = coloring.num_colors();
        color_times.push(t0.elapsed().as_secs_f64());
    }
    let color_ms = median_secs(color_times) * 1e3;
    println!("  gpu_graph_coloring 512x512 (n={n}): {color_ms:7.3} ms ({num_colors} colors)");

    let l1 = L1JacobiSmoother::from_csr(client, &a).unwrap();
    let cheb = ChebyshevSmoother::from_csr_with_config(
        client,
        &a,
        ChebyshevConfig {
            degree: 3,
            ..ChebyshevConfig::default()
        },
    )
    .unwrap();
    let mcgs = MulticolorGsSmoother::from_csr_with_config(
        client,
        &a,
        MulticolorGsConfig {
            omega: 1.0,
            apply_sweeps: 1,
            symmetric_apply: true,
        },
    )
    .unwrap();

    for (name, p) in [
        ("L1Jacobi (1 sweep)      ", &l1 as &dyn Preconditioner<R, F>),
        (
            "Chebyshev (deg 3)       ",
            &cheb as &dyn Preconditioner<R, F>,
        ),
        (
            "MulticolorGs (sym sweep)",
            &mcgs as &dyn Preconditioner<R, F>,
        ),
    ] {
        for _ in 0..3 {
            p.apply(client, &b, &mut x).unwrap();
        }
        sync_device(client);
        let mut times = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            p.apply(client, &b, &mut x).unwrap();
            sync_device(client);
            times.push(t0.elapsed().as_secs_f64());
        }
        let ms = median_secs(times) * 1e3;
        println!("  {name}: {ms:7.3} ms/apply");
    }
}

fn bench_amg_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n--- [3] Algebraic Multigrid (AMG) Preconditioned PCG ({backend} {}) ---",
        F::NAME
    );
    let tol = if F::is_f64() { 1e-8 } else { 1e-4 };
    let pcg_cfg = IterativeConfig {
        max_iters: 200,
        rtol: tol,
        atol: 0.0,
        check_interval: 2,
    };

    // Warm up CubeCL JIT for SA-AMG and Classical PMIS setup kernels on a tiny 32x32 grid.
    {
        let a_warm = build_poisson_2d::<R, F>(client, 32);
        let mut sa_w = AmgPreconditioner::from_csr(client, &a_warm).unwrap();
        sa_w.refactorize(client, &a_warm).unwrap();
        let _cl_w =
            AmgPreconditioner::from_csr_with_config(client, &a_warm, AmgConfig::classical())
                .unwrap();
        let _mc_w = AmgPreconditioner::from_csr_with_config(
            client,
            &a_warm,
            AmgConfig {
                smoother: AmgSmootherKind::MulticolorGs { omega: 1.0 },
                ..AmgConfig::smoothed_aggregation()
            },
        )
        .unwrap();
        sync_device(client);
    }

    // 3a. 2D Poisson mesh-independence scaling: 256^2, 512^2, 768^2
    for &g in &[256usize, 512, 768] {
        let a = build_poisson_2d::<R, F>(client, g);
        let n = a.nrows();
        let x_true = DeviceVec::from_slice(
            client,
            &(0..n)
                .map(|i| F::from_f64_lossy(det_val(300 + i as u64)))
                .collect::<Vec<_>>(),
        );
        let mut b = DeviceVec::<R, F>::zeros(client, n);
        csr_spmv(client, F::new(1.0), &a, &x_true, F::new(0.0), &mut b).unwrap();
        sync_device(client);

        // SA-AMG (Chebyshev V-cycle)
        let t0 = Instant::now();
        let mut sa = AmgPreconditioner::from_csr(client, &a).unwrap();
        sync_device(client);
        let setup_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t0 = Instant::now();
        sa.refactorize(client, &a).unwrap();
        sync_device(client);
        let ref_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut pcg = PcgSolver::<R, F>::new(client, n);
        let mut x = DeviceVec::<R, F>::zeros(client, n);
        // Warmup
        let _ = pcg.solve(client, &a, &sa, &b, &mut x, &pcg_cfg).unwrap();
        sync_device(client);

        let mut times = Vec::with_capacity(5);
        let mut iters = 0;
        for _ in 0..5 {
            x = DeviceVec::<R, F>::zeros(client, n);
            sync_device(client);
            let t0 = Instant::now();
            let rep = pcg.solve(client, &a, &sa, &b, &mut x, &pcg_cfg).unwrap();
            sync_device(client);
            assert!(rep.converged, "SA-AMG 2D {g}x{g} did not converge");
            iters = rep.iterations;
            times.push(t0.elapsed().as_secs_f64());
        }
        let solve_ms = median_secs(times) * 1e3;
        println!(
            "  SA-AMG   2D {g}x{g} (n={n:<6}, L={}, oc={:.2}): setup={setup_ms:7.2} ms | ref={ref_ms:6.2} ms | PCG={solve_ms:7.3} ms ({iters:2} iters)",
            sa.num_levels(),
            sa.stats().operator_complexity
        );
        drop(sa);

        // Classical PMIS AMG on 256^2 and 512^2
        if g <= 512 {
            let t0 = Instant::now();
            let cl = AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::classical())
                .unwrap();
            sync_device(client);
            let cl_setup_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut xc = DeviceVec::<R, F>::zeros(client, n);
            let _ = pcg.solve(client, &a, &cl, &b, &mut xc, &pcg_cfg).unwrap();
            sync_device(client);
            let mut cl_times = Vec::with_capacity(5);
            let mut cl_iters = 0;
            for _ in 0..5 {
                xc = DeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let rep = pcg.solve(client, &a, &cl, &b, &mut xc, &pcg_cfg).unwrap();
                sync_device(client);
                assert!(rep.converged, "Classical AMG 2D {g}x{g} did not converge");
                cl_iters = rep.iterations;
                cl_times.push(t0.elapsed().as_secs_f64());
            }
            let cl_ms = median_secs(cl_times) * 1e3;
            println!(
                "  PMIS-AMG 2D {g}x{g} (n={n:<6}, L={}, oc={:.2}): setup={cl_setup_ms:7.2} ms | PCG={cl_ms:7.3} ms ({cl_iters:2} iters)",
                cl.num_levels(),
                cl.stats().operator_complexity
            );
        }
    }

    // 3b. 3D Poisson: 48^3 (110,592) and 64^3 (262,144)
    for &g in &[48usize, 64] {
        let a = build_poisson_3d::<R, F>(client, g);
        let n = a.nrows();
        let x_true = DeviceVec::from_slice(
            client,
            &(0..n)
                .map(|i| F::from_f64_lossy(det_val(400 + i as u64)))
                .collect::<Vec<_>>(),
        );
        let mut b = DeviceVec::<R, F>::zeros(client, n);
        csr_spmv(client, F::new(1.0), &a, &x_true, F::new(0.0), &mut b).unwrap();
        sync_device(client);

        for (label, smoother) in [
            (
                "SA-AMG(Cheb)",
                AmgSmootherKind::Chebyshev {
                    degree: 2,
                    lower_ratio: 0.08,
                },
            ),
            ("SA-AMG(MCGS)", AmgSmootherKind::MulticolorGs { omega: 1.0 }),
        ] {
            let cfg = AmgConfig {
                smoother,
                ..AmgConfig::smoothed_aggregation()
            };
            let t0 = Instant::now();
            let amg = AmgPreconditioner::from_csr_with_config(client, &a, cfg).unwrap();
            sync_device(client);
            let setup_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut pcg = PcgSolver::<R, F>::new(client, n);
            let mut x = DeviceVec::<R, F>::zeros(client, n);
            let _ = pcg.solve(client, &a, &amg, &b, &mut x, &pcg_cfg).unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(5);
            let mut iters = 0;
            for _ in 0..5 {
                x = DeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let rep = pcg.solve(client, &a, &amg, &b, &mut x, &pcg_cfg).unwrap();
                sync_device(client);
                assert!(rep.converged, "{label} 3D {g}^3 did not converge");
                iters = rep.iterations;
                times.push(t0.elapsed().as_secs_f64());
            }
            let solve_ms = median_secs(times) * 1e3;
            println!(
                "  {label} 3D {g}^3 (n={n:<6}, L={}, oc={:.2}): setup={setup_ms:7.2} ms | PCG={solve_ms:7.3} ms ({iters:2} iters)",
                amg.num_levels(),
                amg.stats().operator_complexity
            );
        }
    }
}

fn run_all<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    bench_bsr_suite::<R, F>(client, backend);
    bench_smoothers_suite::<R, F>(client, backend);
    bench_amg_suite::<R, F>(client, backend);
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
        run_all::<cubecl::cuda::CudaRuntime, f64>(&client, "cuda");
        client.memory_cleanup();
        run_all::<cubecl::cuda::CudaRuntime, f32>(&client, "cuda");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let client = cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::default());
        run_all::<cubecl::wgpu::WgpuRuntime, f64>(&client, "wgpu-spirv");
        client.memory_cleanup();
        run_all::<cubecl::wgpu::WgpuRuntime, f32>(&client, "wgpu-spirv");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let client = cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::default());
        run_all::<cubecl::wgpu::WgpuRuntime, f32>(&client, "wgpu");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!("Enable --features cuda, --features wgpu-spirv, or --features wgpu");
    }
}
