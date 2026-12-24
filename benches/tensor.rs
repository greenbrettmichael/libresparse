//! GPU Tensor Decomposition Benchmark Suite:
//! `DenseTensor` (`unfold`, `ttm`), `mttkrp`, Tucker (`hosvd`, `hosvd` + `rsvd`, `tucker_hooi`),
//! `cp_als`, and Tensor-Train (`tt_svd`, `tt_round`).
//!
//! Run across backends:
//! - `cargo bench --bench tensor --features cuda`
//! - `cargo bench --bench tensor --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench tensor --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    Backend, CpConfig, CpInit, DenseMatrix, DenseTensor, Scalar, Transpose, TtConfig, TuckerConfig,
    cp_als, hosvd_with_config, mttkrp, tt_round, tt_svd, tucker_hooi,
};

trait BenchFloat: Scalar {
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

/// Build a low-rank 3D Kruskal tensor (`n x n x n`, rank `r`) + small noise directly on GPU
/// by uploading factors and calling `CpDecomposition`-style GPU reconstruction or Tucker core TTM.
fn build_low_rank_3d<R: Backend, F: BenchFloat>(
    client: &ComputeClient<R>,
    n: usize,
    rank: usize,
    noise_level: f64,
) -> DenseTensor<R, F> {
    let mut st = 0x517C_C1B7_2722_0A95u64;
    let core_len = rank * rank * rank;
    let core_vals: Vec<F> = (0..core_len)
        .map(|_| F::from_f64_lossy(lcg(&mut st)))
        .collect();
    let core = DenseTensor::<R, F>::from_slice(client, &[rank, rank, rank], &core_vals).unwrap();
    let mut cur = core;
    for mode in 0..3 {
        let mut u = vec![F::from_f64_lossy(0.0); n * rank];
        for col in 0..rank {
            for row in 0..n {
                let x = (row as f64) / (n as f64);
                let freq = (col + 1) as f64;
                let v = if mode % 2 == 0 {
                    (std::f64::consts::PI * freq * x).sin()
                } else {
                    (std::f64::consts::PI * freq * x).cos()
                };
                u[row + col * n] = F::from_f64_lossy(v + 0.05 * lcg(&mut st));
            }
        }
        let u_dev = DenseMatrix::from_col_major(client, n, rank, &u).unwrap();
        cur = cur.ttm(client, mode, &u_dev, Transpose::NoTrans).unwrap();
    }
    if noise_level > 0.0 {
        let mut host = cur.to_vec(client).unwrap();
        let mut st_n = 0xDEAD_BEEF_1234_5678u64;
        for v in &mut host {
            let cur_v = num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0);
            *v = F::from_f64_lossy(cur_v + noise_level * lcg(&mut st_n));
        }
        DenseTensor::from_slice(client, &[n, n, n], &host).unwrap()
    } else {
        cur
    }
}

/// Build a smooth 4D function tensor of shape `[n, n, n, n]`:
/// `f(x0, x1, x2, x3) = sin(x0 + 2*x1 + 0.5*x2 + x3) + cos(x0 - x1 + 0.3*x2 + 1.2*x3) + 0.25*exp(-((x0-0.5)^2+(x1-0.5)^2+(x2-0.5)^2+(x3-0.5)^2))`.
fn build_smooth_4d<R: Backend, F: BenchFloat>(
    client: &ComputeClient<R>,
    n: usize,
) -> DenseTensor<R, F> {
    let total = n * n * n * n;
    let mut host = Vec::with_capacity(total);
    let inv = 1.0 / ((n - 1).max(1) as f64);
    for i3 in 0..n {
        let x3 = i3 as f64 * inv;
        let d3 = (x3 - 0.5) * (x3 - 0.5);
        for i2 in 0..n {
            let x2 = i2 as f64 * inv;
            let d2 = (x2 - 0.5) * (x2 - 0.5);
            for i1 in 0..n {
                let x1 = i1 as f64 * inv;
                let d1 = (x1 - 0.5) * (x1 - 0.5);
                for i0 in 0..n {
                    let x0 = i0 as f64 * inv;
                    let d0 = (x0 - 0.5) * (x0 - 0.5);
                    let val = (x0 + 2.0 * x1 + 0.5 * x2 + x3).sin()
                        + (x0 - x1 + 0.3 * x2 + 1.2 * x3).cos()
                        + 0.25 * (-(d0 + d1 + d2 + d3)).exp();
                    host.push(F::from_f64_lossy(val));
                }
            }
        }
    }
    DenseTensor::from_slice(client, &[n, n, n, n], &host).unwrap()
}

fn run_suite<R: Backend, F: BenchFloat>(backend_label: &str, client: &ComputeClient<R>) {
    println!("\n======================================================================");
    println!(
        "  Tensor Decomposition Benchmarks — {backend_label} ({})",
        F::NAME
    );
    println!("======================================================================");

    // -----------------------------------------------------------------------
    // 1. 3D Tensor Primitives (unfold, TTM, MTTKRP) & Tucker / CP-ALS
    // -----------------------------------------------------------------------
    for &n in &[64usize, 128usize] {
        let rank = 8usize;
        let x = build_low_rank_3d::<R, F>(client, n, rank, 1e-3);
        let bytes = (x.numel() * core::mem::size_of::<F>()) as f64;
        println!(
            "\n--- 3D Tensor [{n}, {n}, {n}] ({:.2} MB, true multilinear rank [{rank},{rank},{rank}]) ---",
            bytes / (1024.0 * 1024.0)
        );

        let iters = if n <= 64 { 10 } else { 5 };
        for mode in 0..3 {
            let ms = bench_gpu(client, 2, iters, || {
                let _ = x.unfold(client, mode).unwrap();
            });
            let bw_gbs = (2.0 * bytes) / (ms * 1e-3) / 1e9;
            println!("  unfold(mode={mode})             : {ms:8.3} ms  ({bw_gbs:6.1} GB/s)");
        }

        let mut st = 0x1234_5678u64;
        let m_host: Vec<F> = (0..n * 16)
            .map(|_| F::from_f64_lossy(lcg(&mut st)))
            .collect();
        let m_dev = DenseMatrix::from_col_major(client, n, 16, &m_host).unwrap();
        for mode in 0..3 {
            let ms = bench_gpu(client, 2, iters, || {
                let _ = x.ttm(client, mode, &m_dev, Transpose::Trans).unwrap();
            });
            println!("  ttm(mode={mode}, {n}->16, Trans) : {ms:8.3} ms");
        }

        let factors_mttkrp: Vec<DenseMatrix<R, F>> = (0..3)
            .map(|_| {
                let f: Vec<F> = (0..n * 16)
                    .map(|_| F::from_f64_lossy(lcg(&mut st)))
                    .collect();
                DenseMatrix::from_col_major(client, n, 16, &f).unwrap()
            })
            .collect();
        for mode in 0..3 {
            let ms = bench_gpu(client, 2, iters, || {
                let _ = mttkrp(client, &x, &factors_mttkrp, mode).unwrap();
            });
            println!("  mttkrp(mode={mode}, R=16)       : {ms:8.3} ms");
        }

        // ST-HOSVD (exact SVD)
        let cfg_exact = TuckerConfig::new(vec![rank, rank, rank]);
        let td_exact = hosvd_with_config(client, &x, &cfg_exact).unwrap();
        let err_exact = x
            .relative_error(client, &td_exact.reconstruct(client).unwrap())
            .unwrap();
        let ms_hosvd = bench_gpu(client, 1, 3, || {
            let _ = hosvd_with_config(client, &x, &cfg_exact).unwrap();
        });
        println!(
            "  hosvd(exact SVD, r={rank})       : {ms_hosvd:8.3} ms  rel_err={err_exact:.2e}  ratio={:.1}x",
            td_exact.compression_ratio()
        );

        // ST-HOSVD (rSVD)
        let cfg_rsvd = TuckerConfig::new(vec![rank, rank, rank]).with_rsvd(true);
        let td_rsvd = hosvd_with_config(client, &x, &cfg_rsvd).unwrap();
        let err_rsvd = x
            .relative_error(client, &td_rsvd.reconstruct(client).unwrap())
            .unwrap();
        let ms_rsvd = bench_gpu(client, 1, 3, || {
            let _ = hosvd_with_config(client, &x, &cfg_rsvd).unwrap();
        });
        println!(
            "  hosvd(rSVD, r={rank})            : {ms_rsvd:8.3} ms  rel_err={err_rsvd:.2e}  ratio={:.1}x",
            td_rsvd.compression_ratio()
        );

        // HOOI (5 sweeps)
        let cfg_hooi = TuckerConfig::new(vec![rank, rank, rank])
            .with_max_iters(5)
            .with_tol(1e-12);
        let td_hooi = tucker_hooi(client, &x, &cfg_hooi).unwrap();
        let err_hooi = x
            .relative_error(client, &td_hooi.reconstruct(client).unwrap())
            .unwrap();
        let ms_hooi = bench_gpu(client, 1, 3, || {
            let _ = tucker_hooi(client, &x, &cfg_hooi).unwrap();
        });
        println!(
            "  tucker_hooi(5 sweeps, r={rank})  : {ms_hooi:8.3} ms  rel_err={err_hooi:.2e}  iters={}",
            td_hooi.iterations
        );

        // CP-ALS (20 sweeps, R = 8)
        let cfg_cp = CpConfig::new(rank)
            .with_init(CpInit::Random)
            .with_max_iters(20)
            .with_tol(1e-12);
        let cp_res = cp_als(client, &x, &cfg_cp).unwrap();
        let ms_cp = bench_gpu(client, 1, 3, || {
            let _ = cp_als(client, &x, &cfg_cp).unwrap();
        });
        println!(
            "  cp_als(20 sweeps, R={rank})      : {ms_cp:8.3} ms  ({:6.3} ms/sweep)  fit={:.5}",
            ms_cp / (cp_res.iterations.max(1) as f64),
            cp_res.fit
        );
    }

    // -----------------------------------------------------------------------
    // 2. Tensor-Train SVD & Rounding on Smooth 4D Function Tensors
    // -----------------------------------------------------------------------
    for &n4 in &[16usize, 32usize] {
        let x4 = build_smooth_4d::<R, F>(client, n4);
        let bytes = (x4.numel() * core::mem::size_of::<F>()) as f64;
        println!(
            "\n--- 4D Smooth Tensor [{n4}, {n4}, {n4}, {n4}] ({:.2} MB) ---",
            bytes / (1024.0 * 1024.0)
        );

        let tt_tol = if core::mem::size_of::<F>() == 8 {
            1e-6
        } else {
            1e-4
        };
        let cfg_tt = TtConfig::with_rel_tol(tt_tol);
        let tt = tt_svd(client, &x4, &cfg_tt).unwrap();
        let rec = tt.reconstruct(client).unwrap();
        let rel_err = x4.relative_error(client, &rec).unwrap();
        let ms_tt = bench_gpu(client, 1, 3, || {
            let _ = tt_svd(client, &x4, &cfg_tt).unwrap();
        });
        println!(
            "  tt_svd(tol={tt_tol:.0e})          : {ms_tt:8.3} ms  ranks={:?}  ratio={:.1}x  rel_err={rel_err:.2e}",
            tt.ranks(),
            tt.compression_ratio()
        );

        let cfg_round = TtConfig::with_rel_tol(1e-3);
        let tt_r = tt_round(client, &tt, &cfg_round).unwrap();
        let ms_round = bench_gpu(client, 1, 5, || {
            let _ = tt_round(client, &tt, &cfg_round).unwrap();
        });
        println!(
            "  tt_round(tol=1e-3)          : {ms_round:8.3} ms  ranks={:?}  ratio={:.1}x",
            tt_r.ranks(),
            tt_r.compression_ratio()
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        use libresparse::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::new(0));
        run_suite::<CudaRuntime, f64>("CUDA", &client);
        run_suite::<CudaRuntime, f32>("CUDA", &client);
    }

    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    {
        use libresparse::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        #[cfg(feature = "wgpu-spirv")]
        run_suite::<WgpuRuntime, f64>("WGPU-SPIRV", &client);
        run_suite::<WgpuRuntime, f32>("WGPU", &client);
    }
}
