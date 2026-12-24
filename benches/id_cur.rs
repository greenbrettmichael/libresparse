//! GPU Interpolative Decomposition (ID) & CUR Decomposition Benchmark Suite.
//!
//! Workloads:
//! 1. Square smooth RBF kernel matrices (`1024 x 1024`, `k = 32` and `2048 x 2048`, `k = 64`):
//!    - Column ID (`Direct` vs `Randomized`, `q = 0` & `q = 2`)
//!    - Row ID (`Randomized`, `q = 2`)
//!    - CUR (`LeastSquares` vs `Intersection`, `Direct` vs `Randomized`)
//!    - Reference `rsvd_dense` latency & relative Frobenius accuracy
//! 2. Large rectangular low-rank + noise matrix (`4096 x 2048`, `k = 64`):
//!    - Randomized Column ID, Randomized Row ID, Randomized CUR (`LeastSquares` & `Intersection`)
//!    - Fast low-rank `CurDecomposition::apply` vs full dense `gemv`
//!
//! Run across backends:
//! - `cargo bench --bench id_cur --features cuda`
//! - `cargo bench --bench id_cur --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench id_cur --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    Backend, CurConfig, CurCoreMethod, DenseMatrix, DeviceVec, IdConfig, IdMethod, IdSide,
    RsvdConfig, Scalar, Transpose, cur_decomp, gemv, interpolative_decomp, rsvd_dense,
};

trait BenchFloat: Scalar {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
    fn to_f64_lossy(self) -> f64;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn to_f64_lossy(self) -> f64 {
        self as f64
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
    fn from_f64_lossy(v: f64) -> Self {
        v
    }
    fn to_f64_lossy(self) -> f64 {
        self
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

fn build_rbf_matrix<F: BenchFloat>(m: usize, n: usize, dim: usize, sigma: f64) -> Vec<F> {
    let mut st = 0x517C_C1B7_2722_0A95u64;
    let mut rows = vec![0.0f64; m * dim];
    let mut cols = vec![0.0f64; n * dim];
    for v in &mut rows {
        *v = lcg(&mut st);
    }
    for v in &mut cols {
        *v = lcg(&mut st);
    }
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut a = vec![F::from_f64_lossy(0.0); m * n];
    for j in 0..n {
        let pj = &cols[j * dim..(j + 1) * dim];
        for i in 0..m {
            let pi = &rows[i * dim..(i + 1) * dim];
            let mut d2 = 0.0;
            for d in 0..dim {
                let diff = pi[d] - pj[d];
                d2 += diff * diff;
            }
            a[i + j * m] = F::from_f64_lossy((-d2 * inv_2s2).exp());
        }
    }
    a
}

fn frob_rel_err<F: BenchFloat>(a: &[F], b: &[F]) -> f64 {
    let mut diff_sq = 0.0;
    let mut ref_sq = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x.to_f64_lossy();
        let yf = y.to_f64_lossy();
        let d = xf - yf;
        diff_sq += d * d;
        ref_sq += xf * xf;
    }
    (diff_sq / ref_sq.max(1e-30)).sqrt()
}

fn run_suite<R: Backend, F: BenchFloat>(backend_name: &str, client: &ComputeClient<R>) {
    println!(
        "\n==================== ID & CUR Benchmark ({backend_name}, {}) ====================",
        F::NAME
    );

    // 1. 1024x1024 RBF kernel (k = 32): Direct vs Randomized ID & CUR vs RSVD
    {
        let (m, n, k) = (1024usize, 1024usize, 32usize);
        let a_host = build_rbf_matrix::<F>(m, n, 3, 1.0);
        let a_dev = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();

        let id_dir_cfg = IdConfig::direct(k);
        let id_rand_q0 = IdConfig::new(k).with_oversampling(10).with_power_iters(0);
        let id_rand_q2 = IdConfig::new(k).with_oversampling(10).with_power_iters(2);
        let id_row_q2 = IdConfig::new(k)
            .with_side(IdSide::Row)
            .with_oversampling(10)
            .with_power_iters(2);
        let cur_dir_ls = CurConfig::direct(k).with_core_method(CurCoreMethod::LeastSquares);
        let cur_rand_ls = CurConfig::new(k)
            .with_oversampling(10)
            .with_power_iters(2)
            .with_core_method(CurCoreMethod::LeastSquares);
        let cur_rand_ix = CurConfig::new(k)
            .with_oversampling(10)
            .with_power_iters(2)
            .with_core_method(CurCoreMethod::Intersection);
        let rsvd_cfg = RsvdConfig {
            rank: k,
            oversampling: 10,
            power_iters: 2,
            seed: 0x1234,
        };

        let ms_id_dir = bench_gpu(client, 1, 3, || {
            let _ = interpolative_decomp(client, &a_dev, &id_dir_cfg).unwrap();
        });
        let ms_id_q0 = bench_gpu(client, 1, 5, || {
            let _ = interpolative_decomp(client, &a_dev, &id_rand_q0).unwrap();
        });
        let ms_id_q2 = bench_gpu(client, 1, 5, || {
            let _ = interpolative_decomp(client, &a_dev, &id_rand_q2).unwrap();
        });
        let ms_id_row = bench_gpu(client, 1, 5, || {
            let _ = interpolative_decomp(client, &a_dev, &id_row_q2).unwrap();
        });
        let ms_cur_dir_ls = bench_gpu(client, 1, 3, || {
            let _ = cur_decomp(client, &a_dev, &cur_dir_ls).unwrap();
        });
        let ms_cur_rand_ls = bench_gpu(client, 1, 5, || {
            let _ = cur_decomp(client, &a_dev, &cur_rand_ls).unwrap();
        });
        let ms_cur_rand_ix = bench_gpu(client, 1, 5, || {
            let _ = cur_decomp(client, &a_dev, &cur_rand_ix).unwrap();
        });
        let ms_rsvd = bench_gpu(client, 1, 5, || {
            let _ = rsvd_dense(client, &a_dev, &rsvd_cfg).unwrap();
        });

        let err_id_dir = frob_rel_err(
            &a_host,
            &interpolative_decomp(client, &a_dev, &id_dir_cfg)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );
        let err_id_q0 = frob_rel_err(
            &a_host,
            &interpolative_decomp(client, &a_dev, &id_rand_q0)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );
        let err_id_q2 = frob_rel_err(
            &a_host,
            &interpolative_decomp(client, &a_dev, &id_rand_q2)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );
        let err_id_row = frob_rel_err(
            &a_host,
            &interpolative_decomp(client, &a_dev, &id_row_q2)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );
        let err_cur_dir_ls = frob_rel_err(
            &a_host,
            &cur_decomp(client, &a_dev, &cur_dir_ls)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );
        let err_cur_rand_ls = frob_rel_err(
            &a_host,
            &cur_decomp(client, &a_dev, &cur_rand_ls)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );
        let err_cur_rand_ix = frob_rel_err(
            &a_host,
            &cur_decomp(client, &a_dev, &cur_rand_ix)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );

        println!("[1024x1024 RBF, k=32]");
        println!("  ID  (Direct, Column)       : {ms_id_dir:8.3} ms | rel_err={err_id_dir:.3e}");
        println!("  ID  (Rand q=0, Column)     : {ms_id_q0:8.3} ms | rel_err={err_id_q0:.3e}");
        println!("  ID  (Rand q=2, Column)     : {ms_id_q2:8.3} ms | rel_err={err_id_q2:.3e}");
        println!("  ID  (Rand q=2, Row)        : {ms_id_row:8.3} ms | rel_err={err_id_row:.3e}");
        println!(
            "  CUR (Direct, LeastSquares) : {ms_cur_dir_ls:8.3} ms | rel_err={err_cur_dir_ls:.3e}"
        );
        println!(
            "  CUR (Rand q=2, LeastSq)    : {ms_cur_rand_ls:8.3} ms | rel_err={err_cur_rand_ls:.3e}"
        );
        println!(
            "  CUR (Rand q=2, Intersect)  : {ms_cur_rand_ix:8.3} ms | rel_err={err_cur_rand_ix:.3e}"
        );
        println!("  RSVD (q=2, reference)      : {ms_rsvd:8.3} ms");
    }

    // 2. 2048x2048 RBF kernel (k = 64): Randomized ID, CUR, RSVD
    {
        let (m, n, k) = (2048usize, 2048usize, 64usize);
        let a_host = build_rbf_matrix::<F>(m, n, 3, 1.0);
        let a_dev = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();

        let id_q0 = IdConfig::new(k).with_oversampling(10).with_power_iters(0);
        let id_q2 = IdConfig::new(k).with_oversampling(10).with_power_iters(2);
        let id_row_q2 = IdConfig::new(k)
            .with_side(IdSide::Row)
            .with_oversampling(10)
            .with_power_iters(2);
        let cur_ls = CurConfig::new(k)
            .with_oversampling(10)
            .with_power_iters(2)
            .with_core_method(CurCoreMethod::LeastSquares);
        let cur_ix = CurConfig::new(k)
            .with_oversampling(10)
            .with_power_iters(2)
            .with_core_method(CurCoreMethod::Intersection);
        let rsvd_cfg = RsvdConfig {
            rank: k,
            oversampling: 10,
            power_iters: 2,
            seed: 0x1234,
        };

        let ms_id_q0 = bench_gpu(client, 1, 5, || {
            let _ = interpolative_decomp(client, &a_dev, &id_q0).unwrap();
        });
        let ms_id_q2 = bench_gpu(client, 1, 5, || {
            let _ = interpolative_decomp(client, &a_dev, &id_q2).unwrap();
        });
        let ms_id_row = bench_gpu(client, 1, 5, || {
            let _ = interpolative_decomp(client, &a_dev, &id_row_q2).unwrap();
        });
        let ms_cur_ls = bench_gpu(client, 1, 5, || {
            let _ = cur_decomp(client, &a_dev, &cur_ls).unwrap();
        });
        let ms_cur_ix = bench_gpu(client, 1, 5, || {
            let _ = cur_decomp(client, &a_dev, &cur_ix).unwrap();
        });
        let ms_rsvd = bench_gpu(client, 1, 5, || {
            let _ = rsvd_dense(client, &a_dev, &rsvd_cfg).unwrap();
        });

        let err_id_q2 = frob_rel_err(
            &a_host,
            &interpolative_decomp(client, &a_dev, &id_q2)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );
        let err_cur_ls = frob_rel_err(
            &a_host,
            &cur_decomp(client, &a_dev, &cur_ls)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );
        let err_cur_ix = frob_rel_err(
            &a_host,
            &cur_decomp(client, &a_dev, &cur_ix)
                .unwrap()
                .reconstruct(client)
                .unwrap()
                .to_col_major_vec(client)
                .unwrap(),
        );

        println!("[2048x2048 RBF, k=64]");
        println!("  ID  (Rand q=0, Column)     : {ms_id_q0:8.3} ms");
        println!("  ID  (Rand q=2, Column)     : {ms_id_q2:8.3} ms | rel_err={err_id_q2:.3e}");
        println!("  ID  (Rand q=2, Row)        : {ms_id_row:8.3} ms");
        println!("  CUR (Rand q=2, LeastSq)    : {ms_cur_ls:8.3} ms | rel_err={err_cur_ls:.3e}");
        println!("  CUR (Rand q=2, Intersect)  : {ms_cur_ix:8.3} ms | rel_err={err_cur_ix:.3e}");
        println!("  RSVD (q=2, reference)      : {ms_rsvd:8.3} ms");
    }

    // 3. 4096x2048 rectangular RBF (k = 64) + compressed CUR apply vs dense gemv
    {
        let (m, n, k) = (4096usize, 2048usize, 64usize);
        let a_host = build_rbf_matrix::<F>(m, n, 3, 1.0);
        let a_dev = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();

        let id_q2 = IdConfig::new(k)
            .with_method(IdMethod::Randomized)
            .with_oversampling(10)
            .with_power_iters(2);
        let cur_ls_cfg = CurConfig::new(k)
            .with_oversampling(10)
            .with_power_iters(2)
            .with_core_method(CurCoreMethod::LeastSquares);
        let cur_ix_cfg = CurConfig::new(k)
            .with_oversampling(10)
            .with_power_iters(2)
            .with_core_method(CurCoreMethod::Intersection);

        let ms_id = bench_gpu(client, 1, 5, || {
            let _ = interpolative_decomp(client, &a_dev, &id_q2).unwrap();
        });
        let ms_cur_ls = bench_gpu(client, 1, 5, || {
            let _ = cur_decomp(client, &a_dev, &cur_ls_cfg).unwrap();
        });
        let ms_cur_ix = bench_gpu(client, 1, 5, || {
            let _ = cur_decomp(client, &a_dev, &cur_ix_cfg).unwrap();
        });

        let cur = cur_decomp(client, &a_dev, &cur_ls_cfg).unwrap();
        let x_vals: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(((i as f64) * 0.13).sin()))
            .collect();
        let x_dev = DeviceVec::from_slice(client, &x_vals);
        let mut y_dense = DeviceVec::<R, F>::zeros(client, m);
        let mut y_cur = DeviceVec::<R, F>::zeros(client, m);

        let ms_dense_mv = bench_gpu(client, 2, 10, || {
            gemv(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                &a_dev,
                &x_dev,
                F::new(0.0),
                &mut y_dense,
            )
            .unwrap();
        });
        let ms_cur_mv = bench_gpu(client, 2, 10, || {
            cur.apply(client, &x_dev, &mut y_cur).unwrap();
        });

        println!("[4096x2048 RBF, k=64]");
        println!("  ID  (Rand q=2, Column)     : {ms_id:8.3} ms");
        println!("  CUR (Rand q=2, LeastSq)    : {ms_cur_ls:8.3} ms");
        println!("  CUR (Rand q=2, Intersect)  : {ms_cur_ix:8.3} ms");
        println!(
            "  Matvec (dense vs CUR apply): {ms_dense_mv:8.3} ms vs {ms_cur_mv:8.3} ms ({:.2}x speedup)",
            ms_dense_mv / ms_cur_mv.max(1e-9)
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let device = libresparse::CudaDevice::new(0);
        let client = libresparse::CudaRuntime::client(&device);
        run_suite::<libresparse::CudaRuntime, f64>("CUDA", &client);
        run_suite::<libresparse::CudaRuntime, f32>("CUDA", &client);
    }
    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let device = libresparse::WgpuDevice::default();
        let client = libresparse::WgpuRuntime::client(&device);
        run_suite::<libresparse::WgpuRuntime, f64>("WGPU-SPIRV", &client);
        run_suite::<libresparse::WgpuRuntime, f32>("WGPU-SPIRV", &client);
    }
    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let device = libresparse::WgpuDevice::default();
        let client = libresparse::WgpuRuntime::client(&device);
        run_suite::<libresparse::WgpuRuntime, f32>("WGPU", &client);
    }
}
