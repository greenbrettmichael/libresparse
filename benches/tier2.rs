//! Tier 2 GPU dense linear algebra benchmark suite for `libresparse`.
//!
//! Run with:
//! - `cargo bench --bench tier2 --features cuda`
//! - `cargo bench --bench tier2 --features wgpu-spirv`
//! - `cargo bench --bench tier2 --features wgpu`

use core::mem::size_of;
use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    DenseMatrix, DeviceVec, Diag, Side, Transpose, Uplo, gemm, gemv, geqrf, ormqr,
    potrf_device_status, potrs, potrs_vec, syrk, trsm,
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

fn build_dense<F: BenchFloat>(nrows: usize, ncols: usize, seed: usize) -> Vec<F> {
    let mut out = Vec::with_capacity(nrows * ncols);
    for col in 0..ncols {
        for row in 0..nrows {
            let idx = row + col * nrows + seed;
            let v = ((idx * 17 + 3) % 97) as f64 / 97.0 - 0.5;
            out.push(F::from_f64_lossy(v));
        }
    }
    out
}

/// Diagonally dominant symmetric positive definite matrix (`A[i,j] = 1/(1+|i-j|) * 0.25`, diag = n + 4).
fn build_spd<F: BenchFloat>(n: usize) -> Vec<F> {
    let mut out = vec![F::from_f64_lossy(0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            let val = if row == col {
                (n as f64) + 4.0
            } else {
                let d = row.abs_diff(col) as f64;
                0.25 / (1.0 + d)
            };
            out[row + col * n] = F::from_f64_lossy(val);
        }
    }
    out
}

/// Well-conditioned lower triangular matrix.
fn build_lower_tri<F: BenchFloat>(n: usize) -> Vec<F> {
    let mut out = vec![F::from_f64_lossy(0.0); n * n];
    let scale = 0.25 / (n as f64).sqrt();
    for col in 0..n {
        for row in col..n {
            let val = if row == col {
                2.0 + ((row % 7) as f64) * 0.1
            } else {
                scale * ((((row * 13 + col * 7) % 53) as f64) / 53.0 - 0.5)
            };
            out[row + col * n] = F::from_f64_lossy(val);
        }
    }
    out
}

fn bench_gpu_suite<R: Runtime, F: BenchFloat>(label: &str, client: &ComputeClient<R>) {
    println!("\n=== GPU Backend: {label} ({}) ===", F::NAME);
    let elem = size_of::<F>() as f64;

    // ---- GEMV ----
    println!("\n--- BLAS-2 gemv (square n x n) ---");
    for &n in &[512usize, 1024, 2048, 4096] {
        let a_host = build_dense::<F>(n, n, 1);
        let x_host = build_dense::<F>(n, 1, 7);
        let a = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
        let x = DeviceVec::from_slice(client, &x_host);
        let mut y = DeviceVec::zeros(client, n);
        let alpha = F::from_f64_lossy(1.0);
        let beta = F::from_f64_lossy(0.0);
        let bytes = (n * n + 2 * n) as f64 * elem;
        let inner = if n >= 4096 { 10 } else { 30 };

        for &(tname, trans) in &[
            ("NoTrans", Transpose::NoTrans),
            ("Trans  ", Transpose::Trans),
        ] {
            for _ in 0..5 {
                gemv(client, trans, alpha, &a, &x, beta, &mut y).unwrap();
            }
            sync_device(client);

            let mut samples = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..inner {
                    gemv(client, trans, alpha, &a, &x, beta, &mut y).unwrap();
                }
                sync_device(client);
                samples.push(t0.elapsed().as_secs_f64() / inner as f64);
            }
            let med = median_secs(samples);
            let bw = (bytes / med) / 1e9;
            println!(
                "  gemv {tname} n={n:<5}  {:>9.2} us  ({:>6.1} GB/s)",
                med * 1e6,
                bw
            );
        }
    }

    // ---- GEMM ----
    println!("\n--- BLAS-3 gemm (n x n x n, NoTrans/NoTrans) ---");
    for &n in &[256usize, 512, 1024, 2048] {
        let a = DenseMatrix::from_col_major(client, n, n, &build_dense::<F>(n, n, 11)).unwrap();
        let b = DenseMatrix::from_col_major(client, n, n, &build_dense::<F>(n, n, 23)).unwrap();
        let mut c = DenseMatrix::zeros(client, n, n);
        let alpha = F::from_f64_lossy(1.0);
        let beta = F::from_f64_lossy(0.0);
        let inner = if n >= 2048 {
            2
        } else if n >= 1024 {
            5
        } else {
            20
        };

        for _ in 0..3 {
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                alpha,
                &a,
                &b,
                beta,
                &mut c,
            )
            .unwrap();
        }
        sync_device(client);

        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    alpha,
                    &a,
                    &b,
                    beta,
                    &mut c,
                )
                .unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let med = median_secs(samples);
        let gflops = (2.0 * (n as f64).powi(3) / med) / 1e9;
        println!(
            "  gemm n={n:<5}  {:>9.2} us  ({:>7.1} GFLOP/s)",
            med * 1e6,
            gflops
        );
    }

    // ---- SYRK ----
    println!("\n--- BLAS-3 syrk (Lower, NoTrans, n x n) ---");
    for &n in &[256usize, 512, 1024, 2048] {
        let a = DenseMatrix::from_col_major(client, n, n, &build_dense::<F>(n, n, 31)).unwrap();
        let mut c = DenseMatrix::zeros(client, n, n);
        let alpha = F::from_f64_lossy(1.0);
        let beta = F::from_f64_lossy(0.0);
        let inner = if n >= 2048 {
            2
        } else if n >= 1024 {
            5
        } else {
            20
        };

        for _ in 0..3 {
            syrk(
                client,
                Uplo::Lower,
                Transpose::NoTrans,
                alpha,
                &a,
                beta,
                &mut c,
            )
            .unwrap();
        }
        sync_device(client);

        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                syrk(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    alpha,
                    &a,
                    beta,
                    &mut c,
                )
                .unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let med = median_secs(samples);
        let gflops = ((n as f64).powi(3) / med) / 1e9;
        println!(
            "  syrk n={n:<5}  {:>9.2} us  ({:>7.1} GFLOP/s)",
            med * 1e6,
            gflops
        );
    }

    // ---- TRSM ----
    println!("\n--- BLAS-3 trsm (Left, Lower, NoTrans, nrhs=64) ---");
    let nrhs = 64usize;
    for &n in &[256usize, 512, 1024] {
        let l = DenseMatrix::from_col_major(client, n, n, &build_lower_tri::<F>(n)).unwrap();
        let b_src =
            DenseMatrix::from_col_major(client, n, nrhs, &build_dense::<F>(n, nrhs, 41)).unwrap();
        let mut b = b_src.clone_device(client);
        let one = F::from_f64_lossy(1.0);

        for _ in 0..3 {
            b.copy_from(client, &b_src).unwrap();
            trsm(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::NonUnit,
                one,
                &l,
                &mut b,
            )
            .unwrap();
        }
        sync_device(client);

        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            b.copy_from(client, &b_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            trsm(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::NonUnit,
                one,
                &l,
                &mut b,
            )
            .unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64());
        }
        let med = median_secs(samples);
        let gflops = (((n * n * nrhs) as f64) / med) / 1e9;
        println!(
            "  trsm n={n:<5} nrhs={nrhs}  {:>9.2} us  ({:>6.1} GFLOP/s)",
            med * 1e6,
            gflops
        );
    }

    // ---- POTRF & POTRS ----
    println!("\n--- Cholesky potrf (Lower, device status) & potrs ---");
    for &n in &[256usize, 512, 1024, 2048] {
        let a_src = DenseMatrix::from_col_major(client, n, n, &build_spd::<F>(n)).unwrap();
        let mut a = a_src.clone_device(client);

        for _ in 0..2 {
            a.copy_from(client, &a_src).unwrap();
            let _ = potrf_device_status(client, &mut a).unwrap();
        }
        sync_device(client);

        let n_samples = if n >= 2048 { 3 } else { 5 };
        let mut samples = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            a.copy_from(client, &a_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _status = potrf_device_status(client, &mut a).unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64());
        }
        let med = median_secs(samples);
        let gflops = (((n as f64).powi(3) / 3.0) / med) / 1e9;
        println!(
            "  potrf n={n:<5}          {:>9.2} us  ({:>6.1} GFLOP/s)",
            med * 1e6,
            gflops
        );

        // potrs_vec & potrs (nrhs = 64) using factored L in `a`
        if n <= 1024 {
            let x_src = DeviceVec::from_slice(client, &build_dense::<F>(n, 1, 51));
            let mut x = x_src.clone_device(client);
            for _ in 0..3 {
                x.copy_from(client, &x_src).unwrap();
                potrs_vec(client, &a, &mut x).unwrap();
            }
            sync_device(client);
            let mut v_samples = Vec::with_capacity(5);
            for _ in 0..5 {
                x.copy_from(client, &x_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                potrs_vec(client, &a, &mut x).unwrap();
                sync_device(client);
                v_samples.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  potrs_vec n={n:<5}      {:>9.2} us",
                median_secs(v_samples) * 1e6
            );

            let b_src =
                DenseMatrix::from_col_major(client, n, nrhs, &build_dense::<F>(n, nrhs, 53))
                    .unwrap();
            let mut b = b_src.clone_device(client);
            for _ in 0..3 {
                b.copy_from(client, &b_src).unwrap();
                potrs(client, &a, &mut b).unwrap();
            }
            sync_device(client);
            let mut m_samples = Vec::with_capacity(5);
            for _ in 0..5 {
                b.copy_from(client, &b_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                potrs(client, &a, &mut b).unwrap();
                sync_device(client);
                m_samples.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  potrs     n={n:<5} r=64 {:>9.2} us",
                median_secs(m_samples) * 1e6
            );
        }
    }

    // ---- GEQRF & ORMQR ----
    println!("\n--- Householder QR geqrf & ormqr ---");
    for &(m, n) in &[(256usize, 256usize), (512, 512), (1024, 512), (1024, 1024)] {
        let a_src = DenseMatrix::from_col_major(client, m, n, &build_dense::<F>(m, n, 61)).unwrap();
        let mut a = a_src.clone_device(client);
        let mut last_tau = DeviceVec::zeros(client, m.min(n));

        for _ in 0..2 {
            a.copy_from(client, &a_src).unwrap();
            last_tau = geqrf(client, &mut a).unwrap();
        }
        sync_device(client);

        let n_samples = if m >= 1024 && n >= 1024 { 3 } else { 5 };
        let mut samples = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            a.copy_from(client, &a_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            last_tau = geqrf(client, &mut a).unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64());
        }
        let med = median_secs(samples);
        let mf = m as f64;
        let nf = n as f64;
        let flops = 2.0 * mf * nf * nf - (2.0 / 3.0) * nf * nf * nf;
        let gflops = (flops / med) / 1e9;
        println!(
            "  geqrf {m:<4}x{n:<4}         {:>9.2} us  ({:>6.1} GFLOP/s)",
            med * 1e6,
            gflops
        );

        let c_src =
            DenseMatrix::from_col_major(client, m, nrhs, &build_dense::<F>(m, nrhs, 71)).unwrap();
        let mut c = c_src.clone_device(client);
        for _ in 0..2 {
            c.copy_from(client, &c_src).unwrap();
            ormqr(client, Transpose::Trans, &a, &last_tau, &mut c).unwrap();
        }
        sync_device(client);
        let mut q_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            c.copy_from(client, &c_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            ormqr(client, Transpose::Trans, &a, &last_tau, &mut c).unwrap();
            sync_device(client);
            q_samples.push(t0.elapsed().as_secs_f64());
        }
        println!(
            "  ormqr {m:<4}x{n:<4} r=64   {:>9.2} us",
            median_secs(q_samples) * 1e6
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::new(0));
        bench_gpu_suite::<CudaRuntime, f64>("CUDA", &client);
        bench_gpu_suite::<CudaRuntime, f32>("CUDA", &client);
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        bench_gpu_suite::<WgpuRuntime, f64>("WGPU-SPIRV", &client);
        bench_gpu_suite::<WgpuRuntime, f32>("WGPU-SPIRV", &client);
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        bench_gpu_suite::<WgpuRuntime, f32>("WGPU (WGSL)", &client);
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    {
        eprintln!("Enable `--features cuda`, `--features wgpu-spirv`, or `--features wgpu`.");
    }
}
