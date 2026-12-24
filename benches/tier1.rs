//! Tier 1 GPU & CPU baseline benchmark suite for `libresparse`.
//!
//! Run with:
//! - `cargo bench --features cuda`
//! - `cargo bench --features wgpu`
//! - `cargo bench --features wgpu-spirv`

use core::hint::black_box;
use core::mem::size_of;
use std::time::Instant;

use cubecl::prelude::*;
use libresparse::low_level::{DotScratch, dot_into_with_scratch};
use libresparse::{
    CsrMatrix, DeviceScalar, DeviceVec, IterativeConfig, JacobiPreconditioner, axpy, csr_spmv,
    inf_norm_into, pcg_solve,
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

fn build_2d_poisson<F: BenchFloat>(nx: usize, ny: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    row_ptr.push(0);

    let four = F::from_f64_lossy(4.0);
    let neg_one = F::from_f64_lossy(-1.0);

    for gy in 0..ny {
        for gx in 0..nx {
            let row = gy * nx + gx;
            if gy > 0 {
                col_ind.push(((gy - 1) * nx + gx) as i32);
                values.push(neg_one);
            }
            if gx > 0 {
                col_ind.push((gy * nx + (gx - 1)) as i32);
                values.push(neg_one);
            }
            col_ind.push(row as i32);
            values.push(four);
            if gx + 1 < nx {
                col_ind.push((gy * nx + (gx + 1)) as i32);
                values.push(neg_one);
            }
            if gy + 1 < ny {
                col_ind.push(((gy + 1) * nx + gx) as i32);
                values.push(neg_one);
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (row_ptr, col_ind, values)
}

// ============================================================================
// Single-threaded CPU Rust baseline (release-mode reference)
// ============================================================================

fn cpu_spmv_f64(row_ptr: &[i32], col_ind: &[i32], vals: &[f64], x: &[f64], y: &mut [f64]) {
    for (row, yi) in y.iter_mut().enumerate() {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut acc = 0.0f64;
        for idx in start..end {
            acc += vals[idx] * x[col_ind[idx] as usize];
        }
        *yi = acc;
    }
}

fn cpu_pcg_f64(
    row_ptr: &[i32],
    col_ind: &[i32],
    vals: &[f64],
    b: &[f64],
    max_iters: usize,
    rtol: f64,
) -> (usize, f64) {
    let n = b.len();
    let mut inv_diag = vec![0.0f64; n];
    for row in 0..n {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        for idx in start..end {
            if col_ind[idx] as usize == row {
                inv_diag[row] = 1.0 / vals[idx];
                break;
            }
        }
    }

    let mut x = vec![0.0f64; n];
    let mut r = b.to_vec();
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(&ri, &di)| ri * di).collect();
    let mut p = z.clone();
    let mut ap = vec![0.0f64; n];

    let b_norm = b.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let tol = rtol * b_norm;
    let mut rho: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();

    for iter in 1..=max_iters {
        cpu_spmv_f64(row_ptr, col_ind, vals, &p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(&a, &b)| a * b).sum();
        let alpha = rho / pap;

        let mut rr = 0.0f64;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            rr += r[i] * r[i];
        }
        let r_norm = rr.sqrt();
        if r_norm <= tol {
            black_box(&x);
            return (iter, r_norm);
        }

        let mut rho_new = 0.0f64;
        for i in 0..n {
            z[i] = inv_diag[i] * r[i];
            rho_new += r[i] * z[i];
        }
        let beta = rho_new / rho;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rho = rho_new;
    }
    black_box(&x);
    (max_iters, f64::NAN)
}

fn bench_cpu_baseline() {
    println!("\n=== CPU (single-threaded Rust, f64) ===");
    println!(
        "{:<24} {:>10} {:>12} {:>12}",
        "Benchmark", "Size", "Latency", "Bandwidth"
    );

    // BLAS-1 axpy & dot
    for &n in &[10_000usize, 100_000, 1_000_000, 10_000_000] {
        let x: Vec<f64> = (0..n).map(|i| ((i % 97) as f64) * 0.01).collect();
        let mut y: Vec<f64> = (0..n).map(|i| ((i % 89) as f64) * 0.01).collect();
        let iters = if n >= 10_000_000 {
            10
        } else if n >= 1_000_000 {
            50
        } else {
            200
        };

        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..iters {
                for (yi, &xi) in y.iter_mut().zip(&x) {
                    *yi += 0.5 * xi;
                }
                black_box(&mut y);
            }
            samples.push(t0.elapsed().as_secs_f64() / iters as f64);
        }
        let dt = median_secs(samples);
        let gb_s = (3 * n * size_of::<f64>()) as f64 / dt / 1e9;
        println!(
            "{:<24} {:>10} {:>9.2} us {:>8.1} GB/s",
            "axpy",
            n,
            dt * 1e6,
            gb_s
        );

        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..iters {
                let s: f64 = x.iter().zip(&y).map(|(&a, &b)| a * b).sum();
                black_box(s);
            }
            samples.push(t0.elapsed().as_secs_f64() / iters as f64);
        }
        let dt = median_secs(samples);
        let gb_s = (2 * n * size_of::<f64>()) as f64 / dt / 1e9;
        println!(
            "{:<24} {:>10} {:>9.2} us {:>8.1} GB/s",
            "dot",
            n,
            dt * 1e6,
            gb_s
        );
    }

    // SpMV on 2D Poisson
    for &(nx, ny) in &[(50usize, 50usize), (200, 200), (500, 500), (1000, 1000)] {
        let n = nx * ny;
        let (rp, ci, vals) = build_2d_poisson::<f64>(nx, ny);
        let nnz = vals.len();
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let mut y = vec![0.0f64; n];
        let iters = if n >= 250_000 { 10 } else { 100 };

        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..iters {
                cpu_spmv_f64(&rp, &ci, &vals, &x, &mut y);
                black_box(&mut y);
            }
            samples.push(t0.elapsed().as_secs_f64() / iters as f64);
        }
        let dt = median_secs(samples);
        let bytes = ((n + 1) * 4 + nnz * (4 + size_of::<f64>()) + 2 * n * size_of::<f64>()) as f64;
        let gb_s = bytes / dt / 1e9;
        println!(
            "{:<24} {:>10} {:>9.2} us {:>8.1} GB/s",
            format!("csr_spmv {nx}x{ny}"),
            n,
            dt * 1e6,
            gb_s
        );
    }

    // PCG on 2D Poisson
    println!(
        "\n{:<24} {:>10} {:>10} {:>12} {:>12}",
        "PCG Benchmark", "Unknowns", "Iters", "Total (ms)", "us / iter"
    );
    for &(nx, ny) in &[(50usize, 50usize), (100, 100), (250, 250)] {
        let n = nx * ny;
        let (rp, ci, vals) = build_2d_poisson::<f64>(nx, ny);
        let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.11).cos() + 0.5).collect();
        let runs = if n >= 60_000 { 3 } else { 5 };
        let mut samples = Vec::with_capacity(runs);
        let mut last_iters = 0;
        for _ in 0..runs {
            let t0 = Instant::now();
            let (iters, _) = cpu_pcg_f64(&rp, &ci, &vals, &b, 3_000, 1e-6);
            samples.push(t0.elapsed().as_secs_f64());
            last_iters = iters;
        }
        let dt = median_secs(samples);
        println!(
            "{:<24} {:>10} {:>10} {:>11.2} {:>11.2}",
            format!("pcg_jacobi {nx}x{ny}"),
            n,
            last_iters,
            dt * 1e3,
            (dt * 1e6) / last_iters as f64
        );
    }
}

// ============================================================================
// GPU Backend Benchmarks
// ============================================================================

#[cfg(any(feature = "cuda", feature = "wgpu"))]
fn bench_gpu<R: Runtime, F: BenchFloat>(label: &str, client: &ComputeClient<R>) {
    println!("\n=== {label} ({}) ===", F::NAME);
    println!(
        "{:<24} {:>10} {:>12} {:>12}",
        "Benchmark", "Size", "Latency", "Bandwidth"
    );

    let elem_bytes = size_of::<F>();

    // 1. BLAS-1: axpy, dot (with scratch), inf_norm
    for &n in &[10_000usize, 100_000, 1_000_000, 10_000_000] {
        let x_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(((i % 97) as f64) * 0.01))
            .collect();
        let y_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(((i % 89) as f64) * 0.01))
            .collect();
        let x = DeviceVec::<R, F>::from_slice(client, &x_host);
        let mut y = DeviceVec::<R, F>::from_slice(client, &y_host);
        let mut out_s = DeviceScalar::<R, F>::zero(client);
        let mut scratch = DotScratch::<R, F>::new(client, n);
        let alpha = F::from_f64_lossy(0.5);

        let iters = if n >= 10_000_000 {
            30
        } else if n >= 1_000_000 {
            100
        } else {
            200
        };

        // Warmup
        for _ in 0..5 {
            axpy(client, alpha, &x, &mut y).unwrap();
            dot_into_with_scratch(client, &x, &y, &mut out_s, &mut scratch).unwrap();
            inf_norm_into(client, &x, &mut out_s).unwrap();
        }
        sync_device(client);

        // axpy
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            sync_device(client);
            let t0 = Instant::now();
            for _ in 0..iters {
                axpy(client, alpha, &x, &mut y).unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / iters as f64);
        }
        let dt = median_secs(samples);
        let gb_s = (3 * n * elem_bytes) as f64 / dt / 1e9;
        println!(
            "{:<24} {:>10} {:>9.2} us {:>8.1} GB/s",
            "axpy",
            n,
            dt * 1e6,
            gb_s
        );

        // dot
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            sync_device(client);
            let t0 = Instant::now();
            for _ in 0..iters {
                dot_into_with_scratch(client, &x, &y, &mut out_s, &mut scratch).unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / iters as f64);
        }
        let dt = median_secs(samples);
        let gb_s = (2 * n * elem_bytes) as f64 / dt / 1e9;
        println!(
            "{:<24} {:>10} {:>9.2} us {:>8.1} GB/s",
            "dot",
            n,
            dt * 1e6,
            gb_s
        );

        // inf_norm
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            sync_device(client);
            let t0 = Instant::now();
            for _ in 0..iters {
                inf_norm_into(client, &x, &mut out_s).unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / iters as f64);
        }
        let dt = median_secs(samples);
        let gb_s = (n * elem_bytes) as f64 / dt / 1e9;
        println!(
            "{:<24} {:>10} {:>9.2} us {:>8.1} GB/s",
            "inf_norm",
            n,
            dt * 1e6,
            gb_s
        );
    }

    // 2. CSR SpMV on 2D Poisson grids
    for &(nx, ny) in &[(50usize, 50usize), (200, 200), (500, 500), (1000, 1000)] {
        let n = nx * ny;
        let (rp, ci, vals) = build_2d_poisson::<F>(nx, ny);
        let nnz = vals.len();
        let a = CsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let x_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(((i as f64) * 0.13).sin()))
            .collect();
        let x = DeviceVec::<R, F>::from_slice(client, &x_host);
        let mut y = DeviceVec::<R, F>::zeros(client, n);
        let one = F::from_f64_lossy(1.0);
        let zero = F::from_f64_lossy(0.0);

        let iters = if n >= 1_000_000 {
            40
        } else if n >= 250_000 {
            100
        } else {
            200
        };

        for _ in 0..5 {
            csr_spmv(client, one, &a, &x, zero, &mut y).unwrap();
        }
        sync_device(client);

        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            sync_device(client);
            let t0 = Instant::now();
            for _ in 0..iters {
                csr_spmv(client, one, &a, &x, zero, &mut y).unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / iters as f64);
        }
        let dt = median_secs(samples);
        let bytes = ((n + 1) * 4 + nnz * (4 + elem_bytes) + 2 * n * elem_bytes) as f64;
        let gb_s = bytes / dt / 1e9;
        println!(
            "{:<24} {:>10} {:>9.2} us {:>8.1} GB/s",
            format!("csr_spmv {nx}x{ny}"),
            n,
            dt * 1e6,
            gb_s
        );
    }

    // 3. End-to-end Jacobi-PCG solve on 2D Poisson grids
    println!(
        "\n{:<24} {:>10} {:>10} {:>12} {:>12}",
        "PCG Benchmark", "Unknowns", "Iters", "Total (ms)", "us / iter"
    );
    let rtol = if F::is_f64() { 1e-6 } else { 1e-5 };
    for &(nx, ny) in &[(50usize, 50usize), (100, 100), (250, 250), (500, 500)] {
        let n = nx * ny;
        let (rp, ci, vals) = build_2d_poisson::<F>(nx, ny);
        let a = CsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let precond = JacobiPreconditioner::from_csr(client, &a).unwrap();
        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(((i as f64) * 0.11).cos() + 0.5))
            .collect();
        let b = DeviceVec::<R, F>::from_slice(client, &b_host);
        let cfg = IterativeConfig {
            max_iters: 3_000,
            rtol,
            atol: 0.0,
            check_interval: 10,
        };

        // Warmup solve
        let mut x_warm = DeviceVec::<R, F>::zeros(client, n);
        let rep_warm = pcg_solve(client, &a, &precond, &b, &mut x_warm, &cfg).unwrap();
        assert!(
            rep_warm.converged,
            "PCG warmup did not converge on {nx}x{ny}: {rep_warm:?}"
        );
        sync_device(client);

        let runs = if n >= 250_000 { 3 } else { 5 };
        let mut samples = Vec::with_capacity(runs);
        let mut iters_done = 0;
        for _ in 0..runs {
            let mut x = DeviceVec::<R, F>::zeros(client, n);
            sync_device(client);
            let t0 = Instant::now();
            let rep = pcg_solve(client, &a, &precond, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64());
            iters_done = rep.iterations;
        }
        let dt = median_secs(samples);
        println!(
            "{:<24} {:>10} {:>10} {:>11.2} {:>11.2}",
            format!("pcg_jacobi {nx}x{ny}"),
            n,
            iters_done,
            dt * 1e3,
            (dt * 1e6) / iters_done as f64
        );
    }
}

fn main() {
    bench_cpu_baseline();

    #[cfg(feature = "cuda")]
    {
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::default());
        bench_gpu::<CudaRuntime, f32>("CUDA", &client);
        bench_gpu::<CudaRuntime, f64>("CUDA", &client);
    }

    #[cfg(feature = "wgpu")]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        #[cfg(feature = "wgpu-spirv")]
        {
            bench_gpu::<WgpuRuntime, f32>("WGPU-SPIRV", &client);
            bench_gpu::<WgpuRuntime, f64>("WGPU-SPIRV", &client);
        }
        #[cfg(not(feature = "wgpu-spirv"))]
        {
            bench_gpu::<WgpuRuntime, f32>("WGPU", &client);
        }
    }
}
