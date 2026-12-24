//! Tier 3 GPU sparse direct solver & assembly benchmark suite for `libresparse`.
//!
//! Benchmarks:
//! - Portable GPU 4-bit LSD radix sort (`radix_sort_u32_pairs_device`)
//! - Deterministic GPU COO-to-CSR assembly (`coo_to_csr_device`)
//! - Level-scheduled GPU CSR SpTRSV (`csr_sptrsv`)
//! - CPU symbolic analysis (`SymbolicCholesky::analyze` with `Ordering::Amd`)
//! - GPU supernodal / multifrontal sparse Cholesky (`factorize_device_status`, `solve`, `solve_mat`)
//!
//! Run with:
//! - `cargo bench --bench tier3 --features cuda`
//! - `cargo bench --bench tier3 --features wgpu-spirv`
//! - `cargo bench --bench tier3 --features wgpu`

use core::mem::size_of;
use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    CsrMatrix, CsrTriangularAnalysis, DenseMatrix, DeviceVec, Diag, Ordering, SparseCholesky,
    SymbolicCholesky, Uplo, coo_to_csr_device, csr_sptrsv, radix_sort_u32_pairs_device,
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

fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Build a 2D 5-point Poisson SPD CSR matrix (`nx * ny` unknowns).
fn build_poisson_2d_csr<F: BenchFloat>(
    nx: usize,
    ny: usize,
    diag_shift: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    row_ptr.push(0i32);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            if y > 0 {
                col_ind.push((u - nx) as i32);
                values.push(F::from_f64_lossy(-1.0));
            }
            if x > 0 {
                col_ind.push((u - 1) as i32);
                values.push(F::from_f64_lossy(-1.0));
            }
            col_ind.push(u as i32);
            values.push(F::from_f64_lossy(4.0 + diag_shift));
            if x + 1 < nx {
                col_ind.push((u + 1) as i32);
                values.push(F::from_f64_lossy(-1.0));
            }
            if y + 1 < ny {
                col_ind.push((u + nx) as i32);
                values.push(F::from_f64_lossy(-1.0));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (n, row_ptr, col_ind, values)
}

fn bench_radix_sort<R: Runtime>(label: &str, client: &ComputeClient<R>) {
    println!("\n=== GPU Backend: {label} (u32 Radix Sort) ===");
    for &n in &[100_000usize, 1_000_000, 4_000_000] {
        let keys: Vec<u32> = (0..n).map(|i| splitmix64(i as u64) as u32).collect();
        let vals: Vec<u32> = (0..n).map(|i| i as u32).collect();
        let k_d = DeviceVec::from_slice(client, &keys);
        let v_d = DeviceVec::from_slice(client, &vals);

        for _ in 0..2 {
            let _ = radix_sort_u32_pairs_device(client, &k_d, &v_d, 32).unwrap();
        }
        sync_device(client);

        let inner = if n >= 4_000_000 { 3 } else { 5 };
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                let _ = radix_sort_u32_pairs_device(client, &k_d, &v_d, 32).unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let med = median_secs(samples);
        let mkeys = (n as f64) / med / 1e6;
        println!(
            "radix_sort_u32_pairs (32-bit)  n={n:>9}  median={:>8.3} ms  ({:>6.1} Mkeys/s)",
            med * 1e3,
            mkeys
        );
    }
}

fn bench_gpu_suite<R: Runtime, F: BenchFloat>(label: &str, client: &ComputeClient<R>) {
    println!("\n=== GPU Backend: {label} ({}) ===", F::NAME);
    let elem = size_of::<F>() as f64;

    // ---- 1. Deterministic GPU COO-to-CSR Assembly ----
    println!("\n--- Deterministic GPU COO-to-CSR (2D Poisson + 2x duplicate accumulation) ---");
    for &g in &[100usize, 200, 300] {
        let (n, rp, ci, vals) = build_poisson_2d_csr::<F>(g, g, 0.1);
        // Expand CSR into unsorted COO with 2x duplicate triplets (simulating FEM element assembly).
        let mut coo_r = Vec::with_capacity(ci.len() * 2);
        let mut coo_c = Vec::with_capacity(ci.len() * 2);
        let mut coo_v = Vec::with_capacity(ci.len() * 2);
        for row in (0..n).rev() {
            let start = rp[row] as usize;
            let end = rp[row + 1] as usize;
            for k in (start..end).rev() {
                let half = F::from_f64_lossy(0.5) * vals[k];
                coo_r.push(row as i32);
                coo_c.push(ci[k]);
                coo_v.push(half);
                coo_r.push(row as i32);
                coo_c.push(ci[k]);
                coo_v.push(half);
            }
        }
        let nnz_coo = coo_r.len();
        let r_d = DeviceVec::from_slice(client, &coo_r);
        let c_d = DeviceVec::from_slice(client, &coo_c);
        let v_d = DeviceVec::from_slice(client, &coo_v);

        for _ in 0..2 {
            let _ = coo_to_csr_device::<R, F>(client, n, n, &r_d, &c_d, &v_d).unwrap();
        }
        sync_device(client);

        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = coo_to_csr_device::<R, F>(client, n, n, &r_d, &c_d, &v_d).unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64());
        }
        let med = median_secs(samples);
        let mentries = (nnz_coo as f64) / med / 1e6;
        println!(
            "coo_to_csr  {g:>3}x{g:<3} (n={n:>6}, coo={nnz_coo:>7})  median={:>8.3} ms  ({:>6.1} Mentries/s)",
            med * 1e3,
            mentries
        );
    }

    // ---- 2. Level-Scheduled CSR SpTRSV ----
    println!("\n--- Level-Scheduled GPU CSR SpTRSV (Lower, NonUnit, 2D Poisson) ---");
    for &g in &[50usize, 100, 200] {
        let (n, rp, ci, vals) = build_poisson_2d_csr::<F>(g, g, 0.5);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let analysis = CsrTriangularAnalysis::analyze(client, n, &rp, &ci, Uplo::Lower).unwrap();
        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy((i % 13) as f64 + 1.0))
            .collect();
        let b = DeviceVec::from_slice(client, &b_host);
        let mut x = DeviceVec::zeros(client, n);

        for _ in 0..5 {
            csr_sptrsv(client, &a, &analysis, Diag::NonUnit, &b, &mut x).unwrap();
        }
        sync_device(client);

        let inner = if g >= 200 { 5 } else { 15 };
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                csr_sptrsv(client, &a, &analysis, Diag::NonUnit, &b, &mut x).unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let med = median_secs(samples);
        let bytes = (ci.len() as f64) * (4.0 + elem) + (n as f64) * (4.0 + 2.0 * elem);
        println!(
            "csr_sptrsv  {g:>3}x{g:<3} (n={n:>6}, lvls={:>3})  median={:>8.3} ms  ({:>5.1} GB/s)",
            analysis.num_levels(),
            med * 1e3,
            bytes / med / 1e9
        );
    }

    // ---- 3. Supernodal / Multifrontal Sparse Direct SPD Cholesky ----
    println!("\n--- Sparse Direct SPD Cholesky (AMD, 2D 5-pt Poisson) ---");
    for &g in &[32usize, 64, 100, 150] {
        let (n, rp, ci, vals) = build_poisson_2d_csr::<F>(g, g, 0.1);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();

        let t_sym = Instant::now();
        let sym = SymbolicCholesky::analyze(n, &rp, &ci, Ordering::Amd).unwrap();
        let sym_ms = t_sym.elapsed().as_secs_f64() * 1e3;

        let nnz_l = sym.nnz_l();
        let l_elems = sym.supernodal_l_elems();
        let n_snodes = sym.num_supernodes();
        let n_lvls = sym.num_levels();
        let max_front = sym.max_front_size();

        let mut solver = SparseCholesky::<R, F>::from_symbolic(client, sym);

        // Warmup numeric factorization + verify SPD once.
        solver.factorize(client, &a).unwrap();
        for _ in 0..2 {
            let _ = solver.factorize_device_status(client, &a).unwrap();
        }
        sync_device(client);

        let inner_fac = if g >= 150 {
            3
        } else if g >= 100 {
            5
        } else {
            10
        };
        let mut fac_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner_fac {
                let _ = solver.factorize_device_status(client, &a).unwrap();
            }
            sync_device(client);
            fac_samples.push(t0.elapsed().as_secs_f64() / inner_fac as f64);
        }
        let fac_ms = median_secs(fac_samples) * 1e3;

        // Single-RHS solve
        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy((i % 17) as f64 * 0.1 + 1.0))
            .collect();
        let b = DeviceVec::from_slice(client, &b_host);
        let mut x = DeviceVec::zeros(client, n);
        for _ in 0..3 {
            solver.solve(client, &b, &mut x).unwrap();
        }
        sync_device(client);

        let inner_slv = if g >= 150 { 5 } else { 15 };
        let mut slv_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner_slv {
                solver.solve(client, &b, &mut x).unwrap();
            }
            sync_device(client);
            slv_samples.push(t0.elapsed().as_secs_f64() / inner_slv as f64);
        }
        let slv_ms = median_secs(slv_samples) * 1e3;

        // Multi-RHS solve (nrhs = 16)
        let nrhs = 16usize;
        let bm_host: Vec<F> = (0..n * nrhs)
            .map(|i| F::from_f64_lossy((i % 19) as f64 * 0.1 + 0.5))
            .collect();
        let bm = DenseMatrix::from_col_major(client, n, nrhs, &bm_host).unwrap();
        let mut xm = DenseMatrix::zeros(client, n, nrhs);
        for _ in 0..2 {
            solver.solve_mat(client, &bm, &mut xm).unwrap();
        }
        sync_device(client);

        let mut slvm_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner_slv {
                solver.solve_mat(client, &bm, &mut xm).unwrap();
            }
            sync_device(client);
            slvm_samples.push(t0.elapsed().as_secs_f64() / inner_slv as f64);
        }
        let slvm_ms = median_secs(slvm_samples) * 1e3;

        println!(
            "{g:>3}x{g:<3} (n={n:>5}, nnzL={nnz_l:>7}, L_blk={l_elems:>7}, sn={n_snodes:>4}, lvls={n_lvls:>2}, front={max_front:>3})  sym={sym_ms:>6.2}ms  fac={fac_ms:>7.3}ms  solve1={slv_ms:>6.3}ms  solve16={slvm_ms:>6.3}ms"
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::new(0));
        bench_radix_sort::<CudaRuntime>("CUDA", &client);
        bench_gpu_suite::<CudaRuntime, f64>("CUDA", &client);
        bench_gpu_suite::<CudaRuntime, f32>("CUDA", &client);
    }

    #[cfg(feature = "wgpu-spirv")]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        bench_radix_sort::<WgpuRuntime>("WGPU-SPIRV", &client);
        bench_gpu_suite::<WgpuRuntime, f64>("WGPU-SPIRV", &client);
        bench_gpu_suite::<WgpuRuntime, f32>("WGPU-SPIRV", &client);
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        bench_radix_sort::<WgpuRuntime>("WGPU", &client);
        bench_gpu_suite::<WgpuRuntime, f32>("WGPU", &client);
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    {
        eprintln!(
            "No GPU backend enabled. Run with `--features cuda`, `--features wgpu-spirv`, or `--features wgpu`."
        );
    }
}
