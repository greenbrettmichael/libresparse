//! Tier 4 GPU benchmark suite for `libresparse` (Ceres & Iterative Completeness).
//!
//! Benchmarks:
//! - GPU CSR transpose (`csr_transpose`, `CsrTransposePlan::update_values`)
//! - CSR × Dense SpMM (`csr_spmm`)
//! - Strided-batched dense BLAS & LAPACK (`gemm_strided_batched`,
//!   `potrf_strided_batched_device_status`, `potrs_strided_batched`)
//! - GPU IC(0) factorization, apply, and IC(0)-PCG (`Ic0Preconditioner` + `pcg_solve`)
//! - GPU ILU(0) factorization, apply, ILU(0)-BiCGSTAB, and ILU(0)-GMRES(30)
//! - Block-Jacobi preconditioner, CGNR (rectangular sparse Jacobian), and MINRES (indefinite)
//! - Mixed-precision (`f32` factor + `f64` residual) dense & sparse Cholesky iterative refinement
//!
//! Run with:
//! - `cargo bench --bench tier4 --features cuda`
//! - `cargo bench --bench tier4 --features wgpu-spirv`
//! - `cargo bench --bench tier4 --features wgpu`

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    BatchedDenseMatrix, BlockJacobiPreconditioner, CsrMatrix, CsrTransposePair, CsrTransposePlan,
    DenseMatrix, DeviceVec, GmresConfig, Ic0Preconditioner, IdentityPreconditioner,
    Ilu0Preconditioner, IterativeConfig, Preconditioner, Transpose, bicgstab_solve, cgnr_solve,
    csr_spmm, csr_transpose, gemm_strided_batched, gmres_solve, minres_solve, pcg_solve,
    potrf_strided_batched_device_status, potrs_strided_batched,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
    const NAME: &'static str;
    const IS_F64: bool;
    fn from_f64_lossy(v: f64) -> Self;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    const IS_F64: bool = false;
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
    const IS_F64: bool = true;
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

fn det_val(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

fn build_poisson_2d<F: BenchFloat>(
    g: usize,
    diag_shift: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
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
            vals.push(F::from_f64_lossy(4.0 + diag_shift));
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
    (n, rp, ci, vals)
}

fn build_conv_diff_2d<F: BenchFloat>(
    g: usize,
    diag_shift: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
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
                vals.push(F::from_f64_lossy(-1.0 - 0.2));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 - 0.35));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(4.0 + diag_shift));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 + 0.35));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(-1.0 + 0.2));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn build_block_diag_spd_csr<F: BenchFloat>(
    num_blocks: usize,
    b: usize,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = num_blocks * b;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(num_blocks * b * b + 2 * n);
    let mut vals = Vec::with_capacity(num_blocks * b * b + 2 * n);
    rp.push(0i32);
    for blk in 0..num_blocks {
        let base = blk * b;
        for lr in 0..b {
            // Weak coupling to previous block
            if blk > 0 && lr == 0 {
                ci.push((base - b) as i32);
                vals.push(F::from_f64_lossy(-0.05));
            }
            for lc in 0..b {
                ci.push((base + lc) as i32);
                let v = if lr == lc {
                    (b as f64) + 2.0
                } else {
                    0.15 * det_val((blk * 101 + lr.min(lc) * 13 + lr.max(lc)) as u64)
                };
                vals.push(F::from_f64_lossy(v));
            }
            if blk + 1 < num_blocks && lr == 0 {
                ci.push((base + b) as i32);
                vals.push(F::from_f64_lossy(-0.05));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn build_rect_jacobian<F: BenchFloat>(m: usize, n: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut rp = Vec::with_capacity(m + 1);
    let mut ci = Vec::with_capacity(m * 6);
    let mut vals = Vec::with_capacity(m * 6);
    rp.push(0i32);
    for row in 0..m {
        let mut cols = [0usize; 6];
        // Pair a camera block (first n/4 cols) with a landmark block (rest)
        let cam_base = ((row / 4) * 6) % (n / 4).max(6);
        let pt_base = (n / 4) + ((row * 3) % (n - n / 4).max(3));
        cols[0] = cam_base % n;
        cols[1] = (cam_base + 1) % n;
        cols[2] = (cam_base + 2) % n;
        cols[3] = pt_base % n;
        cols[4] = (pt_base + 1) % n;
        cols[5] = (pt_base + 2) % n;
        cols.sort_unstable();
        let mut prev = usize::MAX;
        for (k, &c) in cols.iter().enumerate() {
            if c == prev {
                continue;
            }
            prev = c;
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(det_val((row * 17 + k) as u64)));
        }
        rp.push(ci.len() as i32);
    }
    (rp, ci, vals)
}

fn build_batched_spd<F: BenchFloat>(batch: usize, n: usize) -> Vec<F> {
    let stride = n * n;
    let mut out = vec![F::from_f64_lossy(0.0); batch * stride];
    for b in 0..batch {
        let base = b * stride;
        for j in 0..n {
            for i in 0..n {
                let v = if i == j {
                    (n as f64) + 2.0 + 0.01 * ((b % 17) as f64)
                } else {
                    0.08 * det_val((b * 257 + i.min(j) * 31 + i.max(j)) as u64)
                };
                out[base + i + j * n] = F::from_f64_lossy(v);
            }
        }
    }
    out
}

fn build_batched_dense<F: BenchFloat>(batch: usize, m: usize, n: usize, seed: u64) -> Vec<F> {
    let total = batch * m * n;
    (0..total)
        .map(|i| F::from_f64_lossy(det_val(seed.wrapping_add(i as u64))))
        .collect()
}

fn bench_gpu_suite<R: Runtime, F: BenchFloat>(label: &str, client: &ComputeClient<R>) {
    println!("\n=== GPU Backend: {label} ({}) ===", F::NAME);

    // ---- 1. CSR Transpose ----
    println!("\n--- 1. GPU CSR Transpose (2D Poisson) ---");
    for &g in &[100usize, 200, 500] {
        let (n, rp, ci, vals) = build_poisson_2d::<F>(g, 0.1);
        let nnz = ci.len();
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();

        for _ in 0..2 {
            let _ = csr_transpose(client, &a).unwrap();
        }
        sync_device(client);

        let inner = if g >= 500 { 3 } else { 10 };
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                let _ = csr_transpose(client, &a).unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let full_ms = median_secs(samples) * 1e3;

        let plan = CsrTransposePlan::analyze(client, &a).unwrap();
        let mut at = plan.transpose(client, &a).unwrap();
        for _ in 0..3 {
            plan.update_values(client, &a, &mut at).unwrap();
        }
        sync_device(client);

        let inner_u = if g >= 500 { 10 } else { 30 };
        let mut u_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner_u {
                plan.update_values(client, &a, &mut at).unwrap();
            }
            sync_device(client);
            u_samples.push(t0.elapsed().as_secs_f64() / inner_u as f64);
        }
        let upd_ms = median_secs(u_samples) * 1e3;
        println!(
            "  {g:>3}x{g:<3} (n={n:>6}, nnz={nnz:>7})  full={full_ms:>7.3} ms  plan_update={upd_ms:>6.3} ms"
        );
    }

    // ---- 2. CSR x Dense SpMM ----
    println!("\n--- 2. GPU CSR x Dense SpMM (2D Poisson, col-major B & C) ---");
    for &g in &[100usize, 200] {
        let (n, rp, ci, vals) = build_poisson_2d::<F>(g, 0.1);
        let nnz = ci.len();
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        for &ncols in &[8usize, 32, 64] {
            let b_h: Vec<F> = (0..n * ncols)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 17)))
                .collect();
            let b = DenseMatrix::from_col_major(client, n, ncols, &b_h).unwrap();
            let mut c = DenseMatrix::zeros(client, n, ncols);
            let one = F::from_f64_lossy(1.0);
            let zero = F::from_f64_lossy(0.0);

            for _ in 0..3 {
                csr_spmm(client, Transpose::NoTrans, one, &a, &b, zero, &mut c).unwrap();
            }
            sync_device(client);

            let inner = if g >= 200 && ncols >= 32 { 10 } else { 20 };
            let mut samples = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..inner {
                    csr_spmm(client, Transpose::NoTrans, one, &a, &b, zero, &mut c).unwrap();
                }
                sync_device(client);
                samples.push(t0.elapsed().as_secs_f64() / inner as f64);
            }
            let med = median_secs(samples);
            let gflops = (2.0 * (nnz as f64) * (ncols as f64) / med) / 1e9;
            println!(
                "  {g:>3}x{g:<3} (n={n:>5}, nnz={nnz:>6}) x {ncols:<2}  median={:>7.3} ms  ({:>6.1} GFLOP/s)",
                med * 1e3,
                gflops
            );
        }
    }

    // ---- 3. Strided-Batched GEMM ----
    println!("\n--- 3. Strided-Batched GEMM (NoTrans x NoTrans) ---");
    for &(batch, n) in &[(4096usize, 6usize), (4096, 9), (4096, 16), (512, 32)] {
        let a = BatchedDenseMatrix::from_col_major(
            client,
            batch,
            n,
            n,
            &build_batched_dense::<F>(batch, n, n, 101),
        )
        .unwrap();
        let b = BatchedDenseMatrix::from_col_major(
            client,
            batch,
            n,
            n,
            &build_batched_dense::<F>(batch, n, n, 202),
        )
        .unwrap();
        let mut c = BatchedDenseMatrix::zeros(client, batch, n, n);
        let one = F::from_f64_lossy(1.0);
        let zero = F::from_f64_lossy(0.0);

        for _ in 0..3 {
            gemm_strided_batched(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                one,
                &a,
                &b,
                zero,
                &mut c,
            )
            .unwrap();
        }
        sync_device(client);

        let inner = 20;
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                gemm_strided_batched(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    one,
                    &a,
                    &b,
                    zero,
                    &mut c,
                )
                .unwrap();
            }
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let med = median_secs(samples);
        let gflops = (2.0 * (batch as f64) * (n as f64).powi(3) / med) / 1e9;
        println!(
            "  batch={batch:<4} {n:>2}x{n:<2}  median={:>7.1} us  ({:>6.1} GFLOP/s)",
            med * 1e6,
            gflops
        );
    }

    // ---- 4. Strided-Batched Cholesky (potrf + potrs) ----
    println!("\n--- 4. Strided-Batched Cholesky (potrf + potrs) ---");
    for &(batch, n) in &[(4096usize, 6usize), (4096, 9), (4096, 16), (512, 32)] {
        let a_src = BatchedDenseMatrix::from_col_major(
            client,
            batch,
            n,
            n,
            &build_batched_spd::<F>(batch, n),
        )
        .unwrap();
        let mut a = a_src.clone_device(client);
        let b_src = BatchedDenseMatrix::from_col_major(
            client,
            batch,
            n,
            n,
            &build_batched_dense::<F>(batch, n, n, 303),
        )
        .unwrap();
        let mut b = b_src.clone_device(client);

        for _ in 0..3 {
            a.copy_from(client, &a_src).unwrap();
            let _ = potrf_strided_batched_device_status(client, &mut a).unwrap();
            b.copy_from(client, &b_src).unwrap();
            potrs_strided_batched(client, &a, &mut b).unwrap();
        }
        sync_device(client);

        let mut fac_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            a.copy_from(client, &a_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = potrf_strided_batched_device_status(client, &mut a).unwrap();
            sync_device(client);
            fac_samples.push(t0.elapsed().as_secs_f64());
        }
        let fac_med = median_secs(fac_samples);
        let fac_gflops = ((batch as f64) * (n as f64).powi(3) / 3.0 / fac_med) / 1e9;

        let mut slv_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            b.copy_from(client, &b_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            potrs_strided_batched(client, &a, &mut b).unwrap();
            sync_device(client);
            slv_samples.push(t0.elapsed().as_secs_f64());
        }
        let slv_med = median_secs(slv_samples);
        let slv_gflops = (2.0 * (batch as f64) * (n as f64).powi(3) / slv_med) / 1e9;

        println!(
            "  batch={batch:<4} {n:>2}x{n:<2}  potrf={:>7.1} us ({:>5.1} GF/s)  potrs(nrhs={n:<2})={:>7.1} us ({:>5.1} GF/s)",
            fac_med * 1e6,
            fac_gflops,
            slv_med * 1e6,
            slv_gflops
        );
    }

    // ---- 5. GPU IC(0) Preconditioner & IC(0)-PCG ----
    println!("\n--- 5. GPU IC(0) Preconditioner & IC(0)-PCG (2D Poisson, shift=0.01) ---");
    for &g in &[100usize, 200] {
        let (n, rp, ci, vals) = build_poisson_2d::<F>(g, 0.01);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let mut ic0 = Ic0Preconditioner::from_csr(client, &a).unwrap();

        for _ in 0..3 {
            ic0.refactorize_unchecked(client, &a).unwrap();
        }
        ic0.check_status(client).unwrap();
        sync_device(client);

        let inner = if g >= 200 { 5 } else { 10 };
        let mut fac_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                ic0.refactorize_unchecked(client, &a).unwrap();
            }
            sync_device(client);
            fac_samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let fac_ms = median_secs(fac_samples) * 1e3;

        let b_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(1.0 + 0.1 * ((i % 7) as f64)))
            .collect();
        let b = DeviceVec::from_slice(client, &b_h);
        let mut z = DeviceVec::zeros(client, n);
        for _ in 0..3 {
            ic0.apply(client, &b, &mut z).unwrap();
        }
        sync_device(client);
        let mut app_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                ic0.apply(client, &b, &mut z).unwrap();
            }
            sync_device(client);
            app_samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let app_ms = median_secs(app_samples) * 1e3;

        let rtol = if F::IS_F64 { 1e-6 } else { 1e-4 };
        let cfg = IterativeConfig {
            max_iters: 1000,
            rtol,
            atol: 0.0,
            ..IterativeConfig::default()
        };
        let zeros = DeviceVec::<R, F>::zeros(client, n);
        let mut x = DeviceVec::zeros(client, n);
        let rep = pcg_solve(client, &a, &ic0, &b, &mut x, &cfg).unwrap();
        sync_device(client);
        let mut pcg_samples = Vec::with_capacity(3);
        for _ in 0..3 {
            x.copy_from(client, &zeros).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = pcg_solve(client, &a, &ic0, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            pcg_samples.push(t0.elapsed().as_secs_f64());
        }
        let pcg_ms = median_secs(pcg_samples) * 1e3;
        println!(
            "  {g:>3}x{g:<3} (n={n:>5})  ic0_fac={fac_ms:>6.3} ms  ic0_apply={app_ms:>6.3} ms  IC0-PCG={pcg_ms:>7.2} ms ({:>3} iters, {:>5.1} us/it, conv={})",
            rep.iterations,
            (pcg_ms * 1e3) / (rep.iterations.max(1) as f64),
            rep.converged
        );
    }

    // ---- 6. GPU ILU(0) + BiCGSTAB & GMRES(30) ----
    println!("\n--- 6. GPU ILU(0) + BiCGSTAB & GMRES(30) (2D Convection-Diffusion) ---");
    for &g in &[100usize, 200] {
        let (n, rp, ci, vals) = build_conv_diff_2d::<F>(g, 0.01);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let mut ilu0 = Ilu0Preconditioner::from_csr(client, &a).unwrap();

        for _ in 0..3 {
            ilu0.refactorize_unchecked(client, &a).unwrap();
        }
        ilu0.check_status(client).unwrap();
        sync_device(client);
        let inner = if g >= 200 { 5 } else { 10 };
        let mut fac_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                ilu0.refactorize_unchecked(client, &a).unwrap();
            }
            sync_device(client);
            fac_samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let fac_ms = median_secs(fac_samples) * 1e3;

        let b_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(1.0 + 0.1 * ((i % 7) as f64)))
            .collect();
        let b = DeviceVec::from_slice(client, &b_h);
        let mut z = DeviceVec::zeros(client, n);
        for _ in 0..3 {
            ilu0.apply(client, &b, &mut z).unwrap();
        }
        sync_device(client);
        let mut app_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..inner {
                ilu0.apply(client, &b, &mut z).unwrap();
            }
            sync_device(client);
            app_samples.push(t0.elapsed().as_secs_f64() / inner as f64);
        }
        let app_ms = median_secs(app_samples) * 1e3;

        let rtol = if F::IS_F64 { 1e-6 } else { 1e-4 };
        let kcfg = IterativeConfig {
            max_iters: 500,
            rtol,
            atol: 0.0,
            ..IterativeConfig::default()
        };
        let zeros = DeviceVec::<R, F>::zeros(client, n);
        let mut x = DeviceVec::zeros(client, n);
        let brep = bicgstab_solve(client, &a, &ilu0, &b, &mut x, &kcfg).unwrap();
        sync_device(client);
        let mut bicg_samples = Vec::with_capacity(3);
        for _ in 0..3 {
            x.copy_from(client, &zeros).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = bicgstab_solve(client, &a, &ilu0, &b, &mut x, &kcfg).unwrap();
            sync_device(client);
            bicg_samples.push(t0.elapsed().as_secs_f64());
        }
        let bicg_ms = median_secs(bicg_samples) * 1e3;

        let gcfg = GmresConfig {
            restart: 30,
            max_iters: 500,
            rtol,
            atol: 0.0,
            ..GmresConfig::default()
        };
        x.copy_from(client, &zeros).unwrap();
        let grep = gmres_solve(client, &a, &ilu0, &b, &mut x, &gcfg).unwrap();
        sync_device(client);
        let mut gmres_samples = Vec::with_capacity(3);
        for _ in 0..3 {
            x.copy_from(client, &zeros).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = gmres_solve(client, &a, &ilu0, &b, &mut x, &gcfg).unwrap();
            sync_device(client);
            gmres_samples.push(t0.elapsed().as_secs_f64());
        }
        let gmres_ms = median_secs(gmres_samples) * 1e3;

        println!(
            "  {g:>3}x{g:<3} (n={n:>5})  ilu0_fac={fac_ms:>6.3} ms  ilu0_apply={app_ms:>6.3} ms"
        );
        println!(
            "    ILU0-BiCGSTAB={bicg_ms:>7.2} ms ({:>3} iters, {:>5.1} us/it, conv={})  ILU0-GMRES(30)={gmres_ms:>7.2} ms ({:>3} iters, {:>5.1} us/it, conv={})",
            brep.iterations,
            (bicg_ms * 1e3) / (brep.iterations.max(1) as f64),
            brep.converged,
            grep.iterations,
            (gmres_ms * 1e3) / (grep.iterations.max(1) as f64),
            grep.converged
        );
    }

    // ---- 7. Block-Jacobi, CGNR, MINRES ----
    println!("\n--- 7. Block-Jacobi (b=6), CGNR (24k x 6k), MINRES (indefinite 100x100) ---");
    {
        let (n, rp, ci, vals) = build_block_diag_spd_csr::<F>(2000, 6);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let mut bj = BlockJacobiPreconditioner::from_csr(client, &a, 6).unwrap();
        for _ in 0..3 {
            bj.refactorize(client, &a).unwrap();
        }
        sync_device(client);
        let mut u_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..20 {
                bj.refactorize(client, &a).unwrap();
            }
            sync_device(client);
            u_samples.push(t0.elapsed().as_secs_f64() / 20.0);
        }
        let upd_us = median_secs(u_samples) * 1e6;

        let b = DeviceVec::fill(client, n, F::from_f64_lossy(1.0));
        let mut z = DeviceVec::zeros(client, n);
        for _ in 0..3 {
            bj.apply(client, &b, &mut z).unwrap();
        }
        sync_device(client);
        let mut a_samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..50 {
                bj.apply(client, &b, &mut z).unwrap();
            }
            sync_device(client);
            a_samples.push(t0.elapsed().as_secs_f64() / 50.0);
        }
        let app_us = median_secs(a_samples) * 1e6;
        println!("  BlockJacobi(n={n}, b=6)  refactor={upd_us:>7.1} us  apply={app_us:>6.1} us");
    }
    {
        let (m, n) = (24_000usize, 6_000usize);
        let (rp, ci, vals) = build_rect_jacobian::<F>(m, n);
        let j = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
        let pair = CsrTransposePair::new(client, j).unwrap();
        let damp = DeviceVec::fill(client, n, F::from_f64_lossy(0.5));
        let b_h: Vec<F> = (0..m)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 77)))
            .collect();
        let b = DeviceVec::from_slice(client, &b_h);
        let zeros = DeviceVec::<R, F>::zeros(client, n);
        let mut x = DeviceVec::zeros(client, n);
        let cfg = IterativeConfig {
            max_iters: 200,
            rtol: if F::IS_F64 { 1e-6 } else { 1e-4 },
            atol: 0.0,
            ..IterativeConfig::default()
        };
        let rep = cgnr_solve(
            client,
            &pair,
            Some(&damp),
            &IdentityPreconditioner,
            &b,
            &mut x,
            &cfg,
        )
        .unwrap();
        sync_device(client);
        let mut samples = Vec::with_capacity(3);
        for _ in 0..3 {
            x.copy_from(client, &zeros).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = cgnr_solve(
                client,
                &pair,
                Some(&damp),
                &IdentityPreconditioner,
                &b,
                &mut x,
                &cfg,
            )
            .unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64());
        }
        let ms = median_secs(samples) * 1e3;
        println!(
            "  CGNR(24k x 6k, damped)   solve={ms:>7.2} ms ({:>3} iters, {:>5.1} us/it, conv={})",
            rep.iterations,
            (ms * 1e3) / (rep.iterations.max(1) as f64),
            rep.converged
        );
    }
    {
        // Symmetric indefinite saddle-like 2D stencil (alternating +/-5.0 diagonal, -1.0 off-diags).
        let (n, rp, ci, mut vals) = build_poisson_2d::<F>(100, 1.0);
        for row in 0..n {
            for k in (rp[row] as usize)..(rp[row + 1] as usize) {
                if ci[k] as usize == row {
                    vals[k] = F::from_f64_lossy(if row % 2 == 0 { 5.0 } else { -5.0 });
                }
            }
        }
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let b = DeviceVec::fill(client, n, F::from_f64_lossy(1.0));
        let zeros = DeviceVec::<R, F>::zeros(client, n);
        let mut x = DeviceVec::zeros(client, n);
        let cfg = IterativeConfig {
            max_iters: 400,
            rtol: if F::IS_F64 { 1e-6 } else { 1e-4 },
            atol: 0.0,
            ..IterativeConfig::default()
        };
        let rep = minres_solve(client, &a, &IdentityPreconditioner, &b, &mut x, &cfg).unwrap();
        sync_device(client);
        let mut samples = Vec::with_capacity(3);
        for _ in 0..3 {
            x.copy_from(client, &zeros).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = minres_solve(client, &a, &IdentityPreconditioner, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64());
        }
        let ms = median_secs(samples) * 1e3;
        println!(
            "  MINRES(100x100 indef)    solve={ms:>7.2} ms ({:>3} iters, {:>5.1} us/it, conv={})",
            rep.iterations,
            (ms * 1e3) / (rep.iterations.max(1) as f64),
            rep.converged
        );
    }
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn bench_mixed_precision<R: Runtime>(label: &str, client: &ComputeClient<R>) {
    use libresparse::{
        Ordering, RefinementConfig, SparseCholesky, mixed_precision_dense_cholesky_solve,
        mixed_precision_sparse_cholesky_solve, potrf_device_status, potrs_vec,
    };

    println!("\n--- 8. Mixed-Precision (f32 factor + f64 refinement) vs Pure f64 ({label}) ---");
    let rcfg = RefinementConfig {
        max_iters: 10,
        rtol: 1e-12,
        atol: 0.0,
    };

    // Dense SPD 1024, 2048
    for &n in &[1024usize, 2048] {
        let mut a_h = vec![0.0f64; n * n];
        for j in 0..n {
            for i in 0..n {
                a_h[i + j * n] = if i == j {
                    (n as f64) * 0.5 + 10.0
                } else {
                    0.02 * det_val((i.min(j) * 131 + i.max(j)) as u64)
                };
            }
        }
        let a_src = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
        let b_h: Vec<f64> = (0..n).map(|i| det_val(i as u64 + 999)).collect();
        let b = DeviceVec::from_slice(client, &b_h);
        let mut x = DeviceVec::zeros(client, n);

        // Warmup
        let rep = mixed_precision_dense_cholesky_solve(client, &a_src, &b, &mut x, &rcfg).unwrap();
        let mut a_f64 = a_src.clone_device(client);
        let _ = potrf_device_status(client, &mut a_f64).unwrap();
        x.copy_from(client, &b).unwrap();
        potrs_vec(client, &a_f64, &mut x).unwrap();
        sync_device(client);

        let mut mp_samples = Vec::with_capacity(3);
        for _ in 0..3 {
            sync_device(client);
            let t0 = Instant::now();
            let _ =
                mixed_precision_dense_cholesky_solve(client, &a_src, &b, &mut x, &rcfg).unwrap();
            sync_device(client);
            mp_samples.push(t0.elapsed().as_secs_f64());
        }
        let mp_ms = median_secs(mp_samples) * 1e3;

        let mut fp64_samples = Vec::with_capacity(3);
        for _ in 0..3 {
            a_f64.copy_from(client, &a_src).unwrap();
            x.copy_from(client, &b).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = potrf_device_status(client, &mut a_f64).unwrap();
            potrs_vec(client, &a_f64, &mut x).unwrap();
            sync_device(client);
            fp64_samples.push(t0.elapsed().as_secs_f64());
        }
        let fp64_ms = median_secs(fp64_samples) * 1e3;

        println!(
            "  Dense  n={n:<4}  pure_f64={fp64_ms:>7.2} ms  mixed_f32_f64={mp_ms:>7.2} ms  speedup={:>4.2}x  (iters={}, rel_res={:.1e})",
            fp64_ms / mp_ms,
            rep.iterations,
            rep.relative_residual
        );
    }

    // Sparse 2D Poisson 100x100, 150x150
    for &g in &[100usize, 150] {
        let (n, rp, ci, vals) = build_poisson_2d::<f64>(g, 0.1);
        let a_f64 = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let b_h: Vec<f64> = (0..n).map(|i| det_val(i as u64 + 777)).collect();
        let b = DeviceVec::from_slice(client, &b_h);
        let mut x = DeviceVec::zeros(client, n);

        let mut s_f32 =
            SparseCholesky::<R, f32>::analyze(client, n, &rp, &ci, Ordering::Amd).unwrap();
        let mut s_f64 =
            SparseCholesky::<R, f64>::analyze(client, n, &rp, &ci, Ordering::Amd).unwrap();

        let rep =
            mixed_precision_sparse_cholesky_solve(client, &a_f64, &mut s_f32, &b, &mut x, &rcfg)
                .unwrap();
        s_f64.factorize(client, &a_f64).unwrap();
        s_f64.solve(client, &b, &mut x).unwrap();
        sync_device(client);

        let mut mp_samples = Vec::with_capacity(3);
        for _ in 0..3 {
            sync_device(client);
            let t0 = Instant::now();
            let _ = mixed_precision_sparse_cholesky_solve(
                client, &a_f64, &mut s_f32, &b, &mut x, &rcfg,
            )
            .unwrap();
            sync_device(client);
            mp_samples.push(t0.elapsed().as_secs_f64());
        }
        let mp_ms = median_secs(mp_samples) * 1e3;

        let mut fp64_samples = Vec::with_capacity(3);
        for _ in 0..3 {
            sync_device(client);
            let t0 = Instant::now();
            s_f64.factorize(client, &a_f64).unwrap();
            s_f64.solve(client, &b, &mut x).unwrap();
            sync_device(client);
            fp64_samples.push(t0.elapsed().as_secs_f64());
        }
        let fp64_ms = median_secs(fp64_samples) * 1e3;

        println!(
            "  Sparse {g:>3}x{g:<3} (n={n:>5})  pure_f64={fp64_ms:>7.2} ms  mixed_f32_f64={mp_ms:>7.2} ms  speedup={:>4.2}x  (iters={}, rel_res={:.1e})",
            fp64_ms / mp_ms,
            rep.iterations,
            rep.relative_residual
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
        bench_mixed_precision::<CudaRuntime>("CUDA", &client);
    }

    #[cfg(feature = "wgpu-spirv")]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        bench_gpu_suite::<WgpuRuntime, f64>("WGPU-SPIRV", &client);
        bench_gpu_suite::<WgpuRuntime, f32>("WGPU-SPIRV", &client);
        bench_mixed_precision::<WgpuRuntime>("WGPU-SPIRV", &client);
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        bench_gpu_suite::<WgpuRuntime, f32>("WGPU", &client);
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    {
        eprintln!(
            "No GPU backend enabled. Run with `--features cuda`, `--features wgpu-spirv`, or `--features wgpu`."
        );
    }
}
