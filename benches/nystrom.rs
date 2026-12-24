//! Randomized Nyström Approximation & Nyström-PCG Preconditioner Benchmark Suite.
//!
//! Workloads:
//! 1. Dense RBF Kernel Ridge Regression `(K + mu * I) x = b` (`n = 2048` and `n = 4096`):
//!    - `nystrom_approx_dense` latency & relative Frobenius accuracy (Gaussian vs SRHT sketch)
//!    - Unpreconditioned PCG vs Frangella–Tropp–Udell Nyström-PCG (Gaussian & SRHT)
//!    - Zero-recomputation regularization sweep via `NystromPreconditioner::update_regularization`
//! 2. Matrix-Free Spiked Sparse 2D Laplacian Inverse Problem `(L + V * diag(w) * V^T + mu * I) x = b` (`64x64`, `n = 4096`):
//!    - Unpreconditioned PCG vs Nyström-PCG
//!
//! Run across backends:
//! - `cargo bench --bench nystrom --features cuda`
//! - `cargo bench --bench nystrom --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench nystrom --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    Backend, CsrMatrix, DenseMatrix, DeviceVec, IdentityPreconditioner, IterativeConfig,
    LinearOperator, NystromConfig, NystromPreconditioner, NystromSketch, Result as LsResult,
    Scalar, ShiftedOperator, Transpose, csr_spmv, gemv, nystrom_approx_dense, pcg_solve,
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

/// Build an `n x n` dense RBF kernel matrix `K_{ij} = exp(-||x_i - x_j||^2 / (2 * sigma^2))`
/// from `n` points in `R^dim` (column-major).
fn build_rbf_kernel<F: BenchFloat>(n: usize, dim: usize, sigma: f64) -> Vec<F> {
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    let mut pts = vec![0.0f64; n * dim];
    for p in &mut pts {
        *p = lcg(&mut st);
    }
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut k = vec![F::from_f64_lossy(0.0); n * n];
    for j in 0..n {
        let pj = &pts[j * dim..(j + 1) * dim];
        for i in 0..n {
            let pi = &pts[i * dim..(i + 1) * dim];
            let mut d2 = 0.0;
            for d in 0..dim {
                let diff = pi[d] - pj[d];
                d2 += diff * diff;
            }
            k[j * n + i] = F::from_f64_lossy((-d2 * inv_2s2).exp());
        }
    }
    k
}

/// Build a 2D 5-point Dirichlet Laplacian on an `nx x nx` grid (SPD CSR).
fn build_2d_laplacian_csr<R: Backend, F: BenchFloat>(
    client: &ComputeClient<R>,
    nx: usize,
) -> CsrMatrix<R, F> {
    let n = nx * nx;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    row_ptr.push(0i32);
    for iy in 0..nx {
        for ix in 0..nx {
            let row = iy * nx + ix;
            if iy > 0 {
                col_idx.push((row - nx) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if ix > 0 {
                col_idx.push((row - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            col_idx.push(row as i32);
            vals.push(F::from_f64_lossy(4.0));
            if ix + 1 < nx {
                col_idx.push((row + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if iy + 1 < nx {
                col_idx.push((row + nx) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            row_ptr.push(col_idx.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &row_ptr, &col_idx, &vals).unwrap()
}

/// Matrix-free SPD operator `A x = L x + V (V^T x)` representing a sparse prior
/// plus a strong low-rank dense data-misfit Hessian (`V` has shape `n x r`).
struct SpikedLaplacianOp<R: Backend, F: Scalar> {
    laplacian: CsrMatrix<R, F>,
    v: DenseMatrix<R, F>,
}

impl<R: Backend, F: Scalar> LinearOperator<R, F> for SpikedLaplacianOp<R, F> {
    fn nrows(&self) -> usize {
        self.laplacian.nrows()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> LsResult<()> {
        let r = self.v.ncols();
        let mut t = DeviceVec::<R, F>::zeros(client, r);
        csr_spmv(client, F::one(), &self.laplacian, x, F::zero(), y)?;
        gemv(
            client,
            Transpose::Trans,
            F::one(),
            &self.v,
            x,
            F::zero(),
            &mut t,
        )?;
        gemv(
            client,
            Transpose::NoTrans,
            F::one(),
            &self.v,
            &t,
            F::one(),
            y,
        )?;
        Ok(())
    }
}

fn bench_rbf_krr<R: Backend, F: BenchFloat>(
    client: &ComputeClient<R>,
    backend_label: &str,
    n: usize,
    rank: usize,
    oversampling: usize,
    mu: f64,
) {
    let label = format!("{backend_label}/{}", F::NAME);
    let is_f64 = std::mem::size_of::<F>() == 8;
    let rtol = if is_f64 { 1e-8 } else { 1e-4 };

    let k_host = build_rbf_kernel::<F>(n, 3, 1.2);
    let k_gpu = DenseMatrix::from_col_major(client, n, n, &k_host).unwrap();

    let mut st = 0x1234_5678_9ABC_DEF0u64;
    let b_host: Vec<F> = (0..n).map(|_| F::from_f64_lossy(lcg(&mut st))).collect();
    let b_gpu = DeviceVec::from_slice(client, &b_host);
    let zeros = DeviceVec::<R, F>::zeros(client, n);

    let shifted = ShiftedOperator::new(&k_gpu, mu);
    let pcg_cfg = IterativeConfig {
        rtol,
        max_iters: 1000,
        ..Default::default()
    };

    // 1. Unpreconditioned PCG baseline
    let id = IdentityPreconditioner;
    let mut x_unp = DeviceVec::<R, F>::zeros(client, n);
    let mut unp_rep = None;
    let unp_ms = bench_gpu(client, 1, 3, || {
        x_unp.copy_from(client, &zeros).unwrap();
        unp_rep = Some(pcg_solve(client, &shifted, &id, &b_gpu, &mut x_unp, &pcg_cfg).unwrap());
    });
    let ur = unp_rep.unwrap();
    println!(
        "[{label:<18}] RBF n={n:4} mu={mu:.0e} Unprecond PCG:     {unp_ms:8.2} ms  iters={:4} conv={} res={:.2e}",
        ur.iterations, ur.converged, ur.residual_norm
    );

    // 2. Gaussian vs SRHT Nyström approx + Nyström-PCG
    for (sketch_name, sketch) in [
        ("Gaussian", NystromSketch::Gaussian),
        ("SRHT    ", NystromSketch::Srht),
    ] {
        let cfg = NystromConfig::new(rank)
            .with_oversampling(oversampling)
            .with_sketch(sketch)
            .with_seed(42);

        let setup_ms = bench_gpu(client, 1, 3, || {
            let _ = nystrom_approx_dense(client, &k_gpu, cfg).unwrap();
        });

        let approx = nystrom_approx_dense(client, &k_gpu, cfg).unwrap();
        let d_eff = approx.effective_dimension(mu);
        let precond = approx.into_preconditioner(client, mu).unwrap();

        let mut x_nys = DeviceVec::<R, F>::zeros(client, n);
        let mut nys_rep = None;
        let solve_ms = bench_gpu(client, 1, 5, || {
            x_nys.copy_from(client, &zeros).unwrap();
            nys_rep =
                Some(pcg_solve(client, &shifted, &precond, &b_gpu, &mut x_nys, &pcg_cfg).unwrap());
        });
        let nr = nys_rep.unwrap();
        let total_ms = setup_ms + solve_ms;
        let speedup = unp_ms / total_ms;
        println!(
            "[{label:<18}] RBF n={n:4} {sketch_name} (r={rank:2}+p={oversampling:2}): setup={setup_ms:6.2} ms  solve={solve_ms:6.2} ms  total={total_ms:6.2} ms ({speedup:5.2}x)  iters={:3} d_eff={d_eff:5.1} res={:.2e}",
            nr.iterations, nr.residual_norm
        );

        // 3. Regularization sweep (zero-recomputation update_regularization) for Gaussian
        if matches!(sketch, NystromSketch::Gaussian) && n == 4096 {
            let mut p_sweep = precond;
            let mus = [1e-2, 1e-3, 1e-4, 1e-5];
            let t0 = Instant::now();
            let mut sweep_iters = Vec::new();
            for &m in &mus {
                p_sweep.update_regularization(client, m).unwrap();
                let op_m = ShiftedOperator::new(&k_gpu, m);
                x_nys.copy_from(client, &zeros).unwrap();
                let rep_m =
                    pcg_solve(client, &op_m, &p_sweep, &b_gpu, &mut x_nys, &pcg_cfg).unwrap();
                sweep_iters.push(rep_m.iterations);
            }
            let _ = cubecl::future::block_on(client.sync());
            let sweep_ms = t0.elapsed().as_secs_f64() * 1e3;
            println!(
                "[{label:<18}] RBF n={n:4} 4-mu reg sweep (1 sketch): {sweep_ms:7.2} ms  iters={sweep_iters:?}"
            );
        }
    }
}

fn bench_spiked_laplacian<R: Backend, F: BenchFloat>(
    client: &ComputeClient<R>,
    backend_label: &str,
    nx: usize,
    spike_rank: usize,
) {
    let label = format!("{backend_label}/{}", F::NAME);
    let is_f64 = std::mem::size_of::<F>() == 8;
    let rtol = if is_f64 { 1e-8 } else { 1e-4 };
    let n = nx * nx;

    let lap = build_2d_laplacian_csr::<R, F>(client, nx);

    // Construct V (n x spike_rank) with large spike amplitudes (~5e4) modeling a strong low-rank data-misfit Hessian
    let mut st = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut v_host = vec![F::from_f64_lossy(0.0); n * spike_rank];
    let inv_sqrt_n = 1.0 / (n as f64).sqrt();
    for j in 0..spike_rank {
        let amp = (5e4 / ((j + 1) as f64)).sqrt() * inv_sqrt_n;
        for i in 0..n {
            v_host[j * n + i] = F::from_f64_lossy(lcg(&mut st) * amp);
        }
    }
    let v_gpu = DenseMatrix::from_col_major(client, n, spike_rank, &v_host).unwrap();
    let op = SpikedLaplacianOp {
        laplacian: lap,
        v: v_gpu,
    };

    let b_host: Vec<F> = (0..n).map(|_| F::from_f64_lossy(lcg(&mut st))).collect();
    let b_gpu = DeviceVec::from_slice(client, &b_host);
    let zeros = DeviceVec::<R, F>::zeros(client, n);
    let mu = 1e-2;
    let shifted = ShiftedOperator::new(&op, mu);
    let pcg_cfg = IterativeConfig {
        rtol,
        max_iters: 1000,
        ..Default::default()
    };

    let id = IdentityPreconditioner;
    let mut x = DeviceVec::<R, F>::zeros(client, n);
    let mut unp_rep = None;
    let unp_ms = bench_gpu(client, 1, 3, || {
        x.copy_from(client, &zeros).unwrap();
        unp_rep = Some(pcg_solve(client, &shifted, &id, &b_gpu, &mut x, &pcg_cfg).unwrap());
    });
    let ur = unp_rep.unwrap();

    let cfg = NystromConfig::new(48)
        .with_oversampling(16)
        .with_sketch(NystromSketch::Gaussian)
        .with_seed(99);
    let mut precond_opt = None;
    let setup_ms = bench_gpu(client, 1, 3, || {
        precond_opt = Some(NystromPreconditioner::from_operator(client, &op, mu, cfg).unwrap());
    });
    let precond = precond_opt.unwrap();
    let mut nys_rep = None;
    let solve_ms = bench_gpu(client, 1, 3, || {
        x.copy_from(client, &zeros).unwrap();
        nys_rep = Some(pcg_solve(client, &shifted, &precond, &b_gpu, &mut x, &pcg_cfg).unwrap());
    });
    let nr = nys_rep.unwrap();

    println!(
        "[{label:<18}] SpikedLap {nx}x{nx} (r={spike_rank}) Unprecond: {unp_ms:7.2} ms iters={:4} | Nystrom: setup={setup_ms:6.2} ms solve={solve_ms:6.2} ms iters={:4}",
        ur.iterations, nr.iterations
    );
}

fn run_suite<R: Backend, F: BenchFloat>(client: &ComputeClient<R>, backend_label: &str) {
    println!(
        "\n=== Randomized Nystrom & Nystrom-PCG Benchmark ({backend_label} / {}) ===",
        F::NAME
    );
    bench_rbf_krr::<R, F>(client, backend_label, 2048, 64, 16, 1e-4);
    bench_rbf_krr::<R, F>(client, backend_label, 4096, 64, 16, 1e-4);
    bench_spiked_laplacian::<R, F>(client, backend_label, 64, 24);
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
