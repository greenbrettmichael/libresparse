//! Tier 13 GPU benchmark suite for `libresparse`:
//! 1. Matrix Functions & Sparse Krylov Actions:
//!    - `expm` (`n = 128, 256, 512`), `sqrtm` (`n = 128, 256`), `polar` (`256x256, 512x256`)
//!    - `expmv` (Arnoldi), `expmv_symmetric` (Lanczos), `zexpmv` on 2D `100x100` (`n = 10,000`)
//!      and `256x256` (`n = 65,536`) Laplacians
//! 2. Full 64-Bit Index (`i64`) Sparse Pipeline vs 32-Bit (`i32`):
//!    - `csr_spmv_op_i64`, `csr_spmm_i64` (`k = 16`), `csr_spgemm_i64`, `csr_sptrsv_i64`,
//!      `SparseCholesky64` (factor + solve) on `100x100` (`n = 10,000`) and `256x256` (`n = 65,536`)
//! 3. Zero-Copy External GPU Buffer Interop vs Host Round-Trip:
//!    - Export view latency (`vec_as_cuda_view` / `vec_as_wgpu_view`)
//!    - D2D GPU copy (`vec_from_cuda_ptr` / `vec_copy_to_cuda_ptr` / `vec_from_wgpu_buffer`)
//!      vs PCIe host round-trip (`to_vec` + `from_slice`) at `n = 1M` and `n = 16M` elements
//!
//! Run sequentially across backends:
//! - `cargo bench --bench tier13 --features cuda`
//! - `cargo bench --bench tier13 --features wgpu-spirv`
//! - `cargo bench --bench tier13 --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    Complex, ComplexCsrMatrix, ComplexDeviceVec, CsrMatrix, CsrMatrix64, CsrTriangularAnalysis,
    CsrTriangularAnalysis64, DenseMatrix, DeviceVec, Diag, ExpmvConfig, Ordering, PolarConfig,
    SparseCholesky, SparseCholesky64, SqrtmConfig, Transpose, Uplo, csr_spgemm, csr_spgemm_i64,
    csr_spmm, csr_spmm_i64, csr_spmv, csr_spmv_op_i64, csr_sptrsv, csr_sptrsv_i64, expm, expmv,
    expmv_symmetric, polar, sqrtm, zexpmv,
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

fn median_ms(mut samples: Vec<f64>) -> f64 {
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

fn det_f64(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

/// Deterministic scaled non-normal matrix with ||A||_1 ~ 6.0 (exercises scaling + Pade[13/13]).
fn make_expm_matrix<F: BenchFloat>(n: usize, seed: u64) -> Vec<F> {
    let scale = 4.0 / (n as f64);
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    for c in 0..n {
        for r in 0..n {
            let mut v = det_f64(seed + (r * n + c) as u64) * scale;
            if r == c {
                v -= 0.5;
            }
            a[c * n + r] = F::from_f64_lossy(v);
        }
    }
    a
}

/// Deterministic diagonally dominant non-symmetric matrix (eigenvalues in right half-plane).
fn make_sqrtm_matrix<F: BenchFloat>(n: usize, seed: u64) -> Vec<F> {
    let scale = 0.4 / (n as f64).sqrt();
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    for c in 0..n {
        for r in 0..n {
            let v = if r == c {
                5.0 + 2.0 * (r as f64) / (n as f64)
            } else {
                det_f64(seed + (r * n + c) as u64) * scale
            };
            a[c * n + r] = F::from_f64_lossy(v);
        }
    }
    a
}

/// Deterministic m x n matrix with controlled condition number (~100) for QDWH polar benchmark.
fn make_polar_matrix<F: BenchFloat>(m: usize, n: usize, seed: u64) -> Vec<F> {
    let scale = 0.5 / (m as f64).sqrt();
    let mut a = vec![F::from_f64_lossy(0.0); m * n];
    for c in 0..n {
        let col_scale = 10.0_f64.powf(-(c as f64) * 2.0 / (n as f64));
        for r in 0..m {
            let mut v = det_f64(seed + (r * n + c) as u64) * scale;
            if r == c {
                v += 1.5;
            }
            a[c * m + r] = F::from_f64_lossy(v * col_scale);
        }
    }
    a
}

/// 2D 5-point Dirichlet Laplacian in both i64 and i32 CSR + Lower triangular part for SpTRSV.
#[allow(clippy::type_complexity)]
fn make_laplacian_2d<F: BenchFloat>(
    gx: usize,
    gy: usize,
) -> (
    usize,
    Vec<i64>,
    Vec<i64>,
    Vec<i32>,
    Vec<i32>,
    Vec<F>,
    Vec<i64>,
    Vec<i64>,
    Vec<i32>,
    Vec<i32>,
    Vec<F>,
) {
    let n = gx * gy;
    let mut rp64 = Vec::with_capacity(n + 1);
    let mut ci64 = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    let mut l_rp64 = Vec::with_capacity(n + 1);
    let mut l_ci64 = Vec::with_capacity(3 * n);
    let mut l_vals = Vec::with_capacity(3 * n);

    rp64.push(0i64);
    l_rp64.push(0i64);
    for y in 0..gy {
        for x in 0..gx {
            let row = y * gx + x;
            if y > 0 {
                let c = (row - gx) as i64;
                ci64.push(c);
                vals.push(F::from_f64_lossy(-1.0));
                l_ci64.push(c);
                l_vals.push(F::from_f64_lossy(-1.0));
            }
            if x > 0 {
                let c = (row - 1) as i64;
                ci64.push(c);
                vals.push(F::from_f64_lossy(-1.0));
                l_ci64.push(c);
                l_vals.push(F::from_f64_lossy(-1.0));
            }
            ci64.push(row as i64);
            vals.push(F::from_f64_lossy(4.0));
            l_ci64.push(row as i64);
            l_vals.push(F::from_f64_lossy(4.0));
            if x + 1 < gx {
                ci64.push((row + 1) as i64);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if y + 1 < gy {
                ci64.push((row + gx) as i64);
                vals.push(F::from_f64_lossy(-1.0));
            }
            rp64.push(ci64.len() as i64);
            l_rp64.push(l_ci64.len() as i64);
        }
    }
    let rp32: Vec<i32> = rp64.iter().map(|&v| v as i32).collect();
    let ci32: Vec<i32> = ci64.iter().map(|&v| v as i32).collect();
    let l_rp32: Vec<i32> = l_rp64.iter().map(|&v| v as i32).collect();
    let l_ci32: Vec<i32> = l_ci64.iter().map(|&v| v as i32).collect();
    (
        n, rp64, ci64, rp32, ci32, vals, l_rp64, l_ci64, l_rp32, l_ci32, l_vals,
    )
}

fn bench_op<R: Runtime, G: FnMut()>(
    client: &ComputeClient<R>,
    warmup: usize,
    iters: usize,
    mut f: G,
) -> f64 {
    for _ in 0..warmup {
        f();
        sync_device(client);
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        sync_device(client);
        let t0 = Instant::now();
        f();
        sync_device(client);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median_ms(times)
}

fn run_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend_label: &str) {
    println!(
        "\n========================================================================\n\
         Tier 13 Benchmark — {backend_label} ({})\n\
         ========================================================================",
        F::NAME
    );

    // ------------------------------------------------------------------------
    // Pillar 1A: Dense Matrix Functions (expm, sqrtm, polar)
    // ------------------------------------------------------------------------
    println!("\n[Pillar 1A] Dense Matrix Functions (expm, sqrtm, polar)");
    for &n in &[128usize, 256, 512] {
        let a_h = make_expm_matrix::<F>(n, 100 + n as u64);
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_h).unwrap();
        let ms = bench_op(client, 1, 5, || {
            let _e = expm(client, &a).unwrap();
        });
        println!("  expm        n={n:4} : {ms:8.3} ms");
    }

    let scfg = SqrtmConfig {
        max_iters: 40,
        tol: if F::is_f64() { 1e-12 } else { 1e-5 },
        determinantal_scaling: true,
    };
    for &n in &[128usize, 256] {
        let a_h = make_sqrtm_matrix::<F>(n, 200 + n as u64);
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_h).unwrap();
        let mut last_iters = 0usize;
        let ms = bench_op(client, 1, 5, || {
            let res = sqrtm(client, &a, &scfg).unwrap();
            last_iters = res.iterations;
        });
        println!("  sqrtm       n={n:4} : {ms:8.3} ms  (iters={last_iters})");
    }

    let pcfg = PolarConfig {
        max_iters: 12,
        tol: if F::is_f64() { 1e-12 } else { 1e-5 },
        initial_lower_bound: 0.0,
    };
    for &(m, n) in &[(256usize, 256usize), (512, 256)] {
        let a_h = make_polar_matrix::<F>(m, n, 300 + m as u64);
        let a = DenseMatrix::<R, F>::from_col_major(client, m, n, &a_h).unwrap();
        let mut last_iters = 0usize;
        let ms = bench_op(client, 1, 5, || {
            let res = polar(client, &a, &pcfg).unwrap();
            last_iters = res.iterations;
        });
        println!("  polar   {m:3}x{n:<3}      : {ms:8.3} ms  (iters={last_iters})");
    }

    // ------------------------------------------------------------------------
    // Pillar 1B: Sparse Krylov Exponential Actions (expmv / expmv_sym / zexpmv)
    // ------------------------------------------------------------------------
    println!("\n[Pillar 1B] Sparse Krylov Actions (expmv / expmv_symmetric / zexpmv, t=-0.05)");
    let ecfg = ExpmvConfig {
        krylov_dim: 30,
        tol: if F::is_f64() { 1e-10 } else { 1e-5 },
        max_substeps: 200,
        norm_hint: 8.0,
    };
    for &(gx, gy) in &[(100usize, 100usize), (256, 256)] {
        let (n, rp64, ci64, rp32, ci32, vals, _, _, _, _, _) = make_laplacian_2d::<F>(gx, gy);
        let csr64 = CsrMatrix64::<R, F>::from_host(client, n, n, &rp64, &ci64, &vals).unwrap();
        let v_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(((i as f64) * 0.17).sin()))
            .collect();
        let v = DeviceVec::<R, F>::from_slice(client, &v_h);

        let mut mv_arn = 0usize;
        let ms_arn = bench_op(client, 1, 3, || {
            let res = expmv(client, &csr64, -0.05, &v, &ecfg).unwrap();
            mv_arn = res.matvecs;
        });
        println!(
            "  expmv (Arnoldi, i64)  {gx}x{gy} (n={n:6}) : {ms_arn:8.3} ms  (matvecs={mv_arn})"
        );

        let mut mv_lan = 0usize;
        let ms_lan = bench_op(client, 1, 3, || {
            let res = expmv_symmetric(client, &csr64, -0.05, &v, &ecfg).unwrap();
            mv_lan = res.matvecs;
        });
        println!(
            "  expmv_sym (Lanczos)   {gx}x{gy} (n={n:6}) : {ms_lan:8.3} ms  (matvecs={mv_lan})"
        );

        let im_zeros = vec![F::from_f64_lossy(0.0); vals.len()];
        let zcsr = ComplexCsrMatrix::<R, F>::from_csr_real_imag(
            client, n, n, &rp32, &ci32, &vals, &im_zeros,
        )
        .unwrap();
        let psi_im: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(((i as f64) * 0.29).cos()))
            .collect();
        let psi = ComplexDeviceVec::<R, F>::from_real_imag(client, &v_h, &psi_im).unwrap();
        let mut mv_z = 0usize;
        let ms_z = bench_op(client, 1, 3, || {
            let res = zexpmv(client, &zcsr, Complex::new(0.0, -0.05), &psi, &ecfg).unwrap();
            mv_z = res.matvecs;
        });
        println!("  zexpmv (Schrodinger)  {gx}x{gy} (n={n:6}) : {ms_z:8.3} ms  (matvecs={mv_z})");
    }

    // ------------------------------------------------------------------------
    // Pillar 2: 64-Bit Index (i64) Sparse Pipeline vs 32-Bit (i32)
    // ------------------------------------------------------------------------
    println!("\n[Pillar 2] Full 64-Bit Index (CsrMatrix64) vs 32-Bit (CsrMatrix)");
    for &(gx, gy) in &[(100usize, 100usize), (256, 256)] {
        let (n, rp64, ci64, rp32, ci32, vals, l_rp64, l_ci64, l_rp32, l_ci32, l_vals) =
            make_laplacian_2d::<F>(gx, gy);
        let nnz = vals.len();
        let a64 = CsrMatrix64::<R, F>::from_host(client, n, n, &rp64, &ci64, &vals).unwrap();
        let a32 = CsrMatrix::<R, F>::from_host(client, n, n, &rp32, &ci32, &vals).unwrap();
        let l64 = CsrMatrix64::<R, F>::from_host(client, n, n, &l_rp64, &l_ci64, &l_vals).unwrap();
        let l32 = CsrMatrix::<R, F>::from_host(client, n, n, &l_rp32, &l_ci32, &l_vals).unwrap();

        let x_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(1.0 + 0.001 * (i % 97) as f64))
            .collect();
        let x = DeviceVec::<R, F>::from_slice(client, &x_h);
        let mut y = DeviceVec::<R, F>::zeros(client, n);

        let one = F::from_f64_lossy(1.0);
        let zero = F::from_f64_lossy(0.0);

        let spmv64_ms = bench_op(client, 3, 7, || {
            csr_spmv_op_i64(client, Transpose::NoTrans, one, &a64, &x, zero, &mut y).unwrap();
        });
        let spmv32_ms = bench_op(client, 3, 7, || {
            csr_spmv(client, one, &a32, &x, zero, &mut y).unwrap();
        });
        println!(
            "  {gx}x{gy} (n={n:6}, nnz={nnz:6}) SpMV   : i64 = {:7.3} us | i32 = {:7.3} us | ratio = {:.2}x",
            spmv64_ms * 1e3,
            spmv32_ms * 1e3,
            spmv32_ms / spmv64_ms
        );

        let k_rhs = 16usize;
        let b_h: Vec<F> = (0..(n * k_rhs))
            .map(|i| F::from_f64_lossy(((i % 101) as f64) * 0.01))
            .collect();
        let b_mat = DenseMatrix::<R, F>::from_col_major(client, n, k_rhs, &b_h).unwrap();
        let mut c_mat = DenseMatrix::<R, F>::zeros(client, n, k_rhs);

        let spmm64_ms = bench_op(client, 3, 7, || {
            csr_spmm_i64(
                client,
                Transpose::NoTrans,
                one,
                &a64,
                &b_mat,
                zero,
                &mut c_mat,
            )
            .unwrap();
        });
        let spmm32_ms = bench_op(client, 3, 7, || {
            csr_spmm(
                client,
                Transpose::NoTrans,
                one,
                &a32,
                &b_mat,
                zero,
                &mut c_mat,
            )
            .unwrap();
        });
        println!(
            "  {gx}x{gy} (k=16)             SpMM   : i64 = {:7.3} us | i32 = {:7.3} us | ratio = {:.2}x",
            spmm64_ms * 1e3,
            spmm32_ms * 1e3,
            spmm32_ms / spmm64_ms
        );

        let spgemm64_ms = bench_op(client, 1, 5, || {
            let _c = csr_spgemm_i64(client, &a64, &a64).unwrap();
        });
        let spgemm32_ms = bench_op(client, 1, 5, || {
            let _c = csr_spgemm(client, &a32, &a32).unwrap();
        });
        println!(
            "  {gx}x{gy} (A*A)              SpGEMM : i64 = {:7.3} ms | i32 = {:7.3} ms | ratio = {:.2}x",
            spgemm64_ms,
            spgemm32_ms,
            spgemm32_ms / spgemm64_ms
        );

        let an64 = CsrTriangularAnalysis64::analyze_csr64(client, &l64, Uplo::Lower).unwrap();
        let an32 = CsrTriangularAnalysis::analyze_csr(client, &l32, Uplo::Lower).unwrap();
        let sptrsv64_ms = bench_op(client, 3, 7, || {
            csr_sptrsv_i64(client, &an64, Diag::NonUnit, &l64, &x, &mut y).unwrap();
        });
        let sptrsv32_ms = bench_op(client, 3, 7, || {
            csr_sptrsv(client, &l32, &an32, Diag::NonUnit, &x, &mut y).unwrap();
        });
        println!(
            "  {gx}x{gy} (Lower)            SpTRSV : i64 = {:7.3} us | i32 = {:7.3} us | ratio = {:.2}x",
            sptrsv64_ms * 1e3,
            sptrsv32_ms * 1e3,
            sptrsv32_ms / sptrsv64_ms
        );

        let mut chol64 =
            SparseCholesky64::<R, F>::analyze_csr64(client, &a64, Ordering::NestedDissection)
                .unwrap();
        let mut chol32 =
            SparseCholesky::<R, F>::analyze_csr(client, &a32, Ordering::NestedDissection).unwrap();
        let cf64_ms = bench_op(client, 1, 5, || {
            chol64.factorize(client, &a64).unwrap();
        });
        let cf32_ms = bench_op(client, 1, 5, || {
            chol32.factorize(client, &a32).unwrap();
        });
        let cs64_ms = bench_op(client, 2, 5, || {
            chol64.solve(client, &x, &mut y).unwrap();
        });
        let cs32_ms = bench_op(client, 2, 5, || {
            chol32.solve(client, &x, &mut y).unwrap();
        });
        println!(
            "  {gx}x{gy} (ND)     Cholesky Factor  : i64 = {:7.3} ms | i32 = {:7.3} ms | ratio = {:.2}x",
            cf64_ms,
            cf32_ms,
            cf32_ms / cf64_ms
        );
        println!(
            "  {gx}x{gy} (ND)     Cholesky Solve   : i64 = {:7.3} ms | i32 = {:7.3} ms | ratio = {:.2}x",
            cs64_ms,
            cs32_ms,
            cs32_ms / cs64_ms
        );
    }
}

#[cfg(feature = "cuda")]
fn run_cuda_interop_bench<F: BenchFloat>(client: &ComputeClient<cubecl::cuda::CudaRuntime>) {
    use libresparse::{
        cuda_ctx_synchronize, cuda_device_alloc, cuda_device_free, vec_as_cuda_view,
        vec_copy_to_cuda_ptr, vec_from_cuda_ptr,
    };

    println!(
        "\n[Pillar 3] CUDA Zero-Copy View & D2D Interop vs PCIe Host Round-Trip ({})",
        F::NAME
    );
    for &n in &[1_000_000usize, 16_000_000usize] {
        let bytes = n * core::mem::size_of::<F>();
        let mb = bytes as f64 / (1024.0 * 1024.0);
        let v = DeviceVec::<cubecl::cuda::CudaRuntime, F>::zeros(client, n);
        let ext_ptr = cuda_device_alloc(bytes).unwrap();
        sync_device(client);

        // 0-copy view export latency
        let view_ms = bench_op(client, 2, 7, || {
            let vw = vec_as_cuda_view(client, &v).unwrap();
            std::hint::black_box(vw.cu_device_ptr());
        });

        // D2D export (DeviceVec -> external CUdeviceptr via cuMemcpyDtoD_v2)
        let d2d_ms = bench_op(client, 2, 7, || {
            unsafe { vec_copy_to_cuda_ptr(client, &v, ext_ptr).unwrap() };
            cuda_ctx_synchronize().unwrap();
        });
        let d2d_gbps = (2.0 * bytes as f64) / (d2d_ms * 1e6);

        // D2D import (external CUdeviceptr -> new DeviceVec via cuMemcpyDtoD_v2)
        let d2d_in_ms = bench_op(client, 2, 5, || {
            let imported = unsafe { vec_from_cuda_ptr::<F>(client, ext_ptr, n).unwrap() };
            std::hint::black_box(imported.len());
        });

        // Baseline PCIe host round-trip (to_vec + from_slice)
        let host_rt_ms = bench_op(client, 1, 5, || {
            let h = v.to_vec(client).unwrap();
            let v2 = DeviceVec::<cubecl::cuda::CudaRuntime, F>::from_slice(client, &h);
            std::hint::black_box(v2.len());
        });

        println!(
            "  n={n:8} ({mb:6.1} MB) | view: {:6.3} ms | D2D out: {:6.3} ms ({d2d_gbps:6.1} GB/s) | D2D in: {:6.3} ms | Host RT: {:6.3} ms | D2D vs Host RT: {:5.1}x",
            view_ms,
            d2d_ms,
            d2d_in_ms,
            host_rt_ms,
            host_rt_ms / d2d_ms
        );

        unsafe { cuda_device_free(ext_ptr).unwrap() };
    }
}

#[cfg(all(feature = "wgpu", not(feature = "cuda")))]
fn run_wgpu_interop_bench<F: BenchFloat>(
    client: &ComputeClient<cubecl::wgpu::WgpuRuntime>,
    setup: &cubecl::wgpu::WgpuSetup,
    label: &str,
) {
    use libresparse::{vec_as_wgpu_view, vec_copy_to_wgpu_buffer, vec_from_wgpu_buffer};

    println!(
        "\n[Pillar 3] {label} Zero-Copy View & D2D Interop vs Host Round-Trip ({})",
        F::NAME
    );
    for &n in &[1_000_000usize, 16_000_000usize] {
        let bytes = (n * core::mem::size_of::<F>()) as u64;
        let mb = bytes as f64 / (1024.0 * 1024.0);
        let v = DeviceVec::<cubecl::wgpu::WgpuRuntime, F>::zeros(client, n);
        let ext_buf = setup.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tier13_bench_ext_buf"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        sync_device(client);

        let view_ms = bench_op(client, 2, 7, || {
            let vw = vec_as_wgpu_view(client, &v).unwrap();
            std::hint::black_box(vw.offset());
        });

        let d2d_ms = bench_op(client, 2, 7, || {
            vec_copy_to_wgpu_buffer(client, &setup.device, &setup.queue, &v, &ext_buf, 0).unwrap();
        });
        let d2d_gbps = (2.0 * bytes as f64) / (d2d_ms * 1e6);

        let d2d_in_ms = bench_op(client, 2, 5, || {
            let imported =
                vec_from_wgpu_buffer::<F>(client, &setup.device, &setup.queue, &ext_buf, 0, n)
                    .unwrap();
            std::hint::black_box(imported.len());
        });

        let host_rt_ms = bench_op(client, 1, 5, || {
            let h = v.to_vec(client).unwrap();
            let v2 = DeviceVec::<cubecl::wgpu::WgpuRuntime, F>::from_slice(client, &h);
            std::hint::black_box(v2.len());
        });

        println!(
            "  n={n:8} ({mb:6.1} MB) | view: {:6.3} ms | D2D out: {:6.3} ms ({d2d_gbps:6.1} GB/s) | D2D in: {:6.3} ms | Host RT: {:6.3} ms | D2D vs Host RT: {:5.1}x",
            view_ms,
            d2d_ms,
            d2d_in_ms,
            host_rt_ms,
            host_rt_ms / d2d_ms
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
        run_suite::<cubecl::cuda::CudaRuntime, f64>(&client, "CUDA");
        run_cuda_interop_bench::<f64>(&client);
        run_suite::<cubecl::cuda::CudaRuntime, f32>(&client, "CUDA");
        run_cuda_interop_bench::<f32>(&client);
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let (ctx, setup) = libresparse::GpuContext::<cubecl::wgpu::WgpuRuntime>::wgpu_with_setup();
        let client = ctx.client();
        run_suite::<cubecl::wgpu::WgpuRuntime, f64>(client, "WGPU-SPIRV");
        run_wgpu_interop_bench::<f64>(client, &setup, "WGPU-SPIRV");
        run_suite::<cubecl::wgpu::WgpuRuntime, f32>(client, "WGPU-SPIRV");
        run_wgpu_interop_bench::<f32>(client, &setup, "WGPU-SPIRV");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let (ctx, setup) = libresparse::GpuContext::<cubecl::wgpu::WgpuRuntime>::wgpu_with_setup();
        let client = ctx.client();
        run_suite::<cubecl::wgpu::WgpuRuntime, f32>(client, "WGPU (WGSL)");
        run_wgpu_interop_bench::<f32>(client, &setup, "WGPU (WGSL)");
    }
}
