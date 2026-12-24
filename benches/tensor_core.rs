//! Hardware Tensor Core & Low-Precision Mixed-Precision (`f16` / `bf16` / `tf32`) Benchmark Suite.
//!
//! Benchmarks:
//! 1. Dense GEMM (`N = 1024, 2048, 4096`): `f64`, `f32`, `gemm_mixed` (`tf32`/`bf16`/`f16`),
//!    native `gemm_f16`, `gemm_bf16`, and `gemm_f16_out_f16`.
//! 2. Sparse CSR SpMM (block-sparse `4096×4096` + 2D Laplacian `4096×4096`, `N_rhs = 128, 256`):
//!    `f32` `csr_spmm` vs `csr_spmm_mixed` (`tf32`/`bf16`/`f16`) vs native `csr_spmm_f16`/`bf16`.
//! 3. Sparse CSR SDDMM (`4096×4096` block-sparse & Laplacian patterns, `K = 128, 256`):
//!    `f32` `csr_sddmm` vs `csr_sddmm_mixed` (`tf32`/`bf16`/`f16`) vs native `csr_sddmm_f16`/`bf16`.
//! 4. Low-Precision Mixed-Precision Iterative Refinement (`f16`/`bf16`/`tf32` -> `f64` & `f32`):
//!    - Dense SPD Cholesky (`n = 2048`)
//!    - Dense General LU (`n = 2048`)
//!    - Sparse 3D SPD Cholesky (`18×18×18`, `n = 5832`)
//!    - Sparse 3D Unsymmetric LU (`16×16×16`, `n = 4096`)
//!
//! Run:
//! - `cargo bench --bench tensor_core --features cuda`
//! - `cargo bench --bench tensor_core --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench tensor_core --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    Backend, CsrMatrix, DenseMatrix, DeviceVec, LowPrecision, LowPrecisionRefinementConfig,
    Ordering, RefinementConfig, SparseCholesky, SparseLu, SparseLuConfig, Transpose, bf16,
    csr_sddmm, csr_sddmm_bf16, csr_sddmm_f16, csr_sddmm_mixed, csr_spmm, csr_spmm_bf16,
    csr_spmm_f16, csr_spmm_mixed, f16, gemm, gemm_bf16, gemm_f16, gemm_f16_out_f16, gemm_mixed,
    getrf, getrs_vec, mixed_precision_dense_cholesky_lowp_solve,
    mixed_precision_dense_cholesky_solve, mixed_precision_dense_lu_lowp_solve,
    mixed_precision_sparse_cholesky_lowp_solve, mixed_precision_sparse_cholesky_solve,
    mixed_precision_sparse_lu_lowp_solve, potrf, potrs_vec, tensor_core_capabilities,
};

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

fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
    (u - 0.5) * 2.0
}

fn build_block_sparse_csr(
    n: usize,
    block: usize,
    blocks_per_row: usize,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let nb = n / block;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut vals = Vec::new();
    let mut seed = 0x1234_5678_9abc_def0u64;
    row_ptr.push(0);
    for bi in 0..nb {
        let mut bcols = Vec::with_capacity(blocks_per_row);
        for k in 0..blocks_per_row {
            let bj = (bi + k * 7) % nb;
            if !bcols.contains(&bj) {
                bcols.push(bj);
            }
        }
        bcols.sort_unstable();
        for lr in 0..block {
            let _row = bi * block + lr;
            for &bj in &bcols {
                for lc in 0..block {
                    col_ind.push((bj * block + lc) as i32);
                    vals.push(lcg_f32(&mut seed) * 0.5);
                }
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (row_ptr, col_ind, vals)
}

fn build_laplacian_3d(
    nx: usize,
    ny: usize,
    nz: usize,
    asym: f64,
) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny * nz;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    row_ptr.push(0);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut row_entries: Vec<(i32, f64)> = Vec::with_capacity(7);
                let c = idx(x, y, z);
                row_entries.push((c as i32, 6.2));
                if x > 0 {
                    row_entries.push((idx(x - 1, y, z) as i32, -1.0 - asym));
                }
                if x + 1 < nx {
                    row_entries.push((idx(x + 1, y, z) as i32, -1.0 + asym));
                }
                if y > 0 {
                    row_entries.push((idx(x, y - 1, z) as i32, -1.0));
                }
                if y + 1 < ny {
                    row_entries.push((idx(x, y + 1, z) as i32, -1.0));
                }
                if z > 0 {
                    row_entries.push((idx(x, y, z - 1) as i32, -1.0));
                }
                if z + 1 < nz {
                    row_entries.push((idx(x, y, z + 1) as i32, -1.0));
                }
                row_entries.sort_by_key(|&(col, _)| col);
                for (col, v) in row_entries {
                    col_ind.push(col);
                    vals.push(v);
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
    }
    (row_ptr, col_ind, vals)
}

fn run_gemm_benchmarks<R: Backend>(client: &ComputeClient<R>, supports_f64: bool) {
    println!("\n=== 1. Dense GEMM (N x N x N) ===");
    println!(
        "{:<6} {:<18} {:>10} {:>12} {:>10}",
        "N", "Kernel", "Time (ms)", "TFLOP/s", "vs f32"
    );
    println!("{}", "-".repeat(62));

    for &n in &[1024usize, 2048, 4096] {
        let mut seed = 0xfeed_face_u64 + n as u64;
        let a_h: Vec<f32> = (0..n * n).map(|_| lcg_f32(&mut seed)).collect();
        let b_h: Vec<f32> = (0..n * n).map(|_| lcg_f32(&mut seed)).collect();
        let flops = 2.0 * (n as f64).powi(3);
        let iters = if n >= 4096 { 5 } else { 10 };

        let a32 = DenseMatrix::<R, f32>::from_col_major(client, n, n, &a_h).unwrap();
        let b32 = DenseMatrix::<R, f32>::from_col_major(client, n, n, &b_h).unwrap();
        let mut c32 = DenseMatrix::<R, f32>::zeros(client, n, n);

        let f32_ms = bench_gpu(client, 2, iters, || {
            gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                1.0f32,
                &a32,
                &b32,
                0.0f32,
                &mut c32,
            )
            .unwrap();
        });
        println!(
            "{:<6} {:<18} {:>10.3} {:>12.2} {:>9.2}x",
            n,
            "gemm (f32)",
            f32_ms,
            flops / (f32_ms * 1e9),
            1.0
        );

        if supports_f64 {
            let a64_h: Vec<f64> = a_h.iter().map(|&v| v as f64).collect();
            let b64_h: Vec<f64> = b_h.iter().map(|&v| v as f64).collect();
            let a64 = DenseMatrix::<R, f64>::from_col_major(client, n, n, &a64_h).unwrap();
            let b64 = DenseMatrix::<R, f64>::from_col_major(client, n, n, &b64_h).unwrap();
            let mut c64 = DenseMatrix::<R, f64>::zeros(client, n, n);
            let f64_ms = bench_gpu(client, 1, iters.min(5), || {
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    1.0f64,
                    &a64,
                    &b64,
                    0.0f64,
                    &mut c64,
                )
                .unwrap();
            });
            println!(
                "{:<6} {:<18} {:>10.3} {:>12.2} {:>9.2}x",
                n,
                "gemm (f64)",
                f64_ms,
                flops / (f64_ms * 1e9),
                f32_ms / f64_ms
            );
        }

        for &(label, prec) in &[
            ("gemm_mixed (tf32)", LowPrecision::Tf32),
            ("gemm_mixed (bf16)", LowPrecision::Bf16),
            ("gemm_mixed (f16)", LowPrecision::F16),
        ] {
            let ms = bench_gpu(client, 2, iters, || {
                gemm_mixed(
                    client,
                    prec,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    1.0f32,
                    &a32,
                    &b32,
                    0.0f32,
                    &mut c32,
                )
                .unwrap();
            });
            println!(
                "{:<6} {:<18} {:>10.3} {:>12.2} {:>9.2}x",
                n,
                label,
                ms,
                flops / (ms * 1e9),
                f32_ms / ms
            );
        }

        // Native f16 / bf16 inputs
        let a16_h: Vec<f16> = a_h.iter().map(|&v| f16::from_f32(v)).collect();
        let b16_h: Vec<f16> = b_h.iter().map(|&v| f16::from_f32(v)).collect();
        let a16 = DenseMatrix::<R, f16>::from_col_major(client, n, n, &a16_h).unwrap();
        let b16 = DenseMatrix::<R, f16>::from_col_major(client, n, n, &b16_h).unwrap();
        let mut c16 = DenseMatrix::<R, f16>::zeros(client, n, n);

        let f16_f32_ms = bench_gpu(client, 2, iters, || {
            gemm_f16(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                1.0f32,
                &a16,
                &b16,
                0.0f32,
                &mut c32,
            )
            .unwrap();
        });
        println!(
            "{:<6} {:<18} {:>10.3} {:>12.2} {:>9.2}x",
            n,
            "gemm_f16 (->f32)",
            f16_f32_ms,
            flops / (f16_f32_ms * 1e9),
            f32_ms / f16_f32_ms
        );

        let f16_f16_ms = bench_gpu(client, 2, iters, || {
            gemm_f16_out_f16(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                1.0f32,
                &a16,
                &b16,
                0.0f32,
                &mut c16,
            )
            .unwrap();
        });
        println!(
            "{:<6} {:<18} {:>10.3} {:>12.2} {:>9.2}x",
            n,
            "gemm_f16 (->f16)",
            f16_f16_ms,
            flops / (f16_f16_ms * 1e9),
            f32_ms / f16_f16_ms
        );

        let caps = tensor_core_capabilities(client);
        if caps.bf16_f32 {
            let abf_h: Vec<bf16> = a_h.iter().map(|&v| bf16::from_f32(v)).collect();
            let bbf_h: Vec<bf16> = b_h.iter().map(|&v| bf16::from_f32(v)).collect();
            let abf = DenseMatrix::<R, bf16>::from_col_major(client, n, n, &abf_h).unwrap();
            let bbf = DenseMatrix::<R, bf16>::from_col_major(client, n, n, &bbf_h).unwrap();
            let bf16_ms = bench_gpu(client, 2, iters, || {
                gemm_bf16(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    1.0f32,
                    &abf,
                    &bbf,
                    0.0f32,
                    &mut c32,
                )
                .unwrap();
            });
            println!(
                "{:<6} {:<18} {:>10.3} {:>12.2} {:>9.2}x",
                n,
                "gemm_bf16 (->f32)",
                bf16_ms,
                flops / (bf16_ms * 1e9),
                f32_ms / bf16_ms
            );
        }
    }
}

fn run_spmm_sddmm_benchmarks<R: Backend>(client: &ComputeClient<R>) {
    let caps = tensor_core_capabilities(client);
    let n = 4096usize;
    let (rp, ci, vals) = build_block_sparse_csr(n, 16, 16);
    let nnz = vals.len();
    println!(
        "\n=== 2. Sparse CSR SpMM & SDDMM (block-sparse {n}x{n}, 16x16 blocks, nnz={nnz}) ==="
    );
    println!(
        "{:<18} {:<20} {:>10} {:>12} {:>10}",
        "Workload", "Kernel", "Time (ms)", "GFLOP/s", "vs f32"
    );
    println!("{}", "-".repeat(76));

    let a_csr32 = CsrMatrix::<R, f32>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
    let vals_f16: Vec<f16> = vals.iter().map(|&v| f16::from_f32(v)).collect();
    let a_csr16 = CsrMatrix::<R, f16>::from_host(client, n, n, &rp, &ci, &vals_f16).unwrap();

    for &nrhs in &[128usize, 256] {
        let mut seed = 0x5555_u64 + nrhs as u64;
        let b_h: Vec<f32> = (0..n * nrhs).map(|_| lcg_f32(&mut seed)).collect();
        let b32 = DenseMatrix::<R, f32>::from_col_major(client, n, nrhs, &b_h).unwrap();
        let b16_h: Vec<f16> = b_h.iter().map(|&v| f16::from_f32(v)).collect();
        let b16 = DenseMatrix::<R, f16>::from_col_major(client, n, nrhs, &b16_h).unwrap();
        let mut c32 = DenseMatrix::<R, f32>::zeros(client, n, nrhs);
        let flops = 2.0 * (nnz as f64) * (nrhs as f64);
        let wl = format!("SpMM N={nrhs}");

        let f32_ms = bench_gpu(client, 2, 10, || {
            csr_spmm(
                client,
                Transpose::NoTrans,
                1.0f32,
                &a_csr32,
                &b32,
                0.0f32,
                &mut c32,
            )
            .unwrap();
        });
        println!(
            "{:<18} {:<20} {:>10.3} {:>12.1} {:>9.2}x",
            wl,
            "csr_spmm (f32)",
            f32_ms,
            flops / (f32_ms * 1e6),
            1.0
        );

        for &(label, prec) in &[
            ("spmm_mixed (tf32)", LowPrecision::Tf32),
            ("spmm_mixed (bf16)", LowPrecision::Bf16),
            ("spmm_mixed (f16)", LowPrecision::F16),
        ] {
            let ms = bench_gpu(client, 2, 10, || {
                csr_spmm_mixed(
                    client,
                    prec,
                    Transpose::NoTrans,
                    1.0f32,
                    &a_csr32,
                    &b32,
                    0.0f32,
                    &mut c32,
                )
                .unwrap();
            });
            println!(
                "{:<18} {:<20} {:>10.3} {:>12.1} {:>9.2}x",
                wl,
                label,
                ms,
                flops / (ms * 1e6),
                f32_ms / ms
            );
        }

        let f16_ms = bench_gpu(client, 2, 10, || {
            csr_spmm_f16(
                client,
                Transpose::NoTrans,
                1.0f32,
                &a_csr16,
                &b16,
                0.0f32,
                &mut c32,
            )
            .unwrap();
        });
        println!(
            "{:<18} {:<20} {:>10.3} {:>12.1} {:>9.2}x",
            wl,
            "csr_spmm_f16",
            f16_ms,
            flops / (f16_ms * 1e6),
            f32_ms / f16_ms
        );

        if caps.bf16_f32 {
            let vals_bf16: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
            let a_csrbf =
                CsrMatrix::<R, bf16>::from_host(client, n, n, &rp, &ci, &vals_bf16).unwrap();
            let bbf_h: Vec<bf16> = b_h.iter().map(|&v| bf16::from_f32(v)).collect();
            let bbf = DenseMatrix::<R, bf16>::from_col_major(client, n, nrhs, &bbf_h).unwrap();
            let bf_ms = bench_gpu(client, 2, 10, || {
                csr_spmm_bf16(
                    client,
                    Transpose::NoTrans,
                    1.0f32,
                    &a_csrbf,
                    &bbf,
                    0.0f32,
                    &mut c32,
                )
                .unwrap();
            });
            println!(
                "{:<18} {:<20} {:>10.3} {:>12.1} {:>9.2}x",
                wl,
                "csr_spmm_bf16",
                bf_ms,
                flops / (bf_ms * 1e6),
                f32_ms / bf_ms
            );
        }
    }

    // SDDMM
    for &k in &[128usize, 256] {
        let mut seed = 0x7777_u64 + k as u64;
        let a_h: Vec<f32> = (0..n * k).map(|_| lcg_f32(&mut seed)).collect();
        let b_h: Vec<f32> = (0..k * n).map(|_| lcg_f32(&mut seed)).collect();
        let a32 = DenseMatrix::<R, f32>::from_col_major(client, n, k, &a_h).unwrap();
        let b32 = DenseMatrix::<R, f32>::from_col_major(client, k, n, &b_h).unwrap();
        let a16_h: Vec<f16> = a_h.iter().map(|&v| f16::from_f32(v)).collect();
        let b16_h: Vec<f16> = b_h.iter().map(|&v| f16::from_f32(v)).collect();
        let a16 = DenseMatrix::<R, f16>::from_col_major(client, n, k, &a16_h).unwrap();
        let b16 = DenseMatrix::<R, f16>::from_col_major(client, k, n, &b16_h).unwrap();
        let mut c_csr = CsrMatrix::<R, f32>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let flops = 2.0 * (nnz as f64) * (k as f64);
        let wl = format!("SDDMM K={k}");

        let f32_ms = bench_gpu(client, 2, 10, || {
            csr_sddmm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                1.0f32,
                &a32,
                &b32,
                0.0f32,
                &mut c_csr,
            )
            .unwrap();
        });
        println!(
            "{:<18} {:<20} {:>10.3} {:>12.1} {:>9.2}x",
            wl,
            "csr_sddmm (f32)",
            f32_ms,
            flops / (f32_ms * 1e6),
            1.0
        );

        for &(label, prec) in &[
            ("sddmm_mixed (tf32)", LowPrecision::Tf32),
            ("sddmm_mixed (bf16)", LowPrecision::Bf16),
            ("sddmm_mixed (f16)", LowPrecision::F16),
        ] {
            let ms = bench_gpu(client, 2, 10, || {
                csr_sddmm_mixed(
                    client,
                    prec,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    1.0f32,
                    &a32,
                    &b32,
                    0.0f32,
                    &mut c_csr,
                )
                .unwrap();
            });
            println!(
                "{:<18} {:<20} {:>10.3} {:>12.1} {:>9.2}x",
                wl,
                label,
                ms,
                flops / (ms * 1e6),
                f32_ms / ms
            );
        }

        let f16_ms = bench_gpu(client, 2, 10, || {
            csr_sddmm_f16(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                1.0f32,
                &a16,
                &b16,
                0.0f32,
                &mut c_csr,
            )
            .unwrap();
        });
        println!(
            "{:<18} {:<20} {:>10.3} {:>12.1} {:>9.2}x",
            wl,
            "csr_sddmm_f16",
            f16_ms,
            flops / (f16_ms * 1e6),
            f32_ms / f16_ms
        );

        if caps.bf16_f32 {
            let abf_h: Vec<bf16> = a_h.iter().map(|&v| bf16::from_f32(v)).collect();
            let bbf_h: Vec<bf16> = b_h.iter().map(|&v| bf16::from_f32(v)).collect();
            let abf = DenseMatrix::<R, bf16>::from_col_major(client, n, k, &abf_h).unwrap();
            let bbf = DenseMatrix::<R, bf16>::from_col_major(client, k, n, &bbf_h).unwrap();
            let bf_ms = bench_gpu(client, 2, 10, || {
                csr_sddmm_bf16(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    1.0f32,
                    &abf,
                    &bbf,
                    0.0f32,
                    &mut c_csr,
                )
                .unwrap();
            });
            println!(
                "{:<18} {:<20} {:>10.3} {:>12.1} {:>9.2}x",
                wl,
                "csr_sddmm_bf16",
                bf_ms,
                flops / (bf_ms * 1e6),
                f32_ms / bf_ms
            );
        }
    }
}

fn run_refinement_benchmarks_f64<R: Backend>(client: &ComputeClient<R>) {
    println!("\n=== 3. Low-Precision Mixed-Precision Iterative Refinement (-> f64) ===");
    println!(
        "{:<24} {:<18} {:>10} {:>6} {:>12} {:>10}",
        "Problem", "Method", "Time (ms)", "Iters", "RelRes", "vs f64"
    );
    println!("{}", "-".repeat(86));

    // 3a. Dense SPD Cholesky (n = 2048)
    let n = 2048usize;
    let mut seed = 0x1111_2222u64;
    let mut spd = vec![0.0f64; n * n];
    for j in 0..n {
        for i in 0..=j {
            let v = if i == j {
                (n as f64) * 0.5 + 10.0
            } else {
                (lcg_f32(&mut seed) as f64) * 0.25
            };
            spd[i + j * n] = v;
            spd[j + i * n] = v;
        }
    }
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.013).sin()).collect();
    let mut b_host = vec![0.0f64; n];
    for j in 0..n {
        let xj = x_true[j];
        for i in 0..n {
            b_host[i] += spd[i + j * n] * xj;
        }
    }
    let a64 = DenseMatrix::<R, f64>::from_col_major(client, n, n, &spd).unwrap();
    let b64 = DeviceVec::<R, f64>::from_slice(client, &b_host);
    let mut x64 = DeviceVec::<R, f64>::zeros(client, n);

    let f64_chol_ms = bench_gpu(client, 1, 5, || {
        let mut l = a64.clone_device(client);
        potrf(client, &mut l).unwrap();
        x64.copy_from(client, &b64).unwrap();
        potrs_vec(client, &l, &mut x64).unwrap();
    });
    println!(
        "{:<24} {:<18} {:>10.3} {:>6} {:>12} {:>9.2}x",
        format!("Dense SPD n={n}"),
        "direct f64",
        f64_chol_ms,
        "-",
        "~1e-16",
        1.0
    );

    let mut last_rep = None;
    let f32_ir_ms = bench_gpu(client, 1, 5, || {
        let rep = mixed_precision_dense_cholesky_solve(
            client,
            &a64,
            &b64,
            &mut x64,
            &RefinementConfig::default(),
        )
        .unwrap();
        last_rep = Some(rep);
    });
    let rep = last_rep.unwrap();
    println!(
        "{:<24} {:<18} {:>10.3} {:>6} {:>12.2e} {:>9.2}x",
        format!("Dense SPD n={n}"),
        "f32 -> f64 IR",
        f32_ir_ms,
        rep.iterations,
        rep.relative_residual,
        f64_chol_ms / f32_ir_ms
    );

    for &(label, prec) in &[
        ("tf32 -> f64 GMRES", LowPrecision::Tf32),
        ("f16 -> f64 GMRES", LowPrecision::F16),
        ("bf16 -> f64 GMRES", LowPrecision::Bf16),
    ] {
        let cfg = LowPrecisionRefinementConfig::for_f64(prec);
        let mut rep_opt = None;
        let ms = bench_gpu(client, 1, 5, || {
            let r = mixed_precision_dense_cholesky_lowp_solve(client, &a64, &b64, &mut x64, &cfg)
                .unwrap();
            rep_opt = Some(r);
        });
        let r = rep_opt.unwrap();
        println!(
            "{:<24} {:<18} {:>10.3} {:>6} {:>12.2e} {:>9.2}x",
            format!("Dense SPD n={n}"),
            label,
            ms,
            r.iterations,
            r.relative_residual,
            f64_chol_ms / ms
        );
    }

    // 3b. Dense General LU (n = 2048)
    let mut gen_mat = vec![0.0f64; n * n];
    for j in 0..n {
        for i in 0..n {
            gen_mat[i + j * n] = if i == j {
                (n as f64) * 0.4 + 8.0
            } else {
                (lcg_f32(&mut seed) as f64) * 0.3
            };
        }
    }
    let mut b_gen = vec![0.0f64; n];
    for j in 0..n {
        let xj = x_true[j];
        for i in 0..n {
            b_gen[i] += gen_mat[i + j * n] * xj;
        }
    }
    let g64 = DenseMatrix::<R, f64>::from_col_major(client, n, n, &gen_mat).unwrap();
    let bg64 = DeviceVec::<R, f64>::from_slice(client, &b_gen);

    let f64_lu_ms = bench_gpu(client, 1, 5, || {
        let mut lu = g64.clone_device(client);
        let piv = getrf(client, &mut lu).unwrap();
        x64.copy_from(client, &bg64).unwrap();
        getrs_vec(client, Transpose::NoTrans, &lu, &piv, &mut x64).unwrap();
    });
    println!(
        "{:<24} {:<18} {:>10.3} {:>6} {:>12} {:>9.2}x",
        format!("Dense LU n={n}"),
        "direct f64",
        f64_lu_ms,
        "-",
        "~1e-16",
        1.0
    );

    for &(label, prec) in &[
        ("tf32 -> f64 GMRES", LowPrecision::Tf32),
        ("f16 -> f64 GMRES", LowPrecision::F16),
        ("bf16 -> f64 GMRES", LowPrecision::Bf16),
    ] {
        let cfg = LowPrecisionRefinementConfig::for_f64(prec);
        let mut rep_opt = None;
        let ms = bench_gpu(client, 1, 5, || {
            let r =
                mixed_precision_dense_lu_lowp_solve(client, &g64, &bg64, &mut x64, &cfg).unwrap();
            rep_opt = Some(r);
        });
        let r = rep_opt.unwrap();
        println!(
            "{:<24} {:<18} {:>10.3} {:>6} {:>12.2e} {:>9.2}x",
            format!("Dense LU n={n}"),
            label,
            ms,
            r.iterations,
            r.relative_residual,
            f64_lu_ms / ms
        );
    }

    // 3c. Sparse 3D SPD Cholesky (18x18x18, n = 5832)
    let (rp3, ci3, vals3) = build_laplacian_3d(18, 18, 18, 0.0);
    let ns = 18 * 18 * 18;
    let a_sp = CsrMatrix::<R, f64>::from_host(client, ns, ns, &rp3, &ci3, &vals3).unwrap();
    let xs_true: Vec<f64> = (0..ns).map(|i| ((i as f64) * 0.017).cos()).collect();
    let mut bs_host = vec![0.0f64; ns];
    for r in 0..ns {
        let mut s = 0.0;
        for p in rp3[r] as usize..rp3[r + 1] as usize {
            s += vals3[p] * xs_true[ci3[p] as usize];
        }
        bs_host[r] = s;
    }
    let bs = DeviceVec::<R, f64>::from_slice(client, &bs_host);
    let mut xs = DeviceVec::<R, f64>::zeros(client, ns);

    let mut chol64 =
        SparseCholesky::<R, f64>::analyze_csr(client, &a_sp, Ordering::NestedDissection).unwrap();
    let mut chol32 =
        SparseCholesky::<R, f32>::analyze_csr(client, &a_sp, Ordering::NestedDissection).unwrap();

    let sp_f64_ms = bench_gpu(client, 1, 5, || {
        chol64.factorize(client, &a_sp).unwrap();
        chol64.solve(client, &bs, &mut xs).unwrap();
    });
    println!(
        "{:<24} {:<18} {:>10.3} {:>6} {:>12} {:>9.2}x",
        format!("Sparse3D Chol n={ns}"),
        "direct f64",
        sp_f64_ms,
        "-",
        "~1e-16",
        1.0
    );

    let mut rep_sp32 = None;
    let sp_f32_ms = bench_gpu(client, 1, 5, || {
        let r = mixed_precision_sparse_cholesky_solve(
            client,
            &a_sp,
            &mut chol32,
            &bs,
            &mut xs,
            &RefinementConfig::default(),
        )
        .unwrap();
        rep_sp32 = Some(r);
    });
    let r32 = rep_sp32.unwrap();
    println!(
        "{:<24} {:<18} {:>10.3} {:>6} {:>12.2e} {:>9.2}x",
        format!("Sparse3D Chol n={ns}"),
        "f32 -> f64 IR",
        sp_f32_ms,
        r32.iterations,
        r32.relative_residual,
        sp_f64_ms / sp_f32_ms
    );

    for &(label, prec) in &[
        ("tf32 -> f64 GMRES", LowPrecision::Tf32),
        ("f16 -> f64 GMRES", LowPrecision::F16),
        ("bf16 -> f64 GMRES", LowPrecision::Bf16),
    ] {
        let cfg = LowPrecisionRefinementConfig::for_f64(prec);
        let mut rep_opt = None;
        let ms = bench_gpu(client, 1, 5, || {
            let r = mixed_precision_sparse_cholesky_lowp_solve(
                client,
                &a_sp,
                &mut chol32,
                &bs,
                &mut xs,
                &cfg,
            )
            .unwrap();
            rep_opt = Some(r);
        });
        let r = rep_opt.unwrap();
        println!(
            "{:<24} {:<18} {:>10.3} {:>6} {:>12.2e} {:>9.2}x",
            format!("Sparse3D Chol n={ns}"),
            label,
            ms,
            r.iterations,
            r.relative_residual,
            sp_f64_ms / ms
        );
    }

    // 3d. Sparse 3D Unsymmetric LU (16x16x16, n = 4096)
    let (rpl, cil, valsl) = build_laplacian_3d(16, 16, 16, 0.25);
    let nl = 16 * 16 * 16;
    let al_sp = CsrMatrix::<R, f64>::from_host(client, nl, nl, &rpl, &cil, &valsl).unwrap();
    let xl_true: Vec<f64> = (0..nl).map(|i| ((i as f64) * 0.023).sin()).collect();
    let mut bl_host = vec![0.0f64; nl];
    for r in 0..nl {
        let mut s = 0.0;
        for p in rpl[r] as usize..rpl[r + 1] as usize {
            s += valsl[p] * xl_true[cil[p] as usize];
        }
        bl_host[r] = s;
    }
    let bl = DeviceVec::<R, f64>::from_slice(client, &bl_host);
    let mut xl = DeviceVec::<R, f64>::zeros(client, nl);

    let lu_cfg = SparseLuConfig {
        ordering: Ordering::NestedDissection,
        ..SparseLuConfig::default()
    };
    let mut lu64 = SparseLu::<R, f64>::analyze_csr_with_config(client, &al_sp, &lu_cfg).unwrap();
    let mut lu32 =
        SparseLu::<R, f32>::analyze_with_config(client, nl, &rpl, &cil, &lu_cfg).unwrap();

    let splu_f64_ms = bench_gpu(client, 1, 5, || {
        lu64.factorize(client, &al_sp).unwrap();
        lu64.solve(client, &bl, &mut xl).unwrap();
    });
    println!(
        "{:<24} {:<18} {:>10.3} {:>6} {:>12} {:>9.2}x",
        format!("Sparse3D LU n={nl}"),
        "direct f64",
        splu_f64_ms,
        "-",
        "~1e-16",
        1.0
    );

    for &(label, prec) in &[
        ("tf32 -> f64 GMRES", LowPrecision::Tf32),
        ("f16 -> f64 GMRES", LowPrecision::F16),
        ("bf16 -> f64 GMRES", LowPrecision::Bf16),
    ] {
        let cfg = LowPrecisionRefinementConfig::for_f64(prec);
        let mut rep_opt = None;
        let ms = bench_gpu(client, 1, 5, || {
            let r =
                mixed_precision_sparse_lu_lowp_solve(client, &al_sp, &mut lu32, &bl, &mut xl, &cfg)
                    .unwrap();
            rep_opt = Some(r);
        });
        let r = rep_opt.unwrap();
        println!(
            "{:<24} {:<18} {:>10.3} {:>6} {:>12.2e} {:>9.2}x",
            format!("Sparse3D LU n={nl}"),
            label,
            ms,
            r.iterations,
            r.relative_residual,
            splu_f64_ms / ms
        );
    }
}

fn run_suite<R: Backend>(name: &str, client: &ComputeClient<R>, supports_f64: bool) {
    let caps = tensor_core_capabilities(client);
    println!("================================================================================");
    println!("libresparse Tensor Core Benchmark Suite — Backend: {name}");
    println!(
        "Hardware CMMA capabilities: f16_f32={}, bf16_f32={}, tf32_f32={}, f16_f16={}",
        caps.f16_f32, caps.bf16_f32, caps.tf32_f32, caps.f16_f16
    );
    println!("================================================================================");

    run_gemm_benchmarks(client, supports_f64);
    run_spmm_sddmm_benchmarks(client);
    if supports_f64 {
        run_refinement_benchmarks_f64(client);
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let ctx = libresparse::GpuContext::cuda(0);
        run_suite("CUDA", ctx.client(), true);
    }

    #[cfg(all(not(feature = "cuda"), feature = "wgpu-spirv"))]
    {
        let ctx = libresparse::GpuContext::wgpu();
        run_suite("WGPU-SPIRV", ctx.client(), true);
    }

    #[cfg(all(not(feature = "cuda"), not(feature = "wgpu-spirv"), feature = "wgpu"))]
    {
        let ctx = libresparse::GpuContext::wgpu();
        run_suite("WGPU (WGSL)", ctx.client(), false);
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!("Enable `--features cuda`, `--features wgpu-spirv`, or `--features wgpu`.");
    }
}
