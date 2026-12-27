//! Standardized Cross-Hardware GPU Benchmark Suite for `libresparse`.
//!
//! Runs 12 representative workloads across dense BLAS, dense factorizations,
//! BLAS-1 memory bandwidth, sparse SpMV/SpMM/SpGEMM, sparse direct Cholesky,
//! iterative Jacobi-PCG, and strided-batched GEMM in both `f32` and `f64`.
//!
//! Supported backend feature modes:
//! - `--features cuda`         (`libresparse_cuda`, f32 + f64)
//! - `--features hip`          (`libresparse_hip`, f32 + f64)
//! - `--features metal-native` (`libresparse_metal_native`, f32; f64 marked unsupported)
//! - `--features metal`        (`libresparse_wgpu_msl`, f32; f64 marked unsupported)
//! - `--features wgpu-spirv`   (`libresparse_wgpu_spirv`, f32 + f64 when `shaderFloat64` is available)
//! - `--features wgpu`         (`libresparse_wgpu_wgsl`, f32; f64 marked unsupported)
//!
//! Output:
//! - Prints a human-readable summary to stdout.
//! - If `--json <path>` or `LIBRESPARSE_BENCH_JSON=<path>` is provided, writes
//!   structured JSON including explicit `"unsupported"` / `"error"` entries with
//!   reasons for any workload or precision that cannot run on the active backend.

#![cfg_attr(
    not(any(
        feature = "cuda",
        feature = "hip",
        feature = "wgpu",
        all(feature = "metal-native", target_vendor = "apple")
    )),
    allow(dead_code, unused_imports)
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use cubecl::prelude::*;
use libresparse::low_level::{DotScratch, dot_into_with_scratch};
use libresparse::{
    BatchedDenseMatrix, CsrMatrix, DenseMatrix, DeviceScalar, DeviceVec, GpuContext,
    IterativeConfig, JacobiPreconditioner, Ordering, SparseCholesky, Transpose, Uplo, csr_spgemm,
    csr_spmm, csr_spmv, gemm, gemm_strided_batched, geqrf, getrf_device_status, getrs, pcg_solve,
    potrf_device_status, potrs, syrk,
};

#[path = "cross_hardware_mods/mod.rs"]
mod mods;

use mods::{BenchFloat, CORE_WORKLOAD_IDS, CellResult, DEEP_WORKLOAD_IDS, run_deep_suite};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuiteMode {
    Core,
    Deep,
    All,
}

impl SuiteMode {
    fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "deep" => Self::Deep,
            "all" => Self::All,
            _ => Self::Core,
        }
    }
    fn run_core(self) -> bool {
        matches!(self, Self::Core | Self::All)
    }
    fn run_deep(self) -> bool {
        matches!(self, Self::Deep | Self::All)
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

fn sync_device(client: &Client) {
    cubecl::future::block_on(client.sync()).expect("device sync failed");
}

fn cleanup_pool(client: &Client) {
    if cubecl::future::block_on(client.sync()).is_ok() {
        let _ = client.memory_cleanup();
    }
}

#[inline]
fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn det_val(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

fn make_nonsym_dense<F: BenchFloat>(m: usize, n: usize, seed_offset: u64) -> Vec<F> {
    let mut out = vec![F::from_f64_lossy(0.0); m * n];
    for j in 0..n {
        for i in 0..m {
            let idx = j * m + i;
            out[idx] =
                F::from_f64_lossy(det_val((idx as u64).wrapping_add(seed_offset * 1_000_003)));
        }
    }
    out
}

fn make_diag_dom_dense<F: BenchFloat>(n: usize, seed_offset: u64) -> Vec<F> {
    let mut out = make_nonsym_dense::<F>(n, n, seed_offset);
    let shift = (n as f64) + 1.0;
    for i in 0..n {
        out[i * n + i] = F::from_f64_lossy(shift + 0.1 * det_val(i as u64 + seed_offset));
    }
    out
}

fn make_spd_dense<F: BenchFloat>(n: usize) -> Vec<F> {
    let mut out = vec![F::from_f64_lossy(0.0); n * n];
    let diag = (n as f64) + 1.0;
    for j in 0..n {
        out[j * n + j] = F::from_f64_lossy(diag);
        for i in (j + 1)..n {
            let v = F::from_f64_lossy(0.01 * det_val(((i as u64) << 20) ^ (j as u64) ^ 0x5A5A));
            out[j * n + i] = v;
            out[i * n + j] = v;
        }
    }
    out
}

fn make_batched_rect<F: BenchFloat>(batch: usize, m: usize, n: usize, seed_offset: u64) -> Vec<F> {
    let total = batch * m * n;
    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        out.push(F::from_f64_lossy(det_val(
            (idx as u64).wrapping_add(seed_offset * 1_000_003),
        )));
    }
    out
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
    let neg_one = F::from_f64_lossy(-1.0);
    let diag = F::from_f64_lossy(4.0 + diag_shift);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(neg_one);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(neg_one);
            }
            ci.push(u as i32);
            vals.push(diag);
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(neg_one);
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(neg_one);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn build_poisson_3d<F: BenchFloat>(
    nx: usize,
    ny: usize,
    nz: usize,
    diag_shift: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny * nz;
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i32);
    let neg_one = F::from_f64_lossy(-1.0);
    let diag = F::from_f64_lossy(6.0 + diag_shift);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, z);
                if z > 0 {
                    ci.push(idx(x, y, z - 1) as i32);
                    vals.push(neg_one);
                }
                if y > 0 {
                    ci.push(idx(x, y - 1, z) as i32);
                    vals.push(neg_one);
                }
                if x > 0 {
                    ci.push(idx(x - 1, y, z) as i32);
                    vals.push(neg_one);
                }
                ci.push(u as i32);
                vals.push(diag);
                if x + 1 < nx {
                    ci.push(idx(x + 1, y, z) as i32);
                    vals.push(neg_one);
                }
                if y + 1 < ny {
                    ci.push(idx(x, y + 1, z) as i32);
                    vals.push(neg_one);
                }
                if z + 1 < nz {
                    ci.push(idx(x, y, z + 1) as i32);
                    vals.push(neg_one);
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

fn should_run(id: &str, filter: &Option<Vec<String>>) -> bool {
    match filter {
        None => true,
        Some(list) => list.iter().any(|s| s == id),
    }
}

fn run_guarded<F: FnOnce() -> CellResult>(f: F) -> CellResult {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "kernel panicked during execution".to_string()
            };
            CellResult::Error { reason: msg }
        }
    }
}

fn record_and_print(
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
    workload_id: &str,
    precision: &str,
    cell: CellResult,
) {
    match &cell {
        CellResult::Ok {
            time_ms,
            gflops,
            gb_s,
            iterations,
        } => {
            let mut extra = String::new();
            if let Some(gf) = gflops {
                let _ = write!(extra, " | {gf:8.1} GF/s");
            }
            if let Some(bw) = gb_s {
                let _ = write!(extra, " | {bw:7.1} GB/s");
            }
            if let Some(it) = iterations {
                let _ = write!(extra, " | {it} iters");
            }
            println!("  [{precision}] {workload_id:<24}: {time_ms:9.3} ms{extra}");
        }
        CellResult::Unsupported { reason } => {
            println!("  [{precision}] {workload_id:<24}: UNSUPPORTED ({reason})");
        }
        CellResult::Error { reason } => {
            println!("  [{precision}] {workload_id:<24}: ERROR ({reason})");
        }
    }
    results
        .entry(workload_id.to_string())
        .or_default()
        .insert(precision.to_string(), cell);
}

fn run_precision_suite<F: BenchFloat>(
    client: &Client,
    filter: &Option<Vec<String>>,
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
) {
    let prec = F::NAME;
    let warmup_heavy = 5usize;
    let iters_heavy = 5usize;
    let iters_fast = 7usize;

    // 1. dense_gemm_2048
    if should_run("dense_gemm_2048", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let n = 2048usize;
            let a_h = make_nonsym_dense::<F>(n, n, 11);
            let b_h = make_nonsym_dense::<F>(n, n, 22);
            let a = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
            let b = DenseMatrix::from_col_major(client, n, n, &b_h).unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, n, n);
            for _ in 0..warmup_heavy {
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    &b,
                    F::from_f64_lossy(0.0),
                    &mut c,
                )
                .unwrap();
                sync_device(client);
            }
            let mut times = Vec::with_capacity(iters_heavy);
            for _ in 0..iters_heavy {
                let t0 = Instant::now();
                gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    &b,
                    F::from_f64_lossy(0.0),
                    &mut c,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let gf = (2.0 * (n as f64).powi(3)) / s / 1e9;
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: Some(gf),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_gemm_2048", prec, cell);
    }

    // 2. dense_syrk_2048
    if should_run("dense_syrk_2048", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let n = 2048usize;
            let a_h = make_nonsym_dense::<F>(n, n, 11);
            let a = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, n, n);
            for _ in 0..warmup_heavy {
                syrk(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    F::from_f64_lossy(0.0),
                    &mut c,
                )
                .unwrap();
                sync_device(client);
            }
            let mut times = Vec::with_capacity(iters_heavy);
            for _ in 0..iters_heavy {
                let t0 = Instant::now();
                syrk(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    F::from_f64_lossy(0.0),
                    &mut c,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let gf = (n as f64).powi(3) / s / 1e9;
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: Some(gf),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_syrk_2048", prec, cell);
    }

    // 3. dense_cholesky_2048 (potrf + potrs, nrhs=32)
    if should_run("dense_cholesky_2048", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let n = 2048usize;
            let nrhs = 32usize;
            let a_h = make_spd_dense::<F>(n);
            let b_h = make_nonsym_dense::<F>(n, nrhs, 33);
            let a_src = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
            let b_src = DenseMatrix::from_col_major(client, n, nrhs, &b_h).unwrap();
            let mut a_work = DenseMatrix::<F>::uninit(client, n, n);
            let mut b_work = DenseMatrix::<F>::uninit(client, n, nrhs);

            for _ in 0..warmup_heavy {
                a_work.copy_from(client, &a_src).unwrap();
                b_work.copy_from(client, &b_src).unwrap();
                let _ = potrf_device_status(client, &mut a_work).unwrap();
                potrs(client, &a_work, &mut b_work).unwrap();
                sync_device(client);
            }

            let mut times = Vec::with_capacity(iters_heavy);
            for _ in 0..iters_heavy {
                a_work.copy_from(client, &a_src).unwrap();
                b_work.copy_from(client, &b_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                let _ = potrf_device_status(client, &mut a_work).unwrap();
                potrs(client, &a_work, &mut b_work).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let flops = (n as f64).powi(3) / 3.0 + 2.0 * (n as f64).powi(2) * (nrhs as f64);
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: Some(flops / s / 1e9),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_cholesky_2048", prec, cell);
    }

    // 4. dense_lu_2048 (getrf + getrs, nrhs=32)
    if should_run("dense_lu_2048", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let n = 2048usize;
            let nrhs = 32usize;
            let a_h = make_diag_dom_dense::<F>(n, 44);
            let b_h = make_nonsym_dense::<F>(n, nrhs, 55);
            let a_src = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
            let b_src = DenseMatrix::from_col_major(client, n, nrhs, &b_h).unwrap();
            let mut a_work = DenseMatrix::<F>::uninit(client, n, n);
            let mut b_work = DenseMatrix::<F>::uninit(client, n, nrhs);

            for _ in 0..warmup_heavy {
                a_work.copy_from(client, &a_src).unwrap();
                b_work.copy_from(client, &b_src).unwrap();
                let (piv, _) = getrf_device_status(client, &mut a_work).unwrap();
                getrs(client, Transpose::NoTrans, &a_work, &piv, &mut b_work).unwrap();
                sync_device(client);
            }

            let mut times = Vec::with_capacity(iters_heavy);
            for _ in 0..iters_heavy {
                a_work.copy_from(client, &a_src).unwrap();
                b_work.copy_from(client, &b_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                let (piv, _) = getrf_device_status(client, &mut a_work).unwrap();
                getrs(client, Transpose::NoTrans, &a_work, &piv, &mut b_work).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let flops = 2.0 * (n as f64).powi(3) / 3.0 + 2.0 * (n as f64).powi(2) * (nrhs as f64);
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: Some(flops / s / 1e9),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_lu_2048", prec, cell);
    }

    // 5. dense_qr_2048 (geqrf)
    if should_run("dense_qr_2048", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let n = 2048usize;
            let a_h = make_nonsym_dense::<F>(n, n, 66);
            let a_src = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
            let mut a_work = DenseMatrix::<F>::uninit(client, n, n);

            for _ in 0..warmup_heavy {
                a_work.copy_from(client, &a_src).unwrap();
                let _ = geqrf(client, &mut a_work).unwrap();
                sync_device(client);
            }

            let mut times = Vec::with_capacity(iters_heavy);
            for _ in 0..iters_heavy {
                a_work.copy_from(client, &a_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                let _ = geqrf(client, &mut a_work).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let flops = 4.0 * (n as f64).powi(3) / 3.0;
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: Some(flops / s / 1e9),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_qr_2048", prec, cell);
    }

    // 6. blas1_dot_16m
    if should_run("blas1_dot_16m", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let n_vec = 16_777_216usize;
            let elem_bytes = core::mem::size_of::<F>();
            let x_h: Vec<F> = (0..n_vec)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 17)))
                .collect();
            let y_h: Vec<F> = (0..n_vec)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 101)))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let y = DeviceVec::from_slice(client, &y_h);
            let mut out_s = DeviceScalar::<F>::uninit(client);
            let mut scratch = DotScratch::<F>::new(client, n_vec);

            dot_into_with_scratch(client, &x, &y, &mut out_s, &mut scratch).unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(iters_fast);
            for _ in 0..iters_fast {
                let t0 = Instant::now();
                dot_into_with_scratch(client, &x, &y, &mut out_s, &mut scratch).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let bw = (2.0 * (n_vec as f64) * (elem_bytes as f64)) / s / 1e9;
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: None,
                gb_s: Some(bw),
                iterations: None,
            }
        });
        record_and_print(results, "blas1_dot_16m", prec, cell);
    }

    // 7. csr_spmv_3d_80 (3D 7-pt Poisson 80^3)
    if should_run("csr_spmv_3d_80", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_3d::<F>(80, 80, 80, 0.1);
            let nnz = vals.len();
            let elem_bytes = core::mem::size_of::<F>();
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let x_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 7)))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let mut y = DeviceVec::<F>::zeros(client, n);

            csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &a,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(iters_fast);
            for _ in 0..iters_fast {
                let t0 = Instant::now();
                csr_spmv(
                    client,
                    F::from_f64_lossy(1.0),
                    &a,
                    &x,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let bytes = (nnz * (elem_bytes + 4) + (n + 1) * 4 + 2 * n * elem_bytes) as f64;
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: None,
                gb_s: Some(bytes / s / 1e9),
                iterations: None,
            }
        });
        record_and_print(results, "csr_spmv_3d_80", prec, cell);
    }

    // 8. csr_spmm_2d_256_k32
    if should_run("csr_spmm_2d_256_k32", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(256, 0.1);
            let nnz = vals.len();
            let ncols = 32usize;
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let b_h = make_nonsym_dense::<F>(n, ncols, 88);
            let b = DenseMatrix::from_col_major(client, n, ncols, &b_h).unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, n, ncols);

            csr_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &a,
                &b,
                F::from_f64_lossy(0.0),
                &mut c,
            )
            .unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(iters_fast);
            for _ in 0..iters_fast {
                let t0 = Instant::now();
                csr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    &b,
                    F::from_f64_lossy(0.0),
                    &mut c,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let gf = (2.0 * (nnz as f64) * (ncols as f64)) / s / 1e9;
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: Some(gf),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr_spmm_2d_256_k32", prec, cell);
    }

    // 9. csr_spgemm_2d_128
    if should_run("csr_spgemm_2d_128", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(128, 0.25);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let _ = csr_spgemm(client, &a, &a).unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(iters_heavy);
            for _ in 0..iters_heavy {
                let t0 = Instant::now();
                let _ = csr_spgemm(client, &a, &a).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr_spgemm_2d_128", prec, cell);
    }

    // 10. sparse_cholesky_2d_128 (factorize + solve, Auto ordering -> NestedDissection)
    if should_run("sparse_cholesky_2d_128", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(128, 0.1);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 99)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let mut solver =
                SparseCholesky::<F>::analyze(client, n, &rp, &ci, Ordering::Auto).unwrap();

            solver.factorize_device_status(client, &a).unwrap();
            solver.solve(client, &b, &mut x).unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(iters_heavy);
            for _ in 0..iters_heavy {
                let t0 = Instant::now();
                solver.factorize_device_status(client, &a).unwrap();
                solver.solve(client, &b, &mut x).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_cholesky_2d_128", prec, cell);
    }

    // 11. pcg_jacobi_2d_256
    if should_run("pcg_jacobi_2d_256", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(256, 1e-2);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let precond = JacobiPreconditioner::from_csr(client, &a).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 123)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = IterativeConfig {
                max_iters: 500,
                rtol: if F::IS_F64 { 1e-6 } else { 1e-5 },
                atol: 0.0,
                check_interval: 10,
            };

            let rep0 = pcg_solve(client, &a, &precond, &b, &mut x, &cfg).unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                x = DeviceVec::<F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = pcg_solve(client, &a, &precond, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: None,
                gb_s: None,
                iterations: Some(rep0.iterations),
            }
        });
        record_and_print(results, "pcg_jacobi_2d_256", prec, cell);
    }

    // 12. batched_gemm_4096x16
    if should_run("batched_gemm_4096x16", filter) {
        cleanup_pool(client);
        let cell = run_guarded(|| {
            let batch = 4096usize;
            let n = 16usize;
            let a_h = make_batched_rect::<F>(batch, n, n, 201);
            let b_h = make_batched_rect::<F>(batch, n, n, 307);
            let a = BatchedDenseMatrix::from_col_major(client, batch, n, n, &a_h).unwrap();
            let b = BatchedDenseMatrix::from_col_major(client, batch, n, n, &b_h).unwrap();
            let mut c = BatchedDenseMatrix::<F>::zeros(client, batch, n, n);

            gemm_strided_batched(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &a,
                &b,
                F::from_f64_lossy(0.0),
                &mut c,
            )
            .unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(iters_fast);
            for _ in 0..iters_fast {
                let t0 = Instant::now();
                gemm_strided_batched(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    &b,
                    F::from_f64_lossy(0.0),
                    &mut c,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let flops = (batch as f64) * 2.0 * (n as f64).powi(3);
            CellResult::Ok {
                time_ms: s * 1e3,
                gflops: Some(flops / s / 1e9),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "batched_gemm_4096x16", prec, cell);
    }
}

fn mark_all_unsupported(
    precision: &str,
    reason: &str,
    suite: SuiteMode,
    filter: &Option<Vec<String>>,
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
) {
    if suite.run_core() {
        for &wid in CORE_WORKLOAD_IDS {
            if should_run(wid, filter) {
                record_and_print(
                    results,
                    wid,
                    precision,
                    CellResult::Unsupported {
                        reason: reason.to_string(),
                    },
                );
            }
        }
    }
    if suite.run_deep() {
        for &wid in DEEP_WORKLOAD_IDS {
            if should_run(wid, filter) {
                record_and_print(
                    results,
                    wid,
                    precision,
                    CellResult::Unsupported {
                        reason: reason.to_string(),
                    },
                );
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_json(
    contender_id: &str,
    contender_label: &str,
    backend_name: &str,
    results: &BTreeMap<String, BTreeMap<String, CellResult>>,
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"contender\": {{");
    let _ = writeln!(out, "    \"id\": {},", json_escape(contender_id));
    let _ = writeln!(out, "    \"label\": {},", json_escape(contender_label));
    let _ = writeln!(out, "    \"kind\": \"libresparse\",");
    let _ = writeln!(out, "    \"execution\": \"gpu\",");
    let _ = writeln!(out, "    \"backend\": {}", json_escape(backend_name));
    out.push_str("  },\n");
    out.push_str("  \"results\": {\n");
    let w_total = results.len();
    for (wi, (wid, precs)) in results.iter().enumerate() {
        let _ = writeln!(out, "    {}: {{", json_escape(wid));
        let p_total = precs.len();
        for (pi, (prec, cell)) in precs.iter().enumerate() {
            let _ = write!(out, "      {}: ", json_escape(prec));
            match cell {
                CellResult::Ok {
                    time_ms,
                    gflops,
                    gb_s,
                    iterations,
                } => {
                    let _ = write!(out, "{{ \"status\": \"ok\", \"time_ms\": {time_ms:.4}");
                    if let Some(gf) = gflops {
                        let _ = write!(out, ", \"gflops\": {gf:.3}");
                    }
                    if let Some(bw) = gb_s {
                        let _ = write!(out, ", \"gb_s\": {bw:.3}");
                    }
                    if let Some(it) = iterations {
                        let _ = write!(out, ", \"iterations\": {it}");
                    }
                    out.push_str(" }");
                }
                CellResult::Unsupported { reason } => {
                    let _ = write!(
                        out,
                        "{{ \"status\": \"unsupported\", \"reason\": {} }}",
                        json_escape(reason)
                    );
                }
                CellResult::Error { reason } => {
                    let _ = write!(
                        out,
                        "{{ \"status\": \"error\", \"reason\": {} }}",
                        json_escape(reason)
                    );
                }
            }
            if pi + 1 < p_total {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("    }");
        if wi + 1 < w_total {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("  }\n");
    out.push_str("}\n");
    out
}

struct CliArgs {
    json_path: Option<String>,
    contender_override: Option<String>,
    only: Option<Vec<String>>,
    suite: SuiteMode,
}

fn parse_args() -> CliArgs {
    let mut args = std::env::args().skip(1);
    let mut json_path = std::env::var("LIBRESPARSE_BENCH_JSON").ok();
    let mut contender_override = std::env::var("LIBRESPARSE_BENCH_CONTENDER").ok();
    let mut only = std::env::var("CROSS_HW_ONLY")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect());
    let mut suite = std::env::var("CROSS_HW_SUITE")
        .ok()
        .map(|s| SuiteMode::from_str_lossy(&s))
        .unwrap_or(SuiteMode::Core);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => {
                if let Some(p) = args.next() {
                    json_path = Some(p);
                }
            }
            "--contender" => {
                if let Some(c) = args.next() {
                    contender_override = Some(c);
                }
            }
            "--only" => {
                if let Some(v) = args.next() {
                    only = Some(v.split(',').map(|x| x.trim().to_string()).collect());
                }
            }
            "--suite" => {
                if let Some(v) = args.next() {
                    suite = SuiteMode::from_str_lossy(&v);
                }
            }
            _ => {}
        }
    }
    CliArgs {
        json_path,
        contender_override,
        only,
        suite,
    }
}

fn execute_backend(
    ctx: GpuContext,
    default_id: &str,
    label: &str,
    backend_name: &str,
    static_f64_unsupported_reason: Option<&str>,
    cli: &CliArgs,
) {
    let contender_id = cli.contender_override.as_deref().unwrap_or(default_id);
    let supports_f64 = static_f64_unsupported_reason.is_none() && ctx.supports_f64();
    let client = ctx.into_client();

    println!(
        "=== libresparse cross-hardware benchmark: {label} ({backend_name}, suite={:?}) ===",
        cli.suite
    );
    println!("  f64 supported: {supports_f64}");

    let mut results: BTreeMap<String, BTreeMap<String, CellResult>> = BTreeMap::new();

    let flush_json = |results: &BTreeMap<String, BTreeMap<String, CellResult>>, final_log: bool| {
        if let Some(path) = &cli.json_path {
            let json = format_json(contender_id, label, backend_name, results);
            if let Some(parent) = std::path::Path::new(path).parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).expect("failed to create output directory");
            }
            std::fs::write(path, json).expect("failed to write JSON benchmark output");
            if final_log {
                println!("Wrote JSON results to {path}");
            }
        }
    };

    if cli.suite.run_core() {
        run_precision_suite::<f32>(&client, &cli.only, &mut results);
    }
    if cli.suite.run_deep() {
        run_deep_suite::<f32>(&client, &cli.only, &mut results);
    }
    // Persist f32 results before launching heavier f64 workloads.
    flush_json(&results, false);

    if supports_f64 {
        if cli.suite.run_core() {
            run_precision_suite::<f64>(&client, &cli.only, &mut results);
        }
        if cli.suite.run_deep() {
            run_deep_suite::<f64>(&client, &cli.only, &mut results);
        }
    } else {
        let reason = static_f64_unsupported_reason.unwrap_or(
            "Active GPU device/driver does not expose FP64 (shaderFloat64) support on this backend",
        );
        mark_all_unsupported("f64", reason, cli.suite, &cli.only, &mut results);
    }

    flush_json(&results, true);
}

fn main() {
    let cli = parse_args();

    #[cfg(feature = "cuda")]
    execute_backend(
        GpuContext::cuda_default(),
        "libresparse_cuda",
        "libresparse (CUDA)",
        "cuda",
        None,
        &cli,
    );

    #[cfg(all(feature = "hip", not(feature = "cuda")))]
    execute_backend(
        GpuContext::hip_default(),
        "libresparse_hip",
        "libresparse (ROCm / HIP)",
        "hip",
        None,
        &cli,
    );

    #[cfg(all(
        feature = "metal-native",
        target_vendor = "apple",
        not(feature = "cuda"),
        not(feature = "hip")
    ))]
    execute_backend(
        GpuContext::metal_native_default(),
        "libresparse_metal_native",
        "libresparse (Metal Native)",
        "metal-native",
        Some("Apple Metal GPU hardware and MSL do not support 64-bit floating-point (f64)"),
        &cli,
    );

    #[cfg(all(
        feature = "wgpu-msl",
        not(feature = "cuda"),
        not(feature = "hip"),
        not(all(feature = "metal-native", target_vendor = "apple"))
    ))]
    execute_backend(
        GpuContext::wgpu(),
        "libresparse_wgpu_msl",
        "libresparse (Metal wgpu-msl)",
        "wgpu-msl",
        Some("Apple Metal GPU hardware and MSL do not support 64-bit floating-point (f64)"),
        &cli,
    );

    #[cfg(all(
        feature = "wgpu-spirv",
        not(feature = "cuda"),
        not(feature = "hip"),
        not(feature = "wgpu-msl"),
        not(all(feature = "metal-native", target_vendor = "apple"))
    ))]
    execute_backend(
        GpuContext::wgpu(),
        "libresparse_wgpu_spirv",
        "libresparse (Vulkan SPIR-V)",
        "wgpu-spirv",
        None,
        &cli,
    );

    #[cfg(all(
        feature = "wgpu",
        not(feature = "wgpu-spirv"),
        not(feature = "wgpu-msl"),
        not(feature = "cuda"),
        not(feature = "hip"),
        not(all(feature = "metal-native", target_vendor = "apple"))
    ))]
    execute_backend(
        GpuContext::wgpu(),
        "libresparse_wgpu_wgsl",
        "libresparse (WebGPU WGSL)",
        "wgpu-wgsl",
        Some("WebGPU WGSL specification does not support 64-bit floating-point (f64)"),
        &cli,
    );

    #[cfg(not(any(
        feature = "cuda",
        feature = "hip",
        feature = "wgpu",
        all(feature = "metal-native", target_vendor = "apple")
    )))]
    {
        let _ = cli;
        eprintln!(
            "No GPU backend feature enabled. Re-run with one of: --features cuda | hip | metal-native | metal | wgpu-spirv | wgpu"
        );
    }
}
