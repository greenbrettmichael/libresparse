//! Modular Deep Cross-Hardware Benchmark Submodules.
//!
//! Covers every algorithmic domain in `libresparse` across all 6 CubeCL backends
//! (`cuda`, `hip`, `metal-native`, `wgpu-msl`, `wgpu-spirv`, `wgpu`) with uniform
//! JSON reporting and explicit `unsupported` / `error` status handling.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, CsrMatrix, CsrMatrix64, DenseMatrix,
};

pub mod complex;
pub mod dense;
pub mod iterative;
pub mod sparse;
pub mod spectral_and_advanced;

pub trait BenchFloat: Float + CubeElement + num_traits::Float {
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

#[derive(Clone, Debug)]
pub enum CellResult {
    Ok {
        time_ms: f64,
        gflops: Option<f64>,
        gb_s: Option<f64>,
        iterations: Option<usize>,
    },
    Unsupported {
        reason: String,
    },
    Error {
        reason: String,
    },
}

pub const CORE_WORKLOAD_IDS: &[&str] = &[
    "dense_gemm_2048",
    "dense_syrk_2048",
    "dense_cholesky_2048",
    "dense_lu_2048",
    "dense_qr_2048",
    "blas1_dot_16m",
    "csr_spmv_3d_80",
    "csr_spmm_2d_256_k32",
    "csr_spgemm_2d_128",
    "sparse_cholesky_2d_128",
    "pcg_jacobi_2d_256",
    "batched_gemm_4096x16",
];

pub const DEEP_WORKLOAD_IDS: &[&str] = &[
    // Dense BLAS, Direct, Rank Updates, Spectral, Batched, Mixed-Precision IR & Tensor Cores (27)
    "blas1_axpy_16m",
    "blas1_nrm2_16m",
    "blas2_gemv_4096",
    "blas3_trsm_2048",
    "blas3_gemm_view_1024",
    "dense_ldlt_1024",
    "dense_geqp3_512",
    "dense_gelsd_512",
    "rank_cholupdate_1024",
    "rank_qrupdate_512",
    "rank_qr_insert_delete_col_512",
    "rank_qr_append_delete_row_512",
    "dense_syevd_512",
    "dense_sygvd_512",
    "dense_gesvd_512",
    "dense_gees_256",
    "dense_geev_256",
    "batched_cholesky_4096x16",
    "batched_lu_4096x16",
    "batched_qr_1024x16",
    "batched_syevd_256x32",
    "vbatched_gemm_256",
    "mixed_ir_dense_cholesky_1024",
    "mixed_ir_dense_lu_1024",
    "tc_gemm_f16_2048",
    "tc_gemm_bf16_2048",
    "tc_spmm_sddmm_f16_2048",
    // Sparse Ops, Formats, 64-Bit CSR64, Sparse Direct & Banded (24)
    "csr_geam_2d_256",
    "csr_transpose_2d_256",
    "csr_sptrsv_2d_128",
    "csr_spsm_2d_128_k16",
    "csr_sddmm_2d_128_k64",
    "coo_to_csr_sort_2d_256",
    "coo_csc_spmv_2d_256",
    "csr_prune_sort_2d_256",
    "bsr_spmv_spmm_b4",
    "bsr_spgemm_sptrsv_b4",
    "vbsr_block_schur_256",
    "sellcs_spmv_spmm_2d_256",
    "blocked_ell_spmv_spmm_b4",
    "csr64_spmv_spmm_2d_256",
    "csr64_spgemm_geam_2d_128",
    "csr64_sptrsv_spsm_2d_128",
    "csr64_sparse_direct_2d_64",
    "sparse_ldlt_2d_96",
    "sparse_lu_2d_96",
    "sparse_qr_2d_64",
    "batched_sparse_direct_32x32",
    "sparse_schur_hybrid_2d_64",
    "mixed_ir_sparse_cholesky_2d_128",
    "banded_gtsv2_gpsv_64k",
    // Iterative Krylov, Preconditioners, AMG, Schwarz, Smoothers, Ordering & Equilibration (18)
    "krylov_gmres_2d_128",
    "krylov_fgmres_2d_128",
    "krylov_bicgstab_2d_128",
    "krylov_minres_2d_128",
    "krylov_fcg_2d_128",
    "krylov_lsqr_lsmr_2d_64",
    "krylov_idrs_2d_128",
    "precond_amg_pcg_2d_256",
    "precond_schwarz_ras_2d_128",
    "precond_ic0_pcg_2d_128",
    "precond_ilu0_gmres_2d_128",
    "precond_par_ic0_ilu0_2d_128",
    "precond_ick_iluk_ilut_2d_64",
    "precond_spai_ainv_2d_64",
    "precond_block_jacobi_bsr_2d_64",
    "smoothers_cheb_l1_mcgs_2d_128",
    "ordering_rcm_mc_kway_2d_128",
    "equilibration_ruiz_mc64_2d_64",
    // Sparse Spectral, Randomized, Tensors, Trace, Matrix Functions, Control & Optimization (19)
    "sparse_lobpcg_2d_64",
    "sparse_lanczos_2d_64",
    "sparse_arnoldi_2d_64",
    "sparse_shift_invert_2d_48",
    "rand_rsvd_dense_csr_1024",
    "rand_nystrom_dense_csr_512",
    "rand_nystrom_pcg_512",
    "rand_id_cur_512",
    "tensor_hosvd_hooi_64",
    "tensor_cp_als_tt_64",
    "trace_hutchpp_slq_2d_64",
    "trace_xtrace_xdiag_2d_64",
    "matfun_expm_expmv_256",
    "matfun_sqrtm_polar_logm_powm_128",
    "control_sylv_lyap_riccati_128",
    "control_sparse_lyap_2d_32",
    "opt_lm_dogleg_nlls_256",
    "opt_jfnk_anderson_2d_32",
    "opt_admm_qp_256",
    // Complex Arithmetic & Single-Rank Distributed (11)
    "complex_blas12_gemm_1024",
    "complex_dense_direct_1024",
    "complex_dense_spectral_256",
    "complex_csr_spmv_spmm_2d_128",
    "complex_formats_bsr_csc_i64",
    "complex_sparse_direct_2d_48",
    "complex_sparse_direct_64_2d_32",
    "complex_krylov_2d_64",
    "complex_banded_zgtsv2_zgpsv",
    "complex_matfun_128",
    "distributed_single_rank_2d_128",
];

pub fn median_secs(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

pub fn sync_device(client: &Client) {
    cubecl::future::block_on(client.sync()).expect("device sync failed");
}

pub fn cleanup_pool(client: &Client) {
    if cubecl::future::block_on(client.sync()).is_ok() {
        let _ = client.memory_cleanup();
    }
}

#[inline]
pub fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub fn det_val(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

pub fn should_run(id: &str, filter: &Option<Vec<String>>) -> bool {
    match filter {
        None => true,
        Some(list) => list.iter().any(|x| x == id),
    }
}

pub fn run_guarded<Func>(f: Func) -> CellResult
where
    Func: FnOnce() -> CellResult,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "panic during benchmark execution".to_string()
            };
            CellResult::Error { reason: msg }
        }
    }
}

pub fn record_and_print(
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
    workload: &str,
    prec: &str,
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
                extra.push_str(&format!(" ({gf:.1} GFLOP/s)"));
            }
            if let Some(bw) = gb_s {
                extra.push_str(&format!(" ({bw:.1} GB/s)"));
            }
            if let Some(it) = iterations {
                extra.push_str(&format!(" [{it} iters]"));
            }
            println!("  {workload:<34} {prec:<3}  {time_ms:>9.3} ms{extra}");
        }
        CellResult::Unsupported { reason } => {
            println!("  {workload:<34} {prec:<3}  UNSUPPORTED: {reason}");
        }
        CellResult::Error { reason } => {
            println!("  {workload:<34} {prec:<3}  ERROR: {reason}");
        }
    }
    results
        .entry(workload.to_string())
        .or_default()
        .insert(prec.to_string(), cell);
}

pub fn time_median_ms<Func: FnMut()>(
    client: &Client,
    warmup: usize,
    iters: usize,
    mut f: Func,
) -> f64 {
    if warmup > 0 {
        // Run the first call + sync to isolate one-time JIT shader compilation from GPU clock
        // warmup (prevents Vulkan/Metal/APU GPUs from starting timed iterations at idle P8/P5
        // clocks immediately after a CPU setup or shader compilation stall).
        let t_first = Instant::now();
        f();
        sync_device(client);
        let first_call_s = t_first.elapsed().as_secs_f64();
        if warmup >= 2 || first_call_s <= 1.5 {
            let t_warm = Instant::now();
            f();
            sync_device(client);
            let first_gpu_s = t_warm.elapsed().as_secs_f64();
            let base = warmup.max(2);
            let target = if first_gpu_s < 0.080 {
                ((0.25 / first_gpu_s.max(0.001)).ceil() as usize).clamp(base, 256)
            } else {
                base
            };
            if target > 2 {
                for _ in 2..target {
                    f();
                }
                sync_device(client);
            }
        }
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        sync_device(client);
        times.push(t0.elapsed().as_secs_f64());
    }
    median_secs(times) * 1e3
}

pub fn time_median_with_setup_ms<S, Setup: FnMut(&mut S), Func: FnMut(&mut S)>(
    client: &Client,
    warmup: usize,
    iters: usize,
    state: &mut S,
    mut setup: Setup,
    mut f: Func,
) -> f64 {
    if warmup > 0 {
        setup(state);
        sync_device(client);
        let t_first = Instant::now();
        f(state);
        sync_device(client);
        let first_call_s = t_first.elapsed().as_secs_f64();
        if warmup >= 2 || first_call_s <= 1.5 {
            setup(state);
            sync_device(client);
            let t_warm = Instant::now();
            f(state);
            sync_device(client);
            let first_gpu_s = t_warm.elapsed().as_secs_f64();
            let base = warmup.max(2);
            let target = if first_gpu_s < 0.080 {
                ((0.25 / first_gpu_s.max(0.001)).ceil() as usize).clamp(base, 256)
            } else {
                base
            };
            for _ in 2..target {
                setup(state);
                f(state);
            }
            if target > 2 {
                sync_device(client);
            }
        }
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        setup(state);
        sync_device(client);
        let t0 = Instant::now();
        f(state);
        sync_device(client);
        times.push(t0.elapsed().as_secs_f64());
    }
    median_secs(times) * 1e3
}

pub fn make_nonsym_dense<F: BenchFloat>(m: usize, n: usize, seed_offset: u64) -> Vec<F> {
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

pub fn make_diag_dom_dense<F: BenchFloat>(n: usize, seed_offset: u64) -> Vec<F> {
    let mut out = make_nonsym_dense::<F>(n, n, seed_offset);
    let shift = (n as f64) + 1.0;
    for i in 0..n {
        out[i * n + i] = F::from_f64_lossy(shift + 0.1 * det_val(i as u64 + seed_offset));
    }
    out
}

pub fn make_spd_dense<F: BenchFloat>(n: usize) -> Vec<F> {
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

pub fn make_sym_indef_dense<F: BenchFloat>(n: usize) -> Vec<F> {
    let mut out = make_spd_dense::<F>(n);
    for i in 0..n {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        out[i * n + i] = F::from_f64_lossy(sign * ((n as f64) + 2.0));
    }
    out
}

pub fn make_stable_dense<F: BenchFloat>(n: usize, seed_offset: u64) -> Vec<F> {
    let mut out = vec![F::from_f64_lossy(0.0); n * n];
    let scale = 0.05 / (n as f64).sqrt();
    for j in 0..n {
        for i in 0..n {
            let v = if i == j {
                -2.0 - 0.1 * (i % 7) as f64
            } else {
                scale * det_val(((i as u64) << 16) ^ (j as u64) ^ seed_offset)
            };
            out[j * n + i] = F::from_f64_lossy(v);
        }
    }
    out
}

pub fn make_schur_stable_dense<F: BenchFloat>(n: usize, seed_offset: u64) -> Vec<F> {
    let mut out = vec![F::from_f64_lossy(0.0); n * n];
    let scale = 0.05 / (n as f64).sqrt();
    for j in 0..n {
        for i in 0..n {
            let v = if i == j {
                0.45 + 0.05 * ((i % 5) as f64)
            } else {
                scale * det_val(((i as u64) << 16) ^ (j as u64) ^ seed_offset)
            };
            out[j * n + i] = F::from_f64_lossy(v);
        }
    }
    out
}

pub fn build_poisson_2d<F: BenchFloat>(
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

pub fn build_unsym_2d<F: BenchFloat>(
    g: usize,
    diag_shift: f64,
    conv: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    let diag = F::from_f64_lossy(4.0 + diag_shift);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(F::from_f64_lossy(-1.0 - conv));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 - conv));
            }
            ci.push(u as i32);
            vals.push(diag);
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 + conv));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(-1.0 + conv));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

pub fn build_lower_tri_2d<F: BenchFloat>(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(3 * n);
    let mut vals = Vec::with_capacity(3 * n);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(F::from_f64_lossy(-0.25));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-0.25));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(2.0));
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

pub fn make_csr_2d<F: BenchFloat>(client: &Client, g: usize, diag_shift: f64) -> CsrMatrix<F> {
    let (n, rp, ci, vals) = build_poisson_2d::<F>(g, diag_shift);
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

pub fn make_csr64_2d<F: BenchFloat>(client: &Client, g: usize, diag_shift: f64) -> CsrMatrix64<F> {
    let (n, rp, ci, vals) = build_poisson_2d::<F>(g, diag_shift);
    let rp64: Vec<i64> = rp.into_iter().map(i64::from).collect();
    let ci64: Vec<i64> = ci.into_iter().map(i64::from).collect();
    CsrMatrix64::from_host(client, n, n, &rp64, &ci64, &vals).unwrap()
}

pub fn make_dense_spd_gpu<F: BenchFloat>(client: &Client, n: usize) -> DenseMatrix<F> {
    DenseMatrix::from_col_major(client, n, n, &make_spd_dense::<F>(n)).unwrap()
}

pub fn make_complex_spd_dense<F: BenchFloat>(client: &Client, n: usize) -> ComplexDenseMatrix<F> {
    let mut re = vec![F::from_f64_lossy(0.0); n * n];
    let mut im = vec![F::from_f64_lossy(0.0); n * n];
    let diag = (n as f64) + 2.0;
    for j in 0..n {
        re[j * n + j] = F::from_f64_lossy(diag);
        for i in (j + 1)..n {
            let rv = 0.01 * det_val(((i as u64) << 20) ^ (j as u64) ^ 0x1234);
            let iv = 0.01 * det_val(((i as u64) << 20) ^ (j as u64) ^ 0x5678);
            re[j * n + i] = F::from_f64_lossy(rv);
            re[i * n + j] = F::from_f64_lossy(rv);
            im[j * n + i] = F::from_f64_lossy(iv);
            im[i * n + j] = F::from_f64_lossy(-iv);
        }
    }
    ComplexDenseMatrix::from_real_imag_col_major(client, n, n, &re, &im).unwrap()
}

pub fn make_complex_csr_2d<F: BenchFloat>(
    client: &Client,
    g: usize,
    diag_shift: f64,
    imag_off: f64,
) -> ComplexCsrMatrix<F> {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut re = Vec::with_capacity(5 * n);
    let mut im = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                re.push(F::from_f64_lossy(-1.0));
                im.push(F::from_f64_lossy(-imag_off));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                re.push(F::from_f64_lossy(-1.0));
                im.push(F::from_f64_lossy(-imag_off));
            }
            ci.push(u as i32);
            re.push(F::from_f64_lossy(4.0 + diag_shift));
            im.push(F::from_f64_lossy(0.0));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                re.push(F::from_f64_lossy(-1.0));
                im.push(F::from_f64_lossy(imag_off));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                re.push(F::from_f64_lossy(-1.0));
                im.push(F::from_f64_lossy(imag_off));
            }
            rp.push(ci.len() as i32);
        }
    }
    ComplexCsrMatrix::from_csr_real_imag(client, n, n, &rp, &ci, &re, &im).unwrap()
}

pub fn cval<F: BenchFloat>(re: f64, im: f64) -> Complex<F> {
    Complex::new(F::from_f64_lossy(re), F::from_f64_lossy(im))
}

pub fn run_deep_suite<F: BenchFloat>(
    client: &Client,
    filter: &Option<Vec<String>>,
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
) {
    dense::run::<F>(client, filter, results);
    sparse::run::<F>(client, filter, results);
    iterative::run::<F>(client, filter, results);
    spectral_and_advanced::run::<F>(client, filter, results);
    complex::run::<F>(client, filter, results);
}
