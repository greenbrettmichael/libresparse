//! Tier 14 GPU benchmark suite for `libresparse`:
//! 1. Pillar 1 — Dense Linear Matrix Equations:
//!    - `sylvester`, `lyap`, `lyap_chol` (Hammarling), `dlyap` (Barraud) at `n = 128, 256`
//! 2. Pillar 2 — Algebraic Riccati Equations (CARE & DARE):
//!    - `care` (100% GPU Roberts/Byers Matrix Sign Function) at `n = 128, 256` (`m = 16`)
//!    - `care` (Laub Hamiltonian Schur) at `n = 64, 128` (`m = 16`)
//!    - `dare` (100% GPU Structure-Preserving Doubling Algorithm SDA) at `n = 128, 256, 512` (`m = 16`)
//! 3. Pillar 3 — Extended Matrix Functions & Fréchet Derivatives:
//!    - `logm` (inverse scaling-and-squaring + Gauss-Legendre Padé) at `n = 128, 256`
//!    - `powm` (`p = 0.35`) at `n = 128, 256`
//!    - `expm_frechet` (100% GPU Al-Mohy & Higham 2009 coupled Padé) at `n = 128, 256, 512`
//! 4. Pillar 4 — Large-Scale Sparse Low-Rank Lyapunov & Sylvester Solvers:
//!    - `lyap_low_rank_eksm` on 2D negative Dirichlet Laplacian `64x64` (`n = 4,096`) and
//!      `100x100` (`n = 10,000`), `p = 2`
//!    - `lyap_low_rank_adi` (auto Wachspress shifts) on `64x64` (`n = 4,096`) and
//!      `100x100` (`n = 10,000`), `p = 2`
//!    - `sylvester_low_rank_eksm` on `64x64` (`n = 4,096`), `p = 2`
//!
//! Run sequentially across backends:
//! - `cargo bench --bench tier14 --features cuda`
//! - `cargo bench --bench tier14 --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench tier14 --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    CareMethod, CsrMatrix, DenseMatrix, EksmConfig, LogmConfig, LowRankAdiConfig, Ordering,
    PowmConfig, RiccatiConfig, care, dare, dlyap, expm_frechet, logm, lyap, lyap_chol,
    lyap_low_rank_adi, lyap_low_rank_eksm, powm, sylvester, sylvester_low_rank_eksm,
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

/// Deterministic Hurwitz-stable non-symmetric matrix (eigenvalues in left half-plane).
fn make_hurwitz_matrix<F: BenchFloat>(n: usize, diag_shift: f64, seed: u64) -> Vec<F> {
    let scale = 0.5 / (n as f64).sqrt();
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    for c in 0..n {
        for r in 0..n {
            let v = if r == c {
                -diag_shift - 2.0 * (r as f64) / (n as f64)
            } else {
                det_f64(seed + (r * n + c) as u64) * scale
            };
            a[c * n + r] = F::from_f64_lossy(v);
        }
    }
    a
}

/// Deterministic Schur-stable discrete-time matrix (spectral radius < 0.7).
fn make_schur_stable_matrix<F: BenchFloat>(n: usize, seed: u64) -> Vec<F> {
    let scale = 0.25 / (n as f64).sqrt();
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    for c in 0..n {
        for r in 0..n {
            let v = if r == c {
                0.35 + 0.15 * (r as f64) / (n as f64)
            } else {
                det_f64(seed + (r * n + c) as u64) * scale
            };
            a[c * n + r] = F::from_f64_lossy(v);
        }
    }
    a
}

/// Deterministic right-half-plane diagonally dominant matrix for `logm` / `powm`.
fn make_logm_matrix<F: BenchFloat>(n: usize, seed: u64) -> Vec<F> {
    let scale = 0.4 / (n as f64).sqrt();
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    for c in 0..n {
        for r in 0..n {
            let v = if r == c {
                3.5 + 2.0 * (r as f64) / (n as f64)
            } else {
                det_f64(seed + (r * n + c) as u64) * scale
            };
            a[c * n + r] = F::from_f64_lossy(v);
        }
    }
    a
}

/// Deterministic scaled matrix for `expm_frechet`.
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

fn make_dense_rect<F: BenchFloat>(m: usize, n: usize, scale: f64, seed: u64) -> Vec<F> {
    let mut out = vec![F::from_f64_lossy(0.0); m * n];
    for c in 0..n {
        for r in 0..m {
            out[c * m + r] = F::from_f64_lossy(det_f64(seed + (r * n + c) as u64) * scale);
        }
    }
    out
}

fn make_identity<F: BenchFloat>(n: usize, diag: f64) -> Vec<F> {
    let mut out = vec![F::from_f64_lossy(0.0); n * n];
    for i in 0..n {
        out[i * n + i] = F::from_f64_lossy(diag);
    }
    out
}

/// 2D 5-point negative Dirichlet Laplacian `A = -Delta` (symmetric negative definite).
fn make_neg_laplacian_2d<F: BenchFloat>(
    gx: usize,
    gy: usize,
    scale: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for y in 0..gy {
        for x in 0..gx {
            let row = y * gx + x;
            if y > 0 {
                ci.push((row - gx) as i32);
                vals.push(F::from_f64_lossy(1.0 * scale));
            }
            if x > 0 {
                ci.push((row - 1) as i32);
                vals.push(F::from_f64_lossy(1.0 * scale));
            }
            ci.push(row as i32);
            vals.push(F::from_f64_lossy(-4.0 * scale));
            if x + 1 < gx {
                ci.push((row + 1) as i32);
                vals.push(F::from_f64_lossy(1.0 * scale));
            }
            if y + 1 < gy {
                ci.push((row + gx) as i32);
                vals.push(F::from_f64_lossy(1.0 * scale));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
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
         Tier 14 Benchmark — {backend_label} ({})\n\
         ========================================================================",
        F::NAME
    );

    // ------------------------------------------------------------------------
    // Pillar 1: Dense Linear Matrix Equations
    // ------------------------------------------------------------------------
    println!("\n[Pillar 1] Dense Matrix Equations (sylvester, lyap, lyap_chol, dlyap)");
    for &n in &[128usize, 256] {
        let a_h = make_hurwitz_matrix::<F>(n, 3.0, 100 + n as u64);
        let b_h = make_hurwitz_matrix::<F>(n, 4.0, 200 + n as u64);
        let c_h = make_dense_rect::<F>(n, n, 0.5, 300 + n as u64);
        let q_h = make_identity::<F>(n, 1.0);
        let ad_h = make_schur_stable_matrix::<F>(n, 400 + n as u64);
        let br_h = make_dense_rect::<F>(n, 8, 0.5, 500 + n as u64);

        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_h).unwrap();
        let b = DenseMatrix::<R, F>::from_col_major(client, n, n, &b_h).unwrap();
        let c = DenseMatrix::<R, F>::from_col_major(client, n, n, &c_h).unwrap();
        let q = DenseMatrix::<R, F>::from_col_major(client, n, n, &q_h).unwrap();
        let ad = DenseMatrix::<R, F>::from_col_major(client, n, n, &ad_h).unwrap();
        let br = DenseMatrix::<R, F>::from_col_major(client, n, 8, &br_h).unwrap();

        let ms_sylv = bench_op(client, 1, 3, || {
            let _x = sylvester(client, &a, &b, &c).unwrap();
        });
        let ms_lyap = bench_op(client, 1, 3, || {
            let _x = lyap(client, &a, &q).unwrap();
        });
        let ms_chol = bench_op(client, 1, 3, || {
            let _r = lyap_chol(client, &a, &br).unwrap();
        });
        let ms_dlyap = bench_op(client, 1, 3, || {
            let _x = dlyap(client, &ad, &q).unwrap();
        });
        println!("  sylvester   n={n:4} : {ms_sylv:8.3} ms");
        println!("  lyap        n={n:4} : {ms_lyap:8.3} ms");
        println!("  lyap_chol   n={n:4} : {ms_chol:8.3} ms");
        println!("  dlyap       n={n:4} : {ms_dlyap:8.3} ms");
    }

    // ------------------------------------------------------------------------
    // Pillar 2: Algebraic Riccati Equations (CARE & DARE)
    // ------------------------------------------------------------------------
    println!("\n[Pillar 2] Algebraic Riccati Equations (CARE SignFunction/Schur & DARE SDA)");
    let ric_tol = if F::is_f64() { 1e-10 } else { 1e-4 };
    let m_inp = 16usize;

    for &n in &[128usize, 256] {
        let a_h = make_hurwitz_matrix::<F>(n, 2.5, 600 + n as u64);
        let b_h = make_dense_rect::<F>(n, m_inp, 0.3, 700 + n as u64);
        let q_h = make_identity::<F>(n, 1.0);
        let r_h = make_identity::<F>(m_inp, 1.0);
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_h).unwrap();
        let b = DenseMatrix::<R, F>::from_col_major(client, n, m_inp, &b_h).unwrap();
        let q = DenseMatrix::<R, F>::from_col_major(client, n, n, &q_h).unwrap();
        let r = DenseMatrix::<R, F>::from_col_major(client, m_inp, m_inp, &r_h).unwrap();

        let cfg_sign = RiccatiConfig {
            care_method: CareMethod::SignFunction,
            tol: ric_tol,
            max_iters: 60,
            newton_polish_steps: 0,
        };
        let mut last_iters = 0usize;
        let mut last_res = 0.0f64;
        let ms_sign = bench_op(client, 1, 3, || {
            let res = care(client, &a, &b, &q, &r, &cfg_sign).unwrap();
            last_iters = res.iterations;
            last_res = res.residual_norm;
        });
        println!(
            "  care(Sign)  n={n:4} : {ms_sign:8.3} ms  (iters={last_iters}, resid={last_res:.2e})"
        );
    }

    for &n in &[64usize, 128] {
        let a_h = make_hurwitz_matrix::<F>(n, 2.5, 600 + n as u64);
        let b_h = make_dense_rect::<F>(n, m_inp, 0.3, 700 + n as u64);
        let q_h = make_identity::<F>(n, 1.0);
        let r_h = make_identity::<F>(m_inp, 1.0);
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_h).unwrap();
        let b = DenseMatrix::<R, F>::from_col_major(client, n, m_inp, &b_h).unwrap();
        let q = DenseMatrix::<R, F>::from_col_major(client, n, n, &q_h).unwrap();
        let r = DenseMatrix::<R, F>::from_col_major(client, m_inp, m_inp, &r_h).unwrap();

        let cfg_schur = RiccatiConfig {
            care_method: CareMethod::Schur,
            tol: ric_tol,
            max_iters: 60,
            newton_polish_steps: 0,
        };
        let mut last_res = 0.0f64;
        let ms_schur = bench_op(client, 1, 3, || {
            let res = care(client, &a, &b, &q, &r, &cfg_schur).unwrap();
            last_res = res.residual_norm;
        });
        println!("  care(Schur) n={n:4} : {ms_schur:8.3} ms  (resid={last_res:.2e})");
    }

    for &n in &[128usize, 256, 512] {
        let a_h = make_schur_stable_matrix::<F>(n, 800 + n as u64);
        let b_h = make_dense_rect::<F>(n, m_inp, 0.3, 900 + n as u64);
        let q_h = make_identity::<F>(n, 1.0);
        let r_h = make_identity::<F>(m_inp, 1.0);
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_h).unwrap();
        let b = DenseMatrix::<R, F>::from_col_major(client, n, m_inp, &b_h).unwrap();
        let q = DenseMatrix::<R, F>::from_col_major(client, n, n, &q_h).unwrap();
        let r = DenseMatrix::<R, F>::from_col_major(client, m_inp, m_inp, &r_h).unwrap();

        let cfg_dare = RiccatiConfig {
            care_method: CareMethod::Auto,
            tol: ric_tol,
            max_iters: 50,
            newton_polish_steps: 0,
        };
        let mut last_iters = 0usize;
        let mut last_res = 0.0f64;
        let ms_dare = bench_op(client, 1, 3, || {
            let res = dare(client, &a, &b, &q, &r, &cfg_dare).unwrap();
            last_iters = res.iterations;
            last_res = res.residual_norm;
        });
        println!(
            "  dare(SDA)   n={n:4} : {ms_dare:8.3} ms  (iters={last_iters}, resid={last_res:.2e})"
        );
    }

    // ------------------------------------------------------------------------
    // Pillar 3: Extended Matrix Functions & Fréchet Derivatives
    // ------------------------------------------------------------------------
    println!("\n[Pillar 3] Extended Matrix Functions & Fréchet Derivatives (logm, powm, expm_frechet)");
    let lcfg = LogmConfig {
        max_sqrt_steps: 12,
        theta: 0.4,
        sqrt_tol: if F::is_f64() { 1e-12 } else { 1e-5 },
        sqrt_max_iters: 40,
    };
    let pcfg = PowmConfig { logm: lcfg.clone() };

    for &n in &[128usize, 256] {
        let a_h = make_logm_matrix::<F>(n, 1000 + n as u64);
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_h).unwrap();
        let mut last_steps = 0usize;
        let mut last_deg = 0usize;
        let ms_logm = bench_op(client, 1, 3, || {
            let res = logm(client, &a, &lcfg).unwrap();
            last_steps = res.sqrt_steps;
            last_deg = res.pade_degree;
        });
        let ms_powm = bench_op(client, 1, 3, || {
            let _res = powm(client, &a, 0.35, &pcfg).unwrap();
        });
        println!(
            "  logm        n={n:4} : {ms_logm:8.3} ms  (sqrt_steps={last_steps}, pade=[{last_deg}/{last_deg}])"
        );
        println!("  powm(0.35)  n={n:4} : {ms_powm:8.3} ms");
    }

    for &n in &[128usize, 256, 512] {
        let a_h = make_expm_matrix::<F>(n, 1100 + n as u64);
        let e_h = make_dense_rect::<F>(n, n, 0.25 / (n as f64).sqrt(), 1200 + n as u64);
        let a = DenseMatrix::<R, F>::from_col_major(client, n, n, &a_h).unwrap();
        let e = DenseMatrix::<R, F>::from_col_major(client, n, n, &e_h).unwrap();
        let mut last_sq = 0u32;
        let ms_fr = bench_op(client, 1, 5, || {
            let res = expm_frechet(client, &a, &e).unwrap();
            last_sq = res.squarings;
        });
        println!("  expm_frech  n={n:4} : {ms_fr:8.3} ms  (squarings={last_sq})");
    }

    // ------------------------------------------------------------------------
    // Pillar 4: Sparse Low-Rank Lyapunov & Sylvester Solvers
    // ------------------------------------------------------------------------
    println!("\n[Pillar 4] Sparse Low-Rank Lyapunov & Sylvester (EKSM & LR-ADI)");
    let lr_tol = if F::is_f64() { 1e-6 } else { 1e-4 };
    let p_cols = 2usize;

    for &(gx, gy) in &[(64usize, 64usize), (100usize, 100usize)] {
        let (n, rp, ci, vals) = make_neg_laplacian_2d::<F>(gx, gy, 1.0);
        let a = CsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let b_h = make_dense_rect::<F>(n, p_cols, 1.0, 1300 + n as u64);
        let b = DenseMatrix::<R, F>::from_col_major(client, n, p_cols, &b_h).unwrap();

        let ecfg = EksmConfig {
            tol: lr_tol,
            max_iters: 30,
            trunc_tol: if F::is_f64() { 1e-10 } else { 1e-5 },
            max_rank: 64,
            symmetric_negative_definite: true,
            ordering: Ordering::Amd,
        };
        let mut e_iters = 0usize;
        let mut e_rank = 0usize;
        let mut e_res = 0.0f64;
        let ms_eksm = bench_op(client, 1, 3, || {
            let res = lyap_low_rank_eksm(client, &a, &b, &ecfg).unwrap();
            e_iters = res.iterations;
            e_rank = res.rank;
            e_res = res.residual_norm;
        });
        println!(
            "  lyap_eksm   {gx:3}x{gy:<3} (n={n:5}, p={p_cols}) : {ms_eksm:8.3} ms  (iters={e_iters}, rank={e_rank}, resid={e_res:.2e})"
        );

        let acfg = LowRankAdiConfig {
            tol: lr_tol,
            max_iters: 32,
            shifts: Vec::new(),
            num_auto_shifts: 8,
            trunc_tol: if F::is_f64() { 1e-10 } else { 1e-5 },
            max_rank: 64,
            symmetric_negative_definite: true,
            ordering: Ordering::Amd,
        };
        let mut a_iters = 0usize;
        let mut a_rank = 0usize;
        let mut a_res = 0.0f64;
        let ms_adi = bench_op(client, 1, 3, || {
            let res = lyap_low_rank_adi(client, &a, &b, &acfg).unwrap();
            a_iters = res.iterations;
            a_rank = res.rank;
            a_res = res.residual_norm;
        });
        println!(
            "  lyap_adi    {gx:3}x{gy:<3} (n={n:5}, p={p_cols}) : {ms_adi:8.3} ms  (iters={a_iters}, rank={a_rank}, resid={a_res:.2e})"
        );

        if gx == 64 {
            let (_, rp2, ci2, vals2) = make_neg_laplacian_2d::<F>(gx, gy, 1.2);
            let b_mat = CsrMatrix::<R, F>::from_host(client, n, n, &rp2, &ci2, &vals2).unwrap();
            let f_h = make_dense_rect::<F>(n, p_cols, 1.0, 1400 + n as u64);
            let f_mat = DenseMatrix::<R, F>::from_col_major(client, n, p_cols, &f_h).unwrap();
            let mut s_iters = 0usize;
            let mut s_rank = 0usize;
            let mut s_res = 0.0f64;
            let ms_sylv = bench_op(client, 1, 3, || {
                let res =
                    sylvester_low_rank_eksm(client, &a, &b_mat, &b, &f_mat, &ecfg).unwrap();
                s_iters = res.iterations;
                s_rank = res.rank;
                s_res = res.residual_norm;
            });
            println!(
                "  sylv_eksm   {gx:3}x{gy:<3} (n={n:5}, p={p_cols}) : {ms_sylv:8.3} ms  (iters={s_iters}, rank={s_rank}, resid={s_res:.2e})"
            );
        }
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
        run_suite::<cubecl::cuda::CudaRuntime, f64>(&client, "CUDA");
        run_suite::<cubecl::cuda::CudaRuntime, f32>(&client, "CUDA");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let ctx = libresparse::GpuContext::<cubecl::wgpu::WgpuRuntime>::wgpu();
        run_suite::<cubecl::wgpu::WgpuRuntime, f64>(ctx.client(), "WGPU-SPIRV");
        run_suite::<cubecl::wgpu::WgpuRuntime, f32>(ctx.client(), "WGPU-SPIRV");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let ctx = libresparse::GpuContext::<cubecl::wgpu::WgpuRuntime>::wgpu();
        run_suite::<cubecl::wgpu::WgpuRuntime, f32>(ctx.client(), "WGPU (WGSL)");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!("Enable one of --features cuda, wgpu-spirv, or wgpu to run Tier 14 benchmarks.");
    }
}
