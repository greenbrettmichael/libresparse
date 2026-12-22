//! Scaled-up out-of-L2 Tier 12 GPU benchmark suite for `libresparse` Complex Arithmetic
//! (`Complex<f32>` / `Complex<f64>`), matching `benches/scale_tier12_cuda_baseline.cpp` on
//! identical workloads:
//!
//! 1. **Complex BLAS-3 (`blas3`)**:
//!    - `zgemm` (`2048×2048`, `4096×4096`), `zherk` (`2048×2048`, `4096×4096`), `ztrsm` (`2048×2048`)
//! 2. **Complex Sparse Algebra (`sparse`)**:
//!    - 2D Magnetic Laplacian `512×512` (`n = 262,144`, `nnz = 1,308,672`): `zcsr_spmv`, `zcsr_spmm` (`nrhs = 16, 32`)
//!    - 3D Magnetic Laplacian `64×64×64` (`n = 262,144`, `nnz = 1,810,432`): `zcsr_spmv`, `zcsr_spmm` (`nrhs = 16, 32`)
//! 3. **Complex Dense Direct (`dense`)**:
//!    - `zpotrf`, `zgetrf`, `zgeqrf` at `n = 2048, 4096`
//! 4. **Complex Spectral (`spectral`)**:
//!    - `zheevd`, `zhegvd`, `zgesvd` at `n = 512, 1024`
//! 5. **Complex Sparse Direct (`direct`)**:
//!    - `ComplexSparseCholesky` (ND): 2D `256²` (`65.5K`) & 3D `24³` (`13.8K`)
//!    - `ComplexSparseLu` (ND): 2D `256²` (`65.5K`) & 3D `20³` (`8.0K`)
//!    - `ComplexSparseLdlt` Herm & Sym (ND): 2D `128²` (`16.4K`) & 3D `16³` (`4.1K`)
//!    - `ComplexSparseQr` (Colamd): 2D `128²` (`16.4K`)
//! 6. **Complex Krylov (`krylov`)**:
//!    - 2D `256²` (`65.5K`): `zpcg+Jacobi`, `zpcg+IC0`, `zgmres(30)+ILU0`, `zbicgstab+ILU0`
//!    - 2D `128²` (`16.4K` Helmholtz): `zcocg+Jacobi`, `zcsym`
//!
//! Run with:
//! - `cargo bench --bench scale_tier12 --features cuda`
//! - `cargo bench --bench scale_tier12 --features wgpu-spirv`
//! - `cargo bench --bench scale_tier12 --features wgpu`
//!
//! Optional env filters:
//! - `SCALE_FILTER=blas3,sparse,dense,spectral,direct,krylov`
//! - `SCALE_PREC=f64` or `SCALE_PREC=f32`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    Complex, ComplexCsrMatrix, ComplexDenseMatrix, ComplexDeviceVec, ComplexIc0Preconditioner,
    ComplexIlu0Preconditioner, ComplexJacobiPreconditioner, ComplexOp, ComplexSparseCholesky,
    ComplexSparseLdlt, ComplexSparseLu, ComplexSparseQr, ComplexSymmetry, Diag, EigJob, GenEigType,
    GmresConfig, IterativeConfig, LdltConfig, Ordering, Side, SvdJob, Uplo, zbicgstab_solve,
    zcocg_solve, zcsr_spmm, zcsr_spmv, zcsym_solve, zgemm, zgeqrf, zgesvd, zgetrf, zgmres_solve,
    zheevd, zhegvd, zherk, zpcg_solve, zpotrf, ztrsm,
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

type HostCsr<F> = (usize, Vec<i32>, Vec<i32>, Vec<Complex<F>>);

fn c_from<F: BenchFloat>(re: f64, im: f64) -> Complex<F> {
    Complex::new(F::from_f64_lossy(re), F::from_f64_lossy(im))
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

fn should_run(section: &str) -> bool {
    match std::env::var("SCALE_FILTER") {
        Ok(val) if !val.trim().is_empty() => val
            .split(',')
            .any(|tok| tok.trim().eq_ignore_ascii_case(section)),
        _ => true,
    }
}

fn should_run_prec(prec: &str) -> bool {
    match std::env::var("SCALE_PREC") {
        Ok(val) if !val.trim().is_empty() => val
            .split(',')
            .any(|tok| tok.trim().eq_ignore_ascii_case(prec)),
        _ => true,
    }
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

fn det_c<F: BenchFloat>(seed: u64) -> Complex<F> {
    c_from(det_f64(seed * 2 + 1), det_f64(seed * 2 + 2))
}

fn make_complex_general<F: BenchFloat>(m: usize, n: usize, seed: u64) -> Vec<Complex<F>> {
    let scale = 1.0 / (m.max(n) as f64).sqrt();
    let mut a = vec![c_from(0.0, 0.0); m * n];
    for c in 0..n {
        for r in 0..m {
            let mut re = det_f64(seed + ((r * n + c) as u64) * 2 + 1) * scale;
            let im = det_f64(seed + ((r * n + c) as u64) * 2 + 2) * scale;
            if r == c {
                re += 3.0;
            }
            a[r + c * m] = c_from(re, im);
        }
    }
    a
}

fn make_hermitian_diag_dom<F: BenchFloat>(n: usize, diag_val: f64, seed: u64) -> Vec<Complex<F>> {
    let scale = 0.5 / (n as f64).sqrt();
    let mut a = vec![c_from(0.0, 0.0); n * n];
    for c in 0..n {
        for r in c..n {
            if r == c {
                a[r + c * n] = c_from(diag_val + 0.25 * det_f64(seed + r as u64), 0.0);
            } else {
                let re = det_f64(seed + ((r * n + c) as u64) * 2 + 1) * scale;
                let im = det_f64(seed + ((r * n + c) as u64) * 2 + 2) * scale;
                a[r + c * n] = c_from(re, im);
                a[c + r * n] = c_from(re, -im);
            }
        }
    }
    a
}

fn make_2d_magnetic_laplacian<F: BenchFloat>(
    gx: usize,
    gy: usize,
    diag_shift: f64,
    phase: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<F>>) {
    let n = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0);
    let px_r = phase.cos();
    let px_i = phase.sin();
    let py_r = (0.7 * phase).cos();
    let py_i = (0.7 * phase).sin();
    for y in 0..gy {
        for x in 0..gx {
            let row = y * gx + x;
            if y > 0 {
                ci.push(((y - 1) * gx + x) as i32);
                vals.push(c_from(-py_r, py_i));
            }
            if x > 0 {
                ci.push((y * gx + x - 1) as i32);
                vals.push(c_from(-px_r, px_i));
            }
            ci.push(row as i32);
            vals.push(c_from(4.0 + diag_shift, 0.0));
            if x + 1 < gx {
                ci.push((y * gx + x + 1) as i32);
                vals.push(c_from(-px_r, -px_i));
            }
            if y + 1 < gy {
                ci.push(((y + 1) * gx + x) as i32);
                vals.push(c_from(-py_r, -py_i));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn make_3d_magnetic_laplacian<F: BenchFloat>(
    gx: usize,
    gy: usize,
    gz: usize,
    diag_shift: f64,
    phase: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<F>>) {
    let n = gx * gy * gz;
    let plane = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0);
    let px_r = phase.cos();
    let px_i = phase.sin();
    let py_r = (0.7 * phase).cos();
    let py_i = (0.7 * phase).sin();
    let pz_r = (0.45 * phase).cos();
    let pz_i = (0.45 * phase).sin();
    for z in 0..gz {
        for y in 0..gy {
            for x in 0..gx {
                let row = z * plane + y * gx + x;
                if z > 0 {
                    ci.push((row - plane) as i32);
                    vals.push(c_from(-pz_r, pz_i));
                }
                if y > 0 {
                    ci.push((row - gx) as i32);
                    vals.push(c_from(-py_r, py_i));
                }
                if x > 0 {
                    ci.push((row - 1) as i32);
                    vals.push(c_from(-px_r, px_i));
                }
                ci.push(row as i32);
                vals.push(c_from(6.0 + diag_shift, 0.0));
                if x + 1 < gx {
                    ci.push((row + 1) as i32);
                    vals.push(c_from(-px_r, -px_i));
                }
                if y + 1 < gy {
                    ci.push((row + gx) as i32);
                    vals.push(c_from(-py_r, -py_i));
                }
                if z + 1 < gz {
                    ci.push((row + plane) as i32);
                    vals.push(c_from(-pz_r, -pz_i));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

fn make_2d_helmholtz_sym<F: BenchFloat>(
    gx: usize,
    gy: usize,
    k2: f64,
    gamma: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<F>>) {
    let n = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0);
    for y in 0..gy {
        for x in 0..gx {
            let row = y * gx + x;
            if y > 0 {
                ci.push(((y - 1) * gx + x) as i32);
                vals.push(c_from(-1.0, 0.08));
            }
            if x > 0 {
                ci.push((y * gx + x - 1) as i32);
                vals.push(c_from(-1.0, -0.05));
            }
            ci.push(row as i32);
            vals.push(c_from(4.0 - k2, -gamma));
            if x + 1 < gx {
                ci.push((y * gx + x + 1) as i32);
                vals.push(c_from(-1.0, -0.05));
            }
            if y + 1 < gy {
                ci.push(((y + 1) * gx + x) as i32);
                vals.push(c_from(-1.0, 0.08));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn make_3d_helmholtz_sym<F: BenchFloat>(
    gx: usize,
    gy: usize,
    gz: usize,
    k2: f64,
    gamma: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<F>>) {
    let n = gx * gy * gz;
    let plane = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0);
    for z in 0..gz {
        for y in 0..gy {
            for x in 0..gx {
                let row = z * plane + y * gx + x;
                if z > 0 {
                    ci.push((row - plane) as i32);
                    vals.push(c_from(-1.0, -0.03));
                }
                if y > 0 {
                    ci.push((row - gx) as i32);
                    vals.push(c_from(-1.0, 0.08));
                }
                if x > 0 {
                    ci.push((row - 1) as i32);
                    vals.push(c_from(-1.0, -0.05));
                }
                ci.push(row as i32);
                vals.push(c_from(6.0 - k2, -gamma));
                if x + 1 < gx {
                    ci.push((row + 1) as i32);
                    vals.push(c_from(-1.0, -0.05));
                }
                if y + 1 < gy {
                    ci.push((row + gx) as i32);
                    vals.push(c_from(-1.0, 0.08));
                }
                if z + 1 < gz {
                    ci.push((row + plane) as i32);
                    vals.push(c_from(-1.0, -0.03));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

fn make_2d_complex_convdiff<F: BenchFloat>(
    gx: usize,
    gy: usize,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<F>>) {
    let n = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0);
    for y in 0..gy {
        for x in 0..gx {
            let row = y * gx + x;
            if y > 0 {
                ci.push(((y - 1) * gx + x) as i32);
                vals.push(c_from(-1.2, 0.15));
            }
            if x > 0 {
                ci.push((y * gx + x - 1) as i32);
                vals.push(c_from(-1.3, -0.2));
            }
            ci.push(row as i32);
            vals.push(c_from(4.8, 0.65));
            if x + 1 < gx {
                ci.push((y * gx + x + 1) as i32);
                vals.push(c_from(-0.7, 0.1));
            }
            if y + 1 < gy {
                ci.push(((y + 1) * gx + x) as i32);
                vals.push(c_from(-0.8, -0.25));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn make_3d_complex_convdiff<F: BenchFloat>(
    gx: usize,
    gy: usize,
    gz: usize,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<F>>) {
    let n = gx * gy * gz;
    let plane = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0);
    for z in 0..gz {
        for y in 0..gy {
            for x in 0..gx {
                let row = z * plane + y * gx + x;
                if z > 0 {
                    ci.push((row - plane) as i32);
                    vals.push(c_from(-1.1, 0.12));
                }
                if y > 0 {
                    ci.push((row - gx) as i32);
                    vals.push(c_from(-1.2, 0.15));
                }
                if x > 0 {
                    ci.push((row - 1) as i32);
                    vals.push(c_from(-1.3, -0.2));
                }
                ci.push(row as i32);
                vals.push(c_from(7.2, 0.65));
                if x + 1 < gx {
                    ci.push((row + 1) as i32);
                    vals.push(c_from(-0.7, 0.1));
                }
                if y + 1 < gy {
                    ci.push((row + gx) as i32);
                    vals.push(c_from(-0.8, -0.25));
                }
                if z + 1 < gz {
                    ci.push((row + plane) as i32);
                    vals.push(c_from(-0.9, -0.1));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

fn bench_sparse_case<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    label: &str,
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[Complex<F>],
) {
    let nnz = vals.len();
    let a_csr = ComplexCsrMatrix::<R, F>::from_host(client, n, n, rp, ci, vals).unwrap();
    let xh: Vec<Complex<F>> = (0..n).map(|i| det_c(500 + i as u64)).collect();
    let x = ComplexDeviceVec::<R, F>::from_slice(client, &xh);
    let mut y = ComplexDeviceVec::<R, F>::zeros(client, n);
    zcsr_spmv(
        client,
        c_from(1.0, 0.0),
        &a_csr,
        &x,
        c_from(0.0, 0.0),
        &mut y,
    )
    .unwrap();
    sync_device(client);
    let mut times = Vec::with_capacity(21);
    for _ in 0..21 {
        let t0 = Instant::now();
        zcsr_spmv(
            client,
            c_from(1.0, 0.0),
            &a_csr,
            &x,
            c_from(0.0, 0.0),
            &mut y,
        )
        .unwrap();
        sync_device(client);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let ms = median_ms(times);
    let scalar_bytes = if F::is_f64() { 8.0 } else { 4.0 };
    let bytes =
        (nnz as f64) * (4.0 + 2.0 * scalar_bytes) + (n as f64) * (4.0 + 4.0 * scalar_bytes);
    let gbs = bytes / (ms * 1e6);
    println!("  zcsr_spmv ({label:<14}): {ms:8.3} ms  ({gbs:6.1} GB/s)");

    for &nrhs in &[16usize, 32] {
        let bh: Vec<Complex<F>> = (0..n * nrhs).map(|i| det_c(600 + i as u64)).collect();
        let b = ComplexDenseMatrix::<R, F>::from_col_major(client, n, nrhs, &bh).unwrap();
        let mut c = ComplexDenseMatrix::<R, F>::zeros(client, n, nrhs);
        zcsr_spmm(
            client,
            c_from(1.0, 0.0),
            &a_csr,
            &b,
            c_from(0.0, 0.0),
            &mut c,
        )
        .unwrap();
        sync_device(client);
        let mut times = Vec::with_capacity(11);
        for _ in 0..11 {
            let t0 = Instant::now();
            zcsr_spmm(
                client,
                c_from(1.0, 0.0),
                &a_csr,
                &b,
                c_from(0.0, 0.0),
                &mut c,
            )
            .unwrap();
            sync_device(client);
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let ms = median_ms(times);
        let spmm_tag = format!("{label} x{nrhs}");
        println!("  zcsr_spmm ({spmm_tag:<14}): {ms:8.3} ms");
    }
}

fn run_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend_label: &str) {
    println!(
        "\n========================================================================\n\
         Scaled-Up Tier 12 Complex Benchmark — {backend_label} (Complex<{}>)\n\
         ========================================================================",
        F::NAME
    );

    // ------------------------------------------------------------------------
    // 1. Complex BLAS-3: zgemm, zherk, ztrsm
    // ------------------------------------------------------------------------
    if should_run("blas3") {
        println!("\n[1] Scaled Complex BLAS-3 (zgemm / zherk / ztrsm)");
        for &n in &[2048usize, 4096] {
            let reps = if n <= 2048 { 5 } else { 3 };
            let ah = make_complex_general::<F>(n, n, 100);
            let bh = make_complex_general::<F>(n, n, 200);
            let a = ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &ah).unwrap();
            let b = ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &bh).unwrap();
            let mut c = ComplexDenseMatrix::<R, F>::zeros(client, n, n);

            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                c_from(1.0, 0.0),
                &a,
                &b,
                c_from(0.0, 0.0),
                &mut c,
            )
            .unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                zgemm(
                    client,
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    c_from(1.0, 0.0),
                    &a,
                    &b,
                    c_from(0.0, 0.0),
                    &mut c,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let ms = median_ms(times);
            let gflops = 8.0 * (n as f64).powi(3) / (ms * 1e6);
            println!("  zgemm ({n}x{n}):       {ms:8.3} ms  ({gflops:8.1} GFLOP/s)");

            zherk(
                client,
                Uplo::Lower,
                ComplexOp::NoTrans,
                F::from_f64_lossy(1.0),
                &a,
                F::from_f64_lossy(0.0),
                &mut c,
            )
            .unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                zherk(
                    client,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    F::from_f64_lossy(0.0),
                    &mut c,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let ms = median_ms(times);
            let gflops = 4.0 * (n as f64).powi(3) / (ms * 1e6);
            println!("  zherk ({n}x{n}):       {ms:8.3} ms  ({gflops:8.1} GFLOP/s)");

            drop(a);
            drop(b);
            drop(c);
            client.memory_cleanup();
        }

        {
            let n = 2048usize;
            let ah = make_complex_general::<F>(n, n, 300);
            let bh = make_complex_general::<F>(n, n, 400);
            let a = ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &ah).unwrap();
            let mut b = ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &bh).unwrap();
            ztrsm(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::NoTrans,
                Diag::NonUnit,
                c_from(1.0, 0.0),
                &a,
                &mut b,
            )
            .unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                ztrsm(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    Diag::NonUnit,
                    c_from(1.0, 0.0),
                    &a,
                    &mut b,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let ms = median_ms(times);
            let gflops = 4.0 * (n as f64).powi(3) / (ms * 1e6);
            println!("  ztrsm (2048x2048):     {ms:8.3} ms  ({gflops:8.1} GFLOP/s)");
        }
        client.memory_cleanup();
    }

    // ------------------------------------------------------------------------
    // 2. Complex Sparse Algebra: zcsr_spmv, zcsr_spmm
    // ------------------------------------------------------------------------
    if should_run("sparse") {
        println!("\n[2] Scaled Complex Sparse Algebra (2D 512^2 = 262K & 3D 64^3 = 262K)");
        {
            let (n, rp, ci, vals) = make_2d_magnetic_laplacian::<F>(512, 512, 0.2, 0.35);
            bench_sparse_case::<R, F>(client, "2D 512^2", n, &rp, &ci, &vals);
        }
        client.memory_cleanup();
        {
            let (n, rp, ci, vals) = make_3d_magnetic_laplacian::<F>(64, 64, 64, 0.2, 0.35);
            bench_sparse_case::<R, F>(client, "3D 64^3", n, &rp, &ci, &vals);
        }
        client.memory_cleanup();
    }

    // ------------------------------------------------------------------------
    // 3. Complex Dense Direct: zpotrf, zgetrf, zgeqrf
    // ------------------------------------------------------------------------
    if should_run("dense") {
        println!("\n[3] Scaled Complex Dense Direct (zpotrf / zgetrf / zgeqrf)");
        for &n in &[2048usize, 4096] {
            let reps = 3usize;
            {
                let hpd_h = make_hermitian_diag_dom::<F>(n, 4.0, 700);
                let hpd_orig =
                    ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &hpd_h).unwrap();
                let mut work = hpd_orig.clone_device(client).unwrap();
                zpotrf(client, Uplo::Lower, &mut work).unwrap();
                sync_device(client);
                let mut times = Vec::with_capacity(reps);
                for _ in 0..reps {
                    work.copy_from(client, &hpd_orig).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    zpotrf(client, Uplo::Lower, &mut work).unwrap();
                    sync_device(client);
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let ms = median_ms(times);
                let gflops = (4.0 / 3.0) * (n as f64).powi(3) / (ms * 1e6);
                println!("  zpotrf ({n:4}x{n:<4}):   {ms:8.3} ms  ({gflops:7.1} GFLOP/s)");
            }
            client.memory_cleanup();

            {
                let gen_h = make_complex_general::<F>(n, n, 800);
                let gen_orig =
                    ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &gen_h).unwrap();
                let mut work_lu = gen_orig.clone_device(client).unwrap();
                zgetrf(client, &mut work_lu).unwrap();
                sync_device(client);
                let mut times = Vec::with_capacity(reps);
                for _ in 0..reps {
                    work_lu.copy_from(client, &gen_orig).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    zgetrf(client, &mut work_lu).unwrap();
                    sync_device(client);
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let ms = median_ms(times);
                let gflops = (8.0 / 3.0) * (n as f64).powi(3) / (ms * 1e6);
                println!("  zgetrf ({n:4}x{n:<4}):   {ms:8.3} ms  ({gflops:7.1} GFLOP/s)");

                let mut work_qr = gen_orig.clone_device(client).unwrap();
                zgeqrf(client, &mut work_qr).unwrap();
                sync_device(client);
                let mut times = Vec::with_capacity(reps);
                for _ in 0..reps {
                    work_qr.copy_from(client, &gen_orig).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    zgeqrf(client, &mut work_qr).unwrap();
                    sync_device(client);
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let ms = median_ms(times);
                let gflops = (16.0 / 3.0) * (n as f64).powi(3) / (ms * 1e6);
                println!("  zgeqrf ({n:4}x{n:<4}):   {ms:8.3} ms  ({gflops:7.1} GFLOP/s)");
            }
            client.memory_cleanup();
        }
    }

    // ------------------------------------------------------------------------
    // 4. Complex Spectral: zheevd, zhegvd, zgesvd
    // ------------------------------------------------------------------------
    if should_run("spectral") {
        println!("\n[4] Scaled Complex Spectral (zheevd / zhegvd / zgesvd)");
        for &n in &[512usize, 1024] {
            let reps = 3usize;
            let ah = make_hermitian_diag_dom::<F>(n, 1.5, 900);
            let bh = make_hermitian_diag_dom::<F>(n, 4.0, 950);
            let gh = make_complex_general::<F>(n, n, 980);
            let a = ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &ah).unwrap();
            let b = ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &bh).unwrap();
            let g = ComplexDenseMatrix::<R, F>::from_col_major(client, n, n, &gh).unwrap();

            let _ = zheevd(client, Uplo::Lower, EigJob::ValuesAndVectors, &a).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                let _ = zheevd(client, Uplo::Lower, EigJob::ValuesAndVectors, &a).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!("  zheevd ({n:4}x{n:<4}):   {:8.3} ms", median_ms(times));

            let _ = zhegvd(
                client,
                GenEigType::AxEqLambdaBx,
                Uplo::Lower,
                EigJob::ValuesAndVectors,
                &a,
                &b,
            )
            .unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                let _ = zhegvd(
                    client,
                    GenEigType::AxEqLambdaBx,
                    Uplo::Lower,
                    EigJob::ValuesAndVectors,
                    &a,
                    &b,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!("  zhegvd ({n:4}x{n:<4}):   {:8.3} ms", median_ms(times));

            let _ = zgesvd(client, SvdJob::Thin, &g).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = Instant::now();
                let _ = zgesvd(client, SvdJob::Thin, &g).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!("  zgesvd ({n:4}x{n:<4}):   {:8.3} ms", median_ms(times));
            client.memory_cleanup();
        }
    }

    // ------------------------------------------------------------------------
    // 5. Complex Sparse Direct: Cholesky, LU, LDL^H, LDL^T, QR
    // ------------------------------------------------------------------------
    if should_run("direct") {
        println!("\n[5] Scaled Complex Sparse Direct (Cholesky / LU / LDL^H / LDL^T / QR)");

        // 5a. ComplexSparseCholesky: 2D 256^2 (65.5K) & 3D 24^3 (13.8K)
        {
            let cases: [(&str, HostCsr<F>); 2] = [
                (
                    "SparseChol 2D 256^2:",
                    make_2d_magnetic_laplacian::<F>(256, 256, 0.25, 0.35),
                ),
                (
                    "SparseChol 3D 24^3:",
                    make_3d_magnetic_laplacian::<F>(24, 24, 24, 0.25, 0.35),
                ),
            ];
            for (label, (n, rp, ci, vals)) in cases {
                let a_csr =
                    ComplexCsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
                let bh: Vec<Complex<F>> = (0..n).map(|i| det_c(1100 + i as u64)).collect();
                let b = ComplexDeviceVec::<R, F>::from_slice(client, &bh);
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
                let mut chol = ComplexSparseCholesky::<R, F>::analyze_csr(
                    client,
                    &a_csr,
                    Ordering::NestedDissection,
                )
                .unwrap();
                chol.factorize(client, &a_csr).unwrap();
                chol.solve(client, &b, &mut x).unwrap();
                sync_device(client);
                let mut f_times = Vec::with_capacity(5);
                let mut s_times = Vec::with_capacity(5);
                for _ in 0..5 {
                    let t0 = Instant::now();
                    chol.factorize(client, &a_csr).unwrap();
                    sync_device(client);
                    f_times.push(t0.elapsed().as_secs_f64() * 1e3);

                    let t1 = Instant::now();
                    chol.solve(client, &b, &mut x).unwrap();
                    sync_device(client);
                    s_times.push(t1.elapsed().as_secs_f64() * 1e3);
                }
                println!(
                    "  {label:<24} factor={:8.3} ms  solve={:7.3} ms",
                    median_ms(f_times),
                    median_ms(s_times)
                );
                client.memory_cleanup();
            }
        }

        // 5b. ComplexSparseLu: 2D 256^2 (65.5K) & 3D 20^3 (8.0K)
        {
            let cases: [(&str, HostCsr<F>); 2] = [
                (
                    "SparseLu 2D 256^2:",
                    make_2d_complex_convdiff::<F>(256, 256),
                ),
                (
                    "SparseLu 3D 20^3:",
                    make_3d_complex_convdiff::<F>(20, 20, 20),
                ),
            ];
            for (label, (n, rp, ci, vals)) in cases {
                let a_lu =
                    ComplexCsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
                let bh: Vec<Complex<F>> = (0..n).map(|i| det_c(1150 + i as u64)).collect();
                let b = ComplexDeviceVec::<R, F>::from_slice(client, &bh);
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
                let mut slu = ComplexSparseLu::<R, F>::analyze_csr(
                    client,
                    &a_lu,
                    Ordering::NestedDissection,
                )
                .unwrap();
                slu.factorize(client, &a_lu).unwrap();
                slu.solve(client, &b, &mut x).unwrap();
                sync_device(client);
                let mut f_times = Vec::with_capacity(3);
                let mut s_times = Vec::with_capacity(3);
                for _ in 0..3 {
                    let t0 = Instant::now();
                    slu.factorize(client, &a_lu).unwrap();
                    sync_device(client);
                    f_times.push(t0.elapsed().as_secs_f64() * 1e3);

                    let t1 = Instant::now();
                    slu.solve(client, &b, &mut x).unwrap();
                    sync_device(client);
                    s_times.push(t1.elapsed().as_secs_f64() * 1e3);
                }
                println!(
                    "  {label:<24} factor={:8.3} ms  solve={:7.3} ms",
                    median_ms(f_times),
                    median_ms(s_times)
                );
                client.memory_cleanup();
            }
        }

        // 5c. ComplexSparseLdlt Hermitian: 2D 128^2 (16.4K) & 3D 16^3 (4.1K)
        {
            let cases: [(&str, HostCsr<F>); 2] = [
                (
                    "SparseLdlt H 2D 128^2:",
                    make_2d_magnetic_laplacian::<F>(128, 128, -1.75, 0.35),
                ),
                (
                    "SparseLdlt H 3D 16^3:",
                    make_3d_magnetic_laplacian::<F>(16, 16, 16, -2.25, 0.35),
                ),
            ];
            for (label, (n, rp, ci, vals)) in cases {
                let a = ComplexCsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
                let bh: Vec<Complex<F>> = (0..n).map(|i| det_c(1200 + i as u64)).collect();
                let b = ComplexDeviceVec::<R, F>::from_slice(client, &bh);
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
                let mut ldlt = ComplexSparseLdlt::<R, F>::analyze_csr(
                    client,
                    &a,
                    ComplexSymmetry::Hermitian,
                    Ordering::NestedDissection,
                    LdltConfig::default(),
                )
                .unwrap();
                ldlt.factorize(client, &a).unwrap();
                ldlt.solve(client, &b, &mut x).unwrap();
                sync_device(client);
                let mut f_times = Vec::with_capacity(3);
                let mut s_times = Vec::with_capacity(3);
                for _ in 0..3 {
                    let t0 = Instant::now();
                    ldlt.factorize(client, &a).unwrap();
                    sync_device(client);
                    f_times.push(t0.elapsed().as_secs_f64() * 1e3);

                    let t1 = Instant::now();
                    ldlt.solve(client, &b, &mut x).unwrap();
                    sync_device(client);
                    s_times.push(t1.elapsed().as_secs_f64() * 1e3);
                }
                println!(
                    "  {label:<24} factor={:8.3} ms  solve={:7.3} ms",
                    median_ms(f_times),
                    median_ms(s_times)
                );
                client.memory_cleanup();
            }
        }

        // 5d. ComplexSparseLdlt Symmetric: 2D 128^2 (16.4K) & 3D 16^3 (4.1K)
        {
            let cases: [(&str, HostCsr<F>); 2] = [
                (
                    "SparseLdlt S 2D 128^2:",
                    make_2d_helmholtz_sym::<F>(128, 128, 1.5, 0.4),
                ),
                (
                    "SparseLdlt S 3D 16^3:",
                    make_3d_helmholtz_sym::<F>(16, 16, 16, 2.0, 0.4),
                ),
            ];
            for (label, (n, rp, ci, vals)) in cases {
                let a = ComplexCsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
                let bh: Vec<Complex<F>> = (0..n).map(|i| det_c(1250 + i as u64)).collect();
                let b = ComplexDeviceVec::<R, F>::from_slice(client, &bh);
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
                let mut ldlt = ComplexSparseLdlt::<R, F>::analyze_csr(
                    client,
                    &a,
                    ComplexSymmetry::Symmetric,
                    Ordering::NestedDissection,
                    LdltConfig::default(),
                )
                .unwrap();
                ldlt.factorize(client, &a).unwrap();
                ldlt.solve(client, &b, &mut x).unwrap();
                sync_device(client);
                let mut f_times = Vec::with_capacity(3);
                let mut s_times = Vec::with_capacity(3);
                for _ in 0..3 {
                    let t0 = Instant::now();
                    ldlt.factorize(client, &a).unwrap();
                    sync_device(client);
                    f_times.push(t0.elapsed().as_secs_f64() * 1e3);

                    let t1 = Instant::now();
                    ldlt.solve(client, &b, &mut x).unwrap();
                    sync_device(client);
                    s_times.push(t1.elapsed().as_secs_f64() * 1e3);
                }
                println!(
                    "  {label:<24} factor={:8.3} ms  solve={:7.3} ms",
                    median_ms(f_times),
                    median_ms(s_times)
                );
                client.memory_cleanup();
            }
        }

        // 5e. ComplexSparseQr: 2D 128^2 (16.4K)
        {
            let (n, rp, ci, vals) = make_2d_complex_convdiff::<F>(128, 128);
            let a = ComplexCsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let bh: Vec<Complex<F>> = (0..n).map(|i| det_c(1280 + i as u64)).collect();
            let b = ComplexDeviceVec::<R, F>::from_slice(client, &bh);
            let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
            let mut sqr =
                ComplexSparseQr::<R, F>::analyze_csr(client, &a, Ordering::Colamd).unwrap();
            sqr.factorize(client, &a).unwrap();
            sqr.solve(client, &b, &mut x).unwrap();
            sync_device(client);
            let mut f_times = Vec::with_capacity(3);
            let mut s_times = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                sqr.factorize(client, &a).unwrap();
                sync_device(client);
                f_times.push(t0.elapsed().as_secs_f64() * 1e3);

                let t1 = Instant::now();
                sqr.solve(client, &b, &mut x).unwrap();
                sync_device(client);
                s_times.push(t1.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "  {:<24} factor={:8.3} ms  solve={:7.3} ms",
                "SparseQr 2D 128^2:",
                median_ms(f_times),
                median_ms(s_times)
            );
            client.memory_cleanup();
        }
    }

    // ------------------------------------------------------------------------
    // 6. Complex Krylov Solvers
    // ------------------------------------------------------------------------
    if should_run("krylov") {
        println!("\n[6] Scaled Complex Krylov Solvers (2D 256^2 = 65.5K & 2D 128^2 = 16.4K)");
        let rtol = if F::is_f64() { 1e-6 } else { 1e-4 };
        let cfg = IterativeConfig {
            max_iters: 1000,
            rtol,
            atol: 0.0,
            ..Default::default()
        };
        let gm_cfg = GmresConfig {
            restart: 30,
            max_iters: 500,
            rtol,
            atol: 0.0,
            ..Default::default()
        };

        {
            let (n, rp, ci, vals) = make_2d_magnetic_laplacian::<F>(256, 256, 0.2, 0.35);
            let a_hpd =
                ComplexCsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let bh: Vec<Complex<F>> = (0..n).map(|i| det_c(1300 + i as u64)).collect();
            let b = ComplexDeviceVec::<R, F>::from_slice(client, &bh);
            let jac = ComplexJacobiPreconditioner::from_csr(client, &a_hpd).unwrap();
            let ic0 = ComplexIc0Preconditioner::from_csr(client, &a_hpd).unwrap();

            let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
            let rep = zpcg_solve(client, &a_hpd, &jac, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = zpcg_solve(client, &a_hpd, &jac, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "  zpcg + Jacobi (65k):   {:8.3} ms  (iters={}, conv={})",
                median_ms(times),
                rep.iterations,
                rep.converged
            );

            let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
            let rep = zpcg_solve(client, &a_hpd, &ic0, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = zpcg_solve(client, &a_hpd, &ic0, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "  zpcg + IC0 (65k):      {:8.3} ms  (iters={}, conv={})",
                median_ms(times),
                rep.iterations,
                rep.converged
            );

            let (_, crp, cci, cvals) = make_2d_complex_convdiff::<F>(256, 256);
            let a_ns =
                ComplexCsrMatrix::<R, F>::from_host(client, n, n, &crp, &cci, &cvals).unwrap();
            let ilu0 = ComplexIlu0Preconditioner::from_csr(client, &a_ns).unwrap();

            let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
            let rep = zgmres_solve(client, &a_ns, &ilu0, &b, &mut x, &gm_cfg).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = zgmres_solve(client, &a_ns, &ilu0, &b, &mut x, &gm_cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "  zgmres + ILU0 (65k):   {:8.3} ms  (iters={}, conv={})",
                median_ms(times),
                rep.iterations,
                rep.converged
            );

            let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
            let rep = zbicgstab_solve(client, &a_ns, &ilu0, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = zbicgstab_solve(client, &a_ns, &ilu0, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "  zbicgstab+ILU0 (65k):  {:8.3} ms  (iters={}, conv={})",
                median_ms(times),
                rep.iterations,
                rep.converged
            );
        }
        client.memory_cleanup();

        {
            let (n16, hrp, hci, hvals) = make_2d_helmholtz_sym::<F>(128, 128, 1.35, 0.55);
            let a_helm =
                ComplexCsrMatrix::<R, F>::from_host(client, n16, n16, &hrp, &hci, &hvals).unwrap();
            let bh: Vec<Complex<F>> = (0..n16).map(|i| det_c(1400 + i as u64)).collect();
            let b = ComplexDeviceVec::<R, F>::from_slice(client, &bh);
            let jac_h = ComplexJacobiPreconditioner::from_csr(client, &a_helm).unwrap();

            let mut x = ComplexDeviceVec::<R, F>::zeros(client, n16);
            let rep = zcocg_solve(client, &a_helm, &jac_h, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n16);
                sync_device(client);
                let t0 = Instant::now();
                let _ = zcocg_solve(client, &a_helm, &jac_h, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "  zcocg + Jacobi (16k):  {:8.3} ms  (iters={}, conv={})",
                median_ms(times),
                rep.iterations,
                rep.converged
            );

            let mut x = ComplexDeviceVec::<R, F>::zeros(client, n16);
            let rep = zcsym_solve(client, &a_helm, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut x = ComplexDeviceVec::<R, F>::zeros(client, n16);
                sync_device(client);
                let t0 = Instant::now();
                let _ = zcsym_solve(client, &a_helm, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "  zcsym (16k):           {:8.3} ms  (iters={}, conv={})",
                median_ms(times),
                rep.iterations,
                rep.converged
            );
        }
        client.memory_cleanup();
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let device = cubecl::cuda::CudaDevice::new(0);
        let client = cubecl::cuda::CudaRuntime::client(&device);
        if should_run_prec("f64") {
            run_suite::<cubecl::cuda::CudaRuntime, f64>(&client, "CUDA");
        }
        if should_run_prec("f32") {
            run_suite::<cubecl::cuda::CudaRuntime, f32>(&client, "CUDA");
        }
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let device = cubecl::wgpu::WgpuDevice::default();
        let client = cubecl::wgpu::WgpuRuntime::client(&device);
        if should_run_prec("f64") {
            run_suite::<cubecl::wgpu::WgpuRuntime, f64>(&client, "WGPU-SPIRV");
        }
        if should_run_prec("f32") {
            run_suite::<cubecl::wgpu::WgpuRuntime, f32>(&client, "WGPU-SPIRV");
        }
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let device = cubecl::wgpu::WgpuDevice::default();
        let client = cubecl::wgpu::WgpuRuntime::client(&device);
        if should_run_prec("f32") {
            run_suite::<cubecl::wgpu::WgpuRuntime, f32>(&client, "WGPU-WGSL");
        }
    }
}
