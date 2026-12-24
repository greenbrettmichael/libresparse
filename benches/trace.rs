//! GPU Stochastic Trace & Diagonal Estimation Benchmark Suite
//! (`Hutchinson` vs `Hutch++` vs `XTrace` vs `XDiag`, plus implicit `logdet` / `expmv` traces).
//!
//! Workloads:
//! 1. Dense smooth RBF kernel (`2048 x 2048`, `sigma = 0.25`, `reg = 1e-3`):
//!    - Equal-budget (`m = 30, 60, 120` matvecs) accuracy & latency comparison of:
//!      Plain Hutchinson (`HutchppConfig::new(0, m)`), `Hutch++`, `XTrace`, and `XTrace + XDiag`.
//! 2. Sparse 2D SPD Laplacian (`64 x 64`, `n = 4096`) and 3D SPD Laplacian (`24 x 24 x 24`, `n = 13824`):
//!    - Explicit trace & diagonal estimation (`Hutchinson`, `Hutch++`, `XTrace`, `XDiag`) at `m = 60`.
//!    - Implicit matrix-function trace estimation (`hutchpp_trace_fun` SLQ for `Log` / `Inv` / `Sqrt` / `Exp(-0.1)`
//!      and `hutchpp_trace_expmv` Expokit for `Exp(-0.1)`) verified against closed-form Dirichlet eigenvalues.
//!
//! Run across backends:
//! - `cargo bench --bench trace --features cuda`
//! - `cargo bench --bench trace --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench trace --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::f64::consts::PI;
use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    Backend, CsrMatrix, DenseMatrix, ExpmvConfig, HutchppConfig, MatrixFunTraceConfig,
    MatrixFunction, ProbeDistribution, Scalar, XTraceConfig, hutchpp_trace, hutchpp_trace_expmv,
    hutchpp_trace_fun, xtrace, xtrace_diag,
};

trait BenchFloat: Scalar {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
    fn to_f64_lossy(self) -> f64;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn to_f64_lossy(self) -> f64 {
        self as f64
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
    fn from_f64_lossy(v: f64) -> Self {
        v
    }
    fn to_f64_lossy(self) -> f64 {
        self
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

fn build_rbf_matrix<F: BenchFloat>(n: usize, sigma: f64, diag_reg: f64) -> (Vec<F>, Vec<f64>, f64) {
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    let mut diag = vec![0.0f64; n];
    for j in 0..n {
        let xj = (j as f64) / (n as f64);
        for i in 0..n {
            let xi = (i as f64) / (n as f64);
            let d = xi - xj;
            let mut val = (-d * d * inv_2s2).exp();
            if i == j {
                val += diag_reg;
                diag[i] = val;
            }
            a[i + j * n] = F::from_f64_lossy(val);
        }
    }
    let tr: f64 = diag.iter().sum();
    (a, diag, tr)
}

fn build_laplacian_2d<R: Backend, F: BenchFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    shift: f64,
) -> (CsrMatrix<R, F>, Vec<f64>, Vec<f64>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    let diag_val = 4.0 + shift;
    row_ptr.push(0i32);
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;
            if y > 0 {
                col_ind.push((i - nx) as i32);
                values.push(F::from_f64_lossy(-1.0));
            }
            if x > 0 {
                col_ind.push((i - 1) as i32);
                values.push(F::from_f64_lossy(-1.0));
            }
            col_ind.push(i as i32);
            values.push(F::from_f64_lossy(diag_val));
            if x + 1 < nx {
                col_ind.push((i + 1) as i32);
                values.push(F::from_f64_lossy(-1.0));
            }
            if y + 1 < ny {
                col_ind.push((i + nx) as i32);
                values.push(F::from_f64_lossy(-1.0));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    let csr = CsrMatrix::from_host(client, n, n, &row_ptr, &col_ind, &values)
        .expect("2D Laplacian CSR upload");
    let mut eigs = Vec::with_capacity(n);
    for jy in 1..=ny {
        let cy = (PI * (jy as f64) / ((ny + 1) as f64)).cos();
        for jx in 1..=nx {
            let cx = (PI * (jx as f64) / ((nx + 1) as f64)).cos();
            eigs.push(shift + 4.0 - 2.0 * cx - 2.0 * cy);
        }
    }
    let diag = vec![diag_val; n];
    (csr, diag, eigs)
}

fn build_laplacian_3d<R: Backend, F: BenchFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    nz: usize,
    shift: f64,
) -> (CsrMatrix<R, F>, Vec<f64>, Vec<f64>) {
    let n = nx * ny * nz;
    let stride_y = nx;
    let stride_z = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(7 * n);
    let mut values = Vec::with_capacity(7 * n);
    let diag_val = 6.0 + shift;
    row_ptr.push(0i32);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = z * stride_z + y * stride_y + x;
                if z > 0 {
                    col_ind.push((i - stride_z) as i32);
                    values.push(F::from_f64_lossy(-1.0));
                }
                if y > 0 {
                    col_ind.push((i - stride_y) as i32);
                    values.push(F::from_f64_lossy(-1.0));
                }
                if x > 0 {
                    col_ind.push((i - 1) as i32);
                    values.push(F::from_f64_lossy(-1.0));
                }
                col_ind.push(i as i32);
                values.push(F::from_f64_lossy(diag_val));
                if x + 1 < nx {
                    col_ind.push((i + 1) as i32);
                    values.push(F::from_f64_lossy(-1.0));
                }
                if y + 1 < ny {
                    col_ind.push((i + stride_y) as i32);
                    values.push(F::from_f64_lossy(-1.0));
                }
                if z + 1 < nz {
                    col_ind.push((i + stride_z) as i32);
                    values.push(F::from_f64_lossy(-1.0));
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
    }
    let csr = CsrMatrix::from_host(client, n, n, &row_ptr, &col_ind, &values)
        .expect("3D Laplacian CSR upload");
    let mut eigs = Vec::with_capacity(n);
    for jz in 1..=nz {
        let cz = (PI * (jz as f64) / ((nz + 1) as f64)).cos();
        for jy in 1..=ny {
            let cy = (PI * (jy as f64) / ((ny + 1) as f64)).cos();
            for jx in 1..=nx {
                let cx = (PI * (jx as f64) / ((nx + 1) as f64)).cos();
                eigs.push(shift + 6.0 - 2.0 * cx - 2.0 * cy - 2.0 * cz);
            }
        }
    }
    let diag = vec![diag_val; n];
    (csr, diag, eigs)
}

fn vec_rel_err(exact: &[f64], approx: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&e, &a) in exact.iter().zip(approx.iter()) {
        let d = e - a;
        num += d * d;
        den += e * e;
    }
    (num / den.max(1e-30)).sqrt()
}

fn run_suite<R: Backend, F: BenchFloat>(client: &ComputeClient<R>, backend_name: &str) {
    println!();
    println!(
        "=========================================================================================="
    );
    println!(
        " Stochastic Trace & Diagonal Benchmarks — backend={backend_name} dtype={}",
        F::NAME
    );
    println!(
        "=========================================================================================="
    );

    // ---- Workload 1: Dense smooth RBF kernel (2048 x 2048) ----
    let n_rbf = 2048;
    let (rbf_host, rbf_diag, rbf_tr) = build_rbf_matrix::<F>(n_rbf, 0.25, 1e-3);
    let rbf_dev = DenseMatrix::from_col_major(client, n_rbf, n_rbf, &rbf_host).unwrap();

    println!();
    println!(
        "[Workload 1] Dense RBF Kernel ({n_rbf}x{n_rbf}, sigma=0.25, reg=1e-3, exact tr={rbf_tr:.4})"
    );
    println!(
        "{:<34} {:>8} {:>10} {:>12} {:>12} {:>12}",
        "Method", "Matvecs", "Time (ms)", "Trace RelErr", "SE / |tr|", "Diag RelErr"
    );
    println!("{}", "-".repeat(94));

    for &budget in &[30usize, 60, 120] {
        // Plain Hutchinson
        let cfg_h = HutchppConfig::new(0, budget).with_distribution(ProbeDistribution::Rademacher);
        let res_h = hutchpp_trace(client, &rbf_dev, &cfg_h).unwrap();
        let ms_h = bench_gpu(client, 1, 5, || {
            let _ = hutchpp_trace(client, &rbf_dev, &cfg_h).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12}",
            format!("Hutchinson (m={budget})"),
            res_h.matvecs,
            ms_h,
            (res_h.trace - rbf_tr).abs() / rbf_tr,
            res_h.std_error / rbf_tr,
            "-"
        );

        // Hutch++
        let cfg_hpp = HutchppConfig::from_budget(budget);
        let res_hpp = hutchpp_trace(client, &rbf_dev, &cfg_hpp).unwrap();
        let ms_hpp = bench_gpu(client, 1, 5, || {
            let _ = hutchpp_trace(client, &rbf_dev, &cfg_hpp).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12}",
            format!("Hutch++ (m={budget})"),
            res_hpp.matvecs,
            ms_hpp,
            (res_hpp.trace - rbf_tr).abs() / rbf_tr,
            res_hpp.std_error / rbf_tr,
            "-"
        );

        // XTrace (Sphere)
        let cfg_xt = XTraceConfig::from_budget(budget);
        let res_xt = xtrace(client, &rbf_dev, &cfg_xt).unwrap();
        let ms_xt = bench_gpu(client, 1, 5, || {
            let _ = xtrace(client, &rbf_dev, &cfg_xt).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12}",
            format!("XTrace Sphere (m={budget})"),
            res_xt.matvecs,
            ms_xt,
            (res_xt.trace - rbf_tr).abs() / rbf_tr,
            res_xt.std_error / rbf_tr,
            "-"
        );

        // XTrace + XDiag (Rademacher)
        let cfg_xd = XTraceConfig::for_diag(budget / 2);
        let res_xd = xtrace_diag(client, &rbf_dev, &cfg_xd).unwrap();
        let est_diag: Vec<f64> = res_xd
            .diag
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(BenchFloat::to_f64_lossy)
            .collect();
        let ms_xd = bench_gpu(client, 1, 5, || {
            let _ = xtrace_diag(client, &rbf_dev, &cfg_xd).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12.3e}",
            format!("XTrace+XDiag Rad (m={budget})"),
            res_xd.matvecs,
            ms_xd,
            (res_xd.trace - rbf_tr).abs() / rbf_tr,
            res_xd.trace_std_error / rbf_tr,
            vec_rel_err(&rbf_diag, &est_diag)
        );
    }

    // ---- Workload 2: Sparse 2D (64x64) & 3D (24x24x24) SPD Laplacians ----
    let (lap2d, diag2d, eigs2d) = build_laplacian_2d::<R, F>(client, 64, 64, 1.0);
    let (lap3d, diag3d, eigs3d) = build_laplacian_3d::<R, F>(client, 24, 24, 24, 1.0);

    for (label, csr, diag_ex, eigs) in [
        ("2D SPD Laplacian 64x64 (n=4096)", &lap2d, &diag2d, &eigs2d),
        (
            "3D SPD Laplacian 24x24x24 (n=13824)",
            &lap3d,
            &diag3d,
            &eigs3d,
        ),
    ] {
        let tr_ex: f64 = diag_ex.iter().sum();
        let exact_logdet: f64 = eigs.iter().map(|&x| x.ln()).sum();
        let exact_inv: f64 = eigs.iter().map(|&x| 1.0 / x).sum();
        let exact_sqrt: f64 = eigs.iter().map(|&x| x.sqrt()).sum();
        let exact_exp: f64 = eigs.iter().map(|&x| (-0.1 * x).exp()).sum();

        println!();
        println!(
            "[Workload 2] Sparse CSR {label} (nnz={}, exact tr={tr_ex:.1}, logdet={exact_logdet:.2})",
            csr.nnz()
        );
        println!(
            "{:<34} {:>8} {:>10} {:>12} {:>12} {:>12}",
            "Method", "Matvecs", "Time (ms)", "Trace RelErr", "SE / |tr|", "Diag RelErr"
        );
        println!("{}", "-".repeat(94));

        // Explicit trace & diag (m = 60)
        let cfg_h = HutchppConfig::new(0, 60);
        let r_h = hutchpp_trace(client, csr, &cfg_h).unwrap();
        let ms_h = bench_gpu(client, 1, 5, || {
            let _ = hutchpp_trace(client, csr, &cfg_h).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12}",
            "Hutchinson (m=60)",
            r_h.matvecs,
            ms_h,
            (r_h.trace - tr_ex).abs() / tr_ex,
            r_h.std_error / tr_ex,
            "-"
        );

        let cfg_hpp = HutchppConfig::from_budget(60);
        let r_hpp = hutchpp_trace(client, csr, &cfg_hpp).unwrap();
        let ms_hpp = bench_gpu(client, 1, 5, || {
            let _ = hutchpp_trace(client, csr, &cfg_hpp).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12}",
            "Hutch++ (m=60)",
            r_hpp.matvecs,
            ms_hpp,
            (r_hpp.trace - tr_ex).abs() / tr_ex,
            r_hpp.std_error / tr_ex,
            "-"
        );

        let cfg_xt = XTraceConfig::from_budget(60);
        let r_xt = xtrace(client, csr, &cfg_xt).unwrap();
        let ms_xt = bench_gpu(client, 1, 5, || {
            let _ = xtrace(client, csr, &cfg_xt).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12}",
            "XTrace Sphere (m=60)",
            r_xt.matvecs,
            ms_xt,
            (r_xt.trace - tr_ex).abs() / tr_ex,
            r_xt.std_error / tr_ex,
            "-"
        );

        let cfg_xd = XTraceConfig::for_diag(30);
        let r_xd = xtrace_diag(client, csr, &cfg_xd).unwrap();
        let d_est: Vec<f64> = r_xd
            .diag
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(BenchFloat::to_f64_lossy)
            .collect();
        let ms_xd = bench_gpu(client, 1, 5, || {
            let _ = xtrace_diag(client, csr, &cfg_xd).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12.3e}",
            "XTrace+XDiag Rad (m=60)",
            r_xd.matvecs,
            ms_xd,
            (r_xd.trace - tr_ex).abs() / tr_ex,
            r_xd.trace_std_error / tr_ex,
            vec_rel_err(diag_ex, &d_est)
        );

        // Implicit matrix-function traces (Hutch++ SLQ, sketch=16, probes=16, lanczos=25)
        let mf_cfg = MatrixFunTraceConfig::with_dims(16, 16, 25);
        for (mf_name, mf, exact_val) in [
            ("Hutch++ SLQ logdet(A)", MatrixFunction::Log, exact_logdet),
            ("Hutch++ SLQ tr(A^-1)", MatrixFunction::Inv, exact_inv),
            ("Hutch++ SLQ tr(sqrt(A))", MatrixFunction::Sqrt, exact_sqrt),
            (
                "Hutch++ SLQ tr(exp(-0.1 A))",
                MatrixFunction::Exp(-0.1),
                exact_exp,
            ),
        ] {
            let r_mf = hutchpp_trace_fun(client, csr, mf, &mf_cfg).unwrap();
            let ms_mf = bench_gpu(client, 1, 3, || {
                let _ = hutchpp_trace_fun(client, csr, mf, &mf_cfg).unwrap();
            });
            println!(
                "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12}",
                mf_name,
                r_mf.matvecs,
                ms_mf,
                (r_mf.trace - exact_val).abs() / exact_val.abs(),
                r_mf.std_error / exact_val.abs(),
                "-"
            );
        }

        // Expokit expmv Hutch++ comparison on tr(exp(-0.1 A))
        let expmv_cfg = ExpmvConfig {
            krylov_dim: 20,
            tol: 1e-6,
            ..Default::default()
        };
        let hpp_exp_cfg = HutchppConfig::new(12, 12);
        let r_exp = hutchpp_trace_expmv(client, csr, -0.1, true, &expmv_cfg, &hpp_exp_cfg).unwrap();
        let ms_exp = bench_gpu(client, 1, 3, || {
            let _ = hutchpp_trace_expmv(client, csr, -0.1, true, &expmv_cfg, &hpp_exp_cfg).unwrap();
        });
        println!(
            "{:<34} {:>8} {:>10.3} {:>12.3e} {:>12.3e} {:>12}",
            "Hutch++ expmv tr(exp(-0.1 A))",
            r_exp.matvecs,
            ms_exp,
            (r_exp.trace - exact_exp).abs() / exact_exp.abs(),
            r_exp.std_error / exact_exp.abs(),
            "-"
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = libresparse::CudaRuntime::client(&Default::default());
        run_suite::<libresparse::CudaRuntime, f64>(&client, "CUDA");
        run_suite::<libresparse::CudaRuntime, f32>(&client, "CUDA");
    }

    #[cfg(all(not(feature = "cuda"), feature = "wgpu-spirv"))]
    {
        let client = libresparse::WgpuRuntime::client(&Default::default());
        run_suite::<libresparse::WgpuRuntime, f64>(&client, "WGPU-SPIRV");
        run_suite::<libresparse::WgpuRuntime, f32>(&client, "WGPU-SPIRV");
    }

    #[cfg(all(not(feature = "cuda"), not(feature = "wgpu-spirv"), feature = "wgpu"))]
    {
        let client = libresparse::WgpuRuntime::client(&Default::default());
        run_suite::<libresparse::WgpuRuntime, f32>(&client, "WGPU-WGSL");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!("Enable `--features cuda`, `--features wgpu-spirv`, or `--features wgpu`.");
    }
}
