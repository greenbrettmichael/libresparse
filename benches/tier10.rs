//! Tier 10 scaled GPU benchmark suite for `libresparse` matching
//! `benches/tier10_cuda_baseline.cpp` on identical workloads:
//! 1. SPD Preconditioner Setup, Refactorize, Apply & PCG Total Solve
//!    (`2D Poisson 256²` `n = 65,536` and `3D Poisson 48³` `n = 110,592`):
//!    - `Ic0Preconditioner` (exact level-scheduled `IC(0)`)
//!    - `ParIc0Preconditioner` (`Natural` ExactSpTrsv, `Natural` JacobiIter(4), `Multicolor` ExactSpTrsv)
//!    - `IckPreconditioner` (`IC(1)` exact wavefront & `IC(1)` ParIC async factor)
//!    - `SpaiPreconditioner` (`SparsityOfA` & `PowerOfA(2)`)
//!    - `AinvPreconditioner` (`SAINV`, `symmetric: true`, `drop_tol: 0.05`)
//! 2. Nonsymmetric Preconditioner Setup, Refactorize, Apply & GMRES(30) Total Solve
//!    (`2D Conv-Diff 256²` `n = 65,536` and `3D Conv-Diff 40³` `n = 64,000`):
//!    - `Ilu0Preconditioner` (exact level-scheduled `ILU(0)`)
//!    - `ParIlu0Preconditioner` (`Natural` ExactSpTrsv, `Multicolor` ExactSpTrsv)
//!    - `IlukPreconditioner` (`ILU(1)` exact wavefront & `ILU(1)` ParILU async factor)
//!    - `IlutPreconditioner` (`ILUT(p=15, tau=1e-3)` with `Ordering::Rcm`)
//!    - `SpaiPreconditioner` (`SparsityOfA`)
//!    - `AinvPreconditioner` (`AINV`, `symmetric: false`, `drop_tol: 0.05`)
//! 3. MC64 Matching & GPU Equilibration for Hard Direct Solves:
//!    - Zero-diagonal ill-scaled `2D 128²` (`n = 16,384`, `10^10` entry span):
//!      `SparseLu` (`AMD` + `EquilibrationMethod::Mc64Ruiz`)
//!    - Ill-scaled symmetric-indefinite KKT saddle-point (`96²` velocity + `48²` pressure, `n = 11,520`):
//!      `SparseLdlt` (`AMD` + `EquilibrationMethod::RuizInf` vs `None`)
//!    - Standalone GPU `RuizInf` equilibration on `2D 512²` (`n = 262,144`, `1.31M` nnz)
//! 4. RCM Bandwidth Reduction & GPU Symmetric CSR Permutation:
//!    - Randomly scrambled `2D 256²` (`n = 65,536`) & `3D 48³` (`n = 110,592`)
//!
//! Run with:
//! - `cargo bench --bench tier10 --features cuda`
//! - `cargo bench --bench tier10 --features wgpu-spirv`
//! - `cargo bench --bench tier10 --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    AinvConfig, AinvPreconditioner, CsrMatrix, DeviceVec, EquilibrationConfig, EquilibrationMethod,
    GmresConfig, Ic0Preconditioner, IckConfig, IckPreconditioner, Ilu0Preconditioner, IlukConfig,
    IlukPreconditioner, IlutConfig, IlutPreconditioner, IterativeConfig, LdltConfig, Ordering,
    ParIc0Preconditioner, ParIlu0Preconditioner, ParIluApplyMode, ParIluConfig, Preconditioner,
    SpaiConfig, SpaiPattern, SpaiPreconditioner, SparseLdlt, SparseLu, SparseLuConfig, axpy,
    csr_bandwidth_and_profile, csr_permute_symmetric, csr_spmv, equilibrate_csr, gmres_solve,
    multicolor_order, nrm2, pcg_solve, rcm_order_csr,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn is_f64() -> bool;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn to_f64_val(self) -> f64 {
        self as f64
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
    fn to_f64_val(self) -> f64 {
        self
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

fn det_val(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

fn make_rhs<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    n: usize,
    seed_base: u64,
) -> DeviceVec<R, F> {
    let h: Vec<F> = (0..n)
        .map(|i| F::from_f64_lossy(det_val(seed_base + i as u64)))
        .collect();
    DeviceVec::from_slice(client, &h)
}

fn rel_residual<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    x: &DeviceVec<R, F>,
    b: &DeviceVec<R, F>,
) -> f64 {
    let n = a.nrows();
    let mut r = DeviceVec::<R, F>::zeros(client, n);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        a,
        x,
        F::from_f64_lossy(0.0),
        &mut r,
    )
    .unwrap();
    axpy(client, F::from_f64_lossy(-1.0), b, &mut r).unwrap();
    let rn = nrm2(client, &r).unwrap().to_f64_val();
    let bn = nrm2(client, b).unwrap().to_f64_val().max(1.0e-30);
    rn / bn
}

fn build_poisson_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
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
            vals.push(F::from_f64_lossy(4.0));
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
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_poisson_3d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let g2 = g * g;
    let n = g2 * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i32);
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let u = z * g2 + y * g + x;
                if z > 0 {
                    ci.push((u - g2) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y > 0 {
                    ci.push((u - g) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if x > 0 {
                    ci.push((u - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                ci.push(u as i32);
                vals.push(F::from_f64_lossy(6.0));
                if x + 1 < g {
                    ci.push((u + 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y + 1 < g {
                    ci.push((u + g) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if z + 1 < g {
                    ci.push((u + g2) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_conv_diff_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
    cx: f64,
    cy: f64,
) -> CsrMatrix<R, F> {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    let w = -1.0 - cx.max(0.0);
    let e = -1.0 - (-cx).max(0.0);
    let s = -1.0 - cy.max(0.0);
    let no = -1.0 - (-cy).max(0.0);
    let d = 4.0 + cx.abs() + cy.abs();
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(F::from_f64_lossy(s));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(w));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(d));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(e));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(no));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_conv_diff_3d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
    cx: f64,
    cy: f64,
    cz: f64,
) -> CsrMatrix<R, F> {
    let g2 = g * g;
    let n = g2 * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i32);
    let w = -1.0 - cx.max(0.0);
    let e = -1.0 - (-cx).max(0.0);
    let s = -1.0 - cy.max(0.0);
    let no = -1.0 - (-cy).max(0.0);
    let b = -1.0 - cz.max(0.0);
    let t = -1.0 - (-cz).max(0.0);
    let d = 6.0 + cx.abs() + cy.abs() + cz.abs();
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let u = z * g2 + y * g + x;
                if z > 0 {
                    ci.push((u - g2) as i32);
                    vals.push(F::from_f64_lossy(b));
                }
                if y > 0 {
                    ci.push((u - g) as i32);
                    vals.push(F::from_f64_lossy(s));
                }
                if x > 0 {
                    ci.push((u - 1) as i32);
                    vals.push(F::from_f64_lossy(w));
                }
                ci.push(u as i32);
                vals.push(F::from_f64_lossy(d));
                if x + 1 < g {
                    ci.push((u + 1) as i32);
                    vals.push(F::from_f64_lossy(e));
                }
                if y + 1 < g {
                    ci.push((u + g) as i32);
                    vals.push(F::from_f64_lossy(no));
                }
                if z + 1 < g {
                    ci.push((u + g2) as i32);
                    vals.push(F::from_f64_lossy(t));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_zero_diag_ill_scaled_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let n = g * g;
    let w = -2.0;
    let e = -1.0;
    let s = -1.5;
    let no = -1.0;
    let d = 5.5;
    let mut base_rp = Vec::with_capacity(n + 1);
    let mut base_ci = Vec::with_capacity(5 * n);
    let mut base_vals = Vec::with_capacity(5 * n);
    base_rp.push(0usize);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                base_ci.push(u - g);
                base_vals.push(s);
            }
            if x > 0 {
                base_ci.push(u - 1);
                base_vals.push(w);
            }
            base_ci.push(u);
            base_vals.push(d);
            if x + 1 < g {
                base_ci.push(u + 1);
                base_vals.push(e);
            }
            if y + 1 < g {
                base_ci.push(u + g);
                base_vals.push(no);
            }
            base_rp.push(base_ci.len());
        }
    }

    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(base_ci.len());
    let mut vals = Vec::with_capacity(base_vals.len());
    rp.push(0i32);
    for r in 0..n {
        let src_r = (r + 17) % n;
        let rs = 10.0_f64.powf(-3.0 + 6.0 * (r as f64) / ((n - 1) as f64));
        for p in base_rp[src_r]..base_rp[src_r + 1] {
            let c = base_ci[p];
            if c == r {
                continue;
            }
            let cs = 10.0_f64.powf(2.0 - 4.0 * (c as f64) / ((n - 1) as f64));
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(base_vals[p] * rs * cs));
        }
        rp.push(ci.len() as i32);
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_ill_scaled_kkt_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let n_u = g * g;
    let gp = g / 2;
    let n_p = gp * gp;
    let n = n_u + n_p;
    let su: Vec<f64> = (0..n_u)
        .map(|i| 10.0_f64.powf(-2.0 + 4.0 * (i as f64) / ((n_u - 1) as f64)))
        .collect();
    let sp: Vec<f64> = (0..n_p)
        .map(|j| 10.0_f64.powf(-1.5 + 3.0 * (j as f64) / ((n_p - 1) as f64)))
        .collect();
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                rows[u].push((u - g, -su[u] * su[u - g]));
            }
            if x > 0 {
                rows[u].push((u - 1, -su[u] * su[u - 1]));
            }
            rows[u].push((u, 4.5 * su[u] * su[u]));
            if x + 1 < g {
                rows[u].push((u + 1, -su[u] * su[u + 1]));
            }
            if y + 1 < g {
                rows[u].push((u + g, -su[u] * su[u + g]));
            }
        }
    }
    for py in 0..gp {
        for px in 0..gp {
            let p = py * gp + px;
            let pr = n_u + p;
            let coords = [
                (2 * px, 2 * py),
                (2 * px + 1, 2 * py),
                (2 * px, 2 * py + 1),
                (2 * px + 1, 2 * py + 1),
            ];
            let signs = [1.0, -1.0, 0.5, -0.5];
            for k in 0..4 {
                let u = coords[k].1 * g + coords[k].0;
                let val = signs[k] * su[u] * sp[p];
                rows[u].push((pr, val));
                rows[pr].push((u, val));
            }
            rows[pr].push((pr, -1.0e-6 * sp[p] * sp[p]));
        }
    }
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);
    for row in &mut rows {
        row.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in row.iter() {
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(v));
        }
        rp.push(ci.len() as i32);
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn bench_spd_suite<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    label: &str,
    a: &CsrMatrix<R, F>,
) {
    let n = a.nrows();
    let b = make_rhs::<R, F>(client, n, 1001);
    let rtol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    let iter_cfg = IterativeConfig {
        max_iters: 1000,
        rtol,
        atol: 0.0,
        ..Default::default()
    };
    let mut z = DeviceVec::<R, F>::zeros(client, n);
    let mut x;

    macro_rules! measure_spd {
        ($name:expr, $build:expr, $refac:expr) => {{
            // Warmup + setup timing
            let mut pre = ($build)();
            sync_device(client);
            let mut setup_s = Vec::new();
            for _ in 0..3 {
                let t0 = Instant::now();
                pre = ($build)();
                sync_device(client);
                setup_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            // Refactorize timing (optional)
            let refac_val: Option<f64> = ($refac)(&mut pre);
            // Apply timing
            pre.apply(client, &b, &mut z).unwrap();
            sync_device(client);
            let mut apply_s = Vec::new();
            for _ in 0..10 {
                let t0 = Instant::now();
                pre.apply(client, &b, &mut z).unwrap();
                sync_device(client);
                apply_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            // PCG solve timing
            x = DeviceVec::<R, F>::zeros(client, n);
            let mut rep = pcg_solve(client, a, &pre, &b, &mut x, &iter_cfg).unwrap();
            sync_device(client);
            let mut solve_s = Vec::new();
            for _ in 0..3 {
                x = DeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                rep = pcg_solve(client, a, &pre, &b, &mut x, &iter_cfg).unwrap();
                sync_device(client);
                solve_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let rel = rel_residual(client, a, &x, &b);
            let refac_str = match refac_val {
                Some(ms) => format!("{ms:.3} ms"),
                None => "  n/a   ".to_string(),
            };
            println!(
                "[SPD {label} {}] {:<22}: setup={:>7.3} ms | refac={:>9} | apply={:>6.3} ms | PCG={:>7.3} ms ({:>3} it, res={:.2e}, conv={})",
                F::NAME,
                $name,
                median_ms(setup_s),
                refac_str,
                median_ms(apply_s),
                median_ms(solve_s),
                rep.iterations,
                rel,
                rep.converged
            );
        }};
    }

    // 1. Exact IC(0)
    measure_spd!(
        "Ic0 (exact)",
        || Ic0Preconditioner::from_csr(client, a).unwrap(),
        |pre: &mut Ic0Preconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 2. ParIC(0) Natural + ExactSpTrsv
    let par_nat_cfg = ParIluConfig {
        sweeps: 5,
        apply_mode: ParIluApplyMode::ExactSpTrsv,
        diag_shift: 0.0,
        ordering: Ordering::Natural,
    };
    measure_spd!(
        "ParIc0 (nat, sptrsv)",
        || ParIc0Preconditioner::from_csr_with_config(client, a, &par_nat_cfg).unwrap(),
        |pre: &mut ParIc0Preconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 3. ParIC(0) Natural + JacobiIter(4) (100% SpMV apply)
    let par_jac_cfg = ParIluConfig {
        sweeps: 5,
        apply_mode: ParIluApplyMode::JacobiIter { sweeps: 4 },
        diag_shift: 0.0,
        ordering: Ordering::Natural,
    };
    measure_spd!(
        "ParIc0 (nat, jac4)",
        || ParIc0Preconditioner::from_csr_with_config(client, a, &par_jac_cfg).unwrap(),
        |pre: &mut ParIc0Preconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 4. ParIC(0) Multicolor + ExactSpTrsv (2-color / few-color SpTRSV!)
    let (mc_perm, _) = multicolor_order(client, a).unwrap();
    let par_mc_cfg = ParIluConfig {
        sweeps: 5,
        apply_mode: ParIluApplyMode::ExactSpTrsv,
        diag_shift: 0.0,
        ordering: Ordering::Custom(mc_perm),
    };
    measure_spd!(
        "ParIc0 (MC, sptrsv)",
        || ParIc0Preconditioner::from_csr_with_config(client, a, &par_mc_cfg).unwrap(),
        |pre: &mut ParIc0Preconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 5. IC(1) Exact Wavefront & IC(1) ParIC Async
    let ic1_ex_cfg = IckConfig {
        fill_level: 1,
        ordering: Ordering::Natural,
        diag_shift: 0.0,
        use_par_factor: false,
        par_sweeps: 5,
    };
    measure_spd!(
        "IC(1) (exact)",
        || IckPreconditioner::from_csr_with_config(client, a, &ic1_ex_cfg).unwrap(),
        |pre: &mut IckPreconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );
    let ic1_par_cfg = IckConfig {
        fill_level: 1,
        ordering: Ordering::Natural,
        diag_shift: 0.0,
        use_par_factor: true,
        par_sweeps: 5,
    };
    measure_spd!(
        "IC(1) (ParIC async)",
        || IckPreconditioner::from_csr_with_config(client, a, &ic1_par_cfg).unwrap(),
        |pre: &mut IckPreconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 6. SPAI (SparsityOfA) & SPAI (PowerOfA(2))
    let spai1_cfg = SpaiConfig {
        pattern: SpaiPattern::SparsityOfA,
        regularization: 1.0e-12,
    };
    measure_spd!(
        "SPAI (A)",
        || SpaiPreconditioner::from_csr_with_config(client, a, &spai1_cfg).unwrap(),
        |pre: &mut SpaiPreconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );
    let spai2_cfg = SpaiConfig {
        pattern: SpaiPattern::PowerOfA(2),
        regularization: 1.0e-12,
    };
    measure_spd!(
        "SPAI (A^2)",
        || SpaiPreconditioner::from_csr_with_config(client, a, &spai2_cfg).unwrap(),
        |pre: &mut SpaiPreconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 7. Stabilized SPD SAINV
    let sainv_cfg = AinvConfig {
        drop_tol: 0.05,
        max_nnz_per_col: 24,
        symmetric: true,
        ordering: Ordering::Natural,
    };
    measure_spd!(
        "SAINV (tau=0.05)",
        || AinvPreconditioner::from_csr_with_config(client, a, &sainv_cfg).unwrap(),
        |_pre: &mut AinvPreconditioner<R, F>| None
    );
}

fn bench_ns_suite<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    label: &str,
    a: &CsrMatrix<R, F>,
) {
    let n = a.nrows();
    let b = make_rhs::<R, F>(client, n, 2002);
    let rtol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    let gmres_cfg = GmresConfig {
        restart: 30,
        max_iters: 1000,
        rtol,
        atol: 0.0,
        ..Default::default()
    };
    let mut z = DeviceVec::<R, F>::zeros(client, n);
    let mut x;

    macro_rules! measure_ns {
        ($name:expr, $build:expr, $refac:expr) => {{
            let mut pre = ($build)();
            sync_device(client);
            let mut setup_s = Vec::new();
            for _ in 0..3 {
                let t0 = Instant::now();
                pre = ($build)();
                sync_device(client);
                setup_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let refac_val: Option<f64> = ($refac)(&mut pre);
            pre.apply(client, &b, &mut z).unwrap();
            sync_device(client);
            let mut apply_s = Vec::new();
            for _ in 0..10 {
                let t0 = Instant::now();
                pre.apply(client, &b, &mut z).unwrap();
                sync_device(client);
                apply_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            x = DeviceVec::<R, F>::zeros(client, n);
            let mut rep = gmres_solve(client, a, &pre, &b, &mut x, &gmres_cfg).unwrap();
            sync_device(client);
            let mut solve_s = Vec::new();
            for _ in 0..3 {
                x = DeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                rep = gmres_solve(client, a, &pre, &b, &mut x, &gmres_cfg).unwrap();
                sync_device(client);
                solve_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let rel = rel_residual(client, a, &x, &b);
            let refac_str = match refac_val {
                Some(ms) => format!("{ms:.3} ms"),
                None => "  n/a   ".to_string(),
            };
            println!(
                "[NS  {label} {}] {:<22}: setup={:>7.3} ms | refac={:>9} | apply={:>6.3} ms | GMRES={:>7.3} ms ({:>3} it, res={:.2e}, conv={})",
                F::NAME,
                $name,
                median_ms(setup_s),
                refac_str,
                median_ms(apply_s),
                median_ms(solve_s),
                rep.iterations,
                rel,
                rep.converged
            );
        }};
    }

    // 1. Exact ILU(0)
    measure_ns!(
        "Ilu0 (exact)",
        || Ilu0Preconditioner::from_csr(client, a).unwrap(),
        |pre: &mut Ilu0Preconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 2. ParILU(0) Natural & Multicolor
    let par_nat_cfg = ParIluConfig {
        sweeps: 5,
        apply_mode: ParIluApplyMode::ExactSpTrsv,
        diag_shift: 0.0,
        ordering: Ordering::Natural,
    };
    measure_ns!(
        "ParIlu0 (nat, sptrsv)",
        || ParIlu0Preconditioner::from_csr_with_config(client, a, &par_nat_cfg).unwrap(),
        |pre: &mut ParIlu0Preconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );
    let (mc_perm, _) = multicolor_order(client, a).unwrap();
    let par_mc_cfg = ParIluConfig {
        sweeps: 5,
        apply_mode: ParIluApplyMode::ExactSpTrsv,
        diag_shift: 0.0,
        ordering: Ordering::Custom(mc_perm),
    };
    measure_ns!(
        "ParIlu0 (MC, sptrsv)",
        || ParIlu0Preconditioner::from_csr_with_config(client, a, &par_mc_cfg).unwrap(),
        |pre: &mut ParIlu0Preconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 3. ILU(1) Exact & ParILU Async
    let ilu1_ex_cfg = IlukConfig {
        fill_level: 1,
        ordering: Ordering::Natural,
        diag_shift: 0.0,
        use_par_factor: false,
        par_sweeps: 5,
    };
    measure_ns!(
        "ILU(1) (exact)",
        || IlukPreconditioner::from_csr_with_config(client, a, &ilu1_ex_cfg).unwrap(),
        |pre: &mut IlukPreconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );
    let ilu1_par_cfg = IlukConfig {
        fill_level: 1,
        ordering: Ordering::Natural,
        diag_shift: 0.0,
        use_par_factor: true,
        par_sweeps: 5,
    };
    measure_ns!(
        "ILU(1) (ParILU async)",
        || IlukPreconditioner::from_csr_with_config(client, a, &ilu1_par_cfg).unwrap(),
        |pre: &mut IlukPreconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 4. ILUT(p=15, tau=1e-3, Natural)
    let ilut_cfg = IlutConfig {
        max_fill_per_row: 15,
        drop_tol: 1.0e-3,
        pivot_tol: 1.0e-12,
        ordering: Ordering::Natural,
        equilibration: EquilibrationMethod::None,
    };
    measure_ns!(
        "ILUT (p=15, t=1e-3)",
        || IlutPreconditioner::from_csr_with_config(client, a, &ilut_cfg).unwrap(),
        |_pre: &mut IlutPreconditioner<R, F>| None
    );

    // 5. SPAI (SparsityOfA)
    let spai_cfg = SpaiConfig {
        pattern: SpaiPattern::SparsityOfA,
        regularization: 1.0e-12,
    };
    measure_ns!(
        "SPAI (A)",
        || SpaiPreconditioner::from_csr_with_config(client, a, &spai_cfg).unwrap(),
        |pre: &mut SpaiPreconditioner<R, F>| {
            let mut s = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                pre.refactorize(client, a).unwrap();
                sync_device(client);
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Some(median_ms(s))
        }
    );

    // 6. Nonsymmetric AINV
    let ainv_cfg = AinvConfig {
        drop_tol: 0.05,
        max_nnz_per_col: 24,
        symmetric: false,
        ordering: Ordering::Natural,
    };
    measure_ns!(
        "AINV (tau=0.05)",
        || AinvPreconditioner::from_csr_with_config(client, a, &ainv_cfg).unwrap(),
        |_pre: &mut AinvPreconditioner<R, F>| None
    );
}

fn bench_direct_and_equilibration<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    // 3a. Zero-diagonal ill-scaled 2D 128^2 (n = 16,384) -> SparseLu + Mc64Ruiz
    let a_zd = build_zero_diag_ill_scaled_2d::<R, F>(client, 128);
    let n_zd = a_zd.nrows();
    let x_true_zd = make_rhs::<R, F>(client, n_zd, 3003);
    let mut b_zd = DeviceVec::<R, F>::zeros(client, n_zd);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a_zd,
        &x_true_zd,
        F::from_f64_lossy(0.0),
        &mut b_zd,
    )
    .unwrap();
    let mut x_zd = DeviceVec::<R, F>::zeros(client, n_zd);
    let lu_cfg = SparseLuConfig {
        ordering: Ordering::Amd,
        equilibration: EquilibrationMethod::Mc64Ruiz,
        ..Default::default()
    };
    // Warmup
    {
        let mut lu = SparseLu::analyze_csr_with_config(client, &a_zd, &lu_cfg).unwrap();
        lu.factorize(client, &a_zd).unwrap();
        lu.solve(client, &b_zd, &mut x_zd).unwrap();
        sync_device(client);
    }
    let mut ana_s = Vec::new();
    let mut fac_s = Vec::new();
    let mut slv_s = Vec::new();
    for _ in 0..3 {
        let t0 = Instant::now();
        let mut lu = SparseLu::analyze_csr_with_config(client, &a_zd, &lu_cfg).unwrap();
        sync_device(client);
        let t1 = Instant::now();
        lu.factorize(client, &a_zd).unwrap();
        sync_device(client);
        let t2 = Instant::now();
        lu.solve(client, &b_zd, &mut x_zd).unwrap();
        sync_device(client);
        let t3 = Instant::now();
        ana_s.push((t1 - t0).as_secs_f64() * 1e3);
        fac_s.push((t2 - t1).as_secs_f64() * 1e3);
        slv_s.push((t3 - t2).as_secs_f64() * 1e3);
    }
    let rel_zd = rel_residual(client, &a_zd, &x_zd, &b_zd);
    let am = median_ms(ana_s);
    let fm = median_ms(fac_s);
    let sm = median_ms(slv_s);
    println!(
        "[DIR ZeroDiag-128^2 {}] SparseLu(Mc64Ruiz)    : analyze={:>7.3} ms | factor={:>7.3} ms | solve={:>6.3} ms | total={:>7.3} ms (res={:.2e})",
        F::NAME,
        am,
        fm,
        sm,
        am + fm + sm,
        rel_zd
    );

    // 3b. Ill-scaled symmetric-indefinite KKT 96^2 (n = 11,520) -> SparseLdlt + RuizInf
    let a_kkt = build_ill_scaled_kkt_2d::<R, F>(client, 96);
    let n_kkt = a_kkt.nrows();
    let x_true_k = make_rhs::<R, F>(client, n_kkt, 3003);
    let mut b_kkt = DeviceVec::<R, F>::zeros(client, n_kkt);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a_kkt,
        &x_true_k,
        F::from_f64_lossy(0.0),
        &mut b_kkt,
    )
    .unwrap();
    let mut x_kkt = DeviceVec::<R, F>::zeros(client, n_kkt);
    for (lbl, eq_m) in [
        ("SparseLdlt(None)     ", EquilibrationMethod::None),
        ("SparseLdlt(RuizInf)  ", EquilibrationMethod::RuizInf),
    ] {
        let ldlt_cfg = LdltConfig {
            equilibration: eq_m,
            ..Default::default()
        };
        let mut ldlt = SparseLdlt::analyze_csr_with_config(
            client,
            &a_kkt,
            Ordering::Amd,
            ldlt_cfg,
        )
        .unwrap();
        ldlt.factorize(client, &a_kkt).unwrap();
        ldlt.solve(client, &b_kkt, &mut x_kkt).unwrap();
        sync_device(client);
        let mut a_s = Vec::new();
        let mut f_s = Vec::new();
        let mut s_s = Vec::new();
        let mut inertia_str = String::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            let mut l2 = SparseLdlt::analyze_csr_with_config(
                client,
                &a_kkt,
                Ordering::Amd,
                ldlt_cfg,
            )
            .unwrap();
            sync_device(client);
            let t1 = Instant::now();
            l2.factorize(client, &a_kkt).unwrap();
            sync_device(client);
            let t2 = Instant::now();
            l2.solve(client, &b_kkt, &mut x_kkt).unwrap();
            sync_device(client);
            let t3 = Instant::now();
            a_s.push((t1 - t0).as_secs_f64() * 1e3);
            f_s.push((t2 - t1).as_secs_f64() * 1e3);
            s_s.push((t3 - t2).as_secs_f64() * 1e3);
            let inrt = l2.inertia();
            inertia_str = format!("+{}/-{}/0:{}", inrt.positive, inrt.negative, inrt.zero);
        }
        let rel_k = rel_residual(client, &a_kkt, &x_kkt, &b_kkt);
        let am = median_ms(a_s);
        let fm = median_ms(f_s);
        let sm = median_ms(s_s);
        println!(
            "[DIR KKT-96^2       {}] {lbl} : analyze={:>7.3} ms | factor={:>7.3} ms | solve={:>6.3} ms | total={:>7.3} ms (res={:.2e}, inertia={inertia_str})",
            F::NAME,
            am,
            fm,
            sm,
            am + fm + sm,
            rel_k
        );
    }

    // 3c. Standalone GPU RuizInf equilibration on 2D 512^2 (n = 262,144, nnz = 1.31M)
    let g_eq = 512;
    let a512_base = build_poisson_2d::<R, F>(client, g_eq);
    let n512 = a512_base.nrows();
    let (rp512, ci512, mut vals512) = a512_base.to_host(client).unwrap();
    for r in 0..n512 {
        let rs = 10.0_f64.powf(-3.0 + 6.0 * (r as f64) / ((n512 - 1) as f64));
        for p in (rp512[r] as usize)..(rp512[r + 1] as usize) {
            let c = ci512[p] as usize;
            let cs = 10.0_f64.powf(2.0 - 4.0 * (c as f64) / ((n512 - 1) as f64));
            vals512[p] = F::from_f64_lossy(vals512[p].to_f64_val() * rs * cs);
        }
    }
    let a512 = CsrMatrix::from_host(client, n512, n512, &rp512, &ci512, &vals512).unwrap();
    let eq_cfg = EquilibrationConfig {
        method: EquilibrationMethod::RuizInf,
        max_iters: 20,
        tol: 1.0e-3,
        symmetric: false,
    };
    let eq_w = equilibrate_csr(client, &a512, &eq_cfg).unwrap();
    let _ = eq_w.scale_csr(client, &a512).unwrap();
    sync_device(client);
    let mut eq_s = Vec::new();
    let mut iters_done = 0usize;
    let mut max_imb = 0.0_f64;
    for _ in 0..5 {
        let t0 = Instant::now();
        let eq = equilibrate_csr(client, &a512, &eq_cfg).unwrap();
        let _scaled = eq.scale_csr(client, &a512).unwrap();
        sync_device(client);
        eq_s.push(t0.elapsed().as_secs_f64() * 1e3);
        iters_done = eq.iterations;
        max_imb = eq.max_row_imbalance.max(eq.max_col_imbalance);
    }
    println!(
        "[EQ  2D-512^2 (262K) {}] GPU RuizInf+scale     : {:.3} ms ({} iters, final imbalance={:.4})",
        F::NAME,
        median_ms(eq_s),
        iters_done,
        max_imb
    );
}

fn bench_rcm_and_permute<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    label: &str,
    a: &CsrMatrix<R, F>,
) {
    let n = a.nrows();
    // Deterministically scramble the mesh to simulate an unstructured FEM numbering.
    let mut scramble: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (splitmix64(9000 + i as u64) as usize) % (i + 1);
        scramble.swap(i, j);
    }
    let a_scr = csr_permute_symmetric(client, a, &scramble).unwrap();
    let (srp, sci) = a_scr.pattern_to_host(client).unwrap();
    let (bw_before, prof_before) = csr_bandwidth_and_profile(n, &srp, &sci, None);

    // Warmup
    let rcm_perm = rcm_order_csr(n, &srp, &sci).unwrap();
    let a_rcm = csr_permute_symmetric(client, &a_scr, &rcm_perm).unwrap();
    sync_device(client);

    let mut rcm_s = Vec::new();
    let mut perm_s = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        let p = rcm_order_csr(n, &srp, &sci).unwrap();
        let t1 = Instant::now();
        let _ap = csr_permute_symmetric(client, &a_scr, &p).unwrap();
        sync_device(client);
        let t2 = Instant::now();
        rcm_s.push((t1 - t0).as_secs_f64() * 1e3);
        perm_s.push((t2 - t1).as_secs_f64() * 1e3);
    }
    let (rrp, rci) = a_rcm.pattern_to_host(client).unwrap();
    let (bw_after, prof_after) = csr_bandwidth_and_profile(n, &rrp, &rci, None);
    println!(
        "[RCM {label} {}] rcm_order={:>6.3} ms | gpu_perm={:>5.3} ms | bw: {} -> {} ({:.1}x) | profile: {:.1}x",
        F::NAME,
        median_ms(rcm_s),
        median_ms(perm_s),
        bw_before,
        bw_after,
        (bw_before as f64) / (bw_after.max(1) as f64),
        (prof_before as f64) / (prof_after.max(1) as f64)
    );
}

fn run_backend<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend_name: &str) {
    println!("\n======================================================================");
    println!("  Tier 10 Benchmark — {backend_name} ({})", F::NAME);
    println!("======================================================================");

    println!("\n--- 1. SPD Preconditioners + PCG ---");
    let p2d = build_poisson_2d::<R, F>(client, 256);
    bench_spd_suite(client, "2D-256^2", &p2d);
    let p3d = build_poisson_3d::<R, F>(client, 48);
    bench_spd_suite(client, "3D-48^3 ", &p3d);

    println!("\n--- 2. Nonsymmetric Preconditioners + GMRES(30) ---");
    let c2d = build_conv_diff_2d::<R, F>(client, 256, 1.5, 0.8);
    bench_ns_suite(client, "2D-256^2", &c2d);
    let c3d = build_conv_diff_3d::<R, F>(client, 40, 1.2, 0.7, 0.5);
    bench_ns_suite(client, "3D-40^3 ", &c3d);

    println!("\n--- 3. MC64 Matching & GPU Equilibration (Hard Direct Solves + Standalone) ---");
    bench_direct_and_equilibration::<R, F>(client);

    println!("\n--- 4. RCM Bandwidth Reduction & GPU Symmetric CSR Permutation ---");
    bench_rcm_and_permute(client, "2D-256^2", &p2d);
    bench_rcm_and_permute(client, "3D-48^3 ", &p3d);
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
        run_backend::<cubecl::cuda::CudaRuntime, f64>(&client, "CUDA");
        run_backend::<cubecl::cuda::CudaRuntime, f32>(&client, "CUDA");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let client = cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::DefaultDevice);
        run_backend::<cubecl::wgpu::WgpuRuntime, f64>(&client, "WGPU-SPIRV");
        run_backend::<cubecl::wgpu::WgpuRuntime, f32>(&client, "WGPU-SPIRV");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let client = cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::DefaultDevice);
        run_backend::<cubecl::wgpu::WgpuRuntime, f32>(&client, "WGPU-WGSL");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!("Enable --features cuda, --features wgpu-spirv, or --features wgpu to run tier10 benchmarks.");
    }
}
