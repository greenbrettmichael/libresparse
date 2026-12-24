//! Tier 7 scaled GPU benchmark suite for `libresparse` matching
//! `benches/tier7_cuda_baseline.cpp` on identical workloads:
//! 1. Variable-Block Sparse (`VBSR`) SpMV (`NoTrans` & `Trans`) and GPU Block Schur Complement
//!    Elimination (`BlockSchurEliminator`: `DENSE_SCHUR`, `SPARSE_SCHUR`, `ITERATIVE_SCHUR`)
//!    on scaled BAL-style problems (`BA-320x16K` and `BA-800x40K`)
//! 2. Least-Squares & Flexible Krylov Solvers (`LsqrSolver`, `LsmrSolver` on `200K×80K`,
//!    `FgmresSolver`, `IdrsSolver`, `FcgSolver` on `400²` = `160K` unknowns)
//! 3. Rank-Revealing Dense Least Squares (`geqp3` up to `4096×2048`, `gelsd` up to `2048×1024`)
//! 4. Mixed-Precision Iterative Refinement (`DenseLu` IR & GMRES-IR at `n = 2048, 4096, 8192`;
//!    `SparseLdlt` & `SparseLu` IR on 2D `256²` and 3D `24³`) on `f64`-capable backends
//!
//! Run with:
//! - `cargo bench --bench tier7 --features cuda`
//! - `cargo bench --bench tier7 --features wgpu-spirv`
//! - `cargo bench --bench tier7 --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    BlockSchurEliminator, CsrMatrix, CsrTransposePair, DenseMatrix, DeviceVec, FcgConfig,
    FcgSolver, FgmresSolver, GmresConfig, IdentityPreconditioner, IdrsConfig, IdrsSolver,
    Ilu0Preconditioner, IterativeConfig, JacobiPreconditioner, LsmrSolver, LsqrSolver, Ordering,
    SparseCholesky, Transpose, VbsrMatrix, gelsd, geqp3, pcg_solve, potrf, potrs_vec, vbsr_spmv,
    vbsr_spmv_op,
};
#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
use libresparse::{
    DenseLu, LdltConfig, RefinementConfig, SparseLdlt, SparseLu, SparseLuConfig, cast_dense,
    mixed_precision_dense_lu_solve, mixed_precision_gmres_ir_refine,
    mixed_precision_sparse_ldlt_solve, mixed_precision_sparse_lu_solve,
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

fn build_poisson_2d<F: BenchFloat>(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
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
    (n, rp, ci, vals)
}

fn build_convdiff_2d<F: BenchFloat>(
    g: usize,
    bx: f64,
    by: f64,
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
                vals.push(F::from_f64_lossy(-1.0 - by));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 - bx));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(4.2 + bx.abs() + by.abs()));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0 + bx));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(-1.0 + by));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn build_convdiff_3d<F: BenchFloat>(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = g * g * g;
    let idx = |x: usize, y: usize, z: usize| x + g * (y + g * z);
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i32);
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                if z > 0 {
                    ci.push(idx(x, y, z - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.2));
                }
                if y > 0 {
                    ci.push(idx(x, y - 1, z) as i32);
                    vals.push(F::from_f64_lossy(-1.1));
                }
                if x > 0 {
                    ci.push(idx(x - 1, y, z) as i32);
                    vals.push(F::from_f64_lossy(-1.3));
                }
                ci.push(idx(x, y, z) as i32);
                vals.push(F::from_f64_lossy(7.2));
                if x + 1 < g {
                    ci.push(idx(x + 1, y, z) as i32);
                    vals.push(F::from_f64_lossy(-0.7));
                }
                if y + 1 < g {
                    ci.push(idx(x, y + 1, z) as i32);
                    vals.push(F::from_f64_lossy(-0.9));
                }
                if z + 1 < g {
                    ci.push(idx(x, y, z + 1) as i32);
                    vals.push(F::from_f64_lossy(-0.8));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn build_indefinite_2d<F: BenchFloat>(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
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
                vals.push(F::from_f64_lossy(-0.6));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-0.6));
            }
            let sign = if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(sign * 3.5));
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(F::from_f64_lossy(-0.6));
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(F::from_f64_lossy(-0.6));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn build_indefinite_3d<F: BenchFloat>(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = g * g * g;
    let idx = |x: usize, y: usize, z: usize| x + g * (y + g * z);
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i32);
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                if z > 0 {
                    ci.push(idx(x, y, z - 1) as i32);
                    vals.push(F::from_f64_lossy(-0.5));
                }
                if y > 0 {
                    ci.push(idx(x, y - 1, z) as i32);
                    vals.push(F::from_f64_lossy(-0.5));
                }
                if x > 0 {
                    ci.push(idx(x - 1, y, z) as i32);
                    vals.push(F::from_f64_lossy(-0.5));
                }
                let sign = if (x + y + z) % 2 == 0 { 1.0 } else { -1.0 };
                ci.push(idx(x, y, z) as i32);
                vals.push(F::from_f64_lossy(sign * 4.5));
                if x + 1 < g {
                    ci.push(idx(x + 1, y, z) as i32);
                    vals.push(F::from_f64_lossy(-0.5));
                }
                if y + 1 < g {
                    ci.push(idx(x, y + 1, z) as i32);
                    vals.push(F::from_f64_lossy(-0.5));
                }
                if z + 1 < g {
                    ci.push(idx(x, y, z + 1) as i32);
                    vals.push(F::from_f64_lossy(-0.5));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

fn build_rect_jacobian<F: BenchFloat>(
    m: usize,
    n: usize,
    nnz_per_row: usize,
) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut rp = Vec::with_capacity(m + 1);
    let mut ci = Vec::with_capacity(m * nnz_per_row);
    let mut vals = Vec::with_capacity(m * nnz_per_row);
    rp.push(0i32);
    for r in 0..m {
        let mut cols = Vec::with_capacity(nnz_per_row);
        cols.push(r % n);
        for k in 1..nnz_per_row {
            let c = (splitmix64((r as u64) * 31 + (k as u64) * 131 + 17) as usize) % n;
            cols.push(c);
        }
        cols.sort_unstable();
        cols.dedup();
        for (idx, &c) in cols.iter().enumerate() {
            ci.push(c as i32);
            let v = if c == r % n {
                3.5 + 0.25 * det_val(r as u64 + 1)
            } else {
                0.35 * det_val((r as u64) * 17 + idx as u64 + 5)
            };
            vals.push(F::from_f64_lossy(v));
        }
        rp.push(ci.len() as i32);
    }
    (rp, ci, vals)
}

struct BaProblem<F> {
    cam_sizes: Vec<usize>,
    pt_sizes: Vec<usize>,
    e_rp: Vec<i32>,
    e_ci: Vec<i32>,
    e_vals: Vec<F>,
    b_dense_col: Option<Vec<F>>,
    b_rp: Vec<i32>,
    b_ci: Vec<i32>,
    b_csr_vals: Vec<F>,
    c_flat: Vec<F>,
}

fn build_ba_problem<F: BenchFloat>(
    num_cams: usize,
    num_pts: usize,
    obs_per_pt: usize,
    with_dense_b: bool,
) -> BaProblem<F> {
    let cam_sizes: Vec<usize> = (0..num_cams)
        .map(|i| if i % 2 == 0 { 6 } else { 9 })
        .collect();
    let pt_sizes = vec![3usize; num_pts];
    let n_b: usize = cam_sizes.iter().sum();

    let mut cam_obs: Vec<Vec<usize>> = vec![Vec::new(); num_cams];
    for p in 0..num_pts {
        let base_cam = (p * num_cams) / num_pts;
        for k in 0..obs_per_pt {
            let c = (base_cam + k) % num_cams;
            cam_obs[c].push(p);
        }
    }
    for obs in &mut cam_obs {
        obs.sort_unstable();
        obs.dedup();
    }

    let mut e_rp = Vec::with_capacity(num_cams + 1);
    let mut e_ci = Vec::new();
    let mut e_vals = Vec::new();
    e_rp.push(0i32);
    let mut seed = 1000u64;
    for (ci_cam, obs) in cam_obs.iter().enumerate() {
        let rs = cam_sizes[ci_cam];
        for &p in obs {
            e_ci.push(p as i32);
            let cs = pt_sizes[p];
            for _ in 0..(rs * cs) {
                seed += 1;
                e_vals.push(F::from_f64_lossy(0.15 * det_val(seed)));
            }
        }
        e_rp.push(e_ci.len() as i32);
    }

    let mut b_dense_col = if with_dense_b {
        Some(vec![F::new(0.0); n_b * n_b])
    } else {
        None
    };
    let mut b_rp = Vec::with_capacity(n_b + 1);
    let mut b_ci = Vec::new();
    let mut b_csr_vals = Vec::new();
    b_rp.push(0i32);
    let mut r0 = 0usize;
    for (ci_cam, &rs) in cam_sizes.iter().enumerate() {
        let mut blk = vec![0.0f64; rs * rs];
        for r in 0..rs {
            for c in 0..=r {
                let v = if r == c {
                    50.0 + 0.5 * (ci_cam % 5) as f64
                } else {
                    0.05 * det_val(seed + (r * rs + c) as u64)
                };
                blk[r * rs + c] = v;
                blk[c * rs + r] = v;
            }
        }
        for r in 0..rs {
            for c in 0..rs {
                let vf = F::from_f64_lossy(blk[r * rs + c]);
                if let Some(ref mut bd) = b_dense_col {
                    bd[(r0 + r) + (r0 + c) * n_b] = vf;
                }
                b_ci.push((r0 + c) as i32);
                b_csr_vals.push(vf);
            }
            b_rp.push(b_ci.len() as i32);
        }
        r0 += rs;
        seed += (rs * rs) as u64;
    }

    let mut c_flat = Vec::new();
    for (p, &cs) in pt_sizes.iter().enumerate() {
        let mut blk = vec![0.0f64; cs * cs];
        for r in 0..cs {
            for c in 0..=r {
                let v = if r == c {
                    12.0 + 0.2 * (p % 7) as f64
                } else {
                    0.1 * det_val(seed + (r * cs + c) as u64)
                };
                blk[r * cs + c] = v;
                blk[c * cs + r] = v;
            }
        }
        for &v in &blk {
            c_flat.push(F::from_f64_lossy(v));
        }
        seed += (cs * cs) as u64;
    }

    BaProblem {
        cam_sizes,
        pt_sizes,
        e_rp,
        e_ci,
        e_vals,
        b_dense_col,
        b_rp,
        b_ci,
        b_csr_vals,
        c_flat,
    }
}

fn make_dense_mat<F: BenchFloat>(m: usize, n: usize, seed_off: u64) -> Vec<F> {
    let mut a = vec![F::new(0.0); m * n];
    for c in 0..n {
        for r in 0..m {
            let mut v = det_val(seed_off + (c * m + r) as u64);
            if r == c {
                v += 3.0;
            }
            a[c * m + r] = F::from_f64_lossy(v);
        }
    }
    a
}

fn run_tier7_benchmarks<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!("\n======================================================================");
    println!(" Tier 7 Scaled Benchmarks — {backend} ({})", F::NAME);
    println!("======================================================================");

    let elem_bytes = size_of::<F>() as f64;
    let tol = if F::is_f64() { 1e-10 } else { 1e-5 };

    // ------------------------------------------------------------------------
    // 1. VBSR SpMV & GPU Block Schur Complement Elimination (Scaled BAL)
    // ------------------------------------------------------------------------
    println!("\n[1] VBSR SpMV & BlockSchurEliminator (Scaled Bundle Adjustment)");
    for &(label, cams, pts, obs, do_dense) in &[
        ("BA-320x16K", 320usize, 16_000usize, 12usize, true),
        ("BA-800x40K", 800, 40_000, 12, false),
    ] {
        let ba = build_ba_problem::<F>(cams, pts, obs, do_dense);
        let e = VbsrMatrix::from_host(
            client,
            &ba.cam_sizes,
            &ba.pt_sizes,
            &ba.e_rp,
            &ba.e_ci,
            &ba.e_vals,
        )
        .expect("VbsrMatrix::from_host");
        let n_b = e.nrows();
        let n_c = e.ncols();
        let nnz = e.nnz_values();

        let x_c = DeviceVec::from_slice(client, &vec![F::new(1.0); n_c]);
        let x_b = DeviceVec::from_slice(client, &vec![F::new(1.0); n_b]);
        let mut y_b = DeviceVec::zeros(client, n_b);
        let mut y_c = DeviceVec::zeros(client, n_c);

        let one = F::new(1.0);
        let zero = F::new(0.0);
        vbsr_spmv(client, one, &e, &x_c, zero, &mut y_b).unwrap();
        vbsr_spmv_op(client, Transpose::Trans, one, &e, &x_b, zero, &mut y_c).unwrap();
        sync_device(client);

        let mut samples_nt = Vec::new();
        let mut samples_t = Vec::new();
        for _ in 0..9 {
            let t0 = Instant::now();
            vbsr_spmv(client, one, &e, &x_c, zero, &mut y_b).unwrap();
            sync_device(client);
            samples_nt.push(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            vbsr_spmv_op(client, Transpose::Trans, one, &e, &x_b, zero, &mut y_c).unwrap();
            sync_device(client);
            samples_t.push(t1.elapsed().as_secs_f64());
        }
        let t_nt = median_secs(samples_nt);
        let t_t = median_secs(samples_t);
        let bytes = (nnz as f64 + (n_b + n_c) as f64) * elem_bytes;
        println!(
            "  {label} vbsr_spmv ({n_b}x{n_c}, {nnz} nnz): NoTrans={:.3} ms ({:.1} GB/s) | Trans={:.3} ms ({:.1} GB/s)",
            t_nt * 1e3,
            bytes / t_nt / 1e9,
            t_t * 1e3,
            bytes / t_t / 1e9
        );

        let t0 = Instant::now();
        let mut elim = BlockSchurEliminator::analyze(client, &e).expect("analyze");
        sync_device(client);
        let t_analyze = t0.elapsed().as_secs_f64();

        let b_csr = CsrMatrix::from_host(client, n_b, n_b, &ba.b_rp, &ba.b_ci, &ba.b_csr_vals)
            .expect("b_csr");
        let c_dev = DeviceVec::from_slice(client, &ba.c_flat);
        let g_b = DeviceVec::from_slice(
            client,
            &(0..n_b)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 100)))
                .collect::<Vec<_>>(),
        );
        let g_c = DeviceVec::from_slice(
            client,
            &(0..n_c)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 5000)))
                .collect::<Vec<_>>(),
        );
        let mut rhs_s = DeviceVec::zeros(client, n_b);
        let csr_plan = elim
            .build_csr_plan(client, Some((&ba.b_rp, &ba.b_ci)))
            .expect("build_csr_plan");
        let mut s_csr = csr_plan
            .allocate_schur_csr::<F>(client)
            .expect("allocate_schur_csr");

        // Warmup factorize_c + rhs + csr
        elim.factorize_c(client, &c_dev, &e).unwrap();
        elim.eliminate_rhs(client, &e, &g_b, &g_c, &mut rhs_s)
            .unwrap();
        elim.eliminate_csr(client, &csr_plan, Some(&b_csr), &mut s_csr)
            .unwrap();
        sync_device(client);

        let mut s_fac = Vec::new();
        let mut s_sp = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            elim.factorize_c(client, &c_dev, &e).unwrap();
            elim.eliminate_rhs(client, &e, &g_b, &g_c, &mut rhs_s)
                .unwrap();
            sync_device(client);
            s_fac.push(t.elapsed().as_secs_f64());

            let t = Instant::now();
            elim.eliminate_csr(client, &csr_plan, Some(&b_csr), &mut s_csr)
                .unwrap();
            sync_device(client);
            s_sp.push(t.elapsed().as_secs_f64());
        }

        // Dense Schur (if enabled)
        let mut dense_str = String::from("n/a");
        if let Some(ref b_col) = ba.b_dense_col {
            let b_dense = DenseMatrix::from_col_major(client, n_b, n_b, b_col).unwrap();
            let mut s_dense = DenseMatrix::zeros(client, n_b, n_b);
            elim.eliminate_dense(client, Some(&b_dense), &mut s_dense)
                .unwrap();
            sync_device(client);
            let mut s_den = Vec::new();
            for _ in 0..5 {
                let t = Instant::now();
                elim.eliminate_dense(client, Some(&b_dense), &mut s_dense)
                    .unwrap();
                sync_device(client);
                s_den.push(t.elapsed().as_secs_f64());
            }
            {
                let mut sw = s_dense.clone_device(client);
                potrf(client, &mut sw).unwrap();
                let mut xw = rhs_s.clone_device(client);
                potrs_vec(client, &sw, &mut xw).unwrap();
                sync_device(client);
            }
            let mut s_sd = Vec::new();
            for _ in 0..3 {
                let mut sr = s_dense.clone_device(client);
                let mut xr = rhs_s.clone_device(client);
                let t = Instant::now();
                potrf(client, &mut sr).unwrap();
                potrs_vec(client, &sr, &mut xr).unwrap();
                sync_device(client);
                s_sd.push(t.elapsed().as_secs_f64());
            }
            dense_str = format!(
                "elim={:.2} ms, solve={:.2} ms",
                median_secs(s_den) * 1e3,
                median_secs(s_sd) * 1e3
            );
        }

        // Sparse Schur solve via SparseCholesky (NestedDissection matches cuDSS METIS ND)
        let mut chol =
            SparseCholesky::analyze_csr(client, &s_csr, Ordering::NestedDissection).unwrap();
        let mut x_b_sp = DeviceVec::zeros(client, n_b);
        chol.factorize(client, &s_csr).unwrap();
        chol.solve(client, &rhs_s, &mut x_b_sp).unwrap();
        sync_device(client);
        let mut s_solve_sp = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            chol.factorize(client, &s_csr).unwrap();
            chol.solve(client, &rhs_s, &mut x_b_sp).unwrap();
            sync_device(client);
            s_solve_sp.push(t.elapsed().as_secs_f64());
        }

        // Iterative Schur solve via PCG
        let cfg = IterativeConfig {
            max_iters: 300,
            rtol: tol,
            atol: 0.0,
            check_interval: 5,
        };
        let mut x_b_it = DeviceVec::zeros(client, n_b);
        let mut x_c_out = DeviceVec::zeros(client, n_c);
        {
            let op = elim.as_linear_operator(client, &b_csr, &e);
            let _ = pcg_solve(
                client,
                &op,
                &IdentityPreconditioner,
                &rhs_s,
                &mut x_b_it,
                &cfg,
            )
            .unwrap();
        }
        elim.back_substitute(client, &e, &x_b_it, &mut x_c_out)
            .unwrap();
        sync_device(client);
        let mut s_solve_it = Vec::new();
        let mut it_iters = 0usize;
        for _ in 0..3 {
            let mut xr = DeviceVec::zeros(client, n_b);
            let t = Instant::now();
            let rep_it = {
                let op = elim.as_linear_operator(client, &b_csr, &e);
                pcg_solve(client, &op, &IdentityPreconditioner, &rhs_s, &mut xr, &cfg).unwrap()
            };
            elim.back_substitute(client, &e, &xr, &mut x_c_out).unwrap();
            sync_device(client);
            s_solve_it.push(t.elapsed().as_secs_f64());
            it_iters = rep_it.iterations;
        }

        println!(
            "    analyze={:.1} ms | fac_c+rhs={:.2} ms | elim_csr={:.2} ms | DENSE({dense_str})",
            t_analyze * 1e3,
            median_secs(s_fac) * 1e3,
            median_secs(s_sp) * 1e3,
        );
        println!(
            "    SPARSE_SCHUR (nnz={}): fac+sol={:.2} ms | ITERATIVE_SCHUR ({it_iters} it): {:.2} ms",
            csr_plan.nnz(),
            median_secs(s_solve_sp) * 1e3,
            median_secs(s_solve_it) * 1e3,
        );
    }

    // ------------------------------------------------------------------------
    // 2. Least-Squares & Flexible Krylov Solvers (Scaled)
    // ------------------------------------------------------------------------
    println!("\n[2] Scaled Least-Squares & Flexible Krylov Solvers");
    {
        // 2A. LSQR & LSMR on 200,000 x 80,000 (~2.0M nnz)
        let (m, n) = (200_000usize, 80_000usize);
        let (rp, ci, vals) = build_rect_jacobian::<F>(m, n, 10);
        let nnz = vals.len();
        let a = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
        let pair = CsrTransposePair::new(client, a).unwrap();
        let b = DeviceVec::from_slice(
            client,
            &(0..m)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 77)))
                .collect::<Vec<_>>(),
        );
        let damp = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(0.5); n]);
        let cfg = IterativeConfig {
            max_iters: 300,
            rtol: tol,
            atol: 0.0,
            check_interval: 1,
        };

        let mut lsqr = LsqrSolver::new(client, m, n);
        let mut x = DeviceVec::zeros(client, n);
        let _ = lsqr
            .solve(
                client,
                &pair,
                &IdentityPreconditioner,
                Some(&damp),
                &b,
                &mut x,
                &cfg,
            )
            .unwrap();
        sync_device(client);
        let mut s_lsqr = Vec::new();
        let mut lsqr_it = 0usize;
        let mut lsqr_rel = 0.0;
        for _ in 0..5 {
            let mut xr = DeviceVec::zeros(client, n);
            let t0 = Instant::now();
            let rep = lsqr
                .solve(
                    client,
                    &pair,
                    &IdentityPreconditioner,
                    Some(&damp),
                    &b,
                    &mut xr,
                    &cfg,
                )
                .unwrap();
            sync_device(client);
            s_lsqr.push(t0.elapsed().as_secs_f64());
            lsqr_it = rep.iterations;
            lsqr_rel = rep.relative_residual;
        }
        let t_lsqr = median_secs(s_lsqr);

        let mut lsmr = LsmrSolver::new(client, m, n);
        let mut x2 = DeviceVec::zeros(client, n);
        let _ = lsmr
            .solve(
                client,
                &pair,
                &IdentityPreconditioner,
                Some(&damp),
                &b,
                &mut x2,
                &cfg,
            )
            .unwrap();
        sync_device(client);
        let mut s_lsmr = Vec::new();
        let mut lsmr_it = 0usize;
        let mut lsmr_rel = 0.0;
        for _ in 0..5 {
            let mut xr = DeviceVec::zeros(client, n);
            let t0 = Instant::now();
            let rep = lsmr
                .solve(
                    client,
                    &pair,
                    &IdentityPreconditioner,
                    Some(&damp),
                    &b,
                    &mut xr,
                    &cfg,
                )
                .unwrap();
            sync_device(client);
            s_lsmr.push(t0.elapsed().as_secs_f64());
            lsmr_it = rep.iterations;
            lsmr_rel = rep.relative_residual;
        }
        let t_lsmr = median_secs(s_lsmr);

        println!(
            "  LSQR ({m}x{n}, {nnz} nnz, damped): {:2} iters in {:.2} ms ({:.3} ms/iter, rel={:.2e})",
            lsqr_it,
            t_lsqr * 1e3,
            t_lsqr * 1e3 / lsqr_it.max(1) as f64,
            lsqr_rel
        );
        println!(
            "  LSMR ({m}x{n}, {nnz} nnz, damped): {:2} iters in {:.2} ms ({:.3} ms/iter, rel={:.2e})",
            lsmr_it,
            t_lsmr * 1e3,
            t_lsmr * 1e3 / lsmr_it.max(1) as f64,
            lsmr_rel
        );

        // 2B. FGMRES(30) & IDR(4) + ILU0 on 2D convection-diffusion 400^2 (160,000 unknowns)
        let (ncd, rp_cd, ci_cd, v_cd) = build_convdiff_2d::<F>(400, 0.3, -0.2);
        let a_cd = CsrMatrix::from_host(client, ncd, ncd, &rp_cd, &ci_cd, &v_cd).unwrap();
        let ilu0 = Ilu0Preconditioner::from_csr(client, &a_cd).unwrap();
        let b_cd = DeviceVec::from_slice(
            client,
            &(0..ncd)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 33)))
                .collect::<Vec<_>>(),
        );

        let mut fgmres = FgmresSolver::new(client, ncd, 30);
        let gcfg = GmresConfig {
            max_iters: 500,
            restart: 30,
            rtol: tol,
            atol: 0.0,
            reorthogonalize: true,
        };
        let mut x_fg = DeviceVec::zeros(client, ncd);
        let _ = fgmres
            .solve(client, &a_cd, &ilu0, &b_cd, &mut x_fg, &gcfg)
            .unwrap();
        sync_device(client);
        let mut s_fg = Vec::new();
        let mut fg_it = 0usize;
        let mut fg_rel = 0.0;
        for _ in 0..5 {
            let mut xr = DeviceVec::zeros(client, ncd);
            let t = Instant::now();
            let rep = fgmres
                .solve(client, &a_cd, &ilu0, &b_cd, &mut xr, &gcfg)
                .unwrap();
            sync_device(client);
            s_fg.push(t.elapsed().as_secs_f64());
            fg_it = rep.iterations;
            fg_rel = rep.relative_residual;
        }
        let t_fg = median_secs(s_fg);

        let mut idrs = IdrsSolver::new(client, ncd, 4);
        let icfg = IdrsConfig {
            max_iters: 500,
            s: 4,
            rtol: tol,
            atol: 0.0,
            angle: 0.7,
        };
        let mut x_id = DeviceVec::zeros(client, ncd);
        let _ = idrs
            .solve(client, &a_cd, &ilu0, &b_cd, &mut x_id, &icfg)
            .unwrap();
        sync_device(client);
        let mut s_id = Vec::new();
        let mut id_it = 0usize;
        let mut id_rel = 0.0;
        for _ in 0..5 {
            let mut xr = DeviceVec::zeros(client, ncd);
            let t = Instant::now();
            let rep = idrs
                .solve(client, &a_cd, &ilu0, &b_cd, &mut xr, &icfg)
                .unwrap();
            sync_device(client);
            s_id.push(t.elapsed().as_secs_f64());
            id_it = rep.iterations;
            id_rel = rep.relative_residual;
        }
        let t_id = median_secs(s_id);

        println!(
            "  FGMRES(30)+ILU0 (2D CD 400^2, n={ncd}): {:2} iters in {:.2} ms ({:.3} ms/iter, rel={:.2e})",
            fg_it,
            t_fg * 1e3,
            t_fg * 1e3 / fg_it.max(1) as f64,
            fg_rel
        );
        println!(
            "  IDR(4)+ILU0     (2D CD 400^2, n={ncd}): {:2} iters in {:.2} ms ({:.3} ms/iter, rel={:.2e})",
            id_it,
            t_id * 1e3,
            t_id * 1e3 / id_it.max(1) as f64,
            id_rel
        );

        // 2C. FCG(10)+Jacobi on 2D Poisson 400^2 (160,000 unknowns)
        let (np, rp_p, ci_p, v_p) = build_poisson_2d::<F>(400);
        let a_p = CsrMatrix::from_host(client, np, np, &rp_p, &ci_p, &v_p).unwrap();
        let jac = JacobiPreconditioner::from_csr(client, &a_p).unwrap();
        let b_p = DeviceVec::from_slice(
            client,
            &(0..np)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 55)))
                .collect::<Vec<_>>(),
        );
        let mut fcg = FcgSolver::new(client, np, 10);
        let fcfg = FcgConfig {
            max_iters: 1200,
            truncation: 10,
            rtol: tol,
            atol: 0.0,
        };
        let mut x_fcg = DeviceVec::zeros(client, np);
        let _ = fcg
            .solve(client, &a_p, &jac, &b_p, &mut x_fcg, &fcfg)
            .unwrap();
        sync_device(client);
        let mut x_fcg = DeviceVec::zeros(client, np);
        let t4 = Instant::now();
        let rep_fcg = fcg
            .solve(client, &a_p, &jac, &b_p, &mut x_fcg, &fcfg)
            .unwrap();
        sync_device(client);
        let t_fcg = t4.elapsed().as_secs_f64();

        println!(
            "  FCG(10)+Jacobi  (2D Poisson 400^2, n={np}): {:4} iters in {:.2} ms ({:.3} ms/iter, rel={:.2e})",
            rep_fcg.iterations,
            t_fcg * 1e3,
            t_fcg * 1e3 / rep_fcg.iterations.max(1) as f64,
            rep_fcg.relative_residual
        );
    }

    // ------------------------------------------------------------------------
    // 3. Rank-Revealing Dense Least Squares (geqp3 & gelsd, Scaled)
    // ------------------------------------------------------------------------
    println!("\n[3] Scaled Rank-Revealing Dense Least Squares (geqp3 & gelsd)");
    {
        for &(m, n) in &[(1024usize, 1024usize), (2048, 2048), (4096, 2048)] {
            let a_host = make_dense_mat::<F>(m, n, 42);
            let mut a_dev = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();
            let _ = geqp3(client, &mut a_dev).unwrap();
            sync_device(client);

            let mut samples = Vec::new();
            for _ in 0..3 {
                let mut a_run = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();
                let t0 = Instant::now();
                let _ = geqp3(client, &mut a_run).unwrap();
                sync_device(client);
                samples.push(t0.elapsed().as_secs_f64());
            }
            let t = median_secs(samples);
            let flops = 2.0 * (m as f64) * (n as f64).powi(2) - (2.0 / 3.0) * (n as f64).powi(3);
            println!(
                "  geqp3 ({m:4}x{n:4}): {:7.2} ms ({:6.1} GFLOP/s)",
                t * 1e3,
                flops / t / 1e9
            );
        }

        for &(m, n) in &[(512usize, 512usize), (1024, 1024), (2048, 1024)] {
            let a_host = make_dense_mat::<F>(m, n, 77);
            let b_host: Vec<F> = (0..m)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 19)))
                .collect();
            let a_dev = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();
            let b_dev = DeviceVec::from_slice(client, &b_host);

            let _ = gelsd(client, &a_dev, &b_dev, None).unwrap();
            sync_device(client);

            let mut samples = Vec::new();
            let mut rank = 0usize;
            for _ in 0..3 {
                let t0 = Instant::now();
                let res = gelsd(client, &a_dev, &b_dev, None).unwrap();
                sync_device(client);
                samples.push(t0.elapsed().as_secs_f64());
                rank = res.rank;
            }
            println!(
                "  gelsd ({m:4}x{n:4}): {:7.2} ms (rank={rank})",
                median_secs(samples) * 1e3
            );
        }
    }
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn run_mixed_precision_benchmarks<R: Runtime>(client: &ComputeClient<R>, backend: &str) {
    println!("\n[4] Scaled Mixed-Precision Iterative Refinement (f32 -> f64) — {backend}");
    let rcfg = RefinementConfig {
        max_iters: 15,
        rtol: 1e-12,
        atol: 0.0,
    };

    // 4A. Dense LU n = 2048, 4096, 8192: f64 vs classical IR vs GMRES-IR
    for &n in &[2048usize, 4096, 8192] {
        let a_host = make_dense_mat::<f64>(n, n, 123);
        let b_host: Vec<f64> = (0..n).map(|i| det_val(i as u64 + 999)).collect();
        let a_f64 = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
        let b_f64 = DeviceVec::from_slice(client, &b_host);

        let mut lu64 = DenseLu::<R, f64>::new();
        let mut lu32 = DenseLu::<R, f32>::new();
        let mut x64 = DeviceVec::zeros(client, n);
        let mut x_mp = DeviceVec::zeros(client, n);
        let mut x_gir = DeviceVec::zeros(client, n);

        // Warmup all three
        lu64.factorize(client, &a_f64).unwrap();
        lu64.solve(client, &b_f64, &mut x64).unwrap();
        let _ = mixed_precision_dense_lu_solve(client, &a_f64, &b_f64, &mut x_mp, &rcfg).unwrap();
        {
            let a_f32 = cast_dense::<R, f64, f32>(client, &a_f64);
            lu32.factorize(client, &a_f32).unwrap();
            let _ = mixed_precision_gmres_ir_refine(
                client, &a_f64, &mut lu32, &b_f64, &mut x_gir, &rcfg,
            )
            .unwrap();
        }
        sync_device(client);

        let mut s_f64 = Vec::new();
        let mut s_mp = Vec::new();
        let mut s_gir = Vec::new();
        let mut mp_it = 0usize;
        let mut gir_it = 0usize;
        for _ in 0..3 {
            let t0 = Instant::now();
            lu64.factorize(client, &a_f64).unwrap();
            lu64.solve(client, &b_f64, &mut x64).unwrap();
            sync_device(client);
            s_f64.push(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            let r1 =
                mixed_precision_dense_lu_solve(client, &a_f64, &b_f64, &mut x_mp, &rcfg).unwrap();
            sync_device(client);
            s_mp.push(t1.elapsed().as_secs_f64());
            mp_it = r1.iterations;

            let t2 = Instant::now();
            let a_f32 = cast_dense::<R, f64, f32>(client, &a_f64);
            lu32.factorize(client, &a_f32).unwrap();
            let r2 = mixed_precision_gmres_ir_refine(
                client, &a_f64, &mut lu32, &b_f64, &mut x_gir, &rcfg,
            )
            .unwrap();
            sync_device(client);
            s_gir.push(t2.elapsed().as_secs_f64());
            gir_it = r2.iterations;
        }
        let m64 = median_secs(s_f64) * 1e3;
        let mmp = median_secs(s_mp) * 1e3;
        let mgir = median_secs(s_gir) * 1e3;
        println!(
            "  DenseLU n={n:4}: f64={m64:6.2} ms | IR={mmp:6.2} ms ({:.2}x, {mp_it} it) | GMRES-IR={mgir:6.2} ms ({:.2}x, {gir_it} it)",
            m64 / mmp,
            m64 / mgir
        );
    }

    // 4B. SparseLdlt IR on 2D indef 256^2 & 3D indef 24^3
    for &(label, is_3d, g) in &[
        ("2D indef 256^2", false, 256usize),
        ("3D indef 24^3 ", true, 24usize),
    ] {
        let (ni, rp, ci, vals) = if is_3d {
            build_indefinite_3d::<f64>(g)
        } else {
            build_indefinite_2d::<f64>(g)
        };
        let a = CsrMatrix::from_host(client, ni, ni, &rp, &ci, &vals).unwrap();
        let b = DeviceVec::from_slice(
            client,
            &(0..ni).map(|i| det_val(i as u64 + 41)).collect::<Vec<_>>(),
        );
        let ord = if is_3d {
            Ordering::NestedDissection
        } else {
            Ordering::Amd
        };
        let mut ldlt64 = SparseLdlt::<R, f64>::analyze_with_config(
            client,
            ni,
            &rp,
            &ci,
            ord.clone(),
            LdltConfig::default(),
        )
        .unwrap();
        let mut ldlt32 = SparseLdlt::<R, f32>::analyze_with_config(
            client,
            ni,
            &rp,
            &ci,
            ord,
            LdltConfig::default(),
        )
        .unwrap();
        let mut x64 = DeviceVec::zeros(client, ni);
        let mut xmp = DeviceVec::zeros(client, ni);
        // Warmup
        ldlt64.factorize(client, &a).unwrap();
        ldlt64.solve(client, &b, &mut x64).unwrap();
        let _ = mixed_precision_sparse_ldlt_solve(client, &a, &mut ldlt32, &b, &mut xmp, &rcfg)
            .unwrap();
        sync_device(client);

        let mut s64 = Vec::new();
        let mut smp = Vec::new();
        let mut iters = 0usize;
        for _ in 0..3 {
            let t0 = Instant::now();
            ldlt64.factorize(client, &a).unwrap();
            ldlt64.solve(client, &b, &mut x64).unwrap();
            sync_device(client);
            s64.push(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            let rep =
                mixed_precision_sparse_ldlt_solve(client, &a, &mut ldlt32, &b, &mut xmp, &rcfg)
                    .unwrap();
            sync_device(client);
            smp.push(t1.elapsed().as_secs_f64());
            iters = rep.iterations;
        }
        let m64 = median_secs(s64) * 1e3;
        let mmp = median_secs(smp) * 1e3;
        println!(
            "  SparseLdlt {label} (n={ni:5}): f64={m64:6.2} ms | mixed-prec IR={mmp:6.2} ms ({:.2}x, {iters} it)",
            m64 / mmp
        );
    }

    // 4C. SparseLu IR & GMRES-IR on 2D CD 256^2 & 3D CD 24^3
    for &(label, is_3d, g) in &[
        ("2D CD 256^2   ", false, 256usize),
        ("3D CD 24^3    ", true, 24usize),
    ] {
        let (nu, rp, ci, vals) = if is_3d {
            build_convdiff_3d::<f64>(g)
        } else {
            build_convdiff_2d::<f64>(g, 0.3, -0.2)
        };
        let a = CsrMatrix::from_host(client, nu, nu, &rp, &ci, &vals).unwrap();
        let b = DeviceVec::from_slice(
            client,
            &(0..nu).map(|i| det_val(i as u64 + 41)).collect::<Vec<_>>(),
        );
        let cfg_lu = SparseLuConfig {
            ordering: if is_3d {
                Ordering::NestedDissection
            } else {
                Ordering::Amd
            },
            ..Default::default()
        };
        let mut slu64 =
            SparseLu::<R, f64>::analyze_with_config(client, nu, &rp, &ci, &cfg_lu).unwrap();
        let mut slu32 =
            SparseLu::<R, f32>::analyze_with_config(client, nu, &rp, &ci, &cfg_lu).unwrap();
        let mut x64 = DeviceVec::zeros(client, nu);
        let mut xmp = DeviceVec::zeros(client, nu);
        let mut xgir = DeviceVec::zeros(client, nu);

        // Warmup
        slu64.factorize(client, &a).unwrap();
        slu64.solve(client, &b, &mut x64).unwrap();
        let _ =
            mixed_precision_sparse_lu_solve(client, &a, &mut slu32, &b, &mut xmp, &rcfg).unwrap();
        let _ =
            mixed_precision_gmres_ir_refine(client, &a, &mut slu32, &b, &mut xgir, &rcfg).unwrap();
        sync_device(client);

        let mut s64 = Vec::new();
        let mut smp = Vec::new();
        let mut sgir = Vec::new();
        let mut iters = 0usize;
        for _ in 0..3 {
            let t0 = Instant::now();
            slu64.factorize(client, &a).unwrap();
            slu64.solve(client, &b, &mut x64).unwrap();
            sync_device(client);
            s64.push(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            let rep = mixed_precision_sparse_lu_solve(client, &a, &mut slu32, &b, &mut xmp, &rcfg)
                .unwrap();
            sync_device(client);
            smp.push(t1.elapsed().as_secs_f64());
            iters = rep.iterations;

            let t2 = Instant::now();
            let _ = mixed_precision_gmres_ir_refine(client, &a, &mut slu32, &b, &mut xgir, &rcfg)
                .unwrap();
            sync_device(client);
            sgir.push(t2.elapsed().as_secs_f64());
        }
        let m64 = median_secs(s64) * 1e3;
        let mmp = median_secs(smp) * 1e3;
        let mgir = median_secs(sgir) * 1e3;
        println!(
            "  SparseLu   {label} (n={nu:5}): f64={m64:6.2} ms | mixed-prec IR={mmp:6.2} ms ({:.2}x, {iters} it) | GMRES-IR ref={mgir:5.2} ms",
            m64 / mmp
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::new(0));
        run_tier7_benchmarks::<CudaRuntime, f64>(&client, "CUDA");
        client.memory_cleanup();
        run_tier7_benchmarks::<CudaRuntime, f32>(&client, "CUDA");
        client.memory_cleanup();
        run_mixed_precision_benchmarks::<CudaRuntime>(&client, "CUDA");
    }

    #[cfg(feature = "wgpu-spirv")]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        run_tier7_benchmarks::<WgpuRuntime, f64>(&client, "WGPU-SPIRV");
        client.memory_cleanup();
        run_tier7_benchmarks::<WgpuRuntime, f32>(&client, "WGPU-SPIRV");
        client.memory_cleanup();
        run_mixed_precision_benchmarks::<WgpuRuntime>(&client, "WGPU-SPIRV");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        run_tier7_benchmarks::<WgpuRuntime, f32>(&client, "WGPU-WGSL");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!(
            "Enable `--features cuda`, `--features wgpu-spirv`, or `--features wgpu` to run benchmarks."
        );
    }
}
