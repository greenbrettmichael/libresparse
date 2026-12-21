//! Tier 7 GPU benchmark suite for `libresparse`:
//! 1. Variable-Block Sparse (`VBSR`) SpMV (`NoTrans` & `Trans`) and GPU Block Schur Complement
//!    Elimination (`BlockSchurEliminator`: `DENSE_SCHUR`, `SPARSE_SCHUR`, `ITERATIVE_SCHUR`)
//! 2. Least-Squares & Flexible Krylov Solvers (`LsqrSolver`, `LsmrSolver`, `FgmresSolver`,
//!    `FcgSolver`, `IdrsSolver`)
//! 3. Rank-Revealing Dense Least Squares (`geqp3`, `qr_pivoted_solve`, `gelsd`)
//! 4. Mixed-Precision Iterative Refinement (`mixed_precision_dense_lu_solve`,
//!    `mixed_precision_sparse_ldlt_solve`, `mixed_precision_sparse_lu_solve`,
//!    `mixed_precision_gmres_ir_refine`) on `f64`-capable backends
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
    SparseCholesky, Transpose, VbsrMatrix, gelsd, geqp3, pcg_solve, potrf, potrs_vec,
    qr_pivoted_solve, vbsr_spmv, vbsr_spmv_op,
};
#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
use libresparse::{
    DenseLu, LdltConfig, RefinementConfig, SparseLdlt, SparseLu, SparseLuConfig,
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

/// Build a synthetic BAL-style bundle-adjustment block normal system:
/// - `num_cams` camera blocks with mixed sizes `{6, 9}`
/// - `num_pts` landmark blocks of size `3`
/// - Each landmark observed by `obs_per_pt` nearby cameras (banded + wraparound visibility)
struct BaProblem<F> {
    cam_sizes: Vec<usize>,
    pt_sizes: Vec<usize>,
    e_rp: Vec<i32>,
    e_ci: Vec<i32>,
    e_vals: Vec<F>,
    b_dense_col: Vec<F>,
    b_rp: Vec<i32>,
    b_ci: Vec<i32>,
    b_csr_vals: Vec<F>,
    c_flat: Vec<F>,
}

fn build_ba_problem<F: BenchFloat>(
    num_cams: usize,
    num_pts: usize,
    obs_per_pt: usize,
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

    // Strongly SPD block-diagonal B stored as both col-major DenseMatrix and CsrMatrix.
    let mut b_dense_col = vec![F::new(0.0); n_b * n_b];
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
                    30.0 + 0.5 * (ci_cam % 5) as f64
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
                b_dense_col[(r0 + r) + (r0 + c) * n_b] = vf;
                b_ci.push((r0 + c) as i32);
                b_csr_vals.push(vf);
            }
            b_rp.push(b_ci.len() as i32);
        }
        r0 += rs;
        seed += (rs * rs) as u64;
    }

    // Strongly SPD block-diagonal C (landmarks).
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
    println!(" Tier 7 Benchmarks — {backend} ({})", F::NAME);
    println!("======================================================================");

    let elem_bytes = size_of::<F>() as f64;
    let tol = if F::is_f64() { 1e-10 } else { 1e-5 };

    // ------------------------------------------------------------------------
    // 1. VBSR SpMV & GPU Block Schur Complement Elimination
    // ------------------------------------------------------------------------
    println!("\n[1] VBSR SpMV & BlockSchurEliminator (Bundle Adjustment)");
    {
        let ba = build_ba_problem::<F>(160, 4_000, 10);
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

        // VBSR SpMV NoTrans & Trans
        let x_c = DeviceVec::from_slice(
            client,
            &(0..n_c)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 1)))
                .collect::<Vec<_>>(),
        );
        let x_b = DeviceVec::from_slice(
            client,
            &(0..n_b)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 9000)))
                .collect::<Vec<_>>(),
        );
        let mut y_b = DeviceVec::zeros(client, n_b);
        let mut y_c = DeviceVec::zeros(client, n_c);

        let one = F::new(1.0);
        let zero = F::new(0.0);
        vbsr_spmv(client, one, &e, &x_c, zero, &mut y_b).unwrap();
        vbsr_spmv_op(client, Transpose::Trans, one, &e, &x_b, zero, &mut y_c).unwrap();
        sync_device(client);

        let mut samples_nt = Vec::new();
        let mut samples_t = Vec::new();
        for _ in 0..7 {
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
            "  vbsr_spmv NoTrans ({n_b}x{n_c}, {nnz} nnz): {:.3} ms ({:.1} GB/s)",
            t_nt * 1e3,
            bytes / t_nt / 1e9
        );
        println!(
            "  vbsr_spmv Trans   ({n_b}x{n_c}, {nnz} nnz): {:.3} ms ({:.1} GB/s)",
            t_t * 1e3,
            bytes / t_t / 1e9
        );

        // BlockSchurEliminator: analyze, factorize_c, eliminate_dense, eliminate_csr, apply_schur
        let t0 = Instant::now();
        let mut elim = BlockSchurEliminator::analyze(client, &e).expect("analyze");
        sync_device(client);
        let t_analyze = t0.elapsed().as_secs_f64();

        let b_dense = DenseMatrix::from_col_major(client, n_b, n_b, &ba.b_dense_col).unwrap();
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
        let mut s_dense = DenseMatrix::zeros(client, n_b, n_b);
        let csr_plan = elim
            .build_csr_plan(client, Some((&ba.b_rp, &ba.b_ci)))
            .expect("build_csr_plan");
        let mut s_csr = csr_plan
            .allocate_schur_csr::<F>(client)
            .expect("allocate_schur_csr");

        // Warmup
        elim.factorize_c(client, &c_dev, &e).unwrap();
        elim.eliminate_rhs(client, &e, &g_b, &g_c, &mut rhs_s)
            .unwrap();
        elim.eliminate_dense(client, Some(&b_dense), &mut s_dense)
            .unwrap();
        elim.eliminate_csr(client, &csr_plan, Some(&b_csr), &mut s_csr)
            .unwrap();
        sync_device(client);

        let mut s_fac = Vec::new();
        let mut s_den = Vec::new();
        let mut s_sp = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            elim.factorize_c(client, &c_dev, &e).unwrap();
            elim.eliminate_rhs(client, &e, &g_b, &g_c, &mut rhs_s)
                .unwrap();
            sync_device(client);
            s_fac.push(t.elapsed().as_secs_f64());

            let t = Instant::now();
            elim.eliminate_dense(client, Some(&b_dense), &mut s_dense)
                .unwrap();
            sync_device(client);
            s_den.push(t.elapsed().as_secs_f64());

            let t = Instant::now();
            elim.eliminate_csr(client, &csr_plan, Some(&b_csr), &mut s_csr)
                .unwrap();
            sync_device(client);
            s_sp.push(t.elapsed().as_secs_f64());
        }

        // Dense Schur solve via potrf + potrs_vec (warmup + timed)
        {
            let mut s_warm = s_dense.clone_device(client);
            potrf(client, &mut s_warm).unwrap();
            let mut x_w = rhs_s.clone_device(client);
            potrs_vec(client, &s_warm, &mut x_w).unwrap();
            sync_device(client);
        }
        let mut s_solve_d = Vec::new();
        for _ in 0..3 {
            let mut s_run = s_dense.clone_device(client);
            let mut x_b_dense = rhs_s.clone_device(client);
            let t = Instant::now();
            potrf(client, &mut s_run).unwrap();
            potrs_vec(client, &s_run, &mut x_b_dense).unwrap();
            sync_device(client);
            s_solve_d.push(t.elapsed().as_secs_f64());
        }
        let t_dsolve = median_secs(s_solve_d);

        // Sparse Schur solve via SparseCholesky (warmup + timed)
        let mut chol = SparseCholesky::analyze_csr(client, &s_csr, Ordering::Amd).unwrap();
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
        let t_ssolve = median_secs(s_solve_sp);

        // Iterative Schur solve via PCG on matrix-free SchurLinearOperator (warmup + timed)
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
            let _ =
                pcg_solve(client, &op, &IdentityPreconditioner, &rhs_s, &mut x_b_it, &cfg).unwrap();
        }
        elim.back_substitute(client, &e, &x_b_it, &mut x_c_out)
            .unwrap();
        sync_device(client);
        let mut s_solve_it = Vec::new();
        let mut it_iters = 0usize;
        for _ in 0..3 {
            let mut x_b_run = DeviceVec::zeros(client, n_b);
            let t = Instant::now();
            let rep_it = {
                let op = elim.as_linear_operator(client, &b_csr, &e);
                pcg_solve(client, &op, &IdentityPreconditioner, &rhs_s, &mut x_b_run, &cfg).unwrap()
            };
            elim.back_substitute(client, &e, &x_b_run, &mut x_c_out)
                .unwrap();
            sync_device(client);
            s_solve_it.push(t.elapsed().as_secs_f64());
            it_iters = rep_it.iterations;
        }
        let t_isolve = median_secs(s_solve_it);

        println!(
            "  BA 160 cams ({n_b} DOF), {} pts ({n_c} DOF):",
            elim.num_c_blocks()
        );
        println!(
            "    analyze: {:.2} ms | factorize_c+rhs: {:.2} ms | elim_dense: {:.2} ms | elim_csr: {:.2} ms",
            t_analyze * 1e3,
            median_secs(s_fac) * 1e3,
            median_secs(s_den) * 1e3,
            median_secs(s_sp) * 1e3,
        );
        println!(
            "    DENSE_SCHUR solve: {:.2} ms | SPARSE_SCHUR (nnz={}): {:.2} ms | ITERATIVE_SCHUR ({it_iters} iters): {:.2} ms",
            t_dsolve * 1e3,
            csr_plan.nnz(),
            t_ssolve * 1e3,
            t_isolve * 1e3,
        );
    }

    // ------------------------------------------------------------------------
    // 2. Least-Squares & Flexible Krylov Solvers
    // ------------------------------------------------------------------------
    println!("\n[2] Least-Squares & Flexible Krylov Solvers");
    {
        let (m, n) = (40_000usize, 16_000usize);
        let (rp, ci, vals) = build_rect_jacobian::<F>(m, n, 10);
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
        // Warmup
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
        let mut x = DeviceVec::zeros(client, n);
        let t0 = Instant::now();
        let rep_lsqr = lsqr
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
        let t_lsqr = t0.elapsed().as_secs_f64();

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
        let mut x2 = DeviceVec::zeros(client, n);
        let t1 = Instant::now();
        let rep_lsmr = lsmr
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
        let t_lsmr = t1.elapsed().as_secs_f64();

        println!(
            "  LSQR ({m}x{n}, damped): {:3} iters in {:.2} ms ({:.2} ms/iter, rel={:.2e})",
            rep_lsqr.iterations,
            t_lsqr * 1e3,
            t_lsqr * 1e3 / rep_lsqr.iterations.max(1) as f64,
            rep_lsqr.relative_residual
        );
        println!(
            "  LSMR ({m}x{n}, damped): {:3} iters in {:.2} ms ({:.2} ms/iter, rel={:.2e})",
            rep_lsmr.iterations,
            t_lsmr * 1e3,
            t_lsmr * 1e3 / rep_lsmr.iterations.max(1) as f64,
            rep_lsmr.relative_residual
        );

        // FGMRES & IDR(4) on 2D convection-diffusion 160^2 (25,600 unknowns)
        let (ncd, rp_cd, ci_cd, v_cd) = build_convdiff_2d::<F>(160, 0.3, -0.2);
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
        let mut x_fg = DeviceVec::zeros(client, ncd);
        let t2 = Instant::now();
        let rep_fg = fgmres
            .solve(client, &a_cd, &ilu0, &b_cd, &mut x_fg, &gcfg)
            .unwrap();
        sync_device(client);
        let t_fg = t2.elapsed().as_secs_f64();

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
        let mut x_id = DeviceVec::zeros(client, ncd);
        let t3 = Instant::now();
        let rep_id = idrs
            .solve(client, &a_cd, &ilu0, &b_cd, &mut x_id, &icfg)
            .unwrap();
        sync_device(client);
        let t_id = t3.elapsed().as_secs_f64();

        println!(
            "  FGMRES(30)+ILU0 (2D CD 160^2, {ncd}): {:3} iters in {:.2} ms (rel={:.2e})",
            rep_fg.iterations,
            t_fg * 1e3,
            rep_fg.relative_residual
        );
        println!(
            "  IDR(4)+ILU0     (2D CD 160^2, {ncd}): {:3} iters in {:.2} ms (rel={:.2e})",
            rep_id.iterations,
            t_id * 1e3,
            rep_id.relative_residual
        );

        // FCG(10) on 2D Poisson 160^2 (25,600 unknowns)
        let (np, rp_p, ci_p, v_p) = build_poisson_2d::<F>(160);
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
            max_iters: 600,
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
            "  FCG(10)+Jacobi  (2D Poisson 160^2, {np}): {:3} iters in {:.2} ms (rel={:.2e})",
            rep_fcg.iterations,
            t_fcg * 1e3,
            rep_fcg.relative_residual
        );
    }

    // ------------------------------------------------------------------------
    // 3. Rank-Revealing Dense Least Squares (geqp3 & gelsd)
    // ------------------------------------------------------------------------
    println!("\n[3] Rank-Revealing Dense Least Squares (geqp3 & gelsd)");
    {
        for &(m, n) in &[(1024usize, 512usize), (1024, 1024)] {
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
                "  geqp3 ({m}x{n}): {:.2} ms ({:.1} GFLOP/s)",
                t * 1e3,
                flops / t / 1e9
            );
        }

        let (m, n) = (512usize, 512usize);
        let a_host = make_dense_mat::<F>(m, n, 77);
        let b_host: Vec<F> = (0..m)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 19)))
            .collect();
        let a_dev = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();
        let b_dev = DeviceVec::from_slice(client, &b_host);

        // Warmup
        let _ = qr_pivoted_solve(client, &a_dev, &b_dev, None).unwrap();
        let _ = gelsd(client, &a_dev, &b_dev, None).unwrap();
        sync_device(client);

        let t0 = Instant::now();
        let r_qp = qr_pivoted_solve(client, &a_dev, &b_dev, None).unwrap();
        sync_device(client);
        let t_qp = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let r_sd = gelsd(client, &a_dev, &b_dev, None).unwrap();
        sync_device(client);
        let t_sd = t1.elapsed().as_secs_f64();

        println!(
            "  qr_pivoted_solve ({m}x{n}): {:.2} ms (rank={})",
            t_qp * 1e3,
            r_qp.rank
        );
        println!(
            "  gelsd            ({m}x{n}): {:.2} ms (rank={})",
            t_sd * 1e3,
            r_sd.rank
        );
    }
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn run_mixed_precision_benchmarks<R: Runtime>(client: &ComputeClient<R>, backend: &str) {
    println!("\n[4] Mixed-Precision Iterative Refinement (f32 factor -> f64 solve) — {backend}");
    let rcfg = RefinementConfig {
        max_iters: 15,
        rtol: 1e-12,
        atol: 0.0,
    };

    // 4A. Dense LU n = 2048: f64 full vs f32->f64 IR (both warmed up)
    let n = 2048usize;
    let a_host = make_dense_mat::<f64>(n, n, 123);
    let b_host: Vec<f64> = (0..n).map(|i| det_val(i as u64 + 999)).collect();
    let a_f64 = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
    let b_f64 = DeviceVec::from_slice(client, &b_host);

    let mut lu64 = DenseLu::<R, f64>::new();
    let mut x64 = DeviceVec::zeros(client, n);
    let mut x_mp = DeviceVec::zeros(client, n);
    // Warmup both paths
    lu64.factorize(client, &a_f64).unwrap();
    lu64.solve(client, &b_f64, &mut x64).unwrap();
    let _ = mixed_precision_dense_lu_solve(client, &a_f64, &b_f64, &mut x_mp, &rcfg).unwrap();
    sync_device(client);

    let mut s_f64 = Vec::new();
    let mut s_mp = Vec::new();
    let mut last_rep = None;
    for _ in 0..3 {
        let t0 = Instant::now();
        lu64.factorize(client, &a_f64).unwrap();
        lu64.solve(client, &b_f64, &mut x64).unwrap();
        sync_device(client);
        s_f64.push(t0.elapsed().as_secs_f64());

        let t1 = Instant::now();
        let rep = mixed_precision_dense_lu_solve(client, &a_f64, &b_f64, &mut x_mp, &rcfg).unwrap();
        sync_device(client);
        s_mp.push(t1.elapsed().as_secs_f64());
        last_rep = Some(rep);
    }
    let t_f64 = median_secs(s_f64);
    let t_mp = median_secs(s_mp);
    let rep_mp = last_rep.unwrap();
    println!(
        "  DenseLu (n={n}): f64={:.2} ms | mixed-prec IR={:.2} ms ({:.2}x, {} iters, rel={:.2e})",
        t_f64 * 1e3,
        t_mp * 1e3,
        t_f64 / t_mp,
        rep_mp.iterations,
        rep_mp.relative_residual
    );

    // 4B. SparseLdlt mixed-precision IR on 2D indefinite 100^2 (10K unknowns)
    let (ni, rp_i, ci_i, v_i) = build_indefinite_2d::<f64>(100);
    let a_ind = CsrMatrix::from_host(client, ni, ni, &rp_i, &ci_i, &v_i).unwrap();
    let b_ind = DeviceVec::from_slice(
        client,
        &(0..ni).map(|i| det_val(i as u64 + 31)).collect::<Vec<_>>(),
    );
    let mut ldlt32 = SparseLdlt::<R, f32>::analyze_with_config(
        client,
        ni,
        &rp_i,
        &ci_i,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .unwrap();
    let mut x_ldlt = DeviceVec::zeros(client, ni);
    // Warmup
    let _ =
        mixed_precision_sparse_ldlt_solve(client, &a_ind, &mut ldlt32, &b_ind, &mut x_ldlt, &rcfg)
            .unwrap();
    sync_device(client);
    let t2 = Instant::now();
    let rep_ldlt =
        mixed_precision_sparse_ldlt_solve(client, &a_ind, &mut ldlt32, &b_ind, &mut x_ldlt, &rcfg)
            .unwrap();
    sync_device(client);
    let t_ldlt = t2.elapsed().as_secs_f64();
    println!(
        "  SparseLdlt IR (2D indef 100^2, {ni}): {:.2} ms ({} iters, rel={:.2e})",
        t_ldlt * 1e3,
        rep_ldlt.iterations,
        rep_ldlt.relative_residual
    );

    // 4C. SparseLu mixed-precision IR & GMRES-IR on 2D conv-diff 100^2 (10K unknowns)
    let (nu, rp_u, ci_u, v_u) = build_convdiff_2d::<f64>(100, 0.3, -0.2);
    let a_unsym = CsrMatrix::from_host(client, nu, nu, &rp_u, &ci_u, &v_u).unwrap();
    let b_unsym = DeviceVec::from_slice(
        client,
        &(0..nu).map(|i| det_val(i as u64 + 41)).collect::<Vec<_>>(),
    );

    let mut slu32 = SparseLu::<R, f32>::analyze_with_config(
        client,
        nu,
        &rp_u,
        &ci_u,
        &SparseLuConfig::default(),
    )
    .unwrap();
    let mut x_slu = DeviceVec::zeros(client, nu);
    let mut x_gir = DeviceVec::zeros(client, nu);
    // Warmup both
    let _ =
        mixed_precision_sparse_lu_solve(client, &a_unsym, &mut slu32, &b_unsym, &mut x_slu, &rcfg)
            .unwrap();
    let _ =
        mixed_precision_gmres_ir_refine(client, &a_unsym, &mut slu32, &b_unsym, &mut x_gir, &rcfg)
            .unwrap();
    sync_device(client);

    let t3 = Instant::now();
    let rep_slu =
        mixed_precision_sparse_lu_solve(client, &a_unsym, &mut slu32, &b_unsym, &mut x_slu, &rcfg)
            .unwrap();
    sync_device(client);
    let t_slu = t3.elapsed().as_secs_f64();

    let t4 = Instant::now();
    let rep_gir =
        mixed_precision_gmres_ir_refine(client, &a_unsym, &mut slu32, &b_unsym, &mut x_gir, &rcfg)
            .unwrap();
    sync_device(client);
    let t_gir = t4.elapsed().as_secs_f64();

    println!(
        "  SparseLu IR     (2D CD 100^2, {nu}): {:.2} ms ({} iters, rel={:.2e})",
        t_slu * 1e3,
        rep_slu.iterations,
        rep_slu.relative_residual
    );
    println!(
        "  GMRES-IR refine (2D CD 100^2, {nu}): {:.2} ms ({} iters, rel={:.2e})",
        t_gir * 1e3,
        rep_gir.iterations,
        rep_gir.relative_residual
    );
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::new(0));
        run_tier7_benchmarks::<CudaRuntime, f32>(&client, "CUDA");
        run_tier7_benchmarks::<CudaRuntime, f64>(&client, "CUDA");
        run_mixed_precision_benchmarks::<CudaRuntime>(&client, "CUDA");
    }

    #[cfg(feature = "wgpu-spirv")]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        run_tier7_benchmarks::<WgpuRuntime, f32>(&client, "WGPU-SPIRV");
        run_tier7_benchmarks::<WgpuRuntime, f64>(&client, "WGPU-SPIRV");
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
        eprintln!("Enable `--features cuda`, `--features wgpu-spirv`, or `--features wgpu` to run benchmarks.");
    }
}
