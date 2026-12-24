//! Scaled-up out-of-L2 GPU benchmark suite covering Tiers 7–11 for `libresparse`,
//! matching `benches/scale_tier7_11_cuda_baseline.cpp` on identical workloads:
//!
//! 1. **Tier 7 Scale (`tier7`)**:
//!    - Large Bundle Adjustment `BA-2000x100K` (`15,000 × 300,000`, `27.0M` nnz):
//!      `vbsr_spmv` (`NoTrans` & `Trans`), `BlockSchurEliminator` (`fac_c+rhs`,
//!      `elim_csr`, `SPARSE_SCHUR` ND fac+solve, `ITERATIVE_SCHUR`)
//!    - Large Rank-Revealing Dense LS: `geqp3` (`4096×4096`) & `gelsd` (`4096×2048`)
//!    - Large Mixed-Precision Sparse IR (`f32 -> f64`): `SparseLdlt` & `SparseLu`
//!      on 2D `512²` (`262K`) & 3D `32³` (`32.8K`)
//! 2. **Tier 8 Scale (`tier8`)**:
//!    - Large Coupled-PDE BSR `512×512` (`262K` block rows, `11.8M`/`20.9M` scalar nnz):
//!      `bsr_spmm` (`b = 3, 4`, `nrhs = 8, 32`)
//!    - 1M-DOF / 512K-DOF Algebraic Multigrid (`SA-AMG` + PCG):
//!      `2D Poisson 1024²` (`n = 1,048,576`) & `3D Poisson 80³` (`n = 512,000`)
//! 3. **Tier 9 Scale (`tier9`)**:
//!    - Large `LOBPCG + SA-AMG` (`k = 8`, `SA`): `2D Poisson 1024²` (`1.05M`) & `3D 64³` (`262K`)
//!    - Large Randomized SVD (`HMT`, `p = 10, q = 2`):
//!      Sparse `rsvd_csr_pair` `500,000 × 100,000` (`8.0M` nnz, `k = 16, 32`) &
//!      Dense `rsvd_dense` `8192 × 4096` (`k = 16, 32`)
//! 4. **Tier 10 Scale (`tier10`)**:
//!    - Large SPD Preconditioners + PCG: `2D Poisson 512²` (`262K`), `3D Poisson 64³` (`262K`),
//!      and `2D Poisson 1024²` (`1.05M`)
//!    - Large Nonsymmetric Preconditioners + GMRES(30): `2D CD 512²` (`262K`) & `3D CD 64³` (`262K`)
//!    - Large GPU Equilibration (`RuizInf`, `2D 1024²`, `1.05M` rows) & RCM+Permute (`2D 512²`)
//! 5. **Tier 11 Scale (`tier11`)**:
//!    - Large Non-Symmetric Eigensolver & Real Schur (`gehrd`, `gees`, `geev`, `n = 1024, 2048`)
//!    - Large Dense Symmetric Indefinite Bunch-Kaufman (`sytrf`, `sytrs`, `n = 4096, 8192`, `nrhs = 64`)
//!    - Large Low-Rank Cholesky & QR Updates vs Full Refactorization (`n = 4096, 8192`)
//!    - Large Variable-Size Batched BLAS/LAPACK:
//!      `10,000 × (4..64)` blocks & `2,000 × (32..128)` blocks (`gemm`, `trsm`, `potrf`, `getrf`, `geqrf`)
//!    - Large Strided-Batched Spectral Solvers (`syevd_strided_batched`, `gesvd_strided_batched`):
//!      `100,000×3×3`, `32,768×8×8`, `8,192×16×16`, `2,048×32×32`
//!
//! Run with:
//! - `cargo bench --bench scale_tier7_11 --features cuda`
//! - `cargo bench --bench scale_tier7_11 --features wgpu-spirv`
//! - `cargo bench --bench scale_tier7_11 --features wgpu`
//!
//! Optional env filters:
//! - `SCALE_FILTER=tier7,tier8,tier9,tier10,tier11`
//! - `SCALE_PREC=f64` or `SCALE_PREC=f32`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    AinvConfig, AinvPreconditioner, AmgConfig, AmgPreconditioner, AmgSmootherKind,
    BatchedDenseMatrix, BlockSchurEliminator, BsrMatrix, CsrMatrix, CsrTransposePair, DenseMatrix,
    DeviceVec, Diag, EigJob, EigenTarget, EquilibrationConfig, EquilibrationMethod, GeevJob,
    GmresConfig, IckConfig, IckPreconditioner, IlukConfig, IlukPreconditioner, IterativeConfig,
    LobpcgConfig, Ordering, ParIc0Preconditioner, ParIlu0Preconditioner, ParIluApplyMode,
    ParIluConfig, PcgSolver, Preconditioner, RsvdConfig, SchurJob, Side, SpaiConfig, SpaiPattern,
    SpaiPreconditioner, SparseCholesky, SvdJob, Transpose, UpdateSign, Uplo, VariableBatchedMatrix,
    VbsrMatrix, axpy, bsr_spmm, cholupdate, cholupdate_rank_k, csr_bandwidth_and_profile,
    csr_permute_symmetric, csr_spmv, equilibrate_csr, gees, geev, gehrd, gelsd, gemm_vbatched,
    geqp3, geqrf, geqrf_vbatched, gesvd_strided_batched, getrf_vbatched, gmres_solve, lobpcg_solve,
    multicolor_order, nrm2, ormqr, pcg_solve, potrf, potrf_vbatched, qr_insert_col, qrupdate_rank1,
    rcm_order_csr, rsvd_csr_pair, rsvd_dense, syevd_strided_batched, sytrf, sytrs, trsm_vbatched,
    vbsr_spmv, vbsr_spmv_op,
};
#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
use libresparse::{
    LdltConfig, RefinementConfig, SparseLdlt, SparseLu, SparseLuConfig,
    mixed_precision_gmres_ir_refine, mixed_precision_sparse_ldlt_solve,
    mixed_precision_sparse_lu_solve,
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

fn cleanup<R: Runtime>(client: &ComputeClient<R>) {
    sync_device(client);
    client.memory_cleanup();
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

fn want_section(name: &str) -> bool {
    match std::env::var("SCALE_FILTER") {
        Ok(f) if !f.trim().is_empty() => f
            .split(',')
            .any(|tok| tok.trim().eq_ignore_ascii_case(name)),
        _ => true,
    }
}

fn want_prec(prec: &str) -> bool {
    match std::env::var("SCALE_PREC") {
        Ok(p) if !p.trim().is_empty() => p
            .split(',')
            .any(|tok| tok.trim().eq_ignore_ascii_case(prec)),
        _ => true,
    }
}

// ============================================================================
// Common Matrix Builders (identical to CUDA baseline)
// ============================================================================

fn build_poisson_2d_host<F: BenchFloat>(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    let neg_one = F::from_f64_lossy(-1.0);
    let four = F::from_f64_lossy(4.0);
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
            vals.push(four);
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

fn build_poisson_2d<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
) -> CsrMatrix<R, F> {
    let (n, rp, ci, vals) = build_poisson_2d_host::<F>(g);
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
    let neg_one = F::from_f64_lossy(-1.0);
    let six = F::from_f64_lossy(6.0);
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let u = z * g2 + y * g + x;
                if z > 0 {
                    ci.push((u - g2) as i32);
                    vals.push(neg_one);
                }
                if y > 0 {
                    ci.push((u - g) as i32);
                    vals.push(neg_one);
                }
                if x > 0 {
                    ci.push((u - 1) as i32);
                    vals.push(neg_one);
                }
                ci.push(u as i32);
                vals.push(six);
                if x + 1 < g {
                    ci.push((u + 1) as i32);
                    vals.push(neg_one);
                }
                if y + 1 < g {
                    ci.push((u + g) as i32);
                    vals.push(neg_one);
                }
                if z + 1 < g {
                    ci.push((u + g2) as i32);
                    vals.push(neg_one);
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_conv_diff_2d_upwind<R: Runtime, F: BenchFloat>(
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
    let w = F::from_f64_lossy(-1.0 - cx.max(0.0));
    let e = F::from_f64_lossy(-1.0 - (-cx).max(0.0));
    let s = F::from_f64_lossy(-1.0 - cy.max(0.0));
    let no = F::from_f64_lossy(-1.0 - (-cy).max(0.0));
    let d = F::from_f64_lossy(4.0 + cx.abs() + cy.abs());
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(s);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(w);
            }
            ci.push(u as i32);
            vals.push(d);
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(e);
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(no);
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

fn build_conv_diff_3d_upwind<R: Runtime, F: BenchFloat>(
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
    let w = F::from_f64_lossy(-1.0 - cx.max(0.0));
    let e = F::from_f64_lossy(-1.0 - (-cx).max(0.0));
    let s = F::from_f64_lossy(-1.0 - cy.max(0.0));
    let no = F::from_f64_lossy(-1.0 - (-cy).max(0.0));
    let b = F::from_f64_lossy(-1.0 - cz.max(0.0));
    let t = F::from_f64_lossy(-1.0 - (-cz).max(0.0));
    let d = F::from_f64_lossy(6.0 + cx.abs() + cy.abs() + cz.abs());
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let u = z * g2 + y * g + x;
                if z > 0 {
                    ci.push((u - g2) as i32);
                    vals.push(b);
                }
                if y > 0 {
                    ci.push((u - g) as i32);
                    vals.push(s);
                }
                if x > 0 {
                    ci.push((u - 1) as i32);
                    vals.push(w);
                }
                ci.push(u as i32);
                vals.push(d);
                if x + 1 < g {
                    ci.push((u + 1) as i32);
                    vals.push(e);
                }
                if y + 1 < g {
                    ci.push((u + g) as i32);
                    vals.push(no);
                }
                if z + 1 < g {
                    ci.push((u + g2) as i32);
                    vals.push(t);
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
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

// ============================================================================
// Section 1 — Tier 7 Scale (BA-2000x100K, geqp3 4096^2, gelsd 4096x2048, IR)
// ============================================================================

struct BaProblem<F> {
    cam_sizes: Vec<usize>,
    pt_sizes: Vec<usize>,
    e_rp: Vec<i32>,
    e_ci: Vec<i32>,
    e_vals: Vec<F>,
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
                b_ci.push((r0 + c) as i32);
                b_csr_vals.push(F::from_f64_lossy(blk[r * rs + c]));
            }
            b_rp.push(b_ci.len() as i32);
        }
        r0 += rs;
        seed += (rs * rs) as u64;
    }

    let mut c_flat = Vec::with_capacity(num_pts * 9);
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
        b_rp,
        b_ci,
        b_csr_vals,
        c_flat,
    }
}

fn make_dense_ls_host<F: BenchFloat>(m: usize, n: usize, seed_base: u64) -> Vec<F> {
    let mut a = vec![F::from_f64_lossy(0.0); m * n];
    for c in 0..n {
        let scale = 1.0 / (1.0 + 0.005 * (c as f64));
        for r in 0..m {
            let mut v = scale * det_val(seed_base + (c * m + r) as u64);
            if r == c {
                v += 3.0;
            }
            a[r + c * m] = F::from_f64_lossy(v);
        }
    }
    a
}

fn bench_tier7_scale<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n=== [SCALE Tier 7] Out-of-L2 Bundle Adjustment & Rank-Revealing LS ({}) ===",
        F::NAME
    );
    let elem_bytes = size_of::<F>() as f64;

    // 1a. BA-2000x100K (15,000 x 300,000, 27.0M nnz)
    {
        let cams = 2000usize;
        let pts = 100_000usize;
        let obs = 12usize;
        let ba = build_ba_problem::<F>(cams, pts, obs);
        let e = VbsrMatrix::from_host(
            client,
            &ba.cam_sizes,
            &ba.pt_sizes,
            &ba.e_rp,
            &ba.e_ci,
            &ba.e_vals,
        )
        .unwrap();
        let n_b = e.nrows();
        let n_c = e.ncols();
        let nnz = e.nnz_values();

        let x_c = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(1.0); n_c]);
        let x_b = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(1.0); n_b]);
        let mut y_b = DeviceVec::zeros(client, n_b);
        let mut y_c = DeviceVec::zeros(client, n_c);
        let one = F::from_f64_lossy(1.0);
        let zero = F::from_f64_lossy(0.0);

        vbsr_spmv(client, one, &e, &x_c, zero, &mut y_b).unwrap();
        vbsr_spmv_op(client, Transpose::Trans, one, &e, &x_b, zero, &mut y_c).unwrap();
        sync_device(client);

        let mut s_nt = Vec::new();
        let mut s_t = Vec::new();
        for _ in 0..7 {
            let t0 = Instant::now();
            vbsr_spmv(client, one, &e, &x_c, zero, &mut y_b).unwrap();
            sync_device(client);
            s_nt.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            vbsr_spmv_op(client, Transpose::Trans, one, &e, &x_b, zero, &mut y_c).unwrap();
            sync_device(client);
            s_t.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        let m_nt = median_ms(s_nt);
        let m_t = median_ms(s_t);
        let bytes = (nnz as f64 + (n_b + n_c) as f64) * elem_bytes;
        println!(
            "[T7 BA-2000x100K {}] vbsr_spmv ({n_b}x{n_c}, {nnz} nnz): NoTrans={m_nt:.3} ms ({:.1} GB/s) | Trans={m_t:.3} ms ({:.1} GB/s)",
            F::NAME,
            bytes / (m_nt * 1e-3) / 1e9,
            bytes / (m_t * 1e-3) / 1e9,
        );

        let mut elim = BlockSchurEliminator::analyze(client, &e).unwrap();
        let b_csr =
            CsrMatrix::from_host(client, n_b, n_b, &ba.b_rp, &ba.b_ci, &ba.b_csr_vals).unwrap();
        let c_dev = DeviceVec::from_slice(client, &ba.c_flat);
        let g_b = make_rhs::<R, F>(client, n_b, 100);
        let g_c = make_rhs::<R, F>(client, n_c, 5000);
        let mut rhs_s = DeviceVec::zeros(client, n_b);
        let csr_plan = elim
            .build_csr_plan(client, Some((&ba.b_rp, &ba.b_ci)))
            .unwrap();
        let mut s_csr = csr_plan.allocate_schur_csr::<F>(client).unwrap();

        // Warmup
        elim.factorize_c(client, &c_dev, &e).unwrap();
        elim.eliminate_rhs(client, &e, &g_b, &g_c, &mut rhs_s)
            .unwrap();
        elim.eliminate_csr(client, &csr_plan, Some(&b_csr), &mut s_csr)
            .unwrap();
        sync_device(client);

        let mut s_fac = Vec::new();
        let mut s_elim = Vec::new();
        for _ in 0..5 {
            let t0 = Instant::now();
            elim.factorize_c(client, &c_dev, &e).unwrap();
            elim.eliminate_rhs(client, &e, &g_b, &g_c, &mut rhs_s)
                .unwrap();
            sync_device(client);
            s_fac.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            elim.eliminate_csr(client, &csr_plan, Some(&b_csr), &mut s_csr)
                .unwrap();
            sync_device(client);
            s_elim.push(t1.elapsed().as_secs_f64() * 1e3);
        }

        // Sparse Schur solve
        let mut chol =
            SparseCholesky::analyze_csr(client, &s_csr, Ordering::NestedDissection).unwrap();
        let mut x_b_sp = DeviceVec::zeros(client, n_b);
        chol.factorize(client, &s_csr).unwrap();
        chol.solve(client, &rhs_s, &mut x_b_sp).unwrap();
        sync_device(client);
        let mut s_solve = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            chol.factorize(client, &s_csr).unwrap();
            chol.solve(client, &rhs_s, &mut x_b_sp).unwrap();
            sync_device(client);
            s_solve.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        // Iterative Schur (matrix-free PCG)
        let it_tol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
        let it_cfg = IterativeConfig {
            max_iters: 20,
            rtol: it_tol,
            atol: 0.0,
            check_interval: 1,
        };
        let mut x_it = DeviceVec::zeros(client, n_b);
        let schur_op = elim.as_linear_operator(client, &b_csr, &e);
        let jac_s = libresparse::JacobiPreconditioner::from_csr(client, &b_csr).unwrap();
        let _ = pcg_solve(client, &schur_op, &jac_s, &rhs_s, &mut x_it, &it_cfg).unwrap();
        sync_device(client);
        let mut s_it = Vec::new();
        let mut it_cnt = 0usize;
        for _ in 0..3 {
            let mut xr = DeviceVec::zeros(client, n_b);
            sync_device(client);
            let t0 = Instant::now();
            let rep = pcg_solve(client, &schur_op, &jac_s, &rhs_s, &mut xr, &it_cfg).unwrap();
            sync_device(client);
            s_it.push(t0.elapsed().as_secs_f64() * 1e3);
            it_cnt = rep.iterations;
        }

        println!(
            "[T7 BA-2000x100K {}] Schur (S nnz={}): fac_c+rhs={:.2} ms | elim_csr={:.2} ms | SPARSE_SCHUR={:.2} ms | ITER_SCHUR={:.2} ms ({it_cnt} it)",
            F::NAME,
            s_csr.nnz(),
            median_ms(s_fac),
            median_ms(s_elim),
            median_ms(s_solve),
            median_ms(s_it),
        );
    }
    cleanup(client);

    // 1b. Large geqp3 (4096x4096) & gelsd (4096x2048)
    {
        let (m, n) = (4096usize, 4096usize);
        let a_h = make_dense_ls_host::<F>(m, n, 42);
        let a_orig = DenseMatrix::from_col_major(client, m, n, &a_h).unwrap();
        let mut a_w = a_orig.clone_device(client);
        let _ = geqp3(client, &mut a_w).unwrap();
        sync_device(client);
        let mut s_qp3 = Vec::new();
        for _ in 0..2 {
            let mut a_d = a_orig.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            let _ = geqp3(client, &mut a_d).unwrap();
            sync_device(client);
            s_qp3.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let m_qp3 = median_ms(s_qp3);
        let flops = 2.0 * (m as f64) * (n as f64) * (n as f64) - (2.0 / 3.0) * (n as f64).powi(3);
        println!(
            "[T7 geqp3 4096x4096 {}] {m_qp3:.2} ms ({:.1} GF/s)",
            F::NAME,
            flops / (m_qp3 * 1e-3) / 1e9,
        );
    }
    cleanup(client);

    {
        let (m, n) = (4096usize, 2048usize);
        let a_h = make_dense_ls_host::<F>(m, n, 77);
        let b_h: Vec<F> = (0..m)
            .map(|i| F::from_f64_lossy(det_val(900 + i as u64)))
            .collect();
        let a_dev = DenseMatrix::from_col_major(client, m, n, &a_h).unwrap();
        let b_dev = DeviceVec::from_slice(client, &b_h);
        let _ = gelsd(client, &a_dev, &b_dev, Some(-1.0)).unwrap();
        sync_device(client);
        let mut s_sd = Vec::new();
        for _ in 0..2 {
            sync_device(client);
            let t0 = Instant::now();
            let _ = gelsd(client, &a_dev, &b_dev, Some(-1.0)).unwrap();
            sync_device(client);
            s_sd.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("[T7 gelsd 4096x2048 {}] {:.2} ms", F::NAME, median_ms(s_sd));
    }
    cleanup(client);
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn build_indefinite_2d_f64(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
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
                vals.push(-0.6);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(-0.6);
            }
            let sign = if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
            ci.push(u as i32);
            vals.push(sign * 3.5);
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(-0.6);
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(-0.6);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn build_indefinite_3d_f64(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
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
                    vals.push(-0.5);
                }
                if y > 0 {
                    ci.push(idx(x, y - 1, z) as i32);
                    vals.push(-0.5);
                }
                if x > 0 {
                    ci.push(idx(x - 1, y, z) as i32);
                    vals.push(-0.5);
                }
                let sign = if (x + y + z) % 2 == 0 { 1.0 } else { -1.0 };
                ci.push(idx(x, y, z) as i32);
                vals.push(sign * 4.5);
                if x + 1 < g {
                    ci.push(idx(x + 1, y, z) as i32);
                    vals.push(-0.5);
                }
                if y + 1 < g {
                    ci.push(idx(x, y + 1, z) as i32);
                    vals.push(-0.5);
                }
                if z + 1 < g {
                    ci.push(idx(x, y, z + 1) as i32);
                    vals.push(-0.5);
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn build_cd_2d_ir_f64(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    let (bx, by): (f64, f64) = (0.3, -0.2);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(-1.0 - by);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(-1.0 - bx);
            }
            ci.push(u as i32);
            vals.push(4.2 + bx.abs() + by.abs());
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(-1.0 + bx);
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(-1.0 + by);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn build_cd_3d_ir_f64(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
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
                    vals.push(-1.2);
                }
                if y > 0 {
                    ci.push(idx(x, y - 1, z) as i32);
                    vals.push(-1.1);
                }
                if x > 0 {
                    ci.push(idx(x - 1, y, z) as i32);
                    vals.push(-1.3);
                }
                ci.push(idx(x, y, z) as i32);
                vals.push(7.2);
                if x + 1 < g {
                    ci.push(idx(x + 1, y, z) as i32);
                    vals.push(-0.7);
                }
                if y + 1 < g {
                    ci.push(idx(x, y + 1, z) as i32);
                    vals.push(-0.9);
                }
                if z + 1 < g {
                    ci.push(idx(x, y, z + 1) as i32);
                    vals.push(-0.8);
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn bench_tier7_ir_scale<R: Runtime>(client: &ComputeClient<R>) {
    println!("\n=== [SCALE Tier 7 IR] Large Sparse Mixed-Precision IR (f32 -> f64) ===");
    let rcfg = RefinementConfig::default();

    for &(label, is_3d, g) in &[
        ("2D indef 512^2", false, 512usize),
        ("3D indef 32^3 ", true, 32usize),
    ] {
        let (ni, rp, ci, vals) = if is_3d {
            build_indefinite_3d_f64(g)
        } else {
            build_indefinite_2d_f64(g)
        };
        let a = CsrMatrix::from_host(client, ni, ni, &rp, &ci, &vals).unwrap();
        let b = DeviceVec::from_slice(
            client,
            &(0..ni).map(|i| det_val(i as u64 + 41)).collect::<Vec<_>>(),
        );
        let ord = Ordering::NestedDissection;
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
            s64.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            let rep =
                mixed_precision_sparse_ldlt_solve(client, &a, &mut ldlt32, &b, &mut xmp, &rcfg)
                    .unwrap();
            sync_device(client);
            smp.push(t1.elapsed().as_secs_f64() * 1e3);
            iters = rep.iterations;
        }
        let m64 = median_ms(s64);
        let mmp = median_ms(smp);
        println!(
            "[T7 IR SparseLdlt {label} n={ni:6}] f64={m64:7.2} ms | IR={mmp:7.2} ms ({:.2}x, {iters} it)",
            m64 / mmp,
        );
        drop(ldlt64);
        drop(ldlt32);
        cleanup(client);
    }

    for &(label, is_3d, g) in &[
        ("2D CD 512^2   ", false, 512usize),
        ("3D CD 32^3    ", true, 32usize),
    ] {
        let (nu, rp, ci, vals) = if is_3d {
            build_cd_3d_ir_f64(g)
        } else {
            build_cd_2d_ir_f64(g)
        };
        let a = CsrMatrix::from_host(client, nu, nu, &rp, &ci, &vals).unwrap();
        let b = DeviceVec::from_slice(
            client,
            &(0..nu).map(|i| det_val(i as u64 + 41)).collect::<Vec<_>>(),
        );
        let cfg_lu = SparseLuConfig {
            ordering: Ordering::NestedDissection,
            ..Default::default()
        };
        let mut slu64 =
            SparseLu::<R, f64>::analyze_with_config(client, nu, &rp, &ci, &cfg_lu).unwrap();
        let mut slu32 =
            SparseLu::<R, f32>::analyze_with_config(client, nu, &rp, &ci, &cfg_lu).unwrap();
        let mut x64 = DeviceVec::zeros(client, nu);
        let mut xmp = DeviceVec::zeros(client, nu);
        let mut xgir = DeviceVec::zeros(client, nu);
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
            s64.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            let rep = mixed_precision_sparse_lu_solve(client, &a, &mut slu32, &b, &mut xmp, &rcfg)
                .unwrap();
            sync_device(client);
            smp.push(t1.elapsed().as_secs_f64() * 1e3);
            iters = rep.iterations;

            let t2 = Instant::now();
            let _ = mixed_precision_gmres_ir_refine(client, &a, &mut slu32, &b, &mut xgir, &rcfg)
                .unwrap();
            sync_device(client);
            sgir.push(t2.elapsed().as_secs_f64() * 1e3);
        }
        let m64 = median_ms(s64);
        let mmp = median_ms(smp);
        let mgir = median_ms(sgir);
        println!(
            "[T7 IR SparseLu   {label} n={nu:6}] f64={m64:7.2} ms | IR={mmp:7.2} ms ({:.2}x, {iters} it) | GMRES-IR ref={mgir:5.2} ms",
            m64 / mmp,
        );
        drop(slu64);
        drop(slu32);
        cleanup(client);
    }
}

// ============================================================================
// Section 2 — Tier 8 Scale (BSR SpMM 512^2, SA-AMG 2D 1024^2 & 3D 80^3)
// ============================================================================

fn build_block_2d_spd<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    g: usize,
    b: usize,
) -> BsrMatrix<R, F> {
    let mb = g * g;
    let b2 = b * b;
    let mut k_off = vec![F::from_f64_lossy(0.0); b2];
    let mut k_diag = vec![F::from_f64_lossy(0.0); b2];
    for r in 0..b {
        for c in 0..b {
            k_off[r * b + c] = if r == c {
                F::from_f64_lossy(-1.0)
            } else {
                F::from_f64_lossy(-0.08 / (b as f64))
            };
            k_diag[r * b + c] = if r == c {
                F::from_f64_lossy(4.5 + 0.1 * (r as f64))
            } else {
                F::from_f64_lossy(0.25 / (b as f64))
            };
        }
    }
    let mut rp = Vec::with_capacity(mb + 1);
    let mut ci = Vec::with_capacity(5 * mb);
    let mut vals = Vec::with_capacity(5 * mb * b2);
    rp.push(0i32);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.extend_from_slice(&k_off);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.extend_from_slice(&k_off);
            }
            ci.push(u as i32);
            vals.extend_from_slice(&k_diag);
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.extend_from_slice(&k_off);
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.extend_from_slice(&k_off);
            }
            rp.push(ci.len() as i32);
        }
    }
    BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap()
}

fn bench_tier8_scale<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n=== [SCALE Tier 8] Out-of-L2 BSR SpMM (512^2) & 1M-DOF SA-AMG ({}) ===",
        F::NAME
    );

    // 2a. BSR SpMM on 512x512 block grid (262,144 block rows, 1.31M blocks)
    let g_bsr = 512usize;
    for b in [3usize, 4usize] {
        let a = build_block_2d_spd::<R, F>(client, g_bsr, b);
        let n = a.nrows();
        let nnz_scalar = a.nnzb() * b * b;
        for nrhs in [8usize, 32usize] {
            let b_h: Vec<F> = (0..(n * nrhs))
                .map(|i| F::from_f64_lossy(det_val(10_000 + i as u64)))
                .collect();
            let b_mat = DenseMatrix::from_col_major(client, n, nrhs, &b_h).unwrap();
            let mut c_mat = DenseMatrix::zeros(client, n, nrhs);
            bsr_spmm(
                client,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &a,
                &b_mat,
                F::from_f64_lossy(0.0),
                &mut c_mat,
            )
            .unwrap();
            sync_device(client);
            let mut samples = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                bsr_spmm(
                    client,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    &b_mat,
                    F::from_f64_lossy(0.0),
                    &mut c_mat,
                )
                .unwrap();
                sync_device(client);
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let ms = median_ms(samples);
            let flops = 2.0 * (nnz_scalar as f64) * (nrhs as f64);
            println!(
                "[T8 bsr_spmm 512^2 b={b} nrhs={nrhs:>2} {}] nnz={nnz_scalar:>8} | {ms:>6.3} ms ({:>6.1} GF/s)",
                F::NAME,
                flops / (ms * 1e-3) / 1e9,
            );
        }
        drop(a);
        cleanup(client);
    }

    // 2b. SA-AMG + PCG on 2D Poisson 1024^2 (1,048,576 DOFs) & 3D Poisson 80^3 (512,000 DOFs)
    let rtol = if F::is_f64() { 1.0e-8 } else { 1.0e-5 };
    let it_cfg = IterativeConfig {
        max_iters: 200,
        rtol,
        atol: 0.0,
        check_interval: 1,
    };

    for &(label, is_3d, g) in &[
        ("2D 1024^2", false, 1024usize),
        ("3D 80^3  ", true, 80usize),
    ] {
        let a = if is_3d {
            build_poisson_3d::<R, F>(client, g)
        } else {
            build_poisson_2d::<R, F>(client, g)
        };
        let n = a.nrows();
        let b = make_rhs::<R, F>(client, n, 42);
        let cfg = AmgConfig {
            smoother: AmgSmootherKind::Chebyshev {
                degree: 2,
                lower_ratio: 0.08,
            },
            ..Default::default()
        };

        // Warmup setup + solve
        let mut amg = AmgPreconditioner::from_csr_with_config(client, &a, cfg).unwrap();
        let mut pcg = PcgSolver::new(client, n);
        let mut x = DeviceVec::zeros(client, n);
        let _ = pcg.solve(client, &a, &amg, &b, &mut x, &it_cfg).unwrap();
        sync_device(client);

        let mut s_setup = Vec::new();
        let mut s_refac = Vec::new();
        let mut s_solve = Vec::new();
        let mut iters = 0usize;
        let mut rel = 0.0f64;
        for _ in 0..3 {
            let t0 = Instant::now();
            amg = AmgPreconditioner::from_csr_with_config(client, &a, cfg).unwrap();
            sync_device(client);
            s_setup.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            amg.refactorize(client, &a).unwrap();
            sync_device(client);
            s_refac.push(t1.elapsed().as_secs_f64() * 1e3);

            x = DeviceVec::zeros(client, n);
            sync_device(client);
            let t2 = Instant::now();
            let rep = pcg.solve(client, &a, &amg, &b, &mut x, &it_cfg).unwrap();
            sync_device(client);
            s_solve.push(t2.elapsed().as_secs_f64() * 1e3);
            iters = rep.iterations;
            rel = rep.relative_residual;
        }
        println!(
            "[T8 SA-AMG {label} (n={n:>7}) {}] lvls={} oc={:.2} | setup={:>6.2} ms | refac={:>6.2} ms | PCG={:>6.2} ms ({iters:>2} it, rel={rel:.1e})",
            F::NAME,
            amg.num_levels(),
            amg.stats().operator_complexity,
            median_ms(s_setup),
            median_ms(s_refac),
            median_ms(s_solve),
        );
        drop(amg);
        drop(pcg);
        drop(a);
        cleanup(client);
    }
}

// ============================================================================
// Section 3 — Tier 9 Scale (LOBPCG 1024^2 / 64^3, rSVD 500Kx100K & 8192x4096)
// ============================================================================

fn build_sparse_rsvd_matrix<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    m: usize,
    n: usize,
    nnz_per_row: usize,
) -> CsrMatrix<R, F> {
    let mut rp = Vec::with_capacity(m + 1);
    let mut ci = Vec::with_capacity(m * nnz_per_row);
    let mut vals = Vec::with_capacity(m * nnz_per_row);
    rp.push(0i32);
    let mut row_cols = Vec::with_capacity(nnz_per_row);
    for i in 0..m {
        row_cols.clear();
        let mut s = (i as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(17);
        while row_cols.len() < nnz_per_row {
            s = splitmix64(s);
            let c = (s as usize) % n;
            if !row_cols.contains(&c) {
                row_cols.push(c);
            }
        }
        row_cols.sort_unstable();
        let phase_i = (i as f64) * 0.0013;
        for (idx, &c) in row_cols.iter().enumerate() {
            let phase_c = (c as f64) * 0.0029;
            let low_rank = phase_i.sin() * phase_c.cos()
                + 0.6 * (2.0 * phase_i).cos() * (2.0 * phase_c).sin()
                + 0.35 * (3.0 * phase_i).sin() * (3.0 * phase_c).sin()
                + 0.2 * (5.0 * phase_i).cos() * (5.0 * phase_c).cos();
            let noise = 0.05 * det_val(((i * nnz_per_row + idx) as u64).wrapping_add(101));
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(low_rank + noise));
        }
        rp.push(ci.len() as i32);
    }
    CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap()
}

fn build_dense_rsvd_matrix<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    m: usize,
    n: usize,
) -> DenseMatrix<R, F> {
    let mut data = vec![F::from_f64_lossy(0.0); m * n];
    let r = 12usize;
    let mut u_fac = vec![0.0f64; m * r];
    let mut v_fac = vec![0.0f64; n * r];
    for p in 0..r {
        let sigma = 20.0 * 0.75f64.powi(p as i32);
        let scale = sigma / ((m * n) as f64).powf(0.25);
        for i in 0..m {
            u_fac[i + p * m] = scale * det_val(((p * m + i) as u64).wrapping_add(1));
        }
        for j in 0..n {
            v_fac[j + p * n] = det_val(((p * n + j) as u64).wrapping_add(500_000));
        }
    }
    for j in 0..n {
        let col_off = j * m;
        for i in 0..m {
            let mut acc = 0.0f64;
            for p in 0..r {
                acc += u_fac[i + p * m] * v_fac[j + p * n];
            }
            acc += 0.01 * det_val(((col_off + i) as u64).wrapping_add(9_000_000));
            data[col_off + i] = F::from_f64_lossy(acc);
        }
    }
    DenseMatrix::from_col_major(client, m, n, &data).unwrap()
}

fn bench_tier9_scale<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n=== [SCALE Tier 9] Out-of-L2 LOBPCG+AMG & Large rSVD ({}) ===",
        F::NAME
    );

    // 3a. LOBPCG + SA-AMG on 2D 1024^2 (1.05M) & 3D 64^3 (262K)
    let eig_tol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    for &(label, is_3d, g) in &[
        ("3D 64^3  ", true, 64usize),
        ("2D 1024^2", false, 1024usize),
    ] {
        let a = if is_3d {
            build_poisson_3d::<R, F>(client, g)
        } else {
            build_poisson_2d::<R, F>(client, g)
        };
        let n = a.nrows();
        let t_s = Instant::now();
        let amg =
            AmgPreconditioner::from_csr_with_config(client, &a, AmgConfig::default()).unwrap();
        sync_device(client);
        let setup_ms = t_s.elapsed().as_secs_f64() * 1e3;

        let lcfg = LobpcgConfig {
            num_eigenvalues: 8,
            block_size: Some(10),
            target: EigenTarget::SmallestAlgebraic,
            tol: eig_tol,
            max_iter: 120,
            seed: 42,
            ..Default::default()
        };
        // Warmup
        let _ = lobpcg_solve(client, &a, &amg, &lcfg, None, None).unwrap();
        sync_device(client);
        let mut samples = Vec::new();
        let mut iters = 0usize;
        let mut max_res = 0.0f64;
        for _ in 0..2 {
            sync_device(client);
            let t0 = Instant::now();
            let res = lobpcg_solve(client, &a, &amg, &lcfg, None, None).unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64() * 1e3);
            iters = res.iterations;
            max_res = res.residual_norms.iter().copied().fold(0.0f64, f64::max);
        }
        println!(
            "[T9 LOBPCG+AMG {label} (n={n:>7}, k=8) {}] setup={setup_ms:>6.2} ms | solve={:>7.2} ms ({iters:>2} it, max_res={max_res:.1e})",
            F::NAME,
            median_ms(samples),
        );
        drop(amg);
        drop(a);
        cleanup(client);
    }

    // 3b. Sparse rSVD 500,000 x 100,000 (16 nnz/row, 8.0M nnz)
    {
        let (m, n) = (500_000usize, 100_000usize);
        let a = build_sparse_rsvd_matrix::<R, F>(client, m, n, 16);
        let pair = CsrTransposePair::new(client, a).unwrap();
        sync_device(client);
        for k in [16usize, 32usize] {
            let cfg = RsvdConfig {
                rank: k,
                oversampling: 10,
                power_iters: 2,
                seed: 99,
            };
            let _ = rsvd_csr_pair(client, &pair, &cfg).unwrap();
            sync_device(client);
            let mut samples = Vec::new();
            let mut s0 = 0.0f64;
            for _ in 0..3 {
                sync_device(client);
                let t0 = Instant::now();
                let res = rsvd_csr_pair(client, &pair, &cfg).unwrap();
                sync_device(client);
                let sv = res.singular_values.to_vec(client).unwrap();
                s0 = sv[0].to_f64_val();
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            println!(
                "[T9 rsvd_csr   500Kx100K (8.0M nnz, k={k:>2}) {}] {:>7.2} ms (sigma0={s0:.3})",
                F::NAME,
                median_ms(samples),
            );
        }
        drop(pair);
        cleanup(client);
    }

    // 3c. Dense rSVD 8192 x 4096 (256 MB f64 / 128 MB f32)
    {
        let (m, n) = (8192usize, 4096usize);
        let a = build_dense_rsvd_matrix::<R, F>(client, m, n);
        sync_device(client);
        for k in [16usize, 32usize] {
            let cfg = RsvdConfig {
                rank: k,
                oversampling: 10,
                power_iters: 2,
                seed: 99,
            };
            let _ = rsvd_dense(client, &a, &cfg).unwrap();
            sync_device(client);
            let mut samples = Vec::new();
            let mut s0 = 0.0f64;
            for _ in 0..5 {
                sync_device(client);
                let t0 = Instant::now();
                let res = rsvd_dense(client, &a, &cfg).unwrap();
                sync_device(client);
                let sv = res.singular_values.to_vec(client).unwrap();
                s0 = sv[0].to_f64_val();
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let ms = median_ms(samples);
            let l = k + 10;
            let flops = 6.0 * 2.0 * (m as f64) * (n as f64) * (l as f64);
            println!(
                "[T9 rsvd_dense 8192x4096 (k={k:>2}) {}] {:>7.2} ms ({:>6.1} GF/s, sigma0={s0:.3})",
                F::NAME,
                ms,
                flops / (ms * 1e-3) / 1e9,
            );
        }
        drop(a);
        cleanup(client);
    }
}

// ============================================================================
// Section 4 — Tier 10 Scale (Preconditioners at 512^2 / 64^3 / 1024^2 + Eq/RCM)
// ============================================================================

fn bench_t10_spd_grid<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    label: &str,
    a: &CsrMatrix<R, F>,
    full_suite: bool,
) {
    let n = a.nrows();
    let b = make_rhs::<R, F>(client, n, 1001);
    let rtol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    let pcg_cfg = IterativeConfig {
        max_iters: 2500,
        rtol,
        atol: 0.0,
        check_interval: 1,
    };
    let mut z = DeviceVec::<R, F>::zeros(client, n);

    macro_rules! run_spd {
        ($name:expr, $build:expr, $refac:expr) => {{
            let _ = ($build)();
            sync_device(client);
            let t_s = Instant::now();
            let mut pre = ($build)();
            sync_device(client);
            let setup_ms = t_s.elapsed().as_secs_f64() * 1e3;

            let refac_ms: Option<f64> = ($refac)(&mut pre);

            pre.apply(client, &b, &mut z).unwrap();
            sync_device(client);
            let mut apply_s = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                pre.apply(client, &b, &mut z).unwrap();
                sync_device(client);
                apply_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let mut x = DeviceVec::<R, F>::zeros(client, n);
            let _ = pcg_solve(client, a, &pre, &b, &mut x, &pcg_cfg).unwrap();
            sync_device(client);
            let mut solve_s = Vec::new();
            let mut iters = 0usize;
            for _ in 0..2 {
                x = DeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let rep = pcg_solve(client, a, &pre, &b, &mut x, &pcg_cfg).unwrap();
                sync_device(client);
                solve_s.push(t0.elapsed().as_secs_f64() * 1e3);
                iters = rep.iterations;
            }
            let rel = rel_residual(client, a, &x, &b);
            let ref_s = refac_ms
                .map(|m| format!("{m:6.3} ms"))
                .unwrap_or_else(|| "   n/a   ".to_string());
            println!(
                "[T10 SPD {label} {}] {:<20}: setup={setup_ms:>7.2} ms | refac={ref_s} | apply={:>6.3} ms | PCG={:>7.2} ms ({iters:>4} it, res={rel:.1e})",
                F::NAME,
                $name,
                median_ms(apply_s),
                median_ms(solve_s),
            );
            drop(pre);
            cleanup(client);
        }};
    }

    // 1. ParIc0 (nat, JacobiIter(4))
    let par_jac_cfg = ParIluConfig {
        sweeps: 5,
        apply_mode: ParIluApplyMode::JacobiIter { sweeps: 4 },
        diag_shift: 0.0,
        ordering: Ordering::Natural,
    };
    run_spd!(
        "ParIc0(nat,Jac4)",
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

    if full_suite {
        // 2. ParIc0 (MC, ExactSpTrsv)
        let (mc_perm, _) = multicolor_order(client, a).unwrap();
        let par_mc_cfg = ParIluConfig {
            sweeps: 5,
            apply_mode: ParIluApplyMode::ExactSpTrsv,
            diag_shift: 0.0,
            ordering: Ordering::Custom(mc_perm),
        };
        run_spd!(
            "ParIc0(MC,SpTrsv)",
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

        // 3. IC(1) (ParIC async)
        let ic1_cfg = IckConfig {
            fill_level: 1,
            ordering: Ordering::Natural,
            diag_shift: 0.0,
            use_par_factor: true,
            par_sweeps: 5,
        };
        run_spd!(
            "IC(1)(ParIC async)",
            || IckPreconditioner::from_csr_with_config(client, a, &ic1_cfg).unwrap(),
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
    }

    // 4. SPAI (A)
    let spai_cfg = SpaiConfig {
        pattern: SpaiPattern::SparsityOfA,
        regularization: 1.0e-12,
    };
    run_spd!(
        "SPAI(A)",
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

    if full_suite {
        // 5. SAINV (tau=0.05)
        let sainv_cfg = AinvConfig {
            drop_tol: 0.05,
            symmetric: true,
            ..Default::default()
        };
        run_spd!(
            "SAINV(tau=0.05)",
            || AinvPreconditioner::from_csr_with_config(client, a, &sainv_cfg).unwrap(),
            |_pre: &mut AinvPreconditioner<R, F>| None
        );
    }
}

fn bench_t10_ns_grid<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    label: &str,
    a: &CsrMatrix<R, F>,
) {
    let n = a.nrows();
    let b = make_rhs::<R, F>(client, n, 2002);
    let rtol = if F::is_f64() { 1.0e-8 } else { 1.0e-4 };
    let gmres_cfg = GmresConfig {
        restart: 30,
        max_iters: 1500,
        rtol,
        atol: 0.0,
        ..Default::default()
    };
    let mut z = DeviceVec::<R, F>::zeros(client, n);

    macro_rules! run_ns {
        ($name:expr, $build:expr, $refac:expr) => {{
            let _ = ($build)();
            sync_device(client);
            let t_s = Instant::now();
            let mut pre = ($build)();
            sync_device(client);
            let setup_ms = t_s.elapsed().as_secs_f64() * 1e3;

            let refac_ms: Option<f64> = ($refac)(&mut pre);

            pre.apply(client, &b, &mut z).unwrap();
            sync_device(client);
            let mut apply_s = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                pre.apply(client, &b, &mut z).unwrap();
                sync_device(client);
                apply_s.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let mut x = DeviceVec::<R, F>::zeros(client, n);
            let _ = gmres_solve(client, a, &pre, &b, &mut x, &gmres_cfg).unwrap();
            sync_device(client);
            let mut solve_s = Vec::new();
            let mut iters = 0usize;
            for _ in 0..2 {
                x = DeviceVec::<R, F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let rep = gmres_solve(client, a, &pre, &b, &mut x, &gmres_cfg).unwrap();
                sync_device(client);
                solve_s.push(t0.elapsed().as_secs_f64() * 1e3);
                iters = rep.iterations;
            }
            let rel = rel_residual(client, a, &x, &b);
            let ref_s = refac_ms
                .map(|m| format!("{m:6.3} ms"))
                .unwrap_or_else(|| "   n/a   ".to_string());
            println!(
                "[T10 NS  {label} {}] {:<20}: setup={setup_ms:>7.2} ms | refac={ref_s} | apply={:>6.3} ms | GMRES={:>7.2} ms ({iters:>4} it, res={rel:.1e})",
                F::NAME,
                $name,
                median_ms(apply_s),
                median_ms(solve_s),
            );
            drop(pre);
            cleanup(client);
        }};
    }

    let par_nat_cfg = ParIluConfig {
        sweeps: 5,
        apply_mode: ParIluApplyMode::ExactSpTrsv,
        diag_shift: 0.0,
        ordering: Ordering::Natural,
    };
    run_ns!(
        "ParIlu0(nat,SpTrsv)",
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
    run_ns!(
        "ParIlu0(MC,SpTrsv)",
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

    let ilu1_cfg = IlukConfig {
        fill_level: 1,
        ordering: Ordering::Natural,
        diag_shift: 0.0,
        use_par_factor: true,
        par_sweeps: 5,
    };
    run_ns!(
        "ILU(1)(ParILU async)",
        || IlukPreconditioner::from_csr_with_config(client, a, &ilu1_cfg).unwrap(),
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

    let spai_cfg = SpaiConfig {
        pattern: SpaiPattern::SparsityOfA,
        regularization: 1.0e-12,
    };
    run_ns!(
        "SPAI(A)",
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

    let ainv_cfg = AinvConfig {
        drop_tol: 0.05,
        symmetric: false,
        ..Default::default()
    };
    run_ns!(
        "AINV(tau=0.05)",
        || AinvPreconditioner::from_csr_with_config(client, a, &ainv_cfg).unwrap(),
        |_pre: &mut AinvPreconditioner<R, F>| None
    );
}

fn bench_tier10_scale<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n=== [SCALE Tier 10] Out-of-L2 Preconditioners, Equilibration & RCM ({}) ===",
        F::NAME
    );

    // 4a. SPD grids
    {
        let a = build_poisson_2d::<R, F>(client, 512);
        bench_t10_spd_grid(client, "2D-512^2 (262K)", &a, true);
        drop(a);
        cleanup(client);
    }
    {
        let a = build_poisson_3d::<R, F>(client, 64);
        bench_t10_spd_grid(client, "3D-64^3  (262K)", &a, true);
        drop(a);
        cleanup(client);
    }
    {
        let a = build_poisson_2d::<R, F>(client, 1024);
        bench_t10_spd_grid(client, "2D-1024^2(1.0M)", &a, false);
        drop(a);
        cleanup(client);
    }

    // 4b. Nonsymmetric grids
    {
        let a = build_conv_diff_2d_upwind::<R, F>(client, 512, 0.25, 0.15);
        bench_t10_ns_grid(client, "2D-512^2 (262K)", &a);
        drop(a);
        cleanup(client);
    }
    {
        let a = build_conv_diff_3d_upwind::<R, F>(client, 64, 0.25, 0.15, 0.10);
        bench_t10_ns_grid(client, "3D-64^3  (262K)", &a);
        drop(a);
        cleanup(client);
    }

    // 4c. Standalone GPU RuizInf Equilibration on 2D 1024^2 (1,048,576 rows, 5.24M nnz)
    {
        let (n, rp, ci, mut vals) = build_poisson_2d_host::<F>(1024);
        for r in 0..n {
            let rs = 10.0_f64.powf(-3.0 + 6.0 * (r as f64) / ((n - 1) as f64));
            for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                let c = ci[p] as usize;
                let cs = 10.0_f64.powf(2.0 - 4.0 * (c as f64) / ((n - 1) as f64));
                vals[p] = F::from_f64_lossy(vals[p].to_f64_val() * rs * cs);
            }
        }
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let eq_cfg = EquilibrationConfig {
            method: EquilibrationMethod::RuizInf,
            max_iters: 20,
            tol: 1.0e-3,
            symmetric: false,
        };
        let eq_w = equilibrate_csr(client, &a, &eq_cfg).unwrap();
        let _ = eq_w.scale_csr(client, &a).unwrap();
        sync_device(client);
        let mut s = Vec::new();
        let mut iters_done = 0usize;
        let mut max_imb = 0.0f64;
        for _ in 0..5 {
            let t0 = Instant::now();
            let eq = equilibrate_csr(client, &a, &eq_cfg).unwrap();
            let _scaled = eq.scale_csr(client, &a).unwrap();
            sync_device(client);
            s.push(t0.elapsed().as_secs_f64() * 1e3);
            iters_done = eq.iterations;
            max_imb = eq.max_row_imbalance.max(eq.max_col_imbalance);
        }
        println!(
            "[T10 EQ  2D-1024^2 (1.05M) {}] GPU RuizInf+scale: {:.3} ms ({iters_done} iters, imb={max_imb:.4})",
            F::NAME,
            median_ms(s),
        );
        drop(a);
        cleanup(client);
    }

    // 4d. RCM + GPU Symmetric Permute on scrambled 2D 512^2 (262,144 rows)
    {
        let a = build_poisson_2d::<R, F>(client, 512);
        let n = a.nrows();
        let mut scramble: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (splitmix64(9000 + i as u64) as usize) % (i + 1);
            scramble.swap(i, j);
        }
        let a_scr = csr_permute_symmetric(client, &a, &scramble).unwrap();
        let (srp, sci) = a_scr.pattern_to_host(client).unwrap();
        let (bw_before, prof_before) = csr_bandwidth_and_profile(n, &srp, &sci, None);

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
            "[T10 RCM 2D-512^2  (262K)  {}] rcm_order={:>6.2} ms | gpu_perm={:>5.2} ms | bw: {bw_before} -> {bw_after} ({:.1}x) | profile: {:.1}x",
            F::NAME,
            median_ms(rcm_s),
            median_ms(perm_s),
            (bw_before as f64) / (bw_after.max(1) as f64),
            (prof_before as f64) / (prof_after.max(1) as f64),
        );
        drop(a_rcm);
        drop(a_scr);
        drop(a);
        cleanup(client);
    }
}

// ============================================================================
// Section 5 — Tier 11 Scale (geev 1024/2048, sytrf/rank 4096/8192, vbat 10K & 2Kx(32..128), bspec 100Kx3..2Kx32)
// ============================================================================

fn make_nonsym_host<F: BenchFloat>(n: usize, seed_base: u64) -> Vec<F> {
    let inv_sq = 1.0 / (n as f64).sqrt();
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    for c in 0..n {
        for r in 0..n {
            let mut v = 0.4 * det_val(seed_base + (r * n + c) as u64) * inv_sq;
            if r == c {
                v += 1.5 + 0.01 * (r as f64);
            } else if r + 1 == c && (r % 2 == 0) {
                v += 0.6;
            } else if c + 1 == r && (c % 2 == 0) {
                v -= 0.6;
            }
            a[r + c * n] = F::from_f64_lossy(v);
        }
    }
    a
}

fn make_kkt_indefinite_host<F: BenchFloat>(n: usize, seed_base: u64) -> Vec<F> {
    let n_pos = (n * 6) / 10;
    let n_neg = n - n_pos;
    let inv_n = 1.0 / (n as f64);
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    for c in 0..n_pos {
        for r in c..n_pos {
            let v = if r == c {
                6.0 + 0.002 * (r as f64)
            } else {
                0.25 * det_val(seed_base + (r * n + c) as u64) * inv_n.sqrt()
            };
            let vf = F::from_f64_lossy(v);
            a[r + c * n] = vf;
            a[c + r * n] = vf;
        }
    }
    for r in 0..n_neg {
        for c in 0..n_pos {
            let v = if c == r {
                2.5
            } else {
                0.15 * det_val(seed_base + 1_000_000 + (r * n_pos + c) as u64) * inv_n.sqrt()
            };
            let vf = F::from_f64_lossy(v);
            a[(n_pos + r) + c * n] = vf;
            a[c + (n_pos + r) * n] = vf;
        }
    }
    for r in 0..(n_neg / 2) {
        let idx = n_pos + r;
        a[idx + idx * n] = F::from_f64_lossy(-0.25);
    }
    a
}

fn make_spd_host<F: BenchFloat>(n: usize, seed_base: u64) -> Vec<F> {
    let inv_sq = 1.0 / (n as f64).sqrt();
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    for c in 0..n {
        for r in c..n {
            let v = if r == c {
                (n as f64).sqrt() + 4.0 + 0.001 * (r as f64)
            } else {
                0.2 * det_val(seed_base + (r * n + c) as u64) * inv_sq
            };
            let vf = F::from_f64_lossy(v);
            a[r + c * n] = vf;
            a[c + r * n] = vf;
        }
    }
    a
}

fn bench_tier11_scale<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n=== [SCALE Tier 11] Out-of-L2 Dense Spectral, Bunch-Kaufman, Rank Updates & Batched ({}) ===",
        F::NAME
    );

    // 5a. Non-Symmetric Eigensolver & Real Schur at n = 1024 and n = 2048
    for &(n, reps, do_vectors) in &[(1024usize, 2usize, true), (2048usize, 1usize, false)] {
        let a_h = make_nonsym_host::<F>(n, 10_000 + n as u64 * 17);
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();

        // Warmup (include vector paths when timed so NVRTC/SPIR-V/WGSL JIT is excluded from samples)
        let _ = gehrd(client, &a_dev).unwrap();
        let _ = gees(client, &a_dev, SchurJob::SchurOnly).unwrap();
        if do_vectors {
            let _ = gees(client, &a_dev, SchurJob::SchurAndVectors).unwrap();
            let _ = geev(client, &a_dev, GeevJob::None, GeevJob::Compute).unwrap();
        }
        sync_device(client);

        let mut t_gehrd = Vec::new();
        let mut t_gees_only = Vec::new();
        let mut t_gees_vec = Vec::new();
        let mut t_geev_val = Vec::new();
        let mut t_geev_vr = Vec::new();

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = gehrd(client, &a_dev).unwrap();
            sync_device(client);
            t_gehrd.push(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            let _ = gees(client, &a_dev, SchurJob::SchurOnly).unwrap();
            sync_device(client);
            t_gees_only.push(t0.elapsed().as_secs_f64() * 1e3);

            if do_vectors {
                let t0 = Instant::now();
                let _ = gees(client, &a_dev, SchurJob::SchurAndVectors).unwrap();
                sync_device(client);
                t_gees_vec.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let t0 = Instant::now();
            let _ = geev(client, &a_dev, GeevJob::None, GeevJob::None).unwrap();
            sync_device(client);
            t_geev_val.push(t0.elapsed().as_secs_f64() * 1e3);

            if do_vectors {
                let t0 = Instant::now();
                let _ = geev(client, &a_dev, GeevJob::None, GeevJob::Compute).unwrap();
                sync_device(client);
                t_geev_vr.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        if do_vectors {
            println!(
                "[T11 GEEV n={n:>4} {}] gehrd={:>7.2} ms | gees(T)={:>7.2} ms | gees(T,Z)={:>7.2} ms | geev(val)={:>7.2} ms | geev(VR)={:>7.2} ms",
                F::NAME,
                median_ms(t_gehrd),
                median_ms(t_gees_only),
                median_ms(t_gees_vec),
                median_ms(t_geev_val),
                median_ms(t_geev_vr),
            );
        } else {
            println!(
                "[T11 GEEV n={n:>4} {}] gehrd={:>7.2} ms | gees(T)={:>7.2} ms | geev(val)={:>7.2} ms",
                F::NAME,
                median_ms(t_gehrd),
                median_ms(t_gees_only),
                median_ms(t_geev_val),
            );
        }
        drop(a_dev);
        cleanup(client);
    }

    // 5b. Dense Symmetric Indefinite Bunch-Kaufman (sytrf / sytrs, nrhs = 64) at n = 4096, 8192
    let nrhs = 64usize;
    for &(n, reps) in &[(4096usize, 3usize), (8192usize, 2usize)] {
        let a_h = make_kkt_indefinite_host::<F>(n, 20_000 + n as u64 * 31);
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
        let b_h: Vec<F> = (0..(n * nrhs))
            .map(|i| F::from_f64_lossy(det_val(25_000 + i as u64)))
            .collect();
        let b_dev = DenseMatrix::from_col_major(client, n, nrhs, &b_h).unwrap();

        // Warmup
        let mut fac_w = a_dev.clone_device(client);
        let mut piv_keep = sytrf(client, Uplo::Lower, &mut fac_w).unwrap();
        let mut x_w = b_dev.clone_device(client);
        sytrs(client, Uplo::Lower, &fac_w, &piv_keep, &mut x_w).unwrap();
        sync_device(client);

        let mut t_fac = Vec::new();
        let mut t_solve = Vec::new();
        let mut fac_keep = fac_w;
        for _ in 0..reps {
            let mut fac = a_dev.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            let piv = sytrf(client, Uplo::Lower, &mut fac).unwrap();
            sync_device(client);
            t_fac.push(t0.elapsed().as_secs_f64() * 1e3);
            fac_keep = fac;
            piv_keep = piv;
        }
        for _ in 0..reps {
            let mut x = b_dev.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            sytrs(client, Uplo::Lower, &fac_keep, &piv_keep, &mut x).unwrap();
            sync_device(client);
            t_solve.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let inrt = piv_keep.inertia();
        println!(
            "[T11 SYTRF n={n:>4} {}] sytrf={:>8.2} ms | sytrs(nrhs={nrhs})={:>6.2} ms | inertia=(+{}, -{}, 0={})",
            F::NAME,
            median_ms(t_fac),
            median_ms(t_solve),
            inrt.positive,
            inrt.negative,
            inrt.zero,
        );
        drop(fac_keep);
        drop(a_dev);
        drop(b_dev);
        cleanup(client);
    }

    // 5c. Low-Rank Cholesky & QR Updates vs Full Refactorization at n = 4096, 8192
    let rank_k = 8usize;
    for &(n, reps) in &[(4096usize, 3usize), (8192usize, 2usize)] {
        let a_h = make_spd_host::<F>(n, 30_000 + n as u64 * 13);
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
        let x_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(0.3 * det_val(31_000 + i as u64)))
            .collect();
        let x_dev = DeviceVec::from_slice(client, &x_h);
        let v_h: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(0.3 * det_val(32_000 + i as u64)))
            .collect();
        let v_dev = DeviceVec::from_slice(client, &v_h);
        let xk_h: Vec<F> = (0..(n * rank_k))
            .map(|i| F::from_f64_lossy(0.15 * det_val(33_000 + i as u64)))
            .collect();
        let xk_dev = DenseMatrix::from_col_major(client, n, rank_k, &xk_h).unwrap();

        // Phase A: Cholesky updates + potrf
        let mut l_base = a_dev.clone_device(client);
        potrf(client, &mut l_base).unwrap();
        {
            let mut l = l_base.clone_device(client);
            cholupdate(client, Uplo::Lower, &mut l, &x_dev, UpdateSign::Update).unwrap();
            let mut l2 = l_base.clone_device(client);
            cholupdate_rank_k(client, Uplo::Lower, &mut l2, &xk_dev, UpdateSign::Update).unwrap();
            let mut p = a_dev.clone_device(client);
            potrf(client, &mut p).unwrap();
            sync_device(client);
        }
        let mut t_chol1 = Vec::new();
        let mut t_cholk = Vec::new();
        let mut t_potrf = Vec::new();
        for _ in 0..reps {
            let mut l = l_base.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            cholupdate(client, Uplo::Lower, &mut l, &x_dev, UpdateSign::Update).unwrap();
            sync_device(client);
            t_chol1.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut l2 = l_base.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            cholupdate_rank_k(client, Uplo::Lower, &mut l2, &xk_dev, UpdateSign::Update).unwrap();
            sync_device(client);
            t_cholk.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut p = a_dev.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            potrf(client, &mut p).unwrap();
            sync_device(client);
            t_potrf.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        drop(l_base);
        cleanup(client);

        // Phase B: QR updates + geqrf
        let mut qr_work = a_dev.clone_device(client);
        let tau = geqrf(client, &mut qr_work).unwrap();
        let mut eye_h = vec![F::from_f64_lossy(0.0); n * n];
        for i in 0..n {
            eye_h[i + i * n] = F::from_f64_lossy(1.0);
        }
        let mut q_base = DenseMatrix::from_col_major(client, n, n, &eye_h).unwrap();
        drop(eye_h);
        ormqr(client, Transpose::NoTrans, &qr_work, &tau, &mut q_base).unwrap();
        let qr_h = qr_work.to_col_major_vec(client).unwrap();
        drop(qr_work);
        drop(tau);
        let mut r_h = vec![F::from_f64_lossy(0.0); n * n];
        for c in 0..n {
            for r in 0..=c {
                r_h[r + c * n] = qr_h[r + c * n];
            }
        }
        drop(qr_h);
        let r_base = DenseMatrix::from_col_major(client, n, n, &r_h).unwrap();
        drop(r_h);
        cleanup(client);

        {
            let mut q = q_base.clone_device(client);
            let mut r = r_base.clone_device(client);
            qrupdate_rank1(client, &mut q, &mut r, &x_dev, &v_dev).unwrap();
            let mut q2 = q_base.clone_device(client);
            let _ = qr_insert_col(client, &mut q2, &r_base, n / 2, &x_dev).unwrap();
            let mut g = a_dev.clone_device(client);
            let _ = geqrf(client, &mut g).unwrap();
            sync_device(client);
        }
        let mut t_qr1 = Vec::new();
        let mut t_qrins = Vec::new();
        let mut t_geqrf = Vec::new();
        for _ in 0..reps {
            let mut q = q_base.clone_device(client);
            let mut r = r_base.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            qrupdate_rank1(client, &mut q, &mut r, &x_dev, &v_dev).unwrap();
            sync_device(client);
            t_qr1.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut q2 = q_base.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            let _ = qr_insert_col(client, &mut q2, &r_base, n / 2, &x_dev).unwrap();
            sync_device(client);
            t_qrins.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut g = a_dev.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            let _ = geqrf(client, &mut g).unwrap();
            sync_device(client);
            t_geqrf.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        println!(
            "[T11 RANK  n={n:>4} {}] chol1={:>7.3} ms | chol_k8={:>7.3} ms | potrf={:>7.2} ms | qr_r1={:>7.2} ms | qr_ins={:>7.2} ms | geqrf={:>7.2} ms",
            F::NAME,
            median_ms(t_chol1),
            median_ms(t_cholk),
            median_ms(t_potrf),
            median_ms(t_qr1),
            median_ms(t_qrins),
            median_ms(t_geqrf),
        );
        drop(q_base);
        drop(r_base);
        drop(a_dev);
        cleanup(client);
    }

    // 5d. Scaled Variable-Size Batched BLAS/LAPACK
    let vbat_configs: [(&str, usize, [usize; 8], usize); 2] = [
        ("10000x(4..64) ", 10_000, [4, 8, 12, 16, 24, 32, 48, 64], 16),
        (
            "2000x(24..128)",
            2_000,
            [24, 32, 48, 64, 80, 96, 112, 128],
            32,
        ),
    ];
    for &(label, batch, table, nrhs_trsm) in &vbat_configs {
        let mut a_spd_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);
        let mut a_gen_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);
        let mut b_sq_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);
        let mut b_rhs_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);
        let mut c_sq_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);

        for bi in 0..batch {
            let s = table[bi % table.len()];
            a_spd_blocks.push((s, s, make_spd_host::<F>(s, 40_000 + bi as u64 * 131)));
            a_gen_blocks.push((s, s, make_nonsym_host::<F>(s, 50_000 + bi as u64 * 137)));
            b_sq_blocks.push((
                s,
                s,
                (0..(s * s))
                    .map(|i| F::from_f64_lossy(det_val(60_000 + (bi * 16384 + i) as u64)))
                    .collect(),
            ));
            b_rhs_blocks.push((
                s,
                nrhs_trsm,
                (0..(s * nrhs_trsm))
                    .map(|i| F::from_f64_lossy(det_val(70_000 + (bi * 4096 + i) as u64)))
                    .collect(),
            ));
            c_sq_blocks.push((s, s, vec![F::from_f64_lossy(0.0); s * s]));
        }

        fn as_refs<T>(v: &[(usize, usize, Vec<T>)]) -> Vec<(usize, usize, &[T])> {
            v.iter().map(|(r, c, d)| (*r, *c, d.as_slice())).collect()
        }
        let a_spd_v =
            VariableBatchedMatrix::from_host_blocks(client, &as_refs(&a_spd_blocks)).unwrap();
        let a_gen_v =
            VariableBatchedMatrix::from_host_blocks(client, &as_refs(&a_gen_blocks)).unwrap();
        let b_sq_v =
            VariableBatchedMatrix::from_host_blocks(client, &as_refs(&b_sq_blocks)).unwrap();
        let b_rhs_v =
            VariableBatchedMatrix::from_host_blocks(client, &as_refs(&b_rhs_blocks)).unwrap();
        let mut c_sq_v =
            VariableBatchedMatrix::from_host_blocks(client, &as_refs(&c_sq_blocks)).unwrap();
        drop(a_spd_blocks);
        drop(a_gen_blocks);
        drop(b_sq_blocks);
        drop(b_rhs_blocks);
        drop(c_sq_blocks);

        let mut l_spd_v = a_spd_v.clone_device(client);
        potrf_vbatched(client, Uplo::Lower, &mut l_spd_v).unwrap();

        // Warmup
        gemm_vbatched(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::from_f64_lossy(1.0),
            &a_gen_v,
            &b_sq_v,
            F::from_f64_lossy(0.0),
            &mut c_sq_v,
        )
        .unwrap();
        {
            let mut x = b_rhs_v.clone_device(client);
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::NonUnit,
                F::from_f64_lossy(1.0),
                &l_spd_v,
                &mut x,
            )
            .unwrap();
            let mut p = a_spd_v.clone_device(client);
            potrf_vbatched(client, Uplo::Lower, &mut p).unwrap();
            let mut lu = a_gen_v.clone_device(client);
            let _ = getrf_vbatched(client, &mut lu).unwrap();
            let mut qr = a_gen_v.clone_device(client);
            let _ = geqrf_vbatched(client, &mut qr).unwrap();
            sync_device(client);
        }

        let reps = 5usize;
        let mut t_gemm = Vec::new();
        let mut t_trsm = Vec::new();
        let mut t_potrf = Vec::new();
        let mut t_getrf = Vec::new();
        let mut t_geqrf = Vec::new();
        for _ in 0..reps {
            sync_device(client);
            let t0 = Instant::now();
            gemm_vbatched(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &a_gen_v,
                &b_sq_v,
                F::from_f64_lossy(0.0),
                &mut c_sq_v,
            )
            .unwrap();
            sync_device(client);
            t_gemm.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut x = b_rhs_v.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            trsm_vbatched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::NonUnit,
                F::from_f64_lossy(1.0),
                &l_spd_v,
                &mut x,
            )
            .unwrap();
            sync_device(client);
            t_trsm.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut p = a_spd_v.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            potrf_vbatched(client, Uplo::Lower, &mut p).unwrap();
            sync_device(client);
            t_potrf.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut lu = a_gen_v.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            let _ = getrf_vbatched(client, &mut lu).unwrap();
            sync_device(client);
            t_getrf.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut qr = a_gen_v.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            let _ = geqrf_vbatched(client, &mut qr).unwrap();
            sync_device(client);
            t_geqrf.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        println!(
            "[T11 VBAT {label} {}] gemm={:>7.3} ms | trsm={:>7.3} ms | potrf={:>7.3} ms | getrf={:>7.3} ms | geqrf={:>7.3} ms",
            F::NAME,
            median_ms(t_gemm),
            median_ms(t_trsm),
            median_ms(t_potrf),
            median_ms(t_getrf),
            median_ms(t_geqrf),
        );
        drop(a_spd_v);
        drop(a_gen_v);
        drop(b_sq_v);
        drop(b_rhs_v);
        drop(c_sq_v);
        drop(l_spd_v);
        cleanup(client);
    }

    // 5e. Large Strided-Batched Spectral Solvers
    for &(batch, n, reps) in &[
        (100_000usize, 3usize, 5usize),
        (32_768usize, 8usize, 5usize),
        (8_192usize, 16usize, 5usize),
        (2_048usize, 32usize, 5usize),
    ] {
        let mut sym_h = vec![F::from_f64_lossy(0.0); batch * n * n];
        let mut gen_h = vec![F::from_f64_lossy(0.0); batch * n * n];
        for bi in 0..batch {
            let base = bi * n * n;
            let spd = make_spd_host::<F>(n, 80_000 + bi as u64 * 97);
            let mat_g = make_nonsym_host::<F>(n, 90_000 + bi as u64 * 101);
            sym_h[base..base + n * n].copy_from_slice(&spd);
            gen_h[base..base + n * n].copy_from_slice(&mat_g);
        }
        let sym_dev = BatchedDenseMatrix::from_col_major(client, batch, n, n, &sym_h).unwrap();
        let gen_dev = BatchedDenseMatrix::from_col_major(client, batch, n, n, &gen_h).unwrap();
        drop(sym_h);
        drop(gen_h);

        let _ =
            syevd_strided_batched(client, Uplo::Lower, EigJob::ValuesAndVectors, &sym_dev).unwrap();
        let _ = gesvd_strided_batched(client, SvdJob::Thin, &gen_dev).unwrap();
        sync_device(client);

        let mut t_syev = Vec::new();
        let mut t_gesvd = Vec::new();
        for _ in 0..reps {
            sync_device(client);
            let t0 = Instant::now();
            let _ = syevd_strided_batched(client, Uplo::Lower, EigJob::ValuesAndVectors, &sym_dev)
                .unwrap();
            sync_device(client);
            t_syev.push(t0.elapsed().as_secs_f64() * 1e3);

            sync_device(client);
            let t0 = Instant::now();
            let _ = gesvd_strided_batched(client, SvdJob::Thin, &gen_dev).unwrap();
            sync_device(client);
            t_gesvd.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "[T11 BSPEC {batch:>6}x({n:>2}x{n:<2}) {}] syevd_batched={:>7.3} ms | gesvd_batched={:>7.3} ms",
            F::NAME,
            median_ms(t_syev),
            median_ms(t_gesvd),
        );
        drop(sym_dev);
        drop(gen_dev);
        cleanup(client);
    }
}

fn run_backend<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend_name: &str) {
    if !want_prec(F::NAME) {
        return;
    }
    println!("\n======================================================================");
    println!(
        "  Scaled Tiers 7-11 Benchmark — {backend_name} ({})",
        F::NAME
    );
    println!("======================================================================");

    if want_section("tier7") {
        bench_tier7_scale::<R, F>(client);
    }
    if want_section("tier8") {
        bench_tier8_scale::<R, F>(client);
    }
    if want_section("tier9") {
        bench_tier9_scale::<R, F>(client);
    }
    if want_section("tier10") {
        bench_tier10_scale::<R, F>(client);
    }
    if want_section("tier11") {
        bench_tier11_scale::<R, F>(client);
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0));
        run_backend::<cubecl::cuda::CudaRuntime, f64>(&client, "CUDA");
        if want_section("tier7") && want_prec("f64") {
            bench_tier7_ir_scale::<cubecl::cuda::CudaRuntime>(&client);
        }
        cleanup(&client);
        run_backend::<cubecl::cuda::CudaRuntime, f32>(&client, "CUDA");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let client = cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::DefaultDevice);
        run_backend::<cubecl::wgpu::WgpuRuntime, f64>(&client, "WGPU-SPIRV");
        if want_section("tier7") && want_prec("f64") {
            bench_tier7_ir_scale::<cubecl::wgpu::WgpuRuntime>(&client);
        }
        cleanup(&client);
        run_backend::<cubecl::wgpu::WgpuRuntime, f32>(&client, "WGPU-SPIRV");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let client = cubecl::wgpu::WgpuRuntime::client(&cubecl::wgpu::WgpuDevice::DefaultDevice);
        run_backend::<cubecl::wgpu::WgpuRuntime, f32>(&client, "WGPU-WGSL");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!(
            "Enable --features cuda, --features wgpu-spirv, or --features wgpu to run scale_tier7_11 benchmarks."
        );
    }
}
