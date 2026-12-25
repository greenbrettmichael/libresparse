//! Scaled-up GPU benchmark suite for `libresparse` (large out-of-L2 & compute-bound workloads).
//!
//! Benchmarks:
//! 1. Large Dense BLAS-3 (`gemm` & `syrk` at `n = 4096, 8192`)
//! 2. Large Dense Cholesky (`potrf`/`potrs`) & LU (`getrf`/`getrs`) at `n = 4096, 8192`
//! 3. Large Dense Householder QR (`geqrf` at `4096×4096` and `8192×2048`)
//! 4. Large Dense Spectral Decompositions (`syevd n=2048`, `gesvd 1024×1024` & `8192×512`)
//! 5. Out-of-L2 Sparse SpMV (`csr_spmv`, `csr_spmv_i64`, `bsr_spmv` up to 38M nnz / >300 MB)
//! 6. Large Sparse SpMM (`500² × 64`), `csr_geam` (`500²`), and `csr_spgemm` (`400²` & `50³`)
//! 7. Large Strided-Batched Dense (`65536×6×6`, `32768×9×9`, `4096×32×32`)
//! 8. Large Sparse Direct SPD Cholesky (`2D 500²`, `3D 32³`, `3D 40³` — AMD vs NestedDissection)
//! 9. Large Sparse Indefinite L D L^T (`2D Helmholtz 200²`, `3D Indefinite 24³`)
//! 10. Large Iterative Solvers (`Jacobi-PCG 1000²`, `IC(0)-PCG 400²`) & Mixed-Precision Refinement
//! 11. Large Mixed-Precision Iterative Refinement (`f32` factor + `f64` refine)
//! 12. Out-of-L2 BLAS-1 (`dot`, `axpy`, `scal`, `inf_norm`, `iamax`, `nrm2` at 16M–32M elems)
//! 13. Large Dense BLAS-2, TRSM, `ormqr`/`qr_solve_mat`, and Upper Cholesky (`n = 4096, 8192`)
//! 14. Large Radix Sort (`16M`, `32M`), `coo_to_csr` (`10M`, `20M`), & Standalone `csr_sptrsv`
//! 15. Large CSR/BSR Transpose, Trans-SpMV, `csr_gram` (`A^T A`), & LM Helpers
//! 16. Large Batched SYRK/TRSM, ILU(0), Block-Jacobi & Krylov (`cgnr`, `bicgstab`, `gmres`, `minres`)
//!
//! Run with:
//! - `cargo bench --bench scale --features cuda`
//! - `cargo bench --bench scale --features wgpu-spirv`
//! - `cargo bench --bench scale --features wgpu`

#![cfg_attr(
    not(any(
        feature = "cuda",
        feature = "hip",
        feature = "wgpu",
        all(feature = "metal-native", target_vendor = "apple")
    )),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::low_level::{DotScratch, dot_into_with_scratch};
use libresparse::{
    BatchedDenseMatrix, BlockJacobiPreconditioner, BsrMatrix, CsrGeamPlan, CsrMatrix, CsrMatrix64,
    CsrSpgemmPlan, CsrTransposePair, CsrTransposePlan, CsrTriangularAnalysis, DenseMatrix,
    DeviceScalar, DeviceVec, Diag, EigJob, GmresConfig, Ic0Preconditioner, IdentityPreconditioner,
    Ilu0Preconditioner, IterativeConfig, JacobiPreconditioner, Ordering, Preconditioner, Side,
    SparseCholesky, SparseLdlt, SvdJob, Transpose, Uplo, axpy, bicgstab_solve, bsr_spmv,
    bsr_spmv_op, bsr_transpose, cgnr_solve, coo_to_csr_device, csr_geam, csr_gram,
    csr_row_norms_sq, csr_scale_cols, csr_spgemm, csr_spmm, csr_spmv, csr_spmv_i64, csr_spmv_op,
    csr_sptrsv, csr_transpose, gemm, gemm_strided_batched, gemv, geqrf, gesvd, getrf_device_status,
    getrs, gmres_solve, iamax, inf_norm_into, minres_solve, nrm2_into, ormqr, pcg_solve,
    potrf_device_status, potrf_strided_batched_device_status, potrf_uplo_device_status, potrs,
    potrs_strided_batched, potrs_uplo, qr_solve_mat, radix_sort_u32_pairs_device, scal, syevd,
    syrk, syrk_strided_batched, trsm, trsm_strided_batched, trsv,
};

#[cfg(any(feature = "cuda", feature = "hip", feature = "wgpu-spirv"))]
use libresparse::{
    RefinementConfig, mixed_precision_dense_cholesky_solve, mixed_precision_sparse_cholesky_solve,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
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
    sync_device(client);
    let _ = client.memory_cleanup();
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

fn build_poisson_2d_i64<F: BenchFloat>(
    g: usize,
    diag_shift: f64,
) -> (usize, Vec<i64>, Vec<i64>, Vec<F>) {
    let n = g * g;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i64);
    let neg_one = F::from_f64_lossy(-1.0);
    let diag = F::from_f64_lossy(4.0 + diag_shift);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i64);
                vals.push(neg_one);
            }
            if x > 0 {
                ci.push((u - 1) as i64);
                vals.push(neg_one);
            }
            ci.push(u as i64);
            vals.push(diag);
            if x + 1 < g {
                ci.push((u + 1) as i64);
                vals.push(neg_one);
            }
            if y + 1 < g {
                ci.push((u + g) as i64);
                vals.push(neg_one);
            }
            rp.push(ci.len() as i64);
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

fn build_poisson_3d_i64<F: BenchFloat>(
    nx: usize,
    ny: usize,
    nz: usize,
    diag_shift: f64,
) -> (usize, Vec<i64>, Vec<i64>, Vec<F>) {
    let n = nx * ny * nz;
    let idx = |x: usize, y: usize, z: usize| x + nx * (y + ny * z);
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i64);
    let neg_one = F::from_f64_lossy(-1.0);
    let diag = F::from_f64_lossy(6.0 + diag_shift);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, z);
                if z > 0 {
                    ci.push(idx(x, y, z - 1) as i64);
                    vals.push(neg_one);
                }
                if y > 0 {
                    ci.push(idx(x, y - 1, z) as i64);
                    vals.push(neg_one);
                }
                if x > 0 {
                    ci.push(idx(x - 1, y, z) as i64);
                    vals.push(neg_one);
                }
                ci.push(u as i64);
                vals.push(diag);
                if x + 1 < nx {
                    ci.push(idx(x + 1, y, z) as i64);
                    vals.push(neg_one);
                }
                if y + 1 < ny {
                    ci.push(idx(x, y + 1, z) as i64);
                    vals.push(neg_one);
                }
                if z + 1 < nz {
                    ci.push(idx(x, y, z + 1) as i64);
                    vals.push(neg_one);
                }
                rp.push(ci.len() as i64);
            }
        }
    }
    (n, rp, ci, vals)
}

fn build_bsr_banded<F: BenchFloat>(mb: usize, b: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let offsets: [isize; 7] = [-128, -16, -1, 0, 1, 16, 128];
    let b2 = b * b;
    let mut rp = Vec::with_capacity(mb + 1);
    let mut ci = Vec::with_capacity(mb * 7);
    let mut vals = Vec::with_capacity(mb * 7 * b2);
    rp.push(0i32);
    for br in 0..mb {
        for &off in &offsets {
            let bc = br as isize + off;
            if bc >= 0 && (bc as usize) < mb {
                ci.push(bc as i32);
                let base = (br as u64).wrapping_mul(131) ^ (bc as u64);
                for lr in 0..b {
                    for lc in 0..b {
                        let v = if off == 0 && lr == lc {
                            10.0
                        } else {
                            0.1 * det_val(base.wrapping_add((lr * b + lc) as u64))
                        };
                        vals.push(F::from_f64_lossy(v));
                    }
                }
            }
        }
        rp.push(ci.len() as i32);
    }
    (rp, ci, vals)
}

fn build_convdiff_2d<F: BenchFloat>(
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
    let w_minus = F::from_f64_lossy(-1.0 - conv);
    let w_plus = F::from_f64_lossy(-1.0 + conv);
    for y in 0..g {
        for x in 0..g {
            let u = y * g + x;
            if y > 0 {
                ci.push((u - g) as i32);
                vals.push(w_minus);
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(w_minus);
            }
            ci.push(u as i32);
            vals.push(diag);
            if x + 1 < g {
                ci.push((u + 1) as i32);
                vals.push(w_plus);
            }
            if y + 1 < g {
                ci.push((u + g) as i32);
                vals.push(w_plus);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn extract_lower_csr<F: BenchFloat>(
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[F],
) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut l_rp = Vec::with_capacity(n + 1);
    let mut l_ci = Vec::with_capacity(vals.len() / 2 + n);
    let mut l_vals = Vec::with_capacity(vals.len() / 2 + n);
    l_rp.push(0i32);
    for r in 0..n {
        let s = rp[r] as usize;
        let e = rp[r + 1] as usize;
        for k in s..e {
            let c = ci[k] as usize;
            if c <= r {
                l_ci.push(ci[k]);
                l_vals.push(vals[k]);
            }
        }
        l_rp.push(l_ci.len() as i32);
    }
    (l_rp, l_ci, l_vals)
}

fn build_block_diag_csr<F: BenchFloat>(
    num_blocks: usize,
    b: usize,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = num_blocks * b;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(n * (b + 2));
    let mut vals = Vec::with_capacity(n * (b + 2));
    rp.push(0i32);
    for blk in 0..num_blocks {
        let base = blk * b;
        for lr in 0..b {
            let r = base + lr;
            if blk > 0 {
                ci.push((r - b) as i32);
                vals.push(F::from_f64_lossy(-0.15));
            }
            for lc in 0..b {
                let c = base + lc;
                let v = if lr == lc {
                    (b as f64) + 3.0
                } else {
                    let lo = lr.min(lc);
                    let hi = lr.max(lc);
                    0.2 * det_val((blk as u64) * 997 + (lo * b + hi) as u64)
                };
                ci.push(c as i32);
                vals.push(F::from_f64_lossy(v));
            }
            if blk + 1 < num_blocks {
                ci.push((r + b) as i32);
                vals.push(F::from_f64_lossy(-0.15));
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn build_rect_jacobian<F: BenchFloat>(nrows: usize, ncols: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    // 6 nonzeros per row: deterministic sparse Jacobian resembling BA / SLAM structure.
    let mut rp = Vec::with_capacity(nrows + 1);
    let mut ci = Vec::with_capacity(nrows * 6);
    let mut vals = Vec::with_capacity(nrows * 6);
    rp.push(0i32);
    let mut cols = [0usize; 6];
    for r in 0..nrows {
        let base_c = (r * ncols) / nrows;
        cols[0] = base_c % ncols;
        cols[1] = (base_c + 1) % ncols;
        cols[2] = (base_c + 2) % ncols;
        cols[3] = (base_c + 17) % ncols;
        cols[4] = (base_c + 131) % ncols;
        cols[5] = (splitmix64(r as u64 + 42) as usize) % ncols;
        cols.sort_unstable();
        let mut prev = usize::MAX;
        for (k, &c) in cols.iter().enumerate() {
            if c == prev {
                continue;
            }
            prev = c;
            let v = if k == 0 {
                2.5
            } else {
                0.5 * det_val((r as u64) * 31 + c as u64 + 7)
            };
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(v));
        }
        rp.push(ci.len() as i32);
    }
    (rp, ci, vals)
}

fn build_coo_2d_dup<F: BenchFloat>(g: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    // 2D 5-point stencil emitted twice in shuffled order (tests GPU sort + duplicate coalescing).
    let n = g * g;
    let est = 10 * n;
    let mut rows = Vec::with_capacity(est);
    let mut cols = Vec::with_capacity(est);
    let mut vals = Vec::with_capacity(est);
    let half_diag = F::from_f64_lossy(2.05);
    let half_off = F::from_f64_lossy(-0.5);
    for pass in 0..2u32 {
        for y in 0..g {
            let yy = if pass == 0 { y } else { g - 1 - y };
            for x in 0..g {
                let xx = if pass == 0 { x } else { g - 1 - x };
                let u = (yy * g + xx) as i32;
                rows.push(u);
                cols.push(u);
                vals.push(half_diag);
                if yy > 0 {
                    rows.push(u);
                    cols.push(u - g as i32);
                    vals.push(half_off);
                }
                if xx > 0 {
                    rows.push(u);
                    cols.push(u - 1);
                    vals.push(half_off);
                }
                if xx + 1 < g {
                    rows.push(u);
                    cols.push(u + 1);
                    vals.push(half_off);
                }
                if yy + 1 < g {
                    rows.push(u);
                    cols.push(u + g as i32);
                    vals.push(half_off);
                }
            }
        }
    }
    (n, rows, cols, vals)
}

fn make_spd_dense<F: BenchFloat>(n: usize) -> Vec<F> {
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    let scale = 1.0 / (n as f64).sqrt();
    let diag_val = F::from_f64_lossy((n as f64) * 0.5 + 10.0);
    for c in 0..n {
        a[c + c * n] = diag_val;
        for r in (c + 1)..n {
            let v = F::from_f64_lossy(det_val((r as u64) * 131_542_391 + c as u64) * scale);
            a[r + c * n] = v;
            a[c + r * n] = v;
        }
    }
    a
}

fn make_nonsym_dense<F: BenchFloat>(m: usize, n: usize, seed_off: u64) -> Vec<F> {
    let mut a = vec![F::from_f64_lossy(0.0); m * n];
    let scale = 1.0 / (n as f64).sqrt();
    for c in 0..n {
        for r in 0..m {
            let mut v = det_val(seed_off + (r as u64) * 1_000_003 + c as u64) * scale;
            if r == c {
                v += 2.0;
            }
            a[r + c * m] = F::from_f64_lossy(v);
        }
    }
    a
}

fn make_batched_spd<F: BenchFloat>(batch: usize, n: usize) -> Vec<F> {
    let stride = n * n;
    let mut out = vec![F::from_f64_lossy(0.0); batch * stride];
    for b in 0..batch {
        let base = b * stride;
        for c in 0..n {
            out[base + c + c * n] = F::from_f64_lossy((n as f64) + 2.0);
            for r in (c + 1)..n {
                let v = F::from_f64_lossy(0.2 * det_val((b as u64) * 997 + (r * n + c) as u64));
                out[base + r + c * n] = v;
                out[base + c + r * n] = v;
            }
        }
    }
    out
}

fn make_batched_rect<F: BenchFloat>(batch: usize, m: usize, n: usize, seed_off: u64) -> Vec<F> {
    let stride = m * n;
    let mut out = vec![F::from_f64_lossy(0.0); batch * stride];
    for b in 0..batch {
        let base = b * stride;
        for i in 0..stride {
            out[base + i] = F::from_f64_lossy(det_val(seed_off + (b * stride + i) as u64));
        }
    }
    out
}

fn should_run(section: usize) -> bool {
    match std::env::var("SCALE_ONLY") {
        Ok(val) if !val.trim().is_empty() => val
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .any(|id| id == section),
        _ => true,
    }
}

fn run_suite<F: BenchFloat>(client: &Client, backend_name: &str) {
    println!("\n======================================================================");
    println!(
        " Scaled-Up Benchmarks — backend={}, dtype={}",
        backend_name,
        F::NAME
    );
    println!("======================================================================");

    let elem_bytes = core::mem::size_of::<F>();

    // ------------------------------------------------------------------------
    // 1. Large Dense BLAS-3 (gemm & syrk at n = 4096, 8192)
    // ------------------------------------------------------------------------
    if should_run(1) {
        println!("\n[1] Large Dense BLAS-3 (gemm & syrk)");
        for &n in &[4096usize, 8192] {
            let a_h = make_nonsym_dense::<F>(n, n, 11);
            let b_h = make_nonsym_dense::<F>(n, n, 22);
            let a = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
            let b = DenseMatrix::from_col_major(client, n, n, &b_h).unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, n, n);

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

            let iters = if n >= 8192 && F::IS_F64 { 3 } else { 5 };
            let mut t_gemm = Vec::with_capacity(iters);
            for _ in 0..iters {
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
                t_gemm.push(t0.elapsed().as_secs_f64());
            }
            let g_s = median_secs(t_gemm);
            let g_gf = (2.0 * (n as f64).powi(3)) / g_s / 1e9;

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

            let mut t_syrk = Vec::with_capacity(iters);
            for _ in 0..iters {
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
                t_syrk.push(t0.elapsed().as_secs_f64());
            }
            let s_s = median_secs(t_syrk);
            let s_gf = ((n as f64).powi(3)) / s_s / 1e9;

            println!(
                "  n={n:4}: gemm={:8.3} ms ({:7.1} GF/s) | syrk(L)={:8.3} ms ({:7.1} GF/s)",
                g_s * 1e3,
                g_gf,
                s_s * 1e3,
                s_gf
            );
        }
    }

    // ------------------------------------------------------------------------
    // 2. Large Dense Direct Factorizations: Cholesky (potrf/potrs) & LU (getrf/getrs)
    // ------------------------------------------------------------------------
    if should_run(2) {
        println!("\n[2] Large Dense Direct Solvers (potrf/potrs & getrf/getrs, nrhs=64)");
        cleanup_pool(client);
        for &n in &[4096usize, 8192] {
            let nrhs = 64usize;
            let iters = if n >= 8192 && F::IS_F64 { 3 } else { 5 };

            // Cholesky
            {
                let a_h = make_spd_dense::<F>(n);
                let b_h = make_nonsym_dense::<F>(n, nrhs, 33);
                let a_src = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
                let b_src = DenseMatrix::from_col_major(client, n, nrhs, &b_h).unwrap();
                let mut a_work = DenseMatrix::<F>::uninit(client, n, n);
                let mut b_work = DenseMatrix::<F>::uninit(client, n, nrhs);

                a_work.copy_from(client, &a_src).unwrap();
                let _ = potrf_device_status(client, &mut a_work).unwrap();
                b_work.copy_from(client, &b_src).unwrap();
                potrs(client, &a_work, &mut b_work).unwrap();
                sync_device(client);

                let mut t_f = Vec::with_capacity(iters);
                for _ in 0..iters {
                    a_work.copy_from(client, &a_src).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    let _ = potrf_device_status(client, &mut a_work).unwrap();
                    sync_device(client);
                    t_f.push(t0.elapsed().as_secs_f64());
                }
                let mut t_s = Vec::with_capacity(iters);
                for _ in 0..iters {
                    b_work.copy_from(client, &b_src).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    potrs(client, &a_work, &mut b_work).unwrap();
                    sync_device(client);
                    t_s.push(t0.elapsed().as_secs_f64());
                }
                let f_s = median_secs(t_f);
                let s_s = median_secs(t_s);
                let f_gf = ((n as f64).powi(3) / 3.0) / f_s / 1e9;
                let s_gf = (2.0 * (n as f64).powi(2) * nrhs as f64) / s_s / 1e9;
                println!(
                    "  potrf(L) n={n:4}: {:8.3} ms ({:7.1} GF/s) | potrs: {:7.3} ms ({:6.1} GF/s)",
                    f_s * 1e3,
                    f_gf,
                    s_s * 1e3,
                    s_gf
                );
            }

            // LU
            {
                let a_h = make_nonsym_dense::<F>(n, n, 44);
                let b_h = make_nonsym_dense::<F>(n, nrhs, 55);
                let a_src = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
                let b_src = DenseMatrix::from_col_major(client, n, nrhs, &b_h).unwrap();
                let mut a_work = DenseMatrix::<F>::uninit(client, n, n);
                let mut b_work = DenseMatrix::<F>::uninit(client, n, nrhs);

                a_work.copy_from(client, &a_src).unwrap();
                let (piv, _) = getrf_device_status(client, &mut a_work).unwrap();
                b_work.copy_from(client, &b_src).unwrap();
                getrs(client, Transpose::NoTrans, &a_work, &piv, &mut b_work).unwrap();
                sync_device(client);

                let mut t_f = Vec::with_capacity(iters);
                let mut last_piv = piv;
                for _ in 0..iters {
                    a_work.copy_from(client, &a_src).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    let (p, _) = getrf_device_status(client, &mut a_work).unwrap();
                    sync_device(client);
                    t_f.push(t0.elapsed().as_secs_f64());
                    last_piv = p;
                }
                let mut t_s = Vec::with_capacity(iters);
                for _ in 0..iters {
                    b_work.copy_from(client, &b_src).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    getrs(client, Transpose::NoTrans, &a_work, &last_piv, &mut b_work).unwrap();
                    sync_device(client);
                    t_s.push(t0.elapsed().as_secs_f64());
                }
                let f_s = median_secs(t_f);
                let s_s = median_secs(t_s);
                let f_gf = (2.0 / 3.0 * (n as f64).powi(3)) / f_s / 1e9;
                let s_gf = (2.0 * (n as f64).powi(2) * nrhs as f64) / s_s / 1e9;
                println!(
                    "  getrf    n={n:4}: {:8.3} ms ({:7.1} GF/s) | getrs: {:7.3} ms ({:6.1} GF/s)",
                    f_s * 1e3,
                    f_gf,
                    s_s * 1e3,
                    s_gf
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. Large Dense Householder QR (geqrf)
    // ------------------------------------------------------------------------
    if should_run(3) {
        cleanup_pool(client);
        println!("\n[3] Large Dense Householder QR (geqrf)");
        for &(m, n) in &[(4096usize, 4096usize), (8192, 2048)] {
            let a_h = make_nonsym_dense::<F>(m, n, 66);
            let a_src = DenseMatrix::from_col_major(client, m, n, &a_h).unwrap();
            let mut a_work = DenseMatrix::<F>::uninit(client, m, n);

            a_work.copy_from(client, &a_src).unwrap();
            let _ = geqrf(client, &mut a_work).unwrap();
            sync_device(client);

            let iters = 3usize;
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                a_work.copy_from(client, &a_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                let _ = geqrf(client, &mut a_work).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let flops = 2.0 * (m as f64) * (n as f64).powi(2) - (2.0 / 3.0) * (n as f64).powi(3);
            println!(
                "  geqrf {m:4}x{n:<4}: {:8.3} ms ({:7.1} GF/s)",
                s * 1e3,
                flops / s / 1e9
            );
        }
    }

    // ------------------------------------------------------------------------
    // 4. Large Dense Spectral Decompositions (syevd & gesvd)
    // ------------------------------------------------------------------------
    if should_run(4) {
        cleanup_pool(client);
        println!("\n[4] Large Dense Spectral Decompositions (syevd & gesvd)");
        {
            let n = 2048usize;
            let a_h = make_spd_dense::<F>(n);
            let a_dev = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
            let _ = syevd(client, EigJob::ValuesAndVectors, Uplo::Lower, &a_dev).unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                let _ = syevd(client, EigJob::ValuesAndVectors, Uplo::Lower, &a_dev).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  syevd n={n:4} (ValuesAndVectors): {:8.3} ms",
                median_secs(times) * 1e3
            );
        }
        for &(m, n) in &[(1024usize, 1024usize), (8192, 512)] {
            let a_h = make_nonsym_dense::<F>(m, n, 77);
            let a_dev = DenseMatrix::from_col_major(client, m, n, &a_h).unwrap();
            let _ = gesvd(client, SvdJob::Thin, &a_dev).unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                let _ = gesvd(client, SvdJob::Thin, &a_dev).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  gesvd {m:4}x{n:<4} (Thin)          : {:8.3} ms",
                median_secs(times) * 1e3
            );
        }
    }

    // ------------------------------------------------------------------------
    // 5. Out-of-L2 Large Sparse SpMV (CSR i32, CSR i64, BSR b=3/6)
    // ------------------------------------------------------------------------
    if should_run(5) {
        cleanup_pool(client);
        println!("\n[5] Out-of-L2 Large Sparse SpMV (CSR i32 / i64 & BSR)");
        {
            // 2D 2000x2000 (n = 4,000,000, nnz = 19,992,000)
            let (n, rp, ci, vals) = build_poisson_2d::<F>(2000, 0.1);
            let nnz = vals.len();
            let a32 = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let x_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 1)))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let mut y = DeviceVec::<F>::zeros(client, n);
            csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &a32,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                csr_spmv(
                    client,
                    F::from_f64_lossy(1.0),
                    &a32,
                    &x,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s32 = median_secs(times);
            let bytes32 = (nnz * (elem_bytes + 4) + (n + 1) * 4 + 2 * n * elem_bytes) as f64;
            println!(
                "  csr_spmv     2D 2000^2 (n={n:7}, nnz={nnz:8}): {:7.3} ms ({:6.1} GB/s)",
                s32 * 1e3,
                bytes32 / s32 / 1e9
            );
            drop((a32, rp, ci, vals));

            let (n64, rp64, ci64, vals64) = build_poisson_2d_i64::<F>(2000, 0.1);
            let a64 = CsrMatrix64::from_host(client, n64, n64, &rp64, &ci64, &vals64).unwrap();
            csr_spmv_i64(
                client,
                F::from_f64_lossy(1.0),
                &a64,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
            sync_device(client);
            let mut times64 = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                csr_spmv_i64(
                    client,
                    F::from_f64_lossy(1.0),
                    &a64,
                    &x,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                sync_device(client);
                times64.push(t0.elapsed().as_secs_f64());
            }
            let s64 = median_secs(times64);
            let bytes64 = (nnz * (elem_bytes + 8) + (n64 + 1) * 8 + 2 * n64 * elem_bytes) as f64;
            println!(
                "  csr_spmv_i64 2D 2000^2 (n={n64:7}, nnz={nnz:8}): {:7.3} ms ({:6.1} GB/s)",
                s64 * 1e3,
                bytes64 / s64 / 1e9
            );
        }
        cleanup_pool(client);

        {
            // 3D 150^3 (n = 3,375,000, nnz = 23,490,000)
            let (n, rp, ci, vals) = build_poisson_3d::<F>(150, 150, 150, 0.1);
            let nnz = vals.len();
            let a32 = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let x_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 5)))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let mut y = DeviceVec::<F>::zeros(client, n);
            csr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &a32,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                csr_spmv(
                    client,
                    F::from_f64_lossy(1.0),
                    &a32,
                    &x,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s32 = median_secs(times);
            let bytes32 = (nnz * (elem_bytes + 4) + (n + 1) * 4 + 2 * n * elem_bytes) as f64;
            println!(
                "  csr_spmv     3D 150^3  (n={n:7}, nnz={nnz:8}): {:7.3} ms ({:6.1} GB/s)",
                s32 * 1e3,
                bytes32 / s32 / 1e9
            );
            drop((a32, rp, ci, vals));
            cleanup_pool(client);

            let (n64, rp64, ci64, vals64) = build_poisson_3d_i64::<F>(150, 150, 150, 0.1);
            let a64 = CsrMatrix64::from_host(client, n64, n64, &rp64, &ci64, &vals64).unwrap();
            csr_spmv_i64(
                client,
                F::from_f64_lossy(1.0),
                &a64,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
            sync_device(client);
            let mut times64 = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                csr_spmv_i64(
                    client,
                    F::from_f64_lossy(1.0),
                    &a64,
                    &x,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                sync_device(client);
                times64.push(t0.elapsed().as_secs_f64());
            }
            let s64 = median_secs(times64);
            let bytes64 = (nnz * (elem_bytes + 8) + (n64 + 1) * 8 + 2 * n64 * elem_bytes) as f64;
            println!(
                "  csr_spmv_i64 3D 150^3  (n={n64:7}, nnz={nnz:8}): {:7.3} ms ({:6.1} GB/s)",
                s64 * 1e3,
                bytes64 / s64 / 1e9
            );
        }
        cleanup_pool(client);

        for &(b, mb) in &[(3usize, 300_000usize), (6, 150_000)] {
            let (rp, ci, vals) = build_bsr_banded::<F>(mb, b);
            let nnzb = ci.len();
            let nnz = vals.len();
            let n = mb * b;
            let bsr = BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap();
            let x_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 9)))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let mut y = DeviceVec::<F>::zeros(client, n);
            bsr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &bsr,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                bsr_spmv(
                    client,
                    F::from_f64_lossy(1.0),
                    &bsr,
                    &x,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            let bytes = (nnz * elem_bytes + nnzb * 4 + (mb + 1) * 4 + 2 * n * elem_bytes) as f64;
            println!(
                "  bsr_spmv     b={b} (mb={mb:6}, nnz={nnz:8}): {:7.3} ms ({:6.1} GB/s)",
                s * 1e3,
                bytes / s / 1e9
            );
            drop((bsr, x, y));
            cleanup_pool(client);
        }
    }

    // ------------------------------------------------------------------------
    // 6. Large Sparse SpMM, GeAM & SpGEMM
    // ------------------------------------------------------------------------
    if should_run(6) {
        cleanup_pool(client);
        println!("\n[6] Large Sparse SpMM, GeAM & SpGEMM");
        {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(500, 0.1);
            let nnz = vals.len();
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let ncols = 64usize;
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
            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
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
            let gf = (2.0 * nnz as f64 * ncols as f64) / s / 1e9;
            println!(
                "  csr_spmm   500^2 x 64 (n={n:6}, nnz={nnz:7}): {:7.3} ms ({:6.1} GF/s)",
                s * 1e3,
                gf
            );

            // csr_geam on 500x500 (A + B where B has diagonal + shifted neighbors)
            let mut rp_b = Vec::with_capacity(n + 1);
            let mut ci_b = Vec::with_capacity(3 * n);
            let mut vals_b = Vec::with_capacity(3 * n);
            rp_b.push(0i32);
            for i in 0..n {
                if i >= 2 {
                    ci_b.push((i - 2) as i32);
                    vals_b.push(F::from_f64_lossy(0.25));
                }
                ci_b.push(i as i32);
                vals_b.push(F::from_f64_lossy(1.5));
                if i + 2 < n {
                    ci_b.push((i + 2) as i32);
                    vals_b.push(F::from_f64_lossy(0.25));
                }
                rp_b.push(ci_b.len() as i32);
            }
            let b_csr = CsrMatrix::from_host(client, n, n, &rp_b, &ci_b, &vals_b).unwrap();
            let alpha = F::from_f64_lossy(1.2);
            let beta = F::from_f64_lossy(-0.7);
            let c_out = csr_geam(client, alpha, &a, beta, &b_csr).unwrap();
            let nnz_c = c_out.nnz();
            let plan = CsrGeamPlan::analyze(client, &a, &b_csr).unwrap();
            let _ = plan.compute(client, alpha, &a, beta, &b_csr).unwrap();
            sync_device(client);

            let mut t_full = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let _ = csr_geam(client, alpha, &a, beta, &b_csr).unwrap();
                sync_device(client);
                t_full.push(t0.elapsed().as_secs_f64());
            }
            let mut t_plan = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                let _ = plan.compute(client, alpha, &a, beta, &b_csr).unwrap();
                sync_device(client);
                t_plan.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  csr_geam   500^2 (n={n:6}, nnz_c={nnz_c:7}): full={:6.3} ms | plan={:6.3} ms",
                median_secs(t_full) * 1e3,
                median_secs(t_plan) * 1e3
            );
        }

        // SpGEMM A * A on 2D 400^2 and 3D 50^3
        for &(label, kind, g) in &[("2D 400^2", 2usize, 400usize), ("3D 50^3 ", 3, 50)] {
            let (n, rp, ci, vals) = if kind == 2 {
                build_poisson_2d::<F>(g, 0.25)
            } else {
                build_poisson_3d::<F>(g, g, g, 0.25)
            };
            let nnz_a = vals.len();
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let c0 = csr_spgemm(client, &a, &a).unwrap();
            let nnz_c = c0.nnz();
            let plan = CsrSpgemmPlan::analyze(client, &a, &a).unwrap();
            let mut c_plan = plan.compute(client, &a, &a).unwrap();
            plan.update_values(client, &a, &a, &mut c_plan).unwrap();
            sync_device(client);

            let mut t_full = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let _ = csr_spgemm(client, &a, &a).unwrap();
                sync_device(client);
                t_full.push(t0.elapsed().as_secs_f64());
            }
            let mut t_plan = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                plan.update_values(client, &a, &a, &mut c_plan).unwrap();
                sync_device(client);
                t_plan.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  csr_spgemm {label} (n={n:6}, nnz_a={nnz_a:7}, nnz_c={nnz_c:7}): full={:6.3} ms | plan={:6.3} ms",
                median_secs(t_full) * 1e3,
                median_secs(t_plan) * 1e3
            );
        }
    }

    // ------------------------------------------------------------------------
    // 7. Large Strided-Batched Dense (Bundle Adjustment Scale)
    // ------------------------------------------------------------------------
    if should_run(7) {
        cleanup_pool(client);
        println!("\n[7] Large Strided-Batched Dense (gemm, potrf, potrs)");
        for &(batch, n) in &[(65_536usize, 6usize), (32_768, 9), (4_096, 32)] {
            let a_h = make_batched_spd::<F>(batch, n);
            let b_h = make_batched_rect::<F>(batch, n, n, 1001);
            let a_src = BatchedDenseMatrix::from_col_major(client, batch, n, n, &a_h).unwrap();
            let b_src = BatchedDenseMatrix::from_col_major(client, batch, n, n, &b_h).unwrap();
            let mut a_work = BatchedDenseMatrix::<F>::zeros(client, batch, n, n);
            let mut b_work = BatchedDenseMatrix::<F>::zeros(client, batch, n, n);
            let mut c_work = BatchedDenseMatrix::<F>::zeros(client, batch, n, n);

            // gemm_strided_batched
            gemm_strided_batched(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &a_src,
                &b_src,
                F::from_f64_lossy(0.0),
                &mut c_work,
            )
            .unwrap();
            sync_device(client);
            let mut t_gemm = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                gemm_strided_batched(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a_src,
                    &b_src,
                    F::from_f64_lossy(0.0),
                    &mut c_work,
                )
                .unwrap();
                sync_device(client);
                t_gemm.push(t0.elapsed().as_secs_f64());
            }

            // potrf + potrs
            a_work.copy_from(client, &a_src).unwrap();
            let _ = potrf_strided_batched_device_status(client, &mut a_work).unwrap();
            b_work.copy_from(client, &b_src).unwrap();
            potrs_strided_batched(client, &a_work, &mut b_work).unwrap();
            sync_device(client);

            let mut t_potrf = Vec::with_capacity(7);
            for _ in 0..7 {
                a_work.copy_from(client, &a_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                let _ = potrf_strided_batched_device_status(client, &mut a_work).unwrap();
                sync_device(client);
                t_potrf.push(t0.elapsed().as_secs_f64());
            }
            let mut t_potrs = Vec::with_capacity(7);
            for _ in 0..7 {
                b_work.copy_from(client, &b_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                potrs_strided_batched(client, &a_work, &mut b_work).unwrap();
                sync_device(client);
                t_potrs.push(t0.elapsed().as_secs_f64());
            }

            let gm = median_secs(t_gemm);
            let pf = median_secs(t_potrf);
            let ps = median_secs(t_potrs);
            let gm_gf = (batch as f64 * 2.0 * (n as f64).powi(3)) / gm / 1e9;
            println!(
                "  {batch:5} x {n:2}x{n:<2}: gemm={:6.3} ms ({:6.1} GF/s) | potrf={:6.3} ms | potrs={:6.3} ms",
                gm * 1e3,
                gm_gf,
                pf * 1e3,
                ps * 1e3
            );
        }
    }

    // ------------------------------------------------------------------------
    // 8. Large Sparse Direct SPD Cholesky (AMD vs NestedDissection)
    // ------------------------------------------------------------------------
    if should_run(8) {
        println!("\n[8] Large Sparse Direct SPD Cholesky (AMD vs NestedDissection)");
        for &(label, kind, g) in &[
            ("2D 500x500", 2usize, 500usize),
            ("3D 32x32x32", 3, 32),
            ("3D 40x40x40", 3, 40),
        ] {
            let (n, rp, ci, vals) = if kind == 2 {
                build_poisson_2d::<F>(g, 0.1)
            } else {
                build_poisson_3d::<F>(g, g, g, 0.1)
            };
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 77)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, n);

            for (ord_name, ord) in [("AMD", Ordering::Amd), ("ND ", Ordering::NestedDissection)] {
                let t_an = Instant::now();
                let mut solver = SparseCholesky::<F>::analyze(client, n, &rp, &ci, ord).unwrap();
                let an_ms = t_an.elapsed().as_secs_f64() * 1e3;
                let nnz_l = solver.symbolic().nnz_l();

                solver.factorize_device_status(client, &a).unwrap();
                solver.solve(client, &b, &mut x).unwrap();
                sync_device(client);

                let iters = if g == 40 && F::IS_F64 { 3 } else { 5 };
                let mut t_fac = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    solver.factorize_device_status(client, &a).unwrap();
                    sync_device(client);
                    t_fac.push(t0.elapsed().as_secs_f64());
                }
                let mut t_slv = Vec::with_capacity(5);
                for _ in 0..5 {
                    let t0 = Instant::now();
                    solver.solve(client, &b, &mut x).unwrap();
                    sync_device(client);
                    t_slv.push(t0.elapsed().as_secs_f64());
                }
                println!(
                    "  {label:11} [{ord_name}] (n={n:6}, nnz_l={nnz_l:9}): analyze={an_ms:7.1} ms, fac={:7.2} ms, solve={:6.2} ms",
                    median_secs(t_fac) * 1e3,
                    median_secs(t_slv) * 1e3
                );
            }
        }
    }

    // ------------------------------------------------------------------------
    // 9. Large Sparse Indefinite L D L^T (SparseLdlt)
    // ------------------------------------------------------------------------
    if should_run(9) {
        println!("\n[9] Large Sparse Indefinite L D L^T (SparseLdlt)");
        for &(label, kind, g, shift, use_nd, ord_name) in &[
            (
                "2D Helmholtz 200^2",
                2usize,
                200usize,
                -0.8f64,
                false,
                "AMD",
            ),
            ("2D Helmholtz 200^2", 2usize, 200usize, -0.8f64, true, "ND "),
            ("3D Indefinite 24^3", 3, 24, -1.0, true, "ND "),
        ] {
            let (n, rp, ci, vals) = if kind == 2 {
                build_poisson_2d::<F>(g, shift)
            } else {
                build_poisson_3d::<F>(g, g, g, shift)
            };
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 333)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, n);

            let ord = if use_nd {
                Ordering::NestedDissection
            } else {
                Ordering::Amd
            };

            let t_an = Instant::now();
            let mut solver = SparseLdlt::<F>::analyze(client, n, &rp, &ci, ord).unwrap();
            let an_ms = t_an.elapsed().as_secs_f64() * 1e3;
            let nnz_l = solver.symbolic().nnz_l();
            let inertia = solver.factorize(client, &a).unwrap();
            solver.solve(client, &b, &mut x).unwrap();
            sync_device(client);

            let mut t_fac = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                solver.factorize_device_status(client, &a).unwrap();
                sync_device(client);
                t_fac.push(t0.elapsed().as_secs_f64());
            }
            let mut t_slv = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                solver.solve(client, &b, &mut x).unwrap();
                sync_device(client);
                t_slv.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  {label:18} [{ord_name}] (n={n:5}, nnz_l={nnz_l:7}, +{:5}/-{:4}): analyze={an_ms:6.1} ms, fac={:7.2} ms, solve={:5.2} ms",
                inertia.positive,
                inertia.negative,
                median_secs(t_fac) * 1e3,
                median_secs(t_slv) * 1e3
            );
        }
    }

    // ------------------------------------------------------------------------
    // 10. Large Iterative Solvers (Jacobi-PCG 1000^2 & IC(0)-PCG 400^2)
    // ------------------------------------------------------------------------
    if should_run(10) {
        println!("\n[10] Large Iterative Solvers (Jacobi-PCG 1000^2 & IC(0)-PCG 400^2)");
        {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(1000, 1e-3);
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
            println!(
                "  Jacobi-PCG 1000^2 (n={n:7}, {} iters, conv={}): {:7.2} ms ({:6.1} us/it)",
                rep0.iterations,
                rep0.converged,
                s * 1e3,
                s * 1e6 / rep0.iterations.max(1) as f64
            );
        }
        {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(400, 1e-3);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let mut ic0 = Ic0Preconditioner::from_csr(client, &a).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 456)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = IterativeConfig {
                max_iters: 400,
                rtol: if F::IS_F64 { 1e-6 } else { 1e-5 },
                atol: 0.0,
                check_interval: 10,
            };
            let rep0 = pcg_solve(client, &a, &ic0, &b, &mut x, &cfg).unwrap();
            sync_device(client);

            let mut t_fac = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                ic0.refactorize_unchecked(client, &a).unwrap();
                sync_device(client);
                t_fac.push(t0.elapsed().as_secs_f64());
            }
            let mut t_pcg = Vec::with_capacity(3);
            for _ in 0..3 {
                x = DeviceVec::<F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = pcg_solve(client, &a, &ic0, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                t_pcg.push(t0.elapsed().as_secs_f64());
            }
            let ps = median_secs(t_pcg);
            println!(
                "  IC(0)-PCG   400^2 (n={n:6}, {} iters, conv={}): fac={:5.2} ms | solve={:7.2} ms ({:6.1} us/it)",
                rep0.iterations,
                rep0.converged,
                median_secs(t_fac) * 1e3,
                ps * 1e3,
                ps * 1e6 / rep0.iterations.max(1) as f64
            );
        }
        cleanup_pool(client);
    }

    // ------------------------------------------------------------------------
    // 12. Out-of-L2 BLAS-1 (dot, axpy, scal, inf_norm, iamax, nrm2)
    // ------------------------------------------------------------------------
    if should_run(12) {
        cleanup_pool(client);
        println!("\n[12] Out-of-L2 BLAS-1 (dot, axpy, scal, inf_norm, iamax, nrm2)");
        let elem_bytes = core::mem::size_of::<F>();
        let n_vec: usize = if F::IS_F64 { 16_777_216 } else { 33_554_432 }; // 128 MB per vector (>2x 64 MB L2)
        {
            let x_h: Vec<F> = (0..n_vec)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 17)))
                .collect();
            let y_h: Vec<F> = (0..n_vec)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 101)))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let y_src = DeviceVec::from_slice(client, &y_h);
            let mut y = DeviceVec::<F>::uninit(client, n_vec);
            let mut out_s = DeviceScalar::<F>::uninit(client);
            let mut dot_scratch = DotScratch::<F>::new(client, n_vec);
            let alpha = F::from_f64_lossy(1.375);

            // Warmup
            dot_into_with_scratch(client, &x, &y_src, &mut out_s, &mut dot_scratch).unwrap();
            y.copy_from(client, &y_src).unwrap();
            axpy(client, alpha, &x, &mut y).unwrap();
            scal(client, alpha, &mut y).unwrap();
            inf_norm_into(client, &x, &mut out_s).unwrap();
            nrm2_into(client, &x, &mut out_s).unwrap();
            let _ = iamax(client, &x).unwrap();
            sync_device(client);

            let mut t_dot = Vec::with_capacity(9);
            let mut t_axpy = Vec::with_capacity(9);
            let mut t_scal = Vec::with_capacity(9);
            let mut t_inf = Vec::with_capacity(9);
            let mut t_nrm2 = Vec::with_capacity(9);
            let mut t_iamax = Vec::with_capacity(9);

            for _ in 0..9 {
                let t0 = Instant::now();
                dot_into_with_scratch(client, &x, &y_src, &mut out_s, &mut dot_scratch).unwrap();
                sync_device(client);
                t_dot.push(t0.elapsed().as_secs_f64());
            }
            for _ in 0..9 {
                let t0 = Instant::now();
                axpy(client, alpha, &x, &mut y).unwrap();
                sync_device(client);
                t_axpy.push(t0.elapsed().as_secs_f64());
            }
            for _ in 0..9 {
                let t0 = Instant::now();
                scal(client, alpha, &mut y).unwrap();
                sync_device(client);
                t_scal.push(t0.elapsed().as_secs_f64());
            }
            for _ in 0..9 {
                let t0 = Instant::now();
                inf_norm_into(client, &x, &mut out_s).unwrap();
                sync_device(client);
                t_inf.push(t0.elapsed().as_secs_f64());
            }
            for _ in 0..9 {
                let t0 = Instant::now();
                nrm2_into(client, &x, &mut out_s).unwrap();
                sync_device(client);
                t_nrm2.push(t0.elapsed().as_secs_f64());
            }
            for _ in 0..9 {
                let t0 = Instant::now();
                let _ = iamax(client, &x).unwrap();
                sync_device(client);
                t_iamax.push(t0.elapsed().as_secs_f64());
            }

            let vb = (n_vec * elem_bytes) as f64;
            let sd = median_secs(t_dot);
            let sa = median_secs(t_axpy);
            let ss = median_secs(t_scal);
            let si = median_secs(t_inf);
            let sn = median_secs(t_nrm2);
            let sm = median_secs(t_iamax);
            println!("  n={n_vec} ({:.0} MB/vec):", vb / 1e6);
            println!(
                "    dot      (2R  ): {:6.3} ms ({:5.1} GB/s)",
                sd * 1e3,
                2.0 * vb / sd / 1e9
            );
            println!(
                "    axpy     (2R1W): {:6.3} ms ({:5.1} GB/s)",
                sa * 1e3,
                3.0 * vb / sa / 1e9
            );
            println!(
                "    scal     (1R1W): {:6.3} ms ({:5.1} GB/s)",
                ss * 1e3,
                2.0 * vb / ss / 1e9
            );
            println!(
                "    inf_norm (1R  ): {:6.3} ms ({:5.1} GB/s)",
                si * 1e3,
                1.0 * vb / si / 1e9
            );
            println!(
                "    nrm2     (1R  ): {:6.3} ms ({:5.1} GB/s)",
                sn * 1e3,
                1.0 * vb / sn / 1e9
            );
            println!(
                "    iamax    (1R  ): {:6.3} ms ({:5.1} GB/s)",
                sm * 1e3,
                1.0 * vb / sm / 1e9
            );
        }
        cleanup_pool(client);
    }

    // ------------------------------------------------------------------------
    // 13. Large Dense BLAS-2, TRSM, ormqr/qr_solve_mat & Upper Cholesky
    // ------------------------------------------------------------------------
    if should_run(13) {
        cleanup_pool(client);
        println!("\n[13] Large Dense BLAS-2, TRSM, ormqr & Upper Cholesky (n=4096, 8192)");
        let elem_bytes = core::mem::size_of::<F>();
        let nrhs = 64usize;
        for &n in &[4096usize, 8192] {
            let iters = if n >= 8192 && F::IS_F64 { 3 } else { 5 };
            // gemv (NoTrans & Trans) + trsv + trsm
            {
                let a_h = make_spd_dense::<F>(n);
                let a = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
                let x_h: Vec<F> = (0..n)
                    .map(|i| F::from_f64_lossy(det_val(i as u64 + 19)))
                    .collect();
                let x_src = DeviceVec::from_slice(client, &x_h);
                let mut y = DeviceVec::<F>::zeros(client, n);
                let mut x_work = DeviceVec::<F>::uninit(client, n);

                gemv(
                    client,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &a,
                    &x_src,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                gemv(
                    client,
                    Transpose::Trans,
                    F::from_f64_lossy(1.0),
                    &a,
                    &x_src,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                x_work.copy_from(client, &x_src).unwrap();
                trsv(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::NonUnit,
                    &a,
                    &mut x_work,
                )
                .unwrap();
                sync_device(client);

                let mut t_gn = Vec::with_capacity(iters);
                let mut t_gt = Vec::with_capacity(iters);
                let mut t_trsv = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    gemv(
                        client,
                        Transpose::NoTrans,
                        F::from_f64_lossy(1.0),
                        &a,
                        &x_src,
                        F::from_f64_lossy(0.0),
                        &mut y,
                    )
                    .unwrap();
                    sync_device(client);
                    t_gn.push(t0.elapsed().as_secs_f64());
                }
                for _ in 0..iters {
                    let t0 = Instant::now();
                    gemv(
                        client,
                        Transpose::Trans,
                        F::from_f64_lossy(1.0),
                        &a,
                        &x_src,
                        F::from_f64_lossy(0.0),
                        &mut y,
                    )
                    .unwrap();
                    sync_device(client);
                    t_gt.push(t0.elapsed().as_secs_f64());
                }
                for _ in 0..iters {
                    x_work.copy_from(client, &x_src).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    trsv(
                        client,
                        Uplo::Lower,
                        Transpose::NoTrans,
                        Diag::NonUnit,
                        &a,
                        &mut x_work,
                    )
                    .unwrap();
                    sync_device(client);
                    t_trsv.push(t0.elapsed().as_secs_f64());
                }

                let b_h = make_nonsym_dense::<F>(n, nrhs, 29);
                let b_src = DenseMatrix::from_col_major(client, n, nrhs, &b_h).unwrap();
                let mut b_work = DenseMatrix::<F>::uninit(client, n, nrhs);
                b_work.copy_from(client, &b_src).unwrap();
                trsm(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::NonUnit,
                    F::from_f64_lossy(1.0),
                    &a,
                    &mut b_work,
                )
                .unwrap();
                sync_device(client);
                let mut t_trsm = Vec::with_capacity(iters);
                for _ in 0..iters {
                    b_work.copy_from(client, &b_src).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    trsm(
                        client,
                        Side::Left,
                        Uplo::Lower,
                        Transpose::NoTrans,
                        Diag::NonUnit,
                        F::from_f64_lossy(1.0),
                        &a,
                        &mut b_work,
                    )
                    .unwrap();
                    sync_device(client);
                    t_trsm.push(t0.elapsed().as_secs_f64());
                }

                let sgn = median_secs(t_gn);
                let sgt = median_secs(t_gt);
                let stv = median_secs(t_trsv);
                let stm = median_secs(t_trsm);
                let mat_bytes = (n * n * elem_bytes) as f64;
                let trsm_gf = ((n as f64) * (n as f64) * (nrhs as f64)) / stm / 1e9;
                println!(
                    "  n={n:4}: gemv(N)={:6.3} ms ({:5.1} GB/s) | gemv(T)={:6.3} ms ({:5.1} GB/s) | trsv(L)={:6.3} ms | trsm(L,64)={:6.3} ms ({:6.1} GF/s)",
                    sgn * 1e3,
                    mat_bytes / sgn / 1e9,
                    sgt * 1e3,
                    mat_bytes / sgt / 1e9,
                    stv * 1e3,
                    stm * 1e3,
                    trsm_gf
                );

                // potrf_uplo(Upper) + potrs_uplo(Upper)
                let mut a_work = DenseMatrix::<F>::uninit(client, n, n);
                a_work.copy_from(client, &a).unwrap();
                let _ = potrf_uplo_device_status(client, Uplo::Upper, &mut a_work).unwrap();
                b_work.copy_from(client, &b_src).unwrap();
                potrs_uplo(client, Uplo::Upper, &a_work, &mut b_work).unwrap();
                sync_device(client);

                let mut t_pfu = Vec::with_capacity(iters);
                for _ in 0..iters {
                    a_work.copy_from(client, &a).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    let _ = potrf_uplo_device_status(client, Uplo::Upper, &mut a_work).unwrap();
                    sync_device(client);
                    t_pfu.push(t0.elapsed().as_secs_f64());
                }
                let mut t_psu = Vec::with_capacity(iters);
                for _ in 0..iters {
                    b_work.copy_from(client, &b_src).unwrap();
                    sync_device(client);
                    let t0 = Instant::now();
                    potrs_uplo(client, Uplo::Upper, &a_work, &mut b_work).unwrap();
                    sync_device(client);
                    t_psu.push(t0.elapsed().as_secs_f64());
                }
                let spf = median_secs(t_pfu);
                let sps = median_secs(t_psu);
                let pf_gf = ((n as f64).powi(3) / 3.0) / spf / 1e9;
                let ps_gf = (2.0 * (n as f64).powi(2) * (nrhs as f64)) / sps / 1e9;
                println!(
                    "  potrf(U) n={n:4}: {:8.3} ms ({:7.1} GF/s) | potrs(U): {:7.3} ms ({:6.1} GF/s)",
                    spf * 1e3,
                    pf_gf,
                    sps * 1e3,
                    ps_gf
                );
            }
            cleanup_pool(client);
        }

        // ormqr & qr_solve_mat at 4096x4096 and 8192x2048 (nrhs=64)
        for &(m, n) in &[(4096usize, 4096usize), (8192, 2048)] {
            let a_h = make_nonsym_dense::<F>(m, n, 66);
            let b_h = make_nonsym_dense::<F>(m, nrhs, 77);
            let a_src = DenseMatrix::from_col_major(client, m, n, &a_h).unwrap();
            let b_src = DenseMatrix::from_col_major(client, m, nrhs, &b_h).unwrap();
            let mut qr = DenseMatrix::<F>::uninit(client, m, n);
            qr.copy_from(client, &a_src).unwrap();
            let tau = geqrf(client, &mut qr).unwrap();
            let mut c_work = DenseMatrix::<F>::uninit(client, m, nrhs);
            c_work.copy_from(client, &b_src).unwrap();
            ormqr(client, Transpose::Trans, &qr, &tau, &mut c_work).unwrap();
            let _ = qr_solve_mat(client, &a_src, &b_src).unwrap();
            sync_device(client);

            let mut t_orm = Vec::with_capacity(5);
            for _ in 0..5 {
                c_work.copy_from(client, &b_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                ormqr(client, Transpose::Trans, &qr, &tau, &mut c_work).unwrap();
                sync_device(client);
                t_orm.push(t0.elapsed().as_secs_f64());
            }
            let mut t_qrs = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                let _ = qr_solve_mat(client, &a_src, &b_src).unwrap();
                sync_device(client);
                t_qrs.push(t0.elapsed().as_secs_f64());
            }
            let s_orm = median_secs(t_orm);
            let s_qrs = median_secs(t_qrs);
            let orm_flops =
                (4.0 * (m as f64) * (n as f64) - 2.0 * (n as f64) * (n as f64)) * (nrhs as f64);
            println!(
                "  ormqr(T) {m:4}x{n:<4} (nrhs={nrhs}): {:7.3} ms ({:6.1} GF/s) | qr_solve_mat: {:8.3} ms",
                s_orm * 1e3,
                orm_flops / s_orm / 1e9,
                s_qrs * 1e3
            );
            cleanup_pool(client);
        }
    }

    // ------------------------------------------------------------------------
    // 14. Large Radix Sort, coo_to_csr & Standalone csr_sptrsv
    // ------------------------------------------------------------------------
    if should_run(14) {
        cleanup_pool(client);
        println!("\n[14] Large Radix Sort, coo_to_csr & Standalone csr_sptrsv");
        // Radix sort is u32-only; run once on the f32 pass (or f64 if someone only inspects one).
        if !F::IS_F64 {
            for &n_pairs in &[16_777_216usize, 33_554_432] {
                let keys_h: Vec<u32> = (0..n_pairs)
                    .map(|i| splitmix64(i as u64 + 777) as u32)
                    .collect();
                let vals_h: Vec<u32> = (0..n_pairs).map(|i| i as u32).collect();
                let d_keys = DeviceVec::from_slice(client, &keys_h);
                let d_vals = DeviceVec::from_slice(client, &vals_h);
                let _ = radix_sort_u32_pairs_device(client, &d_keys, &d_vals, 32).unwrap();
                sync_device(client);

                let mut times = Vec::with_capacity(5);
                for _ in 0..5 {
                    let t0 = Instant::now();
                    let _ = radix_sort_u32_pairs_device(client, &d_keys, &d_vals, 32).unwrap();
                    sync_device(client);
                    times.push(t0.elapsed().as_secs_f64());
                }
                let s = median_secs(times);
                println!(
                    "  radix_sort_u32_pairs (n={n_pairs:8}, 32b): {:7.3} ms ({:6.2} GKeys/s)",
                    s * 1e3,
                    (n_pairs as f64) / s / 1e9
                );
                drop((d_keys, d_vals));
                cleanup_pool(client);
            }
        }

        // coo_to_csr_device at 10M & 20M COO triplets (2x duplicates)
        for &g in &[1000usize, 1414] {
            let (n, rows_h, cols_h, vals_h) = build_coo_2d_dup::<F>(g);
            let nnz_coo = rows_h.len();
            let d_rows = DeviceVec::from_slice(client, &rows_h);
            let d_cols = DeviceVec::from_slice(client, &cols_h);
            let d_vals = DeviceVec::from_slice(client, &vals_h);
            let csr0 = coo_to_csr_device::<F>(client, n, n, &d_rows, &d_cols, &d_vals).unwrap();
            let nnz_out = csr0.nnz();
            drop(csr0);
            sync_device(client);

            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let csr = coo_to_csr_device::<F>(client, n, n, &d_rows, &d_cols, &d_vals).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
                drop(csr);
            }
            let s = median_secs(times);
            println!(
                "  coo_to_csr  2D {g:4}^2 (coo={nnz_coo:8} -> nnz={nnz_out:8}): {:7.3} ms ({:5.2} Mtrips/s)",
                s * 1e3,
                (nnz_coo as f64) / s / 1e6
            );
            drop((d_rows, d_cols, d_vals));
            cleanup_pool(client);
        }

        // Standalone csr_sptrsv (Lower, NonUnit) on 2D 400^2, 2D 500^2, 3D 50^3
        for &(label, kind, g) in &[
            ("2D 400^2", 2usize, 400usize),
            ("2D 500^2", 2, 500),
            ("3D 50^3 ", 3, 50),
        ] {
            let (n, rp, ci, vals) = if kind == 2 {
                build_poisson_2d::<F>(g, 0.1)
            } else {
                build_poisson_3d::<F>(g, g, g, 0.1)
            };
            let (l_rp, l_ci, l_vals) = extract_lower_csr(n, &rp, &ci, &vals);
            let nnz_l = l_vals.len();
            let l_csr = CsrMatrix::from_host(client, n, n, &l_rp, &l_ci, &l_vals).unwrap();
            let analysis =
                CsrTriangularAnalysis::analyze(client, n, &l_rp, &l_ci, Uplo::Lower).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 55)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, n);
            csr_sptrsv(client, &l_csr, &analysis, Diag::NonUnit, &b, &mut x).unwrap();
            sync_device(client);

            let mut times = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                csr_sptrsv(client, &l_csr, &analysis, Diag::NonUnit, &b, &mut x).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            println!(
                "  csr_sptrsv(L) {label} (n={n:6}, nnz={nnz_l:7}, lvls={:3}): {:7.3} ms",
                analysis.num_levels(),
                s * 1e3
            );
            cleanup_pool(client);
        }
    }

    // ------------------------------------------------------------------------
    // 15. Large CSR/BSR Transpose, Trans-SpMV, csr_gram & LM Helpers
    // ------------------------------------------------------------------------
    if should_run(15) {
        cleanup_pool(client);
        println!("\n[15] Large CSR/BSR Transpose, Trans-SpMV, csr_gram & LM Helpers");
        let elem_bytes = core::mem::size_of::<F>();

        // CSR transpose + csr_spmv_op(Trans) + csr_scale_cols + csr_row_norms_sq on 2D 2000^2 (20M nnz)
        {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(2000, 0.1);
            let nnz = vals.len();
            let mut a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let plan = CsrTransposePlan::analyze(client, &a).unwrap();
            let mut a_t = plan.transpose(client, &a).unwrap();
            let _ = csr_transpose(client, &a).unwrap();
            let x_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 31)))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let mut y = DeviceVec::<F>::zeros(client, n);
            csr_spmv_op(
                client,
                Transpose::Trans,
                F::from_f64_lossy(1.0),
                &a,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
            let scales_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(1.0 + 0.01 * det_val(i as u64)))
                .collect();
            let scales = DeviceVec::from_slice(client, &scales_h);
            let _ = csr_row_norms_sq(client, &a);
            csr_scale_cols(client, &mut a, &scales).unwrap();
            sync_device(client);

            let mut t_tr_full = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let _ = csr_transpose(client, &a).unwrap();
                sync_device(client);
                t_tr_full.push(t0.elapsed().as_secs_f64());
            }
            let mut t_tr_val = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                plan.update_values(client, &a, &mut a_t).unwrap();
                sync_device(client);
                t_tr_val.push(t0.elapsed().as_secs_f64());
            }
            let mut t_spmv_t = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                csr_spmv_op(
                    client,
                    Transpose::Trans,
                    F::from_f64_lossy(1.0),
                    &a,
                    &x,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                sync_device(client);
                t_spmv_t.push(t0.elapsed().as_secs_f64());
            }
            let mut t_sc = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                csr_scale_cols(client, &mut a, &scales).unwrap();
                sync_device(client);
                t_sc.push(t0.elapsed().as_secs_f64());
            }
            let mut t_rn = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                let _ = csr_row_norms_sq(client, &a);
                sync_device(client);
                t_rn.push(t0.elapsed().as_secs_f64());
            }
            let sc_bytes = (nnz * (2 * elem_bytes + 4) + n * elem_bytes) as f64;
            let rn_bytes = (nnz * elem_bytes + (n + 1) * 4 + n * elem_bytes) as f64;
            println!(
                "  csr_transpose 2D 2000^2 (n={n:7}, nnz={nnz:8}): full={:7.3} ms | val_gather={:6.3} ms",
                median_secs(t_tr_full) * 1e3,
                median_secs(t_tr_val) * 1e3
            );
            println!(
                "  csr_spmv(T)   2D 2000^2 (n={n:7}, nnz={nnz:8}): {:7.3} ms",
                median_secs(t_spmv_t) * 1e3
            );
            let ssc = median_secs(t_sc);
            let srn = median_secs(t_rn);
            println!(
                "  csr_scale_cols 2D 2000^2: {:6.3} ms ({:5.1} GB/s) | csr_row_norms_sq: {:6.3} ms ({:5.1} GB/s)",
                ssc * 1e3,
                sc_bytes / ssc / 1e9,
                srn * 1e3,
                rn_bytes / srn / 1e9
            );
        }
        cleanup_pool(client);

        // bsr_transpose & bsr_spmv_op(Trans)
        for &(b, mb) in &[(3usize, 300_000usize), (6, 150_000)] {
            let (rp, ci, vals) = build_bsr_banded::<F>(mb, b);
            let nnz = vals.len();
            let n = mb * b;
            let bsr = BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap();
            let x_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 9)))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let mut y = DeviceVec::<F>::zeros(client, n);
            let _ = bsr_transpose(client, &bsr).unwrap();
            bsr_spmv_op(
                client,
                Transpose::Trans,
                F::from_f64_lossy(1.0),
                &bsr,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
            sync_device(client);

            let mut t_btr = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let _ = bsr_transpose(client, &bsr).unwrap();
                sync_device(client);
                t_btr.push(t0.elapsed().as_secs_f64());
            }
            let mut t_bmv = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                bsr_spmv_op(
                    client,
                    Transpose::Trans,
                    F::from_f64_lossy(1.0),
                    &bsr,
                    &x,
                    F::from_f64_lossy(0.0),
                    &mut y,
                )
                .unwrap();
                sync_device(client);
                t_bmv.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  bsr b={b} (mb={mb:6}, nnz={nnz:8}): transpose={:7.3} ms | spmv(T)={:7.3} ms",
                median_secs(t_btr) * 1e3,
                median_secs(t_bmv) * 1e3
            );
            drop((bsr, x, y));
            cleanup_pool(client);
        }

        // csr_gram (A^T A) on 2D 400^2 & 3D 50^3
        for &(label, kind, g) in &[("2D 400^2", 2usize, 400usize), ("3D 50^3 ", 3, 50)] {
            let (n, rp, ci, vals) = if kind == 2 {
                build_convdiff_2d::<F>(g, 0.25, 0.2)
            } else {
                build_poisson_3d::<F>(g, g, g, 0.25)
            };
            let nnz_a = vals.len();
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let g0 = csr_gram(client, &a).unwrap();
            let nnz_g = g0.nnz();
            drop(g0);
            sync_device(client);

            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let gm = csr_gram(client, &a).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
                drop(gm);
            }
            println!(
                "  csr_gram   {label} (n={n:6}, nnz_a={nnz_a:7}, nnz_g={nnz_g:7}): {:7.3} ms",
                median_secs(times) * 1e3
            );
            cleanup_pool(client);
        }
    }

    // ------------------------------------------------------------------------
    // 16. Batched SYRK/TRSM, ILU(0), Block-Jacobi & Krylov Solvers
    // ------------------------------------------------------------------------
    if should_run(16) {
        cleanup_pool(client);
        println!(
            "\n[16] Batched SYRK/TRSM, ILU(0), Block-Jacobi & Krylov (cgnr/bicgstab/gmres/minres)"
        );

        // syrk_strided_batched & trsm_strided_batched at BA scale
        for &(batch, n) in &[(65_536usize, 6usize), (32_768, 9), (4_096, 32)] {
            let a_h = make_batched_spd::<F>(batch, n);
            let b_h = make_batched_rect::<F>(batch, n, n, 2002);
            let a_src = BatchedDenseMatrix::from_col_major(client, batch, n, n, &a_h).unwrap();
            let b_src = BatchedDenseMatrix::from_col_major(client, batch, n, n, &b_h).unwrap();
            let mut a_chol = BatchedDenseMatrix::<F>::uninit(client, batch, n, n);
            a_chol.copy_from(client, &a_src).unwrap();
            let _ = potrf_strided_batched_device_status(client, &mut a_chol).unwrap();
            let mut c_work = BatchedDenseMatrix::<F>::zeros(client, batch, n, n);
            let mut b_work = BatchedDenseMatrix::<F>::uninit(client, batch, n, n);

            syrk_strided_batched(
                client,
                Uplo::Lower,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &b_src,
                F::from_f64_lossy(0.0),
                &mut c_work,
            )
            .unwrap();
            b_work.copy_from(client, &b_src).unwrap();
            trsm_strided_batched(
                client,
                Side::Left,
                Uplo::Lower,
                Transpose::NoTrans,
                Diag::NonUnit,
                F::from_f64_lossy(1.0),
                &a_chol,
                &mut b_work,
            )
            .unwrap();
            sync_device(client);

            let mut t_syrk = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                syrk_strided_batched(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    F::from_f64_lossy(1.0),
                    &b_src,
                    F::from_f64_lossy(0.0),
                    &mut c_work,
                )
                .unwrap();
                sync_device(client);
                t_syrk.push(t0.elapsed().as_secs_f64());
            }
            let mut t_trsm = Vec::with_capacity(7);
            for _ in 0..7 {
                b_work.copy_from(client, &b_src).unwrap();
                sync_device(client);
                let t0 = Instant::now();
                trsm_strided_batched(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::NonUnit,
                    F::from_f64_lossy(1.0),
                    &a_chol,
                    &mut b_work,
                )
                .unwrap();
                sync_device(client);
                t_trsm.push(t0.elapsed().as_secs_f64());
            }
            let ss = median_secs(t_syrk);
            let st = median_secs(t_trsm);
            let syrk_gf = (batch as f64 * (n as f64).powi(3)) / ss / 1e9;
            let trsm_gf = (batch as f64 * (n as f64).powi(3)) / st / 1e9;
            println!(
                "  batched {batch:5} x {n:2}x{n:<2}: syrk={:6.3} ms ({:6.1} GF/s) | trsm={:6.3} ms ({:6.1} GF/s)",
                ss * 1e3,
                syrk_gf,
                st * 1e3,
                trsm_gf
            );
            cleanup_pool(client);
        }

        // Ilu0Preconditioner + BiCGSTAB + GMRES(30) on nonsymmetric 2D conv-diff 400^2 (n=160K)
        {
            let (n, rp, ci, vals) = build_convdiff_2d::<F>(400, 1e-2, 0.25);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let mut ilu0 = Ilu0Preconditioner::from_csr(client, &a).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 611)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, n);

            let mut t_fac = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                ilu0.refactorize_unchecked(client, &a).unwrap();
                sync_device(client);
                t_fac.push(t0.elapsed().as_secs_f64());
            }

            let kcfg = IterativeConfig {
                max_iters: 200,
                rtol: if F::IS_F64 { 1e-6 } else { 1e-5 },
                atol: 0.0,
                check_interval: 10,
            };
            let rep_bi = bicgstab_solve(client, &a, &ilu0, &b, &mut x, &kcfg).unwrap();
            sync_device(client);
            let mut t_bi = Vec::with_capacity(3);
            for _ in 0..3 {
                x = DeviceVec::<F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = bicgstab_solve(client, &a, &ilu0, &b, &mut x, &kcfg).unwrap();
                sync_device(client);
                t_bi.push(t0.elapsed().as_secs_f64());
            }
            let sbi = median_secs(t_bi);

            let gcfg = GmresConfig {
                max_iters: 200,
                restart: 30,
                rtol: if F::IS_F64 { 1e-6 } else { 1e-5 },
                atol: 0.0,
                reorthogonalize: true,
            };
            x = DeviceVec::<F>::zeros(client, n);
            let rep_gm = gmres_solve(client, &a, &ilu0, &b, &mut x, &gcfg).unwrap();
            sync_device(client);
            let mut t_gm = Vec::with_capacity(3);
            for _ in 0..3 {
                x = DeviceVec::<F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = gmres_solve(client, &a, &ilu0, &b, &mut x, &gcfg).unwrap();
                sync_device(client);
                t_gm.push(t0.elapsed().as_secs_f64());
            }
            let sgm = median_secs(t_gm);

            println!(
                "  ILU(0) 400^2 (n={n:6}): fac={:5.2} ms | BiCGSTAB ({:3} it, conv={}): {:6.2} ms ({:5.1} us/it) | GMRES(30) ({:3} it, conv={}): {:6.2} ms ({:5.1} us/it)",
                median_secs(t_fac) * 1e3,
                rep_bi.iterations,
                rep_bi.converged,
                sbi * 1e3,
                sbi * 1e6 / rep_bi.iterations.max(1) as f64,
                rep_gm.iterations,
                rep_gm.converged,
                sgm * 1e3,
                sgm * 1e6 / rep_gm.iterations.max(1) as f64
            );
            cleanup_pool(client);
        }

        // BlockJacobiPreconditioner (b=6 & b=9) refactorize + apply
        for &(num_blocks, b) in &[(40_000usize, 6usize), (25_000, 9)] {
            let (n, rp, ci, vals) = build_block_diag_csr::<F>(num_blocks, b);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let mut bj = BlockJacobiPreconditioner::from_csr(client, &a, b).unwrap();
            let r_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 701)))
                .collect();
            let r = DeviceVec::from_slice(client, &r_h);
            let mut z = DeviceVec::<F>::zeros(client, n);
            bj.apply(client, &r, &mut z).unwrap();
            sync_device(client);

            let mut t_ref = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                bj.refactorize(client, &a).unwrap();
                sync_device(client);
                t_ref.push(t0.elapsed().as_secs_f64());
            }
            let mut t_app = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                bj.apply(client, &r, &mut z).unwrap();
                sync_device(client);
                t_app.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  BlockJacobi b={b} ({num_blocks:5} blks, n={n:6}): refac={:6.3} ms | apply={:6.3} ms",
                median_secs(t_ref) * 1e3,
                median_secs(t_app) * 1e3
            );
            cleanup_pool(client);
        }

        // CGNR (CsrTransposePair on 200K x 100K overdetermined Jacobian with LM damping)
        {
            let (nrows, ncols) = (200_000usize, 100_000usize);
            let (rp, ci, vals) = build_rect_jacobian::<F>(nrows, ncols);
            let a = CsrMatrix::from_host(client, nrows, ncols, &rp, &ci, &vals).unwrap();
            let pair = CsrTransposePair::new(client, a).unwrap();
            let damp_h: Vec<F> = vec![F::from_f64_lossy(0.5); ncols];
            let damp = DeviceVec::from_slice(client, &damp_h);
            let b_h: Vec<F> = (0..nrows)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 801)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, ncols);
            let id = IdentityPreconditioner;
            let cfg = IterativeConfig {
                max_iters: 100,
                rtol: if F::IS_F64 { 1e-6 } else { 1e-5 },
                atol: 0.0,
                check_interval: 10,
            };
            let rep0 = cgnr_solve(client, &pair, Some(&damp), &id, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                x = DeviceVec::<F>::zeros(client, ncols);
                sync_device(client);
                let t0 = Instant::now();
                let _ = cgnr_solve(client, &pair, Some(&damp), &id, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            println!(
                "  CGNR 200Kx100K ({:3} it, conv={}): {:7.2} ms ({:5.1} us/it)",
                rep0.iterations,
                rep0.converged,
                s * 1e3,
                s * 1e6 / rep0.iterations.max(1) as f64
            );
            cleanup_pool(client);
        }

        // MINRES on symmetric indefinite 2D Helmholtz 400^2 (n=160K)
        {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(400, -0.5);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let b_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 901)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_h);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let id = IdentityPreconditioner;
            let cfg = IterativeConfig {
                max_iters: 200,
                rtol: if F::IS_F64 { 1e-6 } else { 1e-5 },
                atol: 0.0,
                check_interval: 10,
            };
            let rep0 = minres_solve(client, &a, &id, &b, &mut x, &cfg).unwrap();
            sync_device(client);
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                x = DeviceVec::<F>::zeros(client, n);
                sync_device(client);
                let t0 = Instant::now();
                let _ = minres_solve(client, &a, &id, &b, &mut x, &cfg).unwrap();
                sync_device(client);
                times.push(t0.elapsed().as_secs_f64());
            }
            let s = median_secs(times);
            println!(
                "  MINRES Helmholtz 400^2 (n={n:6}, {:3} it, conv={}): {:7.2} ms ({:5.1} us/it)",
                rep0.iterations,
                rep0.converged,
                s * 1e3,
                s * 1e6 / rep0.iterations.max(1) as f64
            );
            cleanup_pool(client);
        }
    }
}

#[cfg(any(feature = "cuda", feature = "hip", feature = "wgpu-spirv"))]
fn run_mixed_precision(client: &Client, backend_name: &str) {
    if !should_run(11) {
        return;
    }
    println!(
        "\n[11] Large Mixed-Precision Iterative Refinement (f32 factor + f64 refine, {backend_name})"
    );
    let cfg = RefinementConfig::default();

    for &n in &[4096usize, 8192] {
        let a_h = make_spd_dense::<f64>(n);
        let b_h: Vec<f64> = (0..n).map(|i| det_val(i as u64 + 789)).collect();
        let a64 = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
        let b64 = DeviceVec::from_slice(client, &b_h);

        // Pure f64 baseline
        let mut a_work = DenseMatrix::<f64>::uninit(client, n, n);
        let mut x64 = DeviceVec::<f64>::uninit(client, n);
        a_work.copy_from(client, &a64).unwrap();
        let _ = potrf_device_status(client, &mut a_work).unwrap();
        x64.copy_from(client, &b64).unwrap();
        libresparse::potrs_vec(client, &a_work, &mut x64).unwrap();
        sync_device(client);

        let mut t_f64 = Vec::with_capacity(3);
        for _ in 0..3 {
            a_work.copy_from(client, &a64).unwrap();
            x64.copy_from(client, &b64).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = potrf_device_status(client, &mut a_work).unwrap();
            libresparse::potrs_vec(client, &a_work, &mut x64).unwrap();
            sync_device(client);
            t_f64.push(t0.elapsed().as_secs_f64());
        }

        // Mixed precision f32/f64
        let rep0 =
            mixed_precision_dense_cholesky_solve(client, &a64, &b64, &mut x64, &cfg).unwrap();
        sync_device(client);
        let mut t_mix = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let _ =
                mixed_precision_dense_cholesky_solve(client, &a64, &b64, &mut x64, &cfg).unwrap();
            sync_device(client);
            t_mix.push(t0.elapsed().as_secs_f64());
        }
        let s64 = median_secs(t_f64);
        let smx = median_secs(t_mix);
        println!(
            "  Dense Cholesky n={n:4}: pure_f64={:7.2} ms | mixed_f32_f64={:6.2} ms (iters={}, rel_res={:.1e}, speedup={:.2}x)",
            s64 * 1e3,
            smx * 1e3,
            rep0.iterations,
            rep0.relative_residual,
            s64 / smx
        );
    }

    // Sparse 3D 32^3 mixed-precision Cholesky
    {
        let (n, rp, ci, vals) = build_poisson_3d::<f64>(32, 32, 32, 0.1);
        let a64 = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let b_h: Vec<f64> = (0..n).map(|i| det_val(i as u64 + 999)).collect();
        let b64 = DeviceVec::from_slice(client, &b_h);

        let mut sp64 =
            SparseCholesky::<f64>::analyze(client, n, &rp, &ci, Ordering::NestedDissection)
                .unwrap();
        let mut sp32 = SparseCholesky::<f32>::from_symbolic(client, sp64.symbolic().clone());
        let mut x64 = DeviceVec::<f64>::zeros(client, n);

        sp64.factorize_device_status(client, &a64).unwrap();
        sp64.solve(client, &b64, &mut x64).unwrap();
        sync_device(client);
        let mut t_f64 = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            sp64.factorize_device_status(client, &a64).unwrap();
            sp64.solve(client, &b64, &mut x64).unwrap();
            sync_device(client);
            t_f64.push(t0.elapsed().as_secs_f64());
        }

        let rep0 =
            mixed_precision_sparse_cholesky_solve(client, &a64, &mut sp32, &b64, &mut x64, &cfg)
                .unwrap();
        sync_device(client);
        let mut t_mix = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let _ = mixed_precision_sparse_cholesky_solve(
                client, &a64, &mut sp32, &b64, &mut x64, &cfg,
            )
            .unwrap();
            sync_device(client);
            t_mix.push(t0.elapsed().as_secs_f64());
        }
        let s64 = median_secs(t_f64);
        let smx = median_secs(t_mix);
        println!(
            "  Sparse 3D 32^3 (n={n:5}): pure_f64={:7.2} ms | mixed_f32_f64={:6.2} ms (iters={}, rel_res={:.1e}, speedup={:.2}x)",
            s64 * 1e3,
            smx * 1e3,
            rep0.iterations,
            rep0.relative_residual,
            s64 / smx
        );
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = libresparse::GpuContext::cuda_default().into_client();
        run_suite::<f64>(&client, "cuda");
        run_suite::<f32>(&client, "cuda");
        run_mixed_precision(&client, "cuda");
    }

    #[cfg(all(feature = "hip", not(feature = "cuda")))]
    {
        let client = libresparse::GpuContext::hip_default().into_client();
        run_suite::<f64>(&client, "hip");
        run_suite::<f32>(&client, "hip");
        run_mixed_precision(&client, "hip");
    }

    #[cfg(all(
        feature = "metal-native",
        target_vendor = "apple",
        not(feature = "cuda"),
        not(feature = "hip")
    ))]
    {
        let client = libresparse::GpuContext::metal_native_default().into_client();
        run_suite::<f32>(&client, "metal-native");
    }

    #[cfg(all(
        feature = "wgpu-msl",
        not(feature = "cuda"),
        not(feature = "hip"),
        not(all(feature = "metal-native", target_vendor = "apple"))
    ))]
    {
        let client = libresparse::GpuContext::wgpu().into_client();
        run_suite::<f32>(&client, "wgpu-msl");
    }

    #[cfg(all(
        feature = "wgpu-spirv",
        not(feature = "cuda"),
        not(feature = "hip"),
        not(feature = "wgpu-msl"),
        not(all(feature = "metal-native", target_vendor = "apple"))
    ))]
    {
        let ctx = libresparse::GpuContext::wgpu();
        let has_f64 = ctx.supports_f64();
        let client = ctx.into_client();
        if has_f64 {
            run_suite::<f64>(&client, "wgpu-spirv");
        }
        run_suite::<f32>(&client, "wgpu-spirv");
        if has_f64 {
            run_mixed_precision(&client, "wgpu-spirv");
        }
    }

    #[cfg(all(
        feature = "wgpu",
        not(feature = "wgpu-spirv"),
        not(feature = "wgpu-msl"),
        not(feature = "cuda"),
        not(feature = "hip"),
        not(all(feature = "metal-native", target_vendor = "apple"))
    ))]
    {
        let client = libresparse::GpuContext::wgpu().into_client();
        run_suite::<f32>(&client, "wgpu");
    }
}
