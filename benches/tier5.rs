//! Tier 5 GPU benchmark suite for `libresparse` (Full Scientific & Direct Solver Completeness).
//!
//! Benchmarks:
//! 1. Upper-triangular Cholesky (`potrf_uplo(Upper)`, `potrs_uplo(Upper)`)
//! 2. 64-bit CSR SpMV (`csr_spmv_i64`)
//! 3. Block-Sparse Row SpMV (`bsr_spmv` for `b = 3, 4, 6`)
//! 4. Sparse matrix addition (`csr_geam`, `CsrGeamPlan::compute_values`)
//! 5. Sparse matrix-matrix product & Gram (`csr_spgemm`, `CsrSpgemmPlan::compute_values`, `csr_gram`)
//! 6. Multilevel Nested Dissection (`Ordering::NestedDissection` vs `Ordering::Amd` on 3D grid)
//! 7. Sparse Symmetric Indefinite $L D L^T$ (`SparseLdlt` analyze / factorize / solve)
//! 8. Dense LU with partial pivoting (`getrf`, `getrs`)
//! 9. Dense Symmetric Eigensolver (`syevd`)
//! 10. Dense Thin SVD (`gesvd` — square and tall-skinny Chan R-SVD)
//!
//! Run with:
//! - `cargo bench --bench tier5 --features cuda`
//! - `cargo bench --bench tier5 --features wgpu-spirv`
//! - `cargo bench --bench tier5 --features wgpu`

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    BsrMatrix, CsrGeamPlan, CsrMatrix, CsrMatrix64, CsrSpgemmPlan, DenseMatrix, DeviceVec, EigJob,
    Ordering, SparseCholesky, SparseLdlt, SvdJob, Transpose, Uplo, bsr_spmv, csr_geam, csr_gram,
    csr_spgemm, csr_spmv_i64, gesvd, getrf_device_status, getrs, potrf_uplo_device_status,
    potrs_uplo, syevd,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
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

fn build_poisson_2d<F: BenchFloat>(
    g: usize,
    diag_shift: f64,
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
                vals.push(F::from_f64_lossy(-1.0));
            }
            if x > 0 {
                ci.push((u - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(4.0 + diag_shift));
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
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, z);
                let mut row: Vec<(usize, f64)> = Vec::with_capacity(7);
                if z > 0 {
                    row.push((idx(x, y, z - 1), -1.0));
                }
                if y > 0 {
                    row.push((idx(x, y - 1, z), -1.0));
                }
                if x > 0 {
                    row.push((idx(x - 1, y, z), -1.0));
                }
                row.push((u, 6.0 + diag_shift));
                if x + 1 < nx {
                    row.push((idx(x + 1, y, z), -1.0));
                }
                if y + 1 < ny {
                    row.push((idx(x, y + 1, z), -1.0));
                }
                if z + 1 < nz {
                    row.push((idx(x, y, z + 1), -1.0));
                }
                row.sort_unstable_by_key(|&(c, _)| c);
                for (c, v) in row {
                    ci.push(c as i32);
                    vals.push(F::from_f64_lossy(v));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

/// Build a regular 7-block-per-row BSR matrix (simulating 3D FEM / SE(3) pose graph).
fn build_bsr_grid<F: BenchFloat>(mb: usize, b: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut rp = Vec::with_capacity(mb + 1);
    let mut ci = Vec::with_capacity(mb * 7);
    let mut vals = Vec::with_capacity(mb * 7 * b * b);
    rp.push(0i32);
    let offsets: [isize; 7] = [-128, -16, -1, 0, 1, 16, 128];
    for r in 0..mb {
        for &off in &offsets {
            let c = r as isize + off;
            if c >= 0 && (c as usize) < mb {
                ci.push(c as i32);
                for bc in 0..b {
                    for br in 0..b {
                        let v = if off == 0 && br == bc {
                            10.0
                        } else {
                            0.25 * det_val(((r * 31 + c as usize) * 17 + br * b + bc) as u64)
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

fn build_rect_jacobian<F: BenchFloat>(m: usize, k: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut rp = Vec::with_capacity(m + 1);
    let mut ci = Vec::with_capacity(m * 5);
    let mut vals = Vec::with_capacity(m * 5);
    rp.push(0i32);
    for r in 0..m {
        let base = (r * k) / m;
        let mut cols = [
            base % k,
            (base + 1) % k,
            (base + 3) % k,
            (base + 17) % k,
            (base + 63) % k,
        ];
        cols.sort_unstable();
        let mut prev = usize::MAX;
        for &c in &cols {
            if c != prev {
                ci.push(c as i32);
                vals.push(F::from_f64_lossy(det_val((r * 13 + c + 1) as u64)));
                prev = c;
            }
        }
        rp.push(ci.len() as i32);
    }
    (rp, ci, vals)
}

fn make_spd_dense<F: BenchFloat>(n: usize) -> Vec<F> {
    let mut a = vec![F::from_f64_lossy(0.0); n * n];
    let diag = (n as f64) * 1.5 + 10.0;
    for j in 0..n {
        for i in 0..=j {
            let v = if i == j {
                diag
            } else {
                0.25 * det_val((i as u64) * 131 + (j as u64) * 997 + 7)
            };
            a[i + j * n] = F::from_f64_lossy(v);
            a[j + i * n] = F::from_f64_lossy(v);
        }
    }
    a
}

fn make_nonsym_dense<F: BenchFloat>(m: usize, n: usize, seed_off: u64) -> Vec<F> {
    let mut a = vec![F::from_f64_lossy(0.0); m * n];
    for j in 0..n {
        for i in 0..m {
            let mut v = det_val((i as u64) * 131 + (j as u64) * 997 + seed_off);
            if i == j {
                v += (m.min(n) as f64).sqrt() + 2.0;
            }
            a[i + j * m] = F::from_f64_lossy(v);
        }
    }
    a
}

fn run_tier5_benchmarks<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    let fbytes = core::mem::size_of::<F>();
    println!("\n======================================================================");
    println!(" Tier 5 Benchmarks — backend={backend}, dtype={}", F::NAME);
    println!("======================================================================");

    // ------------------------------------------------------------------------
    // 1. Upper-triangular Cholesky: potrf_uplo(Upper) & potrs_uplo(Upper)
    // ------------------------------------------------------------------------
    println!("\n[1] Upper Cholesky (potrf_uplo / potrs_uplo, Uplo::Upper)");
    for &n in &[1024usize, 2048] {
        let nrhs = 32usize;
        let a_host = make_spd_dense::<F>(n);
        let b_host = make_nonsym_dense::<F>(n, nrhs, 55);
        let a_src = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
        let mut a_work = DenseMatrix::zeros(client, n, n);
        let mut b_work = DenseMatrix::from_col_major(client, n, nrhs, &b_host).unwrap();

        // Warmup
        a_work.copy_from(client, &a_src).unwrap();
        let _ = potrf_uplo_device_status(client, Uplo::Upper, &mut a_work).unwrap();
        potrs_uplo(client, Uplo::Upper, &a_work, &mut b_work).unwrap();
        sync_device(client);

        let iters = if n >= 2048 { 5 } else { 7 };
        let mut times_rf = Vec::with_capacity(iters);
        for _ in 0..iters {
            a_work.copy_from(client, &a_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = potrf_uplo_device_status(client, Uplo::Upper, &mut a_work).unwrap();
            sync_device(client);
            times_rf.push(t0.elapsed().as_secs_f64());
        }
        let rf_ms = median_secs(times_rf) * 1e3;
        let rf_gflops = ((n as f64).powi(3) / 3.0) / (rf_ms * 1e6);

        let mut times_rs = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut b_cur = DenseMatrix::from_col_major(client, n, nrhs, &b_host).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            potrs_uplo(client, Uplo::Upper, &a_work, &mut b_cur).unwrap();
            sync_device(client);
            times_rs.push(t0.elapsed().as_secs_f64());
        }
        let rs_ms = median_secs(times_rs) * 1e3;
        let rs_gflops = (2.0 * (n as f64) * (n as f64) * (nrhs as f64)) / (rs_ms * 1e6);

        println!(
            "  potrf(U) n={n:4}: {rf_ms:7.3} ms ({rf_gflops:7.1} GFLOP/s) | potrs(U) nrhs={nrhs}: {rs_ms:6.3} ms ({rs_gflops:6.1} GFLOP/s)"
        );
    }

    // ------------------------------------------------------------------------
    // 2. 64-bit CSR SpMV (csr_spmv_i64)
    // ------------------------------------------------------------------------
    println!("\n[2] 64-bit CSR SpMV (csr_spmv_i64)");
    for &g in &[200usize, 400] {
        let (n, rp32, ci32, vals) = build_poisson_2d::<F>(g, 0.1);
        let rp64: Vec<i64> = rp32.iter().map(|&x| x as i64).collect();
        let ci64: Vec<i64> = ci32.iter().map(|&x| x as i64).collect();
        let nnz = vals.len();
        let a64 = CsrMatrix64::from_host(client, n, n, &rp64, &ci64, &vals).unwrap();
        let x_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64)))
            .collect();
        let x = DeviceVec::from_slice(client, &x_host);
        let mut y = DeviceVec::zeros(client, n);

        // Warmup
        for _ in 0..3 {
            csr_spmv_i64(
                client,
                F::from_f64_lossy(1.0),
                &a64,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
        }
        sync_device(client);

        let mut times = Vec::with_capacity(15);
        for _ in 0..15 {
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
            times.push(t0.elapsed().as_secs_f64());
        }
        let ms = median_secs(times) * 1e3;
        // Bytes moved: rp64 (n+1)*8 + ci64 nnz*8 + vals nnz*fbytes + x+y 2*n*fbytes
        let bytes = ((n + 1) * 8 + nnz * (8 + fbytes) + 2 * n * fbytes) as f64;
        let gbs = bytes / (ms * 1e6);
        println!("  csr_spmv_i64 {g}x{g} (n={n:6}, nnz={nnz:7}): {ms:6.3} ms ({gbs:6.1} GB/s)");
    }

    // ------------------------------------------------------------------------
    // 3. Block-Sparse Row SpMV (bsr_spmv, b = 3, 4, 6)
    // ------------------------------------------------------------------------
    println!("\n[3] Block-Sparse Row SpMV (bsr_spmv)");
    for &(mb, b) in &[(30_000usize, 3usize), (25_000, 4), (15_000, 6)] {
        let (rp, ci, vals) = build_bsr_grid::<F>(mb, b);
        let nnzb = ci.len();
        let n = mb * b;
        let bsr = BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap();
        let x_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 19)))
            .collect();
        let x = DeviceVec::from_slice(client, &x_host);
        let mut y = DeviceVec::zeros(client, n);

        for _ in 0..3 {
            bsr_spmv(
                client,
                F::from_f64_lossy(1.0),
                &bsr,
                &x,
                F::from_f64_lossy(0.0),
                &mut y,
            )
            .unwrap();
        }
        sync_device(client);

        let mut times = Vec::with_capacity(15);
        for _ in 0..15 {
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
        let ms = median_secs(times) * 1e3;
        let scalar_nnz = nnzb * b * b;
        let bytes = ((mb + 1) * 4 + nnzb * 4 + scalar_nnz * fbytes + 2 * n * fbytes) as f64;
        let gbs = bytes / (ms * 1e6);
        println!(
            "  bsr_spmv b={b} (mb={mb:5}, nnzb={nnzb:6}, nnz={scalar_nnz:7}): {ms:6.3} ms ({gbs:6.1} GB/s)"
        );
    }

    // ------------------------------------------------------------------------
    // 4. Sparse Matrix Addition (csr_geam & CsrGeamPlan)
    // ------------------------------------------------------------------------
    println!("\n[4] Sparse Matrix Addition (csr_geam & CsrGeamPlan)");
    {
        let g = 150usize;
        let (n, rp_a, ci_a, vals_a) = build_poisson_2d::<F>(g, 0.5);
        // Shifted pattern B (diagonal + +/-2 offsets) so A and B partially overlap.
        let mut rp_b = Vec::with_capacity(n + 1);
        let mut ci_b = Vec::with_capacity(5 * n);
        let mut vals_b = Vec::with_capacity(5 * n);
        rp_b.push(0i32);
        for i in 0..n {
            if i >= 2 {
                ci_b.push((i - 2) as i32);
                vals_b.push(F::from_f64_lossy(-0.25));
            }
            ci_b.push(i as i32);
            vals_b.push(F::from_f64_lossy(1.5));
            if i + 2 < n {
                ci_b.push((i + 2) as i32);
                vals_b.push(F::from_f64_lossy(-0.25));
            }
            rp_b.push(ci_b.len() as i32);
        }
        let a = CsrMatrix::from_host(client, n, n, &rp_a, &ci_a, &vals_a).unwrap();
        let b = CsrMatrix::from_host(client, n, n, &rp_b, &ci_b, &vals_b).unwrap();

        let _ = csr_geam(
            client,
            F::from_f64_lossy(1.0),
            &a,
            F::from_f64_lossy(0.5),
            &b,
        )
        .unwrap();
        let plan = CsrGeamPlan::analyze(client, &a, &b).unwrap();
        let mut c_reuse = plan
            .compute(
                client,
                F::from_f64_lossy(1.0),
                &a,
                F::from_f64_lossy(0.5),
                &b,
            )
            .unwrap();
        sync_device(client);

        let mut times_full = Vec::with_capacity(11);
        for _ in 0..11 {
            let t0 = Instant::now();
            let _ = csr_geam(
                client,
                F::from_f64_lossy(1.0),
                &a,
                F::from_f64_lossy(0.5),
                &b,
            )
            .unwrap();
            sync_device(client);
            times_full.push(t0.elapsed().as_secs_f64());
        }
        let mut times_plan = Vec::with_capacity(15);
        for _ in 0..15 {
            let t0 = Instant::now();
            plan.update_values(
                client,
                F::from_f64_lossy(1.0),
                &a,
                F::from_f64_lossy(0.5),
                &b,
                &mut c_reuse,
            )
            .unwrap();
            sync_device(client);
            times_plan.push(t0.elapsed().as_secs_f64());
        }
        println!(
            "  csr_geam n={n} (nnz_c={}): full={:6.3} ms | plan_reuse={:6.3} ms",
            plan.nnz(),
            median_secs(times_full) * 1e3,
            median_secs(times_plan) * 1e3
        );
    }

    // ------------------------------------------------------------------------
    // 5. Sparse Matrix-Matrix Product & Gram (csr_spgemm, CsrSpgemmPlan, csr_gram)
    // ------------------------------------------------------------------------
    println!("\n[5] Sparse SpGEMM & Gram (csr_spgemm, CsrSpgemmPlan, csr_gram)");
    {
        let g = 120usize;
        let (n, rp, ci, vals) = build_poisson_2d::<F>(g, 0.25);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let _ = csr_spgemm(client, &a, &a).unwrap();
        let plan = CsrSpgemmPlan::analyze(client, &a, &a).unwrap();
        let mut c_reuse = plan.compute(client, &a, &a).unwrap();
        sync_device(client);

        let mut times_full = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            let _ = csr_spgemm(client, &a, &a).unwrap();
            sync_device(client);
            times_full.push(t0.elapsed().as_secs_f64());
        }
        let mut times_reuse = Vec::with_capacity(11);
        for _ in 0..11 {
            let t0 = Instant::now();
            plan.update_values(client, &a, &a, &mut c_reuse).unwrap();
            sync_device(client);
            times_reuse.push(t0.elapsed().as_secs_f64());
        }
        println!(
            "  csr_spgemm A*A (n={n}, nnz_a={}, nnz_c={}): full={:6.3} ms | plan_reuse={:6.3} ms",
            a.nnz(),
            plan.nnz(),
            median_secs(times_full) * 1e3,
            median_secs(times_reuse) * 1e3
        );

        // Gram J^T * J
        let (jm, jk) = (16_000usize, 8_000usize);
        let (j_rp, j_ci, j_vals) = build_rect_jacobian::<F>(jm, jk);
        let j_mat = CsrMatrix::from_host(client, jm, jk, &j_rp, &j_ci, &j_vals).unwrap();
        let g_out = csr_gram(client, &j_mat).unwrap();
        sync_device(client);

        let mut times_gram = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            let _ = csr_gram(client, &j_mat).unwrap();
            sync_device(client);
            times_gram.push(t0.elapsed().as_secs_f64());
        }
        println!(
            "  csr_gram J^T*J ({jm}x{jk}, nnz_j={}, nnz_g={}): {:6.3} ms",
            j_mat.nnz(),
            g_out.nnz(),
            median_secs(times_gram) * 1e3
        );
    }

    // ------------------------------------------------------------------------
    // 6. Multilevel Nested Dissection vs AMD on 24x24x24 3D Grid
    // ------------------------------------------------------------------------
    println!("\n[6] Multilevel Nested Dissection vs AMD (24x24x24 3D Grid, n=13,824)");
    {
        let (n, rp, ci, vals) = build_poisson_3d::<F>(24, 24, 24, 0.5);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 77)))
            .collect();
        let b = DeviceVec::from_slice(client, &b_host);
        let mut x = DeviceVec::zeros(client, n);

        for (label, ord) in [
            ("AMD", Ordering::Amd),
            ("NestedDissection", Ordering::NestedDissection),
        ] {
            let t_an = Instant::now();
            let mut chol = SparseCholesky::<R, F>::analyze(client, n, &rp, &ci, ord).unwrap();
            let an_ms = t_an.elapsed().as_secs_f64() * 1e3;

            // Warmup
            chol.factorize(client, &a).unwrap();
            chol.solve(client, &b, &mut x).unwrap();
            sync_device(client);

            let mut t_fac = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                chol.factorize(client, &a).unwrap();
                sync_device(client);
                t_fac.push(t0.elapsed().as_secs_f64());
            }
            let mut t_slv = Vec::with_capacity(7);
            for _ in 0..7 {
                let t0 = Instant::now();
                chol.solve(client, &b, &mut x).unwrap();
                sync_device(client);
                t_slv.push(t0.elapsed().as_secs_f64());
            }
            println!(
                "  {label:16}: nnz_l={:7}, analyze={an_ms:6.1} ms, factorize={:6.2} ms, solve={:5.2} ms",
                chol.symbolic().nnz_l(),
                median_secs(t_fac) * 1e3,
                median_secs(t_slv) * 1e3
            );
        }
    }

    // ------------------------------------------------------------------------
    // 7. Sparse Symmetric Indefinite L D L^T (SparseLdlt)
    // ------------------------------------------------------------------------
    println!("\n[7] Sparse Symmetric Indefinite L D L^T (SparseLdlt)");
    for &(label, kind, g, shift) in &[
        ("2D Helmholtz 64x64", 2usize, 64usize, -0.8f64),
        ("2D Helmholtz 80x80", 2, 80, -0.8),
        ("3D Indefinite 16^3", 3, 16, -1.0),
    ] {
        let (n, rp, ci, vals) = if kind == 2 {
            build_poisson_2d::<F>(g, shift)
        } else {
            build_poisson_3d::<F>(g, g, g, shift)
        };
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 333)))
            .collect();
        let b = DeviceVec::from_slice(client, &b_host);
        let mut x = DeviceVec::zeros(client, n);

        let t_an = Instant::now();
        let mut ldlt = SparseLdlt::<R, F>::analyze(client, n, &rp, &ci, Ordering::Amd).unwrap();
        let an_ms = t_an.elapsed().as_secs_f64() * 1e3;

        let inertia = ldlt.factorize(client, &a).unwrap();
        ldlt.solve(client, &b, &mut x).unwrap();
        sync_device(client);

        let mut t_fac = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = ldlt.factorize(client, &a).unwrap();
            sync_device(client);
            t_fac.push(t0.elapsed().as_secs_f64());
        }
        let mut t_slv = Vec::with_capacity(7);
        for _ in 0..7 {
            let t0 = Instant::now();
            ldlt.solve(client, &b, &mut x).unwrap();
            sync_device(client);
            t_slv.push(t0.elapsed().as_secs_f64());
        }
        println!(
            "  {label:18} (n={n:4}, nnz_l={:6}, inertia=+{}/-{}/0{}): analyze={an_ms:5.1} ms, factorize={:6.2} ms, solve={:5.2} ms",
            ldlt.symbolic().nnz_l(),
            inertia.positive,
            inertia.negative,
            inertia.zero,
            median_secs(t_fac) * 1e3,
            median_secs(t_slv) * 1e3
        );
    }

    // ------------------------------------------------------------------------
    // 8. Dense LU with Partial Pivoting (getrf & getrs)
    // ------------------------------------------------------------------------
    println!("\n[8] Dense LU with Partial Pivoting (getrf & getrs)");
    for &n in &[512usize, 1024, 2048] {
        let nrhs = 32usize;
        let a_host = make_nonsym_dense::<F>(n, n, 101);
        let b_host = make_nonsym_dense::<F>(n, nrhs, 202);
        let a_src = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
        let mut a_work = DenseMatrix::zeros(client, n, n);

        a_work.copy_from(client, &a_src).unwrap();
        let (piv, _) = getrf_device_status(client, &mut a_work).unwrap();
        let mut b_warm = DenseMatrix::from_col_major(client, n, nrhs, &b_host).unwrap();
        getrs(client, Transpose::NoTrans, &a_work, &piv, &mut b_warm).unwrap();
        sync_device(client);

        let iters = if n >= 2048 { 5 } else { 7 };
        let mut t_rf = Vec::with_capacity(iters);
        for _ in 0..iters {
            a_work.copy_from(client, &a_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = getrf_device_status(client, &mut a_work).unwrap();
            sync_device(client);
            t_rf.push(t0.elapsed().as_secs_f64());
        }
        let rf_ms = median_secs(t_rf) * 1e3;
        let rf_gflops = ((2.0 / 3.0) * (n as f64).powi(3)) / (rf_ms * 1e6);

        let mut t_rs = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut b_cur = DenseMatrix::from_col_major(client, n, nrhs, &b_host).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            getrs(client, Transpose::NoTrans, &a_work, &piv, &mut b_cur).unwrap();
            sync_device(client);
            t_rs.push(t0.elapsed().as_secs_f64());
        }
        let rs_ms = median_secs(t_rs) * 1e3;
        let rs_gflops = (2.0 * (n as f64) * (n as f64) * (nrhs as f64)) / (rs_ms * 1e6);
        println!(
            "  getrf n={n:4}: {rf_ms:7.3} ms ({rf_gflops:7.1} GFLOP/s) | getrs nrhs={nrhs}: {rs_ms:6.3} ms ({rs_gflops:6.1} GFLOP/s)"
        );
    }

    // ------------------------------------------------------------------------
    // 9. Dense Symmetric Eigensolver (syevd)
    // ------------------------------------------------------------------------
    println!("\n[9] Dense Symmetric Eigensolver (syevd, ValuesAndVectors)");
    for &n in &[256usize, 512, 1024] {
        let a_host = make_spd_dense::<F>(n);
        let a_src = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
        let mut a_work = DenseMatrix::zeros(client, n, n);

        a_work.copy_from(client, &a_src).unwrap();
        let _ = syevd(client, EigJob::ValuesAndVectors, Uplo::Lower, &a_work).unwrap();
        sync_device(client);

        let iters = if n >= 1024 { 3 } else { 5 };
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            a_work.copy_from(client, &a_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = syevd(client, EigJob::ValuesAndVectors, Uplo::Lower, &a_work).unwrap();
            sync_device(client);
            times.push(t0.elapsed().as_secs_f64());
        }
        let ms = median_secs(times) * 1e3;
        println!("  syevd n={n:4}: {ms:8.3} ms");
    }

    // ------------------------------------------------------------------------
    // 10. Dense Thin SVD (gesvd)
    // ------------------------------------------------------------------------
    println!("\n[10] Dense Thin SVD (gesvd, SvdJob::Thin)");
    for &(m, n) in &[(512usize, 512usize), (2048, 256)] {
        let a_host = make_nonsym_dense::<F>(m, n, 404);
        let a_src = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();
        let mut a_work = DenseMatrix::zeros(client, m, n);

        a_work.copy_from(client, &a_src).unwrap();
        let _ = gesvd(client, SvdJob::Thin, &a_work).unwrap();
        sync_device(client);

        let iters = 3usize;
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            a_work.copy_from(client, &a_src).unwrap();
            sync_device(client);
            let t0 = Instant::now();
            let _ = gesvd(client, SvdJob::Thin, &a_work).unwrap();
            sync_device(client);
            times.push(t0.elapsed().as_secs_f64());
        }
        let ms = median_secs(times) * 1e3;
        println!("  gesvd {m:4}x{n:<4}: {ms:8.3} ms");
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::default());
        run_tier5_benchmarks::<CudaRuntime, f64>(&client, "cuda");
        run_tier5_benchmarks::<CudaRuntime, f32>(&client, "cuda");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_tier5_benchmarks::<WgpuRuntime, f64>(&client, "wgpu-spirv");
        run_tier5_benchmarks::<WgpuRuntime, f32>(&client, "wgpu-spirv");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_tier5_benchmarks::<WgpuRuntime, f32>(&client, "wgpu");
    }
}
