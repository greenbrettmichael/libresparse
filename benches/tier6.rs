//! Tier 6 GPU benchmark suite for `libresparse`:
//! 1. Generalized Symmetric-Definite Eigensolver (`sygvd`, `Ax = λBx`, `n = 512, 1024`)
//! 2. Strided-Batched Dense LU (`getrf_strided_batched_device_status`, `getrs_strided_batched`)
//! 3. Strided-Batched Dense QR (`geqrf_strided_batched`, `qr_solve_strided_batched`)
//! 4. Sparse Direct Unsymmetric Multifrontal LU (`SparseLu` — 2D 128², 2D 256², 3D 24³)
//! 5. Sparse Direct Multifrontal Householder QR (`SparseQr` — 2D LS 48² & 80²)
//!
//! Run with:
//! - `cargo bench --bench tier6 --features cuda`
//! - `cargo bench --bench tier6 --features wgpu-spirv`
//! - `cargo bench --bench tier6 --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    BatchedDenseMatrix, CsrMatrix, DenseMatrix, DeviceVec, EigJob, GenEigType, Ordering, SparseLu,
    SparseQr, Transpose, Uplo, geqrf_strided_batched, getrf_strided_batched_device_status,
    getrs_strided_batched, qr_solve_strided_batched, sygvd,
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
            vals.push(F::from_f64_lossy(4.5 + bx.abs() + by.abs()));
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

fn build_convdiff_3d<F: BenchFloat>(
    nx: usize,
    ny: usize,
    nz: usize,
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
                    row.push((idx(x, y, z - 1), -1.3));
                }
                if y > 0 {
                    row.push((idx(x, y - 1, z), -1.2));
                }
                if x > 0 {
                    row.push((idx(x - 1, y, z), -1.1));
                }
                row.push((u, 7.2));
                if x + 1 < nx {
                    row.push((idx(x + 1, y, z), -0.7));
                }
                if y + 1 < ny {
                    row.push((idx(x, y + 1, z), -0.6));
                }
                if z + 1 < nz {
                    row.push((idx(x, y, z + 1), -0.5));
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

fn build_rect_grid_ls<F: BenchFloat>(
    nx: usize,
    ny: usize,
) -> (usize, usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut rp = Vec::new();
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);

    for iy in 0..ny {
        for ix in 0..(nx - 1) {
            let u = iy * nx + ix;
            let v = u + 1;
            let w = 1.0 + 0.1 * det_val((u as u64) * 31 + 7);
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(-w));
            ci.push(v as i32);
            vals.push(F::from_f64_lossy(w));
            rp.push(ci.len() as i32);
        }
    }
    for iy in 0..(ny - 1) {
        for ix in 0..nx {
            let u = iy * nx + ix;
            let v = u + nx;
            let w = 1.0 + 0.1 * det_val((u as u64) * 47 + 19);
            ci.push(u as i32);
            vals.push(F::from_f64_lossy(-w));
            ci.push(v as i32);
            vals.push(F::from_f64_lossy(w));
            rp.push(ci.len() as i32);
        }
    }
    for u in 0..n {
        let w = 0.8 + 0.3 * det_val((u as u64) * 13 + 3).abs();
        ci.push(u as i32);
        vals.push(F::from_f64_lossy(w));
        rp.push(ci.len() as i32);
    }
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let a = iy * nx + ix;
            let b = a + 1;
            let c = a + nx;
            ci.push(a as i32);
            vals.push(F::from_f64_lossy(0.4));
            ci.push(b as i32);
            vals.push(F::from_f64_lossy(-0.25));
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(0.35));
            rp.push(ci.len() as i32);
        }
    }

    let m = rp.len() - 1;
    (m, n, rp, ci, vals)
}

fn bench_sygvd<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== 1. Generalized Symmetric Eigensolver sygvd ({backend}, {}) ===",
        F::NAME
    );
    for &n in &[512usize, 1024] {
        let mut a_host = vec![F::from_f64_lossy(0.0); n * n];
        let mut b_host = vec![F::from_f64_lossy(0.0); n * n];
        let diag_b = (n as f64) * 1.5 + 10.0;
        for j in 0..n {
            for i in 0..=j {
                let va = det_val((i as u64) * 53 + (j as u64) * 293 + 7);
                let vb = if i == j {
                    diag_b
                } else {
                    0.25 * det_val((i as u64) * 131 + (j as u64) * 997 + 11)
                };
                a_host[i + j * n] = F::from_f64_lossy(va);
                a_host[j + i * n] = F::from_f64_lossy(va);
                b_host[i + j * n] = F::from_f64_lossy(vb);
                b_host[j + i * n] = F::from_f64_lossy(vb);
            }
        }
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_host).unwrap();
        let b_dev = DenseMatrix::from_col_major(client, n, n, &b_host).unwrap();

        // Warmup
        let _ = sygvd(
            client,
            GenEigType::AxEqLambdaBx,
            EigJob::ValuesAndVectors,
            Uplo::Lower,
            &a_dev,
            &b_dev,
        )
        .unwrap();
        sync_device(client);

        let iters = if n <= 512 { 5 } else { 3 };
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = sygvd(
                client,
                GenEigType::AxEqLambdaBx,
                EigJob::ValuesAndVectors,
                Uplo::Lower,
                &a_dev,
                &b_dev,
            )
            .unwrap();
            sync_device(client);
            samples.push(t0.elapsed().as_secs_f64());
        }
        let ms = median_secs(samples) * 1e3;
        println!("  sygvd (Ax=lBx, Vec, Lower) n={n:4}: {ms:8.2} ms");
    }
}

fn bench_batched_lu<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== 2. Strided-Batched Dense LU ({backend}, {}) ===",
        F::NAME
    );
    for &(batch, n, nrhs) in &[
        (65536usize, 6usize, 1usize),
        (16384, 16, 4),
        (4096, 32, 4),
        (512, 64, 4),
    ] {
        let mut a_host = vec![F::from_f64_lossy(0.0); batch * n * n];
        let mut b_host = vec![F::from_f64_lossy(0.0); batch * n * nrhs];
        for b in 0..batch {
            let seed_b = (b as u64) * 9973;
            for j in 0..n {
                for i in 0..n {
                    let mut v = det_val(seed_b + (j as u64) * 131 + (i as u64) * 17 + 3);
                    if i == j {
                        v += (n as f64) + 2.0;
                    }
                    a_host[b * n * n + i + j * n] = F::from_f64_lossy(v);
                }
            }
            for j in 0..nrhs {
                for i in 0..n {
                    b_host[b * n * nrhs + i + j * n] =
                        F::from_f64_lossy(det_val(seed_b + (j as u64) * 53 + (i as u64) * 7 + 1));
                }
            }
        }
        let a_src = BatchedDenseMatrix::from_col_major(client, batch, n, n, &a_host).unwrap();
        let b_src = BatchedDenseMatrix::from_col_major(client, batch, n, nrhs, &b_host).unwrap();

        // Warmup
        let mut a_work = a_src.clone_device(client);
        let (piv, _) = getrf_strided_batched_device_status(client, &mut a_work).unwrap();
        let mut b_work = b_src.clone_device(client);
        getrs_strided_batched(client, Transpose::NoTrans, &a_work, &piv, &mut b_work).unwrap();
        sync_device(client);

        let iters = 7;
        let mut t_getrf = Vec::with_capacity(iters);
        let mut t_getrs = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut a_cur = a_src.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            let (p, _) = getrf_strided_batched_device_status(client, &mut a_cur).unwrap();
            sync_device(client);
            t_getrf.push(t0.elapsed().as_secs_f64());

            let mut b_cur = b_src.clone_device(client);
            sync_device(client);
            let t1 = Instant::now();
            getrs_strided_batched(client, Transpose::NoTrans, &a_cur, &p, &mut b_cur).unwrap();
            sync_device(client);
            t_getrs.push(t1.elapsed().as_secs_f64());
        }
        let ms_f = median_secs(t_getrf) * 1e3;
        let ms_s = median_secs(t_getrs) * 1e3;
        let flops_f = (batch as f64) * (2.0 / 3.0) * (n as f64).powi(3);
        let gflops_f = flops_f / (ms_f * 1e6);
        println!(
            "  batched LU batch={batch:5} n={n:2} nrhs={nrhs}: getrf={ms_f:7.3} ms ({gflops_f:6.1} GFLOP/s) | getrs={ms_s:7.3} ms"
        );
    }
}

fn bench_batched_qr<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== 3. Strided-Batched Dense QR ({backend}, {}) ===",
        F::NAME
    );
    for &(batch, m, n, nrhs) in &[
        (16384usize, 16usize, 8usize, 1usize),
        (4096, 32, 16, 1),
        (512, 64, 32, 1),
    ] {
        let mut a_host = vec![F::from_f64_lossy(0.0); batch * m * n];
        let mut b_host = vec![F::from_f64_lossy(0.0); batch * m * nrhs];
        for b in 0..batch {
            let seed_b = (b as u64) * 7919;
            for j in 0..n {
                for i in 0..m {
                    let mut v = det_val(seed_b + (j as u64) * 131 + (i as u64) * 17 + 5);
                    if i == j {
                        v += 3.0;
                    }
                    a_host[b * m * n + i + j * m] = F::from_f64_lossy(v);
                }
            }
            for j in 0..nrhs {
                for i in 0..m {
                    b_host[b * m * nrhs + i + j * m] =
                        F::from_f64_lossy(det_val(seed_b + (j as u64) * 37 + (i as u64) * 11 + 2));
                }
            }
        }
        let a_src = BatchedDenseMatrix::from_col_major(client, batch, m, n, &a_host).unwrap();
        let b_src = BatchedDenseMatrix::from_col_major(client, batch, m, nrhs, &b_host).unwrap();

        // Warmup
        let mut a_w = a_src.clone_device(client);
        let _ = geqrf_strided_batched(client, &mut a_w).unwrap();
        let mut a_w2 = a_src.clone_device(client);
        let _ = qr_solve_strided_batched(client, &mut a_w2, &b_src).unwrap();
        sync_device(client);

        let iters = 7;
        let mut t_qr = Vec::with_capacity(iters);
        let mut t_solve = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut a_cur = a_src.clone_device(client);
            sync_device(client);
            let t0 = Instant::now();
            let _ = geqrf_strided_batched(client, &mut a_cur).unwrap();
            sync_device(client);
            t_qr.push(t0.elapsed().as_secs_f64());

            let mut a_cur2 = a_src.clone_device(client);
            sync_device(client);
            let t1 = Instant::now();
            let _ = qr_solve_strided_batched(client, &mut a_cur2, &b_src).unwrap();
            sync_device(client);
            t_solve.push(t1.elapsed().as_secs_f64());
        }
        let ms_qr = median_secs(t_qr) * 1e3;
        let ms_sv = median_secs(t_solve) * 1e3;
        let flops_qr = (batch as f64)
            * (2.0 * (m as f64) * (n as f64).powi(2) - (2.0 / 3.0) * (n as f64).powi(3));
        let gflops_qr = flops_qr / (ms_qr * 1e6);
        println!(
            "  batched QR batch={batch:5} {m:2}x{n:2}: geqrf={ms_qr:7.3} ms ({gflops_qr:6.1} GFLOP/s) | qr_solve={ms_sv:7.3} ms"
        );
    }
}

fn bench_sparse_lu<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    struct LuWorkload<F> {
        label: &'static str,
        n: usize,
        rp: Vec<i32>,
        ci: Vec<i32>,
        vals: Vec<F>,
        ord: Ordering,
    }
    println!(
        "\n=== 4. Sparse Direct Unsymmetric LU ({backend}, {}) ===",
        F::NAME
    );
    let workloads = {
        let (n1, rp1, ci1, v1) = build_convdiff_2d::<F>(128, 0.6, -0.4);
        let (n2, rp2, ci2, v2) = build_convdiff_2d::<F>(256, 0.6, -0.4);
        let (n3, rp3, ci3, v3) = build_convdiff_3d::<F>(24, 24, 24);
        vec![
            LuWorkload {
                label: "2D 128x128 (ND)",
                n: n1,
                rp: rp1,
                ci: ci1,
                vals: v1,
                ord: Ordering::NestedDissection,
            },
            LuWorkload {
                label: "2D 256x256 (ND)",
                n: n2,
                rp: rp2,
                ci: ci2,
                vals: v2,
                ord: Ordering::NestedDissection,
            },
            LuWorkload {
                label: "3D 24x24x24 (ND)",
                n: n3,
                rp: rp3,
                ci: ci3,
                vals: v3,
                ord: Ordering::NestedDissection,
            },
        ]
    };

    for LuWorkload {
        label,
        n,
        rp,
        ci,
        vals,
        ord,
    } in workloads
    {
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 * 17 + 3)))
            .collect();
        let b_vec = DeviceVec::from_slice(client, &b_host);
        let mut x_vec = DeviceVec::zeros(client, n);
        let b_mat = DenseMatrix::from_col_major(
            client,
            n,
            4,
            &(0..(n * 4))
                .map(|i| F::from_f64_lossy(det_val(i as u64 * 31 + 5)))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut x_mat = DenseMatrix::zeros(client, n, 4);

        let t_sym0 = Instant::now();
        let mut solver = SparseLu::<R, F>::analyze(client, n, &rp, &ci, ord).unwrap();
        sync_device(client);
        let ms_sym = t_sym0.elapsed().as_secs_f64() * 1e3;

        // Warmup
        solver.factorize(client, &a).unwrap();
        solver.solve(client, &b_vec, &mut x_vec).unwrap();
        solver.solve_mat(client, &b_mat, &mut x_mat).unwrap();
        sync_device(client);

        let iters = 5;
        let mut t_fac = Vec::with_capacity(iters);
        let mut t_s1 = Vec::with_capacity(iters);
        let mut t_s4 = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = solver.factorize_device_status(client, &a).unwrap();
            sync_device(client);
            t_fac.push(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            solver.solve(client, &b_vec, &mut x_vec).unwrap();
            sync_device(client);
            t_s1.push(t1.elapsed().as_secs_f64());

            let t2 = Instant::now();
            solver.solve_mat(client, &b_mat, &mut x_mat).unwrap();
            sync_device(client);
            t_s4.push(t2.elapsed().as_secs_f64());
        }
        println!(
            "  SparseLu {label:16} n={n:6} nnzL+U={:7} maxF={:4} | sym={ms_sym:6.1}ms fac={:7.2}ms sol1={:6.2}ms sol4={:6.2}ms",
            solver.symbolic().nnz_lu(),
            solver.symbolic().max_front_size(),
            median_secs(t_fac) * 1e3,
            median_secs(t_s1) * 1e3,
            median_secs(t_s4) * 1e3,
        );
    }
}

fn bench_sparse_qr<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    println!(
        "\n=== 5. Sparse Direct Multifrontal QR ({backend}, {}) ===",
        F::NAME
    );
    for &(label, nx, ny, ord_idx) in &[
        ("2D LS 48x48 (COLAMD)", 48usize, 48usize, 0usize),
        ("2D LS 48x48 (ND)", 48, 48, 1),
        ("2D LS 80x80 (ND)", 80, 80, 1),
    ] {
        let ord = if ord_idx == 0 {
            Ordering::Colamd
        } else {
            Ordering::NestedDissection
        };
        let (m, n, rp, ci, vals) = build_rect_grid_ls::<F>(nx, ny);
        let a = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
        let b_vec = DeviceVec::from_slice(
            client,
            &(0..m)
                .map(|i| F::from_f64_lossy(det_val(i as u64 * 19 + 7)))
                .collect::<Vec<_>>(),
        );
        let mut x_vec = DeviceVec::zeros(client, n);
        let b_mat = DenseMatrix::from_col_major(
            client,
            m,
            4,
            &(0..(m * 4))
                .map(|i| F::from_f64_lossy(det_val(i as u64 * 29 + 11)))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut x_mat = DenseMatrix::zeros(client, n, 4);

        let t_sym0 = Instant::now();
        let mut qr = SparseQr::<R, F>::analyze(client, m, n, &rp, &ci, ord).unwrap();
        sync_device(client);
        let ms_sym = t_sym0.elapsed().as_secs_f64() * 1e3;

        // Warmup
        qr.factorize(client, &a).unwrap();
        qr.solve_ls(client, &b_vec, &mut x_vec).unwrap();
        qr.solve_ls_mat(client, &b_mat, &mut x_mat).unwrap();
        sync_device(client);

        let iters = 5;
        let mut t_fac = Vec::with_capacity(iters);
        let mut t_s1 = Vec::with_capacity(iters);
        let mut t_s4 = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            qr.factorize(client, &a).unwrap();
            sync_device(client);
            t_fac.push(t0.elapsed().as_secs_f64());

            let t1 = Instant::now();
            qr.solve_ls(client, &b_vec, &mut x_vec).unwrap();
            sync_device(client);
            t_s1.push(t1.elapsed().as_secs_f64());

            let t2 = Instant::now();
            qr.solve_ls_mat(client, &b_mat, &mut x_mat).unwrap();
            sync_device(client);
            t_s4.push(t2.elapsed().as_secs_f64());
        }
        println!(
            "  SparseQr {label:20} {m:5}x{n:4} nnzR={:7} maxH={:4} | sym={ms_sym:6.1}ms fac={:7.2}ms ls1={:6.2}ms ls4={:6.2}ms",
            qr.symbolic().nnz_r(),
            qr.symbolic().max_front_height(),
            median_secs(t_fac) * 1e3,
            median_secs(t_s1) * 1e3,
            median_secs(t_s4) * 1e3,
        );
    }
}

fn run_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend: &str) {
    bench_sygvd::<R, F>(client, backend);
    bench_batched_lu::<R, F>(client, backend);
    bench_batched_qr::<R, F>(client, backend);
    bench_sparse_lu::<R, F>(client, backend);
    bench_sparse_qr::<R, F>(client, backend);
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        use cubecl::cuda::{CudaDevice, CudaRuntime};
        let client = CudaRuntime::client(&CudaDevice::default());
        run_suite::<CudaRuntime, f64>(&client, "CUDA");
        run_suite::<CudaRuntime, f32>(&client, "CUDA");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_suite::<WgpuRuntime, f64>(&client, "WGPU-SPIRV");
        run_suite::<WgpuRuntime, f32>(&client, "WGPU-SPIRV");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_suite::<WgpuRuntime, f32>(&client, "WGPU-WGSL");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu")))]
    {
        eprintln!(
            "Enable --features cuda, --features wgpu-spirv, or --features wgpu to run tier6 benchmarks."
        );
    }
}
