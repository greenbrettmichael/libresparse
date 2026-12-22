//! Tier 11 scaled GPU benchmark suite for `libresparse` matching
//! `benches/tier11_cuda_baseline.cpp` on identical workloads:
//! 1. Non-Symmetric Dense Eigensolver & Real Schur (`gehrd`, `gees`, `geev`, `n = 256, 512`)
//! 2. Dense Symmetric Indefinite Bunch-Kaufman Factorization & Solve (`sytrf`, `sytrs`, `n = 512, 1024, 2048`)
//! 3. Low-Rank Cholesky & QR Updates (`cholupdate`, `cholupdate_rank_k`, `qrupdate_rank1`, `qr_insert_col`)
//! 4. Variable-Size Batched BLAS/LAPACK (`1,000` heterogeneous `4..64` blocks: `gemm`, `trsm`, `potrf`, `getrf`, `geqrf`)
//! 5. Strided-Batched Spectral Solvers (`syevd_strided_batched`, `gesvd_strided_batched`: `10K×3`, `4096×8`, `1024×16`, `256×32`)
//!
//! Run with:
//! - `cargo bench --bench tier11 --features cuda`
//! - `cargo bench --bench tier11 --features wgpu-spirv`
//! - `cargo bench --bench tier11 --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    BatchedDenseMatrix, DenseMatrix, DeviceVec, Diag, EigJob, GeevJob, SchurJob, Side, SvdJob,
    Transpose, UpdateSign, Uplo, VariableBatchedMatrix, cholupdate, cholupdate_rank_k, gees, geev,
    gehrd, gemm_vbatched, geqrf, geqrf_vbatched, gesvd_strided_batched, getrf_vbatched, ormqr,
    potrf, potrf_vbatched, qr_insert_col, qrupdate_rank1, syevd_strided_batched, sytrf, sytrs,
    trsm_vbatched,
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
    let mut a = vec![0.0f64; n * n];
    // SPD top-left block
    for c in 0..n_pos {
        for r in c..n_pos {
            let v = if r == c {
                6.0 + 0.002 * (r as f64)
            } else {
                0.25 * det_val(seed_base + (r * n + c) as u64) * inv_n.sqrt()
            };
            a[r + c * n] = v;
            a[c + r * n] = v;
        }
    }
    // Off-diagonal constraint block (bottom-right stays 0 -> saddle point)
    for r in 0..n_neg {
        for c in 0..n_pos {
            let v = if c == r {
                2.5
            } else {
                0.15 * det_val(seed_base + 1_000_000 + (r * n_pos + c) as u64) * inv_n.sqrt()
            };
            a[(n_pos + r) + c * n] = v;
            a[c + (n_pos + r) * n] = v;
        }
    }
    // Small negative diagonal perturbation on half of bottom-right, leaving half exact zero
    // to exercise both 1x1 negative and 2x2 Bunch-Kaufman pivots.
    for r in 0..(n_neg / 2) {
        let idx = n_pos + r;
        a[idx + idx * n] = -0.25;
    }
    a.into_iter().map(F::from_f64_lossy).collect()
}

fn make_spd_host<F: BenchFloat>(n: usize, seed_base: u64) -> Vec<F> {
    let inv_sq = 1.0 / (n as f64).sqrt();
    let mut a = vec![0.0f64; n * n];
    for c in 0..n {
        for r in c..n {
            let v = if r == c {
                (n as f64).sqrt() + 4.0 + 0.001 * (r as f64)
            } else {
                0.2 * det_val(seed_base + (r * n + c) as u64) * inv_sq
            };
            a[r + c * n] = v;
            a[c + r * n] = v;
        }
    }
    a.into_iter().map(F::from_f64_lossy).collect()
}

fn bench_geev_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!("\n--- 1. Non-Symmetric Eigensolver & Real Schur (gehrd / gees / geev) ---");
    for &(n, reps) in &[(256usize, 3usize), (512usize, 3usize)] {
        let a_h = make_nonsym_host::<F>(n, 10_000 + n as u64 * 17);
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();

        // Warmup
        let _ = gehrd(client, &a_dev).unwrap();
        let _ = gees(client, &a_dev, SchurJob::SchurOnly).unwrap();
        let _ = geev(client, &a_dev, GeevJob::None, GeevJob::None).unwrap();
        let _ = geev(client, &a_dev, GeevJob::None, GeevJob::Compute).unwrap();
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

            let t0 = Instant::now();
            let _ = gees(client, &a_dev, SchurJob::SchurAndVectors).unwrap();
            sync_device(client);
            t_gees_vec.push(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            let _ = geev(client, &a_dev, GeevJob::None, GeevJob::None).unwrap();
            sync_device(client);
            t_geev_val.push(t0.elapsed().as_secs_f64() * 1e3);

            let t0 = Instant::now();
            let _ = geev(client, &a_dev, GeevJob::None, GeevJob::Compute).unwrap();
            sync_device(client);
            t_geev_vr.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        println!(
            "[GEEV n={n:>4} {}] gehrd={:>7.2} ms | gees(T)={:>7.2} ms | gees(T,Z)={:>7.2} ms | geev(val)={:>7.2} ms | geev(VR)={:>7.2} ms",
            F::NAME,
            median_ms(t_gehrd),
            median_ms(t_gees_only),
            median_ms(t_gees_vec),
            median_ms(t_geev_val),
            median_ms(t_geev_vr),
        );
    }
}

fn bench_sytrf_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!("\n--- 2. Dense Symmetric Indefinite Bunch-Kaufman (sytrf / sytrs, nrhs=32) ---");
    let nrhs = 32usize;
    for &(n, reps) in &[(512usize, 5usize), (1024usize, 5usize), (2048usize, 3usize)] {
        let a_h = make_kkt_indefinite_host::<F>(n, 20_000 + n as u64 * 31);
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
        let b_h: Vec<F> = (0..(n * nrhs))
            .map(|i| F::from_f64_lossy(det_val(25_000 + i as u64)))
            .collect();
        let b_dev = DenseMatrix::from_col_major(client, n, nrhs, &b_h).unwrap();

        // Warmup
        let mut fac_w = a_dev.clone_device(client);
        let piv_w = sytrf(client, Uplo::Lower, &mut fac_w).unwrap();
        let mut x_w = b_dev.clone_device(client);
        sytrs(client, Uplo::Lower, &fac_w, &piv_w, &mut x_w).unwrap();
        sync_device(client);

        let mut t_fac = Vec::new();
        let mut t_solve = Vec::new();
        let mut fac_keep = a_dev.clone_device(client);
        let mut piv_keep = piv_w;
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
            "[SYTRF n={n:>4} {}] sytrf={:>7.2} ms | sytrs(nrhs={nrhs})={:>6.2} ms | inertia=(+{}, -{}, 0={})",
            F::NAME,
            median_ms(t_fac),
            median_ms(t_solve),
            inrt.positive,
            inrt.negative,
            inrt.zero,
        );
    }
}

fn bench_rank_updates_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!("\n--- 3. Low-Rank Cholesky & QR Updates vs Full Refactorization ---");
    let rank_k = 8usize;
    for &(n, reps) in &[(512usize, 5usize), (1024usize, 5usize), (2048usize, 3usize)] {
        let a_h = make_spd_host::<F>(n, 30_000 + n as u64 * 13);
        let a_dev = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();

        let mut l_base = a_dev.clone_device(client);
        potrf(client, &mut l_base).unwrap();

        let mut qr_work = a_dev.clone_device(client);
        let tau = geqrf(client, &mut qr_work).unwrap();
        let mut eye_h = vec![F::from_f64_lossy(0.0); n * n];
        for i in 0..n {
            eye_h[i + i * n] = F::from_f64_lossy(1.0);
        }
        let mut q_base = DenseMatrix::from_col_major(client, n, n, &eye_h).unwrap();
        ormqr(client, Transpose::NoTrans, &qr_work, &tau, &mut q_base).unwrap();
        // Copy upper triangle of qr_work into r_base
        let qr_h = qr_work.to_col_major_vec(client).unwrap();
        let mut r_h = vec![F::from_f64_lossy(0.0); n * n];
        for c in 0..n {
            for r in 0..=c {
                r_h[r + c * n] = qr_h[r + c * n];
            }
        }
        let r_base = DenseMatrix::from_col_major(client, n, n, &r_h).unwrap();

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

        // Warmup
        {
            let mut l = l_base.clone_device(client);
            cholupdate(client, Uplo::Lower, &mut l, &x_dev, UpdateSign::Update).unwrap();
            let mut l2 = l_base.clone_device(client);
            cholupdate_rank_k(client, Uplo::Lower, &mut l2, &xk_dev, UpdateSign::Update).unwrap();
            let mut q = q_base.clone_device(client);
            let mut r = r_base.clone_device(client);
            qrupdate_rank1(client, &mut q, &mut r, &x_dev, &v_dev).unwrap();
            let mut q2 = q_base.clone_device(client);
            let _ = qr_insert_col(client, &mut q2, &r_base, n / 2, &x_dev).unwrap();
            let mut p = a_dev.clone_device(client);
            potrf(client, &mut p).unwrap();
            let mut g = a_dev.clone_device(client);
            let _ = geqrf(client, &mut g).unwrap();
            sync_device(client);
        }

        let mut t_chol1 = Vec::new();
        let mut t_cholk = Vec::new();
        let mut t_potrf = Vec::new();
        let mut t_qr1 = Vec::new();
        let mut t_qrins = Vec::new();
        let mut t_geqrf = Vec::new();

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
            "[RANK n={n:>4} {}] chol1={:>6.3} ms | chol_k8={:>6.3} ms | potrf={:>6.3} ms | qr_r1={:>6.3} ms | qr_ins={:>6.3} ms | geqrf={:>6.3} ms",
            F::NAME,
            median_ms(t_chol1),
            median_ms(t_cholk),
            median_ms(t_potrf),
            median_ms(t_qr1),
            median_ms(t_qrins),
            median_ms(t_geqrf),
        );
    }
}

fn bench_vbatched_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!("\n--- 4. Variable-Size Batched BLAS/LAPACK (1,000 heterogeneous 4..64 blocks) ---");
    let batch = 1000usize;
    let table: [usize; 8] = [4, 8, 12, 16, 24, 32, 48, 64];
    let nrhs_trsm = 16usize;

    let mut a_spd_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);
    let mut a_gen_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);
    let mut b_sq_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);
    let mut b_rhs_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);
    let mut c_sq_blocks: Vec<(usize, usize, Vec<F>)> = Vec::with_capacity(batch);

    for bi in 0..batch {
        let s = table[bi % table.len()];
        let spd = make_spd_host::<F>(s, 40_000 + bi as u64 * 131);
        let mat_g = make_nonsym_host::<F>(s, 50_000 + bi as u64 * 137);
        let bsq: Vec<F> = (0..(s * s))
            .map(|i| F::from_f64_lossy(det_val(60_000 + (bi * 4096 + i) as u64)))
            .collect();
        let brhs: Vec<F> = (0..(s * nrhs_trsm))
            .map(|i| F::from_f64_lossy(det_val(70_000 + (bi * 1024 + i) as u64)))
            .collect();
        let csq = vec![F::from_f64_lossy(0.0); s * s];
        a_spd_blocks.push((s, s, spd));
        a_gen_blocks.push((s, s, mat_g));
        b_sq_blocks.push((s, s, bsq));
        b_rhs_blocks.push((s, nrhs_trsm, brhs));
        c_sq_blocks.push((s, s, csq));
    }

    fn as_refs<T>(v: &[(usize, usize, Vec<T>)]) -> Vec<(usize, usize, &[T])> {
        v.iter().map(|(r, c, d)| (*r, *c, d.as_slice())).collect()
    }
    let a_spd_v = VariableBatchedMatrix::from_host_blocks(client, &as_refs(&a_spd_blocks)).unwrap();
    let a_gen_v = VariableBatchedMatrix::from_host_blocks(client, &as_refs(&a_gen_blocks)).unwrap();
    let b_sq_v = VariableBatchedMatrix::from_host_blocks(client, &as_refs(&b_sq_blocks)).unwrap();
    let b_rhs_v = VariableBatchedMatrix::from_host_blocks(client, &as_refs(&b_rhs_blocks)).unwrap();
    let mut c_sq_v =
        VariableBatchedMatrix::from_host_blocks(client, &as_refs(&c_sq_blocks)).unwrap();

    // Pre-factorized SPD for trsm_vbatched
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
        "[VBAT 1000x(4..64) {}] gemm={:>6.3} ms | trsm={:>6.3} ms | potrf={:>6.3} ms | getrf={:>6.3} ms | geqrf={:>6.3} ms",
        F::NAME,
        median_ms(t_gemm),
        median_ms(t_trsm),
        median_ms(t_potrf),
        median_ms(t_getrf),
        median_ms(t_geqrf),
    );
}

fn bench_batched_spectral_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!("\n--- 5. Strided-Batched Spectral Solvers (syevd / gesvd strided batched) ---");
    for &(batch, n, reps) in &[
        (10_000usize, 3usize, 5usize),
        (4_096usize, 8usize, 5usize),
        (1_024usize, 16usize, 5usize),
        (256usize, 32usize, 5usize),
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

        // Warmup
        let _ = syevd_strided_batched(client, Uplo::Lower, EigJob::ValuesAndVectors, &sym_dev)
            .unwrap();
        let _ = gesvd_strided_batched(client, SvdJob::Thin, &gen_dev).unwrap();
        sync_device(client);

        let mut t_syev = Vec::new();
        let mut t_gesvd = Vec::new();
        for _ in 0..reps {
            sync_device(client);
            let t0 = Instant::now();
            let _ =
                syevd_strided_batched(client, Uplo::Lower, EigJob::ValuesAndVectors, &sym_dev)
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
            "[BSPEC {batch:>5}x({n:>2}x{n:<2}) {}] syevd_batched={:>7.3} ms | gesvd_batched={:>7.3} ms",
            F::NAME,
            median_ms(t_syev),
            median_ms(t_gesvd),
        );
    }
}

fn run_backend<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend_name: &str) {
    println!("\n======================================================================");
    println!("  Tier 11 Benchmark — {backend_name} ({})", F::NAME);
    println!("======================================================================");

    bench_geev_suite::<R, F>(client);
    bench_sytrf_suite::<R, F>(client);
    bench_rank_updates_suite::<R, F>(client);
    bench_vbatched_suite::<R, F>(client);
    bench_batched_spectral_suite::<R, F>(client);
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
        eprintln!(
            "Enable --features cuda, --features wgpu-spirv, or --features wgpu to run tier11 benchmarks."
        );
    }
}
