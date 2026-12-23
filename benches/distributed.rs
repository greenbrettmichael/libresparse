//! Benchmark suite for Multi-GPU & Distributed Linear Algebra (`cuDSS MG` & `cuSPARSE Mg` parity).
//!
//! Automatically discovers all visible NVIDIA CUDA GPUs and NVLink / PCIe P2P topology:
//! - On multi-GPU hosts (e.g., RunPod 2x/4x/8x H100/A100/RTX pods), scales across distinct physical GPUs.
//! - On single-GPU hosts, benchmarks multi-rank execution (`P = 1, 2, 4`) on GPU 0 for baseline & overhead checks.
//!
//! Run with:
//! ```bash
//! cargo bench --bench distributed --features cuda
//! ```

use std::time::Instant;

use libresparse::{
    Backend, BlockJacobiLocalSolver, Communicator, DistBlockJacobiPreconditioner,
    DistRasPreconditioner, DistributedCsrMatrix, DistributedDenseMatrix, DistributedVec,
    GmresConfig, IterativeConfig, LdltConfig, MpiComm, MultiGpuContext, MultiGpuSparseCholesky,
    MultiGpuSparseLdlt, MultiGpuSparseLu, Ordering, RowPartition, Scalar, SparseLuConfig,
    dist_csr_spmm, dist_csr_spmv, dist_gmres_solve, dist_pcg_solve, sync_device,
};

fn grid_2d(
    nx: usize,
    ny: usize,
    diag: f64,
    nonsym: bool,
) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    row_ptr.push(0);
    for iy in 0..ny {
        for ix in 0..nx {
            let r = iy * nx + ix;
            if iy > 0 {
                col_ind.push((r - nx) as i32);
                values.push(if nonsym { -1.15 } else { -1.0 });
            }
            if ix > 0 {
                col_ind.push((r - 1) as i32);
                values.push(if nonsym { -1.25 } else { -1.0 });
            }
            col_ind.push(r as i32);
            values.push(diag);
            if ix + 1 < nx {
                col_ind.push((r + 1) as i32);
                values.push(if nonsym { -0.75 } else { -1.0 });
            }
            if iy + 1 < ny {
                col_ind.push((r + nx) as i32);
                values.push(if nonsym { -0.85 } else { -1.0 });
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (n, row_ptr, col_ind, values)
}

fn grid_3d_spd(nx: usize, ny: usize, nz: usize, diag: f64) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny * nz;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(7 * n);
    let mut values = Vec::with_capacity(7 * n);
    row_ptr.push(0);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let r = (iz * ny + iy) * nx + ix;
                if iz > 0 {
                    col_ind.push((r - nx * ny) as i32);
                    values.push(-1.0);
                }
                if iy > 0 {
                    col_ind.push((r - nx) as i32);
                    values.push(-1.0);
                }
                if ix > 0 {
                    col_ind.push((r - 1) as i32);
                    values.push(-1.0);
                }
                col_ind.push(r as i32);
                values.push(diag);
                if ix + 1 < nx {
                    col_ind.push((r + 1) as i32);
                    values.push(-1.0);
                }
                if iy + 1 < ny {
                    col_ind.push((r + nx) as i32);
                    values.push(-1.0);
                }
                if iz + 1 < nz {
                    col_ind.push((r + nx * ny) as i32);
                    values.push(-1.0);
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
    }
    (n, row_ptr, col_ind, values)
}

fn host_spmv(n: usize, rp: &[i32], ci: &[i32], vals: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for k in rp[i] as usize..rp[i + 1] as usize {
            s += vals[k] * x[ci[k] as usize];
        }
        y[i] = s;
    }
    y
}

fn rel_err<F: num_traits::Float>(got: &[F], ref_f64: &[f64]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (g, &r) in got.iter().zip(ref_f64.iter()) {
        let d = g.to_f64().unwrap() - r;
        num += d * d;
        den += r * r;
    }
    (num / den.max(1e-30)).sqrt()
}

fn bench_for_context<R: Backend, F: Scalar>(
    label: &str,
    mg: &MultiGpuContext<R>,
    run_large: bool,
) {
    let p = mg.num_devices();
    println!("\n======================================================================");
    println!(
        "Benchmarking {label} (P={p}, cuda_p2p={})",
        mg.cuda_p2p_enabled()
    );
    println!("======================================================================");

    // --- 1. 2D 128x128 SPD (N = 16,384, nnz = 81,408) ---
    let (n, rp, ci, vals_f64) = grid_2d(128, 128, 4.05, false);
    let nnz = vals_f64.len();
    let vals: Vec<F> = vals_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();
    let x_true_f64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin() + 1.0).collect();
    let b_ref_f64 = host_spmv(n, &rp, &ci, &vals_f64, &x_true_f64);
    let x_true: Vec<F> = x_true_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();
    let b_ref: Vec<F> = b_ref_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();

    // 1a. Distributed SpMV & SpMM & Krylov
    let nrhs = 8usize;
    let mut bmat_f = Vec::with_capacity(n * nrhs);
    for col in 0..nrhs {
        let scale = 1.0 + 0.25 * (col as f64);
        for &xi in &x_true_f64 {
            bmat_f.push(F::from(xi * scale).unwrap_or_else(F::zero));
        }
    }

    let rtol = if core::mem::size_of::<F>() == 8 {
        1e-8
    } else {
        1e-4
    };

    mg.run_spmd(|rank, client, comm| {
        let part = RowPartition::uniform(n, rank, p)?;
        let a_dist =
            DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, &rp, &ci, &vals)?;
        let x_dist = DistributedVec::from_global_host(client, part.clone(), &x_true)?;
        let mut y_dist = DistributedVec::zeros(client, part.clone());

        // Warmup SpMV
        dist_csr_spmv(
            client,
            comm,
            F::from(1.0).unwrap(),
            &a_dist,
            &x_dist,
            F::from(0.0).unwrap(),
            &mut y_dist,
        )?;
        sync_device(client)?;
        comm.barrier()?;

        let spmv_iters = 50usize;
        let t0 = Instant::now();
        for _ in 0..spmv_iters {
            dist_csr_spmv(
                client,
                comm,
                F::from(1.0).unwrap(),
                &a_dist,
                &x_dist,
                F::from(0.0).unwrap(),
                &mut y_dist,
            )?;
        }
        sync_device(client)?;
        comm.barrier()?;
        let spmv_ms = t0.elapsed().as_secs_f64() * 1e3 / (spmv_iters as f64);
        let y_g = y_dist.gather_global(client, comm)?;

        // Warmup + Bench SpMM (nrhs = 8)
        let b_mat =
            DistributedDenseMatrix::from_global_col_major(client, part.clone(), nrhs, &bmat_f)?;
        let mut c_mat = DistributedDenseMatrix::zeros(client, part.clone(), nrhs);
        dist_csr_spmm(
            client,
            comm,
            F::from(1.0).unwrap(),
            &a_dist,
            &b_mat,
            F::from(0.0).unwrap(),
            &mut c_mat,
        )?;
        sync_device(client)?;
        comm.barrier()?;
        let spmm_iters = 20usize;
        let t1 = Instant::now();
        for _ in 0..spmm_iters {
            dist_csr_spmm(
                client,
                comm,
                F::from(1.0).unwrap(),
                &a_dist,
                &b_mat,
                F::from(0.0).unwrap(),
                &mut c_mat,
            )?;
        }
        sync_device(client)?;
        comm.barrier()?;
        let spmm_ms = t1.elapsed().as_secs_f64() * 1e3 / (spmm_iters as f64);

        // PCG with Block-Jacobi Cholesky (warmup once for JIT, then measure)
        let b_dist = DistributedVec::from_global_host(client, part.clone(), &b_ref)?;
        let bj = DistBlockJacobiPreconditioner::from_distributed_csr(
            client,
            &a_dist,
            BlockJacobiLocalSolver::Cholesky,
        )?;
        let mut x_pcg = DistributedVec::zeros(client, part.clone());
        let pcg_cfg = IterativeConfig {
            max_iters: 400,
            rtol,
            atol: 0.0,
            check_interval: 1,
        };
        let _ = dist_pcg_solve(client, comm, &a_dist, &bj, &b_dist, &mut x_pcg, pcg_cfg)?;
        x_pcg = DistributedVec::zeros(client, part.clone());
        sync_device(client)?;
        comm.barrier()?;
        let t2 = Instant::now();
        let rep_pcg = dist_pcg_solve(client, comm, &a_dist, &bj, &b_dist, &mut x_pcg, pcg_cfg)?;
        sync_device(client)?;
        comm.barrier()?;
        let pcg_ms = t2.elapsed().as_secs_f64() * 1e3;
        let x_pcg_g = x_pcg.gather_global(client, comm)?;

        // GMRES with 1-layer RAS (warmup once for JIT, then measure)
        let ras = DistRasPreconditioner::from_distributed_csr(client, comm, &a_dist)?;
        let mut x_gm = DistributedVec::zeros(client, part.clone());
        let gm_cfg = GmresConfig {
            max_iters: 300,
            restart: 30,
            rtol,
            atol: 0.0,
            reorthogonalize: true,
        };
        let _ = dist_gmres_solve(client, comm, &a_dist, &ras, &b_dist, &mut x_gm, gm_cfg)?;
        x_gm = DistributedVec::zeros(client, part);
        sync_device(client)?;
        comm.barrier()?;
        let t3 = Instant::now();
        let rep_gm = dist_gmres_solve(client, comm, &a_dist, &ras, &b_dist, &mut x_gm, gm_cfg)?;
        sync_device(client)?;
        comm.barrier()?;
        let gm_ms = t3.elapsed().as_secs_f64() * 1e3;
        let x_gm_g = x_gm.gather_global(client, comm)?;

        if rank == 0 {
            let bytes = (nnz * (core::mem::size_of::<F>() + 4)
                + (n + 1) * 4
                + 2 * n * core::mem::size_of::<F>()) as f64;
            let bw_gbs = bytes / (spmv_ms * 1e6);
            let spmm_gflops = (2.0 * (nnz as f64) * (nrhs as f64)) / (spmm_ms * 1e6);
            println!(
                "  [2D 128x128 N={n}, nnz={nnz}] dist_csr_spmv:     {spmv_ms:7.3} ms ({bw_gbs:6.1} GB/s) err={:.2e}",
                rel_err(&y_g, &b_ref_f64)
            );
            println!(
                "  [2D 128x128 N={n}, K={nrhs}]    dist_csr_spmm:     {spmm_ms:7.3} ms ({spmm_gflops:6.1} GFLOP/s)"
            );
            println!(
                "  [2D 128x128 N={n}]            dist_pcg (BJ-Chol):{pcg_ms:7.2} ms ({:3} iters, conv={}) err={:.2e}",
                rep_pcg.iterations,
                rep_pcg.converged,
                rel_err(&x_pcg_g, &x_true_f64)
            );
            println!(
                "  [2D 128x128 N={n}]            dist_gmres (RAS):  {gm_ms:7.2} ms ({:3} iters, conv={}) err={:.2e}",
                rep_gm.iterations,
                rep_gm.converged,
                rel_err(&x_gm_g, &x_true_f64)
            );
        }
        Ok(())
    })
    .unwrap();

    // --- 2. Multi-GPU Multifrontal Cholesky on 2D 128x128 (N = 16,384) ---
    let ta = Instant::now();
    let mut chol =
        MultiGpuSparseCholesky::<R, F>::analyze(mg, n, &rp, &ci, Ordering::Amd).unwrap();
    let t_an = ta.elapsed().as_secs_f64() * 1e3;
    // Warmup JIT
    chol.factorize(mg, &vals).unwrap();
    let _ = chol.solve(mg, &b_ref).unwrap();
    let tf = Instant::now();
    chol.factorize(mg, &vals).unwrap();
    let t_fac = tf.elapsed().as_secs_f64() * 1e3;
    let ts = Instant::now();
    let x_chol = chol.solve(mg, &b_ref).unwrap();
    let t_sol = ts.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [2D 128x128 N={n}] MultiGpuSparseCholesky (sep={:4}): analyze={t_an:6.1} ms, factor={t_fac:6.1} ms, solve={t_sol:5.2} ms, err={:.2e}",
        chol.separator_size(),
        rel_err(&x_chol, &x_true_f64)
    );

    // --- 3. Multi-GPU Multifrontal Cholesky on 3D 20x20x20 (N = 8,000, heavy 3D fronts!) ---
    let (n3, rp3, ci3, vals3_f64) = grid_3d_spd(20, 20, 20, 6.1);
    let vals3: Vec<F> = vals3_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();
    let x3_f64: Vec<f64> = (0..n3).map(|i| ((i as f64) * 0.19).cos() + 0.5).collect();
    let b3_f64 = host_spmv(n3, &rp3, &ci3, &vals3_f64, &x3_f64);
    let b3: Vec<F> = b3_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();
    let ta3 = Instant::now();
    let mut chol3 =
        MultiGpuSparseCholesky::<R, F>::analyze(mg, n3, &rp3, &ci3, Ordering::Amd).unwrap();
    let t_an3 = ta3.elapsed().as_secs_f64() * 1e3;
    chol3.factorize(mg, &vals3).unwrap();
    let _ = chol3.solve(mg, &b3).unwrap();
    let tf3 = Instant::now();
    chol3.factorize(mg, &vals3).unwrap();
    let t_fac3 = tf3.elapsed().as_secs_f64() * 1e3;
    let ts3 = Instant::now();
    let x3_sol = chol3.solve(mg, &b3).unwrap();
    let t_sol3 = ts3.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [3D 20^3   N={n3}]  MultiGpuSparseCholesky (sep={:4}): analyze={t_an3:6.1} ms, factor={t_fac3:6.1} ms, solve={t_sol3:5.2} ms, err={:.2e}",
        chol3.separator_size(),
        rel_err(&x3_sol, &x3_f64)
    );

    // --- 4. Multi-GPU Symmetric Indefinite LDL^T (2D 64x64, N = 4,096) ---
    let (ni, rpi, cii, valsi_f64) = grid_2d(64, 64, 1.3, false);
    let valsi: Vec<F> = valsi_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();
    let xi_f64: Vec<f64> = (0..ni).map(|i| ((i as f64) * 0.27).sin() + 0.7).collect();
    let bi_f64 = host_spmv(ni, &rpi, &cii, &valsi_f64, &xi_f64);
    let bi: Vec<F> = bi_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();
    let mut ldlt = MultiGpuSparseLdlt::<R, F>::analyze(
        mg,
        ni,
        &rpi,
        &cii,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .unwrap();
    ldlt.factorize(mg, &valsi).unwrap();
    let _ = ldlt.solve(mg, &bi).unwrap();
    let tfi = Instant::now();
    ldlt.factorize(mg, &valsi).unwrap();
    let t_faci = tfi.elapsed().as_secs_f64() * 1e3;
    let tsi = Instant::now();
    let xi_sol = ldlt.solve(mg, &bi).unwrap();
    let t_soli = tsi.elapsed().as_secs_f64() * 1e3;
    let inr = ldlt.inertia();
    println!(
        "  [2D 64x64  N={ni}]  MultiGpuSparseLdlt     (sep={:4}): factor={t_faci:6.1} ms, solve={t_soli:5.2} ms, inertia=(+{}/-{}/0{}), err={:.2e}",
        ldlt.separator_size(),
        inr.positive,
        inr.negative,
        inr.zero,
        rel_err(&xi_sol, &xi_f64)
    );

    // --- 5. Multi-GPU Non-Symmetric LU (2D 64x64, N = 4,096) ---
    let (nl, rpl, cil, valsl_f64) = grid_2d(64, 64, 4.2, true);
    let valsl: Vec<F> = valsl_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();
    let xl_f64: Vec<f64> = (0..nl).map(|i| ((i as f64) * 0.11).cos() + 0.9).collect();
    let bl_f64 = host_spmv(nl, &rpl, &cil, &valsl_f64, &xl_f64);
    let bl: Vec<F> = bl_f64
        .iter()
        .map(|&v| F::from(v).unwrap_or_else(F::zero))
        .collect();
    let mut lu = MultiGpuSparseLu::<R, F>::analyze(
        mg,
        nl,
        &rpl,
        &cil,
        Ordering::Amd,
        SparseLuConfig::default(),
    )
    .unwrap();
    lu.factorize(mg, &valsl).unwrap();
    let _ = lu.solve(mg, &bl).unwrap();
    let tfl = Instant::now();
    lu.factorize(mg, &valsl).unwrap();
    let t_facl = tfl.elapsed().as_secs_f64() * 1e3;
    let tsl = Instant::now();
    let xl_sol = lu.solve(mg, &bl).unwrap();
    let t_soll = tsl.elapsed().as_secs_f64() * 1e3;
    println!(
        "  [2D 64x64  N={nl}]  MultiGpuSparseLu       (sep={:4}): factor={t_facl:6.1} ms, solve={t_soll:5.2} ms, err={:.2e}",
        lu.separator_size(),
        rel_err(&xl_sol, &xl_f64)
    );

    if run_large {
        println!("  --- Large-Scale Multi-GPU Scaling Suite ---");

        // --- 6. Large 2D 1024x1024 SpMV & SpMM (N = 1,048,576, nnz = 5,238,784) ---
        let (nb, rpb, cib, valsb_f64) = grid_2d(1024, 1024, 4.05, false);
        let nnzb = valsb_f64.len();
        let valsb: Vec<F> = valsb_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let xb_f64: Vec<f64> = (0..nb).map(|i| ((i as f64) * 0.07).sin() + 1.0).collect();
        let yb_ref_f64 = host_spmv(nb, &rpb, &cib, &valsb_f64, &xb_f64);
        let xb: Vec<F> = xb_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();

        let nrhs_b = 16usize;
        let mut bmat_big = Vec::with_capacity(nb * nrhs_b);
        for col in 0..nrhs_b {
            let scale = 1.0 + 0.1 * (col as f64);
            for &xi in &xb_f64 {
                bmat_big.push(F::from(xi * scale).unwrap_or_else(F::zero));
            }
        }

        mg.run_spmd(|rank, client, comm| {
            let part = RowPartition::uniform(nb, rank, p)?;
            let a_dist =
                DistributedCsrMatrix::from_global_csr_host(client, comm, nb, nb, &rpb, &cib, &valsb)?;
            let x_dist = DistributedVec::from_global_host(client, part.clone(), &xb)?;
            let mut y_dist = DistributedVec::zeros(client, part.clone());

            dist_csr_spmv(
                client,
                comm,
                F::from(1.0).unwrap(),
                &a_dist,
                &x_dist,
                F::from(0.0).unwrap(),
                &mut y_dist,
            )?;
            sync_device(client)?;
            comm.barrier()?;

            let iters = 50usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                dist_csr_spmv(
                    client,
                    comm,
                    F::from(1.0).unwrap(),
                    &a_dist,
                    &x_dist,
                    F::from(0.0).unwrap(),
                    &mut y_dist,
                )?;
            }
            sync_device(client)?;
            comm.barrier()?;
            let spmv_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
            let y_g = y_dist.gather_global(client, comm)?;

            let b_mat =
                DistributedDenseMatrix::from_global_col_major(client, part.clone(), nrhs_b, &bmat_big)?;
            let mut c_mat = DistributedDenseMatrix::zeros(client, part, nrhs_b);
            dist_csr_spmm(
                client,
                comm,
                F::from(1.0).unwrap(),
                &a_dist,
                &b_mat,
                F::from(0.0).unwrap(),
                &mut c_mat,
            )?;
            sync_device(client)?;
            comm.barrier()?;
            let spmm_iters = 20usize;
            let t1 = Instant::now();
            for _ in 0..spmm_iters {
                dist_csr_spmm(
                    client,
                    comm,
                    F::from(1.0).unwrap(),
                    &a_dist,
                    &b_mat,
                    F::from(0.0).unwrap(),
                    &mut c_mat,
                )?;
            }
            sync_device(client)?;
            comm.barrier()?;
            let spmm_ms = t1.elapsed().as_secs_f64() * 1e3 / (spmm_iters as f64);

            if rank == 0 {
                let bytes = (nnzb * (core::mem::size_of::<F>() + 4)
                    + (nb + 1) * 4
                    + 2 * nb * core::mem::size_of::<F>()) as f64;
                let bw_gbs = bytes / (spmv_ms * 1e6);
                let spmm_gflops = (2.0 * (nnzb as f64) * (nrhs_b as f64)) / (spmm_ms * 1e6);
                println!(
                    "  [2D 1024^2 N={nb}, nnz={nnzb}] dist_csr_spmv: {spmv_ms:7.3} ms ({bw_gbs:7.1} GB/s) err={:.2e}",
                    rel_err(&y_g, &yb_ref_f64)
                );
                println!(
                    "  [2D 1024^2 N={nb}, K={nrhs_b}]        dist_csr_spmm: {spmm_ms:7.3} ms ({spmm_gflops:7.1} GFLOP/s)"
                );
            }
            Ok(())
        })
        .unwrap();

        // --- 7. Large 2D 512x512 Distributed PCG (BJ-IC0) ---
        let (nk, rpk, cik, valsk_f64) = grid_2d(512, 512, 4.05, false);
        let valsk: Vec<F> = valsk_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let xk_f64: Vec<f64> = (0..nk).map(|i| ((i as f64) * 0.11).sin() + 1.0).collect();
        let bk_f64 = host_spmv(nk, &rpk, &cik, &valsk_f64, &xk_f64);
        let bk: Vec<F> = bk_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        mg.run_spmd(|rank, client, comm| {
            let part = RowPartition::uniform(nk, rank, p)?;
            let a_dist =
                DistributedCsrMatrix::from_global_csr_host(client, comm, nk, nk, &rpk, &cik, &valsk)?;
            let b_dist = DistributedVec::from_global_host(client, part.clone(), &bk)?;
            let bj = DistBlockJacobiPreconditioner::from_distributed_csr(
                client,
                &a_dist,
                BlockJacobiLocalSolver::Ic0,
            )?;
            let pcg_cfg = IterativeConfig {
                max_iters: 400,
                rtol,
                atol: 0.0,
                check_interval: 5,
            };
            let mut x_pcg = DistributedVec::zeros(client, part.clone());
            let _ = dist_pcg_solve(client, comm, &a_dist, &bj, &b_dist, &mut x_pcg, pcg_cfg)?;
            x_pcg = DistributedVec::zeros(client, part);
            sync_device(client)?;
            comm.barrier()?;
            let t0 = Instant::now();
            let rep = dist_pcg_solve(client, comm, &a_dist, &bj, &b_dist, &mut x_pcg, pcg_cfg)?;
            sync_device(client)?;
            comm.barrier()?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let xg = x_pcg.gather_global(client, comm)?;
            if rank == 0 {
                println!(
                    "  [2D 512^2  N={nk}]            dist_pcg (BJ-IC0): {ms:7.2} ms ({:3} iters, conv={}) err={:.2e}",
                    rep.iterations,
                    rep.converged,
                    rel_err(&xg, &xk_f64)
                );
            }
            Ok(())
        })
        .unwrap();

        // --- 8. Large 3D 32x32x32 Cholesky (N = 32,768) ---
        let (n3b, rp3b, ci3b, vals3b_f64) = grid_3d_spd(32, 32, 32, 6.1);
        let vals3b: Vec<F> = vals3b_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let x3b_f64: Vec<f64> = (0..n3b).map(|i| ((i as f64) * 0.17).cos() + 0.5).collect();
        let b3b_f64 = host_spmv(n3b, &rp3b, &ci3b, &vals3b_f64, &x3b_f64);
        let b3b: Vec<F> = b3b_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let ta3b = Instant::now();
        let mut chol3b =
            MultiGpuSparseCholesky::<R, F>::analyze(mg, n3b, &rp3b, &ci3b, Ordering::Amd).unwrap();
        let t_an3b = ta3b.elapsed().as_secs_f64() * 1e3;
        chol3b.factorize(mg, &vals3b).unwrap();
        let _ = chol3b.solve(mg, &b3b).unwrap();
        let tf3b = Instant::now();
        chol3b.factorize(mg, &vals3b).unwrap();
        let t_fac3b = tf3b.elapsed().as_secs_f64() * 1e3;
        let ts3b = Instant::now();
        let x3b_sol = chol3b.solve(mg, &b3b).unwrap();
        let t_sol3b = ts3b.elapsed().as_secs_f64() * 1e3;
        println!(
            "  [3D 32^3   N={n3b}] MultiGpuSparseCholesky (sep={:4}): analyze={t_an3b:6.1} ms, factor={t_fac3b:7.1} ms, solve={t_sol3b:6.2} ms, err={:.2e}",
            chol3b.separator_size(),
            rel_err(&x3b_sol, &x3b_f64)
        );

        // --- 9. Large 2D 256x256 Cholesky (N = 65,536) ---
        let (n2b, rp2b, ci2b, vals2b_f64) = grid_2d(256, 256, 4.05, false);
        let vals2b: Vec<F> = vals2b_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let x2b_f64: Vec<f64> = (0..n2b).map(|i| ((i as f64) * 0.13).sin() + 1.0).collect();
        let b2b_f64 = host_spmv(n2b, &rp2b, &ci2b, &vals2b_f64, &x2b_f64);
        let b2b: Vec<F> = b2b_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let ta2b = Instant::now();
        let mut chol2b =
            MultiGpuSparseCholesky::<R, F>::analyze(mg, n2b, &rp2b, &ci2b, Ordering::Amd).unwrap();
        let t_an2b = ta2b.elapsed().as_secs_f64() * 1e3;
        chol2b.factorize(mg, &vals2b).unwrap();
        let _ = chol2b.solve(mg, &b2b).unwrap();
        let tf2b = Instant::now();
        chol2b.factorize(mg, &vals2b).unwrap();
        let t_fac2b = tf2b.elapsed().as_secs_f64() * 1e3;
        let ts2b = Instant::now();
        let x2b_sol = chol2b.solve(mg, &b2b).unwrap();
        let t_sol2b = ts2b.elapsed().as_secs_f64() * 1e3;
        println!(
            "  [2D 256^2  N={n2b}] MultiGpuSparseCholesky (sep={:4}): analyze={t_an2b:6.1} ms, factor={t_fac2b:7.1} ms, solve={t_sol2b:6.2} ms, err={:.2e}",
            chol2b.separator_size(),
            rel_err(&x2b_sol, &x2b_f64)
        );

        // --- 10. Large 2D 160x160 LDL^T & LU (N = 25,600) ---
        let (nib, rpib, ciib, valsib_f64) = grid_2d(160, 160, 1.3, false);
        let valsib: Vec<F> = valsib_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let xib_f64: Vec<f64> = (0..nib).map(|i| ((i as f64) * 0.27).sin() + 0.7).collect();
        let bib_f64 = host_spmv(nib, &rpib, &ciib, &valsib_f64, &xib_f64);
        let bib: Vec<F> = bib_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let mut ldltb = MultiGpuSparseLdlt::<R, F>::analyze(
            mg,
            nib,
            &rpib,
            &ciib,
            Ordering::Amd,
            LdltConfig::default(),
        )
        .unwrap();
        ldltb.factorize(mg, &valsib).unwrap();
        let _ = ldltb.solve(mg, &bib).unwrap();
        let tfib = Instant::now();
        ldltb.factorize(mg, &valsib).unwrap();
        let t_facib = tfib.elapsed().as_secs_f64() * 1e3;
        let tsib = Instant::now();
        let xib_sol = ldltb.solve(mg, &bib).unwrap();
        let t_solib = tsib.elapsed().as_secs_f64() * 1e3;
        let inrb = ldltb.inertia();
        println!(
            "  [2D 160^2  N={nib}] MultiGpuSparseLdlt     (sep={:4}): factor={t_facib:7.1} ms, solve={t_solib:6.2} ms, inertia=(+{}/-{}/0{}), err={:.2e}",
            ldltb.separator_size(),
            inrb.positive,
            inrb.negative,
            inrb.zero,
            rel_err(&xib_sol, &xib_f64)
        );

        let (nlb, rplb, cilb, valslb_f64) = grid_2d(160, 160, 4.2, true);
        let valslb: Vec<F> = valslb_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let xlb_f64: Vec<f64> = (0..nlb).map(|i| ((i as f64) * 0.11).cos() + 0.9).collect();
        let blb_f64 = host_spmv(nlb, &rplb, &cilb, &valslb_f64, &xlb_f64);
        let blb: Vec<F> = blb_f64
            .iter()
            .map(|&v| F::from(v).unwrap_or_else(F::zero))
            .collect();
        let mut lub = MultiGpuSparseLu::<R, F>::analyze(
            mg,
            nlb,
            &rplb,
            &cilb,
            Ordering::Amd,
            SparseLuConfig::default(),
        )
        .unwrap();
        lub.factorize(mg, &valslb).unwrap();
        let _ = lub.solve(mg, &blb).unwrap();
        let tflb = Instant::now();
        lub.factorize(mg, &valslb).unwrap();
        let t_faclb = tflb.elapsed().as_secs_f64() * 1e3;
        let tslb = Instant::now();
        let xlb_sol = lub.solve(mg, &blb).unwrap();
        let t_sollb = tslb.elapsed().as_secs_f64() * 1e3;
        println!(
            "  [2D 160^2  N={nlb}] MultiGpuSparseLu       (sep={:4}): factor={t_faclb:7.1} ms, solve={t_sollb:6.2} ms, err={:.2e}",
            lub.separator_size(),
            rel_err(&xlb_sol, &xlb_f64)
        );
    }
}

fn main() {
    println!("libresparse Multi-GPU & Distributed Benchmark Suite");
    println!("System MPI (libmpi.so) available: {}", MpiComm::is_available());
    let force_large = std::env::var("LIBRESPARSE_LARGE_BENCH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    #[cfg(feature = "cuda")]
    {
        let n_gpus = libresparse::cuda_device_count().unwrap_or(1);
        let peers = libresparse::cuda_peer_matrix().unwrap_or_default();
        println!("Visible CUDA GPUs: {n_gpus}");
        for (i, row) in peers.iter().enumerate() {
            println!("  CUDA P2P row {i}: {row:?}");
        }

        let run_large = force_large || n_gpus >= 2;
        let mut rank_counts = vec![1usize, 2, 4];
        if n_gpus >= 8 {
            rank_counts.push(8);
        }
        for p in rank_counts {
            let ords: Vec<usize> = (0..p).map(|i| i % n_gpus).collect();
            let note = if p <= n_gpus {
                "distinct physical CUDA GPUs"
            } else {
                "oversubscribed on available CUDA GPU(s)"
            };
            let mg = MultiGpuContext::from_cuda_ordinals(&ords).unwrap();
            bench_for_context::<libresparse::CudaRuntime, f64>(
                &format!("CUDA f64 ({note})"),
                &mg,
                run_large,
            );
        }
    }

    #[cfg(all(not(feature = "cuda"), feature = "wgpu-spirv"))]
    {
        for p in [1usize, 2] {
            let devs = vec![libresparse::WgpuDevice::DiscreteGpu(0); p];
            let mg = MultiGpuContext::from_wgpu_devices(&devs).unwrap();
            bench_for_context::<libresparse::WgpuRuntime, f64>("WGPU-SPIRV f64", &mg, force_large);
        }
    }

    #[cfg(all(not(feature = "cuda"), not(feature = "wgpu-spirv"), feature = "wgpu"))]
    {
        for p in [1usize, 2] {
            let devs = vec![libresparse::WgpuDevice::DiscreteGpu(0); p];
            let mg = MultiGpuContext::from_wgpu_devices(&devs).unwrap();
            bench_for_context::<libresparse::WgpuRuntime, f32>("WGPU WGSL f32", &mg, force_large);
        }
    }
}
