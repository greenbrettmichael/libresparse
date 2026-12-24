//! Real multi-process MPI + GPU integration test for `MpiComm` (`mpirun --oversubscribe -np N`).
//!
//! Run with:
//! ```bash
//! mpirun --oversubscribe -np 2 target/release/examples/mpi_distributed_test
//! mpirun --oversubscribe -np 4 target/release/examples/mpi_distributed_test
//! ```

#![cfg_attr(not(feature = "cuda"), allow(unused_imports, dead_code))]

use libresparse::{
    BlockJacobiLocalSolver, Communicator, DistBlockJacobiPreconditioner, DistJacobiPreconditioner,
    DistRasPreconditioner, DistributedCsrMatrix, DistributedDenseMatrix, DistributedSparseCholesky,
    DistributedSparseLdlt, DistributedSparseLu, DistributedVec, GmresConfig, IterativeConfig,
    LdltConfig, MpiComm, Ordering, RowPartition, SparseLuConfig, Transpose, dist_bicgstab_solve,
    dist_csr_spmm, dist_csr_spmv, dist_gmres_solve, dist_pcg_solve,
};

fn grid_2d_spd(nx: usize, ny: usize, shift: f64) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let r = iy * nx + ix;
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push(((iy - 1) * nx + ix, -1.0));
            }
            if ix > 0 {
                entries.push((iy * nx + (ix - 1), -1.0));
            }
            entries.push((r, 4.0 + shift));
            if ix + 1 < nx {
                entries.push((iy * nx + (ix + 1), -1.0));
            }
            if iy + 1 < ny {
                entries.push(((iy + 1) * nx + ix, -1.0));
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                ci.push(c as i32);
                vals.push(v);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn grid_2d_indefinite(nx: usize, ny: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let r = iy * nx + ix;
            let diag = if (ix + iy) % 3 == 0 { -5.5 } else { 6.2 };
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push(((iy - 1) * nx + ix, -0.9));
            }
            if ix > 0 {
                entries.push((iy * nx + (ix - 1), -0.8));
            }
            entries.push((r, diag));
            if ix + 1 < nx {
                entries.push((iy * nx + (ix + 1), -0.8));
            }
            if iy + 1 < ny {
                entries.push(((iy + 1) * nx + ix, -0.9));
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                ci.push(c as i32);
                vals.push(v);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn grid_2d_nonsym(nx: usize, ny: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let r = iy * nx + ix;
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push(((iy - 1) * nx + ix, -1.35));
            }
            if ix > 0 {
                entries.push((iy * nx + (ix - 1), -1.45));
            }
            entries.push((r, 4.6));
            if ix + 1 < nx {
                entries.push((iy * nx + (ix + 1), -0.55));
            }
            if iy + 1 < ny {
                entries.push(((iy + 1) * nx + ix, -0.65));
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                ci.push(c as i32);
                vals.push(v);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn csr_spmv_host(n: usize, rp: &[i32], ci: &[i32], vals: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for r in 0..n {
        let mut s = 0.0;
        for idx in rp[r] as usize..rp[r + 1] as usize {
            s += vals[idx] * x[ci[idx] as usize];
        }
        y[r] = s;
    }
    y
}

fn csr_spmv_trans_host(n: usize, rp: &[i32], ci: &[i32], vals: &[f64], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for r in 0..n {
        for idx in rp[r] as usize..rp[r + 1] as usize {
            y[ci[idx] as usize] += vals[idx] * x[r];
        }
    }
    y
}

fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        num += d * d;
        den += y * y;
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

#[cfg(feature = "cuda")]
fn main() -> libresparse::Result<()> {
    use cubecl::Runtime;
    use libresparse::{CudaDevice, CudaRuntime};

    assert!(MpiComm::is_available(), "libmpi.so not found");
    let comm = MpiComm::init_world()?;
    let rank = comm.rank();
    let size = comm.size();
    let n_gpus = libresparse::cuda_device_count().unwrap_or(1).max(1);
    let client = CudaRuntime::client(&CudaDevice::new(rank % n_gpus));

    // 1. Distributed SpMV, SpMM & PCG over real MPI
    let (n, rp, ci, vals) = grid_2d_spd(20, 20, 0.25);
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21).sin() + 1.0).collect();
    let b_ref = csr_spmv_host(n, &rp, &ci, &vals, &x_true);
    let part = RowPartition::uniform(n, rank, size)?;
    let a_dist = DistributedCsrMatrix::from_global_csr_host(&client, &comm, n, n, &rp, &ci, &vals)?;
    let x_dist = DistributedVec::from_global_host(&client, part.clone(), &x_true)?;
    let mut y_dist = DistributedVec::zeros(&client, part.clone());
    dist_csr_spmv(&client, &comm, 1.0, &a_dist, &x_dist, 0.0, &mut y_dist)?;
    let err_spmv = rel_err(&y_dist.gather_global(&client, &comm)?, &b_ref);
    assert!(err_spmv < 1e-12, "MPI SpMV relerr = {err_spmv:e}");

    // SpMM (3 cols)
    let k = 3;
    let b_cm: Vec<f64> = (0..n * k).map(|i| ((i as f64) * 0.13).cos()).collect();
    let b_dm = DistributedDenseMatrix::from_global_col_major(&client, part.clone(), k, &b_cm)?;
    let mut c_dm = DistributedDenseMatrix::zeros(&client, part.clone(), k);
    dist_csr_spmm(&client, &comm, 1.0, &a_dist, &b_dm, 0.0, &mut c_dm)?;
    let c_glb = c_dm.gather_global_col_major(&client, &comm)?;
    let mut c_ref = vec![0.0; n * k];
    for c in 0..k {
        let col = csr_spmv_host(n, &rp, &ci, &vals, &b_cm[c * n..(c + 1) * n]);
        c_ref[c * n..(c + 1) * n].copy_from_slice(&col);
    }
    assert!(rel_err(&c_glb, &c_ref) < 1e-12);

    // PCG with Block-Jacobi Cholesky
    let b_dist = DistributedVec::from_global_host(&client, part.clone(), &b_ref)?;
    let bj = DistBlockJacobiPreconditioner::from_distributed_csr(
        &client,
        &a_dist,
        BlockJacobiLocalSolver::Cholesky,
    )?;
    let mut x_pcg = DistributedVec::zeros(&client, part.clone());
    let rep_pcg = dist_pcg_solve(
        &client,
        &comm,
        &a_dist,
        &bj,
        &b_dist,
        &mut x_pcg,
        IterativeConfig {
            max_iters: 400,
            rtol: 1e-11,
            atol: 0.0,
            check_interval: 1,
        },
    )?;
    assert!(rep_pcg.converged);
    assert!(rel_err(&x_pcg.gather_global(&client, &comm)?, &x_true) < 1e-9);

    // 2. Non-symmetric GMRES(RAS) & BiCGSTAB(Jacobi) over real MPI
    let (n_ns, rp_ns, ci_ns, vals_ns) = grid_2d_nonsym(16, 16);
    let x_ns_true: Vec<f64> = (0..n_ns).map(|i| ((i as f64) * 0.17).cos() + 0.5).collect();
    let b_ns_ref = csr_spmv_host(n_ns, &rp_ns, &ci_ns, &vals_ns, &x_ns_true);
    let part_ns = RowPartition::uniform(n_ns, rank, size)?;
    let a_ns = DistributedCsrMatrix::from_global_csr_host(
        &client, &comm, n_ns, n_ns, &rp_ns, &ci_ns, &vals_ns,
    )?;
    let b_ns = DistributedVec::from_global_host(&client, part_ns.clone(), &b_ns_ref)?;
    let ras = DistRasPreconditioner::from_distributed_csr(&client, &comm, &a_ns)?;
    let mut x_gmres = DistributedVec::zeros(&client, part_ns.clone());
    let rep_g = dist_gmres_solve(
        &client,
        &comm,
        &a_ns,
        &ras,
        &b_ns,
        &mut x_gmres,
        GmresConfig {
            max_iters: 200,
            restart: 30,
            rtol: 1e-11,
            atol: 0.0,
            reorthogonalize: true,
        },
    )?;
    assert!(rep_g.converged);
    assert!(rel_err(&x_gmres.gather_global(&client, &comm)?, &x_ns_true) < 1e-9);

    let jac_ns = DistJacobiPreconditioner::from_distributed_csr(&client, &a_ns)?;
    let mut x_bi = DistributedVec::zeros(&client, part_ns);
    let rep_bi = dist_bicgstab_solve(
        &client,
        &comm,
        &a_ns,
        &jac_ns,
        &b_ns,
        &mut x_bi,
        IterativeConfig {
            max_iters: 300,
            rtol: 1e-11,
            atol: 0.0,
            check_interval: 1,
        },
    )?;
    assert!(rep_bi.converged);
    assert!(rel_err(&x_bi.gather_global(&client, &comm)?, &x_ns_true) < 1e-9);

    // 3. DistributedSparseCholesky over real MPI
    let mut chol = DistributedSparseCholesky::analyze(&client, &comm, n, &rp, &ci, Ordering::Amd)?;
    chol.factorize(&client, &comm, &vals)?;
    let x_chol = chol.solve(&client, &comm, &b_ref)?;
    let err_chol = rel_err(&x_chol, &x_true);
    assert!(err_chol < 1e-11, "MPI Cholesky relerr = {err_chol:e}");

    // 4. DistributedSparseLdlt over real MPI (check inertia!)
    let (n_ind, rp_ind, ci_ind, vals_ind) = grid_2d_indefinite(16, 16);
    let x_ind_true: Vec<f64> = (0..n_ind)
        .map(|i| ((i as f64) * 0.31).sin() - 0.2)
        .collect();
    let b_ind = csr_spmv_host(n_ind, &rp_ind, &ci_ind, &vals_ind, &x_ind_true);
    let mut ldlt = DistributedSparseLdlt::analyze(
        &client,
        &comm,
        n_ind,
        &rp_ind,
        &ci_ind,
        Ordering::Amd,
        LdltConfig::default(),
    )?;
    ldlt.factorize(&client, &comm, &vals_ind)?;
    let x_ldlt = ldlt.solve(&client, &comm, &b_ind)?;
    let err_ldlt = rel_err(&x_ldlt, &x_ind_true);
    assert!(err_ldlt < 1e-11, "MPI LDLT relerr = {err_ldlt:e}");
    let inertia = ldlt.inertia();
    assert!(inertia.positive > 0 && inertia.negative > 0 && inertia.zero == 0);
    assert_eq!(inertia.positive + inertia.negative, n_ind);

    // 5. DistributedSparseLu over real MPI (NoTrans + Trans)
    let mut lu = DistributedSparseLu::analyze(
        &client,
        &comm,
        n_ns,
        &rp_ns,
        &ci_ns,
        Ordering::Amd,
        SparseLuConfig::default(),
    )?;
    lu.factorize(&client, &comm, &vals_ns)?;
    let x_lu = lu.solve(&client, &comm, &b_ns_ref)?;
    assert!(rel_err(&x_lu, &x_ns_true) < 1e-11);
    let b_ns_t = csr_spmv_trans_host(n_ns, &rp_ns, &ci_ns, &vals_ns, &x_ns_true);
    let x_lu_t = lu.solve_op(&client, &comm, Transpose::Trans, &b_ns_t)?;
    assert!(rel_err(&x_lu_t, &x_ns_true) < 1e-11);

    comm.barrier()?;
    if rank == 0 {
        println!(
            "MPI distributed GPU test PASSED on {size} MPI ranks (SpMV={err_spmv:.2e}, PCG={} iters, GMRES-RAS={} iters, Cholesky={err_chol:.2e}, LDLT={err_ldlt:.2e} inertia={inertia:?}, LU+LU^T=OK)",
            rep_pcg.iterations, rep_g.iterations
        );
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("Build with --features cuda to run mpi_distributed_test");
}
