//! Integration tests for Multi-GPU & Distributed Linear Algebra (`cuDSS MG` / `cuSPARSE Mg` parity).
//!
//! Covers:
//! - `SingleRankComm`, `InProcessComm` (P = 1, 2, 3, 4), `MultiGpuContext`
//! - `RowPartition`, `DistributedVec`, `DistributedDenseMatrix`, `DistributedCsrMatrix`
//! - Distributed BLAS-1 (`dist_dot`, `dist_nrm2`, `dist_axpy`, `dist_scal`)
//! - Distributed `SpMV` & `SpMM`
//! - Distributed Preconditioners (`DistIdentityPreconditioner`, `DistJacobiPreconditioner`,
//!   `DistBlockJacobiPreconditioner` [IC0/ILU0/Cholesky/LU], `DistRasPreconditioner`)
//! - Distributed Krylov solvers (`dist_pcg_solve`, `dist_gmres_solve`, `dist_bicgstab_solve`)
//! - Distributed & Multi-GPU Direct Solvers (`MultiGpuSparseCholesky`, `MultiGpuSparseLdlt`
//!   with exact global Sylvester `Inertia`, `MultiGpuSparseLu` with zero-diagonal matching &
//!   transpose solves, multi-RHS `solve_mat`, numeric `refactorize`)
//! - Real 2-physical-GPU heterogeneous Vulkan execution (`DiscreteGpu(0)` + `IntegratedGpu(0)`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
use libresparse::{
    BlockJacobiLocalSolver, CsrMatrix, DistBlockJacobiPreconditioner, DistIdentityPreconditioner,
    DistributedDenseMatrix, SparseCholesky, SparseLdlt, dist_axpy, dist_bicgstab_solve,
    dist_csr_spmm, dist_dot, dist_nrm2, dist_scal,
};
use libresparse::{
    Communicator, DistJacobiPreconditioner, DistRasPreconditioner, DistributedCsrMatrix,
    DistributedVec, GmresConfig, InProcessComm, IterativeConfig, LdltConfig, MultiGpuContext,
    MultiGpuSparseCholesky, MultiGpuSparseLdlt, MultiGpuSparseLu, Ordering, RowPartition,
    SingleRankComm, SparseLuConfig, Transpose, dist_csr_spmv, dist_gmres_solve, dist_pcg_solve,
};

// ============================================================================
// Test Matrix Generators (2D SPD Poisson, Indefinite Shifted Poisson, Convection-Diffusion)
// ============================================================================

/// 2D 5-point finite-difference SPD Poisson matrix on an `nx x ny` grid with diagonal shift `shift`.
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

/// 2D symmetric indefinite saddle-point / Helmholtz-like matrix: positive on half the grid,
/// negative on the other half, tightly coupled across the interface so inertia is genuinely mixed.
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

/// 2D non-symmetric convection-diffusion matrix.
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
            entries.push((r, 4.6 + 0.01 * (r % 7) as f64));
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

/// Swap rows 0 and 1 (and two interior rows) of a non-symmetric CSR matrix so that several
/// diagonal entries are structurally zero, exercising global Hopcroft–Karp matching.
#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn permute_rows_for_zero_diag(
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[f64],
) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let mut perm: Vec<usize> = (0..n).collect();
    if n >= 6 {
        perm.swap(0, 1);
        perm.swap(n / 2, n / 2 + 1);
    }
    let mut out_rp = Vec::with_capacity(n + 1);
    let mut out_ci = Vec::with_capacity(ci.len());
    let mut out_vals = Vec::with_capacity(vals.len());
    out_rp.push(0i32);
    for &orig_r in &perm {
        let s = rp[orig_r] as usize;
        let e = rp[orig_r + 1] as usize;
        out_ci.extend_from_slice(&ci[s..e]);
        out_vals.extend_from_slice(&vals[s..e]);
        out_rp.push(out_ci.len() as i32);
    }
    (out_rp, out_ci, out_vals)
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

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn rel_err_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        num += d * d;
        den += y * y;
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

fn rel_err_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

// ============================================================================
// Pure Communicator Unit Tests
// ============================================================================

#[test]
fn communicator_collectives_inprocess() {
    // SingleRankComm sanity
    let sc = SingleRankComm;
    assert_eq!(sc.rank(), 0);
    assert_eq!(sc.size(), 1);
    let mut g = [0.0f64; 2];
    sc.allreduce_sum_f64(&[1.5, -2.25], &mut g).unwrap();
    assert_eq!(g, [1.5, -2.25]);

    // InProcessComm with P = 4
    let comms = InProcessComm::new(4).unwrap();
    let results: Vec<f64> = std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .iter()
            .map(|c| {
                s.spawn(move || {
                    let r = c.rank() as f64;
                    let mut sum = [0.0f64; 2];
                    c.allreduce_sum_f64(&[r + 1.0, (r + 1.0) * 10.0], &mut sum)
                        .unwrap();
                    assert_eq!(sum, [10.0, 100.0]);

                    let mut mx = [0.0f64; 1];
                    c.allreduce_max_f64(&[r * 3.0], &mut mx).unwrap();
                    assert_eq!(mx[0], 9.0);

                    let mut mn = [0i32; 1];
                    c.allreduce_min_i32(&[10 - c.rank() as i32], &mut mn)
                        .unwrap();
                    assert_eq!(mn[0], 7);

                    let mut bcast_buf = if c.rank() == 2 {
                        vec![42u8, 99, 7, 13]
                    } else {
                        vec![0u8; 4]
                    };
                    c.bcast_bytes(2, &mut bcast_buf).unwrap();
                    assert_eq!(bcast_buf, vec![42, 99, 7, 13]);

                    sum[0]
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(results, vec![10.0; 4]);
}

// ============================================================================
// Generic Multi-GPU Test Suite (Runs on CUDA f64/f32 and WGPU/Vulkan f32/f64)
// ============================================================================

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn run_distributed_spblas_and_krylov_f64(mg: &MultiGpuContext) {
    let p = mg.num_devices();
    let (n, rp, ci, vals) = grid_2d_spd(16, 16, 0.25);
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5).collect();
    let b_ref = csr_spmv_host(n, &rp, &ci, &vals, &x_true);

    // 1. Distributed BLAS-1, SpMV, SpMM
    let spmv_errs = mg
        .run_spmd(|rank, client, comm| {
            let part = RowPartition::uniform(n, rank, p)?;
            let a_dist =
                DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, &rp, &ci, &vals)?;
            let x_dist = DistributedVec::from_global_host(client, part.clone(), &x_true)?;

            // Check dist_dot & dist_nrm2
            let d = dist_dot(client, comm, &x_dist, &x_dist)?;
            let d_ref: f64 = x_true.iter().map(|v| v * v).sum();
            assert!((d - d_ref).abs() / d_ref < 1e-12, "dist_dot mismatch");
            let nrm = dist_nrm2(client, comm, &x_dist)?;
            assert!((nrm - d_ref.sqrt()).abs() / d_ref.sqrt() < 1e-12);

            // Check dist_axpy & dist_scal
            let mut tmp = DistributedVec::zeros(client, part.clone());
            tmp.copy_from(client, &x_dist)?;
            dist_scal(client, 2.5, &mut tmp)?;
            dist_axpy(client, -0.5, &x_dist, &mut tmp)?;
            let tmp_glb = tmp.gather_global(client, comm)?;
            let exp_tmp: Vec<f64> = x_true.iter().map(|v| 2.0 * v).collect();
            assert!(rel_err_f64(&tmp_glb, &exp_tmp) < 1e-13);

            // Check dist_csr_spmv: y = 1.5 * A * x + 0.25 * y
            let y_init: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
            let mut y_dist = DistributedVec::from_global_host(client, part.clone(), &y_init)?;
            dist_csr_spmv(client, comm, 1.5, &a_dist, &x_dist, 0.25, &mut y_dist)?;
            let y_glb = y_dist.gather_global(client, comm)?;
            let y_ref: Vec<f64> = (0..n).map(|i| 1.5 * b_ref[i] + 0.25 * y_init[i]).collect();
            let err_spmv = rel_err_f64(&y_glb, &y_ref);
            assert!(err_spmv < 1e-12, "dist_csr_spmv relerr {err_spmv}");

            // Check dist_csr_spmm with 4 RHS columns
            let k = 4usize;
            let mut b_mat_host = vec![0.0; n * k];
            for col in 0..k {
                for row in 0..n {
                    b_mat_host[row + col * n] = ((row * 3 + col * 11) as f64 * 0.13).cos();
                }
            }
            let b_mat = DistributedDenseMatrix::from_global_col_major(
                client,
                part.clone(),
                k,
                &b_mat_host,
            )?;
            let mut c_mat = DistributedDenseMatrix::zeros(client, part.clone(), k);
            dist_csr_spmm(client, comm, 1.0, &a_dist, &b_mat, 0.0, &mut c_mat)?;
            let c_glb = c_mat.gather_global_col_major(client, comm)?;
            let mut c_ref = vec![0.0; n * k];
            for col in 0..k {
                let col_res =
                    csr_spmv_host(n, &rp, &ci, &vals, &b_mat_host[col * n..(col + 1) * n]);
                c_ref[col * n..(col + 1) * n].copy_from_slice(&col_res);
            }
            let err_spmm = rel_err_f64(&c_glb, &c_ref);
            assert!(err_spmm < 1e-12, "dist_csr_spmm relerr {err_spmm}");

            // 2. Distributed PCG with Identity, Jacobi, BlockJacobi(Ic0 & Cholesky)
            let b_dist = DistributedVec::from_global_host(client, part.clone(), &b_ref)?;
            let cfg = IterativeConfig {
                max_iters: 500,
                rtol: 1e-11,
                atol: 0.0,
                check_interval: 1,
            };

            let mut x_id = DistributedVec::zeros(client, part.clone());
            let rep_id = dist_pcg_solve(
                client,
                comm,
                &a_dist,
                &DistIdentityPreconditioner,
                &b_dist,
                &mut x_id,
                cfg,
            )?;
            assert!(rep_id.converged, "PCG(Identity) failed: {rep_id:?}");
            assert!(rel_err_f64(&x_id.gather_global(client, comm)?, &x_true) < 1e-9);

            let jac = DistJacobiPreconditioner::from_distributed_csr(client, &a_dist)?;
            let mut x_jac = DistributedVec::zeros(client, part.clone());
            let rep_jac = dist_pcg_solve(client, comm, &a_dist, &jac, &b_dist, &mut x_jac, cfg)?;
            assert!(rep_jac.converged, "PCG(Jacobi) failed: {rep_jac:?}");

            let bj_ic0 = DistBlockJacobiPreconditioner::from_distributed_csr(
                client,
                &a_dist,
                BlockJacobiLocalSolver::Ic0,
            )?;
            let mut x_ic0 = DistributedVec::zeros(client, part.clone());
            let rep_ic0 = dist_pcg_solve(client, comm, &a_dist, &bj_ic0, &b_dist, &mut x_ic0, cfg)?;
            assert!(rep_ic0.converged, "PCG(BJ-IC0) failed: {rep_ic0:?}");
            assert!(
                rep_ic0.iterations < rep_jac.iterations,
                "BJ-IC0 ({}) should beat Jacobi ({})",
                rep_ic0.iterations,
                rep_jac.iterations
            );

            let bj_chol = DistBlockJacobiPreconditioner::from_distributed_csr(
                client,
                &a_dist,
                BlockJacobiLocalSolver::Cholesky,
            )?;
            let mut x_chol = DistributedVec::zeros(client, part.clone());
            let rep_chol =
                dist_pcg_solve(client, comm, &a_dist, &bj_chol, &b_dist, &mut x_chol, cfg)?;
            assert!(rep_chol.converged, "PCG(BJ-Cholesky) failed: {rep_chol:?}");
            assert!(rel_err_f64(&x_chol.gather_global(client, comm)?, &x_true) < 1e-9);

            Ok(err_spmv.max(err_spmm))
        })
        .unwrap();
    assert!(spmv_errs.into_iter().all(|e| e < 1e-12));

    // 3. Distributed GMRES & BiCGSTAB on non-symmetric convection-diffusion with Jacobi, BJ-LU, RAS
    let (n_ns, rp_ns, ci_ns, vals_ns) = grid_2d_nonsym(16, 16);
    let x_ns_true: Vec<f64> = (0..n_ns).map(|i| ((i as f64) * 0.19).cos() + 1.0).collect();
    let b_ns_ref = csr_spmv_host(n_ns, &rp_ns, &ci_ns, &vals_ns, &x_ns_true);

    mg.run_spmd(|rank, client, comm| {
        let part = RowPartition::uniform(n_ns, rank, p)?;
        let a_dist = DistributedCsrMatrix::from_global_csr_host(
            client, comm, n_ns, n_ns, &rp_ns, &ci_ns, &vals_ns,
        )?;
        let b_dist = DistributedVec::from_global_host(client, part.clone(), &b_ns_ref)?;

        let jac = DistJacobiPreconditioner::from_distributed_csr(client, &a_dist)?;
        let ras = DistRasPreconditioner::from_distributed_csr(client, comm, &a_dist)?;
        let bj_lu = DistBlockJacobiPreconditioner::from_distributed_csr(
            client,
            &a_dist,
            BlockJacobiLocalSolver::Lu,
        )?;

        let gcfg = GmresConfig {
            max_iters: 300,
            restart: 40,
            rtol: 1e-11,
            atol: 0.0,
            reorthogonalize: true,
        };

        let mut x_g_jac = DistributedVec::zeros(client, part.clone());
        let rep_g_jac = dist_gmres_solve(client, comm, &a_dist, &jac, &b_dist, &mut x_g_jac, gcfg)?;
        assert!(rep_g_jac.converged, "GMRES(Jacobi) failed: {rep_g_jac:?}");

        let mut x_g_ras = DistributedVec::zeros(client, part.clone());
        let rep_g_ras = dist_gmres_solve(client, comm, &a_dist, &ras, &b_dist, &mut x_g_ras, gcfg)?;
        assert!(rep_g_ras.converged, "GMRES(RAS) failed: {rep_g_ras:?}");
        assert!(rel_err_f64(&x_g_ras.gather_global(client, comm)?, &x_ns_true) < 1e-9);
        assert!(
            rep_g_ras.iterations < rep_g_jac.iterations,
            "RAS ({}) should converge faster than Jacobi ({})",
            rep_g_ras.iterations,
            rep_g_jac.iterations
        );

        let bcfg = IterativeConfig {
            max_iters: 300,
            rtol: 1e-11,
            atol: 0.0,
            check_interval: 1,
        };
        let mut x_bi = DistributedVec::zeros(client, part.clone());
        let rep_bi = dist_bicgstab_solve(client, comm, &a_dist, &bj_lu, &b_dist, &mut x_bi, bcfg)?;
        assert!(rep_bi.converged, "BiCGSTAB(BJ-LU) failed: {rep_bi:?}");
        assert!(rel_err_f64(&x_bi.gather_global(client, comm)?, &x_ns_true) < 1e-9);

        let mut x_bi_ras = DistributedVec::zeros(client, part);
        let rep_bi_ras =
            dist_bicgstab_solve(client, comm, &a_dist, &ras, &b_dist, &mut x_bi_ras, bcfg)?;
        assert!(rep_bi_ras.converged, "BiCGSTAB(RAS) failed: {rep_bi_ras:?}");
        assert!(rel_err_f64(&x_bi_ras.gather_global(client, comm)?, &x_ns_true) < 1e-9);
        Ok(())
    })
    .unwrap();
}

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn run_distributed_direct_solvers_f64(mg: &MultiGpuContext) {
    // 1. MultiGpuSparseCholesky (single RHS, multi-RHS, refactorize, compare with single-GPU)
    let (n, rp, ci, vals) = grid_2d_spd(20, 20, 0.2);
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin() + 1.5).collect();
    let b = csr_spmv_host(n, &rp, &ci, &vals, &x_true);

    let mut chol = MultiGpuSparseCholesky::<f64>::analyze(mg, n, &rp, &ci, Ordering::Amd).unwrap();
    chol.factorize(mg, &vals).unwrap();
    let x_sol = chol.solve(mg, &b).unwrap();
    let err = rel_err_f64(&x_sol, &x_true);
    assert!(
        err < 1e-11,
        "MultiGpuSparseCholesky (P={}) relerr = {err:e}",
        mg.num_devices()
    );

    // Multi-RHS solve_mat (3 columns)
    let nrhs = 3;
    let mut x_mat_true = vec![0.0; n * nrhs];
    let mut b_mat = vec![0.0; n * nrhs];
    for c in 0..nrhs {
        for i in 0..n {
            x_mat_true[i + c * n] = ((i * 5 + c * 17) as f64 * 0.11).cos() + 0.5;
        }
        let col_b = csr_spmv_host(n, &rp, &ci, &vals, &x_mat_true[c * n..(c + 1) * n]);
        b_mat[c * n..(c + 1) * n].copy_from_slice(&col_b);
    }
    let x_mat_sol = chol.solve_mat(mg, nrhs, &b_mat).unwrap();
    assert!(rel_err_f64(&x_mat_sol, &x_mat_true) < 1e-11);

    // Numeric refactorize with shifted diagonal
    let (_, _, _, vals2) = grid_2d_spd(20, 20, 1.75);
    let b2 = csr_spmv_host(n, &rp, &ci, &vals2, &x_true);
    chol.refactorize(mg, &vals2).unwrap();
    let x_sol2 = chol.solve(mg, &b2).unwrap();
    assert!(rel_err_f64(&x_sol2, &x_true) < 1e-11);

    // Cross-check against single-GPU SparseCholesky
    {
        let c0 = &mg.clients()[0];
        let csr0 = CsrMatrix::from_host(c0, n, n, &rp, &ci, &vals2).unwrap();
        let mut s_chol = SparseCholesky::analyze_csr(c0, &csr0, Ordering::Amd).unwrap();
        s_chol.factorize(c0, &csr0).unwrap();
        let b2_dev = libresparse::DeviceVec::from_slice(c0, &b2);
        let mut x0_dev = libresparse::DeviceVec::zeros(c0, n);
        s_chol.solve(c0, &b2_dev, &mut x0_dev).unwrap();
        let x0 = x0_dev.to_vec(c0).unwrap();
        assert!(rel_err_f64(&x_sol2, &x0) < 1e-11);
    }

    // 2. MultiGpuSparseLdlt (indefinite + exact global Sylvester Inertia!)
    let (n_ind, rp_ind, ci_ind, vals_ind) = grid_2d_indefinite(18, 18);
    let x_ind_true: Vec<f64> = (0..n_ind)
        .map(|i| ((i as f64) * 0.41).sin() - 0.3)
        .collect();
    let b_ind = csr_spmv_host(n_ind, &rp_ind, &ci_ind, &vals_ind, &x_ind_true);

    let mut ldlt = MultiGpuSparseLdlt::<f64>::analyze(
        mg,
        n_ind,
        &rp_ind,
        &ci_ind,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .unwrap();
    ldlt.factorize(mg, &vals_ind).unwrap();
    let x_ind_sol = ldlt.solve(mg, &b_ind).unwrap();
    let err_ldlt = rel_err_f64(&x_ind_sol, &x_ind_true);
    assert!(
        err_ldlt < 1e-11,
        "MultiGpuSparseLdlt (P={}) relerr = {err_ldlt:e}",
        mg.num_devices()
    );

    // Exact global inertia must match single-GPU SparseLdlt!
    let c0 = &mg.clients()[0];
    let csr_ind = CsrMatrix::from_host(c0, n_ind, n_ind, &rp_ind, &ci_ind, &vals_ind).unwrap();
    let mut s_ldlt = SparseLdlt::analyze_csr(c0, &csr_ind, Ordering::Amd).unwrap();
    s_ldlt.factorize(c0, &csr_ind).unwrap();
    let mg_inertia = ldlt.inertia();
    let sg_inertia = s_ldlt.inertia();
    assert_eq!(
        mg_inertia, sg_inertia,
        "MultiGpuSparseLdlt inertia {mg_inertia:?} != single-GPU {sg_inertia:?}"
    );
    assert!(mg_inertia.positive > 0 && mg_inertia.negative > 0 && mg_inertia.zero == 0);

    // Multi-RHS LDL^T solve_mat
    let mut b_ind_mat = vec![0.0; n_ind * 2];
    let mut x_ind_mat_true = vec![0.0; n_ind * 2];
    for c in 0..2 {
        for i in 0..n_ind {
            x_ind_mat_true[i + c * n_ind] = ((i * 7 + c * 13) as f64 * 0.09).cos();
        }
        let col_b = csr_spmv_host(
            n_ind,
            &rp_ind,
            &ci_ind,
            &vals_ind,
            &x_ind_mat_true[c * n_ind..(c + 1) * n_ind],
        );
        b_ind_mat[c * n_ind..(c + 1) * n_ind].copy_from_slice(&col_b);
    }
    let x_ind_mat_sol = ldlt.solve_mat(mg, 2, &b_ind_mat).unwrap();
    assert!(rel_err_f64(&x_ind_mat_sol, &x_ind_mat_true) < 1e-11);

    // 3. MultiGpuSparseLu (non-symmetric + zero diagonals -> Hopcroft-Karp matching + NoTrans & Trans!)
    let (n_lu, rp_base, ci_base, vals_base) = grid_2d_nonsym(16, 16);
    let (rp_lu, ci_lu, vals_lu) = permute_rows_for_zero_diag(n_lu, &rp_base, &ci_base, &vals_base);
    let x_lu_true: Vec<f64> = (0..n_lu).map(|i| ((i as f64) * 0.29).sin() + 0.7).collect();
    let b_lu = csr_spmv_host(n_lu, &rp_lu, &ci_lu, &vals_lu, &x_lu_true);
    let b_lu_t = csr_spmv_trans_host(n_lu, &rp_lu, &ci_lu, &vals_lu, &x_lu_true);

    let mut lu = MultiGpuSparseLu::<f64>::analyze(
        mg,
        n_lu,
        &rp_lu,
        &ci_lu,
        Ordering::Amd,
        SparseLuConfig::default(),
    )
    .unwrap();
    lu.factorize(mg, &vals_lu).unwrap();

    let x_lu_sol = lu.solve(mg, &b_lu).unwrap();
    let err_lu = rel_err_f64(&x_lu_sol, &x_lu_true);
    assert!(
        err_lu < 1e-11,
        "MultiGpuSparseLu NoTrans (P={}) relerr = {err_lu:e}",
        mg.num_devices()
    );

    let x_lu_t_sol = lu.solve_op(mg, Transpose::Trans, &b_lu_t).unwrap();
    let err_lu_t = rel_err_f64(&x_lu_t_sol, &x_lu_true);
    assert!(
        err_lu_t < 1e-11,
        "MultiGpuSparseLu Trans (P={}) relerr = {err_lu_t:e}",
        mg.num_devices()
    );

    // Multi-RHS Trans solve_mat_op
    let mut x_lu_mat_true = vec![0.0; n_lu * 2];
    let mut b_lu_t_mat = vec![0.0; n_lu * 2];
    for c in 0..2 {
        for i in 0..n_lu {
            x_lu_mat_true[i + c * n_lu] = ((i * 3 + c * 19) as f64 * 0.17).sin();
        }
        let col_bt = csr_spmv_trans_host(
            n_lu,
            &rp_lu,
            &ci_lu,
            &vals_lu,
            &x_lu_mat_true[c * n_lu..(c + 1) * n_lu],
        );
        b_lu_t_mat[c * n_lu..(c + 1) * n_lu].copy_from_slice(&col_bt);
    }
    let x_lu_t_mat_sol = lu
        .solve_mat_op(mg, Transpose::Trans, 2, &b_lu_t_mat)
        .unwrap();
    assert!(rel_err_f64(&x_lu_t_mat_sol, &x_lu_mat_true) < 1e-11);

    // Refactorize LU with scaled values
    let vals_lu2: Vec<f64> = vals_lu.iter().map(|&v| v * 1.25).collect();
    let b_lu2 = csr_spmv_host(n_lu, &rp_lu, &ci_lu, &vals_lu2, &x_lu_true);
    lu.refactorize(mg, &vals_lu2).unwrap();
    let x_lu_sol2 = lu.solve(mg, &b_lu2).unwrap();
    assert!(rel_err_f64(&x_lu_sol2, &x_lu_true) < 1e-11);
}

fn run_distributed_suite_f32(mg: &MultiGpuContext) {
    let p = mg.num_devices();
    // 1. Distributed SpMV, SpMM, PCG, GMRES(RAS) in f32
    let (n, rp, ci, vals_f64) = grid_2d_spd(12, 12, 0.3);
    let vals: Vec<f32> = vals_f64.iter().map(|&v| v as f32).collect();
    let x_true_f64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.25).sin() + 1.0).collect();
    let x_true: Vec<f32> = x_true_f64.iter().map(|&v| v as f32).collect();
    let b_ref_f64 = csr_spmv_host(n, &rp, &ci, &vals_f64, &x_true_f64);
    let b_ref: Vec<f32> = b_ref_f64.iter().map(|&v| v as f32).collect();

    mg.run_spmd(|rank, client, comm| {
        let part = RowPartition::uniform(n, rank, p)?;
        let a_dist =
            DistributedCsrMatrix::from_global_csr_host(client, comm, n, n, &rp, &ci, &vals)?;
        let x_dist = DistributedVec::from_global_host(client, part.clone(), &x_true)?;
        let mut y_dist = DistributedVec::zeros(client, part.clone());
        dist_csr_spmv(client, comm, 1.0f32, &a_dist, &x_dist, 0.0f32, &mut y_dist)?;
        let y_glb = y_dist.gather_global(client, comm)?;
        assert!(rel_err_f32(&y_glb, &b_ref) < 1e-5);

        let b_dist = DistributedVec::from_global_host(client, part.clone(), &b_ref)?;
        let jac = DistJacobiPreconditioner::from_distributed_csr(client, &a_dist)?;
        let mut x_pcg = DistributedVec::zeros(client, part.clone());
        let rep = dist_pcg_solve(
            client,
            comm,
            &a_dist,
            &jac,
            &b_dist,
            &mut x_pcg,
            IterativeConfig {
                max_iters: 300,
                rtol: 1e-5,
                atol: 0.0,
                check_interval: 1,
            },
        )?;
        assert!(rep.converged, "f32 dist_pcg_solve failed: {rep:?}");
        assert!(rel_err_f32(&x_pcg.gather_global(client, comm)?, &x_true) < 1e-4);

        let ras = DistRasPreconditioner::from_distributed_csr(client, comm, &a_dist)?;
        let mut x_gmres = DistributedVec::zeros(client, part);
        let rep_g = dist_gmres_solve(
            client,
            comm,
            &a_dist,
            &ras,
            &b_dist,
            &mut x_gmres,
            GmresConfig {
                max_iters: 200,
                restart: 30,
                rtol: 1e-5,
                atol: 0.0,
                reorthogonalize: true,
            },
        )?;
        assert!(
            rep_g.converged,
            "f32 dist_gmres_solve(RAS) failed: {rep_g:?}"
        );
        assert!(rel_err_f32(&x_gmres.gather_global(client, comm)?, &x_true) < 1e-4);
        Ok(())
    })
    .unwrap();

    // 2. MultiGpuSparseCholesky (f32)
    let mut chol = MultiGpuSparseCholesky::<f32>::analyze(mg, n, &rp, &ci, Ordering::Amd).unwrap();
    chol.factorize(mg, &vals).unwrap();
    let x_chol = chol.solve(mg, &b_ref).unwrap();
    assert!(rel_err_f32(&x_chol, &x_true) < 1e-4);

    // 3. MultiGpuSparseLdlt (f32) + exact inertia
    let (n_ind, rp_ind, ci_ind, vals_ind_f64) = grid_2d_indefinite(10, 10);
    let vals_ind: Vec<f32> = vals_ind_f64.iter().map(|&v| v as f32).collect();
    let x_ind_f64: Vec<f64> = (0..n_ind)
        .map(|i| ((i as f64) * 0.31).sin() + 0.4)
        .collect();
    let x_ind: Vec<f32> = x_ind_f64.iter().map(|&v| v as f32).collect();
    let b_ind_f64 = csr_spmv_host(n_ind, &rp_ind, &ci_ind, &vals_ind_f64, &x_ind_f64);
    let b_ind: Vec<f32> = b_ind_f64.iter().map(|&v| v as f32).collect();

    let mut ldlt = MultiGpuSparseLdlt::<f32>::analyze(
        mg,
        n_ind,
        &rp_ind,
        &ci_ind,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .unwrap();
    ldlt.factorize(mg, &vals_ind).unwrap();
    let x_ind_sol = ldlt.solve(mg, &b_ind).unwrap();
    let err_ind = rel_err_f32(&x_ind_sol, &x_ind);
    assert!(err_ind < 1e-4, "f32 MultiGpuSparseLdlt err={err_ind:.3e}");
    assert!(ldlt.inertia().positive > 0 && ldlt.inertia().negative > 0);
    assert_eq!(ldlt.inertia().positive + ldlt.inertia().negative, n_ind);

    // 4. MultiGpuSparseLu (f32, NoTrans + Trans)
    let (n_lu, rp_lu, ci_lu, vals_lu_f64) = grid_2d_nonsym(10, 10);
    let vals_lu: Vec<f32> = vals_lu_f64.iter().map(|&v| v as f32).collect();
    let x_lu_f64: Vec<f64> = (0..n_lu).map(|i| ((i as f64) * 0.17).cos() + 0.8).collect();
    let x_lu: Vec<f32> = x_lu_f64.iter().map(|&v| v as f32).collect();
    let b_lu: Vec<f32> = csr_spmv_host(n_lu, &rp_lu, &ci_lu, &vals_lu_f64, &x_lu_f64)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let b_lu_t: Vec<f32> = csr_spmv_trans_host(n_lu, &rp_lu, &ci_lu, &vals_lu_f64, &x_lu_f64)
        .iter()
        .map(|&v| v as f32)
        .collect();

    let mut lu = MultiGpuSparseLu::<f32>::analyze(
        mg,
        n_lu,
        &rp_lu,
        &ci_lu,
        Ordering::Amd,
        SparseLuConfig::default(),
    )
    .unwrap();
    lu.factorize(mg, &vals_lu).unwrap();
    assert!(rel_err_f32(&lu.solve(mg, &b_lu).unwrap(), &x_lu) < 1e-4);
    assert!(rel_err_f32(&lu.solve_op(mg, Transpose::Trans, &b_lu_t).unwrap(), &x_lu) < 1e-4);
}

// ============================================================================
// CUDA Multi-Rank Tests (P = 1, 2, 3, 4 + Topology Discovery)
// ============================================================================

#[cfg(feature = "cuda")]
#[test]
fn cuda_topology_and_multi_rank_distributed_suite() {
    let n_gpus = libresparse::cuda_device_count().unwrap();
    assert!(n_gpus >= 1, "expected at least 1 CUDA GPU");
    let peers = libresparse::cuda_peer_matrix().unwrap();
    assert_eq!(peers.len(), n_gpus);
    for (i, row) in peers.iter().enumerate() {
        assert_eq!(row.len(), n_gpus);
        assert!(row[i], "GPU {i} must be self-accessible");
    }

    // Test P = 1 (zero-overhead single-GPU degradation)
    let mg1 = MultiGpuContext::from_cuda_ordinals(&[0]).unwrap();
    run_distributed_direct_solvers_f64(&mg1);

    // Test P = 2 (either real GPUs [0, 1] if available or 2 ranks on GPU 0)
    let ord2 = if n_gpus >= 2 { vec![0, 1] } else { vec![0, 0] };
    let mg2 = MultiGpuContext::from_cuda_ordinals(&ord2).unwrap();
    run_distributed_spblas_and_krylov_f64(&mg2);
    run_distributed_direct_solvers_f64(&mg2);
    run_distributed_suite_f32(&mg2);

    // Test P = 3 (non-power-of-two recursive Nested Dissection!)
    let ord3: Vec<usize> = (0..3).map(|i| i % n_gpus).collect();
    let mg3 = MultiGpuContext::from_cuda_ordinals(&ord3).unwrap();
    run_distributed_direct_solvers_f64(&mg3);

    // Test P = 4
    let ord4: Vec<usize> = (0..4).map(|i| i % n_gpus).collect();
    let mg4 = MultiGpuContext::from_cuda_ordinals(&ord4).unwrap();
    run_distributed_spblas_and_krylov_f64(&mg4);
    run_distributed_direct_solvers_f64(&mg4);
}

// ============================================================================
// WGPU / Vulkan Multi-GPU Tests (Including Real 2-Distinct-Device Execution)
// ============================================================================

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_two_rank_and_heterogeneous_two_device_suite() {
    use libresparse::WgpuDevice;

    let mg_same =
        MultiGpuContext::from_wgpu_devices(&[WgpuDevice::default(), WgpuDevice::default()])
            .unwrap();
    run_distributed_suite_f32(&mg_same);

    #[cfg(feature = "wgpu-spirv")]
    {
        if mg_same.supports_f64() {
            run_distributed_spblas_and_krylov_f64(&mg_same);
            run_distributed_direct_solvers_f64(&mg_same);
        } else {
            let rp = [0i32, 1, 2];
            let ci = [0i32, 1];
            let res = MultiGpuSparseCholesky::<f64>::analyze(
                &mg_same,
                2,
                &rp,
                &ci,
                libresparse::Ordering::Natural,
            );
            assert!(
                matches!(
                    res,
                    Err(libresparse::LibreSparseError::UnsupportedPrecision(_))
                ),
                "expected UnsupportedPrecision, got {:?}",
                res.err()
            );
        }
    }

    // Real 2-distinct-Vulkan-device heterogeneous execution (Default GPU + Vulkan CPU lavapipe).
    // On CPU-only Lavapipe CI both ranks map to Lavapipe; on discrete/iGPU Linux hosts they span
    // two distinct Vulkan adapters. When VK_DRIVER_FILES / VK_ICD_FILENAMES isolates a single
    // hardware ICD (e.g., self-hosted GPU runners), no CPU adapter is exposed, so skip cleanly.
    #[cfg(not(target_os = "macos"))]
    {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let has_cpu_adapter =
            cubecl::future::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY))
                .iter()
                .any(|a| a.get_info().device_type == wgpu::DeviceType::Cpu);
        if !has_cpu_adapter {
            eprintln!(
                "Skipping heterogeneous GPU+CPU WGPU test: no WGPU CPU adapter (e.g. Lavapipe) exposed"
            );
            return;
        }
        let mg_hetero = MultiGpuContext::from_wgpu_devices(&[
            WgpuDevice::default(),
            WgpuDevice::new(cubecl::wgpu::WgpuDeviceKind::Cpu),
        ])
        .unwrap();
        let (n, rp, ci, vals_f64) = grid_2d_spd(10, 10, 4.5);
        let vals: Vec<f32> = vals_f64.iter().map(|&v| v as f32).collect();
        let x_true_f64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin() + 1.0).collect();
        let x_true: Vec<f32> = x_true_f64.iter().map(|&v| v as f32).collect();
        let b_ref: Vec<f32> = csr_spmv_host(n, &rp, &ci, &vals_f64, &x_true_f64)
            .iter()
            .map(|&v| v as f32)
            .collect();
        mg_hetero
            .run_spmd(|rank, client, comm| {
                let part = RowPartition::uniform(n, rank, 2)?;
                let a_dist = DistributedCsrMatrix::from_global_csr_host(
                    client, comm, n, n, &rp, &ci, &vals,
                )?;
                let x_dist = DistributedVec::from_global_host(client, part.clone(), &x_true)?;
                let mut y_dist = DistributedVec::zeros(client, part.clone());
                dist_csr_spmv(client, comm, 1.0f32, &a_dist, &x_dist, 0.0f32, &mut y_dist)?;
                assert!(rel_err_f32(&y_dist.gather_global(client, comm)?, &b_ref) < 1e-5);
                let b_dist = DistributedVec::from_global_host(client, part.clone(), &b_ref)?;
                let ras = DistRasPreconditioner::from_distributed_csr(client, comm, &a_dist)?;
                let mut x_sol = DistributedVec::zeros(client, part);
                let rep = dist_gmres_solve(
                    client,
                    comm,
                    &a_dist,
                    &ras,
                    &b_dist,
                    &mut x_sol,
                    GmresConfig {
                        max_iters: 200,
                        restart: 30,
                        rtol: 1e-5,
                        atol: 0.0,
                        reorthogonalize: true,
                    },
                )?;
                assert!(rep.converged);
                assert!(rel_err_f32(&x_sol.gather_global(client, comm)?, &x_true) < 1e-4);
                Ok(())
            })
            .unwrap();
    }
}
