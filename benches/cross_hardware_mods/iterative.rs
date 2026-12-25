//! Deep Cross-Hardware Benchmarks: Krylov Solvers, Preconditioners, AMG,
//! Additive Schwarz/RAS, Smoothers, Graph Ordering, and Equilibration.

use std::collections::BTreeMap;

use cubecl::prelude::*;
use libresparse::{
    AdditiveSchwarzPreconditioner, AinvPreconditioner, AmgConfig, AmgPreconditioner,
    BlockJacobiPreconditioner, BsrIc0Preconditioner, BsrIlu0Preconditioner, BsrMatrix,
    ChebyshevSmoother, CsrMatrix, CsrTransposePair, DeviceVec, EquilibrationConfig, FcgConfig,
    FcgSolver, FgmresSolver, GmresConfig, Ic0Preconditioner, IckPreconditioner,
    IdentityPreconditioner, IdrsConfig, IdrsSolver, Ilu0Preconditioner, IlukPreconditioner,
    IlutPreconditioner, IterativeConfig, JacobiPreconditioner, L1JacobiSmoother, LsmrSolver,
    LsqrSolver, MulticolorGsSmoother, ParIc0Preconditioner, ParIlu0Preconditioner, SchwarzConfig,
    Smoother, SpaiPreconditioner, SweepDirection, bicgstab_solve, cgnr_solve, equilibrate_csr,
    gmres_solve, gpu_graph_coloring, k_way_partition_csr, mc64_matching_csr, minres_solve,
    multicolor_order, pcg_solve, rcm_order_csr,
};

use super::{
    BenchFloat, CellResult, build_poisson_2d, build_unsym_2d, cleanup_pool, make_csr_2d,
    record_and_print, run_guarded, should_run, time_median_ms,
};

pub fn run<F: BenchFloat>(
    client: &Client,
    filter: &Option<Vec<String>>,
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
) {
    let prec = F::NAME;
    let one = F::from_f64_lossy(1.0);
    let tol = if F::IS_F64 { 1e-6 } else { 1e-4 };

    // 52. GMRES (2D 128^2 unsymmetric)
    if should_run("krylov_gmres_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(128, 0.05, 0.25);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let precond = JacobiPreconditioner::from_csr(client, &a).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = GmresConfig {
                restart: 30,
                max_iters: 200,
                rtol: tol,
                atol: 0.0,
                ..GmresConfig::default()
            };
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = gmres_solve(client, &a, &precond, &b, &mut x, &cfg).unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "krylov_gmres_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 53. FGMRES (2D 128^2 unsymmetric)
    if should_run("krylov_fgmres_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(128, 0.05, 0.25);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let precond = JacobiPreconditioner::from_csr(client, &a).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = GmresConfig {
                restart: 30,
                max_iters: 200,
                rtol: tol,
                atol: 0.0,
                ..GmresConfig::default()
            };
            let mut solver = FgmresSolver::<F>::new(client, n, 30);
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = solver
                    .solve(client, &a, &precond, &b, &mut x, &cfg)
                    .unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "krylov_fgmres_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 54. BiCGSTAB (2D 128^2 unsymmetric)
    if should_run("krylov_bicgstab_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(128, 0.15, 0.20);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let precond = JacobiPreconditioner::from_csr(client, &a).unwrap();
            let b_host: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(1.0 + 0.5 * super::det_val(i as u64 + 41)))
                .collect();
            let b = DeviceVec::from_slice(client, &b_host);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = IterativeConfig {
                max_iters: 300,
                rtol: tol,
                atol: 0.0,
                ..IterativeConfig::default()
            };
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = bicgstab_solve(client, &a, &precond, &b, &mut x, &cfg).unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "krylov_bicgstab_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 55. MINRES (2D 128^2 symmetric shifted)
    if should_run("krylov_minres_2d_128", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 128, 0.05);
            let n = a.nrows();
            let precond = JacobiPreconditioner::from_csr(client, &a).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = IterativeConfig {
                max_iters: 300,
                rtol: tol,
                atol: 0.0,
                ..IterativeConfig::default()
            };
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = minres_solve(client, &a, &precond, &b, &mut x, &cfg).unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "krylov_minres_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 56. FCG (2D 128^2 SPD)
    if should_run("krylov_fcg_2d_128", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 128, 0.05);
            let n = a.nrows();
            let precond = JacobiPreconditioner::from_csr(client, &a).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = FcgConfig {
                max_iters: 300,
                rtol: tol,
                atol: 0.0,
                truncation: 10,
            };
            let mut solver = FcgSolver::<F>::new(client, n, 10);
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = solver
                    .solve(client, &a, &precond, &b, &mut x, &cfg)
                    .unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "krylov_fcg_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 57. LSQR + LSMR + CGNR (2D 64^2)
    if should_run("krylov_lsqr_lsmr_2d_64", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(64, 0.2, 0.15);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let pair = CsrTransposePair::new(client, a).unwrap();
            let id_precond = IdentityPreconditioner;
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = IterativeConfig {
                max_iters: 200,
                rtol: tol,
                atol: 0.0,
                ..IterativeConfig::default()
            };
            let mut lsqr = LsqrSolver::<F>::new(client, n, n);
            let mut lsmr = LsmrSolver::<F>::new(client, n, n);
            let ms = time_median_ms(client, 1, 3, || {
                x = DeviceVec::<F>::zeros(client, n);
                let _ = lsqr
                    .solve(client, &pair, &id_precond, None, &b, &mut x, &cfg)
                    .unwrap();
                x = DeviceVec::<F>::zeros(client, n);
                let _ = lsmr
                    .solve(client, &pair, &id_precond, None, &b, &mut x, &cfg)
                    .unwrap();
                x = DeviceVec::<F>::zeros(client, n);
                let _ = cgnr_solve(client, &pair, None, &id_precond, &b, &mut x, &cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "krylov_lsqr_lsmr_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 58. IDR(s) (2D 128^2 unsymmetric)
    if should_run("krylov_idrs_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(128, 0.05, 0.25);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let precond = JacobiPreconditioner::from_csr(client, &a).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = IdrsConfig {
                s: 4,
                max_iters: 300,
                rtol: tol,
                atol: 0.0,
                ..IdrsConfig::default()
            };
            let mut solver = IdrsSolver::<F>::new(client, n, 4);
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = solver
                    .solve(client, &a, &precond, &b, &mut x, &cfg)
                    .unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "krylov_idrs_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 59. SA-AMG + PCG (2D 256^2)
    if should_run("precond_amg_pcg_2d_256", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 256, 0.01);
            let n = a.nrows();
            let amg = AmgPreconditioner::from_csr_with_config(
                client,
                &a,
                AmgConfig::smoothed_aggregation(),
            )
            .unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = IterativeConfig {
                max_iters: 100,
                rtol: tol,
                atol: 0.0,
                ..IterativeConfig::default()
            };
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = pcg_solve(client, &a, &amg, &b, &mut x, &cfg).unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "precond_amg_pcg_2d_256", prec, cell);
        cleanup_pool(client);
    }

    // 60. Additive Schwarz / RAS + GMRES (2D 128^2)
    if should_run("precond_schwarz_ras_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(128, 0.05, 0.2);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let ras =
                AdditiveSchwarzPreconditioner::build(client, &a, SchwarzConfig::default()).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = GmresConfig {
                restart: 30,
                max_iters: 100,
                rtol: tol,
                atol: 0.0,
                ..GmresConfig::default()
            };
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 3, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = gmres_solve(client, &a, &ras, &b, &mut x, &cfg).unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "precond_schwarz_ras_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 61. IC(0) + PCG (2D 128^2)
    if should_run("precond_ic0_pcg_2d_128", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 128, 0.01);
            let n = a.nrows();
            let precond = Ic0Preconditioner::from_csr(client, &a).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = IterativeConfig {
                max_iters: 200,
                rtol: tol,
                atol: 0.0,
                ..IterativeConfig::default()
            };
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = pcg_solve(client, &a, &precond, &b, &mut x, &cfg).unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "precond_ic0_pcg_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 62. ILU(0) + GMRES (2D 128^2)
    if should_run("precond_ilu0_gmres_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(128, 0.05, 0.25);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let precond = Ilu0Preconditioner::from_csr(client, &a).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let cfg = GmresConfig {
                restart: 30,
                max_iters: 150,
                rtol: tol,
                atol: 0.0,
                ..GmresConfig::default()
            };
            let mut last_iters = 0usize;
            let ms = time_median_ms(client, 1, 5, || {
                x = DeviceVec::<F>::zeros(client, n);
                let rep = gmres_solve(client, &a, &precond, &b, &mut x, &cfg).unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "precond_ilu0_gmres_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 63. Async GPU ParIC(0) + ParILU(0) (2D 128^2)
    if should_run("precond_par_ic0_ilu0_2d_128", filter) {
        let cell = run_guarded(|| {
            let a_spd = make_csr_2d::<F>(client, 128, 0.01);
            let (n, rp, ci, vals) = build_unsym_2d::<F>(128, 0.05, 0.2);
            let a_unsym = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = ParIc0Preconditioner::from_csr(client, &a_spd).unwrap();
                let _ = ParIlu0Preconditioner::from_csr(client, &a_unsym).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "precond_par_ic0_ilu0_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 64. Fill-in IC(k) + ILU(k) + ILUT (2D 64^2)
    if should_run("precond_ick_iluk_ilut_2d_64", filter) {
        let cell = run_guarded(|| {
            let a_spd = make_csr_2d::<F>(client, 64, 0.05);
            let (n, rp, ci, vals) = build_unsym_2d::<F>(64, 0.05, 0.2);
            let a_unsym = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = IckPreconditioner::from_csr(client, &a_spd).unwrap();
                let _ = IlukPreconditioner::from_csr(client, &a_unsym).unwrap();
                let _ = IlutPreconditioner::from_csr(client, &a_unsym).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "precond_ick_iluk_ilut_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 65. SPAI + AINV (2D 64^2)
    if should_run("precond_spai_ainv_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.1);
            let ms = time_median_ms(client, 1, 3, || {
                let _ = SpaiPreconditioner::from_csr(client, &a).unwrap();
                let _ = AinvPreconditioner::from_csr(client, &a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "precond_spai_ainv_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 66. Block-Jacobi + BSR-IC(0) + BSR-ILU(0) (2D 64^2, b=4)
    if should_run("precond_block_jacobi_bsr_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.05);
            let bsr = BsrMatrix::from_csr(client, &a, 4).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = BlockJacobiPreconditioner::from_csr(client, &a, 4).unwrap();
                let _ = BsrIc0Preconditioner::from_bsr(client, &bsr).unwrap();
                let _ = BsrIlu0Preconditioner::from_bsr(client, &bsr).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "precond_block_jacobi_bsr_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 67. GPU Smoothers (Chebyshev + L1-Jacobi + Multicolor-GS + JPL Graph Coloring, 2D 128^2)
    if should_run("smoothers_cheb_l1_mcgs_2d_128", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 128, 0.01);
            let n = a.nrows();
            let cheb = ChebyshevSmoother::from_csr(client, &a).unwrap();
            let l1 = L1JacobiSmoother::from_csr(client, &a).unwrap();
            let mcgs = MulticolorGsSmoother::from_csr(client, &a).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let ms = time_median_ms(client, 1, 5, || {
                let _ = gpu_graph_coloring(client, &a).unwrap();
                cheb.smooth(client, &a, &b, &mut x, 2, true, SweepDirection::Forward)
                    .unwrap();
                l1.smooth(client, &a, &b, &mut x, 2, false, SweepDirection::Forward)
                    .unwrap();
                mcgs.smooth(client, &a, &b, &mut x, 2, false, SweepDirection::Symmetric)
                    .unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "smoothers_cheb_l1_mcgs_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 68. Ordering & Graph Partitioning (RCM + Multicolor + k-way Partition, 2D 128^2)
    if should_run("ordering_rcm_mc_kway_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(128, 0.01);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = rcm_order_csr(n, &rp, &ci);
                let _ = k_way_partition_csr(n, &rp, &ci, 8);
                let _ = multicolor_order(client, &a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "ordering_rcm_mc_kway_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 69. Equilibration (GPU Ruiz + MC64 Matching, 2D 64^2)
    if should_run("equilibration_ruiz_mc64_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.05);
            let cfg = EquilibrationConfig::default();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = equilibrate_csr(client, &a, &cfg).unwrap();
                let _ = mc64_matching_csr(client, &a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "equilibration_ruiz_mc64_2d_64", prec, cell);
        cleanup_pool(client);
    }
}
