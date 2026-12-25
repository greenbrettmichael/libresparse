//! Deep Cross-Hardware Benchmarks: Sparse Spectral (LOBPCG/Lanczos/Arnoldi/Shift-Invert),
//! Randomized (rSVD/Nystrom/ID/CUR), Tensors (HOSVD/HOOI/CP-ALS/TT), Stochastic Trace
//! (Hutch++/SLQ/XTrace/XDiag), Matrix Functions, Control Theory, and Optimization/Nonlinear.

use std::collections::BTreeMap;

use cubecl::prelude::*;
use libresparse::{
    AdmmQpConfig, AdmmQpSolver, AndersonAccelerator, AndersonConfig, ArnoldiConfig, CpConfig,
    CsrMatrix, CsrTransposePair, CurConfig, DenseMatrix, DenseTensor, DeviceVec, DoglegConfig,
    DoglegSolver, EksmConfig, ExpmvConfig, HutchppConfig, IdConfig, IdentityPreconditioner,
    IterativeConfig, JfnkConfig, JfnkSolver, LanczosConfig, LevenbergMarquardtSolver, LmConfig,
    LobpcgConfig, LogmConfig, LowRankAdiConfig, MatrixFunTraceConfig, MatrixFunction, NllsJacobian,
    NllsProblem, NonlinearSystem, NystromConfig, NystromPreconditioner, PolarConfig, PowmConfig,
    Result as LsResult, RiccatiConfig, RobustLoss, RsvdConfig, ShiftInvertNonSymConfig,
    ShiftInvertSymConfig, ShiftedOperator, SqrtmConfig, Transpose, TtConfig, TuckerConfig,
    XTraceConfig, arnoldi_eig, axpby, care, cp_als, csr_spmv, cur_decomp, dare, dlyap, dsylvester,
    eval_robust_loss_and_weights, expm, expm_frechet, expmv, expmv_symmetric, gemv, hosvd,
    hutchpp_trace, hutchpp_trace_expmv, hutchpp_trace_fun, interpolative_decomp, lanczos_eig,
    lobpcg_solve, logm, lyap, lyap_chol, lyap_low_rank_adi, lyap_low_rank_eksm, mttkrp,
    nystrom_approx_csr, nystrom_approx_dense, pcg_solve, polar, powm, rsvd_csr, rsvd_dense,
    shift_invert_nonsym_eig, shift_invert_sym_eig, sqrtm, sylvester, sylvester_low_rank_eksm,
    tt_round, tt_svd, tucker_hooi, xtrace, xtrace_diag, xtrace_diag_nonsym,
};

use super::{
    BenchFloat, CellResult, build_unsym_2d, cleanup_pool, det_val, make_csr_2d, make_dense_spd_gpu,
    make_nonsym_dense, make_schur_stable_dense, make_spd_dense, make_stable_dense,
    record_and_print, run_guarded, should_run, time_median_ms,
};

/// Simple well-conditioned dense linear-plus-cubic NLLS problem for cross-platform benchmarking.
struct DenseNllsBench<F: BenchFloat> {
    a: DenseMatrix<F>,
    y: DeviceVec<F>,
    m: usize,
    n: usize,
}

impl<F: BenchFloat> NllsProblem<F> for DenseNllsBench<F> {
    fn num_residuals(&self) -> usize {
        self.m
    }
    fn num_params(&self) -> usize {
        self.n
    }
    fn eval_residual(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        r: &mut DeviceVec<F>,
    ) -> LsResult<()> {
        let one = F::from_f64_lossy(1.0);
        let neg_one = F::from_f64_lossy(-1.0);
        let zero = F::from_f64_lossy(0.0);
        gemv(client, Transpose::NoTrans, one, &self.a, x, zero, r)?;
        axpby(client, neg_one, &self.y, one, r)?;
        Ok(())
    }
    fn eval_jacobian(&mut self, _client: &Client, _x: &DeviceVec<F>) -> LsResult<NllsJacobian<F>> {
        Ok(NllsJacobian::Dense(self.a.clone_device(_client)))
    }
}

/// Simple GPU nonlinear system `F(x) = A x - b` (strictly well-conditioned across f32 & f64).
struct SparseNonlinearBench<F: BenchFloat> {
    a: CsrMatrix<F>,
    b: DeviceVec<F>,
}

impl<F: BenchFloat> NonlinearSystem<F> for SparseNonlinearBench<F> {
    fn dim(&self) -> usize {
        self.a.nrows()
    }
    fn eval_residual(
        &mut self,
        client: &Client,
        x: &DeviceVec<F>,
        f_out: &mut DeviceVec<F>,
    ) -> LsResult<()> {
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &self.a,
            x,
            F::from_f64_lossy(0.0),
            f_out,
        )?;
        axpby(
            client,
            F::from_f64_lossy(-1.0),
            &self.b,
            F::from_f64_lossy(1.0),
            f_out,
        )?;
        Ok(())
    }
}

pub fn run<F: BenchFloat>(
    client: &Client,
    filter: &Option<Vec<String>>,
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
) {
    let prec = F::NAME;
    let one = F::from_f64_lossy(1.0);
    let zero = F::from_f64_lossy(0.0);
    let tol = if F::IS_F64 { 1e-6 } else { 1e-4 };

    // 70. Sparse LOBPCG (2D 64^2, 4 eigenpairs)
    if should_run("sparse_lobpcg_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.05);
            let precond = IdentityPreconditioner;
            let cfg = LobpcgConfig {
                num_eigenvalues: 4,
                max_iter: 60,
                tol,
                ..LobpcgConfig::default()
            };
            let ms = time_median_ms(client, 1, 3, || {
                let _ = lobpcg_solve(client, &a, &precond, &cfg, None, None).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_lobpcg_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 71. Sparse Thick-Restart Lanczos (2D 64^2, 4 eigenpairs)
    if should_run("sparse_lanczos_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.05);
            let cfg = LanczosConfig {
                num_eigenvalues: 4,
                ncv: Some(20),
                max_restarts: 20,
                tol,
                ..LanczosConfig::default()
            };
            let ms = time_median_ms(client, 1, 3, || {
                let _ = lanczos_eig(client, &a, &cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_lanczos_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 72. Sparse Arnoldi / Krylov-Schur (2D 64^2 unsymmetric)
    if should_run("sparse_arnoldi_2d_64", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(64, 0.05, 0.2);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let cfg = ArnoldiConfig {
                num_eigenvalues: 4,
                ncv: Some(20),
                max_restarts: 15,
                tol,
                ..ArnoldiConfig::default()
            };
            let ms = time_median_ms(client, 1, 3, || {
                let _ = arnoldi_eig(client, &a, &cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_arnoldi_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 73. Shift-and-Invert Symmetric + Nonsymmetric Eigensolvers (2D 48^2)
    if should_run("sparse_shift_invert_2d_48", filter) {
        let cell = run_guarded(|| {
            let a_sym = make_csr_2d::<F>(client, 48, 0.05);
            let (n, rp, ci, vals) = build_unsym_2d::<F>(48, 0.05, 0.15);
            let a_nonsym = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let scfg = ShiftInvertSymConfig {
                sigma: 0.5,
                num_eigenvalues: 3,
                ncv: Some(14),
                max_restarts: 10,
                tol,
                ..Default::default()
            };
            let ncfg = ShiftInvertNonSymConfig {
                sigma: 0.5,
                num_eigenvalues: 3,
                ncv: Some(14),
                max_restarts: 10,
                tol,
                ..Default::default()
            };
            let ms = time_median_ms(client, 1, 3, || {
                let _ = shift_invert_sym_eig(client, &a_sym, None, &scfg).unwrap();
                let _ = shift_invert_nonsym_eig(client, &a_nonsym, None, &ncfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_shift_invert_2d_48", prec, cell);
        cleanup_pool(client);
    }

    // 74. Randomized SVD (Dense 1024x512 + Sparse CSR 128^2)
    if should_run("rand_rsvd_dense_csr_1024", filter) {
        let cell = run_guarded(|| {
            let a_dense = DenseMatrix::from_col_major(
                client,
                1024,
                512,
                &make_nonsym_dense::<F>(1024, 512, 111),
            )
            .unwrap();
            let a_csr = make_csr_2d::<F>(client, 128, 0.05);
            let cfg = RsvdConfig::new(24);
            let ms = time_median_ms(client, 1, 3, || {
                let _ = rsvd_dense(client, &a_dense, &cfg).unwrap();
                let _ = rsvd_csr(client, &a_csr, &cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "rand_rsvd_dense_csr_1024", prec, cell);
        cleanup_pool(client);
    }

    // 75. Randomized Nystrom Approximation (Dense 512^2 + Sparse CSR 64^2)
    if should_run("rand_nystrom_dense_csr_512", filter) {
        let cell = run_guarded(|| {
            let a_dense = make_dense_spd_gpu::<F>(client, 512);
            let a_csr = make_csr_2d::<F>(client, 64, 0.1);
            let cfg = NystromConfig::new(32);
            let ms = time_median_ms(client, 1, 3, || {
                let _ = nystrom_approx_dense(client, &a_dense, cfg).unwrap();
                let _ = nystrom_approx_csr(client, &a_csr, cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "rand_nystrom_dense_csr_512", prec, cell);
        cleanup_pool(client);
    }

    // 76. Nystrom-PCG (Dense SPD kernel 512^2)
    if should_run("rand_nystrom_pcg_512", filter) {
        let cell = run_guarded(|| {
            let n = 512usize;
            let a = make_dense_spd_gpu::<F>(client, n);
            let op = ShiftedOperator::new(&a, 0.1);
            let precond =
                NystromPreconditioner::from_dense(client, &a, 0.1, NystromConfig::new(32)).unwrap();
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
                let rep = pcg_solve(client, &op, &precond, &b, &mut x, &cfg).unwrap();
                last_iters = rep.iterations;
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: Some(last_iters),
            }
        });
        record_and_print(results, "rand_nystrom_pcg_512", prec, cell);
        cleanup_pool(client);
    }

    // 77. Interpolative Decomposition (ID) + CUR Factorization (512 x 256)
    if should_run("rand_id_cur_512", filter) {
        let cell = run_guarded(|| {
            let a = DenseMatrix::from_col_major(
                client,
                512,
                256,
                &make_nonsym_dense::<F>(512, 256, 115),
            )
            .unwrap();
            let id_cfg = IdConfig::new(24);
            let cur_cfg = CurConfig::new(24);
            let ms = time_median_ms(client, 1, 3, || {
                let _ = interpolative_decomp(client, &a, &id_cfg).unwrap();
                let _ = cur_decomp(client, &a, &cur_cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "rand_id_cur_512", prec, cell);
        cleanup_pool(client);
    }

    // 78. Tensor HOSVD + Tucker HOOI (64 x 64 x 64)
    if should_run("tensor_hosvd_hooi_64", filter) {
        let cell = run_guarded(|| {
            let shape = [64usize, 64, 64];
            let data: Vec<F> = (0..64 * 64 * 64)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 121)))
                .collect();
            let t = DenseTensor::from_slice(client, &shape, &data).unwrap();
            let cfg = TuckerConfig::new(vec![12, 12, 12]).with_max_iters(5);
            let ms = time_median_ms(client, 1, 3, || {
                let _ = hosvd(client, &t, &[12, 12, 12]).unwrap();
                let _ = tucker_hooi(client, &t, &cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "tensor_hosvd_hooi_64", prec, cell);
        cleanup_pool(client);
    }

    // 79. Tensor CP-ALS + MTTKRP + TT-SVD + TT-Round (48 x 48 x 48)
    if should_run("tensor_cp_als_tt_64", filter) {
        let cell = run_guarded(|| {
            let shape = [48usize, 48, 48];
            let data: Vec<F> = (0..48 * 48 * 48)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 122)))
                .collect();
            let t = DenseTensor::from_slice(client, &shape, &data).unwrap();
            let cp_cfg = CpConfig::new(8).with_max_iters(10);
            let tt_cfg = TtConfig::with_rel_tol(1e-2).with_max_rank(12);
            let factors: Vec<DenseMatrix<F>> = (0..3)
                .map(|k| {
                    DenseMatrix::from_col_major(
                        client,
                        48,
                        8,
                        &make_nonsym_dense::<F>(48, 8, 130 + k),
                    )
                    .unwrap()
                })
                .collect();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = mttkrp(client, &t, &factors, 0).unwrap();
                let _ = cp_als(client, &t, &cp_cfg).unwrap();
                let tt = tt_svd(client, &t, &tt_cfg).unwrap();
                let _ = tt_round(client, &tt, &tt_cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "tensor_cp_als_tt_64", prec, cell);
        cleanup_pool(client);
    }

    // 80. Stochastic Trace Hutch++ + SLQ LogDet + Expmv Trace (2D 64^2)
    if should_run("trace_hutchpp_slq_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.25);
            let hcfg = HutchppConfig::new(8, 8);
            let fcfg = MatrixFunTraceConfig::with_dims(8, 8, 12);
            let ecfg = ExpmvConfig::default();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = hutchpp_trace(client, &a, &hcfg).unwrap();
                let _ = hutchpp_trace_fun(client, &a, MatrixFunction::Log, &fcfg).unwrap();
                let _ = hutchpp_trace_expmv(client, &a, -0.05, true, &ecfg, &hcfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "trace_hutchpp_slq_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 81. XTrace + XDiag (Symmetric & Nonsymmetric, 2D 64^2)
    if should_run("trace_xtrace_xdiag_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.25);
            let a_nonsym = make_csr_2d::<F>(client, 64, 0.25);
            let pair = CsrTransposePair::new(client, a_nonsym).unwrap();
            let cfg = XTraceConfig::new(16);
            let ms = time_median_ms(client, 1, 3, || {
                let _ = xtrace(client, &a, &cfg).unwrap();
                let _ = xtrace_diag(client, &a, &cfg).unwrap();
                let _ = xtrace_diag_nonsym(client, &pair, &cfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "trace_xtrace_xdiag_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 82. Matrix Exponential: expm (256^2) + expm_frechet (128^2) + expmv / expmv_symmetric (2D 64^2)
    if should_run("matfun_expm_expmv_256", filter) {
        let cell = run_guarded(|| {
            let a256 =
                DenseMatrix::from_col_major(client, 256, 256, &make_stable_dense::<F>(256, 141))
                    .unwrap();
            let a128 =
                DenseMatrix::from_col_major(client, 128, 128, &make_stable_dense::<F>(128, 142))
                    .unwrap();
            let e128 =
                DenseMatrix::from_col_major(client, 128, 128, &make_stable_dense::<F>(128, 143))
                    .unwrap();
            let a_sp = make_csr_2d::<F>(client, 64, 0.1);
            let v = DeviceVec::from_slice(client, &vec![one; a_sp.nrows()]);
            let ecfg = ExpmvConfig::default();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = expm(client, &a256).unwrap();
                let _ = expm_frechet(client, &a128, &e128).unwrap();
                let _ = expmv(client, &a_sp, -0.05, &v, &ecfg).unwrap();
                let _ = expmv_symmetric(client, &a_sp, -0.05, &v, &ecfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "matfun_expm_expmv_256", prec, cell);
        cleanup_pool(client);
    }

    // 83. Matrix Functions: sqrtm + polar + logm + powm (128^2)
    if should_run("matfun_sqrtm_polar_logm_powm_128", filter) {
        let cell = run_guarded(|| {
            let n = 128usize;
            let a = DenseMatrix::from_col_major(client, n, n, &make_spd_dense::<F>(n)).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = sqrtm(client, &a, &SqrtmConfig::default()).unwrap();
                let _ = polar(client, &a, &PolarConfig::default()).unwrap();
                let _ = logm(client, &a, &LogmConfig::default()).unwrap();
                let _ = powm(client, &a, 0.35, &PowmConfig::default()).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "matfun_sqrtm_polar_logm_powm_128", prec, cell);
        cleanup_pool(client);
    }

    // 84. Control & Matrix Equations: sylvester + dsylvester + lyap + lyap_chol + dlyap + care + dare
    if should_run("control_sylv_lyap_riccati_128", filter) {
        let cell = run_guarded(|| {
            let n = 64usize;
            let m = 8usize;
            let a_ct =
                DenseMatrix::from_col_major(client, n, n, &make_stable_dense::<F>(n, 151)).unwrap();
            let b_ct =
                DenseMatrix::from_col_major(client, n, n, &make_stable_dense::<F>(n, 152)).unwrap();
            let a_dt =
                DenseMatrix::from_col_major(client, n, n, &make_schur_stable_dense::<F>(n, 153))
                    .unwrap();
            let b_dt =
                DenseMatrix::from_col_major(client, n, n, &make_schur_stable_dense::<F>(n, 154))
                    .unwrap();
            let q = DenseMatrix::from_col_major(client, n, n, &make_spd_dense::<F>(n)).unwrap();
            let rhs_b =
                DenseMatrix::from_col_major(client, n, m, &make_nonsym_dense::<F>(n, m, 155))
                    .unwrap();
            let r_mat = DenseMatrix::from_col_major(client, m, m, &make_spd_dense::<F>(m)).unwrap();
            let rcfg = RiccatiConfig::default();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = sylvester(client, &a_ct, &b_ct, &q).unwrap();
                let _ = dsylvester(client, &a_dt, &b_dt, &q).unwrap();
                let _ = lyap(client, &a_ct, &q).unwrap();
                let _ = lyap_chol(client, &a_ct, &rhs_b).unwrap();
                let _ = dlyap(client, &a_dt, &q).unwrap();
                let _ = care(client, &a_ct, &rhs_b, &q, &r_mat, &rcfg).unwrap();
                let _ = dare(client, &a_dt, &rhs_b, &q, &r_mat, &rcfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "control_sylv_lyap_riccati_128", prec, cell);
        cleanup_pool(client);
    }

    // 85. Sparse Low-Rank Lyapunov / Sylvester (EKSM + ADI, 2D 32^2)
    if should_run("control_sparse_lyap_2d_32", filter) {
        let cell = run_guarded(|| {
            // Stable negative Laplacian: A = -L
            let (n, rp, ci, vals_pos) = super::build_poisson_2d::<F>(32, 0.25);
            let vals_neg: Vec<F> = vals_pos.into_iter().map(|v| -v).collect();
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals_neg).unwrap();
            let b = DenseMatrix::from_col_major(client, n, 2, &make_nonsym_dense::<F>(n, 2, 161))
                .unwrap();
            let e_mat =
                DenseMatrix::from_col_major(client, n, 2, &make_nonsym_dense::<F>(n, 2, 162))
                    .unwrap();
            let eksm = EksmConfig {
                max_iters: 12,
                tol: if F::IS_F64 { 1e-6 } else { 1e-3 },
                ..Default::default()
            };
            let adi = LowRankAdiConfig {
                max_iters: 12,
                tol: if F::IS_F64 { 1e-6 } else { 1e-3 },
                ..Default::default()
            };
            let ms = time_median_ms(client, 1, 3, || {
                let _ = lyap_low_rank_eksm(client, &a, &b, &eksm).unwrap();
                let _ = lyap_low_rank_adi(client, &a, &b, &adi).unwrap();
                let _ = sylvester_low_rank_eksm(client, &a, &a, &b, &e_mat, &eksm).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "control_sparse_lyap_2d_32", prec, cell);
        cleanup_pool(client);
    }

    // 86. Nonlinear Least Squares: Levenberg-Marquardt + Dogleg + Robust IRLS Loss
    if should_run("opt_lm_dogleg_nlls_256", filter) {
        let cell = run_guarded(|| {
            let m = 256usize;
            let n = 64usize;
            let a = DenseMatrix::from_col_major(client, m, n, &make_nonsym_dense::<F>(m, n, 171))
                .unwrap();
            let y = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(m, 1, 172));
            let mut prob = DenseNllsBench { a, y, m, n };
            let lm_cfg = LmConfig {
                max_iters: 15,
                grad_tol: tol,
                loss: RobustLoss::Huber(1.0),
                ..Default::default()
            };
            let lm = LevenbergMarquardtSolver::new(lm_cfg);
            let dl_cfg = DoglegConfig {
                max_iters: 15,
                grad_tol: tol,
                ..Default::default()
            };
            let dl = DoglegSolver::new(dl_cfg);
            let res_v = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(m, 1, 173));
            let mut w_out = DeviceVec::<F>::zeros(client, m);
            let ms = time_median_ms(client, 1, 3, || {
                let mut x = DeviceVec::<F>::zeros(client, n);
                let _ = lm.solve(client, &mut prob, &mut x).unwrap();
                let mut x2 = DeviceVec::<F>::zeros(client, n);
                let _ = dl.solve(client, &mut prob, &mut x2).unwrap();
                let _ = eval_robust_loss_and_weights(
                    client,
                    &res_v,
                    1,
                    RobustLoss::Cauchy(1.0),
                    &mut w_out,
                )
                .unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "opt_lm_dogleg_nlls_256", prec, cell);
        cleanup_pool(client);
    }

    // 87. Nonlinear JFNK + Anderson Acceleration (2D 32^2)
    if should_run("opt_jfnk_anderson_2d_32", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 32, 0.25);
            let n = a.nrows();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut sys = SparseNonlinearBench { a, b };
            let jcfg = JfnkConfig {
                max_iters: 10,
                rtol: tol,
                ..Default::default()
            };
            let acfg = AndersonConfig {
                history: 5,
                max_iters: 25,
                atol: tol,
                ..AndersonConfig::default()
            };
            let mut aa = AndersonAccelerator::<F>::new(client, n, acfg).unwrap();
            let scale = F::from_f64_lossy(0.15);
            let ms = time_median_ms(client, 1, 3, || {
                let mut x = DeviceVec::<F>::zeros(client, n);
                let _ =
                    JfnkSolver::solve_unpreconditioned(client, &mut sys, &mut x, &jcfg).unwrap();
                aa.reset();
                let mut x2 = DeviceVec::<F>::zeros(client, n);
                let mut tmp = DeviceVec::<F>::zeros(client, n);
                let _ = aa
                    .solve(
                        client,
                        |c, cur, g_out| {
                            csr_spmv(c, one, &sys.a, cur, zero, &mut tmp)?;
                            g_out.copy_from(c, cur)?;
                            axpby(c, -scale, &tmp, one, g_out)?;
                            axpby(c, scale, &sys.b, one, g_out)?;
                            Ok(())
                        },
                        &mut x2,
                    )
                    .unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "opt_jfnk_anderson_2d_32", prec, cell);
        cleanup_pool(client);
    }

    // 88. Convex Quadratic Programming ADMM (OSQP-style, 256 vars)
    if should_run("opt_admm_qp_256", filter) {
        let cell = run_guarded(|| {
            let g = 16usize;
            let p_mat = make_csr_2d::<F>(client, g, 0.5);
            let n = p_mat.nrows();
            // Identity constraint matrix A = I, box bounds [-1, 1]
            let rp: Vec<i32> = (0..=n as i32).collect();
            let ci: Vec<i32> = (0..n as i32).collect();
            let vals = vec![one; n];
            let a_mat = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let q_vec = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(n, 1, 181));
            let l_vec = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); n]);
            let u_vec = DeviceVec::from_slice(client, &vec![one; n]);
            let cfg = AdmmQpConfig {
                max_iters: 200,
                eps_abs: tol,
                eps_rel: tol,
                ..Default::default()
            };
            let mut solver =
                AdmmQpSolver::setup(client, &p_mat, &q_vec, &a_mat, &l_vec, &u_vec, cfg).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                solver.reset_state(client);
                let _ = solver.solve(client).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "opt_admm_qp_256", prec, cell);
        cleanup_pool(client);
    }
}
