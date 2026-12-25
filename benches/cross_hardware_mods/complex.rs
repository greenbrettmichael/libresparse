//! Deep Cross-Hardware Benchmarks: Complex Arithmetic (BLAS, SpBLAS, Dense Direct/Spectral,
//! Sparse Direct 32/64-bit, Krylov, Banded, Matrix Functions) and Single-Rank Distributed Ops.

use std::collections::BTreeMap;

use cubecl::prelude::*;
use libresparse::{
    ComplexBsrMatrix, ComplexCscMatrix, ComplexCsrMatrix, ComplexCsrMatrix64, ComplexDenseMatrix,
    ComplexDeviceVec, ComplexJacobiPreconditioner, ComplexOp, ComplexSparseCholesky,
    ComplexSparseCholesky64, ComplexSparseLdlt, ComplexSparseLdlt64, ComplexSparseLu,
    ComplexSparseLu64, ComplexSparseQr, ComplexSparseQr64, ComplexSymmetry, CsrTriangularAnalysis,
    Diag, DistJacobiPreconditioner, DistributedCsrMatrix, DistributedVec, EigJob, ExpmvConfig,
    GenEigType, GmresConfig, IterativeConfig, LdltConfig, LogmConfig, Ordering, PowmConfig,
    RowPartition, Side, SingleRankComm, SqrtmConfig, SvdJob, Uplo, dist_bicgstab_solve,
    dist_csr_spmv, dist_pcg_solve, zbicgstab_solve, zbsr_spmv, zcocg_solve, zcsc_spmv, zcsr_geam,
    zcsr_sddmm, zcsr_spgemm, zcsr_spmm, zcsr_spmv, zcsr_spmv_i64, zcsr_sptrsv, zcsym_solve, zdotc,
    zexpm, zexpmv, zgemm, zgemv, zgeqrf, zgesvd, zgetrf, zgmres_solve, zgpsv_strided_batch, zgtsv2,
    zgtsv2_strided_batch, zheevd, zhegvd, zherk, zlogm, zminres_solve, zpcg_solve, zpotrf, zpowm,
    zsqrtm, ztrsm,
};

use super::{
    BenchFloat, CellResult, build_lower_tri_2d, build_poisson_2d, cleanup_pool, cval,
    make_complex_csr_2d, make_complex_spd_dense, make_nonsym_dense, record_and_print, run_guarded,
    should_run, time_median_ms,
};

pub fn run<F: BenchFloat>(
    client: &Client,
    filter: &Option<Vec<String>>,
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
) {
    let prec = F::NAME;
    let c_one = cval::<F>(1.0, 0.0);
    let c_zero = cval::<F>(0.0, 0.0);
    let one = F::from_f64_lossy(1.0);
    let zero = F::from_f64_lossy(0.0);
    let tol = if F::IS_F64 { 1e-6 } else { 1e-4 };

    // 89. Complex BLAS-1/2/3 (zdotc + zgemv + zgemm 1024 + zherk + ztrsm)
    if should_run("complex_blas12_gemm_1024", filter) {
        let cell = run_guarded(|| {
            let n = 1024usize;
            let a = make_complex_spd_dense::<F>(client, n);
            let b = make_complex_spd_dense::<F>(client, n);
            let mut c = ComplexDenseMatrix::<F>::zeros(client, n, n);
            let mut tr_b = b.clone_device(client).unwrap();
            let x = ComplexDeviceVec::from_real_imag(
                client,
                &make_nonsym_dense::<F>(n, 1, 201),
                &make_nonsym_dense::<F>(n, 1, 202),
            )
            .unwrap();
            let mut y = ComplexDeviceVec::<F>::zeros(client, n);
            let ms = time_median_ms(client, 1, 3, || {
                let _ = zdotc(client, &x, &x).unwrap();
                zgemv(client, ComplexOp::NoTrans, c_one, &a, &x, c_zero, &mut y).unwrap();
                zgemm(
                    client,
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    c_one,
                    &a,
                    &b,
                    c_zero,
                    &mut c,
                )
                .unwrap();
                zherk(
                    client,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    one,
                    &a,
                    zero,
                    &mut c,
                )
                .unwrap();
                tr_b.copy_from(client, &b).unwrap();
                ztrsm(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    Diag::NonUnit,
                    c_one,
                    &a,
                    &mut tr_b,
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
        record_and_print(results, "complex_blas12_gemm_1024", prec, cell);
        cleanup_pool(client);
    }

    // 90. Complex Dense Direct (zpotrf + zgetrf + zgeqrf, 512^2)
    if should_run("complex_dense_direct_1024", filter) {
        let cell = run_guarded(|| {
            let n = 512usize;
            let a_init = make_complex_spd_dense::<F>(client, n);
            let mut a = a_init.clone_device(client).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                a.copy_from(client, &a_init).unwrap();
                let _ = zpotrf(client, Uplo::Lower, &mut a).unwrap();
                a.copy_from(client, &a_init).unwrap();
                let _ = zgetrf(client, &mut a).unwrap();
                a.copy_from(client, &a_init).unwrap();
                let _ = zgeqrf(client, &mut a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "complex_dense_direct_1024", prec, cell);
        cleanup_pool(client);
    }

    // 91. Complex Dense Spectral (zheevd + zhegvd + zgesvd, 256^2)
    if should_run("complex_dense_spectral_256", filter) {
        let cell = run_guarded(|| {
            let n = 256usize;
            let a = make_complex_spd_dense::<F>(client, n);
            let b = make_complex_spd_dense::<F>(client, n);
            let ms = time_median_ms(client, 1, 3, || {
                let _ = zheevd(client, Uplo::Lower, EigJob::ValuesAndVectors, &a).unwrap();
                let _ = zhegvd(
                    client,
                    GenEigType::AxEqLambdaBx,
                    Uplo::Lower,
                    EigJob::ValuesAndVectors,
                    &a,
                    &b,
                )
                .unwrap();
                let _ = zgesvd(client, SvdJob::Thin, &a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "complex_dense_spectral_256", prec, cell);
        cleanup_pool(client);
    }

    // 92. Complex CSR SpBLAS (zcsr_spmv + zcsr_spmm + zcsr_spgemm + zcsr_geam + zcsr_sddmm + zcsr_sptrsv)
    if should_run("complex_csr_spmv_spmm_2d_128", filter) {
        let cell = run_guarded(|| {
            let a = make_complex_csr_2d::<F>(client, 64, 0.1, 0.1);
            let n = a.nrows();
            let (ln, lrp, lci, lvals) = build_lower_tri_2d::<F>(64);
            let lim = vec![zero; lvals.len()];
            let l_mat =
                ComplexCsrMatrix::from_csr_real_imag(client, ln, ln, &lrp, &lci, &lvals, &lim)
                    .unwrap();
            let analysis =
                CsrTriangularAnalysis::analyze(client, ln, &lrp, &lci, Uplo::Lower).unwrap();

            let x =
                ComplexDeviceVec::from_real_imag(client, &vec![one; n], &vec![zero; n]).unwrap();
            let mut y = ComplexDeviceVec::<F>::zeros(client, n);
            let b_mat = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                n,
                16,
                &make_nonsym_dense::<F>(n, 16, 211),
                &make_nonsym_dense::<F>(n, 16, 212),
            )
            .unwrap();
            let d_mat = ComplexDenseMatrix::from_real_imag_col_major(
                client,
                16,
                n,
                &make_nonsym_dense::<F>(16, n, 213),
                &make_nonsym_dense::<F>(16, n, 214),
            )
            .unwrap();
            let mut c_mat = ComplexDenseMatrix::<F>::zeros(client, n, 16);
            let mut c_sddmm = make_complex_csr_2d::<F>(client, 64, 0.1, 0.1);
            let ms = time_median_ms(client, 1, 3, || {
                zcsr_spmv(client, c_one, &a, &x, c_zero, &mut y).unwrap();
                zcsr_spmm(client, c_one, &a, &b_mat, c_zero, &mut c_mat).unwrap();
                let _ = zcsr_spgemm(client, &a, &a).unwrap();
                let _ = zcsr_geam(client, c_one, &a, c_one, &a).unwrap();
                zcsr_sddmm(
                    client,
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    c_one,
                    &b_mat,
                    &d_mat,
                    c_zero,
                    &mut c_sddmm,
                )
                .unwrap();
                zcsr_sptrsv(client, &analysis, Diag::NonUnit, &l_mat, &x, &mut y).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "complex_csr_spmv_spmm_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 93. Complex Formats & 64-bit (zbsr_spmv + zcsc_spmv + zcsr_spmv_i64)
    if should_run("complex_formats_bsr_csc_i64", filter) {
        let cell = run_guarded(|| {
            let a = make_complex_csr_2d::<F>(client, 64, 0.1, 0.1);
            let n = a.nrows();
            let bs = 4usize;
            let mb = n / bs;
            let mut bsr_rp = Vec::with_capacity(mb + 1);
            let mut bsr_ci = Vec::with_capacity(mb * 3);
            let mut bsr_vals = Vec::with_capacity(mb * 3 * bs * bs);
            bsr_rp.push(0i32);
            for br in 0..mb {
                for &bc in &[br.saturating_sub(1), br, (br + 1).min(mb - 1)] {
                    if bsr_ci.last() == Some(&(bc as i32))
                        && bsr_ci.len() > *bsr_rp.last().unwrap() as usize
                    {
                        continue;
                    }
                    bsr_ci.push(bc as i32);
                    for i in 0..(bs * bs) {
                        let re = if bc == br && i % (bs + 1) == 0 {
                            F::from_f64_lossy(4.0)
                        } else {
                            F::from_f64_lossy(0.1)
                        };
                        bsr_vals.push(libresparse::Complex::new(re, F::from_f64_lossy(0.05)));
                    }
                }
                bsr_rp.push(bsr_ci.len() as i32);
            }
            let bsr = ComplexBsrMatrix::from_host(client, mb, mb, bs, &bsr_rp, &bsr_ci, &bsr_vals)
                .unwrap();
            let csc = ComplexCscMatrix::from_complex_csr(client, &a).unwrap();
            let csr64 = ComplexCsrMatrix64::from_complex_csr32(client, &a).unwrap();
            let x =
                ComplexDeviceVec::from_real_imag(client, &vec![one; n], &vec![zero; n]).unwrap();
            let mut y = ComplexDeviceVec::<F>::zeros(client, n);
            let ms = time_median_ms(client, 1, 5, || {
                zbsr_spmv(client, ComplexOp::NoTrans, c_one, &bsr, &x, c_zero, &mut y).unwrap();
                zcsc_spmv(client, ComplexOp::NoTrans, c_one, &csc, &x, c_zero, &mut y).unwrap();
                zcsr_spmv_i64(
                    client,
                    ComplexOp::NoTrans,
                    c_one,
                    &csr64,
                    &x,
                    c_zero,
                    &mut y,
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
        record_and_print(results, "complex_formats_bsr_csc_i64", prec, cell);
        cleanup_pool(client);
    }

    // 94. Complex Sparse Direct (Cholesky + LDLT + LU + QR, 2D 48^2)
    if should_run("complex_sparse_direct_2d_48", filter) {
        let cell = run_guarded(|| {
            let a = make_complex_csr_2d::<F>(client, 48, 0.2, 0.05);
            let n = a.nrows();
            let b =
                ComplexDeviceVec::from_real_imag(client, &vec![one; n], &vec![zero; n]).unwrap();
            let mut x = ComplexDeviceVec::<F>::zeros(client, n);
            let mut chol = ComplexSparseCholesky::analyze_csr(client, &a, Ordering::Amd).unwrap();
            let mut ldlt = ComplexSparseLdlt::analyze_csr(
                client,
                &a,
                ComplexSymmetry::Hermitian,
                Ordering::Amd,
                LdltConfig::default(),
            )
            .unwrap();
            let mut lu = ComplexSparseLu::analyze_csr(client, &a, Ordering::Colamd).unwrap();
            let mut qr = ComplexSparseQr::analyze_csr(client, &a, Ordering::Colamd).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                chol.factorize(client, &a).unwrap();
                chol.solve(client, &b, &mut x).unwrap();
                ldlt.factorize(client, &a).unwrap();
                ldlt.solve(client, &b, &mut x).unwrap();
                lu.factorize(client, &a).unwrap();
                lu.solve(client, &b, &mut x).unwrap();
                qr.factorize(client, &a).unwrap();
                qr.solve(client, &b, &mut x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "complex_sparse_direct_2d_48", prec, cell);
        cleanup_pool(client);
    }

    // 95. Complex 64-bit Sparse Direct (Cholesky64 + Ldlt64 + Lu64 + Qr64, 2D 32^2)
    if should_run("complex_sparse_direct_64_2d_32", filter) {
        let cell = run_guarded(|| {
            let a32 = make_complex_csr_2d::<F>(client, 32, 0.2, 0.05);
            let a = ComplexCsrMatrix64::from_complex_csr32(client, &a32).unwrap();
            let n = a32.nrows();
            let b =
                ComplexDeviceVec::from_real_imag(client, &vec![one; n], &vec![zero; n]).unwrap();
            let mut x = ComplexDeviceVec::<F>::zeros(client, n);
            let mut chol =
                ComplexSparseCholesky64::analyze_csr64(client, &a, Ordering::Amd).unwrap();
            let mut ldlt = ComplexSparseLdlt64::analyze_csr64(
                client,
                &a,
                Ordering::Amd,
                ComplexSymmetry::Hermitian,
            )
            .unwrap();
            let mut lu = ComplexSparseLu64::analyze_csr64(client, &a, Ordering::Colamd).unwrap();
            let mut qr = ComplexSparseQr64::analyze_csr64(client, &a, Ordering::Colamd).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                chol.factorize(client, &a).unwrap();
                chol.solve(client, &b, &mut x).unwrap();
                ldlt.factorize(client, &a).unwrap();
                ldlt.solve(client, &b, &mut x).unwrap();
                lu.factorize(client, &a).unwrap();
                lu.solve(client, &b, &mut x).unwrap();
                qr.factorize(client, &a).unwrap();
                qr.solve(client, &b, &mut x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "complex_sparse_direct_64_2d_32", prec, cell);
        cleanup_pool(client);
    }

    // 96. Complex Krylov (zpcg + zgmres + zbicgstab + zminres + zcocg + zcsym, 2D 64^2)
    if should_run("complex_krylov_2d_64", filter) {
        let cell = run_guarded(|| {
            let a_herm = make_complex_csr_2d::<F>(client, 64, 0.25, 0.05);
            // Complex-symmetric (A = A^T) for COCG / CSYM
            let (n, rp, ci, re_v) = build_poisson_2d::<F>(64, 0.25);
            let im_v: Vec<F> = re_v
                .iter()
                .map(|&v| {
                    if v > zero {
                        F::from_f64_lossy(0.2)
                    } else {
                        zero
                    }
                })
                .collect();
            let a_csym =
                ComplexCsrMatrix::from_csr_real_imag(client, n, n, &rp, &ci, &re_v, &im_v).unwrap();

            let pre_h = ComplexJacobiPreconditioner::from_csr(client, &a_herm).unwrap();
            let pre_s = ComplexJacobiPreconditioner::from_csr(client, &a_csym).unwrap();
            let b =
                ComplexDeviceVec::from_real_imag(client, &vec![one; n], &vec![zero; n]).unwrap();
            let icfg = IterativeConfig {
                max_iters: 150,
                rtol: tol,
                atol: 0.0,
                ..IterativeConfig::default()
            };
            let gcfg = GmresConfig {
                restart: 25,
                max_iters: 150,
                rtol: tol,
                atol: 0.0,
                ..GmresConfig::default()
            };

            let ms = time_median_ms(client, 1, 3, || {
                let mut x = ComplexDeviceVec::<F>::zeros(client, n);
                let _ = zpcg_solve(client, &a_herm, &pre_h, &b, &mut x, &icfg).unwrap();
                x = ComplexDeviceVec::<F>::zeros(client, n);
                let _ = zgmres_solve(client, &a_herm, &pre_h, &b, &mut x, &gcfg).unwrap();
                x = ComplexDeviceVec::<F>::zeros(client, n);
                let _ = zbicgstab_solve(client, &a_herm, &pre_h, &b, &mut x, &icfg).unwrap();
                x = ComplexDeviceVec::<F>::zeros(client, n);
                let _ = zminres_solve(client, &a_herm, &pre_h, &b, &mut x, &icfg).unwrap();
                x = ComplexDeviceVec::<F>::zeros(client, n);
                let _ = zcocg_solve(client, &a_csym, &pre_s, &b, &mut x, &icfg).unwrap();
                x = ComplexDeviceVec::<F>::zeros(client, n);
                let _ = zcsym_solve(client, &a_csym, &b, &mut x, &icfg).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "complex_krylov_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 97. Complex Banded (zgtsv2 + zgtsv2_strided_batch + zgpsv_strided_batch)
    if should_run("complex_banded_zgtsv2_zgpsv", filter) {
        let cell = run_guarded(|| {
            let m = 4096usize;
            let dl = ComplexDeviceVec::from_real_imag(
                client,
                &vec![F::from_f64_lossy(-1.0); m],
                &vec![zero; m],
            )
            .unwrap();
            let d = ComplexDeviceVec::from_real_imag(
                client,
                &vec![F::from_f64_lossy(4.0); m],
                &vec![F::from_f64_lossy(0.5); m],
            )
            .unwrap();
            let du = ComplexDeviceVec::from_real_imag(
                client,
                &vec![F::from_f64_lossy(-1.0); m],
                &vec![zero; m],
            )
            .unwrap();
            let x_init =
                ComplexDeviceVec::from_real_imag(client, &vec![one; m], &vec![zero; m]).unwrap();
            let mut x = ComplexDeviceVec::<F>::zeros(client, m);

            let bm = 256usize;
            let batch = 32usize;
            let btot = bm * batch;
            let b_ds = ComplexDeviceVec::from_real_imag(
                client,
                &vec![F::from_f64_lossy(0.1); btot],
                &vec![zero; btot],
            )
            .unwrap();
            let b_dl = ComplexDeviceVec::from_real_imag(
                client,
                &vec![F::from_f64_lossy(-1.0); btot],
                &vec![zero; btot],
            )
            .unwrap();
            let b_d = ComplexDeviceVec::from_real_imag(
                client,
                &vec![F::from_f64_lossy(6.0); btot],
                &vec![F::from_f64_lossy(0.2); btot],
            )
            .unwrap();
            let b_du = ComplexDeviceVec::from_real_imag(
                client,
                &vec![F::from_f64_lossy(-1.0); btot],
                &vec![zero; btot],
            )
            .unwrap();
            let b_dw = ComplexDeviceVec::from_real_imag(
                client,
                &vec![F::from_f64_lossy(0.1); btot],
                &vec![zero; btot],
            )
            .unwrap();
            let bx_init =
                ComplexDeviceVec::from_real_imag(client, &vec![one; btot], &vec![zero; btot])
                    .unwrap();
            let mut bx = ComplexDeviceVec::<F>::zeros(client, btot);

            let ms = time_median_ms(client, 1, 5, || {
                x.copy_from(client, &x_init).unwrap();
                zgtsv2(client, m, &dl, &d, &du, &mut x).unwrap();
                bx.copy_from(client, &bx_init).unwrap();
                zgtsv2_strided_batch(client, bm, &b_dl, &b_d, &b_du, &mut bx, batch, bm).unwrap();
                bx.copy_from(client, &bx_init).unwrap();
                zgpsv_strided_batch(
                    client, bm, &b_ds, &b_dl, &b_d, &b_du, &b_dw, &mut bx, batch, bm,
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
        record_and_print(results, "complex_banded_zgtsv2_zgpsv", prec, cell);
        cleanup_pool(client);
    }

    // 98. Complex Matrix Functions (zexpm + zexpmv + zsqrtm + zlogm + zpowm)
    if should_run("complex_matfun_128", filter) {
        let cell = run_guarded(|| {
            let a = make_complex_spd_dense::<F>(client, 64);
            let a_sp = make_complex_csr_2d::<F>(client, 32, 0.2, 0.05);
            let v = ComplexDeviceVec::from_real_imag(
                client,
                &vec![one; a_sp.nrows()],
                &vec![zero; a_sp.nrows()],
            )
            .unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = zexpm(client, &a).unwrap();
                let _ = zexpmv(
                    client,
                    &a_sp,
                    libresparse::Complex::new(-0.05_f64, 0.02_f64),
                    &v,
                    &ExpmvConfig::default(),
                )
                .unwrap();
                let _ = zsqrtm(client, &a, &SqrtmConfig::default()).unwrap();
                let _ = zlogm(client, &a, &LogmConfig::default()).unwrap();
                let _ = zpowm(client, &a, 0.35, &PowmConfig::default()).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "complex_matfun_128", prec, cell);
        cleanup_pool(client);
    }

    // 99. Distributed Pipeline (SingleRankComm SpMV + PCG + BiCGSTAB, 2D 128^2)
    if should_run("distributed_single_rank_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(128, 0.05);
            let comm = SingleRankComm;
            let part = RowPartition::uniform(n, 0, 1).unwrap();
            let dist_a =
                DistributedCsrMatrix::from_global_csr_host(client, &comm, n, n, &rp, &ci, &vals)
                    .unwrap();
            let precond = DistJacobiPreconditioner::from_distributed_csr(client, &dist_a).unwrap();
            let b = DistributedVec::from_local_host(client, part.clone(), &vec![one; n]).unwrap();
            let mut y =
                DistributedVec::from_local_host(client, part.clone(), &vec![zero; n]).unwrap();
            let cfg = IterativeConfig {
                max_iters: 200,
                rtol: tol,
                atol: 0.0,
                ..IterativeConfig::default()
            };
            let ms = time_median_ms(client, 1, 3, || {
                dist_csr_spmv(client, &comm, one, &dist_a, &b, zero, &mut y).unwrap();
                let mut x =
                    DistributedVec::from_local_host(client, part.clone(), &vec![zero; n]).unwrap();
                let _ = dist_pcg_solve(client, &comm, &dist_a, &precond, &b, &mut x, cfg).unwrap();
                let mut x2 =
                    DistributedVec::from_local_host(client, part.clone(), &vec![zero; n]).unwrap();
                let _ = dist_bicgstab_solve(client, &comm, &dist_a, &precond, &b, &mut x2, cfg)
                    .unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "distributed_single_rank_2d_128", prec, cell);
        cleanup_pool(client);
    }
}
