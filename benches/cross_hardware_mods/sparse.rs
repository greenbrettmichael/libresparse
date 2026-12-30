//! Deep Cross-Hardware Benchmarks: Sparse Ops, Formats (COO/CSC/BSR/VBSR/SELL-C-sigma/
//! Blocked-ELL), 64-Bit CSR64, Sparse Direct (LDLT/LU/QR/Batched/Schur/Hybrid/IR), and Banded.

use std::collections::BTreeMap;

use cubecl::prelude::*;
use libresparse::{
    BatchedSparseCholesky, BatchedSparseLdlt, BatchedSparseLu, BlockSchurEliminator, BsrMatrix,
    BsrTriangularAnalysis, CooMatrix, CscMatrix, CsrMatrix, CsrMatrix64, CsrTriangularAnalysis,
    CsrTriangularAnalysis64, DenseMatrix, DeviceVec, Diag, DirectSolver, HybridMemoryConfig,
    HybridSparseCholesky, LdltConfig, Ordering, RefinementConfig, SchurFactorKind, SellCsConfig,
    SparseCholesky, SparseCholesky64, SparseLdlt, SparseLdlt64, SparseLu, SparseLu64,
    SparseLuConfig, SparseQr, SparseQr64, SparseSchurSolver, SparseVec, Transpose, Uplo,
    VbsrMatrix, blocked_ell_spmm, blocked_ell_spmv, bsr_spgemm, bsr_spmm, bsr_spmv, bsr_spsm,
    bsr_sptrsv, coo_spmv, coo_to_csr_device, csc_spmm, csc_spmv, csr_geam, csr_geam_i64, csr_prune,
    csr_sddmm, csr_sort_indices, csr_spgemm_i64, csr_spmm_i64, csr_spmv_i64, csr_spsm,
    csr_spsm_i64, csr_sptrsv, csr_sptrsv_i64, csr_to_blocked_ell, csr_to_sellcs_with_config,
    csr_transpose, csr_transpose_i64, gpsv_strided_batch, gtsv2, gtsv2_strided_batch,
    mixed_precision_sparse_cholesky_solve, radix_sort_u32_pairs_device, sellcs_spmm, sellcs_spmv,
    spvv, vbsr_spmv,
};

use super::{
    BenchFloat, CellResult, build_lower_tri_2d, build_poisson_2d, build_unsym_2d, cleanup_pool,
    make_csr_2d, make_csr64_2d, make_nonsym_dense, record_and_print, run_guarded, should_run,
    time_median_ms,
};

pub fn run<F: BenchFloat>(
    client: &Client,
    filter: &Option<Vec<String>>,
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
) {
    let prec = F::NAME;
    let one = F::from_f64_lossy(1.0);
    let zero = F::from_f64_lossy(0.0);

    // 28. CSR GeAM (2D 256^2)
    if should_run("csr_geam_2d_256", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 256, 0.01);
            let b = make_csr_2d::<F>(client, 256, 0.5);
            let ms = time_median_ms(client, 2, 5, || {
                let _ = csr_geam(client, one, &a, F::from_f64_lossy(0.5), &b).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr_geam_2d_256", prec, cell);
        cleanup_pool(client);
    }

    // 29. CSR Transpose (2D 256^2)
    if should_run("csr_transpose_2d_256", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 256, 0.01);
            let ms = time_median_ms(client, 2, 5, || {
                let _ = csr_transpose(client, &a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr_transpose_2d_256", prec, cell);
        cleanup_pool(client);
    }

    // 30. CSR SpTRSV (2D 128^2 lower triangular)
    if should_run("csr_sptrsv_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_lower_tri_2d::<F>(128);
            let l = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let analysis = CsrTriangularAnalysis::analyze_csr(client, &l, Uplo::Lower).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let ms = time_median_ms(client, 2, 5, || {
                csr_sptrsv(client, &l, &analysis, Diag::NonUnit, &b, &mut x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr_sptrsv_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 31. CSR SpSM (2D 128^2 x 16 RHS)
    if should_run("csr_spsm_2d_128_k16", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_lower_tri_2d::<F>(128);
            let l = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let analysis = CsrTriangularAnalysis::analyze_csr(client, &l, Uplo::Lower).unwrap();
            let b = DenseMatrix::from_col_major(client, n, 16, &make_nonsym_dense::<F>(n, 16, 91))
                .unwrap();
            let mut x = DenseMatrix::<F>::zeros(client, n, 16);
            let ms = time_median_ms(client, 2, 5, || {
                csr_spsm(client, &analysis, &l, Diag::NonUnit, one, &b, &mut x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr_spsm_2d_128_k16", prec, cell);
        cleanup_pool(client);
    }

    // 32. CSR SDDMM (2D 128^2, K=64)
    if should_run("csr_sddmm_2d_128_k64", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(128, 0.01);
            let mut c = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let a = DenseMatrix::from_col_major(client, n, 64, &make_nonsym_dense::<F>(n, 64, 92))
                .unwrap();
            let b = DenseMatrix::from_col_major(client, 64, n, &make_nonsym_dense::<F>(64, n, 93))
                .unwrap();
            let ms = time_median_ms(client, 2, 5, || {
                csr_sddmm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    one,
                    &a,
                    &b,
                    zero,
                    &mut c,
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
        record_and_print(results, "csr_sddmm_2d_128_k64", prec, cell);
        cleanup_pool(client);
    }

    // 33. GPU COO-to-CSR + Radix Sort (2D 256^2)
    if should_run("coo_to_csr_sort_2d_256", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(256, 0.01);
            let mut rows_u32 = Vec::with_capacity(ci.len());
            let mut rows_i32 = Vec::with_capacity(ci.len());
            for r in 0..n {
                for _ in rp[r]..rp[r + 1] {
                    rows_u32.push(r as u32);
                    rows_i32.push(r as i32);
                }
            }
            let cols_u32: Vec<u32> = ci.iter().map(|&c| c as u32).collect();
            let rows_u_d = DeviceVec::from_slice(client, &rows_u32);
            let cols_u_d = DeviceVec::from_slice(client, &cols_u32);
            let rows_i_d = DeviceVec::from_slice(client, &rows_i32);
            let cols_i_d = DeviceVec::from_slice(client, &ci);
            let vals_d = DeviceVec::from_slice(client, &vals);
            let ms = time_median_ms(client, 1, 5, || {
                let _ = radix_sort_u32_pairs_device(client, &rows_u_d, &cols_u_d, 16).unwrap();
                let _ = coo_to_csr_device(client, n, n, &rows_i_d, &cols_i_d, &vals_d).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "coo_to_csr_sort_2d_256", prec, cell);
        cleanup_pool(client);
    }

    // 34. COO SpMV + CSC SpMV/SpMM + SparseVec spvv (2D 256^2)
    if should_run("coo_csc_spmv_2d_256", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_poisson_2d::<F>(256, 0.01);
            let csr = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let mut coo_rows = Vec::with_capacity(ci.len());
            for r in 0..n {
                for _ in rp[r]..rp[r + 1] {
                    coo_rows.push(r as i32);
                }
            }
            let coo = CooMatrix::from_host(client, n, n, &coo_rows, &ci, &vals).unwrap();
            let csc = CscMatrix::from_csr(client, &csr).unwrap();
            let x = DeviceVec::from_slice(client, &vec![one; n]);
            let mut y = DeviceVec::<F>::zeros(client, n);
            let b_mat =
                DenseMatrix::from_col_major(client, n, 8, &make_nonsym_dense::<F>(n, 8, 94))
                    .unwrap();
            let mut c_mat = DenseMatrix::<F>::zeros(client, n, 8);
            let sp_idx: Vec<i32> = (0..4096).map(|i| i * 15).collect();
            let sp_val = vec![one; 4096];
            let sv = SparseVec::from_host(client, n, &sp_idx, &sp_val).unwrap();
            let ms = time_median_ms(client, 2, 5, || {
                coo_spmv(client, one, &coo, &x, zero, &mut y).unwrap();
                csc_spmv(client, one, &csc, &x, zero, &mut y).unwrap();
                csc_spmm(
                    client,
                    Transpose::NoTrans,
                    one,
                    &csc,
                    &b_mat,
                    zero,
                    &mut c_mat,
                )
                .unwrap();
                let _ = spvv(client, &sv, &x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "coo_csc_spmv_2d_256", prec, cell);
        cleanup_pool(client);
    }

    // 35. CSR Prune + Sort Indices (2D 256^2)
    if should_run("csr_prune_sort_2d_256", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 256, 0.01);
            let tol = F::from_f64_lossy(1e-6);
            let ms = time_median_ms(client, 1, 5, || {
                let p = csr_prune(client, &a, tol).unwrap();
                let _ = csr_sort_indices(client, &p).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr_prune_sort_2d_256", prec, cell);
        cleanup_pool(client);
    }

    // 36. BSR SpMV + SpMM (b=4, 64^2 blocks)
    if should_run("bsr_spmv_spmm_b4", filter) {
        let cell = run_guarded(|| {
            let a_csr = make_csr_2d::<F>(client, 128, 0.01);
            let bsr = BsrMatrix::from_csr(client, &a_csr, 4).unwrap();
            let n = bsr.nrows();
            let x = DeviceVec::from_slice(client, &vec![one; n]);
            let mut y = DeviceVec::<F>::zeros(client, n);
            let b = DenseMatrix::from_col_major(client, n, 16, &make_nonsym_dense::<F>(n, 16, 95))
                .unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, n, 16);
            let ms = time_median_ms(client, 2, 5, || {
                bsr_spmv(client, one, &bsr, &x, zero, &mut y).unwrap();
                bsr_spmm(client, Transpose::NoTrans, one, &bsr, &b, zero, &mut c).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "bsr_spmv_spmm_b4", prec, cell);
        cleanup_pool(client);
    }

    // 37. BSR SpGEMM + SpTRSV + SpSM (b=4)
    if should_run("bsr_spgemm_sptrsv_b4", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_lower_tri_2d::<F>(64);
            let l_csr = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let bsr = BsrMatrix::from_csr(client, &l_csr, 4).unwrap();
            let analysis = BsrTriangularAnalysis::analyze_bsr(client, &bsr, Uplo::Lower).unwrap();
            let x_rhs = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x_out = DeviceVec::<F>::zeros(client, n);
            let b_mat =
                DenseMatrix::from_col_major(client, n, 8, &make_nonsym_dense::<F>(n, 8, 96))
                    .unwrap();
            let mut x_mat = DenseMatrix::<F>::zeros(client, n, 8);
            let ms = time_median_ms(client, 1, 5, || {
                let _ = bsr_spgemm(client, &bsr, &bsr).unwrap();
                bsr_sptrsv(client, &analysis, Diag::NonUnit, &bsr, &x_rhs, &mut x_out).unwrap();
                bsr_spsm(
                    client,
                    &analysis,
                    &bsr,
                    Diag::NonUnit,
                    one,
                    &b_mat,
                    &mut x_mat,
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
        record_and_print(results, "bsr_spgemm_sptrsv_b4", prec, cell);
        cleanup_pool(client);
    }

    // 38. VBSR SpMV + Block Schur Eliminator (bundle-adjustment style)
    if should_run("vbsr_block_schur_256", filter) {
        let cell = run_guarded(|| {
            let n_cams = 32usize;
            let n_pts = 256usize;
            let row_bs = vec![6usize; n_cams];
            let col_bs = vec![3usize; n_pts];
            let mut rp = Vec::with_capacity(n_cams + 1);
            let mut ci = Vec::new();
            let mut vals = Vec::new();
            rp.push(0i32);
            for c in 0..n_cams {
                for k in 0..16 {
                    let pt = (c * 8 + k) % n_pts;
                    ci.push(pt as i32);
                    for v_idx in 0..18 {
                        vals.push(F::from_f64_lossy(0.1 * ((v_idx % 5) as f64 + 1.0)));
                    }
                }
                // Sort column indices within row
                let start = rp[c] as usize;
                let mut pairs: Vec<(i32, Vec<F>)> = ci[start..]
                    .iter()
                    .enumerate()
                    .map(|(j, &col)| {
                        let base = (start + j) * 18;
                        (col, vals[base..base + 18].to_vec())
                    })
                    .collect();
                pairs.sort_by_key(|p| p.0);
                pairs.dedup_by_key(|p| p.0);
                ci.truncate(start);
                vals.truncate(start * 18);
                for (col, blk) in pairs {
                    ci.push(col);
                    vals.extend_from_slice(&blk);
                }
                rp.push(ci.len() as i32);
            }
            let e = VbsrMatrix::from_host(client, &row_bs, &col_bs, &rp, &ci, &vals).unwrap();
            let x = DeviceVec::from_slice(client, &vec![one; n_pts * 3]);
            let mut y = DeviceVec::<F>::zeros(client, n_cams * 6);
            let mut elim = BlockSchurEliminator::<F>::analyze(client, &e).unwrap();
            let mut c_diag = Vec::with_capacity(n_pts * 9);
            for _ in 0..n_pts {
                for col in 0..3 {
                    for row in 0..3 {
                        c_diag.push(if row == col {
                            F::from_f64_lossy(5.0)
                        } else {
                            zero
                        });
                    }
                }
            }
            let c_diag_d = DeviceVec::from_slice(client, &c_diag);
            let mut s_dense = DenseMatrix::<F>::zeros(client, n_cams * 6, n_cams * 6);
            let ms = time_median_ms(client, 1, 5, || {
                vbsr_spmv(client, one, &e, &x, zero, &mut y).unwrap();
                elim.factorize_c(client, &c_diag_d, &e).unwrap();
                elim.eliminate_dense(client, None, &mut s_dense).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "vbsr_block_schur_256", prec, cell);
        cleanup_pool(client);
    }

    // 39. SELL-C-sigma SpMV + SpMM (2D 256^2)
    if should_run("sellcs_spmv_spmm_2d_256", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 256, 0.01);
            let sell = csr_to_sellcs_with_config(client, &a, SellCsConfig::default()).unwrap();
            let n = a.nrows();
            let x = DeviceVec::from_slice(client, &vec![one; n]);
            let mut y = DeviceVec::<F>::zeros(client, n);
            let b = DenseMatrix::from_col_major(client, n, 16, &make_nonsym_dense::<F>(n, 16, 97))
                .unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, n, 16);
            let ms = time_median_ms(client, 2, 5, || {
                sellcs_spmv(client, &sell, &x, &mut y, one, zero).unwrap();
                sellcs_spmm(client, &sell, &b, &mut c, one, zero).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sellcs_spmv_spmm_2d_256", prec, cell);
        cleanup_pool(client);
    }

    // 40. Blocked-ELL SpMV + SpMM (b=4)
    if should_run("blocked_ell_spmv_spmm_b4", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 128, 0.01);
            let bell = csr_to_blocked_ell(client, &a, 4).unwrap();
            let n = bell.nrows();
            let x = DeviceVec::from_slice(client, &vec![one; n]);
            let mut y = DeviceVec::<F>::zeros(client, n);
            let b = DenseMatrix::from_col_major(client, n, 16, &make_nonsym_dense::<F>(n, 16, 98))
                .unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, n, 16);
            let ms = time_median_ms(client, 2, 5, || {
                blocked_ell_spmv(client, &bell, &x, &mut y, one, zero).unwrap();
                blocked_ell_spmm(client, &bell, &b, &mut c, one, zero).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "blocked_ell_spmv_spmm_b4", prec, cell);
        cleanup_pool(client);
    }

    // 41. 64-bit CSR64 SpMV + SpMM (2D 256^2)
    if should_run("csr64_spmv_spmm_2d_256", filter) {
        let cell = run_guarded(|| {
            let a = make_csr64_2d::<F>(client, 256, 0.01);
            let n = a.nrows();
            let x = DeviceVec::from_slice(client, &vec![one; n]);
            let mut y = DeviceVec::<F>::zeros(client, n);
            let b = DenseMatrix::from_col_major(client, n, 16, &make_nonsym_dense::<F>(n, 16, 101))
                .unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, n, 16);
            let ms = time_median_ms(client, 2, 5, || {
                csr_spmv_i64(client, one, &a, &x, zero, &mut y).unwrap();
                csr_spmm_i64(client, Transpose::NoTrans, one, &a, &b, zero, &mut c).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr64_spmv_spmm_2d_256", prec, cell);
        cleanup_pool(client);
    }

    // 42. 64-bit CSR64 SpGEMM + GeAM + Transpose (2D 128^2)
    if should_run("csr64_spgemm_geam_2d_128", filter) {
        let cell = run_guarded(|| {
            let a = make_csr64_2d::<F>(client, 128, 0.01);
            let ms = time_median_ms(client, 1, 5, || {
                let _ = csr_spgemm_i64(client, &a, &a).unwrap();
                let _ = csr_geam_i64(client, one, &a, one, &a).unwrap();
                let _ = csr_transpose_i64(client, &a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr64_spgemm_geam_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 43. 64-bit CSR64 SpTRSV + SpSM (2D 128^2)
    if should_run("csr64_sptrsv_spsm_2d_128", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_lower_tri_2d::<F>(128);
            let rp64: Vec<i64> = rp.into_iter().map(i64::from).collect();
            let ci64: Vec<i64> = ci.into_iter().map(i64::from).collect();
            let l = CsrMatrix64::from_host(client, n, n, &rp64, &ci64, &vals).unwrap();
            let analysis = CsrTriangularAnalysis64::analyze_csr64(client, &l, Uplo::Lower).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let bm = DenseMatrix::from_col_major(client, n, 8, &make_nonsym_dense::<F>(n, 8, 102))
                .unwrap();
            let mut xm = DenseMatrix::<F>::zeros(client, n, 8);
            let ms = time_median_ms(client, 1, 5, || {
                csr_sptrsv_i64(client, &analysis, Diag::NonUnit, &l, &b, &mut x).unwrap();
                csr_spsm_i64(client, &analysis, &l, Diag::NonUnit, one, &bm, &mut xm).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "csr64_sptrsv_spsm_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 44. 64-bit Sparse Direct (Cholesky64 + Ldlt64 + Lu64 + Qr64, 2D 64^2)
    if should_run("csr64_sparse_direct_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr64_2d::<F>(client, 64, 0.05);
            let n = a.nrows();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let mut chol = SparseCholesky64::analyze_csr64(client, &a, Ordering::Auto).unwrap();
            let mut ldlt = SparseLdlt64::analyze_csr64(client, &a, Ordering::Auto).unwrap();
            let mut lu = SparseLu64::analyze_csr64(client, &a, SparseLuConfig::default()).unwrap();
            let mut qr = SparseQr64::analyze_csr64(client, &a, Ordering::Auto).unwrap();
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
        record_and_print(results, "csr64_sparse_direct_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 45. Sparse Direct Indefinite LDL^T (2D 96^2)
    if should_run("sparse_ldlt_2d_96", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 96, -0.5);
            let n = a.nrows();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let mut solver = SparseLdlt::analyze_csr(client, &a, Ordering::Auto).unwrap();
            let ms = time_median_ms(client, 1, 5, || {
                solver.factorize_device_status(client, &a).unwrap();
                solver.solve(client, &b, &mut x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_ldlt_2d_96", prec, cell);
        cleanup_pool(client);
    }

    // 46. Sparse Direct Unsymmetric LU (2D 96^2)
    if should_run("sparse_lu_2d_96", filter) {
        let cell = run_guarded(|| {
            let (n, rp, ci, vals) = build_unsym_2d::<F>(96, 0.1, 0.25);
            let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let mut solver = SparseLu::analyze_csr(client, &a, Ordering::Auto).unwrap();
            let ms = time_median_ms(client, 1, 5, || {
                solver.factorize_device_status(client, &a).unwrap();
                solver.solve(client, &b, &mut x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_lu_2d_96", prec, cell);
        cleanup_pool(client);
    }

    // 47. Sparse Direct Multifrontal QR (2D 64^2)
    if should_run("sparse_qr_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.05);
            let n = a.nrows();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let mut solver = SparseQr::analyze_csr(client, &a, Ordering::Auto).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                solver.factorize(client, &a).unwrap();
                solver.solve(client, &b, &mut x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_qr_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 48. Batched Sparse Direct (Cholesky + LDLT + LU, 16 x 16^2)
    if should_run("batched_sparse_direct_32x32", filter) {
        let cell = run_guarded(|| {
            let batch = 16usize;
            let mats: Vec<CsrMatrix<F>> = (0..batch)
                .map(|i| make_csr_2d::<F>(client, 16, 0.05 + 0.01 * (i as f64)))
                .collect();
            let mat_refs: Vec<&CsrMatrix<F>> = mats.iter().collect();
            let n = mats[0].nrows();
            let rhs: Vec<DeviceVec<F>> = (0..batch)
                .map(|_| DeviceVec::from_slice(client, &vec![one; n]))
                .collect();
            let rhs_refs: Vec<&DeviceVec<F>> = rhs.iter().collect();
            let mut xs: Vec<DeviceVec<F>> = (0..batch)
                .map(|_| DeviceVec::<F>::zeros(client, n))
                .collect();
            let mut bchol =
                BatchedSparseCholesky::analyze_uniform(client, &mats[0], batch, Ordering::Auto)
                    .unwrap();
            let mut bldlt = BatchedSparseLdlt::analyze_uniform(
                client,
                &mats[0],
                batch,
                Ordering::Auto,
                LdltConfig::default(),
            )
            .unwrap();
            let mut blu = BatchedSparseLu::analyze_uniform(
                client,
                &mats[0],
                batch,
                &SparseLuConfig::default(),
            )
            .unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                bchol.factorize_batch(client, &mat_refs).unwrap();
                let mut x_refs: Vec<&mut DeviceVec<F>> = xs.iter_mut().collect();
                bchol.solve_batch(client, &rhs_refs, &mut x_refs).unwrap();
                bldlt.factorize_batch(client, &mat_refs).unwrap();
                bldlt.solve_batch(client, &rhs_refs, &mut x_refs).unwrap();
                blu.factorize_batch(client, &mat_refs).unwrap();
                blu.solve_batch(client, &rhs_refs, &mut x_refs).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "batched_sparse_direct_32x32", prec, cell);
        cleanup_pool(client);
    }

    // 49. Sparse Schur Complement + Hybrid Out-of-Core Cholesky (2D 64^2)
    if should_run("sparse_schur_hybrid_2d_64", filter) {
        let cell = run_guarded(|| {
            let a = make_csr_2d::<F>(client, 64, 0.05);
            let n = a.nrows();
            let schur_idx: Vec<usize> = (0..64).collect();
            let mut schur = SparseSchurSolver::analyze(
                client,
                &a,
                &schur_idx,
                SchurFactorKind::Cholesky,
                Ordering::Auto,
            )
            .unwrap();
            let mut hybrid = HybridSparseCholesky::analyze_csr(
                client,
                &a,
                Ordering::Auto,
                HybridMemoryConfig::default(),
            )
            .unwrap();
            let b = DeviceVec::from_slice(client, &vec![one; n]);
            let mut x = DeviceVec::<F>::zeros(client, n);
            let ms = time_median_ms(client, 1, 3, || {
                schur.factorize(client, &a).unwrap();
                let _ = schur.forward_eliminate(client, &b).unwrap();
                hybrid.factorize(client, &a).unwrap();
                hybrid.solve(client, &b, &mut x).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "sparse_schur_hybrid_2d_64", prec, cell);
        cleanup_pool(client);
    }

    // 50. Mixed-Precision IR Sparse Cholesky (f32 -> f64, 2D 128^2)
    if should_run("mixed_ir_sparse_cholesky_2d_128", filter) {
        let cell = if !F::IS_F64 {
            CellResult::Unsupported {
                reason: "Mixed-precision f32->f64 sparse iterative refinement targets f64 precision only".to_string(),
            }
        } else {
            run_guarded(|| {
                let a64 = make_csr_2d::<f64>(client, 128, 0.01);
                let a32 = make_csr_2d::<f32>(client, 128, 0.01);
                let n = a64.nrows();
                let b = DeviceVec::from_slice(client, &vec![1.0_f64; n]);
                let mut x = DeviceVec::<f64>::zeros(client, n);
                let mut solver32 =
                    SparseCholesky::analyze_csr(client, &a32, Ordering::Auto).unwrap();
                let cfg = RefinementConfig::default();
                let ms = time_median_ms(client, 1, 3, || {
                    let _ = mixed_precision_sparse_cholesky_solve(
                        client,
                        &a64,
                        &mut solver32,
                        &b,
                        &mut x,
                        &cfg,
                    )
                    .unwrap();
                });
                CellResult::Ok {
                    time_ms: ms,
                    gflops: None,
                    gb_s: None,
                    iterations: None,
                }
            })
        };
        record_and_print(results, "mixed_ir_sparse_cholesky_2d_128", prec, cell);
        cleanup_pool(client);
    }

    // 51. Banded Tridiagonal gtsv2 + Batched gtsv2 + Pentadiagonal gpsv
    if should_run("banded_gtsv2_gpsv_64k", filter) {
        let cell = run_guarded(|| {
            let m = 16_384usize;
            let dl = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); m]);
            let d = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(4.0); m]);
            let du = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); m]);
            let x_init = DeviceVec::from_slice(client, &vec![one; m]);
            let mut x = DeviceVec::<F>::zeros(client, m);

            let bm = 512usize;
            let batch = 64usize;
            let btot = bm * batch;
            let b_ds = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(0.1); btot]);
            let b_dl = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); btot]);
            let b_d = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(6.0); btot]);
            let b_du = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); btot]);
            let b_dw = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(0.1); btot]);
            let bx_init = DeviceVec::from_slice(client, &vec![one; btot]);
            let mut bx = DeviceVec::<F>::zeros(client, btot);

            let ms = time_median_ms(client, 1, 5, || {
                x.copy_from(client, &x_init).unwrap();
                gtsv2(client, m, &dl, &d, &du, &mut x).unwrap();
                bx.copy_from(client, &bx_init).unwrap();
                gtsv2_strided_batch(client, bm, &b_dl, &b_d, &b_du, &mut bx, batch, bm).unwrap();
                bx.copy_from(client, &bx_init).unwrap();
                gpsv_strided_batch(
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
        record_and_print(results, "banded_gtsv2_gpsv_64k", prec, cell);
        cleanup_pool(client);
    }
}
