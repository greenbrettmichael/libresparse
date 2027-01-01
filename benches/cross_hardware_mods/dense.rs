//! Deep Cross-Hardware Benchmarks: Dense BLAS, Direct, Rank Updates, Spectral,
//! Batched, Variable-Batched, Mixed-Precision IR, and Tensor Cores.

use std::collections::BTreeMap;

use cubecl::prelude::*;
use libresparse::{
    BatchedDenseMatrix, CsrMatrix, DenseMatrix, DeviceScalar, DeviceVec, Diag, EigJob, GeevJob,
    GenEigType, RefinementConfig, SchurJob, Side, SvdJob, Transpose, UpdateSign, Uplo,
    VariableBatchedMatrix, axpy, bf16, cholupdate, csr_sddmm_f16, csr_spmm_f16, f16, gees, geev,
    gelsd, gemm_bf16_out_bf16, gemm_f16, gemm_vbatched, gemm_view, gemv, geqp3, geqrf,
    geqrf_strided_batched, gesvd, getrf_strided_batched_device_status, getrs_strided_batched,
    mixed_precision_dense_cholesky_solve, mixed_precision_dense_lu_solve, nrm2_into, ormqr,
    potrf_device_status, potrf_strided_batched_device_status, potrs_strided_batched, qr_append_row,
    qr_delete_col, qr_delete_row, qr_insert_col, qr_solve_strided_batched, qrupdate_rank1, syevd,
    syevd_strided_batched, sygvd, sytrf, sytrs, trsm,
};

use super::{
    BenchFloat, CellResult, build_poisson_2d, cleanup_pool, det_val, make_diag_dom_dense,
    make_nonsym_dense, make_spd_dense, make_sym_indef_dense, record_and_print, run_guarded,
    should_run, time_median_ms,
};

pub fn run<F: BenchFloat>(
    client: &Client,
    filter: &Option<Vec<String>>,
    results: &mut BTreeMap<String, BTreeMap<String, CellResult>>,
) {
    let prec = F::NAME;

    // 1. BLAS-1 axpy (16M)
    if should_run("blas1_axpy_16m", filter) {
        let cell = run_guarded(|| {
            let n = 16_777_216usize;
            let x_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy((i % 97) as f64 * 0.01))
                .collect();
            let y_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy((i % 89) as f64 * 0.01))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let mut y = DeviceVec::from_slice(client, &y_h);
            let alpha = F::from_f64_lossy(1.25);
            let ms = time_median_ms(client, 2, 7, || {
                axpy(client, alpha, &x, &mut y).unwrap();
            });
            let bytes = 3.0 * (n as f64) * (std::mem::size_of::<F>() as f64);
            let gb_s = (bytes / 1e9) / (ms * 1e-3);
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: Some(gb_s),
                iterations: None,
            }
        });
        record_and_print(results, "blas1_axpy_16m", prec, cell);
        cleanup_pool(client);
    }

    // 2. BLAS-1 nrm2 (16M)
    if should_run("blas1_nrm2_16m", filter) {
        let cell = run_guarded(|| {
            let n = 16_777_216usize;
            let x_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy((i % 97) as f64 * 0.01))
                .collect();
            let x = DeviceVec::from_slice(client, &x_h);
            let mut out = DeviceScalar::<F>::zero(client);
            let ms = time_median_ms(client, 2, 7, || {
                nrm2_into(client, &x, &mut out).unwrap();
            });
            let bytes = (n as f64) * (std::mem::size_of::<F>() as f64);
            let gb_s = (bytes / 1e9) / (ms * 1e-3);
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: Some(gb_s),
                iterations: None,
            }
        });
        record_and_print(results, "blas1_nrm2_16m", prec, cell);
        cleanup_pool(client);
    }

    // 3. BLAS-2 gemv (4096 x 4096)
    if should_run("blas2_gemv_4096", filter) {
        let cell = run_guarded(|| {
            let n = 4096usize;
            let a = DenseMatrix::from_col_major(client, n, n, &make_nonsym_dense::<F>(n, n, 7))
                .unwrap();
            let x = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(n, 1, 8));
            let mut y = DeviceVec::<F>::zeros(client, n);
            let one = F::from_f64_lossy(1.0);
            let zero = F::from_f64_lossy(0.0);
            let ms = time_median_ms(client, 2, 7, || {
                gemv(client, Transpose::NoTrans, one, &a, &x, zero, &mut y).unwrap();
            });
            let bytes = ((n * n + 2 * n) as f64) * (std::mem::size_of::<F>() as f64);
            let gb_s = (bytes / 1e9) / (ms * 1e-3);
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: Some(gb_s),
                iterations: None,
            }
        });
        record_and_print(results, "blas2_gemv_4096", prec, cell);
        cleanup_pool(client);
    }

    // 4. BLAS-3 trsm (2048 x 2048)
    if should_run("blas3_trsm_2048", filter) {
        let cell = run_guarded(|| {
            let n = 2048usize;
            let a = DenseMatrix::from_col_major(client, n, n, &make_diag_dom_dense::<F>(n, 11))
                .unwrap();
            let b_init =
                DenseMatrix::from_col_major(client, n, n, &make_nonsym_dense::<F>(n, n, 12))
                    .unwrap();
            let mut b = DenseMatrix::<F>::uninit(client, n, n);
            let one = F::from_f64_lossy(1.0);
            let ms = time_median_ms(client, 1, 5, || {
                b.copy_from(client, &b_init).unwrap();
                trsm(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::NonUnit,
                    one,
                    &a,
                    &mut b,
                )
                .unwrap();
            });
            let flops = (n as f64).powi(3);
            let gflops = (flops / 1e9) / (ms * 1e-3);
            CellResult::Ok {
                time_ms: ms,
                gflops: Some(gflops),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "blas3_trsm_2048", prec, cell);
        cleanup_pool(client);
    }

    // 5. BLAS-3 gemm_view submatrix (1024^3 inside 1536^2)
    if should_run("blas3_gemm_view_1024", filter) {
        if prec == "f32"
            && let Ok(v_str) = std::env::var("LIBRESPARSE_DUMP_ISA")
        {
            let v: usize = v_str.parse().unwrap_or(0);
            libresparse::INTEL_GEMM_VARIANT.store(v, std::sync::atomic::Ordering::Relaxed);
            let n_small = 256usize;
            let ap = DenseMatrix::from_col_major(
                client,
                n_small,
                n_small,
                &make_nonsym_dense::<F>(n_small, n_small, 15),
            )
            .unwrap();
            let bp = DenseMatrix::from_col_major(
                client,
                n_small,
                n_small,
                &make_nonsym_dense::<F>(n_small, n_small, 16),
            )
            .unwrap();
            let mut cp = DenseMatrix::<F>::zeros(client, n_small, n_small);
            libresparse::gemm(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                F::from_f64_lossy(1.0),
                &ap,
                &bp,
                F::from_f64_lossy(0.0),
                &mut cp,
            )
            .unwrap();
            let _ = cp.to_col_major_vec(client);
            std::process::exit(0);
        }
        let cell = run_guarded(|| {
            let big = 1536usize;
            let n = 1024usize;
            let a = DenseMatrix::from_col_major(
                client,
                big,
                big,
                &make_nonsym_dense::<F>(big, big, 15),
            )
            .unwrap();
            let b = DenseMatrix::from_col_major(
                client,
                big,
                big,
                &make_nonsym_dense::<F>(big, big, 16),
            )
            .unwrap();
            let mut c = DenseMatrix::<F>::zeros(client, big, big);
            let one = F::from_f64_lossy(1.0);
            let zero = F::from_f64_lossy(0.0);
            let ms = time_median_ms(client, 2, 5, || {
                let av = a.submatrix(128, 128, n, n).unwrap();
                let bv = b.submatrix(128, 128, n, n).unwrap();
                let mut cv = c.submatrix_mut(128, 128, n, n).unwrap();
                gemm_view(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    one,
                    av,
                    bv,
                    zero,
                    &mut cv,
                )
                .unwrap();
            });
            let hw = &client.properties().hardware;
            if hw.plane_size_min < 32 && prec == "f32" {
                let ap =
                    DenseMatrix::from_col_major(client, n, n, &make_nonsym_dense::<F>(n, n, 15))
                        .unwrap();
                let bp =
                    DenseMatrix::from_col_major(client, n, n, &make_nonsym_dense::<F>(n, n, 16))
                        .unwrap();
                let mut cp = DenseMatrix::<F>::zeros(client, n, n);
                let n2 = 2048usize;
                let a2 = DenseMatrix::from_col_major(
                    client,
                    n2,
                    n2,
                    &make_nonsym_dense::<F>(n2, n2, 17),
                )
                .unwrap();
                let b2 = DenseMatrix::from_col_major(
                    client,
                    n2,
                    n2,
                    &make_nonsym_dense::<F>(n2, n2, 18),
                )
                .unwrap();
                let mut c2 = DenseMatrix::<F>::zeros(client, n2, n2);

                libresparse::INTEL_GEMM_VARIANT.store(0, std::sync::atomic::Ordering::Relaxed);
                libresparse::gemm(
                    client,
                    Transpose::NoTrans,
                    Transpose::NoTrans,
                    one,
                    &ap,
                    &bp,
                    zero,
                    &mut cp,
                )
                .unwrap();
                let c_ref = cp.to_col_major_vec(client).unwrap();

                let props = client.properties();
                eprintln!(
                    "[BAKEOFF_CAPS {}] plane_ops={} plane_size={}..={} max_smem={}",
                    client.name(),
                    props.features.plane.contains(cubecl::features::Plane::Ops),
                    props.hardware.plane_size_min,
                    props.hardware.plane_size_max,
                    props.hardware.max_shared_memory_size,
                );
                let names = [
                    "V0_r8_base",
                    "V1_simd16_k16_sb",
                    "V2_simd16_k16_sb_reg",
                    "V3_simd16_k8_sb_reg",
                    "V4_simd8_k8_sb_reg_1loop",
                    "V5_simd8_k8_sb_nopref",
                ];
                let exe = std::env::current_exe().ok();
                for (v, name) in names.iter().enumerate() {
                    libresparse::INTEL_GEMM_VARIANT.store(v, std::sync::atomic::Ordering::Relaxed);
                    libresparse::gemm(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        one,
                        &ap,
                        &bp,
                        zero,
                        &mut cp,
                    )
                    .unwrap();
                    let c_got = cp.to_col_major_vec(client).unwrap();
                    let mut max_diff = 0.0_f64;
                    for (x, y) in c_ref.iter().zip(c_got.iter()) {
                        let d = (x.to_f64().unwrap_or(0.0) - y.to_f64().unwrap_or(0.0)).abs();
                        if d > max_diff {
                            max_diff = d;
                        }
                    }
                    let ms1024 = time_median_ms(client, 4, 7, || {
                        libresparse::gemm(
                            client,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            one,
                            &ap,
                            &bp,
                            zero,
                            &mut cp,
                        )
                        .unwrap();
                    });
                    let ms2048 = time_median_ms(client, 2, 5, || {
                        libresparse::gemm(
                            client,
                            Transpose::NoTrans,
                            Transpose::NoTrans,
                            one,
                            &a2,
                            &b2,
                            zero,
                            &mut c2,
                        )
                        .unwrap();
                    });
                    let gf1024 = (2.0 * (n as f64).powi(3) / 1e9) / (ms1024 * 1e-3);
                    let gf2048 = (2.0 * (n2 as f64).powi(3) / 1e9) / (ms2048 * 1e-3);
                    eprintln!(
                        "[BAKEOFF {} {}] 1024={:.3}ms ({:.1} GF/s) | 2048={:.3}ms ({:.1} GF/s) | max_diff={:.2e}",
                        client.name(),
                        name,
                        ms1024,
                        gf1024,
                        ms2048,
                        gf2048,
                        max_diff
                    );
                    if let Some(ref exe_path) = exe
                        && let Ok(out) = std::process::Command::new(exe_path)
                            .args(["--suite", "deep", "--only", "blas3_gemm_view_1024"])
                            .env_remove("LIBRESPARSE_BENCH_JSON")
                            .env("MESA_SHADER_CACHE_DISABLE", "true")
                            .env("INTEL_DEBUG", "cs")
                            .env("LIBRESPARSE_DUMP_ISA", v.to_string())
                            .output()
                    {
                        let err = String::from_utf8_lossy(&out.stderr);
                        let mut last_summary = String::new();
                        let mut mad_cnt = 0usize;
                        let mut send_cnt = 0usize;
                        let mut mov_cnt = 0usize;
                        let mut inner_lines = Vec::new();
                        let mut send_lines = Vec::new();
                        let mut capture_left = 0usize;
                        let mut prev_lines: Vec<String> = Vec::new();
                        for line in err.lines() {
                            let t = line.trim();
                            if t.starts_with("Native code for") {
                                mad_cnt = 0;
                                send_cnt = 0;
                                mov_cnt = 0;
                                inner_lines.clear();
                                send_lines.clear();
                                capture_left = 0;
                                prev_lines.clear();
                                last_summary.clear();
                                continue;
                            }
                            if t.contains("spills:fills") {
                                last_summary = t.to_string();
                            }
                            if t.starts_with("mad ") || t.starts_with("mad(") {
                                mad_cnt += 1;
                                if inner_lines.is_empty() {
                                    let keep = prev_lines.len().saturating_sub(15);
                                    inner_lines.extend(prev_lines[keep..].iter().cloned());
                                    capture_left = 75;
                                }
                            } else if t.starts_with("send") {
                                send_cnt += 1;
                                if send_lines.len() < 32 {
                                    send_lines.push(t.to_string());
                                }
                            } else if t.starts_with("mov ") || t.starts_with("mov(") {
                                mov_cnt += 1;
                            }
                            if capture_left > 0 {
                                inner_lines.push(t.to_string());
                                capture_left -= 1;
                            } else if inner_lines.is_empty() {
                                prev_lines.push(t.to_string());
                                if prev_lines.len() > 24 {
                                    prev_lines.remove(0);
                                }
                            }
                        }
                        eprintln!(
                            "[ISA {} {}] mad={} send={} mov={} | {}",
                            client.name(),
                            name,
                            mad_cnt,
                            send_cnt,
                            mov_cnt,
                            last_summary
                        );
                        if v == 1 || v == 2 {
                            for sl in &send_lines {
                                eprintln!("[ISA_SEND {} {}] {}", client.name(), name, sl);
                            }
                        }
                        if v >= 1 {
                            for il in &inner_lines {
                                eprintln!("[ISA_LOOP {} {}] {}", client.name(), name, il);
                            }
                        }
                    }
                }
                libresparse::INTEL_GEMM_VARIANT.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            let flops = 2.0 * (n as f64).powi(3);
            let gflops = (flops / 1e9) / (ms * 1e-3);
            CellResult::Ok {
                time_ms: ms,
                gflops: Some(gflops),
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "blas3_gemm_view_1024", prec, cell);
        cleanup_pool(client);
    }

    // 6. Dense Bunch-Kaufman LDL^T (1024^2)
    if should_run("dense_ldlt_1024", filter) {
        let cell = run_guarded(|| {
            let n = 1024usize;
            let a_init =
                DenseMatrix::from_col_major(client, n, n, &make_sym_indef_dense::<F>(n)).unwrap();
            let b_init =
                DenseMatrix::from_col_major(client, n, 16, &make_nonsym_dense::<F>(n, 16, 21))
                    .unwrap();
            let mut a = DenseMatrix::<F>::uninit(client, n, n);
            let mut b = DenseMatrix::<F>::uninit(client, n, 16);
            let ms = time_median_ms(client, 1, 3, || {
                a.copy_from(client, &a_init).unwrap();
                b.copy_from(client, &b_init).unwrap();
                let piv = sytrf(client, Uplo::Lower, &mut a).unwrap();
                sytrs(client, Uplo::Lower, &a, &piv, &mut b).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_ldlt_1024", prec, cell);
        cleanup_pool(client);
    }

    // 7. Dense column-pivoted QR geqp3 (512^2)
    if should_run("dense_geqp3_512", filter) {
        let cell = run_guarded(|| {
            let n = 512usize;
            let a_init =
                DenseMatrix::from_col_major(client, n, n, &make_nonsym_dense::<F>(n, n, 23))
                    .unwrap();
            let mut a = DenseMatrix::<F>::uninit(client, n, n);
            let ms = time_median_ms(client, 1, 3, || {
                a.copy_from(client, &a_init).unwrap();
                let _ = geqp3(client, &mut a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_geqp3_512", prec, cell);
        cleanup_pool(client);
    }

    // 8. Dense SVD least squares gelsd (512 x 256)
    if should_run("dense_gelsd_512", filter) {
        let cell = run_guarded(|| {
            let m = 512usize;
            let n = 256usize;
            let a = DenseMatrix::from_col_major(client, m, n, &make_nonsym_dense::<F>(m, n, 24))
                .unwrap();
            let b = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(m, 1, 25));
            let ms = time_median_ms(client, 1, 3, || {
                let _ = gelsd(client, &a, &b, None).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_gelsd_512", prec, cell);
        cleanup_pool(client);
    }

    // 9. Rank-1 Cholesky update (1024)
    if should_run("rank_cholupdate_1024", filter) {
        let cell = run_guarded(|| {
            let n = 1024usize;
            let mut l_init =
                DenseMatrix::from_col_major(client, n, n, &make_spd_dense::<F>(n)).unwrap();
            potrf_device_status(client, &mut l_init).unwrap();
            let mut l = DenseMatrix::<F>::uninit(client, n, n);
            let x = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(n, 1, 27));
            let ms = time_median_ms(client, 1, 5, || {
                l.copy_from(client, &l_init).unwrap();
                cholupdate(client, Uplo::Lower, &mut l, &x, UpdateSign::Update).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "rank_cholupdate_1024", prec, cell);
        cleanup_pool(client);
    }

    // 10. Rank-1 QR update (512^2)
    if should_run("rank_qrupdate_512", filter) {
        let cell = run_guarded(|| {
            let n = 512usize;
            let mut a_qr =
                DenseMatrix::from_col_major(client, n, n, &make_diag_dom_dense::<F>(n, 29))
                    .unwrap();
            let tau = geqrf(client, &mut a_qr).unwrap();
            let mut q_init = DenseMatrix::<F>::identity(client, n);
            ormqr(client, Transpose::NoTrans, &a_qr, &tau, &mut q_init).unwrap();
            // Extract upper triangle R on host for clean baseline
            let mut r_host = a_qr.to_col_major_vec(client).unwrap();
            for j in 0..n {
                for i in (j + 1)..n {
                    r_host[j * n + i] = F::from_f64_lossy(0.0);
                }
            }
            let r_init = DenseMatrix::from_col_major(client, n, n, &r_host).unwrap();
            let mut q = DenseMatrix::<F>::uninit(client, n, n);
            let mut r = DenseMatrix::<F>::uninit(client, n, n);
            let u = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(n, 1, 30));
            let v = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(n, 1, 31));
            let ms = time_median_ms(client, 1, 5, || {
                q.copy_from(client, &q_init).unwrap();
                r.copy_from(client, &r_init).unwrap();
                qrupdate_rank1(client, &mut q, &mut r, &u, &v).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "rank_qrupdate_512", prec, cell);
        cleanup_pool(client);
    }

    // 11. QR insert & delete column (512 x 256)
    if should_run("rank_qr_insert_delete_col_512", filter) {
        let cell = run_guarded(|| {
            let m = 512usize;
            let n = 256usize;
            let mut a_qr =
                DenseMatrix::from_col_major(client, m, n, &make_nonsym_dense::<F>(m, n, 32))
                    .unwrap();
            let tau = geqrf(client, &mut a_qr).unwrap();
            let mut q_init = DenseMatrix::<F>::identity(client, m);
            ormqr(client, Transpose::NoTrans, &a_qr, &tau, &mut q_init).unwrap();
            let mut r_host = a_qr.to_col_major_vec(client).unwrap();
            for j in 0..n {
                for i in (j + 1)..m {
                    r_host[j * m + i] = F::from_f64_lossy(0.0);
                }
            }
            let r_init = DenseMatrix::from_col_major(client, m, n, &r_host).unwrap();
            let mut q = DenseMatrix::<F>::uninit(client, m, m);
            let col = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(m, 1, 33));
            let ms = time_median_ms(client, 1, 3, || {
                q.copy_from(client, &q_init).unwrap();
                let r_ins = qr_insert_col(client, &mut q, &r_init, n / 2, &col).unwrap();
                let _r_del = qr_delete_col(client, &mut q, &r_ins, n / 2).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "rank_qr_insert_delete_col_512", prec, cell);
        cleanup_pool(client);
    }

    // 12. QR append & delete row (512 x 256)
    if should_run("rank_qr_append_delete_row_512", filter) {
        let cell = run_guarded(|| {
            let m = 512usize;
            let n = 256usize;
            let mut a_qr =
                DenseMatrix::from_col_major(client, m, n, &make_nonsym_dense::<F>(m, n, 34))
                    .unwrap();
            let tau = geqrf(client, &mut a_qr).unwrap();
            let mut q_init = DenseMatrix::<F>::identity(client, m);
            ormqr(client, Transpose::NoTrans, &a_qr, &tau, &mut q_init).unwrap();
            let mut r_host = a_qr.to_col_major_vec(client).unwrap();
            for j in 0..n {
                for i in (j + 1)..m {
                    r_host[j * m + i] = F::from_f64_lossy(0.0);
                }
            }
            let r_init = DenseMatrix::from_col_major(client, m, n, &r_host).unwrap();
            let row = DeviceVec::from_slice(client, &make_nonsym_dense::<F>(n, 1, 35));
            let ms = time_median_ms(client, 1, 3, || {
                let (q_app, r_app) = qr_append_row(client, &q_init, &r_init, &row).unwrap();
                let _ = qr_delete_row(client, &q_app, &r_app, m).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "rank_qr_append_delete_row_512", prec, cell);
        cleanup_pool(client);
    }

    // 13. Dense symmetric eigendecomposition syevd (512^2)
    if should_run("dense_syevd_512", filter) {
        let cell = run_guarded(|| {
            let n = 512usize;
            let a = DenseMatrix::from_col_major(client, n, n, &make_spd_dense::<F>(n)).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = syevd(client, EigJob::ValuesAndVectors, Uplo::Lower, &a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_syevd_512", prec, cell);
        cleanup_pool(client);
    }

    // 14. Dense generalized SPD eigendecomposition sygvd (512^2)
    if should_run("dense_sygvd_512", filter) {
        let cell = run_guarded(|| {
            let n = 512usize;
            let a = DenseMatrix::from_col_major(client, n, n, &make_spd_dense::<F>(n)).unwrap();
            let b = DenseMatrix::from_col_major(client, n, n, &make_spd_dense::<F>(n)).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = sygvd(
                    client,
                    GenEigType::AxEqLambdaBx,
                    EigJob::ValuesAndVectors,
                    Uplo::Lower,
                    &a,
                    &b,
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
        record_and_print(results, "dense_sygvd_512", prec, cell);
        cleanup_pool(client);
    }

    // 15. Dense SVD gesvd (512^2)
    if should_run("dense_gesvd_512", filter) {
        let cell = run_guarded(|| {
            let n = 512usize;
            let a = DenseMatrix::from_col_major(client, n, n, &make_nonsym_dense::<F>(n, n, 41))
                .unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = gesvd(client, SvdJob::Thin, &a).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_gesvd_512", prec, cell);
        cleanup_pool(client);
    }

    // 16. Dense real Schur decomposition gees (256^2)
    if should_run("dense_gees_256", filter) {
        let cell = run_guarded(|| {
            let n = 256usize;
            let a = DenseMatrix::from_col_major(client, n, n, &make_diag_dom_dense::<F>(n, 43))
                .unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = gees(client, &a, SchurJob::SchurAndVectors).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_gees_256", prec, cell);
        cleanup_pool(client);
    }

    // 17. Dense nonsymmetric eigenproblem geev (256^2)
    if should_run("dense_geev_256", filter) {
        let cell = run_guarded(|| {
            let n = 256usize;
            let a = DenseMatrix::from_col_major(client, n, n, &make_diag_dom_dense::<F>(n, 44))
                .unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = geev(client, &a, GeevJob::None, GeevJob::Compute).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "dense_geev_256", prec, cell);
        cleanup_pool(client);
    }

    // 18. Strided-batched Cholesky (4096 x 16^2)
    if should_run("batched_cholesky_4096x16", filter) {
        let cell = run_guarded(|| {
            let batch = 4096usize;
            let n = 16usize;
            let one_spd = make_spd_dense::<F>(n);
            let mut all_a = Vec::with_capacity(batch * n * n);
            for _ in 0..batch {
                all_a.extend_from_slice(&one_spd);
            }
            let all_b: Vec<F> = (0..batch * n * 4)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 51)))
                .collect();
            let a_init = BatchedDenseMatrix::from_col_major(client, batch, n, n, &all_a).unwrap();
            let b_init = BatchedDenseMatrix::from_col_major(client, batch, n, 4, &all_b).unwrap();
            let mut a = a_init.clone_device(client);
            let mut b = b_init.clone_device(client);
            let ms = time_median_ms(client, 2, 5, || {
                a = a_init.clone_device(client);
                b = b_init.clone_device(client);
                let _ = potrf_strided_batched_device_status(client, &mut a).unwrap();
                potrs_strided_batched(client, &a, &mut b).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "batched_cholesky_4096x16", prec, cell);
        cleanup_pool(client);
    }

    // 19. Strided-batched LU (4096 x 16^2)
    if should_run("batched_lu_4096x16", filter) {
        let cell = run_guarded(|| {
            let batch = 4096usize;
            let n = 16usize;
            let one_dd = make_diag_dom_dense::<F>(n, 52);
            let mut all_a = Vec::with_capacity(batch * n * n);
            for _ in 0..batch {
                all_a.extend_from_slice(&one_dd);
            }
            let all_b: Vec<F> = (0..batch * n * 4)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 53)))
                .collect();
            let a_init = BatchedDenseMatrix::from_col_major(client, batch, n, n, &all_a).unwrap();
            let b_init = BatchedDenseMatrix::from_col_major(client, batch, n, 4, &all_b).unwrap();
            let mut a = a_init.clone_device(client);
            let mut b = b_init.clone_device(client);
            let ms = time_median_ms(client, 2, 5, || {
                a = a_init.clone_device(client);
                b = b_init.clone_device(client);
                let (piv, _) = getrf_strided_batched_device_status(client, &mut a).unwrap();
                getrs_strided_batched(client, Transpose::NoTrans, &a, &piv, &mut b).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "batched_lu_4096x16", prec, cell);
        cleanup_pool(client);
    }

    // 20. Strided-batched QR + solve (1024 x 16^2)
    if should_run("batched_qr_1024x16", filter) {
        let cell = run_guarded(|| {
            let batch = 1024usize;
            let n = 16usize;
            let one_dd = make_diag_dom_dense::<F>(n, 54);
            let mut all_a = Vec::with_capacity(batch * n * n);
            for _ in 0..batch {
                all_a.extend_from_slice(&one_dd);
            }
            let all_b: Vec<F> = (0..batch * n * 2)
                .map(|i| F::from_f64_lossy(det_val(i as u64 + 55)))
                .collect();
            let a_init = BatchedDenseMatrix::from_col_major(client, batch, n, n, &all_a).unwrap();
            let b_init = BatchedDenseMatrix::from_col_major(client, batch, n, 2, &all_b).unwrap();
            let ms = time_median_ms(client, 1, 5, || {
                let mut a = a_init.clone_device(client);
                let _ = geqrf_strided_batched(client, &mut a).unwrap();
                let mut a2 = a_init.clone_device(client);
                let _ = qr_solve_strided_batched(client, &mut a2, &b_init).unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "batched_qr_1024x16", prec, cell);
        cleanup_pool(client);
    }

    // 21. Strided-batched symmetric eigendecomposition (256 x 32^2)
    if should_run("batched_syevd_256x32", filter) {
        let cell = run_guarded(|| {
            let batch = 256usize;
            let n = 32usize;
            let one_spd = make_spd_dense::<F>(n);
            let mut all_a = Vec::with_capacity(batch * n * n);
            for _ in 0..batch {
                all_a.extend_from_slice(&one_spd);
            }
            let a = BatchedDenseMatrix::from_col_major(client, batch, n, n, &all_a).unwrap();
            let ms = time_median_ms(client, 1, 3, || {
                let _ = syevd_strided_batched(client, Uplo::Lower, EigJob::ValuesAndVectors, &a)
                    .unwrap();
            });
            CellResult::Ok {
                time_ms: ms,
                gflops: None,
                gb_s: None,
                iterations: None,
            }
        });
        record_and_print(results, "batched_syevd_256x32", prec, cell);
        cleanup_pool(client);
    }

    // 22. Variable-batched GEMM (256 matrices, sizes 8..32)
    if should_run("vbatched_gemm_256", filter) {
        let cell = run_guarded(|| {
            let batch = 256usize;
            let mut a_vecs = Vec::with_capacity(batch);
            let mut b_vecs = Vec::with_capacity(batch);
            let mut dims = Vec::with_capacity(batch);
            for i in 0..batch {
                let n = 8 + (i % 4) * 8;
                dims.push((n, n));
                a_vecs.push(make_nonsym_dense::<F>(n, n, 60 + i as u64));
                b_vecs.push(make_nonsym_dense::<F>(n, n, 360 + i as u64));
            }
            let a_blocks: Vec<(usize, usize, &[F])> = dims
                .iter()
                .zip(a_vecs.iter())
                .map(|(&(m, n), v)| (m, n, v.as_slice()))
                .collect();
            let b_blocks: Vec<(usize, usize, &[F])> = dims
                .iter()
                .zip(b_vecs.iter())
                .map(|(&(m, n), v)| (m, n, v.as_slice()))
                .collect();
            let a = VariableBatchedMatrix::from_host_blocks(client, &a_blocks).unwrap();
            let b = VariableBatchedMatrix::from_host_blocks(client, &b_blocks).unwrap();
            let mut c = VariableBatchedMatrix::<F>::zeros(client, &dims);
            let one = F::from_f64_lossy(1.0);
            let zero = F::from_f64_lossy(0.0);
            let ms = time_median_ms(client, 2, 5, || {
                gemm_vbatched(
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
        record_and_print(results, "vbatched_gemm_256", prec, cell);
        cleanup_pool(client);
    }

    // 23. Mixed-precision IR dense Cholesky (f32 factor -> f64 accuracy, 1024^2)
    if should_run("mixed_ir_dense_cholesky_1024", filter) {
        let cell = if !F::IS_F64 {
            CellResult::Unsupported {
                reason: "Mixed-precision f32->f64 iterative refinement targets f64 precision only"
                    .to_string(),
            }
        } else {
            run_guarded(|| {
                let n = 1024usize;
                let a =
                    DenseMatrix::from_col_major(client, n, n, &make_spd_dense::<f64>(n)).unwrap();
                let b = DeviceVec::from_slice(client, &make_nonsym_dense::<f64>(n, 1, 71));
                let mut x = DeviceVec::<f64>::zeros(client, n);
                let cfg = RefinementConfig::default();
                let ms = time_median_ms(client, 1, 3, || {
                    let _ =
                        mixed_precision_dense_cholesky_solve(client, &a, &b, &mut x, &cfg).unwrap();
                });
                CellResult::Ok {
                    time_ms: ms,
                    gflops: None,
                    gb_s: None,
                    iterations: None,
                }
            })
        };
        record_and_print(results, "mixed_ir_dense_cholesky_1024", prec, cell);
        cleanup_pool(client);
    }

    // 24. Mixed-precision IR dense LU (f32 factor -> f64 accuracy, 1024^2)
    if should_run("mixed_ir_dense_lu_1024", filter) {
        let cell = if !F::IS_F64 {
            CellResult::Unsupported {
                reason: "Mixed-precision f32->f64 iterative refinement targets f64 precision only"
                    .to_string(),
            }
        } else {
            run_guarded(|| {
                let n = 1024usize;
                let a =
                    DenseMatrix::from_col_major(client, n, n, &make_diag_dom_dense::<f64>(n, 72))
                        .unwrap();
                let b = DeviceVec::from_slice(client, &make_nonsym_dense::<f64>(n, 1, 73));
                let mut x = DeviceVec::<f64>::zeros(client, n);
                let cfg = RefinementConfig::default();
                let ms = time_median_ms(client, 1, 3, || {
                    let _ = mixed_precision_dense_lu_solve(client, &a, &b, &mut x, &cfg).unwrap();
                });
                CellResult::Ok {
                    time_ms: ms,
                    gflops: None,
                    gb_s: None,
                    iterations: None,
                }
            })
        };
        record_and_print(results, "mixed_ir_dense_lu_1024", prec, cell);
        cleanup_pool(client);
    }

    // 25. Low-precision / Tensor Core f16 GEMM (2048^3)
    if should_run("tc_gemm_f16_2048", filter) {
        let cell = if F::IS_F64 {
            CellResult::Unsupported {
                reason: "f16 Tensor Core / Cooperative Matrix GEMM is benchmarked in the f32 precision slot".to_string(),
            }
        } else {
            run_guarded(|| {
                let n = 2048usize;
                let a_h: Vec<f16> = make_nonsym_dense::<f32>(n, n, 81)
                    .into_iter()
                    .map(f16::from_f32)
                    .collect();
                let b_h: Vec<f16> = make_nonsym_dense::<f32>(n, n, 82)
                    .into_iter()
                    .map(f16::from_f32)
                    .collect();
                let a = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
                let b = DenseMatrix::from_col_major(client, n, n, &b_h).unwrap();
                let mut c = DenseMatrix::<f32>::zeros(client, n, n);
                let ms = time_median_ms(client, 2, 5, || {
                    gemm_f16(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        1.0,
                        &a,
                        &b,
                        0.0,
                        &mut c,
                    )
                    .unwrap();
                });
                let flops = 2.0 * (n as f64).powi(3);
                let gflops = (flops / 1e9) / (ms * 1e-3);
                CellResult::Ok {
                    time_ms: ms,
                    gflops: Some(gflops),
                    gb_s: None,
                    iterations: None,
                }
            })
        };
        record_and_print(results, "tc_gemm_f16_2048", prec, cell);
        cleanup_pool(client);
    }

    // 26. Low-precision / Tensor Core bf16->bf16 GEMM (2048^3)
    if should_run("tc_gemm_bf16_2048", filter) {
        let cell = if F::IS_F64 {
            CellResult::Unsupported {
                reason: "bf16 Tensor Core / Cooperative Matrix GEMM is benchmarked in the f32 precision slot".to_string(),
            }
        } else {
            run_guarded(|| {
                let n = 2048usize;
                let a_h: Vec<bf16> = make_nonsym_dense::<f32>(n, n, 83)
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                let b_h: Vec<bf16> = make_nonsym_dense::<f32>(n, n, 84)
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                let a = DenseMatrix::from_col_major(client, n, n, &a_h).unwrap();
                let b = DenseMatrix::from_col_major(client, n, n, &b_h).unwrap();
                let mut c = DenseMatrix::<bf16>::zeros(client, n, n);
                let ms = time_median_ms(client, 2, 5, || {
                    gemm_bf16_out_bf16(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        1.0,
                        &a,
                        &b,
                        0.0,
                        &mut c,
                    )
                    .unwrap();
                });
                let flops = 2.0 * (n as f64).powi(3);
                let gflops = (flops / 1e9) / (ms * 1e-3);
                CellResult::Ok {
                    time_ms: ms,
                    gflops: Some(gflops),
                    gb_s: None,
                    iterations: None,
                }
            })
        };
        record_and_print(results, "tc_gemm_bf16_2048", prec, cell);
        cleanup_pool(client);
    }

    // 27. Low-precision f16 Sparse SpMM + SDDMM (2D 64^2 x 64)
    if should_run("tc_spmm_sddmm_f16_2048", filter) {
        let cell = if F::IS_F64 {
            CellResult::Unsupported {
                reason: "f16 Sparse SpMM/SDDMM is benchmarked in the f32 precision slot"
                    .to_string(),
            }
        } else {
            run_guarded(|| {
                let (n, rp, ci, vals32) = build_poisson_2d::<f32>(64, 0.01);
                let vals16: Vec<f16> = vals32.into_iter().map(f16::from_f32).collect();
                let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals16).unwrap();
                let k = 64usize;
                let b_h: Vec<f16> = make_nonsym_dense::<f32>(n, k, 85)
                    .into_iter()
                    .map(f16::from_f32)
                    .collect();
                let b = DenseMatrix::from_col_major(client, n, k, &b_h).unwrap();
                let d_h: Vec<f16> = make_nonsym_dense::<f32>(k, n, 86)
                    .into_iter()
                    .map(f16::from_f32)
                    .collect();
                let d = DenseMatrix::from_col_major(client, k, n, &d_h).unwrap();
                let mut c_spmm = DenseMatrix::<f32>::zeros(client, n, k);
                let mut c_sddmm =
                    CsrMatrix::from_host(client, n, n, &rp, &ci, &vec![0.0_f32; ci.len()]).unwrap();
                let ms = time_median_ms(client, 2, 5, || {
                    csr_spmm_f16(client, Transpose::NoTrans, 1.0, &a, &b, 0.0, &mut c_spmm)
                        .unwrap();
                    csr_sddmm_f16(
                        client,
                        Transpose::NoTrans,
                        Transpose::NoTrans,
                        1.0,
                        &b,
                        &d,
                        0.0,
                        &mut c_sddmm,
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
        record_and_print(results, "tc_spmm_sddmm_f16_2048", prec, cell);
        cleanup_pool(client);
    }
}
