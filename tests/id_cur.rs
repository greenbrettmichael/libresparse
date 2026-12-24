//! Multi-backend integration tests for GPU Interpolative Decomposition (`interpolative_decomp`)
//! and two-sided CUR Decomposition (`cur_decomp`) across CUDA, Vulkan (`wgpu-spirv`), and
//! WebGPU (`wgpu`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

use std::collections::HashSet;

use common::TestFloat;
use cubecl::prelude::*;
use libresparse::{
    CurConfig, CurCoreMethod, DenseMatrix, DeviceVec, IdConfig, IdSide, LibreSparseError,
    Transpose, cur_decomp, gemv, interpolative_decomp,
};

fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * bits - 1.0
}

/// Build an `m x k` column-major matrix with orthonormal columns via 2-pass MGS.
fn make_orthonormal_cols(m: usize, k: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut q = vec![0.0f64; m * k];
    for col in 0..k {
        for row in 0..m {
            q[row + col * m] = lcg_next(&mut state);
        }
        for _ in 0..2 {
            for prev in 0..col {
                let mut dot = 0.0;
                for row in 0..m {
                    dot += q[row + prev * m] * q[row + col * m];
                }
                for row in 0..m {
                    q[row + col * m] -= dot * q[row + prev * m];
                }
            }
            let mut nrm = 0.0;
            for row in 0..m {
                nrm += q[row + col * m] * q[row + col * m];
            }
            let inv = 1.0 / nrm.sqrt();
            for row in 0..m {
                q[row + col * m] *= inv;
            }
        }
    }
    q
}

/// Build an `m x n` column-major matrix `A = U * diag(sigmas) * V^T` with prescribed singular values.
fn make_svd_matrix_host(m: usize, n: usize, sigmas: &[f64], seed: u64) -> Vec<f64> {
    let r = sigmas.len();
    let u = make_orthonormal_cols(m, r, seed);
    let v = make_orthonormal_cols(n, r, seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
    let mut a = vec![0.0f64; m * n];
    for col in 0..n {
        for row in 0..m {
            let mut acc = 0.0;
            for (p, &s) in sigmas.iter().enumerate() {
                acc += s * u[row + p * m] * v[col + p * n];
            }
            a[row + col * m] = acc;
        }
    }
    a
}

/// Build a strictly non-negative exact rank-`r` matrix `A = P * Q^T` (`m x n`).
fn make_nonneg_low_rank_host(m: usize, n: usize, r: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut p = vec![0.0f64; m * r];
    let mut q = vec![0.0f64; n * r];
    for v in &mut p {
        *v = 0.5 * (lcg_next(&mut state) + 1.0) + 0.05;
    }
    for v in &mut q {
        *v = 0.5 * (lcg_next(&mut state) + 1.0) + 0.05;
    }
    let mut a = vec![0.0f64; m * n];
    for col in 0..n {
        for row in 0..m {
            let mut acc = 0.0;
            for k in 0..r {
                acc += p[row + k * m] * q[col + k * n];
            }
            a[row + col * m] = acc;
        }
    }
    a
}

fn frob_rel_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut diff_sq = 0.0;
    let mut ref_sq = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(y.is_finite(), "non-finite value in approximation: {y}");
        let d = x - y;
        diff_sq += d * d;
        ref_sq += x * x;
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

fn to_f64_vec<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    mat: &DenseMatrix<R, F>,
) -> Vec<f64> {
    mat.to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect()
}

fn vec_to_f64<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    v: &DeviceVec<R, F>,
) -> Vec<f64> {
    v.to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect()
}

fn verify_distinct_indices(indices: &[usize], bound: usize) {
    let mut seen = HashSet::with_capacity(indices.len());
    for &idx in indices {
        assert!(idx < bound, "index {idx} out of bounds (< {bound})");
        assert!(seen.insert(idx), "duplicate skeleton index {idx}");
    }
}

/// Exact low-rank matrices (tall, wide, square): Column ID & Row ID, Direct & Randomized (q=0, q=2).
fn check_id_exact_low_rank_column_and_row<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let shapes = [(48usize, 32usize, 6usize), (30, 52, 5), (36, 36, 7)];
    let exact_tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    for &(m, n, r) in &shapes {
        let sigmas: Vec<f64> = (0..r).map(|i| 10.0 - (i as f64)).collect();
        let a_host = make_svd_matrix_host(m, n, &sigmas, 0x1000 + (m * 31 + n) as u64);
        let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
        let a_dev = DenseMatrix::from_col_major(client, m, n, &a_f).unwrap();

        let configs = [
            IdConfig::direct(r).with_side(IdSide::Column),
            IdConfig::direct(r).with_side(IdSide::Row),
            IdConfig::new(r)
                .with_side(IdSide::Column)
                .with_oversampling(6)
                .with_power_iters(0),
            IdConfig::new(r)
                .with_side(IdSide::Column)
                .with_oversampling(6)
                .with_power_iters(2),
            IdConfig::new(r)
                .with_side(IdSide::Row)
                .with_oversampling(6)
                .with_power_iters(0),
            IdConfig::new(r)
                .with_side(IdSide::Row)
                .with_oversampling(6)
                .with_power_iters(2),
        ];

        for cfg in configs {
            let id = interpolative_decomp(client, &a_dev, &cfg).unwrap();
            assert_eq!(id.nrows(), m);
            assert_eq!(id.ncols(), n);
            assert_eq!(id.rank(), r);
            assert_eq!(id.numerical_rank, r);

            let skel_host = to_f64_vec(client, &id.skeleton);
            let interp_host = to_f64_vec(client, &id.interp);

            match cfg.side {
                IdSide::Column => {
                    verify_distinct_indices(&id.indices, n);
                    assert_eq!(id.skeleton.nrows(), m);
                    assert_eq!(id.skeleton.ncols(), r);
                    assert_eq!(id.interp.nrows(), r);
                    assert_eq!(id.interp.ncols(), n);

                    // Verify C == A[:, J] identically.
                    for (j_pos, &col_idx) in id.indices.iter().enumerate() {
                        for row in 0..m {
                            let c_val = skel_host[row + j_pos * m];
                            let a_val = a_f[row + col_idx * m].to_f64_val();
                            assert_eq!(
                                c_val, a_val,
                                "skeleton column mismatch at ({row}, {j_pos})"
                            );
                        }
                    }

                    // Verify Z[:, J] == I_r identically.
                    for (j_pos, &col_idx) in id.indices.iter().enumerate() {
                        for row in 0..r {
                            let z_val = interp_host[row + col_idx * r];
                            let expected = if row == j_pos { 1.0 } else { 0.0 };
                            assert!(
                                (z_val - expected).abs() == 0.0,
                                "Z[:, J] != I at ({row}, {j_pos}): got {z_val}"
                            );
                        }
                    }
                }
                IdSide::Row => {
                    verify_distinct_indices(&id.indices, m);
                    assert_eq!(id.skeleton.nrows(), r);
                    assert_eq!(id.skeleton.ncols(), n);
                    assert_eq!(id.interp.nrows(), m);
                    assert_eq!(id.interp.ncols(), r);

                    // Verify R == A[I, :] identically.
                    for (i_pos, &row_idx) in id.indices.iter().enumerate() {
                        for col in 0..n {
                            let r_val = skel_host[i_pos + col * r];
                            let a_val = a_f[row_idx + col * m].to_f64_val();
                            assert_eq!(r_val, a_val, "skeleton row mismatch at ({i_pos}, {col})");
                        }
                    }

                    // Verify X[I, :] == I_r identically.
                    for (i_pos, &row_idx) in id.indices.iter().enumerate() {
                        for col in 0..r {
                            let x_val = interp_host[row_idx + col * m];
                            let expected = if col == i_pos { 1.0 } else { 0.0 };
                            assert!(
                                (x_val - expected).abs() == 0.0,
                                "X[I, :] != I at ({i_pos}, {col}): got {x_val}"
                            );
                        }
                    }
                }
            }

            // Reconstruction matches A to machine precision.
            let rec = id.reconstruct(client).unwrap();
            let rec_host = to_f64_vec(client, &rec);
            let err = frob_rel_err(&a_host, &rec_host);
            assert!(
                err < exact_tol,
                "ID ({:?}, {:?}, q={}) on {m}x{n} rank {r} rel_err={err:.3e} >= {exact_tol:.3e}",
                cfg.side,
                cfg.method,
                cfg.power_iters
            );

            // Fast apply & apply_transpose match dense gemv.
            let x_vals: Vec<F> = (0..n)
                .map(|i| F::from_f64(((i as f64) * 0.37).sin()))
                .collect();
            let x_dev = DeviceVec::from_slice(client, &x_vals);
            let mut y_ref = DeviceVec::<R, F>::zeros(client, m);
            let mut y_id = DeviceVec::<R, F>::zeros(client, m);
            gemv(
                client,
                Transpose::NoTrans,
                F::new(1.0),
                &a_dev,
                &x_dev,
                F::new(0.0),
                &mut y_ref,
            )
            .unwrap();
            id.apply(client, &x_dev, &mut y_id).unwrap();
            let err_mv = frob_rel_err(&vec_to_f64(client, &y_ref), &vec_to_f64(client, &y_id));
            assert!(err_mv < exact_tol, "ID apply rel_err={err_mv:.3e}");

            let w_vals: Vec<F> = (0..m)
                .map(|i| F::from_f64(((i as f64) * 0.53).cos()))
                .collect();
            let w_dev = DeviceVec::from_slice(client, &w_vals);
            let mut z_ref = DeviceVec::<R, F>::zeros(client, n);
            let mut z_id = DeviceVec::<R, F>::zeros(client, n);
            gemv(
                client,
                Transpose::Trans,
                F::new(1.0),
                &a_dev,
                &w_dev,
                F::new(0.0),
                &mut z_ref,
            )
            .unwrap();
            id.apply_transpose(client, &w_dev, &mut z_id).unwrap();
            let err_tmv = frob_rel_err(&vec_to_f64(client, &z_ref), &vec_to_f64(client, &z_id));
            assert!(
                err_tmv < exact_tol,
                "ID apply_transpose rel_err={err_tmv:.3e}"
            );
        }
    }
}

/// Decaying spectrum matrix: fixed-rank ID approximation quality vs SVD tail & adaptive `tol`.
fn check_id_decaying_spectrum_and_adaptive_tol<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
) {
    let m = 160usize;
    let n = 120usize;
    let min_dim = m.min(n);
    // Exponentially decaying singular values: sigma_i = 0.55^i.
    let sigmas: Vec<f64> = (0..min_dim).map(|i| 0.55_f64.powi(i as i32)).collect();
    let a_host = make_svd_matrix_host(m, n, &sigmas, 0x2026);
    let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, m, n, &a_f).unwrap();

    let k = 12usize;
    let total_sq: f64 = sigmas.iter().map(|s| s * s).sum();
    let tail_sq: f64 = sigmas[k..].iter().map(|s| s * s).sum();
    let opt_rel = (tail_sq / total_sq).sqrt();

    // Direct Column ID
    let id_dir = interpolative_decomp(client, &a_dev, &IdConfig::direct(k)).unwrap();
    let err_dir = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &id_dir.reconstruct(client).unwrap()),
    );
    assert!(
        err_dir < 15.0 * opt_rel + 1e-5,
        "Direct ID err={err_dir:.3e}, opt_svd={opt_rel:.3e}"
    );

    // Randomized Column ID with power_iters = 2
    let id_rand = interpolative_decomp(
        client,
        &a_dev,
        &IdConfig::new(k).with_oversampling(10).with_power_iters(2),
    )
    .unwrap();
    let err_rand = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &id_rand.reconstruct(client).unwrap()),
    );
    assert!(
        err_rand < 15.0 * opt_rel + 1e-5,
        "Randomized ID err={err_rand:.3e}, opt_svd={opt_rel:.3e}"
    );

    // Randomized Row ID with power_iters = 2
    let id_row = interpolative_decomp(
        client,
        &a_dev,
        &IdConfig::new(k)
            .with_side(IdSide::Row)
            .with_oversampling(10)
            .with_power_iters(2),
    )
    .unwrap();
    let err_row = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &id_row.reconstruct(client).unwrap()),
    );
    assert!(
        err_row < 15.0 * opt_rel + 1e-5,
        "Randomized Row ID err={err_row:.3e}, opt_svd={opt_rel:.3e}"
    );

    // Adaptive tolerance rank selection: 0.55^16 ~ 7.0e-5, 0.55^25 ~ 3.2e-7.
    let tol = if F::is_f64() { 1e-5 } else { 1e-3 };
    let id_adapt =
        interpolative_decomp(client, &a_dev, &IdConfig::direct(40).with_tol(Some(tol))).unwrap();
    assert!(
        id_adapt.rank() < 40 && id_adapt.rank() >= 5,
        "expected adaptive rank strictly below max_rank=40, got {}",
        id_adapt.rank()
    );
    let err_adapt = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &id_adapt.reconstruct(client).unwrap()),
    );
    assert!(
        err_adapt < 20.0 * tol,
        "Adaptive ID rank={} err={err_adapt:.3e} too large for tol={tol:.3e}",
        id_adapt.rank()
    );
}

/// CUR on exact low-rank non-negative matrix: both LeastSquares & Intersection cores,
/// both Direct & Randomized, verifying exact skeleton preservation and non-negativity.
fn check_cur_exact_low_rank_and_nonneg_structure<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
) {
    let m = 64usize;
    let n = 48usize;
    let r = 8usize;
    let a_host = make_nonneg_low_rank_host(m, n, r, 0x3333);
    let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, m, n, &a_f).unwrap();
    let exact_tol = if F::is_f64() { 1e-10 } else { 1e-3 };

    let configs = [
        CurConfig::direct(r).with_core_method(CurCoreMethod::LeastSquares),
        CurConfig::direct(r).with_core_method(CurCoreMethod::Intersection),
        CurConfig::new(r)
            .with_core_method(CurCoreMethod::LeastSquares)
            .with_oversampling(6)
            .with_power_iters(1),
        CurConfig::new(r)
            .with_core_method(CurCoreMethod::Intersection)
            .with_oversampling(6)
            .with_power_iters(0),
    ];

    for cfg in configs {
        let cur = cur_decomp(client, &a_dev, &cfg).unwrap();
        assert_eq!(cur.nrows(), m);
        assert_eq!(cur.ncols(), n);
        assert_eq!(cur.col_rank(), r);
        assert_eq!(cur.row_rank(), r);
        verify_distinct_indices(&cur.col_indices, n);
        verify_distinct_indices(&cur.row_indices, m);

        // Verify C == A[:, J] and R == A[I, :] identically (and strictly non-negative).
        let c_host = to_f64_vec(client, &cur.c);
        let r_host = to_f64_vec(client, &cur.r);
        for (jp, &j) in cur.col_indices.iter().enumerate() {
            for row in 0..m {
                let cv = c_host[row + jp * m];
                assert!(cv > 0.0, "C did not preserve non-negativity: {cv}");
                assert_eq!(cv, a_f[row + j * m].to_f64_val());
            }
        }
        for (ip, &i) in cur.row_indices.iter().enumerate() {
            for col in 0..n {
                let rv = r_host[ip + col * r];
                assert!(rv > 0.0, "R did not preserve non-negativity: {rv}");
                assert_eq!(rv, a_f[i + col * m].to_f64_val());
            }
        }

        let rec = cur.reconstruct(client).unwrap();
        let err = frob_rel_err(&a_host, &to_f64_vec(client, &rec));
        assert!(
            err < exact_tol,
            "CUR ({:?}, {:?}) rel_err={err:.3e} >= {exact_tol:.3e}",
            cfg.method,
            cfg.core_method
        );

        // Verify CUR apply & apply_transpose.
        let x_vals: Vec<F> = (0..n)
            .map(|i| F::from_f64(((i as f64) * 0.29).cos()))
            .collect();
        let x_dev = DeviceVec::from_slice(client, &x_vals);
        let mut y_ref = DeviceVec::<R, F>::zeros(client, m);
        let mut y_cur = DeviceVec::<R, F>::zeros(client, m);
        gemv(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &a_dev,
            &x_dev,
            F::new(0.0),
            &mut y_ref,
        )
        .unwrap();
        cur.apply(client, &x_dev, &mut y_cur).unwrap();
        let err_mv = frob_rel_err(&vec_to_f64(client, &y_ref), &vec_to_f64(client, &y_cur));
        assert!(err_mv < exact_tol, "CUR apply rel_err={err_mv:.3e}");

        let w_vals: Vec<F> = (0..m)
            .map(|i| F::from_f64(((i as f64) * 0.41).sin()))
            .collect();
        let w_dev = DeviceVec::from_slice(client, &w_vals);
        let mut z_ref = DeviceVec::<R, F>::zeros(client, n);
        let mut z_cur = DeviceVec::<R, F>::zeros(client, n);
        gemv(
            client,
            Transpose::Trans,
            F::new(1.0),
            &a_dev,
            &w_dev,
            F::new(0.0),
            &mut z_ref,
        )
        .unwrap();
        cur.apply_transpose(client, &w_dev, &mut z_cur).unwrap();
        let err_tmv = frob_rel_err(&vec_to_f64(client, &z_ref), &vec_to_f64(client, &z_cur));
        assert!(
            err_tmv < exact_tol,
            "CUR apply_transpose rel_err={err_tmv:.3e}"
        );
    }
}

/// Decaying spectrum CUR: LeastSquares core <= Intersection core error, plus rectangular
/// (oversampled rows `row_rank > col_rank` and undersampled rows `row_rank < col_rank`) & `tol`.
fn check_cur_full_rank_decaying_and_asymmetric_ranks<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
) {
    let m = 140usize;
    let n = 100usize;
    let sigmas: Vec<f64> = (0..n).map(|i| 0.6_f64.powi(i as i32)).collect();
    let a_host = make_svd_matrix_host(m, n, &sigmas, 0x4444);
    let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_dev = DenseMatrix::from_col_major(client, m, n, &a_f).unwrap();

    let k = 12usize;
    let total_sq: f64 = sigmas.iter().map(|s| s * s).sum();
    let tail_sq: f64 = sigmas[k..].iter().map(|s| s * s).sum();
    let opt_rel = (tail_sq / total_sq).sqrt();

    let cur_ls = cur_decomp(
        client,
        &a_dev,
        &CurConfig::direct(k).with_core_method(CurCoreMethod::LeastSquares),
    )
    .unwrap();
    let cur_ix = cur_decomp(
        client,
        &a_dev,
        &CurConfig::direct(k).with_core_method(CurCoreMethod::Intersection),
    )
    .unwrap();
    // Same deterministic direct pivots!
    assert_eq!(cur_ls.col_indices, cur_ix.col_indices);
    assert_eq!(cur_ls.row_indices, cur_ix.row_indices);

    let err_ls = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &cur_ls.reconstruct(client).unwrap()),
    );
    let err_ix = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &cur_ix.reconstruct(client).unwrap()),
    );
    assert!(
        err_ls <= err_ix + 1e-5,
        "LeastSquares core ({err_ls:.3e}) should be <= Intersection core ({err_ix:.3e})"
    );
    assert!(
        err_ls < 20.0 * opt_rel + 1e-5,
        "CUR LeastSquares err={err_ls:.3e}, opt_svd={opt_rel:.3e}"
    );

    // Oversampled rows: col_rank = 10, row_rank = 16 (uses Row-ID on A).
    let cur_over = cur_decomp(
        client,
        &a_dev,
        &CurConfig::new(10)
            .with_row_rank(16)
            .with_oversampling(8)
            .with_power_iters(2),
    )
    .unwrap();
    assert_eq!(cur_over.col_rank(), 10);
    assert_eq!(cur_over.row_rank(), 16);
    assert_eq!(cur_over.u.nrows(), 10);
    assert_eq!(cur_over.u.ncols(), 16);
    let err_over = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &cur_over.reconstruct(client).unwrap()),
    );
    let tail10_rel = (sigmas[10..].iter().map(|s| s * s).sum::<f64>() / total_sq).sqrt();
    assert!(
        err_over < 20.0 * tail10_rel + 1e-5,
        "Oversampled-row CUR err={err_over:.3e}, opt10={tail10_rel:.3e}"
    );

    // Undersampled rows: col_rank = 14, row_rank = 10 (pivots on C^T).
    let cur_under = cur_decomp(
        client,
        &a_dev,
        &CurConfig::direct(14)
            .with_row_rank(10)
            .with_core_method(CurCoreMethod::Intersection),
    )
    .unwrap();
    assert_eq!(cur_under.col_rank(), 14);
    assert_eq!(cur_under.row_rank(), 10);
    let err_under = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &cur_under.reconstruct(client).unwrap()),
    );
    assert!(
        err_under < 50.0 * tail10_rel + 1e-4,
        "Undersampled-row Intersection CUR err={err_under:.3e}"
    );

    // Adaptive tolerance CUR.
    let tol = if F::is_f64() { 1e-5 } else { 1e-3 };
    let cur_adapt = cur_decomp(client, &a_dev, &CurConfig::direct(40).with_tol(Some(tol))).unwrap();
    assert!(cur_adapt.col_rank() < 40 && cur_adapt.row_rank() < 40);
    let err_adapt = frob_rel_err(
        &a_host,
        &to_f64_vec(client, &cur_adapt.reconstruct(client).unwrap()),
    );
    assert!(
        err_adapt < 30.0 * tol,
        "Adaptive CUR ({}x{}) err={err_adapt:.3e}",
        cur_adapt.col_rank(),
        cur_adapt.row_rank()
    );
}

/// Edge cases: rank-deficient over-requested rank, zero matrix, full rank, and validation errors.
fn check_id_cur_edge_cases_and_validation<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let exact_tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    // 1. Rank-deficient matrix (true rank 4, requested fixed rank 7).
    let m = 28usize;
    let n = 22usize;
    let a_rd_host = make_svd_matrix_host(m, n, &[5.0, 3.0, 2.0, 1.0], 0x5555);
    let a_rd_f: Vec<F> = a_rd_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_rd = DenseMatrix::from_col_major(client, m, n, &a_rd_f).unwrap();

    let id_rd = interpolative_decomp(client, &a_rd, &IdConfig::direct(7)).unwrap();
    assert_eq!(id_rd.rank(), 7);
    assert_eq!(id_rd.numerical_rank, 4);
    let err_rd = frob_rel_err(
        &a_rd_host,
        &to_f64_vec(client, &id_rd.reconstruct(client).unwrap()),
    );
    assert!(err_rd < exact_tol, "Rank-deficient ID rel_err={err_rd:.3e}");

    for cm in [CurCoreMethod::LeastSquares, CurCoreMethod::Intersection] {
        let cur_rd = cur_decomp(client, &a_rd, &CurConfig::direct(7).with_core_method(cm)).unwrap();
        let err_cur_rd = frob_rel_err(
            &a_rd_host,
            &to_f64_vec(client, &cur_rd.reconstruct(client).unwrap()),
        );
        assert!(
            err_cur_rd < exact_tol,
            "Rank-deficient CUR ({cm:?}) rel_err={err_cur_rd:.3e}"
        );
    }

    // 2. Identically zero matrix.
    let a_zero = DenseMatrix::<R, F>::zeros(client, 16, 12);
    let zeros_host = vec![0.0f64; 16 * 12];
    let id_z = interpolative_decomp(client, &a_zero, &IdConfig::direct(4)).unwrap();
    assert_eq!(id_z.numerical_rank, 0);
    assert_eq!(
        frob_rel_err(
            &zeros_host,
            &to_f64_vec(client, &id_z.reconstruct(client).unwrap())
        ),
        0.0
    );
    for cm in [CurCoreMethod::LeastSquares, CurCoreMethod::Intersection] {
        let cur_z =
            cur_decomp(client, &a_zero, &CurConfig::direct(4).with_core_method(cm)).unwrap();
        assert_eq!(
            frob_rel_err(
                &zeros_host,
                &to_f64_vec(client, &cur_z.reconstruct(client).unwrap())
            ),
            0.0
        );
    }

    // 3. Full rank (k == min(m, n)) on square & rectangular matrices.
    let m_sq = 14usize;
    let sig_sq: Vec<f64> = (1..=m_sq).rev().map(|i| i as f64).collect();
    let a_sq_host = make_svd_matrix_host(m_sq, m_sq, &sig_sq, 0x6666);
    let a_sq_f: Vec<F> = a_sq_host.iter().map(|&v| F::from_f64(v)).collect();
    let a_sq = DenseMatrix::from_col_major(client, m_sq, m_sq, &a_sq_f).unwrap();
    for side in [IdSide::Column, IdSide::Row] {
        let id_full =
            interpolative_decomp(client, &a_sq, &IdConfig::direct(m_sq).with_side(side)).unwrap();
        assert_eq!(id_full.rank(), m_sq);
        let err = frob_rel_err(
            &a_sq_host,
            &to_f64_vec(client, &id_full.reconstruct(client).unwrap()),
        );
        assert!(err < exact_tol, "Full-rank {side:?} ID rel_err={err:.3e}");
    }
    let cur_full = cur_decomp(client, &a_sq, &CurConfig::direct(m_sq)).unwrap();
    let err_cf = frob_rel_err(
        &a_sq_host,
        &to_f64_vec(client, &cur_full.reconstruct(client).unwrap()),
    );
    assert!(err_cf < exact_tol, "Full-rank CUR rel_err={err_cf:.3e}");

    // 4. Validation errors.
    assert!(matches!(
        interpolative_decomp(client, &a_sq, &IdConfig::new(0)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        interpolative_decomp(client, &a_sq, &IdConfig::new(m_sq + 1)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        interpolative_decomp(client, &a_sq, &IdConfig::new(4).with_tol(Some(-1e-3))),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        cur_decomp(client, &a_sq, &CurConfig::new(0)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        cur_decomp(client, &a_sq, &CurConfig::new(4).with_row_rank(m_sq + 1)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        cur_decomp(client, &a_sq, &CurConfig::new(4).with_rcond(Some(-0.1))),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    let bad_x = DeviceVec::<R, F>::zeros(client, m_sq + 1);
    let mut good_y = DeviceVec::<R, F>::zeros(client, m_sq);
    assert!(matches!(
        cur_full.apply(client, &bad_x, &mut good_y),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));
}

backend_tests!(
    test_id_exact_low_rank_column_and_row => check_id_exact_low_rank_column_and_row,
    test_id_decaying_spectrum_and_adaptive_tol => check_id_decaying_spectrum_and_adaptive_tol,
    test_cur_exact_low_rank_and_nonneg_structure => check_cur_exact_low_rank_and_nonneg_structure,
    test_cur_full_rank_decaying_and_asymmetric_ranks => check_cur_full_rank_decaying_and_asymmetric_ranks,
    test_id_cur_edge_cases_and_validation => check_id_cur_edge_cases_and_validation,
);
