//! Multi-backend integration tests for GPU tensor decompositions:
//! `DenseTensor` (`unfold`, `fold`, `ttm`, `ttm_chain`), Tucker (`hosvd`, `hosvd_with_config`,
//! `tucker_hooi`), CP-ALS (`mttkrp`, `cp_als`), and Tensor-Train (`tt_svd`, `tt_round`, `TtTensor`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

mod common;

use common::TestFloat;
use cubecl::prelude::*;
use libresparse::{
    CpConfig, CpInit, DenseMatrix, DenseTensor, LibreSparseError, Transpose, TtConfig, TtTensor,
    TuckerConfig, cp_als, hosvd, hosvd_with_config, mttkrp, tt_round, tt_svd, tucker_hooi,
};

/// Simple deterministic PRNG in `[-1, 1]`.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (self.0 >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    }
}

fn frob_rel_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        num += d * d;
        den += x * x;
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// Column-major strides for `shape`.
fn col_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for k in 1..shape.len() {
        s[k] = s[k - 1] * shape[k - 1];
    }
    s
}

/// Row-major strides for `shape`.
fn row_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        s[k] = s[k + 1] * shape[k + 1];
    }
    s
}

/// Decode column-major linear index `idx` into multi-index `coords`.
fn unravel_col(mut idx: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; shape.len()];
    for (k, &dim) in shape.iter().enumerate() {
        coords[k] = idx % dim;
        idx /= dim;
    }
    coords
}

fn ravel(coords: &[usize], strides: &[usize]) -> usize {
    coords
        .iter()
        .zip(strides.iter())
        .map(|(&c, &s)| c * s)
        .sum()
}

/// Host reference mode-`mode` unfolding (column-major matrix `I_mode x prod_{k != mode} I_k`).
fn unfold_host(data: &[f64], shape: &[usize], mode: usize) -> Vec<f64> {
    let i_n = shape[mode];
    let total: usize = shape.iter().product();
    let cols = total / i_n;
    let mut out = vec![0.0f64; total];
    let mut other_strides = vec![0usize; shape.len()];
    let mut s = 1usize;
    for (k, &d) in shape.iter().enumerate() {
        if k != mode {
            other_strides[k] = s;
            s *= d;
        }
    }
    for (idx, &val) in data.iter().enumerate() {
        let coords = unravel_col(idx, shape);
        let row = coords[mode];
        let mut col = 0usize;
        for k in 0..shape.len() {
            if k != mode {
                col += coords[k] * other_strides[k];
            }
        }
        out[row + col * i_n] = val;
    }
    debug_assert_eq!(out.len(), i_n * cols);
    out
}

/// Host reference mode-`mode` tensor-matrix product.
fn ttm_host(
    data: &[f64],
    shape: &[usize],
    mat: &[f64],
    m_rows: usize,
    m_cols: usize,
    mode: usize,
    trans: Transpose,
) -> (Vec<f64>, Vec<usize>) {
    let i_n = shape[mode];
    let out_dim = match trans {
        Transpose::NoTrans => {
            assert_eq!(m_cols, i_n);
            m_rows
        }
        Transpose::Trans => {
            assert_eq!(m_rows, i_n);
            m_cols
        }
    };
    let mut out_shape = shape.to_vec();
    out_shape[mode] = out_dim;
    let out_total: usize = out_shape.iter().product();
    let in_strides = col_strides(shape);
    let mut out = vec![0.0f64; out_total];
    for (out_idx, slot) in out.iter_mut().enumerate() {
        let mut coords = unravel_col(out_idx, &out_shape);
        let r = coords[mode];
        let mut acc = 0.0;
        for j in 0..i_n {
            coords[mode] = j;
            let in_idx = ravel(&coords, &in_strides);
            let m_val = match trans {
                Transpose::NoTrans => mat[r + j * m_rows],
                Transpose::Trans => mat[j + r * m_rows],
            };
            acc += m_val * data[in_idx];
        }
        *slot = acc;
    }
    (out, out_shape)
}

/// Generate a column-major `m x r` matrix with orthonormal columns using 2-pass MGS.
fn make_orthonormal_host(m: usize, r: usize, rng: &mut Lcg) -> Vec<f64> {
    assert!(r <= m);
    let mut u = vec![0.0f64; m * r];
    for c in 0..r {
        for row in 0..m {
            u[row + c * m] = rng.next_f64();
        }
        for _ in 0..2 {
            for prev in 0..c {
                let mut dot = 0.0;
                for row in 0..m {
                    dot += u[row + prev * m] * u[row + c * m];
                }
                for row in 0..m {
                    u[row + c * m] -= dot * u[row + prev * m];
                }
            }
            let mut nrm = 0.0;
            for row in 0..m {
                nrm += u[row + c * m] * u[row + c * m];
            }
            let inv = 1.0 / nrm.sqrt();
            for row in 0..m {
                u[row + c * m] *= inv;
            }
        }
    }
    u
}

/// Build an exact Tucker tensor `G x_0 U_0 x_1 U_1 ...` on the host.
fn make_tucker_tensor_host(shape: &[usize], ranks: &[usize], seed: u64) -> Vec<f64> {
    let mut rng = Lcg::new(seed);
    let core_len: usize = ranks.iter().product();
    let mut cur: Vec<f64> = (0..core_len).map(|_| rng.next_f64()).collect();
    let mut cur_shape = ranks.to_vec();
    for (mode, (&dim, &r)) in shape.iter().zip(ranks.iter()).enumerate() {
        let u = make_orthonormal_host(dim, r, &mut rng);
        let (next, next_shape) = ttm_host(&cur, &cur_shape, &u, dim, r, mode, Transpose::NoTrans);
        cur = next;
        cur_shape = next_shape;
    }
    assert_eq!(cur_shape, shape);
    cur
}

/// Build an exact rank-`rank` Kruskal (CP) tensor on the host.
fn make_cp_tensor_host(shape: &[usize], rank: usize, seed: u64) -> Vec<f64> {
    let mut rng = Lcg::new(seed);
    let weights: Vec<f64> = (0..rank).map(|r| 1.0 + 0.5 * (r as f64)).collect();
    let factors: Vec<Vec<f64>> = shape
        .iter()
        .map(|&dim| {
            let mut f = vec![0.0f64; dim * rank];
            for r in 0..rank {
                let mut nrm = 0.0;
                for i in 0..dim {
                    let v = rng.next_f64();
                    f[i + r * dim] = v;
                    nrm += v * v;
                }
                let inv = 1.0 / nrm.sqrt();
                for i in 0..dim {
                    f[i + r * dim] *= inv;
                }
            }
            f
        })
        .collect();

    let total: usize = shape.iter().product();
    let mut out = vec![0.0f64; total];
    for (idx, slot) in out.iter_mut().enumerate() {
        let coords = unravel_col(idx, shape);
        let mut acc = 0.0;
        for (r, &w) in weights.iter().enumerate() {
            let mut prod = w;
            for (k, &dim) in shape.iter().enumerate() {
                prod *= factors[k][coords[k] + r * dim];
            }
            acc += prod;
        }
        *slot = acc;
    }
    out
}

/// Build an exact Tensor-Train tensor on the host given `shape` and interior `bond_ranks` (`len == ndim + 1`).
fn make_tt_tensor_host(shape: &[usize], bond_ranks: &[usize], seed: u64) -> Vec<f64> {
    let ndim = shape.len();
    assert_eq!(bond_ranks.len(), ndim + 1);
    assert_eq!(bond_ranks[0], 1);
    assert_eq!(bond_ranks[ndim], 1);

    let mut rng = Lcg::new(seed);
    let cores: Vec<Vec<f64>> = (0..ndim)
        .map(|k| {
            let len = bond_ranks[k] * shape[k] * bond_ranks[k + 1];
            (0..len).map(|_| rng.next_f64()).collect()
        })
        .collect();

    let total: usize = shape.iter().product();
    let mut out = vec![0.0f64; total];
    for (idx, slot) in out.iter_mut().enumerate() {
        let coords = unravel_col(idx, shape);
        let mut vec = vec![1.0f64];
        for k in 0..ndim {
            let rl = bond_ranks[k];
            let ik = shape[k];
            let rr = bond_ranks[k + 1];
            let i_val = coords[k];
            let core = &cores[k];
            let mut next = vec![0.0f64; rr];
            for b in 0..rr {
                let mut s = 0.0;
                for a in 0..rl {
                    s += vec[a] * core[a + i_val * rl + b * (rl * ik)];
                }
                next[b] = s;
            }
            vec = next;
        }
        *slot = vec[0];
    }
    out
}

/// Check that a GPU column-major matrix `u` (`m x r`) satisfies `||U^T U - I||_F < tol`.
fn assert_orthonormal<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    u: &DenseMatrix<R, F>,
    tol: f64,
) {
    let m = u.nrows();
    let r = u.ncols();
    let data: Vec<f64> = u
        .to_col_major_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let mut err_sq = 0.0;
    for j in 0..r {
        for i in 0..r {
            let mut dot = 0.0;
            for row in 0..m {
                dot += data[row + i * m] * data[row + j * m];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            let d = dot - target;
            err_sq += d * d;
        }
    }
    let err = err_sq.sqrt();
    assert!(err < tol, "orthogonality error {err:.3e} >= {tol:.3e}");
}

// ---------------------------------------------------------------------------
// Test 1: DenseTensor layout (col-major & row-major), unfold/fold, norms
// ---------------------------------------------------------------------------
fn check_dense_tensor_unfold_fold_and_layout<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-12 } else { 1e-5 };
    let mut rng = Lcg::new(0x1111_2222);

    for shape in [vec![5usize, 7, 4], vec![3usize, 5, 4, 6]] {
        let total: usize = shape.iter().product();
        let host_col: Vec<f64> = (0..total).map(|_| rng.next_f64()).collect();
        let host_col_f: Vec<F> = host_col.iter().map(|&v| F::from_f64(v)).collect();

        // Build row-major equivalent of the exact same tensor.
        let r_strides = row_strides(&shape);
        let mut host_row_f = vec![F::from_f64(0.0); total];
        for (idx, &val) in host_col_f.iter().enumerate() {
            let coords = unravel_col(idx, &shape);
            host_row_f[ravel(&coords, &r_strides)] = val;
        }

        let t_col = DenseTensor::<R, F>::from_slice(client, &shape, &host_col_f).unwrap();
        let t_row = DenseTensor::<R, F>::from_row_major_slice(client, &shape, &host_row_f).unwrap();

        let back_col: Vec<f64> = t_col
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let from_row_as_col: Vec<f64> = t_row
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        assert!(frob_rel_err(&host_col, &back_col) < tol);
        assert!(frob_rel_err(&host_col, &from_row_as_col) < tol);

        let back_row: Vec<f64> = t_col
            .to_row_major_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let host_row_f64: Vec<f64> = host_row_f.iter().map(|&v| v.to_f64_val()).collect();
        assert!(frob_rel_err(&host_row_f64, &back_row) < tol);

        // Norm and relative error.
        let ref_norm = host_col.iter().map(|x| x * x).sum::<f64>().sqrt();
        let gpu_norm = t_col.frobenius_norm(client).unwrap();
        assert!((gpu_norm - ref_norm).abs() / ref_norm < tol);
        let self_err = t_col.relative_error(client, &t_row).unwrap();
        assert!(self_err < tol);

        // Unfold & fold round-trip on every mode.
        for mode in 0..shape.len() {
            let mat = t_col.unfold(client, mode).unwrap();
            let gpu_unf: Vec<f64> = mat
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            let ref_unf = unfold_host(&host_col, &shape, mode);
            assert!(
                frob_rel_err(&ref_unf, &gpu_unf) < tol,
                "unfold mismatch on shape={shape:?} mode={mode}"
            );

            let refolded = DenseTensor::fold(client, &mat, mode, &shape).unwrap();
            let refolded_vec: Vec<f64> = refolded
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            assert!(
                frob_rel_err(&host_col, &refolded_vec) < tol,
                "fold mismatch on shape={shape:?} mode={mode}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: Mode-n TTM (NoTrans & Trans, boundary & interior modes) and ttm_chain
// ---------------------------------------------------------------------------
fn check_ttm_and_ttm_chain<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 1e-4 };
    let mut rng = Lcg::new(0x3333_4444);

    for shape in [vec![6usize, 8, 5], vec![4usize, 5, 6, 3]] {
        let total: usize = shape.iter().product();
        let host_x: Vec<f64> = (0..total).map(|_| rng.next_f64()).collect();
        let x_f: Vec<F> = host_x.iter().map(|&v| F::from_f64(v)).collect();
        let x = DenseTensor::<R, F>::from_slice(client, &shape, &x_f).unwrap();

        // Single-mode TTM on every mode, both NoTrans and Trans.
        for mode in 0..shape.len() {
            let i_n = shape[mode];
            let new_dim = i_n + 2;

            // NoTrans: M is (new_dim x i_n)
            let m_nt: Vec<f64> = (0..new_dim * i_n).map(|_| rng.next_f64()).collect();
            let m_nt_f: Vec<F> = m_nt.iter().map(|&v| F::from_f64(v)).collect();
            let m_nt_dev = DenseMatrix::from_col_major(client, new_dim, i_n, &m_nt_f).unwrap();
            let y_nt = x.ttm(client, mode, &m_nt_dev, Transpose::NoTrans).unwrap();
            let (ref_nt, ref_shape) = ttm_host(
                &host_x,
                &shape,
                &m_nt,
                new_dim,
                i_n,
                mode,
                Transpose::NoTrans,
            );
            assert_eq!(y_nt.shape(), ref_shape.as_slice());
            let y_nt_host: Vec<f64> = y_nt
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            assert!(
                frob_rel_err(&ref_nt, &y_nt_host) < tol,
                "TTM NoTrans mismatch shape={shape:?} mode={mode}"
            );

            // Trans: M is (i_n x new_dim) -> M^T is (new_dim x i_n)
            let m_t: Vec<f64> = (0..i_n * new_dim).map(|_| rng.next_f64()).collect();
            let m_t_f: Vec<F> = m_t.iter().map(|&v| F::from_f64(v)).collect();
            let m_t_dev = DenseMatrix::from_col_major(client, i_n, new_dim, &m_t_f).unwrap();
            let y_t = x.ttm(client, mode, &m_t_dev, Transpose::Trans).unwrap();
            let (ref_t, ref_t_shape) =
                ttm_host(&host_x, &shape, &m_t, i_n, new_dim, mode, Transpose::Trans);
            assert_eq!(y_t.shape(), ref_t_shape.as_slice());
            let y_t_host: Vec<f64> = y_t
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            assert!(
                frob_rel_err(&ref_t, &y_t_host) < tol,
                "TTM Trans mismatch shape={shape:?} mode={mode}"
            );
        }

        // ttm_chain across all modes (comparing to sequential host ttm).
        let target_dims: Vec<usize> = shape.iter().map(|&d| (d / 2).max(2)).collect();
        let mut mats_dev = Vec::new();
        let mut ref_cur = host_x.clone();
        let mut ref_cur_shape = shape.clone();
        for (mode, (&d, &r)) in shape.iter().zip(target_dims.iter()).enumerate() {
            let m_host: Vec<f64> = (0..d * r).map(|_| rng.next_f64()).collect();
            let m_f: Vec<F> = m_host.iter().map(|&v| F::from_f64(v)).collect();
            mats_dev.push(DenseMatrix::from_col_major(client, d, r, &m_f).unwrap());
            let (next, next_shape) = ttm_host(
                &ref_cur,
                &ref_cur_shape,
                &m_host,
                d,
                r,
                mode,
                Transpose::Trans,
            );
            ref_cur = next;
            ref_cur_shape = next_shape;
        }
        let chained = x
            .ttm_chain(client, &mats_dev, None, Transpose::Trans)
            .unwrap();
        assert_eq!(chained.shape(), ref_cur_shape.as_slice());
        let chained_host: Vec<f64> = chained
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        assert!(frob_rel_err(&ref_cur, &chained_host) < tol);
    }
}

// ---------------------------------------------------------------------------
// Test 3: Tucker / ST-HOSVD (exact, adaptive tol, rSVD) and HOOI refinement
// ---------------------------------------------------------------------------
fn check_hosvd_and_hooi<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let exact_tol = if F::is_f64() { 1e-10 } else { 1e-3 };
    let ortho_tol = if F::is_f64() { 1e-11 } else { 1e-4 };

    // 3D exact low-multilinear-rank recovery.
    let shape3 = [16usize, 14, 12];
    let ranks3 = [4usize, 3, 5];
    let host3 = make_tucker_tensor_host(&shape3, &ranks3, 0xAAAA_0001);
    let x3_f: Vec<F> = host3.iter().map(|&v| F::from_f64(v)).collect();
    let x3 = DenseTensor::<R, F>::from_slice(client, &shape3, &x3_f).unwrap();

    let tucker = hosvd(client, &x3, &ranks3).unwrap();
    assert_eq!(tucker.shape(), shape3);
    assert_eq!(tucker.ranks(), ranks3);
    assert!(tucker.compression_ratio() > 10.0);
    for u in &tucker.factors {
        assert_orthonormal(client, u, ortho_tol);
    }
    let rec3 = tucker.reconstruct(client).unwrap();
    let err3 = x3.relative_error(client, &rec3).unwrap();
    assert!(
        err3 < exact_tol,
        "3D HOSVD err {err3:.3e} >= {exact_tol:.3e}"
    );

    // Adaptive tolerance ST-HOSVD discovers true low rank without specifying ranks.
    let adapt_tol = if F::is_f64() { 1e-8 } else { 1e-3 };
    let tucker_adapt =
        hosvd_with_config(client, &x3, &TuckerConfig::with_rel_tol(adapt_tol)).unwrap();
    let rec_adapt = tucker_adapt.reconstruct(client).unwrap();
    let err_adapt = x3.relative_error(client, &rec_adapt).unwrap();
    assert!(
        err_adapt <= adapt_tol * 2.0,
        "adaptive HOSVD err {err_adapt:.3e} > tol {adapt_tol:.3e}"
    );
    for (&r_found, &r_true) in tucker_adapt.ranks().iter().zip(ranks3.iter()) {
        assert!(
            r_found <= r_true,
            "expected adaptive rank <= {r_true}, got {r_found}"
        );
    }

    // Randomized SVD path in ST-HOSVD.
    let mut rsvd_cfg = TuckerConfig::new(ranks3.to_vec()).with_rsvd(true);
    rsvd_cfg.oversampling = 4;
    rsvd_cfg.power_iters = 2;
    let tucker_rsvd = hosvd_with_config(client, &x3, &rsvd_cfg).unwrap();
    let rec_rsvd = tucker_rsvd.reconstruct(client).unwrap();
    let err_rsvd = x3.relative_error(client, &rec_rsvd).unwrap();
    assert!(err_rsvd < exact_tol * 10.0, "rSVD HOSVD err {err_rsvd:.3e}");

    // 4D exact low-multilinear-rank recovery.
    let shape4 = [8usize, 7, 6, 9];
    let ranks4 = [3usize, 2, 3, 2];
    let host4 = make_tucker_tensor_host(&shape4, &ranks4, 0xAAAA_0002);
    let x4_f: Vec<F> = host4.iter().map(|&v| F::from_f64(v)).collect();
    let x4 = DenseTensor::<R, F>::from_slice(client, &shape4, &x4_f).unwrap();
    let tucker4 = hosvd(client, &x4, &ranks4).unwrap();
    let rec4 = tucker4.reconstruct(client).unwrap();
    let err4 = x4.relative_error(client, &rec4).unwrap();
    assert!(err4 < exact_tol, "4D HOSVD err {err4:.3e}");

    // Noisy 3D tensor: HOOI improves upon or matches ST-HOSVD.
    let mut rng = Lcg::new(0xBBBB_0003);
    let clean = make_tucker_tensor_host(&[16, 14, 12], &[3, 3, 3], 0xBBBB_0004);
    let noisy: Vec<F> = clean
        .iter()
        .map(|&v| F::from_f64(v + 0.25 * rng.next_f64()))
        .collect();
    let x_noisy = DenseTensor::<R, F>::from_slice(client, &[16, 14, 12], &noisy).unwrap();

    let st = hosvd(client, &x_noisy, &[3, 3, 3]).unwrap();
    let st_rec = st.reconstruct(client).unwrap();
    let st_err = x_noisy.relative_error(client, &st_rec).unwrap();

    let hooi_cfg = TuckerConfig::new(vec![3, 3, 3])
        .with_max_iters(30)
        .with_tol(1e-7);
    let hooi = tucker_hooi(client, &x_noisy, &hooi_cfg).unwrap();
    for u in &hooi.factors {
        assert_orthonormal(client, u, ortho_tol);
    }
    let hooi_rec = hooi.reconstruct(client).unwrap();
    let hooi_err = x_noisy.relative_error(client, &hooi_rec).unwrap();
    assert!(
        hooi_err <= st_err + 1e-6,
        "HOOI err {hooi_err:.6e} should be <= HOSVD err {st_err:.6e}"
    );
    assert!(hooi.iterations >= 1);
}

// ---------------------------------------------------------------------------
// Test 4: MTTKRP (exact GPU vs CPU reference) and CP-ALS (3D & 4D)
// ---------------------------------------------------------------------------
fn check_mttkrp_and_cp_als<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let mttkrp_tol = if F::is_f64() { 1e-11 } else { 1e-4 };
    let mut rng = Lcg::new(0x5555_6666);

    // Exact MTTKRP check on 3D and 4D tensors across every mode.
    for (shape, rank) in [
        (vec![6usize, 7, 5], 4usize),
        (vec![4usize, 5, 6, 3], 3usize),
    ] {
        let total: usize = shape.iter().product();
        let host_x: Vec<f64> = (0..total).map(|_| rng.next_f64()).collect();
        let x_f: Vec<F> = host_x.iter().map(|&v| F::from_f64(v)).collect();
        let x = DenseTensor::<R, F>::from_slice(client, &shape, &x_f).unwrap();

        let factors_host: Vec<Vec<f64>> = shape
            .iter()
            .map(|&d| (0..d * rank).map(|_| rng.next_f64()).collect())
            .collect();
        let factors_dev: Vec<DenseMatrix<R, F>> = shape
            .iter()
            .zip(factors_host.iter())
            .map(|(&d, f)| {
                let ff: Vec<F> = f.iter().map(|&v| F::from_f64(v)).collect();
                DenseMatrix::from_col_major(client, d, rank, &ff).unwrap()
            })
            .collect();

        for mode in 0..shape.len() {
            let gpu_m = mttkrp(client, &x, &factors_dev, mode).unwrap();
            assert_eq!(gpu_m.nrows(), shape[mode]);
            assert_eq!(gpu_m.ncols(), rank);
            let gpu_vec: Vec<f64> = gpu_m
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();

            // Direct CPU reference: M(i_mode, r) = sum_{other indices} X(...) * prod_{k != mode} A_k(i_k, r)
            let mut ref_m = vec![0.0f64; shape[mode] * rank];
            for (idx, &x_val) in host_x.iter().enumerate() {
                let coords = unravel_col(idx, &shape);
                let row = coords[mode];
                for r in 0..rank {
                    let mut prod = x_val;
                    for (k, &dim) in shape.iter().enumerate() {
                        if k != mode {
                            prod *= factors_host[k][coords[k] + r * dim];
                        }
                    }
                    ref_m[row + r * shape[mode]] += prod;
                }
            }
            assert!(
                frob_rel_err(&ref_m, &gpu_vec) < mttkrp_tol,
                "MTTKRP mismatch shape={shape:?} mode={mode}"
            );
        }
    }

    // Exact 3D Kruskal tensor recovery with CpInit::Hosvd and CpInit::Random.
    let cp_tol = if F::is_f64() { 1e-6 } else { 5e-3 };
    let shape3 = [12usize, 10, 8];
    let rank3 = 3usize;
    let host_cp3 = make_cp_tensor_host(&shape3, rank3, 0x7777_0001);
    let x_cp3_f: Vec<F> = host_cp3.iter().map(|&v| F::from_f64(v)).collect();
    let x_cp3 = DenseTensor::<R, F>::from_slice(client, &shape3, &x_cp3_f).unwrap();

    for init in [CpInit::Hosvd, CpInit::Random] {
        let cfg = CpConfig::new(rank3)
            .with_init(init)
            .with_max_iters(250)
            .with_tol(1e-9)
            .with_seed(0xCAFE_1234);
        let cp = cp_als(client, &x_cp3, &cfg).unwrap();
        let rec = cp.reconstruct(client).unwrap();
        let rel_err = x_cp3.relative_error(client, &rec).unwrap();
        assert!(
            rel_err < cp_tol,
            "3D CP-ALS ({init:?}) rel_err {rel_err:.3e} >= {cp_tol:.3e} (fit={:.6}, iters={})",
            cp.fit,
            cp.iterations
        );
        // Reported fit must agree with true 1 - ||X - X_hat|| / ||X||.
        let true_fit = 1.0 - rel_err;
        assert!(
            (cp.fit - true_fit).abs() < 1e-3,
            "CP fit mismatch: reported {:.6} vs true {:.6}",
            cp.fit,
            true_fit
        );
        // Check unit-norm columns in all factors and non-negative weights.
        for w in cp.weights.to_vec(client).unwrap() {
            assert!(
                w.to_f64_val() >= 0.0,
                "expected non-negative weight, got {}",
                w.to_f64_val()
            );
        }
        for (k, factor) in cp.factors.iter().enumerate() {
            let f_data: Vec<f64> = factor
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(TestFloat::to_f64_val)
                .collect();
            let d = shape3[k];
            for r in 0..rank3 {
                let nrm = (0..d)
                    .map(|i| f_data[i + r * d] * f_data[i + r * d])
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    (nrm - 1.0).abs() < 1e-4,
                    "factor {k} col {r} norm {nrm} != 1"
                );
            }
        }
    }

    // Exact 4D Kruskal tensor recovery.
    let shape4 = [7usize, 6, 8, 5];
    let rank4 = 3usize;
    let host_cp4 = make_cp_tensor_host(&shape4, rank4, 0x7777_0002);
    let x_cp4_f: Vec<F> = host_cp4.iter().map(|&v| F::from_f64(v)).collect();
    let x_cp4 = DenseTensor::<R, F>::from_slice(client, &shape4, &x_cp4_f).unwrap();
    let cfg4 = CpConfig::new(rank4)
        .with_init(CpInit::Hosvd)
        .with_max_iters(250)
        .with_tol(1e-9);
    let cp4 = cp_als(client, &x_cp4, &cfg4).unwrap();
    let rec4 = cp4.reconstruct(client).unwrap();
    let err4 = x_cp4.relative_error(client, &rec4).unwrap();
    assert!(err4 < cp_tol, "4D CP-ALS rel_err {err4:.3e}");
}

// ---------------------------------------------------------------------------
// Test 5: Tensor-Train SVD, compressed norm/dot, smooth compression, TT-rounding
// ---------------------------------------------------------------------------
fn check_tt_svd_and_tt_round<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let exact_tol = if F::is_f64() { 1e-10 } else { 1e-3 };

    // Exact 4D TT tensor recovery.
    let shape4 = [6usize, 7, 5, 6];
    let true_ranks4 = [1usize, 3, 4, 2, 1];
    let host_a = make_tt_tensor_host(&shape4, &true_ranks4, 0x8888_0001);
    let host_b = make_tt_tensor_host(&shape4, &[1, 2, 3, 2, 1], 0x8888_0002);

    let xa_f: Vec<F> = host_a.iter().map(|&v| F::from_f64(v)).collect();
    let xb_f: Vec<F> = host_b.iter().map(|&v| F::from_f64(v)).collect();
    let xa = DenseTensor::<R, F>::from_slice(client, &shape4, &xa_f).unwrap();
    let xb = DenseTensor::<R, F>::from_slice(client, &shape4, &xb_f).unwrap();

    let svd_tol = if F::is_f64() { 1e-11 } else { 1e-4 };
    let tt_a = tt_svd(client, &xa, &TtConfig::with_rel_tol(svd_tol)).unwrap();
    let tt_b = tt_svd(client, &xb, &TtConfig::with_rel_tol(svd_tol)).unwrap();

    assert_eq!(tt_a.shape(), shape4);
    for (k, (&rk, &r_true)) in tt_a.ranks().iter().zip(true_ranks4.iter()).enumerate() {
        assert!(rk <= r_true, "TT rank[{k}] = {rk} > {r_true}");
    }
    let rec_a = tt_a.reconstruct(client).unwrap();
    let err_a = xa.relative_error(client, &rec_a).unwrap();
    assert!(err_a < exact_tol, "4D TT-SVD err {err_a:.3e}");

    // Compressed-format Frobenius norm and inner product.
    let ref_norm_a = host_a.iter().map(|v| v * v).sum::<f64>().sqrt();
    let tt_norm_a = tt_a.frobenius_norm(client).unwrap();
    assert!(
        (tt_norm_a - ref_norm_a).abs() / ref_norm_a < exact_tol,
        "TT norm {tt_norm_a} vs dense {ref_norm_a}"
    );

    let ref_dot: f64 = host_a.iter().zip(host_b.iter()).map(|(a, b)| a * b).sum();
    let tt_dot = tt_a.dot(client, &tt_b).unwrap();
    let dot_scale = ref_dot.abs().max(1.0);
    assert!(
        (tt_dot - ref_dot).abs() / dot_scale < exact_tol,
        "TT dot {tt_dot} vs dense {ref_dot}"
    );

    // Exact 5D TT tensor recovery.
    let shape5 = [4usize, 5, 4, 5, 4];
    let true_ranks5 = [1usize, 2, 3, 3, 2, 1];
    let host5 = make_tt_tensor_host(&shape5, &true_ranks5, 0x8888_0003);
    let x5_f: Vec<F> = host5.iter().map(|&v| F::from_f64(v)).collect();
    let x5 = DenseTensor::<R, F>::from_slice(client, &shape5, &x5_f).unwrap();
    let tt5 = tt_svd(client, &x5, &TtConfig::with_rel_tol(svd_tol)).unwrap();
    let rec5 = tt5.reconstruct(client).unwrap();
    assert!(x5.relative_error(client, &rec5).unwrap() < exact_tol);

    // Smooth 4D trigonometric function: exact low-TT-rank compression.
    let smooth_shape = [8usize, 8, 8, 8];
    let total_s: usize = smooth_shape.iter().product();
    let mut smooth_host = vec![0.0f64; total_s];
    for (idx, slot) in smooth_host.iter_mut().enumerate() {
        let c = unravel_col(idx, &smooth_shape);
        let x0 = c[0] as f64 / 7.0;
        let x1 = c[1] as f64 / 7.0;
        let x2 = c[2] as f64 / 7.0;
        let x3 = c[3] as f64 / 7.0;
        *slot = (x0 + 2.0 * x1 + 0.5 * x2 + x3).sin() + (x0 - x1 + 0.3 * x2 + 1.2 * x3).cos();
    }
    let smooth_f: Vec<F> = smooth_host.iter().map(|&v| F::from_f64(v)).collect();
    let x_smooth = DenseTensor::<R, F>::from_slice(client, &smooth_shape, &smooth_f).unwrap();
    let smooth_tol = if F::is_f64() { 1e-8 } else { 1e-3 };
    let tt_smooth = tt_svd(client, &x_smooth, &TtConfig::with_rel_tol(smooth_tol)).unwrap();
    let rec_smooth = tt_smooth.reconstruct(client).unwrap();
    let err_smooth = x_smooth.relative_error(client, &rec_smooth).unwrap();
    assert!(
        err_smooth <= smooth_tol * 2.0,
        "smooth 4D TT-SVD err {err_smooth:.3e}"
    );
    assert!(
        tt_smooth.compression_ratio() > 10.0,
        "expected >10x compression on smooth 4D trig tensor, got {:.2}x",
        tt_smooth.compression_ratio()
    );

    // TT-rounding: construct an inflated-rank TT representing `tt_a + tt_a` (exact 2 * A with 2x ranks)
    // directly in TT format, then round it back down to `true_ranks4` without reconstructing!
    let mut doubled_cores = Vec::with_capacity(shape4.len());
    let ra = tt_a.ranks();
    let mut doubled_ranks = Vec::with_capacity(ra.len());
    doubled_ranks.push(1);
    for k in 0..shape4.len() {
        let ik = shape4[k];
        let rl = ra[k];
        let rr = ra[k + 1];
        let core_a: Vec<f64> = tt_a.cores[k]
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let new_rl = if k == 0 { 1 } else { 2 * rl };
        let new_rr = if k + 1 == shape4.len() { 1 } else { 2 * rr };
        doubled_ranks.push(new_rr);
        let mut big = vec![0.0f64; new_rl * ik * new_rr];
        for i in 0..ik {
            for b in 0..rr {
                for a in 0..rl {
                    let v = core_a[a + i * rl + b * (rl * ik)];
                    // First copy (top-left block).
                    big[a + i * new_rl + b * (new_rl * ik)] += v;
                    // Second copy (shifted block).
                    let a2 = if k == 0 { a } else { rl + a };
                    let b2 = if k + 1 == shape4.len() { b } else { rr + b };
                    big[a2 + i * new_rl + b2 * (new_rl * ik)] += v;
                }
            }
        }
        let big_f: Vec<F> = big.iter().map(|&v| F::from_f64(v)).collect();
        doubled_cores.push(DenseTensor::from_slice(client, &[new_rl, ik, new_rr], &big_f).unwrap());
    }
    let tt_inflated = TtTensor {
        cores: doubled_cores,
        shape: shape4.to_vec(),
        ranks: doubled_ranks,
    };
    assert_eq!(
        tt_inflated.ranks(),
        &[1, 2 * ra[1], 2 * ra[2], 2 * ra[3], 1]
    );

    let round_tol = if F::is_f64() { 1e-10 } else { 1e-4 };
    let tt_rounded = tt_round(client, &tt_inflated, &TtConfig::with_rel_tol(round_tol)).unwrap();
    for (k, (&rk, &rk_orig)) in tt_rounded.ranks().iter().zip(ra.iter()).enumerate() {
        assert!(
            rk <= rk_orig,
            "tt_round failed to compress rank[{k}]: got {rk}, expected <= {rk_orig}"
        );
    }
    let rec_rounded = tt_rounded.reconstruct(client).unwrap();
    let rec_rounded_host: Vec<f64> = rec_rounded
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(TestFloat::to_f64_val)
        .collect();
    let host_2a: Vec<f64> = host_a.iter().map(|&v| 2.0 * v).collect();
    assert!(
        frob_rel_err(&host_2a, &rec_rounded_host) < exact_tol * 5.0,
        "tt_round reconstruction mismatch"
    );

    // Verify max_rank cap in tt_round.
    let cap_cfg = TtConfig::with_rel_tol(0.0).with_max_rank(2);
    let tt_capped = tt_round(client, &tt_inflated, &cap_cfg).unwrap();
    for &r in tt_capped.ranks() {
        assert!(r <= 2, "expected rank <= 2, got {r}");
    }
}

// ---------------------------------------------------------------------------
// Test 6: Edge cases (1D/2D tensors, zero tensor) and input validation
// ---------------------------------------------------------------------------
fn check_tensor_edge_cases_and_validation<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

    // 1D tensor.
    let v1: Vec<F> = (1..=8).map(|i| F::from_f64(i as f64)).collect();
    let t1 = DenseTensor::<R, F>::from_slice(client, &[8], &v1).unwrap();
    let h1 = hosvd(client, &t1, &[1]).unwrap();
    let r1 = h1.reconstruct(client).unwrap();
    assert!(t1.relative_error(client, &r1).unwrap() < tol);
    let tt1 = tt_svd(client, &t1, &TtConfig::with_rel_tol(1e-6)).unwrap();
    assert_eq!(tt1.ranks(), &[1, 1]);
    assert!(
        t1.relative_error(client, &tt1.reconstruct(client).unwrap())
            .unwrap()
            < tol
    );

    // 2D tensor (matrix case).
    let mut rng = Lcg::new(0x9999_0001);
    let m2: Vec<F> = (0..6 * 5).map(|_| F::from_f64(rng.next_f64())).collect();
    let t2 = DenseTensor::<R, F>::from_slice(client, &[6, 5], &m2).unwrap();
    let h2 = hosvd(client, &t2, &[5, 5]).unwrap();
    assert!(
        t2.relative_error(client, &h2.reconstruct(client).unwrap())
            .unwrap()
            < tol
    );
    let tt2 = tt_svd(client, &t2, &TtConfig::with_rel_tol(tol)).unwrap();
    assert!(
        t2.relative_error(client, &tt2.reconstruct(client).unwrap())
            .unwrap()
            < tol * 10.0
    );

    // Zero tensor across all decompositions.
    let z = DenseTensor::<R, F>::zeros(client, &[5, 4, 3]).unwrap();
    let zh = hosvd(client, &z, &[2, 2, 2]).unwrap();
    assert!(
        zh.reconstruct(client)
            .unwrap()
            .frobenius_norm(client)
            .unwrap()
            < tol
    );
    let zhooi = tucker_hooi(client, &z, &TuckerConfig::new(vec![2, 2, 2])).unwrap();
    assert!(
        zhooi
            .reconstruct(client)
            .unwrap()
            .frobenius_norm(client)
            .unwrap()
            < tol
    );
    let zcp = cp_als(client, &z, &CpConfig::new(2)).unwrap();
    assert!(
        zcp.reconstruct(client)
            .unwrap()
            .frobenius_norm(client)
            .unwrap()
            < tol
    );
    let ztt = tt_svd(client, &z, &TtConfig::with_rel_tol(1e-6)).unwrap();
    assert!(ztt.frobenius_norm(client).unwrap() < tol);
    let zttr = tt_round(client, &ztt, &TtConfig::with_rel_tol(1e-6)).unwrap();
    assert!(zttr.frobenius_norm(client).unwrap() < tol);

    // Validation errors.
    assert!(matches!(
        DenseTensor::<R, F>::zeros(client, &[]),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    let empty = DenseTensor::<R, F>::zeros(client, &[3, 0, 4]).unwrap();
    assert!(empty.is_empty());
    assert!(matches!(
        hosvd(client, &empty, &[1, 1, 1]),
        Err(LibreSparseError::EmptyInput(_))
    ));
    assert!(matches!(
        z.unfold(client, 3),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    let bad_mat = DenseMatrix::<R, F>::zeros(client, 2, 7);
    assert!(matches!(
        z.ttm(client, 0, &bad_mat, Transpose::NoTrans),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));
    assert!(hosvd(client, &z, &[2, 2]).is_err());
    assert!(hosvd(client, &z, &[0, 2, 2]).is_err());
    assert!(hosvd(client, &z, &[6, 2, 2]).is_err());
    assert!(matches!(
        cp_als(client, &z, &CpConfig::new(0)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        tt_svd(client, &z, &TtConfig::with_rel_tol(-1.0)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
    assert!(matches!(
        tt_svd(client, &z, &TtConfig::default().with_max_rank(0)),
        Err(LibreSparseError::InvalidConfig(_))
    ));
}

backend_tests!(
    test_tensor_unfold_fold_and_layout => check_dense_tensor_unfold_fold_and_layout,
    test_tensor_ttm_and_ttm_chain => check_ttm_and_ttm_chain,
    test_tensor_hosvd_and_hooi => check_hosvd_and_hooi,
    test_tensor_mttkrp_and_cp_als => check_mttkrp_and_cp_als,
    test_tensor_tt_svd_and_tt_round => check_tt_svd_and_tt_round,
    test_tensor_edge_cases_and_validation => check_tensor_edge_cases_and_validation,
);
