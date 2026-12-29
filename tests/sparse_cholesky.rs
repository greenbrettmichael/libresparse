//! Integration tests for `radix_sort`, `sptrsv`, `symbolic`, `ordering::NestedDissection`, and `sparse_cholesky`:
//! - Portable GPU 4-bit LSD radix sort (`radix_sort_u32_pairs`)
//! - Deterministic GPU COO-to-CSR assembly (`coo_to_csr`)
//! - Level-scheduled GPU CSR sparse triangular solve (`CsrTriangularAnalysis`, `csr_sptrsv`)
//! - CPU symbolic analysis (`SymbolicCholesky`, `Ordering`, `amd_order`)
//! - GPU supernodal / multifrontal sparse direct SPD Cholesky (`SparseCholesky`)
//!
//! Runs across:
//! - CUDA (`f32` and `f64`) when `--features cuda` is enabled
//! - WGPU (`f32`) when `--features wgpu` is enabled
//! - WGPU Vulkan SPIR-V (`f32` and `f64`) when `--features wgpu-spirv` is enabled

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use std::collections::BTreeMap;

use cubecl::prelude::*;
use libresparse::{
    CsrMatrix, CsrTriangularAnalysis, DenseMatrix, DeviceVec, Diag, LibreSparseError, Ordering,
    SparseCholesky, SupernodeConfig, SymbolicCholesky, Uplo, coo_to_csr, csr_spmv, csr_sptrsv,
    radix_sort_u32_pairs,
};

pub trait TestFloat: Float + CubeElement + num_traits::Float {
    fn from_f64_lossy(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn is_f64() -> bool;
}

impl TestFloat for f32 {
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn to_f64_val(self) -> f64 {
        self as f64
    }
    fn is_f64() -> bool {
        false
    }
}

impl TestFloat for f64 {
    fn from_f64_lossy(v: f64) -> Self {
        v
    }
    fn to_f64_val(self) -> f64 {
        self
    }
    fn is_f64() -> bool {
        true
    }
}

fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn det_val(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

/// Build a 2D 5-point Poisson SPD CSR matrix (`nx * ny` unknowns), optionally restricted to
/// lower-only (`mode = -1`), full symmetric (`mode = 0`), or upper-only (`mode = 1`).
fn build_poisson_2d_csr<F: TestFloat>(
    nx: usize,
    ny: usize,
    diag_shift: f64,
    mode: i32,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0i32);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut entries = Vec::<(usize, f64)>::with_capacity(5);
            if y > 0 {
                entries.push((u - nx, -1.0));
            }
            if x > 0 {
                entries.push((u - 1, -1.0));
            }
            entries.push((u, 4.0 + diag_shift));
            if x + 1 < nx {
                entries.push((u + 1, -1.0));
            }
            if y + 1 < ny {
                entries.push((u + nx, -1.0));
            }
            for (c, v) in entries {
                let keep = match mode {
                    -1 => c <= u,
                    1 => c >= u,
                    _ => true,
                };
                if keep {
                    col_ind.push(c as i32);
                    values.push(F::from_f64_lossy(v));
                }
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (n, row_ptr, col_ind, values)
}

/// Build a dense `n x n` SPD matrix stored in full CSR format (`A = B^T B / n + boost * I`).
fn build_dense_spd_csr<F: TestFloat>(
    n: usize,
    seed: u64,
    boost: f64,
) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut b = vec![0.0f64; n * n];
    for (idx, v) in b.iter_mut().enumerate() {
        *v = det_val(seed.wrapping_mul(1_000_003).wrapping_add(idx as u64));
    }
    let inv_n = 1.0 / (n.max(1) as f64);
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(n * n);
    let mut values = Vec::with_capacity(n * n);
    row_ptr.push(0i32);
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                sum += b[k * n + i] * b[k * n + j];
            }
            let val = sum * inv_n + if i == j { boost } else { 0.0 };
            col_ind.push(j as i32);
            values.push(F::from_f64_lossy(val));
        }
        row_ptr.push(col_ind.len() as i32);
    }
    (row_ptr, col_ind, values)
}

/// Relative 2-norm residual `||A x - b||_2 / ||b||_2` computed directly on host in `f64`.
fn relative_residual_host<F: TestFloat>(
    n: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    x: &[F],
    b: &[F],
) -> f64 {
    let mut r_sq = 0.0f64;
    let mut b_sq = 0.0f64;
    for i in 0..n {
        let start = row_ptr[i] as usize;
        let end = row_ptr[i + 1] as usize;
        let mut ax = 0.0f64;
        for k in start..end {
            ax += values[k].to_f64_val() * x[col_ind[k] as usize].to_f64_val();
        }
        let bi = b[i].to_f64_val();
        let diff = ax - bi;
        r_sq += diff * diff;
        b_sq += bi * bi;
    }
    r_sq.sqrt() / b_sq.sqrt().max(1e-30)
}

// ============================================================================
// 1. Portable GPU Radix Sort Tests
// ============================================================================

fn test_radix_sort(client: &Client) {
    // Edge sizes including multi-level scan (> 256 blocks = 65,536 elements).
    for &n in &[0usize, 1, 7, 255, 256, 257, 4099, 70_000] {
        let mut keys = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            // Mix full 32-bit range and heavy duplicates to test both stability and all 8 passes.
            let raw = splitmix64(0xDEAD_BEEF ^ (i as u64));
            let key = if n == 4099 {
                (raw % 37) as u32
            } else {
                raw as u32
            };
            keys.push(key);
            vals.push(i as u32);
        }

        let (sk, sv) = radix_sort_u32_pairs(client, &keys, &vals).unwrap();
        assert_eq!(sk.len(), n);
        assert_eq!(sv.len(), n);

        // Reference stable sort.
        let mut expected: Vec<(u32, u32)> =
            keys.iter().copied().zip(vals.iter().copied()).collect();
        expected.sort_by_key(|&(k, _)| k);

        for i in 0..n {
            assert_eq!(
                (sk[i], sv[i]),
                expected[i],
                "radix_sort mismatch at n={n}, idx={i}"
            );
        }
    }

    // Mismatched lengths return error.
    let err = radix_sort_u32_pairs(client, &[1, 2], &[0]);
    assert!(matches!(
        err,
        Err(LibreSparseError::DimensionMismatch { .. })
    ));
}

// ============================================================================
// 2. Deterministic GPU COO-to-CSR Assembly Tests
// ============================================================================

fn test_coo_to_csr<F: TestFloat>(client: &Client) {
    // Empty COO.
    let empty_csr: CsrMatrix<F> = coo_to_csr(client, 5, 5, &[], &[], &[]).unwrap();
    let (rp, ci, vals) = empty_csr.to_host(client).unwrap();
    assert_eq!(rp, vec![0, 0, 0, 0, 0, 0]);
    assert!(ci.is_empty());
    assert!(vals.is_empty());

    // Out-of-order COO with empty rows and heavy duplicates.
    let nrows = 23;
    let ncols = 19;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut cvals = Vec::new();
    let mut cpu_ref: BTreeMap<(usize, usize), f64> = BTreeMap::new();

    for k in 0..600usize {
        let h = splitmix64(12345 + k as u64);
        // Leave rows 0, 7, 22 intentionally empty.
        let mut r = (h % nrows as u64) as usize;
        if r == 0 || r == 7 || r == 22 {
            r = 5;
        }
        let c = ((h >> 17) % ncols as u64) as usize;
        let v = F::from_f64_lossy(((k % 11) as f64 - 5.0) * 0.25);
        rows.push(r as i32);
        cols.push(c as i32);
        cvals.push(v);
        *cpu_ref.entry((r, c)).or_insert(0.0) += v.to_f64_val();
    }

    let csr1 = coo_to_csr(client, nrows, ncols, &rows, &cols, &cvals).unwrap();
    let csr2 = coo_to_csr(client, nrows, ncols, &rows, &cols, &cvals).unwrap();
    let (rp1, ci1, v1) = csr1.to_host(client).unwrap();
    let (rp2, ci2, v2) = csr2.to_host(client).unwrap();

    // Bit-for-bit determinism across repeated invocations.
    assert_eq!(rp1, rp2);
    assert_eq!(ci1, ci2);
    assert_eq!(
        v1.iter()
            .map(|x| x.to_f64_val().to_bits())
            .collect::<Vec<_>>(),
        v2.iter()
            .map(|x| x.to_f64_val().to_bits())
            .collect::<Vec<_>>()
    );

    assert_eq!(rp1.len(), nrows + 1);
    assert_eq!(rp1[0], 0);
    assert_eq!(rp1[1], 0); // row 0 empty
    assert_eq!(rp1[7], rp1[8]); // row 7 empty
    assert_eq!(rp1[22], rp1[23]); // row 22 empty
    assert_eq!(ci1.len(), cpu_ref.len());

    let tol = if F::is_f64() { 1e-13 } else { 1e-5 };
    let mut flat = 0usize;
    for r in 0..nrows {
        let start = rp1[r] as usize;
        let end = rp1[r + 1] as usize;
        for k in start..end {
            let c = ci1[k] as usize;
            if k > start {
                assert!(
                    ci1[k - 1] < ci1[k],
                    "CSR columns must be strictly ascending"
                );
            }
            let expected = cpu_ref[&(r, c)];
            let got = v1[k].to_f64_val();
            assert!(
                (got - expected).abs() <= tol,
                "COO->CSR mismatch at ({r},{c}): got {got}, expected {expected}"
            );
            flat += 1;
        }
    }
    assert_eq!(flat, cpu_ref.len());

    // Error handling: out-of-bounds row/col.
    assert!(coo_to_csr::<F>(client, 3, 3, &[3], &[0], &[F::from_f64_lossy(1.0)]).is_err());
    assert!(coo_to_csr::<F>(client, 3, 3, &[0], &[-1], &[F::from_f64_lossy(1.0)]).is_err());
}

// ============================================================================
// 3. Level-Scheduled GPU CSR SpTRSV Tests
// ============================================================================

fn test_csr_sptrsv<F: TestFloat>(client: &Client) {
    // Use 2D 5-point Poisson full CSR matrix scaled by 0.25 so both NonUnit and Unit triangular
    // solves are strictly diagonally dominant and well-conditioned in f32 and f64, while still
    // exercising inactive-triangle ignoring.
    let (n, rp, ci, raw_vals) = build_poisson_2d_csr::<F>(12, 10, 1.5, 0);
    let vals: Vec<F> = raw_vals
        .iter()
        .map(|&v| F::from_f64_lossy(v.to_f64_val() * 0.25))
        .collect();
    let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();

    let x_true: Vec<F> = (0..n)
        .map(|i| F::from_f64_lossy(det_val(777 + i as u64)))
        .collect();
    let tol = if F::is_f64() { 1e-12 } else { 1e-4 };

    for &uplo in &[Uplo::Lower, Uplo::Upper] {
        let analysis = CsrTriangularAnalysis::analyze(client, n, &rp, &ci, uplo).unwrap();
        assert!(analysis.num_levels() >= 2);
        assert!(analysis.num_levels() < n);

        for &diag in &[Diag::NonUnit, Diag::Unit] {
            // Compute exact b = T * x_true on host.
            let mut b_host = vec![F::from_f64_lossy(0.0); n];
            for row in 0..n {
                let start = rp[row] as usize;
                let end = rp[row + 1] as usize;
                let mut sum = 0.0f64;
                for k in start..end {
                    let col = ci[k] as usize;
                    let active = match uplo {
                        Uplo::Lower => col <= row,
                        Uplo::Upper => col >= row,
                    };
                    if active {
                        let v = if col == row && diag == Diag::Unit {
                            1.0
                        } else {
                            vals[k].to_f64_val()
                        };
                        sum += v * x_true[col].to_f64_val();
                    }
                }
                b_host[row] = F::from_f64_lossy(sum);
            }

            let b_dev = DeviceVec::from_slice(client, &b_host);
            let mut x_dev = DeviceVec::zeros(client, n);
            csr_sptrsv(client, &a, &analysis, diag, &b_dev, &mut x_dev).unwrap();
            let x_got = x_dev.to_vec(client).unwrap();

            let mut max_err = 0.0f64;
            let mut max_ref = 1.0f64;
            for i in 0..n {
                let g = x_got[i].to_f64_val();
                let t = x_true[i].to_f64_val();
                assert!(g.is_finite(), "SpTRSV non-finite at i={i}");
                max_err = max_err.max((g - t).abs());
                max_ref = max_ref.max(t.abs());
            }
            assert!(
                max_err / max_ref < tol,
                "SpTRSV {uplo:?}/{diag:?} rel err = {:e} >= {tol:e}",
                max_err / max_ref
            );
        }
    }

    // Wide-wavefront (max_level_width = 1200 > 1024) 4-level DAG test: exercises both the
    // single-launch multi-CTA cooperative kernel on CUDA/HIP (including repeated-call barrier
    // sense-reversal and scratch reuse) and multi-CTA Wide kernels on Vulkan/WebGPU.
    {
        let n_w = 2600usize;
        let mut rp_w = Vec::with_capacity(n_w + 1);
        let mut ci_w = Vec::new();
        let mut vals_w = Vec::new();
        rp_w.push(0i32);
        for row in 0..n_w {
            let mut cols = Vec::with_capacity(3);
            if (100..1300).contains(&row) {
                let k = row - 100;
                cols.push(k % 100);
                let c2 = (k + 7) % 100;
                if c2 != cols[0] {
                    cols.push(c2);
                }
            } else if (1300..2500).contains(&row) {
                let k = row - 1300;
                cols.push(100 + k);
                cols.push(100 + (k + 37) % 1200);
            } else if row >= 2500 {
                let k = row - 2500;
                cols.push(1300 + k);
                cols.push(1300 + k + 500);
            }
            cols.push(row);
            cols.sort_unstable();
            cols.dedup();
            for &c in &cols {
                ci_w.push(c as i32);
                let v = if c == row {
                    2.5 + 0.1 * ((row % 7) as f64)
                } else {
                    -0.15
                };
                vals_w.push(F::from_f64_lossy(v));
            }
            rp_w.push(ci_w.len() as i32);
        }
        // Build upper-triangular mirror as well so Uplo::Upper also has width 1200.
        let mut upper_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_w];
        for r in 0..n_w {
            for k in rp_w[r] as usize..rp_w[r + 1] as usize {
                let c = ci_w[k] as usize;
                upper_rows[c].push((r, vals_w[k].to_f64_val()));
            }
        }
        let mut rp_u = Vec::with_capacity(n_w + 1);
        let mut ci_u = Vec::new();
        let mut vals_u = Vec::new();
        rp_u.push(0i32);
        for row_entries in &mut upper_rows {
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            for &(c, v) in row_entries.iter() {
                ci_u.push(c as i32);
                vals_u.push(F::from_f64_lossy(v));
            }
            rp_u.push(ci_u.len() as i32);
        }

        for &(uplo, rp_cur, ci_cur, vals_cur) in &[
            (Uplo::Lower, &rp_w, &ci_w, &vals_w),
            (Uplo::Upper, &rp_u, &ci_u, &vals_u),
        ] {
            let a_w = CsrMatrix::from_host(client, n_w, n_w, rp_cur, ci_cur, vals_cur).unwrap();
            let analysis_w =
                CsrTriangularAnalysis::analyze(client, n_w, rp_cur, ci_cur, uplo).unwrap();
            assert_eq!(analysis_w.num_levels(), 4);

            for (call_idx, &diag) in [Diag::NonUnit, Diag::Unit, Diag::NonUnit]
                .iter()
                .enumerate()
            {
                let x_true_w: Vec<F> = (0..n_w)
                    .map(|i| {
                        F::from_f64_lossy(det_val(9001 + (call_idx as u64) * 10_000 + i as u64))
                    })
                    .collect();
                let mut b_w = vec![F::from_f64_lossy(0.0); n_w];
                for row in 0..n_w {
                    let mut sum = 0.0f64;
                    for k in rp_cur[row] as usize..rp_cur[row + 1] as usize {
                        let col = ci_cur[k] as usize;
                        let v = if col == row && diag == Diag::Unit {
                            1.0
                        } else {
                            vals_cur[k].to_f64_val()
                        };
                        sum += v * x_true_w[col].to_f64_val();
                    }
                    b_w[row] = F::from_f64_lossy(sum);
                }
                let b_dev = DeviceVec::from_slice(client, &b_w);
                let mut x_dev = DeviceVec::zeros(client, n_w);
                csr_sptrsv(client, &a_w, &analysis_w, diag, &b_dev, &mut x_dev).unwrap();
                let x_got = x_dev.to_vec(client).unwrap();
                let mut max_err = 0.0f64;
                let mut max_ref = 1.0f64;
                for i in 0..n_w {
                    let g = x_got[i].to_f64_val();
                    let t = x_true_w[i].to_f64_val();
                    assert!(g.is_finite(), "Wide SpTRSV non-finite at i={i}");
                    max_err = max_err.max((g - t).abs());
                    max_ref = max_ref.max(t.abs());
                }
                assert!(
                    max_err / max_ref < tol,
                    "Wide SpTRSV {uplo:?}/{diag:?} call={call_idx} rel err = {:e} >= {tol:e}",
                    max_err / max_ref
                );
            }
        }
    }
}

// ============================================================================
// 4. Sparse Direct SPD Cholesky Tests
// ============================================================================

fn test_sparse_cholesky_edge_cases<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

    // n = 0
    {
        let a = CsrMatrix::<F>::from_host(client, 0, 0, &[0], &[], &[]).unwrap();
        let mut solver = SparseCholesky::<F>::analyze(client, 0, &[0], &[], Ordering::Amd).unwrap();
        solver.factorize(client, &a).unwrap();
        let b = DeviceVec::<F>::zeros(client, 0);
        let mut x = DeviceVec::<F>::zeros(client, 0);
        solver.solve(client, &b, &mut x).unwrap();
    }

    // n = 1
    {
        let vals = vec![F::from_f64_lossy(9.0)];
        let a = CsrMatrix::from_host(client, 1, 1, &[0, 1], &[0], &vals).unwrap();
        let mut solver = SparseCholesky::analyze(client, 1, &[0, 1], &[0], Ordering::Amd).unwrap();
        solver.factorize(client, &a).unwrap();
        let b = DeviceVec::from_slice(client, &[F::from_f64_lossy(18.0)]);
        let mut x = DeviceVec::zeros(client, 1);
        solver.solve(client, &b, &mut x).unwrap();
        let got = x.to_vec(client).unwrap()[0].to_f64_val();
        assert!((got - 2.0).abs() < tol, "n=1 got {got}");
    }

    // Disconnected multi-component SPD matrix (3 components: isolated node, 2x2 block, 4x4 chain).
    {
        let n = 7;
        let triplets: Vec<(usize, usize, f64)> = vec![
            (0, 0, 5.0),
            (1, 1, 4.0),
            (1, 2, -1.5),
            (2, 1, -1.5),
            (2, 2, 4.0),
            (3, 3, 6.0),
            (3, 4, -2.0),
            (4, 3, -2.0),
            (4, 4, 6.0),
            (4, 5, -1.0),
            (5, 4, -1.0),
            (5, 5, 5.0),
            (5, 6, -1.5),
            (6, 5, -1.5),
            (6, 6, 4.5),
        ];
        let rows: Vec<i32> = triplets.iter().map(|&(r, _, _)| r as i32).collect();
        let cols: Vec<i32> = triplets.iter().map(|&(_, c, _)| c as i32).collect();
        let vals: Vec<F> = triplets
            .iter()
            .map(|&(_, _, v)| F::from_f64_lossy(v))
            .collect();
        let a = coo_to_csr(client, n, n, &rows, &cols, &vals).unwrap();
        let (rp, ci, av) = a.to_host(client).unwrap();

        let b_host: Vec<F> = (0..n).map(|i| F::from_f64_lossy((i + 1) as f64)).collect();
        let b_dev = DeviceVec::from_slice(client, &b_host);
        let mut x_dev = DeviceVec::zeros(client, n);

        let mut solver = SparseCholesky::analyze(client, n, &rp, &ci, Ordering::Amd).unwrap();
        solver.factorize(client, &a).unwrap();
        solver.solve(client, &b_dev, &mut x_dev).unwrap();
        let x_got = x_dev.to_vec(client).unwrap();
        let res = relative_residual_host(n, &rp, &ci, &av, &x_got, &b_host);
        assert!(res < tol, "disconnected SPD residual {res:e}");
    }

    // Dense 48x48 SPD matrix: single large supernode (ncols = 48 > 32) exercising Tier 2 potrf/trsm.
    {
        let n = 48;
        let (rp, ci, av) = build_dense_spd_csr::<F>(n, 42, 4.0);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &av).unwrap();
        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(900 + i as u64)))
            .collect();
        let b_dev = DeviceVec::from_slice(client, &b_host);
        let mut x_dev = DeviceVec::zeros(client, n);

        let mut solver = SparseCholesky::analyze(client, n, &rp, &ci, Ordering::Natural).unwrap();
        assert_eq!(solver.symbolic().num_supernodes(), 1);
        solver.factorize(client, &a).unwrap();
        solver.solve(client, &b_dev, &mut x_dev).unwrap();
        let x_got = x_dev.to_vec(client).unwrap();
        let res = relative_residual_host(n, &rp, &ci, &av, &x_got, &b_host);
        assert!(res < tol, "dense 48x48 SPD residual {res:e}");
    }

    // Full symmetric vs lower-only vs upper-only CSR input, plus Natural / AMD / Custom orderings.
    {
        let (n, rp_full, ci_full, av_full) = build_poisson_2d_csr::<F>(10, 9, 0.25, 0);
        let (_, rp_lo, ci_lo, av_lo) = build_poisson_2d_csr::<F>(10, 9, 0.25, -1);
        let (_, rp_hi, ci_hi, av_hi) = build_poisson_2d_csr::<F>(10, 9, 0.25, 1);

        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(314 + i as u64)))
            .collect();
        let b_dev = DeviceVec::from_slice(client, &b_host);

        let custom_perm: Vec<usize> = (0..n).rev().collect();
        for (label, rp, ci, av, ordering) in [
            ("full-amd", &rp_full, &ci_full, &av_full, Ordering::Amd),
            ("lower-amd", &rp_lo, &ci_lo, &av_lo, Ordering::Amd),
            ("upper-amd", &rp_hi, &ci_hi, &av_hi, Ordering::Amd),
            (
                "full-natural",
                &rp_full,
                &ci_full,
                &av_full,
                Ordering::Natural,
            ),
            (
                "full-custom",
                &rp_full,
                &ci_full,
                &av_full,
                Ordering::Custom(custom_perm),
            ),
        ] {
            let a = CsrMatrix::from_host(client, n, n, rp, ci, av).unwrap();
            let mut solver = SparseCholesky::analyze(client, n, rp, ci, ordering).unwrap();
            solver.factorize(client, &a).unwrap();
            let mut x_dev = DeviceVec::zeros(client, n);
            solver.solve(client, &b_dev, &mut x_dev).unwrap();
            let x_got = x_dev.to_vec(client).unwrap();
            let res = relative_residual_host(n, &rp_full, &ci_full, &av_full, &x_got, &b_host);
            assert!(res < tol, "Poisson {label} residual {res:e}");
        }
    }
}

fn test_sparse_cholesky_2d_poisson_and_arrow<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    // 40x40 2D Poisson (n = 1600): exercises both batched small-supernode kernels AND large fronts
    // (ncols > 32, m_off > 32, m_off > 64) through Tier 2 potrf/trsm/syrk/gemm & large_extend_add.
    {
        let (n, rp, ci, av) = build_poisson_2d_csr::<F>(40, 40, 0.05, 0);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &av).unwrap();
        let sym = SymbolicCholesky::analyze(n, &rp, &ci, Ordering::Amd).unwrap();
        assert!(
            sym.max_front_size() > 32,
            "40x40 grid should exercise large fronts (>32), got max_front_size={}",
            sym.max_front_size()
        );
        let mut solver = SparseCholesky::from_symbolic(client, sym);
        solver.factorize(client, &a).unwrap();

        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(2025 + i as u64)))
            .collect();
        let b_dev = DeviceVec::from_slice(client, &b_host);
        let mut x_dev = DeviceVec::zeros(client, n);
        solver.solve(client, &b_dev, &mut x_dev).unwrap();

        // Also check residual via GPU csr_spmv!
        let mut ax_dev = DeviceVec::zeros(client, n);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a,
            &x_dev,
            F::from_f64_lossy(0.0),
            &mut ax_dev,
        )
        .unwrap();
        let ax_host = ax_dev.to_vec(client).unwrap();
        let mut r_sq = 0.0f64;
        let mut b_sq = 0.0f64;
        for i in 0..n {
            let d = ax_host[i].to_f64_val() - b_host[i].to_f64_val();
            let bi = b_host[i].to_f64_val();
            r_sq += d * d;
            b_sq += bi * bi;
        }
        let rel = r_sq.sqrt() / b_sq.sqrt();
        assert!(rel < tol, "40x40 Poisson GPU residual {rel:e} >= {tol:e}");
    }

    // Arrowhead SPD matrix (n = 200): node 0 coupled to all nodes 1..n-1.
    // AMD puts node 0 last -> O(n) fill and exact solve.
    {
        let n = 200usize;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        rows.push(0);
        cols.push(0);
        vals.push(F::from_f64_lossy((n as f64) + 10.0));
        for i in 1..n {
            rows.push(0);
            cols.push(i as i32);
            vals.push(F::from_f64_lossy(-0.5));
            rows.push(i as i32);
            cols.push(0);
            vals.push(F::from_f64_lossy(-0.5));
            rows.push(i as i32);
            cols.push(i as i32);
            vals.push(F::from_f64_lossy(3.0 + (i % 5) as f64 * 0.2));
        }
        let a = coo_to_csr(client, n, n, &rows, &cols, &vals).unwrap();
        let (rp, ci, av) = a.to_host(client).unwrap();

        let sym = SymbolicCholesky::analyze(n, &rp, &ci, Ordering::Amd).unwrap();
        assert_eq!(
            sym.nnz_l(),
            2 * n - 1,
            "AMD arrow matrix must have zero fill"
        );

        let mut solver = SparseCholesky::from_symbolic(client, sym);
        solver.factorize(client, &a).unwrap();

        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(555 + i as u64)))
            .collect();
        let b_dev = DeviceVec::from_slice(client, &b_host);
        let mut x_dev = DeviceVec::zeros(client, n);
        solver.solve(client, &b_dev, &mut x_dev).unwrap();
        let x_got = x_dev.to_vec(client).unwrap();
        let res = relative_residual_host(n, &rp, &ci, &av, &x_got, &b_host);
        assert!(res < tol, "Arrowhead SPD residual {res:e}");
    }
}

fn test_sparse_cholesky_multi_rhs<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    // 25x25 Poisson (n = 625) with custom amalgamation so both small and large supernodes appear.
    let (n, rp, ci, av) = build_poisson_2d_csr::<F>(25, 25, 0.1, 0);
    let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &av).unwrap();
    let cfg = SupernodeConfig {
        max_amalg_zeros: 64,
        relax_cols: 16,
        max_snode_cols: 128,
        max_fill_ratio: 0.3,
    };
    let mut solver =
        SparseCholesky::analyze_with_config(client, n, &rp, &ci, Ordering::Amd, cfg).unwrap();
    solver.factorize(client, &a).unwrap();

    for &nrhs in &[1usize, 4, 17] {
        let mut b_col_major = Vec::with_capacity(n * nrhs);
        for col in 0..nrhs {
            for row in 0..n {
                b_col_major.push(F::from_f64_lossy(det_val(
                    (col as u64) * 100_003 + (row as u64) + 17,
                )));
            }
        }
        let b_mat = DenseMatrix::from_col_major(client, n, nrhs, &b_col_major).unwrap();
        let mut x_mat = DenseMatrix::zeros(client, n, nrhs);
        solver.solve_mat(client, &b_mat, &mut x_mat).unwrap();
        let x_col_major = x_mat.to_col_major_vec(client).unwrap();

        for col in 0..nrhs {
            let b_slice = &b_col_major[col * n..(col + 1) * n];
            let x_slice = &x_col_major[col * n..(col + 1) * n];
            let res = relative_residual_host(n, &rp, &ci, &av, x_slice, b_slice);
            assert!(
                res < tol,
                "solve_mat nrhs={nrhs} col={col} residual {res:e} >= {tol:e}"
            );
        }
    }
}

fn test_sparse_cholesky_refactorize_and_non_spd<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };
    let (n, rp, ci, mut av) = build_poisson_2d_csr::<F>(14, 14, 0.2, 0);
    let mut a = CsrMatrix::from_host(client, n, n, &rp, &ci, &av).unwrap();

    let mut solver = SparseCholesky::<F>::analyze(client, n, &rp, &ci, Ordering::Amd).unwrap();

    // Solving before factorizing must error cleanly.
    let b_host: Vec<F> = (0..n)
        .map(|i| F::from_f64_lossy(det_val(42 + i as u64)))
        .collect();
    let b_dev = DeviceVec::from_slice(client, &b_host);
    let mut x_dev = DeviceVec::zeros(client, n);
    assert!(solver.solve(client, &b_dev, &mut x_dev).is_err());

    // First numeric factorization via zero-sync factorize_device_status.
    let info1 = solver
        .factorize_device_status(client, &a)
        .unwrap()
        .read_info(client)
        .unwrap();
    assert_eq!(info1, 0);
    solver.solve(client, &b_dev, &mut x_dev).unwrap();
    let x1 = x_dev.to_vec(client).unwrap();
    assert!(relative_residual_host(n, &rp, &ci, &av, &x1, &b_host) < tol);

    // Refactorize on updated numerical values (e.g. Levenberg-Marquardt damping bump) without
    // re-analyzing sparsity pattern.
    for row in 0..n {
        let start = rp[row] as usize;
        let end = rp[row + 1] as usize;
        for k in start..end {
            if ci[k] as usize == row {
                let bumped = av[k].to_f64_val() + 3.5 + (row % 7) as f64 * 0.1;
                av[k] = F::from_f64_lossy(bumped);
            }
        }
    }
    a.update_values(client, &av).unwrap();
    solver.factorize(client, &a).unwrap();
    solver.solve(client, &b_dev, &mut x_dev).unwrap();
    let x2 = x_dev.to_vec(client).unwrap();
    assert!(relative_residual_host(n, &rp, &ci, &av, &x2, &b_host) < tol);

    // Indefinite matrix: flip a diagonal entry negative -> must report NotPositiveDefinite.
    for k in (rp[50] as usize)..(rp[51] as usize) {
        if ci[k] as usize == 50 {
            av[k] = F::from_f64_lossy(-2.0);
        }
    }
    a.update_values(client, &av).unwrap();
    let err = solver.factorize(client, &a);
    match err {
        Err(LibreSparseError::NotPositiveDefinite { pivot }) => {
            assert!((1..=n).contains(&pivot), "invalid 1-based pivot {pivot}");
        }
        other => panic!("expected NotPositiveDefinite, got {other:?}"),
    }

    // Zero-diagonal matrix must also report NotPositiveDefinite via factorize_device_status.
    for k in (rp[50] as usize)..(rp[51] as usize) {
        if ci[k] as usize == 50 {
            av[k] = F::from_f64_lossy(0.0);
        }
    }
    a.update_values(client, &av).unwrap();
    let status_res = solver
        .factorize_device_status(client, &a)
        .unwrap()
        .check(client);
    assert!(matches!(
        status_res,
        Err(LibreSparseError::NotPositiveDefinite { .. })
    ));
}

fn test_sparse_cholesky_graph_capture_api<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-10 } else { 1e-3 };
    let (n, rp, ci, vals) = build_poisson_2d_csr::<F>(16, 16, 0.25, 0);
    let mut a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
    let mut solver = SparseCholesky::<F>::analyze(client, n, &rp, &ci, Ordering::Amd).unwrap();

    let default_enabled = solver.graph_capture();
    let b_host: Vec<F> = (0..n)
        .map(|i| F::from_f64_lossy(det_val(5000 + i as u64)))
        .collect();
    let b_dev = DeviceVec::from_slice(client, &b_host);
    let mut x_dev = DeviceVec::zeros(client, n);

    // Disable explicitly and verify factorize + solve.
    solver.set_graph_capture(false);
    assert!(!solver.graph_capture());
    solver.factorize(client, &a).unwrap();
    solver.solve(client, &b_dev, &mut x_dev).unwrap();
    let x0 = x_dev.to_vec(client).unwrap();
    assert!(relative_residual_host(n, &rp, &ci, &vals, &x0, &b_host) < tol);

    // Restore backend default (true on WGPU; true on CUDA when LIBRESPARSE_CUDA_GRAPHS=1) and
    // run 4 consecutive factorize + solve cycles (Cold -> Warmed -> Capture -> Replay).
    solver.set_graph_capture(default_enabled);
    assert_eq!(solver.graph_capture(), default_enabled);
    for _ in 0..4 {
        solver.factorize(client, &a).unwrap();
        solver.solve(client, &b_dev, &mut x_dev).unwrap();
    }
    let x1 = x_dev.to_vec(client).unwrap();
    assert!(relative_residual_host(n, &rp, &ci, &vals, &x1, &b_host) < tol);

    // Update matrix values in-place and re-factorize/re-solve through the cached graph.
    let mut vals2 = vals.clone();
    for i in 0..n {
        for k in (rp[i] as usize)..(rp[i + 1] as usize) {
            if ci[k] as usize == i {
                vals2[k] = F::from_f64_lossy(vals2[k].to_f64_val() + 1.5);
            }
        }
    }
    a.update_values(client, &vals2).unwrap();
    for _ in 0..2 {
        solver.factorize(client, &a).unwrap();
        solver.solve(client, &b_dev, &mut x_dev).unwrap();
    }
    let x2 = x_dev.to_vec(client).unwrap();
    assert!(relative_residual_host(n, &rp, &ci, &vals2, &x2, &b_host) < tol);
}

fn run_sparse_cholesky_suite<F: TestFloat>(client: &Client) {
    test_radix_sort(client);
    test_coo_to_csr::<F>(client);
    test_csr_sptrsv::<F>(client);
    test_sparse_cholesky_edge_cases::<F>(client);
    test_sparse_cholesky_2d_poisson_and_arrow::<F>(client);
    test_sparse_cholesky_multi_rhs::<F>(client);
    test_sparse_cholesky_refactorize_and_non_spd::<F>(client);
    test_sparse_cholesky_graph_capture_api::<F>(client);
}

mod common;

mod nested_dissection_suite {
    use cubecl::prelude::*;
    use libresparse::low_level::nested_dissection_order;
    use libresparse::{CsrMatrix, DeviceVec, Ordering, SparseCholesky, SymbolicCholesky, csr_spmv};

    pub trait TestFloat: Float + CubeElement + num_traits::Float {
        fn from_f64_lossy(v: f64) -> Self;
        fn to_f64_val(self) -> f64;
        fn is_f64() -> bool;
    }

    impl TestFloat for f32 {
        fn from_f64_lossy(v: f64) -> Self {
            v as f32
        }
        fn to_f64_val(self) -> f64 {
            self as f64
        }
        fn is_f64() -> bool {
            false
        }
    }

    impl TestFloat for f64 {
        fn from_f64_lossy(v: f64) -> Self {
            v
        }
        fn to_f64_val(self) -> f64 {
            self
        }
        fn is_f64() -> bool {
            true
        }
    }

    fn splitmix64(seed: u64) -> u64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn det_val(seed: u64) -> f64 {
        let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn rel_err<F: TestFloat>(got: &[F], expected: &[F]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (a, b) in got.iter().zip(expected.iter()) {
            let d = a.to_f64_val() - b.to_f64_val();
            num += d * d;
            let bv = b.to_f64_val();
            den += bv * bv;
        }
        num.sqrt() / den.sqrt().max(1e-30)
    }

    fn build_poisson_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        diag_shift: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0);
        for iy in 0..ny {
            for ix in 0..nx {
                let r = iy * nx + ix;
                let mut entries = Vec::with_capacity(5);
                if iy > 0 {
                    entries.push((r - nx, -1.0));
                }
                if ix > 0 {
                    entries.push((r - 1, -1.0));
                }
                entries.push((r, 4.0 + diag_shift));
                if ix + 1 < nx {
                    entries.push((r + 1, -1.0));
                }
                if iy + 1 < ny {
                    entries.push((r + nx, -1.0));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(F::from_f64_lossy(v));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    fn build_grid_3d_pattern(nx: usize, ny: usize, nz: usize) -> (usize, Vec<i32>, Vec<i32>) {
        let n = nx * ny * nz;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        rp.push(0);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let r = (iz * ny + iy) * nx + ix;
                    let mut cols = vec![r];
                    if ix > 0 {
                        cols.push(r - 1);
                    }
                    if ix + 1 < nx {
                        cols.push(r + 1);
                    }
                    if iy > 0 {
                        cols.push(r - nx);
                    }
                    if iy + 1 < ny {
                        cols.push(r + nx);
                    }
                    if iz > 0 {
                        cols.push(r - nx * ny);
                    }
                    if iz + 1 < nz {
                        cols.push(r + nx * ny);
                    }
                    cols.sort_unstable();
                    for c in cols {
                        ci.push(c as i32);
                    }
                    rp.push(ci.len() as i32);
                }
            }
        }
        (n, rp, ci)
    }

    // ------------------------------------------------------------------------------------------------
    // 5. Multilevel Nested Dissection ordering
    // ------------------------------------------------------------------------------------------------
    fn test_nested_dissection<F: TestFloat>(client: &Client) {
        let tol = if F::is_f64() { 1e-10 } else { 1e-3 };

        // 5a. Permutation validity on disconnected graph
        let adj = vec![
            vec![1],
            vec![0, 2],
            vec![1],
            vec![4, 5],
            vec![3, 5],
            vec![3, 4],
            vec![],
        ];
        let perm = nested_dissection_order(7, &adj);
        let mut seen = [false; 7];
        for &p in &perm {
            assert!(p < 7 && !seen[p]);
            seen[p] = true;
        }

        // 5b. 3D grid fill reduction: NestedDissection vs Amd on 20x20x20 = 8000 vertices
        let (n3d, rp3d, ci3d) = build_grid_3d_pattern(20, 20, 20);
        let sym_amd = SymbolicCholesky::analyze(n3d, &rp3d, &ci3d, Ordering::Amd).unwrap();
        let sym_nd =
            SymbolicCholesky::analyze(n3d, &rp3d, &ci3d, Ordering::NestedDissection).unwrap();
        assert!(
            sym_nd.nnz_l() < sym_amd.nnz_l(),
            "Expected NestedDissection nnz_l ({}) < AMD nnz_l ({}) on 20x20x20 3D grid",
            sym_nd.nnz_l(),
            sym_amd.nnz_l()
        );
        let sym_auto_3d = SymbolicCholesky::analyze(n3d, &rp3d, &ci3d, Ordering::Auto).unwrap();
        assert_eq!(
            sym_auto_3d.nnz_l(),
            sym_nd.nnz_l(),
            "Ordering::Auto should select NestedDissection on 20x20x20 3D grid"
        );

        // 5c. End-to-end SparseCholesky solve with Ordering::NestedDissection & Ordering::Auto
        let (n, rp, ci, vals) = build_poisson_2d::<F>(20, 20, 0.1);
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let mut chol =
            SparseCholesky::<F>::analyze(client, n, &rp, &ci, Ordering::NestedDissection).unwrap();
        chol.factorize(client, &a).unwrap();
        let x_true: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(i as u64 + 600)))
            .collect();
        let x_true_dev = DeviceVec::from_slice(client, &x_true);
        let mut b_dev = DeviceVec::zeros(client, n);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a,
            &x_true_dev,
            F::from_f64_lossy(0.0),
            &mut b_dev,
        )
        .unwrap();
        let mut x_sol = DeviceVec::zeros(client, n);
        chol.solve(client, &b_dev, &mut x_sol).unwrap();
        assert!(rel_err(&x_sol.to_vec(client).unwrap(), &x_true) < tol);

        let mut chol_auto =
            SparseCholesky::<F>::analyze(client, n, &rp, &ci, Ordering::Auto).unwrap();
        chol_auto.factorize(client, &a).unwrap();
        let mut x_auto = DeviceVec::zeros(client, n);
        chol_auto.solve(client, &b_dev, &mut x_auto).unwrap();
        assert!(rel_err(&x_auto.to_vec(client).unwrap(), &x_true) < tol);
    }

    pub fn check_nested_dissection<F: TestFloat>(client: &Client) {
        test_nested_dissection::<F>(client);
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn sparse_cholesky_and_assembly() {
                let client = $get_client;
                run_sparse_cholesky_suite::<$float>(&client);
            }

            #[test]
            fn nested_dissection_ordering() {
                let client = $get_client;
                nested_dissection_suite::check_nested_dissection::<$float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    libresparse::GpuContext::cuda_default().into_client(),
    f64
);

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    libresparse::GpuContext::cuda_default().into_client(),
    f32
);

#[cfg(feature = "wgpu-spirv")]
backend_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    common::shared_wgpu_client(),
    f64
);

#[cfg(feature = "wgpu")]
backend_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    common::shared_wgpu_client(),
    f32
);
