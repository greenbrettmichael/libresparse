//! Comprehensive Tier 6 integration tests for `libresparse`:
//! - Generalized symmetric-definite dense eigensolver (`sygvd`, `GenEigType`)
//! - Strided-batched dense LU (`getrf_strided_batched`, `getrf_strided_batched_device_status`,
//!   `getrs_strided_batched`, `getrs_vec_strided_batched`)
//! - Strided-batched dense QR (`geqrf_strided_batched`, `ormqr_strided_batched`,
//!   `qr_solve_strided_batched`)
//! - COLAMD column ordering (`Ordering::Colamd`, `low_level::colamd_order`) & sparse direct
//!   unsymmetric multifrontal LU (`SparseLu`, `SparseLuConfig`, `SymbolicLu`)
//! - Sparse direct multifrontal Householder QR (`SparseQr`, `SymbolicQr`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::low_level::colamd_order;
use libresparse::{
    BatchedDenseMatrix, CsrMatrix, DenseMatrix, DeviceVec, DirectSolver, EigJob, GenEigType,
    LibreSparseError, Ordering, Side, SparseLu, SparseLuConfig, SparseQr, Transpose, Uplo,
    geqrf_strided_batched, getrf_strided_batched, getrf_strided_batched_device_status,
    getrs_strided_batched, getrs_vec_strided_batched, ormqr_strided_batched,
    qr_solve_strided_batched, sygvd,
};

trait TestFloat: Float + CubeElement + num_traits::Float {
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

fn csr_matvec_host(
    nrows: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    vals: &[f64],
    x: &[f64],
) -> Vec<f64> {
    let mut y = vec![0.0; nrows];
    for r in 0..nrows {
        let mut s = 0.0;
        for k in (row_ptr[r] as usize)..(row_ptr[r + 1] as usize) {
            s += vals[k] * x[col_ind[k] as usize];
        }
        y[r] = s;
    }
    y
}

fn csr_matvec_trans_host(
    nrows: usize,
    ncols: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    vals: &[f64],
    x: &[f64],
) -> Vec<f64> {
    let mut y = vec![0.0; ncols];
    for r in 0..nrows {
        let xr = x[r];
        for k in (row_ptr[r] as usize)..(row_ptr[r + 1] as usize) {
            y[col_ind[k] as usize] += vals[k] * xr;
        }
    }
    y
}

/// Build a 2D nonsymmetric convection-diffusion CSR matrix on an `nx x ny` grid.
fn build_convdiff_2d(
    nx: usize,
    ny: usize,
    bx: f64,
    by: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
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
                entries.push((r - nx, -1.0 - by));
            }
            if ix > 0 {
                entries.push((r - 1, -1.0 - bx));
            }
            entries.push((r, 4.5 + bx.abs() + by.abs()));
            if ix + 1 < nx {
                entries.push((r + 1, -1.0 + bx));
            }
            if iy + 1 < ny {
                entries.push((r + nx, -1.0 + by));
            }
            entries.sort_by_key(|&(c, _)| c);
            for (c, v) in entries {
                ci.push(c as i32);
                vals.push(v);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

/// Build a 3D nonsymmetric convection-diffusion CSR matrix on an `nx x ny x nz` grid.
fn build_convdiff_3d(
    nx: usize,
    ny: usize,
    nz: usize,
) -> (usize, Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny * nz;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let r = (iz * ny + iy) * nx + ix;
                let mut entries = Vec::with_capacity(7);
                if iz > 0 {
                    entries.push((r - nx * ny, -1.3));
                }
                if iy > 0 {
                    entries.push((r - nx, -1.2));
                }
                if ix > 0 {
                    entries.push((r - 1, -1.1));
                }
                entries.push((r, 7.2));
                if ix + 1 < nx {
                    entries.push((r + 1, -0.7));
                }
                if iy + 1 < ny {
                    entries.push((r + nx, -0.6));
                }
                if iz + 1 < nz {
                    entries.push((r + nx * ny, -0.5));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(v);
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    (n, rp, ci, vals)
}

/// Build a sparse full-column-rank rectangular least-squares matrix (`m > n`) from a 2D grid's
/// directed edge-incidence matrix stacked on top of diagonal anchor rows.
fn build_rect_grid_ls(nx: usize, ny: usize) -> (usize, usize, Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let mut rp = Vec::new();
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0);

    // Horizontal edges
    for iy in 0..ny {
        for ix in 0..(nx - 1) {
            let u = iy * nx + ix;
            let v = u + 1;
            let w = 1.0 + 0.1 * det_val((u as u64) * 31 + 7);
            ci.push(u as i32);
            vals.push(-w);
            ci.push(v as i32);
            vals.push(w);
            rp.push(ci.len() as i32);
        }
    }
    // Vertical edges
    for iy in 0..(ny - 1) {
        for ix in 0..nx {
            let u = iy * nx + ix;
            let v = u + nx;
            let w = 1.0 + 0.1 * det_val((u as u64) * 47 + 19);
            ci.push(u as i32);
            vals.push(-w);
            ci.push(v as i32);
            vals.push(w);
            rp.push(ci.len() as i32);
        }
    }
    // Diagonal anchor rows (every node anchored so A has full column rank n)
    for u in 0..n {
        let w = 0.8 + 0.3 * det_val((u as u64) * 13 + 3).abs();
        ci.push(u as i32);
        vals.push(w);
        rp.push(ci.len() as i32);
    }
    // Extra 3-node coupling rows for extra rectangular overdetermination
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let a = iy * nx + ix;
            let b = a + 1;
            let c = a + nx;
            ci.push(a as i32);
            vals.push(0.4);
            ci.push(b as i32);
            vals.push(-0.25);
            ci.push(c as i32);
            vals.push(0.35);
            rp.push(ci.len() as i32);
        }
    }

    let m = rp.len() - 1;
    (m, n, rp, ci, vals)
}

fn matmul_col_major(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for j in 0..n {
        for p in 0..k {
            let bpj = b[p + j * k];
            for i in 0..m {
                c[i + j * m] += a[i + p * m] * bpj;
            }
        }
    }
    c
}

fn transpose_col_major(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut at = vec![0.0; n * m];
    for j in 0..n {
        for i in 0..m {
            at[j + i * n] = a[i + j * m];
        }
    }
    at
}

fn frob_norm(a: &[f64]) -> f64 {
    a.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

fn frob_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

// ============================================================================
// 1. Dense Generalized Symmetric-Definite Eigensolver (sygvd)
// ============================================================================

fn test_sygvd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-9 } else { 2e-3 };

    // n = 0 edge case
    let a0 = DenseMatrix::<R, F>::zeros(client, 0, 0);
    let b0 = DenseMatrix::<R, F>::zeros(client, 0, 0);
    let res0 = sygvd(
        client,
        GenEigType::AxEqLambdaBx,
        EigJob::ValuesAndVectors,
        Uplo::Lower,
        &a0,
        &b0,
    )
    .expect("sygvd n=0");
    assert_eq!(res0.eigenvalues.len(), 0);
    assert_eq!(res0.eigenvectors.as_ref().unwrap().nrows(), 0);

    // Non-SPD B must return NotPositiveDefinite
    let a_bad = DenseMatrix::from_col_major(
        client,
        2,
        2,
        &[
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(0.5),
            F::from_f64_lossy(0.5),
            F::from_f64_lossy(3.0),
        ],
    )
    .unwrap();
    let b_bad = DenseMatrix::from_col_major(
        client,
        2,
        2,
        &[
            F::from_f64_lossy(1.0),
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(1.0),
        ],
    )
    .unwrap();
    let err = sygvd(
        client,
        GenEigType::AxEqLambdaBx,
        EigJob::ValuesOnly,
        Uplo::Lower,
        &a_bad,
        &b_bad,
    );
    assert!(
        matches!(err, Err(LibreSparseError::NotPositiveDefinite { .. })),
        "expected NotPositiveDefinite for indefinite B"
    );

    for &n in &[1usize, 8, 64, 128] {
        // Build symmetric A and well-conditioned SPD B = M^T M + (n*0.25) I.
        let mut a_sym = vec![0.0f64; n * n];
        let mut m_raw = vec![0.0f64; n * n];
        for j in 0..n {
            for i in 0..n {
                m_raw[i + j * n] = det_val((i as u64) * 131 + (j as u64) * 977 + (n as u64) * 17)
                    / (n as f64).sqrt();
                if i <= j {
                    let v = det_val((i as u64) * 53 + (j as u64) * 293 + (n as u64) * 7);
                    a_sym[i + j * n] = v;
                    a_sym[j + i * n] = v;
                }
            }
        }
        let mt = transpose_col_major(&m_raw, n, n);
        let mut b_spd = matmul_col_major(&mt, &m_raw, n, n, n);
        for i in 0..n {
            b_spd[i + i * n] += 2.0;
        }

        // Only test all 6 (itype x uplo) on n <= 64, and a representative set on n = 128 to keep test crisp.
        let combos: Vec<(GenEigType, Uplo)> = if n <= 64 {
            vec![
                (GenEigType::AxEqLambdaBx, Uplo::Lower),
                (GenEigType::AxEqLambdaBx, Uplo::Upper),
                (GenEigType::AbxEqLambdaX, Uplo::Lower),
                (GenEigType::AbxEqLambdaX, Uplo::Upper),
                (GenEigType::BaxEqLambdaX, Uplo::Lower),
                (GenEigType::BaxEqLambdaX, Uplo::Upper),
            ]
        } else {
            vec![
                (GenEigType::AxEqLambdaBx, Uplo::Lower),
                (GenEigType::AbxEqLambdaX, Uplo::Upper),
                (GenEigType::BaxEqLambdaX, Uplo::Lower),
            ]
        };

        for (itype, uplo) in combos {
            // Corrupt the unreferenced triangle to verify sygvd only reads `uplo`.
            let mut a_in = a_sym.clone();
            let mut b_in = b_spd.clone();
            for j in 0..n {
                for i in 0..n {
                    let unref = match uplo {
                        Uplo::Lower => i < j,
                        Uplo::Upper => i > j,
                    };
                    if unref {
                        a_in[i + j * n] = 9999.0;
                        b_in[i + j * n] = -9999.0;
                    }
                }
            }

            let a_dev = DenseMatrix::from_col_major(
                client,
                n,
                n,
                &a_in.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let b_dev = DenseMatrix::from_col_major(
                client,
                n,
                n,
                &b_in.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
            )
            .unwrap();

            let res = sygvd(client, itype, EigJob::ValuesAndVectors, uplo, &a_dev, &b_dev)
                .unwrap_or_else(|e| panic!("sygvd failed n={n} {itype:?} {uplo:?}: {e}"));
            let w: Vec<f64> = res
                .eigenvalues
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let x: Vec<f64> = res
                .eigenvectors
                .as_ref()
                .unwrap()
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();

            // Check ascending order of eigenvalues
            for i in 1..n {
                assert!(
                    w[i] >= w[i - 1] - tol,
                    "sygvd eigenvalues unsorted n={n} {itype:?} {uplo:?}: {} > {}",
                    w[i - 1],
                    w[i]
                );
            }

            // Build X * diag(w)
            let mut x_lam = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..n {
                    x_lam[i + j * n] = x[i + j * n] * w[j];
                }
            }

            let (lhs, rhs) = match itype {
                GenEigType::AxEqLambdaBx => {
                    let ax = matmul_col_major(&a_sym, &x, n, n, n);
                    let bx_lam = matmul_col_major(&b_spd, &x_lam, n, n, n);
                    (ax, bx_lam)
                }
                GenEigType::AbxEqLambdaX => {
                    let bx = matmul_col_major(&b_spd, &x, n, n, n);
                    let abx = matmul_col_major(&a_sym, &bx, n, n, n);
                    (abx, x_lam)
                }
                GenEigType::BaxEqLambdaX => {
                    let ax = matmul_col_major(&a_sym, &x, n, n, n);
                    let bax = matmul_col_major(&b_spd, &ax, n, n, n);
                    (bax, x_lam)
                }
            };
            let rel_res = frob_diff(&lhs, &rhs) / (frob_norm(&lhs).max(frob_norm(&rhs)).max(1.0));
            assert!(
                rel_res < tol,
                "sygvd residual failed n={n} {itype:?} {uplo:?}: rel_res={rel_res:e} (tol={tol:e})"
            );

            // Check B-orthogonality
            let xt = transpose_col_major(&x, n, n);
            let mut eye = vec![0.0; n * n];
            for i in 0..n {
                eye[i + i * n] = 1.0;
            }
            let ortho_err = match itype {
                GenEigType::AxEqLambdaBx | GenEigType::AbxEqLambdaX => {
                    let bx = matmul_col_major(&b_spd, &x, n, n, n);
                    let xtbx = matmul_col_major(&xt, &bx, n, n, n);
                    frob_diff(&xtbx, &eye) / (n as f64).sqrt()
                }
                GenEigType::BaxEqLambdaX => {
                    // X^T B^{-1} X = I  <=>  X X^T = B
                    let xxt = matmul_col_major(&x, &xt, n, n, n);
                    frob_diff(&xxt, &b_spd) / frob_norm(&b_spd).max(1.0)
                }
            };
            assert!(
                ortho_err < tol,
                "sygvd B-orthogonality failed n={n} {itype:?} {uplo:?}: err={ortho_err:e}"
            );

            // Spot-check ValuesOnly agrees with ValuesAndVectors on n=8
            if n == 8 && uplo == Uplo::Lower {
                let res_vo =
                    sygvd(client, itype, EigJob::ValuesOnly, uplo, &a_dev, &b_dev).unwrap();
                assert!(res_vo.eigenvectors.is_none());
                let w_vo: Vec<f64> = res_vo
                    .eigenvalues
                    .to_vec(client)
                    .unwrap()
                    .into_iter()
                    .map(|v| v.to_f64_val())
                    .collect();
                let diff = frob_diff(&w, &w_vo) / frob_norm(&w).max(1.0);
                assert!(
                    diff < tol,
                    "sygvd ValuesOnly mismatch n={n} {itype:?}: diff={diff:e}"
                );
            }
        }
    }
}

// ============================================================================
// 2. Strided-Batched Dense LU (getrf/getrs/getrs_vec_strided_batched)
// ============================================================================

fn test_batched_lu<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

    // Test both SMEM small-batch path (n <= 32) and general global-memory path (n = 48).
    for &(n, batch, nrhs) in &[(3usize, 32usize, 1usize), (6, 48, 5), (9, 24, 3), (16, 16, 7), (32, 12, 19), (48, 6, 4)] {
        let mut a_host = vec![0.0f64; batch * n * n];
        let mut b_host = vec![0.0f64; batch * n * nrhs];
        for b in 0..batch {
            for j in 0..n {
                for i in 0..n {
                    let mut v = det_val((b as u64) * 9973 + (j as u64) * 131 + (i as u64) * 17 + 5);
                    // Put strong off-diagonal pivots on row (j+1)%n so pivoting is heavily exercised!
                    if i == (j + 1) % n {
                        v += 3.5 * (if (b + j) % 2 == 0 { 1.0 } else { -1.0 });
                    }
                    a_host[b * n * n + i + j * n] = v;
                }
            }
            for j in 0..nrhs {
                for i in 0..n {
                    b_host[b * n * nrhs + i + j * n] =
                        det_val((b as u64) * 4099 + (j as u64) * 271 + (i as u64) * 31 + 11);
                }
            }
        }

        let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let b_f: Vec<F> = b_host.iter().map(|&v| F::from_f64_lossy(v)).collect();

        let mut a_dev = BatchedDenseMatrix::from_col_major(client, batch, n, n, &a_f).unwrap();
        let piv = getrf_strided_batched(client, &mut a_dev)
            .unwrap_or_else(|e| panic!("getrf_strided_batched failed n={n} batch={batch}: {e}"));

        for trans in [Transpose::NoTrans, Transpose::Trans] {
            let mut x_dev =
                BatchedDenseMatrix::from_col_major(client, batch, n, nrhs, &b_f).unwrap();
            getrs_strided_batched(client, trans, &a_dev, &piv, &mut x_dev).unwrap();
            let x_host: Vec<f64> = x_dev
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();

            for b in 0..batch {
                let ab = &a_host[b * n * n..(b + 1) * n * n];
                let bb = &b_host[b * n * nrhs..(b + 1) * n * nrhs];
                let xb = &x_host[b * n * nrhs..(b + 1) * n * nrhs];
                let op_a = match trans {
                    Transpose::NoTrans => ab.to_vec(),
                    Transpose::Trans => transpose_col_major(ab, n, n),
                };
                let ax = matmul_col_major(&op_a, xb, n, nrhs, n);
                let err = frob_diff(&ax, bb) / frob_norm(bb).max(1.0);
                assert!(
                    err < tol,
                    "getrs_strided_batched n={n} batch={batch} b={b} {trans:?} err={err:e}"
                );
            }
        }

        // Test single-RHS getrs_vec_strided_batched (both NoTrans and Trans)
        let mut rhs_vec_host = vec![0.0f64; batch * n];
        for b in 0..batch {
            for i in 0..n {
                rhs_vec_host[b * n + i] = b_host[b * n * nrhs + i];
            }
        }
        let rhs_vec_f: Vec<F> = rhs_vec_host.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let r_vec = DeviceVec::from_slice(client, &rhs_vec_f);
        let mut x_vec = DeviceVec::zeros(client, batch * n);
        for trans in [Transpose::NoTrans, Transpose::Trans] {
            getrs_vec_strided_batched(client, trans, &a_dev, &piv, &r_vec, &mut x_vec).unwrap();
            let x_host: Vec<f64> = x_vec
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            for b in 0..batch {
                let ab = &a_host[b * n * n..(b + 1) * n * n];
                let bb = &rhs_vec_host[b * n..(b + 1) * n];
                let xb = &x_host[b * n..(b + 1) * n];
                let op_a = match trans {
                    Transpose::NoTrans => ab.to_vec(),
                    Transpose::Trans => transpose_col_major(ab, n, n),
                };
                let ax = matmul_col_major(&op_a, xb, n, 1, n);
                let err = frob_diff(&ax, bb) / frob_norm(bb).max(1.0);
                assert!(
                    err < tol,
                    "getrs_vec_strided_batched n={n} b={b} {trans:?} err={err:e}"
                );
            }
        }
    }

    // Singular matrix detection in batch (both small n=6 and large n=40)
    for &(n, batch, bad_b, bad_col) in &[(6usize, 8usize, 5usize, 3usize), (40, 4, 2, 17)] {
        let mut a_host = vec![F::from_f64_lossy(0.0); batch * n * n];
        for b in 0..batch {
            for i in 0..n {
                a_host[b * n * n + i + i * n] = F::from_f64_lossy(2.0);
            }
        }
        // Zero out column `bad_col` in matrix `bad_b`
        for i in 0..n {
            a_host[bad_b * n * n + i + bad_col * n] = F::from_f64_lossy(0.0);
        }
        let mut a_dev = BatchedDenseMatrix::from_col_major(client, batch, n, n, &a_host).unwrap();
        let (_piv, status) = getrf_strided_batched_device_status(client, &mut a_dev).unwrap();
        let codes = status.to_vec(client).unwrap();
        for (b, &code) in codes.iter().enumerate() {
            if b == bad_b {
                assert_eq!(
                    code as usize,
                    bad_col + 1,
                    "expected singular at batch {bad_b} col {} (n={n}), got {code}",
                    bad_col + 1
                );
            } else {
                assert_eq!(code, 0, "expected non-singular batch {b} (n={n}), got {code}");
            }
        }
        let check_err = status.check(client);
        assert!(
            matches!(check_err, Err(LibreSparseError::SingularMatrix { pivot }) if pivot == bad_col + 1),
            "expected SingularMatrix, got {check_err:?}"
        );
    }
}

// ============================================================================
// 3. Strided-Batched Dense QR (geqrf / ormqr / qr_solve_strided_batched)
// ============================================================================

fn test_batched_qr<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

    // Exercises both SMEM path (m<=32 && n<=32) and general global path (40x40, 48x20).
    for &(m, n, batch, nrhs) in &[
        (6usize, 4usize, 24usize, 3usize),
        (16, 8, 16, 5),
        (32, 16, 8, 4),
        (12, 12, 16, 3),
        (40, 40, 4, 3),
        (48, 20, 6, 4),
    ] {
        let mut a_host = vec![0.0f64; batch * m * n];
        let mut b_host = vec![0.0f64; batch * m * nrhs];
        for b in 0..batch {
            for j in 0..n {
                for i in 0..m {
                    let mut v = det_val((b as u64) * 7919 + (j as u64) * 353 + (i as u64) * 29 + 1);
                    if i == j {
                        v += 2.5;
                    }
                    a_host[b * m * n + i + j * m] = v;
                }
            }
            for j in 0..nrhs {
                for i in 0..m {
                    b_host[b * m * nrhs + i + j * m] =
                        det_val((b as u64) * 3571 + (j as u64) * 199 + (i as u64) * 41 + 9);
                }
            }
        }
        let a_f: Vec<F> = a_host.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let b_f: Vec<F> = b_host.iter().map(|&v| F::from_f64_lossy(v)).collect();

        // 1. geqrf + explicit Q via ormqr(Left, NoTrans, I_m) -> verify Q^T Q = I & Q R = A
        let mut qr_dev = BatchedDenseMatrix::from_col_major(client, batch, m, n, &a_f).unwrap();
        let tau = geqrf_strided_batched(client, &mut qr_dev).unwrap();

        let mut eye_m = vec![F::from_f64_lossy(0.0); batch * m * m];
        for b in 0..batch {
            for i in 0..m {
                eye_m[b * m * m + i + i * m] = F::from_f64_lossy(1.0);
            }
        }
        let mut q_dev = BatchedDenseMatrix::from_col_major(client, batch, m, m, &eye_m).unwrap();
        ormqr_strided_batched(
            client,
            Side::Left,
            Transpose::NoTrans,
            &qr_dev,
            &tau,
            &mut q_dev,
        )
        .unwrap();

        let qr_host: Vec<f64> = qr_dev
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        let q_host: Vec<f64> = q_dev
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();

        let mut eye_f64 = vec![0.0; m * m];
        for i in 0..m {
            eye_f64[i + i * m] = 1.0;
        }
        for b in 0..batch {
            let qb = &q_host[b * m * m..(b + 1) * m * m];
            let qtb = transpose_col_major(qb, m, m);
            let qtq = matmul_col_major(&qtb, qb, m, m, m);
            let ortho_err = frob_diff(&qtq, &eye_f64) / (m as f64).sqrt();
            assert!(
                ortho_err < tol,
                "batched QR Q^T Q != I at {m}x{n} b={b}: err={ortho_err:e}"
            );

            // Extract upper-trapezoidal R (m x n)
            let mut rb = vec![0.0; m * n];
            for j in 0..n {
                for i in 0..=j.min(m - 1) {
                    rb[i + j * m] = qr_host[b * m * n + i + j * m];
                }
            }
            let recon = matmul_col_major(qb, &rb, m, n, m);
            let ab = &a_host[b * m * n..(b + 1) * m * n];
            let recon_err = frob_diff(&recon, ab) / frob_norm(ab).max(1.0);
            assert!(
                recon_err < tol,
                "batched QR Q*R != A at {m}x{n} b={b}: err={recon_err:e}"
            );
        }

        // 2. Check all 4 ormqr Side x Transpose modes on representative shape (m=16,n=8 and m=48,n=20)
        if m == 16 || m == 48 {
            // Left Trans: Q^T * (Q * C) == C
            let mut c_dev =
                BatchedDenseMatrix::from_col_major(client, batch, m, nrhs, &b_f).unwrap();
            ormqr_strided_batched(
                client,
                Side::Left,
                Transpose::NoTrans,
                &qr_dev,
                &tau,
                &mut c_dev,
            )
            .unwrap();
            ormqr_strided_batched(
                client,
                Side::Left,
                Transpose::Trans,
                &qr_dev,
                &tau,
                &mut c_dev,
            )
            .unwrap();
            let c_rt = c_dev.to_col_major_vec(client).unwrap();
            let err_l = rel_err(&c_rt, &b_f);
            assert!(err_l < tol, "ormqr Left roundtrip {m}x{n}: err={err_l:e}");

            // Right NoTrans + Right Trans: (D * Q) * Q^T == D  (D is nrhs x m)
            let d_f: Vec<F> = (0..(batch * nrhs * m))
                .map(|k| F::from_f64_lossy(det_val(k as u64 * 61 + 13)))
                .collect();
            let mut d_dev =
                BatchedDenseMatrix::from_col_major(client, batch, nrhs, m, &d_f).unwrap();
            ormqr_strided_batched(
                client,
                Side::Right,
                Transpose::NoTrans,
                &qr_dev,
                &tau,
                &mut d_dev,
            )
            .unwrap();
            ormqr_strided_batched(
                client,
                Side::Right,
                Transpose::Trans,
                &qr_dev,
                &tau,
                &mut d_dev,
            )
            .unwrap();
            let d_rt = d_dev.to_col_major_vec(client).unwrap();
            let err_r = rel_err(&d_rt, &d_f);
            assert!(err_r < tol, "ormqr Right roundtrip {m}x{n}: err={err_r:e}");
        }

        // 3. qr_solve_strided_batched: check A_b^T (A_b X_b - B_b) = 0 (and A_b X_b = B_b if m == n)
        let mut a_dev = BatchedDenseMatrix::from_col_major(client, batch, m, n, &a_f).unwrap();
        let b_dev = BatchedDenseMatrix::from_col_major(client, batch, m, nrhs, &b_f).unwrap();
        let x_dev = qr_solve_strided_batched(client, &mut a_dev, &b_dev).unwrap();
        let x_host: Vec<f64> = x_dev
            .to_col_major_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();

        for b in 0..batch {
            let ab = &a_host[b * m * n..(b + 1) * m * n];
            let bb = &b_host[b * m * nrhs..(b + 1) * m * nrhs];
            let xb = &x_host[b * n * nrhs..(b + 1) * n * nrhs];
            let ax = matmul_col_major(ab, xb, m, nrhs, n);
            if m == n {
                let err = frob_diff(&ax, bb) / frob_norm(bb).max(1.0);
                assert!(
                    err < tol,
                    "qr_solve_strided_batched square {m}x{n} b={b}: err={err:e}"
                );
            } else {
                let r: Vec<f64> = ax.iter().zip(bb.iter()).map(|(&u, &v)| u - v).collect();
                let at = transpose_col_major(ab, m, n);
                let atr = matmul_col_major(&at, &r, n, nrhs, m);
                let opt = frob_norm(&atr) / (frob_norm(ab) * frob_norm(bb).max(1.0));
                assert!(
                    opt < tol,
                    "qr_solve_strided_batched LS {m}x{n} b={b}: normal-eq opt={opt:e}"
                );
            }
        }
    }
}

// ============================================================================
// 4. COLAMD Ordering & Sparse Direct Unsymmetric LU (SparseLu)
// ============================================================================

fn solve_via_direct_trait<R: Runtime, F: Float + CubeElement, S: DirectSolver<R, F>>(
    solver: &mut S,
    client: &ComputeClient<R>,
    b: &DeviceVec<R, F>,
    x: &mut DeviceVec<R, F>,
) {
    solver.solve(client, b, x).expect("DirectSolver::solve");
}

fn test_sparse_lu<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-10 } else { 5e-3 };

    // 4a. Direct check of colamd_order on a rectangular matrix
    {
        let (m, n, rp, ci, _) = build_rect_grid_ls(6, 5);
        let perm = colamd_order(m, n, &rp, &ci);
        assert_eq!(perm.len(), n);
        let mut seen = vec![false; n];
        for &p in &perm {
            assert!(p < n && !seen[p], "colamd_order returned invalid perm");
            seen[p] = true;
        }
    }

    // 4b. Nonsymmetric 2D convection-diffusion across all orderings + large-supernode path (30x30)
    //     and 3D convection-diffusion (8x8x8).
    struct LuCase {
        label: &'static str,
        n: usize,
        rp: Vec<i32>,
        ci: Vec<i32>,
        vals_f64: Vec<f64>,
        orderings: Vec<Ordering>,
    }
    let cases = {
        let (n1, rp1, ci1, v1) = build_convdiff_2d(12, 12, 0.85, -0.65);
        let (n2, rp2, ci2, v2) = build_convdiff_2d(30, 30, 0.75, 0.55); // triggers large supernodes (ncols > 32)
        let (n3, rp3, ci3, v3) = build_convdiff_3d(8, 8, 8);
        vec![
            LuCase {
                label: "2d_12x12",
                n: n1,
                rp: rp1,
                ci: ci1,
                vals_f64: v1,
                orderings: vec![
                    Ordering::Colamd,
                    Ordering::Amd,
                    Ordering::NestedDissection,
                    Ordering::Natural,
                ],
            },
            LuCase {
                label: "2d_30x30_large",
                n: n2,
                rp: rp2,
                ci: ci2,
                vals_f64: v2,
                orderings: vec![Ordering::Amd, Ordering::NestedDissection],
            },
            LuCase {
                label: "3d_8x8x8",
                n: n3,
                rp: rp3,
                ci: ci3,
                vals_f64: v3,
                orderings: vec![Ordering::Amd],
            },
        ]
    };

    for LuCase {
        label,
        n,
        rp,
        ci,
        vals_f64,
        orderings,
    } in &cases
    {
        let n = *n;
        let vals_f: Vec<F> = vals_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let a_dev = CsrMatrix::from_host(client, n, n, rp, ci, &vals_f).unwrap();

        let x_true_f64: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 73 + 11)).collect();
        let b_notrans_f64 = csr_matvec_host(n, rp, ci, vals_f64, &x_true_f64);
        let b_trans_f64 = csr_matvec_trans_host(n, n, rp, ci, vals_f64, &x_true_f64);

        let b_nt_dev = DeviceVec::from_slice(
            client,
            &b_notrans_f64
                .iter()
                .map(|&v| F::from_f64_lossy(v))
                .collect::<Vec<_>>(),
        );
        let b_t_dev = DeviceVec::from_slice(
            client,
            &b_trans_f64
                .iter()
                .map(|&v| F::from_f64_lossy(v))
                .collect::<Vec<_>>(),
        );
        let x_true_f: Vec<F> = x_true_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();

        for ord in orderings {
            let mut solver = SparseLu::<R, F>::analyze_csr(client, &a_dev, ord.clone())
                .unwrap_or_else(|e| panic!("SparseLu::analyze_csr {label} {ord:?}: {e}"));
            assert_eq!(solver.symbolic().matched_count(), n);

            // Verify calling solve before factorize returns NotFactorized
            let mut x_dev = DeviceVec::zeros(client, n);
            let pre_err = solver.solve(client, &b_nt_dev, &mut x_dev);
            assert!(matches!(pre_err, Err(LibreSparseError::NotFactorized(_))));

            solver
                .factorize(client, &a_dev)
                .unwrap_or_else(|e| panic!("SparseLu::factorize {label} {ord:?}: {e}"));

            // Single-RHS NoTrans via DirectSolver trait
            solve_via_direct_trait(&mut solver, client, &b_nt_dev, &mut x_dev);
            let x_got = x_dev.to_vec(client).unwrap();
            let err_nt = rel_err(&x_got, &x_true_f);
            assert!(
                err_nt < tol,
                "SparseLu {label} {ord:?} NoTrans err={err_nt:e} (tol={tol:e})"
            );

            // Single-RHS Trans
            solver
                .solve_op(client, Transpose::Trans, &b_t_dev, &mut x_dev)
                .unwrap();
            let x_got_t = x_dev.to_vec(client).unwrap();
            let err_t = rel_err(&x_got_t, &x_true_f);
            assert!(
                err_t < tol,
                "SparseLu {label} {ord:?} Trans err={err_t:e} (tol={tol:e})"
            );

            // Multi-RHS (nrhs = 4) for both NoTrans and Trans
            let nrhs = 4usize;
            let mut x_mat_true = vec![0.0f64; n * nrhs];
            let mut b_mat_nt = vec![0.0f64; n * nrhs];
            let mut b_mat_t = vec![0.0f64; n * nrhs];
            for col in 0..nrhs {
                let xc: Vec<f64> = (0..n)
                    .map(|i| det_val((col as u64) * 5003 + (i as u64) * 37 + 19))
                    .collect();
                let b_nt = csr_matvec_host(n, rp, ci, vals_f64, &xc);
                let b_tr = csr_matvec_trans_host(n, n, rp, ci, vals_f64, &xc);
                for i in 0..n {
                    x_mat_true[i + col * n] = xc[i];
                    b_mat_nt[i + col * n] = b_nt[i];
                    b_mat_t[i + col * n] = b_tr[i];
                }
            }
            let x_mat_true_f: Vec<F> = x_mat_true.iter().map(|&v| F::from_f64_lossy(v)).collect();
            let b_mat_nt_dev = DenseMatrix::from_col_major(
                client,
                n,
                nrhs,
                &b_mat_nt.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let b_mat_t_dev = DenseMatrix::from_col_major(
                client,
                n,
                nrhs,
                &b_mat_t.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
            )
            .unwrap();
            let mut x_mat_dev = DenseMatrix::zeros(client, n, nrhs);

            solver
                .solve_mat(client, &b_mat_nt_dev, &mut x_mat_dev)
                .unwrap();
            let err_mnt = rel_err(&x_mat_dev.to_col_major_vec(client).unwrap(), &x_mat_true_f);
            assert!(
                err_mnt < tol,
                "SparseLu {label} {ord:?} multi-RHS NoTrans err={err_mnt:e}"
            );

            solver
                .solve_mat_op(client, Transpose::Trans, &b_mat_t_dev, &mut x_mat_dev)
                .unwrap();
            let err_mt = rel_err(&x_mat_dev.to_col_major_vec(client).unwrap(), &x_mat_true_f);
            assert!(
                err_mt < tol,
                "SparseLu {label} {ord:?} multi-RHS Trans err={err_mt:e}"
            );
        }
    }

    // 4c. Zero-diagonal row-permuted matrix requiring Hopcroft-Karp matching!
    //     Take 2D 10x10 convdiff and cyclically shift every row by +1 so diagonal is identically 0.
    {
        let (n, rp_orig, ci_orig, v_orig) = build_convdiff_2d(10, 10, 0.4, -0.3);
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::with_capacity(ci_orig.len());
        let mut vals = Vec::with_capacity(v_orig.len());
        rp.push(0);
        for new_r in 0..n {
            // Original row `(new_r + 3) % n` placed at `new_r` (no diagonal self-loop!)
            let old_r = (new_r + 3) % n;
            for k in (rp_orig[old_r] as usize)..(rp_orig[old_r + 1] as usize) {
                ci.push(ci_orig[k]);
                vals.push(v_orig[k]);
            }
            rp.push(ci.len() as i32);
        }
        let vals_f: Vec<F> = vals.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let a_dev = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals_f).unwrap();

        let x_true: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 193 + 5)).collect();
        let b_host = csr_matvec_host(n, &rp, &ci, &vals, &x_true);
        let b_dev = DeviceVec::from_slice(
            client,
            &b_host.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        let mut x_dev = DeviceVec::zeros(client, n);

        let mut solver = SparseLu::<R, F>::analyze_csr(client, &a_dev, Ordering::Colamd).unwrap();
        assert_eq!(solver.symbolic().matched_count(), n);
        solver.factorize(client, &a_dev).unwrap();
        solver.solve(client, &b_dev, &mut x_dev).unwrap();
        let err = rel_err(
            &x_dev.to_vec(client).unwrap(),
            &x_true.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        assert!(
            err < tol,
            "SparseLu zero-diagonal Hopcroft-Karp solve err={err:e}"
        );

        // Refactorize with updated values (scaled by 2.5 + shifted entries)
        let vals2: Vec<f64> = vals.iter().enumerate().map(|(k, &v)| v * (1.5 + 0.01 * ((k % 7) as f64))).collect();
        let vals2_f: Vec<F> = vals2.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let mut a_dev_mut = a_dev;
        a_dev_mut.update_values(client, &vals2_f).unwrap();
        let b2_host = csr_matvec_host(n, &rp, &ci, &vals2, &x_true);
        let b2_dev = DeviceVec::from_slice(
            client,
            &b2_host.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        solver.factorize(client, &a_dev_mut).unwrap();
        solver.solve(client, &b2_dev, &mut x_dev).unwrap();
        let err2 = rel_err(
            &x_dev.to_vec(client).unwrap(),
            &x_true.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        assert!(err2 < tol, "SparseLu refactorize err={err2:e}");
    }

    // 4d. Singular matrix detection & static pivot_perturbation recovery
    {
        // 4x4 diagonal matrix with a zero on diagonal (2, 2)
        let rp = [0i32, 1, 2, 3, 4];
        let ci = [0i32, 1, 2, 3];
        let vals = [
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(3.0),
            F::from_f64_lossy(0.0),
            F::from_f64_lossy(5.0),
        ];
        let a_sing = CsrMatrix::from_host(client, 4, 4, &rp, &ci, &vals).unwrap();

        let mut solver = SparseLu::<R, F>::analyze_csr(client, &a_sing, Ordering::Natural).unwrap();
        let fac_res = solver.factorize(client, &a_sing);
        assert!(
            matches!(fac_res, Err(LibreSparseError::SingularMatrix { .. })),
            "expected SingularMatrix for zero diagonal, got {fac_res:?}"
        );

        let cfg = SparseLuConfig {
            ordering: Ordering::Natural,
            pivot_perturbation: 1e-4,
            ..SparseLuConfig::default()
        };
        let mut solver_pert = SparseLu::<R, F>::analyze_csr_with_config(client, &a_sing, &cfg).unwrap();
        solver_pert
            .factorize(client, &a_sing)
            .expect("pivot_perturbation should prevent exact singularity");
        let b = DeviceVec::from_slice(
            client,
            &[
                F::from_f64_lossy(2.0),
                F::from_f64_lossy(6.0),
                F::from_f64_lossy(0.0),
                F::from_f64_lossy(10.0),
            ],
        );
        let mut x = DeviceVec::zeros(client, 4);
        solver_pert.solve(client, &b, &mut x).unwrap();
        let xh: Vec<f64> = x
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(|v| v.to_f64_val())
            .collect();
        assert!((xh[0] - 1.0).abs() < 1e-3 && (xh[1] - 2.0).abs() < 1e-3 && (xh[3] - 2.0).abs() < 1e-3);
    }
}

// ============================================================================
// 5. Sparse Direct Multifrontal Householder QR (SparseQr)
// ============================================================================

fn test_sparse_qr<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-9 } else { 5e-3 };

    // 5a. Overdetermined rectangular least squares:
    //     - 6x5 grid (m=109, n=30): exercises small SMEM fronts
    //     - 14x14 grid (m=731, n=196): triggers large fronts (h > 32 || w > 32) exercising Tier-2 geqrf/ormqr!
    for &(nx, ny, ords) in &[
        (
            6usize,
            5usize,
            &[
                Ordering::Colamd,
                Ordering::Amd,
                Ordering::NestedDissection,
                Ordering::Natural,
            ][..],
        ),
        (14, 14, &[Ordering::Colamd, Ordering::NestedDissection][..]),
    ] {
        let (m, n, rp, ci, vals_f64) = build_rect_grid_ls(nx, ny);
        let vals_f: Vec<F> = vals_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let a_dev = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals_f).unwrap();
        let a_frob = vals_f64.iter().map(|&v| v * v).sum::<f64>().sqrt();

        // Consistent RHS b_exact = A * x_true, and inconsistent RHS b_ls = A * x_true + noise
        let x_true: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 101 + 7)).collect();
        let b_exact = csr_matvec_host(m, &rp, &ci, &vals_f64, &x_true);
        let b_ls: Vec<f64> = b_exact
            .iter()
            .enumerate()
            .map(|(i, &v)| v + 0.5 * det_val(i as u64 * 257 + 33))
            .collect();

        let b_exact_dev = DeviceVec::from_slice(
            client,
            &b_exact.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        let b_ls_dev = DeviceVec::from_slice(
            client,
            &b_ls.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        let x_true_f: Vec<F> = x_true.iter().map(|&v| F::from_f64_lossy(v)).collect();

        for ord in ords {
            let mut qr = SparseQr::<R, F>::analyze_csr(client, &a_dev, ord.clone())
                .unwrap_or_else(|e| panic!("SparseQr::analyze_csr {nx}x{ny} {ord:?}: {e}"));
            if nx == 14 {
                assert!(
                    qr.symbolic().max_front_height() > 32 || qr.symbolic().max_front_width() > 32,
                    "expected large fronts on 14x14 grid to exercise Tier-2 QR path"
                );
            }
            qr.factorize(client, &a_dev)
                .unwrap_or_else(|e| panic!("SparseQr::factorize {nx}x{ny} {ord:?}: {e}"));

            // Consistent solve recovers x_true exactly
            let mut x_dev = DeviceVec::zeros(client, n);
            qr.solve_ls(client, &b_exact_dev, &mut x_dev).unwrap();
            let err_exact = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
            assert!(
                err_exact < tol,
                "SparseQr consistent {nx}x{ny} {ord:?} err={err_exact:e} (tol={tol:e})"
            );

            // Inconsistent least-squares solve satisfies normal-equation optimality A^T (A x - b) = 0
            qr.solve_ls(client, &b_ls_dev, &mut x_dev).unwrap();
            let x_ls: Vec<f64> = x_dev
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let ax = csr_matvec_host(m, &rp, &ci, &vals_f64, &x_ls);
            let r: Vec<f64> = ax.iter().zip(b_ls.iter()).map(|(&u, &v)| u - v).collect();
            let atr = csr_matvec_trans_host(m, n, &rp, &ci, &vals_f64, &r);
            let opt = frob_norm(&atr) / (a_frob * frob_norm(&b_ls).max(1.0));
            assert!(
                opt < tol,
                "SparseQr LS normal-eq {nx}x{ny} {ord:?} opt={opt:e} (tol={tol:e})"
            );

            // Multi-RHS least-squares (nrhs = 3)
            let nrhs = 3usize;
            let mut b_mat_host = vec![0.0; m * nrhs];
            for col in 0..nrhs {
                for i in 0..m {
                    b_mat_host[i + col * m] =
                        det_val((col as u64) * 9001 + (i as u64) * 43 + 17);
                }
            }
            let b_mat_dev = DenseMatrix::from_col_major(
                client,
                m,
                nrhs,
                &b_mat_host
                    .iter()
                    .map(|&v| F::from_f64_lossy(v))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let mut x_mat_dev = DenseMatrix::zeros(client, n, nrhs);
            qr.solve_ls_mat(client, &b_mat_dev, &mut x_mat_dev).unwrap();
            let x_mat_host: Vec<f64> = x_mat_dev
                .to_col_major_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            for col in 0..nrhs {
                let xc = &x_mat_host[col * n..(col + 1) * n];
                let bc = &b_mat_host[col * m..(col + 1) * m];
                let axc = csr_matvec_host(m, &rp, &ci, &vals_f64, xc);
                let rc: Vec<f64> = axc.iter().zip(bc.iter()).map(|(&u, &v)| u - v).collect();
                let atrc = csr_matvec_trans_host(m, n, &rp, &ci, &vals_f64, &rc);
                let opt_c = frob_norm(&atrc) / (a_frob * frob_norm(bc).max(1.0));
                assert!(
                    opt_c < tol,
                    "SparseQr solve_ls_mat {nx}x{ny} {ord:?} col={col} opt={opt_c:e}"
                );
            }

            // Test apply_qt + apply_q orthogonality (Q_1^T Q_1 = I_n) and projection on small 6x5
            if nx == 6 && matches!(ord, Ordering::Colamd) {
                let mut eye_n = vec![F::from_f64_lossy(0.0); n * n];
                for i in 0..n {
                    eye_n[i + i * n] = F::from_f64_lossy(1.0);
                }
                let eye_n_dev = DenseMatrix::from_col_major(client, n, n, &eye_n).unwrap();
                let q1_dev = qr.apply_q_mat(client, &eye_n_dev).unwrap();
                let qtq_dev = qr.apply_qt_mat(client, &q1_dev).unwrap();
                let qtq_host = qtq_dev.to_col_major_vec(client).unwrap();
                let ortho_err = rel_err(&qtq_host, &eye_n);
                assert!(
                    ortho_err < tol,
                    "SparseQr Q_1^T Q_1 != I_n: err={ortho_err:e}"
                );

                // Also verify step-by-step apply_qt + solve_r matches solve_ls
                let c_vec = qr.apply_qt(client, &b_exact_dev).unwrap();
                let mut x_step = DeviceVec::zeros(client, n);
                qr.solve_r(client, &c_vec, &mut x_step).unwrap();
                let step_err = rel_err(&x_step.to_vec(client).unwrap(), &x_true_f);
                assert!(step_err < tol, "SparseQr apply_qt+solve_r err={step_err:e}");

                // Verify Q_1 (Q_1^T b_exact) == b_exact (since b_exact is in range(A) = range(Q_1))
                let proj = qr.apply_q(client, &c_vec).unwrap();
                let proj_err = rel_err(
                    &proj.to_vec(client).unwrap(),
                    &b_exact.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
                );
                assert!(proj_err < tol, "SparseQr Q_1 Q_1^T b_exact != b_exact: err={proj_err:e}");
            }
        }
    }

    // 5b. Square nonsymmetric system via SparseQr + DirectSolver trait + refactorize
    {
        let (n, rp, ci, vals_f64) = build_convdiff_2d(10, 10, 0.9, -0.5);
        let vals_f: Vec<F> = vals_f64.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let mut a_dev = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals_f).unwrap();
        let x_true: Vec<f64> = (0..n).map(|i| det_val(i as u64 * 149 + 23)).collect();
        let b_host = csr_matvec_host(n, &rp, &ci, &vals_f64, &x_true);
        let b_dev = DeviceVec::from_slice(
            client,
            &b_host.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        let mut x_dev = DeviceVec::zeros(client, n);

        let mut qr = SparseQr::<R, F>::analyze_csr(client, &a_dev, Ordering::Colamd).unwrap();
        qr.factorize(client, &a_dev).unwrap();
        solve_via_direct_trait(&mut qr, client, &b_dev, &mut x_dev);
        let x_true_f: Vec<F> = x_true.iter().map(|&v| F::from_f64_lossy(v)).collect();
        let err = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
        assert!(err < tol, "SparseQr square DirectSolver err={err:e}");

        // Refactorize with updated values
        let vals2: Vec<f64> = vals_f64.iter().map(|&v| v * 1.75).collect();
        let vals2_f: Vec<F> = vals2.iter().map(|&v| F::from_f64_lossy(v)).collect();
        a_dev.update_values(client, &vals2_f).unwrap();
        let b2 = csr_matvec_host(n, &rp, &ci, &vals2, &x_true);
        let b2_dev = DeviceVec::from_slice(
            client,
            &b2.iter().map(|&v| F::from_f64_lossy(v)).collect::<Vec<_>>(),
        );
        qr.factorize(client, &a_dev).unwrap();
        qr.solve_ls(client, &b2_dev, &mut x_dev).unwrap();
        let err2 = rel_err(&x_dev.to_vec(client).unwrap(), &x_true_f);
        assert!(err2 < tol, "SparseQr refactorize err={err2:e}");
    }

    // 5c. Rank-deficient rectangular matrix returns SingularMatrix on solve_r / solve_ls
    {
        // 4x3 matrix with column 1 identically zero (via zero value)
        let rp = [0i32, 2, 4, 5, 6];
        let ci = [0i32, 1, 1, 2, 0, 2];
        let vals = [
            F::from_f64_lossy(1.0),
            F::from_f64_lossy(0.0),
            F::from_f64_lossy(0.0),
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(3.0),
            F::from_f64_lossy(4.0),
        ];
        let a_rd = CsrMatrix::from_host(client, 4, 3, &rp, &ci, &vals).unwrap();
        let mut qr = SparseQr::<R, F>::analyze_csr(client, &a_rd, Ordering::Natural).unwrap();
        qr.factorize(client, &a_rd).unwrap();
        let b = DeviceVec::from_slice(
            client,
            &[
                F::from_f64_lossy(1.0),
                F::from_f64_lossy(2.0),
                F::from_f64_lossy(3.0),
                F::from_f64_lossy(4.0),
            ],
        );
        let mut x = DeviceVec::zeros(client, 3);
        let res = qr.solve_ls(client, &b, &mut x);
        assert!(
            matches!(res, Err(LibreSparseError::SingularMatrix { .. })),
            "expected SingularMatrix for rank-deficient SparseQr, got {res:?}"
        );
    }
}

fn run_tier6_suite<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    test_sygvd::<R, F>(client);
    test_batched_lu::<R, F>(client);
    test_batched_qr::<R, F>(client);
    test_sparse_lu::<R, F>(client);
    test_sparse_qr::<R, F>(client);
}

#[cfg(feature = "cuda")]
mod cuda_tests {
    use cubecl::cuda::{CudaDevice, CudaRuntime};

    use super::*;

    #[test]
    fn tier6_cuda_f32() {
        let client = CudaRuntime::client(&CudaDevice::default());
        run_tier6_suite::<CudaRuntime, f32>(&client);
    }

    #[test]
    fn tier6_cuda_f64() {
        let client = CudaRuntime::client(&CudaDevice::default());
        run_tier6_suite::<CudaRuntime, f64>(&client);
    }
}

#[cfg(feature = "wgpu")]
mod wgpu_tests {
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    use super::*;

    #[test]
    fn tier6_wgpu_f32() {
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_tier6_suite::<WgpuRuntime, f32>(&client);
    }

    #[cfg(feature = "wgpu-spirv")]
    #[test]
    fn tier6_wgpu_spirv_f64() {
        let client = WgpuRuntime::client(&WgpuDevice::default());
        run_tier6_suite::<WgpuRuntime, f64>(&client);
    }
}
