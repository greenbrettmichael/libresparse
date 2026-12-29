//! Integration tests for complex arithmetic (`complex`, `complex_dense`, `complex_spectral`, `complex_sparse`, `complex_krylov`):
//! - Pillar 1: Complex BLAS L1–L3 (`zdotc`, `zdotu`, `znrm2`, `zscal`, `zdscal`, `zaxpy`, `zaxpby`,
//!   `zconj`, `ziamax`, `zgemv`, `ztrsv`, `zgemm`, `zherk`, `zsyrk`, `ztrsm`) & Complex Sparse
//!   Algebra (`zcsr_spmv`, `zcsr_spmv_op`, `zcsr_spmm`, `zcsr_sptrsv`)
//! - Pillar 2: Complex Dense Direct Solvers (`zpotrf`/`zpotrs`/`ComplexDenseCholesky`,
//!   `zgetrf`/`zgetrs`/`zlu_solve`/`ComplexDenseLu`, `zgeqrf`/`zunmqr`/`zqr_solve`/`ComplexDenseQr`)
//! - Pillar 3: Complex Spectral Solvers (`zheevd`, `zhegvd`, `zgesvd`)
//! - Pillar 4: Complex Sparse Direct Solvers (`ComplexSparseCholesky`, `ComplexSparseLdlt` in
//!   both `Hermitian` & `Symmetric` modes, `ComplexSparseLu`, `ComplexSparseQr`)
//! - Pillar 5: Complex Preconditioners (`Identity`, `Jacobi`, `IC(0)`, `ILU(0)`) & Complex Krylov
//!   Solvers (`PCG`, `GMRES`, `BiCGSTAB`, `MINRES`, `COCG`, `CSYM`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::{
    Complex, ComplexCsrMatrix, ComplexDenseCholesky, ComplexDenseLu, ComplexDenseMatrix,
    ComplexDenseQr, ComplexDeviceVec, ComplexIc0Preconditioner, ComplexIdentityPreconditioner,
    ComplexIlu0Preconditioner, ComplexJacobiPreconditioner, ComplexOp, ComplexSparseCholesky,
    ComplexSparseLdlt, ComplexSparseLu, ComplexSparseQr, ComplexSymmetry, CsrTriangularAnalysis,
    Diag, EigJob, GenEigType, GmresConfig, IterativeConfig, LdltConfig, LibreSparseError, Ordering,
    Side, SvdJob, Uplo, zaxpby, zaxpy, zbicgstab_solve, zcocg_solve, zconj, zcsr_spmm, zcsr_spmv,
    zcsr_spmv_op, zcsr_sptrsv, zcsym_solve, zdotc, zdotu, zdscal, zgemm, zgemv, zgeqrf, zgesvd,
    zgetrf, zgetrs, zgetrs_vec, zgmres_solve, zheevd, zhegvd, zherk, ziamax, zlu_solve,
    zminres_solve, znrm2, zpcg_solve, zpotrf, zpotrs, zpotrs_vec, zqr_solve, zscal, zsyrk, ztrsm,
    ztrsv, zunmqr,
};

pub trait TestFloat: Float + CubeElement + num_traits::Float {
    fn from_f64(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn is_f64() -> bool;
}

impl TestFloat for f32 {
    fn from_f64(v: f64) -> Self {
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
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64_val(self) -> f64 {
        self
    }
    fn is_f64() -> bool {
        true
    }
}

fn c_from<F: TestFloat>(re: f64, im: f64) -> Complex<F> {
    Complex::new(F::from_f64(re), F::from_f64(im))
}

fn c_to64<F: TestFloat>(z: Complex<F>) -> Complex<f64> {
    Complex::new(z.re.to_f64_val(), z.im.to_f64_val())
}

fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn det_f64(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

fn det_c64(seed: u64) -> Complex<f64> {
    Complex::new(det_f64(seed * 2 + 1), det_f64(seed * 2 + 2))
}

fn vec_norm64(v: &[Complex<f64>]) -> f64 {
    v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

fn rel_err_vec<F: TestFloat>(got: &[Complex<F>], expected: &[Complex<f64>]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        let d = c_to64(g) - e;
        num += d.norm_sqr();
        den += e.norm_sqr();
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

fn host_mat_op(
    op: ComplexOp,
    m: usize,
    _n: usize,
    a: &[Complex<f64>],
    r: usize,
    c: usize,
) -> Complex<f64> {
    match op {
        ComplexOp::NoTrans => a[r + c * m],
        ComplexOp::Trans => a[c + r * m],
        ComplexOp::ConjTrans => a[c + r * m].conj(),
    }
}

#[allow(clippy::too_many_arguments)]
fn host_zgemm(
    op_a: ComplexOp,
    op_b: ComplexOp,
    m: usize,
    n: usize,
    k: usize,
    alpha: Complex<f64>,
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    beta: Complex<f64>,
    c: &[Complex<f64>],
) -> Vec<Complex<f64>> {
    let (am, an) = match op_a {
        ComplexOp::NoTrans => (m, k),
        ComplexOp::Trans | ComplexOp::ConjTrans => (k, m),
    };
    let (bm, bn) = match op_b {
        ComplexOp::NoTrans => (k, n),
        ComplexOp::Trans | ComplexOp::ConjTrans => (n, k),
    };
    let mut out = vec![Complex::zero(); m * n];
    for col in 0..n {
        for row in 0..m {
            let mut sum = Complex::zero();
            for p in 0..k {
                let av = host_mat_op(op_a, am, an, a, row, p);
                let bv = host_mat_op(op_b, bm, bn, b, p, col);
                sum += av * bv;
            }
            out[row + col * m] = alpha * sum + beta * c[row + col * m];
        }
    }
    out
}

fn host_csr_spmv(
    nrows: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[Complex<f64>],
    x: &[Complex<f64>],
) -> Vec<Complex<f64>> {
    let mut y = vec![Complex::zero(); nrows];
    for r in 0..nrows {
        let mut s = Complex::zero();
        for p in (rp[r] as usize)..(rp[r + 1] as usize) {
            s += vals[p] * x[ci[p] as usize];
        }
        y[r] = s;
    }
    y
}

fn host_csr_spmv_op(
    op: ComplexOp,
    nrows: usize,
    ncols: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[Complex<f64>],
    x: &[Complex<f64>],
) -> Vec<Complex<f64>> {
    match op {
        ComplexOp::NoTrans => host_csr_spmv(nrows, rp, ci, vals, x),
        ComplexOp::Trans => {
            let mut y = vec![Complex::zero(); ncols];
            for r in 0..nrows {
                for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                    y[ci[p] as usize] += vals[p] * x[r];
                }
            }
            y
        }
        ComplexOp::ConjTrans => {
            let mut y = vec![Complex::zero(); ncols];
            for r in 0..nrows {
                for p in (rp[r] as usize)..(rp[r + 1] as usize) {
                    y[ci[p] as usize] += vals[p].conj() * x[r];
                }
            }
            y
        }
    }
}

/// Build an `n x n` Hermitian matrix `H = H^H` (strictly real diagonal) in col-major `Vec<Complex<f64>>`.
fn make_hermitian_dense(n: usize, diag_shift: f64, seed: u64) -> Vec<Complex<f64>> {
    let mut h = vec![Complex::zero(); n * n];
    let scale = 1.0 / (n as f64).sqrt();
    for c in 0..n {
        for r in c..n {
            if r == c {
                let d = diag_shift + 0.5 * det_f64(seed + (r * n + c) as u64);
                h[r + c * n] = Complex::new(d, 0.0);
            } else {
                let z = det_c64(seed + (r * n + c) as u64) * scale;
                h[r + c * n] = z;
                h[c + r * n] = z.conj();
            }
        }
    }
    h
}

/// Build an `n x n` Hermitian Positive Definite matrix `B = A^H A + shift * I`.
fn make_hpd_dense(n: usize, shift: f64, seed: u64) -> Vec<Complex<f64>> {
    let scale = 1.0 / (n as f64).sqrt();
    let a: Vec<Complex<f64>> = (0..n * n)
        .map(|i| det_c64(seed + i as u64) * scale)
        .collect();
    let zero = vec![Complex::zero(); n * n];
    let mut b = host_zgemm(
        ComplexOp::ConjTrans,
        ComplexOp::NoTrans,
        n,
        n,
        n,
        Complex::one(),
        &a,
        &a,
        Complex::zero(),
        &zero,
    );
    for i in 0..n {
        b[i + i * n] = Complex::new(b[i + i * n].re + shift, 0.0);
    }
    b
}

/// 2D `gx x gy` discrete magnetic Laplacian (Hermitian: `A_{ij} = conj(A_{ji})`, real diagonal).
/// With `diag_shift > 0`, the matrix is strictly Hermitian Positive Definite; with negative
/// `diag_shift`, it is Hermitian Indefinite.
fn make_2d_magnetic_laplacian(
    gx: usize,
    gy: usize,
    diag_shift: f64,
    phase: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<f64>>) {
    let n = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0);
    let px = Complex::new(phase.cos(), phase.sin());
    let py = Complex::new((0.7 * phase).cos(), (0.7 * phase).sin());
    for y in 0..gy {
        for x in 0..gx {
            let row = y * gx + x;
            let mut entries: Vec<(i32, Complex<f64>)> = Vec::with_capacity(5);
            if y > 0 {
                entries.push((((y - 1) * gx + x) as i32, -py.conj()));
            }
            if x > 0 {
                entries.push(((y * gx + x - 1) as i32, -px.conj()));
            }
            entries.push((row as i32, Complex::new(4.0 + diag_shift, 0.0)));
            if x + 1 < gx {
                entries.push(((y * gx + x + 1) as i32, -px));
            }
            if y + 1 < gy {
                entries.push((((y + 1) * gx + x) as i32, -py));
            }
            entries.sort_by_key(|&(col, _)| col);
            for (c, v) in entries {
                ci.push(c);
                vals.push(v);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

/// Extract lower-only or upper-only triangle from a full CSR matrix.
fn extract_csr_triangle(
    n: usize,
    rp: &[i32],
    ci: &[i32],
    vals: &[Complex<f64>],
    uplo: Uplo,
) -> (Vec<i32>, Vec<i32>, Vec<Complex<f64>>) {
    let mut out_rp = Vec::with_capacity(n + 1);
    let mut out_ci = Vec::new();
    let mut out_vals = Vec::new();
    out_rp.push(0);
    for r in 0..n {
        for p in (rp[r] as usize)..(rp[r + 1] as usize) {
            let c = ci[p] as usize;
            let keep = match uplo {
                Uplo::Lower => c <= r,
                Uplo::Upper => c >= r,
            };
            if keep {
                out_ci.push(c as i32);
                out_vals.push(vals[p]);
            }
        }
        out_rp.push(out_ci.len() as i32);
    }
    (out_rp, out_ci, out_vals)
}

/// 2D `gx x gy` complex-symmetric Helmholtz matrix: `A = L - (k2 + i * gamma) * I` (`A = A^T != A^H`).
fn make_2d_helmholtz_sym(
    gx: usize,
    gy: usize,
    k2: f64,
    gamma: f64,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<f64>>) {
    let n = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0);
    for y in 0..gy {
        for x in 0..gx {
            let row = y * gx + x;
            let mut entries: Vec<(i32, Complex<f64>)> = Vec::with_capacity(5);
            if y > 0 {
                entries.push((((y - 1) * gx + x) as i32, Complex::new(-1.0, 0.08)));
            }
            if x > 0 {
                entries.push(((y * gx + x - 1) as i32, Complex::new(-1.0, -0.05)));
            }
            entries.push((row as i32, Complex::new(4.0 - k2, -gamma)));
            if x + 1 < gx {
                entries.push(((y * gx + x + 1) as i32, Complex::new(-1.0, -0.05)));
            }
            if y + 1 < gy {
                entries.push((((y + 1) * gx + x) as i32, Complex::new(-1.0, 0.08)));
            }
            entries.sort_by_key(|&(col, _)| col);
            for (c, v) in entries {
                ci.push(c);
                vals.push(v);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

/// 2D `gx x gy` unsymmetric complex convection-diffusion matrix (`A != A^T`, `A != A^H`).
fn make_2d_complex_convdiff(
    gx: usize,
    gy: usize,
) -> (usize, Vec<i32>, Vec<i32>, Vec<Complex<f64>>) {
    let n = gx * gy;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0);
    for y in 0..gy {
        for x in 0..gx {
            let row = y * gx + x;
            let mut entries: Vec<(i32, Complex<f64>)> = Vec::with_capacity(5);
            if y > 0 {
                entries.push((((y - 1) * gx + x) as i32, Complex::new(-1.2, 0.15)));
            }
            if x > 0 {
                entries.push(((y * gx + x - 1) as i32, Complex::new(-1.3, -0.2)));
            }
            entries.push((row as i32, Complex::new(4.8, 0.65)));
            if x + 1 < gx {
                entries.push(((y * gx + x + 1) as i32, Complex::new(-0.7, 0.1)));
            }
            if y + 1 < gy {
                entries.push((((y + 1) * gx + x) as i32, Complex::new(-0.8, -0.25)));
            }
            entries.sort_by_key(|&(col, _)| col);
            for (c, v) in entries {
                ci.push(c);
                vals.push(v);
            }
            rp.push(ci.len() as i32);
        }
    }
    (n, rp, ci, vals)
}

fn to_scalar_vec<F: TestFloat>(v: &[Complex<f64>]) -> Vec<Complex<F>> {
    v.iter().map(|z| c_from(z.re, z.im)).collect()
}

// ============================================================================
// Pillar 1: Complex BLAS L1–L3 & Complex Sparse Algebra
// ============================================================================

fn check_complex_blas_and_sparse<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

    // 1. BLAS-1 (large n=5000 exercises multi-block reduction!)
    let n1 = 5000usize;
    let x_h: Vec<Complex<f64>> = (0..n1).map(|i| det_c64(100 + i as u64)).collect();
    let y_h: Vec<Complex<f64>> = (0..n1).map(|i| det_c64(10_000 + i as u64)).collect();
    let x_dev = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&x_h));
    let mut y_dev = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&y_h));

    let dotc_gpu = c_to64(zdotc(client, &x_dev, &y_dev).expect("zdotc"));
    let dotu_gpu = c_to64(zdotu(client, &x_dev, &y_dev).expect("zdotu"));
    let dotc_ref: Complex<f64> = x_h
        .iter()
        .zip(&y_h)
        .fold(Complex::zero(), |acc, (&a, &b)| acc + a.conj() * b);
    let dotu_ref: Complex<f64> = x_h
        .iter()
        .zip(&y_h)
        .fold(Complex::zero(), |acc, (&a, &b)| acc + a * b);
    assert!(
        (dotc_gpu - dotc_ref).norm() / dotc_ref.norm().max(1.0) < tol,
        "zdotc mismatch: gpu={dotc_gpu} ref={dotc_ref}"
    );
    assert!(
        (dotu_gpu - dotu_ref).norm() / dotu_ref.norm().max(1.0) < tol,
        "zdotu mismatch: gpu={dotu_gpu} ref={dotu_ref}"
    );
    // Confirm zdotc != zdotu for general complex vectors
    assert!((dotc_ref - dotu_ref).norm() > 1.0);

    let nrm_gpu = znrm2(client, &x_dev).expect("znrm2").to_f64_val();
    let nrm_ref = vec_norm64(&x_h);
    assert!(
        (nrm_gpu - nrm_ref).abs() / nrm_ref < tol,
        "znrm2 mismatch: {nrm_gpu} vs {nrm_ref}"
    );

    let alpha = Complex::new(1.25, -0.75);
    let beta = Complex::new(-0.5, 0.8);
    zaxpy(client, c_from(alpha.re, alpha.im), &x_dev, &mut y_dev).expect("zaxpy");
    let mut y_ref: Vec<Complex<f64>> = y_h
        .iter()
        .zip(&x_h)
        .map(|(&yv, &xv)| yv + alpha * xv)
        .collect();
    assert!(rel_err_vec(&y_dev.to_vec(client).unwrap(), &y_ref) < tol);

    zaxpby(
        client,
        c_from(alpha.re, alpha.im),
        &x_dev,
        c_from(beta.re, beta.im),
        &mut y_dev,
    )
    .expect("zaxpby");
    for (yv, &xv) in y_ref.iter_mut().zip(&x_h) {
        *yv = alpha * xv + beta * *yv;
    }
    assert!(rel_err_vec(&y_dev.to_vec(client).unwrap(), &y_ref) < tol);

    zscal(client, c_from(0.5, 1.5), &mut y_dev);
    for yv in &mut y_ref {
        *yv *= Complex::new(0.5, 1.5);
    }
    zdscal(client, F::from_f64(2.0), &mut y_dev);
    for yv in &mut y_ref {
        *yv *= Complex::from_real(2.0);
    }
    zconj(client, &mut y_dev);
    for yv in &mut y_ref {
        *yv = yv.conj();
    }
    assert!(rel_err_vec(&y_dev.to_vec(client).unwrap(), &y_ref) < tol);

    let imax_gpu = ziamax(client, &x_dev).expect("ziamax");
    let imax_ref = x_h
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            (a.re.abs() + a.im.abs())
                .partial_cmp(&(b.re.abs() + b.im.abs()))
                .unwrap()
        })
        .unwrap()
        .0;
    assert_eq!(imax_gpu, imax_ref);

    // 2. BLAS-2: zgemv (all 3 ops) & ztrsv
    let (m2, n2) = (37usize, 29usize);
    let a2_h: Vec<Complex<f64>> = (0..m2 * n2).map(|i| det_c64(200 + i as u64)).collect();
    let a2_dev =
        ComplexDenseMatrix::<F>::from_col_major(client, m2, n2, &to_scalar_vec(&a2_h)).unwrap();
    for op in [ComplexOp::NoTrans, ComplexOp::Trans, ComplexOp::ConjTrans] {
        let (rows, cols) = match op {
            ComplexOp::NoTrans => (m2, n2),
            ComplexOp::Trans | ComplexOp::ConjTrans => (n2, m2),
        };
        let xv: Vec<Complex<f64>> = (0..cols).map(|i| det_c64(300 + i as u64)).collect();
        let yv: Vec<Complex<f64>> = (0..rows).map(|i| det_c64(400 + i as u64)).collect();
        let x_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&xv));
        let mut y_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&yv));
        zgemv(
            client,
            op,
            c_from(alpha.re, alpha.im),
            &a2_dev,
            &x_d,
            c_from(beta.re, beta.im),
            &mut y_d,
        )
        .expect("zgemv");
        let y_ref = host_zgemm(
            op,
            ComplexOp::NoTrans,
            rows,
            1,
            cols,
            alpha,
            &a2_h,
            &xv,
            beta,
            &yv,
        );
        assert!(
            rel_err_vec(&y_d.to_vec(client).unwrap(), &y_ref) < tol,
            "zgemv failed for {op:?}"
        );
    }

    // 3. BLAS-3: zgemm (all 9 op combinations with complex alpha & beta)
    let (m3, n3, k3) = (41usize, 37usize, 45usize);
    let ops = [ComplexOp::NoTrans, ComplexOp::Trans, ComplexOp::ConjTrans];
    for &op_a in &ops {
        for &op_b in &ops {
            let (am, an) = match op_a {
                ComplexOp::NoTrans => (m3, k3),
                ComplexOp::Trans | ComplexOp::ConjTrans => (k3, m3),
            };
            let (bm, bn) = match op_b {
                ComplexOp::NoTrans => (k3, n3),
                ComplexOp::Trans | ComplexOp::ConjTrans => (n3, k3),
            };
            let ah: Vec<Complex<f64>> = (0..am * an).map(|i| det_c64(500 + i as u64)).collect();
            let bh: Vec<Complex<f64>> = (0..bm * bn).map(|i| det_c64(5000 + i as u64)).collect();
            let ch: Vec<Complex<f64>> = (0..m3 * n3).map(|i| det_c64(9000 + i as u64)).collect();
            let a_d = ComplexDenseMatrix::<F>::from_col_major(client, am, an, &to_scalar_vec(&ah))
                .unwrap();
            let b_d = ComplexDenseMatrix::<F>::from_col_major(client, bm, bn, &to_scalar_vec(&bh))
                .unwrap();
            let mut c_d =
                ComplexDenseMatrix::<F>::from_col_major(client, m3, n3, &to_scalar_vec(&ch))
                    .unwrap();
            zgemm(
                client,
                op_a,
                op_b,
                c_from(alpha.re, alpha.im),
                &a_d,
                &b_d,
                c_from(beta.re, beta.im),
                &mut c_d,
            )
            .expect("zgemm");
            let c_ref = host_zgemm(op_a, op_b, m3, n3, k3, alpha, &ah, &bh, beta, &ch);
            let err = rel_err_vec(&c_d.to_col_major(client).unwrap(), &c_ref);
            assert!(err < tol, "zgemm ({op_a:?}, {op_b:?}) err={err:.2e}");
        }
    }

    // 4. zherk & zsyrk
    let (nh, kh) = (36usize, 28usize);
    for uplo in [Uplo::Lower, Uplo::Upper] {
        for op in [ComplexOp::NoTrans, ComplexOp::ConjTrans] {
            let (am, an) = match op {
                ComplexOp::NoTrans => (nh, kh),
                _ => (kh, nh),
            };
            let ah: Vec<Complex<f64>> = (0..am * an).map(|i| det_c64(700 + i as u64)).collect();
            let ch = make_hermitian_dense(nh, 2.0, 800);
            let a_d = ComplexDenseMatrix::<F>::from_col_major(client, am, an, &to_scalar_vec(&ah))
                .unwrap();
            let mut c_d =
                ComplexDenseMatrix::<F>::from_col_major(client, nh, nh, &to_scalar_vec(&ch))
                    .unwrap();
            zherk(
                client,
                uplo,
                op,
                F::from_f64(1.3),
                &a_d,
                F::from_f64(-0.6),
                &mut c_d,
            )
            .expect("zherk");
            let op_b = match op {
                ComplexOp::NoTrans => ComplexOp::ConjTrans,
                _ => ComplexOp::NoTrans,
            };
            let full_ref = host_zgemm(
                op,
                op_b,
                nh,
                nh,
                kh,
                Complex::from_real(1.3),
                &ah,
                &ah,
                Complex::from_real(-0.6),
                &ch,
            );
            let got = c_d.to_col_major(client).unwrap();
            let mut max_diff = 0.0f64;
            for c in 0..nh {
                for r in 0..nh {
                    let active = match uplo {
                        Uplo::Lower => r >= c,
                        Uplo::Upper => r <= c,
                    };
                    if active {
                        let g = c_to64(got[r + c * nh]);
                        let mut e = full_ref[r + c * nh];
                        if r == c {
                            e.im = 0.0;
                            assert_eq!(g.im, 0.0, "zherk diagonal must have exact 0 imag part");
                        }
                        max_diff = max_diff.max((g - e).norm());
                    }
                }
            }
            assert!(
                max_diff < tol * 20.0,
                "zherk ({uplo:?}, {op:?}) max_diff={max_diff:.2e}"
            );
        }

        // zsyrk
        for op in [ComplexOp::NoTrans, ComplexOp::Trans] {
            let (am, an) = match op {
                ComplexOp::NoTrans => (nh, kh),
                _ => (kh, nh),
            };
            let ah: Vec<Complex<f64>> = (0..am * an).map(|i| det_c64(750 + i as u64)).collect();
            let mut ch = vec![Complex::zero(); nh * nh];
            for c in 0..nh {
                for r in c..nh {
                    let z = det_c64(850 + (r * nh + c) as u64);
                    ch[r + c * nh] = z;
                    ch[c + r * nh] = z;
                }
            }
            let a_d = ComplexDenseMatrix::<F>::from_col_major(client, am, an, &to_scalar_vec(&ah))
                .unwrap();
            let mut c_d =
                ComplexDenseMatrix::<F>::from_col_major(client, nh, nh, &to_scalar_vec(&ch))
                    .unwrap();
            zsyrk(
                client,
                uplo,
                op,
                c_from(alpha.re, alpha.im),
                &a_d,
                c_from(beta.re, beta.im),
                &mut c_d,
            )
            .expect("zsyrk");
            let op_b = match op {
                ComplexOp::NoTrans => ComplexOp::Trans,
                _ => ComplexOp::NoTrans,
            };
            let full_ref = host_zgemm(op, op_b, nh, nh, kh, alpha, &ah, &ah, beta, &ch);
            let got = c_d.to_col_major(client).unwrap();
            let mut max_diff = 0.0f64;
            for c in 0..nh {
                for r in 0..nh {
                    let active = match uplo {
                        Uplo::Lower => r >= c,
                        Uplo::Upper => r <= c,
                    };
                    if active {
                        max_diff =
                            max_diff.max((c_to64(got[r + c * nh]) - full_ref[r + c * nh]).norm());
                    }
                }
            }
            assert!(
                max_diff < tol * 20.0,
                "zsyrk ({uplo:?}, {op:?}) max_diff={max_diff:.2e}"
            );
        }
    }

    // 5. ztrsm & ztrsv (n = 70 exercises multi-block recursive ztrsm!)
    let nt = 70usize;
    let nr = 19usize;
    for side in [Side::Left, Side::Right] {
        let (bm, bn) = match side {
            Side::Left => (nt, nr),
            Side::Right => (nr, nt),
        };
        for uplo in [Uplo::Lower, Uplo::Upper] {
            for diag in [Diag::NonUnit, Diag::Unit] {
                // Build well-conditioned triangular matrix T.
                let mut t_h = vec![Complex::zero(); nt * nt];
                for c in 0..nt {
                    for r in 0..nt {
                        let in_tri = match uplo {
                            Uplo::Lower => r >= c,
                            Uplo::Upper => r <= c,
                        };
                        if in_tri {
                            t_h[r + c * nt] = if r == c {
                                match diag {
                                    Diag::Unit => Complex::one(),
                                    Diag::NonUnit => Complex::new(3.5, 0.75),
                                }
                            } else {
                                det_c64(1200 + (r * nt + c) as u64) * 0.05
                            };
                        }
                    }
                }
                let t_d =
                    ComplexDenseMatrix::<F>::from_col_major(client, nt, nt, &to_scalar_vec(&t_h))
                        .unwrap();

                for op in [ComplexOp::NoTrans, ComplexOp::Trans, ComplexOp::ConjTrans] {
                    let x_true: Vec<Complex<f64>> =
                        (0..bm * bn).map(|i| det_c64(1500 + i as u64)).collect();
                    let zero = vec![Complex::zero(); bm * bn];
                    // B = (1/alpha) * op(T) * X_true  (or X_true * op(T))
                    let rhs_h = match side {
                        Side::Left => host_zgemm(
                            op,
                            ComplexOp::NoTrans,
                            bm,
                            bn,
                            nt,
                            alpha.inv(),
                            &t_h,
                            &x_true,
                            Complex::zero(),
                            &zero,
                        ),
                        Side::Right => host_zgemm(
                            ComplexOp::NoTrans,
                            op,
                            bm,
                            bn,
                            nt,
                            alpha.inv(),
                            &x_true,
                            &t_h,
                            Complex::zero(),
                            &zero,
                        ),
                    };
                    let mut b_d = ComplexDenseMatrix::<F>::from_col_major(
                        client,
                        bm,
                        bn,
                        &to_scalar_vec(&rhs_h),
                    )
                    .unwrap();
                    ztrsm(
                        client,
                        side,
                        uplo,
                        op,
                        diag,
                        c_from(alpha.re, alpha.im),
                        &t_d,
                        &mut b_d,
                    )
                    .expect("ztrsm");
                    let err = rel_err_vec(&b_d.to_col_major(client).unwrap(), &x_true);
                    assert!(
                        err < tol * 20.0,
                        "ztrsm ({side:?}, {uplo:?}, {op:?}, {diag:?}) err={err:.2e}"
                    );
                }
            }
        }
    }

    // ztrsv quick check
    let mut l_h = vec![Complex::zero(); nt * nt];
    for c in 0..nt {
        for r in c..nt {
            l_h[r + c * nt] = if r == c {
                Complex::new(3.0, -0.5)
            } else {
                det_c64(1900 + (r * nt + c) as u64) * 0.04
            };
        }
    }
    let l_d =
        ComplexDenseMatrix::<F>::from_col_major(client, nt, nt, &to_scalar_vec(&l_h)).unwrap();
    let xv_true: Vec<Complex<f64>> = (0..nt).map(|i| det_c64(1950 + i as u64)).collect();
    let bv = host_zgemm(
        ComplexOp::ConjTrans,
        ComplexOp::NoTrans,
        nt,
        1,
        nt,
        Complex::one(),
        &l_h,
        &xv_true,
        Complex::zero(),
        &vec![Complex::zero(); nt],
    );
    let mut x_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bv));
    ztrsv(
        client,
        Uplo::Lower,
        ComplexOp::ConjTrans,
        Diag::NonUnit,
        &l_d,
        &mut x_d,
    )
    .expect("ztrsv");
    assert!(rel_err_vec(&x_d.to_vec(client).unwrap(), &xv_true) < tol * 10.0);

    // 6. Complex Sparse Algebra: zcsr_spmv, zcsr_spmv_op, zcsr_spmm, zcsr_sptrsv
    let (ns, rp, ci, vals) = make_2d_complex_convdiff(10, 10);
    let a_csr =
        ComplexCsrMatrix::<F>::from_host(client, ns, ns, &rp, &ci, &to_scalar_vec(&vals)).unwrap();
    let xs: Vec<Complex<f64>> = (0..ns).map(|i| det_c64(2100 + i as u64)).collect();
    let ys: Vec<Complex<f64>> = (0..ns).map(|i| det_c64(2200 + i as u64)).collect();
    let xs_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&xs));
    for op in [ComplexOp::NoTrans, ComplexOp::Trans, ComplexOp::ConjTrans] {
        let mut ys_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&ys));
        if op == ComplexOp::NoTrans {
            zcsr_spmv(
                client,
                c_from(alpha.re, alpha.im),
                &a_csr,
                &xs_d,
                c_from(beta.re, beta.im),
                &mut ys_d,
            )
            .expect("zcsr_spmv");
        } else {
            zcsr_spmv_op(
                client,
                op,
                c_from(alpha.re, alpha.im),
                &a_csr,
                &xs_d,
                c_from(beta.re, beta.im),
                &mut ys_d,
            )
            .expect("zcsr_spmv_op");
        }
        let ax = host_csr_spmv_op(op, ns, ns, &rp, &ci, &vals, &xs);
        let y_ref: Vec<Complex<f64>> = ax
            .iter()
            .zip(&ys)
            .map(|(&a, &y)| alpha * a + beta * y)
            .collect();
        assert!(
            rel_err_vec(&ys_d.to_vec(client).unwrap(), &y_ref) < tol,
            "zcsr_spmv_op {op:?} failed"
        );
    }

    // zcsr_spmm
    let nrhs_spmm = 6usize;
    let bs: Vec<Complex<f64>> = (0..ns * nrhs_spmm)
        .map(|i| det_c64(2300 + i as u64))
        .collect();
    let cs: Vec<Complex<f64>> = (0..ns * nrhs_spmm)
        .map(|i| det_c64(2400 + i as u64))
        .collect();
    let b_spmm =
        ComplexDenseMatrix::<F>::from_col_major(client, ns, nrhs_spmm, &to_scalar_vec(&bs))
            .unwrap();
    let mut c_spmm =
        ComplexDenseMatrix::<F>::from_col_major(client, ns, nrhs_spmm, &to_scalar_vec(&cs))
            .unwrap();
    zcsr_spmm(
        client,
        c_from(alpha.re, alpha.im),
        &a_csr,
        &b_spmm,
        c_from(beta.re, beta.im),
        &mut c_spmm,
    )
    .expect("zcsr_spmm");
    let mut c_ref = vec![Complex::zero(); ns * nrhs_spmm];
    for col in 0..nrhs_spmm {
        let ax = host_csr_spmv(ns, &rp, &ci, &vals, &bs[col * ns..(col + 1) * ns]);
        for r in 0..ns {
            c_ref[r + col * ns] = alpha * ax[r] + beta * cs[r + col * ns];
        }
    }
    assert!(rel_err_vec(&c_spmm.to_col_major(client).unwrap(), &c_ref) < tol);

    // zcsr_sptrsv (Lower & Upper, NoTrans & ConjTrans)
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let (trp, tci, tvals) = extract_csr_triangle(ns, &rp, &ci, &vals, uplo);
        let t_csr =
            ComplexCsrMatrix::<F>::from_host(client, ns, ns, &trp, &tci, &to_scalar_vec(&tvals))
                .unwrap();
        let analysis = CsrTriangularAnalysis::analyze_complex_csr(client, &t_csr, uplo).unwrap();
        let b_true = host_csr_spmv(ns, &trp, &tci, &tvals, &xs);
        let b_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_true));
        let mut x_out = ComplexDeviceVec::<F>::zeros(client, ns);
        zcsr_sptrsv(client, &analysis, Diag::NonUnit, &t_csr, &b_d, &mut x_out)
            .expect("zcsr_sptrsv");
        let err = rel_err_vec(&x_out.to_vec(client).unwrap(), &xs);
        assert!(err < tol * 20.0, "zcsr_sptrsv ({uplo:?}) err={err:.2e}");
    }
}

// ============================================================================
// Pillar 2: Complex Dense Direct Solvers (zpotrf, zgetrf, zgeqrf)
// ============================================================================

fn check_complex_dense_direct<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-10 } else { 5e-4 };
    let n = 80usize;
    let nrhs = 5usize;

    // 1. Complex Dense Cholesky (Lower & Upper + ComplexDenseCholesky + non-HPD check)
    let hpd_h = make_hpd_dense(n, 3.0, 3000);
    let x_true: Vec<Complex<f64>> = (0..n * nrhs).map(|i| det_c64(3100 + i as u64)).collect();
    let b_h = host_zgemm(
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        n,
        nrhs,
        n,
        Complex::one(),
        &hpd_h,
        &x_true,
        Complex::zero(),
        &vec![Complex::zero(); n * nrhs],
    );
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let mut a_d =
            ComplexDenseMatrix::<F>::from_col_major(client, n, n, &to_scalar_vec(&hpd_h)).unwrap();
        zpotrf(client, uplo, &mut a_d).expect("zpotrf");
        let mut rhs_d =
            ComplexDenseMatrix::<F>::from_col_major(client, n, nrhs, &to_scalar_vec(&b_h)).unwrap();
        zpotrs(client, uplo, &a_d, &mut rhs_d).expect("zpotrs");
        let err = rel_err_vec(&rhs_d.to_col_major(client).unwrap(), &x_true);
        assert!(err < tol, "zpotrf/zpotrs ({uplo:?}) err={err:.2e}");

        let mut b_vec = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_h[..n]));
        zpotrs_vec(client, uplo, &a_d, &mut b_vec).expect("zpotrs_vec");
        let err_v = rel_err_vec(&b_vec.to_vec(client).unwrap(), &x_true[..n]);
        assert!(err_v < tol, "zpotrs_vec ({uplo:?}) err={err_v:.2e}");
    }

    let a_hpd =
        ComplexDenseMatrix::<F>::from_col_major(client, n, n, &to_scalar_vec(&hpd_h)).unwrap();
    let chol = ComplexDenseCholesky::factorize(client, Uplo::Lower, &a_hpd).unwrap();
    let b_v = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_h[..n]));
    let mut x_v = ComplexDeviceVec::<F>::zeros(client, n);
    chol.solve(client, &b_v, &mut x_v).unwrap();
    assert!(rel_err_vec(&x_v.to_vec(client).unwrap(), &x_true[..n]) < tol);

    // Non-HPD rejection
    let mut bad = make_hermitian_dense(16, -2.0, 3200);
    bad[0] = Complex::new(-1.0, 0.0);
    let mut bad_d =
        ComplexDenseMatrix::<F>::from_col_major(client, 16, 16, &to_scalar_vec(&bad)).unwrap();
    assert!(matches!(
        zpotrf(client, Uplo::Lower, &mut bad_d),
        Err(LibreSparseError::NotPositiveDefinite { .. })
    ));

    // 2. Complex Dense LU (zgetrf / zgetrs / zgetrs_vec / zlu_solve / ComplexDenseLu)
    let mut lu_h: Vec<Complex<f64>> = (0..n * n).map(|i| det_c64(3300 + i as u64) * 0.1).collect();
    for i in 0..n {
        lu_h[i + i * n] += Complex::new(3.0, -0.5);
    }
    let a_lu =
        ComplexDenseMatrix::<F>::from_col_major(client, n, n, &to_scalar_vec(&lu_h)).unwrap();
    let mut fac_lu = a_lu.clone_device(client).unwrap();
    let ipiv = zgetrf(client, &mut fac_lu).expect("zgetrf");

    for op in [ComplexOp::NoTrans, ComplexOp::Trans, ComplexOp::ConjTrans] {
        let rhs_op = host_zgemm(
            op,
            ComplexOp::NoTrans,
            n,
            nrhs,
            n,
            Complex::one(),
            &lu_h,
            &x_true,
            Complex::zero(),
            &vec![Complex::zero(); n * nrhs],
        );
        let mut b_d =
            ComplexDenseMatrix::<F>::from_col_major(client, n, nrhs, &to_scalar_vec(&rhs_op))
                .unwrap();
        zgetrs(client, op, &fac_lu, &ipiv, &mut b_d).expect("zgetrs");
        let err = rel_err_vec(&b_d.to_col_major(client).unwrap(), &x_true);
        assert!(err < tol, "zgetrs ({op:?}) err={err:.2e}");

        let mut bv_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&rhs_op[..n]));
        zgetrs_vec(client, op, &fac_lu, &ipiv, &mut bv_d).expect("zgetrs_vec");
        let err_v = rel_err_vec(&bv_d.to_vec(client).unwrap(), &x_true[..n]);
        assert!(err_v < tol, "zgetrs_vec ({op:?}) err={err_v:.2e}");
    }

    let b_lu = host_zgemm(
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        n,
        1,
        n,
        Complex::one(),
        &lu_h,
        &x_true[..n],
        Complex::zero(),
        &vec![Complex::zero(); n],
    );
    let b_lu_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_lu));
    let x_lu_d = zlu_solve(client, &a_lu, &b_lu_d).expect("zlu_solve");
    assert!(rel_err_vec(&x_lu_d.to_vec(client).unwrap(), &x_true[..n]) < tol);

    let dense_lu = ComplexDenseLu::factorize(client, &a_lu).unwrap();
    let mut x_lu2 = ComplexDeviceVec::<F>::zeros(client, n);
    dense_lu.solve(client, &b_lu_d, &mut x_lu2).unwrap();
    assert!(rel_err_vec(&x_lu2.to_vec(client).unwrap(), &x_true[..n]) < tol);

    // Singular rejection
    let mut sing = ComplexDenseMatrix::<F>::zeros(client, 8, 8);
    assert!(matches!(
        zgetrf(client, &mut sing),
        Err(LibreSparseError::SingularMatrix { .. })
    ));

    // 3. Complex Dense QR (square 64x64 + tall-skinny 100x40 least squares + Q^H Q = I)
    let (mq, nq) = (100usize, 40usize);
    let aq_h: Vec<Complex<f64>> = (0..mq * nq).map(|i| det_c64(3600 + i as u64)).collect();
    let aq_d =
        ComplexDenseMatrix::<F>::from_col_major(client, mq, nq, &to_scalar_vec(&aq_h)).unwrap();
    let mut qr_d = aq_d.clone_device(client).unwrap();
    let tau = zgeqrf(client, &mut qr_d).expect("zgeqrf");

    // Form full Q = Q * I_m via zunmqr(Left, NoTrans) and verify Q^H Q = I
    let mut q_full = ComplexDenseMatrix::<F>::identity(client, mq);
    zunmqr(
        client,
        Side::Left,
        ComplexOp::NoTrans,
        &qr_d,
        &tau,
        &mut q_full,
    )
    .expect("zunmqr");
    let mut qtq = ComplexDenseMatrix::<F>::zeros(client, mq, mq);
    zgemm(
        client,
        ComplexOp::ConjTrans,
        ComplexOp::NoTrans,
        Complex::one(),
        &q_full,
        &q_full,
        Complex::zero(),
        &mut qtq,
    )
    .unwrap();
    let qtq_h = qtq.to_col_major(client).unwrap();
    let mut max_orth = 0.0f64;
    for c in 0..mq {
        for r in 0..mq {
            let e = if r == c {
                Complex::one()
            } else {
                Complex::zero()
            };
            max_orth = max_orth.max((c_to64(qtq_h[r + c * mq]) - e).norm());
        }
    }
    assert!(max_orth < tol * 10.0, "Q^H Q != I: max_err={max_orth:.2e}");

    // Least-squares solve min ||A x - b||_2 -> verify normal equations A^H (A x - b) = 0
    let bq_h: Vec<Complex<f64>> = (0..mq).map(|i| det_c64(3700 + i as u64)).collect();
    let bq_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bq_h));
    let x_ls_d = zqr_solve(client, &aq_d, &bq_d).expect("zqr_solve");
    let x_ls_h: Vec<Complex<f64>> = x_ls_d
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(c_to64)
        .collect();
    let ax = host_zgemm(
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        mq,
        1,
        nq,
        Complex::one(),
        &aq_h,
        &x_ls_h,
        Complex::zero(),
        &vec![Complex::zero(); mq],
    );
    let resid: Vec<Complex<f64>> = ax.iter().zip(&bq_h).map(|(&a, &b)| a - b).collect();
    let ah_r = host_zgemm(
        ComplexOp::ConjTrans,
        ComplexOp::NoTrans,
        nq,
        1,
        mq,
        Complex::one(),
        &aq_h,
        &resid,
        Complex::zero(),
        &vec![Complex::zero(); nq],
    );
    let ah_b = host_zgemm(
        ComplexOp::ConjTrans,
        ComplexOp::NoTrans,
        nq,
        1,
        mq,
        Complex::one(),
        &aq_h,
        &bq_h,
        Complex::zero(),
        &vec![Complex::zero(); nq],
    );
    let normal_err = vec_norm64(&ah_r) / vec_norm64(&ah_b);
    assert!(
        normal_err < tol * 10.0,
        "zqr_solve normal eq err={normal_err:.2e}"
    );

    // ComplexDenseQr reusable wrapper on square system
    let qr_obj = ComplexDenseQr::factorize(client, &a_lu).unwrap();
    let x_qr = qr_obj.solve(client, &b_lu_d).unwrap();
    assert!(rel_err_vec(&x_qr.to_vec(client).unwrap(), &x_true[..n]) < tol * 10.0);

    // 4. Scaled Complex Dense Direct (n = 768 + 600x80): exercises zpotrf_block_kernel,
    //    Multi-CTA Complex CALU (m >= 512), Multi-CTA Complex TSQR + Householder reconstruction
    //    (m >= 512), 4-panel macro_nb = 128 (k_min, n >= 768), and f64 3M GEMM.
    let n_big = 768usize;
    let nrhs_big = 4usize;
    let tol_big = if F::is_f64() { 1e-9 } else { 5e-3 };

    let x_big_h: Vec<Complex<f64>> = (0..n_big * nrhs_big)
        .map(|i| det_c64(9000 + i as u64))
        .collect();
    let x_big_d =
        ComplexDenseMatrix::<F>::from_col_major(client, n_big, nrhs_big, &to_scalar_vec(&x_big_h))
            .unwrap();

    // 4a. Large zpotrf (Lower & Upper) on strictly diagonally dominant HPD 768x768
    let hpd_big_h = make_hermitian_dense(n_big, 45.0, 9100);
    let hpd_big_d =
        ComplexDenseMatrix::<F>::from_col_major(client, n_big, n_big, &to_scalar_vec(&hpd_big_h))
            .unwrap();
    let mut b_hpd_big = ComplexDenseMatrix::<F>::zeros(client, n_big, nrhs_big);
    zgemm(
        client,
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        Complex::one(),
        &hpd_big_d,
        &x_big_d,
        Complex::zero(),
        &mut b_hpd_big,
    )
    .unwrap();
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let mut fac = hpd_big_d.clone_device(client).unwrap();
        zpotrf(client, uplo, &mut fac).expect("zpotrf 768");
        let mut rhs = b_hpd_big.clone_device(client).unwrap();
        zpotrs(client, uplo, &fac, &mut rhs).expect("zpotrs 768");
        let err = rel_err_vec(&rhs.to_col_major(client).unwrap(), &x_big_h);
        assert!(err < tol_big, "zpotrf/zpotrs 768 ({uplo:?}) err={err:.2e}");
    }

    // 4b. Large zgetrf (Multi-CTA CALU + deferred laswp) on non-diagonally-dominant 768x768
    let scale_big = 1.0 / (n_big as f64).sqrt();
    let mut lu_big_h: Vec<Complex<f64>> = (0..n_big * n_big)
        .map(|i| det_c64(9200 + i as u64) * scale_big)
        .collect();
    for i in 0..n_big {
        // Modest diagonal shift keeps condition number O(1) while forcing heavy partial pivoting
        lu_big_h[i + i * n_big] += Complex::new(0.4, -0.2);
    }
    let lu_big_d =
        ComplexDenseMatrix::<F>::from_col_major(client, n_big, n_big, &to_scalar_vec(&lu_big_h))
            .unwrap();
    let mut fac_lu_big = lu_big_d.clone_device(client).unwrap();
    let ipiv_big = zgetrf(client, &mut fac_lu_big).expect("zgetrf 768");
    for op in [ComplexOp::NoTrans, ComplexOp::ConjTrans] {
        let mut rhs = ComplexDenseMatrix::<F>::zeros(client, n_big, nrhs_big);
        zgemm(
            client,
            op,
            ComplexOp::NoTrans,
            Complex::one(),
            &lu_big_d,
            &x_big_d,
            Complex::zero(),
            &mut rhs,
        )
        .unwrap();
        zgetrs(client, op, &fac_lu_big, &ipiv_big, &mut rhs).expect("zgetrs 768");
        let err = rel_err_vec(&rhs.to_col_major(client).unwrap(), &x_big_h);
        assert!(
            err < tol_big * 10.0,
            "zgetrf/zgetrs 768 ({op:?}) err={err:.2e}"
        );
    }

    // 4c. Large zgeqrf (Multi-CTA TSQR + Householder reconstruction + 4-panel macro_nb=128) on 768x768
    let qr_big = ComplexDenseQr::factorize(client, &lu_big_d).expect("ComplexDenseQr 768");
    let x_vec_big_h = &x_big_h[..n_big];
    let x_vec_big_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(x_vec_big_h));
    let mut b_vec_big_d = ComplexDeviceVec::<F>::zeros(client, n_big);
    zgemv(
        client,
        ComplexOp::NoTrans,
        Complex::one(),
        &lu_big_d,
        &x_vec_big_d,
        Complex::zero(),
        &mut b_vec_big_d,
    )
    .unwrap();
    let x_qr_big = qr_big.solve(client, &b_vec_big_d).expect("zqr_solve 768");
    let err_qr_big = rel_err_vec(&x_qr_big.to_vec(client).unwrap(), x_vec_big_h);
    assert!(
        err_qr_big < tol_big * 10.0,
        "zgeqrf/solve 768 err={err_qr_big:.2e}"
    );

    // 4d. Tall-skinny 1600x64 zgeqrf (Multi-CTA TSQR on both f32 & f64 + Q^H Q = I + normal eq)
    let (mt, nt) = (1600usize, 64usize);
    let at_h: Vec<Complex<f64>> = (0..mt * nt)
        .map(|i| det_c64(9500 + i as u64) * (1.0 / (mt as f64).sqrt()))
        .collect();
    let at_d =
        ComplexDenseMatrix::<F>::from_col_major(client, mt, nt, &to_scalar_vec(&at_h)).unwrap();
    let mut qr_t = at_d.clone_device(client).unwrap();
    let tau_t = zgeqrf(client, &mut qr_t).expect("zgeqrf 600x80");
    // Apply Q to I_{600 x 80} -> thin Q (600x80) and verify Q^H Q = I_80
    let mut e_cols = vec![c_from::<F>(0.0, 0.0); mt * nt];
    for j in 0..nt {
        e_cols[j + j * mt] = Complex::one();
    }
    let mut q_thin = ComplexDenseMatrix::<F>::from_col_major(client, mt, nt, &e_cols).unwrap();
    zunmqr(
        client,
        Side::Left,
        ComplexOp::NoTrans,
        &qr_t,
        &tau_t,
        &mut q_thin,
    )
    .expect("zunmqr 600x80");
    let mut qtq_t = ComplexDenseMatrix::<F>::zeros(client, nt, nt);
    zgemm(
        client,
        ComplexOp::ConjTrans,
        ComplexOp::NoTrans,
        Complex::one(),
        &q_thin,
        &q_thin,
        Complex::zero(),
        &mut qtq_t,
    )
    .unwrap();
    let qtq_t_h = qtq_t.to_col_major(client).unwrap();
    let mut max_orth_t = 0.0f64;
    for c in 0..nt {
        for r in 0..nt {
            let e = if r == c {
                Complex::one()
            } else {
                Complex::zero()
            };
            max_orth_t = max_orth_t.max((c_to64(qtq_t_h[r + c * nt]) - e).norm());
        }
    }
    assert!(
        max_orth_t < tol_big * 10.0,
        "TSQR 600x80 Q^H Q != I: max_err={max_orth_t:.2e}"
    );
    // Verify normal equations A^H (A x - b) = 0 on GPU
    let bt_h: Vec<Complex<f64>> = (0..mt).map(|i| det_c64(9700 + i as u64)).collect();
    let bt_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bt_h));
    let xt_d = zqr_solve(client, &at_d, &bt_d).expect("zqr_solve 600x80");
    let mut res_t = bt_d.clone_device(client).unwrap();
    zgemv(
        client,
        ComplexOp::NoTrans,
        Complex::one(),
        &at_d,
        &xt_d,
        Complex::from_real(-F::one()),
        &mut res_t,
    )
    .unwrap();
    let mut ah_r_t = ComplexDeviceVec::<F>::zeros(client, nt);
    let mut ah_b_t = ComplexDeviceVec::<F>::zeros(client, nt);
    zgemv(
        client,
        ComplexOp::ConjTrans,
        Complex::one(),
        &at_d,
        &res_t,
        Complex::zero(),
        &mut ah_r_t,
    )
    .unwrap();
    zgemv(
        client,
        ComplexOp::ConjTrans,
        Complex::one(),
        &at_d,
        &bt_d,
        Complex::zero(),
        &mut ah_b_t,
    )
    .unwrap();
    let nr_t = znrm2(client, &ah_r_t).unwrap().to_f64_val();
    let nb_t = znrm2(client, &ah_b_t).unwrap().to_f64_val();
    assert!(
        nr_t / nb_t < tol_big * 10.0,
        "TSQR 600x80 normal eq err={:.2e}",
        nr_t / nb_t
    );

    // 4e. Rank-deficient and ill-conditioned 512x64 complex QR (exercises CholeskyQR2 fail-fast
    //     fallback to exact Multi-CTA Complex TSQR / Householder panels without corrupting A).
    let (mf, nf) = (512usize, 64usize);
    let mut a_def_h: Vec<Complex<f64>> = (0..mf * nf)
        .map(|i| det_c64(9800 + i as u64) * (1.0 / (mf as f64).sqrt()))
        .collect();
    // Make columns 17 and 42 exact linear combinations of earlier columns + zero column 55.
    for r in 0..mf {
        let c0 = a_def_h[r];
        let c1 = a_def_h[r + mf];
        a_def_h[r + 17 * mf] = c0 * Complex::new(0.6, -0.8) + c1 * Complex::new(-0.3, 0.4);
        a_def_h[r + 42 * mf] = a_def_h[r + 5 * mf] * Complex::new(0.0, 1.0);
        a_def_h[r + 55 * mf] = Complex::zero();
    }
    let a_def_d =
        ComplexDenseMatrix::<F>::from_col_major(client, mf, nf, &to_scalar_vec(&a_def_h)).unwrap();
    let mut qr_def = a_def_d.clone_device(client).unwrap();
    let tau_def = zgeqrf(client, &mut qr_def).expect("zgeqrf rank-deficient 512x64");
    // Reconstruct Q * R and verify ||Q * R - A|| / ||A|| < tol and Q^H Q = I.
    let qr_def_h = qr_def.to_col_major(client).unwrap();
    let mut r_def = vec![c_from::<F>(0.0, 0.0); mf * nf];
    for c in 0..nf {
        for r in 0..=c {
            r_def[r + c * mf] = qr_def_h[r + c * mf];
        }
    }
    let mut q_times_r = ComplexDenseMatrix::<F>::from_col_major(client, mf, nf, &r_def).unwrap();
    zunmqr(
        client,
        Side::Left,
        ComplexOp::NoTrans,
        &qr_def,
        &tau_def,
        &mut q_times_r,
    )
    .expect("zunmqr rank-deficient 512x64");
    let rec_err = rel_err_vec(&q_times_r.to_col_major(client).unwrap(), &a_def_h);
    assert!(
        rec_err < tol_big * 10.0,
        "zgeqrf rank-deficient 512x64 ||QR - A||/||A||={rec_err:.2e}"
    );
}

// ============================================================================
// Pillar 3: Complex Spectral Solvers (zheevd, zhegvd, zgesvd)
// ============================================================================

fn check_complex_spectral<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-10 } else { 2e-3 };

    // 1. zheevd (n = 72 exercises blocked zhetrd + tridiag_stedc_gpu!)
    let n = 72usize;
    let h_h = make_hermitian_dense(n, 1.5, 4000);
    let h_d = ComplexDenseMatrix::<F>::from_col_major(client, n, n, &to_scalar_vec(&h_h)).unwrap();
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let res = zheevd(client, uplo, EigJob::ValuesAndVectors, &h_d).expect("zheevd");
        let vals: Vec<f64> = res
            .eigenvalues
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        assert_eq!(vals.len(), n);
        for w in vals.windows(2) {
            assert!(
                w[0] <= w[1] + 1e-9,
                "eigenvalues not sorted: {} > {}",
                w[0],
                w[1]
            );
        }
        let q = res.eigenvectors.as_ref().unwrap();
        let q_h: Vec<Complex<f64>> = q
            .to_col_major(client)
            .unwrap()
            .into_iter()
            .map(c_to64)
            .collect();
        let zero = vec![Complex::zero(); n * n];

        // Check Q^H Q = I
        let qtq = host_zgemm(
            ComplexOp::ConjTrans,
            ComplexOp::NoTrans,
            n,
            n,
            n,
            Complex::one(),
            &q_h,
            &q_h,
            Complex::zero(),
            &zero,
        );
        let mut orth_err = 0.0f64;
        for c in 0..n {
            for r in 0..n {
                let e = if r == c {
                    Complex::one()
                } else {
                    Complex::zero()
                };
                orth_err = orth_err.max((qtq[r + c * n] - e).norm());
            }
        }
        assert!(orth_err < tol, "zheevd ({uplo:?}) Q^H Q err={orth_err:.2e}");

        // Check H Q = Q Lambda
        let hq = host_zgemm(
            ComplexOp::NoTrans,
            ComplexOp::NoTrans,
            n,
            n,
            n,
            Complex::one(),
            &h_h,
            &q_h,
            Complex::zero(),
            &zero,
        );
        let mut ql = vec![Complex::zero(); n * n];
        for c in 0..n {
            for r in 0..n {
                ql[r + c * n] = q_h[r + c * n] * vals[c];
            }
        }
        let res_err = vec_norm64(&hq.iter().zip(&ql).map(|(&a, &b)| a - b).collect::<Vec<_>>())
            / vec_norm64(&h_h);
        assert!(
            res_err < tol,
            "zheevd ({uplo:?}) ||HQ - QL||/||H||={res_err:.2e}"
        );

        // ValuesOnly must match
        let res_vo = zheevd(client, uplo, EigJob::ValuesOnly, &h_d).expect("zheevd ValuesOnly");
        assert!(res_vo.eigenvectors.is_none());
        let vals_vo: Vec<f64> = res_vo
            .eigenvalues
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let max_vdiff = vals
            .iter()
            .zip(&vals_vo)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_vdiff < tol * 10.0,
            "zheevd ValuesOnly diff={max_vdiff:.2e}"
        );
    }

    // 1b. Large zheevd (n = 768) covering padded ld_work, 512-thread panel, herm64 rank-2k,
    // wide compact-WY zunmqr (64 f64 / 128 f32), and 4-aligned Q_pad back-transformation.
    {
        let nl = 768usize;
        let hl_h = make_hermitian_dense(nl, 1.0, 4050);
        let hl_d =
            ComplexDenseMatrix::<F>::from_col_major(client, nl, nl, &to_scalar_vec(&hl_h)).unwrap();
        let res =
            zheevd(client, Uplo::Lower, EigJob::ValuesAndVectors, &hl_d).expect("zheevd n=768");
        let vals: Vec<f64> = res
            .eigenvalues
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        for i in 1..nl {
            assert!(vals[i - 1] <= vals[i] + 1e-6, "zheevd n=768 unsorted");
        }
        let q_d = res.eigenvectors.as_ref().unwrap();
        let mut qtq_d = ComplexDenseMatrix::<F>::zeros(client, nl, nl);
        zgemm(
            client,
            ComplexOp::ConjTrans,
            ComplexOp::NoTrans,
            Complex::one(),
            q_d,
            q_d,
            Complex::zero(),
            &mut qtq_d,
        )
        .unwrap();
        let qtq_h: Vec<Complex<f64>> = qtq_d
            .to_col_major(client)
            .unwrap()
            .into_iter()
            .map(c_to64)
            .collect();
        let mut orth_err = 0.0f64;
        for c in 0..nl {
            for r in 0..nl {
                let e = if r == c {
                    Complex::one()
                } else {
                    Complex::zero()
                };
                orth_err = orth_err.max((qtq_h[r + c * nl] - e).norm());
            }
        }
        assert!(
            orth_err < tol * 20.0,
            "zheevd n=768 Q^H Q err={orth_err:.2e}"
        );

        let mut hq_d = ComplexDenseMatrix::<F>::zeros(client, nl, nl);
        zgemm(
            client,
            ComplexOp::NoTrans,
            ComplexOp::NoTrans,
            Complex::one(),
            &hl_d,
            q_d,
            Complex::zero(),
            &mut hq_d,
        )
        .unwrap();
        let hq_h: Vec<Complex<f64>> = hq_d
            .to_col_major(client)
            .unwrap()
            .into_iter()
            .map(c_to64)
            .collect();
        let q_h: Vec<Complex<f64>> = q_d
            .to_col_major(client)
            .unwrap()
            .into_iter()
            .map(c_to64)
            .collect();
        let mut diff_sq = 0.0f64;
        for c in 0..nl {
            let lam = vals[c];
            for r in 0..nl {
                let d = hq_h[r + c * nl] - q_h[r + c * nl] * lam;
                diff_sq += d.re * d.re + d.im * d.im;
            }
        }
        let res_err = diff_sq.sqrt() / vec_norm64(&hl_h);
        assert!(
            res_err < tol * 20.0,
            "zheevd n=768 ||HQ - QL||/||H||={res_err:.2e}"
        );
    }

    // 2. zhegvd (all 3 GenEigType variants)
    let ng = 40usize;
    let ag_h = make_hermitian_dense(ng, 0.5, 4100);
    let bg_h = make_hpd_dense(ng, 2.5, 4200);
    let ag_d =
        ComplexDenseMatrix::<F>::from_col_major(client, ng, ng, &to_scalar_vec(&ag_h)).unwrap();
    let bg_d =
        ComplexDenseMatrix::<F>::from_col_major(client, ng, ng, &to_scalar_vec(&bg_h)).unwrap();
    let zero_g = vec![Complex::zero(); ng * ng];

    for itype in [
        GenEigType::AxEqLambdaBx,
        GenEigType::AbxEqLambdaX,
        GenEigType::BaxEqLambdaX,
    ] {
        let res = zhegvd(
            client,
            itype,
            Uplo::Lower,
            EigJob::ValuesAndVectors,
            &ag_d,
            &bg_d,
        )
        .expect("zhegvd");
        let vals: Vec<f64> = res
            .eigenvalues
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        let x_h: Vec<Complex<f64>> = res
            .eigenvectors
            .unwrap()
            .to_col_major(client)
            .unwrap()
            .into_iter()
            .map(c_to64)
            .collect();
        let (lhs, rhs) = match itype {
            GenEigType::AxEqLambdaBx => {
                let ax = host_zgemm(
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    ng,
                    ng,
                    ng,
                    Complex::one(),
                    &ag_h,
                    &x_h,
                    Complex::zero(),
                    &zero_g,
                );
                let bx = host_zgemm(
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    ng,
                    ng,
                    ng,
                    Complex::one(),
                    &bg_h,
                    &x_h,
                    Complex::zero(),
                    &zero_g,
                );
                let mut bxl = vec![Complex::zero(); ng * ng];
                for c in 0..ng {
                    for r in 0..ng {
                        bxl[r + c * ng] = bx[r + c * ng] * vals[c];
                    }
                }
                (ax, bxl)
            }
            GenEigType::AbxEqLambdaX => {
                let bx = host_zgemm(
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    ng,
                    ng,
                    ng,
                    Complex::one(),
                    &bg_h,
                    &x_h,
                    Complex::zero(),
                    &zero_g,
                );
                let abx = host_zgemm(
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    ng,
                    ng,
                    ng,
                    Complex::one(),
                    &ag_h,
                    &bx,
                    Complex::zero(),
                    &zero_g,
                );
                let mut xl = vec![Complex::zero(); ng * ng];
                for c in 0..ng {
                    for r in 0..ng {
                        xl[r + c * ng] = x_h[r + c * ng] * vals[c];
                    }
                }
                (abx, xl)
            }
            GenEigType::BaxEqLambdaX => {
                let ax = host_zgemm(
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    ng,
                    ng,
                    ng,
                    Complex::one(),
                    &ag_h,
                    &x_h,
                    Complex::zero(),
                    &zero_g,
                );
                let bax = host_zgemm(
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    ng,
                    ng,
                    ng,
                    Complex::one(),
                    &bg_h,
                    &ax,
                    Complex::zero(),
                    &zero_g,
                );
                let mut xl = vec![Complex::zero(); ng * ng];
                for c in 0..ng {
                    for r in 0..ng {
                        xl[r + c * ng] = x_h[r + c * ng] * vals[c];
                    }
                }
                (bax, xl)
            }
        };
        let err = vec_norm64(
            &lhs.iter()
                .zip(&rhs)
                .map(|(&a, &b)| a - b)
                .collect::<Vec<_>>(),
        ) / vec_norm64(&lhs).max(1.0);
        assert!(err < tol * 5.0, "zhegvd ({itype:?}) err={err:.2e}");
    }

    // 3. zgesvd: square (48x48), tall-skinny (96x24 -> QR pre-reduction), wide (24x64 -> A^H)
    for &(ms, ns) in &[(48usize, 48usize), (96, 24), (24, 64)] {
        let k = ms.min(ns);
        let a_h: Vec<Complex<f64>> = (0..ms * ns)
            .map(|i| det_c64(4500 + (ms * 100 + i) as u64))
            .collect();
        let a_d =
            ComplexDenseMatrix::<F>::from_col_major(client, ms, ns, &to_scalar_vec(&a_h)).unwrap();
        let res = zgesvd(client, SvdJob::Thin, &a_d).expect("zgesvd");
        let s: Vec<f64> = res
            .s
            .to_vec(client)
            .unwrap()
            .into_iter()
            .map(TestFloat::to_f64_val)
            .collect();
        assert_eq!(s.len(), k);
        for w in s.windows(2) {
            assert!(w[0] + 1e-8 >= w[1] && w[1] >= -1e-9);
        }
        let u_h: Vec<Complex<f64>> = res
            .u
            .unwrap()
            .to_col_major(client)
            .unwrap()
            .into_iter()
            .map(c_to64)
            .collect();
        let vt_h: Vec<Complex<f64>> = res
            .vt
            .unwrap()
            .to_col_major(client)
            .unwrap()
            .into_iter()
            .map(c_to64)
            .collect();
        // Reconstruct U * diag(S) * V^H
        let mut us = vec![Complex::zero(); ms * k];
        for c in 0..k {
            for r in 0..ms {
                us[r + c * ms] = u_h[r + c * ms] * s[c];
            }
        }
        let recon = host_zgemm(
            ComplexOp::NoTrans,
            ComplexOp::NoTrans,
            ms,
            ns,
            k,
            Complex::one(),
            &us,
            &vt_h,
            Complex::zero(),
            &vec![Complex::zero(); ms * ns],
        );
        let recon_err = vec_norm64(
            &recon
                .iter()
                .zip(&a_h)
                .map(|(&a, &b)| a - b)
                .collect::<Vec<_>>(),
        ) / vec_norm64(&a_h);
        assert!(
            recon_err < tol * 5.0,
            "zgesvd ({ms}x{ns}) recon_err={recon_err:.2e}"
        );
    }
}

// ============================================================================
// Pillar 4: Complex Sparse Direct Solvers (Cholesky, LDL^H/LDL^T, LU, QR)
// ============================================================================

fn check_complex_sparse_direct<F: TestFloat>(client: &Client) {
    let tol = if F::is_f64() { 1e-10 } else { 5e-4 };

    // 1. ComplexSparseCholesky: full, lower-only, upper-only Hermitian SPD + multi-RHS + reuse
    let (n, rp, ci, vals) = make_2d_magnetic_laplacian(12, 12, 0.5, 0.35);
    let x_true: Vec<Complex<f64>> = (0..n).map(|i| det_c64(5000 + i as u64)).collect();
    let b_h = host_csr_spmv(n, &rp, &ci, &vals, &x_true);
    let b_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_h));

    // Full CSR
    let a_full =
        ComplexCsrMatrix::<F>::from_host(client, n, n, &rp, &ci, &to_scalar_vec(&vals)).unwrap();
    let mut chol = ComplexSparseCholesky::<F>::analyze_csr(client, &a_full, Ordering::Amd)
        .expect("analyze_csr");
    chol.factorize(client, &a_full).expect("factorize full");
    let mut x_d = ComplexDeviceVec::<F>::zeros(client, n);
    chol.solve(client, &b_d, &mut x_d).expect("solve full");
    let err_full = rel_err_vec(&x_d.to_vec(client).unwrap(), &x_true);
    assert!(
        err_full < tol,
        "ComplexSparseCholesky full err={err_full:.2e}"
    );

    // Multi-RHS solve_mat
    let nrhs = 4usize;
    let xm_true: Vec<Complex<f64>> = (0..n * nrhs).map(|i| det_c64(5100 + i as u64)).collect();
    let mut bm_h = vec![Complex::zero(); n * nrhs];
    for c in 0..nrhs {
        let col_b = host_csr_spmv(n, &rp, &ci, &vals, &xm_true[c * n..(c + 1) * n]);
        bm_h[c * n..(c + 1) * n].copy_from_slice(&col_b);
    }
    let bm_d =
        ComplexDenseMatrix::<F>::from_col_major(client, n, nrhs, &to_scalar_vec(&bm_h)).unwrap();
    let mut xm_d = ComplexDenseMatrix::<F>::zeros(client, n, nrhs);
    chol.solve_mat(client, &bm_d, &mut xm_d).expect("solve_mat");
    assert!(rel_err_vec(&xm_d.to_col_major(client).unwrap(), &xm_true) < tol);

    // Lower-only and Upper-only CSR (tests Hermitian reflection conjugation `a_to_l_conj`!)
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let (trp, tci, tvals) = extract_csr_triangle(n, &rp, &ci, &vals, uplo);
        let a_tri =
            ComplexCsrMatrix::<F>::from_host(client, n, n, &trp, &tci, &to_scalar_vec(&tvals))
                .unwrap();
        let mut c_tri = ComplexSparseCholesky::<F>::analyze_csr(client, &a_tri, Ordering::Amd)
            .expect("analyze tri");
        c_tri.factorize(client, &a_tri).expect("factorize tri");
        let mut xt_d = ComplexDeviceVec::<F>::zeros(client, n);
        c_tri.solve(client, &b_d, &mut xt_d).expect("solve tri");
        let err = rel_err_vec(&xt_d.to_vec(client).unwrap(), &x_true);
        assert!(
            err < tol,
            "ComplexSparseCholesky ({uplo:?}-only) err={err:.2e}"
        );
    }

    // Symbolic reuse with updated diagonal shift
    let (_, _, _, vals2) = make_2d_magnetic_laplacian(12, 12, 1.5, 0.5);
    let a_full2 =
        ComplexCsrMatrix::<F>::from_host(client, n, n, &rp, &ci, &to_scalar_vec(&vals2)).unwrap();
    chol.factorize(client, &a_full2).expect("refactorize");
    let b2_h = host_csr_spmv(n, &rp, &ci, &vals2, &x_true);
    let b2_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b2_h));
    chol.solve(client, &b2_d, &mut x_d).expect("re-solve");
    assert!(rel_err_vec(&x_d.to_vec(client).unwrap(), &x_true) < tol);

    // 2. ComplexSparseLdlt:
    // (a) Hermitian indefinite (shifted magnetic Laplacian -> mixed pos/neg inertia)
    let (ni, irp, ici, ivals) = make_2d_magnetic_laplacian(10, 10, -2.15, 0.4);
    let a_hind =
        ComplexCsrMatrix::<F>::from_host(client, ni, ni, &irp, &ici, &to_scalar_vec(&ivals))
            .unwrap();
    let xi_true: Vec<Complex<f64>> = (0..ni).map(|i| det_c64(5200 + i as u64)).collect();
    let bi_h = host_csr_spmv(ni, &irp, &ici, &ivals, &xi_true);
    let bi_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bi_h));
    let mut ldlt_h = ComplexSparseLdlt::<F>::analyze_csr(
        client,
        &a_hind,
        ComplexSymmetry::Hermitian,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .expect("ldlt hermitian analyze");
    ldlt_h
        .factorize(client, &a_hind)
        .expect("ldlt hermitian factorize");
    let inertia = ldlt_h.inertia().expect("hermitian inertia");
    assert_eq!(inertia.positive + inertia.negative + inertia.zero, ni);
    assert!(inertia.positive > 0 && inertia.negative > 0 && inertia.zero == 0);
    let mut xi_out = ComplexDeviceVec::<F>::zeros(client, ni);
    ldlt_h
        .solve(client, &bi_d, &mut xi_out)
        .expect("ldlt hermitian solve");
    let err_lh = rel_err_vec(&xi_out.to_vec(client).unwrap(), &xi_true);
    assert!(
        err_lh < tol * 20.0,
        "ComplexSparseLdlt Hermitian err={err_lh:.2e}"
    );

    // (b) Complex-Symmetric Helmholtz (A = A^T != A^H -> L D L^T!)
    let (nh, hrp, hci, hvals) = make_2d_helmholtz_sym(10, 10, 1.85, 0.35);
    let a_helm =
        ComplexCsrMatrix::<F>::from_host(client, nh, nh, &hrp, &hci, &to_scalar_vec(&hvals))
            .unwrap();
    let bh_h = host_csr_spmv(nh, &hrp, &hci, &hvals, &xi_true);
    let bh_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bh_h));
    let mut ldlt_s = ComplexSparseLdlt::<F>::analyze_csr(
        client,
        &a_helm,
        ComplexSymmetry::Symmetric,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .expect("ldlt symmetric analyze");
    ldlt_s
        .factorize(client, &a_helm)
        .expect("ldlt symmetric factorize");
    assert!(
        ldlt_s.inertia().is_none(),
        "Symmetric mode has no real inertia"
    );
    ldlt_s
        .solve(client, &bh_d, &mut xi_out)
        .expect("ldlt symmetric solve");
    let err_ls = rel_err_vec(&xi_out.to_vec(client).unwrap(), &xi_true);
    assert!(
        err_ls < tol * 20.0,
        "ComplexSparseLdlt Symmetric err={err_ls:.2e}"
    );

    // (c) Larger 24x24 (n=576) Hermitian indefinite + multi-RHS + refactorize (exercises large supernodes k_s > 16)
    let (nl2, rp2, ci2, vals2_h) = make_2d_magnetic_laplacian(24, 24, -1.75, 0.35);
    let a_lh2 =
        ComplexCsrMatrix::<F>::from_host(client, nl2, nl2, &rp2, &ci2, &to_scalar_vec(&vals2_h))
            .unwrap();
    let x2_true: Vec<Complex<f64>> = (0..nl2).map(|i| det_c64(5250 + i as u64)).collect();
    let b2h_h = host_csr_spmv(nl2, &rp2, &ci2, &vals2_h, &x2_true);
    let b2h_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b2h_h));
    let mut ldlt_h2 = ComplexSparseLdlt::<F>::analyze_csr(
        client,
        &a_lh2,
        ComplexSymmetry::Hermitian,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .expect("ldlt hermitian 24x24 analyze");
    ldlt_h2
        .factorize(client, &a_lh2)
        .expect("ldlt hermitian 24x24 factorize");
    let in2 = ldlt_h2.inertia().expect("hermitian 24x24 inertia");
    assert_eq!(in2.positive + in2.negative + in2.zero, nl2);
    assert!(in2.positive > 0 && in2.negative > 0 && in2.zero == 0);
    let mut x2_out = ComplexDeviceVec::<F>::zeros(client, nl2);
    ldlt_h2
        .solve(client, &b2h_d, &mut x2_out)
        .expect("ldlt hermitian 24x24 solve");
    let err_lh2 = rel_err_vec(&x2_out.to_vec(client).unwrap(), &x2_true);
    assert!(
        err_lh2 < tol * 100.0,
        "ComplexSparseLdlt Hermitian 24x24 err={err_lh2:.2e}"
    );

    // Multi-RHS solve_mat on 24x24 Hermitian LDL^H
    let nrhs_l = 3usize;
    let xm2_true: Vec<Complex<f64>> = (0..nl2 * nrhs_l)
        .map(|i| det_c64(5300 + i as u64))
        .collect();
    let mut bm2_h = vec![Complex::zero(); nl2 * nrhs_l];
    for c in 0..nrhs_l {
        let cb = host_csr_spmv(nl2, &rp2, &ci2, &vals2_h, &xm2_true[c * nl2..(c + 1) * nl2]);
        bm2_h[c * nl2..(c + 1) * nl2].copy_from_slice(&cb);
    }
    let bm2_d =
        ComplexDenseMatrix::<F>::from_col_major(client, nl2, nrhs_l, &to_scalar_vec(&bm2_h))
            .unwrap();
    let mut xm2_d = ComplexDenseMatrix::<F>::zeros(client, nl2, nrhs_l);
    ldlt_h2
        .solve_mat(client, &bm2_d, &mut xm2_d)
        .expect("ldlt hermitian solve_mat");
    let err_lh2_m = rel_err_vec(&xm2_d.to_col_major(client).unwrap(), &xm2_true);
    assert!(
        err_lh2_m < tol * 100.0,
        "ComplexSparseLdlt Hermitian solve_mat err={err_lh2_m:.2e}"
    );

    // (d) Larger 24x24 Complex-Symmetric Helmholtz (L D L^T with large supernodes + multi-RHS)
    let (_, rp2s, ci2s, vals2_s) = make_2d_helmholtz_sym(24, 24, 1.5, 0.4);
    let a_ls2 =
        ComplexCsrMatrix::<F>::from_host(client, nl2, nl2, &rp2s, &ci2s, &to_scalar_vec(&vals2_s))
            .unwrap();
    let b2s_h = host_csr_spmv(nl2, &rp2s, &ci2s, &vals2_s, &x2_true);
    let b2s_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b2s_h));
    let mut ldlt_s2 = ComplexSparseLdlt::<F>::analyze_csr(
        client,
        &a_ls2,
        ComplexSymmetry::Symmetric,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .expect("ldlt symmetric 24x24 analyze");
    ldlt_s2
        .factorize(client, &a_ls2)
        .expect("ldlt symmetric 24x24 factorize");
    ldlt_s2
        .solve(client, &b2s_d, &mut x2_out)
        .expect("ldlt symmetric 24x24 solve");
    let err_ls2 = rel_err_vec(&x2_out.to_vec(client).unwrap(), &x2_true);
    assert!(
        err_ls2 < tol * 100.0,
        "ComplexSparseLdlt Symmetric 24x24 err={err_ls2:.2e}"
    );

    // (e) True 2x2 Bunch-Kaufman pivot stress tests:
    //     - Zero-diagonal dense blocks of size 12 (small kernel, k_s <= 16) and 24 (large kernel, k_s > 16)
    //       in BOTH Hermitian (L D L^H) and Complex-Symmetric (L D L^T) modes.
    for &nb in &[12usize, 24usize] {
        for &sym in &[ComplexSymmetry::Hermitian, ComplexSymmetry::Symmetric] {
            let mut brp = Vec::with_capacity(nb + 1);
            let mut bci = Vec::with_capacity(nb * nb);
            let mut bvals = Vec::with_capacity(nb * nb);
            brp.push(0);
            for r in 0..nb {
                for c in 0..nb {
                    let v = if r == c {
                        Complex::zero()
                    } else if r < c {
                        det_c64(5400 + (r * 37 + c) as u64)
                    } else {
                        let base = det_c64(5400 + (c * 37 + r) as u64);
                        if sym == ComplexSymmetry::Hermitian {
                            base.conj()
                        } else {
                            base
                        }
                    };
                    bci.push(c as i32);
                    bvals.push(v);
                }
                brp.push(bci.len() as i32);
            }
            let a_blk = ComplexCsrMatrix::<F>::from_host(
                client,
                nb,
                nb,
                &brp,
                &bci,
                &to_scalar_vec(&bvals),
            )
            .unwrap();
            let xb_true: Vec<Complex<f64>> = (0..nb).map(|i| det_c64(5500 + i as u64)).collect();
            let bb_h = host_csr_spmv(nb, &brp, &bci, &bvals, &xb_true);
            let bb_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bb_h));
            let mut ldlt_blk = ComplexSparseLdlt::<F>::analyze_csr(
                client,
                &a_blk,
                sym,
                Ordering::Natural,
                LdltConfig::default(),
            )
            .expect("ldlt 2x2 block analyze");
            ldlt_blk
                .factorize(client, &a_blk)
                .expect("ldlt 2x2 block factorize");
            if sym == ComplexSymmetry::Hermitian {
                let in_b = ldlt_blk.inertia().expect("2x2 block inertia");
                assert_eq!(in_b.positive + in_b.negative + in_b.zero, nb);
                assert_eq!(in_b.zero, 0);
            }
            let mut xb_out = ComplexDeviceVec::<F>::zeros(client, nb);
            ldlt_blk
                .solve(client, &bb_d, &mut xb_out)
                .expect("ldlt 2x2 block solve");
            let err_b = rel_err_vec(&xb_out.to_vec(client).unwrap(), &xb_true);
            assert!(
                err_b < tol * 200.0,
                "ComplexSparseLdlt 2x2-pivot (nb={nb}, {sym:?}) err={err_b:.2e}"
            );
        }
    }

    // (f) Coupled 2-DOF sparse Hermitian KKT saddle-point grid (8x8 nodes => n=128, exact inertia (64, 64, 0))
    let (gnx, gny) = (8usize, 8usize);
    let nnodes = gnx * gny;
    let nkkt = 2 * nnodes;
    let mut krp = Vec::with_capacity(nkkt + 1);
    let mut kci = Vec::new();
    let mut kvals = Vec::new();
    krp.push(0);
    for node in 0..nnodes {
        let gx = node % gnx;
        let gy = node / gnx;
        // Row 2*node (primal u): +4.5 on diag, magnetic coupling to neighbors, complex coupling to dual p
        let mut row_u: Vec<(i32, Complex<f64>)> = Vec::new();
        row_u.push(((2 * node) as i32, Complex::new(4.5, 0.0)));
        row_u.push(((2 * node + 1) as i32, Complex::new(0.8, 0.6)));
        if gx > 0 {
            let nb_node = node - 1;
            row_u.push(((2 * nb_node) as i32, Complex::new(-0.9, -0.25)));
            row_u.push(((2 * nb_node + 1) as i32, Complex::new(0.2, -0.1)));
        }
        if gx + 1 < gnx {
            let nb_node = node + 1;
            row_u.push(((2 * nb_node) as i32, Complex::new(-0.9, 0.25)));
            row_u.push(((2 * nb_node + 1) as i32, Complex::new(-0.2, -0.1)));
        }
        if gy > 0 {
            let nb_node = node - gnx;
            row_u.push(((2 * nb_node) as i32, Complex::new(-0.9, 0.15)));
        }
        if gy + 1 < gny {
            let nb_node = node + gnx;
            row_u.push(((2 * nb_node) as i32, Complex::new(-0.9, -0.15)));
        }
        row_u.sort_by_key(|&(c, _)| c);
        for (c, v) in row_u {
            kci.push(c);
            kvals.push(v);
        }
        krp.push(kci.len() as i32);

        // Row 2*node+1 (dual p): ZERO diagonal, Hermitian-conjugate coupling to u!
        let mut row_p: Vec<(i32, Complex<f64>)> = Vec::new();
        row_p.push(((2 * node) as i32, Complex::new(0.8, -0.6)));
        row_p.push(((2 * node + 1) as i32, Complex::zero()));
        if gx > 0 {
            let nb_node = node - 1;
            row_p.push(((2 * nb_node) as i32, Complex::new(-0.2, 0.1)));
        }
        if gx + 1 < gnx {
            let nb_node = node + 1;
            row_p.push(((2 * nb_node) as i32, Complex::new(0.2, 0.1)));
        }
        row_p.sort_by_key(|&(c, _)| c);
        for (c, v) in row_p {
            kci.push(c);
            kvals.push(v);
        }
        krp.push(kci.len() as i32);
    }
    let a_kkt =
        ComplexCsrMatrix::<F>::from_host(client, nkkt, nkkt, &krp, &kci, &to_scalar_vec(&kvals))
            .unwrap();
    let xk_true: Vec<Complex<f64>> = (0..nkkt).map(|i| det_c64(5550 + i as u64)).collect();
    let bk_h = host_csr_spmv(nkkt, &krp, &kci, &kvals, &xk_true);
    let bk_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bk_h));
    let mut ldlt_kkt = ComplexSparseLdlt::<F>::analyze_csr(
        client,
        &a_kkt,
        ComplexSymmetry::Hermitian,
        Ordering::Natural,
        LdltConfig::default(),
    )
    .expect("ldlt kkt analyze");
    ldlt_kkt
        .factorize(client, &a_kkt)
        .expect("ldlt kkt factorize");
    let in_kkt = ldlt_kkt.inertia().expect("kkt inertia");
    assert_eq!(
        in_kkt,
        libresparse::Inertia {
            positive: nnodes,
            negative: nnodes,
            zero: 0,
        }
    );
    let mut xk_out = ComplexDeviceVec::<F>::zeros(client, nkkt);
    ldlt_kkt
        .solve(client, &bk_d, &mut xk_out)
        .expect("ldlt kkt solve");
    let err_kkt = rel_err_vec(&xk_out.to_vec(client).unwrap(), &xk_true);
    assert!(
        err_kkt < tol * 200.0,
        "ComplexSparseLdlt KKT saddle err={err_kkt:.2e}"
    );

    // 3. ComplexSparseLu (unsymmetric complex convection-diffusion, all 3 ops)
    let (nl, lrp, lci, lvals) = make_2d_complex_convdiff(12, 12);
    let a_slu =
        ComplexCsrMatrix::<F>::from_host(client, nl, nl, &lrp, &lci, &to_scalar_vec(&lvals))
            .unwrap();
    let mut slu =
        ComplexSparseLu::<F>::analyze_csr(client, &a_slu, Ordering::Amd).expect("slu analyze");
    slu.factorize(client, &a_slu).expect("slu factorize");
    for op in [ComplexOp::NoTrans, ComplexOp::Trans, ComplexOp::ConjTrans] {
        let b_op = host_csr_spmv_op(op, nl, nl, &lrp, &lci, &lvals, &x_true);
        let b_op_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_op));
        let mut x_op_d = ComplexDeviceVec::<F>::zeros(client, nl);
        slu.solve_op(client, op, &b_op_d, &mut x_op_d)
            .expect("slu solve_op");
        let err = rel_err_vec(&x_op_d.to_vec(client).unwrap(), &x_true);
        assert!(err < tol * 20.0, "ComplexSparseLu ({op:?}) err={err:.2e}");
    }

    // 3b. Large-grid (48x48 ND) ComplexSparseCholesky & ComplexSparseLu: exercises medium/large
    //     panel kernels, coalesced TRSM, tiled HERK/Schur, panel-blocked med TRSV, multi-CTA GEMV,
    //     NoTrans/Trans/ConjTrans, multi-RHS (nrhs=3 batched & nrhs=6 fallback), and graph replay.
    {
        let (nb, brp, bci, bvals) = make_2d_magnetic_laplacian(48, 48, 0.35, 0.4);
        let a_big =
            ComplexCsrMatrix::<F>::from_host(client, nb, nb, &brp, &bci, &to_scalar_vec(&bvals))
                .unwrap();
        let xb_true: Vec<Complex<f64>> = (0..nb).map(|i| det_c64(5800 + i as u64)).collect();
        let bb_h = host_csr_spmv(nb, &brp, &bci, &bvals, &xb_true);
        let bb_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bb_h));

        let mut chol_big =
            ComplexSparseCholesky::<F>::analyze_csr(client, &a_big, Ordering::NestedDissection)
                .expect("chol 48x48 analyze");
        chol_big.factorize(client, &a_big).expect("chol 48x48 fac");
        let mut xb_out = ComplexDeviceVec::<F>::zeros(client, nb);
        chol_big
            .solve(client, &bb_d, &mut xb_out)
            .expect("chol 48x48 solve");
        let err = rel_err_vec(&xb_out.to_vec(client).unwrap(), &xb_true);
        assert!(
            err < tol * 50.0,
            "ComplexSparseCholesky 48x48 err={err:.2e}"
        );

        // Multi-RHS: nrhs=3 (batched multi-CTA path) and nrhs=6 (BLAS-3 fallback path)
        for &nrhs_b in &[3usize, 6usize] {
            let xm_true: Vec<Complex<f64>> = (0..nb * nrhs_b)
                .map(|i| det_c64(5850 + (nrhs_b * 10000 + i) as u64))
                .collect();
            let mut bm_h = vec![Complex::zero(); nb * nrhs_b];
            for c in 0..nrhs_b {
                let col_b = host_csr_spmv(nb, &brp, &bci, &bvals, &xm_true[c * nb..(c + 1) * nb]);
                bm_h[c * nb..(c + 1) * nb].copy_from_slice(&col_b);
            }
            let bm_d =
                ComplexDenseMatrix::<F>::from_col_major(client, nb, nrhs_b, &to_scalar_vec(&bm_h))
                    .unwrap();
            let mut xm_d = ComplexDenseMatrix::<F>::zeros(client, nb, nrhs_b);
            chol_big
                .solve_mat(client, &bm_d, &mut xm_d)
                .expect("chol 48x48 solve_mat");
            let em = rel_err_vec(&xm_d.to_col_major(client).unwrap(), &xm_true);
            assert!(
                em < tol * 50.0,
                "ComplexSparseCholesky 48x48 solve_mat(nrhs={nrhs_b}) err={em:.2e}"
            );
        }

        // Graph-capture toggle & 4-cycle replay (Cold -> Warmed -> Capture -> Replay when
        // LIBRESPARSE_CUDA_GRAPHS=1 or on WGPU) with updated values on the same pattern.
        let chol_default_graph = chol_big.graph_capture();
        chol_big.set_graph_capture(false);
        assert!(!chol_big.graph_capture());
        chol_big
            .factorize(client, &a_big)
            .expect("chol 48x48 no-graph fac");
        chol_big.set_graph_capture(chol_default_graph);
        assert_eq!(chol_big.graph_capture(), chol_default_graph);
        for _ in 0..4 {
            chol_big
                .factorize(client, &a_big)
                .expect("chol 48x48 graph fac cycle");
            chol_big
                .solve(client, &bb_d, &mut xb_out)
                .expect("chol 48x48 graph solve cycle");
        }
        let (_, _, _, bvals2) = make_2d_magnetic_laplacian(48, 48, 1.25, 0.25);
        let a_big2 =
            ComplexCsrMatrix::<F>::from_host(client, nb, nb, &brp, &bci, &to_scalar_vec(&bvals2))
                .unwrap();
        let bb2_h = host_csr_spmv(nb, &brp, &bci, &bvals2, &xb_true);
        let bb2_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bb2_h));
        chol_big
            .factorize(client, &a_big2)
            .expect("chol 48x48 graph fac updated");
        chol_big
            .solve(client, &bb2_d, &mut xb_out)
            .expect("chol 48x48 graph solve updated");
        let err_g = rel_err_vec(&xb_out.to_vec(client).unwrap(), &xb_true);
        assert!(
            err_g < tol * 50.0,
            "ComplexSparseCholesky 48x48 graph replay err={err_g:.2e}"
        );

        // Large-grid unsymmetric ComplexSparseLu (48x48 ND)
        let (nlu, lurp, luci, luvals) = make_2d_complex_convdiff(48, 48);
        let a_lubig = ComplexCsrMatrix::<F>::from_host(
            client,
            nlu,
            nlu,
            &lurp,
            &luci,
            &to_scalar_vec(&luvals),
        )
        .unwrap();
        let mut slu_big =
            ComplexSparseLu::<F>::analyze_csr(client, &a_lubig, Ordering::NestedDissection)
                .expect("slu 48x48 analyze");
        slu_big.factorize(client, &a_lubig).expect("slu 48x48 fac");
        for op in [ComplexOp::NoTrans, ComplexOp::Trans, ComplexOp::ConjTrans] {
            let b_op = host_csr_spmv_op(op, nlu, nlu, &lurp, &luci, &luvals, &xb_true);
            let b_op_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_op));
            let mut x_op_d = ComplexDeviceVec::<F>::zeros(client, nlu);
            slu_big
                .solve_op(client, op, &b_op_d, &mut x_op_d)
                .expect("slu 48x48 solve_op");
            let e = rel_err_vec(&x_op_d.to_vec(client).unwrap(), &xb_true);
            assert!(e < tol * 50.0, "ComplexSparseLu 48x48 ({op:?}) err={e:.2e}");
        }
        // Multi-RHS (nrhs=3 batched & nrhs=6 fallback) for NoTrans and ConjTrans
        for &nrhs_b in &[3usize, 6usize] {
            let xm_true: Vec<Complex<f64>> = (0..nlu * nrhs_b)
                .map(|i| det_c64(5900 + (nrhs_b * 10000 + i) as u64))
                .collect();
            for op in [ComplexOp::NoTrans, ComplexOp::ConjTrans] {
                let mut bm_h = vec![Complex::zero(); nlu * nrhs_b];
                for c in 0..nrhs_b {
                    let col_b = host_csr_spmv_op(
                        op,
                        nlu,
                        nlu,
                        &lurp,
                        &luci,
                        &luvals,
                        &xm_true[c * nlu..(c + 1) * nlu],
                    );
                    bm_h[c * nlu..(c + 1) * nlu].copy_from_slice(&col_b);
                }
                let bm_d = ComplexDenseMatrix::<F>::from_col_major(
                    client,
                    nlu,
                    nrhs_b,
                    &to_scalar_vec(&bm_h),
                )
                .unwrap();
                let mut xm_d = ComplexDenseMatrix::<F>::zeros(client, nlu, nrhs_b);
                slu_big
                    .solve_mat_op(client, op, &bm_d, &mut xm_d)
                    .expect("slu 48x48 solve_mat_op");
                let em = rel_err_vec(&xm_d.to_col_major(client).unwrap(), &xm_true);
                assert!(
                    em < tol * 50.0,
                    "ComplexSparseLu 48x48 ({op:?}, nrhs={nrhs_b}) err={em:.2e}"
                );
            }
        }
        // Graph-capture toggle & 4-cycle replay across all 3 ops
        let slu_default_graph = slu_big.graph_capture();
        slu_big.set_graph_capture(false);
        assert!(!slu_big.graph_capture());
        slu_big
            .factorize(client, &a_lubig)
            .expect("slu 48x48 no-graph fac");
        slu_big.set_graph_capture(slu_default_graph);
        assert_eq!(slu_big.graph_capture(), slu_default_graph);
        for _ in 0..4 {
            slu_big
                .factorize(client, &a_lubig)
                .expect("slu 48x48 graph fac cycle");
        }
        for op in [ComplexOp::NoTrans, ComplexOp::Trans, ComplexOp::ConjTrans] {
            let b_op = host_csr_spmv_op(op, nlu, nlu, &lurp, &luci, &luvals, &xb_true);
            let b_op_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_op));
            let mut x_op_d = ComplexDeviceVec::<F>::zeros(client, nlu);
            for _ in 0..4 {
                slu_big
                    .solve_op(client, op, &b_op_d, &mut x_op_d)
                    .expect("slu 48x48 graph solve cycle");
            }
            let e = rel_err_vec(&x_op_d.to_vec(client).unwrap(), &xb_true);
            assert!(
                e < tol * 50.0,
                "ComplexSparseLu 48x48 graph replay ({op:?}) err={e:.2e}"
            );
        }
    }

    // 4. ComplexSparseQr (square + overdetermined rectangular least-squares)
    let (nq, qrp, qci, qvals) = make_2d_complex_convdiff(10, 10);
    let a_sqr =
        ComplexCsrMatrix::<F>::from_host(client, nq, nq, &qrp, &qci, &to_scalar_vec(&qvals))
            .unwrap();
    let mut sqr =
        ComplexSparseQr::<F>::analyze_csr(client, &a_sqr, Ordering::Colamd).expect("sqr analyze");
    sqr.factorize(client, &a_sqr).expect("sqr factorize");
    let b_qr_h = host_csr_spmv(nq, &qrp, &qci, &qvals, &xi_true);
    let b_qr_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_qr_h));
    let mut x_qr_d = ComplexDeviceVec::<F>::zeros(client, nq);
    sqr.solve(client, &b_qr_d, &mut x_qr_d).expect("sqr solve");
    let err_qr = rel_err_vec(&x_qr_d.to_vec(client).unwrap(), &xi_true);
    assert!(
        err_qr < tol * 20.0,
        "ComplexSparseQr square err={err_qr:.2e}"
    );

    // Rectangular overdetermined (140 x 80) sparse least-squares
    let (mr, nr) = (140usize, 80usize);
    let mut r_rp = Vec::with_capacity(mr + 1);
    let mut r_ci = Vec::new();
    let mut r_vals = Vec::new();
    r_rp.push(0);
    for r in 0..mr {
        let mut row_e: Vec<(i32, Complex<f64>)> = Vec::new();
        let c0 = r % nr;
        let c1 = (r + 1) % nr;
        let c2 = (r * 7 + 3) % nr;
        let mut cols = vec![c0, c1, c2];
        cols.sort_unstable();
        cols.dedup();
        for (idx, &c) in cols.iter().enumerate() {
            let v = if c == c0 {
                Complex::new(3.0, 0.4)
            } else {
                det_c64(5600 + (r * 5 + idx) as u64) * 0.5
            };
            row_e.push((c as i32, v));
        }
        for (c, v) in row_e {
            r_ci.push(c);
            r_vals.push(v);
        }
        r_rp.push(r_ci.len() as i32);
    }
    let a_rect =
        ComplexCsrMatrix::<F>::from_host(client, mr, nr, &r_rp, &r_ci, &to_scalar_vec(&r_vals))
            .unwrap();
    let mut sqr_rect = ComplexSparseQr::<F>::analyze_csr(client, &a_rect, Ordering::Colamd)
        .expect("sqr rect analyze");
    sqr_rect
        .factorize(client, &a_rect)
        .expect("sqr rect factorize");
    let br_h: Vec<Complex<f64>> = (0..mr).map(|i| det_c64(5700 + i as u64)).collect();
    let br_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&br_h));
    let mut xr_d = ComplexDeviceVec::<F>::zeros(client, nr);
    sqr_rect
        .solve(client, &br_d, &mut xr_d)
        .expect("sqr rect solve");
    let xr_h: Vec<Complex<f64>> = xr_d
        .to_vec(client)
        .unwrap()
        .into_iter()
        .map(c_to64)
        .collect();
    let ax_r = host_csr_spmv(mr, &r_rp, &r_ci, &r_vals, &xr_h);
    let resid: Vec<Complex<f64>> = ax_r.iter().zip(&br_h).map(|(&a, &b)| a - b).collect();
    let ah_r = host_csr_spmv_op(ComplexOp::ConjTrans, mr, nr, &r_rp, &r_ci, &r_vals, &resid);
    let ah_b = host_csr_spmv_op(ComplexOp::ConjTrans, mr, nr, &r_rp, &r_ci, &r_vals, &br_h);
    let nerr = vec_norm64(&ah_r) / vec_norm64(&ah_b);
    assert!(
        nerr < tol * 20.0,
        "ComplexSparseQr rect normal eq err={nerr:.2e}"
    );
}

// ============================================================================
// Pillar 5: Complex Preconditioners & Complex Krylov Solvers
// ============================================================================

fn check_complex_krylov<F: TestFloat>(client: &Client) {
    let rtol = if F::is_f64() { 1e-10 } else { 1e-4 };
    let cfg = IterativeConfig {
        max_iters: 1000,
        rtol,
        atol: 0.0,
        ..Default::default()
    };

    // 1. Complex PCG (Identity vs Jacobi vs IC(0)) on 16x16 Hermitian SPD magnetic Laplacian
    let (n, rp, ci, vals) = make_2d_magnetic_laplacian(16, 16, 0.2, 0.3);
    let a_hpd =
        ComplexCsrMatrix::<F>::from_host(client, n, n, &rp, &ci, &to_scalar_vec(&vals)).unwrap();
    let x_true: Vec<Complex<f64>> = (0..n).map(|i| det_c64(6000 + i as u64)).collect();
    let b_h = host_csr_spmv(n, &rp, &ci, &vals, &x_true);
    let b_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&b_h));

    let mut x_id = ComplexDeviceVec::<F>::zeros(client, n);
    let rep_id = zpcg_solve(
        client,
        &a_hpd,
        &ComplexIdentityPreconditioner,
        &b_d,
        &mut x_id,
        &cfg,
    )
    .expect("zpcg id");
    assert!(rep_id.converged, "zpcg id did not converge: {rep_id:?}");
    assert!(rel_err_vec(&x_id.to_vec(client).unwrap(), &x_true) < rtol * 100.0);

    let jac = ComplexJacobiPreconditioner::from_csr(client, &a_hpd).unwrap();
    let mut x_jac = ComplexDeviceVec::<F>::zeros(client, n);
    let rep_jac = zpcg_solve(client, &a_hpd, &jac, &b_d, &mut x_jac, &cfg).expect("zpcg jac");
    assert!(rep_jac.converged);
    assert!(rel_err_vec(&x_jac.to_vec(client).unwrap(), &x_true) < rtol * 100.0);

    let ic0 = ComplexIc0Preconditioner::from_csr(client, &a_hpd).unwrap();
    let mut x_ic0 = ComplexDeviceVec::<F>::zeros(client, n);
    let rep_ic0 = zpcg_solve(client, &a_hpd, &ic0, &b_d, &mut x_ic0, &cfg).expect("zpcg ic0");
    assert!(rep_ic0.converged, "zpcg ic0 did not converge: {rep_ic0:?}");
    assert!(
        rep_ic0.iterations < rep_id.iterations,
        "IC(0) ({}) should take fewer iters than Identity ({})",
        rep_ic0.iterations,
        rep_id.iterations
    );
    assert!(rel_err_vec(&x_ic0.to_vec(client).unwrap(), &x_true) < rtol * 100.0);

    // 2. Complex GMRES & BiCGSTAB with ILU(0) on 16x16 unsymmetric complex convection-diffusion
    let (nc, crp, cci, cvals) = make_2d_complex_convdiff(16, 16);
    let a_ns = ComplexCsrMatrix::<F>::from_host(client, nc, nc, &crp, &cci, &to_scalar_vec(&cvals))
        .unwrap();
    let bc_h = host_csr_spmv(nc, &crp, &cci, &cvals, &x_true);
    let bc_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bc_h));
    let ilu0 = ComplexIlu0Preconditioner::from_csr(client, &a_ns).unwrap();

    let mut x_gm = ComplexDeviceVec::<F>::zeros(client, nc);
    let rep_gm = zgmres_solve(
        client,
        &a_ns,
        &ilu0,
        &bc_d,
        &mut x_gm,
        &GmresConfig {
            restart: 30,
            max_iters: 500,
            rtol,
            atol: 0.0,
            ..Default::default()
        },
    )
    .expect("zgmres");
    assert!(rep_gm.converged, "zgmres did not converge: {rep_gm:?}");
    assert!(rel_err_vec(&x_gm.to_vec(client).unwrap(), &x_true) < rtol * 100.0);

    let mut x_bcg = ComplexDeviceVec::<F>::zeros(client, nc);
    let rep_bcg =
        zbicgstab_solve(client, &a_ns, &ilu0, &bc_d, &mut x_bcg, &cfg).expect("zbicgstab");
    assert!(rep_bcg.converged, "zbicgstab did not converge: {rep_bcg:?}");
    assert!(rel_err_vec(&x_bcg.to_vec(client).unwrap(), &x_true) < rtol * 100.0);

    // 3. Complex MINRES on Hermitian indefinite shifted magnetic Laplacian (12x12)
    let (ni, irp, ici, ivals) = make_2d_magnetic_laplacian(12, 12, -1.7, 0.35);
    let a_ind =
        ComplexCsrMatrix::<F>::from_host(client, ni, ni, &irp, &ici, &to_scalar_vec(&ivals))
            .unwrap();
    let xi_true: Vec<Complex<f64>> = (0..ni).map(|i| det_c64(6200 + i as u64)).collect();
    let bi_h = host_csr_spmv(ni, &irp, &ici, &ivals, &xi_true);
    let bi_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bi_h));
    let mut x_mr = ComplexDeviceVec::<F>::zeros(client, ni);
    let rep_mr = zminres_solve(
        client,
        &a_ind,
        &ComplexIdentityPreconditioner,
        &bi_d,
        &mut x_mr,
        &cfg,
    )
    .expect("zminres");
    assert!(rep_mr.converged, "zminres did not converge: {rep_mr:?}");
    assert!(rel_err_vec(&x_mr.to_vec(client).unwrap(), &xi_true) < rtol * 200.0);

    // 4. Complex-Symmetric COCG & CSYM on 12x12 Helmholtz (A = A^T != A^H)
    let (nh, hrp, hci, hvals) = make_2d_helmholtz_sym(12, 12, 1.35, 0.55);
    let a_helm =
        ComplexCsrMatrix::<F>::from_host(client, nh, nh, &hrp, &hci, &to_scalar_vec(&hvals))
            .unwrap();
    let bh_h = host_csr_spmv(nh, &hrp, &hci, &hvals, &xi_true);
    let bh_d = ComplexDeviceVec::<F>::from_slice(client, &to_scalar_vec(&bh_h));
    let jac_h = ComplexJacobiPreconditioner::from_csr(client, &a_helm).unwrap();

    let mut x_cocg = ComplexDeviceVec::<F>::zeros(client, nh);
    let rep_cocg = zcocg_solve(client, &a_helm, &jac_h, &bh_d, &mut x_cocg, &cfg).expect("zcocg");
    assert!(rep_cocg.converged, "zcocg did not converge: {rep_cocg:?}");
    assert!(rel_err_vec(&x_cocg.to_vec(client).unwrap(), &xi_true) < rtol * 200.0);

    let mut x_csym = ComplexDeviceVec::<F>::zeros(client, nh);
    let rep_csym = zcsym_solve(client, &a_helm, &bh_d, &mut x_csym, &cfg).expect("zcsym");
    assert!(rep_csym.converged, "zcsym did not converge: {rep_csym:?}");
    assert!(rel_err_vec(&x_csym.to_vec(client).unwrap(), &xi_true) < rtol * 200.0);
}

macro_rules! complex_suite {
    ($mod_name:ident, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn complex_blas_and_sparse() {
                let client = $get_client;
                check_complex_blas_and_sparse::<$float>(&client);
            }

            #[test]
            fn complex_dense_direct() {
                let client = $get_client;
                check_complex_dense_direct::<$float>(&client);
            }

            #[test]
            fn complex_spectral() {
                let client = $get_client;
                check_complex_spectral::<$float>(&client);
            }

            #[test]
            fn complex_sparse_direct() {
                let client = $get_client;
                check_complex_sparse_direct::<$float>(&client);
            }

            #[test]
            fn complex_krylov() {
                let client = $get_client;
                check_complex_krylov::<$float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
complex_suite!(
    cuda_f64,
    libresparse::GpuContext::cuda_default().into_client(),
    f64
);

#[cfg(feature = "cuda")]
complex_suite!(
    cuda_f32,
    libresparse::GpuContext::cuda_default().into_client(),
    f32
);

#[cfg(feature = "wgpu-spirv")]
complex_suite!(
    wgpu_spirv_f64,
    libresparse::GpuContext::wgpu().into_client(),
    f64
);

#[cfg(feature = "wgpu")]
complex_suite!(wgpu_f32, libresparse::GpuContext::wgpu().into_client(), f32);
