//! Integration tests for `blas1`, `spmv`, `pcg`, and core device containers.
//!
//! Runs the full suite on:
//! - CUDA (`f32` and `f64`) when `--features cuda` is enabled
//! - WGPU (`f32`) when `--features wgpu` is enabled
//! - WGPU Vulkan SPIR-V (`f32` and `f64`) when `--features wgpu-spirv` is enabled

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::low_level::{compute_alpha, compute_beta, pcg_update_p, pcg_update_x_r};
use libresparse::{
    CsrMatrix, DeviceScalar, DeviceVec, IdentityPreconditioner, IterativeConfig,
    JacobiPreconditioner, LibreSparseError, axpy, axpy_device, csr_spmv, dot, iamax, inf_norm,
    pcg_solve, scal, scal_device,
};

pub trait TestFloat: Float + CubeElement + num_traits::Float {
    fn from_f64_lossy(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn bits_u64(self) -> u64;
    fn is_f64() -> bool;
}

impl TestFloat for f32 {
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn to_f64_val(self) -> f64 {
        self as f64
    }
    fn bits_u64(self) -> u64 {
        self.to_bits() as u64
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
    fn bits_u64(self) -> u64 {
        self.to_bits()
    }
    fn is_f64() -> bool {
        true
    }
}

/// CPU reference CSR SpMV: `y <- alpha * A * x + beta * y`.
#[allow(clippy::too_many_arguments)]
fn cpu_csr_spmv(
    nrows: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[f64],
    x: &[f64],
    alpha: f64,
    beta: f64,
    y: &mut [f64],
) {
    for row in 0..nrows {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut acc = 0.0f64;
        for idx in start..end {
            acc += values[idx] * x[col_ind[idx] as usize];
        }
        if beta == 0.0 {
            y[row] = alpha * acc;
        } else {
            y[row] = alpha * acc + beta * y[row];
        }
    }
}

/// Build 1D Poisson SPD tridiagonal matrix of size `n x n`: `diag = 2, off-diag = -1`.
fn build_1d_poisson(n: usize) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(3 * n);
    let mut values = Vec::with_capacity(3 * n);
    row_ptr.push(0);
    for i in 0..n {
        if i > 0 {
            col_ind.push((i - 1) as i32);
            values.push(-1.0);
        }
        col_ind.push(i as i32);
        values.push(2.0);
        if i + 1 < n {
            col_ind.push((i + 1) as i32);
            values.push(-1.0);
        }
        row_ptr.push(col_ind.len() as i32);
    }
    (row_ptr, col_ind, values)
}

/// Build 2D Poisson SPD 5-point Laplacian on an `nx x ny` interior grid (`n = nx * ny`).
///
/// Optional per-row positive diagonal scaling `scale_fn(row)` builds a congruent SPD matrix
/// `D * L * D` (symmetric positive definite with varying diagonal magnitudes) when needed.
fn build_2d_poisson(
    nx: usize,
    ny: usize,
    diag_scale: impl Fn(usize) -> f64,
) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
    let n = nx * ny;
    let d: Vec<f64> = (0..n).map(diag_scale).collect();
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut values = Vec::with_capacity(5 * n);
    row_ptr.push(0);

    for gy in 0..ny {
        for gx in 0..nx {
            let row = gy * nx + gx;
            if gy > 0 {
                let col = (gy - 1) * nx + gx;
                col_ind.push(col as i32);
                values.push(-d[row] * d[col]);
            }
            if gx > 0 {
                let col = gy * nx + (gx - 1);
                col_ind.push(col as i32);
                values.push(-d[row] * d[col]);
            }
            col_ind.push(row as i32);
            values.push(4.0 * d[row] * d[row]);
            if gx + 1 < nx {
                let col = gy * nx + (gx + 1);
                col_ind.push(col as i32);
                values.push(-d[row] * d[col]);
            }
            if gy + 1 < ny {
                let col = (gy + 1) * nx + gx;
                col_ind.push(col as i32);
                values.push(-d[row] * d[col]);
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (row_ptr, col_ind, values)
}

fn to_typed<F: TestFloat>(v: &[f64]) -> Vec<F> {
    v.iter().map(|&x| F::from_f64_lossy(x)).collect()
}

fn assert_vec_close<F: TestFloat>(actual: &[F], expected: &[f64], atol: f64, rtol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let av = a.to_f64_val();
        let diff = (av - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{ctx}[{i}]: got {av}, expected {e} (diff {diff:e} > tol {tol:e})"
        );
    }
}

// ============================================================================
// Generic test suite parameterized over Runtime and Float
// ============================================================================

fn suite_device_containers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    // Empty vector roundtrip.
    let empty = DeviceVec::<R, F>::from_slice(client, &[]);
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.to_vec(client).unwrap().is_empty());

    let zeros_empty = DeviceVec::<R, F>::zeros(client, 0);
    assert!(zeros_empty.is_empty());

    // Zeros, fill, clone_device, copy_from.
    let z = DeviceVec::<R, F>::zeros(client, 513);
    assert_eq!(z.len(), 513);
    let zv = z.to_vec(client).unwrap();
    assert!(zv.iter().all(|v| v.to_f64_val() == 0.0));

    let src_data: Vec<f64> = (0..1027).map(|i| (i as f64) * 0.25 - 10.0).collect();
    let src = DeviceVec::<R, F>::from_slice(client, &to_typed(&src_data));
    let cloned = src.clone_device(client);
    assert_vec_close(
        &cloned.to_vec(client).unwrap(),
        &src_data,
        1e-6,
        1e-6,
        "clone_device",
    );

    let mut dst = DeviceVec::<R, F>::zeros(client, 1027);
    dst.copy_from(client, &src).unwrap();
    assert_vec_close(
        &dst.to_vec(client).unwrap(),
        &src_data,
        1e-6,
        1e-6,
        "copy_from",
    );

    // DeviceScalar operations.
    let mut s = DeviceScalar::<R, F>::from_value(client, F::from_f64_lossy(3.5));
    assert!((s.to_host(client).unwrap().to_f64_val() - 3.5).abs() < 1e-6);
    s.set(client, F::from_f64_lossy(-7.25));
    assert!((s.to_host(client).unwrap().to_f64_val() + 7.25).abs() < 1e-6);
    let s2 = s.clone_device(client);
    assert!((s2.to_host(client).unwrap().to_f64_val() + 7.25).abs() < 1e-6);
}

fn suite_blas1<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let sizes = [1usize, 7, 256, 1_000, 100_000];
    let (atol, rtol) = if F::is_f64() {
        (1e-11, 1e-11)
    } else {
        (1e-4, 1e-4)
    };

    for &n in &sizes {
        let x_ref: Vec<f64> = (0..n)
            .map(|i| (((i * 37 + 13) % 97) as f64 - 48.0) * 0.01)
            .collect();
        let y_ref: Vec<f64> = (0..n)
            .map(|i| (((i * 53 + 7) % 89) as f64 - 44.0) * 0.01)
            .collect();

        // scal (host scalar)
        let alpha = -2.25;
        let mut x_dev = DeviceVec::<R, F>::from_slice(client, &to_typed(&x_ref));
        scal(client, F::from_f64_lossy(alpha), &mut x_dev).unwrap();
        let expected_scal: Vec<f64> = x_ref.iter().map(|&v| alpha * v).collect();
        assert_vec_close(
            &x_dev.to_vec(client).unwrap(),
            &expected_scal,
            atol,
            rtol,
            &format!("scal n={n}"),
        );

        // scal_device
        let mut x_dev2 = DeviceVec::<R, F>::from_slice(client, &to_typed(&x_ref));
        let alpha_dev = DeviceScalar::<R, F>::from_value(client, F::from_f64_lossy(alpha));
        scal_device(client, &alpha_dev, &mut x_dev2).unwrap();
        assert_vec_close(
            &x_dev2.to_vec(client).unwrap(),
            &expected_scal,
            atol,
            rtol,
            &format!("scal_device n={n}"),
        );

        // axpy (host scalar)
        let x_dev = DeviceVec::<R, F>::from_slice(client, &to_typed(&x_ref));
        let mut y_dev = DeviceVec::<R, F>::from_slice(client, &to_typed(&y_ref));
        axpy(client, F::from_f64_lossy(alpha), &x_dev, &mut y_dev).unwrap();
        let expected_axpy: Vec<f64> = x_ref
            .iter()
            .zip(y_ref.iter())
            .map(|(&xi, &yi)| alpha * xi + yi)
            .collect();
        assert_vec_close(
            &y_dev.to_vec(client).unwrap(),
            &expected_axpy,
            atol,
            rtol,
            &format!("axpy n={n}"),
        );

        // axpy_device
        let mut y_dev2 = DeviceVec::<R, F>::from_slice(client, &to_typed(&y_ref));
        axpy_device(client, &alpha_dev, &x_dev, &mut y_dev2).unwrap();
        assert_vec_close(
            &y_dev2.to_vec(client).unwrap(),
            &expected_axpy,
            atol,
            rtol,
            &format!("axpy_device n={n}"),
        );

        // dot (multi-stage parallel GPU reduction)
        let y_orig = DeviceVec::<R, F>::from_slice(client, &to_typed(&y_ref));
        let d_scalar = dot(client, &x_dev, &y_orig).unwrap();
        let d_gpu = d_scalar.to_host(client).unwrap().to_f64_val();
        let d_ref: f64 = x_ref.iter().zip(y_ref.iter()).map(|(&a, &b)| a * b).sum();
        let dot_tol = if F::is_f64() {
            1e-9 + 1e-10 * d_ref.abs()
        } else {
            1e-2 + 1e-4 * d_ref.abs()
        };
        assert!(
            (d_gpu - d_ref).abs() <= dot_tol,
            "dot n={n}: got {d_gpu}, expected {d_ref} (diff {:e} > tol {dot_tol:e})",
            (d_gpu - d_ref).abs()
        );

        // inf_norm and iamax with known peak (including negative sign and tie-breaking)
        let mut peak_vec = x_ref.clone();
        let peak_idx = if n == 1 { 0 } else { (n * 3) / 4 };
        peak_vec[peak_idx] = -12.5;
        if n > 10 {
            // Insert a later tie to verify smallest-index tie-breaking.
            peak_vec[n - 1] = 12.5;
        }
        let p_dev = DeviceVec::<R, F>::from_slice(client, &to_typed(&peak_vec));
        let inf_val = inf_norm(client, &p_dev)
            .unwrap()
            .to_host(client)
            .unwrap()
            .to_f64_val();
        assert!(
            (inf_val - 12.5).abs() <= atol,
            "inf_norm n={n}: got {inf_val}, expected 12.5"
        );
        let (idx_gpu, max_gpu) = iamax(client, &p_dev).unwrap();
        assert_eq!(idx_gpu, peak_idx, "iamax index mismatch for n={n}");
        assert!(
            (max_gpu.to_f64_val() - 12.5).abs() <= atol,
            "iamax value mismatch for n={n}: got {}",
            max_gpu.to_f64_val()
        );
    }

    // Fused PCG kernels check.
    let rho = DeviceScalar::<R, F>::from_value(client, F::from_f64_lossy(10.0));
    let pap = DeviceScalar::<R, F>::from_value(client, F::from_f64_lossy(4.0));
    let mut alpha_s = DeviceScalar::<R, F>::uninit(client);
    compute_alpha(client, &rho, &pap, &mut alpha_s);
    assert!((alpha_s.to_host(client).unwrap().to_f64_val() - 2.5).abs() <= atol);

    let rho_new = DeviceScalar::<R, F>::from_value(client, F::from_f64_lossy(2.0));
    let mut beta_s = DeviceScalar::<R, F>::uninit(client);
    compute_beta(client, &rho_new, &rho, &mut beta_s);
    assert!((beta_s.to_host(client).unwrap().to_f64_val() - 0.2).abs() <= atol);

    let x0 = [1.0, 2.0, 3.0, 4.0];
    let r0 = [5.0, -6.0, 7.0, -8.0];
    let p0 = [0.5, 1.0, -1.5, 2.0];
    let ap0 = [2.0, -1.0, 0.5, 3.0];
    let z0 = [0.1, 0.2, 0.3, 0.4];

    let mut x_d = DeviceVec::<R, F>::from_slice(client, &to_typed(&x0));
    let mut r_d = DeviceVec::<R, F>::from_slice(client, &to_typed(&r0));
    let mut p_d = DeviceVec::<R, F>::from_slice(client, &to_typed(&p0));
    let ap_d = DeviceVec::<R, F>::from_slice(client, &to_typed(&ap0));
    let z_d = DeviceVec::<R, F>::from_slice(client, &to_typed(&z0));

    pcg_update_x_r(client, &alpha_s, &p_d, &ap_d, &mut x_d, &mut r_d).unwrap();
    let x_exp: Vec<f64> = (0..4).map(|i| x0[i] + 2.5 * p0[i]).collect();
    let r_exp: Vec<f64> = (0..4).map(|i| r0[i] - 2.5 * ap0[i]).collect();
    assert_vec_close(
        &x_d.to_vec(client).unwrap(),
        &x_exp,
        atol,
        rtol,
        "pcg_update_x",
    );
    assert_vec_close(
        &r_d.to_vec(client).unwrap(),
        &r_exp,
        atol,
        rtol,
        "pcg_update_r",
    );

    pcg_update_p(client, &beta_s, &z_d, &mut p_d).unwrap();
    let p_exp: Vec<f64> = (0..4).map(|i| z0[i] + 0.2 * p0[i]).collect();
    assert_vec_close(
        &p_d.to_vec(client).unwrap(),
        &p_exp,
        atol,
        rtol,
        "pcg_update_p",
    );
}

fn suite_csr_spmv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let (atol, rtol) = if F::is_f64() {
        (1e-12, 1e-12)
    } else {
        (1e-5, 1e-5)
    };

    // 1. Rectangular matrix with empty rows and non-zero beta.
    // 5 x 4 matrix: row 1 and row 3 are completely empty.
    let nrows = 5;
    let ncols = 4;
    let row_ptr = vec![0, 2, 2, 4, 4, 5];
    let col_ind = vec![0, 3, 1, 2, 2];
    let values = vec![1.5, -2.0, 3.0, 0.5, -4.25];
    let x_host = vec![2.0, -1.0, 4.0, 0.5];
    let y_init = vec![10.0, 20.0, 30.0, 40.0, 50.0];

    let a =
        CsrMatrix::<R, F>::from_host(client, nrows, ncols, &row_ptr, &col_ind, &to_typed(&values))
            .unwrap();
    let x_dev = DeviceVec::<R, F>::from_slice(client, &to_typed(&x_host));
    let mut y_dev = DeviceVec::<R, F>::from_slice(client, &to_typed(&y_init));

    let alpha = 1.75;
    let beta = -0.5;
    csr_spmv(
        client,
        F::from_f64_lossy(alpha),
        &a,
        &x_dev,
        F::from_f64_lossy(beta),
        &mut y_dev,
    )
    .unwrap();
    let mut y_ref = y_init.clone();
    cpu_csr_spmv(
        nrows, &row_ptr, &col_ind, &values, &x_host, alpha, beta, &mut y_ref,
    );
    assert_vec_close(
        &y_dev.to_vec(client).unwrap(),
        &y_ref,
        atol,
        rtol,
        "spmv rect+empty",
    );

    // 2. beta == 0 overwrites NaN values cleanly without propagating NaN.
    let mut y_nan = DeviceVec::<R, F>::from_slice(client, &vec![F::nan(); nrows]);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a,
        &x_dev,
        F::from_f64_lossy(0.0),
        &mut y_nan,
    )
    .unwrap();
    let mut y_ref0 = vec![0.0; nrows];
    cpu_csr_spmv(
        nrows,
        &row_ptr,
        &col_ind,
        &values,
        &x_host,
        1.0,
        0.0,
        &mut y_ref0,
    );
    assert_vec_close(
        &y_nan.to_vec(client).unwrap(),
        &y_ref0,
        atol,
        rtol,
        "spmv beta=0 over NaN",
    );

    // 3. Single-row matrix (1 x 5).
    let a1 = CsrMatrix::<R, F>::from_host(
        client,
        1,
        5,
        &[0, 3],
        &[0, 2, 4],
        &to_typed(&[2.0, -3.0, 5.0]),
    )
    .unwrap();
    let x1 = DeviceVec::<R, F>::from_slice(client, &to_typed(&[1.0, 2.0, 3.0, 4.0, 5.0]));
    let mut y1 = DeviceVec::<R, F>::zeros(client, 1);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a1,
        &x1,
        F::from_f64_lossy(0.0),
        &mut y1,
    )
    .unwrap();
    assert_vec_close(
        &y1.to_vec(client).unwrap(),
        &[18.0],
        atol,
        rtol,
        "spmv single-row",
    );

    // 4. All-zero sparse matrix (nnz == 0).
    let a_empty = CsrMatrix::<R, F>::from_host(client, 4, 3, &[0, 0, 0, 0, 0], &[], &[]).unwrap();
    let x_e = DeviceVec::<R, F>::from_slice(client, &to_typed(&[1.0, 2.0, 3.0]));
    let mut y_e = DeviceVec::<R, F>::from_slice(client, &to_typed(&[5.0, 6.0, 7.0, 8.0]));
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a_empty,
        &x_e,
        F::from_f64_lossy(2.0),
        &mut y_e,
    )
    .unwrap();
    assert_vec_close(
        &y_e.to_vec(client).unwrap(),
        &[10.0, 12.0, 14.0, 16.0],
        atol,
        rtol,
        "spmv nnz=0",
    );

    // 5. 2D Laplacian (32 x 32 = 1024) accuracy + bit-for-bit determinism across repeated runs.
    let (lp_rp, lp_ci, lp_vals) = build_2d_poisson(32, 32, |_| 1.0);
    let n = 32 * 32;
    let x_lp: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
    let a_lp =
        CsrMatrix::<R, F>::from_host(client, n, n, &lp_rp, &lp_ci, &to_typed(&lp_vals)).unwrap();
    let x_lp_dev = DeviceVec::<R, F>::from_slice(client, &to_typed(&x_lp));

    let mut y_lp_ref = vec![0.0; n];
    cpu_csr_spmv(n, &lp_rp, &lp_ci, &lp_vals, &x_lp, 1.0, 0.0, &mut y_lp_ref);

    let mut y_lp_dev = DeviceVec::<R, F>::zeros(client, n);
    csr_spmv(
        client,
        F::from_f64_lossy(1.0),
        &a_lp,
        &x_lp_dev,
        F::from_f64_lossy(0.0),
        &mut y_lp_dev,
    )
    .unwrap();
    let baseline = y_lp_dev.to_vec(client).unwrap();
    assert_vec_close(&baseline, &y_lp_ref, atol, rtol, "spmv 2D Laplacian");

    let baseline_bits: Vec<u64> = baseline.iter().map(|&v| v.bits_u64()).collect();
    for run in 0..8 {
        let mut y_repeat = DeviceVec::<R, F>::zeros(client, n);
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            &a_lp,
            &x_lp_dev,
            F::from_f64_lossy(0.0),
            &mut y_repeat,
        )
        .unwrap();
        let rep = y_repeat.to_vec(client).unwrap();
        let rep_bits: Vec<u64> = rep.iter().map(|&v| v.bits_u64()).collect();
        assert_eq!(
            rep_bits, baseline_bits,
            "CSR SpMV output must be bit-identical across runs (mismatch on run {run})"
        );
    }

    // 6. Wider-row CSR matrices (avg_nnz = 10, 18, 36 on non-aligned nrows = 137) exercising
    //    the 8/16/32-lane sub-warp CSR-Vector paths and verifying bit-for-bit determinism.
    for &row_nnz in &[10usize, 18, 36] {
        let nrows_w = 137usize;
        let ncols_w = 151usize;
        let mut rp = Vec::with_capacity(nrows_w + 1);
        let mut ci = Vec::with_capacity(nrows_w * row_nnz);
        let mut vals = Vec::with_capacity(nrows_w * row_nnz);
        rp.push(0i32);
        for r in 0..nrows_w {
            for k in 0..row_nnz {
                let col = (r * 7 + k * 3) % ncols_w;
                ci.push(col as i32);
                vals.push((((r + k * 5) % 29) as f64 - 14.0) * 0.125);
            }
            rp.push(ci.len() as i32);
        }
        let x_w: Vec<f64> = (0..ncols_w).map(|i| ((i as f64) * 0.19).cos()).collect();
        let a_w =
            CsrMatrix::<R, F>::from_host(client, nrows_w, ncols_w, &rp, &ci, &to_typed(&vals))
                .unwrap();
        let x_w_dev = DeviceVec::<R, F>::from_slice(client, &to_typed(&x_w));
        let mut y_w_ref = vec![0.0; nrows_w];
        cpu_csr_spmv(nrows_w, &rp, &ci, &vals, &x_w, 1.25, 0.0, &mut y_w_ref);

        let mut y_w_dev = DeviceVec::<R, F>::zeros(client, nrows_w);
        csr_spmv(
            client,
            F::from_f64_lossy(1.25),
            &a_w,
            &x_w_dev,
            F::from_f64_lossy(0.0),
            &mut y_w_dev,
        )
        .unwrap();
        let base_w = y_w_dev.to_vec(client).unwrap();
        assert_vec_close(
            &base_w,
            &y_w_ref,
            atol * 4.0,
            rtol * 4.0,
            &format!("spmv subwarp avg_nnz={row_nnz}"),
        );

        let base_w_bits: Vec<u64> = base_w.iter().map(|&v| v.bits_u64()).collect();
        let mut y_w_rep = DeviceVec::<R, F>::zeros(client, nrows_w);
        csr_spmv(
            client,
            F::from_f64_lossy(1.25),
            &a_w,
            &x_w_dev,
            F::from_f64_lossy(0.0),
            &mut y_w_rep,
        )
        .unwrap();
        let rep_w_bits: Vec<u64> = y_w_rep
            .to_vec(client)
            .unwrap()
            .iter()
            .map(|&v| v.bits_u64())
            .collect();
        assert_eq!(
            rep_w_bits, base_w_bits,
            "sub-warp CSR SpMV (avg_nnz={row_nnz}) must be bit-identical across runs"
        );
    }
}

fn verify_true_residual<F: TestFloat>(
    nrows: usize,
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[f64],
    b: &[f64],
    x_gpu: &[F],
) -> f64 {
    let x_f64: Vec<f64> = x_gpu.iter().map(|v| v.to_f64_val()).collect();
    let mut ax = vec![0.0; nrows];
    cpu_csr_spmv(nrows, row_ptr, col_ind, values, &x_f64, 1.0, 0.0, &mut ax);
    let r_norm = b
        .iter()
        .zip(ax.iter())
        .map(|(&bi, &axi)| (bi - axi).powi(2))
        .sum::<f64>()
        .sqrt();
    let b_norm = b.iter().map(|&bi| bi * bi).sum::<f64>().sqrt();
    r_norm / b_norm
}

fn suite_pcg<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    // 1. 1D Poisson SPD tridiagonal with Identity & Jacobi.
    // Note: 1D Poisson has condition number kappa ~ (4/pi^2)*n^2, so f32 residual floor is
    // O(kappa * eps_f32). Use n=150 (rtol=1e-10) in f64 and n=40 (rtol=1e-5) in f32.
    {
        let (n, rtol, true_tol) = if F::is_f64() {
            (150usize, 1e-10, 2e-10)
        } else {
            (40usize, 1e-5, 1e-4)
        };
        let (rp, ci, vals) = build_1d_poisson(n);
        let b_host: Vec<f64> = (0..n)
            .map(|i| ((i + 1) as f64 * 0.07).sin() + 0.5)
            .collect();
        let a = CsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &to_typed(&vals)).unwrap();
        let b = DeviceVec::<R, F>::from_slice(client, &to_typed(&b_host));
        let cfg = IterativeConfig {
            max_iters: 1_000,
            rtol,
            atol: 0.0,
            check_interval: 5,
        };

        let mut x_id = DeviceVec::<R, F>::zeros(client, n);
        let rep_id = pcg_solve(client, &a, &IdentityPreconditioner, &b, &mut x_id, &cfg).unwrap();
        assert!(
            rep_id.converged,
            "1D Poisson Identity PCG failed: {rep_id:?}"
        );
        let true_rel_id =
            verify_true_residual(n, &rp, &ci, &vals, &b_host, &x_id.to_vec(client).unwrap());
        assert!(
            true_rel_id <= true_tol,
            "1D Poisson Identity true rel residual {true_rel_id:e} > tol {true_tol:e}"
        );

        let jacobi = JacobiPreconditioner::from_csr(client, &a).unwrap();
        let mut x_jac = DeviceVec::<R, F>::zeros(client, n);
        let rep_jac = pcg_solve(client, &a, &jacobi, &b, &mut x_jac, &cfg).unwrap();
        assert!(
            rep_jac.converged,
            "1D Poisson Jacobi PCG failed: {rep_jac:?}"
        );
        let true_rel_jac =
            verify_true_residual(n, &rp, &ci, &vals, &b_host, &x_jac.to_vec(client).unwrap());
        assert!(
            true_rel_jac <= true_tol,
            "1D Poisson Jacobi true rel residual {true_rel_jac:e} > tol {true_tol:e}"
        );
    }

    // 2. 2D Poisson 20x20 (400 unknowns) and 50x50 (2500 unknowns) with Identity & Jacobi.
    for &(nx, ny) in &[(20usize, 20usize), (50usize, 50usize)] {
        let n = nx * ny;
        let (rtol, true_tol) = if F::is_f64() {
            (1e-10, 2e-10)
        } else if nx <= 20 {
            (1e-5, 1e-4)
        } else {
            (1e-4, 5e-4)
        };
        let (rp, ci, vals) = build_2d_poisson(nx, ny, |_| 1.0);
        let b_host: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.11).cos() + 0.3 * ((i as f64) * 0.03).sin())
            .collect();
        let a = CsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &to_typed(&vals)).unwrap();
        let b = DeviceVec::<R, F>::from_slice(client, &to_typed(&b_host));
        let cfg = IterativeConfig {
            max_iters: 1_500,
            rtol,
            atol: 0.0,
            check_interval: 10,
        };

        let mut x_id = DeviceVec::<R, F>::zeros(client, n);
        let rep_id = pcg_solve(client, &a, &IdentityPreconditioner, &b, &mut x_id, &cfg).unwrap();
        assert!(
            rep_id.converged,
            "2D Poisson {nx}x{ny} Identity failed: {rep_id:?}"
        );
        let rel_id =
            verify_true_residual(n, &rp, &ci, &vals, &b_host, &x_id.to_vec(client).unwrap());
        assert!(
            rel_id <= true_tol,
            "2D Poisson {nx}x{ny} Identity true rel residual {rel_id:e} > tol {true_tol:e}"
        );

        let jacobi = JacobiPreconditioner::from_csr(client, &a).unwrap();
        let mut x_jac = DeviceVec::<R, F>::zeros(client, n);
        let rep_jac = pcg_solve(client, &a, &jacobi, &b, &mut x_jac, &cfg).unwrap();
        assert!(
            rep_jac.converged,
            "2D Poisson {nx}x{ny} Jacobi failed: {rep_jac:?}"
        );
        let rel_jac =
            verify_true_residual(n, &rp, &ci, &vals, &b_host, &x_jac.to_vec(client).unwrap());
        assert!(
            rel_jac <= true_tol,
            "2D Poisson {nx}x{ny} Jacobi true rel residual {rel_jac:e} > tol {true_tol:e}"
        );
    }

    // 3. Strongly diagonally-scaled 2D Poisson (20x20): Jacobi converges in far fewer iterations than Identity!
    {
        let (nx, ny) = (20, 20);
        let n = nx * ny;
        let rtol = if F::is_f64() { 1e-10 } else { 1e-4 };
        let (rp, ci, vals) = build_2d_poisson(nx, ny, |row| 1.0 + 25.0 * (row as f64 / n as f64));
        let b_host: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64 * 0.2).collect();
        let a = CsrMatrix::<R, F>::from_host(client, n, n, &rp, &ci, &to_typed(&vals)).unwrap();
        let b = DeviceVec::<R, F>::from_slice(client, &to_typed(&b_host));
        let cfg = IterativeConfig {
            max_iters: 2_000,
            rtol,
            atol: 0.0,
            check_interval: 1,
        };

        let mut x_id = DeviceVec::<R, F>::zeros(client, n);
        let rep_id = pcg_solve(client, &a, &IdentityPreconditioner, &b, &mut x_id, &cfg).unwrap();
        assert!(rep_id.converged);

        let jacobi = JacobiPreconditioner::from_csr(client, &a).unwrap();
        let mut x_jac = DeviceVec::<R, F>::zeros(client, n);
        let rep_jac = pcg_solve(client, &a, &jacobi, &b, &mut x_jac, &cfg).unwrap();
        assert!(rep_jac.converged);
        assert!(
            rep_jac.iterations < rep_id.iterations,
            "Expected Jacobi ({}) to converge faster than Identity ({}) on diagonally-scaled SPD system",
            rep_jac.iterations,
            rep_id.iterations
        );

        // Already-converged initial guess returns in 0 iterations.
        let rep_exact = pcg_solve(client, &a, &jacobi, &b, &mut x_jac, &cfg).unwrap();
        assert!(rep_exact.converged);
        assert_eq!(rep_exact.iterations, 0);

        // Non-convergence when max_iters is too small.
        let mut x_short = DeviceVec::<R, F>::zeros(client, n);
        let short_cfg = IterativeConfig {
            max_iters: 2,
            rtol: 1e-12,
            atol: 0.0,
            check_interval: 1,
        };
        let rep_short = pcg_solve(client, &a, &jacobi, &b, &mut x_short, &short_cfg).unwrap();
        assert!(!rep_short.converged);
        assert_eq!(rep_short.iterations, 2);
        assert!(matches!(
            rep_short.into_result(),
            Err(LibreSparseError::NonConvergence { iterations: 2, .. })
        ));
    }
}

fn suite_error_handling<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    // Invalid CSR checks.
    assert!(matches!(
        CsrMatrix::<R, F>::from_host(client, 2, 2, &[0, 1], &[0], &to_typed(&[1.0])),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    assert!(matches!(
        CsrMatrix::<R, F>::from_host(client, 2, 2, &[1, 1, 2], &[0, 1], &to_typed(&[1.0, 1.0])),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    assert!(matches!(
        CsrMatrix::<R, F>::from_host(client, 2, 2, &[0, 2, 1], &[0], &to_typed(&[1.0])),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    assert!(matches!(
        CsrMatrix::<R, F>::from_host(client, 2, 2, &[0, 1, 2], &[0, 5], &to_typed(&[1.0, 1.0])),
        Err(LibreSparseError::InvalidCsr(_))
    ));
    assert!(matches!(
        CsrMatrix::<R, F>::from_host(client, 2, 2, &[0, 1, 2], &[0, -1], &to_typed(&[1.0, 1.0])),
        Err(LibreSparseError::InvalidCsr(_))
    ));

    // Dimension mismatches.
    let v3 = DeviceVec::<R, F>::zeros(client, 3);
    let mut v4 = DeviceVec::<R, F>::zeros(client, 4);
    assert!(matches!(
        axpy(client, F::from_f64_lossy(1.0), &v3, &mut v4),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        dot(client, &v3, &v4),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));

    // iamax on empty vector.
    let empty = DeviceVec::<R, F>::zeros(client, 0);
    assert!(matches!(
        iamax(client, &empty),
        Err(LibreSparseError::EmptyInput(_))
    ));

    // Zero diagonal in JacobiPreconditioner.
    let zero_diag =
        CsrMatrix::<R, F>::from_host(client, 2, 2, &[0, 1, 2], &[0, 0], &to_typed(&[2.0, 1.0]))
            .unwrap();
    assert!(matches!(
        JacobiPreconditioner::from_csr(client, &zero_diag),
        Err(LibreSparseError::NumericalBreakdown { .. })
    ));

    // Indefinite matrix causes NumericalBreakdown in pcg_solve.
    let indef =
        CsrMatrix::<R, F>::from_host(client, 2, 2, &[0, 1, 2], &[0, 1], &to_typed(&[-2.0, -3.0]))
            .unwrap();
    let b = DeviceVec::<R, F>::from_slice(client, &to_typed(&[1.0, 1.0]));
    let mut x = DeviceVec::<R, F>::zeros(client, 2);
    let cfg = IterativeConfig {
        max_iters: 10,
        rtol: 1e-6,
        atol: 0.0,
        check_interval: 1,
    };
    assert!(matches!(
        pcg_solve(client, &indef, &IdentityPreconditioner, &b, &mut x, &cfg),
        Err(LibreSparseError::NumericalBreakdown { .. })
    ));

    // Invalid IterativeConfig.
    let bad_cfg = IterativeConfig {
        check_interval: 0,
        ..Default::default()
    };
    assert!(matches!(
        pcg_solve(
            client,
            &indef,
            &IdentityPreconditioner,
            &b,
            &mut x,
            &bad_cfg
        ),
        Err(LibreSparseError::InvalidConfig(_))
    ));
}

#[cfg(feature = "cuda")]
mod cuda_tests {
    use super::*;
    use cubecl::cuda::{CudaDevice, CudaRuntime};

    #[test]
    fn cuda_f32_device_containers() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_device_containers::<CudaRuntime, f32>(&client);
    }

    #[test]
    fn cuda_f64_device_containers() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_device_containers::<CudaRuntime, f64>(&client);
    }

    #[test]
    fn cuda_f32_blas1() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_blas1::<CudaRuntime, f32>(&client);
    }

    #[test]
    fn cuda_f64_blas1() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_blas1::<CudaRuntime, f64>(&client);
    }

    #[test]
    fn cuda_f32_csr_spmv() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_csr_spmv::<CudaRuntime, f32>(&client);
    }

    #[test]
    fn cuda_f64_csr_spmv() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_csr_spmv::<CudaRuntime, f64>(&client);
    }

    #[test]
    fn cuda_f32_pcg() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_pcg::<CudaRuntime, f32>(&client);
    }

    #[test]
    fn cuda_f64_pcg() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_pcg::<CudaRuntime, f64>(&client);
    }

    #[test]
    fn cuda_f32_error_handling() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_error_handling::<CudaRuntime, f32>(&client);
    }

    #[test]
    fn cuda_f64_error_handling() {
        let client = CudaRuntime::client(&CudaDevice::default());
        suite_error_handling::<CudaRuntime, f64>(&client);
    }
}

#[cfg(feature = "wgpu")]
mod wgpu_tests {
    use super::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    #[test]
    fn wgpu_f32_device_containers() {
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        suite_device_containers::<WgpuRuntime, f32>(&client);
    }

    #[test]
    fn wgpu_f32_blas1() {
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        suite_blas1::<WgpuRuntime, f32>(&client);
    }

    #[test]
    fn wgpu_f32_csr_spmv() {
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        suite_csr_spmv::<WgpuRuntime, f32>(&client);
    }

    #[test]
    fn wgpu_f32_pcg() {
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        suite_pcg::<WgpuRuntime, f32>(&client);
    }

    #[test]
    fn wgpu_f32_error_handling() {
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        suite_error_handling::<WgpuRuntime, f32>(&client);
    }

    #[cfg(feature = "wgpu-spirv")]
    #[test]
    fn wgpu_spirv_f64_pcg_and_blas1() {
        let client = WgpuRuntime::client(&WgpuDevice::DefaultDevice);
        suite_blas1::<WgpuRuntime, f64>(&client);
        suite_csr_spmv::<WgpuRuntime, f64>(&client);
        suite_pcg::<WgpuRuntime, f64>(&client);
    }
}

mod common;

#[allow(dead_code, unused_imports)]
mod blas1_lm_helpers {
    use cubecl::prelude::*;
    use libresparse::{
        BatchedDenseMatrix, BlockJacobiPreconditioner, CsrMatrix, CsrTransposePair,
        CsrTransposePlan, DenseMatrix, DeviceScalar, DeviceVec, Diag, GmresConfig,
        Ic0Preconditioner, IdentityPreconditioner, Ilu0Preconditioner, IterativeConfig,
        JacobiPreconditioner, LibreSparseError, Side, Transpose, Uplo, axpby, bicgstab_solve,
        cgnr_solve, csr_add_diagonal, csr_row_norms_sq, csr_scale_cols, csr_spmm, csr_spmv_op,
        csr_transpose, dense_add_diagonal, gemm_strided_batched, gmres_solve, minres_solve, nrm2,
        nrm2_into, pcg_solve, potrf_strided_batched, potrs_strided_batched,
        potrs_vec_strided_batched, syrk_strided_batched, trsm_strided_batched,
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

    fn build_poisson_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        diag_shift: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let r = y * nx + x;
                if y > 0 {
                    ci.push((r - nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if x > 0 {
                    ci.push((r - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                ci.push(r as i32);
                vals.push(F::from_f64_lossy(4.0 + diag_shift));
                if x + 1 < nx {
                    ci.push((r + 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y + 1 < ny {
                    ci.push((r + nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    /// Non-symmetric 2D convection-diffusion CSR matrix (`diag = 4 + shift`, asymmetric off-diagonals).
    fn build_conv_diff_2d<F: TestFloat>(
        nx: usize,
        ny: usize,
        conv_x: f64,
        conv_y: f64,
        diag_shift: f64,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
        let n = nx * ny;
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for y in 0..ny {
            for x in 0..nx {
                let r = y * nx + x;
                if y > 0 {
                    ci.push((r - nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0 - conv_y));
                }
                if x > 0 {
                    ci.push((r - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0 - conv_x));
                }
                ci.push(r as i32);
                vals.push(F::from_f64_lossy(4.0 + diag_shift));
                if x + 1 < nx {
                    ci.push((r + 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0 + conv_x));
                }
                if y + 1 < ny {
                    ci.push((r + nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0 + conv_y));
                }
                rp.push(ci.len() as i32);
            }
        }
        (n, rp, ci, vals)
    }

    /// Symmetric indefinite saddle-point / shifted 2D matrix: alternating positive & negative signs
    /// with strong off-diagonal coupling so eigenvalues span both signs.
    fn build_symmetric_indefinite<F: TestFloat>(n: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let mut rp = Vec::with_capacity(n + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for i in 0..n {
            if i >= 2 {
                ci.push((i - 2) as i32);
                vals.push(F::from_f64_lossy(0.35));
            }
            if i >= 1 {
                ci.push((i - 1) as i32);
                vals.push(F::from_f64_lossy(-0.8));
            }
            let d = if i % 2 == 0 { 3.5 } else { -3.2 };
            ci.push(i as i32);
            vals.push(F::from_f64_lossy(d));
            if i + 1 < n {
                ci.push((i + 1) as i32);
                vals.push(F::from_f64_lossy(-0.8));
            }
            if i + 2 < n {
                ci.push((i + 2) as i32);
                vals.push(F::from_f64_lossy(0.35));
            }
            rp.push(ci.len() as i32);
        }
        (rp, ci, vals)
    }

    /// Build a rectangular overdetermined sparse Jacobian `J` (`m × n`, `m > n`) with full column rank.
    fn build_rect_jacobian<F: TestFloat>(m: usize, n: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
        let mut rp = Vec::with_capacity(m + 1);
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        rp.push(0i32);
        for r in 0..m {
            let mut cols = Vec::new();
            let c0 = r % n;
            cols.push(c0);
            let c1 = (r * 3 + 1) % n;
            if !cols.contains(&c1) {
                cols.push(c1);
            }
            let c2 = (r * 7 + 5) % n;
            if !cols.contains(&c2) {
                cols.push(c2);
            }
            cols.sort_unstable();
            for &c in &cols {
                let v = if c == c0 {
                    2.5 + 0.3 * det_val((r * 31 + c) as u64)
                } else {
                    0.5 * det_val((r * 37 + c + 11) as u64)
                };
                ci.push(c as i32);
                vals.push(F::from_f64_lossy(v));
            }
            rp.push(ci.len() as i32);
        }
        (rp, ci, vals)
    }

    fn rel_err(got: &[f64], expected: &[f64]) -> f64 {
        assert_eq!(got.len(), expected.len());
        let mut num = 0.0;
        let mut den = 0.0;
        for (&g, &e) in got.iter().zip(expected.iter()) {
            let d = g - e;
            num += d * d;
            den += e * e;
        }
        num.sqrt() / den.sqrt().max(1e-30)
    }

    pub fn check_blas1_and_lm_helpers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
        let tol = if F::is_f64() { 1e-10 } else { 1e-4 };
        // ------------------------------------------------------------------------
        // 6. BLAS-1 & LM Device Helpers (axpby, nrm2, nrm2_into, dense_add_diagonal)
        // ------------------------------------------------------------------------
        {
            let n = 64;
            let x_h: Vec<F> = (0..n).map(|i| F::from_f64_lossy((i + 1) as f64)).collect();
            let y_h: Vec<F> = (0..n)
                .map(|i| F::from_f64_lossy(-0.5 * (i as f64)))
                .collect();
            let x_d = DeviceVec::from_slice(client, &x_h);
            let mut y_d = DeviceVec::from_slice(client, &y_h);
            axpby(
                client,
                F::from_f64_lossy(2.0),
                &x_d,
                F::from_f64_lossy(3.0),
                &mut y_d,
            )
            .unwrap();
            let y_got: Vec<f64> = y_d
                .to_vec(client)
                .unwrap()
                .into_iter()
                .map(|v| v.to_f64_val())
                .collect();
            let y_exp: Vec<f64> = (0..n)
                .map(|i| 2.0 * x_h[i].to_f64_val() + 3.0 * y_h[i].to_f64_val())
                .collect();
            assert!(rel_err(&y_got, &y_exp) < tol);

            let nr = nrm2(client, &x_d).unwrap().to_f64_val();
            let mut nr_s = DeviceScalar::zero(client);
            nrm2_into(client, &x_d, &mut nr_s).unwrap();
            let nr2 = nr_s.to_host(client).unwrap().to_f64_val();
            let exp_nr: f64 = x_h
                .iter()
                .map(|v| v.to_f64_val() * v.to_f64_val())
                .sum::<f64>()
                .sqrt();
            assert!((nr - exp_nr).abs() / exp_nr < tol);
            assert!((nr2 - exp_nr).abs() / exp_nr < tol);

            // dense_add_diagonal
            let mut dm = DenseMatrix::<R, F>::identity(client, 8);
            let d_vec = DeviceVec::from_slice(
                client,
                &(0..8)
                    .map(|i| F::from_f64_lossy((i + 1) as f64))
                    .collect::<Vec<_>>(),
            );
            dense_add_diagonal(client, &mut dm, F::from_f64_lossy(2.0), Some(&d_vec)).unwrap();
            let dm_h = dm.to_col_major_vec(client).unwrap();
            for i in 0..8 {
                let expected_diag = 1.0 + 2.0 * (i + 1) as f64;
                assert!((dm_h[i + i * 8].to_f64_val() - expected_diag).abs() < tol);
            }

            // Also test JacobiPreconditioner compatibility with GMRES
            let (pn, prp, pci, pvals) = build_poisson_2d::<F>(10, 10, 0.1);
            let pa = CsrMatrix::from_host(client, pn, pn, &prp, &pci, &pvals).unwrap();
            let jac = JacobiPreconditioner::from_csr(client, &pa).unwrap();
            let pb = DeviceVec::fill(client, pn, F::from_f64_lossy(1.0));
            let mut px = DeviceVec::zeros(client, pn);
            let g_cfg = GmresConfig {
                rtol: if F::is_f64() { 1e-8 } else { 1e-4 },
                ..GmresConfig::default()
            };
            let g_rep = gmres_solve(client, &pa, &jac, &pb, &mut px, &g_cfg).unwrap();
            assert!(g_rep.converged);
        }
    }
}

macro_rules! backend_suite {
    ($mod_name:ident, $runtime:ty, $get_client:expr, $float:ty) => {
        mod $mod_name {
            use super::*;
            #[allow(unused_imports)]
            use cubecl::Runtime;

            #[test]
            fn blas1_and_lm_helpers() {
                let client = $get_client;
                blas1_lm_helpers::check_blas1_and_lm_helpers::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
    f64
);

#[cfg(feature = "cuda")]
backend_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0)),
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
