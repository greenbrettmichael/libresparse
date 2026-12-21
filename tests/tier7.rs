//! Comprehensive Tier 7 integration tests for `libresparse`:
//! - Variable-Block Sparse Row (`VbsrMatrix`, `vbsr_spmv`, `vbsr_spmv_op`) & GPU Schur Complement
//!   Elimination (`BlockSchurEliminator` in `DENSE_SCHUR`, `SPARSE_SCHUR`, and `ITERATIVE_SCHUR`
//!   modes)
//! - Least-Squares & Flexible Krylov Solvers (`LsqrSolver`/`lsqr_solve`, `LsmrSolver`/`lsmr_solve`,
//!   `FgmresSolver`/`fgmres_solve`, `FcgSolver`/`fcg_solve`, `IdrsSolver`/`idrs_solve`)
//! - Mixed-Precision Iterative Refinement for Indefinite & Unsymmetric Solvers
//!   (`mixed_precision_dense_lu_solve`, `mixed_precision_sparse_ldlt_{solve,refine}`,
//!   `mixed_precision_sparse_lu_{solve,refine}`, and Carson–Higham `mixed_precision_gmres_ir_refine`)
//! - Rank-Revealing Dense Least Squares (`geqp3`, `qr_pivoted_solve`, `qr_pivoted_solve_mat`,
//!   `gelsd`, `gelsd_mat`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use std::cell::Cell;

use cubecl::prelude::*;
use libresparse::{
    BlockSchurEliminator, CsrMatrix, CsrTransposePair, DenseMatrix, DeviceVec, FcgConfig,
    FcgSolver, FgmresSolver, GmresConfig, IdentityPreconditioner, IdrsConfig, IdrsSolver,
    Ilu0Preconditioner, IterativeConfig, JacobiPreconditioner, LibreSparseError, LinearOperator,
    LsmrSolver, LsqrSolver, Ordering, Preconditioner, SparseCholesky, Transpose, VbsrMatrix,
    fcg_solve, fgmres_solve, gelsd, gelsd_mat, gemv, geqp3, idrs_solve, lsmr_solve, lsqr_solve,
    ormqr, pcg_solve, potrf, potrs_vec, qr_pivoted_solve, qr_pivoted_solve_mat, vbsr_spmv,
    vbsr_spmv_op,
};
#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
use libresparse::{
    DenseLu, LdltConfig, RefinementConfig, SparseLdlt, SparseLu, SparseLuConfig,
    mixed_precision_dense_lu_solve, mixed_precision_gmres_ir_refine,
    mixed_precision_sparse_ldlt_solve, mixed_precision_sparse_lu_solve,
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
    for (&a, &b) in got.iter().zip(expected.iter()) {
        let d = a.to_f64_val() - b.to_f64_val();
        num += d * d;
        den += b.to_f64_val() * b.to_f64_val();
    }
    let den = den.sqrt();
    if den > 0.0 {
        num.sqrt() / den
    } else {
        num.sqrt()
    }
}

/// Build a 2D convection-diffusion nonsymmetric CSR matrix (`nx * ny`).
fn build_convdiff_2d<F: TestFloat>(nx: usize, ny: usize, conv: f64) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0i32);
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;
            let mut entries = Vec::with_capacity(5);
            if y > 0 {
                entries.push((i - nx, -1.0 - conv));
            }
            if x > 0 {
                entries.push((i - 1, -1.0 - 0.5 * conv));
            }
            entries.push((i, 4.5 + 1.5 * conv));
            if x + 1 < nx {
                entries.push((i + 1, -1.0 + 0.5 * conv));
            }
            if y + 1 < ny {
                entries.push((i + nx, -1.0 + conv));
            }
            entries.sort_by_key(|&(c, _)| c);
            for (c, v) in entries {
                col_ind.push(c as i32);
                values.push(F::from_f64_lossy(v));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (row_ptr, col_ind, values)
}

/// Build a 2D SPD Poisson CSR matrix (`nx * ny`) with diagonal shift `diag_add`.
fn build_spd_2d<F: TestFloat>(nx: usize, ny: usize, diag_add: f64) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0i32);
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;
            let mut entries = Vec::with_capacity(5);
            if y > 0 {
                entries.push((i - nx, -1.0));
            }
            if x > 0 {
                entries.push((i - 1, -1.0));
            }
            entries.push((i, 4.0 + diag_add));
            if x + 1 < nx {
                entries.push((i + 1, -1.0));
            }
            if y + 1 < ny {
                entries.push((i + nx, -1.0));
            }
            entries.sort_by_key(|&(c, _)| c);
            for (c, v) in entries {
                col_ind.push(c as i32);
                values.push(F::from_f64_lossy(v));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (row_ptr, col_ind, values)
}

/// Build a symmetric indefinite 2D Helmholtz-like CSR matrix (negative & positive diagonal blocks).
#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn build_indefinite_2d<F: TestFloat>(nx: usize, ny: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0i32);
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;
            let mut entries = Vec::with_capacity(5);
            if y > 0 {
                entries.push((i - nx, -1.0));
            }
            if x > 0 {
                entries.push((i - 1, -1.0));
            }
            let d = if (x + y) % 2 == 0 { 5.2 } else { -4.8 };
            entries.push((i, d));
            if x + 1 < nx {
                entries.push((i + 1, -1.0));
            }
            if y + 1 < ny {
                entries.push((i + nx, -1.0));
            }
            entries.sort_by_key(|&(c, _)| c);
            for (c, v) in entries {
                col_ind.push(c as i32);
                values.push(F::from_f64_lossy(v));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (row_ptr, col_ind, values)
}

/// Variable preconditioner that intentionally perturbs its diagonal scaling every call
/// (tests FGMRES & FCG resilience to non-stationary preconditioners).
struct VariableDiagPrecond<R: Runtime, F: Float + CubeElement> {
    n: usize,
    inv_diag_a: DeviceVec<R, F>,
    inv_diag_b: DeviceVec<R, F>,
    step: Cell<usize>,
}

impl<R: Runtime, F: TestFloat> Preconditioner<R, F> for VariableDiagPrecond<R, F> {
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &DeviceVec<R, F>,
        z: &mut DeviceVec<R, F>,
    ) -> libresparse::Result<()> {
        let s = self.step.get();
        self.step.set(s + 1);
        let d = if s.is_multiple_of(2) {
            &self.inv_diag_a
        } else {
            &self.inv_diag_b
        };
        let rv = r.to_vec(client)?;
        let dv = d.to_vec(client)?;
        let zv: Vec<F> = (0..self.n)
            .map(|i| F::from_f64_lossy(rv[i].to_f64_val() * dv[i].to_f64_val()))
            .collect();
        z.write_slice(client, &zv)
    }
}

// ============================================================================
// 1. VBSR & GPU Schur Complement Elimination Tests
// ============================================================================

fn test_vbsr_spmv_and_schur<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    // 1A. Heterogeneous rectangular VBSR SpMV (NoTrans & Trans) + update_values.
    let rb = [2usize, 5, 3, 6];
    let cb = [3usize, 4, 2, 5];
    let block_row_ptr = [0i32, 2, 4, 6, 8];
    let block_col_ind = [0i32, 2, 1, 3, 0, 3, 1, 2];

    let nrows: usize = rb.iter().sum();
    let ncols: usize = cb.iter().sum();
    let mut vals = Vec::new();
    let mut dense_ref = vec![0.0f64; nrows * ncols]; // row-major reference
    let mut r_off = 0usize;
    let mut seed = 100u64;
    for bi in 0..rb.len() {
        let rs = rb[bi];
        for &bj_i32 in &block_col_ind[block_row_ptr[bi] as usize..block_row_ptr[bi + 1] as usize] {
            let bj = bj_i32 as usize;
            let cs = cb[bj];
            let c_off: usize = cb[..bj].iter().sum();
            for lr in 0..rs {
                for lc in 0..cs {
                    seed += 1;
                    let v = det_val(seed);
                    vals.push(F::from_f64_lossy(v));
                    dense_ref[(r_off + lr) * ncols + (c_off + lc)] = v;
                }
            }
        }
        r_off += rs;
    }

    let mut vbsr =
        VbsrMatrix::<R, F>::from_host(client, &rb, &cb, &block_row_ptr, &block_col_ind, &vals)
            .expect("VbsrMatrix::from_host");

    let x_host: Vec<F> = (0..ncols)
        .map(|i| F::from_f64_lossy(det_val(500 + i as u64)))
        .collect();
    let y0_host: Vec<F> = (0..nrows)
        .map(|i| F::from_f64_lossy(det_val(700 + i as u64)))
        .collect();
    let x_dev = DeviceVec::from_slice(client, &x_host);
    let mut y_dev = DeviceVec::from_slice(client, &y0_host);

    vbsr_spmv(
        client,
        F::from_f64_lossy(1.5),
        &vbsr,
        &x_dev,
        F::from_f64_lossy(-0.5),
        &mut y_dev,
    )
    .expect("vbsr_spmv");
    let y_got = y_dev.to_vec(client).unwrap();
    let y_exp: Vec<F> = (0..nrows)
        .map(|r| {
            let mut s = 0.0;
            for c in 0..ncols {
                s += dense_ref[r * ncols + c] * x_host[c].to_f64_val();
            }
            F::from_f64_lossy(1.5 * s - 0.5 * y0_host[r].to_f64_val())
        })
        .collect();
    assert!(
        rel_err(&y_got, &y_exp) < tol,
        "vbsr_spmv NoTrans err = {:e}",
        rel_err(&y_got, &y_exp)
    );

    // Trans SpMV: z = 2.0 * A^T * y0
    let y0_dev = DeviceVec::from_slice(client, &y0_host);
    let mut z_dev = DeviceVec::zeros(client, ncols);
    vbsr_spmv_op(
        client,
        Transpose::Trans,
        F::from_f64_lossy(2.0),
        &vbsr,
        &y0_dev,
        F::new(0.0),
        &mut z_dev,
    )
    .expect("vbsr_spmv_op Trans");
    let z_got = z_dev.to_vec(client).unwrap();
    let z_exp: Vec<F> = (0..ncols)
        .map(|c| {
            let mut s = 0.0;
            for r in 0..nrows {
                s += dense_ref[r * ncols + c] * y0_host[r].to_f64_val();
            }
            F::from_f64_lossy(2.0 * s)
        })
        .collect();
    assert!(
        rel_err(&z_got, &z_exp) < tol,
        "vbsr_spmv Trans err = {:e}",
        rel_err(&z_got, &z_exp)
    );

    // Scale values in-place via update_values and verify Trans reflects new values immediately.
    let vals2: Vec<F> = vals
        .iter()
        .map(|&v| F::from_f64_lossy(v.to_f64_val() * 0.5))
        .collect();
    vbsr.update_values(client, &vals2).unwrap();
    vbsr_spmv_op(
        client,
        Transpose::Trans,
        F::from_f64_lossy(2.0),
        &vbsr,
        &y0_dev,
        F::new(0.0),
        &mut z_dev,
    )
    .unwrap();
    let z_got2 = z_dev.to_vec(client).unwrap();
    let z_exp2: Vec<F> = z_exp
        .iter()
        .map(|&v| F::from_f64_lossy(v.to_f64_val() * 0.5))
        .collect();
    assert!(
        rel_err(&z_got2, &z_exp2) < tol,
        "vbsr update_values Trans err = {:e}",
        rel_err(&z_got2, &z_exp2)
    );

    // 1B. Full 2x2 Block Bundle-Adjustment Schur Complement (DENSE_SCHUR, SPARSE_SCHUR, ITERATIVE_SCHUR).
    let b_sizes = [6usize, 9, 6, 9, 6, 9]; // 6 heterogeneous cameras -> n_b = 45
    let c_sizes = [3usize, 3, 4, 3, 3, 4, 3, 3, 4, 3, 3, 4]; // 12 heterogeneous landmarks -> n_c = 40
    let n_b: usize = b_sizes.iter().sum();
    let n_c: usize = c_sizes.iter().sum();
    let n_tot = n_b + n_c;

    // Sparse visibility graph E (each camera observes 6–8 landmarks).
    let mut e_rp = vec![0i32];
    let mut e_ci = Vec::new();
    let mut e_vals = Vec::new();
    let mut e_dense = vec![0.0f64; n_b * n_c]; // row-major n_b x n_c
    let mut seed_e = 9001u64;
    for bi in 0..b_sizes.len() {
        let r0: usize = b_sizes[..bi].iter().sum();
        let rb_sz = b_sizes[bi];
        for bj in 0..c_sizes.len() {
            if (bi + bj) % 2 == 0 || (bi * 3 + bj) % 5 == 0 {
                e_ci.push(bj as i32);
                let c0: usize = c_sizes[..bj].iter().sum();
                let cb_sz = c_sizes[bj];
                for lr in 0..rb_sz {
                    for lc in 0..cb_sz {
                        seed_e += 1;
                        let v = 0.25 * det_val(seed_e);
                        e_vals.push(F::from_f64_lossy(v));
                        e_dense[(r0 + lr) * n_c + (c0 + lc)] = v;
                    }
                }
            }
        }
        e_rp.push(e_ci.len() as i32);
    }
    let e_vbsr =
        VbsrMatrix::<R, F>::from_host(client, &b_sizes, &c_sizes, &e_rp, &e_ci, &e_vals).unwrap();

    // Build SPD block-diagonal C (strongly diagonally dominant so full joint system is well-conditioned SPD).
    let mut c_flat = Vec::new();
    let mut c_dense = vec![0.0f64; n_c * n_c];
    for (k, &dim) in c_sizes.iter().enumerate() {
        let c0: usize = c_sizes[..k].iter().sum();
        let mut blk = vec![0.0f64; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let v = if i == j {
                    8.0 + 0.5 * (k as f64 % 3.0)
                } else {
                    0.3 * det_val(2000 + (k * 37 + i * 7 + j) as u64)
                };
                blk[i * dim + j] = v;
                blk[j * dim + i] = v;
                c_dense[(c0 + i) * n_c + (c0 + j)] = v;
                c_dense[(c0 + j) * n_c + (c0 + i)] = v;
            }
        }
        for &v in &blk {
            c_flat.push(F::from_f64_lossy(v));
        }
    }
    let c_dev = DeviceVec::from_slice(client, &c_flat);

    // Build SPD block-diagonal B (stored as both DenseMatrix and CsrMatrix).
    let mut b_col_major = vec![0.0f64; n_b * n_b];
    let mut b_rp = vec![0i32];
    let mut b_ci = Vec::new();
    let mut b_csr_vals = Vec::new();
    for (bi, &dim) in b_sizes.iter().enumerate() {
        let r0: usize = b_sizes[..bi].iter().sum();
        let mut blk = vec![0.0f64; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let v = if i == j {
                    12.0 + 0.2 * (bi as f64)
                } else {
                    0.2 * det_val(4000 + (bi * 97 + i * 11 + j) as u64)
                };
                blk[i * dim + j] = v;
                blk[j * dim + i] = v;
            }
        }
        for i in 0..dim {
            for j in 0..dim {
                let v = blk[i * dim + j];
                b_col_major[(r0 + i) + (r0 + j) * n_b] = v;
                b_ci.push((r0 + j) as i32);
                b_csr_vals.push(F::from_f64_lossy(v));
            }
            b_rp.push(b_ci.len() as i32);
        }
    }
    let b_dense_f: Vec<F> = b_col_major.iter().map(|&v| F::from_f64_lossy(v)).collect();
    let b_dense = DenseMatrix::from_col_major(client, n_b, n_b, &b_dense_f).unwrap();
    let b_csr = CsrMatrix::from_host(client, n_b, n_b, &b_rp, &b_ci, &b_csr_vals).unwrap();

    // Assemble full joint matrix H = [[B, E], [E^T, C]] to compute ground truth via dense Cholesky.
    let mut h_col = vec![F::new(0.0); n_tot * n_tot];
    for c in 0..n_b {
        for r in 0..n_b {
            h_col[r + c * n_tot] = F::from_f64_lossy(b_col_major[r + c * n_b]);
        }
    }
    for r in 0..n_b {
        for c in 0..n_c {
            let v = F::from_f64_lossy(e_dense[r * n_c + c]);
            h_col[r + (n_b + c) * n_tot] = v;
            h_col[(n_b + c) + r * n_tot] = v;
        }
    }
    for r in 0..n_c {
        for c in 0..n_c {
            h_col[(n_b + r) + (n_b + c) * n_tot] = F::from_f64_lossy(c_dense[r * n_c + c]);
        }
    }

    let g_b_host: Vec<F> = (0..n_b)
        .map(|i| F::from_f64_lossy(det_val(6000 + i as u64)))
        .collect();
    let g_c_host: Vec<F> = (0..n_c)
        .map(|i| F::from_f64_lossy(det_val(7000 + i as u64)))
        .collect();
    let mut g_full = Vec::with_capacity(n_tot);
    g_full.extend_from_slice(&g_b_host);
    g_full.extend_from_slice(&g_c_host);

    let mut h_mat = DenseMatrix::from_col_major(client, n_tot, n_tot, &h_col).unwrap();
    potrf(client, &mut h_mat).expect("joint H SPD potrf");
    let mut x_ref_dev = DeviceVec::from_slice(client, &g_full);
    potrs_vec(client, &h_mat, &mut x_ref_dev).unwrap();
    let x_ref = x_ref_dev.to_vec(client).unwrap();
    let dx_b_ref = &x_ref[..n_b];
    let dx_c_ref = &x_ref[n_b..];

    let g_b_dev = DeviceVec::from_slice(client, &g_b_host);
    let g_c_dev = DeviceVec::from_slice(client, &g_c_host);
    let mut g_s_dev = DeviceVec::zeros(client, n_b);

    let mut elim = BlockSchurEliminator::analyze(client, &e_vbsr).expect("Schur analyze");
    elim.factorize_c(client, &c_dev, &e_vbsr)
        .expect("factorize_c");
    elim.eliminate_rhs(client, &e_vbsr, &g_b_dev, &g_c_dev, &mut g_s_dev)
        .expect("eliminate_rhs");

    // Mode 1: DENSE_SCHUR
    let mut s_dense = DenseMatrix::zeros(client, n_b, n_b);
    elim.eliminate_dense(client, Some(&b_dense), &mut s_dense)
        .expect("eliminate_dense");
    potrf(client, &mut s_dense).expect("dense Schur potrf");
    let mut dx_b_dense = g_s_dev.clone_device(client);
    potrs_vec(client, &s_dense, &mut dx_b_dense).unwrap();
    let mut dx_c_dense = DeviceVec::zeros(client, n_c);
    elim.back_substitute(client, &e_vbsr, &dx_b_dense, &mut dx_c_dense)
        .expect("back_substitute dense");
    let got_b = dx_b_dense.to_vec(client).unwrap();
    let got_c = dx_c_dense.to_vec(client).unwrap();
    assert!(
        rel_err(&got_b, dx_b_ref) < tol,
        "DENSE_SCHUR dx_b err = {:e}",
        rel_err(&got_b, dx_b_ref)
    );
    assert!(
        rel_err(&got_c, dx_c_ref) < tol,
        "DENSE_SCHUR dx_c err = {:e}",
        rel_err(&got_c, dx_c_ref)
    );

    // Mode 2: SPARSE_SCHUR
    let csr_plan = elim
        .build_csr_plan(client, Some((&b_rp, &b_ci)))
        .expect("build_csr_plan");
    let mut s_csr = csr_plan
        .allocate_schur_csr::<F>(client)
        .expect("allocate_schur_csr");
    elim.eliminate_csr(client, &csr_plan, Some(&b_csr), &mut s_csr)
        .expect("eliminate_csr");
    let mut chol =
        SparseCholesky::analyze_csr(client, &s_csr, Ordering::Amd).expect("SparseCholesky analyze");
    chol.factorize(client, &s_csr)
        .expect("SparseCholesky factorize");
    let mut dx_b_sparse = DeviceVec::zeros(client, n_b);
    chol.solve(client, &g_s_dev, &mut dx_b_sparse)
        .expect("SparseCholesky solve");
    let mut dx_c_sparse = DeviceVec::zeros(client, n_c);
    elim.back_substitute(client, &e_vbsr, &dx_b_sparse, &mut dx_c_sparse)
        .unwrap();
    let got_bs = dx_b_sparse.to_vec(client).unwrap();
    let got_cs = dx_c_sparse.to_vec(client).unwrap();
    assert!(
        rel_err(&got_bs, dx_b_ref) < tol,
        "SPARSE_SCHUR dx_b err = {:e}",
        rel_err(&got_bs, dx_b_ref)
    );
    assert!(
        rel_err(&got_cs, dx_c_ref) < tol,
        "SPARSE_SCHUR dx_c err = {:e}",
        rel_err(&got_cs, dx_c_ref)
    );

    // Mode 3: ITERATIVE_SCHUR (matrix-free SchurLinearOperator -> PCG)
    let mut dx_b_iter = DeviceVec::zeros(client, n_b);
    {
        let schur_op = elim.as_linear_operator(client, &b_csr, &e_vbsr);
        let cfg = IterativeConfig {
            max_iters: 200,
            rtol: if F::is_f64() { 1e-12 } else { 1e-5 },
            atol: 0.0,
            check_interval: 1,
        };
        let rep = pcg_solve(
            client,
            &schur_op,
            &IdentityPreconditioner,
            &g_s_dev,
            &mut dx_b_iter,
            &cfg,
        )
        .expect("ITERATIVE_SCHUR pcg_solve");
        assert!(
            rep.converged,
            "ITERATIVE_SCHUR PCG did not converge: {rep:?}"
        );
    }
    let mut dx_c_iter = DeviceVec::zeros(client, n_c);
    elim.back_substitute(client, &e_vbsr, &dx_b_iter, &mut dx_c_iter)
        .unwrap();
    let got_bi = dx_b_iter.to_vec(client).unwrap();
    let got_ci = dx_c_iter.to_vec(client).unwrap();
    let iter_tol = if F::is_f64() { 1e-10 } else { 1e-3 };
    assert!(
        rel_err(&got_bi, dx_b_ref) < iter_tol,
        "ITERATIVE_SCHUR dx_b err = {:e}",
        rel_err(&got_bi, dx_b_ref)
    );
    assert!(
        rel_err(&got_ci, dx_c_ref) < iter_tol,
        "ITERATIVE_SCHUR dx_c err = {:e}",
        rel_err(&got_ci, dx_c_ref)
    );

    // Non-SPD C block detection: corrupt block 3 diagonal to negative.
    let mut c_bad = c_flat.clone();
    let bad_off: usize = c_sizes[..3].iter().map(|&d| d * d).sum();
    c_bad[bad_off] = F::from_f64_lossy(-5.0);
    let c_bad_dev = DeviceVec::from_slice(client, &c_bad);
    let err = elim.factorize_c(client, &c_bad_dev, &e_vbsr);
    assert!(
        matches!(err, Err(LibreSparseError::NotPositiveDefinite { pivot: 4 })),
        "expected NotPositiveDefinite at block 4, got {err:?}"
    );
}

// ============================================================================
// 2. Least-Squares & Flexible Krylov Solvers (LSQR, LSMR, FGMRES, FCG, IDR(s))
// ============================================================================

fn test_krylov_ext_solvers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let rtol = if F::is_f64() { 1e-10 } else { 1e-4 };
    let tol = if F::is_f64() { 1e-8 } else { 2e-3 };

    // 2A. Overdetermined inconsistent rectangular system with diagonal damping: LSQR & LSMR.
    let m = 90usize;
    let n = 30usize;
    let mut rp = vec![0i32];
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    let mut a_dense = vec![0.0f64; m * n];
    for r in 0..m {
        // Structured sparse Jacobian with 5–6 entries per row + full column rank.
        let mut cols = vec![r % n, (r + 1) % n, (r * 3 + 2) % n, (r * 7 + 5) % n, (r * 11 + 1) % n];
        cols.sort_unstable();
        cols.dedup();
        for &c in &cols {
            let v = if c == r % n {
                2.5 + 0.5 * det_val(100 + (r * 31 + c) as u64)
            } else {
                0.6 * det_val(200 + (r * 31 + c) as u64)
            };
            ci.push(c as i32);
            vals.push(F::from_f64_lossy(v));
            a_dense[r * n + c] = v;
        }
        rp.push(ci.len() as i32);
    }
    let a_csr = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
    let pair = CsrTransposePair::new(client, a_csr).unwrap();

    let b_host: Vec<F> = (0..m)
        .map(|i| F::from_f64_lossy(det_val(300 + i as u64)))
        .collect();
    let d_host: Vec<F> = (0..n)
        .map(|i| F::from_f64_lossy(0.5 + 0.1 * (i as f64 % 5.0)))
        .collect();
    let b_dev = DeviceVec::from_slice(client, &b_host);
    let d_dev = DeviceVec::from_slice(client, &d_host);

    // Compute exact damped normal-equations solution (A^T A + D^2) x = A^T b via dense Cholesky.
    let mut ata = vec![F::new(0.0); n * n];
    let mut atb = vec![F::new(0.0); n];
    for c in 0..n {
        let mut s_b = 0.0;
        for r in 0..m {
            s_b += a_dense[r * n + c] * b_host[r].to_f64_val();
        }
        atb[c] = F::from_f64_lossy(s_b);
        for r2 in 0..n {
            let mut s = 0.0;
            for r in 0..m {
                s += a_dense[r * n + r2] * a_dense[r * n + c];
            }
            if r2 == c {
                let dv = d_host[c].to_f64_val();
                s += dv * dv;
            }
            ata[r2 + c * n] = F::from_f64_lossy(s);
        }
    }
    let mut ata_mat = DenseMatrix::from_col_major(client, n, n, &ata).unwrap();
    potrf(client, &mut ata_mat).unwrap();
    let mut x_ref_dev = DeviceVec::from_slice(client, &atb);
    potrs_vec(client, &ata_mat, &mut x_ref_dev).unwrap();
    let x_ref = x_ref_dev.to_vec(client).unwrap();

    // Build diagonal preconditioner approximating diag(A^T A + D^2).
    let diag_inv: Vec<F> = (0..n)
        .map(|j| F::from_f64_lossy(1.0 / ata[j + j * n].to_f64_val()))
        .collect();
    let jacobi_like = VariableDiagPrecond {
        n,
        inv_diag_a: DeviceVec::from_slice(client, &diag_inv),
        inv_diag_b: DeviceVec::from_slice(client, &diag_inv),
        step: Cell::new(0),
    };

    let cfg = IterativeConfig {
        max_iters: 400,
        rtol,
        atol: 0.0,
        check_interval: 1,
    };

    // LSQR (preconditioned + damped)
    let mut x_lsqr = DeviceVec::zeros(client, n);
    let rep_lsqr = lsqr_solve(
        client,
        &pair,
        &jacobi_like,
        Some(&d_dev),
        &b_dev,
        &mut x_lsqr,
        &cfg,
    )
    .expect("lsqr_solve");
    assert!(rep_lsqr.converged, "LSQR did not converge: {rep_lsqr:?}");
    let got_lsqr = x_lsqr.to_vec(client).unwrap();
    assert!(
        rel_err(&got_lsqr, &x_ref) < tol,
        "LSQR err = {:e}",
        rel_err(&got_lsqr, &x_ref)
    );

    // LSMR (preconditioned + damped, workspace reusable)
    let mut lsmr = LsmrSolver::<R, F>::new(client, m, n);
    let mut x_lsmr = DeviceVec::zeros(client, n);
    let rep_lsmr = lsmr
        .solve(
            client,
            &pair,
            &jacobi_like,
            Some(&d_dev),
            &b_dev,
            &mut x_lsmr,
            &cfg,
        )
        .expect("lsmr_solve");
    assert!(rep_lsmr.converged, "LSMR did not converge: {rep_lsmr:?}");
    let got_lsmr = x_lsmr.to_vec(client).unwrap();
    assert!(
        rel_err(&got_lsmr, &x_ref) < tol,
        "LSMR err = {:e}",
        rel_err(&got_lsmr, &x_ref)
    );

    // Undamped LSQR & LSMR reuse check.
    let mut lsqr = LsqrSolver::<R, F>::new(client, m, n);
    let mut x_u1 = DeviceVec::zeros(client, n);
    let mut x_u2 = DeviceVec::zeros(client, n);
    let r1 = lsqr
        .solve(
            client,
            &pair,
            &IdentityPreconditioner,
            None,
            &b_dev,
            &mut x_u1,
            &cfg,
        )
        .unwrap();
    let r2 = lsmr_solve(
        client,
        &pair,
        &IdentityPreconditioner,
        None,
        &b_dev,
        &mut x_u2,
        &cfg,
    )
    .unwrap();
    assert!(r1.converged && r2.converged, "undamped LSQR/LSMR failed");
    assert!(
        rel_err(&x_u1.to_vec(client).unwrap(), &x_u2.to_vec(client).unwrap()) < tol,
        "undamped LSQR vs LSMR mismatch"
    );

    // 2B. FGMRES with a genuinely variable preconditioner on non-symmetric convection-diffusion.
    let (cd_rp, cd_ci, cd_vals) = build_convdiff_2d::<F>(10, 10, 0.8);
    let n_cd = 100usize;
    let cd_mat = CsrMatrix::from_host(client, n_cd, n_cd, &cd_rp, &cd_ci, &cd_vals).unwrap();
    let x_true_cd: Vec<F> = (0..n_cd)
        .map(|i| F::from_f64_lossy(det_val(1100 + i as u64)))
        .collect();
    let x_true_dev = DeviceVec::from_slice(client, &x_true_cd);
    let mut b_cd = DeviceVec::zeros(client, n_cd);
    cd_mat.apply(client, &x_true_dev, &mut b_cd).unwrap();

    let diag_a: Vec<F> = (0..n_cd).map(|_| F::from_f64_lossy(0.18)).collect();
    let diag_b: Vec<F> = (0..n_cd)
        .map(|i| F::from_f64_lossy(0.15 + 0.06 * ((i % 3) as f64 / 2.0)))
        .collect();
    let var_precond = VariableDiagPrecond {
        n: n_cd,
        inv_diag_a: DeviceVec::from_slice(client, &diag_a),
        inv_diag_b: DeviceVec::from_slice(client, &diag_b),
        step: Cell::new(0),
    };

    let gmres_cfg = GmresConfig {
        max_iters: 300,
        restart: 25,
        rtol,
        atol: 0.0,
        reorthogonalize: true,
    };
    let mut x_fgmres = DeviceVec::zeros(client, n_cd);
    let rep_fg = fgmres_solve(
        client,
        &cd_mat,
        &var_precond,
        &b_cd,
        &mut x_fgmres,
        &gmres_cfg,
    )
    .expect("fgmres_solve");
    assert!(rep_fg.converged, "FGMRES did not converge: {rep_fg:?}");
    assert!(
        rel_err(&x_fgmres.to_vec(client).unwrap(), &x_true_cd) < tol,
        "FGMRES err = {:e}",
        rel_err(&x_fgmres.to_vec(client).unwrap(), &x_true_cd)
    );

    // Workspace-reusable FgmresSolver auto-growing restart.
    let mut fg_ws = FgmresSolver::<R, F>::new(client, n_cd, 10);
    let mut x_fg2 = DeviceVec::zeros(client, n_cd);
    let rep_fg2 = fg_ws
        .solve(client, &cd_mat, &var_precond, &b_cd, &mut x_fg2, &gmres_cfg)
        .unwrap();
    assert!(rep_fg2.converged);

    // 2C. FCG with a genuinely variable SPD preconditioner on 2D SPD Poisson.
    let (sp_rp, sp_ci, sp_vals) = build_spd_2d::<F>(10, 10, 0.5);
    let sp_mat = CsrMatrix::from_host(client, n_cd, n_cd, &sp_rp, &sp_ci, &sp_vals).unwrap();
    let mut b_sp = DeviceVec::zeros(client, n_cd);
    sp_mat.apply(client, &x_true_dev, &mut b_sp).unwrap();

    let fcg_cfg = FcgConfig {
        max_iters: 300,
        truncation: 8,
        rtol,
        atol: 0.0,
    };
    let mut x_fcg = DeviceVec::zeros(client, n_cd);
    let rep_fcg = fcg_solve(client, &sp_mat, &var_precond, &b_sp, &mut x_fcg, &fcg_cfg)
        .expect("fcg_solve");
    assert!(rep_fcg.converged, "FCG did not converge: {rep_fcg:?}");
    assert!(
        rel_err(&x_fcg.to_vec(client).unwrap(), &x_true_cd) < tol,
        "FCG err = {:e}",
        rel_err(&x_fcg.to_vec(client).unwrap(), &x_true_cd)
    );
    let mut fcg_ws = FcgSolver::<R, F>::new(client, n_cd, 4);
    let mut x_fcg2 = DeviceVec::zeros(client, n_cd);
    assert!(
        fcg_ws
            .solve(client, &sp_mat, &var_precond, &b_sp, &mut x_fcg2, &fcg_cfg)
            .unwrap()
            .converged
    );

    // 2D. IDR(s) with Jacobi and ILU(0) preconditioners on non-symmetric convection-diffusion.
    let jac = JacobiPreconditioner::from_csr(client, &cd_mat).unwrap();
    let ilu = Ilu0Preconditioner::from_csr(client, &cd_mat).unwrap();
    let idrs_cfg = IdrsConfig {
        max_iters: 300,
        s: 4,
        rtol,
        atol: 0.0,
        angle: 0.7,
    };
    let mut x_idrs = DeviceVec::zeros(client, n_cd);
    let rep_idrs =
        idrs_solve(client, &cd_mat, &jac, &b_cd, &mut x_idrs, &idrs_cfg).expect("idrs_solve");
    assert!(rep_idrs.converged, "IDR(4)+Jacobi failed: {rep_idrs:?}");
    assert!(
        rel_err(&x_idrs.to_vec(client).unwrap(), &x_true_cd) < tol,
        "IDR(4) err = {:e}",
        rel_err(&x_idrs.to_vec(client).unwrap(), &x_true_cd)
    );

    let mut idrs_ws = IdrsSolver::<R, F>::new(client, n_cd, 2);
    let mut x_idrs2 = DeviceVec::zeros(client, n_cd);
    let rep_idrs2 = idrs_ws
        .solve(client, &cd_mat, &ilu, &b_cd, &mut x_idrs2, &idrs_cfg)
        .expect("IdrsSolver+ILU0");
    assert!(rep_idrs2.converged, "IDR(4)+ILU0 failed: {rep_idrs2:?}");
    assert!(
        rel_err(&x_idrs2.to_vec(client).unwrap(), &x_true_cd) < tol,
        "IDR(4)+ILU0 err = {:e}",
        rel_err(&x_idrs2.to_vec(client).unwrap(), &x_true_cd)
    );
}

// ============================================================================
// 3. Mixed-Precision IR for DenseLu, SparseLdlt, SparseLu & GMRES-IR (f64)
// ============================================================================

#[cfg(any(feature = "cuda", feature = "wgpu-spirv"))]
fn test_mixed_precision_refinement<R: Runtime>(client: &ComputeClient<R>) {
    let cfg = RefinementConfig {
        max_iters: 15,
        rtol: 1e-12,
        atol: 0.0,
    };

    // 3A. mixed_precision_dense_lu_solve on non-symmetric dense n = 64.
    let n = 64usize;
    let mut a_col = vec![0.0f64; n * n];
    for c in 0..n {
        for r in 0..n {
            a_col[r + c * n] = if r == c {
                8.0 + 0.1 * (r as f64)
            } else {
                0.3 * det_val(5000 + (r * 73 + c) as u64)
            };
        }
    }
    let a_dense = DenseMatrix::from_col_major(client, n, n, &a_col).unwrap();
    let x_true: Vec<f64> = (0..n).map(|i| det_val(5500 + i as u64)).collect();
    let x_true_dev = DeviceVec::from_slice(client, &x_true);
    let mut b_dev = DeviceVec::zeros(client, n);
    gemv(
        client,
        Transpose::NoTrans,
        1.0f64,
        &a_dense,
        &x_true_dev,
        0.0f64,
        &mut b_dev,
    )
    .unwrap();

    let mut x_lu = DeviceVec::zeros(client, n);
    let rep_lu = mixed_precision_dense_lu_solve(client, &a_dense, &b_dev, &mut x_lu, &cfg)
        .expect("mixed_precision_dense_lu_solve");
    assert!(rep_lu.converged, "dense LU IR failed: {rep_lu:?}");
    assert!(rep_lu.relative_residual < 1e-12);
    assert!(rel_err(&x_lu.to_vec(client).unwrap(), &x_true) < 1e-11);

    // 3B. mixed_precision_sparse_ldlt_solve on symmetric INDEFINITE 12x12 grid.
    let (ind_rp, ind_ci, ind_vals) = build_indefinite_2d::<f64>(12, 12);
    let n_sp = 144usize;
    let a_ind = CsrMatrix::from_host(client, n_sp, n_sp, &ind_rp, &ind_ci, &ind_vals).unwrap();
    let x_sp_true: Vec<f64> = (0..n_sp).map(|i| det_val(6100 + i as u64)).collect();
    let x_sp_dev = DeviceVec::from_slice(client, &x_sp_true);
    let mut b_ind = DeviceVec::zeros(client, n_sp);
    a_ind.apply(client, &x_sp_dev, &mut b_ind).unwrap();

    let mut ldlt_f32 = SparseLdlt::<R, f32>::analyze_with_config(
        client,
        n_sp,
        &ind_rp,
        &ind_ci,
        Ordering::Amd,
        LdltConfig::default(),
    )
    .unwrap();
    let mut x_ldlt = DeviceVec::zeros(client, n_sp);
    let rep_ldlt =
        mixed_precision_sparse_ldlt_solve(client, &a_ind, &mut ldlt_f32, &b_ind, &mut x_ldlt, &cfg)
            .expect("mixed_precision_sparse_ldlt_solve");
    assert!(rep_ldlt.converged, "SparseLdlt IR failed: {rep_ldlt:?}");
    assert!(rep_ldlt.relative_residual < 1e-12);
    assert!(rel_err(&x_ldlt.to_vec(client).unwrap(), &x_sp_true) < 1e-11);

    // 3C. mixed_precision_sparse_lu_solve on non-symmetric convection-diffusion 12x12 grid.
    let (lu_rp, lu_ci, lu_vals) = build_convdiff_2d::<f64>(12, 12, 1.2);
    let a_lu = CsrMatrix::from_host(client, n_sp, n_sp, &lu_rp, &lu_ci, &lu_vals).unwrap();
    let mut b_lu = DeviceVec::zeros(client, n_sp);
    a_lu.apply(client, &x_sp_dev, &mut b_lu).unwrap();

    let mut slu_f32 = SparseLu::<R, f32>::analyze_with_config(
        client,
        n_sp,
        &lu_rp,
        &lu_ci,
        &SparseLuConfig::default(),
    )
    .unwrap();
    let mut x_slu = DeviceVec::zeros(client, n_sp);
    let rep_slu =
        mixed_precision_sparse_lu_solve(client, &a_lu, &mut slu_f32, &b_lu, &mut x_slu, &cfg)
            .expect("mixed_precision_sparse_lu_solve");
    assert!(rep_slu.converged, "SparseLu IR failed: {rep_slu:?}");
    assert!(rep_slu.relative_residual < 1e-12);
    assert!(rel_err(&x_slu.to_vec(client).unwrap(), &x_sp_true) < 1e-11);

    // 3D. Carson–Higham GMRES-IR on an ill-conditioned dense matrix (kappa ~ 1e6) using DenseLu<R, f32>.
    let m_ill = 32usize;
    let mut u_col = vec![0.0f64; m_ill * m_ill];
    for c in 0..m_ill {
        for r in 0..m_ill {
            u_col[r + c * m_ill] = if r == c {
                // Geometrically graded diagonal spanning [1, 1e6].
                10.0f64.powf(6.0 * (c as f64) / ((m_ill - 1) as f64))
            } else if r > c {
                0.2 * det_val(8000 + (r * 41 + c) as u64)
            } else {
                0.15 * det_val(8500 + (r * 41 + c) as u64)
            };
        }
    }
    let a_ill = DenseMatrix::from_col_major(client, m_ill, m_ill, &u_col).unwrap();
    let a_ill_f32 = libresparse::cast_dense::<R, f64, f32>(client, &a_ill);
    let mut dlu_f32 = DenseLu::<R, f32>::new();
    dlu_f32.factorize(client, &a_ill_f32).unwrap();

    let x_ill_true: Vec<f64> = (0..m_ill).map(|i| det_val(9100 + i as u64)).collect();
    let x_ill_dev = DeviceVec::from_slice(client, &x_ill_true);
    let mut b_ill = DeviceVec::zeros(client, m_ill);
    a_ill.apply(client, &x_ill_dev, &mut b_ill).unwrap();

    let mut x_gir = DeviceVec::zeros(client, m_ill);
    let gir_cfg = RefinementConfig {
        max_iters: 20,
        rtol: 1e-12,
        atol: 0.0,
    };
    let rep_gir =
        mixed_precision_gmres_ir_refine(client, &a_ill, &mut dlu_f32, &b_ill, &mut x_gir, &gir_cfg)
            .expect("mixed_precision_gmres_ir_refine");
    assert!(rep_gir.converged, "GMRES-IR failed: {rep_gir:?}");
    assert!(rep_gir.relative_residual < 1e-11);
}

// ============================================================================
// 4. Rank-Revealing Dense Least Squares (`geqp3`, `qr_pivoted_solve`, `gelsd`)
// ============================================================================

fn test_geqp3_and_gelsd<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 5e-4 };

    // 4A. geqp3 factorization on multi-panel tall matrix (m = 96, n = 48, spans > 1 NB=32 panel).
    let (m, n) = (96usize, 48usize);
    let a_host: Vec<F> = (0..m * n)
        .map(|i| F::from_f64_lossy(det_val(12000 + i as u64)))
        .collect();
    let a_orig = DenseMatrix::from_col_major(client, m, n, &a_host).unwrap();
    let mut qr = a_orig.clone_device(client);
    let res = geqp3(client, &mut qr).expect("geqp3 tall");
    assert_eq!(res.jpvt.len(), n);

    // Verify jpvt is a valid permutation of 0..n.
    let mut seen = vec![false; n];
    for &p in &res.jpvt {
        assert!(p < n && !seen[p], "invalid jpvt permutation");
        seen[p] = true;
    }

    // Reconstruct Q * R via ormqr(NoTrans, R_padded) and compare with A * P.
    let qr_host = qr.to_col_major_vec(client).unwrap();
    let mut r_padded = vec![F::new(0.0); m * n];
    for c in 0..n {
        for r in 0..=c.min(m - 1) {
            r_padded[r + c * m] = qr_host[r + c * m];
        }
    }
    // Check non-increasing diagonal magnitudes of R.
    for i in 0..(n - 1) {
        let d0 = qr_host[i + i * m].to_f64_val().abs();
        let d1 = qr_host[(i + 1) + (i + 1) * m].to_f64_val().abs();
        assert!(
            d0 + 1e-5 >= d1,
            "geqp3 R diagonal not non-increasing at {i}: |R[{i},{i}]|={d0:e} < {d1:e}"
        );
    }

    let mut q_times_r = DenseMatrix::from_col_major(client, m, n, &r_padded).unwrap();
    ormqr(client, Transpose::NoTrans, &qr, &res.tau, &mut q_times_r).unwrap();
    let qr_recon = q_times_r.to_col_major_vec(client).unwrap();

    let mut ap_host = vec![F::new(0.0); m * n];
    for (j, &orig_c) in res.jpvt.iter().enumerate() {
        for r in 0..m {
            ap_host[r + j * m] = a_host[r + orig_c * m];
        }
    }
    assert!(
        rel_err(&qr_recon, &ap_host) < tol,
        "geqp3 ||AP - QR||/||A|| = {:e}",
        rel_err(&qr_recon, &ap_host)
    );

    // 4B. Rank-deficient matrix (m = 64, n = 40, exact rank = 15): test geqp3, qr_pivoted_solve, gelsd.
    let (mr, nr, true_rank) = (64usize, 40usize, 15usize);
    let mut u_fac = vec![0.0f64; mr * true_rank];
    let mut v_fac = vec![0.0f64; true_rank * nr];
    for (i, val) in u_fac.iter_mut().enumerate() {
        *val = det_val(15000 + i as u64);
    }
    for (i, val) in v_fac.iter_mut().enumerate() {
        *val = det_val(17000 + i as u64);
    }
    let mut a_rd_col = vec![F::new(0.0); mr * nr];
    for c in 0..nr {
        for r in 0..mr {
            let mut s = 0.0;
            for p in 0..true_rank {
                s += u_fac[r + p * mr] * v_fac[p + c * true_rank];
            }
            a_rd_col[r + c * mr] = F::from_f64_lossy(s);
        }
    }
    let a_rd = DenseMatrix::from_col_major(client, mr, nr, &a_rd_col).unwrap();
    let b_rd_host: Vec<F> = (0..mr)
        .map(|i| F::from_f64_lossy(det_val(19000 + i as u64)))
        .collect();
    let b_rd = DeviceVec::from_slice(client, &b_rd_host);
    let rcond = Some(if F::is_f64() { 1e-10 } else { 1e-4 });

    let qrp = qr_pivoted_solve(client, &a_rd, &b_rd, rcond).expect("qr_pivoted_solve");
    assert_eq!(
        qrp.rank, true_rank,
        "qr_pivoted_solve detected rank {} != {true_rank}",
        qrp.rank
    );

    let gsd = gelsd(client, &a_rd, &b_rd, rcond).expect("gelsd rank-deficient");
    assert_eq!(
        gsd.rank, true_rank,
        "gelsd detected rank {} != {true_rank}",
        gsd.rank
    );

    // Both qr_pivoted_solve and gelsd must achieve identical minimal residual ||A x - b||_2,
    // normal residual A^T (A x - b) == 0, and gelsd must have <= 2-norm of x!
    let mut r_qrp = b_rd.clone_device(client);
    gemv(
        client,
        Transpose::NoTrans,
        F::new(1.0),
        &a_rd,
        &qrp.x,
        F::new(-1.0),
        &mut r_qrp,
    )
    .unwrap();
    let mut r_gsd = b_rd.clone_device(client);
    gemv(
        client,
        Transpose::NoTrans,
        F::new(1.0),
        &a_rd,
        &gsd.x,
        F::new(-1.0),
        &mut r_gsd,
    )
    .unwrap();

    let mut at_r_qrp = DeviceVec::zeros(client, nr);
    gemv(
        client,
        Transpose::Trans,
        F::new(1.0),
        &a_rd,
        &r_qrp,
        F::new(0.0),
        &mut at_r_qrp,
    )
    .unwrap();
    let mut at_r_gsd = DeviceVec::zeros(client, nr);
    gemv(
        client,
        Transpose::Trans,
        F::new(1.0),
        &a_rd,
        &r_gsd,
        F::new(0.0),
        &mut at_r_gsd,
    )
    .unwrap();

    let norm_vec = |v: &[F]| -> f64 {
        v.iter()
            .map(|&x| x.to_f64_val() * x.to_f64_val())
            .sum::<f64>()
            .sqrt()
    };
    let res_qrp = norm_vec(&r_qrp.to_vec(client).unwrap());
    let res_gsd = norm_vec(&r_gsd.to_vec(client).unwrap());
    assert!(
        (res_qrp - res_gsd).abs() / res_gsd.max(1.0) < tol,
        "residual mismatch: qrp={res_qrp:e}, gelsd={res_gsd:e}"
    );
    let b_nrm = norm_vec(&b_rd_host);
    let at_tol = if F::is_f64() { 1e-10 } else { 2e-3 };
    assert!(
        norm_vec(&at_r_qrp.to_vec(client).unwrap()) / b_nrm < at_tol,
        "qr_pivoted_solve normal residual too large"
    );
    assert!(
        norm_vec(&at_r_gsd.to_vec(client).unwrap()) / b_nrm < at_tol,
        "gelsd normal residual too large"
    );

    let x_qrp_norm = norm_vec(&qrp.x.to_vec(client).unwrap());
    let x_gsd_norm = norm_vec(&gsd.x.to_vec(client).unwrap());
    assert!(
        x_gsd_norm <= x_qrp_norm * (1.0 + 1e-4),
        "gelsd solution should be minimum-norm: ||x_gsd||={x_gsd_norm:e} > ||x_qrp||={x_qrp_norm:e}"
    );

    // 4C. Multi-RHS rank-deficient qr_pivoted_solve_mat and gelsd_mat.
    let nrhs = 3usize;
    let b_mat_host: Vec<F> = (0..mr * nrhs)
        .map(|i| F::from_f64_lossy(det_val(21000 + i as u64)))
        .collect();
    let b_mat = DenseMatrix::from_col_major(client, mr, nrhs, &b_mat_host).unwrap();
    let qrp_m = qr_pivoted_solve_mat(client, &a_rd, &b_mat, rcond).unwrap();
    let gsd_m = gelsd_mat(client, &a_rd, &b_mat, rcond).unwrap();
    assert_eq!(qrp_m.rank, true_rank);
    assert_eq!(gsd_m.rank, true_rank);

    // 4D. Underdetermined (m = 20, n = 45) minimum-norm gelsd: A x == b exactly!
    let (mu, nu) = (20usize, 45usize);
    let a_u_host: Vec<F> = (0..mu * nu)
        .map(|i| F::from_f64_lossy(det_val(25000 + i as u64)))
        .collect();
    let a_u = DenseMatrix::from_col_major(client, mu, nu, &a_u_host).unwrap();
    let b_u_host: Vec<F> = (0..mu)
        .map(|i| F::from_f64_lossy(det_val(27000 + i as u64)))
        .collect();
    let b_u = DeviceVec::from_slice(client, &b_u_host);

    let gsd_u = gelsd(client, &a_u, &b_u, None).expect("gelsd underdetermined");
    assert_eq!(gsd_u.rank, mu);
    let mut ax_u = DeviceVec::zeros(client, mu);
    gemv(
        client,
        Transpose::NoTrans,
        F::new(1.0),
        &a_u,
        &gsd_u.x,
        F::new(0.0),
        &mut ax_u,
    )
    .unwrap();
    assert!(
        rel_err(&ax_u.to_vec(client).unwrap(), &b_u_host) < tol,
        "underdetermined gelsd ||Ax - b||/||b|| = {:e}",
        rel_err(&ax_u.to_vec(client).unwrap(), &b_u_host)
    );
}

// ============================================================================
// Backend Test Entrypoints
// ============================================================================

#[cfg(feature = "cuda")]
mod cuda_tests {
    use super::*;
    use cubecl::cuda::{CudaDevice, CudaRuntime};

    fn client() -> ComputeClient<CudaRuntime> {
        CudaRuntime::client(&CudaDevice::new(0))
    }

    #[test]
    fn cuda_tier7_vbsr_and_schur_f32() {
        test_vbsr_spmv_and_schur::<CudaRuntime, f32>(&client());
    }

    #[test]
    fn cuda_tier7_vbsr_and_schur_f64() {
        test_vbsr_spmv_and_schur::<CudaRuntime, f64>(&client());
    }

    #[test]
    fn cuda_tier7_krylov_ext_f32() {
        test_krylov_ext_solvers::<CudaRuntime, f32>(&client());
    }

    #[test]
    fn cuda_tier7_krylov_ext_f64() {
        test_krylov_ext_solvers::<CudaRuntime, f64>(&client());
    }

    #[test]
    fn cuda_tier7_mixed_precision_refinement() {
        test_mixed_precision_refinement::<CudaRuntime>(&client());
    }

    #[test]
    fn cuda_tier7_geqp3_and_gelsd_f32() {
        test_geqp3_and_gelsd::<CudaRuntime, f32>(&client());
    }

    #[test]
    fn cuda_tier7_geqp3_and_gelsd_f64() {
        test_geqp3_and_gelsd::<CudaRuntime, f64>(&client());
    }
}

#[cfg(feature = "wgpu")]
mod wgpu_tests {
    use super::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    fn client() -> ComputeClient<WgpuRuntime> {
        WgpuRuntime::client(&WgpuDevice::default())
    }

    #[test]
    fn wgpu_tier7_vbsr_and_schur_f32() {
        test_vbsr_spmv_and_schur::<WgpuRuntime, f32>(&client());
    }

    #[test]
    fn wgpu_tier7_krylov_ext_f32() {
        test_krylov_ext_solvers::<WgpuRuntime, f32>(&client());
    }

    #[test]
    fn wgpu_tier7_geqp3_and_gelsd_f32() {
        test_geqp3_and_gelsd::<WgpuRuntime, f32>(&client());
    }

    #[cfg(feature = "wgpu-spirv")]
    #[test]
    fn wgpu_spirv_tier7_vbsr_and_schur_f64() {
        test_vbsr_spmv_and_schur::<WgpuRuntime, f64>(&client());
    }

    #[cfg(feature = "wgpu-spirv")]
    #[test]
    fn wgpu_spirv_tier7_krylov_ext_f64() {
        test_krylov_ext_solvers::<WgpuRuntime, f64>(&client());
    }

    #[cfg(feature = "wgpu-spirv")]
    #[test]
    fn wgpu_spirv_tier7_mixed_precision_refinement() {
        test_mixed_precision_refinement::<WgpuRuntime>(&client());
    }

    #[cfg(feature = "wgpu-spirv")]
    #[test]
    fn wgpu_spirv_tier7_geqp3_and_gelsd_f64() {
        test_geqp3_and_gelsd::<WgpuRuntime, f64>(&client());
    }
}
