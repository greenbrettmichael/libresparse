//! Dense linear matrix equation solvers: continuous and discrete Sylvester equations,
//! continuous and discrete (Stein) Lyapunov equations, and Hammarling's direct
//! Cholesky-factor continuous Lyapunov solver.
//!
//! Conventions follow SLICOT, MATLAB (`lyap`, `dlyap`, `lyapchol`, `sylvester`), and
//! linear control-theory standards:
//! - [`sylvester`]: solves the continuous-time Sylvester equation `A X + X B = C` via the
//!   Bartels–Stewart algorithm (real Schur decompositions via [`gees`], quasi-triangular
//!   Sylvester solve, and GPU BLAS-3 back-transformation).
//! - [`dsylvester`]: solves the discrete-time Sylvester equation `A X B + X = C` via real
//!   Schur decompositions, an `O(m² n + m n²)` quasi-triangular block recursion, and GPU
//!   BLAS-3 back-transformation.
//! - [`lyap`]: solves the continuous-time Lyapunov equation `A X + X Aᵀ + Q = 0` via a
//!   single [`gees`] real Schur decomposition, quasi-triangular Lyapunov solve, and GPU
//!   BLAS-3 back-transformation.
//! - [`lyap_chol`]: solves the factored continuous-time Lyapunov equation
//!   `A X + X Aᵀ + B Bᵀ = 0` (for Hurwitz-stable `A`) directly for an upper-triangular
//!   Cholesky factor `R` with `X = Rᵀ R` via Hammarling's method without forming `B Bᵀ` or
//!   squaring `κ(B)`.
//! - [`dlyap`]: solves the discrete-time (Stein) Lyapunov equation `A X Aᵀ - X + Q = 0`
//!   via Barraud's `O(n³)` Schur-based quasi-triangular solver and GPU BLAS-3
//!   back-transformation.
//!
//! ## Typical Applications
//! Dense Lyapunov and Sylvester equations arise throughout linear systems and control
//! theory (controllability and observability Gramians, balanced truncation model order
//! reduction, stability certification, steady-state covariance of continuous/discrete
//! stochastic linear systems, and Newton–Kleinman Algebraic Riccati polishing) as well as
//! invariant-subspace separation and block-diagonalization in numerical linear algebra.
//!
//! All GPU kernels and BLAS/LAPACK calls are 100% portable across CUDA, Vulkan SPIR-V, and
//! WebGPU/WGSL.
//!
//! ## References
//! - R. H. Bartels & G. W. Stewart (1972), *Algorithm 432: Solution of the Matrix Equation
//!   AX + XB = C*, Communications of the ACM 15(9), 820–826.
//! - G. H. Golub, S. Nash & C. Van Loan (1979), *A Hessenberg–Schur Method for the
//!   Problem AX + XB = C*, IEEE Transactions on Automatic Control 24(6), 909–913.
//! - S. J. Hammarling (1982), *Numerical Solution of the Stable, Non-Negative Definite
//!   Lyapunov Equation*, IMA Journal of Numerical Analysis 2(3), 303–323.
//! - A. Y. Barraud (1977), *A Numerical Algorithm to Solve AᵀXA − X = Q*, IEEE
//!   Transactions on Automatic Control 22(5), 883–885.

use cubecl::prelude::*;

use crate::blas3::gemm;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::geev::{SchurJob, gees};
use crate::qr::geqrf;
use crate::spectral_common::{
    cpu_real_schur, dense_to_f64_col_major, dense_transpose_gpu, extract_schur_eigenvalues,
    f64_col_major_to_dense,
};
use crate::types::launch_config_1d;

// ============================================================================
// Portable GPU Helpers
// ============================================================================

/// Extract the upper triangle of an `n x n` column-major matrix (zeroing strict lower entries)
/// and flip rows whose diagonal entry is negative so `R` has a non-negative diagonal.
#[cube(launch_unchecked)]
fn extract_upper_nonneg_diag_kernel<F: Float + CubeElement>(a: &[F], out: &mut [F], n_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    while idx < total {
        let row = idx % n;
        let col = idx / n;
        if row <= col {
            let diag = a[row + row * n];
            let val = a[idx];
            out[idx] = if diag < F::new(0.0_f32) { -val } else { val };
        } else {
            out[idx] = F::new(0.0_f32);
        }
        idx += stride;
    }
}

/// Symmetrize an `n x n` column-major matrix in place: `out = 0.5 * (a + a^T)`.
#[cube(launch_unchecked)]
fn symmetrize_dense_kernel<F: Float + CubeElement>(a: &[F], out: &mut [F], n_u32: u32) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    while idx < total {
        let row = idx % n;
        let col = idx / n;
        out[idx] = F::new(0.5_f32) * (a[row + col * n] + a[col + row * n]);
        idx += stride;
    }
}

pub(crate) fn symmetrize_dense_into_gpu<F: Float + CubeElement>(
    client: &Client,
    a: &DenseMatrix<F>,
    out: &mut DenseMatrix<F>,
) {
    let n = a.nrows();
    debug_assert_eq!(n, a.ncols());
    debug_assert_eq!(n, out.nrows());
    debug_assert_eq!(n, out.ncols());
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        symmetrize_dense_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            out.as_array_arg(),
            n as u32,
        );
    }
}

pub(crate) fn symmetrize_dense_gpu<F: Float + CubeElement>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> DenseMatrix<F> {
    let n = a.nrows();
    debug_assert_eq!(n, a.ncols());
    let mut out = DenseMatrix::<F>::uninit(client, n, n);
    symmetrize_dense_into_gpu(client, a, &mut out);
    out
}

// ============================================================================
// Small Dense Host Linear Algebra Helpers (f64)
// ============================================================================

/// Partition a real Schur quasi-upper-triangular `n x n` matrix (column-major) into diagonal
/// blocks `(start, size)` with `size in {1, 2}`.
pub(crate) fn schur_blocks(n: usize, t: &[f64]) -> Vec<(usize, usize)> {
    let mut blocks = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && t[(i + 1) + i * n] != 0.0 {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }
    blocks
}

/// Solve a tiny `d x d` linear system (`d <= 4`) using Gaussian elimination with complete pivoting.
/// `a` is row-major `d x d`, `b` is length `d`. Returns `Err(SingularMatrix)` if singular.
#[inline]
fn solve_tiny_linear(
    d: usize,
    a: &mut [f64; 16],
    b: &mut [f64; 4],
    x: &mut [f64; 4],
) -> Result<()> {
    let mut col_perm = [0usize, 1, 2, 3];
    for k in 0..d {
        let mut piv_r = k;
        let mut piv_c = k;
        let mut max_v = 0.0_f64;
        for r in k..d {
            for c in k..d {
                let v = a[r * 4 + c].abs();
                if v > max_v {
                    max_v = v;
                    piv_r = r;
                    piv_c = c;
                }
            }
        }
        if max_v <= 1e-300 || !max_v.is_finite() {
            return Err(LibreSparseError::SingularMatrix { pivot: k + 1 });
        }
        if piv_r != k {
            for c in k..d {
                a.swap(k * 4 + c, piv_r * 4 + c);
            }
            b.swap(k, piv_r);
        }
        if piv_c != k {
            for r in 0..d {
                a.swap(r * 4 + k, r * 4 + piv_c);
            }
            col_perm.swap(k, piv_c);
        }
        let diag = a[k * 4 + k];
        for r in (k + 1)..d {
            let f = a[r * 4 + k] / diag;
            a[r * 4 + k] = 0.0;
            for c in (k + 1)..d {
                a[r * 4 + c] -= f * a[k * 4 + c];
            }
            b[r] -= f * b[k];
        }
    }
    let mut y = [0.0_f64; 4];
    for k in (0..d).rev() {
        let mut s = b[k];
        for c in (k + 1)..d {
            s -= a[k * 4 + c] * y[c];
        }
        y[k] = s / a[k * 4 + k];
    }
    for k in 0..d {
        x[col_perm[k]] = y[k];
    }
    Ok(())
}

/// Check whether a column-major `n x n` matrix is symmetric within floating-point tolerance.
fn is_symmetric_f64(n: usize, a: &[f64]) -> bool {
    let mut norm = 0.0_f64;
    let mut diff = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let v = a[i + j * n];
            norm = norm.max(v.abs());
            if i < j {
                diff = diff.max((v - a[j + i * n]).abs());
            }
        }
    }
    diff <= 1e-12 * norm.max(1.0)
}

// ============================================================================
// Quasi-Triangular Matrix Equation Solvers (Host f64 Core)
// ============================================================================

/// Solve the real quasi-upper-triangular continuous Sylvester equation `R Y + Y S = C`
/// in place (`c` is overwritten with `Y`, column-major `m × n`), where `r` (`m × m`) and
/// `s` (`n × n`) are in real Schur form (column-major).
pub(crate) fn solve_quasi_tri_sylvester_f64(
    m: usize,
    n: usize,
    r: &[f64],
    s: &[f64],
    c: &mut [f64],
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let r_blocks = schur_blocks(m, r);
    let s_blocks = schur_blocks(n, s);

    for (jb_idx, &(j0, q)) in s_blocks.iter().enumerate() {
        // Subtract sum_{l < j0} Y[:, l] * S[l, j0..j0+q] for all rows in one contiguous pass.
        if jb_idx > 0 {
            for b in 0..q {
                let col_j = j0 + b;
                let s_col_off = col_j * n;
                for l in 0..j0 {
                    let slj = s[l + s_col_off];
                    if slj == 0.0 {
                        continue;
                    }
                    let y_off = l * m;
                    let c_off = col_j * m;
                    for i in 0..m {
                        c[c_off + i] -= slj * c[y_off + i];
                    }
                }
            }
        }

        // Sweep R blocks from bottom to top.
        for &(i0, p) in r_blocks.iter().rev() {
            // Subtract sum_{k >= i0 + p} R[i0..i0+p, k] * Y[k, j0..j0+q].
            let k_start = i0 + p;
            if k_start < m {
                for b in 0..q {
                    let c_col = (j0 + b) * m;
                    let mut sum0 = 0.0_f64;
                    let mut sum1 = 0.0_f64;
                    for k in k_start..m {
                        let ykj = c[c_col + k];
                        if ykj == 0.0 {
                            continue;
                        }
                        let r_col = k * m;
                        sum0 += r[r_col + i0] * ykj;
                        if p == 2 {
                            sum1 += r[r_col + i0 + 1] * ykj;
                        }
                    }
                    c[c_col + i0] -= sum0;
                    if p == 2 {
                        c[c_col + i0 + 1] -= sum1;
                    }
                }
            }

            // Solve (I_q kron R_ii + S_jj^T kron I_p) vec(Y_ij) = vec(C_ij).
            let d = p * q;
            let mut mat = [0.0_f64; 16];
            let mut rhs = [0.0_f64; 4];
            let mut sol = [0.0_f64; 4];

            for b in 0..q {
                for a in 0..p {
                    let u = a + b * p;
                    rhs[u] = c[(i0 + a) + (j0 + b) * m];
                    for a2 in 0..p {
                        mat[u * 4 + (a2 + b * p)] += r[(i0 + a) + (i0 + a2) * m];
                    }
                    for b2 in 0..q {
                        mat[u * 4 + (a + b2 * p)] += s[(j0 + b2) + (j0 + b) * n];
                    }
                }
            }
            solve_tiny_linear(d, &mut mat, &mut rhs, &mut sol)?;
            for b in 0..q {
                for a in 0..p {
                    c[(i0 + a) + (j0 + b) * m] = sol[a + b * p];
                }
            }
        }
    }

    Ok(())
}

/// Solve the real quasi-upper-triangular continuous Lyapunov equation `R Y + Y Rᵀ = C`
/// in place (`c` is overwritten with `Y`, column-major `n × n`), where `r` (`n × n`) is in real
/// Schur form (column-major). Works for both symmetric and non-symmetric `C`.
pub(crate) fn solve_quasi_tri_lyap_f64(
    n: usize,
    r: &[f64],
    c: &mut [f64],
    symmetric_rhs: bool,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let blocks = schur_blocks(n, r);
    let nb = blocks.len();

    // Sweep j_b from bottom-right to top-left because R^T is lower quasi-triangular.
    for jb_idx in (0..nb).rev() {
        let (j0, q) = blocks[jb_idx];
        let l_start = j0 + q;

        // Subtract sum_{l >= j0 + q} Y[0..row_limit, l] * R[j0..j0+q, l]^T.
        let row_limit = if symmetric_rhs { j0 + q } else { n };
        if l_start < n {
            for b in 0..q {
                let col_j = j0 + b;
                let c_off = col_j * n;
                for l in l_start..n {
                    let rjl = r[col_j + l * n];
                    if rjl == 0.0 {
                        continue;
                    }
                    let y_off = l * n;
                    for i in 0..row_limit {
                        c[c_off + i] -= rjl * c[y_off + i];
                    }
                }
            }
        }

        let ib_top = if symmetric_rhs { jb_idx } else { nb - 1 };
        for ib_idx in (0..=ib_top).rev() {
            let (i0, p) = blocks[ib_idx];
            let k_start = i0 + p;
            if k_start < n {
                for b in 0..q {
                    let col_j = j0 + b;
                    let c_col = col_j * n;
                    let mut sum0 = 0.0_f64;
                    let mut sum1 = 0.0_f64;
                    for k in k_start..n {
                        // When symmetric_rhs, entries below diagonal (k > col_j) are read from
                        // the already-computed upper triangle Y[col_j, k].
                        let ykj = if symmetric_rhs && k > col_j {
                            c[col_j + k * n]
                        } else {
                            c[c_col + k]
                        };
                        if ykj == 0.0 {
                            continue;
                        }
                        let r_col = k * n;
                        sum0 += r[r_col + i0] * ykj;
                        if p == 2 {
                            sum1 += r[r_col + i0 + 1] * ykj;
                        }
                    }
                    c[c_col + i0] -= sum0;
                    if p == 2 {
                        c[c_col + i0 + 1] -= sum1;
                    }
                }
            }

            // Solve R_ii Y_ij + Y_ij R_jj^T = C_ij.
            let d = p * q;
            let mut mat = [0.0_f64; 16];
            let mut rhs = [0.0_f64; 4];
            let mut sol = [0.0_f64; 4];

            for b in 0..q {
                for a in 0..p {
                    let u = a + b * p;
                    rhs[u] = c[(i0 + a) + (j0 + b) * n];
                    for a2 in 0..p {
                        mat[u * 4 + (a2 + b * p)] += r[(i0 + a) + (i0 + a2) * n];
                    }
                    for b2 in 0..q {
                        mat[u * 4 + (a + b2 * p)] += r[(j0 + b) + (j0 + b2) * n];
                    }
                }
            }
            solve_tiny_linear(d, &mut mat, &mut rhs, &mut sol)?;
            for b in 0..q {
                for a in 0..p {
                    let val = sol[a + b * p];
                    c[(i0 + a) + (j0 + b) * n] = val;
                    if symmetric_rhs && ib_idx != jb_idx {
                        c[(j0 + b) + (i0 + a) * n] = val;
                    }
                }
            }
            if symmetric_rhs && ib_idx == jb_idx && p == 2 {
                let avg = 0.5 * (c[i0 + (i0 + 1) * n] + c[(i0 + 1) + i0 * n]);
                c[i0 + (i0 + 1) * n] = avg;
                c[(i0 + 1) + i0 * n] = avg;
            }
        }
    }

    Ok(())
}

/// Solve the real quasi-upper-triangular discrete Sylvester equation `R Y S + Y = C`
/// in place (`c` is overwritten with `Y`, column-major `m × n`), in `O(m² n + m n²)` flops.
pub(crate) fn solve_quasi_tri_dsylvester_f64(
    m: usize,
    n: usize,
    r: &[f64],
    s: &[f64],
    c: &mut [f64],
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let r_blocks = schur_blocks(m, r);
    let s_blocks = schur_blocks(n, s);
    let mut t_panel = vec![0.0_f64; m * 2];

    for &(j0, q) in &s_blocks {
        // Precompute T_panel[0..m, 0..q] = sum_{l < j0} Y[:, l] * S[l, j0..j0+q].
        for v in &mut t_panel[..(m * q)] {
            *v = 0.0;
        }
        if j0 > 0 {
            for b in 0..q {
                let s_col_off = (j0 + b) * n;
                let t_off = b * m;
                for l in 0..j0 {
                    let slj = s[l + s_col_off];
                    if slj == 0.0 {
                        continue;
                    }
                    let y_off = l * m;
                    for i in 0..m {
                        t_panel[t_off + i] += slj * c[y_off + i];
                    }
                }
            }
        }

        for &(i0, p) in r_blocks.iter().rev() {
            // RHS: F = C[I, J] - sum_{k >= i0} R[I, k] * T_panel[k, 0..q].
            let mut rhs = [0.0_f64; 4];
            for b in 0..q {
                let t_off = b * m;
                let mut sum0 = 0.0_f64;
                let mut sum1 = 0.0_f64;
                for k in i0..m {
                    let tkb = t_panel[t_off + k];
                    if tkb == 0.0 {
                        continue;
                    }
                    let r_col = k * m;
                    sum0 += r[r_col + i0] * tkb;
                    if p == 2 {
                        sum1 += r[r_col + i0 + 1] * tkb;
                    }
                }
                rhs[b * p] = c[i0 + (j0 + b) * m] - sum0;
                if p == 2 {
                    rhs[1 + b * p] = c[(i0 + 1) + (j0 + b) * m] - sum1;
                }
            }

            // Solve (S_jj^T kron R_ii + I) vec(Y_ij) = vec(F).
            let d = p * q;
            let mut mat = [0.0_f64; 16];
            let mut sol = [0.0_f64; 4];
            for u in 0..d {
                mat[u * 4 + u] = 1.0;
            }
            for b in 0..q {
                for a in 0..p {
                    let u = a + b * p;
                    for b2 in 0..q {
                        let sb2b = s[(j0 + b2) + (j0 + b) * n];
                        for a2 in 0..p {
                            mat[u * 4 + (a2 + b2 * p)] += r[(i0 + a) + (i0 + a2) * m] * sb2b;
                        }
                    }
                }
            }
            solve_tiny_linear(d, &mut mat, &mut rhs, &mut sol)?;
            for b in 0..q {
                for a in 0..p {
                    c[(i0 + a) + (j0 + b) * m] = sol[a + b * p];
                }
            }
            // Update T_panel[I, 0..q] += Y[I, J] * S[J, J] for rows above i0.
            for b in 0..q {
                let t_off = b * m;
                for a in 0..p {
                    let mut add = 0.0_f64;
                    for b2 in 0..q {
                        add += sol[a + b2 * p] * s[(j0 + b2) + (j0 + b) * n];
                    }
                    t_panel[t_off + i0 + a] += add;
                }
            }
        }
    }

    Ok(())
}

/// Solve the real quasi-upper-triangular discrete Lyapunov (Stein) equation
/// `S Y Sᵀ - Y + Q = 0` (equivalently `Y - S Y Sᵀ = Q`)
/// in place (`q_mat` is overwritten with `Y`, column-major `n × n`), in `O(n³)` flops.
pub(crate) fn solve_quasi_tri_dlyap_f64(
    n: usize,
    s: &[f64],
    q_mat: &mut [f64],
    symmetric_rhs: bool,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let blocks = schur_blocks(n, s);
    let nb = blocks.len();
    let mut t_panel = vec![0.0_f64; n * 2];

    for jb_idx in (0..nb).rev() {
        let (j0, q) = blocks[jb_idx];
        let l_start = j0 + q;

        // Precompute T_panel[0..n, 0..q] = sum_{l >= j0 + q} Y[:, l] * S[j0..j0+q, l]^T.
        for v in &mut t_panel[..(n * q)] {
            *v = 0.0;
        }
        if l_start < n {
            for b in 0..q {
                let row_j = j0 + b;
                let t_off = b * n;
                for l in l_start..n {
                    let sjl = s[row_j + l * n];
                    if sjl == 0.0 {
                        continue;
                    }
                    let y_off = l * n;
                    for i in 0..n {
                        t_panel[t_off + i] += sjl * q_mat[y_off + i];
                    }
                }
            }
        }

        let ib_top = if symmetric_rhs { jb_idx } else { nb - 1 };
        // If symmetric_rhs, populate T_panel[k, 0..q] for k >= j0 + q using already-known Y[k, J]
        // (which is symmetric to Y[J, k], already stored in columns l >= j0 + q).
        if symmetric_rhs && l_start < n {
            for b in 0..q {
                let t_off = b * n;
                for b2 in 0..q {
                    let sbb2 = s[(j0 + b) + (j0 + b2) * n];
                    if sbb2 == 0.0 {
                        continue;
                    }
                    let row_j2 = j0 + b2;
                    for k in l_start..n {
                        // Y[k, j0+b2] == Y[j0+b2, k]
                        t_panel[t_off + k] += q_mat[row_j2 + k * n] * sbb2;
                    }
                }
            }
        }

        for ib_idx in (0..=ib_top).rev() {
            let (i0, p) = blocks[ib_idx];
            // RHS: F = Q[I, J] + sum_{k >= i0} S[I, k] * T_panel[k, 0..q].
            let mut rhs = [0.0_f64; 4];
            for b in 0..q {
                let t_off = b * n;
                let mut sum0 = 0.0_f64;
                let mut sum1 = 0.0_f64;
                for k in i0..n {
                    let tkb = t_panel[t_off + k];
                    if tkb == 0.0 {
                        continue;
                    }
                    let s_col = k * n;
                    sum0 += s[s_col + i0] * tkb;
                    if p == 2 {
                        sum1 += s[s_col + i0 + 1] * tkb;
                    }
                }
                rhs[b * p] = q_mat[i0 + (j0 + b) * n] + sum0;
                if p == 2 {
                    rhs[1 + b * p] = q_mat[(i0 + 1) + (j0 + b) * n] + sum1;
                }
            }

            // Solve (I - S_jj kron S_ii) vec(Y_ij) = vec(F).
            let d = p * q;
            let mut mat = [0.0_f64; 16];
            let mut sol = [0.0_f64; 4];
            for u in 0..d {
                mat[u * 4 + u] = 1.0;
            }
            for b in 0..q {
                for a in 0..p {
                    let u = a + b * p;
                    for b2 in 0..q {
                        let sbb2 = s[(j0 + b) + (j0 + b2) * n];
                        for a2 in 0..p {
                            mat[u * 4 + (a2 + b2 * p)] -= s[(i0 + a) + (i0 + a2) * n] * sbb2;
                        }
                    }
                }
            }
            solve_tiny_linear(d, &mut mat, &mut rhs, &mut sol)?;
            for b in 0..q {
                for a in 0..p {
                    let val = sol[a + b * p];
                    q_mat[(i0 + a) + (j0 + b) * n] = val;
                    if symmetric_rhs && ib_idx != jb_idx {
                        q_mat[(j0 + b) + (i0 + a) * n] = val;
                    }
                }
            }
            if symmetric_rhs && ib_idx == jb_idx && p == 2 {
                let avg = 0.5 * (q_mat[i0 + (i0 + 1) * n] + q_mat[(i0 + 1) + i0 * n]);
                q_mat[i0 + (i0 + 1) * n] = avg;
                q_mat[(i0 + 1) + i0 * n] = avg;
            }
            // Update T_panel[I, 0..q] += Y[I, J] * S[J, J]^T.
            for b in 0..q {
                let t_off = b * n;
                for a in 0..p {
                    let mut add = 0.0_f64;
                    for b2 in 0..q {
                        add += sol[a + b2 * p] * s[(j0 + b) + (j0 + b2) * n];
                    }
                    t_panel[t_off + i0 + a] += add;
                }
            }
        }
    }

    Ok(())
}

/// Host helper for solving a small dense continuous Lyapunov equation `A X + X A^T + Q = 0`
/// (column-major `n x n` `f64`). Used by Kleinman–Newton refinement and low-rank EKSM.
pub(crate) fn solve_dense_lyap_host_f64(n: usize, a: &[f64], q: &[f64]) -> Result<Vec<f64>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    let (s, u, _, _) = cpu_real_schur(n, a);
    // C = -U^T Q U
    let mut tmp = vec![0.0_f64; n * n];
    for j in 0..n {
        for k in 0..n {
            let qkj = q[k + j * n];
            if qkj == 0.0 {
                continue;
            }
            for i in 0..n {
                tmp[i + j * n] -= u[k + i * n] * qkj;
            }
        }
    }
    let mut c = vec![0.0_f64; n * n];
    for j in 0..n {
        for k in 0..n {
            let ukj = u[k + j * n];
            if ukj == 0.0 {
                continue;
            }
            for i in 0..n {
                c[i + j * n] += tmp[i + k * n] * ukj;
            }
        }
    }
    let sym = is_symmetric_f64(n, &c);
    solve_quasi_tri_lyap_f64(n, &s, &mut c, sym)?;
    // X = U Y U^T
    tmp.fill(0.0);
    for j in 0..n {
        for k in 0..n {
            let ykj = c[k + j * n];
            if ykj == 0.0 {
                continue;
            }
            for i in 0..n {
                tmp[i + j * n] += u[i + k * n] * ykj;
            }
        }
    }
    let mut x = vec![0.0_f64; n * n];
    for j in 0..n {
        for k in 0..n {
            let ujk = u[j + k * n];
            if ujk == 0.0 {
                continue;
            }
            for i in 0..n {
                x[i + j * n] += tmp[i + k * n] * ujk;
            }
        }
    }
    if sym {
        for j in 0..n {
            for i in 0..j {
                let avg = 0.5 * (x[i + j * n] + x[j + i * n]);
                x[i + j * n] = avg;
                x[j + i * n] = avg;
            }
        }
    }
    Ok(x)
}

/// Host helper for solving a small dense continuous Sylvester equation `A X + X B = C`
/// (column-major `m x n` `f64`). Used by sparse low-rank Sylvester EKSM.
pub(crate) fn solve_dense_sylvester_host_f64(
    m: usize,
    n: usize,
    a: &[f64],
    b: &[f64],
    c_in: &[f64],
) -> Result<Vec<f64>> {
    if m == 0 || n == 0 {
        return Ok(vec![0.0; m * n]);
    }
    let (r, u, _, _) = cpu_real_schur(m, a);
    let (s, v, _, _) = cpu_real_schur(n, b);
    // C_tilde = U^T C V
    let mut tmp = vec![0.0_f64; m * n];
    for j in 0..n {
        for k in 0..m {
            let ckj = c_in[k + j * m];
            if ckj == 0.0 {
                continue;
            }
            for i in 0..m {
                tmp[i + j * m] += u[k + i * m] * ckj;
            }
        }
    }
    let mut c = vec![0.0_f64; m * n];
    for j in 0..n {
        for k in 0..n {
            let vkj = v[k + j * n];
            if vkj == 0.0 {
                continue;
            }
            for i in 0..m {
                c[i + j * m] += tmp[i + k * m] * vkj;
            }
        }
    }
    solve_quasi_tri_sylvester_f64(m, n, &r, &s, &mut c)?;
    // X = U Y V^T
    tmp.fill(0.0);
    for j in 0..n {
        for k in 0..m {
            let ykj = c[k + j * m];
            if ykj == 0.0 {
                continue;
            }
            for i in 0..m {
                tmp[i + j * m] += u[i + k * m] * ykj;
            }
        }
    }
    let mut x = vec![0.0_f64; m * n];
    for j in 0..n {
        for k in 0..n {
            let vjk = v[j + k * n];
            if vjk == 0.0 {
                continue;
            }
            for i in 0..m {
                x[i + j * m] += tmp[i + k * m] * vjk;
            }
        }
    }
    Ok(x)
}

// ============================================================================
// Hammarling Cholesky-Factor Lyapunov Core (Host f64)
// ============================================================================

/// Reduce a `rows x cols` column-major matrix `a` to an upper-triangular `cols x cols` factor `g`
/// such that `g^T g = a^T a` via Householder QR (padding with zeros when `rows < cols`).
fn host_qr_upper_factor(rows: usize, cols: usize, a_in: &[f64]) -> Vec<f64> {
    let m = rows.max(cols);
    let mut a = vec![0.0_f64; m * cols];
    for j in 0..cols {
        for i in 0..rows {
            a[i + j * m] = a_in[i + j * rows];
        }
    }
    let k_max = rows.min(cols);
    for k in 0..k_max {
        let mut norm_sq = 0.0_f64;
        for i in k..rows {
            let v = a[i + k * m];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            continue;
        }
        let x0 = a[k + k * m];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v_sq = v0 * v0;
        for i in (k + 1)..rows {
            let v = a[i + k * m];
            v_sq += v * v;
        }
        if v_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_sq;
        a[k + k * m] = alpha;
        for j in (k + 1)..cols {
            let mut dot = v0 * a[k + j * m];
            for i in (k + 1)..rows {
                dot += a[i + k * m] * a[i + j * m];
            }
            let scale = beta * dot;
            a[k + j * m] -= scale * v0;
            for i in (k + 1)..rows {
                a[i + j * m] -= scale * a[i + k * m];
            }
        }
        for i in (k + 1)..rows {
            a[i + k * m] = 0.0;
        }
    }
    let mut g = vec![0.0_f64; cols * cols];
    for j in 0..cols {
        for i in 0..=j {
            g[i + j * cols] = a[i + j * m];
        }
    }
    g
}

/// Update an upper-triangular `rem x rem` matrix `g` (embedded at `(off, off)` of `n x n`
/// column-major `g_full`) with an extra `k_rows x rem` row block `y` (row-major `k_rows x rem`)
/// so that `g_new^T g_new = g_old^T g_old + y^T y`, using Givens rotations.
fn givens_qr_update_upper(n: usize, g_full: &mut [f64], off: usize, k_rows: usize, y: &mut [f64]) {
    let rem = n - off;
    for r in 0..k_rows {
        let y_row = r * rem;
        for j in 0..rem {
            let b = y[y_row + j];
            if b == 0.0 {
                continue;
            }
            let gj = off + j;
            let a = g_full[gj + gj * n];
            let hypot = a.hypot(b);
            if hypot == 0.0 {
                continue;
            }
            let c = a / hypot;
            let s = b / hypot;
            g_full[gj + gj * n] = hypot;
            y[y_row + j] = 0.0;
            for l in (j + 1)..rem {
                let gl = off + l;
                let g_val = g_full[gj + gl * n];
                let y_val = y[y_row + l];
                g_full[gj + gl * n] = c * g_val + s * y_val;
                y[y_row + l] = -s * g_val + c * y_val;
            }
        }
    }
}

/// Solve `S^T (U^T U) + (U^T U) S + G^T G = 0` for upper-triangular `U` (`n x n`, column-major),
/// where `S` is upper quasi-triangular Hurwitz-stable and `G` is upper-triangular.
fn hammarling_schur_f64(n: usize, s: &[f64], g_in: &[f64]) -> Result<Vec<f64>> {
    let mut g = g_in.to_vec();
    let mut u = vec![0.0_f64; n * n];
    let blocks = schur_blocks(n, s);

    for (bi, &(i0, k)) in blocks.iter().enumerate() {
        let rem = n - (i0 + k);
        // Check if G_11 is effectively zero.
        let mut g11_norm = 0.0_f64;
        for c in 0..k {
            for r in 0..=c {
                g11_norm = g11_norm.max(g[(i0 + r) + (i0 + c) * n].abs());
            }
        }

        if g11_norm <= 1e-300 {
            // U_11 = 0, U_12 = 0; fold G_12 directly into G_22 via Givens rotations.
            if rem > 0 {
                let mut y = vec![0.0_f64; k * rem];
                for r in 0..k {
                    for c in 0..rem {
                        y[r * rem + c] = g[(i0 + r) + (i0 + k + c) * n];
                    }
                }
                givens_qr_update_upper(n, &mut g, i0 + k, k, &mut y);
            }
            continue;
        }

        // 1. Solve (1, 1) block for upper-triangular U_11 (`k x k`).
        let mut u11 = [0.0_f64; 4]; // col-major k x k
        if k == 1 {
            let s11 = s[i0 + i0 * n];
            if s11 >= 0.0 {
                return Err(LibreSparseError::InvalidConfig(
                    "lyap_chol requires Hurwitz-stable A (all eigenvalues Re(lambda) < 0)"
                        .to_string(),
                ));
            }
            u11[0] = g[i0 + i0 * n].abs() / (-2.0 * s11).sqrt();
            u[i0 + i0 * n] = u11[0];
        } else {
            // 2x2 block: S11^T X11 + X11 S11 = -G11^T G11.
            let g00 = g[i0 + i0 * n];
            let g01 = g[i0 + (i0 + 1) * n];
            let g11 = g[(i0 + 1) + (i0 + 1) * n];
            let rhs_g = [
                -(g00 * g00),
                -(g00 * g01),
                -(g00 * g01),
                -(g01 * g01 + g11 * g11),
            ];
            let s00 = s[i0 + i0 * n];
            let s10 = s[(i0 + 1) + i0 * n];
            let s01 = s[i0 + (i0 + 1) * n];
            let s11 = s[(i0 + 1) + (i0 + 1) * n];
            // Solve (I kron S11^T + S11^T kron I) vec(X11) = vec(-G11^T G11)
            let s11_t = [s00, s01, s10, s11]; // col-major S11^T
            let mut mat = [0.0_f64; 16];
            let mut rhs = rhs_g;
            let mut x11 = [0.0_f64; 4];
            for b in 0..2 {
                for a in 0..2 {
                    let row = a + b * 2;
                    for a2 in 0..2 {
                        mat[row * 4 + (a2 + b * 2)] += s11_t[a + a2 * 2];
                    }
                    for b2 in 0..2 {
                        mat[row * 4 + (a + b2 * 2)] += s11_t[b + b2 * 2];
                    }
                }
            }
            solve_tiny_linear(4, &mut mat, &mut rhs, &mut x11)?;
            let x00 = x11[0].max(0.0);
            let x01 = 0.5 * (x11[1] + x11[2]);
            let x11_d = x11[3].max(0.0);
            let r00 = x00.sqrt();
            let r01 = if r00 > 0.0 { x01 / r00 } else { 0.0 };
            let r11 = (x11_d - r01 * r01).max(0.0).sqrt();
            u11 = [r00, 0.0, r01, r11];
            u[i0 + i0 * n] = r00;
            u[i0 + (i0 + 1) * n] = r01;
            u[(i0 + 1) + (i0 + 1) * n] = r11;
        }

        if rem == 0 {
            continue;
        }

        // Compute U11^{-1}, R1 = G11 * U11^{-1}, and M1^T = (U11 * S11 * U11^{-1})^T.
        let mut u11_inv = [0.0_f64; 4];
        if k == 1 {
            u11_inv[0] = 1.0 / u11[0];
        } else {
            let r00 = u11[0];
            let r01 = u11[2];
            let r11 = u11[3];
            if r00 <= 1e-300 || r11 <= 1e-300 {
                // Degenerate fallback: treat as rank-0 block fold.
                let mut y = vec![0.0_f64; k * rem];
                for r in 0..k {
                    for c in 0..rem {
                        y[r * rem + c] = g[(i0 + r) + (i0 + k + c) * n];
                    }
                }
                givens_qr_update_upper(n, &mut g, i0 + k, k, &mut y);
                continue;
            }
            u11_inv[0] = 1.0 / r00;
            u11_inv[2] = -r01 / (r00 * r11);
            u11_inv[3] = 1.0 / r11;
        }

        // R1 = G11 * U11^{-1} (`k x k`, col-major)
        let mut r1 = [0.0_f64; 4];
        for c in 0..k {
            for r in 0..k {
                let mut sum = 0.0_f64;
                for t in 0..k {
                    sum += g[(i0 + r) + (i0 + t) * n] * u11_inv[t + c * k];
                }
                r1[r + c * k] = sum;
            }
        }

        // M1 = U11 * S11 * U11^{-1} (`k x k`, col-major)
        let mut tmp_m = [0.0_f64; 4];
        for c in 0..k {
            for r in 0..k {
                let mut sum = 0.0_f64;
                for t in 0..k {
                    sum += u11[r + t * k] * s[(i0 + t) + (i0 + c) * n];
                }
                tmp_m[r + c * k] = sum;
            }
        }
        let mut m1 = [0.0_f64; 4];
        for c in 0..k {
            for r in 0..k {
                let mut sum = 0.0_f64;
                for t in 0..k {
                    sum += tmp_m[r + t * k] * u11_inv[t + c * k];
                }
                m1[r + c * k] = sum;
            }
        }

        // 2. Solve M1^T * U12 + U12 * S22 = -(U11 * S12 + R1^T * G12) for U12 (`k x rem`).
        let mut u12 = vec![0.0_f64; k * rem]; // col-major k x rem
        for c in 0..rem {
            let col_g = i0 + k + c;
            for r in 0..k {
                let mut val = 0.0_f64;
                for t in 0..k {
                    val -= u11[r + t * k] * s[(i0 + t) + col_g * n];
                    val -= r1[t + r * k] * g[(i0 + t) + col_g * n];
                }
                u12[r + c * k] = val;
            }
        }

        // Sweep remaining Schur blocks of S22 left-to-right.
        for &(j0, q) in &blocks[(bi + 1)..] {
            let j_rel = j0 - (i0 + k);
            // Subtract sum_{l < j_rel} U12[:, l] * S[i0+k+l, j0..j0+q].
            for b in 0..q {
                let s_col = (j0 + b) * n;
                for l in 0..j_rel {
                    let slj = s[(i0 + k + l) + s_col];
                    if slj == 0.0 {
                        continue;
                    }
                    for r in 0..k {
                        u12[r + (j_rel + b) * k] -= u12[r + l * k] * slj;
                    }
                }
            }
            // Solve M1^T * U12_block + U12_block * S_jj = rhs.
            let d = k * q;
            let mut mat = [0.0_f64; 16];
            let mut rhs = [0.0_f64; 4];
            let mut sol = [0.0_f64; 4];
            for b in 0..q {
                for a in 0..k {
                    let row = a + b * k;
                    rhs[row] = u12[a + (j_rel + b) * k];
                    for a2 in 0..k {
                        // M1^T[a, a2] = M1[a2, a]
                        mat[row * 4 + (a2 + b * k)] += m1[a2 + a * k];
                    }
                    for b2 in 0..q {
                        mat[row * 4 + (a + b2 * k)] += s[(j0 + b2) + (j0 + b) * n];
                    }
                }
            }
            solve_tiny_linear(d, &mut mat, &mut rhs, &mut sol)?;
            for b in 0..q {
                for a in 0..k {
                    let v = sol[a + b * k];
                    u12[a + (j_rel + b) * k] = v;
                    u[(i0 + a) + (j0 + b) * n] = v;
                }
            }
        }

        // 3. Hammarling (2, 2) update: Y = G12 - R1 * U12 (`k x rem`, row-major for Givens).
        let mut y = vec![0.0_f64; k * rem];
        for r in 0..k {
            for c in 0..rem {
                let mut val = g[(i0 + r) + (i0 + k + c) * n];
                for t in 0..k {
                    val -= r1[r + t * k] * u12[t + c * k];
                }
                y[r * rem + c] = val;
            }
        }
        givens_qr_update_upper(n, &mut g, i0 + k, k, &mut y);
    }

    Ok(u)
}

// ============================================================================
// Public GPU Matrix Equation Solvers
// ============================================================================

/// Solve the continuous-time Sylvester equation `A X + X B = C` via the Bartels–Stewart
/// algorithm.
///
/// Reduces `A` and `B` to real Schur form on GPU, solves the resulting quasi-triangular
/// Sylvester system in `f64`, and transforms the solution back on GPU:
/// 1. Real Schur decompositions `A = U R Uᵀ` and `B = V S Vᵀ` via [`gees`].
/// 2. GPU BLAS-3 transformation `C̃ = Uᵀ C V`.
/// 3. Block back-substitution on the quasi-triangular system `R Y + Y S = C̃` in `f64`
///    (handling `1 × 1` and `2 × 2` real Schur blocks with complete-pivoting `≤ 4 × 4`
///    Kronecker solves).
/// 4. GPU BLAS-3 back-transformation `X = U Y Vᵀ`.
///
/// A unique solution exists if and only if `λ_i(A) + λ_j(B) ≠ 0` for all eigenvalue pairs
/// `(λ_i(A), λ_j(B))`.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `m × m` dense coefficient matrix `A`.
/// - `b`: Square `n × n` dense coefficient matrix `B`.
/// - `c`: Dense `m × n` right-hand-side matrix `C`.
///
/// # Returns
/// The dense `m × n` solution matrix `X` satisfying `A X + X B = C` (or an empty `m × n`
/// zero matrix if `m == 0` or `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square, `b` is not square, or
///   `c` does not have shape `m × n`.
/// - [`LibreSparseError::SingularMatrix`] if `A` and `-B` share a common eigenvalue
///   (`λ_i(A) + λ_j(B) ≈ 0`), making the Sylvester operator singular.
/// - Propagates any GPU BLAS/LAPACK or host-transfer error from [`gees`] or [`gemm`].
///
/// # References
/// - R. H. Bartels & G. W. Stewart (1972), *Algorithm 432: Solution of the Matrix Equation
///   AX + XB = C*, Communications of the ACM 15(9), 820–826.
/// - G. H. Golub, S. Nash & C. Van Loan (1979), *A Hessenberg–Schur Method for the
///   Problem AX + XB = C*, IEEE Transactions on Automatic Control 24(6), 909–913.
pub fn sylvester<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    c: &DenseMatrix<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "sylvester")?;
    let m = a.nrows();
    let n = b.nrows();
    if a.ncols() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sylvester: A must be square",
            expected: m,
            actual: a.ncols(),
        });
    }
    if b.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sylvester: B must be square",
            expected: n,
            actual: b.ncols(),
        });
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "sylvester: C must be m x n",
            expected: m * n,
            actual: c.nrows() * c.ncols(),
        });
    }
    if m == 0 || n == 0 {
        return Ok(DenseMatrix::<F>::zeros(client, m, n));
    }

    let schur_a = gees(client, a, SchurJob::SchurAndVectors)?;
    let schur_b = gees(client, b, SchurJob::SchurAndVectors)?;
    let u = schur_a
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces U");
    let v = schur_b
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces V");

    // C_tilde = U^T * C * V on GPU.
    let mut tmp = DenseMatrix::<F>::zeros(client, m, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        u,
        c,
        F::new(0.0),
        &mut tmp,
    )?;
    let mut c_tilde = DenseMatrix::<F>::zeros(client, m, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &tmp,
        v,
        F::new(0.0),
        &mut c_tilde,
    )?;

    // Solve R * Y + Y * S = C_tilde.
    let r_h = dense_to_f64_col_major(client, &schur_a.schur_form)?;
    let s_h = dense_to_f64_col_major(client, &schur_b.schur_form)?;
    let mut y_h = dense_to_f64_col_major(client, &c_tilde)?;
    solve_quasi_tri_sylvester_f64(m, n, &r_h, &s_h, &mut y_h)?;
    let y = f64_col_major_to_dense::<F>(client, m, n, &y_h)?;

    // X = U * Y * V^T on GPU.
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        u,
        &y,
        F::new(0.0),
        &mut tmp,
    )?;
    let mut x = DenseMatrix::<F>::zeros(client, m, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::Trans,
        F::new(1.0),
        &tmp,
        v,
        F::new(0.0),
        &mut x,
    )?;
    Ok(x)
}

/// Solve the discrete-time Sylvester equation `A X B + X = C` via real Schur reduction.
///
/// Reduces `A` and `B` to real Schur form on GPU, solves the resulting quasi-triangular
/// discrete Sylvester system in `f64` in `O(m² n + m n²)` flops, and transforms the solution
/// back on GPU:
/// 1. Real Schur decompositions `A = U R Uᵀ` and `B = V S Vᵀ` via [`gees`].
/// 2. GPU BLAS-3 transformation `C̃ = Uᵀ C V`.
/// 3. Block back-substitution on `R Y S + Y = C̃` in `f64`, handling `1 × 1` and `2 × 2`
///    real Schur blocks via complete-pivoting `≤ 4 × 4` Kronecker solves.
/// 4. GPU BLAS-3 back-transformation `X = U Y Vᵀ`.
///
/// A unique solution exists if and only if `λ_i(A) · λ_j(B) ≠ -1` for all eigenvalue pairs
/// `(λ_i(A), λ_j(B))`.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `m × m` dense coefficient matrix `A`.
/// - `b`: Square `n × n` dense coefficient matrix `B`.
/// - `c`: Dense `m × n` right-hand-side matrix `C`.
///
/// # Returns
/// The dense `m × n` solution matrix `X` satisfying `A X B + X = C` (or an empty `m × n`
/// zero matrix if `m == 0` or `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square, `b` is not square, or
///   `c` does not have shape `m × n`.
/// - [`LibreSparseError::SingularMatrix`] if `λ_i(A) · λ_j(B) ≈ -1` for some eigenvalue
///   pair, making the discrete Sylvester operator singular.
/// - Propagates any GPU BLAS/LAPACK or host-transfer error from [`gees`] or [`gemm`].
///
/// # References
/// - G. H. Golub, S. Nash & C. Van Loan (1979), *A Hessenberg–Schur Method for the
///   Problem AX + XB = C*, IEEE Transactions on Automatic Control 24(6), 909–913.
/// - A. Barraud (1977), *A Numerical Algorithm to Solve Aᵀ X A - X = Q*, IEEE Transactions
///   on Automatic Control 22(5), 883–885.
/// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM.
pub fn dsylvester<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    c: &DenseMatrix<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "dsylvester")?;
    let m = a.nrows();
    let n = b.nrows();
    if a.ncols() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dsylvester: A must be square",
            expected: m,
            actual: a.ncols(),
        });
    }
    if b.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dsylvester: B must be square",
            expected: n,
            actual: b.ncols(),
        });
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dsylvester: C must be m x n",
            expected: m * n,
            actual: c.nrows() * c.ncols(),
        });
    }
    if m == 0 || n == 0 {
        return Ok(DenseMatrix::<F>::zeros(client, m, n));
    }

    let schur_a = gees(client, a, SchurJob::SchurAndVectors)?;
    let schur_b = gees(client, b, SchurJob::SchurAndVectors)?;
    let u = schur_a
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces U");
    let v = schur_b
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces V");

    let mut tmp = DenseMatrix::<F>::zeros(client, m, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        u,
        c,
        F::new(0.0),
        &mut tmp,
    )?;
    let mut c_tilde = DenseMatrix::<F>::zeros(client, m, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &tmp,
        v,
        F::new(0.0),
        &mut c_tilde,
    )?;

    let r_h = dense_to_f64_col_major(client, &schur_a.schur_form)?;
    let s_h = dense_to_f64_col_major(client, &schur_b.schur_form)?;
    let mut y_h = dense_to_f64_col_major(client, &c_tilde)?;
    solve_quasi_tri_dsylvester_f64(m, n, &r_h, &s_h, &mut y_h)?;
    let y = f64_col_major_to_dense::<F>(client, m, n, &y_h)?;

    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        u,
        &y,
        F::new(0.0),
        &mut tmp,
    )?;
    let mut x = DenseMatrix::<F>::zeros(client, m, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::Trans,
        F::new(1.0),
        &tmp,
        v,
        F::new(0.0),
        &mut x,
    )?;
    Ok(x)
}

/// Solve the continuous-time Lyapunov equation `A X + X Aᵀ + Q = 0` via the
/// Bartels–Stewart algorithm.
///
/// Uses a single real Schur decomposition on GPU and solves the reduced quasi-triangular
/// Lyapunov system in `f64`:
/// 1. Real Schur decomposition `A = U R Uᵀ` via [`gees`].
/// 2. GPU BLAS-3 transformation `Q̃ = -Uᵀ Q U`.
/// 3. Block back-substitution on `R Y + Y Rᵀ = Q̃` in `f64` (exploiting symmetry when `Q̃`
///    is symmetric within `1e-12 · max(‖Q̃‖_max, 1)`).
/// 4. GPU BLAS-3 back-transformation `X = U Y Uᵀ` (followed by explicit GPU symmetrization
///    when `Q` is symmetric).
///
/// Works for both symmetric and non-symmetric `Q`, provided `λ_i(A) + λ_j(A) ≠ 0` for all
/// eigenvalue pairs. When `A` is Hurwitz-stable (`Re(λ_i(A)) < 0`) and `Q ≽ 0`, the unique
/// solution `X` is symmetric positive semidefinite.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `n × n` dense coefficient matrix `A`.
/// - `q`: Square `n × n` dense right-hand-side matrix `Q` (symmetric or general).
///
/// # Returns
/// The dense `n × n` solution matrix `X` satisfying `A X + X Aᵀ + Q = 0` (or an empty
/// `0 × 0` matrix if `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `q` does not have
///   shape `n × n`.
/// - [`LibreSparseError::SingularMatrix`] if `λ_i(A) + λ_j(A) ≈ 0` for some eigenvalue
///   pair (e.g., imaginary-axis or opposing eigenvalues).
/// - Propagates any GPU BLAS/LAPACK or host-transfer error from [`gees`] or [`gemm`].
///
/// # References
/// - R. H. Bartels & G. W. Stewart (1972), *Algorithm 432: Solution of the Matrix Equation
///   AX + XB = C*, Communications of the ACM 15(9), 820–826.
/// - B. N. Datta (2004), *Numerical Methods for Linear Control Systems*, Elsevier.
pub fn lyap<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    q: &DenseMatrix<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "lyap")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lyap: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lyap: Q must be n x n",
            expected: n * n,
            actual: q.nrows() * q.ncols(),
        });
    }
    if n == 0 {
        return Ok(DenseMatrix::<F>::zeros(client, 0, 0));
    }

    let schur = gees(client, a, SchurJob::SchurAndVectors)?;
    let u = schur
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces U");

    // C = -U^T * Q * U on GPU.
    let mut tmp = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(-1.0),
        u,
        q,
        F::new(0.0),
        &mut tmp,
    )?;
    let mut c = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &tmp,
        u,
        F::new(0.0),
        &mut c,
    )?;

    let r_h = dense_to_f64_col_major(client, &schur.schur_form)?;
    let mut y_h = dense_to_f64_col_major(client, &c)?;
    let sym = is_symmetric_f64(n, &y_h);
    solve_quasi_tri_lyap_f64(n, &r_h, &mut y_h, sym)?;
    let y = f64_col_major_to_dense::<F>(client, n, n, &y_h)?;

    // X = U * Y * U^T on GPU.
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        u,
        &y,
        F::new(0.0),
        &mut tmp,
    )?;
    let mut x = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::Trans,
        F::new(1.0),
        &tmp,
        u,
        F::new(0.0),
        &mut x,
    )?;
    if sym {
        Ok(symmetrize_dense_gpu(client, &x))
    } else {
        Ok(x)
    }
}

/// Solve the factored continuous-time Lyapunov equation `A X + X Aᵀ + B Bᵀ = 0` directly for
/// an upper-triangular Cholesky factor `R ∈ ℝ^(n × n)` (`X = Rᵀ R`) via Hammarling's method.
///
/// Rewrites the equation as `Mᵀ (Rᵀ R) + (Rᵀ R) M + Cᵀ C = 0` with `M = Aᵀ` and `C = Bᵀ`,
/// avoiding explicit formation of `B Bᵀ` (which would square the condition number of `B` and
/// could lose positive-semidefiniteness in floating-point arithmetic):
/// 1. Real Schur decomposition `Aᵀ = U S Uᵀ` via [`gees`], verifying Hurwitz stability
///    (`Re(λ(A)) < 0`).
/// 2. GPU transformation `C̃ = Bᵀ U` and Householder QR reduction to an upper-triangular
///    factor `G` (`Gᵀ G = C̃ᵀ C̃`).
/// 3. Hammarling's block recursion in `f64` solving `Sᵀ (U_sᵀ U_s) + (U_sᵀ U_s) S + Gᵀ G = 0`
///    for upper-triangular `U_s` using Givens QR updates across `1 × 1` and `2 × 2` Schur
///    blocks.
/// 4. GPU back-transformation `P = U_s Uᵀ` and QR factorization via [`geqrf`], extracting
///    the upper-triangular factor `R` with non-negative diagonal entries.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `n × n` dense Hurwitz-stable coefficient matrix `A` (`Re(λ(A)) < 0`).
/// - `b`: Dense `n × p` right-hand-side factor `B` (any `p >= 0`).
///
/// # Returns
/// An upper-triangular dense `n × n` matrix `R` with non-negative diagonal entries such that
/// `X = Rᵀ R` satisfies `A X + X Aᵀ + B Bᵀ = 0` (returns an `n × n` zero matrix if `p == 0`,
/// or `0 × 0` if `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b.nrows() != a.nrows()`.
/// - [`LibreSparseError::InvalidConfig`] if `A` is not Hurwitz-stable (any eigenvalue has
///   `Re(λ) >= 0`).
/// - [`LibreSparseError::SingularMatrix`] if a `2 × 2` Schur block solve encounters a
///   singular Kronecker system.
/// - Propagates any GPU BLAS/LAPACK or host-transfer error from [`gees`], [`gemm`], or
///   [`geqrf`].
///
/// # References
/// - S. J. Hammarling (1982), *Numerical Solution of the Stable, Non-Negative Definite
///   Lyapunov Equation*, IMA Journal of Numerical Analysis 2(3), 303–323.
/// - N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (2nd ed.), SIAM.
pub fn lyap_chol<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "lyap_chol")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lyap_chol: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "lyap_chol: B must have n rows",
            expected: n,
            actual: b.nrows(),
        });
    }
    let p = b.ncols();
    if n == 0 {
        return Ok(DenseMatrix::<F>::zeros(client, 0, 0));
    }
    if p == 0 {
        return Ok(DenseMatrix::<F>::zeros(client, n, n));
    }

    // Rewrite A (R^T R) + (R^T R) A^T + B B^T = 0 as M^T (R^T R) + (R^T R) M + C^T C = 0
    // with M = A^T and C = B^T (`p x n`).
    let a_t = dense_transpose_gpu(client, a);
    let schur = gees(client, &a_t, SchurJob::SchurAndVectors)?;
    let u = schur
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces U");

    let s_h = dense_to_f64_col_major(client, &schur.schur_form)?;
    let (eigs_re, _) = extract_schur_eigenvalues(n, &s_h);
    if eigs_re.iter().any(|&re| re >= 0.0) {
        return Err(LibreSparseError::InvalidConfig(
            "lyap_chol requires Hurwitz-stable A (all eigenvalues Re(lambda) < 0)".to_string(),
        ));
    }

    // C_tilde = B^T * U (`p x n`) on GPU.
    let mut c_tilde = DenseMatrix::<F>::zeros(client, p, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        b,
        u,
        F::new(0.0),
        &mut c_tilde,
    )?;
    let c_tilde_h = dense_to_f64_col_major(client, &c_tilde)?;
    let g_h = host_qr_upper_factor(p, n, &c_tilde_h);
    let us_h = hammarling_schur_f64(n, &s_h, &g_h)?;
    let us = f64_col_major_to_dense::<F>(client, n, n, &us_h)?;

    // P = U_s * U^T on GPU, then GPU QR P = Q_f * R => R^T R = U * U_s^T * U_s * U^T = X.
    let mut p_mat = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::Trans,
        F::new(1.0),
        &us,
        u,
        F::new(0.0),
        &mut p_mat,
    )?;
    let _tau = geqrf(client, &mut p_mat)?;

    let r_out = DenseMatrix::<F>::zeros(client, n, n);
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        extract_upper_nonneg_diag_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            p_mat.as_array_arg(),
            r_out.as_array_arg(),
            n as u32,
        );
    }
    Ok(r_out)
}

/// Solve the discrete-time (Stein) Lyapunov equation `A X Aᵀ - X + Q = 0` via Barraud's
/// real Schur algorithm.
///
/// Uses a single real Schur decomposition on GPU and solves the reduced quasi-triangular
/// Stein system in `f64` in `O(n³)` flops:
/// 1. Real Schur decomposition `A = U S Uᵀ` via [`gees`].
/// 2. GPU BLAS-3 transformation `Q̃ = Uᵀ Q U`.
/// 3. Barraud's block back-substitution on `S Y Sᵀ - Y + Q̃ = 0` in `f64` (exploiting
///    symmetry when `Q̃` is symmetric within `1e-12 · max(‖Q̃‖_max, 1)`).
/// 4. GPU BLAS-3 back-transformation `X = U Y Uᵀ` (followed by explicit GPU symmetrization
///    when `Q` is symmetric).
///
/// A unique solution exists if and only if `λ_i(A) · λ_j(A) ≠ 1` for all eigenvalue pairs.
/// When `A` is Schur-stable (`|λ_i(A)| < 1`) and `Q ≽ 0`, the unique solution `X` is
/// symmetric positive semidefinite.
///
/// # Parameters
/// - `client`: Active CubeCL compute client.
/// - `a`: Square `n × n` dense coefficient matrix `A`.
/// - `q`: Square `n × n` dense right-hand-side matrix `Q` (symmetric or general).
///
/// # Returns
/// The dense `n × n` solution matrix `X` satisfying `A X Aᵀ - X + Q = 0` (or an empty
/// `0 × 0` matrix if `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `q` does not have
///   shape `n × n`.
/// - [`LibreSparseError::SingularMatrix`] if `λ_i(A) · λ_j(A) ≈ 1` for some eigenvalue
///   pair (e.g., eigenvalues on the unit circle or reciprocal pairs).
/// - Propagates any GPU BLAS/LAPACK or host-transfer error from [`gees`] or [`gemm`].
///
/// # References
/// - A. Barraud (1977), *A Numerical Algorithm to Solve Aᵀ X A - X = Q*, IEEE Transactions
///   on Automatic Control 22(5), 883–885.
/// - B. N. Datta (2004), *Numerical Methods for Linear Control Systems*, Elsevier.
pub fn dlyap<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    q: &DenseMatrix<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "dlyap")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dlyap: A must be square",
            expected: n,
            actual: a.ncols(),
        });
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "dlyap: Q must be n x n",
            expected: n * n,
            actual: q.nrows() * q.ncols(),
        });
    }
    if n == 0 {
        return Ok(DenseMatrix::<F>::zeros(client, 0, 0));
    }

    let schur = gees(client, a, SchurJob::SchurAndVectors)?;
    let u = schur
        .schur_vectors
        .as_ref()
        .expect("SchurAndVectors produces U");

    // Q_tilde = U^T * Q * U on GPU.
    let mut tmp = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        F::new(1.0),
        u,
        q,
        F::new(0.0),
        &mut tmp,
    )?;
    let mut q_tilde = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &tmp,
        u,
        F::new(0.0),
        &mut q_tilde,
    )?;

    let s_h = dense_to_f64_col_major(client, &schur.schur_form)?;
    let mut y_h = dense_to_f64_col_major(client, &q_tilde)?;
    let sym = is_symmetric_f64(n, &y_h);
    solve_quasi_tri_dlyap_f64(n, &s_h, &mut y_h, sym)?;
    let y = f64_col_major_to_dense::<F>(client, n, n, &y_h)?;

    // X = U * Y * U^T on GPU.
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        u,
        &y,
        F::new(0.0),
        &mut tmp,
    )?;
    let mut x = DenseMatrix::<F>::zeros(client, n, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::Trans,
        F::new(1.0),
        &tmp,
        u,
        F::new(0.0),
        &mut x,
    )?;
    if sym {
        Ok(symmetrize_dense_gpu(client, &x))
    } else {
        Ok(x)
    }
}
