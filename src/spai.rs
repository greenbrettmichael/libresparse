//! Sparse Approximate Inverse (`SPAI`) and Factorized Sparse Approximate Inverse
//! (`AINV` / `SAINV`) preconditioners with **100% triangular-solve-free** GPU apply.
//!
//! Unlike incomplete factorizations (`IC` / `ILU`), approximate inverse preconditioners apply
//! `z = M r` purely via GPU `SpMV` (and block preconditioning `Z = M R` purely via GPU `SpMM`).
//! Because there are **zero sparse triangular solves** and **zero DAG wavefront barriers**,
//! [`Preconditioner::apply`] and [`Preconditioner::apply_mat`] achieve full GPU parallelism even
//! on matrices with irregular graphs, deep triangular DAGs, or strong nonsymmetry, and pair
//! naturally with block Krylov solvers and [`lobpcg_solve`](crate::lobpcg_solve):
//!
//! - [`SpaiPreconditioner`]: Frobenius-norm Left Sparse Approximate Inverse minimizing
//!   `‖M A - I‖_F² = ∑_i ‖m_iᵀ A - e_iᵀ‖_2²` via `n` independent row-wise least-squares solves:
//!   - [`SpaiPattern::SparsityOfA`] and [`SpaiPattern::PowerOfA`]: **100% GPU-native setup and
//!     zero-allocation GPU [`SpaiPreconditioner::refactorize`]** via GPU Gram matrix `H = A Aᵀ`
//!     ([`CsrSpgemmPlan`]) + warp-parallel batched Cholesky normal-equations solve in shared
//!     memory (with automatic exact host `f64` Householder QR fallback for rare hub rows wider
//!     than `36` nonzeros).
//!   - [`SpaiPattern::Adaptive`]: Grote & Huckle (1997) adaptive residual-reduction pattern
//!     enrichment solved via exact `f64` Householder QR least squares per row.
//!   - Single `csr_spmv` apply (`z = M r`) and single `csr_spmm` block apply (`Z = M R`). Best
//!     paired with [`gmres_solve`](crate::gmres_solve), [`fgmres_solve`](crate::fgmres_solve),
//!     [`bicgstab_solve`](crate::bicgstab_solve), and [`idrs_solve`](crate::idrs_solve) because
//!     `M` is generally nonsymmetric even when `A` is symmetric.
//! - [`AinvPreconditioner`]: Factored Sparse Approximate Inverse via sparse `A`-biconjugation:
//!   - **Stabilized SPD `SAINV`** (`symmetric: true`, Benzi, Cullum & Tůma 2000; Benzi & Tůma
//!     2003): `M = Z D⁻¹ Zᵀ` with `d_j = z_jᵀ A z_j > 0`, mathematically guaranteed positive
//!     definite and breakdown-free for any SPD matrix — ideal for [`pcg_solve`](crate::pcg_solve)
//!     and [`lobpcg_solve`](crate::lobpcg_solve).
//!   - **Nonsymmetric `AINV`** (`symmetric: false`, Benzi, Meyer & Tůma 1996): `M = Z D⁻¹ Wᵀ`
//!     for [`gmres_solve`](crate::gmres_solve) and [`bicgstab_solve`](crate::bicgstab_solve).
//!   - Pure GPU apply: 2 `csr_spmv` launches and 1 diagonal scale kernel (or 2 `csr_spmm` launches
//!     and 1 row scale for `apply_mat`), with optional symmetric reordering fused into `Z` and `Wᵀ`
//!     at zero extra apply cost.
//!
//! All GPU kernels use `≤ 7` storage buffers, `≤ 6 KB` shared memory, zero `u64`, and zero
//! floating-point atomics for full portability across CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
//!
//! # References
//! - M. J. Grote and T. Huckle, *Parallel Preconditioning with Sparse Approximate Inverses*,
//!   SIAM J. Sci. Comput., 18(3):838–853, 1997.
//! - M. Benzi, C. D. Meyer, and M. Tůma, *A Sparse Approximate Inverse Preconditioner for the
//!   Conjugate Gradient Method*, SIAM J. Sci. Comput., 17(5):1135–1149, 1996.
//! - M. Benzi, J. K. Cullum, and M. Tůma, *Robust Approximate Inverse Preconditioning for the
//!   Conjugate Gradient Method*, SIAM J. Sci. Comput., 22(4):1318–1332, 2000.
//! - M. Benzi and M. Tůma, *A Robust Incomplete Factorization Preconditioner for Positive
//!   Definite Matrices*, Numer. Linear Algebra Appl., 10(5–6):385–400, 2003.
//! - R. Bridson and W.-P. Tang, *Ordering, Anisotropy, and Factored Sparse Approximate
//!   Inverses*, SIAM J. Sci. Comput., 21(3):867–882, 1999.

use core::mem::size_of;

use cubecl::prelude::*;

use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::equilibration::{scale_raw_mat_rows, scale_vec_with_device_factors};
use crate::error::{LibreSparseError, Result};
use crate::ordering::{Ordering, build_permuted_csr_pattern, resolve_square_ordering};
use crate::radix_sort::grid_2d_for_blocks;
use crate::spgemm::{CsrSpgemmPlan, csr_spgemm};
use crate::spmm::{CsrTransposePlan, csr_spmm};
use crate::spmv::csr_spmv;
use crate::traits::Preconditioner;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

/// Maximum SPAI row width solved directly in GPU shared memory (1 warp of 32 threads per row).
/// Packed lower triangle of `36 x 36` = 666 scalars (`5.3 KB` in `f64`, `2.6 KB` in `f32`, well
/// below WebGPU's 16 KB shared-memory limit). Wider hub rows automatically fall back to exact
/// host `f64` Householder QR.
const SPAI_MAX_GPU_S: usize = 36;
const SPAI_PACKED_TRI_LEN: usize = SPAI_MAX_GPU_S * (SPAI_MAX_GPU_S + 1) / 2;
const SPAI_WG_THREADS: u32 = 32;

// ============================================================================
// Public Configuration Types
// ============================================================================

/// Sparsity pattern selection strategy for [`SpaiPreconditioner`].
///
/// Determines the prescribed or adaptively discovered support `J_i` of each row `m_iᵀ` in the
/// left sparse approximate inverse `M ≈ A⁻¹`.
///
/// # References
/// - M. J. Grote and T. Huckle, *Parallel Preconditioning with Sparse Approximate Inverses*,
///   SIAM J. Sci. Comput., 18(3):838–853, 1997.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SpaiPattern {
    /// Static sparsity pattern matching `S(A)` augmented with a mandatory diagonal (default).
    ///
    /// Fastest setup and supports 100% GPU construction plus zero-allocation GPU
    /// [`SpaiPreconditioner::refactorize`].
    #[default]
    SparsityOfA,
    /// Static sparsity pattern matching the union `S(I + A + ... + A^p)` computed via GPU
    /// [`csr_spgemm`] (clamped to `p >= 1`).
    ///
    /// Typically `PowerOfA(2)` yields substantially stronger preconditioning than
    /// `SparsityOfA` while remaining 100% GPU-refactorizable via
    /// [`SpaiPreconditioner::refactorize`].
    PowerOfA(usize),
    /// Grote–Huckle (1997) adaptive pattern enrichment via exact `f64` Householder QR.
    ///
    /// Starts from the diagonal entry and greedily adds candidate column indices maximizing
    /// 1-step reduction in `‖m_iᵀ A - e_iᵀ‖_2` until either `residual_tol` or `max_nnz_per_row`
    /// is reached. Does not support [`SpaiPreconditioner::refactorize`] (rebuild via
    /// [`SpaiPreconditioner::from_csr_with_config`]).
    Adaptive {
        /// Maximum number of nonzeros allowed per row of `M` (clamped to `>= 1`).
        max_nnz_per_row: usize,
        /// Target per-row Euclidean least-squares residual `‖m_iᵀ A - e_iᵀ‖_2` (clamped to `>= 0.0`).
        residual_tol: f64,
    },
}

/// Configuration for [`SpaiPreconditioner`].
///
/// Controls the sparsity pattern strategy and Tikhonov regularization for the independent
/// row-wise least-squares problems minimizing `‖M A - I‖_F²`.
#[derive(Debug, Clone, Copy)]
pub struct SpaiConfig {
    /// Sparsity pattern strategy (default: [`SpaiPattern::SparsityOfA`]).
    pub pattern: SpaiPattern,
    /// Tikhonov ridge regularization `λ ≥ 0` added to the local normal equations
    /// `(A_{J,:} A_{J,:}ᵀ + λ I)` (or used as a pivot threshold in QR fallback) for numerical
    /// robustness on rank-deficient or ill-conditioned subblocks (default: `1e-12`).
    pub regularization: f64,
}

impl Default for SpaiConfig {
    fn default() -> Self {
        Self {
            pattern: SpaiPattern::SparsityOfA,
            regularization: 1.0e-12,
        }
    }
}

/// Configuration for [`AinvPreconditioner`] (Factorized Sparse Approximate Inverse `SAINV` / `AINV`).
///
/// Controls drop-tolerance sparsification, per-column fill caps, symmetric SPD stabilization vs.
/// nonsymmetric two-sided `A`-biconjugation, and fill-reducing symmetric reordering.
///
/// # References
/// - M. Benzi, C. D. Meyer, and M. Tůma, *A Sparse Approximate Inverse Preconditioner for the
///   Conjugate Gradient Method*, SIAM J. Sci. Comput., 17(5):1135–1149, 1996.
/// - M. Benzi, J. K. Cullum, and M. Tůma, *Robust Approximate Inverse Preconditioning for the
///   Conjugate Gradient Method*, SIAM J. Sci. Comput., 22(4):1318–1332, 2000.
/// - R. Bridson and W.-P. Tang, *Ordering, Anisotropy, and Factored Sparse Approximate
///   Inverses*, SIAM J. Sci. Comput., 21(3):867–882, 1999.
#[derive(Debug, Clone)]
pub struct AinvConfig {
    /// Magnitude drop tolerance for strictly upper off-diagonal entries of the inverse factors
    /// `Z` (and `W` when `symmetric == false`) during sparse `A`-biconjugation (default: `0.05`).
    pub drop_tol: f64,
    /// Maximum number of off-diagonal entries retained per column of `Z` (and `W`) after
    /// drop-tolerance filtering (default: `32`).
    pub max_nnz_per_col: usize,
    /// If `true` (default), computes Benzi–Cullum–Tůma stabilized SPD `SAINV` (`M = Z D⁻¹ Zᵀ`
    /// with `d_j = z_jᵀ A z_j > 0`, guaranteed SPD for any SPD matrix and safe for
    /// [`pcg_solve`](crate::pcg_solve) / [`lobpcg_solve`](crate::lobpcg_solve)).
    /// If `false`, computes nonsymmetric two-sided `AINV` (`M = Z D⁻¹ Wᵀ`) for general systems
    /// solved with [`gmres_solve`](crate::gmres_solve) or [`bicgstab_solve`](crate::bicgstab_solve).
    pub symmetric: bool,
    /// Optional symmetric reordering `P A Pᵀ` applied before `A`-biconjugation (default:
    /// [`Ordering::Natural`]). [`Ordering::Rcm`] or [`Ordering::Amd`] often reduce fill in `Z`
    /// and improve preconditioning quality (Bridson & Tang 1999). The permutation is fused
    /// directly into `Z` and `Wᵀ` at zero extra apply cost.
    pub ordering: Ordering,
}

impl Default for AinvConfig {
    fn default() -> Self {
        Self {
            drop_tol: 0.05,
            max_nnz_per_col: 32,
            symmetric: true,
            ordering: Ordering::Natural,
        }
    }
}

// ============================================================================
// GPU Kernels for Left-SPAI (<= 7 storage buffers, <= 6 KB SMEM)
// ============================================================================

/// Gather SPAI right-hand side `rhs_out[p] = (A^T)[i, j_p] = A[j_p, i]` via linear two-pointer
/// merge of sorted row `i` of `M` with sorted row `i` of `A^T` (6 storage buffers).
#[cube(launch_unchecked)]
fn spai_gather_rhs_kernel<F: Float>(
    at_row_ptr: &[i32],
    at_col_ind: &[i32],
    at_vals: &[F],
    m_row_ptr: &[i32],
    m_col_ind: &[i32],
    rhs_out: &mut [F],
    n_u32: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let zero = F::new(0.0_f32);

    while row < n {
        let mut pm = m_row_ptr[row] as usize;
        let em = m_row_ptr[row + 1] as usize;
        let mut pa = at_row_ptr[row] as usize;
        let ea = at_row_ptr[row + 1] as usize;

        while pm < em {
            let cm = m_col_ind[pm];
            while pa < ea && at_col_ind[pa] < cm {
                pa += 1;
            }
            if pa < ea && at_col_ind[pa] == cm {
                rhs_out[pm] = at_vals[pa];
                pa += 1;
            } else {
                rhs_out[pm] = zero;
            }
            pm += 1;
        }
        row += stride;
    }
}

/// Warp-parallel batched GPU Left-SPAI normal-equations solver (1 workgroup of 32 threads per row
/// for all rows with `1 <= s <= SPAI_MAX_GPU_S`; 7 storage buffers, ~5.6 KB SMEM in `f64`).
///
/// For row `i` with support `J = m_col_ind[m_start..m_end]`:
///   1. Cooperatively fills lower triangle `G[a, b] = H[J[a], J[b]] + (a == b ? reg : 0)` where
///      `H = A A^T`.
///   2. Runs in-place right-looking Cholesky `G = L L^T` in shared memory.
///   3. Solves `L y = rhs` and `L^T m_i = y` and writes `m_vals_out[m_start..m_end]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn spai_solve_rows_kernel<F: Float + CubeElement>(
    h_row_ptr: &[i32],
    h_col_ind: &[i32],
    h_vals: &[F],
    m_row_ptr: &[i32],
    m_col_ind: &[i32],
    rhs_in: &[F],
    m_vals_out: &mut [F],
    n_u32: u32,
    grid_x_u32: u32,
    reg: InputScalar,
) {
    let reg = reg.get::<F>();
    let row = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    if row >= n_u32 as usize {
        terminate!();
    }
    let m_start = m_row_ptr[row] as usize;
    let m_end = m_row_ptr[row + 1] as usize;
    let s = m_end - m_start;
    if s == 0 || s > SPAI_MAX_GPU_S {
        terminate!();
    }

    let tid = UNIT_POS_X as usize;
    let bdim = CUBE_DIM_X as usize;
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let eps = F::new(1.0e-12_f32);

    let mut s_cols = Shared::<[i32]>::new_slice(SPAI_MAX_GPU_S);
    let mut s_x = Shared::<[F]>::new_slice(SPAI_MAX_GPU_S);
    let mut s_g = Shared::<[F]>::new_slice(SPAI_PACKED_TRI_LEN);
    let mut s_inv = Shared::<[F]>::new_slice(1usize);

    // 1. Load column indices and RHS into shared memory.
    let mut idx = tid;
    while idx < s {
        s_cols[idx] = m_col_ind[m_start + idx];
        s_x[idx] = rhs_in[m_start + idx];
        idx += bdim;
    }
    sync_cube();

    // 2. Cooperatively assemble lower triangle of G[a, b] = H[J[a], J[b]] (b <= a).
    let total_tri = s * (s + 1) / 2;
    let mut t = tid;
    while t < total_tri {
        // Recover (a, b) with b <= a from packed lower-triangle index t.
        // Loop bound is <= s <= 36 so linear scan is 1-2 cycles on average.
        let mut a = 0usize;
        let mut row_base = 0usize;
        while row_base + a < t {
            row_base += a + 1;
            a += 1;
        }
        let b = t - row_base;

        let ja = s_cols[a] as usize;
        let jb = s_cols[b];

        // Binary search row `ja` of H for column `jb`.
        let mut lo = h_row_ptr[ja] as usize;
        let mut hi = h_row_ptr[ja + 1] as usize;
        let mut found_val = zero;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cm = h_col_ind[mid];
            if cm == jb {
                found_val = h_vals[mid];
                lo = hi;
            } else if cm < jb {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if a == b {
            found_val += reg;
        }
        s_g[t] = found_val;
        t += bdim;
    }
    sync_cube();

    // 3. In-place right-looking Cholesky G = L L^T in shared memory.
    let mut k = 0usize;
    while k < s {
        let diag_idx = k * (k + 1) / 2 + k;
        if tid == 0 {
            let d = s_g[diag_idx];
            let safe = if d > eps { d } else { eps };
            let l_kk = F::sqrt(safe);
            s_g[diag_idx] = l_kk;
            s_inv[0] = one / l_kk;
        }
        sync_cube();

        let inv_kk = s_inv[0];
        let mut i = k + 1 + tid;
        while i < s {
            let ik = i * (i + 1) / 2 + k;
            let gik = s_g[ik];
            s_g[ik] = gik * inv_kk;
            i += bdim;
        }
        sync_cube();

        // Parallel trailing lower-triangle rank-1 update: G[i, j] -= L[i, k] * L[j, k].
        let rem = s - (k + 1);
        let rem_tri = rem * (rem + 1) / 2;
        let mut u = tid;
        while u < rem_tri {
            let mut di = 0usize;
            let mut rbase = 0usize;
            while rbase + di < u {
                rbase += di + 1;
                di += 1;
            }
            let dj = u - rbase;
            let ii = k + 1 + di;
            let jj = k + 1 + dj;
            let ik = ii * (ii + 1) / 2 + k;
            let jk = jj * (jj + 1) / 2 + k;
            let ij = ii * (ii + 1) / 2 + jj;
            let lik = s_g[ik];
            let ljk = s_g[jk];
            let gij = s_g[ij];
            s_g[ij] = gij - lik * ljk;
            u += bdim;
        }
        sync_cube();
        k += 1;
    }

    // 4. Forward solve L y = rhs (parallel saxpy per column k).
    let mut kf = 0usize;
    while kf < s {
        if tid == 0 {
            let diag_idx = kf * (kf + 1) / 2 + kf;
            let val = s_x[kf] / s_g[diag_idx];
            s_x[kf] = val;
        }
        sync_cube();
        let yk = s_x[kf];
        let mut i = kf + 1 + tid;
        while i < s {
            let ik = i * (i + 1) / 2 + kf;
            let lik = s_g[ik];
            let cur = s_x[i];
            s_x[i] = cur - lik * yk;
            i += bdim;
        }
        sync_cube();
        kf += 1;
    }

    // 5. Backward solve L^T m_i = y (parallel saxpy from bottom up).
    let mut kb = s;
    while kb > 0 {
        kb -= 1;
        if tid == 0 {
            let diag_idx = kb * (kb + 1) / 2 + kb;
            let val = s_x[kb] / s_g[diag_idx];
            s_x[kb] = val;
        }
        sync_cube();
        let xk = s_x[kb];
        let mut j = tid;
        while j < kb {
            let kj = kb * (kb + 1) / 2 + j;
            let lkj = s_g[kj];
            let cur = s_x[j];
            s_x[j] = cur - lkj * xk;
            j += bdim;
        }
        sync_cube();
    }

    // 6. Store solved SPAI row back to global memory.
    let mut out_i = tid;
    while out_i < s {
        m_vals_out[m_start + out_i] = s_x[out_i];
        out_i += bdim;
    }
}

/// Scatter sparse host-computed fallback values into `m_vals_out` for hub rows with `s > 36`.
#[cube(launch_unchecked)]
fn scatter_fallback_vals_kernel<F: Float>(
    indices: &[u32],
    vals: &[F],
    dst: &mut [F],
    len_u32: u32,
) {
    let mut k = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while k < len {
        let pos = indices[k] as usize;
        dst[pos] = vals[k];
        k += stride;
    }
}

// ============================================================================
// Host f64 Householder QR Helper (for Adaptive SPAI & Large Hub Rows s > 36)
// ============================================================================

/// Solve dense least squares `min_x ||B x - rhs||_2` (where `B` is `m x s`, column-major in
/// `b_col`, with optional Tikhonov ridge `reg` for rank-deficient columns) via Householder QR.
/// Returns `x` (len `s`) and residual norm `||B x - rhs||_2`.
fn solve_small_ls_qr(
    m: usize,
    s: usize,
    mut b_col: Vec<f64>,
    mut rhs: Vec<f64>,
    reg: f64,
) -> (Vec<f64>, f64) {
    if s == 0 {
        let r_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        return (Vec::new(), r_norm);
    }
    let ridge = reg.max(0.0).sqrt();
    let k_max = m.min(s);

    // Householder reflections reducing B to upper triangular R.
    for k in 0..k_max {
        let mut norm_sq = 0.0_f64;
        for i in k..m {
            let v = b_col[k * m + i];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm <= 1.0e-30 {
            continue;
        }
        let x0 = b_col[k * m + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        b_col[k * m + k] = v0;
        let v_norm_sq = norm_sq - x0 * x0 + v0 * v0;
        if v_norm_sq <= 1.0e-60 {
            b_col[k * m + k] = alpha;
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply reflection to trailing columns j = k+1..s.
        for j in (k + 1)..s {
            let mut dot = 0.0_f64;
            for i in k..m {
                dot += b_col[k * m + i] * b_col[j * m + i];
            }
            let scale = beta * dot;
            for i in k..m {
                b_col[j * m + i] -= scale * b_col[k * m + i];
            }
        }
        // Apply reflection to rhs.
        let mut dot_r = 0.0_f64;
        for i in k..m {
            dot_r += b_col[k * m + i] * rhs[i];
        }
        let scale_r = beta * dot_r;
        for i in k..m {
            rhs[i] -= scale_r * b_col[k * m + i];
        }
        b_col[k * m + k] = alpha;
    }

    // Back-substitution on R x = rhs[0..s].
    let mut x = vec![0.0_f64; s];
    let min_piv = ridge.max(1.0e-12);
    for i in (0..s).rev() {
        let mut sum = if i < m { rhs[i] } else { 0.0 };
        for j in (i + 1)..s {
            if i < m {
                sum -= b_col[j * m + i] * x[j];
            }
        }
        let r_ii = if i < m { b_col[i * m + i] } else { 0.0 };
        if r_ii.abs() > min_piv {
            x[i] = sum / r_ii;
        } else {
            // Regularized fallback when rank-deficient.
            let denom = r_ii * r_ii + min_piv * min_piv;
            x[i] = (r_ii * sum) / denom;
        }
    }

    // Residual norm from orthogonal remainder rhs[s..m] (plus tiny rank-deficient defect).
    let mut res_sq = 0.0_f64;
    for &v in rhs.iter().skip(s) {
        res_sq += v * v;
    }
    (x, res_sq.sqrt())
}

/// Build static SPAI pattern `M` with guaranteed sorted columns and mandatory diagonal.
fn ensure_diagonal_csr_pattern(n: usize, rp: &[i32], ci: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let mut out_rp = Vec::with_capacity(n + 1);
    let mut out_ci = Vec::with_capacity(ci.len() + n);
    out_rp.push(0i32);
    for r in 0..n {
        let start = rp[r] as usize;
        let end = rp[r + 1] as usize;
        let mut inserted_diag = false;
        for &c in &ci[start..end] {
            if c as usize == r {
                inserted_diag = true;
            } else if c as usize > r && !inserted_diag {
                out_ci.push(r as i32);
                inserted_diag = true;
            }
            out_ci.push(c);
        }
        if !inserted_diag {
            out_ci.push(r as i32);
        }
        out_rp.push(out_ci.len() as i32);
    }
    (out_rp, out_ci)
}

/// Merge union of two sorted CSR patterns `(rp1, ci1)` and `(rp2, ci2)`.
fn union_csr_patterns(
    n: usize,
    rp1: &[i32],
    ci1: &[i32],
    rp2: &[i32],
    ci2: &[i32],
) -> (Vec<i32>, Vec<i32>) {
    let mut out_rp = Vec::with_capacity(n + 1);
    let mut out_ci = Vec::with_capacity(ci1.len() + ci2.len());
    out_rp.push(0i32);
    for r in 0..n {
        let mut p1 = rp1[r] as usize;
        let e1 = rp1[r + 1] as usize;
        let mut p2 = rp2[r] as usize;
        let e2 = rp2[r + 1] as usize;
        while p1 < e1 && p2 < e2 {
            let c1 = ci1[p1];
            let c2 = ci2[p2];
            if c1 < c2 {
                out_ci.push(c1);
                p1 += 1;
            } else if c2 < c1 {
                out_ci.push(c2);
                p2 += 1;
            } else {
                out_ci.push(c1);
                p1 += 1;
                p2 += 1;
            }
        }
        while p1 < e1 {
            out_ci.push(ci1[p1]);
            p1 += 1;
        }
        while p2 < e2 {
            out_ci.push(ci2[p2]);
            p2 += 1;
        }
        out_rp.push(out_ci.len() as i32);
    }
    (out_rp, out_ci)
}

// ============================================================================
// SpaiPreconditioner
// ============================================================================

struct StaticSpaiPlan<F: Float> {
    src_nnz: usize,
    src_pattern_id: u64,
    t_plan: CsrTransposePlan,
    a_t: CsrMatrix<F>,
    spgemm_plan: CsrSpgemmPlan,
    h_mat: CsrMatrix<F>,
    rhs_buf: DeviceVec<F>,
    large_rows: Vec<usize>,
    m_rp_host: Vec<i32>,
    m_ci_host: Vec<i32>,
}

/// Left Sparse Approximate Inverse preconditioner (`SPAI`: minimizes `‖M A - I‖_F²`).
///
/// Computes an explicit sparse matrix `M ≈ A⁻¹` by decoupling the Frobenius-norm objective
/// `‖M A - I‖_F² = ∑_i ‖m_iᵀ A - e_iᵀ‖_2²` into `n` completely independent row-wise least-squares
/// problems.
/// - For static patterns ([`SpaiPattern::SparsityOfA`] and [`SpaiPattern::PowerOfA`]), setup and
///   [`Self::refactorize`] form `H = A Aᵀ` on GPU via [`CsrSpgemmPlan`] and solve each row's
///   Tikhonov-regularized normal equations `(A_{J,:} A_{J,:}ᵀ + λ I) m_i = (Aᵀ)_{i, J}` in
///   parallel using a 1-warp-per-row batched Cholesky solver in GPU shared memory (with automatic
///   host `f64` Householder QR fallback for rare hub rows wider than `36` nonzeros).
/// - For [`SpaiPattern::Adaptive`], Grote & Huckle's (1997) adaptive pattern enrichment solves
///   each row via exact `f64` Householder QR.
///
/// # Use Cases & Krylov Pairing
/// - **Zero triangular solves (100% GPU SpMV/SpMM apply)**: executes `z = M r` in a **single
///   `csr_spmv`** and block `Z = M R` in a **single `csr_spmm`**. Ideal for poorly parallelizable
///   graphs (deep triangular DAGs) or strongly nonsymmetric/indefinite matrices where `ILU(0)`
///   breaks down or stalls.
/// - Because `M` is generally nonsymmetric even when `A` is symmetric, pair with nonsymmetric
///   Krylov solvers: [`gmres_solve`](crate::gmres_solve), [`fgmres_solve`](crate::fgmres_solve),
///   [`bicgstab_solve`](crate::bicgstab_solve), or [`idrs_solve`](crate::idrs_solve). For an
///   SPD SpMV-only preconditioner compatible with [`pcg_solve`](crate::pcg_solve), use
///   [`AinvPreconditioner`] (`SAINV`).
///
/// # References
/// - M. J. Grote and T. Huckle, *Parallel Preconditioning with Sparse Approximate Inverses*,
///   SIAM J. Sci. Comput., 18(3):838–853, 1997.
pub struct SpaiPreconditioner<F: Float> {
    n: usize,
    m_mat: CsrMatrix<F>,
    regularization: f64,
    static_plan: Option<StaticSpaiPlan<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> SpaiPreconditioner<F> {
    /// Construct a Left-SPAI preconditioner with the default [`SpaiConfig`]
    /// ([`SpaiPattern::SparsityOfA`], `regularization = 1e-12`).
    ///
    /// Convenience wrapper around [`Self::from_csr_with_config`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for GPU allocations and kernel launches.
    /// - `a`: Square sparse matrix in CSR format.
    ///
    /// # Returns
    /// A ready-to-apply [`SpaiPreconditioner`] supporting fast GPU [`Self::refactorize`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if GPU pattern
    ///   analysis or SpGEMM setup fails.
    ///
    /// # References
    /// - M. J. Grote and T. Huckle, *Parallel Preconditioning with Sparse Approximate Inverses*,
    ///   SIAM J. Sci. Comput., 18(3):838–853, 1997.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        Self::from_csr_with_config(client, a, &SpaiConfig::default())
    }

    /// Construct a Left-SPAI preconditioner minimizing `‖M A - I‖_F²` with explicit
    /// [`SpaiConfig`].
    ///
    /// For static patterns ([`SpaiPattern::SparsityOfA`] / [`SpaiPattern::PowerOfA`]), builds
    /// reusable GPU [`CsrTransposePlan`] and [`CsrSpgemmPlan`] plans for `Aᵀ` and `H = A Aᵀ`,
    /// then solves all rows with `s ≤ 36` nonzeros in parallel on GPU (and wider hub rows via
    /// host `f64` Householder QR). For [`SpaiPattern::Adaptive`], runs Grote–Huckle adaptive
    /// QR enrichment on host and uploads the resulting sparse matrix `M` to GPU.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used for GPU allocations and kernel launches.
    /// - `a`: Square sparse matrix in CSR format.
    /// - `config`: Configuration selecting [`SpaiPattern`] and Tikhonov `regularization`.
    ///
    /// # Returns
    /// A ready-to-apply [`SpaiPreconditioner`] implementing [`Preconditioner`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] or [`LibreSparseError::InvalidCsr`] if device-to-host
    ///   readout, transpose analysis, or SpGEMM fails.
    ///
    /// # References
    /// - M. J. Grote and T. Huckle, *Parallel Preconditioning with Sparse Approximate Inverses*,
    ///   SIAM J. Sci. Comput., 18(3):838–853, 1997.
    pub fn from_csr_with_config(
        client: &Client,
        a: &CsrMatrix<F>,
        config: &SpaiConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_with_config")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SpaiPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        let reg = config.regularization.max(0.0);

        if n == 0 {
            let empty = CsrMatrix::<F>::from_host(client, 0, 0, &[0], &[], &[])?;
            return Ok(Self {
                n: 0,
                m_mat: empty,
                regularization: reg,
                static_plan: None,
            });
        }

        match config.pattern {
            SpaiPattern::SparsityOfA | SpaiPattern::PowerOfA(_) => {
                let power = match config.pattern {
                    SpaiPattern::SparsityOfA => 1usize,
                    SpaiPattern::PowerOfA(p) => p.max(1),
                    SpaiPattern::Adaptive { .. } => unreachable!(),
                };

                // Build static pattern M on GPU via csr_spgemm for power > 1.
                let (a_rp, a_ci) = a.pattern_to_host(client)?;
                let (mut pat_rp, mut pat_ci) = ensure_diagonal_csr_pattern(n, &a_rp, &a_ci);
                if power > 1 {
                    let mut cur_pow_opt: Option<CsrMatrix<F>> = None;
                    for _ in 1..power {
                        let lhs = cur_pow_opt.as_ref().unwrap_or(a);
                        let next_pow = csr_spgemm(client, lhs, a)?;
                        let (nrp, nci) = next_pow.pattern_to_host(client)?;
                        let (urp, uci) = union_csr_patterns(n, &pat_rp, &pat_ci, &nrp, &nci);
                        pat_rp = urp;
                        pat_ci = uci;
                        cur_pow_opt = Some(next_pow);
                    }
                }

                let m_nnz = pat_ci.len();
                let mut large_rows = Vec::new();
                for r in 0..n {
                    let s = (pat_rp[r + 1] - pat_rp[r]) as usize;
                    if s > SPAI_MAX_GPU_S {
                        large_rows.push(r);
                    }
                }

                // Analyze reusable GPU plans: A -> A^T and H = A * A^T.
                let t_plan = CsrTransposePlan::analyze(client, a)?;
                let a_t = t_plan.transpose(client, a)?;
                let spgemm_plan = CsrSpgemmPlan::analyze(client, a, &a_t)?;
                let h_mat = spgemm_plan.compute(client, a, &a_t)?;

                let m_rp_h = client.create_from_slice(i32::as_bytes(&pat_rp));
                let m_ci_h = if m_nnz == 0 {
                    client.empty(size_of::<i32>())
                } else {
                    client.create_from_slice(i32::as_bytes(&pat_ci))
                };
                let m_vals_h = client.empty(m_nnz.max(1) * size_of::<F>());
                let m_mat =
                    CsrMatrix::from_raw_parts_unchecked(n, n, m_nnz, m_rp_h, m_ci_h, m_vals_h);
                let rhs_buf = DeviceVec::<F>::zeros(client, m_nnz.max(1));

                let mut precond = Self {
                    n,
                    m_mat,
                    regularization: reg,
                    static_plan: Some(StaticSpaiPlan {
                        src_nnz: a.nnz(),
                        src_pattern_id: a.pattern_id(),
                        t_plan,
                        a_t,
                        spgemm_plan,
                        h_mat,
                        rhs_buf,
                        large_rows,
                        m_rp_host: pat_rp,
                        m_ci_host: pat_ci,
                    }),
                };
                precond.solve_static_from_current_h(client, a)?;
                Ok(precond)
            }
            SpaiPattern::Adaptive {
                max_nnz_per_row,
                residual_tol,
            } => {
                let m_mat = build_adaptive_spai(
                    client,
                    a,
                    max_nnz_per_row.max(1),
                    residual_tol.max(0.0),
                    reg,
                )?;
                Ok(Self {
                    n,
                    m_mat,
                    regularization: reg,
                    static_plan: None,
                })
            }
        }
    }

    /// Recompute numeric Left-SPAI values `M ≈ A⁻¹` on GPU for an updated matrix `a` sharing the
    /// same sparsity pattern (supported for [`SpaiPattern::SparsityOfA`] and
    /// [`SpaiPattern::PowerOfA`]; **zero GPU allocations** when all rows of `M` have `≤ 36`
    /// nonzeros).
    ///
    /// Reuses the cached [`CsrTransposePlan`] (`A → Aᵀ`) and [`CsrSpgemmPlan`] (`H = A Aᵀ`) to
    /// refresh the Gram matrix in place, then re-runs the warp-parallel batched Cholesky solver
    /// across all rows on GPU (plus host QR fallback for any hub rows with `s > 36`).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `a`: Updated square CSR matrix with identical dimensions, `nnz`, and sparsity
    ///   `pattern_id` as the matrix used during construction.
    ///
    /// # Returns
    /// `Ok(())` once `self.matrix()` holds the updated sparse approximate inverse.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if this preconditioner was constructed with
    ///   [`SpaiPattern::Adaptive`] (rebuild with [`Self::from_csr_with_config`] instead).
    /// - [`LibreSparseError::InvalidCsr`] if `a`'s dimensions, `nnz`, or `pattern_id` do not
    ///   match the analyzed sparsity pattern.
    /// - [`LibreSparseError::DeviceError`] if host fallback readout fails on hub rows.
    ///
    /// # References
    /// - M. J. Grote and T. Huckle, *Parallel Preconditioning with Sparse Approximate Inverses*,
    ///   SIAM J. Sci. Comput., 18(3):838–853, 1997.
    pub fn refactorize(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "refactorize")?;
        let Some(ref mut plan) = self.static_plan else {
            return Err(LibreSparseError::InvalidConfig(
                "SpaiPreconditioner::refactorize is only supported for static patterns (SparsityOfA / PowerOfA); rebuild Adaptive SPAI via from_csr_with_config".into(),
            ));
        };
        if a.nrows() != self.n || a.ncols() != self.n || a.nnz() != plan.src_nnz {
            return Err(LibreSparseError::InvalidCsr(
                "SpaiPreconditioner::refactorize: matrix dimensions/nnz do not match analysis"
                    .into(),
            ));
        }
        if a.pattern_id() != plan.src_pattern_id {
            return Err(LibreSparseError::InvalidCsr(
                "SpaiPreconditioner::refactorize: matrix sparsity pattern does not match analysis"
                    .into(),
            ));
        }
        if self.n == 0 {
            return Ok(());
        }
        plan.t_plan.update_values(client, a, &mut plan.a_t)?;
        plan.spgemm_plan
            .update_values(client, a, &plan.a_t, &mut plan.h_mat)?;
        self.solve_static_from_current_h(client, a)
    }

    fn solve_static_from_current_h(&mut self, client: &Client, a: &CsrMatrix<F>) -> Result<()> {
        let plan = self.static_plan.as_ref().unwrap();
        let n = self.n;
        let reg_f: F = <F as num_traits::NumCast>::from(self.regularization).unwrap();

        // 1. Gather RHS = (A^T)[i, J_i] on GPU.
        let (cc_r, cd_r) = launch_config_1d(n);
        unsafe {
            spai_gather_rhs_kernel::launch_unchecked::<F>(
                client,
                cc_r,
                cd_r,
                plan.a_t.row_ptr_arg(),
                plan.a_t.col_ind_arg(),
                plan.a_t.values_arg(),
                self.m_mat.row_ptr_arg(),
                self.m_mat.col_ind_arg(),
                plan.rhs_buf.as_array_arg(),
                n as u32,
            );
        }

        // 2. Solve all rows with s <= SPAI_MAX_GPU_S in parallel on GPU (1 warp per row).
        let (cube_count, grid_x) = grid_2d_for_blocks(n);
        unsafe {
            spai_solve_rows_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                CubeDim::new_1d(SPAI_WG_THREADS),
                plan.h_mat.row_ptr_arg(),
                plan.h_mat.col_ind_arg(),
                plan.h_mat.values_arg(),
                self.m_mat.row_ptr_arg(),
                self.m_mat.col_ind_arg(),
                plan.rhs_buf.as_array_arg(),
                self.m_mat.values_arg(),
                n as u32,
                grid_x,
                InputScalar::new(reg_f, F::elem_type_native()),
            );
        }

        // 3. Fallback for rare hub rows with s > SPAI_MAX_GPU_S via exact f64 Householder QR.
        if !plan.large_rows.is_empty() {
            let (a_rp, a_ci, a_vals_f) = a.to_host(client)?;
            let a_vals: Vec<f64> = a_vals_f
                .iter()
                .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
                .collect();

            let mut col_stamp = vec![0u32; n];
            let mut col_local = vec![0usize; n];
            let mut cur_stamp = 0u32;
            let mut active_cols = Vec::new();

            let mut scatter_idx: Vec<u32> = Vec::new();
            let mut scatter_vals: Vec<F> = Vec::new();

            for &row in &plan.large_rows {
                let m_start = plan.m_rp_host[row] as usize;
                let m_end = plan.m_rp_host[row + 1] as usize;
                let s = m_end - m_start;
                let j_set = &plan.m_ci_host[m_start..m_end];

                cur_stamp = cur_stamp.wrapping_add(1);
                if cur_stamp == 0 {
                    col_stamp.fill(0);
                    cur_stamp = 1;
                }
                active_cols.clear();
                for &j_i32 in j_set {
                    let j = j_i32 as usize;
                    for &c_i32 in &a_ci[(a_rp[j] as usize)..(a_rp[j + 1] as usize)] {
                        let c = c_i32 as usize;
                        if col_stamp[c] != cur_stamp {
                            col_stamp[c] = cur_stamp;
                            col_local[c] = active_cols.len();
                            active_cols.push(c);
                        }
                    }
                }
                if col_stamp[row] != cur_stamp {
                    col_stamp[row] = cur_stamp;
                    col_local[row] = active_cols.len();
                    active_cols.push(row);
                }

                let m_rows = active_cols.len();
                let mut b_col = vec![0.0_f64; m_rows * s];
                for (loc_j, &j_i32) in j_set.iter().enumerate() {
                    let j = j_i32 as usize;
                    for p in (a_rp[j] as usize)..(a_rp[j + 1] as usize) {
                        let c = a_ci[p] as usize;
                        let loc_r = col_local[c];
                        b_col[loc_j * m_rows + loc_r] = a_vals[p];
                    }
                }
                let mut rhs = vec![0.0_f64; m_rows];
                rhs[col_local[row]] = 1.0;

                let (x, _) = solve_small_ls_qr(m_rows, s, b_col, rhs, self.regularization);
                for (loc_j, &val) in x.iter().enumerate() {
                    scatter_idx.push((m_start + loc_j) as u32);
                    scatter_vals.push(<F as num_traits::NumCast>::from(val).unwrap());
                }
            }

            if !scatter_idx.is_empty() {
                let len = scatter_idx.len();
                let idx_h = client.create_from_slice(u32::as_bytes(&scatter_idx));
                let val_h = client.create_from_slice(F::as_bytes(&scatter_vals));
                let (cc, cd) = launch_config_1d(len);
                unsafe {
                    scatter_fallback_vals_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        BufferArg::from_raw_parts(idx_h, len),
                        BufferArg::from_raw_parts(val_h, len),
                        self.m_mat.values_arg(),
                        len as u32,
                    );
                }
            }
        }
        Ok(())
    }

    /// Borrow the underlying GPU sparse approximate inverse matrix `M ≈ A⁻¹`.
    ///
    /// # Returns
    /// Immutable reference to the `n × n` CSR matrix `M` stored on GPU.
    #[inline]
    pub fn matrix(&self) -> &CsrMatrix<F> {
        &self.m_mat
    }

    /// Return the total number of stored nonzeros in the sparse approximate inverse `M`.
    ///
    /// # Returns
    /// Nonzero count `nnz(M)`.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.m_mat.nnz()
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for SpaiPreconditioner<F> {
    /// Apply the Left-SPAI preconditioner `z = M r` on GPU using a single `csr_spmv` launch
    /// (zero triangular solves, zero allocations).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `r`: Input residual vector of length `n`.
    /// - `z`: Output preconditioned vector of length `n` (overwritten in place).
    ///
    /// # Returns
    /// `Ok(())` once `z = M r` has been computed on GPU.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SpaiPreconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        let one = <F as num_traits::NumCast>::from(1.0_f64).unwrap();
        let zero = <F as num_traits::NumCast>::from(0.0_f64).unwrap();
        csr_spmv(client, one, &self.m_mat, r, zero, z)
    }

    /// Apply the Left-SPAI preconditioner to a block of right-hand sides `Z = M R` on GPU using
    /// a single `csr_spmm` launch (zero triangular solves).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `r`: Input dense `n × k` right-hand-side block.
    /// - `z`: Output dense `n × k` preconditioned block (overwritten in place).
    ///
    /// # Returns
    /// `Ok(())` once `Z = M R` has been computed on GPU.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `r.nrows() != n`, `z.nrows() != n`, or
    ///   `z.ncols() != r.ncols()`.
    fn apply_mat(&self, client: &Client, r: &DenseMatrix<F>, z: &mut DenseMatrix<F>) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        if r.nrows() != self.n || z.nrows() != self.n || z.ncols() != r.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SpaiPreconditioner::apply_mat",
                expected: self.n * r.ncols(),
                actual: z.nrows() * z.ncols(),
            });
        }
        if self.n == 0 || r.ncols() == 0 {
            return Ok(());
        }
        let one = <F as num_traits::NumCast>::from(1.0_f64).unwrap();
        let zero = <F as num_traits::NumCast>::from(0.0_f64).unwrap();
        csr_spmm(client, Transpose::NoTrans, one, &self.m_mat, r, zero, z)
    }
}

/// Grote–Huckle (1997) adaptive Left-SPAI construction on host in `f64`, uploaded to GPU CSR.
fn build_adaptive_spai<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &CsrMatrix<F>,
    max_nnz_per_row: usize,
    residual_tol: f64,
    reg: f64,
) -> Result<CsrMatrix<F>> {
    let n = a.nrows();
    let (a_rp, a_ci, a_vals_f) = a.to_host(client)?;
    let a_vals: Vec<f64> = a_vals_f
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap_or(0.0))
        .collect();

    // Precompute row 2-norms squared of A and CSR of A^T (to find candidate rows touching residual cols).
    let mut row_norm_sq = vec![0.0_f64; n];
    let mut col_counts = vec![0usize; n];
    for r in 0..n {
        let mut s = 0.0_f64;
        for p in (a_rp[r] as usize)..(a_rp[r + 1] as usize) {
            s += a_vals[p] * a_vals[p];
            col_counts[a_ci[p] as usize] += 1;
        }
        row_norm_sq[r] = s;
    }
    let mut at_rp = Vec::with_capacity(n + 1);
    at_rp.push(0usize);
    for &c in &col_counts {
        at_rp.push(at_rp.last().copied().unwrap() + c);
    }
    let mut at_cursor = at_rp[..n].to_vec();
    let mut at_ci = vec![0usize; a_ci.len()];
    let mut at_vals = vec![0.0_f64; a_ci.len()];
    for r in 0..n {
        for p in (a_rp[r] as usize)..(a_rp[r + 1] as usize) {
            let c = a_ci[p] as usize;
            let dst = at_cursor[c];
            at_ci[dst] = r;
            at_vals[dst] = a_vals[p];
            at_cursor[c] += 1;
        }
    }

    let mut m_rp = Vec::with_capacity(n + 1);
    let mut m_ci = Vec::with_capacity(n * max_nnz_per_row.min(16));
    let mut m_vals = Vec::with_capacity(n * max_nnz_per_row.min(16));
    m_rp.push(0i32);

    // Sparse stamps for active columns, candidate rows, and current J membership.
    let mut col_stamp = vec![0u32; n];
    let mut col_local = vec![0usize; n];
    let mut cur_col_stamp = 0u32;

    let mut j_stamp = vec![0u32; n];
    let mut cur_j_stamp = 0u32;

    let mut cand_stamp = vec![0u32; n];
    let mut cand_dot = vec![0.0_f64; n];
    let mut cur_cand_stamp = 0u32;

    let mut j_set: Vec<usize> = Vec::new();
    let mut active_cols: Vec<usize> = Vec::new();
    let mut cands: Vec<usize> = Vec::new();

    for row in 0..n {
        j_set.clear();
        cur_j_stamp = cur_j_stamp.wrapping_add(1);
        if cur_j_stamp == 0 {
            j_stamp.fill(0);
            cur_j_stamp = 1;
        }

        // Seed J with diagonal `row` (or first row touching column `row` if row `row` is empty).
        if row_norm_sq[row] > 0.0 {
            j_set.push(row);
            j_stamp[row] = cur_j_stamp;
        } else if at_rp[row] < at_rp[row + 1] {
            let seed = at_ci[at_rp[row]];
            j_set.push(seed);
            j_stamp[seed] = cur_j_stamp;
        } else {
            m_ci.push(row as i32);
            m_vals.push(<F as num_traits::NumCast>::from(1.0_f64).unwrap());
            m_rp.push(m_ci.len() as i32);
            continue;
        }

        let mut x_best: Vec<f64>;

        loop {
            cur_col_stamp = cur_col_stamp.wrapping_add(1);
            if cur_col_stamp == 0 {
                col_stamp.fill(0);
                cur_col_stamp = 1;
            }
            active_cols.clear();
            for &j in &j_set {
                for &c_i32 in &a_ci[(a_rp[j] as usize)..(a_rp[j + 1] as usize)] {
                    let c = c_i32 as usize;
                    if col_stamp[c] != cur_col_stamp {
                        col_stamp[c] = cur_col_stamp;
                        col_local[c] = active_cols.len();
                        active_cols.push(c);
                    }
                }
            }
            if col_stamp[row] != cur_col_stamp {
                col_stamp[row] = cur_col_stamp;
                col_local[row] = active_cols.len();
                active_cols.push(row);
            }

            let m_rows = active_cols.len();
            let s = j_set.len();
            let mut b_col = vec![0.0_f64; m_rows * s];
            for (loc_j, &j) in j_set.iter().enumerate() {
                for p in (a_rp[j] as usize)..(a_rp[j + 1] as usize) {
                    let c = a_ci[p] as usize;
                    b_col[loc_j * m_rows + col_local[c]] = a_vals[p];
                }
            }
            let mut rhs = vec![0.0_f64; m_rows];
            rhs[col_local[row]] = 1.0;

            let (x, _) = solve_small_ls_qr(m_rows, s, b_col.clone(), rhs, reg);
            x_best = x;

            // Compute exact residual r = B x - e_row on active_cols.
            let mut r_loc = vec![0.0_f64; m_rows];
            r_loc[col_local[row]] = -1.0;
            for (loc_j, &xj) in x_best.iter().enumerate() {
                let col_slice = &b_col[loc_j * m_rows..(loc_j + 1) * m_rows];
                for i in 0..m_rows {
                    r_loc[i] += col_slice[i] * xj;
                }
            }
            let r_norm_sq: f64 = r_loc.iter().map(|v| v * v).sum();
            let r_norm = r_norm_sq.sqrt();

            if r_norm <= residual_tol || j_set.len() >= max_nnz_per_row {
                break;
            }

            // Score candidate rows j not in J touching nonzero entries of r_loc.
            cur_cand_stamp = cur_cand_stamp.wrapping_add(1);
            if cur_cand_stamp == 0 {
                cand_stamp.fill(0);
                cur_cand_stamp = 1;
            }
            cands.clear();
            for (loc_c, &c) in active_cols.iter().enumerate() {
                let rc = r_loc[loc_c];
                if rc.abs() <= 1.0e-15 {
                    continue;
                }
                for p in at_rp[c]..at_rp[c + 1] {
                    let j = at_ci[p];
                    if j_stamp[j] == cur_j_stamp {
                        continue;
                    }
                    if cand_stamp[j] != cur_cand_stamp {
                        cand_stamp[j] = cur_cand_stamp;
                        cand_dot[j] = rc * at_vals[p];
                        cands.push(j);
                    } else {
                        cand_dot[j] += rc * at_vals[p];
                    }
                }
            }

            if cands.is_empty() {
                break;
            }

            let mut best_j = usize::MAX;
            let mut best_score = 0.0_f64;
            for &j in &cands {
                let denom = row_norm_sq[j];
                if denom > 0.0 {
                    let score = (cand_dot[j] * cand_dot[j]) / denom;
                    if score > best_score || (score == best_score && j < best_j) {
                        best_score = score;
                        best_j = j;
                    }
                }
            }
            if best_j == usize::MAX || best_score <= 1.0e-16 * r_norm_sq.max(1.0e-30) {
                break;
            }
            j_set.push(best_j);
            j_stamp[best_j] = cur_j_stamp;
        }

        // Sort (col, val) pairs by column index for valid sorted CSR.
        let mut pairs: Vec<(i32, f64)> = j_set
            .iter()
            .zip(x_best.iter())
            .map(|(&j, &v)| (j as i32, v))
            .collect();
        pairs.sort_unstable_by_key(|&(c, _)| c);
        for (c, v) in pairs {
            m_ci.push(c);
            m_vals.push(<F as num_traits::NumCast>::from(v).unwrap());
        }
        m_rp.push(m_ci.len() as i32);
    }

    CsrMatrix::from_host(client, n, n, &m_rp, &m_ci, &m_vals)
}

// ============================================================================
// AinvPreconditioner (Stabilized SPD SAINV & Nonsymmetric AINV)
// ============================================================================

/// Factorized Sparse Approximate Inverse preconditioner (`SAINV` / `AINV`).
///
/// Computes sparse unit upper-triangular inverse factors via left-looking sparse `A`-biconjugation
/// (generalized Gram–Schmidt in the `A` inner product) with drop-tolerance and per-column fill
/// dropping:
/// - **Stabilized SPD `SAINV`** (`config.symmetric == true`, Benzi, Cullum & Tůma 2000; Benzi &
///   Tůma 2003): `A⁻¹ ≈ M = Z D⁻¹ Zᵀ` where each pivot is computed directly as
///   `d_j = z_jᵀ A z_j > 0`, which is mathematically guaranteed positive for every SPD matrix —
///   eliminating breakdown and guaranteeing an SPD preconditioner.
/// - **Nonsymmetric `AINV`** (`config.symmetric == false`, Benzi, Meyer & Tůma 1996):
///   `A⁻¹ ≈ M = Z D⁻¹ Wᵀ` via two-sided `A`-biconjugation with `d_j = w_jᵀ A z_j`.
///
/// # Use Cases & Krylov Pairing
/// - **Zero triangular solves (100% GPU SpMV/SpMM apply)**: [`Preconditioner::apply`] executes
///   in **2 `csr_spmv` launches + 1 diagonal scale** (with zero per-apply allocations) and
///   [`Preconditioner::apply_mat`] executes in **2 `csr_spmm` launches + 1 row scale**, avoiding
///   all triangular DAG wavefront bottlenecks.
/// - With `symmetric: true` (`SAINV`), pairs with [`pcg_solve`](crate::pcg_solve) and
///   [`lobpcg_solve`](crate::lobpcg_solve) for SPD linear systems and symmetric eigensolvers.
/// - With `symmetric: false` (`AINV`), pairs with [`gmres_solve`](crate::gmres_solve),
///   [`fgmres_solve`](crate::fgmres_solve), [`bicgstab_solve`](crate::bicgstab_solve), and
///   [`idrs_solve`](crate::idrs_solve) for general nonsymmetric systems.
/// - Optional symmetric reordering ([`AinvConfig::ordering`]) is fused directly into `Z` and `Wᵀ`
///   at zero extra apply cost (Bridson & Tang 1999).
///
/// # References
/// - M. Benzi, C. D. Meyer, and M. Tůma, *A Sparse Approximate Inverse Preconditioner for the
///   Conjugate Gradient Method*, SIAM J. Sci. Comput., 17(5):1135–1149, 1996.
/// - M. Benzi, J. K. Cullum, and M. Tůma, *Robust Approximate Inverse Preconditioning for the
///   Conjugate Gradient Method*, SIAM J. Sci. Comput., 22(4):1318–1332, 2000.
/// - M. Benzi and M. Tůma, *A Robust Incomplete Factorization Preconditioner for Positive
///   Definite Matrices*, Numer. Linear Algebra Appl., 10(5–6):385–400, 2003.
/// - R. Bridson and W.-P. Tang, *Ordering, Anisotropy, and Factored Sparse Approximate
///   Inverses*, SIAM J. Sci. Comput., 21(3):867–882, 1999.
pub struct AinvPreconditioner<F: Float> {
    n: usize,
    symmetric: bool,
    z_mat: CsrMatrix<F>,
    wt_mat: CsrMatrix<F>,
    inv_d: DeviceVec<F>,
    tmp_a: DeviceVec<F>,
    tmp_b: DeviceVec<F>,
}

/// Convert sparse column list `cols[k] = [(row_in_perm, val)]` into sorted CSR of
/// `P^T * Mat` (row `perm[r]`, col `k`) and sorted CSR of `(P^T * Mat)^T = Mat^T * P`
/// (row `k`, col `perm[r]`).
fn columns_to_permuted_csr_pair<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    cols: &[Vec<(usize, f64)>],
    perm: &[usize],
) -> Result<(CsrMatrix<F>, CsrMatrix<F>)> {
    // 1. Mat^T * P has row k containing (perm[r], val) for each (r, val) in cols[k].
    let total_nnz: usize = cols.iter().map(Vec::len).sum();
    let mut mt_rp = Vec::with_capacity(n + 1);
    let mut mt_ci = Vec::with_capacity(total_nnz);
    let mut mt_vals = Vec::with_capacity(total_nnz);
    mt_rp.push(0i32);

    let mut row_counts = vec![0usize; n];
    let mut tmp_row: Vec<(i32, f64)> = Vec::new();
    for col_entries in cols {
        tmp_row.clear();
        for &(r, v) in col_entries {
            let orig_r = perm[r];
            row_counts[orig_r] += 1;
            tmp_row.push((orig_r as i32, v));
        }
        tmp_row.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in &tmp_row {
            mt_ci.push(c);
            mt_vals.push(<F as num_traits::NumCast>::from(v).unwrap());
        }
        mt_rp.push(mt_ci.len() as i32);
    }

    // 2. P^T * Mat has row orig_r containing (k, val) in increasing k order (already sorted!).
    let mut m_rp = Vec::with_capacity(n + 1);
    m_rp.push(0i32);
    for &cnt in &row_counts {
        m_rp.push(m_rp.last().copied().unwrap() + cnt as i32);
    }
    let mut cursor: Vec<usize> = m_rp[..n].iter().map(|&v| v as usize).collect();
    let mut m_ci = vec![0i32; total_nnz];
    let mut m_vals = vec![<F as num_traits::NumCast>::from(0.0_f64).unwrap(); total_nnz];
    for (k, col_entries) in cols.iter().enumerate() {
        for &(r, v) in col_entries {
            let orig_r = perm[r];
            let dst = cursor[orig_r];
            m_ci[dst] = k as i32;
            m_vals[dst] = <F as num_traits::NumCast>::from(v).unwrap();
            cursor[orig_r] += 1;
        }
    }

    let m_csr = CsrMatrix::from_host(client, n, n, &m_rp, &m_ci, &m_vals)?;
    let mt_csr = CsrMatrix::from_host(client, n, n, &mt_rp, &mt_ci, &mt_vals)?;
    Ok((m_csr, mt_csr))
}

/// Convert sparse column list `cols[k] = [(row_in_perm, val)]` into ONLY `P^T * Mat` CSR.
fn columns_to_permuted_csr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    cols: &[Vec<(usize, f64)>],
    perm: &[usize],
) -> Result<CsrMatrix<F>> {
    let total_nnz: usize = cols.iter().map(Vec::len).sum();
    let mut row_counts = vec![0usize; n];
    for col_entries in cols {
        for &(r, _) in col_entries {
            row_counts[perm[r]] += 1;
        }
    }
    let mut m_rp = Vec::with_capacity(n + 1);
    m_rp.push(0i32);
    for &cnt in &row_counts {
        m_rp.push(m_rp.last().copied().unwrap() + cnt as i32);
    }
    let mut cursor: Vec<usize> = m_rp[..n].iter().map(|&v| v as usize).collect();
    let mut m_ci = vec![0i32; total_nnz];
    let mut m_vals = vec![<F as num_traits::NumCast>::from(0.0_f64).unwrap(); total_nnz];
    for (k, col_entries) in cols.iter().enumerate() {
        for &(r, v) in col_entries {
            let orig_r = perm[r];
            let dst = cursor[orig_r];
            m_ci[dst] = k as i32;
            m_vals[dst] = <F as num_traits::NumCast>::from(v).unwrap();
            cursor[orig_r] += 1;
        }
    }
    CsrMatrix::from_host(client, n, n, &m_rp, &m_ci, &m_vals)
}

/// Convert sparse column list `cols[k] = [(row_in_perm, val)]` into ONLY `Mat^T * P` CSR.
fn columns_to_permuted_csr_t<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    cols: &[Vec<(usize, f64)>],
    perm: &[usize],
) -> Result<CsrMatrix<F>> {
    let total_nnz: usize = cols.iter().map(Vec::len).sum();
    let mut mt_rp = Vec::with_capacity(n + 1);
    let mut mt_ci = Vec::with_capacity(total_nnz);
    let mut mt_vals = Vec::with_capacity(total_nnz);
    mt_rp.push(0i32);
    let mut tmp_row: Vec<(i32, f64)> = Vec::new();
    for col_entries in cols {
        tmp_row.clear();
        for &(r, v) in col_entries {
            tmp_row.push((perm[r] as i32, v));
        }
        tmp_row.sort_unstable_by_key(|&(c, _)| c);
        for &(c, v) in &tmp_row {
            mt_ci.push(c);
            mt_vals.push(<F as num_traits::NumCast>::from(v).unwrap());
        }
        mt_rp.push(mt_ci.len() as i32);
    }
    CsrMatrix::from_host(client, n, n, &mt_rp, &mt_ci, &mt_vals)
}

/// Evaluate sparse bilinear form `u^T A v` where `u` and `v` are sparse vectors and `A` is CSR.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sparse_bilinear_form(
    a_rp: &[i32],
    a_ci: &[i32],
    a_vals: &[f64],
    u: &[(usize, f64)],
    v: &[(usize, f64)],
    v_stamp: &mut [u32],
    v_dense: &mut [f64],
    cur_v_stamp: &mut u32,
) -> f64 {
    *cur_v_stamp = cur_v_stamp.wrapping_add(1);
    if *cur_v_stamp == 0 {
        v_stamp.fill(0);
        *cur_v_stamp = 1;
    }
    let st = *cur_v_stamp;
    for &(c, val) in v {
        v_stamp[c] = st;
        v_dense[c] = val;
    }
    let mut total = 0.0_f64;
    for &(r, ur) in u {
        let mut row_dot = 0.0_f64;
        for p in (a_rp[r] as usize)..(a_rp[r + 1] as usize) {
            let c = a_ci[p] as usize;
            if v_stamp[c] == st {
                row_dot += a_vals[p] * v_dense[c];
            }
        }
        total += ur * row_dot;
    }
    total
}

impl<F: Float + CubeElement + num_traits::Float> AinvPreconditioner<F> {
    /// Construct a stabilized SPD `SAINV` preconditioner (`M = Z D⁻¹ Zᵀ`) using the default
    /// [`AinvConfig`] (`drop_tol = 0.05`, `max_nnz_per_col = 32`, `symmetric = true`,
    /// [`Ordering::Natural`]).
    ///
    /// Convenience wrapper around [`Self::from_csr_with_config`].
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to upload the computed inverse factors and
    ///   allocate GPU workspace vectors.
    /// - `a`: Square symmetric positive-definite sparse matrix in CSR format.
    ///
    /// # Returns
    /// A ready-to-apply SPD [`AinvPreconditioner`] suitable for [`pcg_solve`](crate::pcg_solve)
    /// and [`lobpcg_solve`](crate::lobpcg_solve).
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::DeviceError`] if device-to-host matrix readout fails.
    ///
    /// # References
    /// - M. Benzi, J. K. Cullum, and M. Tůma, *Robust Approximate Inverse Preconditioning for the
    ///   Conjugate Gradient Method*, SIAM J. Sci. Comput., 22(4):1318–1332, 2000.
    pub fn from_csr(client: &Client, a: &CsrMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        Self::from_csr_with_config(client, a, &AinvConfig::default())
    }

    /// Construct a stabilized SPD `SAINV` (`M = Z D⁻¹ Zᵀ`) or nonsymmetric `AINV`
    /// (`M = Z D⁻¹ Wᵀ`) preconditioner with explicit [`AinvConfig`].
    ///
    /// Runs left-looking sparse `A`-biconjugation in `f64` on the symmetrically reordered matrix
    /// `P A Pᵀ`, dropping off-diagonal entries below `config.drop_tol` and capping each column to
    /// at most `config.max_nnz_per_col` off-diagonals. In symmetric mode (`SAINV`), computes each
    /// pivot via the positive bilinear form `d_j = z_jᵀ A z_j` (clamped below at `1e-12`). In
    /// nonsymmetric mode (`AINV`), computes both `z_j` and `w_j` and pivot `d_j = w_jᵀ A z_j`.
    /// The ordering `P` is fused directly into the uploaded GPU CSR matrices `Pᵀ Z` and `Wᵀ P` so
    /// [`Preconditioner::apply`] incurs zero extra permutation cost.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client used to read `a` and upload the GPU inverse
    ///   factors and apply workspace.
    /// - `a`: Square sparse matrix in CSR format (must be symmetric positive definite when
    ///   `config.symmetric == true`).
    /// - `config`: Configuration specifying `drop_tol`, `max_nnz_per_col`, `symmetric`, and
    ///   `ordering`.
    ///
    /// # Returns
    /// A ready-to-apply [`AinvPreconditioner`] implementing [`Preconditioner`].
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::InvalidConfig`] if `config.ordering` specifies an invalid custom
    ///   permutation.
    /// - [`LibreSparseError::DeviceError`] if device-to-host matrix readout fails.
    ///
    /// # References
    /// - M. Benzi, C. D. Meyer, and M. Tůma, *A Sparse Approximate Inverse Preconditioner for the
    ///   Conjugate Gradient Method*, SIAM J. Sci. Comput., 17(5):1135–1149, 1996.
    /// - M. Benzi, J. K. Cullum, and M. Tůma, *Robust Approximate Inverse Preconditioning for the
    ///   Conjugate Gradient Method*, SIAM J. Sci. Comput., 22(4):1318–1332, 2000.
    /// - M. Benzi and M. Tůma, *A Robust Incomplete Factorization Preconditioner for Positive
    ///   Definite Matrices*, Numer. Linear Algebra Appl., 10(5–6):385–400, 2003.
    /// - R. Bridson and W.-P. Tang, *Ordering, Anisotropy, and Factored Sparse Approximate
    ///   Inverses*, SIAM J. Sci. Comput., 21(3):867–882, 1999.
    pub fn from_csr_with_config(
        client: &Client,
        a: &CsrMatrix<F>,
        config: &AinvConfig,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_with_config")?;
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AinvPreconditioner::from_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let n = a.nrows();
        if n == 0 {
            let empty_z = CsrMatrix::<F>::from_host(client, 0, 0, &[0], &[], &[])?;
            let empty_wt = CsrMatrix::<F>::from_host(client, 0, 0, &[0], &[], &[])?;
            return Ok(Self {
                n: 0,
                symmetric: config.symmetric,
                z_mat: empty_z,
                wt_mat: empty_wt,
                inv_d: DeviceVec::zeros(client, 0),
                tmp_a: DeviceVec::zeros(client, 0),
                tmp_b: DeviceVec::zeros(client, 0),
            });
        }

        let (rp, ci, vals_f) = a.to_host(client)?;
        let perm = resolve_square_ordering(n, &rp, &ci, &config.ordering)?;
        let (p_rp, p_ci, p_src_map) = build_permuted_csr_pattern(n, n, &rp, &ci, &perm, &perm)?;
        let p_vals: Vec<f64> = p_src_map
            .iter()
            .map(|&s| num_traits::ToPrimitive::to_f64(&vals_f[s as usize]).unwrap_or(0.0))
            .collect();

        // Build CSC (= CSR of P A^T P^T) for fast column access A_{:, j} in nonsymmetric mode.
        let mut col_rp = Vec::new();
        let mut col_ri = Vec::new();
        let mut col_vals = Vec::new();
        if !config.symmetric {
            let mut counts = vec![0usize; n];
            for &c in &p_ci {
                counts[c as usize] += 1;
            }
            col_rp.reserve(n + 1);
            col_rp.push(0usize);
            for &cnt in &counts {
                col_rp.push(col_rp.last().copied().unwrap() + cnt);
            }
            let mut cur = col_rp[..n].to_vec();
            col_ri.resize(p_ci.len(), 0usize);
            col_vals.resize(p_ci.len(), 0.0_f64);
            for r in 0..n {
                for p in (p_rp[r] as usize)..(p_rp[r + 1] as usize) {
                    let c = p_ci[p] as usize;
                    let dst = cur[c];
                    col_ri[dst] = r;
                    col_vals[dst] = p_vals[p];
                    cur[c] += 1;
                }
            }
        }

        let drop_tol = config.drop_tol.max(0.0);
        let max_off = config.max_nnz_per_col;

        // Left-looking sparse A-biconjugation in f64.
        let mut z_cols: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
        let mut z_row_to_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];

        let mut w_cols: Vec<Vec<(usize, f64)>> = if config.symmetric {
            Vec::new()
        } else {
            Vec::with_capacity(n)
        };
        let mut w_row_to_cols: Vec<Vec<(usize, f64)>> = if config.symmetric {
            Vec::new()
        } else {
            vec![Vec::new(); n]
        };

        let mut d_vals = vec![1.0_f64; n];

        // Sparse accumulators (O(active) per column, zero O(n) clears).
        let mut p_stamp = vec![0u32; n];
        let mut p_acc = vec![0.0_f64; n];
        let mut cur_p_stamp = 0u32;
        let mut active_k: Vec<usize> = Vec::new();

        let mut z_stamp = vec![0u32; n];
        let mut z_acc = vec![0.0_f64; n];
        let mut cur_z_stamp = 0u32;
        let mut active_r: Vec<usize> = Vec::new();

        let mut v_stamp = vec![0u32; n];
        let mut v_dense = vec![0.0_f64; n];
        let mut cur_v_stamp = 0u32;

        for j in 0..n {
            // --- Compute z_j = e_j - sum_{k < j} ((w_k^T A_{:,j}) / d_k) z_k ---
            cur_p_stamp = cur_p_stamp.wrapping_add(1);
            if cur_p_stamp == 0 {
                p_stamp.fill(0);
                cur_p_stamp = 1;
            }
            active_k.clear();

            if config.symmetric {
                // Symmetric A: column j equals row j.
                for p in (p_rp[j] as usize)..(p_rp[j + 1] as usize) {
                    let r = p_ci[p] as usize;
                    if r >= j {
                        continue;
                    }
                    let a_rj = p_vals[p];
                    for &(k, z_rk) in &z_row_to_cols[r] {
                        if p_stamp[k] != cur_p_stamp {
                            p_stamp[k] = cur_p_stamp;
                            p_acc[k] = z_rk * a_rj;
                            active_k.push(k);
                        } else {
                            p_acc[k] += z_rk * a_rj;
                        }
                    }
                }
            } else {
                for p in col_rp[j]..col_rp[j + 1] {
                    let r = col_ri[p];
                    if r >= j {
                        continue;
                    }
                    let a_rj = col_vals[p];
                    for &(k, w_rk) in &w_row_to_cols[r] {
                        if p_stamp[k] != cur_p_stamp {
                            p_stamp[k] = cur_p_stamp;
                            p_acc[k] = w_rk * a_rj;
                            active_k.push(k);
                        } else {
                            p_acc[k] += w_rk * a_rj;
                        }
                    }
                }
            }

            cur_z_stamp = cur_z_stamp.wrapping_add(1);
            if cur_z_stamp == 0 {
                z_stamp.fill(0);
                cur_z_stamp = 1;
            }
            active_r.clear();
            for &k in &active_k {
                let coeff = -p_acc[k] / d_vals[k];
                if coeff.abs() <= 1.0e-30 {
                    continue;
                }
                for &(r, z_rk) in &z_cols[k] {
                    let delta = coeff * z_rk;
                    if z_stamp[r] != cur_z_stamp {
                        z_stamp[r] = cur_z_stamp;
                        z_acc[r] = delta;
                        active_r.push(r);
                    } else {
                        z_acc[r] += delta;
                    }
                }
            }

            // Drop small entries and enforce max_nnz_per_col cap on strict upper entries (r < j).
            active_r.retain(|&r| r < j && z_acc[r].abs() >= drop_tol);
            if active_r.len() > max_off {
                if max_off == 0 {
                    active_r.clear();
                } else {
                    active_r.select_nth_unstable_by(max_off - 1, |&a_i, &b_i| {
                        z_acc[b_i]
                            .abs()
                            .partial_cmp(&z_acc[a_i].abs())
                            .unwrap_or(core::cmp::Ordering::Equal)
                    });
                    active_r.truncate(max_off);
                }
            }
            active_r.sort_unstable();
            let mut z_j = Vec::with_capacity(active_r.len() + 1);
            for &r in &active_r {
                z_j.push((r, z_acc[r]));
            }
            z_j.push((j, 1.0_f64));

            if config.symmetric {
                // Stabilized Benzi–Cullum–Tůma pivot d_j = z_j^T A z_j (strictly > 0 for SPD A).
                let dj_raw = sparse_bilinear_form(
                    &p_rp,
                    &p_ci,
                    &p_vals,
                    &z_j,
                    &z_j,
                    &mut v_stamp,
                    &mut v_dense,
                    &mut cur_v_stamp,
                );
                let dj = if dj_raw > 1.0e-12 { dj_raw } else { 1.0e-12 };
                d_vals[j] = dj;

                for &(r, val) in &z_j {
                    z_row_to_cols[r].push((j, val));
                }
                z_cols.push(z_j);
            } else {
                // --- Nonsymmetric: compute w_j = e_j - sum_{k < j} ((z_k^T A_{j,:}^T) / d_k) w_k ---
                cur_p_stamp = cur_p_stamp.wrapping_add(1);
                if cur_p_stamp == 0 {
                    p_stamp.fill(0);
                    cur_p_stamp = 1;
                }
                active_k.clear();
                for p in (p_rp[j] as usize)..(p_rp[j + 1] as usize) {
                    let c = p_ci[p] as usize;
                    if c >= j {
                        continue;
                    }
                    let a_jc = p_vals[p];
                    for &(k, z_ck) in &z_row_to_cols[c] {
                        if p_stamp[k] != cur_p_stamp {
                            p_stamp[k] = cur_p_stamp;
                            p_acc[k] = z_ck * a_jc;
                            active_k.push(k);
                        } else {
                            p_acc[k] += z_ck * a_jc;
                        }
                    }
                }

                cur_z_stamp = cur_z_stamp.wrapping_add(1);
                if cur_z_stamp == 0 {
                    z_stamp.fill(0);
                    cur_z_stamp = 1;
                }
                active_r.clear();
                for &k in &active_k {
                    let coeff = -p_acc[k] / d_vals[k];
                    if coeff.abs() <= 1.0e-30 {
                        continue;
                    }
                    for &(r, w_rk) in &w_cols[k] {
                        let delta = coeff * w_rk;
                        if z_stamp[r] != cur_z_stamp {
                            z_stamp[r] = cur_z_stamp;
                            z_acc[r] = delta;
                            active_r.push(r);
                        } else {
                            z_acc[r] += delta;
                        }
                    }
                }

                active_r.retain(|&r| r < j && z_acc[r].abs() >= drop_tol);
                if active_r.len() > max_off {
                    if max_off == 0 {
                        active_r.clear();
                    } else {
                        active_r.select_nth_unstable_by(max_off - 1, |&a_i, &b_i| {
                            z_acc[b_i]
                                .abs()
                                .partial_cmp(&z_acc[a_i].abs())
                                .unwrap_or(core::cmp::Ordering::Equal)
                        });
                        active_r.truncate(max_off);
                    }
                }
                active_r.sort_unstable();
                let mut w_j = Vec::with_capacity(active_r.len() + 1);
                for &r in &active_r {
                    w_j.push((r, z_acc[r]));
                }
                w_j.push((j, 1.0_f64));

                let dj_raw = sparse_bilinear_form(
                    &p_rp,
                    &p_ci,
                    &p_vals,
                    &w_j,
                    &z_j,
                    &mut v_stamp,
                    &mut v_dense,
                    &mut cur_v_stamp,
                );
                let dj = if dj_raw.abs() > 1.0e-12 {
                    dj_raw
                } else if dj_raw < 0.0 {
                    -1.0e-12
                } else {
                    1.0e-12
                };
                d_vals[j] = dj;

                for &(r, val) in &z_j {
                    z_row_to_cols[r].push((j, val));
                }
                for &(r, val) in &w_j {
                    w_row_to_cols[r].push((j, val));
                }
                z_cols.push(z_j);
                w_cols.push(w_j);
            }
        }

        let inv_d_host: Vec<F> = d_vals
            .iter()
            .map(|&d| <F as num_traits::NumCast>::from(1.0 / d).unwrap())
            .collect();
        let inv_d = DeviceVec::from_slice(client, &inv_d_host);

        let (z_mat, wt_mat) = if config.symmetric {
            columns_to_permuted_csr_pair(client, n, &z_cols, &perm)?
        } else {
            let z_m = columns_to_permuted_csr(client, n, &z_cols, &perm)?;
            let wt_m = columns_to_permuted_csr_t(client, n, &w_cols, &perm)?;
            (z_m, wt_m)
        };

        Ok(Self {
            n,
            symmetric: config.symmetric,
            z_mat,
            wt_mat,
            inv_d,
            tmp_a: DeviceVec::zeros(client, n),
            tmp_b: DeviceVec::zeros(client, n),
        })
    }

    /// Return whether this preconditioner is symmetric positive definite (`SAINV`:
    /// `M = Z D⁻¹ Zᵀ`) rather than nonsymmetric (`AINV`: `M = Z D⁻¹ Wᵀ`).
    ///
    /// # Returns
    /// `true` if built with `AinvConfig::symmetric == true`, `false` otherwise.
    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    /// Return the total number of stored nonzeros across the inverse factor(s).
    ///
    /// For symmetric `SAINV`, reports `nnz(Z)` (since `Wᵀ = Zᵀ` is the transpose of `Z`). For
    /// nonsymmetric `AINV`, reports `nnz(Z) + nnz(Wᵀ)`.
    ///
    /// # Returns
    /// Total factor nonzero count.
    #[inline]
    pub fn factor_nnz(&self) -> usize {
        if self.symmetric {
            self.z_mat.nnz()
        } else {
            self.z_mat.nnz() + self.wt_mat.nnz()
        }
    }
}

impl<F: Float + CubeElement + num_traits::Float> Preconditioner<F> for AinvPreconditioner<F> {
    /// Apply the factored sparse approximate inverse preconditioner `z = Z D⁻¹ Wᵀ r` (or
    /// `z = Z D⁻¹ Zᵀ r` for `SAINV`) on GPU in 2 `csr_spmv` launches + 1 diagonal scale kernel
    /// with zero triangular solves and zero per-apply allocations.
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `r`: Input residual vector of length `n`.
    /// - `z`: Output preconditioned vector of length `n` (overwritten in place).
    ///
    /// # Returns
    /// `Ok(())` once `z` holds the preconditioned vector.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `r.len() != n` or `z.len() != n`.
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        if r.len() != self.n || z.len() != self.n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AinvPreconditioner::apply",
                expected: self.n,
                actual: if r.len() != self.n { r.len() } else { z.len() },
            });
        }
        if self.n == 0 {
            return Ok(());
        }
        let one = <F as num_traits::NumCast>::from(1.0_f64).unwrap();
        let zero = <F as num_traits::NumCast>::from(0.0_f64).unwrap();

        let mut tmp_a = DeviceVec::<F>::from_handle(self.tmp_a.handle().clone(), self.n);
        let mut tmp_b = DeviceVec::<F>::from_handle(self.tmp_b.handle().clone(), self.n);

        // 1. tmp_a = W^T * r
        csr_spmv(client, one, &self.wt_mat, r, zero, &mut tmp_a)?;
        // 2. tmp_b = D^{-1} * tmp_a
        scale_vec_with_device_factors(client, &self.inv_d, &tmp_a, &mut tmp_b)?;
        // 3. z = Z * tmp_b
        csr_spmv(client, one, &self.z_mat, &tmp_b, zero, z)
    }

    /// Apply the factored sparse approximate inverse preconditioner to a block of right-hand
    /// sides `Z_out = Z D⁻¹ Wᵀ R` (or `Z D⁻¹ Zᵀ R` for `SAINV`) on GPU using 2 `csr_spmm`
    /// launches + 1 row-scaling kernel (zero triangular solves).
    ///
    /// # Parameters
    /// - `client`: Active CubeCL compute client.
    /// - `r`: Input dense `n × k` right-hand-side block.
    /// - `z`: Output dense `n × k` preconditioned block (overwritten in place).
    ///
    /// # Returns
    /// `Ok(())` once `z` holds the preconditioned block.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `r.nrows() != n`, `z.nrows() != n`, or
    ///   `z.ncols() != r.ncols()`.
    fn apply_mat(&self, client: &Client, r: &DenseMatrix<F>, z: &mut DenseMatrix<F>) -> Result<()>
    where
        F: CubeElement + num_traits::Float,
    {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        if r.nrows() != self.n || z.nrows() != self.n || z.ncols() != r.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "AinvPreconditioner::apply_mat",
                expected: self.n * r.ncols(),
                actual: z.nrows() * z.ncols(),
            });
        }
        let k = r.ncols();
        if self.n == 0 || k == 0 {
            return Ok(());
        }
        let one = <F as num_traits::NumCast>::from(1.0_f64).unwrap();
        let zero = <F as num_traits::NumCast>::from(0.0_f64).unwrap();

        let mut t1 = DenseMatrix::<F>::zeros(client, self.n, k);
        let t2 = DenseMatrix::<F>::zeros(client, self.n, k);
        csr_spmm(
            client,
            Transpose::NoTrans,
            one,
            &self.wt_mat,
            r,
            zero,
            &mut t1,
        )?;
        scale_raw_mat_rows(
            client,
            &self.inv_d,
            t1.handle(),
            t1.ld(),
            t2.handle(),
            t2.ld(),
            self.n,
            k,
        );
        csr_spmm(client, Transpose::NoTrans, one, &self.z_mat, &t2, zero, z)
    }
}
