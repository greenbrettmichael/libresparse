//! Non-symmetric dense eigensolver (`geev`), real Schur decomposition (`gees`),
//! and blocked Householder upper Hessenberg reduction (`gehrd` / `orghr`).
//!
//! # Routines
//! Conventions match LAPACK (`dgehrd`/`sgehrd`, `dorghr`/`sorghr`, `dgees`/`sgees`,
//! `dgeev`/`sgeev`) and NVIDIA cuSOLVER (`cusolverDnXgeev`):
//! - [`gehrd`]: Reduces a general real `n × n` matrix `A` to upper Hessenberg form
//!   `A = Q H Qᵀ` via GPU blocked `lahr2` Householder reduction (panel width 32, zero
//!   host synchronizations, ~80% of FLOPs in GPU BLAS-3 `gemm`).
//! - [`orghr`]: Forms the explicit orthogonal matrix `Q` from [`GehrdResult`] via GPU
//!   blocked compact-WY `ormqr_submatrix`.
//! - [`gees`]: Computes the real Schur decomposition `A = Q T Qᵀ` with quasi-upper-triangular
//!   `T` (`1 × 1` real diagonal blocks and standardized `2 × 2` complex-conjugate blocks) using
//!   Braman–Byers–Mathias multi-shift Francis QR (`dlaqr0`/`dlaqr3`/`dlaqr5`) with Aggressive
//!   Early Deflation and Level-3 tiled similarity updates (CPU for `n < 512`, GPU-resident
//!   BLAS-3 for `n ≥ 512`).
//! - [`geev`]: Computes all eigenvalues `(λ_re, λ_im)` and optional left/right eigenvectors
//!   (`v_Lᴴ A = λ v_Lᴴ`, `A v_R = λ v_R`) using Parlett–Reinsch exact power-of-2 balancing
//!   (`gebal`/`gebak`), real Schur reduction, parallel Schur eigenvector back/forward
//!   substitution (`dtrevc3`), and GPU `gemm` back-transformation. Complex conjugate pairs at
//!   indices `(j, j + 1)` use LAPACK real/imaginary column packing: column `j` holds `Re(v)` and
//!   column `j + 1` holds `Im(v)` for `λⱼ = α + i β` (`β > 0`), and `λⱼ₊₁ = α − i β` has
//!   eigenvector `Re(v) − i Im(v)`.
//!
//! # References
//! - Francis, J. G. F. (1961, 1962). The QR transformation: A unitary analogue to the LR
//!   transformation — Parts 1 & 2. *The Computer Journal*, 4(3), 265–271; 4(4), 332–345.
//! - Braman, K., Byers, R., & Mathias, R. (2002). The multishift QR algorithm. Part I:
//!   Maintaining well-focused shifts and level 3 performance; Part II: Aggressive early
//!   deflation. *SIAM Journal on Matrix Analysis and Applications*, 23(4), 929–973.
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.
//! - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.). SIAM.

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::blas2::gemv_submatrix;
use crate::blas3::{gemm, gemm_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::qr::ormqr_submatrix;
use crate::spectral_common::{
    cpu_dlanv2, cpu_move_schur_block_up, dense_to_f64_col_major, extract_schur_eigenvalues,
    f64_col_major_to_dense, f64_to_scalar,
};
use crate::types::{DeviceVec, launch_config_1d};

/// Panel width for GPU blocked Householder Hessenberg reduction (`gehrd` / `lahr2`).
const GEHRD_BLOCK_SIZE: usize = 32;
/// Minimum matrix dimension to invoke GPU blocked `gehrd` inside `gees`/`geev`.
const GPU_GEHRD_MIN_N: usize = 512;
/// Minimum active submatrix dimension to run GPU-resident multi-shift Francis QR (`gpu_multishift_schur`),
/// keeping `H` and `Q` on device and executing all off-diagonal similarity updates via GPU BLAS-3 `gemm`.
const GPU_SCHUR_MIN_N: usize = 512;
/// Active submatrix size threshold for switching from single-bulge `dlahqr` to
/// multi-shift Francis QR + Aggressive Early Deflation (`dlaqr0`/`dlaqr3`/`dlaqr5`).
const MULTISHIFT_MIN_NH: usize = 64;
/// Maximum number of paired double-shift bulges chased simultaneously (`ns <= 2 * MAX_NBM = 64`).
const MAX_NBM: usize = 32;

/// Schur vector computation mode for [`gees`] (matching LAPACK `JOBVS`).
///
/// Controls whether the orthogonal Schur basis `Q` is accumulated alongside the quasi-upper-triangular
/// Schur factor `T`. Choose [`SchurJob::SchurOnly`] when only the eigenvalues or the Schur form `T`
/// itself is required, or [`SchurJob::SchurAndVectors`] when solving matrix equations (Sylvester,
/// Lyapunov, Riccati) or evaluating matrix functions (`exp(A)`, `log(A)`, `sqrt(A)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SchurJob {
    /// Compute the real Schur form `T` and eigenvalues only (`JOBVS = 'N'`).
    SchurOnly,
    /// Compute the real Schur form `T`, eigenvalues, and orthogonal Schur vectors `Q`
    /// (`JOBVS = 'V'`).
    SchurAndVectors,
}

/// Eigenvector computation mode for [`geev`] (matching LAPACK `JOBVL` and `JOBVR`).
///
/// Independently controls whether left eigenvectors (`v_Lᴴ A = λ v_Lᴴ`) and/or right eigenvectors
/// (`A v_R = λ v_R`) are computed. Setting both to [`GeevJob::None`] skips Schur vector
/// accumulation (`Q`) and full off-diagonal Schur updates, accelerating eigenvalue-only stability
/// analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeevJob {
    /// Do not compute this eigenvector matrix (`'N'`).
    None,
    /// Compute unit-2-norm eigenvectors in LAPACK real/imaginary column packing (`'V'`).
    Compute,
}

/// Output of [`gehrd`]: upper Hessenberg matrix `H` and compact Householder reflectors.
///
/// Encodes the orthogonal similarity reduction `A = Q H Qᵀ` in LAPACK's packed in-place storage
/// format. Used as the front-end reduction stage for Francis QR ([`gees`], [`geev`]), frequency
/// response evaluation `(s I - A)⁻¹` in control theory, and explicit orthogonal basis generation
/// via [`orghr`].
pub struct GehrdResult<F: Float> {
    /// `n × n` column-major matrix on device storing the upper Hessenberg matrix `H` on and above
    /// the first subdiagonal, and the elementary Householder reflector tails below the first
    /// subdiagonal (matching LAPACK `dgehrd`).
    pub hessenberg: DenseMatrix<F>,
    /// Scalar factors `τⱼ` (`len = n.saturating_sub(1)`) of the elementary reflectors
    /// `Hⱼ = I - τⱼ vⱼ vⱼᵀ` (`tau[n - 2] = 0` when `n ≥ 2`).
    pub tau: DeviceVec<F>,
}

/// Output of [`gees`]: real Schur form `T`, optional orthogonal Schur vectors `Q`, and eigenvalues.
///
/// Represents the orthogonal similarity factorization `A = Q T Qᵀ` where `Q` is orthogonal
/// (`Qᵀ Q = I`) and `T` is quasi-upper-triangular (`1 × 1` blocks for real eigenvalues and
/// standardized `2 × 2` blocks for complex-conjugate pairs). Because `Q` is orthogonal (condition
/// number 1), the real Schur decomposition is preferred over full eigendecomposition for
/// evaluating matrix functions (`exp(A)`, `sqrt(A)`, `log(A)`), solving Sylvester, Lyapunov, and
/// algebraic Riccati equations in control theory, and computing invariant subspaces of
/// non-normal or defective matrices.
pub struct SchurResult<F: Float> {
    /// Quasi-upper-triangular real Schur factor `T` (`n × n`) on device.
    pub schur_form: DenseMatrix<F>,
    /// Orthogonal Schur vectors `Q` (`n × n`, `A = Q T Qᵀ`, `Qᵀ Q = I`) when
    /// [`SchurJob::SchurAndVectors`] is requested, or `None` for [`SchurJob::SchurOnly`].
    pub schur_vectors: Option<DenseMatrix<F>>,
    /// Real parts of the `n` eigenvalues on device (in Schur diagonal block order).
    pub eigenvalues_re: DeviceVec<F>,
    /// Imaginary parts of the `n` eigenvalues on device (complex conjugate pairs appear
    /// consecutively with positive imaginary part first).
    pub eigenvalues_im: DeviceVec<F>,
}

/// Output of [`geev`]: general non-symmetric eigenvalues and optional left/right eigenvectors.
///
/// Used for linear dynamical systems stability analysis (spectral abscissa / spectral radius),
/// modal analysis of non-self-adjoint operators, Markov chain stationary distributions (left
/// eigenvectors), and eigenvalue sensitivity / condition number estimation (`1 / |v_Lᴴ v_R|`).
///
/// Complex conjugate eigenpairs `(α + i β, α − i β)` follow LAPACK `dgeev` column packing:
/// - If `eigenvalues_im[j] == 0`, column `j` is the real unit-norm eigenvector.
/// - If `eigenvalues_im[j] > 0`, `eigenvalues_im[j + 1] == -eigenvalues_im[j]` and columns
///   `j` and `j + 1` store `Re(v)` and `Im(v)` for `v = Re(v) + i Im(v)` (normalized so
///   `‖Re(v)‖₂² + ‖Im(v)‖₂² = 1`), with the conjugate eigenvector `Re(v) − i Im(v)` for `j + 1`.
pub struct GeevResult<F: Float> {
    /// Real parts of the `n` eigenvalues on device.
    pub eigenvalues_re: DeviceVec<F>,
    /// Imaginary parts of the `n` eigenvalues on device (conjugate pairs stored consecutively as
    /// `+β, −β` with `β > 0`).
    pub eigenvalues_im: DeviceVec<F>,
    /// Left eigenvectors (`n × n`, LAPACK column packing, `v_Lᴴ A = λ v_Lᴴ`) when
    /// `job_vl == GeevJob::Compute`, or `None` for [`GeevJob::None`].
    pub left_eigenvectors: Option<DenseMatrix<F>>,
    /// Right eigenvectors (`n × n`, LAPACK column packing, `A v_R = λ v_R`) when
    /// `job_vr == GeevJob::Compute`, or `None` for [`GeevJob::None`].
    pub right_eigenvectors: Option<DenseMatrix<F>>,
}

// ============================================================================
// GPU Kernels for Blocked Householder Hessenberg Reduction (gehrd / lahr2)
// ============================================================================

/// Initialize an `n x n` matrix to the identity matrix $I_n$.
#[cube(launch_unchecked)]
fn set_identity_kernel<F: Float>(out: &mut [F], n_u32: u32, ld_u32: u32) {
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        out[r + c * ld] = if r == c {
            F::new(1.0_f32)
        } else {
            F::new(0.0_f32)
        };
        idx += stride;
    }
}

/// Zero out a flat array of `len` elements.
#[cube(launch_unchecked)]
fn zero_array_kernel<F: Float>(out: &mut [F], len_u32: u32) {
    let len = len_u32 as usize;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < len {
        out[idx] = F::new(0.0_f32);
        idx += stride;
    }
}

/// Copy `n x n` dense matrix with arbitrary `ld_src` into tightly packed `ld_dst = n`.
#[cube(launch_unchecked)]
fn copy_square_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    n_u32: u32,
    ld_src_u32: u32,
    ld_dst_u32: u32,
) {
    let n = n_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let ld_dst = ld_dst_u32 as usize;
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        dst[r + c * ld_dst] = src[r + c * ld_src];
        idx += stride;
    }
}

/// 2D coalesced submatrix copy with optional zero-padding (`nrows_pad >= nrows`, `ncols_pad >= ncols`).
/// Copies `src[src_off + r + c * ld_src]` into `dst[dst_off + r + c * ld_dst]` and zero-fills
/// padded lanes so `f32` GPU `gemm_submatrix` always executes the vectorized `vec4` path.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn copy_submatrix_pad_kernel<F: Float>(
    src: &[F],
    dst: &mut [F],
    src_off_u32: u32,
    ld_src_u32: u32,
    dst_off_u32: u32,
    ld_dst_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
    nrows_pad_u32: u32,
    ncols_pad_u32: u32,
) {
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let nrows_pad = nrows_pad_u32 as usize;
    let ncols_pad = ncols_pad_u32 as usize;
    if r < nrows_pad && c < ncols_pad {
        let nrows = nrows_u32 as usize;
        let ncols = ncols_u32 as usize;
        let dst_off = dst_off_u32 as usize;
        let ld_dst = ld_dst_u32 as usize;
        let mut v = F::new(0.0_f32);
        if r < nrows && c < ncols {
            let src_off = src_off_u32 as usize;
            let ld_src = ld_src_u32 as usize;
            v = src[src_off + r + c * ld_src];
        }
        dst[dst_off + r + c * ld_dst] = v;
    }
}

/// Zero all strict lower-Hessenberg entries `h[r + c * ldh]` (`r >= c + 2`, `0 <= c < n`, `r < n`).
#[cube(launch_unchecked)]
fn zero_below_subdiag_kernel<F: Float>(h: &mut [F], n_u32: u32, ldh_u32: u32) {
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let n = n_u32 as usize;
    if r < n && c < n && r >= c + 2usize {
        h[r + c * (ldh_u32 as usize)] = F::new(0.0_f32);
    }
}

/// Extract tridiagonal entries of `H[0..n, 0..n]` (`ld = ldh`) into a flat `3 * n` buffer:
/// `out[0..n]` = diag `H[i, i]`, `out[n..2n]` = subdiag `H[i, i-1]`, `out[2n..3n]` = superdiag `H[i-1, i]`.
#[cube(launch_unchecked)]
fn extract_tridiag_kernel<F: Float>(h: &[F], out: &mut [F], n_u32: u32, ldh_u32: u32) {
    let n = n_u32 as usize;
    let ldh = ldh_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        out[i] = h[i + i * ldh];
        if i > 0usize {
            out[n + i] = h[i + (i - 1usize) * ldh];
            out[2usize * n + i] = h[(i - 1usize) + i * ldh];
        } else {
            out[n] = F::new(0.0_f32);
            out[2usize * n] = F::new(0.0_f32);
        }
        i += stride;
    }
}

/// Zero a single element `h[idx] = 0.0` (used to deflate a negligible subdiagonal in-place on GPU).
#[cube(launch_unchecked)]
fn zero_elem_kernel<F: Float>(h: &mut [F], idx_u32: u32) {
    if ABSOLUTE_POS == 0usize {
        h[idx_u32 as usize] = F::new(0.0_f32);
    }
}

/// Apply Givens similarity update on `(i1, i2)` (`i2 = i1 + 1`) to off-diagonal entries of `H`
/// (`H[i1..=i2, (i2+1)..col_end]` from left, `H[row_start..i1, i1..=i2]` from right) and write
/// standardized `2 x 2` Schur block `(a_out, b_out, c_out, d_out)` at `(i1..=i2, i1..=i2)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn apply_givens_sim_h_kernel<F: Float + CubeElement>(
    h: &mut [F],
    ldh_u32: u32,
    i1_u32: u32,
    row_start_u32: u32,
    col_end_u32: u32,
    cs: InputScalar,
    sn: InputScalar,
    a_out: InputScalar,
    b_out: InputScalar,
    c_out: InputScalar,
    d_out: InputScalar,
) {
    let cs = cs.get::<F>();
    let sn = sn.get::<F>();
    let a_out = a_out.get::<F>();
    let b_out = b_out.get::<F>();
    let c_out = c_out.get::<F>();
    let d_out = d_out.get::<F>();
    let ldh = ldh_u32 as usize;
    let i1 = i1_u32 as usize;
    let i2 = i1 + 1usize;
    let row_start = row_start_u32 as usize;
    let col_end = col_end_u32 as usize;
    let left_start = i2 + 1usize;
    let mut n_left = 0usize;
    if col_end > left_start {
        n_left = col_end - left_start;
    }
    let mut n_right = 0usize;
    if i1 > row_start {
        n_right = i1 - row_start;
    }
    let total = n_left + n_right;

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    if idx == 0usize {
        h[i1 + i1 * ldh] = a_out;
        h[i1 + i2 * ldh] = b_out;
        h[i2 + i1 * ldh] = c_out;
        h[i2 + i2 * ldh] = d_out;
    }
    while idx < total {
        if idx < n_left {
            let j = left_start + idx;
            let a = h[i1 + j * ldh];
            let b = h[i2 + j * ldh];
            h[i1 + j * ldh] = cs * a + sn * b;
            h[i2 + j * ldh] = cs * b - sn * a;
        } else {
            let i = row_start + (idx - n_left);
            let a = h[i + i1 * ldh];
            let b = h[i + i2 * ldh];
            h[i + i1 * ldh] = cs * a + sn * b;
            h[i + i2 * ldh] = cs * b - sn * a;
        }
        idx += stride;
    }
}

/// Apply Givens right rotation on columns `(i1, i1 + 1)` of `Q[0..n, :]`.
#[cube(launch_unchecked)]
fn apply_givens_right_q_kernel<F: Float + CubeElement>(
    q: &mut [F],
    n_u32: u32,
    ldq_u32: u32,
    i1_u32: u32,
    cs: InputScalar,
    sn: InputScalar,
) {
    let cs = cs.get::<F>();
    let sn = sn.get::<F>();
    let n = n_u32 as usize;
    let ldq = ldq_u32 as usize;
    let i1 = i1_u32 as usize;
    let i2 = i1 + 1usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        let a = q[i + i1 * ldq];
        let b = q[i + i2 * ldq];
        q[i + i1 * ldq] = cs * a + sn * b;
        q[i + i2 * ldq] = cs * b - sn * a;
        i += stride;
    }
}

/// Compute off-diagonal row and column 1-norms and infinity-norms of an `n × n` column-major
/// matrix `a` (`1` CTA of `block_size` threads per index `i in 0..n`).
///
/// Output layout in `stats` (length `4 * n`):
/// - `stats[0 * n + i] = sum_{r != i} |a[r, i]|` (column 1-norm)
/// - `stats[1 * n + i] = sum_{c != i} |a[i, c]|` (row 1-norm)
/// - `stats[2 * n + i] = max_{r != i} |a[r, i]|` (column inf-norm)
/// - `stats[3 * n + i] = max_{c != i} |a[i, c]|` (row inf-norm)
///
/// Used by `geev` for an exact `< 0.25 ms` GPU check of whether Parlett–Reinsch balancing
/// (`dgebal`) is the identity, avoiding full-matrix host downloads for well-scaled matrices.
#[cube(launch_unchecked)]
fn gebal_stats_kernel<F: Float + CubeElement>(
    a: &[F],
    stats: &mut [F],
    n_u32: u32,
    lda_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let i = CUBE_POS_X as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let col_base = i * lda;

    let mut c_sum = F::new(0.0_f32);
    let mut r_sum = F::new(0.0_f32);
    let mut c_max = F::new(0.0_f32);
    let mut r_max = F::new(0.0_f32);

    let mut j = tid;
    while j < n {
        if j != i {
            let av_c = F::abs(a[col_base + j]);
            let av_r = F::abs(a[i + j * lda]);
            c_sum += av_c;
            r_sum += av_r;
            if av_c > c_max {
                c_max = av_c;
            }
            if av_r > r_max {
                r_max = av_r;
            }
        }
        j += block_size;
    }

    let tot_c = block_reduce_sum::<F>(c_sum, block_size, use_plane, num_warps);
    let tot_r = block_reduce_sum::<F>(r_sum, block_size, use_plane, num_warps);
    let max_c = block_reduce_max::<F>(c_max, block_size, use_plane, num_warps);
    let max_r = block_reduce_max::<F>(r_max, block_size, use_plane, num_warps);

    if tid == 0 {
        stats[i] = tot_c;
        stats[n + i] = tot_r;
        stats[2 * n + i] = max_c;
        stats[3 * n + i] = max_r;
    }
}

/// Single-CTA fused `lahr2` panel step for column `j` inside panel starting at `k0`:
/// 1. Loads `col_work[0..n] = H[0..n, k0 + j]`.
/// 2. If `j > 0`, applies prior right updates `- Y[:, 0..j] * (T[0..j, 0..j] * V[j-1, 0..j]^T)`
///    and prior left updates `(I - V[:, 0..j] * T[0..j, 0..j]^T * V[:, 0..j]^T)` on rows `k0+1..n`.
/// 3. Generates Householder reflector `(v_j, tau_j, beta_j)` on `col_work[k0+j+1 .. n]` with
///    overflow/underflow-safe scaling.
/// 4. Stores finalized `H[0..k0+j+2, k0+j]`, reflector tail `H[k0+j+2..n, k0+j]`, unit-lower
///    `V[0..m_v, j]`, `tau[k0 + j]`, and updates `T[0..=j, j]` for the compact-WY block reflector.
///
/// All barriers (`sync_cube`) are strictly WGSL-uniform across the CTA.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lahr2_panel_step_kernel<F: Float>(
    h: &mut [F],
    v_panel: &mut [F],
    y_panel: &[F],
    t_panel: &mut [F],
    tau_out: &mut [F],
    col_work: &mut [F],
    n_u32: u32,
    ldh_u32: u32,
    k0_u32: u32,
    j_u32: u32,
    ldv_u32: u32,
    ldt_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let ldh = ldh_u32 as usize;
    let k0 = k0_u32 as usize;
    let j = j_u32 as usize;
    let ldv = ldv_u32 as usize;
    let ldt = ldt_u32 as usize;
    let col = k0 + j;
    let row_start = k0 + 1;
    let m_v = n - row_start;
    let head_row = k0 + j + 1;

    // Small shared buffers: 32*3 + 8 = 104 floats (< 1 KB even in f64).
    let mut s_small = Shared::<[F]>::new_slice(128usize);
    // Layout inside s_small:
    // [0..32]:  s_vec (right-update weights or T-update dot products)
    // [32..64]: p_vec (left-update V^T * col_work)
    // [64..96]: q_vec (left-update T^T * p_vec)
    // [96..104]: scalar scratch (max_abs, head, sigma, beta, tau, inv_alpha)

    // Step 1: Compute right-update weights s_vec[0..j] = T[0..j, 0..j] * V[j-1, 0..j]^T.
    if j > 0 && tid < j {
        let mut acc = F::new(0.0_f32);
        let mut c = tid;
        while c < j {
            acc += t_panel[tid + c * ldt] * v_panel[(j - 1) + c * ldv];
            c += 1;
        }
        s_small[tid] = acc;
    }
    sync_cube();

    // Load column and apply right update into col_work[0..n].
    let mut r = tid;
    while r < n {
        let mut val = h[r + col * ldh];
        let mut c = 0usize;
        while c < j {
            val -= y_panel[r + c * n] * s_small[c];
            c += 1;
        }
        col_work[r] = val;
        r += block_size;
    }
    sync_cube();

    // Step 2: Apply left update (I - V[:, 0..j] * T[0..j, 0..j]^T * V[:, 0..j]^T) to col_work[k0+1..n].
    // Reduce p_vec[c] = dot(V[:, c], col_work[row_start..n]) for each c in 0..j.
    if comptime!(use_plane && num_warps == 8 && block_size == 256) {
        let warp_id = tid / 32;
        let lane = tid % 32;
        let mut c_idx = warp_id;
        while c_idx < j {
            let mut partial = F::new(0.0_f32);
            let mut rv = c_idx + lane;
            while rv < m_v {
                partial += v_panel[rv + c_idx * ldv] * col_work[row_start + rv];
                rv += 32;
            }
            let total = plane_sum(partial);
            if lane == 0 {
                s_small[32 + c_idx] = total;
            }
            c_idx += 8;
        }
        sync_cube();
    } else {
        let mut c_idx = 0usize;
        while c_idx < j {
            let mut partial = F::new(0.0_f32);
            let mut rv = tid + c_idx;
            while rv < m_v {
                partial += v_panel[rv + c_idx * ldv] * col_work[row_start + rv];
                rv += block_size;
            }
            let total = block_reduce_sum::<F>(partial, block_size, use_plane, num_warps);
            if tid == 0 {
                s_small[32 + c_idx] = total;
            }
            sync_cube();
            c_idx += 1;
        }
    }

    // Compute q_vec[0..j] = T[0..j, 0..j]^T * p_vec[0..j].
    if j > 0 && tid < j {
        let mut acc = F::new(0.0_f32);
        let mut rr = 0usize;
        while rr <= tid {
            acc += t_panel[rr + tid * ldt] * s_small[32 + rr];
            rr += 1;
        }
        s_small[64 + tid] = acc;
    }
    sync_cube();

    // Apply col_work[row_start + rv] -= sum_{c=0..j} V[rv, c] * q_vec[c].
    let mut rv = tid;
    while rv < m_v {
        let mut val = col_work[row_start + rv];
        let mut c = 0usize;
        while c < j {
            val -= v_panel[rv + c * ldv] * s_small[64 + c];
            c += 1;
        }
        col_work[row_start + rv] = val;
        rv += block_size;
    }
    sync_cube();

    // Write finalized upper rows 0..head_row back to H[:, col].
    let mut r_up = tid;
    while r_up < head_row {
        h[r_up + col * ldh] = col_work[r_up];
        r_up += block_size;
    }

    // Step 3: Generate Householder reflector on col_work[head_row..n].
    let mut local_max = F::new(0.0_f32);
    let mut r_tail = head_row + 1 + tid;
    while r_tail < n {
        let av = F::abs(col_work[r_tail]);
        if av > local_max {
            local_max = av;
        }
        r_tail += block_size;
    }
    let tail_max = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
    if tid == 0 {
        let head = col_work[head_row];
        let ah = F::abs(head);
        let scale = if ah > tail_max { ah } else { tail_max };
        s_small[96] = scale;
        s_small[97] = head;
        s_small[102] = tail_max;
    }
    sync_cube();

    let scale = s_small[96];
    let inv_scale = if scale > F::new(0.0_f32) {
        F::new(1.0_f32) / scale
    } else {
        F::new(0.0_f32)
    };

    let mut local_sq = F::new(0.0_f32);
    let mut r_sq = head_row + 1 + tid;
    while r_sq < n {
        let x = col_work[r_sq] * inv_scale;
        local_sq += x * x;
        r_sq += block_size;
    }
    let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

    if tid == 0 {
        let head = s_small[97];
        let t_max = s_small[102];
        if t_max == F::new(0.0_f32) {
            s_small[98] = head; // beta
            s_small[99] = F::new(0.0_f32); // tau
            s_small[100] = F::new(0.0_f32); // inv_alpha
        } else {
            let hs = head * inv_scale;
            let norm_s = F::sqrt(hs * hs + tail_sq);
            let norm = norm_s * scale;
            let beta = if head >= F::new(0.0_f32) { -norm } else { norm };
            let alpha = head - beta;
            let tau = (beta - head) / beta;
            let inv_alpha = F::new(1.0_f32) / alpha;
            s_small[98] = beta;
            s_small[99] = tau;
            s_small[100] = inv_alpha;
        }
        h[head_row + col * ldh] = s_small[98];
        tau_out[col] = s_small[99];
    }
    sync_cube();

    let tau_j = s_small[99];
    let inv_alpha = s_small[100];

    // Write V[0..m_v, j] and H[head_row+1..n, col].
    let mut rv_w = tid;
    while rv_w < m_v {
        if rv_w < j {
            v_panel[rv_w + j * ldv] = F::new(0.0_f32);
        } else if rv_w == j {
            v_panel[rv_w + j * ldv] = F::new(1.0_f32);
        } else {
            let val = col_work[row_start + rv_w] * inv_alpha;
            v_panel[rv_w + j * ldv] = val;
            h[(row_start + rv_w) + col * ldh] = val;
        }
        rv_w += block_size;
    }
    sync_cube();

    // Step 4: Compute T[0..=j, j]:
    // tv[c] = dot(V[j..m_v, c], V[j..m_v, j]) for c in 0..j.
    if comptime!(use_plane && num_warps == 8 && block_size == 256) {
        let warp_id = tid / 32;
        let lane = tid % 32;
        let mut c_t = warp_id;
        while c_t < j {
            let mut partial = F::new(0.0_f32);
            let mut rv_d = j + lane;
            while rv_d < m_v {
                partial += v_panel[rv_d + c_t * ldv] * v_panel[rv_d + j * ldv];
                rv_d += 32;
            }
            let total = plane_sum(partial);
            if lane == 0 {
                s_small[c_t] = total;
            }
            c_t += 8;
        }
        sync_cube();
    } else {
        let mut c_t = 0usize;
        while c_t < j {
            let mut partial = F::new(0.0_f32);
            let mut rv_d = j + tid;
            while rv_d < m_v {
                partial += v_panel[rv_d + c_t * ldv] * v_panel[rv_d + j * ldv];
                rv_d += block_size;
            }
            let total = block_reduce_sum::<F>(partial, block_size, use_plane, num_warps);
            if tid == 0 {
                s_small[c_t] = total;
            }
            sync_cube();
            c_t += 1;
        }
    }

    // T[r, j] = -tau_j * sum_{c=r..j} T[r, c] * tv[c], T[j, j] = tau_j, T[r>j, j] = 0.
    let mut rt = tid;
    while rt < ldt {
        if rt < j {
            let mut acc = F::new(0.0_f32);
            let mut cc = rt;
            while cc < j {
                acc += t_panel[rt + cc * ldt] * s_small[cc];
                cc += 1;
            }
            t_panel[rt + j * ldt] = -tau_j * acc;
        } else if rt == j {
            t_panel[rt + j * ldt] = tau_j;
        } else {
            t_panel[rt + j * ldt] = F::new(0.0_f32);
        }
        rt += block_size;
    }
}

/// GPU blocked Householder reduction to upper Hessenberg form (`dgehrd` / `sgehrd`).
///
/// Reduces a general real `n × n` matrix `A` via orthogonal similarity to `A = Q H Qᵀ`, where `H`
/// is upper Hessenberg (zero strictly below the first subdiagonal) and
/// `Q = H₀ H₁ ⋯ Hₙ₋₃` is stored implicitly via the elementary Householder reflector tails below
/// the first subdiagonal together with the scalar factors `tau`.
///
/// # Algorithm
/// Executes LAPACK's blocked `lahr2` panel factorization on GPU (panel width 32) using fused
/// single-CTA Householder generation and compact-WY triangular factor accumulation (`T`), followed
/// by Level-3 GPU `gemm_submatrix` two-sided trailing updates (`H ← (I - V Tᵀ Vᵀ) (H - Y T Vᵀ)`),
/// keeping ~80% of FLOPs in BLAS-3 with zero host synchronizations.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate device buffers and launch GPU kernels.
/// - `a`: General real square `n × n` column-major [`DenseMatrix`] on device (not modified).
///
/// # Returns
/// A [`GehrdResult`] containing the packed `n × n` matrix (`H` on and above the first subdiagonal,
/// Householder reflector vectors below it) and the `tau` vector of length `n.saturating_sub(1)`.
/// Matrices with `n ≤ 2` are already upper Hessenberg and are copied unchanged with zero `tau`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a` is not square (`a.nrows() != a.ncols()`).
///
/// # References
/// - Quintana-Ortí, G., & van de Geijn, R. (2006). Improving the performance of reduction to
///   Hessenberg form. *ACM Transactions on Mathematical Software*, 32(2), 180–194.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §7.4.2. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dgehrd`/`sgehrd`. SIAM.
pub fn gehrd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<GehrdResult<F>> {
    crate::context::require_float_support::<F>(client, "gehrd")?;
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "gehrd requires a square matrix, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    let h = DenseMatrix::<F>::uninit(client, n, n);
    if n > 0 {
        let (cc, cd) = launch_config_1d(n * n);
        unsafe {
            copy_square_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a.as_array_arg(),
                h.as_array_arg(),
                n as u32,
                a.ld() as u32,
                h.ld() as u32,
            );
        }
    }
    let tau = DeviceVec::<F>::zeros(client, n.saturating_sub(1));
    if n <= 2 {
        return Ok(GehrdResult { hessenberg: h, tau });
    }

    let nb = GEHRD_BLOCK_SIZE.min(n - 2);
    let max_mv = n - 1;
    let v_panel = DeviceVec::<F>::uninit(client, max_mv * nb);
    let y_panel = DeviceVec::<F>::uninit(client, n * nb);
    let t_panel = DeviceVec::<F>::zeros(client, nb * nb);
    let w_buf = DeviceVec::<F>::uninit(client, n * nb);
    let z_buf = DeviceVec::<F>::uninit(client, nb * n);
    let z2_buf = DeviceVec::<F>::uninit(client, nb * n);
    let col_work = DeviceVec::<F>::uninit(client, n);

    let h_buf = RawBuf::new(h.handle(), h.storage_len());
    let v_buf = RawBuf::new(v_panel.handle(), v_panel.len());
    let y_buf = RawBuf::new(y_panel.handle(), y_panel.len());
    let t_buf = RawBuf::new(t_panel.handle(), t_panel.len());
    let w_raw = RawBuf::new(w_buf.handle(), w_buf.len());
    let z_raw = RawBuf::new(z_buf.handle(), z_buf.len());
    let z2_raw = RawBuf::new(z2_buf.handle(), z2_buf.len());

    let (use_plane, num_warps) = plane_reduce_params(client);
    let zero = F::new(0.0);
    let one = F::new(1.0);
    let neg_one = F::new(-1.0);

    let mut k0 = 0usize;
    while k0 + 2 < n {
        let jb = (n - 2 - k0).min(nb);
        let m_v = n - k0 - 1;

        // Zero T before each panel (only nb*nb floats).
        let (zt_cc, zt_cd) = launch_config_1d(jb * jb);
        unsafe {
            zero_array_kernel::launch_unchecked::<F>(
                client,
                zt_cc,
                zt_cd,
                t_panel.as_array_arg(),
                (jb * jb) as u32,
            );
        }

        for j in 0..jb {
            unsafe {
                lahr2_panel_step_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    h.as_array_arg(),
                    v_panel.as_array_arg(),
                    y_panel.as_array_arg(),
                    t_panel.as_array_arg(),
                    tau.as_array_arg(),
                    col_work.as_array_arg(),
                    n as u32,
                    h.ld() as u32,
                    k0 as u32,
                    j as u32,
                    m_v as u32,
                    jb as u32,
                    REDUCE_BLOCK_SIZE as usize,
                    use_plane,
                    num_warps,
                );
            }

            // Y[:, j] = H[:, k0 + 1 + j .. n] * V[j .. m_v, j].
            let a_col_start = k0 + 1 + j;
            let a_ncols = n - a_col_start;
            gemv_submatrix::<F>(
                client,
                Transpose::NoTrans,
                n,
                a_ncols,
                one,
                h_buf,
                a_col_start * n,
                n,
                v_buf,
                j + j * m_v,
                zero,
                y_buf,
                j * n,
            );
        }

        // Trailing BLAS-3 updates on columns k_end .. n.
        let k_end = k0 + jb;
        let n_trail = n - k_end;
        if n_trail > 0 {
            // 1. Right update:
            //    W = Y[:, 0..jb] * T[0..jb, 0..jb]  (n x jb)
            //    H[0..n, k_end..n] -= W * V[jb-1..m_v, 0..jb]^T
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                n,
                jb,
                jb,
                one,
                y_buf,
                0,
                n,
                t_buf,
                0,
                jb,
                zero,
                w_raw,
                0,
                n,
            );
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                n,
                n_trail,
                jb,
                neg_one,
                w_raw,
                0,
                n,
                v_buf,
                jb - 1,
                m_v,
                one,
                h_buf,
                k_end * n,
                n,
            );

            // 2. Left update on rows k0+1..n, cols k_end..n:
            //    Z  = V^T * H[k0+1..n, k_end..n]  (jb x n_trail)
            //    Z2 = T^T * Z                     (jb x n_trail)
            //    H[k0+1..n, k_end..n] -= V * Z2
            gemm_submatrix::<F>(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                jb,
                n_trail,
                m_v,
                one,
                v_buf,
                0,
                m_v,
                h_buf,
                (k0 + 1) + k_end * n,
                n,
                zero,
                z_raw,
                0,
                jb,
            );
            gemm_submatrix::<F>(
                client,
                Transpose::Trans,
                Transpose::NoTrans,
                jb,
                n_trail,
                jb,
                one,
                t_buf,
                0,
                jb,
                z_raw,
                0,
                jb,
                zero,
                z2_raw,
                0,
                jb,
            );
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                m_v,
                n_trail,
                jb,
                neg_one,
                v_buf,
                0,
                m_v,
                z2_raw,
                0,
                jb,
                one,
                h_buf,
                (k0 + 1) + k_end * n,
                n,
            );
        }

        k0 += jb;
    }

    Ok(GehrdResult { hessenberg: h, tau })
}

/// Generate the explicit `n × n` orthogonal matrix `Q` from a [`GehrdResult`] (`dorghr` / `sorghr`).
///
/// Forms `Q = H₀ H₁ ⋯ Hₙ₋₃` so that `A = Q H Qᵀ` and `Qᵀ Q = Iₙ`, where `H` is the upper
/// Hessenberg part of `gehrd_res.hessenberg`.
///
/// # Algorithm
/// Initializes `Q = Iₙ` on GPU and applies the `n - 2` elementary Householder reflectors stored
/// below the first subdiagonal of `gehrd_res.hessenberg` to the trailing `(n - 1) × (n - 1)`
/// submatrix `Q[1..n, 1..n]` using GPU blocked compact-WY `ormqr_submatrix`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate `Q` and launch GPU kernels.
/// - `gehrd_res`: Output of [`gehrd`] containing the packed Householder reflectors and `tau`
///   factors.
///
/// # Returns
/// The explicit `n × n` column-major orthogonal matrix `Q` on device (`Qᵀ Q = Iₙ`). For `n ≤ 2`,
/// returns the identity matrix `Iₙ`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `gehrd_res.hessenberg` is not square.
///
/// # References
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.1.6 & §7.4.2.
///   Johns Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dorghr`/`sorghr`. SIAM.
pub fn orghr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    gehrd_res: &GehrdResult<F>,
) -> Result<DenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "orghr")?;
    let n = gehrd_res.hessenberg.nrows();
    if n != gehrd_res.hessenberg.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "orghr requires a square hessenberg matrix, got {}x{}",
            gehrd_res.hessenberg.nrows(),
            gehrd_res.hessenberg.ncols()
        )));
    }
    let q = DenseMatrix::<F>::uninit(client, n, n);
    if n > 0 {
        let (cc, cd) = launch_config_1d(n * n);
        unsafe {
            set_identity_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                q.as_array_arg(),
                n as u32,
                q.ld() as u32,
            );
        }
    }
    if n <= 2 {
        return Ok(q);
    }

    let h_buf = RawBuf::new(
        gehrd_res.hessenberg.handle(),
        gehrd_res.hessenberg.storage_len(),
    );
    let tau_buf = RawBuf::new(gehrd_res.tau.handle(), gehrd_res.tau.len());
    let q_buf = RawBuf::new(q.handle(), q.storage_len());

    ormqr_submatrix::<F>(
        client,
        Transpose::NoTrans,
        n - 1,
        n - 2,
        n - 1,
        h_buf,
        1,
        gehrd_res.hessenberg.ld(),
        tau_buf,
        q_buf,
        1 + q.ld(),
        q.ld(),
    );

    Ok(q)
}

// ============================================================================
// Multi-Threaded Blocked CPU Level-3 Similarity Updates for Multi-Shift QR
// ============================================================================

/// Cached hardware parallelism to avoid repeated OS queries in hot loops.
fn cached_max_threads() -> usize {
    static MAX_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_T.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(16)
    })
}

/// Apply `C[row0..row1, col0..col1] <- C[row0..row1, col0..col1] * U` (`U` is `w x w`, column-major)
/// where `w = col1 - col0`. Uses an L1-tiled 4-way unrolled contiguous AXPY microkernel, spawning
/// worker threads only for very large full-matrix updates (`work_flops >= 16_000_000`).
fn apply_right_orth_update(
    mat: &mut [f64],
    ld: usize,
    row0: usize,
    row1: usize,
    col0: usize,
    u: &[f64],
    w: usize,
) {
    let nrows = row1.saturating_sub(row0);
    if nrows == 0 || w == 0 {
        return;
    }
    let work_flops = nrows * w * w;
    let n_threads = if work_flops >= 2_000_000 {
        (w / 16).clamp(1, cached_max_threads())
    } else {
        1
    };

    if n_threads <= 1 {
        apply_right_orth_chunk(mat, ld, row0, row1, col0, u, w);
        return;
    }

    let mut src = vec![0.0f64; nrows * w];
    for c in 0..w {
        let m_off = row0 + (col0 + c) * ld;
        src[c * nrows..(c + 1) * nrows].copy_from_slice(&mat[m_off..m_off + nrows]);
    }
    let mut dst = vec![0.0f64; nrows * w];
    let cols_per_thread = w.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (t_idx, dst_chunk) in dst.chunks_mut(cols_per_thread * nrows).enumerate() {
            let c_start = t_idx * cols_per_thread;
            let c_len = dst_chunk.len() / nrows;
            let src_ref = &src;
            s.spawn(move || {
                const RB: usize = 64;
                let mut r0 = 0usize;
                while r0 < nrows {
                    let rb = (nrows - r0).min(RB);
                    for lc in 0..c_len {
                        let j = c_start + lc;
                        let out_col = &mut dst_chunk[lc * nrows + r0..lc * nrows + r0 + rb];
                        let u_col = &u[j * w..(j + 1) * w];
                        let mut k = 0usize;
                        while k + 4 <= w {
                            let u0 = u_col[k];
                            let u1 = u_col[k + 1];
                            let u2 = u_col[k + 2];
                            let u3 = u_col[k + 3];
                            let s0 = &src_ref[k * nrows + r0..k * nrows + r0 + rb];
                            let s1 = &src_ref[(k + 1) * nrows + r0..(k + 1) * nrows + r0 + rb];
                            let s2 = &src_ref[(k + 2) * nrows + r0..(k + 2) * nrows + r0 + rb];
                            let s3 = &src_ref[(k + 3) * nrows + r0..(k + 3) * nrows + r0 + rb];
                            for r in 0..rb {
                                out_col[r] += s0[r] * u0 + s1[r] * u1 + s2[r] * u2 + s3[r] * u3;
                            }
                            k += 4;
                        }
                        while k < w {
                            let uk = u_col[k];
                            if uk != 0.0 {
                                let sk = &src_ref[k * nrows + r0..k * nrows + r0 + rb];
                                for r in 0..rb {
                                    out_col[r] += sk[r] * uk;
                                }
                            }
                            k += 1;
                        }
                    }
                    r0 += rb;
                }
            });
        }
    });
    for c in 0..w {
        let m_off = row0 + (col0 + c) * ld;
        mat[m_off..m_off + nrows].copy_from_slice(&dst[c * nrows..(c + 1) * nrows]);
    }
}

fn apply_right_orth_chunk(
    mat: &mut [f64],
    ld: usize,
    row0: usize,
    row1: usize,
    col0: usize,
    u: &[f64],
    w: usize,
) {
    const RB: usize = 64;
    let rb_max = (row1 - row0).min(RB);
    let mut tile_in = vec![0.0f64; rb_max * w];
    let mut tile_out = vec![0.0f64; rb_max * w];
    let mut r0 = row0;
    while r0 < row1 {
        let rb = (row1 - r0).min(RB);
        for c in 0..w {
            let off = r0 + (col0 + c) * ld;
            tile_in[c * rb..(c + 1) * rb].copy_from_slice(&mat[off..off + rb]);
        }
        tile_out[..rb * w].fill(0.0);
        // Process 2 output columns at a time to halve tile_in L1 loads while keeping registers clean.
        let mut j = 0usize;
        while j + 2 <= w {
            let (left, right) = tile_out.split_at_mut((j + 1) * rb);
            let out0 = &mut left[j * rb..(j + 1) * rb];
            let out1 = &mut right[..rb];
            let u0_col = &u[j * w..(j + 1) * w];
            let u1_col = &u[(j + 1) * w..(j + 2) * w];
            let mut k = 0usize;
            while k + 4 <= w {
                let a0 = u0_col[k];
                let a1 = u0_col[k + 1];
                let a2 = u0_col[k + 2];
                let a3 = u0_col[k + 3];
                let b0 = u1_col[k];
                let b1 = u1_col[k + 1];
                let b2 = u1_col[k + 2];
                let b3 = u1_col[k + 3];
                let s0 = &tile_in[k * rb..(k + 1) * rb];
                let s1 = &tile_in[(k + 1) * rb..(k + 2) * rb];
                let s2 = &tile_in[(k + 2) * rb..(k + 3) * rb];
                let s3 = &tile_in[(k + 3) * rb..(k + 4) * rb];
                for r in 0..rb {
                    let v0 = s0[r];
                    let v1 = s1[r];
                    let v2 = s2[r];
                    let v3 = s3[r];
                    out0[r] += v0 * a0 + v1 * a1 + v2 * a2 + v3 * a3;
                    out1[r] += v0 * b0 + v1 * b1 + v2 * b2 + v3 * b3;
                }
                k += 4;
            }
            while k < w {
                let a = u0_col[k];
                let b = u1_col[k];
                let sk = &tile_in[k * rb..(k + 1) * rb];
                for r in 0..rb {
                    let vk = sk[r];
                    out0[r] += vk * a;
                    out1[r] += vk * b;
                }
                k += 1;
            }
            j += 2;
        }
        if j < w {
            let out_col = &mut tile_out[j * rb..(j + 1) * rb];
            let u_col = &u[j * w..(j + 1) * w];
            let mut k = 0usize;
            while k + 4 <= w {
                let u0 = u_col[k];
                let u1 = u_col[k + 1];
                let u2 = u_col[k + 2];
                let u3 = u_col[k + 3];
                let s0 = &tile_in[k * rb..(k + 1) * rb];
                let s1 = &tile_in[(k + 1) * rb..(k + 2) * rb];
                let s2 = &tile_in[(k + 2) * rb..(k + 3) * rb];
                let s3 = &tile_in[(k + 3) * rb..(k + 4) * rb];
                for r in 0..rb {
                    out_col[r] += s0[r] * u0 + s1[r] * u1 + s2[r] * u2 + s3[r] * u3;
                }
                k += 4;
            }
            while k < w {
                let uk = u_col[k];
                if uk != 0.0 {
                    let sk = &tile_in[k * rb..(k + 1) * rb];
                    for r in 0..rb {
                        out_col[r] += sk[r] * uk;
                    }
                }
                k += 1;
            }
        }
        for c in 0..w {
            let off = r0 + (col0 + c) * ld;
            mat[off..off + rb].copy_from_slice(&tile_out[c * rb..(c + 1) * rb]);
        }
        r0 += rb;
    }
}

/// Apply `C[row0..row1, col0..col1] <- U^T * C[row0..row1, col0..col1]` (`U` is `w x w`, column-major)
/// where `w = row1 - row0`. Transposes `U` once into `u_t` (`w x w`, col-major) so that `U^T * C`
/// executes as contiguous 4-column AXPY microkernels with peak SIMD FMA utilization.
fn apply_left_orth_t_update(
    mat: &mut [f64],
    ld: usize,
    row0: usize,
    col0: usize,
    col1: usize,
    u: &[f64],
    w: usize,
) {
    let ncols = col1.saturating_sub(col0);
    if ncols == 0 || w == 0 {
        return;
    }

    // u_t[i + k * w] = U[k + i * w] = (U^T)_{i, k}, so column `k` of `u_t` is contiguous in `i`.
    let mut u_t = vec![0.0f64; w * w];
    for i in 0..w {
        let u_col = &u[i * w..(i + 1) * w];
        for k in 0..w {
            u_t[i + k * w] = u_col[k];
        }
    }

    let apply_cols = |slice: &mut [f64], c_len: usize| {
        let mut tmp = vec![0.0f64; 4 * w];
        let mut lc = 0usize;
        while lc + 4 <= c_len {
            let (t01, t23) = tmp.split_at_mut(2 * w);
            let (t0, t1) = t01.split_at_mut(w);
            let (t2, t3) = t23.split_at_mut(w);
            t0.fill(0.0);
            t1.fill(0.0);
            t2.fill(0.0);
            t3.fill(0.0);
            let b0 = lc * ld + row0;
            let b1 = (lc + 1) * ld + row0;
            let b2 = (lc + 2) * ld + row0;
            let b3 = (lc + 3) * ld + row0;
            for k in 0..w {
                let c0 = slice[b0 + k];
                let c1 = slice[b1 + k];
                let c2 = slice[b2 + k];
                let c3 = slice[b3 + k];
                let ut_k = &u_t[k * w..(k + 1) * w];
                for i in 0..w {
                    let v = ut_k[i];
                    t0[i] += v * c0;
                    t1[i] += v * c1;
                    t2[i] += v * c2;
                    t3[i] += v * c3;
                }
            }
            slice[b0..b0 + w].copy_from_slice(t0);
            slice[b1..b1 + w].copy_from_slice(t1);
            slice[b2..b2 + w].copy_from_slice(t2);
            slice[b3..b3 + w].copy_from_slice(t3);
            lc += 4;
        }
        while lc < c_len {
            let t0 = &mut tmp[..w];
            t0.fill(0.0);
            let b0 = lc * ld + row0;
            for k in 0..w {
                let c0 = slice[b0 + k];
                if c0 != 0.0 {
                    let ut_k = &u_t[k * w..(k + 1) * w];
                    for i in 0..w {
                        t0[i] += ut_k[i] * c0;
                    }
                }
            }
            slice[b0..b0 + w].copy_from_slice(t0);
            lc += 1;
        }
    };

    let work_flops = ncols * w * w;
    let n_threads = if work_flops >= 2_000_000 {
        (ncols / 16).clamp(1, cached_max_threads())
    } else {
        1
    };

    let slice = &mut mat[col0 * ld..col1 * ld];
    if n_threads <= 1 {
        apply_cols(slice, ncols);
        return;
    }

    let cols_per_thread = ncols.div_ceil(n_threads);
    std::thread::scope(|s| {
        for chunk in slice.chunks_mut(cols_per_thread * ld) {
            let c_len = chunk.len() / ld;
            let ac = &apply_cols;
            s.spawn(move || {
                ac(chunk, c_len);
            });
        }
    });
}

// ============================================================================
// Braman-Byers-Mathias Multi-Shift Francis QR + Aggressive Early Deflation
// ============================================================================

/// Apply a Givens similarity rotation on indices `(i1, i2)` to `H` (`n x n`) and optionally `Q`
/// (`nq x nq` where `nq = n` if `want_q`, else 0) on active range `col_start..col_end` / `row_start..row_end`.
#[allow(clippy::too_many_arguments)]
fn apply_givens_sim_range(
    n: usize,
    h: &mut [f64],
    q: Option<&mut [f64]>,
    i1: usize,
    i2: usize,
    cs: f64,
    sn: f64,
    left_col_start: usize,
    left_col_end: usize,
    right_row_start: usize,
    right_row_end: usize,
) {
    if cs == 1.0 && sn == 0.0 {
        return;
    }
    for j in left_col_start..left_col_end {
        let a = h[i1 + j * n];
        let b = h[i2 + j * n];
        h[i1 + j * n] = cs * a + sn * b;
        h[i2 + j * n] = -sn * a + cs * b;
    }
    for i in right_row_start..right_row_end {
        let a = h[i + i1 * n];
        let b = h[i + i2 * n];
        h[i + i1 * n] = cs * a + sn * b;
        h[i + i2 * n] = -sn * a + cs * b;
    }
    if let Some(q_mat) = q {
        for i in 0..n {
            let a = q_mat[i + i1 * n];
            let b = q_mat[i + i2 * n];
            q_mat[i + i1 * n] = cs * a + sn * b;
            q_mat[i + i2 * n] = -sn * a + cs * b;
        }
    }
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hh_right3_f64_avx2(
    c0: &mut [f64],
    c1: &mut [f64],
    c2: &mut [f64],
    w1: f64,
    w2: f64,
    tau: f64,
) {
    use std::arch::x86_64::*;
    let len = c0.len();
    let p0 = c0.as_mut_ptr();
    let p1 = c1.as_mut_ptr();
    let p2 = c2.as_mut_ptr();
    let vw1 = _mm256_set1_pd(w1);
    let vw2 = _mm256_set1_pd(w2);
    let vtau = _mm256_set1_pd(tau);
    let mut i = 0usize;
    unsafe {
        while i + 8 <= len {
            let a0 = _mm256_loadu_pd(p0.add(i));
            let a1 = _mm256_loadu_pd(p1.add(i));
            let a2 = _mm256_loadu_pd(p2.add(i));
            let b0 = _mm256_loadu_pd(p0.add(i + 4));
            let b1 = _mm256_loadu_pd(p1.add(i + 4));
            let b2 = _mm256_loadu_pd(p2.add(i + 4));

            let sa = _mm256_mul_pd(vtau, _mm256_fmadd_pd(vw2, a2, _mm256_fmadd_pd(vw1, a1, a0)));
            let sb = _mm256_mul_pd(vtau, _mm256_fmadd_pd(vw2, b2, _mm256_fmadd_pd(vw1, b1, b0)));

            _mm256_storeu_pd(p0.add(i), _mm256_sub_pd(a0, sa));
            _mm256_storeu_pd(p1.add(i), _mm256_fnmadd_pd(sa, vw1, a1));
            _mm256_storeu_pd(p2.add(i), _mm256_fnmadd_pd(sa, vw2, a2));
            _mm256_storeu_pd(p0.add(i + 4), _mm256_sub_pd(b0, sb));
            _mm256_storeu_pd(p1.add(i + 4), _mm256_fnmadd_pd(sb, vw1, b1));
            _mm256_storeu_pd(p2.add(i + 4), _mm256_fnmadd_pd(sb, vw2, b2));
            i += 8;
        }
        while i + 4 <= len {
            let a0 = _mm256_loadu_pd(p0.add(i));
            let a1 = _mm256_loadu_pd(p1.add(i));
            let a2 = _mm256_loadu_pd(p2.add(i));
            let sa = _mm256_mul_pd(vtau, _mm256_fmadd_pd(vw2, a2, _mm256_fmadd_pd(vw1, a1, a0)));
            _mm256_storeu_pd(p0.add(i), _mm256_sub_pd(a0, sa));
            _mm256_storeu_pd(p1.add(i), _mm256_fnmadd_pd(sa, vw1, a1));
            _mm256_storeu_pd(p2.add(i), _mm256_fnmadd_pd(sa, vw2, a2));
            i += 4;
        }
    }
    while i < len {
        let s = tau * (c0[i] + w1 * c1[i] + w2 * c2[i]);
        c0[i] -= s;
        c1[i] -= s * w1;
        c2[i] -= s * w2;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hh_right2_f64_avx2(c0: &mut [f64], c1: &mut [f64], w1: f64, tau: f64) {
    use std::arch::x86_64::*;
    let len = c0.len();
    let p0 = c0.as_mut_ptr();
    let p1 = c1.as_mut_ptr();
    let vw1 = _mm256_set1_pd(w1);
    let vtau = _mm256_set1_pd(tau);
    let mut i = 0usize;
    unsafe {
        while i + 8 <= len {
            let a0 = _mm256_loadu_pd(p0.add(i));
            let a1 = _mm256_loadu_pd(p1.add(i));
            let b0 = _mm256_loadu_pd(p0.add(i + 4));
            let b1 = _mm256_loadu_pd(p1.add(i + 4));
            let sa = _mm256_mul_pd(vtau, _mm256_fmadd_pd(vw1, a1, a0));
            let sb = _mm256_mul_pd(vtau, _mm256_fmadd_pd(vw1, b1, b0));
            _mm256_storeu_pd(p0.add(i), _mm256_sub_pd(a0, sa));
            _mm256_storeu_pd(p1.add(i), _mm256_fnmadd_pd(sa, vw1, a1));
            _mm256_storeu_pd(p0.add(i + 4), _mm256_sub_pd(b0, sb));
            _mm256_storeu_pd(p1.add(i + 4), _mm256_fnmadd_pd(sb, vw1, b1));
            i += 8;
        }
        while i + 4 <= len {
            let a0 = _mm256_loadu_pd(p0.add(i));
            let a1 = _mm256_loadu_pd(p1.add(i));
            let sa = _mm256_mul_pd(vtau, _mm256_fmadd_pd(vw1, a1, a0));
            _mm256_storeu_pd(p0.add(i), _mm256_sub_pd(a0, sa));
            _mm256_storeu_pd(p1.add(i), _mm256_fnmadd_pd(sa, vw1, a1));
            i += 4;
        }
    }
    while i < len {
        let s = tau * (c0[i] + w1 * c1[i]);
        c0[i] -= s;
        c1[i] -= s * w1;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hh_right3_f32_avx2(
    c0: &mut [f32],
    c1: &mut [f32],
    c2: &mut [f32],
    w1: f32,
    w2: f32,
    tau: f32,
) {
    use std::arch::x86_64::*;
    let len = c0.len();
    let p0 = c0.as_mut_ptr();
    let p1 = c1.as_mut_ptr();
    let p2 = c2.as_mut_ptr();
    let vw1 = _mm256_set1_ps(w1);
    let vw2 = _mm256_set1_ps(w2);
    let vtau = _mm256_set1_ps(tau);
    let mut i = 0usize;
    unsafe {
        while i + 16 <= len {
            let a0 = _mm256_loadu_ps(p0.add(i));
            let a1 = _mm256_loadu_ps(p1.add(i));
            let a2 = _mm256_loadu_ps(p2.add(i));
            let b0 = _mm256_loadu_ps(p0.add(i + 8));
            let b1 = _mm256_loadu_ps(p1.add(i + 8));
            let b2 = _mm256_loadu_ps(p2.add(i + 8));

            let sa = _mm256_mul_ps(vtau, _mm256_fmadd_ps(vw2, a2, _mm256_fmadd_ps(vw1, a1, a0)));
            let sb = _mm256_mul_ps(vtau, _mm256_fmadd_ps(vw2, b2, _mm256_fmadd_ps(vw1, b1, b0)));

            _mm256_storeu_ps(p0.add(i), _mm256_sub_ps(a0, sa));
            _mm256_storeu_ps(p1.add(i), _mm256_fnmadd_ps(sa, vw1, a1));
            _mm256_storeu_ps(p2.add(i), _mm256_fnmadd_ps(sa, vw2, a2));
            _mm256_storeu_ps(p0.add(i + 8), _mm256_sub_ps(b0, sb));
            _mm256_storeu_ps(p1.add(i + 8), _mm256_fnmadd_ps(sb, vw1, b1));
            _mm256_storeu_ps(p2.add(i + 8), _mm256_fnmadd_ps(sb, vw2, b2));
            i += 16;
        }
        while i + 8 <= len {
            let a0 = _mm256_loadu_ps(p0.add(i));
            let a1 = _mm256_loadu_ps(p1.add(i));
            let a2 = _mm256_loadu_ps(p2.add(i));
            let sa = _mm256_mul_ps(vtau, _mm256_fmadd_ps(vw2, a2, _mm256_fmadd_ps(vw1, a1, a0)));
            _mm256_storeu_ps(p0.add(i), _mm256_sub_ps(a0, sa));
            _mm256_storeu_ps(p1.add(i), _mm256_fnmadd_ps(sa, vw1, a1));
            _mm256_storeu_ps(p2.add(i), _mm256_fnmadd_ps(sa, vw2, a2));
            i += 8;
        }
    }
    while i < len {
        let s = tau * (c0[i] + w1 * c1[i] + w2 * c2[i]);
        c0[i] -= s;
        c1[i] -= s * w1;
        c2[i] -= s * w2;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hh_right2_f32_avx2(c0: &mut [f32], c1: &mut [f32], w1: f32, tau: f32) {
    use std::arch::x86_64::*;
    let len = c0.len();
    let p0 = c0.as_mut_ptr();
    let p1 = c1.as_mut_ptr();
    let vw1 = _mm256_set1_ps(w1);
    let vtau = _mm256_set1_ps(tau);
    let mut i = 0usize;
    unsafe {
        while i + 16 <= len {
            let a0 = _mm256_loadu_ps(p0.add(i));
            let a1 = _mm256_loadu_ps(p1.add(i));
            let b0 = _mm256_loadu_ps(p0.add(i + 8));
            let b1 = _mm256_loadu_ps(p1.add(i + 8));
            let sa = _mm256_mul_ps(vtau, _mm256_fmadd_ps(vw1, a1, a0));
            let sb = _mm256_mul_ps(vtau, _mm256_fmadd_ps(vw1, b1, b0));
            _mm256_storeu_ps(p0.add(i), _mm256_sub_ps(a0, sa));
            _mm256_storeu_ps(p1.add(i), _mm256_fnmadd_ps(sa, vw1, a1));
            _mm256_storeu_ps(p0.add(i + 8), _mm256_sub_ps(b0, sb));
            _mm256_storeu_ps(p1.add(i + 8), _mm256_fnmadd_ps(sb, vw1, b1));
            i += 16;
        }
        while i + 8 <= len {
            let a0 = _mm256_loadu_ps(p0.add(i));
            let a1 = _mm256_loadu_ps(p1.add(i));
            let sa = _mm256_mul_ps(vtau, _mm256_fmadd_ps(vw1, a1, a0));
            _mm256_storeu_ps(p0.add(i), _mm256_sub_ps(a0, sa));
            _mm256_storeu_ps(p1.add(i), _mm256_fnmadd_ps(sa, vw1, a1));
            i += 8;
        }
    }
    while i < len {
        let s = tau * (c0[i] + w1 * c1[i]);
        c0[i] -= s;
        c1[i] -= s * w1;
        i += 1;
    }
}

#[inline]
fn hh_right3_f64(c0: &mut [f64], c1: &mut [f64], c2: &mut [f64], w1: f64, w2: f64, tau: f64) {
    #[cfg(target_arch = "x86_64")]
    if c0.len() >= 4 && has_avx2_fma() {
        unsafe { hh_right3_f64_avx2(c0, c1, c2, w1, w2, tau) };
        return;
    }
    for i in 0..c0.len() {
        let s = tau * (c0[i] + w1 * c1[i] + w2 * c2[i]);
        c0[i] -= s;
        c1[i] -= s * w1;
        c2[i] -= s * w2;
    }
}

#[inline]
fn hh_right2_f64(c0: &mut [f64], c1: &mut [f64], w1: f64, tau: f64) {
    #[cfg(target_arch = "x86_64")]
    if c0.len() >= 4 && has_avx2_fma() {
        unsafe { hh_right2_f64_avx2(c0, c1, w1, tau) };
        return;
    }
    for i in 0..c0.len() {
        let s = tau * (c0[i] + w1 * c1[i]);
        c0[i] -= s;
        c1[i] -= s * w1;
    }
}

#[inline]
fn hh_right3_native<F: Float + CubeElement + num_traits::Float>(
    c0: &mut [F],
    c1: &mut [F],
    c2: &mut [F],
    w1: F,
    w2: F,
    tau: F,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        if size_of::<F>() == 4 && c0.len() >= 8 {
            let n = c0.len();
            unsafe {
                let s0 = std::slice::from_raw_parts_mut(c0.as_mut_ptr() as *mut f32, n);
                let s1 = std::slice::from_raw_parts_mut(c1.as_mut_ptr() as *mut f32, n);
                let s2 = std::slice::from_raw_parts_mut(c2.as_mut_ptr() as *mut f32, n);
                let w1_v = *(&w1 as *const F as *const f32);
                let w2_v = *(&w2 as *const F as *const f32);
                let tau_v = *(&tau as *const F as *const f32);
                hh_right3_f32_avx2(s0, s1, s2, w1_v, w2_v, tau_v);
            }
            return;
        } else if size_of::<F>() == 8 && c0.len() >= 4 {
            let n = c0.len();
            unsafe {
                let s0 = std::slice::from_raw_parts_mut(c0.as_mut_ptr() as *mut f64, n);
                let s1 = std::slice::from_raw_parts_mut(c1.as_mut_ptr() as *mut f64, n);
                let s2 = std::slice::from_raw_parts_mut(c2.as_mut_ptr() as *mut f64, n);
                let w1_v = *(&w1 as *const F as *const f64);
                let w2_v = *(&w2 as *const F as *const f64);
                let tau_v = *(&tau as *const F as *const f64);
                hh_right3_f64_avx2(s0, s1, s2, w1_v, w2_v, tau_v);
            }
            return;
        }
    }
    for i in 0..c0.len() {
        let s = tau * (c0[i] + w1 * c1[i] + w2 * c2[i]);
        c0[i] = c0[i] - s;
        c1[i] = c1[i] - s * w1;
        c2[i] = c2[i] - s * w2;
    }
}

#[inline]
fn hh_right2_native<F: Float + CubeElement + num_traits::Float>(
    c0: &mut [F],
    c1: &mut [F],
    w1: F,
    tau: F,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        if size_of::<F>() == 4 && c0.len() >= 8 {
            let n = c0.len();
            unsafe {
                let s0 = std::slice::from_raw_parts_mut(c0.as_mut_ptr() as *mut f32, n);
                let s1 = std::slice::from_raw_parts_mut(c1.as_mut_ptr() as *mut f32, n);
                let w1_v = *(&w1 as *const F as *const f32);
                let tau_v = *(&tau as *const F as *const f32);
                hh_right2_f32_avx2(s0, s1, w1_v, tau_v);
            }
            return;
        } else if size_of::<F>() == 8 && c0.len() >= 4 {
            let n = c0.len();
            unsafe {
                let s0 = std::slice::from_raw_parts_mut(c0.as_mut_ptr() as *mut f64, n);
                let s1 = std::slice::from_raw_parts_mut(c1.as_mut_ptr() as *mut f64, n);
                let w1_v = *(&w1 as *const F as *const f64);
                let tau_v = *(&tau as *const F as *const f64);
                hh_right2_f64_avx2(s0, s1, w1_v, tau_v);
            }
            return;
        }
    }
    for i in 0..c0.len() {
        let s = tau * (c0[i] + w1 * c1[i]);
        c0[i] = c0[i] - s;
        c1[i] = c1[i] - s * w1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn hh_left3_f64_avx2(
    h: &mut [f64],
    ld: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    w1: f64,
    w2: f64,
    tau: f64,
) {
    let ptr = h.as_mut_ptr();
    let mut j = col_start;
    unsafe {
        while j + 4 <= col_end {
            let p0 = ptr.add(k + j * ld);
            let p1 = p0.add(ld);
            let p2 = p1.add(ld);
            let p3 = p2.add(ld);
            let a0 = *p0;
            let b0 = *p0.add(1);
            let d0 = *p0.add(2);
            let a1 = *p1;
            let b1 = *p1.add(1);
            let d1 = *p1.add(2);
            let a2 = *p2;
            let b2 = *p2.add(1);
            let d2 = *p2.add(2);
            let a3 = *p3;
            let b3 = *p3.add(1);
            let d3 = *p3.add(2);
            let s0 = tau * w2.mul_add(d0, w1.mul_add(b0, a0));
            let s1 = tau * w2.mul_add(d1, w1.mul_add(b1, a1));
            let s2 = tau * w2.mul_add(d2, w1.mul_add(b2, a2));
            let s3 = tau * w2.mul_add(d3, w1.mul_add(b3, a3));
            *p0 = a0 - s0;
            *p0.add(1) = (-s0).mul_add(w1, b0);
            *p0.add(2) = (-s0).mul_add(w2, d0);
            *p1 = a1 - s1;
            *p1.add(1) = (-s1).mul_add(w1, b1);
            *p1.add(2) = (-s1).mul_add(w2, d1);
            *p2 = a2 - s2;
            *p2.add(1) = (-s2).mul_add(w1, b2);
            *p2.add(2) = (-s2).mul_add(w2, d2);
            *p3 = a3 - s3;
            *p3.add(1) = (-s3).mul_add(w1, b3);
            *p3.add(2) = (-s3).mul_add(w2, d3);
            j += 4;
        }
        while j < col_end {
            let p0 = ptr.add(k + j * ld);
            let a0 = *p0;
            let b0 = *p0.add(1);
            let d0 = *p0.add(2);
            let s0 = tau * w2.mul_add(d0, w1.mul_add(b0, a0));
            *p0 = a0 - s0;
            *p0.add(1) = (-s0).mul_add(w1, b0);
            *p0.add(2) = (-s0).mul_add(w2, d0);
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hh_left2_f64_avx2(
    h: &mut [f64],
    ld: usize,
    k: usize,
    col_start: usize,
    col_end: usize,
    w1: f64,
    tau: f64,
) {
    let ptr = h.as_mut_ptr();
    let mut j = col_start;
    unsafe {
        while j + 4 <= col_end {
            let p0 = ptr.add(k + j * ld);
            let p1 = p0.add(ld);
            let p2 = p1.add(ld);
            let p3 = p2.add(ld);
            let a0 = *p0;
            let b0 = *p0.add(1);
            let a1 = *p1;
            let b1 = *p1.add(1);
            let a2 = *p2;
            let b2 = *p2.add(1);
            let a3 = *p3;
            let b3 = *p3.add(1);
            let s0 = tau * w1.mul_add(b0, a0);
            let s1 = tau * w1.mul_add(b1, a1);
            let s2 = tau * w1.mul_add(b2, a2);
            let s3 = tau * w1.mul_add(b3, a3);
            *p0 = a0 - s0;
            *p0.add(1) = (-s0).mul_add(w1, b0);
            *p1 = a1 - s1;
            *p1.add(1) = (-s1).mul_add(w1, b1);
            *p2 = a2 - s2;
            *p2.add(1) = (-s2).mul_add(w1, b2);
            *p3 = a3 - s3;
            *p3.add(1) = (-s3).mul_add(w1, b3);
            j += 4;
        }
        while j < col_end {
            let p0 = ptr.add(k + j * ld);
            let a0 = *p0;
            let b0 = *p0.add(1);
            let s0 = tau * w1.mul_add(b0, a0);
            *p0 = a0 - s0;
            *p0.add(1) = (-s0).mul_add(w1, b0);
            j += 1;
        }
    }
}

/// Apply a single 2- or 3-element Householder reflector `(w, tau)` at index `k` (`nr` = 2 or 3)
/// from the left on `H[k..k+nr, col_start..col_end]` and from the right on `H[row_start..row_end, k..k+nr]`,
/// plus optionally on `Q[0..nq, k..k+nr]`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_householder_tiny(
    n: usize,
    h: &mut [f64],
    q: Option<(&mut [f64], usize, usize)>,
    k: usize,
    nr: usize,
    w1: f64,
    w2: f64,
    tau: f64,
    left_col_start: usize,
    left_col_end: usize,
    right_row_start: usize,
    right_row_end: usize,
) {
    if nr == 3 {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            unsafe {
                hh_left3_f64_avx2(h, n, k, left_col_start, left_col_end, w1, w2, tau);
            }
        } else {
            for j in left_col_start..left_col_end {
                let base = k + j * n;
                let dot = h[base] + w1 * h[base + 1] + w2 * h[base + 2];
                let s = tau * dot;
                h[base] -= s;
                h[base + 1] -= s * w1;
                h[base + 2] -= s * w2;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for j in left_col_start..left_col_end {
            let base = k + j * n;
            let dot = h[base] + w1 * h[base + 1] + w2 * h[base + 2];
            let s = tau * dot;
            h[base] -= s;
            h[base + 1] -= s * w1;
            h[base + 2] -= s * w2;
        }
        if right_row_end > right_row_start {
            let (left_h, rest_h) = h.split_at_mut((k + 1) * n);
            let h0 = &mut left_h[k * n + right_row_start..k * n + right_row_end];
            let (mid_h, right_h) = rest_h.split_at_mut(n);
            let h1 = &mut mid_h[right_row_start..right_row_end];
            let h2 = &mut right_h[right_row_start..right_row_end];
            hh_right3_f64(h0, h1, h2, w1, w2, tau);
        }
        if let Some((q_mat, ld_q, q_col_offset)) = q {
            let kc = k - q_col_offset;
            let (left_q, rest_q) = q_mat.split_at_mut((kc + 1) * ld_q);
            let q0 = &mut left_q[kc * ld_q..(kc + 1) * ld_q];
            let (mid_q, right_q) = rest_q.split_at_mut(ld_q);
            let q1 = &mut mid_q[..ld_q];
            let q2 = &mut right_q[..ld_q];
            hh_right3_f64(q0, q1, q2, w1, w2, tau);
        }
    } else {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            unsafe {
                hh_left2_f64_avx2(h, n, k, left_col_start, left_col_end, w1, tau);
            }
        } else {
            for j in left_col_start..left_col_end {
                let base = k + j * n;
                let dot = h[base] + w1 * h[base + 1];
                let s = tau * dot;
                h[base] -= s;
                h[base + 1] -= s * w1;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for j in left_col_start..left_col_end {
            let base = k + j * n;
            let dot = h[base] + w1 * h[base + 1];
            let s = tau * dot;
            h[base] -= s;
            h[base + 1] -= s * w1;
        }
        if right_row_end > right_row_start {
            let (left_h, rest_h) = h.split_at_mut((k + 1) * n);
            let h0 = &mut left_h[k * n + right_row_start..k * n + right_row_end];
            let h1 = &mut rest_h[right_row_start..right_row_end];
            hh_right2_f64(h0, h1, w1, tau);
        }
        if let Some((q_mat, ld_q, q_col_offset)) = q {
            let kc = k - q_col_offset;
            let (left_q, rest_q) = q_mat.split_at_mut((kc + 1) * ld_q);
            let q0 = &mut left_q[kc * ld_q..(kc + 1) * ld_q];
            let (q1, _) = rest_q.split_at_mut(ld_q);
            hh_right2_f64(q0, q1, w1, tau);
        }
    }
}

/// Compute a 2- or 3-element Householder reflector `(beta, w1, w2, tau)` from `u[0..nr]`.
#[inline]
fn householder_tiny(u: [f64; 3], nr: usize) -> (f64, f64, f64, f64) {
    let tail_sq = if nr == 3 {
        u[1] * u[1] + u[2] * u[2]
    } else {
        u[1] * u[1]
    };
    if tail_sq == 0.0 {
        return (u[0], 0.0, 0.0, 0.0);
    }
    let norm = (u[0] * u[0] + tail_sq).sqrt();
    let beta = if u[0] >= 0.0 { -norm } else { norm };
    let alpha = u[0] - beta;
    let w1 = u[1] / alpha;
    let w2 = if nr == 3 { u[2] / alpha } else { 0.0 };
    let w_norm_sq = 1.0 + w1 * w1 + w2 * w2;
    let tau = if w_norm_sq > 0.0 {
        2.0 / w_norm_sq
    } else {
        -alpha / beta
    };
    (beta, w1, w2, tau)
}

/// Single-bulge double-shift Francis QR (`dlahqr`) on an upper Hessenberg matrix `H` (`n x n`)
/// restricted to active range `ilo_global..ihi_global`. If `want_t` is true, updates the full
/// Schur form rows `0..n` and cols `0..n`; otherwise only updates the active block.
/// Returns `Ok(())` on convergence or the unconverged index `ihi` if iteration budget exhausted.
#[allow(clippy::too_many_arguments)]
fn dlahqr_range(
    n: usize,
    h: &mut [f64],
    mut q: Option<&mut [f64]>,
    ilo_global: usize,
    ihi_global: usize,
    want_t: bool,
    eps_conv: f64,
    max_iters_override: Option<usize>,
) -> usize {
    let eps = eps_conv;
    let smlnum = f64::MIN_POSITIVE * (n as f64) / f64::EPSILON;
    let nh = ihi_global.saturating_sub(ilo_global);
    if nh == 0 {
        return ilo_global;
    }
    let max_total = max_iters_override.unwrap_or(60 * nh.max(10));
    let mut total_iters = 0usize;
    let mut ihi = ihi_global;
    let mut its_at_ihi = 0usize;

    while ihi > ilo_global && total_iters < max_total {
        // 1. Scan backwards for deflation.
        let mut ilo = ihi - 1;
        while ilo > ilo_global {
            let sub = h[ilo + (ilo - 1) * n].abs();
            if sub <= smlnum {
                h[ilo + (ilo - 1) * n] = 0.0;
                break;
            }
            let mut tst = h[(ilo - 1) + (ilo - 1) * n].abs() + h[ilo + ilo * n].abs();
            if tst == 0.0 {
                if ilo >= ilo_global + 2 {
                    tst += h[(ilo - 1) + (ilo - 2) * n].abs();
                }
                if ilo + 1 < ihi {
                    tst += h[(ilo + 1) + ilo * n].abs();
                }
            }
            if sub <= (eps * tst).max(smlnum) {
                h[ilo + (ilo - 1) * n] = 0.0;
                break;
            }
            ilo -= 1;
        }

        let block_len = ihi - ilo;
        if block_len == 1 {
            ihi -= 1;
            its_at_ihi = 0;
            continue;
        }
        let col_end = if want_t { n } else { ihi };
        let row_start = if want_t { 0 } else { ilo };

        if block_len == 2 {
            let i1 = ilo;
            let i2 = ilo + 1;
            let (a, b, c, d, _, _, _, _, cs, sn) = cpu_dlanv2(
                h[i1 + i1 * n],
                h[i1 + i2 * n],
                h[i2 + i1 * n],
                h[i2 + i2 * n],
            );
            apply_givens_sim_range(
                n,
                h,
                q.as_deref_mut(),
                i1,
                i2,
                cs,
                sn,
                i1,
                col_end,
                row_start,
                i2 + 1,
            );
            h[i1 + i1 * n] = a;
            h[i1 + i2 * n] = b;
            h[i2 + i1 * n] = c;
            h[i2 + i2 * n] = d;
            ihi -= 2;
            its_at_ihi = 0;
            continue;
        }

        // 2. Francis double-shift QR step on ilo..ihi.
        its_at_ihi += 1;
        total_iters += 1;

        let m2 = ihi - 2;
        let m1 = ihi - 1;
        let (h11, h12, h21, h22) = if its_at_ihi.is_multiple_of(10) {
            let s = h[m1 + m2 * n].abs() + h[m2 + (m2 - 1) * n].abs();
            let a = 0.75 * s + h[m1 + m1 * n];
            (a, -0.4375 * s, s, a)
        } else {
            (
                h[m2 + m2 * n],
                h[m2 + m1 * n],
                h[m1 + m2 * n],
                h[m1 + m1 * n],
            )
        };

        let t_tr = h11 + h22;
        let t_det = h11 * h22 - h12 * h21;

        let mut m_start = ilo;
        let mut v0 = 1.0f64;
        let mut v1 = 0.0f64;
        let mut v2 = 0.0f64;
        for m in (ilo..=(ihi - 3)).rev() {
            let hmm = h[m + m * n];
            let h_mp1_m = h[(m + 1) + m * n];
            let h_m_mp1 = h[m + (m + 1) * n];
            let h_mp1_mp1 = h[(m + 1) + (m + 1) * n];
            let h_mp2_mp1 = h[(m + 2) + (m + 1) * n];

            let c0 = (hmm * hmm - t_tr * hmm + t_det) + h_m_mp1 * h_mp1_m;
            let c1 = h_mp1_m * (hmm + h_mp1_mp1 - t_tr);
            let c2 = h_mp1_m * h_mp2_mp1;
            let sc = c0.abs() + c1.abs() + c2.abs();
            if sc == 0.0 {
                v0 = 1.0;
                v1 = 0.0;
                v2 = 0.0;
                m_start = m;
                break;
            }
            v0 = c0 / sc;
            v1 = c1 / sc;
            v2 = c2 / sc;
            m_start = m;
            if m > ilo {
                let lhs = h[m + (m - 1) * n].abs() * (v1.abs() + v2.abs());
                let rhs = v0.abs() * (h[(m - 1) + (m - 1) * n].abs() + hmm.abs() + h_mp1_mp1.abs());
                if lhs <= eps * rhs {
                    break;
                }
            }
        }

        for k in m_start..(ihi - 1) {
            let nr = (ihi - k).min(3);
            let u = if k == m_start {
                [v0, v1, if nr == 3 { v2 } else { 0.0 }]
            } else {
                [
                    h[k + (k - 1) * n],
                    h[(k + 1) + (k - 1) * n],
                    if nr == 3 {
                        h[(k + 2) + (k - 1) * n]
                    } else {
                        0.0
                    },
                ]
            };
            let (beta, w1, w2, tau) = householder_tiny(u, nr);
            if tau == 0.0 {
                continue;
            }
            if k > m_start {
                h[k + (k - 1) * n] = beta;
                h[(k + 1) + (k - 1) * n] = 0.0;
                if nr == 3 {
                    h[(k + 2) + (k - 1) * n] = 0.0;
                }
            } else if m_start > ilo {
                h[k + (k - 1) * n] = -h[k + (k - 1) * n];
            }
            let r_lim = (k + nr + 1).min(ihi);
            apply_householder_tiny(
                n,
                h,
                q.as_deref_mut().map(|qm| (qm, n, 0)),
                k,
                nr,
                w1,
                w2,
                tau,
                k,
                col_end,
                row_start,
                r_lim,
            );
        }
    }

    ihi
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hh_apply_left_f64_avx2(
    mat: &mut [f64],
    ld: usize,
    row0: usize,
    col0: usize,
    ncols: usize,
    v: &[f64],
    tau: f64,
) {
    use std::arch::x86_64::*;
    let len = v.len();
    let v_ptr = v.as_ptr();
    let m_ptr = mat.as_mut_ptr();
    unsafe {
        for j in col0..ncols {
            let col_ptr = m_ptr.add(row0 + j * ld);
            let mut acc = _mm256_setzero_pd();
            let mut r = 0usize;
            while r + 4 <= len {
                acc = _mm256_fmadd_pd(
                    _mm256_loadu_pd(v_ptr.add(r)),
                    _mm256_loadu_pd(col_ptr.add(r)),
                    acc,
                );
                r += 4;
            }
            let hi = _mm256_extractf128_pd(acc, 1);
            let lo = _mm256_castpd256_pd128(acc);
            let sum2 = _mm_add_pd(lo, hi);
            let mut dot = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
            while r < len {
                dot = (*v_ptr.add(r)).mul_add(*col_ptr.add(r), dot);
                r += 1;
            }
            let sc = tau * dot;
            let vsc = _mm256_set1_pd(sc);
            let mut r = 0usize;
            while r + 4 <= len {
                let c = _mm256_loadu_pd(col_ptr.add(r));
                let vv = _mm256_loadu_pd(v_ptr.add(r));
                _mm256_storeu_pd(col_ptr.add(r), _mm256_fnmadd_pd(vsc, vv, c));
                r += 4;
            }
            while r < len {
                *col_ptr.add(r) = (-sc).mul_add(*v_ptr.add(r), *col_ptr.add(r));
                r += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hh_apply_right_f64_avx2(
    mat: &mut [f64],
    ld: usize,
    nrows: usize,
    col0: usize,
    v: &[f64],
    tau: f64,
    work: &mut [f64],
) {
    use std::arch::x86_64::*;
    let len = v.len();
    let m_ptr = mat.as_mut_ptr();
    let w_ptr = work.as_mut_ptr();
    work[..nrows].fill(0.0);
    unsafe {
        // Column-major `work[0..nrows] = mat[0..nrows, col0..col0+len] * v[0..len]`.
        for r in 0..len {
            let vr = *v.get_unchecked(r);
            let vvr = _mm256_set1_pd(vr);
            let col_ptr = m_ptr.add((col0 + r) * ld);
            let mut i = 0usize;
            while i + 8 <= nrows {
                let w0 = _mm256_loadu_pd(w_ptr.add(i));
                let w1 = _mm256_loadu_pd(w_ptr.add(i + 4));
                let a0 = _mm256_loadu_pd(col_ptr.add(i));
                let a1 = _mm256_loadu_pd(col_ptr.add(i + 4));
                _mm256_storeu_pd(w_ptr.add(i), _mm256_fmadd_pd(a0, vvr, w0));
                _mm256_storeu_pd(w_ptr.add(i + 4), _mm256_fmadd_pd(a1, vvr, w1));
                i += 8;
            }
            while i + 4 <= nrows {
                let w0 = _mm256_loadu_pd(w_ptr.add(i));
                let a0 = _mm256_loadu_pd(col_ptr.add(i));
                _mm256_storeu_pd(w_ptr.add(i), _mm256_fmadd_pd(a0, vvr, w0));
                i += 4;
            }
            while i < nrows {
                *w_ptr.add(i) = (*col_ptr.add(i)).mul_add(vr, *w_ptr.add(i));
                i += 1;
            }
        }
        // Rank-1 update `mat[0..nrows, col0+r] -= (tau * v[r]) * work[0..nrows]`.
        for r in 0..len {
            let sc = tau * *v.get_unchecked(r);
            let vsc = _mm256_set1_pd(sc);
            let col_ptr = m_ptr.add((col0 + r) * ld);
            let mut i = 0usize;
            while i + 8 <= nrows {
                let a0 = _mm256_loadu_pd(col_ptr.add(i));
                let a1 = _mm256_loadu_pd(col_ptr.add(i + 4));
                let w0 = _mm256_loadu_pd(w_ptr.add(i));
                let w1 = _mm256_loadu_pd(w_ptr.add(i + 4));
                _mm256_storeu_pd(col_ptr.add(i), _mm256_fnmadd_pd(vsc, w0, a0));
                _mm256_storeu_pd(col_ptr.add(i + 4), _mm256_fnmadd_pd(vsc, w1, a1));
                i += 8;
            }
            while i + 4 <= nrows {
                let a0 = _mm256_loadu_pd(col_ptr.add(i));
                let w0 = _mm256_loadu_pd(w_ptr.add(i));
                _mm256_storeu_pd(col_ptr.add(i), _mm256_fnmadd_pd(vsc, w0, a0));
                i += 4;
            }
            while i < nrows {
                *col_ptr.add(i) = (-sc).mul_add(*w_ptr.add(i), *col_ptr.add(i));
                i += 1;
            }
        }
    }
}

#[inline]
fn hh_apply_left_f64(
    mat: &mut [f64],
    ld: usize,
    row0: usize,
    col0: usize,
    ncols: usize,
    v: &[f64],
    tau: f64,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { hh_apply_left_f64_avx2(mat, ld, row0, col0, ncols, v, tau) };
        return;
    }
    let len = v.len();
    for j in col0..ncols {
        let mut dot = 0.0f64;
        for r in 0..len {
            dot += v[r] * mat[(row0 + r) + j * ld];
        }
        let sc = tau * dot;
        for r in 0..len {
            mat[(row0 + r) + j * ld] -= sc * v[r];
        }
    }
}

#[inline]
fn hh_apply_right_f64(
    mat: &mut [f64],
    ld: usize,
    nrows: usize,
    col0: usize,
    v: &[f64],
    tau: f64,
    work: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe { hh_apply_right_f64_avx2(mat, ld, nrows, col0, v, tau, work) };
        return;
    }
    let len = v.len();
    work[..nrows].fill(0.0);
    for (r, &vr) in v.iter().enumerate().take(len) {
        let col = &mat[(col0 + r) * ld..(col0 + r) * ld + nrows];
        for i in 0..nrows {
            work[i] += col[i] * vr;
        }
    }
    for (r, &vr) in v.iter().enumerate().take(len) {
        let sc = tau * vr;
        let col = &mut mat[(col0 + r) * ld..(col0 + r) * ld + nrows];
        for i in 0..nrows {
            col[i] -= sc * work[i];
        }
    }
}

/// (zeroing `spike[1..m]` first, then reducing `s` to upper Hessenberg), accumulating the
/// orthogonal updates from the right into `u[:, 0..m]` (`u` is `nw x nw`).
fn re_hessenbergize_with_spike(
    m: usize,
    s: &mut [f64],
    lds: usize,
    spike: &mut [f64],
    u: &mut [f64],
    ldu: usize,
) {
    if m <= 1 {
        return;
    }
    let max_dim = lds.max(ldu);
    let mut v_stack = [0.0f64; 128];
    let mut w_stack = [0.0f64; 128];
    let mut v_heap: Vec<f64> = Vec::new();
    let mut w_heap: Vec<f64> = Vec::new();
    let v_buf: &mut [f64] = if m <= 128 {
        &mut v_stack[..m]
    } else {
        v_heap.resize(m, 0.0);
        &mut v_heap[..m]
    };
    let work: &mut [f64] = if max_dim <= 128 {
        &mut w_stack[..max_dim]
    } else {
        w_heap.resize(max_dim, 0.0);
        &mut w_heap[..max_dim]
    };

    // Step 1: Zero spike[1..m] with a single Householder reflection on indices 0..m.
    {
        let mut tail_sq = 0.0f64;
        for &val in spike.iter().take(m).skip(1) {
            tail_sq += val * val;
        }
        if tail_sq > 0.0 {
            let head = spike[0];
            let norm = (head * head + tail_sq).sqrt();
            let beta = if head >= 0.0 { -norm } else { norm };
            let alpha = head - beta;
            v_buf[0] = 1.0;
            let mut v_sq = 1.0f64;
            for i in 1..m {
                let vi = spike[i] / alpha;
                v_buf[i] = vi;
                v_sq += vi * vi;
            }
            let tau = 2.0 / v_sq;
            spike[0] = beta;
            for si in spike.iter_mut().take(m).skip(1) {
                *si = 0.0;
            }
            let v = &v_buf[..m];
            hh_apply_left_f64(s, lds, 0, 0, lds, v, tau);
            hh_apply_right_f64(s, lds, m, 0, v, tau, work);
            hh_apply_right_f64(u, ldu, ldu, 0, v, tau, work);
        }
    }

    // Step 2: Reduce S[0..m, 0..m] to upper Hessenberg form (does not disturb spike[0]!).
    for k in 0..m.saturating_sub(2) {
        let len = m - k - 1;
        let mut tail_sq = 0.0f64;
        for r in (k + 2)..m {
            let x = s[r + k * lds];
            tail_sq += x * x;
        }
        if tail_sq == 0.0 {
            continue;
        }
        let head = s[(k + 1) + k * lds];
        let norm = (head * head + tail_sq).sqrt();
        let beta = if head >= 0.0 { -norm } else { norm };
        let alpha = head - beta;
        v_buf[0] = 1.0;
        let mut v_sq = 1.0f64;
        for r in 1..len {
            let vr = s[(k + 1 + r) + k * lds] / alpha;
            v_buf[r] = vr;
            v_sq += vr * vr;
        }
        let tau = 2.0 / v_sq;
        s[(k + 1) + k * lds] = beta;
        for r in (k + 2)..m {
            s[r + k * lds] = 0.0;
        }
        let v = &v_buf[..len];
        hh_apply_left_f64(s, lds, k + 1, k + 1, lds, v, tau);
        hh_apply_right_f64(s, lds, m, k + 1, v, tau, work);
        hh_apply_right_f64(u, ldu, ldu, k + 1, v, tau, work);
    }
}

/// Aggressive Early Deflation (`dlaqr3`) on the trailing `nw x nw` window of `H[ilo..ihi, ilo..ihi]`.
///
/// Returns `(nd, shifts_re, shifts_im)` where `nd` is the number of deflated eigenvalues at the
/// bottom of `ilo..ihi` (so `ihi` can immediately shrink by `nd`) and `(shifts_re, shifts_im)`
/// are the undeflated window eigenvalues ready to drive a multi-shift QR sweep.
#[allow(clippy::too_many_arguments)]
fn aggressive_early_deflation(
    n: usize,
    h: &mut [f64],
    q: Option<&mut [f64]>,
    ilo: usize,
    ihi: usize,
    nw_req: usize,
    want_t: bool,
    eps_conv: f64,
) -> (usize, Vec<f64>, Vec<f64>) {
    let nh = ihi - ilo;
    let nw = nw_req.min(nh);
    if nw < 2 {
        return (0, Vec::new(), Vec::new());
    }
    let kw = ihi - nw;
    let sub_val = if kw > ilo { h[kw + (kw - 1) * n] } else { 0.0 };

    // Copy trailing nw x nw Hessenberg window into sw and compute its real Schur form.
    let mut sw = vec![0.0f64; nw * nw];
    for c in 0..nw {
        for r in 0..nw {
            sw[r + c * nw] = h[(kw + r) + (kw + c) * n];
        }
    }
    // Zero below first subdiagonal of sw for safety.
    for c in 0..nw {
        for r in (c + 2)..nw {
            sw[r + c * nw] = 0.0;
        }
    }
    let mut uw = vec![0.0f64; nw * nw];
    for i in 0..nw {
        uw[i + i * nw] = 1.0;
    }

    let unconverged = dlahqr_range(nw, &mut sw, Some(&mut uw), 0, nw, true, eps_conv, None);
    if unconverged > 0 {
        // Rare non-convergence inside tiny window: skip AED and let caller run fallback shifts.
        return (0, Vec::new(), Vec::new());
    }

    // Spike vector: s[j] = sub_val * uw[0, j].
    let eps = eps_conv;
    let smlnum = f64::MIN_POSITIVE * (n as f64) / f64::EPSILON;

    // Inspect trailing blocks of sw from bottom to top. Deflatable blocks stay at the bottom;
    // non-deflatable blocks are swapped to the top-left via `cpu_reorder_real_schur`.
    let mut ifst = nw; // boundary: blocks in ifst..nw are deflated, 0..ifst still unchecked/undeflated
    let mut ilst_undef = 0usize; // undeflated blocks already moved to 0..ilst_undef

    // Track which blocks in `sw` are 2x2 vs 1x1 dynamically as we inspect backwards.
    while ifst > ilst_undef {
        let is_2x2 = ifst >= ilst_undef + 2 && sw[(ifst - 1) + (ifst - 2) * nw] != 0.0;
        let b_size = if is_2x2 { 2 } else { 1 };
        let b_start = ifst - b_size;

        let spike_mag = if is_2x2 {
            (sub_val * uw[b_start * nw])
                .abs()
                .max((sub_val * uw[(b_start + 1) * nw]).abs())
        } else {
            (sub_val * uw[b_start * nw]).abs()
        };

        let mut diag_scale = if is_2x2 {
            sw[b_start + b_start * nw].abs()
                + sw[b_start + (b_start + 1) * nw].abs()
                + sw[(b_start + 1) + b_start * nw].abs()
                + sw[(b_start + 1) + (b_start + 1) * nw].abs()
        } else {
            sw[b_start + b_start * nw].abs()
        };
        if diag_scale == 0.0 {
            diag_scale = 1.0;
        }

        if kw == ilo || spike_mag <= (eps * diag_scale).max(smlnum) {
            // Deflatable!
            ifst -= b_size;
        } else {
            // Not deflatable: move this block from `b_start` to `ilst_undef`!
            if b_start > ilst_undef {
                let moved =
                    cpu_move_schur_block_up(nw, &mut sw, &mut uw, b_start, b_size, ilst_undef);
                if moved >= ilst_undef + b_size {
                    ilst_undef = moved;
                } else {
                    // Swap failed (ill-conditioned Sylvester): conservatively keep it undeflated at top.
                    break;
                }
            } else {
                ilst_undef += b_size;
            }
        }
    }

    let ns_undef = ifst;
    let nd = nw - ns_undef;

    // Extract shifts from the undeflated top-left part `0..ns_undef` of `sw`.
    let (all_re, all_im) = extract_schur_eigenvalues(nw, &sw);
    let shifts_re = all_re[..ns_undef].to_vec();
    let shifts_im = all_im[..ns_undef].to_vec();

    // Only write back & apply orthogonal update to H and Q if we actually deflated >= 1 eigenvalue
    // (or if nw == nh so the entire active block is already in Schur form!).
    if nd > 0 {
        let mut spike = vec![0.0f64; nw];
        for (j, sp) in spike.iter_mut().enumerate().take(ns_undef) {
            *sp = sub_val * uw[j * nw];
        }
        if ns_undef > 1 && kw > ilo {
            re_hessenbergize_with_spike(ns_undef, &mut sw, nw, &mut spike, &mut uw, nw);
        }
        // Write sw back to H[kw..ihi, kw..ihi] and spike to H[kw..ihi, kw-1].
        for c in 0..nw {
            for r in 0..nw {
                h[(kw + r) + (kw + c) * n] = sw[r + c * nw];
            }
        }
        if kw > ilo {
            h[kw + (kw - 1) * n] = if ns_undef > 0 { spike[0] } else { 0.0 };
            for r in (kw + 1)..ihi {
                h[r + (kw - 1) * n] = 0.0;
            }
        }
        // Apply orthogonal similarity update via L1-tiled Level-3 microkernels.
        let row_top = if want_t { 0 } else { ilo };
        apply_right_orth_update(h, n, row_top, kw, kw, &uw, nw);
        if want_t {
            apply_left_orth_t_update(h, n, kw, ihi, n, &uw, nw);
        }
        if let Some(q_mat) = q {
            apply_right_orth_update(q_mat, n, 0, n, kw, &uw, nw);
        }
    }

    (nd, shifts_re, shifts_im)
}

/// Tightly-packed multi-bulge Francis QR sweep (`dlaqr5`) on `H[ilo..ihi, ilo..ihi]`.
///
/// Chases `nbm = shifts_re.len() / 2` paired double-shift $3{\times}3$ bulges in diagonal
/// windows of size `kwin = 8 * nbm` (half bulge train, half travel — analytical optimum for
/// GEMM FLOPs per chased shift), accumulating all tiny $3{\times}3$ Householder reflections
/// into `U_loc` and applying `U_loc` via L1-tiled contiguous AXPY updates.
#[allow(clippy::too_many_arguments)]
fn multishift_qr_sweep(
    n: usize,
    h: &mut [f64],
    mut q: Option<&mut [f64]>,
    ilo: usize,
    ihi: usize,
    shifts_re: &[f64],
    shifts_im: &[f64],
    want_t: bool,
    eps_conv: f64,
) {
    let nh = ihi - ilo;
    if nh < 9 {
        dlahqr_range(n, h, q, ilo, ihi, want_t, eps_conv, Some(2));
        return;
    }
    let nbm = (shifts_re.len() / 2).clamp(1, MAX_NBM);

    // 4-row spacing keeps consecutive bulges strictly non-overlapping; setting `kwin = 8 * nbm`
    // gives `travel = 4 * nbm` (exact analytical optimum minimizing GEMM FLOPs per shift).
    let kwin = (8 * nbm).clamp(24, 256).min(nh);
    let step = (kwin / 2).max(4 * nbm).min(kwin).max(8);

    // Precompute (trace, det) for each of the nbm shift pairs.
    let mut tr = [0.0f64; MAX_NBM];
    let mut det = [0.0f64; MAX_NBM];
    for m in 0..nbm {
        let r0 = shifts_re[2 * m];
        let i0 = shifts_im[2 * m];
        let r1 = shifts_re[2 * m + 1];
        let i1 = shifts_im[2 * m + 1];
        tr[m] = r0 + r1;
        det[m] = r0 * r1 - i0 * i1;
    }

    // For each bulge `m`, `b_pos[m]` is `None` before introduction, `Some(k)` while active at
    // row `k` (`ilo <= k < ihi - 1`), and `Some(ihi)` once chased off the bottom.
    let mut b_pos: [Option<usize>; MAX_NBM] = [None; MAX_NBM];

    // Walk diagonal windows from `ilo` down to `ihi` until all bulges have exited.
    let mut w_top = ilo;
    let mut u_loc = vec![0.0f64; kwin * kwin];
    let row_top = if want_t { 0 } else { ilo };
    let col_end = if want_t { n } else { ihi };

    loop {
        // Check if all bulges have exited.
        if b_pos[..nbm].iter().all(|&p| p == Some(ihi)) {
            break;
        }
        let w_bot = (w_top + kwin).min(ihi);
        let w = w_bot - w_top;
        // Initialize U_loc = I_w.
        u_loc[..w * w].fill(0.0);
        for i in 0..w {
            u_loc[i + i * w] = 1.0;
        }

        // Advance bulges strictly inside `[w_top, w_bot)`!
        loop {
            let mut moved_any = false;

            // Advance active bulges from front (m = 0, farthest down) to back (m = nbm - 1).
            for m in 0..nbm {
                if let Some(k) = b_pos[m] {
                    if k >= ihi - 1 {
                        b_pos[m] = Some(ihi);
                        continue;
                    }
                    let nr = (ihi - k).min(3);
                    let left_ok = if w_top > ilo { k > w_top } else { k >= w_top };
                    let right_ok = if w_bot < ihi {
                        k + nr < w_bot
                    } else {
                        k + nr <= w_bot
                    };
                    if !left_ok || !right_ok {
                        continue;
                    }
                    if m > 0
                        && let Some(prev_k) = b_pos[m - 1]
                        && prev_k < ihi
                        && prev_k < k + 4
                    {
                        continue;
                    }

                    let u = [
                        h[k + (k - 1) * n],
                        h[(k + 1) + (k - 1) * n],
                        if nr == 3 {
                            h[(k + 2) + (k - 1) * n]
                        } else {
                            0.0
                        },
                    ];
                    let (beta, w1, w2, tau) = householder_tiny(u, nr);
                    if tau != 0.0 {
                        h[k + (k - 1) * n] = beta;
                        h[(k + 1) + (k - 1) * n] = 0.0;
                        if nr == 3 {
                            h[(k + 2) + (k - 1) * n] = 0.0;
                        }
                        let r_lim = (k + nr + 1).min(w_bot);
                        apply_householder_tiny(
                            n,
                            h,
                            Some((&mut u_loc[..w * w], w, w_top)),
                            k,
                            nr,
                            w1,
                            w2,
                            tau,
                            k,
                            w_bot,
                            w_top,
                            r_lim,
                        );
                    }
                    b_pos[m] = if k + 1 >= ihi - 1 {
                        Some(ihi)
                    } else {
                        Some(k + 1)
                    };
                    moved_any = true;
                }
            }

            // Introduce next unintroduced bulge at `ilo` if `w_top == ilo` and `ilo..ilo+4` is clear.
            if w_top == ilo
                && w >= 4
                && let Some(m_next) = b_pos[..nbm].iter().position(|p| p.is_none())
            {
                let space_clear = if m_next == 0 {
                    true
                } else {
                    match b_pos[m_next - 1] {
                        Some(prev_k) => prev_k >= ilo + 4,
                        None => false,
                    }
                };
                if space_clear {
                    let h00 = h[ilo + ilo * n];
                    let h10 = h[(ilo + 1) + ilo * n];
                    let h01 = h[ilo + (ilo + 1) * n];
                    let h11 = h[(ilo + 1) + (ilo + 1) * n];
                    let h21 = h[(ilo + 2) + (ilo + 1) * n];
                    let c0 = (h00 * h00 - tr[m_next] * h00 + det[m_next]) + h01 * h10;
                    let c1 = h10 * (h00 + h11 - tr[m_next]);
                    let c2 = h10 * h21;
                    let sc = c0.abs() + c1.abs() + c2.abs();
                    let u_init = if sc > 0.0 {
                        [c0 / sc, c1 / sc, c2 / sc]
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    let (_, w1, w2, tau) = householder_tiny(u_init, 3);
                    if tau != 0.0 {
                        let r_lim = (ilo + 4).min(w_bot);
                        apply_householder_tiny(
                            n,
                            h,
                            Some((&mut u_loc[..w * w], w, w_top)),
                            ilo,
                            3,
                            w1,
                            w2,
                            tau,
                            ilo,
                            w_bot,
                            w_top,
                            r_lim,
                        );
                    }
                    b_pos[m_next] = Some(ilo + 1);
                    moved_any = true;
                }
            }

            if !moved_any {
                break;
            }
        }

        // Apply accumulated orthogonal `U_loc` to off-diagonal panels of `H` and `Q` via Level-3 microkernels.
        apply_left_orth_t_update(h, n, w_top, w_bot, col_end, &u_loc[..w * w], w);
        apply_right_orth_update(h, n, row_top, w_top, w_top, &u_loc[..w * w], w);
        if let Some(q_mat) = q.as_deref_mut() {
            apply_right_orth_update(q_mat, n, 0, n, w_top, &u_loc[..w * w], w);
        }

        // Advance window so the trailing active bulge `k_min` has column `k_min - 1 >= next_top`.
        let min_active = b_pos[..nbm]
            .iter()
            .filter_map(|&p| p)
            .filter(|&k| k < ihi)
            .min();
        match min_active {
            Some(k_min) => {
                let next_top = k_min.saturating_sub(1).max(ilo).min(w_top + step);
                if next_top <= w_top {
                    if w_bot == ihi {
                        break;
                    }
                    w_top = (w_top + 1).min(ihi.saturating_sub(3));
                } else {
                    w_top = next_top;
                }
            }
            None => {
                if b_pos[..nbm].iter().all(|&p| p == Some(ihi)) {
                    break;
                }
                w_top = ilo;
            }
        }
    }
}

/// Top-level multi-shift Francis QR driver (`dlaqr0`) reducing an upper Hessenberg matrix `H`
/// (`n x n`) to real Schur form `T` on active range `ilo_root..ihi_root`, accumulating orthogonal
/// similarity updates into `Q` if provided.
fn cpu_multishift_schur(
    n: usize,
    h: &mut [f64],
    mut q: Option<&mut [f64]>,
    ilo_root: usize,
    ihi_root: usize,
    want_t: bool,
    eps_conv: f64,
) -> Result<()> {
    let eps = eps_conv;
    let smlnum = f64::MIN_POSITIVE * (n as f64) / f64::EPSILON;
    let mut ihi = ihi_root;
    let mut no_deflate_sweeps = 0usize;
    let max_outer = 40 * (ihi_root - ilo_root).max(10);

    for _outer in 0..max_outer {
        if ihi <= ilo_root {
            break;
        }

        // Scan backwards for exact/negligible subdiagonals to split into active block `ilo..ihi`.
        let mut ilo = ihi - 1;
        while ilo > ilo_root {
            let sub = h[ilo + (ilo - 1) * n].abs();
            if sub <= smlnum {
                h[ilo + (ilo - 1) * n] = 0.0;
                break;
            }
            let mut tst = h[(ilo - 1) + (ilo - 1) * n].abs() + h[ilo + ilo * n].abs();
            if tst == 0.0 {
                if ilo >= ilo_root + 2 {
                    tst += h[(ilo - 1) + (ilo - 2) * n].abs();
                }
                if ilo + 1 < ihi {
                    tst += h[(ilo + 1) + ilo * n].abs();
                }
            }
            if sub <= (eps * tst).max(smlnum) {
                h[ilo + (ilo - 1) * n] = 0.0;
                break;
            }
            ilo -= 1;
        }

        let nh = ihi - ilo;
        if nh == 1 {
            ihi -= 1;
            no_deflate_sweeps = 0;
            continue;
        }
        if nh == 2 {
            let i1 = ilo;
            let i2 = ilo + 1;
            let (a, b, c, d, _, _, _, _, cs, sn) = cpu_dlanv2(
                h[i1 + i1 * n],
                h[i1 + i2 * n],
                h[i2 + i1 * n],
                h[i2 + i2 * n],
            );
            let col_end = if want_t { n } else { ihi };
            let row_start = if want_t { 0 } else { ilo };
            apply_givens_sim_range(
                n,
                h,
                q.as_deref_mut(),
                i1,
                i2,
                cs,
                sn,
                i1,
                col_end,
                row_start,
                i2 + 1,
            );
            h[i1 + i1 * n] = a;
            h[i1 + i2 * n] = b;
            h[i2 + i1 * n] = c;
            h[i2 + i2 * n] = d;
            ihi -= 2;
            no_deflate_sweeps = 0;
            continue;
        }

        if nh <= MULTISHIFT_MIN_NH {
            let rem = dlahqr_range(n, h, q.as_deref_mut(), ilo, ihi, want_t, eps_conv, None);
            if rem > ilo {
                return Err(LibreSparseError::NonConvergence {
                    iterations: max_outer,
                    residual_norm: h[rem.saturating_sub(1) + rem.saturating_sub(2) * n].abs(),
                });
            }
            ihi = ilo;
            no_deflate_sweeps = 0;
            continue;
        }

        let (nw, max_ns) = choose_schur_params(nh);
        let (nd, mut sr, mut si) =
            aggressive_early_deflation(n, h, q.as_deref_mut(), ilo, ihi, nw, want_t, eps_conv);

        if nd > 0 {
            ihi -= nd;
            no_deflate_sweeps = 0;
            // LAPACK nibble rule: only re-enter AED immediately if a substantial fraction of the
            // window deflated (or the active block shrank below the multi-shift threshold).
            let nibble = (nw / 6).max(4);
            if nd >= nibble || ihi <= ilo + MULTISHIFT_MIN_NH {
                continue;
            }
        } else {
            no_deflate_sweeps += 1;
            if no_deflate_sweeps.is_multiple_of(6) {
                // Exceptional single-bulge sweeps break any stubborn shift cycle.
                let prev_ihi = ihi;
                let rem =
                    dlahqr_range(n, h, q.as_deref_mut(), ilo, ihi, want_t, eps_conv, Some(12));
                if rem < prev_ihi {
                    ihi = rem;
                    no_deflate_sweeps = 0;
                }
                continue;
            }
        }

        // Choose up to `max_ns` shifts (preserving conjugate pairs).
        let mut ns = sr.len().min(max_ns);
        if ns > 0 && si[ns - 1] > 0.0 {
            ns -= 1;
        }
        ns &= !1;
        if ns < 2 {
            let m2 = ihi - 2;
            let m1 = ihi - 1;
            let (_, _, _, _, wr1, wi1, wr2, wi2, _, _) = cpu_dlanv2(
                h[m2 + m2 * n],
                h[m2 + m1 * n],
                h[m1 + m2 * n],
                h[m1 + m1 * n],
            );
            sr = vec![wr1, wr2];
            si = vec![wi1, wi2];
            ns = 2;
        }
        multishift_qr_sweep(
            n,
            h,
            q.as_deref_mut(),
            ilo,
            ihi,
            &sr[..ns],
            &si[..ns],
            want_t,
            eps_conv,
        );
    }

    if ihi > ilo_root {
        return Err(LibreSparseError::NonConvergence {
            iterations: max_outer,
            residual_norm: h[(ihi - 1) + (ihi - 2) * n].abs(),
        });
    }

    // Zero strict lower triangle below quasi-diagonal blocks for clean Schur output.
    for c in 0..n {
        let start_r = if c + 1 < n && h[(c + 1) + c * n] != 0.0 {
            c + 2
        } else {
            c + 1
        };
        for r in start_r..n {
            h[r + c * n] = 0.0;
        }
    }

    Ok(())
}

/// Choose LAPACK `iparmq`-style `(nw, max_ns)` AED window size and shift count for active block `nh`.
#[inline]
fn choose_schur_params(nh: usize) -> (usize, usize) {
    if nh >= 1536 {
        (72, 48)
    } else if nh >= 1024 {
        (64, 32)
    } else if nh >= 512 {
        (48, 32)
    } else if nh >= 256 {
        (36, 24)
    } else {
        ((nh / 4).clamp(20, 32), 16)
    }
}

// ============================================================================
// GPU-Resident Multi-Shift Francis QR + AED (`n >= GPU_SCHUR_MIN_N`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn gpu_copy_submatrix_pad<F: Float + CubeElement>(
    client: &Client,
    src: &DeviceVec<F>,
    src_off: usize,
    ld_src: usize,
    dst: &mut DeviceVec<F>,
    dst_off: usize,
    ld_dst: usize,
    nrows: usize,
    ncols: usize,
    nrows_pad: usize,
    ncols_pad: usize,
) {
    if nrows_pad == 0 || ncols_pad == 0 {
        return;
    }
    let gx = nrows_pad.div_ceil(16) as u32;
    let gy = ncols_pad.div_ceil(16) as u32;
    unsafe {
        copy_submatrix_pad_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_2d(16, 16),
            src.as_array_arg(),
            dst.as_array_arg(),
            src_off as u32,
            ld_src as u32,
            dst_off as u32,
            ld_dst as u32,
            nrows as u32,
            ncols as u32,
            nrows_pad as u32,
            ncols_pad as u32,
        );
    }
}

fn gpu_zero_below_subdiag<F: Float + CubeElement>(
    client: &Client,
    h: &mut DeviceVec<F>,
    n: usize,
    ldh: usize,
) {
    if n < 3 {
        return;
    }
    let g = n.div_ceil(16) as u32;
    unsafe {
        zero_below_subdiag_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(g, g, 1),
            CubeDim::new_2d(16, 16),
            h.as_array_arg(),
            n as u32,
            ldh as u32,
        );
    }
}

/// Extract tridiagonal vectors `(diag, sub, sup)` of length `n` from GPU `H`.
fn gpu_extract_tridiag<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    h: &DeviceVec<F>,
    tridiag_dev: &mut DeviceVec<F>,
    n: usize,
    ldh: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        extract_tridiag_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            h.as_array_arg(),
            tridiag_dev.as_array_arg(),
            n as u32,
            ldh as u32,
        );
    }
    let raw = tridiag_dev.to_vec(client)?;
    let mut diag = Vec::with_capacity(n);
    let mut sub = Vec::with_capacity(n);
    let mut sup = Vec::with_capacity(n);
    for i in 0..n {
        diag.push(num_traits::ToPrimitive::to_f64(&raw[i]).unwrap_or(0.0));
        sub.push(num_traits::ToPrimitive::to_f64(&raw[n + i]).unwrap_or(0.0));
        sup.push(num_traits::ToPrimitive::to_f64(&raw[2 * n + i]).unwrap_or(0.0));
    }
    Ok((diag, sub, sup))
}

/// Extract eigenvalues directly from GPU Schur matrix `H` via `3 * n` tridiagonal readback.
fn gpu_extract_schur_eigenvalues<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    h: &DeviceVec<F>,
    n: usize,
    ldh: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut tridiag_dev = DeviceVec::<F>::uninit(client, (3 * n).max(1));
    let (diag, sub, sup) = gpu_extract_tridiag(client, h, &mut tridiag_dev, n, ldh)?;
    let mut re = Vec::with_capacity(n);
    let mut im = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && sub[i + 1] != 0.0 {
            let (_, _, _, _, wr1, wi1, wr2, wi2, _, _) =
                cpu_dlanv2(diag[i], sup[i + 1], sub[i + 1], diag[i + 1]);
            re.push(wr1);
            im.push(wi1);
            re.push(wr2);
            im.push(wi2);
            i += 2;
        } else {
            re.push(diag[i]);
            im.push(0.0);
            i += 1;
        }
    }
    Ok((re, im))
}

/// Extract a small `nrows x ncols` submatrix `h_dev[row0..row0+nrows, col0..col0+ncols]` to host `f64`.
#[allow(clippy::too_many_arguments)]
fn gpu_extract_submatrix_f64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    h_dev: &DeviceVec<F>,
    ldh: usize,
    row0: usize,
    col0: usize,
    nrows: usize,
    ncols: usize,
) -> Result<Vec<f64>> {
    let mut tmp = DeviceVec::<F>::uninit(client, (nrows * ncols).max(1));
    gpu_copy_submatrix_pad(
        client,
        h_dev,
        row0 + col0 * ldh,
        ldh,
        &mut tmp,
        0,
        nrows,
        nrows,
        ncols,
        nrows,
        ncols,
    );
    let host_f = tmp.to_vec(client)?;
    Ok(host_f
        .into_iter()
        .map(|v| num_traits::ToPrimitive::to_f64(&v).unwrap_or(0.0))
        .collect())
}

/// Upload a small `nrows x ncols` host `f64` submatrix into `h_dev[row0..row0+nrows, col0..col0+ncols]`.
#[allow(clippy::too_many_arguments)]
fn gpu_insert_submatrix_f64<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    h_dev: &mut DeviceVec<F>,
    ldh: usize,
    row0: usize,
    col0: usize,
    nrows: usize,
    ncols: usize,
    data: &[f64],
) {
    let host_f: Vec<F> = data.iter().map(|&v| f64_to_scalar::<F>(v)).collect();
    let tmp = DeviceVec::<F>::from_slice(client, &host_f);
    gpu_copy_submatrix_pad(
        client,
        &tmp,
        0,
        nrows,
        h_dev,
        row0 + col0 * ldh,
        ldh,
        nrows,
        ncols,
        nrows,
        ncols,
    );
}

/// Extract a small `nrows x ncols` submatrix directly in native element type `F` with custom
/// host leading dimension `ld_host >= nrows` (e.g. odd-padded to eliminate L1 cache aliasing).
#[allow(clippy::too_many_arguments)]
fn gpu_extract_submatrix_native<F: Float + CubeElement>(
    client: &Client,
    h_dev: &DeviceVec<F>,
    ldh: usize,
    row0: usize,
    col0: usize,
    nrows: usize,
    ncols: usize,
    ld_host: usize,
) -> Result<Vec<F>> {
    let mut tmp = DeviceVec::<F>::uninit(client, (ld_host * ncols).max(1));
    gpu_copy_submatrix_pad(
        client,
        h_dev,
        row0 + col0 * ldh,
        ldh,
        &mut tmp,
        0,
        ld_host,
        nrows,
        ncols,
        ld_host,
        ncols,
    );
    tmp.to_vec(client)
}

/// Upload a small `nrows x ncols` host `F` submatrix (stored with leading dimension `ld_host`)
/// into `h_dev[row0..row0+nrows, col0..col0+ncols]`.
#[allow(clippy::too_many_arguments)]
fn gpu_insert_submatrix_native<F: Float + CubeElement>(
    client: &Client,
    h_dev: &mut DeviceVec<F>,
    ldh: usize,
    row0: usize,
    col0: usize,
    nrows: usize,
    ncols: usize,
    ld_host: usize,
    data: &[F],
) {
    let tmp = DeviceVec::<F>::from_slice(client, &data[..ld_host * ncols]);
    gpu_copy_submatrix_pad(
        client,
        &tmp,
        0,
        ld_host,
        h_dev,
        row0 + col0 * ldh,
        ldh,
        nrows,
        ncols,
        nrows,
        ncols,
    );
}

/// Apply orthogonal similarity updates for diagonal window `[w_top, w_bot)` (`w = w_bot - w_top`)
/// directly on GPU via 4-aligned BLAS-3 `gemm_submatrix` using a pre-padded device buffer `u_dev`
/// (`w4 × w4` where `w4 = (w + 3) & !3`):
/// 1. `H[w_top..w_bot, w_bot..col_end] <- U^T * H[w_top..w_bot, w_bot..col_end]`
/// 2. `H[row_top..w_top, w_top..w_bot] <- H[row_top..w_top, w_top..w_bot] * U`
/// 3. `Q[0..n, w_top..w_bot] <- Q[0..n, w_top..w_bot] * U` (when `q_dev` is `Some`).
#[allow(clippy::too_many_arguments)]
fn gpu_apply_orth_updates<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    ldh: usize,
    h_dev: &mut DeviceVec<F>,
    q_dev: Option<&mut DeviceVec<F>>,
    src_dev: &mut DeviceVec<F>,
    work_dev: &mut DeviceVec<F>,
    w_top: usize,
    w_bot: usize,
    row_top: usize,
    col_end: usize,
    u_host: &[f64],
) {
    let w = w_bot.saturating_sub(w_top);
    if w == 0 {
        return;
    }
    let ncols = col_end.saturating_sub(w_bot);
    let nrows = w_top.saturating_sub(row_top);
    if ncols == 0 && nrows == 0 && q_dev.is_none() {
        return;
    }

    // Pad U to `w4 x w4` (`w4 = (w + 3) & !3`) with zeros so `f32` GEMM always uses `vec4`.
    let w4 = (w + 3) & !3;
    let mut u_pad = vec![F::new(0.0); w4 * w4];
    for c in 0..w {
        let src_col = &u_host[c * w..(c + 1) * w];
        let dst_col = &mut u_pad[c * w4..c * w4 + w];
        for r in 0..w {
            dst_col[r] = f64_to_scalar::<F>(src_col[r]);
        }
    }
    let u_dev = DeviceVec::<F>::from_slice(client, &u_pad);
    gpu_apply_orth_left_dev(
        client, ldh, h_dev, src_dev, work_dev, &u_dev, w_top, w_bot, col_end,
    );
    gpu_apply_orth_right_dev(
        client, n, ldh, h_dev, q_dev, src_dev, work_dev, &u_dev, w_top, w_bot, row_top,
    );
}

/// Left orthogonal update on `H`: `H[w_top..w_bot, w_bot..col_end] = U^T * H[w_top..w_bot, w_bot..col_end]`.
#[allow(clippy::too_many_arguments)]
fn gpu_apply_orth_left_dev<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    ldh: usize,
    h_dev: &mut DeviceVec<F>,
    src_dev: &mut DeviceVec<F>,
    work_dev: &mut DeviceVec<F>,
    u_dev: &DeviceVec<F>,
    w_top: usize,
    w_bot: usize,
    col_end: usize,
) {
    let w = w_bot.saturating_sub(w_top);
    let ncols = col_end.saturating_sub(w_bot);
    if w == 0 || ncols == 0 {
        return;
    }
    let w4 = (w + 3) & !3;
    let u_buf = RawBuf::new(u_dev.handle(), u_dev.len());
    let work_buf = RawBuf::new(work_dev.handle(), work_dev.len());
    let one = F::new(1.0);
    let zero = F::new(0.0);

    gpu_copy_submatrix_pad(
        client,
        h_dev,
        w_top + w_bot * ldh,
        ldh,
        src_dev,
        0,
        w4,
        w,
        ncols,
        w4,
        ncols,
    );
    let src_buf = RawBuf::new(src_dev.handle(), src_dev.len());
    gemm_submatrix::<F>(
        client,
        Transpose::Trans,
        Transpose::NoTrans,
        w4,
        ncols,
        w4,
        one,
        u_buf,
        0,
        w4,
        src_buf,
        0,
        w4,
        zero,
        work_buf,
        0,
        w4,
    );
    gpu_copy_submatrix_pad(
        client,
        work_dev,
        0,
        w4,
        h_dev,
        w_top + w_bot * ldh,
        ldh,
        w,
        ncols,
        w,
        ncols,
    );
}

/// Right orthogonal updates on `H` above the diagonal window and on `Q`:
/// - `H[row_top..w_top, w_top..w_bot] = H[row_top..w_top, w_top..w_bot] * U`
/// - `Q[0..n, w_top..w_bot] = Q[0..n, w_top..w_bot] * U` (when `q_dev` is `Some`).
///
/// Touches only rows `< w_top` of `H` (and `Q`), so it is strictly disjoint from any subsequent
/// diagonal window `[next_w_top, next_w_bot)` with `next_w_top >= w_top` and can be overlapped
/// asynchronously with CPU chasing of the next window.
#[allow(clippy::too_many_arguments)]
fn gpu_apply_orth_right_dev<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    ldh: usize,
    h_dev: &mut DeviceVec<F>,
    q_dev: Option<&mut DeviceVec<F>>,
    src_dev: &mut DeviceVec<F>,
    work_dev: &mut DeviceVec<F>,
    u_dev: &DeviceVec<F>,
    w_top: usize,
    w_bot: usize,
    row_top: usize,
) {
    let w = w_bot.saturating_sub(w_top);
    let nrows = w_top.saturating_sub(row_top);
    if w == 0 || (nrows == 0 && q_dev.is_none()) {
        return;
    }

    let w4 = (w + 3) & !3;
    let u_buf = RawBuf::new(u_dev.handle(), u_dev.len());
    let work_buf = RawBuf::new(work_dev.handle(), work_dev.len());
    let one = F::new(1.0);
    let zero = F::new(0.0);

    // Right update on H: H[row_top..w_top, w_top..w_bot] = H[row_top..w_top, w_top..w_bot] * U
    if nrows > 0 {
        let m4 = (nrows + 3) & !3;
        if (row_top & 3) == 0 && nrows == m4 && w == w4 {
            let h_buf = RawBuf::new(h_dev.handle(), h_dev.len());
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                m4,
                w4,
                w4,
                one,
                h_buf,
                row_top + w_top * ldh,
                ldh,
                u_buf,
                0,
                w4,
                zero,
                work_buf,
                0,
                m4,
            );
        } else {
            gpu_copy_submatrix_pad(
                client,
                h_dev,
                row_top + w_top * ldh,
                ldh,
                src_dev,
                0,
                m4,
                nrows,
                w,
                m4,
                w4,
            );
            let src_buf = RawBuf::new(src_dev.handle(), src_dev.len());
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                m4,
                w4,
                w4,
                one,
                src_buf,
                0,
                m4,
                u_buf,
                0,
                w4,
                zero,
                work_buf,
                0,
                m4,
            );
        }
        gpu_copy_submatrix_pad(
            client,
            work_dev,
            0,
            m4,
            h_dev,
            row_top + w_top * ldh,
            ldh,
            nrows,
            w,
            nrows,
            w,
        );
    }

    // Right update on Q: Q[0..n, w_top..w_bot] = Q[0..n, w_top..w_bot] * U
    if let Some(q_mat) = q_dev {
        let n4 = ldh;
        if w == w4 {
            let q_buf = RawBuf::new(q_mat.handle(), q_mat.len());
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                n4,
                w4,
                w4,
                one,
                q_buf,
                w_top * n4,
                n4,
                u_buf,
                0,
                w4,
                zero,
                work_buf,
                0,
                n4,
            );
        } else {
            gpu_copy_submatrix_pad(client, q_mat, w_top * n4, n4, src_dev, 0, n4, n, w, n4, w4);
            let src_buf = RawBuf::new(src_dev.handle(), src_dev.len());
            gemm_submatrix::<F>(
                client,
                Transpose::NoTrans,
                Transpose::NoTrans,
                n4,
                w4,
                w4,
                one,
                src_buf,
                0,
                n4,
                u_buf,
                0,
                w4,
                zero,
                work_buf,
                0,
                n4,
            );
        }
        gpu_copy_submatrix_pad(client, work_dev, 0, n4, q_mat, w_top * n4, n4, n, w, n, w);
    }
}

/// GPU-resident Aggressive Early Deflation (`dlaqr3`): extracts only the tiny `nw x (nw+1)`
/// trailing corner to CPU `f64`, runs exact `f64` Schur + block reordering + spike reduction,
/// uploads the updated corner, and executes all off-diagonal `H` and `Q` updates on GPU.
#[allow(clippy::too_many_arguments)]
fn gpu_aggressive_early_deflation<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    ldh: usize,
    h_dev: &mut DeviceVec<F>,
    q_dev: Option<&mut DeviceVec<F>>,
    src_dev: &mut DeviceVec<F>,
    work_dev: &mut DeviceVec<F>,
    ilo: usize,
    ihi: usize,
    nw_req: usize,
    want_t: bool,
    eps_conv: f64,
) -> Result<(usize, Vec<f64>, Vec<f64>)> {
    let nh = ihi - ilo;
    let nw = nw_req.min(nh);
    if nw < 2 {
        return Ok((0, Vec::new(), Vec::new()));
    }
    let kw = ihi - nw;
    let has_sub = kw > ilo;
    let col_start = if has_sub { kw - 1 } else { kw };
    let ncol_ext = ihi - col_start;

    let ext = gpu_extract_submatrix_f64(client, h_dev, ldh, kw, col_start, nw, ncol_ext)?;
    let sub_val = if has_sub { ext[0] } else { 0.0 };
    let mut sw = vec![0.0f64; nw * nw];
    let c_off = if has_sub { 1 } else { 0 };
    for c in 0..nw {
        for r in 0..nw {
            sw[r + c * nw] = if r >= c + 2 {
                0.0
            } else {
                ext[r + (c + c_off) * nw]
            };
        }
    }
    let mut uw = vec![0.0f64; nw * nw];
    for i in 0..nw {
        uw[i + i * nw] = 1.0;
    }

    let unconverged = dlahqr_range(nw, &mut sw, Some(&mut uw), 0, nw, true, eps_conv, None);
    if unconverged > 0 {
        return Ok((0, Vec::new(), Vec::new()));
    }

    let eps = eps_conv;
    let smlnum = f64::MIN_POSITIVE * (n as f64) / f64::EPSILON;
    let mut ifst = nw;
    let mut ilst_undef = 0usize;

    while ifst > ilst_undef {
        let is_2x2 = ifst >= ilst_undef + 2 && sw[(ifst - 1) + (ifst - 2) * nw] != 0.0;
        let b_size = if is_2x2 { 2 } else { 1 };
        let b_start = ifst - b_size;

        let spike_mag = if is_2x2 {
            (sub_val * uw[b_start * nw])
                .abs()
                .max((sub_val * uw[(b_start + 1) * nw]).abs())
        } else {
            (sub_val * uw[b_start * nw]).abs()
        };

        let mut diag_scale = if is_2x2 {
            sw[b_start + b_start * nw].abs()
                + sw[b_start + (b_start + 1) * nw].abs()
                + sw[(b_start + 1) + b_start * nw].abs()
                + sw[(b_start + 1) + (b_start + 1) * nw].abs()
        } else {
            sw[b_start + b_start * nw].abs()
        };
        if diag_scale == 0.0 {
            diag_scale = 1.0;
        }

        if kw == ilo || spike_mag <= (eps * diag_scale).max(smlnum) {
            ifst -= b_size;
        } else if b_start > ilst_undef {
            let moved = cpu_move_schur_block_up(nw, &mut sw, &mut uw, b_start, b_size, ilst_undef);
            if moved >= ilst_undef + b_size {
                ilst_undef = moved;
            } else {
                break;
            }
        } else {
            ilst_undef += b_size;
        }
    }

    let ns_undef = ifst;
    let nd = nw - ns_undef;
    let (all_re, all_im) = extract_schur_eigenvalues(nw, &sw);
    let shifts_re = all_re[..ns_undef].to_vec();
    let shifts_im = all_im[..ns_undef].to_vec();

    if nd > 0 {
        let mut spike = vec![0.0f64; nw];
        for (j, sp) in spike.iter_mut().enumerate().take(ns_undef) {
            *sp = sub_val * uw[j * nw];
        }
        if ns_undef > 1 && has_sub {
            re_hessenbergize_with_spike(ns_undef, &mut sw, nw, &mut spike, &mut uw, nw);
        }
        let mut ext_out = vec![0.0f64; nw * ncol_ext];
        if has_sub {
            ext_out[0] = if ns_undef > 0 { spike[0] } else { 0.0 };
        }
        for c in 0..nw {
            ext_out[(c + c_off) * nw..(c + c_off + 1) * nw]
                .copy_from_slice(&sw[c * nw..(c + 1) * nw]);
        }
        gpu_insert_submatrix_f64(client, h_dev, ldh, kw, col_start, nw, ncol_ext, &ext_out);
        let row_top = if want_t { 0 } else { ilo };
        let col_end = if want_t { n } else { ihi };
        gpu_apply_orth_updates(
            client, n, ldh, h_dev, q_dev, src_dev, work_dev, kw, ihi, row_top, col_end, &uw,
        );
    }

    Ok((nd, shifts_re, shifts_im))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accum_strip32_f32_avx2(
    local: &mut [f32],
    ref_meta: &[u32],
    ref_coeffs: &[f32],
    r_start: usize,
    r_end: usize,
) {
    use std::arch::x86_64::*;
    let num_refs = ref_meta.len() / 2;
    let base_ptr = local.as_mut_ptr();
    unsafe {
        for t in 0..num_refs {
            let lohi = *ref_meta.get_unchecked(2 * t + 1);
            let r_lo = (lohi >> 16) as usize;
            let r_hi = (lohi & 0xFFFF) as usize;
            if r_hi <= r_start || r_lo >= r_end {
                continue;
            }
            let lk_nr = *ref_meta.get_unchecked(2 * t);
            let lk = (lk_nr >> 16) as usize;
            let nr = (lk_nr & 0xFFFF) as usize;
            let w1 = *ref_coeffs.get_unchecked(3 * t);
            let tau = *ref_coeffs.get_unchecked(3 * t + 2);
            let vw1 = _mm256_set1_ps(w1);
            let vtau = _mm256_set1_ps(tau);
            let p0 = base_ptr.add(lk * 32);
            let p1 = p0.add(32);
            if nr == 3 {
                let w2 = *ref_coeffs.get_unchecked(3 * t + 1);
                let vw2 = _mm256_set1_ps(w2);
                let p2 = p1.add(32);
                for off in [0usize, 8, 16, 24] {
                    let a0 = _mm256_loadu_ps(p0.add(off));
                    let a1 = _mm256_loadu_ps(p1.add(off));
                    let a2 = _mm256_loadu_ps(p2.add(off));
                    let s =
                        _mm256_mul_ps(vtau, _mm256_fmadd_ps(vw2, a2, _mm256_fmadd_ps(vw1, a1, a0)));
                    _mm256_storeu_ps(p0.add(off), _mm256_sub_ps(a0, s));
                    _mm256_storeu_ps(p1.add(off), _mm256_fnmadd_ps(s, vw1, a1));
                    _mm256_storeu_ps(p2.add(off), _mm256_fnmadd_ps(s, vw2, a2));
                }
            } else {
                for off in [0usize, 8, 16, 24] {
                    let a0 = _mm256_loadu_ps(p0.add(off));
                    let a1 = _mm256_loadu_ps(p1.add(off));
                    let s = _mm256_mul_ps(vtau, _mm256_fmadd_ps(vw1, a1, a0));
                    _mm256_storeu_ps(p0.add(off), _mm256_sub_ps(a0, s));
                    _mm256_storeu_ps(p1.add(off), _mm256_fnmadd_ps(s, vw1, a1));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accum_strip16_f64_avx2(
    local: &mut [f64],
    ref_meta: &[u32],
    ref_coeffs: &[f64],
    r_start: usize,
    r_end: usize,
) {
    use std::arch::x86_64::*;
    let num_refs = ref_meta.len() / 2;
    let base_ptr = local.as_mut_ptr();
    unsafe {
        for t in 0..num_refs {
            let lohi = *ref_meta.get_unchecked(2 * t + 1);
            let r_lo = (lohi >> 16) as usize;
            let r_hi = (lohi & 0xFFFF) as usize;
            if r_hi <= r_start || r_lo >= r_end {
                continue;
            }
            let lk_nr = *ref_meta.get_unchecked(2 * t);
            let lk = (lk_nr >> 16) as usize;
            let nr = (lk_nr & 0xFFFF) as usize;
            let w1 = *ref_coeffs.get_unchecked(3 * t);
            let tau = *ref_coeffs.get_unchecked(3 * t + 2);
            let vw1 = _mm256_set1_pd(w1);
            let vtau = _mm256_set1_pd(tau);
            let p0 = base_ptr.add(lk * 16);
            let p1 = p0.add(16);
            if nr == 3 {
                let w2 = *ref_coeffs.get_unchecked(3 * t + 1);
                let vw2 = _mm256_set1_pd(w2);
                let p2 = p1.add(16);
                for off in [0usize, 4, 8, 12] {
                    let a0 = _mm256_loadu_pd(p0.add(off));
                    let a1 = _mm256_loadu_pd(p1.add(off));
                    let a2 = _mm256_loadu_pd(p2.add(off));
                    let s =
                        _mm256_mul_pd(vtau, _mm256_fmadd_pd(vw2, a2, _mm256_fmadd_pd(vw1, a1, a0)));
                    _mm256_storeu_pd(p0.add(off), _mm256_sub_pd(a0, s));
                    _mm256_storeu_pd(p1.add(off), _mm256_fnmadd_pd(s, vw1, a1));
                    _mm256_storeu_pd(p2.add(off), _mm256_fnmadd_pd(s, vw2, a2));
                }
            } else {
                for off in [0usize, 4, 8, 12] {
                    let a0 = _mm256_loadu_pd(p0.add(off));
                    let a1 = _mm256_loadu_pd(p1.add(off));
                    let s = _mm256_mul_pd(vtau, _mm256_fmadd_pd(vw1, a1, a0));
                    _mm256_storeu_pd(p0.add(off), _mm256_sub_pd(a0, s));
                    _mm256_storeu_pd(p1.add(off), _mm256_fnmadd_pd(s, vw1, a1));
                }
            }
        }
    }
}

/// L1-resident CPU orthogonal accumulator for `gpu_multishift_qr_sweep`:
/// partitions rows `0..w` into exact 32 KB L1-resident horizontal strips (`32` rows for `f32`,
/// `16` rows for `f64`), accumulates all recorded 2×2/3×3 Householder reflectors using branchless
/// AVX2+FMA micro-kernels on the calling P-core (preserving peak single-core Turbo Boost and GPU
/// Dynamic Boost), and scatters into the 4-aligned padded `u_pad` (`w4 × w4`, column-major).
fn accumulate_bulge_u_cpu<F: Float + CubeElement + num_traits::Float>(
    w: usize,
    w4: usize,
    ref_meta: &[u32],
    ref_coeffs: &[F],
    u_pad: &mut [F],
    strip_scratch: &mut [F],
) {
    debug_assert!(w <= 256);
    let zero_f = F::new(0.0);
    let one_f = F::new(1.0);
    let strip = if size_of::<F>() == 4 {
        32usize
    } else {
        16usize
    };
    let n_strips = w.div_ceil(strip);
    let num_refs = ref_meta.len() / 2;

    // Zero any padding columns `w..w4` once up front (at most 3 columns).
    for c in w..w4 {
        u_pad[c * w4..(c + 1) * w4].fill(zero_f);
    }

    let avx2 = has_avx2_fma();
    for s_idx in 0..n_strips {
        let r_start = s_idx * strip;
        let r_end = (r_start + strip).min(w);
        let nr_s = r_end - r_start;
        let local = &mut strip_scratch[..nr_s * w];
        local.fill(zero_f);
        for r in r_start..r_end {
            local[(r - r_start) + r * nr_s] = one_f;
        }

        let mut handled_avx2 = false;
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            if size_of::<F>() == 4 && nr_s == 32 {
                unsafe {
                    let loc_f32 =
                        std::slice::from_raw_parts_mut(local.as_mut_ptr() as *mut f32, nr_s * w);
                    let coeff_f32 = std::slice::from_raw_parts(
                        ref_coeffs.as_ptr() as *const f32,
                        ref_coeffs.len(),
                    );
                    accum_strip32_f32_avx2(loc_f32, ref_meta, coeff_f32, r_start, r_end);
                }
                handled_avx2 = true;
            } else if size_of::<F>() == 8 && nr_s == 16 {
                unsafe {
                    let loc_f64 =
                        std::slice::from_raw_parts_mut(local.as_mut_ptr() as *mut f64, nr_s * w);
                    let coeff_f64 = std::slice::from_raw_parts(
                        ref_coeffs.as_ptr() as *const f64,
                        ref_coeffs.len(),
                    );
                    accum_strip16_f64_avx2(loc_f64, ref_meta, coeff_f64, r_start, r_end);
                }
                handled_avx2 = true;
            }
        }
        if !handled_avx2 {
            for t in 0..num_refs {
                let lohi = ref_meta[2 * t + 1];
                let r_lo = (lohi >> 16) as usize;
                let r_hi = (lohi & 0xFFFF) as usize;
                if r_hi <= r_start || r_lo >= r_end {
                    continue;
                }
                let lk_nr = ref_meta[2 * t];
                let lk = (lk_nr >> 16) as usize;
                let nr = (lk_nr & 0xFFFF) as usize;
                let w1 = ref_coeffs[3 * t];
                let tau = ref_coeffs[3 * t + 2];
                let (left, rest) = local.split_at_mut((lk + 1) * nr_s);
                let c0 = &mut left[lk * nr_s..(lk + 1) * nr_s];
                if nr == 3 {
                    let w2 = ref_coeffs[3 * t + 1];
                    let (mid, right) = rest.split_at_mut(nr_s);
                    let c1 = &mut mid[..nr_s];
                    let c2 = &mut right[..nr_s];
                    hh_right3_native(c0, c1, c2, w1, w2, tau);
                } else {
                    let c1 = &mut rest[..nr_s];
                    hh_right2_native(c0, c1, w1, tau);
                }
            }
        }

        let is_last = s_idx + 1 == n_strips;
        let pad_rows = if is_last { w4 - w } else { 0 };
        let u_ptr = u_pad.as_mut_ptr();
        for c in 0..w {
            let src = &local[c * nr_s..(c + 1) * nr_s];
            unsafe {
                let dst = u_ptr.add(r_start + c * w4);
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, nr_s);
                for pr in 0..pad_rows {
                    *dst.add(nr_s + pr) = zero_f;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn apply_one_left3_f32_avx2(
    h_ptr: *mut f32,
    ld: usize,
    lk: usize,
    j_start: usize,
    j_end: usize,
    vw: std::arch::x86_64::__m256,
    vtw: std::arch::x86_64::__m256,
    mask3: std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let mut j = j_start;
    unsafe {
        while j + 8 <= j_end {
            let p0 = h_ptr.add(lk + j * ld);
            let p1 = p0.add(ld);
            let p2 = p1.add(ld);
            let p3 = p2.add(ld);
            let p4 = p3.add(ld);
            let p5 = p4.add(ld);
            let p6 = p5.add(ld);
            let p7 = p6.add(ld);

            let x0 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(p0)),
                _mm_loadu_ps(p1),
                1,
            );
            let x1 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(p2)),
                _mm_loadu_ps(p3),
                1,
            );
            let x2 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(p4)),
                _mm_loadu_ps(p5),
                1,
            );
            let x3 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(p6)),
                _mm_loadu_ps(p7),
                1,
            );

            let pr0 = _mm256_mul_ps(_mm256_and_ps(x0, mask3), vw);
            let pr1 = _mm256_mul_ps(_mm256_and_ps(x1, mask3), vw);
            let pr2 = _mm256_mul_ps(_mm256_and_ps(x2, mask3), vw);
            let pr3 = _mm256_mul_ps(_mm256_and_ps(x3, mask3), vw);

            let s0 = _mm256_add_ps(pr0, _mm256_permute_ps(pr0, 0xB1));
            let s1 = _mm256_add_ps(pr1, _mm256_permute_ps(pr1, 0xB1));
            let s2 = _mm256_add_ps(pr2, _mm256_permute_ps(pr2, 0xB1));
            let s3 = _mm256_add_ps(pr3, _mm256_permute_ps(pr3, 0xB1));

            let d0 = _mm256_add_ps(s0, _mm256_permute_ps(s0, 0x4E));
            let d1 = _mm256_add_ps(s1, _mm256_permute_ps(s1, 0x4E));
            let d2 = _mm256_add_ps(s2, _mm256_permute_ps(s2, 0x4E));
            let d3 = _mm256_add_ps(s3, _mm256_permute_ps(s3, 0x4E));

            let r0 = _mm256_fnmadd_ps(d0, vtw, x0);
            let r1 = _mm256_fnmadd_ps(d1, vtw, x1);
            let r2 = _mm256_fnmadd_ps(d2, vtw, x2);
            let r3 = _mm256_fnmadd_ps(d3, vtw, x3);

            _mm_storeu_ps(p0, _mm256_castps256_ps128(r0));
            _mm_storeu_ps(p1, _mm256_extractf128_ps(r0, 1));
            _mm_storeu_ps(p2, _mm256_castps256_ps128(r1));
            _mm_storeu_ps(p3, _mm256_extractf128_ps(r1, 1));
            _mm_storeu_ps(p4, _mm256_castps256_ps128(r2));
            _mm_storeu_ps(p5, _mm256_extractf128_ps(r2, 1));
            _mm_storeu_ps(p6, _mm256_castps256_ps128(r3));
            _mm_storeu_ps(p7, _mm256_extractf128_ps(r3, 1));
            j += 8;
        }
        while j + 2 <= j_end {
            let p0 = h_ptr.add(lk + j * ld);
            let p1 = p0.add(ld);
            let x0 = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_loadu_ps(p0)),
                _mm_loadu_ps(p1),
                1,
            );
            let pr0 = _mm256_mul_ps(_mm256_and_ps(x0, mask3), vw);
            let s0 = _mm256_add_ps(pr0, _mm256_permute_ps(pr0, 0xB1));
            let d0 = _mm256_add_ps(s0, _mm256_permute_ps(s0, 0x4E));
            let r0 = _mm256_fnmadd_ps(d0, vtw, x0);
            _mm_storeu_ps(p0, _mm256_castps256_ps128(r0));
            _mm_storeu_ps(p1, _mm256_extractf128_ps(r0, 1));
            j += 2;
        }
        if j < j_end {
            let p0 = h_ptr.add(lk + j * ld);
            let x0 = _mm_loadu_ps(p0);
            let pr0 = _mm_mul_ps(
                _mm_and_ps(x0, _mm256_castps256_ps128(mask3)),
                _mm256_castps256_ps128(vw),
            );
            let s0 = _mm_add_ps(pr0, _mm_permute_ps(pr0, 0xB1));
            let d0 = _mm_add_ps(s0, _mm_permute_ps(s0, 0x4E));
            let r0 = _mm_fnmadd_ps(d0, _mm256_castps256_ps128(vtw), x0);
            _mm_storeu_ps(p0, r0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_wave_left_f32_avx2(
    h_win: &mut [f32],
    w: usize,
    ld: usize,
    wave_lk: &[usize],
    wave_nr: &[usize],
    wave_w1: &[f32],
    wave_w2: &[f32],
    wave_tau: &[f32],
    n_wave: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(ld > w);
    let h_ptr = h_win.as_mut_ptr();
    unsafe {
        // Only the frontmost bulge (`q == 0`) can ever have `nr == 2`. Handle it upfront so
        // the remaining `q_base..n_wave` reflectors are branchless `nr == 3`.
        let q_base = if *wave_nr.get_unchecked(0) == 2 {
            let lk = *wave_lk.get_unchecked(0);
            let w1 = *wave_w1.get_unchecked(0);
            let tau = *wave_tau.get_unchecked(0);
            for j in lk..w {
                let p = h_ptr.add(lk + j * ld);
                let a0 = *p;
                let a1 = *p.add(1);
                let s = tau * w1.mul_add(a1, a0);
                *p = a0 - s;
                *p.add(1) = (-s).mul_add(w1, a1);
            }
            1usize
        } else {
            0usize
        };
        if q_base >= n_wave {
            return;
        }

        let mut vw_arr = [_mm256_setzero_ps(); MAX_NBM];
        let mut vtw_arr = [_mm256_setzero_ps(); MAX_NBM];
        for q in q_base..n_wave {
            let w1 = *wave_w1.get_unchecked(q);
            let w2 = *wave_w2.get_unchecked(q);
            let tau = *wave_tau.get_unchecked(q);
            let vw = _mm256_set_ps(0.0, w2, w1, 1.0, 0.0, w2, w1, 1.0);
            let vtw = _mm256_mul_ps(vw, _mm256_set1_ps(tau));
            *vw_arr.get_unchecked_mut(q) = vw;
            *vtw_arr.get_unchecked_mut(q) = vtw;
        }
        let mask3 = _mm256_castsi256_ps(_mm256_set_epi32(0, -1, -1, -1, 0, -1, -1, -1));
        let lk_max = *wave_lk.get_unchecked(q_base);

        // Region A (`lk..lk_max`): outer-`q` in even/odd passes eliminates store-forwarding stalls
        // (`wave_lk[q] - wave_lk[q+2] >= 6 >= 4`) and avoids 3-column fragmentation.
        for parity in 0..2usize {
            let mut q = q_base + 1 + parity;
            while q < n_wave {
                let lk = *wave_lk.get_unchecked(q);
                apply_one_left3_f32_avx2(
                    h_ptr,
                    ld,
                    lk,
                    lk,
                    lk_max,
                    *vw_arr.get_unchecked(q),
                    *vtw_arr.get_unchecked(q),
                    mask3,
                );
                q += 2;
            }
        }

        // Region B (`lk_max..w`): all `q_base..n_wave` reflectors active; 32-column L1-resident
        // tiles with even/odd outer-`q` passes.
        let mut j0 = lk_max;
        while j0 < w {
            let j_tile_end = (j0 + 32).min(w);
            for parity in 0..2usize {
                let mut q = q_base + parity;
                while q < n_wave {
                    let lk = *wave_lk.get_unchecked(q);
                    apply_one_left3_f32_avx2(
                        h_ptr,
                        ld,
                        lk,
                        j0,
                        j_tile_end,
                        *vw_arr.get_unchecked(q),
                        *vtw_arr.get_unchecked(q),
                        mask3,
                    );
                    q += 2;
                }
            }
            j0 = j_tile_end;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn apply_one_left3_f64_avx2(
    h_ptr: *mut f64,
    ld: usize,
    lk: usize,
    j_start: usize,
    j_end: usize,
    vw: std::arch::x86_64::__m256d,
    vtw: std::arch::x86_64::__m256d,
    mask3: std::arch::x86_64::__m256d,
) {
    use std::arch::x86_64::*;
    let mut j = j_start;
    unsafe {
        while j + 4 <= j_end {
            let p0 = h_ptr.add(lk + j * ld);
            let p1 = p0.add(ld);
            let p2 = p1.add(ld);
            let p3 = p2.add(ld);

            let x0 = _mm256_loadu_pd(p0);
            let x1 = _mm256_loadu_pd(p1);
            let x2 = _mm256_loadu_pd(p2);
            let x3 = _mm256_loadu_pd(p3);

            let pr0 = _mm256_mul_pd(_mm256_and_pd(x0, mask3), vw);
            let pr1 = _mm256_mul_pd(_mm256_and_pd(x1, mask3), vw);
            let pr2 = _mm256_mul_pd(_mm256_and_pd(x2, mask3), vw);
            let pr3 = _mm256_mul_pd(_mm256_and_pd(x3, mask3), vw);

            let s0 = _mm256_add_pd(pr0, _mm256_permute_pd(pr0, 0x5));
            let s1 = _mm256_add_pd(pr1, _mm256_permute_pd(pr1, 0x5));
            let s2 = _mm256_add_pd(pr2, _mm256_permute_pd(pr2, 0x5));
            let s3 = _mm256_add_pd(pr3, _mm256_permute_pd(pr3, 0x5));

            let d0 = _mm256_add_pd(s0, _mm256_permute2f128_pd(s0, s0, 0x01));
            let d1 = _mm256_add_pd(s1, _mm256_permute2f128_pd(s1, s1, 0x01));
            let d2 = _mm256_add_pd(s2, _mm256_permute2f128_pd(s2, s2, 0x01));
            let d3 = _mm256_add_pd(s3, _mm256_permute2f128_pd(s3, s3, 0x01));

            _mm256_storeu_pd(p0, _mm256_fnmadd_pd(d0, vtw, x0));
            _mm256_storeu_pd(p1, _mm256_fnmadd_pd(d1, vtw, x1));
            _mm256_storeu_pd(p2, _mm256_fnmadd_pd(d2, vtw, x2));
            _mm256_storeu_pd(p3, _mm256_fnmadd_pd(d3, vtw, x3));
            j += 4;
        }
        while j < j_end {
            let p0 = h_ptr.add(lk + j * ld);
            let x0 = _mm256_loadu_pd(p0);
            let pr0 = _mm256_mul_pd(_mm256_and_pd(x0, mask3), vw);
            let s0 = _mm256_add_pd(pr0, _mm256_permute_pd(pr0, 0x5));
            let d0 = _mm256_add_pd(s0, _mm256_permute2f128_pd(s0, s0, 0x01));
            _mm256_storeu_pd(p0, _mm256_fnmadd_pd(d0, vtw, x0));
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_wave_left_f64_avx2(
    h_win: &mut [f64],
    w: usize,
    ld: usize,
    wave_lk: &[usize],
    wave_nr: &[usize],
    wave_w1: &[f64],
    wave_w2: &[f64],
    wave_tau: &[f64],
    n_wave: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(ld > w);
    let h_ptr = h_win.as_mut_ptr();
    unsafe {
        let q_base = if *wave_nr.get_unchecked(0) == 2 {
            let lk = *wave_lk.get_unchecked(0);
            let w1 = *wave_w1.get_unchecked(0);
            let tau = *wave_tau.get_unchecked(0);
            for j in lk..w {
                let p = h_ptr.add(lk + j * ld);
                let a0 = *p;
                let a1 = *p.add(1);
                let s = tau * w1.mul_add(a1, a0);
                *p = a0 - s;
                *p.add(1) = (-s).mul_add(w1, a1);
            }
            1usize
        } else {
            0usize
        };
        if q_base >= n_wave {
            return;
        }

        let mut vw_arr = [_mm256_setzero_pd(); MAX_NBM];
        let mut vtw_arr = [_mm256_setzero_pd(); MAX_NBM];
        for q in q_base..n_wave {
            let w1 = *wave_w1.get_unchecked(q);
            let w2 = *wave_w2.get_unchecked(q);
            let tau = *wave_tau.get_unchecked(q);
            let vw = _mm256_set_pd(0.0, w2, w1, 1.0);
            let vtw = _mm256_mul_pd(vw, _mm256_set1_pd(tau));
            *vw_arr.get_unchecked_mut(q) = vw;
            *vtw_arr.get_unchecked_mut(q) = vtw;
        }
        let mask3 = _mm256_castsi256_pd(_mm256_set_epi64x(0, -1, -1, -1));
        let lk_max = *wave_lk.get_unchecked(q_base);

        for parity in 0..2usize {
            let mut q = q_base + 1 + parity;
            while q < n_wave {
                let lk = *wave_lk.get_unchecked(q);
                apply_one_left3_f64_avx2(
                    h_ptr,
                    ld,
                    lk,
                    lk,
                    lk_max,
                    *vw_arr.get_unchecked(q),
                    *vtw_arr.get_unchecked(q),
                    mask3,
                );
                q += 2;
            }
        }

        let mut j0 = lk_max;
        while j0 < w {
            let j_tile_end = (j0 + 32).min(w);
            for parity in 0..2usize {
                let mut q = q_base + parity;
                while q < n_wave {
                    let lk = *wave_lk.get_unchecked(q);
                    apply_one_left3_f64_avx2(
                        h_ptr,
                        ld,
                        lk,
                        j0,
                        j_tile_end,
                        *vw_arr.get_unchecked(q),
                        *vtw_arr.get_unchecked(q),
                        mask3,
                    );
                    q += 2;
                }
            }
            j0 = j_tile_end;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_wave_left_native<F: Float + CubeElement + num_traits::Float>(
    h_win: &mut [F],
    w: usize,
    ld: usize,
    wave_lk: &[usize],
    wave_nr: &[usize],
    wave_w1: &[F],
    wave_w2: &[F],
    wave_tau: &[F],
    n_wave: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        if size_of::<F>() == 4 {
            unsafe {
                let hf =
                    std::slice::from_raw_parts_mut(h_win.as_mut_ptr() as *mut f32, h_win.len());
                let w1f = std::slice::from_raw_parts(wave_w1.as_ptr() as *const f32, n_wave);
                let w2f = std::slice::from_raw_parts(wave_w2.as_ptr() as *const f32, n_wave);
                let tauf = std::slice::from_raw_parts(wave_tau.as_ptr() as *const f32, n_wave);
                apply_wave_left_f32_avx2(hf, w, ld, wave_lk, wave_nr, w1f, w2f, tauf, n_wave);
            }
            return;
        } else if size_of::<F>() == 8 {
            unsafe {
                let hf =
                    std::slice::from_raw_parts_mut(h_win.as_mut_ptr() as *mut f64, h_win.len());
                let w1f = std::slice::from_raw_parts(wave_w1.as_ptr() as *const f64, n_wave);
                let w2f = std::slice::from_raw_parts(wave_w2.as_ptr() as *const f64, n_wave);
                let tauf = std::slice::from_raw_parts(wave_tau.as_ptr() as *const f64, n_wave);
                apply_wave_left_f64_avx2(hf, w, ld, wave_lk, wave_nr, w1f, w2f, tauf, n_wave);
            }
            return;
        }
    }
    let j_min = wave_lk[n_wave - 1];
    let mut q_start = n_wave - 1;
    for j in j_min..w {
        while q_start > 0 && wave_lk[q_start - 1] <= j {
            q_start -= 1;
        }
        let col = &mut h_win[j * ld..j * ld + w];
        for q in q_start..n_wave {
            let lk = wave_lk[q];
            let w1 = wave_w1[q];
            let tau = wave_tau[q];
            if wave_nr[q] == 3 {
                let w2 = wave_w2[q];
                let s = tau * (col[lk] + w1 * col[lk + 1] + w2 * col[lk + 2]);
                col[lk] = col[lk] - s;
                col[lk + 1] = col[lk + 1] - s * w1;
                col[lk + 2] = col[lk + 2] - s * w2;
            } else {
                let s = tau * (col[lk] + w1 * col[lk + 1]);
                col[lk] = col[lk] - s;
                col[lk + 1] = col[lk + 1] - s * w1;
            }
        }
    }
}

/// Apply a single 2×2 or 3×3 Householder similarity reflector to diagonal window `h` (`w × w`
/// stored with odd-padded leading dimension `ld`) in native precision `F`, tracking `[r_lo, r_hi)`
/// and recording reflector metadata `(ref_meta, ref_coeffs)` for [`accumulate_bulge_u_cpu`].
#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_householder_h_only<F: Float + CubeElement + num_traits::Float>(
    w: usize,
    ld: usize,
    h: &mut [F],
    col_lo: &mut [usize],
    col_hi: &mut [usize],
    ref_meta: &mut Vec<u32>,
    ref_coeffs: &mut Vec<F>,
    lk: usize,
    nr: usize,
    w1_f64: f64,
    w2_f64: f64,
    tau_f64: f64,
    left_col_start: usize,
    right_row_end: usize,
) {
    let w1 = f64_to_scalar::<F>(w1_f64);
    let w2 = f64_to_scalar::<F>(w2_f64);
    let tau = f64_to_scalar::<F>(tau_f64);
    if nr == 3 {
        for j in left_col_start..w {
            let base = lk + j * ld;
            let s = tau * (h[base] + w1 * h[base + 1] + w2 * h[base + 2]);
            h[base] = h[base] - s;
            h[base + 1] = h[base + 1] - s * w1;
            h[base + 2] = h[base + 2] - s * w2;
        }
        {
            let (left_h, rest_h) = h.split_at_mut((lk + 1) * ld);
            let h0 = &mut left_h[lk * ld..lk * ld + right_row_end];
            let (mid_h, right_h) = rest_h.split_at_mut(ld);
            let h1 = &mut mid_h[..right_row_end];
            let h2 = &mut right_h[..right_row_end];
            hh_right3_native(h0, h1, h2, w1, w2, tau);
        }
        let r_lo = col_lo[lk].min(col_lo[lk + 1]).min(col_lo[lk + 2]);
        let r_hi = col_hi[lk].max(col_hi[lk + 1]).max(col_hi[lk + 2]);
        col_lo[lk] = r_lo;
        col_lo[lk + 1] = r_lo;
        col_lo[lk + 2] = r_lo;
        col_hi[lk] = r_hi;
        col_hi[lk + 1] = r_hi;
        col_hi[lk + 2] = r_hi;
        ref_meta.push(((lk as u32) << 16) | 3u32);
        ref_meta.push(((r_lo as u32) << 16) | (r_hi as u32));
        ref_coeffs.push(w1);
        ref_coeffs.push(w2);
        ref_coeffs.push(tau);
    } else {
        for j in left_col_start..w {
            let base = lk + j * ld;
            let s = tau * (h[base] + w1 * h[base + 1]);
            h[base] = h[base] - s;
            h[base + 1] = h[base + 1] - s * w1;
        }
        {
            let (left_h, rest_h) = h.split_at_mut((lk + 1) * ld);
            let h0 = &mut left_h[lk * ld..lk * ld + right_row_end];
            let h1 = &mut rest_h[..right_row_end];
            hh_right2_native(h0, h1, w1, tau);
        }
        let r_lo = col_lo[lk].min(col_lo[lk + 1]);
        let r_hi = col_hi[lk].max(col_hi[lk + 1]);
        col_lo[lk] = r_lo;
        col_lo[lk + 1] = r_lo;
        col_hi[lk] = r_hi;
        col_hi[lk + 1] = r_hi;
        ref_meta.push(((lk as u32) << 16) | 2u32);
        ref_meta.push(((r_lo as u32) << 16) | (r_hi as u32));
        ref_coeffs.push(w1);
        ref_coeffs.push(F::new(0.0));
        ref_coeffs.push(tau);
    }
}

/// GPU-resident tightly-packed multi-bulge Francis QR sweep (`dlaqr5`):
/// - Chases `nbm` paired double-shift bulges in commuting waves: all disjoint bulges in a wave
///   compute reflectors upfront, apply ALL left updates in a single contiguous column-major pass
///   over `h_win` (eliminating `nbm×` strided cache traffic), and apply right updates via AVX2+FMA.
/// - Accumulates `U` in parallel L1-resident horizontal strips via [`accumulate_bulge_u_cpu`].
/// - Overlaps each window's right orthogonal GEMMs (`H` above + `Q`) asynchronously on GPU
///   with CPU chasing of the next diagonal window.
#[allow(clippy::too_many_arguments)]
fn gpu_multishift_qr_sweep<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    ldh: usize,
    h_dev: &mut DeviceVec<F>,
    mut q_dev: Option<&mut DeviceVec<F>>,
    src_dev: &mut DeviceVec<F>,
    work_dev: &mut DeviceVec<F>,
    ilo: usize,
    ihi: usize,
    shifts_re: &[f64],
    shifts_im: &[f64],
    want_t: bool,
) -> Result<()> {
    let nh = ihi - ilo;
    let nbm = (shifts_re.len() / 2).clamp(1, MAX_NBM);
    // Keep the chased diagonal window `kwin` compact (<= 160) for large bulge counts (`nbm >= 20`)
    // so `h_win` and `u_pad` stay cache-friendly while preserving good GPU GEMM arithmetic intensity.
    let kmult = if nbm >= 20 { 6 } else { 8 };
    let kwin = (kmult * nbm).clamp(24, 160).min(nh);

    let mut tr = [0.0f64; MAX_NBM];
    let mut det = [0.0f64; MAX_NBM];
    for m in 0..nbm {
        let r0 = shifts_re[2 * m];
        let i0 = shifts_im[2 * m];
        let r1 = shifts_re[2 * m + 1];
        let i1 = shifts_im[2 * m + 1];
        tr[m] = r0 + r1;
        det[m] = r0 * r1 - i0 * i1;
    }

    let mut b_pos: [Option<usize>; MAX_NBM] = [None; MAX_NBM];
    let mut w_top = ilo;
    let mut col_lo = vec![0usize; kwin];
    let mut col_hi = vec![0usize; kwin];
    let mut ref_meta: Vec<u32> = Vec::with_capacity(2 * nbm * kwin);
    let mut ref_coeffs: Vec<F> = Vec::with_capacity(3 * nbm * kwin);
    let kwin4 = (kwin + 3) & !3;
    let mut u_pad: Vec<F> = vec![F::new(0.0); kwin4 * kwin4];
    let strip_h = if std::mem::size_of::<F>() == 4 {
        32usize
    } else {
        16usize
    };
    let mut strip_scratch: Vec<F> = vec![F::new(0.0); strip_h * kwin];
    let row_top = if want_t { 0 } else { ilo };
    let col_end = if want_t { n } else { ihi };
    let mut pending_right: Option<(usize, usize, DeviceVec<F>)> = None;

    // Stack scratch for commuting wave reflectors (strictly disjoint rows/cols).
    let zero_f = F::new(0.0);
    let mut wave_lk = [0usize; MAX_NBM];
    let mut wave_nr = [0usize; MAX_NBM];
    let mut wave_w1 = [zero_f; MAX_NBM];
    let mut wave_w2 = [zero_f; MAX_NBM];
    let mut wave_tau = [zero_f; MAX_NBM];
    let mut wave_beta = [zero_f; MAX_NBM];

    loop {
        if b_pos[..nbm].iter().all(|&p| p == Some(ihi)) {
            break;
        }
        let w_bot = (w_top + kwin).min(ihi);
        let w = w_bot - w_top;
        // Strictly `> w` (at least 1 zero-padded row for safe 4-lane AVX2 loads/stores at
        // `lk = w - 3`), 4-aligned, and non-multiple of 16 to avoid L1 set aliasing.
        let mut ld_win = (w + 4) & !3;
        if ld_win.is_multiple_of(16) {
            ld_win += 4;
        }

        // If a previous window deferred right updates and we wrapped backward, flush first.
        if let Some((p_top, _p_bot, _)) = pending_right.as_ref()
            && w_top <= *p_top
        {
            let (p_top, p_bot, p_u_dev) = pending_right.take().unwrap();
            gpu_apply_orth_right_dev(
                client,
                n,
                ldh,
                h_dev,
                q_dev.as_deref_mut(),
                src_dev,
                work_dev,
                &p_u_dev,
                p_top,
                p_bot,
                row_top,
            );
        }

        let mut h_win =
            gpu_extract_submatrix_native(client, h_dev, ldh, w_top, w_top, w, w, ld_win)?;

        // Queue previous window's disjoint right updates (H[row_top..p_top] and Q) NOW so GPU
        // executes them concurrently while CPU chases the current diagonal window `h_win`.
        if let Some((p_top, p_bot, p_u_dev)) = pending_right.take() {
            gpu_apply_orth_right_dev(
                client,
                n,
                ldh,
                h_dev,
                q_dev.as_deref_mut(),
                src_dev,
                work_dev,
                &p_u_dev,
                p_top,
                p_bot,
                row_top,
            );
        }

        ref_meta.clear();
        ref_coeffs.clear();
        for i in 0..w {
            col_lo[i] = i;
            col_hi[i] = i + 1;
        }
        let mut window_moved = false;

        loop {
            let mut moved_any = false;
            let mut n_wave = 0usize;

            // Phase 1: identify all disjoint active bulges advancing in this wave and compute
            // their reflectors upfront (strictly descending `lk`, separated by `>= 3`).
            for m in 0..nbm {
                if let Some(k) = b_pos[m] {
                    if k >= ihi - 1 {
                        b_pos[m] = Some(ihi);
                        continue;
                    }
                    let nr = (ihi - k).min(3);
                    let left_ok = if w_top > ilo { k > w_top } else { k >= w_top };
                    let right_ok = if w_bot < ihi {
                        k + nr < w_bot
                    } else {
                        k + nr <= w_bot
                    };
                    if !left_ok || !right_ok {
                        continue;
                    }
                    if m > 0
                        && let Some(prev_k) = b_pos[m - 1]
                        && prev_k < ihi
                        && prev_k < k + 4
                    {
                        continue;
                    }

                    let lk = k - w_top;
                    let col_m1 = (lk - 1) * ld_win;
                    let u = [
                        num_traits::ToPrimitive::to_f64(&h_win[lk + col_m1]).unwrap_or(0.0),
                        num_traits::ToPrimitive::to_f64(&h_win[(lk + 1) + col_m1]).unwrap_or(0.0),
                        if nr == 3 {
                            num_traits::ToPrimitive::to_f64(&h_win[(lk + 2) + col_m1])
                                .unwrap_or(0.0)
                        } else {
                            0.0
                        },
                    ];
                    let (beta, w1, w2, tau) = householder_tiny(u, nr);
                    if tau != 0.0 {
                        wave_lk[n_wave] = lk;
                        wave_nr[n_wave] = nr;
                        wave_w1[n_wave] = f64_to_scalar::<F>(w1);
                        wave_w2[n_wave] = f64_to_scalar::<F>(w2);
                        wave_tau[n_wave] = f64_to_scalar::<F>(tau);
                        wave_beta[n_wave] = f64_to_scalar::<F>(beta);
                        n_wave += 1;
                    }
                    b_pos[m] = if k + 1 >= ihi - 1 {
                        Some(ihi)
                    } else {
                        Some(k + 1)
                    };
                    moved_any = true;
                    window_moved = true;
                }
            }

            // Phase 2: apply all `n_wave` commuting reflectors in one contiguous column-major
            // left-update pass, followed by AVX2+FMA unit-stride right updates.
            if n_wave > 0 {
                // 2a. Zero eliminated subdiagonals in columns `lk - 1` and record metadata.
                for q in 0..n_wave {
                    let lk = wave_lk[q];
                    let nr = wave_nr[q];
                    let col_m1 = (lk - 1) * ld_win;
                    h_win[lk + col_m1] = wave_beta[q];
                    h_win[(lk + 1) + col_m1] = zero_f;
                    if nr == 3 {
                        h_win[(lk + 2) + col_m1] = zero_f;
                        let r_lo = col_lo[lk].min(col_lo[lk + 1]).min(col_lo[lk + 2]);
                        let r_hi = col_hi[lk].max(col_hi[lk + 1]).max(col_hi[lk + 2]);
                        col_lo[lk] = r_lo;
                        col_lo[lk + 1] = r_lo;
                        col_lo[lk + 2] = r_lo;
                        col_hi[lk] = r_hi;
                        col_hi[lk + 1] = r_hi;
                        col_hi[lk + 2] = r_hi;
                        ref_meta.push(((lk as u32) << 16) | 3u32);
                        ref_meta.push(((r_lo as u32) << 16) | (r_hi as u32));
                        ref_coeffs.push(wave_w1[q]);
                        ref_coeffs.push(wave_w2[q]);
                        ref_coeffs.push(wave_tau[q]);
                    } else {
                        let r_lo = col_lo[lk].min(col_lo[lk + 1]);
                        let r_hi = col_hi[lk].max(col_hi[lk + 1]);
                        col_lo[lk] = r_lo;
                        col_lo[lk + 1] = r_lo;
                        col_hi[lk] = r_hi;
                        col_hi[lk + 1] = r_hi;
                        ref_meta.push(((lk as u32) << 16) | 2u32);
                        ref_meta.push(((r_lo as u32) << 16) | (r_hi as u32));
                        ref_coeffs.push(wave_w1[q]);
                        ref_coeffs.push(zero_f);
                        ref_coeffs.push(wave_tau[q]);
                    }
                }

                // 2b. Single contiguous column-major pass for ALL left updates in this wave.
                // `wave_lk[0] > wave_lk[1] > ... > wave_lk[n_wave - 1]` (strictly descending).
                apply_wave_left_native(
                    &mut h_win, w, ld_win, &wave_lk, &wave_nr, &wave_w1, &wave_w2, &wave_tau,
                    n_wave,
                );

                // 2c. AVX2+FMA unit-stride right updates on disjoint column triplets.
                for q in 0..n_wave {
                    let lk = wave_lk[q];
                    let nr = wave_nr[q];
                    let lr_lim = (lk + nr + 1).min(w);
                    let w1 = wave_w1[q];
                    let tau = wave_tau[q];
                    let (left_h, rest_h) = h_win.split_at_mut((lk + 1) * ld_win);
                    let h0 = &mut left_h[lk * ld_win..lk * ld_win + lr_lim];
                    if nr == 3 {
                        let (mid_h, right_h) = rest_h.split_at_mut(ld_win);
                        let h1 = &mut mid_h[..lr_lim];
                        let h2 = &mut right_h[..lr_lim];
                        hh_right3_native(h0, h1, h2, w1, wave_w2[q], tau);
                    } else {
                        let h1 = &mut rest_h[..lr_lim];
                        hh_right2_native(h0, h1, w1, tau);
                    }
                }
            }

            if w_top == ilo
                && w >= 4
                && let Some(m_new) = (0..nbm).find(|&m| b_pos[m].is_none())
            {
                let space_clear = m_new == 0
                    || match b_pos[m_new - 1] {
                        Some(pk) => pk >= ilo + 4,
                        None => false,
                    };
                if space_clear {
                    let h00 = num_traits::ToPrimitive::to_f64(&h_win[0]).unwrap_or(0.0);
                    let h10 = num_traits::ToPrimitive::to_f64(&h_win[1]).unwrap_or(0.0);
                    let h01 = num_traits::ToPrimitive::to_f64(&h_win[ld_win]).unwrap_or(0.0);
                    let h11 = num_traits::ToPrimitive::to_f64(&h_win[1 + ld_win]).unwrap_or(0.0);
                    let h21 = num_traits::ToPrimitive::to_f64(&h_win[2 + ld_win]).unwrap_or(0.0);
                    let c0 = (h00 * h00 - tr[m_new] * h00 + det[m_new]) + h01 * h10;
                    let c1 = h10 * (h00 + h11 - tr[m_new]);
                    let c2 = h10 * h21;
                    let (_, w1, w2, tau) = householder_tiny([c0, c1, c2], 3);
                    if tau != 0.0 {
                        let lr_lim = 4.min(w);
                        apply_householder_h_only(
                            w,
                            ld_win,
                            &mut h_win,
                            &mut col_lo[..w],
                            &mut col_hi[..w],
                            &mut ref_meta,
                            &mut ref_coeffs,
                            0,
                            3,
                            w1,
                            w2,
                            tau,
                            0,
                            lr_lim,
                        );
                    }
                    b_pos[m_new] = Some(ilo + 1);
                    moved_any = true;
                    window_moved = true;
                }
            }

            if !moved_any {
                break;
            }
        }

        if window_moved {
            let num_refs = ref_meta.len() / 2;
            let w4 = (w + 3) & !3;
            if num_refs > 0 {
                accumulate_bulge_u_cpu(
                    w,
                    w4,
                    &ref_meta,
                    &ref_coeffs,
                    &mut u_pad[..w4 * w4],
                    &mut strip_scratch,
                );
            }
            gpu_insert_submatrix_native(client, h_dev, ldh, w_top, w_top, w, w, ld_win, &h_win);
            if num_refs > 0 {
                let cur_u_dev = DeviceVec::<F>::from_slice(client, &u_pad[..w4 * w4]);
                gpu_apply_orth_left_dev(
                    client, ldh, h_dev, src_dev, work_dev, &cur_u_dev, w_top, w_bot, col_end,
                );
                pending_right = Some((w_top, w_bot, cur_u_dev));
            }
        }

        let min_active = b_pos[..nbm]
            .iter()
            .filter_map(|&p| p)
            .filter(|&k| k < ihi)
            .min();
        match min_active {
            Some(k_min) => {
                let next_top = k_min.saturating_sub(1).max(ilo);
                if next_top <= w_top {
                    if w_bot == ihi {
                        break;
                    }
                    w_top = (w_top + 1).min(ihi.saturating_sub(3));
                } else {
                    w_top = next_top;
                }
            }
            None => {
                if b_pos[..nbm].iter().all(|&p| p == Some(ihi)) {
                    break;
                }
                w_top = ilo;
            }
        }
    }

    if let Some((p_top, p_bot, p_u_dev)) = pending_right.take() {
        gpu_apply_orth_right_dev(
            client, n, ldh, h_dev, q_dev, src_dev, work_dev, &p_u_dev, p_top, p_bot, row_top,
        );
    }

    Ok(())
}

/// Top-level GPU-resident multi-shift Francis QR driver (`dlaqr0`) reducing an upper Hessenberg
/// matrix `h_dev` (`n x n`, `ld = ldh`, 4-aligned) to real Schur form `T` on active range
/// `ilo_root..ihi_root`, accumulating orthogonal similarity updates directly into GPU `q_dev`.
#[allow(clippy::too_many_arguments)]
fn gpu_multishift_schur<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    ldh: usize,
    h_dev: &mut DeviceVec<F>,
    mut q_dev: Option<&mut DeviceVec<F>>,
    ilo_root: usize,
    ihi_root: usize,
    want_t: bool,
    eps_conv: f64,
) -> Result<()> {
    let eps = eps_conv;
    let smlnum = f64::MIN_POSITIVE * (n as f64) / f64::EPSILON;
    let mut ihi = ihi_root;
    let mut no_deflate_sweeps = 0usize;
    let max_outer = 40 * (ihi_root - ilo_root).max(10);

    let max_w = 256usize;
    let mut src_dev = DeviceVec::<F>::uninit(client, (ldh * max_w).max(4));
    let mut work_dev = DeviceVec::<F>::uninit(client, (ldh * max_w).max(4));
    let mut tridiag_dev = DeviceVec::<F>::uninit(client, (3 * n).max(1));

    for _outer in 0..max_outer {
        if ihi <= ilo_root {
            break;
        }

        let (diag, sub, sup) = gpu_extract_tridiag(client, h_dev, &mut tridiag_dev, n, ldh)?;

        let mut ilo = ihi - 1;
        while ilo > ilo_root {
            let sub_v = sub[ilo].abs();
            if sub_v <= smlnum {
                unsafe {
                    zero_elem_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(1),
                        h_dev.as_array_arg(),
                        (ilo + (ilo - 1) * ldh) as u32,
                    );
                }
                break;
            }
            let mut tst = diag[ilo - 1].abs() + diag[ilo].abs();
            if tst == 0.0 {
                if ilo >= ilo_root + 2 {
                    tst += sub[ilo - 1].abs();
                }
                if ilo + 1 < ihi {
                    tst += sub[ilo + 1].abs();
                }
            }
            if sub_v <= (eps * tst).max(smlnum) {
                unsafe {
                    zero_elem_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(1),
                        h_dev.as_array_arg(),
                        (ilo + (ilo - 1) * ldh) as u32,
                    );
                }
                break;
            }
            ilo -= 1;
        }

        let nh = ihi - ilo;
        if nh == 1 {
            ihi -= 1;
            no_deflate_sweeps = 0;
            continue;
        }
        if nh == 2 {
            let i1 = ilo;
            let i2 = ilo + 1;
            let (a, b, c, d, _, _, _, _, cs, sn) = cpu_dlanv2(diag[i1], sup[i2], sub[i2], diag[i2]);
            let col_end = if want_t { n } else { ihi };
            let row_start = if want_t { 0 } else { ilo };
            let total_h = col_end.saturating_sub(i2 + 1) + i1.saturating_sub(row_start);
            let (cc, cd) = launch_config_1d(total_h.max(1));
            unsafe {
                apply_givens_sim_h_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    h_dev.as_array_arg(),
                    ldh as u32,
                    i1 as u32,
                    row_start as u32,
                    col_end as u32,
                    InputScalar::new(f64_to_scalar::<F>(cs), F::elem_type_native()),
                    InputScalar::new(f64_to_scalar::<F>(sn), F::elem_type_native()),
                    InputScalar::new(f64_to_scalar::<F>(a), F::elem_type_native()),
                    InputScalar::new(f64_to_scalar::<F>(b), F::elem_type_native()),
                    InputScalar::new(f64_to_scalar::<F>(c), F::elem_type_native()),
                    InputScalar::new(f64_to_scalar::<F>(d), F::elem_type_native()),
                );
            }
            if let Some(q_mat) = q_dev.as_deref_mut()
                && (cs != 1.0 || sn != 0.0)
            {
                let (cc_q, cd_q) = launch_config_1d(n);
                unsafe {
                    apply_givens_right_q_kernel::launch_unchecked::<F>(
                        client,
                        cc_q,
                        cd_q,
                        q_mat.as_array_arg(),
                        n as u32,
                        ldh as u32,
                        i1 as u32,
                        InputScalar::new(f64_to_scalar::<F>(cs), F::elem_type_native()),
                        InputScalar::new(f64_to_scalar::<F>(sn), F::elem_type_native()),
                    );
                }
            }
            ihi -= 2;
            no_deflate_sweeps = 0;
            continue;
        }

        if nh <= MULTISHIFT_MIN_NH {
            let mut h_sub = gpu_extract_submatrix_f64(client, h_dev, ldh, ilo, ilo, nh, nh)?;
            let mut u_loc = vec![0.0f64; nh * nh];
            for i in 0..nh {
                u_loc[i + i * nh] = 1.0;
            }
            let rem = dlahqr_range(
                nh,
                &mut h_sub,
                Some(&mut u_loc),
                0,
                nh,
                true,
                eps_conv,
                None,
            );
            if rem > 0 {
                return Err(LibreSparseError::NonConvergence {
                    iterations: max_outer,
                    residual_norm: h_sub[rem.saturating_sub(1) + rem.saturating_sub(2) * nh].abs(),
                });
            }
            gpu_insert_submatrix_f64(client, h_dev, ldh, ilo, ilo, nh, nh, &h_sub);
            let row_top = if want_t { 0 } else { ilo };
            let col_end = if want_t { n } else { ihi };
            gpu_apply_orth_updates(
                client,
                n,
                ldh,
                h_dev,
                q_dev.as_deref_mut(),
                &mut src_dev,
                &mut work_dev,
                ilo,
                ihi,
                row_top,
                col_end,
                &u_loc,
            );
            ihi = ilo;
            no_deflate_sweeps = 0;
            continue;
        }

        let (nw, max_ns) = choose_schur_params(nh);
        let (nd, mut sr, mut si) = gpu_aggressive_early_deflation(
            client,
            n,
            ldh,
            h_dev,
            q_dev.as_deref_mut(),
            &mut src_dev,
            &mut work_dev,
            ilo,
            ihi,
            nw,
            want_t,
            eps_conv,
        )?;

        if nd > 0 {
            ihi -= nd;
            no_deflate_sweeps = 0;
            let nibble = (nw / 6).max(4);
            if nd >= nibble || ihi <= ilo + MULTISHIFT_MIN_NH {
                continue;
            }
        } else {
            no_deflate_sweeps += 1;
            if no_deflate_sweeps.is_multiple_of(6) {
                // Exceptional Wilkinson shift sweep to break any stubborn cyclic symmetry.
                let dat1 = if no_deflate_sweeps.is_multiple_of(12) {
                    0.9567
                } else {
                    0.75
                };
                let dat2 = -0.4375;
                let s = sub[ihi - 1].abs() + sub[ihi - 2].abs();
                let aa = dat1 * s + diag[ihi - 1];
                let (_, _, _, _, wr1, wi1, wr2, wi2, _, _) = cpu_dlanv2(aa, dat2 * s, s, aa);
                gpu_multishift_qr_sweep(
                    client,
                    n,
                    ldh,
                    h_dev,
                    q_dev.as_deref_mut(),
                    &mut src_dev,
                    &mut work_dev,
                    ilo,
                    ihi,
                    &[wr1, wr2],
                    &[wi1, wi2],
                    want_t,
                )?;
                continue;
            }
        }

        let mut ns = sr.len().min(max_ns);
        if ns > 0 && si[ns - 1] > 0.0 {
            ns -= 1;
        }
        ns &= !1;
        if ns < 2 {
            let m2 = ihi - 2;
            let m1 = ihi - 1;
            let (_, _, _, _, wr1, wi1, wr2, wi2, _, _) =
                cpu_dlanv2(diag[m2], sup[m1], sub[m1], diag[m1]);
            sr = vec![wr1, wr2];
            si = vec![wi1, wi2];
            ns = 2;
        }
        gpu_multishift_qr_sweep(
            client,
            n,
            ldh,
            h_dev,
            q_dev.as_deref_mut(),
            &mut src_dev,
            &mut work_dev,
            ilo,
            ihi,
            &sr[..ns],
            &si[..ns],
            want_t,
        )?;
    }

    if ihi > ilo_root {
        let (_, sub, _) = gpu_extract_tridiag(client, h_dev, &mut tridiag_dev, n, ldh)?;
        return Err(LibreSparseError::NonConvergence {
            iterations: max_outer,
            residual_norm: sub[ihi - 1].abs(),
        });
    }

    gpu_zero_below_subdiag(client, h_dev, n, ldh);
    Ok(())
}

// ============================================================================
// Parlett-Reinsch Balancing (`gebal` / `gebak`) for `geev`
// ============================================================================

struct BalanceInfo {
    ilo: usize,
    ihi: usize,
    /// LAPACK `scale`: for `i < ilo` or `i >= ihi`, `perm[i]` stores the swapped index;
    /// for `ilo <= i < ihi`, `scale[i]` stores the exact power-of-2 diagonal scaling `D_ii`.
    perm: Vec<usize>,
    scale: Vec<f64>,
}

/// Fast GPU check (`< 0.25 ms`, `4 * n` readback) determining whether Parlett–Reinsch balancing
/// (`dgebal('B')`) is guaranteed to be the identity (`ilo = 0, ihi = n, scale = 1`).
///
/// Returns `Ok(true)` iff no row/column is isolated (`row_sum > 0 && col_sum > 0`) and no index
/// triggers a radix-2 scaling step on the first pass (with a conservative `0.96` margin in `f32`).
/// Returns `Ok(false)` whenever any permutation, scaling, or non-finite entry is detected so the
/// caller falls back to full `f64` [`cpu_gebal`].
fn gpu_try_identity_gebal<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
) -> Result<bool> {
    let n = a.nrows();
    if n <= 1 {
        return Ok(true);
    }
    let stats_dev = DeviceVec::<F>::uninit(client, 4 * n);
    let (use_plane, num_warps) = plane_reduce_params(client);
    unsafe {
        gebal_stats_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(n as u32, 1, 1),
            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
            a.as_array_arg(),
            stats_dev.as_array_arg(),
            n as u32,
            a.ld() as u32,
            REDUCE_BLOCK_SIZE as usize,
            use_plane,
            num_warps,
        );
    }
    let raw = stats_dev.to_vec(client)?;

    const RADIX: f64 = 2.0;
    let factor = if size_of::<F>() == 4 { 0.96 } else { 0.95 };
    let sfmin1 = f64::MIN_POSITIVE / f64::EPSILON;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * RADIX;
    let sfmax2 = 1.0 / sfmin2;

    for i in 0..n {
        let mut c = num_traits::ToPrimitive::to_f64(&raw[i]).unwrap_or(0.0);
        let mut r = num_traits::ToPrimitive::to_f64(&raw[n + i]).unwrap_or(0.0);
        let mut ca = num_traits::ToPrimitive::to_f64(&raw[2 * n + i]).unwrap_or(0.0);
        let mut ra = num_traits::ToPrimitive::to_f64(&raw[3 * n + i]).unwrap_or(0.0);
        if !c.is_finite() || !r.is_finite() || !ca.is_finite() || !ra.is_finite() {
            return Ok(false);
        }
        if c == 0.0 || r == 0.0 {
            // Isolated row or column -> needs permutation in `cpu_gebal`.
            return Ok(false);
        }
        let mut g = r / RADIX;
        let mut f = 1.0f64;
        let s = c + r;
        while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
            f *= RADIX;
            c *= RADIX;
            ca *= RADIX;
            r /= RADIX;
            g /= RADIX;
            ra /= RADIX;
        }
        g = c / RADIX;
        while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
            f /= RADIX;
            c /= RADIX;
            g /= RADIX;
            ca /= RADIX;
            r *= RADIX;
            ra *= RADIX;
        }
        if f != 1.0
            && c + r < factor * s
            && !(f < 1.0 && f <= sfmin1)
            && !(f > 1.0 && 1.0 >= sfmax1 / f)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Parlett-Reinsch balancing (`dgebal('B')`): isolates trivial eigenvalues via permutations into
/// `0..ilo` and `ihi..n`, then balances `ilo..ihi` via exact power-of-2 diagonal similarity
/// $B = D^{-1} P^T A P D$.
fn cpu_gebal(n: usize, a: &mut [f64]) -> BalanceInfo {
    let mut ilo = 0usize;
    let mut ihi = n;
    let mut perm = vec![0usize; n];
    let mut scale = vec![1.0f64; n];

    let swap_rc = |mat: &mut [f64], j1: usize, j2: usize| {
        if j1 == j2 {
            return;
        }
        // Swap columns j1 and j2 (rows 0..n).
        for r in 0..n {
            mat.swap(r + j1 * n, r + j2 * n);
        }
        // Swap rows j1 and j2 (cols 0..n).
        for c in 0..n {
            mat.swap(j1 + c * n, j2 + c * n);
        }
    };

    // 1. Search for rows isolating an eigenvalue and push them to the bottom (`ihi - 1`).
    'outer_row: loop {
        for r in (ilo..ihi).rev() {
            let mut isolated = true;
            for c in ilo..ihi {
                if c != r && a[r + c * n] != 0.0 {
                    isolated = false;
                    break;
                }
            }
            if isolated {
                let target = ihi - 1;
                swap_rc(a, r, target);
                perm[target] = r;
                ihi -= 1;
                if ihi == ilo {
                    break 'outer_row;
                }
                continue 'outer_row;
            }
        }
        break;
    }

    // 2. Search for columns isolating an eigenvalue and push them to the top (`ilo`).
    'outer_col: loop {
        let lo0 = ilo;
        for c in lo0..ihi {
            let mut isolated = true;
            for r in lo0..ihi {
                if r != c && a[r + c * n] != 0.0 {
                    isolated = false;
                    break;
                }
            }
            if isolated {
                let target = ilo;
                swap_rc(a, c, target);
                perm[target] = c;
                ilo += 1;
                if ilo == ihi {
                    break 'outer_col;
                }
                continue 'outer_col;
            }
        }
        break;
    }

    // 3. Exact radix-2 diagonal scaling on `ilo..ihi`.
    const RADIX: f64 = 2.0;
    const FACTOR: f64 = 0.95;
    let sfmin1 = f64::MIN_POSITIVE / f64::EPSILON;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * RADIX;
    let sfmax2 = 1.0 / sfmin2;

    for _ in 0..40 {
        let mut converged = true;
        for i in ilo..ihi {
            let mut c = 0.0f64;
            let mut r = 0.0f64;
            let mut ca = 0.0f64;
            let mut ra = 0.0f64;
            for j in ilo..ihi {
                if j != i {
                    let av_c = a[j + i * n].abs();
                    let av_r = a[i + j * n].abs();
                    c += av_c;
                    r += av_r;
                    ca = ca.max(av_c);
                    ra = ra.max(av_r);
                }
            }
            if c == 0.0 || r == 0.0 {
                continue;
            }
            let mut g = r / RADIX;
            let mut f = 1.0f64;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f *= RADIX;
                c *= RADIX;
                ca *= RADIX;
                r /= RADIX;
                g /= RADIX;
                ra /= RADIX;
            }
            g = c / RADIX;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
                f /= RADIX;
                c /= RADIX;
                g /= RADIX;
                ca /= RADIX;
                r *= RADIX;
                ra *= RADIX;
            }
            if c + r >= FACTOR * s {
                continue;
            }
            if f < 1.0 && scale[i] < 1.0 && f * scale[i] <= sfmin1 {
                continue;
            }
            if f > 1.0 && scale[i] > 1.0 && scale[i] >= sfmax1 / f {
                continue;
            }
            let g_inv = 1.0 / f;
            scale[i] *= f;
            converged = false;
            // Row i *= 1/f (cols ilo..n), Col i *= f (rows 0..ihi).
            for j in ilo..n {
                a[i + j * n] *= g_inv;
            }
            for j in 0..ihi {
                a[j + i * n] *= f;
            }
        }
        if converged {
            break;
        }
    }

    BalanceInfo {
        ilo,
        ihi,
        perm,
        scale,
    }
}

/// Undo Parlett-Reinsch balancing (`dgebak`) on eigenvector matrix `V` (`n x n`) and renormalize
/// columns (respecting LAPACK real/imag complex conjugate pairs `(k, k+1)`).
fn cpu_gebak_and_normalize(
    n: usize,
    v: &mut [f64],
    eigs_im: &[f64],
    bal: &BalanceInfo,
    is_left: bool,
) {
    // 1. Undo diagonal scaling on rows `ilo..ihi`.
    for i in bal.ilo..bal.ihi {
        let s = if is_left {
            1.0 / bal.scale[i]
        } else {
            bal.scale[i]
        };
        if s != 1.0 {
            for c in 0..n {
                v[i + c * n] *= s;
            }
        }
    }
    // 2. Undo column isolation swaps (`ilo - 1` down to `0`).
    for i in (0..bal.ilo).rev() {
        let k = bal.perm[i];
        if k != i {
            for c in 0..n {
                v.swap(i + c * n, k + c * n);
            }
        }
    }
    // 3. Undo row isolation swaps (`ihi` up to `n - 1`).
    for (i, &k) in bal.perm.iter().enumerate().take(n).skip(bal.ihi) {
        if k != i {
            for c in 0..n {
                v.swap(i + c * n, k + c * n);
            }
        }
    }
    // 4. Normalize each eigenvector (unit Euclidean norm, complex pairs jointly normalized).
    let mut k = 0usize;
    while k < n {
        if k + 1 < n && eigs_im[k] > 0.0 {
            let mut nsq = 0.0f64;
            for r in 0..n {
                let vr = v[r + k * n];
                let vi = v[r + (k + 1) * n];
                nsq += vr * vr + vi * vi;
            }
            let norm = nsq.sqrt();
            if norm > 0.0 {
                let inv = 1.0 / norm;
                for r in 0..n {
                    v[r + k * n] *= inv;
                    v[r + (k + 1) * n] *= inv;
                }
            }
            k += 2;
        } else {
            let mut nsq = 0.0f64;
            for r in 0..n {
                let vr = v[r + k * n];
                nsq += vr * vr;
            }
            let norm = nsq.sqrt();
            if norm > 0.0 {
                let inv = 1.0 / norm;
                for r in 0..n {
                    v[r + k * n] *= inv;
                }
            }
            k += 1;
        }
    }
}

// ============================================================================
// Parallel Real-Schur Right & Left Eigenvectors (`dtrevc3`)
// ============================================================================

/// Tiny `dim x dim` (`dim <= 4`) linear system solver with complete pivoting and safe overflow
/// scaling (matching `dlaln2`).
fn solve_tiny_sys(dim: usize, mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> ([f64; 4], f64) {
    let mut max_a = 0.0f64;
    for row in a.iter().take(dim) {
        for &v in row.iter().take(dim) {
            max_a = max_a.max(v.abs());
        }
    }
    let tiny = (f64::EPSILON * max_a).max(1.0e-300);

    for k in 0..dim {
        let mut piv_r = k;
        let mut piv_val = a[k][k].abs();
        for (r, row) in a.iter().enumerate().take(dim).skip(k + 1) {
            if row[k].abs() > piv_val {
                piv_val = row[k].abs();
                piv_r = r;
            }
        }
        if piv_r != k {
            a.swap(k, piv_r);
            b.swap(k, piv_r);
        }
        if a[k][k].abs() < tiny {
            a[k][k] = tiny.copysign(a[k][k]);
        }
        let inv = 1.0 / a[k][k];
        for r in (k + 1)..dim {
            let f = a[r][k] * inv;
            a[r][k] = 0.0;
            let pivot_row = a[k];
            for (arc, &akc) in a[r][..dim].iter_mut().zip(&pivot_row[..dim]).skip(k + 1) {
                *arc -= f * akc;
            }
            b[r] -= f * b[k];
        }
    }

    let mut x = [0.0f64; 4];
    let mut scale = 1.0f64;
    for k in (0..dim).rev() {
        let mut rhs = b[k];
        for c in (k + 1)..dim {
            rhs -= a[k][c] * x[c];
        }
        let val = rhs / a[k][k];
        if val.abs() > 1.0e100 {
            let sc = 1.0 / val.abs();
            for xi in x.iter_mut().take(dim) {
                *xi *= sc;
            }
            for bi in b.iter_mut().take(dim) {
                *bi *= sc;
            }
            scale *= sc;
            x[k] = val * sc;
        } else {
            x[k] = val;
        }
    }
    (x, scale)
}

/// Identify all `1x1` and `2x2` Schur block starts for an `n x n` real Schur matrix `s`.
fn schur_block_starts(n: usize, s: &[f64]) -> (Vec<bool>, Vec<(usize, bool)>) {
    let mut is_2x2_first = vec![false; n];
    let mut blocks = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if i + 1 < n && s[(i + 1) + i * n] != 0.0 {
            is_2x2_first[i] = true;
            blocks.push((i, true));
            i += 2;
        } else {
            blocks.push((i, false));
            i += 1;
        }
    }
    (is_2x2_first, blocks)
}

/// Partition Schur eigenvalue blocks into up to `max_threads` contiguous column ranges with
/// approximately equal quadratic triangular-solve work (`O(k^2)` for right, `O((n - k)^2)` for left).
fn partition_schur_blocks_by_work(
    blocks: &[(usize, bool)],
    n: usize,
    max_threads: usize,
    is_right: bool,
) -> Vec<usize> {
    let mut split_points = Vec::with_capacity(max_threads + 1);
    split_points.push(0usize);
    if max_threads <= 1 || blocks.is_empty() {
        split_points.push(n);
        return split_points;
    }
    let block_work = |k: usize, is_2x2: bool| -> u64 {
        let len = if is_right { k + 1 } else { n - k } as u64;
        let mult = if is_2x2 { 2u64 } else { 1u64 };
        len * len * mult + 16
    };
    let total_work: u64 = blocks
        .iter()
        .map(|&(k, is_2x2)| block_work(k, is_2x2))
        .sum();
    let mut acc = 0u64;
    let mut next_t = 1usize;
    for &(k, is_2x2) in blocks {
        if next_t < max_threads && acc * (max_threads as u64) >= total_work * (next_t as u64) {
            if k > *split_points.last().unwrap() {
                split_points.push(k);
            }
            while next_t < max_threads && acc * (max_threads as u64) >= total_work * (next_t as u64)
            {
                next_t += 1;
            }
        }
        acc += block_work(k, is_2x2);
    }
    if *split_points.last().unwrap() < n {
        split_points.push(n);
    }
    split_points
}

/// Compute right eigenvectors of an `n x n` real Schur matrix `s` (`T Y_R = Y_R \Lambda`),
/// parallelized across independent eigenvalue blocks via `std::thread::scope`.
///
/// Uses column-oriented unit-stride AXPY updates on column-major `s` (avoiding stride-`n`
/// L1 cache aliasing) and `k^2`-balanced thread partitioning with reused thread-local scratch.
fn cpu_schur_right_eigenvectors_parallel(n: usize, s: &[f64]) -> Vec<f64> {
    let mut vecs = vec![0.0f64; n * n];
    if n == 0 {
        return vecs;
    }
    let mut s_norm = 0.0f64;
    for &v in s.iter().take(n * n) {
        s_norm = s_norm.max(v.abs());
    }
    let tiny = (f64::EPSILON * s_norm).max(1.0e-300);
    let (is_2x2_first, blocks) = schur_block_starts(n, s);

    let compute_block = |k: usize,
                         is_2x2: bool,
                         out: &mut [f64],
                         xr: &mut [f64],
                         xi: &mut [f64],
                         rhs_r: &mut [f64],
                         rhs_i: &mut [f64]| {
        if !is_2x2 {
            let lam = s[k + k * n];
            xr[k] = 1.0;
            let col_k = &s[k * n..k * n + k];
            for r in 0..k {
                rhs_r[r] = -col_k[r];
            }
            let mut i = k;
            while i > 0 {
                if i >= 2 && is_2x2_first[i - 2] {
                    let r0 = i - 2;
                    let r1 = i - 1;
                    let mut sys = [[0.0f64; 4]; 4];
                    sys[0][0] = s[r0 + r0 * n] - lam;
                    sys[0][1] = s[r0 + r1 * n];
                    sys[1][0] = s[r1 + r0 * n];
                    sys[1][1] = s[r1 + r1 * n] - lam;
                    let (sol, sc) = solve_tiny_sys(2, sys, [rhs_r[r0], rhs_r[r1], 0.0, 0.0]);
                    if sc != 1.0 {
                        for xm in &mut xr[i..=k] {
                            *xm *= sc;
                        }
                        for rv in &mut rhs_r[..r0] {
                            *rv *= sc;
                        }
                    }
                    let s0 = sol[0];
                    let s1 = sol[1];
                    xr[r0] = s0;
                    xr[r1] = s1;
                    if r0 > 0 && (s0 != 0.0 || s1 != 0.0) {
                        let col0 = &s[r0 * n..r0 * n + r0];
                        let col1 = &s[r1 * n..r1 * n + r0];
                        for r in 0..r0 {
                            rhs_r[r] -= col0[r] * s0 + col1[r] * s1;
                        }
                    }
                    i -= 2;
                } else {
                    let r0 = i - 1;
                    let mut diag = s[r0 + r0 * n] - lam;
                    if diag.abs() < tiny {
                        diag = tiny.copysign(diag);
                    }
                    let mut val = rhs_r[r0] / diag;
                    if val.abs() > 1.0e100 {
                        let sc = 1.0 / val.abs();
                        for xm in &mut xr[i..=k] {
                            *xm *= sc;
                        }
                        for rv in &mut rhs_r[..r0] {
                            *rv *= sc;
                        }
                        val *= sc;
                    }
                    xr[r0] = val;
                    if r0 > 0 && val != 0.0 {
                        let col0 = &s[r0 * n..r0 * n + r0];
                        for r in 0..r0 {
                            rhs_r[r] -= col0[r] * val;
                        }
                    }
                    i -= 1;
                }
            }
            let norm = xr[..=k].iter().map(|v| v * v).sum::<f64>().sqrt();
            let inv = if norm > 0.0 { 1.0 / norm } else { 1.0 };
            for r in 0..=k {
                out[r] = xr[r] * inv;
            }
        } else {
            let a = s[k + k * n];
            let b = s[k + (k + 1) * n];
            let c = s[(k + 1) + k * n];
            let d = s[(k + 1) + (k + 1) * n];
            let alpha = 0.5 * (a + d);
            let disc = 0.25 * (a - d) * (a - d) + b * c;
            let beta = if disc < 0.0 { (-disc).sqrt() } else { 0.0 };

            if b.abs() >= c.abs() {
                xr[k] = b;
                xi[k] = 0.0;
                xr[k + 1] = alpha - a;
                xi[k + 1] = beta;
            } else {
                xr[k] = alpha - d;
                xi[k] = beta;
                xr[k + 1] = c;
                xi[k + 1] = 0.0;
            }

            let col_k = &s[k * n..k * n + k];
            let col_k1 = &s[(k + 1) * n..(k + 1) * n + k];
            let xrk = xr[k];
            let xrk1 = xr[k + 1];
            let xik = xi[k];
            let xik1 = xi[k + 1];
            for r in 0..k {
                let sk = col_k[r];
                let sk1 = col_k1[r];
                rhs_r[r] = -(sk * xrk + sk1 * xrk1);
                rhs_i[r] = -(sk * xik + sk1 * xik1);
            }

            let mut i = k;
            while i > 0 {
                if i >= 2 && is_2x2_first[i - 2] {
                    let r0 = i - 2;
                    let r1 = i - 1;
                    let rhs = [rhs_r[r0], rhs_r[r1], rhs_i[r0], rhs_i[r1]];
                    let t00 = s[r0 + r0 * n] - alpha;
                    let t01 = s[r0 + r1 * n];
                    let t10 = s[r1 + r0 * n];
                    let t11 = s[r1 + r1 * n] - alpha;
                    let sys = [
                        [t00, t01, beta, 0.0],
                        [t10, t11, 0.0, beta],
                        [-beta, 0.0, t00, t01],
                        [0.0, -beta, t10, t11],
                    ];
                    let (sol, sc) = solve_tiny_sys(4, sys, rhs);
                    if sc != 1.0 {
                        for m in i..=(k + 1) {
                            xr[m] *= sc;
                            xi[m] *= sc;
                        }
                        for r in 0..r0 {
                            rhs_r[r] *= sc;
                            rhs_i[r] *= sc;
                        }
                    }
                    let sr0 = sol[0];
                    let sr1 = sol[1];
                    let si0 = sol[2];
                    let si1 = sol[3];
                    xr[r0] = sr0;
                    xr[r1] = sr1;
                    xi[r0] = si0;
                    xi[r1] = si1;
                    if r0 > 0 {
                        let col0 = &s[r0 * n..r0 * n + r0];
                        let col1 = &s[r1 * n..r1 * n + r0];
                        for r in 0..r0 {
                            let c0 = col0[r];
                            let c1 = col1[r];
                            rhs_r[r] -= c0 * sr0 + c1 * sr1;
                            rhs_i[r] -= c0 * si0 + c1 * si1;
                        }
                    }
                    i -= 2;
                } else {
                    let r0 = i - 1;
                    let dr = s[r0 + r0 * n] - alpha;
                    let di = -beta;
                    let mut denom = dr * dr + di * di;
                    if denom < tiny * tiny {
                        denom = tiny * tiny;
                    }
                    let rr = rhs_r[r0];
                    let ri = rhs_i[r0];
                    let mut vr = (rr * dr + ri * di) / denom;
                    let mut vi = (ri * dr - rr * di) / denom;
                    let mag = vr.hypot(vi);
                    if mag > 1.0e100 {
                        let sc = 1.0 / mag;
                        for m in i..=(k + 1) {
                            xr[m] *= sc;
                            xi[m] *= sc;
                        }
                        for r in 0..r0 {
                            rhs_r[r] *= sc;
                            rhs_i[r] *= sc;
                        }
                        vr *= sc;
                        vi *= sc;
                    }
                    xr[r0] = vr;
                    xi[r0] = vi;
                    if r0 > 0 && (vr != 0.0 || vi != 0.0) {
                        let col0 = &s[r0 * n..r0 * n + r0];
                        for r in 0..r0 {
                            let c0 = col0[r];
                            rhs_r[r] -= c0 * vr;
                            rhs_i[r] -= c0 * vi;
                        }
                    }
                    i -= 1;
                }
            }

            let norm = (xr[..=(k + 1)].iter().map(|v| v * v).sum::<f64>()
                + xi[..=(k + 1)].iter().map(|v| v * v).sum::<f64>())
            .sqrt();
            let inv = if norm > 0.0 { 1.0 / norm } else { 1.0 };
            for r in 0..=(k + 1) {
                out[r] = xr[r] * inv;
                out[n + r] = xi[r] * inv;
            }
        }
    };

    if n < 96 {
        let mut xr = vec![0.0f64; n];
        let mut xi = vec![0.0f64; n];
        let mut rhs_r = vec![0.0f64; n];
        let mut rhs_i = vec![0.0f64; n];
        for &(k, is_2x2) in &blocks {
            let cols = if is_2x2 { 2 } else { 1 };
            compute_block(
                k,
                is_2x2,
                &mut vecs[k * n..(k + cols) * n],
                &mut xr,
                &mut xi,
                &mut rhs_r,
                &mut rhs_i,
            );
        }
        return vecs;
    }

    let max_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16);
    let split_points = partition_schur_blocks_by_work(&blocks, n, max_threads, true);

    std::thread::scope(|scope| {
        let mut rest = &mut vecs[..];
        let mut prev_col = 0usize;
        for &end_col in split_points.iter().skip(1) {
            let (chunk, next_rest) = rest.split_at_mut((end_col - prev_col) * n);
            rest = next_rest;
            let start_col = prev_col;
            let blocks_ref = &blocks;
            let cb = &compute_block;
            scope.spawn(move || {
                let mut xr = vec![0.0f64; n];
                let mut xi = vec![0.0f64; n];
                let mut rhs_r = vec![0.0f64; n];
                let mut rhs_i = vec![0.0f64; n];
                for &(k, is_2x2) in blocks_ref {
                    if k >= start_col && k < end_col {
                        let cols = if is_2x2 { 2 } else { 1 };
                        let local = k - start_col;
                        cb(
                            k,
                            is_2x2,
                            &mut chunk[local * n..(local + cols) * n],
                            &mut xr,
                            &mut xi,
                            &mut rhs_r,
                            &mut rhs_i,
                        );
                    }
                }
            });
            prev_col = end_col;
        }
    });

    vecs
}

/// Compute left eigenvectors of an `n x n` real Schur matrix `s` ($y_L^H T = \lambda y_L^H$,
/// equivalently $T^T y_L = \bar{\lambda} y_L$), parallelized across eigenvalue blocks.
fn cpu_schur_left_eigenvectors_parallel(n: usize, s: &[f64]) -> Vec<f64> {
    let mut vecs = vec![0.0f64; n * n];
    if n == 0 {
        return vecs;
    }
    let mut s_norm = 0.0f64;
    for &v in s.iter().take(n * n) {
        s_norm = s_norm.max(v.abs());
    }
    let tiny = (f64::EPSILON * s_norm).max(1.0e-300);
    let (is_2x2_first, blocks) = schur_block_starts(n, s);

    // Note: in `s`, `s[r + c * n]` is T_{r,c}, so `(T^T)_{r,c} = s[c + r * n]` (unit-stride in `c`).
    let compute_block =
        |k: usize, is_2x2: bool, out: &mut [f64], ur: &mut [f64], ui: &mut [f64]| {
            if !is_2x2 {
                let lam = s[k + k * n];
                ur[k] = 1.0;
                let mut i = k + 1;
                while i < n {
                    if is_2x2_first[i] {
                        // 2x2 diagonal block of T^T at rows/cols (i, i+1):
                        // [T_{i,i} - lam,   T_{i+1,i}    ] [x_i  ] = -[sum_{m=k..i} T_{m,i}   x_m]
                        // [T_{i,i+1},       T_{i+1,i+1}-lam] [x_{i+1}]   [sum_{m=k..i} T_{m,i+1} x_m]
                        let r0 = i;
                        let r1 = i + 1;
                        let col0 = &s[r0 * n + k..r0 * n + i];
                        let col1 = &s[r1 * n + k..r1 * n + i];
                        let xk = &ur[k..i];
                        let mut rhs0 = 0.0f64;
                        let mut rhs1 = 0.0f64;
                        for idx in 0..xk.len() {
                            let xm = xk[idx];
                            rhs0 -= col0[idx] * xm;
                            rhs1 -= col1[idx] * xm;
                        }
                        let mut sys = [[0.0f64; 4]; 4];
                        sys[0][0] = s[r0 + r0 * n] - lam;
                        sys[0][1] = s[r1 + r0 * n];
                        sys[1][0] = s[r0 + r1 * n];
                        sys[1][1] = s[r1 + r1 * n] - lam;
                        let (sol, sc) = solve_tiny_sys(2, sys, [rhs0, rhs1, 0.0, 0.0]);
                        if sc != 1.0 {
                            for xm in &mut ur[k..i] {
                                *xm *= sc;
                            }
                        }
                        ur[r0] = sol[0];
                        ur[r1] = sol[1];
                        i += 2;
                    } else {
                        let r0 = i;
                        let col0 = &s[r0 * n + k..r0 * n + i];
                        let xk = &ur[k..i];
                        let mut rhs = 0.0f64;
                        for idx in 0..xk.len() {
                            rhs -= col0[idx] * xk[idx];
                        }
                        let mut diag = s[r0 + r0 * n] - lam;
                        if diag.abs() < tiny {
                            diag = tiny.copysign(diag);
                        }
                        let val = rhs / diag;
                        if val.abs() > 1.0e100 {
                            let sc = 1.0 / val.abs();
                            for xm in &mut ur[k..i] {
                                *xm *= sc;
                            }
                            ur[r0] = val * sc;
                        } else {
                            ur[r0] = val;
                        }
                        i += 1;
                    }
                }
                let norm = ur[k..n].iter().map(|v| v * v).sum::<f64>().sqrt();
                let inv = if norm > 0.0 { 1.0 / norm } else { 1.0 };
                for r in k..n {
                    out[r] = ur[r] * inv;
                }
            } else {
                // Complex conjugate pair at (k, k+1): lambda = alpha + i*beta (beta > 0).
                // Left eigenvector y_L = ur + i*ui satisfies T^T (ur + i*ui) = (alpha - i*beta)(ur + i*ui):
                //   (T^T - alpha I) ur - beta ui = 0   =>  (T^T - alpha I) ur - beta ui = rhs_r
                //    beta ur + (T^T - alpha I) ui = 0  =>   beta ur + (T^T - alpha I) ui = rhs_i
                let a = s[k + k * n];
                let b = s[k + (k + 1) * n];
                let c = s[(k + 1) + k * n];
                let d = s[(k + 1) + (k + 1) * n];
                let alpha = 0.5 * (a + d);
                let disc = 0.25 * (a - d) * (a - d) + b * c;
                let beta = if disc < 0.0 { (-disc).sqrt() } else { 0.0 };

                // Solve 2x2 block: [a - alpha, c; b, d - alpha] (ur + i*ui) = -i*beta (ur + i*ui)
                // Row 0: (a - alpha + i*beta) u0 + c u1 = 0
                // Row 1: b u0 + (d - alpha + i*beta) u1 = 0
                if c.abs() >= b.abs() {
                    // Choose u0 = c, u1 = -(a - alpha) - i*beta = (alpha - a) - i*beta
                    ur[k] = c;
                    ui[k] = 0.0;
                    ur[k + 1] = alpha - a;
                    ui[k + 1] = -beta;
                } else {
                    // Choose u1 = b, u0 = (alpha - d) - i*beta
                    ur[k] = alpha - d;
                    ui[k] = -beta;
                    ur[k + 1] = b;
                    ui[k + 1] = 0.0;
                }

                let mut i = k + 2;
                while i < n {
                    if is_2x2_first[i] {
                        let r0 = i;
                        let r1 = i + 1;
                        let col0 = &s[r0 * n + k..r0 * n + i];
                        let col1 = &s[r1 * n + k..r1 * n + i];
                        let urk = &ur[k..i];
                        let uik = &ui[k..i];
                        let mut rhs = [0.0f64; 4];
                        for idx in 0..urk.len() {
                            let s0 = col0[idx];
                            let s1 = col1[idx];
                            let vr = urk[idx];
                            let vi = uik[idx];
                            rhs[0] -= s0 * vr;
                            rhs[1] -= s1 * vr;
                            rhs[2] -= s0 * vi;
                            rhs[3] -= s1 * vi;
                        }
                        let t00 = s[r0 + r0 * n] - alpha;
                        let t01 = s[r1 + r0 * n];
                        let t10 = s[r0 + r1 * n];
                        let t11 = s[r1 + r1 * n] - alpha;
                        // (T^T - alpha I) ur - beta ui = rhs_r
                        //  beta ur + (T^T - alpha I) ui = rhs_i
                        let sys = [
                            [t00, t01, -beta, 0.0],
                            [t10, t11, 0.0, -beta],
                            [beta, 0.0, t00, t01],
                            [0.0, beta, t10, t11],
                        ];
                        let (sol, sc) = solve_tiny_sys(4, sys, rhs);
                        if sc != 1.0 {
                            for m in k..i {
                                ur[m] *= sc;
                                ui[m] *= sc;
                            }
                        }
                        ur[r0] = sol[0];
                        ur[r1] = sol[1];
                        ui[r0] = sol[2];
                        ui[r1] = sol[3];
                        i += 2;
                    } else {
                        // ((T_{ii} - alpha) + i*beta) * (ur + i*ui) = rhs_r + i*rhs_i
                        let r0 = i;
                        let col0 = &s[r0 * n + k..r0 * n + i];
                        let urk = &ur[k..i];
                        let uik = &ui[k..i];
                        let mut rhs_r = 0.0f64;
                        let mut rhs_i = 0.0f64;
                        for idx in 0..urk.len() {
                            let s0 = col0[idx];
                            rhs_r -= s0 * urk[idx];
                            rhs_i -= s0 * uik[idx];
                        }
                        let dr = s[r0 + r0 * n] - alpha;
                        let di = beta;
                        let mut denom = dr * dr + di * di;
                        if denom < tiny * tiny {
                            denom = tiny * tiny;
                        }
                        let vr = (rhs_r * dr + rhs_i * di) / denom;
                        let vi = (rhs_i * dr - rhs_r * di) / denom;
                        let mag = vr.hypot(vi);
                        if mag > 1.0e100 {
                            let sc = 1.0 / mag;
                            for m in k..i {
                                ur[m] *= sc;
                                ui[m] *= sc;
                            }
                            ur[r0] = vr * sc;
                            ui[r0] = vi * sc;
                        } else {
                            ur[r0] = vr;
                            ui[r0] = vi;
                        }
                        i += 1;
                    }
                }

                let norm = (ur[k..n].iter().map(|v| v * v).sum::<f64>()
                    + ui[k..n].iter().map(|v| v * v).sum::<f64>())
                .sqrt();
                let inv = if norm > 0.0 { 1.0 / norm } else { 1.0 };
                for r in k..n {
                    out[r] = ur[r] * inv;
                    out[n + r] = ui[r] * inv;
                }
            }
        };

    if n < 96 {
        let mut ur = vec![0.0f64; n];
        let mut ui = vec![0.0f64; n];
        for &(k, is_2x2) in &blocks {
            let cols = if is_2x2 { 2 } else { 1 };
            compute_block(
                k,
                is_2x2,
                &mut vecs[k * n..(k + cols) * n],
                &mut ur,
                &mut ui,
            );
        }
        return vecs;
    }

    let max_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(16);
    let split_points = partition_schur_blocks_by_work(&blocks, n, max_threads, false);

    std::thread::scope(|scope| {
        let mut rest = &mut vecs[..];
        let mut prev_col = 0usize;
        for &end_col in split_points.iter().skip(1) {
            let (chunk, next_rest) = rest.split_at_mut((end_col - prev_col) * n);
            rest = next_rest;
            let start_col = prev_col;
            let blocks_ref = &blocks;
            let cb = &compute_block;
            scope.spawn(move || {
                let mut ur = vec![0.0f64; n];
                let mut ui = vec![0.0f64; n];
                for &(k, is_2x2) in blocks_ref {
                    if k >= start_col && k < end_col {
                        let cols = if is_2x2 { 2 } else { 1 };
                        let local = k - start_col;
                        cb(
                            k,
                            is_2x2,
                            &mut chunk[local * n..(local + cols) * n],
                            &mut ur,
                            &mut ui,
                        );
                    }
                }
            });
            prev_col = end_col;
        }
    });

    vecs
}

/// Blocked CPU Householder Hessenberg reduction (`dlahr2`, panel width `NB = 32`) on active
/// submatrix `ilo..ihi` of `h` (`n x n`), optionally forming the orthogonal matrix `q` (`n x n`,
/// initialized to identity) via backward compact-WY accumulation (`dorghr`).
fn cpu_hessenberg_range(n: usize, h: &mut [f64], q: Option<&mut [f64]>, ilo: usize, ihi: usize) {
    if ihi <= ilo + 2 {
        return;
    }
    const NB: usize = 32;
    type HessPanel = (usize, usize, usize, Vec<f64>, Vec<f64>);
    let mut panels: Vec<HessPanel> = Vec::new();
    let save_q = q.is_some();

    let mut y = vec![0.0f64; ihi * NB];
    let mut w = vec![0.0f64; ihi * NB];
    let mut tv = [0.0f64; NB];
    let mut z = [0.0f64; NB];
    let mut z2 = [0.0f64; NB];
    let mut d = [0.0f64; NB];

    let mut k0 = ilo;
    while k0 + 2 < ihi {
        let jb = (ihi - 2 - k0).min(NB);
        let m_v = ihi - k0 - 1;
        let mut v_mat = vec![0.0f64; m_v * jb];
        let mut t_mat = vec![0.0f64; jb * jb];

        for j in 0..jb {
            let k = k0 + j;
            let h_col_off = k * n;

            // 1. Update column `k` of `H` with previously accumulated reflectors `0..j`.
            if j > 0 {
                // Right update on rows `0..ihi`: H[0..ihi, k] -= Y[:, 0..j] * (T[0..j, 0..j] * V[j-1, 0..j]^T).
                for p in 0..j {
                    let mut s = 0.0f64;
                    for qq in p..j {
                        s += t_mat[p + qq * jb] * v_mat[(j - 1) + qq * m_v];
                    }
                    tv[p] = s;
                }
                let h_col = &mut h[h_col_off..h_col_off + ihi];
                let mut p = 0usize;
                while p + 4 <= j {
                    let s0 = tv[p];
                    let s1 = tv[p + 1];
                    let s2 = tv[p + 2];
                    let s3 = tv[p + 3];
                    let y0 = &y[p * ihi..(p + 1) * ihi];
                    let y1 = &y[(p + 1) * ihi..(p + 2) * ihi];
                    let y2 = &y[(p + 2) * ihi..(p + 3) * ihi];
                    let y3 = &y[(p + 3) * ihi..(p + 4) * ihi];
                    for i in 0..ihi {
                        h_col[i] -= y0[i] * s0 + y1[i] * s1 + y2[i] * s2 + y3[i] * s3;
                    }
                    p += 4;
                }
                while p < j {
                    let sp = tv[p];
                    if sp != 0.0 {
                        let yp = &y[p * ihi..(p + 1) * ihi];
                        for i in 0..ihi {
                            h_col[i] -= yp[i] * sp;
                        }
                    }
                    p += 1;
                }

                // Left update on rows `k0+1..ihi`: H[k0+1..ihi, k] -= V * (T^T * (V^T * H[k0+1..ihi, k])).
                let h_sub = &mut h[h_col_off + (k0 + 1)..h_col_off + ihi];
                for p in 0..j {
                    let vp = &v_mat[p * m_v..(p + 1) * m_v];
                    let mut dot = 0.0f64;
                    for r in p..m_v {
                        dot += vp[r] * h_sub[r];
                    }
                    z[p] = dot;
                }
                for p in 0..j {
                    let mut s = 0.0f64;
                    for qq in 0..=p {
                        s += t_mat[qq + p * jb] * z[qq];
                    }
                    z2[p] = s;
                }
                for p in 0..j {
                    let sp = z2[p];
                    if sp != 0.0 {
                        let vp = &v_mat[p * m_v..(p + 1) * m_v];
                        for r in p..m_v {
                            h_sub[r] -= vp[r] * sp;
                        }
                    }
                }
            }

            // 2. Compute Householder reflector for `H[(k0+1+j)..ihi, k]`.
            let h_sub = &mut h[h_col_off + (k0 + 1)..h_col_off + ihi];
            let vj = &mut v_mat[j * m_v..(j + 1) * m_v];
            let mut max_abs = 0.0f64;
            for &val in &h_sub[j..m_v] {
                max_abs = max_abs.max(val.abs());
            }
            let tau_j = if max_abs == 0.0 {
                vj[j] = 1.0;
                0.0
            } else {
                let inv_s = 1.0 / max_abs;
                let mut tail_sq = 0.0f64;
                for &val in &h_sub[(j + 1)..m_v] {
                    let x = val * inv_s;
                    tail_sq += x * x;
                }
                if tail_sq == 0.0 {
                    vj[j] = 1.0;
                    0.0
                } else {
                    let head = h_sub[j];
                    let hs = head * inv_s;
                    let norm = (hs * hs + tail_sq).sqrt() * max_abs;
                    let beta = if head >= 0.0 { -norm } else { norm };
                    let alpha = head - beta;
                    vj[j] = 1.0;
                    let mut v_sq = 1.0f64;
                    for r in (j + 1)..m_v {
                        let vr = h_sub[r] / alpha;
                        vj[r] = vr;
                        v_sq += vr * vr;
                        h_sub[r] = 0.0;
                    }
                    h_sub[j] = beta;
                    2.0 / v_sq
                }
            };

            // 3. Update column `j` of upper-triangular compact-WY factor `T`.
            t_mat[j + j * jb] = tau_j;
            if tau_j != 0.0 && j > 0 {
                for p in 0..j {
                    let vp = &v_mat[p * m_v..(p + 1) * m_v];
                    let vj_ref = &v_mat[j * m_v..(j + 1) * m_v];
                    let mut dot = 0.0f64;
                    for r in j..m_v {
                        dot += vp[r] * vj_ref[r];
                    }
                    d[p] = dot;
                }
                for p in 0..j {
                    let mut s = 0.0f64;
                    for qq in p..j {
                        s += t_mat[p + qq * jb] * d[qq];
                    }
                    t_mat[p + j * jb] = -tau_j * s;
                }
            }

            // 4. Compute `Y[0..ihi, j] = H[0..ihi, (k0+1+j)..ihi] * V[j..m_v, j]` via contiguous AXPY.
            let yj = &mut y[j * ihi..(j + 1) * ihi];
            yj.fill(0.0);
            let vj_ref = &v_mat[j * m_v..(j + 1) * m_v];
            let mut r = j;
            while r + 4 <= m_v {
                let v0 = vj_ref[r];
                let v1 = vj_ref[r + 1];
                let v2 = vj_ref[r + 2];
                let v3 = vj_ref[r + 3];
                let c0 = (k0 + 1 + r) * n;
                let h0 = &h[c0..c0 + ihi];
                let h1 = &h[c0 + n..c0 + n + ihi];
                let h2 = &h[c0 + 2 * n..c0 + 2 * n + ihi];
                let h3 = &h[c0 + 3 * n..c0 + 3 * n + ihi];
                for i in 0..ihi {
                    yj[i] += h0[i] * v0 + h1[i] * v1 + h2[i] * v2 + h3[i] * v3;
                }
                r += 4;
            }
            while r < m_v {
                let vr = vj_ref[r];
                if vr != 0.0 {
                    let c0 = (k0 + 1 + r) * n;
                    let hr = &h[c0..c0 + ihi];
                    for i in 0..ihi {
                        yj[i] += hr[i] * vr;
                    }
                }
                r += 1;
            }
        }

        // 5. Trailing BLAS-3 updates on columns `k_end..ihi` (right) and `k_end..n` (left).
        let k_end = k0 + jb;
        let n_trail_right = ihi.saturating_sub(k_end);
        if n_trail_right > 0 {
            // W[0..ihi, 0..jb] = Y[0..ihi, 0..jb] * T[0..jb, 0..jb] (T is upper triangular).
            for c in 0..jb {
                let wc = &mut w[c * ihi..(c + 1) * ihi];
                wc.fill(0.0);
                for p in 0..=c {
                    let tpc = t_mat[p + c * jb];
                    if tpc != 0.0 {
                        let yp = &y[p * ihi..(p + 1) * ihi];
                        for i in 0..ihi {
                            wc[i] += yp[i] * tpc;
                        }
                    }
                }
            }
            // Right update: H[0..ihi, k_end..ihi] -= W * V[jb-1..m_v, 0..jb]^T.
            for c_off in 0..n_trail_right {
                let v_row = (jb - 1) + c_off;
                let h_col = &mut h[(k_end + c_off) * n..(k_end + c_off) * n + ihi];
                let mut p = 0usize;
                while p + 4 <= jb {
                    let v0 = v_mat[v_row + p * m_v];
                    let v1 = v_mat[v_row + (p + 1) * m_v];
                    let v2 = v_mat[v_row + (p + 2) * m_v];
                    let v3 = v_mat[v_row + (p + 3) * m_v];
                    let w0 = &w[p * ihi..(p + 1) * ihi];
                    let w1 = &w[(p + 1) * ihi..(p + 2) * ihi];
                    let w2 = &w[(p + 2) * ihi..(p + 3) * ihi];
                    let w3 = &w[(p + 3) * ihi..(p + 4) * ihi];
                    for i in 0..ihi {
                        h_col[i] -= w0[i] * v0 + w1[i] * v1 + w2[i] * v2 + w3[i] * v3;
                    }
                    p += 4;
                }
                while p < jb {
                    let vp = v_mat[v_row + p * m_v];
                    if vp != 0.0 {
                        let wp = &w[p * ihi..(p + 1) * ihi];
                        for i in 0..ihi {
                            h_col[i] -= wp[i] * vp;
                        }
                    }
                    p += 1;
                }
            }
        }

        // Left update on rows `k0+1..ihi`, cols `k_end..n`: H -= V * (T^T * (V^T * H)).
        for col in k_end..n {
            let h_sub = &mut h[col * n + (k0 + 1)..col * n + ihi];
            for p in 0..jb {
                let vp = &v_mat[p * m_v..(p + 1) * m_v];
                let mut dot = 0.0f64;
                for r in p..m_v {
                    dot += vp[r] * h_sub[r];
                }
                z[p] = dot;
            }
            for p in 0..jb {
                let mut s = 0.0f64;
                for qq in 0..=p {
                    s += t_mat[qq + p * jb] * z[qq];
                }
                z2[p] = s;
            }
            let mut p = 0usize;
            while p + 4 <= jb {
                let s0 = z2[p];
                let s1 = z2[p + 1];
                let s2 = z2[p + 2];
                let s3 = z2[p + 3];
                let v0 = &v_mat[p * m_v..(p + 1) * m_v];
                let v1 = &v_mat[(p + 1) * m_v..(p + 2) * m_v];
                let v2 = &v_mat[(p + 2) * m_v..(p + 3) * m_v];
                let v3 = &v_mat[(p + 3) * m_v..(p + 4) * m_v];
                for r in p..m_v {
                    h_sub[r] -= v0[r] * s0 + v1[r] * s1 + v2[r] * s2 + v3[r] * s3;
                }
                p += 4;
            }
            while p < jb {
                let sp = z2[p];
                if sp != 0.0 {
                    let vp = &v_mat[p * m_v..(p + 1) * m_v];
                    for r in p..m_v {
                        h_sub[r] -= vp[r] * sp;
                    }
                }
                p += 1;
            }
        }

        if save_q {
            panels.push((k0, jb, m_v, v_mat, t_mat));
        }

        k0 += jb;
    }

    // 6. Form explicit orthogonal `Q = P_0 P_1 ... P_{p-1}` via backward compact-WY accumulation:
    //    Q[k0+1..ihi, k0+1..ihi] <- (I - V T V^T) * Q[k0+1..ihi, k0+1..ihi].
    if let Some(q_mat) = q {
        for (k0, jb, m_v, v_mat, t_mat) in panels.into_iter().rev() {
            let row0 = k0 + 1;
            for col in row0..ihi {
                let q_sub = &mut q_mat[col * n + row0..col * n + ihi];
                for p in 0..jb {
                    let vp = &v_mat[p * m_v..(p + 1) * m_v];
                    let mut dot = 0.0f64;
                    for r in p..m_v {
                        dot += vp[r] * q_sub[r];
                    }
                    z[p] = dot;
                }
                // Z2 = T * Z (T is upper triangular).
                for p in 0..jb {
                    let mut s = 0.0f64;
                    for qq in p..jb {
                        s += t_mat[p + qq * jb] * z[qq];
                    }
                    z2[p] = s;
                }
                let mut p = 0usize;
                while p + 4 <= jb {
                    let s0 = z2[p];
                    let s1 = z2[p + 1];
                    let s2 = z2[p + 2];
                    let s3 = z2[p + 3];
                    let v0 = &v_mat[p * m_v..(p + 1) * m_v];
                    let v1 = &v_mat[(p + 1) * m_v..(p + 2) * m_v];
                    let v2 = &v_mat[(p + 2) * m_v..(p + 3) * m_v];
                    let v3 = &v_mat[(p + 3) * m_v..(p + 4) * m_v];
                    for r in p..m_v {
                        q_sub[r] -= v0[r] * s0 + v1[r] * s1 + v2[r] * s2 + v3[r] * s3;
                    }
                    p += 4;
                }
                while p < jb {
                    let sp = z2[p];
                    if sp != 0.0 {
                        let vp = &v_mat[p * m_v..(p + 1) * m_v];
                        for r in p..m_v {
                            q_sub[r] -= vp[r] * sp;
                        }
                    }
                    p += 1;
                }
            }
        }
    }
}

/// GPU helper: back-transform Schur eigenvectors `V = Q * Y` using GPU `gemm` when `n >= GPU_GEHRD_MIN_N`,
/// or L1-tiled multi-threaded CPU matmul for smaller matrices.
#[allow(clippy::too_many_arguments)]
fn backtransform_eigenvectors<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    q_host: &[f64],
    q_gpu: Option<&DenseMatrix<F>>,
    y_host: &[f64],
    eigs_im: &[f64],
    bal: Option<&BalanceInfo>,
    is_left: bool,
) -> Result<DenseMatrix<F>> {
    let mut v_host = if let Some(q_dev) = q_gpu {
        // Compute V = Q * Y on GPU via BLAS-3 GEMM!
        let y_dev = f64_col_major_to_dense::<F>(client, n, n, y_host)?;
        let mut v_dev = DenseMatrix::<F>::zeros(client, n, n);
        gemm(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            F::new(1.0),
            q_dev,
            &y_dev,
            F::new(0.0),
            &mut v_dev,
        )?;
        if bal.is_none() {
            // Q is orthogonal and Y columns are unit-norm, so V = Q * Y is already unit-norm!
            return Ok(v_dev);
        }
        dense_to_f64_col_major(client, &v_dev)?
    } else {
        let mut out = q_host.to_vec();
        apply_right_orth_update(&mut out, n, 0, n, 0, y_host, n);
        out
    };

    if let Some(b) = bal {
        cpu_gebak_and_normalize(n, &mut v_host, eigs_im, b, is_left);
    }
    f64_col_major_to_dense::<F>(client, n, n, &v_host)
}

/// Copy a `DenseMatrix` (`nrows x ncols`, `ld = mat.ld()`) into a 4-aligned padded `DeviceVec`
/// (`ldh x ncols`), zero-padding rows `nrows..ldh` on device.
fn dense_to_padded_vec<F: Float + CubeElement>(
    client: &Client,
    mat: &DenseMatrix<F>,
    ldh: usize,
) -> DeviceVec<F> {
    let nrows = mat.nrows();
    let ncols = mat.ncols();
    let dst = DeviceVec::<F>::uninit(client, (ldh * ncols).max(1));
    if nrows > 0 && ncols > 0 {
        let gx = ldh.div_ceil(16) as u32;
        let gy = ncols.div_ceil(16) as u32;
        unsafe {
            copy_submatrix_pad_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_2d(16, 16),
                mat.as_array_arg(),
                dst.as_array_arg(),
                0u32,
                mat.ld() as u32,
                0u32,
                ldh as u32,
                nrows as u32,
                ncols as u32,
                ldh as u32,
                ncols as u32,
            );
        }
    }
    dst
}

/// Copy an `n x n` matrix from a 4-aligned padded `DeviceVec` (`ld = ldh`) into a tightly packed
/// `DenseMatrix` (`ld = n`) on device.
fn padded_vec_to_dense<F: Float + CubeElement>(
    client: &Client,
    src: &DeviceVec<F>,
    ldh: usize,
    n: usize,
) -> DenseMatrix<F> {
    let dst = DenseMatrix::<F>::uninit(client, n, n);
    if n > 0 {
        let g = n.div_ceil(16) as u32;
        unsafe {
            copy_submatrix_pad_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(g, g, 1),
                CubeDim::new_2d(16, 16),
                src.as_array_arg(),
                dst.as_array_arg(),
                0u32,
                ldh as u32,
                0u32,
                n as u32,
                n as u32,
                n as u32,
                n as u32,
                n as u32,
            );
        }
    }
    dst
}

/// Upload an `n x n` host `f64` column-major matrix into a 4-aligned padded `DeviceVec` (`ldh x n`).
fn f64_col_major_to_padded_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    n: usize,
    ldh: usize,
    data: &[f64],
) -> DeviceVec<F> {
    let mut buf = vec![F::new(0.0); (ldh * n).max(1)];
    for c in 0..n {
        let src_col = &data[c * n..(c + 1) * n];
        let dst_col = &mut buf[c * ldh..c * ldh + n];
        for r in 0..n {
            dst_col[r] = f64_to_scalar::<F>(src_col[r]);
        }
    }
    DeviceVec::from_slice(client, &buf)
}

// ============================================================================
// Public `gees` & `geev` Entry Points
// ============================================================================

/// Compute the real Schur decomposition `A = Q T Qᵀ` of a general real `n × n` matrix
/// (`dgees` / `sgees`).
///
/// Produces an orthogonal matrix `Q` (`Qᵀ Q = I`, when requested) and a quasi-upper-triangular
/// real Schur matrix `T` whose diagonal consists of `1 × 1` blocks (real eigenvalues) and
/// standardized `2 × 2` blocks (complex-conjugate eigenvalue pairs `α ± i β`).
///
/// # Algorithm
/// 1. **Upper Hessenberg reduction**: Blocked CPU `dlahr2` for `n < 512`, or GPU blocked
///    [`gehrd`] + [`orghr`] for `n ≥ 512`.
/// 2. **Multi-shift Francis QR with Aggressive Early Deflation**: Reduces the upper Hessenberg
///    matrix to standardized real Schur form using Braman–Byers–Mathias multi-shift bulge chasing
///    and Aggressive Early Deflation (`dlaqr0`/`dlaqr3`/`dlaqr5`) — multi-threaded CPU for
///    `n < 512` and GPU-resident BLAS-3 off-diagonal similarity updates for `n ≥ 512`.
/// 3. **Eigenvalue extraction**: Reads all `n` eigenvalues directly from the `1 × 1` and `2 × 2`
///    diagonal blocks of `T`.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate device buffers and launch GPU kernels.
/// - `a`: General real square `n × n` column-major [`DenseMatrix`] on device (not modified).
/// - `job`: Whether to compute only `T` and the eigenvalues ([`SchurJob::SchurOnly`]) or also
///   accumulate the orthogonal Schur basis `Q` ([`SchurJob::SchurAndVectors`]).
///
/// # Returns
/// A [`SchurResult`] containing the quasi-upper-triangular factor `T`, optional orthogonal Schur
/// vectors `Q`, and the real/imaginary parts of all `n` eigenvalues in Schur block order.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::NonConvergence`] if the multi-shift Francis QR iteration fails to
///   converge within the iteration budget.
///
/// # References
/// - Francis, J. G. F. (1961, 1962). The QR transformation: A unitary analogue to the LR
///   transformation — Parts 1 & 2. *The Computer Journal*, 4(3), 265–271; 4(4), 332–345.
/// - Braman, K., Byers, R., & Mathias, R. (2002). The multishift QR algorithm. Parts I & II.
///   *SIAM Journal on Matrix Analysis and Applications*, 23(4), 929–973.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §7.5. Johns Hopkins
///   University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dgees`/`sgees`. SIAM.
pub fn gees<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    job: SchurJob,
) -> Result<SchurResult<F>> {
    crate::context::require_float_support::<F>(client, "gees")?;
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "gees requires a square matrix, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    if n == 0 {
        return Ok(SchurResult {
            schur_form: DenseMatrix::zeros(client, 0, 0),
            schur_vectors: if job == SchurJob::SchurAndVectors {
                Some(DenseMatrix::zeros(client, 0, 0))
            } else {
                None
            },
            eigenvalues_re: DeviceVec::zeros(client, 0),
            eigenvalues_im: DeviceVec::zeros(client, 0),
        });
    }

    let want_q = job == SchurJob::SchurAndVectors;

    // GPU-resident Hessenberg + multi-shift Francis QR + AED for large matrices (`n >= 512`).
    if n >= GPU_SCHUR_MIN_N {
        let gehrd_res = gehrd(client, a)?;
        let n4 = (n + 3) & !3;
        let mut h_dev = dense_to_padded_vec(client, &gehrd_res.hessenberg, n4);
        gpu_zero_below_subdiag(client, &mut h_dev, n, n4);
        let mut q_dev = if want_q {
            let q_dense = orghr(client, &gehrd_res)?;
            Some(dense_to_padded_vec(client, &q_dense, n4))
        } else {
            None
        };
        let eps_gpu = if size_of::<F>() == 4 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };
        gpu_multishift_schur(
            client,
            n,
            n4,
            &mut h_dev,
            q_dev.as_mut(),
            0,
            n,
            true,
            eps_gpu,
        )?;
        let (eigs_re_f64, eigs_im_f64) = gpu_extract_schur_eigenvalues(client, &h_dev, n, n4)?;
        let schur_form = padded_vec_to_dense(client, &h_dev, n4, n);
        let schur_vectors = q_dev.map(|qd| padded_vec_to_dense(client, &qd, n4, n));
        let eigs_re_t: Vec<F> = eigs_re_f64.into_iter().map(f64_to_scalar::<F>).collect();
        let eigs_im_t: Vec<F> = eigs_im_f64.into_iter().map(f64_to_scalar::<F>).collect();
        return Ok(SchurResult {
            schur_form,
            schur_vectors,
            eigenvalues_re: DeviceVec::from_slice(client, &eigs_re_t),
            eigenvalues_im: DeviceVec::from_slice(client, &eigs_im_t),
        });
    }

    let eps_conv = if size_of::<F>() == 4 {
        0.25 * (f32::EPSILON as f64)
    } else {
        f64::EPSILON
    };
    let mut h_host = dense_to_f64_col_major(client, a)?;
    let mut q_host = if want_q {
        let mut q = vec![0.0f64; n * n];
        for i in 0..n {
            q[i + i * n] = 1.0;
        }
        Some(q)
    } else {
        None
    };
    cpu_hessenberg_range(n, &mut h_host, q_host.as_deref_mut(), 0, n);
    cpu_multishift_schur(n, &mut h_host, q_host.as_deref_mut(), 0, n, true, eps_conv)?;
    let (eigs_re_f64, eigs_im_f64) = extract_schur_eigenvalues(n, &h_host);

    let schur_form = f64_col_major_to_dense::<F>(client, n, n, &h_host)?;
    let schur_vectors = match q_host {
        Some(qh) => Some(f64_col_major_to_dense::<F>(client, n, n, &qh)?),
        None => None,
    };
    let eigs_re_t: Vec<F> = eigs_re_f64.into_iter().map(f64_to_scalar::<F>).collect();
    let eigs_im_t: Vec<F> = eigs_im_f64.into_iter().map(f64_to_scalar::<F>).collect();

    Ok(SchurResult {
        schur_form,
        schur_vectors,
        eigenvalues_re: DeviceVec::from_slice(client, &eigs_re_t),
        eigenvalues_im: DeviceVec::from_slice(client, &eigs_im_t),
    })
}

/// Compute all eigenvalues and optional left/right eigenvectors of a general non-symmetric real
/// `n × n` matrix (`dgeev` / `sgeev`).
///
/// Solves `A v_R = λ v_R` (right eigenvectors) and/or `v_Lᴴ A = λ v_Lᴴ` (left eigenvectors).
/// Complex conjugate eigenpairs `(α + i β, α − i β)` with `β > 0` are returned consecutively in
/// LAPACK column packing (column `j` = `Re(v)`, column `j + 1` = `Im(v)`, unit-2-norm).
///
/// # Algorithm
/// 1. **Balancing (`gebal`)**: Applies Parlett–Reinsch permutation and exact power-of-2 diagonal
///    similarity scaling to isolate already-decoupled eigenvalues and reduce the 1-norm of the
///    active block `bal.ilo..bal.ihi` of size `nh`.
/// 2. **Upper Hessenberg reduction**: Blocked CPU `dlahr2` for `nh < 512`, or GPU blocked
///    [`gehrd`] + [`orghr`] for `nh ≥ 512`.
/// 3. **Multi-shift Francis QR with Aggressive Early Deflation**: Reduces the active block to
///    standardized real Schur form (`dlaqr0`/`dlaqr3`/`dlaqr5`) — multi-threaded CPU for
///    `nh < 512`, GPU-resident BLAS-3 for `nh ≥ 512`. When both `job_vl` and `job_vr` are
///    [`GeevJob::None`], skips accumulating `Q` and off-diagonal Schur updates.
/// 4. **Eigenvector extraction & back-transformation**: Multi-threaded real-Schur eigenvector
///    back/forward substitution (`dtrevc3`), GPU/blocked back-transformation `V = Q Y`, inverse
///    balancing (`gebak`), and unit-2-norm column normalization.
///
/// # Parameters
/// - `client`: CubeCL compute client used to allocate device buffers and launch GPU kernels.
/// - `a`: General real square `n × n` column-major [`DenseMatrix`] on device (not modified).
/// - `job_vl`: Whether to compute left eigenvectors (`v_Lᴴ A = λ v_Lᴴ`): [`GeevJob::None`] or
///   [`GeevJob::Compute`].
/// - `job_vr`: Whether to compute right eigenvectors (`A v_R = λ v_R`): [`GeevJob::None`] or
///   [`GeevJob::Compute`].
///
/// # Returns
/// A [`GeevResult`] containing the real and imaginary parts of all `n` eigenvalues on device and
/// the requested `n × n` left/right eigenvector matrices in LAPACK column packing.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::NonConvergence`] if the multi-shift Francis QR iteration fails to
///   converge within the iteration budget.
///
/// # References
/// - Parlett, B. N., & Reinsch, C. (1969). Balancing a matrix for calculation of eigenvalues and
///   eigenvectors. *Numerische Mathematik*, 13(4), 293–304.
/// - Francis, J. G. F. (1961, 1962). The QR transformation: A unitary analogue to the LR
///   transformation — Parts 1 & 2. *The Computer Journal*, 4(3), 265–271; 4(4), 332–345.
/// - Braman, K., Byers, R., & Mathias, R. (2002). The multishift QR algorithm. Parts I & II.
///   *SIAM Journal on Matrix Analysis and Applications*, 23(4), 929–973.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §7.5–§7.6. Johns
///   Hopkins University Press.
/// - Anderson, E., Bai, Z., Bischof, C., et al. (1999). *LAPACK Users' Guide* (3rd ed.),
///   `dgeev`/`sgeev`. SIAM.
pub fn geev<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &DenseMatrix<F>,
    job_vl: GeevJob,
    job_vr: GeevJob,
) -> Result<GeevResult<F>> {
    crate::context::require_float_support::<F>(client, "geev")?;
    let n = a.nrows();
    if n != a.ncols() {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "geev requires a square matrix, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    if n == 0 {
        return Ok(GeevResult {
            eigenvalues_re: DeviceVec::zeros(client, 0),
            eigenvalues_im: DeviceVec::zeros(client, 0),
            left_eigenvectors: if job_vl == GeevJob::Compute {
                Some(DenseMatrix::zeros(client, 0, 0))
            } else {
                None
            },
            right_eigenvectors: if job_vr == GeevJob::Compute {
                Some(DenseMatrix::zeros(client, 0, 0))
            } else {
                None
            },
        });
    }

    let want_vl = job_vl == GeevJob::Compute;
    let want_vr = job_vr == GeevJob::Compute;
    let want_q = want_vl || want_vr;

    // 1. Parlett-Reinsch balancing (`dgebal`): for large matrices (`n >= GPU_SCHUR_MIN_N`),
    //    check on GPU first (< 0.25 ms, 4*n readback) whether balancing is the identity,
    //    avoiding a full n*n D2H copy + CPU `dgebal` + H2D round-trip for well-scaled matrices.
    let (mut h_host, bal, bal_is_identity) =
        if n >= GPU_SCHUR_MIN_N && gpu_try_identity_gebal(client, a)? {
            (
                Vec::new(),
                BalanceInfo {
                    ilo: 0,
                    ihi: n,
                    perm: (0..n).collect(),
                    scale: vec![1.0; n],
                },
                true,
            )
        } else {
            let mut h = dense_to_f64_col_major(client, a)?;
            let bal = cpu_gebal(n, &mut h);
            let is_id = bal.ilo == 0 && bal.ihi == n && bal.scale.iter().all(|&s| s == 1.0);
            (h, bal, is_id)
        };
    let nh = bal.ihi.saturating_sub(bal.ilo);

    // GPU-resident Hessenberg + multi-shift Francis QR + AED path for large active blocks (`nh >= 512`).
    if nh >= GPU_SCHUR_MIN_N {
        let n4 = (n + 3) & !3;
        let eps_gpu = if size_of::<F>() == 4 {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        };

        let (mut h_dev, mut q_dev) = if bal.ilo == 0 && bal.ihi == n {
            // Fast path: entire matrix is active -> run GPU blocked `gehrd` directly on device!
            let gehrd_res = if bal_is_identity {
                gehrd(client, a)?
            } else {
                let b_dev = f64_col_major_to_dense::<F>(client, n, n, &h_host)?;
                gehrd(client, &b_dev)?
            };
            let mut hd = dense_to_padded_vec(client, &gehrd_res.hessenberg, n4);
            gpu_zero_below_subdiag(client, &mut hd, n, n4);
            let qd = if want_q {
                let q_dense = orghr(client, &gehrd_res)?;
                Some(dense_to_padded_vec(client, &q_dense, n4))
            } else {
                None
            };
            (hd, qd)
        } else {
            // Partial balancing: reduce active `nh x nh` submatrix via GPU `gehrd` + `orghr`,
            // update off-diagonal coupling blocks on host, then upload padded matrices to GPU.
            let mut sub = vec![0.0f64; nh * nh];
            for c in 0..nh {
                for r in 0..nh {
                    sub[r + c * nh] = h_host[(bal.ilo + r) + (bal.ilo + c) * n];
                }
            }
            let sub_dev = f64_col_major_to_dense::<F>(client, nh, nh, &sub)?;
            let gehrd_res = gehrd(client, &sub_dev)?;
            let q_sub_dev = orghr(client, &gehrd_res)?;
            let q_sub = dense_to_f64_col_major(client, &q_sub_dev)?;
            let mut h_sub = dense_to_f64_col_major(client, &gehrd_res.hessenberg)?;
            for c in 0..nh {
                for r in (c + 2)..nh {
                    h_sub[r + c * nh] = 0.0;
                }
            }
            for c in 0..nh {
                for r in 0..nh {
                    h_host[(bal.ilo + r) + (bal.ilo + c) * n] = h_sub[r + c * nh];
                }
            }
            apply_right_orth_update(&mut h_host, n, 0, bal.ilo, bal.ilo, &q_sub, nh);
            apply_left_orth_t_update(&mut h_host, n, bal.ilo, bal.ihi, n, &q_sub, nh);
            let hd = f64_col_major_to_padded_vec::<F>(client, n, n4, &h_host);
            let qd = if want_q {
                let mut q_mat = vec![0.0f64; n * n];
                for i in 0..n {
                    q_mat[i + i * n] = 1.0;
                }
                for c in 0..nh {
                    for r in 0..nh {
                        q_mat[(bal.ilo + r) + (bal.ilo + c) * n] = q_sub[r + c * nh];
                    }
                }
                Some(f64_col_major_to_padded_vec::<F>(client, n, n4, &q_mat))
            } else {
                None
            };
            (hd, qd)
        };

        gpu_multishift_schur(
            client,
            n,
            n4,
            &mut h_dev,
            q_dev.as_mut(),
            bal.ilo,
            bal.ihi,
            want_q,
            eps_gpu,
        )?;

        if !want_q {
            let (eigs_re_f64, eigs_im_f64) = gpu_extract_schur_eigenvalues(client, &h_dev, n, n4)?;
            let eigs_re_t: Vec<F> = eigs_re_f64.into_iter().map(f64_to_scalar::<F>).collect();
            let eigs_im_t: Vec<F> = eigs_im_f64.into_iter().map(f64_to_scalar::<F>).collect();
            return Ok(GeevResult {
                eigenvalues_re: DeviceVec::from_slice(client, &eigs_re_t),
                eigenvalues_im: DeviceVec::from_slice(client, &eigs_im_t),
                left_eigenvectors: None,
                right_eigenvectors: None,
            });
        }

        // Download converged real Schur matrix `T` for multi-threaded `dtrevc3`, while keeping `Q` on GPU!
        let h_dense = padded_vec_to_dense(client, &h_dev, n4, n);
        h_host = dense_to_f64_col_major(client, &h_dense)?;
        let (eigs_re_f64, eigs_im_f64) = extract_schur_eigenvalues(n, &h_host);
        let q_gpu = padded_vec_to_dense(client, q_dev.as_ref().unwrap(), n4, n);
        let bal_opt = if bal_is_identity { None } else { Some(&bal) };

        let right_eigenvectors = if want_vr {
            let yr = cpu_schur_right_eigenvectors_parallel(n, &h_host);
            Some(backtransform_eigenvectors::<F>(
                client,
                n,
                &[],
                Some(&q_gpu),
                &yr,
                &eigs_im_f64,
                bal_opt,
                false,
            )?)
        } else {
            None
        };

        let left_eigenvectors = if want_vl {
            let yl = cpu_schur_left_eigenvectors_parallel(n, &h_host);
            Some(backtransform_eigenvectors::<F>(
                client,
                n,
                &[],
                Some(&q_gpu),
                &yl,
                &eigs_im_f64,
                bal_opt,
                true,
            )?)
        } else {
            None
        };

        let eigs_re_t: Vec<F> = eigs_re_f64.into_iter().map(f64_to_scalar::<F>).collect();
        let eigs_im_t: Vec<F> = eigs_im_f64.into_iter().map(f64_to_scalar::<F>).collect();
        return Ok(GeevResult {
            eigenvalues_re: DeviceVec::from_slice(client, &eigs_re_t),
            eigenvalues_im: DeviceVec::from_slice(client, &eigs_im_t),
            left_eigenvectors,
            right_eigenvectors,
        });
    }

    let eps_conv = if size_of::<F>() == 4 {
        0.25 * (f32::EPSILON as f64)
    } else {
        f64::EPSILON
    };

    // 2. CPU blocked Hessenberg reduction on `bal.ilo..bal.ihi` (`nh < 512`).
    let mut q_host = if want_q {
        let mut q = vec![0.0f64; n * n];
        for i in 0..n {
            q[i + i * n] = 1.0;
        }
        Some(q)
    } else {
        None
    };
    cpu_hessenberg_range(n, &mut h_host, q_host.as_deref_mut(), bal.ilo, bal.ihi);

    // 3. Multi-shift Francis QR with Aggressive Early Deflation on `bal.ilo..bal.ihi`.
    //    When no eigenvectors are requested (`!want_q`), skip full Schur off-diagonal updates!
    cpu_multishift_schur(
        n,
        &mut h_host,
        q_host.as_deref_mut(),
        bal.ilo,
        bal.ihi,
        want_q,
        eps_conv,
    )?;
    let (eigs_re_f64, eigs_im_f64) = extract_schur_eigenvalues(n, &h_host);

    // 4. Optional left and right eigenvector computation + GPU back-transformation + `gebak`.
    let q_gpu = if want_q && n >= GPU_GEHRD_MIN_N {
        Some(f64_col_major_to_dense::<F>(
            client,
            n,
            n,
            q_host.as_ref().unwrap(),
        )?)
    } else {
        None
    };

    let right_eigenvectors = if want_vr {
        let yr = cpu_schur_right_eigenvectors_parallel(n, &h_host);
        Some(backtransform_eigenvectors::<F>(
            client,
            n,
            q_host.as_ref().unwrap(),
            q_gpu.as_ref(),
            &yr,
            &eigs_im_f64,
            Some(&bal),
            false,
        )?)
    } else {
        None
    };

    let left_eigenvectors = if want_vl {
        let yl = cpu_schur_left_eigenvectors_parallel(n, &h_host);
        Some(backtransform_eigenvectors::<F>(
            client,
            n,
            q_host.as_ref().unwrap(),
            q_gpu.as_ref(),
            &yl,
            &eigs_im_f64,
            Some(&bal),
            true,
        )?)
    } else {
        None
    };

    let eigs_re_t: Vec<F> = eigs_re_f64.into_iter().map(f64_to_scalar::<F>).collect();
    let eigs_im_t: Vec<F> = eigs_im_f64.into_iter().map(f64_to_scalar::<F>).collect();

    Ok(GeevResult {
        eigenvalues_re: DeviceVec::from_slice(client, &eigs_re_t),
        eigenvalues_im: DeviceVec::from_slice(client, &eigs_im_t),
        left_eigenvectors,
        right_eigenvectors,
    })
}
