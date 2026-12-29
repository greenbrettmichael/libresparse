//! Complex dense spectral decompositions on GPU.
//!
//! This module implements LAPACK-style dense eigensolvers and singular value decompositions
//! for complex-valued matrices stored in [`ComplexDenseMatrix`]:
//!
//! - **Hermitian eigensolver** ([`zheevd`]): computes `A = Q Λ Qᴴ` for a Hermitian matrix
//!   `A = Aᴴ`, producing strictly real eigenvalues `Λ` in ascending order and an optional
//!   unitary eigenvector matrix `Q`. Typical applications include quantum mechanics,
//!   density-functional theory (DFT), tight-binding Hamiltonians, Hermitian covariance
//!   matrices, and array signal processing.
//! - **Generalized Hermitian-definite eigensolver** ([`zhegvd`]): solves `A x = λ B x`,
//!   `A B x = λ x`, or `B A x = λ x` where `A = Aᴴ` is Hermitian and `B = Bᴴ ≻ 0` is
//!   Hermitian positive definite (e.g., non-orthogonal basis overlap matrices in DFT/quantum
//!   chemistry and mass-stiffness pencils in Hermitian finite-element eigenproblems).
//! - **Complex thin singular value decomposition** ([`zgesvd`]): computes `A = U Σ Vᴴ` for
//!   an arbitrary general `m × n` complex matrix `A`, with strictly real, non-negative
//!   singular values `Σ` in descending order and optional unitary thin singular factors
//!   `U` and `Vᴴ` (used in MIMO communications, radar/sonar beamforming, low-rank
//!   compression, and complex least-squares/pseudoinverse computation).
//!
//! All routines use GPU-blocked Householder reductions (tridiagonalization `ZHETRD` or
//! bidiagonalization `ZGEBRD`) combined with real tridiagonal divide-and-conquer / QL or
//! bidiagonal SVD solvers and blocked GPU unitary back-transformations (`ZUNMQR`).

use cubecl::prelude::*;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::complex::{
    Complex, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, cdiv_im, cdiv_re, zgemm,
    zgemm_submatrix, zgemv_submatrix, ztrsm,
};
use crate::complex_dense::{zgeqrf, zpotrf, zunmqr, zunmqr_submatrix};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Uplo};
use crate::eigen::{EigJob, GenEigType, tridiag_ql, tridiag_stedc_gpu};
use crate::error::{LibreSparseError, Result};
use crate::spectral_common::f64_to_scalar;
use crate::svd::{SvdJob, bidiag_svd};
use crate::types::{DeviceVec, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// Result Containers
// ============================================================================

/// Result of a standard or generalized Hermitian eigendecomposition ([`zheevd`] or [`zhegvd`]).
///
/// For a standard Hermitian problem `A = Aᴴ` ([`zheevd`]), this represents the unitary
/// spectral factorization `A = Q Λ Qᴴ` (`A Q = Q Λ`), where `Λ = diag(eigenvalues)` is
/// strictly real and `Q` is unitary (`Qᴴ Q = I`).
///
/// For a generalized Hermitian-definite problem ([`zhegvd`]) with Hermitian `A = Aᴴ` and
/// Hermitian positive-definite `B = Bᴴ ≻ 0`, `eigenvalues` are strictly real and
/// `eigenvectors` holds the generalized eigenvector matrix `X` satisfying the selected
/// [`GenEigType`] normalization (`Xᴴ B X = I` for `A x = λ B x` and `A B x = λ x`, or
/// `Xᴴ B⁻¹ X = I` for `B A x = λ x`).
pub struct ComplexEigenResult<F: Float> {
    /// Strictly real eigenvalues sorted in ascending order (`λ₀ ≤ λ₁ ≤ … ≤ λₙ₋₁`),
    /// stored on the device as a vector of length `n`.
    pub eigenvalues: DeviceVec<F>,
    /// Complex eigenvector matrix (`n × n`) whose `j`-th column corresponds to
    /// `eigenvalues[j]`.
    ///
    /// Populated (`Some`) when [`EigJob::ValuesAndVectors`] is requested and `None` when
    /// [`EigJob::ValuesOnly`] is requested. Unitary (`Qᴴ Q = I`) for [`zheevd`], or
    /// `B`-/`B⁻¹`-orthonormal for [`zhegvd`].
    pub eigenvectors: Option<ComplexDenseMatrix<F>>,
}

/// Result of a complex thin Singular Value Decomposition ([`zgesvd`]): `A = U Σ Vᴴ`.
///
/// For an arbitrary general complex `m × n` matrix `A` with `k = min(m, n)`, this container
/// holds the real non-negative singular values `σ₀ ≥ σ₁ ≥ … ≥ σₖ₋₁ ≥ 0` and, when
/// [`SvdJob::Thin`] is selected, the thin left singular vectors `U` (`m × k`, `Uᴴ U = Iₖ`)
/// and conjugate-transposed right singular vectors `Vᴴ` (`k × n`, `Vᴴ V = Iₖ`).
pub struct ComplexSvdResult<F: Float> {
    /// Strictly real, non-negative singular values sorted in descending order
    /// (`σ₀ ≥ σ₁ ≥ … ≥ σₖ₋₁ ≥ 0`), stored on the device as a vector of length `min(m, n)`.
    pub s: DeviceVec<F>,
    /// Thin left unitary singular vector matrix `U` of shape `m × min(m, n)` satisfying
    /// `Uᴴ U = I`.
    ///
    /// Populated (`Some`) when [`SvdJob::Thin`] is requested and `None` when
    /// [`SvdJob::ValuesOnly`] is requested.
    pub u: Option<ComplexDenseMatrix<F>>,
    /// Conjugate-transposed thin right unitary singular vector matrix `Vᴴ` of shape
    /// `min(m, n) × n` satisfying `Vᴴ V = I`.
    ///
    /// Populated (`Some`) when [`SvdJob::Thin`] is requested and `None` when
    /// [`SvdJob::ValuesOnly`] is requested. Note that rows of `vt` are the conjugate
    /// transposes of the right singular vectors `vⱼ`.
    pub vt: Option<ComplexDenseMatrix<F>>,
}

// ============================================================================
// Shared GPU Helper Kernels for zhetrd / zgebrd / zhegvd / zgesvd
// ============================================================================

/// Mirror one triangle (`uplo`) of a Hermitian matrix into both triangles with conjugation,
/// forcing the diagonal imaginary part to zero.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn hermitize_copy_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    n_u32: u32,
    src_ld_u32: u32,
    dst_ld_u32: u32,
    #[comptime] from_lower: bool,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    let total = n * n;
    if tid < total {
        let r = tid % n;
        let c = tid / n;
        let sld = src_ld_u32 as usize;
        let dld = dst_ld_u32 as usize;
        let didx = r + c * dld;
        if r == c {
            dst_re[didx] = src_re[r + c * sld];
            dst_im[didx] = F::new(0.0_f32);
        } else if comptime!(from_lower) {
            if r > c {
                dst_re[didx] = src_re[r + c * sld];
                dst_im[didx] = src_im[r + c * sld];
            } else {
                dst_re[didx] = src_re[c + r * sld];
                dst_im[didx] = -src_im[c + r * sld];
            }
        } else if r < c {
            dst_re[didx] = src_re[r + c * sld];
            dst_im[didx] = src_im[r + c * sld];
        } else {
            dst_re[didx] = src_re[c + r * sld];
            dst_im[didx] = -src_im[c + r * sld];
        }
    }
}

/// Zero the strict upper (or strict lower) triangle of a complex matrix in-place.
#[cube(launch_unchecked)]
fn zero_strict_tri_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    n_u32: u32,
    ld_u32: u32,
    #[comptime] zero_upper: bool,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    if tid < n * n {
        let r = tid % n;
        let c = tid / n;
        let clear = if comptime!(zero_upper) { r < c } else { r > c };
        if clear {
            let idx = r + c * (ld_u32 as usize);
            a_re[idx] = F::new(0.0_f32);
            a_im[idx] = F::new(0.0_f32);
        }
    }
}

/// Conjugate transpose an `m x n` complex matrix into an `n x m` complex matrix.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn complex_conj_transpose_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    m_u32: u32,
    n_u32: u32,
    src_ld_u32: u32,
    dst_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let m = m_u32 as usize;
    let total = m * (n_u32 as usize);
    if tid < total {
        let r = tid % m;
        let c = tid / m;
        let sidx = r + c * (src_ld_u32 as usize);
        let didx = c + r * (dst_ld_u32 as usize);
        dst_re[didx] = src_re[sidx];
        dst_im[didx] = -src_im[sidx];
    }
}

/// Single-CTA complex `zlarfg` on a contiguous vector `x[x_off .. x_off + len]` (`len >= 1`).
///
/// Writes:
/// - `beta_out[out_idx] = beta` (real)
/// - `tau_re[out_idx], tau_im[out_idx] = tau`
/// - `v_re[v_off + 0] = 1, v_im[v_off + 0] = 0`, `v[1..len] = x[1..len] / (x[0] - beta)`
/// - If `write_back_x`: overwrites `x[1..len]` with `v[1..len]` and `x[0]` with `(beta, 0)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlarfg_vec_kernel<F: Float>(
    x_re: &mut [F],
    x_im: &mut [F],
    v_re: &mut [F],
    v_im: &mut [F],
    beta_out: &mut [F],
    tau_re_out: &mut [F],
    tau_im_out: &mut [F],
    x_off_u32: u32,
    v_off_u32: u32,
    len_u32: u32,
    out_idx_u32: u32,
    #[comptime] write_back_x: bool,
) {
    let len = len_u32 as usize;
    let x_off = x_off_u32 as usize;
    let v_off = v_off_u32 as usize;
    let out_idx = out_idx_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let mut s_sum = Shared::<[F]>::new_slice(256usize);
    let mut s_scale = Shared::<[F]>::new_slice(2usize);

    let mut acc = F::new(0.0_f32);
    let mut i = 1usize + tid;
    while i < len {
        let xr = x_re[x_off + i];
        let xi = x_im[x_off + i];
        acc += xr * xr + xi * xi;
        i += stride;
    }
    s_sum[tid] = acc;
    sync_cube();
    #[unroll]
    for step in 0..8usize {
        let s = 128usize >> step;
        if tid < s {
            s_sum[tid] = s_sum[tid] + s_sum[tid + s];
        }
        sync_cube();
    }

    if tid == 0 {
        let sigma = s_sum[0];
        let x0r = x_re[x_off];
        let x0i = x_im[x_off];
        if sigma == F::new(0.0_f32) && x0i == F::new(0.0_f32) {
            beta_out[out_idx] = x0r;
            tau_re_out[out_idx] = F::new(0.0_f32);
            tau_im_out[out_idx] = F::new(0.0_f32);
            s_scale[0] = F::new(0.0_f32);
            s_scale[1] = F::new(0.0_f32);
            v_re[v_off] = F::new(1.0_f32);
            v_im[v_off] = F::new(0.0_f32);
        } else {
            let norm = F::sqrt(x0r * x0r + x0i * x0i + sigma);
            let beta = if x0r >= F::new(0.0_f32) { -norm } else { norm };
            let tr = (beta - x0r) / beta;
            let ti = -x0i / beta;
            let dr = x0r - beta;
            let di = x0i;
            let sr = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
            let si = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
            beta_out[out_idx] = beta;
            tau_re_out[out_idx] = tr;
            tau_im_out[out_idx] = ti;
            s_scale[0] = sr;
            s_scale[1] = si;
            v_re[v_off] = F::new(1.0_f32);
            v_im[v_off] = F::new(0.0_f32);
            if comptime!(write_back_x) {
                x_re[x_off] = beta;
                x_im[x_off] = F::new(0.0_f32);
            }
        }
    }
    sync_cube();

    let sr = s_scale[0];
    let si = s_scale[1];
    let mut k = 1usize + tid;
    while k < len {
        let xr = x_re[x_off + k];
        let xi = x_im[x_off + k];
        let vr = xr * sr - xi * si;
        let vi = xr * si + xi * sr;
        v_re[v_off + k] = vr;
        v_im[v_off + k] = vi;
        if comptime!(write_back_x) {
            x_re[x_off + k] = vr;
            x_im[x_off + k] = vi;
        }
        k += stride;
    }
}

const ZHETRD_NB: usize = 32;

#[cube]
fn zhetrd_warp_reduce_sum<F: Float>(
    val: F,
    lane: usize,
    warp: usize,
    sred: &mut Shared<[F]>,
    #[comptime] use_plane: bool,
) -> F {
    if comptime!(use_plane) {
        plane_sum(val)
    } else {
        let base = warp * 32;
        sred[base + lane] = val;
        sync_cube();
        if lane < 16 {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 16];
        }
        sync_cube();
        if lane < 8 {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 8];
        }
        sync_cube();
        if lane < 4 {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 4];
        }
        sync_cube();
        if lane < 2 {
            sred[base + lane] = sred[base + lane] + sred[base + lane + 2];
        }
        sync_cube();
        if lane == 0 {
            sred[base] = sred[base] + sred[base + 1];
        }
        sync_cube();
        sred[base]
    }
}

/// Initial column `c = 0` Householder reflector for a `zhetrd` panel (`j0..j0+nb`).
///
/// Packs `d`, `e`, `tau_re`, `tau_im`, and `u1/u2` into a single `scalars` buffer so the kernel
/// uses only 7 storage buffers (`<= 8` WGSL limit):
/// - `scalars[0..n]` = `d`
/// - `scalars[n..2*n]` = `e`
/// - `scalars[2*n..3*n]` = `tau_re`
/// - `scalars[3*n..4*n]` = `tau_im`
/// - `scalars[4*n .. 4*n + 4*ZHETRD_NB]` = `u1_re, u1_im, u2_re, u2_im`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlatrd_col0_householder_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    vw_re: &mut [F],
    vw_im: &mut [F],
    wv_re: &mut [F],
    wv_im: &mut [F],
    scalars: &mut [F],
    n_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let pm = n - j0;

    let mut s_scalar = Shared::<[F]>::new_slice(4usize);

    let col_base = j0 * lda;
    if tid == 0 {
        scalars[j0] = a_re[j0 + col_base];
        a_im[j0 + col_base] = F::new(0.0_f32);
    }

    if j0 + 1 < n {
        let mut local_max = F::new(0.0_f32);
        let mut r = 1usize + tid;
        while r < pm {
            let ar = F::abs(a_re[(j0 + r) + col_base]);
            let ai = F::abs(a_im[(j0 + r) + col_base]);
            let m = if ar > ai { ar } else { ai };
            if m > local_max {
                local_max = m;
            }
            r += block_size;
        }
        let max_abs = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
        if tid == 0 {
            s_scalar[0] = max_abs;
        }
        sync_cube();
        let max_val = s_scalar[0];

        let wv_v_base = nb * pm;
        if max_val == F::new(0.0_f32) {
            if tid == 0 {
                scalars[n + j0] = F::new(0.0_f32);
                scalars[2 * n + j0] = F::new(0.0_f32);
                scalars[3 * n + j0] = F::new(0.0_f32);
            }
            let mut rr = tid;
            while rr < pm {
                let vr = if rr == 1 {
                    F::new(1.0_f32)
                } else {
                    F::new(0.0_f32)
                };
                vw_re[rr] = vr;
                vw_im[rr] = F::new(0.0_f32);
                wv_re[wv_v_base + rr] = vr;
                wv_im[wv_v_base + rr] = F::new(0.0_f32);
                rr += block_size;
            }
        } else {
            let inv_max = F::new(1.0_f32) / max_val;
            let mut local_sq = F::new(0.0_f32);
            let mut r2 = 2usize + tid;
            while r2 < pm {
                let sr = a_re[(j0 + r2) + col_base] * inv_max;
                let si = a_im[(j0 + r2) + col_base] * inv_max;
                local_sq += sr * sr + si * si;
                r2 += block_size;
            }
            let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

            if tid == 0 {
                let x0r = a_re[(j0 + 1) + col_base];
                let x0i = a_im[(j0 + 1) + col_base];
                if tail_sq == F::new(0.0_f32) && x0i == F::new(0.0_f32) {
                    scalars[n + j0] = x0r;
                    scalars[2 * n + j0] = F::new(0.0_f32);
                    scalars[3 * n + j0] = F::new(0.0_f32);
                    s_scalar[1] = F::new(0.0_f32);
                    s_scalar[2] = F::new(0.0_f32);
                } else {
                    let x0rs = x0r * inv_max;
                    let x0is = x0i * inv_max;
                    let norm = max_val * F::sqrt(x0rs * x0rs + x0is * x0is + tail_sq);
                    let beta = if x0r >= F::new(0.0_f32) { -norm } else { norm };
                    let tr = (beta - x0r) / beta;
                    let ti = -x0i / beta;
                    let dr = x0r - beta;
                    let di = x0i;
                    let sr = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                    let si = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                    scalars[n + j0] = beta;
                    scalars[2 * n + j0] = tr;
                    scalars[3 * n + j0] = ti;
                    a_re[(j0 + 1) + col_base] = beta;
                    a_im[(j0 + 1) + col_base] = F::new(0.0_f32);
                    s_scalar[1] = sr;
                    s_scalar[2] = si;
                }
            }
            sync_cube();
            let sr = s_scalar[1];
            let si = s_scalar[2];
            let has_scale = sr != F::new(0.0_f32) || si != F::new(0.0_f32);

            let mut rr = tid;
            while rr < pm {
                let mut vr = F::new(0.0_f32);
                let mut vi = F::new(0.0_f32);
                if rr == 1 {
                    vr = F::new(1.0_f32);
                } else if rr > 1 && has_scale {
                    let xr = a_re[(j0 + rr) + col_base];
                    let xi = a_im[(j0 + rr) + col_base];
                    vr = xr * sr - xi * si;
                    vi = xr * si + xi * sr;
                    a_re[(j0 + rr) + col_base] = vr;
                    a_im[(j0 + rr) + col_base] = vi;
                }
                vw_re[rr] = vr;
                vw_im[rr] = vi;
                wv_re[wv_v_base + rr] = vr;
                wv_im[wv_v_base + rr] = vi;
                rr += block_size;
            }
        }
    }
}

/// Fused multi-column Hermitian GEMV + parallel panel dot-product kernel for `zlatrd` (32-lane
/// plane backends: CUDA & Vulkan SPIR-V). Uses 7 storage buffers (`<= 8` WGSL limit).
///
/// Launched with `grid_x = grid_a + c`, `CubeDim::new_2d(32, 4)` (128 threads = 4 warps):
/// - Blocks `0..grid_a`: each warp computes 2 columns of `y = A[j+1..n, j+1..n] * v_c = A^H * v_c`
///   (8 columns per CTA) with coalesced column reads and zero SMEM barriers.
/// - Blocks `grid_a..grid_a + c`: block `grid_a + k` computes `u1[k] = W[:, k]^H * v_c` and
///   `u2[k] = V[:, k]^H * v_c` across all 128 threads in parallel, writing into `scalars[4*n..]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zhetrd_hemv_u_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    vw_re: &[F],
    vw_im: &[F],
    wv_re: &mut [F],
    wv_im: &mut [F],
    scalars: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    m_rem_u32: u32,
    pm_u32: u32,
    c_u32: u32,
    grid_a_u32: u32,
    u_base_u32: u32,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let bx = CUBE_POS_X as usize;
    let grid_a = grid_a_u32 as usize;
    let m_rem = m_rem_u32 as usize;
    let pm = pm_u32 as usize;
    let c = c_u32 as usize;
    let v_off = (c + 1) + c * pm;

    let mut sw = Shared::<[F]>::new_slice(16usize);

    if bx < grid_a {
        let a_off = a_off_u32 as usize;
        let lda = lda_u32 as usize;
        let col0 = bx * 8 + warp * 2;
        let col1 = col0 + 1;
        if col1 < m_rem {
            let base0 = a_off + col0 * lda;
            let base1 = a_off + col1 * lda;
            let mut acc0r = F::new(0.0_f32);
            let mut acc0i = F::new(0.0_f32);
            let mut acc1r = F::new(0.0_f32);
            let mut acc1i = F::new(0.0_f32);
            let mut r = lane;
            while r + 32 < m_rem {
                let x0r = vw_re[v_off + r];
                let x0i = vw_im[v_off + r];
                let x1r = vw_re[v_off + r + 32];
                let x1i = vw_im[v_off + r + 32];

                let a00r = a_re[base0 + r];
                let a00i = a_im[base0 + r];
                let a01r = a_re[base0 + r + 32];
                let a01i = a_im[base0 + r + 32];
                // conj(A[r, col]) * v[r]
                acc0r += (a00r * x0r + a00i * x0i) + (a01r * x1r + a01i * x1i);
                acc0i += (a00r * x0i - a00i * x0r) + (a01r * x1i - a01i * x1r);

                let a10r = a_re[base1 + r];
                let a10i = a_im[base1 + r];
                let a11r = a_re[base1 + r + 32];
                let a11i = a_im[base1 + r + 32];
                acc1r += (a10r * x0r + a10i * x0i) + (a11r * x1r + a11i * x1i);
                acc1i += (a10r * x0i - a10i * x0r) + (a11r * x1i - a11i * x1r);
                r += 64;
            }
            while r < m_rem {
                let x0r = vw_re[v_off + r];
                let x0i = vw_im[v_off + r];
                let a00r = a_re[base0 + r];
                let a00i = a_im[base0 + r];
                acc0r += a00r * x0r + a00i * x0i;
                acc0i += a00r * x0i - a00i * x0r;
                let a10r = a_re[base1 + r];
                let a10i = a_im[base1 + r];
                acc1r += a10r * x0r + a10i * x0i;
                acc1i += a10r * x0i - a10i * x0r;
                r += 32;
            }
            let s0r = plane_sum(acc0r);
            let s0i = plane_sum(acc0i);
            let s1r = plane_sum(acc1r);
            let s1i = plane_sum(acc1i);
            if lane == 0 {
                wv_re[v_off + col0] = s0r;
                wv_im[v_off + col0] = s0i;
                wv_re[v_off + col1] = s1r;
                wv_im[v_off + col1] = s1i;
            }
        } else if col0 < m_rem {
            let base0 = a_off + col0 * lda;
            let mut acc0r = F::new(0.0_f32);
            let mut acc0i = F::new(0.0_f32);
            let mut r = lane;
            while r + 32 < m_rem {
                let x0r = vw_re[v_off + r];
                let x0i = vw_im[v_off + r];
                let x1r = vw_re[v_off + r + 32];
                let x1i = vw_im[v_off + r + 32];
                let a00r = a_re[base0 + r];
                let a00i = a_im[base0 + r];
                let a01r = a_re[base0 + r + 32];
                let a01i = a_im[base0 + r + 32];
                acc0r += (a00r * x0r + a00i * x0i) + (a01r * x1r + a01i * x1i);
                acc0i += (a00r * x0i - a00i * x0r) + (a01r * x1i - a01i * x1r);
                r += 64;
            }
            while r < m_rem {
                let x0r = vw_re[v_off + r];
                let x0i = vw_im[v_off + r];
                let a00r = a_re[base0 + r];
                let a00i = a_im[base0 + r];
                acc0r += a00r * x0r + a00i * x0i;
                acc0i += a00r * x0i - a00i * x0r;
                r += 32;
            }
            let s0r = plane_sum(acc0r);
            let s0i = plane_sum(acc0i);
            if lane == 0 {
                wv_re[v_off + col0] = s0r;
                wv_im[v_off + col0] = s0i;
            }
        }
    } else {
        let k = bx - grid_a;
        let k_base = (c + 1) + k * pm;
        let tid = warp * 32 + lane;
        let mut acc1r = F::new(0.0_f32);
        let mut acc1i = F::new(0.0_f32);
        let mut acc2r = F::new(0.0_f32);
        let mut acc2i = F::new(0.0_f32);
        let mut r = tid;
        while r < m_rem {
            let vcr = vw_re[v_off + r];
            let vci = vw_im[v_off + r];
            let wkr = wv_re[k_base + r];
            let wki = wv_im[k_base + r];
            // conj(W[:, k]) * v_c
            acc1r += wkr * vcr + wki * vci;
            acc1i += wkr * vci - wki * vcr;
            let vkr = vw_re[k_base + r];
            let vki = vw_im[k_base + r];
            // conj(V[:, k]) * v_c
            acc2r += vkr * vcr + vki * vci;
            acc2i += vkr * vci - vki * vcr;
            r += 128;
        }
        let d1r = plane_sum(acc1r);
        let d1i = plane_sum(acc1i);
        let d2r = plane_sum(acc2r);
        let d2i = plane_sum(acc2i);
        if lane == 0 {
            sw[warp] = d1r;
            sw[4 + warp] = d1i;
            sw[8 + warp] = d2r;
            sw[12 + warp] = d2i;
        }
        sync_cube();
        if warp == 0 && lane == 0 {
            let u_base = u_base_u32 as usize;
            scalars[u_base + k] = sw[0] + sw[1] + sw[2] + sw[3];
            scalars[u_base + ZHETRD_NB + k] = sw[4] + sw[5] + sw[6] + sw[7];
            scalars[u_base + 2 * ZHETRD_NB + k] = sw[8] + sw[9] + sw[10] + sw[11];
            scalars[u_base + 3 * ZHETRD_NB + k] = sw[12] + sw[13] + sw[14] + sw[15];
        }
    }
}

/// Fused `zlatrd` step (7 storage buffers `<= 8` WGSL limit):
/// 1. Orthogonalizes `y = wv[:, c] - V_{0:c} u1 - W_{0:c} u2`, scales `p = tau_c * y`, and
///    finalizes `w_c = p - 0.5 * conj(tau_c) * (v_c^H p) * v_c` into both `wv[:, c]` and
///    `vw[:, nb + c]`.
/// 2. If `do_next` (`c + 1 < nb`), immediately updates column `jn = j0 + c + 1` of `A`, records
///    `d[jn]`, and computes the complex Householder reflector `v_{c+1}` into both `vw[:, c + 1]`
///    and `wv[:, nb + c + 1]` inside the same CTA.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
fn zlatrd_finish_w_and_next_col_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    vw_re: &mut [F],
    vw_im: &mut [F],
    wv_re: &mut [F],
    wv_im: &mut [F],
    scalars: &mut [F],
    n_u32: u32,
    lda_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    c_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] sred_len: usize,
    #[comptime] precomputed_u: bool,
    #[comptime] do_next: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let c = c_u32 as usize;
    let pm = n - j0;
    let j = j0 + c;
    let u_base = 4 * n;
    let tr = scalars[2 * n + j];
    let ti = scalars[3 * n + j];

    let mut s_u1_re = Shared::<[F]>::new_slice(ZHETRD_NB);
    let mut s_u1_im = Shared::<[F]>::new_slice(ZHETRD_NB);
    let mut s_u2_re = Shared::<[F]>::new_slice(ZHETRD_NB);
    let mut s_u2_im = Shared::<[F]>::new_slice(ZHETRD_NB);
    let mut s_scalar = Shared::<[F]>::new_slice(4usize);
    let mut sred = Shared::<[F]>::new_slice(sred_len);

    let v_col_base = c * pm;
    let w_col_base = c * pm;
    let vw_w_base = (nb + c) * pm;

    if tid <= c {
        wv_re[w_col_base + tid] = F::new(0.0_f32);
        wv_im[w_col_base + tid] = F::new(0.0_f32);
        vw_re[vw_w_base + tid] = F::new(0.0_f32);
        vw_im[vw_w_base + tid] = F::new(0.0_f32);
    }

    if tr == F::new(0.0_f32) && ti == F::new(0.0_f32) {
        let mut r = c + 1 + tid;
        while r < pm {
            wv_re[w_col_base + r] = F::new(0.0_f32);
            wv_im[w_col_base + r] = F::new(0.0_f32);
            vw_re[vw_w_base + r] = F::new(0.0_f32);
            vw_im[vw_w_base + r] = F::new(0.0_f32);
            r += block_size;
        }
    } else {
        if c > 0 {
            if comptime!(precomputed_u) {
                if tid < c {
                    s_u1_re[tid] = scalars[u_base + tid];
                    s_u1_im[tid] = scalars[u_base + ZHETRD_NB + tid];
                    s_u2_re[tid] = scalars[u_base + 2 * ZHETRD_NB + tid];
                    s_u2_im[tid] = scalars[u_base + 3 * ZHETRD_NB + tid];
                }
            } else {
                let iters = (c + num_warps - 1) / num_warps;
                let mut step = 0usize;
                while step < iters {
                    let k = warp + step * num_warps;
                    let mut acc1r = F::new(0.0_f32);
                    let mut acc1i = F::new(0.0_f32);
                    let mut acc2r = F::new(0.0_f32);
                    let mut acc2i = F::new(0.0_f32);
                    if k < c {
                        let k_base = k * pm;
                        let mut r = c + 1 + lane;
                        while r < pm {
                            let vcr = vw_re[v_col_base + r];
                            let vci = vw_im[v_col_base + r];
                            let wkr = wv_re[k_base + r];
                            let wki = wv_im[k_base + r];
                            acc1r += wkr * vcr + wki * vci;
                            acc1i += wkr * vci - wki * vcr;
                            let vkr = vw_re[k_base + r];
                            let vki = vw_im[k_base + r];
                            acc2r += vkr * vcr + vki * vci;
                            acc2i += vkr * vci - vki * vcr;
                            r += 32;
                        }
                    }
                    let d1r = zhetrd_warp_reduce_sum::<F>(acc1r, lane, warp, &mut sred, use_plane);
                    let d1i = zhetrd_warp_reduce_sum::<F>(acc1i, lane, warp, &mut sred, use_plane);
                    let d2r = zhetrd_warp_reduce_sum::<F>(acc2r, lane, warp, &mut sred, use_plane);
                    let d2i = zhetrd_warp_reduce_sum::<F>(acc2i, lane, warp, &mut sred, use_plane);
                    if k < c && lane == 0 {
                        s_u1_re[k] = d1r;
                        s_u1_im[k] = d1i;
                        s_u2_re[k] = d2r;
                        s_u2_im[k] = d2i;
                    }
                    step += 1;
                }
            }
        }
        sync_cube();

        // Subtract V_{0:c} * u1 + W_{0:c} * u2, scale by tau_c, and accumulate dot = v_c^H p.
        let mut local_pvr = F::new(0.0_f32);
        let mut local_pvi = F::new(0.0_f32);
        let mut r = c + 1 + tid;
        while r < pm {
            let mut yr = wv_re[w_col_base + r];
            let mut yi = wv_im[w_col_base + r];
            let mut k = 0usize;
            while k + 2 <= c {
                let k0 = k * pm + r;
                let k1 = k0 + pm;
                let v0r = vw_re[k0];
                let v0i = vw_im[k0];
                let w0r = wv_re[k0];
                let w0i = wv_im[k0];
                let u10r = s_u1_re[k];
                let u10i = s_u1_im[k];
                let u20r = s_u2_re[k];
                let u20i = s_u2_im[k];
                yr -= (v0r * u10r - v0i * u10i) + (w0r * u20r - w0i * u20i);
                yi -= (v0r * u10i + v0i * u10r) + (w0r * u20i + w0i * u20r);

                let v1r = vw_re[k1];
                let v1i = vw_im[k1];
                let w1r = wv_re[k1];
                let w1i = wv_im[k1];
                let u11r = s_u1_re[k + 1];
                let u11i = s_u1_im[k + 1];
                let u21r = s_u2_re[k + 1];
                let u21i = s_u2_im[k + 1];
                yr -= (v1r * u11r - v1i * u11i) + (w1r * u21r - w1i * u21i);
                yi -= (v1r * u11i + v1i * u11r) + (w1r * u21i + w1i * u21r);
                k += 2;
            }
            while k < c {
                let kb = k * pm + r;
                let vkr = vw_re[kb];
                let vki = vw_im[kb];
                let wkr = wv_re[kb];
                let wki = wv_im[kb];
                let u1r = s_u1_re[k];
                let u1i = s_u1_im[k];
                let u2r = s_u2_re[k];
                let u2i = s_u2_im[k];
                yr -= (vkr * u1r - vki * u1i) + (wkr * u2r - wki * u2i);
                yi -= (vkr * u1i + vki * u1r) + (wkr * u2i + wki * u2r);
                k += 1;
            }
            let pr = tr * yr - ti * yi;
            let pi = tr * yi + ti * yr;
            wv_re[w_col_base + r] = pr;
            wv_im[w_col_base + r] = pi;

            let vcr = vw_re[v_col_base + r];
            let vci = vw_im[v_col_base + r];
            // conj(v_c) * p
            local_pvr += vcr * pr + vci * pi;
            local_pvi += vcr * pi - vci * pr;
            r += block_size;
        }

        let dr = block_reduce_sum::<F>(local_pvr, block_size, use_plane, num_warps);
        let di = block_reduce_sum::<F>(local_pvi, block_size, use_plane, num_warps);
        if tid == 0 {
            // alpha = -0.5 * conj(tau_c) * (v_c^H p)
            s_scalar[0] = F::new(-0.5_f32) * (tr * dr + ti * di);
            s_scalar[1] = F::new(-0.5_f32) * (tr * di - ti * dr);
        }
        sync_cube();
        let ar = s_scalar[0];
        let ai = s_scalar[1];

        let mut r2 = c + 1 + tid;
        while r2 < pm {
            let vcr = vw_re[v_col_base + r2];
            let vci = vw_im[v_col_base + r2];
            let wr = wv_re[w_col_base + r2] + (ar * vcr - ai * vci);
            let wi = wv_im[w_col_base + r2] + (ar * vci + ai * vcr);
            wv_re[w_col_base + r2] = wr;
            wv_im[w_col_base + r2] = wi;
            vw_re[vw_w_base + r2] = wr;
            vw_im[vw_w_base + r2] = wi;
            r2 += block_size;
        }
    }

    // Phase 2: fused column update + scaled complex Householder reflector for `cn = c + 1`.
    if comptime!(do_next) {
        sync_cube();
        let cn = c + 1;
        let jn = j0 + cn;

        if tid < cn {
            s_u1_re[tid] = vw_re[cn + tid * pm];
            s_u1_im[tid] = vw_im[cn + tid * pm];
            s_u2_re[tid] = wv_re[cn + tid * pm];
            s_u2_im[tid] = wv_im[cn + tid * pm];
        }
        sync_cube();

        let col_base = jn * lda;
        let mut r = cn + tid;
        while r < pm {
            let idx = (j0 + r) + col_base;
            let mut val_r = a_re[idx];
            let mut val_i = a_im[idx];
            let mut k = 0usize;
            while k + 2 <= cn {
                let k0 = k * pm + r;
                let k1 = k0 + pm;
                let v0r = vw_re[k0];
                let v0i = vw_im[k0];
                let w0r = wv_re[k0];
                let w0i = wv_im[k0];
                let vk0r = s_u1_re[k];
                let vk0i = s_u1_im[k];
                let wk0r = s_u2_re[k];
                let wk0i = s_u2_im[k];
                // V[r,k]*conj(W[cn,k]) + W[r,k]*conj(V[cn,k])
                val_r -= (v0r * wk0r + v0i * wk0i) + (w0r * vk0r + w0i * vk0i);
                val_i -= (v0i * wk0r - v0r * wk0i) + (w0i * vk0r - w0r * vk0i);

                let v1r = vw_re[k1];
                let v1i = vw_im[k1];
                let w1r = wv_re[k1];
                let w1i = wv_im[k1];
                let vk1r = s_u1_re[k + 1];
                let vk1i = s_u1_im[k + 1];
                let wk1r = s_u2_re[k + 1];
                let wk1i = s_u2_im[k + 1];
                val_r -= (v1r * wk1r + v1i * wk1i) + (w1r * vk1r + w1i * vk1i);
                val_i -= (v1i * wk1r - v1r * wk1i) + (w1i * vk1r - w1r * vk1i);
                k += 2;
            }
            while k < cn {
                let kb = k * pm + r;
                let vr = vw_re[kb];
                let vi = vw_im[kb];
                let wr = wv_re[kb];
                let wi = wv_im[kb];
                let vkr = s_u1_re[k];
                let vki = s_u1_im[k];
                let wkr = s_u2_re[k];
                let wki = s_u2_im[k];
                val_r -= (vr * wkr + vi * wki) + (wr * vkr + wi * vki);
                val_i -= (vi * wkr - vr * wki) + (wi * vkr - wr * vki);
                k += 1;
            }
            a_re[idx] = val_r;
            a_im[idx] = if r == cn { F::new(0.0_f32) } else { val_i };
            r += block_size;
        }
        sync_cube();

        if tid == 0 {
            scalars[jn] = a_re[jn + col_base];
        }

        if jn + 1 < n {
            let mut local_max = F::new(0.0_f32);
            let mut r_m = cn + 1 + tid;
            while r_m < pm {
                let ar = F::abs(a_re[(j0 + r_m) + col_base]);
                let ai = F::abs(a_im[(j0 + r_m) + col_base]);
                let m = if ar > ai { ar } else { ai };
                if m > local_max {
                    local_max = m;
                }
                r_m += block_size;
            }
            let max_abs = block_reduce_max::<F>(local_max, block_size, use_plane, num_warps);
            if tid == 0 {
                s_scalar[0] = max_abs;
            }
            sync_cube();
            let max_val = s_scalar[0];

            let vn_col_base = cn * pm;
            let wv_vn_base = (nb + cn) * pm;

            if max_val == F::new(0.0_f32) {
                if tid == 0 {
                    scalars[n + jn] = F::new(0.0_f32);
                    scalars[2 * n + jn] = F::new(0.0_f32);
                    scalars[3 * n + jn] = F::new(0.0_f32);
                }
                let mut rr = tid;
                while rr < pm {
                    let vr = if rr == cn + 1 {
                        F::new(1.0_f32)
                    } else {
                        F::new(0.0_f32)
                    };
                    vw_re[vn_col_base + rr] = vr;
                    vw_im[vn_col_base + rr] = F::new(0.0_f32);
                    wv_re[wv_vn_base + rr] = vr;
                    wv_im[wv_vn_base + rr] = F::new(0.0_f32);
                    rr += block_size;
                }
            } else {
                let inv_max = F::new(1.0_f32) / max_val;
                let mut local_sq = F::new(0.0_f32);
                let mut r2 = cn + 2 + tid;
                while r2 < pm {
                    let sr = a_re[(j0 + r2) + col_base] * inv_max;
                    let si = a_im[(j0 + r2) + col_base] * inv_max;
                    local_sq += sr * sr + si * si;
                    r2 += block_size;
                }
                let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

                if tid == 0 {
                    let x0r = a_re[(jn + 1) + col_base];
                    let x0i = a_im[(jn + 1) + col_base];
                    if tail_sq == F::new(0.0_f32) && x0i == F::new(0.0_f32) {
                        scalars[n + jn] = x0r;
                        scalars[2 * n + jn] = F::new(0.0_f32);
                        scalars[3 * n + jn] = F::new(0.0_f32);
                        s_scalar[1] = F::new(0.0_f32);
                        s_scalar[2] = F::new(0.0_f32);
                    } else {
                        let x0rs = x0r * inv_max;
                        let x0is = x0i * inv_max;
                        let norm = max_val * F::sqrt(x0rs * x0rs + x0is * x0is + tail_sq);
                        let beta = if x0r >= F::new(0.0_f32) { -norm } else { norm };
                        let ntr = (beta - x0r) / beta;
                        let nti = -x0i / beta;
                        let dr = x0r - beta;
                        let di = x0i;
                        let sr = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                        let si = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                        scalars[n + jn] = beta;
                        scalars[2 * n + jn] = ntr;
                        scalars[3 * n + jn] = nti;
                        a_re[(jn + 1) + col_base] = beta;
                        a_im[(jn + 1) + col_base] = F::new(0.0_f32);
                        s_scalar[1] = sr;
                        s_scalar[2] = si;
                    }
                }
                sync_cube();
                let sr = s_scalar[1];
                let si = s_scalar[2];
                let has_scale = sr != F::new(0.0_f32) || si != F::new(0.0_f32);

                let mut rr = tid;
                while rr < pm {
                    let mut vr = F::new(0.0_f32);
                    let mut vi = F::new(0.0_f32);
                    if rr == cn + 1 {
                        vr = F::new(1.0_f32);
                    } else if rr > cn + 1 && has_scale {
                        let xr = a_re[(j0 + rr) + col_base];
                        let xi = a_im[(j0 + rr) + col_base];
                        vr = xr * sr - xi * si;
                        vi = xr * si + xi * sr;
                        a_re[(j0 + rr) + col_base] = vr;
                        a_im[(j0 + rr) + col_base] = vi;
                    }
                    vw_re[vn_col_base + rr] = vr;
                    vw_im[vn_col_base + rr] = vi;
                    wv_re[wv_vn_base + rr] = vr;
                    wv_im[wv_vn_base + rr] = vi;
                    rr += block_size;
                }
            }
        }
    }
}

/// Hermitian lower-triangular rank-`2k` trailing update (`A_trail -= [V, W] * [W, V]^H`) that
/// mirrors strictly-lower outputs with conjugation to the upper triangle so `A_trail` stays
/// bit-for-bit Hermitian while performing 50% fewer FLOPs and 1 launch instead of 2 full GEMMs.
///
/// Uses `32 x 32` output tiles (`16 x 16` threads, `2 x 2` complex register blocking, `BK = 8`,
/// padded SMEM stride 33: `4.2 KB` in `f32`, `8.4 KB` in `f64` — <= 16 KB WGSL limit, zero f64
/// register spills, and high CTA saturation on `n = 512..1024`). Uses 6 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zhetrd_her2k_herm32_kernel<F: Float>(
    vw_re: &[F],
    vw_im: &[F],
    wv_re: &[F],
    wv_im: &[F],
    a_re: &mut [F],
    a_im: &mut [F],
    trail_u32: u32,
    k_dim_u32: u32,
    v_off_u32: u32,
    pm_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;
    let idx = CUBE_POS_X as usize;

    let disc = (8u32 * (idx as u32) + 1u32) as f32;
    let bi_init = ((f32::sqrt(disc) - 1.0f32) * 0.5f32) as u32;
    let mut bi = bi_init as usize;
    while (bi + 1) * (bi + 2) / 2 <= idx {
        bi += 1;
    }
    while bi * (bi + 1) / 2 > idx {
        bi -= 1;
    }
    let bj = idx - bi * (bi + 1) / 2;

    let trail = trail_u32 as usize;
    let k_dim = k_dim_u32 as usize;
    let v_off = v_off_u32 as usize;
    let pm = pm_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;

    let row0 = bi * 32;
    let col0 = bj * 32;

    let mut sa_re = Shared::<[F]>::new_slice(8usize * 33usize);
    let mut sa_im = Shared::<[F]>::new_slice(8usize * 33usize);
    let mut sb_re = Shared::<[F]>::new_slice(8usize * 33usize);
    let mut sb_im = Shared::<[F]>::new_slice(8usize * 33usize);

    let mut acc00r = F::new(0.0_f32);
    let mut acc00i = F::new(0.0_f32);
    let mut acc01r = F::new(0.0_f32);
    let mut acc01i = F::new(0.0_f32);
    let mut acc10r = F::new(0.0_f32);
    let mut acc10i = F::new(0.0_f32);
    let mut acc11r = F::new(0.0_f32);
    let mut acc11i = F::new(0.0_f32);

    // 256 threads load 32 x 8 = 256 elements (1 coalesced complex element/thread).
    let l_row = tid & 31usize;
    let l_k = tid >> 5usize;
    let gr = row0 + l_row;
    let gc = col0 + l_row;

    let mut k0 = 0usize;
    while k0 < k_dim {
        let gk = k0 + l_k;
        let sidx = l_k * 33 + l_row;
        if gr < trail && gk < k_dim {
            let p = v_off + gr + gk * pm;
            sa_re[sidx] = vw_re[p];
            sa_im[sidx] = vw_im[p];
        } else {
            sa_re[sidx] = F::new(0.0_f32);
            sa_im[sidx] = F::new(0.0_f32);
        }
        if gc < trail && gk < k_dim {
            let p = v_off + gc + gk * pm;
            sb_re[sidx] = wv_re[p];
            sb_im[sidx] = wv_im[p];
        } else {
            sb_re[sidx] = F::new(0.0_f32);
            sb_im[sidx] = F::new(0.0_f32);
        }
        sync_cube();

        #[unroll]
        for p in 0usize..8usize {
            let base = p * 33;
            let a0r = sa_re[base + tx];
            let a0i = sa_im[base + tx];
            let a1r = sa_re[base + tx + 16];
            let a1i = sa_im[base + tx + 16];
            let b0r = sb_re[base + ty];
            let b0i = sb_im[base + ty];
            let b1r = sb_re[base + ty + 16];
            let b1i = sb_im[base + ty + 16];

            // a * conj(b) = (ar*br + ai*bi) + i*(ai*br - ar*bi)
            acc00r += a0r * b0r + a0i * b0i;
            acc00i += a0i * b0r - a0r * b0i;
            acc01r += a0r * b1r + a0i * b1i;
            acc01i += a0i * b1r - a0r * b1i;
            acc10r += a1r * b0r + a1i * b0i;
            acc10i += a1i * b0r - a1r * b0i;
            acc11r += a1r * b1r + a1i * b1i;
            acc11i += a1i * b1r - a1r * b1i;
        }
        sync_cube();
        k0 += 8;
    }

    let r0 = row0 + tx;
    let r1 = r0 + 16;
    let c0 = col0 + ty;
    let c1 = c0 + 16;

    if bi > bj {
        if r0 < trail && c0 < trail {
            let l_idx = a_off + r0 + c0 * lda;
            let u_idx = a_off + c0 + r0 * lda;
            let vr = a_re[l_idx] - acc00r;
            let vi = a_im[l_idx] - acc00i;
            a_re[l_idx] = vr;
            a_im[l_idx] = vi;
            a_re[u_idx] = vr;
            a_im[u_idx] = -vi;
        }
        if r0 < trail && c1 < trail {
            let l_idx = a_off + r0 + c1 * lda;
            let u_idx = a_off + c1 + r0 * lda;
            let vr = a_re[l_idx] - acc01r;
            let vi = a_im[l_idx] - acc01i;
            a_re[l_idx] = vr;
            a_im[l_idx] = vi;
            a_re[u_idx] = vr;
            a_im[u_idx] = -vi;
        }
        if r1 < trail && c0 < trail {
            let l_idx = a_off + r1 + c0 * lda;
            let u_idx = a_off + c0 + r1 * lda;
            let vr = a_re[l_idx] - acc10r;
            let vi = a_im[l_idx] - acc10i;
            a_re[l_idx] = vr;
            a_im[l_idx] = vi;
            a_re[u_idx] = vr;
            a_im[u_idx] = -vi;
        }
        if r1 < trail && c1 < trail {
            let l_idx = a_off + r1 + c1 * lda;
            let u_idx = a_off + c1 + r1 * lda;
            let vr = a_re[l_idx] - acc11r;
            let vi = a_im[l_idx] - acc11i;
            a_re[l_idx] = vr;
            a_im[l_idx] = vi;
            a_re[u_idx] = vr;
            a_im[u_idx] = -vi;
        }
    } else {
        if r0 < trail && c0 < trail && r0 >= c0 {
            let l_idx = a_off + r0 + c0 * lda;
            let vr = a_re[l_idx] - acc00r;
            let vi = a_im[l_idx] - acc00i;
            a_re[l_idx] = vr;
            if r0 > c0 {
                a_im[l_idx] = vi;
                let u_idx = a_off + c0 + r0 * lda;
                a_re[u_idx] = vr;
                a_im[u_idx] = -vi;
            } else {
                a_im[l_idx] = F::new(0.0_f32);
            }
        }
        if r0 < trail && c1 < trail && r0 >= c1 {
            let l_idx = a_off + r0 + c1 * lda;
            let vr = a_re[l_idx] - acc01r;
            let vi = a_im[l_idx] - acc01i;
            a_re[l_idx] = vr;
            if r0 > c1 {
                a_im[l_idx] = vi;
                let u_idx = a_off + c1 + r0 * lda;
                a_re[u_idx] = vr;
                a_im[u_idx] = -vi;
            } else {
                a_im[l_idx] = F::new(0.0_f32);
            }
        }
        if r1 < trail && c0 < trail && r1 >= c0 {
            let l_idx = a_off + r1 + c0 * lda;
            let vr = a_re[l_idx] - acc10r;
            let vi = a_im[l_idx] - acc10i;
            a_re[l_idx] = vr;
            if r1 > c0 {
                a_im[l_idx] = vi;
                let u_idx = a_off + c0 + r1 * lda;
                a_re[u_idx] = vr;
                a_im[u_idx] = -vi;
            } else {
                a_im[l_idx] = F::new(0.0_f32);
            }
        }
        if r1 < trail && c1 < trail && r1 >= c1 {
            let l_idx = a_off + r1 + c1 * lda;
            let vr = a_re[l_idx] - acc11r;
            let vi = a_im[l_idx] - acc11i;
            a_re[l_idx] = vr;
            if r1 > c1 {
                a_im[l_idx] = vi;
                let u_idx = a_off + c1 + r1 * lda;
                a_re[u_idx] = vr;
                a_im[u_idx] = -vi;
            } else {
                a_im[l_idx] = F::new(0.0_f32);
            }
        }
    }
}

/// `64 x 64` Hermitian lower-triangular rank-`2k` trailing update for `f32` (`16 x 16` threads,
/// `4 x 4` complex register tile, `BK = 8`, stride 65: `8.3 KB` SMEM). Mirrors conjugated
/// off-diagonal entries to the upper triangle in a single launch (6 storage buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zhetrd_her2k_herm64_kernel<F: Float>(
    vw_re: &[F],
    vw_im: &[F],
    wv_re: &[F],
    wv_im: &[F],
    a_re: &mut [F],
    a_im: &mut [F],
    trail_u32: u32,
    k_dim_u32: u32,
    v_off_u32: u32,
    pm_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;
    let idx = CUBE_POS_X as usize;

    let disc = (8u32 * (idx as u32) + 1u32) as f32;
    let bi_init = ((f32::sqrt(disc) - 1.0f32) * 0.5f32) as u32;
    let mut bi = bi_init as usize;
    while (bi + 1) * (bi + 2) / 2 <= idx {
        bi += 1;
    }
    while bi * (bi + 1) / 2 > idx {
        bi -= 1;
    }
    let bj = idx - bi * (bi + 1) / 2;

    let trail = trail_u32 as usize;
    let k_dim = k_dim_u32 as usize;
    let v_off = v_off_u32 as usize;
    let pm = pm_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;

    let row0 = bi * 64;
    let col0 = bj * 64;

    let mut sa_re = Shared::<[F]>::new_slice(8usize * 65usize);
    let mut sa_im = Shared::<[F]>::new_slice(8usize * 65usize);
    let mut sb_re = Shared::<[F]>::new_slice(8usize * 65usize);
    let mut sb_im = Shared::<[F]>::new_slice(8usize * 65usize);

    let mut acc_re = Array::<F>::new(16usize);
    let mut acc_im = Array::<F>::new(16usize);
    #[unroll]
    for q in 0usize..16usize {
        acc_re[q] = F::new(0.0_f32);
        acc_im[q] = F::new(0.0_f32);
    }

    // 256 threads load 64 x 8 = 512 elements (2 coalesced loads/thread).
    let l_row = tid & 63usize;
    let l_k0 = tid >> 6usize;
    let gr = row0 + l_row;
    let gc = col0 + l_row;

    let mut k0 = 0usize;
    while k0 < k_dim {
        #[unroll]
        for s in 0usize..2usize {
            let lk = l_k0 + s * 4;
            let gk = k0 + lk;
            let sidx = lk * 65 + l_row;
            if gr < trail && gk < k_dim {
                let p = v_off + gr + gk * pm;
                sa_re[sidx] = vw_re[p];
                sa_im[sidx] = vw_im[p];
            } else {
                sa_re[sidx] = F::new(0.0_f32);
                sa_im[sidx] = F::new(0.0_f32);
            }
            if gc < trail && gk < k_dim {
                let p = v_off + gc + gk * pm;
                sb_re[sidx] = wv_re[p];
                sb_im[sidx] = wv_im[p];
            } else {
                sb_re[sidx] = F::new(0.0_f32);
                sb_im[sidx] = F::new(0.0_f32);
            }
        }
        sync_cube();

        #[unroll]
        for p in 0usize..8usize {
            let base = p * 65;
            let a0r = sa_re[base + tx];
            let a0i = sa_im[base + tx];
            let a1r = sa_re[base + tx + 16];
            let a1i = sa_im[base + tx + 16];
            let a2r = sa_re[base + tx + 32];
            let a2i = sa_im[base + tx + 32];
            let a3r = sa_re[base + tx + 48];
            let a3i = sa_im[base + tx + 48];

            let b0r = sb_re[base + ty];
            let b0i = sb_im[base + ty];
            let b1r = sb_re[base + ty + 16];
            let b1i = sb_im[base + ty + 16];
            let b2r = sb_re[base + ty + 32];
            let b2i = sb_im[base + ty + 32];
            let b3r = sb_re[base + ty + 48];
            let b3i = sb_im[base + ty + 48];

            acc_re[0] += a0r * b0r + a0i * b0i;
            acc_im[0] += a0i * b0r - a0r * b0i;
            acc_re[1] += a0r * b1r + a0i * b1i;
            acc_im[1] += a0i * b1r - a0r * b1i;
            acc_re[2] += a0r * b2r + a0i * b2i;
            acc_im[2] += a0i * b2r - a0r * b2i;
            acc_re[3] += a0r * b3r + a0i * b3i;
            acc_im[3] += a0i * b3r - a0r * b3i;

            acc_re[4] += a1r * b0r + a1i * b0i;
            acc_im[4] += a1i * b0r - a1r * b0i;
            acc_re[5] += a1r * b1r + a1i * b1i;
            acc_im[5] += a1i * b1r - a1r * b1i;
            acc_re[6] += a1r * b2r + a1i * b2i;
            acc_im[6] += a1i * b2r - a1r * b2i;
            acc_re[7] += a1r * b3r + a1i * b3i;
            acc_im[7] += a1i * b3r - a1r * b3i;

            acc_re[8] += a2r * b0r + a2i * b0i;
            acc_im[8] += a2i * b0r - a2r * b0i;
            acc_re[9] += a2r * b1r + a2i * b1i;
            acc_im[9] += a2i * b1r - a2r * b1i;
            acc_re[10] += a2r * b2r + a2i * b2i;
            acc_im[10] += a2i * b2r - a2r * b2i;
            acc_re[11] += a2r * b3r + a2i * b3i;
            acc_im[11] += a2i * b3r - a2r * b3i;

            acc_re[12] += a3r * b0r + a3i * b0i;
            acc_im[12] += a3i * b0r - a3r * b0i;
            acc_re[13] += a3r * b1r + a3i * b1i;
            acc_im[13] += a3i * b1r - a3r * b1i;
            acc_re[14] += a3r * b2r + a3i * b2i;
            acc_im[14] += a3i * b2r - a3r * b2i;
            acc_re[15] += a3r * b3r + a3i * b3i;
            acc_im[15] += a3i * b3r - a3r * b3i;
        }
        sync_cube();
        k0 += 8;
    }

    #[unroll]
    for ri in 0usize..4usize {
        let r = row0 + tx + ri * 16;
        #[unroll]
        for ci in 0usize..4usize {
            let c = col0 + ty + ci * 16;
            let q = ri * 4 + ci;
            if bi > bj {
                if r < trail && c < trail {
                    let l_idx = a_off + r + c * lda;
                    let u_idx = a_off + c + r * lda;
                    let vr = a_re[l_idx] - acc_re[q];
                    let vi = a_im[l_idx] - acc_im[q];
                    a_re[l_idx] = vr;
                    a_im[l_idx] = vi;
                    a_re[u_idx] = vr;
                    a_im[u_idx] = -vi;
                }
            } else if r < trail && c < trail && r >= c {
                let l_idx = a_off + r + c * lda;
                let vr = a_re[l_idx] - acc_re[q];
                let vi = a_im[l_idx] - acc_im[q];
                a_re[l_idx] = vr;
                if r > c {
                    a_im[l_idx] = vi;
                    let u_idx = a_off + c + r * lda;
                    a_re[u_idx] = vr;
                    a_im[u_idx] = -vi;
                } else {
                    a_im[l_idx] = F::new(0.0_f32);
                }
            }
        }
    }
}

/// Unpack `tau_re = scalars[2*n..3*n-1]` and `tau_im = scalars[3*n..4*n-1]` into split-SoA
/// `ComplexDeviceVec` buffers (3 storage buffers).
#[cube(launch_unchecked)]
fn unpack_tau_from_scalars_kernel<F: Float>(
    scalars: &[F],
    tau_re: &mut [F],
    tau_im: &mut [F],
    n_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    if tid + 1 < n {
        tau_re[tid] = scalars[2 * n + tid];
        tau_im[tid] = scalars[3 * n + tid];
    }
}

// ============================================================================
// 1. Hermitian Eigensolver: zheevd
// ============================================================================

type ZhetrdOutput<F> = (
    DeviceVec<F>,
    DeviceVec<F>,
    usize,
    Vec<f64>,
    Vec<f64>,
    Option<ComplexDeviceVec<F>>,
);

/// GPU blocked Hermitian tridiagonalization (`zhetrd`):
/// Copies and Hermitianizes `a` (reading `uplo`) into padded `(h_re, h_im)` with leading
/// dimension `ld_work`, reduces `H = Q_1 T Q_1^H` to real symmetric tridiagonal `(d, e)`, and
/// stores Householder reflectors in `H[j+2..n, j]` with scalars `tau[0..n-1]`.
fn zhetrd_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &ComplexDenseMatrix<F>,
    need_tau: bool,
) -> Result<ZhetrdOutput<F>> {
    let n = a.nrows();
    // Pad power-of-two leading dimensions by 8 elements to eliminate L1/L2 cache-set conflicts.
    let ld_work = if n >= 256 && n.is_multiple_of(16) {
        n + 8
    } else {
        n
    };
    let h_re = DeviceVec::<F>::zeros(client, (ld_work * n).max(1));
    let h_im = DeviceVec::<F>::zeros(client, (ld_work * n).max(1));

    if n == 0 {
        return Ok((h_re, h_im, ld_work, Vec::new(), Vec::new(), None));
    }

    // 1. Copy active triangle into full padded Hermitian workspace `(h_re, h_im)`.
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        hermitize_copy_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.re.raw_buf().as_arg(),
            a.im.raw_buf().as_arg(),
            h_re.as_arg(),
            h_im.as_arg(),
            n as u32,
            a.ld() as u32,
            ld_work as u32,
            uplo == Uplo::Lower,
        );
    }

    if n == 1 {
        let d0 = h_re.to_vec(client)?[0].to_f64().unwrap_or(0.0);
        return Ok((
            h_re,
            h_im,
            ld_work,
            vec![d0],
            Vec::new(),
            if need_tau {
                Some(ComplexDeviceVec::zeros(client, 0))
            } else {
                None
            },
        ));
    }

    let (use_plane, num_warps) = plane_reduce_params(client);
    let use_fast_hemv = use_plane && num_warps == 8;
    let sred_len = if use_plane { 1usize } else { 256usize };
    let is_f32 = core::mem::size_of::<F>() == 4;

    // Double-width panel workspaces for single-launch K = 2*nb Hermitian rank-2k update:
    // vw = [V, W], wv = [W, V].
    let vw_mat = ComplexDenseMatrix::<F>::uninit(client, n, 2 * ZHETRD_NB);
    let wv_mat = ComplexDenseMatrix::<F>::uninit(client, n, 2 * ZHETRD_NB);
    // Packed scalars: [d (n) | e (n) | tau_re (n) | tau_im (n) | u1_re/im, u2_re/im (4*NB)].
    let scalars = DeviceVec::<F>::zeros(client, 4 * n + 4 * ZHETRD_NB);

    let a_re_buf = RawBuf::new(h_re.handle(), h_re.len());
    let a_im_buf = RawBuf::new(h_im.handle(), h_im.len());
    let (vw_re, vw_im) = vw_mat.raw_bufs();
    let (wv_re, wv_im) = wv_mat.raw_bufs();
    let scalars_buf = RawBuf::new(scalars.handle(), scalars.len());

    let c_one = Complex::<F>::one();
    let c_zero = Complex::<F>::zero();

    let mut j0 = 0usize;
    while j0 < n {
        let pm = n - j0;
        let nb = ZHETRD_NB.min(pm);
        let (panel_threads, panel_warps) = if use_fast_hemv && pm >= 512 {
            (512u32, 16usize)
        } else {
            (REDUCE_BLOCK_SIZE, num_warps)
        };

        // Initial column c = 0 complex Householder reflector.
        unsafe {
            zlatrd_col0_householder_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(panel_threads),
                a_re_buf.as_arg(),
                a_im_buf.as_arg(),
                vw_re.as_arg(),
                vw_im.as_arg(),
                wv_re.as_arg(),
                wv_im.as_arg(),
                scalars_buf.as_arg(),
                n as u32,
                ld_work as u32,
                j0 as u32,
                nb as u32,
                panel_threads as usize,
                use_plane,
                panel_warps,
            );
        }

        for c in 0..nb {
            let j = j0 + c;
            let m_rem = n - (j + 1);
            if m_rem > 0 {
                // Step 2: y = A[j+1..n, j+1..n] * v_c = A^H * v_c (and u1/u2 dots in parallel).
                if use_fast_hemv {
                    let grid_a = m_rem.div_ceil(8);
                    let grid_total = (grid_a + c) as u32;
                    unsafe {
                        zhetrd_hemv_u_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(grid_total, 1, 1),
                            CubeDim::new_2d(32, 4),
                            a_re_buf.as_arg(),
                            a_im_buf.as_arg(),
                            vw_re.as_arg(),
                            vw_im.as_arg(),
                            wv_re.as_arg(),
                            wv_im.as_arg(),
                            scalars_buf.as_arg(),
                            ((j + 1) + (j + 1) * ld_work) as u32,
                            ld_work as u32,
                            m_rem as u32,
                            pm as u32,
                            c as u32,
                            grid_a as u32,
                            (4 * n) as u32,
                        );
                    }
                } else {
                    zgemv_submatrix(
                        client,
                        ComplexOp::ConjTrans,
                        m_rem,
                        m_rem,
                        c_one,
                        a_re_buf,
                        a_im_buf,
                        (j + 1) + (j + 1) * ld_work,
                        ld_work,
                        vw_re,
                        vw_im,
                        (c + 1) + c * pm,
                        c_zero,
                        wv_re,
                        wv_im,
                        (c + 1) + c * pm,
                    );
                }

                // Step 3 (fused): finish w_c + update & Householder next column (c + 1 < nb).
                let do_next = c + 1 < nb;
                unsafe {
                    zlatrd_finish_w_and_next_col_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(panel_threads),
                        a_re_buf.as_arg(),
                        a_im_buf.as_arg(),
                        vw_re.as_arg(),
                        vw_im.as_arg(),
                        wv_re.as_arg(),
                        wv_im.as_arg(),
                        scalars_buf.as_arg(),
                        n as u32,
                        ld_work as u32,
                        j0 as u32,
                        nb as u32,
                        c as u32,
                        panel_threads as usize,
                        use_plane,
                        panel_warps,
                        sred_len,
                        use_fast_hemv,
                        do_next,
                    );
                }
            }
        }

        // Single-launch Hermitian lower-triangle trailing rank-2k update (50% FLOPs, mirrors conj
        // to upper triangle so A_trail stays bit-for-bit Hermitian).
        let trail = n - (j0 + nb);
        if trail > 0 {
            let trail_off = (j0 + nb) + (j0 + nb) * ld_work;
            let nt64 = trail.div_ceil(64);
            let tri64 = (nt64 * (nt64 + 1)) / 2;
            if is_f32 && tri64 >= 64 {
                unsafe {
                    zhetrd_her2k_herm64_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(tri64 as u32, 1, 1),
                        CubeDim::new_2d(16, 16),
                        vw_re.as_arg(),
                        vw_im.as_arg(),
                        wv_re.as_arg(),
                        wv_im.as_arg(),
                        a_re_buf.as_arg(),
                        a_im_buf.as_arg(),
                        trail as u32,
                        (2 * nb) as u32,
                        nb as u32,
                        pm as u32,
                        trail_off as u32,
                        ld_work as u32,
                    );
                }
            } else {
                let nt32 = trail.div_ceil(32);
                let tri32 = (nt32 * (nt32 + 1)) / 2;
                unsafe {
                    zhetrd_her2k_herm32_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(tri32 as u32, 1, 1),
                        CubeDim::new_2d(16, 16),
                        vw_re.as_arg(),
                        vw_im.as_arg(),
                        wv_re.as_arg(),
                        wv_im.as_arg(),
                        a_re_buf.as_arg(),
                        a_im_buf.as_arg(),
                        trail as u32,
                        (2 * nb) as u32,
                        nb as u32,
                        pm as u32,
                        trail_off as u32,
                        ld_work as u32,
                    );
                }
            }
        }

        j0 += nb;
    }

    let tau_opt = if need_tau {
        let tau = ComplexDeviceVec::<F>::uninit(client, n - 1);
        let (t_re, t_im) = tau.raw_bufs();
        let (cc_t, cd_t) = launch_config_1d(n - 1);
        unsafe {
            unpack_tau_from_scalars_kernel::launch_unchecked::<F>(
                client,
                cc_t,
                cd_t,
                scalars_buf.as_arg(),
                t_re.as_arg(),
                t_im.as_arg(),
                n as u32,
            );
        }
        Some(tau)
    } else {
        None
    };

    // Single D2H readback for both `d[0..n]` and `e[0..n-1]`.
    let scalars_host = scalars.to_vec(client)?;
    let d_f64: Vec<f64> = scalars_host[0..n]
        .iter()
        .map(|v| v.to_f64().unwrap_or(0.0))
        .collect();
    let e_f64: Vec<f64> = scalars_host[n..2 * n - 1]
        .iter()
        .map(|v| v.to_f64().unwrap_or(0.0))
        .collect();
    Ok((h_re, h_im, ld_work, d_f64, e_f64, tau_opt))
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pack_real_subrows_to_complex_padded_kernel<F: Float>(
    z_re: &[F],
    pad_re: &mut [F],
    pad_im: &mut [F],
    n_u32: u32,
    ldz_u32: u32,
    m_pad_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    let ldz = ldz_u32 as usize;
    let m_pad = m_pad_u32 as usize;
    let total = m_pad * n;
    if tid < total {
        let r = tid % m_pad;
        let c = tid / m_pad;
        let zero = F::new(0.0_f32);
        if r + 1usize < n {
            pad_re[tid] = z_re[(r + 1usize) + c * ldz];
        } else {
            pad_re[tid] = zero;
        }
        pad_im[tid] = zero;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn unpack_complex_padded_subrows_kernel<F: Float>(
    pad_re: &[F],
    pad_im: &[F],
    q_re: &mut [F],
    q_im: &mut [F],
    n_u32: u32,
    ldq_u32: u32,
    m_pad_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    let ldq = ldq_u32 as usize;
    let m_pad = m_pad_u32 as usize;
    let total = n * n;
    if tid < total {
        let r = tid % n;
        let c = tid / n;
        let dst = r + c * ldq;
        if r == 0usize {
            q_im[dst] = F::new(0.0_f32);
        } else {
            let src = (r - 1usize) + c * m_pad;
            q_re[dst] = pad_re[src];
            q_im[dst] = pad_im[src];
        }
    }
}

/// Compute all eigenvalues (and optionally unitary eigenvectors) of an `n × n` Hermitian dense
/// matrix `A` (`ZHEEVD` / `CHEEVD`): `A = Q Λ Qᴴ` (`A Q = Q Λ`).
///
/// Designed for **Hermitian** matrices (`A = Aᴴ`, such as quantum-mechanical Hamiltonians,
/// density-functional Kohn–Sham operators, Hermitian covariance matrices, and acoustic/elastic
/// Hermitian pencils). Because `A` is Hermitian, all eigenvalues are guaranteed to be strictly
/// real and the eigenvectors can be chosen unitary (`Qᴴ Q = I`).
///
/// # Algorithm
///
/// Follows the three-stage LAPACK `ZHEEVD` divide-and-conquer pipeline on GPU:
/// 1. **Hermitization**: copies the triangle selected by `uplo` into a cache-conflict-padded full
///    Hermitian workspace `H` (mirroring off-diagonal entries with complex conjugation and zeroing
///    diagonal imaginary parts).
/// 2. **Blocked Hermitian tridiagonalization (`ZHETRD` / `ZLATRD`)**: reduces `H = Q₁ T Q₁ᴴ`
///    into a real symmetric tridiagonal matrix `T = tridiag(e, d, e)` using panel width 32,
///    fused multi-column Hermitian HEMV + parallel panel dot-product kernels, fused column update
///    and Householder kernels, and single-launch lower-triangle Hermitian rank-`2k` updates
///    (`A_trail -= [V, W] [W, V]ᴴ`).
/// 3. **Tridiagonal eigensolve and back-transformation**:
///    - For [`EigJob::ValuesOnly`], computes the eigenvalues of `T` via implicit-shift QL
///      iteration (`DSTERF`-style).
///    - For [`EigJob::ValuesAndVectors`], computes `T = Z Λ Zᵀ` using Cuppen's tridiagonal
///      divide-and-conquer algorithm (`DSTEDC` / Gu–Eisenstat secular solver on GPU) and
///      back-transforms the real eigenvectors `Z` into complex unitary eigenvectors
///      `Q = Q₁ Z` via blocked Householder application (`ZUNMQR`).
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to launch GPU kernels and transfer scalar results.
/// - `uplo`: selects which triangle of `a` is read ([`Uplo::Lower`] or [`Uplo::Upper`]); the
///   opposite triangle is ignored and reconstructed by conjugate symmetry, and the imaginary
///   part of the diagonal is treated as zero.
/// - `job`: [`EigJob::ValuesOnly`] to compute only the real eigenvalues, or
///   [`EigJob::ValuesAndVectors`] to also compute the `n × n` unitary eigenvector matrix `Q`.
/// - `a`: input `n × n` complex Hermitian [`ComplexDenseMatrix`]; left unmodified.
///
/// # Returns
///
/// A [`ComplexEigenResult`] containing the `n` real eigenvalues sorted in ascending order and,
/// when `job == EigJob::ValuesAndVectors`, the unitary eigenvector matrix `Q` satisfying
/// `A Q = Q Λ` and `Qᴴ Q = I`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::DeviceError`] if host-device readback of the tridiagonal diagonal or
///   off-diagonal entries fails.
///
/// # References
///
/// - J. J. M. Cuppen (1981), *A divide and conquer method for the symmetric tridiagonal
///   eigenproblem*, Numerische Mathematik 36(2), 177–195.
/// - M. Gu & S. C. Eisenstat (1995), *A divide-and-conquer algorithm for the symmetric
///   tridiagonal eigenproblem*, SIAM J. Matrix Anal. Appl. 16(1), 172–191.
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations* (4th ed.), Johns Hopkins
///   University Press, Chapter 8.
/// - E. Anderson, Z. Bai, C. Bischof, S. Blackford, J. Demmel, J. Dongarra, J. Du Croz,
///   A. Greenbaum, S. Hammarling, A. McKenney, & D. Sorensen (1999), *LAPACK Users' Guide*
///   (3rd ed.), SIAM (`ZHEEVD` / `ZHETRD` / `ZUNMQR`).
pub fn zheevd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    job: EigJob,
    a: &ComplexDenseMatrix<F>,
) -> Result<ComplexEigenResult<F>> {
    crate::context::require_float_support::<F>(client, "zheevd")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zheevd (A must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if n == 0 {
        return Ok(ComplexEigenResult {
            eigenvalues: DeviceVec::zeros(client, 0),
            eigenvectors: match job {
                EigJob::ValuesOnly => None,
                EigJob::ValuesAndVectors => Some(ComplexDenseMatrix::zeros(client, 0, 0)),
            },
        });
    }
    if n == 1 {
        let a_host = a.to_col_major(client)?;
        let evals = DeviceVec::from_slice(client, &[a_host[0].re]);
        let evecs = match job {
            EigJob::ValuesOnly => None,
            EigJob::ValuesAndVectors => Some(ComplexDenseMatrix::identity(client, 1)),
        };
        return Ok(ComplexEigenResult {
            eigenvalues: evals,
            eigenvectors: evecs,
        });
    }

    // 1+2. Hermitize into padded workspace and run GPU blocked tridiagonalization H = Q_1 T Q_1^H.
    let need_vecs = matches!(job, EigJob::ValuesAndVectors);
    let (h_re_dev, h_im_dev, ld_work, d, e, tau_opt) = zhetrd_gpu(client, uplo, a, need_vecs)?;

    // 3. Real symmetric tridiagonal eigensolver (reusing `tridiag_ql` / Cuppen `tridiag_stedc_gpu`).
    match job {
        EigJob::ValuesOnly => {
            let (vals_f64, _) = tridiag_ql(&d, &e, false);
            let vals_f: Vec<F> = vals_f64.into_iter().map(f64_to_scalar::<F>).collect();
            Ok(ComplexEigenResult {
                eigenvalues: DeviceVec::from_slice(client, &vals_f),
                eigenvectors: None,
            })
        }
        EigJob::ValuesAndVectors => {
            let (vals_f64, z_real) = tridiag_stedc_gpu::<F>(client, &d, &e);
            let vals_f: Vec<F> = vals_f64.into_iter().map(f64_to_scalar::<F>).collect();
            let evals = DeviceVec::from_slice(client, &vals_f);

            // Start Q = Z (real matrix, im = 0), then apply Q_1 to rows 1..n via `zunmqr_submatrix`.
            let h_re = RawBuf::new(h_re_dev.handle(), h_re_dev.len());
            let h_im = RawBuf::new(h_im_dev.handle(), h_im_dev.len());
            let tau = tau_opt.expect("tau computed when need_vecs is true");
            let (t_re, t_im) = tau.raw_bufs();
            let m_pad = (n - 1).next_multiple_of(4);
            let q = if core::mem::size_of::<F>() == 4 && n >= 256 && ld_work > m_pad && (n & 3) == 0
            {
                // Pack Z[1..n, 0..n] into 4-aligned zero-padded `m_pad × n` buffer so every wide
                // `zunmqr` GEMM satisfies `c_offset % 4 == 0`, `m % 4 == 0`, and `ld % 4 == 0`
                // (enabling 4M double-buffered vec4 GEMM). Extra reflector rows in `H[n..1+m_pad]`
                // are already zero-padded by `zhetrd_gpu`.
                let q_pad = ComplexDenseMatrix::<F>::uninit(client, m_pad, n);
                let (pad_re, pad_im) = q_pad.raw_bufs();
                let (cc_p, cd_p) = launch_config_1d(m_pad * n);
                unsafe {
                    pack_real_subrows_to_complex_padded_kernel::launch_unchecked::<F>(
                        client,
                        cc_p,
                        cd_p,
                        z_real.raw_buf().as_arg(),
                        pad_re.as_arg(),
                        pad_im.as_arg(),
                        n as u32,
                        z_real.ld() as u32,
                        m_pad as u32,
                    );
                }
                zunmqr_submatrix::<F>(
                    client,
                    Side::Left,
                    ComplexOp::NoTrans,
                    m_pad,
                    n,
                    n - 1,
                    h_re,
                    h_im,
                    1,
                    ld_work,
                    t_re,
                    t_im,
                    0,
                    pad_re,
                    pad_im,
                    0,
                    m_pad,
                );
                let q_im = DenseMatrix::<F>::uninit(client, n, n);
                let q_out = ComplexDenseMatrix::from_parts(z_real, q_im)?;
                let (q_re, q_im_b) = q_out.raw_bufs();
                let (cc_u, cd_u) = launch_config_1d(n * n);
                unsafe {
                    unpack_complex_padded_subrows_kernel::launch_unchecked::<F>(
                        client,
                        cc_u,
                        cd_u,
                        pad_re.as_arg(),
                        pad_im.as_arg(),
                        q_re.as_arg(),
                        q_im_b.as_arg(),
                        n as u32,
                        q_out.ld() as u32,
                        m_pad as u32,
                    );
                }
                q_out
            } else {
                let q_im = DenseMatrix::<F>::zeros(client, n, n);
                let q_out = ComplexDenseMatrix::from_parts(z_real, q_im)?;
                let (q_re, q_im_b) = q_out.raw_bufs();
                zunmqr_submatrix::<F>(
                    client,
                    Side::Left,
                    ComplexOp::NoTrans,
                    n - 1,
                    n,
                    n - 1,
                    h_re,
                    h_im,
                    1,
                    ld_work,
                    t_re,
                    t_im,
                    0,
                    q_re,
                    q_im_b,
                    1,
                    q_out.ld(),
                );
                q_out
            };
            Ok(ComplexEigenResult {
                eigenvalues: evals,
                eigenvectors: Some(q),
            })
        }
    }
}

// ============================================================================
// 2. Generalized Hermitian-Definite Eigensolver: zhegvd
// ============================================================================

/// Compute all eigenvalues (and optionally generalized eigenvectors) of an `n × n` Hermitian-definite
/// generalized eigenproblem (`ZHEGVD` / `CHEGVD`).
///
/// Solves one of three generalized eigenproblems selected by `itype`, where `A = Aᴴ` is
/// Hermitian and `B = Bᴴ ≻ 0` is Hermitian positive definite:
///
/// - [`GenEigType::AxEqLambdaBx`]: `A x = λ B x` (standard generalized pencil, e.g.,
///   non-orthogonal basis Kohn–Sham / DFT eigenproblems `H ψ = ε S ψ` or Hermitian
///   finite-element eigenproblems `K u = λ M u`), with eigenvectors normalized so `Xᴴ B X = I`.
/// - [`GenEigType::AbxEqLambdaX`]: `A B x = λ x`, with eigenvectors normalized so `Xᴴ B X = I`.
/// - [`GenEigType::BaxEqLambdaX`]: `B A x = λ x`, with eigenvectors normalized so `Xᴴ B⁻¹ X = I`.
///
/// Because `A` is Hermitian and `B` is Hermitian positive definite, all eigenvalues `λ` are
/// strictly real.
///
/// # Algorithm
///
/// Follows the LAPACK `ZHEGVD` reduction-to-standard-form pipeline on GPU:
/// 1. **Hermitization & Cholesky factorization (`ZPOTRF`)**: mirrors the active triangle
///    (`uplo`) of `A` and `B` into full Hermitian workspaces and computes the lower Cholesky
///    factorization `B = L Lᴴ`.
/// 2. **Reduction to standard Hermitian form**:
///    - For [`GenEigType::AxEqLambdaBx`], forms `C = L⁻¹ A L⁻ᴴ` via two triangular solves
///      (`ZTRSM`).
///    - For [`GenEigType::AbxEqLambdaX`] and [`GenEigType::BaxEqLambdaX`], forms `C = Lᴴ A L`
///      via complex matrix multiplications (`ZGEMM`) after zeroing the strict upper triangle of
///      the Cholesky factor `L`.
/// 3. **Standard Hermitian eigensolve**: calls [`zheevd`] on `C` to obtain `C Z = Z Λ`.
/// 4. **Eigenvector back-transformation** (when `job == EigJob::ValuesAndVectors`):
///    - For [`GenEigType::AxEqLambdaBx`] and [`GenEigType::AbxEqLambdaX`], solves `Lᴴ X = Z`
///      (`X = L⁻ᴴ Z`) via `ZTRSM`.
///    - For [`GenEigType::BaxEqLambdaX`], computes `X = L Z` via `ZGEMM`.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to launch GPU kernels and transfer scalar results.
/// - `itype`: generalized eigenproblem formulation ([`GenEigType::AxEqLambdaBx`],
///   [`GenEigType::AbxEqLambdaX`], or [`GenEigType::BaxEqLambdaX`]).
/// - `uplo`: selects which triangle ([`Uplo::Lower`] or [`Uplo::Upper`]) of `a` and `b` is
///   read; the opposite triangle is ignored and reconstructed by conjugate symmetry.
/// - `job`: [`EigJob::ValuesOnly`] to compute only eigenvalues, or
///   [`EigJob::ValuesAndVectors`] to also back-transform the `n × n` generalized eigenvector
///   matrix `X`.
/// - `a`: input `n × n` Hermitian [`ComplexDenseMatrix`]; left unmodified.
/// - `b`: input `n × n` Hermitian positive-definite [`ComplexDenseMatrix`]; left unmodified.
///
/// # Returns
///
/// A [`ComplexEigenResult`] containing the `n` strictly real eigenvalues in ascending order
/// and, when `job == EigJob::ValuesAndVectors`, the `n × n` generalized eigenvector matrix `X`.
///
/// # Errors
///
/// - [`LibreSparseError::DimensionMismatch`] if `a` or `b` is not square or their dimensions
///   do not match (`a.ncols() != n || b.nrows() != n || b.ncols() != n`).
/// - [`LibreSparseError::NotPositiveDefinite`] if `b` is not Hermitian positive definite
///   during the Cholesky factorization `B = L Lᴴ` (`zpotrf`).
/// - [`LibreSparseError::DeviceError`] if underlying GPU kernel or readback operations fail.
///
/// # References
///
/// - J. J. M. Cuppen (1981), *A divide and conquer method for the symmetric tridiagonal
///   eigenproblem*, Numerische Mathematik 36(2), 177–195.
/// - M. Gu & S. C. Eisenstat (1995), *A divide-and-conquer algorithm for the symmetric
///   tridiagonal eigenproblem*, SIAM J. Matrix Anal. Appl. 16(1), 172–191.
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations* (4th ed.), Johns Hopkins
///   University Press, Section 8.7.1.
/// - E. Anderson, Z. Bai, C. Bischof, S. Blackford, J. Demmel, J. Dongarra, J. Du Croz,
///   A. Greenbaum, S. Hammarling, A. McKenney, & D. Sorensen (1999), *LAPACK Users' Guide*
///   (3rd ed.), SIAM (`ZHEGVD` / `ZHEGST` / `ZPOTRF` / `ZHEEVD`).
pub fn zhegvd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    itype: GenEigType,
    uplo: Uplo,
    job: EigJob,
    a: &ComplexDenseMatrix<F>,
    b: &ComplexDenseMatrix<F>,
) -> Result<ComplexEigenResult<F>> {
    crate::context::require_float_support::<F>(client, "zhegvd")?;
    let n = a.nrows();
    if a.ncols() != n || b.nrows() != n || b.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zhegvd (A and B must be square of equal size)",
            expected: n,
            actual: b.nrows(),
        });
    }
    if n == 0 {
        return zheevd(client, uplo, job, a);
    }

    // 1. Build full Hermitian copies of A and B, and factor B = L L^H.
    let a_full = ComplexDenseMatrix::<F>::uninit(client, n, n);
    let mut b_chol = ComplexDenseMatrix::<F>::uninit(client, n, n);
    let (cc, cd) = launch_config_1d(n * n);
    let from_lower = uplo == Uplo::Lower;
    unsafe {
        hermitize_copy_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            a.re.raw_buf().as_arg(),
            a.im.raw_buf().as_arg(),
            a_full.re.raw_buf().as_arg(),
            a_full.im.raw_buf().as_arg(),
            n as u32,
            a.ld() as u32,
            a_full.ld() as u32,
            from_lower,
        );
        hermitize_copy_kernel::launch_unchecked::<F>(
            client,
            cc.clone(),
            cd,
            b.re.raw_buf().as_arg(),
            b.im.raw_buf().as_arg(),
            b_chol.re.raw_buf().as_arg(),
            b_chol.im.raw_buf().as_arg(),
            n as u32,
            b.ld() as u32,
            b_chol.ld() as u32,
            from_lower,
        );
    }
    zpotrf(client, Uplo::Lower, &mut b_chol)?;

    // 2. Reduce to standard Hermitian problem C z = lambda z.
    let c = match itype {
        GenEigType::AxEqLambdaBx => {
            let mut work = a_full;
            ztrsm(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::NoTrans,
                Diag::NonUnit,
                Complex::one(),
                &b_chol,
                &mut work,
            )?;
            ztrsm(
                client,
                Side::Right,
                Uplo::Lower,
                ComplexOp::ConjTrans,
                Diag::NonUnit,
                Complex::one(),
                &b_chol,
                &mut work,
            )?;
            work
        }
        GenEigType::AbxEqLambdaX | GenEigType::BaxEqLambdaX => {
            // Zero strict upper triangle of b_chol so b_chol is exact L.
            unsafe {
                zero_strict_tri_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    b_chol.re.raw_buf().as_arg(),
                    b_chol.im.raw_buf().as_arg(),
                    n as u32,
                    b_chol.ld() as u32,
                    true,
                );
            }
            let mut tmp = ComplexDenseMatrix::<F>::uninit(client, n, n);
            let mut out = ComplexDenseMatrix::<F>::uninit(client, n, n);
            zgemm(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                Complex::one(),
                &a_full,
                &b_chol,
                Complex::zero(),
                &mut tmp,
            )?;
            zgemm(
                client,
                ComplexOp::ConjTrans,
                ComplexOp::NoTrans,
                Complex::one(),
                &b_chol,
                &tmp,
                Complex::zero(),
                &mut out,
            )?;
            out
        }
    };

    // 3. Solve standard Hermitian eigenproblem C Z = Z Lambda.
    let mut res = zheevd(client, Uplo::Lower, job, &c)?;

    // 4. Back-transform eigenvectors.
    if let Some(ref mut z) = res.eigenvectors {
        match itype {
            GenEigType::AxEqLambdaBx | GenEigType::AbxEqLambdaX => {
                // X = L^{-H} Z
                ztrsm(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    ComplexOp::ConjTrans,
                    Diag::NonUnit,
                    Complex::one(),
                    &b_chol,
                    z,
                )?;
            }
            GenEigType::BaxEqLambdaX => {
                // X = L Z (b_chol already has strict upper triangle zeroed)
                let mut x = ComplexDenseMatrix::<F>::uninit(client, n, n);
                zgemm(
                    client,
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    Complex::one(),
                    &b_chol,
                    z,
                    Complex::zero(),
                    &mut x,
                )?;
                *z = x;
            }
        }
    }

    Ok(res)
}

// ============================================================================
// 3. Complex Thin SVD: zgesvd
// ============================================================================

const ZGEBRD_NB: usize = 32;

/// Update column `j = j0 + k` of `A` (`rows j..m`) with pending `0..k` panel updates in `zlabrd`:
/// `A[j..m, j] -= U[k.., 0..k] * Y[k, 0..k]^H + X[k.., 0..k] * V[k, 0..k]^H`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlabrd_update_col_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    u_re: &[F],
    u_im: &[F],
    y_re: &[F],
    y_im: &[F],
    x_re: &[F],
    x_im: &[F],
    v_re: &[F],
    v_im: &[F],
    a_col_off_u32: u32,
    col_len_u32: u32,
    ld_u_u32: u32,
    ld_v_u32: u32,
    k_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let k = k_u32 as usize;
    let col_len = col_len_u32 as usize;
    let ld_u = ld_u_u32 as usize;
    let ld_v = ld_v_u32 as usize;
    if tid < col_len {
        let r = k + tid;
        let a_idx = a_col_off_u32 as usize + tid;
        let mut ar = a_re[a_idx];
        let mut ai = a_im[a_idx];
        let mut p = 0usize;
        while p < k {
            let ur = u_re[r + p * ld_u];
            let ui = u_im[r + p * ld_u];
            let yr = y_re[k + p * ld_v];
            let yi = y_im[k + p * ld_v];
            let xr = x_re[r + p * ld_u];
            let xi = x_im[r + p * ld_u];
            let vr = v_re[k + p * ld_v];
            let vi = v_im[k + p * ld_v];
            // u * conj(y) + x * conj(v)
            ar -= (ur * yr + ui * yi) + (xr * vr + xi * vi);
            ai -= (ui * yr - ur * yi) + (xi * vr - xr * vi);
            p += 1usize;
        }
        a_re[a_idx] = ar;
        a_im[a_idx] = ai;
    }
}

/// Update row `j = j0 + k` of `A` (`cols j+1..n`) with pending updates and store the CONJUGATED
/// row vector `r^H` contiguously into `row_buf[0..row_len]` for right `zlarfg`:
/// `A[j, c] -= sum_{p=0..=k} U[k, p] * conj(Y[c, p]) + sum_{p=0..k} X[k, p] * conj(V[c, p])`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlabrd_update_row_and_conj_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    u_re: &[F],
    u_im: &[F],
    y_re: &[F],
    y_im: &[F],
    x_re: &[F],
    x_im: &[F],
    v_re: &[F],
    v_im: &[F],
    row_buf_re: &mut [F],
    row_buf_im: &mut [F],
    j_u32: u32,
    lda_u32: u32,
    row_len_u32: u32,
    ld_u_u32: u32,
    ld_v_u32: u32,
    k_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let k = k_u32 as usize;
    let row_len = row_len_u32 as usize;
    let ld_u = ld_u_u32 as usize;
    let ld_v = ld_v_u32 as usize;
    if tid < row_len {
        let c_loc = k + 1usize + tid;
        let j = j_u32 as usize;
        let c_glob = j + 1usize + tid;
        let a_idx = j + c_glob * (lda_u32 as usize);
        let mut ar = a_re[a_idx];
        let mut ai = a_im[a_idx];

        let mut p = 0usize;
        while p <= k {
            let ur = u_re[k + p * ld_u];
            let ui = u_im[k + p * ld_u];
            let yr = y_re[c_loc + p * ld_v];
            let yi = y_im[c_loc + p * ld_v];
            // u * conj(y)
            ar -= ur * yr + ui * yi;
            ai -= ui * yr - ur * yi;
            p += 1usize;
        }
        let mut q = 0usize;
        while q < k {
            let xr = x_re[k + q * ld_u];
            let xi = x_im[k + q * ld_u];
            let vr = v_re[c_loc + q * ld_v];
            let vi = v_im[c_loc + q * ld_v];
            // x * conj(v)
            ar -= xr * vr + xi * vi;
            ai -= xi * vr - xr * vi;
            q += 1usize;
        }
        a_re[a_idx] = ar;
        a_im[a_idx] = ai;
        // Store conjugated row entry into row_buf so zlarfg produces P_k with r * P_k = beta * e_0^T.
        row_buf_re[tid] = ar;
        row_buf_im[tid] = -ai;
    }
}

/// Fused single-CTA panel orthogonalization and `tau` scaling for `zlabrd` (`Y` and `X` columns):
/// 1. `u1[p] = A1[:, p]^H * vec` (`p in 0..k1`), `u2[p] = A2[:, p]^H * vec` (`p in 0..k2`),
///    where `vec` lives in `A1` (`!vec_in_a2`) or `A2` (`vec_in_a2`) at `vec_off`.
/// 2. `out[i] = tau[j] * (out[i] - sum_{p<k1} B1[i, p]*u1[p] - sum_{p<k2} B2[i, p]*u2[p])`,
///    where `out` lives in `B1` (`!out_in_b2`) or `B2` (`out_in_b2`) at `out_off`.
///
/// Replaces 4 `zgemv_submatrix` launches + `zscale_slice_by_tau_kernel` with 1 launch (zero buffer
/// aliasing across all 4 matrices `A1, A2, B1, B2`, 4.5 KB SMEM in `f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlabrd_orth_and_scale_kernel<F: Float>(
    a1_re: &[F],
    a1_im: &[F],
    a2_re: &[F],
    a2_im: &[F],
    b1_re: &mut [F],
    b1_im: &mut [F],
    b2_re: &mut [F],
    b2_im: &mut [F],
    tau_re: &[F],
    tau_im: &[F],
    a_row_off_u32: u32,
    b_row_off_u32: u32,
    vec_off_u32: u32,
    out_off_u32: u32,
    dot_len_u32: u32,
    out_len_u32: u32,
    ld_a_u32: u32,
    ld_b_u32: u32,
    k1_u32: u32,
    k2_u32: u32,
    j_u32: u32,
    #[comptime] vec_in_a2: bool,
    #[comptime] out_in_b2: bool,
) {
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let a_row_off = a_row_off_u32 as usize;
    let b_row_off = b_row_off_u32 as usize;
    let vec_off = vec_off_u32 as usize;
    let out_off = out_off_u32 as usize;
    let dot_len = dot_len_u32 as usize;
    let out_len = out_len_u32 as usize;
    let ld_a = ld_a_u32 as usize;
    let ld_b = ld_b_u32 as usize;
    let k1 = k1_u32 as usize;
    let k2 = k2_u32 as usize;

    let mut s1_re = Shared::<[F]>::new_slice(256usize);
    let mut s1_im = Shared::<[F]>::new_slice(256usize);
    let mut s2_re = Shared::<[F]>::new_slice(256usize);
    let mut s2_im = Shared::<[F]>::new_slice(256usize);
    let mut u1_re = Shared::<[F]>::new_slice(32usize);
    let mut u1_im = Shared::<[F]>::new_slice(32usize);
    let mut u2_re = Shared::<[F]>::new_slice(32usize);
    let mut u2_im = Shared::<[F]>::new_slice(32usize);

    if k1 > 0usize || k2 > 0usize {
        let p = tid >> 3usize;
        let lane = tid & 7usize;
        let mut d1r = F::new(0.0_f32);
        let mut d1i = F::new(0.0_f32);
        let mut d2r = F::new(0.0_f32);
        let mut d2i = F::new(0.0_f32);
        if p < k1 || p < k2 {
            let p_base = a_row_off + p * ld_a;
            let mut i = lane;
            while i < dot_len {
                let vr = if comptime!(vec_in_a2) {
                    a2_re[vec_off + i]
                } else {
                    a1_re[vec_off + i]
                };
                let vi = if comptime!(vec_in_a2) {
                    a2_im[vec_off + i]
                } else {
                    a1_im[vec_off + i]
                };
                if p < k1 {
                    let a1r = a1_re[p_base + i];
                    let a1i = a1_im[p_base + i];
                    d1r += a1r * vr + a1i * vi;
                    d1i += a1r * vi - a1i * vr;
                }
                if p < k2 {
                    let a2r = a2_re[p_base + i];
                    let a2i = a2_im[p_base + i];
                    d2r += a2r * vr + a2i * vi;
                    d2i += a2r * vi - a2i * vr;
                }
                i += 8usize;
            }
        }
        s1_re[tid] = d1r;
        s1_im[tid] = d1i;
        s2_re[tid] = d2r;
        s2_im[tid] = d2i;
        sync_cube();

        if tid < 32usize {
            let b = tid * 8usize;
            if tid < k1 {
                let mut a1r = F::new(0.0_f32);
                let mut a1i = F::new(0.0_f32);
                #[unroll]
                for l in 0..8usize {
                    a1r += s1_re[b + l];
                    a1i += s1_im[b + l];
                }
                u1_re[tid] = a1r;
                u1_im[tid] = a1i;
            }
            if tid < k2 {
                let mut a2r = F::new(0.0_f32);
                let mut a2i = F::new(0.0_f32);
                #[unroll]
                for l in 0..8usize {
                    a2r += s2_re[b + l];
                    a2i += s2_im[b + l];
                }
                u2_re[tid] = a2r;
                u2_im[tid] = a2i;
            }
        }
        sync_cube();
    }

    let tr = tau_re[j_u32 as usize];
    let ti = tau_im[j_u32 as usize];
    let mut i = tid;
    while i < out_len {
        let mut wr = if comptime!(out_in_b2) {
            b2_re[out_off + i]
        } else {
            b1_re[out_off + i]
        };
        let mut wi = if comptime!(out_in_b2) {
            b2_im[out_off + i]
        } else {
            b1_im[out_off + i]
        };
        let mut p = 0usize;
        while p < k1 {
            let p_base = b_row_off + p * ld_b;
            let br = b1_re[p_base + i];
            let bi = b1_im[p_base + i];
            let cr = u1_re[p];
            let ci = u1_im[p];
            wr -= br * cr - bi * ci;
            wi -= br * ci + bi * cr;
            p += 1usize;
        }
        let mut q = 0usize;
        while q < k2 {
            let q_base = b_row_off + q * ld_b;
            let br = b2_re[q_base + i];
            let bi = b2_im[q_base + i];
            let cr = u2_re[q];
            let ci = u2_im[q];
            wr -= br * cr - bi * ci;
            wi -= br * ci + bi * cr;
            q += 1usize;
        }
        let sr = tr * wr - ti * wi;
        let si = tr * wi + ti * wr;
        if comptime!(out_in_b2) {
            b2_re[out_off + i] = sr;
            b2_im[out_off + i] = si;
        } else {
            b1_re[out_off + i] = sr;
            b1_im[out_off + i] = si;
        }
        i += stride;
    }
}

/// Copy right reflector column `V[k+1..n_rem, k]` into column `j` of packed `v_ref` (`(n-1) x (n-1)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn copy_right_reflector_kernel<F: Float>(
    v_re: &[F],
    v_im: &[F],
    vref_re: &mut [F],
    vref_im: &mut [F],
    v_off_u32: u32,
    vref_off_u32: u32,
    len_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    if tid < len_u32 as usize {
        vref_re[vref_off_u32 as usize + tid] = v_re[v_off_u32 as usize + tid];
        vref_im[vref_off_u32 as usize + tid] = v_im[v_off_u32 as usize + tid];
    }
}

type ZgebrdOutput<F> = (
    Vec<f64>,
    Vec<f64>,
    ComplexDeviceVec<F>,
    ComplexDenseMatrix<F>,
    ComplexDeviceVec<F>,
);

/// GPU blocked complex upper bidiagonalization (`zgebrd`, `m >= n`):
/// Reduces `a` (`m x n`) to real upper bidiagonal `(d, e)`.
/// - Left reflectors `u_j` are stored in strict lower triangle of `a` with `tau_q` (length `n`).
/// - Right reflectors `v_j` are stored in `v_ref` (`(n-1) x (n-1)` lower triangle) with `tau_p` (length `n - 1`).
fn zgebrd_gpu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut ComplexDenseMatrix<F>,
) -> Result<ZgebrdOutput<F>> {
    let m = a.nrows();
    let n = a.ncols();
    let d_dev = DeviceVec::<F>::zeros(client, n);
    let e_dev = DeviceVec::<F>::zeros(client, n.saturating_sub(1));
    let tau_q = ComplexDeviceVec::<F>::zeros(client, n);
    let tau_p = ComplexDeviceVec::<F>::zeros(client, n.saturating_sub(1));
    let v_ref = ComplexDenseMatrix::<F>::zeros(client, n.saturating_sub(1), n.saturating_sub(1));

    if n == 0 {
        return Ok((Vec::new(), Vec::new(), tau_q, v_ref, tau_p));
    }

    let lda = a.ld();
    let (a_re, a_im) = a.raw_bufs();
    let (tq_re, tq_im) = tau_q.raw_bufs();
    let (tp_re, tp_im) = tau_p.raw_bufs();
    let (vref_re, vref_im) = v_ref.raw_bufs();

    // Preallocate panel workspaces once outside the panel loop (zero per-panel allocations).
    let ld_u = m;
    let ld_v = n;
    let u_mat = ComplexDenseMatrix::<F>::uninit(client, ld_u, ZGEBRD_NB);
    let y_mat = ComplexDenseMatrix::<F>::uninit(client, ld_v, ZGEBRD_NB);
    let x_mat = ComplexDenseMatrix::<F>::uninit(client, ld_u, ZGEBRD_NB);
    let v_mat = ComplexDenseMatrix::<F>::uninit(client, ld_v, ZGEBRD_NB);
    let (u_re, u_im) = u_mat.raw_bufs();
    let (y_re, y_im) = y_mat.raw_bufs();
    let (x_re, x_im) = x_mat.raw_bufs();
    let (v_re, v_im) = v_mat.raw_bufs();

    let row_buf = ComplexDeviceVec::<F>::uninit(client, n);
    let (rb_re, rb_im) = row_buf.raw_bufs();

    let c_one = Complex::one();
    let c_zero = Complex::zero();
    let c_neg_one = Complex::from_real(-F::one());

    let mut j0 = 0usize;
    while j0 < n {
        let jb = (n - j0).min(ZGEBRD_NB);

        for k in 0..jb {
            let j = j0 + k;
            let col_len = m - j;
            let row_len = n - (j + 1);

            // 1. Update column j with pending 0..k updates.
            if k > 0 {
                let (cc, cd) = launch_config_1d(col_len);
                unsafe {
                    zlabrd_update_col_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        a_re.as_arg(),
                        a_im.as_arg(),
                        u_re.as_arg(),
                        u_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        x_re.as_arg(),
                        x_im.as_arg(),
                        v_re.as_arg(),
                        v_im.as_arg(),
                        (j + j * lda) as u32,
                        col_len as u32,
                        ld_u as u32,
                        ld_v as u32,
                        k as u32,
                    );
                }
            }

            // 2. Left Householder reflector on A[j..m, j] -> d[j], tau_q[j], U[k..m_rem, k].
            let u_col_off = k + k * ld_u;
            unsafe {
                zlarfg_vec_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    u_re.as_arg(),
                    u_im.as_arg(),
                    d_dev.as_arg(),
                    tq_re.as_arg(),
                    tq_im.as_arg(),
                    (j + j * lda) as u32,
                    u_col_off as u32,
                    col_len as u32,
                    j as u32,
                    true,
                );
            }

            // 3. Compute Y[k+1..n_rem, k] = tau_q[j] * A_curr[j..m, j+1..n]^H * u_k.
            if row_len > 0 {
                let y_col_off = k + 1 + k * ld_v;
                zgemv_submatrix(
                    client,
                    ComplexOp::ConjTrans,
                    col_len,
                    row_len,
                    c_one,
                    a_re,
                    a_im,
                    j + (j + 1) * lda,
                    lda,
                    u_re,
                    u_im,
                    u_col_off,
                    c_zero,
                    y_re,
                    y_im,
                    y_col_off,
                );
                // Fused panel cross-terms + tau_q scaling:
                // Y[:, k] = tau_q[j] * (Y[:, k] - Y_{0:k}(U_{0:k}^H u_k) - V_{0:k}(X_{0:k}^H u_k))
                unsafe {
                    zlabrd_orth_and_scale_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        u_re.as_arg(),
                        u_im.as_arg(),
                        x_re.as_arg(),
                        x_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        v_re.as_arg(),
                        v_im.as_arg(),
                        tq_re.as_arg(),
                        tq_im.as_arg(),
                        k as u32,
                        (k + 1) as u32,
                        u_col_off as u32,
                        y_col_off as u32,
                        col_len as u32,
                        row_len as u32,
                        ld_u as u32,
                        ld_v as u32,
                        k as u32,
                        k as u32,
                        j as u32,
                        false,
                        false,
                    );
                }

                // 4. Update row j (cols j+1..n) and copy conjugated row into row_buf.
                let (cc, cd) = launch_config_1d(row_len);
                unsafe {
                    zlabrd_update_row_and_conj_kernel::launch_unchecked::<F>(
                        client,
                        cc.clone(),
                        cd,
                        a_re.as_arg(),
                        a_im.as_arg(),
                        u_re.as_arg(),
                        u_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        x_re.as_arg(),
                        x_im.as_arg(),
                        v_re.as_arg(),
                        v_im.as_arg(),
                        rb_re.as_arg(),
                        rb_im.as_arg(),
                        j as u32,
                        lda as u32,
                        row_len as u32,
                        ld_u as u32,
                        ld_v as u32,
                        k as u32,
                    );
                }

                // 5. Right Householder reflector on row_buf[0..row_len] -> e[j], tau_p[j], V[k+1..n_rem, k].
                let v_col_off = k + 1 + k * ld_v;
                unsafe {
                    zlarfg_vec_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        rb_re.as_arg(),
                        rb_im.as_arg(),
                        v_re.as_arg(),
                        v_im.as_arg(),
                        e_dev.as_arg(),
                        tp_re.as_arg(),
                        tp_im.as_arg(),
                        0u32,
                        v_col_off as u32,
                        row_len as u32,
                        j as u32,
                        false,
                    );
                    // Save right reflector column j into v_ref[j..n-1, j].
                    copy_right_reflector_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        v_re.as_arg(),
                        v_im.as_arg(),
                        vref_re.as_arg(),
                        vref_im.as_arg(),
                        v_col_off as u32,
                        (j + j * (n - 1)) as u32,
                        row_len as u32,
                    );
                }

                // 6. Compute X[k+1..m_rem, k] = tau_p[j] * A_after_left[j+1..m, j+1..n] * v_k.
                let sub_m = m - (j + 1);
                if sub_m > 0 {
                    let x_col_off = k + 1 + k * ld_u;
                    zgemv_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        sub_m,
                        row_len,
                        c_one,
                        a_re,
                        a_im,
                        (j + 1) + (j + 1) * lda,
                        lda,
                        v_re,
                        v_im,
                        v_col_off,
                        c_zero,
                        x_re,
                        x_im,
                        x_col_off,
                    );
                    // Fused panel cross-terms + tau_p scaling:
                    // X[:, k] = tau_p[j] * (X[:, k] - U_{0..=k}(Y_{0..=k}^H v_k) - X_{0:k}(V_{0:k}^H v_k))
                    unsafe {
                        zlabrd_orth_and_scale_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            v_re.as_arg(),
                            v_im.as_arg(),
                            u_re.as_arg(),
                            u_im.as_arg(),
                            x_re.as_arg(),
                            x_im.as_arg(),
                            tp_re.as_arg(),
                            tp_im.as_arg(),
                            (k + 1) as u32,
                            (k + 1) as u32,
                            v_col_off as u32,
                            x_col_off as u32,
                            row_len as u32,
                            sub_m as u32,
                            ld_v as u32,
                            ld_u as u32,
                            (k + 1) as u32,
                            k as u32,
                            j as u32,
                            true,
                            true,
                        );
                    }
                }
            }
        }

        // 7. Trailing BLAS-3 update: A_trail -= U_trail * Y_trail^H + X_trail * V_trail^H
        let rem_m = m - (j0 + jb);
        let rem_n = n - (j0 + jb);
        if rem_m > 0 && rem_n > 0 {
            let a_trail_off = (j0 + jb) + (j0 + jb) * lda;
            zgemm_submatrix(
                client,
                ComplexOp::NoTrans,
                ComplexOp::ConjTrans,
                rem_m,
                rem_n,
                jb,
                c_neg_one,
                u_re,
                u_im,
                jb,
                ld_u,
                y_re,
                y_im,
                jb,
                ld_v,
                c_one,
                a_re,
                a_im,
                a_trail_off,
                lda,
            );
            zgemm_submatrix(
                client,
                ComplexOp::NoTrans,
                ComplexOp::ConjTrans,
                rem_m,
                rem_n,
                jb,
                c_neg_one,
                x_re,
                x_im,
                jb,
                ld_u,
                v_re,
                v_im,
                jb,
                ld_v,
                c_one,
                a_re,
                a_im,
                a_trail_off,
                lda,
            );
        }

        j0 += jb;
    }

    let d_f: Vec<F> = d_dev.to_vec(client)?;
    let e_f: Vec<F> = e_dev.to_vec(client)?;
    let d_f64: Vec<f64> = d_f.into_iter().map(|v| v.to_f64().unwrap_or(0.0)).collect();
    let e_f64: Vec<f64> = e_f.into_iter().map(|v| v.to_f64().unwrap_or(0.0)).collect();
    Ok((d_f64, e_f64, tau_q, v_ref, tau_p))
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_upper_r_complex_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    n_u32: u32,
    src_ld_u32: u32,
    dst_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    if tid < n * n {
        let r = tid % n;
        let c = tid / n;
        let didx = r + c * (dst_ld_u32 as usize);
        if r <= c {
            let sidx = r + c * (src_ld_u32 as usize);
            dst_re[didx] = src_re[sidx];
            dst_im[didx] = src_im[sidx];
        } else {
            dst_re[didx] = F::new(0.0_f32);
            dst_im[didx] = F::new(0.0_f32);
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pad_top_rows_complex_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    m_u32: u32,
    n_u32: u32,
    src_ld_u32: u32,
    dst_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    if tid < m * n {
        let r = tid % m;
        let c = tid / m;
        let didx = r + c * (dst_ld_u32 as usize);
        if r < n {
            let sidx = r + c * (src_ld_u32 as usize);
            dst_re[didx] = src_re[sidx];
            dst_im[didx] = src_im[sidx];
        } else {
            dst_re[didx] = F::new(0.0_f32);
            dst_im[didx] = F::new(0.0_f32);
        }
    }
}

fn zgesvd_tall_or_square<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: SvdJob,
    a: &ComplexDenseMatrix<F>,
) -> Result<ComplexSvdResult<F>> {
    let m = a.nrows();
    let n = a.ncols();
    debug_assert!(m >= n);
    if n == 0 {
        return Ok(ComplexSvdResult {
            s: DeviceVec::zeros(client, 0),
            u: match job {
                SvdJob::ValuesOnly => None,
                SvdJob::Thin => Some(ComplexDenseMatrix::zeros(client, m, 0)),
            },
            vt: match job {
                SvdJob::ValuesOnly => None,
                SvdJob::Thin => Some(ComplexDenseMatrix::zeros(client, 0, n)),
            },
        });
    }

    // Tall-skinny QR pre-reduction when m > 1.6 * n.
    if m * 5 > n * 8 && n >= 16 {
        let mut qr_mat = a.clone_device(client)?;
        let qr_tau = zgeqrf(client, &mut qr_mat)?;
        let r_mat = ComplexDenseMatrix::<F>::uninit(client, n, n);
        let (cc, cd) = launch_config_1d(n * n);
        unsafe {
            extract_upper_r_complex_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                qr_mat.re.raw_buf().as_arg(),
                qr_mat.im.raw_buf().as_arg(),
                r_mat.re.raw_buf().as_arg(),
                r_mat.im.raw_buf().as_arg(),
                n as u32,
                qr_mat.ld() as u32,
                r_mat.ld() as u32,
            );
        }
        let mut inner = zgesvd_tall_or_square(client, job, &r_mat)?;
        if let Some(u_r) = inner.u {
            let mut u_full = ComplexDenseMatrix::<F>::uninit(client, m, n);
            let (cc_p, cd_p) = launch_config_1d(m * n);
            unsafe {
                pad_top_rows_complex_kernel::launch_unchecked::<F>(
                    client,
                    cc_p,
                    cd_p,
                    u_r.re.raw_buf().as_arg(),
                    u_r.im.raw_buf().as_arg(),
                    u_full.re.raw_buf().as_arg(),
                    u_full.im.raw_buf().as_arg(),
                    m as u32,
                    n as u32,
                    u_r.ld() as u32,
                    u_full.ld() as u32,
                );
            }
            zunmqr(
                client,
                Side::Left,
                ComplexOp::NoTrans,
                &qr_mat,
                &qr_tau,
                &mut u_full,
            )?;
            inner.u = Some(u_full);
        }
        return Ok(inner);
    }

    let mut work = a.clone_device(client)?;
    let (d, e, tau_q, v_ref, tau_p) = zgebrd_gpu(client, &mut work)?;

    let want_vecs = matches!(job, SvdJob::Thin);
    let (sigma_f64, u_b_f64, v_b_f64) = bidiag_svd::<F>(client, &d, &e, want_vecs);
    let sigma_f: Vec<F> = sigma_f64.into_iter().map(f64_to_scalar::<F>).collect();
    let s_dev = DeviceVec::from_slice(client, &sigma_f);

    if !want_vecs {
        return Ok(ComplexSvdResult {
            s: s_dev,
            u: None,
            vt: None,
        });
    }

    // Form U = Q_L * [U_B; 0] (m x n).
    let mut u_re_host = vec![F::zero(); m * n];
    for c in 0..n {
        for r in 0..n {
            u_re_host[r + c * m] = f64_to_scalar::<F>(u_b_f64[r + c * n]);
        }
    }
    let u_re_mat = DenseMatrix::from_col_major(client, m, n, &u_re_host)?;
    let u_im_mat = DenseMatrix::zeros(client, m, n);
    let u_mat = ComplexDenseMatrix::from_parts(u_re_mat, u_im_mat)?;
    let (w_re, w_im) = work.raw_bufs();
    let (tq_re, tq_im) = tau_q.raw_bufs();
    let (u_re, u_im) = u_mat.raw_bufs();
    zunmqr_submatrix::<F>(
        client,
        Side::Left,
        ComplexOp::NoTrans,
        m,
        n,
        n,
        w_re,
        w_im,
        0,
        work.ld(),
        tq_re,
        tq_im,
        0,
        u_re,
        u_im,
        0,
        u_mat.ld(),
    );

    // Form V^H = V_B^T * Q_R^H (n x n).
    // Note: v_b_f64 is col-major V_B, so V_B^T[r, c] = V_B[c, r] = v_b_f64[c + r * n].
    let mut vt_re_host = vec![F::zero(); n * n];
    for c in 0..n {
        for r in 0..n {
            vt_re_host[r + c * n] = f64_to_scalar::<F>(v_b_f64[c + r * n]);
        }
    }
    let vt_re_mat = DenseMatrix::from_col_major(client, n, n, &vt_re_host)?;
    let vt_im_mat = DenseMatrix::zeros(client, n, n);
    let vt_mat = ComplexDenseMatrix::from_parts(vt_re_mat, vt_im_mat)?;
    if n > 1 {
        let (vr_re, vr_im) = v_ref.raw_bufs();
        let (tp_re, tp_im) = tau_p.raw_bufs();
        let (vt_re, vt_im) = vt_mat.raw_bufs();
        zunmqr_submatrix::<F>(
            client,
            Side::Right,
            ComplexOp::ConjTrans,
            n,
            n - 1,
            n - 1,
            vr_re,
            vr_im,
            0,
            v_ref.ld(),
            tp_re,
            tp_im,
            0,
            vt_re,
            vt_im,
            n, // col offset 1 * ld_vt (= n)
            vt_mat.ld(),
        );
    }

    Ok(ComplexSvdResult {
        s: s_dev,
        u: Some(u_mat),
        vt: Some(vt_mat),
    })
}

/// Compute the thin Singular Value Decomposition of a general complex `m × n` dense matrix `A`
/// (`ZGESVD` / `CGESVD`): `A = U Σ Vᴴ`.
///
/// Works for arbitrary rectangular (`m ≥ n` or `m < n`) complex matrices with no symmetry or
/// Hermitian structure required. Typical applications include MIMO channel decomposition,
/// beamforming and array signal processing, low-rank matrix approximation, principal component
/// analysis on complex data, and complex Moore–Penrose pseudoinverses.
///
/// # Algorithm
///
/// Follows the LAPACK `ZGESVD` bidiagonal reduction pipeline on GPU:
/// 1. **Wide-matrix handling (`m < n`)**: computes the conjugate transpose `Aᴴ` (`n × m`),
///    runs the tall/square SVD `Aᴴ = Uₕ Σ Vₕᴴ`, and transposes back (`U = (Vₕᴴ)ᴴ`,
///    `Vᴴ = Uₕᴴ`).
/// 2. **Tall-skinny QR pre-reduction (`m > 1.6 n` and `n ≥ 16`)**: factors `A = Q R` via
///    blocked complex Householder QR (`ZGEQRF`), computes the SVD of the square `n × n` upper
///    triangular factor `R = Uᵣ Σ Vᴴ`, and forms `U = Q [Uᵣ; 0]` via `ZUNMQR`.
/// 3. **Blocked upper bidiagonalization (`ZGEBRD` / `ZLABRD`)**: reduces `A = Q_L B Q_Rᴴ` into
///    a real upper bidiagonal matrix `B` with diagonal `d` and superdiagonal `e` using panel
///    width 32, fused single-CTA GPU orthogonalization/scaling kernels, and BLAS-3 trailing
///    updates (`A_trail -= U Yᴴ + X Vᴴ`).
/// 4. **Bidiagonal SVD & unitary back-transformation**: computes `B = U_B Σ V_Bᵀ` using the
///    real bidiagonal SVD solver, and when [`SvdJob::Thin`] is requested, forms
///    `U = Q_L [U_B; 0]` and `Vᴴ = V_Bᵀ Q_Rᴴ` via blocked complex Householder multiplication
///    (`ZUNMQR`).
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to launch GPU kernels and transfer scalar results.
/// - `job`: [`SvdJob::ValuesOnly`] to compute only the `min(m, n)` singular values, or
///   [`SvdJob::Thin`] to also compute the thin unitary factors `U` (`m × min(m, n)`) and
///   `Vᴴ` (`min(m, n) × n`).
/// - `a`: input `m × n` general complex [`ComplexDenseMatrix`]; left unmodified.
///
/// # Returns
///
/// A [`ComplexSvdResult`] containing the strictly real, non-negative singular values `s`
/// sorted in descending order (`σ₀ ≥ σ₁ ≥ … ≥ σₖ₋₁ ≥ 0`, where `k = min(m, n)`) and, when
/// `job == SvdJob::Thin`, the unitary singular vector matrices `u` and `vt` (`Vᴴ`).
///
/// # Errors
///
/// - [`LibreSparseError::DeviceError`] if underlying GPU allocations, kernels, or host-device
///   readbacks fail.
/// - [`LibreSparseError::DimensionMismatch`] or [`LibreSparseError::InvalidMatrix`] if an
///   internal matrix validation fails.
///
/// # References
///
/// - G. H. Golub & C. F. Van Loan (2013), *Matrix Computations* (4th ed.), Johns Hopkins
///   University Press, Section 8.6.
/// - E. Anderson, Z. Bai, C. Bischof, S. Blackford, J. Demmel, J. Dongarra, J. Du Croz,
///   A. Greenbaum, S. Hammarling, A. McKenney, & D. Sorensen (1999), *LAPACK Users' Guide*
///   (3rd ed.), SIAM (`ZGESVD` / `ZGEBRD` / `ZLABRD` / `ZGEQRF` / `ZUNMQR`).
pub fn zgesvd<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    job: SvdJob,
    a: &ComplexDenseMatrix<F>,
) -> Result<ComplexSvdResult<F>> {
    crate::context::require_float_support::<F>(client, "zgesvd")?;
    let m = a.nrows();
    let n = a.ncols();
    if m >= n {
        return zgesvd_tall_or_square(client, job, a);
    }
    // Wide matrix (m < n): compute SVD of A^H (n x m) = U_h * S * V_h^H,
    // then A = V_h * S * U_h^H => U = (V_h^H)^H, V^H = U_h^H.
    let ah = ComplexDenseMatrix::<F>::uninit(client, n, m);
    let (cc, cd) = launch_config_1d(m * n);
    unsafe {
        complex_conj_transpose_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a.re.raw_buf().as_arg(),
            a.im.raw_buf().as_arg(),
            ah.re.raw_buf().as_arg(),
            ah.im.raw_buf().as_arg(),
            m as u32,
            n as u32,
            a.ld() as u32,
            ah.ld() as u32,
        );
    }
    let res_h = zgesvd_tall_or_square(client, job, &ah)?;
    let (u, vt) = match (res_h.u, res_h.vt) {
        (Some(uh), Some(vth)) => {
            // U = (vth)^H (m x m)
            let u_out = ComplexDenseMatrix::<F>::uninit(client, m, m);
            let (cc_u, cd_u) = launch_config_1d(m * m);
            unsafe {
                complex_conj_transpose_kernel::launch_unchecked::<F>(
                    client,
                    cc_u,
                    cd_u,
                    vth.re.raw_buf().as_arg(),
                    vth.im.raw_buf().as_arg(),
                    u_out.re.raw_buf().as_arg(),
                    u_out.im.raw_buf().as_arg(),
                    m as u32,
                    m as u32,
                    vth.ld() as u32,
                    u_out.ld() as u32,
                );
            }
            // V^H = (uh)^H (m x n)
            let vt_out = ComplexDenseMatrix::<F>::uninit(client, m, n);
            let (cc_v, cd_v) = launch_config_1d(n * m);
            unsafe {
                complex_conj_transpose_kernel::launch_unchecked::<F>(
                    client,
                    cc_v,
                    cd_v,
                    uh.re.raw_buf().as_arg(),
                    uh.im.raw_buf().as_arg(),
                    vt_out.re.raw_buf().as_arg(),
                    vt_out.im.raw_buf().as_arg(),
                    n as u32,
                    m as u32,
                    uh.ld() as u32,
                    vt_out.ld() as u32,
                );
            }
            (Some(u_out), Some(vt_out))
        }
        _ => (None, None),
    };
    Ok(ComplexSvdResult { s: res_h.s, u, vt })
}
