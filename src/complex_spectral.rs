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

use crate::complex::{
    Complex, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, cdiv_im, cdiv_re, zgemm,
    zgemm_submatrix, zgemv_submatrix, ztrsm,
};
use crate::complex_dense::{zgeqrf, zpotrf, zunmqr, zunmqr_submatrix};
use crate::dense::DenseMatrix;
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
pub struct ComplexEigenResult<R: Runtime, F: Float> {
    /// Strictly real eigenvalues sorted in ascending order (`λ₀ ≤ λ₁ ≤ … ≤ λₙ₋₁`),
    /// stored on the device as a vector of length `n`.
    pub eigenvalues: DeviceVec<R, F>,
    /// Complex eigenvector matrix (`n × n`) whose `j`-th column corresponds to
    /// `eigenvalues[j]`.
    ///
    /// Populated (`Some`) when [`EigJob::ValuesAndVectors`] is requested and `None` when
    /// [`EigJob::ValuesOnly`] is requested. Unitary (`Qᴴ Q = I`) for [`zheevd`], or
    /// `B`-/`B⁻¹`-orthonormal for [`zhegvd`].
    pub eigenvectors: Option<ComplexDenseMatrix<R, F>>,
}

/// Result of a complex thin Singular Value Decomposition ([`zgesvd`]): `A = U Σ Vᴴ`.
///
/// For an arbitrary general complex `m × n` matrix `A` with `k = min(m, n)`, this container
/// holds the real non-negative singular values `σ₀ ≥ σ₁ ≥ … ≥ σₖ₋₁ ≥ 0` and, when
/// [`SvdJob::Thin`] is selected, the thin left singular vectors `U` (`m × k`, `Uᴴ U = Iₖ`)
/// and conjugate-transposed right singular vectors `Vᴴ` (`k × n`, `Vᴴ V = Iₖ`).
pub struct ComplexSvdResult<R: Runtime, F: Float> {
    /// Strictly real, non-negative singular values sorted in descending order
    /// (`σ₀ ≥ σ₁ ≥ … ≥ σₖ₋₁ ≥ 0`), stored on the device as a vector of length `min(m, n)`.
    pub s: DeviceVec<R, F>,
    /// Thin left unitary singular vector matrix `U` of shape `m × min(m, n)` satisfying
    /// `Uᴴ U = I`.
    ///
    /// Populated (`Some`) when [`SvdJob::Thin`] is requested and `None` when
    /// [`SvdJob::ValuesOnly`] is requested.
    pub u: Option<ComplexDenseMatrix<R, F>>,
    /// Conjugate-transposed thin right unitary singular vector matrix `Vᴴ` of shape
    /// `min(m, n) × n` satisfying `Vᴴ V = I`.
    ///
    /// Populated (`Some`) when [`SvdJob::Thin`] is requested and `None` when
    /// [`SvdJob::ValuesOnly`] is requested. Note that rows of `vt` are the conjugate
    /// transposes of the right singular vectors `vⱼ`.
    pub vt: Option<ComplexDenseMatrix<R, F>>,
}

// ============================================================================
// Shared GPU Helper Kernels for zhetrd / zgebrd / zhegvd / zgesvd
// ============================================================================

/// Mirror one triangle (`uplo`) of a Hermitian matrix into both triangles with conjugation,
/// forcing the diagonal imaginary part to zero.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn hermitize_copy_kernel<F: Float>(
    src_re: &Array<F>,
    src_im: &Array<F>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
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
            dst_im[didx] = F::new(0.0);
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
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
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
            a_re[idx] = F::new(0.0);
            a_im[idx] = F::new(0.0);
        }
    }
}

/// Conjugate transpose an `m x n` complex matrix into an `n x m` complex matrix.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn complex_conj_transpose_kernel<F: Float>(
    src_re: &Array<F>,
    src_im: &Array<F>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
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
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    v_re: &mut Array<F>,
    v_im: &mut Array<F>,
    beta_out: &mut Array<F>,
    tau_re_out: &mut Array<F>,
    tau_im_out: &mut Array<F>,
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

    let mut s_sum = SharedMemory::<F>::new(256usize);
    let mut s_scale = SharedMemory::<F>::new(2usize);

    let mut acc = F::new(0.0);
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
        if sigma == F::new(0.0) && x0i == F::new(0.0) {
            beta_out[out_idx] = x0r;
            tau_re_out[out_idx] = F::new(0.0);
            tau_im_out[out_idx] = F::new(0.0);
            s_scale[0] = F::new(0.0);
            s_scale[1] = F::new(0.0);
            v_re[v_off] = F::new(1.0);
            v_im[v_off] = F::new(0.0);
        } else {
            let norm = F::sqrt(x0r * x0r + x0i * x0i + sigma);
            let beta = if x0r >= F::new(0.0) { -norm } else { norm };
            let tr = (beta - x0r) / beta;
            let ti = -x0i / beta;
            let dr = x0r - beta;
            let di = x0i;
            let sr = cdiv_re::<F>(F::new(1.0), F::new(0.0), dr, di);
            let si = cdiv_im::<F>(F::new(1.0), F::new(0.0), dr, di);
            beta_out[out_idx] = beta;
            tau_re_out[out_idx] = tr;
            tau_im_out[out_idx] = ti;
            s_scale[0] = sr;
            s_scale[1] = si;
            v_re[v_off] = F::new(1.0);
            v_im[v_off] = F::new(0.0);
            if comptime!(write_back_x) {
                x_re[x_off] = beta;
                x_im[x_off] = F::new(0.0);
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

/// Apply pending `k` panel rank-2 updates to column `j` of `A` in `zlatrd`:
/// `A[j..n, j] -= sum_{p=0..k} (V[k.., p] * conj(W[k, p]) + W[k.., p] * conj(V[k, p]))`
/// and record `d[j] = A[j, j].re`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlatrd_update_col_kernel<F: Float>(
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    v_re: &Array<F>,
    v_im: &Array<F>,
    w_re: &Array<F>,
    w_im: &Array<F>,
    d_out: &mut Array<F>,
    a_col_off_u32: u32,
    n_rem_u32: u32,
    ld_vw_u32: u32,
    k_u32: u32,
    j_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let k = k_u32 as usize;
    let n_rem = n_rem_u32 as usize;
    let ld_vw = ld_vw_u32 as usize;
    let col_len = n_rem - k;
    if tid < col_len {
        let r = k + tid;
        let a_idx = a_col_off_u32 as usize + tid;
        let mut ar = a_re[a_idx];
        let mut ai = a_im[a_idx];
        let mut p = 0usize;
        while p < k {
            let p_off = p * ld_vw;
            let vr = v_re[p_off + r];
            let vi = v_im[p_off + r];
            let wr = w_re[p_off + r];
            let wi = w_im[p_off + r];
            let wkr = w_re[p_off + k];
            let wki = w_im[p_off + k];
            let vkr = v_re[p_off + k];
            let vki = v_im[p_off + k];
            // v * conj(wk) = (vr*wkr + vi*wki) + i*(vi*wkr - vr*wki)
            // w * conj(vk) = (wr*vkr + wi*vki) + i*(wi*vkr - wr*vki)
            ar -= (vr * wkr + vi * wki) + (wr * vkr + wi * vki);
            ai -= (vi * wkr - vr * wki) + (wi * vkr - wr * vki);
            p += 1usize;
        }
        a_re[a_idx] = ar;
        if tid == 0 {
            a_im[a_idx] = F::new(0.0);
            d_out[j_u32 as usize] = ar;
        } else {
            a_im[a_idx] = ai;
        }
    }
}

/// Fused single-CTA panel orthogonalization and `w` finalization for `zlatrd`:
/// 1. If `k > 0`: `u1 = W_{0:k}^H v`, `u2 = V_{0:k}^H v`,
///    `w -= V_{0:k} u1 + W_{0:k} u2` (all in SMEM; `k < ZHETRD_NB = 32`),
/// 2. Scale `w = tau[j] * w`,
/// 3. Compute `alpha = -0.5 * conj(tau[j]) * (v^H w)`,
/// 4. `w += alpha * v`.
///
/// Replaces 4 `zgemv_submatrix` launches + `zlatrd_finish_w_kernel` with 1 launch and 4.5 KB SMEM
/// (`f32`) / 9 KB SMEM (`f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlatrd_panel_orth_and_finish_w_kernel<F: Float>(
    v_re: &Array<F>,
    v_im: &Array<F>,
    w_re: &mut Array<F>,
    w_im: &mut Array<F>,
    tau_re: &Array<F>,
    tau_im: &Array<F>,
    row_off_u32: u32,
    vw_col_off_u32: u32,
    len_u32: u32,
    k_u32: u32,
    ld_vw_u32: u32,
    j_u32: u32,
) {
    let len = len_u32 as usize;
    let row_off = row_off_u32 as usize;
    let col_off = vw_col_off_u32 as usize;
    let k = k_u32 as usize;
    let ld_vw = ld_vw_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let tr = tau_re[j_u32 as usize];
    let ti = tau_im[j_u32 as usize];

    let mut s1_re = SharedMemory::<F>::new(256usize);
    let mut s1_im = SharedMemory::<F>::new(256usize);
    let mut s2_re = SharedMemory::<F>::new(256usize);
    let mut s2_im = SharedMemory::<F>::new(256usize);
    let mut u1_re = SharedMemory::<F>::new(32usize);
    let mut u1_im = SharedMemory::<F>::new(32usize);
    let mut u2_re = SharedMemory::<F>::new(32usize);
    let mut u2_im = SharedMemory::<F>::new(32usize);

    // Phase 1: Parallel panel inner products u1 = W_{0:k}^H v, u2 = V_{0:k}^H v (8 threads per col).
    if k > 0usize {
        let p = tid >> 3usize;
        let lane = tid & 7usize;
        let mut d1r = F::new(0.0);
        let mut d1i = F::new(0.0);
        let mut d2r = F::new(0.0);
        let mut d2i = F::new(0.0);
        if p < k {
            let p_base = row_off + p * ld_vw;
            let mut i = lane;
            while i < len {
                let vr = v_re[col_off + i];
                let vi = v_im[col_off + i];
                let wpr = w_re[p_base + i];
                let wpi = w_im[p_base + i];
                d1r += wpr * vr + wpi * vi;
                d1i += wpr * vi - wpi * vr;
                let vpr = v_re[p_base + i];
                let vpi = v_im[p_base + i];
                d2r += vpr * vr + vpi * vi;
                d2i += vpr * vi - vpi * vr;
                i += 8usize;
            }
        }
        s1_re[tid] = d1r;
        s1_im[tid] = d1i;
        s2_re[tid] = d2r;
        s2_im[tid] = d2i;
        sync_cube();

        if tid < k {
            let b = tid * 8usize;
            let mut a1r = F::new(0.0);
            let mut a1i = F::new(0.0);
            let mut a2r = F::new(0.0);
            let mut a2i = F::new(0.0);
            #[unroll]
            for l in 0..8usize {
                a1r += s1_re[b + l];
                a1i += s1_im[b + l];
                a2r += s2_re[b + l];
                a2i += s2_im[b + l];
            }
            u1_re[tid] = a1r;
            u1_im[tid] = a1i;
            u2_re[tid] = a2r;
            u2_im[tid] = a2i;
        }
        sync_cube();
    }

    // Phase 2: Subtract V_{0:k} u1 + W_{0:k} u2, scale by tau[j], and accumulate v^H p.
    let mut dot_r = F::new(0.0);
    let mut dot_i = F::new(0.0);
    let mut i = tid;
    while i < len {
        let mut wr0 = w_re[col_off + i];
        let mut wi0 = w_im[col_off + i];
        let mut p = 0usize;
        while p < k {
            let p_base = row_off + p * ld_vw;
            let vpr = v_re[p_base + i];
            let vpi = v_im[p_base + i];
            let wpr = w_re[p_base + i];
            let wpi = w_im[p_base + i];
            let c1r = u1_re[p];
            let c1i = u1_im[p];
            let c2r = u2_re[p];
            let c2i = u2_im[p];
            wr0 -= (vpr * c1r - vpi * c1i) + (wpr * c2r - wpi * c2i);
            wi0 -= (vpr * c1i + vpi * c1r) + (wpr * c2i + wpi * c2r);
            p += 1usize;
        }

        // p = tau * w
        let pr = tr * wr0 - ti * wi0;
        let pi = tr * wi0 + ti * wr0;
        w_re[col_off + i] = pr;
        w_im[col_off + i] = pi;

        let vr = v_re[col_off + i];
        let vi = v_im[col_off + i];
        // conj(v) * p
        dot_r += vr * pr + vi * pi;
        dot_i += vr * pi - vi * pr;
        i += stride;
    }

    s1_re[tid] = dot_r;
    s1_im[tid] = dot_i;
    sync_cube();
    #[unroll]
    for step in 0..8usize {
        let s = 128usize >> step;
        if tid < s {
            s1_re[tid] = s1_re[tid] + s1_re[tid + s];
            s1_im[tid] = s1_im[tid] + s1_im[tid + s];
        }
        sync_cube();
    }

    // Phase 3: alpha = -0.5 * conj(tau) * (v^H p); w += alpha * v.
    let dr = s1_re[0];
    let di = s1_im[0];
    let ar = F::new(-0.5) * (tr * dr + ti * di);
    let ai = F::new(-0.5) * (tr * di - ti * dr);

    let mut idx = tid;
    while idx < len {
        let vr = v_re[col_off + idx];
        let vi = v_im[col_off + idx];
        w_re[col_off + idx] = w_re[col_off + idx] + (ar * vr - ai * vi);
        w_im[col_off + idx] = w_im[col_off + idx] + (ar * vi + ai * vr);
        idx += stride;
    }
}

// ============================================================================
// 1. Hermitian Eigensolver: zheevd
// ============================================================================

const ZHETRD_NB: usize = 32;

/// GPU blocked Hermitian tridiagonalization (`zhetrd`):
/// Reduces full Hermitian matrix `a` (`n x n`) to real symmetric tridiagonal `(d, e)` and stores
/// Householder reflectors in the strict lower subdiagonal `a[j+2..n, j]` with scalars `tau[0..n-1]`.
#[allow(clippy::type_complexity)]
fn zhetrd_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut ComplexDenseMatrix<R, F>,
) -> Result<(Vec<f64>, Vec<f64>, ComplexDeviceVec<R, F>)> {
    let n = a.nrows();
    if n == 0 {
        return Ok((Vec::new(), Vec::new(), ComplexDeviceVec::zeros(client, 0)));
    }
    if n == 1 {
        let a_host = a.to_col_major(client)?;
        return Ok((
            vec![a_host[0].re.to_f64().unwrap_or(0.0)],
            Vec::new(),
            ComplexDeviceVec::zeros(client, 0),
        ));
    }

    let d_dev = DeviceVec::<R, F>::zeros(client, n);
    let e_dev = DeviceVec::<R, F>::zeros(client, n - 1);
    let tau = ComplexDeviceVec::<R, F>::zeros(client, n - 1);
    let (a_re, a_im) = a.raw_bufs();
    let (t_re, t_im) = tau.raw_bufs();
    let lda = a.ld();

    // Preallocate panel workspaces once across all panels (zero per-panel allocations).
    let ld_vw = n;
    let v_mat = ComplexDenseMatrix::<R, F>::uninit(client, ld_vw, ZHETRD_NB);
    let w_mat = ComplexDenseMatrix::<R, F>::uninit(client, ld_vw, ZHETRD_NB);
    let (v_re, v_im) = v_mat.raw_bufs();
    let (w_re, w_im) = w_mat.raw_bufs();

    let c_one = Complex::one();
    let c_zero = Complex::zero();
    let c_neg_one = Complex::from_real(-F::one());

    let mut j0 = 0usize;
    while j0 + 1 < n {
        let jb = (n - 1 - j0).min(ZHETRD_NB);
        let n_rem = n - j0;

        for k in 0..jb {
            let j = j0 + k;
            let col_len = n - j;
            // 1. Update column j with pending 0..k panel updates and extract d[j].
            let (cc, cd) = launch_config_1d(col_len);
            unsafe {
                zlatrd_update_col_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    a_re.as_arg(),
                    a_im.as_arg(),
                    v_re.as_arg(),
                    v_im.as_arg(),
                    w_re.as_arg(),
                    w_im.as_arg(),
                    d_dev.as_arg(),
                    (j + j * lda) as u32,
                    n_rem as u32,
                    ld_vw as u32,
                    k as u32,
                    j as u32,
                );
            }

            // 2. Compute Householder reflector on A[j+1..n, j] -> e[j], tau[j], V[k+1..n_rem, k].
            let sub_len = n - (j + 1);
            let vw_col_off = k + 1 + k * ld_vw;
            unsafe {
                zlarfg_vec_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    v_re.as_arg(),
                    v_im.as_arg(),
                    e_dev.as_arg(),
                    t_re.as_arg(),
                    t_im.as_arg(),
                    (j + 1 + j * lda) as u32,
                    vw_col_off as u32,
                    sub_len as u32,
                    j as u32,
                    true,
                );
            }

            // 3. Compute w_tmp = A_orig[j+1..n, j+1..n] * v
            zgemv_submatrix(
                client,
                ComplexOp::NoTrans,
                sub_len,
                sub_len,
                c_one,
                a_re,
                a_im,
                (j + 1) + (j + 1) * lda,
                lda,
                v_re,
                v_im,
                vw_col_off,
                c_zero,
                w_re,
                w_im,
                vw_col_off,
            );

            // 4+5 (fused): w -= V_{0:k}(W_{0:k}^H v) + W_{0:k}(V_{0:k}^H v), scale by tau, finish w.
            unsafe {
                zlatrd_panel_orth_and_finish_w_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    v_re.as_arg(),
                    v_im.as_arg(),
                    w_re.as_arg(),
                    w_im.as_arg(),
                    t_re.as_arg(),
                    t_im.as_arg(),
                    (k + 1) as u32,
                    vw_col_off as u32,
                    sub_len as u32,
                    k as u32,
                    ld_vw as u32,
                    j as u32,
                );
            }
        }

        // 6. Trailing BLAS-3 Hermitian rank-2k update on full trailing block A[j0+jb..n, j0+jb..n]:
        //    A_trail -= V_trail * W_trail^H + W_trail * V_trail^H
        let rem = n - (j0 + jb);
        if rem > 0 {
            let a_trail_off = (j0 + jb) + (j0 + jb) * lda;
            zgemm_submatrix(
                client,
                ComplexOp::NoTrans,
                ComplexOp::ConjTrans,
                rem,
                rem,
                jb,
                c_neg_one,
                v_re,
                v_im,
                jb,
                ld_vw,
                w_re,
                w_im,
                jb,
                ld_vw,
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
                rem,
                rem,
                jb,
                c_neg_one,
                w_re,
                w_im,
                jb,
                ld_vw,
                v_re,
                v_im,
                jb,
                ld_vw,
                c_one,
                a_re,
                a_im,
                a_trail_off,
                lda,
            );
        }

        j0 += jb;
    }

    // Record final diagonal d[n - 1] = Re(A[n - 1, n - 1]).
    unsafe {
        copy_single_elem_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            a_re.as_arg(),
            d_dev.as_arg(),
            ((n - 1) + (n - 1) * lda) as u32,
            (n - 1) as u32,
        );
    }

    let d_f: Vec<F> = d_dev.to_vec(client)?;
    let e_f: Vec<F> = e_dev.to_vec(client)?;
    let d_f64: Vec<f64> = d_f.into_iter().map(|v| v.to_f64().unwrap_or(0.0)).collect();
    let e_f64: Vec<f64> = e_f.into_iter().map(|v| v.to_f64().unwrap_or(0.0)).collect();
    Ok((d_f64, e_f64, tau))
}

#[cube(launch_unchecked)]
fn copy_single_elem_kernel<F: Float>(src: &Array<F>, dst: &mut Array<F>, src_idx: u32, dst_idx: u32) {
    if ABSOLUTE_POS == 0 {
        dst[dst_idx as usize] = src[src_idx as usize];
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
/// 1. **Hermitization**: copies the triangle selected by `uplo` into a full Hermitian workspace
///    `H` (mirroring off-diagonal entries with complex conjugation and zeroing diagonal
///    imaginary parts).
/// 2. **Blocked Hermitian tridiagonalization (`ZHETRD` / `ZLATRD`)**: reduces `H = Q₁ T Q₁ᴴ`
///    into a real symmetric tridiagonal matrix `T = tridiag(e, d, e)` using panel width 32,
///    fused GPU panel orthogonalization kernels, and BLAS-3 trailing rank-`2k` Hermitian
///    updates (`A_trail -= V Wᴴ + W Vᴴ`).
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
pub fn zheevd<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    job: EigJob,
    a: &ComplexDenseMatrix<R, F>,
) -> Result<ComplexEigenResult<R, F>> {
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

    // 1. Copy active triangle into a full Hermitian workspace matrix H.
    let mut h = ComplexDenseMatrix::<R, F>::uninit(client, n, n);
    let (cc, cd) = launch_config_1d(n * n);
    unsafe {
        hermitize_copy_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.re.raw_buf().as_arg(),
            a.im.raw_buf().as_arg(),
            h.re.raw_buf().as_arg(),
            h.im.raw_buf().as_arg(),
            n as u32,
            a.ld() as u32,
            h.ld() as u32,
            uplo == Uplo::Lower,
        );
    }

    // 2. GPU blocked Hermitian tridiagonalization: H = Q_1 T Q_1^H (T real symmetric tridiagonal).
    let (d, e, tau) = zhetrd_gpu(client, &mut h)?;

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
            let (vals_f64, z_real) = tridiag_stedc_gpu::<R, F>(client, &d, &e);
            let vals_f: Vec<F> = vals_f64.into_iter().map(f64_to_scalar::<F>).collect();
            let evals = DeviceVec::from_slice(client, &vals_f);

            // Start Q = Z (real matrix, im = 0), then apply Q_1 to rows 1..n via `zunmqr_submatrix`.
            let q_im = DenseMatrix::<R, F>::zeros(client, n, n);
            let q = ComplexDenseMatrix::from_parts(z_real, q_im)?;
            let (h_re, h_im) = h.raw_bufs();
            let (t_re, t_im) = tau.raw_bufs();
            let (q_re, q_im_b) = q.raw_bufs();
            zunmqr_submatrix::<R, F>(
                client,
                Side::Left,
                ComplexOp::NoTrans,
                n - 1,
                n,
                n - 1,
                h_re,
                h_im,
                1,
                h.ld(),
                t_re,
                t_im,
                0,
                q_re,
                q_im_b,
                1,
                q.ld(),
            );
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
pub fn zhegvd<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    itype: GenEigType,
    uplo: Uplo,
    job: EigJob,
    a: &ComplexDenseMatrix<R, F>,
    b: &ComplexDenseMatrix<R, F>,
) -> Result<ComplexEigenResult<R, F>> {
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
    let a_full = ComplexDenseMatrix::<R, F>::uninit(client, n, n);
    let mut b_chol = ComplexDenseMatrix::<R, F>::uninit(client, n, n);
    let (cc, cd) = launch_config_1d(n * n);
    let from_lower = uplo == Uplo::Lower;
    unsafe {
        hermitize_copy_kernel::launch_unchecked::<F, R>(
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
        hermitize_copy_kernel::launch_unchecked::<F, R>(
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
                zero_strict_tri_kernel::launch_unchecked::<F, R>(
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
            let mut tmp = ComplexDenseMatrix::<R, F>::uninit(client, n, n);
            let mut out = ComplexDenseMatrix::<R, F>::uninit(client, n, n);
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
                let mut x = ComplexDenseMatrix::<R, F>::uninit(client, n, n);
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
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    u_re: &Array<F>,
    u_im: &Array<F>,
    y_re: &Array<F>,
    y_im: &Array<F>,
    x_re: &Array<F>,
    x_im: &Array<F>,
    v_re: &Array<F>,
    v_im: &Array<F>,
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
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    u_re: &Array<F>,
    u_im: &Array<F>,
    y_re: &Array<F>,
    y_im: &Array<F>,
    x_re: &Array<F>,
    x_im: &Array<F>,
    v_re: &Array<F>,
    v_im: &Array<F>,
    row_buf_re: &mut Array<F>,
    row_buf_im: &mut Array<F>,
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
    a1_re: &Array<F>,
    a1_im: &Array<F>,
    a2_re: &Array<F>,
    a2_im: &Array<F>,
    b1_re: &mut Array<F>,
    b1_im: &mut Array<F>,
    b2_re: &mut Array<F>,
    b2_im: &mut Array<F>,
    tau_re: &Array<F>,
    tau_im: &Array<F>,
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

    let mut s1_re = SharedMemory::<F>::new(256usize);
    let mut s1_im = SharedMemory::<F>::new(256usize);
    let mut s2_re = SharedMemory::<F>::new(256usize);
    let mut s2_im = SharedMemory::<F>::new(256usize);
    let mut u1_re = SharedMemory::<F>::new(32usize);
    let mut u1_im = SharedMemory::<F>::new(32usize);
    let mut u2_re = SharedMemory::<F>::new(32usize);
    let mut u2_im = SharedMemory::<F>::new(32usize);

    if k1 > 0usize || k2 > 0usize {
        let p = tid >> 3usize;
        let lane = tid & 7usize;
        let mut d1r = F::new(0.0);
        let mut d1i = F::new(0.0);
        let mut d2r = F::new(0.0);
        let mut d2i = F::new(0.0);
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
                let mut a1r = F::new(0.0);
                let mut a1i = F::new(0.0);
                #[unroll]
                for l in 0..8usize {
                    a1r += s1_re[b + l];
                    a1i += s1_im[b + l];
                }
                u1_re[tid] = a1r;
                u1_im[tid] = a1i;
            }
            if tid < k2 {
                let mut a2r = F::new(0.0);
                let mut a2i = F::new(0.0);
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
    v_re: &Array<F>,
    v_im: &Array<F>,
    vref_re: &mut Array<F>,
    vref_im: &mut Array<F>,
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

/// GPU blocked complex upper bidiagonalization (`zgebrd`, `m >= n`):
/// Reduces `a` (`m x n`) to real upper bidiagonal `(d, e)`.
/// - Left reflectors `u_j` are stored in strict lower triangle of `a` with `tau_q` (length `n`).
/// - Right reflectors `v_j` are stored in `v_ref` (`(n-1) x (n-1)` lower triangle) with `tau_p` (length `n - 1`).
#[allow(clippy::type_complexity)]
fn zgebrd_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut ComplexDenseMatrix<R, F>,
) -> Result<(
    Vec<f64>,
    Vec<f64>,
    ComplexDeviceVec<R, F>,
    ComplexDenseMatrix<R, F>,
    ComplexDeviceVec<R, F>,
)> {
    let m = a.nrows();
    let n = a.ncols();
    let d_dev = DeviceVec::<R, F>::zeros(client, n);
    let e_dev = DeviceVec::<R, F>::zeros(client, n.saturating_sub(1));
    let tau_q = ComplexDeviceVec::<R, F>::zeros(client, n);
    let tau_p = ComplexDeviceVec::<R, F>::zeros(client, n.saturating_sub(1));
    let v_ref = ComplexDenseMatrix::<R, F>::zeros(client, n.saturating_sub(1), n.saturating_sub(1));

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
    let u_mat = ComplexDenseMatrix::<R, F>::uninit(client, ld_u, ZGEBRD_NB);
    let y_mat = ComplexDenseMatrix::<R, F>::uninit(client, ld_v, ZGEBRD_NB);
    let x_mat = ComplexDenseMatrix::<R, F>::uninit(client, ld_u, ZGEBRD_NB);
    let v_mat = ComplexDenseMatrix::<R, F>::uninit(client, ld_v, ZGEBRD_NB);
    let (u_re, u_im) = u_mat.raw_bufs();
    let (y_re, y_im) = y_mat.raw_bufs();
    let (x_re, x_im) = x_mat.raw_bufs();
    let (v_re, v_im) = v_mat.raw_bufs();

    let row_buf = ComplexDeviceVec::<R, F>::uninit(client, n);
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
                    zlabrd_update_col_kernel::launch_unchecked::<F, R>(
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
                zlarfg_vec_kernel::launch_unchecked::<F, R>(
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
                    zlabrd_orth_and_scale_kernel::launch_unchecked::<F, R>(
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
                    zlabrd_update_row_and_conj_kernel::launch_unchecked::<F, R>(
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
                    zlarfg_vec_kernel::launch_unchecked::<F, R>(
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
                    copy_right_reflector_kernel::launch_unchecked::<F, R>(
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
                        zlabrd_orth_and_scale_kernel::launch_unchecked::<F, R>(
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
    src_re: &Array<F>,
    src_im: &Array<F>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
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
            dst_re[didx] = F::new(0.0);
            dst_im[didx] = F::new(0.0);
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn pad_top_rows_complex_kernel<F: Float>(
    src_re: &Array<F>,
    src_im: &Array<F>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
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
            dst_re[didx] = F::new(0.0);
            dst_im[didx] = F::new(0.0);
        }
    }
}

fn zgesvd_tall_or_square<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    job: SvdJob,
    a: &ComplexDenseMatrix<R, F>,
) -> Result<ComplexSvdResult<R, F>> {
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
        let r_mat = ComplexDenseMatrix::<R, F>::uninit(client, n, n);
        let (cc, cd) = launch_config_1d(n * n);
        unsafe {
            extract_upper_r_complex_kernel::launch_unchecked::<F, R>(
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
            let mut u_full = ComplexDenseMatrix::<R, F>::uninit(client, m, n);
            let (cc_p, cd_p) = launch_config_1d(m * n);
            unsafe {
                pad_top_rows_complex_kernel::launch_unchecked::<F, R>(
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
    let (sigma_f64, u_b_f64, v_b_f64) = bidiag_svd::<R, F>(client, &d, &e, want_vecs);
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
    zunmqr_submatrix::<R, F>(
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
        zunmqr_submatrix::<R, F>(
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
pub fn zgesvd<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    job: SvdJob,
    a: &ComplexDenseMatrix<R, F>,
) -> Result<ComplexSvdResult<R, F>> {
    let m = a.nrows();
    let n = a.ncols();
    if m >= n {
        return zgesvd_tall_or_square(client, job, a);
    }
    // Wide matrix (m < n): compute SVD of A^H (n x m) = U_h * S * V_h^H,
    // then A = V_h * S * U_h^H => U = (V_h^H)^H, V^H = U_h^H.
    let ah = ComplexDenseMatrix::<R, F>::uninit(client, n, m);
    let (cc, cd) = launch_config_1d(m * n);
    unsafe {
        complex_conj_transpose_kernel::launch_unchecked::<F, R>(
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
            let u_out = ComplexDenseMatrix::<R, F>::uninit(client, m, m);
            let (cc_u, cd_u) = launch_config_1d(m * m);
            unsafe {
                complex_conj_transpose_kernel::launch_unchecked::<F, R>(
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
            let vt_out = ComplexDenseMatrix::<R, F>::uninit(client, m, n);
            let (cc_v, cd_v) = launch_config_1d(n * m);
            unsafe {
                complex_conj_transpose_kernel::launch_unchecked::<F, R>(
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
    Ok(ComplexSvdResult {
        s: res_h.s,
        u,
        vt,
    })
}
