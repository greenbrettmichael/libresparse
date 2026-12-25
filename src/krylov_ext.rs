//! Extended Krylov iterative solvers for rectangular least-squares problems, variable/nonlinear
//! preconditioners, and low-memory non-symmetric systems.
//!
//! # Solvers
//! - [`LsqrSolver`] / [`lsqr_solve`]: Preconditioned Paige–Saunders **LSQR** for rectangular and
//!   Tikhonov-damped least-squares problems `min_x ‖A x - b‖₂² + ‖diag(d) x‖₂²` via
//!   `M`-preconditioned Golub–Kahan bidiagonalization (never forms `Aᵀ A` and avoids squaring the
//!   condition number `κ(A)`).
//! - [`LsmrSolver`] / [`lsmr_solve`]: Preconditioned Fong–Saunders **LSMR**, mathematically
//!   equivalent to MINRES on the normal equations, minimizing `‖Aᵀ r - D² x‖_{M⁻¹}` monotonically
//!   at every iteration.
//! - [`FgmresSolver`] / [`fgmres_solve`]: Flexible restarted **FGMRES(m)** permitting variable,
//!   inner-iterative, or nonlinear preconditioners `M_j` that change from iteration to iteration.
//! - [`FcgSolver`] / [`fcg_solve`]: Notay's truncated Flexible Conjugate Gradient **FCG(m_max)**
//!   for SPD systems with variable or inexact SPD preconditioners (such as AMG K-cycles or inner
//!   Krylov solvers).
//! - [`IdrsSolver`] / [`idrs_solve`]: Sonneveld–van Gijzen right-preconditioned **IDR(s)** with
//!   Sleijpen–van der Vorst `ω`-stabilization for general non-symmetric systems in `O(s)` memory.
//!
//! # References
//! - C. C. Paige and M. A. Saunders (1982), *LSQR: An Algorithm for Sparse Linear Equations and
//!   Sparse Least Squares*, ACM Trans. Math. Softw., 8(1):43–71.
//! - D. C.-L. Fong and M. A. Saunders (2011), *LSMR: An Iterative Algorithm for Sparse
//!   Least-Squares Problems*, SIAM J. Sci. Comput., 33(5):2950–2971.
//! - Y. Saad (1993), *A Flexible Inner-Outer Preconditioned GMRES Algorithm*, SIAM J. Sci.
//!   Comput., 14(2):461–469.
//! - Y. Notay (2000), *Flexible Conjugate Gradients*, SIAM J. Sci. Comput., 22(4):1444–1460.
//! - P. Sonneveld and M. B. van Gijzen (2008), *IDR(s): A Family of Simple and Fast Algorithms
//!   for Solving Large Nonsymmetric Systems of Linear Equations*, SIAM J. Sci. Comput.,
//!   31(2):1035–1062.

use core::mem::size_of;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{
    DotScratch, REDUCE_BLOCK_SIZE, axpy, block_reduce_sum, dot_into_with_scratch,
    plane_reduce_params, scal,
};
use crate::blas2::gemv;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::krylov::GmresConfig;
use crate::pcg::{IterativeConfig, SolveReport};
use crate::traits::{LinearOperator, Preconditioner, RectangularOperator};
use crate::types::{DeviceScalar, DeviceVec, launch_config_1d};

// ============================================================================
// Helper Kernels & Utilities
// ============================================================================

#[inline]
fn f_from_f64<F: Float>(v: f64) -> F {
    F::new(v as f32) + F::new((v - (v as f32) as f64) as f32)
}

#[inline]
fn f_to_f64<F: num_traits::Float>(v: F) -> f64 {
    v.to_f64().unwrap_or(0.0)
}

fn dot_f64_scratch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &DeviceVec<F>,
    y: &DeviceVec<F>,
    out: &mut DeviceScalar<F>,
    scratch: &mut DotScratch<F>,
) -> Result<f64> {
    dot_into_with_scratch(client, x, y, out, scratch)?;
    Ok(f_to_f64(out.to_host(client)?))
}

#[cube(launch_unchecked)]
fn fill_zero_kernel<F: Float + CubeElement>(dst: &mut [F], n_u32: u32) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let zero = F::new(0.0_f32);
    while i < n {
        dst[i] = zero;
        i += stride;
    }
}

fn zero_vec<F: Float + CubeElement>(client: &Client, dst: &mut DeviceVec<F>) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        fill_zero_kernel::launch_unchecked::<F>(client, cc, cd, dst.as_array_arg(), n as u32);
    }
}

/// Elementwise `dst[i] = alpha * src[i]`.
#[cube(launch_unchecked)]
fn scale_copy_1d_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    alpha: InputScalar,
    n_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        dst[i] = alpha * src[i];
        i += stride;
    }
}

/// Elementwise `y[i] = alpha * d[i] * x[i] + beta * y[i]` (diagonal damping operator `D * x`).
#[cube(launch_unchecked)]
fn diag_mul_axpby_kernel<F: Float + CubeElement>(
    d: &[F],
    x: &[F],
    y: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        if beta == F::new(0.0_f32) {
            y[i] = alpha * d[i] * x[i];
        } else {
            y[i] = alpha * d[i] * x[i] + beta * y[i];
        }
        i += stride;
    }
}

/// Copy `src` (`n`) scaled by `scale` into column `col_offset = col * n` of dense matrix `dst`.
#[cube(launch_unchecked)]
fn write_scaled_col_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    scale: InputScalar,
    col_offset_u32: u32,
    n_u32: u32,
) {
    let scale = scale.get::<F>();
    let n = n_u32 as usize;
    let off = col_offset_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        dst[off + i] = scale * src[i];
        i += stride;
    }
}

/// Copy column `col_offset = col * n` of dense matrix `src` into `dst` (`n`).
#[cube(launch_unchecked)]
fn read_col_kernel<F: Float + CubeElement>(
    src: &[F],
    dst: &mut [F],
    col_offset_u32: u32,
    n_u32: u32,
) {
    let n = n_u32 as usize;
    let off = col_offset_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        dst[i] = src[off + i];
        i += stride;
    }
}

fn scale_copy<F: Float + CubeElement>(
    client: &Client,
    src: &DeviceVec<F>,
    alpha: F,
    dst: &mut DeviceVec<F>,
) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        scale_copy_1d_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            src.as_array_arg(),
            dst.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            n as u32,
        );
    }
}

fn diag_mul_axpby<F: Float + CubeElement>(
    client: &Client,
    d: &DeviceVec<F>,
    x: &DeviceVec<F>,
    alpha: F,
    beta: F,
    y: &mut DeviceVec<F>,
) {
    let n = y.len();
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        diag_mul_axpby_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            d.as_array_arg(),
            x.as_array_arg(),
            y.as_array_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            n as u32,
        );
    }
}

const FUSED_NORM_MAX_BLOCKS: usize = 256;

#[inline]
fn fused_norm_blocks(n: usize) -> u32 {
    n.div_ceil(REDUCE_BLOCK_SIZE as usize * 4)
        .clamp(1, FUSED_NORM_MAX_BLOCKS) as u32
}

/// Pass-1 squared 2-norm into `partials[0..blocks]`.
#[cube(launch_unchecked)]
fn norm_sq_pass1_kernel<F: Float + CubeElement>(
    x: &[F],
    partials: &mut [F],
    n_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mut acc = F::new(0.0_f32);
    while i < n {
        let v = x[i];
        acc += v * v;
        i += stride;
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0u32 {
        partials[CUBE_POS_X as usize] = total;
    }
}

/// Fused `y[i] = x[i] + beta * y[i]` + pass-1 squared 2-norm `||y||_2^2` into `partials`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn xpby_norm_sq_pass1_kernel<F: Float + CubeElement>(
    x: &[F],
    y: &mut [F],
    partials: &mut [F],
    beta: InputScalar,
    n_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let beta = beta.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mut acc = F::new(0.0_f32);
    while i < n {
        let v = x[i] + beta * y[i];
        y[i] = v;
        acc += v * v;
        i += stride;
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0u32 {
        partials[CUBE_POS_X as usize] = total;
    }
}

/// Fused `y[i] = alpha * d[i] * x[i] + beta * y[i]` + pass-1 squared 2-norm `||y||_2^2`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn diag_axpby_norm_sq_pass1_kernel<F: Float + CubeElement>(
    d: &[F],
    x: &[F],
    y: &mut [F],
    partials: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
    #[comptime] beta_is_zero: bool,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mut acc = F::new(0.0_f32);
    while i < n {
        let v = if comptime!(beta_is_zero) {
            alpha * d[i] * x[i]
        } else {
            alpha * d[i] * x[i] + beta * y[i]
        };
        y[i] = v;
        acc += v * v;
        i += stride;
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0u32 {
        partials[CUBE_POS_X as usize] = total;
    }
}

/// Single-CTA pass-2 reduction summing `pa[0..na] + pb[0..nb]` into `out[0]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn reduce_partials_sum2_kernel<F: Float + CubeElement>(
    pa: &[F],
    pb: &[F],
    out: &mut [F],
    na_u32: u32,
    nb_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let na = na_u32 as usize;
    let nb = nb_u32 as usize;
    let mut acc = F::new(0.0_f32);
    if tid < na {
        acc += pa[tid];
    }
    if tid < nb {
        acc += pb[tid];
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if tid == 0usize {
        out[0usize] = total;
    }
}

/// Single-CTA pass-2 reduction of up to 3 partial arrays into `out[0..3]` in one sync.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn reduce_partials_tri_kernel<F: Float + CubeElement>(
    pa: &[F],
    pb: &[F],
    pc: &[F],
    out: &mut [F],
    na_u32: u32,
    nb_u32: u32,
    nc_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let sa = block_reduce_sum::<F>(
        if tid < na_u32 as usize {
            pa[tid]
        } else {
            F::new(0.0_f32)
        },
        block_size,
        use_plane,
        num_warps,
    );
    let sb = block_reduce_sum::<F>(
        if tid < nb_u32 as usize {
            pb[tid]
        } else {
            F::new(0.0_f32)
        },
        block_size,
        use_plane,
        num_warps,
    );
    let sc = block_reduce_sum::<F>(
        if tid < nc_u32 as usize {
            pc[tid]
        } else {
            F::new(0.0_f32)
        },
        block_size,
        use_plane,
        num_warps,
    );
    if tid == 0usize {
        out[0usize] = sa;
        out[1usize] = sb;
        out[2usize] = sc;
    }
}

/// Scale `u[0..m] *= s` and `u_d[0..n] *= s` in a single kernel launch.
#[cube(launch_unchecked)]
fn dual_scal_kernel<F: Float + CubeElement>(
    u: &mut [F],
    u_d: &mut [F],
    s: InputScalar,
    m_u32: u32,
    n_u32: u32,
) {
    let s = s.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let lim = if m > n { m } else { n };
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < lim {
        if i < m {
            u[i] *= s;
        }
        if i < n {
            u_d[i] *= s;
        }
        i += stride;
    }
}

/// Fused damped `u = au + neg_alpha * u`, `u_d = d * v_in + neg_alpha * u_d`, and combined
/// pass-1 squared 2-norm `||u||_2^2 + ||u_d||_2^2` (6 storage buffers, replaces 2 launches with 1).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn damped_u_update_norm_sq_pass1_kernel<F: Float + CubeElement>(
    au: &[F],
    u: &mut [F],
    d: &[F],
    v_in: &[F],
    u_d: &mut [F],
    partials: &mut [F],
    neg_alpha: InputScalar,
    m_u32: u32,
    n_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let neg_alpha = neg_alpha.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let lim = if m > n { m } else { n };
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mut acc = F::new(0.0_f32);
    while i < lim {
        if i < m {
            let ui = au[i] + neg_alpha * u[i];
            u[i] = ui;
            acc += ui * ui;
        }
        if i < n {
            let udi = d[i] * v_in[i] + neg_alpha * u_d[i];
            u_d[i] = udi;
            acc += udi * udi;
        }
        i += stride;
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0u32 {
        partials[CUBE_POS_X as usize] = total;
    }
}

/// Fused damped gradient update: `g[i] = g[i] + d[i] * u_d[i] + beta_neg * v[i]`.
#[cube(launch_unchecked)]
fn damped_g_update_kernel<F: Float + CubeElement>(
    g: &mut [F],
    d: &[F],
    u_d: &[F],
    v: &[F],
    beta_neg: InputScalar,
    n_u32: u32,
) {
    let beta_neg = beta_neg.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        g[i] = g[i] + d[i] * u_d[i] + beta_neg * v[i];
        i += stride;
    }
}

/// Fused gradient update + pass-1 `||g||_2^2` for identity-preconditioned LSQR/LSMR
/// (5 storage buffers; eliminates `precond.apply` copy and separate `dot_pass1` launch):
/// `g[i] = g[i] + (has_damp ? d[i]*u_d[i] : 0) + beta_neg * v[i]`, plus `sum(g[i]^2)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn g_update_norm_sq_pass1_kernel<F: Float + CubeElement>(
    g: &mut [F],
    d: &[F],
    u_d: &[F],
    v: &[F],
    partials: &mut [F],
    beta_neg: InputScalar,
    n_u32: u32,
    #[comptime] has_damp: bool,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let beta_neg = beta_neg.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let mut acc = F::new(0.0_f32);
    while i < n {
        let gi = if comptime!(has_damp) {
            g[i] + d[i] * u_d[i] + beta_neg * v[i]
        } else {
            g[i] + beta_neg * v[i]
        };
        g[i] = gi;
        acc += gi * gi;
        i += stride;
    }
    let total = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0u32 {
        partials[CUBE_POS_X as usize] = total;
    }
}

/// Fused LSQR per-iteration update (replaces 4 launches with 1; 6 storage buffers):
/// `v = inv_a * g`, `v_tilde = inv_a * z` (skipped when `is_identity`), `x += c_x * w`,
/// `w = vt + c_w * w`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lsqr_update_v_x_w_kernel<F: Float + CubeElement>(
    g: &[F],
    z: &[F],
    v: &mut [F],
    v_tilde: &mut [F],
    x: &mut [F],
    w: &mut [F],
    inv_a: InputScalar,
    c_x: InputScalar,
    c_w: InputScalar,
    n_u32: u32,
    #[comptime] update_v: bool,
    #[comptime] is_identity: bool,
) {
    let inv_a = inv_a.get::<F>();
    let c_x = c_x.get::<F>();
    let c_w = c_w.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        let vt = if comptime!(update_v) {
            let vi = inv_a * g[i];
            v[i] = vi;
            if comptime!(is_identity) {
                vi
            } else {
                let vt_val = inv_a * z[i];
                v_tilde[i] = vt_val;
                vt_val
            }
        } else if comptime!(is_identity) {
            v[i]
        } else {
            v_tilde[i]
        };
        let wi = w[i];
        x[i] += c_x * wi;
        w[i] = vt + c_w * wi;
        i += stride;
    }
}

/// Fused LSMR per-iteration update (replaces 5 launches with 1; 7 storage buffers):
/// `v = inv_a * g`, `v_tilde = inv_a * z` (skipped when `is_identity`), `hbar = h + c_hbar * hbar`,
/// `x += c_x * hbar`, `h = vt + c_h * h`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lsmr_update_v_hbar_x_h_kernel<F: Float + CubeElement>(
    g: &[F],
    z: &[F],
    v: &mut [F],
    v_tilde: &mut [F],
    h: &mut [F],
    hbar: &mut [F],
    x: &mut [F],
    inv_a: InputScalar,
    c_hbar: InputScalar,
    c_x: InputScalar,
    c_h: InputScalar,
    n_u32: u32,
    #[comptime] update_v: bool,
    #[comptime] is_identity: bool,
) {
    let inv_a = inv_a.get::<F>();
    let c_hbar = c_hbar.get::<F>();
    let c_x = c_x.get::<F>();
    let c_h = c_h.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        let vt = if comptime!(update_v) {
            let vi = inv_a * g[i];
            v[i] = vi;
            if comptime!(is_identity) {
                vi
            } else {
                let vt_val = inv_a * z[i];
                v_tilde[i] = vt_val;
                vt_val
            }
        } else if comptime!(is_identity) {
            v[i]
        } else {
            v_tilde[i]
        };
        let hi = h[i];
        let hbi = hi + c_hbar * hbar[i];
        hbar[i] = hbi;
        x[i] += c_x * hbi;
        h[i] = vt + c_h * hi;
        i += stride;
    }
}

/// Fused `v = inv_a * g`, `v_tilde = inv_a * z` (skipped when `is_identity`), `dir = vt`.
#[cube(launch_unchecked)]
fn init_v_dir_kernel<F: Float + CubeElement>(
    g: &[F],
    z: &[F],
    v: &mut [F],
    v_tilde: &mut [F],
    dir: &mut [F],
    inv_a: InputScalar,
    n_u32: u32,
    #[comptime] is_identity: bool,
) {
    let inv_a = inv_a.get::<F>();
    let n = n_u32 as usize;
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while i < n {
        let vi = inv_a * g[i];
        v[i] = vi;
        if comptime!(is_identity) {
            dir[i] = vi;
        } else {
            let vt = inv_a * z[i];
            v_tilde[i] = vt;
            dir[i] = vt;
        }
        i += stride;
    }
}

fn read_f64_tri<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    handle: &Handle,
) -> Result<[f64; 3]> {
    let bytes = client
        .read_one(handle.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let vals = F::from_bytes(&bytes);
    Ok([f_to_f64(vals[0]), f_to_f64(vals[1]), f_to_f64(vals[2])])
}

// ============================================================================
// 1. Preconditioned LSQR (Paige & Saunders, 1982)
// ============================================================================

/// Workspace-reusable preconditioned **LSQR** solver for rectangular, overdetermined,
/// underdetermined, and Tikhonov-damped least-squares problems:
///
/// `min_x ‖A x - b‖₂² + ‖diag(d) x‖₂²`
///
/// # Usage and Pairing
/// Use `LsqrSolver` for sparse linear least-squares problems, ill-conditioned rectangular systems,
/// tomographic/geophysical inverse problems, and Levenberg–Marquardt / Gauss–Newton subproblems.
/// Unlike [`CgnrSolver`](crate::CgnrSolver), LSQR relies on Golub–Kahan bidiagonalization and
/// **never forms `Aᵀ A`**, avoiding squaring the condition number `κ(A)` and providing superior
/// numerical stability on poorly conditioned operators. When monotonic decrease of the
/// normal-equation residual `‖Aᵀ r - D² x‖_{M⁻¹}` is preferred on inconsistent problems, consider
/// [`LsmrSolver`].
///
/// Pairs with any [`RectangularOperator`] (such as [`CsrTransposePair`](crate::CsrTransposePair))
/// and a **fixed, symmetric positive-definite (SPD)** right-side preconditioner `M` acting on the
/// `n`-dimensional unknown space, such as [`IdentityPreconditioner`](crate::IdentityPreconditioner),
/// [`JacobiPreconditioner`](crate::JacobiPreconditioner) (diagonal of `Aᵀ A + D²`), or
/// [`BlockJacobiPreconditioner`](crate::BlockJacobiPreconditioner).
///
/// # References
/// - C. C. Paige and M. A. Saunders (1982), *LSQR: An Algorithm for Sparse Linear Equations and
///   Sparse Least Squares*, ACM Trans. Math. Softw., 8(1):43–71.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Chapter 8.
pub struct LsqrSolver<F: Float> {
    nrows: usize,
    ncols: usize,
    scratch_n: DotScratch<F>,
    scalar_tmp: DeviceScalar<F>,
    partials_a: DeviceVec<F>,
    partials_b: DeviceVec<F>,
    partials_c: DeviceVec<F>,
    scalar_tri: Handle,
    u: DeviceVec<F>,       // m
    u_d: DeviceVec<F>,     // n (for optional diagonal damping D)
    au: DeviceVec<F>,      // m scratch
    v: DeviceVec<F>,       // n
    v_tilde: DeviceVec<F>, // n (= M^{-1} v)
    g: DeviceVec<F>,       // n scratch
    z: DeviceVec<F>,       // n scratch
    w: DeviceVec<F>,       // n search direction
}

impl<F: Float + CubeElement> LsqrSolver<F> {
    /// Pre-allocate a reusable LSQR GPU workspace for `nrows × ncols` rectangular operators.
    ///
    /// # Parameters
    /// - `client`: Compute client used to allocate device working vectors and reduction buffers.
    /// - `nrows`: Number of rows `m` of the rectangular operator `A`.
    /// - `ncols`: Number of columns `n` of the rectangular operator `A`.
    ///
    /// # Returns
    /// An initialized [`LsqrSolver`] whose internal buffers are reused across [`Self::solve`] calls
    /// with zero per-solve GPU allocations.
    pub fn new(client: &Client, nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            scratch_n: DotScratch::<F>::new(client, ncols.max(1)),
            scalar_tmp: DeviceScalar::<F>::zero(client),
            partials_a: DeviceVec::uninit(client, FUSED_NORM_MAX_BLOCKS),
            partials_b: DeviceVec::uninit(client, FUSED_NORM_MAX_BLOCKS),
            partials_c: DeviceVec::uninit(client, FUSED_NORM_MAX_BLOCKS),
            scalar_tri: client.empty(3 * size_of::<F>()),
            u: DeviceVec::uninit(client, nrows),
            u_d: DeviceVec::uninit(client, ncols),
            au: DeviceVec::uninit(client, nrows),
            v: DeviceVec::uninit(client, ncols),
            v_tilde: DeviceVec::uninit(client, ncols),
            g: DeviceVec::uninit(client, ncols),
            z: DeviceVec::uninit(client, ncols),
            w: DeviceVec::uninit(client, ncols),
        }
    }

    /// Number of rows `m` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected row dimension `m` of `op` and length of `b`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected column dimension `n` of `op` and length of `x` (and optional `diag_damp`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<F: Float + CubeElement + num_traits::Float> LsqrSolver<F> {
    /// Solve the rectangular or damped least-squares problem
    /// `min_x ‖A x - b‖₂² + ‖diag(d) x‖₂²` (or `min_x ‖A x - b‖₂²` when `diag_damp` is `None`)
    /// via `M`-preconditioned Golub–Kahan bidiagonalization and Givens QR updates.
    ///
    /// # Algorithm
    /// Runs Paige–Saunders bidiagonalization on the augmented operator `[A; diag(d)]` in the
    /// `M`-inner product (`ṽ_k = M⁻¹ v_k`, `α_k = √⟨g_k, M⁻¹ g_k⟩`) and applies incremental
    /// Givens rotations to reduce the bidiagonal matrix `B_k` to upper triangular form. Uses fused
    /// GPU kernels to combine vector updates and squared-norm reductions, with a specialized
    /// copy-free fast path when `precond.is_identity()` is `true`.
    ///
    /// Convergence is verified on the GPU against true residuals when **either**:
    /// - the augmented residual satisfies `‖r‖₂ ≤ max(atol, rtol · ‖b‖₂)` (consistent systems), or
    /// - the normal-equation gradient satisfies `‖Aᵀ r - D² x‖₂ ≤ max(atol, rtol · ‖Aᵀ b‖₂)`
    ///   (inconsistent least-squares systems).
    ///
    /// # References
    /// - C. C. Paige and M. A. Saunders (1982), *LSQR: An Algorithm for Sparse Linear Equations
    ///   and Sparse Least Squares*, ACM Trans. Math. Softw., 8(1):43–71.
    ///
    /// # Parameters
    /// - `client`: Compute client used to launch GPU kernels and synchronize scalar readbacks.
    /// - `op`: Rectangular linear operator `A` (`m × n`) supporting forward and transpose applies.
    /// - `precond`: Symmetric positive-definite preconditioner `M` on `ℝⁿ` approximating
    ///   `Aᵀ A + diag(d)²` (or [`IdentityPreconditioner`](crate::IdentityPreconditioner)).
    /// - `diag_damp`: Optional Tikhonov / Levenberg–Marquardt diagonal damping vector `d` of
    ///   length `n`; pass `None` for undamped least squares.
    /// - `b`: Right-hand side vector of length `m` on the device.
    /// - `x`: Initial guess vector of length `n` on entry (zero initial guess takes a fast path);
    ///   overwritten in-place with the computed least-squares solution on exit.
    /// - `config`: Iteration limit, relative/absolute tolerances, and residual verification cadence.
    ///
    /// # Returns
    /// A [`SolveReport`] reporting convergence status, iterations executed, and normal-equation
    /// residual norm `‖Aᵀ (b - A x) - D² x‖₂` (relative to `‖Aᵀ b‖₂`).
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::EmptyInput`] if `nrows == 0` or `ncols == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op`, `b`, `x`, or `diag_damp` dimensions do
    ///   not match `(nrows, ncols)`.
    /// - [`LibreSparseError::NumericalBreakdown`] if the preconditioner produces a non-positive or
    ///   non-finite quadratic form `⟨g, M⁻¹ g⟩` (indicating `M` is not SPD).
    /// - [`LibreSparseError::DeviceError`] or errors propagated from `op` or `precond`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve<A, P>(
        &mut self,
        client: &Client,
        op: &A,
        precond: &P,
        diag_damp: Option<&DeviceVec<F>>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        A: RectangularOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let m = self.nrows;
        let n = self.ncols;
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("LsqrSolver::solve"));
        }
        if op.nrows() != m || op.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsqrSolver::solve operator dims",
                expected: m,
                actual: op.nrows(),
            });
        }
        if b.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsqrSolver::solve b length",
                expected: m,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsqrSolver::solve x length",
                expected: n,
                actual: x.len(),
            });
        }
        if let Some(d) = diag_damp
            && d.len() != n
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsqrSolver::solve diag_damp length",
                expected: n,
                actual: d.len(),
            });
        }

        let block_size = REDUCE_BLOCK_SIZE as usize;
        let (use_plane, num_warps) = plane_reduce_params(client);
        let blocks_m = fused_norm_blocks(m);
        let blocks_n = fused_norm_blocks(n);
        let blocks_mn = fused_norm_blocks(m.max(n));
        let (cc_n, cd_n) = launch_config_1d(n);
        let (cc_mn, cd_mn) = launch_config_1d(m.max(n));
        let is_identity = precond.is_identity();

        // Single-sync setup: compute g = A^T b and (||b||^2, ||x_0||^2, ||A^T b||^2) in one readback.
        op.apply_transpose(client, b, &mut self.g)?;
        unsafe {
            norm_sq_pass1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks_m, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                b.as_array_arg(),
                self.partials_a.as_array_arg(),
                m as u32,
                block_size,
                use_plane,
                num_warps,
            );
            norm_sq_pass1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks_n, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                x.as_array_arg(),
                self.partials_b.as_array_arg(),
                n as u32,
                block_size,
                use_plane,
                num_warps,
            );
            norm_sq_pass1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks_n, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                self.g.as_array_arg(),
                self.partials_c.as_array_arg(),
                n as u32,
                block_size,
                use_plane,
                num_warps,
            );
            reduce_partials_tri_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                self.partials_a.as_array_arg(),
                self.partials_b.as_array_arg(),
                self.partials_c.as_array_arg(),
                BufferArg::from_raw_parts(self.scalar_tri.clone(), 3),
                blocks_m,
                blocks_n,
                blocks_n,
                block_size,
                use_plane,
                num_warps,
            );
        }
        let [b_sq, x0_sq, atb_sq] = read_f64_tri::<F>(client, &self.scalar_tri)?;
        let b_norm = b_sq.sqrt();
        let atb_norm = atb_sq.sqrt();
        let tol_r = config.atol.max(config.rtol * b_norm);
        let tol_n = config.atol.max(config.rtol * atb_norm);

        let (beta1, init_grad) = if x0_sq == 0.0 {
            // Zero initial guess fast path: r_0 = b, u_d = 0, g = A^T b already computed!
            if b_norm <= tol_r || atb_norm <= tol_n {
                let rel = if atb_norm > 0.0 { 1.0 } else { 0.0 };
                return Ok(SolveReport {
                    converged: true,
                    iterations: 0,
                    residual_norm: atb_norm,
                    initial_residual_norm: atb_norm,
                    relative_residual: rel,
                });
            }
            let inv_beta1 = f_from_f64::<F>(1.0 / b_norm);
            scale_copy(client, b, inv_beta1, &mut self.u);
            if diag_damp.is_some() {
                zero_vec(client, &mut self.u_d);
            }
            if !is_identity {
                scal(client, inv_beta1, &mut self.g)?;
            }
            (b_norm, atb_norm)
        } else {
            // Non-zero initial guess: u = b - A x_0, u_d = -D x_0, g = A^T u + D u_d (1 sync).
            op.apply(client, x, &mut self.u)?;
            unsafe {
                xpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(blocks_m, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    b.as_array_arg(),
                    self.u.as_array_arg(),
                    self.partials_a.as_array_arg(),
                    InputScalar::new(F::new(-1.0), F::elem_type_native()),
                    m as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
            op.apply_transpose(client, &self.u, &mut self.g)?;
            let nb = if let Some(d) = diag_damp {
                unsafe {
                    diag_axpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_n, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        d.as_array_arg(),
                        x.as_array_arg(),
                        self.u_d.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        InputScalar::new(F::new(-1.0), F::elem_type_native()),
                        InputScalar::new(F::new(0.0), F::elem_type_native()),
                        n as u32,
                        true,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
                diag_mul_axpby(client, d, &self.u_d, F::new(1.0), F::new(1.0), &mut self.g);
                blocks_n
            } else {
                0u32
            };
            unsafe {
                norm_sq_pass1_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(blocks_n, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    self.g.as_array_arg(),
                    self.partials_c.as_array_arg(),
                    n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
                reduce_partials_tri_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    self.partials_a.as_array_arg(),
                    self.partials_b.as_array_arg(),
                    self.partials_c.as_array_arg(),
                    BufferArg::from_raw_parts(self.scalar_tri.clone(), 3),
                    blocks_m,
                    nb,
                    blocks_n,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
            let [u_sq, ud_sq, g_sq] = read_f64_tri::<F>(client, &self.scalar_tri)?;
            let b1 = (u_sq + ud_sq).sqrt();
            let ig = g_sq.sqrt();
            if b1 <= tol_r || ig <= tol_n {
                let rel = if atb_norm > 0.0 { ig / atb_norm } else { ig };
                return Ok(SolveReport {
                    converged: true,
                    iterations: 0,
                    residual_norm: ig,
                    initial_residual_norm: ig,
                    relative_residual: rel,
                });
            }
            let inv_beta1 = f_from_f64::<F>(1.0 / b1);
            if diag_damp.is_some() {
                unsafe {
                    dual_scal_kernel::launch_unchecked::<F>(
                        client,
                        cc_mn.clone(),
                        cd_mn,
                        self.u.as_array_arg(),
                        self.u_d.as_array_arg(),
                        InputScalar::new(inv_beta1, F::elem_type_native()),
                        m as u32,
                        n as u32,
                    );
                }
            } else {
                scal(client, inv_beta1, &mut self.u)?;
            }
            if !is_identity {
                scal(client, inv_beta1, &mut self.g)?;
            }
            (b1, ig)
        };

        let (mut alpha, inv_v1_scale) = if is_identity {
            // For M = I, g still holds unscaled (A^T r + D r_d) with norm init_grad, so
            // alpha = ||g / beta1||_2 = init_grad / beta1 and v = g / init_grad (0 extra syncs!).
            let a1 = init_grad / beta1;
            (a1, 1.0 / init_grad)
        } else {
            precond.apply(client, &self.g, &mut self.z)?;
            let alpha1_sq = dot_f64_scratch(
                client,
                &self.g,
                &self.z,
                &mut self.scalar_tmp,
                &mut self.scratch_n,
            )?;
            if !alpha1_sq.is_finite() || alpha1_sq < 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: 0,
                    reason: format!("LSQR preconditioner is not SPD (<g, M^-1 g> = {alpha1_sq:e})"),
                });
            }
            let a1 = alpha1_sq.sqrt();
            (a1, if a1 > 0.0 { 1.0 / a1 } else { 0.0 })
        };
        if alpha == 0.0 {
            let rel = if atb_norm > 0.0 {
                init_grad / atb_norm
            } else {
                init_grad
            };
            return Ok(SolveReport {
                converged: init_grad <= tol_n,
                iterations: 0,
                residual_norm: init_grad,
                initial_residual_norm: init_grad,
                relative_residual: rel,
            });
        }

        let inv_a1 = f_from_f64::<F>(inv_v1_scale);
        unsafe {
            init_v_dir_kernel::launch_unchecked::<F>(
                client,
                cc_n.clone(),
                cd_n,
                self.g.as_array_arg(),
                self.z.as_array_arg(),
                self.v.as_array_arg(),
                self.v_tilde.as_array_arg(),
                self.w.as_array_arg(),
                InputScalar::new(inv_a1, F::elem_type_native()),
                n as u32,
                is_identity,
            );
        }

        let mut phibar = beta1;
        let mut rhobar = alpha;
        let mut last_grad = init_grad;

        for iter in 1..=config.max_iters {
            // 1. Fused u <- A v_cur - alpha * u, u_d <- D v_cur - alpha * u_d + single-sync beta.
            let v_cur = if is_identity { &self.v } else { &self.v_tilde };
            op.apply(client, v_cur, &mut self.au)?;
            let neg_alpha = f_from_f64::<F>(-alpha);
            if let Some(d) = diag_damp {
                unsafe {
                    damped_u_update_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_mn, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.au.as_array_arg(),
                        self.u.as_array_arg(),
                        d.as_array_arg(),
                        v_cur.as_array_arg(),
                        self.u_d.as_array_arg(),
                        self.partials_a.as_array_arg(),
                        InputScalar::new(neg_alpha, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                    reduce_partials_sum2_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.partials_a.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        self.scalar_tmp.as_array_arg(),
                        blocks_mn,
                        0u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
            } else {
                unsafe {
                    xpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_m, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.au.as_array_arg(),
                        self.u.as_array_arg(),
                        self.partials_a.as_array_arg(),
                        InputScalar::new(neg_alpha, F::elem_type_native()),
                        m as u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                    reduce_partials_sum2_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.partials_a.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        self.scalar_tmp.as_array_arg(),
                        blocks_m,
                        0u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
            }
            let b_sq = f_to_f64(self.scalar_tmp.to_host(client)?);
            let beta = b_sq.sqrt();
            if beta > 0.0 {
                let inv_b = f_from_f64::<F>(1.0 / beta);
                if diag_damp.is_some() {
                    unsafe {
                        dual_scal_kernel::launch_unchecked::<F>(
                            client,
                            cc_mn.clone(),
                            cd_mn,
                            self.u.as_array_arg(),
                            self.u_d.as_array_arg(),
                            InputScalar::new(inv_b, F::elem_type_native()),
                            m as u32,
                            n as u32,
                        );
                    }
                } else {
                    scal(client, inv_b, &mut self.u)?;
                }
            }

            // 2. g <- A^T u + D u_d - beta * v; z = M^{-1} g; alpha = sqrt(<g, z>).
            op.apply_transpose(client, &self.u, &mut self.g)?;
            let a_sq = if is_identity {
                let d_arg = diag_damp.unwrap_or(&self.v);
                unsafe {
                    g_update_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_n, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.g.as_array_arg(),
                        d_arg.as_array_arg(),
                        self.u_d.as_array_arg(),
                        self.v.as_array_arg(),
                        self.partials_a.as_array_arg(),
                        InputScalar::new(f_from_f64::<F>(-beta), F::elem_type_native()),
                        n as u32,
                        diag_damp.is_some(),
                        block_size,
                        use_plane,
                        num_warps,
                    );
                    reduce_partials_sum2_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.partials_a.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        self.scalar_tmp.as_array_arg(),
                        blocks_n,
                        0u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
                f_to_f64(self.scalar_tmp.to_host(client)?)
            } else {
                if let Some(d) = diag_damp {
                    unsafe {
                        damped_g_update_kernel::launch_unchecked::<F>(
                            client,
                            cc_n.clone(),
                            cd_n,
                            self.g.as_array_arg(),
                            d.as_array_arg(),
                            self.u_d.as_array_arg(),
                            self.v.as_array_arg(),
                            InputScalar::new(f_from_f64::<F>(-beta), F::elem_type_native()),
                            n as u32,
                        );
                    }
                } else {
                    axpy(client, f_from_f64::<F>(-beta), &self.v, &mut self.g)?;
                }
                precond.apply(client, &self.g, &mut self.z)?;
                dot_f64_scratch(
                    client,
                    &self.g,
                    &self.z,
                    &mut self.scalar_tmp,
                    &mut self.scratch_n,
                )?
            };
            if !a_sq.is_finite() || a_sq < 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("LSQR preconditioner breakdown (<g, M^-1 g> = {a_sq:e})"),
                });
            }
            alpha = a_sq.sqrt();

            // 3. Givens plane rotation.
            let rho = rhobar.hypot(beta);
            if rho == 0.0 {
                if alpha > 0.0 {
                    let inv_a = f_from_f64::<F>(1.0 / alpha);
                    scale_copy(client, &self.g, inv_a, &mut self.v);
                    if !is_identity {
                        scale_copy(client, &self.z, inv_a, &mut self.v_tilde);
                    }
                }
                break;
            }
            let cs = rhobar / rho;
            let sn = beta / rho;
            let theta = sn * alpha;
            rhobar = -cs * alpha;
            let phi = cs * phibar;
            phibar *= sn;

            // 4. Fused v, v_tilde, x, w update (1 kernel launch instead of 4!).
            let inv_a = if alpha > 0.0 {
                f_from_f64::<F>(1.0 / alpha)
            } else {
                F::new(0.0)
            };
            let c_x = f_from_f64::<F>(phi / rho);
            let c_w = f_from_f64::<F>(-theta / rho);
            unsafe {
                lsqr_update_v_x_w_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.g.as_array_arg(),
                    self.z.as_array_arg(),
                    self.v.as_array_arg(),
                    self.v_tilde.as_array_arg(),
                    x.as_array_arg(),
                    self.w.as_array_arg(),
                    InputScalar::new(inv_a, F::elem_type_native()),
                    InputScalar::new(c_x, F::elem_type_native()),
                    InputScalar::new(c_w, F::elem_type_native()),
                    n as u32,
                    alpha > 0.0,
                    is_identity,
                );
            }

            let est_r = phibar.abs();
            let est_n = (phibar * alpha * cs).abs();
            last_grad = est_n;

            let check_due = iter % config.check_interval == 0
                || est_r <= tol_r
                || est_n <= tol_n
                || alpha == 0.0
                || beta == 0.0;
            if check_due && (est_r <= tol_r || est_n <= tol_n || alpha == 0.0 || beta == 0.0) {
                // Single-sync true residual and normal residual verification on GPU.
                op.apply(client, x, &mut self.au)?;
                unsafe {
                    xpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_m, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        b.as_array_arg(),
                        self.au.as_array_arg(),
                        self.partials_a.as_array_arg(),
                        InputScalar::new(F::new(-1.0), F::elem_type_native()),
                        m as u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
                op.apply_transpose(client, &self.au, &mut self.g)?;
                let nb_v = if let Some(d) = diag_damp {
                    unsafe {
                        diag_axpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(blocks_n, 1, 1),
                            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                            d.as_array_arg(),
                            x.as_array_arg(),
                            self.z.as_array_arg(),
                            self.partials_b.as_array_arg(),
                            InputScalar::new(F::new(-1.0), F::elem_type_native()),
                            InputScalar::new(F::new(0.0), F::elem_type_native()),
                            n as u32,
                            true,
                            block_size,
                            use_plane,
                            num_warps,
                        );
                    }
                    diag_mul_axpby(client, d, &self.z, F::new(1.0), F::new(1.0), &mut self.g);
                    blocks_n
                } else {
                    0u32
                };
                unsafe {
                    norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_n, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.g.as_array_arg(),
                        self.partials_c.as_array_arg(),
                        n as u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                    reduce_partials_tri_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.partials_a.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        self.partials_c.as_array_arg(),
                        BufferArg::from_raw_parts(self.scalar_tri.clone(), 3),
                        blocks_m,
                        nb_v,
                        blocks_n,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
                let [au_sq, z_sq, g_sq] = read_f64_tri::<F>(client, &self.scalar_tri)?;
                let true_r = (au_sq + z_sq).sqrt();
                let true_n = g_sq.sqrt();
                last_grad = true_n;
                if true_r <= tol_r || true_n <= tol_n || alpha == 0.0 || beta == 0.0 {
                    let converged = true_r <= tol_r || true_n <= tol_n;
                    let rel = if atb_norm > 0.0 {
                        true_n / atb_norm
                    } else {
                        true_n
                    };
                    return Ok(SolveReport {
                        converged,
                        iterations: iter,
                        residual_norm: true_n,
                        initial_residual_norm: init_grad,
                        relative_residual: rel,
                    });
                }
            }
        }

        let rel = if atb_norm > 0.0 {
            last_grad / atb_norm
        } else {
            last_grad
        };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: last_grad,
            initial_residual_norm: init_grad,
            relative_residual: rel,
        })
    }
}

/// Solve a rectangular or Tikhonov-damped least-squares problem
/// `min_x ‖A x - b‖₂² + ‖diag(d) x‖₂²` using preconditioned Paige–Saunders **LSQR**.
///
/// Convenience wrapper that allocates a temporary [`LsqrSolver`] workspace and delegates to
/// [`LsqrSolver::solve`]. For repeated solves with the same operator shape `(m, n)`, reuse a
/// persistent [`LsqrSolver`] to avoid per-call GPU buffer allocations.
///
/// # Algorithm
/// Uses `M`-preconditioned Golub–Kahan bidiagonalization with Givens QR updates without forming
/// `Aᵀ A`, avoiding squaring the condition number `κ(A)`.
///
/// # References
/// - C. C. Paige and M. A. Saunders (1982), *LSQR: An Algorithm for Sparse Linear Equations and
///   Sparse Least Squares*, ACM Trans. Math. Softw., 8(1):43–71.
///
/// # Parameters
/// - `client`: Compute client used for GPU buffer allocation and kernel launches.
/// - `op`: Rectangular linear operator `A` (`m × n`) implementing [`RectangularOperator`].
/// - `precond`: Symmetric positive-definite preconditioner `M` on `ℝⁿ` (or
///   [`IdentityPreconditioner`](crate::IdentityPreconditioner)).
/// - `diag_damp`: Optional diagonal Tikhonov / Levenberg–Marquardt damping vector `d` of length
///   `n`; pass `None` for undamped least squares.
/// - `b`: Right-hand side vector of length `m` on the device.
/// - `x`: Initial guess vector of length `n` on entry; overwritten with the computed solution on
///   exit.
/// - `config`: Iteration limit, relative/absolute tolerances, and check interval.
///
/// # Returns
/// A [`SolveReport`] with convergence status, iteration count, and normal-equation residual norm.
///
/// # Errors
/// Propagates all validation, dimension, numerical breakdown, and device errors from
/// [`LsqrSolver::solve`].
#[allow(clippy::too_many_arguments)]
pub fn lsqr_solve<F, A, P>(
    client: &Client,
    op: &A,
    precond: &P,
    diag_damp: Option<&DeviceVec<F>>,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    A: RectangularOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "lsqr_solve")?;
    let mut solver = LsqrSolver::<F>::new(client, op.nrows(), op.ncols());
    solver.solve(client, op, precond, diag_damp, b, x, config)
}

// ============================================================================
// 2. Preconditioned LSMR (Fong & Saunders, 2011)
// ============================================================================

/// Workspace-reusable preconditioned **LSMR** solver for rectangular, overdetermined,
/// underdetermined, and Tikhonov-damped least-squares problems:
///
/// `min_x ‖A x - b‖₂² + ‖diag(d) x‖₂²`
///
/// # Usage and Pairing
/// Use `LsmrSolver` for sparse linear least-squares and regularized inverse problems, especially
/// **inconsistent** or early-stopped systems (e.g., inexact Gauss–Newton / Levenberg–Marquardt
/// steps). Mathematically equivalent to MINRES on the normal equations `(Aᵀ A + D²) x = Aᵀ b`,
/// LSMR minimizes the normal-equation residual `‖Aᵀ r - D² x‖_{M⁻¹}` **monotonically** at every
/// iteration (whereas LSQR only guarantees monotonic decrease of `‖r‖₂`), typically terminating
/// sooner and more smoothly without ever forming `Aᵀ A`.
///
/// Pairs with any [`RectangularOperator`] (such as [`CsrTransposePair`](crate::CsrTransposePair))
/// and a **fixed, symmetric positive-definite (SPD)** preconditioner `M` on `ℝⁿ` such as
/// [`IdentityPreconditioner`](crate::IdentityPreconditioner),
/// [`JacobiPreconditioner`](crate::JacobiPreconditioner), or
/// [`BlockJacobiPreconditioner`](crate::BlockJacobiPreconditioner).
///
/// # References
/// - D. C.-L. Fong and M. A. Saunders (2011), *LSMR: An Iterative Algorithm for Sparse
///   Least-Squares Problems*, SIAM J. Sci. Comput., 33(5):2950–2971.
pub struct LsmrSolver<F: Float> {
    nrows: usize,
    ncols: usize,
    scratch_n: DotScratch<F>,
    scalar_tmp: DeviceScalar<F>,
    partials_a: DeviceVec<F>,
    partials_b: DeviceVec<F>,
    partials_c: DeviceVec<F>,
    scalar_tri: Handle,
    u: DeviceVec<F>,
    u_d: DeviceVec<F>,
    au: DeviceVec<F>,
    v: DeviceVec<F>,
    v_tilde: DeviceVec<F>,
    g: DeviceVec<F>,
    z: DeviceVec<F>,
    h: DeviceVec<F>,
    hbar: DeviceVec<F>,
}

impl<F: Float + CubeElement> LsmrSolver<F> {
    /// Pre-allocate a reusable LSMR GPU workspace for `nrows × ncols` rectangular operators.
    ///
    /// # Parameters
    /// - `client`: Compute client used to allocate device working vectors and reduction buffers.
    /// - `nrows`: Number of rows `m` of the rectangular operator `A`.
    /// - `ncols`: Number of columns `n` of the rectangular operator `A`.
    ///
    /// # Returns
    /// An initialized [`LsmrSolver`] whose internal buffers are reused across [`Self::solve`] calls
    /// with zero per-solve GPU allocations.
    pub fn new(client: &Client, nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            scratch_n: DotScratch::<F>::new(client, ncols.max(1)),
            scalar_tmp: DeviceScalar::<F>::zero(client),
            partials_a: DeviceVec::uninit(client, FUSED_NORM_MAX_BLOCKS),
            partials_b: DeviceVec::uninit(client, FUSED_NORM_MAX_BLOCKS),
            partials_c: DeviceVec::uninit(client, FUSED_NORM_MAX_BLOCKS),
            scalar_tri: client.empty(3 * size_of::<F>()),
            u: DeviceVec::uninit(client, nrows),
            u_d: DeviceVec::uninit(client, ncols),
            au: DeviceVec::uninit(client, nrows),
            v: DeviceVec::uninit(client, ncols),
            v_tilde: DeviceVec::uninit(client, ncols),
            g: DeviceVec::uninit(client, ncols),
            z: DeviceVec::uninit(client, ncols),
            h: DeviceVec::uninit(client, ncols),
            hbar: DeviceVec::uninit(client, ncols),
        }
    }

    /// Number of rows `m` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected row dimension `m` of `op` and length of `b`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected column dimension `n` of `op` and length of `x` (and optional `diag_damp`).
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }
}

impl<F: Float + CubeElement + num_traits::Float> LsmrSolver<F> {
    /// Solve the rectangular or damped least-squares problem
    /// `min_x ‖A x - b‖₂² + ‖diag(d) x‖₂²` (or `min_x ‖A x - b‖₂²` when `diag_damp` is `None`)
    /// via preconditioned Fong–Saunders **LSMR**.
    ///
    /// # Algorithm
    /// Combines `M`-preconditioned Golub–Kahan bidiagonalization of `[A; diag(d)]` with two
    /// sequential Givens QR factorizations—first reducing `B_k` to upper bidiagonal `R_k`, then
    /// reducing `R_kᵀ`—to update search directions `h`, `h̄`, and iterate `x` in a single fused GPU
    /// kernel launch per iteration. Monotonically decreases `‖Aᵀ r - D² x‖_{M⁻¹}` and verifies
    /// true residuals on the GPU before declaring convergence when either
    /// `‖r‖₂ ≤ max(atol, rtol · ‖b‖₂)` or `‖Aᵀ r - D² x‖₂ ≤ max(atol, rtol · ‖Aᵀ b‖₂)`.
    ///
    /// # References
    /// - D. C.-L. Fong and M. A. Saunders (2011), *LSMR: An Iterative Algorithm for Sparse
    ///   Least-Squares Problems*, SIAM J. Sci. Comput., 33(5):2950–2971.
    ///
    /// # Parameters
    /// - `client`: Compute client used to launch GPU kernels and synchronize scalar readbacks.
    /// - `op`: Rectangular linear operator `A` (`m × n`) supporting forward and transpose applies.
    /// - `precond`: Symmetric positive-definite preconditioner `M` on `ℝⁿ` (or
    ///   [`IdentityPreconditioner`](crate::IdentityPreconditioner)).
    /// - `diag_damp`: Optional diagonal Tikhonov / Levenberg–Marquardt damping vector `d` of length
    ///   `n`; pass `None` for undamped least squares.
    /// - `b`: Right-hand side vector of length `m` on the device.
    /// - `x`: Initial guess vector of length `n` on entry (zero initial guess takes a fast path);
    ///   overwritten in-place with the computed least-squares solution on exit.
    /// - `config`: Iteration limit and relative/absolute residual tolerances.
    ///
    /// # Returns
    /// A [`SolveReport`] reporting convergence status, iterations executed, and normal-equation
    /// residual norm `‖Aᵀ (b - A x) - D² x‖₂` (relative to `‖Aᵀ b‖₂`).
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::EmptyInput`] if `nrows == 0` or `ncols == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op`, `b`, `x`, or `diag_damp` dimensions do
    ///   not match `(nrows, ncols)`.
    /// - [`LibreSparseError::NumericalBreakdown`] if `⟨g, M⁻¹ g⟩` is negative or non-finite
    ///   (indicating `M` is not SPD).
    /// - [`LibreSparseError::DeviceError`] or errors propagated from `op` or `precond`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve<A, P>(
        &mut self,
        client: &Client,
        op: &A,
        precond: &P,
        diag_damp: Option<&DeviceVec<F>>,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IterativeConfig,
    ) -> Result<SolveReport>
    where
        A: RectangularOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let m = self.nrows;
        let n = self.ncols;
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("LsmrSolver::solve"));
        }
        if op.nrows() != m || op.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsmrSolver::solve operator dims",
                expected: m,
                actual: op.nrows(),
            });
        }
        if b.len() != m || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsmrSolver::solve vector lengths",
                expected: if b.len() != m { m } else { n },
                actual: if b.len() != m { b.len() } else { x.len() },
            });
        }
        if let Some(d) = diag_damp
            && d.len() != n
        {
            return Err(LibreSparseError::DimensionMismatch {
                context: "LsmrSolver::solve diag_damp length",
                expected: n,
                actual: d.len(),
            });
        }

        let block_size = REDUCE_BLOCK_SIZE as usize;
        let (use_plane, num_warps) = plane_reduce_params(client);
        let blocks_m = fused_norm_blocks(m);
        let blocks_n = fused_norm_blocks(n);
        let blocks_mn = fused_norm_blocks(m.max(n));
        let (cc_n, cd_n) = launch_config_1d(n);
        let (cc_mn, cd_mn) = launch_config_1d(m.max(n));
        let is_identity = precond.is_identity();

        op.apply_transpose(client, b, &mut self.g)?;
        unsafe {
            norm_sq_pass1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks_m, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                b.as_array_arg(),
                self.partials_a.as_array_arg(),
                m as u32,
                block_size,
                use_plane,
                num_warps,
            );
            norm_sq_pass1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks_n, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                x.as_array_arg(),
                self.partials_b.as_array_arg(),
                n as u32,
                block_size,
                use_plane,
                num_warps,
            );
            norm_sq_pass1_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(blocks_n, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                self.g.as_array_arg(),
                self.partials_c.as_array_arg(),
                n as u32,
                block_size,
                use_plane,
                num_warps,
            );
            reduce_partials_tri_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                self.partials_a.as_array_arg(),
                self.partials_b.as_array_arg(),
                self.partials_c.as_array_arg(),
                BufferArg::from_raw_parts(self.scalar_tri.clone(), 3),
                blocks_m,
                blocks_n,
                blocks_n,
                block_size,
                use_plane,
                num_warps,
            );
        }
        let [b_sq, x0_sq, atb_sq] = read_f64_tri::<F>(client, &self.scalar_tri)?;
        let b_norm = b_sq.sqrt();
        let atb_norm = atb_sq.sqrt();
        let tol_r = config.atol.max(config.rtol * b_norm);
        let tol_n = config.atol.max(config.rtol * atb_norm);

        let (beta1, init_grad) = if x0_sq == 0.0 {
            if b_norm <= tol_r || atb_norm <= tol_n {
                let rel = if atb_norm > 0.0 { 1.0 } else { 0.0 };
                return Ok(SolveReport {
                    converged: true,
                    iterations: 0,
                    residual_norm: atb_norm,
                    initial_residual_norm: atb_norm,
                    relative_residual: rel,
                });
            }
            let inv_beta1 = f_from_f64::<F>(1.0 / b_norm);
            scale_copy(client, b, inv_beta1, &mut self.u);
            if diag_damp.is_some() {
                zero_vec(client, &mut self.u_d);
            }
            if !is_identity {
                scal(client, inv_beta1, &mut self.g)?;
            }
            (b_norm, atb_norm)
        } else {
            op.apply(client, x, &mut self.u)?;
            unsafe {
                xpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(blocks_m, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    b.as_array_arg(),
                    self.u.as_array_arg(),
                    self.partials_a.as_array_arg(),
                    InputScalar::new(F::new(-1.0), F::elem_type_native()),
                    m as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
            op.apply_transpose(client, &self.u, &mut self.g)?;
            let nb = if let Some(d) = diag_damp {
                unsafe {
                    diag_axpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_n, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        d.as_array_arg(),
                        x.as_array_arg(),
                        self.u_d.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        InputScalar::new(F::new(-1.0), F::elem_type_native()),
                        InputScalar::new(F::new(0.0), F::elem_type_native()),
                        n as u32,
                        true,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
                diag_mul_axpby(client, d, &self.u_d, F::new(1.0), F::new(1.0), &mut self.g);
                blocks_n
            } else {
                0u32
            };
            unsafe {
                norm_sq_pass1_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(blocks_n, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    self.g.as_array_arg(),
                    self.partials_c.as_array_arg(),
                    n as u32,
                    block_size,
                    use_plane,
                    num_warps,
                );
                reduce_partials_tri_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                    self.partials_a.as_array_arg(),
                    self.partials_b.as_array_arg(),
                    self.partials_c.as_array_arg(),
                    BufferArg::from_raw_parts(self.scalar_tri.clone(), 3),
                    blocks_m,
                    nb,
                    blocks_n,
                    block_size,
                    use_plane,
                    num_warps,
                );
            }
            let [u_sq, ud_sq, g_sq] = read_f64_tri::<F>(client, &self.scalar_tri)?;
            let b1 = (u_sq + ud_sq).sqrt();
            let ig = g_sq.sqrt();
            if b1 <= tol_r || ig <= tol_n {
                let rel = if atb_norm > 0.0 { ig / atb_norm } else { ig };
                return Ok(SolveReport {
                    converged: true,
                    iterations: 0,
                    residual_norm: ig,
                    initial_residual_norm: ig,
                    relative_residual: rel,
                });
            }
            let inv_beta1 = f_from_f64::<F>(1.0 / b1);
            if diag_damp.is_some() {
                unsafe {
                    dual_scal_kernel::launch_unchecked::<F>(
                        client,
                        cc_mn.clone(),
                        cd_mn,
                        self.u.as_array_arg(),
                        self.u_d.as_array_arg(),
                        InputScalar::new(inv_beta1, F::elem_type_native()),
                        m as u32,
                        n as u32,
                    );
                }
            } else {
                scal(client, inv_beta1, &mut self.u)?;
            }
            if !is_identity {
                scal(client, inv_beta1, &mut self.g)?;
            }
            (b1, ig)
        };

        let (mut alpha, inv_v1_scale) = if is_identity {
            let a1 = init_grad / beta1;
            (a1, 1.0 / init_grad)
        } else {
            precond.apply(client, &self.g, &mut self.z)?;
            let alpha1_sq = dot_f64_scratch(
                client,
                &self.g,
                &self.z,
                &mut self.scalar_tmp,
                &mut self.scratch_n,
            )?;
            if !alpha1_sq.is_finite() || alpha1_sq < 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: 0,
                    reason: format!("LSMR preconditioner is not SPD (<g, M^-1 g> = {alpha1_sq:e})"),
                });
            }
            let a1 = alpha1_sq.sqrt();
            (a1, if a1 > 0.0 { 1.0 / a1 } else { 0.0 })
        };
        if alpha == 0.0 {
            let rel = if atb_norm > 0.0 {
                init_grad / atb_norm
            } else {
                init_grad
            };
            return Ok(SolveReport {
                converged: init_grad <= tol_n,
                iterations: 0,
                residual_norm: init_grad,
                initial_residual_norm: init_grad,
                relative_residual: rel,
            });
        }

        let inv_a1 = f_from_f64::<F>(inv_v1_scale);
        unsafe {
            init_v_dir_kernel::launch_unchecked::<F>(
                client,
                cc_n.clone(),
                cd_n,
                self.g.as_array_arg(),
                self.z.as_array_arg(),
                self.v.as_array_arg(),
                self.v_tilde.as_array_arg(),
                self.h.as_array_arg(),
                InputScalar::new(inv_a1, F::elem_type_native()),
                n as u32,
                is_identity,
            );
        }
        zero_vec(client, &mut self.hbar);

        let mut alphabar = alpha;
        let mut zetabar = alpha * beta1;
        let mut rho = 1.0f64;
        let mut rhobar = 1.0f64;
        let mut cbar = 1.0f64;
        let mut sbar = 0.0f64;
        let mut last_grad = init_grad;

        for iter in 1..=config.max_iters {
            // 1. Fused bidiagonalization step with single-sync beta.
            let v_cur = if is_identity { &self.v } else { &self.v_tilde };
            op.apply(client, v_cur, &mut self.au)?;
            let neg_alpha = f_from_f64::<F>(-alpha);
            if let Some(d) = diag_damp {
                unsafe {
                    damped_u_update_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_mn, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.au.as_array_arg(),
                        self.u.as_array_arg(),
                        d.as_array_arg(),
                        v_cur.as_array_arg(),
                        self.u_d.as_array_arg(),
                        self.partials_a.as_array_arg(),
                        InputScalar::new(neg_alpha, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                    reduce_partials_sum2_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.partials_a.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        self.scalar_tmp.as_array_arg(),
                        blocks_mn,
                        0u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
            } else {
                unsafe {
                    xpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_m, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.au.as_array_arg(),
                        self.u.as_array_arg(),
                        self.partials_a.as_array_arg(),
                        InputScalar::new(neg_alpha, F::elem_type_native()),
                        m as u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                    reduce_partials_sum2_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.partials_a.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        self.scalar_tmp.as_array_arg(),
                        blocks_m,
                        0u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
            }
            let b_sq = f_to_f64(self.scalar_tmp.to_host(client)?);
            let beta = b_sq.sqrt();
            if beta > 0.0 {
                let inv_b = f_from_f64::<F>(1.0 / beta);
                if diag_damp.is_some() {
                    unsafe {
                        dual_scal_kernel::launch_unchecked::<F>(
                            client,
                            cc_mn.clone(),
                            cd_mn,
                            self.u.as_array_arg(),
                            self.u_d.as_array_arg(),
                            InputScalar::new(inv_b, F::elem_type_native()),
                            m as u32,
                            n as u32,
                        );
                    }
                } else {
                    scal(client, inv_b, &mut self.u)?;
                }
            }

            op.apply_transpose(client, &self.u, &mut self.g)?;
            let a_sq = if is_identity {
                let d_arg = diag_damp.unwrap_or(&self.v);
                unsafe {
                    g_update_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_n, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.g.as_array_arg(),
                        d_arg.as_array_arg(),
                        self.u_d.as_array_arg(),
                        self.v.as_array_arg(),
                        self.partials_a.as_array_arg(),
                        InputScalar::new(f_from_f64::<F>(-beta), F::elem_type_native()),
                        n as u32,
                        diag_damp.is_some(),
                        block_size,
                        use_plane,
                        num_warps,
                    );
                    reduce_partials_sum2_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.partials_a.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        self.scalar_tmp.as_array_arg(),
                        blocks_n,
                        0u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
                f_to_f64(self.scalar_tmp.to_host(client)?)
            } else {
                if let Some(d) = diag_damp {
                    unsafe {
                        damped_g_update_kernel::launch_unchecked::<F>(
                            client,
                            cc_n.clone(),
                            cd_n,
                            self.g.as_array_arg(),
                            d.as_array_arg(),
                            self.u_d.as_array_arg(),
                            self.v.as_array_arg(),
                            InputScalar::new(f_from_f64::<F>(-beta), F::elem_type_native()),
                            n as u32,
                        );
                    }
                } else {
                    axpy(client, f_from_f64::<F>(-beta), &self.v, &mut self.g)?;
                }
                precond.apply(client, &self.g, &mut self.z)?;
                dot_f64_scratch(
                    client,
                    &self.g,
                    &self.z,
                    &mut self.scalar_tmp,
                    &mut self.scratch_n,
                )?
            };
            if !a_sq.is_finite() || a_sq < 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("LSMR preconditioner breakdown (<g, M^-1 g> = {a_sq:e})"),
                });
            }
            alpha = a_sq.sqrt();

            // 2. First plane rotation P_k (QR of B_k).
            let rho_old = rho;
            rho = alphabar.hypot(beta);
            if rho == 0.0 {
                if alpha > 0.0 {
                    let inv_a = f_from_f64::<F>(1.0 / alpha);
                    scale_copy(client, &self.g, inv_a, &mut self.v);
                    if !is_identity {
                        scale_copy(client, &self.z, inv_a, &mut self.v_tilde);
                    }
                }
                break;
            }
            let c = alphabar / rho;
            let s = beta / rho;
            let theta_new = s * alpha;
            alphabar = c * alpha;

            // 3. Second plane rotation Pbar_k (QR of R_k^T).
            let rhobar_old = rhobar;
            let thetabar = sbar * rho;
            let rhobar_tmp = cbar * rho;
            rhobar = rhobar_tmp.hypot(theta_new);
            if rhobar == 0.0 {
                if alpha > 0.0 {
                    let inv_a = f_from_f64::<F>(1.0 / alpha);
                    scale_copy(client, &self.g, inv_a, &mut self.v);
                    if !is_identity {
                        scale_copy(client, &self.z, inv_a, &mut self.v_tilde);
                    }
                }
                break;
            }
            cbar = rhobar_tmp / rhobar;
            sbar = theta_new / rhobar;
            let zeta = cbar * zetabar;
            zetabar *= -sbar;

            // 4. Fused v, v_tilde, hbar, x, h update (1 kernel launch instead of 5!).
            let inv_a = if alpha > 0.0 {
                f_from_f64::<F>(1.0 / alpha)
            } else {
                F::new(0.0)
            };
            let c_hbar = f_from_f64::<F>(-(thetabar * rho) / (rho_old * rhobar_old));
            let c_x = f_from_f64::<F>(zeta / (rho * rhobar));
            let c_h = f_from_f64::<F>(-theta_new / rho);
            unsafe {
                lsmr_update_v_hbar_x_h_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.g.as_array_arg(),
                    self.z.as_array_arg(),
                    self.v.as_array_arg(),
                    self.v_tilde.as_array_arg(),
                    self.h.as_array_arg(),
                    self.hbar.as_array_arg(),
                    x.as_array_arg(),
                    InputScalar::new(inv_a, F::elem_type_native()),
                    InputScalar::new(c_hbar, F::elem_type_native()),
                    InputScalar::new(c_x, F::elem_type_native()),
                    InputScalar::new(c_h, F::elem_type_native()),
                    n as u32,
                    alpha > 0.0,
                    is_identity,
                );
            }

            let est_n = zetabar.abs();
            last_grad = est_n;

            if est_n <= tol_n || alpha == 0.0 || beta == 0.0 {
                op.apply(client, x, &mut self.au)?;
                unsafe {
                    xpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_m, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        b.as_array_arg(),
                        self.au.as_array_arg(),
                        self.partials_a.as_array_arg(),
                        InputScalar::new(F::new(-1.0), F::elem_type_native()),
                        m as u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
                op.apply_transpose(client, &self.au, &mut self.g)?;
                let nb_v = if let Some(d) = diag_damp {
                    unsafe {
                        diag_axpby_norm_sq_pass1_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(blocks_n, 1, 1),
                            CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                            d.as_array_arg(),
                            x.as_array_arg(),
                            self.z.as_array_arg(),
                            self.partials_b.as_array_arg(),
                            InputScalar::new(F::new(-1.0), F::elem_type_native()),
                            InputScalar::new(F::new(0.0), F::elem_type_native()),
                            n as u32,
                            true,
                            block_size,
                            use_plane,
                            num_warps,
                        );
                    }
                    diag_mul_axpby(client, d, &self.z, F::new(1.0), F::new(1.0), &mut self.g);
                    blocks_n
                } else {
                    0u32
                };
                unsafe {
                    norm_sq_pass1_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks_n, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.g.as_array_arg(),
                        self.partials_c.as_array_arg(),
                        n as u32,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                    reduce_partials_tri_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        self.partials_a.as_array_arg(),
                        self.partials_b.as_array_arg(),
                        self.partials_c.as_array_arg(),
                        BufferArg::from_raw_parts(self.scalar_tri.clone(), 3),
                        blocks_m,
                        nb_v,
                        blocks_n,
                        block_size,
                        use_plane,
                        num_warps,
                    );
                }
                let [au_sq, z_sq, g_sq] = read_f64_tri::<F>(client, &self.scalar_tri)?;
                let true_r = (au_sq + z_sq).sqrt();
                let true_n = g_sq.sqrt();
                last_grad = true_n;
                if true_r <= tol_r || true_n <= tol_n || alpha == 0.0 || beta == 0.0 {
                    let converged = true_r <= tol_r || true_n <= tol_n;
                    let rel = if atb_norm > 0.0 {
                        true_n / atb_norm
                    } else {
                        true_n
                    };
                    return Ok(SolveReport {
                        converged,
                        iterations: iter,
                        residual_norm: true_n,
                        initial_residual_norm: init_grad,
                        relative_residual: rel,
                    });
                }
            }
        }

        let rel = if atb_norm > 0.0 {
            last_grad / atb_norm
        } else {
            last_grad
        };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: last_grad,
            initial_residual_norm: init_grad,
            relative_residual: rel,
        })
    }
}

/// Solve a rectangular or Tikhonov-damped least-squares problem
/// `min_x ‖A x - b‖₂² + ‖diag(d) x‖₂²` using preconditioned Fong–Saunders **LSMR**.
///
/// Convenience wrapper that allocates a temporary [`LsmrSolver`] workspace and delegates to
/// [`LsmrSolver::solve`]. For repeated solves of the same shape `(m, n)`, prefer reusing a
/// [`LsmrSolver`] to eliminate per-call GPU allocations.
///
/// # Algorithm
/// Applies `M`-preconditioned Golub–Kahan bidiagonalization with two sequential Givens QR
/// factorizations, monotonically decreasing the normal-equation residual `‖Aᵀ r - D² x‖_{M⁻¹}`
/// without forming `Aᵀ A`.
///
/// # References
/// - D. C.-L. Fong and M. A. Saunders (2011), *LSMR: An Iterative Algorithm for Sparse
///   Least-Squares Problems*, SIAM J. Sci. Comput., 33(5):2950–2971.
///
/// # Parameters
/// - `client`: Compute client used for GPU buffer allocation and kernel launches.
/// - `op`: Rectangular `m × n` operator `A` implementing [`RectangularOperator`].
/// - `precond`: Symmetric positive-definite preconditioner `M` on `ℝⁿ` (or
///   [`IdentityPreconditioner`](crate::IdentityPreconditioner)).
/// - `diag_damp`: Optional diagonal damping vector `d` of length `n`; pass `None` for undamped
///   least squares.
/// - `b`: Right-hand side vector of length `m` on the device.
/// - `x`: Initial guess vector of length `n` on entry; overwritten with the computed solution on
///   exit.
/// - `config`: Iteration limit and relative/absolute tolerances.
///
/// # Returns
/// A [`SolveReport`] reporting convergence status, iterations executed, and normal-equation
/// residual norms.
///
/// # Errors
/// Propagates all validation, dimension, numerical breakdown, and device errors from
/// [`LsmrSolver::solve`].
#[allow(clippy::too_many_arguments)]
pub fn lsmr_solve<F, A, P>(
    client: &Client,
    op: &A,
    precond: &P,
    diag_damp: Option<&DeviceVec<F>>,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &IterativeConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    A: RectangularOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "lsmr_solve")?;
    let mut solver = LsmrSolver::<F>::new(client, op.nrows(), op.ncols());
    solver.solve(client, op, precond, diag_damp, b, x, config)
}

// ============================================================================
// 3. Flexible Restarted GMRES — FGMRES(m) (Saad, 1993)
// ============================================================================

/// Workspace-reusable restarted **Flexible GMRES(m)** (`FGMRES`) solver for general non-symmetric
/// linear systems `A x = b` with variable, inner-iterative, or nonlinear right preconditioners.
///
/// # Usage and Pairing
/// Use `FgmresSolver` whenever the right preconditioner `M_j` changes across iterations—for
/// example, inner Krylov solvers (GMRES-in-GMRES, PCG-in-FGMRES), variable-tolerance AMG
/// K-cycles, domain-decomposition with inexact local solves, or nonlinear preconditioners. Unlike
/// standard [`GmresSolver`](crate::GmresSolver), `FgmresSolver` stores both the orthonormal
/// Arnoldi basis `V` (`n × (m + 1)`) and the explicitly preconditioned search directions `Z`
/// (`n × m`, where `z_j = M_j⁻¹ v_j`), reconstructing the solution directly via `x ← x + Z y`
/// without assuming `M_j` is constant. If the preconditioner is fixed (e.g., `ILU(0)`, `ILU(k)`,
/// `ILUT`, fixed AMG V-cycle), standard [`GmresSolver`](crate::GmresSolver) uses roughly half the
/// basis memory.
///
/// Pairs with any square [`LinearOperator`] and any [`Preconditioner`] (fixed or variable).
///
/// # References
/// - Y. Saad (1993), *A Flexible Inner-Outer Preconditioned GMRES Algorithm*, SIAM J. Sci.
///   Comput., 14(2):461–469.
/// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section 9.4.1.
pub struct FgmresSolver<F: Float> {
    dim: usize,
    max_restart: usize,
    scratch: DotScratch<F>,
    scalar_tmp: DeviceScalar<F>,
    v_basis: DenseMatrix<F>,
    z_basis: DenseMatrix<F>,
    r: DeviceVec<F>,
    w: DeviceVec<F>,
    z: DeviceVec<F>,
    h_handle: Handle,
    dh_handle: Handle,
    h_mat: Vec<f64>,
    cs: Vec<f64>,
    sn: Vec<f64>,
    g: Vec<f64>,
    y_host: Vec<f64>,
    y_f: Vec<F>,
}

impl<F: Float + CubeElement> FgmresSolver<F> {
    /// Allocate a reusable FGMRES GPU workspace for `n × n` linear systems up to restart
    /// dimension `max_restart`.
    ///
    /// If a subsequent [`Self::solve`] call requests a larger effective restart dimension than
    /// `max_restart`, the `V` and `Z` bases automatically grow once and are reused thereafter.
    ///
    /// # Parameters
    /// - `client`: Compute client used to allocate the dense `V` and `Z` basis matrices and
    ///   working vectors.
    /// - `n`: System dimension (`op.nrows()`).
    /// - `max_restart`: Initial Krylov subspace restart capacity `m` (clamped to at least `1`).
    ///
    /// # Returns
    /// An initialized [`FgmresSolver`] workspace.
    pub fn new(client: &Client, n: usize, max_restart: usize) -> Self {
        let cap = max_restart.max(1);
        Self {
            dim: n,
            max_restart: cap,
            scratch: DotScratch::<F>::new(client, n.max(1)),
            scalar_tmp: DeviceScalar::<F>::zero(client),
            v_basis: DenseMatrix::uninit(client, n, cap + 1),
            z_basis: DenseMatrix::uninit(client, n, cap),
            r: DeviceVec::uninit(client, n),
            w: DeviceVec::uninit(client, n),
            z: DeviceVec::uninit(client, n),
            h_handle: client.empty((cap + 1) * size_of::<F>()),
            dh_handle: client.empty((cap + 1) * size_of::<F>()),
            h_mat: vec![0.0f64; (cap + 1) * cap],
            cs: vec![0.0f64; cap],
            sn: vec![0.0f64; cap],
            g: vec![0.0f64; cap + 1],
            y_host: vec![0.0f64; cap],
            y_f: Vec::with_capacity(cap),
        }
    }

    /// Problem dimension `n` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected system size `n` for `op`, `b`, and `x`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Current Krylov subspace restart capacity `max_restart`.
    ///
    /// # Returns
    /// Maximum restart length `m` supported without reallocating `V` and `Z`.
    #[inline]
    pub fn max_restart(&self) -> usize {
        self.max_restart
    }

    fn ensure_restart_capacity(&mut self, client: &Client, m: usize) {
        if m <= self.max_restart {
            return;
        }
        self.max_restart = m;
        self.v_basis = DenseMatrix::uninit(client, self.dim, m + 1);
        self.z_basis = DenseMatrix::uninit(client, self.dim, m);
        self.h_handle = client.empty((m + 1) * size_of::<F>());
        self.dh_handle = client.empty((m + 1) * size_of::<F>());
        self.h_mat.resize((m + 1) * m, 0.0);
        self.cs.resize(m, 0.0);
        self.sn.resize(m, 0.0);
        self.g.resize(m + 1, 0.0);
        self.y_host.resize(m, 0.0);
    }
}

impl<F: Float + CubeElement + num_traits::Float> FgmresSolver<F> {
    /// Solve a general non-symmetric linear system `A x = b` with a possibly variable right
    /// preconditioner using restarted Flexible GMRES (`FGMRES(m)`).
    ///
    /// # Algorithm
    /// Each restart cycle builds the Arnoldi relation `A Z_m = V_{m+1} H̄_m` where
    /// `z_j = M_j⁻¹ v_j` is stored explicitly in `Z[:, j]` and `w = A z_j` is orthogonalized
    /// against `V[:, 0..=j]` via BLAS-2 `gemv` Classical Gram–Schmidt (with a second CGS2 / DGKS
    /// pass when `config.reorthogonalize` is `true`). Incremental Givens rotations reduce the
    /// upper Hessenberg matrix `H̄_m` on the host, tracking the minimal residual norm
    /// `|g_{j+1}| = ‖b - A x_{j+1}‖₂`. At cycle exit, `H y = g` is back-solved, `x` is updated as
    /// `x ← x + Z[:, 0..k] y`, and the true Euclidean residual `‖b - A x‖₂` is verified against
    /// `max(atol, rtol · ‖b‖₂)`.
    ///
    /// # References
    /// - Y. Saad (1993), *A Flexible Inner-Outer Preconditioned GMRES Algorithm*, SIAM J. Sci.
    ///   Comput., 14(2):461–469.
    /// - Y. Saad (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, Section
    ///   9.4.1.
    ///
    /// # Parameters
    /// - `client`: Compute client used to execute GPU kernels and synchronize Hessenberg entries.
    /// - `op`: Square `n × n` linear operator `A` implementing [`LinearOperator`].
    /// - `precond`: Right preconditioner `M_j` implementing [`Preconditioner`] (may vary or be
    ///   nonlinear across calls).
    /// - `b`: Right-hand side vector of length `n` on the device.
    /// - `x`: Initial guess vector of length `n` on entry; overwritten in-place with the computed
    ///   solution on exit.
    /// - `config`: Restart length `m`, iteration limit, tolerances, and reorthogonalization flag.
    ///
    /// # Returns
    /// A [`SolveReport`] reporting convergence status, total Arnoldi iterations, and verified true
    /// residual norms.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config.max_iters == 0` or `config.restart == 0`.
    /// - [`LibreSparseError::EmptyInput`] if `self.dim == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op.nrows()`, `b.len()`, or `x.len()` does not
    ///   equal `self.dim`.
    /// - [`LibreSparseError::DeviceError`] or errors propagated from `op`, `precond`, or BLAS-2
    ///   `gemv`.
    pub fn solve<A, P>(
        &mut self,
        client: &Client,
        op: &A,
        precond: &P,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &GmresConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        if config.max_iters == 0 || config.restart == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "GmresConfig::max_iters and restart must be >= 1".into(),
            ));
        }
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("FgmresSolver::solve"));
        }
        if op.nrows() != n || b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "FgmresSolver::solve dims",
                expected: n,
                actual: if op.nrows() != n {
                    op.nrows()
                } else if b.len() != n {
                    b.len()
                } else {
                    x.len()
                },
            });
        }

        let m = config.restart.min(n).min(config.max_iters);
        self.ensure_restart_capacity(client, m);

        let b_norm = dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);
        let (cc_n, cd_n) = launch_config_1d(n);

        let mut total_iters = 0usize;
        let mut last_resid;
        let mut initial_r_norm: Option<f64> = None;

        loop {
            op.apply(client, x, &mut self.w)?;
            self.r.copy_from(client, b)?;
            axpy(client, F::new(-1.0), &self.w, &mut self.r)?;

            let beta = dot_f64_scratch(
                client,
                &self.r,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
            let init_r = *initial_r_norm.get_or_insert(beta);
            last_resid = beta;
            if beta <= tol {
                let rel = if b_norm > 0.0 { beta / b_norm } else { beta };
                return Ok(SolveReport {
                    converged: true,
                    iterations: total_iters,
                    residual_norm: beta,
                    initial_residual_norm: init_r,
                    relative_residual: rel,
                });
            }
            if total_iters >= config.max_iters {
                break;
            }

            // V[:, 0] = r / beta
            unsafe {
                write_scaled_col_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.r.as_array_arg(),
                    self.v_basis.as_array_arg(),
                    InputScalar::new(f_from_f64::<F>(1.0 / beta), F::elem_type_native()),
                    0u32,
                    n as u32,
                );
            }

            self.h_mat[..(m + 1) * m].fill(0.0);
            self.g[..(m + 1)].fill(0.0);
            self.g[0] = beta;

            let mut k_done = 0usize;
            let mut converged_in_cycle = false;

            for j in 0..m {
                if total_iters >= config.max_iters {
                    break;
                }
                total_iters += 1;
                k_done = j + 1;

                // r <- V[:, j]; z = M_j^{-1} r; Z[:, j] = z; w = A z.
                unsafe {
                    read_col_kernel::launch_unchecked::<F>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.v_basis.as_array_arg(),
                        self.r.as_array_arg(),
                        (j * n) as u32,
                        n as u32,
                    );
                }
                precond.apply(client, &self.r, &mut self.z)?;
                unsafe {
                    write_scaled_col_kernel::launch_unchecked::<F>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.z.as_array_arg(),
                        self.z_basis.as_array_arg(),
                        InputScalar::new(F::new(1.0), F::elem_type_native()),
                        (j * n) as u32,
                        n as u32,
                    );
                }
                op.apply(client, &self.z, &mut self.w)?;

                // BLAS-2 CGS / CGS2 orthogonalization against V[:, 0..=j].
                let v_sub = self.v_basis.prefix_cols_view(j + 1);
                let mut h_col = DeviceVec::<F>::from_handle(self.h_handle.clone(), j + 1);
                gemv(
                    client,
                    Transpose::Trans,
                    F::new(1.0),
                    &v_sub,
                    &self.w,
                    F::new(0.0),
                    &mut h_col,
                )?;
                gemv(
                    client,
                    Transpose::NoTrans,
                    F::new(-1.0),
                    &v_sub,
                    &h_col,
                    F::new(1.0),
                    &mut self.w,
                )?;
                if config.reorthogonalize {
                    let mut dh_col = DeviceVec::<F>::from_handle(self.dh_handle.clone(), j + 1);
                    gemv(
                        client,
                        Transpose::Trans,
                        F::new(1.0),
                        &v_sub,
                        &self.w,
                        F::new(0.0),
                        &mut dh_col,
                    )?;
                    gemv(
                        client,
                        Transpose::NoTrans,
                        F::new(-1.0),
                        &v_sub,
                        &dh_col,
                        F::new(1.0),
                        &mut self.w,
                    )?;
                    axpy(client, F::new(1.0), &dh_col, &mut h_col)?;
                }

                let h_host = h_col.to_vec(client)?;
                for (i, &val) in h_host.iter().enumerate() {
                    self.h_mat[i + j * (m + 1)] = f_to_f64(val);
                }
                let w_norm = dot_f64_scratch(
                    client,
                    &self.w,
                    &self.w,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt();
                self.h_mat[(j + 1) + j * (m + 1)] = w_norm;

                if w_norm > 0.0 {
                    unsafe {
                        write_scaled_col_kernel::launch_unchecked::<F>(
                            client,
                            cc_n.clone(),
                            cd_n,
                            self.w.as_array_arg(),
                            self.v_basis.as_array_arg(),
                            InputScalar::new(f_from_f64::<F>(1.0 / w_norm), F::elem_type_native()),
                            ((j + 1) * n) as u32,
                            n as u32,
                        );
                    }
                }

                // Apply previous Givens rotations to H[:, j].
                for i in 0..j {
                    let hi = self.h_mat[i + j * (m + 1)];
                    let hi1 = self.h_mat[(i + 1) + j * (m + 1)];
                    self.h_mat[i + j * (m + 1)] = self.cs[i] * hi + self.sn[i] * hi1;
                    self.h_mat[(i + 1) + j * (m + 1)] = -self.sn[i] * hi + self.cs[i] * hi1;
                }
                let hjj = self.h_mat[j + j * (m + 1)];
                let hj1j = self.h_mat[(j + 1) + j * (m + 1)];
                let r_giv = hjj.hypot(hj1j);
                if r_giv == 0.0 {
                    self.cs[j] = 1.0;
                    self.sn[j] = 0.0;
                } else {
                    self.cs[j] = hjj / r_giv;
                    self.sn[j] = hj1j / r_giv;
                }
                self.h_mat[j + j * (m + 1)] = r_giv;
                self.h_mat[(j + 1) + j * (m + 1)] = 0.0;

                let gj = self.g[j];
                self.g[j] = self.cs[j] * gj;
                self.g[j + 1] = -self.sn[j] * gj;

                last_resid = self.g[j + 1].abs();
                if last_resid <= tol || w_norm == 0.0 {
                    converged_in_cycle = true;
                    break;
                }
            }

            if k_done > 0 {
                // Back-solve upper triangular H[0..k_done, 0..k_done] y = g[0..k_done].
                self.y_host[..k_done].fill(0.0);
                for i in (0..k_done).rev() {
                    let mut sum = self.g[i];
                    for c in (i + 1)..k_done {
                        sum -= self.h_mat[i + c * (m + 1)] * self.y_host[c];
                    }
                    let diag = self.h_mat[i + i * (m + 1)];
                    self.y_host[i] = if diag.abs() > 0.0 { sum / diag } else { 0.0 };
                }
                self.y_f.clear();
                self.y_f
                    .extend(self.y_host[..k_done].iter().map(|&v| f_from_f64::<F>(v)));
                let y_dev = DeviceVec::<F>::from_slice(client, &self.y_f);
                let z_sub = self.z_basis.prefix_cols_view(k_done);
                // x <- x + Z[:, 0..k_done] * y
                gemv(
                    client,
                    Transpose::NoTrans,
                    F::new(1.0),
                    &z_sub,
                    &y_dev,
                    F::new(1.0),
                    x,
                )?;
            }

            if converged_in_cycle && last_resid <= tol {
                // Loop back once to verify true residual ||b - A x||_2.
                continue;
            }
            if total_iters >= config.max_iters {
                // Compute true final residual.
                op.apply(client, x, &mut self.w)?;
                self.r.copy_from(client, b)?;
                axpy(client, F::new(-1.0), &self.w, &mut self.r)?;
                last_resid = dot_f64_scratch(
                    client,
                    &self.r,
                    &self.r,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt();
                break;
            }
        }

        let init_r = initial_r_norm.unwrap_or(last_resid);
        let rel = if b_norm > 0.0 {
            last_resid / b_norm
        } else {
            last_resid
        };
        Ok(SolveReport {
            converged: last_resid <= tol,
            iterations: total_iters,
            residual_norm: last_resid,
            initial_residual_norm: init_r,
            relative_residual: rel,
        })
    }
}

/// Solve a general non-symmetric linear system `A x = b` with a possibly variable or nonlinear
/// right preconditioner using restarted **Flexible GMRES(m)** (`FGMRES`).
///
/// Convenience wrapper that allocates a temporary [`FgmresSolver`] workspace and delegates to
/// [`FgmresSolver::solve`]. For repeated solves of the same dimension `n`, prefer reusing an
/// [`FgmresSolver`] to avoid reallocating the `V` and `Z` Krylov bases.
///
/// # Algorithm
/// Builds the flexible Arnoldi factorization `A Z_m = V_{m+1} H̄_m` using BLAS-2 CGS / CGS2
/// orthogonalization and Givens QR reduction, updating `x ← x + Z_k y` at each restart boundary.
///
/// # References
/// - Y. Saad (1993), *A Flexible Inner-Outer Preconditioned GMRES Algorithm*, SIAM J. Sci.
///   Comput., 14(2):461–469.
///
/// # Parameters
/// - `client`: Compute client used for GPU buffer allocation and kernel launches.
/// - `op`: Square `n × n` linear operator `A` implementing [`LinearOperator`].
/// - `precond`: Right preconditioner `M_j` implementing [`Preconditioner`] (may vary across
///   iterations).
/// - `b`: Right-hand side vector of length `n` on the device.
/// - `x`: Initial guess vector of length `n` on entry; overwritten with the computed solution on
///   exit.
/// - `config`: Restart length `m`, iteration limit, tolerances, and reorthogonalization flag.
///
/// # Returns
/// A [`SolveReport`] reporting convergence status, total iterations, and verified true residuals.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0`.
/// - Propagates [`LibreSparseError::InvalidConfig`], [`LibreSparseError::DimensionMismatch`],
///   [`LibreSparseError::DeviceError`], and operator/preconditioner errors from
///   [`FgmresSolver::solve`].
pub fn fgmres_solve<F, A, P>(
    client: &Client,
    op: &A,
    precond: &P,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &GmresConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "fgmres_solve")?;
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("fgmres_solve"));
    }
    let m = config.restart.min(n).min(config.max_iters.max(1));
    let mut solver = FgmresSolver::<F>::new(client, n, m);
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 4. Truncated Flexible Conjugate Gradient — FCG(m_max) (Notay, 2000)
// ============================================================================

/// Configuration for Notay's truncated Flexible Conjugate Gradient (`FCG(m_max)`) solver
/// ([`FcgSolver`] / [`fcg_solve`]).
///
/// Controls the iteration budget, truncation window `m_max` for explicit `A`-orthogonalization
/// against previous search directions, and stopping tolerances `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
#[derive(Debug, Clone, Copy)]
pub struct FcgConfig {
    /// Maximum number of FCG iterations allowed. Must be `≥ 1` (default: `1_000`).
    pub max_iters: usize,
    /// Number of previous `(d_j, A d_j)` search-direction pairs retained in the ring buffer for
    /// explicit `A`-orthogonalization (`m_max ≥ 1`, default: `10`). Setting `1` recovers
    /// Polak–Ribière / Inexact Preconditioned CG (`IPCG`), while larger values (`5..=20`) recover
    /// near-full CG optimality when the preconditioner varies strongly.
    pub truncation: usize,
    /// Relative residual tolerance: converges when `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`. Must be
    /// finite and `≥ 0.0` (default: `1e-8`).
    pub rtol: f64,
    /// Absolute residual tolerance floor: converges when `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
    /// Must be finite and `≥ 0.0` (default: `0.0`).
    pub atol: f64,
}

impl Default for FcgConfig {
    fn default() -> Self {
        Self {
            max_iters: 1_000,
            truncation: 10,
            rtol: 1e-8,
            atol: 0.0,
        }
    }
}

impl FcgConfig {
    fn validate(&self) -> Result<()> {
        if self.max_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "FcgConfig::max_iters must be >= 1".into(),
            ));
        }
        if self.truncation == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "FcgConfig::truncation must be >= 1".into(),
            ));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 || !self.atol.is_finite() || self.atol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "FcgConfig tolerances must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }
}

/// Workspace-reusable truncated **Flexible Conjugate Gradient** (`FCG(m_max)`) solver for
/// symmetric positive-definite (SPD) linear systems `A x = b` with variable, inexact, or
/// nonlinear preconditioners.
///
/// # Usage and Pairing
/// Standard [`PcgSolver`](crate::PcgSolver) assumes a **fixed** linear SPD preconditioner and can
/// lose `A`-orthogonality or diverge if `M_k` varies from step to step. Use `FcgSolver` on SPD
/// systems paired with **variable or nonlinear** SPD-like preconditioners such as:
/// - Algebraic Multigrid K-cycles ([`AmgCycle::K`](crate::AmgCycle::K) in
///   [`AmgPreconditioner`](crate::AmgPreconditioner)).
/// - Inner Krylov solvers (e.g., PCG-in-FCG or GMRES-in-FCG) with loose or adaptive tolerances.
/// - Domain decomposition preconditioners with inexact local iterative subdomain solves.
///
/// Retains a ring buffer of up to `truncation` (`m_max`) previous `(d_j, A d_j)` pairs on the GPU
/// and performs explicit `A`-orthogonalization via two BLAS-2 `gemv` launches per iteration. For
/// **fixed** SPD preconditioners, prefer [`PcgSolver`](crate::PcgSolver) for lower memory and
/// fused kernel throughput.
///
/// # References
/// - Y. Notay (2000), *Flexible Conjugate Gradients*, SIAM J. Sci. Comput., 22(4):1444–1460.
pub struct FcgSolver<F: Float> {
    dim: usize,
    max_trunc: usize,
    scratch: DotScratch<F>,
    scalar_tmp: DeviceScalar<F>,
    d_hist: DenseMatrix<F>,
    q_hist: DenseMatrix<F>,
    r: DeviceVec<F>,
    z: DeviceVec<F>,
    d: DeviceVec<F>,
    q: DeviceVec<F>,
    coeffs_handle: Handle,
    dq_dots: Vec<f64>,
    coeffs_f: Vec<F>,
}

impl<F: Float + CubeElement> FcgSolver<F> {
    /// Pre-allocate a reusable FCG GPU workspace for `n × n` SPD linear systems with initial
    /// truncation window capacity `max_trunc`.
    ///
    /// If a subsequent [`Self::solve`] call requests a larger `config.truncation` than
    /// `max_trunc`, the `(D, Q)` history matrices automatically grow once and are reused
    /// thereafter.
    ///
    /// # Parameters
    /// - `client`: Compute client used to allocate the dense `d_hist`/`q_hist` ring buffers and
    ///   working vectors.
    /// - `n`: System dimension (`op.nrows()`).
    /// - `max_trunc`: Initial truncation window capacity `m_max` (clamped to at least `1`).
    ///
    /// # Returns
    /// An initialized [`FcgSolver`] workspace.
    pub fn new(client: &Client, n: usize, max_trunc: usize) -> Self {
        let cap = max_trunc.max(1);
        Self {
            dim: n,
            max_trunc: cap,
            scratch: DotScratch::<F>::new(client, n.max(1)),
            scalar_tmp: DeviceScalar::<F>::zero(client),
            d_hist: DenseMatrix::uninit(client, n, cap),
            q_hist: DenseMatrix::uninit(client, n, cap),
            r: DeviceVec::uninit(client, n),
            z: DeviceVec::uninit(client, n),
            d: DeviceVec::uninit(client, n),
            q: DeviceVec::uninit(client, n),
            coeffs_handle: client.empty(cap * size_of::<F>()),
            dq_dots: vec![0.0f64; cap],
            coeffs_f: Vec::with_capacity(cap),
        }
    }

    /// Problem dimension `n` this workspace was allocated for.
    ///
    /// # Returns
    /// Expected system size `n` for `op`, `b`, and `x`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    fn ensure_trunc_capacity(&mut self, client: &Client, trunc: usize) {
        if trunc <= self.max_trunc {
            return;
        }
        self.max_trunc = trunc;
        self.d_hist = DenseMatrix::uninit(client, self.dim, trunc);
        self.q_hist = DenseMatrix::uninit(client, self.dim, trunc);
        self.coeffs_handle = client.empty(trunc * size_of::<F>());
        self.dq_dots.resize(trunc, 0.0);
    }
}

impl<F: Float + CubeElement + num_traits::Float> FcgSolver<F> {
    /// Solve the symmetric positive-definite linear system `A x = b` with a possibly variable
    /// preconditioner using Notay's truncated Flexible Conjugate Gradient `FCG(m_max)`.
    ///
    /// # Algorithm
    /// At each iteration `k`:
    /// 1. Applies the (possibly varying) preconditioner `z_k = M_k⁻¹ r_k`.
    /// 2. Explicitly `A`-orthogonalizes `d_k = z_k - Σ_j (⟨z_k, q_j⟩ / ⟨d_j, q_j⟩) d_j` against
    ///    the `min(k, m_max)` stored `(d_j, q_j = A d_j)` pairs via two BLAS-2 `gemv` launches.
    /// 3. Computes `q_k = A d_k`, exact line-search step `α_k = ⟨d_k, r_k⟩ / ⟨d_k, q_k⟩`, updates
    ///    `x_{k+1} = x_k + α_k d_k` and `r_{k+1} = r_k - α_k q_k`, and stores `(d_k, q_k)` into
    ///    ring-buffer slot `k mod m_max`.
    ///
    /// Terminates when `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)` or `config.max_iters` is reached.
    ///
    /// # References
    /// - Y. Notay (2000), *Flexible Conjugate Gradients*, SIAM J. Sci. Comput., 22(4):1444–1460.
    ///
    /// # Parameters
    /// - `client`: Compute client used to launch GPU kernels and scalar reductions.
    /// - `op`: Symmetric positive-definite `n × n` linear operator `A` implementing
    ///   [`LinearOperator`].
    /// - `precond`: Preconditioner `M_k` implementing [`Preconditioner`] (may vary or be nonlinear
    ///   across iterations).
    /// - `b`: Right-hand side vector of length `n` on the device.
    /// - `x`: Initial guess vector of length `n` on entry; overwritten in-place with the computed
    ///   solution on exit.
    /// - `config`: Iteration limit, truncation window `m_max`, and relative/absolute tolerances.
    ///
    /// # Returns
    /// A [`SolveReport`] reporting convergence status, iterations executed, and Euclidean residual
    /// norms.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::EmptyInput`] if `self.dim == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op.nrows()`, `b.len()`, or `x.len()` does not
    ///   match `self.dim`.
    /// - [`LibreSparseError::NumericalBreakdown`] if `⟨d_k, A d_k⟩ ≤ 0` or non-finite (indicating
    ///   `A` is not SPD).
    /// - [`LibreSparseError::DeviceError`] or errors propagated from `op`, `precond`, or `gemv`.
    pub fn solve<A, P>(
        &mut self,
        client: &Client,
        op: &A,
        precond: &P,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &FcgConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("FcgSolver::solve"));
        }
        if op.nrows() != n || b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "FcgSolver::solve dims",
                expected: n,
                actual: if op.nrows() != n {
                    op.nrows()
                } else if b.len() != n {
                    b.len()
                } else {
                    x.len()
                },
            });
        }

        let trunc = config.truncation.min(n).max(1);
        self.ensure_trunc_capacity(client, trunc);

        let b_norm = dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);
        let (cc_n, cd_n) = launch_config_1d(n);

        // r = b - A x
        op.apply(client, x, &mut self.q)?;
        self.r.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.q, &mut self.r)?;
        let r0_norm = dot_f64_scratch(
            client,
            &self.r,
            &self.r,
            &mut self.scalar_tmp,
            &mut self.scratch,
        )?
        .sqrt();
        if r0_norm <= tol {
            let rel = if b_norm > 0.0 {
                r0_norm / b_norm
            } else {
                r0_norm
            };
            return Ok(SolveReport {
                converged: true,
                iterations: 0,
                residual_norm: r0_norm,
                initial_residual_norm: r0_norm,
                relative_residual: rel,
            });
        }

        let mut hist_len = 0usize;
        let mut last_resid = r0_norm;

        for iter in 0..config.max_iters {
            precond.apply(client, &self.r, &mut self.z)?;
            self.d.copy_from(client, &self.z)?;

            // A-orthogonalize d against stored (d_j, q_j) pairs in two BLAS-2 GEMV launches.
            if hist_len > 0 {
                let q_sub = self.q_hist.prefix_cols_view(hist_len);
                let d_sub = self.d_hist.prefix_cols_view(hist_len);
                let mut dots_dev =
                    DeviceVec::<F>::from_handle(self.coeffs_handle.clone(), hist_len);
                gemv(
                    client,
                    Transpose::Trans,
                    F::new(1.0),
                    &q_sub,
                    &self.z,
                    F::new(0.0),
                    &mut dots_dev,
                )?;
                let dots_host = dots_dev.to_vec(client)?;
                self.coeffs_f.clear();
                for (j, &dot_v) in dots_host.iter().enumerate() {
                    let dq = self.dq_dots[j];
                    let beta_j = if dq.abs() > 0.0 {
                        f_to_f64(dot_v) / dq
                    } else {
                        0.0
                    };
                    self.coeffs_f.push(f_from_f64::<F>(beta_j));
                }
                let coeffs_dev = DeviceVec::<F>::from_slice(client, &self.coeffs_f);
                gemv(
                    client,
                    Transpose::NoTrans,
                    F::new(-1.0),
                    &d_sub,
                    &coeffs_dev,
                    F::new(1.0),
                    &mut self.d,
                )?;
            }

            op.apply(client, &self.d, &mut self.q)?;
            let dq = dot_f64_scratch(
                client,
                &self.d,
                &self.q,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            if !dq.is_finite() || dq <= 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter + 1,
                    reason: format!("FCG operator is not SPD (<d, A d> = {dq:e})"),
                });
            }
            let dr = dot_f64_scratch(
                client,
                &self.d,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            let alpha = dr / dq;

            axpy(client, f_from_f64::<F>(alpha), &self.d, x)?;
            axpy(client, f_from_f64::<F>(-alpha), &self.q, &mut self.r)?;

            last_resid = dot_f64_scratch(
                client,
                &self.r,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
            if last_resid <= tol {
                let rel = if b_norm > 0.0 {
                    last_resid / b_norm
                } else {
                    last_resid
                };
                return Ok(SolveReport {
                    converged: true,
                    iterations: iter + 1,
                    residual_norm: last_resid,
                    initial_residual_norm: r0_norm,
                    relative_residual: rel,
                });
            }

            // Store (d, q, dq) in ring buffer slot `iter % trunc`.
            let slot = iter % trunc;
            self.dq_dots[slot] = dq;
            unsafe {
                write_scaled_col_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.d.as_array_arg(),
                    self.d_hist.as_array_arg(),
                    InputScalar::new(F::new(1.0), F::elem_type_native()),
                    (slot * n) as u32,
                    n as u32,
                );
                write_scaled_col_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    self.q.as_array_arg(),
                    self.q_hist.as_array_arg(),
                    InputScalar::new(F::new(1.0), F::elem_type_native()),
                    (slot * n) as u32,
                    n as u32,
                );
            }
            if hist_len < trunc {
                hist_len += 1;
            }
        }

        let rel = if b_norm > 0.0 {
            last_resid / b_norm
        } else {
            last_resid
        };
        Ok(SolveReport {
            converged: false,
            iterations: config.max_iters,
            residual_norm: last_resid,
            initial_residual_norm: r0_norm,
            relative_residual: rel,
        })
    }
}

/// Solves a symmetric positive-definite (SPD) linear system `A x = b` with a possibly variable
/// or nonlinear preconditioner using truncated **Flexible Conjugate Gradient** (`FCG(m_max)`).
///
/// Convenience one-shot wrapper around [`FcgSolver::new`] and [`FcgSolver::solve`]. For
/// repeated solves of the same dimension `n`, prefer reusing an [`FcgSolver`] to avoid
/// reallocating the `(d, A d)` direction-history ring buffers on every call.
///
/// # Algorithm
///
/// Executes Notay's truncated Flexible CG: at each iteration `k`, applies the (possibly
/// iteration-dependent) preconditioner `z_k = M_k⁻¹ r_k`, explicitly `A`-orthogonalizes `z_k`
/// against the most recent `min(k, m_max)` stored search directions `(d_j, q_j = A d_j)` via
/// two BLAS-2 `gemv` launches, updates `x` and `r` along the resulting direction `d_k`, and
/// overwrites ring-buffer slot `k mod m_max`.
///
/// # References
///
/// - Y. Notay, *"Flexible Conjugate Gradients"*, SIAM J. Sci. Comput., 22(4):1444–1460, 2000.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate temporary workspace and launch kernels.
/// - `op`: Symmetric positive-definite `n × n` [`LinearOperator`] representing `A`.
/// - `precond`: Possibly variable or nonlinear [`Preconditioner`] (e.g., an inner iterative
///   solver, inexact AMG cycle, or adaptive domain-decomposition preconditioner).
/// - `b`: Right-hand side device vector of length `n`.
/// - `x`: Initial guess on entry; overwritten in place with the computed solution on exit.
/// - `config`: Iteration limit, truncation window `m_max`, and stopping tolerances
///   ([`FcgConfig`]).
///
/// # Returns
///
/// A [`SolveReport`] reporting convergence, iteration count, and Euclidean residual norms.
///
/// # Errors
///
/// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0`.
/// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or `x.len() != op.nrows()`.
/// - [`LibreSparseError::NumericalBreakdown`] if `⟨d, A d⟩ ≤ 0` or is non-finite (indicating
///   `A` is not SPD).
/// - [`LibreSparseError::DeviceError`] if a device readback fails.
pub fn fcg_solve<F, A, P>(
    client: &Client,
    op: &A,
    precond: &P,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &FcgConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "fcg_solve")?;
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("fcg_solve"));
    }
    let mut solver = FcgSolver::<F>::new(client, n, config.truncation.min(n).max(1));
    solver.solve(client, op, precond, b, x, config)
}

// ============================================================================
// 5. Right-Preconditioned IDR(s) (Sonneveld & van Gijzen, 2008)
// ============================================================================

/// Configuration parameters for right-preconditioned **IDR(s)** ([`IdrsSolver`] / [`idrs_solve`]).
///
/// Controls the shadow-space dimension `s`, iteration budget, stopping tolerances, and the
/// Sleijpen–van der Vorst `ω`-stabilization angle threshold.
#[derive(Debug, Clone, Copy)]
pub struct IdrsConfig {
    /// Maximum number of matrix-vector products (`op.apply` calls) permitted before terminating
    /// with `converged = false` (must be `>= 1`; default `1_000`).
    pub max_iters: usize,
    /// Dimension `s` of the orthonormal shadow space `P` (`n × s`, must be `>= 1`; default `4`,
    /// typical values `2..=8`). Larger `s` increases work and storage linearly (`O(s)` vectors)
    /// while approaching full-GMRES convergence on strongly non-normal matrices; `s = 1` behaves
    /// similarly to BiCGSTAB.
    pub s: usize,
    /// Relative Euclidean residual tolerance (must be finite and `>= 0.0`; default `1e-8`).
    /// Convergence requires `‖r_k‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
    pub rtol: f64,
    /// Absolute Euclidean residual tolerance floor (must be finite and `>= 0.0`; default `0.0`).
    pub atol: f64,
    /// Sleijpen–van der Vorst `ω`-stabilization angle threshold `κ ∈ [0, 1]` (default `0.7`).
    /// Whenever `|cos ∠(t, r)| < angle`, `ω` is rescaled away from zero to preserve convergence
    /// on matrices with strongly skew-symmetric or complex-conjugate spectra. Setting `0.0`
    /// disables angle stabilization (pure minimal-residual `ω`).
    pub angle: f64,
}

impl Default for IdrsConfig {
    fn default() -> Self {
        Self {
            max_iters: 1_000,
            s: 4,
            rtol: 1e-8,
            atol: 0.0,
            angle: 0.7,
        }
    }
}

impl IdrsConfig {
    fn validate(&self) -> Result<()> {
        if self.max_iters == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "IdrsConfig::max_iters must be >= 1".into(),
            ));
        }
        if self.s == 0 {
            return Err(LibreSparseError::InvalidConfig(
                "IdrsConfig::s must be >= 1".into(),
            ));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 || !self.atol.is_finite() || self.atol < 0.0 {
            return Err(LibreSparseError::InvalidConfig(
                "IdrsConfig tolerances must be finite and >= 0".into(),
            ));
        }
        if !self.angle.is_finite() || self.angle < 0.0 || self.angle > 1.0 {
            return Err(LibreSparseError::InvalidConfig(
                "IdrsConfig::angle must be in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

/// Small host dense LU solve for `k x k` lower/general matrix `M[r + c * s]` (`k <= s`).
fn solve_small_dense(a: &[f64], b: &[f64], s: usize, k_start: usize) -> Option<Vec<f64>> {
    let dim = s - k_start;
    let mut mat = vec![0.0f64; dim * dim];
    let mut rhs = vec![0.0f64; dim];
    for i in 0..dim {
        rhs[i] = b[k_start + i];
        for j in 0..dim {
            mat[i * dim + j] = a[(k_start + i) + (k_start + j) * s];
        }
    }
    // Partial-pivoting Gaussian elimination.
    for p in 0..dim {
        let mut best_r = p;
        let mut best_v = mat[p * dim + p].abs();
        for r in (p + 1)..dim {
            let v = mat[r * dim + p].abs();
            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }
        if best_v < 1e-30 {
            return None;
        }
        if best_r != p {
            for c in p..dim {
                mat.swap(p * dim + c, best_r * dim + c);
            }
            rhs.swap(p, best_r);
        }
        let piv = mat[p * dim + p];
        for r in (p + 1)..dim {
            let fac = mat[r * dim + p] / piv;
            mat[r * dim + p] = 0.0;
            for c in (p + 1)..dim {
                mat[r * dim + c] -= fac * mat[p * dim + c];
            }
            rhs[r] -= fac * rhs[p];
        }
    }
    let mut sol = vec![0.0f64; dim];
    for i in (0..dim).rev() {
        let mut sum = rhs[i];
        for c in (i + 1)..dim {
            sum -= mat[i * dim + c] * sol[c];
        }
        sol[i] = sum / mat[i * dim + i];
    }
    Some(sol)
}

/// Deterministic splitmix64 PRNG for constructing well-conditioned orthonormal shadow space `P`.
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Workspace-reusable right-preconditioned **IDR(s)** (Induced Dimension Reduction) solver for
/// general non-symmetric linear systems `A x = b`.
///
/// Implements the biorthogonalized Sonneveld–van Gijzen `IDR(s)` algorithm, generating residuals
/// in nested shrinking Sonneveld spaces `G_j` of codimension `s` using only `O(s)` workspace
/// vectors (`3 s + 4` vectors of length `n`, with `s = 4` by default).
///
/// # When to Use
///
/// - **Matrix class**: General non-symmetric, indefinite, or strongly non-normal square linear
///   systems (convection-dominated PDEs, Helmholtz/Maxwell systems, circuit simulation) where
///   short-recurrence [`crate::BiCgStabSolver`] stagnates or oscillates, yet restarted
///   [`crate::GmresSolver`] requires too much basis memory (`m` large).
/// - **Preconditioning**: Uses **right** preconditioning (`A M⁻¹ u = b`, `x = M⁻¹ u`), so the
///   tracked residual is the exact unpreconditioned residual `r = b - A x`. Pairs naturally with
///   [`crate::Ilu0Preconditioner`], [`crate::IlukPreconditioner`], [`crate::IlutPreconditioner`],
///   [`crate::SpaiPreconditioner`], or [`crate::AinvPreconditioner`].
/// - **Workspace reuse**: Pre-allocates the deterministic orthonormal shadow basis `P` (`n × s`),
///   search/image matrices `U` and `G` (`n × s`), and scratch vectors once in [`IdrsSolver::new`];
///   automatically expands capacity once if a subsequent [`IdrsSolver::solve`] requests a larger `s`.
///
/// # References
///
/// - P. Sonneveld and M. B. van Gijzen, *"IDR(s): A Family of Simple and Fast Algorithms for
///   Solving Large Nonsymmetric Systems of Linear Equations"*, SIAM J. Sci. Comput.,
///   31(2):1035–1062, 2008.
/// - M. B. van Gijzen and P. Sonneveld, *"Algorithm 913: An Elegant IDR(s) Variant that
///   Efficiently Exploits Biorthogonality Properties"*, ACM Trans. Math. Softw., 38(1):5:1–5:19,
///   2011.
/// - G. L. G. Sleijpen and H. A. van der Vorst, *"Maintaining Convergence Properties of
///   BiCGstab Methods in Finite Precision Arithmetic"*, Numerical Algorithms, 10(2):203–223, 1995.
pub struct IdrsSolver<F: Float> {
    dim: usize,
    max_s: usize,
    scratch: DotScratch<F>,
    scalar_tmp: DeviceScalar<F>,
    p_mat: DenseMatrix<F>, // n x s (orthonormal shadow basis)
    g_mat: DenseMatrix<F>, // n x s
    u_mat: DenseMatrix<F>, // n x s
    r: DeviceVec<F>,
    v: DeviceVec<F>,
    t: DeviceVec<F>,
    z: DeviceVec<F>,
    s_handle: Handle,
}

impl<F: Float + CubeElement + num_traits::Float> IdrsSolver<F> {
    /// Pre-allocates an IDR(s) workspace for `n × n` linear systems up to shadow dimension
    /// `max_s`.
    ///
    /// Builds a deterministic, well-conditioned orthonormal shadow basis `P` (`n × max_s.max(1)`)
    /// using a seeded `splitmix64` sequence orthogonalized via Modified Gram–Schmidt in `f64`.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to allocate GPU buffers and upload `P`.
    /// - `n`: Matrix and vector dimension.
    /// - `max_s`: Initial shadow-space capacity (clamped to at least `1`; grows on demand if a
    ///   later [`IdrsSolver::solve`] requests a larger [`IdrsConfig::s`]).
    ///
    /// # Returns
    ///
    /// A new [`IdrsSolver`] ready for repeated solves of dimension `n`.
    pub fn new(client: &Client, n: usize, max_s: usize) -> Self {
        let cap = max_s.max(1);
        let p_mat = Self::build_shadow_basis(client, n, cap);
        Self {
            dim: n,
            max_s: cap,
            scratch: DotScratch::<F>::new(client, n.max(1)),
            scalar_tmp: DeviceScalar::<F>::zero(client),
            p_mat,
            g_mat: DenseMatrix::zeros(client, n, cap),
            u_mat: DenseMatrix::zeros(client, n, cap),
            r: DeviceVec::uninit(client, n),
            v: DeviceVec::uninit(client, n),
            t: DeviceVec::uninit(client, n),
            z: DeviceVec::uninit(client, n),
            s_handle: client.empty(cap * size_of::<F>()),
        }
    }

    fn build_shadow_basis(client: &Client, n: usize, s: usize) -> DenseMatrix<F> {
        let s_eff = s.min(n.max(1));
        let mut cols = vec![0.0f64; n * s];
        for j in 0..s {
            for i in 0..n {
                let bits = splitmix64(((j as u64 + 1) << 32) ^ (i as u64 + 17));
                let u = ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                cols[i + j * n] = 2.0 * u - 1.0;
            }
            // Modified Gram–Schmidt against previous columns (for j < s_eff).
            if j < s_eff {
                for prev in 0..j {
                    let mut dot = 0.0f64;
                    for i in 0..n {
                        dot += cols[i + prev * n] * cols[i + j * n];
                    }
                    for i in 0..n {
                        cols[i + j * n] -= dot * cols[i + prev * n];
                    }
                }
                let mut nrm = 0.0f64;
                for i in 0..n {
                    nrm += cols[i + j * n] * cols[i + j * n];
                }
                nrm = nrm.sqrt();
                if nrm > 0.0 {
                    for i in 0..n {
                        cols[i + j * n] /= nrm;
                    }
                }
            }
        }
        let cols_f: Vec<F> = cols.into_iter().map(f_from_f64::<F>).collect();
        DenseMatrix::from_col_major(client, n, s, &cols_f)
            .expect("valid shadow basis matrix dimensions")
    }

    /// Returns the problem dimension `n` this workspace was allocated for.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    fn ensure_s_capacity(&mut self, client: &Client, s: usize) {
        if s <= self.max_s {
            return;
        }
        self.max_s = s;
        self.p_mat = Self::build_shadow_basis(client, self.dim, s);
        self.g_mat = DenseMatrix::zeros(client, self.dim, s);
        self.u_mat = DenseMatrix::zeros(client, self.dim, s);
        self.s_handle = client.empty(s * size_of::<F>());
    }

    /// Solves a general non-symmetric linear system `A x = b` via right-preconditioned **IDR(s)**,
    /// reusing this workspace.
    ///
    /// # Algorithm
    ///
    /// Implements the van Gijzen–Sonneveld biorthogonalized `IDR(s)` cycle (`s_eff = min(config.s, n)`):
    ///
    /// 1. Projects the current residual `f = Pᵀ r` onto the orthonormal shadow space `P`.
    /// 2. For `k = 0 .. s_eff`, solves the small `(s_eff - k) × (s_eff - k)` dense system
    ///    `M[k.., k..] c = f[k..]` on the host via partial-pivoting LU, forms
    ///    `v = r - ∑ c_i G[:, i]`, applies right preconditioning `z = M⁻¹ v`, builds
    ///    `U[:, k] = ω z + ∑ c_i U[:, i]` and `G[:, k] = A U[:, k]`, biorthogonalizes `(G[:, k], U[:, k])`
    ///    against columns `0..k` with respect to `P`, and updates `(x, r)` to drive `r` into the
    ///    next Sonneveld space `G_{j+1}`.
    /// 3. Computes a new stabilization scalar `ω = ⟨t, r⟩ / ‖t‖₂²` (with `t = A M⁻¹ r`), applying
    ///    Sleijpen–van der Vorst angle stabilization whenever `|⟨t, r⟩ / (‖t‖₂ ‖r‖₂)| < config.angle`,
    ///    and updates `x ← x + ω M⁻¹ r`, `r ← r - ω t`.
    /// 4. Counts every `op.apply` call as one iteration and checks `‖r‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
    ///
    /// # References
    ///
    /// - P. Sonneveld and M. B. van Gijzen, *"IDR(s): A Family of Simple and Fast Algorithms for
    ///   Solving Large Nonsymmetric Systems of Linear Equations"*, SIAM J. Sci. Comput.,
    ///   31(2):1035–1062, 2008.
    /// - M. B. van Gijzen and P. Sonneveld, *"Algorithm 913: An Elegant IDR(s) Variant that
    ///   Efficiently Exploits Biorthogonality Properties"*, ACM Trans. Math. Softw., 38(1):5:1–5:19,
    ///   2011.
    ///
    /// # Parameters
    ///
    /// - `client`: CubeCL compute client used to launch GPU kernels.
    /// - `op`: Square `n × n` [`LinearOperator`] representing `A`.
    /// - `precond`: Stationary right [`Preconditioner`] approximating `A⁻¹`.
    /// - `b`: Right-hand side device vector of length `n`.
    /// - `x`: Initial guess on entry; overwritten in place with the approximate solution on exit.
    /// - `config`: Shadow dimension `s`, iteration cap, tolerances, and angle stabilization
    ///   threshold ([`IdrsConfig`]).
    ///
    /// # Returns
    ///
    /// A [`SolveReport`] containing convergence status, total operator-application count, and
    /// initial/final/relative Euclidean residual norms.
    ///
    /// # Errors
    ///
    /// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
    /// - [`LibreSparseError::EmptyInput`] if `self.dim() == 0`.
    /// - [`LibreSparseError::DimensionMismatch`] if `op.nrows()`, `b.len()`, or `x.len()` does
    ///   not equal `self.dim()`.
    /// - [`LibreSparseError::NumericalBreakdown`] if the small shadow matrix `M` is singular, a
    ///   diagonal pivot `M[k, k]` vanishes, `‖A M⁻¹ r‖₂ == 0`, or `ω` is zero/non-finite.
    /// - [`LibreSparseError::DeviceError`] if a device readback fails.
    pub fn solve<A, P>(
        &mut self,
        client: &Client,
        op: &A,
        precond: &P,
        b: &DeviceVec<F>,
        x: &mut DeviceVec<F>,
        config: &IdrsConfig,
    ) -> Result<SolveReport>
    where
        A: LinearOperator<F> + ?Sized,
        P: Preconditioner<F> + ?Sized,
    {
        crate::context::require_float_support::<F>(client, "solve")?;
        config.validate()?;
        let n = self.dim;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput("IdrsSolver::solve"));
        }
        if op.nrows() != n || b.len() != n || x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "IdrsSolver::solve dims",
                expected: n,
                actual: if op.nrows() != n {
                    op.nrows()
                } else if b.len() != n {
                    b.len()
                } else {
                    x.len()
                },
            });
        }

        let s = config.s.min(n).max(1);
        self.ensure_s_capacity(client, s);

        let b_norm = dot_f64_scratch(client, b, b, &mut self.scalar_tmp, &mut self.scratch)?.sqrt();
        let tol = config.atol.max(config.rtol * b_norm);
        let (cc_n, cd_n) = launch_config_1d(n);

        // r = b - A x
        op.apply(client, x, &mut self.t)?;
        self.r.copy_from(client, b)?;
        axpy(client, F::new(-1.0), &self.t, &mut self.r)?;
        let r0_norm = dot_f64_scratch(
            client,
            &self.r,
            &self.r,
            &mut self.scalar_tmp,
            &mut self.scratch,
        )?
        .sqrt();
        if r0_norm <= tol {
            let rel = if b_norm > 0.0 {
                r0_norm / b_norm
            } else {
                r0_norm
            };
            return Ok(SolveReport {
                converged: true,
                iterations: 0,
                residual_norm: r0_norm,
                initial_residual_norm: r0_norm,
                relative_residual: rel,
            });
        }

        // Zero G and U columns 0..s.
        let zero_col = DeviceVec::<F>::zeros(client, n);
        for j in 0..s {
            unsafe {
                write_scaled_col_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    zero_col.as_array_arg(),
                    self.g_mat.as_array_arg(),
                    InputScalar::new(F::new(0.0), F::elem_type_native()),
                    (j * n) as u32,
                    n as u32,
                );
                write_scaled_col_kernel::launch_unchecked::<F>(
                    client,
                    cc_n.clone(),
                    cd_n,
                    zero_col.as_array_arg(),
                    self.u_mat.as_array_arg(),
                    InputScalar::new(F::new(0.0), F::elem_type_native()),
                    (j * n) as u32,
                    n as u32,
                );
            }
        }

        let p_sub = self.p_mat.prefix_cols_view(s);
        let mut m_mat = vec![0.0f64; s * s];
        for i in 0..s {
            m_mat[i + i * s] = 1.0;
        }
        let mut f_vec = vec![0.0f64; s];
        let mut omega = 1.0f64;
        let mut iter = 0usize;
        let mut r_norm = r0_norm;

        while r_norm > tol && iter < config.max_iters {
            // f = P^T r
            let mut f_dev = DeviceVec::<F>::from_handle(self.s_handle.clone(), s);
            gemv(
                client,
                Transpose::Trans,
                F::new(1.0),
                &p_sub,
                &self.r,
                F::new(0.0),
                &mut f_dev,
            )?;
            let f_host = f_dev.to_vec(client)?;
            for i in 0..s {
                f_vec[i] = f_to_f64(f_host[i]);
            }

            for k in 0..s {
                if iter >= config.max_iters || r_norm <= tol {
                    break;
                }

                // Solve M[k..s, k..s] c = f[k..s].
                let Some(c_sol) = solve_small_dense(&m_mat, &f_vec, s, k) else {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "IDR(s) encountered singular small shadow matrix M".into(),
                    });
                };

                // v = r - sum_{i=k}^{s-1} c[i - k] * G[:, i]
                self.v.copy_from(client, &self.r)?;
                for (offset, &ci) in c_sol.iter().enumerate() {
                    if ci != 0.0 {
                        let col = k + offset;
                        unsafe {
                            read_col_kernel::launch_unchecked::<F>(
                                client,
                                cc_n.clone(),
                                cd_n,
                                self.g_mat.as_array_arg(),
                                self.t.as_array_arg(),
                                (col * n) as u32,
                                n as u32,
                            );
                        }
                        axpy(client, f_from_f64::<F>(-ci), &self.t, &mut self.v)?;
                    }
                }

                // Right preconditioning: z = M^{-1} v.
                precond.apply(client, &self.v, &mut self.z)?;

                // U[:, k] = omega * z + sum_{i=k}^{s-1} c[i - k] * U[:, i]
                scale_copy(client, &self.z, f_from_f64::<F>(omega), &mut self.v);
                for (offset, &ci) in c_sol.iter().enumerate() {
                    if ci != 0.0 {
                        let col = k + offset;
                        unsafe {
                            read_col_kernel::launch_unchecked::<F>(
                                client,
                                cc_n.clone(),
                                cd_n,
                                self.u_mat.as_array_arg(),
                                self.t.as_array_arg(),
                                (col * n) as u32,
                                n as u32,
                            );
                        }
                        axpy(client, f_from_f64::<F>(ci), &self.t, &mut self.v)?;
                    }
                }
                // Now self.v holds new U[:, k]; compute new G[:, k] = A * U[:, k].
                op.apply(client, &self.v, &mut self.t)?;
                iter += 1;

                // Bi-orthogonalize G[:, k] and U[:, k] against previous columns 0..k.
                // First compute p_g = P^T * G[:, k] (`self.t`).
                let mut pg_dev = DeviceVec::<F>::from_handle(self.s_handle.clone(), s);
                gemv(
                    client,
                    Transpose::Trans,
                    F::new(1.0),
                    &p_sub,
                    &self.t,
                    F::new(0.0),
                    &mut pg_dev,
                )?;
                let mut pg_col: Vec<f64> =
                    pg_dev.to_vec(client)?.into_iter().map(f_to_f64).collect();

                for i in 0..k {
                    let mii = m_mat[i + i * s];
                    if mii.abs() < 1e-30 {
                        continue;
                    }
                    let alpha = pg_col[i] / mii;
                    if alpha != 0.0 {
                        // G[:, k] -= alpha * G[:, i]
                        unsafe {
                            read_col_kernel::launch_unchecked::<F>(
                                client,
                                cc_n.clone(),
                                cd_n,
                                self.g_mat.as_array_arg(),
                                self.z.as_array_arg(),
                                (i * n) as u32,
                                n as u32,
                            );
                        }
                        axpy(client, f_from_f64::<F>(-alpha), &self.z, &mut self.t)?;
                        // U[:, k] -= alpha * U[:, i]
                        unsafe {
                            read_col_kernel::launch_unchecked::<F>(
                                client,
                                cc_n.clone(),
                                cd_n,
                                self.u_mat.as_array_arg(),
                                self.z.as_array_arg(),
                                (i * n) as u32,
                                n as u32,
                            );
                        }
                        axpy(client, f_from_f64::<F>(-alpha), &self.z, &mut self.v)?;
                        for row in i..s {
                            pg_col[row] -= alpha * m_mat[row + i * s];
                        }
                    }
                }

                // Store updated U[:, k] (`self.v`), G[:, k] (`self.t`), and column k of M.
                unsafe {
                    write_scaled_col_kernel::launch_unchecked::<F>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.v.as_array_arg(),
                        self.u_mat.as_array_arg(),
                        InputScalar::new(F::new(1.0), F::elem_type_native()),
                        (k * n) as u32,
                        n as u32,
                    );
                    write_scaled_col_kernel::launch_unchecked::<F>(
                        client,
                        cc_n.clone(),
                        cd_n,
                        self.t.as_array_arg(),
                        self.g_mat.as_array_arg(),
                        InputScalar::new(F::new(1.0), F::elem_type_native()),
                        (k * n) as u32,
                        n as u32,
                    );
                }
                for row in 0..k {
                    m_mat[row + k * s] = 0.0;
                }
                for row in k..s {
                    m_mat[row + k * s] = pg_col[row];
                }

                let mkk = m_mat[k + k * s];
                if mkk.abs() < 1e-30 {
                    return Err(LibreSparseError::NumericalBreakdown {
                        iteration: iter,
                        reason: "IDR(s) encountered zero diagonal pivot M[k, k]".into(),
                    });
                }
                let beta = f_vec[k] / mkk;
                axpy(client, f_from_f64::<F>(-beta), &self.t, &mut self.r)?;
                axpy(client, f_from_f64::<F>(beta), &self.v, x)?;

                r_norm = dot_f64_scratch(
                    client,
                    &self.r,
                    &self.r,
                    &mut self.scalar_tmp,
                    &mut self.scratch,
                )?
                .sqrt();
                if r_norm <= tol {
                    break;
                }
                if k + 1 < s {
                    for row in (k + 1)..s {
                        f_vec[row] -= beta * m_mat[row + k * s];
                    }
                }
            }

            if r_norm <= tol || iter >= config.max_iters {
                break;
            }

            // Now r is in G_{j+1}: compute new omega via Sleijpen–van der Vorst stabilization.
            precond.apply(client, &self.r, &mut self.z)?;
            op.apply(client, &self.z, &mut self.t)?;
            iter += 1;

            let t_norm = dot_f64_scratch(
                client,
                &self.t,
                &self.t,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
            if t_norm == 0.0 {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: "IDR(s) encountered zero ||A M^-1 r||_2 during omega update".into(),
                });
            }
            let ts = dot_f64_scratch(
                client,
                &self.t,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?;
            let rho = ts / (t_norm * r_norm);
            omega = ts / (t_norm * t_norm);
            if rho.abs() < config.angle && rho != 0.0 {
                omega *= config.angle / rho.abs();
            }
            if omega == 0.0 || !omega.is_finite() {
                return Err(LibreSparseError::NumericalBreakdown {
                    iteration: iter,
                    reason: format!("IDR(s) breakdown: invalid omega = {omega:e}"),
                });
            }

            axpy(client, f_from_f64::<F>(-omega), &self.t, &mut self.r)?;
            axpy(client, f_from_f64::<F>(omega), &self.z, x)?;
            r_norm = dot_f64_scratch(
                client,
                &self.r,
                &self.r,
                &mut self.scalar_tmp,
                &mut self.scratch,
            )?
            .sqrt();
        }

        let rel = if b_norm > 0.0 {
            r_norm / b_norm
        } else {
            r_norm
        };
        Ok(SolveReport {
            converged: r_norm <= tol,
            iterations: iter,
            residual_norm: r_norm,
            initial_residual_norm: r0_norm,
            relative_residual: rel,
        })
    }
}

/// Solves a general non-symmetric linear system `A x = b` using right-preconditioned **IDR(s)**
/// (Induced Dimension Reduction).
///
/// Convenience one-shot wrapper around [`IdrsSolver::new`] and [`IdrsSolver::solve`]. For
/// repeated solves of the same dimension `n`, prefer reusing an [`IdrsSolver`] to avoid
/// rebuilding the orthonormal shadow basis `P` and reallocating GPU workspace on every call.
///
/// # Algorithm
///
/// Runs the van Gijzen–Sonneveld biorthogonalized right-preconditioned `IDR(s)` method with
/// shadow dimension `s = min(config.s, n)`, forcing successive residuals into shrinking
/// Sonneveld spaces `G_j` using `O(s)` storage (`3 s + 4` device vectors), small host LU solves
/// on the `s × s` shadow matrix `M`, and Sleijpen–van der Vorst angle-stabilized `ω` updates.
///
/// # References
///
/// - P. Sonneveld and M. B. van Gijzen, *"IDR(s): A Family of Simple and Fast Algorithms for
///   Solving Large Nonsymmetric Systems of Linear Equations"*, SIAM J. Sci. Comput.,
///   31(2):1035–1062, 2008.
/// - M. B. van Gijzen and P. Sonneveld, *"Algorithm 913: An Elegant IDR(s) Variant that
///   Efficiently Exploits Biorthogonality Properties"*, ACM Trans. Math. Softw., 38(1):5:1–5:19,
///   2011.
///
/// # Parameters
///
/// - `client`: CubeCL compute client used to allocate temporary workspace and launch kernels.
/// - `op`: Square `n × n` [`LinearOperator`] representing `A`.
/// - `precond`: Stationary right [`Preconditioner`] approximating `A⁻¹`.
/// - `b`: Right-hand side device vector of length `n`.
/// - `x`: Initial guess on entry; overwritten in place with the approximate solution on exit.
/// - `config`: Shadow dimension `s`, iteration cap, tolerances, and angle stabilization
///   threshold ([`IdrsConfig`]).
///
/// # Returns
///
/// A [`SolveReport`] containing convergence status, total operator-application count, and
/// initial/final/relative Euclidean residual norms.
///
/// # Errors
///
/// - [`LibreSparseError::EmptyInput`] if `op.nrows() == 0`.
/// - [`LibreSparseError::InvalidConfig`] if `config` fails validation.
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != op.nrows()` or `x.len() != op.nrows()`.
/// - [`LibreSparseError::NumericalBreakdown`] if the small shadow matrix `M` is singular, a
///   diagonal pivot `M[k, k]` vanishes, `‖A M⁻¹ r‖₂ == 0`, or `ω` is zero/non-finite.
/// - [`LibreSparseError::DeviceError`] if a device readback fails.
pub fn idrs_solve<F, A, P>(
    client: &Client,
    op: &A,
    precond: &P,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &IdrsConfig,
) -> Result<SolveReport>
where
    F: Float + CubeElement + num_traits::Float,
    A: LinearOperator<F> + ?Sized,
    P: Preconditioner<F> + ?Sized,
{
    crate::context::require_float_support::<F>(client, "idrs_solve")?;
    let n = op.nrows();
    if n == 0 {
        return Err(LibreSparseError::EmptyInput("idrs_solve"));
    }
    let mut solver = IdrsSolver::<F>::new(client, n, config.s.min(n).max(1));
    solver.solve(client, op, precond, b, x, config)
}
