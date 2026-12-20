//! Dense symmetric eigensolver (`syevd`) via GPU blocked Householder tridiagonalization
//! (`sytrd`), Cuppen Divide-and-Conquer (`stedc`) with Gu–Eisenstat secular equation solver and
//! GPU GEMM eigenvector merging, and GPU blocked compact-WY back-transformation (`ormtr`).
//!
//! Conventions match LAPACK (`dsyevd`/`ssyevd`) and cuSOLVER (`cusolverDn*syevd`):
//! - Reads only the triangle specified by `uplo` (`Uplo::Lower` or `Uplo::Upper`).
//! - Returns eigenvalues in ascending order ($\lambda_0 \le \lambda_1 \le \dots \le \lambda_{n-1}$).
//! - When [`EigJob::ValuesAndVectors`] is requested, column `j` of `eigenvectors` ($Q$) is the
//!   unit-norm eigenvector for `eigenvalues[j]` such that $A = Q \operatorname{diag}(\lambda) Q^T$
//!   and $Q^T Q = I$.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{REDUCE_BLOCK_SIZE, block_reduce_max, block_reduce_sum, plane_reduce_params};
use crate::blas2::gemv_submatrix;
use crate::blas3::gemm_submatrix;
use crate::dense::{DenseMatrix, RawBuf, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::qr::ormqr_submatrix;
use crate::types::{DeviceVec, launch_config_1d};

/// Panel width for blocked Householder tridiagonalization (`sytrd` / `latrd`).
const SYTRD_BLOCK_SIZE: usize = 32;
/// Minimum half-matrix dimension (`n1 >= threshold`) for GPU GEMM offloading inside `stedc`.
/// Subtrees below this run in parallel across CPU threads with zero PCIe round-trips.
const STEDC_GPU_GEMM_THRESHOLD: usize = 256;
/// Leaf threshold below which `stedc` switches to implicit QL (`tql2`).
const STEDC_LEAF_SIZE: usize = 32;

/// Eigenvector computation mode for [`syevd`] (matching LAPACK `JOBZ` / `CUSOLVER_EIG_MODE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EigJob {
    /// Compute eigenvalues only (`JOBZ = 'N'`).
    ValuesOnly,
    /// Compute both eigenvalues and orthonormal eigenvectors (`JOBZ = 'V'`).
    ValuesAndVectors,
}

/// Output of [`syevd`]: ascending eigenvalues and optional column-major eigenvectors.
pub struct EigenResult<R: Runtime, F: Float> {
    /// Eigenvalues in ascending order ($\lambda_0 \le \lambda_1 \le \dots \le \lambda_{n-1}$).
    pub eigenvalues: DeviceVec<R, F>,
    /// Orthonormal eigenvectors (`n x n`, column `j` corresponds to `eigenvalues[j]`) when
    /// [`EigJob::ValuesAndVectors`] is requested, or `None` for [`EigJob::ValuesOnly`].
    pub eigenvectors: Option<DenseMatrix<R, F>>,
}

/// Copy triangle `uplo` of `src` (`n x n`, leading dimension `ld_src`) into a full tightly-packed
/// symmetric `n x n` matrix `dst` (`ld_dst = n`).
#[cube(launch_unchecked)]
fn symmetrize_copy_kernel<F: Float>(
    src: &Array<F>,
    dst: &mut Array<F>,
    n_u32: u32,
    ld_src_u32: u32,
    #[comptime] is_lower: bool,
) {
    let n = n_u32 as usize;
    let ld_src = ld_src_u32 as usize;
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        let val = if comptime!(is_lower) {
            if r >= c {
                src[r + c * ld_src]
            } else {
                src[c + r * ld_src]
            }
        } else if r <= c {
            src[r + c * ld_src]
        } else {
            src[c + r * ld_src]
        };
        dst[r + c * n] = val;
        idx += stride;
    }
}

/// Initial column Householder reflector for column `c = 0` of a `latrd` panel (`j = j0`).
/// Writes `v_0` into both `vw_panel[:, 0]` and `wv_panel[:, nb]` so the trailing rank-2k update
/// runs as a single `K = 2 * nb` `gemm_submatrix` (`A_trail -= [V, W] * [W, V]^T`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn latrd_col0_householder_kernel<F: Float>(
    a: &mut Array<F>,
    vw_panel: &mut Array<F>,
    wv_panel: &mut Array<F>,
    d_out: &mut Array<F>,
    e_out: &mut Array<F>,
    tau_out: &mut Array<F>,
    n_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let n = n_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let pm = n - j0;

    let mut s_scalar = SharedMemory::<F>::new(4usize);

    if tid == 0 {
        d_out[j0] = a[j0 + j0 * n];
    }

    if j0 + 1 < n {
        let col_base = j0 * n;
        let mut local_max = F::new(0.0);
        let mut r = 1 + tid;
        while r < pm {
            let v = F::abs(a[(j0 + r) + col_base]);
            if v > local_max {
                local_max = v;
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
        if max_val == F::new(0.0) {
            if tid == 0 {
                e_out[j0] = F::new(0.0);
                tau_out[j0] = F::new(0.0);
            }
            let mut rr = tid;
            while rr < pm {
                let val = if rr == 1 { F::new(1.0) } else { F::new(0.0) };
                vw_panel[rr] = val;
                wv_panel[wv_v_base + rr] = val;
                rr += block_size;
            }
        } else {
            let inv_max = F::new(1.0) / max_val;
            let mut local_sq = F::new(0.0);
            let mut r2 = 2 + tid;
            while r2 < pm {
                let s = a[(j0 + r2) + col_base] * inv_max;
                local_sq += s * s;
                r2 += block_size;
            }
            let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

            if tid == 0 {
                let alpha = a[(j0 + 1) + col_base];
                if tail_sq == F::new(0.0) {
                    e_out[j0] = alpha;
                    tau_out[j0] = F::new(0.0);
                    s_scalar[1] = F::new(0.0);
                } else {
                    let alpha_s = alpha * inv_max;
                    let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                    let beta = if alpha >= F::new(0.0) { -norm } else { norm };
                    let tau = (beta - alpha) / beta;
                    let inv_denom = F::new(1.0) / (alpha - beta);
                    e_out[j0] = beta;
                    tau_out[j0] = tau;
                    s_scalar[1] = inv_denom;
                }
            }
            sync_cube();
            let inv_denom = s_scalar[1];

            let mut rr = tid;
            while rr < pm {
                let mut val = F::new(0.0);
                if rr == 1 {
                    val = F::new(1.0);
                } else if rr > 1 && inv_denom != F::new(0.0) {
                    let vi = a[(j0 + rr) + col_base] * inv_denom;
                    a[(j0 + rr) + col_base] = vi;
                    val = vi;
                }
                vw_panel[rr] = val;
                wv_panel[wv_v_base + rr] = val;
                rr += block_size;
            }
        }
    }
}

#[cube]
fn warp_reduce_sum<F: Float>(
    val: F,
    lane: usize,
    warp: usize,
    sred: &mut SharedMemory<F>,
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

/// Fused `latrd` step:
/// 1. Finalize `w_c = p - 0.5 * tau_c * (p^T v_c) * v_c` in both `wv_panel[:, c]` and
///    `vw_panel[:, nb + c]`.
/// 2. If `do_next` (`c + 1 < nb`), immediately update column `j_next = j0 + c + 1` of `A`, record
///    `d_out[j_next]`, and compute Householder reflector `v_{c+1}` into both `vw_panel[:, c + 1]`
///    and `wv_panel[:, nb + c + 1]` inside the same CTA.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::manual_div_ceil, clippy::collapsible_if)]
fn latrd_finish_w_and_next_col_kernel<F: Float>(
    a: &mut Array<F>,
    vw_panel: &mut Array<F>,
    wv_panel: &mut Array<F>,
    d_out: &mut Array<F>,
    e_out: &mut Array<F>,
    tau_out: &mut Array<F>,
    n_u32: u32,
    j0_u32: u32,
    nb_u32: u32,
    c_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
    #[comptime] sred_len: usize,
    #[comptime] do_next: bool,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let n = n_u32 as usize;
    let j0 = j0_u32 as usize;
    let nb = nb_u32 as usize;
    let c = c_u32 as usize;
    let pm = n - j0;
    let j = j0 + c;
    let tau_c = tau_out[j];

    let mut s_u1 = SharedMemory::<F>::new(SYTRD_BLOCK_SIZE);
    let mut s_u2 = SharedMemory::<F>::new(SYTRD_BLOCK_SIZE);
    let mut s_scalar = SharedMemory::<F>::new(4usize);
    let mut sred = SharedMemory::<F>::new(sred_len);

    // Panel layout:
    // vw_panel: cols 0..nb = V, cols nb..2*nb = W
    // wv_panel: cols 0..nb = W, cols nb..2*nb = V
    let v_col_base = c * pm;
    let w_col_base = c * pm;
    let vw_w_base = (nb + c) * pm;

    // Zero top entries 0..=c of column c of W in both panels.
    if tid <= c {
        wv_panel[w_col_base + tid] = F::new(0.0);
        vw_panel[vw_w_base + tid] = F::new(0.0);
    }

    if tau_c == F::new(0.0) {
        let mut r = c + 1 + tid;
        while r < pm {
            wv_panel[w_col_base + r] = F::new(0.0);
            vw_panel[vw_w_base + r] = F::new(0.0);
            r += block_size;
        }
    } else {
        // 1. Compute u1[k] = W[c+1..pm, k]^T * v_c and u2[k] = V[c+1..pm, k]^T * v_c for k < c.
        if c > 0 {
            let iters = (c + 7) / 8;
            let mut step = 0usize;
            while step < iters {
                let k = warp + step * 8;
                let mut acc1 = F::new(0.0);
                let mut acc2 = F::new(0.0);
                if k < c {
                    let k_base = k * pm;
                    let mut r = c + 1 + lane;
                    while r < pm {
                        let vc = vw_panel[v_col_base + r];
                        acc1 += wv_panel[k_base + r] * vc;
                        acc2 += vw_panel[k_base + r] * vc;
                        r += 32;
                    }
                }
                let d1 = warp_reduce_sum::<F>(acc1, lane, warp, &mut sred, use_plane);
                let d2 = warp_reduce_sum::<F>(acc2, lane, warp, &mut sred, use_plane);
                if k < c && lane == 0 {
                    s_u1[k] = d1;
                    s_u2[k] = d2;
                }
                step += 1;
            }
        }
        sync_cube();

        // 2. Subtract V*u1 + W*u2, scale by tau_c, and accumulate dot(p, v_c).
        let mut local_pv = F::new(0.0);
        let mut r = c + 1 + tid;
        while r < pm {
            let mut y = wv_panel[w_col_base + r];
            let mut k = 0usize;
            while k < c {
                let k_base = k * pm;
                y -= vw_panel[k_base + r] * s_u1[k] + wv_panel[k_base + r] * s_u2[k];
                k += 1;
            }
            let p = tau_c * y;
            wv_panel[w_col_base + r] = p;
            local_pv += p * vw_panel[v_col_base + r];
            r += block_size;
        }

        let pv = block_reduce_sum::<F>(local_pv, block_size, use_plane, num_warps);
        if tid == 0 {
            s_scalar[0] = F::new(-0.5) * tau_c * pv;
        }
        sync_cube();
        let alpha_w = s_scalar[0];

        // 3. Finalize w_c = p + alpha_w * v_c into both wv_panel[:, c] and vw_panel[:, nb + c].
        let mut r2 = c + 1 + tid;
        while r2 < pm {
            let w_val = wv_panel[w_col_base + r2] + alpha_w * vw_panel[v_col_base + r2];
            wv_panel[w_col_base + r2] = w_val;
            vw_panel[vw_w_base + r2] = w_val;
            r2 += block_size;
        }
    }

    // Phase 2: fused update + Householder reflector for next panel column `cn = c + 1`.
    if comptime!(do_next) {
        sync_cube();
        let cn = c + 1;
        let jn = j0 + cn;

        // Reuse s_u1 / s_u2 to cache row `cn` of V[:, 0..cn] and W[:, 0..cn].
        if tid < cn {
            s_u1[tid] = vw_panel[cn + tid * pm];
            s_u2[tid] = wv_panel[cn + tid * pm];
        }
        sync_cube();

        // Apply accumulated rank-2*cn update to column `jn` in rows `jn..n`.
        let col_base = jn * n;
        let mut r = cn + tid;
        while r < pm {
            let mut val = a[(j0 + r) + col_base];
            let mut k = 0usize;
            while k < cn {
                let k_base = k * pm;
                val -= vw_panel[k_base + r] * s_u2[k] + wv_panel[k_base + r] * s_u1[k];
                k += 1;
            }
            a[(j0 + r) + col_base] = val;
            r += block_size;
        }
        sync_cube();

        if tid == 0 {
            d_out[jn] = a[jn + col_base];
        }

        if jn + 1 < n {
            let mut local_max = F::new(0.0);
            let mut r_m = cn + 1 + tid;
            while r_m < pm {
                let v = F::abs(a[(j0 + r_m) + col_base]);
                if v > local_max {
                    local_max = v;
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

            if max_val == F::new(0.0) {
                if tid == 0 {
                    e_out[jn] = F::new(0.0);
                    tau_out[jn] = F::new(0.0);
                }
                let mut rr = tid;
                while rr < pm {
                    let val = if rr == cn + 1 {
                        F::new(1.0)
                    } else {
                        F::new(0.0)
                    };
                    vw_panel[vn_col_base + rr] = val;
                    wv_panel[wv_vn_base + rr] = val;
                    rr += block_size;
                }
            } else {
                let inv_max = F::new(1.0) / max_val;
                let mut local_sq = F::new(0.0);
                let mut r2 = cn + 2 + tid;
                while r2 < pm {
                    let s = a[(j0 + r2) + col_base] * inv_max;
                    local_sq += s * s;
                    r2 += block_size;
                }
                let tail_sq = block_reduce_sum::<F>(local_sq, block_size, use_plane, num_warps);

                if tid == 0 {
                    let alpha = a[(jn + 1) + col_base];
                    if tail_sq == F::new(0.0) {
                        e_out[jn] = alpha;
                        tau_out[jn] = F::new(0.0);
                        s_scalar[1] = F::new(0.0);
                    } else {
                        let alpha_s = alpha * inv_max;
                        let norm = max_val * F::sqrt(alpha_s * alpha_s + tail_sq);
                        let beta = if alpha >= F::new(0.0) { -norm } else { norm };
                        let tau = (beta - alpha) / beta;
                        let inv_denom = F::new(1.0) / (alpha - beta);
                        e_out[jn] = beta;
                        tau_out[jn] = tau;
                        s_scalar[1] = inv_denom;
                    }
                }
                sync_cube();
                let inv_denom = s_scalar[1];

                let mut rr = tid;
                while rr < pm {
                    let mut val = F::new(0.0);
                    if rr == cn + 1 {
                        val = F::new(1.0);
                    } else if rr > cn + 1 && inv_denom != F::new(0.0) {
                        let vi = a[(j0 + rr) + col_base] * inv_denom;
                        a[(j0 + rr) + col_base] = vi;
                        val = vi;
                    }
                    vw_panel[vn_col_base + rr] = val;
                    wv_panel[wv_vn_base + rr] = val;
                    rr += block_size;
                }
            }
        }
    }
}

/// GPU blocked Householder symmetric tridiagonalization (`sytrd`).
///
/// Symmetrizes `a` (reading `uplo`) into a working `n x n` matrix `work`, reduces `work` to
/// tridiagonal `(d, e)`, and leaves the Householder reflectors `v_j` in `work[j+2..n, j]` with
/// scalars `tau[0..n-1]`.
#[allow(clippy::type_complexity)]
fn sytrd_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    a: &DenseMatrix<R, F>,
) -> Result<(
    DenseMatrix<R, F>,
    DeviceVec<R, F>,
    DeviceVec<R, F>,
    DeviceVec<R, F>,
)> {
    let n = a.nrows();
    let work = DenseMatrix::<R, F>::uninit(client, n, n);
    let d_dev = DeviceVec::<R, F>::uninit(client, n);
    let e_dev = DeviceVec::<R, F>::uninit(client, n.saturating_sub(1).max(1));
    let tau_dev = DeviceVec::<R, F>::uninit(client, n.saturating_sub(1).max(1));

    if n == 0 {
        return Ok((work, d_dev, e_dev, tau_dev));
    }

    // 1. Copy and symmetrize into tightly-packed `work` (ld = n).
    let (grid, dim) = launch_config_1d(n * n);
    unsafe {
        symmetrize_copy_kernel::launch_unchecked::<F, R>(
            client,
            grid,
            dim,
            a.as_array_arg(),
            work.as_array_arg(),
            n as u32,
            a.ld() as u32,
            uplo == Uplo::Lower,
        );
    }

    if n == 1 {
        let a_host = work.to_col_major_vec(client)?;
        let d_out = DeviceVec::from_slice(client, &a_host[..1]);
        return Ok((work, d_out, e_dev, tau_dev));
    }

    let (use_plane, num_warps) = plane_reduce_params(client);
    let sred_len = if use_plane { 1usize } else { 256usize };

    // Double-width panel buffers for fused K = 2*nb trailing GEMM:
    // vw_panel = [V, W], wv_panel = [W, V].
    let vw_panel = DeviceVec::<R, F>::uninit(client, n * 2 * SYTRD_BLOCK_SIZE);
    let wv_panel = DeviceVec::<R, F>::uninit(client, n * 2 * SYTRD_BLOCK_SIZE);

    let a_buf = work.raw_buf();
    let vw_buf = RawBuf::new(vw_panel.handle(), vw_panel.len());
    let wv_buf = RawBuf::new(wv_panel.handle(), wv_panel.len());
    let d_buf = RawBuf::new(d_dev.handle(), d_dev.len());
    let e_buf = RawBuf::new(e_dev.handle(), e_dev.len());
    let tau_buf = RawBuf::new(tau_dev.handle(), tau_dev.len());

    let one = F::new(1.0);
    let zero = F::new(0.0);
    let neg_one = F::new(-1.0);

    let mut j0 = 0usize;
    while j0 < n {
        let pm = n - j0;
        let nb = SYTRD_BLOCK_SIZE.min(pm);

        // Initial column c = 0 Householder reflector.
        unsafe {
            latrd_col0_householder_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                a_buf.as_arg(),
                vw_buf.as_arg(),
                wv_buf.as_arg(),
                d_buf.as_arg(),
                e_buf.as_arg(),
                tau_buf.as_arg(),
                n as u32,
                j0 as u32,
                nb as u32,
                REDUCE_BLOCK_SIZE as usize,
                use_plane,
                num_warps,
            );
        }

        for c in 0..nb {
            let j = j0 + c;
            let m_rem = n - (j + 1);
            if m_rem > 0 {
                // Step 2: y = A_orig[j+1..n, j+1..n]^T * v_c (= A * v_c since A is symmetric!).
                // Transpose::Trans hits the coalesced warp-per-column GEMV kernel.
                gemv_submatrix(
                    client,
                    Transpose::Trans,
                    m_rem,
                    m_rem,
                    one,
                    a_buf,
                    (j + 1) + (j + 1) * n,
                    n,
                    vw_buf,
                    (c + 1) + c * pm,
                    zero,
                    wv_buf,
                    (c + 1) + c * pm,
                );

                // Step 3 (fused): finish w_c + update & Householder next column (c + 1 < nb).
                let do_next = c + 1 < nb;
                unsafe {
                    latrd_finish_w_and_next_col_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(REDUCE_BLOCK_SIZE),
                        a_buf.as_arg(),
                        vw_buf.as_arg(),
                        wv_buf.as_arg(),
                        d_buf.as_arg(),
                        e_buf.as_arg(),
                        tau_buf.as_arg(),
                        n as u32,
                        j0 as u32,
                        nb as u32,
                        c as u32,
                        REDUCE_BLOCK_SIZE as usize,
                        use_plane,
                        num_warps,
                        sred_len,
                        do_next,
                    );
                }
            }
        }

        // Single fused trailing rank-2k update (K = 2 * nb):
        // A_trail -= [V_trail, W_trail] * [W_trail, V_trail]^T.
        let trail = n - (j0 + nb);
        if trail > 0 {
            let trail_off = (j0 + nb) + (j0 + nb) * n;
            gemm_submatrix(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                trail,
                trail,
                2 * nb,
                neg_one,
                vw_buf,
                nb,
                pm,
                wv_buf,
                nb,
                pm,
                one,
                a_buf,
                trail_off,
                n,
            );
        }

        j0 += nb;
    }

    Ok((work, d_dev, e_dev, tau_dev))
}

// ================================================================================================
// Tridiagonal eigensolver: Implicit QL (`tql1`/`tql2`) + Cuppen Divide-and-Conquer (`stedc`)
// ================================================================================================

/// Implicit QL algorithm with Wilkinson shifts for a symmetric tridiagonal matrix `(d, e)` in `f64`.
///
/// Sorts eigenvalues in ascending order. If `compute_vecs` is `true`, returns column-major
/// eigenvectors `Q` (`n x n`).
pub(crate) fn tridiag_ql(d_in: &[f64], e_in: &[f64], compute_vecs: bool) -> (Vec<f64>, Vec<f64>) {
    let n = d_in.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut d = d_in.to_vec();
    let mut e = vec![0.0f64; n];
    if n > 1 {
        e[..n - 1].copy_from_slice(&e_in[..n - 1]);
    }
    let mut z = if compute_vecs {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i + i * n] = 1.0;
        }
        eye
    } else {
        Vec::new()
    };

    if n == 1 {
        return (d, z);
    }

    let eps = f64::EPSILON;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            // Find smallest m >= l such that e[m] is negligible.
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= eps * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                // Force split if stagnant (should never occur in IEEE 754 f64).
                e[l] = 0.0;
                break;
            }

            // Wilkinson shift from leading 2x2 submatrix.
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));

            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut underflow_break = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow_break = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                let t = (d[i] - g) * s + 2.0 * c * b;
                p = s * t;
                d[i + 1] = g + p;
                g = c * t - b;

                if compute_vecs {
                    let col_i = i * n;
                    let col_ip1 = (i + 1) * n;
                    for k in 0..n {
                        let z_ki = z[col_i + k];
                        let z_kip1 = z[col_ip1 + k];
                        z[col_ip1 + k] = s * z_ki + c * z_kip1;
                        z[col_i + k] = c * z_ki - s * z_kip1;
                    }
                }
            }

            if !underflow_break {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    // Sort eigenvalues ascending (and permute eigenvector columns if computed).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));

    let d_sorted: Vec<f64> = order.iter().map(|&idx| d[idx]).collect();
    if compute_vecs {
        let mut z_sorted = vec![0.0f64; n * n];
        for (new_col, &old_col) in order.iter().enumerate() {
            let src = old_col * n;
            let dst = new_col * n;
            z_sorted[dst..dst + n].copy_from_slice(&z[src..src + n]);
        }
        (d_sorted, z_sorted)
    } else {
        (d_sorted, Vec::new())
    }
}

/// Solve the `i`-th root of the secular equation
/// `f(lambda) = 1 + sigma * sum_j (z_j^2 / (d_j - lambda)) = 0`
/// where `d[0] < d[1] < ... < d[k-1]`, `z[j] > 0`, `sum(z^2) = 1`, `sigma > 0`.
///
/// Returns `(origin_idx, tau)` where `lambda = d[origin_idx] + tau`, preserving full 53-bit
/// relative precision for `d[j] - lambda = (d[j] - d[origin_idx]) - tau`.
fn solve_secular_root(d: &[f64], z2: &[f64], sigma: f64, i: usize) -> (usize, f64) {
    let k = d.len();
    let eps = f64::EPSILON;

    if i + 1 < k {
        // Interior root in (d[i], d[i+1]).
        let mid = 0.5 * (d[i] + d[i + 1]);
        let mut f_mid = 1.0f64;
        for j in 0..k {
            f_mid += sigma * z2[j] / (d[j] - mid);
        }

        let (origin, mut lo, mut hi) = if f_mid >= 0.0 {
            // Root in (d[i], mid], shift to d[i].
            (i, 0.0f64, 0.5 * (d[i + 1] - d[i]))
        } else {
            // Root in (mid, d[i+1]), shift to d[i+1].
            (i + 1, -0.5 * (d[i + 1] - d[i]), 0.0f64)
        };
        let d_orig = d[origin];
        let delta_i = d[i] - d_orig;
        let delta_ip1 = d[i + 1] - d_orig;

        // Initial guess from 2-pole quadratic approximation at midpoint or safeguarded midpoint.
        let mut tau = 0.5 * (lo + hi);
        if origin == i {
            // Better initial guess near d[i] using 2-pole model.
            let c = f_mid - sigma * (z2[i] / (d[i] - mid) + z2[i + 1] / (d[i + 1] - mid));
            let gap = d[i + 1] - d[i];
            let a = c;
            let b = -(c * gap + sigma * (z2[i] + z2[i + 1]));
            let cc = sigma * z2[i] * gap;
            let disc = (b * b - 4.0 * a * cc).max(0.0).sqrt();
            let guess = if b <= 0.0 {
                (2.0 * cc) / (-b + disc)
            } else if a != 0.0 {
                (-b - disc) / (2.0 * a)
            } else {
                tau
            };
            if guess > lo && guess < hi {
                tau = guess;
            }
        } else {
            let c = f_mid - sigma * (z2[i] / (d[i] - mid) + z2[i + 1] / (d[i + 1] - mid));
            let gap = d[i + 1] - d[i];
            // Shift relative to d[i+1]: u = lambda - d[i+1] in (-gap/2, 0).
            // c + sigma*z2[i]/(-gap - u) + sigma*z2[i+1]/(-u) = 0
            // => c*u*(gap + u) - sigma*z2[i]*u - sigma*z2[i+1]*(gap + u) = 0
            // => c*u^2 + (c*gap - sigma*(z2[i] + z2[i+1]))*u - sigma*z2[i+1]*gap = 0
            let a = c;
            let b = c * gap - sigma * (z2[i] + z2[i + 1]);
            let cc = -sigma * z2[i + 1] * gap;
            let disc = (b * b - 4.0 * a * cc).max(0.0).sqrt();
            let guess = if b >= 0.0 {
                (2.0 * cc) / (b + disc)
            } else if a != 0.0 {
                (-b + disc) / (2.0 * a)
            } else {
                tau
            };
            if guess > lo && guess < hi {
                tau = guess;
            }
        }

        for _ in 0..80 {
            let mut psi = 0.0f64;
            let mut dpsi = 0.0f64;
            for j in 0..=i {
                let inv = 1.0 / ((d[j] - d_orig) - tau);
                let t = z2[j] * inv;
                psi += t;
                dpsi += t * inv;
            }
            psi *= sigma;
            dpsi *= sigma;

            let mut phi = 0.0f64;
            let mut dphi = 0.0f64;
            for j in (i + 1)..k {
                let inv = 1.0 / ((d[j] - d_orig) - tau);
                let t = z2[j] * inv;
                phi += t;
                dphi += t * inv;
            }
            phi *= sigma;
            dphi *= sigma;

            let f = 1.0 + psi + phi;
            let err_bound = 8.0 * eps * (1.0 + psi.abs() + phi.abs());
            if f.abs() <= err_bound || (hi - lo) <= 2.0 * eps * (tau.abs() + 1e-300) {
                return (origin, tau);
            }

            if f < 0.0 {
                lo = tau;
            } else {
                hi = tau;
            }

            // 2-pole rational interpolation (Bunch-Nielsen-Sorensen / Li).
            let d0 = delta_i - tau; // < 0
            let d1 = delta_ip1 - tau; // > 0
            let a_rat = d0 * d0 * dpsi;
            let b_rat = d1 * d1 * dphi;
            let c_rat = f - d0 * dpsi - d1 * dphi;

            let qb = c_rat * (d0 + d1) + a_rat + b_rat; // quadratic: c_rat * eta^2 - qb * eta + qc = 0
            let qc = d0 * d1 * f;
            let disc = (qb * qb - 4.0 * c_rat * qc).max(0.0).sqrt();
            let eta = if c_rat == 0.0 {
                if qb != 0.0 { qc / qb } else { -f / (dpsi + dphi) }
            } else if qb >= 0.0 {
                (2.0 * qc) / (qb + disc)
            } else {
                (qb - disc) / (2.0 * c_rat)
            };

            let next = tau + eta;
            if next > lo && next < hi && next.is_finite() {
                tau = next;
            } else {
                // Safeguard with Newton or bisection.
                let newton = tau - f / (dpsi + dphi);
                if newton > lo && newton < hi && newton.is_finite() {
                    tau = newton;
                } else {
                    tau = 0.5 * (lo + hi);
                }
            }
        }
        (origin, 0.5 * (lo + hi))
    } else {
        // Last root i = k - 1 in (d[k-1], d[k-1] + sigma].
        let origin = k - 1;
        let d_orig = d[origin];
        let mut lo = (sigma * z2[origin]).max(0.0);
        let mut hi = sigma;
        // Ensure lo is strictly valid if z2[origin] == 1.0 (k == 1).
        if k == 1 {
            return (origin, sigma);
        }

        // Initial guess from 2-pole model using d[k-2] and d[k-1] if k >= 2.
        let mut tau = 0.5 * (lo + hi);
        let gap = d[k - 1] - d[k - 2];
        // 1 - sigma*z2[k-1]/u - sigma*(1-z2[k-1])/(u + gap) = 0
        let sum_rest = (1.0 - z2[k - 1]).max(0.0);
        let b = gap - sigma;
        let cc = -sigma * z2[k - 1] * gap;
        let disc = (b * b - 4.0 * cc).max(0.0).sqrt();
        let guess = if b >= 0.0 {
            (-2.0 * cc) / (b + disc)
        } else {
            (-b + disc) * 0.5
        };
        if guess > lo && guess < hi && sum_rest >= 0.0 {
            tau = guess;
        }

        for _ in 0..80 {
            let mut psi = 0.0f64;
            let mut dpsi = 0.0f64;
            for j in 0..k {
                let inv = 1.0 / ((d[j] - d_orig) - tau);
                let t = z2[j] * inv;
                psi += t;
                dpsi += t * inv;
            }
            psi *= sigma;
            dpsi *= sigma;

            let f = 1.0 + psi;
            let err_bound = 8.0 * eps * (1.0 + psi.abs());
            if f.abs() <= err_bound || (hi - lo) <= 2.0 * eps * (tau.abs() + 1e-300) {
                return (origin, tau);
            }

            if f < 0.0 {
                lo = tau;
            } else {
                hi = tau;
            }

            // 1-pole rational model: c_rat + a_rat / (-tau - eta) = 0.
            let d0 = -tau;
            let c_rat = f - d0 * dpsi;
            let next = if c_rat > 0.0 {
                tau + (d0 * f) / c_rat
            } else {
                tau - f / dpsi
            };
            if next > lo && next < hi && next.is_finite() {
                tau = next;
            } else {
                let newton = tau - f / dpsi;
                if newton > lo && newton < hi && newton.is_finite() {
                    tau = newton;
                } else {
                    tau = 0.5 * (lo + hi);
                }
            }
        }
        (origin, 0.5 * (lo + hi))
    }
}

// ================================================================================================
// Persistent worker pool for zero-spawn-overhead parallel `stedc`
// ================================================================================================

struct SendCtx(*const ());
// SAFETY: only accessed by pool workers while the calling thread is blocked waiting for all
// workers to complete the current generation before returning and dropping referenced stack data.
unsafe impl Send for SendCtx {}
unsafe impl Sync for SendCtx {}

struct PoolState {
    generation: u64,
    active_bg: usize,
    finished_bg: usize,
    trampoline: fn(*const (), usize),
    ctx: SendCtx,
    n_tasks: usize,
}

struct PoolShared {
    state: std::sync::Mutex<PoolState>,
    work_cvar: std::sync::Condvar,
    done_cvar: std::sync::Condvar,
    next_task: std::sync::atomic::AtomicUsize,
}

struct StedcPool {
    busy: std::sync::Mutex<()>,
    shared: std::sync::Arc<PoolShared>,
    n_workers: usize,
}

fn noop_trampoline(_: *const (), _: usize) {}

impl StedcPool {
    fn new() -> Self {
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8);
        let shared = std::sync::Arc::new(PoolShared {
            state: std::sync::Mutex::new(PoolState {
                generation: 0,
                active_bg: 0,
                finished_bg: 0,
                trampoline: noop_trampoline,
                ctx: SendCtx(core::ptr::null()),
                n_tasks: 0,
            }),
            work_cvar: std::sync::Condvar::new(),
            done_cvar: std::sync::Condvar::new(),
            next_task: std::sync::atomic::AtomicUsize::new(0),
        });

        let bg = n_workers.saturating_sub(1);
        for tid in 0..bg {
            let shared_bg = std::sync::Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("libresparse-stedc-{tid}"))
                .spawn(move || {
                    use std::sync::atomic::Ordering;
                    let mut my_gen = 0u64;
                    loop {
                        let (trampoline, ctx, n_tasks) = {
                            let mut st = shared_bg.state.lock().unwrap();
                            while st.generation == my_gen {
                                st = shared_bg.work_cvar.wait(st).unwrap();
                            }
                            my_gen = st.generation;
                            if tid >= st.active_bg {
                                continue;
                            }
                            (st.trampoline, st.ctx.0, st.n_tasks)
                        };

                        struct BgFinishGuard<'a>(&'a PoolShared);
                        impl Drop for BgFinishGuard<'_> {
                            fn drop(&mut self) {
                                let mut st = self.0.state.lock().unwrap();
                                st.finished_bg += 1;
                                if st.finished_bg == st.active_bg {
                                    self.0.done_cvar.notify_one();
                                }
                            }
                        }
                        let _finish = BgFinishGuard(&shared_bg);

                        loop {
                            let idx = shared_bg.next_task.fetch_add(1, Ordering::Relaxed);
                            if idx >= n_tasks {
                                break;
                            }
                            trampoline(ctx, idx);
                        }
                    }
                });
        }

        Self {
            busy: std::sync::Mutex::new(()),
            shared,
            n_workers,
        }
    }

    fn parallel_for<FnTask: Fn(usize) + Sync>(&self, n_tasks: usize, f: FnTask) {
        use std::sync::atomic::Ordering;

        if n_tasks == 0 {
            return;
        }
        if n_tasks == 1 || self.n_workers <= 1 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }
        let Ok(_busy_guard) = self.busy.try_lock() else {
            // Concurrent caller (e.g. parallel test runner): execute serially without deadlocking.
            for i in 0..n_tasks {
                f(i);
            }
            return;
        };

        let active_bg = (n_tasks - 1).min(self.n_workers - 1);

        fn trampoline<FnTask: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            // SAFETY: `ctx` points to `f` on the calling thread's stack, which remains live until
            // all `active_bg` background workers finish and signal `done_cvar`.
            let f = unsafe { &*(ctx as *const FnTask) };
            f(idx);
        }

        self.shared.next_task.store(0, Ordering::Release);
        {
            let mut st = self.shared.state.lock().unwrap();
            st.active_bg = active_bg;
            st.finished_bg = 0;
            st.trampoline = trampoline::<FnTask>;
            st.ctx = SendCtx(&f as *const FnTask as *const ());
            st.n_tasks = n_tasks;
            st.generation = st.generation.wrapping_add(1);
        }
        self.shared.work_cvar.notify_all();

        struct MainWaitGuard<'a> {
            shared: &'a PoolShared,
            active_bg: usize,
        }
        impl Drop for MainWaitGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.shared.state.lock().unwrap();
                while st.finished_bg < self.active_bg {
                    st = self.shared.done_cvar.wait(st).unwrap();
                }
                st.ctx = SendCtx(core::ptr::null());
            }
        }
        let _wait = MainWaitGuard {
            shared: &self.shared,
            active_bg,
        };

        loop {
            let idx = self.shared.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }
    }

    fn parallel_chunks_mut<T: Send, FnChunk: Fn(usize, &mut [T]) + Sync>(
        &self,
        slice: &mut [T],
        chunk_size: usize,
        f: FnChunk,
    ) {
        if slice.is_empty() {
            return;
        }
        let chunk_size = chunk_size.max(1);
        let n_chunks = slice.len().div_ceil(chunk_size);
        if n_chunks == 1 || self.n_workers <= 1 {
            f(0, slice);
            return;
        }
        let base_ptr = slice.as_mut_ptr() as usize;
        let total_len = slice.len();
        self.parallel_for(n_chunks, |ci| {
            let start = ci * chunk_size;
            let len = (total_len - start).min(chunk_size);
            // SAFETY: distinct `ci` values address strictly disjoint ranges of `slice`, and
            // `parallel_for` joins all workers before `slice` is accessed again.
            let sub =
                unsafe { core::slice::from_raw_parts_mut((base_ptr as *mut T).add(start), len) };
            f(start, sub);
        });
    }
}

fn stedc_pool() -> &'static StedcPool {
    static POOL: std::sync::OnceLock<StedcPool> = std::sync::OnceLock::new();
    POOL.get_or_init(StedcPool::new)
}

fn f64_slice_to_f32(src: &[f64], pool: Option<&StedcPool>) -> Vec<f32> {
    let len = src.len();
    let Some(pool) = pool.filter(|p| p.n_workers > 1 && len >= 65_536) else {
        return src.iter().map(|&v| v as f32).collect();
    };
    let mut out = vec![0.0f32; len];
    let chunk = len.div_ceil(pool.n_workers);
    pool.parallel_chunks_mut(&mut out, chunk, |start, dst| {
        let s = &src[start..start + dst.len()];
        for (d, &v) in dst.iter_mut().zip(s.iter()) {
            *d = v as f32;
        }
    });
    out
}

fn f32_slice_to_f64(src: &[f32], pool: Option<&StedcPool>) -> Vec<f64> {
    let len = src.len();
    let Some(pool) = pool.filter(|p| p.n_workers > 1 && len >= 65_536) else {
        return src.iter().map(|&v| v as f64).collect();
    };
    let mut out = vec![0.0f64; len];
    let chunk = len.div_ceil(pool.n_workers);
    pool.parallel_chunks_mut(&mut out, chunk, |start, dst| {
        let s = &src[start..start + dst.len()];
        for (d, &v) in dst.iter_mut().zip(s.iter()) {
            *d = v as f64;
        }
    });
    out
}

/// Upload an `f64` host slice as a device buffer of element type `F`.
/// Zero-copy when `F` is `f64`; pool-parallel cast when `F` is `f32`.
fn upload_f64_as_handle<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    src: &[f64],
    pool: Option<&StedcPool>,
) -> Handle {
    if src.is_empty() {
        return client.empty(core::mem::size_of::<F>());
    }
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>() {
        return client.create_from_slice(f64::as_bytes(src));
    }
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
        let tmp = f64_slice_to_f32(src, pool);
        return client.create_from_slice(f32::as_bytes(&tmp));
    }
    let tmp: Vec<F> = src
        .iter()
        .map(|&v| num_traits::NumCast::from(v).unwrap())
        .collect();
    client.create_from_slice(F::as_bytes(&tmp))
}

/// Download a device buffer of element type `F` into a `Vec<f64>`.
/// Zero-conversion copy when `F` is `f64`; pool-parallel widen when `F` is `f32`.
fn download_handle_as_f64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    handle: Handle,
    pool: Option<&StedcPool>,
) -> Vec<f64> {
    let bytes = client.read_one(handle).unwrap();
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>() {
        return f64::from_bytes(&bytes).to_vec();
    }
    if core::any::TypeId::of::<F>() == core::any::TypeId::of::<f32>() {
        return f32_slice_to_f64(f32::from_bytes(&bytes), pool);
    }
    F::from_bytes(&bytes)
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
        .collect()
}

/// Column-major 4-column register-blocked, L1-tiled CPU matmul into `c_out` (`m x col_count`)
/// for columns `col_start .. col_start + col_count` of `b` (`k x n_b`). `c_out` must be zeroed.
fn matmul_cpu_block(
    m: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    col_start: usize,
    col_count: usize,
    c_out: &mut [f64],
) {
    if m == 0 || k == 0 || col_count == 0 {
        return;
    }
    const MB: usize = 64;
    const KB: usize = 64;

    let mut lj = 0usize;
    while lj + 4 <= col_count {
        let j0 = col_start + lj;
        let b0 = &b[j0 * k..(j0 + 1) * k];
        let b1 = &b[(j0 + 1) * k..(j0 + 2) * k];
        let b2 = &b[(j0 + 2) * k..(j0 + 3) * k];
        let b3 = &b[(j0 + 3) * k..(j0 + 4) * k];

        let (c0_all, rest) = c_out[lj * m..(lj + 4) * m].split_at_mut(m);
        let (c1_all, rest) = rest.split_at_mut(m);
        let (c2_all, c3_all) = rest.split_at_mut(m);

        let mut i0 = 0usize;
        while i0 < m {
            let ib = (m - i0).min(MB);
            let c0 = &mut c0_all[i0..i0 + ib];
            let c1 = &mut c1_all[i0..i0 + ib];
            let c2 = &mut c2_all[i0..i0 + ib];
            let c3 = &mut c3_all[i0..i0 + ib];

            let mut p0 = 0usize;
            while p0 < k {
                let pb = (k - p0).min(KB);
                for p in p0..p0 + pb {
                    let bp0 = b0[p];
                    let bp1 = b1[p];
                    let bp2 = b2[p];
                    let bp3 = b3[p];
                    let a_col = &a[p * m + i0..p * m + i0 + ib];
                    for ii in 0..ib {
                        let av = a_col[ii];
                        c0[ii] += av * bp0;
                        c1[ii] += av * bp1;
                        c2[ii] += av * bp2;
                        c3[ii] += av * bp3;
                    }
                }
                p0 += pb;
            }
            i0 += ib;
        }
        lj += 4;
    }

    while lj < col_count {
        let j = col_start + lj;
        let b_col = &b[j * k..(j + 1) * k];
        let c_col = &mut c_out[lj * m..(lj + 1) * m];
        for p in 0..k {
            let bpj = b_col[p];
            if bpj != 0.0 {
                let a_col = &a[p * m..(p + 1) * m];
                for i in 0..m {
                    c_col[i] += a_col[i] * bpj;
                }
            }
        }
        lj += 1;
    }
}

/// Column-major CPU matrix multiply `C (m x n) = A (m x k) * B (k x n)`, optionally parallelized
/// over column blocks via `StedcPool`.
fn matmul_cpu(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    pool: Option<&StedcPool>,
) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && n >= 32 && m * n * k >= 65_536) {
        let n_chunks = (pool.n_workers * 2).min(n / 8).max(1);
        let cols_per = n.div_ceil(n_chunks);
        pool.parallel_chunks_mut(&mut c, cols_per * m, |elem_start, chunk| {
            let col_start = elem_start / m;
            let col_count = chunk.len() / m;
            matmul_cpu_block(m, k, a, b, col_start, col_count, chunk);
        });
    } else {
        matmul_cpu_block(m, k, a, b, 0, n, &mut c);
    }
    c
}

/// Assemble the root `stedc` eigenvector matrix `Q (n x n)` directly on device from GPU GEMM
/// outputs `q_new_top (n1 x k)` and `q_new_bot (n2 x k)` plus packed deflated columns `q_defl`.
///
/// `col_src[col] >= 0` selects active column `col_src[col]` from `(q_new_top, q_new_bot)`;
/// `col_src[col] < 0` selects deflated column `(-1 - col_src[col])` from `q_defl`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stedc_assemble_q_kernel<F: Float>(
    q_new_top: &Array<F>,
    q_new_bot: &Array<F>,
    q_defl: &Array<F>,
    col_src: &Array<i32>,
    q_out: &mut Array<F>,
    n_u32: u32,
    n1_u32: u32,
    n2_u32: u32,
    #[comptime] has_top: bool,
    #[comptime] has_bot: bool,
) {
    let n = n_u32 as usize;
    let n1 = n1_u32 as usize;
    let n2 = n2_u32 as usize;
    let total = n * n;
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let row = idx % n;
        let col = idx / n;
        let src = col_src[col];
        let mut val = F::new(0.0);
        if src < 0i32 {
            let d_col = (-1i32 - src) as usize;
            val = q_defl[row + d_col * n];
        } else {
            let a_col = src as usize;
            if row < n1 {
                if comptime!(has_top) {
                    val = q_new_top[row + a_col * n1];
                }
            } else if comptime!(has_bot) {
                val = q_new_bot[(row - n1) + a_col * n2];
            }
        }
        q_out[row + col * n] = val;
        idx += stride;
    }
}

/// Launch both halves of the block-diagonal `dlaed3` merge on GPU via `gemm_submatrix`,
/// returning optional device handles for `Q_new_top (n1 x k)` and `Q_new_bot (n2 x k)`.
#[allow(clippy::too_many_arguments)]
fn matmul_dc_pair_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    n1: usize,
    k_top: usize,
    q_top: &[f64],
    u_top: &[f64],
    n2: usize,
    k_bot: usize,
    q_bot: &[f64],
    u_bot: &[f64],
    k: usize,
    pool: Option<&StedcPool>,
) -> (Option<Handle>, Option<Handle>) {
    let top_handle = if k_top > 0 {
        let qt_h = upload_f64_as_handle::<R, F>(client, q_top, pool);
        let ut_h = upload_f64_as_handle::<R, F>(client, u_top, pool);
        let ct_h = client.empty((n1 * k).max(1) * core::mem::size_of::<F>());
        gemm_submatrix::<R, F>(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n1,
            k,
            k_top,
            F::new(1.0),
            RawBuf::new(&qt_h, n1 * k_top),
            0,
            n1,
            RawBuf::new(&ut_h, k_top * k),
            0,
            k_top,
            F::new(0.0),
            RawBuf::new(&ct_h, n1 * k),
            0,
            n1,
        );
        Some(ct_h)
    } else {
        None
    };

    let bot_handle = if k_bot > 0 {
        let qb_h = upload_f64_as_handle::<R, F>(client, q_bot, pool);
        let ub_h = upload_f64_as_handle::<R, F>(client, u_bot, pool);
        let cb_h = client.empty((n2 * k).max(1) * core::mem::size_of::<F>());
        gemm_submatrix::<R, F>(
            client,
            Transpose::NoTrans,
            Transpose::NoTrans,
            n2,
            k,
            k_bot,
            F::new(1.0),
            RawBuf::new(&qb_h, n2 * k_bot),
            0,
            n2,
            RawBuf::new(&ub_h, k_bot * k),
            0,
            k_bot,
            F::new(0.0),
            RawBuf::new(&cb_h, n2 * k),
            0,
            n2,
        );
        Some(cb_h)
    } else {
        None
    };

    (top_handle, bot_handle)
}

/// Binary split tree node for bottom-up flat level-parallel Cuppen Divide-and-Conquer (`dlaed0`).
struct CuppenNode {
    start: usize,
    len: usize,
    left: usize,
    right: usize,
    rho: f64,
}

fn build_cuppen_tree(
    start: usize,
    len: usize,
    e: &[f64],
    nodes: &mut Vec<CuppenNode>,
    levels: &mut Vec<Vec<usize>>,
) -> (usize, usize) {
    if len <= STEDC_LEAF_SIZE {
        let id = nodes.len();
        nodes.push(CuppenNode {
            start,
            len,
            left: usize::MAX,
            right: usize::MAX,
            rho: 0.0,
        });
        if levels.is_empty() {
            levels.push(Vec::new());
        }
        levels[0].push(id);
        return (id, 0);
    }

    let n1 = len / 2;
    let n2 = len - n1;
    let rho = e[start + n1 - 1];
    let (left, h_l) = build_cuppen_tree(start, n1, e, nodes, levels);
    let (right, h_r) = build_cuppen_tree(start + n1, n2, e, nodes, levels);
    let height = h_l.max(h_r) + 1;
    let id = nodes.len();
    nodes.push(CuppenNode {
        start,
        len,
        left,
        right,
        rho,
    });
    while levels.len() <= height {
        levels.push(Vec::new());
    }
    levels[height].push(id);
    (id, height)
}

/// Prepared Cuppen merge state prior to the `Q_top * U_top` and `Q_bot * U_bot` matrix products.
enum PreparedMerge {
    Immediate(Vec<f64>, Vec<f64>),
    Active {
        n: usize,
        n1: usize,
        n2: usize,
        k: usize,
        k_top: usize,
        k_bot: usize,
        q_p: Vec<f64>,
        q_top: Vec<f64>,
        u_top: Vec<f64>,
        q_bot: Vec<f64>,
        u_bot: Vec<f64>,
        final_entries: Vec<(f64, bool, usize)>,
        d_out: Vec<f64>,
    },
}

/// Perform Cuppen deflation, secular root finding, Gu–Eisenstat Löwner weights, and `U_top`/`U_bot`
/// construction for merging `(d1, q1)` and `(d2, q2)` coupled by off-diagonal `rho`.
#[allow(clippy::too_many_arguments)]
fn prepare_cuppen_merge(
    n1: usize,
    n2: usize,
    rho: f64,
    d1: &[f64],
    q1: &[f64],
    d2: &[f64],
    q2: &[f64],
    pool: Option<&StedcPool>,
) -> PreparedMerge {
    let n = n1 + n2;

    // Exact zero off-diagonal: decoupled direct sum.
    if rho == 0.0 {
        let mut combined: Vec<(f64, bool, usize)> = Vec::with_capacity(n);
        for (i, &val) in d1.iter().enumerate() {
            combined.push((val, true, i));
        }
        for (i, &val) in d2.iter().enumerate() {
            combined.push((val, false, i));
        }
        combined.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut d_out = Vec::with_capacity(n);
        let mut q_out = vec![0.0f64; n * n];
        for (col, &(val, is_first, src_col)) in combined.iter().enumerate() {
            d_out.push(val);
            if is_first {
                q_out[col * n..col * n + n1]
                    .copy_from_slice(&q1[src_col * n1..(src_col + 1) * n1]);
            } else {
                q_out[col * n + n1..(col + 1) * n]
                    .copy_from_slice(&q2[src_col * n2..(src_col + 1) * n2]);
            }
        }
        return PreparedMerge::Immediate(d_out, q_out);
    }

    let sigma_raw = rho.abs();
    let sign_rho = if rho >= 0.0 { 1.0f64 } else { -1.0f64 };

    // Form merged diagonal `d_all` and rank-1 vector `z_all`:
    // z_all[0..n1] = last row of Q1; z_all[n1..n] = sign_rho * first row of Q2.
    let mut d_all = Vec::with_capacity(n);
    d_all.extend_from_slice(d1);
    d_all.extend_from_slice(d2);

    let mut z_all = Vec::with_capacity(n);
    for col in 0..n1 {
        z_all.push(q1[(n1 - 1) + col * n1]);
    }
    for col in 0..n2 {
        z_all.push(sign_rho * q2[col * n2]);
    }

    // Sort indices by ascending d_all.
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(|&a, &b| d_all[a].total_cmp(&d_all[b]));

    let mut d_p: Vec<f64> = perm.iter().map(|&idx| d_all[idx]).collect();
    let mut z_p: Vec<f64> = perm.iter().map(|&idx| z_all[idx]).collect();

    // Scale for numerical stability.
    let max_d = d_p.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let z_norm = z_p.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let scale = max_d.max(sigma_raw * z_norm * z_norm).max(1e-300);

    let tol = 8.0 * f64::EPSILON * scale;

    // Build permuted block-diagonal Q_p and track each column's nonzero support:
    // 0 = Top (rows 0..n1), 1 = Bottom (rows n1..n), 2 = Both (rotated across top & bottom).
    let mut q_p = vec![0.0f64; n * n];
    let mut col_type = vec![0u8; n];
    for (new_col, &orig_idx) in perm.iter().enumerate() {
        if orig_idx < n1 {
            col_type[new_col] = 0;
            q_p[new_col * n..new_col * n + n1]
                .copy_from_slice(&q1[orig_idx * n1..(orig_idx + 1) * n1]);
        } else {
            col_type[new_col] = 1;
            let j2 = orig_idx - n1;
            q_p[new_col * n + n1..(new_col + 1) * n].copy_from_slice(&q2[j2 * n2..(j2 + 1) * n2]);
        }
    }

    // Deflation pass (Gu & Eisenstat 1995):
    // 1. Deflate tiny |z_p[i]|.
    // 2. Deflate close eigenvalues d_p[j] - d_p[i] <= tol via Givens rotation in Q_p.
    let mut is_deflated = vec![false; n];
    let mut active: Vec<usize> = Vec::with_capacity(n);

    for i in 0..n {
        if (sigma_raw * z_p[i].abs()).abs() <= tol || z_p[i].abs() <= 8.0 * f64::EPSILON * z_norm {
            is_deflated[i] = true;
            continue;
        }
        if let Some(&prev) = active.last()
            && (d_p[i] - d_p[prev]) <= tol
        {
            let r = z_p[prev].hypot(z_p[i]);
            let c = z_p[i] / r;
            let s = -z_p[prev] / r;
            let col_p = prev * n;
            let col_i = i * n;
            let (row_start, row_end) = if col_type[prev] == 0 && col_type[i] == 0 {
                (0, n1)
            } else if col_type[prev] == 1 && col_type[i] == 1 {
                (n1, n)
            } else {
                col_type[prev] = 2;
                col_type[i] = 2;
                (0, n)
            };
            for row in row_start..row_end {
                let qp = q_p[col_p + row];
                let qi = q_p[col_i + row];
                q_p[col_p + row] = c * qp + s * qi;
                q_p[col_i + row] = -s * qp + c * qi;
            }
            z_p[prev] = 0.0;
            z_p[i] = r;
            d_p[i] = 0.5 * (d_p[prev] + d_p[i]);
            is_deflated[prev] = true;
            active.pop();
        }
        active.push(i);
    }

    let k = active.len();
    if k == 0 {
        return PreparedMerge::Immediate(d_p, q_p);
    }

    // Extract active scaled subproblem: d_act[0..k], z_act[0..k] normalized to ||z_act|| = 1.
    let mut d_act = Vec::with_capacity(k);
    let mut z_act = Vec::with_capacity(k);
    let mut z_act_sq_sum = 0.0f64;
    for &idx in &active {
        d_act.push(d_p[idx] / scale);
        z_act.push(z_p[idx]);
        z_act_sq_sum += z_p[idx] * z_p[idx];
    }
    let z_act_norm = z_act_sq_sum.sqrt();
    let sigma_hat = (sigma_raw * z_act_sq_sum) / scale;
    let mut z2_hat = Vec::with_capacity(k);
    for z in &mut z_act {
        *z /= z_act_norm;
        z2_hat.push((*z) * (*z));
    }

    // Solve k secular roots in shifted coordinates.
    let mut roots = vec![(0usize, 0.0f64, 0.0f64); k];
    if let Some(pool) = pool.filter(|p| p.n_workers > 1 && k >= 64) {
        let chunk = k.div_ceil(pool.n_workers * 4).max(8);
        let d_ref = &d_act;
        let z2_ref = &z2_hat;
        pool.parallel_chunks_mut(&mut roots, chunk, |start, out| {
            for (local, slot) in out.iter_mut().enumerate() {
                let i = start + local;
                let (orig, tau) = solve_secular_root(d_ref, z2_ref, sigma_hat, i);
                *slot = (orig, tau, d_ref[orig] + tau);
            }
        });
    } else {
        for (i, slot) in roots.iter_mut().enumerate() {
            let (orig, tau) = solve_secular_root(&d_act, &z2_hat, sigma_hat, i);
            *slot = (orig, tau, d_act[orig] + tau);
        }
    }

    // Gu-Eisenstat Löwner weights z_tilde[j] for exact orthogonality of eigenvectors.
    let mut z_tilde = vec![0.0f64; k];
    {
        let d_ref = &d_act;
        let z_ref = &z_act;
        let r_ref = &roots;
        let compute_z_chunk = |start: usize, out: &mut [f64]| {
            let (o_last, t_last, _) = r_ref[k - 1];
            let d_last = d_ref[o_last];
            for (local, slot) in out.iter_mut().enumerate() {
                let j = start + local;
                let dj = d_ref[j];
                let mut prod = ((d_last - dj) + t_last) / sigma_hat;
                for r in 0..j {
                    let (or, tr, _) = r_ref[r];
                    prod *= ((d_ref[or] - dj) + tr) / (d_ref[r] - dj);
                }
                for r in (j + 1)..k {
                    let (or, tr, _) = r_ref[r - 1];
                    prod *= ((d_ref[or] - dj) + tr) / (d_ref[r] - dj);
                }
                *slot = prod.max(0.0).sqrt().copysign(z_ref[j]);
            }
        };
        if let Some(pool) = pool.filter(|p| p.n_workers > 1 && k >= 64) {
            let chunk = k.div_ceil(pool.n_workers * 4).max(8);
            pool.parallel_chunks_mut(&mut z_tilde, chunk, compute_z_chunk);
        } else {
            compute_z_chunk(0, &mut z_tilde);
        }
    }

    // Partition active indices by block-diagonal support (`dlaed3`).
    let mut top_rows: Vec<usize> = Vec::with_capacity(k);
    let mut bot_rows: Vec<usize> = Vec::with_capacity(k);
    for (j, &orig_col) in active.iter().enumerate() {
        let ct = col_type[orig_col];
        if ct != 1 {
            top_rows.push(j);
        }
        if ct != 0 {
            bot_rows.push(j);
        }
    }
    let k_top = top_rows.len();
    let k_bot = bot_rows.len();

    // Form U_top (k_top x k) and U_bot (k_bot x k) directly without allocating full U.
    let mut u_top = vec![0.0f64; k_top * k];
    let mut u_bot = vec![0.0f64; k_bot * k];
    {
        let d_ref = &d_act;
        let zt_ref = &z_tilde;
        let r_ref = &roots;
        let top_ref = &top_rows;
        let bot_ref = &bot_rows;

        let build_u_cols =
            |col_start: usize, col_count: usize, ut_slice: &mut [f64], ub_slice: &mut [f64]| {
                let mut col_buf = vec![0.0f64; k];
                for lc in 0..col_count {
                    let col = col_start + lc;
                    let (orig_c, tau_c, _) = r_ref[col];
                    let d_orig = d_ref[orig_c];
                    let mut norm_sq = 0.0f64;
                    for j in 0..k {
                        let diff = (d_ref[j] - d_orig) - tau_c;
                        let val = if diff == 0.0 { 1.0 } else { zt_ref[j] / diff };
                        col_buf[j] = val;
                        norm_sq += val * val;
                    }
                    let inv_n = 1.0 / norm_sq.sqrt().max(1e-300);
                    let ut_base = lc * k_top;
                    for (p, &j) in top_ref.iter().enumerate() {
                        ut_slice[ut_base + p] = col_buf[j] * inv_n;
                    }
                    let ub_base = lc * k_bot;
                    for (p, &j) in bot_ref.iter().enumerate() {
                        ub_slice[ub_base + p] = col_buf[j] * inv_n;
                    }
                }
            };

        if let Some(pool) = pool.filter(|p| p.n_workers > 1 && k >= 64) {
            let n_chunks = (pool.n_workers * 4).min(k / 8).max(1);
            let cols_per = k.div_ceil(n_chunks);
            let ut_ptr = u_top.as_mut_ptr() as usize;
            let ub_ptr = u_bot.as_mut_ptr() as usize;
            pool.parallel_for(k.div_ceil(cols_per), |ci| {
                let col_start = ci * cols_per;
                let col_count = (k - col_start).min(cols_per);
                // SAFETY: distinct `ci` values address disjoint column slabs of `u_top` and `u_bot`.
                let ut_c = unsafe {
                    core::slice::from_raw_parts_mut(
                        (ut_ptr as *mut f64).add(col_start * k_top),
                        col_count * k_top,
                    )
                };
                let ub_c = unsafe {
                    core::slice::from_raw_parts_mut(
                        (ub_ptr as *mut f64).add(col_start * k_bot),
                        col_count * k_bot,
                    )
                };
                build_u_cols(col_start, col_count, ut_c, ub_c);
            });
        } else {
            build_u_cols(0, k, &mut u_top, &mut u_bot);
        }
    }

    // Pack Q_top (n1 x k_top) and Q_bot (n2 x k_bot).
    let mut q_top = vec![0.0f64; n1 * k_top];
    for (p, &j) in top_rows.iter().enumerate() {
        let orig_col = active[j];
        q_top[p * n1..(p + 1) * n1].copy_from_slice(&q_p[orig_col * n..orig_col * n + n1]);
    }
    let mut q_bot = vec![0.0f64; n2 * k_bot];
    for (p, &j) in bot_rows.iter().enumerate() {
        let orig_col = active[j];
        q_bot[p * n2..(p + 1) * n2].copy_from_slice(&q_p[orig_col * n + n1..(orig_col + 1) * n]);
    }

    // Combine deflated + active eigenvalues and sort ascending.
    let mut final_entries: Vec<(f64, bool, usize)> = Vec::with_capacity(n);
    for (i, &defl) in is_deflated.iter().enumerate() {
        if defl {
            final_entries.push((d_p[i], true, i));
        }
    }
    for (ac, &(_, _, lam)) in roots.iter().enumerate() {
        final_entries.push((lam * scale, false, ac));
    }
    final_entries.sort_by(|a, b| a.0.total_cmp(&b.0));

    let d_out: Vec<f64> = final_entries.iter().map(|&(val, _, _)| val).collect();

    PreparedMerge::Active {
        n,
        n1,
        n2,
        k,
        k_top,
        k_bot,
        q_p,
        q_top,
        u_top,
        q_bot,
        u_bot,
        final_entries,
        d_out,
    }
}

/// Complete a prepared Cuppen merge onto host `(d_out, q_out)`.
fn finish_cuppen_merge_host<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    prepared: PreparedMerge,
    client_opt: Option<&ComputeClient<R>>,
    pool: Option<&StedcPool>,
) -> (Vec<f64>, Vec<f64>) {
    match prepared {
        PreparedMerge::Immediate(d_out, q_out) => (d_out, q_out),
        PreparedMerge::Active {
            n,
            n1,
            n2,
            k,
            k_top,
            k_bot,
            q_p,
            q_top,
            u_top,
            q_bot,
            u_bot,
            final_entries,
            d_out,
        } => {
            let (q_new_top, q_new_bot) = if let Some(client) = client_opt
                && n1 >= STEDC_GPU_GEMM_THRESHOLD
                && k >= STEDC_GPU_GEMM_THRESHOLD
            {
                let (top_h, bot_h) = matmul_dc_pair_gpu::<R, F>(
                    client, n1, k_top, &q_top, &u_top, n2, k_bot, &q_bot, &u_bot, k, pool,
                );
                let qt = match top_h {
                    Some(h) => download_handle_as_f64::<R, F>(client, h, pool),
                    None => vec![0.0f64; n1 * k],
                };
                let qb = match bot_h {
                    Some(h) => download_handle_as_f64::<R, F>(client, h, pool),
                    None => vec![0.0f64; n2 * k],
                };
                (qt, qb)
            } else {
                (
                    matmul_cpu(n1, k, k_top, &q_top, &u_top, pool),
                    matmul_cpu(n2, k, k_bot, &q_bot, &u_bot, pool),
                )
            };

            let mut q_out = vec![0.0f64; n * n];
            if let Some(pool) = pool.filter(|p| p.n_workers > 1 && n >= 256) {
                let cols_per = n.div_ceil(pool.n_workers);
                let entries_ref = &final_entries;
                let qp_ref = &q_p;
                let qt_ref = &q_new_top;
                let qb_ref = &q_new_bot;
                pool.parallel_chunks_mut(&mut q_out, cols_per * n, |elem_start, chunk| {
                    let col_start = elem_start / n;
                    let take = chunk.len() / n;
                    for lc in 0..take {
                        let &(_, is_defl, src) = &entries_ref[col_start + lc];
                        let dst = &mut chunk[lc * n..(lc + 1) * n];
                        if is_defl {
                            dst.copy_from_slice(&qp_ref[src * n..(src + 1) * n]);
                        } else {
                            dst[..n1].copy_from_slice(&qt_ref[src * n1..(src + 1) * n1]);
                            dst[n1..].copy_from_slice(&qb_ref[src * n2..(src + 1) * n2]);
                        }
                    }
                });
            } else {
                for (col, &(_, is_defl, src)) in final_entries.iter().enumerate() {
                    let dst = &mut q_out[col * n..(col + 1) * n];
                    if is_defl {
                        dst.copy_from_slice(&q_p[src * n..(src + 1) * n]);
                    } else {
                        dst[..n1].copy_from_slice(&q_new_top[src * n1..(src + 1) * n1]);
                        dst[n1..].copy_from_slice(&q_new_bot[src * n2..(src + 1) * n2]);
                    }
                }
            }
            (d_out, q_out)
        }
    }
}

/// Complete the root Cuppen merge directly onto device `DenseMatrix<R, F>`, avoiding a host
/// round-trip of the `n x n` eigenvector matrix when GPU GEMM is used.
fn finish_cuppen_merge_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    prepared: PreparedMerge,
    pool: Option<&StedcPool>,
) -> (Vec<f64>, DenseMatrix<R, F>) {
    match prepared {
        PreparedMerge::Immediate(d_out, q_out) => {
            let n = d_out.len();
            let q_h = upload_f64_as_handle::<R, F>(client, &q_out, pool);
            (d_out, DenseMatrix::from_raw_handle(q_h, n, n))
        }
        PreparedMerge::Active {
            n,
            n1,
            n2,
            k,
            k_top,
            k_bot,
            q_p,
            q_top,
            u_top,
            q_bot,
            u_bot,
            final_entries,
            d_out,
        } => {
            if n1 >= STEDC_GPU_GEMM_THRESHOLD && k >= STEDC_GPU_GEMM_THRESHOLD {
                let (top_h, bot_h) = matmul_dc_pair_gpu::<R, F>(
                    client, n1, k_top, &q_top, &u_top, n2, k_bot, &q_bot, &u_bot, k, pool,
                );

                // Pack only deflated columns (usually a tiny fraction of n) + column map.
                let mut col_src = Vec::with_capacity(n);
                let mut q_defl = Vec::new();
                let mut n_defl = 0usize;
                for &(_, is_defl, src) in &final_entries {
                    if is_defl {
                        col_src.push(-1i32 - (n_defl as i32));
                        q_defl.extend_from_slice(&q_p[src * n..(src + 1) * n]);
                        n_defl += 1;
                    } else {
                        col_src.push(src as i32);
                    }
                }

                let has_top = top_h.is_some();
                let has_bot = bot_h.is_some();
                let dummy_top = if !has_top {
                    Some(client.empty(core::mem::size_of::<F>()))
                } else {
                    None
                };
                let dummy_bot = if !has_bot {
                    Some(client.empty(core::mem::size_of::<F>()))
                } else {
                    None
                };
                let top_ref = top_h.as_ref().or(dummy_top.as_ref()).unwrap();
                let bot_ref = bot_h.as_ref().or(dummy_bot.as_ref()).unwrap();
                let defl_h = upload_f64_as_handle::<R, F>(client, &q_defl, pool);
                let col_src_h = client.create_from_slice(i32::as_bytes(&col_src));

                let q_dev = DenseMatrix::<R, F>::uninit(client, n, n);
                let (grid, dim) = launch_config_1d(n * n);
                unsafe {
                    stedc_assemble_q_kernel::launch_unchecked::<F, R>(
                        client,
                        grid,
                        dim,
                        RawBuf::new(top_ref, if has_top { n1 * k } else { 1 }).as_arg(),
                        RawBuf::new(bot_ref, if has_bot { n2 * k } else { 1 }).as_arg(),
                        RawBuf::new(&defl_h, (n * n_defl).max(1)).as_arg(),
                        RawBuf::new(&col_src_h, n).as_arg(),
                        q_dev.as_array_arg(),
                        n as u32,
                        n1 as u32,
                        n2 as u32,
                        has_top,
                        has_bot,
                    );
                }
                return (d_out, q_dev);
            }

            let (d_out, q_out) = finish_cuppen_merge_host::<R, F>(
                PreparedMerge::Active {
                    n,
                    n1,
                    n2,
                    k,
                    k_top,
                    k_bot,
                    q_p,
                    q_top,
                    u_top,
                    q_bot,
                    u_bot,
                    final_entries,
                    d_out,
                },
                None,
                pool,
            );
            let q_h = upload_f64_as_handle::<R, F>(client, &q_out, pool);
            (d_out, DenseMatrix::from_raw_handle(q_h, n, n))
        }
    }
}

type CuppenResultSlot = std::sync::Mutex<Option<(Vec<f64>, Vec<f64>)>>;

/// Shared bottom-up flat level-parallel Cuppen execution up to (and optionally excluding) the root.
/// Returns `(nodes, results_up_to_root, root_id)` where every child of `root_id` is populated.
fn run_cuppen_tree_below_root<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    d: &[f64],
    e: &[f64],
    pool: &StedcPool,
) -> (Vec<CuppenNode>, Vec<CuppenResultSlot>, usize) {
    let n = d.len();
    let mut nodes: Vec<CuppenNode> = Vec::new();
    let mut levels: Vec<Vec<usize>> = Vec::new();
    let (root_id, root_height) = build_cuppen_tree(0, n, e, &mut nodes, &mut levels);

    // Pre-adjust diagonal entries for all internal Cuppen rank-1 splits (matching LAPACK `dlaed0`).
    let mut d_work = d.to_vec();
    for node in &nodes {
        if node.left != usize::MAX && node.rho != 0.0 {
            let mid = node.start + node.len / 2;
            let sigma = node.rho.abs();
            d_work[mid - 1] -= sigma;
            d_work[mid] -= sigma;
        }
    }

    let results: Vec<CuppenResultSlot> =
        (0..nodes.len()).map(|_| std::sync::Mutex::new(None)).collect();

    // Level 0: solve all leaf subproblems in parallel via implicit QL (`tql2`).
    {
        let leaves = &levels[0];
        let nodes_ref = &nodes;
        let d_ref = &d_work;
        let res_ref = &results;
        pool.parallel_for(leaves.len(), |li| {
            let id = leaves[li];
            let node = &nodes_ref[id];
            let e_slice = if node.len > 1 {
                &e[node.start..node.start + node.len - 1]
            } else {
                &[]
            };
            let pair = tridiag_ql(&d_ref[node.start..node.start + node.len], e_slice, true);
            *res_ref[id].lock().unwrap() = Some(pair);
        });
    }

    // Internal levels 1 .. root_height (excluding root).
    for level_nodes in &levels[1..root_height] {
        let max_n1 = level_nodes
            .iter()
            .map(|&id| nodes[id].len / 2)
            .max()
            .unwrap_or(0);
        if level_nodes.len() >= 4 && max_n1 < STEDC_GPU_GEMM_THRESHOLD {
            // Coarse-grained node parallelism: each worker merges its node serially with 4x4 tiled
            // CPU GEMM — zero nested parallelism, zero GPU syncs.
            let nodes_ref = &nodes;
            let res_ref = &results;
            pool.parallel_for(level_nodes.len(), |ni| {
                let id = level_nodes[ni];
                let node = &nodes_ref[id];
                let n1 = node.len / 2;
                let n2 = node.len - n1;
                let (d1, q1) = res_ref[node.left].lock().unwrap().take().unwrap();
                let (d2, q2) = res_ref[node.right].lock().unwrap().take().unwrap();
                let prep = prepare_cuppen_merge(n1, n2, node.rho, &d1, &q1, &d2, &q2, None);
                drop((d1, q1, d2, q2));
                let merged = finish_cuppen_merge_host::<R, F>(prep, None, None);
                *res_ref[id].lock().unwrap() = Some(merged);
            });
        } else {
            // Fine-grained intra-node parallelism (pool secular/z_tilde/U + GPU GEMM when large).
            for &id in level_nodes {
                let node = &nodes[id];
                let n1 = node.len / 2;
                let n2 = node.len - n1;
                let (d1, q1) = results[node.left].lock().unwrap().take().unwrap();
                let (d2, q2) = results[node.right].lock().unwrap().take().unwrap();
                let prep = prepare_cuppen_merge(n1, n2, node.rho, &d1, &q1, &d2, &q2, Some(pool));
                drop((d1, q1, d2, q2));
                let merged = finish_cuppen_merge_host::<R, F>(prep, Some(client), Some(pool));
                *results[id].lock().unwrap() = Some(merged);
            }
        }
    }

    (nodes, results, root_id)
}

/// Cuppen Divide-and-Conquer symmetric tridiagonal eigensolver (`stedc`) with persistent worker
/// pool, bottom-up level-parallel merging, Gu–Eisenstat secular solver, and GPU GEMM offload.
///
/// Returns `(eigenvalues_ascending, Q_col_major)` in `f64`.
pub(crate) fn tridiag_stedc<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    d: &[f64],
    e: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = d.len();
    if n <= STEDC_LEAF_SIZE {
        return tridiag_ql(d, e, true);
    }
    let pool = stedc_pool();
    let (nodes, results, root_id) = run_cuppen_tree_below_root::<R, F>(client, d, e, pool);
    let root = &nodes[root_id];
    let n1 = root.len / 2;
    let n2 = root.len - n1;
    let (d1, q1) = results[root.left].lock().unwrap().take().unwrap();
    let (d2, q2) = results[root.right].lock().unwrap().take().unwrap();
    let prep = prepare_cuppen_merge(n1, n2, root.rho, &d1, &q1, &d2, &q2, Some(pool));
    drop((d1, q1, d2, q2));
    finish_cuppen_merge_host::<R, F>(prep, Some(client), Some(pool))
}

/// GPU-resident variant of [`tridiag_stedc`] that leaves the root eigenvector matrix `Q` directly
/// on device as a [`DenseMatrix<R, F>`], eliminating the root PCIe download/re-upload in [`syevd`].
fn tridiag_stedc_gpu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    d: &[f64],
    e: &[f64],
) -> (Vec<f64>, DenseMatrix<R, F>) {
    let n = d.len();
    if n <= STEDC_LEAF_SIZE {
        let (vals, q) = tridiag_ql(d, e, true);
        let q_h = upload_f64_as_handle::<R, F>(client, &q, None);
        return (vals, DenseMatrix::from_raw_handle(q_h, n, n));
    }
    let pool = stedc_pool();
    let (nodes, results, root_id) = run_cuppen_tree_below_root::<R, F>(client, d, e, pool);
    let root = &nodes[root_id];
    let n1 = root.len / 2;
    let n2 = root.len - n1;
    let (d1, q1) = results[root.left].lock().unwrap().take().unwrap();
    let (d2, q2) = results[root.right].lock().unwrap().take().unwrap();
    let prep = prepare_cuppen_merge(n1, n2, root.rho, &d1, &q1, &d2, &q2, Some(pool));
    drop((d1, q1, d2, q2));
    finish_cuppen_merge_gpu::<R, F>(client, prep, Some(pool))
}

/// Compute all eigenvalues (and optionally orthonormal eigenvectors) of a real symmetric `n x n`
/// dense matrix `a` (`syevd`).
///
/// Only the triangle selected by `uplo` (`Uplo::Lower` or `Uplo::Upper`) is read.
///
/// # Algorithm
/// 1. GPU blocked Householder tridiagonalization (`sytrd`, panel width 32) reducing $A = Q_T T Q_T^T$
///    using `gemv_submatrix` and `gemm_submatrix`.
/// 2. Tridiagonal eigensolver in `f64`: implicit QL (`tql1`) for [`EigJob::ValuesOnly`] or small
///    `n <= 32`, and bottom-up level-parallel Cuppen Divide-and-Conquer (`stedc`) with Gu–Eisenstat
///    secular solver and GPU-resident root GEMM assembly for [`EigJob::ValuesAndVectors`].
/// 3. GPU blocked compact-WY back-transformation (`ormtr`) $Q \leftarrow Q_T Z$.
pub fn syevd<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    job: EigJob,
    uplo: Uplo,
    a: &DenseMatrix<R, F>,
) -> Result<EigenResult<R, F>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::InvalidMatrix(format!(
            "syevd requires a square matrix, got {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    if n == 0 {
        return Ok(EigenResult {
            eigenvalues: DeviceVec::zeros(client, 0),
            eigenvectors: match job {
                EigJob::ValuesOnly => None,
                EigJob::ValuesAndVectors => Some(DenseMatrix::zeros(client, 0, 0)),
            },
        });
    }
    if n == 1 {
        let a_host = a.to_col_major_vec(client)?;
        let eigenvalues = DeviceVec::from_slice(client, &a_host[..1]);
        let eigenvectors = match job {
            EigJob::ValuesOnly => None,
            EigJob::ValuesAndVectors => Some(DenseMatrix::identity(client, 1)),
        };
        return Ok(EigenResult {
            eigenvalues,
            eigenvectors,
        });
    }

    // 1. GPU blocked Householder tridiagonalization.
    let (work, d_dev, e_dev, tau_dev) = sytrd_gpu(client, uplo, a)?;

    // 2. Read tridiagonal (d, e) to host (2n scalars) and solve in f64.
    let d_host_f = d_dev.to_vec(client)?;
    let e_host_f = e_dev.to_vec(client)?;
    let d_f64: Vec<f64> = d_host_f
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
        .collect();
    let e_f64: Vec<f64> = e_host_f[..n - 1]
        .iter()
        .map(|v| num_traits::ToPrimitive::to_f64(v).unwrap())
        .collect();

    let (vals_f64, eigenvectors) = match job {
        EigJob::ValuesOnly => {
            let (vals, _) = tridiag_ql(&d_f64, &e_f64, false);
            (vals, None)
        }
        EigJob::ValuesAndVectors => {
            let (vals, q_dev) = tridiag_stedc_gpu::<R, F>(client, &d_f64, &e_f64);

            // 3. GPU blocked compact-WY back-transformation: Q <- Q_trid * Q.
            // Reflectors v_j (0 <= j < n - 1) live in work[1..n, 0..n-1] (offset = 1, ld = n)
            // and act on rows 1..n of q_dev (c_base_offset = 1, ld = n).
            let tau_buf = RawBuf::new(tau_dev.handle(), n - 1);
            ormqr_submatrix::<R, F>(
                client,
                Transpose::NoTrans,
                n - 1,
                n - 1,
                n,
                work.raw_buf(),
                1,
                n,
                tau_buf,
                q_dev.raw_buf(),
                1,
                n,
            );
            (vals, Some(q_dev))
        }
    };

    let vals_f: Vec<F> = vals_f64
        .iter()
        .map(|&v| num_traits::NumCast::from(v).unwrap())
        .collect();
    let eigenvalues = DeviceVec::from_slice(client, &vals_f);

    Ok(EigenResult {
        eigenvalues,
        eigenvectors,
    })
}
