//! GPU supernodal / multifrontal sparse symmetric indefinite $L D L^T$ direct solver
//! ([`SparseLdlt`]) with intra-supernode $1\times 1$ / $2\times 2$ Bunch–Kaufman pivoting,
//! optional static regularization, and exact inertia reporting.
//!
//! Computes $P A P^T = L D L^T$ (with intra-supernode pivot permutations $P_s$ that preserve the
//! exact symbolic fill pattern of [`SymbolicCholesky`]) and solves $A x = b$ or $A X = B$
//! entirely on the GPU:
//! - Handles symmetric indefinite systems (including KKT saddle-point matrices with zero
//!   diagonal blocks, Helmholtz operators, and interior-point Newton systems).
//! - Reports exact matrix **inertia** ([`Inertia`]: positive, negative, and zero eigenvalues of $D$).
//! - Supports [`Ordering::Amd`], [`Ordering::NestedDissection`], [`Ordering::Natural`], and
//!   [`Ordering::Custom`].
//! - **Zero float atomics** and **zero workspace allocations** during [`SparseLdlt::factorize`]
//!   and [`SparseLdlt::solve`].
//! - Portable across CUDA, Vulkan SPIR-V, and WGPU/WGSL (`<= 8` storage buffers, `< 16 KB` SMEM).

use core::marker::PhantomData;
use core::mem::size_of;
use std::collections::BTreeMap;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas2::{gemv_submatrix, trsv_submatrix};
use crate::blas3::{gemm_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, Diag, RawBuf, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::symbolic::{Ordering, SupernodeConfig, SymbolicCholesky};
use crate::types::{CsrMatrix, DeviceVec, WORKGROUP_SIZE, launch_config_1d};

const SMALL_SNODE_COLS: usize = 32;
const SMALL_SMEM_STRIDE: usize = SMALL_SNODE_COLS + 1;
const BK_PANEL_NB: usize = 32;
const BK_PANEL_COLS: usize = BK_PANEL_NB + 2; // 0..32 panel + col 32 straddle 2x2 + col 33 scratch col_r
const BATCHED_SCHUR_MAX_MOFF: usize = 256;
const SMALL_CB_MOFF: usize = 64;
const ZERO_CHUNK_ELEMS: usize = 4096;
const MAX_GRID_X: usize = 32_768;

/// Inertia of a symmetric matrix $A$: counts of positive, negative, and zero eigenvalues
/// (matching Sylvester's Law of Inertia from the block-diagonal factor $D$ in $P A P^T = L D L^T$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inertia {
    /// Number of strictly positive eigenvalues of $D$.
    pub positive: usize,
    /// Number of strictly negative eigenvalues of $D$.
    pub negative: usize,
    /// Number of zero / singular pivots encountered in $D$.
    pub zero: usize,
}

/// Configuration for [`SparseLdlt`] numeric factorization.
#[derive(Debug, Clone, Copy)]
pub struct LdltConfig {
    /// Bunch–Kaufman pivoting threshold $\alpha \in (0, 0.6404]$ (default `0.01`, matching
    /// PARDISO / MA57 sparse indefinite solvers). Higher values increase stability at the cost of
    /// more $2\times 2$ pivots.
    pub pivot_threshold: f64,
    /// Pivots with magnitude `<= zero_pivot_tol` are treated as singular (or statically
    /// regularized when `static_reg > 0.0`). Default `1e-13`.
    pub zero_pivot_tol: f64,
    /// Optional Clarabel / OSQP-style static diagonal regularization applied when a pivot column
    /// has norm `<= zero_pivot_tol` (default `0.0`, disabled). When positive, a singular pivot is
    /// replaced with `+/- static_reg` matching the sign of the diagonal (or `+static_reg` if 0).
    pub static_reg: f64,
    /// Supernode amalgamation parameters for symbolic analysis.
    pub supernode: SupernodeConfig,
}

impl Default for LdltConfig {
    fn default() -> Self {
        Self {
            pivot_threshold: 0.01,
            zero_pivot_tol: 1e-13,
            static_reg: 0.0,
            supernode: SupernodeConfig::default(),
        }
    }
}

/// Device-resident inertia buffer (`[positive, negative, zero]` as `u32`).
pub struct LdltInertiaStatus<R: Runtime> {
    handle: Handle,
    _marker: PhantomData<R>,
}

impl<R: Runtime> LdltInertiaStatus<R> {
    pub fn zero(client: &ComputeClient<R>) -> Self {
        let handle = client.create_from_slice(u32::as_bytes(&[0u32, 0u32, 0u32]));
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Read the computed [`Inertia`] back to the host.
    pub fn read_inertia(&self, client: &ComputeClient<R>) -> Result<Inertia> {
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let s = u32::from_bytes(&bytes);
        if s.len() < 3 {
            return Err(LibreSparseError::DeviceError(
                "short LdltInertiaStatus read".to_string(),
            ));
        }
        Ok(Inertia {
            positive: s[0] as usize,
            negative: s[1] as usize,
            zero: s[2] as usize,
        })
    }
}

#[inline]
fn grid_2d_for_blocks(num_blocks: usize, z: usize) -> CubeCount {
    let gx = num_blocks.clamp(1, MAX_GRID_X);
    let gy = num_blocks.div_ceil(gx).max(1);
    CubeCount::Static(gx as u32, gy as u32, z.max(1) as u32)
}

#[inline]
fn upload_u32_slice<R: Runtime>(client: &ComputeClient<R>, data: &[u32]) -> Handle {
    if data.is_empty() {
        client.create_from_slice(u32::as_bytes(&[0u32]))
    } else {
        client.create_from_slice(u32::as_bytes(data))
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

#[cube(launch_unchecked)]
fn zero_u32_3_kernel(buf: &mut Array<u32>) {
    if ABSOLUTE_POS < 3 {
        buf[ABSOLUTE_POS] = 0u32;
    }
}

#[cube(launch_unchecked)]
fn zero_f_range_kernel<F: Float>(buf: &mut Array<F>, offset: u32, len: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let base = offset as usize;
    let limit = len as usize;
    while i < limit {
        buf[base + i] = F::new(0.0);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn scatter_a_to_l_kernel<F: Float>(
    a_values: &Array<F>,
    src_idx: &Array<u32>,
    dst_idx: &Array<u32>,
    l_values: &mut Array<F>,
    count: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = count as usize;
    while i < limit {
        let s = src_idx[i] as usize;
        let d = dst_idx[i] as usize;
        l_values[d] = a_values[s];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn batched_zero_chunks_kernel<F: Float>(
    cb: &mut Array<F>,
    chunks: &Array<u32>,
    num_chunks: u32,
) {
    let bidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if bidx >= num_chunks as usize {
        terminate!();
    }
    let base = chunks[bidx * 2] as usize;
    let len = chunks[bidx * 2 + 1] as usize;
    let mut i = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    while i < len {
        cb[base + i] = F::new(0.0);
        i += stride;
    }
}

/// Parent-centric small extend-add (zero float atomics).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ldlt_parent_extend_add_kernel<F: Float>(
    l_values: &mut Array<F>,
    cb: &mut Array<F>,
    snode_meta: &Array<u32>,
    child_rel_maps: &Array<u32>,
    parent_meta: &Array<u32>,
    child_ids: &Array<u32>,
    num_parents: u32,
) {
    let pidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if pidx >= num_parents as usize {
        terminate!();
    }
    let p = parent_meta[pidx * 3] as usize;
    let c_start = parent_meta[pidx * 3 + 1] as usize;
    let c_count = parent_meta[pidx * 3 + 2] as usize;

    let p_base = p * 8;
    let p_ncols = snode_meta[p_base + 1] as usize;
    let p_nrows = snode_meta[p_base + 2] as usize;
    let p_val_off = snode_meta[p_base + 3] as usize;
    let p_cb_off = snode_meta[p_base + 4] as usize;
    let p_moff = p_nrows - p_ncols;

    let tid = UNIT_POS_X as usize;
    let nthreads = CUBE_DIM_X as usize;

    let mut ci = 0usize;
    while ci < c_count {
        let c = child_ids[c_start + ci] as usize;
        let c_base = c * 8;
        let c_ncols = snode_meta[c_base + 1] as usize;
        let c_nrows = snode_meta[c_base + 2] as usize;
        let c_cb_off = snode_meta[c_base + 4] as usize;
        let c_rel_off = snode_meta[c_base + 6] as usize;
        let c_moff = c_nrows - c_ncols;
        let total = c_moff * c_moff;

        let mut idx = tid;
        while idx < total {
            let ic = idx / c_moff;
            let jc = idx - ic * c_moff;
            if ic >= jc {
                let ip = child_rel_maps[c_rel_off + ic] as usize;
                let jp = child_rel_maps[c_rel_off + jc] as usize;
                let val = cb[c_cb_off + ic + jc * c_moff];
                let r_dst = if ip >= jp { ip } else { jp };
                let c_dst = if ip >= jp { jp } else { ip };
                if c_dst < p_ncols {
                    let dst = p_val_off + r_dst + c_dst * p_nrows;
                    l_values[dst] += val;
                } else {
                    let dst = p_cb_off + (r_dst - p_ncols) + (c_dst - p_ncols) * p_moff;
                    cb[dst] += val;
                }
            }
            idx += nthreads;
        }
        sync_cube();
        ci += 1;
    }
}

/// Tiled conflict-free large extend-add (zero float atomics).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ldlt_large_extend_add_kernel<F: Float>(
    l_values: &mut Array<F>,
    cb: &mut Array<F>,
    snode_meta: &Array<u32>,
    child_rel_maps: &Array<u32>,
    tiles: &Array<u32>,
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let c = tiles[tidx * 4] as usize;
    let p = tiles[tidx * 4 + 1] as usize;
    let i0 = tiles[tidx * 4 + 2] as usize;
    let j0 = tiles[tidx * 4 + 3] as usize;

    let c_base = c * 8;
    let c_ncols = snode_meta[c_base + 1] as usize;
    let c_nrows = snode_meta[c_base + 2] as usize;
    let c_cb_off = snode_meta[c_base + 4] as usize;
    let c_rel_off = snode_meta[c_base + 6] as usize;
    let c_moff = c_nrows - c_ncols;

    let p_base = p * 8;
    let p_ncols = snode_meta[p_base + 1] as usize;
    let p_nrows = snode_meta[p_base + 2] as usize;
    let p_val_off = snode_meta[p_base + 3] as usize;
    let p_cb_off = snode_meta[p_base + 4] as usize;
    let p_moff = p_nrows - p_ncols;

    let ic = i0 + UNIT_POS_X as usize;
    let jc = j0 + UNIT_POS_Y as usize;
    if ic < c_moff && jc < c_moff && ic >= jc {
        let ip = child_rel_maps[c_rel_off + ic] as usize;
        let jp = child_rel_maps[c_rel_off + jc] as usize;
        let val = cb[c_cb_off + ic + jc * c_moff];
        let r_dst = if ip >= jp { ip } else { jp };
        let c_dst = if ip >= jp { jp } else { ip };
        if c_dst < p_ncols {
            let dst = p_val_off + r_dst + c_dst * p_nrows;
            l_values[dst] += val;
        } else {
            let dst = p_cb_off + (r_dst - p_ncols) + (c_dst - p_ncols) * p_moff;
            cb[dst] += val;
        }
    }
}

/// Helper: symmetric swap of rows/cols `(a, b)` (`a < b`) in lower-triangular SMEM `s[c * 33 + r]`,
/// including already-factored unit-lower columns `0..a` and `s_perm[a] <-> s_perm[b]`.
#[cube]
fn smem_sym_swap<F: Float>(
    s: &mut SharedMemory<F>,
    s_perm: &mut SharedMemory<u32>,
    a: usize,
    b: usize,
    k: usize,
    tid: usize,
) {
    if tid == 0 {
        // Swap diagonals.
        let da = s[a * SMALL_SMEM_STRIDE + a];
        let db = s[b * SMALL_SMEM_STRIDE + b];
        s[a * SMALL_SMEM_STRIDE + a] = db;
        s[b * SMALL_SMEM_STRIDE + b] = da;
        // Swap permutation entries.
        let pa = s_perm[a];
        let pb = s_perm[b];
        s_perm[a] = pb;
        s_perm[b] = pa;
    }
    // Swap already-factored L rows a and b for columns 0..a.
    if tid < a {
        let la = s[tid * SMALL_SMEM_STRIDE + a];
        let lb = s[tid * SMALL_SMEM_STRIDE + b];
        s[tid * SMALL_SMEM_STRIDE + a] = lb;
        s[tid * SMALL_SMEM_STRIDE + b] = la;
    }
    // Swap between a+1..b: F[i, a] <-> F[b, i].
    if tid > a && tid < b {
        let va = s[a * SMALL_SMEM_STRIDE + tid];
        let vb = s[tid * SMALL_SMEM_STRIDE + b];
        s[a * SMALL_SMEM_STRIDE + tid] = vb;
        s[tid * SMALL_SMEM_STRIDE + b] = va;
    }
    // Swap below b (b+1..k): F[i, a] <-> F[i, b].
    if tid > b && tid < k {
        let va = s[a * SMALL_SMEM_STRIDE + tid];
        let vb = s[b * SMALL_SMEM_STRIDE + tid];
        s[a * SMALL_SMEM_STRIDE + tid] = vb;
        s[b * SMALL_SMEM_STRIDE + tid] = va;
    }
}

/// Batched small-supernode (`ncols <= 32`) Bunch–Kaufman $P_s F_{00} P_s^T = L_s D_s L_s^T$
/// kernel (1 CTA of 32 threads per supernode, 8 storage buffers).
///
/// Packs `d_data` as interleaved `[d_diag[col], d_sub[col]]` (length `2 * n`) and `p_meta` as
/// interleaved `[d_type[col] as u32, local_perm[col]]` (length `2 * n`) to stay strictly within
/// WebGPU's `<= 8` storage buffer limit.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn batched_snode_bk_small_kernel<F: Float + CubeElement>(
    l_values: &mut Array<F>,
    d_data: &mut Array<F>,       // [2*col] = d_diag, [2*col + 1] = d_sub
    p_meta: &mut Array<u32>,     // [2*col] = d_type (0=zero, 1=1x1, 2=2x2_first, 3=2x2_second), [2*col+1] = local_perm
    inertia: &mut Array<Atomic<u32>>,
    snode_meta: &Array<u32>,
    snode_ids: &Array<u32>,
    alpha: F,
    zero_tol: F,
    static_reg: F,
    count: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= count as usize {
        terminate!();
    }
    let s = snode_ids[idx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;

    let tid = UNIT_POS_X as usize;
    let mut sm = SharedMemory::<F>::new(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_perm = SharedMemory::<u32>::new(SMALL_SNODE_COLS);
    let mut s_d_diag = SharedMemory::<F>::new(SMALL_SNODE_COLS);
    let mut s_d_sub = SharedMemory::<F>::new(SMALL_SNODE_COLS);
    let mut s_d_type = SharedMemory::<u32>::new(SMALL_SNODE_COLS);
    // Scratch scalars for pivot decision: [0]=step_mode (1=1x1, 2=2x2, 0=zero), [1]=swap_a, [2]=swap_b, [3]=pos, [4]=neg, [5]=zero
    let mut s_ctrl = SharedMemory::<u32>::new(6usize);

    if tid < k {
        s_perm[tid] = tid as u32;
        s_d_diag[tid] = F::new(0.0);
        s_d_sub[tid] = F::new(0.0);
        s_d_type[tid] = 0u32;
        let mut c = 0usize;
        while c <= tid {
            sm[c * SMALL_SMEM_STRIDE + tid] = l_values[val_off + tid + c * nrows];
            c += 1;
        }
    }
    if tid < 6 {
        s_ctrl[tid] = 0u32;
    }
    sync_cube();

    let mut j = 0usize;
    while j < k {
        // Thread 0 chooses 1x1 or 2x2 Bunch-Kaufman pivot inside the <= 32x32 SMEM block.
        if tid == 0 {
            let ajj = F::abs(sm[j * SMALL_SMEM_STRIDE + j]);
            let mut omega1 = F::new(0.0);
            let mut r = j;
            let mut i = j + 1;
            while i < k {
                let v = F::abs(sm[j * SMALL_SMEM_STRIDE + i]);
                if v > omega1 {
                    omega1 = v;
                    r = i;
                }
                i += 1;
            }

            let mut max_col = ajj;
            if omega1 > max_col {
                max_col = omega1;
            }

            if max_col <= zero_tol {
                s_ctrl[0] = 0u32;
                s_ctrl[1] = j as u32;
                s_ctrl[2] = j as u32;
            } else if ajj >= alpha * omega1 && ajj > zero_tol {
                s_ctrl[0] = 1u32;
                s_ctrl[1] = j as u32;
                s_ctrl[2] = j as u32;
            } else {
                // Scan row/col r for largest off-diagonal entry omega_r.
                let arr = F::abs(sm[r * SMALL_SMEM_STRIDE + r]);
                let mut omega_r = F::new(0.0);
                let mut ii = j;
                while ii < k {
                    if ii != r {
                        let v = if ii > r {
                            F::abs(sm[r * SMALL_SMEM_STRIDE + ii])
                        } else {
                            F::abs(sm[ii * SMALL_SMEM_STRIDE + r])
                        };
                        if v > omega_r {
                            omega_r = v;
                        }
                    }
                    ii += 1;
                }

                if arr >= alpha * omega_r && arr > zero_tol {
                    // 1x1 pivot after swapping (j, r).
                    s_ctrl[0] = 1u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = r as u32;
                } else {
                    // 2x2 pivot on (j, r) -> swap (j+1, r).
                    s_ctrl[0] = 2u32;
                    s_ctrl[1] = (j + 1) as u32;
                    s_ctrl[2] = r as u32;
                }
            }
        }
        sync_cube();

        let mode = s_ctrl[0];
        let sw_a = s_ctrl[1] as usize;
        let sw_b = s_ctrl[2] as usize;

        if sw_a != sw_b {
            smem_sym_swap(&mut sm, &mut s_perm, sw_a, sw_b, k, tid);
            sync_cube();
        }

        if mode == 0u32 {
            if tid == 0 {
                let diag_orig = sm[j * SMALL_SMEM_STRIDE + j];
                if static_reg > F::new(0.0) {
                    let reg = if diag_orig < F::new(0.0) {
                        F::new(0.0) - static_reg
                    } else {
                        static_reg
                    };
                    s_d_diag[j] = reg;
                    s_d_sub[j] = F::new(0.0);
                    s_d_type[j] = 1u32;
                    if reg > F::new(0.0) {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                } else {
                    s_d_diag[j] = F::new(0.0);
                    s_d_sub[j] = F::new(0.0);
                    s_d_type[j] = 0u32;
                    s_ctrl[5] += 1u32;
                }
                sm[j * SMALL_SMEM_STRIDE + j] = F::new(1.0);
            }
            if tid > j && tid < k {
                sm[j * SMALL_SMEM_STRIDE + tid] = F::new(0.0);
            }
            sync_cube();
            j += 1;
        } else if mode == 1u32 {
            let d = sm[j * SMALL_SMEM_STRIDE + j];
            if tid == 0 {
                s_d_diag[j] = d;
                s_d_sub[j] = F::new(0.0);
                s_d_type[j] = 1u32;
                if d > F::new(0.0) {
                    s_ctrl[3] += 1u32;
                } else {
                    s_ctrl[4] += 1u32;
                }
                sm[j * SMALL_SMEM_STRIDE + j] = F::new(1.0);
            }
            if tid > j && tid < k {
                let w_i = sm[j * SMALL_SMEM_STRIDE + tid];
                let l_i = w_i / d;
                sm[j * SMALL_SMEM_STRIDE + tid] = l_i;
            }
            sync_cube();

            if tid > j && tid < k {
                let l_r = sm[j * SMALL_SMEM_STRIDE + tid];
                let w_r = l_r * d;
                let mut c = j + 1;
                while c <= tid {
                    let l_c = sm[j * SMALL_SMEM_STRIDE + c];
                    let pos = c * SMALL_SMEM_STRIDE + tid;
                    let cur = sm[pos];
                    sm[pos] = cur - w_r * l_c;
                    c += 1;
                }
            }
            sync_cube();
            j += 1;
        } else {
            // 2x2 pivot at (j, j+1).
            let a = sm[j * SMALL_SMEM_STRIDE + j];
            let b = sm[j * SMALL_SMEM_STRIDE + (j + 1)];
            let c_val = sm[(j + 1) * SMALL_SMEM_STRIDE + (j + 1)];
            let det = a * c_val - b * b;

            if tid == 0 {
                s_d_diag[j] = a;
                s_d_sub[j] = b;
                s_d_type[j] = 2u32;
                s_d_diag[j + 1] = c_val;
                s_d_sub[j + 1] = b;
                s_d_type[j + 1] = 3u32;
                // Inertia of 2x2 symmetric block [[a, b], [b, c]]:
                if det < F::new(0.0) {
                    s_ctrl[3] += 1u32;
                    s_ctrl[4] += 1u32;
                } else if det > F::new(0.0) {
                    if a + c_val > F::new(0.0) {
                        s_ctrl[3] += 2u32;
                    } else {
                        s_ctrl[4] += 2u32;
                    }
                } else if a + c_val > F::new(0.0) {
                    s_ctrl[3] += 1u32;
                    s_ctrl[5] += 1u32;
                } else if a + c_val < F::new(0.0) {
                    s_ctrl[4] += 1u32;
                    s_ctrl[5] += 1u32;
                } else {
                    s_ctrl[5] += 2u32;
                }
                sm[j * SMALL_SMEM_STRIDE + j] = F::new(1.0);
                sm[j * SMALL_SMEM_STRIDE + (j + 1)] = F::new(0.0);
                sm[(j + 1) * SMALL_SMEM_STRIDE + (j + 1)] = F::new(1.0);
            }

            let inv_det = F::new(1.0) / det;
            if tid > j + 1 && tid < k {
                let w0 = sm[j * SMALL_SMEM_STRIDE + tid];
                let w1 = sm[(j + 1) * SMALL_SMEM_STRIDE + tid];
                sm[j * SMALL_SMEM_STRIDE + tid] = (c_val * w0 - b * w1) * inv_det;
                sm[(j + 1) * SMALL_SMEM_STRIDE + tid] = (a * w1 - b * w0) * inv_det;
            }
            sync_cube();

            if tid > j + 1 && tid < k {
                let l0 = sm[j * SMALL_SMEM_STRIDE + tid];
                let l1 = sm[(j + 1) * SMALL_SMEM_STRIDE + tid];
                let w0 = a * l0 + b * l1;
                let w1 = b * l0 + c_val * l1;
                let mut col = j + 2;
                while col <= tid {
                    let lc0 = sm[j * SMALL_SMEM_STRIDE + col];
                    let lc1 = sm[(j + 1) * SMALL_SMEM_STRIDE + col];
                    let pos = col * SMALL_SMEM_STRIDE + tid;
                    let cur = sm[pos];
                    sm[pos] = cur - (w0 * lc0 + w1 * lc1);
                    col += 1;
                }
            }
            sync_cube();
            j += 2;
        }
    }

    // Write L_s, d_data, p_meta back to global memory and accumulate inertia.
    if tid < k {
        let gcol = col_start + tid;
        d_data[gcol * 2] = s_d_diag[tid];
        d_data[gcol * 2 + 1] = s_d_sub[tid];
        p_meta[gcol * 2] = s_d_type[tid];
        p_meta[gcol * 2 + 1] = s_perm[tid];

        let mut c = 0usize;
        while c <= tid {
            l_values[val_off + tid + c * nrows] = sm[c * SMALL_SMEM_STRIDE + tid];
            c += 1;
        }
    }
    if tid == 0 {
        if s_ctrl[3] > 0u32 {
            inertia[0].fetch_add(s_ctrl[3]);
        }
        if s_ctrl[4] > 0u32 {
            inertia[1].fetch_add(s_ctrl[4]);
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }
}

/// Global-memory helper: symmetric swap of `(a, b)` in a large `k x k` diagonal block of `l_values`.
#[cube]
fn global_sym_swap<F: Float>(
    l_values: &mut Array<F>,
    p_meta: &mut Array<u32>,
    val_off: usize,
    nrows: usize,
    col_start: usize,
    a: usize,
    b: usize,
    k: usize,
    tid: usize,
    nthreads: usize,
) {
    if tid == 0 {
        let pa = val_off + a + a * nrows;
        let pb = val_off + b + b * nrows;
        let da = l_values[pa];
        let db = l_values[pb];
        l_values[pa] = db;
        l_values[pb] = da;

        let p0 = p_meta[(col_start + a) * 2 + 1];
        let p1 = p_meta[(col_start + b) * 2 + 1];
        p_meta[(col_start + a) * 2 + 1] = p1;
        p_meta[(col_start + b) * 2 + 1] = p0;
    }
    let mut c = tid;
    while c < a {
        let pa = val_off + a + c * nrows;
        let pb = val_off + b + c * nrows;
        let la = l_values[pa];
        let lb = l_values[pb];
        l_values[pa] = lb;
        l_values[pb] = la;
        c += nthreads;
    }
    let mut i = a + 1 + tid;
    while i < b {
        let pa = val_off + i + a * nrows;
        let pb = val_off + b + i * nrows;
        let va = l_values[pa];
        let vb = l_values[pb];
        l_values[pa] = vb;
        l_values[pb] = va;
        i += nthreads;
    }
    let mut r = b + 1 + tid;
    while r < k {
        let pa = val_off + r + a * nrows;
        let pb = val_off + r + b * nrows;
        let va = l_values[pa];
        let vb = l_values[pb];
        l_values[pa] = vb;
        l_values[pb] = va;
        r += nthreads;
    }
}

/// Blocked Bunch–Kaufman (`lasyf`-style) panel factorization kernel for large supernodes (`k > 32`).
///
/// Factors columns `j0..j0+jb` (plus 1 straddling column `j0+jb` if column `j0+jb-1` selects a
/// `2x2` pivot, signaled via `bk_state[0] = 1` with **zero host synchronization**), writing
/// `L[:, j0..j0+jb]` into `l_values` and `W[:, 0..jb+1] = L * D` into `w_panel` (`k x 34`).
/// The caller then updates the entire trailing `(k - j0 - jb) x (k - j0 - jb)` submatrix using
/// BLAS-3 `gemm_submatrix` across all SMs.
///
/// Uses 6 storage buffers and ~3.4 KB shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn bk_lasyf_panel_kernel<F: Float + CubeElement>(
    l_values: &mut Array<F>,
    w_panel: &mut Array<F>,
    d_data: &mut Array<F>,
    p_meta: &mut Array<u32>,
    inertia: &mut Array<Atomic<u32>>,
    bk_state: &mut Array<u32>,
    col_start_u32: u32,
    k_u32: u32,
    nrows_u32: u32,
    val_off_u32: u32,
    j0_u32: u32,
    jb_u32: u32,
    alpha: F,
    zero_tol: F,
    static_reg: F,
) {
    let tid = UNIT_POS_X as usize;
    let nthreads = CUBE_DIM_X as usize;
    let col_start = col_start_u32 as usize;
    let k = k_u32 as usize;
    let nrows = nrows_u32 as usize;
    let val_off = val_off_u32 as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let scratch_col = BK_PANEL_NB + 1; // col 33

    let mut s_max_val = SharedMemory::<F>::new(WORKGROUP_SIZE as usize);
    let mut s_max_idx = SharedMemory::<u32>::new(WORKGROUP_SIZE as usize);
    let mut s_wrow = SharedMemory::<F>::new(BK_PANEL_COLS);
    let mut s_ctrl = SharedMemory::<u32>::new(8usize); // [mode, sw_a, sw_b, pos, neg, zero, need_r, c_start]

    // Initialize local permutation on first panel; otherwise read straddle skip flag.
    if j0 == 0 {
        let mut init_i = tid;
        while init_i < k {
            p_meta[(col_start + init_i) * 2 + 1] = init_i as u32;
            init_i += nthreads;
        }
        if tid == 0 {
            s_ctrl[7] = 0u32;
        }
    } else if tid == 0 {
        s_ctrl[7] = bk_state[0];
    }
    if tid < 7 {
        s_ctrl[tid] = 0u32;
    }
    sync_cube();

    let c_start = s_ctrl[7] as usize;

    // Zero skipped column 0 (if straddled from previous panel) and optional straddle column jb.
    if c_start == 1 {
        let mut zi = j0 + tid;
        while zi < k {
            w_panel[zi] = F::new(0.0);
            zi += nthreads;
        }
    }
    if j0 + jb < k {
        let jb_off = jb * k;
        let mut zi = j0 + tid;
        while zi < k {
            w_panel[jb_off + zi] = F::new(0.0);
            zi += nthreads;
        }
    }
    sync_cube();

    let mut c = c_start;
    while c < jb {
        let j = j0 + c;
        let wc_off = c * k;

        // 1a. Compute updated column j into w_panel[j..k, c] without modifying untouched l_values[j..k, j].
        if c > c_start {
            if tid >= c_start && tid < c {
                s_wrow[tid] = w_panel[j + tid * k];
            }
        }
        sync_cube();

        let mut i = j + tid;
        while i < k {
            let mut val = l_values[val_off + i + j * nrows];
            let mut p = c_start;
            while p < c {
                val -= l_values[val_off + i + (j0 + p) * nrows] * s_wrow[p];
                p += 1;
            }
            w_panel[wc_off + i] = val;
            i += nthreads;
        }
        sync_cube();

        // 1b. Parallel max-abs search for (omega1, r) in rows j+1..k of updated column j.
        let mut best_v = F::new(-1.0);
        let mut best_r = j as u32;
        let mut ir = j + 1 + tid;
        while ir < k {
            let v = F::abs(w_panel[wc_off + ir]);
            if v > best_v || (v == best_v && (ir as u32) < best_r) {
                best_v = v;
                best_r = ir as u32;
            }
            ir += nthreads;
        }
        s_max_val[tid] = best_v;
        s_max_idx[tid] = best_r;
        sync_cube();

        let mut stride = (CUBE_DIM_X as usize) >> 1;
        while stride > 0 {
            if tid < stride {
                let va = s_max_val[tid];
                let ia = s_max_idx[tid];
                let vb = s_max_val[tid + stride];
                let ib = s_max_idx[tid + stride];
                if vb > va || (vb == va && ib < ia) {
                    s_max_val[tid] = vb;
                    s_max_idx[tid] = ib;
                }
            }
            sync_cube();
            stride >>= 1;
        }

        if tid == 0 {
            let ajj = F::abs(w_panel[wc_off + j]);
            let omega1 = if j + 1 < k { s_max_val[0] } else { F::new(0.0) };
            let r_idx = if j + 1 < k { s_max_idx[0] } else { j as u32 };
            let max_col = if omega1 > ajj { omega1 } else { ajj };
            if max_col <= zero_tol {
                s_ctrl[0] = 0u32;
                s_ctrl[1] = j as u32;
                s_ctrl[2] = j as u32;
                s_ctrl[6] = 0u32;
            } else if ajj >= alpha * omega1 && ajj > zero_tol {
                s_ctrl[0] = 1u32;
                s_ctrl[1] = j as u32;
                s_ctrl[2] = j as u32;
                s_ctrl[6] = 0u32;
            } else {
                s_ctrl[2] = r_idx;
                s_ctrl[6] = 1u32;
            }
        }
        sync_cube();

        // 1c. If needed, compute updated column r into w_panel[j..k, scratch_col] and find omega_r.
        if s_ctrl[6] == 1u32 {
            let r = s_ctrl[2] as usize;
            if c > c_start {
                if tid >= c_start && tid < c {
                    s_wrow[tid] = w_panel[r + tid * k];
                }
            }
            sync_cube();

            let sc_off = scratch_col * k;
            let mut best_vr = F::new(0.0);
            let mut ii = j + tid;
            while ii < k {
                let mut val = if ii >= r {
                    l_values[val_off + ii + r * nrows]
                } else {
                    l_values[val_off + r + ii * nrows]
                };
                let mut p = c_start;
                while p < c {
                    val -= l_values[val_off + ii + (j0 + p) * nrows] * s_wrow[p];
                    p += 1;
                }
                w_panel[sc_off + ii] = val;
                if ii != r {
                    let av = F::abs(val);
                    if av > best_vr {
                        best_vr = av;
                    }
                }
                ii += nthreads;
            }
            s_max_val[tid] = best_vr;
            sync_cube();

            let mut s2 = (CUBE_DIM_X as usize) >> 1;
            while s2 > 0 {
                if tid < s2 {
                    let va = s_max_val[tid];
                    let vb = s_max_val[tid + s2];
                    if vb > va {
                        s_max_val[tid] = vb;
                    }
                }
                sync_cube();
                s2 >>= 1;
            }

            if tid == 0 {
                let arr = F::abs(w_panel[sc_off + r]);
                let omega_r = s_max_val[0];
                if arr >= alpha * omega_r && arr > zero_tol {
                    s_ctrl[0] = 1u32;
                    s_ctrl[1] = j as u32;
                    s_ctrl[2] = r as u32;
                } else {
                    s_ctrl[0] = 2u32;
                    s_ctrl[1] = (j + 1) as u32;
                    s_ctrl[2] = r as u32;
                }
            }
            sync_cube();
        }

        let mode = s_ctrl[0];
        let sw_a = s_ctrl[1] as usize;
        let sw_b = s_ctrl[2] as usize;

        // 1d. Symmetric swap (sw_a, sw_b) in untouched l_values, prior factored L, and w_panel.
        if sw_a != sw_b {
            global_sym_swap(
                l_values, p_meta, val_off, nrows, col_start, sw_a, sw_b, k, tid, nthreads,
            );
            // Swap rows sw_a and sw_b in w_panel columns c_start..c (and col c if mode == 2).
            let w_end = if mode == 2u32 { c + 1 } else { c };
            if tid >= c_start && tid < w_end {
                let po = tid * k;
                let wa = w_panel[po + sw_a];
                let wb = w_panel[po + sw_b];
                w_panel[po + sw_a] = wb;
                w_panel[po + sw_b] = wa;
            }
            sync_cube();
        }

        if mode == 0u32 {
            if tid == 0 {
                let diag_orig = w_panel[wc_off + j];
                let gcol = col_start + j;
                if static_reg > F::new(0.0) {
                    let reg = if diag_orig < F::new(0.0) {
                        F::new(0.0) - static_reg
                    } else {
                        static_reg
                    };
                    d_data[gcol * 2] = reg;
                    d_data[gcol * 2 + 1] = F::new(0.0);
                    p_meta[gcol * 2] = 1u32;
                    if reg > F::new(0.0) {
                        s_ctrl[3] += 1u32;
                    } else {
                        s_ctrl[4] += 1u32;
                    }
                } else {
                    d_data[gcol * 2] = F::new(0.0);
                    d_data[gcol * 2 + 1] = F::new(0.0);
                    p_meta[gcol * 2] = 0u32;
                    s_ctrl[5] += 1u32;
                }
                l_values[val_off + j + j * nrows] = F::new(1.0);
                w_panel[wc_off + j] = F::new(0.0);
            }
            let mut r0 = j + 1 + tid;
            while r0 < k {
                l_values[val_off + r0 + j * nrows] = F::new(0.0);
                w_panel[wc_off + r0] = F::new(0.0);
                r0 += nthreads;
            }
            sync_cube();
            c += 1;
        } else if mode == 1u32 {
            // If swapped (j, r), copy updated col r (with j <-> r swapped) from scratch_col into col c.
            if sw_a != sw_b {
                let sc_off = scratch_col * k;
                let mut ri = j + tid;
                while ri < k {
                    let src_i = if ri == j {
                        sw_b
                    } else if ri == sw_b {
                        j
                    } else {
                        ri
                    };
                    w_panel[wc_off + ri] = w_panel[sc_off + src_i];
                    ri += nthreads;
                }
                sync_cube();
            }

            let d = w_panel[wc_off + j];
            let inv_d = F::new(1.0) / d;
            if tid == 0 {
                let gcol = col_start + j;
                d_data[gcol * 2] = d;
                d_data[gcol * 2 + 1] = F::new(0.0);
                p_meta[gcol * 2] = 1u32;
                if d > F::new(0.0) {
                    s_ctrl[3] += 1u32;
                } else {
                    s_ctrl[4] += 1u32;
                }
                l_values[val_off + j + j * nrows] = F::new(1.0);
            }
            let mut ri = j + 1 + tid;
            while ri < k {
                l_values[val_off + ri + j * nrows] = w_panel[wc_off + ri] * inv_d;
                ri += nthreads;
            }
            sync_cube();
            c += 1;
        } else {
            // 2x2 pivot on (j, j+1): copy updated col r (with j+1 <-> r swapped) into col c+1.
            let wc1_off = (c + 1) * k;
            let sc_off = scratch_col * k;
            let mut ri = j + tid;
            while ri < k {
                let src_i = if ri == j + 1 {
                    sw_b
                } else if ri == sw_b {
                    j + 1
                } else {
                    ri
                };
                w_panel[wc1_off + ri] = w_panel[sc_off + src_i];
                ri += nthreads;
            }
            sync_cube();

            let a = w_panel[wc_off + j];
            let b = w_panel[wc_off + (j + 1)];
            let c_val = w_panel[wc1_off + (j + 1)];
            let det = a * c_val - b * b;
            let inv_det = F::new(1.0) / det;

            if tid == 0 {
                let g0 = col_start + j;
                let g1 = col_start + j + 1;
                d_data[g0 * 2] = a;
                d_data[g0 * 2 + 1] = b;
                p_meta[g0 * 2] = 2u32;
                d_data[g1 * 2] = c_val;
                d_data[g1 * 2 + 1] = b;
                p_meta[g1 * 2] = 3u32;
                if det < F::new(0.0) {
                    s_ctrl[3] += 1u32;
                    s_ctrl[4] += 1u32;
                } else if det > F::new(0.0) {
                    if a + c_val > F::new(0.0) {
                        s_ctrl[3] += 2u32;
                    } else {
                        s_ctrl[4] += 2u32;
                    }
                } else if a + c_val > F::new(0.0) {
                    s_ctrl[3] += 1u32;
                    s_ctrl[5] += 1u32;
                } else if a + c_val < F::new(0.0) {
                    s_ctrl[4] += 1u32;
                    s_ctrl[5] += 1u32;
                } else {
                    s_ctrl[5] += 2u32;
                }
                l_values[val_off + j + j * nrows] = F::new(1.0);
                l_values[val_off + (j + 1) + j * nrows] = F::new(0.0);
                l_values[val_off + (j + 1) + (j + 1) * nrows] = F::new(1.0);
            }

            let mut r2 = j + 2 + tid;
            while r2 < k {
                let w0 = w_panel[wc_off + r2];
                let w1 = w_panel[wc1_off + r2];
                l_values[val_off + r2 + j * nrows] = (c_val * w0 - b * w1) * inv_det;
                l_values[val_off + r2 + (j + 1) * nrows] = (a * w1 - b * w0) * inv_det;
                r2 += nthreads;
            }
            sync_cube();
            c += 2;
        }
    }

    // Record straddle flag for next panel and zero row j0+jb of w_panel if straddled so trailing
    // GEMM leaves already-factored column j0+jb untouched.
    if c > jb {
        if tid <= jb {
            w_panel[(j0 + jb) + tid * k] = F::new(0.0);
        }
        if tid == 0 {
            bk_state[0] = 1u32;
        }
    } else if tid == 0 {
        bk_state[0] = 0u32;
    }

    if tid == 0 {
        if s_ctrl[3] > 0u32 {
            inertia[0].fetch_add(s_ctrl[3]);
        }
        if s_ctrl[4] > 0u32 {
            inertia[1].fetch_add(s_ctrl[4]);
        }
        if s_ctrl[5] > 0u32 {
            inertia[2].fetch_add(s_ctrl[5]);
        }
    }
}

/// Fused small-supernode (`ncols <= 32`) off-diagonal solve:
/// 1. Permute columns of `F_10` by `local_perm` into `W_10` (`w_values`).
/// 2. Solve unit-lower `W_10 <- W_10 * L_s^{-T}` with `L_s` hot in SMEM.
/// 3. Write `L_10 = W_10 * D_s^{-1}` back to `l_values` and keep `W_10` in `w_values`.
///
/// Uses 7 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_snode_offdiag_small_kernel<F: Float>(
    l_values: &mut Array<F>,
    w_values: &mut Array<F>,
    d_data: &Array<F>,
    p_meta: &Array<u32>,
    snode_meta: &Array<u32>,
    snode_w_off: &Array<u32>,
    snode_ids: &Array<u32>,
    count: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= count as usize {
        terminate!();
    }
    let s = snode_ids[idx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let m_off = nrows - k;
    if m_off == 0 {
        terminate!();
    }
    let w_off = snode_w_off[s] as usize;

    let tid = UNIT_POS_X as usize;
    let mut s_l = SharedMemory::<F>::new(SMALL_SNODE_COLS * SMALL_SMEM_STRIDE);
    let mut s_perm = SharedMemory::<u32>::new(SMALL_SNODE_COLS);
    let mut s_dtype = SharedMemory::<u32>::new(SMALL_SNODE_COLS);
    let mut s_da = SharedMemory::<F>::new(SMALL_SNODE_COLS);
    let mut s_db = SharedMemory::<F>::new(SMALL_SNODE_COLS);

    if tid < k {
        let gcol = col_start + tid;
        s_dtype[tid] = p_meta[gcol * 2];
        s_perm[tid] = p_meta[gcol * 2 + 1];
        s_da[tid] = d_data[gcol * 2];
        s_db[tid] = d_data[gcol * 2 + 1];
        let mut c = 0usize;
        while c <= tid {
            s_l[c * SMALL_SMEM_STRIDE + tid] = l_values[val_off + tid + c * nrows];
            c += 1;
        }
    }
    sync_cube();

    // Process m_off rows in parallel (tid processes rows r = tid, tid+32, ...).
    let mut r = tid;
    while r < m_off {
        // Load permuted row of F_10 into w_values first, then run unit-lower forward sub on L_s^T.
        let mut j = 0usize;
        while j < k {
            let orig_c = s_perm[j] as usize;
            let mut acc = l_values[val_off + (k + r) + orig_c * nrows];
            let mut c = 0usize;
            while c < j {
                acc -= w_values[w_off + r + c * m_off] * s_l[c * SMALL_SMEM_STRIDE + j];
                c += 1;
            }
            w_values[w_off + r + j * m_off] = acc;
            j += 1;
        }
        r += SMALL_SNODE_COLS;
    }
    sync_cube();

    // Write L_10 = W_10 * D_s^{-1} back to l_values (safe after sync_cube because all orig F_10 read).
    let mut r2 = tid;
    while r2 < m_off {
        let mut j = 0usize;
        while j < k {
            let dt = s_dtype[j];
            if dt == 1u32 {
                let d = s_da[j];
                l_values[val_off + (k + r2) + j * nrows] = w_values[w_off + r2 + j * m_off] / d;
                j += 1;
            } else if dt == 2u32 {
                let a = s_da[j];
                let b = s_db[j];
                let c_val = s_da[j + 1];
                let inv_det = F::new(1.0) / (a * c_val - b * b);
                let w0 = w_values[w_off + r2 + j * m_off];
                let w1 = w_values[w_off + r2 + (j + 1) * m_off];
                l_values[val_off + (k + r2) + j * nrows] = (c_val * w0 - b * w1) * inv_det;
                l_values[val_off + (k + r2) + (j + 1) * nrows] = (a * w1 - b * w0) * inv_det;
                j += 2;
            } else {
                l_values[val_off + (k + r2) + j * nrows] = F::new(0.0);
                j += 1;
            }
        }
        r2 += SMALL_SNODE_COLS;
    }
}

/// Permute columns of `F_10` (`m_off x k`) into `W_10` (`m_off x k`) for a large supernode.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn permute_panel_to_w_kernel<F: Float>(
    l_values: &Array<F>,
    w_values: &mut Array<F>,
    p_meta: &Array<u32>,
    val_off_u32: u32,
    w_off_u32: u32,
    col_start_u32: u32,
    k_u32: u32,
    nrows_u32: u32,
) {
    let k = k_u32 as usize;
    let nrows = nrows_u32 as usize;
    let m_off = nrows - k;
    let total = m_off * k;
    let val_off = val_off_u32 as usize;
    let w_off = w_off_u32 as usize;
    let col_start = col_start_u32 as usize;

    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while idx < total {
        let j = idx / m_off;
        let r = idx - j * m_off;
        let orig_c = p_meta[(col_start + j) * 2 + 1] as usize;
        w_values[w_off + r + j * m_off] = l_values[val_off + (k + r) + orig_c * nrows];
        idx += stride;
    }
}

/// Compute `L_10 = W_10 * D_s^{-1}` for a large supernode after `W_10 <- W_10 * L_s^{-T}`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scale_w_to_l10_kernel<F: Float>(
    w_values: &Array<F>,
    l_values: &mut Array<F>,
    d_data: &Array<F>,
    p_meta: &Array<u32>,
    val_off_u32: u32,
    w_off_u32: u32,
    col_start_u32: u32,
    k_u32: u32,
    nrows_u32: u32,
) {
    let k = k_u32 as usize;
    let nrows = nrows_u32 as usize;
    let m_off = nrows - k;
    let val_off = val_off_u32 as usize;
    let w_off = w_off_u32 as usize;
    let col_start = col_start_u32 as usize;

    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    while r < m_off {
        let mut j = 0usize;
        while j < k {
            let g0 = col_start + j;
            let dt = p_meta[g0 * 2];
            if dt == 1u32 {
                let d = d_data[g0 * 2];
                l_values[val_off + (k + r) + j * nrows] = w_values[w_off + r + j * m_off] / d;
                j += 1;
            } else if dt == 2u32 {
                let g1 = col_start + j + 1;
                let a = d_data[g0 * 2];
                let b = d_data[g0 * 2 + 1];
                let c_val = d_data[g1 * 2];
                let inv_det = F::new(1.0) / (a * c_val - b * b);
                let w0 = w_values[w_off + r + j * m_off];
                let w1 = w_values[w_off + r + (j + 1) * m_off];
                l_values[val_off + (k + r) + j * nrows] = (c_val * w0 - b * w1) * inv_det;
                l_values[val_off + (k + r) + (j + 1) * nrows] = (a * w1 - b * w0) * inv_det;
                j += 2;
            } else {
                l_values[val_off + (k + r) + j * nrows] = F::new(0.0);
                j += 1;
            }
        }
        r += stride;
    }
}

/// Batched lower-triangular Schur complement update `U <- U - L_10 * W_10^T` in `16x16` tiles for
/// supernodes with `m_off <= BATCHED_SCHUR_MAX_MOFF` (6 storage buffers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batched_ldlt_schur_16_kernel<F: Float>(
    l_values: &Array<F>,
    w_values: &Array<F>,
    cb: &mut Array<F>,
    snode_meta: &Array<u32>,
    snode_w_off: &Array<u32>,
    tiles: &Array<u32>, // [s, bi, bj]
    num_tiles: u32,
) {
    let tidx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if tidx >= num_tiles as usize {
        terminate!();
    }
    let s = tiles[tidx * 3] as usize;
    let i0 = (tiles[tidx * 3 + 1] as usize) * 16;
    let j0 = (tiles[tidx * 3 + 2] as usize) * 16;

    let base = s * 8;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let cb_off = snode_meta[base + 4] as usize;
    let m_off = nrows - k;
    let w_off = snode_w_off[s] as usize;

    let tx = UNIT_POS_X as usize; // 0..16 (row)
    let ty = UNIT_POS_Y as usize; // 0..16 (col)
    let r = i0 + tx;
    let c = j0 + ty;

    let mut sa = SharedMemory::<F>::new(16usize * 17usize);
    let mut sb = SharedMemory::<F>::new(16usize * 17usize);

    let mut acc = F::new(0.0);
    let mut kk = 0usize;
    while kk < k {
        if r < m_off && kk + ty < k {
            sa[ty * 17 + tx] = l_values[val_off + (k + r) + (kk + ty) * nrows];
        } else {
            sa[ty * 17 + tx] = F::new(0.0);
        }
        if j0 + tx < m_off && kk + ty < k {
            sb[ty * 17 + tx] = w_values[w_off + (j0 + tx) + (kk + ty) * m_off];
        } else {
            sb[ty * 17 + tx] = F::new(0.0);
        }
        sync_cube();

        let mut p = 0usize;
        let mut p_lim = k - kk;
        if p_lim > 16 {
            p_lim = 16;
        }
        while p < p_lim {
            acc += sa[p * 17 + tx] * sb[p * 17 + ty];
            p += 1;
        }
        sync_cube();
        kk += 16;
    }

    if r < m_off && c < m_off && r >= c {
        cb[cb_off + r + c * m_off] -= acc;
    }
}

// ============================================================================
// Solve Kernels (Permute, Forward L, Diagonal D, Backward L^T, Unpermute)
// ============================================================================

#[cube(launch_unchecked)]
fn permute_vec_kernel<F: Float>(
    src: &Array<F>,
    perm: &Array<u32>,
    dst: &mut Array<F>,
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        dst[i] = src[perm[i] as usize];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn unpermute_vec_kernel<F: Float>(
    src: &Array<F>,
    inv_perm: &Array<u32>,
    dst: &mut Array<F>,
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        dst[i] = src[inv_perm[i] as usize];
        i += stride;
    }
}

/// Forward solve for small supernodes (`k <= 32`, 1 CTA of 32 threads per supernode) with `z_1`
/// kept 100% in shared memory during the triangular solve and off-diagonal GEMV.
///
/// Uses 7 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ldlt_fwd_snode_small_kernel<F: Float>(
    l_values: &Array<F>,
    p_meta: &Array<u32>,
    y_work: &Array<F>,
    z_buf: &mut Array<F>,
    fwd_work: &mut Array<F>,
    snode_meta: &Array<u32>,
    level_snodes: &Array<u32>,
    num_snodes: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let s = level_snodes[idx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let fwd_off = snode_meta[base + 7] as usize;
    let m_off = nrows - k;

    let tid = UNIT_POS_X as usize;
    let mut s_z = SharedMemory::<F>::new(SMALL_SNODE_COLS);

    if tid < k {
        let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
        s_z[tid] = y_work[col_start + orig];
    }
    sync_cube();

    let mut c = 0usize;
    while c < k {
        let zc = s_z[c];
        if tid > c && tid < k {
            s_z[tid] -= l_values[val_off + tid + c * nrows] * zc;
        }
        sync_cube();
        c += 1;
    }

    if tid < k {
        z_buf[col_start + tid] = s_z[tid];
    }

    let mut r = tid;
    while r < m_off {
        let mut acc = F::new(0.0);
        let mut col = 0usize;
        while col < k {
            acc += l_values[val_off + (k + r) + col * nrows] * s_z[col];
            col += 1;
        }
        fwd_work[fwd_off + r] = acc;
        r += 32;
    }
}

#[cube(launch_unchecked)]
fn ldlt_permute_sub_kernel<F: Float>(
    y_work: &Array<F>,
    p_meta: &Array<u32>,
    z_buf: &mut Array<F>,
    col_start_u32: u32,
    k_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let col_start = col_start_u32 as usize;
    let k = k_u32 as usize;
    while i < k {
        let orig = p_meta[(col_start + i) * 2 + 1] as usize;
        z_buf[col_start + i] = y_work[col_start + orig];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn ldlt_unpermute_sub_kernel<F: Float>(
    w_buf: &Array<F>,
    p_meta: &Array<u32>,
    x_perm: &mut Array<F>,
    col_start_u32: u32,
    k_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let col_start = col_start_u32 as usize;
    let k = k_u32 as usize;
    while i < k {
        let orig = p_meta[(col_start + i) * 2 + 1] as usize;
        x_perm[col_start + orig] = w_buf[col_start + i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn ldlt_gather_anc_kernel<F: Float>(
    x_perm: &Array<F>,
    snode_rows: &Array<u32>,
    dst: &mut Array<F>,
    row_off_u32: u32,
    m_off_u32: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let row_off = row_off_u32 as usize;
    let m_off = m_off_u32 as usize;
    while r < m_off {
        let g_row = snode_rows[row_off + r] as usize;
        dst[r] = x_perm[g_row];
        r += stride;
    }
}

#[cube(launch_unchecked)]
fn ldlt_fwd_gather_sub_kernel<F: Float>(
    fwd_work: &Array<F>,
    target_rows: &Array<u32>,
    row_ptr: &Array<u32>,
    src_indices: &Array<u32>,
    y_work: &mut Array<F>,
    num_targets: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = num_targets as usize;
    while i < limit {
        let row = target_rows[i] as usize;
        let s = row_ptr[i] as usize;
        let e = row_ptr[i + 1] as usize;
        let mut sum = F::new(0.0);
        let mut p = s;
        while p < e {
            sum += fwd_work[src_indices[p] as usize];
            p += 1;
        }
        y_work[row] -= sum;
        i += stride;
    }
}

/// Block-diagonal solve `D * w = z` in one parallel launch over all `n` entries.
#[cube(launch_unchecked)]
fn ldlt_diag_solve_kernel<F: Float>(
    d_data: &Array<F>,
    p_meta: &Array<u32>,
    z_buf: &Array<F>,
    w_buf: &mut Array<F>,
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = n as usize;
    while i < limit {
        let dt = p_meta[i * 2];
        if dt == 1u32 {
            w_buf[i] = z_buf[i] / d_data[i * 2];
        } else if dt == 2u32 {
            let a = d_data[i * 2];
            let b = d_data[i * 2 + 1];
            let c_val = d_data[(i + 1) * 2];
            let inv_det = F::new(1.0) / (a * c_val - b * b);
            let z0 = z_buf[i];
            let z1 = z_buf[i + 1];
            w_buf[i] = (c_val * z0 - b * z1) * inv_det;
            w_buf[i + 1] = (a * z1 - b * z0) * inv_det;
        } else if dt == 0u32 {
            w_buf[i] = F::new(0.0);
        }
        // dt == 3u32 is written by its partner i - 1 (dt == 2u32).
        i += stride;
    }
}

/// Backward solve for small supernodes (`k <= 32`, 1 CTA of 32 threads per supernode) with `w_1`
/// kept 100% in shared memory and ancestor `x` tiled cooperatively in chunks of 32.
///
/// Uses 7 storage buffers.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ldlt_bwd_snode_small_kernel<F: Float>(
    l_values: &Array<F>,
    p_meta: &Array<u32>,
    snode_rows: &Array<u32>,
    w_buf: &mut Array<F>,
    x_perm: &mut Array<F>,
    snode_meta: &Array<u32>,
    level_snodes: &Array<u32>,
    num_snodes: u32,
) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    if idx >= num_snodes as usize {
        terminate!();
    }
    let s = level_snodes[idx] as usize;
    let base = s * 8;
    let col_start = snode_meta[base] as usize;
    let k = snode_meta[base + 1] as usize;
    let nrows = snode_meta[base + 2] as usize;
    let val_off = snode_meta[base + 3] as usize;
    let row_off = snode_meta[base + 5] as usize;
    let m_off = nrows - k;

    let tid = UNIT_POS_X as usize;
    let mut s_w = SharedMemory::<F>::new(SMALL_SNODE_COLS);
    let mut s_x = SharedMemory::<F>::new(SMALL_SNODE_COLS);

    let mut acc = if tid < k { w_buf[col_start + tid] } else { F::new(0.0) };

    // Cooperative tiled gather of ancestor x_perm into s_x in chunks of 32.
    let mut r0 = 0usize;
    while r0 < m_off {
        let rr = r0 + tid;
        if rr < m_off {
            let g_row = snode_rows[row_off + k + rr] as usize;
            s_x[tid] = x_perm[g_row];
        }
        sync_cube();
        if tid < k {
            let mut r_end = m_off - r0;
            if r_end > 32 {
                r_end = 32;
            }
            let col_off = val_off + (k + r0) + tid * nrows;
            let mut dr = 0usize;
            while dr < r_end {
                acc -= l_values[col_off + dr] * s_x[dr];
                dr += 1;
            }
        }
        sync_cube();
        r0 += 32;
    }

    if tid < k {
        s_w[tid] = acc;
    }
    sync_cube();

    // Unit-upper back-substitution L_s^T v_1 = w_1 in SMEM.
    let mut c = k;
    while c > 0 {
        c -= 1;
        let vc = s_w[c];
        if tid < c {
            s_w[tid] -= l_values[val_off + c + tid * nrows] * vc;
        }
        sync_cube();
    }

    if tid < k {
        let orig = p_meta[(col_start + tid) * 2 + 1] as usize;
        x_perm[col_start + orig] = s_w[tid];
    }
}

// ============================================================================
// Level Execution Plan & SparseLdlt Struct
// ============================================================================

struct ParentExtendPlan {
    parent_meta: Handle,
    child_ids: Handle,
    num_parents: usize,
    num_children: usize,
}

struct LdltLevelPlan {
    zero_chunks: Option<(Handle, usize)>,
    extend_small: Option<ParentExtendPlan>,
    extend_large_batches: Vec<(Handle, usize)>,
    bk_small: Option<(Handle, usize)>,
    bk_large: Vec<usize>,
    offdiag_small: Option<(Handle, usize)>,
    offdiag_large: Vec<(usize, usize)>, // (snode_id, w_off)
    schur_batched: Option<(Handle, usize)>,
    schur_large: Vec<(usize, usize)>, // (snode_id, w_off)
    solve_small_snodes: Option<(Handle, usize)>,
    solve_large_snodes: Vec<usize>,
    fwd_target_rows: Handle,
    fwd_row_ptr: Handle,
    fwd_src_indices: Handle,
    fwd_num_targets: usize,
}

/// GPU supernodal / multifrontal sparse symmetric indefinite $L D L^T$ direct solver.
pub struct SparseLdlt<R: Runtime, F: Float + CubeElement> {
    symbolic: SymbolicCholesky,
    config: LdltConfig,
    // Static symbolic tables on device.
    perm_dev: Handle,
    inv_perm_dev: Handle,
    snode_meta: Handle,
    snode_w_off: Handle,
    snode_rows: Handle,
    child_rel_maps: Handle,
    a_to_l_src: Handle,
    a_to_l_dst: Handle,
    a_to_l_count: usize,
    levels: Vec<LdltLevelPlan>,
    // Pre-allocated numeric buffers (reused with zero allocs across factorize/solve).
    l_values: Handle,
    w_values: Handle,
    w_total_elems: usize,
    bk_w_buf: Handle,
    bk_w_elems: usize,
    bk_state: Handle,
    cb_workspace: Handle,
    d_data: Handle,
    p_meta: Handle,
    y_work: Handle,
    z_buf: Handle,
    w_buf: Handle,
    fwd_work: Handle,
    last_inertia: Inertia,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> SparseLdlt<R, F> {
    /// Run CPU symbolic analysis (with default [`LdltConfig`]) and allocate all GPU buffers.
    pub fn analyze(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
    ) -> Result<Self> {
        Self::analyze_with_config(client, n, row_ptr, col_ind, ordering, LdltConfig::default())
    }

    /// Run CPU symbolic analysis with explicit [`LdltConfig`] and allocate all GPU buffers.
    pub fn analyze_with_config(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        ordering: Ordering,
        config: LdltConfig,
    ) -> Result<Self> {
        let symbolic =
            SymbolicCholesky::analyze_with_config(n, row_ptr, col_ind, ordering, config.supernode)?;
        Ok(Self::from_symbolic(client, symbolic, config))
    }

    /// Construct a GPU [`SparseLdlt`] solver from a precomputed [`SymbolicCholesky`].
    pub fn from_symbolic(
        client: &ComputeClient<R>,
        symbolic: SymbolicCholesky,
        config: LdltConfig,
    ) -> Self {
        let n = symbolic.n;
        let num_snodes = symbolic.snodes.len();

        let perm_u32: Vec<u32> = symbolic.perm.iter().map(|&p| p as u32).collect();
        let inv_perm_u32: Vec<u32> = symbolic.inv_perm.iter().map(|&p| p as u32).collect();
        let perm_dev = upload_u32_slice(client, &perm_u32);
        let inv_perm_dev = upload_u32_slice(client, &inv_perm_u32);

        let mut meta_flat = Vec::with_capacity(num_snodes * 8);
        for sm in &symbolic.snodes {
            meta_flat.push(sm.col_start as u32);
            meta_flat.push(sm.ncols as u32);
            meta_flat.push(sm.nrows as u32);
            meta_flat.push(sm.val_offset as u32);
            meta_flat.push(sm.cb_offset as u32);
            meta_flat.push(sm.row_offset as u32);
            meta_flat.push(sm.rel_map_offset as u32);
            meta_flat.push(sm.fwd_work_offset as u32);
        }
        let snode_meta = upload_u32_slice(client, &meta_flat);
        let snode_rows = upload_u32_slice(client, &symbolic.snode_rows_flat);
        let child_rel_maps = upload_u32_slice(client, &symbolic.child_rel_maps_flat);

        // Per-level W_10 offsets (reusable across levels!).
        let mut snode_w_off_vec = vec![0u32; num_snodes];
        let mut max_level_w = 0usize;
        for level_s in &symbolic.level_snodes {
            let mut off = 0usize;
            for &s in level_s {
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                snode_w_off_vec[s] = off as u32;
                off += m_off * sm.ncols;
            }
            max_level_w = max_level_w.max(off);
        }
        let snode_w_off = upload_u32_slice(client, &snode_w_off_vec);

        let a_to_l_count = symbolic.a_to_l_src.len();
        let a_to_l_src = upload_u32_slice(client, &symbolic.a_to_l_src);
        let a_to_l_dst = upload_u32_slice(client, &symbolic.a_to_l_dst);

        let mut levels = Vec::with_capacity(symbolic.level_snodes.len());
        for lvl_idx in 0..symbolic.level_snodes.len() {
            let snodes_in_lvl = &symbolic.level_snodes[lvl_idx];

            // Coalesce contribution-block zero ranges.
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for &s in snodes_in_lvl {
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                if m_off > 0 {
                    ranges.push((sm.cb_offset, sm.cb_offset + m_off * m_off));
                }
            }
            ranges.sort_unstable();
            let mut chunks_u32 = Vec::new();
            for (start, end) in ranges {
                let mut cur = start;
                while cur < end {
                    let len = (end - cur).min(ZERO_CHUNK_ELEMS);
                    chunks_u32.push(cur as u32);
                    chunks_u32.push(len as u32);
                    cur += len;
                }
            }
            let zero_chunks = if chunks_u32.is_empty() {
                None
            } else {
                let cnt = chunks_u32.len() / 2;
                Some((upload_u32_slice(client, &chunks_u32), cnt))
            };

            // Partition extend-add into small parent-centric vs tiled large rank batches.
            let mut small_by_parent: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            let mut extend_large_batches = Vec::new();
            for batch in &symbolic.level_extend_batches[lvl_idx] {
                let mut large_tiles = Vec::new();
                for (&c_u32, &p_u32) in batch.children.iter().zip(batch.parents.iter()) {
                    let c = c_u32 as usize;
                    let p = p_u32 as usize;
                    let cm = &symbolic.snodes[c];
                    let c_moff = cm.nrows - cm.ncols;
                    if c_moff == 0 {
                        continue;
                    }
                    if c_moff <= SMALL_CB_MOFF {
                        small_by_parent.entry(p).or_default().push(c_u32);
                    } else {
                        let nb = c_moff.div_ceil(16);
                        for bi in 0..nb {
                            for bj in 0..=bi {
                                large_tiles.push(c_u32);
                                large_tiles.push(p_u32);
                                large_tiles.push((bi * 16) as u32);
                                large_tiles.push((bj * 16) as u32);
                            }
                        }
                    }
                }
                if !large_tiles.is_empty() {
                    let nt = large_tiles.len() / 4;
                    extend_large_batches.push((upload_u32_slice(client, &large_tiles), nt));
                }
            }
            let extend_small = if small_by_parent.is_empty() {
                None
            } else {
                let mut p_meta_vec = Vec::with_capacity(small_by_parent.len() * 3);
                let mut c_ids_vec = Vec::new();
                for (p, children) in small_by_parent {
                    p_meta_vec.push(p as u32);
                    p_meta_vec.push(c_ids_vec.len() as u32);
                    p_meta_vec.push(children.len() as u32);
                    c_ids_vec.extend_from_slice(&children);
                }
                let np = p_meta_vec.len() / 3;
                let nc = c_ids_vec.len();
                Some(ParentExtendPlan {
                    parent_meta: upload_u32_slice(client, &p_meta_vec),
                    child_ids: upload_u32_slice(client, &c_ids_vec),
                    num_parents: np,
                    num_children: nc,
                })
            };

            let mut bk_small_ids = Vec::new();
            let mut bk_large = Vec::new();
            let mut offdiag_small_ids = Vec::new();
            let mut offdiag_large = Vec::new();
            let mut schur_tiles = Vec::new();
            let mut schur_large = Vec::new();
            let mut solve_small_ids = Vec::new();
            let mut solve_large = Vec::new();

            for &s in snodes_in_lvl {
                let sm = &symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                let w_off = snode_w_off_vec[s] as usize;
                if sm.ncols <= SMALL_SNODE_COLS {
                    bk_small_ids.push(s as u32);
                    solve_small_ids.push(s as u32);
                    if m_off > 0 {
                        offdiag_small_ids.push(s as u32);
                    }
                } else {
                    bk_large.push(s);
                    solve_large.push(s);
                    if m_off > 0 {
                        offdiag_large.push((s, w_off));
                    }
                }

                if m_off > 0 {
                    if m_off <= BATCHED_SCHUR_MAX_MOFF {
                        let nb = m_off.div_ceil(16);
                        for bi in 0..nb {
                            for bj in 0..=bi {
                                schur_tiles.push(s as u32);
                                schur_tiles.push(bi as u32);
                                schur_tiles.push(bj as u32);
                            }
                        }
                    } else {
                        schur_large.push((s, w_off));
                    }
                }
            }

            let bk_small = if bk_small_ids.is_empty() {
                None
            } else {
                let cnt = bk_small_ids.len();
                Some((upload_u32_slice(client, &bk_small_ids), cnt))
            };
            let offdiag_small = if offdiag_small_ids.is_empty() {
                None
            } else {
                let cnt = offdiag_small_ids.len();
                Some((upload_u32_slice(client, &offdiag_small_ids), cnt))
            };
            let schur_batched = if schur_tiles.is_empty() {
                None
            } else {
                let nt = schur_tiles.len() / 3;
                Some((upload_u32_slice(client, &schur_tiles), nt))
            };
            let solve_small_snodes = if solve_small_ids.is_empty() {
                None
            } else {
                let cnt = solve_small_ids.len();
                Some((upload_u32_slice(client, &solve_small_ids), cnt))
            };

            let fg = &symbolic.level_fwd_gathers[lvl_idx];

            levels.push(LdltLevelPlan {
                zero_chunks,
                extend_small,
                extend_large_batches,
                bk_small,
                bk_large,
                offdiag_small,
                offdiag_large,
                schur_batched,
                schur_large,
                solve_small_snodes,
                solve_large_snodes: solve_large,
                fwd_target_rows: upload_u32_slice(client, &fg.target_rows),
                fwd_row_ptr: upload_u32_slice(client, &fg.row_ptr),
                fwd_src_indices: upload_u32_slice(client, &fg.src_indices),
                fwd_num_targets: fg.target_rows.len(),
            });
        }

        let elem_f = size_of::<F>();
        let max_snode_ncols = symbolic.snodes.iter().map(|s| s.ncols).max().unwrap_or(0);
        let bk_w_elems = (max_snode_ncols * BK_PANEL_COLS).max(1);
        let l_values = client.empty(symbolic.l_total_elems.max(1) * elem_f);
        let w_values = client.empty(max_level_w.max(1) * elem_f);
        let bk_w_buf = client.empty(bk_w_elems * elem_f);
        let bk_state = client.create_from_slice(u32::as_bytes(&[0u32]));
        let cb_workspace = client.empty(symbolic.cb_workspace_elems.max(1) * elem_f);
        let d_data = client.empty((n.max(1) * 2) * elem_f);
        let p_meta = client.empty((n.max(1) * 2) * size_of::<u32>());
        let y_work = client.empty(n.max(1) * elem_f);
        let z_buf = client.empty(n.max(1) * elem_f);
        let w_buf = client.empty(n.max(1) * elem_f);
        let fwd_work = client.empty(symbolic.max_fwd_work_len.max(1) * elem_f);

        Self {
            symbolic,
            config,
            perm_dev,
            inv_perm_dev,
            snode_meta,
            snode_w_off,
            snode_rows,
            child_rel_maps,
            a_to_l_src,
            a_to_l_dst,
            a_to_l_count,
            levels,
            l_values,
            w_values,
            w_total_elems: max_level_w,
            bk_w_buf,
            bk_w_elems,
            bk_state,
            cb_workspace,
            d_data,
            p_meta,
            y_work,
            z_buf,
            w_buf,
            fwd_work,
            last_inertia: Inertia::default(),
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.symbolic.n
    }

    #[inline]
    pub fn symbolic(&self) -> &SymbolicCholesky {
        &self.symbolic
    }

    /// Last inertia computed by [`Self::factorize`].
    #[inline]
    pub fn inertia(&self) -> Inertia {
        self.last_inertia
    }

    /// Perform GPU numeric $L D L^T$ factorization with **zero host synchronization** and **zero
    /// workspace allocations**, returning a device-resident [`LdltInertiaStatus`].
    pub fn factorize_device_status(
        &mut self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<LdltInertiaStatus<R>> {
        let n = self.symbolic.n;
        if a.nrows() != n || a.ncols() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::factorize (A dimensions)",
                expected: n,
                actual: a.nrows(),
            });
        }
        if a.nnz() != self.symbolic.nnz_a {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::factorize (A nnz vs symbolic plan)",
                expected: self.symbolic.nnz_a,
                actual: a.nnz(),
            });
        }

        let status = LdltInertiaStatus::zero(client);
        if n == 0 {
            return Ok(status);
        }

        let l_len = self.symbolic.l_total_elems.max(1);
        let w_len = self.w_total_elems.max(1);
        let cb_len = self.symbolic.cb_workspace_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let snode_cnt = self.symbolic.snodes.len().max(1);
        let rel_len = self.symbolic.child_rel_maps_flat.len().max(1);

        let l_buf = RawBuf::new(&self.l_values, l_len);
        let w_buf = RawBuf::new(&self.w_values, w_len);
        let cb_buf = RawBuf::new(&self.cb_workspace, cb_len);

        // 0. Reset inertia and zero L panel buffer, then scatter A values into L.
        unsafe {
            zero_u32_3_kernel::launch_unchecked::<R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                ArrayArg::from_raw_parts(status.handle().clone(), 3),
            );
        }
        if self.symbolic.l_total_elems > 0 {
            let (cc, cd) = launch_config_1d(self.symbolic.l_total_elems);
            unsafe {
                zero_f_range_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    l_buf.as_arg(),
                    0u32,
                    self.symbolic.l_total_elems as u32,
                );
            }
        }
        if self.a_to_l_count > 0 {
            let (cc, cd) = launch_config_1d(self.a_to_l_count);
            unsafe {
                scatter_a_to_l_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    ArrayArg::from_raw_parts(a.values_handle().clone(), a.nnz().max(1)),
                    ArrayArg::from_raw_parts(self.a_to_l_src.clone(), self.a_to_l_count),
                    ArrayArg::from_raw_parts(self.a_to_l_dst.clone(), self.a_to_l_count),
                    l_buf.as_arg(),
                    self.a_to_l_count as u32,
                );
            }
        }

        let alpha: F = num_traits::NumCast::from(self.config.pivot_threshold).unwrap();
        let zero_tol: F = num_traits::NumCast::from(self.config.zero_pivot_tol).unwrap();
        let static_reg: F = num_traits::NumCast::from(self.config.static_reg).unwrap();

        // 1. Bottom-up level-scheduled multifrontal L D L^T factorization.
        for lvl in &self.levels {
            if let Some((ref chunks, num_chunks)) = lvl.zero_chunks {
                unsafe {
                    batched_zero_chunks_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(num_chunks, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        cb_buf.as_arg(),
                        ArrayArg::from_raw_parts(chunks.clone(), num_chunks * 2),
                        num_chunks as u32,
                    );
                }
            }

            if let Some(ref ext) = lvl.extend_small {
                unsafe {
                    ldlt_parent_extend_add_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(ext.num_parents, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        l_buf.as_arg(),
                        cb_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                        ArrayArg::from_raw_parts(ext.parent_meta.clone(), ext.num_parents * 3),
                        ArrayArg::from_raw_parts(ext.child_ids.clone(), ext.num_children.max(1)),
                        ext.num_parents as u32,
                    );
                }
            }
            for &(ref tiles, num_tiles) in &lvl.extend_large_batches {
                unsafe {
                    ldlt_large_extend_add_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_2d(16, 16),
                        l_buf.as_arg(),
                        cb_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(self.child_rel_maps.clone(), rel_len),
                        ArrayArg::from_raw_parts(tiles.clone(), num_tiles * 4),
                        num_tiles as u32,
                    );
                }
            }

            // Diagonal block Bunch-Kaufman factorization.
            if let Some((ref ids, count)) = lvl.bk_small {
                unsafe {
                    batched_snode_bk_small_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.d_data.clone(), n * 2),
                        ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        ArrayArg::from_raw_parts(status.handle().clone(), 3),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(ids.clone(), count),
                        alpha,
                        zero_tol,
                        static_reg,
                        count as u32,
                    );
                }
            }
            let bk_w_raw = RawBuf::new(&self.bk_w_buf, self.bk_w_elems);
            for &s in &lvl.bk_large {
                let sm = &self.symbolic.snodes[s];
                let k = sm.ncols;
                let mut j0 = 0usize;
                while j0 < k {
                    let jb = BK_PANEL_NB.min(k - j0);
                    unsafe {
                        bk_lasyf_panel_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            l_buf.as_arg(),
                            bk_w_raw.as_arg(),
                            ArrayArg::from_raw_parts(self.d_data.clone(), n * 2),
                            ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                            ArrayArg::from_raw_parts(status.handle().clone(), 3),
                            ArrayArg::from_raw_parts(self.bk_state.clone(), 1),
                            sm.col_start as u32,
                            k as u32,
                            sm.nrows as u32,
                            sm.val_offset as u32,
                            j0 as u32,
                            jb as u32,
                            alpha,
                            zero_tol,
                            static_reg,
                        );
                    }
                    let trail = k - (j0 + jb);
                    if trail > 0 {
                        gemm_submatrix(
                            client,
                            Transpose::NoTrans,
                            Transpose::Trans,
                            trail,
                            trail,
                            jb + 1,
                            F::new(-1.0),
                            l_buf,
                            sm.val_offset + (j0 + jb) + j0 * sm.nrows,
                            sm.nrows,
                            bk_w_raw,
                            j0 + jb,
                            k,
                            F::new(1.0),
                            l_buf,
                            sm.val_offset + (j0 + jb) + (j0 + jb) * sm.nrows,
                            sm.nrows,
                        );
                    }
                    j0 += jb;
                }
            }

            // Off-diagonal panel: W_10 <- (F_10 * P_s^T) * L_s^{-T}, L_10 <- W_10 * D_s^{-1}.
            if let Some((ref ids, count)) = lvl.offdiag_small {
                unsafe {
                    batched_snode_offdiag_small_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(count, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        l_buf.as_arg(),
                        w_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.d_data.clone(), n * 2),
                        ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                        ArrayArg::from_raw_parts(ids.clone(), count),
                        count as u32,
                    );
                }
            }
            for &(s, w_off) in &lvl.offdiag_large {
                let sm = &self.symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                let (cc_p, cd_p) = launch_config_1d(m_off * sm.ncols);
                unsafe {
                    permute_panel_to_w_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_p,
                        cd_p,
                        l_buf.as_arg(),
                        w_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        sm.val_offset as u32,
                        w_off as u32,
                        sm.col_start as u32,
                        sm.ncols as u32,
                        sm.nrows as u32,
                    );
                }
                trsm_submatrix(
                    client,
                    Side::Right,
                    Uplo::Lower,
                    Transpose::Trans,
                    Diag::Unit,
                    m_off,
                    sm.ncols,
                    F::new(1.0),
                    l_buf,
                    sm.val_offset,
                    sm.nrows,
                    w_buf,
                    w_off,
                    m_off,
                );
                let (cc_s, cd_s) = launch_config_1d(m_off);
                unsafe {
                    scale_w_to_l10_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_s,
                        cd_s,
                        w_buf.as_arg(),
                        l_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.d_data.clone(), n * 2),
                        ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        sm.val_offset as u32,
                        w_off as u32,
                        sm.col_start as u32,
                        sm.ncols as u32,
                        sm.nrows as u32,
                    );
                }
            }

            // Schur complement update: U <- U - L_10 * W_10^T.
            if let Some((ref tiles, num_tiles)) = lvl.schur_batched {
                unsafe {
                    batched_ldlt_schur_16_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(num_tiles, 1),
                        CubeDim::new_2d(16, 16),
                        l_buf.as_arg(),
                        w_buf.as_arg(),
                        cb_buf.as_arg(),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(self.snode_w_off.clone(), snode_cnt),
                        ArrayArg::from_raw_parts(tiles.clone(), num_tiles * 3),
                        num_tiles as u32,
                    );
                }
            }
            for &(s, w_off) in &lvl.schur_large {
                let sm = &self.symbolic.snodes[s];
                let m_off = sm.nrows - sm.ncols;
                gemm_submatrix(
                    client,
                    Transpose::NoTrans,
                    Transpose::Trans,
                    m_off,
                    m_off,
                    sm.ncols,
                    F::new(-1.0),
                    l_buf,
                    sm.val_offset + sm.ncols,
                    sm.nrows,
                    w_buf,
                    w_off,
                    m_off,
                    F::new(1.0),
                    cb_buf,
                    sm.cb_offset,
                    m_off,
                );
            }
        }

        Ok(status)
    }

    /// Perform GPU numeric $L D L^T$ factorization and return the computed [`Inertia`].
    pub fn factorize(
        &mut self,
        client: &ComputeClient<R>,
        a: &CsrMatrix<R, F>,
    ) -> Result<Inertia> {
        let status = self.factorize_device_status(client, a)?;
        let inertia = status.read_inertia(client)?;
        self.last_inertia = inertia;
        Ok(inertia)
    }

    /// Solve $A x = b$ using the current GPU $L D L^T$ factors (zero workspace allocations, zero
    /// host synchronization).
    pub fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &DeviceVec<R, F>,
        x: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        let n = self.symbolic.n;
        if b.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve (b length)",
                expected: n,
                actual: b.len(),
            });
        }
        if x.len() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve (x length)",
                expected: n,
                actual: x.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }

        let l_len = self.symbolic.l_total_elems.max(1);
        let meta_len = (self.symbolic.snodes.len() * 8).max(1);
        let rows_len = self.symbolic.snode_rows_flat.len().max(1);
        let fwd_len = self.symbolic.max_fwd_work_len.max(1);
        let (cc_n, cd_n) = launch_config_1d(n);

        let l_raw = RawBuf::new(&self.l_values, l_len);
        let z_raw = RawBuf::new(&self.z_buf, n);
        let w_raw = RawBuf::new(&self.w_buf, n);
        let fwd_raw = RawBuf::new(&self.fwd_work, fwd_len);

        // 1. Permute y_work <- P * b.
        unsafe {
            permute_vec_kernel::launch_unchecked::<F, R>(
                client,
                cc_n.clone(),
                cd_n,
                b.as_array_arg(),
                ArrayArg::from_raw_parts(self.perm_dev.clone(), n),
                ArrayArg::from_raw_parts(self.y_work.clone(), n),
                n as u32,
            );
        }

        // 2. Forward solve L z = P b (bottom-up by level).
        for lvl in &self.levels {
            if let Some((ref small_ids, cnt)) = lvl.solve_small_snodes {
                unsafe {
                    ldlt_fwd_snode_small_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        ArrayArg::from_raw_parts(self.l_values.clone(), l_len),
                        ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        ArrayArg::from_raw_parts(self.y_work.clone(), n),
                        ArrayArg::from_raw_parts(self.z_buf.clone(), n),
                        ArrayArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(small_ids.clone(), cnt),
                        cnt as u32,
                    );
                }
            }
            for &s in &lvl.solve_large_snodes {
                let sm = &self.symbolic.snodes[s];
                let k = sm.ncols;
                let m_off = sm.nrows - k;
                let (cc_k, cd_k) = launch_config_1d(k);
                unsafe {
                    ldlt_permute_sub_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_k,
                        cd_k,
                        ArrayArg::from_raw_parts(self.y_work.clone(), n),
                        ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        ArrayArg::from_raw_parts(self.z_buf.clone(), n),
                        sm.col_start as u32,
                        k as u32,
                    );
                }
                trsv_submatrix::<R, F>(
                    client,
                    Uplo::Lower,
                    Transpose::NoTrans,
                    Diag::Unit,
                    k,
                    l_raw,
                    sm.val_offset,
                    sm.nrows,
                    z_raw,
                    sm.col_start,
                );
                if m_off > 0 {
                    gemv_submatrix(
                        client,
                        Transpose::NoTrans,
                        m_off,
                        k,
                        F::new(1.0),
                        l_raw,
                        sm.val_offset + k,
                        sm.nrows,
                        z_raw,
                        sm.col_start,
                        F::new(0.0),
                        fwd_raw,
                        sm.fwd_work_offset,
                    );
                }
            }
            if lvl.fwd_num_targets > 0 {
                let (cc_t, cd_t) = launch_config_1d(lvl.fwd_num_targets);
                unsafe {
                    ldlt_fwd_gather_sub_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_t,
                        cd_t,
                        ArrayArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                        ArrayArg::from_raw_parts(lvl.fwd_target_rows.clone(), lvl.fwd_num_targets),
                        ArrayArg::from_raw_parts(lvl.fwd_row_ptr.clone(), lvl.fwd_num_targets + 1),
                        ArrayArg::from_raw_parts(lvl.fwd_src_indices.clone(), fwd_len),
                        ArrayArg::from_raw_parts(self.y_work.clone(), n),
                        lvl.fwd_num_targets as u32,
                    );
                }
            }
        }

        // 3. Block-diagonal solve D * w = z.
        unsafe {
            ldlt_diag_solve_kernel::launch_unchecked::<F, R>(
                client,
                cc_n.clone(),
                cd_n,
                ArrayArg::from_raw_parts(self.d_data.clone(), n * 2),
                ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                ArrayArg::from_raw_parts(self.z_buf.clone(), n),
                ArrayArg::from_raw_parts(self.w_buf.clone(), n),
                n as u32,
            );
        }

        // 4. Backward solve L^T x_perm = w (top-down by level), storing x_perm into y_work.
        for lvl in self.levels.iter().rev() {
            if let Some((ref small_ids, cnt)) = lvl.solve_small_snodes {
                unsafe {
                    ldlt_bwd_snode_small_kernel::launch_unchecked::<F, R>(
                        client,
                        grid_2d_for_blocks(cnt, 1),
                        CubeDim::new_1d(SMALL_SNODE_COLS as u32),
                        ArrayArg::from_raw_parts(self.l_values.clone(), l_len),
                        ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        ArrayArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                        ArrayArg::from_raw_parts(self.w_buf.clone(), n),
                        ArrayArg::from_raw_parts(self.y_work.clone(), n),
                        ArrayArg::from_raw_parts(self.snode_meta.clone(), meta_len),
                        ArrayArg::from_raw_parts(small_ids.clone(), cnt),
                        cnt as u32,
                    );
                }
            }
            for &s in &lvl.solve_large_snodes {
                let sm = &self.symbolic.snodes[s];
                let k = sm.ncols;
                let m_off = sm.nrows - k;
                if m_off > 0 {
                    let (cc_m, cd_m) = launch_config_1d(m_off);
                    unsafe {
                        ldlt_gather_anc_kernel::launch_unchecked::<F, R>(
                            client,
                            cc_m,
                            cd_m,
                            ArrayArg::from_raw_parts(self.y_work.clone(), n),
                            ArrayArg::from_raw_parts(self.snode_rows.clone(), rows_len),
                            ArrayArg::from_raw_parts(self.fwd_work.clone(), fwd_len),
                            (sm.row_offset + k) as u32,
                            m_off as u32,
                        );
                    }
                    gemv_submatrix(
                        client,
                        Transpose::Trans,
                        m_off,
                        k,
                        F::new(-1.0),
                        l_raw,
                        sm.val_offset + k,
                        sm.nrows,
                        fwd_raw,
                        0,
                        F::new(1.0),
                        w_raw,
                        sm.col_start,
                    );
                }
                trsv_submatrix::<R, F>(
                    client,
                    Uplo::Lower,
                    Transpose::Trans,
                    Diag::Unit,
                    k,
                    l_raw,
                    sm.val_offset,
                    sm.nrows,
                    w_raw,
                    sm.col_start,
                );
                let (cc_k, cd_k) = launch_config_1d(k);
                unsafe {
                    ldlt_unpermute_sub_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_k,
                        cd_k,
                        ArrayArg::from_raw_parts(self.w_buf.clone(), n),
                        ArrayArg::from_raw_parts(self.p_meta.clone(), n * 2),
                        ArrayArg::from_raw_parts(self.y_work.clone(), n),
                        sm.col_start as u32,
                        k as u32,
                    );
                }
            }
        }

        // 5. Unpermute x <- P^T * x_perm.
        unsafe {
            unpermute_vec_kernel::launch_unchecked::<F, R>(
                client,
                cc_n,
                cd_n,
                ArrayArg::from_raw_parts(self.y_work.clone(), n),
                ArrayArg::from_raw_parts(self.inv_perm_dev.clone(), n),
                x.as_array_arg(),
                n as u32,
            );
        }

        Ok(())
    }

    /// Solve $A X = B$ for a dense matrix of right-hand sides `b` (overwriting `b` in-place).
    pub fn solve_mat(
        &self,
        client: &ComputeClient<R>,
        b: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        let n = self.symbolic.n;
        if b.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "SparseLdlt::solve_mat (B nrows)",
                expected: n,
                actual: b.nrows(),
            });
        }
        let nrhs = b.ncols();
        if n == 0 || nrhs == 0 {
            return Ok(());
        }
        // Solve each RHS column using pre-allocated buffers.
        let rhs_col = DeviceVec::<R, F>::uninit(client, n);
        let mut sol_col = DeviceVec::<R, F>::uninit(client, n);
        let ld = b.ld();
        let (cc, cd) = launch_config_1d(n);
        for c in 0..nrhs {
            unsafe {
                copy_col_out_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    b.raw_buf().as_arg(),
                    rhs_col.as_array_arg(),
                    (c * ld) as u32,
                    n as u32,
                );
            }
            self.solve(client, &rhs_col, &mut sol_col)?;
            unsafe {
                copy_col_in_kernel::launch_unchecked::<F, R>(
                    client,
                    cc.clone(),
                    cd,
                    sol_col.as_array_arg(),
                    b.raw_buf().as_arg(),
                    (c * ld) as u32,
                    n as u32,
                );
            }
        }
        Ok(())
    }
}

#[cube(launch_unchecked)]
fn copy_col_out_kernel<F: Float>(
    mat: &Array<F>,
    vec: &mut Array<F>,
    col_off: u32,
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let off = col_off as usize;
    let limit = n as usize;
    while i < limit {
        vec[i] = mat[off + i];
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn copy_col_in_kernel<F: Float>(
    vec: &Array<F>,
    mat: &mut Array<F>,
    col_off: u32,
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let off = col_off as usize;
    let limit = n as usize;
    while i < limit {
        mat[off + i] = vec[i];
        i += stride;
    }
}
