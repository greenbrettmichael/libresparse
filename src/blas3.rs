//! BLAS Level-3 column-major dense matrix operations ([`gemm`], [`syrk`], [`trsm`]) and
//! zero-copy submatrix view variants ([`gemm_view`], [`syrk_view`], [`trsm_view`]).
//!
//! All BLAS-3 routines are built on register-blocked, shared-memory tiled GPU micro-kernels
//! (`128 × 128 × 8` double-buffered XOR-swizzled `vec4` tiles for large aligned `f32`,
//! `64 × 64 × 16` `4 × 4`/thread tiles, `32 × 32` occupancy tiles, and Split-K reductions for
//! large-`k` skinny shapes) supporting arbitrary column-major submatrix offsets and leading
//! dimensions with zero temporary matrix copies.
//!
//! # References
//! - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3
//!   Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.

use cubecl::prelude::*;

use crate::blas1::plane_reduce_params;
use crate::dense::{DenseMatrix, DenseView, DenseViewMut, RawBuf, scale_submatrix};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};

/// Output tile height (rows) per workgroup in large `gemm` and `syrk`.
const TILE_M: usize = 64;
/// Output tile width (cols) per workgroup in large `gemm` and `syrk`.
const TILE_N: usize = 64;
/// Reduction tile depth per shared-memory iteration in `gemm` and `syrk`.
const TILE_K: usize = 16;
/// Padded shared-memory stride (`64 + 1`) to avoid 32-bank conflicts.
const TILE_PAD_M: usize = TILE_M + 1;
const TILE_PAD_N: usize = TILE_N + 1;
/// Medium tile size (`32x32`, `2x2` per thread) for higher SM occupancy on small/skinny shapes.
const TILE32: usize = 32;
const TILE32_PAD: usize = TILE32 + 1;
/// Small tile size (`16x16`, `1x1` per thread) for Split-K reductions on tiny-output large-K GEMMs.
const TILE16: usize = 16;
const TILE16_PAD: usize = TILE16 + 1;
/// Extra-large tile (`128x128x8`, `8x8` per thread) for high-throughput `f32` `gemm` and `syrk`.
/// Shared memory footprint is `2 * 8 * 129 * 4 = 8.26 KB` (safe on all backends including WGSL).
const TILE128: usize = 128;
const TILE128_K: usize = 8;
const TILE128_PAD: usize = TILE128 + 1;
/// Workgroup dimension along X and Y (`16 x 16 = 256` threads).
const WG_DIM: u32 = 16;

/// Panel block size for blocked `trsm` diagonal solves (all backends including WGSL).
const TRSM_BLOCK_SIZE: usize = 32;
const TRSM_SMEM_STRIDE: usize = TRSM_BLOCK_SIZE + 1;
/// Warps per workgroup in warp-accelerated `trsm_left_warp_kernel` / `trsm_right_warp_kernel`.
const TRSM_WARPS: usize = 8;
/// Macro-panel height for fused multi-block `trsm_left_fused_panel_kernel` (cuts kernel launch
/// count by 4x-8x and widens trailing GEMM `k` to feed `vec4` tiled kernels).
const TRSM_FUSED_BLOCK_F32: usize = 256;
const TRSM_FUSED_BLOCK_F64: usize = 128;
/// Macro-panel width for fused multi-block `trsm_right_fused_panel_kernel` (`X * op(A) = B`).
const TRSM_RIGHT_FUSED_F32: usize = 128;
const TRSM_RIGHT_FUSED_F64: usize = 64;

#[cube]
fn write_c_elem<F: Float + CubeElement>(
    c: &mut [F],
    c_off: usize,
    ldc: usize,
    row: usize,
    col: usize,
    m: usize,
    n: usize,
    alpha: F,
    beta: F,
    acc: F,
    #[comptime] beta_is_zero: bool,
) {
    if row < m && col < n {
        let idx = c_off + row + col * ldc;
        if comptime!(beta_is_zero) {
            c[idx] = alpha * acc;
        } else {
            c[idx] = alpha * acc + beta * c[idx];
        }
    }
}

#[cube]
fn write_syrk_elem<F: Float + CubeElement>(
    c: &mut [F],
    c_off: usize,
    ldc: usize,
    row: usize,
    col: usize,
    n: usize,
    alpha: F,
    beta: F,
    acc: F,
    #[comptime] is_lower: bool,
    #[comptime] beta_is_zero: bool,
) {
    let in_tri = if comptime!(is_lower) {
        row >= col
    } else {
        row <= col
    };
    if row < n && col < n && in_tri {
        let idx = c_off + row + col * ldc;
        if comptime!(beta_is_zero) {
            c[idx] = alpha * acc;
        } else {
            c[idx] = alpha * acc + beta * c[idx];
        }
    }
}

/// Map a compact 1D triangular block index `0 <= bid < T*(T+1)/2` to `(block_row, block_col)`
/// covering strictly the lower (`block_row >= block_col`) or upper (`block_row <= block_col`)
/// triangle without launching idle off-triangle workgroups.
#[cube]
fn decode_tri_block(bid: usize, #[comptime] is_lower: bool) -> (usize, usize) {
    let disc = f32::cast_from(8usize * bid + 1usize);
    let est = (f32::sqrt(disc) - 1.0f32) * 0.5f32;
    let mut r = usize::cast_from(est);
    while (r + 1) * (r + 2) / 2 <= bid {
        r += 1;
    }
    while r * (r + 1) / 2 > bid {
        r -= 1;
    }
    let c = bid - r * (r + 1) / 2;
    if comptime!(is_lower) { (r, c) } else { (c, r) }
}

/// In-register 4×4 transpose across 4 lanes of a 32-lane warp using 4 scalar `plane_shuffle`s.
///
/// The 4 participating lanes differ only in bits `[shift1, shift1 + 1]` of `lane`, where
/// `r = (lane >> shift1) & 3` selects the source row (`0..3`) before transpose and the
/// destination row (`0..3`) after transpose.
#[cube]
fn transpose_4x4_plane<F: Float>(
    v: Vector<F, Const<4>>,
    lane: u32,
    #[comptime] shift1: u32,
) -> Vector<F, Const<4>> {
    let mask1 = comptime!(1u32 << shift1);
    let mask2 = comptime!(2u32 << shift1);

    let v0 = v.extract(0usize);
    let v1 = v.extract(1usize);
    let v2 = v.extract(2usize);
    let v3 = v.extract(3usize);

    let p1 = (lane >> shift1) & 1u32;
    let peer1 = lane ^ mask1;
    let s1a = if p1 == 0u32 { v1 } else { v0 };
    let s1b = if p1 == 0u32 { v3 } else { v2 };
    let r1a = plane_shuffle(s1a, peer1);
    let r1b = plane_shuffle(s1b, peer1);

    let w0 = if p1 == 0u32 { v0 } else { r1a };
    let w1 = if p1 == 0u32 { r1a } else { v1 };
    let w2 = if p1 == 0u32 { v2 } else { r1b };
    let w3 = if p1 == 0u32 { r1b } else { v3 };

    let p2 = (lane >> comptime!(shift1 + 1u32)) & 1u32;
    let peer2 = lane ^ mask2;
    let s2a = if p2 == 0u32 { w2 } else { w0 };
    let s2b = if p2 == 0u32 { w3 } else { w1 };
    let r2a = plane_shuffle(s2a, peer2);
    let r2b = plane_shuffle(s2b, peer2);

    let mut out = Vector::<F, Const<4>>::empty();
    out.insert(0usize, if p2 == 0u32 { w0 } else { r2a });
    out.insert(1usize, if p2 == 0u32 { w1 } else { r2b });
    out.insert(2usize, if p2 == 0u32 { r2a } else { w2 });
    out.insert(3usize, if p2 == 0u32 { r2b } else { w3 });
    out
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn write_c_vec4<F: Float + CubeElement>(
    c: &mut [Vector<F, Const<4>>],
    c_off4: usize,
    ldc4: usize,
    row4: usize,
    col: usize,
    m4: usize,
    n: usize,
    alpha4: Vector<F, Const<4>>,
    beta4: Vector<F, Const<4>>,
    acc: Vector<F, Const<4>>,
    #[comptime] beta_is_zero: bool,
) {
    if row4 < m4 && col < n {
        let idx = c_off4 + row4 + col * ldc4;
        if comptime!(beta_is_zero) {
            c[idx] = alpha4 * acc;
        } else {
            c[idx] = alpha4 * acc + beta4 * c[idx];
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn write_syrk_vec4<F: Float + CubeElement>(
    c: &mut [Vector<F, Const<4>>],
    c_off4: usize,
    ldc4: usize,
    row4: usize,
    col: usize,
    n4: usize,
    n: usize,
    alpha: F,
    beta: F,
    alpha4: Vector<F, Const<4>>,
    beta4: Vector<F, Const<4>>,
    acc: Vector<F, Const<4>>,
    #[comptime] is_lower: bool,
    #[comptime] beta_is_zero: bool,
) {
    if row4 < n4 && col < n {
        let row0 = row4 * 4;
        let idx = c_off4 + row4 + col * ldc4;
        if comptime!(is_lower) {
            if row0 >= col {
                if comptime!(beta_is_zero) {
                    c[idx] = alpha4 * acc;
                } else {
                    c[idx] = alpha4 * acc + beta4 * c[idx];
                }
            } else if row0 + 3 >= col {
                let old = c[idx];
                let mut out = Vector::<F, Const<4>>::empty();
                #[unroll]
                for j in 0..4usize {
                    let val = if row0 + j >= col {
                        if comptime!(beta_is_zero) {
                            alpha * acc.extract(j)
                        } else {
                            alpha * acc.extract(j) + beta * old.extract(j)
                        }
                    } else {
                        old.extract(j)
                    };
                    out.insert(j, val);
                }
                c[idx] = out;
            }
        } else if row0 + 3 <= col {
            if comptime!(beta_is_zero) {
                c[idx] = alpha4 * acc;
            } else {
                c[idx] = alpha4 * acc + beta4 * c[idx];
            }
        } else if row0 <= col {
            let old = c[idx];
            let mut out = Vector::<F, Const<4>>::empty();
            #[unroll]
            for j in 0..4usize {
                let val = if row0 + j <= col {
                    if comptime!(beta_is_zero) {
                        alpha * acc.extract(j)
                    } else {
                        alpha * acc.extract(j) + beta * old.extract(j)
                    }
                } else {
                    old.extract(j)
                };
                out.insert(j, val);
            }
            c[idx] = out;
        }
    }
}

/// Double-buffered 128-bit vectorized `128×128×8` (`8×8`/thread) GEMM kernel.
///
/// Uses `Vector<F, Const<4>>` for `LDG.128` / `STS.128` / `LDS.128` / `STG.128`, XOR-swizzled
/// 2-stage shared memory (`16 KB` total, zero bank conflicts), software-pipelined global prefetch
/// overlapped with all 512 FMAs per thread, and 1 barrier per K-step. Supports optional Split-K.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_tile128_vec4_kernel<F: Float + CubeElement>(
    a: &[Vector<F, Const<4>>],
    b: &[Vector<F, Const<4>>],
    c: &mut [Vector<F, Const<4>>],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    k_chunk_u32: u32,
    a_off4_u32: u32,
    lda4_u32: u32,
    b_off4_u32: u32,
    ldb4_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] is_splitk: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;
    let lane = (tid & 31) as u32;

    let m = m_u32 as usize;
    let m4 = m >> 2usize;
    let n = n_u32 as usize;
    let n4 = n >> 2usize;
    let k = k_u32 as usize;
    let a_off4 = a_off4_u32 as usize;
    let lda4 = lda4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let c_off4 = c_off4_u32 as usize;
    let ldc4 = ldc4_u32 as usize;

    let row_start4 = (CUBE_POS_X as usize) * 32;
    let row_start = row_start4 * 4;
    let col_start4 = (CUBE_POS_Y as usize) * 32;
    let col_start = col_start4 * 4;

    let mut slice = 0usize;
    let mut k_start = 0usize;
    let mut k_end = k;
    if comptime!(is_splitk) {
        slice = CUBE_POS_Z as usize;
        k_start = slice * (k_chunk_u32 as usize);
        k_end = k_start + (k_chunk_u32 as usize);
        if k_end > k {
            k_end = k;
        }
    }
    let k_end4 = k_end >> 2usize;

    let mut as_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);
    let mut bs_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);

    let zero4 = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    let mut c00 = zero4;
    let mut c01 = zero4;
    let mut c02 = zero4;
    let mut c03 = zero4;
    let mut c04 = zero4;
    let mut c05 = zero4;
    let mut c06 = zero4;
    let mut c07 = zero4;
    let mut c10 = zero4;
    let mut c11 = zero4;
    let mut c12 = zero4;
    let mut c13 = zero4;
    let mut c14 = zero4;
    let mut c15 = zero4;
    let mut c16 = zero4;
    let mut c17 = zero4;

    // Precomputed loader coordinates
    let v_nt = tid & 31;
    let kk_nt = tid >> 5usize;
    let kh_t = tid & 1;
    let col_t = tid >> 1usize;
    let r_t = (tid >> 1usize) & 3;
    let cg_t = tid >> 3usize;
    let kk_t = kh_t * 4 + r_t;

    if k_start < k_end {
        // Prologue: load first tile (k0 = k_start) into stage 0.
        if comptime!(!trans_a) {
            let g_row4 = row_start4 + v_nt;
            let g_k = k_start + kk_nt;
            let va = if g_row4 < m4 && g_k < k_end {
                a[a_off4 + g_row4 + g_k * lda4]
            } else {
                zero4
            };
            as_tile[kk_nt * 32 + (v_nt ^ kk_nt)] = va;
        } else {
            let g_row = row_start + col_t;
            let g_k4 = (k_start >> 2usize) + kh_t;
            let raw = if g_row < m && g_k4 < k_end4 {
                a[a_off4 + g_k4 + g_row * lda4]
            } else {
                zero4
            };
            as_tile[kk_t * 32 + (cg_t ^ kk_t)] = transpose_4x4_plane::<F>(raw, lane, 1u32);
        }

        if comptime!(trans_b) {
            let g_col4 = col_start4 + v_nt;
            let g_k = k_start + kk_nt;
            let vb = if g_col4 < n4 && g_k < k_end {
                b[b_off4 + g_col4 + g_k * ldb4]
            } else {
                zero4
            };
            bs_tile[kk_nt * 32 + (v_nt ^ kk_nt)] = vb;
        } else {
            let g_col = col_start + col_t;
            let g_k4 = (k_start >> 2usize) + kh_t;
            let raw = if g_col < n && g_k4 < k_end4 {
                b[b_off4 + g_k4 + g_col * ldb4]
            } else {
                zero4
            };
            bs_tile[kk_t * 32 + (cg_t ^ kk_t)] = transpose_4x4_plane::<F>(raw, lane, 1u32);
        }

        sync_cube();

        // Preload kk = 0 operands from stage 0 into registers.
        let mut a0 = as_tile[tx];
        let mut a1 = as_tile[tx + 16];
        let mut b0 = bs_tile[ty];
        let mut b1 = bs_tile[ty + 16];

        let mut stage = 0usize;
        let mut k0 = k_start;
        while k0 + TILE128_K < k_end {
            let k_next = k0 + TILE128_K;
            // Issue non-blocking global prefetch for next tile BEFORE the 512-FMA compute loop.
            let pref_a = if comptime!(!trans_a) {
                let g_row4 = row_start4 + v_nt;
                let g_k = k_next + kk_nt;
                if g_row4 < m4 && g_k < k_end {
                    a[a_off4 + g_row4 + g_k * lda4]
                } else {
                    zero4
                }
            } else {
                let g_row = row_start + col_t;
                let g_k4 = (k_next >> 2usize) + kh_t;
                if g_row < m && g_k4 < k_end4 {
                    a[a_off4 + g_k4 + g_row * lda4]
                } else {
                    zero4
                }
            };

            let pref_b = if comptime!(trans_b) {
                let g_col4 = col_start4 + v_nt;
                let g_k = k_next + kk_nt;
                if g_col4 < n4 && g_k < k_end {
                    b[b_off4 + g_col4 + g_k * ldb4]
                } else {
                    zero4
                }
            } else {
                let g_col = col_start + col_t;
                let g_k4 = (k_next >> 2usize) + kh_t;
                if g_col < n && g_k4 < k_end4 {
                    b[b_off4 + g_k4 + g_col * ldb4]
                } else {
                    zero4
                }
            };

            let src_base = stage * 256;
            #[unroll]
            for kk in 0..7usize {
                let kn = kk + 1;
                let base_n = src_base + kn * 32;
                let na0 = as_tile[base_n + (tx ^ kn)];
                let na1 = as_tile[base_n + ((tx + 16) ^ kn)];
                let nb0 = bs_tile[base_n + (ty ^ kn)];
                let nb1 = bs_tile[base_n + ((ty + 16) ^ kn)];

                c00 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
                c01 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
                c02 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
                c03 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
                c04 += a0 * Vector::<F, Const<4>>::new(b1.extract(0usize));
                c05 += a0 * Vector::<F, Const<4>>::new(b1.extract(1usize));
                c06 += a0 * Vector::<F, Const<4>>::new(b1.extract(2usize));
                c07 += a0 * Vector::<F, Const<4>>::new(b1.extract(3usize));

                c10 += a1 * Vector::<F, Const<4>>::new(b0.extract(0usize));
                c11 += a1 * Vector::<F, Const<4>>::new(b0.extract(1usize));
                c12 += a1 * Vector::<F, Const<4>>::new(b0.extract(2usize));
                c13 += a1 * Vector::<F, Const<4>>::new(b0.extract(3usize));
                c14 += a1 * Vector::<F, Const<4>>::new(b1.extract(0usize));
                c15 += a1 * Vector::<F, Const<4>>::new(b1.extract(1usize));
                c16 += a1 * Vector::<F, Const<4>>::new(b1.extract(2usize));
                c17 += a1 * Vector::<F, Const<4>>::new(b1.extract(3usize));

                a0 = na0;
                a1 = na1;
                b0 = nb0;
                b1 = nb1;
            }

            // Stage prefetched tile into next_stage while kk = 7 FMAs run on registers.
            let next_stage = 1usize - stage;
            let dst_base = next_stage * 256;
            if comptime!(!trans_a) {
                as_tile[dst_base + kk_nt * 32 + (v_nt ^ kk_nt)] = pref_a;
            } else {
                as_tile[dst_base + kk_t * 32 + (cg_t ^ kk_t)] =
                    transpose_4x4_plane::<F>(pref_a, lane, 1u32);
            }
            if comptime!(trans_b) {
                bs_tile[dst_base + kk_nt * 32 + (v_nt ^ kk_nt)] = pref_b;
            } else {
                bs_tile[dst_base + kk_t * 32 + (cg_t ^ kk_t)] =
                    transpose_4x4_plane::<F>(pref_b, lane, 1u32);
            }

            // Final kk = 7 FMAs from registers
            c00 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c01 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c02 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c03 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            c04 += a0 * Vector::<F, Const<4>>::new(b1.extract(0usize));
            c05 += a0 * Vector::<F, Const<4>>::new(b1.extract(1usize));
            c06 += a0 * Vector::<F, Const<4>>::new(b1.extract(2usize));
            c07 += a0 * Vector::<F, Const<4>>::new(b1.extract(3usize));

            c10 += a1 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c11 += a1 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c12 += a1 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c13 += a1 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            c14 += a1 * Vector::<F, Const<4>>::new(b1.extract(0usize));
            c15 += a1 * Vector::<F, Const<4>>::new(b1.extract(1usize));
            c16 += a1 * Vector::<F, Const<4>>::new(b1.extract(2usize));
            c17 += a1 * Vector::<F, Const<4>>::new(b1.extract(3usize));

            sync_cube();
            stage = next_stage;
            k0 = k_next;

            a0 = as_tile[dst_base + tx];
            a1 = as_tile[dst_base + tx + 16];
            b0 = bs_tile[dst_base + ty];
            b1 = bs_tile[dst_base + ty + 16];
        }

        // Epilogue compute on the final loaded tile (kk = 0 already in a0..b1).
        let src_base = stage * 256;
        #[unroll]
        for kk in 0..7usize {
            let kn = kk + 1;
            let base_n = src_base + kn * 32;
            let na0 = as_tile[base_n + (tx ^ kn)];
            let na1 = as_tile[base_n + ((tx + 16) ^ kn)];
            let nb0 = bs_tile[base_n + (ty ^ kn)];
            let nb1 = bs_tile[base_n + ((ty + 16) ^ kn)];

            c00 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c01 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c02 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c03 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            c04 += a0 * Vector::<F, Const<4>>::new(b1.extract(0usize));
            c05 += a0 * Vector::<F, Const<4>>::new(b1.extract(1usize));
            c06 += a0 * Vector::<F, Const<4>>::new(b1.extract(2usize));
            c07 += a0 * Vector::<F, Const<4>>::new(b1.extract(3usize));

            c10 += a1 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c11 += a1 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c12 += a1 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c13 += a1 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            c14 += a1 * Vector::<F, Const<4>>::new(b1.extract(0usize));
            c15 += a1 * Vector::<F, Const<4>>::new(b1.extract(1usize));
            c16 += a1 * Vector::<F, Const<4>>::new(b1.extract(2usize));
            c17 += a1 * Vector::<F, Const<4>>::new(b1.extract(3usize));

            a0 = na0;
            a1 = na1;
            b0 = nb0;
            b1 = nb1;
        }

        c00 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
        c01 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
        c02 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
        c03 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
        c04 += a0 * Vector::<F, Const<4>>::new(b1.extract(0usize));
        c05 += a0 * Vector::<F, Const<4>>::new(b1.extract(1usize));
        c06 += a0 * Vector::<F, Const<4>>::new(b1.extract(2usize));
        c07 += a0 * Vector::<F, Const<4>>::new(b1.extract(3usize));

        c10 += a1 * Vector::<F, Const<4>>::new(b0.extract(0usize));
        c11 += a1 * Vector::<F, Const<4>>::new(b0.extract(1usize));
        c12 += a1 * Vector::<F, Const<4>>::new(b0.extract(2usize));
        c13 += a1 * Vector::<F, Const<4>>::new(b0.extract(3usize));
        c14 += a1 * Vector::<F, Const<4>>::new(b1.extract(0usize));
        c15 += a1 * Vector::<F, Const<4>>::new(b1.extract(1usize));
        c16 += a1 * Vector::<F, Const<4>>::new(b1.extract(2usize));
        c17 += a1 * Vector::<F, Const<4>>::new(b1.extract(3usize));
    }

    let r4_0 = row_start4 + tx;
    let r4_1 = r4_0 + 16;
    let g0 = col_start + ty * 4;
    let g1 = g0 + 1;
    let g2 = g0 + 2;
    let g3 = g0 + 3;
    let g4 = g0 + 64;
    let g5 = g4 + 1;
    let g6 = g4 + 2;
    let g7 = g4 + 3;

    if comptime!(!is_splitk) {
        let alpha4 = Vector::<F, Const<4>>::new(alpha);
        let beta4 = Vector::<F, Const<4>>::new(beta);
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g0,
            m4,
            n,
            alpha4,
            beta4,
            c00,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g1,
            m4,
            n,
            alpha4,
            beta4,
            c01,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g2,
            m4,
            n,
            alpha4,
            beta4,
            c02,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g3,
            m4,
            n,
            alpha4,
            beta4,
            c03,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g4,
            m4,
            n,
            alpha4,
            beta4,
            c04,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g5,
            m4,
            n,
            alpha4,
            beta4,
            c05,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g6,
            m4,
            n,
            alpha4,
            beta4,
            c06,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g7,
            m4,
            n,
            alpha4,
            beta4,
            c07,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g0,
            m4,
            n,
            alpha4,
            beta4,
            c10,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g1,
            m4,
            n,
            alpha4,
            beta4,
            c11,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g2,
            m4,
            n,
            alpha4,
            beta4,
            c12,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g3,
            m4,
            n,
            alpha4,
            beta4,
            c13,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g4,
            m4,
            n,
            alpha4,
            beta4,
            c14,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g5,
            m4,
            n,
            alpha4,
            beta4,
            c15,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g6,
            m4,
            n,
            alpha4,
            beta4,
            c16,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g7,
            m4,
            n,
            alpha4,
            beta4,
            c17,
            beta_is_zero,
        );
    } else {
        let p_base = slice * (m4 * n);
        let one4 = Vector::<F, Const<4>>::new(F::new(1.0_f32));
        write_c_vec4(c, p_base, m4, r4_0, g0, m4, n, one4, zero4, c00, true);
        write_c_vec4(c, p_base, m4, r4_0, g1, m4, n, one4, zero4, c01, true);
        write_c_vec4(c, p_base, m4, r4_0, g2, m4, n, one4, zero4, c02, true);
        write_c_vec4(c, p_base, m4, r4_0, g3, m4, n, one4, zero4, c03, true);
        write_c_vec4(c, p_base, m4, r4_0, g4, m4, n, one4, zero4, c04, true);
        write_c_vec4(c, p_base, m4, r4_0, g5, m4, n, one4, zero4, c05, true);
        write_c_vec4(c, p_base, m4, r4_0, g6, m4, n, one4, zero4, c06, true);
        write_c_vec4(c, p_base, m4, r4_0, g7, m4, n, one4, zero4, c07, true);
        write_c_vec4(c, p_base, m4, r4_1, g0, m4, n, one4, zero4, c10, true);
        write_c_vec4(c, p_base, m4, r4_1, g1, m4, n, one4, zero4, c11, true);
        write_c_vec4(c, p_base, m4, r4_1, g2, m4, n, one4, zero4, c12, true);
        write_c_vec4(c, p_base, m4, r4_1, g3, m4, n, one4, zero4, c13, true);
        write_c_vec4(c, p_base, m4, r4_1, g4, m4, n, one4, zero4, c14, true);
        write_c_vec4(c, p_base, m4, r4_1, g5, m4, n, one4, zero4, c15, true);
        write_c_vec4(c, p_base, m4, r4_1, g6, m4, n, one4, zero4, c16, true);
        write_c_vec4(c, p_base, m4, r4_1, g7, m4, n, one4, zero4, c17, true);
    }
}

/// Double-buffered 128-bit vectorized `64×64×16` (`4×4`/thread) GEMM kernel with optional Split-K.
///
/// Low register pressure (~40 regs/thread) enables 4–6 resident CTAs/SM for medium matrices and
/// Split-K workloads while maintaining `LDG.128` / `LDS.128` / `STG.128` and 16 KB XOR-swizzled
/// double-buffered shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_tile64_vec4_kernel<F: Float + CubeElement>(
    a: &[Vector<F, Const<4>>],
    b: &[Vector<F, Const<4>>],
    c: &mut [Vector<F, Const<4>>],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    k_chunk_u32: u32,
    a_off4_u32: u32,
    lda4_u32: u32,
    b_off4_u32: u32,
    ldb4_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] is_splitk: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;
    let lane = (tid & 31) as u32;

    let m = m_u32 as usize;
    let m4 = m >> 2usize;
    let n = n_u32 as usize;
    let n4 = n >> 2usize;
    let k = k_u32 as usize;
    let a_off4 = a_off4_u32 as usize;
    let lda4 = lda4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let c_off4 = c_off4_u32 as usize;
    let ldc4 = ldc4_u32 as usize;

    let row_start4 = (CUBE_POS_X as usize) * 16;
    let row_start = row_start4 * 4;
    let col_start4 = (CUBE_POS_Y as usize) * 16;
    let col_start = col_start4 * 4;

    let mut slice = 0usize;
    let mut k_start = 0usize;
    let mut k_end = k;
    if comptime!(is_splitk) {
        slice = CUBE_POS_Z as usize;
        k_start = slice * (k_chunk_u32 as usize);
        k_end = k_start + (k_chunk_u32 as usize);
        if k_end > k {
            k_end = k;
        }
    }
    let k_end4 = k_end >> 2usize;

    let mut as_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);
    let mut bs_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);

    let zero4 = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    let mut c0 = zero4;
    let mut c1 = zero4;
    let mut c2 = zero4;
    let mut c3 = zero4;

    let v_nt = tid & 15;
    let kk_nt = tid >> 4usize;
    let kh_t = tid & 3;
    let col_t = tid >> 2usize;
    let r_t = (tid >> 2usize) & 3;
    let cg_t = tid >> 4usize;
    let kk_t = kh_t * 4 + r_t;

    if k_start < k_end {
        if comptime!(!trans_a) {
            let g_row4 = row_start4 + v_nt;
            let g_k = k_start + kk_nt;
            let va = if g_row4 < m4 && g_k < k_end {
                a[a_off4 + g_row4 + g_k * lda4]
            } else {
                zero4
            };
            as_tile[kk_nt * 16 + (v_nt ^ kk_nt)] = va;
        } else {
            let g_row = row_start + col_t;
            let g_k4 = (k_start >> 2usize) + kh_t;
            let raw = if g_row < m && g_k4 < k_end4 {
                a[a_off4 + g_k4 + g_row * lda4]
            } else {
                zero4
            };
            as_tile[kk_t * 16 + (cg_t ^ kk_t)] = transpose_4x4_plane::<F>(raw, lane, 2u32);
        }

        if comptime!(trans_b) {
            let g_col4 = col_start4 + v_nt;
            let g_k = k_start + kk_nt;
            let vb = if g_col4 < n4 && g_k < k_end {
                b[b_off4 + g_col4 + g_k * ldb4]
            } else {
                zero4
            };
            bs_tile[kk_nt * 16 + (v_nt ^ kk_nt)] = vb;
        } else {
            let g_col = col_start + col_t;
            let g_k4 = (k_start >> 2usize) + kh_t;
            let raw = if g_col < n && g_k4 < k_end4 {
                b[b_off4 + g_k4 + g_col * ldb4]
            } else {
                zero4
            };
            bs_tile[kk_t * 16 + (cg_t ^ kk_t)] = transpose_4x4_plane::<F>(raw, lane, 2u32);
        }

        sync_cube();

        let mut stage = 0usize;
        let mut k0 = k_start;
        while k0 + TILE_K < k_end {
            let k_next = k0 + TILE_K;
            let pref_a = if comptime!(!trans_a) {
                let g_row4 = row_start4 + v_nt;
                let g_k = k_next + kk_nt;
                if g_row4 < m4 && g_k < k_end {
                    a[a_off4 + g_row4 + g_k * lda4]
                } else {
                    zero4
                }
            } else {
                let g_row = row_start + col_t;
                let g_k4 = (k_next >> 2usize) + kh_t;
                if g_row < m && g_k4 < k_end4 {
                    a[a_off4 + g_k4 + g_row * lda4]
                } else {
                    zero4
                }
            };

            let pref_b = if comptime!(trans_b) {
                let g_col4 = col_start4 + v_nt;
                let g_k = k_next + kk_nt;
                if g_col4 < n4 && g_k < k_end {
                    b[b_off4 + g_col4 + g_k * ldb4]
                } else {
                    zero4
                }
            } else {
                let g_col = col_start + col_t;
                let g_k4 = (k_next >> 2usize) + kh_t;
                if g_col < n && g_k4 < k_end4 {
                    b[b_off4 + g_k4 + g_col * ldb4]
                } else {
                    zero4
                }
            };

            let src_base = stage * 256;
            #[unroll]
            for kk in 0..16usize {
                let base = src_base + kk * 16;
                let a0 = as_tile[base + (tx ^ kk)];
                let b0 = bs_tile[base + (ty ^ kk)];
                c0 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
                c1 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
                c2 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
                c3 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            }

            let next_stage = 1usize - stage;
            let dst_base = next_stage * 256;
            if comptime!(!trans_a) {
                as_tile[dst_base + kk_nt * 16 + (v_nt ^ kk_nt)] = pref_a;
            } else {
                as_tile[dst_base + kk_t * 16 + (cg_t ^ kk_t)] =
                    transpose_4x4_plane::<F>(pref_a, lane, 2u32);
            }
            if comptime!(trans_b) {
                bs_tile[dst_base + kk_nt * 16 + (v_nt ^ kk_nt)] = pref_b;
            } else {
                bs_tile[dst_base + kk_t * 16 + (cg_t ^ kk_t)] =
                    transpose_4x4_plane::<F>(pref_b, lane, 2u32);
            }

            sync_cube();
            stage = next_stage;
            k0 = k_next;
        }

        let src_base = stage * 256;
        #[unroll]
        for kk in 0..16usize {
            let base = src_base + kk * 16;
            let a0 = as_tile[base + (tx ^ kk)];
            let b0 = bs_tile[base + (ty ^ kk)];
            c0 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c1 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c2 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c3 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
        }
    }

    let r4 = row_start4 + tx;
    let g0 = col_start + ty * 4;
    if comptime!(!is_splitk) {
        let alpha4 = Vector::<F, Const<4>>::new(alpha);
        let beta4 = Vector::<F, Const<4>>::new(beta);
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0,
            m4,
            n,
            alpha4,
            beta4,
            c0,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 1,
            m4,
            n,
            alpha4,
            beta4,
            c1,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 2,
            m4,
            n,
            alpha4,
            beta4,
            c2,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 3,
            m4,
            n,
            alpha4,
            beta4,
            c3,
            beta_is_zero,
        );
    } else {
        let p_base = slice * (m4 * n);
        let one4 = Vector::<F, Const<4>>::new(F::new(1.0_f32));
        write_c_vec4(c, p_base, m4, r4, g0, m4, n, one4, zero4, c0, true);
        write_c_vec4(c, p_base, m4, r4, g0 + 1, m4, n, one4, zero4, c1, true);
        write_c_vec4(c, p_base, m4, r4, g0 + 2, m4, n, one4, zero4, c2, true);
        write_c_vec4(c, p_base, m4, r4, g0 + 3, m4, n, one4, zero4, c3, true);
    }
}

/// Double-buffered 128-bit vectorized `64×32×16` (`4×4`/thread, 128 threads/CTA, 12 KB smem)
/// tall-skinny GEMM kernel for narrow-`N` (`n <= 32`) `f32` products (e.g. randomized SVD,
/// block Krylov, and tall-skinny subspace projections).
///
/// Eliminates the >50% idle N-tile threads of `64×64` when `n <= 32` while maintaining 100%
/// coalesced `LDG.128` / `STG.128` and 2-stage software-pipelined prefetching.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_tile64x32_vec4_kernel<F: Float + CubeElement>(
    a: &[Vector<F, Const<4>>],
    b: &[Vector<F, Const<4>>],
    c: &mut [Vector<F, Const<4>>],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    k_chunk_u32: u32,
    a_off4_u32: u32,
    lda4_u32: u32,
    b_off4_u32: u32,
    ldb4_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] is_splitk: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize; // 0..15 (16 vec4 = 64 rows)
    let ty = UNIT_POS_Y as usize; // 0..7  (8 vec4 = 32 cols)
    let tid = ty * 16 + tx; // 0..127 (4 warps)
    let lane = (tid & 31) as u32;

    let m = m_u32 as usize;
    let m4 = m >> 2usize;
    let n = n_u32 as usize;
    let n4 = n >> 2usize;
    let k = k_u32 as usize;
    let a_off4 = a_off4_u32 as usize;
    let lda4 = lda4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let c_off4 = c_off4_u32 as usize;
    let ldc4 = ldc4_u32 as usize;

    let row_start4 = (CUBE_POS_X as usize) * 16;
    let row_start = row_start4 * 4;
    let col_start4 = (CUBE_POS_Y as usize) * 8;
    let col_start = col_start4 * 4;

    let mut slice = 0usize;
    let mut k_start = 0usize;
    let mut k_end = k;
    if comptime!(is_splitk) {
        slice = CUBE_POS_Z as usize;
        k_start = slice * (k_chunk_u32 as usize);
        k_end = k_start + (k_chunk_u32 as usize);
        if k_end > k {
            k_end = k;
        }
    }
    let k_end4 = k_end >> 2usize;

    // 2 stages × 16 K × 16 row-vec4 (8 KB) + 2 stages × 16 K × 8 col-vec4 (4 KB) = 12 KB
    let mut as_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);
    let mut bs_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(256usize);

    let zero4 = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    let mut c0 = zero4;
    let mut c1 = zero4;
    let mut c2 = zero4;
    let mut c3 = zero4;

    // Loader coordinates (128 threads: 2 vec4 loads of A, 1 vec4 load of B per K-step).
    let v_a = tid & 15;
    let kk_a0 = tid >> 4usize;
    let kk_a1 = kk_a0 + 8;

    let v_b = tid & 7;
    let kk_b = tid >> 3usize;

    let kh_t = tid & 3;
    let col_t0 = tid >> 2usize;
    let col_t1 = col_t0 + 32;
    let r_t = (tid >> 2usize) & 3;
    let cg_t0 = tid >> 4usize;
    let cg_t1 = cg_t0 + 8;
    let kk_t = kh_t * 4 + r_t;

    if k_start < k_end {
        if comptime!(!trans_a) {
            let g_row4 = row_start4 + v_a;
            let g_k0 = k_start + kk_a0;
            let g_k1 = k_start + kk_a1;
            let va0 = if g_row4 < m4 && g_k0 < k_end {
                a[a_off4 + g_row4 + g_k0 * lda4]
            } else {
                zero4
            };
            let va1 = if g_row4 < m4 && g_k1 < k_end {
                a[a_off4 + g_row4 + g_k1 * lda4]
            } else {
                zero4
            };
            as_tile[kk_a0 * 16 + (v_a ^ kk_a0)] = va0;
            as_tile[kk_a1 * 16 + (v_a ^ kk_a1)] = va1;
        } else {
            let g_r0 = row_start + col_t0;
            let g_r1 = row_start + col_t1;
            let g_k4 = (k_start >> 2usize) + kh_t;
            let raw0 = if g_r0 < m && g_k4 < k_end4 {
                a[a_off4 + g_k4 + g_r0 * lda4]
            } else {
                zero4
            };
            let raw1 = if g_r1 < m && g_k4 < k_end4 {
                a[a_off4 + g_k4 + g_r1 * lda4]
            } else {
                zero4
            };
            as_tile[kk_t * 16 + (cg_t0 ^ kk_t)] = transpose_4x4_plane::<F>(raw0, lane, 2u32);
            as_tile[kk_t * 16 + (cg_t1 ^ kk_t)] = transpose_4x4_plane::<F>(raw1, lane, 2u32);
        }

        if comptime!(trans_b) {
            let g_col4 = col_start4 + v_b;
            let g_k = k_start + kk_b;
            let vb = if g_col4 < n4 && g_k < k_end {
                b[b_off4 + g_col4 + g_k * ldb4]
            } else {
                zero4
            };
            bs_tile[kk_b * 8 + (v_b ^ (kk_b & 7))] = vb;
        } else {
            let g_col = col_start + col_t0;
            let g_k4 = (k_start >> 2usize) + kh_t;
            let raw = if g_col < n && g_k4 < k_end4 {
                b[b_off4 + g_k4 + g_col * ldb4]
            } else {
                zero4
            };
            bs_tile[kk_t * 8 + (cg_t0 ^ (kk_t & 7))] = transpose_4x4_plane::<F>(raw, lane, 2u32);
        }

        sync_cube();

        let mut stage = 0usize;
        let mut k0 = k_start;
        while k0 + TILE_K < k_end {
            let k_next = k0 + TILE_K;
            let (pref_a0, pref_a1) = if comptime!(!trans_a) {
                let g_row4 = row_start4 + v_a;
                let g_k0 = k_next + kk_a0;
                let g_k1 = k_next + kk_a1;
                let va0 = if g_row4 < m4 && g_k0 < k_end {
                    a[a_off4 + g_row4 + g_k0 * lda4]
                } else {
                    zero4
                };
                let va1 = if g_row4 < m4 && g_k1 < k_end {
                    a[a_off4 + g_row4 + g_k1 * lda4]
                } else {
                    zero4
                };
                (va0, va1)
            } else {
                let g_r0 = row_start + col_t0;
                let g_r1 = row_start + col_t1;
                let g_k4 = (k_next >> 2usize) + kh_t;
                let raw0 = if g_r0 < m && g_k4 < k_end4 {
                    a[a_off4 + g_k4 + g_r0 * lda4]
                } else {
                    zero4
                };
                let raw1 = if g_r1 < m && g_k4 < k_end4 {
                    a[a_off4 + g_k4 + g_r1 * lda4]
                } else {
                    zero4
                };
                (raw0, raw1)
            };

            let pref_b = if comptime!(trans_b) {
                let g_col4 = col_start4 + v_b;
                let g_k = k_next + kk_b;
                if g_col4 < n4 && g_k < k_end {
                    b[b_off4 + g_col4 + g_k * ldb4]
                } else {
                    zero4
                }
            } else {
                let g_col = col_start + col_t0;
                let g_k4 = (k_next >> 2usize) + kh_t;
                if g_col < n && g_k4 < k_end4 {
                    b[b_off4 + g_k4 + g_col * ldb4]
                } else {
                    zero4
                }
            };

            let src_a = stage * 256;
            let src_b = stage * 128;
            #[unroll]
            for kk in 0..16usize {
                let a0 = as_tile[src_a + kk * 16 + (tx ^ kk)];
                let b0 = bs_tile[src_b + kk * 8 + (ty ^ (kk & 7))];
                c0 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
                c1 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
                c2 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
                c3 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            }

            let next_stage = 1usize - stage;
            let dst_a = next_stage * 256;
            let dst_b = next_stage * 128;
            if comptime!(!trans_a) {
                as_tile[dst_a + kk_a0 * 16 + (v_a ^ kk_a0)] = pref_a0;
                as_tile[dst_a + kk_a1 * 16 + (v_a ^ kk_a1)] = pref_a1;
            } else {
                as_tile[dst_a + kk_t * 16 + (cg_t0 ^ kk_t)] =
                    transpose_4x4_plane::<F>(pref_a0, lane, 2u32);
                as_tile[dst_a + kk_t * 16 + (cg_t1 ^ kk_t)] =
                    transpose_4x4_plane::<F>(pref_a1, lane, 2u32);
            }
            if comptime!(trans_b) {
                bs_tile[dst_b + kk_b * 8 + (v_b ^ (kk_b & 7))] = pref_b;
            } else {
                bs_tile[dst_b + kk_t * 8 + (cg_t0 ^ (kk_t & 7))] =
                    transpose_4x4_plane::<F>(pref_b, lane, 2u32);
            }

            sync_cube();
            stage = next_stage;
            k0 = k_next;
        }

        let src_a = stage * 256;
        let src_b = stage * 128;
        #[unroll]
        for kk in 0..16usize {
            let a0 = as_tile[src_a + kk * 16 + (tx ^ kk)];
            let b0 = bs_tile[src_b + kk * 8 + (ty ^ (kk & 7))];
            c0 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c1 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c2 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c3 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
        }
    }

    let r4 = row_start4 + tx;
    let g0 = col_start + ty * 4;
    if comptime!(!is_splitk) {
        let alpha4 = Vector::<F, Const<4>>::new(alpha);
        let beta4 = Vector::<F, Const<4>>::new(beta);
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0,
            m4,
            n,
            alpha4,
            beta4,
            c0,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 1,
            m4,
            n,
            alpha4,
            beta4,
            c1,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 2,
            m4,
            n,
            alpha4,
            beta4,
            c2,
            beta_is_zero,
        );
        write_c_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 3,
            m4,
            n,
            alpha4,
            beta4,
            c3,
            beta_is_zero,
        );
    } else {
        let p_base = slice * (m4 * n);
        let one4 = Vector::<F, Const<4>>::new(F::new(1.0_f32));
        write_c_vec4(c, p_base, m4, r4, g0, m4, n, one4, zero4, c0, true);
        write_c_vec4(c, p_base, m4, r4, g0 + 1, m4, n, one4, zero4, c1, true);
        write_c_vec4(c, p_base, m4, r4, g0 + 2, m4, n, one4, zero4, c2, true);
        write_c_vec4(c, p_base, m4, r4, g0 + 3, m4, n, one4, zero4, c3, true);
    }
}

/// Double-buffered 128-bit vectorized `128×128×8` (`8×8`/thread) SYRK kernel with compact
/// triangular 1D block dispatch and optional Split-K.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_tile128_vec4_kernel<F: Float + CubeElement>(
    a: &[Vector<F, Const<4>>],
    b: &[Vector<F, Const<4>>],
    c: &mut [Vector<F, Const<4>>],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
    k_u32: u32,
    k_chunk_u32: u32,
    a_off4_u32: u32,
    lda4_u32: u32,
    b_off4_u32: u32,
    ldb4_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] trans_a: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] is_splitk: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let (bx, by) = decode_tri_block(CUBE_POS_X as usize, is_lower);

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;
    let lane = (tid & 31) as u32;

    let n = n_u32 as usize;
    let n4 = n >> 2usize;
    let k = k_u32 as usize;
    let a_off4 = a_off4_u32 as usize;
    let lda4 = lda4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let c_off4 = c_off4_u32 as usize;
    let ldc4 = ldc4_u32 as usize;

    let row_start4 = bx * 32;
    let row_start = row_start4 * 4;
    let col_start4 = by * 32;
    let col_start = col_start4 * 4;

    let mut slice = 0usize;
    let mut k_start = 0usize;
    let mut k_end = k;
    if comptime!(is_splitk) {
        slice = CUBE_POS_Z as usize;
        k_start = slice * (k_chunk_u32 as usize);
        k_end = k_start + (k_chunk_u32 as usize);
        if k_end > k {
            k_end = k;
        }
    }
    let k_end4 = k_end >> 2usize;

    let mut as_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);
    let mut bs_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);

    let zero4 = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    let mut c00 = zero4;
    let mut c01 = zero4;
    let mut c02 = zero4;
    let mut c03 = zero4;
    let mut c04 = zero4;
    let mut c05 = zero4;
    let mut c06 = zero4;
    let mut c07 = zero4;
    let mut c10 = zero4;
    let mut c11 = zero4;
    let mut c12 = zero4;
    let mut c13 = zero4;
    let mut c14 = zero4;
    let mut c15 = zero4;
    let mut c16 = zero4;
    let mut c17 = zero4;

    let v_nt = tid & 31;
    let kk_nt = tid >> 5usize;
    let kh_t = tid & 1;
    let col_t = tid >> 1usize;
    let r_t = (tid >> 1usize) & 3;
    let cg_t = tid >> 3usize;
    let kk_t = kh_t * 4 + r_t;

    if k_start < k_end {
        if comptime!(!trans_a) {
            let g_row4 = row_start4 + v_nt;
            let g_col4 = col_start4 + v_nt;
            let g_k = k_start + kk_nt;
            let va = if g_row4 < n4 && g_k < k_end {
                a[a_off4 + g_row4 + g_k * lda4]
            } else {
                zero4
            };
            let vb = if g_col4 < n4 && g_k < k_end {
                b[b_off4 + g_col4 + g_k * ldb4]
            } else {
                zero4
            };
            let idx = kk_nt * 32 + (v_nt ^ kk_nt);
            as_tile[idx] = va;
            bs_tile[idx] = vb;
        } else {
            let g_row = row_start + col_t;
            let g_col = col_start + col_t;
            let g_k4 = (k_start >> 2usize) + kh_t;
            let raw_a = if g_row < n && g_k4 < k_end4 {
                a[a_off4 + g_k4 + g_row * lda4]
            } else {
                zero4
            };
            let raw_b = if g_col < n && g_k4 < k_end4 {
                b[b_off4 + g_k4 + g_col * ldb4]
            } else {
                zero4
            };
            let idx = kk_t * 32 + (cg_t ^ kk_t);
            as_tile[idx] = transpose_4x4_plane::<F>(raw_a, lane, 1u32);
            bs_tile[idx] = transpose_4x4_plane::<F>(raw_b, lane, 1u32);
        }

        sync_cube();

        let mut a0 = as_tile[tx];
        let mut a1 = as_tile[tx + 16];
        let mut b0 = bs_tile[ty];
        let mut b1 = bs_tile[ty + 16];

        let mut stage = 0usize;
        let mut k0 = k_start;
        while k0 + TILE128_K < k_end {
            let k_next = k0 + TILE128_K;
            let (pref_a, pref_b) = if comptime!(!trans_a) {
                let g_row4 = row_start4 + v_nt;
                let g_col4 = col_start4 + v_nt;
                let g_k = k_next + kk_nt;
                let va = if g_row4 < n4 && g_k < k_end {
                    a[a_off4 + g_row4 + g_k * lda4]
                } else {
                    zero4
                };
                let vb = if g_col4 < n4 && g_k < k_end {
                    b[b_off4 + g_col4 + g_k * ldb4]
                } else {
                    zero4
                };
                (va, vb)
            } else {
                let g_row = row_start + col_t;
                let g_col = col_start + col_t;
                let g_k4 = (k_next >> 2usize) + kh_t;
                let raw_a = if g_row < n && g_k4 < k_end4 {
                    a[a_off4 + g_k4 + g_row * lda4]
                } else {
                    zero4
                };
                let raw_b = if g_col < n && g_k4 < k_end4 {
                    b[b_off4 + g_k4 + g_col * ldb4]
                } else {
                    zero4
                };
                (raw_a, raw_b)
            };

            let src_base = stage * 256;
            #[unroll]
            for kk in 0..7usize {
                let kn = kk + 1;
                let base_n = src_base + kn * 32;
                let na0 = as_tile[base_n + (tx ^ kn)];
                let na1 = as_tile[base_n + ((tx + 16) ^ kn)];
                let nb0 = bs_tile[base_n + (ty ^ kn)];
                let nb1 = bs_tile[base_n + ((ty + 16) ^ kn)];

                c00 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
                c01 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
                c02 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
                c03 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
                c04 += a0 * Vector::<F, Const<4>>::new(b1.extract(0usize));
                c05 += a0 * Vector::<F, Const<4>>::new(b1.extract(1usize));
                c06 += a0 * Vector::<F, Const<4>>::new(b1.extract(2usize));
                c07 += a0 * Vector::<F, Const<4>>::new(b1.extract(3usize));

                c10 += a1 * Vector::<F, Const<4>>::new(b0.extract(0usize));
                c11 += a1 * Vector::<F, Const<4>>::new(b0.extract(1usize));
                c12 += a1 * Vector::<F, Const<4>>::new(b0.extract(2usize));
                c13 += a1 * Vector::<F, Const<4>>::new(b0.extract(3usize));
                c14 += a1 * Vector::<F, Const<4>>::new(b1.extract(0usize));
                c15 += a1 * Vector::<F, Const<4>>::new(b1.extract(1usize));
                c16 += a1 * Vector::<F, Const<4>>::new(b1.extract(2usize));
                c17 += a1 * Vector::<F, Const<4>>::new(b1.extract(3usize));

                a0 = na0;
                a1 = na1;
                b0 = nb0;
                b1 = nb1;
            }

            let next_stage = 1usize - stage;
            let dst_base = next_stage * 256;
            if comptime!(!trans_a) {
                let idx = dst_base + kk_nt * 32 + (v_nt ^ kk_nt);
                as_tile[idx] = pref_a;
                bs_tile[idx] = pref_b;
            } else {
                let idx = dst_base + kk_t * 32 + (cg_t ^ kk_t);
                as_tile[idx] = transpose_4x4_plane::<F>(pref_a, lane, 1u32);
                bs_tile[idx] = transpose_4x4_plane::<F>(pref_b, lane, 1u32);
            }

            c00 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c01 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c02 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c03 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            c04 += a0 * Vector::<F, Const<4>>::new(b1.extract(0usize));
            c05 += a0 * Vector::<F, Const<4>>::new(b1.extract(1usize));
            c06 += a0 * Vector::<F, Const<4>>::new(b1.extract(2usize));
            c07 += a0 * Vector::<F, Const<4>>::new(b1.extract(3usize));

            c10 += a1 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c11 += a1 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c12 += a1 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c13 += a1 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            c14 += a1 * Vector::<F, Const<4>>::new(b1.extract(0usize));
            c15 += a1 * Vector::<F, Const<4>>::new(b1.extract(1usize));
            c16 += a1 * Vector::<F, Const<4>>::new(b1.extract(2usize));
            c17 += a1 * Vector::<F, Const<4>>::new(b1.extract(3usize));

            sync_cube();
            stage = next_stage;
            k0 = k_next;

            a0 = as_tile[dst_base + tx];
            a1 = as_tile[dst_base + tx + 16];
            b0 = bs_tile[dst_base + ty];
            b1 = bs_tile[dst_base + ty + 16];
        }

        let src_base = stage * 256;
        #[unroll]
        for kk in 0..7usize {
            let kn = kk + 1;
            let base_n = src_base + kn * 32;
            let na0 = as_tile[base_n + (tx ^ kn)];
            let na1 = as_tile[base_n + ((tx + 16) ^ kn)];
            let nb0 = bs_tile[base_n + (ty ^ kn)];
            let nb1 = bs_tile[base_n + ((ty + 16) ^ kn)];

            c00 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c01 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c02 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c03 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            c04 += a0 * Vector::<F, Const<4>>::new(b1.extract(0usize));
            c05 += a0 * Vector::<F, Const<4>>::new(b1.extract(1usize));
            c06 += a0 * Vector::<F, Const<4>>::new(b1.extract(2usize));
            c07 += a0 * Vector::<F, Const<4>>::new(b1.extract(3usize));

            c10 += a1 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c11 += a1 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c12 += a1 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c13 += a1 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            c14 += a1 * Vector::<F, Const<4>>::new(b1.extract(0usize));
            c15 += a1 * Vector::<F, Const<4>>::new(b1.extract(1usize));
            c16 += a1 * Vector::<F, Const<4>>::new(b1.extract(2usize));
            c17 += a1 * Vector::<F, Const<4>>::new(b1.extract(3usize));

            a0 = na0;
            a1 = na1;
            b0 = nb0;
            b1 = nb1;
        }

        c00 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
        c01 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
        c02 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
        c03 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
        c04 += a0 * Vector::<F, Const<4>>::new(b1.extract(0usize));
        c05 += a0 * Vector::<F, Const<4>>::new(b1.extract(1usize));
        c06 += a0 * Vector::<F, Const<4>>::new(b1.extract(2usize));
        c07 += a0 * Vector::<F, Const<4>>::new(b1.extract(3usize));

        c10 += a1 * Vector::<F, Const<4>>::new(b0.extract(0usize));
        c11 += a1 * Vector::<F, Const<4>>::new(b0.extract(1usize));
        c12 += a1 * Vector::<F, Const<4>>::new(b0.extract(2usize));
        c13 += a1 * Vector::<F, Const<4>>::new(b0.extract(3usize));
        c14 += a1 * Vector::<F, Const<4>>::new(b1.extract(0usize));
        c15 += a1 * Vector::<F, Const<4>>::new(b1.extract(1usize));
        c16 += a1 * Vector::<F, Const<4>>::new(b1.extract(2usize));
        c17 += a1 * Vector::<F, Const<4>>::new(b1.extract(3usize));
    }

    let r4_0 = row_start4 + tx;
    let r4_1 = r4_0 + 16;
    let g0 = col_start + ty * 4;
    let g1 = g0 + 1;
    let g2 = g0 + 2;
    let g3 = g0 + 3;
    let g4 = g0 + 64;
    let g5 = g4 + 1;
    let g6 = g4 + 2;
    let g7 = g4 + 3;

    if comptime!(!is_splitk) {
        let alpha4 = Vector::<F, Const<4>>::new(alpha);
        let beta4 = Vector::<F, Const<4>>::new(beta);
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g0,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c00,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g1,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c01,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g2,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c02,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g3,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c03,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g4,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c04,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g5,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c05,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g6,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c06,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_0,
            g7,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c07,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g0,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c10,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g1,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c11,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g2,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c12,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g3,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c13,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g4,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c14,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g5,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c15,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g6,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c16,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4_1,
            g7,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c17,
            is_lower,
            beta_is_zero,
        );
    } else {
        let p_base = slice * (n4 * n);
        let one4 = Vector::<F, Const<4>>::new(F::new(1.0_f32));
        write_c_vec4(c, p_base, n4, r4_0, g0, n4, n, one4, zero4, c00, true);
        write_c_vec4(c, p_base, n4, r4_0, g1, n4, n, one4, zero4, c01, true);
        write_c_vec4(c, p_base, n4, r4_0, g2, n4, n, one4, zero4, c02, true);
        write_c_vec4(c, p_base, n4, r4_0, g3, n4, n, one4, zero4, c03, true);
        write_c_vec4(c, p_base, n4, r4_0, g4, n4, n, one4, zero4, c04, true);
        write_c_vec4(c, p_base, n4, r4_0, g5, n4, n, one4, zero4, c05, true);
        write_c_vec4(c, p_base, n4, r4_0, g6, n4, n, one4, zero4, c06, true);
        write_c_vec4(c, p_base, n4, r4_0, g7, n4, n, one4, zero4, c07, true);
        write_c_vec4(c, p_base, n4, r4_1, g0, n4, n, one4, zero4, c10, true);
        write_c_vec4(c, p_base, n4, r4_1, g1, n4, n, one4, zero4, c11, true);
        write_c_vec4(c, p_base, n4, r4_1, g2, n4, n, one4, zero4, c12, true);
        write_c_vec4(c, p_base, n4, r4_1, g3, n4, n, one4, zero4, c13, true);
        write_c_vec4(c, p_base, n4, r4_1, g4, n4, n, one4, zero4, c14, true);
        write_c_vec4(c, p_base, n4, r4_1, g5, n4, n, one4, zero4, c15, true);
        write_c_vec4(c, p_base, n4, r4_1, g6, n4, n, one4, zero4, c16, true);
        write_c_vec4(c, p_base, n4, r4_1, g7, n4, n, one4, zero4, c17, true);
    }
}

/// Double-buffered 128-bit vectorized `64×64×16` (`4×4`/thread) SYRK kernel with compact
/// triangular 1D block dispatch and optional Split-K.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_tile64_vec4_kernel<F: Float + CubeElement>(
    a: &[Vector<F, Const<4>>],
    b: &[Vector<F, Const<4>>],
    c: &mut [Vector<F, Const<4>>],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
    k_u32: u32,
    k_chunk_u32: u32,
    a_off4_u32: u32,
    lda4_u32: u32,
    b_off4_u32: u32,
    ldb4_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] trans_a: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] is_splitk: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let (bx, by) = decode_tri_block(CUBE_POS_X as usize, is_lower);

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;
    let lane = (tid & 31) as u32;

    let n = n_u32 as usize;
    let n4 = n >> 2usize;
    let k = k_u32 as usize;
    let a_off4 = a_off4_u32 as usize;
    let lda4 = lda4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let c_off4 = c_off4_u32 as usize;
    let ldc4 = ldc4_u32 as usize;

    let row_start4 = bx * 16;
    let row_start = row_start4 * 4;
    let col_start4 = by * 16;
    let col_start = col_start4 * 4;

    let mut slice = 0usize;
    let mut k_start = 0usize;
    let mut k_end = k;
    if comptime!(is_splitk) {
        slice = CUBE_POS_Z as usize;
        k_start = slice * (k_chunk_u32 as usize);
        k_end = k_start + (k_chunk_u32 as usize);
        if k_end > k {
            k_end = k;
        }
    }
    let k_end4 = k_end >> 2usize;

    let mut as_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);
    let mut bs_tile = Shared::<[Vector<F, Const<4>>]>::new_slice(512usize);

    let zero4 = Vector::<F, Const<4>>::new(F::new(0.0_f32));
    let mut c0 = zero4;
    let mut c1 = zero4;
    let mut c2 = zero4;
    let mut c3 = zero4;

    let v_nt = tid & 15;
    let kk_nt = tid >> 4usize;
    let kh_t = tid & 3;
    let col_t = tid >> 2usize;
    let r_t = (tid >> 2usize) & 3;
    let cg_t = tid >> 4usize;
    let kk_t = kh_t * 4 + r_t;

    if k_start < k_end {
        if comptime!(!trans_a) {
            let g_row4 = row_start4 + v_nt;
            let g_col4 = col_start4 + v_nt;
            let g_k = k_start + kk_nt;
            let va = if g_row4 < n4 && g_k < k_end {
                a[a_off4 + g_row4 + g_k * lda4]
            } else {
                zero4
            };
            let vb = if g_col4 < n4 && g_k < k_end {
                b[b_off4 + g_col4 + g_k * ldb4]
            } else {
                zero4
            };
            let idx = kk_nt * 16 + (v_nt ^ kk_nt);
            as_tile[idx] = va;
            bs_tile[idx] = vb;
        } else {
            let g_row = row_start + col_t;
            let g_col = col_start + col_t;
            let g_k4 = (k_start >> 2usize) + kh_t;
            let raw_a = if g_row < n && g_k4 < k_end4 {
                a[a_off4 + g_k4 + g_row * lda4]
            } else {
                zero4
            };
            let raw_b = if g_col < n && g_k4 < k_end4 {
                b[b_off4 + g_k4 + g_col * ldb4]
            } else {
                zero4
            };
            let idx = kk_t * 16 + (cg_t ^ kk_t);
            as_tile[idx] = transpose_4x4_plane::<F>(raw_a, lane, 2u32);
            bs_tile[idx] = transpose_4x4_plane::<F>(raw_b, lane, 2u32);
        }

        sync_cube();

        let mut stage = 0usize;
        let mut k0 = k_start;
        while k0 + TILE_K < k_end {
            let k_next = k0 + TILE_K;
            let (pref_a, pref_b) = if comptime!(!trans_a) {
                let g_row4 = row_start4 + v_nt;
                let g_col4 = col_start4 + v_nt;
                let g_k = k_next + kk_nt;
                let va = if g_row4 < n4 && g_k < k_end {
                    a[a_off4 + g_row4 + g_k * lda4]
                } else {
                    zero4
                };
                let vb = if g_col4 < n4 && g_k < k_end {
                    b[b_off4 + g_col4 + g_k * ldb4]
                } else {
                    zero4
                };
                (va, vb)
            } else {
                let g_row = row_start + col_t;
                let g_col = col_start + col_t;
                let g_k4 = (k_next >> 2usize) + kh_t;
                let raw_a = if g_row < n && g_k4 < k_end4 {
                    a[a_off4 + g_k4 + g_row * lda4]
                } else {
                    zero4
                };
                let raw_b = if g_col < n && g_k4 < k_end4 {
                    b[b_off4 + g_k4 + g_col * ldb4]
                } else {
                    zero4
                };
                (raw_a, raw_b)
            };

            let src_base = stage * 256;
            #[unroll]
            for kk in 0..16usize {
                let base = src_base + kk * 16;
                let a0 = as_tile[base + (tx ^ kk)];
                let b0 = bs_tile[base + (ty ^ kk)];
                c0 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
                c1 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
                c2 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
                c3 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
            }

            let next_stage = 1usize - stage;
            let dst_base = next_stage * 256;
            if comptime!(!trans_a) {
                let idx = dst_base + kk_nt * 16 + (v_nt ^ kk_nt);
                as_tile[idx] = pref_a;
                bs_tile[idx] = pref_b;
            } else {
                let idx = dst_base + kk_t * 16 + (cg_t ^ kk_t);
                as_tile[idx] = transpose_4x4_plane::<F>(pref_a, lane, 2u32);
                bs_tile[idx] = transpose_4x4_plane::<F>(pref_b, lane, 2u32);
            }

            sync_cube();
            stage = next_stage;
            k0 = k_next;
        }

        let src_base = stage * 256;
        #[unroll]
        for kk in 0..16usize {
            let base = src_base + kk * 16;
            let a0 = as_tile[base + (tx ^ kk)];
            let b0 = bs_tile[base + (ty ^ kk)];
            c0 += a0 * Vector::<F, Const<4>>::new(b0.extract(0usize));
            c1 += a0 * Vector::<F, Const<4>>::new(b0.extract(1usize));
            c2 += a0 * Vector::<F, Const<4>>::new(b0.extract(2usize));
            c3 += a0 * Vector::<F, Const<4>>::new(b0.extract(3usize));
        }
    }

    let r4 = row_start4 + tx;
    let g0 = col_start + ty * 4;
    if comptime!(!is_splitk) {
        let alpha4 = Vector::<F, Const<4>>::new(alpha);
        let beta4 = Vector::<F, Const<4>>::new(beta);
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c0,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 1,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c1,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 2,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c2,
            is_lower,
            beta_is_zero,
        );
        write_syrk_vec4(
            c,
            c_off4,
            ldc4,
            r4,
            g0 + 3,
            n4,
            n,
            alpha,
            beta,
            alpha4,
            beta4,
            c3,
            is_lower,
            beta_is_zero,
        );
    } else {
        let p_base = slice * (n4 * n);
        let one4 = Vector::<F, Const<4>>::new(F::new(1.0_f32));
        write_c_vec4(c, p_base, n4, r4, g0, n4, n, one4, zero4, c0, true);
        write_c_vec4(c, p_base, n4, r4, g0 + 1, n4, n, one4, zero4, c1, true);
        write_c_vec4(c, p_base, n4, r4, g0 + 2, n4, n, one4, zero4, c2, true);
        write_c_vec4(c, p_base, n4, r4, g0 + 3, n4, n, one4, zero4, c3, true);
    }
}

/// Vectorized Split-K reduction for `gemm` (`partials[slices × m4 × n]` → `C`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn splitk_reduce_vec4_kernel<F: Float + CubeElement>(
    partials: &[Vector<F, Const<4>>],
    c: &mut [Vector<F, Const<4>>],
    alpha: InputScalar,
    beta: InputScalar,
    m4_u32: u32,
    n_u32: u32,
    slices_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let idx = ABSOLUTE_POS;
    let m4 = m4_u32 as usize;
    let n = n_u32 as usize;
    let total = m4 * n;
    if idx < total {
        let slices = slices_u32 as usize;
        let mut sum = Vector::<F, Const<4>>::new(F::new(0.0_f32));
        let mut s = 0usize;
        while s < slices {
            sum += partials[s * total + idx];
            s += 1;
        }
        let row4 = idx % m4;
        let col = idx / m4;
        let c_idx = (c_off4_u32 as usize) + row4 + col * (ldc4_u32 as usize);
        let alpha4 = Vector::<F, Const<4>>::new(alpha);
        if comptime!(beta_is_zero) {
            c[c_idx] = alpha4 * sum;
        } else {
            let beta4 = Vector::<F, Const<4>>::new(beta);
            c[c_idx] = alpha4 * sum + beta4 * c[c_idx];
        }
    }
}

/// Vectorized Split-K reduction for `syrk` (`partials[slices × n4 × n]` → active triangle of `C`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_splitk_reduce_vec4_kernel<F: Float + CubeElement>(
    partials: &[Vector<F, Const<4>>],
    c: &mut [Vector<F, Const<4>>],
    alpha: InputScalar,
    beta: InputScalar,
    n4_u32: u32,
    n_u32: u32,
    slices_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let idx = ABSOLUTE_POS;
    let n4 = n4_u32 as usize;
    let n = n_u32 as usize;
    let total = n4 * n;
    if idx < total {
        let row4 = idx % n4;
        let col = idx / n4;
        let row0 = row4 * 4;
        let active = if comptime!(is_lower) {
            row0 + 3 >= col
        } else {
            row0 <= col
        };
        if active {
            let slices = slices_u32 as usize;
            let mut sum = Vector::<F, Const<4>>::new(F::new(0.0_f32));
            let mut s = 0usize;
            while s < slices {
                sum += partials[s * total + idx];
                s += 1;
            }
            let alpha4 = Vector::<F, Const<4>>::new(alpha);
            let beta4 = Vector::<F, Const<4>>::new(beta);
            write_syrk_vec4(
                c,
                c_off4_u32 as usize,
                ldc4_u32 as usize,
                row4,
                col,
                n4,
                n,
                alpha,
                beta,
                alpha4,
                beta4,
                sum,
                is_lower,
                beta_is_zero,
            );
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_submatrix_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;

    let row_start = (CUBE_POS_X as usize) * TILE_M;
    let col_start = (CUBE_POS_Y as usize) * TILE_N;

    let mut as_tile = Shared::<[F]>::new_slice(TILE_K * TILE_PAD_M);
    let mut bs_tile = Shared::<[F]>::new_slice(TILE_K * TILE_PAD_N);

    let mut c00 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c02 = F::new(0.0_f32);
    let mut c03 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);
    let mut c12 = F::new(0.0_f32);
    let mut c13 = F::new(0.0_f32);
    let mut c20 = F::new(0.0_f32);
    let mut c21 = F::new(0.0_f32);
    let mut c22 = F::new(0.0_f32);
    let mut c23 = F::new(0.0_f32);
    let mut c30 = F::new(0.0_f32);
    let mut c31 = F::new(0.0_f32);
    let mut c32 = F::new(0.0_f32);
    let mut c33 = F::new(0.0_f32);

    let mut k0 = 0usize;
    while k0 < k {
        // Coalesced load of A tile into as_tile[kk * TILE_PAD_M + mm].
        if comptime!(!trans_a) {
            let mm = tid & 63;
            let kk_base = tid >> 6;
            let g_row = row_start + mm;
            #[unroll]
            for s in 0..4usize {
                let kk = kk_base + s * 4;
                let g_k = k0 + kk;
                as_tile[kk * TILE_PAD_M + mm] = if g_row < m && g_k < k {
                    a[a_off + g_row + g_k * lda]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let kk = tid & 15;
            let mm_base = tid >> 4;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..4usize {
                let mm = mm_base + s * 16;
                let g_row = row_start + mm;
                as_tile[kk * TILE_PAD_M + mm] = if g_row < m && g_k < k {
                    a[a_off + g_k + g_row * lda]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        // Coalesced load of B tile into bs_tile[kk * TILE_PAD_N + nn].
        if comptime!(!trans_b) {
            let kk = tid & 15;
            let nn_base = tid >> 4;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..4usize {
                let nn = nn_base + s * 16;
                let g_col = col_start + nn;
                bs_tile[kk * TILE_PAD_N + nn] = if g_k < k && g_col < n {
                    b[b_off + g_k + g_col * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let nn = tid & 63;
            let kk_base = tid >> 6;
            let g_col = col_start + nn;
            #[unroll]
            for s in 0..4usize {
                let kk = kk_base + s * 4;
                let g_k = k0 + kk;
                bs_tile[kk * TILE_PAD_N + nn] = if g_k < k && g_col < n {
                    b[b_off + g_col + g_k * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        sync_cube();

        #[unroll]
        for kk in 0..TILE_K {
            let a_base = kk * TILE_PAD_M;
            let b_base = kk * TILE_PAD_N;
            let a0 = as_tile[a_base + tx];
            let a1 = as_tile[a_base + tx + 16];
            let a2 = as_tile[a_base + tx + 32];
            let a3 = as_tile[a_base + tx + 48];
            let b0 = bs_tile[b_base + ty];
            let b1 = bs_tile[b_base + ty + 16];
            let b2 = bs_tile[b_base + ty + 32];
            let b3 = bs_tile[b_base + ty + 48];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c02 += a0 * b2;
            c03 += a0 * b3;
            c10 += a1 * b0;
            c11 += a1 * b1;
            c12 += a1 * b2;
            c13 += a1 * b3;
            c20 += a2 * b0;
            c21 += a2 * b1;
            c22 += a2 * b2;
            c23 += a2 * b3;
            c30 += a3 * b0;
            c31 += a3 * b1;
            c32 += a3 * b2;
            c33 += a3 * b3;
        }

        sync_cube();
        k0 += TILE_K;
    }

    let r0 = row_start + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let g0 = col_start + ty;
    let g1 = g0 + 16;
    let g2 = g0 + 32;
    let g3 = g0 + 48;

    write_c_elem(c, c_off, ldc, r0, g0, m, n, alpha, beta, c00, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g1, m, n, alpha, beta, c01, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g2, m, n, alpha, beta, c02, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g3, m, n, alpha, beta, c03, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g0, m, n, alpha, beta, c10, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g1, m, n, alpha, beta, c11, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g2, m, n, alpha, beta, c12, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g3, m, n, alpha, beta, c13, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g0, m, n, alpha, beta, c20, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g1, m, n, alpha, beta, c21, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g2, m, n, alpha, beta, c22, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g3, m, n, alpha, beta, c23, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g0, m, n, alpha, beta, c30, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g1, m, n, alpha, beta, c31, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g2, m, n, alpha, beta, c32, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g3, m, n, alpha, beta, c33, beta_is_zero);
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_tile32_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;

    let row_start = (CUBE_POS_X as usize) * TILE32;
    let col_start = (CUBE_POS_Y as usize) * TILE32;

    let mut as_tile = Shared::<[F]>::new_slice(TILE_K * TILE32_PAD);
    let mut bs_tile = Shared::<[F]>::new_slice(TILE_K * TILE32_PAD);

    let mut c00 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);

    let mut k0 = 0usize;
    while k0 < k {
        if comptime!(!trans_a) {
            let mm = tid & 31;
            let kk_base = tid >> 5;
            let g_row = row_start + mm;
            #[unroll]
            for s in 0..2usize {
                let kk = kk_base + s * 8;
                let g_k = k0 + kk;
                as_tile[kk * TILE32_PAD + mm] = if g_row < m && g_k < k {
                    a[a_off + g_row + g_k * lda]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let kk = tid & 15;
            let mm_base = tid >> 4;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..2usize {
                let mm = mm_base + s * 16;
                let g_row = row_start + mm;
                as_tile[kk * TILE32_PAD + mm] = if g_row < m && g_k < k {
                    a[a_off + g_k + g_row * lda]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        if comptime!(!trans_b) {
            let kk = tid & 15;
            let nn_base = tid >> 4;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..2usize {
                let nn = nn_base + s * 16;
                let g_col = col_start + nn;
                bs_tile[kk * TILE32_PAD + nn] = if g_k < k && g_col < n {
                    b[b_off + g_k + g_col * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let nn = tid & 31;
            let kk_base = tid >> 5;
            let g_col = col_start + nn;
            #[unroll]
            for s in 0..2usize {
                let kk = kk_base + s * 8;
                let g_k = k0 + kk;
                bs_tile[kk * TILE32_PAD + nn] = if g_k < k && g_col < n {
                    b[b_off + g_col + g_k * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        sync_cube();

        #[unroll]
        for kk in 0..TILE_K {
            let base = kk * TILE32_PAD;
            let a0 = as_tile[base + tx];
            let a1 = as_tile[base + tx + 16];
            let b0 = bs_tile[base + ty];
            let b1 = bs_tile[base + ty + 16];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }

        sync_cube();
        k0 += TILE_K;
    }

    let r0 = row_start + tx;
    let r1 = r0 + 16;
    let g0 = col_start + ty;
    let g1 = g0 + 16;

    write_c_elem(c, c_off, ldc, r0, g0, m, n, alpha, beta, c00, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g1, m, n, alpha, beta, c01, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g0, m, n, alpha, beta, c10, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g1, m, n, alpha, beta, c11, beta_is_zero);
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_splitk_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    partials: &mut [F],
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    k_chunk_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let k_chunk = k_chunk_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;

    let row_start = (CUBE_POS_X as usize) * TILE16;
    let col_start = (CUBE_POS_Y as usize) * TILE16;
    let slice = CUBE_POS_Z as usize;

    let k_start = slice * k_chunk;
    let mut k_end = k_start + k_chunk;
    if k_end > k {
        k_end = k;
    }

    let mut as_tile = Shared::<[F]>::new_slice(TILE_K * TILE16_PAD);
    let mut bs_tile = Shared::<[F]>::new_slice(TILE_K * TILE16_PAD);

    let mut acc = F::new(0.0_f32);
    let mut k0 = k_start;
    while k0 < k_end {
        if comptime!(!trans_a) {
            let g_row = row_start + tx;
            let g_k = k0 + ty;
            as_tile[ty * TILE16_PAD + tx] = if g_row < m && g_k < k_end {
                a[a_off + g_row + g_k * lda]
            } else {
                F::new(0.0_f32)
            };
        } else {
            let g_k = k0 + tx;
            let g_row = row_start + ty;
            as_tile[tx * TILE16_PAD + ty] = if g_row < m && g_k < k_end {
                a[a_off + g_k + g_row * lda]
            } else {
                F::new(0.0_f32)
            };
        }

        if comptime!(!trans_b) {
            let g_k = k0 + tx;
            let g_col = col_start + ty;
            bs_tile[tx * TILE16_PAD + ty] = if g_k < k_end && g_col < n {
                b[b_off + g_k + g_col * ldb]
            } else {
                F::new(0.0_f32)
            };
        } else {
            let g_col = col_start + tx;
            let g_k = k0 + ty;
            bs_tile[ty * TILE16_PAD + tx] = if g_k < k_end && g_col < n {
                b[b_off + g_col + g_k * ldb]
            } else {
                F::new(0.0_f32)
            };
        }

        sync_cube();

        #[unroll]
        for kk in 0..TILE_K {
            let base = kk * TILE16_PAD;
            acc += as_tile[base + tx] * bs_tile[base + ty];
        }

        sync_cube();
        k0 += TILE_K;
    }

    let row = row_start + tx;
    let col = col_start + ty;
    if row < m && col < n {
        partials[slice * (m * n) + row + col * m] = acc;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn splitk_reduce_kernel<F: Float + CubeElement>(
    partials: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    slices_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let idx = ABSOLUTE_POS;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let mn = m * n;
    if idx < mn {
        let slices = slices_u32 as usize;
        let mut sum = F::new(0.0_f32);
        let mut s = 0usize;
        while s < slices {
            sum += partials[s * mn + idx];
            s += 1;
        }
        let row = idx % m;
        let col = idx / m;
        let c_idx = (c_offset as usize) + row + col * (ldc_u32 as usize);
        if comptime!(beta_is_zero) {
            c[c_idx] = alpha * sum;
        } else {
            c[c_idx] = alpha * sum + beta * c[c_idx];
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_tile32_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
    k_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] trans_a: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let (bx, by) = decode_tri_block(CUBE_POS_X as usize, is_lower);

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;

    let row_start = bx * TILE32;
    let col_start = by * TILE32;

    let mut as_tile = Shared::<[F]>::new_slice(TILE_K * TILE32_PAD);
    let mut bs_tile = Shared::<[F]>::new_slice(TILE_K * TILE32_PAD);

    let mut c00 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);

    let mut k0 = 0usize;
    while k0 < k {
        if comptime!(!trans_a) {
            let idx32 = tid & 31;
            let kk_base = tid >> 5;
            let g_row = row_start + idx32;
            let g_col = col_start + idx32;
            #[unroll]
            for s in 0..2usize {
                let kk = kk_base + s * 8;
                let g_k = k0 + kk;
                as_tile[kk * TILE32_PAD + idx32] = if g_row < n && g_k < k {
                    a[a_off + g_row + g_k * lda]
                } else {
                    F::new(0.0_f32)
                };
                bs_tile[kk * TILE32_PAD + idx32] = if g_col < n && g_k < k {
                    b[b_off + g_col + g_k * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let kk = tid & 15;
            let base = tid >> 4;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..2usize {
                let idx32 = base + s * 16;
                let g_row = row_start + idx32;
                let g_col = col_start + idx32;
                as_tile[kk * TILE32_PAD + idx32] = if g_row < n && g_k < k {
                    a[a_off + g_k + g_row * lda]
                } else {
                    F::new(0.0_f32)
                };
                bs_tile[kk * TILE32_PAD + idx32] = if g_col < n && g_k < k {
                    b[b_off + g_k + g_col * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        sync_cube();

        #[unroll]
        for kk in 0..TILE_K {
            let base = kk * TILE32_PAD;
            let a0 = as_tile[base + tx];
            let a1 = as_tile[base + tx + 16];
            let b0 = bs_tile[base + ty];
            let b1 = bs_tile[base + ty + 16];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }

        sync_cube();
        k0 += TILE_K;
    }

    let r0 = row_start + tx;
    let r1 = r0 + 16;
    let g0 = col_start + ty;
    let g1 = g0 + 16;

    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g0,
        n,
        alpha,
        beta,
        c00,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g1,
        n,
        alpha,
        beta,
        c01,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g0,
        n,
        alpha,
        beta,
        c10,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g1,
        n,
        alpha,
        beta,
        c11,
        is_lower,
        beta_is_zero,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_tile128_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;

    let row_start = (CUBE_POS_X as usize) * TILE128;
    let col_start = (CUBE_POS_Y as usize) * TILE128;

    let mut as_tile = Shared::<[F]>::new_slice(TILE128_K * TILE128_PAD);
    let mut bs_tile = Shared::<[F]>::new_slice(TILE128_K * TILE128_PAD);

    let mut c00 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c02 = F::new(0.0_f32);
    let mut c03 = F::new(0.0_f32);
    let mut c04 = F::new(0.0_f32);
    let mut c05 = F::new(0.0_f32);
    let mut c06 = F::new(0.0_f32);
    let mut c07 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);
    let mut c12 = F::new(0.0_f32);
    let mut c13 = F::new(0.0_f32);
    let mut c14 = F::new(0.0_f32);
    let mut c15 = F::new(0.0_f32);
    let mut c16 = F::new(0.0_f32);
    let mut c17 = F::new(0.0_f32);
    let mut c20 = F::new(0.0_f32);
    let mut c21 = F::new(0.0_f32);
    let mut c22 = F::new(0.0_f32);
    let mut c23 = F::new(0.0_f32);
    let mut c24 = F::new(0.0_f32);
    let mut c25 = F::new(0.0_f32);
    let mut c26 = F::new(0.0_f32);
    let mut c27 = F::new(0.0_f32);
    let mut c30 = F::new(0.0_f32);
    let mut c31 = F::new(0.0_f32);
    let mut c32 = F::new(0.0_f32);
    let mut c33 = F::new(0.0_f32);
    let mut c34 = F::new(0.0_f32);
    let mut c35 = F::new(0.0_f32);
    let mut c36 = F::new(0.0_f32);
    let mut c37 = F::new(0.0_f32);
    let mut c40 = F::new(0.0_f32);
    let mut c41 = F::new(0.0_f32);
    let mut c42 = F::new(0.0_f32);
    let mut c43 = F::new(0.0_f32);
    let mut c44 = F::new(0.0_f32);
    let mut c45 = F::new(0.0_f32);
    let mut c46 = F::new(0.0_f32);
    let mut c47 = F::new(0.0_f32);
    let mut c50 = F::new(0.0_f32);
    let mut c51 = F::new(0.0_f32);
    let mut c52 = F::new(0.0_f32);
    let mut c53 = F::new(0.0_f32);
    let mut c54 = F::new(0.0_f32);
    let mut c55 = F::new(0.0_f32);
    let mut c56 = F::new(0.0_f32);
    let mut c57 = F::new(0.0_f32);
    let mut c60 = F::new(0.0_f32);
    let mut c61 = F::new(0.0_f32);
    let mut c62 = F::new(0.0_f32);
    let mut c63 = F::new(0.0_f32);
    let mut c64 = F::new(0.0_f32);
    let mut c65 = F::new(0.0_f32);
    let mut c66 = F::new(0.0_f32);
    let mut c67 = F::new(0.0_f32);
    let mut c70 = F::new(0.0_f32);
    let mut c71 = F::new(0.0_f32);
    let mut c72 = F::new(0.0_f32);
    let mut c73 = F::new(0.0_f32);
    let mut c74 = F::new(0.0_f32);
    let mut c75 = F::new(0.0_f32);
    let mut c76 = F::new(0.0_f32);
    let mut c77 = F::new(0.0_f32);

    let mut k0 = 0usize;
    while k0 < k {
        if comptime!(!trans_a) {
            let mm = tid & 127;
            let kk_base = tid >> 7;
            let g_row = row_start + mm;
            #[unroll]
            for s in 0..4usize {
                let kk = kk_base + s * 2;
                let g_k = k0 + kk;
                as_tile[kk * TILE128_PAD + mm] = if g_row < m && g_k < k {
                    a[a_off + g_row + g_k * lda]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let kk = tid & 7;
            let mm_base = tid >> 3;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..4usize {
                let mm = mm_base + s * 32;
                let g_row = row_start + mm;
                as_tile[kk * TILE128_PAD + mm] = if g_row < m && g_k < k {
                    a[a_off + g_k + g_row * lda]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        if comptime!(!trans_b) {
            let kk = tid & 7;
            let nn_base = tid >> 3;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..4usize {
                let nn = nn_base + s * 32;
                let g_col = col_start + nn;
                bs_tile[kk * TILE128_PAD + nn] = if g_k < k && g_col < n {
                    b[b_off + g_k + g_col * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let nn = tid & 127;
            let kk_base = tid >> 7;
            let g_col = col_start + nn;
            #[unroll]
            for s in 0..4usize {
                let kk = kk_base + s * 2;
                let g_k = k0 + kk;
                bs_tile[kk * TILE128_PAD + nn] = if g_k < k && g_col < n {
                    b[b_off + g_col + g_k * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        sync_cube();

        #[unroll]
        for kk in 0..TILE128_K {
            let base = kk * TILE128_PAD;
            let a0 = as_tile[base + tx];
            let a1 = as_tile[base + tx + 16];
            let a2 = as_tile[base + tx + 32];
            let a3 = as_tile[base + tx + 48];
            let a4 = as_tile[base + tx + 64];
            let a5 = as_tile[base + tx + 80];
            let a6 = as_tile[base + tx + 96];
            let a7 = as_tile[base + tx + 112];

            let b0 = bs_tile[base + ty];
            let b1 = bs_tile[base + ty + 16];
            let b2 = bs_tile[base + ty + 32];
            let b3 = bs_tile[base + ty + 48];
            let b4 = bs_tile[base + ty + 64];
            let b5 = bs_tile[base + ty + 80];
            let b6 = bs_tile[base + ty + 96];
            let b7 = bs_tile[base + ty + 112];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c02 += a0 * b2;
            c03 += a0 * b3;
            c04 += a0 * b4;
            c05 += a0 * b5;
            c06 += a0 * b6;
            c07 += a0 * b7;
            c10 += a1 * b0;
            c11 += a1 * b1;
            c12 += a1 * b2;
            c13 += a1 * b3;
            c14 += a1 * b4;
            c15 += a1 * b5;
            c16 += a1 * b6;
            c17 += a1 * b7;
            c20 += a2 * b0;
            c21 += a2 * b1;
            c22 += a2 * b2;
            c23 += a2 * b3;
            c24 += a2 * b4;
            c25 += a2 * b5;
            c26 += a2 * b6;
            c27 += a2 * b7;
            c30 += a3 * b0;
            c31 += a3 * b1;
            c32 += a3 * b2;
            c33 += a3 * b3;
            c34 += a3 * b4;
            c35 += a3 * b5;
            c36 += a3 * b6;
            c37 += a3 * b7;
            c40 += a4 * b0;
            c41 += a4 * b1;
            c42 += a4 * b2;
            c43 += a4 * b3;
            c44 += a4 * b4;
            c45 += a4 * b5;
            c46 += a4 * b6;
            c47 += a4 * b7;
            c50 += a5 * b0;
            c51 += a5 * b1;
            c52 += a5 * b2;
            c53 += a5 * b3;
            c54 += a5 * b4;
            c55 += a5 * b5;
            c56 += a5 * b6;
            c57 += a5 * b7;
            c60 += a6 * b0;
            c61 += a6 * b1;
            c62 += a6 * b2;
            c63 += a6 * b3;
            c64 += a6 * b4;
            c65 += a6 * b5;
            c66 += a6 * b6;
            c67 += a6 * b7;
            c70 += a7 * b0;
            c71 += a7 * b1;
            c72 += a7 * b2;
            c73 += a7 * b3;
            c74 += a7 * b4;
            c75 += a7 * b5;
            c76 += a7 * b6;
            c77 += a7 * b7;
        }

        sync_cube();
        k0 += TILE128_K;
    }

    let r0 = row_start + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let r4 = r0 + 64;
    let r5 = r0 + 80;
    let r6 = r0 + 96;
    let r7 = r0 + 112;
    let g0 = col_start + ty;
    let g1 = g0 + 16;
    let g2 = g0 + 32;
    let g3 = g0 + 48;
    let g4 = g0 + 64;
    let g5 = g0 + 80;
    let g6 = g0 + 96;
    let g7 = g0 + 112;

    write_c_elem(c, c_off, ldc, r0, g0, m, n, alpha, beta, c00, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g1, m, n, alpha, beta, c01, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g2, m, n, alpha, beta, c02, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g3, m, n, alpha, beta, c03, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g4, m, n, alpha, beta, c04, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g5, m, n, alpha, beta, c05, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g6, m, n, alpha, beta, c06, beta_is_zero);
    write_c_elem(c, c_off, ldc, r0, g7, m, n, alpha, beta, c07, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g0, m, n, alpha, beta, c10, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g1, m, n, alpha, beta, c11, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g2, m, n, alpha, beta, c12, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g3, m, n, alpha, beta, c13, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g4, m, n, alpha, beta, c14, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g5, m, n, alpha, beta, c15, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g6, m, n, alpha, beta, c16, beta_is_zero);
    write_c_elem(c, c_off, ldc, r1, g7, m, n, alpha, beta, c17, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g0, m, n, alpha, beta, c20, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g1, m, n, alpha, beta, c21, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g2, m, n, alpha, beta, c22, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g3, m, n, alpha, beta, c23, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g4, m, n, alpha, beta, c24, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g5, m, n, alpha, beta, c25, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g6, m, n, alpha, beta, c26, beta_is_zero);
    write_c_elem(c, c_off, ldc, r2, g7, m, n, alpha, beta, c27, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g0, m, n, alpha, beta, c30, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g1, m, n, alpha, beta, c31, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g2, m, n, alpha, beta, c32, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g3, m, n, alpha, beta, c33, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g4, m, n, alpha, beta, c34, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g5, m, n, alpha, beta, c35, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g6, m, n, alpha, beta, c36, beta_is_zero);
    write_c_elem(c, c_off, ldc, r3, g7, m, n, alpha, beta, c37, beta_is_zero);
    write_c_elem(c, c_off, ldc, r4, g0, m, n, alpha, beta, c40, beta_is_zero);
    write_c_elem(c, c_off, ldc, r4, g1, m, n, alpha, beta, c41, beta_is_zero);
    write_c_elem(c, c_off, ldc, r4, g2, m, n, alpha, beta, c42, beta_is_zero);
    write_c_elem(c, c_off, ldc, r4, g3, m, n, alpha, beta, c43, beta_is_zero);
    write_c_elem(c, c_off, ldc, r4, g4, m, n, alpha, beta, c44, beta_is_zero);
    write_c_elem(c, c_off, ldc, r4, g5, m, n, alpha, beta, c45, beta_is_zero);
    write_c_elem(c, c_off, ldc, r4, g6, m, n, alpha, beta, c46, beta_is_zero);
    write_c_elem(c, c_off, ldc, r4, g7, m, n, alpha, beta, c47, beta_is_zero);
    write_c_elem(c, c_off, ldc, r5, g0, m, n, alpha, beta, c50, beta_is_zero);
    write_c_elem(c, c_off, ldc, r5, g1, m, n, alpha, beta, c51, beta_is_zero);
    write_c_elem(c, c_off, ldc, r5, g2, m, n, alpha, beta, c52, beta_is_zero);
    write_c_elem(c, c_off, ldc, r5, g3, m, n, alpha, beta, c53, beta_is_zero);
    write_c_elem(c, c_off, ldc, r5, g4, m, n, alpha, beta, c54, beta_is_zero);
    write_c_elem(c, c_off, ldc, r5, g5, m, n, alpha, beta, c55, beta_is_zero);
    write_c_elem(c, c_off, ldc, r5, g6, m, n, alpha, beta, c56, beta_is_zero);
    write_c_elem(c, c_off, ldc, r5, g7, m, n, alpha, beta, c57, beta_is_zero);
    write_c_elem(c, c_off, ldc, r6, g0, m, n, alpha, beta, c60, beta_is_zero);
    write_c_elem(c, c_off, ldc, r6, g1, m, n, alpha, beta, c61, beta_is_zero);
    write_c_elem(c, c_off, ldc, r6, g2, m, n, alpha, beta, c62, beta_is_zero);
    write_c_elem(c, c_off, ldc, r6, g3, m, n, alpha, beta, c63, beta_is_zero);
    write_c_elem(c, c_off, ldc, r6, g4, m, n, alpha, beta, c64, beta_is_zero);
    write_c_elem(c, c_off, ldc, r6, g5, m, n, alpha, beta, c65, beta_is_zero);
    write_c_elem(c, c_off, ldc, r6, g6, m, n, alpha, beta, c66, beta_is_zero);
    write_c_elem(c, c_off, ldc, r6, g7, m, n, alpha, beta, c67, beta_is_zero);
    write_c_elem(c, c_off, ldc, r7, g0, m, n, alpha, beta, c70, beta_is_zero);
    write_c_elem(c, c_off, ldc, r7, g1, m, n, alpha, beta, c71, beta_is_zero);
    write_c_elem(c, c_off, ldc, r7, g2, m, n, alpha, beta, c72, beta_is_zero);
    write_c_elem(c, c_off, ldc, r7, g3, m, n, alpha, beta, c73, beta_is_zero);
    write_c_elem(c, c_off, ldc, r7, g4, m, n, alpha, beta, c74, beta_is_zero);
    write_c_elem(c, c_off, ldc, r7, g5, m, n, alpha, beta, c75, beta_is_zero);
    write_c_elem(c, c_off, ldc, r7, g6, m, n, alpha, beta, c76, beta_is_zero);
    write_c_elem(c, c_off, ldc, r7, g7, m, n, alpha, beta, c77, beta_is_zero);
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_tile128_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
    k_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] trans_a: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let (bx, by) = decode_tri_block(CUBE_POS_X as usize, is_lower);

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;

    let row_start = bx * TILE128;
    let col_start = by * TILE128;

    let mut as_tile = Shared::<[F]>::new_slice(TILE128_K * TILE128_PAD);
    let mut bs_tile = Shared::<[F]>::new_slice(TILE128_K * TILE128_PAD);

    let mut c00 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c02 = F::new(0.0_f32);
    let mut c03 = F::new(0.0_f32);
    let mut c04 = F::new(0.0_f32);
    let mut c05 = F::new(0.0_f32);
    let mut c06 = F::new(0.0_f32);
    let mut c07 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);
    let mut c12 = F::new(0.0_f32);
    let mut c13 = F::new(0.0_f32);
    let mut c14 = F::new(0.0_f32);
    let mut c15 = F::new(0.0_f32);
    let mut c16 = F::new(0.0_f32);
    let mut c17 = F::new(0.0_f32);
    let mut c20 = F::new(0.0_f32);
    let mut c21 = F::new(0.0_f32);
    let mut c22 = F::new(0.0_f32);
    let mut c23 = F::new(0.0_f32);
    let mut c24 = F::new(0.0_f32);
    let mut c25 = F::new(0.0_f32);
    let mut c26 = F::new(0.0_f32);
    let mut c27 = F::new(0.0_f32);
    let mut c30 = F::new(0.0_f32);
    let mut c31 = F::new(0.0_f32);
    let mut c32 = F::new(0.0_f32);
    let mut c33 = F::new(0.0_f32);
    let mut c34 = F::new(0.0_f32);
    let mut c35 = F::new(0.0_f32);
    let mut c36 = F::new(0.0_f32);
    let mut c37 = F::new(0.0_f32);
    let mut c40 = F::new(0.0_f32);
    let mut c41 = F::new(0.0_f32);
    let mut c42 = F::new(0.0_f32);
    let mut c43 = F::new(0.0_f32);
    let mut c44 = F::new(0.0_f32);
    let mut c45 = F::new(0.0_f32);
    let mut c46 = F::new(0.0_f32);
    let mut c47 = F::new(0.0_f32);
    let mut c50 = F::new(0.0_f32);
    let mut c51 = F::new(0.0_f32);
    let mut c52 = F::new(0.0_f32);
    let mut c53 = F::new(0.0_f32);
    let mut c54 = F::new(0.0_f32);
    let mut c55 = F::new(0.0_f32);
    let mut c56 = F::new(0.0_f32);
    let mut c57 = F::new(0.0_f32);
    let mut c60 = F::new(0.0_f32);
    let mut c61 = F::new(0.0_f32);
    let mut c62 = F::new(0.0_f32);
    let mut c63 = F::new(0.0_f32);
    let mut c64 = F::new(0.0_f32);
    let mut c65 = F::new(0.0_f32);
    let mut c66 = F::new(0.0_f32);
    let mut c67 = F::new(0.0_f32);
    let mut c70 = F::new(0.0_f32);
    let mut c71 = F::new(0.0_f32);
    let mut c72 = F::new(0.0_f32);
    let mut c73 = F::new(0.0_f32);
    let mut c74 = F::new(0.0_f32);
    let mut c75 = F::new(0.0_f32);
    let mut c76 = F::new(0.0_f32);
    let mut c77 = F::new(0.0_f32);

    let mut k0 = 0usize;
    while k0 < k {
        if comptime!(!trans_a) {
            let idx128 = tid & 127;
            let kk_base = tid >> 7;
            let g_row = row_start + idx128;
            let g_col = col_start + idx128;
            #[unroll]
            for s in 0..4usize {
                let kk = kk_base + s * 2;
                let g_k = k0 + kk;
                as_tile[kk * TILE128_PAD + idx128] = if g_row < n && g_k < k {
                    a[a_off + g_row + g_k * lda]
                } else {
                    F::new(0.0_f32)
                };
                bs_tile[kk * TILE128_PAD + idx128] = if g_col < n && g_k < k {
                    b[b_off + g_col + g_k * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let kk = tid & 7;
            let base = tid >> 3;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..4usize {
                let idx128 = base + s * 32;
                let g_row = row_start + idx128;
                let g_col = col_start + idx128;
                as_tile[kk * TILE128_PAD + idx128] = if g_row < n && g_k < k {
                    a[a_off + g_k + g_row * lda]
                } else {
                    F::new(0.0_f32)
                };
                bs_tile[kk * TILE128_PAD + idx128] = if g_col < n && g_k < k {
                    b[b_off + g_k + g_col * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        sync_cube();

        #[unroll]
        for kk in 0..TILE128_K {
            let base = kk * TILE128_PAD;
            let a0 = as_tile[base + tx];
            let a1 = as_tile[base + tx + 16];
            let a2 = as_tile[base + tx + 32];
            let a3 = as_tile[base + tx + 48];
            let a4 = as_tile[base + tx + 64];
            let a5 = as_tile[base + tx + 80];
            let a6 = as_tile[base + tx + 96];
            let a7 = as_tile[base + tx + 112];

            let b0 = bs_tile[base + ty];
            let b1 = bs_tile[base + ty + 16];
            let b2 = bs_tile[base + ty + 32];
            let b3 = bs_tile[base + ty + 48];
            let b4 = bs_tile[base + ty + 64];
            let b5 = bs_tile[base + ty + 80];
            let b6 = bs_tile[base + ty + 96];
            let b7 = bs_tile[base + ty + 112];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c02 += a0 * b2;
            c03 += a0 * b3;
            c04 += a0 * b4;
            c05 += a0 * b5;
            c06 += a0 * b6;
            c07 += a0 * b7;
            c10 += a1 * b0;
            c11 += a1 * b1;
            c12 += a1 * b2;
            c13 += a1 * b3;
            c14 += a1 * b4;
            c15 += a1 * b5;
            c16 += a1 * b6;
            c17 += a1 * b7;
            c20 += a2 * b0;
            c21 += a2 * b1;
            c22 += a2 * b2;
            c23 += a2 * b3;
            c24 += a2 * b4;
            c25 += a2 * b5;
            c26 += a2 * b6;
            c27 += a2 * b7;
            c30 += a3 * b0;
            c31 += a3 * b1;
            c32 += a3 * b2;
            c33 += a3 * b3;
            c34 += a3 * b4;
            c35 += a3 * b5;
            c36 += a3 * b6;
            c37 += a3 * b7;
            c40 += a4 * b0;
            c41 += a4 * b1;
            c42 += a4 * b2;
            c43 += a4 * b3;
            c44 += a4 * b4;
            c45 += a4 * b5;
            c46 += a4 * b6;
            c47 += a4 * b7;
            c50 += a5 * b0;
            c51 += a5 * b1;
            c52 += a5 * b2;
            c53 += a5 * b3;
            c54 += a5 * b4;
            c55 += a5 * b5;
            c56 += a5 * b6;
            c57 += a5 * b7;
            c60 += a6 * b0;
            c61 += a6 * b1;
            c62 += a6 * b2;
            c63 += a6 * b3;
            c64 += a6 * b4;
            c65 += a6 * b5;
            c66 += a6 * b6;
            c67 += a6 * b7;
            c70 += a7 * b0;
            c71 += a7 * b1;
            c72 += a7 * b2;
            c73 += a7 * b3;
            c74 += a7 * b4;
            c75 += a7 * b5;
            c76 += a7 * b6;
            c77 += a7 * b7;
        }

        sync_cube();
        k0 += TILE128_K;
    }

    let r0 = row_start + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let r4 = r0 + 64;
    let r5 = r0 + 80;
    let r6 = r0 + 96;
    let r7 = r0 + 112;
    let g0 = col_start + ty;
    let g1 = g0 + 16;
    let g2 = g0 + 32;
    let g3 = g0 + 48;
    let g4 = g0 + 64;
    let g5 = g0 + 80;
    let g6 = g0 + 96;
    let g7 = g0 + 112;

    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g0,
        n,
        alpha,
        beta,
        c00,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g1,
        n,
        alpha,
        beta,
        c01,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g2,
        n,
        alpha,
        beta,
        c02,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g3,
        n,
        alpha,
        beta,
        c03,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g4,
        n,
        alpha,
        beta,
        c04,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g5,
        n,
        alpha,
        beta,
        c05,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g6,
        n,
        alpha,
        beta,
        c06,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g7,
        n,
        alpha,
        beta,
        c07,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g0,
        n,
        alpha,
        beta,
        c10,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g1,
        n,
        alpha,
        beta,
        c11,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g2,
        n,
        alpha,
        beta,
        c12,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g3,
        n,
        alpha,
        beta,
        c13,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g4,
        n,
        alpha,
        beta,
        c14,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g5,
        n,
        alpha,
        beta,
        c15,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g6,
        n,
        alpha,
        beta,
        c16,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g7,
        n,
        alpha,
        beta,
        c17,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g0,
        n,
        alpha,
        beta,
        c20,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g1,
        n,
        alpha,
        beta,
        c21,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g2,
        n,
        alpha,
        beta,
        c22,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g3,
        n,
        alpha,
        beta,
        c23,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g4,
        n,
        alpha,
        beta,
        c24,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g5,
        n,
        alpha,
        beta,
        c25,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g6,
        n,
        alpha,
        beta,
        c26,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g7,
        n,
        alpha,
        beta,
        c27,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g0,
        n,
        alpha,
        beta,
        c30,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g1,
        n,
        alpha,
        beta,
        c31,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g2,
        n,
        alpha,
        beta,
        c32,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g3,
        n,
        alpha,
        beta,
        c33,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g4,
        n,
        alpha,
        beta,
        c34,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g5,
        n,
        alpha,
        beta,
        c35,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g6,
        n,
        alpha,
        beta,
        c36,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g7,
        n,
        alpha,
        beta,
        c37,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r4,
        g0,
        n,
        alpha,
        beta,
        c40,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r4,
        g1,
        n,
        alpha,
        beta,
        c41,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r4,
        g2,
        n,
        alpha,
        beta,
        c42,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r4,
        g3,
        n,
        alpha,
        beta,
        c43,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r4,
        g4,
        n,
        alpha,
        beta,
        c44,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r4,
        g5,
        n,
        alpha,
        beta,
        c45,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r4,
        g6,
        n,
        alpha,
        beta,
        c46,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r4,
        g7,
        n,
        alpha,
        beta,
        c47,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r5,
        g0,
        n,
        alpha,
        beta,
        c50,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r5,
        g1,
        n,
        alpha,
        beta,
        c51,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r5,
        g2,
        n,
        alpha,
        beta,
        c52,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r5,
        g3,
        n,
        alpha,
        beta,
        c53,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r5,
        g4,
        n,
        alpha,
        beta,
        c54,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r5,
        g5,
        n,
        alpha,
        beta,
        c55,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r5,
        g6,
        n,
        alpha,
        beta,
        c56,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r5,
        g7,
        n,
        alpha,
        beta,
        c57,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r6,
        g0,
        n,
        alpha,
        beta,
        c60,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r6,
        g1,
        n,
        alpha,
        beta,
        c61,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r6,
        g2,
        n,
        alpha,
        beta,
        c62,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r6,
        g3,
        n,
        alpha,
        beta,
        c63,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r6,
        g4,
        n,
        alpha,
        beta,
        c64,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r6,
        g5,
        n,
        alpha,
        beta,
        c65,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r6,
        g6,
        n,
        alpha,
        beta,
        c66,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r6,
        g7,
        n,
        alpha,
        beta,
        c67,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r7,
        g0,
        n,
        alpha,
        beta,
        c70,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r7,
        g1,
        n,
        alpha,
        beta,
        c71,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r7,
        g2,
        n,
        alpha,
        beta,
        c72,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r7,
        g3,
        n,
        alpha,
        beta,
        c73,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r7,
        g4,
        n,
        alpha,
        beta,
        c74,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r7,
        g5,
        n,
        alpha,
        beta,
        c75,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r7,
        g6,
        n,
        alpha,
        beta,
        c76,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r7,
        g7,
        n,
        alpha,
        beta,
        c77,
        is_lower,
        beta_is_zero,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_submatrix_kernel<F: Float + CubeElement>(
    a: &[F],
    b: &[F],
    c: &mut [F],
    alpha: InputScalar,
    beta: InputScalar,
    n_u32: u32,
    k_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] trans_a: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha.get::<F>();
    let beta = beta.get::<F>();
    let (bx, by) = decode_tri_block(CUBE_POS_X as usize, is_lower);

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;

    let row_start = bx * TILE_M;
    let col_start = by * TILE_N;

    let mut as_tile = Shared::<[F]>::new_slice(TILE_K * TILE_PAD_M);
    let mut bs_tile = Shared::<[F]>::new_slice(TILE_K * TILE_PAD_N);

    let mut c00 = F::new(0.0_f32);
    let mut c01 = F::new(0.0_f32);
    let mut c02 = F::new(0.0_f32);
    let mut c03 = F::new(0.0_f32);
    let mut c10 = F::new(0.0_f32);
    let mut c11 = F::new(0.0_f32);
    let mut c12 = F::new(0.0_f32);
    let mut c13 = F::new(0.0_f32);
    let mut c20 = F::new(0.0_f32);
    let mut c21 = F::new(0.0_f32);
    let mut c22 = F::new(0.0_f32);
    let mut c23 = F::new(0.0_f32);
    let mut c30 = F::new(0.0_f32);
    let mut c31 = F::new(0.0_f32);
    let mut c32 = F::new(0.0_f32);
    let mut c33 = F::new(0.0_f32);

    let mut k0 = 0usize;
    while k0 < k {
        // Left factor op(A) and right factor op(B)^T:
        // - !trans_a: C += alpha * A * B^T  -> A, B are n x k (row contiguous)
        // -  trans_a: C += alpha * A^T * B  -> A, B are k x n (k contiguous)
        if comptime!(!trans_a) {
            let idx64 = tid & 63;
            let kk_base = tid >> 6;
            let g_row = row_start + idx64;
            let g_col = col_start + idx64;
            #[unroll]
            for s in 0..4usize {
                let kk = kk_base + s * 4;
                let g_k = k0 + kk;
                as_tile[kk * TILE_PAD_M + idx64] = if g_row < n && g_k < k {
                    a[a_off + g_row + g_k * lda]
                } else {
                    F::new(0.0_f32)
                };
                bs_tile[kk * TILE_PAD_N + idx64] = if g_col < n && g_k < k {
                    b[b_off + g_col + g_k * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        } else {
            let kk = tid & 15;
            let base = tid >> 4;
            let g_k = k0 + kk;
            #[unroll]
            for s in 0..4usize {
                let idx64 = base + s * 16;
                let g_row = row_start + idx64;
                let g_col = col_start + idx64;
                as_tile[kk * TILE_PAD_M + idx64] = if g_row < n && g_k < k {
                    a[a_off + g_k + g_row * lda]
                } else {
                    F::new(0.0_f32)
                };
                bs_tile[kk * TILE_PAD_N + idx64] = if g_col < n && g_k < k {
                    b[b_off + g_k + g_col * ldb]
                } else {
                    F::new(0.0_f32)
                };
            }
        }

        sync_cube();

        #[unroll]
        for kk in 0..TILE_K {
            let a_base = kk * TILE_PAD_M;
            let b_base = kk * TILE_PAD_N;
            let a0 = as_tile[a_base + tx];
            let a1 = as_tile[a_base + tx + 16];
            let a2 = as_tile[a_base + tx + 32];
            let a3 = as_tile[a_base + tx + 48];
            let b0 = bs_tile[b_base + ty];
            let b1 = bs_tile[b_base + ty + 16];
            let b2 = bs_tile[b_base + ty + 32];
            let b3 = bs_tile[b_base + ty + 48];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c02 += a0 * b2;
            c03 += a0 * b3;
            c10 += a1 * b0;
            c11 += a1 * b1;
            c12 += a1 * b2;
            c13 += a1 * b3;
            c20 += a2 * b0;
            c21 += a2 * b1;
            c22 += a2 * b2;
            c23 += a2 * b3;
            c30 += a3 * b0;
            c31 += a3 * b1;
            c32 += a3 * b2;
            c33 += a3 * b3;
        }

        sync_cube();
        k0 += TILE_K;
    }

    let r0 = row_start + tx;
    let r1 = r0 + 16;
    let r2 = r0 + 32;
    let r3 = r0 + 48;
    let g0 = col_start + ty;
    let g1 = g0 + 16;
    let g2 = g0 + 32;
    let g3 = g0 + 48;

    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g0,
        n,
        alpha,
        beta,
        c00,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g1,
        n,
        alpha,
        beta,
        c01,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g2,
        n,
        alpha,
        beta,
        c02,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r0,
        g3,
        n,
        alpha,
        beta,
        c03,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g0,
        n,
        alpha,
        beta,
        c10,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g1,
        n,
        alpha,
        beta,
        c11,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g2,
        n,
        alpha,
        beta,
        c12,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r1,
        g3,
        n,
        alpha,
        beta,
        c13,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g0,
        n,
        alpha,
        beta,
        c20,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g1,
        n,
        alpha,
        beta,
        c21,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g2,
        n,
        alpha,
        beta,
        c22,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r2,
        g3,
        n,
        alpha,
        beta,
        c23,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g0,
        n,
        alpha,
        beta,
        c30,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g1,
        n,
        alpha,
        beta,
        c31,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g2,
        n,
        alpha,
        beta,
        c32,
        is_lower,
        beta_is_zero,
    );
    write_syrk_elem(
        c,
        c_off,
        ldc,
        r3,
        g3,
        n,
        alpha,
        beta,
        c33,
        is_lower,
        beta_is_zero,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trsm_left_block_kernel<F: Float>(
    a: &[F],
    b: &mut [F],
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    jb_u32: u32,
    n_u32: u32,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let tid = UNIT_POS_X as usize;
    let jb = jb_u32 as usize;
    let n = n_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;

    let col0 = (CUBE_POS_X as usize) * TRSM_BLOCK_SIZE;
    if col0 >= n {
        terminate!();
    }
    let rem_cols = n - col0;
    let mut nc = rem_cols;
    if nc > TRSM_BLOCK_SIZE {
        nc = TRSM_BLOCK_SIZE;
    }

    let mut sa = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);

    // Coalesced load of op(A_kk)[row, col] into sa[col * stride + row] (with pre-inverted diagonal)
    // and B into sb[row * stride + c] (stride-1 across columns for zero bank conflicts).
    if tid < jb {
        let mut c = 0usize;
        while c < jb {
            let val = if comptime!(is_trans) {
                a[a_off + c + tid * lda]
            } else {
                a[a_off + tid + c * lda]
            };
            if comptime!(!is_unit) {
                if c == tid {
                    sa[c * TRSM_SMEM_STRIDE + tid] = if val != F::new(0.0_f32) {
                        F::new(1.0_f32) / val
                    } else {
                        F::new(0.0_f32)
                    };
                } else {
                    sa[c * TRSM_SMEM_STRIDE + tid] = val;
                }
            } else {
                sa[c * TRSM_SMEM_STRIDE + tid] = val;
            }
            c += 1;
        }
        let mut c = 0usize;
        while c < nc {
            sb[tid * TRSM_SMEM_STRIDE + c] = b[b_off + tid + (col0 + c) * ldb];
            c += 1;
        }
    }
    sync_cube();

    // Thread `tid` solves column `tid` of `sb` independently (zero inner barriers).
    if tid < nc {
        if comptime!(op_is_lower) {
            let mut r = 0usize;
            while r < jb {
                let mut sum = sb[r * TRSM_SMEM_STRIDE + tid];
                let mut p = 0usize;
                while p < r {
                    sum -= sa[p * TRSM_SMEM_STRIDE + r] * sb[p * TRSM_SMEM_STRIDE + tid];
                    p += 1;
                }
                if comptime!(!is_unit) {
                    sum *= sa[r * TRSM_SMEM_STRIDE + r];
                }
                sb[r * TRSM_SMEM_STRIDE + tid] = sum;
                r += 1;
            }
        } else {
            let mut step = 0usize;
            while step < jb {
                let r = jb - 1 - step;
                let mut sum = sb[r * TRSM_SMEM_STRIDE + tid];
                let mut p = r + 1;
                while p < jb {
                    sum -= sa[p * TRSM_SMEM_STRIDE + r] * sb[p * TRSM_SMEM_STRIDE + tid];
                    p += 1;
                }
                if comptime!(!is_unit) {
                    sum *= sa[r * TRSM_SMEM_STRIDE + r];
                }
                sb[r * TRSM_SMEM_STRIDE + tid] = sum;
                step += 1;
            }
        }
    }
    sync_cube();

    // Coalesced store of `sb` back to `B`.
    if tid < jb {
        let mut c = 0usize;
        while c < nc {
            b[b_off + tid + (col0 + c) * ldb] = sb[tid * TRSM_SMEM_STRIDE + c];
            c += 1;
        }
    }
}

/// Warp-accelerated left-side triangular solve (`op(A_kk) * X = B`, `jb <= 32`) for 32-lane plane
/// backends (CUDA and Vulkan SPIR-V). Launches `32 x 8` threads (8 warps = 8 columns per block);
/// each lane holds one row in a register and exchanges `X[k, col]` via `plane_shuffle`, reducing
/// serial triangular work from 496 FMAs to 32 steps with zero `sb` shared memory (`8.4 KB` smem).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_left_warp_kernel<F: Float>(
    a: &[F],
    b: &mut [F],
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    jb_u32: u32,
    n_u32: u32,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let jb = jb_u32 as usize;
    let n = n_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;

    let mut sa = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);

    // Coalesced cooperative load of op(A_kk)[r, c] into sa[c * stride + r] with pre-inverted diag.
    if comptime!(!is_trans) {
        if lane < jb {
            let mut c = warp;
            while c < jb {
                let val = a[a_off + lane + c * lda];
                if comptime!(!is_unit) {
                    if lane == c {
                        sa[c * TRSM_SMEM_STRIDE + lane] = if val != F::new(0.0_f32) {
                            F::new(1.0_f32) / val
                        } else {
                            F::new(0.0_f32)
                        };
                    } else {
                        sa[c * TRSM_SMEM_STRIDE + lane] = val;
                    }
                } else {
                    sa[c * TRSM_SMEM_STRIDE + lane] = val;
                }
                c += TRSM_WARPS;
            }
        }
    } else if lane < jb {
        let mut r = warp;
        while r < jb {
            let val = a[a_off + lane + r * lda];
            if comptime!(!is_unit) {
                if lane == r {
                    sa[lane * TRSM_SMEM_STRIDE + r] = if val != F::new(0.0_f32) {
                        F::new(1.0_f32) / val
                    } else {
                        F::new(0.0_f32)
                    };
                } else {
                    sa[lane * TRSM_SMEM_STRIDE + r] = val;
                }
            } else {
                sa[lane * TRSM_SMEM_STRIDE + r] = val;
            }
            r += TRSM_WARPS;
        }
    }
    sync_cube();

    let col = (CUBE_POS_X as usize) * TRSM_WARPS + warp;
    if col < n {
        let mut xr = if lane < jb {
            b[b_off + lane + col * ldb]
        } else {
            F::new(0.0_f32)
        };

        if comptime!(op_is_lower) {
            let mut k = 0usize;
            while k < jb {
                if comptime!(!is_unit) {
                    if lane == k {
                        xr *= sa[k * TRSM_SMEM_STRIDE + k];
                    }
                }
                let xk = plane_shuffle(xr, k as u32);
                if lane > k && lane < jb {
                    xr -= sa[k * TRSM_SMEM_STRIDE + lane] * xk;
                }
                k += 1;
            }
        } else {
            let mut step = 0usize;
            while step < jb {
                let k = jb - 1 - step;
                if comptime!(!is_unit) {
                    if lane == k {
                        xr *= sa[k * TRSM_SMEM_STRIDE + k];
                    }
                }
                let xk = plane_shuffle(xr, k as u32);
                if lane < k {
                    xr -= sa[k * TRSM_SMEM_STRIDE + lane] * xk;
                }
                step += 1;
            }
        }

        if lane < jb {
            b[b_off + lane + col * ldb] = xr;
        }
    }
}

/// Helper: solve 4 columns of `sb` in registers via `plane_shuffle` for `trsm_left_fused_panel_kernel`.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_left_solve4_warp<F: Float>(
    sa: &Shared<[F]>,
    sb: &mut Shared<[F]>,
    sb_base: usize,
    max_block: usize,
    p0: usize,
    pb: usize,
    col0: usize,
    n: usize,
    inv_d: F,
    #[comptime] op_is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let lane = UNIT_POS_X as usize;
    let c0 = sb_base;
    let c1 = sb_base + max_block;
    let c2 = sb_base + 2 * max_block;
    let c3 = sb_base + 3 * max_block;

    let mut x0 = if col0 < n && lane < pb {
        sb[c0 + p0 + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x1 = if col0 + 1 < n && lane < pb {
        sb[c1 + p0 + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x2 = if col0 + 2 < n && lane < pb {
        sb[c2 + p0 + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x3 = if col0 + 3 < n && lane < pb {
        sb[c3 + p0 + lane]
    } else {
        F::new(0.0_f32)
    };

    if comptime!(op_is_lower) {
        let mut k = 0usize;
        while k < pb {
            if comptime!(!is_unit) {
                if lane == k {
                    x0 *= inv_d;
                    x1 *= inv_d;
                    x2 *= inv_d;
                    x3 *= inv_d;
                }
            }
            let xk0 = plane_shuffle(x0, k as u32);
            let xk1 = plane_shuffle(x1, k as u32);
            let xk2 = plane_shuffle(x2, k as u32);
            let xk3 = plane_shuffle(x3, k as u32);
            if lane > k && lane < pb {
                let a_kl = sa[k * TRSM_SMEM_STRIDE + lane];
                x0 -= a_kl * xk0;
                x1 -= a_kl * xk1;
                x2 -= a_kl * xk2;
                x3 -= a_kl * xk3;
            }
            k += 1;
        }
    } else {
        let mut step = 0usize;
        while step < pb {
            let k = pb - 1 - step;
            if comptime!(!is_unit) {
                if lane == k {
                    x0 *= inv_d;
                    x1 *= inv_d;
                    x2 *= inv_d;
                    x3 *= inv_d;
                }
            }
            let xk0 = plane_shuffle(x0, k as u32);
            let xk1 = plane_shuffle(x1, k as u32);
            let xk2 = plane_shuffle(x2, k as u32);
            let xk3 = plane_shuffle(x3, k as u32);
            if lane < k {
                let a_kl = sa[k * TRSM_SMEM_STRIDE + lane];
                x0 -= a_kl * xk0;
                x1 -= a_kl * xk1;
                x2 -= a_kl * xk2;
                x3 -= a_kl * xk3;
            }
            step += 1;
        }
    }

    if lane < pb {
        if col0 < n {
            sb[c0 + p0 + lane] = x0;
        }
        if col0 + 1 < n {
            sb[c1 + p0 + lane] = x1;
        }
        if col0 + 2 < n {
            sb[c2 + p0 + lane] = x2;
        }
        if col0 + 3 < n {
            sb[c3 + p0 + lane] = x3;
        }
    }
}

/// Helper: in-SMEM GEMM update of `cols_per_warp` (`1`, `4`, or `8`) columns for
/// `trsm_left_fused_panel_kernel` with full register reuse of `sa[k, lane]`.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_left_gemm_update_warp<F: Float>(
    sa: &Shared<[F]>,
    sb: &mut Shared<[F]>,
    sb_warp: usize,
    max_block: usize,
    p0: usize,
    pb: usize,
    r0: usize,
    rb: usize,
    col_base: usize,
    n: usize,
    #[comptime] cols_per_warp: usize,
) {
    let lane = UNIT_POS_X as usize;
    if lane < rb {
        if comptime!(cols_per_warp == 1) {
            if col_base < n {
                let mut acc = sb[sb_warp + r0 + lane];
                let x_base = sb_warp + p0;
                if pb == TRSM_BLOCK_SIZE {
                    #[unroll]
                    for k in 0..TRSM_BLOCK_SIZE {
                        acc -= sa[k * TRSM_SMEM_STRIDE + lane] * sb[x_base + k];
                    }
                } else {
                    let mut k = 0usize;
                    while k < pb {
                        acc -= sa[k * TRSM_SMEM_STRIDE + lane] * sb[x_base + k];
                        k += 1;
                    }
                }
                sb[sb_warp + r0 + lane] = acc;
            }
        } else if comptime!(cols_per_warp == 4) {
            let c0 = sb_warp;
            let c1 = sb_warp + max_block;
            let c2 = sb_warp + 2 * max_block;
            let c3 = sb_warp + 3 * max_block;
            let mut a0 = sb[c0 + r0 + lane];
            let mut a1 = sb[c1 + r0 + lane];
            let mut a2 = sb[c2 + r0 + lane];
            let mut a3 = sb[c3 + r0 + lane];
            if pb == TRSM_BLOCK_SIZE {
                #[unroll]
                for k in 0..TRSM_BLOCK_SIZE {
                    let v = sa[k * TRSM_SMEM_STRIDE + lane];
                    a0 -= v * sb[c0 + p0 + k];
                    a1 -= v * sb[c1 + p0 + k];
                    a2 -= v * sb[c2 + p0 + k];
                    a3 -= v * sb[c3 + p0 + k];
                }
            } else {
                let mut k = 0usize;
                while k < pb {
                    let v = sa[k * TRSM_SMEM_STRIDE + lane];
                    a0 -= v * sb[c0 + p0 + k];
                    a1 -= v * sb[c1 + p0 + k];
                    a2 -= v * sb[c2 + p0 + k];
                    a3 -= v * sb[c3 + p0 + k];
                    k += 1;
                }
            }
            if col_base < n {
                sb[c0 + r0 + lane] = a0;
            }
            if col_base + 1 < n {
                sb[c1 + r0 + lane] = a1;
            }
            if col_base + 2 < n {
                sb[c2 + r0 + lane] = a2;
            }
            if col_base + 3 < n {
                sb[c3 + r0 + lane] = a3;
            }
        } else {
            // cols_per_warp == 8: 8x register reuse of sa[k, lane].
            let c0 = sb_warp;
            let c1 = sb_warp + max_block;
            let c2 = sb_warp + 2 * max_block;
            let c3 = sb_warp + 3 * max_block;
            let c4 = sb_warp + 4 * max_block;
            let c5 = sb_warp + 5 * max_block;
            let c6 = sb_warp + 6 * max_block;
            let c7 = sb_warp + 7 * max_block;
            let mut a0 = sb[c0 + r0 + lane];
            let mut a1 = sb[c1 + r0 + lane];
            let mut a2 = sb[c2 + r0 + lane];
            let mut a3 = sb[c3 + r0 + lane];
            let mut a4 = sb[c4 + r0 + lane];
            let mut a5 = sb[c5 + r0 + lane];
            let mut a6 = sb[c6 + r0 + lane];
            let mut a7 = sb[c7 + r0 + lane];
            let mut k = 0usize;
            while k < pb {
                let v = sa[k * TRSM_SMEM_STRIDE + lane];
                a0 -= v * sb[c0 + p0 + k];
                a1 -= v * sb[c1 + p0 + k];
                a2 -= v * sb[c2 + p0 + k];
                a3 -= v * sb[c3 + p0 + k];
                a4 -= v * sb[c4 + p0 + k];
                a5 -= v * sb[c5 + p0 + k];
                a6 -= v * sb[c6 + p0 + k];
                a7 -= v * sb[c7 + p0 + k];
                k += 1;
            }
            if col_base < n {
                sb[c0 + r0 + lane] = a0;
            }
            if col_base + 1 < n {
                sb[c1 + r0 + lane] = a1;
            }
            if col_base + 2 < n {
                sb[c2 + r0 + lane] = a2;
            }
            if col_base + 3 < n {
                sb[c3 + r0 + lane] = a3;
            }
            if col_base + 4 < n {
                sb[c4 + r0 + lane] = a4;
            }
            if col_base + 5 < n {
                sb[c5 + r0 + lane] = a5;
            }
            if col_base + 6 < n {
                sb[c6 + r0 + lane] = a6;
            }
            if col_base + 7 < n {
                sb[c7 + r0 + lane] = a7;
            }
        }
    }
}

/// Fused macro-panel left-side triangular solve (`op(A_macro) * X = B`, `jb_macro <= max_block`)
/// for 32-lane plane backends (CUDA and Vulkan SPIR-V).
///
/// Each workgroup holds `warps * cols_per_warp` columns of `B` across `jb_macro` rows in shared
/// memory `sb` (`cols_per_warp` in `{1, 4, 8}`), sweeps `32x32` diagonal sub-blocks in registers
/// via `plane_shuffle` (with pre-inverted diagonals hoisted out of the inner loop), and performs
/// intra-panel trailing updates cooperatively through padded shared tile `sa` so `A` is loaded
/// once per 32x32 tile and reused across all `warps * cols_per_warp` columns.
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn trsm_left_fused_panel_kernel<F: Float>(
    a: &[F],
    b: &mut [F],
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    jb_macro_u32: u32,
    n_u32: u32,
    #[comptime] max_block: usize,
    #[comptime] warps: usize,
    #[comptime] cols_per_warp: usize,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let jb_macro = jb_macro_u32 as usize;
    let n = n_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;

    let cols_per_cta = comptime!(warps * cols_per_warp);
    let col_base = (CUBE_POS_X as usize) * cols_per_cta + warp * cols_per_warp;
    let sb_warp = warp * cols_per_warp * max_block;

    let mut sa = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(cols_per_cta * max_block);

    // Coalesced load of B[0..jb_macro, col_base..col_base+cols_per_warp].
    let mut ci = 0usize;
    while ci < cols_per_warp {
        let col = col_base + ci;
        if col < n {
            let b_base = b_off + col * ldb;
            let sb_c = sb_warp + ci * max_block;
            let mut r = lane;
            while r < jb_macro {
                sb[sb_c + r] = b[b_base + r];
                r += TRSM_BLOCK_SIZE;
            }
        }
        ci += 1;
    }
    sync_cube();

    if comptime!(op_is_lower) {
        let mut p0 = 0usize;
        while p0 < jb_macro {
            let rem_p = jb_macro - p0;
            let mut pb = rem_p;
            if pb > TRSM_BLOCK_SIZE {
                pb = TRSM_BLOCK_SIZE;
            }

            // 1. Cooperatively load 32x32 diagonal block op(A)[p0..p0+pb, p0..p0+pb] into sa.
            if comptime!(!is_trans) {
                if lane < pb {
                    let mut c = warp;
                    while c < pb {
                        sa[c * TRSM_SMEM_STRIDE + lane] = a[a_off + (p0 + lane) + (p0 + c) * lda];
                        c += warps;
                    }
                }
            } else if lane < pb {
                let mut r = warp;
                while r < pb {
                    sa[lane * TRSM_SMEM_STRIDE + r] = a[a_off + (p0 + lane) + (p0 + r) * lda];
                    r += warps;
                }
            }
            sync_cube();

            // 2. Pre-invert diagonal once per warp and solve all cols_per_warp columns via plane_shuffle.
            if col_base < n {
                let inv_d = if comptime!(!is_unit) {
                    if lane < pb {
                        let d = sa[lane * TRSM_SMEM_STRIDE + lane];
                        if d != F::new(0.0_f32) {
                            F::new(1.0_f32) / d
                        } else {
                            F::new(0.0_f32)
                        }
                    } else {
                        F::new(1.0_f32)
                    }
                } else {
                    F::new(1.0_f32)
                };

                if comptime!(cols_per_warp == 1) {
                    let mut xr = if lane < pb {
                        sb[sb_warp + p0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut k = 0usize;
                    while k < pb {
                        if comptime!(!is_unit) {
                            if lane == k {
                                xr *= inv_d;
                            }
                        }
                        let xk = plane_shuffle(xr, k as u32);
                        if lane > k && lane < pb {
                            xr -= sa[k * TRSM_SMEM_STRIDE + lane] * xk;
                        }
                        k += 1;
                    }
                    if lane < pb {
                        sb[sb_warp + p0 + lane] = xr;
                    }
                } else {
                    trsm_left_solve4_warp(
                        &sa, &mut sb, sb_warp, max_block, p0, pb, col_base, n, inv_d, true, is_unit,
                    );
                    if comptime!(cols_per_warp == 8) {
                        trsm_left_solve4_warp(
                            &sa,
                            &mut sb,
                            sb_warp + 4 * max_block,
                            max_block,
                            p0,
                            pb,
                            col_base + 4,
                            n,
                            inv_d,
                            true,
                            is_unit,
                        );
                    }
                }
            }
            sync_cube();

            // 3. Update remaining rows r0 = p0+pb .. jb_macro in 32-row SMEM tiles of A.
            let mut r0 = p0 + pb;
            while r0 < jb_macro {
                let rem_r = jb_macro - r0;
                let mut rb = rem_r;
                if rb > TRSM_BLOCK_SIZE {
                    rb = TRSM_BLOCK_SIZE;
                }

                if comptime!(!is_trans) {
                    if lane < rb {
                        let mut c = warp;
                        while c < pb {
                            sa[c * TRSM_SMEM_STRIDE + lane] =
                                a[a_off + (r0 + lane) + (p0 + c) * lda];
                            c += warps;
                        }
                    }
                } else if lane < pb {
                    let mut r_loc = warp;
                    while r_loc < rb {
                        sa[lane * TRSM_SMEM_STRIDE + r_loc] =
                            a[a_off + (p0 + lane) + (r0 + r_loc) * lda];
                        r_loc += warps;
                    }
                }
                sync_cube();

                if col_base < n {
                    trsm_left_gemm_update_warp(
                        &sa,
                        &mut sb,
                        sb_warp,
                        max_block,
                        p0,
                        pb,
                        r0,
                        rb,
                        col_base,
                        n,
                        cols_per_warp,
                    );
                }
                sync_cube();

                r0 += TRSM_BLOCK_SIZE;
            }

            p0 += pb;
        }
    } else {
        // Upper triangular op(A): backward sweep over 32-row panels.
        let num_panels = (jb_macro + TRSM_BLOCK_SIZE - 1) / TRSM_BLOCK_SIZE;
        let mut p_step = 0usize;
        while p_step < num_panels {
            let p = num_panels - 1 - p_step;
            let p0 = p * TRSM_BLOCK_SIZE;
            let rem_p = jb_macro - p0;
            let mut pb = rem_p;
            if pb > TRSM_BLOCK_SIZE {
                pb = TRSM_BLOCK_SIZE;
            }

            // 1. Cooperatively load 32x32 diagonal block op(A)[p0..p0+pb, p0..p0+pb] into sa.
            if comptime!(!is_trans) {
                if lane < pb {
                    let mut c = warp;
                    while c < pb {
                        sa[c * TRSM_SMEM_STRIDE + lane] = a[a_off + (p0 + lane) + (p0 + c) * lda];
                        c += warps;
                    }
                }
            } else if lane < pb {
                let mut r = warp;
                while r < pb {
                    sa[lane * TRSM_SMEM_STRIDE + r] = a[a_off + (p0 + lane) + (p0 + r) * lda];
                    r += warps;
                }
            }
            sync_cube();

            // 2. Pre-invert diagonal once per warp and solve all cols_per_warp columns via plane_shuffle.
            if col_base < n {
                let inv_d = if comptime!(!is_unit) {
                    if lane < pb {
                        let d = sa[lane * TRSM_SMEM_STRIDE + lane];
                        if d != F::new(0.0_f32) {
                            F::new(1.0_f32) / d
                        } else {
                            F::new(0.0_f32)
                        }
                    } else {
                        F::new(1.0_f32)
                    }
                } else {
                    F::new(1.0_f32)
                };

                if comptime!(cols_per_warp == 1) {
                    let mut xr = if lane < pb {
                        sb[sb_warp + p0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut step = 0usize;
                    while step < pb {
                        let k = pb - 1 - step;
                        if comptime!(!is_unit) {
                            if lane == k {
                                xr *= inv_d;
                            }
                        }
                        let xk = plane_shuffle(xr, k as u32);
                        if lane < k {
                            xr -= sa[k * TRSM_SMEM_STRIDE + lane] * xk;
                        }
                        step += 1;
                    }
                    if lane < pb {
                        sb[sb_warp + p0 + lane] = xr;
                    }
                } else {
                    trsm_left_solve4_warp(
                        &sa, &mut sb, sb_warp, max_block, p0, pb, col_base, n, inv_d, false,
                        is_unit,
                    );
                    if comptime!(cols_per_warp == 8) {
                        trsm_left_solve4_warp(
                            &sa,
                            &mut sb,
                            sb_warp + 4 * max_block,
                            max_block,
                            p0,
                            pb,
                            col_base + 4,
                            n,
                            inv_d,
                            false,
                            is_unit,
                        );
                    }
                }
            }
            sync_cube();

            // 3. Update preceding rows r0 = 0, 32, ..., p0 - 32 in 32-row SMEM tiles of A.
            let mut r0 = 0usize;
            while r0 < p0 {
                if comptime!(!is_trans) {
                    let mut c = warp;
                    while c < pb {
                        sa[c * TRSM_SMEM_STRIDE + lane] = a[a_off + (r0 + lane) + (p0 + c) * lda];
                        c += warps;
                    }
                } else if lane < pb {
                    let mut r_loc = warp;
                    while r_loc < TRSM_BLOCK_SIZE {
                        sa[lane * TRSM_SMEM_STRIDE + r_loc] =
                            a[a_off + (p0 + lane) + (r0 + r_loc) * lda];
                        r_loc += warps;
                    }
                }
                sync_cube();

                if col_base < n {
                    trsm_left_gemm_update_warp(
                        &sa,
                        &mut sb,
                        sb_warp,
                        max_block,
                        p0,
                        pb,
                        r0,
                        TRSM_BLOCK_SIZE,
                        col_base,
                        n,
                        cols_per_warp,
                    );
                }
                sync_cube();

                r0 += TRSM_BLOCK_SIZE;
            }

            p_step += 1;
        }
    }

    // Coalesced writeback of solved macro-panel B[0..jb_macro, col_base..col_base+cols_per_warp].
    let mut co = 0usize;
    while co < cols_per_warp {
        let col = col_base + co;
        if col < n {
            let b_base = b_off + col * ldb;
            let sb_c = sb_warp + co * max_block;
            let mut r = lane;
            while r < jb_macro {
                b[b_base + r] = sb[sb_c + r];
                r += TRSM_BLOCK_SIZE;
            }
        }
        co += 1;
    }
}

/// Warp-accelerated right-side triangular solve (`X * op(A_kk) = B`, `jb <= 32`) for 32-lane plane
/// backends (CUDA and Vulkan SPIR-V). Launches `32 x 8` threads per `32 x 32` tile of `B`; each
/// warp solves 4 rows simultaneously in registers via `plane_shuffle` in 32 steps (4x ILP).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_right_warp_kernel<F: Float>(
    a: &[F],
    b: &mut [F],
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    m_u32: u32,
    jb_u32: u32,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let m = m_u32 as usize;
    let jb = jb_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;

    let row0 = (CUBE_POS_X as usize) * TRSM_BLOCK_SIZE;
    if row0 >= m {
        terminate!();
    }
    let rem_rows = m - row0;
    let mut nr = rem_rows;
    if nr > TRSM_BLOCK_SIZE {
        nr = TRSM_BLOCK_SIZE;
    }

    let mut sa = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);

    // Coalesced cooperative load of op(A_kk)[p, c] into row-major sa[p * stride + c] with
    // pre-inverted diagonal so sa[k * stride + lane] is stride-1 across lanes.
    if comptime!(!is_trans) {
        if lane < jb {
            let mut c = warp;
            while c < jb {
                let val = a[a_off + lane + c * lda];
                if comptime!(!is_unit) {
                    if lane == c {
                        sa[lane * TRSM_SMEM_STRIDE + c] = if val != F::new(0.0_f32) {
                            F::new(1.0_f32) / val
                        } else {
                            F::new(0.0_f32)
                        };
                    } else {
                        sa[lane * TRSM_SMEM_STRIDE + c] = val;
                    }
                } else {
                    sa[lane * TRSM_SMEM_STRIDE + c] = val;
                }
                c += TRSM_WARPS;
            }
        }
    } else if lane < jb {
        let mut p = warp;
        while p < jb {
            let val = a[a_off + lane + p * lda];
            if comptime!(!is_unit) {
                if lane == p {
                    sa[p * TRSM_SMEM_STRIDE + lane] = if val != F::new(0.0_f32) {
                        F::new(1.0_f32) / val
                    } else {
                        F::new(0.0_f32)
                    };
                } else {
                    sa[p * TRSM_SMEM_STRIDE + lane] = val;
                }
            } else {
                sa[p * TRSM_SMEM_STRIDE + lane] = val;
            }
            p += TRSM_WARPS;
        }
    }

    // Coalesced cooperative load of B[row0..row0+nr, 0..jb] into sb[r * stride + c].
    if lane < nr {
        let g_row = row0 + lane;
        let mut c = warp;
        while c < jb {
            sb[lane * TRSM_SMEM_STRIDE + c] = b[b_off + g_row + c * ldb];
            c += TRSM_WARPS;
        }
    }
    sync_cube();

    // Each warp solves 4 rows simultaneously in registers (4x ILP, 32 steps).
    let r0 = warp;
    let r1 = warp + 8;
    let r2 = warp + 16;
    let r3 = warp + 24;

    let mut x0 = if r0 < nr && lane < jb {
        sb[r0 * TRSM_SMEM_STRIDE + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x1 = if r1 < nr && lane < jb {
        sb[r1 * TRSM_SMEM_STRIDE + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x2 = if r2 < nr && lane < jb {
        sb[r2 * TRSM_SMEM_STRIDE + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x3 = if r3 < nr && lane < jb {
        sb[r3 * TRSM_SMEM_STRIDE + lane]
    } else {
        F::new(0.0_f32)
    };

    if comptime!(!op_is_lower) {
        let mut k = 0usize;
        while k < jb {
            if comptime!(!is_unit) {
                if lane == k {
                    let inv = sa[k * TRSM_SMEM_STRIDE + k];
                    x0 *= inv;
                    x1 *= inv;
                    x2 *= inv;
                    x3 *= inv;
                }
            }
            let xk0 = plane_shuffle(x0, k as u32);
            let xk1 = plane_shuffle(x1, k as u32);
            let xk2 = plane_shuffle(x2, k as u32);
            let xk3 = plane_shuffle(x3, k as u32);
            if lane > k && lane < jb {
                let a_kl = sa[k * TRSM_SMEM_STRIDE + lane];
                x0 -= a_kl * xk0;
                x1 -= a_kl * xk1;
                x2 -= a_kl * xk2;
                x3 -= a_kl * xk3;
            }
            k += 1;
        }
    } else {
        let mut step = 0usize;
        while step < jb {
            let k = jb - 1 - step;
            if comptime!(!is_unit) {
                if lane == k {
                    let inv = sa[k * TRSM_SMEM_STRIDE + k];
                    x0 *= inv;
                    x1 *= inv;
                    x2 *= inv;
                    x3 *= inv;
                }
            }
            let xk0 = plane_shuffle(x0, k as u32);
            let xk1 = plane_shuffle(x1, k as u32);
            let xk2 = plane_shuffle(x2, k as u32);
            let xk3 = plane_shuffle(x3, k as u32);
            if lane < k {
                let a_kl = sa[k * TRSM_SMEM_STRIDE + lane];
                x0 -= a_kl * xk0;
                x1 -= a_kl * xk1;
                x2 -= a_kl * xk2;
                x3 -= a_kl * xk3;
            }
            step += 1;
        }
    }

    if lane < jb {
        if r0 < nr {
            sb[r0 * TRSM_SMEM_STRIDE + lane] = x0;
        }
        if r1 < nr {
            sb[r1 * TRSM_SMEM_STRIDE + lane] = x1;
        }
        if r2 < nr {
            sb[r2 * TRSM_SMEM_STRIDE + lane] = x2;
        }
        if r3 < nr {
            sb[r3 * TRSM_SMEM_STRIDE + lane] = x3;
        }
    }
    sync_cube();

    // Coalesced cooperative store back to B.
    if lane < nr {
        let g_row = row0 + lane;
        let mut c = warp;
        while c < jb {
            b[b_off + g_row + c * ldb] = sb[lane * TRSM_SMEM_STRIDE + c];
            c += TRSM_WARPS;
        }
    }
}

/// Helper: solve 4 rows of `sb` in registers via `plane_shuffle` for `trsm_right_fused_panel_kernel`.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_right_solve4_warp<F: Float>(
    sa: &Shared<[F]>,
    sb: &mut Shared<[F]>,
    sb_stride: usize,
    r_base: usize,
    nr: usize,
    p0: usize,
    pb: usize,
    #[comptime] op_is_lower: bool,
    #[comptime] is_unit: bool,
) {
    let lane = UNIT_POS_X as usize;
    let r0 = r_base;
    let r1 = r_base + TRSM_WARPS;
    let r2 = r_base + 2 * TRSM_WARPS;
    let r3 = r_base + 3 * TRSM_WARPS;

    let mut x0 = if r0 < nr && lane < pb {
        sb[r0 * sb_stride + p0 + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x1 = if r1 < nr && lane < pb {
        sb[r1 * sb_stride + p0 + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x2 = if r2 < nr && lane < pb {
        sb[r2 * sb_stride + p0 + lane]
    } else {
        F::new(0.0_f32)
    };
    let mut x3 = if r3 < nr && lane < pb {
        sb[r3 * sb_stride + p0 + lane]
    } else {
        F::new(0.0_f32)
    };

    let inv_self = if comptime!(!is_unit) {
        if lane < pb {
            sa[lane * TRSM_SMEM_STRIDE + lane]
        } else {
            F::new(1.0_f32)
        }
    } else {
        F::new(1.0_f32)
    };

    if comptime!(!op_is_lower) {
        let mut k = 0usize;
        while k < pb {
            if comptime!(!is_unit) {
                if lane == k {
                    x0 *= inv_self;
                    x1 *= inv_self;
                    x2 *= inv_self;
                    x3 *= inv_self;
                }
            }
            let xk0 = plane_shuffle(x0, k as u32);
            let xk1 = plane_shuffle(x1, k as u32);
            let xk2 = plane_shuffle(x2, k as u32);
            let xk3 = plane_shuffle(x3, k as u32);
            if lane > k && lane < pb {
                let a_kl = sa[k * TRSM_SMEM_STRIDE + lane];
                x0 -= a_kl * xk0;
                x1 -= a_kl * xk1;
                x2 -= a_kl * xk2;
                x3 -= a_kl * xk3;
            }
            k += 1;
        }
    } else {
        let mut step = 0usize;
        while step < pb {
            let k = pb - 1 - step;
            if comptime!(!is_unit) {
                if lane == k {
                    x0 *= inv_self;
                    x1 *= inv_self;
                    x2 *= inv_self;
                    x3 *= inv_self;
                }
            }
            let xk0 = plane_shuffle(x0, k as u32);
            let xk1 = plane_shuffle(x1, k as u32);
            let xk2 = plane_shuffle(x2, k as u32);
            let xk3 = plane_shuffle(x3, k as u32);
            if lane < k {
                let a_kl = sa[k * TRSM_SMEM_STRIDE + lane];
                x0 -= a_kl * xk0;
                x1 -= a_kl * xk1;
                x2 -= a_kl * xk2;
                x3 -= a_kl * xk3;
            }
            step += 1;
        }
    }

    if lane < pb {
        if r0 < nr {
            sb[r0 * sb_stride + p0 + lane] = x0;
        }
        if r1 < nr {
            sb[r1 * sb_stride + p0 + lane] = x1;
        }
        if r2 < nr {
            sb[r2 * sb_stride + p0 + lane] = x2;
        }
        if r3 < nr {
            sb[r3 * sb_stride + p0 + lane] = x3;
        }
    }
}

/// Helper: in-SMEM GEMM update of `rows_per_cta / 8` (`1`, `2`, `4`, or `8`) rows per warp for
/// `trsm_right_fused_panel_kernel` with full register reuse of `sa[k, lane]`.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_right_gemm_update_warp<F: Float>(
    sa: &Shared<[F]>,
    sb: &mut Shared<[F]>,
    sb_stride: usize,
    warp: usize,
    nr: usize,
    p0: usize,
    pb: usize,
    c0: usize,
    cb: usize,
    #[comptime] rows_per_cta: usize,
) {
    let lane = UNIT_POS_X as usize;
    if lane < cb {
        if comptime!(rows_per_cta == 8) {
            let r0 = warp;
            if r0 < nr {
                let mut acc = sb[r0 * sb_stride + c0 + lane];
                let x0 = r0 * sb_stride + p0;
                if pb == TRSM_BLOCK_SIZE {
                    #[unroll]
                    for k in 0..TRSM_BLOCK_SIZE {
                        acc -= sb[x0 + k] * sa[k * TRSM_SMEM_STRIDE + lane];
                    }
                } else {
                    let mut k = 0usize;
                    while k < pb {
                        acc -= sb[x0 + k] * sa[k * TRSM_SMEM_STRIDE + lane];
                        k += 1;
                    }
                }
                sb[r0 * sb_stride + c0 + lane] = acc;
            }
        } else if comptime!(rows_per_cta == 16) {
            let r0 = warp;
            let r1 = warp + TRSM_WARPS;
            let mut a0 = sb[r0 * sb_stride + c0 + lane];
            let mut a1 = sb[r1 * sb_stride + c0 + lane];
            let x0 = r0 * sb_stride + p0;
            let x1 = r1 * sb_stride + p0;
            if pb == TRSM_BLOCK_SIZE {
                #[unroll]
                for k in 0..TRSM_BLOCK_SIZE {
                    let v = sa[k * TRSM_SMEM_STRIDE + lane];
                    a0 -= sb[x0 + k] * v;
                    a1 -= sb[x1 + k] * v;
                }
            } else {
                let mut k = 0usize;
                while k < pb {
                    let v = sa[k * TRSM_SMEM_STRIDE + lane];
                    a0 -= sb[x0 + k] * v;
                    a1 -= sb[x1 + k] * v;
                    k += 1;
                }
            }
            if r0 < nr {
                sb[r0 * sb_stride + c0 + lane] = a0;
            }
            if r1 < nr {
                sb[r1 * sb_stride + c0 + lane] = a1;
            }
        } else if comptime!(rows_per_cta == 32) {
            let r0 = warp;
            let r1 = warp + TRSM_WARPS;
            let r2 = warp + 2 * TRSM_WARPS;
            let r3 = warp + 3 * TRSM_WARPS;
            let mut a0 = sb[r0 * sb_stride + c0 + lane];
            let mut a1 = sb[r1 * sb_stride + c0 + lane];
            let mut a2 = sb[r2 * sb_stride + c0 + lane];
            let mut a3 = sb[r3 * sb_stride + c0 + lane];
            let x0 = r0 * sb_stride + p0;
            let x1 = r1 * sb_stride + p0;
            let x2 = r2 * sb_stride + p0;
            let x3 = r3 * sb_stride + p0;
            if pb == TRSM_BLOCK_SIZE {
                #[unroll]
                for k in 0..TRSM_BLOCK_SIZE {
                    let v = sa[k * TRSM_SMEM_STRIDE + lane];
                    a0 -= sb[x0 + k] * v;
                    a1 -= sb[x1 + k] * v;
                    a2 -= sb[x2 + k] * v;
                    a3 -= sb[x3 + k] * v;
                }
            } else {
                let mut k = 0usize;
                while k < pb {
                    let v = sa[k * TRSM_SMEM_STRIDE + lane];
                    a0 -= sb[x0 + k] * v;
                    a1 -= sb[x1 + k] * v;
                    a2 -= sb[x2 + k] * v;
                    a3 -= sb[x3 + k] * v;
                    k += 1;
                }
            }
            if r0 < nr {
                sb[r0 * sb_stride + c0 + lane] = a0;
            }
            if r1 < nr {
                sb[r1 * sb_stride + c0 + lane] = a1;
            }
            if r2 < nr {
                sb[r2 * sb_stride + c0 + lane] = a2;
            }
            if r3 < nr {
                sb[r3 * sb_stride + c0 + lane] = a3;
            }
        } else {
            // rows_per_cta == 64: 8x register reuse of sa[k, lane].
            let r0 = warp;
            let r1 = warp + TRSM_WARPS;
            let r2 = warp + 2 * TRSM_WARPS;
            let r3 = warp + 3 * TRSM_WARPS;
            let r4 = warp + 4 * TRSM_WARPS;
            let r5 = warp + 5 * TRSM_WARPS;
            let r6 = warp + 6 * TRSM_WARPS;
            let r7 = warp + 7 * TRSM_WARPS;
            let mut a0 = sb[r0 * sb_stride + c0 + lane];
            let mut a1 = sb[r1 * sb_stride + c0 + lane];
            let mut a2 = sb[r2 * sb_stride + c0 + lane];
            let mut a3 = sb[r3 * sb_stride + c0 + lane];
            let mut a4 = sb[r4 * sb_stride + c0 + lane];
            let mut a5 = sb[r5 * sb_stride + c0 + lane];
            let mut a6 = sb[r6 * sb_stride + c0 + lane];
            let mut a7 = sb[r7 * sb_stride + c0 + lane];
            let x0 = r0 * sb_stride + p0;
            let x1 = r1 * sb_stride + p0;
            let x2 = r2 * sb_stride + p0;
            let x3 = r3 * sb_stride + p0;
            let x4 = r4 * sb_stride + p0;
            let x5 = r5 * sb_stride + p0;
            let x6 = r6 * sb_stride + p0;
            let x7 = r7 * sb_stride + p0;
            if pb == TRSM_BLOCK_SIZE {
                #[unroll]
                for k in 0..TRSM_BLOCK_SIZE {
                    let v = sa[k * TRSM_SMEM_STRIDE + lane];
                    a0 -= sb[x0 + k] * v;
                    a1 -= sb[x1 + k] * v;
                    a2 -= sb[x2 + k] * v;
                    a3 -= sb[x3 + k] * v;
                    a4 -= sb[x4 + k] * v;
                    a5 -= sb[x5 + k] * v;
                    a6 -= sb[x6 + k] * v;
                    a7 -= sb[x7 + k] * v;
                }
            } else {
                let mut k = 0usize;
                while k < pb {
                    let v = sa[k * TRSM_SMEM_STRIDE + lane];
                    a0 -= sb[x0 + k] * v;
                    a1 -= sb[x1 + k] * v;
                    a2 -= sb[x2 + k] * v;
                    a3 -= sb[x3 + k] * v;
                    a4 -= sb[x4 + k] * v;
                    a5 -= sb[x5 + k] * v;
                    a6 -= sb[x6 + k] * v;
                    a7 -= sb[x7 + k] * v;
                    k += 1;
                }
            }
            if r0 < nr {
                sb[r0 * sb_stride + c0 + lane] = a0;
            }
            if r1 < nr {
                sb[r1 * sb_stride + c0 + lane] = a1;
            }
            if r2 < nr {
                sb[r2 * sb_stride + c0 + lane] = a2;
            }
            if r3 < nr {
                sb[r3 * sb_stride + c0 + lane] = a3;
            }
            if r4 < nr {
                sb[r4 * sb_stride + c0 + lane] = a4;
            }
            if r5 < nr {
                sb[r5 * sb_stride + c0 + lane] = a5;
            }
            if r6 < nr {
                sb[r6 * sb_stride + c0 + lane] = a6;
            }
            if r7 < nr {
                sb[r7 * sb_stride + c0 + lane] = a7;
            }
        }
    }
}

/// Fused multi-block warp-accelerated right-side triangular solve (`X * op(A_kk) = B`,
/// `jb_macro <= macro_blk`) for 32-lane plane backends. Supports `rows_per_cta` in `{8, 16, 32, 64}`
/// (`1..8` rows per warp) with 32-lane coalesced global I/O and 2x/4x/8x register-blocked
/// intra-panel GEMM updates.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn trsm_right_fused_panel_kernel<F: Float>(
    a: &[F],
    b: &mut [F],
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    m_u32: u32,
    jb_macro_u32: u32,
    #[comptime] macro_blk: usize,
    #[comptime] rows_per_cta: usize,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * TRSM_BLOCK_SIZE + lane;
    let m = m_u32 as usize;
    let jb_macro = jb_macro_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;

    let row0 = (CUBE_POS_X as usize) * rows_per_cta;
    if row0 >= m {
        terminate!();
    }
    let rem_rows = m - row0;
    let mut nr = rem_rows;
    if nr > rows_per_cta {
        nr = rows_per_cta;
    }

    let sb_stride = comptime!(macro_blk + 1);
    let mut sa = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(rows_per_cta * sb_stride);

    // Coalesced cooperative load of B[row0..row0+nr, 0..jb_macro] into sb[r * sb_stride + col].
    if comptime!(rows_per_cta == 64) {
        let mut c = warp;
        while c < jb_macro {
            if lane < nr {
                sb[lane * sb_stride + c] = b[b_off + (row0 + lane) + c * ldb];
            }
            if lane + TRSM_BLOCK_SIZE < nr {
                sb[(lane + TRSM_BLOCK_SIZE) * sb_stride + c] =
                    b[b_off + (row0 + lane + TRSM_BLOCK_SIZE) + c * ldb];
            }
            c += TRSM_WARPS;
        }
    } else {
        let r_mask = comptime!(rows_per_cta - 1);
        let c_step = comptime!(256 / rows_per_cta);
        let r_load = tid & r_mask;
        let c_init = tid / rows_per_cta;
        if r_load < nr {
            let g_row = row0 + r_load;
            let mut c = c_init;
            while c < jb_macro {
                sb[r_load * sb_stride + c] = b[b_off + g_row + c * ldb];
                c += c_step;
            }
        }
    }
    sync_cube();

    let n_sub = jb_macro.div_ceil(TRSM_BLOCK_SIZE);
    let r0 = warp;
    let r1 = warp + TRSM_WARPS;

    let mut p_step = 0usize;
    while p_step < n_sub {
        let p_blk = if comptime!(!op_is_lower) {
            p_step
        } else {
            n_sub - 1 - p_step
        };
        let p0 = p_blk * TRSM_BLOCK_SIZE;
        let rem_p = jb_macro - p0;
        let mut pb = rem_p;
        if pb > TRSM_BLOCK_SIZE {
            pb = TRSM_BLOCK_SIZE;
        }

        // 1. Load diagonal pb x pb block op(A)[p0..p0+pb, p0..p0+pb] into sa[p * 33 + c].
        if comptime!(!is_trans) {
            if lane < pb {
                let mut c = warp;
                while c < pb {
                    let val = a[a_off + (p0 + lane) + (p0 + c) * lda];
                    if comptime!(!is_unit) {
                        if lane == c {
                            sa[lane * TRSM_SMEM_STRIDE + c] = if val != F::new(0.0_f32) {
                                F::new(1.0_f32) / val
                            } else {
                                F::new(0.0_f32)
                            };
                        } else {
                            sa[lane * TRSM_SMEM_STRIDE + c] = val;
                        }
                    } else {
                        sa[lane * TRSM_SMEM_STRIDE + c] = val;
                    }
                    c += TRSM_WARPS;
                }
            }
        } else if lane < pb {
            let mut p = warp;
            while p < pb {
                let val = a[a_off + (p0 + lane) + (p0 + p) * lda];
                if comptime!(!is_unit) {
                    if lane == p {
                        sa[p * TRSM_SMEM_STRIDE + lane] = if val != F::new(0.0_f32) {
                            F::new(1.0_f32) / val
                        } else {
                            F::new(0.0_f32)
                        };
                    } else {
                        sa[p * TRSM_SMEM_STRIDE + lane] = val;
                    }
                } else {
                    sa[p * TRSM_SMEM_STRIDE + lane] = val;
                }
                p += TRSM_WARPS;
            }
        }
        sync_cube();

        // 2. Solve sb[0..nr, p0..p0+pb] in registers via plane_shuffle.
        if comptime!(rows_per_cta >= 32) {
            trsm_right_solve4_warp(
                &sa,
                &mut sb,
                sb_stride,
                warp,
                nr,
                p0,
                pb,
                op_is_lower,
                is_unit,
            );
            if comptime!(rows_per_cta == 64) {
                trsm_right_solve4_warp(
                    &sa,
                    &mut sb,
                    sb_stride,
                    warp + TRSM_BLOCK_SIZE,
                    nr,
                    p0,
                    pb,
                    op_is_lower,
                    is_unit,
                );
            }
        } else {
            let mut x0 = if r0 < nr && lane < pb {
                sb[r0 * sb_stride + p0 + lane]
            } else {
                F::new(0.0_f32)
            };
            let mut x1 = if comptime!(rows_per_cta > TRSM_WARPS) {
                if r1 < nr && lane < pb {
                    sb[r1 * sb_stride + p0 + lane]
                } else {
                    F::new(0.0_f32)
                }
            } else {
                F::new(0.0_f32)
            };

            let inv_self = if comptime!(!is_unit) {
                if lane < pb {
                    sa[lane * TRSM_SMEM_STRIDE + lane]
                } else {
                    F::new(1.0_f32)
                }
            } else {
                F::new(1.0_f32)
            };

            if comptime!(!op_is_lower) {
                let mut k = 0usize;
                while k < pb {
                    if comptime!(!is_unit) {
                        if lane == k {
                            x0 *= inv_self;
                            if comptime!(rows_per_cta > TRSM_WARPS) {
                                x1 *= inv_self;
                            }
                        }
                    }
                    let xk0 = plane_shuffle(x0, k as u32);
                    let xk1 = if comptime!(rows_per_cta > TRSM_WARPS) {
                        plane_shuffle(x1, k as u32)
                    } else {
                        F::new(0.0_f32)
                    };
                    if lane > k && lane < pb {
                        let a_kl = sa[k * TRSM_SMEM_STRIDE + lane];
                        x0 -= a_kl * xk0;
                        if comptime!(rows_per_cta > TRSM_WARPS) {
                            x1 -= a_kl * xk1;
                        }
                    }
                    k += 1;
                }
            } else {
                let mut step = 0usize;
                while step < pb {
                    let k = pb - 1 - step;
                    if comptime!(!is_unit) {
                        if lane == k {
                            x0 *= inv_self;
                            if comptime!(rows_per_cta > TRSM_WARPS) {
                                x1 *= inv_self;
                            }
                        }
                    }
                    let xk0 = plane_shuffle(x0, k as u32);
                    let xk1 = if comptime!(rows_per_cta > TRSM_WARPS) {
                        plane_shuffle(x1, k as u32)
                    } else {
                        F::new(0.0_f32)
                    };
                    if lane < k {
                        let a_kl = sa[k * TRSM_SMEM_STRIDE + lane];
                        x0 -= a_kl * xk0;
                        if comptime!(rows_per_cta > TRSM_WARPS) {
                            x1 -= a_kl * xk1;
                        }
                    }
                    step += 1;
                }
            }

            if lane < pb {
                if r0 < nr {
                    sb[r0 * sb_stride + p0 + lane] = x0;
                }
                if comptime!(rows_per_cta > TRSM_WARPS) && r1 < nr {
                    sb[r1 * sb_stride + p0 + lane] = x1;
                }
            }
        }
        sync_cube();

        // 3. In-SMEM GEMM update of remaining columns inside this macro-panel.
        let mut c0 = 0usize;
        let mut c_limit = p0;
        if comptime!(!op_is_lower) {
            c0 = p0 + TRSM_BLOCK_SIZE;
            c_limit = jb_macro;
        }
        while c0 < c_limit {
            let rem_c = c_limit - c0;
            let mut cb = rem_c;
            if cb > TRSM_BLOCK_SIZE {
                cb = TRSM_BLOCK_SIZE;
            }

            if comptime!(!is_trans) {
                if lane < pb {
                    let mut c_loc = warp;
                    while c_loc < cb {
                        sa[lane * TRSM_SMEM_STRIDE + c_loc] =
                            a[a_off + (p0 + lane) + (c0 + c_loc) * lda];
                        c_loc += TRSM_WARPS;
                    }
                }
            } else if lane < cb {
                let mut k = warp;
                while k < pb {
                    sa[k * TRSM_SMEM_STRIDE + lane] = a[a_off + (c0 + lane) + (p0 + k) * lda];
                    k += TRSM_WARPS;
                }
            }
            sync_cube();

            trsm_right_gemm_update_warp(
                &sa,
                &mut sb,
                sb_stride,
                warp,
                nr,
                p0,
                pb,
                c0,
                cb,
                rows_per_cta,
            );
            sync_cube();

            c0 += TRSM_BLOCK_SIZE;
        }

        p_step += 1;
    }

    // Coalesced cooperative store back to B.
    if comptime!(rows_per_cta == 64) {
        let mut c = warp;
        while c < jb_macro {
            if lane < nr {
                b[b_off + (row0 + lane) + c * ldb] = sb[lane * sb_stride + c];
            }
            if lane + TRSM_BLOCK_SIZE < nr {
                b[b_off + (row0 + lane + TRSM_BLOCK_SIZE) + c * ldb] =
                    sb[(lane + TRSM_BLOCK_SIZE) * sb_stride + c];
            }
            c += TRSM_WARPS;
        }
    } else {
        let r_mask = comptime!(rows_per_cta - 1);
        let c_step = comptime!(256 / rows_per_cta);
        let r_load = tid & r_mask;
        let c_init = tid / rows_per_cta;
        if r_load < nr {
            let g_row = row0 + r_load;
            let mut c = c_init;
            while c < jb_macro {
                b[b_off + g_row + c * ldb] = sb[r_load * sb_stride + c];
                c += c_step;
            }
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trsm_right_block_kernel<F: Float>(
    a: &[F],
    b: &mut [F],
    a_offset: u32,
    lda_u32: u32,
    b_offset: u32,
    ldb_u32: u32,
    m_u32: u32,
    jb_u32: u32,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_unit: bool,
) {
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let jb = jb_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let b_off = b_offset as usize;
    let ldb = ldb_u32 as usize;

    let row0 = (CUBE_POS_X as usize) * TRSM_BLOCK_SIZE;
    if row0 >= m {
        terminate!();
    }
    let rem_rows = m - row0;
    let mut nr = rem_rows;
    if nr > TRSM_BLOCK_SIZE {
        nr = TRSM_BLOCK_SIZE;
    }

    let mut sa = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);
    let mut sb = Shared::<[F]>::new_slice(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);

    // Load op(A_kk)[row, col] into sa[col * stride + row] with pre-inverted diagonal.
    if tid < jb {
        let mut c = 0usize;
        while c < jb {
            let val = if comptime!(is_trans) {
                a[a_off + c + tid * lda]
            } else {
                a[a_off + tid + c * lda]
            };
            if comptime!(!is_unit) {
                if c == tid {
                    sa[c * TRSM_SMEM_STRIDE + tid] = if val != F::new(0.0_f32) {
                        F::new(1.0_f32) / val
                    } else {
                        F::new(0.0_f32)
                    };
                } else {
                    sa[c * TRSM_SMEM_STRIDE + tid] = val;
                }
            } else {
                sa[c * TRSM_SMEM_STRIDE + tid] = val;
            }
            c += 1;
        }
    }
    // Coalesced load of B[row0..row0+nr, 0..jb] into sb[c * stride + tid].
    if tid < nr {
        let g_row = row0 + tid;
        let mut c = 0usize;
        while c < jb {
            sb[c * TRSM_SMEM_STRIDE + tid] = b[b_off + g_row + c * ldb];
            c += 1;
        }
    }
    sync_cube();

    // Thread `tid` solves row `tid` of `X * op(A_kk) = B`:
    // - op(A) upper -> forward over columns c = 0..jb
    // - op(A) lower -> backward over columns c = jb-1..0
    if tid < nr {
        if comptime!(!op_is_lower) {
            let mut c = 0usize;
            while c < jb {
                let mut sum = sb[c * TRSM_SMEM_STRIDE + tid];
                let mut p = 0usize;
                while p < c {
                    sum -= sb[p * TRSM_SMEM_STRIDE + tid] * sa[c * TRSM_SMEM_STRIDE + p];
                    p += 1;
                }
                if comptime!(!is_unit) {
                    sum *= sa[c * TRSM_SMEM_STRIDE + c];
                }
                sb[c * TRSM_SMEM_STRIDE + tid] = sum;
                c += 1;
            }
        } else {
            let mut step = 0usize;
            while step < jb {
                let c = jb - 1 - step;
                let mut sum = sb[c * TRSM_SMEM_STRIDE + tid];
                let mut p = c + 1;
                while p < jb {
                    sum -= sb[p * TRSM_SMEM_STRIDE + tid] * sa[c * TRSM_SMEM_STRIDE + p];
                    p += 1;
                }
                if comptime!(!is_unit) {
                    sum *= sa[c * TRSM_SMEM_STRIDE + c];
                }
                sb[c * TRSM_SMEM_STRIDE + tid] = sum;
                step += 1;
            }
        }

        // Coalesced store back to B.
        let g_row = row0 + tid;
        let mut c = 0usize;
        while c < jb {
            b[b_off + g_row + c * ldb] = sb[c * TRSM_SMEM_STRIDE + tid];
            c += 1;
        }
    }
}

/// Internal submatrix `gemm`:
/// $C[c_{\text{off}}..] \leftarrow \alpha \operatorname{op}(A[a_{\text{off}}..]) \operatorname{op}(B[b_{\text{off}}..]) + \beta C[c_{\text{off}}..]$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: F,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
    beta: F,
    c: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let blocks64 = m.div_ceil(TILE_M) * n.div_ceil(TILE_N);
    let blocks32 = m.div_ceil(TILE32) * n.div_ceil(TILE32);
    let beta_is_zero = beta == F::new(0.0);

    // Vectorized double-buffered `f32` path (`LDG.128` / `LDS.128` / `STG.128`, 16 KB XOR-swizzled smem).
    // Column-major `vec4` packs along `m` (for `C` and `NoTrans A`), along `n` ONLY when
    // `trans_b == Trans`, and along `k` ONLY when `trans_a == Trans || trans_b == NoTrans`.
    let n_vec4_ok = trans_b == Transpose::NoTrans || (n & 3) == 0;
    let k_vec4_ok = (trans_a == Transpose::NoTrans && trans_b == Transpose::Trans) || (k & 3) == 0;
    if core::mem::size_of::<F>() == 4
        && k >= 16
        && (m & 3) == 0
        && n_vec4_ok
        && k_vec4_ok
        && (a_offset & 3) == 0
        && (lda & 3) == 0
        && (b_offset & 3) == 0
        && (ldb & 3) == 0
        && (c_offset & 3) == 0
        && (ldc & 3) == 0
        && (a.len & 3) == 0
        && (b.len & 3) == 0
        && (c.len & 3) == 0
    {
        let needs_shuffle = trans_a == Transpose::Trans || trans_b == Transpose::NoTrans;
        let (use_plane, num_warps) = plane_reduce_params(client);
        let vec4_ok = !needs_shuffle || (use_plane && num_warps == 8);
        if vec4_ok {
            let gx128 = m.div_ceil(TILE128);
            let gy128 = n.div_ceil(TILE128);
            let blocks128 = gx128 * gy128;
            if blocks128 >= 128 && k >= 128 {
                unsafe {
                    gemm_tile128_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(gx128 as u32, gy128 as u32, 1),
                        CubeDim::new_2d(WG_DIM, WG_DIM),
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        c.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        k as u32,
                        k as u32,
                        (a_offset >> 2) as u32,
                        (lda >> 2) as u32,
                        (b_offset >> 2) as u32,
                        (ldb >> 2) as u32,
                        (c_offset >> 2) as u32,
                        (ldc >> 2) as u32,
                        trans_a == Transpose::Trans,
                        trans_b == Transpose::Trans,
                        beta_is_zero,
                        false,
                    );
                }
                return;
            }
            if blocks128 >= 64 && k >= 512 {
                let slices = 3usize.min((k / 128).max(2));
                let k_chunk = k.div_ceil(slices).div_ceil(TILE128_K) * TILE128_K;
                let m4 = m >> 2;
                let mn4 = m4 * n;
                let partials_len = slices * m * n;
                let partials_handle = client.empty(partials_len * core::mem::size_of::<F>());
                let partials = RawBuf::new(&partials_handle, partials_len);
                unsafe {
                    gemm_tile128_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(gx128 as u32, gy128 as u32, slices as u32),
                        CubeDim::new_2d(WG_DIM, WG_DIM),
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        partials.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        k as u32,
                        k_chunk as u32,
                        (a_offset >> 2) as u32,
                        (lda >> 2) as u32,
                        (b_offset >> 2) as u32,
                        (ldb >> 2) as u32,
                        0,
                        m4 as u32,
                        trans_a == Transpose::Trans,
                        trans_b == Transpose::Trans,
                        true,
                        true,
                    );
                    splitk_reduce_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(mn4.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        partials.as_vec4_arg(),
                        c.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        m4 as u32,
                        n as u32,
                        slices as u32,
                        (c_offset >> 2) as u32,
                        (ldc >> 2) as u32,
                        beta_is_zero,
                    );
                }
                return;
            }
            if n <= 32 {
                let gx = m.div_ceil(TILE_M);
                let gy = 1usize;
                if gx < 128 && k >= 256 {
                    let max_slices = (k / 64).clamp(2, 64);
                    let target = if m * n <= 262_144 { 256 } else { 152 };
                    let slices = target.div_ceil(gx).clamp(2, max_slices);
                    let k_chunk = k.div_ceil(slices).div_ceil(TILE_K) * TILE_K;
                    let m4 = m >> 2;
                    let mn4 = m4 * n;
                    let partials_len = slices * m * n;
                    let partials_handle = client.empty(partials_len * core::mem::size_of::<F>());
                    let partials = RawBuf::new(&partials_handle, partials_len);
                    unsafe {
                        gemm_tile64x32_vec4_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(gx as u32, gy as u32, slices as u32),
                            CubeDim::new_2d(16, 8),
                            a.as_vec4_arg(),
                            b.as_vec4_arg(),
                            partials.as_vec4_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(beta, F::elem_type_native()),
                            m as u32,
                            n as u32,
                            k as u32,
                            k_chunk as u32,
                            (a_offset >> 2) as u32,
                            (lda >> 2) as u32,
                            (b_offset >> 2) as u32,
                            (ldb >> 2) as u32,
                            0,
                            m4 as u32,
                            trans_a == Transpose::Trans,
                            trans_b == Transpose::Trans,
                            true,
                            true,
                        );
                        splitk_reduce_vec4_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(mn4.div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            partials.as_vec4_arg(),
                            c.as_vec4_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(beta, F::elem_type_native()),
                            m4 as u32,
                            n as u32,
                            slices as u32,
                            (c_offset >> 2) as u32,
                            (ldc >> 2) as u32,
                            beta_is_zero,
                        );
                    }
                    return;
                }
                if gx >= 8 || k >= 64 {
                    unsafe {
                        gemm_tile64x32_vec4_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(gx as u32, gy as u32, 1),
                            CubeDim::new_2d(16, 8),
                            a.as_vec4_arg(),
                            b.as_vec4_arg(),
                            c.as_vec4_arg(),
                            InputScalar::new(alpha, F::elem_type_native()),
                            InputScalar::new(beta, F::elem_type_native()),
                            m as u32,
                            n as u32,
                            k as u32,
                            k as u32,
                            (a_offset >> 2) as u32,
                            (lda >> 2) as u32,
                            (b_offset >> 2) as u32,
                            (ldb >> 2) as u32,
                            (c_offset >> 2) as u32,
                            (ldc >> 2) as u32,
                            trans_a == Transpose::Trans,
                            trans_b == Transpose::Trans,
                            beta_is_zero,
                            false,
                        );
                    }
                    return;
                }
            }
            if (1..128).contains(&blocks64) && k >= 256 {
                let gx64 = m.div_ceil(TILE_M);
                let gy64 = n.div_ceil(TILE_N);
                let max_slices = (k / 64).clamp(2, 64);
                let target = if m * n <= 262_144 { 256 } else { 152 };
                let slices = target.div_ceil(blocks64).clamp(2, max_slices);
                let k_chunk = k.div_ceil(slices).div_ceil(TILE_K) * TILE_K;
                let m4 = m >> 2;
                let mn4 = m4 * n;
                let partials_len = slices * m * n;
                let partials_handle = client.empty(partials_len * core::mem::size_of::<F>());
                let partials = RawBuf::new(&partials_handle, partials_len);
                unsafe {
                    gemm_tile64_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(gx64 as u32, gy64 as u32, slices as u32),
                        CubeDim::new_2d(WG_DIM, WG_DIM),
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        partials.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        k as u32,
                        k_chunk as u32,
                        (a_offset >> 2) as u32,
                        (lda >> 2) as u32,
                        (b_offset >> 2) as u32,
                        (ldb >> 2) as u32,
                        0,
                        m4 as u32,
                        trans_a == Transpose::Trans,
                        trans_b == Transpose::Trans,
                        true,
                        true,
                    );
                    splitk_reduce_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(mn4.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        partials.as_vec4_arg(),
                        c.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        m4 as u32,
                        n as u32,
                        slices as u32,
                        (c_offset >> 2) as u32,
                        (ldc >> 2) as u32,
                        beta_is_zero,
                    );
                }
                return;
            }
            if blocks64 >= 64 || (blocks64 >= 8 && k >= 64) {
                let gx64 = m.div_ceil(TILE_M) as u32;
                let gy64 = n.div_ceil(TILE_N) as u32;
                unsafe {
                    gemm_tile64_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(gx64, gy64, 1),
                        CubeDim::new_2d(WG_DIM, WG_DIM),
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        c.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        m as u32,
                        n as u32,
                        k as u32,
                        k as u32,
                        (a_offset >> 2) as u32,
                        (lda >> 2) as u32,
                        (b_offset >> 2) as u32,
                        (ldb >> 2) as u32,
                        (c_offset >> 2) as u32,
                        (ldc >> 2) as u32,
                        trans_a == Transpose::Trans,
                        trans_b == Transpose::Trans,
                        beta_is_zero,
                        false,
                    );
                }
                return;
            }
        }
    }

    if blocks32 < 32 && k >= 128 {
        let grid_x = m.div_ceil(TILE16);
        let grid_y = n.div_ceil(TILE16);
        let blocks16 = grid_x * grid_y;
        let slice_cap = if blocks16 <= 4 && k >= 4096 { 128 } else { 32 };
        let max_slices = (k / 64).clamp(2, slice_cap);
        let target_blocks = if blocks16 <= 4 && k >= 4096 { 256 } else { 128 };
        let slices = target_blocks.div_ceil(blocks16).clamp(2, max_slices);
        let k_chunk = k.div_ceil(slices).div_ceil(TILE_K) * TILE_K;
        let mn = m * n;
        let partials_len = slices * mn;
        let partials_handle = client.empty(partials_len * core::mem::size_of::<F>());
        let partials = RawBuf::new(&partials_handle, partials_len);
        unsafe {
            gemm_splitk_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(grid_x as u32, grid_y as u32, slices as u32),
                CubeDim::new_2d(WG_DIM, WG_DIM),
                a.as_arg(),
                b.as_arg(),
                partials.as_arg(),
                m as u32,
                n as u32,
                k as u32,
                k_chunk as u32,
                a_offset as u32,
                lda as u32,
                b_offset as u32,
                ldb as u32,
                trans_a == Transpose::Trans,
                trans_b == Transpose::Trans,
            );
            splitk_reduce_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(mn.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                partials.as_arg(),
                c.as_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                m as u32,
                n as u32,
                slices as u32,
                c_offset as u32,
                ldc as u32,
                beta_is_zero,
            );
        }
        return;
    }

    if blocks64 < 64 {
        let grid_x = m.div_ceil(TILE32) as u32;
        let grid_y = n.div_ceil(TILE32) as u32;
        unsafe {
            gemm_tile32_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_2d(WG_DIM, WG_DIM),
                a.as_arg(),
                b.as_arg(),
                c.as_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                m as u32,
                n as u32,
                k as u32,
                a_offset as u32,
                lda as u32,
                b_offset as u32,
                ldb as u32,
                c_offset as u32,
                ldc as u32,
                trans_a == Transpose::Trans,
                trans_b == Transpose::Trans,
                beta_is_zero,
            );
        }
        return;
    }

    if core::mem::size_of::<F>() == 4 && k >= 128 {
        let gx128 = m.div_ceil(TILE128);
        let gy128 = n.div_ceil(TILE128);
        if gx128 * gy128 >= 64 {
            unsafe {
                gemm_tile128_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(gx128 as u32, gy128 as u32, 1),
                    CubeDim::new_2d(WG_DIM, WG_DIM),
                    a.as_arg(),
                    b.as_arg(),
                    c.as_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    m as u32,
                    n as u32,
                    k as u32,
                    a_offset as u32,
                    lda as u32,
                    b_offset as u32,
                    ldb as u32,
                    c_offset as u32,
                    ldc as u32,
                    trans_a == Transpose::Trans,
                    trans_b == Transpose::Trans,
                    beta_is_zero,
                );
            }
            return;
        }
    }

    let grid_x = m.div_ceil(TILE_M) as u32;
    let grid_y = n.div_ceil(TILE_N) as u32;
    unsafe {
        gemm_submatrix_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_2d(WG_DIM, WG_DIM),
            a.as_arg(),
            b.as_arg(),
            c.as_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            m as u32,
            n as u32,
            k as u32,
            a_offset as u32,
            lda as u32,
            b_offset as u32,
            ldb as u32,
            c_offset as u32,
            ldc as u32,
            trans_a == Transpose::Trans,
            trans_b == Transpose::Trans,
            beta_is_zero,
        );
    }
}

/// Column-major dense matrix-matrix product: `C ← α op(A) op(B) + β C` (BLAS `GEMM`).
///
/// Computes `C ← α op(A) op(B) + β C` where `op(A)` is `m × k`, `op(B)` is `k × n`, and `C`
/// is `m × n`, all stored in column-major layout. Follows BLAS `β == 0` overwrite semantics:
/// when `beta == 0`, `C` is overwritten without reading its prior contents (safely discarding
/// uninitialized or `NaN` values).
///
/// # Algorithm
/// Automatically dispatches across register-blocked, shared-memory tiled GPU micro-kernels
/// based on shape, alignment, and precision:
/// - Double-buffered 128-bit vectorized `128 × 128 × 8` (`8 × 8`/thread) or `64 × 64 × 16`
///   (`4 × 4`/thread) XOR-swizzled shared-memory tiles with software-pipelined prefetching.
/// - `32 × 32` medium tiles and Split-K reductions for skinny/tall shapes with large `k`.
/// - Portable scalar shared-memory tiled kernels for unaligned dimensions and WebGPU/WGSL.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the GEMM kernels are enqueued.
/// - `trans_a`: Whether to use `A` ([`Transpose::NoTrans`]) or `Aᵀ` ([`Transpose::Trans`]).
/// - `trans_b`: Whether to use `B` ([`Transpose::NoTrans`]) or `Bᵀ` ([`Transpose::Trans`]).
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Column-major left operand [`DenseMatrix`].
/// - `b`: Column-major right operand [`DenseMatrix`].
/// - `beta`: Scalar multiplier `β` applied to `C` (`0` skips reading `C`).
/// - `c`: Column-major `m × n` [`DenseMatrix`] overwritten in place with the result.
///
/// # Returns
/// `Ok(())` once the kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if the inner dimensions of `op(A)` and `op(B)`
///   differ, or if `c.nrows() != m` or `c.ncols() != n`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3
///   Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §1.1.
#[allow(clippy::too_many_arguments)]
pub fn gemm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: &DenseMatrix<F>,
    b: &DenseMatrix<F>,
    beta: F,
    c: &mut DenseMatrix<F>,
) -> Result<()> {
    let (m, ka) = match trans_a {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    let (kb, n) = match trans_b {
        Transpose::NoTrans => (b.nrows(), b.ncols()),
        Transpose::Trans => (b.ncols(), b.nrows()),
    };
    if ka != kb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm (inner dimension k)",
            expected: ka,
            actual: kb,
        });
    }
    if c.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm (C nrows)",
            expected: m,
            actual: c.nrows(),
        });
    }
    if c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm (C ncols)",
            expected: n,
            actual: c.ncols(),
        });
    }

    gemm_submatrix(
        client,
        trans_a,
        trans_b,
        m,
        n,
        ka,
        alpha,
        a.raw_buf(),
        0,
        a.ld(),
        b.raw_buf(),
        0,
        b.ld(),
        beta,
        c.raw_buf(),
        0,
        c.ld(),
    );
    Ok(())
}

/// Internal submatrix triangular GEMM (`C_tri <- alpha * op(A) * op(B)^T + beta * C_tri`):
/// - `Transpose::NoTrans`: `C_tri <- alpha * A * B^T + beta * C_tri` (`A`, `B` are `n x k`)
/// - `Transpose::Trans`:   `C_tri <- alpha * A^T * B + beta * C_tri` (`A`, `B` are `k x n`)
///
/// Updates strictly the triangle specified by `uplo` of `C[c_offset..]` in a single compact
/// triangular GPU dispatch (`tri = T * (T + 1) / 2` workgroups).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_tri_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    n: usize,
    k: usize,
    alpha: F,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
    beta: F,
    c: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    if n == 0 {
        return;
    }
    let beta_is_zero = beta == F::new(0.0);

    // Vectorized double-buffered `f32` triangular GEMM / SYRK with compact 1D dispatch and Split-K.
    // Note: `!trans` loads scalar `k` columns with `vec4` along `n`, so arbitrary `k` (e.g. `kb = 63`
    // from Bunch-Kaufman 2x2 pivots) works directly in `vec4`!
    let k_vec4_ok = trans == Transpose::NoTrans || (k & 3) == 0;
    if core::mem::size_of::<F>() == 4
        && k >= 16
        && (n & 3) == 0
        && k_vec4_ok
        && (a_offset & 3) == 0
        && (lda & 3) == 0
        && (b_offset & 3) == 0
        && (ldb & 3) == 0
        && (c_offset & 3) == 0
        && (ldc & 3) == 0
        && (a.len & 3) == 0
        && (b.len & 3) == 0
        && (c.len & 3) == 0
    {
        let needs_shuffle = trans == Transpose::Trans;
        let (use_plane, num_warps) = plane_reduce_params(client);
        let vec4_ok = !needs_shuffle || (use_plane && num_warps == 8);
        if vec4_ok {
            let tiles128 = n.div_ceil(TILE128);
            let tri128 = tiles128 * (tiles128 + 1) / 2;
            if tri128 >= 105 && k >= 60 {
                unsafe {
                    syrk_tile128_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(tri128 as u32, 1, 1),
                        CubeDim::new_2d(WG_DIM, WG_DIM),
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        c.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        n as u32,
                        k as u32,
                        k as u32,
                        (a_offset >> 2) as u32,
                        (lda >> 2) as u32,
                        (b_offset >> 2) as u32,
                        (ldb >> 2) as u32,
                        (c_offset >> 2) as u32,
                        (ldc >> 2) as u32,
                        uplo == Uplo::Lower,
                        trans == Transpose::Trans,
                        beta_is_zero,
                        false,
                    );
                }
                return;
            }
            if (36..105).contains(&tri128) && k >= 256 {
                let slices = 4usize.min((k / 128).max(2));
                let k_chunk = k.div_ceil(slices).div_ceil(TILE128_K) * TILE128_K;
                let n4 = n >> 2;
                let nn4 = n4 * n;
                let partials_len = slices * n * n;
                let partials_handle = client.empty(partials_len * core::mem::size_of::<F>());
                let partials = RawBuf::new(&partials_handle, partials_len);
                unsafe {
                    syrk_tile128_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(tri128 as u32, 1, slices as u32),
                        CubeDim::new_2d(WG_DIM, WG_DIM),
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        partials.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        n as u32,
                        k as u32,
                        k_chunk as u32,
                        (a_offset >> 2) as u32,
                        (lda >> 2) as u32,
                        (b_offset >> 2) as u32,
                        (ldb >> 2) as u32,
                        0,
                        n4 as u32,
                        uplo == Uplo::Lower,
                        trans == Transpose::Trans,
                        true,
                        true,
                    );
                    syrk_splitk_reduce_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(nn4.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        partials.as_vec4_arg(),
                        c.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        n4 as u32,
                        n as u32,
                        slices as u32,
                        (c_offset >> 2) as u32,
                        (ldc >> 2) as u32,
                        uplo == Uplo::Lower,
                        beta_is_zero,
                    );
                }
                return;
            }
            let tiles64 = n.div_ceil(TILE_M);
            let tri64 = tiles64 * (tiles64 + 1) / 2;
            if (1..100).contains(&tri64) && k >= 256 {
                let max_slices = (k / 64).clamp(2, 64);
                let slices = 152usize.div_ceil(tri64).clamp(2, max_slices);
                let k_chunk = k.div_ceil(slices).div_ceil(TILE_K) * TILE_K;
                let n4 = n >> 2;
                let nn4 = n4 * n;
                let partials_len = slices * n * n;
                let partials_handle = client.empty(partials_len * core::mem::size_of::<F>());
                let partials = RawBuf::new(&partials_handle, partials_len);
                unsafe {
                    syrk_tile64_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(tri64 as u32, 1, slices as u32),
                        CubeDim::new_2d(WG_DIM, WG_DIM),
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        partials.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        n as u32,
                        k as u32,
                        k_chunk as u32,
                        (a_offset >> 2) as u32,
                        (lda >> 2) as u32,
                        (b_offset >> 2) as u32,
                        (ldb >> 2) as u32,
                        0,
                        n4 as u32,
                        uplo == Uplo::Lower,
                        trans == Transpose::Trans,
                        true,
                        true,
                    );
                    syrk_splitk_reduce_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(nn4.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        partials.as_vec4_arg(),
                        c.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        n4 as u32,
                        n as u32,
                        slices as u32,
                        (c_offset >> 2) as u32,
                        (ldc >> 2) as u32,
                        uplo == Uplo::Lower,
                        beta_is_zero,
                    );
                }
                return;
            }
            if tri64 >= 10 || (tri64 >= 3 && k >= 64) {
                unsafe {
                    syrk_tile64_vec4_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(tri64 as u32, 1, 1),
                        CubeDim::new_2d(WG_DIM, WG_DIM),
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        c.as_vec4_arg(),
                        InputScalar::new(alpha, F::elem_type_native()),
                        InputScalar::new(beta, F::elem_type_native()),
                        n as u32,
                        k as u32,
                        k as u32,
                        (a_offset >> 2) as u32,
                        (lda >> 2) as u32,
                        (b_offset >> 2) as u32,
                        (ldb >> 2) as u32,
                        (c_offset >> 2) as u32,
                        (ldc >> 2) as u32,
                        uplo == Uplo::Lower,
                        trans == Transpose::Trans,
                        beta_is_zero,
                        false,
                    );
                }
                return;
            }
        }
    }

    let small_limit = if core::mem::size_of::<F>() == 4 && k >= 128 {
        384
    } else {
        512
    };
    if n <= small_limit {
        let tiles = n.div_ceil(TILE32);
        let tri = (tiles * (tiles + 1) / 2) as u32;
        unsafe {
            syrk_tile32_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(tri, 1, 1),
                CubeDim::new_2d(WG_DIM, WG_DIM),
                a.as_arg(),
                b.as_arg(),
                c.as_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                n as u32,
                k as u32,
                a_offset as u32,
                lda as u32,
                b_offset as u32,
                ldb as u32,
                c_offset as u32,
                ldc as u32,
                uplo == Uplo::Lower,
                trans == Transpose::Trans,
                beta_is_zero,
            );
        }
        return;
    }
    if core::mem::size_of::<F>() == 4 && n >= 1024 && k >= 128 {
        let tiles = n.div_ceil(TILE128);
        let tri = (tiles * (tiles + 1) / 2) as u32;
        unsafe {
            syrk_tile128_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(tri, 1, 1),
                CubeDim::new_2d(WG_DIM, WG_DIM),
                a.as_arg(),
                b.as_arg(),
                c.as_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                n as u32,
                k as u32,
                a_offset as u32,
                lda as u32,
                b_offset as u32,
                ldb as u32,
                c_offset as u32,
                ldc as u32,
                uplo == Uplo::Lower,
                trans == Transpose::Trans,
                beta_is_zero,
            );
        }
        return;
    }
    let tiles = n.div_ceil(TILE_M);
    let tri = (tiles * (tiles + 1) / 2) as u32;
    unsafe {
        syrk_submatrix_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(tri, 1, 1),
            CubeDim::new_2d(WG_DIM, WG_DIM),
            a.as_arg(),
            b.as_arg(),
            c.as_arg(),
            InputScalar::new(alpha, F::elem_type_native()),
            InputScalar::new(beta, F::elem_type_native()),
            n as u32,
            k as u32,
            a_offset as u32,
            lda as u32,
            b_offset as u32,
            ldb as u32,
            c_offset as u32,
            ldc as u32,
            uplo == Uplo::Lower,
            trans == Transpose::Trans,
            beta_is_zero,
        );
    }
}

/// Internal submatrix symmetric rank-$k$ update (`syrk`):
/// updates only the triangle specified by `uplo` of $C[c_{\text{off}}..]$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn syrk_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    n: usize,
    k: usize,
    alpha: F,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    beta: F,
    c: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    gemm_tri_submatrix(
        client, uplo, trans, n, k, alpha, a, a_offset, lda, a, a_offset, lda, beta, c, c_offset,
        ldc,
    );
}

/// Symmetric rank-`k` update on a column-major square matrix (BLAS `SYRK`):
/// - [`Transpose::NoTrans`]: `C ← α A Aᵀ + β C` (`A` is `n × k`, `C` is `n × n`)
/// - [`Transpose::Trans`]: `C ← α Aᵀ A + β C` (`A` is `k × n`, `C` is `n × n`)
///
/// Only the triangle specified by `uplo` is read and updated; the opposite triangle of `C` is
/// left untouched. Follows BLAS `β == 0` overwrite semantics on the active triangle.
///
/// # Algorithm
/// Launches a compact 1D triangular grid of `T (T + 1) / 2` workgroups mapped via exact
/// triangular block decoding so zero off-triangle workgroups are spawned, halving compute and
/// memory traffic relative to a full `gemm`. Uses double-buffered `128 × 128 × 8` /
/// `64 × 64 × 16` `vec4` or `32 × 32` shared-memory tiled micro-kernels with optional Split-K
/// when `k ≫ n`.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the SYRK kernels are enqueued.
/// - `uplo`: Which triangle of `C` to update ([`Uplo::Lower`] or [`Uplo::Upper`]).
/// - `trans`: [`Transpose::NoTrans`] for `A Aᵀ`, or [`Transpose::Trans`] for `Aᵀ A`.
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Column-major input [`DenseMatrix`] (`n × k` for `NoTrans`, `k × n` for `Trans`).
/// - `beta`: Scalar multiplier `β` applied to the active triangle of `C` (`0` skips reading
///   `C`).
/// - `c`: Square `n × n` column-major [`DenseMatrix`] whose `uplo` triangle is updated in
///   place.
///
/// # Returns
/// `Ok(())` once the kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `c` is not square or its dimension does not
///   match `n`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3
///   Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
///   University Press.
#[allow(clippy::too_many_arguments)]
pub fn syrk<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    alpha: F,
    a: &DenseMatrix<F>,
    beta: F,
    c: &mut DenseMatrix<F>,
) -> Result<()> {
    if c.nrows() != c.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "syrk (C must be square)",
            expected: c.nrows(),
            actual: c.ncols(),
        });
    }
    let (n, k) = match trans {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    if c.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "syrk (C dimension)",
            expected: n,
            actual: c.nrows(),
        });
    }

    syrk_submatrix(
        client,
        uplo,
        trans,
        n,
        k,
        alpha,
        a.raw_buf(),
        0,
        a.ld(),
        beta,
        c.raw_buf(),
        0,
        c.ld(),
    );
    Ok(())
}

/// Internal blocked submatrix triangular solve (`trsm`):
/// - `Side::Left`: $\operatorname{op}(A)\, X = \alpha B$ (`A` is `m x m`, `B` is `m x n`)
/// - `Side::Right`: $X\, \operatorname{op}(A) = \alpha B$ (`A` is `n x n`, `B` is `m x n`)
#[allow(clippy::too_many_arguments)]
pub(crate) fn trsm_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: F,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }

    // BLAS semantics: alpha == 0 zeroes B without reading B (NaN-safe).
    if alpha == F::new(0.0) {
        scale_submatrix(client, b, b_offset, m, n, ldb, alpha);
        return;
    }
    if alpha != F::new(1.0) {
        scale_submatrix(client, b, b_offset, m, n, ldb, alpha);
    }

    let op_is_lower = matches!(
        (uplo, trans),
        (Uplo::Lower, Transpose::NoTrans) | (Uplo::Upper, Transpose::Trans)
    );
    let is_trans = trans == Transpose::Trans;
    let is_unit = diag == Diag::Unit;
    let (use_plane, num_warps) = plane_reduce_params(client);
    let use_warp = use_plane && num_warps == 8;
    let is_f32 = core::mem::size_of::<F>() == 4;
    let max_smem = client.properties().hardware.max_shared_memory_size;

    match side {
        Side::Left => {
            let use_fused = use_warp && m > TRSM_BLOCK_SIZE;
            let (macro_blk, fused_warps, cols_per_warp) = if use_fused {
                if is_f32 {
                    if m <= 64 {
                        let cpw = if n >= 4864 && max_smem >= 24 * 1024 {
                            8usize
                        } else if n >= 1280 {
                            4usize
                        } else {
                            1usize
                        };
                        (64usize, if n <= 128 { 4usize } else { TRSM_WARPS }, cpw)
                    } else if n >= 9216 && max_smem >= 40 * 1024 {
                        (128usize, TRSM_WARPS, 8usize)
                    } else if n >= 1280 && max_smem >= 24 * 1024 {
                        (128usize, TRSM_WARPS, 4usize)
                    } else if m <= 128 {
                        (128usize, if n <= 128 { 4usize } else { TRSM_WARPS }, 1usize)
                    } else {
                        (
                            TRSM_FUSED_BLOCK_F32,
                            if n <= 128 { 4usize } else { TRSM_WARPS },
                            1usize,
                        )
                    }
                } else {
                    (
                        TRSM_FUSED_BLOCK_F64,
                        if n <= 128 { 4usize } else { TRSM_WARPS },
                        1usize,
                    )
                }
            } else {
                (TRSM_BLOCK_SIZE, TRSM_WARPS, 1usize)
            };
            let col_blocks_fused = n.div_ceil(fused_warps * cols_per_warp) as u32;
            let col_blocks_warp = n.div_ceil(TRSM_WARPS) as u32;
            let col_blocks_fb = n.div_ceil(TRSM_BLOCK_SIZE) as u32;
            if op_is_lower {
                let mut k = 0usize;
                while k < m {
                    let jb = macro_blk.min(m - k);
                    unsafe {
                        if use_fused && jb > TRSM_BLOCK_SIZE {
                            trsm_left_fused_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(col_blocks_fused, 1, 1),
                                CubeDim::new_2d(TRSM_BLOCK_SIZE as u32, fused_warps as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k) as u32,
                                ldb as u32,
                                jb as u32,
                                n as u32,
                                macro_blk,
                                fused_warps,
                                cols_per_warp,
                                true,
                                is_trans,
                                is_unit,
                            );
                        } else if use_warp {
                            trsm_left_warp_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(col_blocks_warp, 1, 1),
                                CubeDim::new_2d(TRSM_BLOCK_SIZE as u32, TRSM_WARPS as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k) as u32,
                                ldb as u32,
                                jb as u32,
                                n as u32,
                                true,
                                is_trans,
                                is_unit,
                            );
                        } else {
                            trsm_left_block_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(col_blocks_fb, 1, 1),
                                CubeDim::new_1d(TRSM_BLOCK_SIZE as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k) as u32,
                                ldb as u32,
                                jb as u32,
                                n as u32,
                                true,
                                is_trans,
                                is_unit,
                            );
                        }
                    }
                    let rem = m - (k + jb);
                    if rem > 0 {
                        let a_sub_off = match trans {
                            Transpose::NoTrans => a_offset + (k + jb) + k * lda,
                            Transpose::Trans => a_offset + k + (k + jb) * lda,
                        };
                        gemm_submatrix(
                            client,
                            trans,
                            Transpose::NoTrans,
                            rem,
                            n,
                            jb,
                            F::new(-1.0),
                            a,
                            a_sub_off,
                            lda,
                            b,
                            b_offset + k,
                            ldb,
                            F::new(1.0),
                            b,
                            b_offset + k + jb,
                            ldb,
                        );
                    }
                    k += jb;
                }
            } else {
                let num_blocks = m.div_ceil(macro_blk);
                for b_idx in (0..num_blocks).rev() {
                    let k = b_idx * macro_blk;
                    let jb = macro_blk.min(m - k);
                    unsafe {
                        if use_fused && jb > TRSM_BLOCK_SIZE {
                            trsm_left_fused_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(col_blocks_fused, 1, 1),
                                CubeDim::new_2d(TRSM_BLOCK_SIZE as u32, fused_warps as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k) as u32,
                                ldb as u32,
                                jb as u32,
                                n as u32,
                                macro_blk,
                                fused_warps,
                                cols_per_warp,
                                false,
                                is_trans,
                                is_unit,
                            );
                        } else if use_warp {
                            trsm_left_warp_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(col_blocks_warp, 1, 1),
                                CubeDim::new_2d(TRSM_BLOCK_SIZE as u32, TRSM_WARPS as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k) as u32,
                                ldb as u32,
                                jb as u32,
                                n as u32,
                                false,
                                is_trans,
                                is_unit,
                            );
                        } else {
                            trsm_left_block_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(col_blocks_fb, 1, 1),
                                CubeDim::new_1d(TRSM_BLOCK_SIZE as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k) as u32,
                                ldb as u32,
                                jb as u32,
                                n as u32,
                                false,
                                is_trans,
                                is_unit,
                            );
                        }
                    }
                    if k > 0 {
                        let a_sub_off = match trans {
                            Transpose::NoTrans => a_offset + k * lda,
                            Transpose::Trans => a_offset + k,
                        };
                        gemm_submatrix(
                            client,
                            trans,
                            Transpose::NoTrans,
                            k,
                            n,
                            jb,
                            F::new(-1.0),
                            a,
                            a_sub_off,
                            lda,
                            b,
                            b_offset + k,
                            ldb,
                            F::new(1.0),
                            b,
                            b_offset,
                            ldb,
                        );
                    }
                }
            }
        }
        Side::Right => {
            let use_fused = use_warp && n > TRSM_BLOCK_SIZE;
            let (macro_blk, rows_per_cta) = if use_fused {
                if is_f32 {
                    if n <= 64 {
                        let rpc = if m >= 4864 && max_smem >= 24 * 1024 {
                            64usize
                        } else if m >= 1280 {
                            32usize
                        } else if m >= 384 {
                            16usize
                        } else {
                            8usize
                        };
                        (64usize, rpc)
                    } else {
                        let rpc = if m >= 9216 && max_smem >= 40 * 1024 {
                            64usize
                        } else if m >= 2432 && max_smem >= 24 * 1024 {
                            32usize
                        } else if m >= 384 {
                            16usize
                        } else {
                            8usize
                        };
                        (TRSM_RIGHT_FUSED_F32, rpc)
                    }
                } else {
                    (TRSM_RIGHT_FUSED_F64, 8usize)
                }
            } else {
                (TRSM_BLOCK_SIZE, TRSM_BLOCK_SIZE)
            };
            let row_blocks_fused = m.div_ceil(rows_per_cta) as u32;
            let row_blocks = m.div_ceil(TRSM_BLOCK_SIZE) as u32;
            if !op_is_lower {
                // op(A) is upper triangular -> forward sweep over columns of B.
                let mut k = 0usize;
                while k < n {
                    let jb = macro_blk.min(n - k);
                    unsafe {
                        if use_fused && jb > TRSM_BLOCK_SIZE {
                            trsm_right_fused_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(row_blocks_fused, 1, 1),
                                CubeDim::new_2d(TRSM_BLOCK_SIZE as u32, TRSM_WARPS as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k * ldb) as u32,
                                ldb as u32,
                                m as u32,
                                jb as u32,
                                macro_blk,
                                rows_per_cta,
                                false,
                                is_trans,
                                is_unit,
                            );
                        } else if use_warp {
                            trsm_right_warp_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(row_blocks, 1, 1),
                                CubeDim::new_2d(TRSM_BLOCK_SIZE as u32, TRSM_WARPS as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k * ldb) as u32,
                                ldb as u32,
                                m as u32,
                                jb as u32,
                                false,
                                is_trans,
                                is_unit,
                            );
                        } else {
                            trsm_right_block_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(row_blocks, 1, 1),
                                CubeDim::new_1d(TRSM_BLOCK_SIZE as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k * ldb) as u32,
                                ldb as u32,
                                m as u32,
                                jb as u32,
                                false,
                                is_trans,
                                is_unit,
                            );
                        }
                    }
                    let rem = n - (k + jb);
                    if rem > 0 {
                        let a_sub_off = match trans {
                            Transpose::NoTrans => a_offset + k + (k + jb) * lda,
                            Transpose::Trans => a_offset + (k + jb) + k * lda,
                        };
                        gemm_submatrix(
                            client,
                            Transpose::NoTrans,
                            trans,
                            m,
                            rem,
                            jb,
                            F::new(-1.0),
                            b,
                            b_offset + k * ldb,
                            ldb,
                            a,
                            a_sub_off,
                            lda,
                            F::new(1.0),
                            b,
                            b_offset + (k + jb) * ldb,
                            ldb,
                        );
                    }
                    k += jb;
                }
            } else {
                // op(A) is lower triangular -> backward sweep over columns of B.
                let num_blocks = n.div_ceil(macro_blk);
                for blk in (0..num_blocks).rev() {
                    let k = blk * macro_blk;
                    let jb = macro_blk.min(n - k);
                    unsafe {
                        if use_fused && jb > TRSM_BLOCK_SIZE {
                            trsm_right_fused_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(row_blocks_fused, 1, 1),
                                CubeDim::new_2d(TRSM_BLOCK_SIZE as u32, TRSM_WARPS as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k * ldb) as u32,
                                ldb as u32,
                                m as u32,
                                jb as u32,
                                macro_blk,
                                rows_per_cta,
                                true,
                                is_trans,
                                is_unit,
                            );
                        } else if use_warp {
                            trsm_right_warp_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(row_blocks, 1, 1),
                                CubeDim::new_2d(TRSM_BLOCK_SIZE as u32, TRSM_WARPS as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k * ldb) as u32,
                                ldb as u32,
                                m as u32,
                                jb as u32,
                                true,
                                is_trans,
                                is_unit,
                            );
                        } else {
                            trsm_right_block_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(row_blocks, 1, 1),
                                CubeDim::new_1d(TRSM_BLOCK_SIZE as u32),
                                a.as_arg(),
                                b.as_arg(),
                                (a_offset + k + k * lda) as u32,
                                lda as u32,
                                (b_offset + k * ldb) as u32,
                                ldb as u32,
                                m as u32,
                                jb as u32,
                                true,
                                is_trans,
                                is_unit,
                            );
                        }
                    }
                    if k > 0 {
                        let a_sub_off = match trans {
                            Transpose::NoTrans => a_offset + k,
                            Transpose::Trans => a_offset + k * lda,
                        };
                        gemm_submatrix(
                            client,
                            Transpose::NoTrans,
                            trans,
                            m,
                            k,
                            jb,
                            F::new(-1.0),
                            b,
                            b_offset + k * ldb,
                            ldb,
                            a,
                            a_sub_off,
                            lda,
                            F::new(1.0),
                            b,
                            b_offset,
                            ldb,
                        );
                    }
                }
            }
        }
    }
}

/// Blocked triangular matrix solve (`BLAS TRSM`), overwriting `b` with the solution `X`:
/// - [`Side::Left`]: `op(A) X = α B` (`A` is `m × m`, `B` is `m × n`)
/// - [`Side::Right`]: `X op(A) = α B` (`A` is `n × n`, `B` is `m × n`)
///
/// Only the triangle of `A` specified by `uplo` is read; the opposite triangle is untouched.
/// When `diag == Diag::Unit`, the diagonal entries of `A` are assumed equal to `1` and are
/// not accessed.
///
/// # Algorithm
/// Uses a blocked right-looking / left-looking macro-panel sweep:
/// - Diagonal macro-panels (up to `256` rows/cols in `f32` or `128` in `f64` for `Side::Left`,
///   `128`/`64` for `Side::Right` on 32-lane plane backends; `32` on WGSL) are solved in fused
///   warp-shuffle kernels keeping 32×32 mini-panels in shared memory.
/// - Trailing off-diagonal updates are dispatched to tiled BLAS-3 [`gemm`] micro-kernels so
///   the bulk of the work runs at full GEMM throughput.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the solve kernels are enqueued.
/// - `side`: Whether `op(A)` multiplies `X` on the left ([`Side::Left`]) or right
///   ([`Side::Right`]).
/// - `uplo`: Which triangle of `A` stores the triangular factor ([`Uplo::Lower`] or
///   [`Uplo::Upper`]).
/// - `trans`: Whether to use `A` ([`Transpose::NoTrans`]) or `Aᵀ` ([`Transpose::Trans`]).
/// - `diag`: Whether `A` has a unit diagonal ([`Diag::Unit`]) or explicit diagonal entries
///   ([`Diag::NonUnit`]).
/// - `alpha`: Scalar multiplier `α` applied to the right-hand side `B`.
/// - `a`: Square column-major triangular [`DenseMatrix`] (`m × m` for `Side::Left`, `n × n`
///   for `Side::Right`).
/// - `b`: Column-major `m × n` [`DenseMatrix`] containing `B` on entry and overwritten in
///   place with `X` on exit.
///
/// # Returns
/// `Ok(())` once the kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or its dimension does not
///   match `b.nrows()` (`Side::Left`) or `b.ncols()` (`Side::Right`).
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3
///   Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.1.
#[allow(clippy::too_many_arguments)]
pub fn trsm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    alpha: F,
    a: &DenseMatrix<F>,
    b: &mut DenseMatrix<F>,
) -> Result<()> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsm (matrix A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let expected_a_dim = match side {
        Side::Left => b.nrows(),
        Side::Right => b.ncols(),
    };
    if a.nrows() != expected_a_dim {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsm (A dimension vs B)",
            expected: expected_a_dim,
            actual: a.nrows(),
        });
    }

    trsm_submatrix(
        client,
        side,
        uplo,
        trans,
        diag,
        b.nrows(),
        b.ncols(),
        alpha,
        a.raw_buf(),
        0,
        a.ld(),
        b.raw_buf(),
        0,
        b.ld(),
    );
    Ok(())
}

/// Zero-copy submatrix matrix-matrix product: `C ← α op(A) op(B) + β C` operating directly on
/// column-major [`DenseView`] / [`DenseViewMut`] slices without copying.
///
/// Identical mathematically and algorithmically to [`gemm`], but indexes directly into the
/// parent matrices using each view's linear offset and leading dimension `ld`. Ideal for
/// custom blocked factorizations, Schur complements, and multi-frontal updates.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the GEMM kernels are enqueued.
/// - `trans_a`: Whether to use `A` ([`Transpose::NoTrans`]) or `Aᵀ` ([`Transpose::Trans`]).
/// - `trans_b`: Whether to use `B` ([`Transpose::NoTrans`]) or `Bᵀ` ([`Transpose::Trans`]).
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Read-only column-major submatrix view [`DenseView`] of the left operand.
/// - `b`: Read-only column-major submatrix view [`DenseView`] of the right operand.
/// - `beta`: Scalar multiplier `β` applied to `C` (`0` overwrites `C` without reading it).
/// - `c`: Mutable column-major submatrix view [`DenseViewMut`] overwritten in place with the
///   result.
///
/// # Returns
/// `Ok(())` once the kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if the inner dimensions of `op(A)` and `op(B)`
///   differ, or if `c`'s dimensions do not match `(m, n)`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3
///   Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
#[allow(clippy::too_many_arguments)]
pub fn gemm_view<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: DenseView<'_, F>,
    b: DenseView<'_, F>,
    beta: F,
    c: &mut DenseViewMut<'_, F>,
) -> Result<()> {
    let (m, ka) = match trans_a {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    let (kb, n) = match trans_b {
        Transpose::NoTrans => (b.nrows(), b.ncols()),
        Transpose::Trans => (b.ncols(), b.nrows()),
    };
    if ka != kb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm_view (inner dimension k)",
            expected: ka,
            actual: kb,
        });
    }
    if c.nrows() != m {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm_view (C nrows)",
            expected: m,
            actual: c.nrows(),
        });
    }
    if c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "gemm_view (C ncols)",
            expected: n,
            actual: c.ncols(),
        });
    }
    gemm_submatrix(
        client,
        trans_a,
        trans_b,
        m,
        n,
        ka,
        alpha,
        a.raw_buf(),
        a.linear_offset(),
        a.ld(),
        b.raw_buf(),
        b.linear_offset(),
        b.ld(),
        beta,
        c.raw_buf(),
        c.linear_offset(),
        c.ld(),
    );
    Ok(())
}

/// Zero-copy submatrix symmetric rank-`k` update (`SYRK`) operating directly on column-major
/// [`DenseView`] / [`DenseViewMut`] slices without copying:
/// - [`Transpose::NoTrans`]: `C ← α A Aᵀ + β C` (`A` is `n × k`)
/// - [`Transpose::Trans`]: `C ← α Aᵀ A + β C` (`A` is `k × n`)
///
/// Only the triangle of `C` specified by `uplo` is read and modified. Uses the same compact
/// triangular tiled GPU kernels as [`syrk`] directly on the submatrix offsets and leading
/// dimensions.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the SYRK kernels are enqueued.
/// - `uplo`: Which triangle of `C` to update ([`Uplo::Lower`] or [`Uplo::Upper`]).
/// - `trans`: [`Transpose::NoTrans`] for `A Aᵀ`, or [`Transpose::Trans`] for `Aᵀ A`.
/// - `alpha`: Scalar multiplier `α`.
/// - `a`: Read-only column-major submatrix view [`DenseView`] of the input factor.
/// - `beta`: Scalar multiplier `β` applied to the active triangle of `C` (`0` skips reading
///   `C`).
/// - `c`: Square mutable column-major submatrix view [`DenseViewMut`] whose `uplo` triangle
///   is updated in place.
///
/// # Returns
/// `Ok(())` once the kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `c` is not square or its dimension does not
///   match `n`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3
///   Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
#[allow(clippy::too_many_arguments)]
pub fn syrk_view<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    trans: Transpose,
    alpha: F,
    a: DenseView<'_, F>,
    beta: F,
    c: &mut DenseViewMut<'_, F>,
) -> Result<()> {
    if c.nrows() != c.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "syrk_view (C must be square)",
            expected: c.nrows(),
            actual: c.ncols(),
        });
    }
    let (n, k) = match trans {
        Transpose::NoTrans => (a.nrows(), a.ncols()),
        Transpose::Trans => (a.ncols(), a.nrows()),
    };
    if c.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "syrk_view (C dimension)",
            expected: n,
            actual: c.nrows(),
        });
    }
    syrk_submatrix(
        client,
        uplo,
        trans,
        n,
        k,
        alpha,
        a.raw_buf(),
        a.linear_offset(),
        a.ld(),
        beta,
        c.raw_buf(),
        c.linear_offset(),
        c.ld(),
    );
    Ok(())
}

/// Zero-copy submatrix triangular matrix solve (`TRSM`) operating directly on column-major
/// [`DenseView`] / [`DenseViewMut`] slices without copying:
/// - [`Side::Left`]: `op(A) X = α B` (`A` is `m × m`, `B` is `m × n`)
/// - [`Side::Right`]: `X op(A) = α B` (`A` is `n × n`, `B` is `m × n`)
///
/// Overwrites `b` in place with `X`, accessing only the triangle of `A` specified by `uplo`.
/// Delegates to the same blocked macro-panel and tiled-GEMM kernels as [`trsm`] using the
/// views' offsets and leading dimensions.
///
/// # Parameters
/// - `client`: CubeCL compute client on which the solve kernels are enqueued.
/// - `side`: Whether `op(A)` multiplies `X` on the left ([`Side::Left`]) or right
///   ([`Side::Right`]).
/// - `uplo`: Which triangle of `A` holds the triangular factor ([`Uplo::Lower`] or
///   [`Uplo::Upper`]).
/// - `trans`: Whether to solve with `A` ([`Transpose::NoTrans`]) or `Aᵀ`
///   ([`Transpose::Trans`]).
/// - `diag`: Whether `A` has a unit diagonal ([`Diag::Unit`]) or explicit diagonal entries
///   ([`Diag::NonUnit`]).
/// - `alpha`: Scalar multiplier `α` applied to `B`.
/// - `a`: Square read-only column-major submatrix view [`DenseView`] of the triangular factor.
/// - `b`: Mutable column-major submatrix view [`DenseViewMut`] containing `B` on entry and
///   overwritten in place with `X` on exit.
///
/// # Returns
/// `Ok(())` once the kernels are enqueued.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or its dimension does not
///   match `b.nrows()` (`Side::Left`) or `b.ncols()` (`Side::Right`).
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3
///   Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
#[allow(clippy::too_many_arguments)]
pub fn trsm_view<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    alpha: F,
    a: DenseView<'_, F>,
    b: &mut DenseViewMut<'_, F>,
) -> Result<()> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsm_view (matrix A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let expected_a_dim = match side {
        Side::Left => b.nrows(),
        Side::Right => b.ncols(),
    };
    if a.nrows() != expected_a_dim {
        return Err(LibreSparseError::DimensionMismatch {
            context: "trsm_view (A dimension vs B)",
            expected: expected_a_dim,
            actual: a.nrows(),
        });
    }
    trsm_submatrix(
        client,
        side,
        uplo,
        trans,
        diag,
        b.nrows(),
        b.ncols(),
        alpha,
        a.raw_buf(),
        a.linear_offset(),
        a.ld(),
        b.raw_buf(),
        b.linear_offset(),
        b.ld(),
    );
    Ok(())
}
