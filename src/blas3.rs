//! BLAS Level-3 column-major dense matrix operations (`gemm`, `syrk`, `trsm`).
//!
//! All BLAS-3 routines are built on a register-blocked shared-memory tiled `64x64x16` CubeCL
//! micro-kernel (`4x4` per thread, `16x16` workgroup, padded shared tiles) that supports arbitrary
//! column-major submatrix offsets and leading dimensions with zero temporary matrix copies.

use cubecl::prelude::*;

use crate::dense::{DenseMatrix, Diag, RawBuf, Side, Transpose, Uplo, scale_submatrix};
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
/// Workgroup dimension along X and Y (`16 x 16 = 256` threads).
const WG_DIM: u32 = 16;

/// Panel block size for blocked `trsm` diagonal solves.
const TRSM_BLOCK_SIZE: usize = 32;
const TRSM_SMEM_STRIDE: usize = TRSM_BLOCK_SIZE + 1;

#[cube]
fn write_c_elem<F: Float + CubeElement>(
    c: &mut Array<F>,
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
    c: &mut Array<F>,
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

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gemm_submatrix_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    b: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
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

    let mut as_tile = SharedMemory::<F>::new(TILE_K * TILE_PAD_M);
    let mut bs_tile = SharedMemory::<F>::new(TILE_K * TILE_PAD_N);

    let mut c00 = F::new(0.0);
    let mut c01 = F::new(0.0);
    let mut c02 = F::new(0.0);
    let mut c03 = F::new(0.0);
    let mut c10 = F::new(0.0);
    let mut c11 = F::new(0.0);
    let mut c12 = F::new(0.0);
    let mut c13 = F::new(0.0);
    let mut c20 = F::new(0.0);
    let mut c21 = F::new(0.0);
    let mut c22 = F::new(0.0);
    let mut c23 = F::new(0.0);
    let mut c30 = F::new(0.0);
    let mut c31 = F::new(0.0);
    let mut c32 = F::new(0.0);
    let mut c33 = F::new(0.0);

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
                    F::new(0.0)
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
                    F::new(0.0)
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
                    F::new(0.0)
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
                    F::new(0.0)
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
    a: &Array<F>,
    b: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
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

    let mut as_tile = SharedMemory::<F>::new(TILE_K * TILE32_PAD);
    let mut bs_tile = SharedMemory::<F>::new(TILE_K * TILE32_PAD);

    let mut c00 = F::new(0.0);
    let mut c01 = F::new(0.0);
    let mut c10 = F::new(0.0);
    let mut c11 = F::new(0.0);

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
                    F::new(0.0)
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
                    F::new(0.0)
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
                    F::new(0.0)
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
                    F::new(0.0)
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
    a: &Array<F>,
    b: &Array<F>,
    partials: &mut Array<F>,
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

    let mut as_tile = SharedMemory::<F>::new(TILE_K * TILE16_PAD);
    let mut bs_tile = SharedMemory::<F>::new(TILE_K * TILE16_PAD);

    let mut acc = F::new(0.0);
    let mut k0 = k_start;
    while k0 < k_end {
        if comptime!(!trans_a) {
            let g_row = row_start + tx;
            let g_k = k0 + ty;
            as_tile[ty * TILE16_PAD + tx] = if g_row < m && g_k < k_end {
                a[a_off + g_row + g_k * lda]
            } else {
                F::new(0.0)
            };
        } else {
            let g_k = k0 + tx;
            let g_row = row_start + ty;
            as_tile[tx * TILE16_PAD + ty] = if g_row < m && g_k < k_end {
                a[a_off + g_k + g_row * lda]
            } else {
                F::new(0.0)
            };
        }

        if comptime!(!trans_b) {
            let g_k = k0 + tx;
            let g_col = col_start + ty;
            bs_tile[tx * TILE16_PAD + ty] = if g_k < k_end && g_col < n {
                b[b_off + g_k + g_col * ldb]
            } else {
                F::new(0.0)
            };
        } else {
            let g_col = col_start + tx;
            let g_k = k0 + ty;
            bs_tile[ty * TILE16_PAD + tx] = if g_k < k_end && g_col < n {
                b[b_off + g_col + g_k * ldb]
            } else {
                F::new(0.0)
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
    partials: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
    m_u32: u32,
    n_u32: u32,
    slices_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let idx = ABSOLUTE_POS;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let mn = m * n;
    if idx < mn {
        let slices = slices_u32 as usize;
        let mut sum = F::new(0.0);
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
    a: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
    n_u32: u32,
    k_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] trans_a: bool,
    #[comptime] beta_is_zero: bool,
) {
    if comptime!(is_lower) {
        if CUBE_POS_X < CUBE_POS_Y {
            terminate!();
        }
    } else if CUBE_POS_X > CUBE_POS_Y {
        terminate!();
    }

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;

    let row_start = (CUBE_POS_X as usize) * TILE32;
    let col_start = (CUBE_POS_Y as usize) * TILE32;

    let mut as_tile = SharedMemory::<F>::new(TILE_K * TILE32_PAD);
    let mut bs_tile = SharedMemory::<F>::new(TILE_K * TILE32_PAD);

    let mut c00 = F::new(0.0);
    let mut c01 = F::new(0.0);
    let mut c10 = F::new(0.0);
    let mut c11 = F::new(0.0);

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
                    F::new(0.0)
                };
                bs_tile[kk * TILE32_PAD + idx32] = if g_col < n && g_k < k {
                    a[a_off + g_col + g_k * lda]
                } else {
                    F::new(0.0)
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
                    F::new(0.0)
                };
                bs_tile[kk * TILE32_PAD + idx32] = if g_col < n && g_k < k {
                    a[a_off + g_k + g_col * lda]
                } else {
                    F::new(0.0)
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

    write_syrk_elem(c, c_off, ldc, r0, g0, n, alpha, beta, c00, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r0, g1, n, alpha, beta, c01, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r1, g0, n, alpha, beta, c10, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r1, g1, n, alpha, beta, c11, is_lower, beta_is_zero);
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn syrk_submatrix_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    c: &mut Array<F>,
    alpha: F,
    beta: F,
    n_u32: u32,
    k_u32: u32,
    a_offset: u32,
    lda_u32: u32,
    c_offset: u32,
    ldc_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] trans_a: bool,
    #[comptime] beta_is_zero: bool,
) {
    // Workgroup-uniform early exit for strictly off-triangle tiles.
    if comptime!(is_lower) {
        if CUBE_POS_X < CUBE_POS_Y {
            terminate!();
        }
    } else if CUBE_POS_X > CUBE_POS_Y {
        terminate!();
    }

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16 + tx;

    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_offset as usize;
    let lda = lda_u32 as usize;
    let c_off = c_offset as usize;
    let ldc = ldc_u32 as usize;

    let row_start = (CUBE_POS_X as usize) * TILE_M;
    let col_start = (CUBE_POS_Y as usize) * TILE_N;

    let mut as_tile = SharedMemory::<F>::new(TILE_K * TILE_PAD_M);
    let mut bs_tile = SharedMemory::<F>::new(TILE_K * TILE_PAD_N);

    let mut c00 = F::new(0.0);
    let mut c01 = F::new(0.0);
    let mut c02 = F::new(0.0);
    let mut c03 = F::new(0.0);
    let mut c10 = F::new(0.0);
    let mut c11 = F::new(0.0);
    let mut c12 = F::new(0.0);
    let mut c13 = F::new(0.0);
    let mut c20 = F::new(0.0);
    let mut c21 = F::new(0.0);
    let mut c22 = F::new(0.0);
    let mut c23 = F::new(0.0);
    let mut c30 = F::new(0.0);
    let mut c31 = F::new(0.0);
    let mut c32 = F::new(0.0);
    let mut c33 = F::new(0.0);

    let mut k0 = 0usize;
    while k0 < k {
        // Left factor op(A) and right factor op(A)^T:
        // - !trans_a: C += alpha * A * A^T  -> A is n x k (row contiguous), A^T is k x n
        // -  trans_a: C += alpha * A^T * A  -> A is k x n (k contiguous)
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
                    F::new(0.0)
                };
                bs_tile[kk * TILE_PAD_N + idx64] = if g_col < n && g_k < k {
                    a[a_off + g_col + g_k * lda]
                } else {
                    F::new(0.0)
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
                    F::new(0.0)
                };
                bs_tile[kk * TILE_PAD_N + idx64] = if g_col < n && g_k < k {
                    a[a_off + g_k + g_col * lda]
                } else {
                    F::new(0.0)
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

    write_syrk_elem(c, c_off, ldc, r0, g0, n, alpha, beta, c00, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r0, g1, n, alpha, beta, c01, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r0, g2, n, alpha, beta, c02, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r0, g3, n, alpha, beta, c03, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r1, g0, n, alpha, beta, c10, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r1, g1, n, alpha, beta, c11, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r1, g2, n, alpha, beta, c12, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r1, g3, n, alpha, beta, c13, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r2, g0, n, alpha, beta, c20, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r2, g1, n, alpha, beta, c21, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r2, g2, n, alpha, beta, c22, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r2, g3, n, alpha, beta, c23, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r3, g0, n, alpha, beta, c30, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r3, g1, n, alpha, beta, c31, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r3, g2, n, alpha, beta, c32, is_lower, beta_is_zero);
    write_syrk_elem(c, c_off, ldc, r3, g3, n, alpha, beta, c33, is_lower, beta_is_zero);
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trsm_left_block_kernel<F: Float>(
    a: &Array<F>,
    b: &mut Array<F>,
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

    let mut sa = SharedMemory::<F>::new(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);
    let mut sb = SharedMemory::<F>::new(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);

    // Coalesced load of op(A_kk)[row, col] into sa[col * stride + row] and B into sb[c * stride + row].
    if tid < jb {
        let mut c = 0usize;
        while c < jb {
            let val = if comptime!(is_trans) {
                a[a_off + c + tid * lda]
            } else {
                a[a_off + tid + c * lda]
            };
            sa[c * TRSM_SMEM_STRIDE + tid] = val;
            c += 1;
        }
        let mut c = 0usize;
        while c < nc {
            sb[c * TRSM_SMEM_STRIDE + tid] = b[b_off + tid + (col0 + c) * ldb];
            c += 1;
        }
    }
    sync_cube();

    // Thread `tid` solves column `tid` of `sb` independently (zero inner barriers).
    if tid < nc {
        let col_base = tid * TRSM_SMEM_STRIDE;
        if comptime!(op_is_lower) {
            let mut r = 0usize;
            while r < jb {
                let mut sum = sb[col_base + r];
                let mut p = 0usize;
                while p < r {
                    sum -= sa[p * TRSM_SMEM_STRIDE + r] * sb[col_base + p];
                    p += 1;
                }
                if comptime!(!is_unit) {
                    sum /= sa[r * TRSM_SMEM_STRIDE + r];
                }
                sb[col_base + r] = sum;
                r += 1;
            }
        } else {
            let mut step = 0usize;
            while step < jb {
                let r = jb - 1 - step;
                let mut sum = sb[col_base + r];
                let mut p = r + 1;
                while p < jb {
                    sum -= sa[p * TRSM_SMEM_STRIDE + r] * sb[col_base + p];
                    p += 1;
                }
                if comptime!(!is_unit) {
                    sum /= sa[r * TRSM_SMEM_STRIDE + r];
                }
                sb[col_base + r] = sum;
                step += 1;
            }
        }
    }
    sync_cube();

    // Coalesced store of `sb` back to `B`.
    if tid < jb {
        let mut c = 0usize;
        while c < nc {
            b[b_off + tid + (col0 + c) * ldb] = sb[c * TRSM_SMEM_STRIDE + tid];
            c += 1;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn trsm_right_block_kernel<F: Float>(
    a: &Array<F>,
    b: &mut Array<F>,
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

    let mut sa = SharedMemory::<F>::new(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);
    let mut sb = SharedMemory::<F>::new(TRSM_BLOCK_SIZE * TRSM_SMEM_STRIDE);

    // Load op(A_kk)[row, col] into sa[col * stride + row].
    if tid < jb {
        let mut c = 0usize;
        while c < jb {
            let val = if comptime!(is_trans) {
                a[a_off + c + tid * lda]
            } else {
                a[a_off + tid + c * lda]
            };
            sa[c * TRSM_SMEM_STRIDE + tid] = val;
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
                    sum /= sa[c * TRSM_SMEM_STRIDE + c];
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
                    sum /= sa[c * TRSM_SMEM_STRIDE + c];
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
pub(crate) fn gemm_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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

    if blocks32 < 32 && k >= 128 {
        let grid_x = m.div_ceil(TILE16);
        let grid_y = n.div_ceil(TILE16);
        let blocks16 = grid_x * grid_y;
        let max_slices = (k / 64).clamp(2, 32);
        let slices = 128usize.div_ceil(blocks16).clamp(2, max_slices);
        let k_chunk = k.div_ceil(slices).div_ceil(TILE_K) * TILE_K;
        let mn = m * n;
        let partials_len = slices * mn;
        let partials_handle = client.empty(partials_len * core::mem::size_of::<F>());
        let partials = RawBuf::new(&partials_handle, partials_len);
        unsafe {
            gemm_splitk_kernel::launch_unchecked::<F, R>(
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
            splitk_reduce_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(mn.div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                partials.as_arg(),
                c.as_arg(),
                alpha,
                beta,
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
            gemm_tile32_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(grid_x, grid_y, 1),
                CubeDim::new_2d(WG_DIM, WG_DIM),
                a.as_arg(),
                b.as_arg(),
                c.as_arg(),
                alpha,
                beta,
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

    let grid_x = m.div_ceil(TILE_M) as u32;
    let grid_y = n.div_ceil(TILE_N) as u32;
    unsafe {
        gemm_submatrix_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(grid_x, grid_y, 1),
            CubeDim::new_2d(WG_DIM, WG_DIM),
            a.as_arg(),
            b.as_arg(),
            c.as_arg(),
            alpha,
            beta,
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

/// Column-major dense matrix-matrix product:
/// $C \leftarrow \alpha \operatorname{op}(A)\operatorname{op}(B) + \beta C$.
///
/// Follows BLAS `beta == 0` overwrite semantics (does not read `C` when `beta == 0`, so NaNs in
/// uninitialized output buffers are safely overwritten).
#[allow(clippy::too_many_arguments)]
pub fn gemm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: F,
    a: &DenseMatrix<R, F>,
    b: &DenseMatrix<R, F>,
    beta: F,
    c: &mut DenseMatrix<R, F>,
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

/// Internal submatrix symmetric rank-$k$ update (`syrk`):
/// updates only the triangle specified by `uplo` of $C[c_{\text{off}}..]$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn syrk_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
    if n == 0 {
        return;
    }
    let beta_is_zero = beta == F::new(0.0);
    if n <= 512 {
        let tiles = n.div_ceil(TILE32) as u32;
        unsafe {
            syrk_tile32_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(tiles, tiles, 1),
                CubeDim::new_2d(WG_DIM, WG_DIM),
                a.as_arg(),
                c.as_arg(),
                alpha,
                beta,
                n as u32,
                k as u32,
                a_offset as u32,
                lda as u32,
                c_offset as u32,
                ldc as u32,
                uplo == Uplo::Lower,
                trans == Transpose::Trans,
                beta_is_zero,
            );
        }
        return;
    }
    let tiles = n.div_ceil(TILE_M) as u32;
    unsafe {
        syrk_submatrix_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(tiles, tiles, 1),
            CubeDim::new_2d(WG_DIM, WG_DIM),
            a.as_arg(),
            c.as_arg(),
            alpha,
            beta,
            n as u32,
            k as u32,
            a_offset as u32,
            lda as u32,
            c_offset as u32,
            ldc as u32,
            uplo == Uplo::Lower,
            trans == Transpose::Trans,
            beta_is_zero,
        );
    }
}

/// Symmetric rank-$k$ update on a column-major matrix:
/// - `Transpose::NoTrans`: $C \leftarrow \alpha A A^T + \beta C$ (where $A$ is $n \times k$)
/// - `Transpose::Trans`: $C \leftarrow \alpha A^T A + \beta C$ (where $A$ is $k \times n$)
///
/// Only the triangle specified by `uplo` is read and modified; the opposite triangle of `C` is
/// untouched. Follows BLAS `beta == 0` overwrite semantics on the active triangle.
#[allow(clippy::too_many_arguments)]
pub fn syrk<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    trans: Transpose,
    alpha: F,
    a: &DenseMatrix<R, F>,
    beta: F,
    c: &mut DenseMatrix<R, F>,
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
pub(crate) fn trsm_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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

    match side {
        Side::Left => {
            let col_blocks = n.div_ceil(TRSM_BLOCK_SIZE) as u32;
            if op_is_lower {
                let mut k = 0usize;
                while k < m {
                    let jb = TRSM_BLOCK_SIZE.min(m - k);
                    unsafe {
                        trsm_left_block_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(col_blocks, 1, 1),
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
                let num_blocks = m.div_ceil(TRSM_BLOCK_SIZE);
                for blk in (0..num_blocks).rev() {
                    let k = blk * TRSM_BLOCK_SIZE;
                    let jb = TRSM_BLOCK_SIZE.min(m - k);
                    unsafe {
                        trsm_left_block_kernel::launch_unchecked::<F, R>(
                            client,
                            CubeCount::Static(col_blocks, 1, 1),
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
            let row_blocks = m.div_ceil(TRSM_BLOCK_SIZE) as u32;
            if !op_is_lower {
                // op(A) is upper triangular -> forward sweep over columns of B.
                let mut k = 0usize;
                while k < n {
                    let jb = TRSM_BLOCK_SIZE.min(n - k);
                    unsafe {
                        trsm_right_block_kernel::launch_unchecked::<F, R>(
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
                let num_blocks = n.div_ceil(TRSM_BLOCK_SIZE);
                for blk in (0..num_blocks).rev() {
                    let k = blk * TRSM_BLOCK_SIZE;
                    let jb = TRSM_BLOCK_SIZE.min(n - k);
                    unsafe {
                        trsm_right_block_kernel::launch_unchecked::<F, R>(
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

/// Blocked triangular matrix solve (`trsm`), overwriting `b` with the solution `X`:
/// - `Side::Left`: $\operatorname{op}(A)\, X = \alpha B$ (`A` is `m x m`, `B` is `m x n`)
/// - `Side::Right`: $X\, \operatorname{op}(A) = \alpha B$ (`A` is `n x n`, `B` is `m x n`)
///
/// Only the triangle of `A` specified by `uplo` is read.
#[allow(clippy::too_many_arguments)]
pub fn trsm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    side: Side,
    uplo: Uplo,
    trans: Transpose,
    diag: Diag,
    alpha: F,
    a: &DenseMatrix<R, F>,
    b: &mut DenseMatrix<R, F>,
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
