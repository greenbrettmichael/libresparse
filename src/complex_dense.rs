//! Complex dense direct factorizations and linear solvers operating on GPU-resident
//! split-buffer SoA [`ComplexDenseMatrix`] and [`ComplexDeviceVec`] containers:
//!
//! - **Hermitian Positive Definite Cholesky** ([`zpotrf`], [`zpotrs`], [`zpotrs_vec`],
//!   [`ComplexDenseCholesky`]): two-level blocked GPU factorization `A = L Lᴴ` (`Uplo::Lower`) or
//!   `A = Uᴴ U` (`Uplo::Upper`) using shared-memory diagonal panel kernels, `ztrsm`, and `zherk`.
//! - **General Complex LU with Partial Pivoting** ([`zgetrf`], [`zgetrs`], [`zgetrs_vec`],
//!   [`zlu_solve`], [`zlu_solve_mat`], [`ComplexDenseLu`]): two-level blocked GPU factorization
//!   `P A = L U` with BLAS `izamax` (`|Re| + |Im|`) pivoting, multi-CTA communication-avoiding
//!   tournament pivoting (`CALU`) for tall panels, deferred left row swaps, `ztrsm`, and 3M/4M
//!   `zgemm` Schur complements.
//! - **Complex Householder QR & Least Squares** ([`zgeqrf`], [`zunmqr`], [`zormqr`],
//!   [`zqr_solve`], [`zqr_solve_mat`], [`ComplexDenseQr`]): blocked compact-WY complex
//!   Householder QR factorization `A = Q R` (`H_k = I - τ_k v_k v_kᴴ`, `Q = I - Y T Yᴴ`) with
//!   multi-CTA complex TSQR for tall-skinny panels, supporting square and overdetermined (`m ≥ n`)
//!   complex least-squares solves.
//!
//! # References
//!
//! - Anderson, E., Bai, Z., Bischof, C., Blackford, S., Demmel, J., Dongarra, J., Du Croz, J.,
//!   Greenbaum, A., Hammarling, S., McKenney, A., & Sorensen, D. (1999). *LAPACK Users' Guide*
//!   (3rd ed.). SIAM. (`ZPOTRF`, `ZPOTRS`, `ZGETRF`, `ZGETRS`, `ZGEQRF`, `ZUNMQR`).
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.
//! - Schreiber, R., & Van Loan, C. (1989). *A Storage-Efficient WY Representation for Products
//!   of Householder Transformations*. SIAM J. Sci. Stat. Comput. 10(1), 53–57.
//! - Grigori, L., Demmel, J. W., & Xiang, H. (2011). *CALU: A Communication Optimal LU
//!   Factorization Algorithm*. SIAM J. Matrix Anal. Appl. 32(4), 1317–1350.
//! - Demmel, J., Grigori, L., Hoemmen, M., & Langou, J. (2012). *Communication-Optimal Parallel
//!   and Sequential QR and LU Factorizations*. SIAM J. Sci. Comput. 34(1), A206–A239.

use cubecl::prelude::*;

use crate::blas1::plane_reduce_params;
use crate::complex::{
    Complex, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, cdiv_im, cdiv_re, zgemm_submatrix,
    zherk_submatrix, ztrsm_submatrix,
};
use crate::dense::RawBuf;
use crate::descriptors::{Diag, Side, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// 1. Hermitian Positive Definite Cholesky: zpotrf / zpotrs / ComplexDenseCholesky
// ============================================================================

const ZPOTRF_SMEM_NB: usize = 32;

/// Single-CTA GPU SMEM-resident Hermitian Cholesky factorization of a `kb × kb`
/// (`kb <= smem_nb`, `smem_nb <= 32`) diagonal block in-place (`Lower`: `A = L Lᴴ`,
/// `Upper`: `A = Uᴴ U`).
///
/// Uses padded `smem_stride = smem_nb + 1` shared memory to eliminate 32-way bank conflicts and
/// assigns 1 warp of 32 lanes per trailing column for coalesced zero-division Hermitian rank-1
/// updates. Writes the 1-based failing global pivot index into `info[0]` if non-HPD.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn zpotf2_panel_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    info: &mut [u32],
    a_off_u32: u32,
    lda_u32: u32,
    kb_u32: u32,
    j0_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] smem_nb: usize,
    #[comptime] use_plane: bool,
) {
    let kb = kb_u32 as usize;
    let lda = lda_u32 as usize;
    let a_off = a_off_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let warp = tid >> 5usize; // 0..8
    let lane = tid & 31usize; // 0..32
    let smem_stride = comptime!(smem_nb + 1usize);
    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut sr = Shared::<[F]>::new_slice(comptime!(smem_nb * (smem_nb + 1usize)));
    let mut si = Shared::<[F]>::new_slice(comptime!(smem_nb * (smem_nb + 1usize)));
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    if tid == 0 {
        s_fail[0] = 0u32;
    }
    if comptime!(is_lower) {
        if comptime!(use_plane && smem_nb == 32usize) {
            if lane < kb {
                let mut c = warp;
                while c < kb {
                    if lane >= c {
                        let gidx = a_off + lane + c * lda;
                        sr[lane + c * smem_stride] = a_re[gidx];
                        si[lane + c * smem_stride] = a_im[gidx];
                    }
                    c += 8usize;
                }
            }
            sync_cube();
            if warp == 0 {
                let diag0 = sr[0usize];
                if diag0 > zero {
                    let l00 = F::sqrt(diag0);
                    let inv0 = one / l00;
                    if lane == 0 {
                        sr[0usize] = l00;
                        si[0usize] = zero;
                    } else if lane < kb {
                        sr[lane] = sr[lane] * inv0;
                        si[lane] = si[lane] * inv0;
                    }
                } else if lane == 0 {
                    s_fail[0] = j0_u32 + 1u32;
                }
            }
            sync_cube();
            let mut k = 0usize;
            while k < kb {
                if s_fail[0] != 0u32 {
                    break;
                }
                let lrr = if lane < kb {
                    sr[lane + k * smem_stride]
                } else {
                    zero
                };
                let lri = if lane < kb {
                    si[lane + k * smem_stride]
                } else {
                    zero
                };
                let mut next_r = zero;
                let mut next_i = zero;
                let mut cc = k + 1usize + warp;
                while cc < kb {
                    let lcr = sr[cc + k * smem_stride];
                    let lci = si[cc + k * smem_stride];
                    if lane >= cc && lane < kb {
                        let nr = sr[lane + cc * smem_stride] - (lrr * lcr + lri * lci);
                        let ni = if lane == cc {
                            zero
                        } else {
                            si[lane + cc * smem_stride] - (lri * lcr - lrr * lci)
                        };
                        sr[lane + cc * smem_stride] = nr;
                        si[lane + cc * smem_stride] = ni;
                        if cc == k + 1usize {
                            next_r = nr;
                            next_i = ni;
                        }
                    }
                    cc += 8usize;
                }
                if warp == 0 && k + 1usize < kb {
                    let nk = k + 1usize;
                    let diag = plane_shuffle(next_r, nk as u32);
                    if diag > zero {
                        let lkk = F::sqrt(diag);
                        let d_inv = one / lkk;
                        if lane == nk {
                            sr[nk + nk * smem_stride] = lkk;
                            si[nk + nk * smem_stride] = zero;
                        } else if lane > nk && lane < kb {
                            sr[lane + nk * smem_stride] = next_r * d_inv;
                            si[lane + nk * smem_stride] = next_i * d_inv;
                        }
                    } else if lane == 0 {
                        s_fail[0] = j0_u32 + (nk as u32) + 1u32;
                    }
                }
                sync_cube();
                k += 1usize;
            }
        } else {
            let total = kb * kb;
            let mut idx = tid;
            while idx < total {
                let r = idx % kb;
                let c = idx / kb;
                if r >= c {
                    let gidx = a_off + r + c * lda;
                    sr[r + c * smem_stride] = a_re[gidx];
                    si[r + c * smem_stride] = a_im[gidx];
                }
                idx += stride;
            }
            sync_cube();
            let mut k = 0usize;
            while k < kb {
                if tid == 0 && s_fail[0] == 0u32 {
                    let diag = sr[k + k * smem_stride];
                    if diag > zero {
                        sr[k + k * smem_stride] = F::sqrt(diag);
                        si[k + k * smem_stride] = zero;
                    } else {
                        s_fail[0] = j0_u32 + (k as u32) + 1u32;
                    }
                }
                sync_cube();
                if s_fail[0] == 0u32 {
                    let d_inv = one / sr[k + k * smem_stride];
                    let r_scale = k + 1usize + tid;
                    if r_scale < kb {
                        sr[r_scale + k * smem_stride] = sr[r_scale + k * smem_stride] * d_inv;
                        si[r_scale + k * smem_stride] = si[r_scale + k * smem_stride] * d_inv;
                    }
                    sync_cube();
                    let mut cc = k + 1usize + warp;
                    while cc < kb {
                        let lcr = sr[cc + k * smem_stride];
                        let lci = si[cc + k * smem_stride];
                        let mut rr = cc + lane;
                        while rr < kb {
                            let lrr = sr[rr + k * smem_stride];
                            let lri = si[rr + k * smem_stride];
                            sr[rr + cc * smem_stride] =
                                sr[rr + cc * smem_stride] - (lrr * lcr + lri * lci);
                            if rr == cc {
                                si[rr + cc * smem_stride] = zero;
                            } else {
                                si[rr + cc * smem_stride] =
                                    si[rr + cc * smem_stride] - (lri * lcr - lrr * lci);
                            }
                            rr += 32usize;
                        }
                        cc += 8usize;
                    }
                }
                sync_cube();
                k += 1usize;
            }
        }
    } else {
        // Upper: A = U^H U
        let total = kb * kb;
        let mut idx = tid;
        while idx < total {
            let r = idx % kb;
            let c = idx / kb;
            if r <= c {
                let gidx = a_off + r + c * lda;
                sr[r + c * smem_stride] = a_re[gidx];
                si[r + c * smem_stride] = a_im[gidx];
            }
            idx += stride;
        }
        sync_cube();
        let mut k = 0usize;
        while k < kb {
            if tid == 0 && s_fail[0] == 0u32 {
                let diag = sr[k + k * smem_stride];
                if diag > zero {
                    sr[k + k * smem_stride] = F::sqrt(diag);
                    si[k + k * smem_stride] = zero;
                } else {
                    s_fail[0] = j0_u32 + (k as u32) + 1u32;
                }
            }
            sync_cube();
            if s_fail[0] == 0u32 {
                let d_inv = one / sr[k + k * smem_stride];
                let c_scale = k + 1usize + tid;
                if c_scale < kb {
                    sr[k + c_scale * smem_stride] = sr[k + c_scale * smem_stride] * d_inv;
                    si[k + c_scale * smem_stride] = si[k + c_scale * smem_stride] * d_inv;
                }
                sync_cube();
                // Warp-per-column upper trailing update: A[r, c] -= conj(U[k, r]) * U[k, c].
                let mut cc = k + 1usize + warp;
                while cc < kb {
                    let ucr = sr[k + cc * smem_stride];
                    let uci = si[k + cc * smem_stride];
                    let mut rr = k + 1usize + lane;
                    while rr <= cc {
                        let urr = sr[k + rr * smem_stride];
                        let uri = si[k + rr * smem_stride];
                        sr[rr + cc * smem_stride] =
                            sr[rr + cc * smem_stride] - (urr * ucr + uri * uci);
                        if rr == cc {
                            si[rr + cc * smem_stride] = zero;
                        } else {
                            si[rr + cc * smem_stride] =
                                si[rr + cc * smem_stride] - (urr * uci - uri * ucr);
                        }
                        rr += 32usize;
                    }
                    cc += 8usize;
                }
            }
            sync_cube();
            k += 1usize;
        }
    }

    if tid == 0 && s_fail[0] != 0u32 && info[0] == 0u32 {
        info[0] = s_fail[0];
    }

    // Write active triangle back to global memory.
    if comptime!(is_lower && use_plane && smem_nb == 32usize) {
        if lane < kb {
            let mut c = warp;
            while c < kb {
                if lane >= c {
                    let gidx = a_off + lane + c * lda;
                    a_re[gidx] = sr[lane + c * smem_stride];
                    a_im[gidx] = si[lane + c * smem_stride];
                }
                c += 8usize;
            }
        }
    } else {
        let total = kb * kb;
        let mut w = tid;
        while w < total {
            let r = w % kb;
            let c = w / kb;
            let active = if comptime!(is_lower) { r >= c } else { r <= c };
            if active {
                let gidx = a_off + r + c * lda;
                a_re[gidx] = sr[r + c * smem_stride];
                a_im[gidx] = si[r + c * smem_stride];
            }
            w += stride;
        }
    }
}

/// Single-CTA blocked lower-triangular Hermitian Cholesky factorization (`A = L Lᴴ`) in-place
/// for `n <= 128` (`CubeDim(32, 8)`, SMEM `33.8 KB` f64 / `16.9 KB` f32, 3 storage buffers).
///
/// Combines 1-barrier/col warp-pipelined `32×32` diagonal Cholesky, zero-barrier warp-shuffle
/// right TRSM (`4` rows/warp), and register-blocked `2×2` SMEM trailing HERK into a single launch.
/// Shared by dense `zpotrf_submatrix_device_status` and batched `ComplexSparseCholesky`.
#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
pub(crate) fn zpotrf_cta_lower_impl<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    info: &mut [u32],
    a_off: usize,
    lda: usize,
    n: usize,
    global_col_base: usize,
    #[comptime] use_plane: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let tx = tid & 15usize;
    let ty = tid >> 4usize;

    let mut s1_re = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut s1_im = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut s2_re = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut s2_im = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    if tid == 0 {
        s_fail[0] = 0u32;
    }
    sync_cube();

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut j0 = 0usize;
    while j0 < n {
        let mut jb = n - j0;
        if jb > 32usize {
            jb = 32usize;
        }

        // 1. Load lower triangle of jb x jb diagonal block into s1[c * 33 + r].
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane >= c {
                    let g = a_off + (j0 + lane) + (j0 + c) * lda;
                    s1_re[c * 33usize + lane] = a_re[g];
                    s1_im[c * 33usize + lane] = a_im[g];
                }
                c += 8usize;
            }
        }
        sync_cube();

        // 2. Factor jb x jb lower Cholesky in s1, storing 1/L[k,k] in s1_re[k * 33 + 32].
        if comptime!(use_plane) {
            if warp == 0 {
                let diag0 = s1_re[0usize];
                if diag0 > zero {
                    let l00 = F::sqrt(diag0);
                    let inv0 = one / l00;
                    if lane == 0 {
                        s1_re[0usize] = l00;
                        s1_im[0usize] = zero;
                        s1_re[32usize] = inv0;
                    } else if lane < jb {
                        s1_re[lane] = s1_re[lane] * inv0;
                        s1_im[lane] = s1_im[lane] * inv0;
                    }
                } else if lane == 0 {
                    s_fail[0] = (global_col_base + j0 + 1usize) as u32;
                }
            }
            sync_cube();

            let mut k = 0usize;
            while k < jb {
                if s_fail[0] != 0u32 {
                    break;
                }
                let lrr = if lane < jb {
                    s1_re[k * 33usize + lane]
                } else {
                    zero
                };
                let lri = if lane < jb {
                    s1_im[k * 33usize + lane]
                } else {
                    zero
                };
                let mut next_r = zero;
                let mut next_i = zero;
                let mut c = k + 1usize + warp;
                while c < jb {
                    let lcr = s1_re[k * 33usize + c];
                    let lci = s1_im[k * 33usize + c];
                    if lane >= c && lane < jb {
                        let nr = s1_re[c * 33usize + lane] - (lrr * lcr + lri * lci);
                        let ni = if lane == c {
                            zero
                        } else {
                            s1_im[c * 33usize + lane] - (lri * lcr - lrr * lci)
                        };
                        s1_re[c * 33usize + lane] = nr;
                        s1_im[c * 33usize + lane] = ni;
                        if c == k + 1usize {
                            next_r = nr;
                            next_i = ni;
                        }
                    }
                    c += 8usize;
                }
                if warp == 0 && k + 1usize < jb {
                    let nk = k + 1usize;
                    let diag = plane_shuffle(next_r, nk as u32);
                    if diag > zero {
                        let lkk = F::sqrt(diag);
                        let d_inv = one / lkk;
                        if lane == nk {
                            s1_re[nk * 33usize + nk] = lkk;
                            s1_im[nk * 33usize + nk] = zero;
                            s1_re[nk * 33usize + 32usize] = d_inv;
                        } else if lane > nk && lane < jb {
                            s1_re[nk * 33usize + lane] = next_r * d_inv;
                            s1_im[nk * 33usize + lane] = next_i * d_inv;
                        }
                    } else if lane == 0 {
                        s_fail[0] = (global_col_base + j0 + nk + 1usize) as u32;
                    }
                }
                sync_cube();
                k += 1usize;
            }
        } else {
            let mut k = 0usize;
            while k < jb {
                if tid == 0 && s_fail[0] == 0u32 {
                    let diag = s1_re[k * 33usize + k];
                    if diag > zero {
                        let lkk = F::sqrt(diag);
                        s1_re[k * 33usize + k] = lkk;
                        s1_im[k * 33usize + k] = zero;
                        s1_re[k * 33usize + 32usize] = one / lkk;
                    } else {
                        s_fail[0] = (global_col_base + j0 + k + 1usize) as u32;
                    }
                }
                sync_cube();
                if s_fail[0] != 0u32 {
                    break;
                }
                let d_inv = s1_re[k * 33usize + 32usize];
                if tid > k && tid < jb {
                    s1_re[k * 33usize + tid] = s1_re[k * 33usize + tid] * d_inv;
                    s1_im[k * 33usize + tid] = s1_im[k * 33usize + tid] * d_inv;
                }
                sync_cube();
                let mut c = k + 1usize + warp;
                while c < jb {
                    let lcr = s1_re[k * 33usize + c];
                    let lci = s1_im[k * 33usize + c];
                    if lane >= c && lane < jb {
                        let lrr = s1_re[k * 33usize + lane];
                        let lri = s1_im[k * 33usize + lane];
                        s1_re[c * 33usize + lane] =
                            s1_re[c * 33usize + lane] - (lrr * lcr + lri * lci);
                        if lane == c {
                            s1_im[c * 33usize + lane] = zero;
                        } else {
                            s1_im[c * 33usize + lane] =
                                s1_im[c * 33usize + lane] - (lri * lcr - lrr * lci);
                        }
                    }
                    c += 8usize;
                }
                sync_cube();
                k += 1usize;
            }
        }

        if s_fail[0] != 0u32 {
            break;
        }

        // Write factored L11 back to global memory while keeping L11 hot in s1.
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane >= c {
                    let g = a_off + (j0 + lane) + (j0 + c) * lda;
                    a_re[g] = s1_re[c * 33usize + lane];
                    a_im[g] = s1_im[c * 33usize + lane];
                }
                c += 8usize;
            }
        }

        let rem = n - (j0 + jb);
        if rem > 0 {
            // 3. Solve L21 = A21 * L11^{-H} in 32-row chunks while L11 stays in s1.
            let mut r0 = j0 + jb;
            while r0 < n {
                let mut nr = n - r0;
                if nr > 32usize {
                    nr = 32usize;
                }
                if lane < nr {
                    let mut c = warp;
                    while c < jb {
                        let g = a_off + (r0 + lane) + (j0 + c) * lda;
                        s2_re[lane * 33usize + c] = a_re[g];
                        s2_im[lane * 33usize + c] = a_im[g];
                        c += 8usize;
                    }
                }
                sync_cube();

                if comptime!(use_plane) {
                    let rw0 = warp;
                    let rw1 = warp + 8usize;
                    let rw2 = warp + 16usize;
                    let rw3 = warp + 24usize;
                    let inv_d = if lane < jb {
                        s1_re[lane * 33usize + 32usize]
                    } else {
                        one
                    };

                    let mut x0r = if rw0 < nr && lane < jb {
                        s2_re[rw0 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x0i = if rw0 < nr && lane < jb {
                        s2_im[rw0 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x1r = if rw1 < nr && lane < jb {
                        s2_re[rw1 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x1i = if rw1 < nr && lane < jb {
                        s2_im[rw1 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x2r = if rw2 < nr && lane < jb {
                        s2_re[rw2 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x2i = if rw2 < nr && lane < jb {
                        s2_im[rw2 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x3r = if rw3 < nr && lane < jb {
                        s2_re[rw3 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x3i = if rw3 < nr && lane < jb {
                        s2_im[rw3 * 33usize + lane]
                    } else {
                        zero
                    };

                    let mut k = 0usize;
                    while k < jb {
                        if lane == k {
                            x0r *= inv_d;
                            x0i *= inv_d;
                            x1r *= inv_d;
                            x1i *= inv_d;
                            x2r *= inv_d;
                            x2i *= inv_d;
                            x3r *= inv_d;
                            x3i *= inv_d;
                        }
                        let p0r = plane_shuffle(x0r, k as u32);
                        let p0i = plane_shuffle(x0i, k as u32);
                        let p1r = plane_shuffle(x1r, k as u32);
                        let p1i = plane_shuffle(x1i, k as u32);
                        let p2r = plane_shuffle(x2r, k as u32);
                        let p2i = plane_shuffle(x2i, k as u32);
                        let p3r = plane_shuffle(x3r, k as u32);
                        let p3i = plane_shuffle(x3i, k as u32);
                        if lane > k && lane < jb {
                            let lr = s1_re[k * 33usize + lane];
                            let li = s1_im[k * 33usize + lane];
                            x0r -= p0r * lr + p0i * li;
                            x0i -= p0i * lr - p0r * li;
                            x1r -= p1r * lr + p1i * li;
                            x1i -= p1i * lr - p1r * li;
                            x2r -= p2r * lr + p2i * li;
                            x2i -= p2i * lr - p2r * li;
                            x3r -= p3r * lr + p3i * li;
                            x3i -= p3i * lr - p3r * li;
                        }
                        k += 1usize;
                    }
                    if lane < jb {
                        if rw0 < nr {
                            s2_re[rw0 * 33usize + lane] = x0r;
                            s2_im[rw0 * 33usize + lane] = x0i;
                        }
                        if rw1 < nr {
                            s2_re[rw1 * 33usize + lane] = x1r;
                            s2_im[rw1 * 33usize + lane] = x1i;
                        }
                        if rw2 < nr {
                            s2_re[rw2 * 33usize + lane] = x2r;
                            s2_im[rw2 * 33usize + lane] = x2i;
                        }
                        if rw3 < nr {
                            s2_re[rw3 * 33usize + lane] = x3r;
                            s2_im[rw3 * 33usize + lane] = x3i;
                        }
                    }
                    sync_cube();
                } else {
                    let mut k = 0usize;
                    while k < jb {
                        let inv_d = s1_re[k * 33usize + 32usize];
                        if tid < nr {
                            s2_re[tid * 33usize + k] = s2_re[tid * 33usize + k] * inv_d;
                            s2_im[tid * 33usize + k] = s2_im[tid * 33usize + k] * inv_d;
                        }
                        sync_cube();
                        if lane > k && lane < jb {
                            let lr = s1_re[k * 33usize + lane];
                            let li = s1_im[k * 33usize + lane];
                            let mut r = warp;
                            while r < nr {
                                let pr = s2_re[r * 33usize + k];
                                let pi = s2_im[r * 33usize + k];
                                s2_re[r * 33usize + lane] =
                                    s2_re[r * 33usize + lane] - (pr * lr + pi * li);
                                s2_im[r * 33usize + lane] =
                                    s2_im[r * 33usize + lane] - (pi * lr - pr * li);
                                r += 8usize;
                            }
                        }
                        sync_cube();
                        k += 1usize;
                    }
                }

                if lane < nr {
                    let mut c = warp;
                    while c < jb {
                        let g = a_off + (r0 + lane) + (j0 + c) * lda;
                        a_re[g] = s2_re[lane * 33usize + c];
                        a_im[g] = s2_im[lane * 33usize + c];
                        c += 8usize;
                    }
                }
                sync_cube();
                r0 += 32usize;
            }

            // 4. Trailing lower HERK: A22 -= L21 * L21^H in 32x32 tiles using s1 & s2.
            let n_rem_blks = (rem + 31usize) / 32usize;
            let mut bc = 0usize;
            while bc < n_rem_blks {
                let c_start = j0 + jb + bc * 32usize;
                let mut nc = n - c_start;
                if nc > 32usize {
                    nc = 32usize;
                }
                // Load L21[c_start..c_start+nc, 0..jb] into s2[p * 33 + c_loc].
                let mut p = warp;
                while p < jb {
                    if lane < nc {
                        let g = a_off + (c_start + lane) + (j0 + p) * lda;
                        s2_re[p * 33usize + lane] = a_re[g];
                        s2_im[p * 33usize + lane] = a_im[g];
                    } else {
                        s2_re[p * 33usize + lane] = zero;
                        s2_im[p * 33usize + lane] = zero;
                    }
                    p += 8usize;
                }
                sync_cube();

                let mut br = bc;
                while br < n_rem_blks {
                    let r_start = j0 + jb + br * 32usize;
                    let mut nr = n - r_start;
                    if nr > 32usize {
                        nr = 32usize;
                    }
                    if br > bc {
                        let mut pr = warp;
                        while pr < jb {
                            if lane < nr {
                                let g = a_off + (r_start + lane) + (j0 + pr) * lda;
                                s1_re[pr * 33usize + lane] = a_re[g];
                                s1_im[pr * 33usize + lane] = a_im[g];
                            } else {
                                s1_re[pr * 33usize + lane] = zero;
                                s1_im[pr * 33usize + lane] = zero;
                            }
                            pr += 8usize;
                        }
                        sync_cube();
                    }

                    let mut r00 = zero;
                    let mut i00 = zero;
                    let mut r10 = zero;
                    let mut i10 = zero;
                    let mut r01 = zero;
                    let mut i01 = zero;
                    let mut r11 = zero;
                    let mut i11 = zero;

                    let mut pp = 0usize;
                    while pp < jb {
                        let po = pp * 33usize;
                        let b0r = s2_re[po + ty];
                        let b0i = s2_im[po + ty];
                        let b1r = s2_re[po + ty + 16usize];
                        let b1i = s2_im[po + ty + 16usize];
                        let a0r = if br == bc {
                            s2_re[po + tx]
                        } else {
                            s1_re[po + tx]
                        };
                        let a0i = if br == bc {
                            s2_im[po + tx]
                        } else {
                            s1_im[po + tx]
                        };
                        let a1r = if br == bc {
                            s2_re[po + tx + 16usize]
                        } else {
                            s1_re[po + tx + 16usize]
                        };
                        let a1i = if br == bc {
                            s2_im[po + tx + 16usize]
                        } else {
                            s1_im[po + tx + 16usize]
                        };

                        // a * conj(b) = (ar*br + ai*bi) + i*(ai*br - ar*bi)
                        r00 += a0r * b0r + a0i * b0i;
                        i00 += a0i * b0r - a0r * b0i;
                        r10 += a1r * b0r + a1i * b0i;
                        i10 += a1i * b0r - a1r * b0i;
                        r01 += a0r * b1r + a0i * b1i;
                        i01 += a0i * b1r - a0r * b1i;
                        r11 += a1r * b1r + a1i * b1i;
                        i11 += a1i * b1r - a1r * b1i;
                        pp += 1usize;
                    }

                    let gr0 = r_start + tx;
                    let gr1 = gr0 + 16usize;
                    let gc0 = c_start + ty;
                    let gc1 = gc0 + 16usize;
                    if ty < nc {
                        if tx < nr && gr0 >= gc0 {
                            let d = a_off + gr0 + gc0 * lda;
                            a_re[d] = a_re[d] - r00;
                            a_im[d] = if gr0 == gc0 { zero } else { a_im[d] - i00 };
                        }
                        if tx + 16usize < nr && gr1 >= gc0 {
                            let d = a_off + gr1 + gc0 * lda;
                            a_re[d] = a_re[d] - r10;
                            a_im[d] = if gr1 == gc0 { zero } else { a_im[d] - i10 };
                        }
                    }
                    if ty + 16usize < nc {
                        if tx < nr && gr0 >= gc1 {
                            let d = a_off + gr0 + gc1 * lda;
                            a_re[d] = a_re[d] - r01;
                            a_im[d] = if gr0 == gc1 { zero } else { a_im[d] - i01 };
                        }
                        if tx + 16usize < nr && gr1 >= gc1 {
                            let d = a_off + gr1 + gc1 * lda;
                            a_re[d] = a_re[d] - r11;
                            a_im[d] = if gr1 == gc1 { zero } else { a_im[d] - i11 };
                        }
                    }
                    sync_cube();
                    br += 1usize;
                }
                bc += 1usize;
            }
        }
        j0 += jb;
    }

    if tid == 0 && s_fail[0] != 0u32 && info[0] == 0u32 {
        info[0] = s_fail[0];
    }
}

/// Single-CTA blocked upper-triangular Hermitian Cholesky factorization (`A = Uᴴ U`) in-place
/// for `n <= 128` (`CubeDim(32, 8)`, SMEM `33.8 KB` f64 / `16.9 KB` f32, 3 storage buffers).
#[cube]
#[allow(
    clippy::too_many_arguments,
    clippy::collapsible_if,
    clippy::manual_div_ceil
)]
fn zpotrf_cta_upper_impl<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    info: &mut [u32],
    a_off: usize,
    lda: usize,
    n: usize,
    global_col_base: usize,
    #[comptime] use_plane: bool,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let tx = tid & 15usize;
    let ty = tid >> 4usize;

    let mut s1_re = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut s1_im = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut s2_re = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut s2_im = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    if tid == 0 {
        s_fail[0] = 0u32;
    }
    sync_cube();

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut j0 = 0usize;
    while j0 < n {
        let mut jb = n - j0;
        if jb > 32usize {
            jb = 32usize;
        }

        // 1. Load upper triangle of jb x jb diagonal block into s1[r * 33 + c] (row-major).
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane <= c {
                    let g = a_off + (j0 + lane) + (j0 + c) * lda;
                    s1_re[lane * 33usize + c] = a_re[g];
                    s1_im[lane * 33usize + c] = a_im[g];
                }
                c += 8usize;
            }
        }
        sync_cube();

        // 2. Factor jb x jb upper Cholesky in s1, storing 1/U[k,k] in s1_re[k * 33 + 32].
        if comptime!(use_plane) {
            if warp == 0 {
                let diag0 = s1_re[0usize];
                if diag0 > zero {
                    let u00 = F::sqrt(diag0);
                    let inv0 = one / u00;
                    if lane == 0 {
                        s1_re[0usize] = u00;
                        s1_im[0usize] = zero;
                        s1_re[32usize] = inv0;
                    } else if lane < jb {
                        s1_re[lane] = s1_re[lane] * inv0;
                        s1_im[lane] = s1_im[lane] * inv0;
                    }
                } else if lane == 0 {
                    s_fail[0] = (global_col_base + j0 + 1usize) as u32;
                }
            }
            sync_cube();

            let mut k = 0usize;
            while k < jb {
                if s_fail[0] != 0u32 {
                    break;
                }
                let ucr = if lane < jb {
                    s1_re[k * 33usize + lane]
                } else {
                    zero
                };
                let uci = if lane < jb {
                    s1_im[k * 33usize + lane]
                } else {
                    zero
                };
                let mut next_r = zero;
                let mut next_i = zero;
                let mut r = k + 1usize + warp;
                while r < jb {
                    let urr = s1_re[k * 33usize + r];
                    let uri = s1_im[k * 33usize + r];
                    if lane >= r && lane < jb {
                        // A[r, c] -= conj(U[k, r]) * U[k, c]
                        let nr = s1_re[r * 33usize + lane] - (urr * ucr + uri * uci);
                        let ni = if lane == r {
                            zero
                        } else {
                            s1_im[r * 33usize + lane] - (urr * uci - uri * ucr)
                        };
                        s1_re[r * 33usize + lane] = nr;
                        s1_im[r * 33usize + lane] = ni;
                        if r == k + 1usize {
                            next_r = nr;
                            next_i = ni;
                        }
                    }
                    r += 8usize;
                }
                if warp == 0 && k + 1usize < jb {
                    let nk = k + 1usize;
                    let diag = plane_shuffle(next_r, nk as u32);
                    if diag > zero {
                        let ukk = F::sqrt(diag);
                        let d_inv = one / ukk;
                        if lane == nk {
                            s1_re[nk * 33usize + nk] = ukk;
                            s1_im[nk * 33usize + nk] = zero;
                            s1_re[nk * 33usize + 32usize] = d_inv;
                        } else if lane > nk && lane < jb {
                            s1_re[nk * 33usize + lane] = next_r * d_inv;
                            s1_im[nk * 33usize + lane] = next_i * d_inv;
                        }
                    } else if lane == 0 {
                        s_fail[0] = (global_col_base + j0 + nk + 1usize) as u32;
                    }
                }
                sync_cube();
                k += 1usize;
            }
        } else {
            let mut k = 0usize;
            while k < jb {
                if tid == 0 && s_fail[0] == 0u32 {
                    let diag = s1_re[k * 33usize + k];
                    if diag > zero {
                        let ukk = F::sqrt(diag);
                        s1_re[k * 33usize + k] = ukk;
                        s1_im[k * 33usize + k] = zero;
                        s1_re[k * 33usize + 32usize] = one / ukk;
                    } else {
                        s_fail[0] = (global_col_base + j0 + k + 1usize) as u32;
                    }
                }
                sync_cube();
                if s_fail[0] != 0u32 {
                    break;
                }
                let d_inv = s1_re[k * 33usize + 32usize];
                if tid > k && tid < jb {
                    s1_re[k * 33usize + tid] = s1_re[k * 33usize + tid] * d_inv;
                    s1_im[k * 33usize + tid] = s1_im[k * 33usize + tid] * d_inv;
                }
                sync_cube();
                let mut r = k + 1usize + warp;
                while r < jb {
                    let urr = s1_re[k * 33usize + r];
                    let uri = s1_im[k * 33usize + r];
                    if lane >= r && lane < jb {
                        let ucr = s1_re[k * 33usize + lane];
                        let uci = s1_im[k * 33usize + lane];
                        s1_re[r * 33usize + lane] =
                            s1_re[r * 33usize + lane] - (urr * ucr + uri * uci);
                        if lane == r {
                            s1_im[r * 33usize + lane] = zero;
                        } else {
                            s1_im[r * 33usize + lane] =
                                s1_im[r * 33usize + lane] - (urr * uci - uri * ucr);
                        }
                    }
                    r += 8usize;
                }
                sync_cube();
                k += 1usize;
            }
        }

        if s_fail[0] != 0u32 {
            break;
        }

        // Write factored U11 back to global memory while keeping U11 hot in s1.
        if lane < jb {
            let mut c = warp;
            while c < jb {
                if lane <= c {
                    let g = a_off + (j0 + lane) + (j0 + c) * lda;
                    a_re[g] = s1_re[lane * 33usize + c];
                    a_im[g] = s1_im[lane * 33usize + c];
                }
                c += 8usize;
            }
        }

        let rem = n - (j0 + jb);
        if rem > 0 {
            // 3. Solve U12 = U11^{-H} * A12 in 32-col chunks while U11 stays in s1.
            let mut c0 = j0 + jb;
            while c0 < n {
                let mut nc = n - c0;
                if nc > 32usize {
                    nc = 32usize;
                }
                if lane < jb {
                    let mut cl = warp;
                    while cl < nc {
                        let g = a_off + (j0 + lane) + (c0 + cl) * lda;
                        s2_re[cl * 33usize + lane] = a_re[g];
                        s2_im[cl * 33usize + lane] = a_im[g];
                        cl += 8usize;
                    }
                }
                sync_cube();

                if comptime!(use_plane) {
                    let cw0 = warp;
                    let cw1 = warp + 8usize;
                    let cw2 = warp + 16usize;
                    let cw3 = warp + 24usize;
                    let inv_d = if lane < jb {
                        s1_re[lane * 33usize + 32usize]
                    } else {
                        one
                    };

                    let mut x0r = if cw0 < nc && lane < jb {
                        s2_re[cw0 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x0i = if cw0 < nc && lane < jb {
                        s2_im[cw0 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x1r = if cw1 < nc && lane < jb {
                        s2_re[cw1 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x1i = if cw1 < nc && lane < jb {
                        s2_im[cw1 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x2r = if cw2 < nc && lane < jb {
                        s2_re[cw2 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x2i = if cw2 < nc && lane < jb {
                        s2_im[cw2 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x3r = if cw3 < nc && lane < jb {
                        s2_re[cw3 * 33usize + lane]
                    } else {
                        zero
                    };
                    let mut x3i = if cw3 < nc && lane < jb {
                        s2_im[cw3 * 33usize + lane]
                    } else {
                        zero
                    };

                    let mut k = 0usize;
                    while k < jb {
                        if lane == k {
                            x0r *= inv_d;
                            x0i *= inv_d;
                            x1r *= inv_d;
                            x1i *= inv_d;
                            x2r *= inv_d;
                            x2i *= inv_d;
                            x3r *= inv_d;
                            x3i *= inv_d;
                        }
                        let p0r = plane_shuffle(x0r, k as u32);
                        let p0i = plane_shuffle(x0i, k as u32);
                        let p1r = plane_shuffle(x1r, k as u32);
                        let p1i = plane_shuffle(x1i, k as u32);
                        let p2r = plane_shuffle(x2r, k as u32);
                        let p2i = plane_shuffle(x2i, k as u32);
                        let p3r = plane_shuffle(x3r, k as u32);
                        let p3i = plane_shuffle(x3i, k as u32);
                        if lane > k && lane < jb {
                            let ur = s1_re[k * 33usize + lane];
                            let ui = s1_im[k * 33usize + lane];
                            // conj(U[k, lane]) * p = (ur*pr + ui*pi) + i*(ur*pi - ui*pr)
                            x0r -= ur * p0r + ui * p0i;
                            x0i -= ur * p0i - ui * p0r;
                            x1r -= ur * p1r + ui * p1i;
                            x1i -= ur * p1i - ui * p1r;
                            x2r -= ur * p2r + ui * p2i;
                            x2i -= ur * p2i - ui * p2r;
                            x3r -= ur * p3r + ui * p3i;
                            x3i -= ur * p3i - ui * p3r;
                        }
                        k += 1usize;
                    }
                    if lane < jb {
                        if cw0 < nc {
                            s2_re[cw0 * 33usize + lane] = x0r;
                            s2_im[cw0 * 33usize + lane] = x0i;
                        }
                        if cw1 < nc {
                            s2_re[cw1 * 33usize + lane] = x1r;
                            s2_im[cw1 * 33usize + lane] = x1i;
                        }
                        if cw2 < nc {
                            s2_re[cw2 * 33usize + lane] = x2r;
                            s2_im[cw2 * 33usize + lane] = x2i;
                        }
                        if cw3 < nc {
                            s2_re[cw3 * 33usize + lane] = x3r;
                            s2_im[cw3 * 33usize + lane] = x3i;
                        }
                    }
                    sync_cube();
                } else {
                    let mut k = 0usize;
                    while k < jb {
                        let inv_d = s1_re[k * 33usize + 32usize];
                        if tid < nc {
                            s2_re[tid * 33usize + k] = s2_re[tid * 33usize + k] * inv_d;
                            s2_im[tid * 33usize + k] = s2_im[tid * 33usize + k] * inv_d;
                        }
                        sync_cube();
                        if lane > k && lane < jb {
                            let ur = s1_re[k * 33usize + lane];
                            let ui = s1_im[k * 33usize + lane];
                            let mut cl = warp;
                            while cl < nc {
                                let pr = s2_re[cl * 33usize + k];
                                let pi = s2_im[cl * 33usize + k];
                                s2_re[cl * 33usize + lane] =
                                    s2_re[cl * 33usize + lane] - (ur * pr + ui * pi);
                                s2_im[cl * 33usize + lane] =
                                    s2_im[cl * 33usize + lane] - (ur * pi - ui * pr);
                                cl += 8usize;
                            }
                        }
                        sync_cube();
                        k += 1usize;
                    }
                }

                if lane < jb {
                    let mut cl = warp;
                    while cl < nc {
                        let g = a_off + (j0 + lane) + (c0 + cl) * lda;
                        a_re[g] = s2_re[cl * 33usize + lane];
                        a_im[g] = s2_im[cl * 33usize + lane];
                        cl += 8usize;
                    }
                }
                sync_cube();
                c0 += 32usize;
            }

            // 4. Trailing upper HERK: A22 -= U12^H * U12 in 32x32 tiles using s1 & s2.
            let n_rem_blks = (rem + 31usize) / 32usize;
            let mut bc = 0usize;
            while bc < n_rem_blks {
                let c_start = j0 + jb + bc * 32usize;
                let mut nc = n - c_start;
                if nc > 32usize {
                    nc = 32usize;
                }
                // Load U12[0..jb, c_start..c_start+nc] into s2[p * 33 + c_loc].
                let mut cl = warp;
                while cl < 32usize {
                    if cl < nc && lane < jb {
                        let g = a_off + (j0 + lane) + (c_start + cl) * lda;
                        s2_re[lane * 33usize + cl] = a_re[g];
                        s2_im[lane * 33usize + cl] = a_im[g];
                    } else if lane < jb {
                        s2_re[lane * 33usize + cl] = zero;
                        s2_im[lane * 33usize + cl] = zero;
                    }
                    cl += 8usize;
                }
                sync_cube();

                let mut br = 0usize;
                while br <= bc {
                    let r_start = j0 + jb + br * 32usize;
                    let mut nr = n - r_start;
                    if nr > 32usize {
                        nr = 32usize;
                    }
                    if br < bc {
                        let mut rl = warp;
                        while rl < 32usize {
                            if rl < nr && lane < jb {
                                let g = a_off + (j0 + lane) + (r_start + rl) * lda;
                                s1_re[lane * 33usize + rl] = a_re[g];
                                s1_im[lane * 33usize + rl] = a_im[g];
                            } else if lane < jb {
                                s1_re[lane * 33usize + rl] = zero;
                                s1_im[lane * 33usize + rl] = zero;
                            }
                            rl += 8usize;
                        }
                        sync_cube();
                    }

                    let mut r00 = zero;
                    let mut i00 = zero;
                    let mut r10 = zero;
                    let mut i10 = zero;
                    let mut r01 = zero;
                    let mut i01 = zero;
                    let mut r11 = zero;
                    let mut i11 = zero;

                    let mut pp = 0usize;
                    while pp < jb {
                        let po = pp * 33usize;
                        let b0r = s2_re[po + ty];
                        let b0i = s2_im[po + ty];
                        let b1r = s2_re[po + ty + 16usize];
                        let b1i = s2_im[po + ty + 16usize];
                        let a0r = if br == bc {
                            s2_re[po + tx]
                        } else {
                            s1_re[po + tx]
                        };
                        let a0i = if br == bc {
                            s2_im[po + tx]
                        } else {
                            s1_im[po + tx]
                        };
                        let a1r = if br == bc {
                            s2_re[po + tx + 16usize]
                        } else {
                            s1_re[po + tx + 16usize]
                        };
                        let a1i = if br == bc {
                            s2_im[po + tx + 16usize]
                        } else {
                            s1_im[po + tx + 16usize]
                        };

                        // conj(a) * b = (ar*br + ai*bi) + i*(ar*bi - ai*br)
                        r00 += a0r * b0r + a0i * b0i;
                        i00 += a0r * b0i - a0i * b0r;
                        r10 += a1r * b0r + a1i * b0i;
                        i10 += a1r * b0i - a1i * b0r;
                        r01 += a0r * b1r + a0i * b1i;
                        i01 += a0r * b1i - a0i * b1r;
                        r11 += a1r * b1r + a1i * b1i;
                        i11 += a1r * b1i - a1i * b1r;
                        pp += 1usize;
                    }

                    let gr0 = r_start + tx;
                    let gr1 = gr0 + 16usize;
                    let gc0 = c_start + ty;
                    let gc1 = gc0 + 16usize;
                    if ty < nc {
                        if tx < nr && gr0 <= gc0 {
                            let d = a_off + gr0 + gc0 * lda;
                            a_re[d] = a_re[d] - r00;
                            a_im[d] = if gr0 == gc0 { zero } else { a_im[d] - i00 };
                        }
                        if tx + 16usize < nr && gr1 <= gc0 {
                            let d = a_off + gr1 + gc0 * lda;
                            a_re[d] = a_re[d] - r10;
                            a_im[d] = if gr1 == gc0 { zero } else { a_im[d] - i10 };
                        }
                    }
                    if ty + 16usize < nc {
                        if tx < nr && gr0 <= gc1 {
                            let d = a_off + gr0 + gc1 * lda;
                            a_re[d] = a_re[d] - r01;
                            a_im[d] = if gr0 == gc1 { zero } else { a_im[d] - i01 };
                        }
                        if tx + 16usize < nr && gr1 <= gc1 {
                            let d = a_off + gr1 + gc1 * lda;
                            a_re[d] = a_re[d] - r11;
                            a_im[d] = if gr1 == gc1 { zero } else { a_im[d] - i11 };
                        }
                    }
                    sync_cube();
                    br += 1usize;
                }
                bc += 1usize;
            }
        }
        j0 += jb;
    }

    if tid == 0 && s_fail[0] != 0u32 && info[0] == 0u32 {
        info[0] = s_fail[0];
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zpotrf_cta_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    info: &mut [u32],
    a_off_u32: u32,
    lda_u32: u32,
    n_u32: u32,
    global_col_base_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] use_plane: bool,
) {
    if comptime!(is_lower) {
        zpotrf_cta_lower_impl::<F>(
            a_re,
            a_im,
            info,
            a_off_u32 as usize,
            lda_u32 as usize,
            n_u32 as usize,
            global_col_base_u32 as usize,
            use_plane,
        );
    } else {
        zpotrf_cta_upper_impl::<F>(
            a_re,
            a_im,
            info,
            a_off_u32 as usize,
            lda_u32 as usize,
            n_u32 as usize,
            global_col_base_u32 as usize,
            use_plane,
        );
    }
}

/// All-in-SMEM single-CTA lower-triangular Hermitian Cholesky factorization (`A = L Lᴴ`) for
/// `n <= 64` (`CubeDim(32, 8)`, `33.3 KB` SMEM in `f32`, 3 storage buffers).
///
/// Keeps the entire `n × n` lower triangle resident in shared memory (`s_re[c * 65 + r]`,
/// `s_im[c * 65 + r]`) across both `32×32` diagonal panels, the zero-barrier warp-shuffle
/// `L_21` TRSM, and the register-blocked `2×2` SMEM trailing HERK, eliminating all intermediate
/// global memory traffic.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn zpotrf_64_smem_lower_impl<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    info: &mut [u32],
    a_off: usize,
    lda: usize,
    n: usize,
    global_col_base: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let tx = tid & 15usize;
    let ty = tid >> 4usize;

    let mut s_re = Shared::<[F]>::new_slice(comptime!(64usize * 65usize));
    let mut s_im = Shared::<[F]>::new_slice(comptime!(64usize * 65usize));
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    if tid == 0 {
        s_fail[0] = 0u32;
    }

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    // 1. Coalesced load of lower triangle of n x n block into s_re/s_im[c * 65 + r].
    let mut c_ld = warp;
    while c_ld < n {
        let mut r_ld = lane;
        while r_ld < n {
            if r_ld >= c_ld {
                let g = a_off + r_ld + c_ld * lda;
                s_re[c_ld * 65usize + r_ld] = a_re[g];
                s_im[c_ld * 65usize + r_ld] = a_im[g];
            }
            r_ld += 32usize;
        }
        c_ld += 8usize;
    }
    sync_cube();

    // 2. Factor top-left b0 x b0 block (b0 = min(n, 32)) with 1-barrier/col warp-0 pipelining.
    let b0 = if n < 32usize { n } else { 32usize };
    if warp == 0 {
        let diag0 = s_re[0usize];
        if diag0 > zero {
            let l00 = F::sqrt(diag0);
            let inv0 = one / l00;
            if lane == 0 {
                s_re[0usize] = l00;
                s_im[0usize] = zero;
                s_re[64usize] = inv0;
            } else if lane < b0 {
                s_re[lane] = s_re[lane] * inv0;
                s_im[lane] = s_im[lane] * inv0;
            }
        } else if lane == 0 {
            s_fail[0] = (global_col_base + 1usize) as u32;
        }
    }
    sync_cube();

    let mut k = 0usize;
    while k < b0 {
        if s_fail[0] != 0u32 {
            break;
        }
        let lrr = if lane < b0 {
            s_re[k * 65usize + lane]
        } else {
            zero
        };
        let lri = if lane < b0 {
            s_im[k * 65usize + lane]
        } else {
            zero
        };
        let mut next_r = zero;
        let mut next_i = zero;
        let mut c = k + 1usize + warp;
        while c < b0 {
            let lcr = s_re[k * 65usize + c];
            let lci = s_im[k * 65usize + c];
            if lane >= c && lane < b0 {
                let nr = s_re[c * 65usize + lane] - (lrr * lcr + lri * lci);
                let ni = if lane == c {
                    zero
                } else {
                    s_im[c * 65usize + lane] - (lri * lcr - lrr * lci)
                };
                s_re[c * 65usize + lane] = nr;
                s_im[c * 65usize + lane] = ni;
                if c == k + 1usize {
                    next_r = nr;
                    next_i = ni;
                }
            }
            c += 8usize;
        }
        if warp == 0 && k + 1usize < b0 {
            let nk = k + 1usize;
            let diag = plane_shuffle(next_r, nk as u32);
            if diag > zero {
                let lkk = F::sqrt(diag);
                let d_inv = one / lkk;
                if lane == nk {
                    s_re[nk * 65usize + nk] = lkk;
                    s_im[nk * 65usize + nk] = zero;
                    s_re[nk * 65usize + 64usize] = d_inv;
                } else if lane > nk && lane < b0 {
                    s_re[nk * 65usize + lane] = next_r * d_inv;
                    s_im[nk * 65usize + lane] = next_i * d_inv;
                }
            } else if lane == 0 {
                s_fail[0] = (global_col_base + nk + 1usize) as u32;
            }
        }
        sync_cube();
        k += 1usize;
    }

    if n > 32usize && s_fail[0] == 0u32 {
        let k2 = n - 32usize;
        // 3. Zero-barrier warp-shuffle right TRSM: L_21 = A_21 * L_00^{-H} (4 rows/warp in SMEM).
        let rw0 = warp;
        let rw1 = warp + 8usize;
        let rw2 = warp + 16usize;
        let rw3 = warp + 24usize;
        let inv_d = s_re[lane * 65usize + 64usize];

        let mut x0r = if rw0 < k2 {
            s_re[lane * 65usize + 32usize + rw0]
        } else {
            zero
        };
        let mut x0i = if rw0 < k2 {
            s_im[lane * 65usize + 32usize + rw0]
        } else {
            zero
        };
        let mut x1r = if rw1 < k2 {
            s_re[lane * 65usize + 32usize + rw1]
        } else {
            zero
        };
        let mut x1i = if rw1 < k2 {
            s_im[lane * 65usize + 32usize + rw1]
        } else {
            zero
        };
        let mut x2r = if rw2 < k2 {
            s_re[lane * 65usize + 32usize + rw2]
        } else {
            zero
        };
        let mut x2i = if rw2 < k2 {
            s_im[lane * 65usize + 32usize + rw2]
        } else {
            zero
        };
        let mut x3r = if rw3 < k2 {
            s_re[lane * 65usize + 32usize + rw3]
        } else {
            zero
        };
        let mut x3i = if rw3 < k2 {
            s_im[lane * 65usize + 32usize + rw3]
        } else {
            zero
        };

        let mut kt = 0usize;
        while kt < 32usize {
            if lane == kt {
                x0r *= inv_d;
                x0i *= inv_d;
                x1r *= inv_d;
                x1i *= inv_d;
                x2r *= inv_d;
                x2i *= inv_d;
                x3r *= inv_d;
                x3i *= inv_d;
            }
            let p0r = plane_shuffle(x0r, kt as u32);
            let p0i = plane_shuffle(x0i, kt as u32);
            let p1r = plane_shuffle(x1r, kt as u32);
            let p1i = plane_shuffle(x1i, kt as u32);
            let p2r = plane_shuffle(x2r, kt as u32);
            let p2i = plane_shuffle(x2i, kt as u32);
            let p3r = plane_shuffle(x3r, kt as u32);
            let p3i = plane_shuffle(x3i, kt as u32);
            if lane > kt {
                let lr = s_re[kt * 65usize + lane];
                let li = s_im[kt * 65usize + lane];
                x0r -= p0r * lr + p0i * li;
                x0i -= p0i * lr - p0r * li;
                x1r -= p1r * lr + p1i * li;
                x1i -= p1i * lr - p1r * li;
                x2r -= p2r * lr + p2i * li;
                x2i -= p2i * lr - p2r * li;
                x3r -= p3r * lr + p3i * li;
                x3i -= p3i * lr - p3r * li;
            }
            kt += 1usize;
        }
        if rw0 < k2 {
            s_re[lane * 65usize + 32usize + rw0] = x0r;
            s_im[lane * 65usize + 32usize + rw0] = x0i;
        }
        if rw1 < k2 {
            s_re[lane * 65usize + 32usize + rw1] = x1r;
            s_im[lane * 65usize + 32usize + rw1] = x1i;
        }
        if rw2 < k2 {
            s_re[lane * 65usize + 32usize + rw2] = x2r;
            s_im[lane * 65usize + 32usize + rw2] = x2i;
        }
        if rw3 < k2 {
            s_re[lane * 65usize + 32usize + rw3] = x3r;
            s_im[lane * 65usize + 32usize + rw3] = x3i;
        }
        sync_cube();

        // 4. In-SMEM lower HERK: A_22 -= L_21 * L_21^H (2x2 complex/thread across 16x16 threads).
        let mut r00 = zero;
        let mut i00 = zero;
        let mut r10 = zero;
        let mut i10 = zero;
        let mut r01 = zero;
        let mut i01 = zero;
        let mut r11 = zero;
        let mut i11 = zero;

        let mut p = 0usize;
        while p < 32usize {
            let po = p * 65usize + 32usize;
            let a0r = if tx < k2 { s_re[po + tx] } else { zero };
            let a0i = if tx < k2 { s_im[po + tx] } else { zero };
            let a1r = if tx + 16usize < k2 {
                s_re[po + tx + 16usize]
            } else {
                zero
            };
            let a1i = if tx + 16usize < k2 {
                s_im[po + tx + 16usize]
            } else {
                zero
            };
            let b0r = if ty < k2 { s_re[po + ty] } else { zero };
            let b0i = if ty < k2 { s_im[po + ty] } else { zero };
            let b1r = if ty + 16usize < k2 {
                s_re[po + ty + 16usize]
            } else {
                zero
            };
            let b1i = if ty + 16usize < k2 {
                s_im[po + ty + 16usize]
            } else {
                zero
            };

            r00 += a0r * b0r + a0i * b0i;
            i00 += a0i * b0r - a0r * b0i;
            r10 += a1r * b0r + a1i * b0i;
            i10 += a1i * b0r - a1r * b0i;
            r01 += a0r * b1r + a0i * b1i;
            i01 += a0i * b1r - a0r * b1i;
            r11 += a1r * b1r + a1i * b1i;
            i11 += a1i * b1r - a1r * b1i;
            p += 1usize;
        }

        if ty < k2 {
            let c0 = 32usize + ty;
            if tx < k2 && tx >= ty {
                let d = c0 * 65usize + 32usize + tx;
                s_re[d] = s_re[d] - r00;
                s_im[d] = if tx == ty { zero } else { s_im[d] - i00 };
            }
            if tx + 16usize < k2 && tx + 16usize >= ty {
                let d = c0 * 65usize + 48usize + tx;
                s_re[d] = s_re[d] - r10;
                s_im[d] = if tx + 16usize == ty {
                    zero
                } else {
                    s_im[d] - i10
                };
            }
        }
        if ty + 16usize < k2 {
            let c1 = 48usize + ty;
            if tx < k2 && tx >= ty + 16usize {
                let d = c1 * 65usize + 32usize + tx;
                s_re[d] = s_re[d] - r01;
                s_im[d] = if tx == ty + 16usize {
                    zero
                } else {
                    s_im[d] - i01
                };
            }
            if tx + 16usize < k2 && tx + 16usize >= ty + 16usize {
                let d = c1 * 65usize + 48usize + tx;
                s_re[d] = s_re[d] - r11;
                s_im[d] = if tx == ty { zero } else { s_im[d] - i11 };
            }
        }
        sync_cube();

        // 5. Factor bottom-right k2 x k2 block in SMEM with 1-barrier/col warp-0 pipelining.
        if warp == 0 {
            let diag0 = s_re[32usize * 65usize + 32usize];
            if diag0 > zero {
                let l00 = F::sqrt(diag0);
                let inv0 = one / l00;
                if lane == 0 {
                    s_re[32usize * 65usize + 32usize] = l00;
                    s_im[32usize * 65usize + 32usize] = zero;
                } else if lane < k2 {
                    s_re[32usize * 65usize + 32usize + lane] =
                        s_re[32usize * 65usize + 32usize + lane] * inv0;
                    s_im[32usize * 65usize + 32usize + lane] =
                        s_im[32usize * 65usize + 32usize + lane] * inv0;
                }
            } else if lane == 0 {
                s_fail[0] = (global_col_base + 33usize) as u32;
            }
        }
        sync_cube();

        let mut k2i = 0usize;
        while k2i < k2 {
            if s_fail[0] != 0u32 {
                break;
            }
            let gk = 32usize + k2i;
            let lrr = if lane < k2 {
                s_re[gk * 65usize + 32usize + lane]
            } else {
                zero
            };
            let lri = if lane < k2 {
                s_im[gk * 65usize + 32usize + lane]
            } else {
                zero
            };
            let mut next_r = zero;
            let mut next_i = zero;
            let mut c = k2i + 1usize + warp;
            while c < k2 {
                let gc = 32usize + c;
                let lcr = s_re[gk * 65usize + gc];
                let lci = s_im[gk * 65usize + gc];
                if lane >= c && lane < k2 {
                    let gr = 32usize + lane;
                    let nr = s_re[gc * 65usize + gr] - (lrr * lcr + lri * lci);
                    let ni = if lane == c {
                        zero
                    } else {
                        s_im[gc * 65usize + gr] - (lri * lcr - lrr * lci)
                    };
                    s_re[gc * 65usize + gr] = nr;
                    s_im[gc * 65usize + gr] = ni;
                    if c == k2i + 1usize {
                        next_r = nr;
                        next_i = ni;
                    }
                }
                c += 8usize;
            }
            if warp == 0 && k2i + 1usize < k2 {
                let nk = k2i + 1usize;
                let gnk = 32usize + nk;
                let diag = plane_shuffle(next_r, nk as u32);
                if diag > zero {
                    let lkk = F::sqrt(diag);
                    let d_inv = one / lkk;
                    if lane == nk {
                        s_re[gnk * 65usize + gnk] = lkk;
                        s_im[gnk * 65usize + gnk] = zero;
                    } else if lane > nk && lane < k2 {
                        s_re[gnk * 65usize + 32usize + lane] = next_r * d_inv;
                        s_im[gnk * 65usize + 32usize + lane] = next_i * d_inv;
                    }
                } else if lane == 0 {
                    s_fail[0] = (global_col_base + gnk + 1usize) as u32;
                }
            }
            sync_cube();
            k2i += 1usize;
        }
    }

    if tid == 0 && s_fail[0] != 0u32 && info[0] == 0u32 {
        info[0] = s_fail[0];
    }

    // 6. Coalesced writeback of entire lower triangle from SMEM to global memory.
    let mut c_st = warp;
    while c_st < n {
        let mut r_st = lane;
        while r_st < n {
            if r_st >= c_st {
                let g = a_off + r_st + c_st * lda;
                a_re[g] = s_re[c_st * 65usize + r_st];
                a_im[g] = s_im[c_st * 65usize + r_st];
            }
            r_st += 32usize;
        }
        c_st += 8usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zpotrf_64_smem_lower_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    info: &mut [u32],
    a_off_u32: u32,
    lda_u32: u32,
    n_u32: u32,
    global_col_base_u32: u32,
) {
    zpotrf_64_smem_lower_impl::<F>(
        a_re,
        a_im,
        info,
        a_off_u32 as usize,
        lda_u32 as usize,
        n_u32 as usize,
        global_col_base_u32 as usize,
    );
}

/// Inner blocked Hermitian Cholesky factorization on a square `n x n` submatrix using SMEM-resident
/// `zpotf2_panel_kernel` (`ib <= 32`), recording the first non-positive pivot into `info_dev[0]`
/// with zero host sync.
#[allow(clippy::too_many_arguments)]
fn zpotrf_unblocked_loop<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    info_dev: RawBuf<'_>,
    global_col_base: usize,
    ib: usize,
    use_plane: bool,
) {
    let is_lower = uplo == Uplo::Lower;
    let one = F::one();
    let neg_one = -one;
    let c_one = Complex::<F>::one();

    let mut j = 0usize;
    while j < n {
        let jb = (n - j).min(ib);
        unsafe {
            zpotf2_panel_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a_re.as_arg(),
                a_im.as_arg(),
                info_dev.as_arg(),
                (a_offset + j + j * lda) as u32,
                lda as u32,
                jb as u32,
                (global_col_base + j) as u32,
                is_lower,
                ib,
                use_plane,
            );
        }
        let rem = n - (j + jb);
        if rem > 0 {
            if is_lower {
                ztrsm_submatrix(
                    client,
                    Side::Right,
                    Uplo::Lower,
                    ComplexOp::ConjTrans,
                    Diag::NonUnit,
                    rem,
                    jb,
                    c_one,
                    a_re,
                    a_im,
                    a_offset + j + j * lda,
                    lda,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + j * lda,
                    lda,
                );
                zherk_submatrix(
                    client,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    rem,
                    jb,
                    neg_one,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + j * lda,
                    lda,
                    one,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + (j + jb) * lda,
                    lda,
                );
            } else {
                ztrsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Upper,
                    ComplexOp::ConjTrans,
                    Diag::NonUnit,
                    jb,
                    rem,
                    c_one,
                    a_re,
                    a_im,
                    a_offset + j + j * lda,
                    lda,
                    a_re,
                    a_im,
                    a_offset + j + (j + jb) * lda,
                    lda,
                );
                zherk_submatrix(
                    client,
                    Uplo::Upper,
                    ComplexOp::ConjTrans,
                    rem,
                    jb,
                    neg_one,
                    a_re,
                    a_im,
                    a_offset + j + (j + jb) * lda,
                    lda,
                    one,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + (j + jb) * lda,
                    lda,
                );
            }
        }
        j += jb;
    }
}

/// Zero-sync two-level blocked Hermitian Cholesky factorization on a square `n x n` submatrix.
///
/// Writes the first non-positive 1-based pivot index (plus `global_col_base`) into `info_dev[0]`
/// without performing any host-device synchronization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zpotrf_submatrix_device_status<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    info_dev: RawBuf<'_>,
    global_col_base: usize,
) {
    if n == 0 {
        return;
    }
    let max_smem = client.properties().hardware.max_shared_memory_size;
    let elem_bytes = core::mem::size_of::<F>();
    let is_lower = uplo == Uplo::Lower;
    let (use_plane, _) = plane_reduce_params(client);
    // In f64 on consumer GPUs (e.g. 1:64 FP64:FP32), putting >32x32 Cholesky onto a single SM
    // leaves 75+ SMs idle; keep f64 on multi-SM ib=32 TRSM+HERK while using single-CTA SMEM
    // paths in f32 where 1 SM has abundant FP32 throughput and launch latency dominates.
    let use_smem64_lower =
        elem_bytes == 4 && is_lower && use_plane && 2 * 64 * 65 * elem_bytes + 64 <= max_smem;
    let use_cta_f32 =
        elem_bytes == 4 && 4 * ZPOTRF_SMEM_NB * (ZPOTRF_SMEM_NB + 1) * elem_bytes + 64 <= max_smem;

    if use_smem64_lower && n <= 64 {
        unsafe {
            zpotrf_64_smem_lower_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_2d(32, 8),
                a_re.as_arg(),
                a_im.as_arg(),
                info_dev.as_arg(),
                a_offset as u32,
                lda as u32,
                n as u32,
                global_col_base as u32,
            );
        }
        return;
    }

    if use_cta_f32 && n <= 128 {
        unsafe {
            zpotrf_cta_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_2d(32, 8),
                a_re.as_arg(),
                a_im.as_arg(),
                info_dev.as_arg(),
                a_offset as u32,
                lda as u32,
                n as u32,
                global_col_base as u32,
                is_lower,
                use_plane,
            );
        }
        return;
    }

    let smem_nb = if 2 * ZPOTRF_SMEM_NB * (ZPOTRF_SMEM_NB + 1) * elem_bytes + 64 <= max_smem {
        ZPOTRF_SMEM_NB
    } else {
        16usize
    };

    // Wide-panel iterative outer loop preserves maximum GPU SM occupancy on trailing `ztrsm` and
    // `zherk` updates (avoiding n/2 tile starvation on 76-SM GPUs), while recursively factoring
    // diagonal panels > base CTA/SMEM size so `jb = 256` (`f32`) uses two `zpotrf_cta_kernel(128)`
    // calls and `jb = 128` (`f64 Lower`) uses two `zpotrf_64_smem_lower_kernel(64)` calls instead
    // of falling back to the unblocked `ib = 32` loop.
    let macro_nb = if use_cta_f32 {
        if n > 4096 { 256usize } else { 128usize }
    } else if use_smem64_lower {
        if n >= 256 { 128usize } else { 64usize }
    } else if elem_bytes == 4 && n >= 512 {
        256usize
    } else if n >= 256 {
        128usize
    } else {
        smem_nb
    };

    if n <= macro_nb {
        if use_cta_f32 && n > 128 {
            // Recursive 128-wide panels inside a <=256 block.
        } else if use_smem64_lower && n > 64 {
            // Recursive 64-wide panels inside a <=128 block.
        } else {
            zpotrf_unblocked_loop::<F>(
                client,
                uplo,
                n,
                a_re,
                a_im,
                a_offset,
                lda,
                info_dev,
                global_col_base,
                smem_nb,
                use_plane,
            );
            return;
        }
    }

    let step_nb = if n <= macro_nb {
        if use_cta_f32 {
            128usize
        } else if use_smem64_lower {
            64usize
        } else {
            smem_nb
        }
    } else {
        macro_nb
    };

    let one = F::one();
    let neg_one = -one;
    let c_one = Complex::<F>::one();

    let mut j = 0usize;
    while j < n {
        let jb = (n - j).min(step_nb);
        if use_smem64_lower && jb <= 64 {
            unsafe {
                zpotrf_64_smem_lower_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    info_dev.as_arg(),
                    (a_offset + j + j * lda) as u32,
                    lda as u32,
                    jb as u32,
                    (global_col_base + j) as u32,
                );
            }
        } else if use_cta_f32 && jb <= 128 {
            unsafe {
                zpotrf_cta_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    info_dev.as_arg(),
                    (a_offset + j + j * lda) as u32,
                    lda as u32,
                    jb as u32,
                    (global_col_base + j) as u32,
                    is_lower,
                    use_plane,
                );
            }
        } else if (use_cta_f32 && jb > 128) || (use_smem64_lower && jb > 64) {
            zpotrf_submatrix_device_status::<F>(
                client,
                uplo,
                jb,
                a_re,
                a_im,
                a_offset + j + j * lda,
                lda,
                info_dev,
                global_col_base + j,
            );
        } else {
            zpotrf_unblocked_loop::<F>(
                client,
                uplo,
                jb,
                a_re,
                a_im,
                a_offset + j + j * lda,
                lda,
                info_dev,
                global_col_base + j,
                smem_nb,
                use_plane,
            );
        }
        let rem = n - (j + jb);
        if rem > 0 {
            if is_lower {
                ztrsm_submatrix(
                    client,
                    Side::Right,
                    Uplo::Lower,
                    ComplexOp::ConjTrans,
                    Diag::NonUnit,
                    rem,
                    jb,
                    c_one,
                    a_re,
                    a_im,
                    a_offset + j + j * lda,
                    lda,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + j * lda,
                    lda,
                );
                zherk_submatrix(
                    client,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    rem,
                    jb,
                    neg_one,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + j * lda,
                    lda,
                    one,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + (j + jb) * lda,
                    lda,
                );
            } else {
                ztrsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Upper,
                    ComplexOp::ConjTrans,
                    Diag::NonUnit,
                    jb,
                    rem,
                    c_one,
                    a_re,
                    a_im,
                    a_offset + j + j * lda,
                    lda,
                    a_re,
                    a_im,
                    a_offset + j + (j + jb) * lda,
                    lda,
                );
                zherk_submatrix(
                    client,
                    Uplo::Upper,
                    ComplexOp::ConjTrans,
                    rem,
                    jb,
                    neg_one,
                    a_re,
                    a_im,
                    a_offset + j + (j + jb) * lda,
                    lda,
                    one,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + (j + jb) * lda,
                    lda,
                );
            }
        }
        j += jb;
    }
}

/// Internal blocked Hermitian Cholesky factorization on a square `n x n` submatrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zpotrf_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let info_dev = DeviceVec::<u32>::from_slice(client, &[0u32]);
    let info_buf = RawBuf::new(info_dev.handle(), 1);
    zpotrf_submatrix_device_status::<F>(client, uplo, n, a_re, a_im, a_offset, lda, info_buf, 0);
    let info_val = info_dev.to_vec(client)?[0] as usize;
    if info_val > 0 {
        return Err(LibreSparseError::NotPositiveDefinite { pivot: info_val });
    }
    Ok(())
}

/// Blocked GPU Hermitian Positive Definite (HPD) Cholesky factorization in place
/// (`zpotrf` / `cpotrf`):
/// - [`Uplo::Lower`]: `A = L Lᴴ`, overwriting the lower triangle of `a` with `L` (strictly
///   positive real diagonal)
/// - [`Uplo::Upper`]: `A = Uᴴ U`, overwriting the upper triangle of `a` with `U` (strictly
///   positive real diagonal)
///
/// Uses a two-level blocked right-looking GPU algorithm with zero intermediate host
/// synchronization:
/// 1. Factors diagonal blocks (`kb ≤ 32`) inside padded shared memory (`zpotf2_panel_kernel`)
///    using one warp per trailing column and recording the first non-positive 1-based pivot index
///    into a device status flag.
/// 2. Solves the off-diagonal panel via complex `ztrsm` (`L₂₁ L₁₁ᴴ = A₂₁` or `U₁₁ᴴ U₁₂ = A₁₂`).
/// 3. Updates the trailing Hermitian Schur complement via complex `zherk`
///    (`A₂₂ ← A₂₂ - L₂₁ L₂₁ᴴ` or `A₂₂ ← A₂₂ - U₁₂ᴴ U₁₂`), enforcing a real diagonal.
///
/// Only the triangle selected by `uplo` is read and modified; the opposite triangle is left
/// untouched. A single host readback of the device status scalar at the end verifies positive
/// definiteness.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `uplo`: [`Uplo::Lower`] (`A = L Lᴴ`) or [`Uplo::Upper`] (`A = Uᴴ U`) selecting the active
///   triangle of `a`.
/// - `a`: Square `n × n` column-major [`ComplexDenseMatrix`] storing the active triangle of an
///   HPD matrix on entry; overwritten in place with `L` or `U`.
///
/// # Returns
/// `Ok(())` if `a` is Hermitian positive definite and successfully factored.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
/// - [`LibreSparseError::NotPositiveDefinite`] (with 1-based failing `pivot`) if a leading
///   principal minor is not strictly positive (diagonal `≤ 0` or `NaN`).
/// - [`LibreSparseError::DeviceError`] if reading the device status flag back to host fails.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZPOTRF`. SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §4.2. Johns Hopkins
///   University Press.
pub fn zpotrf<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    a: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zpotrf")?;
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zpotrf (A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let (a_re, a_im) = a.raw_bufs();
    zpotrf_submatrix::<F>(client, uplo, a.nrows(), a_re, a_im, 0, a.ld())
}

/// Solve a Hermitian Positive Definite linear system `A X = B` for multiple right-hand sides using
/// a Cholesky factor previously computed by [`zpotrf`] (`zpotrs` / `cpotrs`).
///
/// Executes two GPU complex triangular solves (`ztrsm`) in place on `b`:
/// - [`Uplo::Lower`] (`A = L Lᴴ`): solves `L Y = B` followed by `Lᴴ X = Y`.
/// - [`Uplo::Upper`] (`A = Uᴴ U`): solves `Uᴴ Y = B` followed by `U X = Y`.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `uplo`: [`Uplo`] matching the triangle passed to [`zpotrf`].
/// - `factor`: Square `n × n` column-major [`ComplexDenseMatrix`] containing the Cholesky factor
///   `L` or `U` from [`zpotrf`].
/// - `b`: Column-major `n × nrhs` [`ComplexDenseMatrix`] holding `B` on entry and overwritten in
///   place with the solution `X`.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `factor` is not square or
///   `b.nrows() != factor.nrows()`.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZPOTRS`. SIAM.
pub fn zpotrs<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    factor: &ComplexDenseMatrix<F>,
    b: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zpotrs")?;
    if factor.nrows() != factor.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zpotrs (factor must be square)",
            expected: factor.nrows(),
            actual: factor.ncols(),
        });
    }
    if b.nrows() != factor.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zpotrs (B.nrows)",
            expected: factor.nrows(),
            actual: b.nrows(),
        });
    }
    let (a_re, a_im) = factor.raw_bufs();
    let (b_re, b_im) = b.raw_bufs();
    let c_one = Complex::<F>::one();
    match uplo {
        Uplo::Lower => {
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::NoTrans,
                Diag::NonUnit,
                b.nrows(),
                b.ncols(),
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                b.ld(),
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::ConjTrans,
                Diag::NonUnit,
                b.nrows(),
                b.ncols(),
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                b.ld(),
            );
        }
        Uplo::Upper => {
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                ComplexOp::ConjTrans,
                Diag::NonUnit,
                b.nrows(),
                b.ncols(),
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                b.ld(),
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                ComplexOp::NoTrans,
                Diag::NonUnit,
                b.nrows(),
                b.ncols(),
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                b.ld(),
            );
        }
    }
    Ok(())
}

/// Solve a Hermitian Positive Definite linear system `A x = b` for a single complex vector using
/// a Cholesky factor previously computed by [`zpotrf`].
///
/// Overwrites `b` in place via two triangular solves (`L y = b`, `Lᴴ x = y` for `Uplo::Lower`, or
/// `Uᴴ y = b`, `U x = y` for `Uplo::Upper`).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `uplo`: [`Uplo`] matching the triangle passed to [`zpotrf`].
/// - `factor`: Square `n × n` column-major [`ComplexDenseMatrix`] containing the Cholesky factor
///   from [`zpotrf`].
/// - `b`: Complex device vector of length `n` holding the right-hand side on entry and
///   overwritten in place with the solution `x`.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `factor` is not square or
///   `b.len() != factor.nrows()`.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZPOTRS`. SIAM.
pub fn zpotrs_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    factor: &ComplexDenseMatrix<F>,
    b: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zpotrs_vec")?;
    if factor.nrows() != factor.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zpotrs_vec (factor must be square)",
            expected: factor.nrows(),
            actual: factor.ncols(),
        });
    }
    if b.len() != factor.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zpotrs_vec (b length)",
            expected: factor.nrows(),
            actual: b.len(),
        });
    }
    let n = factor.nrows();
    let (a_re, a_im) = factor.raw_bufs();
    let (b_re, b_im) = b.raw_bufs();
    let c_one = Complex::<F>::one();
    match uplo {
        Uplo::Lower => {
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::NoTrans,
                Diag::NonUnit,
                n,
                1,
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                n,
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::ConjTrans,
                Diag::NonUnit,
                n,
                1,
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                n,
            );
        }
        Uplo::Upper => {
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                ComplexOp::ConjTrans,
                Diag::NonUnit,
                n,
                1,
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                n,
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                ComplexOp::NoTrans,
                Diag::NonUnit,
                n,
                1,
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                n,
            );
        }
    }
    Ok(())
}

/// Reusable GPU handle storing a dense Hermitian Positive Definite (HPD) Cholesky factorization
/// (`A = L Lᴴ` or `A = Uᴴ U`) for amortized single- and multi-RHS solves.
///
/// Factorizes an `n × n` HPD complex matrix once via [`zpotrf`] (`O(n³/3)` complex FLOPs) and
/// retains the factor on the GPU so subsequent [`Self::solve`] (`O(n²)`) and [`Self::solve_mat`]
/// (`O(n² · nrhs)`) calls reuse the factorization without host transfers or re-factorization.
/// Ideal for complex covariance inversion, quantum overlap/mass matrices, and HPD dense coarse
/// solvers / Schur complements.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZPOTRF` / `ZPOTRS`. SIAM.
pub struct ComplexDenseCholesky<F: Float> {
    uplo: Uplo,
    factor: ComplexDenseMatrix<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexDenseCholesky<F> {
    /// Clone `a` on the device and compute its Hermitian Cholesky factorization (`zpotrf`),
    /// leaving `a` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `uplo`: [`Uplo::Lower`] (`A = L Lᴴ`) or [`Uplo::Upper`] (`A = Uᴴ U`).
    /// - `a`: Square `n × n` column-major HPD [`ComplexDenseMatrix`].
    ///
    /// # Returns
    /// A factorized [`ComplexDenseCholesky`] handle ready for repeated solves.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NotPositiveDefinite`] if `a` is not Hermitian positive definite.
    /// - [`LibreSparseError::DeviceError`] if reading the device status flag fails.
    pub fn factorize(client: &Client, uplo: Uplo, a: &ComplexDenseMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let mut factor = a.clone_device(client)?;
        zpotrf(client, uplo, &mut factor)?;
        Ok(Self { uplo, factor })
    }

    /// Factor `a` in place via [`zpotrf`], taking ownership of its device buffers without cloning.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `uplo`: [`Uplo::Lower`] (`A = L Lᴴ`) or [`Uplo::Upper`] (`A = Uᴴ U`).
    /// - `a`: Square `n × n` column-major HPD [`ComplexDenseMatrix`], overwritten with its factor.
    ///
    /// # Returns
    /// A factorized [`ComplexDenseCholesky`] handle owning the overwritten matrix.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square.
    /// - [`LibreSparseError::NotPositiveDefinite`] if `a` is not Hermitian positive definite.
    /// - [`LibreSparseError::DeviceError`] if reading the device status flag fails.
    pub fn factorize_in_place(
        client: &Client,
        uplo: Uplo,
        mut a: ComplexDenseMatrix<F>,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_in_place")?;
        zpotrf(client, uplo, &mut a)?;
        Ok(Self { uplo, factor: a })
    }

    /// Borrow the underlying device-resident Cholesky factor matrix (`L` in the lower triangle or
    /// `U` in the upper triangle, matching `uplo`).
    ///
    /// # Returns
    /// Reference to the factorized `n × n` [`ComplexDenseMatrix`].
    pub fn factor(&self) -> &ComplexDenseMatrix<F> {
        &self.factor
    }

    /// Solve `A x = b` for a single complex right-hand side vector, writing the solution into `x`
    /// while leaving `b` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `b`: Right-hand side [`ComplexDeviceVec`] of length `n`.
    /// - `x`: Output [`ComplexDeviceVec`] of length `n`, overwritten with `A⁻¹ b`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != n` or `x.len() != n`.
    pub fn solve(
        &self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        x.copy_from(client, b)?;
        zpotrs_vec(client, self.uplo, &self.factor, x)
    }

    /// Solve `A X = B` for a matrix of `nrhs` right-hand side columns, writing the solution into
    /// `x` while leaving `b` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `b`: Right-hand side `n × nrhs` column-major [`ComplexDenseMatrix`].
    /// - `x`: Output `n × nrhs` column-major [`ComplexDenseMatrix`], overwritten with `A⁻¹ B`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `b` and `x` shapes do not match or
    ///   `b.nrows() != n`.
    pub fn solve_mat(
        &self,
        client: &Client,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        x.copy_from(client, b)?;
        zpotrs(client, self.uplo, &self.factor, x)
    }
}

// ============================================================================
// 2. Complex Dense LU with Partial Pivoting: zgetrf / zgetrs / ComplexDenseLu
// ============================================================================

const ZGETRF_IB: usize = 16;
/// Maximum parallel row-partition CTAs in multi-CTA complex Tournament Pivoting (`CALU`).
/// `16 * 16 = 256` candidates fit in 1 row/thread inside 256-thread `zcalu_reduce_lu_kernel`.
const ZCALU_MAX_BLOCKS: usize = 16;
const ZCALU_LOCAL_THREADS: usize = 256;
const ZCALU_MIN_M: usize = 512;
const ZPTRS_COLS_PER_CTA: usize = 8;

/// Single-CTA GPU unblocked complex LU panel factorization (`m_rem × jb`, `jb <= 32`) with
/// partial pivoting by `|r| + |i|` (LAPACK `izamax` norm).
///
/// Uses warp-level `plane_max`/`plane_min` on CUDA/SPIR-V (1 barrier per pivot reduction vs 8)
/// with shared-memory fallback on WGSL, and precomputes `1 / pivot` once per column.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn zgetf2_panel_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &mut [i32],
    info: &mut [u32],
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    m_rem_u32: u32,
    jb_u32: u32,
    j0_u32: u32,
    global_col_base_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let m_rem = m_rem_u32 as usize;
    let jb = jb_u32 as usize;
    let lda = lda_u32 as usize;
    let a_off = a_off_u32 as usize;
    let ipiv_off = ipiv_off_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let red_len = comptime!(if use_plane { num_warps } else { 256usize });
    let mut s_mag = Shared::<[F]>::new_slice(red_len);
    let mut s_idx = Shared::<[u32]>::new_slice(red_len);
    let mut s_ur = Shared::<[F]>::new_slice(32usize);
    let mut s_ui = Shared::<[F]>::new_slice(32usize);
    let mut s_piv_row = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv_pr = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_pi = Shared::<[F]>::new_slice(1usize);
    let mut s_zero = Shared::<[u32]>::new_slice(1usize);

    let mut k = 0usize;
    while k < jb {
        // 1. Find row in k..m_rem maximizing |Re| + |Im|.
        let mut best_mag = F::new(-1.0_f32);
        let mut best_r = m_rem_u32;
        let col_off = a_off + k * lda;
        let mut r = k + tid;
        while r < m_rem {
            let mag = F::abs(a_re[col_off + r]) + F::abs(a_im[col_off + r]);
            if mag > best_mag {
                best_mag = mag;
                best_r = r as u32;
            }
            r += stride;
        }

        let (max_mag, piv_u32) = if comptime!(use_plane) {
            let lane = tid & 31usize;
            let warp = tid >> 5usize;
            let wmax = plane_max(best_mag);
            let cand_r = if best_mag == wmax { best_r } else { m_rem_u32 };
            let widx = plane_min(cand_r);
            if lane == 0 {
                s_mag[warp] = wmax;
                s_idx[warp] = widx;
            }
            sync_cube();
            let mut mv = s_mag[0];
            let mut mi = s_idx[0];
            let mut w = 1usize;
            while w < num_warps {
                let wv = s_mag[w];
                let wi = s_idx[w];
                if wv > mv || (wv == mv && wi < mi) {
                    mv = wv;
                    mi = wi;
                }
                w += 1usize;
            }
            (mv, mi)
        } else {
            s_mag[tid] = best_mag;
            s_idx[tid] = best_r;
            sync_cube();
            #[unroll]
            for step in 0..8usize {
                let s = 128usize >> step;
                if tid < s {
                    let m1 = s_mag[tid];
                    let m2 = s_mag[tid + s];
                    if m2 > m1 || (m2 == m1 && s_idx[tid + s] < s_idx[tid]) {
                        s_mag[tid] = m2;
                        s_idx[tid] = s_idx[tid + s];
                    }
                }
                sync_cube();
            }
            (s_mag[0], s_idx[0])
        };

        if tid == 0 {
            let piv = if piv_u32 < m_rem_u32 {
                piv_u32
            } else {
                k as u32
            };
            s_piv_row[0] = piv;
            ipiv[ipiv_off + (j0_u32 as usize) + k] = (j0_u32 + piv) as i32;
            if max_mag <= F::new(0.0_f32) {
                s_zero[0] = 1u32;
                if info[0] == 0u32 {
                    info[0] = global_col_base_u32 + j0_u32 + (k as u32) + 1u32;
                }
            } else {
                s_zero[0] = 0u32;
            }
        }
        sync_cube();

        // 2. Swap row k and row piv across all jb columns of the panel.
        let piv = s_piv_row[0] as usize;
        if piv != k && tid < jb {
            let c_off = a_off + tid * lda;
            let tr = a_re[c_off + k];
            let ti = a_im[c_off + k];
            a_re[c_off + k] = a_re[c_off + piv];
            a_im[c_off + k] = a_im[c_off + piv];
            a_re[c_off + piv] = tr;
            a_im[c_off + piv] = ti;
        }
        sync_cube();

        if s_zero[0] == 0u32 {
            // 3. Precompute 1 / A[k, k] once in tid == 0 and broadcast U[k, k+1..jb] in SMEM.
            if tid == 0 {
                let pr = a_re[a_off + k + k * lda];
                let pi = a_im[a_off + k + k * lda];
                s_inv_pr[0] = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), pr, pi);
                s_inv_pi[0] = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), pr, pi);
            }
            if tid > k && tid < jb {
                s_ur[tid] = a_re[a_off + k + tid * lda];
                s_ui[tid] = a_im[a_off + k + tid * lda];
            }
            sync_cube();

            let inv_pr = s_inv_pr[0];
            let inv_pi = s_inv_pi[0];
            let mut rr = k + 1usize + tid;
            while rr < m_rem {
                let ar = a_re[col_off + rr];
                let ai = a_im[col_off + rr];
                let lr = ar * inv_pr - ai * inv_pi;
                let li = ar * inv_pi + ai * inv_pr;
                a_re[col_off + rr] = lr;
                a_im[col_off + rr] = li;

                let mut c = k + 1usize;
                while c < jb {
                    let ur = s_ur[c];
                    let ui = s_ui[c];
                    let c_idx = a_off + rr + c * lda;
                    a_re[c_idx] = a_re[c_idx] - (lr * ur - li * ui);
                    a_im[c_idx] = a_im[c_idx] - (lr * ui + li * ur);
                    c += 1usize;
                }
                rr += stride;
            }
        }
        sync_cube();
        k += 1usize;
    }
}

/// Stage 1 of Multi-CTA Complex Tournament Pivoting (`CALU`): partitions submatrix rows
/// `[col_q, m)` across up to `ZCALU_MAX_BLOCKS = 16` CTAs running concurrently across SMs.
/// Each 256-thread CTA holds 1 complex row of `ib = 16` columns in thread-local registers
/// (handling up to `4096` rows in 1 single pass with zero winner reloads, zero row swaps, and
/// 2 barriers per pivot step), emitting the `cb` winning original rows into `cand_re`/`cand_im`
/// and `cand_rows` (5 storage buffers <= WGSL limit of 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn zcalu_local_lu_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    cand_re: &mut [F],
    cand_im: &mut [F],
    cand_rows: &mut [u32],
    a_off_u32: u32,
    m_u32: u32,
    lda_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    num_blocks_u32: u32,
    cand_ld_u32: u32,
    #[comptime] ib: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let a_off = a_off_u32 as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let cand_ld = cand_ld_u32 as usize;

    let m_rem = m - col_q;
    let base_rows = m_rem / num_blocks;
    let extra_rows = m_rem % num_blocks;
    let r_begin = if b < extra_rows {
        col_q + b * (base_rows + 1usize)
    } else {
        col_q + extra_rows * (base_rows + 1usize) + (b - extra_rows) * base_rows
    };
    let r_end = if b < extra_rows {
        r_begin + base_rows + 1usize
    } else {
        r_begin + base_rows
    };

    let red_len = comptime!(if use_plane {
        num_warps
    } else {
        ZCALU_LOCAL_THREADS
    });
    let mut s_ur = Shared::<[F]>::new_slice(ib);
    let mut s_ui = Shared::<[F]>::new_slice(ib);
    let mut s_win = Shared::<[u32]>::new_slice(ib);
    let mut s_max_v = Shared::<[F]>::new_slice(red_len);
    let mut s_max_i = Shared::<[u32]>::new_slice(red_len);
    let mut s_inv_pr = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_pi = Shared::<[F]>::new_slice(1usize);

    let mut vr = Array::<F>::new(ib);
    let mut vi = Array::<F>::new(ib);
    let mut my_gr = r_begin as u32;
    let mut cur = r_begin;
    let mut is_first = true;

    while cur < r_end || is_first {
        let mut h = r_end - cur;
        let mut alive = false;
        if is_first {
            if h > ZCALU_LOCAL_THREADS {
                h = ZCALU_LOCAL_THREADS;
            }
            if tid < h {
                let gr = cur + tid;
                my_gr = gr as u32;
                alive = true;
                let mut c = 0usize;
                while c < cb {
                    let idx = a_off + gr + (col_q + c) * lda;
                    vr[c] = a_re[idx];
                    vi[c] = a_im[idx];
                    c += 1usize;
                }
            }
            cur += h;
            is_first = false;
        } else {
            let cap = ZCALU_LOCAL_THREADS - cb;
            let mut take = h;
            if take > cap {
                take = cap;
            }
            h = cb + take;
            if tid < cb {
                let gr = s_win[tid] as usize;
                my_gr = gr as u32;
                alive = true;
                let mut c = 0usize;
                while c < cb {
                    let idx = a_off + gr + (col_q + c) * lda;
                    vr[c] = a_re[idx];
                    vi[c] = a_im[idx];
                    c += 1usize;
                }
            } else if tid < h {
                let gr = cur + (tid - cb);
                my_gr = gr as u32;
                alive = true;
                let mut c = 0usize;
                while c < cb {
                    let idx = a_off + gr + (col_q + c) * lda;
                    vr[c] = a_re[idx];
                    vi[c] = a_im[idx];
                    c += 1usize;
                }
            }
            cur += take;
            sync_cube();
        }

        // Register-resident no-swap complex GEPP over h <= 256 rows.
        let k_lim = if cb < h { cb } else { h };
        let mut k = 0usize;
        while k < k_lim {
            let mut best_v = F::new(-1.0_f32);
            let mut best_i = (tid + ZCALU_LOCAL_THREADS) as u32;
            if alive {
                best_v = F::abs(vr[k]) + F::abs(vi[k]);
                best_i = tid as u32;
            }

            let piv = if comptime!(use_plane) {
                let lane = tid & 31usize;
                let warp = tid >> 5usize;
                let wmax = plane_max(best_v);
                let cand_i = if best_v == wmax {
                    best_i
                } else {
                    (tid + ZCALU_LOCAL_THREADS) as u32
                };
                let widx = plane_min(cand_i);
                if lane == 0 {
                    s_max_v[warp] = wmax;
                    s_max_i[warp] = widx;
                }
                sync_cube();
                let mut mv = s_max_v[0];
                let mut mi = s_max_i[0];
                let mut w = 1usize;
                while w < num_warps {
                    let wv = s_max_v[w];
                    let wi = s_max_i[w];
                    if wv > mv || (wv == mv && wi < mi) {
                        mv = wv;
                        mi = wi;
                    }
                    w += 1usize;
                }
                mi as usize
            } else {
                s_max_v[tid] = best_v;
                s_max_i[tid] = best_i;
                sync_cube();
                #[unroll]
                for shift in 0..8usize {
                    let stride = comptime!(ZCALU_LOCAL_THREADS >> (shift + 1));
                    if tid < stride {
                        let va = s_max_v[tid];
                        let ia = s_max_i[tid];
                        let vb = s_max_v[tid + stride];
                        let ib_idx = s_max_i[tid + stride];
                        if vb > va || (vb == va && ib_idx < ia) {
                            s_max_v[tid] = vb;
                            s_max_i[tid] = ib_idx;
                        }
                    }
                    sync_cube();
                }
                s_max_i[0] as usize
            };

            if tid == piv {
                alive = false;
                s_win[k] = my_gr;
                let pr = vr[k];
                let pi = vi[k];
                if pr != F::new(0.0_f32) || pi != F::new(0.0_f32) {
                    s_inv_pr[0] = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), pr, pi);
                    s_inv_pi[0] = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), pr, pi);
                } else {
                    s_inv_pr[0] = F::new(0.0_f32);
                    s_inv_pi[0] = F::new(0.0_f32);
                }
                let mut c = k + 1usize;
                while c < cb {
                    s_ur[c] = vr[c];
                    s_ui[c] = vi[c];
                    c += 1usize;
                }
            }
            sync_cube();

            let inv_pr = s_inv_pr[0];
            let inv_pi = s_inv_pi[0];
            if alive && (inv_pr != F::new(0.0_f32) || inv_pi != F::new(0.0_f32)) {
                let lr = vr[k] * inv_pr - vi[k] * inv_pi;
                let li = vr[k] * inv_pi + vi[k] * inv_pr;
                let mut c = k + 1usize;
                while c < cb {
                    let ur = s_ur[c];
                    let ui = s_ui[c];
                    vr[c] = vr[c] - (lr * ur - li * ui);
                    vi[c] = vi[c] - (lr * ui + li * ur);
                    c += 1usize;
                }
            }
            k += 1usize;
        }
    }

    // Emit the cb winning submatrix row indices and their ORIGINAL unfactored rows.
    let out_row_base = b * cb;
    if tid < cb {
        cand_rows[out_row_base + tid] = s_win[tid];
    }
    let total = cb * cb;
    let mut idx = tid;
    while idx < total {
        let r = idx % cb;
        let c = idx / cb;
        let gr = s_win[r] as usize;
        let gidx = a_off + gr + (col_q + c) * lda;
        cand_re[(out_row_base + r) + c * cand_ld] = a_re[gidx];
        cand_im[(out_row_base + r) + c * cand_ld] = a_im[gidx];
        idx += ZCALU_LOCAL_THREADS;
    }
}

/// Stage 2 of Multi-CTA Complex Tournament Pivoting (`CALU`): single 256-thread CTA factors the
/// `n_cand x cb` (`n_cand <= 256`) candidate matrix in registers (1 row/thread, 2 barriers/step),
/// converts winning submatrix rows into sequential LAPACK `ipiv[ipiv_off + col_q..col_q+cb]`,
/// applies those `cb` swaps to `A[:, col_q..col_q+cb]`, and writes factored `L11/U11` into `A`
/// (7 storage buffers <= WGSL limit of 8; `<= 8.1 KB` SMEM in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn zcalu_reduce_lu_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    cand_re: &[F],
    cand_im: &[F],
    cand_rows: &[u32],
    ipiv: &mut [i32],
    info: &mut [u32],
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    n_cand_u32: u32,
    cand_ld_u32: u32,
    global_col_base_u32: u32,
    #[comptime] ib: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let ipiv_off = ipiv_off_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let n_cand = n_cand_u32 as usize;
    let cand_ld = cand_ld_u32 as usize;
    let ib_stride = comptime!(ib + 1usize);

    let red_len = comptime!(if use_plane { num_warps } else { 256usize });
    let mut s_max_val = Shared::<[F]>::new_slice(red_len);
    let mut s_max_idx = Shared::<[u32]>::new_slice(red_len);
    let mut s_ur = Shared::<[F]>::new_slice(ib);
    let mut s_ui = Shared::<[F]>::new_slice(ib);
    let mut s_lu_re = Shared::<[F]>::new_slice(comptime!(ib * (ib + 1usize)));
    let mut s_lu_im = Shared::<[F]>::new_slice(comptime!(ib * (ib + 1usize)));
    let mut s_win_rows = Shared::<[u32]>::new_slice(ib);
    let mut s_ipiv = Shared::<[u32]>::new_slice(ib);
    let mut s_top_val = Shared::<[u32]>::new_slice(ib);
    let mut s_ext_dst = Shared::<[u32]>::new_slice(ib);
    let mut s_ext_src = Shared::<[u32]>::new_slice(ib);
    let mut s_n_ext = Shared::<[u32]>::new_slice(1usize);
    let mut s_inv_pr = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_pi = Shared::<[F]>::new_slice(1usize);

    let mut vr = Array::<F>::new(ib);
    let mut vi = Array::<F>::new(ib);

    let mut alive = tid < n_cand;
    let mut gr = col_q_u32;
    if alive {
        gr = cand_rows[tid];
        let mut c = 0usize;
        while c < cb {
            vr[c] = cand_re[tid + c * cand_ld];
            vi[c] = cand_im[tid + c * cand_ld];
            c += 1usize;
        }
    }

    // 1. Register-resident partial-pivoting complex LU on cand[0..n_cand, 0..cb].
    let mut k = 0usize;
    while k < cb {
        let mut best_v = F::new(-1.0_f32);
        let mut best_r = n_cand_u32;
        if alive {
            best_v = F::abs(vr[k]) + F::abs(vi[k]);
            best_r = tid as u32;
        }

        let (max_v, piv_r) = if comptime!(use_plane) {
            let lane = tid & 31usize;
            let warp = tid >> 5usize;
            let wmax = plane_max(best_v);
            let cand_r = if best_v == wmax { best_r } else { n_cand_u32 };
            let widx = plane_min(cand_r);
            if lane == 0 {
                s_max_val[warp] = wmax;
                s_max_idx[warp] = widx;
            }
            sync_cube();
            let mut mv = s_max_val[0];
            let mut mi = s_max_idx[0];
            let mut w = 1usize;
            while w < num_warps {
                let wv = s_max_val[w];
                let wi = s_max_idx[w];
                if wv > mv || (wv == mv && wi < mi) {
                    mv = wv;
                    mi = wi;
                }
                w += 1usize;
            }
            (mv, mi as usize)
        } else {
            s_max_val[tid] = best_v;
            s_max_idx[tid] = best_r;
            sync_cube();
            #[unroll]
            for shift in 0..8usize {
                let stride = comptime!(128usize >> shift);
                if tid < stride {
                    let va_s = s_max_val[tid];
                    let ia_s = s_max_idx[tid];
                    let vb_s = s_max_val[tid + stride];
                    let ib_s = s_max_idx[tid + stride];
                    if vb_s > va_s || (vb_s == va_s && ib_s < ia_s) {
                        s_max_val[tid] = vb_s;
                        s_max_idx[tid] = ib_s;
                    }
                }
                sync_cube();
            }
            (s_max_val[0], s_max_idx[0] as usize)
        };

        if tid == 0 && max_v <= F::new(0.0_f32) {
            if info[0] == 0u32 {
                info[0] = global_col_base_u32 + col_q_u32 + (k as u32) + 1u32;
            }
        }

        if tid == piv_r {
            alive = false;
            s_win_rows[k] = gr;
            let pr = vr[k];
            let pi = vi[k];
            if pr != F::new(0.0_f32) || pi != F::new(0.0_f32) {
                s_inv_pr[0] = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), pr, pi);
                s_inv_pi[0] = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), pr, pi);
            } else {
                s_inv_pr[0] = F::new(0.0_f32);
                s_inv_pi[0] = F::new(0.0_f32);
            }
            let mut c = 0usize;
            while c < cb {
                s_lu_re[c * ib_stride + k] = vr[c];
                s_lu_im[c * ib_stride + k] = vi[c];
                c += 1usize;
            }
            let mut c2 = k + 1usize;
            while c2 < cb {
                s_ur[c2] = vr[c2];
                s_ui[c2] = vi[c2];
                c2 += 1usize;
            }
        }
        sync_cube();

        let inv_pr = s_inv_pr[0];
        let inv_pi = s_inv_pi[0];
        if alive && (inv_pr != F::new(0.0_f32) || inv_pi != F::new(0.0_f32)) {
            let lr = vr[k] * inv_pr - vi[k] * inv_pi;
            let li = vr[k] * inv_pi + vi[k] * inv_pr;
            vr[k] = lr;
            vi[k] = li;
            let mut c = k + 1usize;
            while c < cb {
                let ur = s_ur[c];
                let ui = s_ui[c];
                vr[c] = vr[c] - (lr * ur - li * ui);
                vi[c] = vi[c] - (lr * ui + li * ur);
                c += 1usize;
            }
        }
        k += 1usize;
    }

    // 2. Convert ordered winning submatrix rows into sequential LAPACK ipiv and symbolically
    // replay the cb swaps to locate every external destination row >= col_q + cb.
    if tid == 0 {
        let mut s = 0usize;
        while s < cb {
            let target = col_q + s;
            let pk = s_win_rows[s] as usize;
            s_ipiv[s] = pk as u32;
            ipiv[ipiv_off + target] = pk as i32;
            s_top_val[s] = s as u32;
            let mut t = s + 1usize;
            while t < cb {
                if (s_win_rows[t] as usize) == target {
                    s_win_rows[t] = pk as u32;
                }
                t += 1usize;
            }
            s += 1usize;
        }
        let mut n_ext = 0usize;
        let mut s2 = 0usize;
        while s2 < cb {
            let target = col_q + s2;
            let piv = s_ipiv[s2] as usize;
            if piv != target {
                if piv < col_q + cb {
                    let other = piv - col_q;
                    let tmp = s_top_val[s2];
                    s_top_val[s2] = s_top_val[other];
                    s_top_val[other] = tmp;
                } else {
                    let mut found = n_ext;
                    let mut e = 0usize;
                    while e < n_ext {
                        if (s_ext_dst[e] as usize) == piv {
                            found = e;
                        }
                        e += 1usize;
                    }
                    if found == n_ext {
                        s_ext_dst[n_ext] = piv as u32;
                        s_ext_src[n_ext] = cb as u32;
                        n_ext += 1usize;
                    }
                    let tmp = s_top_val[s2];
                    s_top_val[s2] = s_ext_src[found];
                    s_ext_src[found] = tmp;
                }
            }
            s2 += 1usize;
        }
        s_n_ext[0] = n_ext as u32;
    }
    sync_cube();

    // 3. Copy displaced top rows to their final external destinations in parallel.
    let n_ext = s_n_ext[0] as usize;
    if n_ext > 0 {
        let total_copy = n_ext * cb;
        let mut ci = tid;
        while ci < total_copy {
            let e = ci % n_ext;
            let c = ci / n_ext;
            let src_r = col_q + (s_ext_src[e] as usize);
            let dst_r = s_ext_dst[e] as usize;
            let col_off = a_off + (col_q + c) * lda;
            a_re[col_off + dst_r] = a_re[col_off + src_r];
            a_im[col_off + dst_r] = a_im[col_off + src_r];
            ci += 256usize;
        }
    }
    sync_cube();

    // 4. Write already-factored cb x cb L11/U11 block into A[col_q..col_q+cb, col_q..col_q+cb].
    let total_lu = cb * cb;
    let mut ui = tid;
    while ui < total_lu {
        let r = ui % cb;
        let c = ui / cb;
        let gidx = a_off + (col_q + r) + (col_q + c) * lda;
        a_re[gidx] = s_lu_re[c * ib_stride + r];
        a_im[gidx] = s_lu_im[c * ib_stride + r];
        ui += 256usize;
    }
}

/// Fused Stage 3 of Multi-CTA Complex CALU + intra-panel LASWP/TRSM:
/// - Blocks `0..trsm_blocks` solve `L21 = A21 * U11^{-1}` (`chunk_h` rows/CTA, coalesced).
/// - Blocks `trsm_blocks..trsm_blocks+ptrs_blocks` apply forward row interchanges
///   `ipiv[ipiv_off + col_q..col_q+cb]` and solve unit-lower `L11 * U12 = P * A12` on remaining
///   panel columns `col_q+cb..col_q+cb+rem_p` (`ZPTRS_COLS_PER_CTA` cols/CTA).
/// (3 storage buffers <= WGSL limit of 8; `<= 13 KB` SMEM when `chunk_h = 32` in `f64`, `<= 10.6 KB`
/// when `chunk_h = 64` in `f32`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcalu_trsm_and_laswp_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &[i32],
    a_off_u32: u32,
    m_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    col_q_u32: u32,
    cb_u32: u32,
    rem_p_u32: u32,
    trsm_blocks_u32: u32,
    #[comptime] ib: usize,
    #[comptime] chunk_h: usize,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let a_off = a_off_u32 as usize;
    let m = m_u32 as usize;
    let lda = lda_u32 as usize;
    let ipiv_off = ipiv_off_u32 as usize;
    let col_q = col_q_u32 as usize;
    let cb = cb_u32 as usize;
    let rem_p = rem_p_u32 as usize;
    let trsm_blocks = trsm_blocks_u32 as usize;
    let ib_stride = comptime!(ib + 1usize);
    let chunk_stride = comptime!(chunk_h + 1usize);

    let mut s_lu_re = Shared::<[F]>::new_slice(comptime!(ib * (ib + 1usize)));
    let mut s_lu_im = Shared::<[F]>::new_slice(comptime!(ib * (ib + 1usize)));
    let mut s_inv_ur = Shared::<[F]>::new_slice(ib);
    let mut s_inv_ui = Shared::<[F]>::new_slice(ib);
    let mut s_ipiv = Shared::<[u32]>::new_slice(ib);
    let mut s_row_re = Shared::<[F]>::new_slice(comptime!(ib * (chunk_h + 1usize)));
    let mut s_row_im = Shared::<[F]>::new_slice(comptime!(ib * (chunk_h + 1usize)));

    if b < trsm_blocks {
        let total_u = cb * cb;
        let mut ui = tid;
        while ui < total_u {
            let p = ui % cb;
            let c = ui / cb;
            let vr = if p <= c {
                a_re[a_off + (col_q + p) + (col_q + c) * lda]
            } else {
                F::new(0.0_f32)
            };
            let vi = if p <= c {
                a_im[a_off + (col_q + p) + (col_q + c) * lda]
            } else {
                F::new(0.0_f32)
            };
            s_lu_re[c * ib_stride + p] = vr;
            s_lu_im[c * ib_stride + p] = vi;
            if p == c {
                if vr != F::new(0.0_f32) || vi != F::new(0.0_f32) {
                    s_inv_ur[c] = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), vr, vi);
                    s_inv_ui[c] = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), vr, vi);
                } else {
                    s_inv_ur[c] = F::new(0.0_f32);
                    s_inv_ui[c] = F::new(0.0_f32);
                }
            }
            ui += chunk_h;
        }
        sync_cube();

        let row = col_q + cb + b * chunk_h + tid;
        if row < m {
            let mut c = 0usize;
            while c < cb {
                let gidx = a_off + row + (col_q + c) * lda;
                let mut vr = a_re[gidx];
                let mut vi = a_im[gidx];
                let mut p = 0usize;
                while p < c {
                    let lr = s_row_re[p * chunk_stride + tid];
                    let li = s_row_im[p * chunk_stride + tid];
                    let ur = s_lu_re[c * ib_stride + p];
                    let ui = s_lu_im[c * ib_stride + p];
                    vr -= lr * ur - li * ui;
                    vi -= lr * ui + li * ur;
                    p += 1usize;
                }
                let inv_r = s_inv_ur[c];
                let inv_i = s_inv_ui[c];
                let l_r = vr * inv_r - vi * inv_i;
                let l_i = vr * inv_i + vi * inv_r;
                s_row_re[c * chunk_stride + tid] = l_r;
                s_row_im[c * chunk_stride + tid] = l_i;
                a_re[gidx] = l_r;
                a_im[gidx] = l_i;
                c += 1usize;
            }
        }
    } else {
        let pb = b - trsm_blocks;
        if tid < cb {
            s_ipiv[tid] = ipiv[ipiv_off + col_q + tid] as u32;
        }
        let total_l = cb * cb;
        let mut li = tid;
        while li < total_l {
            let r = li % cb;
            let c = li / cb;
            let gidx = a_off + (col_q + r) + (col_q + c) * lda;
            s_lu_re[c * ib_stride + r] = if r > c { a_re[gidx] } else { F::new(0.0_f32) };
            s_lu_im[c * ib_stride + r] = if r > c { a_im[gidx] } else { F::new(0.0_f32) };
            li += chunk_h;
        }
        sync_cube();

        if tid < ZPTRS_COLS_PER_CTA {
            let lc = pb * ZPTRS_COLS_PER_CTA + tid;
            if lc < rem_p {
                let col_off = a_off + (col_q + cb + lc) * lda;

                // 1. Forward row interchanges for micro-panel col_q..col_q+cb.
                let mut k = 0usize;
                while k < cb {
                    let row_k = col_q + k;
                    let piv = s_ipiv[k] as usize;
                    if piv != row_k {
                        let tr = a_re[col_off + row_k];
                        let ti = a_im[col_off + row_k];
                        a_re[col_off + row_k] = a_re[col_off + piv];
                        a_im[col_off + row_k] = a_im[col_off + piv];
                        a_re[col_off + piv] = tr;
                        a_im[col_off + piv] = ti;
                    }
                    k += 1usize;
                }

                // 2. Unit-lower forward substitution on rows col_q..col_q+cb in local array.
                let mut xr = Array::<F>::new(ib);
                let mut xi = Array::<F>::new(ib);
                let mut r = 0usize;
                while r < cb {
                    let mut vr = a_re[col_off + col_q + r];
                    let mut vi = a_im[col_off + col_q + r];
                    let mut p = 0usize;
                    while p < r {
                        let lr = s_lu_re[p * ib_stride + r];
                        let li = s_lu_im[p * ib_stride + r];
                        let xp_r = xr[p];
                        let xp_i = xi[p];
                        vr -= lr * xp_r - li * xp_i;
                        vi -= lr * xp_i + li * xp_r;
                        p += 1usize;
                    }
                    xr[r] = vr;
                    xi[r] = vi;
                    if r > 0 {
                        a_re[col_off + col_q + r] = vr;
                        a_im[col_off + col_q + r] = vi;
                    }
                    r += 1usize;
                }
            }
        }
    }
}

/// Apply a sequence of row swaps `ipiv[ipiv_off + k_start .. ipiv_off + k_end]` to `ncols`
/// columns of `(a_re, a_im)`, caching chunks of 128 pivots in shared memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlaswp_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &[i32],
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    ncols_u32: u32,
    k_start_u32: u32,
    k_end_u32: u32,
    #[comptime] reverse: bool,
) {
    let tid = UNIT_POS_X as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let ipiv_off = ipiv_off_u32 as usize;
    let ncols = ncols_u32 as usize;
    let k_start = k_start_u32 as usize;
    let k_end = k_end_u32 as usize;

    let mut s_ipiv = Shared::<[u32]>::new_slice(128usize);

    let mut base_col = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize);
    let grid_stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;

    while base_col < ncols {
        let col = base_col + tid;
        let active = col < ncols;
        let base = a_off + col * lda;

        if comptime!(!reverse) {
            let mut ks = k_start;
            while ks < k_end {
                let mut chunk = k_end - ks;
                if chunk > 128usize {
                    chunk = 128usize;
                }
                if tid < chunk {
                    s_ipiv[tid] = ipiv[ipiv_off + ks + tid] as u32;
                }
                sync_cube();
                if active {
                    let mut dk = 0usize;
                    while dk < chunk {
                        let k = ks + dk;
                        let piv = s_ipiv[dk] as usize;
                        if piv != k {
                            let tr = a_re[base + k];
                            let ti = a_im[base + k];
                            a_re[base + k] = a_re[base + piv];
                            a_im[base + k] = a_im[base + piv];
                            a_re[base + piv] = tr;
                            a_im[base + piv] = ti;
                        }
                        dk += 1usize;
                    }
                }
                sync_cube();
                ks += 128usize;
            }
        } else {
            let mut ke = k_end;
            while ke > k_start {
                let mut chunk = ke - k_start;
                if chunk > 128usize {
                    chunk = 128usize;
                }
                let ks = ke - chunk;
                if tid < chunk {
                    s_ipiv[tid] = ipiv[ipiv_off + ks + tid] as u32;
                }
                sync_cube();
                if active {
                    let mut dk = chunk;
                    while dk > 0 {
                        dk -= 1usize;
                        let k = ks + dk;
                        let piv = s_ipiv[dk] as usize;
                        if piv != k {
                            let tr = a_re[base + k];
                            let ti = a_im[base + k];
                            a_re[base + k] = a_re[base + piv];
                            a_im[base + k] = a_im[base + piv];
                            a_re[base + piv] = tr;
                            a_im[base + piv] = ti;
                        }
                    }
                }
                sync_cube();
                ke = ks;
            }
        }
        base_col += grid_stride;
    }
}

/// Single-launch SMEM-cached deferred left-panel row swap kernel: for each column `col < ncols`,
/// computes its panel end `k_start = k_base + ((col / block_size) + 1) * block_size` and applies
/// all subsequent swaps `k_start..k_end` in forward order.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlaswp_left_deferred_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &[i32],
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    ncols_u32: u32,
    block_size_u32: u32,
    k_base_u32: u32,
    k_end_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let ipiv_off = ipiv_off_u32 as usize;
    let ncols = ncols_u32 as usize;
    let block_size = block_size_u32 as usize;
    let k_base = k_base_u32 as usize;
    let k_end = k_end_u32 as usize;

    let mut s_ipiv = Shared::<[u32]>::new_slice(128usize);

    let mut base_col = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize);
    let grid_stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;

    while base_col < ncols {
        let col = base_col + tid;
        let col_k_start = k_base + (col / block_size + 1usize) * block_size;
        let active = col < ncols && col_k_start < k_end;
        let base = a_off + col * lda;
        let wg_k_start = k_base + (base_col / block_size + 1usize) * block_size;

        let mut ks = wg_k_start;
        while ks < k_end {
            let mut chunk = k_end - ks;
            if chunk > 128usize {
                chunk = 128usize;
            }
            if tid < chunk {
                s_ipiv[tid] = ipiv[ipiv_off + ks + tid] as u32;
            }
            sync_cube();
            if active && ks + chunk > col_k_start {
                let mut dk = 0usize;
                if col_k_start > ks {
                    dk = col_k_start - ks;
                }
                while dk < chunk {
                    let k = ks + dk;
                    let piv = s_ipiv[dk] as usize;
                    if piv != k {
                        let tr = a_re[base + k];
                        let ti = a_im[base + k];
                        a_re[base + k] = a_re[base + piv];
                        a_im[base + k] = a_im[base + piv];
                        a_re[base + piv] = tr;
                        a_im[base + piv] = ti;
                    }
                    dk += 1usize;
                }
            }
            sync_cube();
            ks += 128usize;
        }
        base_col += grid_stride;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn zlaswp_submatrix_raw<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    ncols: usize,
    ipiv_dev: RawBuf<'_>,
    ipiv_offset: usize,
    k_start: usize,
    k_end: usize,
    reverse: bool,
) {
    if ncols == 0 || k_start >= k_end {
        return;
    }
    let (cc, cd) = launch_config_1d(ncols);
    unsafe {
        zlaswp_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a_re.as_arg(),
            a_im.as_arg(),
            ipiv_dev.as_arg(),
            a_offset as u32,
            lda as u32,
            ipiv_offset as u32,
            ncols as u32,
            k_start as u32,
            k_end as u32,
            reverse,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn zlaswp_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    ncols: usize,
    ipiv_dev: &DeviceVec<i32>,
    k_start: usize,
    k_end: usize,
    reverse: bool,
) {
    let ipiv_buf = RawBuf::new(ipiv_dev.handle(), ipiv_dev.len());
    zlaswp_submatrix_raw::<F>(
        client, a_re, a_im, a_offset, lda, ncols, ipiv_buf, 0, k_start, k_end, reverse,
    );
}

#[allow(clippy::too_many_arguments)]
fn zlaswp_left_deferred<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    ncols: usize,
    ipiv_dev: RawBuf<'_>,
    ipiv_offset: usize,
    block_size: usize,
    k_base: usize,
    k_end: usize,
) {
    if ncols <= block_size || k_base + block_size >= k_end {
        return;
    }
    let active_cols = ncols.saturating_sub(block_size).min(k_end - k_base);
    if active_cols == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(active_cols);
    unsafe {
        zlaswp_left_deferred_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a_re.as_arg(),
            a_im.as_arg(),
            ipiv_dev.as_arg(),
            a_offset as u32,
            lda as u32,
            ipiv_offset as u32,
            active_cols as u32,
            block_size as u32,
            k_base as u32,
            k_end as u32,
        );
    }
}

/// All-in-SMEM single-CTA complex LU factorization with partial pivoting (`P A = L U`) in-place
/// for `m <= max_dim, n <= max_dim` (`max_dim = 64` in `f32` -> `33.3 KB` SMEM with
/// `CubeDim(64, 4)`; `max_dim = 32` in `f64` -> `16.9 KB` SMEM with `CubeDim(32, 8)`).
///
/// Uses warp-level `plane_max`/`plane_min` (`izamax`), parallel row swaps in SMEM, and a fused
/// 256-thread column scale + rank-1 update with zero intermediate global memory traffic.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn zgetrf_smem_impl<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &mut [i32],
    info: &mut [u32],
    a_off: usize,
    lda: usize,
    ipiv_off: usize,
    m: usize,
    n: usize,
    row_base: usize,
    global_col_base: usize,
    #[comptime] max_dim: usize,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let ny = CUBE_DIM_Y as usize;
    let stride = comptime!(max_dim + 1usize);
    let num_row_warps = comptime!(max_dim / 32usize);

    let mut s_re = Shared::<[F]>::new_slice(comptime!(max_dim * (max_dim + 1usize)));
    let mut s_im = Shared::<[F]>::new_slice(comptime!(max_dim * (max_dim + 1usize)));
    let mut s_v = Shared::<[F]>::new_slice(num_row_warps);
    let mut s_i = Shared::<[u32]>::new_slice(num_row_warps);
    let mut s_inv_r = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_i = Shared::<[F]>::new_slice(1usize);
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    if tx == 0 && ty == 0 {
        s_fail[0] = 0u32;
    }

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let neg_one = F::new(-1.0_f32);
    let m_u32 = m as u32;
    let k_dim = if m < n { m } else { n };

    // 1. Coalesced load of m x n block into s_re/s_im[c * stride + r] + initial col-0 izamax.
    let mut val0 = neg_one;
    let mut idx0 = m_u32;
    if tx < m {
        let mut c = ty;
        while c < n {
            let g = a_off + tx + c * lda;
            let ar = a_re[g];
            let ai = a_im[g];
            s_re[c * stride + tx] = ar;
            s_im[c * stride + tx] = ai;
            if c == 0usize {
                val0 = F::abs(ar) + F::abs(ai);
                idx0 = tx as u32;
            }
            c += ny;
        }
    }
    if ty == 0 && k_dim > 0usize {
        let wmax0 = plane_max(val0);
        let cand0 = if val0 == wmax0 { idx0 } else { m_u32 };
        let widx0 = plane_min(cand0);
        if (tx & 31usize) == 0 {
            let w = tx >> 5usize;
            s_v[w] = wmax0;
            s_i[w] = widx0;
        }
    }
    sync_cube();

    let mut k = 0usize;
    while k < k_dim {
        // 2. Cross-warp pivot reduction (already computed for column k).
        let mut max_v = s_v[0];
        let mut piv_u = s_i[0];
        if comptime!(num_row_warps > 1usize) {
            let v1 = s_v[1];
            let i1 = s_i[1];
            if v1 > max_v || (v1 == max_v && i1 < piv_u) {
                max_v = v1;
                piv_u = i1;
            }
        }
        let piv = if piv_u < m_u32 { piv_u as usize } else { k };

        // 3. Record ipiv/info, compute 1/pivot before swap, and swap row k <-> piv in SMEM.
        if tx == 0 && ty == 0 {
            ipiv[ipiv_off + row_base + k] = (row_base + piv) as i32;
            if max_v <= zero {
                if s_fail[0] == 0u32 {
                    s_fail[0] = (global_col_base + row_base + k + 1usize) as u32;
                }
                s_inv_r[0] = zero;
                s_inv_i[0] = zero;
            }
        }
        if ty == 0 && tx == k && max_v > zero {
            let pr = s_re[k * stride + piv];
            let pi = s_im[k * stride + piv];
            s_inv_r[0] = cdiv_re::<F>(one, zero, pr, pi);
            s_inv_i[0] = cdiv_im::<F>(one, zero, pr, pi);
        }
        if piv != k && ty == 0 && tx < n {
            let c_off = tx * stride;
            let tr = s_re[c_off + k];
            let ti = s_im[c_off + k];
            s_re[c_off + k] = s_re[c_off + piv];
            s_im[c_off + k] = s_im[c_off + piv];
            s_re[c_off + piv] = tr;
            s_im[c_off + piv] = ti;
        }
        sync_cube();

        // 4. Fused column scale + 256-thread rank-1 update + pipelined col-(k+1) izamax.
        let next_k = k + 1usize;
        let has_next = next_k < k_dim;
        let mut next_val = neg_one;
        let mut next_idx = m_u32;

        if max_v > zero && tx > k && tx < m {
            let inv_r = s_inv_r[0];
            let inv_i = s_inv_i[0];
            let ar = s_re[k * stride + tx];
            let ai = s_im[k * stride + tx];
            let lr = fma(ar, inv_r, -ai * inv_i);
            let li = fma(ar, inv_i, ai * inv_r);
            if ty == 0 {
                s_re[k * stride + tx] = lr;
                s_im[k * stride + tx] = li;
            }
            let mut c = next_k + ty;
            if ty == 0 && has_next {
                let c0_off = next_k * stride;
                let u0r = s_re[c0_off + k];
                let u0i = s_im[c0_off + k];
                let n0r = fma(-lr, u0r, fma(li, u0i, s_re[c0_off + tx]));
                let n0i = fma(-lr, u0i, fma(-li, u0r, s_im[c0_off + tx]));
                s_re[c0_off + tx] = n0r;
                s_im[c0_off + tx] = n0i;
                next_val = F::abs(n0r) + F::abs(n0i);
                next_idx = tx as u32;
                c += ny;
            }
            while c < n {
                let c_off = c * stride;
                let ur = s_re[c_off + k];
                let ui = s_im[c_off + k];
                s_re[c_off + tx] = fma(-lr, ur, fma(li, ui, s_re[c_off + tx]));
                s_im[c_off + tx] = fma(-lr, ui, fma(-li, ur, s_im[c_off + tx]));
                c += ny;
            }
        } else if ty == 0 && has_next && tx > k && tx < m {
            let c0_off = next_k * stride;
            next_val = F::abs(s_re[c0_off + tx]) + F::abs(s_im[c0_off + tx]);
            next_idx = tx as u32;
        }
        if has_next && ty == 0 {
            let wmax = plane_max(next_val);
            let cand = if next_val == wmax { next_idx } else { m_u32 };
            let widx = plane_min(cand);
            if (tx & 31usize) == 0 {
                let w = tx >> 5usize;
                s_v[w] = wmax;
                s_i[w] = widx;
            }
        }
        sync_cube();
        k += 1usize;
    }

    if tx == 0 && ty == 0 && s_fail[0] != 0u32 && info[0] == 0u32 {
        info[0] = s_fail[0];
    }

    // 5. Coalesced store of factored m x n block back to global memory.
    if tx < m {
        let mut c = ty;
        while c < n {
            let g = a_off + tx + c * lda;
            a_re[g] = s_re[c * stride + tx];
            a_im[g] = s_im[c * stride + tx];
            c += ny;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgetrf_smem_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &mut [i32],
    info: &mut [u32],
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    m_u32: u32,
    n_u32: u32,
    row_base_u32: u32,
    global_col_base_u32: u32,
    #[comptime] max_dim: usize,
) {
    zgetrf_smem_impl::<F>(
        a_re,
        a_im,
        ipiv,
        info,
        a_off_u32 as usize,
        lda_u32 as usize,
        ipiv_off_u32 as usize,
        m_u32 as usize,
        n_u32 as usize,
        row_base_u32 as usize,
        global_col_base_u32 as usize,
        max_dim,
    );
}

/// Pipelined 2-barrier single-CTA SMEM tall-skinny complex LU panel (`m_rem <= max_m`,
/// `jb <= max_jb`, `CubeDim::new_1d(num_warps * 32)`).
///
/// Loads the entire `m_rem x jb` panel into padded column-major SMEM (`(max_m + 1) * max_jb`),
/// pipelines column `k + 1` warp `izamax` directly onto the column `k` rank-1 update (only 2
/// CTA barriers per column), uses parallel `jb`-way row swaps, and avoids intermediate global
/// memory traffic.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn zgetf2_smem_panel_impl<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &mut [i32],
    info: &mut [u32],
    a_off: usize,
    lda: usize,
    ipiv_off: usize,
    m_rem: usize,
    jb: usize,
    j0: usize,
    global_col_base: usize,
    #[comptime] max_m: usize,
    #[comptime] max_jb: usize,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let stride = comptime!(max_m + 1usize);
    let block_dim = comptime!(num_warps * 32usize);
    let m_rem_u32 = m_rem as u32;
    let j0_u32 = j0 as u32;
    let global_col_base_u32 = global_col_base as u32;

    let mut s_re = Shared::<[F]>::new_slice(comptime!(max_jb * (max_m + 1usize)));
    let mut s_im = Shared::<[F]>::new_slice(comptime!(max_jb * (max_m + 1usize)));
    let mut s_mag = Shared::<[F]>::new_slice(num_warps);
    let mut s_idx = Shared::<[u32]>::new_slice(num_warps);
    let mut s_inv_r = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_i = Shared::<[F]>::new_slice(1usize);
    let mut s_fail = Shared::<[u32]>::new_slice(1usize);

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);
    let neg_one = F::new(-1.0_f32);

    if tid == 0 {
        s_fail[0] = 0u32;
    }

    // 1. Coalesced load of m_rem x jb panel into SMEM + initial col-0 izamax reduction.
    let mut my_mag = neg_one;
    let mut my_r = m_rem_u32;
    let mut r_ld = tid;
    while r_ld < m_rem {
        let g0 = a_off + r_ld;
        let ar0 = a_re[g0];
        let ai0 = a_im[g0];
        s_re[r_ld] = ar0;
        s_im[r_ld] = ai0;
        let mag0 = F::abs(ar0) + F::abs(ai0);
        if mag0 > my_mag || (mag0 == my_mag && (r_ld as u32) < my_r) {
            my_mag = mag0;
            my_r = r_ld as u32;
        }
        let mut c = 1usize;
        while c < jb {
            let g = g0 + c * lda;
            s_re[c * stride + r_ld] = a_re[g];
            s_im[c * stride + r_ld] = a_im[g];
            c += 1usize;
        }
        r_ld += block_dim;
    }
    let wmax0 = plane_max(my_mag);
    let cand0 = if my_mag == wmax0 { my_r } else { m_rem_u32 };
    let widx0 = plane_min(cand0);
    if lane == 0 {
        s_mag[warp] = wmax0;
        s_idx[warp] = widx0;
    }
    sync_cube();

    // 2. Column-by-column partial-pivoting LU in SMEM (2 barriers per column).
    let mut k = 0usize;
    while k < jb {
        // 2a. Cross-warp pivot reduction (already computed for column k).
        let mut max_v = s_mag[0];
        let mut piv_u = s_idx[0];
        let mut w = 1usize;
        while w < num_warps {
            let wv = s_mag[w];
            let wi = s_idx[w];
            if wv > max_v || (wv == max_v && wi < piv_u) {
                max_v = wv;
                piv_u = wi;
            }
            w += 1usize;
        }
        let piv = if piv_u < m_rem_u32 { piv_u as usize } else { k };

        // 2b. Record ipiv/info, compute 1/pivot before swap, and parallel row swap k <-> piv.
        if tid == 0 {
            ipiv[ipiv_off + j0 + k] = (j0_u32 + (piv as u32)) as i32;
            if max_v <= zero {
                if s_fail[0] == 0u32 {
                    s_fail[0] = global_col_base_u32 + j0_u32 + (k as u32) + 1u32;
                }
                s_inv_r[0] = zero;
                s_inv_i[0] = zero;
            }
        }
        if tid == k && max_v > zero {
            let pr = s_re[k * stride + piv];
            let pi = s_im[k * stride + piv];
            s_inv_r[0] = cdiv_re::<F>(one, zero, pr, pi);
            s_inv_i[0] = cdiv_im::<F>(one, zero, pr, pi);
        }
        if piv != k && tid < jb {
            let c_off = tid * stride;
            let tr = s_re[c_off + k];
            let ti = s_im[c_off + k];
            s_re[c_off + k] = s_re[c_off + piv];
            s_im[c_off + k] = s_im[c_off + piv];
            s_re[c_off + piv] = tr;
            s_im[c_off + piv] = ti;
        }
        sync_cube();

        // 2c. Fused column scale + rank-1 update + pipelined col-(k+1) izamax.
        let inv_r = s_inv_r[0];
        let inv_i = s_inv_i[0];
        let next_k = k + 1usize;
        let has_next = next_k < jb;
        let mut next_mag = neg_one;
        let mut next_r = m_rem_u32;

        let mut r = tid;
        while r < m_rem {
            if r > k {
                if max_v > zero {
                    let ar = s_re[k * stride + r];
                    let ai = s_im[k * stride + r];
                    let lr = fma(ar, inv_r, -ai * inv_i);
                    let li = fma(ar, inv_i, ai * inv_r);
                    s_re[k * stride + r] = lr;
                    s_im[k * stride + r] = li;

                    if has_next {
                        let c0_off = next_k * stride;
                        let u0r = s_re[c0_off + k];
                        let u0i = s_im[c0_off + k];
                        let n0r = fma(-lr, u0r, fma(li, u0i, s_re[c0_off + r]));
                        let n0i = fma(-lr, u0i, fma(-li, u0r, s_im[c0_off + r]));
                        s_re[c0_off + r] = n0r;
                        s_im[c0_off + r] = n0i;
                        let mag = F::abs(n0r) + F::abs(n0i);
                        if mag > next_mag || (mag == next_mag && (r as u32) < next_r) {
                            next_mag = mag;
                            next_r = r as u32;
                        }
                        let mut c = next_k + 1usize;
                        while c < jb {
                            let c_off = c * stride;
                            let ur = s_re[c_off + k];
                            let ui = s_im[c_off + k];
                            s_re[c_off + r] = fma(-lr, ur, fma(li, ui, s_re[c_off + r]));
                            s_im[c_off + r] = fma(-lr, ui, fma(-li, ur, s_im[c_off + r]));
                            c += 1usize;
                        }
                    }
                } else if has_next {
                    let c0_off = next_k * stride;
                    let mag = F::abs(s_re[c0_off + r]) + F::abs(s_im[c0_off + r]);
                    if mag > next_mag || (mag == next_mag && (r as u32) < next_r) {
                        next_mag = mag;
                        next_r = r as u32;
                    }
                }
            }
            r += block_dim;
        }
        if has_next {
            let wmax = plane_max(next_mag);
            let cand = if next_mag == wmax { next_r } else { m_rem_u32 };
            let widx = plane_min(cand);
            if lane == 0 {
                s_mag[warp] = wmax;
                s_idx[warp] = widx;
            }
            sync_cube();
        }
        k += 1usize;
    }

    if tid == 0 && s_fail[0] != 0u32 && info[0] == 0u32 {
        info[0] = s_fail[0];
    }

    // 3. Coalesced store of factored m_rem x jb panel back to global memory.
    let mut r_st = tid;
    while r_st < m_rem {
        let g0 = a_off + r_st;
        let mut c = 0usize;
        while c < jb {
            let g = g0 + c * lda;
            a_re[g] = s_re[c * stride + r_st];
            a_im[g] = s_im[c * stride + r_st];
            c += 1usize;
        }
        r_st += block_dim;
    }
}

/// Pipelined 2-barrier SMEM single-CTA tall-skinny complex LU panel kernel.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgetf2_smem_panel_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &mut [i32],
    info: &mut [u32],
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    m_rem_u32: u32,
    jb_u32: u32,
    j0_u32: u32,
    global_col_base_u32: u32,
    #[comptime] max_m: usize,
    #[comptime] max_jb: usize,
    #[comptime] num_warps: usize,
) {
    zgetf2_smem_panel_impl::<F>(
        a_re,
        a_im,
        ipiv,
        info,
        a_off_u32 as usize,
        lda_u32 as usize,
        ipiv_off_u32 as usize,
        m_rem_u32 as usize,
        jb_u32 as usize,
        j0_u32 as usize,
        global_col_base_u32 as usize,
        max_m,
        max_jb,
        num_warps,
    );
}

/// Register-resident single-CTA complex LU panel (`m_rem <= num_warps * 32`, `jb <= max_jb`,
/// `CubeDim::new_1d(num_warps * 32)`): each thread holds 1 row across all `jb` columns in
/// registers, using `< 1 KB` SMEM and 2 barriers per column with zero intermediate global traffic.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
pub(crate) fn zgetf2_reg_panel_impl<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &mut [i32],
    info: &mut [u32],
    a_off: usize,
    lda: usize,
    ipiv_off: usize,
    m_rem: usize,
    jb: usize,
    j0: usize,
    global_col_base: usize,
    #[comptime] num_warps: usize,
    #[comptime] max_jb: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let m_rem_u32 = m_rem as u32;
    let j0_u32 = j0 as u32;
    let global_col_base_u32 = global_col_base as u32;

    let mut s_mag = Shared::<[F]>::new_slice(num_warps);
    let mut s_idx = Shared::<[u32]>::new_slice(num_warps);
    let mut s_piv_r = Shared::<[F]>::new_slice(max_jb);
    let mut s_piv_i = Shared::<[F]>::new_slice(max_jb);
    let mut s_rowk_r = Shared::<[F]>::new_slice(max_jb);
    let mut s_rowk_i = Shared::<[F]>::new_slice(max_jb);
    let mut s_inv_r = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_i = Shared::<[F]>::new_slice(1usize);

    let zero = F::new(0.0_f32);
    let one = F::new(1.0_f32);

    let mut vr = Array::<F>::new(max_jb);
    let mut vi = Array::<F>::new(max_jb);

    // 1. Coalesced load of m_rem x jb panel into per-thread registers (1 row per thread).
    #[unroll]
    for c in 0..max_jb {
        if tid < m_rem && c < jb {
            let g = a_off + tid + c * lda;
            vr[c] = a_re[g];
            vi[c] = a_im[g];
        } else {
            vr[c] = zero;
            vi[c] = zero;
        }
    }

    // 2. Column-by-column partial-pivoting LU in registers (2 barriers per column).
    // Keep outer `k` as a compact `while` loop while indexing `vr`/`vi` exclusively with
    // compile-time constants `c in 0..max_jb` so LLVM promotes `vr`/`vi` to pure registers
    // with zero local-memory spills and fast JIT compilation.
    let mut k = 0usize;
    while k < jb {
        // 2a. Extract column k from registers + warp-parallel izamax over rows k..m_rem.
        let mut ar_k = zero;
        let mut ai_k = zero;
        #[unroll]
        for c in 0..max_jb {
            if c == k {
                ar_k = vr[c];
                ai_k = vi[c];
            }
        }
        let mut my_mag = F::new(-1.0_f32);
        let mut my_r = m_rem_u32;
        if tid >= k && tid < m_rem {
            my_mag = F::abs(ar_k) + F::abs(ai_k);
            my_r = tid as u32;
        }
        let wmax = plane_max(my_mag);
        let cand_r = if my_mag == wmax { my_r } else { m_rem_u32 };
        let widx = plane_min(cand_r);
        if lane == 0 {
            s_mag[warp] = wmax;
            s_idx[warp] = widx;
        }
        sync_cube();

        let mut max_v = s_mag[0];
        let mut piv_u = s_idx[0];
        let mut w = 1usize;
        while w < num_warps {
            let wv = s_mag[w];
            let wi = s_idx[w];
            if wv > max_v || (wv == max_v && wi < piv_u) {
                max_v = wv;
                piv_u = wi;
            }
            w += 1usize;
        }
        let piv = if piv_u < m_rem_u32 { piv_u as usize } else { k };

        // 2b. Record ipiv/info, broadcast pivot row + 1/pivot, and stage row k for swap.
        if tid == 0 {
            ipiv[ipiv_off + j0 + k] = (j0_u32 + (piv as u32)) as i32;
            if max_v <= zero {
                if info[0] == 0u32 {
                    info[0] = global_col_base_u32 + j0_u32 + (k as u32) + 1u32;
                }
                s_inv_r[0] = zero;
                s_inv_i[0] = zero;
            }
        }
        if tid == piv {
            if max_v > zero {
                s_inv_r[0] = cdiv_re::<F>(one, zero, ar_k, ai_k);
                s_inv_i[0] = cdiv_im::<F>(one, zero, ar_k, ai_k);
            }
            #[unroll]
            for c in 0..max_jb {
                if c < jb {
                    s_piv_r[c] = vr[c];
                    s_piv_i[c] = vi[c];
                }
            }
        }
        if piv != k && tid == k {
            #[unroll]
            for c in 0..max_jb {
                if c < jb {
                    s_rowk_r[c] = vr[c];
                    s_rowk_i[c] = vi[c];
                }
            }
        }
        sync_cube();

        // 2c. Complete row swap k <-> piv in registers.
        if piv != k {
            if tid == k {
                #[unroll]
                for c in 0..max_jb {
                    if c < jb {
                        vr[c] = s_piv_r[c];
                        vi[c] = s_piv_i[c];
                    }
                }
            } else if tid == piv {
                #[unroll]
                for c in 0..max_jb {
                    if c < jb {
                        vr[c] = s_rowk_r[c];
                        vi[c] = s_rowk_i[c];
                    }
                }
                ar_k = s_rowk_r[k];
                ai_k = s_rowk_i[k];
            }
        }

        // 2d. Fused column scale + rank-1 update in registers for all rows tid > k.
        if max_v > zero && tid > k && tid < m_rem {
            let inv_r = s_inv_r[0];
            let inv_i = s_inv_i[0];
            let lr = fma(ar_k, inv_r, -ai_k * inv_i);
            let li = fma(ar_k, inv_i, ai_k * inv_r);

            #[unroll]
            for c in 0..max_jb {
                if c == k {
                    vr[c] = lr;
                    vi[c] = li;
                } else if c > k && c < jb {
                    let ur = s_piv_r[c];
                    let ui = s_piv_i[c];
                    vr[c] = fma(-lr, ur, fma(li, ui, vr[c]));
                    vi[c] = fma(-lr, ui, fma(-li, ur, vi[c]));
                }
            }
        }
        k += 1usize;
    }

    // 3. Coalesced store of factored m_rem x jb panel back to global memory.
    #[unroll]
    for c in 0..max_jb {
        if tid < m_rem && c < jb {
            let g = a_off + tid + c * lda;
            a_re[g] = vr[c];
            a_im[g] = vi[c];
        }
    }
}

/// Register-resident single-CTA tall-skinny complex LU panel kernel (`m_rem <= num_warps * 32`,
/// `jb <= max_jb`, `CubeDim::new_1d(num_warps * 32)`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgetf2_reg_panel_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    ipiv: &mut [i32],
    info: &mut [u32],
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    m_rem_u32: u32,
    jb_u32: u32,
    j0_u32: u32,
    global_col_base_u32: u32,
    #[comptime] num_warps: usize,
    #[comptime] max_jb: usize,
) {
    zgetf2_reg_panel_impl::<F>(
        a_re,
        a_im,
        ipiv,
        info,
        a_off_u32 as usize,
        lda_u32 as usize,
        ipiv_off_u32 as usize,
        m_rem_u32 as usize,
        jb_u32 as usize,
        j0_u32 as usize,
        global_col_base_u32 as usize,
        num_warps,
        max_jb,
    );
}

/// Zero-sync two-level blocked complex LU factorization (`m x n` submatrix) with Multi-CTA
/// Complex Tournament Pivoting (`CALU`) for tall panels and deferred left row swaps.
///
/// Writes 0-based pivot row indices into `ipiv_dev[ipiv_offset .. ipiv_offset + min(m, n)]`
/// and the first 1-based singular column (plus `global_col_base`) into `info_dev[0]` with zero
/// host-device synchronization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgetrf_submatrix_device_status<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    ipiv_dev: RawBuf<'_>,
    ipiv_offset: usize,
    info_dev: RawBuf<'_>,
    global_col_base: usize,
) {
    let k_min = m.min(n);
    if k_min == 0 {
        return;
    }
    let c_one = Complex::one();
    let c_neg_one = Complex::from_real(-F::one());
    let elem_bytes = core::mem::size_of::<F>();
    let hw = &client.properties().hardware;
    let max_smem = hw.max_shared_memory_size;
    let (use_plane, num_warps) = plane_reduce_params(client);

    // All-in-SMEM single-CTA fast path for small square/rectangular blocks:
    // 64x64 in f32 (33.3 KB SMEM), 32x32 in f64 (16.9 KB SMEM).
    let smem_direct_dim = if elem_bytes == 4 { 64usize } else { 32usize };
    let can_smem_direct =
        use_plane && 2 * smem_direct_dim * (smem_direct_dim + 1) * elem_bytes + 256 <= max_smem;
    if can_smem_direct && m <= smem_direct_dim && n <= smem_direct_dim {
        let cd = if smem_direct_dim == 64 {
            CubeDim::new_2d(64, 4)
        } else {
            CubeDim::new_2d(32, 8)
        };
        unsafe {
            zgetrf_smem_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                cd,
                a_re.as_arg(),
                a_im.as_arg(),
                ipiv_dev.as_arg(),
                info_dev.as_arg(),
                a_offset as u32,
                lda as u32,
                ipiv_offset as u32,
                m as u32,
                n as u32,
                0u32,
                global_col_base as u32,
                smem_direct_dim,
            );
        }
        return;
    }

    // Choose coalesced TRSM tile height fitting comfortably within hardware SMEM limits.
    let calu_chunk_h = if elem_bytes == 8 && max_smem < 24_576 {
        32usize
    } else {
        64usize
    };

    let can_reg_256 = use_plane && num_warps == 8;
    let can_reg_512 = can_reg_256 && hw.max_units_per_cube >= 512 && hw.max_cube_dim.0 >= 512;
    let can_smem_176 = can_reg_256 && max_smem >= 46_080;
    let can_smem_368 = can_reg_256 && elem_bytes == 4 && max_smem >= 48_128;

    // Keep inner micro-panel width at ZGETRF_IB (16) so multi-CTA CALU launches up to 16 parallel
    // leaf blocks and keeps single-CTA candidate merge lightweight on large panels (m >= 2048).
    let inner_ib = ZGETRF_IB;
    let calu_max_blocks = ZCALU_MAX_BLOCKS;

    // For f32 fronts with m <= 176, macro_nb = 32 runs each macro-panel in 1 single
    // 2-barrier SMEM launch (followed by multi-SM laswp+trsm+gemm and SMEM 64x64 tail finish).
    // For f32 512..=2048, macro_nb = 128 matches the single-launch 128-row fused TRSM panel
    // and hits 4M vec4 GEMM on trailing updates while halving intra-panel scalar GEMM work.
    let macro_nb = if elem_bytes == 4 && can_smem_176 && m <= 176 {
        32usize
    } else if elem_bytes == 4 && k_min > 2048 {
        256usize
    } else if k_min >= 256 {
        128usize
    } else if k_min >= 64 {
        64usize
    } else {
        inner_ib
    };

    // Preallocate tiny CALU candidate scratch once if any panel qualifies for multi-CTA CALU.
    let cand_ld = calu_max_blocks * inner_ib;
    let calu_scratch = if m >= ZCALU_MIN_M {
        let cand_re = DeviceVec::<F>::uninit(client, cand_ld * inner_ib);
        let cand_im = DeviceVec::<F>::uninit(client, cand_ld * inner_ib);
        let cand_rows = DeviceVec::<u32>::uninit(client, cand_ld);
        Some((cand_re, cand_im, cand_rows))
    } else {
        None
    };

    let mut deferred_ncols = k_min;
    let mut j = 0usize;
    while j < k_min {
        let m_panel = m - j;
        let n_panel = n - j;
        // Finish trailing <= 64x64 (f32) / <= 32x32 (f64) corner in 1 all-in-SMEM launch.
        if can_smem_direct && m_panel <= smem_direct_dim && n_panel <= smem_direct_dim {
            let cd = if smem_direct_dim == 64 {
                CubeDim::new_2d(64, 4)
            } else {
                CubeDim::new_2d(32, 8)
            };
            unsafe {
                zgetrf_smem_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    cd,
                    a_re.as_arg(),
                    a_im.as_arg(),
                    ipiv_dev.as_arg(),
                    info_dev.as_arg(),
                    (a_offset + j + j * lda) as u32,
                    lda as u32,
                    ipiv_offset as u32,
                    m_panel as u32,
                    n_panel as u32,
                    j as u32,
                    global_col_base as u32,
                    smem_direct_dim,
                );
            }
            // Columns j..k_min already received all swaps j..k_min; only columns 0..j need
            // deferred inter-macro-panel swaps (zlaswp_left_deferred skips the last macro_nb cols).
            deferred_ncols = j + macro_nb;
            break;
        }

        let jb = (k_min - j).min(macro_nb);

        if elem_bytes == 4 && can_smem_176 && m_panel <= 176 && jb <= 32 {
            unsafe {
                zgetf2_smem_panel_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(192),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    ipiv_dev.as_arg(),
                    info_dev.as_arg(),
                    (a_offset + j + j * lda) as u32,
                    lda as u32,
                    ipiv_offset as u32,
                    m_panel as u32,
                    jb as u32,
                    j as u32,
                    global_col_base as u32,
                    176usize,
                    32usize,
                    6usize,
                );
            }
        } else {
            // Factor the macro-panel A[j..m, j..j+jb] using inner_ib micro-panels (32 f32 / 16 f64).
            let mut jj = 0usize;
            while jj < jb {
                let k_cur = j + jj;
                let m_rem = m - k_cur;
                let ib = (jb - jj).min(inner_ib);
                let panel_rem = jb - (jj + ib);
                let m_sub = m - (k_cur + ib);

                if let Some((cand_re, cand_im, cand_rows)) = calu_scratch.as_ref()
                    && m_rem >= ZCALU_MIN_M
                    && ib >= 8
                {
                    let rows_per_blk = if inner_ib == 32 { 128usize } else { 64usize };
                    let num_blocks = (m_rem / rows_per_blk).clamp(2, calu_max_blocks);
                    let n_cand = num_blocks * ib;
                    unsafe {
                        zcalu_local_lu_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(num_blocks as u32, 1, 1),
                            CubeDim::new_1d(ZCALU_LOCAL_THREADS as u32),
                            a_re.as_arg(),
                            a_im.as_arg(),
                            cand_re.as_arg(),
                            cand_im.as_arg(),
                            cand_rows.as_arg(),
                            a_offset as u32,
                            m as u32,
                            lda as u32,
                            k_cur as u32,
                            ib as u32,
                            num_blocks as u32,
                            cand_ld as u32,
                            inner_ib,
                            use_plane,
                            num_warps,
                        );
                        zcalu_reduce_lu_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            a_re.as_arg(),
                            a_im.as_arg(),
                            cand_re.as_arg(),
                            cand_im.as_arg(),
                            cand_rows.as_arg(),
                            ipiv_dev.as_arg(),
                            info_dev.as_arg(),
                            a_offset as u32,
                            lda as u32,
                            ipiv_offset as u32,
                            k_cur as u32,
                            ib as u32,
                            n_cand as u32,
                            cand_ld as u32,
                            global_col_base as u32,
                            inner_ib,
                            use_plane,
                            num_warps,
                        );
                    }
                    let trsm_blocks = m_sub.div_ceil(calu_chunk_h);
                    let ptrs_blocks = panel_rem.div_ceil(ZPTRS_COLS_PER_CTA);
                    let total_blocks = trsm_blocks + ptrs_blocks;
                    if total_blocks > 0 {
                        unsafe {
                            zcalu_trsm_and_laswp_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(total_blocks as u32, 1, 1),
                                CubeDim::new_1d(calu_chunk_h as u32),
                                a_re.as_arg(),
                                a_im.as_arg(),
                                ipiv_dev.as_arg(),
                                a_offset as u32,
                                m as u32,
                                lda as u32,
                                ipiv_offset as u32,
                                k_cur as u32,
                                ib as u32,
                                panel_rem as u32,
                                trsm_blocks as u32,
                                inner_ib,
                                calu_chunk_h,
                            );
                        }
                    }
                } else {
                    if can_smem_176 && m_rem <= 176 && (ib <= 16 || (elem_bytes == 4 && ib <= 32)) {
                        let smem_ib = if ib <= 16 { 16usize } else { 32usize };
                        unsafe {
                            zgetf2_smem_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(1, 1, 1),
                                CubeDim::new_1d(192),
                                a_re.as_arg(),
                                a_im.as_arg(),
                                ipiv_dev.as_arg(),
                                info_dev.as_arg(),
                                (a_offset + k_cur + k_cur * lda) as u32,
                                lda as u32,
                                ipiv_offset as u32,
                                m_rem as u32,
                                ib as u32,
                                k_cur as u32,
                                global_col_base as u32,
                                176usize,
                                smem_ib,
                                6usize,
                            );
                        }
                    } else if can_smem_368 && m_rem <= 368 && ib <= 16 {
                        unsafe {
                            zgetf2_smem_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(1, 1, 1),
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                a_re.as_arg(),
                                a_im.as_arg(),
                                ipiv_dev.as_arg(),
                                info_dev.as_arg(),
                                (a_offset + k_cur + k_cur * lda) as u32,
                                lda as u32,
                                ipiv_offset as u32,
                                m_rem as u32,
                                ib as u32,
                                k_cur as u32,
                                global_col_base as u32,
                                368usize,
                                16usize,
                                8usize,
                            );
                        }
                    } else if can_reg_256 && m_rem <= 256 && ib <= inner_ib {
                        unsafe {
                            zgetf2_reg_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(1, 1, 1),
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                a_re.as_arg(),
                                a_im.as_arg(),
                                ipiv_dev.as_arg(),
                                info_dev.as_arg(),
                                (a_offset + k_cur + k_cur * lda) as u32,
                                lda as u32,
                                ipiv_offset as u32,
                                m_rem as u32,
                                ib as u32,
                                k_cur as u32,
                                global_col_base as u32,
                                8usize,
                                inner_ib,
                            );
                        }
                    } else if can_reg_512 && m_rem <= 512 && ib <= inner_ib {
                        unsafe {
                            zgetf2_reg_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(1, 1, 1),
                                CubeDim::new_1d(512),
                                a_re.as_arg(),
                                a_im.as_arg(),
                                ipiv_dev.as_arg(),
                                info_dev.as_arg(),
                                (a_offset + k_cur + k_cur * lda) as u32,
                                lda as u32,
                                ipiv_offset as u32,
                                m_rem as u32,
                                ib as u32,
                                k_cur as u32,
                                global_col_base as u32,
                                16usize,
                                inner_ib,
                            );
                        }
                    } else {
                        unsafe {
                            zgetf2_panel_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(1, 1, 1),
                                CubeDim::new_1d(WORKGROUP_SIZE),
                                a_re.as_arg(),
                                a_im.as_arg(),
                                ipiv_dev.as_arg(),
                                info_dev.as_arg(),
                                (a_offset + k_cur + k_cur * lda) as u32,
                                lda as u32,
                                ipiv_offset as u32,
                                m_rem as u32,
                                ib as u32,
                                k_cur as u32,
                                global_col_base as u32,
                                use_plane,
                                num_warps,
                            );
                        }
                    }
                    if panel_rem > 0 {
                        let ptrs_blocks = panel_rem.div_ceil(ZPTRS_COLS_PER_CTA);
                        unsafe {
                            zcalu_trsm_and_laswp_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(ptrs_blocks as u32, 1, 1),
                                CubeDim::new_1d(calu_chunk_h as u32),
                                a_re.as_arg(),
                                a_im.as_arg(),
                                ipiv_dev.as_arg(),
                                a_offset as u32,
                                m as u32,
                                lda as u32,
                                ipiv_offset as u32,
                                k_cur as u32,
                                ib as u32,
                                panel_rem as u32,
                                0u32,
                                inner_ib,
                                calu_chunk_h,
                            );
                        }
                    }
                }

                // Schur complement inside the macro-panel: A22 -= L21 * U12.
                if panel_rem > 0 && m_sub > 0 {
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        m_sub,
                        panel_rem,
                        ib,
                        c_neg_one,
                        a_re,
                        a_im,
                        a_offset + (k_cur + ib) + k_cur * lda,
                        lda,
                        a_re,
                        a_im,
                        a_offset + k_cur + (k_cur + ib) * lda,
                        lda,
                        c_one,
                        a_re,
                        a_im,
                        a_offset + (k_cur + ib) + (k_cur + ib) * lda,
                        lda,
                    );
                }
                jj += ib;
            }

            // Complete intra-macro-panel left swaps across columns j..j+jb in 1 single launch
            // before reading L[:, j..j+jb] for the trailing TRSM + GEMM.
            if jb > inner_ib {
                zlaswp_left_deferred::<F>(
                    client,
                    a_re,
                    a_im,
                    a_offset + j * lda,
                    lda,
                    jb,
                    ipiv_dev,
                    ipiv_offset,
                    inner_ib,
                    j,
                    j + jb,
                );
            }
        }

        // Apply macro-panel pivots to trailing right columns j+jb..n, solve U12, update A22.
        let n_rem = n - (j + jb);
        if n_rem > 0 {
            zlaswp_submatrix_raw::<F>(
                client,
                a_re,
                a_im,
                a_offset + (j + jb) * lda,
                lda,
                n_rem,
                ipiv_dev,
                ipiv_offset,
                j,
                j + jb,
                false,
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::NoTrans,
                Diag::Unit,
                jb,
                n_rem,
                c_one,
                a_re,
                a_im,
                a_offset + j + j * lda,
                lda,
                a_re,
                a_im,
                a_offset + j + (j + jb) * lda,
                lda,
            );
            let m_trail = m - (j + jb);
            if m_trail > 0 {
                zgemm_submatrix(
                    client,
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    m_trail,
                    n_rem,
                    jb,
                    c_neg_one,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + j * lda,
                    lda,
                    a_re,
                    a_im,
                    a_offset + j + (j + jb) * lda,
                    lda,
                    c_one,
                    a_re,
                    a_im,
                    a_offset + (j + jb) + (j + jb) * lda,
                    lda,
                );
            }
        }
        j += jb;
    }

    // Apply all deferred inter-macro-panel left row swaps across columns 0..deferred_ncols in 1 launch.
    if deferred_ncols > macro_nb {
        zlaswp_left_deferred::<F>(
            client,
            a_re,
            a_im,
            a_offset,
            lda,
            deferred_ncols,
            ipiv_dev,
            ipiv_offset,
            macro_nb,
            0,
            k_min,
        );
    }
}

/// Internal blocked complex LU factorization (`m x n` submatrix) returning host `ipiv`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgetrf_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
) -> Result<Vec<i32>> {
    let k_min = m.min(n);
    if k_min == 0 {
        return Ok(Vec::new());
    }
    let ipiv_dev = DeviceVec::<i32>::zeros(client, k_min);
    let info_dev = DeviceVec::<u32>::from_slice(client, &[0u32]);
    let ipiv_buf = RawBuf::new(ipiv_dev.handle(), k_min);
    let info_buf = RawBuf::new(info_dev.handle(), 1);
    zgetrf_submatrix_device_status::<F>(
        client, m, n, a_re, a_im, a_offset, lda, ipiv_buf, 0, info_buf, 0,
    );
    let info_val = info_dev.to_vec(client)?[0] as usize;
    if info_val > 0 {
        return Err(LibreSparseError::SingularMatrix { pivot: info_val });
    }
    ipiv_dev.to_vec(client)
}

/// Blocked GPU complex LU factorization with partial pivoting in place: `P A = L U`
/// (`zgetrf` / `cgetrf`).
///
/// Factorizes an `m × n` column-major complex dense matrix `A` on the GPU into a row permutation
/// `P`, a unit lower-triangular factor `L` (`m × k`, `k = min(m, n)`), and an upper-triangular
/// factor `U` (`k × n`):
///
/// - **Layout on exit**: `U` occupies the upper triangle and diagonal of `a`; the strict lower
///   triangle of `a` stores the sub-diagonal multipliers of `L` (unit diagonal of `L` is
///   implicit).
/// - **Two-level blocked algorithm**: Uses right-looking panel factorizations with partial
///   pivoting under the BLAS `izamax` 1-norm (`|Re(z)| + |Im(z)|`), switching to multi-CTA
///   communication-avoiding tournament pivoting (`CALU`) for tall panels (`m ≥ 512`), followed by
///   batched row swaps (`zlaswp` with deferred left swaps), complex triangular panel updates
///   (`ztrsm`), and 3M/4M `zgemm` Schur complement updates.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `a`: Column-major `m × n` [`ComplexDenseMatrix`], overwritten in place with packed `L` and
///   `U`.
///
/// # Returns
/// Host vector `ipiv` of length `min(m, n)` containing **0-based** pivot row indices: at step `k`,
/// row `k` was interchanged with row `ipiv[k]`.
///
/// # Errors
/// - [`LibreSparseError::SingularMatrix`] with the 1-based failing `pivot` index if an exact zero
///   (or non-finite) pivot is encountered during panel factorization.
/// - [`LibreSparseError::DeviceError`] if reading the pivot array or status flag back to host
///   fails.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGETRF`. SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.4. Johns Hopkins
///   University Press.
/// - Grigori, L., Demmel, J. W., & Xiang, H. (2011). *CALU: A communication optimal LU
///   factorization algorithm*. SIAM Journal on Matrix Analysis and Applications, 32(4), 1317–1350.
pub fn zgetrf<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut ComplexDenseMatrix<F>,
) -> Result<Vec<i32>> {
    crate::context::require_float_support::<F>(client, "zgetrf")?;
    let (a_re, a_im) = a.raw_bufs();
    zgetrf_submatrix::<F>(client, a.nrows(), a.ncols(), a_re, a_im, 0, a.ld())
}

/// Solve `op(A) X = B` for multiple right-hand sides using a square complex LU factorization
/// `(factor, pivots)` previously computed by [`zgetrf`] (`zgetrs` / `cgetrs`).
///
/// Supports all three [`ComplexOp`] modes in place on `b`:
/// - [`ComplexOp::NoTrans`] (`P A = L U`): applies row permutations `B ← P B`, solves unit-lower
///   `L Y = P B`, then solves upper-triangular `U X = Y`.
/// - [`ComplexOp::Trans`] (`Aᵀ = Uᵀ Lᵀ P`): solves `Uᵀ Y = B`, solves unit-upper `Lᵀ Z = Y`,
///   then applies the inverse row permutation `X = Pᵀ Z`.
/// - [`ComplexOp::ConjTrans`] (`Aᴴ = Uᴴ Lᴴ P`): solves `Uᴴ Y = B`, solves unit-upper `Lᴴ Z = Y`,
///   then applies the inverse row permutation `X = Pᵀ Z`.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `op`: [`ComplexOp`] specifying whether to solve with `A`, `Aᵀ`, or `Aᴴ`.
/// - `factor`: Square `n × n` column-major [`ComplexDenseMatrix`] containing packed `L` and `U`
///   from [`zgetrf`].
/// - `pivots`: Slice of `n` 0-based row pivot indices returned by [`zgetrf`].
/// - `b`: Column-major `n × nrhs` [`ComplexDenseMatrix`] holding `B` on entry and overwritten in
///   place with the solution `X`.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `factor` is not square, `pivots.len() != n`, or
///   `b.nrows() != n`.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGETRS`. SIAM.
pub fn zgetrs<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    factor: &ComplexDenseMatrix<F>,
    pivots: &[i32],
    b: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgetrs")?;
    let n = factor.nrows();
    if factor.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgetrs (factor must be square)",
            expected: n,
            actual: factor.ncols(),
        });
    }
    if pivots.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgetrs (pivots length)",
            expected: n,
            actual: pivots.len(),
        });
    }
    if b.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgetrs (B.nrows)",
            expected: n,
            actual: b.nrows(),
        });
    }
    if n == 0 || b.ncols() == 0 {
        return Ok(());
    }
    let ipiv_dev = DeviceVec::<i32>::from_slice(client, pivots);
    let (a_re, a_im) = factor.raw_bufs();
    let (b_re, b_im) = b.raw_bufs();
    let c_one = Complex::<F>::one();
    match op {
        ComplexOp::NoTrans => {
            zlaswp_submatrix::<F>(
                client,
                b_re,
                b_im,
                0,
                b.ld(),
                b.ncols(),
                &ipiv_dev,
                0,
                n,
                false,
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::NoTrans,
                Diag::Unit,
                n,
                b.ncols(),
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                b.ld(),
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                ComplexOp::NoTrans,
                Diag::NonUnit,
                n,
                b.ncols(),
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                b.ld(),
            );
        }
        ComplexOp::Trans | ComplexOp::ConjTrans => {
            // op(A) = op(U) * op(L) * P => solve op(U) y = B, op(L) z = y, X = P^T z
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                op,
                Diag::NonUnit,
                n,
                b.ncols(),
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                b.ld(),
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                op,
                Diag::Unit,
                n,
                b.ncols(),
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                b.ld(),
            );
            zlaswp_submatrix::<F>(
                client,
                b_re,
                b_im,
                0,
                b.ld(),
                b.ncols(),
                &ipiv_dev,
                0,
                n,
                true,
            );
        }
    }
    Ok(())
}

/// Solve `op(A) x = b` for a single complex right-hand side vector using `(factor, pivots)` from
/// [`zgetrf`] (`zgetrs` / `cgetrs` with `nrhs = 1`).
///
/// Applies forward/backward row pivoting (`P` or `Pᵀ`) and two GPU triangular solves in place on
/// `b` according to `op` ([`ComplexOp::NoTrans`], [`ComplexOp::Trans`], or
/// [`ComplexOp::ConjTrans`]).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `op`: [`ComplexOp`] specifying whether to solve with `A`, `Aᵀ`, or `Aᴴ`.
/// - `factor`: Square `n × n` column-major [`ComplexDenseMatrix`] containing packed `L` and `U`
///   from [`zgetrf`].
/// - `pivots`: Slice of `n` 0-based row pivot indices returned by [`zgetrf`].
/// - `b`: Complex device vector ([`ComplexDeviceVec`]) of length `n`, holding `b` on entry and
///   overwritten in place with `x`.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `factor` is not square, `pivots.len() != n`, or
///   `b.len() != n`.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGETRS`. SIAM.
pub fn zgetrs_vec<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    factor: &ComplexDenseMatrix<F>,
    pivots: &[i32],
    b: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgetrs_vec")?;
    let n = factor.nrows();
    if factor.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgetrs_vec (factor must be square)",
            expected: n,
            actual: factor.ncols(),
        });
    }
    if pivots.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgetrs_vec (pivots length)",
            expected: n,
            actual: pivots.len(),
        });
    }
    if b.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgetrs_vec (b length)",
            expected: n,
            actual: b.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }
    let ipiv_dev = DeviceVec::<i32>::from_slice(client, pivots);
    let (a_re, a_im) = factor.raw_bufs();
    let (b_re, b_im) = b.raw_bufs();
    let c_one = Complex::<F>::one();
    match op {
        ComplexOp::NoTrans => {
            zlaswp_submatrix::<F>(client, b_re, b_im, 0, n, 1, &ipiv_dev, 0, n, false);
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                ComplexOp::NoTrans,
                Diag::Unit,
                n,
                1,
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                n,
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                ComplexOp::NoTrans,
                Diag::NonUnit,
                n,
                1,
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                n,
            );
        }
        ComplexOp::Trans | ComplexOp::ConjTrans => {
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Upper,
                op,
                Diag::NonUnit,
                n,
                1,
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                n,
            );
            ztrsm_submatrix(
                client,
                Side::Left,
                Uplo::Lower,
                op,
                Diag::Unit,
                n,
                1,
                c_one,
                a_re,
                a_im,
                0,
                factor.ld(),
                b_re,
                b_im,
                0,
                n,
            );
            zlaswp_submatrix::<F>(client, b_re, b_im, 0, n, 1, &ipiv_dev, 0, n, true);
        }
    }
    Ok(())
}

/// One-shot complex dense linear solve `A x = b` via blocked LU factorization with partial
/// pivoting (`zgesv` / `cgesv` for a single right-hand side).
///
/// Clones `a` and `b` on the GPU, computes `P A = L U` via [`ComplexDenseLu::factorize`], and
/// solves `A x = b` via [`zgetrs_vec`], leaving `a` and `b` unmodified. For multiple solves with
/// the same matrix `A`, factorize once with [`ComplexDenseLu`] and reuse the factor.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `a`: Square `n × n` column-major [`ComplexDenseMatrix`].
/// - `b`: Right-hand side [`ComplexDeviceVec`] of length `n`.
///
/// # Returns
/// Newly allocated [`ComplexDeviceVec`] of length `n` containing `x = A⁻¹ b`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b.len() != n`.
/// - [`LibreSparseError::SingularMatrix`] if `a` is singular during LU factorization.
/// - [`LibreSparseError::DeviceError`] if device-to-host status readback fails.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGESV`. SIAM.
pub fn zlu_solve<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    b: &ComplexDeviceVec<F>,
) -> Result<ComplexDeviceVec<F>> {
    crate::context::require_float_support::<F>(client, "zlu_solve")?;
    let lu = ComplexDenseLu::factorize(client, a)?;
    let mut x = b.clone_device(client)?;
    zgetrs_vec(client, ComplexOp::NoTrans, &lu.factor, &lu.pivots, &mut x)?;
    Ok(x)
}

/// One-shot complex dense linear solve `A X = B` for multiple right-hand sides via blocked LU
/// factorization with partial pivoting (`zgesv` / `cgesv`).
///
/// Clones `a` and `b` on the GPU, computes `P A = L U` via [`ComplexDenseLu::factorize`], and
/// solves `A X = B` via [`zgetrs`], leaving `a` and `b` unmodified.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `a`: Square `n × n` column-major [`ComplexDenseMatrix`].
/// - `b`: Right-hand side `n × nrhs` column-major [`ComplexDenseMatrix`].
///
/// # Returns
/// Newly allocated `n × nrhs` [`ComplexDenseMatrix`] containing `X = A⁻¹ B`.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `b.nrows() != n`.
/// - [`LibreSparseError::SingularMatrix`] if `a` is singular during LU factorization.
/// - [`LibreSparseError::DeviceError`] if device-to-host status readback fails.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGESV`. SIAM.
pub fn zlu_solve_mat<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    b: &ComplexDenseMatrix<F>,
) -> Result<ComplexDenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zlu_solve_mat")?;
    let lu = ComplexDenseLu::factorize(client, a)?;
    let mut x = b.clone_device(client)?;
    zgetrs(client, ComplexOp::NoTrans, &lu.factor, &lu.pivots, &mut x)?;
    Ok(x)
}

/// Reusable GPU complex dense LU solver (`P A = L U`).
///
/// Encapsulates the packed device-resident LU factor matrix from [`zgetrf`] together with the
/// 0-based row pivot vector `pivots`, allowing repeated solves with `A`, `Aᵀ`, or `Aᴴ` for single
/// vectors ([`Self::solve`], [`Self::solve_op`]) or multiple right-hand sides
/// ([`Self::solve_mat`], [`Self::solve_mat_op`]) without re-factorizing.
///
/// Suitable for general non-Hermitian complex dense systems, frequency-domain Schur complements,
/// and dense coarse-grid solvers.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGETRF` / `ZGETRS`. SIAM.
/// - Grigori, L., Demmel, J. W., & Xiang, H. (2011). *CALU: A communication optimal LU
///   factorization algorithm*. SIAM Journal on Matrix Analysis and Applications, 32(4), 1317–1350.
pub struct ComplexDenseLu<F: Float> {
    factor: ComplexDenseMatrix<F>,
    pivots: Vec<i32>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexDenseLu<F> {
    /// Clone `a` on the device and compute its LU factorization with partial pivoting (`zgetrf`),
    /// leaving `a` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `a`: Column-major `m × n` [`ComplexDenseMatrix`] (must be square for subsequent solves).
    ///
    /// # Returns
    /// A factorized [`ComplexDenseLu`] handle ready for repeated solves.
    ///
    /// # Errors
    /// - [`LibreSparseError::SingularMatrix`] if a zero or non-finite pivot is encountered.
    /// - [`LibreSparseError::DeviceError`] if reading pivots or status from the device fails.
    pub fn factorize(client: &Client, a: &ComplexDenseMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let mut factor = a.clone_device(client)?;
        let pivots = zgetrf(client, &mut factor)?;
        Ok(Self { factor, pivots })
    }

    /// Factor `a` in place via [`zgetrf`], taking ownership of its device buffers without cloning.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `a`: Column-major `m × n` [`ComplexDenseMatrix`], overwritten with packed `L` and `U`.
    ///
    /// # Returns
    /// A factorized [`ComplexDenseLu`] handle owning the overwritten matrix.
    ///
    /// # Errors
    /// - [`LibreSparseError::SingularMatrix`] if a zero or non-finite pivot is encountered.
    /// - [`LibreSparseError::DeviceError`] if reading pivots or status from the device fails.
    pub fn factorize_in_place(client: &Client, mut a: ComplexDenseMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_in_place")?;
        let pivots = zgetrf(client, &mut a)?;
        Ok(Self { factor: a, pivots })
    }

    /// Borrow the underlying device-resident packed LU factor matrix (`U` in the upper triangle
    /// and diagonal, unit-diagonal `L` multipliers in the strict lower triangle).
    ///
    /// # Returns
    /// Reference to the packed [`ComplexDenseMatrix`].
    pub fn factor(&self) -> &ComplexDenseMatrix<F> {
        &self.factor
    }

    /// Borrow the 0-based row pivot index vector produced by [`zgetrf`].
    ///
    /// # Returns
    /// Slice of length `min(nrows, ncols)` where entry `k` gives the row swapped with row `k`.
    pub fn pivots(&self) -> &[i32] {
        &self.pivots
    }

    /// Solve `op(A) x = b` for a single complex right-hand side vector, writing the solution into
    /// `x` while leaving `b` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `op`: [`ComplexOp`] selecting `A`, `Aᵀ`, or `Aᴴ`.
    /// - `b`: Right-hand side [`ComplexDeviceVec`] of length `n`.
    /// - `x`: Output [`ComplexDeviceVec`] of length `n`, overwritten with `op(A)⁻¹ b`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if the factor is not square or `b`/`x` lengths
    ///   do not match `n`.
    pub fn solve_op(
        &self,
        client: &Client,
        op: ComplexOp,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_op")?;
        x.copy_from(client, b)?;
        zgetrs_vec(client, op, &self.factor, &self.pivots, x)
    }

    /// Solve `A x = b` for a single complex right-hand side vector, writing the solution into `x`
    /// while leaving `b` unmodified.
    ///
    /// Shorthand for [`Self::solve_op`] with [`ComplexOp::NoTrans`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `b`: Right-hand side [`ComplexDeviceVec`] of length `n`.
    /// - `x`: Output [`ComplexDeviceVec`] of length `n`, overwritten with `A⁻¹ b`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if the factor is not square or `b`/`x` lengths
    ///   do not match `n`.
    pub fn solve(
        &self,
        client: &Client,
        b: &ComplexDeviceVec<F>,
        x: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve")?;
        self.solve_op(client, ComplexOp::NoTrans, b, x)
    }

    /// Solve `op(A) X = B` for multiple right-hand side columns, writing the solution into `x`
    /// while leaving `b` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `op`: [`ComplexOp`] selecting `A`, `Aᵀ`, or `Aᴴ`.
    /// - `b`: Right-hand side `n × nrhs` column-major [`ComplexDenseMatrix`].
    /// - `x`: Output `n × nrhs` column-major [`ComplexDenseMatrix`], overwritten with `op(A)⁻¹ B`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if the factor is not square, `b` and `x` shapes
    ///   differ, or `b.nrows() != n`.
    pub fn solve_mat_op(
        &self,
        client: &Client,
        op: ComplexOp,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat_op")?;
        x.copy_from(client, b)?;
        zgetrs(client, op, &self.factor, &self.pivots, x)
    }

    /// Solve `A X = B` for multiple right-hand side columns, writing the solution into `x` while
    /// leaving `b` unmodified.
    ///
    /// Shorthand for [`Self::solve_mat_op`] with [`ComplexOp::NoTrans`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `b`: Right-hand side `n × nrhs` column-major [`ComplexDenseMatrix`].
    /// - `x`: Output `n × nrhs` column-major [`ComplexDenseMatrix`], overwritten with `A⁻¹ B`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if the factor is not square, `b` and `x` shapes
    ///   differ, or `b.nrows() != n`.
    pub fn solve_mat(
        &self,
        client: &Client,
        b: &ComplexDenseMatrix<F>,
        x: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        self.solve_mat_op(client, ComplexOp::NoTrans, b, x)
    }
}

// ============================================================================
// 3. Complex Householder QR: zgeqrf / zunmqr / zqr_solve / ComplexDenseQr
// ============================================================================

const ZGEQRF_IB: usize = 32;
const ZGEQRF_T_STRIDE: usize = 33;
/// Shared-memory reflector cache capacity for `zgeqf2_panel_kernel` and Multi-CTA Complex TSQR.
/// `2 * 512 * 8 = 8 KB` in `f64` (`4 KB` in `f32`), 100% WGSL-portable.
const ZGEQRF_SV_CAP: usize = 512;
const ZTSQR_MAX_BLOCKS: usize = 16;
const ZTSQR_THREADS: usize = 256;
const ZTSQR_MIN_M_F64: usize = 1024;
const ZTSQR_MIN_M_F32: usize = 1024;

/// Single-CTA GPU unblocked complex Householder QR panel factorization (`m_rem x jb`, `jb <= 32`)
/// using LAPACK `zlarfg` convention: `H_k = I - τ_k v_k v_kᴴ`, `H_kᴴ x = β e_0` (`β ∈ ℝ`).
///
/// Uses warp-level `plane_sum` on CUDA/SPIR-V (4 barriers/column vs ~35, zero barriers inside the
/// warp-per-column trailing loop) with SMEM fallback on WGSL.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgeqf2_panel_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    tau_re: &mut [F],
    tau_im: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    tau_off_u32: u32,
    m_rem_u32: u32,
    jb_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let m_rem = m_rem_u32 as usize;
    let jb = jb_u32 as usize;
    let lda = lda_u32 as usize;
    let a_off = a_off_u32 as usize;
    let tau_off = tau_off_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    let red_len = comptime!(if use_plane { num_warps } else { 256usize });
    let mut s_re = Shared::<[F]>::new_slice(red_len);
    let mut s_im = Shared::<[F]>::new_slice(red_len);
    let mut s_scalars = Shared::<[F]>::new_slice(4usize); // [tau_r, tau_i, scale_r, scale_i]

    let mut k = 0usize;
    while k < jb {
        let col_k = a_off + k * lda;
        // 1. Compute sigma = sum_{r = k+1..m_rem} |a[r, k]|^2.
        let mut acc = F::new(0.0_f32);
        let mut r = k + 1usize + tid;
        while r < m_rem {
            let ar = a_re[col_k + r];
            let ai = a_im[col_k + r];
            acc += ar * ar + ai * ai;
            r += stride;
        }
        let sigma = if comptime!(use_plane) {
            let lane = UNIT_POS_PLANE as usize;
            let warp = (UNIT_POS_X / PLANE_DIM) as usize;
            let wsum = plane_sum(acc);
            if lane == 0 {
                s_re[warp] = wsum;
            }
            sync_cube();
            let mut tot = F::new(0.0_f32);
            if tid == 0 {
                let mut w = 0usize;
                while w < num_warps {
                    tot += s_re[w];
                    w += 1usize;
                }
            }
            tot
        } else {
            s_re[tid] = acc;
            sync_cube();
            #[unroll]
            for step in 0..8usize {
                let s = 128usize >> step;
                if tid < s {
                    s_re[tid] = s_re[tid] + s_re[tid + s];
                }
                sync_cube();
            }
            s_re[0]
        };

        if tid == 0 {
            let x0r = a_re[col_k + k];
            let x0i = a_im[col_k + k];
            if sigma == F::new(0.0_f32) && x0i == F::new(0.0_f32) {
                tau_re[tau_off + k] = F::new(0.0_f32);
                tau_im[tau_off + k] = F::new(0.0_f32);
                s_scalars[0] = F::new(0.0_f32);
                s_scalars[1] = F::new(0.0_f32);
                s_scalars[2] = F::new(0.0_f32);
                s_scalars[3] = F::new(0.0_f32);
            } else {
                let norm = F::sqrt(x0r * x0r + x0i * x0i + sigma);
                let beta = if x0r >= F::new(0.0_f32) { -norm } else { norm };
                let tr = (beta - x0r) / beta;
                let ti = -x0i / beta;
                let dr = x0r - beta;
                let di = x0i;
                let sr = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                let si = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                a_re[col_k + k] = beta;
                a_im[col_k + k] = F::new(0.0_f32);
                tau_re[tau_off + k] = tr;
                tau_im[tau_off + k] = ti;
                s_scalars[0] = tr;
                s_scalars[1] = ti;
                s_scalars[2] = sr;
                s_scalars[3] = si;
            }
        }
        sync_cube();

        let tr = s_scalars[0];
        let ti = s_scalars[1];
        let sr = s_scalars[2];
        let si = s_scalars[3];

        if tr != F::new(0.0_f32) || ti != F::new(0.0_f32) {
            // 2. Scale v[k+1..m_rem] by 1 / (x0 - beta).
            let mut rr = k + 1usize + tid;
            while rr < m_rem {
                let ar = a_re[col_k + rr];
                let ai = a_im[col_k + rr];
                let vr = ar * sr - ai * si;
                let vi = ar * si + ai * sr;
                a_re[col_k + rr] = vr;
                a_im[col_k + rr] = vi;
                rr += stride;
            }
            sync_cube();

            // 3. Apply H_k^H = I - conj(tau_k) v_k v_k^H to trailing panel columns in parallel.
            let ctau_r = tr;
            let ctau_i = -ti;
            if comptime!(use_plane) {
                let plane_dim = PLANE_DIM as usize;
                let lane = UNIT_POS_PLANE as usize;
                let warp = (UNIT_POS_X / PLANE_DIM) as usize;
                let mut c = k + 1usize + warp;
                while c < jb {
                    let col_c = a_off + c * lda;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if lane == 0 {
                        dot_r = a_re[col_c + k];
                        dot_i = a_im[col_c + k];
                    }
                    let mut r2 = k + 1usize + lane;
                    while r2 < m_rem {
                        let vr = a_re[col_k + r2];
                        let vi = a_im[col_k + r2];
                        let xr = a_re[col_c + r2];
                        let xi = a_im[col_c + r2];
                        dot_r += vr * xr + vi * xi;
                        dot_i += vr * xi - vi * xr;
                        r2 += plane_dim;
                    }
                    let full_r = plane_sum(dot_r);
                    let full_i = plane_sum(dot_i);
                    let wr = ctau_r * full_r - ctau_i * full_i;
                    let wi = ctau_r * full_i + ctau_i * full_r;
                    if lane == 0 {
                        a_re[col_c + k] = a_re[col_c + k] - wr;
                        a_im[col_c + k] = a_im[col_c + k] - wi;
                    }
                    let mut r3 = k + 1usize + lane;
                    while r3 < m_rem {
                        let vr = a_re[col_k + r3];
                        let vi = a_im[col_k + r3];
                        a_re[col_c + r3] = a_re[col_c + r3] - (wr * vr - wi * vi);
                        a_im[col_c + r3] = a_im[col_c + r3] - (wr * vi + wi * vr);
                        r3 += plane_dim;
                    }
                    c += num_warps;
                }
                sync_cube();
            } else {
                let warp = tid >> 5usize;
                let lane = tid & 31usize;
                let w_base = warp * 32usize;
                let mut c_base = k + 1usize;
                while c_base < jb {
                    let c = c_base + warp;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if c < jb {
                        let col_c = a_off + c * lda;
                        if lane == 0 {
                            dot_r = a_re[col_c + k];
                            dot_i = a_im[col_c + k];
                        }
                        let mut r2 = k + 1usize + lane;
                        while r2 < m_rem {
                            let vr = a_re[col_k + r2];
                            let vi = a_im[col_k + r2];
                            let xr = a_re[col_c + r2];
                            let xi = a_im[col_c + r2];
                            dot_r += vr * xr + vi * xi;
                            dot_i += vr * xi - vi * xr;
                            r2 += 32usize;
                        }
                    }
                    s_re[w_base + lane] = dot_r;
                    s_im[w_base + lane] = dot_i;
                    sync_cube();

                    #[unroll]
                    for step in 0..5usize {
                        let s = 16usize >> step;
                        if lane < s {
                            s_re[w_base + lane] = s_re[w_base + lane] + s_re[w_base + lane + s];
                            s_im[w_base + lane] = s_im[w_base + lane] + s_im[w_base + lane + s];
                        }
                        sync_cube();
                    }

                    if c < jb {
                        let col_c = a_off + c * lda;
                        let full_r = s_re[w_base];
                        let full_i = s_im[w_base];
                        let wr = ctau_r * full_r - ctau_i * full_i;
                        let wi = ctau_r * full_i + ctau_i * full_r;
                        if lane == 0 {
                            a_re[col_c + k] = a_re[col_c + k] - wr;
                            a_im[col_c + k] = a_im[col_c + k] - wi;
                        }
                        let mut r3 = k + 1usize + lane;
                        while r3 < m_rem {
                            let vr = a_re[col_k + r3];
                            let vi = a_im[col_k + r3];
                            a_re[col_c + r3] = a_re[col_c + r3] - (wr * vr - wi * vi);
                            a_im[col_c + r3] = a_im[col_c + r3] - (wr * vi + wi * vr);
                            r3 += 32usize;
                        }
                    }
                    sync_cube();
                    c_base += 8usize;
                }
            }
        }
        k += 1usize;
    }
}

/// Stage 1 of Multi-CTA Complex TSQR: partitions `pm` rows across `num_blocks <= 16` CTAs,
/// copies `A[a_off..]` into odd-strided `q_work`, runs local complex Householder QR in parallel
/// across SMs (caching reflectors in SMEM when `h <= 512`), and emits stacked upper-triangular
/// `R_b` into `r_stack` (8 storage buffers <= WGSL limit of 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ztsqr_local_qr_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    q_work_re: &mut [F],
    q_work_im: &mut [F],
    tau_loc_re: &mut [F],
    tau_loc_im: &mut [F],
    r_stack_re: &mut [F],
    r_stack_im: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    pm_u32: u32,
    jb_u32: u32,
    num_blocks_u32: u32,
    q_ld_u32: u32,
    r_ld_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let pm = pm_u32 as usize;
    let jb = jb_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let q_ld = q_ld_u32 as usize;
    let r_ld = r_ld_u32 as usize;

    let r_begin = (b * pm) / num_blocks;
    let r_end = ((b + 1usize) * pm) / num_blocks;
    let h = r_end - r_begin;
    let use_sv = h <= ZGEQRF_SV_CAP;

    let red_len = comptime!(if use_plane { num_warps } else { ZTSQR_THREADS });
    let mut s_re = Shared::<[F]>::new_slice(red_len);
    let mut s_im = Shared::<[F]>::new_slice(red_len);
    let mut s_scalars = Shared::<[F]>::new_slice(4usize);
    let mut sv_re = Shared::<[F]>::new_slice(ZGEQRF_SV_CAP);
    let mut sv_im = Shared::<[F]>::new_slice(ZGEQRF_SV_CAP);

    // 1. Coalesced copy of local row slice into odd-strided q_work.
    let total_copy = h * jb;
    let mut idx = tid;
    while idx < total_copy {
        let lr = idx % h;
        let c = idx / h;
        let gidx = a_off + (r_begin + lr) + c * lda;
        q_work_re[(r_begin + lr) + c * q_ld] = a_re[gidx];
        q_work_im[(r_begin + lr) + c * q_ld] = a_im[gidx];
        idx += ZTSQR_THREADS;
    }
    sync_cube();

    // 2. Local complex Householder QR on q_work[r_begin..r_end, 0..jb].
    let mut c = 0usize;
    while c < jb {
        let col_base = c * q_ld + r_begin;
        let mut acc = F::new(0.0_f32);
        let mut lr = c + 1usize + tid;
        while lr < h {
            let ar = q_work_re[col_base + lr];
            let ai = q_work_im[col_base + lr];
            acc += ar * ar + ai * ai;
            lr += ZTSQR_THREADS;
        }
        let sigma = if comptime!(use_plane) {
            let lane = UNIT_POS_PLANE as usize;
            let warp = (UNIT_POS_X / PLANE_DIM) as usize;
            let wsum = plane_sum(acc);
            if lane == 0 {
                s_re[warp] = wsum;
            }
            sync_cube();
            let mut tot = F::new(0.0_f32);
            if tid == 0 {
                let mut w = 0usize;
                while w < num_warps {
                    tot += s_re[w];
                    w += 1usize;
                }
            }
            tot
        } else {
            s_re[tid] = acc;
            sync_cube();
            #[unroll]
            for step in 0..8usize {
                let s = 128usize >> step;
                if tid < s {
                    s_re[tid] = s_re[tid] + s_re[tid + s];
                }
                sync_cube();
            }
            s_re[0]
        };

        if tid == 0 {
            let x0r = q_work_re[col_base + c];
            let x0i = q_work_im[col_base + c];
            if sigma == F::new(0.0_f32) && x0i == F::new(0.0_f32) {
                tau_loc_re[b * jb + c] = F::new(0.0_f32);
                tau_loc_im[b * jb + c] = F::new(0.0_f32);
                s_scalars[0] = F::new(0.0_f32);
                s_scalars[1] = F::new(0.0_f32);
                s_scalars[2] = F::new(0.0_f32);
                s_scalars[3] = F::new(0.0_f32);
            } else {
                let norm = F::sqrt(x0r * x0r + x0i * x0i + sigma);
                let beta = if x0r >= F::new(0.0_f32) { -norm } else { norm };
                let tr = (beta - x0r) / beta;
                let ti = -x0i / beta;
                let dr = x0r - beta;
                let di = x0i;
                let sr = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                let si = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                q_work_re[col_base + c] = beta;
                q_work_im[col_base + c] = F::new(0.0_f32);
                tau_loc_re[b * jb + c] = tr;
                tau_loc_im[b * jb + c] = ti;
                s_scalars[0] = tr;
                s_scalars[1] = ti;
                s_scalars[2] = sr;
                s_scalars[3] = si;
            }
        }
        sync_cube();

        let tr = s_scalars[0];
        let ti = s_scalars[1];
        let sr = s_scalars[2];
        let si = s_scalars[3];
        if tr != F::new(0.0_f32) || ti != F::new(0.0_f32) {
            let mut r3 = c + 1usize + tid;
            while r3 < h {
                let ar = q_work_re[col_base + r3];
                let ai = q_work_im[col_base + r3];
                let vr = ar * sr - ai * si;
                let vi = ar * si + ai * sr;
                q_work_re[col_base + r3] = vr;
                q_work_im[col_base + r3] = vi;
                if use_sv {
                    sv_re[r3] = vr;
                    sv_im[r3] = vi;
                }
                r3 += ZTSQR_THREADS;
            }
            sync_cube();

            let ctau_r = tr;
            let ctau_i = -ti;
            if comptime!(use_plane) {
                let plane_dim = PLANE_DIM as usize;
                let lane = UNIT_POS_PLANE as usize;
                let warp = (UNIT_POS_X / PLANE_DIM) as usize;
                let mut c2 = c + 1usize + warp;
                while c2 < jb {
                    let col2_base = c2 * q_ld + r_begin;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if lane == 0 {
                        dot_r = q_work_re[col2_base + c];
                        dot_i = q_work_im[col2_base + c];
                    }
                    let mut r4 = c + 1usize + lane;
                    while r4 < h {
                        let vr = if use_sv {
                            sv_re[r4]
                        } else {
                            q_work_re[col_base + r4]
                        };
                        let vi = if use_sv {
                            sv_im[r4]
                        } else {
                            q_work_im[col_base + r4]
                        };
                        let xr = q_work_re[col2_base + r4];
                        let xi = q_work_im[col2_base + r4];
                        dot_r += vr * xr + vi * xi;
                        dot_i += vr * xi - vi * xr;
                        r4 += plane_dim;
                    }
                    let full_r = plane_sum(dot_r);
                    let full_i = plane_sum(dot_i);
                    let wr = ctau_r * full_r - ctau_i * full_i;
                    let wi = ctau_r * full_i + ctau_i * full_r;
                    if lane == 0 {
                        q_work_re[col2_base + c] = q_work_re[col2_base + c] - wr;
                        q_work_im[col2_base + c] = q_work_im[col2_base + c] - wi;
                    }
                    let mut r5 = c + 1usize + lane;
                    while r5 < h {
                        let vr = if use_sv {
                            sv_re[r5]
                        } else {
                            q_work_re[col_base + r5]
                        };
                        let vi = if use_sv {
                            sv_im[r5]
                        } else {
                            q_work_im[col_base + r5]
                        };
                        q_work_re[col2_base + r5] = q_work_re[col2_base + r5] - (wr * vr - wi * vi);
                        q_work_im[col2_base + r5] = q_work_im[col2_base + r5] - (wr * vi + wi * vr);
                        r5 += plane_dim;
                    }
                    c2 += num_warps;
                }
                sync_cube();
            } else {
                let warp = tid >> 5usize;
                let lane = tid & 31usize;
                let w_base = warp * 32usize;
                let mut c_base = c + 1usize;
                while c_base < jb {
                    let c2 = c_base + warp;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if c2 < jb {
                        let col2_base = c2 * q_ld + r_begin;
                        if lane == 0 {
                            dot_r = q_work_re[col2_base + c];
                            dot_i = q_work_im[col2_base + c];
                        }
                        let mut r4 = c + 1usize + lane;
                        while r4 < h {
                            let vr = if use_sv {
                                sv_re[r4]
                            } else {
                                q_work_re[col_base + r4]
                            };
                            let vi = if use_sv {
                                sv_im[r4]
                            } else {
                                q_work_im[col_base + r4]
                            };
                            let xr = q_work_re[col2_base + r4];
                            let xi = q_work_im[col2_base + r4];
                            dot_r += vr * xr + vi * xi;
                            dot_i += vr * xi - vi * xr;
                            r4 += 32usize;
                        }
                    }
                    s_re[w_base + lane] = dot_r;
                    s_im[w_base + lane] = dot_i;
                    sync_cube();
                    #[unroll]
                    for step in 0..5usize {
                        let s = 16usize >> step;
                        if lane < s {
                            s_re[w_base + lane] = s_re[w_base + lane] + s_re[w_base + lane + s];
                            s_im[w_base + lane] = s_im[w_base + lane] + s_im[w_base + lane + s];
                        }
                        sync_cube();
                    }
                    if c2 < jb {
                        let col2_base = c2 * q_ld + r_begin;
                        let full_r = s_re[w_base];
                        let full_i = s_im[w_base];
                        let wr = ctau_r * full_r - ctau_i * full_i;
                        let wi = ctau_r * full_i + ctau_i * full_r;
                        if lane == 0 {
                            q_work_re[col2_base + c] = q_work_re[col2_base + c] - wr;
                            q_work_im[col2_base + c] = q_work_im[col2_base + c] - wi;
                        }
                        let mut r5 = c + 1usize + lane;
                        while r5 < h {
                            let vr = if use_sv {
                                sv_re[r5]
                            } else {
                                q_work_re[col_base + r5]
                            };
                            let vi = if use_sv {
                                sv_im[r5]
                            } else {
                                q_work_im[col_base + r5]
                            };
                            q_work_re[col2_base + r5] =
                                q_work_re[col2_base + r5] - (wr * vr - wi * vi);
                            q_work_im[col2_base + r5] =
                                q_work_im[col2_base + r5] - (wr * vi + wi * vr);
                            r5 += 32usize;
                        }
                    }
                    sync_cube();
                    c_base += 8usize;
                }
            }
        }
        c += 1usize;
    }

    // 3. Emit upper-triangular R_b into r_stack[b*jb..(b+1)*jb, 0..jb].
    let total_r = jb * jb;
    let mut ri = tid;
    while ri < total_r {
        let r = ri % jb;
        let col = ri / jb;
        let out_idx = (b * jb + r) + col * r_ld;
        if r <= col {
            let src_idx = (r_begin + r) + col * q_ld;
            r_stack_re[out_idx] = q_work_re[src_idx];
            r_stack_im[out_idx] = q_work_im[src_idx];
        } else {
            r_stack_re[out_idx] = F::new(0.0_f32);
            r_stack_im[out_idx] = F::new(0.0_f32);
        }
        ri += ZTSQR_THREADS;
    }
}

/// Stage 2 of Multi-CTA Complex TSQR: single 256-thread CTA factors stacked `r_stack`
/// (`n_r x jb`, `n_r <= 512`), writes final upper-triangular `R` into `r_final`, and accumulates
/// explicit orthonormal `Q_tree` (`n_r x jb`) via backward reflectors `H_{jb-1}..H_0`
/// (6 storage buffers <= WGSL limit of 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ztsqr_reduce_qr_kernel<F: Float>(
    r_stack_re: &mut [F],
    r_stack_im: &mut [F],
    q_tree_re: &mut [F],
    q_tree_im: &mut [F],
    r_final_re: &mut [F],
    r_final_im: &mut [F],
    n_r_u32: u32,
    r_ld_u32: u32,
    jb_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let tid = UNIT_POS_X as usize;
    let n_r = n_r_u32 as usize;
    let r_ld = r_ld_u32 as usize;
    let jb = jb_u32 as usize;

    let red_len = comptime!(if use_plane { num_warps } else { ZTSQR_THREADS });
    let mut s_re = Shared::<[F]>::new_slice(red_len);
    let mut s_im = Shared::<[F]>::new_slice(red_len);
    let mut s_scalars = Shared::<[F]>::new_slice(4usize);
    let mut s_tau_re = Shared::<[F]>::new_slice(ZGEQRF_IB);
    let mut s_tau_im = Shared::<[F]>::new_slice(ZGEQRF_IB);
    let mut sv_re = Shared::<[F]>::new_slice(ZGEQRF_SV_CAP);
    let mut sv_im = Shared::<[F]>::new_slice(ZGEQRF_SV_CAP);

    // 1. Complex Householder QR on r_stack[0..n_r, 0..jb].
    let mut c = 0usize;
    while c < jb {
        let col_base = c * r_ld;
        let mut acc = F::new(0.0_f32);
        let mut r = c + 1usize + tid;
        while r < n_r {
            let ar = r_stack_re[col_base + r];
            let ai = r_stack_im[col_base + r];
            acc += ar * ar + ai * ai;
            r += ZTSQR_THREADS;
        }
        let sigma = if comptime!(use_plane) {
            let lane = UNIT_POS_PLANE as usize;
            let warp = (UNIT_POS_X / PLANE_DIM) as usize;
            let wsum = plane_sum(acc);
            if lane == 0 {
                s_re[warp] = wsum;
            }
            sync_cube();
            let mut tot = F::new(0.0_f32);
            if tid == 0 {
                let mut w = 0usize;
                while w < num_warps {
                    tot += s_re[w];
                    w += 1usize;
                }
            }
            tot
        } else {
            s_re[tid] = acc;
            sync_cube();
            #[unroll]
            for step in 0..8usize {
                let s = 128usize >> step;
                if tid < s {
                    s_re[tid] = s_re[tid] + s_re[tid + s];
                }
                sync_cube();
            }
            s_re[0]
        };

        if tid == 0 {
            let x0r = r_stack_re[col_base + c];
            let x0i = r_stack_im[col_base + c];
            if sigma == F::new(0.0_f32) && x0i == F::new(0.0_f32) {
                s_tau_re[c] = F::new(0.0_f32);
                s_tau_im[c] = F::new(0.0_f32);
                s_scalars[0] = F::new(0.0_f32);
                s_scalars[1] = F::new(0.0_f32);
                s_scalars[2] = F::new(0.0_f32);
                s_scalars[3] = F::new(0.0_f32);
            } else {
                let norm = F::sqrt(x0r * x0r + x0i * x0i + sigma);
                let beta = if x0r >= F::new(0.0_f32) { -norm } else { norm };
                let tr = (beta - x0r) / beta;
                let ti = -x0i / beta;
                let dr = x0r - beta;
                let di = x0i;
                let sr = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                let si = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), dr, di);
                r_stack_re[col_base + c] = beta;
                r_stack_im[col_base + c] = F::new(0.0_f32);
                s_tau_re[c] = tr;
                s_tau_im[c] = ti;
                s_scalars[0] = tr;
                s_scalars[1] = ti;
                s_scalars[2] = sr;
                s_scalars[3] = si;
            }
        }
        sync_cube();

        let tr = s_scalars[0];
        let ti = s_scalars[1];
        let sr = s_scalars[2];
        let si = s_scalars[3];
        if tr != F::new(0.0_f32) || ti != F::new(0.0_f32) {
            let mut r3 = c + 1usize + tid;
            while r3 < n_r {
                let ar = r_stack_re[col_base + r3];
                let ai = r_stack_im[col_base + r3];
                let vr = ar * sr - ai * si;
                let vi = ar * si + ai * sr;
                r_stack_re[col_base + r3] = vr;
                r_stack_im[col_base + r3] = vi;
                sv_re[r3] = vr;
                sv_im[r3] = vi;
                r3 += ZTSQR_THREADS;
            }
            sync_cube();

            let ctau_r = tr;
            let ctau_i = -ti;
            if comptime!(use_plane) {
                let plane_dim = PLANE_DIM as usize;
                let lane = UNIT_POS_PLANE as usize;
                let warp = (UNIT_POS_X / PLANE_DIM) as usize;
                let mut c2 = c + 1usize + warp;
                while c2 < jb {
                    let col2_base = c2 * r_ld;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if lane == 0 {
                        dot_r = r_stack_re[col2_base + c];
                        dot_i = r_stack_im[col2_base + c];
                    }
                    let mut r4 = c + 1usize + lane;
                    while r4 < n_r {
                        let vr = sv_re[r4];
                        let vi = sv_im[r4];
                        let xr = r_stack_re[col2_base + r4];
                        let xi = r_stack_im[col2_base + r4];
                        dot_r += vr * xr + vi * xi;
                        dot_i += vr * xi - vi * xr;
                        r4 += plane_dim;
                    }
                    let full_r = plane_sum(dot_r);
                    let full_i = plane_sum(dot_i);
                    let wr = ctau_r * full_r - ctau_i * full_i;
                    let wi = ctau_r * full_i + ctau_i * full_r;
                    if lane == 0 {
                        r_stack_re[col2_base + c] = r_stack_re[col2_base + c] - wr;
                        r_stack_im[col2_base + c] = r_stack_im[col2_base + c] - wi;
                    }
                    let mut r5 = c + 1usize + lane;
                    while r5 < n_r {
                        let vr = sv_re[r5];
                        let vi = sv_im[r5];
                        r_stack_re[col2_base + r5] =
                            r_stack_re[col2_base + r5] - (wr * vr - wi * vi);
                        r_stack_im[col2_base + r5] =
                            r_stack_im[col2_base + r5] - (wr * vi + wi * vr);
                        r5 += plane_dim;
                    }
                    c2 += num_warps;
                }
                sync_cube();
            } else {
                let warp = tid >> 5usize;
                let lane = tid & 31usize;
                let w_base = warp * 32usize;
                let mut c_base = c + 1usize;
                while c_base < jb {
                    let c2 = c_base + warp;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if c2 < jb {
                        let col2_base = c2 * r_ld;
                        if lane == 0 {
                            dot_r = r_stack_re[col2_base + c];
                            dot_i = r_stack_im[col2_base + c];
                        }
                        let mut r4 = c + 1usize + lane;
                        while r4 < n_r {
                            let vr = sv_re[r4];
                            let vi = sv_im[r4];
                            let xr = r_stack_re[col2_base + r4];
                            let xi = r_stack_im[col2_base + r4];
                            dot_r += vr * xr + vi * xi;
                            dot_i += vr * xi - vi * xr;
                            r4 += 32usize;
                        }
                    }
                    s_re[w_base + lane] = dot_r;
                    s_im[w_base + lane] = dot_i;
                    sync_cube();
                    #[unroll]
                    for step in 0..5usize {
                        let s = 16usize >> step;
                        if lane < s {
                            s_re[w_base + lane] = s_re[w_base + lane] + s_re[w_base + lane + s];
                            s_im[w_base + lane] = s_im[w_base + lane] + s_im[w_base + lane + s];
                        }
                        sync_cube();
                    }
                    if c2 < jb {
                        let col2_base = c2 * r_ld;
                        let full_r = s_re[w_base];
                        let full_i = s_im[w_base];
                        let wr = ctau_r * full_r - ctau_i * full_i;
                        let wi = ctau_r * full_i + ctau_i * full_r;
                        if lane == 0 {
                            r_stack_re[col2_base + c] = r_stack_re[col2_base + c] - wr;
                            r_stack_im[col2_base + c] = r_stack_im[col2_base + c] - wi;
                        }
                        let mut r5 = c + 1usize + lane;
                        while r5 < n_r {
                            let vr = sv_re[r5];
                            let vi = sv_im[r5];
                            r_stack_re[col2_base + r5] =
                                r_stack_re[col2_base + r5] - (wr * vr - wi * vi);
                            r_stack_im[col2_base + r5] =
                                r_stack_im[col2_base + r5] - (wr * vi + wi * vr);
                            r5 += 32usize;
                        }
                    }
                    sync_cube();
                    c_base += 8usize;
                }
            }
        }
        c += 1usize;
    }

    // 2. Save final upper-triangular R (jb x jb) into r_final.
    let total_r = jb * jb;
    let mut ri = tid;
    while ri < total_r {
        let r = ri % jb;
        let col = ri / jb;
        if r <= col {
            r_final_re[r + col * jb] = r_stack_re[r + col * r_ld];
            r_final_im[r + col * jb] = r_stack_im[r + col * r_ld];
        } else {
            r_final_re[r + col * jb] = F::new(0.0_f32);
            r_final_im[r + col * jb] = F::new(0.0_f32);
        }
        ri += ZTSQR_THREADS;
    }

    // 3. Initialize q_tree = [I_jb; 0] and apply H_{jb-1} .. H_0 backward (unconjugated tau!).
    let total_q = n_r * jb;
    let mut qi = tid;
    while qi < total_q {
        let r = qi % n_r;
        let col = qi / n_r;
        q_tree_re[r + col * r_ld] = if r == col {
            F::new(1.0_f32)
        } else {
            F::new(0.0_f32)
        };
        q_tree_im[r + col * r_ld] = F::new(0.0_f32);
        qi += ZTSQR_THREADS;
    }
    sync_cube();

    let mut back = jb;
    while back > 0 {
        back -= 1usize;
        let tr = s_tau_re[back];
        let ti = s_tau_im[back];
        if tr != F::new(0.0_f32) || ti != F::new(0.0_f32) {
            let col_base = back * r_ld;
            let mut r3 = back + 1usize + tid;
            while r3 < n_r {
                sv_re[r3] = r_stack_re[col_base + r3];
                sv_im[r3] = r_stack_im[col_base + r3];
                r3 += ZTSQR_THREADS;
            }
            sync_cube();

            if comptime!(use_plane) {
                let plane_dim = PLANE_DIM as usize;
                let lane = UNIT_POS_PLANE as usize;
                let warp = (UNIT_POS_X / PLANE_DIM) as usize;
                let mut c2 = back + warp;
                while c2 < jb {
                    let q_col = c2 * r_ld;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if lane == 0 {
                        dot_r = q_tree_re[q_col + back];
                        dot_i = q_tree_im[q_col + back];
                    }
                    let mut r4 = back + 1usize + lane;
                    while r4 < n_r {
                        let vr = sv_re[r4];
                        let vi = sv_im[r4];
                        let xr = q_tree_re[q_col + r4];
                        let xi = q_tree_im[q_col + r4];
                        dot_r += vr * xr + vi * xi;
                        dot_i += vr * xi - vi * xr;
                        r4 += plane_dim;
                    }
                    let full_r = plane_sum(dot_r);
                    let full_i = plane_sum(dot_i);
                    let wr = tr * full_r - ti * full_i;
                    let wi = tr * full_i + ti * full_r;
                    if lane == 0 {
                        q_tree_re[q_col + back] = q_tree_re[q_col + back] - wr;
                        q_tree_im[q_col + back] = q_tree_im[q_col + back] - wi;
                    }
                    let mut r5 = back + 1usize + lane;
                    while r5 < n_r {
                        let vr = sv_re[r5];
                        let vi = sv_im[r5];
                        q_tree_re[q_col + r5] = q_tree_re[q_col + r5] - (wr * vr - wi * vi);
                        q_tree_im[q_col + r5] = q_tree_im[q_col + r5] - (wr * vi + wi * vr);
                        r5 += plane_dim;
                    }
                    c2 += num_warps;
                }
                sync_cube();
            } else {
                let warp = tid >> 5usize;
                let lane = tid & 31usize;
                let w_base = warp * 32usize;
                let mut c_base = back;
                while c_base < jb {
                    let c2 = c_base + warp;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if c2 < jb {
                        let q_col = c2 * r_ld;
                        if lane == 0 {
                            dot_r = q_tree_re[q_col + back];
                            dot_i = q_tree_im[q_col + back];
                        }
                        let mut r4 = back + 1usize + lane;
                        while r4 < n_r {
                            let vr = sv_re[r4];
                            let vi = sv_im[r4];
                            let xr = q_tree_re[q_col + r4];
                            let xi = q_tree_im[q_col + r4];
                            dot_r += vr * xr + vi * xi;
                            dot_i += vr * xi - vi * xr;
                            r4 += 32usize;
                        }
                    }
                    s_re[w_base + lane] = dot_r;
                    s_im[w_base + lane] = dot_i;
                    sync_cube();
                    #[unroll]
                    for step in 0..5usize {
                        let s = 16usize >> step;
                        if lane < s {
                            s_re[w_base + lane] = s_re[w_base + lane] + s_re[w_base + lane + s];
                            s_im[w_base + lane] = s_im[w_base + lane] + s_im[w_base + lane + s];
                        }
                        sync_cube();
                    }
                    if c2 < jb {
                        let q_col = c2 * r_ld;
                        let full_r = s_re[w_base];
                        let full_i = s_im[w_base];
                        let wr = tr * full_r - ti * full_i;
                        let wi = tr * full_i + ti * full_r;
                        if lane == 0 {
                            q_tree_re[q_col + back] = q_tree_re[q_col + back] - wr;
                            q_tree_im[q_col + back] = q_tree_im[q_col + back] - wi;
                        }
                        let mut r5 = back + 1usize + lane;
                        while r5 < n_r {
                            let vr = sv_re[r5];
                            let vi = sv_im[r5];
                            q_tree_re[q_col + r5] = q_tree_re[q_col + r5] - (wr * vr - wi * vi);
                            q_tree_im[q_col + r5] = q_tree_im[q_col + r5] - (wr * vi + wi * vr);
                            r5 += 32usize;
                        }
                    }
                    sync_cube();
                    c_base += 8usize;
                }
            }
        }
    }
}

/// Stage 3 of Multi-CTA Complex TSQR: applies each block's local reflectors `H_{b,0}..H_{b,jb-1}`
/// backward to `[Q_{tree,b}; 0]` across all SMs, writing explicit orthonormal `Q` (`pm x jb`)
/// into `y_out` at `(y_row_off, y_row_off)` with leading dimension `y_ld` (and zeroing rows
/// `0..y_row_off` for columns `y_row_off..y_row_off+jb` in block 0; 8 storage buffers <= WGSL limit).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ztsqr_apply_q_kernel<F: Float>(
    q_work_re: &[F],
    q_work_im: &[F],
    tau_loc_re: &[F],
    tau_loc_im: &[F],
    q_tree_re: &[F],
    q_tree_im: &[F],
    y_out_re: &mut [F],
    y_out_im: &mut [F],
    pm_u32: u32,
    jb_u32: u32,
    num_blocks_u32: u32,
    q_ld_u32: u32,
    r_ld_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let pm = pm_u32 as usize;
    let jb = jb_u32 as usize;
    let num_blocks = num_blocks_u32 as usize;
    let q_ld = q_ld_u32 as usize;
    let r_ld = r_ld_u32 as usize;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;

    let r_begin = (b * pm) / num_blocks;
    let r_end = ((b + 1usize) * pm) / num_blocks;
    let h = r_end - r_begin;
    let use_sv = h <= ZGEQRF_SV_CAP;
    let y_base = y_row_off + y_row_off * y_ld;

    let red_len = comptime!(if use_plane { 1usize } else { ZTSQR_THREADS });
    let mut s_re = Shared::<[F]>::new_slice(red_len);
    let mut s_im = Shared::<[F]>::new_slice(red_len);
    let mut sv_re = Shared::<[F]>::new_slice(ZGEQRF_SV_CAP);
    let mut sv_im = Shared::<[F]>::new_slice(ZGEQRF_SV_CAP);

    // Block 0 zeroes top rows 0..y_row_off for macro-panel columns y_row_off..y_row_off+jb.
    if b == 0 && y_row_off > 0 {
        let total_z = y_row_off * jb;
        let mut zi = tid;
        while zi < total_z {
            let r = zi % y_row_off;
            let col = zi / y_row_off;
            y_out_re[r + (y_row_off + col) * y_ld] = F::new(0.0_f32);
            y_out_im[r + (y_row_off + col) * y_ld] = F::new(0.0_f32);
            zi += ZTSQR_THREADS;
        }
    }

    // 1. Initialize y_out[r_begin..r_end, 0..jb] = [Q_{tree, b}; 0].
    let total_init = h * jb;
    let mut idx = tid;
    while idx < total_init {
        let lr = idx % h;
        let col = idx / h;
        let dst = y_base + (r_begin + lr) + col * y_ld;
        if lr < jb {
            let src = (b * jb + lr) + col * r_ld;
            y_out_re[dst] = q_tree_re[src];
            y_out_im[dst] = q_tree_im[src];
        } else {
            y_out_re[dst] = F::new(0.0_f32);
            y_out_im[dst] = F::new(0.0_f32);
        }
        idx += ZTSQR_THREADS;
    }
    sync_cube();

    // 2. Apply local reflectors H_{b, jb-1} .. H_{b, 0} backward across all jb columns.
    let mut back = jb;
    while back > 0 {
        back -= 1usize;
        let tau_raw = b * jb + back;
        let tau_idx = if tau_raw < tau_loc_re.len() {
            tau_raw
        } else {
            0usize
        };
        let tr = tau_loc_re[tau_idx];
        let ti = tau_loc_im[tau_idx];
        if tr != F::new(0.0_f32) || ti != F::new(0.0_f32) {
            let v_col = back * q_ld + r_begin;
            if use_sv {
                let mut r3 = back + 1usize + tid;
                while r3 < h {
                    sv_re[r3] = q_work_re[v_col + r3];
                    sv_im[r3] = q_work_im[v_col + r3];
                    r3 += ZTSQR_THREADS;
                }
                sync_cube();
            }

            if comptime!(use_plane) {
                let plane_dim = PLANE_DIM as usize;
                let lane = UNIT_POS_PLANE as usize;
                let warp = (UNIT_POS_X / PLANE_DIM) as usize;
                let mut c2 = warp;
                while c2 < jb {
                    let y_col = y_base + c2 * y_ld + r_begin;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if lane == 0 {
                        dot_r = y_out_re[y_col + back];
                        dot_i = y_out_im[y_col + back];
                    }
                    let mut r4 = back + 1usize + lane;
                    while r4 < h {
                        let vr = if use_sv {
                            sv_re[r4]
                        } else {
                            q_work_re[v_col + r4]
                        };
                        let vi = if use_sv {
                            sv_im[r4]
                        } else {
                            q_work_im[v_col + r4]
                        };
                        let xr = y_out_re[y_col + r4];
                        let xi = y_out_im[y_col + r4];
                        dot_r += vr * xr + vi * xi;
                        dot_i += vr * xi - vi * xr;
                        r4 += plane_dim;
                    }
                    let full_r = plane_sum(dot_r);
                    let full_i = plane_sum(dot_i);
                    let wr = tr * full_r - ti * full_i;
                    let wi = tr * full_i + ti * full_r;
                    if lane == 0 {
                        y_out_re[y_col + back] = y_out_re[y_col + back] - wr;
                        y_out_im[y_col + back] = y_out_im[y_col + back] - wi;
                    }
                    let mut r5 = back + 1usize + lane;
                    while r5 < h {
                        let vr = if use_sv {
                            sv_re[r5]
                        } else {
                            q_work_re[v_col + r5]
                        };
                        let vi = if use_sv {
                            sv_im[r5]
                        } else {
                            q_work_im[v_col + r5]
                        };
                        y_out_re[y_col + r5] = y_out_re[y_col + r5] - (wr * vr - wi * vi);
                        y_out_im[y_col + r5] = y_out_im[y_col + r5] - (wr * vi + wi * vr);
                        r5 += plane_dim;
                    }
                    c2 += num_warps;
                }
                sync_cube();
            } else {
                let warp = tid >> 5usize;
                let lane = tid & 31usize;
                let w_base = warp * 32usize;
                let mut c_base = 0usize;
                while c_base < jb {
                    let c2 = c_base + warp;
                    let mut dot_r = F::new(0.0_f32);
                    let mut dot_i = F::new(0.0_f32);
                    if c2 < jb {
                        let y_col = y_base + c2 * y_ld + r_begin;
                        if lane == 0 {
                            dot_r = y_out_re[y_col + back];
                            dot_i = y_out_im[y_col + back];
                        }
                        let mut r4 = back + 1usize + lane;
                        while r4 < h {
                            let vr = if use_sv {
                                sv_re[r4]
                            } else {
                                q_work_re[v_col + r4]
                            };
                            let vi = if use_sv {
                                sv_im[r4]
                            } else {
                                q_work_im[v_col + r4]
                            };
                            let xr = y_out_re[y_col + r4];
                            let xi = y_out_im[y_col + r4];
                            dot_r += vr * xr + vi * xi;
                            dot_i += vr * xi - vi * xr;
                            r4 += 32usize;
                        }
                    }
                    s_re[w_base + lane] = dot_r;
                    s_im[w_base + lane] = dot_i;
                    sync_cube();
                    #[unroll]
                    for step in 0..5usize {
                        let s = 16usize >> step;
                        if lane < s {
                            s_re[w_base + lane] = s_re[w_base + lane] + s_re[w_base + lane + s];
                            s_im[w_base + lane] = s_im[w_base + lane] + s_im[w_base + lane + s];
                        }
                        sync_cube();
                    }
                    if c2 < jb {
                        let y_col = y_base + c2 * y_ld + r_begin;
                        let full_r = s_re[w_base];
                        let full_i = s_im[w_base];
                        let wr = tr * full_r - ti * full_i;
                        let wi = tr * full_i + ti * full_r;
                        if lane == 0 {
                            y_out_re[y_col + back] = y_out_re[y_col + back] - wr;
                            y_out_im[y_col + back] = y_out_im[y_col + back] - wi;
                        }
                        let mut r5 = back + 1usize + lane;
                        while r5 < h {
                            let vr = if use_sv {
                                sv_re[r5]
                            } else {
                                q_work_re[v_col + r5]
                            };
                            let vi = if use_sv {
                                sv_im[r5]
                            } else {
                                q_work_im[v_col + r5]
                            };
                            y_out_re[y_col + r5] = y_out_re[y_col + r5] - (wr * vr - wi * vi);
                            y_out_im[y_col + r5] = y_out_im[y_col + r5] - (wr * vi + wi * vr);
                            r5 += 32usize;
                        }
                    }
                    sync_cube();
                    c_base += 8usize;
                }
            }
        }
    }
}

/// Stage 4a of Multi-CTA Complex TSQR (Complex Householder Reconstruction, Ballard et al.):
/// Single 32-thread CTA computes unitary-sign-chosen unpivoted complex LU `Q_1 - S = Y_1 U`
/// (`|U_jj| = 1 + |w_jj| >= 1` unconditionally), overwrites top `jb x jb` of `y_out` with
/// unit-lower `Y_1`, writes `tau_j = -U_jj * conj(S_j)`, writes upper-triangular `U` into `u_out`,
/// and solves the exact compact-WY factor `T * Y_1^H = -U * S^H` directly in one pass
/// (8 storage buffers <= WGSL limit of 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ztsqr_reconstruct_lu_kernel<F: Float>(
    y_out_re: &mut [F],
    y_out_im: &mut [F],
    tau_out_re: &mut [F],
    tau_out_im: &mut [F],
    t_out_re: &mut [F],
    t_out_im: &mut [F],
    u_out_re: &mut [F],
    u_out_im: &mut [F],
    tau_off_u32: u32,
    jb_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
    #[comptime] smem_ib: usize,
) {
    let tid = UNIT_POS_X as usize;
    let tau_off = tau_off_u32 as usize;
    let jb = jb_u32 as usize;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let y_base = y_row_off + y_row_off * y_ld;
    let smem_stride = comptime!(smem_ib + 1usize);

    let mut s_qr = Shared::<[F]>::new_slice(comptime!(smem_ib * (smem_ib + 1usize)));
    let mut s_qi = Shared::<[F]>::new_slice(comptime!(smem_ib * (smem_ib + 1usize)));
    let mut s_sr = Shared::<[F]>::new_slice(smem_ib);
    let mut s_si = Shared::<[F]>::new_slice(smem_ib);
    let mut s_inv_ur = Shared::<[F]>::new_slice(1usize);
    let mut s_inv_ui = Shared::<[F]>::new_slice(1usize);

    // 1. Load Q_1 (jb x jb) from y_out into padded SMEM.
    if tid < jb {
        let mut c = 0usize;
        while c < jb {
            let idx = y_base + tid + c * y_ld;
            s_qr[c * smem_stride + tid] = y_out_re[idx];
            s_qi[c * smem_stride + tid] = y_out_im[idx];
            c += 1usize;
        }
    }
    sync_cube();

    // 2. Unpivoted complex sign-chosen LU: Q_1 - S = Y_1 * U (|U[j,j]| >= 1 always).
    let mut j = 0usize;
    while j < jb {
        if tid == 0 {
            let wr = s_qr[j * smem_stride + j];
            let wi = s_qi[j * smem_stride + j];
            let mag = F::sqrt(wr * wr + wi * wi);
            let sr = if mag > F::new(0.0_f32) {
                -wr / mag
            } else {
                F::new(-1.0_f32)
            };
            let si = if mag > F::new(0.0_f32) {
                -wi / mag
            } else {
                F::new(0.0_f32)
            };
            let ur = wr - sr;
            let ui = wi - si;
            s_sr[j] = sr;
            s_si[j] = si;
            s_qr[j * smem_stride + j] = ur;
            s_qi[j * smem_stride + j] = ui;
            // tau_j = -U_jj * conj(S_j) = -(ur*sr + ui*si) - i*(ui*sr - ur*si)
            tau_out_re[tau_off + j] = -(ur * sr + ui * si);
            tau_out_im[tau_off + j] = -(ui * sr - ur * si);
            s_inv_ur[0] = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), ur, ui);
            s_inv_ui[0] = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), ur, ui);
        }
        sync_cube();

        let inv_ur = s_inv_ur[0];
        let inv_ui = s_inv_ui[0];
        if tid > j && tid < jb {
            let pos = j * smem_stride + tid;
            let qr = s_qr[pos];
            let qi = s_qi[pos];
            s_qr[pos] = qr * inv_ur - qi * inv_ui;
            s_qi[pos] = qr * inv_ui + qi * inv_ur;
        }
        sync_cube();

        if tid > j && tid < jb {
            let yr = s_qr[j * smem_stride + tid];
            let yi = s_qi[j * smem_stride + tid];
            let mut c = j + 1usize;
            while c < jb {
                let ur = s_qr[c * smem_stride + j];
                let ui = s_qi[c * smem_stride + j];
                let pos = c * smem_stride + tid;
                s_qr[pos] = s_qr[pos] - (yr * ur - yi * ui);
                s_qi[pos] = s_qi[pos] - (yr * ui + yi * ur);
                c += 1usize;
            }
        }
        sync_cube();
        j += 1usize;
    }

    // 3. Emit U, unit-lower Y_1 into y_out, and exact upper-triangular T solving T * Y_1^H = -U * S^H.
    if tid < jb {
        let mut c = 0usize;
        while c < jb {
            if tid <= c {
                u_out_re[tid + c * jb] = s_qr[c * smem_stride + tid];
                u_out_im[tid + c * jb] = s_qi[c * smem_stride + tid];
                y_out_re[y_base + tid + c * y_ld] = if tid == c {
                    F::new(1.0_f32)
                } else {
                    F::new(0.0_f32)
                };
                y_out_im[y_base + tid + c * y_ld] = F::new(0.0_f32);
            } else {
                u_out_re[tid + c * jb] = F::new(0.0_f32);
                u_out_im[tid + c * jb] = F::new(0.0_f32);
                y_out_re[y_base + tid + c * y_ld] = s_qr[c * smem_stride + tid];
                y_out_im[y_base + tid + c * y_ld] = s_qi[c * smem_stride + tid];
                t_out_re[tid + c * jb] = F::new(0.0_f32);
                t_out_im[tid + c * jb] = F::new(0.0_f32);
            }
            c += 1usize;
        }

        // Row `tid` of upper-triangular T solves T[tid, :] * Y_1^H = (-U * S^H)[tid, :] independently.
        let mut ct = tid;
        while ct < jb {
            let ur = s_qr[ct * smem_stride + tid];
            let ui = s_qi[ct * smem_stride + tid];
            let sr = s_sr[ct];
            let si = s_si[ct];
            let mut acc_r = -(ur * sr + ui * si);
            let mut acc_i = -(ui * sr - ur * si);
            let mut q = tid;
            while q < ct {
                let tr = t_out_re[tid + q * jb];
                let ti = t_out_im[tid + q * jb];
                // (Y_1^H)[q, ct] = conj(Y_1[ct, q])
                let yr = s_qr[q * smem_stride + ct];
                let yi = -s_qi[q * smem_stride + ct];
                acc_r -= tr * yr - ti * yi;
                acc_i -= tr * yi + ti * yr;
                q += 1usize;
            }
            t_out_re[tid + ct * jb] = acc_r;
            t_out_im[tid + ct * jb] = acc_i;
            ct += 1usize;
        }
    }
}

/// Stage 4b of Multi-CTA Complex TSQR: single-CTA write of `R_final = S * R` (`r <= c`, recovering
/// unitary `S_r = -U_rr / |U_rr|` with zero extra buffers) and strictly-lower `Y_1` (`r > c`) into
/// `A[a_off..]` (8 storage buffers <= WGSL limit of 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ztsqr_write_top_a_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    y_out_re: &[F],
    y_out_im: &[F],
    r_final_re: &[F],
    r_final_im: &[F],
    u_in_re: &[F],
    u_in_im: &[F],
    a_off_u32: u32,
    lda_u32: u32,
    jb_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let jb = jb_u32 as usize;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let y_base = y_row_off + y_row_off * y_ld;

    let mut s_sr = Shared::<[F]>::new_slice(ZGEQRF_IB);
    let mut s_si = Shared::<[F]>::new_slice(ZGEQRF_IB);

    if tid < jb {
        let ur = u_in_re[tid + tid * jb];
        let ui = u_in_im[tid + tid * jb];
        let mag = F::sqrt(ur * ur + ui * ui);
        s_sr[tid] = -ur / mag;
        s_si[tid] = -ui / mag;
    }
    sync_cube();

    let total = jb * jb;
    let mut idx = tid;
    while idx < total {
        let r = idx % jb;
        let c = idx / jb;
        let dst = a_off + r + c * lda;
        if r <= c {
            let sr = s_sr[r];
            let si = s_si[r];
            let rr = r_final_re[r + c * jb];
            let ri = r_final_im[r + c * jb];
            a_re[dst] = sr * rr - si * ri;
            a_im[dst] = sr * ri + si * rr;
        } else {
            let src = y_base + r + c * y_ld;
            a_re[dst] = y_out_re[src];
            a_im[dst] = y_out_im[src];
        }
        idx += ZTSQR_THREADS;
    }
}

/// Stage 5 of Multi-CTA Complex TSQR: solves `Y_2 = Q_2 * U^{-1}` across all SMs (`chunk_h` rows
/// per CTA), overwriting `y_out` in-place with `Y_2` and writing essential Householder vectors
/// into `A[a_off + jb..pm, 0..jb]` (6 storage buffers <= WGSL limit of 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ztsqr_trsm_y2_kernel<F: Float>(
    a_re: &mut [F],
    a_im: &mut [F],
    y_out_re: &mut [F],
    y_out_im: &mut [F],
    u_in_re: &[F],
    u_in_im: &[F],
    a_off_u32: u32,
    pm_u32: u32,
    lda_u32: u32,
    jb_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
    #[comptime] chunk_h: usize,
) {
    let tid = UNIT_POS_X as usize;
    let a_off = a_off_u32 as usize;
    let pm = pm_u32 as usize;
    let lda = lda_u32 as usize;
    let jb = jb_u32 as usize;
    let y_row_off = y_row_off_u32 as usize;
    let y_ld = y_ld_u32 as usize;
    let y_base = y_row_off + y_row_off * y_ld;
    let row_stride = comptime!(chunk_h + 1usize);

    let mut s_inv_ur = Shared::<[F]>::new_slice(ZGEQRF_IB);
    let mut s_inv_ui = Shared::<[F]>::new_slice(ZGEQRF_IB);
    let mut s_row_re = Shared::<[F]>::new_slice(comptime!(ZGEQRF_IB * (chunk_h + 1usize)));
    let mut s_row_im = Shared::<[F]>::new_slice(comptime!(ZGEQRF_IB * (chunk_h + 1usize)));

    let mut ui = tid;
    while ui < jb {
        let ur = u_in_re[ui + ui * jb];
        let uim = u_in_im[ui + ui * jb];
        s_inv_ur[ui] = cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), ur, uim);
        s_inv_ui[ui] = cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), ur, uim);
        ui += chunk_h;
    }
    sync_cube();

    let lr = jb + (CUBE_POS_X as usize) * chunk_h + tid;
    if lr < pm {
        let mut c = 0usize;
        while c < jb {
            let y_idx = y_base + lr + c * y_ld;
            let mut vr = y_out_re[y_idx];
            let mut vi = y_out_im[y_idx];
            let mut p = 0usize;
            while p < c {
                let yr = s_row_re[p * row_stride + tid];
                let yi = s_row_im[p * row_stride + tid];
                let ur = u_in_re[p + c * jb];
                let uim = u_in_im[p + c * jb];
                vr -= yr * ur - yi * uim;
                vi -= yr * uim + yi * ur;
                p += 1usize;
            }
            let inv_r = s_inv_ur[c];
            let inv_i = s_inv_ui[c];
            let y_r = vr * inv_r - vi * inv_i;
            let y_i = vr * inv_i + vi * inv_r;
            s_row_re[c * row_stride + tid] = y_r;
            s_row_im[c * row_stride + tid] = y_i;
            y_out_re[y_idx] = y_r;
            y_out_im[y_idx] = y_i;
            let a_idx = a_off + lr + c * lda;
            a_re[a_idx] = y_r;
            a_im[a_idx] = y_i;
            c += 1usize;
        }
    }
}

/// Minimum panel row count to attempt BLAS-3 Complex CholeskyQR2 + Householder Reconstruction.
const ZCHOLQR_MIN_M: usize = 384;

/// Pack the top `jb x jb` block of `Q_1` (`pm x jb`) into `g2_q1[jb*jb .. 2*jb*jb]` so `G_2` and
/// `Q_{1,top}` can be downloaded in a single batched `client.read` call (4 storage buffers).
#[cube(launch_unchecked)]
fn zcholqr_pack_q1_top_kernel<F: Float>(
    q1_re: &[F],
    q1_im: &[F],
    g2_q1_re: &mut [F],
    g2_q1_im: &mut [F],
    pm_u32: u32,
    jb_u32: u32,
) {
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let jb = jb_u32 as usize;
    if r < jb && c < jb {
        let pm = pm_u32 as usize;
        let src = r + c * pm;
        let dst = jb * jb + r + c * jb;
        g2_q1_re[dst] = q1_re[src];
        g2_q1_im[dst] = q1_im[src];
    }
}

/// Scatter CPU-reconstructed `A_top` (`r <= c`: `S * R_raw`, `r > c`: `Y_1`) into `A[a_off..]` and
/// unit-lower `Y_1` into `Y[0..jb, 0..jb]` (`ld = pm`). Uses 6 storage buffers (<= WGSL limit 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcholqr_scatter_ay_kernel<F: Float>(
    packed_re: &[F],
    packed_im: &[F],
    a_re: &mut [F],
    a_im: &mut [F],
    y_re: &mut [F],
    y_im: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    jb_u32: u32,
    pm_u32: u32,
) {
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let jb = jb_u32 as usize;
    if r < jb && c < jb {
        let lda = lda_u32 as usize;
        let pm = pm_u32 as usize;
        let idx = r + c * jb;
        let ar = packed_re[idx];
        let ai = packed_im[idx];
        let a_dst = a_off_u32 as usize + r + c * lda;
        a_re[a_dst] = ar;
        a_im[a_dst] = ai;

        let y_dst = r + c * pm;
        if r == c {
            y_re[y_dst] = F::new(1.0_f32);
            y_im[y_dst] = F::new(0.0_f32);
        } else if r > c {
            y_re[y_dst] = ar;
            y_im[y_dst] = ai;
        } else {
            y_re[y_dst] = F::new(0.0_f32);
            y_im[y_dst] = F::new(0.0_f32);
        }
    }
}

/// Scatter CPU-reconstructed upper-triangular `T` (`jb x jb`) and `tau` (`jb`) onto device.
/// Uses 6 storage buffers (<= WGSL limit 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcholqr_scatter_t_tau_kernel<F: Float>(
    packed_re: &[F],
    packed_im: &[F],
    t_re: &mut [F],
    t_im: &mut [F],
    tau_re: &mut [F],
    tau_im: &mut [F],
    tau_off_u32: u32,
    jb_u32: u32,
) {
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let jb = jb_u32 as usize;
    if r < jb && c < jb {
        let n2 = jb * jb;
        let idx = r + c * jb;
        t_re[idx] = packed_re[n2 + idx];
        t_im[idx] = packed_im[n2 + idx];
        if c == 0 {
            let tau_dst = tau_off_u32 as usize + r;
            tau_re[tau_dst] = packed_re[3 * n2 + r];
            tau_im[tau_dst] = packed_im[3 * n2 + r];
        }
    }
}

/// Copy lower Householder reflector rows `Y_2` (`y2_rows x jb`) from `Y[jb..pm, 0..jb]` into
/// `A[a_off + jb..pm, 0..jb]`. Uses 4 storage buffers (<= WGSL limit 8).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcholqr_copy_y2_to_a_kernel<F: Float>(
    y_re: &[F],
    y_im: &[F],
    a_re: &mut [F],
    a_im: &mut [F],
    a_off_u32: u32,
    y2_rows_u32: u32,
    jb_u32: u32,
    pm_u32: u32,
    lda_u32: u32,
) {
    let r = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let c = (CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let y2_rows = y2_rows_u32 as usize;
    let jb = jb_u32 as usize;
    if r < y2_rows && c < jb {
        let pm = pm_u32 as usize;
        let lda = lda_u32 as usize;
        let row = jb + r;
        let src = row + c * pm;
        let dst = a_off_u32 as usize + row + c * lda;
        a_re[dst] = y_re[src];
        a_im[dst] = y_im[src];
    }
}

/// Reusable CPU `f64` scratch buffers for Complex CholeskyQR2 + Householder Reconstruction
/// (`jb <= 128`).
struct ZcholQrHostWork<F: Float> {
    r1_re: Vec<f64>,
    r1_im: Vec<f64>,
    r1_inv_re: Vec<f64>,
    r1_inv_im: Vec<f64>,
    r1_inv_re_f: Vec<F>,
    r1_inv_im_f: Vec<F>,
    r2_re: Vec<f64>,
    r2_im: Vec<f64>,
    r2_inv_re: Vec<f64>,
    r2_inv_im: Vec<f64>,
    r_raw_re: Vec<f64>,
    r_raw_im: Vec<f64>,
    q1_re: Vec<f64>,
    q1_im: Vec<f64>,
    q2_re: Vec<f64>,
    q2_im: Vec<f64>,
    t_re: Vec<f64>,
    t_im: Vec<f64>,
    m_re: Vec<f64>,
    m_im: Vec<f64>,
    packed_re_64: Vec<f64>,
    packed_im_64: Vec<f64>,
    packed_re_f: Vec<F>,
    packed_im_f: Vec<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ZcholQrHostWork<F> {
    fn new(max_jb: usize) -> Self {
        let n2 = max_jb * max_jb;
        let packed_len = 3 * n2 + max_jb;
        let zf = F::new(0.0_f32);
        Self {
            r1_re: vec![0.0; n2],
            r1_im: vec![0.0; n2],
            r1_inv_re: vec![0.0; n2],
            r1_inv_im: vec![0.0; n2],
            r1_inv_re_f: vec![zf; n2],
            r1_inv_im_f: vec![zf; n2],
            r2_re: vec![0.0; n2],
            r2_im: vec![0.0; n2],
            r2_inv_re: vec![0.0; n2],
            r2_inv_im: vec![0.0; n2],
            r_raw_re: vec![0.0; n2],
            r_raw_im: vec![0.0; n2],
            q1_re: vec![0.0; n2],
            q1_im: vec![0.0; n2],
            q2_re: vec![0.0; n2],
            q2_im: vec![0.0; n2],
            t_re: vec![0.0; n2],
            t_im: vec![0.0; n2],
            m_re: vec![0.0; n2],
            m_im: vec![0.0; n2],
            packed_re_64: vec![0.0; packed_len],
            packed_im_64: vec![0.0; packed_len],
            packed_re_f: vec![zf; packed_len],
            packed_im_f: vec![zf; packed_len],
        }
    }
}

#[inline(always)]
#[allow(clippy::eq_op)]
fn zchol_convert_f64_to_f<F: Float + CubeElement + num_traits::Float>(
    src: &[f64],
    dst: &mut [F],
) -> bool {
    let mut finite_acc = 0.0f64;
    if core::mem::size_of::<F>() == 4 {
        let mut tmp = [0.0f32; 256];
        let mut off = 0usize;
        while off < src.len() {
            let chunk = (src.len() - off).min(256);
            for i in 0..chunk {
                let v = src[off + i];
                finite_acc += v - v;
                tmp[i] = v as f32;
            }
            let src_f = F::from_bytes(f32::as_bytes(&tmp[..chunk]));
            dst[off..off + chunk].copy_from_slice(src_f);
            off += chunk;
        }
    } else if core::mem::size_of::<F>() == 8 {
        for &v in src {
            finite_acc += v - v;
        }
        let src_f = F::from_bytes(f64::as_bytes(src));
        dst.copy_from_slice(src_f);
    } else {
        let zero_f = F::new(0.0_f32);
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            finite_acc += v - v;
            *d = <F as num_traits::NumCast>::from(v).unwrap_or(zero_f);
        }
    }
    finite_acc == 0.0
}

#[inline(always)]
#[allow(clippy::eq_op)]
fn zchol_unpack_upper_to_f64<F: Float + CubeElement + num_traits::Float>(
    src: &[F],
    dst: &mut [f64],
    jb: usize,
) -> bool {
    let mut finite_acc = 0.0f64;
    if core::mem::size_of::<F>() == 4 {
        let s32 = f32::from_bytes(F::as_bytes(&src[..jb * jb]));
        for c in 0..jb {
            let col = c * jb;
            let len = c + 1;
            for (d, &s) in dst[col..col + len]
                .iter_mut()
                .zip(s32[col..col + len].iter())
            {
                let v = s as f64;
                finite_acc += v - v;
                *d = v;
            }
        }
    } else if core::mem::size_of::<F>() == 8 {
        let s64 = f64::from_bytes(F::as_bytes(&src[..jb * jb]));
        for c in 0..jb {
            let col = c * jb;
            let len = c + 1;
            for (d, &v) in dst[col..col + len]
                .iter_mut()
                .zip(s64[col..col + len].iter())
            {
                finite_acc += v - v;
                *d = v;
            }
        }
    } else {
        for c in 0..jb {
            let col = c * jb;
            for r in 0..c + 1 {
                let v = num_traits::ToPrimitive::to_f64(&src[r + col]).unwrap_or(f64::NAN);
                finite_acc += v - v;
                dst[r + col] = v;
            }
        }
    }
    finite_acc == 0.0
}

#[inline(always)]
#[allow(clippy::eq_op)]
fn zchol_unpack_full_to_f64<F: Float + CubeElement + num_traits::Float>(
    src: &[F],
    dst: &mut [f64],
) -> bool {
    let mut finite_acc = 0.0f64;
    if core::mem::size_of::<F>() == 4 {
        let s32 = f32::from_bytes(F::as_bytes(src));
        for (d, &s) in dst.iter_mut().zip(s32.iter()) {
            let v = s as f64;
            finite_acc += v - v;
            *d = v;
        }
    } else if core::mem::size_of::<F>() == 8 {
        let s64 = f64::from_bytes(F::as_bytes(src));
        for (d, &v) in dst.iter_mut().zip(s64.iter()) {
            finite_acc += v - v;
            *d = v;
        }
    } else {
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            let v = num_traits::ToPrimitive::to_f64(s).unwrap_or(f64::NAN);
            finite_acc += v - v;
            *d = v;
        }
    }
    finite_acc == 0.0
}

/// Checked upper-triangular Hermitian Cholesky `R^H * R = G` in-place (column-major `jb x jb`),
/// producing positive real diagonal `R[j, j] > 0`.
#[inline(always)]
fn zchol_upper_inplace(
    r_re: &mut [f64],
    r_im: &mut [f64],
    jb: usize,
    cond_check: Option<(&[f64], f64, f64)>,
) -> bool {
    for j in 0..jb {
        let jcol = j * jb;
        let mut d = r_re[j + jcol];
        for p in 0..j {
            let pr = r_re[p + jcol];
            let pi = r_im[p + jcol];
            d = (-pr).mul_add(pr, (-pi).mul_add(pi, d));
        }
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        if let Some((orig_diag, rel_thresh, min_diag)) = cond_check
            && (d <= min_diag || d <= rel_thresh * orig_diag[j])
        {
            return false;
        }
        let diag = d.sqrt();
        r_re[j + jcol] = diag;
        r_im[j + jcol] = 0.0;
        let inv_diag = 1.0 / diag;
        for c in j + 1..jb {
            let ccol = c * jb;
            let mut sum_r = r_re[j + ccol];
            let mut sum_i = r_im[j + ccol];
            for p in 0..j {
                let pr = r_re[p + jcol];
                let pi = r_im[p + jcol];
                let cr = r_re[p + ccol];
                let ci = r_im[p + ccol];
                // Subtract conj(R[p, j]) * R[p, c] = (pr*cr + pi*ci) + i*(pr*ci - pi*cr).
                sum_r = (-pr).mul_add(cr, (-pi).mul_add(ci, sum_r));
                sum_i = (-pr).mul_add(ci, pi.mul_add(cr, sum_i));
            }
            r_re[j + ccol] = sum_r * inv_diag;
            r_im[j + ccol] = sum_i * inv_diag;
        }
    }
    true
}

/// Invert upper-triangular complex matrix `R` with positive real diagonal into `inv`.
#[inline(always)]
fn ztrtri_upper_colmajor(
    r_re: &[f64],
    r_im: &[f64],
    inv_re: &mut [f64],
    inv_im: &mut [f64],
    jb: usize,
) {
    let n2 = jb * jb;
    inv_re[..n2].fill(0.0);
    inv_im[..n2].fill(0.0);
    for c in 0..jb {
        let ccol = c * jb;
        inv_re[c + ccol] = 1.0 / r_re[c + ccol];
        inv_im[c + ccol] = 0.0;
        for r in (0..c).rev() {
            let mut acc_r = 0.0f64;
            let mut acc_i = 0.0f64;
            for p in r + 1..=c {
                let rr = r_re[r + p * jb];
                let ri = r_im[r + p * jb];
                let ir = inv_re[p + ccol];
                let ii = inv_im[p + ccol];
                acc_r = rr.mul_add(ir, (-ri).mul_add(ii, acc_r));
                acc_i = rr.mul_add(ii, ri.mul_add(ir, acc_i));
            }
            let neg_inv_rr = -1.0 / r_re[r + r * jb];
            inv_re[r + ccol] = acc_r * neg_inv_rr;
            inv_im[r + ccol] = acc_i * neg_inv_rr;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn zcholqr_pass1_core(
    r1_re: &mut [f64],
    r1_im: &mut [f64],
    r1_inv_re: &mut [f64],
    r1_inv_im: &mut [f64],
    orig_diag: &[f64],
    jb: usize,
    min_diag: f64,
    rel_thresh: f64,
) -> bool {
    if !zchol_upper_inplace(r1_re, r1_im, jb, Some((orig_diag, rel_thresh, min_diag))) {
        return false;
    }
    ztrtri_upper_colmajor(r1_re, r1_im, r1_inv_re, r1_inv_im, jb);
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn zcholqr_pass1_core_avx2(
    r1_re: &mut [f64],
    r1_im: &mut [f64],
    r1_inv_re: &mut [f64],
    r1_inv_im: &mut [f64],
    orig_diag: &[f64],
    jb: usize,
    min_diag: f64,
    rel_thresh: f64,
) -> bool {
    zcholqr_pass1_core(
        r1_re, r1_im, r1_inv_re, r1_inv_im, orig_diag, jb, min_diag, rel_thresh,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn zcholqr_pass2_core(
    r1_re: &[f64],
    r1_im: &[f64],
    r2_re: &mut [f64],
    r2_im: &mut [f64],
    r2_inv_re: &mut [f64],
    r2_inv_im: &mut [f64],
    r_raw_re: &mut [f64],
    r_raw_im: &mut [f64],
    q1_re: &[f64],
    q1_im: &[f64],
    q2_re: &mut [f64],
    q2_im: &mut [f64],
    t_re: &mut [f64],
    t_im: &mut [f64],
    m_re: &mut [f64],
    m_im: &mut [f64],
    sign_re: &mut [f64; 128],
    sign_im: &mut [f64; 128],
    tau_re: &mut [f64; 128],
    tau_im: &mut [f64; 128],
    jb: usize,
    max_m_abs: f64,
) -> bool {
    let n2 = jb * jb;

    // 1. Checked Hermitian Cholesky R_2 = chol(G_2).
    if !zchol_upper_inplace(r2_re, r2_im, jb, None) {
        return false;
    }

    // 2. R_2^{-1} (upper triangular) and R_raw = R_2 * R_1 (upper triangular).
    ztrtri_upper_colmajor(r2_re, r2_im, r2_inv_re, r2_inv_im, jb);
    for c in 0..jb {
        let ccol = c * jb;
        let clen = c + 1;
        r_raw_re[ccol..ccol + clen].fill(0.0);
        r_raw_im[ccol..ccol + clen].fill(0.0);
        for q in 0..clen {
            let a_r = r1_re[q + ccol];
            let a_i = r1_im[q + ccol];
            let qcol = q * jb;
            for r in 0..=q {
                let b_r = r2_re[r + qcol];
                let b_i = r2_im[r + qcol];
                r_raw_re[r + ccol] = b_r.mul_add(a_r, (-b_i).mul_add(a_i, r_raw_re[r + ccol]));
                r_raw_im[r + ccol] = b_r.mul_add(a_i, b_i.mul_add(a_r, r_raw_im[r + ccol]));
            }
        }
    }

    // 3. Q_{2,top} = Q_{1,top} * R_2^{-1}.
    for c in 0..jb {
        let ccol = c * jb;
        let a0_r = r2_inv_re[ccol];
        let a0_i = r2_inv_im[ccol];
        for r in 0..jb {
            let qr = q1_re[r];
            let qi = q1_im[r];
            q2_re[r + ccol] = qr * a0_r - qi * a0_i;
            q2_im[r + ccol] = qr * a0_i + qi * a0_r;
        }
        for q in 1..=c {
            let a_r = r2_inv_re[q + ccol];
            let a_i = r2_inv_im[q + ccol];
            let qcol = q * jb;
            for r in 0..jb {
                let qr = q1_re[r + qcol];
                let qi = q1_im[r + qcol];
                q2_re[r + ccol] = qr.mul_add(a_r, (-qi).mul_add(a_i, q2_re[r + ccol]));
                q2_im[r + ccol] = qr.mul_add(a_i, qi.mul_add(a_r, q2_im[r + ccol]));
            }
        }
    }

    // 4. Complex Ballard signed LU in-place: Q_{2,top} - S = Y_1 * U (Y_1 unit lower, U upper).
    for j in 0..jb {
        let jcol = j * jb;
        let wr = q2_re[j + jcol];
        let wi = q2_im[j + jcol];
        let mag = wr.hypot(wi);
        let (sr, si) = if mag > 0.0 {
            (-wr / mag, -wi / mag)
        } else {
            (-1.0, 0.0)
        };
        let ur = wr - sr;
        let ui = wi - si;
        let u_mag = ur.hypot(ui);
        if !ur.is_finite() || !ui.is_finite() || u_mag < 0.5 {
            return false;
        }
        sign_re[j] = sr;
        sign_im[j] = si;
        // tau_j = -U[j,j] * conj(S_j)
        tau_re[j] = -(ur * sr + ui * si);
        tau_im[j] = -(ui * sr - ur * si);
        q2_re[j + jcol] = ur;
        q2_im[j + jcol] = ui;

        let inv_denom = 1.0 / (ur * ur + ui * ui);
        let inv_ur = ur * inv_denom;
        let inv_ui = -ui * inv_denom;
        for r in j + 1..jb {
            let qr = q2_re[r + jcol];
            let qi = q2_im[r + jcol];
            q2_re[r + jcol] = qr * inv_ur - qi * inv_ui;
            q2_im[r + jcol] = qr * inv_ui + qi * inv_ur;
        }

        let rem = jb - j - 1;
        if rem > 0 {
            let (left_re, right_re) = q2_re[..n2].split_at_mut((j + 1) * jb);
            let (left_im, right_im) = q2_im[..n2].split_at_mut((j + 1) * jb);
            let y_re_col = &left_re[jcol + j + 1..jcol + jb];
            let y_im_col = &left_im[jcol + j + 1..jcol + jb];
            for c_rel in 0..rem {
                let c_re = &mut right_re[c_rel * jb..(c_rel + 1) * jb];
                let c_im = &mut right_im[c_rel * jb..(c_rel + 1) * jb];
                let neg_ur = -c_re[j];
                let neg_ui = -c_im[j];
                for r_rel in 0..rem {
                    let yr = y_re_col[r_rel];
                    let yi = y_im_col[r_rel];
                    let r = j + 1 + r_rel;
                    c_re[r] = yr.mul_add(neg_ur, (-yi).mul_add(neg_ui, c_re[r]));
                    c_im[r] = yr.mul_add(neg_ui, yi.mul_add(neg_ur, c_im[r]));
                }
            }
        }
    }

    // 5. Upper-triangular T satisfying T * Y_1^H = -U * S^H.
    for c in 0..jb {
        let ccol = c * jb;
        let clen = c + 1;
        // -conj(s_c) = -sr + i*si
        let neg_csr = -sign_re[c];
        let neg_csi = sign_im[c];
        let (left_tre, right_tre) = t_re[..n2].split_at_mut(ccol);
        let (left_tim, right_tim) = t_im[..n2].split_at_mut(ccol);
        let dst_re = &mut right_tre[..jb];
        let dst_im = &mut right_tim[..jb];
        for r in 0..clen {
            let ur = q2_re[r + ccol];
            let ui = q2_im[r + ccol];
            dst_re[r] = ur * neg_csr - ui * neg_csi;
            dst_im[r] = ur * neg_csi + ui * neg_csr;
        }
        dst_re[clen..jb].fill(0.0);
        dst_im[clen..jb].fill(0.0);
        for q in 0..c {
            // -conj(Y_1[c, q]) = -yr + i*yi
            let neg_cyr = -q2_re[c + q * jb];
            let neg_cyi = q2_im[c + q * jb];
            let qcol = q * jb;
            for r in 0..=q {
                let tr = left_tre[r + qcol];
                let ti = left_tim[r + qcol];
                dst_re[r] = tr.mul_add(neg_cyr, (-ti).mul_add(neg_cyi, dst_re[r]));
                dst_im[r] = tr.mul_add(neg_cyi, ti.mul_add(neg_cyr, dst_im[r]));
            }
        }
    }

    // 6. Fused upper-triangular M = R_2^{-1} * U^{-1} via M * U = R_2^{-1}.
    let mut m_max = 0.0f64;
    for c in 0..jb {
        let ccol = c * jb;
        let clen = c + 1;
        let (left_mre, right_mre) = m_re[..n2].split_at_mut(ccol);
        let (left_mim, right_mim) = m_im[..n2].split_at_mut(ccol);
        let dst_re = &mut right_mre[..jb];
        let dst_im = &mut right_mim[..jb];
        dst_re[..clen].copy_from_slice(&r2_inv_re[ccol..ccol + clen]);
        dst_im[..clen].copy_from_slice(&r2_inv_im[ccol..ccol + clen]);
        dst_re[clen..jb].fill(0.0);
        dst_im[clen..jb].fill(0.0);

        for q in 0..c {
            let neg_ur = -q2_re[q + ccol];
            let neg_ui = -q2_im[q + ccol];
            let qcol = q * jb;
            for r in 0..=q {
                let mr = left_mre[r + qcol];
                let mi = left_mim[r + qcol];
                dst_re[r] = mr.mul_add(neg_ur, (-mi).mul_add(neg_ui, dst_re[r]));
                dst_im[r] = mr.mul_add(neg_ui, mi.mul_add(neg_ur, dst_im[r]));
            }
        }

        let ur = q2_re[c + ccol];
        let ui = q2_im[c + ccol];
        let inv_d = 1.0 / (ur * ur + ui * ui);
        let inv_ur = ur * inv_d;
        let inv_ui = -ui * inv_d;
        for r in 0..clen {
            let mr = dst_re[r];
            let mi = dst_im[r];
            let nr = mr * inv_ur - mi * inv_ui;
            let ni = mr * inv_ui + mi * inv_ur;
            dst_re[r] = nr;
            dst_im[r] = ni;
            let av = nr.abs().max(ni.abs());
            if av > m_max {
                m_max = av;
            }
        }
    }
    m_max.is_finite() && m_max <= max_m_abs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn zcholqr_pass2_core_avx2(
    r1_re: &[f64],
    r1_im: &[f64],
    r2_re: &mut [f64],
    r2_im: &mut [f64],
    r2_inv_re: &mut [f64],
    r2_inv_im: &mut [f64],
    r_raw_re: &mut [f64],
    r_raw_im: &mut [f64],
    q1_re: &[f64],
    q1_im: &[f64],
    q2_re: &mut [f64],
    q2_im: &mut [f64],
    t_re: &mut [f64],
    t_im: &mut [f64],
    m_re: &mut [f64],
    m_im: &mut [f64],
    sign_re: &mut [f64; 128],
    sign_im: &mut [f64; 128],
    tau_re: &mut [f64; 128],
    tau_im: &mut [f64; 128],
    jb: usize,
    max_m_abs: f64,
) -> bool {
    zcholqr_pass2_core(
        r1_re, r1_im, r2_re, r2_im, r2_inv_re, r2_inv_im, r_raw_re, r_raw_im, q1_re, q1_im, q2_re,
        q2_im, t_re, t_im, m_re, m_im, sign_re, sign_im, tau_re, tau_im, jb, max_m_abs,
    )
}

/// CPU `f64` Pass-1 checked Hermitian Cholesky `R_1` and upper-triangular inverse `R_1^{-1}` for
/// `G_1 = A_p^H * A_p`.
fn zcholqr_host_pass1<F: Float + CubeElement + num_traits::Float>(
    g1_re_slice: &[F],
    g1_im_slice: &[F],
    jb: usize,
    min_diag: f64,
    max_diag: f64,
    rel_thresh: f64,
    work: &mut ZcholQrHostWork<F>,
) -> bool {
    let n2 = jb * jb;
    if g1_re_slice.len() < n2 || g1_im_slice.len() < n2 || jb > 128 {
        return false;
    }
    if !zchol_unpack_upper_to_f64(g1_re_slice, &mut work.r1_re[..n2], jb)
        || !zchol_unpack_upper_to_f64(g1_im_slice, &mut work.r1_im[..n2], jb)
    {
        return false;
    }
    let mut orig_diag = [0.0f64; 128];
    for c in 0..jb {
        let d = work.r1_re[c + c * jb];
        if !d.is_finite() || d <= min_diag || d > max_diag {
            return false;
        }
        orig_diag[c] = d;
        work.r1_im[c + c * jb] = 0.0;
    }

    #[cfg(target_arch = "x86_64")]
    let ok = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        unsafe {
            zcholqr_pass1_core_avx2(
                &mut work.r1_re[..n2],
                &mut work.r1_im[..n2],
                &mut work.r1_inv_re[..n2],
                &mut work.r1_inv_im[..n2],
                &orig_diag[..jb],
                jb,
                min_diag,
                rel_thresh,
            )
        }
    } else {
        zcholqr_pass1_core(
            &mut work.r1_re[..n2],
            &mut work.r1_im[..n2],
            &mut work.r1_inv_re[..n2],
            &mut work.r1_inv_im[..n2],
            &orig_diag[..jb],
            jb,
            min_diag,
            rel_thresh,
        )
    };
    #[cfg(not(target_arch = "x86_64"))]
    let ok = zcholqr_pass1_core(
        &mut work.r1_re[..n2],
        &mut work.r1_im[..n2],
        &mut work.r1_inv_re[..n2],
        &mut work.r1_inv_im[..n2],
        &orig_diag[..jb],
        jb,
        min_diag,
        rel_thresh,
    );
    if !ok {
        return false;
    }

    zchol_convert_f64_to_f(&work.r1_inv_re[..n2], &mut work.r1_inv_re_f[..n2])
        && zchol_convert_f64_to_f(&work.r1_inv_im[..n2], &mut work.r1_inv_im_f[..n2])
}

/// CPU `f64` Pass-2 Hermitian Cholesky + Complex Ballard Householder Reconstruction + fused
/// lower-reflector transform `M = R_2^{-1} * U^{-1}`.
fn zcholqr_host_pass2_and_reconstruct<F: Float + CubeElement + num_traits::Float>(
    g2_q1_re_slice: &[F],
    g2_q1_im_slice: &[F],
    jb: usize,
    max_m_abs: f64,
    work: &mut ZcholQrHostWork<F>,
) -> bool {
    let n2 = jb * jb;
    if g2_q1_re_slice.len() < 2 * n2 || g2_q1_im_slice.len() < 2 * n2 || jb > 128 {
        return false;
    }
    if !zchol_unpack_upper_to_f64(&g2_q1_re_slice[..n2], &mut work.r2_re[..n2], jb)
        || !zchol_unpack_upper_to_f64(&g2_q1_im_slice[..n2], &mut work.r2_im[..n2], jb)
        || !zchol_unpack_full_to_f64(&g2_q1_re_slice[n2..2 * n2], &mut work.q1_re[..n2])
        || !zchol_unpack_full_to_f64(&g2_q1_im_slice[n2..2 * n2], &mut work.q1_im[..n2])
    {
        return false;
    }
    for c in 0..jb {
        work.r2_im[c + c * jb] = 0.0;
    }

    let mut sign_re = [0.0f64; 128];
    let mut sign_im = [0.0f64; 128];
    let mut tau_re = [0.0f64; 128];
    let mut tau_im = [0.0f64; 128];

    #[cfg(target_arch = "x86_64")]
    let ok = if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        unsafe {
            zcholqr_pass2_core_avx2(
                &work.r1_re[..n2],
                &work.r1_im[..n2],
                &mut work.r2_re[..n2],
                &mut work.r2_im[..n2],
                &mut work.r2_inv_re[..n2],
                &mut work.r2_inv_im[..n2],
                &mut work.r_raw_re[..n2],
                &mut work.r_raw_im[..n2],
                &work.q1_re[..n2],
                &work.q1_im[..n2],
                &mut work.q2_re[..n2],
                &mut work.q2_im[..n2],
                &mut work.t_re[..n2],
                &mut work.t_im[..n2],
                &mut work.m_re[..n2],
                &mut work.m_im[..n2],
                &mut sign_re,
                &mut sign_im,
                &mut tau_re,
                &mut tau_im,
                jb,
                max_m_abs,
            )
        }
    } else {
        zcholqr_pass2_core(
            &work.r1_re[..n2],
            &work.r1_im[..n2],
            &mut work.r2_re[..n2],
            &mut work.r2_im[..n2],
            &mut work.r2_inv_re[..n2],
            &mut work.r2_inv_im[..n2],
            &mut work.r_raw_re[..n2],
            &mut work.r_raw_im[..n2],
            &work.q1_re[..n2],
            &work.q1_im[..n2],
            &mut work.q2_re[..n2],
            &mut work.q2_im[..n2],
            &mut work.t_re[..n2],
            &mut work.t_im[..n2],
            &mut work.m_re[..n2],
            &mut work.m_im[..n2],
            &mut sign_re,
            &mut sign_im,
            &mut tau_re,
            &mut tau_im,
            jb,
            max_m_abs,
        )
    };
    #[cfg(not(target_arch = "x86_64"))]
    let ok = zcholqr_pass2_core(
        &work.r1_re[..n2],
        &work.r1_im[..n2],
        &mut work.r2_re[..n2],
        &mut work.r2_im[..n2],
        &mut work.r2_inv_re[..n2],
        &mut work.r2_inv_im[..n2],
        &mut work.r_raw_re[..n2],
        &mut work.r_raw_im[..n2],
        &work.q1_re[..n2],
        &work.q1_im[..n2],
        &mut work.q2_re[..n2],
        &mut work.q2_im[..n2],
        &mut work.t_re[..n2],
        &mut work.t_im[..n2],
        &mut work.m_re[..n2],
        &mut work.m_im[..n2],
        &mut sign_re,
        &mut sign_im,
        &mut tau_re,
        &mut tau_im,
        jb,
        max_m_abs,
    );
    if !ok {
        return false;
    }

    // Pack [A_top (n2) | T (n2) | M (n2) | tau (jb)] into contiguous f64 then F slices.
    let packed_len = 3 * n2 + jb;
    for c in 0..jb {
        let ccol = c * jb;
        for r in 0..=c {
            let sr = sign_re[r];
            let si = sign_im[r];
            let rr = work.r_raw_re[r + ccol];
            let ri = work.r_raw_im[r + ccol];
            work.packed_re_64[r + ccol] = sr * rr - si * ri;
            work.packed_im_64[r + ccol] = sr * ri + si * rr;
        }
        for r in c + 1..jb {
            work.packed_re_64[r + ccol] = work.q2_re[r + ccol];
            work.packed_im_64[r + ccol] = work.q2_im[r + ccol];
        }
    }
    work.packed_re_64[n2..2 * n2].copy_from_slice(&work.t_re[..n2]);
    work.packed_im_64[n2..2 * n2].copy_from_slice(&work.t_im[..n2]);
    work.packed_re_64[2 * n2..3 * n2].copy_from_slice(&work.m_re[..n2]);
    work.packed_im_64[2 * n2..3 * n2].copy_from_slice(&work.m_im[..n2]);
    work.packed_re_64[3 * n2..packed_len].copy_from_slice(&tau_re[..jb]);
    work.packed_im_64[3 * n2..packed_len].copy_from_slice(&tau_im[..jb]);

    zchol_convert_f64_to_f(
        &work.packed_re_64[..packed_len],
        &mut work.packed_re_f[..packed_len],
    ) && zchol_convert_f64_to_f(
        &work.packed_im_64[..packed_len],
        &mut work.packed_im_f[..packed_len],
    )
}

/// Extract a sub-panel's unit-lower-trapezoidal reflector columns `c0..c0+cb` directly into a
/// macro-panel `Y` (`m_rem x jb`, `ld = y_ld`), zeroing rows `0..c0+c`, setting `1` on the
/// diagonal `r == c0+c`, and copying strictly-lower entries from `A`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_unit_lower_y_panel_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    y_row_off_u32: u32,
    y_ld_u32: u32,
    cb_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let y_ld = y_ld_u32 as usize;
    let cb = cb_u32 as usize;
    let total = y_ld * cb;
    if tid < total {
        let r = tid % y_ld;
        let c = tid / y_ld;
        let y_row_off = y_row_off_u32 as usize;
        let diag = y_row_off + c;
        let dst = r + (y_row_off + c) * y_ld;
        if r > diag {
            let lr = r - y_row_off;
            let src = a_off_u32 as usize + lr + c * (lda_u32 as usize);
            y_re[dst] = a_re[src];
            y_im[dst] = a_im[src];
        } else if r == diag {
            y_re[dst] = F::new(1.0_f32);
            y_im[dst] = F::new(0.0_f32);
        } else {
            y_re[dst] = F::new(0.0_f32);
            y_im[dst] = F::new(0.0_f32);
        }
    }
}

/// Extract the unit-lower-trapezoidal reflector matrix `Y` (`m_rem x jb`) from packed QR `A`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_unit_lower_y_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    m_rem_u32: u32,
    jb_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let m_rem = m_rem_u32 as usize;
    let total = m_rem * (jb_u32 as usize);
    if tid < total {
        let r = tid % m_rem;
        let c = tid / m_rem;
        if r > c {
            let idx = a_off_u32 as usize + r + c * (lda_u32 as usize);
            y_re[tid] = a_re[idx];
            y_im[tid] = a_im[idx];
        } else if r == c {
            y_re[tid] = F::new(1.0_f32);
            y_im[tid] = F::new(0.0_f32);
        } else {
            y_re[tid] = F::new(0.0_f32);
            y_im[tid] = F::new(0.0_f32);
        }
    }
}

/// Single-CTA GPU compact-WY triangular factor builder (`zlarft`):
/// Given the upper triangle of `Y^H Y` in `t_re, t_im` (`jb x jb`, `ld = ldt`, `jb <= 32`)
/// and `tau[tau_off..tau_off+jb]`, builds upper-triangular `T` (`jb x jb`) in-place
/// such that `H_0 H_1 ··· H_{jb-1} = I - Y T Yᴴ`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlarft_from_gram_kernel<F: Float>(
    t_re: &mut [F],
    t_im: &mut [F],
    tau_re: &[F],
    tau_im: &[F],
    t_off_u32: u32,
    ldt_u32: u32,
    tau_off_u32: u32,
    jb_u32: u32,
) {
    let jb = jb_u32 as usize;
    let t_off = t_off_u32 as usize;
    let ldt = ldt_u32 as usize;
    let tau_off = tau_off_u32 as usize;
    let tid = UNIT_POS_X as usize;

    let mut sr = Shared::<[F]>::new_slice(1024usize);
    let mut si = Shared::<[F]>::new_slice(1024usize);
    let mut vr = Shared::<[F]>::new_slice(32usize);
    let mut vi = Shared::<[F]>::new_slice(32usize);

    let total = jb * jb;
    let stride = CUBE_DIM_X as usize;
    let mut idx = tid;
    while idx < total {
        let r = idx % jb;
        let c = idx / jb;
        if r < c {
            sr[r + c * 32usize] = t_re[t_off + r + c * ldt];
            si[r + c * 32usize] = t_im[t_off + r + c * ldt];
        } else {
            sr[r + c * 32usize] = F::new(0.0_f32);
            si[r + c * 32usize] = F::new(0.0_f32);
        }
        idx += stride;
    }
    sync_cube();

    let mut k = 0usize;
    while k < jb {
        let tr = tau_re[tau_off + k];
        let ti = tau_im[tau_off + k];
        if tid < k {
            let gr = sr[tid + k * 32usize];
            let gi = si[tid + k * 32usize];
            vr[tid] = -(tr * gr - ti * gi);
            vi[tid] = -(tr * gi + ti * gr);
        }
        sync_cube();

        if tid < k {
            let mut sum_r = F::new(0.0_f32);
            let mut sum_i = F::new(0.0_f32);
            let mut j = tid;
            while j < k {
                let a_r = sr[tid + j * 32usize];
                let a_i = si[tid + j * 32usize];
                let b_r = vr[j];
                let b_i = vi[j];
                sum_r += a_r * b_r - a_i * b_i;
                sum_i += a_r * b_i + a_i * b_r;
                j += 1usize;
            }
            sr[tid + k * 32usize] = sum_r;
            si[tid + k * 32usize] = sum_i;
        }
        if tid == 0 {
            sr[k + k * 32usize] = tr;
            si[k + k * 32usize] = ti;
        }
        sync_cube();
        k += 1usize;
    }

    let mut w = tid;
    while w < total {
        let r = w % jb;
        let c = w / jb;
        t_re[t_off + r + c * ldt] = sr[r + c * 32usize];
        t_im[t_off + r + c * ldt] = si[r + c * 32usize];
        w += stride;
    }
}

/// Fused single-launch SMEM kernel for `W2 = op(T) * W1` where `T` is upper triangular `jb x jb`
/// (`jb <= 32`) and `W1, W2` are `jb x n_c` (`ld = jb`).
///
/// Replaces 4 real GEMM launches on skinny `32 x n_c` matrices with 1 coalesced SMEM launch
/// (`12.6 KB` SMEM in `f32`, `25.3 KB` in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlarfb_apply_t_left_kernel<F: Float>(
    t_re: &[F],
    t_im: &[F],
    w1_re: &[F],
    w1_im: &[F],
    w2_re: &mut [F],
    w2_im: &mut [F],
    jb_u32: u32,
    n_c_u32: u32,
    #[comptime] conj_trans_t: bool,
) {
    let jb = jb_u32 as usize;
    let n_c = n_c_u32 as usize;
    let tx = UNIT_POS_X as usize; // 0..32 row
    let ty = UNIT_POS_Y as usize; // 0..8 -> 2 cols/thread = 16 cols/CTA
    let tid = ty * 32usize + tx;

    let mut st_re = Shared::<[F]>::new_slice(32usize * ZGEQRF_T_STRIDE);
    let mut st_im = Shared::<[F]>::new_slice(32usize * ZGEQRF_T_STRIDE);
    let mut sw_re = Shared::<[F]>::new_slice(16usize * ZGEQRF_T_STRIDE);
    let mut sw_im = Shared::<[F]>::new_slice(16usize * ZGEQRF_T_STRIDE);

    // Load upper-triangular T into SMEM (r <= c).
    let total_t = jb * jb;
    let mut idx = tid;
    while idx < total_t {
        let r = idx % jb;
        let c = idx / jb;
        st_re[r + c * ZGEQRF_T_STRIDE] = t_re[idx];
        st_im[r + c * ZGEQRF_T_STRIDE] = t_im[idx];
        idx += 256usize;
    }

    let col_base = (CUBE_POS_X as usize) * 16usize;
    let c0 = col_base + ty;
    let c1 = c0 + 8usize;
    if tx < jb {
        if c0 < n_c {
            sw_re[tx + ty * ZGEQRF_T_STRIDE] = w1_re[tx + c0 * jb];
            sw_im[tx + ty * ZGEQRF_T_STRIDE] = w1_im[tx + c0 * jb];
        }
        if c1 < n_c {
            sw_re[tx + (ty + 8usize) * ZGEQRF_T_STRIDE] = w1_re[tx + c1 * jb];
            sw_im[tx + (ty + 8usize) * ZGEQRF_T_STRIDE] = w1_im[tx + c1 * jb];
        }
    }
    sync_cube();

    if tx < jb {
        let mut s0r = F::new(0.0_f32);
        let mut s0i = F::new(0.0_f32);
        let mut s1r = F::new(0.0_f32);
        let mut s1i = F::new(0.0_f32);
        if comptime!(!conj_trans_t) {
            // T is upper triangular: sum k = tx..jb of T[tx, k] * W1[k, col]
            let mut k = tx;
            while k < jb {
                let tr = st_re[tx + k * ZGEQRF_T_STRIDE];
                let ti = st_im[tx + k * ZGEQRF_T_STRIDE];
                let w0r = sw_re[k + ty * ZGEQRF_T_STRIDE];
                let w0i = sw_im[k + ty * ZGEQRF_T_STRIDE];
                s0r += tr * w0r - ti * w0i;
                s0i += tr * w0i + ti * w0r;
                let w1r = sw_re[k + (ty + 8usize) * ZGEQRF_T_STRIDE];
                let w1i = sw_im[k + (ty + 8usize) * ZGEQRF_T_STRIDE];
                s1r += tr * w1r - ti * w1i;
                s1i += tr * w1i + ti * w1r;
                k += 1usize;
            }
        } else {
            // T^H is lower triangular: sum k = 0..=tx of conj(T[k, tx]) * W1[k, col]
            let mut k = 0usize;
            while k <= tx {
                let tr = st_re[k + tx * ZGEQRF_T_STRIDE];
                let ti = -st_im[k + tx * ZGEQRF_T_STRIDE];
                let w0r = sw_re[k + ty * ZGEQRF_T_STRIDE];
                let w0i = sw_im[k + ty * ZGEQRF_T_STRIDE];
                s0r += tr * w0r - ti * w0i;
                s0i += tr * w0i + ti * w0r;
                let w1r = sw_re[k + (ty + 8usize) * ZGEQRF_T_STRIDE];
                let w1i = sw_im[k + (ty + 8usize) * ZGEQRF_T_STRIDE];
                s1r += tr * w1r - ti * w1i;
                s1i += tr * w1i + ti * w1r;
                k += 1usize;
            }
        }
        if c0 < n_c {
            w2_re[tx + c0 * jb] = s0r;
            w2_im[tx + c0 * jb] = s0i;
        }
        if c1 < n_c {
            w2_re[tx + c1 * jb] = s1r;
            w2_im[tx + c1 * jb] = s1i;
        }
    }
}

/// Copy a `cb x cb` upper-triangular sub-block `t_sub` into `t_macro[c0..c0+cb, c0..c0+cb]`
/// (leading dimension `t_ld`) and zero the strictly-lower strip `t_macro[c0..c0+cb, 0..c0]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcopy_t_sub_to_macro_kernel<F: Float>(
    t_sub_re: &[F],
    t_sub_im: &[F],
    t_macro_re: &mut [F],
    t_macro_im: &mut [F],
    c0_u32: u32,
    cb_u32: u32,
    t_ld_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let c0 = c0_u32 as usize;
    let cb = cb_u32 as usize;
    let t_ld = t_ld_u32 as usize;

    let total_diag = cb * cb;
    let mut i = tid;
    while i < total_diag {
        let r = i % cb;
        let c = i / cb;
        t_macro_re[(c0 + r) + (c0 + c) * t_ld] = t_sub_re[r + c * cb];
        t_macro_im[(c0 + r) + (c0 + c) * t_ld] = t_sub_im[r + c * cb];
        i += 256usize;
    }

    if c0 > 0 {
        let total_low = cb * c0;
        let mut j = tid;
        while j < total_low {
            let r = j % cb;
            let c = j / cb;
            t_macro_re[(c0 + r) + c * t_ld] = F::new(0.0_f32);
            t_macro_im[(c0 + r) + c * t_ld] = F::new(0.0_f32);
            j += 256usize;
        }
    }
}

/// Build unit-lower `Y` (`m_rem x jb`) and compact-WY `T` (`jb x jb`, `jb <= 32`) into
/// caller-provided scratch buffers using `zherk(Upper)` for the Gram matrix `Y^H Y`.
#[allow(clippy::too_many_arguments)]
fn build_panel_y_and_t_into<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_off: usize,
    lda: usize,
    tau_re: RawBuf<'_>,
    tau_im: RawBuf<'_>,
    tau_off: usize,
    m_rem: usize,
    jb: usize,
    y_re: RawBuf<'_>,
    y_im: RawBuf<'_>,
    t_re: RawBuf<'_>,
    t_im: RawBuf<'_>,
) {
    let (cc, cd) = launch_config_1d(m_rem * jb);
    unsafe {
        extract_unit_lower_y_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            a_re.as_arg(),
            a_im.as_arg(),
            y_re.as_arg(),
            y_im.as_arg(),
            a_off as u32,
            lda as u32,
            m_rem as u32,
            jb as u32,
        );
    }
    zherk_submatrix(
        client,
        Uplo::Upper,
        ComplexOp::ConjTrans,
        jb,
        m_rem,
        F::one(),
        y_re,
        y_im,
        0,
        m_rem,
        F::zero(),
        t_re,
        t_im,
        0,
        jb,
    );
    unsafe {
        zlarft_from_gram_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            t_re.as_arg(),
            t_im.as_arg(),
            tau_re.as_arg(),
            tau_im.as_arg(),
            0u32,
            jb as u32,
            tau_off as u32,
            jb as u32,
        );
    }
}

/// Apply compact-WY block reflector `(Y, T)` with explicit `(y_off, y_ld)` using preallocated
/// scratch `(w1, w2)`:
/// - `Side::Left, NoTrans`: `C ← C - Y (T (Yᴴ C))`
/// - `Side::Left, ConjTrans`: `C ← C - Y (Tᴴ (Yᴴ C))`
/// - `Side::Right, NoTrans`: `C ← C - ((C Y) T) Yᴴ`
/// - `Side::Right, ConjTrans`: `C ← C - ((C Y) Tᴴ) Yᴴ`
#[allow(clippy::too_many_arguments)]
fn apply_block_reflector_strided_with_ws<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    op: ComplexOp,
    m_c: usize,
    n_c: usize,
    jb: usize,
    y_re: RawBuf<'_>,
    y_im: RawBuf<'_>,
    y_off: usize,
    y_ld: usize,
    t_re: RawBuf<'_>,
    t_im: RawBuf<'_>,
    w1_re: RawBuf<'_>,
    w1_im: RawBuf<'_>,
    w2_re: RawBuf<'_>,
    w2_im: RawBuf<'_>,
    c_re: RawBuf<'_>,
    c_im: RawBuf<'_>,
    c_off: usize,
    ldc: usize,
) {
    if m_c == 0 || n_c == 0 || jb == 0 {
        return;
    }
    let c_one = Complex::one();
    let c_zero = Complex::zero();
    let c_neg_one = Complex::from_real(-F::one());
    let conj_t = op.is_conj();
    let t_op = if conj_t {
        ComplexOp::ConjTrans
    } else {
        ComplexOp::NoTrans
    };

    match side {
        Side::Left => {
            // W1 = Y^H * C (jb x n_c)
            zgemm_submatrix(
                client,
                ComplexOp::ConjTrans,
                ComplexOp::NoTrans,
                jb,
                n_c,
                m_c,
                c_one,
                y_re,
                y_im,
                y_off,
                y_ld,
                c_re,
                c_im,
                c_off,
                ldc,
                c_zero,
                w1_re,
                w1_im,
                0,
                jb,
            );
            // W2 = op(T) * W1 (jb x n_c)
            let max_smem = client.properties().hardware.max_shared_memory_size;
            let need_smem = 2 * (32 + 16) * ZGEQRF_T_STRIDE * core::mem::size_of::<F>();
            if jb <= 32 && need_smem <= max_smem {
                let blocks = n_c.div_ceil(16) as u32;
                unsafe {
                    zlarfb_apply_t_left_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(32, 8),
                        t_re.as_arg(),
                        t_im.as_arg(),
                        w1_re.as_arg(),
                        w1_im.as_arg(),
                        w2_re.as_arg(),
                        w2_im.as_arg(),
                        jb as u32,
                        n_c as u32,
                        conj_t,
                    );
                }
            } else {
                zgemm_submatrix(
                    client,
                    t_op,
                    ComplexOp::NoTrans,
                    jb,
                    n_c,
                    jb,
                    c_one,
                    t_re,
                    t_im,
                    0,
                    jb,
                    w1_re,
                    w1_im,
                    0,
                    jb,
                    c_zero,
                    w2_re,
                    w2_im,
                    0,
                    jb,
                );
            }
            // C -= Y * W2
            zgemm_submatrix(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                m_c,
                n_c,
                jb,
                c_neg_one,
                y_re,
                y_im,
                y_off,
                y_ld,
                w2_re,
                w2_im,
                0,
                jb,
                c_one,
                c_re,
                c_im,
                c_off,
                ldc,
            );
        }
        Side::Right => {
            // W1 = C * Y (m_c x jb)
            zgemm_submatrix(
                client,
                ComplexOp::NoTrans,
                ComplexOp::NoTrans,
                m_c,
                jb,
                n_c,
                c_one,
                c_re,
                c_im,
                c_off,
                ldc,
                y_re,
                y_im,
                y_off,
                y_ld,
                c_zero,
                w1_re,
                w1_im,
                0,
                m_c,
            );
            // W2 = W1 * op(T) (m_c x jb)
            zgemm_submatrix(
                client,
                ComplexOp::NoTrans,
                t_op,
                m_c,
                jb,
                jb,
                c_one,
                w1_re,
                w1_im,
                0,
                m_c,
                t_re,
                t_im,
                0,
                jb,
                c_zero,
                w2_re,
                w2_im,
                0,
                m_c,
            );
            // C -= W2 * Y^H
            zgemm_submatrix(
                client,
                ComplexOp::NoTrans,
                ComplexOp::ConjTrans,
                m_c,
                n_c,
                jb,
                c_neg_one,
                w2_re,
                w2_im,
                0,
                m_c,
                y_re,
                y_im,
                y_off,
                y_ld,
                c_one,
                c_re,
                c_im,
                c_off,
                ldc,
            );
        }
    }
}

/// Apply compact-WY block reflector `(Y, T)` with contiguous `Y` (`y_off = 0, y_ld = m_c/n_c`).
#[allow(clippy::too_many_arguments)]
fn apply_block_reflector_with_ws<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    op: ComplexOp,
    m_c: usize,
    n_c: usize,
    jb: usize,
    y_re: RawBuf<'_>,
    y_im: RawBuf<'_>,
    t_re: RawBuf<'_>,
    t_im: RawBuf<'_>,
    w1_re: RawBuf<'_>,
    w1_im: RawBuf<'_>,
    w2_re: RawBuf<'_>,
    w2_im: RawBuf<'_>,
    c_re: RawBuf<'_>,
    c_im: RawBuf<'_>,
    c_off: usize,
    ldc: usize,
) {
    let y_ld = match side {
        Side::Left => m_c,
        Side::Right => n_c,
    };
    apply_block_reflector_strided_with_ws::<F>(
        client, side, op, m_c, n_c, jb, y_re, y_im, 0, y_ld, t_re, t_im, w1_re, w1_im, w2_re,
        w2_im, c_re, c_im, c_off, ldc,
    );
}

/// Preallocated Multi-CTA Complex TSQR scratch buffers.
struct ZtsqrScratch<F: Float> {
    q_ld: usize,
    r_ld: usize,
    q_work: ComplexDenseMatrix<F>,
    tau_loc: ComplexDeviceVec<F>,
    r_stack: ComplexDenseMatrix<F>,
    q_tree: ComplexDenseMatrix<F>,
    r_final: ComplexDenseMatrix<F>,
    u_ws: ComplexDenseMatrix<F>,
}

/// Preallocated Complex CholeskyQR2 scratch buffers.
struct ZcholQrScratch<F: Float> {
    g1: ComplexDenseMatrix<F>,
    g2_q1: ComplexDenseMatrix<F>,
    q1: ComplexDenseMatrix<F>,
}

/// Reusable GPU scratch workspace for repeated [`zgeqrf_submatrix_with_ws`] calls
/// (e.g., large fronts inside `ComplexSparseQr::factorize`).
pub(crate) struct ZgeqrfWorkspace<F: Float> {
    ib: usize,
    macro_nb: usize,
    y_ws: ComplexDenseMatrix<F>,
    t_ws: ComplexDenseMatrix<F>,
    t_sub_ws: ComplexDenseMatrix<F>,
    g12_ws: ComplexDenseMatrix<F>,
    tmp_ws: ComplexDenseMatrix<F>,
    w1_ws: ComplexDenseMatrix<F>,
    w2_ws: ComplexDenseMatrix<F>,
    tsqr: Option<ZtsqrScratch<F>>,
    cholqr: Option<ZcholQrScratch<F>>,
}

impl<F: Float + CubeElement + num_traits::Float> ZgeqrfWorkspace<F> {
    pub(crate) fn new(client: &Client, max_m: usize, max_n: usize) -> Self {
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let elem_bytes = core::mem::size_of::<F>();
        let ib = if 2 * ZGEQRF_IB * (ZGEQRF_IB + 1) * elem_bytes + 1024 > max_smem {
            16usize
        } else {
            ZGEQRF_IB
        };
        let max_k = max_m.min(max_n);
        let macro_nb = if max_k >= 128 && max_n >= 128 {
            ib * 2
        } else {
            ib
        };
        let tsqr_min_m = if elem_bytes == 4 {
            ZTSQR_MIN_M_F32
        } else {
            ZTSQR_MIN_M_F64
        };
        let tsqr = if max_m >= tsqr_min_m {
            let q_ld = max_m | 1usize;
            let r_ld = (ZTSQR_MAX_BLOCKS * ib) | 1usize;
            Some(ZtsqrScratch {
                q_ld,
                r_ld,
                q_work: ComplexDenseMatrix::<F>::uninit(client, q_ld, ib),
                tau_loc: ComplexDeviceVec::<F>::uninit(client, ZTSQR_MAX_BLOCKS * ib),
                r_stack: ComplexDenseMatrix::<F>::uninit(client, r_ld, ib),
                q_tree: ComplexDenseMatrix::<F>::uninit(client, r_ld, ib),
                r_final: ComplexDenseMatrix::<F>::uninit(client, ib, ib),
                u_ws: ComplexDenseMatrix::<F>::uninit(client, ib, ib),
            })
        } else {
            None
        };
        let cholqr = if max_m >= ZCHOLQR_MIN_M && max_k >= 16 && macro_nb <= 128 {
            Some(ZcholQrScratch {
                g1: ComplexDenseMatrix::<F>::uninit(client, macro_nb, macro_nb),
                g2_q1: ComplexDenseMatrix::<F>::uninit(client, 2 * macro_nb, macro_nb),
                q1: ComplexDenseMatrix::<F>::uninit(client, max_m, macro_nb),
            })
        } else {
            None
        };
        Self {
            ib,
            macro_nb,
            y_ws: ComplexDenseMatrix::<F>::uninit(client, max_m.max(1), macro_nb),
            t_ws: ComplexDenseMatrix::<F>::uninit(client, macro_nb, macro_nb),
            t_sub_ws: ComplexDenseMatrix::<F>::uninit(client, ib, ib),
            g12_ws: ComplexDenseMatrix::<F>::uninit(client, macro_nb, ib),
            tmp_ws: ComplexDenseMatrix::<F>::uninit(client, macro_nb, ib),
            w1_ws: ComplexDenseMatrix::<F>::uninit(client, macro_nb, max_n.max(1)),
            w2_ws: ComplexDenseMatrix::<F>::uninit(client, macro_nb, max_n.max(1)),
            tsqr,
            cholqr,
        }
    }
}

/// Internal blocked complex Householder QR on an `m x n` submatrix (`tau` has length `min(m, n)`).
///
/// Preallocates all panel/reflector/TSQR/CholeskyQR2 workspaces once, uses adaptive BLAS-3
/// Complex CholeskyQR2 + Householder Reconstruction for tall well-conditioned macro-panels
/// (falling back seamlessly to Multi-CTA Complex TSQR / exact Householder panels on rank-deficient
/// or ill-conditioned panels), and applies `macro_nb = 64` Level-3 BLAS trailing updates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgeqrf_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    tau_re: RawBuf<'_>,
    tau_im: RawBuf<'_>,
    tau_offset: usize,
) {
    if m.min(n) == 0 {
        return;
    }
    let ws = ZgeqrfWorkspace::<F>::new(client, m, n);
    zgeqrf_submatrix_with_ws::<F>(
        client, m, n, a_re, a_im, a_offset, lda, tau_re, tau_im, tau_offset, &ws,
    );
}

/// Blocked complex Householder QR on an `m x n` submatrix using a caller-owned [`ZgeqrfWorkspace`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgeqrf_submatrix_with_ws<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    m: usize,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    tau_re: RawBuf<'_>,
    tau_im: RawBuf<'_>,
    tau_offset: usize,
    ws: &ZgeqrfWorkspace<F>,
) {
    let k_min = m.min(n);
    if k_min == 0 {
        return;
    }
    let ib = ws.ib;
    let max_smem = client.properties().hardware.max_shared_memory_size;
    let elem_bytes = core::mem::size_of::<F>();
    let macro_nb = if k_min >= 128 && n >= 128 {
        (ib * 2).min(ws.macro_nb)
    } else {
        ib
    };
    let tsqr_min_m = if elem_bytes == 4 {
        ZTSQR_MIN_M_F32
    } else {
        ZTSQR_MIN_M_F64
    };
    let (use_plane, num_warps) = plane_reduce_params(client);
    let tsqr_y2_chunk_h = if elem_bytes == 8 && max_smem < 20_480 {
        16usize
    } else {
        32usize
    };

    let (chol_min_diag, chol_max_diag, chol_rel_thresh, chol_max_m_abs) = if elem_bytes == 4 {
        (1e-24_f64, 1e24_f64, 1e-6_f64, 1e4_f64)
    } else {
        (1e-180_f64, 1e180_f64, 1e-12_f64, 1e8_f64)
    };
    let mut chol_host_work = if ws.cholqr.is_some() && m >= ZCHOLQR_MIN_M && k_min >= 16 {
        Some(ZcholQrHostWork::<F>::new(macro_nb.min(128)))
    } else {
        None
    };
    let mut chol_consecutive_fb = 0usize;

    let c_one = Complex::one();
    let c_zero = Complex::zero();
    let c_neg_one = Complex::from_real(-F::one());

    let (y_re, y_im) = ws.y_ws.raw_bufs();
    let (t_re, t_im) = ws.t_ws.raw_bufs();
    let (t_sub_re, t_sub_im) = ws.t_sub_ws.raw_bufs();
    let (g12_re, g12_im) = ws.g12_ws.raw_bufs();
    let (tmp_re, tmp_im) = ws.tmp_ws.raw_bufs();
    let (w1_re, w1_im) = ws.w1_ws.raw_bufs();
    let (w2_re, w2_im) = ws.w2_ws.raw_bufs();

    let mut j = 0usize;
    while j < k_min {
        let jb = (k_min - j).min(macro_nb);
        let m_rem = m - j;
        let n_rem = n - (j + jb);
        let use_merged = jb > ib;

        // Fast path: adaptive BLAS-3 Complex CholeskyQR2 + Householder Reconstruction across all
        // SMs. On any rank-deficiency, ill-conditioning, or overflow/underflow, `A` is untouched
        // and execution seamlessly falls through to exact Complex TSQR / Householder panels.
        let mut panel_done = false;
        if let (Some(chol), Some(host_work)) = (ws.cholqr.as_ref(), chol_host_work.as_mut())
            && chol_consecutive_fb < 2
            && m_rem >= ZCHOLQR_MIN_M
            && m_rem <= chol.q1.nrows()
            && (16..=128).contains(&jb)
            && jb <= chol.q1.ncols()
        {
            let a_panel_off = a_offset + j + j * lda;
            let n2 = jb * jb;
            let (g1_re, g1_im) = chol.g1.raw_bufs();
            let (g2_q1_re, g2_q1_im) = chol.g2_q1.raw_bufs();
            let (q1_re, q1_im) = chol.q1.raw_bufs();

            // Pass 1a: G_1 = A_p^H * A_p via BLAS-3 complex GEMM (hits 3M f64 / 4M vec4 f32).
            zgemm_submatrix(
                client,
                ComplexOp::ConjTrans,
                ComplexOp::NoTrans,
                jb,
                jb,
                m_rem,
                c_one,
                a_re,
                a_im,
                a_panel_off,
                lda,
                a_re,
                a_im,
                a_panel_off,
                lda,
                c_zero,
                g1_re,
                g1_im,
                0,
                jb,
            );

            // Pass 1b (CPU f64): single batched D2H readback + checked Hermitian Cholesky R_1 and
            // upper-triangular inverse R_1^{-1}.
            let pass1_ok = client
                .read(vec![
                    chol.g1.re().handle().clone(),
                    chol.g1.im().handle().clone(),
                ])
                .ok()
                .is_some_and(|vecs| {
                    vecs.len() == 2
                        && zcholqr_host_pass1(
                            F::from_bytes(&vecs[0]),
                            F::from_bytes(&vecs[1]),
                            jb,
                            chol_min_diag,
                            chol_max_diag,
                            chol_rel_thresh,
                            host_work,
                        )
                });

            if pass1_ok {
                let r1i_re_handle =
                    client.create_from_slice(F::as_bytes(&host_work.r1_inv_re_f[..n2]));
                let r1i_im_handle =
                    client.create_from_slice(F::as_bytes(&host_work.r1_inv_im_f[..n2]));
                let r1i_re = RawBuf::new(&r1i_re_handle, n2);
                let r1i_im = RawBuf::new(&r1i_im_handle, n2);

                // Pass 1c: Q_1 = A_p * R_1^{-1} via BLAS-3 complex GEMM.
                zgemm_submatrix(
                    client,
                    ComplexOp::NoTrans,
                    ComplexOp::NoTrans,
                    m_rem,
                    jb,
                    jb,
                    c_one,
                    a_re,
                    a_im,
                    a_panel_off,
                    lda,
                    r1i_re,
                    r1i_im,
                    0,
                    jb,
                    c_zero,
                    q1_re,
                    q1_im,
                    0,
                    m_rem,
                );

                // Pass 2a: G_2 = Q_1^H * Q_1 into g2_q1[0..jb^2] and pack Q_{1,top} into
                // g2_q1[jb^2..2*jb^2] for a single combined batched D2H readback.
                zgemm_submatrix(
                    client,
                    ComplexOp::ConjTrans,
                    ComplexOp::NoTrans,
                    jb,
                    jb,
                    m_rem,
                    c_one,
                    q1_re,
                    q1_im,
                    0,
                    m_rem,
                    q1_re,
                    q1_im,
                    0,
                    m_rem,
                    c_zero,
                    g2_q1_re,
                    g2_q1_im,
                    0,
                    jb,
                );
                unsafe {
                    zcholqr_pack_q1_top_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(jb.div_ceil(32) as u32, jb.div_ceil(8) as u32, 1),
                        CubeDim::new_2d(32, 8),
                        q1_re.as_arg(),
                        q1_im.as_arg(),
                        g2_q1_re.as_arg(),
                        g2_q1_im.as_arg(),
                        m_rem as u32,
                        jb as u32,
                    );
                }

                // Pass 2b + Complex Ballard Householder Reconstruction on CPU f64.
                let pass2_ok = client
                    .read(vec![
                        chol.g2_q1.re().handle().clone(),
                        chol.g2_q1.im().handle().clone(),
                    ])
                    .ok()
                    .is_some_and(|vecs| {
                        vecs.len() == 2
                            && zcholqr_host_pass2_and_reconstruct(
                                F::from_bytes(&vecs[0]),
                                F::from_bytes(&vecs[1]),
                                jb,
                                chol_max_m_abs,
                                host_work,
                            )
                    });

                if pass2_ok {
                    let packed_len = 3 * n2 + jb;
                    let packed_re_handle =
                        client.create_from_slice(F::as_bytes(&host_work.packed_re_f[..packed_len]));
                    let packed_im_handle =
                        client.create_from_slice(F::as_bytes(&host_work.packed_im_f[..packed_len]));
                    let packed_re = RawBuf::new(&packed_re_handle, packed_len);
                    let packed_im = RawBuf::new(&packed_im_handle, packed_len);

                    let top_cc =
                        CubeCount::Static(jb.div_ceil(32) as u32, jb.div_ceil(8) as u32, 1);
                    let top_cd = CubeDim::new_2d(32, 8);
                    unsafe {
                        zcholqr_scatter_ay_kernel::launch_unchecked::<F>(
                            client,
                            top_cc.clone(),
                            top_cd,
                            packed_re.as_arg(),
                            packed_im.as_arg(),
                            a_re.as_arg(),
                            a_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            a_panel_off as u32,
                            lda as u32,
                            jb as u32,
                            m_rem as u32,
                        );
                        zcholqr_scatter_t_tau_kernel::launch_unchecked::<F>(
                            client,
                            top_cc,
                            top_cd,
                            packed_re.as_arg(),
                            packed_im.as_arg(),
                            t_re.as_arg(),
                            t_im.as_arg(),
                            tau_re.as_arg(),
                            tau_im.as_arg(),
                            (tau_offset + j) as u32,
                            jb as u32,
                        );
                    }

                    // Fused Pass 2c + lower reflector reconstruction:
                    // Y_2 = Q_{2,bot} * U^{-1} = Q_{1,bot} * (R_2^{-1} * U^{-1}) = Q_{1,bot} * M.
                    let y2_rows = m_rem - jb;
                    if y2_rows > 0 {
                        zgemm_submatrix(
                            client,
                            ComplexOp::NoTrans,
                            ComplexOp::NoTrans,
                            y2_rows,
                            jb,
                            jb,
                            c_one,
                            q1_re,
                            q1_im,
                            jb,
                            m_rem,
                            packed_re,
                            packed_im,
                            2 * n2,
                            jb,
                            c_zero,
                            y_re,
                            y_im,
                            jb,
                            m_rem,
                        );
                        unsafe {
                            zcholqr_copy_y2_to_a_kernel::launch_unchecked::<F>(
                                client,
                                CubeCount::Static(
                                    y2_rows.div_ceil(32) as u32,
                                    jb.div_ceil(8) as u32,
                                    1,
                                ),
                                CubeDim::new_2d(32, 8),
                                y_re.as_arg(),
                                y_im.as_arg(),
                                a_re.as_arg(),
                                a_im.as_arg(),
                                a_panel_off as u32,
                                y2_rows as u32,
                                jb as u32,
                                m_rem as u32,
                                lda as u32,
                            );
                        }
                    }
                    panel_done = true;
                    chol_consecutive_fb = 0;
                } else {
                    chol_consecutive_fb += 1;
                }
            } else {
                chol_consecutive_fb += 1;
            }
        }

        let mut c0 = 0usize;
        while !panel_done && c0 < jb {
            let cb = (jb - c0).min(ib);
            let pm = m_rem - c0;
            let panel_rem = jb - (c0 + cb);
            let need_y_t = panel_rem > 0 || n_rem > 0;
            let (t_dst_re, t_dst_im) = if use_merged {
                (t_sub_re, t_sub_im)
            } else {
                (t_re, t_im)
            };

            if let Some(tsqr) = ws.tsqr.as_ref()
                && pm >= tsqr_min_m
                && pm <= tsqr.q_ld
                && cb >= 16
            {
                // Minimizing total sequential work (pm / P + P * cb) gives P* = sqrt(pm / cb).
                let num_blocks =
                    ((pm as f64 / cb as f64).sqrt().round() as usize).clamp(2, ZTSQR_MAX_BLOCKS);
                let n_r = num_blocks * cb;
                let (qw_re, qw_im) = tsqr.q_work.raw_bufs();
                let (tl_re, tl_im) = tsqr.tau_loc.raw_bufs();
                let (rs_re, rs_im) = tsqr.r_stack.raw_bufs();
                let (qt_re, qt_im) = tsqr.q_tree.raw_bufs();
                let (rf_re, rf_im) = tsqr.r_final.raw_bufs();
                let (u_re, u_im) = tsqr.u_ws.raw_bufs();
                let a_sub_off = a_offset + (j + c0) + (j + c0) * lda;
                unsafe {
                    ztsqr_local_qr_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(num_blocks as u32, 1, 1),
                        CubeDim::new_1d(ZTSQR_THREADS as u32),
                        a_re.as_arg(),
                        a_im.as_arg(),
                        qw_re.as_arg(),
                        qw_im.as_arg(),
                        tl_re.as_arg(),
                        tl_im.as_arg(),
                        rs_re.as_arg(),
                        rs_im.as_arg(),
                        a_sub_off as u32,
                        lda as u32,
                        pm as u32,
                        cb as u32,
                        num_blocks as u32,
                        tsqr.q_ld as u32,
                        tsqr.r_ld as u32,
                        use_plane,
                        num_warps,
                    );
                    ztsqr_reduce_qr_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(ZTSQR_THREADS as u32),
                        rs_re.as_arg(),
                        rs_im.as_arg(),
                        qt_re.as_arg(),
                        qt_im.as_arg(),
                        rf_re.as_arg(),
                        rf_im.as_arg(),
                        n_r as u32,
                        tsqr.r_ld as u32,
                        cb as u32,
                        use_plane,
                        num_warps,
                    );
                    ztsqr_apply_q_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(num_blocks as u32, 1, 1),
                        CubeDim::new_1d(ZTSQR_THREADS as u32),
                        qw_re.as_arg(),
                        qw_im.as_arg(),
                        tl_re.as_arg(),
                        tl_im.as_arg(),
                        qt_re.as_arg(),
                        qt_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        pm as u32,
                        cb as u32,
                        num_blocks as u32,
                        tsqr.q_ld as u32,
                        tsqr.r_ld as u32,
                        c0 as u32,
                        m_rem as u32,
                        use_plane,
                        num_warps,
                    );
                    ztsqr_reconstruct_lu_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(32u32),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        tau_re.as_arg(),
                        tau_im.as_arg(),
                        t_dst_re.as_arg(),
                        t_dst_im.as_arg(),
                        u_re.as_arg(),
                        u_im.as_arg(),
                        (tau_offset + j + c0) as u32,
                        cb as u32,
                        c0 as u32,
                        m_rem as u32,
                        ib,
                    );
                    ztsqr_write_top_a_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(ZTSQR_THREADS as u32),
                        a_re.as_arg(),
                        a_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        rf_re.as_arg(),
                        rf_im.as_arg(),
                        u_re.as_arg(),
                        u_im.as_arg(),
                        a_sub_off as u32,
                        lda as u32,
                        cb as u32,
                        c0 as u32,
                        m_rem as u32,
                    );
                }
                let y2_rows = pm.saturating_sub(cb);
                if y2_rows > 0 {
                    let y2_blocks = y2_rows.div_ceil(tsqr_y2_chunk_h) as u32;
                    unsafe {
                        ztsqr_trsm_y2_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(y2_blocks, 1, 1),
                            CubeDim::new_1d(tsqr_y2_chunk_h as u32),
                            a_re.as_arg(),
                            a_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            u_re.as_arg(),
                            u_im.as_arg(),
                            a_sub_off as u32,
                            pm as u32,
                            lda as u32,
                            cb as u32,
                            c0 as u32,
                            m_rem as u32,
                            tsqr_y2_chunk_h,
                        );
                    }
                }
            } else {
                let (panel_threads, panel_warps) =
                    if elem_bytes == 4 && use_plane && num_warps == 8 && pm >= 512 {
                        (512u32, 16usize)
                    } else {
                        (WORKGROUP_SIZE, num_warps)
                    };
                unsafe {
                    zgeqf2_panel_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(panel_threads),
                        a_re.as_arg(),
                        a_im.as_arg(),
                        tau_re.as_arg(),
                        tau_im.as_arg(),
                        (a_offset + (j + c0) + (j + c0) * lda) as u32,
                        lda as u32,
                        (tau_offset + j + c0) as u32,
                        pm as u32,
                        cb as u32,
                        use_plane,
                        panel_warps,
                    );
                }
                if need_y_t {
                    let (cc_y, cd_y) = launch_config_1d(m_rem * cb);
                    unsafe {
                        extract_unit_lower_y_panel_kernel::launch_unchecked::<F>(
                            client,
                            cc_y,
                            cd_y,
                            a_re.as_arg(),
                            a_im.as_arg(),
                            y_re.as_arg(),
                            y_im.as_arg(),
                            (a_offset + (j + c0) + (j + c0) * lda) as u32,
                            lda as u32,
                            c0 as u32,
                            m_rem as u32,
                            cb as u32,
                        );
                    }
                    zherk_submatrix(
                        client,
                        Uplo::Upper,
                        ComplexOp::ConjTrans,
                        cb,
                        pm,
                        F::one(),
                        y_re,
                        y_im,
                        c0 + c0 * m_rem,
                        m_rem,
                        F::zero(),
                        t_dst_re,
                        t_dst_im,
                        0,
                        cb,
                    );
                    unsafe {
                        zlarft_from_gram_kernel::launch_unchecked::<F>(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(WORKGROUP_SIZE),
                            t_dst_re.as_arg(),
                            t_dst_im.as_arg(),
                            tau_re.as_arg(),
                            tau_im.as_arg(),
                            0u32,
                            cb as u32,
                            (tau_offset + j + c0) as u32,
                            cb as u32,
                        );
                    }
                }
            }

            // Apply sub-panel reflector to remaining columns inside this macro-panel.
            if panel_rem > 0 {
                apply_block_reflector_strided_with_ws::<F>(
                    client,
                    Side::Left,
                    ComplexOp::ConjTrans,
                    pm,
                    panel_rem,
                    cb,
                    y_re,
                    y_im,
                    c0 + c0 * m_rem,
                    m_rem,
                    t_dst_re,
                    t_dst_im,
                    w1_re,
                    w1_im,
                    w2_re,
                    w2_im,
                    a_re,
                    a_im,
                    a_offset + (j + c0) + (j + c0 + cb) * lda,
                    lda,
                );
            }

            // Merge T_sub into T_macro (only needed if trailing columns exist outside macro-panel).
            if use_merged && n_rem > 0 {
                unsafe {
                    zcopy_t_sub_to_macro_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        t_sub_re.as_arg(),
                        t_sub_im.as_arg(),
                        t_re.as_arg(),
                        t_im.as_arg(),
                        c0 as u32,
                        cb as u32,
                        jb as u32,
                    );
                }
                if c0 > 0 {
                    zgemm_submatrix(
                        client,
                        ComplexOp::ConjTrans,
                        ComplexOp::NoTrans,
                        c0,
                        cb,
                        pm,
                        c_one,
                        y_re,
                        y_im,
                        c0,
                        m_rem,
                        y_re,
                        y_im,
                        c0 + c0 * m_rem,
                        m_rem,
                        c_zero,
                        g12_re,
                        g12_im,
                        0,
                        c0,
                    );
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        c0,
                        cb,
                        c0,
                        c_neg_one,
                        t_re,
                        t_im,
                        0,
                        jb,
                        g12_re,
                        g12_im,
                        0,
                        c0,
                        c_zero,
                        tmp_re,
                        tmp_im,
                        0,
                        c0,
                    );
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        c0,
                        cb,
                        cb,
                        c_one,
                        tmp_re,
                        tmp_im,
                        0,
                        c0,
                        t_sub_re,
                        t_sub_im,
                        0,
                        cb,
                        c_zero,
                        t_re,
                        t_im,
                        c0 * jb,
                        jb,
                    );
                }
            }
            c0 += cb;
        }

        if n_rem > 0 {
            apply_block_reflector_strided_with_ws::<F>(
                client,
                Side::Left,
                ComplexOp::ConjTrans,
                m_rem,
                n_rem,
                jb,
                y_re,
                y_im,
                0,
                m_rem,
                t_re,
                t_im,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
                a_re,
                a_im,
                a_offset + j + (j + jb) * lda,
                lda,
            );
        }
        j += jb;
    }
}

#[cube(launch_unchecked)]
fn zzero_complex_buf_kernel<F: Float>(re: &mut [F], im: &mut [F], len_u32: u32) {
    let tid = ABSOLUTE_POS;
    if tid < len_u32 as usize {
        re[tid] = F::new(0.0_f32);
        im[tid] = F::new(0.0_f32);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcopy_rect_to_submatrix_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    rows_u32: u32,
    cols_u32: u32,
    dst_off_u32: u32,
    ldd_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let rows = rows_u32 as usize;
    let total = rows * (cols_u32 as usize);
    if tid < total {
        let r = tid % rows;
        let c = tid / rows;
        let dst = dst_off_u32 as usize + r + c * (ldd_u32 as usize);
        dst_re[dst] = src_re[tid];
        dst_im[dst] = src_im[tid];
    }
}

/// Internal blocked unitary QR factor application (`zunmqr` on submatrices) with preallocated scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zunmqr_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    op: ComplexOp,
    m_c: usize,
    n_c: usize,
    k_ref: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    tau_re: RawBuf<'_>,
    tau_im: RawBuf<'_>,
    tau_offset: usize,
    c_re: RawBuf<'_>,
    c_im: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    if m_c == 0 || n_c == 0 || k_ref == 0 {
        return;
    }
    let max_smem = client.properties().hardware.max_shared_memory_size;
    let elem_bytes = core::mem::size_of::<F>();
    let ib = if 2 * 1024 * elem_bytes + 512 > max_smem {
        16usize
    } else {
        ZGEQRF_IB
    };

    let q_dim = match side {
        Side::Left => m_c,
        Side::Right => n_c,
    };
    let other_dim = match side {
        Side::Left => n_c,
        Side::Right => m_c,
    };
    let forward = matches!(
        (side, op),
        (Side::Left, ComplexOp::ConjTrans) | (Side::Right, ComplexOp::NoTrans)
    );

    // 2-level compact-WY widening: merge 2..4 subpanels of width `ib` into wide blocks of width
    // `64` (f64) or `128` (f32) so trailing reflector GEMMs hit 3M (f64) and 4M vec4 (f32).
    let wide_nb = if !client.is_capturing() && other_dim >= 64 && k_ref > ib {
        if elem_bytes == 4 && other_dim >= 128 && k_ref >= 256 && ib >= 32 {
            128usize
        } else {
            (ib * 2).min(64)
        }
    } else {
        ib
    };

    let y_ws = ComplexDenseMatrix::<F>::uninit(client, q_dim, wide_nb);
    let t_ws = ComplexDenseMatrix::<F>::uninit(client, wide_nb, wide_nb);
    let w1_ws = ComplexDenseMatrix::<F>::uninit(client, wide_nb, other_dim);
    let w2_ws = ComplexDenseMatrix::<F>::uninit(client, wide_nb, other_dim);
    let (y_re, y_im) = y_ws.raw_bufs();
    let (t_re, t_im) = t_ws.raw_bufs();
    let (w1_re, w1_im) = w1_ws.raw_bufs();
    let (w2_re, w2_im) = w2_ws.raw_bufs();

    let merge_scratch = if wide_nb > ib {
        Some((
            ComplexDenseMatrix::<F>::uninit(client, wide_nb, ib),
            ComplexDenseMatrix::<F>::uninit(client, wide_nb, ib),
        ))
    } else {
        None
    };

    let mut blocks = Vec::new();
    let mut j = 0usize;
    while j < k_ref {
        let jb = (k_ref - j).min(wide_nb);
        blocks.push((j, jb));
        j += jb;
    }
    if !forward {
        blocks.reverse();
    }

    let c_one = Complex::<F>::one();
    let c_zero = Complex::<F>::zero();
    let c_neg_one = Complex::<F>::from_real(-F::one());

    for (j0, jb) in blocks {
        let len = q_dim - j0;
        if jb <= ib {
            build_panel_y_and_t_into::<F>(
                client,
                a_re,
                a_im,
                a_offset + j0 + j0 * lda,
                lda,
                tau_re,
                tau_im,
                tau_offset + j0,
                len,
                jb,
                y_re,
                y_im,
                t_re,
                t_im,
            );
        } else {
            let (cc_y, cd_y) = launch_config_1d(len * jb);
            unsafe {
                extract_unit_lower_y_kernel::launch_unchecked::<F>(
                    client,
                    cc_y,
                    cd_y,
                    a_re.as_arg(),
                    a_im.as_arg(),
                    y_re.as_arg(),
                    y_im.as_arg(),
                    (a_offset + j0 + j0 * lda) as u32,
                    lda as u32,
                    len as u32,
                    jb as u32,
                );
            }
            // Zero `t_ws[0..jb*jb]` so strict lower triangle is clean before upper-triangle Gram.
            let (cc_z, cd_z) = launch_config_1d(jb * jb);
            unsafe {
                zzero_complex_buf_kernel::launch_unchecked::<F>(
                    client,
                    cc_z,
                    cd_z,
                    t_re.as_arg(),
                    t_im.as_arg(),
                    (jb * jb) as u32,
                );
            }
            zherk_submatrix(
                client,
                Uplo::Upper,
                ComplexOp::ConjTrans,
                jb,
                len,
                F::one(),
                y_re,
                y_im,
                0,
                len,
                F::zero(),
                t_re,
                t_im,
                0,
                jb,
            );
            let (ref tmp_ws, ref g12_ws) = *merge_scratch.as_ref().unwrap();
            let (tmp_re, tmp_im) = tmp_ws.raw_bufs();
            let (g12_re, g12_im) = g12_ws.raw_bufs();
            let mut c0 = 0usize;
            while c0 < jb {
                let cb = (jb - c0).min(ib);
                unsafe {
                    zlarft_from_gram_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(WORKGROUP_SIZE),
                        t_re.as_arg(),
                        t_im.as_arg(),
                        tau_re.as_arg(),
                        tau_im.as_arg(),
                        (c0 + c0 * jb) as u32,
                        jb as u32,
                        (tau_offset + j0 + c0) as u32,
                        cb as u32,
                    );
                }
                if c0 > 0 {
                    // T12 = -T11 * G12 * T22 with zero read/write buffer aliasing.
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        c0,
                        cb,
                        c0,
                        c_neg_one,
                        t_re,
                        t_im,
                        0,
                        jb,
                        t_re,
                        t_im,
                        c0 * jb,
                        jb,
                        c_zero,
                        tmp_re,
                        tmp_im,
                        0,
                        c0,
                    );
                    zgemm_submatrix(
                        client,
                        ComplexOp::NoTrans,
                        ComplexOp::NoTrans,
                        c0,
                        cb,
                        cb,
                        c_one,
                        tmp_re,
                        tmp_im,
                        0,
                        c0,
                        t_re,
                        t_im,
                        c0 + c0 * jb,
                        jb,
                        c_zero,
                        g12_re,
                        g12_im,
                        0,
                        c0,
                    );
                    let (cc_cp, cd_cp) = launch_config_1d(c0 * cb);
                    unsafe {
                        zcopy_rect_to_submatrix_kernel::launch_unchecked::<F>(
                            client,
                            cc_cp,
                            cd_cp,
                            g12_re.as_arg(),
                            g12_im.as_arg(),
                            t_re.as_arg(),
                            t_im.as_arg(),
                            c0 as u32,
                            cb as u32,
                            (c0 * jb) as u32,
                            jb as u32,
                        );
                    }
                }
                c0 += cb;
            }
        }
        match side {
            Side::Left => apply_block_reflector_with_ws::<F>(
                client,
                Side::Left,
                op,
                len,
                n_c,
                jb,
                y_re,
                y_im,
                t_re,
                t_im,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
                c_re,
                c_im,
                c_offset + j0,
                ldc,
            ),
            Side::Right => apply_block_reflector_with_ws::<F>(
                client,
                Side::Right,
                op,
                m_c,
                len,
                jb,
                y_re,
                y_im,
                t_re,
                t_im,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
                c_re,
                c_im,
                c_offset + j0 * ldc,
                ldc,
            ),
        }
    }
}

/// Blocked GPU complex Householder QR factorization in place: `A = Q R` (`zgeqrf` / `cgeqrf`).
///
/// Factorizes an `m × n` column-major complex dense matrix `A` into a unitary matrix `Q`
/// (`m × m`, represented implicitly as a product of `k = min(m, n)` elementary Householder
/// reflectors `Q = H_0 H_1 ··· H_{k-1}`) and an upper-triangular (or upper-trapezoidal) factor `R`
/// (`k × n`):
///
/// - **Householder convention (`zlarfg`)**: Each reflector has the form
///   `H_k = I - τ_k v_k v_kᴴ` with `v_k[0] = 1` (implicit) and `H_kᴴ x = β e_0` where `β ∈ ℝ`, so
///   the diagonal entries of `R` are real.
/// - **Layout on exit**: The upper triangle and diagonal of `a` hold `R`; the strict lower
///   triangle of columns `0..k` stores the sub-diagonal entries of the reflector vectors `v_k`;
///   and the returned [`ComplexDeviceVec`] holds the complex scalar factors `τ` of length `k`.
/// - **Blocked & communication-avoiding algorithm**: Panels of width `32` are factored on the GPU
///   (switching to multi-CTA complex TSQR for tall panels with `m ≥ 1024`), aggregated into
///   compact-WY block reflectors `I - Y T Yᴴ` (Schreiber & Van Loan, 1989), and applied to the
///   trailing submatrix via 3M/4M `zgemm`.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `a`: Column-major `m × n` [`ComplexDenseMatrix`], overwritten in place with `R` and the
///   packed Householder reflectors `v_k`.
///
/// # Returns
/// A [`ComplexDeviceVec`] of length `min(m, n)` containing the complex Householder scalar factors
/// `τ`. Pass `(a, tau)` to [`zunmqr`] or [`ComplexDenseQr`] to apply `Q` / `Qᴴ` or solve
/// least-squares systems.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGEQRF` / `ZLARFG`. SIAM.
/// - Schreiber, R., & Van Loan, C. (1989). *A storage-efficient WY representation for products of
///   Householder transformations*. SIAM Journal on Scientific and Statistical Computing, 10(1),
///   53–57.
/// - Demmel, J., Grigori, L., Hoemmen, M., & Langou, J. (2012). *Communication-optimal parallel
///   and sequential QR and LU factorizations*. SIAM Journal on Scientific Computing, 34(1),
///   A206–A239.
pub fn zgeqrf<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &mut ComplexDenseMatrix<F>,
) -> Result<ComplexDeviceVec<F>> {
    crate::context::require_float_support::<F>(client, "zgeqrf")?;
    let k = a.nrows().min(a.ncols());
    let tau = ComplexDeviceVec::<F>::zeros(client, k);
    if k == 0 {
        return Ok(tau);
    }
    let (a_re, a_im) = a.raw_bufs();
    let (t_re, t_im) = tau.raw_bufs();
    zgeqrf_submatrix::<F>(
        client,
        a.nrows(),
        a.ncols(),
        a_re,
        a_im,
        0,
        a.ld(),
        t_re,
        t_im,
        0,
    );
    Ok(tau)
}

/// Apply the unitary factor `Q` or its conjugate transpose `Qᴴ` from [`zgeqrf`] to a complex
/// dense matrix `C` in place (`zunmqr` / `cunmqr`).
///
/// Reconstructs compact-WY block reflectors `(Y, T)` on the GPU and updates `c` using blocked
/// 3M/4M `zgemm` without forming `Q` explicitly:
/// - `Side::Left`, [`ComplexOp::NoTrans`]: `C ← Q C` (`a_qr.nrows() == c.nrows()`)
/// - `Side::Left`, [`ComplexOp::ConjTrans`]: `C ← Qᴴ C` (`a_qr.nrows() == c.nrows()`)
/// - `Side::Right`, [`ComplexOp::NoTrans`]: `C ← C Q` (`a_qr.nrows() == c.ncols()`)
/// - `Side::Right`, [`ComplexOp::ConjTrans`]: `C ← C Qᴴ` (`a_qr.nrows() == c.ncols()`)
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `side`: [`Side::Left`] to multiply on the left or [`Side::Right`] to multiply on the right.
/// - `op`: [`ComplexOp::NoTrans`] (`Q`) or [`ComplexOp::ConjTrans`] (`Qᴴ`). Note that
///   [`ComplexOp::Trans`] (unconjugated transpose) is invalid for a unitary factor and returns an
///   error.
/// - `a_qr`: Packed QR factor matrix from [`zgeqrf`] whose strict lower triangle holds the
///   Householder reflectors.
/// - `tau`: Householder scalar vector `τ` of length `k ≤ min(a_qr.ncols(), q_dim)` from
///   [`zgeqrf`].
/// - `c`: Column-major [`ComplexDenseMatrix`] updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `op == ComplexOp::Trans`.
/// - [`LibreSparseError::DimensionMismatch`] if `a_qr.nrows()` does not match the applied
///   dimension of `c`, or if `tau.len() > min(a_qr.ncols(), q_dim)`.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZUNMQR`. SIAM.
/// - Schreiber, R., & Van Loan, C. (1989). *A storage-efficient WY representation for products of
///   Householder transformations*. SIAM Journal on Scientific and Statistical Computing, 10(1),
///   53–57.
#[allow(clippy::too_many_arguments)]
pub fn zunmqr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    op: ComplexOp,
    a_qr: &ComplexDenseMatrix<F>,
    tau: &ComplexDeviceVec<F>,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zunmqr")?;
    if op == ComplexOp::Trans {
        return Err(LibreSparseError::InvalidConfig(
            "zunmqr requires ComplexOp::NoTrans or ComplexOp::ConjTrans".to_string(),
        ));
    }
    let q_dim = match side {
        Side::Left => c.nrows(),
        Side::Right => c.ncols(),
    };
    if a_qr.nrows() != q_dim {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zunmqr (a_qr.nrows vs C dim)",
            expected: q_dim,
            actual: a_qr.nrows(),
        });
    }
    let k_ref = tau.len();
    if k_ref > a_qr.ncols() || k_ref > q_dim {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zunmqr (tau length)",
            expected: a_qr.ncols().min(q_dim),
            actual: k_ref,
        });
    }
    let (a_re, a_im) = a_qr.raw_bufs();
    let (t_re, t_im) = tau.raw_bufs();
    let (c_re, c_im) = c.raw_bufs();
    zunmqr_submatrix::<F>(
        client,
        side,
        op,
        c.nrows(),
        c.ncols(),
        k_ref,
        a_re,
        a_im,
        0,
        a_qr.ld(),
        t_re,
        t_im,
        0,
        c_re,
        c_im,
        0,
        c.ld(),
    );
    Ok(())
}

/// Alias for [`zunmqr`] matching the real-precision `ormqr` naming convention.
///
/// Applies the unitary factor `Q` or `Qᴴ` from [`zgeqrf`] to `c` in place. See [`zunmqr`] for full
/// parameter, return, and error documentation.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `side`: [`Side::Left`] or [`Side::Right`].
/// - `op`: [`ComplexOp::NoTrans`] (`Q`) or [`ComplexOp::ConjTrans`] (`Qᴴ`).
/// - `a_qr`: Packed QR factor matrix from [`zgeqrf`].
/// - `tau`: Householder scalar vector `τ` from [`zgeqrf`].
/// - `c`: Column-major [`ComplexDenseMatrix`] updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `op == ComplexOp::Trans`.
/// - [`LibreSparseError::DimensionMismatch`] if matrix or `tau` dimensions are incompatible.
#[allow(clippy::too_many_arguments)]
pub fn zormqr<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    op: ComplexOp,
    a_qr: &ComplexDenseMatrix<F>,
    tau: &ComplexDeviceVec<F>,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zormqr")?;
    zunmqr(client, side, op, a_qr, tau, c)
}

/// One-shot complex square or overdetermined linear least-squares solve `min_x ‖A x - b‖₂`
/// (`m ≥ n`) via Householder QR (`zgeqrf` + `zunmqr` + `ztrsm`).
///
/// Clones `a` on the GPU, computes `A = Q R` via [`ComplexDenseQr::factorize`], transforms
/// `y = Qᴴ b`, and solves `R[0..n, 0..n] x = y[0..n]`. Leaves `a` and `b` unmodified.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `a`: Column-major `m × n` [`ComplexDenseMatrix`] with `m ≥ n` and full column rank.
/// - `b`: Right-hand side [`ComplexDeviceVec`] of length `m`.
///
/// # Returns
/// Newly allocated [`ComplexDeviceVec`] of length `n` containing the least-squares solution `x`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a.nrows() < a.ncols()` (`m < n`).
/// - [`LibreSparseError::DimensionMismatch`] if `b.len() != a.nrows()`.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGELS`. SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.3. Johns Hopkins
///   University Press.
pub fn zqr_solve<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    b: &ComplexDeviceVec<F>,
) -> Result<ComplexDeviceVec<F>> {
    crate::context::require_float_support::<F>(client, "zqr_solve")?;
    let qr = ComplexDenseQr::factorize(client, a)?;
    qr.solve(client, b)
}

/// One-shot complex square or overdetermined linear least-squares solve `min_X ‖A X - B‖_F`
/// (`m ≥ n`) for multiple right-hand sides via Householder QR.
///
/// Clones `a` on the GPU, computes `A = Q R` via [`ComplexDenseQr::factorize`], applies
/// `Y = Qᴴ B`, and solves `R[0..n, 0..n] X = Y[0..n, :]`. Leaves `a` and `b` unmodified.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `a`: Column-major `m × n` [`ComplexDenseMatrix`] with `m ≥ n` and full column rank.
/// - `b`: Right-hand side `m × nrhs` column-major [`ComplexDenseMatrix`].
///
/// # Returns
/// Newly allocated `n × nrhs` [`ComplexDenseMatrix`] containing the least-squares solution `X`.
///
/// # Errors
/// - [`LibreSparseError::InvalidMatrix`] if `a.nrows() < a.ncols()` (`m < n`).
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != a.nrows()`.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGELS`. SIAM.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §5.3. Johns Hopkins
///   University Press.
pub fn zqr_solve_mat<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    a: &ComplexDenseMatrix<F>,
    b: &ComplexDenseMatrix<F>,
) -> Result<ComplexDenseMatrix<F>> {
    crate::context::require_float_support::<F>(client, "zqr_solve_mat")?;
    let qr = ComplexDenseQr::factorize(client, a)?;
    qr.solve_mat(client, b)
}

/// Reusable GPU complex dense Householder QR solver (`A = Q R`).
///
/// Stores the device-resident packed QR factor matrix and Householder scalar vector `τ` from
/// [`zgeqrf`], supporting explicit formation of the thin unitary factor `Q` ([`Self::form_q`])
/// and repeated square or overdetermined least-squares solves ([`Self::solve`],
/// [`Self::solve_mat`]) without re-factorizing.
///
/// Ideal for complex linear least-squares estimation (radar/array beamforming, channel
/// equalization, frequency-domain system identification), orthogonalization of complex Krylov
/// bases, and rank-revealing / projection workflows.
///
/// # References
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.), `ZGEQRF` / `ZUNMQR`. SIAM.
/// - Schreiber, R., & Van Loan, C. (1989). *A storage-efficient WY representation for products of
///   Householder transformations*. SIAM Journal on Scientific and Statistical Computing, 10(1),
///   53–57.
/// - Demmel, J., Grigori, L., Hoemmen, M., & Langou, J. (2012). *Communication-optimal parallel
///   and sequential QR and LU factorizations*. SIAM Journal on Scientific Computing, 34(1),
///   A206–A239.
pub struct ComplexDenseQr<F: Float> {
    a_qr: ComplexDenseMatrix<F>,
    tau: ComplexDeviceVec<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexDenseQr<F> {
    /// Clone `a` on the device and compute its complex Householder QR factorization (`zgeqrf`),
    /// leaving `a` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `a`: Column-major `m × n` [`ComplexDenseMatrix`].
    ///
    /// # Returns
    /// A factorized [`ComplexDenseQr`] handle holding packed `(R, V)` and `τ`.
    pub fn factorize(client: &Client, a: &ComplexDenseMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize")?;
        let mut a_qr = a.clone_device(client)?;
        let tau = zgeqrf(client, &mut a_qr)?;
        Ok(Self { a_qr, tau })
    }

    /// Factor `a` in place via [`zgeqrf`], taking ownership of its device buffers without cloning.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `a`: Column-major `m × n` [`ComplexDenseMatrix`], overwritten with packed `R` and
    ///   Householder reflectors.
    ///
    /// # Returns
    /// A factorized [`ComplexDenseQr`] handle owning the overwritten matrix.
    pub fn factorize_in_place(client: &Client, mut a: ComplexDenseMatrix<F>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "factorize_in_place")?;
        let tau = zgeqrf(client, &mut a)?;
        Ok(Self { a_qr: a, tau })
    }

    /// Borrow the device-resident packed QR factor matrix (`R` with real diagonal in the upper
    /// triangle, Householder reflector vectors `v_k` in the strict lower triangle).
    ///
    /// # Returns
    /// Reference to the packed `m × n` [`ComplexDenseMatrix`].
    pub fn factor(&self) -> &ComplexDenseMatrix<F> {
        &self.a_qr
    }

    /// Borrow the complex Householder scalar factor vector `τ` of length `min(m, n)`.
    ///
    /// # Returns
    /// Reference to the device-resident [`ComplexDeviceVec`] holding `τ`.
    pub fn tau(&self) -> &ComplexDeviceVec<F> {
        &self.tau
    }

    /// Explicitly form the thin unitary factor `Q` of shape `m × min(m, n)` (`zungqr` / `cungqr`
    /// equivalent).
    ///
    /// Allocates an `m × k` (`k = min(m, n)`) matrix initialized to the leading `k` columns of the
    /// identity `I_m` and applies `Q` from the left via [`zunmqr`], yielding orthonormal columns
    /// satisfying `Qᴴ Q = I_k`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// Newly allocated `m × min(m, n)` column-major [`ComplexDenseMatrix`] containing the thin
    /// unitary factor `Q`.
    pub fn form_q(&self, client: &Client) -> Result<ComplexDenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "form_q")?;
        let m = self.a_qr.nrows();
        let k = m.min(self.a_qr.ncols());
        let mut q = ComplexDenseMatrix::<F>::zeros(client, m, k);
        // Set diagonal of Q to 1 + 0i.
        if k > 0 {
            let (cc, cd) = launch_config_1d(k);
            unsafe {
                set_diag_one_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    q.re.raw_buf().as_arg(),
                    k as u32,
                    q.ld() as u32,
                );
            }
            zunmqr(
                client,
                Side::Left,
                ComplexOp::NoTrans,
                &self.a_qr,
                &self.tau,
                &mut q,
            )?;
        }
        Ok(q)
    }

    /// Solve the complex square or overdetermined least-squares problem `min_x ‖A x - b‖₂`
    /// (`m ≥ n`), returning a newly allocated solution vector of length `n`.
    ///
    /// Clones `b` on the GPU, computes `y = Qᴴ b` via compact-WY block reflectors, solves the
    /// upper-triangular system `R[0..n, 0..n] x = y[0..n]`, and truncates to length `n` when
    /// `m > n`. Leaves `b` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `b`: Right-hand side [`ComplexDeviceVec`] of length `m`.
    ///
    /// # Returns
    /// Newly allocated [`ComplexDeviceVec`] of length `n` holding the least-squares minimizer `x`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `m < n` (underdetermined system).
    /// - [`LibreSparseError::DimensionMismatch`] if `b.len() != m`.
    pub fn solve(&self, client: &Client, b: &ComplexDeviceVec<F>) -> Result<ComplexDeviceVec<F>> {
        crate::context::require_float_support::<F>(client, "solve")?;
        let m = self.a_qr.nrows();
        let n = self.a_qr.ncols();
        if m < n {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "ComplexDenseQr::solve requires m >= n (got {m}x{n})"
            )));
        }
        if b.len() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexDenseQr::solve (b length)",
                expected: m,
                actual: b.len(),
            });
        }
        let qtb = b.clone_device(client)?;
        let (a_re, a_im) = self.a_qr.raw_bufs();
        let (t_re, t_im) = self.tau.raw_bufs();
        let (q_re, q_im) = qtb.raw_bufs();
        zunmqr_submatrix::<F>(
            client,
            Side::Left,
            ComplexOp::ConjTrans,
            m,
            1,
            n,
            a_re,
            a_im,
            0,
            self.a_qr.ld(),
            t_re,
            t_im,
            0,
            q_re,
            q_im,
            0,
            m,
        );
        ztrsm_submatrix(
            client,
            Side::Left,
            Uplo::Upper,
            ComplexOp::NoTrans,
            Diag::NonUnit,
            n,
            1,
            Complex::<F>::one(),
            a_re,
            a_im,
            0,
            self.a_qr.ld(),
            q_re,
            q_im,
            0,
            m,
        );
        if m == n {
            Ok(qtb)
        } else {
            let x = ComplexDeviceVec::<F>::uninit(client, n);
            let (cc, cd) = launch_config_1d(n);
            unsafe {
                copy_prefix_vec_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    qtb.re.as_arg(),
                    qtb.im.as_arg(),
                    x.re.as_arg(),
                    x.im.as_arg(),
                    n as u32,
                );
            }
            Ok(x)
        }
    }

    /// Solve the complex square or overdetermined least-squares problem `min_X ‖A X - B‖_F`
    /// (`m ≥ n`) for multiple right-hand sides, returning a newly allocated `n × nrhs` solution
    /// matrix.
    ///
    /// Clones `b` on the GPU, computes `Y = Qᴴ B` via [`zunmqr`], solves the upper-triangular
    /// system `R[0..n, 0..n] X = Y[0..n, :]` via `ztrsm`, and extracts the leading `n` rows when
    /// `m > n`. Leaves `b` unmodified.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `b`: Right-hand side `m × nrhs` column-major [`ComplexDenseMatrix`].
    ///
    /// # Returns
    /// Newly allocated `n × nrhs` column-major [`ComplexDenseMatrix`] holding the least-squares
    /// minimizer `X`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `m < n` (underdetermined system).
    /// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != m`.
    pub fn solve_mat(
        &self,
        client: &Client,
        b: &ComplexDenseMatrix<F>,
    ) -> Result<ComplexDenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "solve_mat")?;
        let m = self.a_qr.nrows();
        let n = self.a_qr.ncols();
        if m < n {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "ComplexDenseQr::solve_mat requires m >= n (got {m}x{n})"
            )));
        }
        if b.nrows() != m {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexDenseQr::solve_mat (B.nrows)",
                expected: m,
                actual: b.nrows(),
            });
        }
        let nrhs = b.ncols();
        let mut qtb = b.clone_device(client)?;
        zunmqr(
            client,
            Side::Left,
            ComplexOp::ConjTrans,
            &self.a_qr,
            &self.tau,
            &mut qtb,
        )?;
        let (a_re, a_im) = self.a_qr.raw_bufs();
        let (q_re, q_im) = qtb.raw_bufs();
        ztrsm_submatrix(
            client,
            Side::Left,
            Uplo::Upper,
            ComplexOp::NoTrans,
            Diag::NonUnit,
            n,
            nrhs,
            Complex::<F>::one(),
            a_re,
            a_im,
            0,
            self.a_qr.ld(),
            q_re,
            q_im,
            0,
            qtb.ld(),
        );
        if m == n {
            Ok(qtb)
        } else {
            let x = ComplexDenseMatrix::<F>::uninit(client, n, nrhs);
            let (cc, cd) = launch_config_1d(n * nrhs);
            unsafe {
                copy_top_rows_mat_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    qtb.re.raw_buf().as_arg(),
                    qtb.im.raw_buf().as_arg(),
                    x.re.raw_buf().as_arg(),
                    x.im.raw_buf().as_arg(),
                    n as u32,
                    nrhs as u32,
                    qtb.ld() as u32,
                    x.ld() as u32,
                );
            }
            Ok(x)
        }
    }
}

#[cube(launch_unchecked)]
fn set_diag_one_kernel<F: Float>(a: &mut [F], k_u32: u32, ld_u32: u32) {
    let i = ABSOLUTE_POS;
    if i < k_u32 as usize {
        a[i + i * (ld_u32 as usize)] = F::new(1.0_f32);
    }
}

#[cube(launch_unchecked)]
fn copy_prefix_vec_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    n_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        dst_re[i] = src_re[i];
        dst_im[i] = src_im[i];
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn copy_top_rows_mat_kernel<F: Float>(
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    nrows_u32: u32,
    ncols_u32: u32,
    src_ld_u32: u32,
    dst_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let nrows = nrows_u32 as usize;
    let total = nrows * (ncols_u32 as usize);
    if tid < total {
        let r = tid % nrows;
        let c = tid / nrows;
        let sidx = r + c * (src_ld_u32 as usize);
        let didx = r + c * (dst_ld_u32 as usize);
        dst_re[didx] = src_re[sidx];
        dst_im[didx] = src_im[sidx];
    }
}
