//! Complex dense direct factorizations and linear solvers:
//! - Hermitian Positive Definite Cholesky (`zpotrf`, `zpotrs`, `zpotrs_vec`, [`ComplexDenseCholesky`])
//! - General Complex LU with partial pivoting (`zgetrf`, `zgetrs`, `zgetrs_vec`, `zlu_solve`,
//!   `zlu_solve_mat`, [`ComplexDenseLu`])
//! - Complex Householder QR (`zgeqrf`, `zunmqr` / `zormqr`, `zqr_solve`, `zqr_solve_mat`,
//!   [`ComplexDenseQr`])

use cubecl::prelude::*;

use crate::complex::{
    Complex, ComplexDenseMatrix, ComplexDeviceVec, ComplexOp, cdiv_im, cdiv_re, zgemm_submatrix,
    zherk_submatrix, ztrsm_submatrix,
};
use crate::dense::{DenseMatrix, RawBuf};
use crate::descriptors::{Diag, Side, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::{DeviceVec, WORKGROUP_SIZE, launch_config_1d};

// ============================================================================
// 1. Hermitian Positive Definite Cholesky: zpotrf / zpotrs / ComplexDenseCholesky
// ============================================================================

const ZPOTRF_NB: usize = 32;

/// Single-CTA GPU unblocked Hermitian Cholesky factorization of a `kb x kb` (`kb <= 32`)
/// diagonal block in-place (`Lower`: $A = L L^H$, `Upper`: $A = U^H U$).
///
/// Writes the 1-based failing global pivot index into `info[0]` if any diagonal is non-positive
/// or non-finite.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zpotf2_panel_kernel<F: Float>(
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    info: &mut Array<u32>,
    a_off_u32: u32,
    lda_u32: u32,
    kb_u32: u32,
    j0_u32: u32,
    #[comptime] is_lower: bool,
) {
    let kb = kb_u32 as usize;
    let lda = lda_u32 as usize;
    let a_off = a_off_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    // Cache kb x kb block (kb <= 32 -> 1024 elems each).
    let mut sr = SharedMemory::<F>::new(1024usize);
    let mut si = SharedMemory::<F>::new(1024usize);
    let mut s_fail = SharedMemory::<u32>::new(1usize);

    if tid == 0 {
        s_fail[0] = 0u32;
    }
    let total = kb * kb;
    let mut idx = tid;
    while idx < total {
        let r = idx % kb;
        let c = idx / kb;
        let gidx = a_off + r + c * lda;
        sr[r + c * 32usize] = a_re[gidx];
        si[r + c * 32usize] = a_im[gidx];
        idx += stride;
    }
    sync_cube();

    if comptime!(is_lower) {
        let mut k = 0usize;
        while k < kb {
            if tid == 0 && s_fail[0] == 0u32 {
                let diag = sr[k + k * 32usize];
                if diag > F::new(0.0) {
                    sr[k + k * 32usize] = F::sqrt(diag);
                    si[k + k * 32usize] = F::new(0.0);
                } else {
                    s_fail[0] = j0_u32 + (k as u32) + 1u32;
                }
            }
            sync_cube();
            if s_fail[0] == 0u32 {
                let d_inv = F::new(1.0) / sr[k + k * 32usize];
                let mut r = k + 1usize + tid;
                while r < kb {
                    sr[r + k * 32usize] = sr[r + k * 32usize] * d_inv;
                    si[r + k * 32usize] = si[r + k * 32usize] * d_inv;
                    r += stride;
                }
                sync_cube();
                // Trailing Hermitian rank-1 update on lower triangle (r >= c > k):
                // A[r, c] -= L[r, k] * conj(L[c, k])
                let rem = kb - (k + 1usize);
                let mut p = tid;
                while p < rem * rem {
                    let dr = p % rem;
                    let dc = p / rem;
                    if dr >= dc {
                        let rr = k + 1usize + dr;
                        let cc = k + 1usize + dc;
                        let lrr = sr[rr + k * 32usize];
                        let lri = si[rr + k * 32usize];
                        let lcr = sr[cc + k * 32usize];
                        let lci = si[cc + k * 32usize];
                        // (lrr + i lri)*(lcr - i lci) = (lrr*lcr + lri*lci) + i*(lri*lcr - lrr*lci)
                        sr[rr + cc * 32usize] = sr[rr + cc * 32usize] - (lrr * lcr + lri * lci);
                        if rr == cc {
                            si[rr + cc * 32usize] = F::new(0.0);
                        } else {
                            si[rr + cc * 32usize] = si[rr + cc * 32usize] - (lri * lcr - lrr * lci);
                        }
                    }
                    p += stride;
                }
            }
            sync_cube();
            k += 1usize;
        }
    } else {
        // Upper: A = U^H U
        let mut k = 0usize;
        while k < kb {
            if tid == 0 && s_fail[0] == 0u32 {
                let diag = sr[k + k * 32usize];
                if diag > F::new(0.0) {
                    sr[k + k * 32usize] = F::sqrt(diag);
                    si[k + k * 32usize] = F::new(0.0);
                } else {
                    s_fail[0] = j0_u32 + (k as u32) + 1u32;
                }
            }
            sync_cube();
            if s_fail[0] == 0u32 {
                let d_inv = F::new(1.0) / sr[k + k * 32usize];
                let mut c = k + 1usize + tid;
                while c < kb {
                    sr[k + c * 32usize] = sr[k + c * 32usize] * d_inv;
                    si[k + c * 32usize] = si[k + c * 32usize] * d_inv;
                    c += stride;
                }
                sync_cube();
                // Upper trailing update (r <= c, r > k):
                // A[r, c] -= conj(U[k, r]) * U[k, c]
                let rem = kb - (k + 1usize);
                let mut p = tid;
                while p < rem * rem {
                    let dr = p % rem;
                    let dc = p / rem;
                    if dr <= dc {
                        let rr = k + 1usize + dr;
                        let cc = k + 1usize + dc;
                        let urr = sr[k + rr * 32usize];
                        let uri = si[k + rr * 32usize];
                        let ucr = sr[k + cc * 32usize];
                        let uci = si[k + cc * 32usize];
                        // (urr - i uri)*(ucr + i uci) = (urr*ucr + uri*uci) + i*(urr*uci - uri*ucr)
                        sr[rr + cc * 32usize] = sr[rr + cc * 32usize] - (urr * ucr + uri * uci);
                        if rr == cc {
                            si[rr + cc * 32usize] = F::new(0.0);
                        } else {
                            si[rr + cc * 32usize] = si[rr + cc * 32usize] - (urr * uci - uri * ucr);
                        }
                    }
                    p += stride;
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
    let mut w = tid;
    while w < total {
        let r = w % kb;
        let c = w / kb;
        let active = if comptime!(is_lower) { r >= c } else { r <= c };
        if active {
            let gidx = a_off + r + c * lda;
            a_re[gidx] = sr[r + c * 32usize];
            a_im[gidx] = si[r + c * 32usize];
        }
        w += stride;
    }
}

/// Inner blocked Hermitian Cholesky factorization on a square `n x n` submatrix using `ib <= 32`
/// panels, recording the first non-positive pivot into device `info_dev[0]` with zero host sync.
#[allow(clippy::too_many_arguments)]
fn zpotrf_unblocked_loop<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    info_dev: RawBuf<'_>,
    global_col_base: usize,
    ib: usize,
) {
    let is_lower = uplo == Uplo::Lower;
    let one = F::one();
    let neg_one = -one;
    let c_one = Complex::<F>::one();

    let mut j = 0usize;
    while j < n {
        let jb = (n - j).min(ib);
        unsafe {
            zpotf2_panel_kernel::launch_unchecked::<F, R>(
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
pub(crate) fn zpotrf_submatrix_device_status<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
>(
    client: &ComputeClient<R>,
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
    let ib = if 2 * 1024 * elem_bytes + 64 > max_smem {
        16usize
    } else {
        ZPOTRF_NB
    };

    let macro_nb = if elem_bytes == 4 && n >= 512 {
        256usize
    } else if n >= 256 {
        128usize
    } else {
        ib
    };

    if n <= macro_nb {
        zpotrf_unblocked_loop::<R, F>(
            client,
            uplo,
            n,
            a_re,
            a_im,
            a_offset,
            lda,
            info_dev,
            global_col_base,
            ib,
        );
        return;
    }

    let is_lower = uplo == Uplo::Lower;
    let one = F::one();
    let neg_one = -one;
    let c_one = Complex::<F>::one();

    let mut j = 0usize;
    while j < n {
        let jb = (n - j).min(macro_nb);
        zpotrf_unblocked_loop::<R, F>(
            client,
            uplo,
            jb,
            a_re,
            a_im,
            a_offset + j + j * lda,
            lda,
            info_dev,
            global_col_base + j,
            ib,
        );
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
pub(crate) fn zpotrf_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
    let info_dev = DeviceVec::<R, u32>::from_slice(client, &[0u32]);
    let info_buf = RawBuf::new(info_dev.handle(), 1);
    zpotrf_submatrix_device_status::<R, F>(
        client, uplo, n, a_re, a_im, a_offset, lda, info_buf, 0,
    );
    let info_val = info_dev.to_vec(client)?[0] as usize;
    if info_val > 0 {
        return Err(LibreSparseError::NotPositiveDefinite { pivot: info_val });
    }
    Ok(())
}

/// Blocked GPU Hermitian Positive Definite Cholesky factorization in-place (`zpotrf`/`cpotrf`):
/// - `Uplo::Lower`: $A = L L^H$ stored in the lower triangle of `a`
/// - `Uplo::Upper`: $A = U^H U$ stored in the upper triangle of `a`
pub fn zpotrf<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    a: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zpotrf (A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let (a_re, a_im) = a.raw_bufs();
    zpotrf_submatrix::<R, F>(client, uplo, a.nrows(), a_re, a_im, 0, a.ld())
}

/// Solve $A X = B$ using a Hermitian Cholesky factor computed by [`zpotrf`] (`zpotrs`/`cpotrs`).
pub fn zpotrs<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    factor: &ComplexDenseMatrix<R, F>,
    b: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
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

/// Solve $A x = b$ for a single complex vector using a Hermitian Cholesky factor from [`zpotrf`].
pub fn zpotrs_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    factor: &ComplexDenseMatrix<R, F>,
    b: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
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

/// Reusable Hermitian Positive Definite dense Cholesky solver ($A = L L^H$ or $U^H U$).
pub struct ComplexDenseCholesky<R: Runtime, F: Float> {
    uplo: Uplo,
    factor: ComplexDenseMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexDenseCholesky<R, F> {
    /// Clone `a` on device and compute its Hermitian Cholesky factorization.
    pub fn factorize(
        client: &ComputeClient<R>,
        uplo: Uplo,
        a: &ComplexDenseMatrix<R, F>,
    ) -> Result<Self> {
        let mut factor = a.clone_device(client)?;
        zpotrf(client, uplo, &mut factor)?;
        Ok(Self { uplo, factor })
    }

    /// Factor `a` in-place, taking ownership.
    pub fn factorize_in_place(
        client: &ComputeClient<R>,
        uplo: Uplo,
        mut a: ComplexDenseMatrix<R, F>,
    ) -> Result<Self> {
        zpotrf(client, uplo, &mut a)?;
        Ok(Self { uplo, factor: a })
    }

    /// Underlying Cholesky factor matrix.
    pub fn factor(&self) -> &ComplexDenseMatrix<R, F> {
        &self.factor
    }

    /// Solve $A x = b$ for a single vector, writing into `x`.
    pub fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        x.copy_from(client, b)?;
        zpotrs_vec(client, self.uplo, &self.factor, x)
    }

    /// Solve $A X = B$ for a matrix of right-hand sides, overwriting `x`.
    pub fn solve_mat(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        x.copy_from(client, b)?;
        zpotrs(client, self.uplo, &self.factor, x)
    }
}

// ============================================================================
// 2. Complex Dense LU with Partial Pivoting: zgetrf / zgetrs / ComplexDenseLu
// ============================================================================

const ZGETRF_IB: usize = 32;

/// Single-CTA GPU unblocked complex LU panel factorization (`m_rem x jb`, `jb <= 32`) with
/// partial pivoting by $|z|^2 = r^2 + i^2$.
///
/// Precomputes `1 / pivot` once per column in `tid == 0` so all `m_rem` rows use complex
/// multiplication instead of branched complex division. Records 0-based local pivot row indices
/// `j0 + piv` into `ipiv[ipiv_off + j0 + k]` and the first 1-based singular column into
/// `info[0]` if any pivot is identically zero.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgetf2_panel_kernel<F: Float>(
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    ipiv: &mut Array<i32>,
    info: &mut Array<u32>,
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    m_rem_u32: u32,
    jb_u32: u32,
    j0_u32: u32,
    global_col_base_u32: u32,
) {
    let m_rem = m_rem_u32 as usize;
    let jb = jb_u32 as usize;
    let lda = lda_u32 as usize;
    let a_off = a_off_u32 as usize;
    let ipiv_off = ipiv_off_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;

    // 256-thread max reduction buffers + 32-elem pivot row U cache.
    let mut s_mag = SharedMemory::<F>::new(256usize);
    let mut s_idx = SharedMemory::<u32>::new(256usize);
    let mut s_ur = SharedMemory::<F>::new(32usize);
    let mut s_ui = SharedMemory::<F>::new(32usize);
    let mut s_piv_row = SharedMemory::<u32>::new(1usize);
    let mut s_inv_pr = SharedMemory::<F>::new(1usize);
    let mut s_inv_pi = SharedMemory::<F>::new(1usize);
    let mut s_zero = SharedMemory::<u32>::new(1usize);

    let mut k = 0usize;
    while k < jb {
        // 1. Find row in k..m_rem maximizing |A[r, k]|^2.
        let mut best_mag = F::new(-1.0);
        let mut best_r = k as u32;
        let col_off = a_off + k * lda;
        let mut r = k + tid;
        while r < m_rem {
            let re = a_re[col_off + r];
            let im = a_im[col_off + r];
            let mag = re * re + im * im;
            if mag > best_mag {
                best_mag = mag;
                best_r = r as u32;
            }
            r += stride;
        }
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

        if tid == 0 {
            let piv = s_idx[0];
            s_piv_row[0] = piv;
            ipiv[ipiv_off + (j0_u32 as usize) + k] = (j0_u32 + piv) as i32;
            if s_mag[0] == F::new(0.0) {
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
                s_inv_pr[0] = cdiv_re::<F>(F::new(1.0), F::new(0.0), pr, pi);
                s_inv_pi[0] = cdiv_im::<F>(F::new(1.0), F::new(0.0), pr, pi);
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

/// Apply a sequence of row swaps `ipiv[ipiv_off + k_start .. ipiv_off + k_end]` to `ncols`
/// columns of `(a_re, a_im)`. Supports forward (`reverse = false`) and backward (`reverse = true`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlaswp_kernel<F: Float>(
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    ipiv: &Array<i32>,
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    ncols_u32: u32,
    k_start_u32: u32,
    k_end_u32: u32,
    #[comptime] reverse: bool,
) {
    let col = ABSOLUTE_POS;
    if col < ncols_u32 as usize {
        let base = a_off_u32 as usize + col * (lda_u32 as usize);
        let ipiv_off = ipiv_off_u32 as usize;
        let k_start = k_start_u32 as usize;
        let k_end = k_end_u32 as usize;
        let count = k_end - k_start;
        let mut step = 0usize;
        while step < count {
            let k = if comptime!(reverse) {
                k_end - 1usize - step
            } else {
                k_start + step
            };
            let piv = ipiv[ipiv_off + k] as usize;
            if piv != k {
                let tr = a_re[base + k];
                let ti = a_im[base + k];
                a_re[base + k] = a_re[base + piv];
                a_im[base + k] = a_im[base + piv];
                a_re[base + piv] = tr;
                a_im[base + piv] = ti;
            }
            step += 1usize;
        }
    }
}

/// Single-launch deferred left-panel row swap kernel: for each column `col < ncols`,
/// computes its panel end `k_start = k_base + ((col / block_size) + 1) * block_size` and applies
/// all subsequent swaps `k_start..k_end` in forward order.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlaswp_left_deferred_kernel<F: Float>(
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    ipiv: &Array<i32>,
    a_off_u32: u32,
    lda_u32: u32,
    ipiv_off_u32: u32,
    ncols_u32: u32,
    block_size_u32: u32,
    k_base_u32: u32,
    k_end_u32: u32,
) {
    let col = ABSOLUTE_POS;
    if col < ncols_u32 as usize {
        let block_size = block_size_u32 as usize;
        let k_start = (k_base_u32 as usize) + (col / block_size + 1usize) * block_size;
        let k_end = k_end_u32 as usize;
        if k_start < k_end {
            let base = a_off_u32 as usize + col * (lda_u32 as usize);
            let ipiv_off = ipiv_off_u32 as usize;
            let mut k = k_start;
            while k < k_end {
                let piv = ipiv[ipiv_off + k] as usize;
                if piv != k {
                    let tr = a_re[base + k];
                    let ti = a_im[base + k];
                    a_re[base + k] = a_re[base + piv];
                    a_im[base + k] = a_im[base + piv];
                    a_re[base + piv] = tr;
                    a_im[base + piv] = ti;
                }
                k += 1usize;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn zlaswp_submatrix_raw<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
        zlaswp_kernel::launch_unchecked::<F, R>(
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
pub(crate) fn zlaswp_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    ncols: usize,
    ipiv_dev: &DeviceVec<R, i32>,
    k_start: usize,
    k_end: usize,
    reverse: bool,
) {
    let ipiv_buf = RawBuf::new(ipiv_dev.handle(), ipiv_dev.len());
    zlaswp_submatrix_raw::<R, F>(
        client, a_re, a_im, a_offset, lda, ncols, ipiv_buf, 0, k_start, k_end, reverse,
    );
}

#[allow(clippy::too_many_arguments)]
fn zlaswp_left_deferred<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
        zlaswp_left_deferred_kernel::launch_unchecked::<F, R>(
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

/// Zero-sync two-level blocked complex LU factorization (`m x n` submatrix) with partial pivoting
/// and deferred left row swaps.
///
/// Writes 0-based pivot row indices into `ipiv_dev[ipiv_offset .. ipiv_offset + min(m, n)]`
/// and the first 1-based singular column (plus `global_col_base`) into `info_dev[0]` with zero
/// host-device synchronization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgetrf_submatrix_device_status<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
>(
    client: &ComputeClient<R>,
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

    let macro_nb = if elem_bytes == 4 && k_min >= 512 {
        256usize
    } else if k_min >= 256 {
        128usize
    } else {
        ZGETRF_IB
    };

    let mut j = 0usize;
    while j < k_min {
        let jb = (k_min - j).min(macro_nb);

        // Factor the macro-panel A[j..m, j..j+jb] using inner IB=32 sub-panels.
        let mut jj = 0usize;
        while jj < jb {
            let ib = (jb - jj).min(ZGETRF_IB);
            let k_cur = j + jj;
            let m_rem = m - k_cur;
            unsafe {
                zgetf2_panel_kernel::launch_unchecked::<F, R>(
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
                );
            }
            // Update remaining columns inside this macro-panel: j+jj+ib .. j+jb.
            let panel_rem = jb - (jj + ib);
            if panel_rem > 0 {
                zlaswp_submatrix_raw::<R, F>(
                    client,
                    a_re,
                    a_im,
                    a_offset + (k_cur + ib) * lda,
                    lda,
                    panel_rem,
                    ipiv_dev,
                    ipiv_offset,
                    k_cur,
                    k_cur + ib,
                    false,
                );
                ztrsm_submatrix(
                    client,
                    Side::Left,
                    Uplo::Lower,
                    ComplexOp::NoTrans,
                    Diag::Unit,
                    ib,
                    panel_rem,
                    c_one,
                    a_re,
                    a_im,
                    a_offset + k_cur + k_cur * lda,
                    lda,
                    a_re,
                    a_im,
                    a_offset + k_cur + (k_cur + ib) * lda,
                    lda,
                );
                let m_sub = m - (k_cur + ib);
                if m_sub > 0 {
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
            }
            jj += ib;
        }

        // Complete intra-macro-panel left swaps across columns j..j+jb in 1 single launch
        // before reading L[:, j..j+jb] for the trailing TRSM + GEMM.
        if jb > ZGETRF_IB {
            zlaswp_left_deferred::<R, F>(
                client,
                a_re,
                a_im,
                a_offset + j * lda,
                lda,
                jb,
                ipiv_dev,
                ipiv_offset,
                ZGETRF_IB,
                j,
                j + jb,
            );
        }

        // Apply macro-panel pivots to trailing right columns j+jb..n, solve U12, update A22.
        let n_rem = n - (j + jb);
        if n_rem > 0 {
            zlaswp_submatrix_raw::<R, F>(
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

    // Apply all deferred inter-macro-panel left row swaps across columns 0..k_min in 1 launch.
    if k_min > macro_nb {
        zlaswp_left_deferred::<R, F>(
            client, a_re, a_im, a_offset, lda, k_min, ipiv_dev, ipiv_offset, macro_nb, 0, k_min,
        );
    }
}

/// Internal blocked complex LU factorization (`m x n` submatrix) returning host `ipiv`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgetrf_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
    let ipiv_dev = DeviceVec::<R, i32>::zeros(client, k_min);
    let info_dev = DeviceVec::<R, u32>::from_slice(client, &[0u32]);
    let ipiv_buf = RawBuf::new(ipiv_dev.handle(), k_min);
    let info_buf = RawBuf::new(info_dev.handle(), 1);
    zgetrf_submatrix_device_status::<R, F>(
        client, m, n, a_re, a_im, a_offset, lda, ipiv_buf, 0, info_buf, 0,
    );
    let info_val = info_dev.to_vec(client)?[0] as usize;
    if info_val > 0 {
        return Err(LibreSparseError::SingularMatrix { pivot: info_val });
    }
    ipiv_dev.to_vec(client)
}

/// Blocked GPU complex LU factorization with partial pivoting in-place: $P A = L U$ (`zgetrf`/`cgetrf`).
///
/// Returns 0-based pivot row indices `ipiv` of length `min(nrows, ncols)`.
pub fn zgetrf<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut ComplexDenseMatrix<R, F>,
) -> Result<Vec<i32>> {
    let (a_re, a_im) = a.raw_bufs();
    zgetrf_submatrix::<R, F>(client, a.nrows(), a.ncols(), a_re, a_im, 0, a.ld())
}

/// Solve $\operatorname{op}(A) X = B$ using a complex LU factorization `(factor, pivots)` from [`zgetrf`].
pub fn zgetrs<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    factor: &ComplexDenseMatrix<R, F>,
    pivots: &[i32],
    b: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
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
    let ipiv_dev = DeviceVec::<R, i32>::from_slice(client, pivots);
    let (a_re, a_im) = factor.raw_bufs();
    let (b_re, b_im) = b.raw_bufs();
    let c_one = Complex::<F>::one();
    match op {
        ComplexOp::NoTrans => {
            zlaswp_submatrix::<R, F>(client, b_re, b_im, 0, b.ld(), b.ncols(), &ipiv_dev, 0, n, false);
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
            zlaswp_submatrix::<R, F>(client, b_re, b_im, 0, b.ld(), b.ncols(), &ipiv_dev, 0, n, true);
        }
    }
    Ok(())
}

/// Solve $\operatorname{op}(A) x = b$ for a single complex vector using `(factor, pivots)` from [`zgetrf`].
pub fn zgetrs_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    factor: &ComplexDenseMatrix<R, F>,
    pivots: &[i32],
    b: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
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
    let ipiv_dev = DeviceVec::<R, i32>::from_slice(client, pivots);
    let (a_re, a_im) = factor.raw_bufs();
    let (b_re, b_im) = b.raw_bufs();
    let c_one = Complex::<F>::one();
    match op {
        ComplexOp::NoTrans => {
            zlaswp_submatrix::<R, F>(client, b_re, b_im, 0, n, 1, &ipiv_dev, 0, n, false);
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
            zlaswp_submatrix::<R, F>(client, b_re, b_im, 0, n, 1, &ipiv_dev, 0, n, true);
        }
    }
    Ok(())
}

/// One-shot complex dense linear solve $A x = b$ via LU with partial pivoting.
pub fn zlu_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexDenseMatrix<R, F>,
    b: &ComplexDeviceVec<R, F>,
) -> Result<ComplexDeviceVec<R, F>> {
    let lu = ComplexDenseLu::factorize(client, a)?;
    let mut x = b.clone_device(client)?;
    zgetrs_vec(client, ComplexOp::NoTrans, &lu.factor, &lu.pivots, &mut x)?;
    Ok(x)
}

/// One-shot complex dense linear solve $A X = B$ for multiple right-hand sides.
pub fn zlu_solve_mat<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexDenseMatrix<R, F>,
    b: &ComplexDenseMatrix<R, F>,
) -> Result<ComplexDenseMatrix<R, F>> {
    let lu = ComplexDenseLu::factorize(client, a)?;
    let mut x = b.clone_device(client)?;
    zgetrs(client, ComplexOp::NoTrans, &lu.factor, &lu.pivots, &mut x)?;
    Ok(x)
}

/// Reusable complex dense LU solver ($P A = L U$).
pub struct ComplexDenseLu<R: Runtime, F: Float> {
    factor: ComplexDenseMatrix<R, F>,
    pivots: Vec<i32>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexDenseLu<R, F> {
    /// Clone `a` on device and compute its LU factorization.
    pub fn factorize(client: &ComputeClient<R>, a: &ComplexDenseMatrix<R, F>) -> Result<Self> {
        let mut factor = a.clone_device(client)?;
        let pivots = zgetrf(client, &mut factor)?;
        Ok(Self { factor, pivots })
    }

    /// Factor `a` in-place, taking ownership.
    pub fn factorize_in_place(
        client: &ComputeClient<R>,
        mut a: ComplexDenseMatrix<R, F>,
    ) -> Result<Self> {
        let pivots = zgetrf(client, &mut a)?;
        Ok(Self { factor: a, pivots })
    }

    /// Underlying packed LU matrix.
    pub fn factor(&self) -> &ComplexDenseMatrix<R, F> {
        &self.factor
    }

    /// 0-based row pivot vector.
    pub fn pivots(&self) -> &[i32] {
        &self.pivots
    }

    /// Solve $\operatorname{op}(A) x = b$ into `x`.
    pub fn solve_op(
        &self,
        client: &ComputeClient<R>,
        op: ComplexOp,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        x.copy_from(client, b)?;
        zgetrs_vec(client, op, &self.factor, &self.pivots, x)
    }

    /// Solve $A x = b$ into `x`.
    pub fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.solve_op(client, ComplexOp::NoTrans, b, x)
    }

    /// Solve $\operatorname{op}(A) X = B$ into `x`.
    pub fn solve_mat_op(
        &self,
        client: &ComputeClient<R>,
        op: ComplexOp,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        x.copy_from(client, b)?;
        zgetrs(client, op, &self.factor, &self.pivots, x)
    }

    /// Solve $A X = B$ into `x`.
    pub fn solve_mat(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDenseMatrix<R, F>,
        x: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        self.solve_mat_op(client, ComplexOp::NoTrans, b, x)
    }
}

// ============================================================================
// 3. Complex Householder QR: zgeqrf / zunmqr / zqr_solve / ComplexDenseQr
// ============================================================================

const ZGEQRF_IB: usize = 32;
const ZGEQRF_T_STRIDE: usize = 33;

/// Single-CTA GPU unblocked complex Householder QR panel factorization (`m_rem x jb`, `jb <= 32`)
/// using LAPACK `zlarfg` convention: $H_k = I - \tau_k v_k v_k^H$, $H_k^H x = \beta e_0$ ($\beta \in \mathbb{R}$).
///
/// Updates up to 8 trailing panel columns simultaneously (1 warp of 32 lanes per column),
/// cutting synchronization barriers by ~12× over sequential column reductions.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgeqf2_panel_kernel<F: Float>(
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    tau_re: &mut Array<F>,
    tau_im: &mut Array<F>,
    a_off_u32: u32,
    lda_u32: u32,
    tau_off_u32: u32,
    m_rem_u32: u32,
    jb_u32: u32,
) {
    let m_rem = m_rem_u32 as usize;
    let jb = jb_u32 as usize;
    let lda = lda_u32 as usize;
    let a_off = a_off_u32 as usize;
    let tau_off = tau_off_u32 as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let warp = tid >> 5usize; // 0..8
    let lane = tid & 31usize; // 0..32
    let w_base = warp * 32usize;

    let mut s_re = SharedMemory::<F>::new(256usize);
    let mut s_im = SharedMemory::<F>::new(256usize);
    let mut s_scalars = SharedMemory::<F>::new(4usize); // [tau_r, tau_i, scale_r, scale_i]

    let mut k = 0usize;
    while k < jb {
        let col_k = a_off + k * lda;
        // 1. Compute sigma = sum_{r = k+1..m_rem} |a[r, k]|^2.
        let mut acc = F::new(0.0);
        let mut r = k + 1usize + tid;
        while r < m_rem {
            let ar = a_re[col_k + r];
            let ai = a_im[col_k + r];
            acc += ar * ar + ai * ai;
            r += stride;
        }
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

        if tid == 0 {
            let sigma = s_re[0];
            let x0r = a_re[col_k + k];
            let x0i = a_im[col_k + k];
            if sigma == F::new(0.0) && x0i == F::new(0.0) {
                tau_re[tau_off + k] = F::new(0.0);
                tau_im[tau_off + k] = F::new(0.0);
                s_scalars[0] = F::new(0.0);
                s_scalars[1] = F::new(0.0);
                s_scalars[2] = F::new(0.0);
                s_scalars[3] = F::new(0.0);
            } else {
                let norm = F::sqrt(x0r * x0r + x0i * x0i + sigma);
                let beta = if x0r >= F::new(0.0) { -norm } else { norm };
                let tr = (beta - x0r) / beta;
                let ti = -x0i / beta;
                let dr = x0r - beta;
                let di = x0i;
                let sr = cdiv_re::<F>(F::new(1.0), F::new(0.0), dr, di);
                let si = cdiv_im::<F>(F::new(1.0), F::new(0.0), dr, di);
                a_re[col_k + k] = beta;
                a_im[col_k + k] = F::new(0.0);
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

        if tr != F::new(0.0) || ti != F::new(0.0) {
            // 2. Scale v[k+1..m_rem] by 1 / (x0 - beta).
            let mut rr = k + 1usize + tid;
            while rr < m_rem {
                let ar = a_re[col_k + rr];
                let ai = a_im[col_k + rr];
                a_re[col_k + rr] = ar * sr - ai * si;
                a_im[col_k + rr] = ar * si + ai * sr;
                rr += stride;
            }
            sync_cube();

            // 3. Apply H_k^H = I - conj(tau_k) v_k v_k^H to 8 trailing columns in parallel.
            let ctau_r = tr;
            let ctau_i = -ti;
            let mut c_base = k + 1usize;
            while c_base < jb {
                let c = c_base + warp;
                let mut dot_r = F::new(0.0);
                let mut dot_i = F::new(0.0);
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
        k += 1usize;
    }
}

/// Extract the unit-lower-trapezoidal reflector matrix `Y` (`m_rem x jb`) from packed QR `A`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_unit_lower_y_kernel<F: Float>(
    a_re: &Array<F>,
    a_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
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
            y_re[tid] = F::new(1.0);
            y_im[tid] = F::new(0.0);
        } else {
            y_re[tid] = F::new(0.0);
            y_im[tid] = F::new(0.0);
        }
    }
}

/// Single-CTA GPU compact-WY triangular factor builder (`zlarft`):
/// Given the upper triangle of `Y^H Y` in `t_re, t_im` (`jb x jb`, `ld = ldt`, `jb <= 32`)
/// and `tau[tau_off..tau_off+jb]`, builds upper-triangular `T` (`jb x jb`) in-place
/// such that $H_0 H_1 \cdots H_{jb-1} = I - Y T Y^H$.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zlarft_from_gram_kernel<F: Float>(
    t_re: &mut Array<F>,
    t_im: &mut Array<F>,
    tau_re: &Array<F>,
    tau_im: &Array<F>,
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

    let mut sr = SharedMemory::<F>::new(1024usize);
    let mut si = SharedMemory::<F>::new(1024usize);
    let mut vr = SharedMemory::<F>::new(32usize);
    let mut vi = SharedMemory::<F>::new(32usize);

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
            sr[r + c * 32usize] = F::new(0.0);
            si[r + c * 32usize] = F::new(0.0);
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
            let mut sum_r = F::new(0.0);
            let mut sum_i = F::new(0.0);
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
    t_re: &Array<F>,
    t_im: &Array<F>,
    w1_re: &Array<F>,
    w1_im: &Array<F>,
    w2_re: &mut Array<F>,
    w2_im: &mut Array<F>,
    jb_u32: u32,
    n_c_u32: u32,
    #[comptime] conj_trans_t: bool,
) {
    let jb = jb_u32 as usize;
    let n_c = n_c_u32 as usize;
    let tx = UNIT_POS_X as usize; // 0..32 row
    let ty = UNIT_POS_Y as usize; // 0..8 -> 2 cols/thread = 16 cols/CTA
    let tid = ty * 32usize + tx;

    let mut st_re = SharedMemory::<F>::new(32usize * ZGEQRF_T_STRIDE);
    let mut st_im = SharedMemory::<F>::new(32usize * ZGEQRF_T_STRIDE);
    let mut sw_re = SharedMemory::<F>::new(16usize * ZGEQRF_T_STRIDE);
    let mut sw_im = SharedMemory::<F>::new(16usize * ZGEQRF_T_STRIDE);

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
        let mut s0r = F::new(0.0);
        let mut s0i = F::new(0.0);
        let mut s1r = F::new(0.0);
        let mut s1i = F::new(0.0);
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

/// Zero the strict lower-left block `T[k1..k1+k2, 0..k1]` and copy `T1` (`k1 x k1`) into
/// `T[0..k1, 0..k1]` (ld = k1 + k2) during compact-WY block merging.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn copy_t1_and_zero_lower_kernel<F: Float>(
    t1_re: &Array<F>,
    t1_im: &Array<F>,
    t_re: &mut Array<F>,
    t_im: &mut Array<F>,
    k1_u32: u32,
    k_tot_u32: u32,
) {
    let k1 = k1_u32 as usize;
    let k_tot = k_tot_u32 as usize;
    let idx = ABSOLUTE_POS;
    if idx < k_tot * k1 {
        let r = idx % k_tot;
        let c = idx / k_tot;
        if r < k1 {
            t_re[r + c * k_tot] = t1_re[r + c * k1];
            t_im[r + c * k_tot] = t1_im[r + c * k1];
        } else {
            t_re[r + c * k_tot] = F::new(0.0);
            t_im[r + c * k_tot] = F::new(0.0);
        }
    }
}

/// Build unit-lower `Y` (`m_rem x jb`) and compact-WY `T` (`jb x jb`, `jb <= 32`) into
/// caller-provided scratch buffers using `zherk(Upper)` for the Gram matrix `Y^H Y`.
#[allow(clippy::too_many_arguments)]
fn build_panel_y_and_t_into<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
        extract_unit_lower_y_kernel::launch_unchecked::<F, R>(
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
        zlarft_from_gram_kernel::launch_unchecked::<F, R>(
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

/// Apply compact-WY block reflector `(Y, T)` using preallocated scratch `(w1, w2)`:
/// - `Side::Left, NoTrans`:  $C \leftarrow C - Y (T (Y^H C))$
/// - `Side::Left, ConjTrans`: $C \leftarrow C - Y (T^H (Y^H C))$
/// - `Side::Right, NoTrans`: $C \leftarrow C - ((C Y) T) Y^H$
/// - `Side::Right, ConjTrans`: $C \leftarrow C - ((C Y) T^H) Y^H$
#[allow(clippy::too_many_arguments)]
fn apply_block_reflector_with_ws<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
                0,
                m_c,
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
                    zlarfb_apply_t_left_kernel::launch_unchecked::<F, R>(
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
                0,
                m_c,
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
                0,
                n_c,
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
                0,
                n_c,
                c_one,
                c_re,
                c_im,
                c_off,
                ldc,
            );
        }
    }
}

/// Build compact-WY `T_full` (`jb x jb`) for a merged 2-subpanel reflector `Y` (`m_rem x jb`,
/// `jb = k1 + k2`, `k1 <= 32`, `k2 <= 32`) where `t1` already holds the `k1 x k1` factor for
/// columns `0..k1`.
#[allow(clippy::too_many_arguments)]
fn build_merged_t64<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    y_re: RawBuf<'_>,
    y_im: RawBuf<'_>,
    tau_re: RawBuf<'_>,
    tau_im: RawBuf<'_>,
    tau_off: usize,
    m_rem: usize,
    k1: usize,
    k2: usize,
    t1_re: RawBuf<'_>,
    t1_im: RawBuf<'_>,
    g12_re: RawBuf<'_>,
    g12_im: RawBuf<'_>,
    tmp_re: RawBuf<'_>,
    tmp_im: RawBuf<'_>,
    t_full_re: RawBuf<'_>,
    t_full_im: RawBuf<'_>,
) {
    let jb = k1 + k2;
    let c_one = Complex::one();
    let c_zero = Complex::zero();
    let c_neg_one = Complex::from_real(-F::one());

    // 1. Copy T1 into top-left of T_full and zero bottom-left T_full[k1..jb, 0..k1].
    let (cc, cd) = launch_config_1d(jb * k1);
    unsafe {
        copy_t1_and_zero_lower_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            t1_re.as_arg(),
            t1_im.as_arg(),
            t_full_re.as_arg(),
            t_full_im.as_arg(),
            k1 as u32,
            jb as u32,
        );
    }

    // 2. Build T2 directly into T_full[k1..jb, k1..jb] (ld = jb) from Y[k1..m_rem, k1..jb].
    let m2 = m_rem - k1;
    let y2_off = k1 + k1 * m_rem;
    let t2_off = k1 + k1 * jb;
    zherk_submatrix(
        client,
        Uplo::Upper,
        ComplexOp::ConjTrans,
        k2,
        m2,
        F::one(),
        y_re,
        y_im,
        y2_off,
        m_rem,
        F::zero(),
        t_full_re,
        t_full_im,
        t2_off,
        jb,
    );
    unsafe {
        zlarft_from_gram_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            t_full_re.as_arg(),
            t_full_im.as_arg(),
            tau_re.as_arg(),
            tau_im.as_arg(),
            t2_off as u32,
            jb as u32,
            (tau_off + k1) as u32,
            k2 as u32,
        );
    }

    // 3. T12 = -T1 * (Y1^H Y2) * T2 into T_full[0..k1, k1..jb] (ld = jb).
    // Since Y2 is zero on rows 0..k1, Y1^H Y2 = Y[k1..m_rem, 0..k1]^H * Y[k1..m_rem, k1..jb].
    zgemm_submatrix(
        client,
        ComplexOp::ConjTrans,
        ComplexOp::NoTrans,
        k1,
        k2,
        m2,
        c_one,
        y_re,
        y_im,
        k1,
        m_rem,
        y_re,
        y_im,
        y2_off,
        m_rem,
        c_zero,
        g12_re,
        g12_im,
        0,
        k1,
    );
    zgemm_submatrix(
        client,
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        k1,
        k2,
        k1,
        c_neg_one,
        t1_re,
        t1_im,
        0,
        k1,
        g12_re,
        g12_im,
        0,
        k1,
        c_zero,
        tmp_re,
        tmp_im,
        0,
        k1,
    );
    zgemm_submatrix(
        client,
        ComplexOp::NoTrans,
        ComplexOp::NoTrans,
        k1,
        k2,
        k2,
        c_one,
        tmp_re,
        tmp_im,
        0,
        k1,
        t_full_re,
        t_full_im,
        t2_off,
        jb,
        c_zero,
        t_full_re,
        t_full_im,
        k1 * jb,
        jb,
    );
}

/// Reusable GPU scratch workspace for repeated [`zgeqrf_submatrix_with_ws`] calls
/// (e.g., large fronts inside `ComplexSparseQr::factorize`).
pub(crate) struct ZgeqrfWorkspace<R: Runtime, F: Float> {
    ib: usize,
    macro_nb: usize,
    y_ws: ComplexDenseMatrix<R, F>,
    t_ws: ComplexDenseMatrix<R, F>,
    t1_ws: ComplexDenseMatrix<R, F>,
    g12_ws: ComplexDenseMatrix<R, F>,
    tmp_ws: ComplexDenseMatrix<R, F>,
    w1_ws: ComplexDenseMatrix<R, F>,
    w2_ws: ComplexDenseMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ZgeqrfWorkspace<R, F> {
    pub(crate) fn new(client: &ComputeClient<R>, max_m: usize, max_n: usize) -> Self {
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let elem_bytes = core::mem::size_of::<F>();
        let ib = if 2 * 1024 * elem_bytes + 512 > max_smem {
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
        Self {
            ib,
            macro_nb,
            y_ws: ComplexDenseMatrix::<R, F>::uninit(client, max_m.max(1), macro_nb),
            t_ws: ComplexDenseMatrix::<R, F>::uninit(client, macro_nb, macro_nb),
            t1_ws: ComplexDenseMatrix::<R, F>::uninit(client, ib, ib),
            g12_ws: ComplexDenseMatrix::<R, F>::uninit(client, ib, ib),
            tmp_ws: ComplexDenseMatrix::<R, F>::uninit(client, ib, ib),
            w1_ws: ComplexDenseMatrix::<R, F>::uninit(client, macro_nb, max_n.max(1)),
            w2_ws: ComplexDenseMatrix::<R, F>::uninit(client, macro_nb, max_n.max(1)),
        }
    }
}

/// Internal blocked complex Householder QR on an `m x n` submatrix (`tau` has length `min(m, n)`).
///
/// Preallocates all panel/reflector workspaces once and merges pairs of `32`-column panels into
/// `64`-column compact-WY updates when `min(m, n) >= 128` for high BLAS-3 utilization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgeqrf_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
    let ws = ZgeqrfWorkspace::<R, F>::new(client, m, n);
    zgeqrf_submatrix_with_ws::<R, F>(
        client, m, n, a_re, a_im, a_offset, lda, tau_re, tau_im, tau_offset, &ws,
    );
}

/// Blocked complex Householder QR on an `m x n` submatrix using a caller-owned [`ZgeqrfWorkspace`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgeqrf_submatrix_with_ws<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    m: usize,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    tau_re: RawBuf<'_>,
    tau_im: RawBuf<'_>,
    tau_offset: usize,
    ws: &ZgeqrfWorkspace<R, F>,
) {
    let k_min = m.min(n);
    if k_min == 0 {
        return;
    }
    let ib = ws.ib;
    let macro_nb = if k_min >= 128 && n >= 128 {
        (ib * 2).min(ws.macro_nb)
    } else {
        ib
    };

    let (y_re, y_im) = ws.y_ws.raw_bufs();
    let (t_re, t_im) = ws.t_ws.raw_bufs();
    let (t1_re, t1_im) = ws.t1_ws.raw_bufs();
    let (g12_re, g12_im) = ws.g12_ws.raw_bufs();
    let (tmp_re, tmp_im) = ws.tmp_ws.raw_bufs();
    let (w1_re, w1_im) = ws.w1_ws.raw_bufs();
    let (w2_re, w2_im) = ws.w2_ws.raw_bufs();

    let mut j = 0usize;
    while j < k_min {
        let jb = (k_min - j).min(macro_nb);
        let m_rem = m - j;
        if jb <= ib {
            unsafe {
                zgeqf2_panel_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    tau_re.as_arg(),
                    tau_im.as_arg(),
                    (a_offset + j + j * lda) as u32,
                    lda as u32,
                    (tau_offset + j) as u32,
                    m_rem as u32,
                    jb as u32,
                );
            }
            let n_rem = n - (j + jb);
            if n_rem > 0 {
                build_panel_y_and_t_into::<R, F>(
                    client,
                    a_re,
                    a_im,
                    a_offset + j + j * lda,
                    lda,
                    tau_re,
                    tau_im,
                    tau_offset + j,
                    m_rem,
                    jb,
                    y_re,
                    y_im,
                    t_re,
                    t_im,
                );
                apply_block_reflector_with_ws::<R, F>(
                    client,
                    Side::Left,
                    ComplexOp::ConjTrans,
                    m_rem,
                    n_rem,
                    jb,
                    y_re,
                    y_im,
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
        } else {
            // Two-subpanel merged compact-WY macro-panel (k1 = ib, k2 = jb - ib <= ib).
            let k1 = ib;
            let k2 = jb - ib;
            unsafe {
                zgeqf2_panel_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    tau_re.as_arg(),
                    tau_im.as_arg(),
                    (a_offset + j + j * lda) as u32,
                    lda as u32,
                    (tau_offset + j) as u32,
                    m_rem as u32,
                    k1 as u32,
                );
            }
            // Build (Y1, T1) and apply to sub-panel 2 (k2 columns).
            build_panel_y_and_t_into::<R, F>(
                client,
                a_re,
                a_im,
                a_offset + j + j * lda,
                lda,
                tau_re,
                tau_im,
                tau_offset + j,
                m_rem,
                k1,
                y_re,
                y_im,
                t1_re,
                t1_im,
            );
            apply_block_reflector_with_ws::<R, F>(
                client,
                Side::Left,
                ComplexOp::ConjTrans,
                m_rem,
                k2,
                k1,
                y_re,
                y_im,
                t1_re,
                t1_im,
                w1_re,
                w1_im,
                w2_re,
                w2_im,
                a_re,
                a_im,
                a_offset + j + (j + k1) * lda,
                lda,
            );
            // Factor sub-panel 2 in-place.
            unsafe {
                zgeqf2_panel_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    tau_re.as_arg(),
                    tau_im.as_arg(),
                    (a_offset + (j + k1) + (j + k1) * lda) as u32,
                    lda as u32,
                    (tau_offset + j + k1) as u32,
                    (m_rem - k1) as u32,
                    k2 as u32,
                );
            }
            let n_rem = n - (j + jb);
            if n_rem > 0 {
                // Extract combined unit-lower Y (m_rem x jb) and merge T1 + T2 into T_full (jb x jb).
                let (cc_y, cd_y) = launch_config_1d(m_rem * jb);
                unsafe {
                    extract_unit_lower_y_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_y,
                        cd_y,
                        a_re.as_arg(),
                        a_im.as_arg(),
                        y_re.as_arg(),
                        y_im.as_arg(),
                        (a_offset + j + j * lda) as u32,
                        lda as u32,
                        m_rem as u32,
                        jb as u32,
                    );
                }
                build_merged_t64::<R, F>(
                    client,
                    y_re,
                    y_im,
                    tau_re,
                    tau_im,
                    tau_offset + j,
                    m_rem,
                    k1,
                    k2,
                    t1_re,
                    t1_im,
                    g12_re,
                    g12_im,
                    tmp_re,
                    tmp_im,
                    t_re,
                    t_im,
                );
                apply_block_reflector_with_ws::<R, F>(
                    client,
                    Side::Left,
                    ComplexOp::ConjTrans,
                    m_rem,
                    n_rem,
                    jb,
                    y_re,
                    y_im,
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
        }
        j += jb;
    }
}

/// Internal blocked unitary QR factor application (`zunmqr` on submatrices) with preallocated scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zunmqr_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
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
    let nb = if 2 * 1024 * elem_bytes + 512 > max_smem {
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

    let y_ws = ComplexDenseMatrix::<R, F>::uninit(client, q_dim, nb);
    let t_ws = ComplexDenseMatrix::<R, F>::uninit(client, nb, nb);
    let w1_ws = ComplexDenseMatrix::<R, F>::uninit(client, nb, other_dim);
    let w2_ws = ComplexDenseMatrix::<R, F>::uninit(client, nb, other_dim);
    let (y_re, y_im) = y_ws.raw_bufs();
    let (t_re, t_im) = t_ws.raw_bufs();
    let (w1_re, w1_im) = w1_ws.raw_bufs();
    let (w2_re, w2_im) = w2_ws.raw_bufs();

    let mut blocks = Vec::new();
    let mut j = 0usize;
    while j < k_ref {
        let jb = (k_ref - j).min(nb);
        blocks.push((j, jb));
        j += jb;
    }
    if !forward {
        blocks.reverse();
    }

    for (j0, jb) in blocks {
        let len = q_dim - j0;
        build_panel_y_and_t_into::<R, F>(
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
        match side {
            Side::Left => apply_block_reflector_with_ws::<R, F>(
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
            Side::Right => apply_block_reflector_with_ws::<R, F>(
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

/// Blocked GPU complex Householder QR factorization in-place: $A = Q R$ (`zgeqrf`/`cgeqrf`).
///
/// On exit, the upper triangle of `a` holds $R$ (with real diagonal entries), the strict lower
/// triangle stores the Householder reflector vectors $v_k$, and the returned vector holds complex
/// scalar factors $\tau$ of length `min(nrows, ncols)`.
pub fn zgeqrf<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut ComplexDenseMatrix<R, F>,
) -> Result<ComplexDeviceVec<R, F>> {
    let k = a.nrows().min(a.ncols());
    let tau = ComplexDeviceVec::<R, F>::zeros(client, k);
    if k == 0 {
        return Ok(tau);
    }
    let (a_re, a_im) = a.raw_bufs();
    let (t_re, t_im) = tau.raw_bufs();
    zgeqrf_submatrix::<R, F>(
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

/// Apply the unitary factor $Q$ (or $Q^H$) from [`zgeqrf`] to matrix `c` (`zunmqr`/`cunmqr`).
///
/// - `Side::Left, ComplexOp::NoTrans`: $C \leftarrow Q C$
/// - `Side::Left, ComplexOp::ConjTrans`: $C \leftarrow Q^H C$
/// - `Side::Right, ComplexOp::NoTrans`: $C \leftarrow C Q$
/// - `Side::Right, ComplexOp::ConjTrans`: $C \leftarrow C Q^H$
#[allow(clippy::too_many_arguments)]
pub fn zunmqr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    side: Side,
    op: ComplexOp,
    a_qr: &ComplexDenseMatrix<R, F>,
    tau: &ComplexDeviceVec<R, F>,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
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
    zunmqr_submatrix::<R, F>(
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

/// Alias for [`zunmqr`] matching the real `ormqr` naming convention.
#[allow(clippy::too_many_arguments)]
pub fn zormqr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    side: Side,
    op: ComplexOp,
    a_qr: &ComplexDenseMatrix<R, F>,
    tau: &ComplexDeviceVec<R, F>,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    zunmqr(client, side, op, a_qr, tau, c)
}

/// Solve a complex square or overdetermined least-squares system $\min_x \|A x - b\|_2$
/// (`m >= n`) using Householder QR (`zgeqrf` + `zunmqr` + `ztrsm`).
pub fn zqr_solve<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexDenseMatrix<R, F>,
    b: &ComplexDeviceVec<R, F>,
) -> Result<ComplexDeviceVec<R, F>> {
    let qr = ComplexDenseQr::factorize(client, a)?;
    qr.solve(client, b)
}

/// Solve a complex square or overdetermined least-squares system $\min_X \|A X - B\|_F$
/// (`m >= n`) for multiple right-hand sides.
pub fn zqr_solve_mat<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &ComplexDenseMatrix<R, F>,
    b: &ComplexDenseMatrix<R, F>,
) -> Result<ComplexDenseMatrix<R, F>> {
    let qr = ComplexDenseQr::factorize(client, a)?;
    qr.solve_mat(client, b)
}

/// Reusable complex dense Householder QR solver ($A = Q R$).
pub struct ComplexDenseQr<R: Runtime, F: Float> {
    a_qr: ComplexDenseMatrix<R, F>,
    tau: ComplexDeviceVec<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexDenseQr<R, F> {
    /// Clone `a` on device and compute its complex Householder QR factorization.
    pub fn factorize(client: &ComputeClient<R>, a: &ComplexDenseMatrix<R, F>) -> Result<Self> {
        let mut a_qr = a.clone_device(client)?;
        let tau = zgeqrf(client, &mut a_qr)?;
        Ok(Self { a_qr, tau })
    }

    /// Factor `a` in-place, taking ownership.
    pub fn factorize_in_place(
        client: &ComputeClient<R>,
        mut a: ComplexDenseMatrix<R, F>,
    ) -> Result<Self> {
        let tau = zgeqrf(client, &mut a)?;
        Ok(Self { a_qr: a, tau })
    }

    /// Packed QR matrix (upper triangle = $R$, strict lower triangle = reflectors).
    pub fn factor(&self) -> &ComplexDenseMatrix<R, F> {
        &self.a_qr
    }

    /// Householder scalar vector $\tau$.
    pub fn tau(&self) -> &ComplexDeviceVec<R, F> {
        &self.tau
    }

    /// Explicitly form the thin unitary factor $Q$ (`m x min(m, n)`).
    pub fn form_q(&self, client: &ComputeClient<R>) -> Result<ComplexDenseMatrix<R, F>> {
        let m = self.a_qr.nrows();
        let k = m.min(self.a_qr.ncols());
        let mut q = ComplexDenseMatrix::<R, F>::zeros(client, m, k);
        // Set diagonal of Q to 1 + 0i.
        if k > 0 {
            let (cc, cd) = launch_config_1d(k);
            unsafe {
                set_diag_one_kernel::launch_unchecked::<F, R>(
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

    /// Solve $\min_x \|A x - b\|_2$ (`nrows >= ncols`) returning a length-`ncols` solution vector.
    pub fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
    ) -> Result<ComplexDeviceVec<R, F>> {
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
        zunmqr_submatrix::<R, F>(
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
            let x = ComplexDeviceVec::<R, F>::uninit(client, n);
            let (cc, cd) = launch_config_1d(n);
            unsafe {
                copy_prefix_vec_kernel::launch_unchecked::<F, R>(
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

    /// Solve $\min_X \|A X - B\|_F$ (`nrows >= ncols`) for multiple right-hand sides.
    pub fn solve_mat(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDenseMatrix<R, F>,
    ) -> Result<ComplexDenseMatrix<R, F>> {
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
            let x = ComplexDenseMatrix::<R, F>::uninit(client, n, nrhs);
            let (cc, cd) = launch_config_1d(n * nrhs);
            unsafe {
                copy_top_rows_mat_kernel::launch_unchecked::<F, R>(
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
fn set_diag_one_kernel<F: Float>(a: &mut Array<F>, k_u32: u32, ld_u32: u32) {
    let i = ABSOLUTE_POS;
    if i < k_u32 as usize {
        a[i + i * (ld_u32 as usize)] = F::new(1.0);
    }
}

#[cube(launch_unchecked)]
fn copy_prefix_vec_kernel<F: Float>(
    src_re: &Array<F>,
    src_im: &Array<F>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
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
    src_re: &Array<F>,
    src_im: &Array<F>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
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

// Keep unused import guard clean in case DenseMatrix isn't directly referenced above.
#[allow(dead_code)]
fn _assert_dense_used<R: Runtime, F: Float>(_: &DenseMatrix<R, F>) {}
