//! Blocked lower-triangular dense Cholesky factorization (`potrf`) and solve (`potrs`, `potrs_vec`).
//!
//! Computes $A = L L^T$ in-place on the lower triangle of a column-major symmetric positive
//! definite (SPD) matrix $A$ (leaving the strictly upper triangle untouched), with device-resident
//! non-SPD status reporting matching LAPACK / cuSOLVER `info` semantics.

use core::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas2::trsv;
use crate::blas3::{syrk_submatrix, trsm_submatrix};
use crate::dense::{DenseMatrix, Diag, RawBuf, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::types::DeviceVec;

/// Panel block size for blocked Cholesky factorization (`32 * 33 * 8 = 8.4 KB` shared mem in `f64`).
const POTRF_BLOCK_SIZE: usize = 32;
const POTRF_SMEM_STRIDE: usize = POTRF_BLOCK_SIZE + 1;

/// Device-resident LAPACK/cuSOLVER-style status buffer returned by [`potrf_device_status`].
///
/// Contains a single `i32`:
/// - `0`: factorization succeeded ($A$ is symmetric positive definite).
/// - `k > 0`: the leading minor of order `k` (1-based) is not positive definite.
pub struct CholeskyStatus<R: Runtime> {
    handle: Handle,
    _marker: PhantomData<R>,
}

impl<R: Runtime> CholeskyStatus<R> {
    /// Allocate a zero-initialized status buffer on device.
    pub fn zero(client: &ComputeClient<R>) -> Self {
        let handle = client.create_from_slice(i32::as_bytes(&[0i32]));
        Self {
            handle,
            _marker: PhantomData,
        }
    }

    /// Underlying CubeCL buffer handle (`1 x i32`).
    #[inline]
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Read the raw `i32` status value back to the host.
    pub fn read_info(&self, client: &ComputeClient<R>) -> Result<i32> {
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let slice = i32::from_bytes(&bytes);
        slice
            .first()
            .copied()
            .ok_or_else(|| LibreSparseError::DeviceError("short CholeskyStatus read".to_string()))
    }

    /// Read the status from device and map any non-zero `info` to
    /// [`LibreSparseError::NotPositiveDefinite`].
    pub fn check(&self, client: &ComputeClient<R>) -> Result<()> {
        let info = self.read_info(client)?;
        if info == 0 {
            Ok(())
        } else {
            Err(LibreSparseError::NotPositiveDefinite {
                pivot: info as usize,
            })
        }
    }
}

#[cube(launch_unchecked)]
fn potrf_panel_kernel<F: Float>(
    a: &mut Array<F>,
    info: &mut Array<i32>,
    a_offset: u32,
    j0_u32: u32,
    jb_u32: u32,
    lda_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let a_off = a_offset as usize;
    let j0 = j0_u32 as usize;
    let jb = jb_u32 as usize;
    let lda = lda_u32 as usize;

    let mut s_flag = SharedMemory::<i32>::new(1usize);
    if tid == 0 {
        s_flag[0] = info[0];
    }
    sync_cube();

    // Workgroup-uniform early exit if an earlier panel already recorded a non-positive pivot.
    if s_flag[0] != 0 {
        terminate!();
    }

    let mut s = SharedMemory::<F>::new(POTRF_BLOCK_SIZE * POTRF_SMEM_STRIDE);
    let mut s_inv = SharedMemory::<F>::new(1usize);

    // Load lower triangle of the jb x jb panel into s[col * stride + row].
    if tid < jb {
        let mut c = 0usize;
        while c <= tid {
            s[c * POTRF_SMEM_STRIDE + tid] = a[a_off + tid + c * lda];
            c += 1;
        }
    }
    sync_cube();

    let mut k = 0usize;
    while k < jb {
        if tid == 0 {
            let diag = s[k * POTRF_SMEM_STRIDE + k];
            if diag > F::new(0.0) {
                let r = F::sqrt(diag);
                s[k * POTRF_SMEM_STRIDE + k] = r;
                s_inv[0] = F::new(1.0) / r;
            } else {
                info[0] = (j0 + k + 1) as i32;
                s_flag[0] = 1;
            }
        }
        sync_cube();

        if s_flag[0] != 0 {
            break;
        }

        let inv = s_inv[0];
        if tid > k && tid < jb {
            s[k * POTRF_SMEM_STRIDE + tid] *= inv;
        }
        sync_cube();

        if tid > k && tid < jb {
            let l_rk = s[k * POTRF_SMEM_STRIDE + tid];
            let mut c = k + 1;
            while c <= tid {
                let l_ck = s[k * POTRF_SMEM_STRIDE + c];
                let idx = c * POTRF_SMEM_STRIDE + tid;
                let cur = s[idx];
                s[idx] = cur - l_rk * l_ck;
                c += 1;
            }
        }
        sync_cube();

        k += 1;
    }

    if tid < jb {
        let mut c = 0usize;
        while c <= tid {
            a[a_off + tid + c * lda] = s[c * POTRF_SMEM_STRIDE + tid];
            c += 1;
        }
    }
}

/// Blocked lower-triangular Cholesky factorization ($A = L L^T$) on an arbitrary column-major
/// submatrix `(a_buf, a_offset, lda)` with global pivot base `global_col_base` and device status
/// buffer `info_buf` (`1 x i32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn potrf_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    n: usize,
    a_buf: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    global_col_base: usize,
    info_buf: RawBuf<'_>,
) {
    let mut j0 = 0usize;
    while j0 < n {
        let jb = POTRF_BLOCK_SIZE.min(n - j0);
        let panel_off = a_offset + j0 + j0 * lda;

        // 1. Factor diagonal block L11 = chol(A11).
        unsafe {
            potrf_panel_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(POTRF_BLOCK_SIZE as u32),
                a_buf.as_arg(),
                info_buf.as_arg(),
                panel_off as u32,
                (global_col_base + j0) as u32,
                jb as u32,
                lda as u32,
            );
        }

        let rem = n - (j0 + jb);
        if rem > 0 {
            let sub_panel_off = a_offset + (j0 + jb) + j0 * lda;
            let trailing_off = a_offset + (j0 + jb) + (j0 + jb) * lda;

            // 2. Solve L21 * L11^T = A21.
            trsm_submatrix(
                client,
                Side::Right,
                Uplo::Lower,
                Transpose::Trans,
                Diag::NonUnit,
                rem,
                jb,
                F::new(1.0),
                a_buf,
                panel_off,
                lda,
                a_buf,
                sub_panel_off,
                lda,
            );

            // 3. Trailing Schur complement update: A22 <- A22 - L21 * L21^T (lower triangle only).
            syrk_submatrix(
                client,
                Uplo::Lower,
                Transpose::NoTrans,
                rem,
                jb,
                F::new(-1.0),
                a_buf,
                sub_panel_off,
                lda,
                F::new(1.0),
                a_buf,
                trailing_off,
                lda,
            );
        }

        j0 += jb;
    }
}

/// Blocked lower-triangular Cholesky factorization ($A = L L^T$) with **zero host synchronization**.
///
/// Overwrites the lower triangle of `a` with $L$ (leaving the strictly upper triangle untouched)
/// and returns a device-resident [`CholeskyStatus`] handle. Call [`CholeskyStatus::check`] (or
/// [`potrf`]) when you want to read the status back to the host.
pub fn potrf_device_status<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<CholeskyStatus<R>> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrf (matrix A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }

    let status = CholeskyStatus::zero(client);
    let n = a.nrows();
    if n == 0 {
        return Ok(status);
    }

    potrf_submatrix::<R, F>(
        client,
        n,
        a.raw_buf(),
        0,
        a.ld(),
        0,
        RawBuf::new(status.handle(), 1),
    );

    Ok(status)
}

/// Blocked lower-triangular dense Cholesky factorization ($A = L L^T$).
///
/// Overwrites the lower triangle of `a` with $L$ (leaving the strictly upper triangle untouched)
/// and verifies positive definiteness, returning [`LibreSparseError::NotPositiveDefinite`] with
/// the 1-based pivot index if $A$ is not SPD.
pub fn potrf<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &mut DenseMatrix<R, F>,
) -> Result<()> {
    let status = potrf_device_status(client, a)?;
    status.check(client)
}

/// Solve $A X = B$ for a matrix of right-hand sides `b` given the lower Cholesky factor `l`
/// produced by [`potrf`] ($A = L L^T$), overwriting `b` with $X$.
pub fn potrs<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    l: &DenseMatrix<R, F>,
    b: &mut DenseMatrix<R, F>,
) -> Result<()> {
    if l.nrows() != l.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs (L must be square)",
            expected: l.nrows(),
            actual: l.ncols(),
        });
    }
    if b.nrows() != l.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs (B nrows)",
            expected: l.nrows(),
            actual: b.nrows(),
        });
    }

    let one = F::new(1.0);
    // Forward solve: L Y = B
    trsm_submatrix(
        client,
        Side::Left,
        Uplo::Lower,
        Transpose::NoTrans,
        Diag::NonUnit,
        b.nrows(),
        b.ncols(),
        one,
        l.raw_buf(),
        0,
        l.ld(),
        b.raw_buf(),
        0,
        b.ld(),
    );
    // Backward solve: L^T X = Y
    trsm_submatrix(
        client,
        Side::Left,
        Uplo::Lower,
        Transpose::Trans,
        Diag::NonUnit,
        b.nrows(),
        b.ncols(),
        one,
        l.raw_buf(),
        0,
        l.ld(),
        b.raw_buf(),
        0,
        b.ld(),
    );
    Ok(())
}

/// Solve $A x = b$ for a single vector right-hand side `x` given the lower Cholesky factor `l`
/// produced by [`potrf`] ($A = L L^T$), overwriting `x` with the solution.
pub fn potrs_vec<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    l: &DenseMatrix<R, F>,
    x: &mut DeviceVec<R, F>,
) -> Result<()> {
    if l.nrows() != l.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_vec (L must be square)",
            expected: l.nrows(),
            actual: l.ncols(),
        });
    }
    if x.len() != l.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "potrs_vec (x length)",
            expected: l.nrows(),
            actual: x.len(),
        });
    }

    // Forward solve: L y = b
    trsv(client, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, l, x)?;
    // Backward solve: L^T x = y
    trsv(client, Uplo::Lower, Transpose::Trans, Diag::NonUnit, l, x)?;
    Ok(())
}
