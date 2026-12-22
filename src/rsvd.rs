//! Randomized & Truncated Singular Value Decomposition (Halko–Martinsson–Tropp subspace
//! iteration) for large sparse ([`CsrMatrix`], [`CsrTransposePair`]), dense ([`DenseMatrix`]),
//! and matrix-free ([`RectangularOperator`]) operators.
//!
//! Computes a rank-$k$ approximate SVD $A \approx U_k \operatorname{diag}(\sigma_k) V_k^T$
//! entirely on GPU using:
//! - Pure-`u32` GPU Gaussian random sketch generation (zero host transfer, WebGPU/WGSL portable),
//! - BLAS-3 `csr_spmm` / `gemm` subspace iteration ($q$ power iterations with intermediate
//!   Householder QR stabilization via [`crate::geqrf`] + [`crate::ormqr`]),
//! - QR-reduced tiny $\ell \times \ell$ SVD via [`crate::gesvd`] ($\ell = \min(\min(m, n), k + p)$),
//!   avoiding expensive full $n \times \ell$ bidiagonalization.

use cubecl::prelude::*;

use crate::blas3::gemm;
use crate::dense::DenseMatrix;
use crate::descriptors::Transpose;
use crate::error::{LibreSparseError, Result};
use crate::krylov::CsrTransposePair;
use crate::spectral_common::{
    ASYNC_CHOL_MAX_K, AsyncCholQrWorkspace, cpu_small_svd, dense_transpose_gpu,
    f64_col_major_to_dense, f64_to_scalar, random_gaussian_matrix, thin_qr_orthonormalize_host_r,
};
use crate::spmm::{csr_spmm, csr_transpose};
use crate::spmv::csr_spmv;
use crate::svd::{SvdJob, gesvd};
use crate::traits::RectangularOperator;
use crate::types::{CsrMatrix, DeviceVec, launch_config_1d};

/// Configuration for randomized truncated SVD ([`rsvd_csr`], [`rsvd_dense`], [`rsvd_operator`]).
#[derive(Debug, Clone, Copy)]
pub struct RsvdConfig {
    /// Target truncation rank $k$ (`1 <= rank <= min(m, n)`).
    pub rank: usize,
    /// Extra Gaussian sketch columns $p$ beyond `rank` (default: `10`). Larger oversampling
    /// tightens the approximation error bound at minimal extra cost.
    pub oversampling: usize,
    /// Number of subspace power iterations $q$ (default: `2`). Increasing `power_iters`
    /// exponentially suppresses tail singular values when the spectrum decays slowly.
    pub power_iters: usize,
    /// Deterministic PRNG seed for the GPU Gaussian test matrix $\Omega$.
    pub seed: u64,
}

impl RsvdConfig {
    /// Create a configuration for target rank `rank` with sensible defaults (`oversampling = 10`,
    /// `power_iters = 2`).
    pub fn new(rank: usize) -> Self {
        Self {
            rank,
            oversampling: 10,
            power_iters: 2,
            seed: 0x5EED_CAFE_1234_5678,
        }
    }

    fn validate(&self, m: usize, n: usize) -> Result<usize> {
        if m == 0 || n == 0 {
            return Err(LibreSparseError::EmptyInput("rsvd"));
        }
        let min_dim = m.min(n);
        if self.rank == 0 || self.rank > min_dim {
            return Err(LibreSparseError::InvalidConfig(format!(
                "RsvdConfig::rank ({}) must satisfy 1 <= rank <= min(m, n) ({min_dim})",
                self.rank
            )));
        }
        Ok(self.rank.saturating_add(self.oversampling).min(min_dim))
    }
}

/// Output of randomized truncated SVD: $A \approx U \operatorname{diag}(\sigma) V^T$.
pub struct TruncatedSvdResult<R: Runtime, F: Float> {
    /// Top $k$ singular values in descending non-negative order ($\sigma_0 \ge \dots \ge \sigma_{k-1} \ge 0$).
    pub singular_values: DeviceVec<R, F>,
    /// Left singular vectors `U` (`m x k`, column-major with orthonormal columns $U^T U = I_k$).
    pub u: DenseMatrix<R, F>,
    /// Right singular vectors transposed `Vt` (`k x n`, column-major with orthonormal rows $V^T V = I_k$).
    pub vt: DenseMatrix<R, F>,
}

#[cube(launch_unchecked)]
fn copy_prefix_vec_kernel<F: Float>(src: &Array<F>, dst: &mut Array<F>, len_u32: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while i < len {
        dst[i] = src[i];
        i += stride;
    }
}

fn slice_prefix_vec<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src: &DeviceVec<R, F>,
    k: usize,
) -> DeviceVec<R, F> {
    let dst = DeviceVec::<R, F>::uninit(client, k);
    if k > 0 {
        let (cc, cd) = launch_config_1d(k);
        unsafe {
            copy_prefix_vec_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                src.as_array_arg(),
                dst.as_array_arg(),
                k as u32,
            );
        }
    }
    dst
}

/// Internal transposed adapter for wide matrices (`m < n`) so thin QR always acts on tall matrices.
struct TransposedRectOp<'a, O: ?Sized> {
    inner: &'a O,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float, O: RectangularOperator<R, F> + ?Sized>
    RectangularOperator<R, F> for TransposedRectOp<'_, O>
{
    fn nrows(&self) -> usize {
        self.inner.ncols()
    }

    fn ncols(&self) -> usize {
        self.inner.nrows()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.apply_transpose(client, x, y)
    }

    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        self.inner.apply(client, x, y)
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.apply_transpose_mat(client, x, y)
    }

    fn apply_transpose_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        self.inner.apply_mat(client, x, y)
    }
}

/// Borrowed `(A, A^T)` CSR operator avoiding cloning `A` in [`rsvd_csr`].
struct BorrowedCsrPair<'a, R: Runtime, F: Float> {
    a: &'a CsrMatrix<R, F>,
    a_t: CsrMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> RectangularOperator<R, F>
    for BorrowedCsrPair<'_, R, F>
{
    fn nrows(&self) -> usize {
        self.a.nrows()
    }

    fn ncols(&self) -> usize {
        self.a.ncols()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        csr_spmv(client, F::new(1.0), self.a, x, F::new(0.0), y)
    }

    fn apply_transpose(
        &self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        y: &mut DeviceVec<R, F>,
    ) -> Result<()> {
        csr_spmv(client, F::new(1.0), &self.a_t, x, F::new(0.0), y)
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        csr_spmm(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            self.a,
            x,
            F::new(0.0),
            y,
        )
    }

    fn apply_transpose_mat(
        &self,
        client: &ComputeClient<R>,
        x: &DenseMatrix<R, F>,
        y: &mut DenseMatrix<R, F>,
    ) -> Result<()> {
        csr_spmm(
            client,
            Transpose::NoTrans,
            F::new(1.0),
            &self.a_t,
            x,
            F::new(0.0),
            y,
        )
    }
}

/// Core HMT randomized SVD for tall-or-square operators (`m >= n >= l >= k`).
fn rsvd_tall_core<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    O: RectangularOperator<R, F> + ?Sized,
>(
    client: &ComputeClient<R>,
    op: &O,
    k: usize,
    l: usize,
    power_iters: usize,
    seed: u64,
) -> Result<TruncatedSvdResult<R, F>> {
    let m = op.nrows();
    let n = op.ncols();

    // Fast zero-host-sync GPU Shifted Cholesky-QR3 path for L2-resident tall-skinny sketches
    // (n >= 4*l, l <= 56, sketch <= 4 MiB) where host-sync and launch latency dominate over DRAM
    // traffic. Larger DRAM-bound sketches (e.g. 100K+ sparse rows) use adaptive 1/2-pass
    // `thin_qr_orthonormalize_host_r` with vec4 BLAS-3 GEMM to minimize memory passes.
    let sketch_bytes = m.saturating_mul(l).saturating_mul(size_of::<F>());
    let async_attempt = if n >= 4 * l && l <= ASYNC_CHOL_MAX_K && sketch_bytes <= 4 * 1024 * 1024 {
        let omega = random_gaussian_matrix::<R, F>(client, n, l, seed);
        let mut y = DenseMatrix::<R, F>::uninit(client, m, l);
        let mut q = DenseMatrix::<R, F>::uninit(client, m, l);
        let mut z = DenseMatrix::<R, F>::uninit(client, n, l);
        let mut q_z = DenseMatrix::<R, F>::uninit(client, n, l);
        let ws = AsyncCholQrWorkspace::<R, F>::new(client, m, l);

        // 1. Initial sample Y = A * Omega (m x l). `omega` is then free as n x l scratch.
        op.apply_mat(client, &omega, &mut y)?;

        // 2. Orthonormalize Q <- qr(Y) and zero sticky `status[0]` on GPU.
        if power_iters == 0 {
            ws.orthonormalize_async(client, &y, &y, &q, true, false, true);
        } else {
            ws.orthonormalize_async(client, &y, &q, &y, false, false, true);
            core::mem::swap(&mut y, &mut q);
        }

        // 3. Stabilized subspace power iterations: Z = qr(A^T Q), Q = qr(A Z).
        for pi in 0..power_iters {
            let is_last = pi + 1 == power_iters;
            op.apply_transpose_mat(client, &q, &mut z)?;
            ws.orthonormalize_async(client, &z, &q_z, &z, false, false, false);
            core::mem::swap(&mut z, &mut q_z);

            op.apply_mat(client, &q_z, &mut y)?;
            if is_last {
                ws.orthonormalize_async(client, &y, &y, &q, true, false, false);
            } else {
                ws.orthonormalize_async(client, &y, &q, &y, false, false, false);
                core::mem::swap(&mut y, &mut q);
            }
        }

        // 4. Project B^T = A^T * Q into `z`, orthonormalize `q_z = Q_B` preserving `z`,
        //    and compute `R_B = upper(Q_B^T * B^T)` + `status` in a SINGLE host readback.
        op.apply_transpose_mat(client, &q, &mut z)?;
        ws.orthonormalize_async(client, &z, &omega, &q_z, true, true, false);
        let (ok, r_b_host) = ws.finalize_r_and_check(client, &q_z, &z)?;
        if ok {
            Some((q, q_z, r_b_host))
        } else {
            None
        }
    } else {
        None
    };

    let (q, q_b, r_b_host) = if let Some(res) = async_attempt {
        res
    } else {
        // General / rank-deficient fallback path with Householder QR safety.
        let omega = random_gaussian_matrix::<R, F>(client, n, l, seed);
        let mut y = DenseMatrix::<R, F>::uninit(client, m, l);
        op.apply_mat(client, &omega, &mut y)?;

        let (mut q, _) = thin_qr_orthonormalize_host_r(client, &mut y, false, power_iters == 0)?;

        let mut z = DenseMatrix::<R, F>::uninit(client, n, l);
        for pi in 0..power_iters {
            let is_last = pi + 1 == power_iters;
            op.apply_transpose_mat(client, &q, &mut z)?;
            let (q_z, _) = thin_qr_orthonormalize_host_r(client, &mut z, false, false)?;
            op.apply_mat(client, &q_z, &mut y)?;
            let (q_y, _) = thin_qr_orthonormalize_host_r(client, &mut y, false, is_last)?;
            q = q_y;
        }

        op.apply_transpose_mat(client, &q, &mut z)?;
        let (q_b, r_b_host_opt) = thin_qr_orthonormalize_host_r(client, &mut z, true, true)?;
        let r_b_host = r_b_host_opt.expect("want_r = true");
        (q, q_b, r_b_host)
    };

    // 5. Small l x l thin SVD: R_B^T = U_hat * diag(sigma) * Vt_hat.
    //    For l <= 128, compute directly on CPU in f64 (<50 us vs ~3 ms of GPU launch overhead).
    let (singular_values, u_hat_k, vt_hat_k) = if l <= 128 {
        let mut r_b_t_host = vec![0.0f64; l * l];
        for col in 0..l {
            for row in 0..l {
                r_b_t_host[col + row * l] = r_b_host[row + col * l];
            }
        }
        let (sigma_host, u_host, vt_host) = cpu_small_svd(l, &r_b_t_host);

        let sv_vals: Vec<F> = sigma_host[..k]
            .iter()
            .map(|&s| f64_to_scalar::<F>(s))
            .collect();
        let singular_values = DeviceVec::from_slice(client, &sv_vals);

        let u_hat_k = f64_col_major_to_dense::<R, F>(client, l, k, &u_host[..(l * k)])?;

        // Extract top k rows of vt_host (l x l col-major) into k x l col-major.
        let mut vt_k_host = vec![0.0f64; k * l];
        for col in 0..l {
            for row in 0..k {
                vt_k_host[row + col * k] = vt_host[row + col * l];
            }
        }
        let vt_hat_k = f64_col_major_to_dense::<R, F>(client, k, l, &vt_k_host)?;
        (singular_values, u_hat_k, vt_hat_k)
    } else {
        let mut r_b_t_host = vec![0.0f64; l * l];
        for col in 0..l {
            for row in 0..l {
                r_b_t_host[col + row * l] = r_b_host[row + col * l];
            }
        }
        let r_b_t = f64_col_major_to_dense::<R, F>(client, l, l, &r_b_t_host)?;
        let small_svd = gesvd(client, SvdJob::Thin, &r_b_t)?;
        let u_hat = small_svd.u.expect("SvdJob::Thin produces U");
        let vt_hat = small_svd.vt.expect("SvdJob::Thin produces Vt");
        let singular_values = slice_prefix_vec(client, &small_svd.singular_values, k);
        let u_hat_k = u_hat.submatrix(0, 0, l, k)?.to_owned_matrix(client)?;
        let vt_hat_k = vt_hat.submatrix(0, 0, k, l)?.to_owned_matrix(client)?;
        (singular_values, u_hat_k, vt_hat_k)
    };

    // 6. Lift truncated factors back to ambient dimensions via BLAS-3 GEMM.
    //    U = Q (m x l) * U_hat[:, 0..k] (l x k)
    let mut u = DenseMatrix::<R, F>::uninit(client, m, k);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::NoTrans,
        F::new(1.0),
        &q,
        &u_hat_k,
        F::new(0.0),
        &mut u,
    )?;

    //    Vt = Vt_hat[0..k, :] (k x l) * Q_B^T (l x n) directly — avoids V buffer & transpose!
    let mut vt = DenseMatrix::<R, F>::uninit(client, k, n);
    gemm(
        client,
        Transpose::NoTrans,
        Transpose::Trans,
        F::new(1.0),
        &vt_hat_k,
        &q_b,
        F::new(0.0),
        &mut vt,
    )?;

    Ok(TruncatedSvdResult {
        singular_values,
        u,
        vt,
    })
}

/// Compute a randomized rank-$k$ truncated SVD of any [`RectangularOperator`] on GPU.
///
/// Automatically dispatches to BLAS-3 `csr_spmm` for [`CsrTransposePair`] and `gemm` for
/// [`DenseMatrix`], and handles both tall ($m \ge n$) and wide ($m < n$) matrices seamlessly.
pub fn rsvd_operator<
    R: Runtime,
    F: Float + CubeElement + num_traits::Float,
    O: RectangularOperator<R, F> + ?Sized,
>(
    client: &ComputeClient<R>,
    op: &O,
    config: &RsvdConfig,
) -> Result<TruncatedSvdResult<R, F>> {
    let m = op.nrows();
    let n = op.ncols();
    let l = config.validate(m, n)?;

    if m >= n {
        rsvd_tall_core(client, op, config.rank, l, config.power_iters, config.seed)
    } else {
        // Run on A^T (n x m, tall) and transpose the resulting factors:
        // A^T ≈ U_t * Sigma * Vt_t  =>  A ≈ Vt_t^T * Sigma * U_t^T.
        let t_op = TransposedRectOp { inner: op };
        let res_t = rsvd_tall_core(
            client,
            &t_op,
            config.rank,
            l,
            config.power_iters,
            config.seed,
        )?;
        let u = dense_transpose_gpu(client, &res_t.vt);
        let vt = dense_transpose_gpu(client, &res_t.u);
        Ok(TruncatedSvdResult {
            singular_values: res_t.singular_values,
            u,
            vt,
        })
    }
}

/// Compute a randomized rank-$k$ truncated SVD of a sparse [`CsrMatrix`] on GPU.
///
/// Transposes `a` once on GPU so all forward and transpose subspace iterations execute at full
/// `csr_spmm` throughput with zero float atomics.
pub fn rsvd_csr<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    config: &RsvdConfig,
) -> Result<TruncatedSvdResult<R, F>> {
    let _ = config.validate(a.nrows(), a.ncols())?;
    let a_t = csr_transpose(client, a)?;
    let pair = BorrowedCsrPair { a, a_t };
    rsvd_operator(client, &pair, config)
}

/// Compute a randomized rank-$k$ truncated SVD of a pre-transposed [`CsrTransposePair`] on GPU
/// (zero transpose cost).
pub fn rsvd_csr_pair<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    pair: &CsrTransposePair<R, F>,
    config: &RsvdConfig,
) -> Result<TruncatedSvdResult<R, F>> {
    rsvd_operator(client, pair, config)
}

/// Compute a randomized rank-$k$ truncated SVD of a column-major [`DenseMatrix`] on GPU using
/// BLAS-3 `gemm` subspace iteration.
pub fn rsvd_dense<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a: &DenseMatrix<R, F>,
    config: &RsvdConfig,
) -> Result<TruncatedSvdResult<R, F>> {
    rsvd_operator(client, a, config)
}
