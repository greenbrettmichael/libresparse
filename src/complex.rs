//! First-class complex arithmetic (`Complex<f32>` / `Complex<f64>`), GPU containers,
//! Complex BLAS L1–L3 (`zdotc`, `zdotu`, `znrm2`, `zscal`, `zdscal`, `zaxpy`, `zaxpby`,
//! `ziamax`, `zgemv`, `ztrsv`, `zgemm`, `zherk`, `zsyrk`, `ztrsm`), and Complex Sparse
//! Linear Algebra (`zcsr_spmv`, `zcsr_spmv_op`, `zcsr_spmm`, `zcsr_sptrsv`).
//!
//! # Device Memory Layout (Split-Buffer SoA)
//!
//! GPU containers ([`ComplexDeviceVec`], [`ComplexDenseMatrix`], [`ComplexCsrMatrix`]) store real
//! and imaginary components in paired contiguous device buffers (`re`, `im`). This layout:
//! - achieves 100% portable coalesced `vec4` / `LDG.128` memory transactions across CUDA, Vulkan
//!   SPIR-V, and WebGPU WGSL with zero struct-alignment hazards,
//! - shares a single CSR index structure (`row_ptr`, `col_ind`) across both components, and
//! - routes complex BLAS-3 (`zgemm`, `zherk`, `zsyrk`, `ztrsm`) directly onto the tuned
//!   real `gemm_submatrix` / `syrk_submatrix` / `gemm_tri_submatrix` engines.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::blas1::{
    DotScratch, block_reduce_sum, finish_reduce_sum, finish_reduce_sum_dual, plane_reduce_params,
    reduce_blocks_vecs,
};
use crate::blas3::{gemm_submatrix, gemm_tri_submatrix, syrk_submatrix};
use crate::dense::{DenseMatrix, RawBuf, scale_submatrix};
use crate::descriptors::{Diag, Side, Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::sptrsv::{CsrTriangularAnalysis, WavefrontGroup};
use crate::symbolic::validate_rect_csr_pattern;
use crate::types::{
    DeviceScalar, DeviceVec, WORKGROUP_SIZE, hash_csr_pattern, launch_config_1d,
    max_fused_workgroup_size, next_pattern_id,
};

// ============================================================================
// Core Complex<F> scalar type and ComplexOp descriptor
// ============================================================================

/// Complex scalar $z = \operatorname{re} + i\,\operatorname{im}$ with C-compatible layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex<F> {
    /// Real part.
    pub re: F,
    /// Imaginary part.
    pub im: F,
}

/// Single-precision complex scalar (`Complex<f32>`).
pub type Complex32 = Complex<f32>;

/// Double-precision complex scalar (`Complex<f64>`).
pub type Complex64 = Complex<f64>;

impl<F> Complex<F> {
    /// Construct a new complex scalar `re + i * im`.
    #[inline]
    pub const fn new(re: F, im: F) -> Self {
        Self { re, im }
    }
}

impl<F: num_traits::Float> Complex<F> {
    /// Construct a purely real complex scalar `re + 0i`.
    #[inline]
    pub fn from_real(re: F) -> Self {
        Self {
            re,
            im: F::zero(),
        }
    }

    /// Additive identity `0 + 0i`.
    #[inline]
    pub fn zero() -> Self {
        Self {
            re: F::zero(),
            im: F::zero(),
        }
    }

    /// Multiplicative identity `1 + 0i`.
    #[inline]
    pub fn one() -> Self {
        Self {
            re: F::one(),
            im: F::zero(),
        }
    }

    /// Imaginary unit `0 + 1i`.
    #[inline]
    pub fn i() -> Self {
        Self {
            re: F::zero(),
            im: F::one(),
        }
    }

    /// Complex conjugate $\bar{z} = \operatorname{re} - i\,\operatorname{im}$.
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus $|z|^2 = \operatorname{re}^2 + \operatorname{im}^2$.
    #[inline]
    pub fn norm_sqr(self) -> F {
        self.re * self.re + self.im * self.im
    }

    /// Modulus $|z| = \sqrt{\operatorname{re}^2 + \operatorname{im}^2}$ (overflow-safe via `hypot`).
    #[inline]
    pub fn norm(self) -> F {
        self.re.hypot(self.im)
    }

    /// Multiplicative inverse $1 / z = \bar{z} / |z|^2$ using Smith's scaling to avoid overflow.
    #[inline]
    pub fn inv(self) -> Self {
        let ar = self.re.abs();
        let ai = self.im.abs();
        if ar >= ai {
            let r = self.im / self.re;
            let denom = self.re + self.im * r;
            Self {
                re: F::one() / denom,
                im: -r / denom,
            }
        } else {
            let r = self.re / self.im;
            let denom = self.im + self.re * r;
            Self {
                re: r / denom,
                im: -F::one() / denom,
            }
        }
    }

    /// Returns `true` if both real and imaginary parts are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Convert to `Complex<f64>`.
    #[inline]
    pub fn to_c64(self) -> Complex<f64> {
        Complex::new(
            self.re.to_f64().unwrap_or(0.0),
            self.im.to_f64().unwrap_or(0.0),
        )
    }

    /// Convert from `Complex<f64>`.
    #[inline]
    pub fn from_c64(z: Complex<f64>) -> Self {
        Self {
            re: F::from(z.re).unwrap_or_else(F::zero),
            im: F::from(z.im).unwrap_or_else(F::zero),
        }
    }
}

impl<F: num_traits::Float> From<F> for Complex<F> {
    #[inline]
    fn from(re: F) -> Self {
        Self::from_real(re)
    }
}

impl<F: num_traits::Float> Neg for Complex<F> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<F: num_traits::Float> Add for Complex<F> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<F: num_traits::Float> Sub for Complex<F> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<F: num_traits::Float> Mul for Complex<F> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<F: num_traits::Float> Mul<F> for Complex<F> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: F) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

impl<F: num_traits::Float> Div for Complex<F> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        // Smith's algorithm for overflow-resistant complex division.
        let ar = rhs.re.abs();
        let ai = rhs.im.abs();
        if ar >= ai {
            let r = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / denom,
                im: (self.im - self.re * r) / denom,
            }
        } else {
            let r = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / denom,
                im: (self.im * r - self.re) / denom,
            }
        }
    }
}

impl<F: num_traits::Float> Div<F> for Complex<F> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: F) -> Self {
        Self {
            re: self.re / rhs,
            im: self.im / rhs,
        }
    }
}

impl<F: num_traits::Float> AddAssign for Complex<F> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<F: num_traits::Float> SubAssign for Complex<F> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<F: num_traits::Float> MulAssign for Complex<F> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<F: num_traits::Float> DivAssign for Complex<F> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<F: fmt::Display + PartialOrd + num_traits::Zero + Neg<Output = F> + Copy> fmt::Display
    for Complex<F>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im < F::zero() {
            write!(f, "{}-{}i", self.re, -self.im)
        } else {
            write!(f, "{}+{}i", self.re, self.im)
        }
    }
}

/// Complex matrix operation specifier (matching BLAS `CBLAS_TRANSPOSE` / `cublasOperation_t`
/// with full Hermitian conjugate transpose support).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComplexOp {
    /// Use the matrix as-is ($A$).
    NoTrans,
    /// Use the unconjugated transpose ($A^T$).
    Trans,
    /// Use the Hermitian conjugate transpose ($A^H = \overline{A}^T$).
    ConjTrans,
}

impl ComplexOp {
    /// Underlying transpose flag (`NoTrans` vs `Trans`).
    #[inline]
    pub(crate) fn transpose(self) -> Transpose {
        match self {
            ComplexOp::NoTrans => Transpose::NoTrans,
            ComplexOp::Trans | ComplexOp::ConjTrans => Transpose::Trans,
        }
    }

    /// Whether the imaginary part is negated (`ConjTrans`).
    #[inline]
    pub(crate) fn is_conj(self) -> bool {
        matches!(self, ComplexOp::ConjTrans)
    }

    /// Whether the matrix is transposed (`Trans` or `ConjTrans`).
    #[inline]
    pub(crate) fn is_trans(self) -> bool {
        !matches!(self, ComplexOp::NoTrans)
    }
}

impl From<Transpose> for ComplexOp {
    #[inline]
    fn from(t: Transpose) -> Self {
        match t {
            Transpose::NoTrans => ComplexOp::NoTrans,
            Transpose::Trans => ComplexOp::Trans,
        }
    }
}

/// Symmetry structure selector for complex sparse $L D L^*$ factorizations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComplexSymmetry {
    /// Hermitian matrix ($A = A^H$): factors $P A P^T = L D L^H$ with real diagonal / $2\times 2$
    /// Hermitian pivots and exact [`crate::Inertia`].
    Hermitian,
    /// Complex-symmetric matrix ($A = A^T \ne A^H$, e.g. frequency-domain Helmholtz / EM / RF):
    /// factors $P A P^T = L D L^T$ with unconjugated $L^T$ and complex diagonal / $2\times 2$ pivots.
    Symmetric,
}

// ============================================================================
// GPU Containers: ComplexDeviceVec, ComplexDenseMatrix, ComplexCsrMatrix
// ============================================================================

/// Complex vector residing in GPU memory in split-buffer (SoA) `(re, im)` layout.
pub struct ComplexDeviceVec<R: Runtime, F: Float> {
    pub(crate) re: DeviceVec<R, F>,
    pub(crate) im: DeviceVec<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexDeviceVec<R, F> {
    /// Upload an interleaved host slice `&[Complex<F>]` into split SoA GPU buffers.
    pub fn from_slice(client: &ComputeClient<R>, data: &[Complex<F>]) -> Self {
        let mut re_host = Vec::with_capacity(data.len());
        let mut im_host = Vec::with_capacity(data.len());
        for &z in data {
            re_host.push(z.re);
            im_host.push(z.im);
        }
        Self {
            re: DeviceVec::from_slice(client, &re_host),
            im: DeviceVec::from_slice(client, &im_host),
        }
    }

    /// Upload separate real and imaginary host slices of equal length.
    pub fn from_real_imag(client: &ComputeClient<R>, re: &[F], im: &[F]) -> Result<Self> {
        if re.len() != im.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexDeviceVec::from_real_imag",
                expected: re.len(),
                actual: im.len(),
            });
        }
        Ok(Self {
            re: DeviceVec::from_slice(client, re),
            im: DeviceVec::from_slice(client, im),
        })
    }

    /// Construct from pre-existing real and imaginary [`DeviceVec`]s of equal length.
    pub fn from_parts(re: DeviceVec<R, F>, im: DeviceVec<R, F>) -> Result<Self> {
        if re.len() != im.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexDeviceVec::from_parts",
                expected: re.len(),
                actual: im.len(),
            });
        }
        Ok(Self { re, im })
    }

    /// Allocate a zero-initialized complex vector of length `len` on device.
    pub fn zeros(client: &ComputeClient<R>, len: usize) -> Self {
        Self {
            re: DeviceVec::zeros(client, len),
            im: DeviceVec::zeros(client, len),
        }
    }

    /// Allocate an uninitialized complex vector of length `len` on device.
    pub fn uninit(client: &ComputeClient<R>, len: usize) -> Self {
        Self {
            re: DeviceVec::uninit(client, len),
            im: DeviceVec::uninit(client, len),
        }
    }

    /// Number of complex elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.re.len()
    }

    /// Returns `true` if the vector has zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.re.is_empty()
    }

    /// Real component [`DeviceVec`].
    #[inline]
    pub fn re(&self) -> &DeviceVec<R, F> {
        &self.re
    }

    /// Imaginary component [`DeviceVec`].
    #[inline]
    pub fn im(&self) -> &DeviceVec<R, F> {
        &self.im
    }

    /// Mutable real component [`DeviceVec`].
    #[inline]
    pub fn re_mut(&mut self) -> &mut DeviceVec<R, F> {
        &mut self.re
    }

    /// Mutable imaginary component [`DeviceVec`].
    #[inline]
    pub fn im_mut(&mut self) -> &mut DeviceVec<R, F> {
        &mut self.im
    }

    /// Mutable borrow of both `(re, im)` parts simultaneously.
    #[inline]
    pub fn parts_mut(&mut self) -> (&mut DeviceVec<R, F>, &mut DeviceVec<R, F>) {
        (&mut self.re, &mut self.im)
    }

    /// Download to host as `Vec<Complex<F>>`.
    pub fn to_vec(&self, client: &ComputeClient<R>) -> Result<Vec<Complex<F>>> {
        let re = self.re.to_vec(client)?;
        let im = self.im.to_vec(client)?;
        Ok(re
            .into_iter()
            .zip(im)
            .map(|(r, i)| Complex::new(r, i))
            .collect())
    }

    /// Download to host as separate `(re, im)` vectors.
    pub fn to_real_imag(&self, client: &ComputeClient<R>) -> Result<(Vec<F>, Vec<F>)> {
        Ok((self.re.to_vec(client)?, self.im.to_vec(client)?))
    }

    /// Copy `src` into `self` on device without host synchronization.
    pub fn copy_from(&mut self, client: &ComputeClient<R>, src: &Self) -> Result<()> {
        self.re.copy_from(client, &src.re)?;
        self.im.copy_from(client, &src.im)
    }

    /// Deep device-to-device clone.
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Result<Self> {
        let mut out = Self::uninit(client, self.len());
        out.copy_from(client, self)?;
        Ok(out)
    }

    /// Fill with zeros on device.
    pub fn fill_zero(&mut self, client: &ComputeClient<R>) {
        self.re.fill_zero(client);
        self.im.fill_zero(client);
    }

    #[inline]
    pub(crate) fn raw_bufs(&self) -> (RawBuf<'_>, RawBuf<'_>) {
        (
            RawBuf::new(self.re.handle(), self.re.len()),
            RawBuf::new(self.im.handle(), self.im.len()),
        )
    }
}

/// Column-major dense complex matrix residing in GPU memory in split-buffer (SoA) `(re, im)` layout.
pub struct ComplexDenseMatrix<R: Runtime, F: Float> {
    pub(crate) re: DenseMatrix<R, F>,
    pub(crate) im: DenseMatrix<R, F>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexDenseMatrix<R, F> {
    /// Upload a column-major interleaved slice `&[Complex<F>]` (`len == nrows * ncols`).
    pub fn from_col_major(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        data: &[Complex<F>],
    ) -> Result<Self> {
        let expected = nrows * ncols;
        if data.len() != expected {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexDenseMatrix::from_col_major",
                expected,
                actual: data.len(),
            });
        }
        let mut re_host = Vec::with_capacity(expected);
        let mut im_host = Vec::with_capacity(expected);
        for &z in data {
            re_host.push(z.re);
            im_host.push(z.im);
        }
        Ok(Self {
            re: DenseMatrix::from_col_major(client, nrows, ncols, &re_host)?,
            im: DenseMatrix::from_col_major(client, nrows, ncols, &im_host)?,
        })
    }

    /// Upload a row-major interleaved slice `&[Complex<F>]` (`len == nrows * ncols`).
    pub fn from_row_major(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        data: &[Complex<F>],
    ) -> Result<Self> {
        let expected = nrows * ncols;
        if data.len() != expected {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexDenseMatrix::from_row_major",
                expected,
                actual: data.len(),
            });
        }
        let mut re_host = vec![F::zero(); expected];
        let mut im_host = vec![F::zero(); expected];
        for r in 0..nrows {
            for c in 0..ncols {
                let z = data[r * ncols + c];
                re_host[r + c * nrows] = z.re;
                im_host[r + c * nrows] = z.im;
            }
        }
        Ok(Self {
            re: DenseMatrix::from_col_major(client, nrows, ncols, &re_host)?,
            im: DenseMatrix::from_col_major(client, nrows, ncols, &im_host)?,
        })
    }

    /// Upload separate column-major real and imaginary slices.
    pub fn from_real_imag_col_major(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        re: &[F],
        im: &[F],
    ) -> Result<Self> {
        Ok(Self {
            re: DenseMatrix::from_col_major(client, nrows, ncols, re)?,
            im: DenseMatrix::from_col_major(client, nrows, ncols, im)?,
        })
    }

    /// Construct from pre-existing [`DenseMatrix`] components with identical shape and `ld`.
    pub fn from_parts(re: DenseMatrix<R, F>, im: DenseMatrix<R, F>) -> Result<Self> {
        if re.nrows() != im.nrows() || re.ncols() != im.ncols() || re.ld() != im.ld() {
            return Err(LibreSparseError::InvalidMatrix(format!(
                "ComplexDenseMatrix::from_parts shape/ld mismatch: re=({}x{}, ld={}) vs im=({}x{}, ld={})",
                re.nrows(),
                re.ncols(),
                re.ld(),
                im.nrows(),
                im.ncols(),
                im.ld(),
            )));
        }
        Ok(Self { re, im })
    }

    /// Allocate a zero-initialized `nrows x ncols` complex matrix on device.
    pub fn zeros(client: &ComputeClient<R>, nrows: usize, ncols: usize) -> Self {
        Self {
            re: DenseMatrix::zeros(client, nrows, ncols),
            im: DenseMatrix::zeros(client, nrows, ncols),
        }
    }

    /// Allocate an `n x n` complex identity matrix on device.
    pub fn identity(client: &ComputeClient<R>, n: usize) -> Self {
        Self {
            re: DenseMatrix::identity(client, n),
            im: DenseMatrix::zeros(client, n, n),
        }
    }

    /// Allocate an uninitialized `nrows x ncols` complex matrix on device.
    pub fn uninit(client: &ComputeClient<R>, nrows: usize, ncols: usize) -> Self {
        Self {
            re: DenseMatrix::uninit(client, nrows, ncols),
            im: DenseMatrix::uninit(client, nrows, ncols),
        }
    }

    /// Number of rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.re.nrows()
    }

    /// Number of columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.re.ncols()
    }

    /// Leading dimension (`ld >= nrows`).
    #[inline]
    pub fn ld(&self) -> usize {
        self.re.ld()
    }

    /// Real component [`DenseMatrix`].
    #[inline]
    pub fn re(&self) -> &DenseMatrix<R, F> {
        &self.re
    }

    /// Imaginary component [`DenseMatrix`].
    #[inline]
    pub fn im(&self) -> &DenseMatrix<R, F> {
        &self.im
    }

    /// Mutable real component [`DenseMatrix`].
    #[inline]
    pub fn re_mut(&mut self) -> &mut DenseMatrix<R, F> {
        &mut self.re
    }

    /// Mutable imaginary component [`DenseMatrix`].
    #[inline]
    pub fn im_mut(&mut self) -> &mut DenseMatrix<R, F> {
        &mut self.im
    }

    /// Mutable borrow of both `(re, im)` parts simultaneously.
    #[inline]
    pub fn parts_mut(&mut self) -> (&mut DenseMatrix<R, F>, &mut DenseMatrix<R, F>) {
        (&mut self.re, &mut self.im)
    }

    /// Download to host as column-major `Vec<Complex<F>>`.
    pub fn to_col_major(&self, client: &ComputeClient<R>) -> Result<Vec<Complex<F>>> {
        let re = self.re.to_col_major_vec(client)?;
        let im = self.im.to_col_major_vec(client)?;
        Ok(re
            .into_iter()
            .zip(im)
            .map(|(r, i)| Complex::new(r, i))
            .collect())
    }

    /// Download to host as row-major `Vec<Complex<F>>`.
    pub fn to_row_major(&self, client: &ComputeClient<R>) -> Result<Vec<Complex<F>>> {
        let col = self.to_col_major(client)?;
        let m = self.nrows();
        let n = self.ncols();
        let mut row = vec![Complex::zero(); m * n];
        for r in 0..m {
            for c in 0..n {
                row[r * n + c] = col[r + c * m];
            }
        }
        Ok(row)
    }

    /// Copy `src` into `self` on device.
    pub fn copy_from(&mut self, client: &ComputeClient<R>, src: &Self) -> Result<()> {
        self.re.copy_from(client, &src.re)?;
        self.im.copy_from(client, &src.im)
    }

    /// Deep device-to-device clone.
    pub fn clone_device(&self, client: &ComputeClient<R>) -> Result<Self> {
        let mut out = Self::uninit(client, self.nrows(), self.ncols());
        out.copy_from(client, self)?;
        Ok(out)
    }

    /// Copy column `col` into a [`ComplexDeviceVec`] on device.
    pub fn copy_col_to_vec(
        &self,
        client: &ComputeClient<R>,
        col: usize,
        dst: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.re.copy_col_to_vec(client, col, &mut dst.re)?;
        self.im.copy_col_to_vec(client, col, &mut dst.im)
    }

    /// Copy a [`ComplexDeviceVec`] into column `col` on device.
    pub fn copy_vec_to_col(
        &mut self,
        client: &ComputeClient<R>,
        col: usize,
        src: &ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        self.re.copy_vec_to_col(client, col, &src.re)?;
        self.im.copy_vec_to_col(client, col, &src.im)
    }

    #[inline]
    pub(crate) fn raw_bufs(&self) -> (RawBuf<'_>, RawBuf<'_>) {
        (self.re.raw_buf(), self.im.raw_buf())
    }
}

/// 0-based Compressed Sparse Row (CSR) complex matrix residing in GPU memory.
///
/// Shares a single pair of index buffers (`row_ptr`, `col_ind`) across split real (`val_re`) and
/// imaginary (`val_im`) value arrays.
pub struct ComplexCsrMatrix<R: Runtime, F: Float> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    pattern_id: u64,
    row_ptr: Handle,
    col_ind: Handle,
    val_re: Handle,
    val_im: Handle,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexCsrMatrix<R, F> {
    /// Construct a device-resident [`ComplexCsrMatrix`] from validated 0-based CSR arrays and
    /// interleaved `&[Complex<F>]` values.
    pub fn from_csr(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<Self> {
        let mut re = Vec::with_capacity(values.len());
        let mut im = Vec::with_capacity(values.len());
        for &z in values {
            re.push(z.re);
            im.push(z.im);
        }
        Self::from_csr_real_imag(client, nrows, ncols, row_ptr, col_ind, &re, &im)
    }

    /// Alias for [`Self::from_csr`], matching [`crate::CsrMatrix::from_host`].
    #[inline]
    pub fn from_host(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<Self> {
        Self::from_csr(client, nrows, ncols, row_ptr, col_ind, values)
    }

    /// Construct a device-resident [`ComplexCsrMatrix`] from validated 0-based CSR arrays and
    /// separate real/imaginary value slices.
    pub fn from_csr_real_imag(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        val_re: &[F],
        val_im: &[F],
    ) -> Result<Self> {
        validate_rect_csr_pattern(nrows, ncols, row_ptr, col_ind)?;
        let nnz = col_ind.len();
        if val_re.len() != nnz || val_im.len() != nnz {
            return Err(LibreSparseError::InvalidCsr(format!(
                "ComplexCsrMatrix: value lengths ({}, {}) != nnz ({nnz})",
                val_re.len(),
                val_im.len()
            )));
        }

        let row_ptr_h = client.create_from_slice(i32::as_bytes(row_ptr));
        let col_ind_h = if nnz == 0 {
            client.create_from_slice(i32::as_bytes(&[0i32]))
        } else {
            client.create_from_slice(i32::as_bytes(col_ind))
        };
        let val_re_h = if nnz == 0 {
            client.create_from_slice(F::as_bytes(&[F::zero()]))
        } else {
            client.create_from_slice(F::as_bytes(val_re))
        };
        let val_im_h = if nnz == 0 {
            client.create_from_slice(F::as_bytes(&[F::zero()]))
        } else {
            client.create_from_slice(F::as_bytes(val_im))
        };

        let pattern_id = hash_csr_pattern(nrows, ncols, row_ptr, col_ind) ^ next_pattern_id();
        Ok(Self {
            nrows,
            ncols,
            nnz,
            pattern_id,
            row_ptr: row_ptr_h,
            col_ind: col_ind_h,
            val_re: val_re_h,
            val_im: val_im_h,
            _marker: PhantomData,
        })
    }

    /// Construct a [`ComplexCsrMatrix`] from COO triplets `(row, col, val)`, sorting columns within
    /// each row and summing duplicates.
    pub fn from_triplets(
        client: &ComputeClient<R>,
        nrows: usize,
        ncols: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[Complex<F>],
    ) -> Result<Self> {
        if rows.len() != cols.len() || rows.len() != vals.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexCsrMatrix::from_triplets",
                expected: rows.len(),
                actual: vals.len(),
            });
        }
        let mut entries: Vec<(usize, usize, Complex<F>)> = Vec::with_capacity(rows.len());
        for i in 0..rows.len() {
            if rows[i] >= nrows || cols[i] >= ncols {
                return Err(LibreSparseError::InvalidCsr(format!(
                    "triplet ({}, {}) out of bounds for {}x{}",
                    rows[i], cols[i], nrows, ncols
                )));
            }
            entries.push((rows[i], cols[i], vals[i]));
        }
        entries.sort_unstable_by_key(|&(r, c, _)| (r, c));

        let mut row_ptr = vec![0i32; nrows + 1];
        let mut col_ind = Vec::with_capacity(entries.len());
        let mut val_re = Vec::with_capacity(entries.len());
        let mut val_im = Vec::with_capacity(entries.len());

        let mut idx = 0usize;
        for r in 0..nrows {
            while idx < entries.len() && entries[idx].0 == r {
                let c = entries[idx].1;
                let mut sum = entries[idx].2;
                idx += 1;
                while idx < entries.len() && entries[idx].0 == r && entries[idx].1 == c {
                    sum += entries[idx].2;
                    idx += 1;
                }
                col_ind.push(c as i32);
                val_re.push(sum.re);
                val_im.push(sum.im);
            }
            row_ptr[r + 1] = col_ind.len() as i32;
        }
        Self::from_csr_real_imag(client, nrows, ncols, &row_ptr, &col_ind, &val_re, &val_im)
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    #[inline]
    pub fn pattern_id(&self) -> u64 {
        self.pattern_id
    }

    #[inline]
    pub(crate) fn row_ptr_handle(&self) -> &Handle {
        &self.row_ptr
    }

    #[inline]
    pub(crate) fn col_ind_handle(&self) -> &Handle {
        &self.col_ind
    }

    #[inline]
    pub(crate) fn val_re_handle(&self) -> &Handle {
        &self.val_re
    }

    #[inline]
    pub(crate) fn val_im_handle(&self) -> &Handle {
        &self.val_im
    }

    pub(crate) fn from_raw_parts_unchecked(
        row_ptr: Handle,
        col_ind: Handle,
        val_re: Handle,
        val_im: Handle,
        nrows: usize,
        ncols: usize,
        nnz: usize,
    ) -> Self {
        Self {
            nrows,
            ncols,
            nnz,
            pattern_id: next_pattern_id(),
            row_ptr,
            col_ind,
            val_re,
            val_im,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn row_ptr_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.row_ptr.clone(), self.nrows + 1) }
    }

    #[inline]
    pub(crate) fn col_ind_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.col_ind.clone(), self.nnz.max(1)) }
    }

    #[inline]
    pub(crate) fn val_re_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.val_re.clone(), self.nnz.max(1)) }
    }

    #[inline]
    pub(crate) fn val_im_arg(&self) -> ArrayArg<R> {
        unsafe { ArrayArg::from_raw_parts(self.val_im.clone(), self.nnz.max(1)) }
    }

    /// Download CSR index structure `(row_ptr, col_ind)` to host.
    pub fn pattern_to_host(&self, client: &ComputeClient<R>) -> Result<(Vec<i32>, Vec<i32>)> {
        let rp_bytes = client
            .read_one(self.row_ptr.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let row_ptr = i32::from_bytes(&rp_bytes)[..self.nrows + 1].to_vec();
        let col_ind = if self.nnz == 0 {
            Vec::new()
        } else {
            let ci_bytes = client
                .read_one(self.col_ind.clone())
                .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
            i32::from_bytes(&ci_bytes)[..self.nnz].to_vec()
        };
        Ok((row_ptr, col_ind))
    }

    /// Download `(row_ptr, col_ind, val_re, val_im)` to host.
    #[allow(clippy::type_complexity)]
    pub fn to_host_real_imag(
        &self,
        client: &ComputeClient<R>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<F>, Vec<F>)> {
        let (row_ptr, col_ind) = self.pattern_to_host(client)?;
        if self.nnz == 0 {
            return Ok((row_ptr, col_ind, Vec::new(), Vec::new()));
        }
        let re_bytes = client
            .read_one(self.val_re.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let im_bytes = client
            .read_one(self.val_im.clone())
            .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
        let val_re = F::from_bytes(&re_bytes)[..self.nnz].to_vec();
        let val_im = F::from_bytes(&im_bytes)[..self.nnz].to_vec();
        Ok((row_ptr, col_ind, val_re, val_im))
    }

    /// Download `(row_ptr, col_ind, values)` to host.
    #[allow(clippy::type_complexity)]
    pub fn to_host(
        &self,
        client: &ComputeClient<R>,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<Complex<F>>)> {
        let (rp, ci, re, im) = self.to_host_real_imag(client)?;
        let vals = re
            .into_iter()
            .zip(im)
            .map(|(r, i)| Complex::new(r, i))
            .collect();
        Ok((rp, ci, vals))
    }

    /// Convert to a dense column-major [`ComplexDenseMatrix`] (for testing / small matrices).
    pub fn to_dense(&self, client: &ComputeClient<R>) -> Result<ComplexDenseMatrix<R, F>> {
        let (rp, ci, vals) = self.to_host(client)?;
        let mut dense = vec![Complex::zero(); self.nrows * self.ncols];
        for r in 0..self.nrows {
            for k in rp[r] as usize..rp[r + 1] as usize {
                let c = ci[k] as usize;
                dense[r + c * self.nrows] += vals[k];
            }
        }
        ComplexDenseMatrix::from_col_major(client, self.nrows, self.ncols, &dense)
    }

    /// Update the numeric values of an existing [`ComplexCsrMatrix`] in-place without changing its
    /// sparsity pattern (`values.len() == self.nnz()`).
    pub fn update_values(
        &mut self,
        client: &ComputeClient<R>,
        values: &[Complex<F>],
    ) -> Result<()> {
        if values.len() != self.nnz {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexCsrMatrix::update_values",
                expected: self.nnz,
                actual: values.len(),
            });
        }
        if self.nnz == 0 {
            return Ok(());
        }
        let mut re = Vec::with_capacity(self.nnz);
        let mut im = Vec::with_capacity(self.nnz);
        for &z in values {
            re.push(z.re);
            im.push(z.im);
        }
        self.val_re = client.create_from_slice(F::as_bytes(&re));
        self.val_im = client.create_from_slice(F::as_bytes(&im));
        Ok(())
    }

    /// Build a transposed (optionally conjugated) [`ComplexCsrMatrix`] on host and upload to device.
    pub fn transpose(&self, client: &ComputeClient<R>, conj: bool) -> Result<Self> {
        let (rp, ci, re, im) = self.to_host_real_imag(client)?;
        let m = self.nrows;
        let n = self.ncols;
        let mut counts = vec![0usize; n + 1];
        for &c in &ci {
            counts[c as usize + 1] += 1;
        }
        for c in 0..n {
            counts[c + 1] += counts[c];
        }
        let mut out_rp = vec![0i32; n + 1];
        for c in 0..=n {
            out_rp[c] = counts[c] as i32;
        }
        let mut out_ci = vec![0i32; self.nnz];
        let mut out_re = vec![F::zero(); self.nnz];
        let mut out_im = vec![F::zero(); self.nnz];
        let mut cursor = counts;
        for r in 0..m {
            for k in rp[r] as usize..rp[r + 1] as usize {
                let c = ci[k] as usize;
                let pos = cursor[c];
                cursor[c] += 1;
                out_ci[pos] = r as i32;
                out_re[pos] = re[k];
                out_im[pos] = if conj { -im[k] } else { im[k] };
            }
        }
        Self::from_csr_real_imag(client, n, m, &out_rp, &out_ci, &out_re, &out_im)
    }
}

impl<R: Runtime> CsrTriangularAnalysis<R> {
    /// Analyze a device-resident square [`ComplexCsrMatrix`] for a lower or upper triangular solve.
    pub fn analyze_complex_csr<F: Float + CubeElement + num_traits::Float>(
        client: &ComputeClient<R>,
        a: &ComplexCsrMatrix<R, F>,
        uplo: Uplo,
    ) -> Result<Self> {
        if a.nrows() != a.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "CsrTriangularAnalysis::analyze_complex_csr (matrix must be square)",
                expected: a.nrows(),
                actual: a.ncols(),
            });
        }
        let (row_ptr, col_ind) = a.pattern_to_host(client)?;
        let mut analysis = Self::analyze(client, a.nrows(), &row_ptr, &col_ind, uplo)?;
        analysis.expected_pattern_id = Some(a.pattern_id());
        Ok(analysis)
    }
}

// ============================================================================
// Object-safe Complex Linear Operator & Preconditioner Traits
// ============================================================================

/// Square complex linear operator `y <- A * x` usable by complex iterative solvers.
pub trait ComplexLinearOperator<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    /// Dimension `n` of the square `n x n` operator.
    fn nrows(&self) -> usize;

    /// Apply the operator: overwrite `y` with `A * x`.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &ComplexDeviceVec<R, F>,
        y: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()>;

    /// Apply the operator to a block of column vectors: overwrite `y` with `A * x`.
    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &ComplexDenseMatrix<R, F>,
        y: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        let n = self.nrows();
        if x.nrows() != n {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexLinearOperator::apply_mat (x.nrows)",
                expected: n,
                actual: x.nrows(),
            });
        }
        if y.nrows() != n || y.ncols() != x.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexLinearOperator::apply_mat (y shape)",
                expected: n * x.ncols(),
                actual: y.nrows() * y.ncols(),
            });
        }
        if n == 0 || x.ncols() == 0 {
            return Ok(());
        }
        let mut x_col = ComplexDeviceVec::uninit(client, n);
        let mut y_col = ComplexDeviceVec::uninit(client, n);
        for j in 0..x.ncols() {
            x.copy_col_to_vec(client, j, &mut x_col)?;
            self.apply(client, &x_col, &mut y_col)?;
            y.copy_vec_to_col(client, j, &y_col)?;
        }
        Ok(())
    }
}

/// Complex preconditioner `z <- M^{-1} * r` usable by complex iterative solvers.
pub trait ComplexPreconditioner<R: Runtime, F: Float + CubeElement + num_traits::Float> {
    /// Apply the preconditioner: overwrite `z` with `M^{-1} * r`.
    fn apply(
        &self,
        client: &ComputeClient<R>,
        r: &ComplexDeviceVec<R, F>,
        z: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()>;

    /// Apply the preconditioner to a block of column vectors.
    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        r: &ComplexDenseMatrix<R, F>,
        z: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        if z.nrows() != r.nrows() || z.ncols() != r.ncols() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexPreconditioner::apply_mat (z shape)",
                expected: r.nrows() * r.ncols(),
                actual: z.nrows() * z.ncols(),
            });
        }
        if r.nrows() == 0 || r.ncols() == 0 {
            return Ok(());
        }
        let mut r_col = ComplexDeviceVec::uninit(client, r.nrows());
        let mut z_col = ComplexDeviceVec::uninit(client, r.nrows());
        for j in 0..r.ncols() {
            r.copy_col_to_vec(client, j, &mut r_col)?;
            self.apply(client, &r_col, &mut z_col)?;
            z.copy_vec_to_col(client, j, &z_col)?;
        }
        Ok(())
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexLinearOperator<R, F>
    for ComplexCsrMatrix<R, F>
{
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &ComplexDeviceVec<R, F>,
        y: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        zcsr_spmv(client, Complex::one(), self, x, Complex::zero(), y)
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &ComplexDenseMatrix<R, F>,
        y: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        zcsr_spmm(client, Complex::one(), self, x, Complex::zero(), y)
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexLinearOperator<R, F>
    for ComplexDenseMatrix<R, F>
{
    fn nrows(&self) -> usize {
        self.nrows()
    }

    fn apply(
        &self,
        client: &ComputeClient<R>,
        x: &ComplexDeviceVec<R, F>,
        y: &mut ComplexDeviceVec<R, F>,
    ) -> Result<()> {
        zgemv(
            client,
            ComplexOp::NoTrans,
            Complex::one(),
            self,
            x,
            Complex::zero(),
            y,
        )
    }

    fn apply_mat(
        &self,
        client: &ComputeClient<R>,
        x: &ComplexDenseMatrix<R, F>,
        y: &mut ComplexDenseMatrix<R, F>,
    ) -> Result<()> {
        zgemm(
            client,
            ComplexOp::NoTrans,
            ComplexOp::NoTrans,
            Complex::one(),
            self,
            x,
            Complex::zero(),
            y,
        )
    }
}

// ============================================================================
// Complex BLAS-1 GPU Kernels & Functions
// ============================================================================

#[cube(launch_unchecked)]
fn zscal_kernel<F: Float + CubeElement>(
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    n_u32: u32,
    #[comptime] zero_overwrite: bool,
) {
    let idx = ABSOLUTE_POS;
    if idx < n_u32 as usize {
        if comptime!(zero_overwrite) {
            x_re[idx] = F::new(0.0);
            x_im[idx] = F::new(0.0);
        } else {
            let xr = x_re[idx];
            let xi = x_im[idx];
            x_re[idx] = alpha_re * xr - alpha_im * xi;
            x_im[idx] = alpha_re * xi + alpha_im * xr;
        }
    }
}

#[cube(launch_unchecked)]
fn zconj_kernel<F: Float>(x_im: &mut Array<F>, n_u32: u32) {
    let idx = ABSOLUTE_POS;
    if idx < n_u32 as usize {
        x_im[idx] = -x_im[idx];
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zaxpy_kernel<F: Float + CubeElement>(
    x_re: &Array<F>,
    x_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    n_u32: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < n_u32 as usize {
        let xr = x_re[idx];
        let xi = x_im[idx];
        y_re[idx] = y_re[idx] + alpha_re * xr - alpha_im * xi;
        y_im[idx] = y_im[idx] + alpha_re * xi + alpha_im * xr;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zaxpby_kernel<F: Float + CubeElement>(
    x_re: &Array<F>,
    x_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    beta_re: F,
    beta_im: F,
    n_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let idx = ABSOLUTE_POS;
    if idx < n_u32 as usize {
        let xr = x_re[idx];
        let xi = x_im[idx];
        let ax_r = alpha_re * xr - alpha_im * xi;
        let ax_i = alpha_re * xi + alpha_im * xr;
        if comptime!(beta_is_zero) {
            y_re[idx] = ax_r;
            y_im[idx] = ax_i;
        } else {
            let yr = y_re[idx];
            let yi = y_im[idx];
            y_re[idx] = ax_r + beta_re * yr - beta_im * yi;
            y_im[idx] = ax_i + beta_re * yi + beta_im * yr;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zdot_stage1_kernel<F: Float>(
    x_re: &Array<F>,
    x_im: &Array<F>,
    y_re: &Array<F>,
    y_im: &Array<F>,
    out_re: &mut Array<F>,
    out_im: &mut Array<F>,
    n_u32: u32,
    #[comptime] conj_x: bool,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    let mut acc_re = F::new(0.0);
    let mut acc_im = F::new(0.0);
    while i < n {
        let xr = x_re[i];
        let xi = x_im[i];
        let yr = y_re[i];
        let yi = y_im[i];
        if comptime!(conj_x) {
            // conj(x) * y = (xr*yr + xi*yi) + i*(xr*yi - xi*yr)
            acc_re += xr * yr + xi * yi;
            acc_im += xr * yi - xi * yr;
        } else {
            // x * y = (xr*yr - xi*yi) + i*(xr*yi + xi*yr)
            acc_re += xr * yr - xi * yi;
            acc_im += xr * yi + xi * yr;
        }
        i += stride;
    }

    let sum_re = block_reduce_sum::<F>(acc_re, block_size, use_plane, num_warps);
    let sum_im = block_reduce_sum::<F>(acc_im, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        let bid = CUBE_POS_X as usize;
        out_re[bid] = sum_re;
        out_im[bid] = sum_im;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn znrm2_stage1_kernel<F: Float>(
    x_re: &Array<F>,
    x_im: &Array<F>,
    out: &mut Array<F>,
    n_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    let mut acc = F::new(0.0);
    while i < n {
        let xr = x_re[i];
        let xi = x_im[i];
        acc += xr * xr + xi * xi;
        i += stride;
    }

    let sum = block_reduce_sum::<F>(acc, block_size, use_plane, num_warps);
    if UNIT_POS_X == 0 {
        out[CUBE_POS_X as usize] = sum;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zscale_submatrix_kernel<F: Float + CubeElement>(
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    offset_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_u32: u32,
    #[comptime] zero_overwrite: bool,
) {
    let tid = ABSOLUTE_POS;
    let nrows = nrows_u32 as usize;
    let total = nrows * ncols_u32 as usize;
    if tid < total {
        let r = tid % nrows;
        let c = tid / nrows;
        let idx = offset_u32 as usize + r + c * ld_u32 as usize;
        if comptime!(zero_overwrite) {
            a_re[idx] = F::new(0.0);
            a_im[idx] = F::new(0.0);
        } else {
            let ar = a_re[idx];
            let ai = a_im[idx];
            a_re[idx] = alpha_re * ar - alpha_im * ai;
            a_im[idx] = alpha_re * ai + alpha_im * ar;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcopy_scale_submatrix_kernel<F: Float + CubeElement>(
    src_re: &Array<F>,
    src_im: &Array<F>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    src_offset_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
    src_ld_u32: u32,
) {
    let tid = ABSOLUTE_POS;
    let nrows = nrows_u32 as usize;
    let total = nrows * ncols_u32 as usize;
    if tid < total {
        let r = tid % nrows;
        let c = tid / nrows;
        let sidx = src_offset_u32 as usize + r + c * src_ld_u32 as usize;
        let didx = r + c * nrows;
        let sr = src_re[sidx];
        let si = src_im[sidx];
        dst_re[didx] = alpha_re * sr - alpha_im * si;
        dst_im[didx] = alpha_re * si + alpha_im * sr;
    }
}

#[cube(launch_unchecked)]
fn zero_diag_submatrix_kernel<F: Float>(
    a: &mut Array<F>,
    offset_u32: u32,
    n_u32: u32,
    ld_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let idx = offset_u32 as usize + i + i * ld_u32 as usize;
        a[idx] = F::new(0.0);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zscale_tri_submatrix_kernel<F: Float + CubeElement>(
    a_re: &mut Array<F>,
    a_im: &mut Array<F>,
    beta_re: F,
    beta_im: F,
    offset_u32: u32,
    n_u32: u32,
    ld_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] zero_overwrite: bool,
) {
    let tid = ABSOLUTE_POS;
    let n = n_u32 as usize;
    let total = n * n;
    if tid < total {
        let r = tid % n;
        let c = tid / n;
        let active = if comptime!(is_lower) { r >= c } else { r <= c };
        if active {
            let idx = offset_u32 as usize + r + c * ld_u32 as usize;
            if comptime!(zero_overwrite) {
                a_re[idx] = F::new(0.0);
                a_im[idx] = F::new(0.0);
            } else {
                let ar = a_re[idx];
                let ai = a_im[idx];
                a_re[idx] = beta_re * ar - beta_im * ai;
                a_im[idx] = beta_re * ai + beta_im * ar;
            }
        }
    }
}

/// Scale a complex vector in-place: `x <- alpha * x` (NaN-safe when `alpha == 0`).
pub fn zscal<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: Complex<F>,
    x: &mut ComplexDeviceVec<R, F>,
) {
    let n = x.len();
    if n == 0 || (alpha.re == F::one() && alpha.im == F::zero()) {
        return;
    }
    let zero_overwrite = alpha.re == F::zero() && alpha.im == F::zero();
    let (cube_count, cube_dim) = launch_config_1d(n);
    unsafe {
        zscal_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            x.re.as_arg(),
            x.im.as_arg(),
            alpha.re,
            alpha.im,
            n as u32,
            zero_overwrite,
        );
    }
}

/// Scale a complex vector by a real scalar in-place: `x <- alpha * x` (`zdscal`/`csscal`).
pub fn zdscal<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: F,
    x: &mut ComplexDeviceVec<R, F>,
) {
    zscal(client, Complex::from_real(alpha), x);
}

/// Conjugate a complex vector in-place: `x <- conj(x)`.
pub fn zconj<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &mut ComplexDeviceVec<R, F>,
) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let (cube_count, cube_dim) = launch_config_1d(n);
    unsafe {
        zconj_kernel::launch_unchecked::<F, R>(client, cube_count, cube_dim, x.im.as_arg(), n as u32);
    }
}

/// Complex AXPY: `y <- alpha * x + y`.
pub fn zaxpy<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: Complex<F>,
    x: &ComplexDeviceVec<R, F>,
    y: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    if x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zaxpy",
            expected: x.len(),
            actual: y.len(),
        });
    }
    let n = x.len();
    if n == 0 || (alpha.re == F::zero() && alpha.im == F::zero()) {
        return Ok(());
    }
    let (cube_count, cube_dim) = launch_config_1d(n);
    unsafe {
        zaxpy_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            x.re.as_arg(),
            x.im.as_arg(),
            y.re.as_arg(),
            y.im.as_arg(),
            alpha.re,
            alpha.im,
            n as u32,
        );
    }
    Ok(())
}

/// Complex AXPBY: `y <- alpha * x + beta * y` (NaN-safe when `beta == 0`).
pub fn zaxpby<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: Complex<F>,
    x: &ComplexDeviceVec<R, F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    if x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zaxpby",
            expected: x.len(),
            actual: y.len(),
        });
    }
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let beta_is_zero = beta.re == F::zero() && beta.im == F::zero();
    let (cube_count, cube_dim) = launch_config_1d(n);
    unsafe {
        zaxpby_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            x.re.as_arg(),
            x.im.as_arg(),
            y.re.as_arg(),
            y.im.as_arg(),
            alpha.re,
            alpha.im,
            beta.re,
            beta.im,
            n as u32,
            beta_is_zero,
        );
    }
    Ok(())
}

/// Reusable GPU scratch workspace for complex dot products (`zdotc`, `zdotu`) and norms (`znrm2`).
///
/// Eliminates per-iteration device allocations and enables single-sync or zero-sync Krylov loops.
pub struct ComplexDotScratch<R: Runtime, F: Float> {
    pub(crate) dot_scratch: DotScratch<R, F>,
    pub(crate) out_re: DeviceScalar<R, F>,
    pub(crate) out_im: DeviceScalar<R, F>,
    pub(crate) out_pair: Handle,
}

#[cube(launch_unchecked)]
fn zpack_scalar_pair_kernel<F: Float>(
    re_in: &Array<F>,
    im_in: &Array<F>,
    out_pair: &mut Array<F>,
) {
    if ABSOLUTE_POS == 0 {
        out_pair[0] = re_in[0];
        out_pair[1] = im_in[0];
    }
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexDotScratch<R, F> {
    /// Allocate reusable reduction scratch buffers for vectors up to length `max_n`.
    pub fn new(client: &ComputeClient<R>, max_n: usize) -> Self {
        let dot_scratch = DotScratch::new(client, max_n);
        let out_re = DeviceScalar::uninit(client);
        let out_im = DeviceScalar::uninit(client);
        let out_pair = client.empty(2 * core::mem::size_of::<F>());
        Self {
            dot_scratch,
            out_re,
            out_im,
            out_pair,
        }
    }
}

/// Zero-sync device-resident complex dot product into caller-provided `out_re` and `out_im` scalars.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zdot_into_with_scratch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
    y: &ComplexDeviceVec<R, F>,
    conj_x: bool,
    out_re: &mut DeviceScalar<R, F>,
    out_im: &mut DeviceScalar<R, F>,
    scratch: &mut DotScratch<R, F>,
) -> Result<()> {
    if x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zdot_into_with_scratch",
            expected: x.len(),
            actual: y.len(),
        });
    }
    let n = x.len();
    if n == 0 {
        out_re.set(client, F::zero());
        out_im.set(client, F::zero());
        return Ok(());
    }
    let blocks = reduce_blocks_vecs(n);
    let (use_plane, num_warps) = plane_reduce_params(client);
    if blocks == 1 {
        unsafe {
            zdot_stage1_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                x.re.as_arg(),
                x.im.as_arg(),
                y.re.as_arg(),
                y.im.as_arg(),
                out_re.as_array_arg(),
                out_im.as_array_arg(),
                n as u32,
                conj_x,
                WORKGROUP_SIZE as usize,
                use_plane,
                num_warps,
            );
        }
    } else {
        scratch.ensure_capacity(client, blocks as usize);
        unsafe {
            zdot_stage1_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                x.re.as_arg(),
                x.im.as_arg(),
                y.re.as_arg(),
                y.im.as_arg(),
                scratch.buf_a.as_arg(),
                scratch.rr_buf_a.as_arg(),
                n as u32,
                conj_x,
                WORKGROUP_SIZE as usize,
                use_plane,
                num_warps,
            );
        }
        finish_reduce_sum_dual(client, blocks as usize, out_re, out_im, scratch);
    }
    Ok(())
}

/// Zero-sync device-resident squared Euclidean norm `||x||_2^2` into `out_sq`.
pub(crate) fn znrm2_sq_into_with_scratch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
    out_sq: &mut DeviceScalar<R, F>,
    scratch: &mut DotScratch<R, F>,
) {
    let n = x.len();
    if n == 0 {
        out_sq.set(client, F::zero());
        return;
    }
    let blocks = reduce_blocks_vecs(n);
    let (use_plane, num_warps) = plane_reduce_params(client);
    if blocks == 1 {
        unsafe {
            znrm2_stage1_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                x.re.as_arg(),
                x.im.as_arg(),
                out_sq.as_array_arg(),
                n as u32,
                WORKGROUP_SIZE as usize,
                use_plane,
                num_warps,
            );
        }
    } else {
        scratch.ensure_capacity(client, blocks as usize);
        unsafe {
            znrm2_stage1_kernel::launch_unchecked::<F, R>(
                client,
                CubeCount::Static(blocks, 1, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                x.re.as_arg(),
                x.im.as_arg(),
                scratch.buf_a.as_arg(),
                n as u32,
                WORKGROUP_SIZE as usize,
                use_plane,
                num_warps,
            );
        }
        finish_reduce_sum(client, blocks as usize, out_sq, scratch);
    }
}

/// Single-sync, zero-allocation complex dot product using reusable [`ComplexDotScratch`].
pub(crate) fn zdot_with_scratch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
    y: &ComplexDeviceVec<R, F>,
    conj_x: bool,
    scratch: &mut ComplexDotScratch<R, F>,
) -> Result<Complex<F>> {
    zdot_into_with_scratch(
        client,
        x,
        y,
        conj_x,
        &mut scratch.out_re,
        &mut scratch.out_im,
        &mut scratch.dot_scratch,
    )?;
    unsafe {
        zpack_scalar_pair_kernel::launch_unchecked::<F, R>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            scratch.out_re.as_array_arg(),
            scratch.out_im.as_array_arg(),
            ArrayArg::from_raw_parts(scratch.out_pair.clone(), 2),
        );
    }
    let bytes = client
        .read_one(scratch.out_pair.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let slice = F::from_bytes(&bytes);
    Ok(Complex::new(slice[0], slice[1]))
}

/// Zero-allocation complex 2-norm using reusable [`ComplexDotScratch`].
pub(crate) fn znrm2_with_scratch<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
    scratch: &mut ComplexDotScratch<R, F>,
) -> Result<F> {
    if x.is_empty() {
        return Ok(F::zero());
    }
    znrm2_sq_into_with_scratch(client, x, &mut scratch.out_re, &mut scratch.dot_scratch);
    let sum_sq = scratch.out_re.to_host(client)?;
    Ok(if sum_sq > F::zero() {
        num_traits::Float::sqrt(sum_sq)
    } else {
        F::zero()
    })
}

fn zdot_impl<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
    y: &ComplexDeviceVec<R, F>,
    conj_x: bool,
    context: &'static str,
) -> Result<Complex<F>> {
    if x.len() != y.len() {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: x.len(),
            actual: y.len(),
        });
    }
    if x.is_empty() {
        return Ok(Complex::zero());
    }
    let mut scratch = ComplexDotScratch::<R, F>::new(client, x.len());
    zdot_with_scratch(client, x, y, conj_x, &mut scratch)
}

/// Hermitian conjugate dot product: $x^H y = \sum_i \overline{x_i} y_i$ (`zdotc`/`cdotc`).
pub fn zdotc<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
    y: &ComplexDeviceVec<R, F>,
) -> Result<Complex<F>> {
    zdot_impl(client, x, y, true, "zdotc")
}

/// Unconjugated complex dot product: $x^T y = \sum_i x_i y_i$ (`zdotu`/`cdotu`).
pub fn zdotu<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
    y: &ComplexDeviceVec<R, F>,
) -> Result<Complex<F>> {
    zdot_impl(client, x, y, false, "zdotu")
}

/// Euclidean 2-norm of a complex vector: $\|x\|_2 = \sqrt{\sum_i (|x_{r,i}|^2 + |x_{i,i}|^2)}$ (`dznrm2`/`scnrm2`).
pub fn znrm2<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
) -> Result<F> {
    if x.is_empty() {
        return Ok(F::zero());
    }
    let mut scratch = ComplexDotScratch::<R, F>::new(client, x.len());
    znrm2_with_scratch(client, x, &mut scratch)
}

/// 0-based index of the element maximizing $|\operatorname{Re}(x_i)| + |\operatorname{Im}(x_i)|$
/// (matching BLAS `izamax`/`icamax`).
pub fn ziamax<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    x: &ComplexDeviceVec<R, F>,
) -> Result<usize> {
    if x.is_empty() {
        return Err(LibreSparseError::EmptyInput("ziamax"));
    }
    let (re, im) = x.to_real_imag(client)?;
    let mut best_idx = 0usize;
    let mut best_val = F::neg_infinity();
    for i in 0..re.len() {
        let mag = num_traits::Float::abs(re[i]) + num_traits::Float::abs(im[i]);
        if mag > best_val {
            best_val = mag;
            best_idx = i;
        }
    }
    Ok(best_idx)
}

// ============================================================================
// Internal submatrix helpers & Complex BLAS-2 (`zgemv`, `ztrsv`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn zscale_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    offset: usize,
    nrows: usize,
    ncols: usize,
    ld: usize,
    alpha: Complex<F>,
) {
    let total = nrows * ncols;
    if total == 0 || (alpha.re == F::one() && alpha.im == F::zero()) {
        return;
    }
    if alpha.im == F::zero() {
        scale_submatrix(client, a_re, offset, nrows, ncols, ld, alpha.re);
        scale_submatrix(client, a_im, offset, nrows, ncols, ld, alpha.re);
        return;
    }
    let zero_overwrite = alpha.re == F::zero() && alpha.im == F::zero();
    let (cube_count, cube_dim) = launch_config_1d(total);
    unsafe {
        zscale_submatrix_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            a_re.as_arg(),
            a_im.as_arg(),
            alpha.re,
            alpha.im,
            offset as u32,
            nrows as u32,
            ncols as u32,
            ld as u32,
            zero_overwrite,
        );
    }
}

/// Fused single-launch complex `NoTrans` GEMV: `y <- alpha * A * x + beta * y`.
///
/// 2D workgroup `32×8 = 256` threads: `tx = 0..32` maps to 32 consecutive rows (100% coalesced
/// column-major reads of `A`), while `ty = 0..8` stripes across columns `k` and reduces in SMEM
/// (`2 KB` in `f32`, `4 KB` in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgemv_notrans_kernel<F: Float + CubeElement>(
    a_re: &Array<F>,
    a_im: &Array<F>,
    x_re: &Array<F>,
    x_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    beta_re: F,
    beta_im: F,
    m_u32: u32,
    n_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    x_off_u32: u32,
    y_off_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let x_off = x_off_u32 as usize;
    let y_off = y_off_u32 as usize;

    let tx = UNIT_POS_X as usize; // 0..32 row within tile
    let ty = UNIT_POS_Y as usize; // 0..8 k-strip
    let row = (CUBE_POS_X as usize) * 32usize + tx;

    let mut sum_r = F::new(0.0);
    let mut sum_i = F::new(0.0);
    if row < m {
        let mut k = ty;
        while k < n {
            let ar = a_re[a_off + row + k * lda];
            let ai = a_im[a_off + row + k * lda];
            let xr = x_re[x_off + k];
            let xi = x_im[x_off + k];
            sum_r += ar * xr - ai * xi;
            sum_i += ar * xi + ai * xr;
            k += 8usize;
        }
    }

    let mut s_re = SharedMemory::<F>::new(256usize);
    let mut s_im = SharedMemory::<F>::new(256usize);
    s_re[ty * 32usize + tx] = sum_r;
    s_im[ty * 32usize + tx] = sum_i;
    sync_cube();

    if ty == 0 && row < m {
        let mut tr = s_re[tx];
        let mut ti = s_im[tx];
        #[unroll]
        for s in 1..8usize {
            tr += s_re[s * 32usize + tx];
            ti += s_im[s * 32usize + tx];
        }
        let pr = alpha_re * tr - alpha_im * ti;
        let pi = alpha_re * ti + alpha_im * tr;
        if comptime!(beta_is_zero) {
            y_re[y_off + row] = pr;
            y_im[y_off + row] = pi;
        } else {
            let yr = y_re[y_off + row];
            let yi = y_im[y_off + row];
            y_re[y_off + row] = pr + beta_re * yr - beta_im * yi;
            y_im[y_off + row] = pi + beta_re * yi + beta_im * yr;
        }
    }
}

/// Fused single-launch complex `Trans` / `ConjTrans` GEMV: `y <- alpha * op(A) * x + beta * y`.
///
/// 2D workgroup `32×8 = 256` threads: `ty = 0..8` assigns 8 columns per CTA and `tx = 0..32`
/// reduces along each column with 100% coalesced reads of `A` and `x`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgemv_trans_kernel<F: Float + CubeElement>(
    a_re: &Array<F>,
    a_im: &Array<F>,
    x_re: &Array<F>,
    x_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    beta_re: F,
    beta_im: F,
    m_u32: u32,
    n_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    x_off_u32: u32,
    y_off_u32: u32,
    #[comptime] is_conj: bool,
    #[comptime] beta_is_zero: bool,
) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let x_off = x_off_u32 as usize;
    let y_off = y_off_u32 as usize;

    let tx = UNIT_POS_X as usize; // 0..32 row-strip along m
    let ty = UNIT_POS_Y as usize; // 0..8 output col within CTA
    let col = (CUBE_POS_X as usize) * 8usize + ty;

    let mut sum_r = F::new(0.0);
    let mut sum_i = F::new(0.0);
    if col < n {
        let col_base = a_off + col * lda;
        let mut i = tx;
        while i < m {
            let ar = a_re[col_base + i];
            let mut ai = a_im[col_base + i];
            if comptime!(is_conj) {
                ai = -ai;
            }
            let xr = x_re[x_off + i];
            let xi = x_im[x_off + i];
            sum_r += ar * xr - ai * xi;
            sum_i += ar * xi + ai * xr;
            i += 32usize;
        }
    }

    let mut s_re = SharedMemory::<F>::new(256usize);
    let mut s_im = SharedMemory::<F>::new(256usize);
    let s_base = ty * 32usize;
    s_re[s_base + tx] = sum_r;
    s_im[s_base + tx] = sum_i;
    sync_cube();

    let mut stride = 16usize;
    while stride > 0usize {
        if tx < stride {
            s_re[s_base + tx] = s_re[s_base + tx] + s_re[s_base + tx + stride];
            s_im[s_base + tx] = s_im[s_base + tx] + s_im[s_base + tx + stride];
        }
        sync_cube();
        stride >>= 1usize;
    }

    if tx == 0 && col < n {
        let tr = s_re[s_base];
        let ti = s_im[s_base];
        let pr = alpha_re * tr - alpha_im * ti;
        let pi = alpha_re * ti + alpha_im * tr;
        if comptime!(beta_is_zero) {
            y_re[y_off + col] = pr;
            y_im[y_off + col] = pi;
        } else {
            let yr = y_re[y_off + col];
            let yi = y_im[y_off + col];
            y_re[y_off + col] = pr + beta_re * yr - beta_im * yi;
            y_im[y_off + col] = pi + beta_re * yi + beta_im * yr;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn zgemv_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    m: usize,
    n: usize,
    alpha: Complex<F>,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    x_re: RawBuf<'_>,
    x_im: RawBuf<'_>,
    x_offset: usize,
    beta: Complex<F>,
    y_re: RawBuf<'_>,
    y_im: RawBuf<'_>,
    y_offset: usize,
) {
    let (out_len, in_len) = match op {
        ComplexOp::NoTrans => (m, n),
        ComplexOp::Trans | ComplexOp::ConjTrans => (n, m),
    };
    if out_len == 0 {
        return;
    }
    let zero = F::zero();
    if in_len == 0 || (alpha.re == zero && alpha.im == zero) {
        zscale_submatrix(client, y_re, y_im, y_offset, out_len, 1, out_len, beta);
        return;
    }

    let beta_is_zero = beta.re == zero && beta.im == zero;
    match op {
        ComplexOp::NoTrans => {
            let blocks = m.div_ceil(32) as u32;
            unsafe {
                zgemv_notrans_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    x_re.as_arg(),
                    x_im.as_arg(),
                    y_re.as_arg(),
                    y_im.as_arg(),
                    alpha.re,
                    alpha.im,
                    beta.re,
                    beta.im,
                    m as u32,
                    n as u32,
                    a_offset as u32,
                    lda as u32,
                    x_offset as u32,
                    y_offset as u32,
                    beta_is_zero,
                );
            }
        }
        ComplexOp::Trans | ComplexOp::ConjTrans => {
            let blocks = n.div_ceil(8) as u32;
            unsafe {
                zgemv_trans_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    x_re.as_arg(),
                    x_im.as_arg(),
                    y_re.as_arg(),
                    y_im.as_arg(),
                    alpha.re,
                    alpha.im,
                    beta.re,
                    beta.im,
                    m as u32,
                    n as u32,
                    a_offset as u32,
                    lda as u32,
                    x_offset as u32,
                    y_offset as u32,
                    op.is_conj(),
                    beta_is_zero,
                );
            }
        }
    }
}

/// Complex dense matrix-vector product: `y <- alpha * op(A) * x + beta * y` (`zgemv`/`cgemv`).
#[allow(clippy::too_many_arguments)]
pub fn zgemv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<R, F>,
    x: &ComplexDeviceVec<R, F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    let (in_len, out_len) = match op {
        ComplexOp::NoTrans => (a.ncols(), a.nrows()),
        ComplexOp::Trans | ComplexOp::ConjTrans => (a.nrows(), a.ncols()),
    };
    if x.len() != in_len {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgemv (x length)",
            expected: in_len,
            actual: x.len(),
        });
    }
    if y.len() != out_len {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgemv (y length)",
            expected: out_len,
            actual: y.len(),
        });
    }
    let (a_re, a_im) = a.raw_bufs();
    let (x_re, x_im) = x.raw_bufs();
    let (y_re, y_im) = y.raw_bufs();
    zgemv_submatrix(
        client,
        op,
        a.nrows(),
        a.ncols(),
        alpha,
        a_re,
        a_im,
        0,
        a.ld(),
        x_re,
        x_im,
        0,
        beta,
        y_re,
        y_im,
        0,
    );
    Ok(())
}

// ============================================================================
// Complex BLAS-3 (`zgemm`, `zherk`, `zsyrk`, `ztrsm`) + `ztrsv`
// ============================================================================

/// Compute `dst[r + c * nrows] = a_re[off + r + c * ld] + sign * a_im[off + r + c * ld]`
/// for 3M Gauss complex GEMM (`sign = +1` or `-1`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgemm3m_sum_submatrix_kernel<F: Float + CubeElement>(
    a_re: &Array<F>,
    a_im: &Array<F>,
    dst: &mut Array<F>,
    sign: F,
    off_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_u32: u32,
) {
    let nrows = nrows_u32 as usize;
    let ncols = ncols_u32 as usize;
    let total = nrows * ncols;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let r = idx % nrows;
        let c = idx / nrows;
        let src = off_u32 as usize + r + c * (ld_u32 as usize);
        dst[idx] = a_re[src] + sign * a_im[src];
    }
}

/// 3M Gauss epilogue when `beta == 0`:
/// `c_re` holds `P1`, `c_im` holds `P3`, `t2` holds `P2`.
/// Writes `c_re = P1 - s * P2`, `c_im = P3 - P1 - s * P2`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgemm3m_epilogue_beta0_kernel<F: Float + CubeElement>(
    c_re: &mut Array<F>,
    c_im: &mut Array<F>,
    t2: &Array<F>,
    s_sign: F,
    c_off_u32: u32,
    m_u32: u32,
    n_u32: u32,
    ldc_u32: u32,
) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let total = m * n;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let r = idx % m;
        let c = idx / m;
        let pos = c_off_u32 as usize + r + c * (ldc_u32 as usize);
        let p1 = c_re[pos];
        let p3 = c_im[pos];
        let sp2 = s_sign * t2[idx];
        c_re[pos] = p1 - sp2;
        c_im[pos] = p3 - p1 - sp2;
    }
}

/// 3M Gauss epilogue when `beta_r != 0`:
/// `t1` holds `P1`, `t2` holds `P2`, `c_im` already holds `P3 + beta_r * C_im_old`.
/// Writes `c_re = beta_r * c_re + P1 - s * P2`, `c_im = c_im - P1 - s * P2`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgemm3m_epilogue_beta_kernel<F: Float + CubeElement>(
    c_re: &mut Array<F>,
    c_im: &mut Array<F>,
    t1: &Array<F>,
    t2: &Array<F>,
    beta_r: F,
    s_sign: F,
    c_off_u32: u32,
    m_u32: u32,
    n_u32: u32,
    ldc_u32: u32,
) {
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let total = m * n;
    let idx = ABSOLUTE_POS;
    if idx < total {
        let r = idx % m;
        let c = idx / m;
        let pos = c_off_u32 as usize + r + c * (ldc_u32 as usize);
        let p1 = t1[idx];
        let sp2 = s_sign * t2[idx];
        c_re[pos] = beta_r * c_re[pos] + p1 - sp2;
        c_im[pos] = c_im[pos] - p1 - sp2;
    }
}

/// Complex submatrix GEMM:
/// $C \leftarrow \alpha \operatorname{op}_A(A) \operatorname{op}_B(B) + \beta C$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zgemm_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op_a: ComplexOp,
    op_b: ComplexOp,
    m: usize,
    n: usize,
    k: usize,
    alpha: Complex<F>,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b_re: RawBuf<'_>,
    b_im: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
    beta: Complex<F>,
    c_re: RawBuf<'_>,
    c_im: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let zero = F::zero();
    let one = F::one();
    if k == 0 || (alpha.re == zero && alpha.im == zero) {
        zscale_submatrix(client, c_re, c_im, c_offset, m, n, ldc, beta);
        return;
    }

    let ta = op_a.transpose();
    let tb = op_b.transpose();
    let sa = if op_a.is_conj() { -one } else { one };
    let sb = if op_b.is_conj() { -one } else { one };

    // Pre-scale C if beta has an imaginary component; then beta_r = 1.0.
    let beta_r = if beta.im == zero {
        beta.re
    } else {
        zscale_submatrix(client, c_re, c_im, c_offset, m, n, ldc, beta);
        one
    };

    if alpha.im == zero {
        let ar = alpha.re;
        let use_3m = if core::mem::size_of::<F>() == 8 {
            m >= 64
                && n >= 64
                && k >= 64
                && (m as u64) * (n as u64) * (k as u64) >= 24_000_000u64
        } else {
            m >= 256 && n >= 256 && k >= 256
        };
        if use_3m {
            // 3M Gauss complex multiplication: 3 real GEMMs instead of 4 (25% FLOP reduction).
            // T_A = A_r + sa * A_i, T_B = B_r + sb * B_i, s = sa * sb
            // P1 = ar * A_r B_r, P2 = ar * A_i B_i, P3 = ar * T_A T_B
            // Re(ar * op(A) op(B)) = P1 - s * P2
            // Im(ar * op(A) op(B)) = P3 - P1 - s * P2
            let (a_rows, a_cols) = match ta {
                Transpose::NoTrans => (m, k),
                Transpose::Trans => (k, m),
            };
            let (b_rows, b_cols) = match tb {
                Transpose::NoTrans => (k, n),
                Transpose::Trans => (n, k),
            };
            let ta_mat = DenseMatrix::<R, F>::uninit(client, a_rows, a_cols);
            let tb_mat = DenseMatrix::<R, F>::uninit(client, b_rows, b_cols);
            let (cc_a, cd_a) = launch_config_1d(a_rows * a_cols);
            unsafe {
                zgemm3m_sum_submatrix_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_a,
                    cd_a,
                    a_re.as_arg(),
                    a_im.as_arg(),
                    ta_mat.raw_buf().as_arg(),
                    sa,
                    a_offset as u32,
                    a_rows as u32,
                    a_cols as u32,
                    lda as u32,
                );
            }
            let (cc_b, cd_b) = launch_config_1d(b_rows * b_cols);
            unsafe {
                zgemm3m_sum_submatrix_kernel::launch_unchecked::<F, R>(
                    client,
                    cc_b,
                    cd_b,
                    b_re.as_arg(),
                    b_im.as_arg(),
                    tb_mat.raw_buf().as_arg(),
                    sb,
                    b_offset as u32,
                    b_rows as u32,
                    b_cols as u32,
                    ldb as u32,
                );
            }
            let s_sign = sa * sb;
            if beta_r == zero {
                let t2 = DenseMatrix::<R, F>::uninit(client, m, n);
                gemm_submatrix(
                    client, ta, tb, m, n, k, ar, a_re, a_offset, lda, b_re, b_offset, ldb, zero,
                    c_re, c_offset, ldc,
                );
                gemm_submatrix(
                    client,
                    ta,
                    tb,
                    m,
                    n,
                    k,
                    ar,
                    ta_mat.raw_buf(),
                    0,
                    a_rows,
                    tb_mat.raw_buf(),
                    0,
                    b_rows,
                    zero,
                    c_im,
                    c_offset,
                    ldc,
                );
                gemm_submatrix(
                    client,
                    ta,
                    tb,
                    m,
                    n,
                    k,
                    ar,
                    a_im,
                    a_offset,
                    lda,
                    b_im,
                    b_offset,
                    ldb,
                    zero,
                    t2.raw_buf(),
                    0,
                    m,
                );
                let (cc_c, cd_c) = launch_config_1d(m * n);
                unsafe {
                    zgemm3m_epilogue_beta0_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_c,
                        cd_c,
                        c_re.as_arg(),
                        c_im.as_arg(),
                        t2.raw_buf().as_arg(),
                        s_sign,
                        c_offset as u32,
                        m as u32,
                        n as u32,
                        ldc as u32,
                    );
                }
            } else {
                let t1 = DenseMatrix::<R, F>::uninit(client, m, n);
                let t2 = DenseMatrix::<R, F>::uninit(client, m, n);
                gemm_submatrix(
                    client,
                    ta,
                    tb,
                    m,
                    n,
                    k,
                    ar,
                    a_re,
                    a_offset,
                    lda,
                    b_re,
                    b_offset,
                    ldb,
                    zero,
                    t1.raw_buf(),
                    0,
                    m,
                );
                gemm_submatrix(
                    client,
                    ta,
                    tb,
                    m,
                    n,
                    k,
                    ar,
                    a_im,
                    a_offset,
                    lda,
                    b_im,
                    b_offset,
                    ldb,
                    zero,
                    t2.raw_buf(),
                    0,
                    m,
                );
                gemm_submatrix(
                    client,
                    ta,
                    tb,
                    m,
                    n,
                    k,
                    ar,
                    ta_mat.raw_buf(),
                    0,
                    a_rows,
                    tb_mat.raw_buf(),
                    0,
                    b_rows,
                    beta_r,
                    c_im,
                    c_offset,
                    ldc,
                );
                let (cc_c, cd_c) = launch_config_1d(m * n);
                unsafe {
                    zgemm3m_epilogue_beta_kernel::launch_unchecked::<F, R>(
                        client,
                        cc_c,
                        cd_c,
                        c_re.as_arg(),
                        c_im.as_arg(),
                        t1.raw_buf().as_arg(),
                        t2.raw_buf().as_arg(),
                        beta_r,
                        s_sign,
                        c_offset as u32,
                        m as u32,
                        n as u32,
                        ldc as u32,
                    );
                }
            }
            return;
        }

        // Zero-workspace 4M fast path for small/medium GEMMs:
        // Re(op(A) op(B)) = A_r B_r - (sa*sb) A_i B_i
        // Im(op(A) op(B)) = sb A_r B_i + sa A_i B_r
        gemm_submatrix(
            client, ta, tb, m, n, k, ar, a_re, a_offset, lda, b_re, b_offset, ldb, beta_r, c_re,
            c_offset, ldc,
        );
        gemm_submatrix(
            client,
            ta,
            tb,
            m,
            n,
            k,
            -ar * sa * sb,
            a_im,
            a_offset,
            lda,
            b_im,
            b_offset,
            ldb,
            one,
            c_re,
            c_offset,
            ldc,
        );
        gemm_submatrix(
            client,
            ta,
            tb,
            m,
            n,
            k,
            ar * sb,
            a_re,
            a_offset,
            lda,
            b_im,
            b_offset,
            ldb,
            beta_r,
            c_im,
            c_offset,
            ldc,
        );
        gemm_submatrix(
            client,
            ta,
            tb,
            m,
            n,
            k,
            ar * sa,
            a_im,
            a_offset,
            lda,
            b_re,
            b_offset,
            ldb,
            one,
            c_im,
            c_offset,
            ldc,
        );
        return;
    }

    // General complex alpha: scale the smaller of A or B into a compact scratch matrix (O(mk) or
    // O(kn)), then dispatch via zgemm_submatrix!
    let (a_rows, a_cols) = match ta {
        Transpose::NoTrans => (m, k),
        Transpose::Trans => (k, m),
    };
    let (b_rows, b_cols) = match tb {
        Transpose::NoTrans => (k, n),
        Transpose::Trans => (n, k),
    };
    if a_rows * a_cols <= b_rows * b_cols {
        // Scale A by alpha (or conj(alpha) if op_a is ConjTrans so op_a(A_scaled) = alpha * op_a(A)).
        let eff_alpha = if op_a.is_conj() { alpha.conj() } else { alpha };
        let sa_re = DenseMatrix::<R, F>::uninit(client, a_rows, a_cols);
        let sa_im = DenseMatrix::<R, F>::uninit(client, a_rows, a_cols);
        let (cc, cd) = launch_config_1d(a_rows * a_cols);
        unsafe {
            zcopy_scale_submatrix_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a_re.as_arg(),
                a_im.as_arg(),
                sa_re.raw_buf().as_arg(),
                sa_im.raw_buf().as_arg(),
                eff_alpha.re,
                eff_alpha.im,
                a_offset as u32,
                a_rows as u32,
                a_cols as u32,
                lda as u32,
            );
        }
        zgemm_submatrix(
            client,
            op_a,
            op_b,
            m,
            n,
            k,
            Complex::one(),
            sa_re.raw_buf(),
            sa_im.raw_buf(),
            0,
            a_rows,
            b_re,
            b_im,
            b_offset,
            ldb,
            Complex::from_real(beta_r),
            c_re,
            c_im,
            c_offset,
            ldc,
        );
    } else {
        let eff_alpha = if op_b.is_conj() { alpha.conj() } else { alpha };
        let sb_re = DenseMatrix::<R, F>::uninit(client, b_rows, b_cols);
        let sb_im = DenseMatrix::<R, F>::uninit(client, b_rows, b_cols);
        let (cc, cd) = launch_config_1d(b_rows * b_cols);
        unsafe {
            zcopy_scale_submatrix_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                b_re.as_arg(),
                b_im.as_arg(),
                sb_re.raw_buf().as_arg(),
                sb_im.raw_buf().as_arg(),
                eff_alpha.re,
                eff_alpha.im,
                b_offset as u32,
                b_rows as u32,
                b_cols as u32,
                ldb as u32,
            );
        }
        zgemm_submatrix(
            client,
            op_a,
            op_b,
            m,
            n,
            k,
            Complex::one(),
            a_re,
            a_im,
            a_offset,
            lda,
            sb_re.raw_buf(),
            sb_im.raw_buf(),
            0,
            b_rows,
            Complex::from_real(beta_r),
            c_re,
            c_im,
            c_offset,
            ldc,
        );
    }
}

/// Complex general matrix-matrix multiplication:
/// $C \leftarrow \alpha \operatorname{op}_A(A) \operatorname{op}_B(B) + \beta C$ (`zgemm`/`cgemm`).
#[allow(clippy::too_many_arguments)]
pub fn zgemm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op_a: ComplexOp,
    op_b: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<R, F>,
    b: &ComplexDenseMatrix<R, F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    let (m, ka) = match op_a {
        ComplexOp::NoTrans => (a.nrows(), a.ncols()),
        ComplexOp::Trans | ComplexOp::ConjTrans => (a.ncols(), a.nrows()),
    };
    let (kb, n) = match op_b {
        ComplexOp::NoTrans => (b.nrows(), b.ncols()),
        ComplexOp::Trans | ComplexOp::ConjTrans => (b.ncols(), b.nrows()),
    };
    if ka != kb {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgemm (inner k)",
            expected: ka,
            actual: kb,
        });
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zgemm (C shape)",
            expected: m * n,
            actual: c.nrows() * c.ncols(),
        });
    }
    let (a_re, a_im) = a.raw_bufs();
    let (b_re, b_im) = b.raw_bufs();
    let (c_re, c_im) = c.raw_bufs();
    zgemm_submatrix(
        client,
        op_a,
        op_b,
        m,
        n,
        ka,
        alpha,
        a_re,
        a_im,
        0,
        a.ld(),
        b_re,
        b_im,
        0,
        b.ld(),
        beta,
        c_re,
        c_im,
        0,
        c.ld(),
    );
    Ok(())
}

/// Internal submatrix Hermitian rank-$k$ update (`zherk`):
/// - `NoTrans`: $C \leftarrow \alpha A A^H + \beta C$
/// - `ConjTrans`: $C \leftarrow \alpha A^H A + \beta C$
///
/// Updates ONLY the triangle selected by `uplo`, zeroing the imaginary part of the diagonal of $C$.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zherk_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    op: ComplexOp,
    n: usize,
    k: usize,
    alpha: F,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    beta: F,
    c_re: RawBuf<'_>,
    c_im: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    if n == 0 {
        return;
    }
    let zero = F::zero();
    let one = F::one();
    let is_lower = uplo == Uplo::Lower;
    if k == 0 || alpha == zero {
        let zero_ov = beta == zero;
        if zero_ov || beta != one {
            let (cc, cd) = launch_config_1d(n * n);
            unsafe {
                zscale_tri_submatrix_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    c_re.as_arg(),
                    c_im.as_arg(),
                    beta,
                    zero,
                    c_offset as u32,
                    n as u32,
                    ldc as u32,
                    is_lower,
                    zero_ov,
                );
            }
        }
        let (cc_d, cd_d) = launch_config_1d(n);
        unsafe {
            zero_diag_submatrix_kernel::launch_unchecked::<F, R>(
                client,
                cc_d,
                cd_d,
                c_im.as_arg(),
                c_offset as u32,
                n as u32,
                ldc as u32,
            );
        }
        return;
    }

    let trans = op.transpose();
    // Real part: alpha * (op(A_r) op(A_r)^T + op(A_i) op(A_i)^T) + beta * C_r
    syrk_submatrix(
        client, uplo, trans, n, k, alpha, a_re, a_offset, lda, beta, c_re, c_offset, ldc,
    );
    syrk_submatrix(
        client, uplo, trans, n, k, alpha, a_im, a_offset, lda, one, c_re, c_offset, ldc,
    );

    // Imag part:
    // NoTrans:   A A^H = (A_r + i A_i)(A_r^T - i A_i^T) -> Im = A_i A_r^T - A_r A_i^T
    // ConjTrans: A^H A = (A_r^T - i A_i^T)(A_r + i A_i) -> Im = A_r^T A_i - A_i^T A_r
    let (im_first_a, im_first_b, im_second_a, im_second_b) = match op {
        ComplexOp::NoTrans => (a_im, a_re, a_re, a_im),
        ComplexOp::ConjTrans | ComplexOp::Trans => (a_re, a_im, a_im, a_re),
    };
    gemm_tri_submatrix(
        client, uplo, trans, n, k, alpha, im_first_a, a_offset, lda, im_first_b, a_offset, lda,
        beta, c_im, c_offset, ldc,
    );
    gemm_tri_submatrix(
        client,
        uplo,
        trans,
        n,
        k,
        -alpha,
        im_second_a,
        a_offset,
        lda,
        im_second_b,
        a_offset,
        lda,
        one,
        c_im,
        c_offset,
        ldc,
    );

    // Enforce strictly real Hermitian diagonal.
    let (cc_d, cd_d) = launch_config_1d(n);
    unsafe {
        zero_diag_submatrix_kernel::launch_unchecked::<F, R>(
            client,
            cc_d,
            cd_d,
            c_im.as_arg(),
            c_offset as u32,
            n as u32,
            ldc as u32,
        );
    }
}

/// Hermitian rank-$k$ update (`zherk`/`cherk`):
/// - `ComplexOp::NoTrans`: $C \leftarrow \alpha A A^H + \beta C$
/// - `ComplexOp::ConjTrans`: $C \leftarrow \alpha A^H A + \beta C$
///
/// Both `alpha` and `beta` are real scalars (matching BLAS `zherk`). Only the triangle selected
/// by `uplo` is read and modified, and the diagonal of `C` is forced strictly real.
#[allow(clippy::too_many_arguments)]
pub fn zherk<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    op: ComplexOp,
    alpha: F,
    a: &ComplexDenseMatrix<R, F>,
    beta: F,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    if op == ComplexOp::Trans {
        return Err(LibreSparseError::InvalidConfig(
            "zherk requires ComplexOp::NoTrans or ComplexOp::ConjTrans (not Trans)".to_string(),
        ));
    }
    if c.nrows() != c.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zherk (C must be square)",
            expected: c.nrows(),
            actual: c.ncols(),
        });
    }
    let (n, k) = match op {
        ComplexOp::NoTrans => (a.nrows(), a.ncols()),
        ComplexOp::ConjTrans => (a.ncols(), a.nrows()),
        ComplexOp::Trans => unreachable!(),
    };
    if c.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zherk (C dimension)",
            expected: n,
            actual: c.nrows(),
        });
    }
    let (a_re, a_im) = a.raw_bufs();
    let (c_re, c_im) = c.raw_bufs();
    zherk_submatrix(
        client,
        uplo,
        op,
        n,
        k,
        alpha,
        a_re,
        a_im,
        0,
        a.ld(),
        beta,
        c_re,
        c_im,
        0,
        c.ld(),
    );
    Ok(())
}

/// Internal submatrix complex-symmetric rank-$k$ update (`zsyrk`):
/// - `NoTrans`: $C \leftarrow \alpha A A^T + \beta C$
/// - `Trans`: $C \leftarrow \alpha A^T A + \beta C$
#[allow(clippy::too_many_arguments)]
pub(crate) fn zsyrk_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    op: ComplexOp,
    n: usize,
    k: usize,
    alpha: Complex<F>,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    beta: Complex<F>,
    c_re: RawBuf<'_>,
    c_im: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    if n == 0 {
        return;
    }
    let zero = F::zero();
    let one = F::one();
    let is_lower = uplo == Uplo::Lower;
    if k == 0 || (alpha.re == zero && alpha.im == zero) {
        let zero_ov = beta.re == zero && beta.im == zero;
        if zero_ov || beta.re != one || beta.im != zero {
            let (cc, cd) = launch_config_1d(n * n);
            unsafe {
                zscale_tri_submatrix_kernel::launch_unchecked::<F, R>(
                    client,
                    cc,
                    cd,
                    c_re.as_arg(),
                    c_im.as_arg(),
                    beta.re,
                    beta.im,
                    c_offset as u32,
                    n as u32,
                    ldc as u32,
                    is_lower,
                    zero_ov,
                );
            }
        }
        return;
    }

    let trans = op.transpose();
    let beta_r = if beta.im == zero {
        beta.re
    } else {
        let (cc, cd) = launch_config_1d(n * n);
        unsafe {
            zscale_tri_submatrix_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                c_re.as_arg(),
                c_im.as_arg(),
                beta.re,
                beta.im,
                c_offset as u32,
                n as u32,
                ldc as u32,
                is_lower,
                false,
            );
        }
        one
    };

    if alpha.im == zero {
        let ar = alpha.re;
        // Re(A A^T) = A_r A_r^T - A_i A_i^T
        syrk_submatrix(
            client, uplo, trans, n, k, ar, a_re, a_offset, lda, beta_r, c_re, c_offset, ldc,
        );
        syrk_submatrix(
            client, uplo, trans, n, k, -ar, a_im, a_offset, lda, one, c_re, c_offset, ldc,
        );
        // Im(A A^T) = A_r A_i^T + A_i A_r^T
        gemm_tri_submatrix(
            client, uplo, trans, n, k, ar, a_re, a_offset, lda, a_im, a_offset, lda, beta_r, c_im,
            c_offset, ldc,
        );
        gemm_tri_submatrix(
            client, uplo, trans, n, k, ar, a_im, a_offset, lda, a_re, a_offset, lda, one, c_im,
            c_offset, ldc,
        );
    } else {
        // Scale A by alpha on the left (only affects one factor: (alpha A) A^T = alpha (A A^T)).
        let (a_rows, a_cols) = match trans {
            Transpose::NoTrans => (n, k),
            Transpose::Trans => (k, n),
        };
        let sa_re = DenseMatrix::<R, F>::uninit(client, a_rows, a_cols);
        let sa_im = DenseMatrix::<R, F>::uninit(client, a_rows, a_cols);
        let (cc, cd) = launch_config_1d(a_rows * a_cols);
        unsafe {
            zcopy_scale_submatrix_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                a_re.as_arg(),
                a_im.as_arg(),
                sa_re.raw_buf().as_arg(),
                sa_im.raw_buf().as_arg(),
                alpha.re,
                alpha.im,
                a_offset as u32,
                a_rows as u32,
                a_cols as u32,
                lda as u32,
            );
        }
        // (alpha A) A^T = (sa_r + i sa_i)(a_r^T + i a_i^T)
        gemm_tri_submatrix(
            client,
            uplo,
            trans,
            n,
            k,
            one,
            sa_re.raw_buf(),
            0,
            a_rows,
            a_re,
            a_offset,
            lda,
            beta_r,
            c_re,
            c_offset,
            ldc,
        );
        gemm_tri_submatrix(
            client,
            uplo,
            trans,
            n,
            k,
            -one,
            sa_im.raw_buf(),
            0,
            a_rows,
            a_im,
            a_offset,
            lda,
            one,
            c_re,
            c_offset,
            ldc,
        );
        gemm_tri_submatrix(
            client,
            uplo,
            trans,
            n,
            k,
            one,
            sa_re.raw_buf(),
            0,
            a_rows,
            a_im,
            a_offset,
            lda,
            beta_r,
            c_im,
            c_offset,
            ldc,
        );
        gemm_tri_submatrix(
            client,
            uplo,
            trans,
            n,
            k,
            one,
            sa_im.raw_buf(),
            0,
            a_rows,
            a_re,
            a_offset,
            lda,
            one,
            c_im,
            c_offset,
            ldc,
        );
    }
}

/// Complex-symmetric rank-$k$ update (`zsyrk`/`csyrk`):
/// - `ComplexOp::NoTrans`: $C \leftarrow \alpha A A^T + \beta C$
/// - `ComplexOp::Trans`: $C \leftarrow \alpha A^T A + \beta C$
#[allow(clippy::too_many_arguments)]
pub fn zsyrk<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<R, F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    if op == ComplexOp::ConjTrans {
        return Err(LibreSparseError::InvalidConfig(
            "zsyrk requires ComplexOp::NoTrans or ComplexOp::Trans (use zherk for ConjTrans)"
                .to_string(),
        ));
    }
    if c.nrows() != c.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zsyrk (C must be square)",
            expected: c.nrows(),
            actual: c.ncols(),
        });
    }
    let (n, k) = match op {
        ComplexOp::NoTrans => (a.nrows(), a.ncols()),
        ComplexOp::Trans => (a.ncols(), a.nrows()),
        ComplexOp::ConjTrans => unreachable!(),
    };
    if c.nrows() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zsyrk (C dimension)",
            expected: n,
            actual: c.nrows(),
        });
    }
    let (a_re, a_im) = a.raw_bufs();
    let (c_re, c_im) = c.raw_bufs();
    zsyrk_submatrix(
        client,
        uplo,
        op,
        n,
        k,
        alpha,
        a_re,
        a_im,
        0,
        a.ld(),
        beta,
        c_re,
        c_im,
        0,
        c.ld(),
    );
    Ok(())
}

// ---------- Complex TRSM / TRSV GPU Diagonal-Block Kernels ----------

/// CubeCL helper for complex division `(ar + i*ai) / (br + i*bi)` (Smith's scaling).
#[cube]
pub(crate) fn cdiv_re<F: Float>(ar: F, ai: F, br: F, bi: F) -> F {
    let abs_br = F::abs(br);
    let abs_bi = F::abs(bi);
    if abs_br >= abs_bi {
        let r = bi / br;
        let denom = br + bi * r;
        (ar + ai * r) / denom
    } else {
        let r = br / bi;
        let denom = bi + br * r;
        (ar * r + ai) / denom
    }
}

#[cube]
pub(crate) fn cdiv_im<F: Float>(ar: F, ai: F, br: F, bi: F) -> F {
    let abs_br = F::abs(br);
    let abs_bi = F::abs(bi);
    if abs_br >= abs_bi {
        let r = bi / br;
        let denom = br + bi * r;
        (ai - ar * r) / denom
    } else {
        let r = br / bi;
        let denom = bi + br * r;
        (ai * r - ar) / denom
    }
}

const ZTRSM_TILE_MAX: usize = 32;
const ZTRSM_SMEM_STRIDE: usize = 33;

/// Coalesced SMEM-tiled complex Left TRSM diagonal solve: `op(A) * X = B` for `mb <= 32` rows.
///
/// Workgroup `32×8 = 256` threads (`tx = 0..32` row, `ty = 0..8` handles 2 columns of `B` per
/// thread = 16 columns per CTA). Precomputes `1 / diag` once in SMEM and keeps `B` in registers
/// with 100% coalesced column-major global loads/stores (`8.6 KB` SMEM in `f32`, `17.2 KB` in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ztrsm_left_diag_tile32_kernel<F: Float>(
    a_re: &Array<F>,
    a_im: &Array<F>,
    b_re: &mut Array<F>,
    b_im: &mut Array<F>,
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    mb_u32: u32,
    n_u32: u32,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_conj: bool,
    #[comptime] is_unit: bool,
) {
    let mb = mb_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let a_off = a_off_u32 as usize;
    let b_off = b_off_u32 as usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut sa_re = SharedMemory::<F>::new(ZTRSM_TILE_MAX * ZTRSM_SMEM_STRIDE);
    let mut sa_im = SharedMemory::<F>::new(ZTRSM_TILE_MAX * ZTRSM_SMEM_STRIDE);
    let mut s_row_re = SharedMemory::<F>::new(16usize);
    let mut s_row_im = SharedMemory::<F>::new(16usize);

    // Load op(A) (mb x mb) into SMEM and pre-invert diagonal entries once.
    let mut idx = tid;
    let total_a = mb * mb;
    while idx < total_a {
        let r = idx % mb;
        let c = idx / mb;
        let src = if comptime!(is_trans) {
            a_off + c + r * lda
        } else {
            a_off + r + c * lda
        };
        let ar = a_re[src];
        let mut ai = a_im[src];
        if comptime!(is_conj) {
            ai = -ai;
        }
        if comptime!(!is_unit) {
            if r == c {
                sa_re[r + c * ZTRSM_SMEM_STRIDE] = cdiv_re::<F>(F::new(1.0), F::new(0.0), ar, ai);
                sa_im[r + c * ZTRSM_SMEM_STRIDE] = cdiv_im::<F>(F::new(1.0), F::new(0.0), ar, ai);
            } else {
                sa_re[r + c * ZTRSM_SMEM_STRIDE] = ar;
                sa_im[r + c * ZTRSM_SMEM_STRIDE] = ai;
            }
        } else {
            sa_re[r + c * ZTRSM_SMEM_STRIDE] = ar;
            sa_im[r + c * ZTRSM_SMEM_STRIDE] = ai;
        }
        idx += 256usize;
    }

    // Coalesced load of 16 columns of B into thread registers (2 cols/thread).
    let col_base = (CUBE_POS_X as usize) * 16usize;
    let c0 = col_base + ty;
    let c1 = c0 + 8usize;
    let mut b0r = F::new(0.0);
    let mut b0i = F::new(0.0);
    let mut b1r = F::new(0.0);
    let mut b1i = F::new(0.0);
    if tx < mb {
        if c0 < n {
            b0r = b_re[b_off + tx + c0 * ldb];
            b0i = b_im[b_off + tx + c0 * ldb];
        }
        if c1 < n {
            b1r = b_re[b_off + tx + c1 * ldb];
            b1i = b_im[b_off + tx + c1 * ldb];
        }
    }
    sync_cube();

    if comptime!(op_is_lower) {
        let mut k = 0usize;
        while k < mb {
            if tx == k {
                if comptime!(!is_unit) {
                    let dr = sa_re[k + k * ZTRSM_SMEM_STRIDE];
                    let di = sa_im[k + k * ZTRSM_SMEM_STRIDE];
                    let t0r = b0r * dr - b0i * di;
                    let t0i = b0r * di + b0i * dr;
                    b0r = t0r;
                    b0i = t0i;
                    let t1r = b1r * dr - b1i * di;
                    let t1i = b1r * di + b1i * dr;
                    b1r = t1r;
                    b1i = t1i;
                }
                s_row_re[ty] = b0r;
                s_row_im[ty] = b0i;
                s_row_re[ty + 8usize] = b1r;
                s_row_im[ty + 8usize] = b1i;
            }
            sync_cube();
            if tx > k && tx < mb {
                let ar = sa_re[tx + k * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[tx + k * ZTRSM_SMEM_STRIDE];
                let x0r = s_row_re[ty];
                let x0i = s_row_im[ty];
                b0r -= ar * x0r - ai * x0i;
                b0i -= ar * x0i + ai * x0r;
                let x1r = s_row_re[ty + 8usize];
                let x1i = s_row_im[ty + 8usize];
                b1r -= ar * x1r - ai * x1i;
                b1i -= ar * x1i + ai * x1r;
            }
            sync_cube();
            k += 1usize;
        }
    } else {
        let mut step = 0usize;
        while step < mb {
            let k = mb - 1usize - step;
            if tx == k {
                if comptime!(!is_unit) {
                    let dr = sa_re[k + k * ZTRSM_SMEM_STRIDE];
                    let di = sa_im[k + k * ZTRSM_SMEM_STRIDE];
                    let t0r = b0r * dr - b0i * di;
                    let t0i = b0r * di + b0i * dr;
                    b0r = t0r;
                    b0i = t0i;
                    let t1r = b1r * dr - b1i * di;
                    let t1i = b1r * di + b1i * dr;
                    b1r = t1r;
                    b1i = t1i;
                }
                s_row_re[ty] = b0r;
                s_row_im[ty] = b0i;
                s_row_re[ty + 8usize] = b1r;
                s_row_im[ty + 8usize] = b1i;
            }
            sync_cube();
            if tx < k {
                let ar = sa_re[tx + k * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[tx + k * ZTRSM_SMEM_STRIDE];
                let x0r = s_row_re[ty];
                let x0i = s_row_im[ty];
                b0r -= ar * x0r - ai * x0i;
                b0i -= ar * x0i + ai * x0r;
                let x1r = s_row_re[ty + 8usize];
                let x1i = s_row_im[ty + 8usize];
                b1r -= ar * x1r - ai * x1i;
                b1i -= ar * x1i + ai * x1r;
            }
            sync_cube();
            step += 1usize;
        }
    }

    // Coalesced writeback of solved B columns.
    if tx < mb {
        if c0 < n {
            b_re[b_off + tx + c0 * ldb] = b0r;
            b_im[b_off + tx + c0 * ldb] = b0i;
        }
        if c1 < n {
            b_re[b_off + tx + c1 * ldb] = b1r;
            b_im[b_off + tx + c1 * ldb] = b1i;
        }
    }
}

/// Coalesced SMEM-tiled complex Right TRSM diagonal solve: `X * op(A) = B` for `nb <= 32` cols.
///
/// Workgroup `32×8 = 256` threads (`tx = 0..32` row of `B`, `ty = 0..8` owns 4 columns
/// `{ty, ty+8, ty+16, ty+24}` in registers). Precomputes `1 / diag` once in SMEM with 100%
/// coalesced column-major global loads/stores (`8.7 KB` SMEM in `f32`, `17.4 KB` in `f64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ztrsm_right_diag_tile32_kernel<F: Float>(
    a_re: &Array<F>,
    a_im: &Array<F>,
    b_re: &mut Array<F>,
    b_im: &mut Array<F>,
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    m_u32: u32,
    nb_u32: u32,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_conj: bool,
    #[comptime] is_unit: bool,
) {
    let m = m_u32 as usize;
    let nb = nb_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let a_off = a_off_u32 as usize;
    let b_off = b_off_u32 as usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 32usize + tx;

    let mut sa_re = SharedMemory::<F>::new(ZTRSM_TILE_MAX * ZTRSM_SMEM_STRIDE);
    let mut sa_im = SharedMemory::<F>::new(ZTRSM_TILE_MAX * ZTRSM_SMEM_STRIDE);
    let mut s_col_re = SharedMemory::<F>::new(32usize);
    let mut s_col_im = SharedMemory::<F>::new(32usize);

    // Load op(A) (nb x nb) into SMEM and pre-invert diagonal entries once.
    let mut idx = tid;
    let total_a = nb * nb;
    while idx < total_a {
        let r = idx % nb;
        let c = idx / nb;
        let src = if comptime!(is_trans) {
            a_off + c + r * lda
        } else {
            a_off + r + c * lda
        };
        let ar = a_re[src];
        let mut ai = a_im[src];
        if comptime!(is_conj) {
            ai = -ai;
        }
        if comptime!(!is_unit) {
            if r == c {
                sa_re[r + c * ZTRSM_SMEM_STRIDE] = cdiv_re::<F>(F::new(1.0), F::new(0.0), ar, ai);
                sa_im[r + c * ZTRSM_SMEM_STRIDE] = cdiv_im::<F>(F::new(1.0), F::new(0.0), ar, ai);
            } else {
                sa_re[r + c * ZTRSM_SMEM_STRIDE] = ar;
                sa_im[r + c * ZTRSM_SMEM_STRIDE] = ai;
            }
        } else {
            sa_re[r + c * ZTRSM_SMEM_STRIDE] = ar;
            sa_im[r + c * ZTRSM_SMEM_STRIDE] = ai;
        }
        idx += 256usize;
    }

    let row = (CUBE_POS_X as usize) * 32usize + tx;
    let c0 = ty;
    let c1 = ty + 8usize;
    let c2 = ty + 16usize;
    let c3 = ty + 24usize;
    let mut b0r = F::new(0.0);
    let mut b0i = F::new(0.0);
    let mut b1r = F::new(0.0);
    let mut b1i = F::new(0.0);
    let mut b2r = F::new(0.0);
    let mut b2i = F::new(0.0);
    let mut b3r = F::new(0.0);
    let mut b3i = F::new(0.0);
    if row < m {
        if c0 < nb {
            b0r = b_re[b_off + row + c0 * ldb];
            b0i = b_im[b_off + row + c0 * ldb];
        }
        if c1 < nb {
            b1r = b_re[b_off + row + c1 * ldb];
            b1i = b_im[b_off + row + c1 * ldb];
        }
        if c2 < nb {
            b2r = b_re[b_off + row + c2 * ldb];
            b2i = b_im[b_off + row + c2 * ldb];
        }
        if c3 < nb {
            b3r = b_re[b_off + row + c3 * ldb];
            b3i = b_im[b_off + row + c3 * ldb];
        }
    }
    sync_cube();

    let mut step = 0usize;
    while step < nb {
        let k = if comptime!(!op_is_lower) {
            step
        } else {
            nb - 1usize - step
        };
        let owner_ty = k & 7usize;
        let slot = k >> 3usize;
        if ty == owner_ty {
            let mut xr = b0r;
            let mut xi = b0i;
            if slot == 1usize {
                xr = b1r;
                xi = b1i;
            } else if slot == 2usize {
                xr = b2r;
                xi = b2i;
            } else if slot == 3usize {
                xr = b3r;
                xi = b3i;
            }
            if comptime!(!is_unit) {
                let dr = sa_re[k + k * ZTRSM_SMEM_STRIDE];
                let di = sa_im[k + k * ZTRSM_SMEM_STRIDE];
                let tr = xr * dr - xi * di;
                let ti = xr * di + xi * dr;
                xr = tr;
                xi = ti;
            }
            if slot == 0usize {
                b0r = xr;
                b0i = xi;
            } else if slot == 1usize {
                b1r = xr;
                b1i = xi;
            } else if slot == 2usize {
                b2r = xr;
                b2i = xi;
            } else {
                b3r = xr;
                b3i = xi;
            }
            s_col_re[tx] = xr;
            s_col_im[tx] = xi;
        }
        sync_cube();

        let xr = s_col_re[tx];
        let xi = s_col_im[tx];
        if comptime!(!op_is_lower) {
            if c0 > k && c0 < nb {
                let ar = sa_re[k + c0 * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[k + c0 * ZTRSM_SMEM_STRIDE];
                b0r -= xr * ar - xi * ai;
                b0i -= xr * ai + xi * ar;
            }
            if c1 > k && c1 < nb {
                let ar = sa_re[k + c1 * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[k + c1 * ZTRSM_SMEM_STRIDE];
                b1r -= xr * ar - xi * ai;
                b1i -= xr * ai + xi * ar;
            }
            if c2 > k && c2 < nb {
                let ar = sa_re[k + c2 * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[k + c2 * ZTRSM_SMEM_STRIDE];
                b2r -= xr * ar - xi * ai;
                b2i -= xr * ai + xi * ar;
            }
            if c3 > k && c3 < nb {
                let ar = sa_re[k + c3 * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[k + c3 * ZTRSM_SMEM_STRIDE];
                b3r -= xr * ar - xi * ai;
                b3i -= xr * ai + xi * ar;
            }
        } else {
            if c0 < k {
                let ar = sa_re[k + c0 * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[k + c0 * ZTRSM_SMEM_STRIDE];
                b0r -= xr * ar - xi * ai;
                b0i -= xr * ai + xi * ar;
            }
            if c1 < k {
                let ar = sa_re[k + c1 * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[k + c1 * ZTRSM_SMEM_STRIDE];
                b1r -= xr * ar - xi * ai;
                b1i -= xr * ai + xi * ar;
            }
            if c2 < k {
                let ar = sa_re[k + c2 * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[k + c2 * ZTRSM_SMEM_STRIDE];
                b2r -= xr * ar - xi * ai;
                b2i -= xr * ai + xi * ar;
            }
            if c3 < k {
                let ar = sa_re[k + c3 * ZTRSM_SMEM_STRIDE];
                let ai = sa_im[k + c3 * ZTRSM_SMEM_STRIDE];
                b3r -= xr * ar - xi * ai;
                b3i -= xr * ai + xi * ar;
            }
        }
        sync_cube();
        step += 1usize;
    }

    if row < m {
        if c0 < nb {
            b_re[b_off + row + c0 * ldb] = b0r;
            b_im[b_off + row + c0 * ldb] = b0i;
        }
        if c1 < nb {
            b_re[b_off + row + c1 * ldb] = b1r;
            b_im[b_off + row + c1 * ldb] = b1i;
        }
        if c2 < nb {
            b_re[b_off + row + c2 * ldb] = b2r;
            b_im[b_off + row + c2 * ldb] = b2i;
        }
        if c3 < nb {
            b_re[b_off + row + c3 * ldb] = b3r;
            b_im[b_off + row + c3 * ldb] = b3i;
        }
    }
}

/// Choose an aligned midpoint split for recursive `ztrsm` so trailing `zgemm` calls stay
/// multiples of 32 (and 128-bit `vec4` aligned) whenever possible.
#[inline]
fn ztrsm_split(dim: usize) -> usize {
    let half = dim / 2;
    let aligned = (half + 15) & !31usize;
    if aligned >= 32 && aligned < dim {
        aligned
    } else {
        half
    }
}

#[allow(clippy::too_many_arguments)]
fn ztrsm_recursive<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    side: Side,
    op: ComplexOp,
    op_is_lower: bool,
    is_trans: bool,
    is_conj: bool,
    is_unit: bool,
    m: usize,
    n: usize,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b_re: RawBuf<'_>,
    b_im: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let one = F::one();
    let neg_one = Complex::from_real(-one);
    let c_one = Complex::one();

    match side {
        Side::Left => {
            if m <= ZTRSM_TILE_MAX {
                let blocks = n.div_ceil(16) as u32;
                unsafe {
                    ztrsm_left_diag_tile32_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(32, 8),
                        a_re.as_arg(),
                        a_im.as_arg(),
                        b_re.as_arg(),
                        b_im.as_arg(),
                        a_offset as u32,
                        lda as u32,
                        b_offset as u32,
                        ldb as u32,
                        m as u32,
                        n as u32,
                        op_is_lower,
                        is_trans,
                        is_conj,
                        is_unit,
                    );
                }
                return;
            }
            let m1 = ztrsm_split(m);
            let m2 = m - m1;
            if op_is_lower {
                ztrsm_recursive::<R, F>(
                    client, side, op, op_is_lower, is_trans, is_conj, is_unit, m1, n, a_re, a_im,
                    a_offset, lda, b_re, b_im, b_offset, ldb,
                );
                let a21_off = if is_trans {
                    a_offset + m1 * lda
                } else {
                    a_offset + m1
                };
                zgemm_submatrix(
                    client,
                    op,
                    ComplexOp::NoTrans,
                    m2,
                    n,
                    m1,
                    neg_one,
                    a_re,
                    a_im,
                    a21_off,
                    lda,
                    b_re,
                    b_im,
                    b_offset,
                    ldb,
                    c_one,
                    b_re,
                    b_im,
                    b_offset + m1,
                    ldb,
                );
                ztrsm_recursive::<R, F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    m2,
                    n,
                    a_re,
                    a_im,
                    a_offset + m1 + m1 * lda,
                    lda,
                    b_re,
                    b_im,
                    b_offset + m1,
                    ldb,
                );
            } else {
                ztrsm_recursive::<R, F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    m2,
                    n,
                    a_re,
                    a_im,
                    a_offset + m1 + m1 * lda,
                    lda,
                    b_re,
                    b_im,
                    b_offset + m1,
                    ldb,
                );
                let a12_off = if is_trans {
                    a_offset + m1
                } else {
                    a_offset + m1 * lda
                };
                zgemm_submatrix(
                    client,
                    op,
                    ComplexOp::NoTrans,
                    m1,
                    n,
                    m2,
                    neg_one,
                    a_re,
                    a_im,
                    a12_off,
                    lda,
                    b_re,
                    b_im,
                    b_offset + m1,
                    ldb,
                    c_one,
                    b_re,
                    b_im,
                    b_offset,
                    ldb,
                );
                ztrsm_recursive::<R, F>(
                    client, side, op, op_is_lower, is_trans, is_conj, is_unit, m1, n, a_re, a_im,
                    a_offset, lda, b_re, b_im, b_offset, ldb,
                );
            }
        }
        Side::Right => {
            if n <= ZTRSM_TILE_MAX {
                let blocks = m.div_ceil(32) as u32;
                unsafe {
                    ztrsm_right_diag_tile32_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(blocks, 1, 1),
                        CubeDim::new_2d(32, 8),
                        a_re.as_arg(),
                        a_im.as_arg(),
                        b_re.as_arg(),
                        b_im.as_arg(),
                        a_offset as u32,
                        lda as u32,
                        b_offset as u32,
                        ldb as u32,
                        m as u32,
                        n as u32,
                        op_is_lower,
                        is_trans,
                        is_conj,
                        is_unit,
                    );
                }
                return;
            }
            let n1 = ztrsm_split(n);
            let n2 = n - n1;
            if !op_is_lower {
                // op(A) is Upper: solve left n1 cols, update right n2 cols, solve right n2 cols.
                ztrsm_recursive::<R, F>(
                    client, side, op, op_is_lower, is_trans, is_conj, is_unit, m, n1, a_re, a_im,
                    a_offset, lda, b_re, b_im, b_offset, ldb,
                );
                let a12_off = if is_trans {
                    a_offset + n1
                } else {
                    a_offset + n1 * lda
                };
                zgemm_submatrix(
                    client,
                    ComplexOp::NoTrans,
                    op,
                    m,
                    n2,
                    n1,
                    neg_one,
                    b_re,
                    b_im,
                    b_offset,
                    ldb,
                    a_re,
                    a_im,
                    a12_off,
                    lda,
                    c_one,
                    b_re,
                    b_im,
                    b_offset + n1 * ldb,
                    ldb,
                );
                ztrsm_recursive::<R, F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    m,
                    n2,
                    a_re,
                    a_im,
                    a_offset + n1 + n1 * lda,
                    lda,
                    b_re,
                    b_im,
                    b_offset + n1 * ldb,
                    ldb,
                );
            } else {
                // op(A) is Lower: solve right n2 cols, update left n1 cols, solve left n1 cols.
                ztrsm_recursive::<R, F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    m,
                    n2,
                    a_re,
                    a_im,
                    a_offset + n1 + n1 * lda,
                    lda,
                    b_re,
                    b_im,
                    b_offset + n1 * ldb,
                    ldb,
                );
                let a21_off = if is_trans {
                    a_offset + n1 * lda
                } else {
                    a_offset + n1
                };
                zgemm_submatrix(
                    client,
                    ComplexOp::NoTrans,
                    op,
                    m,
                    n1,
                    n2,
                    neg_one,
                    b_re,
                    b_im,
                    b_offset + n1 * ldb,
                    ldb,
                    a_re,
                    a_im,
                    a21_off,
                    lda,
                    c_one,
                    b_re,
                    b_im,
                    b_offset,
                    ldb,
                );
                ztrsm_recursive::<R, F>(
                    client, side, op, op_is_lower, is_trans, is_conj, is_unit, m, n1, a_re, a_im,
                    a_offset, lda, b_re, b_im, b_offset, ldb,
                );
            }
        }
    }
}

/// Internal recursive divide-and-conquer complex submatrix triangular solve (`ztrsm`):
/// - `Side::Left`: $\operatorname{op}(A) X = \alpha B$
/// - `Side::Right`: $X \operatorname{op}(A) = \alpha B$
#[allow(clippy::too_many_arguments)]
pub(crate) fn ztrsm_submatrix<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    side: Side,
    uplo: Uplo,
    op: ComplexOp,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: Complex<F>,
    a_re: RawBuf<'_>,
    a_im: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b_re: RawBuf<'_>,
    b_im: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let zero = F::zero();
    let one = F::one();
    if alpha.re == zero && alpha.im == zero {
        zscale_submatrix(client, b_re, b_im, b_offset, m, n, ldb, alpha);
        return;
    }
    if alpha.re != one || alpha.im != zero {
        zscale_submatrix(client, b_re, b_im, b_offset, m, n, ldb, alpha);
    }

    let op_is_lower = matches!(
        (uplo, op.is_trans()),
        (Uplo::Lower, false) | (Uplo::Upper, true)
    );
    let is_trans = op.is_trans();
    let is_conj = op.is_conj();
    let is_unit = diag == Diag::Unit;

    ztrsm_recursive::<R, F>(
        client,
        side,
        op,
        op_is_lower,
        is_trans,
        is_conj,
        is_unit,
        m,
        n,
        a_re,
        a_im,
        a_offset,
        lda,
        b_re,
        b_im,
        b_offset,
        ldb,
    );
}

/// Complex triangular matrix solve (`ztrsm`/`ctrsm`):
/// - `Side::Left`: $\operatorname{op}(A) X = \alpha B$
/// - `Side::Right`: $X \operatorname{op}(A) = \alpha B$
#[allow(clippy::too_many_arguments)]
pub fn ztrsm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    side: Side,
    uplo: Uplo,
    op: ComplexOp,
    diag: Diag,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<R, F>,
    b: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ztrsm (A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    let expected = match side {
        Side::Left => b.nrows(),
        Side::Right => b.ncols(),
    };
    if a.nrows() != expected {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ztrsm (A vs B dimension)",
            expected,
            actual: a.nrows(),
        });
    }
    let (a_re, a_im) = a.raw_bufs();
    let (b_re, b_im) = b.raw_bufs();
    ztrsm_submatrix(
        client,
        side,
        uplo,
        op,
        diag,
        b.nrows(),
        b.ncols(),
        alpha,
        a_re,
        a_im,
        0,
        a.ld(),
        b_re,
        b_im,
        0,
        b.ld(),
    );
    Ok(())
}

/// Complex dense triangular solve with a single vector: $\operatorname{op}(A) x = b$ (`ztrsv`/`ctrsv`).
#[allow(clippy::too_many_arguments)]
pub fn ztrsv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    uplo: Uplo,
    op: ComplexOp,
    diag: Diag,
    a: &ComplexDenseMatrix<R, F>,
    x: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    if a.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ztrsv (A must be square)",
            expected: a.nrows(),
            actual: a.ncols(),
        });
    }
    if x.len() != a.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "ztrsv (x length)",
            expected: a.nrows(),
            actual: x.len(),
        });
    }
    let (a_re, a_im) = a.raw_bufs();
    let (x_re, x_im) = x.raw_bufs();
    ztrsm_submatrix(
        client,
        Side::Left,
        uplo,
        op,
        diag,
        a.nrows(),
        1,
        Complex::<F>::one(),
        a_re,
        a_im,
        0,
        a.ld(),
        x_re,
        x_im,
        0,
        a.nrows(),
    );
    Ok(())
}

// ============================================================================
// Complex Sparse Linear Algebra: SpMV, SpMM, SpTRSV
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsr_spmv_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    x_re: &Array<F>,
    x_im: &Array<F>,
    y_re: &mut Array<F>,
    y_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    beta_re: F,
    beta_im: F,
    nrows_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let row = ABSOLUTE_POS;
    if row < nrows_u32 as usize {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut sum_re = F::new(0.0);
        let mut sum_im = F::new(0.0);
        let mut k = start;
        while k < end {
            let col = col_ind[k] as usize;
            let ar = val_re[k];
            let ai = val_im[k];
            let xr = x_re[col];
            let xi = x_im[col];
            sum_re += ar * xr - ai * xi;
            sum_im += ar * xi + ai * xr;
            k += 1usize;
        }
        let ax_r = alpha_re * sum_re - alpha_im * sum_im;
        let ax_i = alpha_re * sum_im + alpha_im * sum_re;
        if comptime!(beta_is_zero) {
            y_re[row] = ax_r;
            y_im[row] = ax_i;
        } else {
            let yr = y_re[row];
            let yi = y_im[row];
            y_re[row] = ax_r + beta_re * yr - beta_im * yi;
            y_im[row] = ax_i + beta_re * yi + beta_im * yr;
        }
    }
}

/// Complex CSR sparse matrix-vector multiply: `y <- alpha * A * x + beta * y`.
pub fn zcsr_spmv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix<R, F>,
    x: &ComplexDeviceVec<R, F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    if x.len() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_spmv (x length)",
            expected: a.ncols(),
            actual: x.len(),
        });
    }
    if y.len() != a.nrows() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_spmv (y length)",
            expected: a.nrows(),
            actual: y.len(),
        });
    }
    if a.nrows() == 0 {
        return Ok(());
    }
    let beta_is_zero = beta.re == F::zero() && beta.im == F::zero();
    let (cc, cd) = launch_config_1d(a.nrows());
    unsafe {
        zcsr_spmv_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.val_re_arg(),
            a.val_im_arg(),
            x.re.as_arg(),
            x.im.as_arg(),
            y.re.as_arg(),
            y.im.as_arg(),
            alpha.re,
            alpha.im,
            beta.re,
            beta.im,
            a.nrows() as u32,
            beta_is_zero,
        );
    }
    Ok(())
}

/// Complex CSR sparse matrix-vector multiply with operation (`NoTrans`, `Trans`, `ConjTrans`).
#[allow(clippy::too_many_arguments)]
pub fn zcsr_spmv_op<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix<R, F>,
    x: &ComplexDeviceVec<R, F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    match op {
        ComplexOp::NoTrans => zcsr_spmv(client, alpha, a, x, beta, y),
        ComplexOp::Trans => {
            let at = a.transpose(client, false)?;
            zcsr_spmv(client, alpha, &at, x, beta, y)
        }
        ComplexOp::ConjTrans => {
            let ah = a.transpose(client, true)?;
            zcsr_spmv(client, alpha, &ah, x, beta, y)
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsr_spmm_kernel<F: Float + CubeElement>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    b_re: &Array<F>,
    b_im: &Array<F>,
    c_re: &mut Array<F>,
    c_im: &mut Array<F>,
    alpha_re: F,
    alpha_im: F,
    beta_re: F,
    beta_im: F,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let tid = ABSOLUTE_POS;
    let m = m_u32 as usize;
    let total = m * n_u32 as usize;
    if tid < total {
        let row = tid % m;
        let col_rhs = tid / m;
        let ldb = ldb_u32 as usize;
        let ldc = ldc_u32 as usize;

        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut sum_re = F::new(0.0);
        let mut sum_im = F::new(0.0);
        let b_col_off = col_rhs * ldb;
        let mut k = start;
        while k < end {
            let c = col_ind[k] as usize;
            let ar = val_re[k];
            let ai = val_im[k];
            let br = b_re[c + b_col_off];
            let bi = b_im[c + b_col_off];
            sum_re += ar * br - ai * bi;
            sum_im += ar * bi + ai * br;
            k += 1usize;
        }
        let ax_r = alpha_re * sum_re - alpha_im * sum_im;
        let ax_i = alpha_re * sum_im + alpha_im * sum_re;
        let c_idx = row + col_rhs * ldc;
        if comptime!(beta_is_zero) {
            c_re[c_idx] = ax_r;
            c_im[c_idx] = ax_i;
        } else {
            let cr = c_re[c_idx];
            let ci = c_im[c_idx];
            c_re[c_idx] = ax_r + beta_re * cr - beta_im * ci;
            c_im[c_idx] = ax_i + beta_re * ci + beta_im * cr;
        }
    }
}

/// Complex CSR sparse matrix-dense matrix multiply: `C <- alpha * A * B + beta * C`.
pub fn zcsr_spmm<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix<R, F>,
    b: &ComplexDenseMatrix<R, F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<R, F>,
) -> Result<()> {
    if b.nrows() != a.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_spmm (B.nrows)",
            expected: a.ncols(),
            actual: b.nrows(),
        });
    }
    if c.nrows() != a.nrows() || c.ncols() != b.ncols() {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_spmm (C shape)",
            expected: a.nrows() * b.ncols(),
            actual: c.nrows() * c.ncols(),
        });
    }
    let total = a.nrows() * b.ncols();
    if total == 0 {
        return Ok(());
    }
    let beta_is_zero = beta.re == F::zero() && beta.im == F::zero();
    let (cc, cd) = launch_config_1d(total);
    unsafe {
        zcsr_spmm_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.val_re_arg(),
            a.val_im_arg(),
            b.re.raw_buf().as_arg(),
            b.im.raw_buf().as_arg(),
            c.re.raw_buf().as_arg(),
            c.im.raw_buf().as_arg(),
            alpha.re,
            alpha.im,
            beta.re,
            beta.im,
            a.nrows() as u32,
            b.ncols() as u32,
            b.ld() as u32,
            c.ld() as u32,
            beta_is_zero,
        );
    }
    Ok(())
}

// ---------- Complex CSR Level-Scheduled SpTRSV ----------

#[cube]
#[allow(clippy::too_many_arguments)]
fn solve_complex_sptrsv_row<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    b_re: &Array<F>,
    b_im: &Array<F>,
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    row: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_conj: bool,
) {
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    let mut sum_re = F::new(0.0);
    let mut sum_im = F::new(0.0);
    let mut diag_re = F::new(1.0);
    let mut diag_im = F::new(0.0);

    let mut k = start;
    while k < end {
        let col = col_ind[k] as usize;
        let ar = val_re[k];
        let mut ai = val_im[k];
        if comptime!(is_conj) {
            ai = -ai;
        }
        let is_off = if comptime!(is_lower) {
            col < row
        } else {
            col > row
        };
        if is_off {
            let xr = x_re[col];
            let xi = x_im[col];
            sum_re += ar * xr - ai * xi;
            sum_im += ar * xi + ai * xr;
        } else if col == row {
            diag_re = ar;
            diag_im = ai;
        }
        k += 1usize;
    }

    let rhs_re = b_re[row] - sum_re;
    let rhs_im = b_im[row] - sum_im;
    if comptime!(is_unit) {
        x_re[row] = rhs_re;
        x_im[row] = rhs_im;
    } else {
        x_re[row] = cdiv_re::<F>(rhs_re, rhs_im, diag_re, diag_im);
        x_im[row] = cdiv_im::<F>(rhs_re, rhs_im, diag_re, diag_im);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsr_sptrsv_fused_levels_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    level_rows: &Array<i32>,
    level_offsets: &Array<u32>,
    b_re: &Array<F>,
    b_im: &Array<F>,
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_conj: bool,
) {
    let tid0 = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;
    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;
        let mut k = tid0;
        while k < count {
            let row = level_rows[start + k] as usize;
            solve_complex_sptrsv_row(
                row_ptr, col_ind, val_re, val_im, b_re, b_im, x_re, x_im, row, is_lower, is_unit,
                is_conj,
            );
            k += stride;
        }
        sync_storage();
        lvl += 1usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsr_sptrsv_level_kernel<F: Float>(
    row_ptr: &Array<i32>,
    col_ind: &Array<i32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    level_rows: &Array<i32>,
    b_re: &Array<F>,
    b_im: &Array<F>,
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    level_start_u32: u32,
    level_count_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_conj: bool,
) {
    let mut tid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let level_start = level_start_u32 as usize;
    let count = level_count_u32 as usize;
    while tid < count {
        let row = level_rows[level_start + tid] as usize;
        solve_complex_sptrsv_row(
            row_ptr, col_ind, val_re, val_im, b_re, b_im, x_re, x_im, row, is_lower, is_unit,
            is_conj,
        );
        tid += stride;
    }
}

/// Level-scheduled GPU complex CSR sparse triangular solve: computes `x = T^{-1} b` where `T` is
/// the lower or upper triangle of `a` (selected by `analysis.uplo()`).
///
/// Set `conj = true` to solve with $\bar{T}$ (conjugate values, same triangle).
#[allow(clippy::too_many_arguments)]
pub fn zcsr_sptrsv<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    analysis: &CsrTriangularAnalysis<R>,
    diag: Diag,
    a: &ComplexCsrMatrix<R, F>,
    b: &ComplexDeviceVec<R, F>,
    x: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    zcsr_sptrsv_conj(client, analysis, diag, false, a, b, x)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn zcsr_sptrsv_conj<R: Runtime, F: Float + CubeElement + num_traits::Float>(
    client: &ComputeClient<R>,
    analysis: &CsrTriangularAnalysis<R>,
    diag: Diag,
    conj: bool,
    a: &ComplexCsrMatrix<R, F>,
    b: &ComplexDeviceVec<R, F>,
    x: &mut ComplexDeviceVec<R, F>,
) -> Result<()> {
    let n = analysis.n;
    if a.nrows() != n || a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_sptrsv (matrix vs analysis)",
            expected: n,
            actual: a.nrows(),
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "zcsr_sptrsv (b/x length)",
            expected: n,
            actual: b.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }
    let is_lower = analysis.uplo == Uplo::Lower;
    let is_unit = diag == Diag::Unit;

    for &group in &analysis.groups {
        match group {
            WavefrontGroup::Fused {
                lvl_start,
                lvl_end,
                threads,
            } => unsafe {
                zcsr_sptrsv_fused_levels_kernel::launch_unchecked::<F, R>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(threads),
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.val_re_arg(),
                    a.val_im_arg(),
                    ArrayArg::from_raw_parts(analysis.level_rows.clone(), n),
                    ArrayArg::from_raw_parts(
                        analysis.level_offsets_dev.clone(),
                        analysis.num_levels + 1,
                    ),
                    b.re.as_arg(),
                    b.im.as_arg(),
                    x.re.as_arg(),
                    x.im.as_arg(),
                    lvl_start as u32,
                    lvl_end as u32,
                    is_lower,
                    is_unit,
                    conj,
                );
            },
            WavefrontGroup::Wide { start, count } => {
                let (cc, cd) = launch_config_1d(count);
                unsafe {
                    zcsr_sptrsv_level_kernel::launch_unchecked::<F, R>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.val_re_arg(),
                        a.val_im_arg(),
                        ArrayArg::from_raw_parts(analysis.level_rows.clone(), n),
                        b.re.as_arg(),
                        b.im.as_arg(),
                        x.re.as_arg(),
                        x.im.as_arg(),
                        start as u32,
                        count as u32,
                        is_lower,
                        is_unit,
                        conj,
                    );
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Level-Packed Coalesced Complex Triangular Factor (for Preconditioner Apply)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum ComplexPackedWaveGroup {
    FusedRing {
        lvl_start: usize,
        lvl_end: usize,
        threads: u32,
        ring_cap: usize,
    },
    FusedGlobal {
        lvl_start: usize,
        lvl_end: usize,
        threads: u32,
    },
    Wide {
        start: usize,
        count: usize,
    },
}

/// Single-CTA fused level-packed complex SpTRSV using a circular SMEM ring buffer (`sync_cube()`
/// only, zero global fence) and precomputed reciprocal diagonals (`inv_diag_re`, `inv_diag_im`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zsptrsv_packed_fused_ring_kernel<F: Float>(
    row_ptr: &Array<u32>,
    col_pos: &Array<u32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    inv_diag_re: &Array<F>,
    inv_diag_im: &Array<F>,
    level_offsets: &Array<u32>,
    b_re: &Array<F>,
    b_im: &Array<F>,
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
    #[comptime] ring_cap: usize,
) {
    let mut ring_re = SharedMemory::<F>::new(ring_cap);
    let mut ring_im = SharedMemory::<F>::new(ring_cap);
    let mask = comptime!(ring_cap - 1usize);
    let tid0 = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;

    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;

        let mut k = tid0;
        while k < count {
            let pos = start + k;
            let p_start = row_ptr[pos] as usize;
            let p_end = row_ptr[pos + 1] as usize;
            let mut sr = b_re[pos];
            let mut si = b_im[pos];
            let mut p = p_start;
            while p < p_end {
                let cpos = col_pos[p] as usize;
                let ar = val_re[p];
                let ai = val_im[p];
                let xr = ring_re[cpos & mask];
                let xi = ring_im[cpos & mask];
                sr -= ar * xr - ai * xi;
                si -= ar * xi + ai * xr;
                p += 1usize;
            }
            let (out_r, out_i) = if comptime!(is_unit) {
                (sr, si)
            } else {
                let dr = inv_diag_re[pos];
                let di = inv_diag_im[pos];
                (sr * dr - si * di, sr * di + si * dr)
            };
            ring_re[pos & mask] = out_r;
            ring_im[pos & mask] = out_i;
            x_re[pos] = out_r;
            x_im[pos] = out_i;
            k += stride;
        }
        sync_cube();
        lvl += 1usize;
    }
}

/// Single-CTA fused level-packed complex SpTRSV backed by global `x_perm` + `sync_storage()`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zsptrsv_packed_fused_global_kernel<F: Float>(
    row_ptr: &Array<u32>,
    col_pos: &Array<u32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    inv_diag_re: &Array<F>,
    inv_diag_im: &Array<F>,
    level_offsets: &Array<u32>,
    b_re: &Array<F>,
    b_im: &Array<F>,
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
) {
    let tid0 = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let mut lvl = lvl_start_u32 as usize;
    let lvl_end = lvl_end_u32 as usize;

    while lvl < lvl_end {
        let start = level_offsets[lvl] as usize;
        let end = level_offsets[lvl + 1] as usize;
        let count = end - start;

        let mut k = tid0;
        while k < count {
            let pos = start + k;
            let p_start = row_ptr[pos] as usize;
            let p_end = row_ptr[pos + 1] as usize;
            let mut sr = b_re[pos];
            let mut si = b_im[pos];
            let mut p = p_start;
            while p < p_end {
                let cpos = col_pos[p] as usize;
                let ar = val_re[p];
                let ai = val_im[p];
                let xr = x_re[cpos];
                let xi = x_im[cpos];
                sr -= ar * xr - ai * xi;
                si -= ar * xi + ai * xr;
                p += 1usize;
            }
            if comptime!(is_unit) {
                x_re[pos] = sr;
                x_im[pos] = si;
            } else {
                let dr = inv_diag_re[pos];
                let di = inv_diag_im[pos];
                x_re[pos] = sr * dr - si * di;
                x_im[pos] = sr * di + si * dr;
            }
            k += stride;
        }
        sync_storage();
        lvl += 1usize;
    }
}

/// Multi-CTA wide wavefront level kernel for level-packed complex SpTRSV.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zsptrsv_packed_level_kernel<F: Float>(
    row_ptr: &Array<u32>,
    col_pos: &Array<u32>,
    val_re: &Array<F>,
    val_im: &Array<F>,
    inv_diag_re: &Array<F>,
    inv_diag_im: &Array<F>,
    b_re: &Array<F>,
    b_im: &Array<F>,
    x_re: &mut Array<F>,
    x_im: &mut Array<F>,
    level_start_u32: u32,
    level_count_u32: u32,
    #[comptime] is_unit: bool,
) {
    let mut tid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let level_start = level_start_u32 as usize;
    let count = level_count_u32 as usize;

    while tid < count {
        let pos = level_start + tid;
        let p_start = row_ptr[pos] as usize;
        let p_end = row_ptr[pos + 1] as usize;
        let mut sr = b_re[pos];
        let mut si = b_im[pos];
        let mut p = p_start;
        while p < p_end {
            let cpos = col_pos[p] as usize;
            let ar = val_re[p];
            let ai = val_im[p];
            let xr = x_re[cpos];
            let xi = x_im[cpos];
            sr -= ar * xr - ai * xi;
            si -= ar * xi + ai * xr;
            p += 1usize;
        }
        if comptime!(is_unit) {
            x_re[pos] = sr;
            x_im[pos] = si;
        } else {
            let dr = inv_diag_re[pos];
            let di = inv_diag_im[pos];
            x_re[pos] = sr * dr - si * di;
            x_im[pos] = sr * di + si * dr;
        }
        tid += stride;
    }
}

#[cube(launch_unchecked)]
fn gather_complex_perm_kernel<F: Float>(
    src_re: &Array<F>,
    src_im: &Array<F>,
    perm: &Array<u32>,
    dst_re: &mut Array<F>,
    dst_im: &mut Array<F>,
    n_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let p = perm[i] as usize;
        dst_re[i] = src_re[p];
        dst_im[i] = src_im[p];
    }
}

fn gather_complex_perm<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    src_re: &Handle,
    src_im: &Handle,
    perm: &Handle,
    dst_re: &Handle,
    dst_im: &Handle,
    n: usize,
) {
    if n == 0 {
        return;
    }
    let (cc, cd) = launch_config_1d(n);
    unsafe {
        gather_complex_perm_kernel::launch_unchecked::<F, R>(
            client,
            cc,
            cd,
            ArrayArg::from_raw_parts(src_re.clone(), n),
            ArrayArg::from_raw_parts(src_im.clone(), n),
            ArrayArg::from_raw_parts(perm.clone(), n),
            ArrayArg::from_raw_parts(dst_re.clone(), n),
            ArrayArg::from_raw_parts(dst_im.clone(), n),
            n as u32,
        );
    }
}

/// Level-packed coalesced complex triangular factor with precomputed reciprocal diagonals and
/// circular SMEM ring-buffer wavefront execution (zero `sync_storage()` global fences when the
/// dependency window fits in SMEM).
pub(crate) struct ComplexLevelPackedTriangular<R: Runtime, F: Float> {
    n: usize,
    nnz_off: usize,
    num_levels: usize,
    is_unit: bool,
    row_ptr: Handle,
    col_pos: Handle,
    val_re: Handle,
    val_im: Handle,
    inv_diag_re: Handle,
    inv_diag_im: Handle,
    level_offsets_dev: Handle,
    perm: Handle,
    inv_perm: Handle,
    perm_host: Vec<u32>,
    inv_perm_host: Vec<u32>,
    b_perm_re: Handle,
    b_perm_im: Handle,
    x_perm_re: Handle,
    x_perm_im: Handle,
    groups: Vec<ComplexPackedWaveGroup>,
    _marker: PhantomData<(R, F)>,
}

impl<R: Runtime, F: Float + CubeElement + num_traits::Float> ComplexLevelPackedTriangular<R, F> {
    /// Build a level-packed complex triangular factor from host CSR `(row_ptr, col_ind, values)`.
    /// Only entries in the requested triangle (`Uplo::Lower` or `Uplo::Upper`) are retained;
    /// diagonal entries are inverted once on host (`inv_diag_re`, `inv_diag_im`).
    pub(crate) fn from_host_csr(
        client: &ComputeClient<R>,
        n: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[Complex<f64>],
        uplo: Uplo,
        diag: Diag,
    ) -> Result<Self> {
        let is_lower = uplo == Uplo::Lower;
        let is_unit = diag == Diag::Unit;

        // 1. Compute DAG wavefront level per row.
        let mut row_level = vec![0usize; n];
        let mut max_level = 0usize;
        if is_lower {
            for row in 0..n {
                let mut lvl = 0usize;
                for &col_i32 in &col_ind[row_ptr[row] as usize..row_ptr[row + 1] as usize] {
                    let col = col_i32 as usize;
                    if col < row {
                        lvl = lvl.max(row_level[col] + 1);
                    }
                }
                row_level[row] = lvl;
                max_level = max_level.max(lvl);
            }
        } else {
            for row in (0..n).rev() {
                let mut lvl = 0usize;
                for &col_i32 in &col_ind[row_ptr[row] as usize..row_ptr[row + 1] as usize] {
                    let col = col_i32 as usize;
                    if col > row && col < n {
                        lvl = lvl.max(row_level[col] + 1);
                    }
                }
                row_level[row] = lvl;
                max_level = max_level.max(lvl);
            }
        }

        let num_levels = if n == 0 { 0 } else { max_level + 1 };
        let mut counts = vec![0usize; num_levels];
        for &l in &row_level {
            counts[l] += 1;
        }
        let mut level_offsets = Vec::with_capacity(num_levels + 1);
        level_offsets.push(0usize);
        for &c in &counts {
            level_offsets.push(level_offsets.last().copied().unwrap() + c);
        }

        // perm[pos] = orig_row; inv_perm[orig_row] = pos.
        let mut cursor = level_offsets[..num_levels].to_vec();
        let mut perm = vec![0u32; n];
        let mut inv_perm = vec![0u32; n];
        for (row, &lvl) in row_level.iter().enumerate() {
            let pos = cursor[lvl];
            perm[pos] = row as u32;
            inv_perm[row] = pos as u32;
            cursor[lvl] += 1;
        }

        // 2. Pack off-diagonal CSR rows in level-position order + precompute reciprocal diagonals.
        let mut p_rp = Vec::with_capacity(n + 1);
        let mut p_col = Vec::new();
        let mut p_vre = Vec::new();
        let mut p_vim = Vec::new();
        let mut inv_d_re = vec![F::one(); n];
        let mut inv_d_im = vec![F::zero(); n];
        p_rp.push(0u32);

        let mut min_dep_from = vec![usize::MAX; num_levels];
        for lvl in 0..num_levels {
            for pos in level_offsets[lvl]..level_offsets[lvl + 1] {
                let orig_row = perm[pos] as usize;
                for k in row_ptr[orig_row] as usize..row_ptr[orig_row + 1] as usize {
                    let orig_col = col_ind[k] as usize;
                    let is_off = if is_lower {
                        orig_col < orig_row
                    } else {
                        orig_col > orig_row
                    };
                    if is_off {
                        let cpos = inv_perm[orig_col] as usize;
                        min_dep_from[lvl] = min_dep_from[lvl].min(cpos);
                        p_col.push(cpos as u32);
                        let v = Complex::<F>::from_c64(values[k]);
                        p_vre.push(v.re);
                        p_vim.push(v.im);
                    } else if orig_col == orig_row && !is_unit {
                        let inv = values[k].inv();
                        let inv_f = Complex::<F>::from_c64(inv);
                        inv_d_re[pos] = inv_f.re;
                        inv_d_im[pos] = inv_f.im;
                    }
                }
                p_rp.push(p_col.len() as u32);
            }
        }

        // 3. Partition levels into FusedRing / FusedGlobal / Wide groups.
        let max_wg = max_fused_workgroup_size(client) as usize;
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let elem_bytes = core::mem::size_of::<F>();
        let fused_max_width = 1024usize;
        let max_ring_cap = if 2 * 1024 * elem_bytes <= max_smem {
            1024usize
        } else {
            512usize
        };

        let mut groups = Vec::new();
        let mut lvl = 0usize;
        while lvl < num_levels {
            let count = level_offsets[lvl + 1] - level_offsets[lvl];
            if count == 0 {
                lvl += 1;
                continue;
            }
            if count <= fused_max_width {
                let run_start = lvl;
                let mut run_max = count;
                while lvl < num_levels
                    && (level_offsets[lvl + 1] - level_offsets[lvl]) <= fused_max_width
                {
                    let w = level_offsets[lvl + 1] - level_offsets[lvl];
                    if w > run_max {
                        run_max = w;
                    }
                    lvl += 1;
                }
                if lvl - run_start >= 2 {
                    let threads = run_max
                        .next_power_of_two()
                        .clamp(WORKGROUP_SIZE as usize, max_wg)
                        as u32;
                    // Check if the entire fused run starting at level 0 fits in a circular SMEM ring.
                    let mut ring_cap_opt = None;
                    if run_start == 0 {
                        let mut max_span = 0usize;
                        for l in 0..lvl {
                            if min_dep_from[l] != usize::MAX {
                                max_span = max_span.max(level_offsets[l + 1] - min_dep_from[l]);
                            }
                        }
                        if max_span <= 512 && 2 * 512 * elem_bytes <= max_smem {
                            ring_cap_opt = Some(512usize);
                        } else if max_span <= max_ring_cap {
                            ring_cap_opt = Some(max_ring_cap);
                        }
                    }
                    if let Some(ring_cap) = ring_cap_opt {
                        groups.push(ComplexPackedWaveGroup::FusedRing {
                            lvl_start: run_start,
                            lvl_end: lvl,
                            threads,
                            ring_cap,
                        });
                    } else {
                        groups.push(ComplexPackedWaveGroup::FusedGlobal {
                            lvl_start: run_start,
                            lvl_end: lvl,
                            threads,
                        });
                    }
                } else {
                    groups.push(ComplexPackedWaveGroup::Wide {
                        start: level_offsets[run_start],
                        count: level_offsets[run_start + 1] - level_offsets[run_start],
                    });
                }
            } else {
                groups.push(ComplexPackedWaveGroup::Wide {
                    start: level_offsets[lvl],
                    count,
                });
                lvl += 1;
            }
        }

        let nnz_off = p_col.len();
        let level_offsets_u32: Vec<u32> = level_offsets.iter().map(|&v| v as u32).collect();
        let row_ptr_h = client.create_from_slice(u32::as_bytes(&p_rp));
        let col_pos_h = if nnz_off == 0 {
            client.empty(core::mem::size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&p_col))
        };
        let val_re_h = if nnz_off == 0 {
            client.empty(elem_bytes)
        } else {
            client.create_from_slice(F::as_bytes(&p_vre))
        };
        let val_im_h = if nnz_off == 0 {
            client.empty(elem_bytes)
        } else {
            client.create_from_slice(F::as_bytes(&p_vim))
        };
        let inv_diag_re_h = if n == 0 {
            client.empty(elem_bytes)
        } else {
            client.create_from_slice(F::as_bytes(&inv_d_re))
        };
        let inv_diag_im_h = if n == 0 {
            client.empty(elem_bytes)
        } else {
            client.create_from_slice(F::as_bytes(&inv_d_im))
        };
        let level_offsets_dev = client.create_from_slice(u32::as_bytes(&level_offsets_u32));
        let perm_h = if n == 0 {
            client.empty(core::mem::size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&perm))
        };
        let inv_perm_h = if n == 0 {
            client.empty(core::mem::size_of::<u32>())
        } else {
            client.create_from_slice(u32::as_bytes(&inv_perm))
        };
        let vec_bytes = n.max(1) * elem_bytes;
        let b_perm_re = client.empty(vec_bytes);
        let b_perm_im = client.empty(vec_bytes);
        let x_perm_re = client.empty(vec_bytes);
        let x_perm_im = client.empty(vec_bytes);

        Ok(Self {
            n,
            nnz_off,
            num_levels,
            is_unit,
            row_ptr: row_ptr_h,
            col_pos: col_pos_h,
            val_re: val_re_h,
            val_im: val_im_h,
            inv_diag_re: inv_diag_re_h,
            inv_diag_im: inv_diag_im_h,
            level_offsets_dev,
            perm: perm_h,
            inv_perm: inv_perm_h,
            perm_host: perm,
            inv_perm_host: inv_perm,
            b_perm_re,
            b_perm_im,
            x_perm_re,
            x_perm_im,
            groups,
            _marker: PhantomData,
        })
    }

    /// Build composed permutation `l_to_u[u_pos] = l.inv_perm[u.perm[u_pos]]` so `L^{-1}` output
    /// in L-level order maps directly into `U^{-1}` input in U-level order in 1 single gather.
    pub(crate) fn build_composed_perm(
        client: &ComputeClient<R>,
        l_packed: &Self,
        u_packed: &Self,
    ) -> Handle {
        let n = l_packed.n;
        if n == 0 {
            return client.empty(core::mem::size_of::<u32>());
        }
        let l_to_u: Vec<u32> = u_packed
            .perm_host
            .iter()
            .map(|&orig_row| l_packed.inv_perm_host[orig_row as usize])
            .collect();
        client.create_from_slice(u32::as_bytes(&l_to_u))
    }

    #[inline]
    pub(crate) fn dim(&self) -> usize {
        self.n
    }

    fn run_wavefronts(&self, client: &ComputeClient<R>) {
        let nnz_len = self.nnz_off.max(1);
        for &group in &self.groups {
            match group {
                ComplexPackedWaveGroup::FusedRing {
                    lvl_start,
                    lvl_end,
                    threads,
                    ring_cap,
                } => unsafe {
                    zsptrsv_packed_fused_ring_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        ArrayArg::from_raw_parts(self.row_ptr.clone(), self.n + 1),
                        ArrayArg::from_raw_parts(self.col_pos.clone(), nnz_len),
                        ArrayArg::from_raw_parts(self.val_re.clone(), nnz_len),
                        ArrayArg::from_raw_parts(self.val_im.clone(), nnz_len),
                        ArrayArg::from_raw_parts(self.inv_diag_re.clone(), self.n),
                        ArrayArg::from_raw_parts(self.inv_diag_im.clone(), self.n),
                        ArrayArg::from_raw_parts(
                            self.level_offsets_dev.clone(),
                            self.num_levels + 1,
                        ),
                        ArrayArg::from_raw_parts(self.b_perm_re.clone(), self.n),
                        ArrayArg::from_raw_parts(self.b_perm_im.clone(), self.n),
                        ArrayArg::from_raw_parts(self.x_perm_re.clone(), self.n),
                        ArrayArg::from_raw_parts(self.x_perm_im.clone(), self.n),
                        lvl_start as u32,
                        lvl_end as u32,
                        self.is_unit,
                        ring_cap,
                    );
                },
                ComplexPackedWaveGroup::FusedGlobal {
                    lvl_start,
                    lvl_end,
                    threads,
                } => unsafe {
                    zsptrsv_packed_fused_global_kernel::launch_unchecked::<F, R>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        ArrayArg::from_raw_parts(self.row_ptr.clone(), self.n + 1),
                        ArrayArg::from_raw_parts(self.col_pos.clone(), nnz_len),
                        ArrayArg::from_raw_parts(self.val_re.clone(), nnz_len),
                        ArrayArg::from_raw_parts(self.val_im.clone(), nnz_len),
                        ArrayArg::from_raw_parts(self.inv_diag_re.clone(), self.n),
                        ArrayArg::from_raw_parts(self.inv_diag_im.clone(), self.n),
                        ArrayArg::from_raw_parts(
                            self.level_offsets_dev.clone(),
                            self.num_levels + 1,
                        ),
                        ArrayArg::from_raw_parts(self.b_perm_re.clone(), self.n),
                        ArrayArg::from_raw_parts(self.b_perm_im.clone(), self.n),
                        ArrayArg::from_raw_parts(self.x_perm_re.clone(), self.n),
                        ArrayArg::from_raw_parts(self.x_perm_im.clone(), self.n),
                        lvl_start as u32,
                        lvl_end as u32,
                        self.is_unit,
                    );
                },
                ComplexPackedWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        zsptrsv_packed_level_kernel::launch_unchecked::<F, R>(
                            client,
                            cc,
                            cd,
                            ArrayArg::from_raw_parts(self.row_ptr.clone(), self.n + 1),
                            ArrayArg::from_raw_parts(self.col_pos.clone(), nnz_len),
                            ArrayArg::from_raw_parts(self.val_re.clone(), nnz_len),
                            ArrayArg::from_raw_parts(self.val_im.clone(), nnz_len),
                            ArrayArg::from_raw_parts(self.inv_diag_re.clone(), self.n),
                            ArrayArg::from_raw_parts(self.inv_diag_im.clone(), self.n),
                            ArrayArg::from_raw_parts(self.b_perm_re.clone(), self.n),
                            ArrayArg::from_raw_parts(self.b_perm_im.clone(), self.n),
                            ArrayArg::from_raw_parts(self.x_perm_re.clone(), self.n),
                            ArrayArg::from_raw_parts(self.x_perm_im.clone(), self.n),
                            start as u32,
                            count as u32,
                            self.is_unit,
                        );
                    }
                }
            }
        }
    }

    /// Solve `T * x = b` with zero device allocations (reuses internal permuted scratch buffers).
    #[allow(dead_code)]
    pub(crate) fn solve(
        &self,
        client: &ComputeClient<R>,
        b: &ComplexDeviceVec<R, F>,
        x: &mut ComplexDeviceVec<R, F>,
    ) {
        if self.n == 0 {
            return;
        }
        gather_complex_perm::<R, F>(
            client,
            b.re.handle(),
            b.im.handle(),
            &self.perm,
            &self.b_perm_re,
            &self.b_perm_im,
            self.n,
        );
        self.run_wavefronts(client);
        gather_complex_perm::<R, F>(
            client,
            &self.x_perm_re,
            &self.x_perm_im,
            &self.inv_perm,
            x.re.handle(),
            x.im.handle(),
            self.n,
        );
    }

    /// Solve `L U z = r` with zero device allocations and composed intermediate permutation
    /// (5 GPU launches total when both `L` and `U` fit in the SMEM ring buffer).
    pub(crate) fn solve_pair(
        l_packed: &Self,
        u_packed: &Self,
        l_to_u: &Handle,
        client: &ComputeClient<R>,
        r: &ComplexDeviceVec<R, F>,
        z: &mut ComplexDeviceVec<R, F>,
    ) {
        let n = l_packed.n;
        if n == 0 {
            return;
        }
        gather_complex_perm::<R, F>(
            client,
            r.re.handle(),
            r.im.handle(),
            &l_packed.perm,
            &l_packed.b_perm_re,
            &l_packed.b_perm_im,
            n,
        );
        l_packed.run_wavefronts(client);
        gather_complex_perm::<R, F>(
            client,
            &l_packed.x_perm_re,
            &l_packed.x_perm_im,
            l_to_u,
            &u_packed.b_perm_re,
            &u_packed.b_perm_im,
            n,
        );
        u_packed.run_wavefronts(client);
        gather_complex_perm::<R, F>(
            client,
            &u_packed.x_perm_re,
            &u_packed.x_perm_im,
            &u_packed.inv_perm,
            z.re.handle(),
            z.im.handle(),
            n,
        );
    }
}
