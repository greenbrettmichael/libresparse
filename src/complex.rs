//! First-class complex arithmetic (`Complex<f32>` / `Complex<f64>`), GPU containers,
//! Complex BLAS L1–L3 (`zdotc`, `zdotu`, `znrm2`, `zscal`, `zdscal`, `zconj`, `zaxpy`, `zaxpby`,
//! `ziamax`, `zgemv`, `ztrsv`, `zgemm`, `zherk`, `zsyrk`, `ztrsm`), and Complex Sparse Linear
//! Algebra (`zcsr_spmv`, `zcsr_spmv_op`, `zcsr_spmm`, `zcsr_sptrsv`).
//!
//! # Target Problem Domains
//!
//! Complex-valued dense and sparse linear algebra is central to frequency-domain
//! electromagnetics (time-harmonic Maxwell and Helmholtz equations with absorbing / PML
//! boundary conditions), quantum mechanics and density functional theory (Hamiltonians,
//! Green's functions), acoustic and seismic wave propagation, RF/microwave circuit
//! harmonic balance, and array signal processing.
//!
//! # Device Memory Layout (Split-Buffer SoA)
//!
//! GPU containers ([`ComplexDeviceVec`], [`ComplexDenseMatrix`], [`ComplexCsrMatrix`]) store real
//! and imaginary components in paired contiguous device buffers (`re`, `im`) using a
//! Structure-of-Arrays (SoA) layout rather than interleaved `struct { re, im }` arrays. This
//! layout:
//! - achieves portable coalesced `vec4` / `LDG.128` memory transactions across CUDA, Vulkan
//!   SPIR-V, and WebGPU WGSL without 16-byte struct alignment or padding hazards,
//! - shares a single 0-based CSR sparsity structure (`row_ptr`, `col_ind`) across both value
//!   components, halving index bandwidth and metadata storage, and
//! - routes complex BLAS Level 3 ([`zgemm`], [`zherk`], [`zsyrk`], [`ztrsm`]) directly onto the
//!   tuned real `gemm_submatrix` / `syrk_submatrix` / `gemm_tri_submatrix` engines, including
//!   Gauss 3M complex matrix multiplication for large matrices (Higham, 1992; Van Zee & Smith,
//!   2017).
//!
//! # References
//!
//! - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
//!   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
//! - Dongarra, J. J., Du Croz, J., Hammarling, S., & Hanson, R. J. (1988). *An Extended Set of
//!   FORTRAN Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 14(1), 1–17.
//! - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3 Basic
//!   Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
//! - Higham, N. J. (1992). *Stability of a Method for Multiplying Complex Matrices with Three
//!   Real Matrix Multiplications*. SIAM J. Matrix Anal. Appl. 13(3), 681–687.
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//! - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins
//!   University Press.
//! - Van Zee, F. G., & Smith, T. M. (2017). *Implementing High-Performance Complex Matrix
//!   Multiplication via the 3m and 4m Methods*. ACM Trans. Math. Softw. 44(1), Article 7.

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
use crate::radix_sort::grid_2d_for_blocks;
use crate::sptrsv::{CsrTriangularAnalysis, WavefrontGroup};
use crate::symbolic::validate_rect_csr_pattern;
use crate::types::{
    DeviceScalar, DeviceVec, WORKGROUP_SIZE, hash_csr_pattern, launch_config_1d,
    max_fused_workgroup_size, next_pattern_id, plane_reduction_dim,
};

// ============================================================================
// Core Complex<F> scalar type and ComplexOp descriptor
// ============================================================================

/// Host-side complex scalar `z = re + i·im` with C-compatible interleaved layout (`#[repr(C)]`).
///
/// Used for passing scalar multipliers (`alpha`, `beta`), retrieving reductions (`zdotc`, `zdotu`),
/// and staging host-side dense/sparse entries before uploading them into split-buffer SoA GPU
/// containers ([`ComplexDeviceVec`], [`ComplexDenseMatrix`], [`ComplexCsrMatrix`]). Common in
/// frequency-domain electromagnetics (Maxwell/Helmholtz), quantum mechanics/DFT, acoustic/seismic
/// wave propagation, RF/circuit harmonic balance, and signal processing.
///
/// Division (`Div`) and multiplicative inversion ([`Self::inv`]) use Smith's rescaled formula to
/// avoid intermediate overflow/underflow near the floating-point exponent limits.
///
/// # References
///
/// - Smith, R. L. (1962). *Algorithm 116: Complex Division*. Commun. ACM 5(8), 435.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex<F> {
    /// Real component `Re(z)`.
    pub re: F,
    /// Imaginary component `Im(z)`.
    pub im: F,
}

/// Single-precision complex scalar (`Complex<f32>`), matching BLAS `C`-prefix routines (`cdotc`,
/// `cgemm`, `cpotrf`, etc.).
///
/// Suitable for bandwidth-bound GPU workloads (e.g., single-precision signal processing, acoustic
/// wavefield modeling, or mixed-precision preconditioners) where 32-bit IEEE 754 precision
/// suffices.
pub type Complex32 = Complex<f32>;

/// Double-precision complex scalar (`Complex<f64>`), matching BLAS `Z`-prefix routines (`zdotc`,
/// `zgemm`, `zpotrf`, etc.).
///
/// Recommended default for scientific and engineering solvers (frequency-domain FEM/BEM
/// electromagnetics, quantum DFT Hamiltonians, RF harmonic balance, and stiff Helmholtz systems)
/// requiring full 53-bit significand accuracy.
pub type Complex64 = Complex<f64>;

impl<F> Complex<F> {
    /// Construct a new complex scalar `z = re + i·im`.
    ///
    /// # Parameters
    /// - `re`: Real component `Re(z)`.
    /// - `im`: Imaginary component `Im(z)`.
    ///
    /// # Returns
    /// A [`Complex`] value with components `(re, im)`.
    #[inline]
    pub const fn new(re: F, im: F) -> Self {
        Self { re, im }
    }
}

impl<F: num_traits::Float> Complex<F> {
    /// Construct a purely real complex scalar `z = re + 0i`.
    ///
    /// # Parameters
    /// - `re`: Real component `Re(z)`.
    ///
    /// # Returns
    /// A [`Complex`] value with `im = 0`.
    #[inline]
    pub fn from_real(re: F) -> Self {
        Self { re, im: F::zero() }
    }

    /// Additive identity `0 + 0i`.
    ///
    /// # Returns
    /// The complex zero `Complex::new(0, 0)`.
    #[inline]
    pub fn zero() -> Self {
        Self {
            re: F::zero(),
            im: F::zero(),
        }
    }

    /// Multiplicative identity `1 + 0i`.
    ///
    /// # Returns
    /// The complex unit `Complex::new(1, 0)`.
    #[inline]
    pub fn one() -> Self {
        Self {
            re: F::one(),
            im: F::zero(),
        }
    }

    /// Imaginary unit `i = 0 + 1i` satisfying `i² = -1`.
    ///
    /// # Returns
    /// The imaginary unit `Complex::new(0, 1)`.
    #[inline]
    pub fn i() -> Self {
        Self {
            re: F::zero(),
            im: F::one(),
        }
    }

    /// Complex conjugate `z̄ = re - i·im`.
    ///
    /// # Returns
    /// The complex conjugate with negated imaginary part.
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus `|z|² = re² + im²`.
    ///
    /// Avoids the square root of [`Self::norm`] when only relative magnitudes or squared norms are
    /// needed; note that very large or very small components may overflow/underflow `F`.
    ///
    /// # Returns
    /// Real scalar `re² + im²`.
    #[inline]
    pub fn norm_sqr(self) -> F {
        self.re * self.re + self.im * self.im
    }

    /// Euclidean modulus `|z| = √(re² + im²)`, computed in an overflow-safe manner via `hypot`.
    ///
    /// # Returns
    /// Non-negative real scalar `|z|`.
    #[inline]
    pub fn norm(self) -> F {
        self.re.hypot(self.im)
    }

    /// Multiplicative inverse `1 / z = z̄ / |z|²` using Smith's scaling formula to avoid
    /// intermediate overflow or underflow.
    ///
    /// When `|re| >= |im|`, writes `r = im / re` and `denom = re + im·r`, returning
    /// `(1 / denom) - i·(r / denom)`; otherwise scales by `r = re / im`.
    ///
    /// # Returns
    /// Complex scalar `1 / z`. If `z == 0`, IEEE 754 `NaN`/`Inf` semantics apply.
    ///
    /// # References
    /// - Smith, R. L. (1962). *Algorithm 116: Complex Division*. Commun. ACM 5(8), 435.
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

    /// Returns `true` if both real and imaginary components are finite (neither `NaN` nor `±Inf`).
    ///
    /// # Returns
    /// `true` iff `self.re.is_finite() && self.im.is_finite()`.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Convert this complex scalar to double precision (`Complex<f64>`).
    ///
    /// # Returns
    /// `Complex<f64>` with components converted via `to_f64()` (falling back to `0.0` if
    /// unrepresentable).
    #[inline]
    pub fn to_c64(self) -> Complex<f64> {
        Complex::new(
            self.re.to_f64().unwrap_or(0.0),
            self.im.to_f64().unwrap_or(0.0),
        )
    }

    /// Convert from double precision (`Complex<f64>`) into `Complex<F>`.
    ///
    /// # Parameters
    /// - `z`: Source `Complex<f64>` scalar.
    ///
    /// # Returns
    /// `Complex<F>` with components cast to `F` (falling back to `0` if unrepresentable).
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

/// Complex matrix transposition / conjugation specifier (matching BLAS `CBLAS_TRANSPOSE` and
/// cuBLAS `cublasOperation_t`).
///
/// Crucially distinguishes between the unconjugated transpose `Aᵀ` ([`ComplexOp::Trans`]) and
/// the Hermitian conjugate transpose `Aᴴ = Āᵀ` ([`ComplexOp::ConjTrans`]):
/// - **Hermitian operators** (`A = Aᴴ`, e.g., quantum Hamiltonians, covariance matrices, lossless
///   modal analysis) pair with `ConjTrans` (used by [`zherk`], Hermitian Cholesky, and unitary QR).
/// - **Complex-symmetric operators** (`A = Aᵀ ≠ Aᴴ`, e.g., frequency-domain Helmholtz, Maxwell
///   with PML / lossy dielectrics, RF/circuit impedance matrices) pair with `Trans` (used by
///   [`zsyrk`] and complex-symmetric solvers).
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3 Basic
///   Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComplexOp {
    /// Use the matrix as-is (`op(A) = A`).
    NoTrans,
    /// Use the unconjugated transpose (`op(A) = Aᵀ`, where `(Aᵀ)[i, j] = A[j, i]`).
    ///
    /// Appropriate for complex-symmetric bilinear forms (`xᵀ A y`), [`zsyrk`], and transposed
    /// solves where entries must not be conjugated.
    Trans,
    /// Use the Hermitian conjugate transpose (`op(A) = Aᴴ = Āᵀ`, where `(Aᴴ)[i, j] = conj(A[j, i])`).
    ///
    /// Appropriate for Hermitian inner products (`xᴴ A y`), [`zherk`], adjoint operators, and
    /// unitary transformations (`Qᴴ Q = I`).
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

/// Symmetry structure selector for complex symmetric / Hermitian sparse factorizations (`L D L*`).
///
/// Distinguishes between Hermitian indefinite matrices (`A = Aᴴ`) and non-Hermitian
/// complex-symmetric matrices (`A = Aᵀ ≠ Aᴴ`), which require different pivoting, diagonal block
/// structures, and triangular solve transposes. For general unsymmetric complex matrices, use
/// complex LU (`zgetrf` / sparse complex LU) or non-symmetric Krylov solvers (`zgmres_solve`,
/// `zbicgstab_solve`).
///
/// # References
/// - Bunch, J. R., & Kaufman, L. (1977). *Some Stable Methods for Calculating Inertia and Solving
///   Symmetric Linear Systems*. Math. Comp. 31(137), 163–179.
/// - Duff, I. S., & Pralet, S. (2005). *Strategies for Scaling and Pivoting for Sparse Symmetric
///   Indefinite Problems*. SIAM J. Matrix Anal. Appl. 27(2), 313–340.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComplexSymmetry {
    /// Hermitian matrix (`A = Aᴴ`): factors `P A Pᵀ = L D Lᴴ` using conjugate-transposed `Lᴴ`,
    /// real `1×1` or Hermitian `2×2` diagonal pivots, and yields exact real eigenvalue
    /// [`crate::Inertia`] (`n_pos`, `n_neg`, `n_zero`).
    Hermitian,
    /// Complex-symmetric matrix (`A = Aᵀ ≠ Aᴴ`, ubiquitous in frequency-domain Helmholtz,
    /// time-harmonic Maxwell with PML/loss, acoustic scattering, and RF/circuit harmonic balance):
    /// factors `P A Pᵀ = L D Lᵀ` with unconjugated `Lᵀ` and complex `1×1` or complex-symmetric
    /// `2×2` pivots.
    Symmetric,
}

// ============================================================================
// GPU Containers: ComplexDeviceVec, ComplexDenseMatrix, ComplexCsrMatrix
// ============================================================================

/// Complex vector residing in GPU memory using a split-buffer Structure-of-Arrays (SoA)
/// `(re, im)` layout.
///
/// Stores real components in `re: DeviceVec<R, F>` and imaginary components in
/// `im: DeviceVec<R, F>` of identical length. Compared with interleaved AoS arrays, split-SoA:
/// - guarantees coalesced scalar and vector (`vec4` / `LDG.128`) memory transactions across CUDA,
///   Vulkan SPIR-V, and WebGPU WGSL without struct alignment pitfalls,
/// - allows in-place complex conjugation ([`zconj`]) to touch only the imaginary buffer, and
/// - lets real-valued views (`re()`, `im()`) interoperate directly with real GPU routines.
///
/// Used across all complex BLAS L1–L2 routines, sparse matrix-vector products, dense direct
/// solves, and complex Krylov solvers (`zpcg_solve`, `zcocg_solve`, `zcsym_solve`, `zgmres_solve`,
/// `zbicgstab_solve`, `zminres_solve`).
pub struct ComplexDeviceVec<F: Float> {
    pub(crate) re: DeviceVec<F>,
    pub(crate) im: DeviceVec<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexDeviceVec<F> {
    /// Upload an interleaved host slice `&[Complex<F>]` into split-buffer SoA GPU storage.
    ///
    /// De-interleaves `data` on the host into contiguous `re` and `im` vectors and transfers both
    /// buffers to the device.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `data`: Host slice of complex elements `z[i] = re[i] + i·im[i]`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexDeviceVec`] of length `data.len()`.
    pub fn from_slice(client: &Client, data: &[Complex<F>]) -> Self {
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

    /// Upload separate real and imaginary host slices of equal length into split-SoA GPU buffers.
    ///
    /// Avoids host de-interleaving when real and imaginary components are already stored
    /// separately.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `re`: Host slice of real components.
    /// - `im`: Host slice of imaginary components; must satisfy `im.len() == re.len()`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexDeviceVec`] of length `re.len()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `re.len() != im.len()`.
    pub fn from_real_imag(client: &Client, re: &[F], im: &[F]) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_real_imag")?;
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

    /// Construct a [`ComplexDeviceVec`] with zero copies from existing real and imaginary
    /// [`DeviceVec`] buffers of equal length.
    ///
    /// # Parameters
    /// - `re`: Device vector holding the real components.
    /// - `im`: Device vector holding the imaginary components; must satisfy `im.len() == re.len()`.
    ///
    /// # Returns
    /// A [`ComplexDeviceVec`] owning `re` and `im`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `re.len() != im.len()`.
    pub fn from_parts(re: DeviceVec<F>, im: DeviceVec<F>) -> Result<Self> {
        if re.len() != im.len() {
            return Err(LibreSparseError::DimensionMismatch {
                context: "ComplexDeviceVec::from_parts",
                expected: re.len(),
                actual: im.len(),
            });
        }
        Ok(Self { re, im })
    }

    /// Allocate a zero-initialized complex vector (`0 + 0i`) of length `len` on the device.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `len`: Number of complex elements to allocate.
    ///
    /// # Returns
    /// A zero-filled [`ComplexDeviceVec`] of length `len`.
    pub fn zeros(client: &Client, len: usize) -> Self {
        Self {
            re: DeviceVec::zeros(client, len),
            im: DeviceVec::zeros(client, len),
        }
    }

    /// Allocate an uninitialized complex vector of length `len` on the device.
    ///
    /// Contents are undefined until overwritten by a kernel or copy; useful for output/scratch
    /// buffers in iterative and direct solvers to avoid redundant zero-fills.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `len`: Number of complex elements to allocate.
    ///
    /// # Returns
    /// An uninitialized [`ComplexDeviceVec`] of length `len`.
    pub fn uninit(client: &Client, len: usize) -> Self {
        Self {
            re: DeviceVec::uninit(client, len),
            im: DeviceVec::uninit(client, len),
        }
    }

    /// Number of complex elements stored in the vector.
    ///
    /// # Returns
    /// Element count `n` (identical for both `re` and `im` buffers).
    #[inline]
    pub fn len(&self) -> usize {
        self.re.len()
    }

    /// Returns `true` if the vector contains zero complex elements.
    ///
    /// # Returns
    /// `true` iff `self.len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.re.is_empty()
    }

    /// Shared reference to the underlying real component [`DeviceVec`].
    ///
    /// # Returns
    /// `&DeviceVec<R, F>` containing `Re(x)`.
    #[inline]
    pub fn re(&self) -> &DeviceVec<F> {
        &self.re
    }

    /// Shared reference to the underlying imaginary component [`DeviceVec`].
    ///
    /// # Returns
    /// `&DeviceVec<R, F>` containing `Im(x)`.
    #[inline]
    pub fn im(&self) -> &DeviceVec<F> {
        &self.im
    }

    /// Mutable reference to the underlying real component [`DeviceVec`].
    ///
    /// # Returns
    /// `&mut DeviceVec<R, F>` containing `Re(x)`.
    #[inline]
    pub fn re_mut(&mut self) -> &mut DeviceVec<F> {
        &mut self.re
    }

    /// Mutable reference to the underlying imaginary component [`DeviceVec`].
    ///
    /// # Returns
    /// `&mut DeviceVec<R, F>` containing `Im(x)`.
    #[inline]
    pub fn im_mut(&mut self) -> &mut DeviceVec<F> {
        &mut self.im
    }

    /// Simultaneous mutable borrows of both `(re, im)` component buffers.
    ///
    /// # Returns
    /// Tuple `(&mut DeviceVec<R, F>, &mut DeviceVec<R, F>)` referencing `(Re(x), Im(x))`.
    #[inline]
    pub fn parts_mut(&mut self) -> (&mut DeviceVec<F>, &mut DeviceVec<F>) {
        (&mut self.re, &mut self.im)
    }

    /// Download the complex vector to host memory as an interleaved `Vec<Complex<F>>`.
    ///
    /// Synchronizes with the device to read both `re` and `im` buffers and zips them into
    /// interleaved [`Complex`] values.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// Host `Vec<Complex<F>>` of length `self.len()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading either device buffer fails.
    pub fn to_vec(&self, client: &Client) -> Result<Vec<Complex<F>>> {
        crate::context::require_float_support::<F>(client, "to_vec")?;
        let re = self.re.to_vec(client)?;
        let im = self.im.to_vec(client)?;
        Ok(re
            .into_iter()
            .zip(im)
            .map(|(r, i)| Complex::new(r, i))
            .collect())
    }

    /// Download the complex vector to host memory as separate `(re, im)` vectors.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// Tuple `(Vec<F>, Vec<F>)` containing `(Re(x), Im(x))`, each of length `self.len()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading either device buffer fails.
    pub fn to_real_imag(&self, client: &Client) -> Result<(Vec<F>, Vec<F>)> {
        crate::context::require_float_support::<F>(client, "to_real_imag")?;
        Ok((self.re.to_vec(client)?, self.im.to_vec(client)?))
    }

    /// Copy `src` into `self` on the device without host synchronization.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `src`: Source complex vector of the same length as `self`.
    ///
    /// # Returns
    /// `Ok(())` on success; `self` is overwritten in place.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `src.len() != self.len()`.
    pub fn copy_from(&mut self, client: &Client, src: &Self) -> Result<()> {
        crate::context::require_float_support::<F>(client, "copy_from")?;
        self.re.copy_from(client, &src.re)?;
        self.im.copy_from(client, &src.im)
    }

    /// Allocate a new [`ComplexDeviceVec`] and perform a deep device-to-device copy of `self`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexDeviceVec`] containing an independent device copy of `self`.
    ///
    /// # Errors
    /// - Propagates any error from [`Self::copy_from`].
    pub fn clone_device(&self, client: &Client) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "clone_device")?;
        let mut out = Self::uninit(client, self.len());
        out.copy_from(client, self)?;
        Ok(out)
    }

    /// Overwrite all entries of `self` with `0 + 0i` on the device in place.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    pub fn fill_zero(&mut self, client: &Client) {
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

/// Column-major dense complex matrix residing in GPU memory using a split-buffer
/// Structure-of-Arrays (SoA) `(re, im)` layout.
///
/// Entry `(r, c)` is stored at offset `r + c * ld` in both `re` and `im` (`DenseMatrix<R, F>`),
/// matching Fortran / BLAS / LAPACK column-major storage conventions. Both underlying buffers are
/// guaranteed to share identical dimensions `(nrows, ncols)` and leading dimension `ld >= nrows`.
///
/// Storing real and imaginary matrices separately allows complex BLAS-3 ([`zgemm`], [`zherk`],
/// [`zsyrk`], [`ztrsm`]) and complex dense factorizations (`zpotrf`, `zgetrf`, `zgeqrf`) to
/// achieve portable coalesced memory accesses across CUDA, Vulkan SPIR-V, and WebGPU WGSL while
/// delegating compute-bound tiles directly to the tuned real GEMM / SYRK kernels (including 3M
/// Gauss complex multiplication). Used in dense boundary-element (BEM) electromagnetics, dense
/// frontal matrices in multifrontal sparse solvers, quantum Hamiltonian diagonalization, and
/// multi-RHS Krylov / direct solves.
pub struct ComplexDenseMatrix<F: Float> {
    pub(crate) re: DenseMatrix<F>,
    pub(crate) im: DenseMatrix<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexDenseMatrix<F> {
    /// Upload a column-major interleaved host slice `&[Complex<F>]` into split-SoA GPU buffers.
    ///
    /// Entry `(r, c)` is read from `data[r + c * nrows]`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `data`: Column-major host slice of length `nrows * ncols`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexDenseMatrix`] of shape `(nrows, ncols)` with `ld == nrows`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_col_major(
        client: &Client,
        nrows: usize,
        ncols: usize,
        data: &[Complex<F>],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_col_major")?;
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

    /// Upload a row-major interleaved host slice `&[Complex<F>]`, transposing to column-major
    /// split-SoA storage on the host before uploading.
    ///
    /// Entry `(r, c)` is read from `data[r * ncols + c]`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `data`: Row-major host slice of length `nrows * ncols`.
    ///
    /// # Returns
    /// A newly allocated column-major [`ComplexDenseMatrix`] of shape `(nrows, ncols)`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `data.len() != nrows * ncols`.
    pub fn from_row_major(
        client: &Client,
        nrows: usize,
        ncols: usize,
        data: &[Complex<F>],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_row_major")?;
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

    /// Upload separate column-major real and imaginary host slices directly into split-SoA GPU
    /// buffers without host de-interleaving.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `re`: Column-major real entries of length `nrows * ncols`.
    /// - `im`: Column-major imaginary entries of length `nrows * ncols`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexDenseMatrix`] of shape `(nrows, ncols)`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if either `re.len()` or `im.len()` differs from
    ///   `nrows * ncols`.
    pub fn from_real_imag_col_major(
        client: &Client,
        nrows: usize,
        ncols: usize,
        re: &[F],
        im: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_real_imag_col_major")?;
        Ok(Self {
            re: DenseMatrix::from_col_major(client, nrows, ncols, re)?,
            im: DenseMatrix::from_col_major(client, nrows, ncols, im)?,
        })
    }

    /// Construct a [`ComplexDenseMatrix`] with zero copies from existing real and imaginary
    /// [`DenseMatrix`] buffers sharing identical shape and leading dimension.
    ///
    /// # Parameters
    /// - `re`: Column-major device matrix storing `Re(A)`.
    /// - `im`: Column-major device matrix storing `Im(A)`; must have identical `nrows`, `ncols`,
    ///   and `ld` as `re`.
    ///
    /// # Returns
    /// A [`ComplexDenseMatrix`] owning `re` and `im`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidMatrix`] if `re` and `im` differ in `nrows()`, `ncols()`, or
    ///   `ld()`.
    pub fn from_parts(re: DenseMatrix<F>, im: DenseMatrix<F>) -> Result<Self> {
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

    /// Allocate a zero-initialized (`0 + 0i`) `nrows × ncols` complex matrix on the device.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of rows.
    /// - `ncols`: Number of columns.
    ///
    /// # Returns
    /// A zero-filled column-major [`ComplexDenseMatrix`].
    pub fn zeros(client: &Client, nrows: usize, ncols: usize) -> Self {
        Self {
            re: DenseMatrix::zeros(client, nrows, ncols),
            im: DenseMatrix::zeros(client, nrows, ncols),
        }
    }

    /// Allocate an `n × n` complex identity matrix (`I` with `1 + 0i` on the diagonal and `0 + 0i`
    /// elsewhere) on the device.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `n`: Matrix order (`nrows == ncols == n`).
    ///
    /// # Returns
    /// A column-major `n × n` identity [`ComplexDenseMatrix`].
    pub fn identity(client: &Client, n: usize) -> Self {
        Self {
            re: DenseMatrix::identity(client, n),
            im: DenseMatrix::zeros(client, n, n),
        }
    }

    /// Allocate an uninitialized `nrows × ncols` complex matrix on the device.
    ///
    /// Contents are undefined until overwritten by a kernel or copy; avoids redundant zero-fills
    /// when allocating output matrices for [`zgemm`] (`beta = 0`) or workspace buffers.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of rows.
    /// - `ncols`: Number of columns.
    ///
    /// # Returns
    /// An uninitialized column-major [`ComplexDenseMatrix`].
    pub fn uninit(client: &Client, nrows: usize, ncols: usize) -> Self {
        Self {
            re: DenseMatrix::uninit(client, nrows, ncols),
            im: DenseMatrix::uninit(client, nrows, ncols),
        }
    }

    /// Number of rows `m`.
    ///
    /// # Returns
    /// Row count `nrows`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.re.nrows()
    }

    /// Number of columns `n`.
    ///
    /// # Returns
    /// Column count `ncols`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.re.ncols()
    }

    /// Column-major leading dimension `ld` (stride between adjacent columns, `ld >= nrows`).
    ///
    /// # Returns
    /// Leading dimension in elements.
    #[inline]
    pub fn ld(&self) -> usize {
        self.re.ld()
    }

    /// Shared reference to the underlying real component [`DenseMatrix`].
    ///
    /// # Returns
    /// `&DenseMatrix<R, F>` containing `Re(A)`.
    #[inline]
    pub fn re(&self) -> &DenseMatrix<F> {
        &self.re
    }

    /// Shared reference to the underlying imaginary component [`DenseMatrix`].
    ///
    /// # Returns
    /// `&DenseMatrix<R, F>` containing `Im(A)`.
    #[inline]
    pub fn im(&self) -> &DenseMatrix<F> {
        &self.im
    }

    /// Mutable reference to the underlying real component [`DenseMatrix`].
    ///
    /// # Returns
    /// `&mut DenseMatrix<R, F>` containing `Re(A)`.
    #[inline]
    pub fn re_mut(&mut self) -> &mut DenseMatrix<F> {
        &mut self.re
    }

    /// Mutable reference to the underlying imaginary component [`DenseMatrix`].
    ///
    /// # Returns
    /// `&mut DenseMatrix<R, F>` containing `Im(A)`.
    #[inline]
    pub fn im_mut(&mut self) -> &mut DenseMatrix<F> {
        &mut self.im
    }

    /// Simultaneous mutable borrows of both `(re, im)` component matrices.
    ///
    /// # Returns
    /// Tuple `(&mut DenseMatrix<R, F>, &mut DenseMatrix<R, F>)` referencing `(Re(A), Im(A))`.
    #[inline]
    pub fn parts_mut(&mut self) -> (&mut DenseMatrix<F>, &mut DenseMatrix<F>) {
        (&mut self.re, &mut self.im)
    }

    /// Download the matrix to host memory as a column-major interleaved `Vec<Complex<F>>`.
    ///
    /// Entry `(r, c)` is placed at index `r + c * self.nrows()`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// Host `Vec<Complex<F>>` of length `self.nrows() * self.ncols()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading either device buffer fails.
    pub fn to_col_major(&self, client: &Client) -> Result<Vec<Complex<F>>> {
        crate::context::require_float_support::<F>(client, "to_col_major")?;
        let re = self.re.to_col_major_vec(client)?;
        let im = self.im.to_col_major_vec(client)?;
        Ok(re
            .into_iter()
            .zip(im)
            .map(|(r, i)| Complex::new(r, i))
            .collect())
    }

    /// Download the matrix to host memory as a row-major interleaved `Vec<Complex<F>>`.
    ///
    /// Entry `(r, c)` is placed at index `r * self.ncols() + c`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// Host `Vec<Complex<F>>` of length `self.nrows() * self.ncols()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading either device buffer fails.
    pub fn to_row_major(&self, client: &Client) -> Result<Vec<Complex<F>>> {
        crate::context::require_float_support::<F>(client, "to_row_major")?;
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

    /// Copy `src` into `self` on the device without host synchronization.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `src`: Source complex matrix with the same shape `(nrows, ncols)` as `self`.
    ///
    /// # Returns
    /// `Ok(())` on success; `self` is overwritten in place.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `src` and `self` have different dimensions.
    pub fn copy_from(&mut self, client: &Client, src: &Self) -> Result<()> {
        crate::context::require_float_support::<F>(client, "copy_from")?;
        self.re.copy_from(client, &src.re)?;
        self.im.copy_from(client, &src.im)
    }

    /// Allocate a new [`ComplexDenseMatrix`] and perform a deep device-to-device copy of `self`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexDenseMatrix`] containing an independent copy of `self`.
    ///
    /// # Errors
    /// - Propagates any error from [`Self::copy_from`].
    pub fn clone_device(&self, client: &Client) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "clone_device")?;
        let mut out = Self::uninit(client, self.nrows(), self.ncols());
        out.copy_from(client, self)?;
        Ok(out)
    }

    /// Copy column `col` of `self` into a [`ComplexDeviceVec`] on the device.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `col`: 0-based column index (`col < self.ncols()`).
    /// - `dst`: Destination complex vector of length `self.nrows()`, overwritten in place.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `col >= self.ncols()` or
    ///   `dst.len() != self.nrows()`.
    pub fn copy_col_to_vec(
        &self,
        client: &Client,
        col: usize,
        dst: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "copy_col_to_vec")?;
        self.re.copy_col_to_vec(client, col, &mut dst.re)?;
        self.im.copy_col_to_vec(client, col, &mut dst.im)
    }

    /// Copy a [`ComplexDeviceVec`] into column `col` of `self` on the device.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `col`: 0-based column index (`col < self.ncols()`).
    /// - `src`: Source complex vector of length `self.nrows()`.
    ///
    /// # Returns
    /// `Ok(())` on success; column `col` of `self` is overwritten in place.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `col >= self.ncols()` or
    ///   `src.len() != self.nrows()`.
    pub fn copy_vec_to_col(
        &mut self,
        client: &Client,
        col: usize,
        src: &ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "copy_vec_to_col")?;
        self.re.copy_vec_to_col(client, col, &src.re)?;
        self.im.copy_vec_to_col(client, col, &src.im)
    }

    #[inline]
    pub(crate) fn raw_bufs(&self) -> (RawBuf<'_>, RawBuf<'_>) {
        (self.re.raw_buf(), self.im.raw_buf())
    }
}

/// Host-downloaded compressed sparse complex matrix `(major_ptr, minor_ind, values)`.
pub type ComplexSparseHost<F, I = i32> = (Vec<I>, Vec<I>, Vec<Complex<F>>);

/// Host-downloaded split real/imaginary CSR complex matrix `(row_ptr, col_ind, val_re, val_im)`.
pub type ComplexSparseRealImagHost<F> = (Vec<i32>, Vec<i32>, Vec<F>, Vec<F>);

/// 0-based Compressed Sparse Row (CSR) complex matrix residing in GPU memory in split-buffer SoA
/// layout.
///
/// Shares a single validated 0-based sparsity structure (`row_ptr` of length `nrows + 1`,
/// `col_ind` of length `nnz`) across two contiguous device value buffers (`val_re` and `val_im`,
/// each of length `nnz`). Storing real and imaginary entries separately:
/// - eliminates struct-alignment and padding overhead across CUDA, Vulkan SPIR-V, and WebGPU WGSL,
/// - halves sparsity index memory and bandwidth relative to maintaining separate real/imaginary
///   CSR matrices, and
/// - enables fast in-place numeric updates ([`Self::update_values`]) for frequency sweeps and
///   nonlinear Newton / harmonic-balance iterations where the sparsity pattern is fixed.
///
/// Designed for large sparse complex systems arising in FEM/FDTD frequency-domain electromagnetics
/// (Maxwell/Helmholtz), acoustic/seismic wave modeling, quantum transport / DFT, and RF circuit
/// simulation. Implements [`ComplexLinearOperator`] for direct use with complex Krylov solvers
/// (`zpcg_solve`, `zcocg_solve`, `zcsym_solve`, `zgmres_solve`, `zbicgstab_solve`,
/// `zminres_solve`).
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), Ch. 3. SIAM.
pub struct ComplexCsrMatrix<F: Float> {
    nrows: usize,
    ncols: usize,
    nnz: usize,
    pattern_id: u64,
    row_ptr: Handle,
    col_ind: Handle,
    val_re: Handle,
    val_im: Handle,
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexCsrMatrix<F> {
    /// Construct a device-resident [`ComplexCsrMatrix`] from validated 0-based CSR index arrays
    /// and an interleaved `&[Complex<F>]` value slice.
    ///
    /// De-interleaves `values` on the host into split `(val_re, val_im)` buffers before uploading.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: 0-based CSR row offsets of length `nrows + 1` (monotonically non-decreasing,
    ///   `row_ptr[0] == 0`, `row_ptr[nrows] == col_ind.len()`).
    /// - `col_ind`: 0-based column indices of length `nnz` (`0 <= col_ind[k] < ncols`, strictly
    ///   increasing / sorted within each row if required by downstream triangular/direct routines).
    /// - `values`: Interleaved complex nonzero values of length `col_ind.len()`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexCsrMatrix`] on device with a unique `pattern_id`.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if CSR pattern validation fails or
    ///   `values.len() != col_ind.len()`.
    pub fn from_csr(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr")?;
        let mut re = Vec::with_capacity(values.len());
        let mut im = Vec::with_capacity(values.len());
        for &z in values {
            re.push(z.re);
            im.push(z.im);
        }
        Self::from_csr_real_imag(client, nrows, ncols, row_ptr, col_ind, &re, &im)
    }

    /// Alias for [`Self::from_csr`], matching [`crate::CsrMatrix::from_host`].
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: 0-based CSR row pointers of length `nrows + 1`.
    /// - `col_ind`: 0-based CSR column indices of length `nnz`.
    /// - `values`: Interleaved complex nonzero values of length `nnz`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexCsrMatrix`] on device.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if the CSR structure or value length is invalid.
    #[inline]
    pub fn from_host(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        values: &[Complex<F>],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_host")?;
        Self::from_csr(client, nrows, ncols, row_ptr, col_ind, values)
    }

    /// Construct a device-resident [`ComplexCsrMatrix`] from validated 0-based CSR index arrays
    /// and separate real and imaginary value slices.
    ///
    /// Uploads `row_ptr`, `col_ind`, `val_re`, and `val_im` directly to device memory without
    /// host de-interleaving.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `row_ptr`: 0-based CSR row pointers of length `nrows + 1`.
    /// - `col_ind`: 0-based CSR column indices of length `nnz`.
    /// - `val_re`: Real components of the nonzeros, length `nnz`.
    /// - `val_im`: Imaginary components of the nonzeros, length `nnz`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexCsrMatrix`] on device.
    ///
    /// # Errors
    /// - [`LibreSparseError::InvalidCsr`] if `row_ptr`/`col_ind` fail rectangular CSR validation
    ///   or if `val_re.len() != nnz` or `val_im.len() != nnz`.
    pub fn from_csr_real_imag(
        client: &Client,
        nrows: usize,
        ncols: usize,
        row_ptr: &[i32],
        col_ind: &[i32],
        val_re: &[F],
        val_im: &[F],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_csr_real_imag")?;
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

    /// Construct a canonical 0-based sorted [`ComplexCsrMatrix`] from COO triplets
    /// `(rows[k], cols[k], vals[k])`.
    ///
    /// Sorts entries lexicographically by `(row, col)`, sums duplicate `(row, col)` entries
    /// (standard FEM/BEM element assembly semantics), compresses into 0-based CSR arrays, and
    /// uploads split real/imaginary buffers to the GPU.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `rows`: 0-based row indices of the triplets.
    /// - `cols`: 0-based column indices of the triplets; must have the same length as `rows`.
    /// - `vals`: Complex values corresponding to each `(rows[k], cols[k])` entry; must have the
    ///   same length as `rows`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexCsrMatrix`] with strictly sorted unique column indices per row.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `rows`, `cols`, and `vals` do not all have the
    ///   same length.
    /// - [`LibreSparseError::InvalidCsr`] if any triplet satisfies `rows[i] >= nrows` or
    ///   `cols[i] >= ncols`.
    pub fn from_triplets(
        client: &Client,
        nrows: usize,
        ncols: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[Complex<F>],
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_triplets")?;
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

    /// Number of rows `m` in the sparse matrix.
    ///
    /// # Returns
    /// Row count `nrows`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` in the sparse matrix.
    ///
    /// # Returns
    /// Column count `ncols`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Number of explicitly stored nonzero entries (`nnz`).
    ///
    /// # Returns
    /// Length of `col_ind`, `val_re`, and `val_im`.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.nnz
    }

    /// Opaque structural identifier associated with this matrix's CSR sparsity pattern.
    ///
    /// Preserved across [`Self::update_values`] calls so symbolic analyses (such as
    /// [`CsrTriangularAnalysis`] or symbolic sparse direct factorizations) can verify pattern
    /// compatibility without downloading `row_ptr`/`col_ind` from the device.
    ///
    /// # Returns
    /// 64-bit structural pattern identifier.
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
    pub(crate) fn row_ptr_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.row_ptr.clone(), self.nrows + 1) }
    }

    #[inline]
    pub(crate) fn col_ind_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.col_ind.clone(), self.nnz.max(1)) }
    }

    #[inline]
    pub(crate) fn val_re_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.val_re.clone(), self.nnz.max(1)) }
    }

    #[inline]
    pub(crate) fn val_im_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.val_im.clone(), self.nnz.max(1)) }
    }

    /// Download the 0-based CSR index structure `(row_ptr, col_ind)` to host memory without
    /// transferring the numerical values.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// Tuple `(row_ptr, col_ind)` where `row_ptr.len() == self.nrows() + 1` and
    /// `col_ind.len() == self.nnz()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading `row_ptr` or `col_ind` from the GPU fails.
    pub fn pattern_to_host(&self, client: &Client) -> Result<(Vec<i32>, Vec<i32>)> {
        crate::context::require_float_support::<F>(client, "pattern_to_host")?;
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

    /// Download the complete CSR representation `(row_ptr, col_ind, val_re, val_im)` to host
    /// memory in split real/imaginary arrays.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// Tuple `(row_ptr, col_ind, val_re, val_im)` with `row_ptr.len() == self.nrows() + 1` and
    /// `col_ind.len() == val_re.len() == val_im.len() == self.nnz()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading any device buffer fails.
    pub fn to_host_real_imag(&self, client: &Client) -> Result<ComplexSparseRealImagHost<F>> {
        crate::context::require_float_support::<F>(client, "to_host_real_imag")?;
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

    /// Download the complete CSR representation `(row_ptr, col_ind, values)` to host memory with
    /// interleaved `Complex<F>` values.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// Tuple `(row_ptr, col_ind, values)` with `row_ptr.len() == self.nrows() + 1` and
    /// `col_ind.len() == values.len() == self.nnz()`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading any device buffer fails.
    pub fn to_host(&self, client: &Client) -> Result<ComplexSparseHost<F>> {
        crate::context::require_float_support::<F>(client, "to_host")?;
        let (rp, ci, re, im) = self.to_host_real_imag(client)?;
        let vals = re
            .into_iter()
            .zip(im)
            .map(|(r, i)| Complex::new(r, i))
            .collect();
        Ok((rp, ci, vals))
    }

    /// Convert this sparse CSR matrix into a column-major [`ComplexDenseMatrix`] on the device.
    ///
    /// Downloads the CSR arrays to host, scatters entries into a dense `nrows × ncols` array, and
    /// uploads the result; intended for small matrices, debugging, and verification tests.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    ///
    /// # Returns
    /// A newly allocated [`ComplexDenseMatrix`] of shape `(self.nrows(), self.ncols())`.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if downloading the CSR buffers fails.
    pub fn to_dense(&self, client: &Client) -> Result<ComplexDenseMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_dense")?;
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

    /// Replace the numerical values of an existing [`ComplexCsrMatrix`] in place without altering
    /// its CSR sparsity pattern or `pattern_id`.
    ///
    /// Useful for frequency-sweep simulations (e.g., Helmholtz / Maxwell / RF sweeps) and nonlinear
    /// iterations where the mesh topology stays fixed while matrix entries vary, allowing symbolic
    /// analyses such as [`CsrTriangularAnalysis`] to be reused without recomputation.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `values`: New interleaved complex nonzero values in exact CSR order; must satisfy
    ///   `values.len() == self.nnz()`.
    ///
    /// # Returns
    /// `Ok(())` on success; `val_re` and `val_im` device buffers are replaced in place.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `values.len() != self.nnz()`.
    pub fn update_values(&mut self, client: &Client, values: &[Complex<F>]) -> Result<()> {
        crate::context::require_float_support::<F>(client, "update_values")?;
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

    /// Form the explicit transpose `Aᵀ` (`conj == false`) or Hermitian conjugate transpose
    /// `Aᴴ = Āᵀ` (`conj == true`) as a new 0-based sorted [`ComplexCsrMatrix`].
    ///
    /// Performs a linear-time `O(nrows + ncols + nnz)` two-pass counting transpose on the host
    /// (preserving sorted column indices within each output row) and uploads the resulting CSR
    /// matrix to the device.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `conj`: If `false`, returns the unconjugated transpose `Aᵀ`; if `true`, negates the
    ///   imaginary parts to return the Hermitian adjoint `Aᴴ`.
    ///
    /// # Returns
    /// A newly allocated `(self.ncols() × self.nrows())` [`ComplexCsrMatrix`] on the device.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if downloading `self` from the device fails.
    /// - [`LibreSparseError::InvalidCsr`] if the transposed pattern fails validation.
    pub fn transpose(&self, client: &Client, conj: bool) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "transpose")?;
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

impl CsrTriangularAnalysis {
    /// Build a reusable level-set (wavefront) dependency schedule for GPU sparse triangular
    /// solves ([`zcsr_sptrsv`]) on a square [`ComplexCsrMatrix`].
    ///
    /// Computes the directed acyclic graph (DAG) of row dependencies in the lower or upper
    /// triangle selected by `uplo`, partitions rows into independent wavefront levels, groups
    /// narrow consecutive levels into single-CTA fused kernels and wide levels into multi-CTA
    /// launches, and records `a.pattern_id()` for structural reuse across numeric updates.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `a`: Square 0-based [`ComplexCsrMatrix`] whose triangular sparsity pattern is analyzed.
    /// - `uplo`: Selects whether to analyze the lower triangle (`Uplo::Lower`) or upper triangle
    ///   (`Uplo::Upper`) of `a`.
    ///
    /// # Returns
    /// A device-resident [`CsrTriangularAnalysis`] reusable across any number of [`zcsr_sptrsv`]
    /// calls sharing the same sparsity pattern.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `a` is not square (`a.nrows() != a.ncols()`).
    /// - [`LibreSparseError::DeviceError`] if downloading `a`'s CSR pattern fails.
    /// - [`LibreSparseError::InvalidCsr`] if the underlying CSR structure is invalid.
    ///
    /// # References
    /// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), Ch. 11. SIAM.
    /// - Naumov, M. (2011). *Parallel Solution of Sparse Triangular Linear Systems in the
    ///   Preconditioned Iterative Methods on the GPU*. NVIDIA Technical Report NVR-2011-001.
    pub fn analyze_complex_csr<F: Float + CubeElement + num_traits::Float>(
        client: &Client,
        a: &ComplexCsrMatrix<F>,
        uplo: Uplo,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "analyze_complex_csr")?;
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

/// Object-safe abstraction for a square `n × n` complex linear operator `y ← A x`.
///
/// Enables both explicit matrix storage ([`ComplexCsrMatrix`] via [`zcsr_spmv`]/[`zcsr_spmm`],
/// [`ComplexDenseMatrix`] via [`zgemv`]/[`zgemm`]) and **matrix-free** GPU operators (e.g.,
/// FFT-accelerated BEM / FMM, spectral-element Helmholtz stencils, Schur-complement operators,
/// or shifted Hamiltonians `(A - σ M)`) to plug directly into complex Krylov iterative solvers
/// (`zpcg_solve`, `zcocg_solve`, `zcsym_solve`, `zgmres_solve`, `zbicgstab_solve`,
/// `zminres_solve`).
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
pub trait ComplexLinearOperator<F: Float + CubeElement + num_traits::Float> {
    /// Dimension `n` of the square `n × n` complex operator.
    ///
    /// # Returns
    /// Operator dimension `n` (matching both input and output vector lengths).
    fn nrows(&self) -> usize;

    /// Apply the linear operator to a single complex vector: overwrite `y` with `A x`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `x`: Input complex vector of length `self.nrows()`.
    /// - `y`: Output complex vector of length `self.nrows()`, overwritten in place.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.len() != self.nrows()` or
    ///   `y.len() != self.nrows()`.
    fn apply(
        &self,
        client: &Client,
        x: &ComplexDeviceVec<F>,
        y: &mut ComplexDeviceVec<F>,
    ) -> Result<()>;

    /// Apply the linear operator to a block of `k` column vectors: overwrite `y` with `A X`.
    ///
    /// The default implementation iterates over columns calling [`Self::apply`]; explicit matrix
    /// types ([`ComplexCsrMatrix`] and [`ComplexDenseMatrix`]) override this with batched
    /// [`zcsr_spmm`] / [`zgemm`] for higher GPU arithmetic intensity.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `x`: Input `n × k` column-major complex matrix (`x.nrows() == self.nrows()`).
    /// - `y`: Output `n × k` column-major complex matrix, overwritten in place.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `x.nrows() != self.nrows()`,
    ///   `y.nrows() != self.nrows()`, or `y.ncols() != x.ncols()`.
    fn apply_mat(
        &self,
        client: &Client,
        x: &ComplexDenseMatrix<F>,
        y: &mut ComplexDenseMatrix<F>,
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

/// Object-safe abstraction for a complex preconditioner `z ← M⁻¹ r` used to accelerate complex
/// Krylov iterative solvers.
///
/// Consumed by preconditioned complex Krylov methods (`zpcg_solve`, `zcocg_solve`, `zcsym_solve`,
/// `zgmres_solve`, `zbicgstab_solve`, `zminres_solve`) to approximate `A⁻¹` via complex Jacobi,
/// complex ILU(0)/ILUT, complex IC(0), shifted-Laplacian / Helmholtz multigrid, or custom
/// domain-decomposition preconditioners.
///
/// Note on symmetry requirements:
/// - `zpcg_solve` and `zminres_solve` require `M` to be Hermitian positive definite (`M = Mᴴ > 0`).
/// - `zcocg_solve` and `zcsym_solve` require `M` to be complex-symmetric (`M = Mᵀ`).
/// - `zgmres_solve` and `zbicgstab_solve` accept arbitrary nonsingular complex preconditioners.
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), Ch. 9–10. SIAM.
pub trait ComplexPreconditioner<F: Float + CubeElement + num_traits::Float> {
    /// Apply the preconditioner to a single residual vector: overwrite `z` with `M⁻¹ r`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `r`: Input residual vector of length `n`.
    /// - `z`: Output preconditioned vector of length `n`, overwritten in place.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `r` or `z` does not match the preconditioner
    ///   dimension.
    fn apply(
        &self,
        client: &Client,
        r: &ComplexDeviceVec<F>,
        z: &mut ComplexDeviceVec<F>,
    ) -> Result<()>;

    /// Apply the preconditioner to a block of `k` column vectors: overwrite `z` with `M⁻¹ R`.
    ///
    /// The default implementation applies [`Self::apply`] column-by-column; block preconditioners
    /// may override this for batched execution.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `r`: Input `n × k` column-major complex matrix.
    /// - `z`: Output `n × k` column-major complex matrix of identical shape, overwritten in place.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`LibreSparseError::DimensionMismatch`] if `z` does not have the same shape as `r` or
    ///   `r.nrows()` mismatches the preconditioner dimension.
    fn apply_mat(
        &self,
        client: &Client,
        r: &ComplexDenseMatrix<F>,
        z: &mut ComplexDenseMatrix<F>,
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

impl<F: Float + CubeElement + num_traits::Float> ComplexLinearOperator<F> for ComplexCsrMatrix<F> {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn apply(
        &self,
        client: &Client,
        x: &ComplexDeviceVec<F>,
        y: &mut ComplexDeviceVec<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply")?;
        zcsr_spmv(client, Complex::one(), self, x, Complex::zero(), y)
    }

    fn apply_mat(
        &self,
        client: &Client,
        x: &ComplexDenseMatrix<F>,
        y: &mut ComplexDenseMatrix<F>,
    ) -> Result<()> {
        crate::context::require_float_support::<F>(client, "apply_mat")?;
        zcsr_spmm(client, Complex::one(), self, x, Complex::zero(), y)
    }
}

impl<F: Float + CubeElement + num_traits::Float> ComplexLinearOperator<F>
    for ComplexDenseMatrix<F>
{
    fn nrows(&self) -> usize {
        self.nrows()
    }

    fn apply(
        &self,
        client: &Client,
        x: &ComplexDeviceVec<F>,
        y: &mut ComplexDeviceVec<F>,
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
        client: &Client,
        x: &ComplexDenseMatrix<F>,
        y: &mut ComplexDenseMatrix<F>,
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
    x_re: &mut [F],
    x_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    n_u32: u32,
    #[comptime] zero_overwrite: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let idx = ABSOLUTE_POS;
    if idx < n_u32 as usize {
        if comptime!(zero_overwrite) {
            x_re[idx] = F::new(0.0_f32);
            x_im[idx] = F::new(0.0_f32);
        } else {
            let xr = x_re[idx];
            let xi = x_im[idx];
            x_re[idx] = alpha_re * xr - alpha_im * xi;
            x_im[idx] = alpha_re * xi + alpha_im * xr;
        }
    }
}

#[cube(launch_unchecked)]
fn zconj_kernel<F: Float>(x_im: &mut [F], n_u32: u32) {
    let idx = ABSOLUTE_POS;
    if idx < n_u32 as usize {
        x_im[idx] = -x_im[idx];
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zaxpy_kernel<F: Float + CubeElement>(
    x_re: &[F],
    x_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    n_u32: u32,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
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
    x_re: &[F],
    x_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    n_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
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
    x_re: &[F],
    x_im: &[F],
    y_re: &[F],
    y_im: &[F],
    out_re: &mut [F],
    out_im: &mut [F],
    n_u32: u32,
    #[comptime] conj_x: bool,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    let mut acc_re = F::new(0.0_f32);
    let mut acc_im = F::new(0.0_f32);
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
    x_re: &[F],
    x_im: &[F],
    out: &mut [F],
    n_u32: u32,
    #[comptime] block_size: usize,
    #[comptime] use_plane: bool,
    #[comptime] num_warps: usize,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;

    let mut acc = F::new(0.0_f32);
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
    a_re: &mut [F],
    a_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    offset_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_u32: u32,
    #[comptime] zero_overwrite: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let tid = ABSOLUTE_POS;
    let nrows = nrows_u32 as usize;
    let total = nrows * ncols_u32 as usize;
    if tid < total {
        let r = tid % nrows;
        let c = tid / nrows;
        let idx = offset_u32 as usize + r + c * ld_u32 as usize;
        if comptime!(zero_overwrite) {
            a_re[idx] = F::new(0.0_f32);
            a_im[idx] = F::new(0.0_f32);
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
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    src_offset_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
    src_ld_u32: u32,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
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
fn zero_diag_submatrix_kernel<F: Float>(a: &mut [F], offset_u32: u32, n_u32: u32, ld_u32: u32) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let idx = offset_u32 as usize + i + i * ld_u32 as usize;
        a[idx] = F::new(0.0_f32);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zscale_tri_submatrix_kernel<F: Float + CubeElement>(
    a_re: &mut [F],
    a_im: &mut [F],
    beta_re: InputScalar,
    beta_im: InputScalar,
    offset_u32: u32,
    n_u32: u32,
    ld_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] zero_overwrite: bool,
) {
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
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
                a_re[idx] = F::new(0.0_f32);
                a_im[idx] = F::new(0.0_f32);
            } else {
                let ar = a_re[idx];
                let ai = a_im[idx];
                a_re[idx] = beta_re * ar - beta_im * ai;
                a_im[idx] = beta_re * ai + beta_im * ar;
            }
        }
    }
}

/// Scale a complex GPU vector in place by a complex scalar: `x ← α x` (`zscal` / `cscal`).
///
/// Updates both split-SoA buffers via `(α_r + i α_i)(x_r + i x_i) = (α_r x_r - α_i x_i) +
/// i (α_r x_i + α_i x_r)` in a single 1D coalesced GPU kernel launch. When `α == 1 + 0i` or `x`
/// is empty, returns immediately without launching a kernel. When `α == 0 + 0i`, writes exact
/// zeros directly without reading `x` (NaN-safe, preventing `0 · NaN = NaN` propagation).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `alpha`: Complex scalar multiplier `α`.
/// - `x`: Complex device vector to scale in place.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn zscal<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: Complex<F>,
    x: &mut ComplexDeviceVec<F>,
) {
    let n = x.len();
    if n == 0 || (alpha.re == F::one() && alpha.im == F::zero()) {
        return;
    }
    assert!(
        crate::context::client_supports_float::<F>(client),
        "zscal: f64 is not supported by the active GPU device (missing hardware shaderFloat64)"
    );
    let zero_overwrite = alpha.re == F::zero() && alpha.im == F::zero();
    let (cube_count, cube_dim) = launch_config_1d(n);
    unsafe {
        zscal_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            x.re.as_arg(),
            x.im.as_arg(),
            InputScalar::new(alpha.re, F::elem_type_native()),
            InputScalar::new(alpha.im, F::elem_type_native()),
            n as u32,
            zero_overwrite,
        );
    }
}

/// Scale a complex GPU vector in place by a real scalar: `x ← α x` (`zdscal` / `csscal`).
///
/// Equivalent to `zscal(client, Complex::from_real(alpha), x)`, scaling both real and imaginary
/// components by the real scalar `α` (NaN-safe when `α == 0`, no-op when `α == 1`). Common when
/// normalizing Krylov basis vectors by their real Euclidean norm `1 / ‖v‖₂`.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `alpha`: Real scalar multiplier `α`.
/// - `x`: Complex device vector to scale in place.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn zdscal<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: F,
    x: &mut ComplexDeviceVec<F>,
) {
    zscal(client, Complex::from_real(alpha), x);
}

/// Replace a complex GPU vector in place with its elementwise complex conjugate: `x ← x̄`.
///
/// Exploits the split-SoA layout by negating only the imaginary buffer `x.im` in a single
/// coalesced pass while leaving `x.re` untouched (halving memory bandwidth relative to
/// interleaved AoS storage).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `x`: Complex device vector conjugated in place (`x_i ← Re(x_i) - i·Im(x_i)`).
pub fn zconj<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &mut ComplexDeviceVec<F>,
) {
    let n = x.len();
    if n == 0 {
        return;
    }
    assert!(
        crate::context::client_supports_float::<F>(client),
        "zconj: f64 is not supported by the active GPU device (missing hardware shaderFloat64)"
    );
    let (cube_count, cube_dim) = launch_config_1d(n);
    unsafe {
        zconj_kernel::launch_unchecked::<F>(client, cube_count, cube_dim, x.im.as_arg(), n as u32);
    }
}

/// Complex BLAS Level 1 AXPY: `y ← α x + y` (`zaxpy` / `caxpy`).
///
/// Accumulates `α x` into `y` in place across the paired split-SoA `(re, im)` buffers in a
/// single coalesced GPU launch. Returns immediately without launching a kernel when `x` is empty
/// or `α == 0 + 0i`.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `alpha`: Complex scalar multiplier `α`.
/// - `x`: Input complex device vector of length `n`.
/// - `y`: Input/output complex device vector of length `n`, updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn zaxpy<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: Complex<F>,
    x: &ComplexDeviceVec<F>,
    y: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zaxpy")?;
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
        zaxpy_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            x.re.as_arg(),
            x.im.as_arg(),
            y.re.as_arg(),
            y.im.as_arg(),
            InputScalar::new(alpha.re, F::elem_type_native()),
            InputScalar::new(alpha.im, F::elem_type_native()),
            n as u32,
        );
    }
    Ok(())
}

/// Complex BLAS Level 1 fused linear combination (AXPBY): `y ← α x + β y` (`zaxpby` / `caxpby`).
///
/// Fuses scaling `y` by `β` and adding `α x` into a single memory-bound GPU pass (avoiding
/// separate [`zscal`] + [`zaxpy`] traffic). When `β == 0 + 0i`, overwrites `y ← α x` without
/// reading the prior contents of `y` (NaN-safe, suitable for uninitialized destination vectors).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `alpha`: Complex scalar multiplier `α` applied to `x`.
/// - `x`: Input complex device vector of length `n`.
/// - `beta`: Complex scalar multiplier `β` applied to `y`.
/// - `y`: Input/output complex device vector of length `n`, updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
///
/// # References
/// - Blackford, L. S., et al. (2002). *An Updated Set of Basic Linear Algebra Subprograms (BLAS)*.
///   ACM Trans. Math. Softw. 28(2), 135–151.
pub fn zaxpby<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: Complex<F>,
    x: &ComplexDeviceVec<F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zaxpby")?;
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
        zaxpby_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            x.re.as_arg(),
            x.im.as_arg(),
            y.re.as_arg(),
            y.im.as_arg(),
            InputScalar::new(alpha.re, F::elem_type_native()),
            InputScalar::new(alpha.im, F::elem_type_native()),
            InputScalar::new(beta.re, F::elem_type_native()),
            InputScalar::new(beta.im, F::elem_type_native()),
            n as u32,
            beta_is_zero,
        );
    }
    Ok(())
}

/// Reusable GPU reduction scratch workspace for complex inner products ([`zdotc`], [`zdotu`]) and
/// Euclidean norms ([`znrm2`]).
///
/// Pre-allocates partial-sum reduction buffers and a packed 2-element scalar readback slot so
/// iterative Krylov solvers (`zpcg_solve`, `zcocg_solve`, `zcsym_solve`, `zgmres_solve`,
/// `zbicgstab_solve`, `zminres_solve`) avoid per-iteration GPU allocations and complete each
/// complex dot-product host readback in a single device-to-host synchronization.
pub struct ComplexDotScratch<F: Float> {
    pub(crate) dot_scratch: DotScratch<F>,
    pub(crate) out_re: DeviceScalar<F>,
    pub(crate) out_im: DeviceScalar<F>,
    pub(crate) out_pair: Handle,
}

#[cube(launch_unchecked)]
fn zpack_scalar_pair_kernel<F: Float>(re_in: &[F], im_in: &[F], out_pair: &mut [F]) {
    if ABSOLUTE_POS == 0 {
        out_pair[0] = re_in[0];
        out_pair[1] = im_in[0];
    }
}

impl<F: Float + CubeElement + num_traits::Float> ComplexDotScratch<F> {
    /// Allocate reusable GPU reduction scratch buffers sized for complex vectors up to length
    /// `max_n`.
    ///
    /// # Parameters
    /// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
    /// - `max_n`: Expected maximum vector length; buffers grow automatically if a longer vector
    ///   is later encountered.
    ///
    /// # Returns
    /// A newly allocated [`ComplexDotScratch`] ready for repeated complex reductions.
    pub fn new(client: &Client, max_n: usize) -> Self {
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
pub(crate) fn zdot_into_with_scratch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
    y: &ComplexDeviceVec<F>,
    conj_x: bool,
    out_re: &mut DeviceScalar<F>,
    out_im: &mut DeviceScalar<F>,
    scratch: &mut DotScratch<F>,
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
            zdot_stage1_kernel::launch_unchecked::<F>(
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
            zdot_stage1_kernel::launch_unchecked::<F>(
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

/// Zero-sync device-resident squared Euclidean norm `‖x‖₂²` into `out_sq`.
pub(crate) fn znrm2_sq_into_with_scratch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
    out_sq: &mut DeviceScalar<F>,
    scratch: &mut DotScratch<F>,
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
            znrm2_stage1_kernel::launch_unchecked::<F>(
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
            znrm2_stage1_kernel::launch_unchecked::<F>(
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
pub(crate) fn zdot_with_scratch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
    y: &ComplexDeviceVec<F>,
    conj_x: bool,
    scratch: &mut ComplexDotScratch<F>,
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
        zpack_scalar_pair_kernel::launch_unchecked::<F>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            scratch.out_re.as_array_arg(),
            scratch.out_im.as_array_arg(),
            BufferArg::from_raw_parts(scratch.out_pair.clone(), 2),
        );
    }
    let bytes = client
        .read_one(scratch.out_pair.clone())
        .map_err(|e| LibreSparseError::DeviceError(format!("{e:?}")))?;
    let slice = F::from_bytes(&bytes);
    Ok(Complex::new(slice[0], slice[1]))
}

/// Zero-allocation complex 2-norm using reusable [`ComplexDotScratch`].
pub(crate) fn znrm2_with_scratch<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
    scratch: &mut ComplexDotScratch<F>,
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

fn zdot_impl<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
    y: &ComplexDeviceVec<F>,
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
    let mut scratch = ComplexDotScratch::<F>::new(client, x.len());
    zdot_with_scratch(client, x, y, conj_x, &mut scratch)
}

/// Hermitian (sesquilinear) complex inner product: `xᴴ y = ∑ᵢ conj(xᵢ) yᵢ` (`zdotc` / `cdotc`).
///
/// Conjugates the first vector `x` so that `xᴴ x = ‖x‖₂² ≥ 0` is strictly real and non-negative.
/// This is the standard Euclidean inner product on `ℂⁿ` required by Hermitian Krylov solvers
/// (`zpcg_solve`, `zminres_solve`), GMRES orthogonalization (`zgmres_solve`), and unitary
/// Householder / Arnoldi projections. Contrast with [`zdotu`], which omits conjugation for
/// complex-symmetric bilinear forms (`xᵀ y`).
///
/// Executes a two-stage parallel GPU reduction over the split-SoA `(re, im)` buffers using
/// warp/plane reductions where available and packs `(re, im)` for a single host readback.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `x`: Left complex vector (conjugated in the inner product) of length `n`.
/// - `y`: Right complex vector of length `n`.
///
/// # Returns
/// Complex scalar `xᴴ y` (`0 + 0i` if `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
/// - [`LibreSparseError::DeviceError`] if reading the reduced scalar back to host fails.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §1.1. Johns Hopkins
///   University Press.
pub fn zdotc<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
    y: &ComplexDeviceVec<F>,
) -> Result<Complex<F>> {
    crate::context::require_float_support::<F>(client, "zdotc")?;
    zdot_impl(client, x, y, true, "zdotc")
}

/// Unconjugated complex bilinear dot product: `xᵀ y = ∑ᵢ xᵢ yᵢ` (`zdotu` / `cdotu`).
///
/// Computes the bilinear form without conjugating `x` (`Re = x_r y_r - x_i y_i`,
/// `Im = x_r y_i + x_i y_r`). Essential for complex-symmetric Krylov solvers (`zcocg_solve`,
/// `zcsym_solve`, complex-symmetric Lanczos) where `A = Aᵀ ≠ Aᴴ` (e.g., frequency-domain
/// Helmholtz / Maxwell with PML) and `xᵀ x` may be complex or zero for non-zero `x`. Contrast
/// with [`zdotc`], which computes the Hermitian inner product `xᴴ y`.
///
/// Executes a two-stage parallel GPU reduction over the split-SoA `(re, im)` buffers and packs
/// `(re, im)` for a single host readback.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `x`: Left complex vector (unconjugated) of length `n`.
/// - `y`: Right complex vector of length `n`.
///
/// # Returns
/// Complex scalar `xᵀ y` (`0 + 0i` if `n == 0`).
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != y.len()`.
/// - [`LibreSparseError::DeviceError`] if reading the reduced scalar back to host fails.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
/// - van der Vorst, H. A., & Melissen, J. B. M. (1990). *A Petrov-Galerkin Type Method for
///   Solving `Ax = b`, Where `A` Is Symmetric Complex*. IEEE Trans. Magn. 26(2), 706–708.
pub fn zdotu<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
    y: &ComplexDeviceVec<F>,
) -> Result<Complex<F>> {
    crate::context::require_float_support::<F>(client, "zdotu")?;
    zdot_impl(client, x, y, false, "zdotu")
}

/// Euclidean (ℓ₂) norm of a complex GPU vector: `‖x‖₂ = √(∑ᵢ (Re(xᵢ)² + Im(xᵢ)²))`
/// (`dznrm2` / `scnrm2`).
///
/// Reduces the squared modulus sum `∑ᵢ |xᵢ|²` on the GPU in a single real-valued reduction over
/// both split-SoA buffers and takes the square root on the host.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `x`: Input complex device vector of length `n`.
///
/// # Returns
/// Non-negative real scalar `‖x‖₂` (`0` if `x` is empty).
///
/// # Errors
/// - [`LibreSparseError::DeviceError`] if reading the reduced scalar back to host fails.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn znrm2<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
) -> Result<F> {
    crate::context::require_float_support::<F>(client, "znrm2")?;
    if x.is_empty() {
        return Ok(F::zero());
    }
    let mut scratch = ComplexDotScratch::<F>::new(client, x.len());
    znrm2_with_scratch(client, x, &mut scratch)
}

/// 0-based index of the element maximizing the ℓ₁ component magnitude `|Re(xᵢ)| + |Im(xᵢ)|`
/// (matching BLAS `izamax` / `icamax`, converted to 0-based indexing).
///
/// Follows the standard BLAS/LAPACK convention of maximizing `|Re(xᵢ)| + |Im(xᵢ)|` rather than
/// `|xᵢ| = √(Re(xᵢ)² + Im(xᵢ)²)` (breaking ties in favor of the smallest index), matching pivot
/// selection in complex partial-pivoted LU (`zgetrf`).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `x`: Non-empty input complex device vector.
///
/// # Returns
/// 0-based index `i ∈ [0, x.len())` achieving the maximum `|Re(xᵢ)| + |Im(xᵢ)|`.
///
/// # Errors
/// - [`LibreSparseError::EmptyInput`] if `x.is_empty()`.
/// - [`LibreSparseError::DeviceError`] if transferring `x` to host fails.
///
/// # References
/// - Lawson, C. L., Hanson, R. J., Kincaid, D. R., & Krogh, F. T. (1979). *Basic Linear Algebra
///   Subprograms for Fortran Usage*. ACM Trans. Math. Softw. 5(3), 308–323.
pub fn ziamax<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    x: &ComplexDeviceVec<F>,
) -> Result<usize> {
    crate::context::require_float_support::<F>(client, "ziamax")?;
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
pub(crate) fn zscale_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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
        zscale_submatrix_kernel::launch_unchecked::<F>(
            client,
            cube_count,
            cube_dim,
            a_re.as_arg(),
            a_im.as_arg(),
            InputScalar::new(alpha.re, F::elem_type_native()),
            InputScalar::new(alpha.im, F::elem_type_native()),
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
    a_re: &[F],
    a_im: &[F],
    x_re: &[F],
    x_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    m_u32: u32,
    n_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    x_off_u32: u32,
    y_off_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let x_off = x_off_u32 as usize;
    let y_off = y_off_u32 as usize;

    let tx = UNIT_POS_X as usize; // 0..32 row within tile
    let ty = UNIT_POS_Y as usize; // 0..8 k-strip
    let row = (CUBE_POS_X as usize) * 32usize + tx;

    let mut sum_r = F::new(0.0_f32);
    let mut sum_i = F::new(0.0_f32);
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

    let mut s_re = Shared::<[F]>::new_slice(256usize);
    let mut s_im = Shared::<[F]>::new_slice(256usize);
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
    a_re: &[F],
    a_im: &[F],
    x_re: &[F],
    x_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    m_u32: u32,
    n_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    x_off_u32: u32,
    y_off_u32: u32,
    #[comptime] is_conj: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let x_off = x_off_u32 as usize;
    let y_off = y_off_u32 as usize;

    let tx = UNIT_POS_X as usize; // 0..32 row-strip along m
    let ty = UNIT_POS_Y as usize; // 0..8 output col within CTA
    let col = (CUBE_POS_X as usize) * 8usize + ty;

    let mut sum_r = F::new(0.0_f32);
    let mut sum_i = F::new(0.0_f32);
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

    let mut s_re = Shared::<[F]>::new_slice(256usize);
    let mut s_im = Shared::<[F]>::new_slice(256usize);
    let s_base = ty * 32usize;
    s_re[s_base + tx] = sum_r;
    s_im[s_base + tx] = sum_i;
    sync_cube();

    #[unroll]
    for shift in 0..5usize {
        let stride = comptime!(16usize >> shift);
        if tx < stride {
            s_re[s_base + tx] = s_re[s_base + tx] + s_re[s_base + tx + stride];
            s_im[s_base + tx] = s_im[s_base + tx] + s_im[s_base + tx + stride];
        }
        sync_cube();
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
pub(crate) fn zgemv_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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
                zgemv_notrans_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    x_re.as_arg(),
                    x_im.as_arg(),
                    y_re.as_arg(),
                    y_im.as_arg(),
                    InputScalar::new(alpha.re, F::elem_type_native()),
                    InputScalar::new(alpha.im, F::elem_type_native()),
                    InputScalar::new(beta.re, F::elem_type_native()),
                    InputScalar::new(beta.im, F::elem_type_native()),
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
                zgemv_trans_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(blocks, 1, 1),
                    CubeDim::new_2d(32, 8),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    x_re.as_arg(),
                    x_im.as_arg(),
                    y_re.as_arg(),
                    y_im.as_arg(),
                    InputScalar::new(alpha.re, F::elem_type_native()),
                    InputScalar::new(alpha.im, F::elem_type_native()),
                    InputScalar::new(beta.re, F::elem_type_native()),
                    InputScalar::new(beta.im, F::elem_type_native()),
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

/// Complex BLAS Level 2 dense matrix-vector product: `y ← α op(A) x + β y` (`zgemv` / `cgemv`).
///
/// Dispatches a fused single-launch 2D GPU workgroup (`32×8 = 256` threads) operating directly on
/// the split-SoA `(re, im)` column-major buffers:
/// - [`ComplexOp::NoTrans`]: `tx ∈ 0..32` maps to 32 consecutive rows for coalesced column-major
///   loads of `A`, while `ty ∈ 0..8` stripes across columns and reduces partial sums in shared
///   memory.
/// - [`ComplexOp::Trans`] (`Aᵀ`) and [`ComplexOp::ConjTrans`] (`Aᴴ`): `ty ∈ 0..8` assigns 8
///   columns per workgroup and `tx ∈ 0..32` reduces along each column with coalesced loads of `A`
///   and `x` (negating `Im(A)` when `ConjTrans`).
///
/// When `β == 0 + 0i`, overwrites `y` without reading its prior contents (NaN-safe).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `op`: Matrix transformation [`ComplexOp`]: `NoTrans` (`A`), `Trans` (`Aᵀ`), or `ConjTrans`
///   (`Aᴴ`).
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: Column-major `m × n` [`ComplexDenseMatrix`].
/// - `x`: Input [`ComplexDeviceVec`] of length `n` (for `NoTrans`) or `m` (for `Trans` /
///   `ConjTrans`).
/// - `beta`: Complex scalar multiplier `β` applied to `y`.
/// - `y`: Input/output [`ComplexDeviceVec`] of length `m` (for `NoTrans`) or `n` (for `Trans` /
///   `ConjTrans`), updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len()` or `y.len()` does not match the
///   dimensions of `op(A)`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Hanson, R. J. (1988). *An Extended Set of
///   FORTRAN Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 14(1), 1–17.
#[allow(clippy::too_many_arguments)]
pub fn zgemv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<F>,
    x: &ComplexDeviceVec<F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgemv")?;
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
    a_re: &[F],
    a_im: &[F],
    dst: &mut [F],
    sign: InputScalar,
    off_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
    ld_u32: u32,
) {
    let sign = sign.get::<F>();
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
    c_re: &mut [F],
    c_im: &mut [F],
    t2: &[F],
    s_sign: InputScalar,
    c_off_u32: u32,
    m_u32: u32,
    n_u32: u32,
    ldc_u32: u32,
) {
    let s_sign = s_sign.get::<F>();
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
    c_re: &mut [F],
    c_im: &mut [F],
    t1: &[F],
    t2: &[F],
    beta_r: InputScalar,
    s_sign: InputScalar,
    c_off_u32: u32,
    m_u32: u32,
    n_u32: u32,
    ldc_u32: u32,
) {
    let beta_r = beta_r.get::<F>();
    let s_sign = s_sign.get::<F>();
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

/// Complex submatrix GEMM: `C ← α op_A(A) op_B(B) + β C`.
/// Single-launch native fused complex `64x64` tiled GEMM (`16x16` CTA, `4x4` complex/thread):
/// `C ← ar * op(A) * op(B) + beta_r * C` (for real `ar`, `beta_r`).
///
/// Uses `BK = 8` for `f64` and `BK = 16` for `f32` (`16.64 KB` shared memory in both precisions),
/// replacing 4 separate real GEMM launches with 1 launch and halving global memory traffic on
/// small/medium matrices and sparse supernode Schur updates.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgemm_tiled64_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    b_re: &[F],
    b_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    ar_in: InputScalar,
    beta_in: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] bk: usize,
    #[comptime] ta: bool,
    #[comptime] conj_a: bool,
    #[comptime] tb: bool,
    #[comptime] conj_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let ar = ar_in.get::<F>();
    let beta_r = beta_in.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let b_off = b_off_u32 as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;
    let r0 = (CUBE_POS_X as usize) * 64usize;
    let c0 = (CUBE_POS_Y as usize) * 64usize;

    let stride = comptime!(65usize);
    let mut sa_re = Shared::<[F]>::new_slice(comptime!(65usize * bk));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(65usize * bk));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(65usize * bk));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(65usize * bk));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r20 = zero;
    let mut i20 = zero;
    let mut r30 = zero;
    let mut i30 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;
    let mut r21 = zero;
    let mut i21 = zero;
    let mut r31 = zero;
    let mut i31 = zero;
    let mut r02 = zero;
    let mut i02 = zero;
    let mut r12 = zero;
    let mut i12 = zero;
    let mut r22 = zero;
    let mut i22 = zero;
    let mut r32 = zero;
    let mut i32 = zero;
    let mut r03 = zero;
    let mut i03 = zero;
    let mut r13 = zero;
    let mut i13 = zero;
    let mut r23 = zero;
    let mut i23 = zero;
    let mut r33 = zero;
    let mut i33 = zero;

    let bk_mask = comptime!(bk - 1usize);
    let bk_rows_step = comptime!(256usize / bk);

    let mut kb = 0usize;
    while kb < k {
        // Coalesced load of op(A)[r0..r0+64, kb..kb+bk] into sa[r_loc + k_loc * 65].
        if comptime!(!ta) {
            let r_loc = tid & 63usize;
            let gr = r0 + r_loc;
            let mut k_loc = tid >> 6usize;
            while k_loc < bk {
                let gk = kb + k_loc;
                if gr < m && gk < k {
                    let idx = a_off + gr + gk * lda;
                    sa_re[r_loc + k_loc * stride] = a_re[idx];
                    let v = a_im[idx];
                    sa_im[r_loc + k_loc * stride] = if comptime!(conj_a) { -v } else { v };
                } else {
                    sa_re[r_loc + k_loc * stride] = zero;
                    sa_im[r_loc + k_loc * stride] = zero;
                }
                k_loc += 4usize;
            }
        } else {
            let k_loc = tid & bk_mask;
            let gk = kb + k_loc;
            let mut r_loc = tid / bk;
            while r_loc < 64usize {
                let gr = r0 + r_loc;
                if gr < m && gk < k {
                    let idx = a_off + gk + gr * lda;
                    sa_re[r_loc + k_loc * stride] = a_re[idx];
                    let v = a_im[idx];
                    sa_im[r_loc + k_loc * stride] = if comptime!(conj_a) { -v } else { v };
                } else {
                    sa_re[r_loc + k_loc * stride] = zero;
                    sa_im[r_loc + k_loc * stride] = zero;
                }
                r_loc += bk_rows_step;
            }
        }

        // Coalesced load of op(B)[kb..kb+bk, c0..c0+64] into sb[c_loc + k_loc * 65].
        if comptime!(!tb) {
            let k_loc = tid & bk_mask;
            let gk = kb + k_loc;
            let mut c_loc = tid / bk;
            while c_loc < 64usize {
                let gc = c0 + c_loc;
                if gc < n && gk < k {
                    let idx = b_off + gk + gc * ldb;
                    sb_re[c_loc + k_loc * stride] = b_re[idx];
                    let v = b_im[idx];
                    sb_im[c_loc + k_loc * stride] = if comptime!(conj_b) { -v } else { v };
                } else {
                    sb_re[c_loc + k_loc * stride] = zero;
                    sb_im[c_loc + k_loc * stride] = zero;
                }
                c_loc += bk_rows_step;
            }
        } else {
            let c_loc = tid & 63usize;
            let gc = c0 + c_loc;
            let mut k_loc = tid >> 6usize;
            while k_loc < bk {
                let gk = kb + k_loc;
                if gc < n && gk < k {
                    let idx = b_off + gc + gk * ldb;
                    sb_re[c_loc + k_loc * stride] = b_re[idx];
                    let v = b_im[idx];
                    sb_im[c_loc + k_loc * stride] = if comptime!(conj_b) { -v } else { v };
                } else {
                    sb_re[c_loc + k_loc * stride] = zero;
                    sb_im[c_loc + k_loc * stride] = zero;
                }
                k_loc += 4usize;
            }
        }
        sync_cube();

        let mut kk = 0usize;
        while kk < bk {
            let ko = kk * stride;
            let a0r = sa_re[tx + ko];
            let a0i = sa_im[tx + ko];
            let a1r = sa_re[tx + 16usize + ko];
            let a1i = sa_im[tx + 16usize + ko];
            let a2r = sa_re[tx + 32usize + ko];
            let a2i = sa_im[tx + 32usize + ko];
            let a3r = sa_re[tx + 48usize + ko];
            let a3i = sa_im[tx + 48usize + ko];

            let b0r = sb_re[ty + ko];
            let b0i = sb_im[ty + ko];
            let b1r = sb_re[ty + 16usize + ko];
            let b1i = sb_im[ty + 16usize + ko];
            let b2r = sb_re[ty + 32usize + ko];
            let b2i = sb_im[ty + 32usize + ko];
            let b3r = sb_re[ty + 48usize + ko];
            let b3i = sb_im[ty + 48usize + ko];

            r00 += a0r * b0r - a0i * b0i;
            i00 += a0r * b0i + a0i * b0r;
            r10 += a1r * b0r - a1i * b0i;
            i10 += a1r * b0i + a1i * b0r;
            r20 += a2r * b0r - a2i * b0i;
            i20 += a2r * b0i + a2i * b0r;
            r30 += a3r * b0r - a3i * b0i;
            i30 += a3r * b0i + a3i * b0r;

            r01 += a0r * b1r - a0i * b1i;
            i01 += a0r * b1i + a0i * b1r;
            r11 += a1r * b1r - a1i * b1i;
            i11 += a1r * b1i + a1i * b1r;
            r21 += a2r * b1r - a2i * b1i;
            i21 += a2r * b1i + a2i * b1r;
            r31 += a3r * b1r - a3i * b1i;
            i31 += a3r * b1i + a3i * b1r;

            r02 += a0r * b2r - a0i * b2i;
            i02 += a0r * b2i + a0i * b2r;
            r12 += a1r * b2r - a1i * b2i;
            i12 += a1r * b2i + a1i * b2r;
            r22 += a2r * b2r - a2i * b2i;
            i22 += a2r * b2i + a2i * b2r;
            r32 += a3r * b2r - a3i * b2i;
            i32 += a3r * b2i + a3i * b2r;

            r03 += a0r * b3r - a0i * b3i;
            i03 += a0r * b3i + a0i * b3r;
            r13 += a1r * b3r - a1i * b3i;
            i13 += a1r * b3i + a1i * b3r;
            r23 += a2r * b3r - a2i * b3i;
            i23 += a2r * b3i + a2i * b3r;
            r33 += a3r * b3r - a3i * b3i;
            i33 += a3r * b3i + a3i * b3r;
            kk += 1usize;
        }
        sync_cube();
        kb += bk;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gr2 = gr0 + 32usize;
    let gr3 = gr0 + 48usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;
    let gc2 = gc0 + 32usize;
    let gc3 = gc0 + 48usize;

    if gc0 < n {
        let cb = c_off + gc0 * ldc;
        if gr0 < m {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r00
            } else {
                ar * r00 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i00
            } else {
                ar * i00 + beta_r * c_im[d]
            };
        }
        if gr1 < m {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r10
            } else {
                ar * r10 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i10
            } else {
                ar * i10 + beta_r * c_im[d]
            };
        }
        if gr2 < m {
            let d = cb + gr2;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r20
            } else {
                ar * r20 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i20
            } else {
                ar * i20 + beta_r * c_im[d]
            };
        }
        if gr3 < m {
            let d = cb + gr3;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r30
            } else {
                ar * r30 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i30
            } else {
                ar * i30 + beta_r * c_im[d]
            };
        }
    }
    if gc1 < n {
        let cb = c_off + gc1 * ldc;
        if gr0 < m {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r01
            } else {
                ar * r01 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i01
            } else {
                ar * i01 + beta_r * c_im[d]
            };
        }
        if gr1 < m {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r11
            } else {
                ar * r11 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i11
            } else {
                ar * i11 + beta_r * c_im[d]
            };
        }
        if gr2 < m {
            let d = cb + gr2;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r21
            } else {
                ar * r21 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i21
            } else {
                ar * i21 + beta_r * c_im[d]
            };
        }
        if gr3 < m {
            let d = cb + gr3;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r31
            } else {
                ar * r31 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i31
            } else {
                ar * i31 + beta_r * c_im[d]
            };
        }
    }
    if gc2 < n {
        let cb = c_off + gc2 * ldc;
        if gr0 < m {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r02
            } else {
                ar * r02 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i02
            } else {
                ar * i02 + beta_r * c_im[d]
            };
        }
        if gr1 < m {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r12
            } else {
                ar * r12 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i12
            } else {
                ar * i12 + beta_r * c_im[d]
            };
        }
        if gr2 < m {
            let d = cb + gr2;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r22
            } else {
                ar * r22 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i22
            } else {
                ar * i22 + beta_r * c_im[d]
            };
        }
        if gr3 < m {
            let d = cb + gr3;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r32
            } else {
                ar * r32 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i32
            } else {
                ar * i32 + beta_r * c_im[d]
            };
        }
    }
    if gc3 < n {
        let cb = c_off + gc3 * ldc;
        if gr0 < m {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r03
            } else {
                ar * r03 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i03
            } else {
                ar * i03 + beta_r * c_im[d]
            };
        }
        if gr1 < m {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r13
            } else {
                ar * r13 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i13
            } else {
                ar * i13 + beta_r * c_im[d]
            };
        }
        if gr2 < m {
            let d = cb + gr2;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r23
            } else {
                ar * r23 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i23
            } else {
                ar * i23 + beta_r * c_im[d]
            };
        }
        if gr3 < m {
            let d = cb + gr3;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r33
            } else {
                ar * r33 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i33
            } else {
                ar * i33 + beta_r * c_im[d]
            };
        }
    }
}

/// Single-launch native fused complex `32x32` tiled GEMM (`16x16` CTA, `2x2` complex/thread,
/// `BK = 8`, `8.4 KB f64 / 4.2 KB f32` SMEM — WebGPU-safe and high-occupancy on skinny shapes).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgemm_tiled32_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    b_re: &[F],
    b_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    ar_in: InputScalar,
    beta_in: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] ta: bool,
    #[comptime] conj_a: bool,
    #[comptime] tb: bool,
    #[comptime] conj_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let ar = ar_in.get::<F>();
    let beta_r = beta_in.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let b_off = b_off_u32 as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;
    let r0 = (CUBE_POS_X as usize) * 32usize;
    let c0 = (CUBE_POS_Y as usize) * 32usize;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(33usize * 8usize));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(33usize * 8usize));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(33usize * 8usize));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(33usize * 8usize));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;

    let mut kb = 0usize;
    while kb < k {
        // 256 threads load 32 x 8 elements in a single step!
        if comptime!(!ta) {
            let r_loc = tid & 31usize;
            let k_loc = tid >> 5usize;
            let gr = r0 + r_loc;
            let gk = kb + k_loc;
            if gr < m && gk < k {
                let idx = a_off + gr + gk * lda;
                sa_re[r_loc + k_loc * 33usize] = a_re[idx];
                let v = a_im[idx];
                sa_im[r_loc + k_loc * 33usize] = if comptime!(conj_a) { -v } else { v };
            } else {
                sa_re[r_loc + k_loc * 33usize] = zero;
                sa_im[r_loc + k_loc * 33usize] = zero;
            }
        } else {
            let k_loc = tid & 7usize;
            let r_loc = tid >> 3usize;
            let gr = r0 + r_loc;
            let gk = kb + k_loc;
            if gr < m && gk < k {
                let idx = a_off + gk + gr * lda;
                sa_re[r_loc + k_loc * 33usize] = a_re[idx];
                let v = a_im[idx];
                sa_im[r_loc + k_loc * 33usize] = if comptime!(conj_a) { -v } else { v };
            } else {
                sa_re[r_loc + k_loc * 33usize] = zero;
                sa_im[r_loc + k_loc * 33usize] = zero;
            }
        }

        if comptime!(!tb) {
            let k_loc = tid & 7usize;
            let c_loc = tid >> 3usize;
            let gc = c0 + c_loc;
            let gk = kb + k_loc;
            if gc < n && gk < k {
                let idx = b_off + gk + gc * ldb;
                sb_re[c_loc + k_loc * 33usize] = b_re[idx];
                let v = b_im[idx];
                sb_im[c_loc + k_loc * 33usize] = if comptime!(conj_b) { -v } else { v };
            } else {
                sb_re[c_loc + k_loc * 33usize] = zero;
                sb_im[c_loc + k_loc * 33usize] = zero;
            }
        } else {
            let c_loc = tid & 31usize;
            let k_loc = tid >> 5usize;
            let gc = c0 + c_loc;
            let gk = kb + k_loc;
            if gc < n && gk < k {
                let idx = b_off + gc + gk * ldb;
                sb_re[c_loc + k_loc * 33usize] = b_re[idx];
                let v = b_im[idx];
                sb_im[c_loc + k_loc * 33usize] = if comptime!(conj_b) { -v } else { v };
            } else {
                sb_re[c_loc + k_loc * 33usize] = zero;
                sb_im[c_loc + k_loc * 33usize] = zero;
            }
        }
        sync_cube();

        let mut kk = 0usize;
        while kk < 8usize {
            let ko = kk * 33usize;
            let a0r = sa_re[tx + ko];
            let a0i = sa_im[tx + ko];
            let a1r = sa_re[tx + 16usize + ko];
            let a1i = sa_im[tx + 16usize + ko];
            let b0r = sb_re[ty + ko];
            let b0i = sb_im[ty + ko];
            let b1r = sb_re[ty + 16usize + ko];
            let b1i = sb_im[ty + 16usize + ko];

            r00 += a0r * b0r - a0i * b0i;
            i00 += a0r * b0i + a0i * b0r;
            r10 += a1r * b0r - a1i * b0i;
            i10 += a1r * b0i + a1i * b0r;
            r01 += a0r * b1r - a0i * b1i;
            i01 += a0r * b1i + a0i * b1r;
            r11 += a1r * b1r - a1i * b1i;
            i11 += a1r * b1i + a1i * b1r;
            kk += 1usize;
        }
        sync_cube();
        kb += 8usize;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;

    if gc0 < n {
        let cb = c_off + gc0 * ldc;
        if gr0 < m {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r00
            } else {
                ar * r00 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i00
            } else {
                ar * i00 + beta_r * c_im[d]
            };
        }
        if gr1 < m {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r10
            } else {
                ar * r10 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i10
            } else {
                ar * i10 + beta_r * c_im[d]
            };
        }
    }
    if gc1 < n {
        let cb = c_off + gc1 * ldc;
        if gr0 < m {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r01
            } else {
                ar * r01 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i01
            } else {
                ar * i01 + beta_r * c_im[d]
            };
        }
        if gr1 < m {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                ar * r11
            } else {
                ar * r11 + beta_r * c_re[d]
            };
            c_im[d] = if comptime!(beta_is_zero) {
                ar * i11
            } else {
                ar * i11 + beta_r * c_im[d]
            };
        }
    }
}

/// High-occupancy `16×16` single-launch native fused complex GEMM (`16×16` CTA, `1×1` complex/thread,
/// `BK = 16`, SMEM `8.7 KB` f64 / `4.35 KB` f32, 6 storage buffers).
/// Maximizes SM saturation and eliminates FP64 register pressure on small/medium sparse fronts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zgemm_tiled16_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    b_re: &[F],
    b_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    ar_in: InputScalar,
    beta_in: InputScalar,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] ta: bool,
    #[comptime] conj_a: bool,
    #[comptime] tb: bool,
    #[comptime] conj_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let ar = ar_in.get::<F>();
    let beta_r = beta_in.get::<F>();
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let b_off = b_off_u32 as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let r0 = (CUBE_POS_X as usize) * 16usize;
    let c0 = (CUBE_POS_Y as usize) * 16usize;

    let stride = comptime!(17usize);
    let mut sa_re = Shared::<[F]>::new_slice(comptime!(17usize * 16usize));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(17usize * 16usize));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(17usize * 16usize));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(17usize * 16usize));

    let zero = F::new(0.0_f32);
    let mut acc_r = zero;
    let mut acc_i = zero;

    let mut kb = 0usize;
    while kb < k {
        if comptime!(!ta) {
            let gr = r0 + tx;
            let gk = kb + ty;
            if gr < m && gk < k {
                let idx = a_off + gr + gk * lda;
                sa_re[tx + ty * stride] = a_re[idx];
                let v = a_im[idx];
                sa_im[tx + ty * stride] = if comptime!(conj_a) { -v } else { v };
            } else {
                sa_re[tx + ty * stride] = zero;
                sa_im[tx + ty * stride] = zero;
            }
        } else {
            let gk = kb + tx;
            let gr = r0 + ty;
            if gr < m && gk < k {
                let idx = a_off + gk + gr * lda;
                sa_re[ty + tx * stride] = a_re[idx];
                let v = a_im[idx];
                sa_im[ty + tx * stride] = if comptime!(conj_a) { -v } else { v };
            } else {
                sa_re[ty + tx * stride] = zero;
                sa_im[ty + tx * stride] = zero;
            }
        }

        if comptime!(!tb) {
            let gk = kb + tx;
            let gc = c0 + ty;
            if gc < n && gk < k {
                let idx = b_off + gk + gc * ldb;
                sb_re[ty + tx * stride] = b_re[idx];
                let v = b_im[idx];
                sb_im[ty + tx * stride] = if comptime!(conj_b) { -v } else { v };
            } else {
                sb_re[ty + tx * stride] = zero;
                sb_im[ty + tx * stride] = zero;
            }
        } else {
            let gc = c0 + tx;
            let gk = kb + ty;
            if gc < n && gk < k {
                let idx = b_off + gc + gk * ldb;
                sb_re[tx + ty * stride] = b_re[idx];
                let v = b_im[idx];
                sb_im[tx + ty * stride] = if comptime!(conj_b) { -v } else { v };
            } else {
                sb_re[tx + ty * stride] = zero;
                sb_im[tx + ty * stride] = zero;
            }
        }
        sync_cube();

        #[unroll]
        for kk in 0..16usize {
            let ko = comptime!(kk * 17usize);
            let a_r = sa_re[tx + ko];
            let a_i = sa_im[tx + ko];
            let b_r = sb_re[ty + ko];
            let b_i = sb_im[ty + ko];
            acc_r += a_r * b_r - a_i * b_i;
            acc_i += a_r * b_i + a_i * b_r;
        }
        sync_cube();
        kb += 16usize;
    }

    let gr = r0 + tx;
    let gc = c0 + ty;
    if gr < m && gc < n {
        let d = c_off + gr + gc * ldc;
        c_re[d] = if comptime!(beta_is_zero) {
            ar * acc_r
        } else {
            ar * acc_r + beta_r * c_re[d]
        };
        c_im[d] = if comptime!(beta_is_zero) {
            ar * acc_i
        } else {
            ar * acc_i + beta_r * c_im[d]
        };
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn zgemm_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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

    // Single-column fast path: avoid 4 real 2D GEMM launches with 127/128 masked columns.
    if n == 1 && op_b == ComplexOp::NoTrans {
        let (a_m, a_n) = match op_a {
            ComplexOp::NoTrans => (m, k),
            ComplexOp::Trans | ComplexOp::ConjTrans => (k, m),
        };
        zgemv_submatrix(
            client, op_a, a_m, a_n, alpha, a_re, a_im, a_offset, lda, b_re, b_im, b_offset, beta,
            c_re, c_im, c_offset,
        );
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
        let is_f64 = core::mem::size_of::<F>() == 8;
        let work_mnk = (m as u64) * (n as u64) * (k as u64);
        let use_3m = if is_f64 {
            !client.is_capturing() && m >= 64 && n >= 64 && k >= 64 && work_mnk >= 1_500_000u64
        } else {
            !client.is_capturing() && m >= 256 && n >= 256 && k >= 256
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
            let ta_mat = DenseMatrix::<F>::uninit(client, a_rows, a_cols);
            let tb_mat = DenseMatrix::<F>::uninit(client, b_rows, b_cols);
            let (cc_a, cd_a) = launch_config_1d(a_rows * a_cols);
            unsafe {
                zgemm3m_sum_submatrix_kernel::launch_unchecked::<F>(
                    client,
                    cc_a,
                    cd_a,
                    a_re.as_arg(),
                    a_im.as_arg(),
                    ta_mat.raw_buf().as_arg(),
                    InputScalar::new(sa, F::elem_type_native()),
                    a_offset as u32,
                    a_rows as u32,
                    a_cols as u32,
                    lda as u32,
                );
            }
            let (cc_b, cd_b) = launch_config_1d(b_rows * b_cols);
            unsafe {
                zgemm3m_sum_submatrix_kernel::launch_unchecked::<F>(
                    client,
                    cc_b,
                    cd_b,
                    b_re.as_arg(),
                    b_im.as_arg(),
                    tb_mat.raw_buf().as_arg(),
                    InputScalar::new(sb, F::elem_type_native()),
                    b_offset as u32,
                    b_rows as u32,
                    b_cols as u32,
                    ldb as u32,
                );
            }
            let s_sign = sa * sb;
            if beta_r == zero {
                let t2 = DenseMatrix::<F>::uninit(client, m, n);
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
                    zgemm3m_epilogue_beta0_kernel::launch_unchecked::<F>(
                        client,
                        cc_c,
                        cd_c,
                        c_re.as_arg(),
                        c_im.as_arg(),
                        t2.raw_buf().as_arg(),
                        InputScalar::new(s_sign, F::elem_type_native()),
                        c_offset as u32,
                        m as u32,
                        n as u32,
                        ldc as u32,
                    );
                }
            } else {
                let t1 = DenseMatrix::<F>::uninit(client, m, n);
                let t2 = DenseMatrix::<F>::uninit(client, m, n);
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
                    zgemm3m_epilogue_beta_kernel::launch_unchecked::<F>(
                        client,
                        cc_c,
                        cd_c,
                        c_re.as_arg(),
                        c_im.as_arg(),
                        t1.raw_buf().as_arg(),
                        t2.raw_buf().as_arg(),
                        InputScalar::new(beta_r, F::elem_type_native()),
                        InputScalar::new(s_sign, F::elem_type_native()),
                        c_offset as u32,
                        m as u32,
                        n as u32,
                        ldc as u32,
                    );
                }
            }
            return;
        }

        // Zero-workspace 4M real vec4 GEMM fast path for f32 medium/skinny trailing updates
        // (e.g., cgeqrf / ctrsm / cgetrf with m or k in 64..255 and large m*n*k):
        // hits the 25-34 TF/s double-buffered vec4 real GEMM kernels without 3M buffer allocation.
        let n_vec4_ok = tb == Transpose::NoTrans || (n & 3) == 0;
        let k_vec4_ok = (ta == Transpose::NoTrans && tb == Transpose::Trans) || (k & 3) == 0;
        let f32_vec4_ok = !is_f64
            && !client.is_capturing()
            && m >= 64
            && n >= 64
            && k >= 64
            && work_mnk >= 1_500_000u64
            && (m & 3) == 0
            && n_vec4_ok
            && k_vec4_ok
            && (a_offset & 3) == 0
            && (lda & 3) == 0
            && (b_offset & 3) == 0
            && (ldb & 3) == 0
            && (c_offset & 3) == 0
            && (ldc & 3) == 0
            && (a_re.len & 3) == 0
            && (b_re.len & 3) == 0
            && (c_re.len & 3) == 0;
        if f32_vec4_ok {
            let s_sign = sa * sb;
            gemm_submatrix(
                client, ta, tb, m, n, k, ar, a_re, a_offset, lda, b_re, b_offset, ldb, beta_r,
                c_re, c_offset, ldc,
            );
            gemm_submatrix(
                client,
                ta,
                tb,
                m,
                n,
                k,
                -(ar * s_sign),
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

        // Single-launch zero-workspace native fused complex tiled GEMM:
        // replaces 4 real GEMMs with 1 launch and halves global A/B/C traffic.
        // Tile selection balances SM saturation and FP64 register pressure:
        // - f64 avoids 4×4 complex accumulators (32 f64 regs) to prevent spills; uses 16×16 for
        //   small/medium fronts (`blocks32 < 64`) and 32×32 for larger grids.
        // - f32 uses 64×64 when `blocks64 >= 16`, 32×32 when `blocks32 >= 16`, else 16×16.
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let is_ta = ta == Transpose::Trans;
        let is_tb = tb == Transpose::Trans;
        let conj_a = op_a.is_conj();
        let conj_b = op_b.is_conj();
        let beta_is_zero = beta_r == zero;
        let blocks64 = m.div_ceil(64) * n.div_ceil(64);
        let blocks32 = m.div_ceil(32) * n.div_ceil(32);
        if !is_f64 && blocks64 >= 16 && max_smem >= 20_480 {
            let gx = m.div_ceil(64) as u32;
            let gy = n.div_ceil(64) as u32;
            unsafe {
                zgemm_tiled64_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(gx, gy, 1),
                    CubeDim::new_2d(16, 16),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    b_re.as_arg(),
                    b_im.as_arg(),
                    c_re.as_arg(),
                    c_im.as_arg(),
                    InputScalar::new(ar, F::elem_type_native()),
                    InputScalar::new(beta_r, F::elem_type_native()),
                    m as u32,
                    n as u32,
                    k as u32,
                    a_offset as u32,
                    lda as u32,
                    b_offset as u32,
                    ldb as u32,
                    c_offset as u32,
                    ldc as u32,
                    16usize,
                    is_ta,
                    conj_a,
                    is_tb,
                    conj_b,
                    beta_is_zero,
                );
            }
            return;
        }
        let use_tiled32 = if is_f64 {
            blocks32 >= 64
        } else {
            blocks32 >= 16
        };
        if use_tiled32 {
            let gx = m.div_ceil(32) as u32;
            let gy = n.div_ceil(32) as u32;
            unsafe {
                zgemm_tiled32_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(gx, gy, 1),
                    CubeDim::new_2d(16, 16),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    b_re.as_arg(),
                    b_im.as_arg(),
                    c_re.as_arg(),
                    c_im.as_arg(),
                    InputScalar::new(ar, F::elem_type_native()),
                    InputScalar::new(beta_r, F::elem_type_native()),
                    m as u32,
                    n as u32,
                    k as u32,
                    a_offset as u32,
                    lda as u32,
                    b_offset as u32,
                    ldb as u32,
                    c_offset as u32,
                    ldc as u32,
                    is_ta,
                    conj_a,
                    is_tb,
                    conj_b,
                    beta_is_zero,
                );
            }
            return;
        }
        let gx = m.div_ceil(16) as u32;
        let gy = n.div_ceil(16) as u32;
        unsafe {
            zgemm_tiled16_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_2d(16, 16),
                a_re.as_arg(),
                a_im.as_arg(),
                b_re.as_arg(),
                b_im.as_arg(),
                c_re.as_arg(),
                c_im.as_arg(),
                InputScalar::new(ar, F::elem_type_native()),
                InputScalar::new(beta_r, F::elem_type_native()),
                m as u32,
                n as u32,
                k as u32,
                a_offset as u32,
                lda as u32,
                b_offset as u32,
                ldb as u32,
                c_offset as u32,
                ldc as u32,
                is_ta,
                conj_a,
                is_tb,
                conj_b,
                beta_is_zero,
            );
        }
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
        let sa_re = DenseMatrix::<F>::uninit(client, a_rows, a_cols);
        let sa_im = DenseMatrix::<F>::uninit(client, a_rows, a_cols);
        let (cc, cd) = launch_config_1d(a_rows * a_cols);
        unsafe {
            zcopy_scale_submatrix_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a_re.as_arg(),
                a_im.as_arg(),
                sa_re.raw_buf().as_arg(),
                sa_im.raw_buf().as_arg(),
                InputScalar::new(eff_alpha.re, F::elem_type_native()),
                InputScalar::new(eff_alpha.im, F::elem_type_native()),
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
        let sb_re = DenseMatrix::<F>::uninit(client, b_rows, b_cols);
        let sb_im = DenseMatrix::<F>::uninit(client, b_rows, b_cols);
        let (cc, cd) = launch_config_1d(b_rows * b_cols);
        unsafe {
            zcopy_scale_submatrix_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                b_re.as_arg(),
                b_im.as_arg(),
                sb_re.raw_buf().as_arg(),
                sb_im.raw_buf().as_arg(),
                InputScalar::new(eff_alpha.re, F::elem_type_native()),
                InputScalar::new(eff_alpha.im, F::elem_type_native()),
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

/// Complex BLAS Level 3 general matrix-matrix multiplication:
/// `C ← α op_A(A) op_B(B) + β C` (`zgemm` / `cgemm`).
///
/// Exploits the split-SoA `(re, im)` column-major representation of [`ComplexDenseMatrix`] to
/// delegate directly to the tuned real GPU GEMM engine (`gemm_submatrix`):
/// - **4M method** (small/medium matrices, zero workspace): computes the real and imaginary
///   products via 4 real GEMMs (`Re = A_r B_r - s_a s_b A_i B_i`,
///   `Im = s_b A_r B_i + s_a A_i B_r`, where `s_a, s_b ∈ {+1, -1}` encode conjugation).
/// - **3M Gauss method** (large matrices: `m, n, k ≥ 64` and `m·n·k ≥ 2.4×10⁷` in `f64`, or
///   `m, n, k ≥ 256` in `f32`): forms `T_A = A_r + s_a A_i` and `T_B = B_r + s_b B_i` and
///   evaluates `P₁ = A_r B_r`, `P₂ = A_i B_i`, `P₃ = T_A T_B` in 3 real GEMMs (25% FLOP
///   reduction), reconstructing `Re = P₁ - s P₂` and `Im = P₃ - P₁ - s P₂` in a fused epilogue
///   (Higham, 1992; Van Zee & Smith, 2017).
/// - When `α` has a non-zero imaginary part, pre-scales the smaller of `A` or `B` into a compact
///   temporary buffer (`O(mk)` or `O(kn)`) and dispatches through the real-`α` path. When `β` has
///   a non-zero imaginary part, pre-scales `C` in place first.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `op_a`: Transformation [`ComplexOp`] applied to `a` (`NoTrans`, `Trans`, or `ConjTrans`).
/// - `op_b`: Transformation [`ComplexOp`] applied to `b` (`NoTrans`, `Trans`, or `ConjTrans`).
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: Left column-major [`ComplexDenseMatrix`] such that `op_A(A)` has shape `m × k`.
/// - `b`: Right column-major [`ComplexDenseMatrix`] such that `op_B(B)` has shape `k × n`.
/// - `beta`: Complex scalar multiplier `β` applied to `c` (NaN-safe overwrite when `β == 0 + 0i`).
/// - `c`: Column-major `m × n` [`ComplexDenseMatrix`], updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if the inner dimensions `k` of `op_A(A)` and
///   `op_B(B)` do not match, or if `c` does not have shape `m × n`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3 Basic
///   Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
/// - Higham, N. J. (1992). *Stability of a Method for Multiplying Complex Matrices with Three
///   Real Matrix Multiplications*. SIAM J. Matrix Anal. Appl. 13(3), 681–687.
/// - Van Zee, F. G., & Smith, T. M. (2017). *Implementing High-Performance Complex Matrix
///   Multiplication via the 3m and 4m Methods*. ACM Trans. Math. Softw. 44(1), Article 7.
#[allow(clippy::too_many_arguments)]
pub fn zgemm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op_a: ComplexOp,
    op_b: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<F>,
    b: &ComplexDenseMatrix<F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zgemm")?;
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

#[cube]
fn decode_tri_block_z(bid: usize, #[comptime] is_lower: bool) -> (usize, usize) {
    let disc = f32::cast_from(8usize * bid + 1usize);
    let est = (f32::sqrt(disc) - 1.0f32) * 0.5f32;
    let mut r = usize::cast_from(est);
    while (r + 1usize) * (r + 2usize) / 2usize <= bid {
        r += 1usize;
    }
    while r * (r + 1usize) / 2usize > bid {
        r -= 1usize;
    }
    let c = bid - r * (r + 1usize) / 2usize;
    if comptime!(is_lower) { (r, c) } else { (c, r) }
}

/// Single-launch native fused complex `64x64` tiled HERK (`16x16` CTA, `4x4` complex/thread,
/// compact 1D triangular block grid):
/// - `!is_conj_trans`: `C ← alpha * A * Aᴴ + beta * C`
/// - `is_conj_trans`:  `C ← alpha * Aᴴ * A + beta * C`
///
/// Updates ONLY the selected triangle (`Lower` or `Upper`) and zeroes `Im(diag(C))` in-kernel,
/// replacing 5 separate real launches (`2×syrk + 2×gemm_tri + zero_diag`) with 1 launch.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zherk_tiled64_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    alpha_in: InputScalar,
    beta_in: InputScalar,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] bk: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_conj_trans: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha_in.get::<F>();
    let beta = beta_in.get::<F>();
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let (br, bc) = decode_tri_block_z(CUBE_POS_X as usize, is_lower);
    let r0 = br * 64usize;
    let c0 = bc * 64usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;

    let stride = comptime!(65usize);
    let mut sa_re = Shared::<[F]>::new_slice(comptime!(65usize * bk));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(65usize * bk));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(65usize * bk));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(65usize * bk));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r20 = zero;
    let mut i20 = zero;
    let mut r30 = zero;
    let mut i30 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;
    let mut r21 = zero;
    let mut i21 = zero;
    let mut r31 = zero;
    let mut i31 = zero;
    let mut r02 = zero;
    let mut i02 = zero;
    let mut r12 = zero;
    let mut i12 = zero;
    let mut r22 = zero;
    let mut i22 = zero;
    let mut r32 = zero;
    let mut i32 = zero;
    let mut r03 = zero;
    let mut i03 = zero;
    let mut r13 = zero;
    let mut i13 = zero;
    let mut r23 = zero;
    let mut i23 = zero;
    let mut r33 = zero;
    let mut i33 = zero;

    let bk_mask = comptime!(bk - 1usize);
    let bk_rows_step = comptime!(256usize / bk);

    let mut kb = 0usize;
    while kb < k {
        if comptime!(!is_conj_trans) {
            // NoTrans: op(A) = A (no conj), op(A)^H = conj(A)^T -> negate sb_im on load.
            let loc = tid & 63usize;
            let gr = r0 + loc;
            let gc = c0 + loc;
            let mut k_loc = tid >> 6usize;
            while k_loc < bk {
                let gk = kb + k_loc;
                if gr < n && gk < k {
                    let idx = a_off + gr + gk * lda;
                    sa_re[loc + k_loc * stride] = a_re[idx];
                    sa_im[loc + k_loc * stride] = a_im[idx];
                } else {
                    sa_re[loc + k_loc * stride] = zero;
                    sa_im[loc + k_loc * stride] = zero;
                }
                if gc < n && gk < k {
                    let idx = a_off + gc + gk * lda;
                    sb_re[loc + k_loc * stride] = a_re[idx];
                    sb_im[loc + k_loc * stride] = -a_im[idx];
                } else {
                    sb_re[loc + k_loc * stride] = zero;
                    sb_im[loc + k_loc * stride] = zero;
                }
                k_loc += 4usize;
            }
        } else {
            // ConjTrans: op(A) = conj(A)^T -> negate sa_im on load, op(A)^H = A.
            let k_loc = tid & bk_mask;
            let gk = kb + k_loc;
            let mut loc = tid / bk;
            while loc < 64usize {
                let gr = r0 + loc;
                let gc = c0 + loc;
                if gr < n && gk < k {
                    let idx = a_off + gk + gr * lda;
                    sa_re[loc + k_loc * stride] = a_re[idx];
                    sa_im[loc + k_loc * stride] = -a_im[idx];
                } else {
                    sa_re[loc + k_loc * stride] = zero;
                    sa_im[loc + k_loc * stride] = zero;
                }
                if gc < n && gk < k {
                    let idx = a_off + gk + gc * lda;
                    sb_re[loc + k_loc * stride] = a_re[idx];
                    sb_im[loc + k_loc * stride] = a_im[idx];
                } else {
                    sb_re[loc + k_loc * stride] = zero;
                    sb_im[loc + k_loc * stride] = zero;
                }
                loc += bk_rows_step;
            }
        }
        sync_cube();

        let mut kk = 0usize;
        while kk < bk {
            let ko = kk * stride;
            let a0r = sa_re[tx + ko];
            let a0i = sa_im[tx + ko];
            let a1r = sa_re[tx + 16usize + ko];
            let a1i = sa_im[tx + 16usize + ko];
            let a2r = sa_re[tx + 32usize + ko];
            let a2i = sa_im[tx + 32usize + ko];
            let a3r = sa_re[tx + 48usize + ko];
            let a3i = sa_im[tx + 48usize + ko];

            let b0r = sb_re[ty + ko];
            let b0i = sb_im[ty + ko];
            let b1r = sb_re[ty + 16usize + ko];
            let b1i = sb_im[ty + 16usize + ko];
            let b2r = sb_re[ty + 32usize + ko];
            let b2i = sb_im[ty + 32usize + ko];
            let b3r = sb_re[ty + 48usize + ko];
            let b3i = sb_im[ty + 48usize + ko];

            r00 += a0r * b0r - a0i * b0i;
            i00 += a0r * b0i + a0i * b0r;
            r10 += a1r * b0r - a1i * b0i;
            i10 += a1r * b0i + a1i * b0r;
            r20 += a2r * b0r - a2i * b0i;
            i20 += a2r * b0i + a2i * b0r;
            r30 += a3r * b0r - a3i * b0i;
            i30 += a3r * b0i + a3i * b0r;

            r01 += a0r * b1r - a0i * b1i;
            i01 += a0r * b1i + a0i * b1r;
            r11 += a1r * b1r - a1i * b1i;
            i11 += a1r * b1i + a1i * b1r;
            r21 += a2r * b1r - a2i * b1i;
            i21 += a2r * b1i + a2i * b1r;
            r31 += a3r * b1r - a3i * b1i;
            i31 += a3r * b1i + a3i * b1r;

            r02 += a0r * b2r - a0i * b2i;
            i02 += a0r * b2i + a0i * b2r;
            r12 += a1r * b2r - a1i * b2i;
            i12 += a1r * b2i + a1i * b2r;
            r22 += a2r * b2r - a2i * b2i;
            i22 += a2r * b2i + a2i * b2r;
            r32 += a3r * b2r - a3i * b2i;
            i32 += a3r * b2i + a3i * b2r;

            r03 += a0r * b3r - a0i * b3i;
            i03 += a0r * b3i + a0i * b3r;
            r13 += a1r * b3r - a1i * b3i;
            i13 += a1r * b3i + a1i * b3r;
            r23 += a2r * b3r - a2i * b3i;
            i23 += a2r * b3i + a2i * b3r;
            r33 += a3r * b3r - a3i * b3i;
            i33 += a3r * b3i + a3i * b3r;
            kk += 1usize;
        }
        sync_cube();
        kb += bk;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gr2 = gr0 + 32usize;
    let gr3 = gr0 + 48usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;
    let gc2 = gc0 + 32usize;
    let gc3 = gc0 + 48usize;

    if gc0 < n {
        let cb = c_off + gc0 * ldc;
        if gr0 < n
            && if comptime!(is_lower) {
                gr0 >= gc0
            } else {
                gr0 <= gc0
            }
        {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r00
            } else {
                alpha * r00 + beta * c_re[d]
            };
            c_im[d] = if gr0 == gc0 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i00
            } else {
                alpha * i00 + beta * c_im[d]
            };
        }
        if gr1 < n
            && if comptime!(is_lower) {
                gr1 >= gc0
            } else {
                gr1 <= gc0
            }
        {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r10
            } else {
                alpha * r10 + beta * c_re[d]
            };
            c_im[d] = if gr1 == gc0 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i10
            } else {
                alpha * i10 + beta * c_im[d]
            };
        }
        if gr2 < n
            && if comptime!(is_lower) {
                gr2 >= gc0
            } else {
                gr2 <= gc0
            }
        {
            let d = cb + gr2;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r20
            } else {
                alpha * r20 + beta * c_re[d]
            };
            c_im[d] = if gr2 == gc0 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i20
            } else {
                alpha * i20 + beta * c_im[d]
            };
        }
        if gr3 < n
            && if comptime!(is_lower) {
                gr3 >= gc0
            } else {
                gr3 <= gc0
            }
        {
            let d = cb + gr3;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r30
            } else {
                alpha * r30 + beta * c_re[d]
            };
            c_im[d] = if gr3 == gc0 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i30
            } else {
                alpha * i30 + beta * c_im[d]
            };
        }
    }
    if gc1 < n {
        let cb = c_off + gc1 * ldc;
        if gr0 < n
            && if comptime!(is_lower) {
                gr0 >= gc1
            } else {
                gr0 <= gc1
            }
        {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r01
            } else {
                alpha * r01 + beta * c_re[d]
            };
            c_im[d] = if gr0 == gc1 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i01
            } else {
                alpha * i01 + beta * c_im[d]
            };
        }
        if gr1 < n
            && if comptime!(is_lower) {
                gr1 >= gc1
            } else {
                gr1 <= gc1
            }
        {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r11
            } else {
                alpha * r11 + beta * c_re[d]
            };
            c_im[d] = if gr1 == gc1 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i11
            } else {
                alpha * i11 + beta * c_im[d]
            };
        }
        if gr2 < n
            && if comptime!(is_lower) {
                gr2 >= gc1
            } else {
                gr2 <= gc1
            }
        {
            let d = cb + gr2;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r21
            } else {
                alpha * r21 + beta * c_re[d]
            };
            c_im[d] = if gr2 == gc1 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i21
            } else {
                alpha * i21 + beta * c_im[d]
            };
        }
        if gr3 < n
            && if comptime!(is_lower) {
                gr3 >= gc1
            } else {
                gr3 <= gc1
            }
        {
            let d = cb + gr3;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r31
            } else {
                alpha * r31 + beta * c_re[d]
            };
            c_im[d] = if gr3 == gc1 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i31
            } else {
                alpha * i31 + beta * c_im[d]
            };
        }
    }
    if gc2 < n {
        let cb = c_off + gc2 * ldc;
        if gr0 < n
            && if comptime!(is_lower) {
                gr0 >= gc2
            } else {
                gr0 <= gc2
            }
        {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r02
            } else {
                alpha * r02 + beta * c_re[d]
            };
            c_im[d] = if gr0 == gc2 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i02
            } else {
                alpha * i02 + beta * c_im[d]
            };
        }
        if gr1 < n
            && if comptime!(is_lower) {
                gr1 >= gc2
            } else {
                gr1 <= gc2
            }
        {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r12
            } else {
                alpha * r12 + beta * c_re[d]
            };
            c_im[d] = if gr1 == gc2 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i12
            } else {
                alpha * i12 + beta * c_im[d]
            };
        }
        if gr2 < n
            && if comptime!(is_lower) {
                gr2 >= gc2
            } else {
                gr2 <= gc2
            }
        {
            let d = cb + gr2;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r22
            } else {
                alpha * r22 + beta * c_re[d]
            };
            c_im[d] = if gr2 == gc2 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i22
            } else {
                alpha * i22 + beta * c_im[d]
            };
        }
        if gr3 < n
            && if comptime!(is_lower) {
                gr3 >= gc2
            } else {
                gr3 <= gc2
            }
        {
            let d = cb + gr3;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r32
            } else {
                alpha * r32 + beta * c_re[d]
            };
            c_im[d] = if gr3 == gc2 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i32
            } else {
                alpha * i32 + beta * c_im[d]
            };
        }
    }
    if gc3 < n {
        let cb = c_off + gc3 * ldc;
        if gr0 < n
            && if comptime!(is_lower) {
                gr0 >= gc3
            } else {
                gr0 <= gc3
            }
        {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r03
            } else {
                alpha * r03 + beta * c_re[d]
            };
            c_im[d] = if gr0 == gc3 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i03
            } else {
                alpha * i03 + beta * c_im[d]
            };
        }
        if gr1 < n
            && if comptime!(is_lower) {
                gr1 >= gc3
            } else {
                gr1 <= gc3
            }
        {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r13
            } else {
                alpha * r13 + beta * c_re[d]
            };
            c_im[d] = if gr1 == gc3 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i13
            } else {
                alpha * i13 + beta * c_im[d]
            };
        }
        if gr2 < n
            && if comptime!(is_lower) {
                gr2 >= gc3
            } else {
                gr2 <= gc3
            }
        {
            let d = cb + gr2;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r23
            } else {
                alpha * r23 + beta * c_re[d]
            };
            c_im[d] = if gr2 == gc3 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i23
            } else {
                alpha * i23 + beta * c_im[d]
            };
        }
        if gr3 < n
            && if comptime!(is_lower) {
                gr3 >= gc3
            } else {
                gr3 <= gc3
            }
        {
            let d = cb + gr3;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r33
            } else {
                alpha * r33 + beta * c_re[d]
            };
            c_im[d] = if gr3 == gc3 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i33
            } else {
                alpha * i33 + beta * c_im[d]
            };
        }
    }
}

/// Single-launch native fused complex `32x32` tiled HERK (`16x16` CTA, `2x2` complex/thread,
/// `BK = 8`, `8.4 KB f64 / 4.2 KB f32` SMEM — WebGPU-safe and high-occupancy on small `n`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zherk_tiled32_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    alpha_in: InputScalar,
    beta_in: InputScalar,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_conj_trans: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha_in.get::<F>();
    let beta = beta_in.get::<F>();
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let (br, bc) = decode_tri_block_z(CUBE_POS_X as usize, is_lower);
    let r0 = br * 32usize;
    let c0 = bc * 32usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(33usize * 8usize));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(33usize * 8usize));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(33usize * 8usize));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(33usize * 8usize));

    let zero = F::new(0.0_f32);
    let mut r00 = zero;
    let mut i00 = zero;
    let mut r10 = zero;
    let mut i10 = zero;
    let mut r01 = zero;
    let mut i01 = zero;
    let mut r11 = zero;
    let mut i11 = zero;

    let mut kb = 0usize;
    while kb < k {
        if comptime!(!is_conj_trans) {
            let loc = tid & 31usize;
            let k_loc = tid >> 5usize;
            let gr = r0 + loc;
            let gc = c0 + loc;
            let gk = kb + k_loc;
            if gr < n && gk < k {
                let idx = a_off + gr + gk * lda;
                sa_re[loc + k_loc * 33usize] = a_re[idx];
                sa_im[loc + k_loc * 33usize] = a_im[idx];
            } else {
                sa_re[loc + k_loc * 33usize] = zero;
                sa_im[loc + k_loc * 33usize] = zero;
            }
            if gc < n && gk < k {
                let idx = a_off + gc + gk * lda;
                sb_re[loc + k_loc * 33usize] = a_re[idx];
                sb_im[loc + k_loc * 33usize] = -a_im[idx];
            } else {
                sb_re[loc + k_loc * 33usize] = zero;
                sb_im[loc + k_loc * 33usize] = zero;
            }
        } else {
            let k_loc = tid & 7usize;
            let loc = tid >> 3usize;
            let gr = r0 + loc;
            let gc = c0 + loc;
            let gk = kb + k_loc;
            if gr < n && gk < k {
                let idx = a_off + gk + gr * lda;
                sa_re[loc + k_loc * 33usize] = a_re[idx];
                sa_im[loc + k_loc * 33usize] = -a_im[idx];
            } else {
                sa_re[loc + k_loc * 33usize] = zero;
                sa_im[loc + k_loc * 33usize] = zero;
            }
            if gc < n && gk < k {
                let idx = a_off + gk + gc * lda;
                sb_re[loc + k_loc * 33usize] = a_re[idx];
                sb_im[loc + k_loc * 33usize] = a_im[idx];
            } else {
                sb_re[loc + k_loc * 33usize] = zero;
                sb_im[loc + k_loc * 33usize] = zero;
            }
        }
        sync_cube();

        #[unroll]
        for kk in 0..8usize {
            let ko = comptime!(kk * 33usize);
            let a0r = sa_re[tx + ko];
            let a0i = sa_im[tx + ko];
            let a1r = sa_re[tx + 16usize + ko];
            let a1i = sa_im[tx + 16usize + ko];
            let b0r = sb_re[ty + ko];
            let b0i = sb_im[ty + ko];
            let b1r = sb_re[ty + 16usize + ko];
            let b1i = sb_im[ty + 16usize + ko];

            r00 += a0r * b0r - a0i * b0i;
            i00 += a0r * b0i + a0i * b0r;
            r10 += a1r * b0r - a1i * b0i;
            i10 += a1r * b0i + a1i * b0r;
            r01 += a0r * b1r - a0i * b1i;
            i01 += a0r * b1i + a0i * b1r;
            r11 += a1r * b1r - a1i * b1i;
            i11 += a1r * b1i + a1i * b1r;
        }
        sync_cube();
        kb += 8usize;
    }

    let gr0 = r0 + tx;
    let gr1 = gr0 + 16usize;
    let gc0 = c0 + ty;
    let gc1 = gc0 + 16usize;

    if gc0 < n {
        let cb = c_off + gc0 * ldc;
        if gr0 < n
            && if comptime!(is_lower) {
                gr0 >= gc0
            } else {
                gr0 <= gc0
            }
        {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r00
            } else {
                alpha * r00 + beta * c_re[d]
            };
            c_im[d] = if gr0 == gc0 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i00
            } else {
                alpha * i00 + beta * c_im[d]
            };
        }
        if gr1 < n
            && if comptime!(is_lower) {
                gr1 >= gc0
            } else {
                gr1 <= gc0
            }
        {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r10
            } else {
                alpha * r10 + beta * c_re[d]
            };
            c_im[d] = if gr1 == gc0 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i10
            } else {
                alpha * i10 + beta * c_im[d]
            };
        }
    }
    if gc1 < n {
        let cb = c_off + gc1 * ldc;
        if gr0 < n
            && if comptime!(is_lower) {
                gr0 >= gc1
            } else {
                gr0 <= gc1
            }
        {
            let d = cb + gr0;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r01
            } else {
                alpha * r01 + beta * c_re[d]
            };
            c_im[d] = if gr0 == gc1 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i01
            } else {
                alpha * i01 + beta * c_im[d]
            };
        }
        if gr1 < n
            && if comptime!(is_lower) {
                gr1 >= gc1
            } else {
                gr1 <= gc1
            }
        {
            let d = cb + gr1;
            c_re[d] = if comptime!(beta_is_zero) {
                alpha * r11
            } else {
                alpha * r11 + beta * c_re[d]
            };
            c_im[d] = if gr1 == gc1 {
                zero
            } else if comptime!(beta_is_zero) {
                alpha * i11
            } else {
                alpha * i11 + beta * c_im[d]
            };
        }
    }
}

/// High-occupancy `16×16` single-launch native fused complex HERK with compact 1D triangular grid
/// (`16×16` CTA, `1×1` complex/thread, `BK = 16`, SMEM `8.7 KB` f64 / `4.35 KB` f32, 4 storage
/// buffers). Saturates all SMs with zero FP64 register pressure on small/medium sparse fronts.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zherk_tiled16_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    alpha_in: InputScalar,
    beta_in: InputScalar,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] is_lower: bool,
    #[comptime] is_conj_trans: bool,
    #[comptime] beta_is_zero: bool,
) {
    let alpha = alpha_in.get::<F>();
    let beta = beta_in.get::<F>();
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let (br, bc) = decode_tri_block_z(CUBE_POS_X as usize, is_lower);
    let r0 = br * 16usize;
    let c0 = bc * 16usize;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;

    let stride = comptime!(17usize);
    let mut sa_re = Shared::<[F]>::new_slice(comptime!(17usize * 16usize));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(17usize * 16usize));
    let mut sb_re = Shared::<[F]>::new_slice(comptime!(17usize * 16usize));
    let mut sb_im = Shared::<[F]>::new_slice(comptime!(17usize * 16usize));

    let zero = F::new(0.0_f32);
    let mut acc_r = zero;
    let mut acc_i = zero;

    let mut kb = 0usize;
    while kb < k {
        if comptime!(!is_conj_trans) {
            // NoTrans: A[r, k] * conj(A[c, k])
            let gk = kb + ty;
            let gr = r0 + tx;
            if gr < n && gk < k {
                let idx = a_off + gr + gk * lda;
                sa_re[tx + ty * stride] = a_re[idx];
                sa_im[tx + ty * stride] = a_im[idx];
            } else {
                sa_re[tx + ty * stride] = zero;
                sa_im[tx + ty * stride] = zero;
            }
            let gc = c0 + tx;
            if gc < n && gk < k {
                let idx = a_off + gc + gk * lda;
                sb_re[tx + ty * stride] = a_re[idx];
                sb_im[tx + ty * stride] = -a_im[idx];
            } else {
                sb_re[tx + ty * stride] = zero;
                sb_im[tx + ty * stride] = zero;
            }
        } else {
            // ConjTrans: conj(A[k, r]) * A[k, c]
            let gk = kb + tx;
            let gr = r0 + ty;
            if gr < n && gk < k {
                let idx = a_off + gk + gr * lda;
                sa_re[ty + tx * stride] = a_re[idx];
                sa_im[ty + tx * stride] = -a_im[idx];
            } else {
                sa_re[ty + tx * stride] = zero;
                sa_im[ty + tx * stride] = zero;
            }
            let gc = c0 + ty;
            if gc < n && gk < k {
                let idx = a_off + gk + gc * lda;
                sb_re[ty + tx * stride] = a_re[idx];
                sb_im[ty + tx * stride] = a_im[idx];
            } else {
                sb_re[ty + tx * stride] = zero;
                sb_im[ty + tx * stride] = zero;
            }
        }
        sync_cube();

        #[unroll]
        for kk in 0..16usize {
            let ko = comptime!(kk * 17usize);
            let a_r = sa_re[tx + ko];
            let a_i = sa_im[tx + ko];
            let b_r = sb_re[ty + ko];
            let b_i = sb_im[ty + ko];
            acc_r += a_r * b_r - a_i * b_i;
            acc_i += a_r * b_i + a_i * b_r;
        }
        sync_cube();
        kb += 16usize;
    }

    let gr = r0 + tx;
    let gc = c0 + ty;
    if gr < n
        && gc < n
        && if comptime!(is_lower) {
            gr >= gc
        } else {
            gr <= gc
        }
    {
        let d = c_off + gr + gc * ldc;
        c_re[d] = if comptime!(beta_is_zero) {
            alpha * acc_r
        } else {
            alpha * acc_r + beta * c_re[d]
        };
        c_im[d] = if gr == gc {
            zero
        } else if comptime!(beta_is_zero) {
            alpha * acc_i
        } else {
            alpha * acc_i + beta * c_im[d]
        };
    }
}

/// Internal submatrix Hermitian rank-`k` update (`zherk`):
/// - `NoTrans`: `C ← α A Aᴴ + β C`
/// - `ConjTrans`: `C ← α Aᴴ A + β C`
///
/// Updates ONLY the triangle selected by `uplo`, zeroing the imaginary part of the diagonal of `C`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zherk_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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
                zscale_tri_submatrix_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    c_re.as_arg(),
                    c_im.as_arg(),
                    InputScalar::new(beta, F::elem_type_native()),
                    InputScalar::new(zero, F::elem_type_native()),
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
            zero_diag_submatrix_kernel::launch_unchecked::<F>(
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

    // Single-launch native fused complex tiled HERK for small/medium and sparse fronts
    // (eliminates 5-kernel real split and halves A/C memory traffic).
    // - f64 avoids 4×4 complex accumulators (32 f64 regs) to prevent spills; uses 16×16 for
    //   `tri32 < 64` (`n <= 320`) to saturate all SMs and 32×32 above that.
    // - f32 uses 64×64 when `tri64 >= 16` (`n >= 321`), 32×32 when `tri32 >= 16` (`n >= 161`),
    //   else 16×16.
    let is_f64 = core::mem::size_of::<F>() == 8;
    let is_conj_trans = matches!(op, ComplexOp::ConjTrans | ComplexOp::Trans);
    let f32_unaligned = !is_f64
        && ((n & 3) != 0
            || (is_conj_trans && (k & 3) != 0)
            || (a_offset & 3) != 0
            || (lda & 3) != 0
            || (c_offset & 3) != 0
            || (ldc & 3) != 0
            || (a_re.len & 3) != 0
            || (c_re.len & 3) != 0);
    // Keep small/medium and CUDA-graph-captured sparse fronts on single-launch fused `zherk_tiled`
    // kernels, while routing large dense trailing updates (`n >= 512 && k >= 128`, such as `zpotrf`)
    // through high-throughput real `syrk_submatrix` + `gemm_tri_submatrix` (~700 GF/s f64, ~20 TF/s f32).
    let use_real_syrk = !client.is_capturing()
        && !f32_unaligned
        && if is_f64 {
            n >= 256 && k >= 128
        } else {
            n >= 512 && k >= 128
        };
    if !use_real_syrk {
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let beta_is_zero = beta == zero;
        let t64 = n.div_ceil(64);
        let tri64 = t64 * (t64 + 1) / 2;
        let t32 = n.div_ceil(32);
        let tri32 = t32 * (t32 + 1) / 2;
        if !is_f64 && tri64 >= 16 && max_smem >= 20_480 {
            unsafe {
                zherk_tiled64_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(tri64 as u32, 1, 1),
                    CubeDim::new_2d(16, 16),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    c_re.as_arg(),
                    c_im.as_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    n as u32,
                    k as u32,
                    a_offset as u32,
                    lda as u32,
                    c_offset as u32,
                    ldc as u32,
                    16usize,
                    is_lower,
                    is_conj_trans,
                    beta_is_zero,
                );
            }
            return;
        }
        let use_tiled32 = if is_f64 { tri32 >= 64 } else { tri32 >= 16 };
        if use_tiled32 {
            unsafe {
                zherk_tiled32_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(tri32 as u32, 1, 1),
                    CubeDim::new_2d(16, 16),
                    a_re.as_arg(),
                    a_im.as_arg(),
                    c_re.as_arg(),
                    c_im.as_arg(),
                    InputScalar::new(alpha, F::elem_type_native()),
                    InputScalar::new(beta, F::elem_type_native()),
                    n as u32,
                    k as u32,
                    a_offset as u32,
                    lda as u32,
                    c_offset as u32,
                    ldc as u32,
                    is_lower,
                    is_conj_trans,
                    beta_is_zero,
                );
            }
            return;
        }
        let t16 = n.div_ceil(16);
        let tri16 = t16 * (t16 + 1) / 2;
        unsafe {
            zherk_tiled16_kernel::launch_unchecked::<F>(
                client,
                CubeCount::Static(tri16 as u32, 1, 1),
                CubeDim::new_2d(16, 16),
                a_re.as_arg(),
                a_im.as_arg(),
                c_re.as_arg(),
                c_im.as_arg(),
                InputScalar::new(alpha, F::elem_type_native()),
                InputScalar::new(beta, F::elem_type_native()),
                n as u32,
                k as u32,
                a_offset as u32,
                lda as u32,
                c_offset as u32,
                ldc as u32,
                is_lower,
                is_conj_trans,
                beta_is_zero,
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
        zero_diag_submatrix_kernel::launch_unchecked::<F>(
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

/// Complex BLAS Level 3 Hermitian rank-`k` update (`zherk` / `cherk`):
/// - [`ComplexOp::NoTrans`]: `C ← α A Aᴴ + β C`
/// - [`ComplexOp::ConjTrans`]: `C ← α Aᴴ A + β C`
///
/// Updates a Hermitian matrix `C = Cᴴ` in place by computing only the active triangle selected by
/// `uplo` (leaving the opposite triangle untouched). Exploits split-SoA storage by evaluating the
/// symmetric real part (`α (op(A_r) op(A_r)ᵀ + op(A_i) op(A_i)ᵀ) + β C_r`) via two real
/// `syrk_submatrix` calls and the skew-symmetric imaginary part (`±α (A_i A_rᵀ - A_r A_iᵀ)`) via
/// two triangular `gemm_tri_submatrix` calls, then explicitly zeroing `Im(diag(C))` to enforce a
/// strictly real Hermitian diagonal.
///
/// Because `α` and `β` must be real scalars to preserve Hermiticity (`(α A Aᴴ + β C)ᴴ = α A Aᴴ +
/// β C`), both take type `F`. Contrast with [`zsyrk`], which computes the unconjugated
/// complex-symmetric rank-`k` update `C ← α A Aᵀ + β C` with complex scalars `α, β`.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `uplo`: Active triangle [`Uplo`] of `c` to read and overwrite (`Uplo::Lower` or
///   `Uplo::Upper`).
/// - `op`: Matrix operation [`ComplexOp`]: must be [`ComplexOp::NoTrans`] (`A` is `n × k`) or
///   [`ComplexOp::ConjTrans`] (`A` is `k × n`). [`ComplexOp::Trans`] is rejected.
/// - `alpha`: Real scalar multiplier `α`.
/// - `a`: Column-major [`ComplexDenseMatrix`] of shape `n × k` (`NoTrans`) or `k × n`
///   (`ConjTrans`).
/// - `beta`: Real scalar multiplier `β` applied to the active triangle of `c` (NaN-safe overwrite
///   when `β == 0`).
/// - `c`: Square `n × n` column-major [`ComplexDenseMatrix`] whose active `uplo` triangle is
///   updated in place with a strictly real diagonal.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `op == ComplexOp::Trans`.
/// - [`LibreSparseError::DimensionMismatch`] if `c` is not square or `c.nrows() != n`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3 Basic
///   Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.). SIAM.
#[allow(clippy::too_many_arguments)]
pub fn zherk<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    op: ComplexOp,
    alpha: F,
    a: &ComplexDenseMatrix<F>,
    beta: F,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zherk")?;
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

/// Internal submatrix complex-symmetric rank-`k` update (`zsyrk`):
/// - `NoTrans`: `C ← α A Aᵀ + β C`
/// - `Trans`: `C ← α Aᵀ A + β C`
#[allow(clippy::too_many_arguments)]
pub(crate) fn zsyrk_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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
                zscale_tri_submatrix_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    c_re.as_arg(),
                    c_im.as_arg(),
                    InputScalar::new(beta.re, F::elem_type_native()),
                    InputScalar::new(beta.im, F::elem_type_native()),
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
            zscale_tri_submatrix_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                c_re.as_arg(),
                c_im.as_arg(),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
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
        let sa_re = DenseMatrix::<F>::uninit(client, a_rows, a_cols);
        let sa_im = DenseMatrix::<F>::uninit(client, a_rows, a_cols);
        let (cc, cd) = launch_config_1d(a_rows * a_cols);
        unsafe {
            zcopy_scale_submatrix_kernel::launch_unchecked::<F>(
                client,
                cc,
                cd,
                a_re.as_arg(),
                a_im.as_arg(),
                sa_re.raw_buf().as_arg(),
                sa_im.raw_buf().as_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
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

/// Complex BLAS Level 3 complex-symmetric rank-`k` update (`zsyrk` / `csyrk`):
/// - [`ComplexOp::NoTrans`]: `C ← α A Aᵀ + β C`
/// - [`ComplexOp::Trans`]: `C ← α Aᵀ A + β C`
///
/// Updates a complex-symmetric matrix (`C = Cᵀ ≠ Cᴴ`, ubiquitous in frequency-domain Helmholtz,
/// Maxwell with PML/lossy media, acoustic scattering, and RF/circuit impedance modeling) in place
/// by reading and writing only the triangle selected by `uplo`. Exploits split-SoA storage by
/// evaluating `Re(A Aᵀ) = A_r A_rᵀ - A_i A_iᵀ` via two real `syrk_submatrix` calls and
/// `Im(A Aᵀ) = A_r A_iᵀ + A_i A_rᵀ` via two triangular `gemm_tri_submatrix` calls (pre-scaling a
/// compact copy of `A` when `Im(α) ≠ 0`, and pre-scaling `C` when `Im(β) ≠ 0`).
///
/// Unlike [`zherk`], both `α` and `β` are general complex scalars (`Complex<F>`), the diagonal of
/// `C` remains complex-valued, and transposition is unconjugated (`Aᵀ`). Use [`zherk`] for
/// Hermitian rank-`k` updates (`A Aᴴ` / `Aᴴ A`).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `uplo`: Active triangle [`Uplo`] of `c` to read and overwrite (`Uplo::Lower` or
///   `Uplo::Upper`).
/// - `op`: Matrix operation [`ComplexOp`]: must be [`ComplexOp::NoTrans`] (`A` is `n × k`) or
///   [`ComplexOp::Trans`] (`A` is `k × n`). [`ComplexOp::ConjTrans`] is rejected.
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: Column-major [`ComplexDenseMatrix`] of shape `n × k` (`NoTrans`) or `k × n` (`Trans`).
/// - `beta`: Complex scalar multiplier `β` applied to the active triangle of `c` (NaN-safe
///   overwrite when `β == 0 + 0i`).
/// - `c`: Square `n × n` column-major [`ComplexDenseMatrix`] whose active `uplo` triangle is
///   updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::InvalidConfig`] if `op == ComplexOp::ConjTrans`.
/// - [`LibreSparseError::DimensionMismatch`] if `c` is not square or `c.nrows() != n`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3 Basic
///   Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
/// - Anderson, E., et al. (1999). *LAPACK Users' Guide* (3rd ed.). SIAM.
#[allow(clippy::too_many_arguments)]
pub fn zsyrk<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zsyrk")?;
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
    a_re: &[F],
    a_im: &[F],
    b_re: &mut [F],
    b_im: &mut [F],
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

    let mut sa_re = Shared::<[F]>::new_slice(ZTRSM_TILE_MAX * ZTRSM_SMEM_STRIDE);
    let mut sa_im = Shared::<[F]>::new_slice(ZTRSM_TILE_MAX * ZTRSM_SMEM_STRIDE);
    let mut s_row_re = Shared::<[F]>::new_slice(16usize);
    let mut s_row_im = Shared::<[F]>::new_slice(16usize);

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
                sa_re[r + c * ZTRSM_SMEM_STRIDE] =
                    cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                sa_im[r + c * ZTRSM_SMEM_STRIDE] =
                    cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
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
    let mut b0r = F::new(0.0_f32);
    let mut b0i = F::new(0.0_f32);
    let mut b1r = F::new(0.0_f32);
    let mut b1i = F::new(0.0_f32);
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
    a_re: &[F],
    a_im: &[F],
    b_re: &mut [F],
    b_im: &mut [F],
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

    let mut sa_re = Shared::<[F]>::new_slice(ZTRSM_TILE_MAX * ZTRSM_SMEM_STRIDE);
    let mut sa_im = Shared::<[F]>::new_slice(ZTRSM_TILE_MAX * ZTRSM_SMEM_STRIDE);
    let mut s_col_re = Shared::<[F]>::new_slice(32usize);
    let mut s_col_im = Shared::<[F]>::new_slice(32usize);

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
                sa_re[r + c * ZTRSM_SMEM_STRIDE] =
                    cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                sa_im[r + c * ZTRSM_SMEM_STRIDE] =
                    cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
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
    let mut b0r = F::new(0.0_f32);
    let mut b0i = F::new(0.0_f32);
    let mut b1r = F::new(0.0_f32);
    let mut b1i = F::new(0.0_f32);
    let mut b2r = F::new(0.0_f32);
    let mut b2i = F::new(0.0_f32);
    let mut b3r = F::new(0.0_f32);
    let mut b3i = F::new(0.0_f32);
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

/// Warp-shuffle fused complex Left-TRSM macro-panel kernel (`op(A) * X = B`, `m <= macro_blk`):
/// `32x8` CTA (`8 * cols_per_warp` columns of `B` per CTA), solving `32`-row sub-blocks in
/// registers via `plane_shuffle` (zero barriers inside each `32`-row solve) and updating
/// remaining rows of the macro-panel in SMEM. Supports `cols_per_warp = 1` (`8` cols/CTA) and
/// `cols_per_warp = 2` (`16` cols/CTA, halving `A` reads and doubling register ILP in `f32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
fn ztrsm_left_fused_panel_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    b_re: &mut [F],
    b_im: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    m_u32: u32,
    n_u32: u32,
    #[comptime] macro_blk: usize,
    #[comptime] cols_per_warp: usize,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_conj: bool,
    #[comptime] is_unit: bool,
) {
    let jb = m_u32 as usize;
    let n = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let a_off = a_off_u32 as usize;
    let b_off = b_off_u32 as usize;

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let cols_per_cta = comptime!(8usize * cols_per_warp);
    let col0 = (CUBE_POS_X as usize) * cols_per_cta;
    let wcol0 = col0 + warp * cols_per_warp;
    let sb_stride = comptime!(macro_blk + 1usize);
    let sb_w0 = (warp * cols_per_warp) * sb_stride;
    let sb_w1 = sb_w0 + sb_stride;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut sb_re =
        Shared::<[F]>::new_slice(comptime!(8usize * cols_per_warp * (macro_blk + 1usize)));
    let mut sb_im =
        Shared::<[F]>::new_slice(comptime!(8usize * cols_per_warp * (macro_blk + 1usize)));

    // Coalesced load of B[0..jb, wcol0..wcol0+cols_per_warp] into sb.
    if wcol0 < n {
        let g_col = b_off + wcol0 * ldb;
        let mut r = lane;
        while r < jb {
            sb_re[sb_w0 + r] = b_re[g_col + r];
            sb_im[sb_w0 + r] = b_im[g_col + r];
            r += 32usize;
        }
    }
    if comptime!(cols_per_warp == 2usize) {
        let wcol1 = wcol0 + 1usize;
        if wcol1 < n {
            let g_col = b_off + wcol1 * ldb;
            let mut r = lane;
            while r < jb {
                sb_re[sb_w1 + r] = b_re[g_col + r];
                sb_im[sb_w1 + r] = b_im[g_col + r];
                r += 32usize;
            }
        }
    }
    sync_cube();

    let num_panels = (jb + 31usize) / 32usize;
    let mut p_step = 0usize;
    while p_step < num_panels {
        let p_idx = if comptime!(op_is_lower) {
            p_step
        } else {
            num_panels - 1usize - p_step
        };
        let p0 = p_idx * 32usize;
        let mut pb = jb - p0;
        if pb > 32usize {
            pb = 32usize;
        }

        // 1. Load diagonal block op(A)[p0..p0+pb, p0..p0+pb] into sa[c * 33 + r].
        if comptime!(!is_trans) {
            if lane < pb {
                let mut c = warp;
                while c < pb {
                    let src = a_off + (p0 + lane) + (p0 + c) * lda;
                    let ar = a_re[src];
                    let mut ai = a_im[src];
                    if comptime!(is_conj) {
                        ai = -ai;
                    }
                    if comptime!(!is_unit) && lane == c {
                        sa_re[c * 33usize + lane] =
                            cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                        sa_im[c * 33usize + lane] =
                            cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                    } else {
                        sa_re[c * 33usize + lane] = ar;
                        sa_im[c * 33usize + lane] = ai;
                    }
                    c += 8usize;
                }
            }
        } else if lane < pb {
            let mut r = warp;
            while r < pb {
                let src = a_off + (p0 + lane) + (p0 + r) * lda;
                let ar = a_re[src];
                let mut ai = a_im[src];
                if comptime!(is_conj) {
                    ai = -ai;
                }
                if comptime!(!is_unit) && r == lane {
                    sa_re[lane * 33usize + r] =
                        cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                    sa_im[lane * 33usize + r] =
                        cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                } else {
                    sa_re[lane * 33usize + r] = ar;
                    sa_im[lane * 33usize + r] = ai;
                }
                r += 8usize;
            }
        }
        sync_cube();

        // 2. Solve op(A_pp) * X_p = B_p in registers via plane_shuffle (zero barriers).
        if wcol0 < n {
            let inv_dr = if comptime!(!is_unit) && lane < pb {
                sa_re[lane * 33usize + lane]
            } else {
                F::new(1.0_f32)
            };
            let inv_di = if comptime!(!is_unit) && lane < pb {
                sa_im[lane * 33usize + lane]
            } else {
                F::new(0.0_f32)
            };
            if comptime!(cols_per_warp == 2usize) {
                let has1 = wcol0 + 1usize < n;
                let mut xr0 = if lane < pb {
                    sb_re[sb_w0 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let mut xi0 = if lane < pb {
                    sb_im[sb_w0 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let mut xr1 = if has1 && lane < pb {
                    sb_re[sb_w1 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let mut xi1 = if has1 && lane < pb {
                    sb_im[sb_w1 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };

                if comptime!(op_is_lower) {
                    let mut k = 0usize;
                    while k < pb {
                        if comptime!(!is_unit) {
                            if lane == k {
                                let t0r = fma(xr0, inv_dr, -xi0 * inv_di);
                                let t0i = fma(xr0, inv_di, xi0 * inv_dr);
                                xr0 = t0r;
                                xi0 = t0i;
                                let t1r = fma(xr1, inv_dr, -xi1 * inv_di);
                                let t1i = fma(xr1, inv_di, xi1 * inv_dr);
                                xr1 = t1r;
                                xi1 = t1i;
                            }
                        }
                        let x0r = plane_shuffle(xr0, k as u32);
                        let x0i = plane_shuffle(xi0, k as u32);
                        let x1r = plane_shuffle(xr1, k as u32);
                        let x1i = plane_shuffle(xi1, k as u32);
                        if lane > k && lane < pb {
                            let ar = sa_re[k * 33usize + lane];
                            let ai = sa_im[k * 33usize + lane];
                            xr0 = fma(-ar, x0r, fma(ai, x0i, xr0));
                            xi0 = fma(-ar, x0i, fma(-ai, x0r, xi0));
                            xr1 = fma(-ar, x1r, fma(ai, x1i, xr1));
                            xi1 = fma(-ar, x1i, fma(-ai, x1r, xi1));
                        }
                        k += 1usize;
                    }
                } else {
                    let mut step = 0usize;
                    while step < pb {
                        let k = pb - 1usize - step;
                        if comptime!(!is_unit) {
                            if lane == k {
                                let t0r = fma(xr0, inv_dr, -xi0 * inv_di);
                                let t0i = fma(xr0, inv_di, xi0 * inv_dr);
                                xr0 = t0r;
                                xi0 = t0i;
                                let t1r = fma(xr1, inv_dr, -xi1 * inv_di);
                                let t1i = fma(xr1, inv_di, xi1 * inv_dr);
                                xr1 = t1r;
                                xi1 = t1i;
                            }
                        }
                        let x0r = plane_shuffle(xr0, k as u32);
                        let x0i = plane_shuffle(xi0, k as u32);
                        let x1r = plane_shuffle(xr1, k as u32);
                        let x1i = plane_shuffle(xi1, k as u32);
                        if lane < k {
                            let ar = sa_re[k * 33usize + lane];
                            let ai = sa_im[k * 33usize + lane];
                            xr0 = fma(-ar, x0r, fma(ai, x0i, xr0));
                            xi0 = fma(-ar, x0i, fma(-ai, x0r, xi0));
                            xr1 = fma(-ar, x1r, fma(ai, x1i, xr1));
                            xi1 = fma(-ar, x1i, fma(-ai, x1r, xi1));
                        }
                        step += 1usize;
                    }
                }
                if lane < pb {
                    sb_re[sb_w0 + p0 + lane] = xr0;
                    sb_im[sb_w0 + p0 + lane] = xi0;
                    if has1 {
                        sb_re[sb_w1 + p0 + lane] = xr1;
                        sb_im[sb_w1 + p0 + lane] = xi1;
                    }
                }
            } else {
                let mut xr = if lane < pb {
                    sb_re[sb_w0 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let mut xi = if lane < pb {
                    sb_im[sb_w0 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };

                if comptime!(op_is_lower) {
                    let mut k = 0usize;
                    while k < pb {
                        if comptime!(!is_unit) {
                            if lane == k {
                                let tr = fma(xr, inv_dr, -xi * inv_di);
                                let ti = fma(xr, inv_di, xi * inv_dr);
                                xr = tr;
                                xi = ti;
                            }
                        }
                        let xkr = plane_shuffle(xr, k as u32);
                        let xki = plane_shuffle(xi, k as u32);
                        if lane > k && lane < pb {
                            let ar = sa_re[k * 33usize + lane];
                            let ai = sa_im[k * 33usize + lane];
                            xr = fma(-ar, xkr, fma(ai, xki, xr));
                            xi = fma(-ar, xki, fma(-ai, xkr, xi));
                        }
                        k += 1usize;
                    }
                } else {
                    let mut step = 0usize;
                    while step < pb {
                        let k = pb - 1usize - step;
                        if comptime!(!is_unit) {
                            if lane == k {
                                let tr = fma(xr, inv_dr, -xi * inv_di);
                                let ti = fma(xr, inv_di, xi * inv_dr);
                                xr = tr;
                                xi = ti;
                            }
                        }
                        let xkr = plane_shuffle(xr, k as u32);
                        let xki = plane_shuffle(xi, k as u32);
                        if lane < k {
                            let ar = sa_re[k * 33usize + lane];
                            let ai = sa_im[k * 33usize + lane];
                            xr = fma(-ar, xkr, fma(ai, xki, xr));
                            xi = fma(-ar, xki, fma(-ai, xkr, xi));
                        }
                        step += 1usize;
                    }
                }

                if lane < pb {
                    sb_re[sb_w0 + p0 + lane] = xr;
                    sb_im[sb_w0 + p0 + lane] = xi;
                }
            }
        }
        sync_cube();

        // 3. In-SMEM GEMM update of remaining 32-row blocks in this macro-panel.
        let mut r0 = 0usize;
        let mut r_limit = p0;
        if comptime!(op_is_lower) {
            r0 = p0 + 32usize;
            r_limit = jb;
        }
        while r0 < r_limit {
            let mut rb = r_limit - r0;
            if rb > 32usize {
                rb = 32usize;
            }
            // Load op(A)[r0..r0+rb, p0..p0+pb] into sa[k * 33 + r_loc].
            if comptime!(!is_trans) {
                if lane < rb {
                    let mut k = warp;
                    while k < pb {
                        let src = a_off + (r0 + lane) + (p0 + k) * lda;
                        sa_re[k * 33usize + lane] = a_re[src];
                        let v = a_im[src];
                        sa_im[k * 33usize + lane] = if comptime!(is_conj) { -v } else { v };
                        k += 8usize;
                    }
                }
            } else if lane < pb {
                let mut r_loc = warp;
                while r_loc < rb {
                    let src = a_off + (p0 + lane) + (r0 + r_loc) * lda;
                    sa_re[lane * 33usize + r_loc] = a_re[src];
                    let v = a_im[src];
                    sa_im[lane * 33usize + r_loc] = if comptime!(is_conj) { -v } else { v };
                    r_loc += 8usize;
                }
            }
            sync_cube();

            if wcol0 < n && lane < rb {
                if comptime!(cols_per_warp == 2usize) {
                    let has1 = wcol0 + 1usize < n;
                    let mut acc0_r = sb_re[sb_w0 + r0 + lane];
                    let mut acc0_i = sb_im[sb_w0 + r0 + lane];
                    let mut acc1_r = if has1 {
                        sb_re[sb_w1 + r0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut acc1_i = if has1 {
                        sb_im[sb_w1 + r0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut k = 0usize;
                    while k < pb {
                        let ar = sa_re[k * 33usize + lane];
                        let ai = sa_im[k * 33usize + lane];
                        let x0r = sb_re[sb_w0 + p0 + k];
                        let x0i = sb_im[sb_w0 + p0 + k];
                        acc0_r = fma(-ar, x0r, fma(ai, x0i, acc0_r));
                        acc0_i = fma(-ar, x0i, fma(-ai, x0r, acc0_i));
                        if has1 {
                            let x1r = sb_re[sb_w1 + p0 + k];
                            let x1i = sb_im[sb_w1 + p0 + k];
                            acc1_r = fma(-ar, x1r, fma(ai, x1i, acc1_r));
                            acc1_i = fma(-ar, x1i, fma(-ai, x1r, acc1_i));
                        }
                        k += 1usize;
                    }
                    sb_re[sb_w0 + r0 + lane] = acc0_r;
                    sb_im[sb_w0 + r0 + lane] = acc0_i;
                    if has1 {
                        sb_re[sb_w1 + r0 + lane] = acc1_r;
                        sb_im[sb_w1 + r0 + lane] = acc1_i;
                    }
                } else {
                    let mut acc_r = sb_re[sb_w0 + r0 + lane];
                    let mut acc_i = sb_im[sb_w0 + r0 + lane];
                    let mut k = 0usize;
                    while k < pb {
                        let xr = sb_re[sb_w0 + p0 + k];
                        let xi = sb_im[sb_w0 + p0 + k];
                        let ar = sa_re[k * 33usize + lane];
                        let ai = sa_im[k * 33usize + lane];
                        acc_r = fma(-ar, xr, fma(ai, xi, acc_r));
                        acc_i = fma(-ar, xi, fma(-ai, xr, acc_i));
                        k += 1usize;
                    }
                    sb_re[sb_w0 + r0 + lane] = acc_r;
                    sb_im[sb_w0 + r0 + lane] = acc_i;
                }
            }
            sync_cube();
            r0 += 32usize;
        }
        p_step += 1usize;
    }

    // Coalesced store of B[0..jb, wcol0..wcol0+cols_per_warp].
    if wcol0 < n {
        let g_col = b_off + wcol0 * ldb;
        let mut r = lane;
        while r < jb {
            b_re[g_col + r] = sb_re[sb_w0 + r];
            b_im[g_col + r] = sb_im[sb_w0 + r];
            r += 32usize;
        }
    }
    if comptime!(cols_per_warp == 2usize) {
        let wcol1 = wcol0 + 1usize;
        if wcol1 < n {
            let g_col = b_off + wcol1 * ldb;
            let mut r = lane;
            while r < jb {
                b_re[g_col + r] = sb_re[sb_w1 + r];
                b_im[g_col + r] = sb_im[sb_w1 + r];
                r += 32usize;
            }
        }
    }
}

/// Warp-shuffle fused complex Right-TRSM macro-panel kernel (`X * op(A) = B`, `n <= macro_blk`):
/// `32x8` CTA (`8 * rows_per_warp` rows of `B` per CTA), solving `32`-col sub-blocks in registers
/// via `plane_shuffle` (zero barriers inside each `32`-col solve) and updating remaining columns
/// of the macro-panel in SMEM. Supports `rows_per_warp = 1` (`8` rows/CTA) and `rows_per_warp = 2`
/// (`16` rows/CTA, halving `A` reads and doubling register ILP in `f32`).
#[cube(launch_unchecked)]
#[allow(
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::collapsible_if
)]
fn ztrsm_right_fused_panel_kernel<F: Float>(
    a_re: &[F],
    a_im: &[F],
    b_re: &mut [F],
    b_im: &mut [F],
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    m_u32: u32,
    n_u32: u32,
    #[comptime] macro_blk: usize,
    #[comptime] rows_per_warp: usize,
    #[comptime] op_is_lower: bool,
    #[comptime] is_trans: bool,
    #[comptime] is_conj: bool,
    #[comptime] is_unit: bool,
) {
    let m = m_u32 as usize;
    let jb = n_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let a_off = a_off_u32 as usize;
    let b_off = b_off_u32 as usize;

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;
    let rows_per_cta = comptime!(8usize * rows_per_warp);
    let row0 = (CUBE_POS_X as usize) * rows_per_cta;
    let mut nr = 0usize;
    if row0 < m {
        nr = m - row0;
        if nr > rows_per_cta {
            nr = rows_per_cta;
        }
    }
    let wrow0 = row0 + warp * rows_per_warp;
    let sb_stride = comptime!(macro_blk + 1usize);
    let sb_w0 = (warp * rows_per_warp) * sb_stride;
    let sb_w1 = sb_w0 + sb_stride;

    let mut sa_re = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut sa_im = Shared::<[F]>::new_slice(comptime!(32usize * 33usize));
    let mut sb_re =
        Shared::<[F]>::new_slice(comptime!(8usize * rows_per_warp * (macro_blk + 1usize)));
    let mut sb_im =
        Shared::<[F]>::new_slice(comptime!(8usize * rows_per_warp * (macro_blk + 1usize)));

    // Coalesced load of B[row0..row0+nr, 0..jb] into sb[r_loc * sb_stride + col].
    let r_mask = comptime!(rows_per_cta - 1usize);
    let c_shift = comptime!(if rows_per_warp == 2usize {
        4usize
    } else {
        3usize
    });
    let c_step = comptime!(256usize / rows_per_cta);
    let r_load = tid & r_mask;
    let mut c_load = tid >> c_shift;
    while c_load < jb {
        if r_load < nr {
            let g = b_off + (row0 + r_load) + c_load * ldb;
            sb_re[r_load * sb_stride + c_load] = b_re[g];
            sb_im[r_load * sb_stride + c_load] = b_im[g];
        }
        c_load += c_step;
    }
    sync_cube();

    let num_panels = (jb + 31usize) / 32usize;
    let mut p_step = 0usize;
    while p_step < num_panels {
        let p_idx = if comptime!(!op_is_lower) {
            p_step
        } else {
            num_panels - 1usize - p_step
        };
        let p0 = p_idx * 32usize;
        let mut pb = jb - p0;
        if pb > 32usize {
            pb = 32usize;
        }

        // 1. Load diagonal block op(A)[p0..p0+pb, p0..p0+pb] into sa[r * 33 + c].
        if comptime!(!is_trans) {
            if lane < pb {
                let mut c = warp;
                while c < pb {
                    let src = a_off + (p0 + lane) + (p0 + c) * lda;
                    let ar = a_re[src];
                    let mut ai = a_im[src];
                    if comptime!(is_conj) {
                        ai = -ai;
                    }
                    if comptime!(!is_unit) && lane == c {
                        sa_re[lane * 33usize + c] =
                            cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                        sa_im[lane * 33usize + c] =
                            cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                    } else {
                        sa_re[lane * 33usize + c] = ar;
                        sa_im[lane * 33usize + c] = ai;
                    }
                    c += 8usize;
                }
            }
        } else if lane < pb {
            let mut r = warp;
            while r < pb {
                let src = a_off + (p0 + lane) + (p0 + r) * lda;
                let ar = a_re[src];
                let mut ai = a_im[src];
                if comptime!(is_conj) {
                    ai = -ai;
                }
                if comptime!(!is_unit) && r == lane {
                    sa_re[r * 33usize + lane] =
                        cdiv_re::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                    sa_im[r * 33usize + lane] =
                        cdiv_im::<F>(F::new(1.0_f32), F::new(0.0_f32), ar, ai);
                } else {
                    sa_re[r * 33usize + lane] = ar;
                    sa_im[r * 33usize + lane] = ai;
                }
                r += 8usize;
            }
        }
        sync_cube();

        // 2. Solve X_p * op(A_pp) = B_p in registers via plane_shuffle (zero barriers).
        if wrow0 < m {
            let inv_dr = if comptime!(!is_unit) && lane < pb {
                sa_re[lane * 33usize + lane]
            } else {
                F::new(1.0_f32)
            };
            let inv_di = if comptime!(!is_unit) && lane < pb {
                sa_im[lane * 33usize + lane]
            } else {
                F::new(0.0_f32)
            };
            if comptime!(rows_per_warp == 2usize) {
                let has1 = wrow0 + 1usize < m;
                let mut xr0 = if lane < pb {
                    sb_re[sb_w0 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let mut xi0 = if lane < pb {
                    sb_im[sb_w0 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let mut xr1 = if has1 && lane < pb {
                    sb_re[sb_w1 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let mut xi1 = if has1 && lane < pb {
                    sb_im[sb_w1 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };

                if comptime!(!op_is_lower) {
                    let mut k = 0usize;
                    while k < pb {
                        if comptime!(!is_unit) {
                            if lane == k {
                                let t0r = fma(xr0, inv_dr, -xi0 * inv_di);
                                let t0i = fma(xr0, inv_di, xi0 * inv_dr);
                                xr0 = t0r;
                                xi0 = t0i;
                                let t1r = fma(xr1, inv_dr, -xi1 * inv_di);
                                let t1i = fma(xr1, inv_di, xi1 * inv_dr);
                                xr1 = t1r;
                                xi1 = t1i;
                            }
                        }
                        let x0r = plane_shuffle(xr0, k as u32);
                        let x0i = plane_shuffle(xi0, k as u32);
                        let x1r = plane_shuffle(xr1, k as u32);
                        let x1i = plane_shuffle(xi1, k as u32);
                        if lane > k && lane < pb {
                            let ar = sa_re[k * 33usize + lane];
                            let ai = sa_im[k * 33usize + lane];
                            xr0 = fma(-x0r, ar, fma(x0i, ai, xr0));
                            xi0 = fma(-x0r, ai, fma(-x0i, ar, xi0));
                            xr1 = fma(-x1r, ar, fma(x1i, ai, xr1));
                            xi1 = fma(-x1r, ai, fma(-x1i, ar, xi1));
                        }
                        k += 1usize;
                    }
                } else {
                    let mut step = 0usize;
                    while step < pb {
                        let k = pb - 1usize - step;
                        if comptime!(!is_unit) {
                            if lane == k {
                                let t0r = fma(xr0, inv_dr, -xi0 * inv_di);
                                let t0i = fma(xr0, inv_di, xi0 * inv_dr);
                                xr0 = t0r;
                                xi0 = t0i;
                                let t1r = fma(xr1, inv_dr, -xi1 * inv_di);
                                let t1i = fma(xr1, inv_di, xi1 * inv_dr);
                                xr1 = t1r;
                                xi1 = t1i;
                            }
                        }
                        let x0r = plane_shuffle(xr0, k as u32);
                        let x0i = plane_shuffle(xi0, k as u32);
                        let x1r = plane_shuffle(xr1, k as u32);
                        let x1i = plane_shuffle(xi1, k as u32);
                        if lane < k {
                            let ar = sa_re[k * 33usize + lane];
                            let ai = sa_im[k * 33usize + lane];
                            xr0 = fma(-x0r, ar, fma(x0i, ai, xr0));
                            xi0 = fma(-x0r, ai, fma(-x0i, ar, xi0));
                            xr1 = fma(-x1r, ar, fma(x1i, ai, xr1));
                            xi1 = fma(-x1r, ai, fma(-x1i, ar, xi1));
                        }
                        step += 1usize;
                    }
                }
                if lane < pb {
                    sb_re[sb_w0 + p0 + lane] = xr0;
                    sb_im[sb_w0 + p0 + lane] = xi0;
                    if has1 {
                        sb_re[sb_w1 + p0 + lane] = xr1;
                        sb_im[sb_w1 + p0 + lane] = xi1;
                    }
                }
            } else {
                let mut xr = if lane < pb {
                    sb_re[sb_w0 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };
                let mut xi = if lane < pb {
                    sb_im[sb_w0 + p0 + lane]
                } else {
                    F::new(0.0_f32)
                };

                if comptime!(!op_is_lower) {
                    let mut k = 0usize;
                    while k < pb {
                        if comptime!(!is_unit) {
                            if lane == k {
                                let tr = fma(xr, inv_dr, -xi * inv_di);
                                let ti = fma(xr, inv_di, xi * inv_dr);
                                xr = tr;
                                xi = ti;
                            }
                        }
                        let xkr = plane_shuffle(xr, k as u32);
                        let xki = plane_shuffle(xi, k as u32);
                        if lane > k && lane < pb {
                            let ar = sa_re[k * 33usize + lane];
                            let ai = sa_im[k * 33usize + lane];
                            xr = fma(-xkr, ar, fma(xki, ai, xr));
                            xi = fma(-xkr, ai, fma(-xki, ar, xi));
                        }
                        k += 1usize;
                    }
                } else {
                    let mut step = 0usize;
                    while step < pb {
                        let k = pb - 1usize - step;
                        if comptime!(!is_unit) {
                            if lane == k {
                                let tr = fma(xr, inv_dr, -xi * inv_di);
                                let ti = fma(xr, inv_di, xi * inv_dr);
                                xr = tr;
                                xi = ti;
                            }
                        }
                        let xkr = plane_shuffle(xr, k as u32);
                        let xki = plane_shuffle(xi, k as u32);
                        if lane < k {
                            let ar = sa_re[k * 33usize + lane];
                            let ai = sa_im[k * 33usize + lane];
                            xr = fma(-xkr, ar, fma(xki, ai, xr));
                            xi = fma(-xkr, ai, fma(-xki, ar, xi));
                        }
                        step += 1usize;
                    }
                }

                if lane < pb {
                    sb_re[sb_w0 + p0 + lane] = xr;
                    sb_im[sb_w0 + p0 + lane] = xi;
                }
            }
        }
        sync_cube();

        // 3. In-SMEM GEMM update of remaining 32-col blocks in this macro-panel.
        let mut c0 = 0usize;
        let mut c_limit = p0;
        if comptime!(!op_is_lower) {
            c0 = p0 + 32usize;
            c_limit = jb;
        }
        while c0 < c_limit {
            let mut cb = c_limit - c0;
            if cb > 32usize {
                cb = 32usize;
            }
            // Load op(A)[p0..p0+pb, c0..c0+cb] into sa[k * 33 + c_loc].
            if comptime!(!is_trans) {
                if lane < pb {
                    let mut c_loc = warp;
                    while c_loc < cb {
                        let src = a_off + (p0 + lane) + (c0 + c_loc) * lda;
                        sa_re[lane * 33usize + c_loc] = a_re[src];
                        let v = a_im[src];
                        sa_im[lane * 33usize + c_loc] = if comptime!(is_conj) { -v } else { v };
                        c_loc += 8usize;
                    }
                }
            } else if lane < cb {
                let mut k = warp;
                while k < pb {
                    let src = a_off + (c0 + lane) + (p0 + k) * lda;
                    sa_re[k * 33usize + lane] = a_re[src];
                    let v = a_im[src];
                    sa_im[k * 33usize + lane] = if comptime!(is_conj) { -v } else { v };
                    k += 8usize;
                }
            }
            sync_cube();

            if wrow0 < m && lane < cb {
                if comptime!(rows_per_warp == 2usize) {
                    let has1 = wrow0 + 1usize < m;
                    let mut acc0_r = sb_re[sb_w0 + c0 + lane];
                    let mut acc0_i = sb_im[sb_w0 + c0 + lane];
                    let mut acc1_r = if has1 {
                        sb_re[sb_w1 + c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut acc1_i = if has1 {
                        sb_im[sb_w1 + c0 + lane]
                    } else {
                        F::new(0.0_f32)
                    };
                    let mut k = 0usize;
                    while k < pb {
                        let ar = sa_re[k * 33usize + lane];
                        let ai = sa_im[k * 33usize + lane];
                        let x0r = sb_re[sb_w0 + p0 + k];
                        let x0i = sb_im[sb_w0 + p0 + k];
                        acc0_r = fma(-x0r, ar, fma(x0i, ai, acc0_r));
                        acc0_i = fma(-x0r, ai, fma(-x0i, ar, acc0_i));
                        if has1 {
                            let x1r = sb_re[sb_w1 + p0 + k];
                            let x1i = sb_im[sb_w1 + p0 + k];
                            acc1_r = fma(-x1r, ar, fma(x1i, ai, acc1_r));
                            acc1_i = fma(-x1r, ai, fma(-x1i, ar, acc1_i));
                        }
                        k += 1usize;
                    }
                    sb_re[sb_w0 + c0 + lane] = acc0_r;
                    sb_im[sb_w0 + c0 + lane] = acc0_i;
                    if has1 {
                        sb_re[sb_w1 + c0 + lane] = acc1_r;
                        sb_im[sb_w1 + c0 + lane] = acc1_i;
                    }
                } else {
                    let mut acc_r = sb_re[sb_w0 + c0 + lane];
                    let mut acc_i = sb_im[sb_w0 + c0 + lane];
                    let mut k = 0usize;
                    while k < pb {
                        let xr = sb_re[sb_w0 + p0 + k];
                        let xi = sb_im[sb_w0 + p0 + k];
                        let ar = sa_re[k * 33usize + lane];
                        let ai = sa_im[k * 33usize + lane];
                        acc_r = fma(-xr, ar, fma(xi, ai, acc_r));
                        acc_i = fma(-xr, ai, fma(-xi, ar, acc_i));
                        k += 1usize;
                    }
                    sb_re[sb_w0 + c0 + lane] = acc_r;
                    sb_im[sb_w0 + c0 + lane] = acc_i;
                }
            }
            sync_cube();
            c0 += 32usize;
        }
        p_step += 1usize;
    }

    // Store B[row0..row0+nr, 0..jb] back to global memory.
    let mut c_store = tid >> c_shift;
    while c_store < jb {
        if r_load < nr {
            let g = b_off + (row0 + r_load) + c_store * ldb;
            b_re[g] = sb_re[r_load * sb_stride + c_store];
            b_im[g] = sb_im[r_load * sb_stride + c_store];
        }
        c_store += c_step;
    }
}

/// Choose an aligned midpoint split for recursive `ztrsm` so trailing `zgemm` calls stay
/// multiples of `align` (`32` or `64`) whenever possible.
#[inline]
fn ztrsm_split(dim: usize, align: usize) -> usize {
    let half = dim / 2;
    let aligned = (half + align / 2) & !(align - 1usize);
    if aligned >= align && aligned < dim {
        aligned
    } else {
        half
    }
}

#[allow(clippy::too_many_arguments)]
fn ztrsm_recursive<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    op: ComplexOp,
    op_is_lower: bool,
    is_trans: bool,
    is_conj: bool,
    is_unit: bool,
    use_warp: bool,
    macro_blk: usize,
    per_warp: usize,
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
    let split_align = macro_blk.min(64);

    match side {
        Side::Left => {
            if use_warp && m <= macro_blk {
                let blk = if m <= 32 {
                    32usize
                } else if m <= 64 {
                    64usize
                } else {
                    128usize
                };
                let blocks = n.div_ceil(8 * per_warp) as u32;
                unsafe {
                    ztrsm_left_fused_panel_kernel::launch_unchecked::<F>(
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
                        blk,
                        per_warp,
                        op_is_lower,
                        is_trans,
                        is_conj,
                        is_unit,
                    );
                }
                return;
            }
            if m <= ZTRSM_TILE_MAX {
                let blocks = n.div_ceil(16) as u32;
                unsafe {
                    ztrsm_left_diag_tile32_kernel::launch_unchecked::<F>(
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
            let m1 = ztrsm_split(m, split_align);
            let m2 = m - m1;
            if op_is_lower {
                ztrsm_recursive::<F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    use_warp,
                    macro_blk,
                    per_warp,
                    m1,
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
                ztrsm_recursive::<F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    use_warp,
                    macro_blk,
                    per_warp,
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
                ztrsm_recursive::<F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    use_warp,
                    macro_blk,
                    per_warp,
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
                ztrsm_recursive::<F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    use_warp,
                    macro_blk,
                    per_warp,
                    m1,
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
        }
        Side::Right => {
            if use_warp && n <= macro_blk {
                let blk = if n <= 32 {
                    32usize
                } else if n <= 64 {
                    64usize
                } else {
                    128usize
                };
                let blocks = m.div_ceil(8 * per_warp) as u32;
                unsafe {
                    ztrsm_right_fused_panel_kernel::launch_unchecked::<F>(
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
                        blk,
                        per_warp,
                        op_is_lower,
                        is_trans,
                        is_conj,
                        is_unit,
                    );
                }
                return;
            }
            if n <= ZTRSM_TILE_MAX {
                let blocks = m.div_ceil(32) as u32;
                unsafe {
                    ztrsm_right_diag_tile32_kernel::launch_unchecked::<F>(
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
            let n1 = ztrsm_split(n, split_align);
            let n2 = n - n1;
            if !op_is_lower {
                // op(A) is Upper: solve left n1 cols, update right n2 cols, solve right n2 cols.
                ztrsm_recursive::<F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    use_warp,
                    macro_blk,
                    per_warp,
                    m,
                    n1,
                    a_re,
                    a_im,
                    a_offset,
                    lda,
                    b_re,
                    b_im,
                    b_offset,
                    ldb,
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
                ztrsm_recursive::<F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    use_warp,
                    macro_blk,
                    per_warp,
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
                ztrsm_recursive::<F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    use_warp,
                    macro_blk,
                    per_warp,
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
                ztrsm_recursive::<F>(
                    client,
                    side,
                    op,
                    op_is_lower,
                    is_trans,
                    is_conj,
                    is_unit,
                    use_warp,
                    macro_blk,
                    per_warp,
                    m,
                    n1,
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
        }
    }
}

/// Internal recursive divide-and-conquer complex submatrix triangular solve (`ztrsm`):
/// - `Side::Left`: `op(A) X = α B`
/// - `Side::Right`: `X op(A) = α B`
#[allow(clippy::too_many_arguments)]
pub(crate) fn ztrsm_submatrix<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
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
    let (use_plane, num_warps) = plane_reduce_params(client);
    let max_smem = client.properties().hardware.max_shared_memory_size;
    let is_f64 = core::mem::size_of::<F>() == 8;
    let (use_warp, macro_blk) = if use_plane && num_warps == 8 {
        if !is_f64 {
            if max_smem >= 20_480 {
                (true, 128usize)
            } else if max_smem >= 14_336 {
                (true, 64usize)
            } else {
                (true, 32usize)
            }
        } else if max_smem >= 28_672 {
            (true, 64usize)
        } else if max_smem >= 22_528 {
            (true, 32usize)
        } else {
            (false, ZTRSM_TILE_MAX)
        }
    } else {
        (false, ZTRSM_TILE_MAX)
    };
    let rhs_dim = match side {
        Side::Left => n,
        Side::Right => m,
    };
    let per_warp = if use_warp && !is_f64 && max_smem >= 26_624 && rhs_dim >= 512 {
        2usize
    } else {
        1usize
    };

    ztrsm_recursive::<F>(
        client,
        side,
        op,
        op_is_lower,
        is_trans,
        is_conj,
        is_unit,
        use_warp,
        macro_blk,
        per_warp,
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

/// Complex BLAS Level 3 triangular matrix solve (`ztrsm` / `ctrsm`):
/// - [`Side::Left`]: solves `op(A) X = α B`, overwriting `B` with `X`
/// - [`Side::Right`]: solves `X op(A) = α B`, overwriting `B` with `X`
///
/// Uses a recursive divide-and-conquer blocked algorithm on the GPU: partitions the triangular
/// dimension until subblocks fit within `≤ 32×32` shared-memory diagonal tiles (solved via
/// Smith-scaled complex division without host sync), and delegates all off-diagonal panel updates
/// (`B₂ ← B₂ - op(A₂₁) X₁`) to [`zgemm`] (including 3M Gauss GEMM on large trailing panels).
///
/// Only the triangle of `a` selected by `uplo` is accessed; when `diag == Diag::Unit`, the
/// diagonal of `a` is assumed to be `1 + 0i` and is not read. When `α == 0 + 0i`, `b` is zeroed
/// directly without reading `a` or `b` (NaN-safe).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `side`: [`Side::Left`] (`op(A) X = α B`) or [`Side::Right`] (`X op(A) = α B`).
/// - `uplo`: [`Uplo::Lower`] or [`Uplo::Upper`] selecting which triangle of `a` is stored.
/// - `op`: Matrix operation [`ComplexOp`] applied to `a`: `NoTrans` (`A`), `Trans` (`Aᵀ`), or
///   `ConjTrans` (`Aᴴ`).
/// - `diag`: [`Diag::Unit`] (implicit unit diagonal `1 + 0i`) or [`Diag::NonUnit`] (explicit
///   complex diagonal stored in `a`).
/// - `alpha`: Complex scalar multiplier `α` applied to `b`.
/// - `a`: Square column-major [`ComplexDenseMatrix`] of order `b.nrows()` (`Side::Left`) or
///   `b.ncols()` (`Side::Right`).
/// - `b`: Column-major `m × n` [`ComplexDenseMatrix`] holding `B` on entry and overwritten in
///   place with the solution `X`.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or its order does not match
///   `b.nrows()` (`Side::Left`) or `b.ncols()` (`Side::Right`).
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Duff, I. S. (1990). *A Set of Level 3 Basic
///   Linear Algebra Subprograms*. ACM Trans. Math. Softw. 16(1), 1–17.
/// - Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.), §3.1. Johns Hopkins
///   University Press.
#[allow(clippy::too_many_arguments)]
pub fn ztrsm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    side: Side,
    uplo: Uplo,
    op: ComplexOp,
    diag: Diag,
    alpha: Complex<F>,
    a: &ComplexDenseMatrix<F>,
    b: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "ztrsm")?;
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

/// Complex BLAS Level 2 dense triangular vector solve: `op(A) x = b` (`ztrsv` / `ctrsv`).
///
/// Overwrites `x` in place with `op(A)⁻¹ x` by dispatching to the recursive blocked triangular
/// solver (`ztrsm_submatrix` with `Side::Left`, `nrhs = 1`, `α = 1 + 0i`). Only the triangle
/// selected by `uplo` is read; when `diag == Diag::Unit`, the diagonal of `a` is treated as
/// `1 + 0i` and not accessed.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `uplo`: [`Uplo::Lower`] or [`Uplo::Upper`] selecting the stored triangle of `a`.
/// - `op`: Matrix operation [`ComplexOp`] applied to `a`: `NoTrans` (`A`), `Trans` (`Aᵀ`), or
///   `ConjTrans` (`Aᴴ`).
/// - `diag`: [`Diag::Unit`] (unit diagonal `1 + 0i`) or [`Diag::NonUnit`] (explicit diagonal).
/// - `a`: Square `n × n` column-major [`ComplexDenseMatrix`].
/// - `x`: Complex device vector of length `n` holding the right-hand side `b` on entry and
///   overwritten in place with the solution `x`.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not square or `x.len() != a.nrows()`.
///
/// # References
/// - Dongarra, J. J., Du Croz, J., Hammarling, S., & Hanson, R. J. (1988). *An Extended Set of
///   FORTRAN Basic Linear Algebra Subprograms*. ACM Trans. Math. Softw. 14(1), 1–17.
#[allow(clippy::too_many_arguments)]
pub fn ztrsv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    uplo: Uplo,
    op: ComplexOp,
    diag: Diag,
    a: &ComplexDenseMatrix<F>,
    x: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "ztrsv")?;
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

const ZSTREAM_WG: usize = 128;

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsr_spmv_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    x_re: &[F],
    x_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    nrows_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let limit = nrows_u32 as usize;
    while row < limit {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut sum_re = F::new(0.0_f32);
        let mut sum_im = F::new(0.0_f32);
        let mut k = start;
        while k < end {
            let col = col_ind[k] as usize;
            let ar = val_re[k];
            let ai = val_im[k];
            let xr = x_re[col];
            let xi = x_im[col];
            sum_re = fma(ar, xr, fma(-ai, xi, sum_re));
            sum_im = fma(ar, xi, fma(ai, xr, sum_im));
            k += 1usize;
        }
        let ax_r = fma(alpha_re, sum_re, -alpha_im * sum_im);
        let ax_i = fma(alpha_re, sum_im, alpha_im * sum_re);
        if comptime!(beta_is_zero) {
            y_re[row] = ax_r;
            y_im[row] = ax_i;
        } else {
            let yr = y_re[row];
            let yi = y_im[row];
            y_re[row] = fma(beta_re, yr, fma(-beta_im, yi, ax_r));
            y_im[row] = fma(beta_re, yi, fma(beta_im, yr, ax_i));
        }
        row += stride;
    }
}

/// Deterministic CSR-Stream complex SpMV (Greathouse & Daga, SC14): one 128-thread workgroup
/// cooperatively streams `col_ind`, `val_re`, and `val_im` for 128 consecutive rows with 100%
/// unit-stride coalesced global loads into shared memory, then reduces each row left-to-right.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsr_spmv_stream_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    x_re: &[F],
    x_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    nrows_u32: u32,
    #[comptime] stream_cap: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let tid = UNIT_POS_X as usize;
    let limit = nrows_u32 as usize;
    let cta_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let block_row = cta_id * ZSTREAM_WG;
    if block_row >= limit {
        terminate!();
    }

    let mut s_rp = Shared::<[u32]>::new_slice(ZSTREAM_WG + 1);
    let mut s_prods_re = Shared::<[F]>::new_slice(stream_cap);
    let mut s_prods_im = Shared::<[F]>::new_slice(stream_cap);

    let rem = limit - block_row;
    let rows_in_blk = if rem < ZSTREAM_WG { rem } else { ZSTREAM_WG };

    if tid < rows_in_blk {
        s_rp[tid] = row_ptr[block_row + tid] as u32;
    }
    if tid == 0 {
        s_rp[rows_in_blk] = row_ptr[block_row + rows_in_blk] as u32;
    }
    sync_cube();

    let base_nnz = s_rp[0] as usize;
    let end_nnz = s_rp[rows_in_blk] as usize;
    let blk_nnz = end_nnz - base_nnz;

    if blk_nnz <= stream_cap {
        let mut k = tid;
        while k < blk_nnz {
            let g = base_nnz + k;
            let col = col_ind[g] as usize;
            let ar = val_re[g];
            let ai = val_im[g];
            let xr = x_re[col];
            let xi = x_im[col];
            s_prods_re[k] = fma(ar, xr, -ai * xi);
            s_prods_im[k] = fma(ar, xi, ai * xr);
            k += ZSTREAM_WG;
        }
        sync_cube();

        if tid < rows_in_blk {
            let r_start = (s_rp[tid] as usize) - base_nnz;
            let r_end = (s_rp[tid + 1] as usize) - base_nnz;
            let mut sum_re = F::new(0.0_f32);
            let mut sum_im = F::new(0.0_f32);
            let mut j = r_start;
            while j < r_end {
                sum_re += s_prods_re[j];
                sum_im += s_prods_im[j];
                j += 1usize;
            }
            let ax_r = fma(alpha_re, sum_re, -alpha_im * sum_im);
            let ax_i = fma(alpha_re, sum_im, alpha_im * sum_re);
            let row = block_row + tid;
            if comptime!(beta_is_zero) {
                y_re[row] = ax_r;
                y_im[row] = ax_i;
            } else {
                let yr = y_re[row];
                let yi = y_im[row];
                y_re[row] = fma(beta_re, yr, fma(-beta_im, yi, ax_r));
                y_im[row] = fma(beta_re, yi, fma(beta_im, yr, ax_i));
            }
        }
    } else if tid < rows_in_blk {
        let r_start = s_rp[tid] as usize;
        let r_end = s_rp[tid + 1] as usize;
        let mut sum_re = F::new(0.0_f32);
        let mut sum_im = F::new(0.0_f32);
        let mut j = r_start;
        while j < r_end {
            let col = col_ind[j] as usize;
            let ar = val_re[j];
            let ai = val_im[j];
            let xr = x_re[col];
            let xi = x_im[col];
            sum_re = fma(ar, xr, fma(-ai, xi, sum_re));
            sum_im = fma(ar, xi, fma(ai, xr, sum_im));
            j += 1usize;
        }
        let ax_r = fma(alpha_re, sum_re, -alpha_im * sum_im);
        let ax_i = fma(alpha_re, sum_im, alpha_im * sum_re);
        let row = block_row + tid;
        if comptime!(beta_is_zero) {
            y_re[row] = ax_r;
            y_im[row] = ax_i;
        } else {
            let yr = y_re[row];
            let yi = y_im[row];
            y_re[row] = fma(beta_re, yr, fma(-beta_im, yi, ax_r));
            y_im[row] = fma(beta_re, yi, fma(beta_im, yr, ax_i));
        }
    }
}

/// Deterministic sub-warp CSR-Vector complex SpMV: assigns `lanes` consecutive threads per row
/// (`lanes` in `{8, 16, 32}`) for coalesced `col_ind`/`val_re`/`val_im` loads and fixed-order
/// butterfly `plane_shuffle_xor` reduction (zero SMEM, zero barriers).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsr_spmv_subwarp_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    x_re: &[F],
    x_im: &[F],
    y_re: &mut [F],
    y_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    nrows_u32: u32,
    #[comptime] lanes: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let lanes_usize = lanes as usize;
    let rows_per_block = (CUBE_DIM_X / lanes) as usize;
    let cta_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let limit = nrows_u32 as usize;
    let base_row = cta_id * rows_per_block;
    if base_row >= limit {
        terminate!();
    }

    let sub_lane = (UNIT_POS_X % lanes) as usize;
    let local_row = (UNIT_POS_X / lanes) as usize;
    let row = base_row + local_row;

    let mut sum_re = F::new(0.0_f32);
    let mut sum_im = F::new(0.0_f32);
    if row < limit {
        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut idx = start + sub_lane;
        while idx < end {
            let col = col_ind[idx] as usize;
            let ar = val_re[idx];
            let ai = val_im[idx];
            let xr = x_re[col];
            let xi = x_im[col];
            sum_re = fma(ar, xr, fma(-ai, xi, sum_re));
            sum_im = fma(ar, xi, fma(ai, xr, sum_im));
            idx += lanes_usize;
        }
    }

    if comptime!(lanes >= 32) {
        sum_re += plane_shuffle_xor(sum_re, 16u32);
        sum_im += plane_shuffle_xor(sum_im, 16u32);
    }
    if comptime!(lanes >= 16) {
        sum_re += plane_shuffle_xor(sum_re, 8u32);
        sum_im += plane_shuffle_xor(sum_im, 8u32);
    }
    if comptime!(lanes >= 8) {
        sum_re += plane_shuffle_xor(sum_re, 4u32);
        sum_im += plane_shuffle_xor(sum_im, 4u32);
    }
    if comptime!(lanes >= 4) {
        sum_re += plane_shuffle_xor(sum_re, 2u32);
        sum_im += plane_shuffle_xor(sum_im, 2u32);
    }
    if comptime!(lanes >= 2) {
        sum_re += plane_shuffle_xor(sum_re, 1u32);
        sum_im += plane_shuffle_xor(sum_im, 1u32);
    }

    if row < limit && sub_lane == 0 {
        let ax_r = fma(alpha_re, sum_re, -alpha_im * sum_im);
        let ax_i = fma(alpha_re, sum_im, alpha_im * sum_re);
        if comptime!(beta_is_zero) {
            y_re[row] = ax_r;
            y_im[row] = ax_i;
        } else {
            let yr = y_re[row];
            let yi = y_im[row];
            y_re[row] = fma(beta_re, yr, fma(-beta_im, yi, ax_r));
            y_im[row] = fma(beta_re, yi, fma(beta_im, yr, ax_i));
        }
    }
}

/// Complex CSR sparse matrix-vector multiply: `y ← α A x + β y`.
///
/// Dispatches between CSR-Scalar (`avg_nnz < 2` or small matrices), CSR-Stream
/// (`2 ≤ avg_nnz ≤ 8`, 128 rows/CTA with coalesced shared-memory streaming), and sub-warp
/// CSR-Vector (`avg_nnz ≥ 8`, `lanes ∈ {8, 16, 32}` with deterministic butterfly reductions).
/// When `β == 0 + 0i`, overwrites `y ← α A x` directly without reading `y` (NaN-safe).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: 0-based `m × n` [`ComplexCsrMatrix`] in split-SoA GPU layout.
/// - `x`: Input [`ComplexDeviceVec`] of length `a.ncols()`.
/// - `beta`: Complex scalar multiplier `β` applied to `y`.
/// - `y`: Input/output [`ComplexDeviceVec`] of length `a.nrows()`, updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x.len() != a.ncols()` or `y.len() != a.nrows()`.
///
/// # References
/// - Greathouse & Daga (2014), *Efficient Sparse Matrix-Vector Multiplication on GPUs Using the
///   CSR Storage Format*, SC14.
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), Ch. 3. SIAM.
pub fn zcsr_spmv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix<F>,
    x: &ComplexDeviceVec<F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_spmv")?;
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
    let avg_nnz = a.nnz() / a.nrows();
    let plane_dim = plane_reduction_dim(client).unwrap_or(0);

    let subwarp_lanes = if avg_nnz >= 24 && plane_dim >= 32 {
        Some(32u32)
    } else if avg_nnz >= 12 && plane_dim >= 16 {
        Some(16u32)
    } else if avg_nnz >= 8 && plane_dim >= 8 {
        Some(8u32)
    } else {
        None
    };

    if let Some(lanes) = subwarp_lanes {
        let rows_per_block = (WORKGROUP_SIZE / lanes) as usize;
        let num_blocks = a.nrows().div_ceil(rows_per_block);
        let (cc, _) = grid_2d_for_blocks(num_blocks);
        unsafe {
            zcsr_spmv_subwarp_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.val_re_arg(),
                a.val_im_arg(),
                x.re.as_arg(),
                x.im.as_arg(),
                y.re.as_arg(),
                y.im.as_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
                a.nrows() as u32,
                lanes,
                beta_is_zero,
            );
        }
        return Ok(());
    }

    if a.nrows() >= ZSTREAM_WG && (2..=8).contains(&avg_nnz) {
        let is_f64 = core::mem::size_of::<F>() == 8;
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let stream_cap = if !is_f64 || max_smem >= 20_480 {
            1024usize
        } else {
            512usize
        };
        let num_blocks = a.nrows().div_ceil(ZSTREAM_WG);
        let (cc, _) = grid_2d_for_blocks(num_blocks);
        unsafe {
            zcsr_spmv_stream_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d(ZSTREAM_WG as u32),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.val_re_arg(),
                a.val_im_arg(),
                x.re.as_arg(),
                x.im.as_arg(),
                y.re.as_arg(),
                y.im.as_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
                a.nrows() as u32,
                stream_cap,
                beta_is_zero,
            );
        }
        return Ok(());
    }

    let (cc, cd) = launch_config_1d(a.nrows());
    unsafe {
        zcsr_spmv_kernel::launch_unchecked::<F>(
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
            InputScalar::new(alpha.re, F::elem_type_native()),
            InputScalar::new(alpha.im, F::elem_type_native()),
            InputScalar::new(beta.re, F::elem_type_native()),
            InputScalar::new(beta.im, F::elem_type_native()),
            a.nrows() as u32,
            beta_is_zero,
        );
    }
    Ok(())
}

/// Complex CSR sparse matrix-vector multiply with matrix operation: `y ← α op(A) x + β y`.
///
/// Supports [`ComplexOp::NoTrans`] (`A`), [`ComplexOp::Trans`] (`Aᵀ`, unconjugated), and
/// [`ComplexOp::ConjTrans`] (`Aᴴ`, Hermitian adjoint). For `NoTrans`, dispatches directly to
/// [`zcsr_spmv`]; for `Trans` and `ConjTrans`, forms the explicit transposed/conjugated CSR
/// matrix via [`ComplexCsrMatrix::transpose`] and invokes [`zcsr_spmv`]. If applying `Aᵀ` or `Aᴴ`
/// repeatedly in a solver loop, precompute `a.transpose(client, conj)` once and call [`zcsr_spmv`]
/// directly to avoid repeated transpositions.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `op`: Matrix operation [`ComplexOp`] (`NoTrans`, `Trans`, or `ConjTrans`).
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: 0-based `m × n` [`ComplexCsrMatrix`].
/// - `x`: Input [`ComplexDeviceVec`] of length `n` (`NoTrans`) or `m` (`Trans` / `ConjTrans`).
/// - `beta`: Complex scalar multiplier `β` applied to `y` (NaN-safe when `β == 0 + 0i`).
/// - `y`: Input/output [`ComplexDeviceVec`] of length `m` (`NoTrans`) or `n` (`Trans` /
///   `ConjTrans`), updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `x` or `y` length mismatches `op(A)`.
/// - [`LibreSparseError::DeviceError`] if transposing `a` fails to read device buffers.
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), Ch. 3. SIAM.
#[allow(clippy::too_many_arguments)]
pub fn zcsr_spmv_op<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    op: ComplexOp,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix<F>,
    x: &ComplexDeviceVec<F>,
    beta: Complex<F>,
    y: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_spmv_op")?;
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
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    b_re: &[F],
    b_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let mut tid = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = m_u32 as usize;
    let total = m * n_u32 as usize;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;
    while tid < total {
        let row = tid % m;
        let col_rhs = tid / m;

        let start = row_ptr[row] as usize;
        let end = row_ptr[row + 1] as usize;
        let mut sum_re = F::new(0.0_f32);
        let mut sum_im = F::new(0.0_f32);
        let b_col_off = col_rhs * ldb;
        let mut k = start;
        while k < end {
            let c = col_ind[k] as usize;
            let ar = val_re[k];
            let ai = val_im[k];
            let br = b_re[c + b_col_off];
            let bi = b_im[c + b_col_off];
            sum_re = fma(ar, br, fma(-ai, bi, sum_re));
            sum_im = fma(ar, bi, fma(ai, br, sum_im));
            k += 1usize;
        }
        let ax_r = fma(alpha_re, sum_re, -alpha_im * sum_im);
        let ax_i = fma(alpha_re, sum_im, alpha_im * sum_re);
        let c_idx = row + col_rhs * ldc;
        if comptime!(beta_is_zero) {
            c_re[c_idx] = ax_r;
            c_im[c_idx] = ax_i;
        } else {
            let cr = c_re[c_idx];
            let ci = c_im[c_idx];
            c_re[c_idx] = fma(beta_re, cr, fma(-beta_im, ci, ax_r));
            c_im[c_idx] = fma(beta_re, ci, fma(beta_im, cr, ax_i));
        }
        tid += stride;
    }
}

/// Register-tiled 4-column complex CSR SpMM (`C = α A B + β C`): each thread owns one row and
/// processes 4 consecutive RHS columns simultaneously, reducing global `A` loads by 4x with
/// unit-stride coalesced `C` stores across threads in a warp.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn zcsr_spmm_col4_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    b_re: &[F],
    b_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    col_blocks_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let cta_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let col_blocks = col_blocks_u32 as usize;
    let row_blk = cta_id / col_blocks;
    let col_blk = cta_id % col_blocks;
    let row = row_blk * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize);
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    if row >= m {
        terminate!();
    }
    let c0 = col_blk * 4usize;
    if c0 >= n {
        terminate!();
    }
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;

    if c0 + 4usize <= n {
        let mut s0r = F::new(0.0_f32);
        let mut s0i = F::new(0.0_f32);
        let mut s1r = F::new(0.0_f32);
        let mut s1i = F::new(0.0_f32);
        let mut s2r = F::new(0.0_f32);
        let mut s2i = F::new(0.0_f32);
        let mut s3r = F::new(0.0_f32);
        let mut s3i = F::new(0.0_f32);
        let b_base = c0 * ldb;
        let b_off1 = ldb;
        let b_off2 = 2usize * ldb;
        let b_off3 = 3usize * ldb;
        let mut k = start;
        while k < end {
            let col = col_ind[k] as usize;
            let ar = val_re[k];
            let ai = val_im[k];
            let b0 = b_base + col;
            let br0 = b_re[b0];
            let bi0 = b_im[b0];
            s0r = fma(ar, br0, fma(-ai, bi0, s0r));
            s0i = fma(ar, bi0, fma(ai, br0, s0i));
            let br1 = b_re[b0 + b_off1];
            let bi1 = b_im[b0 + b_off1];
            s1r = fma(ar, br1, fma(-ai, bi1, s1r));
            s1i = fma(ar, bi1, fma(ai, br1, s1i));
            let br2 = b_re[b0 + b_off2];
            let bi2 = b_im[b0 + b_off2];
            s2r = fma(ar, br2, fma(-ai, bi2, s2r));
            s2i = fma(ar, bi2, fma(ai, br2, s2i));
            let br3 = b_re[b0 + b_off3];
            let bi3 = b_im[b0 + b_off3];
            s3r = fma(ar, br3, fma(-ai, bi3, s3r));
            s3i = fma(ar, bi3, fma(ai, br3, s3i));
            k += 1usize;
        }
        let c_base = row + c0 * ldc;
        let ax0r = fma(alpha_re, s0r, -alpha_im * s0i);
        let ax0i = fma(alpha_re, s0i, alpha_im * s0r);
        let ax1r = fma(alpha_re, s1r, -alpha_im * s1i);
        let ax1i = fma(alpha_re, s1i, alpha_im * s1r);
        let ax2r = fma(alpha_re, s2r, -alpha_im * s2i);
        let ax2i = fma(alpha_re, s2i, alpha_im * s2r);
        let ax3r = fma(alpha_re, s3r, -alpha_im * s3i);
        let ax3i = fma(alpha_re, s3i, alpha_im * s3r);
        if comptime!(beta_is_zero) {
            c_re[c_base] = ax0r;
            c_im[c_base] = ax0i;
            c_re[c_base + ldc] = ax1r;
            c_im[c_base + ldc] = ax1i;
            c_re[c_base + 2usize * ldc] = ax2r;
            c_im[c_base + 2usize * ldc] = ax2i;
            c_re[c_base + 3usize * ldc] = ax3r;
            c_im[c_base + 3usize * ldc] = ax3i;
        } else {
            let cr0 = c_re[c_base];
            let ci0 = c_im[c_base];
            c_re[c_base] = fma(beta_re, cr0, fma(-beta_im, ci0, ax0r));
            c_im[c_base] = fma(beta_re, ci0, fma(beta_im, cr0, ax0i));
            let c1 = c_base + ldc;
            let cr1 = c_re[c1];
            let ci1 = c_im[c1];
            c_re[c1] = fma(beta_re, cr1, fma(-beta_im, ci1, ax1r));
            c_im[c1] = fma(beta_re, ci1, fma(beta_im, cr1, ax1i));
            let c2 = c_base + 2usize * ldc;
            let cr2 = c_re[c2];
            let ci2 = c_im[c2];
            c_re[c2] = fma(beta_re, cr2, fma(-beta_im, ci2, ax2r));
            c_im[c2] = fma(beta_re, ci2, fma(beta_im, cr2, ax2i));
            let c3 = c_base + 3usize * ldc;
            let cr3 = c_re[c3];
            let ci3 = c_im[c3];
            c_re[c3] = fma(beta_re, cr3, fma(-beta_im, ci3, ax3r));
            c_im[c3] = fma(beta_re, ci3, fma(beta_im, cr3, ax3i));
        }
    } else {
        let mut col_rhs = c0;
        while col_rhs < n {
            let mut sum_re = F::new(0.0_f32);
            let mut sum_im = F::new(0.0_f32);
            let b_col_off = col_rhs * ldb;
            let mut k = start;
            while k < end {
                let c = col_ind[k] as usize;
                let ar = val_re[k];
                let ai = val_im[k];
                let br = b_re[c + b_col_off];
                let bi = b_im[c + b_col_off];
                sum_re = fma(ar, br, fma(-ai, bi, sum_re));
                sum_im = fma(ar, bi, fma(ai, br, sum_im));
                k += 1usize;
            }
            let ax_r = fma(alpha_re, sum_re, -alpha_im * sum_im);
            let ax_i = fma(alpha_re, sum_im, alpha_im * sum_re);
            let c_idx = row + col_rhs * ldc;
            if comptime!(beta_is_zero) {
                c_re[c_idx] = ax_r;
                c_im[c_idx] = ax_i;
            } else {
                let cr = c_re[c_idx];
                let ci = c_im[c_idx];
                c_re[c_idx] = fma(beta_re, cr, fma(-beta_im, ci, ax_r));
                c_im[c_idx] = fma(beta_re, ci, fma(beta_im, cr, ax_i));
            }
            col_rhs += 1usize;
        }
    }
}

/// CSR-Stream Multi-RHS complex SpMM (`C = α A B + β C`): one 128-thread workgroup loads
/// `row_ptr`, `col_ind`, `val_re`, and `val_im` for 128 consecutive rows ONCE into shared memory
/// using 100% unit-stride coalesced global loads, then streams up to `cols_per_cta` (32) RHS
/// columns in `col_tile`-column register tiles (`8` for `f32`, `4` for `f64`). Cuts global `A`
/// memory traffic by up to 32x while keeping all `A` reads and `C` stores coalesced.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn zcsr_spmm_stream_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    b_re: &[F],
    b_im: &[F],
    c_re: &mut [F],
    c_im: &mut [F],
    alpha_re: InputScalar,
    alpha_im: InputScalar,
    beta_re: InputScalar,
    beta_im: InputScalar,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    col_blocks_u32: u32,
    cols_per_cta_u32: u32,
    #[comptime] stream_cap: usize,
    #[comptime] col_tile: usize,
    #[comptime] beta_is_zero: bool,
) {
    let alpha_re = alpha_re.get::<F>();
    let alpha_im = alpha_im.get::<F>();
    let beta_re = beta_re.get::<F>();
    let beta_im = beta_im.get::<F>();
    let tid = UNIT_POS_X as usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;
    let col_blocks = col_blocks_u32 as usize;
    let cols_per_cta = cols_per_cta_u32 as usize;
    let cta_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let row_blk = cta_id / col_blocks;
    let col_blk = cta_id % col_blocks;
    let block_row = row_blk * ZSTREAM_WG;
    if block_row >= m {
        terminate!();
    }
    let c_start = col_blk * cols_per_cta;
    if c_start >= n {
        terminate!();
    }
    let mut c_end = c_start + cols_per_cta;
    if c_end > n {
        c_end = n;
    }

    let mut s_rp = Shared::<[u32]>::new_slice(ZSTREAM_WG + 1);
    let mut s_col = Shared::<[u32]>::new_slice(stream_cap);
    let mut s_vr = Shared::<[F]>::new_slice(stream_cap);
    let mut s_vi = Shared::<[F]>::new_slice(stream_cap);

    let rem = m - block_row;
    let rows_in_blk = if rem < ZSTREAM_WG { rem } else { ZSTREAM_WG };

    if tid < rows_in_blk {
        s_rp[tid] = row_ptr[block_row + tid] as u32;
    }
    if tid == 0 {
        s_rp[rows_in_blk] = row_ptr[block_row + rows_in_blk] as u32;
    }
    sync_cube();

    let base_nnz = s_rp[0] as usize;
    let end_nnz = s_rp[rows_in_blk] as usize;
    let blk_nnz = end_nnz - base_nnz;

    if blk_nnz <= stream_cap {
        let mut k = tid;
        while k < blk_nnz {
            let g = base_nnz + k;
            s_col[k] = col_ind[g] as u32;
            s_vr[k] = val_re[g];
            s_vi[k] = val_im[g];
            k += ZSTREAM_WG;
        }
        sync_cube();

        if tid < rows_in_blk {
            let r_start = (s_rp[tid] as usize) - base_nnz;
            let r_end = (s_rp[tid + 1] as usize) - base_nnz;
            let row = block_row + tid;
            let mut c0 = c_start;

            if comptime!(col_tile == 8) {
                while c0 + 8usize <= c_end {
                    let mut s0r = F::new(0.0_f32);
                    let mut s0i = F::new(0.0_f32);
                    let mut s1r = F::new(0.0_f32);
                    let mut s1i = F::new(0.0_f32);
                    let mut s2r = F::new(0.0_f32);
                    let mut s2i = F::new(0.0_f32);
                    let mut s3r = F::new(0.0_f32);
                    let mut s3i = F::new(0.0_f32);
                    let mut s4r = F::new(0.0_f32);
                    let mut s4i = F::new(0.0_f32);
                    let mut s5r = F::new(0.0_f32);
                    let mut s5i = F::new(0.0_f32);
                    let mut s6r = F::new(0.0_f32);
                    let mut s6i = F::new(0.0_f32);
                    let mut s7r = F::new(0.0_f32);
                    let mut s7i = F::new(0.0_f32);

                    let b_base = c0 * ldb;
                    let mut j = r_start;
                    while j < r_end {
                        let col = s_col[j] as usize;
                        let ar = s_vr[j];
                        let ai = s_vi[j];
                        let mut bp = b_base + col;

                        let br0 = b_re[bp];
                        let bi0 = b_im[bp];
                        s0r = fma(ar, br0, fma(-ai, bi0, s0r));
                        s0i = fma(ar, bi0, fma(ai, br0, s0i));
                        bp += ldb;

                        let br1 = b_re[bp];
                        let bi1 = b_im[bp];
                        s1r = fma(ar, br1, fma(-ai, bi1, s1r));
                        s1i = fma(ar, bi1, fma(ai, br1, s1i));
                        bp += ldb;

                        let br2 = b_re[bp];
                        let bi2 = b_im[bp];
                        s2r = fma(ar, br2, fma(-ai, bi2, s2r));
                        s2i = fma(ar, bi2, fma(ai, br2, s2i));
                        bp += ldb;

                        let br3 = b_re[bp];
                        let bi3 = b_im[bp];
                        s3r = fma(ar, br3, fma(-ai, bi3, s3r));
                        s3i = fma(ar, bi3, fma(ai, br3, s3i));
                        bp += ldb;

                        let br4 = b_re[bp];
                        let bi4 = b_im[bp];
                        s4r = fma(ar, br4, fma(-ai, bi4, s4r));
                        s4i = fma(ar, bi4, fma(ai, br4, s4i));
                        bp += ldb;

                        let br5 = b_re[bp];
                        let bi5 = b_im[bp];
                        s5r = fma(ar, br5, fma(-ai, bi5, s5r));
                        s5i = fma(ar, bi5, fma(ai, br5, s5i));
                        bp += ldb;

                        let br6 = b_re[bp];
                        let bi6 = b_im[bp];
                        s6r = fma(ar, br6, fma(-ai, bi6, s6r));
                        s6i = fma(ar, bi6, fma(ai, br6, s6i));
                        bp += ldb;

                        let br7 = b_re[bp];
                        let bi7 = b_im[bp];
                        s7r = fma(ar, br7, fma(-ai, bi7, s7r));
                        s7i = fma(ar, bi7, fma(ai, br7, s7i));
                        j += 1usize;
                    }

                    let mut cp = row + c0 * ldc;
                    let ax0r = fma(alpha_re, s0r, -alpha_im * s0i);
                    let ax0i = fma(alpha_re, s0i, alpha_im * s0r);
                    let ax1r = fma(alpha_re, s1r, -alpha_im * s1i);
                    let ax1i = fma(alpha_re, s1i, alpha_im * s1r);
                    let ax2r = fma(alpha_re, s2r, -alpha_im * s2i);
                    let ax2i = fma(alpha_re, s2i, alpha_im * s2r);
                    let ax3r = fma(alpha_re, s3r, -alpha_im * s3i);
                    let ax3i = fma(alpha_re, s3i, alpha_im * s3r);
                    let ax4r = fma(alpha_re, s4r, -alpha_im * s4i);
                    let ax4i = fma(alpha_re, s4i, alpha_im * s4r);
                    let ax5r = fma(alpha_re, s5r, -alpha_im * s5i);
                    let ax5i = fma(alpha_re, s5i, alpha_im * s5r);
                    let ax6r = fma(alpha_re, s6r, -alpha_im * s6i);
                    let ax6i = fma(alpha_re, s6i, alpha_im * s6r);
                    let ax7r = fma(alpha_re, s7r, -alpha_im * s7i);
                    let ax7i = fma(alpha_re, s7i, alpha_im * s7r);
                    if comptime!(beta_is_zero) {
                        c_re[cp] = ax0r;
                        c_im[cp] = ax0i;
                        cp += ldc;
                        c_re[cp] = ax1r;
                        c_im[cp] = ax1i;
                        cp += ldc;
                        c_re[cp] = ax2r;
                        c_im[cp] = ax2i;
                        cp += ldc;
                        c_re[cp] = ax3r;
                        c_im[cp] = ax3i;
                        cp += ldc;
                        c_re[cp] = ax4r;
                        c_im[cp] = ax4i;
                        cp += ldc;
                        c_re[cp] = ax5r;
                        c_im[cp] = ax5i;
                        cp += ldc;
                        c_re[cp] = ax6r;
                        c_im[cp] = ax6i;
                        cp += ldc;
                        c_re[cp] = ax7r;
                        c_im[cp] = ax7i;
                    } else {
                        let cr0 = c_re[cp];
                        let ci0 = c_im[cp];
                        c_re[cp] = fma(beta_re, cr0, fma(-beta_im, ci0, ax0r));
                        c_im[cp] = fma(beta_re, ci0, fma(beta_im, cr0, ax0i));
                        cp += ldc;
                        let cr1 = c_re[cp];
                        let ci1 = c_im[cp];
                        c_re[cp] = fma(beta_re, cr1, fma(-beta_im, ci1, ax1r));
                        c_im[cp] = fma(beta_re, ci1, fma(beta_im, cr1, ax1i));
                        cp += ldc;
                        let cr2 = c_re[cp];
                        let ci2 = c_im[cp];
                        c_re[cp] = fma(beta_re, cr2, fma(-beta_im, ci2, ax2r));
                        c_im[cp] = fma(beta_re, ci2, fma(beta_im, cr2, ax2i));
                        cp += ldc;
                        let cr3 = c_re[cp];
                        let ci3 = c_im[cp];
                        c_re[cp] = fma(beta_re, cr3, fma(-beta_im, ci3, ax3r));
                        c_im[cp] = fma(beta_re, ci3, fma(beta_im, cr3, ax3i));
                        cp += ldc;
                        let cr4 = c_re[cp];
                        let ci4 = c_im[cp];
                        c_re[cp] = fma(beta_re, cr4, fma(-beta_im, ci4, ax4r));
                        c_im[cp] = fma(beta_re, ci4, fma(beta_im, cr4, ax4i));
                        cp += ldc;
                        let cr5 = c_re[cp];
                        let ci5 = c_im[cp];
                        c_re[cp] = fma(beta_re, cr5, fma(-beta_im, ci5, ax5r));
                        c_im[cp] = fma(beta_re, ci5, fma(beta_im, cr5, ax5i));
                        cp += ldc;
                        let cr6 = c_re[cp];
                        let ci6 = c_im[cp];
                        c_re[cp] = fma(beta_re, cr6, fma(-beta_im, ci6, ax6r));
                        c_im[cp] = fma(beta_re, ci6, fma(beta_im, cr6, ax6i));
                        cp += ldc;
                        let cr7 = c_re[cp];
                        let ci7 = c_im[cp];
                        c_re[cp] = fma(beta_re, cr7, fma(-beta_im, ci7, ax7r));
                        c_im[cp] = fma(beta_re, ci7, fma(beta_im, cr7, ax7i));
                    }
                    c0 += 8usize;
                }
            }

            while c0 + 4usize <= c_end {
                let mut s0r = F::new(0.0_f32);
                let mut s0i = F::new(0.0_f32);
                let mut s1r = F::new(0.0_f32);
                let mut s1i = F::new(0.0_f32);
                let mut s2r = F::new(0.0_f32);
                let mut s2i = F::new(0.0_f32);
                let mut s3r = F::new(0.0_f32);
                let mut s3i = F::new(0.0_f32);

                let b_base = c0 * ldb;
                let mut j = r_start;
                while j < r_end {
                    let col = s_col[j] as usize;
                    let ar = s_vr[j];
                    let ai = s_vi[j];
                    let mut bp = b_base + col;

                    let br0 = b_re[bp];
                    let bi0 = b_im[bp];
                    s0r = fma(ar, br0, fma(-ai, bi0, s0r));
                    s0i = fma(ar, bi0, fma(ai, br0, s0i));
                    bp += ldb;

                    let br1 = b_re[bp];
                    let bi1 = b_im[bp];
                    s1r = fma(ar, br1, fma(-ai, bi1, s1r));
                    s1i = fma(ar, bi1, fma(ai, br1, s1i));
                    bp += ldb;

                    let br2 = b_re[bp];
                    let bi2 = b_im[bp];
                    s2r = fma(ar, br2, fma(-ai, bi2, s2r));
                    s2i = fma(ar, bi2, fma(ai, br2, s2i));
                    bp += ldb;

                    let br3 = b_re[bp];
                    let bi3 = b_im[bp];
                    s3r = fma(ar, br3, fma(-ai, bi3, s3r));
                    s3i = fma(ar, bi3, fma(ai, br3, s3i));
                    j += 1usize;
                }

                let mut cp = row + c0 * ldc;
                let ax0r = fma(alpha_re, s0r, -alpha_im * s0i);
                let ax0i = fma(alpha_re, s0i, alpha_im * s0r);
                let ax1r = fma(alpha_re, s1r, -alpha_im * s1i);
                let ax1i = fma(alpha_re, s1i, alpha_im * s1r);
                let ax2r = fma(alpha_re, s2r, -alpha_im * s2i);
                let ax2i = fma(alpha_re, s2i, alpha_im * s2r);
                let ax3r = fma(alpha_re, s3r, -alpha_im * s3i);
                let ax3i = fma(alpha_re, s3i, alpha_im * s3r);
                if comptime!(beta_is_zero) {
                    c_re[cp] = ax0r;
                    c_im[cp] = ax0i;
                    cp += ldc;
                    c_re[cp] = ax1r;
                    c_im[cp] = ax1i;
                    cp += ldc;
                    c_re[cp] = ax2r;
                    c_im[cp] = ax2i;
                    cp += ldc;
                    c_re[cp] = ax3r;
                    c_im[cp] = ax3i;
                } else {
                    let cr0 = c_re[cp];
                    let ci0 = c_im[cp];
                    c_re[cp] = fma(beta_re, cr0, fma(-beta_im, ci0, ax0r));
                    c_im[cp] = fma(beta_re, ci0, fma(beta_im, cr0, ax0i));
                    cp += ldc;
                    let cr1 = c_re[cp];
                    let ci1 = c_im[cp];
                    c_re[cp] = fma(beta_re, cr1, fma(-beta_im, ci1, ax1r));
                    c_im[cp] = fma(beta_re, ci1, fma(beta_im, cr1, ax1i));
                    cp += ldc;
                    let cr2 = c_re[cp];
                    let ci2 = c_im[cp];
                    c_re[cp] = fma(beta_re, cr2, fma(-beta_im, ci2, ax2r));
                    c_im[cp] = fma(beta_re, ci2, fma(beta_im, cr2, ax2i));
                    cp += ldc;
                    let cr3 = c_re[cp];
                    let ci3 = c_im[cp];
                    c_re[cp] = fma(beta_re, cr3, fma(-beta_im, ci3, ax3r));
                    c_im[cp] = fma(beta_re, ci3, fma(beta_im, cr3, ax3i));
                }
                c0 += 4usize;
            }

            while c0 < c_end {
                let mut sum_re = F::new(0.0_f32);
                let mut sum_im = F::new(0.0_f32);
                let b_col_off = c0 * ldb;
                let mut j = r_start;
                while j < r_end {
                    let col = s_col[j] as usize;
                    let ar = s_vr[j];
                    let ai = s_vi[j];
                    let br = b_re[col + b_col_off];
                    let bi = b_im[col + b_col_off];
                    sum_re = fma(ar, br, fma(-ai, bi, sum_re));
                    sum_im = fma(ar, bi, fma(ai, br, sum_im));
                    j += 1usize;
                }
                let ax_r = fma(alpha_re, sum_re, -alpha_im * sum_im);
                let ax_i = fma(alpha_re, sum_im, alpha_im * sum_re);
                let c_idx = row + c0 * ldc;
                if comptime!(beta_is_zero) {
                    c_re[c_idx] = ax_r;
                    c_im[c_idx] = ax_i;
                } else {
                    let cr = c_re[c_idx];
                    let ci = c_im[c_idx];
                    c_re[c_idx] = fma(beta_re, cr, fma(-beta_im, ci, ax_r));
                    c_im[c_idx] = fma(beta_re, ci, fma(beta_im, cr, ax_i));
                }
                c0 += 1usize;
            }
        }
    } else if tid < rows_in_blk {
        let r_start = s_rp[tid] as usize;
        let r_end = s_rp[tid + 1] as usize;
        let row = block_row + tid;
        let mut c0 = c_start;
        while c0 + 4usize <= c_end {
            let mut s0r = F::new(0.0_f32);
            let mut s0i = F::new(0.0_f32);
            let mut s1r = F::new(0.0_f32);
            let mut s1i = F::new(0.0_f32);
            let mut s2r = F::new(0.0_f32);
            let mut s2i = F::new(0.0_f32);
            let mut s3r = F::new(0.0_f32);
            let mut s3i = F::new(0.0_f32);
            let b_base = c0 * ldb;
            let mut j = r_start;
            while j < r_end {
                let col = col_ind[j] as usize;
                let ar = val_re[j];
                let ai = val_im[j];
                let mut bp = b_base + col;
                let br0 = b_re[bp];
                let bi0 = b_im[bp];
                s0r = fma(ar, br0, fma(-ai, bi0, s0r));
                s0i = fma(ar, bi0, fma(ai, br0, s0i));
                bp += ldb;
                let br1 = b_re[bp];
                let bi1 = b_im[bp];
                s1r = fma(ar, br1, fma(-ai, bi1, s1r));
                s1i = fma(ar, bi1, fma(ai, br1, s1i));
                bp += ldb;
                let br2 = b_re[bp];
                let bi2 = b_im[bp];
                s2r = fma(ar, br2, fma(-ai, bi2, s2r));
                s2i = fma(ar, bi2, fma(ai, br2, s2i));
                bp += ldb;
                let br3 = b_re[bp];
                let bi3 = b_im[bp];
                s3r = fma(ar, br3, fma(-ai, bi3, s3r));
                s3i = fma(ar, bi3, fma(ai, br3, s3i));
                j += 1usize;
            }
            let mut cp = row + c0 * ldc;
            let ax0r = fma(alpha_re, s0r, -alpha_im * s0i);
            let ax0i = fma(alpha_re, s0i, alpha_im * s0r);
            let ax1r = fma(alpha_re, s1r, -alpha_im * s1i);
            let ax1i = fma(alpha_re, s1i, alpha_im * s1r);
            let ax2r = fma(alpha_re, s2r, -alpha_im * s2i);
            let ax2i = fma(alpha_re, s2i, alpha_im * s2r);
            let ax3r = fma(alpha_re, s3r, -alpha_im * s3i);
            let ax3i = fma(alpha_re, s3i, alpha_im * s3r);
            if comptime!(beta_is_zero) {
                c_re[cp] = ax0r;
                c_im[cp] = ax0i;
                cp += ldc;
                c_re[cp] = ax1r;
                c_im[cp] = ax1i;
                cp += ldc;
                c_re[cp] = ax2r;
                c_im[cp] = ax2i;
                cp += ldc;
                c_re[cp] = ax3r;
                c_im[cp] = ax3i;
            } else {
                let cr0 = c_re[cp];
                let ci0 = c_im[cp];
                c_re[cp] = fma(beta_re, cr0, fma(-beta_im, ci0, ax0r));
                c_im[cp] = fma(beta_re, ci0, fma(beta_im, cr0, ax0i));
                cp += ldc;
                let cr1 = c_re[cp];
                let ci1 = c_im[cp];
                c_re[cp] = fma(beta_re, cr1, fma(-beta_im, ci1, ax1r));
                c_im[cp] = fma(beta_re, ci1, fma(beta_im, cr1, ax1i));
                cp += ldc;
                let cr2 = c_re[cp];
                let ci2 = c_im[cp];
                c_re[cp] = fma(beta_re, cr2, fma(-beta_im, ci2, ax2r));
                c_im[cp] = fma(beta_re, ci2, fma(beta_im, cr2, ax2i));
                cp += ldc;
                let cr3 = c_re[cp];
                let ci3 = c_im[cp];
                c_re[cp] = fma(beta_re, cr3, fma(-beta_im, ci3, ax3r));
                c_im[cp] = fma(beta_re, ci3, fma(beta_im, cr3, ax3i));
            }
            c0 += 4usize;
        }
        while c0 < c_end {
            let mut sum_re = F::new(0.0_f32);
            let mut sum_im = F::new(0.0_f32);
            let b_col_off = c0 * ldb;
            let mut j = r_start;
            while j < r_end {
                let col = col_ind[j] as usize;
                let ar = val_re[j];
                let ai = val_im[j];
                let br = b_re[col + b_col_off];
                let bi = b_im[col + b_col_off];
                sum_re = fma(ar, br, fma(-ai, bi, sum_re));
                sum_im = fma(ar, bi, fma(ai, br, sum_im));
                j += 1usize;
            }
            let ax_r = fma(alpha_re, sum_re, -alpha_im * sum_im);
            let ax_i = fma(alpha_re, sum_im, alpha_im * sum_re);
            let c_idx = row + c0 * ldc;
            if comptime!(beta_is_zero) {
                c_re[c_idx] = ax_r;
                c_im[c_idx] = ax_i;
            } else {
                let cr = c_re[c_idx];
                let ci = c_im[c_idx];
                c_re[c_idx] = fma(beta_re, cr, fma(-beta_im, ci, ax_r));
                c_im[c_idx] = fma(beta_re, ci, fma(beta_im, cr, ax_i));
            }
            c0 += 1usize;
        }
    }
}

/// Complex CSR sparse matrix–dense matrix multiplication: `C ← α A B + β C`.
///
/// Computes the product of a 0-based sparse [`ComplexCsrMatrix`] `A` (`m × k`) with a column-major
/// dense [`ComplexDenseMatrix`] `B` (`k × n`) into `C` (`m × n`). Uses CSR-Stream shared-memory
/// row streaming with `8`-column (`f32`) / `4`-column (`f64`) register tiling on low/medium-degree
/// matrices, 4-column register tiling on higher-degree matrices, and FMA scalar dispatch for very
/// narrow RHS (`n < 4`). When `β == 0 + 0i`, overwrites `C ← α A B` directly without reading `C`
/// (NaN-safe).
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `alpha`: Complex scalar multiplier `α`.
/// - `a`: 0-based `m × k` [`ComplexCsrMatrix`] in split-SoA GPU layout.
/// - `b`: Column-major `k × n` [`ComplexDenseMatrix`] (`b.nrows() == a.ncols()`).
/// - `beta`: Complex scalar multiplier `β` applied to `c`.
/// - `c`: Column-major `m × n` [`ComplexDenseMatrix`] (`c.nrows() == a.nrows()`,
///   `c.ncols() == b.ncols()`), updated in place.
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `b.nrows() != a.ncols()`, `c.nrows() != a.nrows()`,
///   or `c.ncols() != b.ncols()`.
///
/// # References
/// - Greathouse & Daga (2014), *Efficient Sparse Matrix-Vector Multiplication on GPUs Using the
///   CSR Storage Format*, SC14.
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), Ch. 3. SIAM.
pub fn zcsr_spmm<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    alpha: Complex<F>,
    a: &ComplexCsrMatrix<F>,
    b: &ComplexDenseMatrix<F>,
    beta: Complex<F>,
    c: &mut ComplexDenseMatrix<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_spmm")?;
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
    let m = a.nrows();
    let n = b.ncols();
    let total = m * n;
    if total == 0 {
        return Ok(());
    }
    let beta_is_zero = beta.re == F::zero() && beta.im == F::zero();
    let avg_nnz = a.nnz() / m;
    let is_f64 = core::mem::size_of::<F>() == 8;

    if m >= ZSTREAM_WG && n >= 4 && (2..=8).contains(&avg_nnz) {
        let max_smem = client.properties().hardware.max_shared_memory_size;
        let stream_cap = if !is_f64 || max_smem >= 24_576 {
            1024usize
        } else {
            512usize
        };
        let col_tile = if !is_f64 { 8usize } else { 4usize };
        let cols_per_cta = 32usize;
        let row_blocks = m.div_ceil(ZSTREAM_WG);
        let col_blocks = n.div_ceil(cols_per_cta);
        let (cc, _) = grid_2d_for_blocks(row_blocks * col_blocks);
        unsafe {
            zcsr_spmm_stream_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d(ZSTREAM_WG as u32),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.val_re_arg(),
                a.val_im_arg(),
                b.re.raw_buf().as_arg(),
                b.im.raw_buf().as_arg(),
                c.re.raw_buf().as_arg(),
                c.im.raw_buf().as_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
                m as u32,
                n as u32,
                b.ld() as u32,
                c.ld() as u32,
                col_blocks as u32,
                cols_per_cta as u32,
                stream_cap,
                col_tile,
                beta_is_zero,
            );
        }
        return Ok(());
    }

    if n >= 4 {
        let row_blocks = m.div_ceil(WORKGROUP_SIZE as usize);
        let col_blocks = n.div_ceil(4);
        let (cc, _) = grid_2d_for_blocks(row_blocks * col_blocks);
        unsafe {
            zcsr_spmm_col4_kernel::launch_unchecked::<F>(
                client,
                cc,
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.val_re_arg(),
                a.val_im_arg(),
                b.re.raw_buf().as_arg(),
                b.im.raw_buf().as_arg(),
                c.re.raw_buf().as_arg(),
                c.im.raw_buf().as_arg(),
                InputScalar::new(alpha.re, F::elem_type_native()),
                InputScalar::new(alpha.im, F::elem_type_native()),
                InputScalar::new(beta.re, F::elem_type_native()),
                InputScalar::new(beta.im, F::elem_type_native()),
                m as u32,
                n as u32,
                b.ld() as u32,
                c.ld() as u32,
                col_blocks as u32,
                beta_is_zero,
            );
        }
        return Ok(());
    }

    let (cc, cd) = launch_config_1d(total);
    unsafe {
        zcsr_spmm_kernel::launch_unchecked::<F>(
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
            InputScalar::new(alpha.re, F::elem_type_native()),
            InputScalar::new(alpha.im, F::elem_type_native()),
            InputScalar::new(beta.re, F::elem_type_native()),
            InputScalar::new(beta.im, F::elem_type_native()),
            m as u32,
            n as u32,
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
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    b_re: &[F],
    b_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
    row: usize,
    #[comptime] is_lower: bool,
    #[comptime] is_unit: bool,
    #[comptime] is_conj: bool,
) {
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1] as usize;
    let mut sum_re = F::new(0.0_f32);
    let mut sum_im = F::new(0.0_f32);
    let mut diag_re = F::new(1.0_f32);
    let mut diag_im = F::new(0.0_f32);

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
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    level_rows: &[i32],
    level_offsets: &[u32],
    b_re: &[F],
    b_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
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
    row_ptr: &[i32],
    col_ind: &[i32],
    val_re: &[F],
    val_im: &[F],
    level_rows: &[i32],
    b_re: &[F],
    b_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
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

/// Level-scheduled GPU complex CSR sparse triangular solve: `T x = b` (`x ← T⁻¹ b`).
///
/// Extracts the lower or upper triangular part `T` of a square 0-based [`ComplexCsrMatrix`] `a`
/// (as selected by `analysis.uplo()`) and solves `T x = b` in parallel across wavefront levels
/// precomputed by [`CsrTriangularAnalysis::analyze_complex_csr`]. Narrow consecutive dependency
/// levels execute inside a single fused GPU workgroup with `sync_storage()` barriers to amortize
/// kernel launch overhead, while wide levels dispatch across the full GPU grid. Diagonal
/// divisions (when `diag == Diag::NonUnit`) use overflow-resistant Smith-scaled complex division.
///
/// Entries outside the active triangle (`col > row` for `Uplo::Lower`, `col < row` for
/// `Uplo::Upper`) are ignored, allowing combined `L + U` factors (such as complex ILU(0)/ILUT
/// preconditioners) to be stored in a single CSR matrix.
///
/// # Parameters
/// - `client`: CubeCL compute client targeting the active GPU runtime `R`.
/// - `analysis`: Precomputed [`CsrTriangularAnalysis`] matching `a`'s sparsity pattern and
///   selecting `Uplo::Lower` or `Uplo::Upper`.
/// - `diag`: [`Diag::Unit`] (assumes unit diagonal `1 + 0i`, ignoring stored diagonal entries) or
///   [`Diag::NonUnit`] (divides by the explicit complex diagonal entry in each row of `a`).
/// - `a`: Square `n × n` 0-based [`ComplexCsrMatrix`] whose triangular part defines `T`.
/// - `b`: Right-hand side [`ComplexDeviceVec`] of length `n`.
/// - `x`: Solution [`ComplexDeviceVec`] of length `n`, overwritten in place with `T⁻¹ b` (must
///   not alias `b` for out-of-place level-scheduled reads/writes).
///
/// # Returns
/// `Ok(())` on success.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`] if `a` is not `n × n` matching `analysis`, or if
///   `b.len() != n` or `x.len() != n`.
///
/// # References
/// - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.), Ch. 11. SIAM.
/// - Naumov, M. (2011). *Parallel Solution of Sparse Triangular Linear Systems in the
///   Preconditioned Iterative Methods on the GPU*. NVIDIA Technical Report NVR-2011-001.
#[allow(clippy::too_many_arguments)]
pub fn zcsr_sptrsv<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    analysis: &CsrTriangularAnalysis,
    diag: Diag,
    a: &ComplexCsrMatrix<F>,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
) -> Result<()> {
    crate::context::require_float_support::<F>(client, "zcsr_sptrsv")?;
    zcsr_sptrsv_conj(client, analysis, diag, false, a, b, x)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn zcsr_sptrsv_conj<F: Float + CubeElement + num_traits::Float>(
    client: &Client,
    analysis: &CsrTriangularAnalysis,
    diag: Diag,
    conj: bool,
    a: &ComplexCsrMatrix<F>,
    b: &ComplexDeviceVec<F>,
    x: &mut ComplexDeviceVec<F>,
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
                zcsr_sptrsv_fused_levels_kernel::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(threads),
                    a.row_ptr_arg(),
                    a.col_ind_arg(),
                    a.val_re_arg(),
                    a.val_im_arg(),
                    BufferArg::from_raw_parts(analysis.level_rows.clone(), n),
                    BufferArg::from_raw_parts(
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
                    zcsr_sptrsv_level_kernel::launch_unchecked::<F>(
                        client,
                        cc,
                        cd,
                        a.row_ptr_arg(),
                        a.col_ind_arg(),
                        a.val_re_arg(),
                        a.val_im_arg(),
                        BufferArg::from_raw_parts(analysis.level_rows.clone(), n),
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
    row_ptr: &[u32],
    col_pos: &[u32],
    val_re: &[F],
    val_im: &[F],
    inv_diag_re: &[F],
    inv_diag_im: &[F],
    level_offsets: &[u32],
    b_re: &[F],
    b_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
    lvl_start_u32: u32,
    lvl_end_u32: u32,
    #[comptime] is_unit: bool,
    #[comptime] ring_cap: usize,
) {
    let mut ring_re = Shared::<[F]>::new_slice(ring_cap);
    let mut ring_im = Shared::<[F]>::new_slice(ring_cap);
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
    row_ptr: &[u32],
    col_pos: &[u32],
    val_re: &[F],
    val_im: &[F],
    inv_diag_re: &[F],
    inv_diag_im: &[F],
    level_offsets: &[u32],
    b_re: &[F],
    b_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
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
    row_ptr: &[u32],
    col_pos: &[u32],
    val_re: &[F],
    val_im: &[F],
    inv_diag_re: &[F],
    inv_diag_im: &[F],
    b_re: &[F],
    b_im: &[F],
    x_re: &mut [F],
    x_im: &mut [F],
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
    src_re: &[F],
    src_im: &[F],
    perm: &[u32],
    dst_re: &mut [F],
    dst_im: &mut [F],
    n_u32: u32,
) {
    let i = ABSOLUTE_POS;
    if i < n_u32 as usize {
        let p = perm[i] as usize;
        dst_re[i] = src_re[p];
        dst_im[i] = src_im[p];
    }
}

fn gather_complex_perm<F: Float + CubeElement>(
    client: &Client,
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
        gather_complex_perm_kernel::launch_unchecked::<F>(
            client,
            cc,
            cd,
            BufferArg::from_raw_parts(src_re.clone(), n),
            BufferArg::from_raw_parts(src_im.clone(), n),
            BufferArg::from_raw_parts(perm.clone(), n),
            BufferArg::from_raw_parts(dst_re.clone(), n),
            BufferArg::from_raw_parts(dst_im.clone(), n),
            n as u32,
        );
    }
}

/// Level-packed coalesced complex triangular factor with precomputed reciprocal diagonals and
/// circular SMEM ring-buffer wavefront execution (zero `sync_storage()` global fences when the
/// dependency window fits in SMEM).
pub(crate) struct ComplexLevelPackedTriangular<F: Float> {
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
    _marker: PhantomData<F>,
}

impl<F: Float + CubeElement + num_traits::Float> ComplexLevelPackedTriangular<F> {
    /// Build a level-packed complex triangular factor from host CSR `(row_ptr, col_ind, values)`.
    /// Only entries in the requested triangle (`Uplo::Lower` or `Uplo::Upper`) are retained;
    /// diagonal entries are inverted once on host (`inv_diag_re`, `inv_diag_im`).
    pub(crate) fn from_host_csr(
        client: &Client,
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
    pub(crate) fn build_composed_perm(client: &Client, l_packed: &Self, u_packed: &Self) -> Handle {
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

    fn run_wavefronts(&self, client: &Client) {
        let nnz_len = self.nnz_off.max(1);
        for &group in &self.groups {
            match group {
                ComplexPackedWaveGroup::FusedRing {
                    lvl_start,
                    lvl_end,
                    threads,
                    ring_cap,
                } => unsafe {
                    zsptrsv_packed_fused_ring_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        BufferArg::from_raw_parts(self.row_ptr.clone(), self.n + 1),
                        BufferArg::from_raw_parts(self.col_pos.clone(), nnz_len),
                        BufferArg::from_raw_parts(self.val_re.clone(), nnz_len),
                        BufferArg::from_raw_parts(self.val_im.clone(), nnz_len),
                        BufferArg::from_raw_parts(self.inv_diag_re.clone(), self.n),
                        BufferArg::from_raw_parts(self.inv_diag_im.clone(), self.n),
                        BufferArg::from_raw_parts(
                            self.level_offsets_dev.clone(),
                            self.num_levels + 1,
                        ),
                        BufferArg::from_raw_parts(self.b_perm_re.clone(), self.n),
                        BufferArg::from_raw_parts(self.b_perm_im.clone(), self.n),
                        BufferArg::from_raw_parts(self.x_perm_re.clone(), self.n),
                        BufferArg::from_raw_parts(self.x_perm_im.clone(), self.n),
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
                    zsptrsv_packed_fused_global_kernel::launch_unchecked::<F>(
                        client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(threads),
                        BufferArg::from_raw_parts(self.row_ptr.clone(), self.n + 1),
                        BufferArg::from_raw_parts(self.col_pos.clone(), nnz_len),
                        BufferArg::from_raw_parts(self.val_re.clone(), nnz_len),
                        BufferArg::from_raw_parts(self.val_im.clone(), nnz_len),
                        BufferArg::from_raw_parts(self.inv_diag_re.clone(), self.n),
                        BufferArg::from_raw_parts(self.inv_diag_im.clone(), self.n),
                        BufferArg::from_raw_parts(
                            self.level_offsets_dev.clone(),
                            self.num_levels + 1,
                        ),
                        BufferArg::from_raw_parts(self.b_perm_re.clone(), self.n),
                        BufferArg::from_raw_parts(self.b_perm_im.clone(), self.n),
                        BufferArg::from_raw_parts(self.x_perm_re.clone(), self.n),
                        BufferArg::from_raw_parts(self.x_perm_im.clone(), self.n),
                        lvl_start as u32,
                        lvl_end as u32,
                        self.is_unit,
                    );
                },
                ComplexPackedWaveGroup::Wide { start, count } => {
                    let (cc, cd) = launch_config_1d(count);
                    unsafe {
                        zsptrsv_packed_level_kernel::launch_unchecked::<F>(
                            client,
                            cc,
                            cd,
                            BufferArg::from_raw_parts(self.row_ptr.clone(), self.n + 1),
                            BufferArg::from_raw_parts(self.col_pos.clone(), nnz_len),
                            BufferArg::from_raw_parts(self.val_re.clone(), nnz_len),
                            BufferArg::from_raw_parts(self.val_im.clone(), nnz_len),
                            BufferArg::from_raw_parts(self.inv_diag_re.clone(), self.n),
                            BufferArg::from_raw_parts(self.inv_diag_im.clone(), self.n),
                            BufferArg::from_raw_parts(self.b_perm_re.clone(), self.n),
                            BufferArg::from_raw_parts(self.b_perm_im.clone(), self.n),
                            BufferArg::from_raw_parts(self.x_perm_re.clone(), self.n),
                            BufferArg::from_raw_parts(self.x_perm_im.clone(), self.n),
                            start as u32,
                            count as u32,
                            self.is_unit,
                        );
                    }
                }
            }
        }
    }

    /// Solve `L U z = r` with zero device allocations and composed intermediate permutation
    /// (5 GPU launches total when both `L` and `U` fit in the SMEM ring buffer).
    pub(crate) fn solve_pair(
        l_packed: &Self,
        u_packed: &Self,
        l_to_u: &Handle,
        client: &Client,
        r: &ComplexDeviceVec<F>,
        z: &mut ComplexDeviceVec<F>,
    ) {
        let n = l_packed.n;
        if n == 0 {
            return;
        }
        gather_complex_perm::<F>(
            client,
            r.re.handle(),
            r.im.handle(),
            &l_packed.perm,
            &l_packed.b_perm_re,
            &l_packed.b_perm_im,
            n,
        );
        l_packed.run_wavefronts(client);
        gather_complex_perm::<F>(
            client,
            &l_packed.x_perm_re,
            &l_packed.x_perm_im,
            l_to_u,
            &u_packed.b_perm_re,
            &u_packed.b_perm_im,
            n,
        );
        u_packed.run_wavefronts(client);
        gather_complex_perm::<F>(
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
