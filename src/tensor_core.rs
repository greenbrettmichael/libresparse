//! Hardware Tensor Core & low-precision mixed-precision acceleration (`f16`, `bf16`, `tf32`).
//!
//! Provides portable GPU matrix-engine acceleration across CUDA (WMMA Tensor Cores), Vulkan SPIR-V
//! (`VK_KHR_cooperative_matrix`), Metal (`simdgroup_matrix`), and WebGPU/WGSL (automatic
//! bit-exact quantized `f32` fallback with identical IEEE rounding semantics):
//!
//! - **Capability detection**: [`LowPrecision`], [`TensorCoreCapabilities`],
//!   [`tensor_core_capabilities`], [`supports_tensor_core`].
//! - **Dense GEMM**: [`gemm_mixed`], [`gemm_f16`], [`gemm_f16_out_f16`], [`gemm_bf16`],
//!   [`gemm_bf16_out_bf16`] (on-the-fly tile casting or native 2-byte global reads with `f32`
//!   Tensor Core accumulation).
//! - **Sparse `SpMM`**: [`csr_spmm_mixed`], [`csr_spmm_f16`], [`csr_spmm_bf16`] (zero-preprocessing
//!   16-row warp-min union-compressed TC-GNN Tensor Core `SpMM` + bandwidth-optimized 4-column
//!   low-precision fallback).
//! - **Sparse `SDDMM`**: [`csr_sddmm_mixed`], [`csr_sddmm_f16`], [`csr_sddmm_bf16`] (`16×64`
//!   union-compressed Tensor Core `SDDMM` along the inner dimension `k` with 4× warp reuse of `A`).
//! - **Low-precision mixed-precision iterative refinement**: [`RefinementStrategy`],
//!   [`LowPrecisionRefinementConfig`], [`mixed_precision_dense_cholesky_lowp_solve`],
//!   [`mixed_precision_dense_lu_lowp_solve`], [`mixed_precision_sparse_cholesky_lowp_solve`], and
//!   [`mixed_precision_sparse_lu_lowp_solve`] refining `f16`/`bf16`/`tf32` Tensor-Core
//!   factorizations to full `f32` or `f64` accuracy via Carson–Higham GMRES-IR (or classical IR)
//!   with automatic two-sided equilibration and SPD diagonal-shift safeguards.
//!
//! # References
//!
//! - A. Haidar, S. Tomov, J. Dongarra, and N. J. Higham, "Harnessing GPU Tensor Cores for Fast
//!   FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers," *SC18*, 2018.
//! - E. Carson and N. J. Higham, "Accelerating the Solution of Linear Systems by Iterative
//!   Refinement in Three Precisions," *SIAM Journal on Scientific Computing*, 40(2):A817–A847,
//!   2018.
//! - N. J. Higham, S. Pranesh, and M. Zounon, "Squeezing a Matrix into Half Precision, with an
//!   Application to Solving Linear Systems," *SIAM Journal on Scientific Computing*,
//!   41(4):A2536–A2551, 2019.
//! - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
//!   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
//! - Y. Wang, B. Feng, Z. Wang, G. Huang, and Y. Ding, "TC-GNN: Bridging Sparse GNN Computation
//!   and Tensor Cores on GPUs," *USENIX ATC*, 2023.

use core::any::TypeId;
use core::cell::RefCell;

use cubecl::ir::{ElemType, FloatKind, features::MmaConfig};
/// Re-exported NVIDIA TensorFloat-32 (`tf32`) scalar element type from `cubecl`.
pub use cubecl::prelude::tf32;
use cubecl::prelude::*;
/// Re-exported IEEE binary16 (`f16`) and brain floating-point (`bf16`) scalar types from `half`.
pub use half::{bf16, f16};

use crate::blas1::{axpy, cast_vec_into, nrm2};
use crate::blas3::{gemm_submatrix, syrk_submatrix};
use crate::cholesky::{potrf_f32_with_lowp, potrs_vec};
use crate::dense::{DenseMatrix, RawBuf, cast_dense, scale_submatrix};
use crate::descriptors::{Transpose, Uplo};
use crate::error::{LibreSparseError, Result};
use crate::krylov::GmresConfig;
use crate::krylov_ext::fgmres_solve;
use crate::lu::{getrf_f32_with_lowp, getrs_vec};
use crate::radix_sort::grid_2d_for_blocks;
use crate::refinement::{RefinementConfig, RefinementReport};
use crate::sparse_cholesky::SparseCholesky;
use crate::sparse_lu::SparseLu;
use crate::sparse_ops::{csr_sddmm, csr_sort_indices};
use crate::spmm::{csr_spmm, csr_transpose};
use crate::traits::Preconditioner;
use crate::types::{
    CsrMatrix, DeviceVec, MAX_GRID_BLOCKS, WORKGROUP_SIZE, csr_cast_values, launch_config_1d,
    plane_reduction_dim,
};

// ============================================================================
// Public Precision Types & Hardware Capability Queries
// ============================================================================

/// Low-precision compute format for Tensor Core and mixed-precision GPU acceleration.
///
/// Used across mixed-precision GEMM ([`gemm_mixed`]), sparse `SpMM` ([`csr_spmm_mixed`]),
/// sparse `SDDMM` ([`csr_sddmm_mixed`]), and low-precision iterative refinement
/// ([`LowPrecisionRefinementConfig`]) to select the reduced-precision operand format for hardware
/// cooperative matrix MMA (or bit-exact quantized `f32` fallback).
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
/// - N. J. Higham, S. Pranesh, and M. Zounon, "Squeezing a Matrix into Half Precision, with an
///   Application to Solving Linear Systems," *SIAM Journal on Scientific Computing*,
///   41(4):A2536–A2551, 2019.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LowPrecision {
    /// IEEE 754 binary16 (1 sign bit, 5-bit exponent, 10-bit significand; max finite value
    /// `≈ 6.55 × 10⁴`, machine epsilon `2⁻¹⁰ ≈ 9.77 × 10⁻⁴`). Offers highest half-precision
    /// mantissa accuracy and 2× memory compression, but typically benefits from equilibration to
    /// avoid overflow or underflow.
    F16,
    /// Brain floating-point `bfloat16` (1 sign bit, 8-bit exponent, 7-bit significand; full `f32`
    /// dynamic range `≈ 3.40 × 10³⁸`, machine epsilon `2⁻⁷ ≈ 7.81 × 10⁻³`). Resistant to
    /// overflow/underflow without aggressive scaling while retaining 2× memory compression.
    Bf16,
    /// NVIDIA TensorFloat-32 (1 sign bit, 8-bit exponent, 10-bit significand; full `f32` dynamic
    /// range `≈ 3.40 × 10³⁸`, machine epsilon `2⁻¹⁰ ≈ 9.77 × 10⁻⁴`). Combines `f32` exponent
    /// range with `f16` mantissa precision for drop-in `f32` Tensor Core acceleration.
    Tf32,
}

impl LowPrecision {
    /// Returns the machine epsilon (spacing between `1.0` and the next representable value) for
    /// this low-precision format.
    ///
    /// # Returns
    ///
    /// - [`LowPrecision::F16`]: `2⁻¹⁰ = 9.765625e-4`
    /// - [`LowPrecision::Bf16`]: `2⁻⁷ = 7.8125e-3`
    /// - [`LowPrecision::Tf32`]: `2⁻¹⁰ = 9.765625e-4`
    ///
    /// # References
    ///
    /// - IEEE Std 754-2019, *IEEE Standard for Floating-Point Arithmetic*.
    #[inline]
    pub const fn eps(self) -> f64 {
        match self {
            Self::F16 => 9.765_625e-4,  // 2^-10
            Self::Bf16 => 7.812_5e-3,   // 2^-7
            Self::Tf32 => 9.765_625e-4, // 2^-10
        }
    }

    /// Returns the short canonical label for this format (`"f16"`, `"bf16"`, or `"tf32"`).
    ///
    /// Useful for diagnostics, benchmarking logs, and error messages.
    ///
    /// # Returns
    ///
    /// A static string slice identifying the low-precision format.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Tf32 => "tf32",
        }
    }

    /// Integer mode tag for CubeCL `#[comptime]` quantization dispatch (`0=f16`, `1=bf16`, `2=tf32`).
    #[inline]
    pub(crate) const fn mode_id(self) -> u32 {
        match self {
            Self::F16 => 0,
            Self::Bf16 => 1,
            Self::Tf32 => 2,
        }
    }
}

/// Hardware Tensor Core / cooperative matrix capabilities reported by the active CubeCL backend.
///
/// Returned by [`tensor_core_capabilities`] to allow callers, benchmarks, and mixed-precision
/// solver drivers to inspect which `16×16×K` cooperative matrix multiply-accumulate (`cmma`)
/// instructions are natively supported on the active GPU (CUDA WMMA, Vulkan
/// `VK_KHR_cooperative_matrix`, Metal `simdgroup_matrix`, or WebGPU fallback).
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorCoreCapabilities {
    /// Whether the backend supports hardware `16×16×16` `f16 × f16 + f32 → f32` cooperative MMA.
    pub f16_f32: bool,
    /// Whether the backend supports hardware `16×16×16` `bf16 × bf16 + f32 → f32` cooperative MMA.
    pub bf16_f32: bool,
    /// Whether the backend supports hardware `16×16×8` `tf32 × tf32 + f32 → f32` cooperative MMA.
    pub tf32_f32: bool,
    /// Whether the backend supports hardware `16×16×16` `f16 × f16 + f16 → f16` cooperative MMA.
    pub f16_f16: bool,
}

impl TensorCoreCapabilities {
    /// Returns `true` if any hardware Tensor Core / cooperative matrix format is available on the
    /// active device.
    ///
    /// # Returns
    ///
    /// `true` when at least one of `f16_f32`, `bf16_f32`, `tf32_f32`, or `f16_f16` is `true`;
    /// `false` otherwise (in which case mixed-precision kernels use portable quantized `f32`
    /// fallbacks).
    #[inline]
    pub const fn any(&self) -> bool {
        self.f16_f32 || self.bf16_f32 || self.tf32_f32 || self.f16_f16
    }
}

/// Queries hardware Tensor Core / cooperative matrix capabilities of the active CubeCL client.
///
/// Inspects `client.features().matmul.cmma` for standard `16×16×16` (`f16`, `bf16`) and
/// `16×16×8` (`tf32`) cooperative matrix multiply-accumulate configurations.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client whose GPU feature table is queried.
///
/// # Returns
///
/// A [`TensorCoreCapabilities`] summary indicating hardware support for each supported
/// cooperative MMA precision combination.
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
pub fn tensor_core_capabilities(client: &Client) -> TensorCoreCapabilities {
    let cmma = &client.features().matmul.cmma;
    let has = |ab: FloatKind, cd: FloatKind, k: u32| {
        cmma.contains(&MmaConfig {
            a_type: ElemType::Float(ab),
            b_type: ElemType::Float(ab),
            cd_type: ElemType::Float(cd),
            m: 16,
            n: 16,
            k,
        })
    };
    TensorCoreCapabilities {
        f16_f32: has(FloatKind::F16, FloatKind::F32, 16),
        bf16_f32: has(FloatKind::BF16, FloatKind::F32, 16),
        tf32_f32: has(FloatKind::TF32, FloatKind::F32, 8),
        f16_f16: has(FloatKind::F16, FloatKind::F16, 16),
    }
}

/// Checks whether `client` has hardware Tensor Core (`f32`-accumulator) support for `precision`.
///
/// Convenience wrapper around [`tensor_core_capabilities`] that checks the corresponding
/// `f32`-accumulation cooperative MMA flag (`f16_f32`, `bf16_f32`, or `tf32_f32`).
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client to query.
/// - `precision`: Target low-precision format ([`LowPrecision::F16`], [`LowPrecision::Bf16`], or
///   [`LowPrecision::Tf32`]).
///
/// # Returns
///
/// `true` if native hardware cooperative MMA with `f32` accumulation is available for `precision`;
/// `false` if mixed-precision kernels will use the portable quantized `f32` fallback.
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
#[inline]
pub fn supports_tensor_core(client: &Client, precision: LowPrecision) -> bool {
    let caps = tensor_core_capabilities(client);
    match precision {
        LowPrecision::F16 => caps.f16_f32,
        LowPrecision::Bf16 => caps.bf16_f32,
        LowPrecision::Tf32 => caps.tf32_f32,
    }
}

#[inline]
fn cmma_plane_dim(client: &Client) -> Option<u32> {
    let hw = &client.properties().hardware;
    let p = hw.plane_size_min;
    if p >= 16 && p == hw.plane_size_max && p.is_power_of_two() && p <= 64 {
        Some(p)
    } else {
        None
    }
}

/// Checks whether `client` supports `8×8×8` cooperative matrix MMA (e.g., Apple Metal
/// `simdgroup_matrix` on both native Metal and `wgpu-msl`). Kept separate from
/// [`supports_tensor_core`] so sparse kernels assuming `16×16×16` fragments are unaffected.
#[inline]
fn supports_cmma_8x8(client: &Client, ab: FloatKind, cd: FloatKind) -> bool {
    client.features().matmul.cmma.contains(&MmaConfig {
        a_type: ElemType::Float(ab),
        b_type: ElemType::Float(ab),
        cd_type: ElemType::Float(cd),
        m: 8,
        n: 8,
        k: 8,
    })
}

// ============================================================================
// Exact IEEE-754 Low-Precision Rounding Kernels (Portable f32+u32 Fallback)
// ============================================================================

/// Round an `f32` value to `f16` (`mode=0`), `bf16` (`mode=1`), or `tf32` (`mode=2`) using pure
/// `f32`/`u32` bit operations (100% portable across CUDA, Vulkan SPIR-V, and WebGPU/WGSL).
#[cube]
fn quantize_f32_elem(x: f32, #[comptime] mode: u32) -> f32 {
    let bits = u32::reinterpret(x);
    let sign = bits & 0x8000_0000u32;
    let abs_b = bits & 0x7fff_ffffu32;
    if abs_b >= 0x7f80_0000u32 {
        x
    } else if comptime!(mode == 2u32) {
        // TF32: 10-bit mantissa, 8-bit exponent (round-to-nearest-even of bottom 13 bits).
        let bias = 0x0000_0fffu32 + ((abs_b >> 13u32) & 1u32);
        let r = (abs_b + bias) & 0xffff_e000u32;
        f32::reinterpret(sign | r)
    } else if comptime!(mode == 1u32) {
        // BF16: 7-bit mantissa, 8-bit exponent (round-to-nearest-even of bottom 16 bits).
        let bias = 0x0000_7fffu32 + ((abs_b >> 16u32) & 1u32);
        let r = (abs_b + bias) & 0xffff_0000u32;
        f32::reinterpret(sign | r)
    } else {
        // F16: 10-bit mantissa, 5-bit exponent (overflow >= 65520 -> inf, normal >= 2^-14, subnormal).
        if abs_b >= 0x477f_f000u32 {
            f32::reinterpret(sign | 0x7f80_0000u32)
        } else if abs_b >= 0x3880_0000u32 {
            let bias = 0x0000_0fffu32 + ((abs_b >> 13u32) & 1u32);
            let r = (abs_b + bias) & 0xffff_e000u32;
            f32::reinterpret(sign | r)
        } else if abs_b < 0x3300_0000u32 {
            f32::reinterpret(sign)
        } else {
            let mag = f32::reinterpret(abs_b);
            let q = f32::round(mag * 16_777_216.0f32) * 5.960_464_5e-8f32;
            f32::reinterpret(sign | u32::reinterpret(q))
        }
    }
}

#[cube(launch_unchecked)]
fn quantize_f32_array_kernel(src: &[f32], dst: &mut [f32], len_u32: u32, #[comptime] mode: u32) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let len = len_u32 as usize;
    while i < len {
        dst[i] = quantize_f32_elem(src[i], mode);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn quantize_f32_submatrix_kernel(
    src: &[f32],
    dst: &mut [f32],
    src_off_u32: u32,
    src_ld_u32: u32,
    nrows_u32: u32,
    ncols_u32: u32,
    #[comptime] mode: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m = nrows_u32 as usize;
    let total = m * (ncols_u32 as usize);
    let soff = src_off_u32 as usize;
    let sld = src_ld_u32 as usize;
    while idx < total {
        let r = idx % m;
        let c = idx / m;
        dst[idx] = quantize_f32_elem(src[soff + r + c * sld], mode);
        idx += stride;
    }
}

/// Quantize a `DenseMatrix<R, f32>` into a freshly allocated `DenseMatrix<R, f32>` whose entries
/// are exact IEEE-754 `precision` values (portable across all backends including WGSL).
fn quantize_dense_f32(
    client: &Client,
    a: &DenseMatrix<f32>,
    precision: LowPrecision,
) -> DenseMatrix<f32> {
    let m = a.nrows();
    let n = a.ncols();
    let out = DenseMatrix::<f32>::uninit(client, m, n);
    let total = m * n;
    if total == 0 {
        return out;
    }
    let (cc, cd) = launch_config_1d(total);
    if a.ld() == m {
        unsafe {
            quantize_f32_array_kernel::launch_unchecked(
                client,
                cc,
                cd,
                a.as_array_arg(),
                out.as_array_arg(),
                total as u32,
                precision.mode_id(),
            );
        }
    } else {
        unsafe {
            quantize_f32_submatrix_kernel::launch_unchecked(
                client,
                cc,
                cd,
                a.as_array_arg(),
                out.as_array_arg(),
                0u32,
                a.ld() as u32,
                m as u32,
                n as u32,
                precision.mode_id(),
            );
        }
    }
    out
}

/// Quantize a `CsrMatrix<R, f32>` values buffer to `precision` (zero index copy).
fn quantize_csr_f32(
    client: &Client,
    a: &CsrMatrix<f32>,
    precision: LowPrecision,
) -> CsrMatrix<f32> {
    let nnz = a.nnz();
    let vals_handle = client.empty(nnz.max(1) * core::mem::size_of::<f32>());
    if nnz > 0 {
        let (cc, cd) = launch_config_1d(nnz);
        unsafe {
            quantize_f32_array_kernel::launch_unchecked(
                client,
                cc,
                cd,
                a.values_arg(),
                BufferArg::from_raw_parts(vals_handle.clone(), nnz),
                nnz as u32,
                precision.mode_id(),
            );
        }
    }
    CsrMatrix::from_raw_parts_with_meta(
        a.nrows(),
        a.ncols(),
        nnz,
        a.pattern_id(),
        a.is_sorted(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        vals_handle,
    )
}

// ============================================================================
// Hardware Tensor Core GEMM & SYRK Kernels (128x128 & 64x64 WMMA)
// ============================================================================

#[cube]
fn decode_tri_block_tc(bid: usize, #[comptime] is_lower: bool) -> (usize, usize) {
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

/// High-throughput `128×128` hardware Tensor Core GEMM / SYRK kernel (`8` warps, `4×2` warp grid,
/// `2×4 = 8` `16×16` `cmma::Matrix<f32>` accumulators per warp, `2` WMMA K-steps per CTA barrier).
///
/// - Converts `InA` / `InB` (`f32`, `f16`, or `bf16`) to `Mma` (`f16`, `bf16`, or `tf32`) on the
///   fly during coalesced global→shared loads (zero extra device memory or cast kernel launch).
/// - Stores `s_a` and `s_b` in their natural memory orientation (`ColMajor` for `NoTrans`,
///   `RowMajor` for `Trans`) with 16-byte-aligned bank padding so every transpose mode achieves
///   100% coalesced GMEM loads and bank-conflict-free SMEM writes.
/// - `tri_mode`: `0` = full GEMM, `1` = lower SYRK, `2` = upper SYRK.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_wmma_128_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    a: &[InA],
    b: &[InB],
    c: &mut [Out],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] k_wmma: usize,
    #[comptime] pad: usize,
    #[comptime] tri_mode: u32,
) {
    let bm = comptime!(128usize);
    let bn = comptime!(128usize);
    let bk_steps = comptime!(2usize);
    let bk = comptime!(k_wmma * bk_steps); // 32 for f16/bf16, 16 for tf32

    let (block_m, block_n) = if comptime!(tri_mode == 0u32) {
        (CUBE_POS_X as usize, CUBE_POS_Y as usize)
    } else {
        decode_tri_block_tc(CUBE_POS_X as usize, comptime!(tri_mode == 1u32))
    };

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let plane_dim = CUBE_DIM_X as usize;
    let num_threads = (CUBE_DIM_X * CUBE_DIM_Y) as usize;
    let tid = warp * plane_dim + lane;

    let warp_m = warp >> 1usize; // 0..4 (each covers 32 rows = 2 tiles of 16)
    let warp_n = warp & 1usize; // 0..2 (each covers 64 cols = 4 tiles of 16)

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let b_off = b_off_u32 as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row_base = block_m * bm;
    let col_base = block_n * bn;

    // Shared memory strides (always 16-byte aligned multiples of 8 for 16-bit or 4 for 32-bit).
    let ld_sa = comptime!(if trans_a { bk + pad } else { bm + pad });
    let s_a_len = comptime!(if trans_a { bm * ld_sa } else { ld_sa * bk });
    let ld_sb = comptime!(if trans_b { bn + pad } else { bk + pad });
    let s_b_len = comptime!(if trans_b { bk * ld_sb } else { ld_sb * bn });

    let mut s_a = Shared::<[Mma]>::new_aligned_slice(s_a_len, 16usize);
    let mut s_b = Shared::<[Mma]>::new_aligned_slice(s_b_len, 16usize);
    let mut s_c = Shared::<[f32]>::new_aligned_slice(8usize * 256usize, 16usize);

    let zero_mma = Mma::new(0.0_f32);

    // 2x4 = 8 accumulator fragments (32 x 64 output tile per warp).
    let acc00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc02 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc03 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc12 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc13 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let layout_a = comptime!(if trans_a {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });
    let layout_b = comptime!(if trans_b {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });

    let wm0 = warp_m * 32usize;
    let wm1 = wm0 + 16usize;
    let wn0 = warp_n * 64usize;
    let wn1 = wn0 + 16usize;
    let wn2 = wn0 + 32usize;
    let wn3 = wn0 + 48usize;

    let mut k0 = 0usize;
    while k0 < k {
        // 1. Coalesced load of A tile (128 x bk) into s_a with on-the-fly cast to Mma.
        if comptime!(!trans_a) {
            let mut idx = tid;
            let total_a = comptime!(bm * bk);
            while idx < total_a {
                let r = idx & 127usize;
                let dk = idx >> 7usize;
                let gr = row_base + r;
                let gk = k0 + dk;
                let v = if gr < m && gk < k {
                    Mma::cast_from(a[a_off + gr + gk * lda])
                } else {
                    zero_mma
                };
                s_a[r + dk * ld_sa] = v;
                idx += num_threads;
            }
        } else {
            let mut idx = tid;
            let total_a = comptime!(bm * bk);
            let k_mask = comptime!(bk - 1usize);
            let k_shift = comptime!(bk.trailing_zeros() as usize);
            while idx < total_a {
                let dk = idx & k_mask;
                let r = idx >> k_shift;
                let gr = row_base + r;
                let gk = k0 + dk;
                let v = if gr < m && gk < k {
                    Mma::cast_from(a[a_off + gk + gr * lda])
                } else {
                    zero_mma
                };
                s_a[r * ld_sa + dk] = v;
                idx += num_threads;
            }
        }

        // 2. Coalesced load of B tile (bk x 128) into s_b with on-the-fly cast to Mma.
        if comptime!(!trans_b) {
            let mut idx = tid;
            let total_b = comptime!(bk * bn);
            let k_mask = comptime!(bk - 1usize);
            let k_shift = comptime!(bk.trailing_zeros() as usize);
            while idx < total_b {
                let dk = idx & k_mask;
                let col = idx >> k_shift;
                let gk = k0 + dk;
                let gc = col_base + col;
                let v = if gk < k && gc < n {
                    Mma::cast_from(b[b_off + gk + gc * ldb])
                } else {
                    zero_mma
                };
                s_b[dk + col * ld_sb] = v;
                idx += num_threads;
            }
        } else {
            let mut idx = tid;
            let total_b = comptime!(bk * bn);
            while idx < total_b {
                let col = idx & 127usize;
                let dk = idx >> 7usize;
                let gk = k0 + dk;
                let gc = col_base + col;
                let v = if gk < k && gc < n {
                    Mma::cast_from(b[b_off + gc + gk * ldb])
                } else {
                    zero_mma
                };
                s_b[dk * ld_sb + col] = v;
                idx += num_threads;
            }
        }

        sync_cube();

        // 3. Tensor Core outer-product MMA over bk_steps (2 steps of k_wmma).
        #[unroll]
        for ks in 0..bk_steps {
            let k_off = ks * k_wmma;
            let a0_off = if comptime!(trans_a) {
                wm0 * ld_sa + k_off
            } else {
                wm0 + k_off * ld_sa
            };
            let a1_off = if comptime!(trans_a) {
                wm1 * ld_sa + k_off
            } else {
                wm1 + k_off * ld_sa
            };
            let b0_off = if comptime!(trans_b) {
                k_off * ld_sb + wn0
            } else {
                k_off + wn0 * ld_sb
            };
            let b1_off = if comptime!(trans_b) {
                k_off * ld_sb + wn1
            } else {
                k_off + wn1 * ld_sb
            };
            let b2_off = if comptime!(trans_b) {
                k_off * ld_sb + wn2
            } else {
                k_off + wn2 * ld_sb
            };
            let b3_off = if comptime!(trans_b) {
                k_off * ld_sb + wn3
            } else {
                k_off + wn3 * ld_sb
            };

            let fa0 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                k_wmma,
                layout_a,
                &s_a.slice(a0_off, s_a_len),
                ld_sa as u32,
            );
            let fa1 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                k_wmma,
                layout_a,
                &s_a.slice(a1_off, s_a_len),
                ld_sa as u32,
            );
            let fb0 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                k_wmma,
                layout_b,
                &s_b.slice(b0_off, s_b_len),
                ld_sb as u32,
            );
            let fb1 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                k_wmma,
                layout_b,
                &s_b.slice(b1_off, s_b_len),
                ld_sb as u32,
            );
            let fb2 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                k_wmma,
                layout_b,
                &s_b.slice(b2_off, s_b_len),
                ld_sb as u32,
            );
            let fb3 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                k_wmma,
                layout_b,
                &s_b.slice(b3_off, s_b_len),
                ld_sb as u32,
            );

            cmma::execute(&fa0, &fb0, &acc00, &acc00);
            cmma::execute(&fa0, &fb1, &acc01, &acc01);
            cmma::execute(&fa0, &fb2, &acc02, &acc02);
            cmma::execute(&fa0, &fb3, &acc03, &acc03);
            cmma::execute(&fa1, &fb0, &acc10, &acc10);
            cmma::execute(&fa1, &fb1, &acc11, &acc11);
            cmma::execute(&fa1, &fb2, &acc12, &acc12);
            cmma::execute(&fa1, &fb3, &acc13, &acc13);
        }

        sync_cube();
        k0 += bk;
    }

    // 4. Warp-private epilogue via s_c[warp * 256 .. (warp + 1) * 256] (zero CTA barriers).
    let w_base = warp * 256usize;
    let w_end = w_base + 256usize;

    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc00,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc01,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc02,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn2,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc03,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn3,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc10,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc11,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc12,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn2,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc13,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn3,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
}

/// Medium `64×64` hardware Tensor Core GEMM / SYRK kernel (`4` warps, `2×2` warp grid, `2×2 = 4`
/// `16×16` accumulators per warp) for high SM occupancy on small/medium shapes and factorization
/// trailing panels.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_wmma_64_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    a: &[InA],
    b: &[InB],
    c: &mut [Out],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] k_wmma: usize,
    #[comptime] pad: usize,
    #[comptime] tri_mode: u32,
) {
    let bm = comptime!(64usize);
    let bn = comptime!(64usize);
    let bk_steps = comptime!(2usize);
    let bk = comptime!(k_wmma * bk_steps);

    let (block_m, block_n) = if comptime!(tri_mode == 0u32) {
        (CUBE_POS_X as usize, CUBE_POS_Y as usize)
    } else {
        decode_tri_block_tc(CUBE_POS_X as usize, comptime!(tri_mode == 1u32))
    };

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let plane_dim = CUBE_DIM_X as usize;
    let num_threads = (CUBE_DIM_X * CUBE_DIM_Y) as usize;
    let tid = warp * plane_dim + lane;

    let warp_m = warp >> 1usize; // 0..2
    let warp_n = warp & 1usize; // 0..2

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let b_off = b_off_u32 as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row_base = block_m * bm;
    let col_base = block_n * bn;

    let ld_sa = comptime!(if trans_a { bk + pad } else { bm + pad });
    let s_a_len = comptime!(if trans_a { bm * ld_sa } else { ld_sa * bk });
    let ld_sb = comptime!(if trans_b { bn + pad } else { bk + pad });
    let s_b_len = comptime!(if trans_b { bk * ld_sb } else { ld_sb * bn });

    let mut s_a = Shared::<[Mma]>::new_aligned_slice(s_a_len, 16usize);
    let mut s_b = Shared::<[Mma]>::new_aligned_slice(s_b_len, 16usize);
    let mut s_c = Shared::<[f32]>::new_aligned_slice(4usize * 256usize, 16usize);

    let zero_mma = Mma::new(0.0_f32);

    let acc00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let layout_a = comptime!(if trans_a {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });
    let layout_b = comptime!(if trans_b {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });

    let wm0 = warp_m * 32usize;
    let wm1 = wm0 + 16usize;
    let wn0 = warp_n * 32usize;
    let wn1 = wn0 + 16usize;

    let mut k0 = 0usize;
    while k0 < k {
        if comptime!(!trans_a) {
            let mut idx = tid;
            let total_a = comptime!(bm * bk);
            while idx < total_a {
                let r = idx & 63usize;
                let dk = idx >> 6usize;
                let gr = row_base + r;
                let gk = k0 + dk;
                let v = if gr < m && gk < k {
                    Mma::cast_from(a[a_off + gr + gk * lda])
                } else {
                    zero_mma
                };
                s_a[r + dk * ld_sa] = v;
                idx += num_threads;
            }
        } else {
            let mut idx = tid;
            let total_a = comptime!(bm * bk);
            let k_mask = comptime!(bk - 1usize);
            let k_shift = comptime!(bk.trailing_zeros() as usize);
            while idx < total_a {
                let dk = idx & k_mask;
                let r = idx >> k_shift;
                let gr = row_base + r;
                let gk = k0 + dk;
                let v = if gr < m && gk < k {
                    Mma::cast_from(a[a_off + gk + gr * lda])
                } else {
                    zero_mma
                };
                s_a[r * ld_sa + dk] = v;
                idx += num_threads;
            }
        }

        if comptime!(!trans_b) {
            let mut idx = tid;
            let total_b = comptime!(bk * bn);
            let k_mask = comptime!(bk - 1usize);
            let k_shift = comptime!(bk.trailing_zeros() as usize);
            while idx < total_b {
                let dk = idx & k_mask;
                let col = idx >> k_shift;
                let gk = k0 + dk;
                let gc = col_base + col;
                let v = if gk < k && gc < n {
                    Mma::cast_from(b[b_off + gk + gc * ldb])
                } else {
                    zero_mma
                };
                s_b[dk + col * ld_sb] = v;
                idx += num_threads;
            }
        } else {
            let mut idx = tid;
            let total_b = comptime!(bk * bn);
            while idx < total_b {
                let col = idx & 63usize;
                let dk = idx >> 6usize;
                let gk = k0 + dk;
                let gc = col_base + col;
                let v = if gk < k && gc < n {
                    Mma::cast_from(b[b_off + gc + gk * ldb])
                } else {
                    zero_mma
                };
                s_b[dk * ld_sb + col] = v;
                idx += num_threads;
            }
        }

        sync_cube();

        #[unroll]
        for ks in 0..bk_steps {
            let k_off = ks * k_wmma;
            let a0_off = if comptime!(trans_a) {
                wm0 * ld_sa + k_off
            } else {
                wm0 + k_off * ld_sa
            };
            let a1_off = if comptime!(trans_a) {
                wm1 * ld_sa + k_off
            } else {
                wm1 + k_off * ld_sa
            };
            let b0_off = if comptime!(trans_b) {
                k_off * ld_sb + wn0
            } else {
                k_off + wn0 * ld_sb
            };
            let b1_off = if comptime!(trans_b) {
                k_off * ld_sb + wn1
            } else {
                k_off + wn1 * ld_sb
            };

            let fa0 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                k_wmma,
                layout_a,
                &s_a.slice(a0_off, s_a_len),
                ld_sa as u32,
            );
            let fa1 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                k_wmma,
                layout_a,
                &s_a.slice(a1_off, s_a_len),
                ld_sa as u32,
            );
            let fb0 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                k_wmma,
                layout_b,
                &s_b.slice(b0_off, s_b_len),
                ld_sb as u32,
            );
            let fb1 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                k_wmma,
                layout_b,
                &s_b.slice(b1_off, s_b_len),
                ld_sb as u32,
            );

            cmma::execute(&fa0, &fb0, &acc00, &acc00);
            cmma::execute(&fa0, &fb1, &acc01, &acc01);
            cmma::execute(&fa1, &fb0, &acc10, &acc10);
            cmma::execute(&fa1, &fb1, &acc11, &acc11);
        }

        sync_cube();
        k0 += bk;
    }

    let w_base = warp * 256usize;
    let w_end = w_base + 256usize;

    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc00,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc01,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc10,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc11,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_wmma_tile_epilogue<Out: Float + CubeElement>(
    s_c: &mut Shared<[f32]>,
    w_base: usize,
    w_end: usize,
    acc: &cmma::Matrix<f32>,
    c: &mut [Out],
    c_off: usize,
    ldc: usize,
    tile_row: usize,
    tile_col: usize,
    m: usize,
    n: usize,
    alpha: f32,
    beta: f32,
    lane: usize,
    plane_dim: usize,
    #[comptime] beta_is_zero: bool,
    #[comptime] tri_mode: u32,
) {
    cmma::store(
        &mut s_c.slice_mut(w_base, w_end),
        acc,
        16u32,
        cmma::MatrixLayout::ColMajor,
    );
    let mut e = lane;
    while e < 256usize {
        let lr = e & 15usize;
        let lc = e >> 4usize;
        let gr = tile_row + lr;
        let gc = tile_col + lc;
        let mut write_ok = gr < m && gc < n;
        if comptime!(tri_mode == 1u32) {
            write_ok = write_ok && gr >= gc;
        } else if comptime!(tri_mode == 2u32) {
            write_ok = write_ok && gr <= gc;
        }
        if write_ok {
            let gidx = c_off + gr + gc * ldc;
            let v = s_c[w_base + e];
            let res = if comptime!(beta_is_zero) {
                alpha * v
            } else {
                alpha * v + beta * f32::cast_from(c[gidx])
            };
            c[gidx] = Out::cast_from(res);
        }
        e += plane_dim;
    }
}

#[cube]
fn decode_swizzled_block_tc(#[comptime] tri_mode: u32) -> (usize, usize) {
    if comptime!(tri_mode == 0u32) {
        let grid_m = CUBE_COUNT_X as usize;
        let grid_n = CUBE_COUNT_Y as usize;
        let linear = (CUBE_POS_Y as usize) * grid_m + (CUBE_POS_X as usize);
        let group_size = 8usize * grid_n;
        let group_id = linear / group_size;
        let first_m = group_id * 8usize;
        let rem_m = grid_m - first_m;
        let mut actual_group_m = 8usize;
        if rem_m < 8usize {
            actual_group_m = rem_m;
        }
        let in_group = linear - group_id * group_size;
        (
            first_m + (in_group % actual_group_m),
            in_group / actual_group_m,
        )
    } else {
        decode_tri_block_tc(CUBE_POS_X as usize, comptime!(tri_mode == 1u32))
    }
}

#[cube]
fn store_vec4_cast<In: Float + CubeElement, Mma: Float + CubeElement>(
    smem: &mut Shared<[Mma]>,
    dst: usize,
    v: Vector<In, Const<4>>,
) {
    smem[dst] = Mma::cast_from(v.extract(0usize));
    smem[dst + 1usize] = Mma::cast_from(v.extract(1usize));
    smem[dst + 2usize] = Mma::cast_from(v.extract(2usize));
    smem[dst + 3usize] = Mma::cast_from(v.extract(3usize));
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn mma_128_stage<Mma: Float + CubeElement>(
    s_a: &Shared<[Mma]>,
    s_b: &Shared<[Mma]>,
    a_stage_base: usize,
    b_stage_base: usize,
    a_stage_end: usize,
    b_stage_end: usize,
    wm0: usize,
    wm1: usize,
    wn0: usize,
    wn1: usize,
    wn2: usize,
    wn3: usize,
    acc00: &cmma::Matrix<f32>,
    acc01: &cmma::Matrix<f32>,
    acc02: &cmma::Matrix<f32>,
    acc03: &cmma::Matrix<f32>,
    acc10: &cmma::Matrix<f32>,
    acc11: &cmma::Matrix<f32>,
    acc12: &cmma::Matrix<f32>,
    acc13: &cmma::Matrix<f32>,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] k_wmma: usize,
    #[comptime] bk_steps: usize,
    #[comptime] ld_sa: usize,
    #[comptime] ld_sb: usize,
) {
    let layout_a = comptime!(if trans_a {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });
    let layout_b = comptime!(if trans_b {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });

    #[unroll]
    for ks in 0..bk_steps {
        let k_off = ks * k_wmma;
        let a0_off = a_stage_base
            + if comptime!(trans_a) {
                wm0 * ld_sa + k_off
            } else {
                wm0 + k_off * ld_sa
            };
        let a1_off = a_stage_base
            + if comptime!(trans_a) {
                wm1 * ld_sa + k_off
            } else {
                wm1 + k_off * ld_sa
            };
        let b0_off = b_stage_base
            + if comptime!(trans_b) {
                k_off * ld_sb + wn0
            } else {
                k_off + wn0 * ld_sb
            };
        let b1_off = b_stage_base
            + if comptime!(trans_b) {
                k_off * ld_sb + wn1
            } else {
                k_off + wn1 * ld_sb
            };
        let b2_off = b_stage_base
            + if comptime!(trans_b) {
                k_off * ld_sb + wn2
            } else {
                k_off + wn2 * ld_sb
            };
        let b3_off = b_stage_base
            + if comptime!(trans_b) {
                k_off * ld_sb + wn3
            } else {
                k_off + wn3 * ld_sb
            };

        let fa0 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            k_wmma,
            layout_a,
            &s_a.slice(a0_off, a_stage_end),
            ld_sa as u32,
        );
        let fa1 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            k_wmma,
            layout_a,
            &s_a.slice(a1_off, a_stage_end),
            ld_sa as u32,
        );
        let fb0 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b0_off, b_stage_end),
            ld_sb as u32,
        );
        let fb1 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b1_off, b_stage_end),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb0, acc00, acc00);
        cmma::execute(&fa1, &fb0, acc10, acc10);

        let fb2 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b2_off, b_stage_end),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb1, acc01, acc01);
        cmma::execute(&fa1, &fb1, acc11, acc11);

        let fb3 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b3_off, b_stage_end),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb2, acc02, acc02);
        cmma::execute(&fa1, &fb2, acc12, acc12);
        cmma::execute(&fa0, &fb3, acc03, acc03);
        cmma::execute(&fa1, &fb3, acc13, acc13);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn mma_64_stage<Mma: Float + CubeElement>(
    s_a: &Shared<[Mma]>,
    s_b: &Shared<[Mma]>,
    a_stage_base: usize,
    b_stage_base: usize,
    a_stage_end: usize,
    b_stage_end: usize,
    wm0: usize,
    wm1: usize,
    wn0: usize,
    wn1: usize,
    acc00: &cmma::Matrix<f32>,
    acc01: &cmma::Matrix<f32>,
    acc10: &cmma::Matrix<f32>,
    acc11: &cmma::Matrix<f32>,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] k_wmma: usize,
    #[comptime] bk_steps: usize,
    #[comptime] ld_sa: usize,
    #[comptime] ld_sb: usize,
) {
    let layout_a = comptime!(if trans_a {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });
    let layout_b = comptime!(if trans_b {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });

    #[unroll]
    for ks in 0..bk_steps {
        let k_off = ks * k_wmma;
        let a0_off = a_stage_base
            + if comptime!(trans_a) {
                wm0 * ld_sa + k_off
            } else {
                wm0 + k_off * ld_sa
            };
        let a1_off = a_stage_base
            + if comptime!(trans_a) {
                wm1 * ld_sa + k_off
            } else {
                wm1 + k_off * ld_sa
            };
        let b0_off = b_stage_base
            + if comptime!(trans_b) {
                k_off * ld_sb + wn0
            } else {
                k_off + wn0 * ld_sb
            };
        let b1_off = b_stage_base
            + if comptime!(trans_b) {
                k_off * ld_sb + wn1
            } else {
                k_off + wn1 * ld_sb
            };

        let fa0 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            k_wmma,
            layout_a,
            &s_a.slice(a0_off, a_stage_end),
            ld_sa as u32,
        );
        let fa1 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            k_wmma,
            layout_a,
            &s_a.slice(a1_off, a_stage_end),
            ld_sa as u32,
        );
        let fb0 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b0_off, b_stage_end),
            ld_sb as u32,
        );
        let fb1 = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b1_off, b_stage_end),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb0, acc00, acc00);
        cmma::execute(&fa0, &fb1, acc01, acc01);
        cmma::execute(&fa1, &fb0, acc10, acc10);
        cmma::execute(&fa1, &fb1, acc11, acc11);
    }
}

/// Double-buffered, CTA-swizzled, `vec4`-vectorized `128×128` hardware Tensor Core GEMM/SYRK
/// kernel (`256` threads = `8` warps, `1` `sync_cube()` per K-tile, register prefetching
/// overlapping GMEM loads with Tensor Core MMA).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_wmma_128_vec4_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    a: &[Vector<InA, Const<4>>],
    b: &[Vector<InB, Const<4>>],
    c: &mut [Out],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off4_u32: u32,
    lda4_u32: u32,
    b_off4_u32: u32,
    ldb4_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] k_wmma: usize,
    #[comptime] bk_steps: usize,
    #[comptime] pad: usize,
    #[comptime] tri_mode: u32,
) {
    let bm = comptime!(128usize);
    let bn = comptime!(128usize);
    let bk = comptime!(k_wmma * bk_steps); // 32 or 16 for f16/bf16; 16 or 8 for tf32
    let n_loads = comptime!(bk / 8usize); // 4, 2, or 1 vec4 loads per thread per operand

    let (block_m, block_n) = decode_swizzled_block_tc(tri_mode);

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let plane_dim = comptime!(32usize);
    let tid = warp * plane_dim + lane;

    let warp_m = warp >> 1usize; // 0..4
    let warp_n = warp & 1usize; // 0..2

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let m4 = m >> 2usize;
    let n4 = n >> 2usize;
    let k4 = k >> 2usize;
    let a_off4 = a_off4_u32 as usize;
    let lda4 = lda4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row_base = block_m * bm;
    let col_base = block_n * bn;
    let row_base4 = row_base >> 2usize;
    let col_base4 = col_base >> 2usize;

    let ld_sa = comptime!(if trans_a { bk + pad } else { bm + pad });
    let s_a_stage = comptime!(if trans_a { bm * ld_sa } else { ld_sa * bk });
    let ld_sb = comptime!(if trans_b { bn + pad } else { bk + pad });
    let s_b_stage = comptime!(if trans_b { bk * ld_sb } else { ld_sb * bn });

    let mut s_a = Shared::<[Mma]>::new_aligned_slice(2usize * s_a_stage, 16usize);
    let mut s_b = Shared::<[Mma]>::new_aligned_slice(2usize * s_b_stage, 16usize);
    // 4-warp epilogue staging buffer (4 KB -> total SMEM <= 44 KB < 48 KB static CUDA limit).
    let mut s_c = Shared::<[f32]>::new_aligned_slice(4usize * 256usize, 16usize);

    let zero_a4 = Vector::<InA, Const<4>>::new(InA::new(0.0_f32));
    let zero_b4 = Vector::<InB, Const<4>>::new(InB::new(0.0_f32));

    let acc00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc02 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc03 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc12 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc13 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let wm0 = warp_m * 32usize;
    let wm1 = wm0 + 16usize;
    let wn0 = warp_n * 64usize;
    let wn1 = wn0 + 16usize;
    let wn2 = wn0 + 32usize;
    let wn3 = wn0 + 48usize;

    // Precompute thread-local GMEM/SMEM coordinates for vec4 loads (loop-invariant).
    let v4_nt = tid & 31usize;
    let v_nt = v4_nt * 4usize;
    let dk0_nt = tid >> 5usize;

    let bk4 = comptime!(bk / 4usize);
    let dk4_t = tid & comptime!(bk4 - 1usize);
    let dk_t = dk4_t * 4usize;
    let rc0_t = tid >> comptime!(bk4.trailing_zeros() as usize);
    let rc_stride_t = comptime!(256usize / bk4);

    let a_gr4 = row_base4 + v4_nt;
    let a_row_ok_nt = a_gr4 < m4;
    let b_gc4 = col_base4 + v4_nt;
    let b_col_ok_tb = b_gc4 < n4;

    if k > 0 {
        // Prologue: load tile k0 = 0 into stage 0.
        if comptime!(!trans_a) {
            #[unroll]
            for s in 0..n_loads {
                let dk = dk0_nt + s * 8usize;
                let v = if a_row_ok_nt && dk < k {
                    a[a_off4 + a_gr4 + dk * lda4]
                } else {
                    zero_a4
                };
                store_vec4_cast::<InA, Mma>(&mut s_a, v_nt + dk * ld_sa, v);
            }
        } else {
            #[unroll]
            for s in 0..n_loads {
                let r = rc0_t + s * rc_stride_t;
                let gr = row_base + r;
                let v = if gr < m && dk4_t < k4 {
                    a[a_off4 + dk4_t + gr * lda4]
                } else {
                    zero_a4
                };
                store_vec4_cast::<InA, Mma>(&mut s_a, r * ld_sa + dk_t, v);
            }
        }

        if comptime!(!trans_b) {
            #[unroll]
            for s in 0..n_loads {
                let col = rc0_t + s * rc_stride_t;
                let gc = col_base + col;
                let v = if dk4_t < k4 && gc < n {
                    b[b_off4 + dk4_t + gc * ldb4]
                } else {
                    zero_b4
                };
                store_vec4_cast::<InB, Mma>(&mut s_b, dk_t + col * ld_sb, v);
            }
        } else {
            #[unroll]
            for s in 0..n_loads {
                let dk = dk0_nt + s * 8usize;
                let v = if b_col_ok_tb && dk < k {
                    b[b_off4 + b_gc4 + dk * ldb4]
                } else {
                    zero_b4
                };
                store_vec4_cast::<InB, Mma>(&mut s_b, dk * ld_sb + v_nt, v);
            }
        }

        sync_cube();

        let mut stage = 0usize;
        let mut k0 = 0usize;
        while k0 + bk < k {
            let k_next = k0 + bk;
            let k_next4 = k_next >> 2usize;
            let full_next = k_next + bk <= k;

            // 1. Issue global-memory prefetch of tile `k_next` into registers before MMA.
            let mut pa0 = zero_a4;
            let mut pa1 = zero_a4;
            let mut pa2 = zero_a4;
            let mut pa3 = zero_a4;
            let mut pb0 = zero_b4;
            let mut pb1 = zero_b4;
            let mut pb2 = zero_b4;
            let mut pb3 = zero_b4;

            if comptime!(!trans_a) {
                if a_row_ok_nt {
                    let base_a = a_off4 + a_gr4;
                    if full_next {
                        pa0 = a[base_a + (k_next + dk0_nt) * lda4];
                        if comptime!(n_loads >= 2usize) {
                            pa1 = a[base_a + (k_next + dk0_nt + 8usize) * lda4];
                        }
                        if comptime!(n_loads >= 4usize) {
                            pa2 = a[base_a + (k_next + dk0_nt + 16usize) * lda4];
                            pa3 = a[base_a + (k_next + dk0_nt + 24usize) * lda4];
                        }
                    } else {
                        let gk0 = k_next + dk0_nt;
                        if gk0 < k {
                            pa0 = a[base_a + gk0 * lda4];
                        }
                        if comptime!(n_loads >= 2usize) {
                            let gk1 = gk0 + 8usize;
                            if gk1 < k {
                                pa1 = a[base_a + gk1 * lda4];
                            }
                        }
                        if comptime!(n_loads >= 4usize) {
                            let gk2 = gk0 + 16usize;
                            if gk2 < k {
                                pa2 = a[base_a + gk2 * lda4];
                            }
                            let gk3 = gk0 + 24usize;
                            if gk3 < k {
                                pa3 = a[base_a + gk3 * lda4];
                            }
                        }
                    }
                }
            } else {
                let gk4 = k_next4 + dk4_t;
                if full_next || gk4 < k4 {
                    let base_a = a_off4 + gk4;
                    let gr0 = row_base + rc0_t;
                    if gr0 < m {
                        pa0 = a[base_a + gr0 * lda4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gr1 = gr0 + rc_stride_t;
                        if gr1 < m {
                            pa1 = a[base_a + gr1 * lda4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gr2 = gr0 + 2usize * rc_stride_t;
                        if gr2 < m {
                            pa2 = a[base_a + gr2 * lda4];
                        }
                        let gr3 = gr0 + 3usize * rc_stride_t;
                        if gr3 < m {
                            pa3 = a[base_a + gr3 * lda4];
                        }
                    }
                }
            }

            if comptime!(!trans_b) {
                let gk4 = k_next4 + dk4_t;
                if full_next || gk4 < k4 {
                    let base_b = b_off4 + gk4;
                    let gc0 = col_base + rc0_t;
                    if gc0 < n {
                        pb0 = b[base_b + gc0 * ldb4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gc1 = gc0 + rc_stride_t;
                        if gc1 < n {
                            pb1 = b[base_b + gc1 * ldb4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gc2 = gc0 + 2usize * rc_stride_t;
                        if gc2 < n {
                            pb2 = b[base_b + gc2 * ldb4];
                        }
                        let gc3 = gc0 + 3usize * rc_stride_t;
                        if gc3 < n {
                            pb3 = b[base_b + gc3 * ldb4];
                        }
                    }
                }
            } else if b_col_ok_tb {
                let base_b = b_off4 + b_gc4;
                if full_next {
                    pb0 = b[base_b + (k_next + dk0_nt) * ldb4];
                    if comptime!(n_loads >= 2usize) {
                        pb1 = b[base_b + (k_next + dk0_nt + 8usize) * ldb4];
                    }
                    if comptime!(n_loads >= 4usize) {
                        pb2 = b[base_b + (k_next + dk0_nt + 16usize) * ldb4];
                        pb3 = b[base_b + (k_next + dk0_nt + 24usize) * ldb4];
                    }
                } else {
                    let gk0 = k_next + dk0_nt;
                    if gk0 < k {
                        pb0 = b[base_b + gk0 * ldb4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gk1 = gk0 + 8usize;
                        if gk1 < k {
                            pb1 = b[base_b + gk1 * ldb4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gk2 = gk0 + 16usize;
                        if gk2 < k {
                            pb2 = b[base_b + gk2 * ldb4];
                        }
                        let gk3 = gk0 + 24usize;
                        if gk3 < k {
                            pb3 = b[base_b + gk3 * ldb4];
                        }
                    }
                }
            }

            // 2. Execute Tensor Core MMA on current SMEM stage while prefetch is in flight.
            let a_stage_base = stage * s_a_stage;
            let b_stage_base = stage * s_b_stage;
            mma_128_stage::<Mma>(
                &s_a,
                &s_b,
                a_stage_base,
                b_stage_base,
                a_stage_base + s_a_stage,
                b_stage_base + s_b_stage,
                wm0,
                wm1,
                wn0,
                wn1,
                wn2,
                wn3,
                &acc00,
                &acc01,
                &acc02,
                &acc03,
                &acc10,
                &acc11,
                &acc12,
                &acc13,
                trans_a,
                trans_b,
                k_wmma,
                bk_steps,
                ld_sa,
                ld_sb,
            );

            // 3. Store prefetched tile into `next_stage` and sync ONCE.
            let next_stage = 1usize - stage;
            let a_next_base = next_stage * s_a_stage;
            let b_next_base = next_stage * s_b_stage;

            if comptime!(!trans_a) {
                store_vec4_cast::<InA, Mma>(&mut s_a, a_next_base + v_nt + dk0_nt * ld_sa, pa0);
                if comptime!(n_loads >= 2usize) {
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + v_nt + (dk0_nt + 8usize) * ld_sa,
                        pa1,
                    );
                }
                if comptime!(n_loads >= 4usize) {
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + v_nt + (dk0_nt + 16usize) * ld_sa,
                        pa2,
                    );
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + v_nt + (dk0_nt + 24usize) * ld_sa,
                        pa3,
                    );
                }
            } else {
                store_vec4_cast::<InA, Mma>(&mut s_a, a_next_base + rc0_t * ld_sa + dk_t, pa0);
                if comptime!(n_loads >= 2usize) {
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + (rc0_t + rc_stride_t) * ld_sa + dk_t,
                        pa1,
                    );
                }
                if comptime!(n_loads >= 4usize) {
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + (rc0_t + 2usize * rc_stride_t) * ld_sa + dk_t,
                        pa2,
                    );
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + (rc0_t + 3usize * rc_stride_t) * ld_sa + dk_t,
                        pa3,
                    );
                }
            }

            if comptime!(!trans_b) {
                store_vec4_cast::<InB, Mma>(&mut s_b, b_next_base + dk_t + rc0_t * ld_sb, pb0);
                if comptime!(n_loads >= 2usize) {
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + dk_t + (rc0_t + rc_stride_t) * ld_sb,
                        pb1,
                    );
                }
                if comptime!(n_loads >= 4usize) {
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + dk_t + (rc0_t + 2usize * rc_stride_t) * ld_sb,
                        pb2,
                    );
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + dk_t + (rc0_t + 3usize * rc_stride_t) * ld_sb,
                        pb3,
                    );
                }
            } else {
                store_vec4_cast::<InB, Mma>(&mut s_b, b_next_base + dk0_nt * ld_sb + v_nt, pb0);
                if comptime!(n_loads >= 2usize) {
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + (dk0_nt + 8usize) * ld_sb + v_nt,
                        pb1,
                    );
                }
                if comptime!(n_loads >= 4usize) {
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + (dk0_nt + 16usize) * ld_sb + v_nt,
                        pb2,
                    );
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + (dk0_nt + 24usize) * ld_sb + v_nt,
                        pb3,
                    );
                }
            }

            sync_cube();
            stage = next_stage;
            k0 = k_next;
        }

        // Epilogue MMA on the final loaded tile.
        let a_stage_base = stage * s_a_stage;
        let b_stage_base = stage * s_b_stage;
        mma_128_stage::<Mma>(
            &s_a,
            &s_b,
            a_stage_base,
            b_stage_base,
            a_stage_base + s_a_stage,
            b_stage_base + s_b_stage,
            wm0,
            wm1,
            wn0,
            wn1,
            wn2,
            wn3,
            &acc00,
            &acc01,
            &acc02,
            &acc03,
            &acc10,
            &acc11,
            &acc12,
            &acc13,
            trans_a,
            trans_b,
            k_wmma,
            bk_steps,
            ld_sa,
            ld_sb,
        );
    }

    // 4. Two-phase 4-warp epilogue using 4 KB `s_c` (single CTA barrier).
    if warp < 4usize {
        let w_base = warp * 256usize;
        let w_end = w_base + 256usize;
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc00,
            c,
            c_off,
            ldc,
            row_base + wm0,
            col_base + wn0,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc01,
            c,
            c_off,
            ldc,
            row_base + wm0,
            col_base + wn1,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc02,
            c,
            c_off,
            ldc,
            row_base + wm0,
            col_base + wn2,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc03,
            c,
            c_off,
            ldc,
            row_base + wm0,
            col_base + wn3,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc10,
            c,
            c_off,
            ldc,
            row_base + wm1,
            col_base + wn0,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc11,
            c,
            c_off,
            ldc,
            row_base + wm1,
            col_base + wn1,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc12,
            c,
            c_off,
            ldc,
            row_base + wm1,
            col_base + wn2,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc13,
            c,
            c_off,
            ldc,
            row_base + wm1,
            col_base + wn3,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
    }
    sync_cube();
    if warp >= 4usize {
        let w_base = (warp - 4usize) * 256usize;
        let w_end = w_base + 256usize;
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc00,
            c,
            c_off,
            ldc,
            row_base + wm0,
            col_base + wn0,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc01,
            c,
            c_off,
            ldc,
            row_base + wm0,
            col_base + wn1,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc02,
            c,
            c_off,
            ldc,
            row_base + wm0,
            col_base + wn2,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc03,
            c,
            c_off,
            ldc,
            row_base + wm0,
            col_base + wn3,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc10,
            c,
            c_off,
            ldc,
            row_base + wm1,
            col_base + wn0,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc11,
            c,
            c_off,
            ldc,
            row_base + wm1,
            col_base + wn1,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc12,
            c,
            c_off,
            ldc,
            row_base + wm1,
            col_base + wn2,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
        store_wmma_tile_epilogue::<Out>(
            &mut s_c,
            w_base,
            w_end,
            &acc13,
            c,
            c_off,
            ldc,
            row_base + wm1,
            col_base + wn3,
            m,
            n,
            alpha,
            beta,
            lane,
            plane_dim,
            beta_is_zero,
            tri_mode,
        );
    }
}

/// Double-buffered, CTA-swizzled, `vec4`-vectorized `64×64` hardware Tensor Core GEMM/SYRK kernel
/// (`128` threads = `4` warps, `24 KB` SMEM) for high occupancy on medium shapes & factorization
/// trailing panels.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_wmma_64_vec4_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    a: &[Vector<InA, Const<4>>],
    b: &[Vector<InB, Const<4>>],
    c: &mut [Out],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off4_u32: u32,
    lda4_u32: u32,
    b_off4_u32: u32,
    ldb4_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] k_wmma: usize,
    #[comptime] bk_steps: usize,
    #[comptime] pad: usize,
    #[comptime] tri_mode: u32,
) {
    let bm = comptime!(64usize);
    let bn = comptime!(64usize);
    let bk = comptime!(k_wmma * bk_steps); // 32 for f16/bf16; 16 for tf32
    let n_loads = comptime!(bk / 8usize); // 4 or 2

    let (block_m, block_n) = decode_swizzled_block_tc(tri_mode);

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let plane_dim = comptime!(32usize);
    let tid = warp * plane_dim + lane;

    let warp_m = warp >> 1usize; // 0..2
    let warp_n = warp & 1usize; // 0..2

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let m4 = m >> 2usize;
    let n4 = n >> 2usize;
    let k4 = k >> 2usize;
    let a_off4 = a_off4_u32 as usize;
    let lda4 = lda4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row_base = block_m * bm;
    let col_base = block_n * bn;
    let row_base4 = row_base >> 2usize;
    let col_base4 = col_base >> 2usize;

    let ld_sa = comptime!(if trans_a { bk + pad } else { bm + pad });
    let s_a_stage = comptime!(if trans_a { bm * ld_sa } else { ld_sa * bk });
    let ld_sb = comptime!(if trans_b { bn + pad } else { bk + pad });
    let s_b_stage = comptime!(if trans_b { bk * ld_sb } else { ld_sb * bn });

    let mut s_a = Shared::<[Mma]>::new_aligned_slice(2usize * s_a_stage, 16usize);
    let mut s_b = Shared::<[Mma]>::new_aligned_slice(2usize * s_b_stage, 16usize);
    let mut s_c = Shared::<[f32]>::new_aligned_slice(4usize * 256usize, 16usize);

    let zero_a4 = Vector::<InA, Const<4>>::new(InA::new(0.0_f32));
    let zero_b4 = Vector::<InB, Const<4>>::new(InB::new(0.0_f32));

    let acc00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let wm0 = warp_m * 32usize;
    let wm1 = wm0 + 16usize;
    let wn0 = warp_n * 32usize;
    let wn1 = wn0 + 16usize;

    let v4_nt = tid & 15usize;
    let v_nt = v4_nt * 4usize;
    let dk0_nt = tid >> 4usize;

    let bk4 = comptime!(bk / 4usize);
    let dk4_t = tid & comptime!(bk4 - 1usize);
    let dk_t = dk4_t * 4usize;
    let rc0_t = tid >> comptime!(bk4.trailing_zeros() as usize);
    let rc_stride_t = comptime!(128usize / bk4);

    let a_gr4 = row_base4 + v4_nt;
    let a_row_ok_nt = a_gr4 < m4;
    let b_gc4 = col_base4 + v4_nt;
    let b_col_ok_tb = b_gc4 < n4;

    if k > 0 {
        if comptime!(!trans_a) {
            #[unroll]
            for s in 0..n_loads {
                let dk = dk0_nt + s * 8usize;
                let v = if a_row_ok_nt && dk < k {
                    a[a_off4 + a_gr4 + dk * lda4]
                } else {
                    zero_a4
                };
                store_vec4_cast::<InA, Mma>(&mut s_a, v_nt + dk * ld_sa, v);
            }
        } else {
            #[unroll]
            for s in 0..n_loads {
                let r = rc0_t + s * rc_stride_t;
                let gr = row_base + r;
                let v = if gr < m && dk4_t < k4 {
                    a[a_off4 + dk4_t + gr * lda4]
                } else {
                    zero_a4
                };
                store_vec4_cast::<InA, Mma>(&mut s_a, r * ld_sa + dk_t, v);
            }
        }

        if comptime!(!trans_b) {
            #[unroll]
            for s in 0..n_loads {
                let col = rc0_t + s * rc_stride_t;
                let gc = col_base + col;
                let v = if dk4_t < k4 && gc < n {
                    b[b_off4 + dk4_t + gc * ldb4]
                } else {
                    zero_b4
                };
                store_vec4_cast::<InB, Mma>(&mut s_b, dk_t + col * ld_sb, v);
            }
        } else {
            #[unroll]
            for s in 0..n_loads {
                let dk = dk0_nt + s * 8usize;
                let v = if b_col_ok_tb && dk < k {
                    b[b_off4 + b_gc4 + dk * ldb4]
                } else {
                    zero_b4
                };
                store_vec4_cast::<InB, Mma>(&mut s_b, dk * ld_sb + v_nt, v);
            }
        }

        sync_cube();

        let mut stage = 0usize;
        let mut k0 = 0usize;
        while k0 + bk < k {
            let k_next = k0 + bk;
            let k_next4 = k_next >> 2usize;
            let full_next = k_next + bk <= k;

            let mut pa0 = zero_a4;
            let mut pa1 = zero_a4;
            let mut pa2 = zero_a4;
            let mut pa3 = zero_a4;
            let mut pb0 = zero_b4;
            let mut pb1 = zero_b4;
            let mut pb2 = zero_b4;
            let mut pb3 = zero_b4;

            if comptime!(!trans_a) {
                if a_row_ok_nt {
                    let base_a = a_off4 + a_gr4;
                    if full_next {
                        pa0 = a[base_a + (k_next + dk0_nt) * lda4];
                        if comptime!(n_loads >= 2usize) {
                            pa1 = a[base_a + (k_next + dk0_nt + 8usize) * lda4];
                        }
                        if comptime!(n_loads >= 4usize) {
                            pa2 = a[base_a + (k_next + dk0_nt + 16usize) * lda4];
                            pa3 = a[base_a + (k_next + dk0_nt + 24usize) * lda4];
                        }
                    } else {
                        let gk0 = k_next + dk0_nt;
                        if gk0 < k {
                            pa0 = a[base_a + gk0 * lda4];
                        }
                        if comptime!(n_loads >= 2usize) {
                            let gk1 = gk0 + 8usize;
                            if gk1 < k {
                                pa1 = a[base_a + gk1 * lda4];
                            }
                        }
                        if comptime!(n_loads >= 4usize) {
                            let gk2 = gk0 + 16usize;
                            if gk2 < k {
                                pa2 = a[base_a + gk2 * lda4];
                            }
                            let gk3 = gk0 + 24usize;
                            if gk3 < k {
                                pa3 = a[base_a + gk3 * lda4];
                            }
                        }
                    }
                }
            } else {
                let gk4 = k_next4 + dk4_t;
                if full_next || gk4 < k4 {
                    let base_a = a_off4 + gk4;
                    let gr0 = row_base + rc0_t;
                    if gr0 < m {
                        pa0 = a[base_a + gr0 * lda4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gr1 = gr0 + rc_stride_t;
                        if gr1 < m {
                            pa1 = a[base_a + gr1 * lda4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gr2 = gr0 + 2usize * rc_stride_t;
                        if gr2 < m {
                            pa2 = a[base_a + gr2 * lda4];
                        }
                        let gr3 = gr0 + 3usize * rc_stride_t;
                        if gr3 < m {
                            pa3 = a[base_a + gr3 * lda4];
                        }
                    }
                }
            }

            if comptime!(!trans_b) {
                let gk4 = k_next4 + dk4_t;
                if full_next || gk4 < k4 {
                    let base_b = b_off4 + gk4;
                    let gc0 = col_base + rc0_t;
                    if gc0 < n {
                        pb0 = b[base_b + gc0 * ldb4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gc1 = gc0 + rc_stride_t;
                        if gc1 < n {
                            pb1 = b[base_b + gc1 * ldb4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gc2 = gc0 + 2usize * rc_stride_t;
                        if gc2 < n {
                            pb2 = b[base_b + gc2 * ldb4];
                        }
                        let gc3 = gc0 + 3usize * rc_stride_t;
                        if gc3 < n {
                            pb3 = b[base_b + gc3 * ldb4];
                        }
                    }
                }
            } else if b_col_ok_tb {
                let base_b = b_off4 + b_gc4;
                if full_next {
                    pb0 = b[base_b + (k_next + dk0_nt) * ldb4];
                    if comptime!(n_loads >= 2usize) {
                        pb1 = b[base_b + (k_next + dk0_nt + 8usize) * ldb4];
                    }
                    if comptime!(n_loads >= 4usize) {
                        pb2 = b[base_b + (k_next + dk0_nt + 16usize) * ldb4];
                        pb3 = b[base_b + (k_next + dk0_nt + 24usize) * ldb4];
                    }
                } else {
                    let gk0 = k_next + dk0_nt;
                    if gk0 < k {
                        pb0 = b[base_b + gk0 * ldb4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gk1 = gk0 + 8usize;
                        if gk1 < k {
                            pb1 = b[base_b + gk1 * ldb4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gk2 = gk0 + 16usize;
                        if gk2 < k {
                            pb2 = b[base_b + gk2 * ldb4];
                        }
                        let gk3 = gk0 + 24usize;
                        if gk3 < k {
                            pb3 = b[base_b + gk3 * ldb4];
                        }
                    }
                }
            }

            let a_stage_base = stage * s_a_stage;
            let b_stage_base = stage * s_b_stage;
            mma_64_stage::<Mma>(
                &s_a,
                &s_b,
                a_stage_base,
                b_stage_base,
                a_stage_base + s_a_stage,
                b_stage_base + s_b_stage,
                wm0,
                wm1,
                wn0,
                wn1,
                &acc00,
                &acc01,
                &acc10,
                &acc11,
                trans_a,
                trans_b,
                k_wmma,
                bk_steps,
                ld_sa,
                ld_sb,
            );

            let next_stage = 1usize - stage;
            let a_next_base = next_stage * s_a_stage;
            let b_next_base = next_stage * s_b_stage;

            if comptime!(!trans_a) {
                store_vec4_cast::<InA, Mma>(&mut s_a, a_next_base + v_nt + dk0_nt * ld_sa, pa0);
                if comptime!(n_loads >= 2usize) {
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + v_nt + (dk0_nt + 8usize) * ld_sa,
                        pa1,
                    );
                }
                if comptime!(n_loads >= 4usize) {
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + v_nt + (dk0_nt + 16usize) * ld_sa,
                        pa2,
                    );
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + v_nt + (dk0_nt + 24usize) * ld_sa,
                        pa3,
                    );
                }
            } else {
                store_vec4_cast::<InA, Mma>(&mut s_a, a_next_base + rc0_t * ld_sa + dk_t, pa0);
                if comptime!(n_loads >= 2usize) {
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + (rc0_t + rc_stride_t) * ld_sa + dk_t,
                        pa1,
                    );
                }
                if comptime!(n_loads >= 4usize) {
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + (rc0_t + 2usize * rc_stride_t) * ld_sa + dk_t,
                        pa2,
                    );
                    store_vec4_cast::<InA, Mma>(
                        &mut s_a,
                        a_next_base + (rc0_t + 3usize * rc_stride_t) * ld_sa + dk_t,
                        pa3,
                    );
                }
            }

            if comptime!(!trans_b) {
                store_vec4_cast::<InB, Mma>(&mut s_b, b_next_base + dk_t + rc0_t * ld_sb, pb0);
                if comptime!(n_loads >= 2usize) {
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + dk_t + (rc0_t + rc_stride_t) * ld_sb,
                        pb1,
                    );
                }
                if comptime!(n_loads >= 4usize) {
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + dk_t + (rc0_t + 2usize * rc_stride_t) * ld_sb,
                        pb2,
                    );
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + dk_t + (rc0_t + 3usize * rc_stride_t) * ld_sb,
                        pb3,
                    );
                }
            } else {
                store_vec4_cast::<InB, Mma>(&mut s_b, b_next_base + dk0_nt * ld_sb + v_nt, pb0);
                if comptime!(n_loads >= 2usize) {
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + (dk0_nt + 8usize) * ld_sb + v_nt,
                        pb1,
                    );
                }
                if comptime!(n_loads >= 4usize) {
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + (dk0_nt + 16usize) * ld_sb + v_nt,
                        pb2,
                    );
                    store_vec4_cast::<InB, Mma>(
                        &mut s_b,
                        b_next_base + (dk0_nt + 24usize) * ld_sb + v_nt,
                        pb3,
                    );
                }
            }

            sync_cube();
            stage = next_stage;
            k0 = k_next;
        }

        let a_stage_base = stage * s_a_stage;
        let b_stage_base = stage * s_b_stage;
        mma_64_stage::<Mma>(
            &s_a,
            &s_b,
            a_stage_base,
            b_stage_base,
            a_stage_base + s_a_stage,
            b_stage_base + s_b_stage,
            wm0,
            wm1,
            wn0,
            wn1,
            &acc00,
            &acc01,
            &acc10,
            &acc11,
            trans_a,
            trans_b,
            k_wmma,
            bk_steps,
            ld_sa,
            ld_sb,
        );
    }

    let w_base = warp * 256usize;
    let w_end = w_base + 256usize;
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc00,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc01,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc10,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_end,
        &acc11,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
}

#[cube]
fn load_cmma_from_vec_slice<Mma: Float + CubeElement, V: Size>(
    #[comptime] ident: cmma::MatrixIdent,
    #[comptime] m: usize,
    #[comptime] n: usize,
    #[comptime] k: usize,
    layout: cmma::MatrixLayout,
    slice: &[Vector<Mma, V>],
    stride: u32,
) -> cmma::Matrix<Mma> {
    let mut mat = unsafe { cmma::Matrix::<Mma>::uninitialized(ident, m, n, k, layout) };
    cmma::load(&mut mat, slice, stride);
    mat
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn mma_128_stage_vec<Mma: Float + CubeElement, V: Size>(
    s_a: &Shared<[Vector<Mma, V>]>,
    s_b: &Shared<[Vector<Mma, V>]>,
    a_stage_base_v: usize,
    b_stage_base_v: usize,
    a_stage_end_v: usize,
    b_stage_end_v: usize,
    wm0: usize,
    wm1: usize,
    wn0: usize,
    wn1: usize,
    wn2: usize,
    wn3: usize,
    acc00: &cmma::Matrix<f32>,
    acc01: &cmma::Matrix<f32>,
    acc02: &cmma::Matrix<f32>,
    acc03: &cmma::Matrix<f32>,
    acc10: &cmma::Matrix<f32>,
    acc11: &cmma::Matrix<f32>,
    acc12: &cmma::Matrix<f32>,
    acc13: &cmma::Matrix<f32>,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] k_wmma: usize,
    #[comptime] bk_steps: usize,
    #[comptime] ld_sa: usize,
    #[comptime] ld_sb: usize,
) {
    let vlen = V::value();
    let vshift = comptime!(vlen.trailing_zeros() as usize);
    let ld_sa_v = comptime!(ld_sa / vlen);
    let ld_sb_v = comptime!(ld_sb / vlen);
    let layout_a = comptime!(if trans_a {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });
    let layout_b = comptime!(if trans_b {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });

    let wm0_v = wm0 >> vshift;
    let wm1_v = wm1 >> vshift;
    let wn0_v = wn0 >> vshift;
    let wn1_v = wn1 >> vshift;
    let wn2_v = wn2 >> vshift;
    let wn3_v = wn3 >> vshift;

    #[unroll]
    for ks in 0..bk_steps {
        let k_off = ks * k_wmma;
        let k_off_v = k_off >> vshift;
        let a0_off_v = a_stage_base_v
            + if comptime!(trans_a) {
                wm0 * ld_sa_v + k_off_v
            } else {
                wm0_v + k_off * ld_sa_v
            };
        let a1_off_v = a_stage_base_v
            + if comptime!(trans_a) {
                wm1 * ld_sa_v + k_off_v
            } else {
                wm1_v + k_off * ld_sa_v
            };
        let b0_off_v = b_stage_base_v
            + if comptime!(trans_b) {
                k_off * ld_sb_v + wn0_v
            } else {
                k_off_v + wn0 * ld_sb_v
            };
        let b1_off_v = b_stage_base_v
            + if comptime!(trans_b) {
                k_off * ld_sb_v + wn1_v
            } else {
                k_off_v + wn1 * ld_sb_v
            };
        let b2_off_v = b_stage_base_v
            + if comptime!(trans_b) {
                k_off * ld_sb_v + wn2_v
            } else {
                k_off_v + wn2 * ld_sb_v
            };
        let b3_off_v = b_stage_base_v
            + if comptime!(trans_b) {
                k_off * ld_sb_v + wn3_v
            } else {
                k_off_v + wn3 * ld_sb_v
            };

        let fa0 = load_cmma_from_vec_slice::<Mma, V>(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            k_wmma,
            layout_a,
            &s_a.slice(a0_off_v, a_stage_end_v),
            ld_sa as u32,
        );
        let fa1 = load_cmma_from_vec_slice::<Mma, V>(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            k_wmma,
            layout_a,
            &s_a.slice(a1_off_v, a_stage_end_v),
            ld_sa as u32,
        );
        let fb0 = load_cmma_from_vec_slice::<Mma, V>(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b0_off_v, b_stage_end_v),
            ld_sb as u32,
        );
        let fb1 = load_cmma_from_vec_slice::<Mma, V>(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b1_off_v, b_stage_end_v),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb0, acc00, acc00);
        cmma::execute(&fa1, &fb0, acc10, acc10);

        let fb2 = load_cmma_from_vec_slice::<Mma, V>(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b2_off_v, b_stage_end_v),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb1, acc01, acc01);
        cmma::execute(&fa1, &fb1, acc11, acc11);

        let fb3 = load_cmma_from_vec_slice::<Mma, V>(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            layout_b,
            &s_b.slice(b3_off_v, b_stage_end_v),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb2, acc02, acc02);
        cmma::execute(&fa1, &fb2, acc12, acc12);
        cmma::execute(&fa0, &fb3, acc03, acc03);
        cmma::execute(&fa1, &fb3, acc13, acc13);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_wmma_tile_epilogue_vec4<Out: Float + CubeElement>(
    s_c: &mut Shared<[Vector<f32, Const<4>>]>,
    w_base4: usize,
    w_end4: usize,
    acc: &cmma::Matrix<f32>,
    c: &mut [Vector<Out, Const<4>>],
    c_off4: usize,
    ldc4: usize,
    tile_row4: usize,
    tile_col: usize,
    m4: usize,
    n: usize,
    alpha_v4: Vector<f32, Const<4>>,
    beta_v4: Vector<f32, Const<4>>,
    lane: usize,
    full_tile: bool,
    #[comptime] alpha_is_one: bool,
    #[comptime] beta_is_zero: bool,
) {
    cmma::store(
        &mut s_c.slice_mut(w_base4, w_end4),
        acc,
        16u32,
        cmma::MatrixLayout::ColMajor,
    );
    if full_tile {
        #[unroll]
        for p in 0..2usize {
            let e = lane + p * 32usize;
            let lr4 = e & 3usize;
            let lc = e >> 2usize;
            let gidx4 = c_off4 + tile_row4 + lr4 + (tile_col + lc) * ldc4;
            let v = s_c[w_base4 + e];
            let scaled = if comptime!(alpha_is_one) {
                v
            } else {
                v * alpha_v4
            };
            let res = if comptime!(beta_is_zero) {
                scaled
            } else {
                scaled + Vector::<f32, Const<4>>::cast_from(c[gidx4]) * beta_v4
            };
            c[gidx4] = Vector::<Out, Const<4>>::cast_from(res);
        }
    } else {
        #[unroll]
        for p in 0..2usize {
            let e = lane + p * 32usize;
            let lr4 = e & 3usize;
            let lc = e >> 2usize;
            let gr4 = tile_row4 + lr4;
            let gc = tile_col + lc;
            if gr4 < m4 && gc < n {
                let gidx4 = c_off4 + gr4 + gc * ldc4;
                let v = s_c[w_base4 + e];
                let scaled = if comptime!(alpha_is_one) {
                    v
                } else {
                    v * alpha_v4
                };
                let res = if comptime!(beta_is_zero) {
                    scaled
                } else {
                    scaled + Vector::<f32, Const<4>>::cast_from(c[gidx4]) * beta_v4
                };
                c[gidx4] = Vector::<Out, Const<4>>::cast_from(res);
            }
        }
    }
}

/// High-throughput double-buffered, CTA-swizzled, directly-vectorized (`vec8` / 128-bit on
/// CUDA/HIP for `f16`/`bf16`, `vec4` on Vulkan SPIR-V or `f32` inputs) `128×128` hardware Tensor
/// Core GEMM kernel with vectorized shared-memory staging and `vec4` coalesced `C` epilogue.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_wmma_128_fast_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
    V: Size,
>(
    a: &[Vector<InA, V>],
    b: &[Vector<InB, V>],
    c: &mut [Vector<Out, Const<4>>],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off_v_u32: u32,
    lda_v_u32: u32,
    b_off_v_u32: u32,
    ldb_v_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] alpha_is_one: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] k_wmma: usize,
    #[comptime] bk_steps: usize,
    #[comptime] pad: usize,
    #[comptime] sc_warps: usize,
) {
    let bm = comptime!(128usize);
    let bn = comptime!(128usize);
    let bk = comptime!(k_wmma * bk_steps);
    let vlen = V::value();
    let vshift = comptime!(vlen.trailing_zeros() as usize);
    let n_loads = comptime!(bk / (2usize * vlen));

    let (block_m, block_n) = decode_swizzled_block_tc(0u32);

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;

    let warp_m = warp >> 1usize; // 0..4
    let warp_n = warp & 1usize; // 0..2

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let m_v = m >> vshift;
    let n_v = n >> vshift;
    let k_v = k >> vshift;
    let m4 = m >> 2usize;
    let a_off_v = a_off_v_u32 as usize;
    let lda_v = lda_v_u32 as usize;
    let b_off_v = b_off_v_u32 as usize;
    let ldb_v = ldb_v_u32 as usize;
    let c_off4 = c_off4_u32 as usize;
    let ldc4 = ldc4_u32 as usize;

    let row_base = block_m * bm;
    let col_base = block_n * bn;
    let row_base_v = row_base >> vshift;
    let col_base_v = col_base >> vshift;
    let row_base4 = row_base >> 2usize;

    let ld_sa = comptime!(if trans_a { bk + pad } else { bm + pad });
    let ld_sa_v = comptime!(ld_sa / vlen);
    let s_a_stage_v = comptime!(if trans_a { bm * ld_sa_v } else { ld_sa_v * bk });
    let ld_sb = comptime!(if trans_b { bn + pad } else { bk + pad });
    let ld_sb_v = comptime!(ld_sb / vlen);
    let s_b_stage_v = comptime!(if trans_b { bk * ld_sb_v } else { ld_sb_v * bn });

    let mut s_a = Shared::<[Vector<Mma, V>]>::new_aligned_slice(2usize * s_a_stage_v, 16usize);
    let mut s_b = Shared::<[Vector<Mma, V>]>::new_aligned_slice(2usize * s_b_stage_v, 16usize);
    let mut s_c = Shared::<[Vector<f32, Const<4>>]>::new_aligned_slice(sc_warps * 64usize, 16usize);

    let zero_a = Vector::<InA, V>::new(InA::new(0.0_f32));
    let zero_b = Vector::<InB, V>::new(InB::new(0.0_f32));

    let acc00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc02 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc03 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc12 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc13 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let wm0 = warp_m * 32usize;
    let wm1 = wm0 + 16usize;
    let wn0 = warp_n * 64usize;
    let wn1 = wn0 + 16usize;
    let wn2 = wn0 + 32usize;
    let wn3 = wn0 + 48usize;

    let bm_v = comptime!(bm / vlen);
    let v_nt = tid & comptime!(bm_v - 1usize);
    let dk0_nt = tid >> comptime!(bm_v.trailing_zeros() as usize);
    let dk_stride_nt = comptime!(256usize / bm_v);

    let bk_v = comptime!(bk / vlen);
    let dk_v_t = tid & comptime!(bk_v - 1usize);
    let rc0_t = tid >> comptime!(bk_v.trailing_zeros() as usize);
    let rc_stride_t = comptime!(256usize / bk_v);

    let a_gr_v = row_base_v + v_nt;
    let a_row_ok_nt = a_gr_v < m_v;
    let b_gc_v = col_base_v + v_nt;
    let b_col_ok_tb = b_gc_v < n_v;

    if k > 0 {
        // Prologue: load tile k0 = 0 into stage 0.
        if comptime!(!trans_a) {
            #[unroll]
            for s in 0..n_loads {
                let dk = dk0_nt + s * dk_stride_nt;
                let v = if a_row_ok_nt && dk < k {
                    a[a_off_v + a_gr_v + dk * lda_v]
                } else {
                    zero_a
                };
                s_a[v_nt + dk * ld_sa_v] = Vector::<Mma, V>::cast_from(v);
            }
        } else {
            #[unroll]
            for s in 0..n_loads {
                let r = rc0_t + s * rc_stride_t;
                let gr = row_base + r;
                let v = if gr < m && dk_v_t < k_v {
                    a[a_off_v + dk_v_t + gr * lda_v]
                } else {
                    zero_a
                };
                s_a[r * ld_sa_v + dk_v_t] = Vector::<Mma, V>::cast_from(v);
            }
        }

        if comptime!(!trans_b) {
            #[unroll]
            for s in 0..n_loads {
                let col = rc0_t + s * rc_stride_t;
                let gc = col_base + col;
                let v = if dk_v_t < k_v && gc < n {
                    b[b_off_v + dk_v_t + gc * ldb_v]
                } else {
                    zero_b
                };
                s_b[dk_v_t + col * ld_sb_v] = Vector::<Mma, V>::cast_from(v);
            }
        } else {
            #[unroll]
            for s in 0..n_loads {
                let dk = dk0_nt + s * dk_stride_nt;
                let v = if b_col_ok_tb && dk < k {
                    b[b_off_v + b_gc_v + dk * ldb_v]
                } else {
                    zero_b
                };
                s_b[dk * ld_sb_v + v_nt] = Vector::<Mma, V>::cast_from(v);
            }
        }

        sync_cube();

        let mut stage = 0usize;
        let mut k0 = 0usize;
        while k0 + bk < k {
            let k_next = k0 + bk;
            let k_next_v = k_next >> vshift;
            let full_next = k_next + bk <= k;

            // 1. Issue register prefetch of tile `k_next` before executing MMA on `stage`.
            let mut pa0 = zero_a;
            let mut pa1 = zero_a;
            let mut pa2 = zero_a;
            let mut pa3 = zero_a;
            let mut pb0 = zero_b;
            let mut pb1 = zero_b;
            let mut pb2 = zero_b;
            let mut pb3 = zero_b;

            if comptime!(!trans_a) {
                if a_row_ok_nt {
                    let base_a = a_off_v + a_gr_v;
                    if full_next {
                        pa0 = a[base_a + (k_next + dk0_nt) * lda_v];
                        if comptime!(n_loads >= 2usize) {
                            pa1 = a[base_a + (k_next + dk0_nt + dk_stride_nt) * lda_v];
                        }
                        if comptime!(n_loads >= 4usize) {
                            pa2 = a[base_a + (k_next + dk0_nt + 2usize * dk_stride_nt) * lda_v];
                            pa3 = a[base_a + (k_next + dk0_nt + 3usize * dk_stride_nt) * lda_v];
                        }
                    } else {
                        let gk0 = k_next + dk0_nt;
                        if gk0 < k {
                            pa0 = a[base_a + gk0 * lda_v];
                        }
                        if comptime!(n_loads >= 2usize) {
                            let gk1 = gk0 + dk_stride_nt;
                            if gk1 < k {
                                pa1 = a[base_a + gk1 * lda_v];
                            }
                        }
                        if comptime!(n_loads >= 4usize) {
                            let gk2 = gk0 + 2usize * dk_stride_nt;
                            if gk2 < k {
                                pa2 = a[base_a + gk2 * lda_v];
                            }
                            let gk3 = gk0 + 3usize * dk_stride_nt;
                            if gk3 < k {
                                pa3 = a[base_a + gk3 * lda_v];
                            }
                        }
                    }
                }
            } else {
                let gk_v = k_next_v + dk_v_t;
                if full_next || gk_v < k_v {
                    let base_a = a_off_v + gk_v;
                    let gr0 = row_base + rc0_t;
                    if gr0 < m {
                        pa0 = a[base_a + gr0 * lda_v];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gr1 = gr0 + rc_stride_t;
                        if gr1 < m {
                            pa1 = a[base_a + gr1 * lda_v];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gr2 = gr0 + 2usize * rc_stride_t;
                        if gr2 < m {
                            pa2 = a[base_a + gr2 * lda_v];
                        }
                        let gr3 = gr0 + 3usize * rc_stride_t;
                        if gr3 < m {
                            pa3 = a[base_a + gr3 * lda_v];
                        }
                    }
                }
            }

            if comptime!(!trans_b) {
                let gk_v = k_next_v + dk_v_t;
                if full_next || gk_v < k_v {
                    let base_b = b_off_v + gk_v;
                    let gc0 = col_base + rc0_t;
                    if gc0 < n {
                        pb0 = b[base_b + gc0 * ldb_v];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gc1 = gc0 + rc_stride_t;
                        if gc1 < n {
                            pb1 = b[base_b + gc1 * ldb_v];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gc2 = gc0 + 2usize * rc_stride_t;
                        if gc2 < n {
                            pb2 = b[base_b + gc2 * ldb_v];
                        }
                        let gc3 = gc0 + 3usize * rc_stride_t;
                        if gc3 < n {
                            pb3 = b[base_b + gc3 * ldb_v];
                        }
                    }
                }
            } else if b_col_ok_tb {
                let base_b = b_off_v + b_gc_v;
                if full_next {
                    pb0 = b[base_b + (k_next + dk0_nt) * ldb_v];
                    if comptime!(n_loads >= 2usize) {
                        pb1 = b[base_b + (k_next + dk0_nt + dk_stride_nt) * ldb_v];
                    }
                    if comptime!(n_loads >= 4usize) {
                        pb2 = b[base_b + (k_next + dk0_nt + 2usize * dk_stride_nt) * ldb_v];
                        pb3 = b[base_b + (k_next + dk0_nt + 3usize * dk_stride_nt) * ldb_v];
                    }
                } else {
                    let gk0 = k_next + dk0_nt;
                    if gk0 < k {
                        pb0 = b[base_b + gk0 * ldb_v];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gk1 = gk0 + dk_stride_nt;
                        if gk1 < k {
                            pb1 = b[base_b + gk1 * ldb_v];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gk2 = gk0 + 2usize * dk_stride_nt;
                        if gk2 < k {
                            pb2 = b[base_b + gk2 * ldb_v];
                        }
                        let gk3 = gk0 + 3usize * dk_stride_nt;
                        if gk3 < k {
                            pb3 = b[base_b + gk3 * ldb_v];
                        }
                    }
                }
            }

            // 2. Execute Tensor Core MMA on current SMEM stage while prefetch is in flight.
            let a_stage_base_v = stage * s_a_stage_v;
            let b_stage_base_v = stage * s_b_stage_v;
            mma_128_stage_vec::<Mma, V>(
                &s_a,
                &s_b,
                a_stage_base_v,
                b_stage_base_v,
                a_stage_base_v + s_a_stage_v,
                b_stage_base_v + s_b_stage_v,
                wm0,
                wm1,
                wn0,
                wn1,
                wn2,
                wn3,
                &acc00,
                &acc01,
                &acc02,
                &acc03,
                &acc10,
                &acc11,
                &acc12,
                &acc13,
                trans_a,
                trans_b,
                k_wmma,
                bk_steps,
                ld_sa,
                ld_sb,
            );

            // 3. Vectorized SMEM store into `next_stage` and single CTA barrier.
            let next_stage = 1usize - stage;
            let a_next_base_v = next_stage * s_a_stage_v;
            let b_next_base_v = next_stage * s_b_stage_v;

            if comptime!(!trans_a) {
                s_a[a_next_base_v + v_nt + dk0_nt * ld_sa_v] = Vector::<Mma, V>::cast_from(pa0);
                if comptime!(n_loads >= 2usize) {
                    s_a[a_next_base_v + v_nt + (dk0_nt + dk_stride_nt) * ld_sa_v] =
                        Vector::<Mma, V>::cast_from(pa1);
                }
                if comptime!(n_loads >= 4usize) {
                    s_a[a_next_base_v + v_nt + (dk0_nt + 2usize * dk_stride_nt) * ld_sa_v] =
                        Vector::<Mma, V>::cast_from(pa2);
                    s_a[a_next_base_v + v_nt + (dk0_nt + 3usize * dk_stride_nt) * ld_sa_v] =
                        Vector::<Mma, V>::cast_from(pa3);
                }
            } else {
                s_a[a_next_base_v + rc0_t * ld_sa_v + dk_v_t] = Vector::<Mma, V>::cast_from(pa0);
                if comptime!(n_loads >= 2usize) {
                    s_a[a_next_base_v + (rc0_t + rc_stride_t) * ld_sa_v + dk_v_t] =
                        Vector::<Mma, V>::cast_from(pa1);
                }
                if comptime!(n_loads >= 4usize) {
                    s_a[a_next_base_v + (rc0_t + 2usize * rc_stride_t) * ld_sa_v + dk_v_t] =
                        Vector::<Mma, V>::cast_from(pa2);
                    s_a[a_next_base_v + (rc0_t + 3usize * rc_stride_t) * ld_sa_v + dk_v_t] =
                        Vector::<Mma, V>::cast_from(pa3);
                }
            }

            if comptime!(!trans_b) {
                s_b[b_next_base_v + dk_v_t + rc0_t * ld_sb_v] = Vector::<Mma, V>::cast_from(pb0);
                if comptime!(n_loads >= 2usize) {
                    s_b[b_next_base_v + dk_v_t + (rc0_t + rc_stride_t) * ld_sb_v] =
                        Vector::<Mma, V>::cast_from(pb1);
                }
                if comptime!(n_loads >= 4usize) {
                    s_b[b_next_base_v + dk_v_t + (rc0_t + 2usize * rc_stride_t) * ld_sb_v] =
                        Vector::<Mma, V>::cast_from(pb2);
                    s_b[b_next_base_v + dk_v_t + (rc0_t + 3usize * rc_stride_t) * ld_sb_v] =
                        Vector::<Mma, V>::cast_from(pb3);
                }
            } else {
                s_b[b_next_base_v + dk0_nt * ld_sb_v + v_nt] = Vector::<Mma, V>::cast_from(pb0);
                if comptime!(n_loads >= 2usize) {
                    s_b[b_next_base_v + (dk0_nt + dk_stride_nt) * ld_sb_v + v_nt] =
                        Vector::<Mma, V>::cast_from(pb1);
                }
                if comptime!(n_loads >= 4usize) {
                    s_b[b_next_base_v + (dk0_nt + 2usize * dk_stride_nt) * ld_sb_v + v_nt] =
                        Vector::<Mma, V>::cast_from(pb2);
                    s_b[b_next_base_v + (dk0_nt + 3usize * dk_stride_nt) * ld_sb_v + v_nt] =
                        Vector::<Mma, V>::cast_from(pb3);
                }
            }

            sync_cube();
            stage = next_stage;
            k0 = k_next;
        }

        // Epilogue MMA on the final loaded tile.
        let a_stage_base_v = stage * s_a_stage_v;
        let b_stage_base_v = stage * s_b_stage_v;
        mma_128_stage_vec::<Mma, V>(
            &s_a,
            &s_b,
            a_stage_base_v,
            b_stage_base_v,
            a_stage_base_v + s_a_stage_v,
            b_stage_base_v + s_b_stage_v,
            wm0,
            wm1,
            wn0,
            wn1,
            wn2,
            wn3,
            &acc00,
            &acc01,
            &acc02,
            &acc03,
            &acc10,
            &acc11,
            &acc12,
            &acc13,
            trans_a,
            trans_b,
            k_wmma,
            bk_steps,
            ld_sa,
            ld_sb,
        );
    }

    // 4. Coalesced `vec4` epilogue (all 8 warps in parallel when `sc_warps == 8`, zero barriers).
    let full_tile = row_base + bm <= m && col_base + bn <= n;
    let alpha_v4 = Vector::<f32, Const<4>>::new(alpha);
    let beta_v4 = Vector::<f32, Const<4>>::new(beta);
    let wm0_4 = row_base4 + (wm0 >> 2usize);
    let wm1_4 = row_base4 + (wm1 >> 2usize);

    if comptime!(sc_warps == 8usize) {
        let w_base4 = warp * 64usize;
        let w_end4 = w_base4 + 64usize;
        store_wmma_tile_epilogue_vec4::<Out>(
            &mut s_c,
            w_base4,
            w_end4,
            &acc00,
            c,
            c_off4,
            ldc4,
            wm0_4,
            col_base + wn0,
            m4,
            n,
            alpha_v4,
            beta_v4,
            lane,
            full_tile,
            alpha_is_one,
            beta_is_zero,
        );
        store_wmma_tile_epilogue_vec4::<Out>(
            &mut s_c,
            w_base4,
            w_end4,
            &acc01,
            c,
            c_off4,
            ldc4,
            wm0_4,
            col_base + wn1,
            m4,
            n,
            alpha_v4,
            beta_v4,
            lane,
            full_tile,
            alpha_is_one,
            beta_is_zero,
        );
        store_wmma_tile_epilogue_vec4::<Out>(
            &mut s_c,
            w_base4,
            w_end4,
            &acc02,
            c,
            c_off4,
            ldc4,
            wm0_4,
            col_base + wn2,
            m4,
            n,
            alpha_v4,
            beta_v4,
            lane,
            full_tile,
            alpha_is_one,
            beta_is_zero,
        );
        store_wmma_tile_epilogue_vec4::<Out>(
            &mut s_c,
            w_base4,
            w_end4,
            &acc03,
            c,
            c_off4,
            ldc4,
            wm0_4,
            col_base + wn3,
            m4,
            n,
            alpha_v4,
            beta_v4,
            lane,
            full_tile,
            alpha_is_one,
            beta_is_zero,
        );
        store_wmma_tile_epilogue_vec4::<Out>(
            &mut s_c,
            w_base4,
            w_end4,
            &acc10,
            c,
            c_off4,
            ldc4,
            wm1_4,
            col_base + wn0,
            m4,
            n,
            alpha_v4,
            beta_v4,
            lane,
            full_tile,
            alpha_is_one,
            beta_is_zero,
        );
        store_wmma_tile_epilogue_vec4::<Out>(
            &mut s_c,
            w_base4,
            w_end4,
            &acc11,
            c,
            c_off4,
            ldc4,
            wm1_4,
            col_base + wn1,
            m4,
            n,
            alpha_v4,
            beta_v4,
            lane,
            full_tile,
            alpha_is_one,
            beta_is_zero,
        );
        store_wmma_tile_epilogue_vec4::<Out>(
            &mut s_c,
            w_base4,
            w_end4,
            &acc12,
            c,
            c_off4,
            ldc4,
            wm1_4,
            col_base + wn2,
            m4,
            n,
            alpha_v4,
            beta_v4,
            lane,
            full_tile,
            alpha_is_one,
            beta_is_zero,
        );
        store_wmma_tile_epilogue_vec4::<Out>(
            &mut s_c,
            w_base4,
            w_end4,
            &acc13,
            c,
            c_off4,
            ldc4,
            wm1_4,
            col_base + wn3,
            m4,
            n,
            alpha_v4,
            beta_v4,
            lane,
            full_tile,
            alpha_is_one,
            beta_is_zero,
        );
    } else {
        if warp < 4usize {
            let w_base4 = warp * 64usize;
            let w_end4 = w_base4 + 64usize;
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc00,
                c,
                c_off4,
                ldc4,
                wm0_4,
                col_base + wn0,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc01,
                c,
                c_off4,
                ldc4,
                wm0_4,
                col_base + wn1,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc02,
                c,
                c_off4,
                ldc4,
                wm0_4,
                col_base + wn2,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc03,
                c,
                c_off4,
                ldc4,
                wm0_4,
                col_base + wn3,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc10,
                c,
                c_off4,
                ldc4,
                wm1_4,
                col_base + wn0,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc11,
                c,
                c_off4,
                ldc4,
                wm1_4,
                col_base + wn1,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc12,
                c,
                c_off4,
                ldc4,
                wm1_4,
                col_base + wn2,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc13,
                c,
                c_off4,
                ldc4,
                wm1_4,
                col_base + wn3,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
        }
        sync_cube();
        if warp >= 4usize {
            let w_base4 = (warp - 4usize) * 64usize;
            let w_end4 = w_base4 + 64usize;
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc00,
                c,
                c_off4,
                ldc4,
                wm0_4,
                col_base + wn0,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc01,
                c,
                c_off4,
                ldc4,
                wm0_4,
                col_base + wn1,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc02,
                c,
                c_off4,
                ldc4,
                wm0_4,
                col_base + wn2,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc03,
                c,
                c_off4,
                ldc4,
                wm0_4,
                col_base + wn3,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc10,
                c,
                c_off4,
                ldc4,
                wm1_4,
                col_base + wn0,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc11,
                c,
                c_off4,
                ldc4,
                wm1_4,
                col_base + wn1,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc12,
                c,
                c_off4,
                ldc4,
                wm1_4,
                col_base + wn2,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
            store_wmma_tile_epilogue_vec4::<Out>(
                &mut s_c,
                w_base4,
                w_end4,
                &acc13,
                c,
                c_off4,
                ldc4,
                wm1_4,
                col_base + wn3,
                m4,
                n,
                alpha_v4,
                beta_v4,
                lane,
                full_tile,
                alpha_is_one,
                beta_is_zero,
            );
        }
    }
}

/// Launch hardware Tensor Core GEMM (`tri_mode == 0`) or SYRK (`1` lower, `2` upper).
#[allow(clippy::too_many_arguments)]
fn launch_wmma_gemm<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    client: &Client,
    plane_dim: u32,
    trans_a: Transpose,
    trans_b: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
    beta: f32,
    c: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    k_wmma: usize,
    pad: usize,
    tri_mode: u32,
) {
    let ta = matches!(trans_a, Transpose::Trans);
    let tb = matches!(trans_b, Transpose::Trans);
    let alpha_is_one = alpha == 1.0f32;
    let beta_is_zero = beta == 0.0f32;
    let hw = &client.properties().hardware;
    let max_smem = hw.max_shared_memory_size;
    let max_vec = hw.max_vector_size;

    let a_vec4 = a_offset.is_multiple_of(4)
        && lda.is_multiple_of(4)
        && if ta {
            k.is_multiple_of(4)
        } else {
            m.is_multiple_of(4)
        };
    let b_vec4 = b_offset.is_multiple_of(4)
        && ldb.is_multiple_of(4)
        && if tb {
            n.is_multiple_of(4)
        } else {
            k.is_multiple_of(4)
        };
    let c_vec4 =
        tri_mode == 0 && c_offset.is_multiple_of(4) && ldc.is_multiple_of(4) && m.is_multiple_of(4);
    let use_vec4 = plane_dim == 32 && a_vec4 && b_vec4;

    let a_vec8 = a_offset.is_multiple_of(8)
        && lda.is_multiple_of(8)
        && if ta {
            k.is_multiple_of(8)
        } else {
            m.is_multiple_of(8)
        };
    let b_vec8 = b_offset.is_multiple_of(8)
        && ldb.is_multiple_of(8)
        && if tb {
            n.is_multiple_of(8)
        } else {
            k.is_multiple_of(8)
        };
    // Use 128-bit `vec8` direct GMEM->SMEM loads/stores for 2-byte inputs (`f16`/`bf16`) on
    // backends supporting 8-wide vectors (CUDA/HIP).
    let use_vec8 = plane_dim == 32
        && max_vec >= 8
        && core::mem::size_of::<InA>() == 2
        && core::mem::size_of::<InB>() == 2
        && core::mem::size_of::<Mma>() == 2
        && k_wmma == 16
        && pad.is_multiple_of(8)
        && a_vec8
        && b_vec8;

    let use_128 = if tri_mode == 0 {
        let g128 = m.div_ceil(128) * n.div_ceil(128);
        g128 >= 32 && m >= 128 && n >= 128
    } else {
        let t128 = n.div_ceil(128);
        t128 * (t128 + 1) / 2 >= 28 && n >= 256
    };

    if use_128 {
        let cube_count = if tri_mode == 0 {
            CubeCount::Static(m.div_ceil(128) as u32, n.div_ceil(128) as u32, 1)
        } else {
            let t = n.div_ceil(128);
            CubeCount::Static((t * (t + 1) / 2) as u32, 1, 1)
        };
        if use_vec4 && c_vec4 && max_smem >= 29_696 {
            // For 16×16×16 (`k_wmma == 16`) with `vec8` (CUDA/HIP), `bk_steps = 1` (`BK = 16`,
            // `n_loads = 1`) keeps double-buffered SMEM (`s_a + s_b + s_c`) at ~28.5 KB so 2
            // CTAs/SM fit concurrently inside a 64 KB SMEM carveout and halves prefetch registers.
            // For `vec4` (Vulkan SPIR-V), `bk_steps = 2` halves `OpControlBarrier` frequency and
            // is ~34% faster on NVIDIA Vulkan.
            let bk_steps = if use_vec8 && k_wmma == 16 {
                1usize
            } else if max_smem >= 46_080 {
                2usize
            } else {
                1usize
            };
            let bk = k_wmma * bk_steps;
            let ld_sa = if ta { bk + pad } else { 128 + pad };
            let s_a_stage = if ta { 128 * ld_sa } else { ld_sa * bk };
            let ld_sb = if tb { 128 + pad } else { bk + pad };
            let s_b_stage = if tb { bk * ld_sb } else { ld_sb * 128 };
            let s_ab_bytes = 2 * (s_a_stage + s_b_stage) * core::mem::size_of::<Mma>();
            // Leave small headroom for compiler/alignment padding on 48 KB Vulkan devices.
            let sc_warps = if s_ab_bytes + 8_192 + 512 <= max_smem {
                8usize
            } else {
                4usize
            };
            if use_vec8 {
                unsafe {
                    gemm_wmma_128_fast_kernel::launch_unchecked::<InA, InB, Mma, Out>(
                        client,
                        cube_count,
                        CubeDim::new_2d(32, 8),
                        8usize,
                        a.as_vec_arg(8),
                        b.as_vec_arg(8),
                        c.as_vec4_arg(),
                        alpha,
                        beta,
                        m as u32,
                        n as u32,
                        k as u32,
                        (a_offset / 8) as u32,
                        (lda / 8) as u32,
                        (b_offset / 8) as u32,
                        (ldb / 8) as u32,
                        (c_offset / 4) as u32,
                        (ldc / 4) as u32,
                        ta,
                        tb,
                        alpha_is_one,
                        beta_is_zero,
                        k_wmma,
                        bk_steps,
                        pad,
                        sc_warps,
                    );
                }
            } else {
                unsafe {
                    gemm_wmma_128_fast_kernel::launch_unchecked::<InA, InB, Mma, Out>(
                        client,
                        cube_count,
                        CubeDim::new_2d(32, 8),
                        4usize,
                        a.as_vec4_arg(),
                        b.as_vec4_arg(),
                        c.as_vec4_arg(),
                        alpha,
                        beta,
                        m as u32,
                        n as u32,
                        k as u32,
                        (a_offset / 4) as u32,
                        (lda / 4) as u32,
                        (b_offset / 4) as u32,
                        (ldb / 4) as u32,
                        (c_offset / 4) as u32,
                        (ldc / 4) as u32,
                        ta,
                        tb,
                        alpha_is_one,
                        beta_is_zero,
                        k_wmma,
                        bk_steps,
                        pad,
                        sc_warps,
                    );
                }
            }
        } else if use_vec4 && max_smem >= 29_696 {
            let bk_steps = if max_smem >= 46_080 { 2usize } else { 1usize };
            unsafe {
                gemm_wmma_128_vec4_kernel::launch_unchecked::<InA, InB, Mma, Out>(
                    client,
                    cube_count,
                    CubeDim::new_2d(32, 8),
                    a.as_vec4_arg(),
                    b.as_vec4_arg(),
                    c.as_arg(),
                    alpha,
                    beta,
                    m as u32,
                    n as u32,
                    k as u32,
                    (a_offset / 4) as u32,
                    (lda / 4) as u32,
                    (b_offset / 4) as u32,
                    (ldb / 4) as u32,
                    c_offset as u32,
                    ldc as u32,
                    ta,
                    tb,
                    beta_is_zero,
                    k_wmma,
                    bk_steps,
                    pad,
                    tri_mode,
                );
            }
        } else {
            unsafe {
                gemm_wmma_128_kernel::launch_unchecked::<InA, InB, Mma, Out>(
                    client,
                    cube_count,
                    CubeDim::new_2d(plane_dim, 8),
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
                    ta,
                    tb,
                    beta_is_zero,
                    k_wmma,
                    pad,
                    tri_mode,
                );
            }
        }
    } else {
        let cube_count = if tri_mode == 0 {
            CubeCount::Static(m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1)
        } else {
            let t = n.div_ceil(64);
            CubeCount::Static((t * (t + 1) / 2) as u32, 1, 1)
        };
        if use_vec4 && max_smem >= 25_600 {
            unsafe {
                gemm_wmma_64_vec4_kernel::launch_unchecked::<InA, InB, Mma, Out>(
                    client,
                    cube_count,
                    CubeDim::new_2d(32, 4),
                    a.as_vec4_arg(),
                    b.as_vec4_arg(),
                    c.as_arg(),
                    alpha,
                    beta,
                    m as u32,
                    n as u32,
                    k as u32,
                    (a_offset / 4) as u32,
                    (lda / 4) as u32,
                    (b_offset / 4) as u32,
                    (ldb / 4) as u32,
                    c_offset as u32,
                    ldc as u32,
                    ta,
                    tb,
                    beta_is_zero,
                    k_wmma,
                    2usize,
                    pad,
                    tri_mode,
                );
            }
        } else {
            unsafe {
                gemm_wmma_64_kernel::launch_unchecked::<InA, InB, Mma, Out>(
                    client,
                    cube_count,
                    CubeDim::new_2d(plane_dim, 4),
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
                    ta,
                    tb,
                    beta_is_zero,
                    k_wmma,
                    pad,
                    tri_mode,
                );
            }
        }
    }
}

// ============================================================================
// Hardware 8×8×8 Cooperative Matrix GEMM & SYRK Kernels (Apple Metal simdgroup_matrix)
// ============================================================================

#[cube]
#[allow(clippy::too_many_arguments)]
fn mma_cmma8_64_stage_vec4<Mma: Float + CubeElement>(
    s_a: &Shared<[Vector<Mma, Const<4>>]>,
    s_b: &Shared<[Vector<Mma, Const<4>>]>,
    a_stage_base4: usize,
    b_stage_base4: usize,
    a_stage_end4: usize,
    b_stage_end4: usize,
    wm0: usize,
    wn0: usize,
    acc00: &cmma::Matrix<f32>,
    acc01: &cmma::Matrix<f32>,
    acc02: &cmma::Matrix<f32>,
    acc03: &cmma::Matrix<f32>,
    acc10: &cmma::Matrix<f32>,
    acc11: &cmma::Matrix<f32>,
    acc12: &cmma::Matrix<f32>,
    acc13: &cmma::Matrix<f32>,
    acc20: &cmma::Matrix<f32>,
    acc21: &cmma::Matrix<f32>,
    acc22: &cmma::Matrix<f32>,
    acc23: &cmma::Matrix<f32>,
    acc30: &cmma::Matrix<f32>,
    acc31: &cmma::Matrix<f32>,
    acc32: &cmma::Matrix<f32>,
    acc33: &cmma::Matrix<f32>,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] bk_steps: usize,
    #[comptime] ld_sa: usize,
    #[comptime] ld_sb: usize,
) {
    let ld_sa4 = comptime!(ld_sa / 4usize);
    let ld_sb4 = comptime!(ld_sb / 4usize);
    let layout_a = comptime!(if trans_a {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });
    let layout_b = comptime!(if trans_b {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });

    let wm1 = wm0 + 8usize;
    let wm2 = wm0 + 16usize;
    let wm3 = wm0 + 24usize;
    let wn1 = wn0 + 8usize;
    let wn2 = wn0 + 16usize;
    let wn3 = wn0 + 24usize;

    let wm0_4 = wm0 >> 2usize;
    let wm1_4 = wm1 >> 2usize;
    let wm2_4 = wm2 >> 2usize;
    let wm3_4 = wm3 >> 2usize;
    let wn0_4 = wn0 >> 2usize;
    let wn1_4 = wn1 >> 2usize;
    let wn2_4 = wn2 >> 2usize;
    let wn3_4 = wn3 >> 2usize;

    #[unroll]
    for ks in 0..bk_steps {
        let k_off = ks * 8usize;
        let k_off4 = ks * 2usize;
        let a0_off4 = a_stage_base4
            + if comptime!(trans_a) {
                wm0 * ld_sa4 + k_off4
            } else {
                wm0_4 + k_off * ld_sa4
            };
        let a1_off4 = a_stage_base4
            + if comptime!(trans_a) {
                wm1 * ld_sa4 + k_off4
            } else {
                wm1_4 + k_off * ld_sa4
            };
        let a2_off4 = a_stage_base4
            + if comptime!(trans_a) {
                wm2 * ld_sa4 + k_off4
            } else {
                wm2_4 + k_off * ld_sa4
            };
        let a3_off4 = a_stage_base4
            + if comptime!(trans_a) {
                wm3 * ld_sa4 + k_off4
            } else {
                wm3_4 + k_off * ld_sa4
            };

        let b0_off4 = b_stage_base4
            + if comptime!(trans_b) {
                k_off * ld_sb4 + wn0_4
            } else {
                k_off4 + wn0 * ld_sb4
            };
        let b1_off4 = b_stage_base4
            + if comptime!(trans_b) {
                k_off * ld_sb4 + wn1_4
            } else {
                k_off4 + wn1 * ld_sb4
            };
        let b2_off4 = b_stage_base4
            + if comptime!(trans_b) {
                k_off * ld_sb4 + wn2_4
            } else {
                k_off4 + wn2 * ld_sb4
            };
        let b3_off4 = b_stage_base4
            + if comptime!(trans_b) {
                k_off * ld_sb4 + wn3_4
            } else {
                k_off4 + wn3 * ld_sb4
            };

        let fa0 = load_cmma_from_vec_slice::<Mma, Const<4>>(
            cmma::MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            layout_a,
            &s_a.slice(a0_off4, a_stage_end4),
            ld_sa as u32,
        );
        let fa1 = load_cmma_from_vec_slice::<Mma, Const<4>>(
            cmma::MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            layout_a,
            &s_a.slice(a1_off4, a_stage_end4),
            ld_sa as u32,
        );
        let fa2 = load_cmma_from_vec_slice::<Mma, Const<4>>(
            cmma::MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            layout_a,
            &s_a.slice(a2_off4, a_stage_end4),
            ld_sa as u32,
        );
        let fa3 = load_cmma_from_vec_slice::<Mma, Const<4>>(
            cmma::MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            layout_a,
            &s_a.slice(a3_off4, a_stage_end4),
            ld_sa as u32,
        );

        let fb0 = load_cmma_from_vec_slice::<Mma, Const<4>>(
            cmma::MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            layout_b,
            &s_b.slice(b0_off4, b_stage_end4),
            ld_sb as u32,
        );
        let fb1 = load_cmma_from_vec_slice::<Mma, Const<4>>(
            cmma::MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            layout_b,
            &s_b.slice(b1_off4, b_stage_end4),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb0, acc00, acc00);
        cmma::execute(&fa1, &fb0, acc10, acc10);
        cmma::execute(&fa2, &fb0, acc20, acc20);
        cmma::execute(&fa3, &fb0, acc30, acc30);

        let fb2 = load_cmma_from_vec_slice::<Mma, Const<4>>(
            cmma::MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            layout_b,
            &s_b.slice(b2_off4, b_stage_end4),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb1, acc01, acc01);
        cmma::execute(&fa1, &fb1, acc11, acc11);
        cmma::execute(&fa2, &fb1, acc21, acc21);
        cmma::execute(&fa3, &fb1, acc31, acc31);

        let fb3 = load_cmma_from_vec_slice::<Mma, Const<4>>(
            cmma::MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            layout_b,
            &s_b.slice(b3_off4, b_stage_end4),
            ld_sb as u32,
        );
        cmma::execute(&fa0, &fb2, acc02, acc02);
        cmma::execute(&fa1, &fb2, acc12, acc12);
        cmma::execute(&fa2, &fb2, acc22, acc22);
        cmma::execute(&fa3, &fb2, acc32, acc32);

        cmma::execute(&fa0, &fb3, acc03, acc03);
        cmma::execute(&fa1, &fb3, acc13, acc13);
        cmma::execute(&fa2, &fb3, acc23, acc23);
        cmma::execute(&fa3, &fb3, acc33, acc33);
    }
}

/// Epilogue storing a pair of `8×8` `cmma::Matrix<f32>` tiles via `RowMajor` `cmma::store`
/// (matching Apple Metal `simdgroup_store`, which always emits row-major stores) and writing
/// coalesced column-major `Vector<Out, Const<4>>` chunks across all 32 lanes.
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_cmma8_pair_epilogue_vec4<Out: Float + CubeElement>(
    s_c: &mut Shared<[f32]>,
    w_base: usize,
    acc_a: &cmma::Matrix<f32>,
    acc_b: &cmma::Matrix<f32>,
    c: &mut [Vector<Out, Const<4>>],
    c_off4: usize,
    ldc4: usize,
    tile_row4: usize,
    tile_col_a: usize,
    tile_col_b: usize,
    m4: usize,
    n: usize,
    alpha_v4: Vector<f32, Const<4>>,
    beta_v4: Vector<f32, Const<4>>,
    lane: usize,
    full_tile: bool,
    #[comptime] alpha_is_one: bool,
    #[comptime] beta_is_zero: bool,
) {
    cmma::store(
        &mut s_c.slice_mut(w_base, w_base + 64usize),
        acc_a,
        8u32,
        cmma::MatrixLayout::RowMajor,
    );
    cmma::store(
        &mut s_c.slice_mut(w_base + 64usize, w_base + 128usize),
        acc_b,
        8u32,
        cmma::MatrixLayout::RowMajor,
    );
    let which = lane >> 4usize; // 0 -> acc_a, 1 -> acc_b
    let e = lane & 15usize;
    let r_half = e & 1usize; // 0 -> rows 0..4, 1 -> rows 4..8
    let lc = e >> 1usize; // 0..8
    let tile_off = w_base + which * 64usize;
    let r0 = r_half * 4usize;

    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, s_c[tile_off + r0 * 8usize + lc]);
    v.insert(1usize, s_c[tile_off + (r0 + 1usize) * 8usize + lc]);
    v.insert(2usize, s_c[tile_off + (r0 + 2usize) * 8usize + lc]);
    v.insert(3usize, s_c[tile_off + (r0 + 3usize) * 8usize + lc]);

    let gr4 = tile_row4 + r_half;
    let gc = if which == 0usize {
        tile_col_a + lc
    } else {
        tile_col_b + lc
    };

    if full_tile || (gr4 < m4 && gc < n) {
        let gidx4 = c_off4 + gr4 + gc * ldc4;
        let scaled = if comptime!(alpha_is_one) {
            v
        } else {
            v * alpha_v4
        };
        let res = if comptime!(beta_is_zero) {
            scaled
        } else {
            scaled + Vector::<f32, Const<4>>::cast_from(c[gidx4]) * beta_v4
        };
        c[gidx4] = Vector::<Out, Const<4>>::cast_from(res);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_cmma8_tile_epilogue<Out: Float + CubeElement>(
    s_c: &mut Shared<[f32]>,
    w_base: usize,
    acc: &cmma::Matrix<f32>,
    c: &mut [Out],
    c_off: usize,
    ldc: usize,
    tile_row: usize,
    tile_col: usize,
    m: usize,
    n: usize,
    alpha: f32,
    beta: f32,
    lane: usize,
    plane_dim: usize,
    #[comptime] beta_is_zero: bool,
    #[comptime] tri_mode: u32,
) {
    cmma::store(
        &mut s_c.slice_mut(w_base, w_base + 64usize),
        acc,
        8u32,
        cmma::MatrixLayout::RowMajor,
    );
    let mut e = lane;
    while e < 64usize {
        // Iterate column-major in `C` (`lr` varies fastest) while reading RowMajor `s_c[lr*8+lc]`.
        let lr = e & 7usize;
        let lc = e >> 3usize;
        let gr = tile_row + lr;
        let gc = tile_col + lc;
        let mut write_ok = gr < m && gc < n;
        if comptime!(tri_mode == 1u32) {
            write_ok = write_ok && gr >= gc;
        } else if comptime!(tri_mode == 2u32) {
            write_ok = write_ok && gr <= gc;
        }
        if write_ok {
            let gidx = c_off + gr + gc * ldc;
            let v = s_c[w_base + lr * 8usize + lc];
            let res = if comptime!(beta_is_zero) {
                alpha * v
            } else {
                alpha * v + beta * f32::cast_from(c[gidx])
            };
            c[gidx] = Out::cast_from(res);
        }
        e += plane_dim;
    }
}

/// Double-buffered, CTA-swizzled, `vec4`-vectorized `64×64` hardware `8×8×8` cooperative matrix
/// GEMM kernel (`4` simdgroups = `128` threads, `4×4 = 16` `8×8` `f32` accumulators per
/// simdgroup, `<= 22.5 KB` threadgroup memory — tailored for Apple Metal `simdgroup_matrix`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_cmma8_64_fast_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    a: &[Vector<InA, Const<4>>],
    b: &[Vector<InB, Const<4>>],
    c: &mut [Vector<Out, Const<4>>],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off4_u32: u32,
    lda4_u32: u32,
    b_off4_u32: u32,
    ldb4_u32: u32,
    c_off4_u32: u32,
    ldc4_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] alpha_is_one: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] bk_steps: usize,
    #[comptime] pad: usize,
) {
    let bm = comptime!(64usize);
    let bn = comptime!(64usize);
    let bk = comptime!(8usize * bk_steps); // 32 for f16, 16 for f32
    let n_loads = comptime!(bk / 8usize); // 4 for f16, 2 for f32

    let (block_m, block_n) = decode_swizzled_block_tc(0u32);

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;

    let warp_m = warp >> 1usize; // 0..2
    let warp_n = warp & 1usize; // 0..2

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let m4 = m >> 2usize;
    let n4 = n >> 2usize;
    let k4 = k >> 2usize;
    let a_off4 = a_off4_u32 as usize;
    let lda4 = lda4_u32 as usize;
    let b_off4 = b_off4_u32 as usize;
    let ldb4 = ldb4_u32 as usize;
    let c_off4 = c_off4_u32 as usize;
    let ldc4 = ldc4_u32 as usize;

    let row_base = block_m * bm;
    let col_base = block_n * bn;
    let row_base4 = row_base >> 2usize;
    let col_base4 = col_base >> 2usize;

    let ld_sa = comptime!(if trans_a { bk + pad } else { bm + pad });
    let ld_sa4 = comptime!(ld_sa / 4usize);
    let s_a_stage4 = comptime!(if trans_a { bm * ld_sa4 } else { ld_sa4 * bk });
    let ld_sb = comptime!(if trans_b { bn + pad } else { bk + pad });
    let ld_sb4 = comptime!(ld_sb / 4usize);
    let s_b_stage4 = comptime!(if trans_b { bk * ld_sb4 } else { ld_sb4 * bn });

    let mut s_a =
        Shared::<[Vector<Mma, Const<4>>]>::new_aligned_slice(2usize * s_a_stage4, 16usize);
    let mut s_b =
        Shared::<[Vector<Mma, Const<4>>]>::new_aligned_slice(2usize * s_b_stage4, 16usize);
    // 2 × 8×8 staging tiles per simdgroup (4 × 128 f32 = 2 KB).
    let mut s_c = Shared::<[f32]>::new_aligned_slice(4usize * 128usize, 16usize);

    let zero_a4 = Vector::<InA, Const<4>>::new(InA::new(0.0_f32));
    let zero_b4 = Vector::<InB, Const<4>>::new(InB::new(0.0_f32));

    let acc00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc02 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc03 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc12 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc13 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc20 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc21 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc22 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc23 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc30 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc31 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc32 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc33 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let wm0 = warp_m * 32usize;
    let wn0 = warp_n * 32usize;

    let v4_nt = tid & 15usize;
    let dk0_nt = tid >> 4usize;

    let bk4 = comptime!(bk / 4usize);
    let dk4_t = tid & comptime!(bk4 - 1usize);
    let rc0_t = tid >> comptime!(bk4.trailing_zeros() as usize);
    let rc_stride_t = comptime!(128usize / bk4);

    let a_gr4 = row_base4 + v4_nt;
    let a_row_ok_nt = a_gr4 < m4;
    let b_gc4 = col_base4 + v4_nt;
    let b_col_ok_tb = b_gc4 < n4;

    if k > 0 {
        // Prologue: load tile k0 = 0 into stage 0.
        if comptime!(!trans_a) {
            #[unroll]
            for s in 0..n_loads {
                let dk = dk0_nt + s * 8usize;
                let v = if a_row_ok_nt && dk < k {
                    a[a_off4 + a_gr4 + dk * lda4]
                } else {
                    zero_a4
                };
                s_a[v4_nt + dk * ld_sa4] = Vector::<Mma, Const<4>>::cast_from(v);
            }
        } else {
            #[unroll]
            for s in 0..n_loads {
                let r = rc0_t + s * rc_stride_t;
                let gr = row_base + r;
                let v = if gr < m && dk4_t < k4 {
                    a[a_off4 + dk4_t + gr * lda4]
                } else {
                    zero_a4
                };
                s_a[r * ld_sa4 + dk4_t] = Vector::<Mma, Const<4>>::cast_from(v);
            }
        }

        if comptime!(!trans_b) {
            #[unroll]
            for s in 0..n_loads {
                let col = rc0_t + s * rc_stride_t;
                let gc = col_base + col;
                let v = if dk4_t < k4 && gc < n {
                    b[b_off4 + dk4_t + gc * ldb4]
                } else {
                    zero_b4
                };
                s_b[dk4_t + col * ld_sb4] = Vector::<Mma, Const<4>>::cast_from(v);
            }
        } else {
            #[unroll]
            for s in 0..n_loads {
                let dk = dk0_nt + s * 8usize;
                let v = if b_col_ok_tb && dk < k {
                    b[b_off4 + b_gc4 + dk * ldb4]
                } else {
                    zero_b4
                };
                s_b[dk * ld_sb4 + v4_nt] = Vector::<Mma, Const<4>>::cast_from(v);
            }
        }

        sync_cube();

        let mut stage = 0usize;
        let mut k0 = 0usize;
        while k0 + bk < k {
            let k_next = k0 + bk;
            let k_next4 = k_next >> 2usize;
            let full_next = k_next + bk <= k;

            let mut pa0 = zero_a4;
            let mut pa1 = zero_a4;
            let mut pa2 = zero_a4;
            let mut pa3 = zero_a4;
            let mut pb0 = zero_b4;
            let mut pb1 = zero_b4;
            let mut pb2 = zero_b4;
            let mut pb3 = zero_b4;

            if comptime!(!trans_a) {
                if a_row_ok_nt {
                    let base_a = a_off4 + a_gr4;
                    if full_next {
                        pa0 = a[base_a + (k_next + dk0_nt) * lda4];
                        if comptime!(n_loads >= 2usize) {
                            pa1 = a[base_a + (k_next + dk0_nt + 8usize) * lda4];
                        }
                        if comptime!(n_loads >= 4usize) {
                            pa2 = a[base_a + (k_next + dk0_nt + 16usize) * lda4];
                            pa3 = a[base_a + (k_next + dk0_nt + 24usize) * lda4];
                        }
                    } else {
                        let gk0 = k_next + dk0_nt;
                        if gk0 < k {
                            pa0 = a[base_a + gk0 * lda4];
                        }
                        if comptime!(n_loads >= 2usize) {
                            let gk1 = gk0 + 8usize;
                            if gk1 < k {
                                pa1 = a[base_a + gk1 * lda4];
                            }
                        }
                        if comptime!(n_loads >= 4usize) {
                            let gk2 = gk0 + 16usize;
                            if gk2 < k {
                                pa2 = a[base_a + gk2 * lda4];
                            }
                            let gk3 = gk0 + 24usize;
                            if gk3 < k {
                                pa3 = a[base_a + gk3 * lda4];
                            }
                        }
                    }
                }
            } else {
                let gk4 = k_next4 + dk4_t;
                if full_next || gk4 < k4 {
                    let base_a = a_off4 + gk4;
                    let gr0 = row_base + rc0_t;
                    if gr0 < m {
                        pa0 = a[base_a + gr0 * lda4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gr1 = gr0 + rc_stride_t;
                        if gr1 < m {
                            pa1 = a[base_a + gr1 * lda4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gr2 = gr0 + 2usize * rc_stride_t;
                        if gr2 < m {
                            pa2 = a[base_a + gr2 * lda4];
                        }
                        let gr3 = gr0 + 3usize * rc_stride_t;
                        if gr3 < m {
                            pa3 = a[base_a + gr3 * lda4];
                        }
                    }
                }
            }

            if comptime!(!trans_b) {
                let gk4 = k_next4 + dk4_t;
                if full_next || gk4 < k4 {
                    let base_b = b_off4 + gk4;
                    let gc0 = col_base + rc0_t;
                    if gc0 < n {
                        pb0 = b[base_b + gc0 * ldb4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gc1 = gc0 + rc_stride_t;
                        if gc1 < n {
                            pb1 = b[base_b + gc1 * ldb4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gc2 = gc0 + 2usize * rc_stride_t;
                        if gc2 < n {
                            pb2 = b[base_b + gc2 * ldb4];
                        }
                        let gc3 = gc0 + 3usize * rc_stride_t;
                        if gc3 < n {
                            pb3 = b[base_b + gc3 * ldb4];
                        }
                    }
                }
            } else if b_col_ok_tb {
                let base_b = b_off4 + b_gc4;
                if full_next {
                    pb0 = b[base_b + (k_next + dk0_nt) * ldb4];
                    if comptime!(n_loads >= 2usize) {
                        pb1 = b[base_b + (k_next + dk0_nt + 8usize) * ldb4];
                    }
                    if comptime!(n_loads >= 4usize) {
                        pb2 = b[base_b + (k_next + dk0_nt + 16usize) * ldb4];
                        pb3 = b[base_b + (k_next + dk0_nt + 24usize) * ldb4];
                    }
                } else {
                    let gk0 = k_next + dk0_nt;
                    if gk0 < k {
                        pb0 = b[base_b + gk0 * ldb4];
                    }
                    if comptime!(n_loads >= 2usize) {
                        let gk1 = gk0 + 8usize;
                        if gk1 < k {
                            pb1 = b[base_b + gk1 * ldb4];
                        }
                    }
                    if comptime!(n_loads >= 4usize) {
                        let gk2 = gk0 + 16usize;
                        if gk2 < k {
                            pb2 = b[base_b + gk2 * ldb4];
                        }
                        let gk3 = gk0 + 24usize;
                        if gk3 < k {
                            pb3 = b[base_b + gk3 * ldb4];
                        }
                    }
                }
            }

            let a_stage_base4 = stage * s_a_stage4;
            let b_stage_base4 = stage * s_b_stage4;
            mma_cmma8_64_stage_vec4::<Mma>(
                &s_a,
                &s_b,
                a_stage_base4,
                b_stage_base4,
                a_stage_base4 + s_a_stage4,
                b_stage_base4 + s_b_stage4,
                wm0,
                wn0,
                &acc00,
                &acc01,
                &acc02,
                &acc03,
                &acc10,
                &acc11,
                &acc12,
                &acc13,
                &acc20,
                &acc21,
                &acc22,
                &acc23,
                &acc30,
                &acc31,
                &acc32,
                &acc33,
                trans_a,
                trans_b,
                bk_steps,
                ld_sa,
                ld_sb,
            );

            let next_stage = 1usize - stage;
            let a_next_base4 = next_stage * s_a_stage4;
            let b_next_base4 = next_stage * s_b_stage4;

            if comptime!(!trans_a) {
                s_a[a_next_base4 + v4_nt + dk0_nt * ld_sa4] =
                    Vector::<Mma, Const<4>>::cast_from(pa0);
                if comptime!(n_loads >= 2usize) {
                    s_a[a_next_base4 + v4_nt + (dk0_nt + 8usize) * ld_sa4] =
                        Vector::<Mma, Const<4>>::cast_from(pa1);
                }
                if comptime!(n_loads >= 4usize) {
                    s_a[a_next_base4 + v4_nt + (dk0_nt + 16usize) * ld_sa4] =
                        Vector::<Mma, Const<4>>::cast_from(pa2);
                    s_a[a_next_base4 + v4_nt + (dk0_nt + 24usize) * ld_sa4] =
                        Vector::<Mma, Const<4>>::cast_from(pa3);
                }
            } else {
                s_a[a_next_base4 + rc0_t * ld_sa4 + dk4_t] =
                    Vector::<Mma, Const<4>>::cast_from(pa0);
                if comptime!(n_loads >= 2usize) {
                    s_a[a_next_base4 + (rc0_t + rc_stride_t) * ld_sa4 + dk4_t] =
                        Vector::<Mma, Const<4>>::cast_from(pa1);
                }
                if comptime!(n_loads >= 4usize) {
                    s_a[a_next_base4 + (rc0_t + 2usize * rc_stride_t) * ld_sa4 + dk4_t] =
                        Vector::<Mma, Const<4>>::cast_from(pa2);
                    s_a[a_next_base4 + (rc0_t + 3usize * rc_stride_t) * ld_sa4 + dk4_t] =
                        Vector::<Mma, Const<4>>::cast_from(pa3);
                }
            }

            if comptime!(!trans_b) {
                s_b[b_next_base4 + dk4_t + rc0_t * ld_sb4] =
                    Vector::<Mma, Const<4>>::cast_from(pb0);
                if comptime!(n_loads >= 2usize) {
                    s_b[b_next_base4 + dk4_t + (rc0_t + rc_stride_t) * ld_sb4] =
                        Vector::<Mma, Const<4>>::cast_from(pb1);
                }
                if comptime!(n_loads >= 4usize) {
                    s_b[b_next_base4 + dk4_t + (rc0_t + 2usize * rc_stride_t) * ld_sb4] =
                        Vector::<Mma, Const<4>>::cast_from(pb2);
                    s_b[b_next_base4 + dk4_t + (rc0_t + 3usize * rc_stride_t) * ld_sb4] =
                        Vector::<Mma, Const<4>>::cast_from(pb3);
                }
            } else {
                s_b[b_next_base4 + dk0_nt * ld_sb4 + v4_nt] =
                    Vector::<Mma, Const<4>>::cast_from(pb0);
                if comptime!(n_loads >= 2usize) {
                    s_b[b_next_base4 + (dk0_nt + 8usize) * ld_sb4 + v4_nt] =
                        Vector::<Mma, Const<4>>::cast_from(pb1);
                }
                if comptime!(n_loads >= 4usize) {
                    s_b[b_next_base4 + (dk0_nt + 16usize) * ld_sb4 + v4_nt] =
                        Vector::<Mma, Const<4>>::cast_from(pb2);
                    s_b[b_next_base4 + (dk0_nt + 24usize) * ld_sb4 + v4_nt] =
                        Vector::<Mma, Const<4>>::cast_from(pb3);
                }
            }

            sync_cube();
            stage = next_stage;
            k0 = k_next;
        }

        let a_stage_base4 = stage * s_a_stage4;
        let b_stage_base4 = stage * s_b_stage4;
        mma_cmma8_64_stage_vec4::<Mma>(
            &s_a,
            &s_b,
            a_stage_base4,
            b_stage_base4,
            a_stage_base4 + s_a_stage4,
            b_stage_base4 + s_b_stage4,
            wm0,
            wn0,
            &acc00,
            &acc01,
            &acc02,
            &acc03,
            &acc10,
            &acc11,
            &acc12,
            &acc13,
            &acc20,
            &acc21,
            &acc22,
            &acc23,
            &acc30,
            &acc31,
            &acc32,
            &acc33,
            trans_a,
            trans_b,
            bk_steps,
            ld_sa,
            ld_sb,
        );
    }

    let full_tile = row_base + bm <= m && col_base + bn <= n;
    let alpha_v4 = Vector::<f32, Const<4>>::new(alpha);
    let beta_v4 = Vector::<f32, Const<4>>::new(beta);
    let w_base = warp * 128usize;

    let r0_4 = row_base4 + (wm0 >> 2usize);
    let r1_4 = r0_4 + 2usize;
    let r2_4 = r0_4 + 4usize;
    let r3_4 = r0_4 + 6usize;
    let c0 = col_base + wn0;
    let c1 = c0 + 8usize;
    let c2 = c0 + 16usize;
    let c3 = c0 + 24usize;

    store_cmma8_pair_epilogue_vec4::<Out>(
        &mut s_c,
        w_base,
        &acc00,
        &acc01,
        c,
        c_off4,
        ldc4,
        r0_4,
        c0,
        c1,
        m4,
        n,
        alpha_v4,
        beta_v4,
        lane,
        full_tile,
        alpha_is_one,
        beta_is_zero,
    );
    store_cmma8_pair_epilogue_vec4::<Out>(
        &mut s_c,
        w_base,
        &acc02,
        &acc03,
        c,
        c_off4,
        ldc4,
        r0_4,
        c2,
        c3,
        m4,
        n,
        alpha_v4,
        beta_v4,
        lane,
        full_tile,
        alpha_is_one,
        beta_is_zero,
    );
    store_cmma8_pair_epilogue_vec4::<Out>(
        &mut s_c,
        w_base,
        &acc10,
        &acc11,
        c,
        c_off4,
        ldc4,
        r1_4,
        c0,
        c1,
        m4,
        n,
        alpha_v4,
        beta_v4,
        lane,
        full_tile,
        alpha_is_one,
        beta_is_zero,
    );
    store_cmma8_pair_epilogue_vec4::<Out>(
        &mut s_c,
        w_base,
        &acc12,
        &acc13,
        c,
        c_off4,
        ldc4,
        r1_4,
        c2,
        c3,
        m4,
        n,
        alpha_v4,
        beta_v4,
        lane,
        full_tile,
        alpha_is_one,
        beta_is_zero,
    );
    store_cmma8_pair_epilogue_vec4::<Out>(
        &mut s_c,
        w_base,
        &acc20,
        &acc21,
        c,
        c_off4,
        ldc4,
        r2_4,
        c0,
        c1,
        m4,
        n,
        alpha_v4,
        beta_v4,
        lane,
        full_tile,
        alpha_is_one,
        beta_is_zero,
    );
    store_cmma8_pair_epilogue_vec4::<Out>(
        &mut s_c,
        w_base,
        &acc22,
        &acc23,
        c,
        c_off4,
        ldc4,
        r2_4,
        c2,
        c3,
        m4,
        n,
        alpha_v4,
        beta_v4,
        lane,
        full_tile,
        alpha_is_one,
        beta_is_zero,
    );
    store_cmma8_pair_epilogue_vec4::<Out>(
        &mut s_c,
        w_base,
        &acc30,
        &acc31,
        c,
        c_off4,
        ldc4,
        r3_4,
        c0,
        c1,
        m4,
        n,
        alpha_v4,
        beta_v4,
        lane,
        full_tile,
        alpha_is_one,
        beta_is_zero,
    );
    store_cmma8_pair_epilogue_vec4::<Out>(
        &mut s_c,
        w_base,
        &acc32,
        &acc33,
        c,
        c_off4,
        ldc4,
        r3_4,
        c2,
        c3,
        m4,
        n,
        alpha_v4,
        beta_v4,
        lane,
        full_tile,
        alpha_is_one,
        beta_is_zero,
    );
}

/// General unaligned & SYRK `64×64` hardware `8×8×8` cooperative matrix GEMM/SYRK kernel
/// (`4` simdgroups = `128` threads, `<= 12 KB` threadgroup memory) supporting arbitrary dimensions,
/// leading dimensions, and lower/upper SYRK triangular modes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gemm_cmma8_64_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    a: &[InA],
    b: &[InB],
    c: &mut [Out],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    a_off_u32: u32,
    lda_u32: u32,
    b_off_u32: u32,
    ldb_u32: u32,
    c_off_u32: u32,
    ldc_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] pad: usize,
    #[comptime] tri_mode: u32,
) {
    let bm = comptime!(64usize);
    let bn = comptime!(64usize);
    let bk_steps = comptime!(2usize);
    let bk = comptime!(16usize);

    let (block_m, block_n) = decode_swizzled_block_tc(tri_mode);

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let plane_dim = CUBE_DIM_X as usize;
    let num_threads = (CUBE_DIM_X * CUBE_DIM_Y) as usize;
    let tid = warp * plane_dim + lane;

    let warp_m = warp >> 1usize; // 0..2
    let warp_n = warp & 1usize; // 0..2

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let k = k_u32 as usize;
    let a_off = a_off_u32 as usize;
    let lda = lda_u32 as usize;
    let b_off = b_off_u32 as usize;
    let ldb = ldb_u32 as usize;
    let c_off = c_off_u32 as usize;
    let ldc = ldc_u32 as usize;

    let row_base = block_m * bm;
    let col_base = block_n * bn;

    let ld_sa = comptime!(if trans_a { bk + pad } else { bm + pad });
    let s_a_len = comptime!(if trans_a { bm * ld_sa } else { ld_sa * bk });
    let ld_sb = comptime!(if trans_b { bn + pad } else { bk + pad });
    let s_b_len = comptime!(if trans_b { bk * ld_sb } else { ld_sb * bn });

    let mut s_a = Shared::<[Mma]>::new_aligned_slice(s_a_len, 16usize);
    let mut s_b = Shared::<[Mma]>::new_aligned_slice(s_b_len, 16usize);
    let mut s_c = Shared::<[f32]>::new_aligned_slice(4usize * 64usize, 16usize);

    let zero_mma = Mma::new(0.0_f32);

    let acc00 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc01 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc02 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc03 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc10 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc11 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc12 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc13 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc20 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc21 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc22 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc23 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc30 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc31 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc32 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );
    let acc33 = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let layout_a = comptime!(if trans_a {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });
    let layout_b = comptime!(if trans_b {
        cmma::MatrixLayout::RowMajor
    } else {
        cmma::MatrixLayout::ColMajor
    });

    let wm0 = warp_m * 32usize;
    let wm1 = wm0 + 8usize;
    let wm2 = wm0 + 16usize;
    let wm3 = wm0 + 24usize;
    let wn0 = warp_n * 32usize;
    let wn1 = wn0 + 8usize;
    let wn2 = wn0 + 16usize;
    let wn3 = wn0 + 24usize;

    let mut k0 = 0usize;
    while k0 < k {
        if comptime!(!trans_a) {
            let mut idx = tid;
            let total_a = comptime!(bm * bk);
            while idx < total_a {
                let r = idx & 63usize;
                let dk = idx >> 6usize;
                let gr = row_base + r;
                let gk = k0 + dk;
                let v = if gr < m && gk < k {
                    Mma::cast_from(a[a_off + gr + gk * lda])
                } else {
                    zero_mma
                };
                s_a[r + dk * ld_sa] = v;
                idx += num_threads;
            }
        } else {
            let mut idx = tid;
            let total_a = comptime!(bm * bk);
            while idx < total_a {
                let dk = idx & 15usize;
                let r = idx >> 4usize;
                let gr = row_base + r;
                let gk = k0 + dk;
                let v = if gr < m && gk < k {
                    Mma::cast_from(a[a_off + gk + gr * lda])
                } else {
                    zero_mma
                };
                s_a[r * ld_sa + dk] = v;
                idx += num_threads;
            }
        }

        if comptime!(!trans_b) {
            let mut idx = tid;
            let total_b = comptime!(bk * bn);
            while idx < total_b {
                let dk = idx & 15usize;
                let col = idx >> 4usize;
                let gk = k0 + dk;
                let gc = col_base + col;
                let v = if gk < k && gc < n {
                    Mma::cast_from(b[b_off + gk + gc * ldb])
                } else {
                    zero_mma
                };
                s_b[dk + col * ld_sb] = v;
                idx += num_threads;
            }
        } else {
            let mut idx = tid;
            let total_b = comptime!(bk * bn);
            while idx < total_b {
                let col = idx & 63usize;
                let dk = idx >> 6usize;
                let gk = k0 + dk;
                let gc = col_base + col;
                let v = if gk < k && gc < n {
                    Mma::cast_from(b[b_off + gc + gk * ldb])
                } else {
                    zero_mma
                };
                s_b[dk * ld_sb + col] = v;
                idx += num_threads;
            }
        }

        sync_cube();

        #[unroll]
        for ks in 0..bk_steps {
            let k_off = ks * 8usize;
            let a0_off = if comptime!(trans_a) {
                wm0 * ld_sa + k_off
            } else {
                wm0 + k_off * ld_sa
            };
            let a1_off = if comptime!(trans_a) {
                wm1 * ld_sa + k_off
            } else {
                wm1 + k_off * ld_sa
            };
            let a2_off = if comptime!(trans_a) {
                wm2 * ld_sa + k_off
            } else {
                wm2 + k_off * ld_sa
            };
            let a3_off = if comptime!(trans_a) {
                wm3 * ld_sa + k_off
            } else {
                wm3 + k_off * ld_sa
            };
            let b0_off = if comptime!(trans_b) {
                k_off * ld_sb + wn0
            } else {
                k_off + wn0 * ld_sb
            };
            let b1_off = if comptime!(trans_b) {
                k_off * ld_sb + wn1
            } else {
                k_off + wn1 * ld_sb
            };
            let b2_off = if comptime!(trans_b) {
                k_off * ld_sb + wn2
            } else {
                k_off + wn2 * ld_sb
            };
            let b3_off = if comptime!(trans_b) {
                k_off * ld_sb + wn3
            } else {
                k_off + wn3 * ld_sb
            };

            let fa0 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                layout_a,
                &s_a.slice(a0_off, s_a_len),
                ld_sa as u32,
            );
            let fa1 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                layout_a,
                &s_a.slice(a1_off, s_a_len),
                ld_sa as u32,
            );
            let fa2 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                layout_a,
                &s_a.slice(a2_off, s_a_len),
                ld_sa as u32,
            );
            let fa3 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                layout_a,
                &s_a.slice(a3_off, s_a_len),
                ld_sa as u32,
            );
            let fb0 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                layout_b,
                &s_b.slice(b0_off, s_b_len),
                ld_sb as u32,
            );
            let fb1 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                layout_b,
                &s_b.slice(b1_off, s_b_len),
                ld_sb as u32,
            );
            let fb2 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                layout_b,
                &s_b.slice(b2_off, s_b_len),
                ld_sb as u32,
            );
            let fb3 = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                layout_b,
                &s_b.slice(b3_off, s_b_len),
                ld_sb as u32,
            );

            cmma::execute(&fa0, &fb0, &acc00, &acc00);
            cmma::execute(&fa1, &fb0, &acc10, &acc10);
            cmma::execute(&fa2, &fb0, &acc20, &acc20);
            cmma::execute(&fa3, &fb0, &acc30, &acc30);

            cmma::execute(&fa0, &fb1, &acc01, &acc01);
            cmma::execute(&fa1, &fb1, &acc11, &acc11);
            cmma::execute(&fa2, &fb1, &acc21, &acc21);
            cmma::execute(&fa3, &fb1, &acc31, &acc31);

            cmma::execute(&fa0, &fb2, &acc02, &acc02);
            cmma::execute(&fa1, &fb2, &acc12, &acc12);
            cmma::execute(&fa2, &fb2, &acc22, &acc22);
            cmma::execute(&fa3, &fb2, &acc32, &acc32);

            cmma::execute(&fa0, &fb3, &acc03, &acc03);
            cmma::execute(&fa1, &fb3, &acc13, &acc13);
            cmma::execute(&fa2, &fb3, &acc23, &acc23);
            cmma::execute(&fa3, &fb3, &acc33, &acc33);
        }

        sync_cube();
        k0 += bk;
    }

    let w_base = warp * 64usize;
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc00,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc01,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc02,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn2,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc03,
        c,
        c_off,
        ldc,
        row_base + wm0,
        col_base + wn3,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc10,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc11,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc12,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn2,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc13,
        c,
        c_off,
        ldc,
        row_base + wm1,
        col_base + wn3,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc20,
        c,
        c_off,
        ldc,
        row_base + wm2,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc21,
        c,
        c_off,
        ldc,
        row_base + wm2,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc22,
        c,
        c_off,
        ldc,
        row_base + wm2,
        col_base + wn2,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc23,
        c,
        c_off,
        ldc,
        row_base + wm2,
        col_base + wn3,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc30,
        c,
        c_off,
        ldc,
        row_base + wm3,
        col_base + wn0,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc31,
        c,
        c_off,
        ldc,
        row_base + wm3,
        col_base + wn1,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc32,
        c,
        c_off,
        ldc,
        row_base + wm3,
        col_base + wn2,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
    store_cmma8_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        &acc33,
        c,
        c_off,
        ldc,
        row_base + wm3,
        col_base + wn3,
        m,
        n,
        alpha,
        beta,
        lane,
        plane_dim,
        beta_is_zero,
        tri_mode,
    );
}

/// Launch hardware `8×8×8` cooperative matrix GEMM (`tri_mode == 0`) or SYRK (`1` lower, `2`
/// upper) on Apple Metal (`metal_native` and `wgpu-msl`).
#[allow(clippy::too_many_arguments)]
fn launch_cmma8_gemm<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    client: &Client,
    plane_dim: u32,
    trans_a: Transpose,
    trans_b: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
    beta: f32,
    c: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
    bk_steps: usize,
    pad: usize,
    tri_mode: u32,
) {
    let ta = matches!(trans_a, Transpose::Trans);
    let tb = matches!(trans_b, Transpose::Trans);
    let alpha_is_one = alpha == 1.0f32;
    let beta_is_zero = beta == 0.0f32;
    let max_smem = client.properties().hardware.max_shared_memory_size;

    let a_vec4 = a_offset.is_multiple_of(4)
        && lda.is_multiple_of(4)
        && if ta {
            k.is_multiple_of(4)
        } else {
            m.is_multiple_of(4)
        };
    let b_vec4 = b_offset.is_multiple_of(4)
        && ldb.is_multiple_of(4)
        && if tb {
            n.is_multiple_of(4)
        } else {
            k.is_multiple_of(4)
        };
    let c_vec4 =
        tri_mode == 0 && c_offset.is_multiple_of(4) && ldc.is_multiple_of(4) && m.is_multiple_of(4);

    let cube_count = if tri_mode == 0 {
        CubeCount::Static(m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1)
    } else {
        let t = n.div_ceil(64);
        CubeCount::Static((t * (t + 1) / 2) as u32, 1, 1)
    };

    if plane_dim == 32 && a_vec4 && b_vec4 && c_vec4 && max_smem >= 14_336 {
        unsafe {
            gemm_cmma8_64_fast_kernel::launch_unchecked::<InA, InB, Mma, Out>(
                client,
                cube_count,
                CubeDim::new_2d(32, 4),
                a.as_vec4_arg(),
                b.as_vec4_arg(),
                c.as_vec4_arg(),
                alpha,
                beta,
                m as u32,
                n as u32,
                k as u32,
                (a_offset / 4) as u32,
                (lda / 4) as u32,
                (b_offset / 4) as u32,
                (ldb / 4) as u32,
                (c_offset / 4) as u32,
                (ldc / 4) as u32,
                ta,
                tb,
                alpha_is_one,
                beta_is_zero,
                bk_steps,
                pad,
            );
        }
    } else {
        unsafe {
            gemm_cmma8_64_kernel::launch_unchecked::<InA, InB, Mma, Out>(
                client,
                cube_count,
                CubeDim::new_2d(plane_dim, 4),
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
                ta,
                tb,
                beta_is_zero,
                pad,
                tri_mode,
            );
        }
    }
}

/// Internal submatrix GEMM accelerated via hardware Tensor Cores (`f16` / `bf16` / `tf32`) when
/// supported, with seamless quantized `f32` fallback on backends without CMMA.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_submatrix_lowp(
    client: &Client,
    precision: LowPrecision,
    trans_a: Transpose,
    trans_b: Transpose,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    b: RawBuf<'_>,
    b_offset: usize,
    ldb: usize,
    beta: f32,
    c: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0f32 {
        scale_submatrix(client, c, c_offset, m, n, ldc, beta);
        return;
    }

    if let Some(plane_dim) = cmma_plane_dim(client) {
        if supports_tensor_core(client, precision) {
            match precision {
                LowPrecision::F16 => launch_wmma_gemm::<f32, f32, f16, f32>(
                    client, plane_dim, trans_a, trans_b, m, n, k, alpha, a, a_offset, lda, b,
                    b_offset, ldb, beta, c, c_offset, ldc, 16, 8, 0,
                ),
                LowPrecision::Bf16 => launch_wmma_gemm::<f32, f32, bf16, f32>(
                    client, plane_dim, trans_a, trans_b, m, n, k, alpha, a, a_offset, lda, b,
                    b_offset, ldb, beta, c, c_offset, ldc, 16, 8, 0,
                ),
                LowPrecision::Tf32 => launch_wmma_gemm::<f32, f32, tf32, f32>(
                    client, plane_dim, trans_a, trans_b, m, n, k, alpha, a, a_offset, lda, b,
                    b_offset, ldb, beta, c, c_offset, ldc, 8, 4, 0,
                ),
            }
            return;
        }
        if matches!(precision, LowPrecision::F16)
            && supports_cmma_8x8(client, FloatKind::F16, FloatKind::F32)
        {
            launch_cmma8_gemm::<f32, f32, f16, f32>(
                client, plane_dim, trans_a, trans_b, m, n, k, alpha, a, a_offset, lda, b, b_offset,
                ldb, beta, c, c_offset, ldc, 2, 8, 0,
            );
            return;
        }
    }

    // Portable fallback (e.g. WebGPU WGSL or Vulkan SPIR-V without TF32/BF16 CMMA):
    // quantize the active submatrices to exact `precision` bits in f32 and call BLAS-3 GEMM.
    let (ar, ac) = match trans_a {
        Transpose::NoTrans => (m, k),
        Transpose::Trans => (k, m),
    };
    let (br, bc) = match trans_b {
        Transpose::NoTrans => (k, n),
        Transpose::Trans => (n, k),
    };
    let aq = DenseMatrix::<f32>::uninit(client, ar, ac);
    let bq = DenseMatrix::<f32>::uninit(client, br, bc);
    let (cca, cda) = launch_config_1d(ar * ac);
    unsafe {
        quantize_f32_submatrix_kernel::launch_unchecked(
            client,
            cca,
            cda,
            a.as_arg(),
            aq.as_array_arg(),
            a_offset as u32,
            lda as u32,
            ar as u32,
            ac as u32,
            precision.mode_id(),
        );
    }
    let (ccb, cdb) = launch_config_1d(br * bc);
    unsafe {
        quantize_f32_submatrix_kernel::launch_unchecked(
            client,
            ccb,
            cdb,
            b.as_arg(),
            bq.as_array_arg(),
            b_offset as u32,
            ldb as u32,
            br as u32,
            bc as u32,
            precision.mode_id(),
        );
    }
    gemm_submatrix(
        client,
        trans_a,
        trans_b,
        m,
        n,
        k,
        alpha,
        aq.raw_buf(),
        0,
        ar,
        bq.raw_buf(),
        0,
        br,
        beta,
        c,
        c_offset,
        ldc,
    );
}

/// Internal submatrix symmetric rank-`k` update (`syrk`) accelerated via hardware Tensor Cores
/// (`f16` / `bf16` / `tf32`) when supported, with seamless quantized `f32` fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn syrk_submatrix_lowp(
    client: &Client,
    precision: LowPrecision,
    uplo: Uplo,
    trans: Transpose,
    n: usize,
    k: usize,
    alpha: f32,
    a: RawBuf<'_>,
    a_offset: usize,
    lda: usize,
    beta: f32,
    c: RawBuf<'_>,
    c_offset: usize,
    ldc: usize,
) {
    if n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0f32 {
        syrk_submatrix(
            client, uplo, trans, n, k, alpha, a, a_offset, lda, beta, c, c_offset, ldc,
        );
        return;
    }

    if let Some(plane_dim) = cmma_plane_dim(client) {
        let (ta, tb) = match trans {
            Transpose::NoTrans => (Transpose::NoTrans, Transpose::Trans),
            Transpose::Trans => (Transpose::Trans, Transpose::NoTrans),
        };
        let tri_mode = match uplo {
            Uplo::Lower => 1u32,
            Uplo::Upper => 2u32,
        };
        if supports_tensor_core(client, precision) {
            match precision {
                LowPrecision::F16 => launch_wmma_gemm::<f32, f32, f16, f32>(
                    client, plane_dim, ta, tb, n, n, k, alpha, a, a_offset, lda, a, a_offset, lda,
                    beta, c, c_offset, ldc, 16, 8, tri_mode,
                ),
                LowPrecision::Bf16 => launch_wmma_gemm::<f32, f32, bf16, f32>(
                    client, plane_dim, ta, tb, n, n, k, alpha, a, a_offset, lda, a, a_offset, lda,
                    beta, c, c_offset, ldc, 16, 8, tri_mode,
                ),
                LowPrecision::Tf32 => launch_wmma_gemm::<f32, f32, tf32, f32>(
                    client, plane_dim, ta, tb, n, n, k, alpha, a, a_offset, lda, a, a_offset, lda,
                    beta, c, c_offset, ldc, 8, 4, tri_mode,
                ),
            }
            return;
        }
        if matches!(precision, LowPrecision::F16)
            && supports_cmma_8x8(client, FloatKind::F16, FloatKind::F32)
        {
            launch_cmma8_gemm::<f32, f32, f16, f32>(
                client, plane_dim, ta, tb, n, n, k, alpha, a, a_offset, lda, a, a_offset, lda,
                beta, c, c_offset, ldc, 2, 8, tri_mode,
            );
            return;
        }
    }

    let (ar, ac) = match trans {
        Transpose::NoTrans => (n, k),
        Transpose::Trans => (k, n),
    };
    let aq = DenseMatrix::<f32>::uninit(client, ar, ac);
    let (cc, cd) = launch_config_1d(ar * ac);
    unsafe {
        quantize_f32_submatrix_kernel::launch_unchecked(
            client,
            cc,
            cd,
            a.as_arg(),
            aq.as_array_arg(),
            a_offset as u32,
            lda as u32,
            ar as u32,
            ac as u32,
            precision.mode_id(),
        );
    }
    syrk_submatrix(
        client,
        uplo,
        trans,
        n,
        k,
        alpha,
        aq.raw_buf(),
        0,
        ar,
        beta,
        c,
        c_offset,
        ldc,
    );
}

// ============================================================================
// Public Low-Precision GEMM APIs
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn validate_gemm_dims(
    context: &'static str,
    trans_a: Transpose,
    trans_b: Transpose,
    a_nrows: usize,
    a_ncols: usize,
    b_nrows: usize,
    b_ncols: usize,
    c_nrows: usize,
    c_ncols: usize,
) -> Result<(usize, usize, usize)> {
    let (m, ka) = match trans_a {
        Transpose::NoTrans => (a_nrows, a_ncols),
        Transpose::Trans => (a_ncols, a_nrows),
    };
    let (kb, n) = match trans_b {
        Transpose::NoTrans => (b_nrows, b_ncols),
        Transpose::Trans => (b_ncols, b_nrows),
    };
    if ka != kb {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: ka,
            actual: kb,
        });
    }
    if c_nrows != m || c_ncols != n {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: if c_nrows != m { m } else { n },
            actual: if c_nrows != m { c_nrows } else { c_ncols },
        });
    }
    Ok((m, n, ka))
}

/// Mixed-precision Tensor Core `GEMM` on `f32` matrices:
/// `C ← α · op(A) · op(B) + β · C`.
///
/// Casts `f32` tiles of `A` and `B` to `precision` ([`LowPrecision::F16`], [`LowPrecision::Bf16`],
/// or [`LowPrecision::Tf32`]) on the fly during global-to-shared memory loads and executes
/// hardware cooperative matrix MMA (`cmma`) Tensor Core products with `f32` accumulation,
/// requiring zero extra device memory for pre-cast operands. Automatically falls back to
/// quantized `f32` GEMM (with identical IEEE rounding semantics) on backends without cooperative
/// matrix support (such as WebGPU/WGSL).
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `precision`: Target low-precision format (`F16`, `Bf16`, or `Tf32`) for Tensor Core
///   multiplication (or portable quantized fallback).
/// - `trans_a`: Whether to transpose `a` (`op(A) = A` or `Aᵀ`).
/// - `trans_b`: Whether to transpose `b` (`op(B) = B` or `Bᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to `op(A) · op(B)`.
/// - `a`: Left dense matrix operand in `f32` with `op(A)` of shape `m × k`.
/// - `b`: Right dense matrix operand in `f32` with `op(B)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing entries of `c`.
/// - `c`: In-place dense output matrix in `f32` of shape `m × n`.
///
/// # Returns
///
/// `Ok(())` on success (scales `c` by `beta` if `k == 0 || alpha == 0.0`, and returns
/// immediately if `m == 0 || n == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`,
/// `op(B)`, and `c` are incompatible (`op(A)` must be `m × k`, `op(B)` must be `k × n`, and `c`
/// must be `m × n`).
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
/// - A. Haidar, S. Tomov, J. Dongarra, and N. J. Higham, "Harnessing GPU Tensor Cores for Fast
///   FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers," *SC18*, 2018.
#[allow(clippy::too_many_arguments)]
pub fn gemm_mixed(
    client: &Client,
    precision: LowPrecision,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<f32>,
    b: &DenseMatrix<f32>,
    beta: f32,
    c: &mut DenseMatrix<f32>,
) -> Result<()> {
    let (m, n, k) = validate_gemm_dims(
        "gemm_mixed",
        trans_a,
        trans_b,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    gemm_submatrix_lowp(
        client,
        precision,
        trans_a,
        trans_b,
        m,
        n,
        k,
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

/// Native `f16` input / `f32` accumulation and output Tensor Core `GEMM`:
/// `C ← α · op(A) · op(B) + β · C`.
///
/// Reads 2-byte IEEE binary16 (`f16`) operands `A` and `B` directly from global memory into
/// hardware Tensor Core fragments (2× input global memory bandwidth reduction relative to `f32`),
/// accumulates matrix products in `f32`, and writes `f32` outputs to `C`. Falls back cleanly to
/// casting `A` and `B` to `f32` and calling [`crate::blas3::gemm`] when hardware `f16`
/// cooperative matrix MMA is unavailable.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `trans_a`: Whether to transpose `a` (`op(A) = A` or `Aᵀ`).
/// - `trans_b`: Whether to transpose `b` (`op(B) = B` or `Bᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to `op(A) · op(B)`.
/// - `a`: Left dense matrix operand in `f16` with `op(A)` of shape `m × k`.
/// - `b`: Right dense matrix operand in `f16` with `op(B)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing entries of `c`.
/// - `c`: In-place dense output matrix in `f32` of shape `m × n`.
///
/// # Returns
///
/// `Ok(())` on success (scales `c` by `beta` if `k == 0 || alpha == 0.0`, and returns
/// immediately if `m == 0 || n == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`,
/// `op(B)`, and `c` are incompatible (`op(A)` must be `m × k`, `op(B)` must be `k × n`, and `c`
/// must be `m × n`).
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
/// - N. J. Higham, S. Pranesh, and M. Zounon, "Squeezing a Matrix into Half Precision, with an
///   Application to Solving Linear Systems," *SIAM Journal on Scientific Computing*,
///   41(4):A2536–A2551, 2019.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f16(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<f16>,
    b: &DenseMatrix<f16>,
    beta: f32,
    c: &mut DenseMatrix<f32>,
) -> Result<()> {
    let (m, n, k) = validate_gemm_dims(
        "gemm_f16",
        trans_a,
        trans_b,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0f32 {
        scale_submatrix(client, c.raw_buf(), 0, m, n, c.ld(), beta);
        return Ok(());
    }
    if let Some(plane_dim) = cmma_plane_dim(client) {
        if supports_tensor_core(client, LowPrecision::F16) {
            launch_wmma_gemm::<f16, f16, f16, f32>(
                client,
                plane_dim,
                trans_a,
                trans_b,
                m,
                n,
                k,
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
                16,
                8,
                0,
            );
            return Ok(());
        }
        if supports_cmma_8x8(client, FloatKind::F16, FloatKind::F32) {
            launch_cmma8_gemm::<f16, f16, f16, f32>(
                client,
                plane_dim,
                trans_a,
                trans_b,
                m,
                n,
                k,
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
                2,
                8,
                0,
            );
            return Ok(());
        }
    }
    let a32 = cast_dense::<f16, f32>(client, a);
    let b32 = cast_dense::<f16, f32>(client, b);
    crate::blas3::gemm(client, trans_a, trans_b, alpha, &a32, &b32, beta, c)
}

/// Native `f16` input and `f16` output (`f32` accumulation) Tensor Core `GEMM`:
/// `C ← α · op(A) · op(B) + β · C`.
///
/// Reads 2-byte IEEE binary16 (`f16`) operands `A` and `B` directly from global memory into
/// hardware Tensor Core fragments, accumulates matrix products internally in `f32` to avoid
/// half-precision accumulator overflow and catastrophic cancellation, and converts the scaled
/// result back to `f16` upon writing `C` (2× bandwidth reduction on both inputs and outputs
/// relative to `f32`). When hardware `f16` cooperative matrix MMA is unavailable (or when
/// `k == 0` or `alpha == 0.0`), falls back cleanly by evaluating in a temporary `f32` accumulator
/// via [`gemm_f16`] and casting back to `f16`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `trans_a`: Whether to transpose `a` (`op(A) = A` or `Aᵀ`).
/// - `trans_b`: Whether to transpose `b` (`op(B) = B` or `Bᵀ`).
/// - `alpha`: Scalar multiplier `α` (in `f32`) applied to `op(A) · op(B)`.
/// - `a`: Left dense matrix operand in `f16` with `op(A)` of shape `m × k`.
/// - `b`: Right dense matrix operand in `f16` with `op(B)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` (in `f32`) applied to existing entries of `c`.
/// - `c`: In-place dense output matrix in `f16` of shape `m × n`.
///
/// # Returns
///
/// `Ok(())` on success (returns immediately without launching a kernel if `m == 0 || n == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`,
/// `op(B)`, and `c` are incompatible (`op(A)` must be `m × k`, `op(B)` must be `k × n`, and `c`
/// must be `m × n`).
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
/// - N. J. Higham, S. Pranesh, and M. Zounon, "Squeezing a Matrix into Half Precision, with an
///   Application to Solving Linear Systems," *SIAM Journal on Scientific Computing*,
///   41(4):A2536–A2551, 2019.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f16_out_f16(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<f16>,
    b: &DenseMatrix<f16>,
    beta: f32,
    c: &mut DenseMatrix<f16>,
) -> Result<()> {
    let (m, n, k) = validate_gemm_dims(
        "gemm_f16_out_f16",
        trans_a,
        trans_b,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if let Some(plane_dim) = cmma_plane_dim(client)
        && k > 0
        && alpha != 0.0f32
    {
        if supports_tensor_core(client, LowPrecision::F16) {
            launch_wmma_gemm::<f16, f16, f16, f16>(
                client,
                plane_dim,
                trans_a,
                trans_b,
                m,
                n,
                k,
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
                16,
                8,
                0,
            );
            return Ok(());
        }
        if supports_cmma_8x8(client, FloatKind::F16, FloatKind::F32) {
            launch_cmma8_gemm::<f16, f16, f16, f16>(
                client,
                plane_dim,
                trans_a,
                trans_b,
                m,
                n,
                k,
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
                2,
                8,
                0,
            );
            return Ok(());
        }
    }
    let mut c32 = if beta == 0.0f32 {
        DenseMatrix::<f32>::zeros(client, m, n)
    } else {
        cast_dense::<f16, f32>(client, c)
    };
    gemm_f16(client, trans_a, trans_b, alpha, a, b, beta, &mut c32)?;
    let out = cast_dense::<f32, f16>(client, &c32);
    c.copy_from(client, &out)
}

/// Native `bf16` input / `f32` accumulation and output Tensor Core `GEMM`:
/// `C ← α · op(A) · op(B) + β · C`.
///
/// Reads 2-byte `bf16` operands `A` and `B` directly from global memory into hardware Tensor Core
/// fragments (halving input global memory bandwidth relative to `f32` while maintaining the full
/// `f32` exponent range), accumulates matrix products in `f32`, and writes `f32` outputs to `C`.
/// Falls back cleanly to casting `A` and `B` to `f32` and calling [`crate::blas3::gemm`] when
/// hardware `bf16` cooperative matrix MMA is unavailable.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `trans_a`: Whether to transpose `a` (`op(A) = A` or `Aᵀ`).
/// - `trans_b`: Whether to transpose `b` (`op(B) = B` or `Bᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to `op(A) · op(B)`.
/// - `a`: Left dense matrix operand in `bf16` with `op(A)` of shape `m × k`.
/// - `b`: Right dense matrix operand in `bf16` with `op(B)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing entries of `c`.
/// - `c`: In-place dense output matrix in `f32` of shape `m × n`.
///
/// # Returns
///
/// `Ok(())` on success (scales `c` by `beta` if `k == 0 || alpha == 0.0`, and returns
/// immediately if `m == 0 || n == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`,
/// `op(B)`, and `c` are incompatible (`op(A)` must be `m × k`, `op(B)` must be `k × n`, and `c`
/// must be `m × n`).
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
/// - N. J. Higham, S. Pranesh, and M. Zounon, "Squeezing a Matrix into Half Precision, with an
///   Application to Solving Linear Systems," *SIAM Journal on Scientific Computing*,
///   41(4):A2536–A2551, 2019.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<bf16>,
    b: &DenseMatrix<bf16>,
    beta: f32,
    c: &mut DenseMatrix<f32>,
) -> Result<()> {
    let (m, n, k) = validate_gemm_dims(
        "gemm_bf16",
        trans_a,
        trans_b,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || alpha == 0.0f32 {
        scale_submatrix(client, c.raw_buf(), 0, m, n, c.ld(), beta);
        return Ok(());
    }
    if let Some(plane_dim) = cmma_plane_dim(client) {
        if supports_tensor_core(client, LowPrecision::Bf16) {
            launch_wmma_gemm::<bf16, bf16, bf16, f32>(
                client,
                plane_dim,
                trans_a,
                trans_b,
                m,
                n,
                k,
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
                16,
                8,
                0,
            );
            return Ok(());
        }
        if supports_cmma_8x8(client, FloatKind::F32, FloatKind::F32) {
            launch_cmma8_gemm::<bf16, bf16, f32, f32>(
                client,
                plane_dim,
                trans_a,
                trans_b,
                m,
                n,
                k,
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
                1,
                4,
                0,
            );
            return Ok(());
        }
    }
    let a32 = cast_dense::<bf16, f32>(client, a);
    let b32 = cast_dense::<bf16, f32>(client, b);
    crate::blas3::gemm(client, trans_a, trans_b, alpha, &a32, &b32, beta, c)
}

/// Native `bf16` input and `bf16` output (`f32` accumulation) Tensor Core `GEMM`:
/// `C ← α · op(A) · op(B) + β · C`.
///
/// Reads 2-byte `bf16` operands `A` and `B` directly from global memory into hardware Tensor Core
/// fragments, accumulates matrix products internally in `f32` to preserve numerical accuracy, and
/// converts the scaled result back to `bf16` upon writing `C` (2× bandwidth reduction on both
/// inputs and outputs relative to `f32`). When hardware `bf16` cooperative matrix MMA is
/// unavailable (or when `k == 0` or `alpha == 0.0`), falls back cleanly by evaluating in a
/// temporary `f32` accumulator via [`gemm_bf16`] and casting back to `bf16`.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `trans_a`: Whether to transpose `a` (`op(A) = A` or `Aᵀ`).
/// - `trans_b`: Whether to transpose `b` (`op(B) = B` or `Bᵀ`).
/// - `alpha`: Scalar multiplier `α` (in `f32`) applied to `op(A) · op(B)`.
/// - `a`: Left dense matrix operand in `bf16` with `op(A)` of shape `m × k`.
/// - `b`: Right dense matrix operand in `bf16` with `op(B)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` (in `f32`) applied to existing entries of `c`.
/// - `c`: In-place dense output matrix in `bf16` of shape `m × n`.
///
/// # Returns
///
/// `Ok(())` on success (returns immediately without launching a kernel if `m == 0 || n == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`,
/// `op(B)`, and `c` are incompatible (`op(A)` must be `m × k`, `op(B)` must be `k × n`, and `c`
/// must be `m × n`).
///
/// # References
///
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
/// - N. J. Higham, S. Pranesh, and M. Zounon, "Squeezing a Matrix into Half Precision, with an
///   Application to Solving Linear Systems," *SIAM Journal on Scientific Computing*,
///   41(4):A2536–A2551, 2019.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16_out_bf16(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<bf16>,
    b: &DenseMatrix<bf16>,
    beta: f32,
    c: &mut DenseMatrix<bf16>,
) -> Result<()> {
    let (m, n, k) = validate_gemm_dims(
        "gemm_bf16_out_bf16",
        trans_a,
        trans_b,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if let Some(plane_dim) = cmma_plane_dim(client)
        && k > 0
        && alpha != 0.0f32
    {
        if supports_tensor_core(client, LowPrecision::Bf16) {
            launch_wmma_gemm::<bf16, bf16, bf16, bf16>(
                client,
                plane_dim,
                trans_a,
                trans_b,
                m,
                n,
                k,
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
                16,
                8,
                0,
            );
            return Ok(());
        }
        if supports_cmma_8x8(client, FloatKind::F32, FloatKind::F32) {
            launch_cmma8_gemm::<bf16, bf16, f32, bf16>(
                client,
                plane_dim,
                trans_a,
                trans_b,
                m,
                n,
                k,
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
                1,
                4,
                0,
            );
            return Ok(());
        }
    }
    let mut c32 = if beta == 0.0f32 {
        DenseMatrix::<f32>::zeros(client, m, n)
    } else {
        cast_dense::<bf16, f32>(client, c)
    };
    gemm_bf16(client, trans_a, trans_b, alpha, a, b, beta, &mut c32)?;
    let out = cast_dense::<f32, bf16>(client, &c32);
    c.copy_from(client, &out)
}

// ============================================================================
// Hardware Tensor Core CSR SpMM (16-Row Union-Compressed TC-GNN Kernel)
// ============================================================================

/// Warp-wide minimum across 32 lanes (all 32 lanes receive the exact minimum).
#[cube]
fn warp_min_u32(val: u32) -> u32 {
    let mut v = val;
    let o16 = plane_shuffle_xor(v, 16u32);
    if o16 < v {
        v = o16;
    }
    let o8 = plane_shuffle_xor(v, 8u32);
    if o8 < v {
        v = o8;
    }
    let o4 = plane_shuffle_xor(v, 4u32);
    if o4 < v {
        v = o4;
    }
    let o2 = plane_shuffle_xor(v, 2u32);
    if o2 < v {
        v = o2;
    }
    let o1 = plane_shuffle_xor(v, 1u32);
    if o1 < v {
        v = o1;
    }
    v
}

/// Zero-preprocessing hardware Tensor Core CSR `SpMM` kernel (`16`-row window × `64`-column tile,
/// `4` warps = `128` threads).
///
/// Warp 0 merges the sorted column lists of the 16 rows in parallel via 5-instruction warp-shuffle
/// minimums into compressed `16 × BK` dense `A` tiles (`BK = 16` for `f16`/`bf16`, `BK = 8` for
/// `tf32`). All 4 warps cooperatively gather the unique `BK × 64` rows of `B` once and execute
/// `16×16×BK` hardware Tensor Core `cmma::execute` with `f32` accumulation.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn csr_spmm_wmma_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
    Out: Float + CubeElement,
>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[InA],
    b: &[InB],
    c: &mut [Out],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
    #[comptime] k_wmma: usize,
    #[comptime] pad: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;

    let m = m_u32 as usize;
    let n = n_u32 as usize;
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;

    let r0 = (CUBE_POS_X as usize) * 16usize;
    let c0 = (CUBE_POS_Y as usize) * 64usize;
    if r0 >= m || c0 >= n {
        terminate!();
    }

    let ld_sb = comptime!(k_wmma + pad);
    let s_a_len = comptime!(16usize * k_wmma);
    let s_b_len = comptime!(ld_sb * 64usize);

    let mut s_a = Shared::<[Mma]>::new_aligned_slice(s_a_len, 16usize);
    let mut s_b = Shared::<[Mma]>::new_aligned_slice(s_b_len, 16usize);
    let mut s_cols = Shared::<[u32]>::new_slice(k_wmma);
    let mut s_c = Shared::<[f32]>::new_aligned_slice(4usize * 256usize, 16usize);
    let mut s_active = Shared::<[u32]>::new_slice(1usize);

    let inf_col = 0xffff_ffffu32;
    let zero_mma = Mma::new(0.0_f32);

    // Warp 0 lanes 0..16 hold per-row CSR cursors for rows r0..r0+16.
    let mut cur_p = 0usize;
    let mut end_p = 0usize;
    let mut cur_col = 0xffff_ffffu32;
    if warp == 0 && lane < 16usize {
        let gr = r0 + lane;
        if gr < m {
            cur_p = row_ptr[gr] as usize;
            end_p = row_ptr[gr + 1usize] as usize;
            if cur_p < end_p {
                cur_col = col_ind[cur_p] as u32;
            }
        }
    }

    let acc = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        k_wmma,
        cmma::MatrixLayout::Undefined,
        0.0f32,
    );

    let k_mask = comptime!(k_wmma - 1usize);
    let k_shift = comptime!(k_wmma.trailing_zeros() as usize);
    let total_b = comptime!(k_wmma * 64usize);

    loop {
        if warp == 0 {
            let mut n_valid = 0u32;
            #[unroll]
            for t in 0..k_wmma {
                let min_c = warp_min_u32(cur_col);
                if min_c == inf_col {
                    if lane == 0 {
                        s_cols[t] = inf_col;
                    }
                    if lane < 16usize {
                        s_a[lane + t * 16usize] = zero_mma;
                    }
                } else {
                    n_valid += 1u32;
                    if lane == 0 {
                        s_cols[t] = min_c;
                    }
                    if lane < 16usize {
                        if cur_col == min_c {
                            s_a[lane + t * 16usize] = Mma::cast_from(values[cur_p]);
                            cur_p += 1usize;
                            if cur_p < end_p {
                                cur_col = col_ind[cur_p] as u32;
                            } else {
                                cur_col = inf_col;
                            }
                        } else {
                            s_a[lane + t * 16usize] = zero_mma;
                        }
                    }
                }
            }
            if lane == 0 {
                s_active[0] = n_valid;
            }
        }
        sync_cube();

        if s_active[0] == 0u32 {
            break;
        }

        // Cooperatively gather BK x 64 unique rows of B into ColMajor s_b.
        let mut idx = tid;
        while idx < total_b {
            let dk = idx & k_mask;
            let lc = idx >> k_shift;
            let gc = c0 + lc;
            let gk = s_cols[dk];
            let v = if gk != inf_col && gc < n {
                Mma::cast_from(b[(gk as usize) + gc * ldb])
            } else {
                zero_mma
            };
            s_b[dk + lc * ld_sb] = v;
            idx += 128usize;
        }
        sync_cube();

        // Each warp multiplies s_a (16 x BK) by its 16-col slice of s_b (BK x 16).
        let fa = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::A,
            16usize,
            16usize,
            k_wmma,
            cmma::MatrixLayout::ColMajor,
            &s_a.slice(0usize, s_a_len),
            16u32,
        );
        let b_off = warp * 16usize * ld_sb;
        let fb = cmma::Matrix::<Mma>::from_slice(
            cmma::MatrixIdent::B,
            16usize,
            16usize,
            k_wmma,
            cmma::MatrixLayout::ColMajor,
            &s_b.slice(b_off, s_b_len),
            comptime!((k_wmma + pad) as u32),
        );
        cmma::execute(&fa, &fb, &acc, &acc);
        sync_cube();
    }

    let w_base = warp * 256usize;
    store_wmma_tile_epilogue::<Out>(
        &mut s_c,
        w_base,
        w_base + 256usize,
        &acc,
        c,
        0usize,
        ldc,
        r0,
        c0 + warp * 16usize,
        m,
        n,
        alpha,
        beta,
        lane,
        32usize,
        beta_is_zero,
        0u32,
    );
}

/// Bandwidth-optimized native low-precision (`f16` / `bf16`) CSR SpMM with `f32` accumulation
/// for narrow `B` (`n < 16`) or unsorted CSR patterns.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_spmm_lowp_col4_kernel<InA: Float + CubeElement, InB: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[InA],
    b: &[InB],
    c: &mut [f32],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    n_u32: u32,
    ldb_u32: u32,
    ldc_u32: u32,
    #[comptime] beta_is_zero: bool,
) {
    let row = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize);
    let col0 = (CUBE_POS_Y as usize) * 4usize;
    let m = m_u32 as usize;
    let n = n_u32 as usize;
    if row >= m || col0 >= n {
        terminate!();
    }
    let ldb = ldb_u32 as usize;
    let ldc = ldc_u32 as usize;
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1usize] as usize;

    if col0 + 3usize < n {
        let bo0 = col0 * ldb;
        let bo1 = bo0 + ldb;
        let bo2 = bo1 + ldb;
        let bo3 = bo2 + ldb;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut p = start;
        while p < end {
            let k = col_ind[p] as usize;
            let v = f32::cast_from(values[p]);
            a0 += v * f32::cast_from(b[bo0 + k]);
            a1 += v * f32::cast_from(b[bo1 + k]);
            a2 += v * f32::cast_from(b[bo2 + k]);
            a3 += v * f32::cast_from(b[bo3 + k]);
            p += 1usize;
        }
        let co0 = row + col0 * ldc;
        let co1 = co0 + ldc;
        let co2 = co1 + ldc;
        let co3 = co2 + ldc;
        if comptime!(beta_is_zero) {
            c[co0] = alpha * a0;
            c[co1] = alpha * a1;
            c[co2] = alpha * a2;
            c[co3] = alpha * a3;
        } else {
            c[co0] = alpha * a0 + beta * c[co0];
            c[co1] = alpha * a1 + beta * c[co1];
            c[co2] = alpha * a2 + beta * c[co2];
            c[co3] = alpha * a3 + beta * c[co3];
        }
    } else {
        let mut j = col0;
        while j < n {
            let bo = j * ldb;
            let mut acc = 0.0f32;
            let mut p = start;
            while p < end {
                let k = col_ind[p] as usize;
                acc += f32::cast_from(values[p]) * f32::cast_from(b[bo + k]);
                p += 1usize;
            }
            let co = row + j * ldc;
            if comptime!(beta_is_zero) {
                c[co] = alpha * acc;
            } else {
                c[co] = alpha * acc + beta * c[co];
            }
            j += 1usize;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_spmm_dims(
    context: &'static str,
    trans_a: Transpose,
    a_nrows: usize,
    a_ncols: usize,
    b_nrows: usize,
    b_ncols: usize,
    c_nrows: usize,
    c_ncols: usize,
) -> Result<(usize, usize, usize)> {
    let (m, k) = match trans_a {
        Transpose::NoTrans => (a_nrows, a_ncols),
        Transpose::Trans => (a_ncols, a_nrows),
    };
    let n = b_ncols;
    if b_nrows != k {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: k,
            actual: b_nrows,
        });
    }
    if c_nrows != m || c_ncols != n {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: if c_nrows != m { m } else { n },
            actual: if c_nrows != m { c_nrows } else { c_ncols },
        });
    }
    Ok((m, n, k))
}

#[allow(clippy::too_many_arguments)]
fn launch_csr_spmm_wmma<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
>(
    client: &Client,
    alpha: f32,
    a: &CsrMatrix<InA>,
    b: &DenseMatrix<InB>,
    beta: f32,
    c: &mut DenseMatrix<f32>,
    k_wmma: usize,
    pad: usize,
) -> bool {
    let m = a.nrows();
    let n = b.ncols();
    let gx = m.div_ceil(16) as u32;
    let gy = n.div_ceil(64) as u32;
    if gx == 0 || gy == 0 || gx > MAX_GRID_BLOCKS || gy > MAX_GRID_BLOCKS {
        return false;
    }
    let beta_is_zero = beta == 0.0f32;
    unsafe {
        csr_spmm_wmma_kernel::launch_unchecked::<InA, InB, Mma, f32>(
            client,
            CubeCount::Static(gx, gy, 1),
            CubeDim::new_2d(32, 4),
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            b.as_array_arg(),
            c.as_array_arg(),
            alpha,
            beta,
            m as u32,
            n as u32,
            b.ld() as u32,
            c.ld() as u32,
            beta_is_zero,
            k_wmma,
            pad,
        );
    }
    true
}

/// Mixed-precision Tensor Core CSR `SpMM` on `f32` matrices:
/// `C ← α · op(A) · B + β · C`.
///
/// Casts `f32` tiles of sparse matrix `A` and dense matrix `B` to `precision`
/// ([`LowPrecision::F16`], [`LowPrecision::Bf16`], or [`LowPrecision::Tf32`]) on the fly during
/// shared-memory staging and accumulates in `f32` inside hardware Tensor Core fragments. Unsorted
/// `NoTrans` matrices are sorted internally, and `Trans` matrices are explicitly transposed prior
/// to dispatch. When `n ≥ 16`, the backend exposes a 32-lane warp plane reduction, and cooperative
/// matrix MMA is supported for `precision`, dispatches the zero-preprocessing 16-row warp-min
/// union-compressed TC-GNN WMMA kernel; otherwise quantizes `A` and `B` to `precision` and runs
/// standard [`csr_spmm`].
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `precision`: Target low-precision format (`F16`, `Bf16`, or `Tf32`) for Tensor Core
///   multiplication (or portable quantized fallback).
/// - `trans_a`: Whether to transpose sparse matrix `a` (`op(A) = A` or `Aᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to `op(A) · B`.
/// - `a`: Sparse CSR matrix in `f32` with `op(A)` of shape `m × k`.
/// - `b`: Dense right-hand matrix in `f32` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing entries of `c`.
/// - `c`: In-place dense output matrix in `f32` of shape `m × n`.
///
/// # Returns
///
/// `Ok(())` on success (scales `c` by `beta` if `alpha == 0.0` or `a.nnz() == 0`, and returns
/// immediately if `m == 0 || n == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`, `b`,
/// and `c` are incompatible (`op(A)` must be `m × k`, `b` must be `k × n`, and `c` must be
/// `m × n`). Also propagates any error from internal CSR index sorting or transposition.
///
/// # References
///
/// - Y. Wang, B. Feng, Z. Wang, G. Huang, and Y. Ding, "TC-GNN: Bridging Sparse GNN Computation
///   and Tensor Cores on GPUs," *USENIX ATC*, 2023.
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
#[allow(clippy::too_many_arguments)]
pub fn csr_spmm_mixed(
    client: &Client,
    precision: LowPrecision,
    trans_a: Transpose,
    alpha: f32,
    a: &CsrMatrix<f32>,
    b: &DenseMatrix<f32>,
    beta: f32,
    c: &mut DenseMatrix<f32>,
) -> Result<()> {
    let (m, n, _k) = validate_spmm_dims(
        "csr_spmm_mixed",
        trans_a,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha == 0.0f32 || a.nnz() == 0 {
        scale_submatrix(client, c.raw_buf(), 0, m, n, c.ld(), beta);
        return Ok(());
    }

    let a_owned;
    let a_eff = match trans_a {
        Transpose::NoTrans => {
            if a.is_sorted() {
                a
            } else {
                a_owned = csr_sort_indices(client, a)?;
                &a_owned
            }
        }
        Transpose::Trans => {
            a_owned = csr_transpose(client, a)?;
            &a_owned
        }
    };

    if n >= 16 && plane_reduction_dim(client) == Some(32) && supports_tensor_core(client, precision)
    {
        let launched = match precision {
            LowPrecision::F16 => {
                launch_csr_spmm_wmma::<f32, f32, f16>(client, alpha, a_eff, b, beta, c, 16, 8)
            }
            LowPrecision::Bf16 => {
                launch_csr_spmm_wmma::<f32, f32, bf16>(client, alpha, a_eff, b, beta, c, 16, 8)
            }
            LowPrecision::Tf32 => {
                launch_csr_spmm_wmma::<f32, f32, tf32>(client, alpha, a_eff, b, beta, c, 8, 4)
            }
        };
        if launched {
            return Ok(());
        }
    }

    // Portable fallback: quantize A and B to exact `precision` bits and run standard CSR SpMM.
    let aq = quantize_csr_f32(client, a_eff, precision);
    let bq = quantize_dense_f32(client, b, precision);
    csr_spmm(client, Transpose::NoTrans, alpha, &aq, &bq, beta, c)
}

/// Native `f16` input / `f32` accumulation and output Tensor Core CSR `SpMM`:
/// `C ← α · op(A) · B + β · C`.
///
/// Reads 2-byte IEEE binary16 (`f16`) sparse nonzero values `A` and dense matrix `B` directly
/// from global memory (2× memory bandwidth reduction relative to `f32`), accumulates products in
/// `f32`, and writes `f32` outputs to `C`. When `trans_a` is [`Transpose::Trans`], explicitly
/// transposes `A` (via `f32`) before dispatch. For sorted `A`, `n ≥ 16`, a 32-lane warp plane
/// reduction, and hardware `f16` cooperative matrix MMA support, dispatches the zero-preprocessing
/// 16-row warp-min union-compressed TC-GNN WMMA kernel. Otherwise falls back to a
/// bandwidth-optimized 4-column register-blocked low-precision CSR `SpMM` kernel (or `f32` cast +
/// [`csr_spmm`] if grid dimensions exceed hardware limits).
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `trans_a`: Whether to transpose sparse matrix `a` (`op(A) = A` or `Aᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to `op(A) · B`.
/// - `a`: Sparse CSR matrix in `f16` with `op(A)` of shape `m × k`.
/// - `b`: Dense right-hand matrix in `f16` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing entries of `c`.
/// - `c`: In-place dense output matrix in `f32` of shape `m × n`.
///
/// # Returns
///
/// `Ok(())` on success (scales `c` by `beta` if `alpha == 0.0` or `a.nnz() == 0`, and returns
/// immediately if `m == 0 || n == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`, `b`,
/// and `c` are incompatible (`op(A)` must be `m × k`, `b` must be `k × n`, and `c` must be
/// `m × n`). Also propagates any error from internal CSR transposition when `trans_a` is
/// [`Transpose::Trans`].
///
/// # References
///
/// - Y. Wang, B. Feng, Z. Wang, G. Huang, and Y. Ding, "TC-GNN: Bridging Sparse GNN Computation
///   and Tensor Cores on GPUs," *USENIX ATC*, 2023.
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
#[allow(clippy::too_many_arguments)]
pub fn csr_spmm_f16(
    client: &Client,
    trans_a: Transpose,
    alpha: f32,
    a: &CsrMatrix<f16>,
    b: &DenseMatrix<f16>,
    beta: f32,
    c: &mut DenseMatrix<f32>,
) -> Result<()> {
    let (m, n, _k) = validate_spmm_dims(
        "csr_spmm_f16",
        trans_a,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha == 0.0f32 || a.nnz() == 0 {
        scale_submatrix(client, c.raw_buf(), 0, m, n, c.ld(), beta);
        return Ok(());
    }

    // For Trans on native f16, cast via f32 transpose if needed (csr_transpose needs num_traits::Float).
    if matches!(trans_a, Transpose::Trans) {
        let a32 = csr_cast_values::<f16, f32>(client, a);
        let at32 = csr_transpose(client, &a32)?;
        let at16 = csr_cast_values::<f32, f16>(client, &at32);
        return csr_spmm_f16(client, Transpose::NoTrans, alpha, &at16, b, beta, c);
    }

    if a.is_sorted()
        && n >= 16
        && plane_reduction_dim(client) == Some(32)
        && supports_tensor_core(client, LowPrecision::F16)
        && launch_csr_spmm_wmma::<f16, f16, f16>(client, alpha, a, b, beta, c, 16, 8)
    {
        return Ok(());
    }

    let gx = m.div_ceil(WORKGROUP_SIZE as usize) as u32;
    let gy = n.div_ceil(4) as u32;
    if gx <= MAX_GRID_BLOCKS && gy <= MAX_GRID_BLOCKS {
        unsafe {
            csr_spmm_lowp_col4_kernel::launch_unchecked::<f16, f16>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                alpha,
                beta,
                m as u32,
                n as u32,
                b.ld() as u32,
                c.ld() as u32,
                beta == 0.0f32,
            );
        }
        return Ok(());
    }
    let a32 = csr_cast_values::<f16, f32>(client, a);
    let b32 = cast_dense::<f16, f32>(client, b);
    csr_spmm(client, Transpose::NoTrans, alpha, &a32, &b32, beta, c)
}

/// Native `bf16` input / `f32` accumulation and output Tensor Core CSR `SpMM`:
/// `C ← α · op(A) · B + β · C`.
///
/// Reads 2-byte `bf16` sparse nonzero values `A` and dense matrix `B` directly from global memory
/// (halving memory bandwidth compared to `f32` while preserving full `f32` dynamic range),
/// accumulates products in `f32`, and writes `f32` outputs to `C`. When `trans_a` is
/// [`Transpose::Trans`], explicitly transposes `A` (via `f32`) before dispatch. For sorted `A`,
/// `n ≥ 16`, a 32-lane warp plane reduction, and hardware `bf16` cooperative matrix MMA support,
/// dispatches the zero-preprocessing 16-row warp-min union-compressed TC-GNN WMMA kernel.
/// Otherwise falls back to a bandwidth-optimized 4-column register-blocked low-precision CSR
/// `SpMM` kernel (or `f32` cast + [`csr_spmm`] if grid dimensions exceed hardware limits).
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `trans_a`: Whether to transpose sparse matrix `a` (`op(A) = A` or `Aᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to `op(A) · B`.
/// - `a`: Sparse CSR matrix in `bf16` with `op(A)` of shape `m × k`.
/// - `b`: Dense right-hand matrix in `bf16` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing entries of `c`.
/// - `c`: In-place dense output matrix in `f32` of shape `m × n`.
///
/// # Returns
///
/// `Ok(())` on success (scales `c` by `beta` if `alpha == 0.0` or `a.nnz() == 0`, and returns
/// immediately if `m == 0 || n == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`, `b`,
/// and `c` are incompatible (`op(A)` must be `m × k`, `b` must be `k × n`, and `c` must be
/// `m × n`). Also propagates any error from internal CSR transposition when `trans_a` is
/// [`Transpose::Trans`].
///
/// # References
///
/// - Y. Wang, B. Feng, Z. Wang, G. Huang, and Y. Ding, "TC-GNN: Bridging Sparse GNN Computation
///   and Tensor Cores on GPUs," *USENIX ATC*, 2023.
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
#[allow(clippy::too_many_arguments)]
pub fn csr_spmm_bf16(
    client: &Client,
    trans_a: Transpose,
    alpha: f32,
    a: &CsrMatrix<bf16>,
    b: &DenseMatrix<bf16>,
    beta: f32,
    c: &mut DenseMatrix<f32>,
) -> Result<()> {
    let (m, n, _k) = validate_spmm_dims(
        "csr_spmm_bf16",
        trans_a,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha == 0.0f32 || a.nnz() == 0 {
        scale_submatrix(client, c.raw_buf(), 0, m, n, c.ld(), beta);
        return Ok(());
    }

    if matches!(trans_a, Transpose::Trans) {
        let a32 = csr_cast_values::<bf16, f32>(client, a);
        let at32 = csr_transpose(client, &a32)?;
        let at16 = csr_cast_values::<f32, bf16>(client, &at32);
        return csr_spmm_bf16(client, Transpose::NoTrans, alpha, &at16, b, beta, c);
    }

    if a.is_sorted()
        && n >= 16
        && plane_reduction_dim(client) == Some(32)
        && supports_tensor_core(client, LowPrecision::Bf16)
        && launch_csr_spmm_wmma::<bf16, bf16, bf16>(client, alpha, a, b, beta, c, 16, 8)
    {
        return Ok(());
    }

    let gx = m.div_ceil(WORKGROUP_SIZE as usize) as u32;
    let gy = n.div_ceil(4) as u32;
    if gx <= MAX_GRID_BLOCKS && gy <= MAX_GRID_BLOCKS {
        unsafe {
            csr_spmm_lowp_col4_kernel::launch_unchecked::<bf16, bf16>(
                client,
                CubeCount::Static(gx, gy, 1),
                CubeDim::new_1d(WORKGROUP_SIZE),
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                b.as_array_arg(),
                c.as_array_arg(),
                alpha,
                beta,
                m as u32,
                n as u32,
                b.ld() as u32,
                c.ld() as u32,
                beta == 0.0f32,
            );
        }
        return Ok(());
    }
    let a32 = csr_cast_values::<bf16, f32>(client, a);
    let b32 = cast_dense::<bf16, f32>(client, b);
    csr_spmm(client, Transpose::NoTrans, alpha, &a32, &b32, beta, c)
}

// ============================================================================
// Hardware Tensor Core CSR SDDMM (16×64 Union-Compressed WMMA along K)
// ============================================================================

/// Zero-preprocessing hardware Tensor Core CSR `SDDMM` kernel (`16`-row window × `64`-column
/// compressed union chunks, `4` warps = `128` threads).
///
/// For each `16`-row window of `C`, warp 0 streams chunks of up to `64` unique column indices of
/// `spy(C)` via warp-shuffle min-merge and records the exact CSR nonzero index table `s_nz[16×64]`.
/// All 4 warps then compute `op(A)[r0..r0+16, :] * op(B)[:, cols[0..64]]` along `k` using
/// `16×16×BK` hardware Tensor Cores (reusing `A` 4× across the 4 warps) and scatter only the
/// present sparse entries into `c_vals`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn csr_sddmm_wmma_kernel<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
>(
    a: &[InA],
    b: &[InB],
    row_ptr: &[i32],
    col_ind: &[i32],
    c_vals: &mut [f32],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    num_ctas_u32: u32,
    grid_x_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
    #[comptime] k_wmma: usize,
    #[comptime] pad: usize,
) {
    let bid = (CUBE_POS_X + CUBE_POS_Y * grid_x_u32) as usize;
    if bid >= num_ctas_u32 as usize {
        terminate!();
    }

    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let tid = warp * 32usize + lane;

    let m = m_u32 as usize;
    let k = k_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let r0 = bid * 16usize;
    if r0 >= m {
        terminate!();
    }

    let ld_sb = comptime!(k_wmma + pad);
    let s_a_len = comptime!(16usize * k_wmma);
    let s_b_len = comptime!(ld_sb * 64usize);

    let mut s_a = Shared::<[Mma]>::new_aligned_slice(s_a_len, 16usize);
    let mut s_b = Shared::<[Mma]>::new_aligned_slice(s_b_len, 16usize);
    let mut s_cols = Shared::<[u32]>::new_slice(64usize);
    let mut s_nz = Shared::<[u32]>::new_slice(16usize * 64usize);
    let mut s_c = Shared::<[f32]>::new_aligned_slice(4usize * 256usize, 16usize);
    let mut s_active = Shared::<[u32]>::new_slice(1usize);

    let inf_col = 0xffff_ffffu32;
    let zero_mma = Mma::new(0.0_f32);

    let mut cur_p = 0usize;
    let mut end_p = 0usize;
    let mut cur_col = 0xffff_ffffu32;
    if warp == 0 && lane < 16usize {
        let gr = r0 + lane;
        if gr < m {
            cur_p = row_ptr[gr] as usize;
            end_p = row_ptr[gr + 1usize] as usize;
            if cur_p < end_p {
                cur_col = col_ind[cur_p] as u32;
            }
        }
    }

    let k_mask = comptime!(k_wmma - 1usize);
    let k_shift = comptime!(k_wmma.trailing_zeros() as usize);
    let total_a = comptime!(16usize * k_wmma);
    let total_b = comptime!(k_wmma * 64usize);

    loop {
        // 1. Warp 0 collects up to 64 unique columns for this 16-row window.
        if warp == 0 {
            let mut n_valid = 0u32;
            let mut t = 0usize;
            while t < 64usize {
                let min_c = warp_min_u32(cur_col);
                if min_c == inf_col {
                    if lane == 0 {
                        s_cols[t] = inf_col;
                    }
                    if lane < 16usize {
                        s_nz[lane + t * 16usize] = inf_col;
                    }
                } else {
                    n_valid += 1u32;
                    if lane == 0 {
                        s_cols[t] = min_c;
                    }
                    if lane < 16usize {
                        if cur_col == min_c {
                            s_nz[lane + t * 16usize] = cur_p as u32;
                            cur_p += 1usize;
                            if cur_p < end_p {
                                cur_col = col_ind[cur_p] as u32;
                            } else {
                                cur_col = inf_col;
                            }
                        } else {
                            s_nz[lane + t * 16usize] = inf_col;
                        }
                    }
                }
                t += 1usize;
            }
            if lane == 0 {
                s_active[0] = n_valid;
            }
        }
        sync_cube();

        if s_active[0] == 0u32 {
            break;
        }

        // 2. Compute 16 x 64 product along k using 4 warps on hardware Tensor Cores.
        let acc = cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            16usize,
            16usize,
            k_wmma,
            cmma::MatrixLayout::Undefined,
            0.0f32,
        );

        let mut k0 = 0usize;
        while k0 < k {
            // Load 16 x k_wmma tile of op(A) into ColMajor s_a (stride 16).
            let mut ia = tid;
            while ia < total_a {
                let lr = ia & 15usize;
                let dk = ia >> 4usize;
                let gr = r0 + lr;
                let gk = k0 + dk;
                let v = if gr < m && gk < k {
                    let a_idx = if comptime!(trans_a) {
                        gk + gr * lda
                    } else {
                        gr + gk * lda
                    };
                    Mma::cast_from(a[a_idx])
                } else {
                    zero_mma
                };
                s_a[lr + dk * 16usize] = v;
                ia += 128usize;
            }

            // Load k_wmma x 64 tile of op(B)[:, s_cols[0..64]] into ColMajor s_b (stride ld_sb).
            let mut ib = tid;
            while ib < total_b {
                let dk = ib & k_mask;
                let lc = ib >> k_shift;
                let gk = k0 + dk;
                let gc = s_cols[lc];
                let v = if gc != inf_col && gk < k {
                    let b_idx = if comptime!(trans_b) {
                        (gc as usize) + gk * ldb
                    } else {
                        gk + (gc as usize) * ldb
                    };
                    Mma::cast_from(b[b_idx])
                } else {
                    zero_mma
                };
                s_b[dk + lc * ld_sb] = v;
                ib += 128usize;
            }
            sync_cube();

            let fa = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                k_wmma,
                cmma::MatrixLayout::ColMajor,
                &s_a.slice(0usize, s_a_len),
                16u32,
            );
            let b_off = warp * 16usize * ld_sb;
            let fb = cmma::Matrix::<Mma>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                k_wmma,
                cmma::MatrixLayout::ColMajor,
                &s_b.slice(b_off, s_b_len),
                comptime!((k_wmma + pad) as u32),
            );
            cmma::execute(&fa, &fb, &acc, &acc);
            sync_cube();

            k0 += k_wmma;
        }

        // 3. Scatter present sparse entries from warp-private s_c into c_vals.
        let w_base = warp * 256usize;
        cmma::store(
            &mut s_c.slice_mut(w_base, w_base + 256usize),
            &acc,
            16u32,
            cmma::MatrixLayout::ColMajor,
        );
        let mut e = lane;
        while e < 256usize {
            let lr = e & 15usize;
            let lc = e >> 4usize;
            let t = warp * 16usize + lc;
            let nz = s_nz[lr + t * 16usize];
            if nz != inf_col {
                let v = s_c[w_base + e];
                let nz_u = nz as usize;
                if comptime!(beta_is_zero) {
                    c_vals[nz_u] = alpha * v;
                } else {
                    c_vals[nz_u] = alpha * v + beta * c_vals[nz_u];
                }
            }
            e += 32usize;
        }
        sync_cube();
    }
}

/// Bandwidth-optimized native low-precision (`f16` / `bf16`) SDDMM kernel with `f32` accumulation
/// for small `k < 16` or unsorted CSR patterns.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn csr_sddmm_lowp_scalar_kernel<InA: Float + CubeElement, InB: Float + CubeElement>(
    a: &[InA],
    b: &[InB],
    row_ptr: &[i32],
    col_ind: &[i32],
    c_vals: &mut [f32],
    alpha: f32,
    beta: f32,
    m_u32: u32,
    k_u32: u32,
    lda_u32: u32,
    ldb_u32: u32,
    #[comptime] trans_a: bool,
    #[comptime] trans_b: bool,
    #[comptime] beta_is_zero: bool,
) {
    let row = ABSOLUTE_POS;
    let m = m_u32 as usize;
    if row >= m {
        terminate!();
    }
    let k = k_u32 as usize;
    let lda = lda_u32 as usize;
    let ldb = ldb_u32 as usize;
    let start = row_ptr[row] as usize;
    let end = row_ptr[row + 1usize] as usize;
    let mut nz = start;
    while nz < end {
        let col = col_ind[nz] as usize;
        let mut sum = 0.0f32;
        let mut t = 0usize;
        while t < k {
            let av = if comptime!(trans_a) {
                f32::cast_from(a[t + row * lda])
            } else {
                f32::cast_from(a[row + t * lda])
            };
            let bv = if comptime!(trans_b) {
                f32::cast_from(b[col + t * ldb])
            } else {
                f32::cast_from(b[t + col * ldb])
            };
            sum += av * bv;
            t += 1usize;
        }
        if comptime!(beta_is_zero) {
            c_vals[nz] = alpha * sum;
        } else {
            c_vals[nz] = alpha * sum + beta * c_vals[nz];
        }
        nz += 1usize;
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_sddmm_dims(
    context: &'static str,
    trans_a: Transpose,
    trans_b: Transpose,
    a_nrows: usize,
    a_ncols: usize,
    b_nrows: usize,
    b_ncols: usize,
    c_nrows: usize,
    c_ncols: usize,
) -> Result<(usize, usize, usize)> {
    let (m, ka) = match trans_a {
        Transpose::NoTrans => (a_nrows, a_ncols),
        Transpose::Trans => (a_ncols, a_nrows),
    };
    let (kb, n) = match trans_b {
        Transpose::NoTrans => (b_nrows, b_ncols),
        Transpose::Trans => (b_ncols, b_nrows),
    };
    if ka != kb {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: ka,
            actual: kb,
        });
    }
    if c_nrows != m || c_ncols != n {
        return Err(LibreSparseError::DimensionMismatch {
            context,
            expected: if c_nrows != m { m } else { n },
            actual: if c_nrows != m { c_nrows } else { c_ncols },
        });
    }
    Ok((m, n, ka))
}

#[allow(clippy::too_many_arguments)]
fn launch_csr_sddmm_wmma<
    InA: Float + CubeElement,
    InB: Float + CubeElement,
    Mma: Float + CubeElement,
>(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<InA>,
    b: &DenseMatrix<InB>,
    beta: f32,
    c: &mut CsrMatrix<f32>,
    m: usize,
    k: usize,
    k_wmma: usize,
    pad: usize,
) {
    let num_ctas = m.div_ceil(16).max(1);
    let (grid, grid_x) = grid_2d_for_blocks(num_ctas);
    unsafe {
        csr_sddmm_wmma_kernel::launch_unchecked::<InA, InB, Mma>(
            client,
            grid,
            CubeDim::new_2d(32, 4),
            a.as_array_arg(),
            b.as_array_arg(),
            c.row_ptr_arg(),
            c.col_ind_arg(),
            c.values_arg(),
            alpha,
            beta,
            m as u32,
            k as u32,
            a.ld() as u32,
            b.ld() as u32,
            num_ctas as u32,
            grid_x,
            matches!(trans_a, Transpose::Trans),
            matches!(trans_b, Transpose::Trans),
            beta == 0.0f32,
            k_wmma,
            pad,
        );
    }
}

/// Mixed-precision Tensor Core CSR `SDDMM` on `f32` matrices:
/// `C_sparse ← α · (op(A) · op(B)) ⊙ spy(C) + β · C_sparse`.
///
/// Casts `f32` tiles of `A` and `B` to `precision` ([`LowPrecision::F16`], [`LowPrecision::Bf16`],
/// or [`LowPrecision::Tf32`]) on the fly during global-to-shared loads, accumulates in `f32`
/// inside Tensor Core fragments, and writes back only the sampled nonzero entries of `C`. When
/// `k ≥ 16`, `c.is_sorted()`, the backend exposes a 32-lane warp plane reduction, and cooperative
/// matrix MMA is supported for `precision`, dispatches the zero-preprocessing `16×64`
/// union-compressed WMMA kernel (4 warps = 128 threads, 4× reuse of `A`). Otherwise falls back
/// cleanly by quantizing `A` and `B` to `precision` and running standard [`csr_sddmm`].
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `precision`: Target low-precision format (`F16`, `Bf16`, or `Tf32`) for Tensor Core
///   multiplication (or portable quantized fallback).
/// - `trans_a`: Whether to transpose dense factor `a` (`op(A) = A` or `Aᵀ`).
/// - `trans_b`: Whether to transpose dense factor `b` (`op(B) = B` or `Bᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to the sampled product `(op(A) · op(B)) ⊙ spy(C)`.
/// - `a`: Left dense matrix operand in `f32` with `op(A)` of shape `m × k`.
/// - `b`: Right dense matrix operand in `f32` with `op(B)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing nonzero values of `c`.
/// - `c`: In-place sparse CSR matrix of shape `m × n` in `f32` defining the sampling pattern
///   `spy(C)` and receiving the updated values.
///
/// # Returns
///
/// `Ok(())` on success (returns immediately without launching a kernel if `c.nnz() == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`,
/// `op(B)`, and `c` are incompatible (`op(A)` must be `m × k`, `op(B)` must be `k × n`, and `c`
/// must be `m × n`).
///
/// # References
///
/// - Y. Wang, B. Feng, Z. Wang, G. Huang, and Y. Ding, "TC-GNN: Bridging Sparse GNN Computation
///   and Tensor Cores on GPUs," *USENIX ATC*, 2023.
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
#[allow(clippy::too_many_arguments)]
pub fn csr_sddmm_mixed(
    client: &Client,
    precision: LowPrecision,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<f32>,
    b: &DenseMatrix<f32>,
    beta: f32,
    c: &mut CsrMatrix<f32>,
) -> Result<()> {
    let (m, _n, k) = validate_sddmm_dims(
        "csr_sddmm_mixed",
        trans_a,
        trans_b,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if c.nnz() == 0 {
        return Ok(());
    }

    if k >= 16
        && c.is_sorted()
        && plane_reduction_dim(client) == Some(32)
        && supports_tensor_core(client, precision)
    {
        match precision {
            LowPrecision::F16 => launch_csr_sddmm_wmma::<f32, f32, f16>(
                client, trans_a, trans_b, alpha, a, b, beta, c, m, k, 16, 8,
            ),
            LowPrecision::Bf16 => launch_csr_sddmm_wmma::<f32, f32, bf16>(
                client, trans_a, trans_b, alpha, a, b, beta, c, m, k, 16, 8,
            ),
            LowPrecision::Tf32 => launch_csr_sddmm_wmma::<f32, f32, tf32>(
                client, trans_a, trans_b, alpha, a, b, beta, c, m, k, 8, 4,
            ),
        }
        return Ok(());
    }

    let aq = quantize_dense_f32(client, a, precision);
    let bq = quantize_dense_f32(client, b, precision);
    csr_sddmm(client, trans_a, trans_b, alpha, &aq, &bq, beta, c)
}

/// Native `f16` dense inputs / `f32` accumulation and sparse output Tensor Core CSR `SDDMM`:
/// `C_sparse ← α · (op(A) · op(B)) ⊙ spy(C) + β · C_sparse`.
///
/// Reads 2-byte IEEE binary16 (`f16`) dense operands `A` and `B` directly into hardware Tensor
/// Core fragments (2× global memory bandwidth reduction relative to `f32`), accumulates inner
/// products in `f32`, and updates only the nonzero entries present in the CSR sparsity pattern
/// `spy(C)`. When `k ≥ 16`, `c.is_sorted()`, the device exposes a 32-lane warp plane reduction,
/// and `f16` cooperative matrix MMA is supported, dispatches the zero-preprocessing `16×64`
/// union-compressed WMMA kernel (4 warps = 128 threads, reusing `A` 4× across warps). Otherwise
/// falls back to a native low-precision scalar CSR `SDDMM` kernel with `f32` accumulation.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `trans_a`: Whether to transpose dense factor `a` (`op(A) = A` or `Aᵀ`).
/// - `trans_b`: Whether to transpose dense factor `b` (`op(B) = B` or `Bᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to the sampled product `(op(A) · op(B)) ⊙ spy(C)`.
/// - `a`: Left dense matrix operand in `f16` with `op(A)` of shape `m × k`.
/// - `b`: Right dense matrix operand in `f16` with `op(B)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing nonzero values of `c`.
/// - `c`: In-place sparse CSR matrix of shape `m × n` in `f32` defining the sampling pattern
///   `spy(C)` and receiving the updated values.
///
/// # Returns
///
/// `Ok(())` on success (returns immediately without launching a kernel if `c.nnz() == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`,
/// `op(B)`, and `c` are incompatible (`op(A)` must be `m × k`, `op(B)` must be `k × n`, and `c`
/// must be `m × n`).
///
/// # References
///
/// - Y. Wang, B. Feng, Z. Wang, G. Huang, and Y. Ding, "TC-GNN: Bridging Sparse GNN Computation
///   and Tensor Cores on GPUs," *USENIX ATC*, 2023.
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
#[allow(clippy::too_many_arguments)]
pub fn csr_sddmm_f16(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<f16>,
    b: &DenseMatrix<f16>,
    beta: f32,
    c: &mut CsrMatrix<f32>,
) -> Result<()> {
    let (m, _n, k) = validate_sddmm_dims(
        "csr_sddmm_f16",
        trans_a,
        trans_b,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if c.nnz() == 0 {
        return Ok(());
    }

    if k >= 16
        && c.is_sorted()
        && plane_reduction_dim(client) == Some(32)
        && supports_tensor_core(client, LowPrecision::F16)
    {
        launch_csr_sddmm_wmma::<f16, f16, f16>(
            client, trans_a, trans_b, alpha, a, b, beta, c, m, k, 16, 8,
        );
        return Ok(());
    }

    let (cc, cd) = launch_config_1d(m);
    unsafe {
        csr_sddmm_lowp_scalar_kernel::launch_unchecked::<f16, f16>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            c.row_ptr_arg(),
            c.col_ind_arg(),
            c.values_arg(),
            alpha,
            beta,
            m as u32,
            k as u32,
            a.ld() as u32,
            b.ld() as u32,
            matches!(trans_a, Transpose::Trans),
            matches!(trans_b, Transpose::Trans),
            beta == 0.0f32,
        );
    }
    Ok(())
}

/// Native `bf16` dense inputs / `f32` accumulation and sparse output Tensor Core CSR `SDDMM`:
/// `C_sparse ← α · (op(A) · op(B)) ⊙ spy(C) + β · C_sparse`.
///
/// Reads 2-byte `bf16` dense operands `A` and `B` directly into hardware Tensor Core fragments
/// (halving global memory bandwidth relative to `f32` while preserving the full `f32` exponent
/// range), accumulates inner products in `f32`, and updates only the nonzero entries present in
/// the CSR sparsity pattern `spy(C)`. When `k ≥ 16`, `c.is_sorted()`, the device exposes a
/// 32-lane warp plane reduction, and `bf16` cooperative matrix MMA is supported, dispatches the
/// zero-preprocessing `16×64` union-compressed WMMA kernel (4 warps = 128 threads, reusing `A`
/// 4× across warps). Otherwise falls back to a native low-precision scalar CSR `SDDMM` kernel
/// with `f32` accumulation.
///
/// # Parameters
///
/// - `client`: Active CubeCL compute client used to launch GPU kernels.
/// - `trans_a`: Whether to transpose dense factor `a` (`op(A) = A` or `Aᵀ`).
/// - `trans_b`: Whether to transpose dense factor `b` (`op(B) = B` or `Bᵀ`).
/// - `alpha`: Scalar multiplier `α` applied to the sampled product `(op(A) · op(B)) ⊙ spy(C)`.
/// - `a`: Left dense matrix operand in `bf16` with `op(A)` of shape `m × k`.
/// - `b`: Right dense matrix operand in `bf16` with `op(B)` of shape `k × n`.
/// - `beta`: Scalar multiplier `β` applied to existing nonzero values of `c`.
/// - `c`: In-place sparse CSR matrix of shape `m × n` in `f32` defining the sampling pattern
///   `spy(C)` and receiving the updated values.
///
/// # Returns
///
/// `Ok(())` on success (returns immediately without launching a kernel if `c.nnz() == 0`).
///
/// # Errors
///
/// Returns [`LibreSparseError::DimensionMismatch`] if the effective dimensions of `op(A)`,
/// `op(B)`, and `c` are incompatible (`op(A)` must be `m × k`, `op(B)` must be `k × n`, and `c`
/// must be `m × n`).
///
/// # References
///
/// - Y. Wang, B. Feng, Z. Wang, G. Huang, and Y. Ding, "TC-GNN: Bridging Sparse GNN Computation
///   and Tensor Cores on GPUs," *USENIX ATC*, 2023.
/// - S. Markidis, S. W. Der Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core
///   Programmability, Performance & Precision," *IEEE IPDPSW*, 2018.
#[allow(clippy::too_many_arguments)]
pub fn csr_sddmm_bf16(
    client: &Client,
    trans_a: Transpose,
    trans_b: Transpose,
    alpha: f32,
    a: &DenseMatrix<bf16>,
    b: &DenseMatrix<bf16>,
    beta: f32,
    c: &mut CsrMatrix<f32>,
) -> Result<()> {
    let (m, _n, k) = validate_sddmm_dims(
        "csr_sddmm_bf16",
        trans_a,
        trans_b,
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols(),
    )?;
    if c.nnz() == 0 {
        return Ok(());
    }

    if k >= 16
        && c.is_sorted()
        && plane_reduction_dim(client) == Some(32)
        && supports_tensor_core(client, LowPrecision::Bf16)
    {
        launch_csr_sddmm_wmma::<bf16, bf16, bf16>(
            client, trans_a, trans_b, alpha, a, b, beta, c, m, k, 16, 8,
        );
        return Ok(());
    }

    let (cc, cd) = launch_config_1d(m);
    unsafe {
        csr_sddmm_lowp_scalar_kernel::launch_unchecked::<bf16, bf16>(
            client,
            cc,
            cd,
            a.as_array_arg(),
            b.as_array_arg(),
            c.row_ptr_arg(),
            c.col_ind_arg(),
            c.values_arg(),
            alpha,
            beta,
            m as u32,
            k as u32,
            a.ld() as u32,
            b.ld() as u32,
            matches!(trans_a, Transpose::Trans),
            matches!(trans_b, Transpose::Trans),
            beta == 0.0f32,
        );
    }
    Ok(())
}

// ============================================================================
// Low-Precision Mixed-Precision Iterative Refinement (f16/bf16/tf32 -> f32/f64)
// ============================================================================

/// Outer iterative refinement strategy for low-precision mixed-precision linear solves.
///
/// Used inside [`LowPrecisionRefinementConfig`] to control how the low-precision factorization
/// (`f16`, `bf16`, or `tf32`) is refined back to working `f32` or `f64` accuracy in
/// [`mixed_precision_dense_cholesky_lowp_solve`], [`mixed_precision_dense_lu_lowp_solve`],
/// [`mixed_precision_sparse_cholesky_lowp_solve`], and [`mixed_precision_sparse_lu_lowp_solve`].
///
/// # References
///
/// - E. Carson and N. J. Higham, "Accelerating the Solution of Linear Systems by Iterative
///   Refinement in Three Precisions," *SIAM Journal on Scientific Computing*, 40(2):A817–A847,
///   2018.
/// - A. Haidar, S. Tomov, J. Dongarra, and N. J. Higham, "Harnessing GPU Tensor Cores for Fast
///   FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers," *SC18*, 2018.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefinementStrategy {
    /// Classical stationary iterative refinement (`x ← x + M⁻¹ r`).
    ///
    /// Applies a single low-precision triangular solve per outer step with minimal overhead, but
    /// requires the system to be well-conditioned (`κ(A) · u_low < 1`, roughly `κ(A) < 10³` for
    /// `f16`/`tf32` or `κ(A) < 10²` for `bf16`) to converge.
    Classical,
    /// Carson–Higham **GMRES-IR** (low-precision factor used as a right preconditioner inside
    /// working-precision Flexible GMRES).
    ///
    /// Substantially extends the solvable condition-number regime to `κ(A) ≲ u_low⁻²` (up to
    /// roughly `10⁶` for `f16`/`tf32` and `10⁴` for `bf16`) while keeping factorization cost in
    /// low precision. Recommended for general scientific and engineering problems.
    GmresIr,
}

/// Configuration for low-precision (`f16` / `bf16` / `tf32`) mixed-precision iterative refinement
/// to full `f32` or `f64` accuracy.
///
/// This configuration struct is used by [`mixed_precision_dense_cholesky_lowp_solve`],
/// [`mixed_precision_dense_lu_lowp_solve`], [`mixed_precision_sparse_cholesky_lowp_solve`], and
/// [`mixed_precision_sparse_lu_lowp_solve`] to pair Tensor-Core-accelerated low-precision
/// factorizations with working-precision residual evaluation, two-sided equilibration, and
/// Carson–Higham GMRES-IR (or classical IR) refinement. Common workloads include finite-element
/// stiffness solves, interior-point KKT systems, dense normal equations, and large-scale PDE
/// discretizations where factorization dominates total runtime.
///
/// # References
///
/// - E. Carson and N. J. Higham, "Accelerating the Solution of Linear Systems by Iterative
///   Refinement in Three Precisions," *SIAM Journal on Scientific Computing*, 40(2):A817–A847,
///   2018.
/// - A. Haidar, S. Tomov, J. Dongarra, and N. J. Higham, "Harnessing GPU Tensor Cores for Fast
///   FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers," *SC18*, 2018.
/// - N. J. Higham, S. Pranesh, and M. Zounon, "Squeezing a Matrix into Half Precision, with an
///   Application to Solving Linear Systems," *SIAM Journal on Scientific Computing*,
///   41(4):A2536–A2551, 2019.
#[derive(Debug, Clone, Copy)]
pub struct LowPrecisionRefinementConfig {
    /// Low-precision format used for the trailing-update factorization ([`LowPrecision::F16`],
    /// [`LowPrecision::Bf16`], or [`LowPrecision::Tf32`]).
    pub precision: LowPrecision,
    /// Outer iterative refinement driver ([`RefinementStrategy::GmresIr`] is recommended for
    /// `f16`/`bf16` and moderately ill-conditioned systems).
    pub strategy: RefinementStrategy,
    /// Whether to apply two-sided equilibration before casting the matrix into `precision`.
    ///
    /// Uses symmetric diagonal scaling (`D A D`) for SPD Cholesky solves and row/column
    /// infinity-norm scaling (`D_r A D_c`) for general LU solves to keep entries inside the
    /// finite dynamic range of `f16` (`≈ 6.55e4`) and prevent overflow or underflow.
    pub equilibrate: bool,
    /// Maximum number of outer refinement iterations (for [`RefinementStrategy::Classical`]) or
    /// total Flexible GMRES iterations (for [`RefinementStrategy::GmresIr`]).
    pub max_iters: usize,
    /// Krylov subspace restart dimension `m` used when `strategy == RefinementStrategy::GmresIr`.
    pub gmres_restart: usize,
    /// Target relative residual tolerance `‖b - A x‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
    pub rtol: f64,
    /// Absolute residual norm tolerance floor `atol` in `‖b - A x‖₂ ≤ max(atol, rtol · ‖b‖₂)`.
    pub atol: f64,
}

impl LowPrecisionRefinementConfig {
    /// Creates a recommended configuration for refining a `precision` factorization to full `f64`
    /// working accuracy.
    ///
    /// Selects Carson–Higham [`RefinementStrategy::GmresIr`], enables two-sided equilibration,
    /// sets `rtol = 1e-12`, `atol = 0.0`, `max_iters = 40`, and `gmres_restart = 20`.
    ///
    /// # Parameters
    ///
    /// - `precision`: Low-precision Tensor Core format used for the underlying factorization.
    ///
    /// # Returns
    ///
    /// A [`LowPrecisionRefinementConfig`] tuned for double-precision (`f64`) target accuracy.
    ///
    /// # References
    ///
    /// - E. Carson and N. J. Higham, *SIAM J. Sci. Comput.*, 40(2):A817–A847, 2018.
    pub const fn for_f64(precision: LowPrecision) -> Self {
        Self {
            precision,
            strategy: RefinementStrategy::GmresIr,
            equilibrate: true,
            max_iters: 40,
            gmres_restart: 20,
            rtol: 1e-12,
            atol: 0.0,
        }
    }

    /// Creates a recommended configuration for refining a `precision` factorization to full `f32`
    /// working accuracy.
    ///
    /// Selects Carson–Higham [`RefinementStrategy::GmresIr`], enables two-sided equilibration,
    /// sets `rtol = 1e-6`, `atol = 0.0`, `max_iters = 30`, and `gmres_restart = 20`.
    ///
    /// # Parameters
    ///
    /// - `precision`: Low-precision Tensor Core format used for the underlying factorization.
    ///
    /// # Returns
    ///
    /// A [`LowPrecisionRefinementConfig`] tuned for single-precision (`f32`) target accuracy.
    ///
    /// # References
    ///
    /// - E. Carson and N. J. Higham, *SIAM J. Sci. Comput.*, 40(2):A817–A847, 2018.
    pub const fn for_f32(precision: LowPrecision) -> Self {
        Self {
            precision,
            strategy: RefinementStrategy::GmresIr,
            equilibrate: true,
            max_iters: 30,
            gmres_restart: 20,
            rtol: 1e-6,
            atol: 0.0,
        }
    }
}

impl Default for LowPrecisionRefinementConfig {
    fn default() -> Self {
        Self::for_f64(LowPrecision::Tf32)
    }
}

impl From<LowPrecisionRefinementConfig> for RefinementConfig {
    fn from(c: LowPrecisionRefinementConfig) -> Self {
        Self {
            max_iters: c.max_iters,
            rtol: c.rtol,
            atol: c.atol,
        }
    }
}

// --- Equilibration & Mixed-Precision Helper Kernels ---

#[cube(launch_unchecked)]
fn dense_spd_inv_sqrt_diag_kernel<F: Float + CubeElement>(
    a: &[F],
    d: &mut [F],
    n_u32: u32,
    ld_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    while i < n {
        let diag = a[i + i * ld];
        d[i] = if diag > F::new(0.0_f32) {
            F::new(1.0_f32) / F::sqrt(diag)
        } else {
            F::new(1.0_f32)
        };
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn csr_spd_inv_sqrt_diag_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    d: &mut [F],
    n_u32: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let start = row_ptr[i] as usize;
        let end = row_ptr[i + 1usize] as usize;
        let mut diag = F::new(0.0_f32);
        let mut p = start;
        let mut found = false;
        while p < end && !found {
            if (col_ind[p] as usize) == i {
                diag = values[p];
                found = true;
            }
            p += 1usize;
        }
        d[i] = if diag > F::new(0.0_f32) {
            F::new(1.0_f32) / F::sqrt(diag)
        } else {
            F::new(1.0_f32)
        };
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_row_inf_scale_kernel<F: Float + CubeElement>(
    a: &[F],
    dr: &mut [F],
    n_u32: u32,
    ld_u32: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    while r < n {
        let mut mx = F::new(0.0_f32);
        let mut c = 0usize;
        while c < n {
            let v = F::abs(a[r + c * ld]);
            if v > mx {
                mx = v;
            }
            c += 1usize;
        }
        dr[r] = if mx > F::new(0.0_f32) {
            F::new(1.0_f32) / mx
        } else {
            F::new(1.0_f32)
        };
        r += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_col_inf_scale_after_row_kernel<F: Float + CubeElement>(
    a: &[F],
    dr: &[F],
    dc: &mut [F],
    n_u32: u32,
    ld_u32: u32,
) {
    let mut c = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let ld = ld_u32 as usize;
    while c < n {
        let mut mx = F::new(0.0_f32);
        let mut r = 0usize;
        while r < n {
            let v = F::abs(dr[r] * a[r + c * ld]);
            if v > mx {
                mx = v;
            }
            r += 1usize;
        }
        dc[c] = if mx > F::new(0.0_f32) {
            F::new(1.0_f32) / mx
        } else {
            F::new(1.0_f32)
        };
        c += stride;
    }
}

#[cube(launch_unchecked)]
fn dense_scale_cast_f32_kernel<F: Float + CubeElement>(
    src: &[F],
    dr: &[F],
    dc: &[F],
    dst: &mut [f32],
    n_u32: u32,
    src_ld_u32: u32,
    #[comptime] do_scale: bool,
    #[comptime] mode: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    let total = n * n;
    let sld = src_ld_u32 as usize;
    while idx < total {
        let r = idx % n;
        let c = idx / n;
        let v = src[r + c * sld];
        let scaled = if comptime!(do_scale) {
            f32::cast_from(dr[r] * v * dc[c])
        } else {
            f32::cast_from(v)
        };
        dst[idx] = quantize_f32_elem(scaled, mode);
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn csr_scale_cast_f32_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &[F],
    dr: &[F],
    dc: &[F],
    dst_vals: &mut [f32],
    n_u32: u32,
    #[comptime] do_scale: bool,
    #[comptime] mode: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while r < n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1usize] as usize;
        let s_r = if comptime!(do_scale) {
            dr[r]
        } else {
            F::new(1.0_f32)
        };
        let mut p = start;
        while p < end {
            let c = col_ind[p] as usize;
            let v = values[p];
            let scaled = if comptime!(do_scale) {
                f32::cast_from(s_r * v * dc[c])
            } else {
                f32::cast_from(v)
            };
            dst_vals[p] = quantize_f32_elem(scaled, mode);
            p += 1usize;
        }
        r += stride;
    }
}

#[cube(launch_unchecked)]
fn csr_row_inf_scale_kernel<F: Float + CubeElement>(
    row_ptr: &[i32],
    values: &[F],
    dr: &mut [F],
    n_u32: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while r < n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1usize] as usize;
        let mut mx = F::new(0.0_f32);
        let mut p = start;
        while p < end {
            let v = F::abs(values[p]);
            if v > mx {
                mx = v;
            }
            p += 1usize;
        }
        dr[r] = if mx > F::new(0.0_f32) {
            F::new(1.0_f32) / mx
        } else {
            F::new(1.0_f32)
        };
        r += stride;
    }
}

#[cube(launch_unchecked)]
fn csr_add_diag_shift_f32_kernel(
    row_ptr: &[i32],
    col_ind: &[i32],
    values: &mut [f32],
    shift: f32,
    n_u32: u32,
) {
    let mut r = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while r < n {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1usize] as usize;
        let mut p = start;
        let mut found = false;
        while p < end && !found {
            if (col_ind[p] as usize) == r {
                values[p] += shift;
                found = true;
            }
            p += 1usize;
        }
        r += stride;
    }
}

#[cube(launch_unchecked)]
fn vec_mul_cast_to_f32_kernel<F: Float + CubeElement>(
    src: &[F],
    scale: &[F],
    dst: &mut [f32],
    n_u32: u32,
    #[comptime] do_scale: bool,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let v = if comptime!(do_scale) {
            src[i] * scale[i]
        } else {
            src[i]
        };
        dst[i] = f32::cast_from(v);
        i += stride;
    }
}

#[cube(launch_unchecked)]
fn vec_unscale_from_f32_kernel<F: Float + CubeElement>(
    src: &[f32],
    scale: &[F],
    dst: &mut [F],
    n_u32: u32,
    #[comptime] do_scale: bool,
    #[comptime] add_inplace: bool,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n = n_u32 as usize;
    while i < n {
        let v = if comptime!(do_scale) {
            F::cast_from(src[i]) * scale[i]
        } else {
            F::cast_from(src[i])
        };
        if comptime!(add_inplace) {
            dst[i] += v;
        } else {
            dst[i] = v;
        }
        i += stride;
    }
}

/// Equilibrated low-precision direct preconditioner adapter for Carson–Higham GMRES-IR targeting
/// either `f32` or `f64` working precision.
struct EquilibratedLowpPrecond<'a, F: Float + CubeElement, SolveFn> {
    solve_f32: RefCell<SolveFn>,
    dr: Option<&'a DeviceVec<F>>,
    dc: Option<&'a DeviceVec<F>>,
    buf_f32: RefCell<DeviceVec<f32>>,
    out_f32: RefCell<DeviceVec<f32>>,
    n: usize,
}

impl<F, SolveFn> Preconditioner<F> for EquilibratedLowpPrecond<'_, F, SolveFn>
where
    F: Float + CubeElement + num_traits::Float,
    SolveFn: FnMut(&Client, &DeviceVec<f32>, &mut DeviceVec<f32>) -> Result<()>,
{
    fn apply(&self, client: &Client, r: &DeviceVec<F>, z: &mut DeviceVec<F>) -> Result<()> {
        let mut r32 = self.buf_f32.borrow_mut();
        let mut z32 = self.out_f32.borrow_mut();
        let (cc, cd) = launch_config_1d(self.n);
        if let Some(dr) = self.dr {
            unsafe {
                vec_mul_cast_to_f32_kernel::launch_unchecked::<F>(
                    client,
                    cc.clone(),
                    cd,
                    r.as_array_arg(),
                    dr.as_array_arg(),
                    r32.as_array_arg(),
                    self.n as u32,
                    true,
                );
            }
        } else {
            cast_vec_into(client, r, &mut r32)?;
        }
        (self.solve_f32.borrow_mut())(client, &r32, &mut z32)?;
        if let Some(dc) = self.dc {
            unsafe {
                vec_unscale_from_f32_kernel::launch_unchecked::<F>(
                    client,
                    cc,
                    cd,
                    z32.as_array_arg(),
                    dc.as_array_arg(),
                    z.as_array_arg(),
                    self.n as u32,
                    true,
                    false,
                );
            }
        } else {
            cast_vec_into(client, &z32, z)?;
        }
        Ok(())
    }
}

/// Shared driver executing either Classical IR or Carson–Higham GMRES-IR in working precision `F`
/// (`f32` or `f64`) given a pre-factored equilibrated low-precision solve closure.
#[allow(clippy::too_many_arguments)]
fn run_lowp_refinement<F, Op, SolveFn>(
    client: &Client,
    op: &Op,
    dr: Option<&DeviceVec<F>>,
    dc: Option<&DeviceVec<F>>,
    mut solve_f32: SolveFn,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &LowPrecisionRefinementConfig,
) -> Result<RefinementReport>
where
    F: Float + CubeElement + num_traits::Float,
    Op: crate::traits::LinearOperator<F> + ?Sized,
    SolveFn: FnMut(&Client, &DeviceVec<f32>, &mut DeviceVec<f32>) -> Result<()>,
{
    let n = op.nrows();
    let (cc, cd) = launch_config_1d(n);
    let mut r32 = DeviceVec::<f32>::uninit(client, n);
    let mut z32 = DeviceVec::<f32>::uninit(client, n);

    // 1. Seed x with the initial low-precision equilibrated solve.
    if let Some(dr_v) = dr {
        unsafe {
            vec_mul_cast_to_f32_kernel::launch_unchecked::<F>(
                client,
                cc.clone(),
                cd,
                b.as_array_arg(),
                dr_v.as_array_arg(),
                r32.as_array_arg(),
                n as u32,
                true,
            );
        }
    } else {
        cast_vec_into(client, b, &mut r32)?;
    }
    solve_f32(client, &r32, &mut z32)?;
    if let Some(dc_v) = dc {
        unsafe {
            vec_unscale_from_f32_kernel::launch_unchecked::<F>(
                client,
                cc.clone(),
                cd,
                z32.as_array_arg(),
                dc_v.as_array_arg(),
                x.as_array_arg(),
                n as u32,
                true,
                false,
            );
        }
    } else {
        cast_vec_into(client, &z32, x)?;
    }

    // Effective tolerance respects working-precision floor (e.g. f32 users passing default f64 config).
    let eps_floor = if TypeId::of::<F>() == TypeId::of::<f32>() {
        1e-7f64
    } else {
        1e-15f64
    };
    let eff_rtol = config.rtol.max(eps_floor);

    match config.strategy {
        RefinementStrategy::GmresIr => {
            let precond = EquilibratedLowpPrecond {
                solve_f32: RefCell::new(solve_f32),
                dr,
                dc,
                buf_f32: RefCell::new(r32),
                out_f32: RefCell::new(z32),
                n,
            };
            let gmres_cfg = GmresConfig {
                max_iters: config.max_iters.max(1),
                restart: config
                    .gmres_restart
                    .clamp(1, config.max_iters.max(1))
                    .min(n),
                rtol: eff_rtol,
                atol: config.atol,
                reorthogonalize: true,
            };
            let rep = fgmres_solve(client, op, &precond, b, x, &gmres_cfg)?;
            Ok(RefinementReport {
                iterations: rep.iterations,
                residual_norm: rep.residual_norm,
                relative_residual: rep.relative_residual,
                converged: rep.converged,
            })
        }
        RefinementStrategy::Classical => {
            let b_norm = nrm2(client, b)?.to_f64().unwrap_or(0.0);
            let tol = config.atol.max(eff_rtol * b_norm);
            let mut r = DeviceVec::<F>::uninit(client, n);
            let mut ax = DeviceVec::<F>::uninit(client, n);
            let mut last_resid = f64::INFINITY;
            for iter in 0..=config.max_iters {
                op.apply(client, x, &mut ax)?;
                r.copy_from(client, b)?;
                axpy(client, F::new(-1.0), &ax, &mut r)?;
                let r_norm = nrm2(client, &r)?.to_f64().unwrap_or(f64::INFINITY);
                last_resid = r_norm;
                if r_norm <= tol || iter == config.max_iters {
                    let rel = if b_norm > 0.0 {
                        r_norm / b_norm
                    } else {
                        r_norm
                    };
                    return Ok(RefinementReport {
                        iterations: iter,
                        residual_norm: r_norm,
                        relative_residual: rel,
                        converged: r_norm <= tol,
                    });
                }

                if let Some(dr_v) = dr {
                    unsafe {
                        vec_mul_cast_to_f32_kernel::launch_unchecked::<F>(
                            client,
                            cc.clone(),
                            cd,
                            r.as_array_arg(),
                            dr_v.as_array_arg(),
                            r32.as_array_arg(),
                            n as u32,
                            true,
                        );
                    }
                } else {
                    cast_vec_into(client, &r, &mut r32)?;
                }
                solve_f32(client, &r32, &mut z32)?;
                if let Some(dc_v) = dc {
                    unsafe {
                        vec_unscale_from_f32_kernel::launch_unchecked::<F>(
                            client,
                            cc.clone(),
                            cd,
                            z32.as_array_arg(),
                            dc_v.as_array_arg(),
                            x.as_array_arg(),
                            n as u32,
                            true,
                            true,
                        );
                    }
                } else {
                    let dummy = x.clone_device(client);
                    unsafe {
                        vec_unscale_from_f32_kernel::launch_unchecked::<F>(
                            client,
                            cc.clone(),
                            cd,
                            z32.as_array_arg(),
                            dummy.as_array_arg(),
                            x.as_array_arg(),
                            n as u32,
                            false,
                            true,
                        );
                    }
                }
            }
            let rel = if b_norm > 0.0 {
                last_resid / b_norm
            } else {
                last_resid
            };
            Ok(RefinementReport {
                iterations: config.max_iters,
                residual_norm: last_resid,
                relative_residual: rel,
                converged: false,
            })
        }
    }
}

/// Solve a dense symmetric positive definite (SPD) linear system `A x = b` in `f32` or `f64`
/// using a low-precision (`f16` / `bf16` / `tf32`) hardware Tensor Core Cholesky factorization
/// followed by Carson–Higham GMRES-IR (or classical iterative refinement) to full working
/// precision.
///
/// # Algorithm & Pipeline
/// 1. **Symmetric diagonal equilibration** (when `config.equilibrate` is `true`): computes
///    `D = diag(1 / sqrt(A_ii))` on device so `D A D` has unit diagonal and off-diagonal entries
///    bounded in `[-1, 1]`, preventing `f16` overflow/underflow while preserving symmetry and
///    positive definiteness.
/// 2. **Low-precision Tensor Core Cholesky with shift safeguard**: quantizes `D A D` to
///    `config.precision` and performs `O(n³ / 3)` blocked lower Cholesky factorization using
///    Tensor Core trailing SYRK/GEMM updates. If low-precision rounding perturbs tiny eigenvalues
///    non-positive, automatically retries with escalating Higham–Pranesh–Zounon diagonal shifts
///    `μ ∈ {0, 2 u_low, 16 u_low, 128 u_low}`.
/// 3. **Working-precision refinement**: uses the low-precision Cholesky factor as a preconditioner
///    inside [`RefinementStrategy::GmresIr`] (Flexible GMRES in working precision `F`) or
///    [`RefinementStrategy::Classical`] stationary IR, recovering full `f32` or `f64` accuracy
///    even for ill-conditioned systems or shifted preconditioners.
///
/// # References
/// - Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). *Harnessing GPU Tensor Cores for
///   Fast FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers*. SC18, 603–613.
/// - Carson, E., & Higham, N. J. (2018). *Accelerating the Solution of Linear Systems by Iterative
///   Refinement in Three Precisions*. SIAM J. Sci. Comput., 40(2), A817–A847.
/// - Higham, N. J., Pranesh, S., & Zounon, M. (2019). *Squeezing a Matrix into Half Precision,
///   with an Application to Solving Linear Systems*. SIAM J. Sci. Comput., 41(4), A2536–A2551.
/// - Markidis, S., Der Chien, S. W., Laure, E., Peng, I. B., & Vetter, J. S. (2018). *NVIDIA
///   Tensor Core Programmability, Performance & Precision*. IPDPSW 2018, 522–531.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing equilibration, Tensor Core Cholesky, and
///   refinement.
/// - `a`: Square `n × n` dense SPD matrix in working precision `F` (`f32` or `f64`, unmodified).
/// - `b`: Working-precision right-hand-side vector of length `n` (unmodified).
/// - `x`: Working-precision solution vector of length `n`. **Overwritten in-place** with the
///   refined solution.
/// - `config`: [`LowPrecisionRefinementConfig`] specifying low precision (`F16`/`Bf16`/`Tf32`),
///   refinement strategy, equilibration flag, tolerances, and iteration limits.
///
/// # Returns
/// A [`RefinementReport`] reporting iterations performed, final residual norms, and convergence
/// status.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `a` is not square (`a.nrows() != a.ncols()`), or
///   if `b.len() != n` or `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`]: if `n == 0`.
/// - [`LibreSparseError::NotPositiveDefinite`] / [`LibreSparseError::DeviceError`]: if Cholesky
///   factorization still fails after all diagonal-shift retries or a device operation fails.
pub fn mixed_precision_dense_cholesky_lowp_solve<F>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &LowPrecisionRefinementConfig,
) -> Result<RefinementReport>
where
    F: Float + CubeElement + num_traits::Float,
{
    crate::context::require_float_support::<F>(
        client,
        "mixed_precision_dense_cholesky_lowp_solve",
    )?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_dense_cholesky_lowp_solve (A must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_dense_cholesky_lowp_solve vector length",
            expected: n,
            actual: if b.len() != n { b.len() } else { x.len() },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(
            "mixed_precision_dense_cholesky_lowp_solve",
        ));
    }

    let (cc_n, cd_n) = launch_config_1d(n);
    let diag_scale = if config.equilibrate {
        let d = DeviceVec::<F>::uninit(client, n);
        unsafe {
            dense_spd_inv_sqrt_diag_kernel::launch_unchecked::<F>(
                client,
                cc_n,
                cd_n,
                a.as_array_arg(),
                d.as_array_arg(),
                n as u32,
                a.ld() as u32,
            );
        }
        Some(d)
    } else {
        None
    };

    let build_scaled_a = || {
        let out = DenseMatrix::<f32>::uninit(client, n, n);
        let (cc_nn, cd_nn) = launch_config_1d(n * n);
        let dummy = b;
        let d_arg = diag_scale
            .as_ref()
            .map_or_else(|| dummy.as_array_arg(), DeviceVec::as_array_arg);
        let d_arg2 = diag_scale
            .as_ref()
            .map_or_else(|| dummy.as_array_arg(), DeviceVec::as_array_arg);
        unsafe {
            dense_scale_cast_f32_kernel::launch_unchecked::<F>(
                client,
                cc_nn,
                cd_nn,
                a.as_array_arg(),
                d_arg,
                d_arg2,
                out.as_array_arg(),
                n as u32,
                a.ld() as u32,
                config.equilibrate,
                config.precision.mode_id(),
            );
        }
        out
    };

    // Attempt Tensor Core Cholesky; if low-precision quantization makes tiny eigenvalues <= 0,
    // retry with increasing Higham–Pranesh–Zounon diagonal shifts before GMRES-IR refinement.
    let shifts = [
        0.0f32,
        (2.0 * config.precision.eps()) as f32,
        (16.0 * config.precision.eps()) as f32,
        (128.0 * config.precision.eps()) as f32,
    ];
    let mut l_f32 = None;
    let mut last_err = None;
    for &mu in &shifts {
        let mut cand = build_scaled_a();
        if mu > 0.0f32 {
            crate::dense::dense_add_diagonal(client, &mut cand, mu, None)?;
        }
        let status = potrf_f32_with_lowp(client, &mut cand, Some(config.precision))?;
        match status.check(client) {
            Ok(()) => {
                l_f32 = Some(cand);
                break;
            }
            Err(e) => {
                last_err = Some(e);
            }
        }
    }
    let l_factor = match l_f32 {
        Some(f) => f,
        None => return Err(last_err.unwrap()),
    };

    let d_ref = diag_scale.as_ref();
    run_lowp_refinement(
        client,
        a,
        d_ref,
        d_ref,
        |c, rhs, sol| {
            sol.copy_from(c, rhs)?;
            potrs_vec(c, &l_factor, sol)
        },
        b,
        x,
        config,
    )
}

/// Solve a general square dense linear system `A x = b` in `f32` or `f64` using a low-precision
/// (`f16` / `bf16` / `tf32`) hardware Tensor Core LU factorization (`getrf` with partial pivoting)
/// followed by Carson–Higham GMRES-IR (or classical iterative refinement) to full working
/// precision.
///
/// # Algorithm & Pipeline
/// 1. **Two-sided row/column equilibration** (when `config.equilibrate` is `true`): computes row
///    infinity-norm scaling `D_r` followed by post-row-scaled column infinity-norm scaling `D_c`
///    on device so `D_r A D_c` is well-scaled inside the narrow dynamic range of `f16` (avoiding
///    overflow and underflow during panel elimination and Schur complement updates).
/// 2. **Low-precision Tensor Core LU factorization**: quantizes `D_r A D_c` to `config.precision`
///    and executes `O(2/3 n³)` blocked partial-pivoting LU factorization with Tensor Core trailing
///    GEMM updates (`f16`, `bf16`, or `tf32` inputs with `f32` accumulation).
/// 3. **Working-precision refinement**: refines `x` to full `f32` or `f64` accuracy using
///    [`RefinementStrategy::GmresIr`] (right-preconditioned Flexible GMRES, converging up to
///    `κ(A) ~ u_low⁻²`) or [`RefinementStrategy::Classical`] stationary IR, applying `D_r` and
///    `D_c` transparently around each low-precision triangular solve.
///
/// # References
/// - Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). *Harnessing GPU Tensor Cores for
///   Fast FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers*. SC18, 603–613.
/// - Carson, E., & Higham, N. J. (2018). *Accelerating the Solution of Linear Systems by Iterative
///   Refinement in Three Precisions*. SIAM J. Sci. Comput., 40(2), A817–A847.
/// - Markidis, S., Der Chien, S. W., Laure, E., Peng, I. B., & Vetter, J. S. (2018). *NVIDIA
///   Tensor Core Programmability, Performance & Precision*. IPDPSW 2018, 522–531.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing equilibration, Tensor Core LU, and
///   refinement.
/// - `a`: Square `n × n` dense coefficient matrix in working precision `F` (`f32` or `f64`,
///   unmodified).
/// - `b`: Working-precision right-hand-side vector of length `n` (unmodified).
/// - `x`: Working-precision solution vector of length `n`. **Overwritten in-place** with the
///   refined solution.
/// - `config`: [`LowPrecisionRefinementConfig`] specifying low precision (`F16`/`Bf16`/`Tf32`),
///   refinement strategy, equilibration flag, tolerances, and iteration limits.
///
/// # Returns
/// A [`RefinementReport`] summarizing iteration count, final residual norms, and convergence
/// status.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `a` is not square (`a.nrows() != a.ncols()`), or
///   if `b.len() != n` or `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`]: if `n == 0`.
/// - [`LibreSparseError::SingularMatrix`] / [`LibreSparseError::DeviceError`]: if the
///   low-precision LU factorization encounters a zero pivot or a device operation fails.
pub fn mixed_precision_dense_lu_lowp_solve<F>(
    client: &Client,
    a: &DenseMatrix<F>,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &LowPrecisionRefinementConfig,
) -> Result<RefinementReport>
where
    F: Float + CubeElement + num_traits::Float,
{
    crate::context::require_float_support::<F>(client, "mixed_precision_dense_lu_lowp_solve")?;
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_dense_lu_lowp_solve (A must be square)",
            expected: n,
            actual: a.ncols(),
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_dense_lu_lowp_solve vector length",
            expected: n,
            actual: if b.len() != n { b.len() } else { x.len() },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(
            "mixed_precision_dense_lu_lowp_solve",
        ));
    }

    let (cc_n, cd_n) = launch_config_1d(n);
    let (dr_opt, dc_opt) = if config.equilibrate {
        let dr = DeviceVec::<F>::uninit(client, n);
        let dc = DeviceVec::<F>::uninit(client, n);
        unsafe {
            dense_row_inf_scale_kernel::launch_unchecked::<F>(
                client,
                cc_n.clone(),
                cd_n,
                a.as_array_arg(),
                dr.as_array_arg(),
                n as u32,
                a.ld() as u32,
            );
            dense_col_inf_scale_after_row_kernel::launch_unchecked::<F>(
                client,
                cc_n,
                cd_n,
                a.as_array_arg(),
                dr.as_array_arg(),
                dc.as_array_arg(),
                n as u32,
                a.ld() as u32,
            );
        }
        (Some(dr), Some(dc))
    } else {
        (None, None)
    };

    let mut lu_f32 = DenseMatrix::<f32>::uninit(client, n, n);
    let (cc_nn, cd_nn) = launch_config_1d(n * n);
    let dr_arg = dr_opt
        .as_ref()
        .map_or_else(|| b.as_array_arg(), DeviceVec::as_array_arg);
    let dc_arg = dc_opt
        .as_ref()
        .map_or_else(|| b.as_array_arg(), DeviceVec::as_array_arg);
    unsafe {
        dense_scale_cast_f32_kernel::launch_unchecked::<F>(
            client,
            cc_nn,
            cd_nn,
            a.as_array_arg(),
            dr_arg,
            dc_arg,
            lu_f32.as_array_arg(),
            n as u32,
            a.ld() as u32,
            config.equilibrate,
            config.precision.mode_id(),
        );
    }

    let (pivots, status) = getrf_f32_with_lowp(client, &mut lu_f32, Some(config.precision))?;
    status.check(client)?;

    run_lowp_refinement(
        client,
        a,
        dr_opt.as_ref(),
        dc_opt.as_ref(),
        |c, rhs, sol| {
            sol.copy_from(c, rhs)?;
            getrs_vec(c, Transpose::NoTrans, &lu_f32, &pivots, sol)
        },
        b,
        x,
        config,
    )
}

/// Solve a sparse symmetric positive definite (SPD) linear system `A x = b` in `f32` or `f64`
/// by factoring `A` with a pre-analyzed [`SparseCholesky`] (`f32` factor storage) accelerated by
/// low-precision (`f16` / `bf16` / `tf32`) hardware Tensor Core supernode updates, then refining
/// `x` to full working precision via Carson–Higham GMRES-IR or classical iterative refinement.
///
/// # Algorithm & Pipeline
/// 1. **Symmetric diagonal equilibration** (when `config.equilibrate` is `true`): computes
///    `D = diag(1 / sqrt(A_ii))` on device so `D A D` has unit diagonal and entries bounded in
///    `[-1, 1]`, eliminating `f16` overflow/underflow while preserving symmetry and positive
///    definiteness.
/// 2. **Low-precision quantization & diagonal-shift safeguard**: quantizes `D A D` to
///    `config.precision` (reusing `a`'s CSR index buffers with zero copy), temporarily enables
///    Tensor Core low-precision frontal updates on `solver_f32`, and factors via
///    `solver_f32.factorize`. If low-precision rounding perturbs tiny eigenvalues non-positive,
///    automatically retries with escalating Higham–Pranesh–Zounon diagonal shifts
///    `μ ∈ {0, 2 u_low, 16 u_low, 128 u_low}` before restoring `solver_f32`'s previous
///    `low_precision` mode.
/// 3. **Working-precision refinement**: refines the solution in working precision `F` (`f32` or
///    `f64`) via [`RefinementStrategy::GmresIr`] or [`RefinementStrategy::Classical`], recovering
///    full working-precision residual accuracy even when a diagonal shift was applied to the
///    preconditioner factor.
///
/// # References
/// - Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). *Harnessing GPU Tensor Cores for
///   Fast FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers*. SC18, 603–613.
/// - Carson, E., & Higham, N. J. (2018). *Accelerating the Solution of Linear Systems by Iterative
///   Refinement in Three Precisions*. SIAM J. Sci. Comput., 40(2), A817–A847.
/// - Higham, N. J., Pranesh, S., & Zounon, M. (2019). *Squeezing a Matrix into Half Precision,
///   with an Application to Solving Linear Systems*. SIAM J. Sci. Comput., 41(4), A2536–A2551.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing equilibration, factorization, and refinement.
/// - `a`: Square `n × n` sparse SPD matrix in working precision `F` (`f32` or `f64`).
/// - `solver_f32`: Pre-analyzed [`SparseCholesky`] solver (`SparseCholesky<R, f32>`) matching `a`'s
///   sparsity pattern and dimension `n`. Its numeric factors are updated in-place; its previous
///   `low_precision` mode is restored before returning.
/// - `b`: Working-precision right-hand-side vector of length `n` (unmodified).
/// - `x`: Working-precision solution vector of length `n`. **Overwritten in-place** with the
///   refined solution.
/// - `config`: [`LowPrecisionRefinementConfig`] specifying the low-precision format, refinement
///   strategy, equilibration flag, tolerances, and iteration limits.
///
/// # Returns
/// A [`RefinementReport`] reporting iterations performed, final residual norms, and convergence
/// status.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `a` is not square, `solver_f32.dim() != n`, or
///   `b.len() != n` / `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`]: if `n == 0`.
/// - [`LibreSparseError::NotPositiveDefinite`] / [`LibreSparseError::DeviceError`]: propagated if
///   Cholesky factorization still fails after all diagonal-shift retries or if a device operation
///   fails.
pub fn mixed_precision_sparse_cholesky_lowp_solve<F>(
    client: &Client,
    a: &CsrMatrix<F>,
    solver_f32: &mut SparseCholesky<f32>,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &LowPrecisionRefinementConfig,
) -> Result<RefinementReport>
where
    F: Float + CubeElement + num_traits::Float,
{
    crate::context::require_float_support::<F>(
        client,
        "mixed_precision_sparse_cholesky_lowp_solve",
    )?;
    let n = a.nrows();
    if a.ncols() != n || solver_f32.dim() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_sparse_cholesky_lowp_solve",
            expected: n,
            actual: if a.ncols() != n {
                a.ncols()
            } else {
                solver_f32.dim()
            },
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_sparse_cholesky_lowp_solve vector length",
            expected: n,
            actual: if b.len() != n { b.len() } else { x.len() },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(
            "mixed_precision_sparse_cholesky_lowp_solve",
        ));
    }

    let (cc_n, cd_n) = launch_config_1d(n);
    let diag_scale = if config.equilibrate {
        let d = DeviceVec::<F>::uninit(client, n);
        unsafe {
            csr_spd_inv_sqrt_diag_kernel::launch_unchecked::<F>(
                client,
                cc_n.clone(),
                cd_n,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                d.as_array_arg(),
                n as u32,
            );
        }
        Some(d)
    } else {
        None
    };

    let build_scaled_csr = || {
        let vals_handle = client.empty(a.nnz().max(1) * core::mem::size_of::<f32>());
        let d_arg = diag_scale
            .as_ref()
            .map_or_else(|| b.as_array_arg(), DeviceVec::as_array_arg);
        let d_arg2 = diag_scale
            .as_ref()
            .map_or_else(|| b.as_array_arg(), DeviceVec::as_array_arg);
        unsafe {
            csr_scale_cast_f32_kernel::launch_unchecked::<F>(
                client,
                cc_n.clone(),
                cd_n,
                a.row_ptr_arg(),
                a.col_ind_arg(),
                a.values_arg(),
                d_arg,
                d_arg2,
                BufferArg::from_raw_parts(vals_handle.clone(), a.nnz().max(1)),
                n as u32,
                config.equilibrate,
                config.precision.mode_id(),
            );
        }
        CsrMatrix::from_raw_parts_with_meta(
            n,
            n,
            a.nnz(),
            a.pattern_id(),
            a.is_sorted(),
            a.row_ptr_handle().clone(),
            a.col_ind_handle().clone(),
            vals_handle,
        )
    };

    let prev_lowp = solver_f32.low_precision();
    solver_f32.set_low_precision(Some(config.precision));

    let shifts = [
        0.0f32,
        (2.0 * config.precision.eps()) as f32,
        (16.0 * config.precision.eps()) as f32,
        (128.0 * config.precision.eps()) as f32,
    ];
    let mut fact_ok = false;
    let mut last_err = None;
    for &mu in &shifts {
        let cand = build_scaled_csr();
        if mu > 0.0f32 {
            unsafe {
                csr_add_diag_shift_f32_kernel::launch_unchecked(
                    client,
                    cc_n.clone(),
                    cd_n,
                    cand.row_ptr_arg(),
                    cand.col_ind_arg(),
                    cand.values_arg(),
                    mu,
                    n as u32,
                );
            }
        }
        match solver_f32.factorize(client, &cand) {
            Ok(()) => {
                fact_ok = true;
                break;
            }
            Err(e) => {
                last_err = Some(e);
            }
        }
    }
    solver_f32.set_low_precision(prev_lowp);
    if !fact_ok {
        return Err(last_err.unwrap());
    }

    let d_ref = diag_scale.as_ref();
    run_lowp_refinement(
        client,
        a,
        d_ref,
        d_ref,
        |c, rhs, sol| solver_f32.solve(c, rhs, sol),
        b,
        x,
        config,
    )
}

/// Solve a general unsymmetric sparse linear system `A x = b` in `f32` or `f64` by factoring `A`
/// with a pre-analyzed [`SparseLu`] (`f32` factor storage) accelerated by low-precision
/// (`f16` / `bf16` / `tf32`) hardware Tensor Core supernode updates, then refining `x` to full
/// working precision via Carson–Higham GMRES-IR or classical iterative refinement.
///
/// # Algorithm & Pipeline
/// 1. **Row equilibration** (when `config.equilibrate` is `true`): computes row infinity-norm
///    scaling factors `D_r` (`D_r[i] = 1 / max_j |A[i, j]|`) on device so every row of `D_r A` has
///    unit infinity norm—preventing `f16` overflow and underflow during factorization.
/// 2. **Low-precision quantization & Tensor Core sparse LU**: casts the scaled values to exact
///    `config.precision` bits (reusing `a`'s CSR sparsity pattern with zero index copy), enables
///    Tensor Core low-precision frontal GEMM updates on `solver_f32` temporarily, runs
///    `solver_f32.factorize`, and restores `solver_f32`'s previous low-precision setting.
/// 3. **Working-precision refinement**: runs [`RefinementStrategy::GmresIr`] (right-preconditioned
///    Flexible GMRES in working precision `F`) or [`RefinementStrategy::Classical`] stationary IR
///    using the low-precision sparse LU factors as the inner solve, recovering full `f32` or `f64`
///    residual accuracy (`‖b - A x‖_2 <= max(atol, rtol * ‖b‖_2)`).
///
/// # References
/// - Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). *Harnessing GPU Tensor Cores for
///   Fast FP16 Arithmetic to Speed up Mixed-Precision Iterative Refinement Solvers*. SC18, 603–613.
/// - Carson, E., & Higham, N. J. (2018). *Accelerating the Solution of Linear Systems by Iterative
///   Refinement in Three Precisions*. SIAM J. Sci. Comput., 40(2), A817–A847.
/// - Markidis, S., Der Chien, S. W., Laure, E., Peng, I. B., & Vetter, J. S. (2018). *NVIDIA
///   Tensor Core Programmability, Performance & Precision*. IPDPSW 2018, 522–531.
///
/// # Parameters
/// - `client`: Active CubeCL compute client executing equilibration, factorization, and refinement.
/// - `a`: Square `n × n` unsymmetric sparse coefficient matrix in working precision `F` (`f32` or
///   `f64`).
/// - `solver_f32`: Pre-analyzed [`SparseLu`] solver (`SparseLu<R, f32>`) matching `a`'s sparsity
///   pattern and dimension `n`. Its numeric factors are updated in-place; its previous
///   `low_precision` mode is restored before returning.
/// - `b`: Working-precision right-hand-side vector of length `n` (unmodified).
/// - `x`: Working-precision solution vector of length `n`. **Overwritten in-place** with the
///   refined solution.
/// - `config`: [`LowPrecisionRefinementConfig`] specifying the low-precision format, refinement
///   strategy, equilibration flag, tolerances, and iteration limits.
///
/// # Returns
/// A [`RefinementReport`] summarizing iteration count, final residual norms, and convergence
/// status.
///
/// # Errors
/// - [`LibreSparseError::DimensionMismatch`]: if `a` is not square, `solver_f32.dim() != n`, or
///   `b.len() != n` / `x.len() != n`.
/// - [`LibreSparseError::EmptyInput`]: if `n == 0`.
/// - [`LibreSparseError::SingularMatrix`] / [`LibreSparseError::DeviceError`]: propagated if the
///   low-precision sparse LU factorization encounters a singular pivot or a device operation fails.
pub fn mixed_precision_sparse_lu_lowp_solve<F>(
    client: &Client,
    a: &CsrMatrix<F>,
    solver_f32: &mut SparseLu<f32>,
    b: &DeviceVec<F>,
    x: &mut DeviceVec<F>,
    config: &LowPrecisionRefinementConfig,
) -> Result<RefinementReport>
where
    F: Float + CubeElement + num_traits::Float,
{
    crate::context::require_float_support::<F>(client, "mixed_precision_sparse_lu_lowp_solve")?;
    let n = a.nrows();
    if a.ncols() != n || solver_f32.dim() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_sparse_lu_lowp_solve",
            expected: n,
            actual: if a.ncols() != n {
                a.ncols()
            } else {
                solver_f32.dim()
            },
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LibreSparseError::DimensionMismatch {
            context: "mixed_precision_sparse_lu_lowp_solve vector length",
            expected: n,
            actual: if b.len() != n { b.len() } else { x.len() },
        });
    }
    if n == 0 {
        return Err(LibreSparseError::EmptyInput(
            "mixed_precision_sparse_lu_lowp_solve",
        ));
    }

    let (cc_n, cd_n) = launch_config_1d(n);
    let dr_opt = if config.equilibrate {
        let dr = DeviceVec::<F>::uninit(client, n);
        unsafe {
            csr_row_inf_scale_kernel::launch_unchecked::<F>(
                client,
                cc_n.clone(),
                cd_n,
                a.row_ptr_arg(),
                a.values_arg(),
                dr.as_array_arg(),
                n as u32,
            );
        }
        Some(dr)
    } else {
        None
    };

    let ones = DeviceVec::<F>::fill(client, n, F::new(1.0));
    let vals_handle = client.empty(a.nnz().max(1) * core::mem::size_of::<f32>());
    let dr_arg = dr_opt
        .as_ref()
        .map_or_else(|| ones.as_array_arg(), DeviceVec::as_array_arg);
    unsafe {
        csr_scale_cast_f32_kernel::launch_unchecked::<F>(
            client,
            cc_n,
            cd_n,
            a.row_ptr_arg(),
            a.col_ind_arg(),
            a.values_arg(),
            dr_arg,
            ones.as_array_arg(),
            BufferArg::from_raw_parts(vals_handle.clone(), a.nnz().max(1)),
            n as u32,
            config.equilibrate,
            config.precision.mode_id(),
        );
    }
    let a_lowp = CsrMatrix::from_raw_parts_with_meta(
        n,
        n,
        a.nnz(),
        a.pattern_id(),
        a.is_sorted(),
        a.row_ptr_handle().clone(),
        a.col_ind_handle().clone(),
        vals_handle,
    );

    let prev_lowp = solver_f32.low_precision();
    solver_f32.set_low_precision(Some(config.precision));
    let fact_res = solver_f32.factorize(client, &a_lowp);
    solver_f32.set_low_precision(prev_lowp);
    fact_res?;

    run_lowp_refinement(
        client,
        a,
        dr_opt.as_ref(),
        None,
        |c, rhs, sol| solver_f32.solve(c, rhs, sol),
        b,
        x,
        config,
    )
}
