# Dense, Batched & Tensor Core Solvers

`libresparse` provides full GPU BLAS-1/2/3, LAPACK dense direct factorizations, rank updates, strided- and variable-size batched kernels, mixed-precision iterative refinement, and low-precision Tensor Core acceleration.

## BLAS Level-1 / Level-2 / Level-3

- **Level-1**: `scal`, `axpy`, `axpby`, `dot`, `nrm2`, `inf_norm`, `iamax` (out-of-L2 streaming bandwidth up to **516 GB/s** on CUDA and **451 GB/s** on Vulkan SPIR-V).
- **Level-2**: `gemv`, `trsv` (strided-view aware via `DenseView` / `DenseViewMut`).
- **Level-3**: `gemm`, `syrk`, `trsm`, plus submatrix views (`gemm_view`, `syrk_view`, `trsm_view`).
  - `f64` `gemm` (`8192²`) reaches **727.5 GFLOP/s** on CUDA and **728.2 GFLOP/s** on Vulkan SPIR-V (**1.14×** faster than native `cuBLAS`).
  - Strict IEEE `f32` `gemm` (`4096²`) reaches **22.4 TFLOP/s** CUDA, **22.1 TFLOP/s** Vulkan SPIR-V, and **20.0 TFLOP/s** WebGPU/WGSL.

## Dense Direct Factorizations & Least Squares

| Solver | Routines | Notes |
|---|---|---|
| **Cholesky (SPD)** | `DenseCholesky`, `potrf`, `potrs`, `potrs_vec`, `potrf_uplo` | Lower & Upper; `n=8192 f32` beats `cuSOLVER` by **1.29×** (WGSL **1.16×**) |
| **LU (Partial Pivoting)** | `DenseLu`, `getrf`, `getrs`, `lu_solve`, `lu_solve_mat` | Multi-CTA CALU; `n=8192 f64` beats `cuSOLVER` by **1.11×** |
| **Symmetric Indefinite** | `DenseLdlt`, `sytrf`, `sytrs`, `sytrf_solve` | Blocked Bunch–Kaufman with inertia; **1.39×–4.48×** vs `cuSOLVER` |
| **Householder QR** | `geqrf`, `ormqr`, `qr_solve`, `qr_solve_mat` | Blocked WY representation + multi-CTA TSQR |
| **Rank-Revealing LSQ** | `geqp3`, `qr_pivoted_solve`, `gelsd`, `gelsd_mat` | Column-pivoted QR & divide-and-conquer SVD least squares (**1.71×–1.96×** vs `cuSOLVER`) |
| **Low-Rank Updates** | `cholupdate`, `cholupdate_rank_k`, `qrupdate_rank1`, `qr_insert_col`, `qr_delete_col`, `qr_append_row`, `qr_delete_row` | **8.7×–33.2×** faster than full refactorization |

## Strided & Variable-Size Batched Operations

Designed for bundle adjustment, finite-element assembly, and batched control:

- **Strided-Batched (`BatchedDenseMatrix`)**: `gemm_strided_batched`, `syrk_strided_batched`, `potrf_strided_batched`, `trsm_strided_batched`, `potrs_strided_batched`, `getrf_strided_batched`, `getrs_strided_batched`, `geqrf_strided_batched`, `ormqr_strided_batched`, `qr_solve_strided_batched`, `syevd_strided_batched`, `gesvd_strided_batched`.
  - At bundle-adjustment scale (`65,536 × 6×6` `f64`), achieves **8.19×** (`gemm`) and **7.27×** (`potrf`) speedups over native `cuBLAS`/`cuSOLVER`.
- **Variable-Size Batched (`VariableBatchedMatrix`)**: `gemm_vbatched`, `trsm_vbatched`, `potrf_vbatched`, `potrs_vbatched`, `getrf_vbatched`, `getrs_vbatched`, `geqrf_vbatched`, `ormqr_vbatched`, `qr_solve_vbatched`.

## Tensor Cores (`f16` / `bf16` / `tf32`) & Mixed-Precision Refinement

```rust
use libresparse::prelude::*;

fn tensor_core_example(
    ctx: &GpuContext,
    a: &DenseMatrix<f32>,
    b: &DenseMatrix<f32>,
    c: &mut DenseMatrix<f32>,
) -> libresparse::Result<()> {
    let caps = tensor_core_capabilities(ctx);
    println!("Tensor Core CMMA: {caps:?}");

    // Mixed-precision GEMM using f16 Tensor Core inputs + f32 accumulation
    gemm_mixed(ctx, Transpose::NoTrans, Transpose::NoTrans, 1.0, a, b, 0.0, c, LowPrecision::F16)?;
    Ok(())
}
```

- Native half-precision `gemm_bf16` / `gemm_f16_out_f16` / `gemm_f16` hits **80.29 TFLOP/s** on RTX 4090 Laptop (SM 8.9 CUDA, **3.35×** vs `f32`) and **49.27 TFLOP/s** on Vulkan SPIR-V via `VK_KHR_cooperative_matrix` (**2.13×** vs `f32`).
- Mixed-precision iterative refinement (`mixed_precision_dense_cholesky_solve`, `mixed_precision_dense_lu_solve`, `mixed_precision_dense_cholesky_lowp_solve`) delivers full `f64` accuracy ($\le 1.8 \times 10^{-13}$) up to **13.57× faster** than pure `f64` `cuSOLVER Dpotrf` (**13.09×** on Vulkan SPIR-V).

See [Dense, Batched & Tensor Core Benchmarks](/benchmarks/dense) for interactive charts.
