# Complex Arithmetic

`libresparse` provides first-class `Complex<f32>` (`Complex32`) and `Complex<f64>` (`Complex64`) linear algebra using a **split Structure-of-Arrays (SoA)** layout (`re` and `im` device arrays). This enables 128-bit coalesced vector loads across CUDA, Vulkan SPIR-V, and WebGPU/WGSL and delivers up to **1.51×** higher throughput than `cuBLAS Zgemm` and **2.69×** vs `cuSPARSE` complex SpMM.

## Containers & Descriptors

- `ComplexDeviceVec<R, F>`, `ComplexDenseMatrix<R, F>`
- `ComplexCsrMatrix<R, F>`, `ComplexCsrMatrix64<R, F>`, `ComplexCscMatrix<R, F>`, `ComplexBsrMatrix<R, F>`
- `ComplexOp` (`NoTrans`, `Trans`, `ConjTrans`), `ComplexSymmetry` (`Hermitian`, `Symmetric`)

## Complex BLAS & Sparse Algebra

- **BLAS L1/L2/L3**: `zscal`, `zdscal`, `zconj`, `zaxpy`, `zaxpby`, `zdotc`, `zdotu`, `znrm2`, `ziamax`, `zgemv`, `ztrsv`, `zgemm`, `zherk`, `zsyrk`, `ztrsm`.
  - `zgemm` (`4096²` `f64`) reaches **967.5 GFLOP/s** CUDA & **967.1 GFLOP/s** Vulkan SPIR-V (**1.51×** vs `cuBLAS Zgemm`).
  - `cgemm` (`4096²` `f32`) hits **27.23 TFLOP/s** CUDA (**1.49×**) and **23.96 TFLOP/s** WebGPU/WGSL (**1.31×** vs `cuBLAS Cgemm`).
- **Sparse**: `zcsr_spmv`, `zcsr_spmv_op`, `zcsr_spmm`, `zcsr_sptrsv`, `zcsr_spsm`, `zcsr_sddmm`, `zcsr_transpose`, `zcsr_geam`, `zcsr_spgemm`, `zcoo_to_csr`, `zbsr_spmv`, `zbsr_spmm`, `zcsc_spmv`, `zcsc_spmm`, plus full `i64` variants (`zcsr_spmv_i64`, `zcsr_spmm_i64`, `zcsr_sptrsv_i64`, `zcsr_spsm_i64`).

## Complex Dense Direct & Spectral

- **Direct**: `zpotrf`/`zpotrs` (`ComplexDenseCholesky`), `zgetrf`/`zgetrs` (`ComplexDenseLu`, **1.20×** vs `cuSOLVER Zgetrf` at `4096²`), `zgeqrf`/`zunmqr` (`ComplexDenseQr`).
- **Spectral**: Hermitian standard & generalized eigensolvers (`zheevd`, `zhegvd`) and thin/full complex SVD (`zgesvd`, **1.45×** vs `cuSOLVER Zgesvd` at `1024²`).

## Complex Sparse Direct & Krylov

- **Direct**: `ComplexSparseCholesky`, `ComplexSparseLdlt` (both Hermitian $L D L^H$ and complex-symmetric $L D L^T$), `ComplexSparseLu`, `ComplexSparseQr` (plus 64-bit `ComplexSparse*64`), and complex banded `zgtsv2` / `zgpsv_strided_batch`.
- **Krylov**: `zpcg_solve`, `zgmres_solve`, `zbicgstab_solve`, `zminres_solve`, plus complex-symmetric Helmholtz/electromagnetics solvers `zcocg_solve` (COCG) and `zcsym_solve` (CSYM), with `ComplexJacobiPreconditioner`, `ComplexIc0Preconditioner`, and `ComplexIlu0Preconditioner`.
