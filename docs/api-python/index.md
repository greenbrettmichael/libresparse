---
outline: [2, 3]
---

# Python API Reference

Complete reference generated directly from the PyO3 bindings (`python/src/*.rs`) and `libresparse/__init__.py`: **33** classes and **46** functions (**79** total public symbols in `__all__`).

> Looking for installation (`maturin`), SciPy / PyTorch / CuPy workflows, or quickstart recipes? See the [Python & Zero-Copy DLPack Guide](/bindings/python).

## Module Overview

libresparse: Portable GPU sparse and dense linear solvers with zero-copy DLPack v1.0 interop.

`libresparse` provides high-performance GPU-accelerated sparse and dense linear algebra
for Python, powered by a Rust + CubeCL backend targeting all five GPU flavors:

- **NVIDIA CUDA** (`libresparse-cuda`, `pip install "libresparse[cuda]"`)
- **AMD HIP / ROCm** (`libresparse-hip`, `pip install "libresparse[hip]"`)
- **Apple Metal** (`libresparse-metal`, `pip install "libresparse[metal]"`; default on macOS)
- **Vulkan SPIR-V** (`libresparse-spirv`, `pip install "libresparse[spirv]"`; default on Linux/Windows)
- **WebGPU / WGSL** (`libresparse-webgpu`, `pip install "libresparse[webgpu]"`)

Multiple backend flavor packages can be installed side-by-side without file conflicts.
Set `LIBRESPARSE_BACKEND` (e.g. `cuda`, `hip`, `metal`, `spirv`, or `webgpu`)
before importing `libresparse` to force a specific installed flavor.

**Execution Context & Precision Rules**

Create a `Context` before allocating GPU containers:

- `Context("auto")` selects the highest-priority compiled backend
  (CUDA → HIP/ROCm → Metal → Vulkan SPIR-V → WebGPU/WGSL).
- `"cuda"`, `"hip"`/`"rocm"`, and `"spirv"`/`"vulkan"`/`"wgpu-spirv"`
  support both `float32` and `float64` (`ctx.supports_f64 == True`).
- `"metal"`/`"metal-native"`/`"wgpu-msl"` and `"webgpu"`/`"wgpu"`
  support `float32` (`ctx.supports_f64 == False`).

**Core Functional Areas**

- **Backend Introspection**:
  `available_backends`, `active_flavor`, `installed_flavors`.
- **GPU Containers & Zero-Copy DLPack v1.0**:
  `Context`, `DeviceVec`, `DenseMatrix`, `from_dlpack` — interoperate with PyTorch,
  CuPy, JAX, and NumPy without host round-trips on CUDA.
- **Sparse Matrix Formats & SpBLAS**:
  `CsrMatrix` (SciPy `csr`/`csc`/`coo`/`bsr` interop, `spmv`, `spmm`,
  `sddmm_inplace`, `spsm`), `SellCsMatrix` (SELL-C-σ for high-bandwidth SpMV/SpMM),
  and `BlockedEllMatrix` (CUSPARSE Blocked-ELL for block-structured FEM/CFD systems).
- **Sparse Direct Solvers (Analyze-Once / Refactorize-Many)**:
  `SparseCholesky` (SPD, `P A Pᵀ = L Lᵀ`), `SparseLdlt` (symmetric indefinite,
  `P A Pᵀ = L D Lᵀ`), `SparseLu` (general nonsymmetric, `P A Q = L U`), and
  `SparseQr` (rectangular/least-squares, `A P = Q R`).
- **GPU Preconditioners & Iterative Krylov Solvers**:
  `Preconditioner` (`amg`, `schwarz`, `ilu0`, `ic0`, `jacobi`, `nystrom`),
  `SolveReport`, `pcg`, `gmres`, `bicgstab`, `minres`, `nystrom_pcg`.
- **Spectral, Randomized & Stochastic Matrix Algorithms**:
  `lobpcg`, `rsvd`, `nystrom_approx`, `interpolative_decomp`, `cur_decomp`,
  `hutchpp_trace`, `hutchpp_trace_fun`, `hutchpp_trace_expmv`, `xtrace`,
  `xtrace_diag`.
- **Tensor Decompositions**:
  `DenseTensor`, `hosvd`, `tucker_hooi`, `cp_als`, `tt_svd`, `tt_round`,
  `mttkrp`.
- **Nonlinear Solvers & Optimization**:
  `nlls_lm_solve`, `nlls_dogleg_solve`, `eval_robust_loss_and_weights`,
  `jfnk_solve`, `AndersonAccelerator`, `AdmmQpSolver`.
- **Hardware Tensor Core Mixed-Precision**:
  `tensor_core_capabilities`, `supports_tensor_core`, `gemm_mixed`,
  `csr_spmm_mixed`, `csr_sddmm_mixed`, `mixed_precision_*_lowp_solve`.
- **Multi-GPU & Distributed Linear Algebra**:
  `MultiGpuContext`, `MultiGpuSparseCholesky`, `MultiGpuSparseLdlt`,
  `MultiGpuSparseLu`, `mg_csr_spmv`, `mg_csr_spmm`, `mg_pcg_solve`,
  `mg_gmres_solve`, `mg_bicgstab_solve`.

**Examples**

```python
>>> import numpy as np
>>> import scipy.sparse as sp
>>> import libresparse as ls
>>> ctx = ls.Context("auto")
>>> A_sp = sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(100, 100), format="csr")
>>> A = ls.CsrMatrix.from_scipy(ctx, A_sp)
>>> b = ls.DeviceVec.from_numpy(ctx, np.ones(100, dtype=np.float64))
>>> M = ls.Preconditioner.amg(A)
>>> x, report = ls.pcg(A, b, precond=M, rtol=1e-10)
>>> assert report.converged
```

## DLPack v1.0 Zero-Copy Interoperability

DLPack v1.0 (`DLManagedTensorVersioned`) and legacy (`DLManagedTensor`) zero-copy GPU/CPU
tensor exchange for the `libresparse` Python bindings.

This module implements the standard C ABI defined by `dlpack/dlpack.h` (v1.0) so that
`libresparse` containers (`DeviceVec`, `DenseMatrix`) interoperate seamlessly with PyTorch,
CuPy, JAX, NumPy, and any other array library implementing the Python Array API DLPack
protocol.

### Protocol Overview

- **Export (`__dlpack__`)**:
  - On CUDA (`kDLCUDA = 2`), pins a `libresparse::CudaBufferView` inside the DLPack manager
    context and exposes its live `CUdeviceptr` directly with **zero copies** and automatic RAII
    unpinning when the consumer invokes the DLPack deleter (or when an unconsumed PyCapsule is
    garbage-collected).
  - On WGPU, or when `dl_device=(1, 0)` (`kDLCPU`) is explicitly requested by a CPU consumer
    such as NumPy, exports a `kDLCPU = 1` tensor backed by an owned Rust `Vec<f32>` or
    `Vec<f64>`.
  - Emits a DLPack v1.0 `"dltensor_versioned"` capsule when `max_version >= (1, 0)` and falls
    back to a legacy `"dltensor"` capsule otherwise.
- **Import (`from_dlpack`)**:
  - Accepts any Python object implementing `__dlpack__` (PyTorch CUDA/CPU tensors, CuPy, JAX,
    NumPy, or another `libresparse` `DeviceVec` / `DenseMatrix`) as well as raw DLPack
    `PyCapsule` objects.
  - Supports both DLPack v1.0 (`"dltensor_versioned"`) and legacy (`"dltensor"`) capsules and
    renames each capsule to `"used_dltensor_versioned"` / `"used_dltensor"` upon consumption per
    specification to prevent double-free bugs.
  - On CPU (`kDLCPU`), supports arbitrary 1D/2D strides and converts 2D tensors directly into
    column-major order for `DenseMatrix`.
  - On CUDA (`kDLCUDA`), validates C-contiguous or F-contiguous layout and copies GPU-to-GPU via
    `cuMemcpyDtoD_v2` (**zero host round-trip**) for 1D vectors and F-contiguous 2D matrices.

### References

- DLPack Specification v1.0: [https://dmlc.github.io/dlpack/latest/](https://dmlc.github.io/dlpack/latest/)
- Python Array API Standard — Data Interchange Mechanisms (`__dlpack__`, `__dlpack_device__`).

## Complete Symbol Index

| Symbol | Kind | Section |
| --- | --- | --- |
| [`active_flavor`](/api-python/core-and-solvers#active-flavor) | function | Execution Context & GPU Containers |
| [`AdmmQpReport`](/api-python/advanced-and-distributed#class-admmqpreport) | class | Nonlinear Solvers & Optimization |
| [`AdmmQpSolver`](/api-python/advanced-and-distributed#class-admmqpsolver) | class | Nonlinear Solvers & Optimization |
| [`AndersonAccelerator`](/api-python/advanced-and-distributed#class-andersonaccelerator) | class | Nonlinear Solvers & Optimization |
| [`AndersonReport`](/api-python/advanced-and-distributed#class-andersonreport) | class | Nonlinear Solvers & Optimization |
| [`available_backends`](/api-python/core-and-solvers#available-backends) | function | Execution Context & GPU Containers |
| [`bicgstab`](/api-python/core-and-solvers#bicgstab) | function | Iterative Krylov Solvers |
| [`BlockedEllMatrix`](/api-python/core-and-solvers#class-blockedellmatrix) | class | Sparse Matrix Formats |
| [`Context`](/api-python/core-and-solvers#class-context) | class | Execution Context & GPU Containers |
| [`cp_als`](/api-python/advanced-and-distributed#cp-als) | function | Tensor Decompositions |
| [`CpResult`](/api-python/advanced-and-distributed#class-cpresult) | class | Tensor Decompositions |
| [`csr_sddmm_mixed`](/api-python/advanced-and-distributed#csr-sddmm-mixed) | function | Tensor Cores & Mixed Precision |
| [`csr_spmm_mixed`](/api-python/advanced-and-distributed#csr-spmm-mixed) | function | Tensor Cores & Mixed Precision |
| [`CsrMatrix`](/api-python/core-and-solvers#class-csrmatrix) | class | Sparse Matrix Formats |
| [`cuda_device_count`](/api-python/advanced-and-distributed#cuda-device-count) | function | Multi-GPU & Distributed Linear Algebra |
| [`cuda_peer_matrix`](/api-python/advanced-and-distributed#cuda-peer-matrix) | function | Multi-GPU & Distributed Linear Algebra |
| [`cur_decomp`](/api-python/advanced-and-distributed#cur-decomp) | function | Spectral & Randomized Decompositions |
| [`CurResult`](/api-python/advanced-and-distributed#class-curresult) | class | Spectral & Randomized Decompositions |
| [`DenseMatrix`](/api-python/core-and-solvers#class-densematrix) | class | Execution Context & GPU Containers |
| [`DenseTensor`](/api-python/advanced-and-distributed#class-densetensor) | class | Tensor Decompositions |
| [`DeviceVec`](/api-python/core-and-solvers#class-devicevec) | class | Execution Context & GPU Containers |
| [`eval_robust_loss_and_weights`](/api-python/advanced-and-distributed#eval-robust-loss-and-weights) | function | Nonlinear Solvers & Optimization |
| [`from_dlpack`](/api-python/core-and-solvers#from-dlpack) | function | Execution Context & GPU Containers |
| [`gemm_mixed`](/api-python/advanced-and-distributed#gemm-mixed) | function | Tensor Cores & Mixed Precision |
| [`gmres`](/api-python/core-and-solvers#gmres) | function | Iterative Krylov Solvers |
| [`hosvd`](/api-python/advanced-and-distributed#hosvd) | function | Tensor Decompositions |
| [`hutchpp_trace`](/api-python/advanced-and-distributed#hutchpp-trace) | function | Stochastic Trace & Diagonal Estimation |
| [`hutchpp_trace_expmv`](/api-python/advanced-and-distributed#hutchpp-trace-expmv) | function | Stochastic Trace & Diagonal Estimation |
| [`hutchpp_trace_fun`](/api-python/advanced-and-distributed#hutchpp-trace-fun) | function | Stochastic Trace & Diagonal Estimation |
| [`IdResult`](/api-python/advanced-and-distributed#class-idresult) | class | Spectral & Randomized Decompositions |
| [`installed_flavors`](/api-python/core-and-solvers#installed-flavors) | function | Execution Context & GPU Containers |
| [`interpolative_decomp`](/api-python/advanced-and-distributed#interpolative-decomp) | function | Spectral & Randomized Decompositions |
| [`jfnk_solve`](/api-python/advanced-and-distributed#jfnk-solve) | function | Nonlinear Solvers & Optimization |
| [`JfnkReport`](/api-python/advanced-and-distributed#class-jfnkreport) | class | Nonlinear Solvers & Optimization |
| [`lobpcg`](/api-python/advanced-and-distributed#lobpcg) | function | Spectral & Randomized Decompositions |
| [`mg_bicgstab_solve`](/api-python/advanced-and-distributed#mg-bicgstab-solve) | function | Multi-GPU & Distributed Linear Algebra |
| [`mg_csr_spmm`](/api-python/advanced-and-distributed#mg-csr-spmm) | function | Multi-GPU & Distributed Linear Algebra |
| [`mg_csr_spmv`](/api-python/advanced-and-distributed#mg-csr-spmv) | function | Multi-GPU & Distributed Linear Algebra |
| [`mg_gmres_solve`](/api-python/advanced-and-distributed#mg-gmres-solve) | function | Multi-GPU & Distributed Linear Algebra |
| [`mg_pcg_solve`](/api-python/advanced-and-distributed#mg-pcg-solve) | function | Multi-GPU & Distributed Linear Algebra |
| [`minres`](/api-python/core-and-solvers#minres) | function | Iterative Krylov Solvers |
| [`mixed_precision_dense_cholesky_lowp_solve`](/api-python/advanced-and-distributed#mixed-precision-dense-cholesky-lowp-solve) | function | Tensor Cores & Mixed Precision |
| [`mixed_precision_dense_lu_lowp_solve`](/api-python/advanced-and-distributed#mixed-precision-dense-lu-lowp-solve) | function | Tensor Cores & Mixed Precision |
| [`mixed_precision_sparse_cholesky_lowp_solve`](/api-python/advanced-and-distributed#mixed-precision-sparse-cholesky-lowp-solve) | function | Tensor Cores & Mixed Precision |
| [`mixed_precision_sparse_lu_lowp_solve`](/api-python/advanced-and-distributed#mixed-precision-sparse-lu-lowp-solve) | function | Tensor Cores & Mixed Precision |
| [`mpi_is_available`](/api-python/advanced-and-distributed#mpi-is-available) | function | Multi-GPU & Distributed Linear Algebra |
| [`mttkrp`](/api-python/advanced-and-distributed#mttkrp) | function | Tensor Decompositions |
| [`MultiGpuContext`](/api-python/advanced-and-distributed#class-multigpucontext) | class | Multi-GPU & Distributed Linear Algebra |
| [`MultiGpuSparseCholesky`](/api-python/advanced-and-distributed#class-multigpusparsecholesky) | class | Multi-GPU & Distributed Linear Algebra |
| [`MultiGpuSparseLdlt`](/api-python/advanced-and-distributed#class-multigpusparseldlt) | class | Multi-GPU & Distributed Linear Algebra |
| [`MultiGpuSparseLu`](/api-python/advanced-and-distributed#class-multigpusparselu) | class | Multi-GPU & Distributed Linear Algebra |
| [`nlls_dogleg_solve`](/api-python/advanced-and-distributed#nlls-dogleg-solve) | function | Nonlinear Solvers & Optimization |
| [`nlls_lm_solve`](/api-python/advanced-and-distributed#nlls-lm-solve) | function | Nonlinear Solvers & Optimization |
| [`NllsReport`](/api-python/advanced-and-distributed#class-nllsreport) | class | Nonlinear Solvers & Optimization |
| [`nystrom_approx`](/api-python/advanced-and-distributed#nystrom-approx) | function | Spectral & Randomized Decompositions |
| [`nystrom_pcg`](/api-python/core-and-solvers#nystrom-pcg) | function | Iterative Krylov Solvers |
| [`NystromResult`](/api-python/advanced-and-distributed#class-nystromresult) | class | Spectral & Randomized Decompositions |
| [`pcg`](/api-python/core-and-solvers#pcg) | function | Iterative Krylov Solvers |
| [`Preconditioner`](/api-python/core-and-solvers#class-preconditioner) | class | GPU Preconditioners |
| [`RefinementReport`](/api-python/advanced-and-distributed#class-refinementreport) | class | Tensor Cores & Mixed Precision |
| [`rsvd`](/api-python/advanced-and-distributed#rsvd) | function | Spectral & Randomized Decompositions |
| [`SellCsMatrix`](/api-python/core-and-solvers#class-sellcsmatrix) | class | Sparse Matrix Formats |
| [`SolveReport`](/api-python/core-and-solvers#class-solvereport) | class | Iterative Krylov Solvers |
| [`SparseCholesky`](/api-python/core-and-solvers#class-sparsecholesky) | class | Sparse Direct Solvers |
| [`SparseLdlt`](/api-python/core-and-solvers#class-sparseldlt) | class | Sparse Direct Solvers |
| [`SparseLu`](/api-python/core-and-solvers#class-sparselu) | class | Sparse Direct Solvers |
| [`SparseQr`](/api-python/core-and-solvers#class-sparseqr) | class | Sparse Direct Solvers |
| [`supports_tensor_core`](/api-python/advanced-and-distributed#supports-tensor-core) | function | Tensor Cores & Mixed Precision |
| [`tensor_core_capabilities`](/api-python/advanced-and-distributed#tensor-core-capabilities) | function | Tensor Cores & Mixed Precision |
| [`TensorCoreCapabilities`](/api-python/advanced-and-distributed#class-tensorcorecapabilities) | class | Tensor Cores & Mixed Precision |
| [`TraceResult`](/api-python/advanced-and-distributed#class-traceresult) | class | Stochastic Trace & Diagonal Estimation |
| [`tt_round`](/api-python/advanced-and-distributed#tt-round) | function | Tensor Decompositions |
| [`tt_svd`](/api-python/advanced-and-distributed#tt-svd) | function | Tensor Decompositions |
| [`TtResult`](/api-python/advanced-and-distributed#class-ttresult) | class | Tensor Decompositions |
| [`tucker_hooi`](/api-python/advanced-and-distributed#tucker-hooi) | function | Tensor Decompositions |
| [`TuckerResult`](/api-python/advanced-and-distributed#class-tuckerresult) | class | Tensor Decompositions |
| [`xtrace`](/api-python/advanced-and-distributed#xtrace) | function | Stochastic Trace & Diagonal Estimation |
| [`xtrace_diag`](/api-python/advanced-and-distributed#xtrace-diag) | function | Stochastic Trace & Diagonal Estimation |
| [`XTraceDiagResult`](/api-python/advanced-and-distributed#class-xtracediagresult) | class | Stochastic Trace & Diagonal Estimation |
