# Architecture & Precision

## Portable GPU Execution Model

`libresparse` writes compute kernels once in Rust using CubeCL's typed GPU IR (`#[cube]`) and compiles them on demand to:

- **CUDA PTX** (`--features cuda`): Direct execution via the CUDA Driver API, supporting `f16`/`bf16`/`tf32` CMMA Tensor Core instructions, native 64-bit `f64`, multi-stream concurrency, and direct NVLink / PCIe P2P (`cuMemcpyPeerAsync`).
- **Vulkan SPIR-V** (`--features wgpu-spirv`): Native `SPV` compute shaders via `wgpu`, supporting both `f64` and `f32` across NVIDIA, AMD, and Intel GPUs.
- **WebGPU / WGSL** (`--features wgpu`): Portable `f32` compute shaders running on Vulkan, Apple Metal, and DirectX 12.

## Precision Policy

| Type | Backends | Notes |
|---|---|---|
| `f64` | `cuda`, `wgpu-spirv` | Full IEEE-754 double precision; beats `cuBLAS Dgemm` at `n ≥ 2048` on both CUDA and Vulkan SPIR-V |
| `f32` | `cuda`, `wgpu-spirv`, `wgpu` | Strict IEEE-754 single precision (`rel_err ~ 1e-7`, no silent TF32 truncation) using `vec4` XOR-swizzled SMEM kernels |
| `f16` / `bf16` / `tf32` | `cuda` (Tensor Core CMMA), `wgpu` (portable fallback) | Explicit low-precision GEMM, SpMM, SDDMM, and mixed-precision iterative refinement (`f16/bf16/tf32 → f64`) |
| `Complex<f32>` / `Complex<f64>` | All backends (`f64` on CUDA & SPIR-V) | Split Structure-of-Arrays (SoA) `(re, im)` storage enabling 128-bit coalesced vector loads and 1.51× speedup over `cuBLAS Zgemm` |

## Zero-Copy External GPU Interop

`libresparse` exposes zero-copy device buffer import/export so you can couple solvers directly with PyTorch, JAX, CuPy, custom CUDA kernels, or `wgpu` rendering pipelines without PCIe round-trips:

- **CUDA**: Export/import raw `CUdeviceptr` views (`vec_as_cuda_view`, `dense_as_cuda_view`, `vec_from_cuda_ptr`, `dense_from_cuda_ptr`) in constant **~16–18 µs**, sustaining **395–509 GB/s** D2D interop (up to **391× faster** than host staging).
- **WebGPU / Vulkan**: Export/import `wgpu::Buffer` handles directly (`vec_as_wgpu_view`, `dense_as_wgpu_view`) sustaining **390–420 GB/s** D2D.
- **Python**: Full **DLPack v1.0** zero-copy protocol (`from_dlpack`, `__dlpack__`, `__dlpack_device__`).

## 64-Bit Sparse Index Pipeline (`i64`)

`CsrMatrix64` and `ComplexCsrMatrix64` support matrices exceeding $2^{31}-1$ non-zeros across all backends — including WebGPU/WGSL (where native 64-bit integers are absent) via portable split-`u32` `(lo, hi)` arithmetic — covering `SpMV`, `SpMM`, `SpGEMM` (which `cuSPARSE 12.8` rejects for `64I`), `SpTRSV`, `SpSM`, and 64-bit direct solvers (`SparseCholesky64`, `SparseLdlt64`, `SparseLu64`, `SparseQr64`).
