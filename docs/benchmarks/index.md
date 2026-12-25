# Benchmark Explorer

All benchmark figures below are generated directly from structured JSON datasets in [`benches/data/`](https://github.com/greenbrettmichael/libresparse/tree/main/benches/data) and matched against bit-for-bit identical native NVIDIA **CUDA 12.8** (`cuBLAS`, `cuSPARSE`, `cuSOLVER`) and **`cuDSS 0.7.0`** C++ reference implementations.

## Hardware & Methodology

- **Single-GPU Cross-Backend Suite**: NVIDIA GeForce RTX 4090 Laptop GPU (SM 8.9, 76 SMs, 16 GB VRAM) running **CUDA 12.8**, **Vulkan SPIR-V** (`wgpu-spirv`), **WebGPU/WGSL** (`wgpu`), and **CPU** references.
- **Multi-GPU NVLink Suite**: **4× NVIDIA A100-SXM4-80GB** connected via full `NV12` NVLink P2P mesh (CUDA 12.8.93, OpenMPI).
- **Timing Protocol**: All GPU timings report steady-state median execution time after JIT kernel compilation and warmup, with explicit device synchronization.
- **Strict IEEE Policy**: `f32` SIMT kernels preserve strict IEEE-754 single precision (no silent TF32 downcasting); Tensor Core (`f16`/`bf16`/`tf32`) kernels are opt-in and benchmarked separately.

## Top 5 Core Methods Across All 4 GPU Platforms

Across **NVIDIA CUDA**, **AMD Integrated**, **Intel Integrated**, and **Apple Metal**, these five core methods capture dense compute, dense factorizations, memory-bound sparse kernels, sparse direct solvers, and iterative Krylov solvers:

1. **Dense GEMM** (`2048 × 2048` BLAS-3, `GFLOP/s`)
2. **Dense Cholesky** (`2048 × 2048` SPD factorization + solve, `GFLOP/s`)
3. **Sparse CSR SpMV** (`3D 80³` Poisson, 512k rows, `GB/s`)
4. **Sparse Direct Cholesky** (`2D 128²` supernodal GPU factorization + solve, `ms`)
5. **Iterative Jacobi-PCG** (`2D 256²` Poisson Krylov solve, `ms`)

<div class="bench-figure">
  <img src="/figures/device_nvidia.svg" alt="NVIDIA GeForce RTX 4090 benchmark results across top 5 core methods" />
</div>

<div class="bench-figure">
  <img src="/figures/device_amd.svg" alt="AMD Radeon 760M benchmark results across top 5 core methods vs native ROCm" />
</div>

<div class="bench-figure">
  <img src="/figures/device_intel.svg" alt="Intel UHD Graphics 770 benchmark results across top 5 core methods" />
</div>

<div class="bench-figure">
  <img src="/figures/device_apple.svg" alt="Apple M4 Max benchmark results across top 5 core methods vs native MPSMatrix and Accelerate" />
</div>

See all 12 standardized workloads (both `f32` and `f64`) with interactive filtering in the [Cross-Hardware Benchmark Matrix](/benchmarks/cross-hardware).

## Interactive Headline Speedup vs Native NVIDIA Libraries

Click backend chips to toggle series, hover any bar for details, or open the **Data Table**.

<BenchmarkChart
  dataset="headline"
  title="Headline Speedup vs Native NVIDIA Libraries (cuBLAS / cuSPARSE / cuSOLVER / cuDSS)"
  subtitle="Higher is better (>1.0× beats native NVIDIA CUDA libraries on identical workloads)"
/>

## Static Overview Figure

<div class="bench-figure">
  <img src="/figures/headline_speedup_vs_cuda.svg" alt="Headline speedup vs native NVIDIA CUDA libraries" />
</div>

## Deep-Dive Benchmark Sections

- [Cross-Hardware Matrix (NVIDIA CUDA · AMD Integrated · Intel Integrated · Apple Metal)](/benchmarks/cross-hardware) — Standardized 12-workload core suite across 4 GPU vendors comparing `libresparse` backends against native `CUDA`, `ROCm`, `oneMKL`, `MPSMatrix`, and `Accelerate` with explicit support/capability reporting
- [Deep All-Methods Cross-Hardware Matrix (99 Workloads)](/benchmarks/cross-hardware-deep) — Full-breadth cross-platform matrix across all 4 GPU vendors covering every solver domain: BLAS-1/2/3, dense & batched decompositions, sparse formats, direct & banded solvers, preconditioners/AMG, Krylov, spectral/randomized, matrix functions/control, tensors, optimization, and complex arithmetic
- [Dense, Batched & Tensor Cores](/benchmarks/dense) — BLAS-1/2/3 scaling, Dense Cholesky/LU/QR/SVD, Strided-Batched, Mixed-Precision IR & SM 8.9 Tensor Cores / Vulkan Cooperative Matrix (up to **80.29 TFLOP/s** CUDA / **49.27 TFLOP/s** Vulkan SPIR-V)
- [Sparse, Formats, Direct & AMG](/benchmarks/sparse) — Out-of-L2 SpMV bandwidth, CSR/BSR/SELL-C-σ/Blocked-ELL SpMM, Sparse Direct vs `cuDSS 0.7.0`, 1M-DOF SA-AMG & async preconditioners
- [Spectral, Complex, Matrix Functions, Tensors & Optimization](/benchmarks/advanced) — Scaled Complex `4096²`, Sparse/Dense rSVD, `expm`/`polar`/`care`/`dare`, `JFNK+AMG` & `ADMM QP`, plus cross-backend **Nyström-PCG**, **ID/CUR**, **Tensor Decompositions**, and **Stochastic Trace / SLQ**
- [Multi-GPU Scaling (4× A100 NVLink)](/benchmarks/distributed) — Real 4× A100-SXM4-80GB NVLink scaling across SpMV, SpMM, PCG, and Multi-GPU Cholesky/LDL^T/LU
