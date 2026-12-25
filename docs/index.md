---
layout: home

hero:
  name: libresparse
  text: Portable GPU Linear Algebra in Rust
  tagline: Dense, sparse, spectral, complex, optimization & multi-GPU solvers — one CubeCL codebase targeting NVIDIA CUDA, AMD ROCm/HIP, Apple Metal, Vulkan SPIR-V, and WebGPU/WGSL.
  actions:
    - theme: brand
      text: Get Started
      link: /guide/getting-started
    - theme: alt
      text: Cross-Hardware Benchmarks
      link: /benchmarks/cross-hardware
    - theme: alt
      text: Rust API Reference
      link: /api/libresparse/index.html
      target: _self

features:
  - title: Portable Across Every GPU
    details: Single Rust kernel codebase compiled via CubeCL to NVIDIA CUDA PTX, AMD ROCm/HIP, Apple Metal (metal-native & wgpu-msl), Vulkan SPIR-V (full f64 + f32), and WebGPU/WGSL (f32) with zero vendor lock-in.
  - title: Competitive With — Often Faster Than — Vendor Libraries
    details: Beats cuBLAS on f64 GEMM (1.14×), cuSPARSE on SpMM (4.31×–8.47×), rocSOLVER on AMD Cholesky (1.86×–2.13×), Apple MPSMatrix on Cholesky (34×), and delivers GPU sparse direct Cholesky where ROCm, oneMKL GPU, and MPSMatrix have none.
  - title: Complete Scientific Stack
    details: Dense BLAS/LAPACK, Tensor Cores & Vulkan Cooperative Matrix (f16/bf16/tf32), sparse direct & Krylov, AMG/Schwarz preconditioners, LOBPCG/Lanczos/rSVD/Nyström/Tensors/Trace, Complex, Matrix Functions, Control, NLLS/JFNK/ADMM QP.
  - title: Multi-GPU, C/C++ & Python/DLPack
    details: Native NVLink P2P & MPI multi-GPU solvers (verified on 4× A100-SXM4), panic-safe C99/C++17 ABI (libresparse-capi), and zero-copy DLPack v1.0 Python bindings for PyTorch/JAX/CuPy/SciPy.
---

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-value">1.14×</div>
    <div class="kpi-label">vs cuBLAS <code>f64</code> GEMM (729–730 GF/s on CUDA &amp; Vulkan SPIR-V)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">2.13×</div>
    <div class="kpi-label">vs AMD <code>rocSOLVER</code> <code>f64</code> Cholesky on Radeon 760M (1.86× <code>f32</code>)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">34×</div>
    <div class="kpi-label">vs Apple <code>MPSMatrix</code> <code>f32</code> Cholesky on M4 Max (19.6× vs Accelerate SpMV)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">1.34×</div>
    <div class="kpi-label">vs cuDSS 0.7.0 on 3D 40³ <code>f32</code> Sparse Cholesky (GPU-portable on all 4 vendors)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">80.29 TF/s</div>
    <div class="kpi-label">SM 8.9 Tensor Core <code>bf16</code>/<code>f16</code> GEMM (49.27 TF/s Vulkan SPIR-V)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">1.90×</div>
    <div class="kpi-label">4× A100-SXM4 NVLink PCG strong scaling (2.22×/iter)</div>
  </div>
</div>

## Top 5 Core Methods Across 4 GPU Devices

1. **Dense GEMM** (`2048 × 2048` BLAS-3) · 2. **Dense Cholesky** (`2048 × 2048` SPD) · 3. **Sparse CSR SpMV** (3D `80³` Poisson) · 4. **Sparse Direct Cholesky** (2D `128²` SPD) · 5. **Iterative Jacobi-PCG** (2D `256²` Krylov)

<div class="bench-figure">
  <img src="/figures/device_nvidia.svg" alt="NVIDIA GeForce RTX 4090 benchmark results across top 5 core methods" />
</div>

<div class="bench-figure">
  <img src="/figures/device_amd.svg" alt="AMD Radeon 760M benchmark results across top 5 core methods vs native ROCm and SuiteSparse" />
</div>

<div class="bench-figure">
  <img src="/figures/device_intel.svg" alt="Intel UHD Graphics 770 benchmark results across top 5 core methods" />
</div>

<div class="bench-figure">
  <img src="/figures/device_apple.svg" alt="Apple M4 Max benchmark results across top 5 core methods vs native MPSMatrix and Accelerate" />
</div>

## Headline Speedup vs Native NVIDIA CUDA Libraries

<div class="bench-figure">
  <img src="/figures/headline_speedup_vs_cuda.svg" alt="libresparse speedup vs native NVIDIA CUDA libraries across CUDA, Vulkan SPIR-V, and WebGPU WGSL" />
</div>

Explore the full interactive 12-workload [Cross-Hardware Benchmark Matrix](/benchmarks/cross-hardware) and [Benchmark Explorer](/benchmarks/), browse modules by domain starting with [Dense & Batched](/modules/dense), or jump directly to the <a href="/libresparse/api/libresparse/index.html" target="_self">Rustdoc API Reference</a>, [C / C++ API Reference](/api-c/), or [Python API Reference](/api-python/).
