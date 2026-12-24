---
layout: home

hero:
  name: libresparse
  text: Portable GPU Linear Algebra in Rust
  tagline: Dense, sparse, spectral, complex, optimization & multi-GPU solvers — one CubeCL codebase targeting CUDA, Vulkan SPIR-V, and WebGPU/WGSL.
  actions:
    - theme: brand
      text: Get Started
      link: /guide/getting-started
    - theme: alt
      text: Benchmark Figures
      link: /benchmarks/
    - theme: alt
      text: Rust API Reference
      link: /api/libresparse/index.html
      target: _self

features:
  - title: Portable Across Every GPU
    details: Single Rust kernel codebase compiled via CubeCL to native CUDA PTX, Vulkan SPIR-V (full f64 + f32), and WebGPU/WGSL (f32) with zero vendor lock-in.
  - title: Competitive With — Often Faster Than — CUDA Libraries
    details: Beats native cuBLAS on f64 GEMM (1.14×), cuSPARSE on SpMM (4.31×–8.47×), cuSOLVER on batched solves (8.19×) & dense SVD (1.89×), and cuDSS on f32 3D Cholesky (1.34×).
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
    <div class="kpi-value">80.29 TF/s</div>
    <div class="kpi-label">SM 8.9 Tensor Core <code>bf16</code>/<code>f16</code> GEMM (49.27 TF/s Vulkan SPIR-V)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">1.34×</div>
    <div class="kpi-label">vs cuDSS 0.7.0 on 3D 40³ <code>f32</code> Sparse Cholesky (1.14× on WGSL)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">8.47×</div>
    <div class="kpi-label">vs cuSPARSE Blocked-ELL SpMM (7.15× on Vulkan SPIR-V)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">13.57×</div>
    <div class="kpi-label">Mixed-Precision Dense Cholesky (<code>n=8192</code>, <code>1e-13</code> res)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-value">1.90×</div>
    <div class="kpi-label">4× A100-SXM4 NVLink PCG strong scaling (2.22×/iter)</div>
  </div>
</div>

## Headline Performance Across Backends

<div class="bench-figure">
  <img src="/figures/headline_speedup_vs_cuda.svg" alt="libresparse speedup vs native NVIDIA CUDA libraries across CUDA, Vulkan SPIR-V, and WebGPU WGSL" />
</div>

Explore interactive precision/backend charts in the [Benchmark Explorer](/benchmarks/), browse modules by domain starting with [Dense & Batched](/modules/dense), or jump directly to the <a href="/libresparse/api/libresparse/index.html" target="_self">Rustdoc API Reference</a>, [C / C++ API Reference](/api-c/), or [Python API Reference](/api-python/).
