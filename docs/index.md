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
    details: Beats cuBLAS on f64 GEMM, cuSPARSE on SpMM, rocSOLVER on AMD Cholesky, and Apple MPSMatrix on M4 Max Cholesky — and delivers GPU sparse direct Cholesky where ROCm, oneMKL GPU, and MPSMatrix have none.
  - title: Complete Scientific Stack
    details: Dense BLAS/LAPACK, Tensor Cores & Vulkan Cooperative Matrix (f16/bf16/tf32), sparse direct & Krylov, AMG/Schwarz preconditioners, LOBPCG/Lanczos/rSVD/Nyström/Tensors/Trace, Complex, Matrix Functions, Control, NLLS/JFNK/ADMM QP.
  - title: Multi-GPU, C/C++ & Python/DLPack
    details: Native NVLink P2P & MPI multi-GPU solvers (verified on 4× A100-SXM4), panic-safe C99/C++17 ABI (libresparse-capi), and zero-copy DLPack v1.0 Python bindings for PyTorch/JAX/CuPy/SciPy.
---

<LandingCrossHardware />

Explore the full interactive 12-workload [Cross-Hardware Benchmark Matrix](/benchmarks/cross-hardware) and [Benchmark Explorer](/benchmarks/), browse modules by domain starting with [Dense & Batched](/modules/dense), or jump directly to the <a href="/libresparse/api/libresparse/index.html" target="_self">Rustdoc API Reference</a>, [C / C++ API Reference](/api-c/), or [Python API Reference](/api-python/).
