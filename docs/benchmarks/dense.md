# Dense, Batched & Tensor Core Benchmarks

Head-to-head benchmarks on NVIDIA GeForce RTX 4090 Laptop GPU (SM 8.9, 16 GB VRAM) comparing `libresparse` (**CUDA**, **Vulkan SPIR-V**, **WebGPU/WGSL**) against native **cuBLAS 12.8** and **cuSOLVER 12.8**.

## Dense GEMM Scaling & Tensor Core Throughput

<div class="bench-figure">
  <img src="/figures/dense_blas_and_tensor_core.svg" alt="Dense f64 GEMM scaling and SM 8.9 Tensor Core throughput" />
</div>

<BenchmarkChart
  dataset="tensor_core"
  title="Tensor Core CMMA GEMM Throughput (SM 8.9 CUDA, TFLOP/s)"
  subtitle="f32 SIMT vs TF32 / BF16→f32 / F16→f32 Tensor Core acceleration (up to 80.29 TFLOP/s, 3.35× vs f32)"
/>

<BenchmarkChart
  dataset="tensor_core_backends"
  title="Cross-Backend Low-Precision GEMM: CUDA Tensor Core vs Vulkan Cooperative Matrix vs WebGPU (4096³, TFLOP/s)"
  subtitle="Hardware CMMA on CUDA (80.29 TF/s) & Vulkan VK_KHR_cooperative_matrix (49.27 TF/s) vs SIMT fallback on WebGPU WGSL (21.38 TF/s)"
/>

## Large Dense BLAS-3, Direct & Spectral Solvers (`n = 1024..8192`)

Switch between `f64` and `f32`, or between **Speedup** and **Latency (ms)**:

<BenchmarkChart
  dataset="dense_large"
  title="Large Dense BLAS-3, Cholesky, LU, QR, Eigen & SVD vs cuBLAS / cuSOLVER"
  subtitle="Toggle f64 / f32 and Speedup / Latency to compare CUDA, Vulkan SPIR-V, and WebGPU WGSL"
/>

## Out-of-L2 Memory Bandwidth (BLAS-1 & Sparse SpMV)

<div class="bench-figure">
  <img src="/figures/memory_bandwidth_blas1_spmv.svg" alt="Out-of-L2 BLAS-1 and Sparse SpMV memory bandwidth across backends" />
</div>

<BenchmarkChart
  dataset="blas1_bw"
  title="Out-of-L2 BLAS-1 Memory Bandwidth (134 MB/vector, GB/s)"
  subtitle="16.78M f64 / 33.55M f32 elements across Native cuBLAS, CUDA, Vulkan SPIR-V, WebGPU WGSL, and CPU"
/>

## Strided-Batched Dense (Bundle-Adjustment Scale)

<BenchmarkChart
  dataset="batched"
  title="Strided-Batched Dense GEMM, Cholesky & Solve vs cuBLAS / cuSOLVER"
  subtitle="Up to 8.19× faster GEMM and 7.27× faster Cholesky than native cuBLAS / cuSOLVER Batched at 65,536 × 6×6"
/>

## Mixed-Precision Iterative Refinement (`f32` Factor → `f64` Accuracy)

| Workload | Native `f64` (`cuSOLVER`/`cuDSS`) | `libresparse` CUDA IR | `libresparse` SPIR-V IR | Residual | Speedup vs Native |
|---|---:|---:|---:|---:|---:|
| Dense Cholesky `n=4096` | `39.85 ms` | **`6.18 ms`** | **`6.28 ms`** | $\le 1.7 \times 10^{-13}$ | **6.45×** (SPIR-V **6.35×**) |
| Dense Cholesky `n=8192` | `298.82 ms` | **`22.02 ms`** | **`22.83 ms`** | $\le 1.8 \times 10^{-13}$ | **13.57×** (SPIR-V **13.09×**) |
| Sparse Cholesky `3D 32³` | `20.49 ms` | **`7.05 ms`** | **`8.98 ms`** | $\le 3.5 \times 10^{-13}$ | **2.91×** (SPIR-V **2.28×**) |
