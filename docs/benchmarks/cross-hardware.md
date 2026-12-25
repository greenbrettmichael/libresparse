# Cross-Hardware Benchmark Matrix

This page compares **`libresparse`** across all four GPU hardware targets — **NVIDIA CUDA**, **AMD Integrated (ROCm / Mesa RADV)**, **Intel Integrated (Mesa ANV)**, and **Apple Silicon (Metal)** — on a **standardized 12-workload suite** covering dense BLAS-3, dense direct factorizations, BLAS-1 memory bandwidth, sparse SpMV/SpMM/SpGEMM, sparse direct Cholesky, iterative Jacobi-PCG, and strided-batched GEMM.

## Explicit Support & Native Baseline Policy

Every workload × precision (`f32` / `f64`) × contender cell is explicitly recorded in [`benches/data/cross_hardware.json`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/data/cross_hardware.json) with one of four statuses:

- **Measured (`ok`)**: Steady-state median latency after warmup and explicit device synchronization.
- **Unsupported (`unsupported`)**: Architectural, hardware, or vendor API limitation — e.g.:
  - **Apple Metal / `MPSMatrix`**: No `f64` hardware support; `MPSMatrix` provides dense GEMM, Cholesky, LU, and batched GEMM only (no QR, no BLAS-1 dot, and no GPU sparse matrix / direct / Krylov APIs).
  - **AMD ROCm (`rocBLAS`/`rocSPARSE`/`rocSOLVER`)**: Full GPU dense & sparse ops, but **no native GPU sparse direct Cholesky/LDLᵀ solver** (no `cuDSS` equivalent).
  - **Intel oneMKL GPU (SYCL / Level-Zero)**: No GPU sparse direct solver (`PARDISO` is CPU-only) and Xe-LP / UHD Graphics 770 lacks native hardware FP64 without Mesa `fp64_workaround_enabled=true`.
  - **WebGPU WGSL**: WebGPU specification does not support `f64`.
- **Unavailable (`unavailable`)**: Vendor SDK/toolkit not installed on the benchmark host (for example, Intel oneAPI `icpx`/oneMKL on driver-only runners).
- **Error (`error`)**: Runtime failure captured and reported rather than silently omitted.

## Top 5 Core Methods Across All 4 Devices

The five core methods below span `libresparse`'s primary dense, sparse, direct, and iterative solver pillars:

1. **Dense GEMM (`dense_gemm_2048`)** — `2048 × 2048` BLAS-3 matrix multiply (`GFLOP/s`, higher is better)
2. **Dense Cholesky (`dense_cholesky_2048`)** — `2048 × 2048` dense SPD factorization + solve (`GFLOP/s`, higher is better)
3. **Sparse CSR SpMV (`csr_spmv_3d_80`)** — 3D `80³` Poisson sparse matrix-vector multiply, `512k` rows (`GB/s`, higher is better)
4. **Sparse Direct Cholesky (`sparse_cholesky_2d_128`)** — 2D `128²` supernodal GPU sparse direct factorization + solve (`ms`, lower is better; unsupported in native AMD ROCm, Intel oneMKL GPU, and Apple `MPSMatrix`)
5. **Iterative Jacobi-PCG (`pcg_jacobi_2d_256`)** — 2D `256²` Poisson Krylov solver, `65.5k` DOFs (`ms`, lower is better)

### 1. NVIDIA CUDA — GeForce RTX 4090

<div class="bench-figure">
  <img src="/figures/device_nvidia.svg" alt="NVIDIA GeForce RTX 4090 benchmark results across top 5 core methods" />
</div>

### 2. AMD Integrated — Radeon 760M (`gfx1103`, ROCm 7.1 / Mesa RADV)

<div class="bench-figure">
  <img src="/figures/device_amd.svg" alt="AMD Radeon 760M benchmark results across top 5 core methods vs native ROCm" />
</div>

### 3. Intel Integrated — UHD Graphics 770 (Alder Lake-S, Mesa ANV)

<div class="bench-figure">
  <img src="/figures/device_intel.svg" alt="Intel UHD Graphics 770 benchmark results across top 5 core methods" />
</div>

### 4. Apple Metal — Apple M4 Max (40-core GPU, Metal 4)

<div class="bench-figure">
  <img src="/figures/device_apple.svg" alt="Apple M4 Max benchmark results across top 5 core methods vs native MPSMatrix and Accelerate" />
</div>

## Interactive 12-Workload Cross-Hardware Explorer

Switch between the **All 4 Platforms Summary** and each individual platform deep dive, toggle `f32` / `f64`, filter by solver family, and inspect every measured or unsupported/unavailable cell:

<CrossHardwareBench />

## Static Cross-Hardware Coverage Matrix

<div class="bench-figure">
  <img src="/figures/cross_hardware_overview.svg" alt="Cross-hardware GPU benchmark coverage and performance overview" />
</div>

## Reproducing & Updating Results

Trigger the manual [`Hardware Verification (Self-Hosted Multi-GPU)`](https://github.com/greenbrettmichael/libresparse/actions/workflows/hardware-verify.yml) workflow with `run_benchmarks: true`, `benchmark_suite: all` (or `core` / `deep`), and `publish_to_pages: true` to run all selected self-hosted GPU runners, merge `hw_*.json` into `benches/data/cross_hardware.json` (and `hw_*_deep.json` into `benches/data/cross_hardware_deep.json`), regenerate all 4 per-device SVG graphics, commit the updates, and automatically trigger a GitHub Pages deployment.

For full cross-platform coverage across all solver domains (BLAS-1/2/3, decompositions, batched, sparse formats, sparse direct/banded, preconditioners, Krylov, spectral/randomized, matrix functions, tensors, optimization, and complex arithmetic), see the [Deep All-Methods Cross-Hardware Matrix (99 Workloads)](/benchmarks/cross-hardware-deep).

You can also run the driver locally on any supported host:

```bash
# Run core + deep suites on the matching host: nvidia | amd | intel | apple
python3 scripts/run_hardware_benchmarks.py \
  --platform amd \
  --suite all \
  --output benches/data/hw_amd.json \
  --deep-output benches/data/hw_amd_deep.json

# Merge per-platform JSON files into benches/data/cross_hardware.json & cross_hardware_deep.json
python3 scripts/merge_hardware_benchmarks.py --suite core --preserve-existing
python3 scripts/merge_hardware_benchmarks.py --suite deep --preserve-existing --seed-pending

# Regenerate static SVG figures (including all 4 per-device graphics)
python3 scripts/generate_bench_charts.py
```

### Benchmark Sources

- Unified Rust suite (all 6 backends): [`benches/cross_hardware.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware.rs)
- Shared deterministic generators & JSON schema: [`benches/cross_hardware_common.hpp`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_common.hpp)
- Native NVIDIA CUDA (`cuBLAS`/`cuSPARSE`/`cuSOLVER`/`cuDSS`): [`benches/cross_hardware_cuda_baseline.cpp`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_cuda_baseline.cpp)
- Native AMD ROCm (`rocBLAS`/`rocSPARSE`/`rocSOLVER`): [`benches/cross_hardware_rocm_baseline.cpp`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_rocm_baseline.cpp)
- Native Apple `MPSMatrix` (GPU) + `Accelerate` (AMX/CPU): [`benches/cross_hardware_metal_baseline.mm`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_metal_baseline.mm)
- Native Intel oneMKL (SYCL / Level-Zero GPU): [`benches/cross_hardware_intel_baseline.cpp`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_intel_baseline.cpp)
