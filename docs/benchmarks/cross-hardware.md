# Cross-Hardware Benchmark Matrix

This page compares **`libresparse`** across all four GPU hardware targets — **NVIDIA CUDA**, **AMD Integrated (ROCm / Mesa RADV)**, **Intel Integrated (Mesa ANV)**, and **Apple Silicon (Metal)** — on a **standardized 12-workload suite** covering dense BLAS-3, dense direct factorizations, BLAS-1 memory bandwidth, sparse SpMV/SpMM/SpGEMM, sparse direct Cholesky, iterative Jacobi-PCG, and strided-batched GEMM.

## Explicit Support & Native Baseline Policy

Every workload × precision (`f32` / `f64`) × contender cell is explicitly recorded in [`benches/data/cross_hardware.json`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/data/cross_hardware.json) with one of four statuses:

- **Measured (`ok`)**: Steady-state median latency after warmup and explicit device synchronization.
- **Unsupported (`unsupported`)**: Architectural, hardware, or vendor API limitation — e.g.:
  - **Apple Metal / `MPSMatrix`**: No `f64` hardware support; `MPSMatrix` provides dense GEMM, Cholesky, LU, and batched GEMM only (no QR, no BLAS-1 dot, and no GPU sparse matrix / direct / Krylov APIs).
  - **AMD ROCm (`rocBLAS`/`rocSPARSE`/`rocSOLVER`)**: Full GPU dense & sparse ops, but **no native GPU sparse direct Cholesky/LDLᵀ solver** (no `cuDSS` equivalent; CPU `SuiteSparse CHOLMOD` is included as a reference).
  - **Intel oneMKL GPU (SYCL / Level-Zero)**: No GPU sparse direct solver (`PARDISO` is CPU-only) and Xe-LP / UHD Graphics 770 lacks native hardware FP64 without Mesa `fp64_workaround_enabled=true`.
  - **WebGPU WGSL**: WebGPU specification does not support `f64`.
- **Unavailable (`unavailable`)**: Vendor SDK/toolkit not installed on the benchmark host (for example, `cuDSS`, CUDA C++ dev headers, or Intel oneAPI `icpx`/oneMKL on driver-only runners).
- **Error (`error`)**: Runtime failure captured and reported rather than silently omitted.

## Interactive Cross-Hardware Explorer

Switch between the **All 4 Platforms Summary** and each individual platform deep dive, toggle `f32` / `f64`, filter by solver family, and inspect every measured or unsupported/unavailable cell:

<CrossHardwareBench />

## Static Cross-Hardware Coverage & Throughput Figure

<div class="bench-figure">
  <img src="/figures/cross_hardware_overview.svg" alt="Cross-hardware GPU benchmark coverage and performance overview" />
</div>

## Reproducing & Updating Results

Run the unified driver on any supported hardware host (or trigger the self-hosted [`hardware-verify.yml`](https://github.com/greenbrettmichael/libresparse/actions/workflows/hardware-verify.yml) workflow with `run_benchmarks=true`):

```bash
# Run on the matching host: nvidia | amd | intel | apple
python3 scripts/run_hardware_benchmarks.py --platform amd --output benches/data/hw_amd.json

# Merge per-platform JSON files into benches/data/cross_hardware.json
python3 scripts/merge_hardware_benchmarks.py --preserve-existing

# Regenerate static SVG figures for README and VitePress docs
python3 scripts/generate_bench_charts.py
```

### Benchmark Sources

- Unified Rust suite (all 6 backends): [`benches/cross_hardware.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware.rs)
- Shared deterministic generators & JSON schema: [`benches/cross_hardware_common.hpp`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_common.hpp)
- Native NVIDIA CUDA (`cuBLAS`/`cuSPARSE`/`cuSOLVER`/`cuDSS`): [`benches/cross_hardware_cuda_baseline.cpp`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_cuda_baseline.cpp)
- Native AMD ROCm (`rocBLAS`/`rocSPARSE`/`rocSOLVER`) + `SuiteSparse CHOLMOD`: [`benches/cross_hardware_rocm_baseline.cpp`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_rocm_baseline.cpp)
- Native Apple `MPSMatrix` (GPU) + `Accelerate` (AMX/CPU): [`benches/cross_hardware_metal_baseline.mm`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_metal_baseline.mm)
- Native Intel oneMKL (SYCL / Level-Zero GPU): [`benches/cross_hardware_intel_baseline.cpp`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_intel_baseline.cpp)
