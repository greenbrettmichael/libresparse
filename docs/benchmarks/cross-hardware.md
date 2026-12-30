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

## Backend Runtime & Parity Notes

### Apple Silicon: `metal_native` vs `wgpu_msl`

On multi-dispatch solver workloads (`dense_cholesky_2048`, `dense_lu_2048`, `sparse_cholesky_2d_128`), CubeCL 0.11.4's native Metal backend (`cubecl-metal`) can trail `wgpu_msl` on Apple Silicon for two runtime-level reasons unrelated to `libresparse` kernels:

1. **Aggressive per-batch memory flush threshold**: `cubecl-metal` flushes the active `MTLCommandBuffer` (allocating an `MTLSharedEvent` + completion block) whenever cumulative bound buffer bytes in a batch exceed a hardcoded `max_mb_per_batch` cap (`50 MB` on M4 Max/Ultra, `40 MB` on Base/Pro). Large blocked dense factorizations (`potrf`/`getrf` on `2048 × 2048` panels) cross this threshold repeatedly, incurring 20–50+ mid-factorization command-buffer commits and CPU submission stalls.
2. **No command-graph replay**: `cubecl-metal` does not yet implement command-graph capture/replay, whereas `wgpu_msl` executes `sparse_cholesky_2d_128` via `WgpuGraph` command-buffer replay (`1.857 ms` vs `2.947 ms` CPU re-encoding on `metal_native`).

### NVIDIA: `wgpu-spirv` & `wgpu-wgsl` vs `cuda`

Profiling on NVIDIA RTX 4090 with GPU hardware timestamps (`CUBECL_DEBUG_LOG`) separates two distinct effects:

1. **Single-kernel workloads are already at silicon parity**: On `dense_gemm_2048`, `blas1_dot_16m`, `csr_spmv_3d_80`, `csr_spmm_2d_256_k32`, and `batched_gemm_4096x16`, GPU hardware kernel execution times on `wgpu-spirv` and `wgpu-wgsl` match or slightly beat native CubeCL `cuda` (e.g. `dense_gemm_2048 f32`: `708 µs` SPIR-V / `688 µs` WGSL vs `~750 µs` CUDA; `csr_spmv_3d_80 f32`: `17.9 µs` / `17.2 µs` vs `22.4 µs` CUDA). Wall-clock deltas on sub-millisecond single-dispatch benchmarks reflect `cubecl-wgpu`'s per-`sync()` host round-trip (`push_error_scope` + `vkQueueSubmit` + background `WgpuPoll` wakeup, ~50–120 µs vs ~10–15 µs for `cuStreamSynchronize`).
2. **Multi-dispatch command batching (`tasks_max = 128`)**: CubeCL 0.11.4 defaulted `RuntimeOptions::tasks_max` to `32`, causing multi-dispatch pipelines (`dense_lu_2048`, `sparse_cholesky_2d_128`, `pcg_jacobi_2d_256`, `dense_qr_2048`) to flush `vkQueueSubmit` every 32 commands and hit `SubmissionLoad::regulate` synchronous `device.poll(Wait)` stalls mid-algorithm. `libresparse` now initializes WGPU devices with `DEFAULT_WGPU_MAX_TASKS = 128` in `GpuContext` (honoring `CUBECL_WGPU_MAX_TASKS` if explicitly set), speeding up `dense_lu_2048` by **4.37×** (`27.41 → 6.28 ms` on `wgpu-spirv`, within **1.05×** of CUDA `5.96 ms`), `sparse_cholesky_2d_128` by **2.54×–3.08×** (`3.78 → 1.49 ms` SPIR-V / `4.26 → 1.38 ms` WGSL), and `pcg_jacobi_2d_256` by **1.61×–2.58×**.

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
