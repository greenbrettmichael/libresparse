# Benchmark Results

Head-to-head benchmarks of `libresparse` (`--features cuda`, `--features wgpu-spirv`, `--features wgpu`) against single-threaded Rust CPU and native NVIDIA **cuBLAS + cuSPARSE + cuSOLVER (CUDA 12.8)**.

## Environment & Methodology

- **GPU**: NVIDIA GeForce RTX 4090 Laptop GPU (SM 8.9, 76 SMs, 64 MB L2, 576 GB/s GDDR6 peak)
- **Driver / Toolkit**: NVIDIA driver `595.112.07`, CUDA `12.8` (`libcublas`, `libcusparse`, `libcusolver`, `libcudart`, `libnvrtc`)
- **Toolchain**: `rustc 1.92.0`, `cubecl 0.10.0`, `g++ 15 -O3 -std=c++17`
- **Methodology**:
  - **Tier 1** ([tier1.rs](tier1.rs) vs [cuda_baseline.cpp](cuda_baseline.cpp)): identical 2D 5-point Poisson CSR matrices (`4` on diagonal, `-1` on 4-neighbors), identical RHS/input vectors, identical tolerances (`rtol = 1e-6` for `f64`, `1e-5` for `f32`), and `check_interval = 10`. Native cuBLAS reductions run in `CUBLAS_POINTER_MODE_DEVICE`; native PCG uses `CUSPARSE_SPMV_CSR_ALG1` (deterministic CSR) and NVRTC-compiled fused PCG update kernels.
  - **Tier 2** ([tier2.rs](tier2.rs) vs [tier2_cuda_baseline.cpp](tier2_cuda_baseline.cpp)): identical deterministic column-major matrices, diagonally-dominant SPD systems for Cholesky (`potrf` + `potrs`), and well-conditioned rectangular/square systems for Householder QR (`geqrf` + `ormqr`). Both `libresparse` (`potrf_device_status`) and `cusolverDn{D,S}potrf` keep status buffers on device with zero host sync inside timed loops.
  - **Tier 3** ([tier3.rs](tier3.rs) vs [tier3_cuda_baseline.cpp](tier3_cuda_baseline.cpp)): portable 4-bit LSD radix sort (`radix_sort_u32_pairs_device`), deterministic GPU COO-to-CSR assembly with 2× duplicate summation (`coo_to_csr_device`), level-scheduled GPU CSR SpTRSV (`csr_sptrsv` vs native `cusparseSpSV`), and AMD-reordered GPU sparse direct SPD Cholesky (`SparseCholesky` vs native `cusolverSpXcsrsymamdHost` + `cusolverSp{D,S}csrcholFactor/Solve`) on identical 2D 5-point Poisson grids.
  - Every benchmark runs warmup iterations followed by **5 timed samples** (3 samples for `500×500` PCG), reporting the **median** latency and effective throughput (GB/s, GFLOP/s, or Mkeys/s).

---

# Tier 1 — Iterative / Sparse-Vector Core

## Tier 1 Double Precision (`f64`)

### BLAS Level-1

| Kernel | Size (`n`) | CPU (`f64`) | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `axpy` | 10,000 | 3.01 µs | 1.64 µs | 3.09 µs | 6.58 µs | 0.53× |
| `axpy` | 100,000 | 20.97 µs | 2.18 µs | 3.06 µs | 6.23 µs | 0.71× |
| `axpy` | 1,000,000 | 352.82 µs | 8.01 µs | 7.43 µs | 11.82 µs | **1.08×** |
| `axpy` | 10,000,000 | 6,649.54 µs | 466.42 µs (514.6 GB/s) | 467.73 µs (513.1 GB/s) | 486.37 µs (493.5 GB/s) | **1.00×** |
| `dot` | 10,000 | 5.41 µs | 4.10 µs | 5.69 µs | 12.49 µs | 0.72× |
| `dot` | 100,000 | 52.85 µs | 7.24 µs | 5.91 µs | 12.51 µs | **1.23×** |
| `dot` | 1,000,000 | 536.51 µs | 12.08 µs | 13.12 µs | 19.52 µs | 0.92× |
| `dot` | 10,000,000 | 6,403.96 µs | 290.11 µs (551.5 GB/s) | 292.64 µs (546.8 GB/s) | 330.23 µs (484.5 GB/s) | **0.99×** |
| `inf_norm` / `iamax` | 10,000 | — | 5.68 µs | 6.84 µs | 13.04 µs | 0.83× |
| `inf_norm` / `iamax` | 100,000 | — | 6.55 µs | 6.72 µs | 13.58 µs | 0.97× |
| `inf_norm` / `iamax` | 1,000,000 | — | 12.98 µs | 12.15 µs | 18.87 µs | **1.07×** |
| `inf_norm` / `iamax` | 10,000,000 | — | 157.70 µs (507.3 GB/s) | 166.92 µs (479.3 GB/s) | 205.72 µs (388.9 GB/s) | 0.94× |

### Deterministic CSR SpMV (2D 5-Point Poisson Stencil)

| Grid | Unknowns | CPU (`f64`) | cuSPARSE `ALG1` | cuSPARSE `ALG2` | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs `ALG1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50×50 | 2,500 | 9.04 µs | 4.99 µs | 8.34 µs | 4.08 µs | 9.90 µs | **1.22×** |
| 200×200 | 40,000 | 132.93 µs | 7.59 µs | 11.11 µs | 3.89 µs | 8.07 µs | **1.95×** |
| 500×500 | 250,000 | 829.32 µs | 23.17 µs | 31.50 µs | 11.78 µs | 14.51 µs | **1.97×** |
| 1000×1000 | 1,000,000 | 3,878.81 µs | 119.45 µs (669.4 GB/s) | 129.34 µs (618.1 GB/s) | 149.17 µs (536.0 GB/s) | 156.70 µs (510.2 GB/s) | 0.80× |

### End-to-End Jacobi-PCG (`rtol = 1e-6`, `check_interval = 10`)

All GPU backends converge in identical iteration counts (`130 / 220 / 400 / 800`).

| Grid | Unknowns | Iters | CPU (`f64`) | Native cuBLAS + cuSPARSE | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50×50 | 2,500 | 130 | 1.84 ms (14.5 µs/it) | 2.97 ms (22.88 µs/it) | **2.71 ms (20.82 µs/it)** | 6.52 ms (50.17 µs/it) | **1.10×** |
| 100×100 | 10,000 | 220 | 11.69 ms (57.0 µs/it) | 4.98 ms (22.62 µs/it) | **4.56 ms (20.71 µs/it)** | 10.19 ms (46.31 µs/it) | **1.09×** |
| 250×250 | 62,500 | 400 | 143.36 ms (360.2 µs/it) | 12.71 ms (31.77 µs/it) | **9.85 ms (24.63 µs/it)** | 21.79 ms (54.48 µs/it) | **1.29×** |
| 500×500 | 250,000 | 800 | — | 44.09 ms (55.12 µs/it) | **36.19 ms (45.24 µs/it)** | 60.50 ms (75.62 µs/it) | **1.22×** |

## Tier 1 Single Precision (`f32`)

### BLAS Level-1

| Kernel | Size (`n`) | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `axpy` | 10,000 | 1.85 µs | 3.13 µs | 7.11 µs | 7.35 µs | 0.59× |
| `axpy` | 100,000 | 2.26 µs | 3.18 µs | 6.44 µs | 6.45 µs | 0.71× |
| `axpy` | 1,000,000 | 6.36 µs | 5.72 µs | 8.69 µs | 9.12 µs | **1.11×** |
| `axpy` | 10,000,000 | 219.53 µs (546.6 GB/s) | 197.22 µs (608.5 GB/s) | 214.69 µs (559.0 GB/s) | 209.65 µs (572.4 GB/s) | **1.11×** |
| `dot` | 10,000 | 4.28 µs | 6.79 µs | 12.77 µs | 13.96 µs | 0.63× |
| `dot` | 100,000 | 5.82 µs | 6.58 µs | 13.06 µs | 13.28 µs | 0.88× |
| `dot` | 1,000,000 | 8.97 µs | 8.33 µs | 14.51 µs | 14.98 µs | **1.08×** |
| `dot` | 10,000,000 | 147.77 µs (541.4 GB/s) | 149.97 µs (533.4 GB/s) | 177.97 µs (449.5 GB/s) | 175.14 µs (456.8 GB/s) | **0.99×** |
| `inf_norm` / `iamax` | 10,000 | 6.22 µs | 7.20 µs | 13.39 µs | 14.16 µs | 0.86× |
| `inf_norm` / `iamax` | 100,000 | 6.57 µs | 7.34 µs | 13.63 µs | 13.88 µs | 0.90× |
| `inf_norm` / `iamax` | 1,000,000 | 8.36 µs | 7.34 µs | 15.42 µs | 14.71 µs | **1.14×** |
| `inf_norm` / `iamax` | 10,000,000 | 21.80 µs (1834.5 GB/s) | 25.36 µs (1577.1 GB/s) | 48.38 µs (826.8 GB/s) | 50.69 µs (789.2 GB/s) | 0.86× |

### Deterministic CSR SpMV (2D 5-Point Poisson Stencil)

| Grid | Unknowns | cuSPARSE `ALG1` | cuSPARSE `ALG2` | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs `ALG1` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50×50 | 2,500 | 5.20 µs | 8.23 µs | 3.76 µs | 7.60 µs | 8.00 µs | **1.38×** |
| 200×200 | 40,000 | 6.02 µs | 9.25 µs | 3.82 µs | 7.33 µs | 8.09 µs | **1.58×** |
| 500×500 | 250,000 | 10.89 µs | 16.52 µs | 9.66 µs | 12.93 µs | 12.30 µs | **1.13×** |
| 1000×1000 | 1,000,000 | 30.20 µs | 35.36 µs | 30.32 µs | 35.29 µs | 35.98 µs | **1.00×** |

### End-to-End Jacobi-PCG (`rtol = 1e-5`, `check_interval = 10`)

All GPU backends converge in identical iteration counts (`120 / 170 / 370 / 740`).

| Grid | Unknowns | Iters | Native cuBLAS + cuSPARSE | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50×50 | 2,500 | 120 | 2.38 ms (19.80 µs/it) | 2.53 ms (21.08 µs/it) | 5.76 ms (48.00 µs/it) | 5.72 ms (47.64 µs/it) | 0.94× |
| 100×100 | 10,000 | 170 | 3.40 ms (19.99 µs/it) | 3.60 ms (21.18 µs/it) | 8.15 ms (47.93 µs/it) | 8.09 ms (47.61 µs/it) | 0.94× |
| 250×250 | 62,500 | 370 | 8.59 ms (23.23 µs/it) | **7.98 ms (21.56 µs/it)** | 17.78 ms (48.05 µs/it) | 17.72 ms (47.90 µs/it) | **1.08×** |
| 500×500 | 250,000 | 740 | 25.02 ms (33.81 µs/it) | **21.99 ms (29.71 µs/it)** | 41.94 ms (56.67 µs/it) | 42.35 ms (57.23 µs/it) | **1.14×** |

---

# Tier 2 — Dense Direct Solvers (`cuSOLVER Dense` + `cuBLAS L2/L3`)

## Tier 2 Double Precision (`f64`)

### BLAS Level-2 (`gemv`, square $n \times n$)

| Op | Size (`n`) | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemv NoTrans` | 512 | 5.09 µs (413.8 GB/s) | 7.13 µs (295.4 GB/s) | 21.67 µs (97.2 GB/s) | 0.71× |
| `gemv Trans` | 512 | 4.94 µs (426.4 GB/s) | 6.30 µs (334.1 GB/s) | 17.91 µs (117.6 GB/s) | 0.78× |
| `gemv NoTrans` | 1,024 | 11.93 µs (704.4 GB/s) | **9.72 µs (865.1 GB/s)** | 31.57 µs (266.3 GB/s) | **1.23×** |
| `gemv Trans` | 1,024 | 12.16 µs (691.1 GB/s) | **10.12 µs (830.2 GB/s)** | 17.56 µs (478.8 GB/s) | **1.20×** |
| `gemv NoTrans` | 2,048 | 30.62 µs (1096.9 GB/s) | **29.36 µs (1143.8 GB/s)** | 42.26 µs (794.8 GB/s) | **1.04×** |
| `gemv Trans` | 2,048 | 37.44 µs (897.1 GB/s) | **30.36 µs (1106.5 GB/s)** | 41.16 µs (816.0 GB/s) | **1.23×** |
| `gemv NoTrans` | 4,096 | 251.68 µs (533.5 GB/s) | **246.11 µs (545.6 GB/s)** | 288.20 µs (465.9 GB/s) | **1.02×** |
| `gemv Trans` | 4,096 | 259.41 µs (517.6 GB/s) | **252.96 µs (530.8 GB/s)** | 292.13 µs (459.7 GB/s) | **1.03×** |

### BLAS Level-3 (`gemm`, `syrk`, `trsm`)

| Kernel | Shape | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemm` | 256×256×256 | 86.06 µs (389.9 GFLOP/s) | **83.80 µs (400.4 GFLOP/s)** | 109.30 µs (307.0 GFLOP/s) | **1.03×** |
| `gemm` | 512×512×512 | 665.00 µs (403.7 GFLOP/s) | **609.68 µs (440.3 GFLOP/s)** | **643.46 µs (417.2 GFLOP/s)** | **1.09×** |
| `gemm` | 1024×1024×1024 | 4,624.08 µs (464.4 GFLOP/s) | 4,682.41 µs (458.6 GFLOP/s) | 4,793.12 µs (448.0 GFLOP/s) | 0.99× |
| `gemm` | 2048×2048×2048 | 26,933.17 µs (637.9 GFLOP/s) | **24,424.22 µs (703.4 GFLOP/s)** | **24,658.30 µs (696.7 GFLOP/s)** | **1.10×** |
| `syrk` (Lower) | 256×256 | 65.68 µs (255.4 GFLOP/s) | **62.96 µs (266.5 GFLOP/s)** | 85.14 µs (197.1 GFLOP/s) | **1.04×** |
| `syrk` (Lower) | 512×512 | 503.76 µs (266.4 GFLOP/s) | **236.72 µs (567.0 GFLOP/s)** | **250.34 µs (536.1 GFLOP/s)** | **2.13×** |
| `syrk` (Lower) | 1024×1024 | 3,995.46 µs (268.7 GFLOP/s) | **1,800.39 µs (596.4 GFLOP/s)** | **1,863.90 µs (576.1 GFLOP/s)** | **2.22×** |
| `syrk` (Lower) | 2048×2048 | 15,840.12 µs (542.3 GFLOP/s) | **12,399.21 µs (692.8 GFLOP/s)** | **12,612.44 µs (681.1 GFLOP/s)** | **1.28×** |
| `trsm` (Left/Lower) | 256, `nrhs=64` | 247.54 µs (16.9 GFLOP/s) | **67.80 µs (61.9 GFLOP/s)** | **161.47 µs (26.0 GFLOP/s)** | **3.65×** |
| `trsm` (Left/Lower) | 512, `nrhs=64` | 620.22 µs (27.1 GFLOP/s) | **145.14 µs (115.6 GFLOP/s)** | **271.61 µs (61.8 GFLOP/s)** | **4.27×** |
| `trsm` (Left/Lower) | 1024, `nrhs=64` | 1,408.05 µs (47.7 GFLOP/s) | **379.58 µs (176.8 GFLOP/s)** | **559.30 µs (120.0 GFLOP/s)** | **3.71×** |

### Dense Cholesky (`potrf` Lower, device status & `potrs`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: |
| `potrf` | 256×256 | 758.09 µs (7.4 GFLOP/s) | **406.35 µs (13.8 GFLOP/s)** | **716.38 µs (7.8 GFLOP/s)** | **1.87×** |
| `potrf` | 512×512 | 1,667.60 µs (26.8 GFLOP/s) | **869.40 µs (51.5 GFLOP/s)** | **1,409.14 µs (31.7 GFLOP/s)** | **1.92×** |
| `potrf` | 1024×1024 | 3,490.23 µs (102.5 GFLOP/s) | **2,328.86 µs (153.7 GFLOP/s)** | **3,260.14 µs (109.8 GFLOP/s)** | **1.50×** |
| `potrf` | 2048×2048 | 7,407.56 µs (386.5 GFLOP/s) | 8,198.04 µs (349.3 GFLOP/s) | 10,041.70 µs (285.1 GFLOP/s) | **0.90×** |
| `potrs_vec` | 256 (`nrhs=1`) | 79.32 µs | 95.78 µs | 138.48 µs | 0.83× |
| `potrs_vec` | 512 (`nrhs=1`) | 140.15 µs | 188.07 µs | 244.53 µs | 0.75× |
| `potrs_vec` | 1024 (`nrhs=1`) | 262.41 µs | 374.48 µs | 491.34 µs | 0.70× |
| `potrs` | 256, `nrhs=64` | 492.92 µs | **130.64 µs** | **208.70 µs** | **3.77×** |
| `potrs` | 512, `nrhs=64` | 1,235.90 µs | **288.00 µs** | **424.60 µs** | **4.29×** |
| `potrs` | 1024, `nrhs=64` | 2,809.78 µs | **730.30 µs** | **1,034.07 µs** | **3.85×** |

### Blocked Householder QR (`geqrf` & `ormqr`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: |
| `geqrf` | 256×256 | 1,923.72 µs (11.6 GFLOP/s) | **1,796.85 µs (12.4 GFLOP/s)** | 2,311.42 µs (9.7 GFLOP/s) | **1.07×** |
| `geqrf` | 512×512 | 4,480.42 µs (39.9 GFLOP/s) | 4,502.42 µs (39.7 GFLOP/s) | 5,047.02 µs (35.5 GFLOP/s) | **1.00×** |
| `geqrf` | 1024×512 | 6,101.04 µs (73.3 GFLOP/s) | 8,138.71 µs (55.0 GFLOP/s) | 9,156.84 µs (48.9 GFLOP/s) | 0.75× |
| `geqrf` | 1024×1024 | 11,897.80 µs (120.3 GFLOP/s) | 14,119.33 µs (101.4 GFLOP/s) | 15,578.53 µs (91.9 GFLOP/s) | 0.84× |
| `ormqr` | 256×256, `r=64` | 480.25 µs | **353.58 µs** | 519.79 µs | **1.36×** |
| `ormqr` | 512×512, `r=64` | 1,202.64 µs | **724.21 µs** | **1,133.52 µs** | **1.66×** |
| `ormqr` | 1024×512, `r=64` | 1,324.86 µs | **920.40 µs** | 1,682.93 µs | **1.44×** |
| `ormqr` | 1024×1024, `r=64` | 2,520.16 µs | **1,600.20 µs** | **2,292.11 µs** | **1.57×** |

---

## Tier 2 Single Precision (`f32`)

> Note: On SM 8.9 (Ada Lovelace), `libresparse` compiles strict IEEE `f32` (`rel_err ~ 1e-7–1e-6`, no TF32 downcasting) portable SIMT FMA kernels using 128-bit `Vector<f32, 4>` (`LDG.128`/`LDS.128`/`STS.128`/`STG.128`), 16 KB XOR-swizzled double-buffered shared memory with software-pipelined `LDS.128`, in-register 4×4 warp transposes, compact 1D triangular dispatch, and Split-K — reaching **20.84 TFLOP/s on CUDA**, **18.54 TFLOP/s on Vulkan SPIR-V**, and **14.83 TFLOP/s on WGSL** (beating native cuBLAS on `syrk` for `n ≤ 1024` by **1.50×–2.11×** and matching it at `0.94×` at `n = 2048`). Delegating to `cubek-matmul 0.2` was evaluated and rejected: its strict IEEE `f32` unit strategies (`DoubleUnit`/`SimpleUnit`) were 1.4×–3.4× slower than our custom `vec4` kernels, while its Tensor Core `*Mma` strategies silently truncated inputs to 10-bit-mantissa TF32 (`rel_err ~ 1e-4–1e-3`).

### BLAS Level-2 (`gemv`, square $n \times n$)

| Op | Size (`n`) | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemv NoTrans` | 512 | 3.32 µs | 5.55 µs | 14.34 µs | 25.41 µs | 0.60× |
| `gemv Trans` | 512 | 3.28 µs | 5.37 µs | 13.43 µs | 19.71 µs | 0.61× |
| `gemv NoTrans` | 1,024 | 3.99 µs | 5.84 µs | 14.41 µs | 23.10 µs | 0.68× |
| `gemv Trans` | 1,024 | 3.72 µs | 4.88 µs | 12.20 µs | 14.31 µs | 0.76× |
| `gemv NoTrans` | 2,048 | 9.57 µs | 10.10 µs | 24.84 µs | 32.16 µs | **0.95×** |
| `gemv Trans` | 2,048 | 7.71 µs | 9.55 µs | 15.93 µs | 25.31 µs | 0.81× |
| `gemv NoTrans` | 4,096 | 89.16 µs (753 GB/s) | **38.81 µs (1730 GB/s)** | **69.63 µs (964 GB/s)** | 209.03 µs (321 GB/s) | **2.30×** |
| `gemv Trans` | 4,096 | 72.42 µs (927 GB/s) | **35.37 µs (1898 GB/s)** | **36.30 µs (1850 GB/s)** | 91.30 µs (735 GB/s) | **2.05×** |

### BLAS Level-3 (`gemm`, `syrk`, `trsm`)

| Kernel | Shape | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `gemm` | 256×256×256 | 7.43 µs (4.52 TFLOP/s) | 10.87 µs (3.09 TFLOP/s) | 22.42 µs (1.50 TFLOP/s) | 31.21 µs (1.08 TFLOP/s) | 0.68× |
| `gemm` | 512×512×512 | 20.46 µs (13.1 TFLOP/s) | 23.54 µs (11.40 TFLOP/s) | 42.00 µs (6.39 TFLOP/s) | 53.24 µs (5.04 TFLOP/s) | **0.87×** |
| `gemm` | 1024×1024×1024 | 94.07 µs (22.8 TFLOP/s) | 124.92 µs (17.19 TFLOP/s) | 177.61 µs (12.09 TFLOP/s) | 205.91 µs (10.43 TFLOP/s) | **0.75×** |
| `gemm` | 2048×2048×2048 | 590.96 µs (29.1 TFLOP/s) | 824.41 µs (20.84 TFLOP/s) | 926.45 µs (18.54 TFLOP/s) | 1,158.29 µs (14.83 TFLOP/s) | **0.72×** |
| `syrk` | 256×256 | 18.27 µs (0.92 TFLOP/s) | **9.01 µs (1.86 TFLOP/s)** | 23.62 µs (0.71 TFLOP/s) | 25.40 µs (0.66 TFLOP/s) | **2.03×** |
| `syrk` | 512×512 | 33.33 µs (4.03 TFLOP/s) | **15.77 µs (8.51 TFLOP/s)** | **30.30 µs (4.43 TFLOP/s)** | 42.51 µs (3.16 TFLOP/s) | **2.11×** |
| `syrk` | 1024×1024 | 90.20 µs (11.9 TFLOP/s) | **59.94 µs (17.91 TFLOP/s)** | 118.15 µs (9.09 TFLOP/s) | 121.23 µs (8.86 TFLOP/s) | **1.50×** |
| `syrk` | 2048×2048 | 388.38 µs (22.1 TFLOP/s) | 415.12 µs (20.69 TFLOP/s) | 517.61 µs (16.60 TFLOP/s) | 704.33 µs (12.20 TFLOP/s) | **0.94×** |
| `trsm` | 256, `nrhs=64` | 43.88 µs | **41.96 µs** | 88.25 µs | 199.21 µs | **1.05×** |
| `trsm` | 512, `nrhs=64` | 89.74 µs | 94.61 µs | 144.23 µs | 231.36 µs | **0.95×** |
| `trsm` | 1024, `nrhs=64` | 184.20 µs | **164.28 µs** | 261.59 µs | 369.72 µs | **1.12×** |

### Dense Cholesky & Householder QR (`f32`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `potrf` | 256×256 | 79.99 µs | 175.54 µs | 223.56 µs | 429.36 µs | 0.46× |
| `potrf` | 512×512 | 159.76 µs | 357.70 µs | 418.05 µs | 630.11 µs | 0.45× |
| `potrf` | 1024×1024 | 444.26 µs | 728.97 µs | 811.42 µs | 1,074.19 µs | 0.61× |
| `potrf` | 2048×2048 | 854.65 µs | 1,603.02 µs | 1,605.75 µs | 2,023.83 µs | 0.53× |
| `potrs_vec` | 1024 (`nrhs=1`) | — | 291.56 µs | 275.18 µs | 408.08 µs | — |
| `potrs` | 1024, `nrhs=64` | 366.74 µs | 382.20 µs | 492.28 µs | 635.17 µs | **0.96×** |
| `geqrf` | 256×256 | 548.06 µs | 1,053.57 µs | 1,033.05 µs | 1,344.73 µs | 0.52× |
| `geqrf` | 512×512 | 1,334.16 µs | 2,263.73 µs | 1,912.61 µs | 2,741.83 µs | 0.59× |
| `geqrf` | 1024×512 | 1,769.20 µs | 3,384.51 µs | 2,862.47 µs | 4,918.65 µs | 0.52× |
| `geqrf` | 1024×1024 | 3,640.10 µs | 4,834.05 µs | 4,753.18 µs | 7,795.48 µs | **0.75×** |
| `ormqr` | 256×256, `r=64` | 108.00 µs | 273.40 µs | 388.88 µs | 531.06 µs | 0.40× |
| `ormqr` | 512×512, `r=64` | 205.79 µs | 550.05 µs | 686.52 µs | 1,022.19 µs | 0.37× |
| `ormqr` | 1024×512, `r=64` | 213.95 µs | 699.47 µs | 831.18 µs | 1,963.21 µs | 0.31× |
| `ormqr` | 1024×1024, `r=64` | 413.71 µs | 1,011.05 µs | 1,375.95 µs | 2,858.92 µs | 0.41× |

---

# Tier 3 — Sparse Direct SPD Cholesky (`cuDSS` / `cuSOLVER Sparse` + `CUB` Radix Sort)

## Portable GPU 4-Bit LSD Radix Sort (`u32` `(key, val)` pairs, 32-bit full sort)

| Elements (`n`) | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) |
| ---: | ---: | ---: | ---: |
| 100,000 | **0.158 ms (633.1 Mkeys/s)** | 0.304 ms (328.7 Mkeys/s) | 0.310 ms (322.4 Mkeys/s) |
| 1,000,000 | **0.577 ms (1,733.9 Mkeys/s)** | 0.673 ms (1,486.9 Mkeys/s) | 0.703 ms (1,421.5 Mkeys/s) |
| 4,000,000 | **1.999 ms (2,000.8 Mkeys/s)** | 2.217 ms (1,803.9 Mkeys/s) | 2.218 ms (1,803.3 Mkeys/s) |

## Deterministic GPU COO-to-CSR Assembly (2D Poisson + 2× Duplicate Accumulation)

| Precision | Grid (`n`, COO triplets) | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) |
| --- | --- | ---: | ---: | ---: |
| `f64` | 100×100 (10K, 99.2K) | **0.247 ms (401.1 M/s)** | 0.651 ms (152.3 M/s) | — |
| `f64` | 200×200 (40K, 398.4K) | **0.356 ms (1,117.9 M/s)** | 0.814 ms (489.2 M/s) | — |
| `f64` | 300×300 (90K, 897.6K) | **0.916 ms (980.2 M/s)** | 1.371 ms (654.5 M/s) | — |
| `f32` | 100×100 (10K, 99.2K) | **0.306 ms (324.5 M/s)** | 0.515 ms (192.6 M/s) | 0.609 ms (162.8 M/s) |
| `f32` | 200×200 (40K, 398.4K) | **0.300 ms (1,325.9 M/s)** | 0.601 ms (663.3 M/s) | 0.754 ms (528.4 M/s) |
| `f32` | 300×300 (90K, 897.6K) | **0.549 ms (1,636.3 M/s)** | 0.896 ms (1,001.4 M/s) | 1.142 ms (786.2 M/s) |

## Level-Scheduled GPU CSR SpTRSV (`Lower`, `NonUnit`, 2D Poisson)

| Precision | Grid (`n`, levels) | Native `cusparseSpSV` | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs Native |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `f64` | 50×50 (2.5K, 99) | 0.184 ms | 0.196 ms | 0.225 ms | — | **0.94×** |
| `f64` | 100×100 (10K, 199) | 0.371 ms | 0.401 ms | 0.444 ms | — | **0.93×** |
| `f64` | 200×200 (40K, 399) | 1.148 ms | **0.872 ms** | **0.971 ms** | — | **1.32×** |
| `f32` | 50×50 (2.5K, 99) | 0.096 ms | 0.139 ms | 0.155 ms | 0.239 ms | 0.69× |
| `f32` | 100×100 (10K, 199) | 0.192 ms | 0.275 ms | 0.298 ms | 0.479 ms | 0.70× |
| `f32` | 200×200 (40K, 399) | 0.424 ms | 0.579 ms | 0.624 ms | 1.032 ms | 0.73× |

## Sparse Direct SPD Cholesky (`Ordering::Amd`, 2D 5-Point Poisson)

### Double Precision (`f64`)

| Grid (`n`, `nnz(L)`, levels, max front) | Phase | Native `cuSOLVER Sp` | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs Native |
| --- | --- | ---: | ---: | ---: | ---: |
| 32×32 (1,024, 12.2K, 6, 110) | Symbolic (AMD) | 7.59 ms | **1.35 ms** | **1.38 ms** | **5.62×** |
| 32×32 (1,024, 12.2K, 6, 110) | Numeric Factorize | 0.527 ms | 0.613 ms | 0.796 ms | **0.86×** |
| 32×32 (1,024, 12.2K, 6, 110) | Solve (1 RHS / 16 RHS) | 0.671 ms / — | **0.282 ms** / 0.323 ms | **0.398 ms** / 0.454 ms | **2.38×** |
| 64×64 (4,096, 69.5K, 8, 252) | Symbolic (AMD) | 15.05 ms | **5.04 ms** | **5.13 ms** | **2.99×** |
| 64×64 (4,096, 69.5K, 8, 252) | Numeric Factorize | 1.681 ms | 1.770 ms | 2.169 ms | **0.95×** |
| 64×64 (4,096, 69.5K, 8, 252) | Solve (1 RHS / 16 RHS) | 1.451 ms / — | **0.736 ms** / 0.892 ms | **0.779 ms** / 0.938 ms | **1.97×** |
| 100×100 (10,000, 198.7K, 10, 322) | Symbolic (AMD) | 60.17 ms | **11.68 ms** | **12.80 ms** | **5.15×** |
| 100×100 (10,000, 198.7K, 10, 322) | Numeric Factorize | 2.942 ms | **2.359 ms** | 3.149 ms | **1.25×** |
| 100×100 (10,000, 198.7K, 10, 322) | Solve (1 RHS / 16 RHS) | 2.744 ms / — | **1.511 ms** / 1.910 ms | **1.562 ms** / 2.000 ms | **1.82×** |
| 150×150 (22,500, 560.3K, 12, 458) | Symbolic (AMD) | 255.10 ms | **27.31 ms** | **30.14 ms** | **9.34×** |
| 150×150 (22,500, 560.3K, 12, 458) | Numeric Factorize | 6.372 ms | **4.404 ms** | **5.806 ms** | **1.45×** |
| 150×150 (22,500, 560.3K, 12, 458) | Solve (1 RHS / 16 RHS) | 4.467 ms / — | **3.041 ms** / 4.028 ms | **3.199 ms** / 4.248 ms | **1.47×** |

### Single Precision (`f32`)

| Grid (`n`, `nnz(L)`) | Phase | Native `cuSOLVER Sp` | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs Native |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32×32 (1,024, 12.2K) | Symbolic (AMD) | 2.41 ms | **1.37 ms** | **1.58 ms** | **1.53 ms** | **1.76×** |
| 32×32 (1,024, 12.2K) | Numeric Factorize | 0.317 ms | **0.255 ms** | 0.329 ms | 0.358 ms | **1.24×** |
| 32×32 (1,024, 12.2K) | Solve (1 RHS / 16 RHS) | 0.365 ms / — | **0.167 ms** / 0.189 ms | **0.210 ms** / 0.213 ms | **0.245 ms** / 0.274 ms | **2.19×** |
| 64×64 (4,096, 69.5K) | Symbolic (AMD) | 14.00 ms | **5.46 ms** | **5.65 ms** | **5.44 ms** | **2.56×** |
| 64×64 (4,096, 69.5K) | Numeric Factorize | 1.010 ms | **0.760 ms** | **0.991 ms** | 1.072 ms | **1.33×** |
| 64×64 (4,096, 69.5K) | Solve (1 RHS / 16 RHS) | 1.107 ms / — | **0.371 ms** / 0.425 ms | **0.404 ms** / 0.462 ms | **0.574 ms** / 0.640 ms | **2.98×** |
| 100×100 (10,000, 198.7K) | Symbolic (AMD) | 59.11 ms | **12.35 ms** | **13.39 ms** | **13.32 ms** | **4.79×** |
| 100×100 (10,000, 198.7K) | Numeric Factorize | 2.436 ms | **1.132 ms** | **1.538 ms** | **1.501 ms** | **2.15×** |
| 100×100 (10,000, 198.7K) | Solve (1 RHS / 16 RHS) | 2.149 ms / — | **0.660 ms** / 0.813 ms | **0.748 ms** / 0.874 ms | **0.844 ms** / 0.998 ms | **3.26×** |
| 150×150 (22,500, 560.3K) | Symbolic (AMD) | 235.33 ms | **28.38 ms** | **29.15 ms** | **29.31 ms** | **8.29×** |
| 150×150 (22,500, 560.3K) | Numeric Factorize | 5.351 ms | **1.569 ms** | **2.135 ms** | **2.044 ms** | **3.41×** |
| 150×150 (22,500, 560.3K) | Solve (1 RHS / 16 RHS) | 3.644 ms / — | **1.308 ms** / 1.658 ms | **1.568 ms** / 1.784 ms | **1.700 ms** / 2.069 ms | **2.79×** |

---

## Reproducing

```bash
# libresparse Tier 1, Tier 2 & Tier 3 benchmarks
cargo bench --bench tier1 --features cuda
cargo bench --bench tier1 --features wgpu-spirv
cargo bench --bench tier1 --features wgpu

cargo bench --bench tier2 --features cuda
cargo bench --bench tier2 --features wgpu-spirv
cargo bench --bench tier2 --features wgpu

cargo bench --bench tier3 --features cuda
cargo bench --bench tier3 --features wgpu-spirv
cargo bench --bench tier3 --features wgpu

# Native NVIDIA cuBLAS + cuSPARSE Tier 1 baseline
g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/cuda_baseline.cpp -lcudart -lcublas -lcusparse -lnvrtc -lcuda \
  -o target/cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/cuda_baseline

# Native NVIDIA cuBLAS + cuSOLVER Tier 2 baseline
g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/tier2_cuda_baseline.cpp -lcudart -lcublas -lcusolver \
  -o target/tier2_cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/tier2_cuda_baseline

# Native NVIDIA cuSPARSE SpSV + cuSOLVER Sparse Tier 3 baseline
g++ -O3 -std=c++17 -Wno-deprecated-declarations -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/tier3_cuda_baseline.cpp -lcudart -lcusparse -lcusolver \
  -o target/tier3_cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/tier3_cuda_baseline
```
