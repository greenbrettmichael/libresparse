# Benchmark Results

Head-to-head benchmarks of `libresparse` (`--features cuda`, `--features wgpu-spirv`, `--features wgpu`) against single-threaded Rust CPU and native NVIDIA **cuBLAS + cuSPARSE + cuSOLVER (CUDA 12.8)**.

## Environment & Methodology

- **GPU**: NVIDIA GeForce RTX 4090 Laptop GPU (SM 8.9, 76 SMs, 64 MB L2, 576 GB/s GDDR6 peak)
- **Driver / Toolkit**: NVIDIA driver `595.112.07`, CUDA `12.8` (`libcublas`, `libcusparse`, `libcusolver`, `libcudart`, `libnvrtc`)
- **Toolchain**: `rustc 1.92.0`, `cubecl 0.10.0`, `g++ 15 -O3 -std=c++17`
- **Methodology**:
  - **Tier 1** ([tier1.rs](tier1.rs) vs [cuda_baseline.cpp](cuda_baseline.cpp)): identical 2D 5-point Poisson CSR matrices (`4` on diagonal, `-1` on 4-neighbors), identical RHS/input vectors, identical tolerances (`rtol = 1e-6` for `f64`, `1e-5` for `f32`), and `check_interval = 10`. Native cuBLAS reductions run in `CUBLAS_POINTER_MODE_DEVICE`; native PCG uses `CUSPARSE_SPMV_CSR_ALG1` (deterministic CSR) and NVRTC-compiled fused PCG update kernels.
  - **Tier 2** ([tier2.rs](tier2.rs) vs [tier2_cuda_baseline.cpp](tier2_cuda_baseline.cpp)): identical deterministic column-major matrices, diagonally-dominant SPD systems for Cholesky (`potrf` + `potrs`), and well-conditioned rectangular/square systems for Householder QR (`geqrf` + `ormqr`). Both `libresparse` (`potrf_device_status`) and `cusolverDn{D,S}potrf` keep status buffers on device with zero host sync inside timed loops.
  - Every benchmark runs warmup iterations followed by **5 timed samples** (3 samples for `500×500` PCG), reporting the **median** latency and effective throughput (GB/s or GFLOP/s).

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
| `gemv NoTrans` | 512 | 5.09 µs (413.8 GB/s) | 9.03 µs (233.1 GB/s) | 27.09 µs (77.7 GB/s) | 0.56× |
| `gemv Trans` | 512 | 4.94 µs (426.4 GB/s) | 10.70 µs (196.7 GB/s) | 25.85 µs (81.5 GB/s) | 0.46× |
| `gemv NoTrans` | 1,024 | 11.93 µs (704.4 GB/s) | 13.88 µs (605.6 GB/s) | 26.58 µs (316.2 GB/s) | 0.86× |
| `gemv Trans` | 1,024 | 12.16 µs (691.1 GB/s) | 22.64 µs (371.3 GB/s) | 25.49 µs (329.7 GB/s) | 0.54× |
| `gemv NoTrans` | 2,048 | 30.62 µs (1096.9 GB/s) | **29.28 µs (1147.0 GB/s)** | 38.37 µs (875.4 GB/s) | **1.05×** |
| `gemv Trans` | 2,048 | 37.44 µs (897.1 GB/s) | 50.44 µs (665.9 GB/s) | 45.68 µs (735.2 GB/s) | 0.74× |
| `gemv NoTrans` | 4,096 | 251.68 µs (533.5 GB/s) | **249.26 µs (538.7 GB/s)** | 287.45 µs (467.2 GB/s) | **1.01×** |
| `gemv Trans` | 4,096 | 259.41 µs (517.6 GB/s) | **251.82 µs (533.3 GB/s)** | 291.19 µs (461.2 GB/s) | **1.03×** |

### BLAS Level-3 (`gemm`, `syrk`, `trsm`)

| Kernel | Shape | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemm` | 256×256×256 | 86.06 µs (389.9 GFLOP/s) | **83.25 µs (403.1 GFLOP/s)** | 105.21 µs (318.9 GFLOP/s) | **1.03×** |
| `gemm` | 512×512×512 | 665.00 µs (403.7 GFLOP/s) | **609.55 µs (440.4 GFLOP/s)** | **644.82 µs (416.3 GFLOP/s)** | **1.09×** |
| `gemm` | 1024×1024×1024 | 4,624.08 µs (464.4 GFLOP/s) | 4,680.14 µs (458.9 GFLOP/s) | 4,683.43 µs (458.5 GFLOP/s) | 0.99× |
| `gemm` | 2048×2048×2048 | 26,933.17 µs (637.9 GFLOP/s) | **24,439.18 µs (703.0 GFLOP/s)** | **24,684.95 µs (696.0 GFLOP/s)** | **1.10×** |
| `syrk` (Lower) | 256×256 | 65.68 µs (255.4 GFLOP/s) | **63.32 µs (265.0 GFLOP/s)** | 85.59 µs (196.0 GFLOP/s) | **1.04×** |
| `syrk` (Lower) | 512×512 | 503.76 µs (266.4 GFLOP/s) | **235.99 µs (568.7 GFLOP/s)** | **250.92 µs (534.9 GFLOP/s)** | **2.13×** |
| `syrk` (Lower) | 1024×1024 | 3,995.46 µs (268.7 GFLOP/s) | **1,803.33 µs (595.4 GFLOP/s)** | **1,872.93 µs (573.3 GFLOP/s)** | **2.22×** |
| `syrk` (Lower) | 2048×2048 | 15,840.12 µs (542.3 GFLOP/s) | **12,395.73 µs (693.0 GFLOP/s)** | **12,593.42 µs (682.1 GFLOP/s)** | **1.28×** |
| `trsm` (Left/Lower) | 256, `nrhs=64` | 247.54 µs (16.9 GFLOP/s) | **162.12 µs (25.9 GFLOP/s)** | 372.34 µs (11.3 GFLOP/s) | **1.53×** |
| `trsm` (Left/Lower) | 512, `nrhs=64` | 620.22 µs (27.1 GFLOP/s) | **314.99 µs (53.3 GFLOP/s)** | **561.05 µs (29.9 GFLOP/s)** | **1.97×** |
| `trsm` (Left/Lower) | 1024, `nrhs=64` | 1,408.05 µs (47.7 GFLOP/s) | **581.54 µs (115.4 GFLOP/s)** | **869.71 µs (77.2 GFLOP/s)** | **2.42×** |

### Dense Cholesky (`potrf` Lower, device status & `potrs`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: |
| `potrf` | 256×256 | 758.09 µs (7.4 GFLOP/s) | **586.41 µs (9.5 GFLOP/s)** | 1,002.09 µs (5.6 GFLOP/s) | **1.29×** |
| `potrf` | 512×512 | 1,667.60 µs (26.8 GFLOP/s) | **1,184.45 µs (37.8 GFLOP/s)** | **1,652.36 µs (27.1 GFLOP/s)** | **1.41×** |
| `potrf` | 1024×1024 | 3,490.23 µs (102.5 GFLOP/s) | **2,940.39 µs (121.7 GFLOP/s)** | 3,796.95 µs (94.3 GFLOP/s) | **1.19×** |
| `potrf` | 2048×2048 | 7,407.56 µs (386.5 GFLOP/s) | 9,377.42 µs (305.3 GFLOP/s) | 11,290.47 µs (253.6 GFLOP/s) | 0.79× |
| `potrs_vec` | 256 (`nrhs=1`) | 79.32 µs | 117.43 µs | 180.01 µs | 0.68× |
| `potrs_vec` | 512 (`nrhs=1`) | 140.15 µs | 235.71 µs | 392.53 µs | 0.59× |
| `potrs_vec` | 1024 (`nrhs=1`) | 262.41 µs | 481.85 µs | 777.36 µs | 0.54× |
| `potrs` | 256, `nrhs=64` | 492.92 µs | **293.74 µs** | 617.68 µs | **1.68×** |
| `potrs` | 512, `nrhs=64` | 1,235.90 µs | **566.20 µs** | **849.58 µs** | **2.18×** |
| `potrs` | 1024, `nrhs=64` | 2,809.78 µs | **1,106.47 µs** | **1,535.55 µs** | **2.54×** |

### Blocked Householder QR (`geqrf` & `ormqr`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: |
| `geqrf` | 256×256 | 1,923.72 µs (11.6 GFLOP/s) | 1,963.03 µs (11.4 GFLOP/s) | 2,388.51 µs (9.4 GFLOP/s) | **0.98×** |
| `geqrf` | 512×512 | 4,480.42 µs (39.9 GFLOP/s) | 4,723.79 µs (37.9 GFLOP/s) | 5,309.66 µs (33.7 GFLOP/s) | 0.95× |
| `geqrf` | 1024×512 | 6,101.04 µs (73.3 GFLOP/s) | 8,250.62 µs (54.2 GFLOP/s) | 9,072.33 µs (49.3 GFLOP/s) | 0.74× |
| `geqrf` | 1024×1024 | 11,897.80 µs (120.3 GFLOP/s) | 14,419.27 µs (99.3 GFLOP/s) | 15,815.75 µs (90.5 GFLOP/s) | 0.83× |
| `ormqr` | 256×256, `r=64` | 480.25 µs | 603.55 µs | 832.15 µs | 0.80× |
| `ormqr` | 512×512, `r=64` | 1,202.64 µs | **1,113.99 µs** | 1,444.10 µs | **1.08×** |
| `ormqr` | 1024×512, `r=64` | 1,324.86 µs | **1,125.53 µs** | 1,515.31 µs | **1.18×** |
| `ormqr` | 1024×1024, `r=64` | 2,520.16 µs | **2,178.68 µs** | **2,462.07 µs** | **1.16×** |

---

## Tier 2 Single Precision (`f32`)

> Note: On SM 8.9 (Ada Lovelace), `libresparse` compiles strict IEEE `f32` (`rel_err ~ 1e-7–1e-6`, no TF32 downcasting) portable SIMT FMA kernels using 128-bit `Vector<f32, 4>` (`LDG.128`/`LDS.128`/`STS.128`/`STG.128`), 16 KB XOR-swizzled double-buffered shared memory with software-pipelined `LDS.128`, in-register 4×4 warp transposes, compact 1D triangular dispatch, and Split-K — reaching **21.11 TFLOP/s on CUDA**, **18.59 TFLOP/s on Vulkan SPIR-V**, and **15.06 TFLOP/s on WGSL** (beating native cuBLAS on `syrk` for `n ≤ 1024` by **1.48×–2.09×** and matching it at `0.92×` at `n = 2048`). Delegating to `cubek-matmul 0.2` was evaluated and rejected: its strict IEEE `f32` unit strategies (`DoubleUnit`/`SimpleUnit`) were 1.4×–3.4× slower than our custom `vec4` kernels, while its Tensor Core `*Mma` strategies silently truncated inputs to 10-bit-mantissa TF32 (`rel_err ~ 1e-4–1e-3`).

### BLAS Level-2 (`gemv`, square $n \times n$)

| Op | Size (`n`) | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemv NoTrans` | 512 | 3.32 µs | 6.37 µs | 12.29 µs | 30.70 µs | 0.52× |
| `gemv Trans` | 512 | 3.28 µs | 4.87 µs | 11.72 µs | 11.92 µs | 0.67× |
| `gemv NoTrans` | 1,024 | 3.99 µs | 8.62 µs | 16.56 µs | 39.60 µs | 0.46× |
| `gemv Trans` | 1,024 | 3.72 µs | 6.26 µs | 14.28 µs | 14.28 µs | 0.59× |
| `gemv NoTrans` | 2,048 | 9.57 µs | 14.09 µs | 30.68 µs | 66.35 µs | 0.68× |
| `gemv Trans` | 2,048 | 7.71 µs | 11.00 µs | 15.83 µs | 25.21 µs | 0.70× |
| `gemv NoTrans` | 4,096 | 89.16 µs (753 GB/s) | **38.96 µs (1724 GB/s)** | **66.10 µs (1016 GB/s)** | 190.15 µs (353 GB/s) | **2.29×** |
| `gemv Trans` | 4,096 | 72.42 µs (927 GB/s) | **34.50 µs (1946 GB/s)** | **37.02 µs (1814 GB/s)** | 74.26 µs (904 GB/s) | **2.10×** |

### BLAS Level-3 (`gemm`, `syrk`, `trsm`)

| Kernel | Shape | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `gemm` | 256×256×256 | 7.43 µs (4.52 TFLOP/s) | 10.67 µs (3.14 TFLOP/s) | 24.14 µs (1.39 TFLOP/s) | 28.75 µs (1.17 TFLOP/s) | 0.70× |
| `gemm` | 512×512×512 | 20.46 µs (13.1 TFLOP/s) | 24.19 µs (11.10 TFLOP/s) | 42.52 µs (6.31 TFLOP/s) | 51.95 µs (5.17 TFLOP/s) | **0.85×** |
| `gemm` | 1024×1024×1024 | 94.07 µs (22.8 TFLOP/s) | 125.25 µs (17.14 TFLOP/s) | 173.42 µs (12.38 TFLOP/s) | 214.41 µs (10.02 TFLOP/s) | **0.75×** |
| `gemm` | 2048×2048×2048 | 590.96 µs (29.1 TFLOP/s) | 813.86 µs (21.11 TFLOP/s) | 923.96 µs (18.59 TFLOP/s) | 1,140.95 µs (15.06 TFLOP/s) | **0.73×** |
| `syrk` | 256×256 | 18.27 µs (0.92 TFLOP/s) | **10.51 µs (1.60 TFLOP/s)** | 24.19 µs (0.69 TFLOP/s) | 27.40 µs (0.61 TFLOP/s) | **1.74×** |
| `syrk` | 512×512 | 33.33 µs (4.03 TFLOP/s) | **15.97 µs (8.41 TFLOP/s)** | **31.52 µs (4.26 TFLOP/s)** | 41.41 µs (3.24 TFLOP/s) | **2.09×** |
| `syrk` | 1024×1024 | 90.20 µs (11.9 TFLOP/s) | **60.81 µs (17.66 TFLOP/s)** | 102.63 µs (10.46 TFLOP/s) | 129.39 µs (8.30 TFLOP/s) | **1.48×** |
| `syrk` | 2048×2048 | 388.38 µs (22.1 TFLOP/s) | 421.27 µs (20.39 TFLOP/s) | 526.28 µs (16.32 TFLOP/s) | 637.19 µs (13.48 TFLOP/s) | **0.92×** |
| `trsm` | 256, `nrhs=64` | 43.88 µs | 114.92 µs | 259.95 µs | 210.93 µs | 0.38× |
| `trsm` | 512, `nrhs=64` | 89.74 µs | 179.19 µs | 335.56 µs | 393.57 µs | 0.50× |
| `trsm` | 1024, `nrhs=64` | 184.20 µs | 306.74 µs | 522.12 µs | 652.51 µs | 0.60× |

### Dense Cholesky & Householder QR (`f32`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `potrf` | 256×256 | 79.99 µs | 340.43 µs | 433.15 µs | 587.84 µs | 0.23× |
| `potrf` | 512×512 | 159.76 µs | 653.90 µs | 774.56 µs | 946.61 µs | 0.24× |
| `potrf` | 1024×1024 | 444.26 µs | 1,322.85 µs | 1,362.78 µs | 1,842.68 µs | 0.34× |
| `potrf` | 2048×2048 | 854.65 µs | 2,769.55 µs | 2,638.25 µs | 3,438.64 µs | 0.31× |
| `potrs_vec` | 1024 (`nrhs=1`) | — | 320.20 µs | 351.66 µs | 555.79 µs | — |
| `potrs` | 1024, `nrhs=64` | 366.74 µs | 574.06 µs | 943.57 µs | 1,031.26 µs | **0.64×** |
| `geqrf` | 256×256 | 548.06 µs | 1,157.82 µs | 1,069.04 µs | 1,658.03 µs | 0.47× |
| `geqrf` | 512×512 | 1,334.16 µs | 2,572.44 µs | 2,097.59 µs | 3,171.56 µs | 0.52× |
| `geqrf` | 1024×512 | 1,769.20 µs | 3,897.48 µs | 3,183.51 µs | 5,217.74 µs | 0.45× |
| `geqrf` | 1024×1024 | 3,640.10 µs | 5,628.06 µs | 4,538.16 µs | 7,291.23 µs | **0.65×** |
| `ormqr` | 256×256, `r=64` | 108.00 µs | 356.72 µs | 533.39 µs | 710.85 µs | 0.30× |
| `ormqr` | 512×512, `r=64` | 205.79 µs | 680.78 µs | 907.84 µs | 1,146.56 µs | 0.30× |
| `ormqr` | 1024×512, `r=64` | 213.95 µs | 730.84 µs | 960.83 µs | 1,269.35 µs | 0.29× |
| `ormqr` | 1024×1024, `r=64` | 413.71 µs | 1,175.89 µs | 1,681.04 µs | 1,944.05 µs | 0.35× |

---

## Reproducing

```bash
# libresparse Tier 1 & Tier 2 benchmarks
cargo bench --bench tier1 --features cuda
cargo bench --bench tier1 --features wgpu-spirv
cargo bench --bench tier1 --features wgpu

cargo bench --bench tier2 --features cuda
cargo bench --bench tier2 --features wgpu-spirv
cargo bench --bench tier2 --features wgpu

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
```
