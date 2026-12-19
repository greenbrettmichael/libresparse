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
| `gemv NoTrans` | 512 | 5.09 µs (413.8 GB/s) | 9.20 µs (228.8 GB/s) | 22.87 µs (92.1 GB/s) | 0.55× |
| `gemv Trans` | 512 | 4.94 µs (426.4 GB/s) | 10.89 µs (193.2 GB/s) | 25.46 µs (82.7 GB/s) | 0.45× |
| `gemv NoTrans` | 1,024 | 11.93 µs (704.4 GB/s) | 13.65 µs (615.6 GB/s) | 25.75 µs (326.5 GB/s) | 0.87× |
| `gemv Trans` | 1,024 | 12.16 µs (691.1 GB/s) | 22.60 µs (371.9 GB/s) | 24.77 µs (339.4 GB/s) | 0.54× |
| `gemv NoTrans` | 2,048 | 30.62 µs (1096.9 GB/s) | **29.42 µs (1141.5 GB/s)** | 40.50 µs (829.2 GB/s) | **1.04×** |
| `gemv Trans` | 2,048 | 37.44 µs (897.1 GB/s) | 50.88 µs (660.1 GB/s) | 48.67 µs (690.1 GB/s) | 0.74× |
| `gemv NoTrans` | 4,096 | 251.68 µs (533.5 GB/s) | **248.79 µs (539.7 GB/s)** | 303.42 µs (442.6 GB/s) | **1.01×** |
| `gemv Trans` | 4,096 | 259.41 µs (517.6 GB/s) | **249.84 µs (537.5 GB/s)** | 294.30 µs (456.3 GB/s) | **1.04×** |

### BLAS Level-3 (`gemm`, `syrk`, `trsm`)

| Kernel | Shape | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemm` | 256×256×256 | 86.06 µs (389.9 GFLOP/s) | **83.36 µs (402.5 GFLOP/s)** | 110.45 µs (303.8 GFLOP/s) | **1.03×** |
| `gemm` | 512×512×512 | 665.00 µs (403.7 GFLOP/s) | **610.09 µs (440.0 GFLOP/s)** | 647.64 µs (414.5 GFLOP/s) | **1.09×** |
| `gemm` | 1024×1024×1024 | 4,624.08 µs (464.4 GFLOP/s) | 4,686.93 µs (458.2 GFLOP/s) | **3,923.59 µs (547.3 GFLOP/s)** | 0.99× |
| `gemm` | 2048×2048×2048 | 26,933.17 µs (637.9 GFLOP/s) | **24,436.61 µs (703.0 GFLOP/s)** | **24,795.80 µs (692.9 GFLOP/s)** | **1.10×** |
| `syrk` (Lower) | 256×256 | 65.68 µs (255.4 GFLOP/s) | **62.93 µs (266.6 GFLOP/s)** | 81.97 µs (204.7 GFLOP/s) | **1.04×** |
| `syrk` (Lower) | 512×512 | 503.76 µs (266.4 GFLOP/s) | **352.92 µs (380.3 GFLOP/s)** | **364.51 µs (368.2 GFLOP/s)** | **1.43×** |
| `syrk` (Lower) | 1024×1024 | 3,995.46 µs (268.7 GFLOP/s) | **2,682.81 µs (400.2 GFLOP/s)** | **2,767.51 µs (388.0 GFLOP/s)** | **1.49×** |
| `syrk` (Lower) | 2048×2048 | 15,840.12 µs (542.3 GFLOP/s) | **12,404.68 µs (692.5 GFLOP/s)** | **12,619.65 µs (680.7 GFLOP/s)** | **1.28×** |
| `trsm` (Left/Lower) | 256, `nrhs=64` | 247.54 µs (16.9 GFLOP/s) | 281.94 µs (14.9 GFLOP/s) | 468.54 µs (9.0 GFLOP/s) | 0.88× |
| `trsm` (Left/Lower) | 512, `nrhs=64` | 620.22 µs (27.1 GFLOP/s) | **562.17 µs (29.8 GFLOP/s)** | 909.83 µs (18.4 GFLOP/s) | **1.10×** |
| `trsm` (Left/Lower) | 1024, `nrhs=64` | 1,408.05 µs (47.7 GFLOP/s) | **1,084.88 µs (61.9 GFLOP/s)** | 1,593.68 µs (42.1 GFLOP/s) | **1.30×** |

### Dense Cholesky (`potrf` Lower, device status & `potrs`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: |
| `potrf` | 256×256 | 758.09 µs (7.4 GFLOP/s) | **618.10 µs (9.0 GFLOP/s)** | 1,034.54 µs (5.4 GFLOP/s) | **1.23×** |
| `potrf` | 512×512 | 1,667.60 µs (26.8 GFLOP/s) | **1,292.46 µs (34.6 GFLOP/s)** | 1,785.70 µs (25.1 GFLOP/s) | **1.29×** |
| `potrf` | 1024×1024 | 3,490.23 µs (102.5 GFLOP/s) | 3,520.72 µs (101.7 GFLOP/s) | 4,300.79 µs (83.2 GFLOP/s) | **0.99×** |
| `potrf` | 2048×2048 | 7,407.56 µs (386.5 GFLOP/s) | 10,362.35 µs (276.3 GFLOP/s) | 12,384.76 µs (231.2 GFLOP/s) | 0.71× |
| `potrs_vec` | 256 (`nrhs=1`) | 79.32 µs | 268.77 µs | 510.68 µs | 0.30× |
| `potrs_vec` | 512 (`nrhs=1`) | 140.15 µs | 509.34 µs | 888.20 µs | 0.28× |
| `potrs_vec` | 1024 (`nrhs=1`) | 262.41 µs | 1,037.14 µs | 1,409.11 µs | 0.25× |
| `potrs` | 256, `nrhs=64` | 492.92 µs | 557.67 µs | 807.14 µs | 0.88× |
| `potrs` | 512, `nrhs=64` | 1,235.90 µs | **1,096.16 µs** | 1,445.98 µs | **1.13×** |
| `potrs` | 1024, `nrhs=64` | 2,809.78 µs | **2,158.88 µs** | **2,683.69 µs** | **1.30×** |

### Blocked Householder QR (`geqrf` & `ormqr`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: |
| `geqrf` | 256×256 | 1,923.72 µs (11.6 GFLOP/s) | 1,944.12 µs (11.5 GFLOP/s) | 2,283.74 µs (9.8 GFLOP/s) | **0.99×** |
| `geqrf` | 512×512 | 4,480.42 µs (39.9 GFLOP/s) | 4,687.35 µs (38.2 GFLOP/s) | 5,173.46 µs (34.6 GFLOP/s) | 0.96× |
| `geqrf` | 1024×512 | 6,101.04 µs (73.3 GFLOP/s) | 8,208.20 µs (54.5 GFLOP/s) | 9,126.05 µs (49.0 GFLOP/s) | 0.74× |
| `geqrf` | 1024×1024 | 11,897.80 µs (120.3 GFLOP/s) | 14,333.06 µs (99.9 GFLOP/s) | 15,689.29 µs (91.3 GFLOP/s) | 0.83× |
| `ormqr` | 256×256, `r=64` | 480.25 µs | 599.64 µs | 868.41 µs | 0.80× |
| `ormqr` | 512×512, `r=64` | 1,202.64 µs | **1,103.69 µs** | 1,441.12 µs | **1.09×** |
| `ormqr` | 1024×512, `r=64` | 1,324.86 µs | **1,116.23 µs** | 1,701.76 µs | **1.19×** |
| `ormqr` | 1024×1024, `r=64` | 2,520.16 µs | **2,156.64 µs** | 2,560.92 µs | **1.17×** |

---

## Tier 2 Single Precision (`f32`)

> Note: On SM 8.9 (Ada Lovelace), native cuBLAS `f32` BLAS-3 kernels leverage hand-tuned SASS / Tensor Core paths (~29 TFLOP/s peak), whereas `libresparse` compiles portable SIMT FMA kernels (~9.3 TFLOP/s on CUDA, ~9.0 TFLOP/s on Vulkan SPIR-V, ~5.8 TFLOP/s on WGSL).

### BLAS Level-2 (`gemv`, square $n \times n$)

| Op | Size (`n`) | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemv NoTrans` | 512 | 3.32 µs | 6.35 µs | 15.38 µs | 32.63 µs | 0.52× |
| `gemv Trans` | 512 | 3.28 µs | 4.71 µs | 11.40 µs | 15.15 µs | 0.70× |
| `gemv NoTrans` | 1,024 | 3.99 µs | 8.54 µs | 18.46 µs | 40.35 µs | 0.47× |
| `gemv Trans` | 1,024 | 3.72 µs | 6.22 µs | 12.79 µs | 14.65 µs | 0.60× |
| `gemv NoTrans` | 2,048 | 9.57 µs | 14.70 µs | 28.70 µs | 66.37 µs | 0.65× |
| `gemv Trans` | 2,048 | 7.71 µs | 11.60 µs | 16.27 µs | 33.08 µs | 0.66× |
| `gemv NoTrans` | 4,096 | 89.16 µs (753 GB/s) | **38.94 µs (1724 GB/s)** | **70.81 µs (948 GB/s)** | 210.14 µs (320 GB/s) | **2.29×** |
| `gemv Trans` | 4,096 | 72.42 µs (927 GB/s) | **34.54 µs (1944 GB/s)** | **35.65 µs (1883 GB/s)** | 86.13 µs (780 GB/s) | **2.10×** |

### BLAS Level-3 (`gemm`, `syrk`, `trsm`)

| Kernel | Shape | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `gemm` | 256×256×256 | 7.43 µs (4.52 TFLOP/s) | 14.57 µs (2.30 TFLOP/s) | 24.24 µs (1.38 TFLOP/s) | 48.42 µs (0.69 TFLOP/s) | 0.51× |
| `gemm` | 512×512×512 | 20.46 µs (13.1 TFLOP/s) | 42.72 µs (6.28 TFLOP/s) | 67.32 µs (3.99 TFLOP/s) | 118.15 µs (2.27 TFLOP/s) | 0.48× |
| `gemm` | 1024×1024×1024 | 94.07 µs (22.8 TFLOP/s) | 288.46 µs (7.44 TFLOP/s) | 330.16 µs (6.50 TFLOP/s) | 555.48 µs (3.87 TFLOP/s) | 0.33× |
| `gemm` | 2048×2048×2048 | 590.96 µs (29.1 TFLOP/s) | 1,841.08 µs (9.33 TFLOP/s) | 1,911.15 µs (8.99 TFLOP/s) | 2,972.32 µs (5.78 TFLOP/s) | 0.32× |
| `syrk` | 256×256 | 18.27 µs (0.92 TFLOP/s) | **14.37 µs (1.17 TFLOP/s)** | 26.76 µs (0.63 TFLOP/s) | 52.03 µs (0.32 TFLOP/s) | **1.27×** |
| `syrk` | 512×512 | 33.33 µs (4.03 TFLOP/s) | 62.80 µs (2.14 TFLOP/s) | 65.91 µs (2.04 TFLOP/s) | 108.76 µs (1.23 TFLOP/s) | 0.53× |
| `syrk` | 1024×1024 | 90.20 µs (11.9 TFLOP/s) | 214.79 µs (5.00 TFLOP/s) | 294.49 µs (3.65 TFLOP/s) | 420.44 µs (2.55 TFLOP/s) | 0.42× |
| `syrk` | 2048×2048 | 388.38 µs (22.1 TFLOP/s) | 932.90 µs (9.21 TFLOP/s) | 1,099.92 µs (7.81 TFLOP/s) | 1,620.71 µs (5.30 TFLOP/s) | 0.42× |
| `trsm` | 256, `nrhs=64` | 43.88 µs | 133.81 µs | 267.46 µs | 341.13 µs | 0.33× |
| `trsm` | 512, `nrhs=64` | 89.74 µs | 249.90 µs | 453.90 µs | 728.95 µs | 0.36× |
| `trsm` | 1024, `nrhs=64` | 184.20 µs | 449.51 µs | 734.44 µs | 1,133.03 µs | 0.41× |

### Dense Cholesky & Householder QR (`f32`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `potrf` | 256×256 | 79.99 µs | 309.28 µs | 602.21 µs | 763.97 µs | 0.26× |
| `potrf` | 512×512 | 159.76 µs | 602.22 µs | 906.57 µs | 1,222.28 µs | 0.27× |
| `potrf` | 1024×1024 | 444.26 µs | 1,243.35 µs | 1,711.22 µs | 2,366.99 µs | 0.36× |
| `potrf` | 2048×2048 | 854.65 µs | 2,777.18 µs | 3,542.48 µs | 5,087.88 µs | 0.31× |
| `potrs` | 1024, `nrhs=64` | 366.74 µs | 868.41 µs | 1,195.58 µs | 2,026.09 µs | 0.42× |
| `geqrf` | 256×256 | 548.06 µs | 1,196.79 µs | 1,115.18 µs | 1,595.99 µs | 0.46× |
| `geqrf` | 512×512 | 1,334.16 µs | 2,873.83 µs | 2,449.80 µs | 3,540.61 µs | 0.46× |
| `geqrf` | 1024×512 | 1,769.20 µs | 4,730.57 µs | 3,844.15 µs | 6,466.83 µs | 0.37× |
| `geqrf` | 1024×1024 | 3,640.10 µs | 6,448.37 µs | 5,180.61 µs | 8,799.20 µs | 0.56× |
| `ormqr` | 256×256, `r=64` | 108.00 µs | 361.67 µs | 529.97 µs | 706.88 µs | 0.30× |
| `ormqr` | 512×512, `r=64` | 205.79 µs | 675.99 µs | 927.36 µs | 1,150.21 µs | 0.30× |
| `ormqr` | 1024×512, `r=64` | 213.95 µs | 723.03 µs | 980.41 µs | 1,586.65 µs | 0.30× |
| `ormqr` | 1024×1024, `r=64` | 413.71 µs | 1,169.66 µs | 1,644.00 µs | 1,935.29 µs | 0.35× |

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
