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
| `gemm` | 256×256×256 | 86.06 µs (389.9 GFLOP/s) | **85.99 µs (390.2 GFLOP/s)** | 105.82 µs (317.1 GFLOP/s) | **1.00×** |
| `gemm` | 512×512×512 | 665.00 µs (403.7 GFLOP/s) | **604.33 µs (444.2 GFLOP/s)** | **637.83 µs (420.9 GFLOP/s)** | **1.10×** |
| `gemm` | 1024×1024×1024 | 4,624.08 µs (464.4 GFLOP/s) | 4,682.12 µs (458.7 GFLOP/s) | **4,535.43 µs (473.5 GFLOP/s)** | 0.99× |
| `gemm` | 2048×2048×2048 | 26,933.17 µs (637.9 GFLOP/s) | **24,553.12 µs (699.7 GFLOP/s)** | **24,747.23 µs (694.2 GFLOP/s)** | **1.10×** |
| `syrk` (Lower) | 256×256 | 65.68 µs (255.4 GFLOP/s) | **65.09 µs (257.8 GFLOP/s)** | 79.13 µs (212.0 GFLOP/s) | **1.01×** |
| `syrk` (Lower) | 512×512 | 503.76 µs (266.4 GFLOP/s) | **352.57 µs (380.7 GFLOP/s)** | **372.26 µs (360.5 GFLOP/s)** | **1.43×** |
| `syrk` (Lower) | 1024×1024 | 3,995.46 µs (268.7 GFLOP/s) | **2,684.73 µs (399.9 GFLOP/s)** | **2,781.78 µs (386.0 GFLOP/s)** | **1.49×** |
| `syrk` (Lower) | 2048×2048 | 15,840.12 µs (542.3 GFLOP/s) | **12,403.87 µs (692.5 GFLOP/s)** | **12,624.91 µs (680.4 GFLOP/s)** | **1.28×** |
| `trsm` (Left/Lower) | 256, `nrhs=64` | 247.54 µs (16.9 GFLOP/s) | **150.97 µs (27.8 GFLOP/s)** | 357.18 µs (11.7 GFLOP/s) | **1.64×** |
| `trsm` (Left/Lower) | 512, `nrhs=64` | 620.22 µs (27.1 GFLOP/s) | **304.44 µs (55.1 GFLOP/s)** | **500.51 µs (33.5 GFLOP/s)** | **2.04×** |
| `trsm` (Left/Lower) | 1024, `nrhs=64` | 1,408.05 µs (47.7 GFLOP/s) | **576.36 µs (116.4 GFLOP/s)** | **911.80 µs (73.6 GFLOP/s)** | **2.44×** |

### Dense Cholesky (`potrf` Lower, device status & `potrs`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: |
| `potrf` | 256×256 | 758.09 µs (7.4 GFLOP/s) | **586.06 µs (9.5 GFLOP/s)** | 891.14 µs (6.3 GFLOP/s) | **1.29×** |
| `potrf` | 512×512 | 1,667.60 µs (26.8 GFLOP/s) | **1,223.24 µs (36.6 GFLOP/s)** | **1,630.40 µs (27.4 GFLOP/s)** | **1.36×** |
| `potrf` | 1024×1024 | 3,490.23 µs (102.5 GFLOP/s) | **3,373.52 µs (106.1 GFLOP/s)** | 4,098.24 µs (87.3 GFLOP/s) | **1.03×** |
| `potrf` | 2048×2048 | 7,407.56 µs (386.5 GFLOP/s) | 10,081.23 µs (284.0 GFLOP/s) | 11,737.46 µs (243.9 GFLOP/s) | 0.73× |
| `potrs_vec` | 256 (`nrhs=1`) | 79.32 µs | 118.08 µs | 186.97 µs | 0.67× |
| `potrs_vec` | 512 (`nrhs=1`) | 140.15 µs | 234.92 µs | 402.55 µs | 0.60× |
| `potrs_vec` | 1024 (`nrhs=1`) | 262.41 µs | 482.25 µs | 661.23 µs | 0.54× |
| `potrs` | 256, `nrhs=64` | 492.92 µs | **293.51 µs** | 506.65 µs | **1.68×** |
| `potrs` | 512, `nrhs=64` | 1,235.90 µs | **568.49 µs** | **831.44 µs** | **2.17×** |
| `potrs` | 1024, `nrhs=64` | 2,809.78 µs | **1,101.80 µs** | **1,432.08 µs** | **2.55×** |

### Blocked Householder QR (`geqrf` & `ormqr`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: |
| `geqrf` | 256×256 | 1,923.72 µs (11.6 GFLOP/s) | 1,946.36 µs (11.5 GFLOP/s) | 2,300.98 µs (9.7 GFLOP/s) | **0.99×** |
| `geqrf` | 512×512 | 4,480.42 µs (39.9 GFLOP/s) | 4,714.03 µs (38.0 GFLOP/s) | 5,169.99 µs (34.6 GFLOP/s) | 0.95× |
| `geqrf` | 1024×512 | 6,101.04 µs (73.3 GFLOP/s) | 8,245.07 µs (54.3 GFLOP/s) | 9,116.80 µs (49.1 GFLOP/s) | 0.74× |
| `geqrf` | 1024×1024 | 11,897.80 µs (120.3 GFLOP/s) | 14,403.55 µs (99.4 GFLOP/s) | 15,715.66 µs (91.1 GFLOP/s) | 0.83× |
| `ormqr` | 256×256, `r=64` | 480.25 µs | 592.95 µs | 835.12 µs | 0.81× |
| `ormqr` | 512×512, `r=64` | 1,202.64 µs | **1,097.78 µs** | 1,355.06 µs | **1.10×** |
| `ormqr` | 1024×512, `r=64` | 1,324.86 µs | **1,117.71 µs** | 1,476.26 µs | **1.19×** |
| `ormqr` | 1024×1024, `r=64` | 2,520.16 µs | **2,165.14 µs** | **2,468.76 µs** | **1.16×** |

---

## Tier 2 Single Precision (`f32`)

> Note: On SM 8.9 (Ada Lovelace), native cuBLAS `f32` BLAS-3 kernels leverage hand-tuned SASS / Tensor Core paths (~29 TFLOP/s peak), whereas `libresparse` compiles portable SIMT FMA kernels reaching **13.9 TFLOP/s on CUDA**, **12.8 TFLOP/s on Vulkan SPIR-V**, and **7.15 TFLOP/s on WGSL** via `128×128×8` (`8×8`/thread) register-tiled GEMM/SYRK.

### BLAS Level-2 (`gemv`, square $n \times n$)

| Op | Size (`n`) | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemv NoTrans` | 512 | 3.32 µs | 6.03 µs | 14.20 µs | 32.97 µs | 0.55× |
| `gemv Trans` | 512 | 3.28 µs | 5.56 µs | 12.73 µs | 12.23 µs | 0.59× |
| `gemv NoTrans` | 1,024 | 3.99 µs | 8.57 µs | 16.78 µs | 38.41 µs | 0.47× |
| `gemv Trans` | 1,024 | 3.72 µs | 6.28 µs | 11.78 µs | 14.72 µs | 0.59× |
| `gemv NoTrans` | 2,048 | 9.57 µs | 14.15 µs | 25.52 µs | 66.34 µs | 0.68× |
| `gemv Trans` | 2,048 | 7.71 µs | 10.98 µs | 16.18 µs | 26.69 µs | 0.70× |
| `gemv NoTrans` | 4,096 | 89.16 µs (753 GB/s) | **38.77 µs (1732 GB/s)** | **70.59 µs (951 GB/s)** | 209.11 µs (321 GB/s) | **2.30×** |
| `gemv Trans` | 4,096 | 72.42 µs (927 GB/s) | **34.58 µs (1942 GB/s)** | **35.16 µs (1910 GB/s)** | 89.20 µs (753 GB/s) | **2.09×** |

### BLAS Level-3 (`gemm`, `syrk`, `trsm`)

| Kernel | Shape | Native cuBLAS | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `gemm` | 256×256×256 | 7.43 µs (4.52 TFLOP/s) | 14.66 µs (2.29 TFLOP/s) | 26.86 µs (1.25 TFLOP/s) | 47.80 µs (0.70 TFLOP/s) | 0.51× |
| `gemm` | 512×512×512 | 20.46 µs (13.1 TFLOP/s) | 42.96 µs (6.25 TFLOP/s) | 68.51 µs (3.92 TFLOP/s) | 118.81 µs (2.26 TFLOP/s) | 0.48× |
| `gemm` | 1024×1024×1024 | 94.07 µs (22.8 TFLOP/s) | 244.07 µs (8.80 TFLOP/s) | 247.51 µs (8.68 TFLOP/s) | 495.79 µs (4.33 TFLOP/s) | 0.39× |
| `gemm` | 2048×2048×2048 | 590.96 µs (29.1 TFLOP/s) | 1,233.94 µs (13.92 TFLOP/s) | 1,344.78 µs (12.78 TFLOP/s) | 2,403.42 µs (7.15 TFLOP/s) | 0.48× |
| `syrk` | 256×256 | 18.27 µs (0.92 TFLOP/s) | **13.84 µs (1.21 TFLOP/s)** | 22.14 µs (0.76 TFLOP/s) | 48.17 µs (0.35 TFLOP/s) | **1.32×** |
| `syrk` | 512×512 | 33.33 µs (4.03 TFLOP/s) | 52.75 µs (2.54 TFLOP/s) | 55.90 µs (2.40 TFLOP/s) | 116.79 µs (1.15 TFLOP/s) | 0.63× |
| `syrk` | 1024×1024 | 90.20 µs (11.9 TFLOP/s) | 203.80 µs (5.27 TFLOP/s) | 211.34 µs (5.08 TFLOP/s) | 496.33 µs (2.16 TFLOP/s) | 0.44× |
| `syrk` | 2048×2048 | 388.38 µs (22.1 TFLOP/s) | 619.47 µs (13.87 TFLOP/s) | 723.57 µs (11.87 TFLOP/s) | 1,266.29 µs (6.78 TFLOP/s) | 0.63× |
| `trsm` | 256, `nrhs=64` | 43.88 µs | 117.09 µs | 186.90 µs | 235.02 µs | 0.37× |
| `trsm` | 512, `nrhs=64` | 89.74 µs | 151.31 µs | 333.67 µs | 421.14 µs | 0.59× |
| `trsm` | 1024, `nrhs=64` | 184.20 µs | 245.95 µs | 562.11 µs | 657.14 µs | **0.75×** |

### Dense Cholesky & Householder QR (`f32`)

| Kernel | Shape | Native cuSOLVER | `libresparse` CUDA | `libresparse` WGPU-SPIRV | `libresparse` WGPU (WGSL) | CUDA vs cuSOLVER |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `potrf` | 256×256 | 79.99 µs | 269.02 µs | 479.78 µs | 642.87 µs | 0.30× |
| `potrf` | 512×512 | 159.76 µs | 513.53 µs | 834.53 µs | 970.88 µs | 0.31× |
| `potrf` | 1024×1024 | 444.26 µs | 1,382.46 µs | 1,491.46 µs | 1,967.13 µs | 0.32× |
| `potrf` | 2048×2048 | 854.65 µs | 3,138.28 µs | 3,104.67 µs | 4,076.57 µs | 0.27× |
| `potrs_vec` | 1024 (`nrhs=1`) | — | 319.16 µs | 350.87 µs | 540.26 µs | — |
| `potrs` | 1024, `nrhs=64` | 366.74 µs | 568.80 µs | 952.16 µs | 1,010.55 µs | **0.64×** |
| `geqrf` | 256×256 | 548.06 µs | 1,157.13 µs | 1,151.77 µs | 1,628.79 µs | 0.47× |
| `geqrf` | 512×512 | 1,334.16 µs | 2,580.35 µs | 2,124.76 µs | 3,133.25 µs | 0.52× |
| `geqrf` | 1024×512 | 1,769.20 µs | 3,947.70 µs | 3,324.48 µs | 5,292.24 µs | 0.45× |
| `geqrf` | 1024×1024 | 3,640.10 µs | 5,750.59 µs | 4,702.27 µs | 7,448.38 µs | **0.63×** |
| `ormqr` | 256×256, `r=64` | 108.00 µs | 355.86 µs | 540.23 µs | 716.83 µs | 0.30× |
| `ormqr` | 512×512, `r=64` | 205.79 µs | 679.60 µs | 956.82 µs | 1,132.97 µs | 0.30× |
| `ormqr` | 1024×512, `r=64` | 213.95 µs | 730.56 µs | 1,051.13 µs | 1,219.09 µs | 0.29× |
| `ormqr` | 1024×1024, `r=64` | 413.71 µs | 1,169.39 µs | 1,791.88 µs | 1,991.14 µs | 0.35× |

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
