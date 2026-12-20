# libresparse

Portable GPU dense and sparse matrix linear solver library built on [CubeCL](https://github.com/tracel-ai/cubecl).

`libresparse` provides a vendor-neutral Rust alternative to CUDA math libraries (`cuBLAS`, `cuSPARSE`, `cuSOLVER`, `cuDSS`) for scientific computing and nonlinear least-squares solvers, targeting CUDA, Vulkan/WGPU, and Metal backends from a single set of CubeCL kernels.

## Current Status: Tier 1 & Tier 2 Complete

### Tier 1 — Iterative / Sparse-Vector Core (`cuBLAS L1` + `cuSPARSE SpMV`)
- **Device-resident containers**: `DeviceVec<R, F>`, `DeviceScalar<R, F>`, and validated 0-based `CsrMatrix<R, F>`.
- **BLAS Level-1**: `scal`, `scal_device`, `axpy`, `axpy_device`, multi-stage parallel GPU tree reductions (`dot`, `dot_into`, `inf_norm`, `inf_norm_into`, `iamax`), and fused PCG update kernels (`compute_alpha`, `compute_beta`, `pcg_update_x_r`, `pcg_update_p`).
- **Deterministic CSR SpMV**: `csr_spmv` (`y <- alpha * A * x + beta * y`) with fixed-order per-row accumulation for bit-reproducible outputs and BLAS-compliant `beta == 0` overwrite semantics.
- **Preconditioned Conjugate Gradient**: `pcg_solve` with `LinearOperator` / `Preconditioner` traits, `IdentityPreconditioner`, and GPU-constructed `JacobiPreconditioner`. Inner iterations execute entirely on device with zero allocations and zero host-device synchronizations between periodic `check_interval` residual checks.

### Tier 2 — Dense Direct Solvers (`cuSOLVER Dense` + `cuBLAS L2/L3`)
- **Column-major dense container**: `DenseMatrix<R, F>` with explicit leading dimension `ld`, `LinearOperator` integration, and BLAS enums (`Transpose`, `Uplo`, `Diag`, `Side`).
- **BLAS Level-2**: `gemv` (2D K-sliced `NoTrans`, zero-SMEM warp-reduced `Trans`, and high-occupancy small-matrix tiles) and warp-accelerated blocked `trsv` (fused `256`-wide `f64` / `1024`-wide `f32` panels with parallel warp-inverted diagonals and `plane_shuffle`, supporting all 8 `Uplo × Transpose × Diag` combinations).
- **BLAS Level-3**: Multi-tier tiled `gemm` and `syrk` (strict IEEE `f32` `vec4` double-buffered XOR-swizzled tiles reaching ~21 TFLOP/s, `64×64`/`32×32` `f64` tiles, compact triangular dispatch, and Split-K) with arbitrary submatrix views, plus fused macro-panel warp-accelerated `trsm` (`128`-wide `f64` / `256`-wide `f32` SMEM panels, all 16 `Side × Uplo × Transpose × Diag` combinations).
- **Blocked Dense Cholesky**: Lower-triangular `potrf`, zero-sync `potrf_device_status` + `CholeskyStatus` (reporting the 1-based non-SPD pivot index without stalling the GPU pipeline), `potrs`, and `potrs_vec`.
- **Blocked Householder QR**: In-place `geqrf` (compact WY block representation with fused `Y`/Gram extraction, zero-alloc SMEM `op(T) W`, and fused single-launch `apply_larfb`), orthogonal application (`ormqr`, `ormqr_vec`), and least-squares / square direct solvers (`qr_solve`, `qr_solve_mat`).

See [ROADMAP.md](ROADMAP.md) for the full 3-tier roadmap including upcoming Tier 3 sparse direct SPD Cholesky (`cuDSS` replacement).

## Feature Flags

| Feature | Description |
| --- | --- |
| `cuda` | Enables the CubeCL CUDA backend (`cubecl::cuda::CudaRuntime`). |
| `wgpu` | Enables the CubeCL WGPU backend (`cubecl::wgpu::WgpuRuntime`) using WGSL/Vulkan/Metal. |
| `wgpu-spirv` | Enables Vulkan SPIR-V code generation via WGPU (`cubecl/wgpu-spirv`). |

No backend feature is enabled by default so downstream crates choose their target runtime explicitly.

## Precision Notes (`f32` vs `f64`)

- **`f64` (double precision)** is fully supported on **CUDA** (`--features cuda`) and **Vulkan** devices exposing `shaderFloat64` (`--features wgpu-spirv`).
- **`f32` (single precision)** is supported on all backends, including **WebGPU/WGSL** and **Metal** (`--features wgpu`), where native 64-bit floating point is unavailable.

## Quickstart

Add `libresparse` to your `Cargo.toml` with your desired backend feature:

```toml
[dependencies]
libresparse = { git = "https://github.com/greenbrettmichael/libresparse", features = ["cuda"] }
```

### Sparse SPD solve with Jacobi-PCG (Tier 1)

```rust
use cubecl::cuda::{CudaDevice, CudaRuntime};
use cubecl::prelude::*;
use libresparse::{CsrMatrix, DeviceVec, JacobiPreconditioner, PcgConfig, pcg_solve};

fn main() -> libresparse::Result<()> {
    let client = CudaRuntime::client(&CudaDevice::default());

    let row_ptr = [0i32, 2, 5, 7];
    let col_ind = [0i32, 1, 0, 1, 2, 1, 2];
    let values = [2.0f64, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];

    let a = CsrMatrix::<CudaRuntime, f64>::from_host(
        &client, 3, 3, &row_ptr, &col_ind, &values,
    )?;
    let b = DeviceVec::<CudaRuntime, f64>::from_slice(&client, &[1.0, 0.0, 1.0]);
    let mut x = DeviceVec::<CudaRuntime, f64>::zeros(&client, 3);

    let precond = JacobiPreconditioner::from_csr(&client, &a)?;
    let config = PcgConfig {
        max_iters: 100,
        rtol: 1e-10,
        atol: 0.0,
        check_interval: 5,
    };

    let report = pcg_solve(&client, &a, &precond, &b, &mut x, &config)?;
    assert!(report.converged);
    println!("x = {:?}", x.to_vec(&client)?); // [1.0, 1.0, 1.0]
    Ok(())
}
```

### Dense SPD Cholesky & Least-Squares QR (Tier 2)

```rust
use cubecl::cuda::{CudaDevice, CudaRuntime};
use cubecl::prelude::*;
use libresparse::{DenseMatrix, DeviceVec, potrf, potrs_vec, qr_solve};

fn main() -> libresparse::Result<()> {
    let client = CudaRuntime::client(&CudaDevice::default());

    // Dense SPD Cholesky solve: A * x = b
    let mut a = DenseMatrix::<CudaRuntime, f64>::from_row_major(
        &client, 2, 2, &[4.0, 2.0, 2.0, 3.0],
    )?;
    let mut b = DeviceVec::<CudaRuntime, f64>::from_slice(&client, &[10.0, 8.0]);
    potrf(&client, &mut a)?;          // A <- L (lower Cholesky factor)
    potrs_vec(&client, &a, &mut b)?;  // b <- A^{-1} b = [1.75, 1.5]

    // Overdetermined linear least squares: min_x ||J x - r||_2
    let mut j = DenseMatrix::<CudaRuntime, f64>::from_row_major(
        &client, 3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    )?;
    let r = DeviceVec::<CudaRuntime, f64>::from_slice(&client, &[1.0, 2.0, 2.0]);
    let x = qr_solve(&client, &mut j, &r)?;
    println!("chol = {:?}, qr = {:?}", b.to_vec(&client)?, x.to_vec(&client)?);
    Ok(())
}
```

## Benchmark Highlights (`f64`, RTX 4090 Laptop)

Head-to-head median latencies against native NVIDIA **cuBLAS + cuSPARSE + cuSOLVER (CUDA 12.8)** on identical workloads (see [benches/RESULTS.md](benches/RESULTS.md) for complete `f64`/`f32` tables across CPU, CUDA, WGPU-SPIRV, and WGPU):

### Tier 1 (`cuBLAS L1` + `cuSPARSE`)

| Workload | Native cuBLAS / cuSPARSE | `libresparse` (CUDA) | `libresparse` (WGPU-SPIRV) | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `axpy` (10M `f64`) | 466.4 µs (514.6 GB/s) | 467.7 µs (513.1 GB/s) | 486.4 µs (493.5 GB/s) | **1.00×** |
| `dot` (10M `f64`) | 290.1 µs (551.5 GB/s) | 292.6 µs (546.8 GB/s) | 330.2 µs (484.5 GB/s) | **0.99×** |
| `SpMV` 500×500 (`ALG1`) | 23.17 µs | **11.78 µs** | **14.51 µs** | **1.97×** |
| `PCG` 250×250 (400 it) | 12.71 ms | **9.85 ms** | 21.79 ms | **1.29×** |
| `PCG` 500×500 (800 it) | 44.09 ms | **36.19 ms** | 60.50 ms | **1.22×** |

### Tier 2 (`cuBLAS L2/L3` + `cuSOLVER Dense`)

| Workload | Native cuBLAS / cuSOLVER | `libresparse` (CUDA) | `libresparse` (WGPU-SPIRV) | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `gemv NoTrans` (`f64`, 1024×1024) | 11.9 µs (704 GB/s) | **9.7 µs (865 GB/s)** | 31.6 µs (266 GB/s) | **1.23×** |
| `gemv Trans` (`f64`, 2048×2048) | 37.4 µs (897 GB/s) | **30.4 µs (1107 GB/s)** | 41.2 µs (816 GB/s) | **1.23×** |
| `gemm` (`f64`, 2048×2048×2048) | 26.93 ms (638 GFLOP/s) | **24.42 ms (703 GFLOP/s)** | **24.66 ms (697 GFLOP/s)** | **1.10×** |
| `syrk` (`f64`, 1024×1024, Lower) | 4.00 ms (269 GFLOP/s) | **1.80 ms (596 GFLOP/s)** | **1.86 ms (576 GFLOP/s)** | **2.22×** |
| `syrk` (`f64`, 2048×2048, Lower) | 15.84 ms (542 GFLOP/s) | **12.40 ms (693 GFLOP/s)** | **12.61 ms (681 GFLOP/s)** | **1.28×** |
| `gemm` (`f32`, 2048×2048×2048) | 591.0 µs (29.1 TFLOP/s) | 824.4 µs (20.8 TFLOP/s) | 926.5 µs (18.5 TFLOP/s) | **0.72×** |
| `syrk` (`f32`, 1024×1024, Lower) | 90.2 µs (11.9 TFLOP/s) | **59.9 µs (17.9 TFLOP/s)** | 118.2 µs (9.1 TFLOP/s) | **1.50×** |
| `syrk` (`f32`, 2048×2048, Lower) | 388.4 µs (22.1 TFLOP/s) | 415.1 µs (20.7 TFLOP/s) | 517.6 µs (16.6 TFLOP/s) | **0.94×** |
| `trsm` (`f64`, 512, `nrhs=64`) | 620.2 µs | **145.1 µs** | **271.6 µs** | **4.27×** |
| `trsm` (`f64`, 1024, `nrhs=64`) | 1.41 ms | **0.38 ms** | **0.56 ms** | **3.71×** |
| `potrf` (`f64`, 1024×1024) | 3.49 ms | **2.93 ms** | 3.60 ms | **1.19×** |
| `potrs` (`f64`, 1024, `nrhs=64`) | 2.81 ms | **0.73 ms** | **1.03 ms** | **3.85×** |
| `potrs` (`f32`, 1024, `nrhs=64`) | 366.7 µs | 382.2 µs | 492.3 µs | **0.96×** |
| `geqrf` (`f64`, 512×512) | 4.48 ms | 4.50 ms | 5.05 ms | **1.00×** |
| `geqrf` (`f64`, 1024×1024) | 11.90 ms | 14.12 ms | 15.58 ms | 0.84× |
| `ormqr` (`f64`, 1024×1024, `r=64`) | 2.52 ms | **1.60 ms** | **2.29 ms** | **1.57×** |

## Running Tests & Benchmarks

```bash
# CUDA backend (runs both f32 and f64 suites; requires CUDA toolkit / CUDA_PATH)
cargo test --features cuda
cargo bench --features cuda

# WGPU backend (runs f32 suite)
cargo test --features wgpu
cargo bench --features wgpu

# WGPU Vulkan SPIR-V backend (runs f32 and f64 suites)
cargo test --features wgpu-spirv
cargo bench --features wgpu-spirv

# Native NVIDIA reference benchmarks (exact same workloads)
g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/cuda_baseline.cpp -lcudart -lcublas -lcusparse -lnvrtc -lcuda \
  -o target/cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/cuda_baseline

g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/tier2_cuda_baseline.cpp -lcudart -lcublas -lcusolver \
  -o target/tier2_cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/tier2_cuda_baseline
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
