# libresparse

Portable GPU dense and sparse matrix linear solver library built on [CubeCL](https://github.com/tracel-ai/cubecl).

`libresparse` provides a vendor-neutral Rust alternative to CUDA math libraries (`cuBLAS`, `cuSPARSE`, `cuSOLVER`, `cuDSS`) for scientific computing and nonlinear least-squares solvers, targeting CUDA, Vulkan/WGPU, and Metal backends from a single set of CubeCL kernels.

## Current Status: Tier 1 Complete

- **Device-resident containers**: `DeviceVec<R, F>`, `DeviceScalar<R, F>`, and validated 0-based `CsrMatrix<R, F>`.
- **BLAS Level-1**: `scal`, `scal_device`, `axpy`, `axpy_device`, multi-stage parallel GPU tree reductions (`dot`, `dot_into`, `inf_norm`, `inf_norm_into`, `iamax`), and fused PCG update kernels (`compute_alpha`, `compute_beta`, `pcg_update_x_r`, `pcg_update_p`).
- **Deterministic CSR SpMV**: `csr_spmv` (`y <- alpha * A * x + beta * y`) with fixed-order per-row accumulation for bit-reproducible outputs and BLAS-compliant `beta == 0` overwrite semantics.
- **Preconditioned Conjugate Gradient**: `pcg_solve` with `LinearOperator` / `Preconditioner` traits, `IdentityPreconditioner`, and GPU-constructed `JacobiPreconditioner`. Inner iterations execute entirely on device with zero allocations and zero host-device synchronizations between periodic `check_interval` residual checks.

See [ROADMAP.md](ROADMAP.md) for the full 3-tier roadmap covering Tier 2 dense direct solvers and Tier 3 sparse direct SPD Cholesky.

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

Solve a symmetric positive-definite sparse system $A x = b$ with Jacobi-preconditioned Conjugate Gradient:

```rust
use cubecl::cuda::{CudaDevice, CudaRuntime};
use cubecl::prelude::*;
use libresparse::{CsrMatrix, DeviceVec, JacobiPreconditioner, PcgConfig, pcg_solve};

fn main() -> libresparse::Result<()> {
    let client = CudaRuntime::client(&CudaDevice::default());

    // 3x3 SPD tridiagonal matrix:
    // [ 2 -1  0 ]
    // [-1  2 -1 ]
    // [ 0 -1  2 ]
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

## Tier 1 Benchmark Highlights (`f64`, RTX 4090 Laptop)

Head-to-head median latencies against native NVIDIA **cuBLAS + cuSPARSE (CUDA 12.8)** on identical workloads and iteration counts (see [benches/RESULTS.md](benches/RESULTS.md) for the full `f64`/`f32` tables across CPU, CUDA, WGPU-SPIRV, and WGPU):

| Workload | Native cuBLAS / cuSPARSE | `libresparse` (CUDA) | `libresparse` (WGPU-SPIRV) | CUDA vs Native |
| --- | ---: | ---: | ---: | ---: |
| `axpy` (10M `f64`) | 466.4 µs (514.6 GB/s) | 467.7 µs (513.1 GB/s) | 486.4 µs (493.5 GB/s) | **1.00×** |
| `dot` (10M `f64`) | 290.1 µs (551.5 GB/s) | 292.6 µs (546.8 GB/s) | 330.2 µs (484.5 GB/s) | **0.99×** |
| `SpMV` 500×500 (ALG1) | 23.17 µs | 11.78 µs | 14.51 µs | **1.97×** |
| `PCG` 50×50 (130 it) | 2.97 ms | 2.71 ms | 6.52 ms | **1.10×** |
| `PCG` 100×100 (220 it) | 4.98 ms | 4.56 ms | 10.19 ms | **1.09×** |
| `PCG` 250×250 (400 it) | 12.71 ms | 9.85 ms | 21.79 ms | **1.29×** |
| `PCG` 500×500 (800 it) | 44.09 ms | 36.19 ms | 60.50 ms | **1.22×** |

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

# Native NVIDIA cuBLAS + cuSPARSE reference benchmark (exact same workloads)
g++ -O3 -std=c++17 -I"$CUDA_PATH/include" -L"$CUDA_PATH/lib64" \
  benches/cuda_baseline.cpp -lcudart -lcublas -lcusparse -lnvrtc -lcuda \
  -o target/cuda_baseline
LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./target/cuda_baseline
```

## License

Dual-licensed under `MIT OR Apache-2.0`.
