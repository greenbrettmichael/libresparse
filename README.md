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
