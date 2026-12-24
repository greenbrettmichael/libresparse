# Getting Started

`libresparse` is a portable GPU dense and sparse linear algebra library built on [CubeCL](https://github.com/tracel-ai/cubecl). Every algorithm compiles from a single Rust codebase to **NVIDIA CUDA**, **AMD HIP / ROCm**, **Apple Metal** (`wgpu-msl` and native `metal-native`), **Vulkan SPIR-V** (NVIDIA, AMD, Intel), and **WebGPU / WGSL** (Vulkan, Metal, DirectX 12, browsers).

> Looking for **PyPI** (`pip install libresparse[cuda|hip|metal|spirv|webgpu]`), **Conan 2**, or **CMake** installation? See the [Packaging & Distribution Guide](/guide/packaging).

## Installation & Feature Flags

Add `libresparse` to your `Cargo.toml` and enable at least one GPU backend feature (`default = []`):

```toml
[dependencies]
# NVIDIA CUDA (f16, bf16, tf32, f32, f64, NVLink P2P, Tensor Cores)
libresparse = { version = "0.1", features = ["cuda"] }

# AMD HIP / ROCm (f16, bf16, f32, f64)
# libresparse = { version = "0.1", features = ["hip"] }

# Apple Metal (WGPU MSL + native CubeCL Metal runtime on macOS)
# libresparse = { version = "0.1", features = ["metal", "metal-native"] }

# Cross-vendor Vulkan SPIR-V (f32 + f64 on NVIDIA, AMD, Intel)
# libresparse = { version = "0.1", features = ["spirv"] }

# Portable WebGPU / WGSL (f32 on Vulkan, Metal, DX12)
# libresparse = { version = "0.1", features = ["webgpu"] }
```

| Feature | Aliases | Backend / Capability | Precision Support |
|---|---|---|---|
| `cuda` | — | Native NVIDIA CUDA PTX, Tensor Core CMMA, NVLink P2P | `f16`, `bf16`, `tf32`, `f32`, `f64`, `Complex<f32/f64>` |
| `hip` | `rocm` | Native AMD ROCm HIP runtime | `f16`, `bf16`, `f32`, `f64`, `Complex<f32/f64>` |
| `metal` | `wgpu-msl` | Apple Metal shaders via WGPU MSL | `f32`, `Complex<f32>` |
| `metal-native` | — | Direct native Apple Metal runtime (macOS/iOS) | `f32`, `Complex<f32>` |
| `spirv` | `wgpu-spirv`, `vulkan` | Vulkan SPIR-V compute shaders (NVIDIA, AMD, Intel) | `f32`, `f64`, `Complex<f32/f64>` |
| `webgpu` | `wgpu` | Standard WebGPU / WGSL (Vulkan, Metal, DX12) | `f32`, `Complex<f32>` |
| `nalgebra-interop` | — | Zero-boilerplate conversions with `nalgebra` | — |
| `sprs-interop` | — | Conversions with `sprs` sparse matrices | — |
| `faer-interop` | — | Conversions with `faer` dense/sparse matrices | — |
| `all-interop` | — | Enables all Rust ecosystem interop crates | — |

## Quickstart: Sparse Direct SPD Solve

Use <a href="/libresparse/api/libresparse/struct.GpuContext.html" target="_self"><code>GpuContext</code></a> and the <a href="/libresparse/api/libresparse/prelude/index.html" target="_self"><code>prelude</code></a> — no direct `cubecl` dependency required:

```rust
use libresparse::prelude::*;

fn solve_spd(ctx: &GpuContext) -> libresparse::Result<Vec<f64>> {
    let a = ctx.csr_from_host(
        2,
        2,
        &[0, 2, 4],
        &[0, 1, 0, 1],
        &[4.0_f64, 1.0, 1.0, 3.0],
    )?;
    let b = ctx.vec_from_slice(&[1.0_f64, 2.0]);
    let mut x = ctx.zeros::<f64>(2);

    let mut solver = SparseCholesky::analyze_csr(ctx, &a, Ordering::Amd)?;
    solver.factorize(ctx, &a)?;
    solver.solve(ctx, &b, &mut x)?;
    x.to_vec(ctx)
}

fn main() -> libresparse::Result<()> {
    // Picks the highest-priority compiled backend (CUDA -> HIP -> Metal -> WGPU)
    let ctx = GpuContext::auto()?;

    let x = solve_spd(&ctx)?;
    println!("x = {x:?}");
    Ok(())
}
```

## Quickstart: Preconditioned Iterative Solve (SA-AMG + PCG)

```rust
use libresparse::prelude::*;

fn solve_pde(
    ctx: &GpuContext,
    a: &CsrMatrix<f64>,
    b: &DeviceVec<f64>,
) -> libresparse::Result<DeviceVec<f64>> {
    let amg = AmgPreconditioner::build(ctx, a, &AmgConfig::default())?;
    let mut x = ctx.zeros::<f64>(a.nrows());
    let cfg = IterativeConfig::default().with_rtol(1e-8).with_max_iters(200);
    let report = pcg_solve(ctx, a, &amg, b, &mut x, &cfg)?;
    assert!(report.converged);
    Ok(x)
}
```

## Quickstart: Dense Direct & Least-Squares

```rust
use libresparse::prelude::*;

fn solve_dense(ctx: &GpuContext) -> libresparse::Result<()> {
    // Column-major 2x2 SPD matrix
    let a = ctx.dense_from_col_major(2, 2, &[4.0_f64, 1.0, 1.0, 3.0])?;
    let b = ctx.vec_from_slice(&[1.0_f64, 2.0]);
    let mut x = ctx.zeros::<f64>(2);

    let mut chol = DenseCholesky::factorize(ctx, &a)?;
    chol.solve(ctx, &b, &mut x)?;
    Ok(())
}
```

## Running Tests & Benchmarks

```bash
# CUDA backend (f32 + f64; requires CUDA_PATH)
cargo test --release --features cuda

# Cross-vendor Vulkan SPIR-V (f32 + f64)
cargo test --release --features wgpu-spirv

# Portable WebGPU / WGSL (f32)
cargo test --release --features wgpu

# Run benchmark suites
cargo bench --bench scale --features cuda
cargo bench --bench distributed --features cuda
```
