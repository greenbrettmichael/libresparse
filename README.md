# libresparse

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-2563eb)](https://greenbrettmichael.github.io/libresparse/)
[![API Reference](https://img.shields.io/badge/rustdoc-API%20Reference-0891b2)](https://greenbrettmichael.github.io/libresparse/api/libresparse/index.html)
[![Benchmarks](https://img.shields.io/badge/benchmarks-Interactive%20Charts-ea580c)](https://greenbrettmichael.github.io/libresparse/benchmarks/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Portable GPU dense, sparse, spectral, complex, optimization, and multi-GPU linear algebra in Rust — built on [CubeCL](https://github.com/tracel-ai/cubecl).**

Write linear algebra once and execute natively across **NVIDIA CUDA** (`f16`/`bf16`/`tf32`/`f32`/`f64`, Tensor Cores, NVLink P2P), **AMD HIP / ROCm** (`f16`/`bf16`/`f32`/`f64`), **Apple Metal** (`wgpu-msl` & native `metal-native`), **Vulkan SPIR-V** (`f32`/`f64` on NVIDIA, AMD, and Intel), and **WebGPU / WGSL** (`f32` on Vulkan, Metal, and DX12), packaged for **Rust (`crates.io`)**, **C99/C++17 (`Conan 2` + `CMake`)**, and **Python (`PyPI` + zero-copy DLPack v1.0)**.

---

## Headline Performance

Head-to-head against native **NVIDIA CUDA 12.8** (`cuBLAS`, `cuSPARSE`, `cuSOLVER`) and **`cuDSS 0.7.0`** on an RTX 4090 Laptop GPU (SM 8.9, 16 GB VRAM), plus **4× NVIDIA A100-SXM4-80GB** (NVLink P2P) for multi-GPU scaling:

![libresparse speedup vs native NVIDIA CUDA libraries](docs/public/figures/headline_speedup_vs_cuda.svg)

| Workload | Native NVIDIA CUDA | `libresparse` CUDA | `libresparse` Vulkan SPIR-V | `libresparse` WebGPU (WGSL) | CUDA vs Native |
|---|---:|---:|---:|---:|---:|
| Dense `f64` GEMM (`8192²`) | `1716.8 ms` (`640 GF/s`) | **`1509.1 ms`** (`729 GF/s`) | **`1506.1 ms`** (`730 GF/s`) | — | **1.14×** |
| Tensor Core `bf16`/`f16` GEMM (`4096³`) | — | **`1.71 ms`** (**`80.29 TF/s`**) | **`2.79 ms`** (**`49.27 TF/s`**) | `6.43 ms` (`21.38 TF/s`) | **3.35×** vs `f32` (SPIR-V **2.13×**) |
| Dense `f32` Cholesky `potrf` (`8192`) | `18.40 ms` (`9.96 TF/s`) | **`15.07 ms`** (`12.16 TF/s`) | **`18.12 ms`** (`10.11 TF/s`) | `20.13 ms` (`9.10 TF/s`) | **1.22×** (SPIR-V **1.02×**) |
| Mixed-Prec Dense Cholesky (`8192`, `1e-13`) | `298.82 ms` (`Dpotrf`) | **`22.02 ms`** | **`22.83 ms`** | — | **13.57×** (SPIR-V **13.09×**) |
| Strided-Batched `65K × 6×6` `gemm` (`f64`) | `0.680 ms` | **`0.083 ms`** | **`0.187 ms`** | — | **8.19×** (`potrf` **7.27×**) |
| Blocked-ELL `b=16` SpMM (`K=32`, `f64`) | `2.330 ms` (`cuSPARSE`) | **`0.275 ms`** | **`0.326 ms`** | — | **8.47×** (SPIR-V **7.15×**) |
| CSR SpMM (`500² × 64`, `f64`) | `2.282 ms` (`cuSPARSE`) | **`0.530 ms`** | **`0.760 ms`** | — | **4.31×** (SPIR-V **3.00×**) |
| Sparse Cholesky `3D 40³` (`f32`, `64K`) | `14.70 ms` (`cuDSS 0.7`) | **`10.93 ms`** | **`11.34 ms`** | **`12.88 ms`** | **1.34×** (WGSL **1.14×**) |
| 1M-DOF SA-AMG + PCG (`2D 1024²`, `f64`) | `69.84 ms` (`cuDSS`) / `12.1 s` (`IC0`) | **`30.28 ms`** | **`43.34 ms`** | `15.17 ms` (`f32`) | **2.31×** vs `cuDSS` / **398×** vs `IC0` |
| Complex `zgemm` (`4096²`, `f64`) | `858.4 ms` (`641 GF/s`) | **`567.8 ms`** (`968 GF/s`) | **`574.6 ms`** (`957 GF/s`) | `22.44 ms` (`cgemm` `f32`) | **1.51×** (`cgemm` **1.75×**) |
| 4× A100-SXM4 NVLink PCG (`2D 512²`, `f64`) | — | `155.8 ms` (`P=1`) → **`82.0 ms`** (`P=4`) | — | — | **1.90×** (**2.22×**/iter) |

Explore all interactive multi-backend charts on the **[GitHub Pages Benchmark Explorer](https://greenbrettmichael.github.io/libresparse/benchmarks/)** or inspect raw tables in [`benches/RESULTS.md`](benches/RESULTS.md) and [`benches/data/`](benches/data/).

---

## Capabilities by Domain

- **[Dense, Batched & Tensor Cores](https://greenbrettmichael.github.io/libresparse/modules/dense)**: BLAS L1/L2/L3 (`gemm`, `syrk`, `trsm`, `gemv`, views), dense direct (`potrf`, `getrf`, `geqrf`, Bunch–Kaufman `sytrf`, pivoted `geqp3`, `gelsd`), low-rank Cholesky/QR updates, strided & variable-size batched BLAS/LAPACK, mixed-precision iterative refinement (`f16`/`bf16`/`tf32`/`f32` → `f64`), and SM 8.9 Tensor Core `f16`/`bf16`/`tf32` GEMM, SpMM & SDDMM.
- **[Sparse Formats, SpBLAS & Solvers](https://greenbrettmichael.github.io/libresparse/modules/sparse)**: `CSR`, 64-bit `CSR64` (`i64` across all backends including WebGPU), `CSC`, `COO`, `BSR`, `VBSR` (Block Schur), `SELL-C-σ`, `Blocked-ELL`, `SparseVec`; GPU `SpMV`, `SpMM`, `SpGEMM`, `GeAM`, `SpTRSV`, `SpSM`, `SDDMM`, `coo_to_csr`, radix sort; GPU-resident supernodal `SparseCholesky`, indefinite `SparseLdlt` (exact inertia), unsymmetric `SparseLu`, multifrontal `SparseQr`, banded `gtsv2`/`gpsv`, batched/Schur/out-of-core direct solvers; and Krylov solvers (`PCG`, `GMRES`, `FGMRES`, `FCG`, `BiCGSTAB`, `MINRES`, `CGNR`, `LSQR`, `LSMR`, `IDR(s)`).
- **[Preconditioners, AMG & Ordering](https://greenbrettmichael.github.io/libresparse/modules/preconditioners)**: `SA-AMG` / `PMIS-AMG` with GPU smoothers & JPL graph coloring, 1- and 2-level `AdditiveSchwarz` / `RAS` with spectral coarse spaces, async GPU `ParIC(0)`/`ParILU(0)`, `IC(0)`/`ILU(0)`/`IC(k)`/`ILU(k)`/`ILUT`, `SPAI`/`AINV`, `BSR` preconditioners, `Nyström` preconditioners, `AMD`/`COLAMD`/`NestedDissection`/`RCM`/`Multicolor` orderings, and GPU Ruiz/MC64 equilibration.
- **[Spectral, Randomized, Tensors & Stochastic Trace](https://greenbrettmichael.github.io/libresparse/modules/spectral)**: Dense `syevd`, `sygvd`, `gesvd`, `gehrd`, `gees`, `geev` (plus strided-batched spectral); sparse `LOBPCG`, Thick-Restart `Lanczos`, `Arnoldi`/Krylov–Schur, Shift-and-Invert; HMT `rSVD`, randomized `Nyström` & `Nyström-PCG`, `ID`/`CUR`; `DenseTensor` (`HOSVD`, `Tucker HOOI`, `CP-ALS`, `TT-SVD`/`TT-round`); and `Hutch++`, SLQ matrix-function trace, `XTrace`, and `XDiag`.
- **[Complex Arithmetic](https://greenbrettmichael.github.io/libresparse/modules/complex)**: Split-SoA `Complex<f32>` / `Complex<f64>` BLAS, sparse algebra (32-bit & 64-bit), dense direct & spectral (`zpotrf`, `zgetrf`, `zgeqrf`, `zheevd`, `zhegvd`, `zgesvd`), sparse direct (`ComplexSparseCholesky`, Hermitian/Symmetric `Ldlt`, `Lu`, `Qr`), and complex Krylov (`zpcg`, `zgmres`, `zbicgstab`, `zminres`, `zcocg`, `zcsym`).
- **[Matrix Functions & Control](https://greenbrettmichael.github.io/libresparse/modules/matrix-functions)**: `expm`, `expm_frechet`, `expmv`/`zexpmv`, `sqrtm`, `polar` (QDWH), `logm`, `powm`; dense `sylvester`, `dsylvester`, `lyap`, `lyap_chol`, `dlyap`, `care`, `dare`; and sparse low-rank `lyap_low_rank_eksm`, `lyap_low_rank_adi`, `sylvester_low_rank_eksm`.
- **[Optimization & Nonlinear](https://greenbrettmichael.github.io/libresparse/modules/optimization)**: GPU `LevenbergMarquardtSolver` & `DoglegSolver` with robust IRLS losses (`Huber`, `Cauchy`, `Tukey`, `SoftL1`, `Arctan`), `JfnkSolver` (Jacobian-Free Newton–Krylov), `AndersonAccelerator`, and `AdmmQpSolver` (OSQP-style convex QP with active-set polish).
- **[Multi-GPU & Distributed](https://greenbrettmichael.github.io/libresparse/modules/distributed)**: `Communicator` abstraction (`SingleRankComm`, async NVLink P2P `InProcessComm`, runtime-`dlopen` `MpiComm`), `DistributedCsrMatrix` SpMV/SpMM, `dist_pcg`/`dist_gmres`/`dist_bicgstab` (Block-Jacobi & RAS), and `MultiGpuSparseCholesky`/`Ldlt`/`Lu`.
- **[Zero-Copy Interop & Bindings](https://greenbrettmichael.github.io/libresparse/bindings/c-cpp)**: Direct `CUdeviceptr` & `wgpu::Buffer` export/import (**~16 µs**, up to **509 GB/s** D2D), `nalgebra`/`sprs`/`faer` interop, panic-safe **C99/C++17 ABI** (`capi/`), and **Python + DLPack v1.0** (`python/`).

---

## Quickstart

### Rust (`crates.io`)

Add `libresparse` with your target backend (`cuda`, `hip`/`rocm`, `metal`/`metal-native`, `spirv`/`vulkan`, or `webgpu`; `default = []`):

```toml
[dependencies]
libresparse = { version = "0.1", features = ["cuda"] }
# Alternatives: ["hip"], ["metal", "metal-native"], ["spirv"], ["webgpu"]
```

```rust
use libresparse::prelude::*;

fn solve_spd(ctx: &GpuContext) -> libresparse::Result<Vec<f64>> {
    let a = ctx.csr_from_host(2, 2, &[0, 2, 4], &[0, 1, 0, 1], &[4.0_f64, 1.0, 1.0, 3.0])?;
    let b = ctx.vec_from_slice(&[1.0_f64, 2.0]);
    let mut x = ctx.zeros::<f64>(2);

    let mut solver = SparseCholesky::analyze_csr(ctx, &a, Ordering::Amd)?;
    solver.factorize(ctx, &a)?;
    solver.solve(ctx, &b, &mut x)?;
    x.to_vec(ctx)
}
```

### Python (`PyPI` — NumPy / SciPy / PyTorch DLPack)

```bash
pip install libresparse             # OS default: Vulkan SPIR-V (Linux/Win) or Metal (macOS)
pip install "libresparse[cuda]"     # NVIDIA CUDA
pip install "libresparse[hip]"      # AMD HIP / ROCm (alias: [rocm])
pip install "libresparse[metal]"    # Apple Metal (wgpu-msl + metal-native)
pip install "libresparse[spirv]"    # Vulkan SPIR-V (alias: [vulkan])
pip install "libresparse[webgpu]"   # Portable WebGPU / WGSL
```

```python
import libresparse as ls
import scipy.sparse as sp
import numpy as np

ctx = ls.Context("auto")  # or "cuda", "hip", "metal", "spirv", "webgpu"
A = ls.CsrMatrix.from_scipy(ctx, sp.eye(1024, format="csr", dtype=np.float64) * 4.0)
b = ls.DeviceVec.from_numpy(ctx, np.ones(1024, dtype=np.float64))

amg = ls.Preconditioner.amg(A)
x, report = ls.pcg(A, b, precond=amg, rtol=1e-10)
```

### C / C++ (`Conan 2` + `CMake` / `pkg-config`)

```bash
# Conan 2.x package (options: -o cuda=True / hip=True / metal=True / metal_native=True / spirv=True / webgpu=True)
conan create conan/ --build=missing -o spirv=True

# Or direct CMake build, test & install
cmake -S capi -B capi/build -DLIBRESPARSE_FEATURES="cuda,spirv" -DLIBRESPARSE_PROFILE=release
cmake --build capi/build && ctest --test-dir capi/build --output-on-failure
cmake --install capi/build --prefix /usr/local
```

See the **[Packaging & Distribution Guide](https://greenbrettmichael.github.io/libresparse/guide/packaging)** for full Rust, PyPI, Conan 2, and CMake details.

---

## Feature Flags & Backends

| Feature | Aliases | Backend | Supported Precisions |
|---|---|---|---|
| `cuda` | — | NVIDIA CUDA PTX, Tensor Cores, NVLink P2P | `f16`, `bf16`, `tf32`, `f32`, `f64`, `Complex<f32/f64>` |
| `hip` | `rocm` | AMD ROCm HIP | `f16`, `bf16`, `f32`, `f64`, `Complex<f32/f64>` |
| `metal` | `wgpu-msl` | Apple Metal (WGPU MSL) | `f32`, `Complex<f32>` |
| `metal-native` | — | Direct Native Apple Metal (macOS/iOS) | `f32`, `Complex<f32>` |
| `spirv` | `wgpu-spirv`, `vulkan` | Vulkan SPIR-V (NVIDIA, AMD, Intel) | `f32`, `f64`, `Complex<f32/f64>` |
| `webgpu` | `wgpu` | WebGPU / WGSL (Vulkan, Metal, DX12) | `f32`, `Complex<f32>` |
| `all-interop` | — | `nalgebra-interop`, `sprs-interop`, `faer-interop` | Conversions with Rust linear algebra crates |

## Running Tests, Benchmarks & Docs

```bash
# Tests across backends
cargo test --release --features cuda
cargo test --release --features hip
cargo test --release --features metal
cargo test --release --features spirv
cargo test --release --features webgpu

# Benchmarks & SVG figure regeneration
cargo bench --bench scale --features cuda
python3 scripts/generate_bench_charts.py

# Local documentation preview
cd docs && npm install && npm run docs:dev
```

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
