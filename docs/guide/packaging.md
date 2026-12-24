# Packaging & Distribution

`libresparse` is packaged across **three ecosystems** — **Rust (`crates.io`)**, **Python (`PyPI`)**, and **C / C++ (`Conan 2` + `CMake` / `pkg-config`)** — with first-class support for all **five GPU backend flavors**:

| GPU Flavor | Target Hardware / Runtime | Precision Support | Rust Cargo Feature | Conan 2 Option | PyPI Extra / Wheel |
|---|---|---|---|---|---|
| **NVIDIA CUDA** | NVIDIA GPUs (PTX, Tensor Cores, NVLink P2P) | `f16`, `bf16`, `tf32`, `f32`, `f64`, `Complex` | `cuda` | `cuda=True` | `libresparse[cuda]` (`libresparse-cuda`) |
| **AMD HIP / ROCm** | AMD Instinct & Radeon GPUs (ROCm HIP) | `f16`, `bf16`, `f32`, `f64`, `Complex` | `hip` (alias `rocm`) | `hip=True` | `libresparse[hip]` / `[rocm]` (`libresparse-hip`) |
| **Apple Metal** | Apple Silicon & Intel Macs (WGPU MSL + native Metal) | `f32`, `Complex<f32>` | `metal` (alias `wgpu-msl`), `metal-native` | `metal=True`, `metal_native=True` | `libresparse[metal]` (`libresparse-metal`) |
| **Vulkan SPIR-V** | NVIDIA, AMD (RADV), Intel (ANV), Mesa Lavapipe | `f32`, `f64`, `Complex` | `spirv` (aliases `wgpu-spirv`, `vulkan`) | `spirv=True` | `libresparse[spirv]` / `[vulkan]` (`libresparse-spirv`) |
| **WebGPU / WGSL** | Vulkan, Metal, DirectX 12, browsers | `f32`, `Complex<f32>` | `webgpu` (alias `wgpu`) | `webgpu=True` | `libresparse[webgpu]` (`libresparse-webgpu`) |

---

## Rust Crate (`crates.io`)

The `libresparse` crate ships with **`default = []`** so downstream crates never pull in unwanted GPU drivers or SDKs. Enable whichever backend(s) and interop adapters you need:

```toml
[dependencies]
# NVIDIA CUDA (f16, bf16, tf32, f32, f64, Tensor Cores, NVLink)
libresparse = { version = "0.1", features = ["cuda"] }

# AMD HIP / ROCm (f32, f64)
# libresparse = { version = "0.1", features = ["hip"] }

# Apple Metal via WGPU MSL + native CubeCL Metal runtime (macOS)
# libresparse = { version = "0.1", features = ["metal", "metal-native"] }

# Cross-vendor Vulkan SPIR-V (f32 + f64 on NVIDIA, AMD, Intel)
# libresparse = { version = "0.1", features = ["spirv"] }

# Portable WebGPU / WGSL (f32 on Vulkan, Metal, DX12)
# libresparse = { version = "0.1", features = ["webgpu"] }

# Combine multiple backends + Rust math crate interop in one binary:
# libresparse = { version = "0.1", features = ["cuda", "spirv", "all-interop"] }
```

### All Rust Feature Flags

| Feature | Effect |
|---|---|
| `cuda` | Native NVIDIA CUDA PTX runtime (`cubecl/cuda`) |
| `hip` / `rocm` | Native AMD ROCm HIP runtime (`cubecl/hip`) |
| `metal` / `wgpu-msl` | Apple Metal shaders via `cubecl/wgpu-msl` |
| `metal-native` | Direct native Apple Metal runtime (`cubecl/metal-native`, macOS/iOS) |
| `spirv` / `vulkan` / `wgpu-spirv` | Vulkan SPIR-V compute shaders (`cubecl/wgpu-spirv`, `f32` + `f64`) |
| `webgpu` / `wgpu` | Standard WebGPU / WGSL runtime (`cubecl/wgpu`, `f32`) |
| `nalgebra-interop` | Host/device conversions with `nalgebra` |
| `sprs-interop` | Sparse matrix conversions with `sprs` |
| `faer-interop` | Dense & sparse conversions with `faer` |
| `all-interop` | Enables `nalgebra-interop`, `sprs-interop`, and `faer-interop` |

At runtime, construct a [`GpuContext`](https://greenbrettmichael.github.io/libresparse/api/libresparse/struct.GpuContext.html) explicitly (`GpuContext::cuda`, `GpuContext::hip`, `GpuContext::metal`, `GpuContext::wgpu`) or let `GpuContext::auto()` pick the highest-priority compiled backend (`CUDA → HIP → Metal → WGPU`).

---

## Python Package (`PyPI`)

Python wheels are organized as a **pure-Python meta-package (`libresparse`)** paired with **five zero-collision native flavor packages**:

- `libresparse` — top-level Python API, zero-copy DLPack helpers, and dynamic flavor loader. Installs `libresparse-metal` by default on macOS and `libresparse-spirv` by default on Linux and Windows.
- `libresparse-cuda` — native NVIDIA CUDA extension (`libresparse_cuda._libresparse`).
- `libresparse-hip` — native AMD HIP / ROCm extension (`libresparse_hip._libresparse`).
- `libresparse-metal` — native Apple Metal (`metal` + `metal-native`) extension (`libresparse_metal._libresparse`).
- `libresparse-spirv` — cross-vendor Vulkan SPIR-V extension (`libresparse_spirv._libresparse`).
- `libresparse-webgpu` — portable WebGPU / WGSL extension (`libresparse_webgpu._libresparse`).

### Installing via `pip`

```bash
# OS-aware default (Vulkan SPIR-V on Linux/Windows, Metal on macOS)
pip install libresparse

# Explicit GPU backend extras
pip install "libresparse[cuda]"
pip install "libresparse[hip]"      # alias: libresparse[rocm]
pip install "libresparse[metal]"
pip install "libresparse[spirv]"    # alias: libresparse[vulkan]
pip install "libresparse[webgpu]"
```

### Selecting & Inspecting Flavors at Runtime

Because each flavor wheel ships under its own subpackage (`libresparse_cuda`, `libresparse_hip`, `libresparse_metal`, `libresparse_spirv`, `libresparse_webgpu`), multiple backends can coexist in the same virtual environment without file conflicts.

```python
import libresparse as ls

print("Installed flavors:", ls.installed_flavors())
print("Active wheel flavor:", ls.active_flavor())
print("Compiled backends:", ls.available_backends())

ctx = ls.Context("auto")  # or "cuda", "hip", "metal", "metal-native", "spirv", "webgpu"
print(ctx.backend, "f64:", ctx.supports_f64)
```

To force a specific installed flavor before importing `libresparse`, set `LIBRESPARSE_BACKEND`:

```bash
LIBRESPARSE_BACKEND=spirv python3 -c "import libresparse as ls; print(ls.active_flavor())"
```

### Building Wheels Locally

All native wheels are built against the **CPython 3.10 Limited API (`cp310-abi3`)**, so a single binary wheel per `(OS, arch, flavor)` works across Python 3.10, 3.11, 3.12, 3.13, and future 3.x releases.

Use [`scripts/build_pypi_packages.py`](https://github.com/greenbrettmichael/libresparse/blob/main/scripts/build_pypi_packages.py) to build any subset of wheels into `dist/`:

```bash
# Build pure-Python meta-package + Vulkan SPIR-V abi3 wheel
python3 scripts/build_pypi_packages.py --flavors meta,spirv --sdist --compatibility pypi

# Build CUDA and HIP wheels on Linux
python3 scripts/build_pypi_packages.py --flavors cuda,hip --compatibility pypi

# Build Apple Metal wheel on macOS (Apple Silicon)
python3 scripts/build_pypi_packages.py --flavors metal
```

---

## C / C++ (`Conan 2` + `CMake` / `pkg-config`)

The C99/C++17 library (`capi/`) supports both **Conan 2.x** and direct **CMake `find_package` / `pkg-config`** installation.

### Conan 2.x Recipe (`conan/`)

Build and test the Conan package locally with whichever GPU backend options you need:

```bash
# Default (portable Vulkan SPIR-V on Linux/Windows, Metal on macOS)
conan create conan/ --build=missing

# NVIDIA CUDA + Vulkan SPIR-V
conan create conan/ --build=missing -o cuda=True -o spirv=True

# AMD ROCm / HIP
conan create conan/ --build=missing -o hip=True -o spirv=False

# Apple Silicon (WGPU MSL + native Metal)
conan create conan/ --build=missing -o metal=True -o metal_native=True

# Portable WebGPU / WGSL only (static library)
conan create conan/ --build=missing -o webgpu=True -o spirv=False -o shared=False
```

#### Conan Options

| Option | Default | Description |
|---|---|---|
| `shared` | `True` | Build shared library (`liblibresparse.so`/`.dylib`/`.dll`) vs static library |
| `fPIC` | `True` | Position-independent code for static Unix builds |
| `cuda` | `False` | Enable NVIDIA CUDA backend (`cuda`) |
| `hip` | `False` | Enable AMD HIP / ROCm backend (`hip`) |
| `metal` | `True` on macOS, `False` elsewhere | Enable Apple Metal via WGPU MSL (`metal`) |
| `metal_native` | `False` | Enable direct native Apple Metal (`metal-native`, macOS only) |
| `spirv` | `True` on Linux/Windows, `False` on macOS | Enable Vulkan SPIR-V (`spirv`, `f32` + `f64`) |
| `webgpu` | `False` | Enable portable WebGPU / WGSL (`webgpu`, `f32`) |

In a downstream `CMakeLists.txt` using Conan's `CMakeDeps`:

```cmake
find_package(libresparse CONFIG REQUIRED)
target_link_libraries(my_solver PRIVATE libresparse::libresparse)
```

### Direct CMake Build & Install

```bash
cmake -S capi -B capi/build \
  -DLIBRESPARSE_FEATURES="cuda,spirv" \
  -DLIBRESPARSE_PROFILE=release
cmake --build capi/build
ctest --test-dir capi/build --output-on-failure
cmake --install capi/build --prefix /usr/local
```

This installs:
- `include/libresparse.h`
- `lib/liblibresparse.{so,dylib,a}` (or `bin/libresparse.dll` + `lib/libresparse.lib` on Windows)
- `lib/cmake/libresparse/libresparseConfig.cmake` & `libresparseConfigVersion.cmake`
- `lib/pkgconfig/libresparse.pc`

---

## Prebuilt Platform Matrix & Release Pipeline

The [`.github/workflows/release.yml`](https://github.com/greenbrettmichael/libresparse/blob/main/.github/workflows/release.yml) workflow builds prebuilt `cp310-abi3` PyPI wheels and C/C++ SDK archives across both **x86_64** and **ARM64** platforms (while Rust `crates.io` and Conan 2 compile natively from source on any supported OS/architecture):

| Platform | Architecture | GitHub Runner | Prebuilt Flavors (PyPI & C/C++ SDK) |
|---|---|---|---|
| **Linux** | `x86_64` | `ubuntu-22.04` | `cuda`, `hip`, `spirv`, `webgpu` |
| **Linux** | `aarch64` (Grace Hopper, Jetson, DGX Spark, Graviton) | `ubuntu-24.04-arm` | `cuda`, `spirv`, `webgpu` |
| **macOS** | `arm64` (Apple Silicon) | `macos-14` | `metal` (`metal` + `metal-native`), `webgpu` |
| **Windows** | `x86_64` | `windows-latest` | `cuda`, `spirv`, `webgpu` |
| **Windows** | `arm64` (Snapdragon X / Adreno) | `windows-11-arm` | `spirv`, `webgpu` |

Two execution modes are supported:

1. **Dry-run verification** (`workflow_dispatch` with `dry_run: true`, the default): verifies version alignment across all Cargo/PyPI/Conan manifests, runs `cargo package` + `cargo publish --dry-run`, builds all PyPI flavor wheels + meta-package, builds C/C++ SDK archives, validates the Conan 2 recipe, and uploads artifacts **without publishing**.
2. **Tagged releases** (`git tag vX.Y.Z && git push origin vX.Y.Z`): performs all verification and builds, then publishes to crates.io, PyPI (all 5 flavors + meta-package), and GitHub Releases (C/C++ SDK archives + `SHA256SUMS.txt`).
