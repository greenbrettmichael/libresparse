# CI/CD & Self-Hosted GPU Runners

`libresparse` uses a **two-tier GitHub Actions CI architecture** so every pull request gets real GPU-shader execution on free GitHub-hosted runners while maintainers can run full multi-vendor hardware verification before releases without paying for cloud GPUs on every commit.

---

## Architecture Overview

| Tier | Workflow | Triggers | Runners | Purpose |
|---|---|---|---|---|
| **Tier 1** | [`.github/workflows/ci.yml`](https://github.com/greenbrettmichael/libresparse/blob/main/.github/workflows/ci.yml) | `pull_request`, `push` to `main`, `workflow_dispatch` | Free GitHub-hosted (`ubuntu-latest`) | Formatting, multi-feature Clippy, C99/C++11 header validation, and full Rust/C/Python GPU-shader execution on **Mesa Lavapipe** software Vulkan (`wgpu` + `wgpu-spirv`). |
| **Tier 2** | [`.github/workflows/hardware-verify.yml`](https://github.com/greenbrettmichael/libresparse/blob/main/.github/workflows/hardware-verify.yml) | **`workflow_dispatch` only** (manual / release) | Maintainer self-hosted (`gpu-nvidia`, `gpu-amd`, `gpu-intel`, `gpu-apple`) | Real hardware execution across NVIDIA CUDA/Vulkan, AMD RADV/ROCm, Intel ANV, and Apple Silicon Metal (`wgpu`), plus optional benchmark JSON artifact capture. |

---

## Tier 1: Running the Lavapipe PR Checks Locally

You can reproduce the exact Tier 1 PR CI checks on any Linux machine — even without a discrete GPU — using Mesa's **Lavapipe** software Vulkan driver (`mesa-vulkan-drivers`):

### 1. Formatting, Clippy & Header Validation

```bash
# Formatting (workspace + excluded Python crate)
cargo fmt --all --check
cargo fmt --manifest-path python/Cargo.toml --check

# Multi-feature Clippy (zero warnings)
cargo clippy --lib --tests -- -D warnings
cargo clippy --lib --tests --features cuda -- -D warnings
cargo clippy --lib --tests --features wgpu -- -D warnings
cargo clippy --lib --tests --features wgpu-spirv -- -D warnings
cargo clippy --lib --tests --features all-interop -- -D warnings
cargo clippy -p libresparse-capi --features cuda,wgpu-spirv -- -D warnings
cargo clippy --manifest-path python/Cargo.toml --no-default-features --features wgpu-spirv -- -D warnings

# Strict C99 & C++11 header syntax check
cc  -std=c99   -Wall -Wextra -pedantic -fsyntax-only capi/include/libresparse.h
c++ -x c++ -std=c++11 -Wall -Wextra -pedantic -fsyntax-only capi/include/libresparse.h
```

### 2. Software Vulkan Execution (Mesa Lavapipe)

```bash
# Install Mesa Vulkan software rasterizer (Ubuntu/Debian)
sudo apt-get update && sudo apt-get install -y mesa-vulkan-drivers vulkan-tools

# Point the Vulkan loader strictly at Lavapipe (works on Ubuntu lvp_icd.x86_64.json and Arch/Fedora lvp_icd.json)
LVP_ICD=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -n 1)
export VK_DRIVER_FILES="$LVP_ICD"
export VK_ICD_FILENAMES="$LVP_ICD"

# Rust integration tests (wgpu f32 + wgpu-spirv f64 + ecosystem interop)
cargo test --release --features wgpu-spirv,all-interop

# C99 ABI test suite + C++17 Ceres-style example
cmake -S capi -B capi/build-lvp -DLIBRESPARSE_FEATURES=wgpu-spirv -DLIBRESPARSE_PROFILE=release
cmake --build capi/build-lvp
ctest --test-dir capi/build-lvp --output-on-failure
./capi/build-lvp/ceres_style_lm

# Python bindings (Python 3.10–3.14; PyO3 0.30 supports up to CPython 3.14)
cd python
maturin develop --release --no-default-features --features wgpu-spirv
pytest -v tests/test_libresparse.py
```

---

## Tier 2: Manual Multi-GPU Hardware Verification

### Security Guardrails

::: warning Never expose self-hosted runners to untrusted fork PRs
`.github/workflows/hardware-verify.yml` is triggered **exclusively** via `workflow_dispatch` — never on `pull_request` or `pull_request_target`.
:::

Before registering self-hosted runners on the repository:

1. **Restrict to maintainers**: Keep the workflow on `workflow_dispatch` (default branch / protected release tags only) and optionally attach a GitHub Environment (e.g., `hardware-verify`) with **Required reviewers** enabled in **Settings → Environments**.
2. **Dedicated unprivileged user**: Run the GitHub Actions runner service under a dedicated non-root user (e.g., `gha-runner`) with membership **only** in the `video` and `render` groups (no passwordless `sudo`).
3. **Clean workspace**: Configure ephemeral or clean checkout directories and avoid persisting credentials on runner hosts.

### Runner Labels

Register each physical machine with the GitHub Actions self-hosted runner labels below so `hardware-verify.yml` routes jobs to the matching hardware:

| Hardware Target | Required Runner Labels | Backends Verified |
|---|---|---|
| **NVIDIA GPU** | `self-hosted`, `linux`, `gpu-nvidia` | CUDA (`f32`/`f64`/`c32`/`c64`, Tensor Cores, NVLink P2P, CUDA DLPack), Vulkan `wgpu-spirv`, WebGPU `wgpu` |
| **AMD GPU / APU** | `self-hosted`, `linux`, `gpu-amd` | Mesa RADV (`wgpu-spirv`, `wgpu`), plus ROCm/HIP when enabled |
| **Intel GPU / iGPU** | `self-hosted`, `linux`, `gpu-intel` | Mesa ANV (`wgpu-spirv`, `wgpu`) |
| **Apple Silicon (Metal)** | `self-hosted`, `macos`, `gpu-apple` | Native Apple Silicon Metal (`wgpu` `f32`, C/C++ ABI, Python + DLPack) *(pending runner hardware)* |

### Triggering a Hardware Verification Run

Use the GitHub UI (**Actions → Hardware Verification (Self-Hosted Multi-GPU) → Run workflow**) or the GitHub CLI:

```bash
# Verify only the NVIDIA runner (offline AMD/Intel/Apple runners are skipped)
gh workflow run hardware-verify.yml -f backends=nvidia

# Verify AMD + capture benchmark JSON artifacts
gh workflow run hardware-verify.yml -f backends=amd -f run_benchmarks=true

# Verify Intel Xe-LP / Arc Alchemist with Mesa FP64 emulation workaround
gh workflow run hardware-verify.yml -f backends=intel -f intel_fp64_workaround=true

# Verify native Apple Silicon Metal hardware
gh workflow run hardware-verify.yml -f backends=apple

# Full multi-vendor pre-release sweep (requires all labeled runners online)
gh workflow run hardware-verify.yml -f backends=all -f run_benchmarks=true
```

---

## Driver, Permission & Memory Prerequisites

### Common Linux Prerequisites (All Runners)

```bash
# Base toolchain & Python (CPython 3.12+ recommended; PyO3 0.30 supports 3.10–3.14)
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake pkg-config git curl vulkan-tools python3.12 python3.12-venv

# Rust stable toolchain (edition 2024, MSRV 1.95+)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable

# Grant GPU device node access to the runner service user
sudo usermod -aG render,video gha-runner
```

Verify the runner user can enumerate the intended Vulkan adapter:

```bash
sudo -u gha-runner vulkaninfo --summary
```

### NVIDIA GPU Runner (`gpu-nvidia`)

- **CUDA Toolkit**: Install CUDA 12.x+ and export `CUDA_PATH=/usr/local/cuda` (and add `$CUDA_PATH/bin` to `PATH` and `$CUDA_PATH/lib64` to `LD_LIBRARY_PATH` in the runner service `.env`).
- **Vulkan ICD**: Ensure `/usr/share/vulkan/icd.d/nvidia_icd.json` is installed with the NVIDIA driver so `wgpu-spirv` and `wgpu` run directly on the NVIDIA GPU.
- **Python DLPack zero-copy tests (optional)**: Installing `torch` (CUDA build) or `cupy` in the runner's Python environment automatically activates zero-copy CUDA DLPack v1.0 GPU-to-GPU interop tests in `python/tests/test_libresparse.py`.
- **Multi-GPU / NVLink**: On multi-GPU hosts (e.g., 2×–8× A100/H100), verify peer topology with `nvidia-smi topo -m`; multi-GPU tests (`tests/distributed.rs`, `capi` `ls_mg_*`, Python `MultiGpuContext`) automatically detect available devices.

### AMD GPU / APU Runner (`gpu-amd`)

- **Mesa RADV (Vulkan SPIR-V)**: Install up-to-date `mesa-vulkan-drivers` (Mesa 24.0+ recommended) providing `/usr/share/vulkan/icd.d/radeon_icd*.json`. RADV natively supports `shaderFloat64` (`wgpu-spirv` `f64`).
- **ROCm / HIP (for future `hip` backend testing)**:
  - Install ROCm 6.x+ and add the runner user to both `render` and `video` groups so `/dev/kfd` and `/dev/dri/renderD*` are accessible (`ls -l /dev/kfd`).
  - Target RDNA 3 / RDNA 3.5 APUs (`gfx1103`, `gfx1150`, `gfx1151`) or discrete RDNA 2/3/4 GPUs. If running on an APU whose GFX target is not yet listed in your installed ROCm release, set `HSA_OVERRIDE_GFX_VERSION` appropriately in the runner environment (e.g., `11.0.0` for `gfx1103`).
- **APU Unified Memory / GTT Sizing**:
  - On AMD APUs with large system RAM, the default Linux kernel GTT/TTM pool often caps GPU-accessible system memory to 50% of RAM. For large sparse direct factorizations and benchmarks, increase the TTM pool via kernel boot parameters (e.g., in `/etc/default/grub`):
    ```text
    amdgpu.gttsize=65536 ttm.pages_limit=16777216 ttm.page_pool_size=16777216
    ```
    *(Example for 64 GiB GTT on a 96–128 GiB APU; adjust `pages_limit` in 4 KiB pages to fit your machine's RAM and reboot.)*

### Intel GPU / iGPU Runner (`gpu-intel`)

- **Mesa ANV (Vulkan SPIR-V)**: Install Mesa 24.1+ (`mesa-vulkan-drivers`) providing `/usr/share/vulkan/icd.d/intel_icd*.json`, and add the runner user to the `render` group.
- **FP64 (`shaderFloat64`) Support**:
  - **Xe-LPG / Xe2 / Xe3** (Core Ultra Meteor Lake, Arrow Lake, Lunar Lake, Panther Lake; Arc Battlemage): native `shaderFloat64` works out of the box with `wgpu-spirv`.
  - **Xe-LP / Arc Alchemist fallback**: Hardware lacks native FP64 ALU pipes; Mesa 24.1+ provides software FP64 emulation in ANV when `fp64_workaround_enabled=true` is enabled (either via the `intel_fp64_workaround=true` workflow input in `hardware-verify.yml` or in `~/.drirc`).

### Apple Silicon Runner (`gpu-apple`)

- **Why self-hosted**: GitHub-hosted macOS runners execute inside virtualized VMs with a restricted paravirtualized Metal device (`Apple Paravirtual device`, no `Apple7`+ / `Metal3` / `simdgroup` hardware features) and variable MacCloud provisioning queues. Bare-metal Apple Silicon hardware (Mac mini / Mac Studio / MacBook Pro) provides native Metal 3 execution and full unified memory bandwidth.
- **Prerequisites**:
  - Xcode Command Line Tools (`xcode-select --install`), Homebrew `cmake`, CPython 3.12 (`brew install python@3.12 cmake`), and Rust `stable` (`aarch64-apple-darwin`).
  - Register the runner with labels `self-hosted,macos,gpu-apple`.
  - Note: Apple Silicon Metal supports `f32` (`wgpu`) natively; `f64` (`wgpu-spirv`) is not supported by Metal/WGSL, so the `apple-gpu` job exercises the `wgpu` (`f32`) Rust, C/C++, and Python suites.

---

## Feeding Hardware Benchmarks into the Documentation Site

When `run_benchmarks=true` is selected on `hardware-verify.yml`, the workflow runs the benchmark suite and uploads JSON results as a GitHub Actions artifact (`benchmarks-<vendor>`). Maintainers can download those JSON files into `benches/data/`, regenerate SVG figures via:

```bash
python3 scripts/generate_bench_charts.py
```

and commit the updated figures/data so [`.github/workflows/pages.yml`](https://github.com/greenbrettmichael/libresparse/blob/main/.github/workflows/pages.yml) publishes them to the [Benchmark Explorer](/benchmarks/).
