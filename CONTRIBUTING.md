# Contributing to `libresparse`

Thank you for your interest in contributing to `libresparse`!

## Development Workflow & Local Verification

Pull requests are automatically validated by [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on free GitHub-hosted Linux runners using **Mesa Lavapipe** software Vulkan (`wgpu` + `wgpu-spirv`).

Before opening a pull request, please verify locally:

```bash
# 1. Formatting (Rust workspace + Python crate)
cargo fmt --all --check
cargo fmt --manifest-path python/Cargo.toml --check

# 2. Multi-feature Clippy (zero warnings)
cargo clippy --lib --tests -- -D warnings
cargo clippy --lib --tests --features cuda -- -D warnings
cargo clippy --lib --tests --features wgpu -- -D warnings
cargo clippy --lib --tests --features wgpu-spirv -- -D warnings
cargo clippy --lib --tests --features all-interop -- -D warnings
cargo clippy -p libresparse-capi --features cuda,wgpu-spirv -- -D warnings
cargo clippy --manifest-path python/Cargo.toml --no-default-features --features wgpu-spirv -- -D warnings

# 3. Rustdoc & C99/C++11 header validation
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features cuda,wgpu-spirv,all-interop
cc  -std=c99   -Wall -Wextra -pedantic -fsyntax-only capi/include/libresparse.h
c++ -x c++ -std=c++11 -Wall -Wextra -pedantic -fsyntax-only capi/include/libresparse.h
```

### Testing Without a Discrete GPU (Mesa Lavapipe)

On Linux, install `mesa-vulkan-drivers` and point the Vulkan loader at Lavapipe:

```bash
LVP_ICD=$(ls /usr/share/vulkan/icd.d/lvp_icd*.json | head -n 1)
export VK_DRIVER_FILES="$LVP_ICD"
export VK_ICD_FILENAMES="$LVP_ICD"

cargo test --release --features wgpu-spirv,all-interop
```

### Updating Binding API Documentation

If you edit public C/C++ symbols in `capi/include/libresparse.h` or Python bindings in `python/src/*.rs`, keep Doxygen/NumPyDoc comments up to date and regenerate the VitePress binding reference pages:

```bash
python3 scripts/generate_binding_api_docs.py
npm --prefix docs run docs:build
```

## Self-Hosted Multi-GPU Runners (Maintainers)

Full NVIDIA, AMD, Intel, and Apple Silicon (Metal) hardware verification is run manually via [`.github/workflows/hardware-verify.yml`](.github/workflows/hardware-verify.yml) (`workflow_dispatch` only — never on fork PRs).

For runner labels, security guardrails, CUDA / Mesa RADV / ROCm / Intel ANV / Apple Metal driver setup, GTT memory configuration, and benchmark capture instructions, see [`docs/guide/ci-and-runners.md`](docs/guide/ci-and-runners.md).
