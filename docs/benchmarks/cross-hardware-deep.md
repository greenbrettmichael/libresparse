# Deep All-Methods Cross-Hardware Matrix

This page tracks **`libresparse`'s 99-workload Deep Cross-Hardware Suite** across all **4 GPU hardware platforms** (**NVIDIA CUDA**, **AMD ROCm / Mesa RADV**, **Intel Mesa ANV**, and **Apple Silicon Metal**) and both precisions (`f32` and `f64`).

Combined with the [12-workload Core Cross-Hardware Suite](/benchmarks/cross-hardware), this brings full cross-hardware coverage to **111 standardized workloads** spanning every solver domain in `libresparse`. Both the core and deep suites pair `libresparse` against native vendor baselines (`CUDA`/`cuBLAS`/`cuSPARSE`/`cuSOLVER`/`cuDSS`, `ROCm`/`rocBLAS`/`rocSPARSE`/`rocSOLVER`, Intel `oneMKL` SYCL/Level-Zero GPU, and Apple `MPSMatrix` + `Accelerate`) whenever a vendor library supports the operation, and explicitly mark unsupported vendor cells.

## Domain Coverage (99 Deep Workloads)

| Domain | Count | Representative Methods |
| :--- | :---: | :--- |
| **BLAS-1/2/3 & Views** | 5 | `axpy`, `nrm2`, `gemv`, `trsm`, `gemm_view` |
| **Dense Decompositions** | 12 | `ldlt`, `svd`, `rsvd`, `eigh`, `eig_general`, `generalized_eigh`, `schur`, `qr_pivoted`, `lstsq`, `norm`, `cond`, `det`/`inv` |
| **Batched Dense** | 7 | `cholesky`, `lu`, `qr`, `trsm`, `eigh`, `svd`, `solve` (strided-batched) |
| **Tensor Core & Mixed Precision** | 3 | `gemm_f16`, `gemm_bf16`, `cholesky_mixed_ir` |
| **Sparse Formats & Ops** | 8 | `csc`, `bsr`, `coo`, `sell_c_sigma`, `blocked_ell` SpMV/SpMM, `csr_add`, `csr_transpose`, `csr_scale` |
| **Sparse Direct & Banded** | 16 | `ldlt`, `lu`, `qr`, `cholesky_multi_rhs`, `selected_inverse`, `cholesky_64`, `lu_64`, `lu_refactor`, `schur_complement`, `sparse_lstsq`, `sptrsv`, `tridiagonal`, `banded_cholesky`, `banded_lu`, `rcm_ordering`, `amd_ordering` |
| **Preconditioners** | 7 | `ilu0`, `iluk`, `ic0`, `amg` (SA-AMG), `spai`, `polynomial`, `block_jacobi` |
| **Krylov & Nonlinear** | 11 | `gmres`, `bicgstab`, `minres`, `lsqr`, `lsmr`, `chebyshev`, `block_cg`, `block_gmres`, `cg_multi_rhs`, `jfnk`, `preconditioned_gmres` |
| **Spectral & Randomized** | 7 | `lanczos`, `arnoldi`, `lobpcg`, `shift_invert`, `nystrom_pcg`, `id`/`cur`, `hutchinson`/`slq` trace |
| **Matrix Functions & Control** | 7 | `expm`, `logm`, `sqrtm`, `polar`, `sylvester`/`lyapunov`, `care`, `dare` |
| **Tensors, Optimization & Distributed** | 5 | `cp_als`, `tucker_hosvd`, `admm_qp`, `bfgs`/`lbfgs`, `distributed_single_rank` |
| **Complex (`Complex<f32>` / `Complex<f64>`)** | 11 | `complex_gemm`, `complex_cholesky`, `complex_lu`, `complex_qr`, `complex_svd`, `complex_eigh`, `complex_spmv`, `complex_spmm`, `complex_krylov`, `complex_direct`, `complex_matfun` |

## Interactive 99-Workload Deep Explorer

Use the search bar, domain filter chips, precision toggle (`f32` / `f64`), and per-platform tabs to inspect every workload across NVIDIA, AMD, Intel, and Apple Silicon:

::: info Apple Silicon Baseline Note (Metal GPU vs. Accelerate CPU/AMX)
On Apple Silicon, `libresparse` executes exclusively on the **Metal GPU** (`metal-native`, `wgpu-msl`, `wgpu-wgsl`). Where Apple's GPU library (`MPSMatrix` / `native_mps`) does not provide an operation, the table includes Apple **Accelerate (`native_accelerate`)** as a **CPU + AMX coprocessor reference baseline** (labeled `CPU` execution).

For small-to-medium latency-sensitive dense direct, spectral, and sparse-direct workloads (`n = 256–1024`, `64²–96²` grids — such as `dense_geqp3_512`, `dense_gelsd_512`, `dense_gees_256`, `dense_geev_256`, `dense_ldlt_1024`, `sparse_qr_2d_64`, and `sparse_ldlt_2d_96`), CPU/AMX enjoys near-zero dispatch and synchronization latency compared to GPU command-buffer submission. Parity with CPU/AMX on those small-`N` GPU-vs-CPU pairs is therefore out of scope; true Apple GPU-vs-GPU comparisons are those paired against **`native_mps`**.
:::

<CrossHardwareBench dataset="deep" />

## Reproducing & Updating Deep Results

Trigger the manual [`Hardware Verification (Self-Hosted Multi-GPU)`](https://github.com/greenbrettmichael/libresparse/actions/workflows/hardware-verify.yml) workflow with:

- `run_benchmarks: true`
- `benchmark_suite: all` (captures both the 12 core + 99 deep workloads) or `deep` (99 deep workloads only)
- `publish_to_pages: true`

You can also capture the deep suite locally on any supported GPU host:

```bash
# Run on the matching host: nvidia | amd | intel | apple
python3 -W error scripts/run_hardware_benchmarks.py \
  --platform nvidia \
  --suite deep \
  --deep-output benches/data/hw_nvidia_deep.json

# Merge per-platform deep JSON files into benches/data/cross_hardware_deep.json
python3 -W error scripts/merge_hardware_benchmarks.py \
  --suite deep \
  --preserve-existing \
  --seed-pending
```

### Benchmark Harness Sources

- Entry point & CLI (`--suite core|deep|all`): [`benches/cross_hardware.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware.rs)
- Shared harness & workload registry: [`benches/cross_hardware_mods/mod.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_mods/mod.rs)
- Domain runners: [`dense.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_mods/dense.rs), [`sparse.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_mods/sparse.rs), [`iterative.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_mods/iterative.rs), [`spectral_and_advanced.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_mods/spectral_and_advanced.rs), [`complex.rs`](https://github.com/greenbrettmichael/libresparse/blob/main/benches/cross_hardware_mods/complex.rs)
- Deep workload metadata catalog: [`scripts/deep_workloads.py`](https://github.com/greenbrettmichael/libresparse/blob/main/scripts/deep_workloads.py)
