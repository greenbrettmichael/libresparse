# Multi-GPU Scaling Benchmarks (4× NVIDIA A100-SXM4-80GB)

Measured on **4× NVIDIA A100-SXM4-80GB** GPUs interconnected over a full **`NV12` NVLink P2P mesh** (`cuda_p2p = true`, all 4×4 peer access entries `true`, CUDA 12.8.93, 64 vCPUs, 1001 GB RAM), verified with both in-process NVLink P2P (`InProcessComm`) and multi-process OpenMPI (`mpirun -np 2` and `mpirun -np 4`).

## Strong Scaling & Async NVLink P2P Optimization Gains

<div class="bench-figure">
  <img src="/figures/multi_gpu_a100_scaling.svg" alt="4x NVIDIA A100-SXM4-80GB NVLink scaling and optimization gains" />
</div>

<BenchmarkChart
  dataset="distributed_pcg"
  title="2D 512² Distributed PCG (BJ-IC0, N=262K, f64) — 4× A100 Strong Scaling"
  subtitle="Baseline vs Optimized Async NVLink P2P + Lock-Free SpinBarrier (1.90× wall-clock, 2.22×/iter at P=4)"
/>

## Complete 4× A100-SXM4 NVLink Results (`f64`)

| Benchmark | Ranks ($P$) | Baseline | Optimized | Opt Gain | Max RelErr |
|---|---:|---:|---:|---:|---:|
| **2D $1024^2$ SpMV** ($N=1.05\text{M}$, $\text{nnz}=5.24\text{M}$) | 1 | `0.066 ms` (`1271 GB/s`) | `0.067 ms` (`1256 GB/s`) | 0.99× | `1.20e-16` |
| | 2 | `0.215 ms` (`390 GB/s`) | **`0.179 ms`** (`468 GB/s`) | **1.20×** | `1.20e-16` |
| | 4 | `0.410 ms` (`204 GB/s`) | **`0.256 ms`** (`328 GB/s`) | **1.60×** | `1.20e-16` |
| **2D $1024^2$ SpMM** ($K=16$) | 1 | `0.309 ms` (`542 GF/s`) | `0.311 ms` (`540 GF/s`) | 0.99× | — |
| | 2 | `0.478 ms` (`351 GF/s`) | **`0.420 ms`** (`399 GF/s`) | **1.14×** | — |
| | 4 | `0.525 ms` (`319 GF/s`) | **`0.425 ms`** (`394 GF/s`) | **1.24×** | — |
| **2D $512^2$ PCG (BJ-IC0)** ($N=262\text{K}$) | 1 (35 it) | `160.43 ms` | `155.78 ms` | 1.03× | `5.36e-9` |
| | 2 (40 it) | `124.26 ms` | **`113.00 ms`** (`1.38×` vs $P=1$) | **1.10×** | `4.81e-9` |
| | 4 (41 it) | `103.53 ms` | **`82.04 ms`** (**`1.90×`** vs $P=1$) | **1.26×** | `3.71e-9` |
| **2D $256^2$ Cholesky** (factor / solve) | 1 (`sep=0`) | `6.1 / 2.91 ms` | `6.1 / 2.92 ms` | 1.00× | `3.54e-15` |
| | 2 (`sep=280`) | `288.3 / 50.83 ms` | **`61.0 / 36.14 ms`** | **4.73× / 1.41×** | `3.89e-15` |
| | 4 (`sep=586`) | `314.9 / 99.06 ms` | **`251.5 / 82.59 ms`** | **1.25× / 1.20×** | `4.29e-15` |
| **3D $32^3$ Cholesky** (factor / solve) | 1 (`sep=0`) | `11.6 / 4.37 ms` | `11.7 / 4.53 ms` | 0.99× | `5.44e-16` |
| | 2 (`sep=1024`) | `782.7 / 49.35 ms` | **`441.9 / 38.11 ms`** | **1.77× / 1.29×** | `6.20e-16` |
| | 4 (`sep=1977`) | `1092.7 / 75.25 ms` | **`843.4 / 44.55 ms`** | **1.30× / 1.69×** | `6.01e-16` |
| **2D $160^2$ LDL$^T$** (exact inertia `+18763/-6837/0`) | 4 (`sep=318`) | `207.8 / 5.99 ms` | **`193.1 / 5.32 ms`** | **1.08× / 1.13×** | `8.83e-11` |
| **2D $160^2$ LU** (factor / solve) | 4 (`sep=318`) | `85.3 / 6.06 ms` | `108.9 / 5.94 ms` | 0.78× / 1.02× | `5.27e-16` |

## Multi-Process MPI Verification

```text
mpirun -np 2 ./target/release/examples/mpi_distributed_test
  PASSED (SpMV=1.62e-16, PCG=20 iters, GMRES-RAS=8 iters, Cholesky=3.20e-16,
          LDLT=2.19e-16 inertia={+170/-86/0}, LU+LU^T=OK)

mpirun -np 4 ./target/release/examples/mpi_distributed_test
  PASSED (SpMV=1.63e-16, PCG=22 iters, GMRES-RAS=10 iters, Cholesky=3.35e-16,
          LDLT=1.88e-16 inertia={+170/-86/0}, LU+LU^T=OK)
```
