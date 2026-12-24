# Multi-GPU & Distributed Linear Algebra

`libresparse::distributed` provides portable multi-GPU and distributed-memory linear algebra with `cuSPARSE Mg` and `cuDSS MG` parity — scaling across multiple physical GPUs in one node (NVLink / PCIe P2P) or across nodes via runtime-loaded MPI (`libmpi.so`).

## Communicator & Topology Layer

| Type | Use Case | Transport |
|---|---|---|
| `SingleRankComm` | Zero-overhead single-GPU fallback | Local no-op |
| `InProcessComm` | Multi-threaded single-node multi-GPU | Lock-free hybrid `SpinBarrier` + batched async CUDA NVLink/PCIe P2P (`cuMemcpyPeerAsync` / `cuMemcpyDtoDAsync_v2`) |
| `MpiComm` | Multi-process / multi-node HPC clusters | Runtime `dlopen` of system `libmpi.so` (zero compile-time MPI SDK requirement) |

Discover hardware topology at runtime with `cuda_device_count()`, `cuda_peer_matrix()`, and `MultiGpuContext::new(n_gpus)`.

## Distributed SpBLAS & Krylov Solvers

- **Containers**: `RowPartition`, `DistributedVec`, `DistributedDenseMatrix`, `DistributedCsrMatrix`, with cached `HaloExchangePlan`.
- **Operations**: `dist_scal`, `dist_axpy`, `dist_dot`, `dist_nrm2`, `dist_csr_spmv`, `dist_csr_spmm`.
- **Krylov & Domain Preconditioners**:
  - `dist_pcg_solve`, `dist_gmres_solve`, `dist_bicgstab_solve`
  - `DistIdentityPreconditioner`, `DistJacobiPreconditioner`, `DistBlockJacobiPreconditioner` (`Ic0`, `Ilu0`, `SparseCholesky`, `SparseLu`), and `DistRasPreconditioner` (1-overlap Restricted Additive Schwarz).

## Distributed & Multi-GPU Direct Solvers

Using recursive nested-dissection separator trees (`DomainDecompositionPlan`):

- **Rank-SPMDs**: `DistributedSparseCholesky`, `DistributedSparseLdlt` (with exact global `Inertia`), `DistributedSparseLu` (normal & transpose solves).
- **One-Call Single-Node Multi-GPU Wrappers**: `MultiGpuSparseCholesky`, `MultiGpuSparseLdlt`, `MultiGpuSparseLu`.
- `DistributedSparseCholesky` assembles sparse $B_p$ / $B_p^T$ on-device via `scatter_csr_to_col_major_kernel` and forms the Schur complement via forward-only triangular solves ($Z = L^{-1} P B$, $S_p = -Z^T Z$).

```rust
use libresparse::prelude::*;

fn multi_gpu_cholesky(
    a_nrows: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    values: &[f64],
    b: &[f64],
) -> libresparse::Result<Vec<f64>> {
    let mg = MultiGpuContext::<CudaRuntime>::all_cuda_devices()?;
    let mut solver = MultiGpuSparseCholesky::analyze(&mg, a_nrows, row_ptr, col_idx)?;
    solver.factorize(&mg, values)?;
    solver.solve(&mg, b)
}
```

Verified on **4× NVIDIA A100-SXM4-80GB** (full `NV12` NVLink mesh) with both in-process P2P and `mpirun -np 2` / `-np 4`. See [4× A100 Multi-GPU Benchmarks](/benchmarks/distributed).
