# Python & Zero-Copy DLPack (`libresparse`)

`python/` provides PyO3 bindings with **zero-copy DLPack v1.0** interoperability so GPU tensors can move seamlessly between **PyTorch**, **JAX**, **CuPy**, **NumPy**, **SciPy**, and `libresparse` without PCIe copies.

## Building & Installing

```bash
cd python
pip install maturin numpy scipy pytest
maturin develop --release --features cuda

# Run the Python test suite
pytest tests/test_libresparse.py
```

For cross-vendor Vulkan SPIR-V or WebGPU builds:

```bash
maturin develop --release --features wgpu-spirv
```

## Quickstart: SciPy Sparse Direct & AMG-PCG

```python
import numpy as np
import scipy.sparse as sp
import libresparse as ls

ctx = ls.Context("cuda")  # or "wgpu-spirv" / "wgpu"

# Build a 2D Poisson CSR matrix on GPU
n = 64
d = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
A_scipy = sp.kronsum(d, d, format="csr").astype(np.float64)
b_np = np.ones(n * n, dtype=np.float64)

A = ls.CsrMatrix.from_scipy(ctx, A_scipy)
b = ls.DeviceVec.from_numpy(ctx, b_np)

# 1. Sparse Direct Cholesky (analyze + factorize)
chol = ls.SparseCholesky.factorize(A, ordering="nd")
x_direct = chol.solve(b).to_numpy()

# 2. Algebraic Multigrid + PCG
amg = ls.Preconditioner.amg(A)
x_pcg, report = ls.pcg(A, b, precond=amg, rtol=1e-10)
print(f"PCG converged={report.converged} in {report.iterations} iters")
```

## Zero-Copy DLPack v1.0 Interop (PyTorch / CuPy / JAX)

```python
import torch
import libresparse as ls

ctx = ls.Context("cuda")

# Zero-copy import from PyTorch CUDA tensor
t_in = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)
m_ls = ls.from_dlpack(ctx, t_in)

# Zero-copy export back to PyTorch
t_out = torch.from_dlpack(m_ls)
```

## Full Python API Reference

Browse the complete class-by-class and function-by-function Python API documentation (all **33 classes** with methods/properties, **43 functions**, DLPack v1.0 protocol, parameters, exceptions, and references):

- [Python API Overview, DLPack v1.0 Interop & Symbol Index](/api-python/)
- [Core Containers, Sparse Formats, Direct Solvers, Preconditioners & Krylov](/api-python/core-and-solvers)
- [Spectral, Randomized, Tensors, Trace, Tensor Cores, Optimization & Multi-GPU](/api-python/advanced-and-distributed)

## Multi-GPU, Tensor Cores, Randomized & Optimization in Python

The Python package also exposes:
- **Multi-GPU**: `MultiGpuContext`, `MultiGpuSparseCholesky`, `MultiGpuSparseLdlt`, `MultiGpuSparseLu`, `mg_csr_spmv`, `mg_csr_spmm`, `mg_pcg_solve`, `mg_gmres_solve`, `mg_bicgstab_solve`, `cuda_device_count`, `cuda_peer_matrix`, `mpi_is_available`
- **Tensor Cores & Mixed-Precision**: `tensor_core_capabilities`, `gemm_mixed`, `csr_spmm_mixed`, `csr_sddmm_mixed`, `mixed_precision_dense_cholesky_lowp_solve`, `mixed_precision_sparse_cholesky_lowp_solve`
- **Spectral, Randomized, Tensors & Trace**: `lobpcg`, `rsvd`, `nystrom_approx`, `nystrom_pcg`, `interpolative_decomp`, `cur_decomp`, `DenseTensor`, `hosvd`, `tucker_hooi`, `cp_als`, `tt_svd`, `tt_round`, `hutchpp_trace`, `hutchpp_trace_fun`, `xtrace`, `xtrace_diag`
- **Optimization**: `nlls_lm_solve`, `nlls_dogleg_solve`, `jfnk_solve`, `AndersonAccelerator`, `AdmmQpSolver`
