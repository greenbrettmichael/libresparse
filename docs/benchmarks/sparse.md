# Sparse Formats, Direct Solvers & AMG Benchmarks

Cross-backend comparisons against native **cuSPARSE 12.8** (`CSR`, `BSR`, `SLICED_ELL`, `BLOCKED_ELL`, `csric02`, `csrilu02`, `SpSV`) and **`cuDSS 0.7.0`** on RTX 4090 Laptop GPU.

## Specialized Sparse Formats SpMM (`CSR`, `BSR`, `SELL-C-σ`, `Blocked-ELL`)

<div class="bench-figure">
  <img src="/figures/sparse_formats_and_spmm.svg" alt="Sparse formats SpMM speedup vs native cuSPARSE 12.8" />
</div>

<BenchmarkChart
  dataset="spmm"
  title="Sparse Matrix-Matrix Multiplication (SpMM) vs Native cuSPARSE 12.8"
  subtitle="Toggle f64 / f32 and Speedup / Latency across CSR, BSR, SELL-C-σ, and Blocked-ELL"
/>

## Out-of-L2 Sparse SpMV Bandwidth (`20M–38M` nnz)

<BenchmarkChart
  dataset="spmv_bw"
  title="Out-of-L2 Sparse SpMV Effective Memory Bandwidth (GB/s)"
  subtitle="20M–38M non-zeros across CSR, 64-bit CSR64, BSR, and Complex CSR"
/>

## Sparse Direct Solvers (`SparseCholesky` & `SparseLdlt` vs `cuDSS 0.7.0`)

<div class="bench-figure">
  <img src="/figures/sparse_direct_and_amg.svg" alt="Sparse direct solvers vs cuDSS 0.7.0 and 1M-DOF SA-AMG preconditioner solve latency" />
</div>

<BenchmarkChart
  dataset="sparse_direct"
  title="Sparse Direct Factorization Speedup vs Native cuDSS 0.7.0"
  subtitle="Supernodal multifrontal GPU SparseCholesky & SparseLdlt with Nested Dissection ordering"
/>

## 1M-DOF SA-AMG & Async GPU Preconditioners vs `cuSPARSE IC(0)/ILU(0)`

<BenchmarkChart
  dataset="amg"
  title="Large-Scale Preconditioned Krylov Solve vs Native cuSPARSE IC(0)/ILU(0)"
  subtitle="SA-AMG, ParIC(0), SPAI, and AINV up to 1.05M DOFs (2D 1024² & 3D 80³)"
/>
