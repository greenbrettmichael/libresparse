# Spectral, Complex, Matrix Functions & Optimization Benchmarks

Cross-backend comparisons for split-SoA Complex arithmetic, randomized SVD, matrix functions, Riccati control, Jacobian-Free Newton–Krylov, and GPU ADMM quadratic programming.

## Complex Arithmetic (`4096²`) & Strided-Batched Speedup

<div class="bench-figure">
  <img src="/figures/complex_and_batched.svg" alt="Complex arithmetic and strided-batched speedup vs native CUDA" />
</div>

<BenchmarkChart
  dataset="complex"
  title="Scaled Complex Arithmetic (4096² BLAS-3/Direct, 1024² SVD, 512² SpMM)"
  subtitle="Split-SoA Complex<f64> & Complex<f32> vs native cuBLAS / cuSOLVER / cuSPARSE"
/>

## Randomized SVD (`rsvd_csr` & `rsvd_dense`)

<BenchmarkChart
  dataset="spectral"
  title="Randomized SVD (500K×100K Sparse 8M nnz & 8192×4096 Dense)"
  subtitle="Halko–Martinsson–Tropp rSVD vs native cuSPARSE/cuBLAS/cuSOLVER reference"
/>

## Matrix Functions, Control & Optimization

<div class="bench-figure">
  <img src="/figures/matrix_functions_and_opt.svg" alt="Matrix functions, Riccati control, and optimization speedup vs native CUDA" />
</div>

<BenchmarkChart
  dataset="matfun_opt"
  title="Matrix Functions, Riccati Control, NLLS, JFNK & ADMM QP vs Native CUDA 12.8"
  subtitle="Includes Higham expm, QDWH polar, CARE/DARE, Dense LM, Bratu JFNK, and cuDSS ADMM QP comparisons"
/>

> **Preconditioned JFNK Highlight**: Adding `AmgPreconditioner` to `JfnkSolver` on the 2D Bratu nonlinear PDE (`64×64`, $\lambda=3.0$) drops solve time from `77.45 ms` to **`5.14 ms`** (`f64`) — **55.3× faster** than unpreconditioned native CUDA (`284.11 ms`) and **18.8× faster** even on Vulkan SPIR-V (`15.15 ms`).
