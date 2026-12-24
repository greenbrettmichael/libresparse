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

> **Preconditioned JFNK Highlight**: Adding `AmgPreconditioner` to `JfnkSolver` on the 2D Bratu nonlinear PDE (`64×64`, $\lambda=3.0$) drops solve time from `74.20 ms` to **`5.04 ms`** (`f64`) — **56.4× faster** than unpreconditioned native CUDA (`284.11 ms`) and **30.2× faster** even on Vulkan SPIR-V (`9.42 ms`), with WebGPU WGSL reaching **`11.06 ms`** (`f32`, **11.6×** vs native `f32`).

## Cross-Backend Deep Solvers: Nyström-PCG, ID/CUR, Tensors & Stochastic Trace

Complete cross-backend parity across **CUDA**, **Vulkan SPIR-V** (`f64`/`f32`), and **WebGPU WGSL** (`f32`) for the randomized kernel, tensor decomposition, and stochastic trace suites.

<div class="bench-figure">
  <img src="/figures/deep_solvers_cross_backend.svg" alt="Cross-backend latency across Nyström-PCG, ID/CUR, Tensor Decompositions, and Stochastic Trace" />
</div>

### Randomized Nyström & Nyström-PCG

<BenchmarkChart
  dataset="nystrom"
  title="Randomized Nyström Low-Rank Approximation & Nyström-PCG Latency (ms)"
  subtitle="Toggle f64 / f32 across dense kernel Nyström, Nyström-PCG vs Jacobi-PCG, and Sparse RBF MatVec"
/>

### Interpolative Decomposition (ID) & CUR

<BenchmarkChart
  dataset="id_cur"
  title="Interpolative Decomposition (ID) & CUR Factorization Latency (ms)"
  subtitle="Toggle f64 / f32 across Dense Column-ID, Two-Sided ID, Dense CUR, and Sparse CSR CUR"
/>

### High-Order Tensor Decompositions (HOSVD, Tucker HOOI, CP-ALS, Tensor-Train)

<BenchmarkChart
  dataset="tensor"
  title="Dense Tensor Decompositions & Contractions Latency (ms)"
  subtitle="Toggle f64 / f32 across 3D/4D HOSVD, Tucker HOOI, CP-ALS, TT-SVD, TT-Round, and Mode-n TTM"
/>

### Stochastic Trace & Matrix-Function Estimators (Hutch++, SLQ, XTrace, XDiag)

<BenchmarkChart
  dataset="trace"
  title="Stochastic Trace, Diagonal & SLQ Log-Det / Entropy Latency (ms)"
  subtitle="Toggle f64 / f32 across Hutch++, Hutchinson, XTrace, XDiag, and SLQ (Log-Det & Von Neumann Entropy)"
/>
