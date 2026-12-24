---
outline: [2, 3]
---

# Spectral, Complex, Optimization, Tensors & Multi-GPU (C / C++)

Complex dense/sparse/spectral solvers, matrix functions and control equations, 64-bit CSR and zero-copy GPU interop, nonlinear optimization (LM, Dogleg, JFNK, Anderson, ADMM), randomized Nyström/ID/CUR, tensor decompositions, stochastic trace estimation, and multi-GPU / distributed solvers. (**307** functions.)

## Sections on This Page

- [POD Configuration & Report Structs](#pod-configuration-report-structs) (5 functions)
- [Additional Enums, Opaque Handles & POD Structs](#additional-enums-opaque-handles-pod-structs) (22 functions)
- [Complex Arithmetic, Dense/Spectral, Sparse Direct & Krylov Solvers](#complex-arithmetic-dense-spectral-sparse-direct-krylov-solvers) (61 functions)
- [Matrix Functions, 64-Bit Index CSR Pipeline & Zero-Copy GPU Interop](#matrix-functions-64-bit-index-csr-pipeline-zero-copy-gpu-interop) (52 functions)
- [Control Theory, Matrix Equations & Extended Matrix Functions](#control-theory-matrix-equations-extended-matrix-functions) (15 functions)
- [GPU Optimization & Nonlinear Solvers (Levenberg-Marquardt, Dogleg, JFNK, Anderson Acceleration, ADMM QP)](#gpu-optimization-nonlinear-solvers-levenberg-marquardt-dogleg-jfnk-anderson-acceleration-admm-qp) (24 functions)
- [Randomized Nystrom Approximation & Nystrom-PCG Preconditioner](#randomized-nystrom-approximation-nystrom-pcg-preconditioner) (10 functions)
- [GPU Tensor Decompositions (DenseTensor, Tucker/HOSVD/HOOI, CP-ALS, TT-SVD)](#gpu-tensor-decompositions-densetensor-tucker-hosvd-hooi-cp-als-tt-svd) (45 functions)
- [GPU Interpolative Decomposition (ID) & CUR Matrix Factorizations](#gpu-interpolative-decomposition-id-cur-matrix-factorizations) (22 functions)
- [GPU Stochastic Trace & Diagonal Estimation (Hutch++ / SLQ / XTrace / XDiag)](#gpu-stochastic-trace-diagonal-estimation-hutch-slq-xtrace-xdiag) (19 functions)
- [Multi-GPU & Distributed Linear Algebra (cuDSS MG / cuSPARSE Mg Parity)](#multi-gpu-distributed-linear-algebra-cudss-mg-cusparse-mg-parity) (32 functions)

## POD Configuration & Report Structs {#pod-configuration-report-structs}

### `ls_iterative_config_default`

```c
LS_API ls_iterative_config_t ls_iterative_config_default(void);
```

Return default configuration parameters for `ls_iterative_config_t`.

**Returns:** Default iterative solver configuration.

### `ls_gmres_config_default`

```c
LS_API ls_gmres_config_t ls_gmres_config_default(void);
```

Return default configuration parameters for `ls_gmres_config_t`.

**Returns:** Default GMRES / FGMRES configuration.

### `ls_refinement_config_default`

```c
LS_API ls_refinement_config_t ls_refinement_config_default(void);
```

Return default configuration parameters for `ls_refinement_config_t`.

**Returns:** Default mixed-precision iterative refinement configuration.

### `ls_ldlt_config_default`

```c
LS_API ls_ldlt_config_t ls_ldlt_config_default(void);
```

Return default configuration parameters for `ls_ldlt_config_t`.

**Returns:** Default sparse `L D Lᵀ` configuration.

### `ls_sparse_lu_config_default`

```c
LS_API ls_sparse_lu_config_t ls_sparse_lu_config_default(void);
```

Return default configuration parameters for `ls_sparse_lu_config_t`.

**Returns:** Default sparse LU configuration.

## Additional Enums, Opaque Handles & POD Structs {#additional-enums-opaque-handles-pod-structs}

### `ls_amg_config_default`

```c
LS_API ls_amg_config_t           ls_amg_config_default(void);
```

Return default configuration parameters for `ls_amg_config_t`.

**Returns:** Default AMG preconditioner configuration.

### `ls_fcg_config_default`

```c
LS_API ls_fcg_config_t           ls_fcg_config_default(void);
```

Return default configuration parameters for `ls_fcg_config_t`.

**Returns:** Default Flexible CG configuration.

### `ls_idrs_config_default`

```c
LS_API ls_idrs_config_t          ls_idrs_config_default(void);
```

Return default configuration parameters for `ls_idrs_config_t`.

**Returns:** Default IDR(s) solver configuration.

### `ls_lobpcg_config_default`

```c
LS_API ls_lobpcg_config_t        ls_lobpcg_config_default(size_t num_eigenvalues);
```

Return default configuration parameters for `ls_lobpcg_config_t` targeting `num_eigenvalues` eigenpairs.

**Parameters**

- `num_eigenvalues` — Number of desired eigenpairs `k`.

**Returns:** Default LOBPCG configuration.

### `ls_lanczos_config_default`

```c
LS_API ls_lanczos_config_t       ls_lanczos_config_default(size_t num_eigenvalues);
```

Return default configuration parameters for `ls_lanczos_config_t` targeting `num_eigenvalues` eigenpairs.

**Parameters**

- `num_eigenvalues` — Number of desired eigenpairs `k`.

**Returns:** Default Thick-Restart Lanczos configuration.

### `ls_arnoldi_config_default`

```c
LS_API ls_arnoldi_config_t       ls_arnoldi_config_default(size_t num_eigenvalues);
```

Return default configuration parameters for `ls_arnoldi_config_t` targeting `num_eigenvalues` eigenpairs.

**Parameters**

- `num_eigenvalues` — Number of desired eigenpairs `k`.

**Returns:** Default Krylov-Schur Arnoldi configuration.

### `ls_rsvd_config_default`

```c
LS_API ls_rsvd_config_t          ls_rsvd_config_default(size_t rank);
```

Return default configuration parameters for `ls_rsvd_config_t` targeting rank `rank`.

**Parameters**

- `rank` — Target low-rank approximation rank `k`.

**Returns:** Default randomized SVD configuration.

### `ls_iluk_config_default`

```c
LS_API ls_iluk_config_t          ls_iluk_config_default(void);
```

Return default configuration parameters for `ls_iluk_config_t` (`ILU(k)` / `IC(k)`).

**Returns:** Default `ILU(k)` / `IC(k)` configuration.

### `ls_ilut_config_default`

```c
LS_API ls_ilut_config_t          ls_ilut_config_default(void);
```

Return default configuration parameters for `ls_ilut_config_t` (`ILUT`).

**Returns:** Default `ILUT` configuration.

### `ls_par_ilu_config_default`

```c
LS_API ls_par_ilu_config_t       ls_par_ilu_config_default(void);
```

Return default configuration parameters for `ls_par_ilu_config_t` (`ParILU(0)` / `ParIC(0)`).

**Returns:** Default parallel `ParILU(0)` / `ParIC(0)` configuration.

### `ls_spai_config_default`

```c
LS_API ls_spai_config_t          ls_spai_config_default(void);
```

Return default configuration parameters for `ls_spai_config_t`.

**Returns:** Default SPAI preconditioner configuration.

### `ls_ainv_config_default`

```c
LS_API ls_ainv_config_t          ls_ainv_config_default(void);
```

Return default configuration parameters for `ls_ainv_config_t`.

**Returns:** Default AINV / SAINV preconditioner configuration.

### `ls_equilibration_config_default`

```c
LS_API ls_equilibration_config_t ls_equilibration_config_default(void);
```

Return default configuration parameters for `ls_equilibration_config_t`.

**Returns:** Default matrix equilibration configuration.

### `ls_sqrtm_config_default`

```c
LS_API ls_sqrtm_config_t         ls_sqrtm_config_default(void);
```

Return default configuration parameters for `ls_sqrtm_config_t`.

**Returns:** Default matrix square-root configuration.

### `ls_polar_config_default`

```c
LS_API ls_polar_config_t         ls_polar_config_default(void);
```

Return default configuration parameters for `ls_polar_config_t`.

**Returns:** Default QDWH polar decomposition configuration.

### `ls_expmv_config_default`

```c
LS_API ls_expmv_config_t         ls_expmv_config_default(void);
```

Return default configuration parameters for `ls_expmv_config_t`.

**Returns:** Default Krylov `expmv` configuration.

### `ls_riccati_config_default`

```c
LS_API ls_riccati_config_t       ls_riccati_config_default(void);
```

Return default configuration parameters for `ls_riccati_config_t`.

**Returns:** Default CARE / DARE Riccati solver configuration.

### `ls_logm_config_default`

```c
LS_API ls_logm_config_t          ls_logm_config_default(void);
```

Return default configuration parameters for `ls_logm_config_t`.

**Returns:** Default matrix logarithm / fractional power configuration.

### `ls_eksm_config_default`

```c
LS_API ls_eksm_config_t          ls_eksm_config_default(void);
```

Return default configuration parameters for `ls_eksm_config_t`.

**Returns:** Default Extended Krylov Subspace Method configuration.

### `ls_adi_config_default`

```c
LS_API ls_adi_config_t           ls_adi_config_default(void);
```

Return default configuration parameters for `ls_adi_config_t`.

**Returns:** Default Low-Rank CF-ADI Lyapunov solver configuration.

### `ls_ir_config_default`

```c
LS_API ls_ir_config_t            ls_ir_config_default(void);
```

Return default configuration parameters for `ls_ir_config_t`.

**Returns:** Default built-in iterative refinement configuration.

### `ls_hybrid_memory_config_default`

```c
LS_API ls_hybrid_memory_config_t ls_hybrid_memory_config_default(void);
```

Return default configuration parameters for `ls_hybrid_memory_config_t`.

**Returns:** Default hybrid out-of-core memory configuration.

## Complex Arithmetic, Dense/Spectral, Sparse Direct & Krylov Solvers {#complex-arithmetic-dense-spectral-sparse-direct-krylov-solvers}

### `ls_complex_vec_zeros`

```c
LS_API ls_status_t ls_complex_vec_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t len, ls_complex_vec_t** out_vec);
```

Allocate a zero-initialized complex GPU vector of length `len` (`c32` for `LS_DTYPE_F32`,
`c64` for `LS_DTYPE_F64`).

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Component precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `len` — Number of complex elements.
- `out_vec` — Receives newly allocated `ls_complex_vec_t` handle; free with `ls_complex_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_vec_create_f32`

```c
LS_API ls_status_t ls_complex_vec_create_f32(const ls_context_t* ctx, const float* re, const float* im, size_t len, ls_complex_vec_t** out_vec);
```

Upload a single-precision complex (`c32`) GPU vector from separate real and imaginary host arrays.

**Parameters**

- `ctx` — GPU execution context.
- `re` — Host array of `len` `float` real parts.
- `im` — Host array of `len` `float` imaginary parts.
- `len` — Number of complex elements.
- `out_vec` — Receives newly allocated `ls_complex_vec_t` handle; free with `ls_complex_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_vec_create_f64`

```c
LS_API ls_status_t ls_complex_vec_create_f64(const ls_context_t* ctx, const double* re, const double* im, size_t len, ls_complex_vec_t** out_vec);
```

Upload a double-precision complex (`c64`) GPU vector from separate real and imaginary host arrays.

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `re` — Host array of `len` `double` real parts.
- `im` — Host array of `len` `double` imaginary parts.
- `len` — Number of complex elements.
- `out_vec` — Receives newly allocated `ls_complex_vec_t` handle; free with `ls_complex_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_vec_download_f32`

```c
LS_API ls_status_t ls_complex_vec_download_f32(const ls_context_t* ctx, const ls_complex_vec_t* v, float* out_re, float* out_im, size_t len);
```

Download a `c32` complex GPU vector into separate caller-allocated host `float` arrays.

**Parameters**

- `ctx` — GPU execution context.
- `v` — Source `LS_DTYPE_F32` complex vector.
- `out_re` — Host buffer of length `len` receiving real parts.
- `out_im` — Host buffer of length `len` receiving imaginary parts.
- `len` — Number of complex elements.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_vec_download_f64`

```c
LS_API ls_status_t ls_complex_vec_download_f64(const ls_context_t* ctx, const ls_complex_vec_t* v, double* out_re, double* out_im, size_t len);
```

Download a `c64` complex GPU vector into separate caller-allocated host `double` arrays.

**Parameters**

- `ctx` — GPU execution context.
- `v` — Source `LS_DTYPE_F64` complex vector.
- `out_re` — Host buffer of length `len` receiving real parts.
- `out_im` — Host buffer of length `len` receiving imaginary parts.
- `len` — Number of complex elements.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_vec_destroy`

```c
LS_API void        ls_complex_vec_destroy(ls_complex_vec_t* v);
```

Destroy a `ls_complex_vec_t` handle and free its GPU memory. Passing `NULL` is a safe no-op.

**Parameters**

- `v` — Complex vector handle (may be `NULL`).

### `ls_complex_dense_zeros`

```c
LS_API ls_status_t ls_complex_dense_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t nrows, size_t ncols, ls_complex_dense_t** out_mat);
```

Allocate a zero-initialized `nrows × ncols` column-major complex dense matrix on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Component precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `out_mat` — Receives newly allocated `ls_complex_dense_t` handle; free with `ls_complex_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_dense_create_f32`

```c
LS_API ls_status_t ls_complex_dense_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* re_col_major, const float* im_col_major, ls_complex_dense_t** out_mat);
```

Upload an `nrows × ncols` `c32` complex dense matrix from separate column-major real and imaginary host arrays.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `re_col_major` — Column-major host `float` array of length `nrows * ncols` for real parts.
- `im_col_major` — Column-major host `float` array of length `nrows * ncols` for imaginary parts.
- `out_mat` — Receives newly allocated `ls_complex_dense_t` handle; free with `ls_complex_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_dense_create_f64`

```c
LS_API ls_status_t ls_complex_dense_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* re_col_major, const double* im_col_major, ls_complex_dense_t** out_mat);
```

Upload an `nrows × ncols` `c64` complex dense matrix from separate column-major real and imaginary host arrays.

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `re_col_major` — Column-major host `double` array of length `nrows * ncols` for real parts.
- `im_col_major` — Column-major host `double` array of length `nrows * ncols` for imaginary parts.
- `out_mat` — Receives newly allocated `ls_complex_dense_t` handle; free with `ls_complex_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_dense_download_f32`

```c
LS_API ls_status_t ls_complex_dense_download_f32(const ls_context_t* ctx, const ls_complex_dense_t* m, float* out_re, float* out_im, size_t len);
```

Download a `c32` complex dense GPU matrix into separate column-major host `float` arrays.

**Parameters**

- `ctx` — GPU execution context.
- `m` — Source `LS_DTYPE_F32` complex dense matrix.
- `out_re` — Column-major host buffer of length `len` (`nrows * ncols`) for real parts.
- `out_im` — Column-major host buffer of length `len` for imaginary parts.
- `len` — Total number of complex elements (`nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_dense_download_f64`

```c
LS_API ls_status_t ls_complex_dense_download_f64(const ls_context_t* ctx, const ls_complex_dense_t* m, double* out_re, double* out_im, size_t len);
```

Download a `c64` complex dense GPU matrix into separate column-major host `double` arrays.

**Parameters**

- `ctx` — GPU execution context.
- `m` — Source `LS_DTYPE_F64` complex dense matrix.
- `out_re` — Column-major host buffer of length `len` (`nrows * ncols`) for real parts.
- `out_im` — Column-major host buffer of length `len` for imaginary parts.
- `len` — Total number of complex elements (`nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_dense_destroy`

```c
LS_API void        ls_complex_dense_destroy(ls_complex_dense_t* m);
```

Destroy a `ls_complex_dense_t` handle and free its GPU memory. Passing `NULL` is a safe no-op.

**Parameters**

- `m` — Complex dense matrix handle (may be `NULL`).

### `ls_complex_csr_create_f32`

```c
LS_API ls_status_t ls_complex_csr_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const int32_t* row_ptr, const int32_t* col_ind, const float* re, const float* im, ls_complex_csr_t** out_csr);
```

Upload a `c32` complex 0-based CSR sparse matrix from host index arrays and split real/imaginary values.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `row_ptr` — Host row offsets of length `nrows + 1` (`nnz = row_ptr[nrows]`).
- `col_ind` — Host 0-based column indices of length `nnz`.
- `re` — Host `float` real parts of length `nnz`.
- `im` — Host `float` imaginary parts of length `nnz`.
- `out_csr` — Receives newly allocated `ls_complex_csr_t` handle; free with `ls_complex_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csr_create_f64`

```c
LS_API ls_status_t ls_complex_csr_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const int32_t* row_ptr, const int32_t* col_ind, const double* re, const double* im, ls_complex_csr_t** out_csr);
```

Upload a `c64` complex 0-based CSR sparse matrix from host index arrays and split real/imaginary values.

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `row_ptr` — Host row offsets of length `nrows + 1` (`nnz = row_ptr[nrows]`).
- `col_ind` — Host 0-based column indices of length `nnz`.
- `re` — Host `double` real parts of length `nnz`.
- `im` — Host `double` imaginary parts of length `nnz`.
- `out_csr` — Receives newly allocated `ls_complex_csr_t` handle; free with `ls_complex_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csr_update_values_f32`

```c
LS_API ls_status_t ls_complex_csr_update_values_f32(const ls_context_t* ctx, ls_complex_csr_t* a, const float* re, const float* im, size_t nnz);
```

Update numeric `c32` values of a GPU complex CSR matrix in-place without changing its sparsity pattern.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Target `LS_DTYPE_F32` complex CSR matrix (mutated in-place).
- `re` — Host `float` real parts of length `nnz`.
- `im` — Host `float` imaginary parts of length `nnz`.
- `nnz` — Must match the matrix's stored non-zero count.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csr_update_values_f64`

```c
LS_API ls_status_t ls_complex_csr_update_values_f64(const ls_context_t* ctx, ls_complex_csr_t* a, const double* re, const double* im, size_t nnz);
```

Update numeric `c64` values of a GPU complex CSR matrix in-place without changing its sparsity pattern.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Target `LS_DTYPE_F64` complex CSR matrix (mutated in-place).
- `re` — Host `double` real parts of length `nnz`.
- `im` — Host `double` imaginary parts of length `nnz`.
- `nnz` — Must match the matrix's stored non-zero count.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csr_destroy`

```c
LS_API void        ls_complex_csr_destroy(ls_complex_csr_t* a);
```

Destroy a `ls_complex_csr_t` handle and free its GPU memory. Passing `NULL` is a safe no-op.

**Parameters**

- `a` — Complex CSR matrix handle (may be `NULL`).

### `ls_zdotc`

```c
LS_API ls_status_t ls_zdotc(const ls_context_t* ctx, const ls_complex_vec_t* x, const ls_complex_vec_t* y, ls_complex64_t* out_val);
```

Compute the Hermitian (conjugated) complex inner product `xᴴ y = Σ_i x̄_i y_i` (BLAS `ZDOTC`/`CDOTC`).

**Parameters**

- `ctx` — GPU execution context.
- `x` — First complex vector (conjugated).
- `y` — Second complex vector (same length and dtype as `x`).
- `out_val` — Receives the complex scalar result in `ls_complex64_t`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zdotu`

```c
LS_API ls_status_t ls_zdotu(const ls_context_t* ctx, const ls_complex_vec_t* x, const ls_complex_vec_t* y, ls_complex64_t* out_val);
```

Compute the unconjugated (bilinear) complex dot product `xᵀ y = Σ_i x_i y_i` (BLAS `ZDOTU`/`CDOTU`).

**Parameters**

- `ctx` — GPU execution context.
- `x` — First complex vector.
- `y` — Second complex vector (same length and dtype as `x`).
- `out_val` — Receives the complex scalar result in `ls_complex64_t`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_znrm2`

```c
LS_API ls_status_t ls_znrm2(const ls_context_t* ctx, const ls_complex_vec_t* x, double* out_val);
```

Compute the complex Euclidean 2-norm `‖x‖₂ = √(Σ_i |x_i|²)` (BLAS `DZNRM2`/`SCNRM2`).

**Parameters**

- `ctx` — GPU execution context.
- `x` — Input complex vector.
- `out_val` — Receives the non-negative real 2-norm promoted to `double`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zaxpy`

```c
LS_API ls_status_t ls_zaxpy(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_vec_t* x, ls_complex_vec_t* y);
```

Complex vector addition in-place: `y ← α x + y` (BLAS `ZAXPY`/`CAXPY`).

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Complex scalar multiplier `α`.
- `x` — Source complex vector.
- `y` — Destination complex vector updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zscal`

```c
LS_API ls_status_t ls_zscal(const ls_context_t* ctx, ls_complex64_t alpha, ls_complex_vec_t* x);
```

Scale a complex GPU vector in-place: `x ← α x` (BLAS `ZSCAL`/`CSCAL`).

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Complex scalar multiplier `α`.
- `x` — Complex vector scaled in-place.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgemv`

```c
LS_API ls_status_t ls_zgemv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
```

Complex dense matrix-vector product: `y ← α op(A) x + β y` (BLAS `ZGEMV`/`CGEMV`),
where `op(A) ∈ {A, Aᵀ, Aᴴ}`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Complex transpose/adjoint operation (`ls_complex_op_t`).
- `alpha` — Complex scalar `α`.
- `a` — Complex dense matrix `A`.
- `x` — Input complex vector.
- `beta` — Complex scalar `β`.
- `y` — Output complex vector updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgemm`

```c
LS_API ls_status_t ls_zgemm(const ls_context_t* ctx, ls_complex_op_t op_a, ls_complex_op_t op_b, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);
```

Complex dense matrix-matrix product: `C ← α op(A) op(B) + β C` (BLAS `ZGEMM`/`CGEMM`).

**Parameters**

- `ctx` — GPU execution context.
- `op_a` — Operation applied to `a` (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`).
- `op_b` — Operation applied to `b`.
- `alpha` — Complex scalar `α`.
- `a` — Left complex dense matrix.
- `b` — Right complex dense matrix.
- `beta` — Complex scalar `β`.
- `c` — Destination complex dense matrix updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr_spmv`

```c
LS_API ls_status_t ls_zcsr_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
```

Complex sparse CSR matrix-vector product: `y ← α op(A) x + β y` (`ZCSR SpMV`).

**Parameters**

- `ctx` — GPU execution context.
- `op` — Operation applied to `a` (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`).
- `alpha` — Complex scalar `α`.
- `a` — Complex CSR matrix.
- `x` — Input complex vector.
- `beta` — Complex scalar `β`.
- `y` — Output complex vector updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr_spmm`

```c
LS_API ls_status_t ls_zcsr_spmm(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_csr_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);
```

Complex sparse-dense matrix multiplication: `C ← α A B + β C` (`ZCSR SpMM`).

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Complex scalar `α`.
- `a` — Complex `m × k` CSR matrix.
- `b` — Complex `k × n` dense matrix.
- `beta` — Complex scalar `β`.
- `c` — Destination complex `m × n` dense matrix updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zpotrf`

```c
LS_API ls_status_t ls_zpotrf(const ls_context_t* ctx, ls_uplo_t uplo, ls_complex_dense_t* a);
```

Complex Hermitian positive definite Cholesky factorization in-place (LAPACK `ZPOTRF`/`CPOTRF`):
computes `A = L Lᴴ` (`LS_LOWER`) or `A = Uᴴ U` (`LS_UPPER`).

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle referenced and overwritten (`LS_LOWER` or `LS_UPPER`).
- `a` — Square `n × n` Hermitian positive definite dense matrix overwritten in-place.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zpotrs`

```c
LS_API ls_status_t ls_zpotrs(const ls_context_t* ctx, ls_uplo_t uplo, const ls_complex_dense_t* factor, ls_complex_dense_t* b);
```

Complex HPD multi-RHS solve `A X = B` in-place using a Cholesky factor from `ls_zpotrf()`
(LAPACK `ZPOTRS`/`CPOTRS`).

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle storing the Cholesky factor (`LS_LOWER` or `LS_UPPER`).
- `factor` — Factorized `n × n` complex dense matrix from `ls_zpotrf()`.
- `b` — Complex `n × nrhs` right-hand side matrix on entry, overwritten with `X` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zpotrs_vec`

```c
LS_API ls_status_t ls_zpotrs_vec(const ls_context_t* ctx, ls_uplo_t uplo, const ls_complex_dense_t* factor, ls_complex_vec_t* x);
```

Complex HPD single-RHS vector solve `A x = b` in-place using a Cholesky factor from `ls_zpotrf()`.

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle storing the Cholesky factor (`LS_LOWER` or `LS_UPPER`).
- `factor` — Factorized `n × n` complex dense matrix from `ls_zpotrf()`.
- `x` — Complex right-hand side vector on entry, overwritten with solution on exit.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zlu_solve`

```c
LS_API ls_status_t ls_zlu_solve(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_complex_vec_t* b, ls_complex_vec_t** out_x);
```

Solve a general complex square dense linear system `A x = b` via LU with partial pivoting
without modifying `a` or `b`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square `n × n` complex dense matrix (unmodified).
- `b` — Complex right-hand side vector of length `n`.
- `out_x` — Receives newly allocated solution `ls_complex_vec_t`; free with `ls_complex_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zqr_solve`

```c
LS_API ls_status_t ls_zqr_solve(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_complex_vec_t* b, ls_complex_vec_t** out_x);
```

Solve a full-column-rank complex dense linear least-squares problem `min_x ‖A x − b‖₂`
(`m ≥ n`) via complex Householder QR without modifying `a` or `b`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Complex `m × n` (`m ≥ n`) dense matrix (unmodified).
- `b` — Complex right-hand side vector of length `m`.
- `out_x` — Receives newly allocated solution `ls_complex_vec_t` of length `n`; free with `ls_complex_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zheevd`

```c
LS_API ls_status_t ls_zheevd(const ls_context_t* ctx, ls_uplo_t uplo, ls_eig_job_t job, const ls_complex_dense_t* a, ls_vec_t** out_w, ls_complex_dense_t** out_q);
```

Hermitian dense eigensolver `A Q = Q diag(w)` (LAPACK `ZHEEVD`/`CHEEVD`; Golub & Van Loan 2013),
returning `n` ascending real eigenvalues and optionally unitary eigenvectors `Q`.

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle of Hermitian `a` referenced (`LS_LOWER` or `LS_UPPER`).
- `job` — `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
- `a` — Square `n × n` Hermitian dense matrix (unmodified).
- `out_w` — Receives newly allocated real `ls_vec_t` of `n` ascending eigenvalues; free with `ls_vec_destroy()`.
- `out_q` — Receives newly allocated `n × n` unitary eigenvectors (may be `NULL` if `job == LS_EIG_VALUES_ONLY`); free with `ls_complex_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zhegvd`

```c
LS_API ls_status_t ls_zhegvd(const ls_context_t* ctx, ls_gen_eig_type_t itype, ls_uplo_t uplo, ls_eig_job_t job, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_vec_t** out_w, ls_complex_dense_t** out_q);
```

Generalized Hermitian-definite dense eigensolver (LAPACK `ZHEGVD`/`CHEGVD`) for `A x = λ B x`,
`A B x = λ x`, or `B A x = λ x` where `A` is Hermitian and `B` is Hermitian positive definite.

**Parameters**

- `ctx` — GPU execution context.
- `itype` — Generalized eigenproblem type (`ls_gen_eig_type_t`).
- `uplo` — Triangle of `a` and `b` referenced (`LS_LOWER` or `LS_UPPER`).
- `job` — `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
- `a` — Square `n × n` Hermitian dense matrix.
- `b` — Square `n × n` Hermitian positive definite dense matrix.
- `out_w` — Receives newly allocated real `ls_vec_t` of `n` ascending eigenvalues; free with `ls_vec_destroy()`.
- `out_q` — Receives newly allocated `n × n` generalized eigenvectors (may be `NULL` if `job == LS_EIG_VALUES_ONLY`); free with `ls_complex_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgesvd`

```c
LS_API ls_status_t ls_zgesvd(const ls_context_t* ctx, ls_svd_job_t job, const ls_complex_dense_t* a, ls_complex_dense_t** out_u, ls_vec_t** out_s, ls_complex_dense_t** out_vh);
```

Complex thin Singular Value Decomposition `A = U diag(s) Vᴴ` (LAPACK `ZGESVD`/`CGESVD`)
for a general `m × n` complex dense matrix (`k = min(m, n)`).

**Parameters**

- `ctx` — GPU execution context.
- `job` — `LS_SVD_VALUES_ONLY` or `LS_SVD_THIN_VECTORS`.
- `a` — Complex `m × n` dense matrix (unmodified).
- `out_u` — Receives newly allocated `m × k` unitary left singular vectors (may be `NULL` if `job == LS_SVD_VALUES_ONLY`); free with `ls_complex_dense_destroy()`.
- `out_s` — Receives newly allocated real `ls_vec_t` of `k` descending singular values; free with `ls_vec_destroy()`.
- `out_vh` — Receives newly allocated `k × n` conjugate-transposed right singular vectors `Vᴴ` (may be `NULL` if `job == LS_SVD_VALUES_ONLY`); free with `ls_complex_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_cholesky_analyze_csr`

```c
LS_API ls_status_t ls_complex_sparse_cholesky_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_sparse_cholesky_t** out_solver);
```

Perform symbolic analysis for GPU supernodal complex sparse Hermitian positive definite
Cholesky factorization (`P A Pᵀ = L Lᴴ`) from a complex CSR matrix.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square Hermitian positive definite complex CSR matrix.
- `ordering` — Fill-reducing permutation strategy (`ls_ordering_t`).
- `out_solver` — Receives newly allocated `ls_complex_sparse_cholesky_t` handle; free with `ls_complex_sparse_cholesky_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_cholesky_factorize`

```c
LS_API ls_status_t ls_complex_sparse_cholesky_factorize(const ls_context_t* ctx, ls_complex_sparse_cholesky_t* solver, const ls_complex_csr_t* a);
```

Compute numeric complex sparse HPD Cholesky factorization `P A Pᵀ = L Lᴴ` on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed `ls_complex_sparse_cholesky_t` handle.
- `a` — HPD complex CSR matrix matching the analyzed pattern and dtype.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_cholesky_solve`

```c
LS_API ls_status_t ls_complex_sparse_cholesky_solve(const ls_context_t* ctx, ls_complex_sparse_cholesky_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);
```

Solve complex HPD sparse system `A x = b` using a factorized `ls_complex_sparse_cholesky_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_complex_sparse_cholesky_t` handle.
- `b` — Complex right-hand side vector of length `n`.
- `x` — Pre-allocated complex solution vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_cholesky_destroy`

```c
LS_API void        ls_complex_sparse_cholesky_destroy(ls_complex_sparse_cholesky_t* s);
```

Destroy a `ls_complex_sparse_cholesky_t` handle. Passing `NULL` is a safe no-op.

**Parameters**

- `s` — Complex sparse Cholesky handle (may be `NULL`).

### `ls_complex_sparse_ldlt_analyze_csr`

```c
LS_API ls_status_t ls_complex_sparse_ldlt_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_symmetry_t symmetry, const ls_ldlt_config_t* config, ls_complex_sparse_ldlt_t** out_solver);
```

Perform symbolic analysis for GPU complex sparse `L D Lᴴ` (Hermitian, `LS_COMPLEX_HERMITIAN`)
or `L D Lᵀ` (complex-symmetric, `LS_COMPLEX_SYMMETRIC`) factorization with Bunch-Kaufman pivoting.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex CSR matrix.
- `ordering` — Fill-reducing permutation strategy (`ls_ordering_t`).
- `symmetry` — `LS_COMPLEX_HERMITIAN` (`A = Aᴴ`) or `LS_COMPLEX_SYMMETRIC` (`A = Aᵀ`).
- `config` — Optional pivoting/regularization config (`NULL` uses `ls_ldlt_config_default()`).
- `out_solver` — Receives newly allocated `ls_complex_sparse_ldlt_t` handle; free with `ls_complex_sparse_ldlt_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_ldlt_factorize`

```c
LS_API ls_status_t ls_complex_sparse_ldlt_factorize(const ls_context_t* ctx, ls_complex_sparse_ldlt_t* solver, const ls_complex_csr_t* a, ls_inertia_t* out_inertia);
```

Compute numeric complex sparse `L D Lᴴ` or `L D Lᵀ` factorization on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed `ls_complex_sparse_ldlt_t` handle.
- `a` — Complex CSR matrix matching the analyzed pattern and dtype.
- `out_inertia` — Optional pointer receiving real inertia counts (meaningful for Hermitian mode; may be `NULL`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_ldlt_solve`

```c
LS_API ls_status_t ls_complex_sparse_ldlt_solve(const ls_context_t* ctx, ls_complex_sparse_ldlt_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);
```

Solve complex Hermitian or complex-symmetric sparse system `A x = b` using a factorized
`ls_complex_sparse_ldlt_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_complex_sparse_ldlt_t` handle.
- `b` — Complex right-hand side vector of length `n`.
- `x` — Pre-allocated complex solution vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_ldlt_destroy`

```c
LS_API void        ls_complex_sparse_ldlt_destroy(ls_complex_sparse_ldlt_t* s);
```

Destroy a `ls_complex_sparse_ldlt_t` handle. Passing `NULL` is a safe no-op.

**Parameters**

- `s` — Complex sparse `L D Lᴴ`/`L D Lᵀ` handle (may be `NULL`).

### `ls_complex_sparse_lu_analyze_csr`

```c
LS_API ls_status_t ls_complex_sparse_lu_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_sparse_lu_config_t* config, ls_complex_sparse_lu_t** out_solver);
```

Perform symbolic analysis for general non-Hermitian complex sparse LU factorization
(`P A Q = L U`) from a complex CSR matrix.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex CSR matrix.
- `config` — Optional sparse LU config (`NULL` uses `ls_sparse_lu_config_default()`).
- `out_solver` — Receives newly allocated `ls_complex_sparse_lu_t` handle; free with `ls_complex_sparse_lu_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_lu_factorize`

```c
LS_API ls_status_t ls_complex_sparse_lu_factorize(const ls_context_t* ctx, ls_complex_sparse_lu_t* solver, const ls_complex_csr_t* a);
```

Compute numeric complex sparse LU factorization `P A Q = L U` on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed `ls_complex_sparse_lu_t` handle.
- `a` — Complex CSR matrix matching the analyzed pattern and dtype.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_lu_solve`

```c
LS_API ls_status_t ls_complex_sparse_lu_solve(const ls_context_t* ctx, ls_complex_sparse_lu_t* solver, ls_complex_op_t op, const ls_complex_vec_t* b, ls_complex_vec_t* x);
```

Solve `op(A) x = b` (`A`, `Aᵀ`, or `Aᴴ`) using a factorized `ls_complex_sparse_lu_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_complex_sparse_lu_t` handle.
- `op` — Operation selector (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`).
- `b` — Complex right-hand side vector of length `n`.
- `x` — Pre-allocated complex solution vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_lu_destroy`

```c
LS_API void        ls_complex_sparse_lu_destroy(ls_complex_sparse_lu_t* s);
```

Destroy a `ls_complex_sparse_lu_t` handle. Passing `NULL` is a safe no-op.

**Parameters**

- `s` — Complex sparse LU handle (may be `NULL`).

### `ls_complex_sparse_qr_analyze_csr`

```c
LS_API ls_status_t ls_complex_sparse_qr_analyze_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_ordering_t ordering, ls_complex_sparse_qr_t** out_solver);
```

Perform symbolic analysis for complex multifrontal sparse Householder QR factorization
(`A P = Q R`, `nrows ≥ ncols`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Rectangular (`nrows ≥ ncols`) complex CSR matrix.
- `ordering` — Fill-reducing column permutation (typically `LS_ORDERING_COLAMD`).
- `out_solver` — Receives newly allocated `ls_complex_sparse_qr_t` handle; free with `ls_complex_sparse_qr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_qr_factorize`

```c
LS_API ls_status_t ls_complex_sparse_qr_factorize(const ls_context_t* ctx, ls_complex_sparse_qr_t* solver, const ls_complex_csr_t* a);
```

Compute numeric complex multifrontal sparse Householder QR factorization `A P = Q R`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed `ls_complex_sparse_qr_t` handle.
- `a` — Complex CSR matrix matching the analyzed pattern and dtype.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_qr_solve`

```c
LS_API ls_status_t ls_complex_sparse_qr_solve(const ls_context_t* ctx, ls_complex_sparse_qr_t* solver, const ls_complex_vec_t* b, ls_complex_vec_t* x);
```

Solve complex sparse linear least-squares `min_x ‖A x − b‖₂` via `x = P R⁻¹ Qᴴ b` using a
factorized `ls_complex_sparse_qr_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_complex_sparse_qr_t` handle.
- `b` — Complex right-hand side vector of length `nrows`.
- `x` — Pre-allocated complex solution vector of length `ncols`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_sparse_qr_destroy`

```c
LS_API void        ls_complex_sparse_qr_destroy(ls_complex_sparse_qr_t* s);
```

Destroy a `ls_complex_sparse_qr_t` handle. Passing `NULL` is a safe no-op.

**Parameters**

- `s` — Complex sparse QR handle (may be `NULL`).

### `ls_complex_precond_identity`

```c
LS_API ls_status_t ls_complex_precond_identity(const ls_context_t* ctx, ls_dtype_t dtype, ls_complex_precond_t** out_p);
```

Create a complex identity (no-op) preconditioner `z ← r`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Component precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `out_p` — Receives newly allocated `ls_complex_precond_t` handle; free with `ls_complex_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_precond_jacobi_csr`

```c
LS_API ls_status_t ls_complex_precond_jacobi_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);
```

Create a complex Jacobi (diagonal inverse) preconditioner `z_i ← r_i / A(i, i)` from a square complex CSR matrix.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex CSR matrix.
- `out_p` — Receives newly allocated `ls_complex_precond_t` handle; free with `ls_complex_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_precond_ic0`

```c
LS_API ls_status_t ls_complex_precond_ic0(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);
```

Create a complex zero-fill Incomplete Cholesky `IC(0)` preconditioner (`A ≈ L Lᴴ`) for
Hermitian positive definite complex CSR matrices.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square HPD complex CSR matrix.
- `out_p` — Receives newly allocated `ls_complex_precond_t` handle; free with `ls_complex_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_precond_ilu0`

```c
LS_API ls_status_t ls_complex_precond_ilu0(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_precond_t** out_p);
```

Create a complex zero-fill Incomplete LU `ILU(0)` preconditioner (`A ≈ L U`) for general or
complex-symmetric complex CSR matrices.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex CSR matrix.
- `out_p` — Receives newly allocated `ls_complex_precond_t` handle; free with `ls_complex_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_precond_destroy`

```c
LS_API void        ls_complex_precond_destroy(ls_complex_precond_t* p);
```

Destroy a `ls_complex_precond_t` handle. Passing `NULL` is a safe no-op.

**Parameters**

- `p` — Complex preconditioner handle (may be `NULL`).

### `ls_zpcg_solve`

```c
LS_API ls_status_t ls_zpcg_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
```

Complex Preconditioned Conjugate Gradient (`ZPCG`) for Hermitian positive definite (HPD)
complex sparse linear systems `A x = b` (`A = Aᴴ ≻ 0`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square HPD complex CSR matrix.
- `precond` — Optional HPD complex preconditioner (`NULL` uses identity).
- `b` — Complex right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zbicgstab_solve`

```c
LS_API ls_status_t ls_zbicgstab_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
```

Complex right-preconditioned `BiCGSTAB` (van der Vorst 1992) for general non-Hermitian
complex sparse linear systems `A x = b`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex CSR matrix.
- `precond` — Optional complex preconditioner (`NULL` uses identity).
- `b` — Complex right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zminres_solve`

```c
LS_API ls_status_t ls_zminres_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
```

Complex Preconditioned `MINRES` (Paige & Saunders 1975) for Hermitian indefinite sparse
systems `A x = b` (`A = Aᴴ`). Requires an HPD preconditioner.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square Hermitian indefinite complex CSR matrix.
- `precond` — Optional HPD complex preconditioner (`NULL` uses identity).
- `b` — Complex right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcocg_solve`

```c
LS_API ls_status_t ls_zcocg_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
```

Conjugate Orthogonal Conjugate Gradient (`COCG`; van der Vorst & Melissen 1990) for
complex-symmetric non-Hermitian sparse systems `A x = b` (`A = Aᵀ ≠ Aᴴ`, e.g., damped
Helmholtz, eddy-current, and frequency-domain Maxwell equations) using unconjugated inner products.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex-symmetric CSR matrix (`A = Aᵀ`).
- `precond` — Optional complex-symmetric preconditioner (`NULL` uses identity).
- `b` — Complex right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgmres_solve`

```c
LS_API ls_status_t ls_zgmres_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_precond_t* precond, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_gmres_config_t* config, ls_solve_report_t* out_report);
```

Complex restarted right-preconditioned `GMRES(m)` (Saad & Schultz 1986) for general
non-Hermitian complex sparse systems `A x = b`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex CSR matrix.
- `precond` — Optional right complex preconditioner (`NULL` uses identity).
- `b` — Complex right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional GMRES config (`NULL` uses `ls_gmres_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsym_solve`

```c
LS_API ls_status_t ls_zcsym_solve(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_vec_t* b, ls_complex_vec_t* x, const ls_iterative_config_t* config, ls_solve_report_t* out_report);
```

Complex Symmetric Minimal Residual (`CSYM`; Bunse-Gerstner & Stöver 1999) for complex-symmetric
non-Hermitian sparse systems `A x = b` (`A = Aᵀ`), avoiding breakdown modes of `COCG` by
minimizing the 2-norm residual via Takagi/tridiagonalization recurrences.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex-symmetric CSR matrix (`A = Aᵀ`).
- `b` — Complex right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

## Matrix Functions, 64-Bit Index CSR Pipeline & Zero-Copy GPU Interop {#matrix-functions-64-bit-index-csr-pipeline-zero-copy-gpu-interop}

### `ls_expm`

```c
LS_API ls_status_t ls_expm(const ls_context_t* ctx, const ls_dense_t* a, ls_dense_t** out_exp);
```

Compute the real dense matrix exponential `exp(A)` using the scaling-and-squaring
Padé approximant algorithm (Higham 2005 / Al-Mohy & Higham 2009, degree up to `[13/13]`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square dense matrix `A` of size `n × n`.
- `out_exp` — Receives a newly allocated `n × n` dense matrix containing `exp(A)`. Caller must free via `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_DIMENSION_MISMATCH` if `a` is not square, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zexpm`

```c
LS_API ls_status_t ls_zexpm(const ls_context_t* ctx, const ls_complex_dense_t* a, ls_complex_dense_t** out_exp);
```

Compute the complex dense matrix exponential `exp(A)` via scaling-and-squaring Padé
approximation (Al-Mohy & Higham 2009).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex dense matrix `A` of size `n × n`.
- `out_exp` — Receives a newly allocated `n × n` complex dense matrix containing `exp(A)`. Caller must free via `ls_complex_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sqrtm`

```c
LS_API ls_status_t ls_sqrtm(const ls_context_t* ctx, const ls_dense_t* a, const ls_sqrtm_config_t* config, ls_dense_t** out_sqrt, ls_dense_t** out_inv_sqrt, size_t* out_iters, double* out_rel_resid, int* out_converged);
```

Compute the principal real matrix square root `A^(1/2)` (and optionally its inverse
`A^(-1/2)`) via scaled Denman-Beavers / Newton iteration (Higham 1997 / 2008).

Requires `A` to have no eigenvalues on the closed negative real axis `(-∞, 0]`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square real dense matrix `A` of size `n × n`.
- `config` — Optional iteration config (`NULL` uses `ls_sqrtm_config_default()`).
- `out_sqrt` — Receives newly allocated dense matrix `A^(1/2)` (caller frees via `ls_dense_destroy()`).
- `out_inv_sqrt` — Optional output receiving `A^(-1/2)` (`NULL` skips returning the inverse square root; if non-NULL, caller frees via `ls_dense_destroy()`).
- `out_iters` — Optional output receiving iteration count (`NULL` ignored).
- `out_rel_resid` — Optional output receiving relative residual `‖X² - A‖_F / ‖A‖_F` (`NULL` ignored).
- `out_converged` — Optional output receiving `1` if converged, `0` otherwise (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zsqrtm`

```c
LS_API ls_status_t ls_zsqrtm(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_sqrtm_config_t* config, ls_complex_dense_t** out_sqrt, ls_complex_dense_t** out_inv_sqrt, size_t* out_iters, double* out_rel_resid, int* out_converged);
```

Compute the principal complex matrix square root `A^(1/2)` (and optionally `A^(-1/2)`)
via scaled Denman-Beavers / Newton iteration (Higham 1997 / 2008).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex dense matrix `A` of size `n × n`.
- `config` — Optional iteration config (`NULL` uses `ls_sqrtm_config_default()`).
- `out_sqrt` — Receives newly allocated complex dense matrix `A^(1/2)` (caller frees via `ls_complex_dense_destroy()`).
- `out_inv_sqrt` — Optional output receiving `A^(-1/2)` (`NULL` skips; caller frees via `ls_complex_dense_destroy()`).
- `out_iters` — Optional output receiving iteration count (`NULL` ignored).
- `out_rel_resid` — Optional output receiving relative residual `‖X² - A‖_F / ‖A‖_F` (`NULL` ignored).
- `out_converged` — Optional output receiving `1` if converged, `0` otherwise (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_polar`

```c
LS_API ls_status_t ls_polar(const ls_context_t* ctx, const ls_dense_t* a, const ls_polar_config_t* config, ls_dense_t** out_u, ls_dense_t** out_h, size_t* out_iters, double* out_orth_err, double* out_recon_err, int* out_converged);
```

Compute the polar decomposition `A = U H` of an `m × n` (`m ≥ n`) real dense matrix,
where `U` (`m × n`) has orthonormal columns (`Uᵀ U = I_n`) and `H` (`n × n`) is symmetric
positive semidefinite, using QDWH (Nakatsukasa, Bai & Gygi 2010) or scaled Newton iteration.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Input dense matrix `A` of size `m × n` (`m ≥ n`).
- `config` — Optional polar decomposition config (`NULL` uses `ls_polar_config_default()`).
- `out_u` — Receives newly allocated orthonormal factor `U` (`m × n`; caller frees via `ls_dense_destroy()`).
- `out_h` — Optional output receiving symmetric PSD factor `H` (`n × n`; `NULL` skips; caller frees via `ls_dense_destroy()`).
- `out_iters` — Optional output receiving iteration count (`NULL` ignored).
- `out_orth_err` — Optional output receiving orthogonality error `‖Uᵀ U - I‖_F` (`NULL` ignored).
- `out_recon_err` — Optional output receiving reconstruction error `‖A - U H‖_F / ‖A‖_F` (`NULL` ignored).
- `out_converged` — Optional output receiving `1` if converged, `0` otherwise (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_expmv_csr`

```c
LS_API ls_status_t ls_expmv_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, const ls_vec_t* v, const ls_expmv_config_t* config, ls_vec_t** out_w, ls_expmv_report_t* out_report);
```

Compute the sparse matrix exponential action `w = exp(t A) v` for a general real sparse
CSR matrix `A` using Expokit-style adaptive time-stepping with Arnoldi Krylov projection
(Sidje 1998; Saad 1992).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square real CSR matrix `A` of size `n × n`.
- `t` — Scalar time/step parameter `t`.
- `v` — Input vector `v` of length `n`.
- `config` — Optional `expmv` config (`NULL` uses `ls_expmv_config_default()`).
- `out_w` — Receives newly allocated vector `w = exp(t A) v` (caller frees via `ls_vec_destroy()`).
- `out_report` — Optional diagnostic report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_expmv_symmetric_csr`

```c
LS_API ls_status_t ls_expmv_symmetric_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, const ls_vec_t* v, const ls_expmv_config_t* config, ls_vec_t** out_w, ls_expmv_report_t* out_report);
```

Compute the sparse matrix exponential action `w = exp(t A) v` for a real symmetric CSR
matrix `A = Aᵀ` using symmetric Lanczos projection with adaptive Expokit time-stepping
(Sidje 1998).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric real CSR matrix `A`.
- `t` — Scalar time/step parameter `t`.
- `v` — Input vector `v` of length `n`.
- `config` — Optional `expmv` config (`NULL` uses `ls_expmv_config_default()`).
- `out_w` — Receives newly allocated vector `w = exp(t A) v` (caller frees via `ls_vec_destroy()`).
- `out_report` — Optional diagnostic report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zexpmv_csr`

```c
LS_API ls_status_t ls_zexpmv_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex64_t t, const ls_complex_vec_t* v, const ls_expmv_config_t* config, ls_complex_vec_t** out_w, ls_expmv_report_t* out_report);
```

Compute the complex sparse matrix exponential action `w = exp(t A) v` for a complex CSR
matrix `A` and complex time parameter `t` (e.g., `t = -i Δt` for Schrödinger time evolution)
via complex Arnoldi Krylov projection with adaptive time-stepping (Sidje 1998).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex CSR matrix `A`.
- `t` — Complex scalar time/step parameter `t`.
- `v` — Input complex vector `v` of length `n`.
- `config` — Optional `expmv` config (`NULL` uses `ls_expmv_config_default()`).
- `out_w` — Receives newly allocated complex vector `w = exp(t A) v` (caller frees via `ls_complex_vec_destroy()`).
- `out_report` — Optional diagnostic report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_create_f32`

```c
LS_API ls_status_t ls_csr64_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_idx, const float* values, ls_csr64_t** out_csr);
```

Create a single-precision (`f32`) GPU CSR matrix with 64-bit (`int64_t`) row pointers and
column indices, supporting matrices exceeding 2³¹ − 1 nonzeros or dimensions.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows `m`.
- `ncols` — Number of columns `n`.
- `nnz` — Number of stored nonzeros (`row_ptr[nrows] == nnz`).
- `row_ptr` — Host array of length `nrows + 1` containing monotonic 0-based `int64_t` offsets.
- `col_idx` — Host array of length `nnz` containing 0-based `int64_t` column indices.
- `values` — Host array of length `nnz` containing `float` nonzero values.
- `out_csr` — Receives the newly allocated 64-bit CSR matrix handle (caller frees via `ls_csr64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_create_f64`

```c
LS_API ls_status_t ls_csr64_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_idx, const double* values, ls_csr64_t** out_csr);
```

Create a double-precision (`f64`) GPU CSR matrix with 64-bit (`int64_t`) row pointers and
column indices.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows `m`.
- `ncols` — Number of columns `n`.
- `nnz` — Number of stored nonzeros (`row_ptr[nrows] == nnz`).
- `row_ptr` — Host array of length `nrows + 1` containing monotonic 0-based `int64_t` offsets.
- `col_idx` — Host array of length `nnz` containing 0-based `int64_t` column indices.
- `values` — Host array of length `nnz` containing `double` nonzero values.
- `out_csr` — Receives the newly allocated 64-bit CSR matrix handle (caller frees via `ls_csr64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_update_values_f32`

```c
LS_API ls_status_t ls_csr64_update_values_f32(const ls_context_t* ctx, ls_csr64_t* csr, const float* values, size_t nnz);
```

Update the numerical nonzero values of an existing `f32` 64-bit CSR matrix in place while
preserving its sparsity structure.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Target `f32` 64-bit CSR matrix.
- `values` — Host array of `nnz` new `float` values.
- `nnz` — Must match `ls_csr64_nnz`(csr).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_update_values_f64`

```c
LS_API ls_status_t ls_csr64_update_values_f64(const ls_context_t* ctx, ls_csr64_t* csr, const double* values, size_t nnz);
```

Update the numerical nonzero values of an existing `f64` 64-bit CSR matrix in place while
preserving its sparsity structure.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Target `f64` 64-bit CSR matrix.
- `values` — Host array of `nnz` new `double` values.
- `nnz` — Must match `ls_csr64_nnz`(csr).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_nrows`

```c
LS_API size_t      ls_csr64_nrows(const ls_csr64_t* csr);
```

Query the number of rows of a 64-bit CSR matrix.

**Parameters**

- `csr` — 64-bit CSR matrix handle (`NULL` returns `0`).

**Returns:** Number of rows.

### `ls_csr64_ncols`

```c
LS_API size_t      ls_csr64_ncols(const ls_csr64_t* csr);
```

Query the number of columns of a 64-bit CSR matrix.

**Parameters**

- `csr` — 64-bit CSR matrix handle (`NULL` returns `0`).

**Returns:** Number of columns.

### `ls_csr64_nnz`

```c
LS_API size_t      ls_csr64_nnz(const ls_csr64_t* csr);
```

Query the number of stored nonzeros of a 64-bit CSR matrix.

**Parameters**

- `csr` — 64-bit CSR matrix handle (`NULL` returns `0`).

**Returns:** Number of stored nonzeros.

### `ls_csr64_destroy`

```c
LS_API void        ls_csr64_destroy(ls_csr64_t* csr);
```

Destroy a 64-bit CSR matrix handle and release its GPU buffers.

**Parameters**

- `csr` — Handle to destroy (`NULL` is a safe no-op).

### `ls_csr64_spmv`

```c
LS_API ls_status_t ls_csr64_spmv(const ls_context_t* ctx, ls_transpose_t op, double alpha, const ls_csr64_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Sparse matrix-vector product `y ← α op(A) x + β y` for a 64-bit indexed CSR matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
- `alpha` — Scalar multiplier `α`.
- `a` — Input 64-bit CSR matrix `A`.
- `x` — Input vector `x`.
- `beta` — Scalar multiplier `β`.
- `y` — Input/output vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_spmm`

```c
LS_API ls_status_t ls_csr64_spmm(const ls_context_t* ctx, ls_transpose_t op, double alpha, const ls_csr64_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
```

Sparse matrix-dense matrix product `C ← α op(A) B + β C` for a 64-bit indexed CSR matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
- `alpha` — Scalar multiplier `α`.
- `a` — Input 64-bit CSR matrix `A`.
- `b` — Input dense matrix `B`.
- `beta` — Scalar multiplier `β`.
- `c` — Input/output dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_transpose`

```c
LS_API ls_status_t ls_csr64_transpose(const ls_context_t* ctx, const ls_csr64_t* a, ls_csr64_t** out_at);
```

Compute the explicit transpose `Aᵀ` of a 64-bit CSR matrix.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Input 64-bit CSR matrix `A` (`m × n`).
- `out_at` — Receives newly allocated 64-bit CSR matrix `Aᵀ` (`n × m`; caller frees via `ls_csr64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_geam`

```c
LS_API ls_status_t ls_csr64_geam(const ls_context_t* ctx, double alpha, const ls_csr64_t* a, double beta, const ls_csr64_t* b, ls_csr64_t** out_c);
```

Compute the sparse linear combination `C = α A + β B` of two conforming 64-bit CSR matrices.

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α`.
- `a` — First 64-bit CSR matrix `A`.
- `beta` — Scalar multiplier `β`.
- `b` — Second 64-bit CSR matrix `B` (same shape and dtype as `A`).
- `out_c` — Receives newly allocated 64-bit CSR matrix `C` (caller frees via `ls_csr64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_spgemm`

```c
LS_API ls_status_t ls_csr64_spgemm(const ls_context_t* ctx, const ls_csr64_t* a, const ls_csr64_t* b, ls_csr64_t** out_c);
```

Compute the sparse-sparse matrix product `C = A B` of two 64-bit CSR matrices.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Left 64-bit CSR matrix `A` (`m × k`).
- `b` — Right 64-bit CSR matrix `B` (`k × n`).
- `out_c` — Receives newly allocated 64-bit CSR matrix `C` (`m × n`; caller frees via `ls_csr64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tri_analysis64_create`

```c
LS_API ls_status_t ls_tri_analysis64_create(const ls_context_t* ctx, const ls_csr64_t* a, ls_uplo_t uplo, ls_tri_analysis64_t** out_analysis);
```

Perform level-scheduling analysis for sparse triangular solves (`SpTRSV`) on a 64-bit
indexed triangular CSR matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square 64-bit triangular CSR matrix.
- `uplo` — Specifies whether `A` is lower (`LS_LOWER`) or upper (`LS_UPPER`) triangular.
- `out_analysis` — Receives the reusable level-schedule handle (caller frees via `ls_tri_analysis64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tri_analysis64_destroy`

```c
LS_API void        ls_tri_analysis64_destroy(ls_tri_analysis64_t* analysis);
```

Destroy a 64-bit sparse triangular analysis handle.

**Parameters**

- `analysis` — Handle to destroy (`NULL` is a safe no-op).

### `ls_csr64_sptrsv`

```c
LS_API ls_status_t ls_csr64_sptrsv(const ls_context_t* ctx, const ls_csr64_t* a, const ls_tri_analysis64_t* analysis, ls_diag_t diag, const ls_vec_t* b, ls_vec_t* x);
```

Solve the 64-bit sparse triangular system `A x = b` using a precomputed level-schedule
analysis handle.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square 64-bit triangular CSR matrix matching `analysis`.
- `analysis` — Precomputed analysis handle from `ls_tri_analysis64_create()`.
- `diag` — Diagonal type (`LS_NON_UNIT` or `LS_UNIT`).
- `b` — Right-hand side vector `b`.
- `x` — Output solution vector `x`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky64_analyze`

```c
LS_API ls_status_t ls_sparse_cholesky64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, ls_sparse_cholesky64_t** out_solver);
```

Perform symbolic analysis (fill-reducing ordering, elimination tree, and supernodal
structure) for 64-bit indexed sparse Cholesky factorization `P A Pᵀ = L Lᵀ`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square SPD 64-bit CSR matrix `A`.
- `ordering` — Fill-reducing ordering strategy.
- `out_solver` — Receives the newly allocated solver handle (caller frees via `ls_sparse_cholesky64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky64_factorize`

```c
LS_API ls_status_t ls_sparse_cholesky64_factorize(const ls_context_t* ctx, ls_sparse_cholesky64_t* solver, const ls_csr64_t* a);
```

Perform numerical 64-bit sparse Cholesky factorization `P A Pᵀ = L Lᵀ` reusing the
symbolic structure in `solver`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed 64-bit Cholesky solver handle.
- `a` — SPD 64-bit CSR matrix with the same sparsity pattern as analyzed.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky64_solve`

```c
LS_API ls_status_t ls_sparse_cholesky64_solve(const ls_context_t* ctx, ls_sparse_cholesky64_t* solver, const ls_vec_t* b, ls_vec_t* x);
```

Solve `A x = b` using a factorized 64-bit sparse Cholesky solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized 64-bit Cholesky solver handle.
- `b` — Right-hand side vector `b`.
- `x` — Output solution vector `x`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT` if not factorized, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky64_destroy`

```c
LS_API void        ls_sparse_cholesky64_destroy(ls_sparse_cholesky64_t* solver);
```

Destroy a 64-bit sparse Cholesky solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_sparse_ldlt64_analyze`

```c
LS_API ls_status_t ls_sparse_ldlt64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, const ls_ldlt_config_t* config, ls_sparse_ldlt64_t** out_solver);
```

Perform symbolic analysis for 64-bit indexed symmetric indefinite sparse `L D Lᵀ`
factorization `P A Pᵀ = L D Lᵀ` with 1×1 and 2×2 Bunch-Kaufman pivots.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric 64-bit CSR matrix `A`.
- `ordering` — Fill-reducing ordering strategy.
- `config` — Optional `LDLᵀ` config (`NULL` uses `ls_ldlt_config_default()`).
- `out_solver` — Receives the newly allocated solver handle (caller frees via `ls_sparse_ldlt64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt64_factorize`

```c
LS_API ls_status_t ls_sparse_ldlt64_factorize(const ls_context_t* ctx, ls_sparse_ldlt64_t* solver, const ls_csr64_t* a, ls_inertia_t* out_inertia);
```

Perform numerical 64-bit sparse `L D Lᵀ` factorization and optionally return exact inertia.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed 64-bit `LDLᵀ` solver handle.
- `a` — Symmetric 64-bit CSR matrix with the same sparsity pattern as analyzed.
- `out_inertia` — Optional output receiving matrix inertia `(n_pos, n_neg, n_zero)` (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt64_solve`

```c
LS_API ls_status_t ls_sparse_ldlt64_solve(const ls_context_t* ctx, ls_sparse_ldlt64_t* solver, const ls_vec_t* b, ls_vec_t* x);
```

Solve `A x = b` using a factorized 64-bit sparse `L D Lᵀ` solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized 64-bit `LDLᵀ` solver handle.
- `b` — Right-hand side vector `b`.
- `x` — Output solution vector `x`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt64_destroy`

```c
LS_API void        ls_sparse_ldlt64_destroy(ls_sparse_ldlt64_t* solver);
```

Destroy a 64-bit sparse `L D Lᵀ` solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_sparse_lu64_analyze`

```c
LS_API ls_status_t ls_sparse_lu64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, const ls_sparse_lu_config_t* config, ls_sparse_lu64_t** out_solver);
```

Perform symbolic analysis for 64-bit indexed general nonsymmetric sparse LU factorization
`P A Q = L U`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square general 64-bit CSR matrix `A`.
- `config` — Optional sparse LU config (`NULL` uses `ls_sparse_lu_config_default()`).
- `out_solver` — Receives the newly allocated solver handle (caller frees via `ls_sparse_lu64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu64_factorize`

```c
LS_API ls_status_t ls_sparse_lu64_factorize(const ls_context_t* ctx, ls_sparse_lu64_t* solver, const ls_csr64_t* a);
```

Perform numerical 64-bit sparse LU factorization `P A Q = L U`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed 64-bit LU solver handle.
- `a` — General 64-bit CSR matrix with the same sparsity pattern as analyzed.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu64_solve`

```c
LS_API ls_status_t ls_sparse_lu64_solve(const ls_context_t* ctx, ls_sparse_lu64_t* solver, ls_transpose_t op, const ls_vec_t* b, ls_vec_t* x);
```

Solve `op(A) x = b` using a factorized 64-bit sparse LU solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized 64-bit LU solver handle.
- `op` — Transpose option (`LS_NO_TRANS` for `A x = b`, `LS_TRANS` for `Aᵀ x = b`).
- `b` — Right-hand side vector `b`.
- `x` — Output solution vector `x`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu64_destroy`

```c
LS_API void        ls_sparse_lu64_destroy(ls_sparse_lu64_t* solver);
```

Destroy a 64-bit sparse LU solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_sparse_qr64_analyze`

```c
LS_API ls_status_t ls_sparse_qr64_analyze(const ls_context_t* ctx, const ls_csr64_t* a, ls_ordering_t ordering, ls_sparse_qr64_t** out_solver);
```

Perform symbolic analysis for 64-bit indexed sparse QR factorization `A P = Q R`
(suitable for square or overdetermined `m ≥ n` least-squares systems).

**Parameters**

- `ctx` — GPU execution context.
- `a` — 64-bit CSR matrix `A` (`m × n`, `m ≥ n`).
- `ordering` — Column fill-reducing ordering strategy.
- `out_solver` — Receives the newly allocated solver handle (caller frees via `ls_sparse_qr64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_qr64_factorize`

```c
LS_API ls_status_t ls_sparse_qr64_factorize(const ls_context_t* ctx, ls_sparse_qr64_t* solver, const ls_csr64_t* a);
```

Perform numerical 64-bit sparse QR factorization `A P = Q R`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed 64-bit QR solver handle.
- `a` — 64-bit CSR matrix with the same sparsity pattern as analyzed.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_qr64_solve`

```c
LS_API ls_status_t ls_sparse_qr64_solve(const ls_context_t* ctx, ls_sparse_qr64_t* solver, const ls_vec_t* b, ls_vec_t* x);
```

Solve the least-squares / linear system `min ‖A x - b‖₂` using a factorized 64-bit sparse QR solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized 64-bit QR solver handle.
- `b` — Right-hand side vector `b` of length `m`.
- `x` — Output solution vector `x` of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_qr64_destroy`

```c
LS_API void        ls_sparse_qr64_destroy(ls_sparse_qr64_t* solver);
```

Destroy a 64-bit sparse QR solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_vec_export_gpu_buf`

```c
LS_API ls_status_t ls_vec_export_gpu_buf(const ls_context_t* ctx, const ls_vec_t* v, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);
```

Export a borrowed/pinned zero-copy GPU buffer descriptor for a vector `v` (e.g., for
DLPack, PyTorch/CuPy, or external CUDA/WebGPU kernel interop).

The exported device memory remains valid while both `v` and `*out_view` are alive.

**Parameters**

- `ctx` — GPU execution context.
- `v` — Vector whose underlying GPU buffer is exported.
- `out_view` — Receives the view guard handle (caller frees via `ls_gpu_buf_view_destroy()`).
- `out_desc` — Optional descriptor populated immediately with raw device pointer, byte length, dtype, and backend (`NULL` allowed; can also be queried via `ls_gpu_buf_view_desc()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_export_gpu_buf`

```c
LS_API ls_status_t ls_dense_export_gpu_buf(const ls_context_t* ctx, const ls_dense_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);
```

Export a zero-copy GPU buffer view for the contiguous column-major buffer of a dense matrix `a`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Dense matrix whose GPU buffer is exported.
- `out_view` — Receives the view guard handle (caller frees via `ls_gpu_buf_view_destroy()`).
- `out_desc` — Optional descriptor populated immediately (`NULL` allowed).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_export_values_gpu_buf`

```c
LS_API ls_status_t ls_csr_export_values_gpu_buf(const ls_context_t* ctx, const ls_csr_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);
```

Export a zero-copy GPU buffer view for the nonzero `values` array of a 32-bit CSR matrix `a`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — CSR matrix whose nonzero values buffer is exported.
- `out_view` — Receives the view guard handle (caller frees via `ls_gpu_buf_view_destroy()`).
- `out_desc` — Optional descriptor populated immediately (`NULL` allowed).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_export_values_gpu_buf`

```c
LS_API ls_status_t ls_csr64_export_values_gpu_buf(const ls_context_t* ctx, const ls_csr64_t* a, ls_gpu_buf_view_t** out_view, ls_gpu_buffer_desc_t* out_desc);
```

Export a zero-copy GPU buffer view for the nonzero `values` array of a 64-bit CSR matrix `a`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — 64-bit CSR matrix whose nonzero values buffer is exported.
- `out_view` — Receives the view guard handle (caller frees via `ls_gpu_buf_view_destroy()`).
- `out_desc` — Optional descriptor populated immediately (`NULL` allowed).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gpu_buf_view_desc`

```c
LS_API ls_status_t ls_gpu_buf_view_desc(const ls_gpu_buf_view_t* view, ls_gpu_buffer_desc_t* out_desc);
```

Retrieve the `ls_gpu_buffer_desc_t` metadata from an active GPU buffer view handle.

**Parameters**

- `view` — Active GPU buffer view handle.
- `out_desc` — Output descriptor struct to populate.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_gpu_buf_view_destroy`

```c
LS_API void        ls_gpu_buf_view_destroy(ls_gpu_buf_view_t* view);
```

Release a GPU buffer view guard handle obtained from `ls_*_export_*_gpu_buf`.

**Parameters**

- `view` — Handle to destroy (`NULL` is a safe no-op).

### `ls_vec_from_cuda_ptr`

```c
LS_API ls_status_t ls_vec_from_cuda_ptr(const ls_context_t* ctx, ls_dtype_t dtype, uint64_t cu_device_ptr, size_t len, ls_vec_t** out_vec);
```

Create a GPU vector by copying device-to-device from an external CUDA `CUdeviceptr`
(requiring a CUDA-backed context).

**Parameters**

- `ctx` — CUDA GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `cu_device_ptr` — External CUDA device pointer (`CUdeviceptr`) holding `len` elements.
- `len` — Number of elements to import.
- `out_vec` — Receives newly allocated GPU vector (caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_copy_to_cuda_ptr`

```c
LS_API ls_status_t ls_vec_copy_to_cuda_ptr(const ls_context_t* ctx, const ls_vec_t* v, uint64_t dst_cu_device_ptr);
```

Copy a GPU vector's contents device-to-device into an external CUDA `CUdeviceptr`.

**Parameters**

- `ctx` — CUDA GPU execution context.
- `v` — Source GPU vector.
- `dst_cu_device_ptr` — Destination CUDA device pointer with capacity at least `len * sizeof(element)`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_from_cuda_ptr`

```c
LS_API ls_status_t ls_dense_from_cuda_ptr(const ls_context_t* ctx, ls_dtype_t dtype, uint64_t cu_device_ptr, size_t nrows, size_t ncols, ls_dense_t** out_mat);
```

Create a column-major GPU dense matrix by copying device-to-device from an external CUDA
`CUdeviceptr`.

**Parameters**

- `ctx` — CUDA GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `cu_device_ptr` — External CUDA device pointer holding `nrows * ncols` column-major elements.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `out_mat` — Receives newly allocated dense matrix (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_copy_to_cuda_ptr`

```c
LS_API ls_status_t ls_dense_copy_to_cuda_ptr(const ls_context_t* ctx, const ls_dense_t* a, uint64_t dst_cu_device_ptr);
```

Copy a dense GPU matrix's column-major buffer device-to-device into an external CUDA `CUdeviceptr`.

**Parameters**

- `ctx` — CUDA GPU execution context.
- `a` — Source GPU dense matrix.
- `dst_cu_device_ptr` — Destination CUDA device pointer with capacity at least `nrows * ncols * sizeof(element)`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_update_values_from_cuda_ptr`

```c
LS_API ls_status_t ls_csr_update_values_from_cuda_ptr(const ls_context_t* ctx, ls_csr_t* a, uint64_t src_cu_device_ptr);
```

Update the nonzero values of a 32-bit CSR matrix device-to-device from an external CUDA
`CUdeviceptr` without leaving GPU memory.

**Parameters**

- `ctx` — CUDA GPU execution context.
- `a` — Target 32-bit CSR matrix.
- `src_cu_device_ptr` — Source CUDA device pointer holding `nnz` values matching `a`'s dtype.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr64_update_values_from_cuda_ptr`

```c
LS_API ls_status_t ls_csr64_update_values_from_cuda_ptr(const ls_context_t* ctx, ls_csr64_t* a, uint64_t src_cu_device_ptr);
```

Update the nonzero values of a 64-bit CSR matrix device-to-device from an external CUDA
`CUdeviceptr` without leaving GPU memory.

**Parameters**

- `ctx` — CUDA GPU execution context.
- `a` — Target 64-bit CSR matrix.
- `src_cu_device_ptr` — Source CUDA device pointer holding `nnz` values matching `a`'s dtype.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED` on non-CUDA backends, or `LS_ERR_DEVICE_ERROR`.

## Control Theory, Matrix Equations & Extended Matrix Functions {#control-theory-matrix-equations-extended-matrix-functions}

### `ls_sylvester`

```c
LS_API ls_status_t ls_sylvester(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* c, ls_dense_t** out_x);
```

Solve the continuous-time Sylvester equation `A X + X B = C` via the Bartels-Stewart
algorithm (real Schur reduction of `A` and `B` followed by blocked back-substitution;
Bartels & Stewart 1972).

A unique solution exists iff `λ_i(A) + λ_j(B) ≠ 0` for all eigenvalues `i, j`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square dense matrix `A` (`m × m`).
- `b` — Square dense matrix `B` (`n × n`).
- `c` — Dense right-hand side matrix `C` (`m × n`).
- `out_x` — Receives newly allocated dense solution `X` (`m × n`; caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX` if `A` and `-B` share an eigenvalue, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dsylvester`

```c
LS_API ls_status_t ls_dsylvester(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* c, ls_dense_t** out_x);
```

Solve the discrete-time Sylvester (Stein) equation `A X B - X = C` via Schur reduction
and triangular back-substitution (Barraud 1977; Golub, Nash & Van Loan 1979).

A unique solution exists iff `λ_i(A) · λ_j(B) ≠ 1` for all eigenvalues `i, j`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square dense matrix `A` (`m × m`).
- `b` — Square dense matrix `B` (`n × n`).
- `c` — Dense right-hand side matrix `C` (`m × n`).
- `out_x` — Receives newly allocated dense solution `X` (`m × n`; caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_lyap`

```c
LS_API ls_status_t ls_lyap(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* q, ls_dense_t** out_x);
```

Solve the continuous-time Lyapunov equation `A X + X Aᵀ + Q = 0` (with symmetric `Q`)
via real Schur decomposition (Bartels-Stewart algorithm).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square dense matrix `A` (`n × n`).
- `q` — Symmetric dense matrix `Q` (`n × n`).
- `out_x` — Receives newly allocated symmetric dense solution `X` (`n × n`; caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_lyap_chol`

```c
LS_API ls_status_t ls_lyap_chol(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, ls_dense_t** out_r);
```

Compute the Cholesky factor `R` (upper triangular, `X = Rᵀ R`) directly for the
continuous-time Lyapunov equation `A X + X Aᵀ + B Bᵀ = 0` using Hammarling's algorithm
(Hammarling 1982) without forming `X` explicitly.

Requires `A` to be Hurwitz stable (`Re(λ(A)) < 0`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square Hurwitz-stable dense matrix `A` (`n × n`).
- `b` — Low-rank / rectangular input factor `B` (`n × p`).
- `out_r` — Receives newly allocated upper-triangular factor `R` (`n × n`) such that `X = Rᵀ R` solves `A X + X Aᵀ + B Bᵀ = 0` (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE` if `A` is not Hurwitz stable, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dlyap`

```c
LS_API ls_status_t ls_dlyap(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* q, ls_dense_t** out_x);
```

Solve the discrete-time Lyapunov (Stein) equation `A X Aᵀ - X + Q = 0` (with symmetric `Q`)
via Schur reduction (Barraud 1977).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square dense matrix `A` (`n × n`).
- `q` — Symmetric dense matrix `Q` (`n × n`).
- `out_x` — Receives newly allocated symmetric dense solution `X` (`n × n`; caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_care`

```c
LS_API ls_status_t ls_care(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* q, const ls_dense_t* r, const ls_riccati_config_t* config, ls_dense_t** out_x, ls_dense_t** out_gain, ls_riccati_report_t* out_report);
```

Solve the Continuous-Time Algebraic Riccati Equation (`CARE`):
`Aᵀ X + X A - X B R⁻¹ Bᵀ X + Q = 0`,
returning the stabilizing symmetric positive semidefinite solution `X` and the optimal
state-feedback gain `K = R⁻¹ Bᵀ X` via the matrix sign function / Hamiltonian Schur method
with optional Kleinman-Newton refinement (Laub 1979; Roberts 1980; Benner & Byers 1998).

**Parameters**

- `ctx` — GPU execution context.
- `a` — State matrix `A` (`n × n`).
- `b` — Input matrix `B` (`n × m`).
- `q` — Symmetric positive semidefinite state cost `Q` (`n × n`).
- `r` — Symmetric positive definite control cost `R` (`m × m`).
- `config` — Optional Riccati solver config (`NULL` uses `ls_riccati_config_default()`).
- `out_x` — Receives stabilizing solution `X` (`n × n`; caller frees via `ls_dense_destroy()`).
- `out_gain` — Optional output receiving LQR gain `K = R⁻¹ Bᵀ X` (`m × n`; `NULL` skips; caller frees via `ls_dense_destroy()`).
- `out_report` — Optional diagnostic report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dare`

```c
LS_API ls_status_t ls_dare(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, const ls_dense_t* q, const ls_dense_t* r, const ls_riccati_config_t* config, ls_dense_t** out_x, ls_dense_t** out_gain, ls_riccati_report_t* out_report);
```

Solve the Discrete-Time Algebraic Riccati Equation (`DARE`):
`Aᵀ X A - X - Aᵀ X B (R + Bᵀ X B)⁻¹ Bᵀ X A + Q = 0`,
returning the stabilizing solution `X` and optimal discrete LQR gain
`K = (R + Bᵀ X B)⁻¹ Bᵀ X A` via structure-preserving doubling (`SDA`) with optional
Newton refinement (Chu, Fan, Lin & Wang 2004; Laub 1979).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Discrete state matrix `A` (`n × n`).
- `b` — Discrete input matrix `B` (`n × m`).
- `q` — Symmetric positive semidefinite state cost `Q` (`n × n`).
- `r` — Symmetric positive definite control cost `R` (`m × m`).
- `config` — Optional Riccati solver config (`NULL` uses `ls_riccati_config_default()`).
- `out_x` — Receives stabilizing solution `X` (`n × n`; caller frees via `ls_dense_destroy()`).
- `out_gain` — Optional output receiving LQR gain `K` (`m × n`; `NULL` skips; caller frees via `ls_dense_destroy()`).
- `out_report` — Optional diagnostic report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_logm`

```c
LS_API ls_status_t ls_logm(const ls_context_t* ctx, const ls_dense_t* a, const ls_logm_config_t* config, ls_dense_t** out_log, size_t* out_sqrt_steps, size_t* out_pade_degree);
```

Compute the principal real matrix logarithm `log(A)` via inverse scaling-and-squaring
with Padé approximation (Kenney & Laub 1989; Higham 2001 / Al-Mohy & Higham 2012).

Requires `A` to have no eigenvalues on the closed negative real axis `(-∞, 0]`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square real dense matrix `A` (`n × n`).
- `config` — Optional `logm` config (`NULL` uses `ls_logm_config_default()`).
- `out_log` — Receives newly allocated dense matrix `log(A)` (caller frees via `ls_dense_destroy()`).
- `out_sqrt_steps` — Optional output receiving the number of square-root scaling steps (`NULL` ignored).
- `out_pade_degree` — Optional output receiving the Padé degree used (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zlogm`

```c
LS_API ls_status_t ls_zlogm(const ls_context_t* ctx, const ls_complex_dense_t* a, const ls_logm_config_t* config, ls_complex_dense_t** out_log, size_t* out_sqrt_steps, size_t* out_pade_degree);
```

Compute the principal complex matrix logarithm `log(A)` via inverse scaling-and-squaring
with Padé approximation (Al-Mohy & Higham 2012).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex dense matrix `A` (`n × n`).
- `config` — Optional `logm` config (`NULL` uses `ls_logm_config_default()`).
- `out_log` — Receives newly allocated complex dense matrix `log(A)` (caller frees via `ls_complex_dense_destroy()`).
- `out_sqrt_steps` — Optional output receiving the number of square-root scaling steps (`NULL` ignored).
- `out_pade_degree` — Optional output receiving the Padé degree used (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_powm`

```c
LS_API ls_status_t ls_powm(const ls_context_t* ctx, const ls_dense_t* a, double p, const ls_logm_config_t* config, ls_dense_t** out_pow, size_t* out_sqrt_steps);
```

Compute the arbitrary real matrix power `A^p` for real exponent `p` via binary powering
for integer parts combined with principal logarithm/exponential (`exp(r log(A))`) for
fractional parts (Higham & Lin 2011).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square real dense matrix `A` (`n × n`).
- `p` — Real exponent `p` (integer, fractional, or negative).
- `config` — Optional `logm` config used for fractional powers (`NULL` uses default).
- `out_pow` — Receives newly allocated dense matrix `A^p` (caller frees via `ls_dense_destroy()`).
- `out_sqrt_steps` — Optional output receiving the number of square-root steps (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zpowm`

```c
LS_API ls_status_t ls_zpowm(const ls_context_t* ctx, const ls_complex_dense_t* a, double p, const ls_logm_config_t* config, ls_complex_dense_t** out_pow, size_t* out_sqrt_steps);
```

Compute the arbitrary real power `A^p` of a square complex dense matrix `A` (Higham & Lin 2011).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square complex dense matrix `A` (`n × n`).
- `p` — Real exponent `p`.
- `config` — Optional `logm` config (`NULL` uses default).
- `out_pow` — Receives newly allocated complex dense matrix `A^p` (caller frees via `ls_complex_dense_destroy()`).
- `out_sqrt_steps` — Optional output receiving the number of square-root steps (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_expm_frechet`

```c
LS_API ls_status_t ls_expm_frechet(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* e, ls_dense_t** out_expm, ls_dense_t** out_frechet, uint32_t* out_squarings);
```

Simultaneously compute the matrix exponential `exp(A)` and its Fréchet derivative
`L_exp(A, E) = lim_{h→0} (exp(A + h E) - exp(A)) / h` in direction `E` via the
Al-Mohy & Higham (2009) coupled Padé scaling-and-squaring algorithm.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square real dense matrix `A` (`n × n`).
- `e` — Direction matrix `E` (`n × n`).
- `out_expm` — Optional output receiving `exp(A)` (`NULL` skips; caller frees via `ls_dense_destroy()`).
- `out_frechet` — Receives newly allocated Fréchet derivative `L_exp(A, E)` (`n × n`; caller frees via `ls_dense_destroy()`).
- `out_squarings` — Optional output receiving the number of squaring steps (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_lyap_low_rank_eksm`

```c
LS_API ls_status_t ls_lyap_low_rank_eksm(const ls_context_t* ctx, const ls_csr_t* a, const ls_dense_t* b, const ls_eksm_config_t* config, ls_dense_t** out_z, ls_low_rank_report_t* out_report);
```

Compute a low-rank Cholesky factor `Z` (`n × r`, `X ≈ Z Zᵀ`) of the large-scale sparse
continuous-time Lyapunov equation `A X + X Aᵀ + B Bᵀ = 0` using the Extended Krylov
Subspace Method (`EKSM`; Simoncini 2007), alternating powers of `A` and `A⁻¹`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Large sparse Hurwitz-stable CSR matrix `A` (`n × n`).
- `b` — Low-rank dense right-hand side factor `B` (`n × p`, `p ≪ n`).
- `config` — Optional EKSM config (`NULL` uses `ls_eksm_config_default()`).
- `out_z` — Receives newly allocated low-rank factor `Z` (`n × r`; caller frees via `ls_dense_destroy()`).
- `out_report` — Optional convergence report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_lyap_low_rank_adi`

```c
LS_API ls_status_t ls_lyap_low_rank_adi(const ls_context_t* ctx, const ls_csr_t* a, const ls_dense_t* b, const double* shifts, size_t num_shifts, const ls_adi_config_t* config, ls_dense_t** out_z, ls_low_rank_report_t* out_report);
```

Compute a low-rank Cholesky factor `Z` (`n × r`, `X ≈ Z Zᵀ`) of the large-scale sparse
continuous-time Lyapunov equation `A X + X Aᵀ + B Bᵀ = 0` using the Low-Rank Cholesky
Factor Alternating Direction Implicit (`LRCF-ADI`) iteration (Li & White 2002; Penzl 2000).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Large sparse Hurwitz-stable CSR matrix `A` (`n × n`).
- `b` — Low-rank dense right-hand side factor `B` (`n × p`).
- `shifts` — Optional host array of `num_shifts` negative real ADI shift parameters (`NULL` or `num_shifts == 0` enables automatic Wachspress/Ritz shift generation).
- `num_shifts` — Number of user-supplied shifts in `shifts`.
- `config` — Optional ADI config (`NULL` uses `ls_adi_config_default()`).
- `out_z` — Receives newly allocated low-rank factor `Z` (`n × r`; caller frees via `ls_dense_destroy()`).
- `out_report` — Optional convergence report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sylvester_low_rank_eksm`

```c
LS_API ls_status_t ls_sylvester_low_rank_eksm(const ls_context_t* ctx, const ls_csr_t* a, const ls_csr_t* b, const ls_dense_t* e, const ls_dense_t* f, const ls_eksm_config_t* config, ls_dense_t** out_za, ls_dense_t** out_y, ls_dense_t** out_zb, ls_low_rank_report_t* out_report);
```

Compute a factored low-rank approximation `X ≈ Z_A Y Z_Bᵀ` to the large-scale sparse
Sylvester equation `A X + X Bᵀ + E Fᵀ = 0` using the two-sided Extended Krylov Subspace
Method (`EKSM`; Breiten, Simoncini & Stoll 2016).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Large sparse CSR matrix `A` (`m × m`).
- `b` — Large sparse CSR matrix `B` (`n × n`).
- `e` — Low-rank left factor `E` (`m × p`).
- `f` — Low-rank right factor `F` (`n × p`).
- `config` — Optional EKSM config (`NULL` uses `ls_eksm_config_default()`).
- `out_za` — Receives newly allocated orthonormal left basis `Z_A` (`m × k_a`; caller frees via `ls_dense_destroy()`).
- `out_y` — Receives newly allocated small core matrix `Y` (`k_a × k_b`; caller frees via `ls_dense_destroy()`).
- `out_zb` — Receives newly allocated orthonormal right basis `Z_B` (`n × k_b`; caller frees via `ls_dense_destroy()`).
- `out_report` — Optional convergence report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

## GPU Optimization & Nonlinear Solvers (Levenberg-Marquardt, Dogleg, JFNK, Anderson Acceleration, ADMM QP) {#gpu-optimization-nonlinear-solvers-levenberg-marquardt-dogleg-jfnk-anderson-acceleration-admm-qp}

### `ls_lm_config_default`

```c
LS_API ls_lm_config_t       ls_lm_config_default(void);
```

Return default Levenberg-Marquardt NLLS solver configuration.

**Returns:** Default `ls_lm_config_t` value.

### `ls_dogleg_config_default`

```c
LS_API ls_dogleg_config_t   ls_dogleg_config_default(void);
```

Return default Powell's Dogleg trust-region NLLS solver configuration.

**Returns:** Default `ls_dogleg_config_t` value.

### `ls_jfnk_config_default`

```c
LS_API ls_jfnk_config_t     ls_jfnk_config_default(void);
```

Return default Jacobian-Free Newton-Krylov (`JFNK`) solver configuration.

**Returns:** Default `ls_jfnk_config_t` value.

### `ls_anderson_config_default`

```c
LS_API ls_anderson_config_t ls_anderson_config_default(void);
```

Return default Anderson Acceleration (`AA(m)`) configuration.

**Returns:** Default `ls_anderson_config_t` value.

### `ls_admm_qp_config_default`

```c
LS_API ls_admm_qp_config_t  ls_admm_qp_config_default(void);
```

Return default OSQP-style GPU ADMM quadratic programming configuration.

**Returns:** Default `ls_admm_qp_config_t` value.

### `ls_eval_robust_loss_and_weights`

```c
LS_API ls_status_t ls_eval_robust_loss_and_weights(const ls_context_t* ctx, const ls_vec_t* residual, size_t block_size, ls_robust_loss_kind_t loss_kind, double loss_delta, ls_vec_t* out_sqrt_weights, double* out_cost);
```

Evaluate the robust M-estimator total cost `½ ∑_i ρ(‖r_i‖₂²)` and per-component IRLS
square-root weights `√(ρ'(‖r_i‖₂²))` on GPU for a residual vector partitioned into blocks
of size `block_size`.

**Parameters**

- `ctx` — GPU execution context.
- `residual` — Residual vector `r` of length `m` (multiple of `block_size`).
- `block_size` — Number of scalar components per logical residual block (`>= 1`).
- `loss_kind` — Robust loss kernel (`LS_LOSS_*`).
- `loss_delta` — Loss scale parameter `δ > 0`.
- `out_sqrt_weights` — Pre-allocated output vector of length `m` receiving `√w` weights.
- `out_cost` — Output scalar receiving robust objective value `½ ∑_i ρ(‖r_i‖₂²)`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nlls_lm_solve_dense`

```c
LS_API ls_status_t ls_nlls_lm_solve_dense(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_dense_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_lm_config_t* config, ls_nlls_report_t* out_report);
```

Solve a dense-Jacobian nonlinear least-squares problem `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` on GPU
using the Levenberg-Marquardt algorithm (Moré 1978; Madsen, Nielsen & Tingleff 2004).

**Parameters**

- `ctx` — GPU execution context.
- `num_residuals` — Total scalar residual length `m`.
- `num_params` — Number of optimization parameters `n` (`x` length).
- `residual_block_size` — Components per robust loss block (`1` for scalar residuals).
- `eval_residual` — Callback evaluating `r = r(x)` (writes length-`m` output vector).
- `eval_jacobian` — Callback returning dense `m × n` Jacobian `J(x)`.
- `user_data` — Opaque context forwarded to both callbacks.
- `x` — Initial guess on entry, overwritten with optimized parameters on exit.
- `config` — Optional LM config (`NULL` uses `ls_lm_config_default()`).
- `out_report` — Optional optimization report (`NULL` ignored).

**Returns:** `LS_OK` on success (inspect `out_report->converged`), `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nlls_lm_solve_csr`

```c
LS_API ls_status_t ls_nlls_lm_solve_csr(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_csr_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_lm_config_t* config, ls_nlls_report_t* out_report);
```

Solve a sparse-Jacobian nonlinear least-squares problem `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` on GPU
using Levenberg-Marquardt with sparse Cholesky, sparse QR, `LSQR`, or `LSMR` inner solves.

**Parameters**

- `ctx` — GPU execution context.
- `num_residuals` — Total scalar residual length `m`.
- `num_params` — Number of optimization parameters `n`.
- `residual_block_size` — Components per robust loss block (`1` for scalar residuals).
- `eval_residual` — Callback evaluating `r = r(x)`.
- `eval_jacobian` — Callback returning sparse CSR `m × n` Jacobian `J(x)`.
- `user_data` — Opaque context forwarded to callbacks.
- `x` — Initial guess on entry, overwritten with optimized parameters on exit.
- `config` — Optional LM config (`NULL` uses `ls_lm_config_default()`).
- `out_report` — Optional optimization report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nlls_dogleg_solve_dense`

```c
LS_API ls_status_t ls_nlls_dogleg_solve_dense(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_dense_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_dogleg_config_t* config, ls_nlls_report_t* out_report);
```

Solve a dense-Jacobian nonlinear least-squares problem `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` on GPU
using Powell's Dogleg trust-region method (Powell 1970).

**Parameters**

- `ctx` — GPU execution context.
- `num_residuals` — Total scalar residual length `m`.
- `num_params` — Number of optimization parameters `n`.
- `residual_block_size` — Components per robust loss block (`1` for scalar residuals).
- `eval_residual` — Callback evaluating `r = r(x)`.
- `eval_jacobian` — Callback returning dense `m × n` Jacobian `J(x)`.
- `user_data` — Opaque context forwarded to callbacks.
- `x` — Initial guess on entry, overwritten with optimized parameters on exit.
- `config` — Optional Dogleg config (`NULL` uses `ls_dogleg_config_default()`).
- `out_report` — Optional optimization report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nlls_dogleg_solve_csr`

```c
LS_API ls_status_t ls_nlls_dogleg_solve_csr(const ls_context_t* ctx, size_t num_residuals, size_t num_params, size_t residual_block_size, ls_apply_fn eval_residual, ls_nlls_csr_jac_fn eval_jacobian, void* user_data, ls_vec_t* x, const ls_dogleg_config_t* config, ls_nlls_report_t* out_report);
```

Solve a sparse-Jacobian nonlinear least-squares problem `min_x ½ ∑_i ρ(‖r_i(x)‖₂²)` on GPU
using Powell's Dogleg trust-region method.

**Parameters**

- `ctx` — GPU execution context.
- `num_residuals` — Total scalar residual length `m`.
- `num_params` — Number of optimization parameters `n`.
- `residual_block_size` — Components per robust loss block (`1` for scalar residuals).
- `eval_residual` — Callback evaluating `r = r(x)`.
- `eval_jacobian` — Callback returning sparse CSR `m × n` Jacobian `J(x)`.
- `user_data` — Opaque context forwarded to callbacks.
- `x` — Initial guess on entry, overwritten with optimized parameters on exit.
- `config` — Optional Dogleg config (`NULL` uses `ls_dogleg_config_default()`).
- `out_report` — Optional optimization report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_jfnk_solve`

```c
LS_API ls_status_t ls_jfnk_solve(const ls_context_t* ctx, size_t dim, ls_apply_fn eval_residual, ls_jfnk_jvp_fn eval_jvp, const ls_precond_t* precond, void* user_data, ls_vec_t* x, const ls_jfnk_config_t* config, ls_jfnk_report_t* out_report);
```

Solve a nonlinear system of equations `F(x) = 0` on GPU using Jacobian-Free Newton-Krylov
(`JFNK`; Knoll & Keyes 2004) with Eisenstat-Walker forcing terms and Armijo backtracking
line search.

When `eval_jvp` is `NULL`, Jacobian-vector products `J(x) v` are approximated via
Brown-Saad finite differences (`config->fd_scheme`).

**Parameters**

- `ctx` — GPU execution context.
- `dim` — Unknowns/equations dimension `n`.
- `eval_residual` — Callback evaluating `F(x)` into output vector of length `dim`.
- `eval_jvp` — Optional analytic JVP callback (`NULL` enables matrix-free finite differences).
- `precond` — Optional right preconditioner `M⁻¹` for inner Krylov solves (`NULL` = identity).
- `user_data` — Opaque context forwarded to `eval_residual` and `eval_jvp`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional JFNK config (`NULL` uses `ls_jfnk_config_default()`).
- `out_report` — Optional diagnostic report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_anderson_create`

```c
LS_API ls_status_t ls_anderson_create(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, const ls_anderson_config_t* config, ls_anderson_t** out_handle);
```

Create a stateful GPU Anderson Acceleration (`AA(m)`) handle for accelerating arbitrary
fixed-point maps `x_{k+1} = g(x_k)` (Walker & Ni 2011).

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `dim` — State vector dimension `n`.
- `config` — Optional Anderson config (`NULL` uses `ls_anderson_config_default()`).
- `out_handle` — Receives newly allocated accelerator handle (caller frees via `ls_anderson_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_anderson_reset`

```c
LS_API ls_status_t ls_anderson_reset(ls_anderson_t* handle);
```

Clear the stored iterate/residual difference history of an Anderson Accelerator handle.

**Parameters**

- `handle` — Anderson handle to reset.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_anderson_depth`

```c
LS_API ls_status_t ls_anderson_depth(const ls_anderson_t* handle, size_t* out_depth);
```

Query the number of history columns currently stored in an Anderson Accelerator handle.

**Parameters**

- `handle` — Anderson handle.
- `out_depth` — Receives current history depth (`0 .. config->history`).

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_anderson_step`

```c
LS_API ls_status_t ls_anderson_step(const ls_context_t* ctx, ls_anderson_t* handle, const ls_vec_t* x, const ls_vec_t* g_x, ls_vec_t* x_next, double* out_residual);
```

Advance an external fixed-point loop by one Anderson-accelerated step, given the current
iterate `x` and fixed-point map evaluation `g(x)`.

**Parameters**

- `ctx` — GPU execution context.
- `handle` — Stateful Anderson handle.
- `x` — Current iterate `x_k` of length `dim`.
- `g_x` — Map evaluation `g(x_k)` of length `dim`.
- `x_next` — Pre-allocated output vector receiving the extrapolated next iterate `x_{k+1}`.
- `out_residual` — Optional output receiving residual norm `‖g(x_k) - x_k‖₂` (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_anderson_solve`

```c
LS_API ls_status_t ls_anderson_solve(const ls_context_t* ctx, ls_anderson_t* handle, ls_apply_fn eval_g, void* user_data, ls_vec_t* x, ls_anderson_report_t* out_report);
```

Run a complete Anderson-accelerated fixed-point solve finding `x = g(x)` using callback
`eval_g` until convergence or `max_iters`.

**Parameters**

- `ctx` — GPU execution context.
- `handle` — Anderson handle (automatically reset before solving).
- `eval_g` — Callback computing `g(x)` from `x`.
- `user_data` — Opaque context forwarded to `eval_g`.
- `x` — Initial guess on entry, overwritten with fixed-point solution on exit.
- `out_report` — Optional diagnostic report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_anderson_destroy`

```c
LS_API void        ls_anderson_destroy(ls_anderson_t* handle);
```

Destroy an Anderson Accelerator handle and release its history buffers.

**Parameters**

- `handle` — Handle to destroy (`NULL` is a safe no-op).

### `ls_admm_qp_setup`

```c
LS_API ls_status_t ls_admm_qp_setup(const ls_context_t* ctx, const ls_csr_t* p, const ls_vec_t* q, const ls_csr_t* a, const ls_vec_t* l, const ls_vec_t* u, const ls_admm_qp_config_t* config, ls_admm_qp_t** out_handle);
```

Set up a reusable GPU OSQP-style ADMM convex Quadratic Programming solver for:
`min_x  ½ xᵀ P x + qᵀ x   subject to   l <= A x <= u`,
performing Ruiz equilibration and symbolic/numeric sparse `LDLᵀ` factorization of the
quasi-definite KKT matrix (Stellato et al. 2020).

Use `-INFINITY` / `+INFINITY` entries in `l` / `u` for one-sided or free constraints,
and `l_i == u_i` for equality constraints.

**Parameters**

- `ctx` — GPU execution context.
- `p` — Square `n × n` symmetric positive semidefinite Hessian CSR matrix `P`.
- `q` — Linear cost vector `q` of length `n`.
- `a` — Constraint CSR matrix `A` of size `m × n`.
- `l` — Lower constraint bound vector `l` of length `m`.
- `u` — Upper constraint bound vector `u` of length `m`.
- `config` — Optional ADMM QP config (`NULL` uses `ls_admm_qp_config_default()`).
- `out_handle` — Receives newly allocated QP solver handle (caller frees via `ls_admm_qp_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_admm_qp_solve`

```c
LS_API ls_status_t ls_admm_qp_solve(const ls_context_t* ctx, ls_admm_qp_t* handle, ls_vec_t** out_x, ls_vec_t** out_z, ls_vec_t** out_y, ls_admm_qp_report_t* out_report);
```

Solve the configured convex QP on GPU and return primal variables `x`, slack variables
`z = A x`, and dual multipliers `y`.

**Parameters**

- `ctx` — GPU execution context.
- `handle` — ADMM QP solver handle from `ls_admm_qp_setup()`.
- `out_x` — Receives newly allocated primal solution vector `x` of length `n` (caller frees via `ls_vec_destroy()`).
- `out_z` — Optional output receiving slack vector `z = A x` of length `m` (`NULL` skips; caller frees via `ls_vec_destroy()`).
- `out_y` — Optional output receiving dual multiplier vector `y` of length `m` (`NULL` skips; caller frees via `ls_vec_destroy()`).
- `out_report` — Optional solver status and residual report (`NULL` ignored).

**Returns:** `LS_OK` on completion (check `out_report->status` for solved/infeasible/max-iters), or `LS_ERR_DEVICE_ERROR`.

### `ls_admm_qp_warm_start`

```c
LS_API ls_status_t ls_admm_qp_warm_start(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* x0, const ls_vec_t* y0);
```

Warm-start the primal (`x₀`) and/or dual (`y₀`) iterates of an ADMM QP solver handle
(ideal for Model Predictive Control and sequential quadratic programming).

**Parameters**

- `ctx` — GPU execution context.
- `handle` — ADMM QP solver handle.
- `x0` — Optional primal initial guess of length `n` (`NULL` keeps current primal state).
- `y0` — Optional dual initial guess of length `m` (`NULL` keeps current dual state).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_admm_qp_reset_state`

```c
LS_API ls_status_t ls_admm_qp_reset_state(const ls_context_t* ctx, ls_admm_qp_t* handle);
```

Reset the internal primal, slack, and dual iterates of an ADMM QP handle to zero while
keeping the KKT factorization intact.

**Parameters**

- `ctx` — GPU execution context.
- `handle` — ADMM QP solver handle.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_admm_qp_update_q`

```c
LS_API ls_status_t ls_admm_qp_update_q(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* new_q);
```

Update the linear objective vector `q` in place without re-factorizing the KKT matrix.

**Parameters**

- `ctx` — GPU execution context.
- `handle` — ADMM QP solver handle.
- `new_q` — New linear cost vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_admm_qp_update_bounds`

```c
LS_API ls_status_t ls_admm_qp_update_bounds(const ls_context_t* ctx, ls_admm_qp_t* handle, const ls_vec_t* new_l, const ls_vec_t* new_u);
```

Update the lower and/or upper constraint bound vectors `l`, `u` in place without
re-factorizing the KKT matrix.

**Parameters**

- `ctx` — GPU execution context.
- `handle` — ADMM QP solver handle.
- `new_l` — Optional new lower bound vector of length `m` (`NULL` keeps current `l`).
- `new_u` — Optional new upper bound vector of length `m` (`NULL` keeps current `u`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_admm_qp_destroy`

```c
LS_API void        ls_admm_qp_destroy(ls_admm_qp_t* handle);
```

Destroy an ADMM QP solver handle and release its KKT factors and GPU buffers.

**Parameters**

- `handle` — Handle to destroy (`NULL` is a safe no-op).

## Randomized Nystrom Approximation & Nystrom-PCG Preconditioner {#randomized-nystrom-approximation-nystrom-pcg-preconditioner}

### `ls_nystrom_config_default`

```c
LS_API ls_nystrom_config_t ls_nystrom_config_default(size_t rank);
```

Return default randomized Nyström configuration for target rank `rank`.

**Parameters**

- `rank` — Target Nyström rank `k >= 1`.

**Returns:** Default `ls_nystrom_config_t` value.

### `ls_nystrom_approx_csr`

```c
LS_API ls_status_t ls_nystrom_approx_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);
```

Compute a rank-`k` randomized Nyström eigendecomposition `A ≈ U diag(λ) Uᵀ` of a symmetric
positive semidefinite sparse CSR matrix `A` (Tropp et al. 2017).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric PSD CSR matrix `A` (`n × n`).
- `config` — Nyström configuration (must specify `rank`).
- `out_eigenvalues` — Receives newly allocated vector of descending approximate eigenvalues `λ` (length `<= k`; caller frees via `ls_vec_destroy()`).
- `out_eigenvectors` — Receives newly allocated orthonormal eigenvector matrix `U` (`n × r`; caller frees via `ls_dense_destroy()`).
- `out_tail_eigenvalue` — Optional output receiving the tail eigenvalue `λ_k` (`NULL` ignored).
- `out_shift_used` — Optional output receiving the stabilization shift `ν` applied (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nystrom_approx_dense`

```c
LS_API ls_status_t ls_nystrom_approx_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);
```

Compute a rank-`k` randomized Nyström eigendecomposition `A ≈ U diag(λ) Uᵀ` of a symmetric
positive semidefinite dense matrix `A` (Tropp et al. 2017).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric PSD dense matrix `A` (`n × n`).
- `config` — Nyström configuration.
- `out_eigenvalues` — Receives newly allocated eigenvalue vector `λ` (caller frees via `ls_vec_destroy()`).
- `out_eigenvectors` — Receives newly allocated eigenvector matrix `U` (caller frees via `ls_dense_destroy()`).
- `out_tail_eigenvalue` — Optional output receiving tail eigenvalue `λ_k` (`NULL` ignored).
- `out_shift_used` — Optional output receiving stabilization shift `ν` (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nystrom_approx_op`

```c
LS_API ls_status_t ls_nystrom_approx_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, ls_apply_fn apply_fn, void* user_data, const ls_nystrom_config_t* config, ls_vec_t** out_eigenvalues, ls_dense_t** out_eigenvectors, double* out_tail_eigenvalue, double* out_shift_used);
```

Compute a matrix-free rank-`k` randomized Nyström eigendecomposition `A ≈ U diag(λ) Uᵀ`
for an implicit symmetric PSD linear operator defined by `apply_fn`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `dim` — Operator dimension `n`.
- `apply_fn` — Callback evaluating `y = A x`.
- `user_data` — Opaque context forwarded to `apply_fn`.
- `config` — Nyström configuration.
- `out_eigenvalues` — Receives newly allocated eigenvalue vector `λ` (caller frees via `ls_vec_destroy()`).
- `out_eigenvectors` — Receives newly allocated eigenvector matrix `U` (caller frees via `ls_dense_destroy()`).
- `out_tail_eigenvalue` — Optional output receiving tail eigenvalue `λ_k` (`NULL` ignored).
- `out_shift_used` — Optional output receiving stabilization shift `ν` (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_nystrom_from_csr`

```c
LS_API ls_status_t ls_precond_nystrom_from_csr(const ls_context_t* ctx, const ls_csr_t* a, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);
```

Construct a randomized Nyström preconditioner `P⁻¹ = (λ_k + μ) U (Λ + μ I)⁻¹ Uᵀ + (I - U Uᵀ)`
for regularized SPD linear systems `(A + μ I) x = b` from a CSR matrix `A`
(Frangella, Tropp & Udell 2023; ideal for kernel ridge regression and GP inference).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric PSD CSR matrix `A`.
- `mu` — Positive regularization parameter `μ > 0`.
- `config` — Nyström configuration.
- `out_precond` — Receives newly allocated preconditioner handle (caller frees via `ls_precond_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_nystrom_from_dense`

```c
LS_API ls_status_t ls_precond_nystrom_from_dense(const ls_context_t* ctx, const ls_dense_t* a, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);
```

Construct a randomized Nyström preconditioner for `(A + μ I) x = b` from a dense PSD
matrix `A` (Frangella, Tropp & Udell 2023).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric PSD dense matrix `A`.
- `mu` — Positive regularization parameter `μ > 0`.
- `config` — Nyström configuration.
- `out_precond` — Receives newly allocated preconditioner handle (caller frees via `ls_precond_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_nystrom_from_op`

```c
LS_API ls_status_t ls_precond_nystrom_from_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t dim, ls_apply_fn apply_fn, void* user_data, double mu, const ls_nystrom_config_t* config, ls_precond_t** out_precond);
```

Construct a matrix-free randomized Nyström preconditioner for `(A + μ I) x = b` from a
symmetric PSD linear operator callback `apply_fn`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `dim` — Operator dimension `n`.
- `apply_fn` — Callback evaluating `y = A x`.
- `user_data` — Opaque context forwarded to `apply_fn`.
- `mu` — Positive regularization parameter `μ > 0`.
- `config` — Nyström configuration.
- `out_precond` — Receives newly allocated preconditioner handle (caller frees via `ls_precond_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_nystrom_update_regularization`

```c
LS_API ls_status_t ls_precond_nystrom_update_regularization(const ls_context_t* ctx, ls_precond_t* precond, double new_mu);
```

Update the regularization parameter `μ` of an existing Nyström preconditioner in `O(k)` time
without recomputing the Nyström sketch (enabling fast hyperparameter sweeps over `μ`).

**Parameters**

- `ctx` — GPU execution context.
- `precond` — Existing Nyström preconditioner handle.
- `new_mu` — New positive regularization parameter `μ' > 0`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT` if `precond` is not a Nyström preconditioner or `new_mu <= 0`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nystrom_pcg_solve_csr`

```c
LS_API ls_status_t ls_nystrom_pcg_solve_csr(const ls_context_t* ctx, const ls_csr_t* a, double mu, const ls_vec_t* b, ls_vec_t* x, const ls_nystrom_config_t* nystrom_config, const ls_iterative_config_t* pcg_config, ls_solve_report_t* out_report);
```

Solve the regularized SPD sparse linear system `(A + μ I) x = b` using Nyström-Preconditioned
Conjugate Gradient (`Nyström-PCG`; Frangella, Tropp & Udell 2023).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric PSD CSR matrix `A`.
- `mu` — Positive regularization parameter `μ > 0`.
- `b` — Right-hand side vector `b`.
- `x` — Initial guess on entry, overwritten with solution `x` on exit.
- `nystrom_config` — Nyström sketch configuration.
- `pcg_config` — Optional PCG configuration (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nystrom_pcg_solve_dense`

```c
LS_API ls_status_t ls_nystrom_pcg_solve_dense(const ls_context_t* ctx, const ls_dense_t* a, double mu, const ls_vec_t* b, ls_vec_t* x, const ls_nystrom_config_t* nystrom_config, const ls_iterative_config_t* pcg_config, ls_solve_report_t* out_report);
```

Solve the regularized SPD dense linear system `(A + μ I) x = b` using `Nyström-PCG`
(Frangella, Tropp & Udell 2023).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric PSD dense matrix `A`.
- `mu` — Positive regularization parameter `μ > 0`.
- `b` — Right-hand side vector `b`.
- `x` — Initial guess on entry, overwritten with solution `x` on exit.
- `nystrom_config` — Nyström sketch configuration.
- `pcg_config` — Optional PCG configuration (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

## GPU Tensor Decompositions (DenseTensor, Tucker/HOSVD/HOOI, CP-ALS, TT-SVD) {#gpu-tensor-decompositions-densetensor-tucker-hosvd-hooi-cp-als-tt-svd}

### `ls_tucker_config_default`

```c
LS_API ls_tucker_config_t ls_tucker_config_default(void);
```

Return default Tucker / HOSVD / HOOI configuration.

**Returns:** Default `ls_tucker_config_t` value.

### `ls_cp_config_default`

```c
LS_API ls_cp_config_t ls_cp_config_default(size_t rank);
```

Return default `CP-ALS` configuration for target rank `rank`.

**Parameters**

- `rank` — Target CP rank `R >= 1`.

**Returns:** Default `ls_cp_config_t` value.

### `ls_tt_config_default`

```c
LS_API ls_tt_config_t ls_tt_config_default(double rel_tol);
```

Return default `TT-SVD` / `TT-rounding` configuration for relative tolerance `rel_tol`.

**Parameters**

- `rel_tol` — Target relative Frobenius accuracy `ε`.

**Returns:** Default `ls_tt_config_t` value.

### `ls_tensor_create_zeros`

```c
LS_API ls_status_t ls_tensor_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, const size_t* shape, size_t ndim, ls_tensor_t** out_tensor);
```

Allocate a zero-initialized GPU dense tensor with the given `shape` and precision.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `shape` — Host array of `ndim` positive mode extents `[I_0, I_1, ..., I_{d-1}]`.
- `ndim` — Tensor order `d >= 1`.
- `out_tensor` — Receives newly allocated tensor handle (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_from_f64`

```c
LS_API ls_status_t ls_tensor_from_f64(const ls_context_t* ctx, const size_t* shape, size_t ndim, const double* data, size_t len, ls_tensor_t** out_tensor);
```

Create a double-precision (`f64`) GPU dense tensor from a host buffer laid out in
Fortran / column-major order (mode `0` stride `1`, matching Kolda & Bader 2009).

**Parameters**

- `ctx` — GPU execution context.
- `shape` — Host array of `ndim` mode extents.
- `ndim` — Tensor order `d >= 1`.
- `data` — Host array of `len = ∏ shape[k]` `double` elements in Fortran order.
- `len` — Total element count (must equal `∏ shape[k]`).
- `out_tensor` — Receives newly allocated tensor handle (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_from_f32`

```c
LS_API ls_status_t ls_tensor_from_f32(const ls_context_t* ctx, const size_t* shape, size_t ndim, const float* data, size_t len, ls_tensor_t** out_tensor);
```

Create a single-precision (`f32`) GPU dense tensor from a Fortran-order host buffer.

**Parameters**

- `ctx` — GPU execution context.
- `shape` — Host array of `ndim` mode extents.
- `ndim` — Tensor order `d >= 1`.
- `data` — Host array of `len` `float` elements in Fortran order.
- `len` — Total element count.
- `out_tensor` — Receives newly allocated tensor handle (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_from_row_major_f64`

```c
LS_API ls_status_t ls_tensor_from_row_major_f64(const ls_context_t* ctx, const size_t* shape, size_t ndim, const double* data, size_t len, ls_tensor_t** out_tensor);
```

Create an `f64` GPU dense tensor from a C / NumPy row-major host buffer (last mode fastest),
transposing internally into Fortran order.

**Parameters**

- `ctx` — GPU execution context.
- `shape` — Host array of `ndim` mode extents.
- `ndim` — Tensor order `d >= 1`.
- `data` — Host array of `len` `double` elements in row-major order.
- `len` — Total element count.
- `out_tensor` — Receives newly allocated tensor handle (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_from_row_major_f32`

```c
LS_API ls_status_t ls_tensor_from_row_major_f32(const ls_context_t* ctx, const size_t* shape, size_t ndim, const float* data, size_t len, ls_tensor_t** out_tensor);
```

Create an `f32` GPU dense tensor from a C / NumPy row-major host buffer.

**Parameters**

- `ctx` — GPU execution context.
- `shape` — Host array of `ndim` mode extents.
- `ndim` — Tensor order `d >= 1`.
- `data` — Host array of `len` `float` elements in row-major order.
- `len` — Total element count.
- `out_tensor` — Receives newly allocated tensor handle (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_to_f64`

```c
LS_API ls_status_t ls_tensor_to_f64(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_data, size_t len);
```

Download an `f64` GPU dense tensor into a Fortran-order host buffer.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Source `f64` tensor.
- `out_data` — Pre-allocated host array of length `len`.
- `len` — Must equal tensor's `numel`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_to_f32`

```c
LS_API ls_status_t ls_tensor_to_f32(const ls_context_t* ctx, const ls_tensor_t* tensor, float* out_data, size_t len);
```

Download an `f32` GPU dense tensor into a Fortran-order host buffer.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Source `f32` tensor.
- `out_data` — Pre-allocated host array of length `len`.
- `len` — Must equal tensor's `numel`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_to_row_major_f64`

```c
LS_API ls_status_t ls_tensor_to_row_major_f64(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_data, size_t len);
```

Download an `f64` GPU dense tensor into a C / NumPy row-major host buffer.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Source `f64` tensor.
- `out_data` — Pre-allocated host array of length `len`.
- `len` — Must equal tensor's `numel`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_to_row_major_f32`

```c
LS_API ls_status_t ls_tensor_to_row_major_f32(const ls_context_t* ctx, const ls_tensor_t* tensor, float* out_data, size_t len);
```

Download an `f32` GPU dense tensor into a C / NumPy row-major host buffer.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Source `f32` tensor.
- `out_data` — Pre-allocated host array of length `len`.
- `len` — Must equal tensor's `numel`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_ndim`

```c
LS_API ls_status_t ls_tensor_ndim(const ls_tensor_t* tensor, size_t* out_ndim);
```

Query the order (number of modes `d`) of a GPU dense tensor.

**Parameters**

- `tensor` — Tensor handle.
- `out_ndim` — Receives number of modes `d`.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_tensor_shape`

```c
LS_API ls_status_t ls_tensor_shape(const ls_tensor_t* tensor, size_t* out_shape, size_t ndim);
```

Copy the mode extents of a GPU dense tensor into `out_shape`.

**Parameters**

- `tensor` — Tensor handle.
- `out_shape` — Pre-allocated host array of length `ndim`.
- `ndim` — Must match `ls_tensor_ndim()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.

### `ls_tensor_numel`

```c
LS_API ls_status_t ls_tensor_numel(const ls_tensor_t* tensor, size_t* out_numel);
```

Query the total number of elements `∏_k shape[k]` of a GPU dense tensor.

**Parameters**

- `tensor` — Tensor handle.
- `out_numel` — Receives total element count.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_tensor_unfold`

```c
LS_API ls_status_t ls_tensor_unfold(const ls_context_t* ctx, const ls_tensor_t* tensor, size_t mode, ls_dense_t** out_mat);
```

Compute the mode-`n` matricization (unfolding) `X_(mode)` of size `I_mode × (∏_{k≠mode} I_k)`
following the Kolda & Bader (2009) column ordering.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Input tensor `X`.
- `mode` — 0-based mode index (`0 <= mode < ndim`).
- `out_mat` — Receives newly allocated dense matrix `X_(mode)` (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_fold`

```c
LS_API ls_status_t ls_tensor_fold(const ls_context_t* ctx, const ls_dense_t* mat, size_t mode, const size_t* shape, size_t ndim, ls_tensor_t** out_tensor);
```

Refold a mode-`n` matricized dense matrix `M` back into an N-dimensional tensor of shape
`shape[0..ndim-1]` (exact inverse of `ls_tensor_unfold()`).

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Mode-`mode` unfolded dense matrix.
- `mode` — 0-based mode index (`0 <= mode < ndim`).
- `shape` — Target tensor shape array of length `ndim`.
- `ndim` — Tensor order `d >= 1`.
- `out_tensor` — Receives newly allocated folded tensor (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_ttm`

```c
LS_API ls_status_t ls_tensor_ttm(const ls_context_t* ctx, const ls_tensor_t* tensor, size_t mode, const ls_dense_t* mat, ls_transpose_t trans, ls_tensor_t** out_tensor);
```

Compute the Tensor-Times-Matrix (`TTM`) n-mode product `Y = X ×_{mode} op(M)`, replacing
extent `I_mode` with `nrows(op(M))` (Kolda & Bader 2009).

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Input tensor `X`.
- `mode` — 0-based mode along which to contract (`0 <= mode < ndim`).
- `mat` — Dense matrix `M` (`op(M)` has `I_mode` columns).
- `trans` — Transpose flag (`LS_NO_TRANS` uses `M`, `LS_TRANS` uses `Mᵀ`).
- `out_tensor` — Receives newly allocated contracted tensor `Y` (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_frobenius_norm`

```c
LS_API ls_status_t ls_tensor_frobenius_norm(const ls_context_t* ctx, const ls_tensor_t* tensor, double* out_norm);
```

Compute the Frobenius norm `‖X‖_F = √(∑ X_{i₁…i_d}²)` of a GPU dense tensor.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Input tensor `X`.
- `out_norm` — Receives `‖X‖_F`.

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_relative_error`

```c
LS_API ls_status_t ls_tensor_relative_error(const ls_context_t* ctx, const ls_tensor_t* a, const ls_tensor_t* b, double* out_err);
```

Compute the relative Frobenius error `‖A - B‖_F / ‖A‖_F` between two tensors of identical
shape and dtype.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Reference tensor `A`.
- `b` — Approximation tensor `B`.
- `out_err` — Receives `‖A - B‖_F / ‖A‖_F`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tensor_destroy`

```c
LS_API void        ls_tensor_destroy(ls_tensor_t* tensor);
```

Destroy a GPU dense tensor handle and release its device buffer.

**Parameters**

- `tensor` — Handle to destroy (`NULL` is a safe no-op).

### `ls_hosvd`

```c
LS_API ls_status_t ls_hosvd(const ls_context_t* ctx, const ls_tensor_t* tensor, const size_t* ranks, size_t ndim, const ls_tucker_config_t* config, ls_tucker_t** out_tucker);
```

Compute a Sequentially Truncated Higher-Order SVD (`ST-HOSVD`; Vannieuwenhoven, Vandebril
& Meerbergen 2012) producing a Tucker representation `X ≈ G ×₁ U₁ … ×_d U_d` with
orthonormal factor matrices `U_k`.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Input dense tensor `X`.
- `ranks` — Optional host array of `ndim` target multilinear ranks `[r_0, ..., r_{d-1}]` (may be `NULL` when `config->rel_tol >= 0.0` enables adaptive truncation).
- `ndim` — Length of `ranks` (must match tensor order if `ranks != NULL`).
- `config` — Optional Tucker config (`NULL` uses `ls_tucker_config_default()`).
- `out_tucker` — Receives newly allocated Tucker handle (caller frees via `ls_tucker_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tucker_hooi`

```c
LS_API ls_status_t ls_tucker_hooi(const ls_context_t* ctx, const ls_tensor_t* tensor, const size_t* ranks, size_t ndim, const ls_tucker_config_t* config, ls_tucker_t** out_tucker);
```

Compute the best multilinear rank-`(r_1, ..., r_d)` Tucker approximation via Higher-Order
Orthogonal Iteration (`HOOI`; De Lathauwer, De Moor & Vandewalle 2000), initialized by
`ST-HOSVD` and refined via alternating orthonormal mode projections.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Input dense tensor `X`.
- `ranks` — Optional host array of `ndim` target multilinear ranks.
- `ndim` — Length of `ranks`.
- `config` — Optional Tucker config (`NULL` uses `ls_tucker_config_default()`).
- `out_tucker` — Receives newly allocated Tucker handle (caller frees via `ls_tucker_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tucker_reconstruct`

```c
LS_API ls_status_t ls_tucker_reconstruct(const ls_context_t* ctx, const ls_tucker_t* tucker, ls_tensor_t** out_tensor);
```

Reconstruct the full dense tensor `X̂ = G ×₁ U₁ … ×_d U_d` from a Tucker decomposition.

**Parameters**

- `ctx` — GPU execution context.
- `tucker` — Tucker decomposition handle.
- `out_tensor` — Receives newly allocated reconstructed tensor (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_tucker_core`

```c
LS_API ls_status_t ls_tucker_core(const ls_context_t* ctx, const ls_tucker_t* tucker, ls_tensor_t** out_core);
```

Extract a copy of the Tucker core tensor `G` of shape `(r_0, ..., r_{d-1})`.

**Parameters**

- `ctx` — GPU execution context.
- `tucker` — Tucker decomposition handle.
- `out_core` — Receives newly allocated core tensor (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_tucker_factor`

```c
LS_API ls_status_t ls_tucker_factor(const ls_context_t* ctx, const ls_tucker_t* tucker, size_t mode, ls_dense_t** out_factor);
```

Extract a copy of the mode-`mode` orthonormal factor matrix `U_mode` (`I_mode × r_mode`)
from a Tucker decomposition.

**Parameters**

- `ctx` — GPU execution context.
- `tucker` — Tucker decomposition handle.
- `mode` — 0-based mode index.
- `out_factor` — Receives newly allocated dense factor matrix (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tucker_ranks`

```c
LS_API ls_status_t ls_tucker_ranks(const ls_tucker_t* tucker, size_t* out_ranks, size_t ndim);
```

Retrieve the multilinear core ranks `[r_0, ..., r_{d-1}]` of a Tucker decomposition.

**Parameters**

- `tucker` — Tucker decomposition handle.
- `out_ranks` — Pre-allocated host array of length `ndim`.
- `ndim` — Must match the tensor order.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.

### `ls_tucker_info`

```c
LS_API ls_status_t ls_tucker_info(const ls_tucker_t* tucker, size_t* out_iterations, int* out_converged, double* out_compression_ratio);
```

Query convergence diagnostics and storage compression ratio of a Tucker decomposition.

**Parameters**

- `tucker` — Tucker decomposition handle.
- `out_iterations` — Optional output receiving HOOI iterations performed (`0` for `ST-HOSVD`).
- `out_converged` — Optional output receiving `1` if converged, `0` otherwise.
- `out_compression_ratio` — Optional output receiving `numel(X) / (numel(G) + ∑ I_k r_k)`.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_tucker_destroy`

```c
LS_API void        ls_tucker_destroy(ls_tucker_t* tucker);
```

Destroy a Tucker decomposition handle and release its core and factor matrices.

**Parameters**

- `tucker` — Handle to destroy (`NULL` is a safe no-op).

### `ls_mttkrp`

```c
LS_API ls_status_t ls_mttkrp(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_dense_t* const* factors, size_t num_factors, size_t mode, ls_dense_t** out_mat);
```

Compute the Matricized Tensor Times Khatri-Rao Product (`MTTKRP`):
`M = X_(mode) (U_{d-1} ⊙ … ⊙ U_{mode+1} ⊙ U_{mode-1} ⊙ … ⊙ U_0)`,
the core computational kernel of `CP-ALS` (Kolda & Bader 2009).

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Input dense tensor `X` of order `d`.
- `factors` — Host array of `num_factors == d` factor matrices `U_k` (`I_k × R`); `factors[mode]` may be `NULL` or unused.
- `num_factors` — Must equal the tensor order `d`.
- `mode` — 0-based target mode (`0 <= mode < d`).
- `out_mat` — Receives newly allocated `I_mode × R` dense result (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_cp_als`

```c
LS_API ls_status_t ls_cp_als(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_cp_config_t* config, ls_cp_t** out_cp);
```

Compute a rank-`R` Canonical Polyadic (`CP` / `PARAFAC`) decomposition
`X ≈ ∑_{r=1}^R λ_r a_r^(0) ∘ a_r^(1) ∘ … ∘ a_r^(d-1)`
with unit-norm factor columns using Alternating Least Squares (`CP-ALS`; Kolda & Bader 2009).

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Input dense tensor `X`.
- `config` — CP-ALS configuration (specifying rank, tolerance, regularization, init).
- `out_cp` — Receives newly allocated CP decomposition handle (caller frees via `ls_cp_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_cp_reconstruct`

```c
LS_API ls_status_t ls_cp_reconstruct(const ls_context_t* ctx, const ls_cp_t* cp, ls_tensor_t** out_tensor);
```

Reconstruct the full dense tensor `X̂` from a CP decomposition handle.

**Parameters**

- `ctx` — GPU execution context.
- `cp` — CP decomposition handle.
- `out_tensor` — Receives newly allocated reconstructed tensor (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_cp_weights`

```c
LS_API ls_status_t ls_cp_weights(const ls_context_t* ctx, const ls_cp_t* cp, ls_vec_t** out_weights);
```

Extract the length-`R` vector of rank-1 component weights `λ` from a CP decomposition.

**Parameters**

- `ctx` — GPU execution context.
- `cp` — CP decomposition handle.
- `out_weights` — Receives newly allocated weight vector `λ` (caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_cp_factor`

```c
LS_API ls_status_t ls_cp_factor(const ls_context_t* ctx, const ls_cp_t* cp, size_t mode, ls_dense_t** out_factor);
```

Extract the mode-`mode` normalized factor matrix `A^(mode)` (`I_mode × R`) from a CP
decomposition.

**Parameters**

- `ctx` — GPU execution context.
- `cp` — CP decomposition handle.
- `mode` — 0-based mode index.
- `out_factor` — Receives newly allocated dense factor matrix (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_cp_info`

```c
LS_API ls_status_t ls_cp_info(const ls_cp_t* cp, size_t* out_rank, size_t* out_iterations, int* out_converged, double* out_fit);
```

Query rank, iteration count, convergence status, and fit score `1 - ‖X - X̂‖_F / ‖X‖_F`
of a CP decomposition.

**Parameters**

- `cp` — CP decomposition handle.
- `out_rank` — Optional output receiving CP rank `R` (`NULL` ignored).
- `out_iterations` — Optional output receiving ALS sweeps completed (`NULL` ignored).
- `out_converged` — Optional output receiving `1` if converged, `0` otherwise (`NULL` ignored).
- `out_fit` — Optional output receiving relative fit in `(-∞, 1]` (`NULL` ignored).

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_cp_destroy`

```c
LS_API void        ls_cp_destroy(ls_cp_t* cp);
```

Destroy a CP decomposition handle and release its weights and factor matrices.

**Parameters**

- `cp` — Handle to destroy (`NULL` is a safe no-op).

### `ls_tt_svd`

```c
LS_API ls_status_t ls_tt_svd(const ls_context_t* ctx, const ls_tensor_t* tensor, const ls_tt_config_t* config, ls_tt_t** out_tt);
```

Compute a Tensor-Train (`TT` / Matrix Product State) decomposition of an N-dimensional
dense tensor `X` using the quasi-optimal `TT-SVD` algorithm (Oseledets 2011), satisfying
`‖X - X_TT‖_F <= rel_tol * ‖X‖_F` when `max_rank == 0`.

**Parameters**

- `ctx` — GPU execution context.
- `tensor` — Input dense tensor `X`.
- `config` — Optional TT configuration (`NULL` uses default tolerance).
- `out_tt` — Receives newly allocated Tensor-Train handle (caller frees via `ls_tt_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tt_round`

```c
LS_API ls_status_t ls_tt_round(const ls_context_t* ctx, const ls_tt_t* tt, const ls_tt_config_t* config, ls_tt_t** out_tt);
```

Re-compress (round) an existing Tensor-Train `tt` to lower TT bond ranks via right-to-left
QR orthogonalization followed by left-to-right truncated SVD (Oseledets 2011, Algorithm 2),
without ever forming the full dense tensor.

**Parameters**

- `ctx` — GPU execution context.
- `tt` — Source Tensor-Train handle.
- `config` — Rounding configuration (`rel_tol` and optional `max_rank`).
- `out_tt` — Receives newly allocated rounded Tensor-Train handle (caller frees via `ls_tt_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tt_reconstruct`

```c
LS_API ls_status_t ls_tt_reconstruct(const ls_context_t* ctx, const ls_tt_t* tt, ls_tensor_t** out_tensor);
```

Reconstruct the full dense tensor from a Tensor-Train representation by contracting all
3-way TT cores sequentially.

**Parameters**

- `ctx` — GPU execution context.
- `tt` — Tensor-Train handle.
- `out_tensor` — Receives newly allocated reconstructed dense tensor (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_tt_frobenius_norm`

```c
LS_API ls_status_t ls_tt_frobenius_norm(const ls_context_t* ctx, const ls_tt_t* tt, double* out_norm);
```

Compute the exact Frobenius norm `‖X_TT‖_F` directly in Tensor-Train format in
`O(d I r³)` time without reconstructing the full tensor.

**Parameters**

- `ctx` — GPU execution context.
- `tt` — Tensor-Train handle.
- `out_norm` — Receives `‖X_TT‖_F`.

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_tt_dot`

```c
LS_API ls_status_t ls_tt_dot(const ls_context_t* ctx, const ls_tt_t* a, const ls_tt_t* b, double* out_dot);
```

Compute the exact Frobenius inner product `⟨A, B⟩_F` between two conforming Tensor-Train
tensors directly in TT format without reconstruction.

**Parameters**

- `ctx` — GPU execution context.
- `a` — First Tensor-Train handle.
- `b` — Second Tensor-Train handle (must have identical mode shape and dtype).
- `out_dot` — Receives scalar inner product `⟨A, B⟩_F`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tt_core`

```c
LS_API ls_status_t ls_tt_core(const ls_context_t* ctx, const ls_tt_t* tt, size_t mode, ls_tensor_t** out_core);
```

Extract the `mode`-th 3-way TT core tensor `G_mode` of shape `(r_mode, I_mode, r_{mode+1})`.

**Parameters**

- `ctx` — GPU execution context.
- `tt` — Tensor-Train handle.
- `mode` — 0-based core index (`0 <= mode < ndim`).
- `out_core` — Receives newly allocated 3-way `ls_tensor_t` core (caller frees via `ls_tensor_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_tt_ranks`

```c
LS_API ls_status_t ls_tt_ranks(const ls_tt_t* tt, size_t* out_ranks, size_t len);
```

Copy the `ndim + 1` TT bond ranks `[r_0, r_1, ..., r_d]` (with `r_0 = r_d = 1`) into
`out_ranks`.

**Parameters**

- `tt` — Tensor-Train handle.
- `out_ranks` — Pre-allocated host array of length `len`.
- `len` — Must equal `ndim + 1`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.

### `ls_tt_info`

```c
LS_API ls_status_t ls_tt_info(const ls_tt_t* tt, size_t* out_ndim, size_t* out_max_rank, double* out_compression_ratio);
```

Query order, maximum bond rank, and compression ratio of a Tensor-Train handle.

**Parameters**

- `tt` — Tensor-Train handle.
- `out_ndim` — Optional output receiving tensor order `d` (`NULL` ignored).
- `out_max_rank` — Optional output receiving `max_k r_k` (`NULL` ignored).
- `out_compression_ratio` — Optional output receiving `numel(X) / ∑ r_k I_k r_{k+1}` (`NULL` ignored).

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_tt_destroy`

```c
LS_API void        ls_tt_destroy(ls_tt_t* tt);
```

Destroy a Tensor-Train handle and release all its core tensors.

**Parameters**

- `tt` — Handle to destroy (`NULL` is a safe no-op).

## GPU Interpolative Decomposition (ID) & CUR Matrix Factorizations {#gpu-interpolative-decomposition-id-cur-matrix-factorizations}

### `ls_id_config_default`

```c
LS_API ls_id_config_t ls_id_config_default(size_t rank);
```

Return default Interpolative Decomposition configuration for target rank `rank`.

**Parameters**

- `rank` — Target skeleton rank `k >= 1`.

**Returns:** Default `ls_id_config_t` value.

### `ls_cur_config_default`

```c
LS_API ls_cur_config_t ls_cur_config_default(size_t rank);
```

Return default CUR decomposition configuration for column/row rank `rank`.

**Parameters**

- `rank` — Target rank `k >= 1`.

**Returns:** Default `ls_cur_config_t` value.

### `ls_interpolative_decomp`

```c
LS_API ls_status_t ls_interpolative_decomp(const ls_context_t* ctx, const ls_dense_t* a, const ls_id_config_t* config, ls_id_t** out_id);
```

Compute a Column (`A ≈ C P`) or Row (`A ≈ P R`) Interpolative Decomposition of a dense GPU
matrix `A`, preserving sparsity, non-negativity, and interpretability of actual matrix
columns/rows (Cheng et al. 2005; Martinsson, Rokhlin & Tygert 2011).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Input dense matrix `A` (`m × n`).
- `config` — ID configuration.
- `out_id` — Receives newly allocated ID handle (caller frees via `ls_id_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_id_info`

```c
LS_API ls_status_t ls_id_info(const ls_id_t* id, ls_id_side_t* out_side, size_t* out_nrows, size_t* out_ncols, size_t* out_rank, size_t* out_numerical_rank);
```

Query side, matrix dimensions, selected rank, and numerical rank of an ID handle.

**Parameters**

- `id` — ID handle.
- `out_side` — Optional output receiving `LS_ID_COLUMN` or `LS_ID_ROW` (`NULL` ignored).
- `out_nrows` — Optional output receiving original row count `m` (`NULL` ignored).
- `out_ncols` — Optional output receiving original column count `n` (`NULL` ignored).
- `out_rank` — Optional output receiving skeleton rank `k` (`NULL` ignored).
- `out_numerical_rank` — Optional output receiving detected numerical rank (`NULL` ignored).

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_id_indices`

```c
LS_API ls_status_t ls_id_indices(const ls_id_t* id, size_t* out_indices, size_t len);
```

Copy the 0-based selected skeleton column (or row) indices `J` (or `I`) into `out_indices`.

**Parameters**

- `id` — ID handle.
- `out_indices` — Pre-allocated host array of length `len`.
- `len` — Must equal the ID rank `k`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.

### `ls_id_skeleton`

```c
LS_API ls_status_t ls_id_skeleton(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);
```

Extract the skeleton matrix `C = A[:, J]` (`m × k`, column ID) or `R = A[I, :]` (`k × n`,
row ID) as a dense GPU matrix.

**Parameters**

- `ctx` — GPU execution context.
- `id` — ID handle.
- `out_mat` — Receives newly allocated skeleton matrix (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_id_interp`

```c
LS_API ls_status_t ls_id_interp(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);
```

Extract the interpolation coefficient matrix `P` (`k × n` for column ID, `m × k` for row ID).

**Parameters**

- `ctx` — GPU execution context.
- `id` — ID handle.
- `out_mat` — Receives newly allocated interpolation matrix (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_id_reconstruct`

```c
LS_API ls_status_t ls_id_reconstruct(const ls_context_t* ctx, const ls_id_t* id, ls_dense_t** out_mat);
```

Reconstruct the full dense approximation `Â = C P` (column ID) or `Â = P R` (row ID).

**Parameters**

- `ctx` — GPU execution context.
- `id` — ID handle.
- `out_mat` — Receives newly allocated `m × n` dense matrix (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_id_apply`

```c
LS_API ls_status_t ls_id_apply(const ls_context_t* ctx, const ls_id_t* id, const ls_vec_t* x, ls_vec_t* y);
```

Apply the factored ID approximation to a vector `y ← Â x` in `O((m + n) k)` time without
forming `Â`.

**Parameters**

- `ctx` — GPU execution context.
- `id` — ID handle.
- `x` — Input vector of length `n`.
- `y` — Pre-allocated output vector of length `m`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_id_apply_transpose`

```c
LS_API ls_status_t ls_id_apply_transpose(const ls_context_t* ctx, const ls_id_t* id, const ls_vec_t* x, ls_vec_t* y);
```

Apply the transposed ID approximation to a vector `y ← Âᵀ x` in `O((m + n) k)` time.

**Parameters**

- `ctx` — GPU execution context.
- `id` — ID handle.
- `x` — Input vector of length `m`.
- `y` — Pre-allocated output vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_id_destroy`

```c
LS_API void        ls_id_destroy(ls_id_t* id);
```

Destroy an Interpolative Decomposition handle and release its GPU buffers.

**Parameters**

- `id` — Handle to destroy (`NULL` is a safe no-op).

### `ls_cur_decomp`

```c
LS_API ls_status_t ls_cur_decomp(const ls_context_t* ctx, const ls_dense_t* a, const ls_cur_config_t* config, ls_cur_t** out_cur);
```

Compute a CUR matrix factorization `A ≈ C U R` of a dense GPU matrix `A`, where
`C = A[:, J]` (`m × k_c`), `R = A[I, :]` (`k_r × n`), and `U` (`k_c × k_r`) is the core
matrix (Mahoney & Drineas 2009; Sorensen & Embree 2016).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Input dense matrix `A` (`m × n`).
- `config` — CUR configuration.
- `out_cur` — Receives newly allocated CUR handle (caller frees via `ls_cur_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_cur_info`

```c
LS_API ls_status_t ls_cur_info(const ls_cur_t* cur, size_t* out_nrows, size_t* out_ncols, size_t* out_col_rank, size_t* out_row_rank);
```

Query matrix dimensions and selected column/row ranks of a CUR handle.

**Parameters**

- `cur` — CUR handle.
- `out_nrows` — Optional output receiving row count `m` (`NULL` ignored).
- `out_ncols` — Optional output receiving column count `n` (`NULL` ignored).
- `out_col_rank` — Optional output receiving selected column count `k_c` (`NULL` ignored).
- `out_row_rank` — Optional output receiving selected row count `k_r` (`NULL` ignored).

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_cur_col_indices`

```c
LS_API ls_status_t ls_cur_col_indices(const ls_cur_t* cur, size_t* out_indices, size_t len);
```

Copy the 0-based selected column indices `J` of length `k_c` into `out_indices`.

**Parameters**

- `cur` — CUR handle.
- `out_indices` — Pre-allocated host array of length `len`.
- `len` — Must equal `k_c`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.

### `ls_cur_row_indices`

```c
LS_API ls_status_t ls_cur_row_indices(const ls_cur_t* cur, size_t* out_indices, size_t len);
```

Copy the 0-based selected row indices `I` of length `k_r` into `out_indices`.

**Parameters**

- `cur` — CUR handle.
- `out_indices` — Pre-allocated host array of length `len`.
- `len` — Must equal `k_r`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DIMENSION_MISMATCH`.

### `ls_cur_c`

```c
LS_API ls_status_t ls_cur_c(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_c);
```

Extract the column skeleton matrix `C = A[:, J]` (`m × k_c`).

**Parameters**

- `ctx` — GPU execution context.
- `cur` — CUR handle.
- `out_c` — Receives newly allocated dense matrix `C` (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_cur_u`

```c
LS_API ls_status_t ls_cur_u(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_u);
```

Extract the core linking matrix `U` (`k_c × k_r`).

**Parameters**

- `ctx` — GPU execution context.
- `cur` — CUR handle.
- `out_u` — Receives newly allocated dense matrix `U` (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_cur_r`

```c
LS_API ls_status_t ls_cur_r(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_r);
```

Extract the row skeleton matrix `R = A[I, :]` (`k_r × n`).

**Parameters**

- `ctx` — GPU execution context.
- `cur` — CUR handle.
- `out_r` — Receives newly allocated dense matrix `R` (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_cur_reconstruct`

```c
LS_API ls_status_t ls_cur_reconstruct(const ls_context_t* ctx, const ls_cur_t* cur, ls_dense_t** out_mat);
```

Reconstruct the full dense approximation `Â = C U R` (`m × n`).

**Parameters**

- `ctx` — GPU execution context.
- `cur` — CUR handle.
- `out_mat` — Receives newly allocated dense matrix `Â` (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_cur_apply`

```c
LS_API ls_status_t ls_cur_apply(const ls_context_t* ctx, const ls_cur_t* cur, const ls_vec_t* x, ls_vec_t* y);
```

Apply the factored CUR approximation `y ← C (U (R x))` in `O(m k_c + k_c k_r + k_r n)` time.

**Parameters**

- `ctx` — GPU execution context.
- `cur` — CUR handle.
- `x` — Input vector of length `n`.
- `y` — Pre-allocated output vector of length `m`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_cur_apply_transpose`

```c
LS_API ls_status_t ls_cur_apply_transpose(const ls_context_t* ctx, const ls_cur_t* cur, const ls_vec_t* x, ls_vec_t* y);
```

Apply the transposed CUR approximation `y ← Rᵀ (Uᵀ (Cᵀ x))`.

**Parameters**

- `ctx` — GPU execution context.
- `cur` — CUR handle.
- `x` — Input vector of length `m`.
- `y` — Pre-allocated output vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_cur_destroy`

```c
LS_API void        ls_cur_destroy(ls_cur_t* cur);
```

Destroy a CUR decomposition handle and release its GPU buffers.

**Parameters**

- `cur` — Handle to destroy (`NULL` is a safe no-op).

## GPU Stochastic Trace & Diagonal Estimation (Hutch++ / SLQ / XTrace / XDiag) {#gpu-stochastic-trace-diagonal-estimation-hutch-slq-xtrace-xdiag}

### `ls_hutchpp_config_default`

```c
LS_API ls_hutchpp_config_t ls_hutchpp_config_default(size_t total_matvecs);
```

Return default `Hutch++` configuration partitioning a budget of `total_matvecs` optimally
between sketch basis construction and residual Hutchinson probes (`s ≈ m/3`, `g ≈ m/3`).

**Parameters**

- `total_matvecs` — Target total matrix-vector product budget.

**Returns:** Default `ls_hutchpp_config_t` value.

### `ls_matfun_trace_config_default`

```c
LS_API ls_matfun_trace_config_t ls_matfun_trace_config_default(size_t sketch_dim, size_t num_probes, size_t lanczos_steps);
```

Return default matrix-function trace (`Hutch++` + `SLQ`) configuration.

**Parameters**

- `sketch_dim` — Low-rank subspace sketch dimension `s`.
- `num_probes` — Number of residual SLQ probes `g`.
- `lanczos_steps` — Lanczos quadrature order per probe.

**Returns:** Default `ls_matfun_trace_config_t` value.

### `ls_xtrace_config_default`

```c
LS_API ls_xtrace_config_t ls_xtrace_config_default(size_t num_samples);
```

Return default `XTrace` configuration using spherical probes (`LS_PROBE_SPHERE`).

**Parameters**

- `num_samples` — Number of test vectors `m`.

**Returns:** Default `ls_xtrace_config_t` value for `XTrace`.

### `ls_xdiag_config_default`

```c
LS_API ls_xtrace_config_t ls_xdiag_config_default(size_t num_samples);
```

Return default `XDiag` configuration using Rademacher probes (`LS_PROBE_RADEMACHER`).

**Parameters**

- `num_samples` — Number of test vectors `m`.

**Returns:** Default `ls_xtrace_config_t` value for `XDiag`.

### `ls_hutchpp_trace_csr`

```c
LS_API ls_status_t ls_hutchpp_trace_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);
```

Estimate `tr(A)` of a square CSR matrix `A` using the variance-reduced `Hutch++` algorithm
(Meyer, Musco, Musco & Woodruff 2021).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A` (`n × n`).
- `config` — `Hutch++` configuration.
- `out_result` — Output struct populated with trace estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hutchpp_trace_dense`

```c
LS_API ls_status_t ls_hutchpp_trace_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);
```

Estimate `tr(A)` of a square dense matrix `A` using `Hutch++`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square dense matrix `A` (`n × n`).
- `config` — `Hutch++` configuration.
- `out_result` — Output struct populated with trace estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hutchpp_trace_op`

```c
LS_API ls_status_t ls_hutchpp_trace_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_hutchpp_config_t* config, ls_trace_result_t* out_result);
```

Estimate `tr(A)` of an implicit matrix-free linear operator `A` using `Hutch++`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Operator dimension `n`.
- `apply_fn` — Callback evaluating `y = A x`.
- `user_data` — Opaque context forwarded to `apply_fn`.
- `config` — `Hutch++` configuration.
- `out_result` — Output struct populated with trace estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hutchpp_trace_fun_csr`

```c
LS_API ls_status_t ls_hutchpp_trace_fun_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_matfun_kind_t func_kind, double param, const ls_matfun_trace_config_t* config, ls_trace_result_t* out_result);
```

Estimate `tr(f(A))` for a symmetric sparse CSR matrix `A` using `Hutch++` combined with
Stochastic Lanczos Quadrature (`SLQ`; Ubaru, Chen & Saad 2017; Persson et al. 2022).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric CSR matrix `A` (must be SPD for `LOG`, `SQRT`, `POW`, `ENTROPY`).
- `func_kind` — Matrix function selector (`LS_MATFUN_*`).
- `param` — Function parameter (`t` for `EXP`, shift `σ` for `INV`, exponent `p` for `POW`; ignored for `LOG`, `SQRT`, `ENTROPY`).
- `config` — `Hutch++` + `SLQ` configuration.
- `out_result` — Output struct populated with `tr(f(A))` estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hutchpp_trace_fun_dense`

```c
LS_API ls_status_t ls_hutchpp_trace_fun_dense(const ls_context_t* ctx, const ls_dense_t* a, ls_matfun_kind_t func_kind, double param, const ls_matfun_trace_config_t* config, ls_trace_result_t* out_result);
```

Estimate `tr(f(A))` for a symmetric dense matrix `A` using `Hutch++` + `SLQ`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric dense matrix `A`.
- `func_kind` — Matrix function selector (`LS_MATFUN_*`).
- `param` — Function parameter (used by `EXP`, `INV`, `POW`).
- `config` — `Hutch++` + `SLQ` configuration.
- `out_result` — Output struct populated with `tr(f(A))` estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hutchpp_trace_expmv_csr`

```c
LS_API ls_status_t ls_hutchpp_trace_expmv_csr(const ls_context_t* ctx, const ls_csr_t* a, double t, int symmetric, const ls_expmv_config_t* expmv_config, const ls_hutchpp_config_t* hutchpp_config, ls_trace_result_t* out_result);
```

Estimate `tr(exp(t A))` for a general or symmetric sparse CSR matrix `A` by wrapping
Expokit `expmv` actions inside `Hutch++` (supports non-symmetric `A` when `symmetric == 0`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `t` — Scalar exponent multiplier `t`.
- `symmetric` — Non-zero if `A = Aᵀ` (uses Lanczos `expmv`), zero for general Arnoldi `expmv`.
- `expmv_config` — Optional `expmv` config (`NULL` uses `ls_expmv_config_default()`).
- `hutchpp_config` — `Hutch++` sketch/probe configuration.
- `out_result` — Output struct populated with `tr(exp(t A))` estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hutchpp_trace_expmv_dense`

```c
LS_API ls_status_t ls_hutchpp_trace_expmv_dense(const ls_context_t* ctx, const ls_dense_t* a, double t, int symmetric, const ls_expmv_config_t* expmv_config, const ls_hutchpp_config_t* hutchpp_config, ls_trace_result_t* out_result);
```

Estimate `tr(exp(t A))` for a general or symmetric dense matrix `A` via `Hutch++` + `expmv`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square dense matrix `A`.
- `t` — Scalar exponent multiplier `t`.
- `symmetric` — Non-zero if `A = Aᵀ`, zero for general `A`.
- `expmv_config` — Optional `expmv` config (`NULL` uses `ls_expmv_config_default()`).
- `hutchpp_config` — `Hutch++` sketch/probe configuration.
- `out_result` — Output struct populated with `tr(exp(t A))` estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_xtrace_csr`

```c
LS_API ls_status_t ls_xtrace_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);
```

Estimate `tr(A)` of a square CSR matrix `A` using the exchangeability-based `XTrace`
estimator (Epperly, Tropp & Webber 2024), achieving strictly lower variance than `Hutch++`
at the same matvec budget via leave-one-out subspace deflation.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `config` — `XTrace` configuration.
- `out_result` — Output struct populated with trace estimate and empirical standard error.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_xtrace_dense`

```c
LS_API ls_status_t ls_xtrace_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);
```

Estimate `tr(A)` of a square dense matrix `A` using `XTrace` (Epperly, Tropp & Webber 2024).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square dense matrix `A`.
- `config` — `XTrace` configuration.
- `out_result` — Output struct populated with trace estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_xtrace_op`

```c
LS_API ls_status_t ls_xtrace_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_xtrace_config_t* config, ls_trace_result_t* out_result);
```

Estimate `tr(A)` of an implicit matrix-free operator `A` using `XTrace`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Operator dimension `n`.
- `apply_fn` — Callback evaluating `y = A x`.
- `user_data` — Opaque context forwarded to `apply_fn`.
- `config` — `XTrace` configuration.
- `out_result` — Output struct populated with trace estimate and standard error.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_xtrace_diag_csr`

```c
LS_API ls_status_t ls_xtrace_diag_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
```

Simultaneously estimate `diag(A)` (with entrywise standard errors) and `tr(A)` for a
symmetric CSR matrix `A` using `XDiag` (Epperly, Tropp & Webber 2024).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric CSR matrix `A`.
- `config` — `XDiag` configuration (typically from `ls_xdiag_config_default()`).
- `out_result` — Optional output receiving trace summary (`NULL` ignored).
- `out_diag` — Receives newly allocated vector estimating `diag(A)` (caller frees via `ls_vec_destroy()`).
- `out_diag_se` — Optional output receiving entrywise standard-error vector (`NULL` skips; caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_xtrace_diag_dense`

```c
LS_API ls_status_t ls_xtrace_diag_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
```

Simultaneously estimate `diag(A)` and `tr(A)` for a symmetric dense matrix `A` using `XDiag`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric dense matrix `A`.
- `config` — `XDiag` configuration.
- `out_result` — Optional output receiving trace summary (`NULL` ignored).
- `out_diag` — Receives newly allocated diagonal estimate vector (caller frees via `ls_vec_destroy()`).
- `out_diag_se` — Optional output receiving entrywise standard errors (`NULL` skips; caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_xtrace_diag_op`

```c
LS_API ls_status_t ls_xtrace_diag_op(const ls_context_t* ctx, ls_dtype_t dtype, size_t n, ls_apply_fn apply_fn, void* user_data, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
```

Simultaneously estimate `diag(A)` and `tr(A)` for an implicit symmetric matrix-free
operator `A` using `XDiag`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Operator dimension `n`.
- `apply_fn` — Callback evaluating `y = A x` for symmetric `A`.
- `user_data` — Opaque context forwarded to `apply_fn`.
- `config` — `XDiag` configuration.
- `out_result` — Optional output receiving trace summary (`NULL` ignored).
- `out_diag` — Receives newly allocated diagonal estimate vector (caller frees via `ls_vec_destroy()`).
- `out_diag_se` — Optional output receiving entrywise standard errors (`NULL` skips; caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_xtrace_diag_nonsym_dense`

```c
LS_API ls_status_t ls_xtrace_diag_nonsym_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
```

Estimate `diag(A)` and `tr(A)` for a general non-symmetric dense matrix `A` using
two-sided `XDiag` (applying both `A` and `Aᵀ`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square non-symmetric dense matrix `A`.
- `config` — `XDiag` configuration.
- `out_result` — Optional output receiving trace summary (`NULL` ignored).
- `out_diag` — Receives newly allocated diagonal estimate vector (caller frees via `ls_vec_destroy()`).
- `out_diag_se` — Optional output receiving entrywise standard errors (`NULL` skips; caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_xtrace_diag_nonsym_csr`

```c
LS_API ls_status_t ls_xtrace_diag_nonsym_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_xtrace_config_t* config, ls_trace_result_t* out_result, ls_vec_t** out_diag, ls_vec_t** out_diag_se);
```

Estimate `diag(A)` and `tr(A)` for a general non-symmetric sparse CSR matrix `A` using
two-sided `XDiag` (applying both `A` and `Aᵀ`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square non-symmetric CSR matrix `A`.
- `config` — `XDiag` configuration.
- `out_result` — Optional output receiving trace summary (`NULL` ignored).
- `out_diag` — Receives newly allocated diagonal estimate vector (caller frees via `ls_vec_destroy()`).
- `out_diag_se` — Optional output receiving entrywise standard errors (`NULL` skips; caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

## Multi-GPU & Distributed Linear Algebra (cuDSS MG / cuSPARSE Mg Parity) {#multi-gpu-distributed-linear-algebra-cudss-mg-cusparse-mg-parity}

### `ls_cuda_device_count`

```c
LS_API ls_status_t ls_cuda_device_count(size_t* out_count);
```

Query the number of CUDA-capable GPUs visible to the current process.

**Parameters**

- `out_count` — Receives the CUDA device count (`0` if CUDA is unavailable or unbuilt).

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_mpi_is_available`

```c
LS_API int         ls_mpi_is_available(void);
```

Query whether this build of `libresparse` was compiled with MPI distributed-memory support.

**Returns:** `1` if MPI support is enabled, `0` otherwise.

### `ls_mg_context_create_cuda`

```c
LS_API ls_status_t ls_mg_context_create_cuda(
    const size_t*     ordinals,
    size_t            num_devices,
    ls_mg_context_t** out_ctx
);
```

Create a multi-GPU context targeting a specific list of CUDA device ordinals,
automatically enabling peer-to-peer (`P2P` / NVLink) access where supported.

**Parameters**

- `ordinals` — Host array of `num_devices` CUDA GPU ordinals (e.g., `{0, 1, 2, 3}`).
- `num_devices` — Number of GPUs (`>= 1`).
- `out_ctx` — Receives newly allocated multi-GPU context handle (caller frees via `ls_mg_context_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_context_create_all_cuda`

```c
LS_API ls_status_t ls_mg_context_create_all_cuda(ls_mg_context_t** out_ctx);
```

Create a multi-GPU context spanning all visible CUDA GPUs in the node.

**Parameters**

- `out_ctx` — Receives newly allocated multi-GPU context handle (caller frees via `ls_mg_context_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_context_create_hip`

```c
LS_API ls_status_t ls_mg_context_create_hip(
    const size_t*     ordinals,
    size_t            num_devices,
    ls_mg_context_t** out_ctx
);
```

Create a multi-GPU AMD HIP / ROCm context spanning the specified HIP device ordinals.

**Parameters**

- `ordinals` — Array of `num_devices` 0-based AMD HIP device ordinals.
- `num_devices` — Number of GPUs (`>= 1`).
- `out_ctx` — Receives newly allocated multi-GPU context handle (caller frees via `ls_mg_context_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_BACKEND_UNAVAILABLE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_context_create_wgpu`

```c
LS_API ls_status_t ls_mg_context_create_wgpu(size_t num_devices, ls_mg_context_t** out_ctx);
```

Create a multi-GPU / multi-partition context backed by `num_devices` WebGPU device
partitions.

**Parameters**

- `num_devices` — Number of logical GPU partitions (`>= 1`).
- `out_ctx` — Receives newly allocated multi-GPU context handle (caller frees via `ls_mg_context_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_context_create_auto`

```c
LS_API ls_status_t ls_mg_context_create_auto(size_t num_devices, ls_mg_context_t** out_ctx);
```

Create a multi-GPU context with automatic backend selection (preferring CUDA when
available, falling back to WebGPU).

**Parameters**

- `num_devices` — Requested number of devices (`0` uses all available devices).
- `out_ctx` — Receives newly allocated multi-GPU context handle (caller frees via `ls_mg_context_destroy()`).

**Returns:** `LS_OK` on success or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_context_num_devices`

```c
LS_API size_t      ls_mg_context_num_devices(const ls_mg_context_t* ctx);
```

Query the number of devices managed by a multi-GPU context.

**Parameters**

- `ctx` — Multi-GPU context handle (`NULL` returns `0`).

**Returns:** Number of devices in `ctx`.

### `ls_mg_context_cuda_p2p_enabled`

```c
LS_API int         ls_mg_context_cuda_p2p_enabled(const ls_mg_context_t* ctx);
```

Query whether CUDA peer-to-peer (`P2P` / NVLink) transfers are active between GPUs in `ctx`.

**Parameters**

- `ctx` — Multi-GPU context handle (`NULL` returns `0`).

**Returns:** `1` if CUDA P2P is enabled, `0` otherwise.

### `ls_mg_context_destroy`

```c
LS_API void        ls_mg_context_destroy(ls_mg_context_t* ctx);
```

Destroy a multi-GPU context and release all device resources.

**Parameters**

- `ctx` — Handle to destroy (`NULL` is a safe no-op).

### `ls_mg_sparse_cholesky_analyze`

```c
LS_API ls_status_t ls_mg_sparse_cholesky_analyze(
    const ls_mg_context_t*    mg_ctx,
    ls_dtype_t                dtype,
    size_t                    n,
    const int32_t*            row_ptr,
    const int32_t*            col_idx,
    ls_ordering_t             ordering,
    ls_mg_sparse_cholesky_t** out_solver
);
```

Perform multi-GPU nested-dissection symbolic analysis for sparse Cholesky factorization
`P A Pᵀ = L Lᵀ`, partitioning independent subtrees across the GPUs in `mg_ctx` and
identifying the top-level Schur separator (cuDSS MG parity).

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Matrix dimension `n`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_idx` — Host CSR column-index array of length `row_ptr[n]`.
- `ordering` — Fill-reducing ordering strategy for local subdomains.
- `out_solver` — Receives newly allocated multi-GPU Cholesky solver handle (caller frees via `ls_mg_sparse_cholesky_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_cholesky_factorize`

```c
LS_API ls_status_t ls_mg_sparse_cholesky_factorize(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    size_t                   nnz,
    const void*              values
);
```

Numerically factorize `A` across all GPUs in `mg_ctx` using the analyzed multi-GPU
Cholesky plan.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Analyzed multi-GPU Cholesky handle.
- `nnz` — Number of stored nonzeros matching the analyzed CSR structure.
- `values` — Host array of `nnz` numerical values (`const float*` for `LS_DTYPE_F32`, `const double*` for `LS_DTYPE_F64`).

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_cholesky_solve`

```c
LS_API ls_status_t ls_mg_sparse_cholesky_solve(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    const void*              b,
    void*                    x
);
```

Solve `A x = b` for a single right-hand side using a factorized multi-GPU sparse Cholesky
solver.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Factorized multi-GPU Cholesky handle.
- `b` — Host array of `n` right-hand side entries (`const float*` or `const double*` matching the solver's `dtype`).
- `x` — Pre-allocated host array of `n` entries receiving the solution `x` (`float*` or `double*` matching `dtype`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_cholesky_solve_mat`

```c
LS_API ls_status_t ls_mg_sparse_cholesky_solve_mat(
    const ls_mg_context_t*   mg_ctx,
    ls_mg_sparse_cholesky_t* solver,
    size_t                   nrhs,
    const void*              b,
    void*                    x
);
```

Solve `A X = B` for `nrhs` dense column-major right-hand sides using a factorized
multi-GPU sparse Cholesky solver.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Factorized multi-GPU Cholesky handle.
- `nrhs` — Number of right-hand side columns (`>= 1`).
- `b` — Host column-major array of `n * nrhs` RHS entries (`const float*` or `const double*`).
- `x` — Pre-allocated host column-major array of `n * nrhs` entries receiving `X`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_cholesky_separator_size`

```c
LS_API size_t ls_mg_sparse_cholesky_separator_size(const ls_mg_sparse_cholesky_t* solver);
```

Query the size (number of DOFs) of the top-level nested-dissection Schur separator in an
analyzed multi-GPU sparse Cholesky solver.

**Parameters**

- `solver` — Multi-GPU Cholesky handle (`NULL` returns `0`).

**Returns:** Number of separator degrees of freedom.

### `ls_mg_sparse_cholesky_destroy`

```c
LS_API void   ls_mg_sparse_cholesky_destroy(ls_mg_sparse_cholesky_t* solver);
```

Destroy a multi-GPU sparse Cholesky solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_mg_sparse_ldlt_analyze`

```c
LS_API ls_status_t ls_mg_sparse_ldlt_analyze(
    const ls_mg_context_t* mg_ctx,
    ls_dtype_t             dtype,
    size_t                 n,
    const int32_t*         row_ptr,
    const int32_t*         col_idx,
    ls_ordering_t          ordering,
    const ls_ldlt_config_t* config,
    ls_mg_sparse_ldlt_t**  out_solver
);
```

Perform multi-GPU nested-dissection symbolic analysis for symmetric indefinite sparse
`L D Lᵀ` factorization across all GPUs in `mg_ctx`.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Matrix dimension `n`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_idx` — Host CSR column-index array of length `row_ptr[n]`.
- `ordering` — Fill-reducing ordering strategy for local subdomains.
- `config` — Optional `LDLᵀ` config (`NULL` uses `ls_ldlt_config_default()`).
- `out_solver` — Receives newly allocated multi-GPU `LDLᵀ` solver handle (caller frees via `ls_mg_sparse_ldlt_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_ldlt_factorize`

```c
LS_API ls_status_t ls_mg_sparse_ldlt_factorize(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    size_t                 nnz,
    const void*            values
);
```

Numerically factorize a symmetric indefinite matrix `A` across all GPUs in `mg_ctx` and
accumulate exact global inertia across subdomains and the Schur separator.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Analyzed multi-GPU `LDLᵀ` handle.
- `nnz` — Number of stored nonzeros.
- `values` — Host array of `nnz` values (`const float*` or `const double*` matching `dtype`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_ldlt_solve`

```c
LS_API ls_status_t ls_mg_sparse_ldlt_solve(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    const void*            b,
    void*                  x
);
```

Solve `A x = b` for a single right-hand side using a factorized multi-GPU `L D Lᵀ` solver.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Factorized multi-GPU `LDLᵀ` handle.
- `b` — Host array of `n` RHS entries (`const float*` or `const double*` matching `dtype`).
- `x` — Pre-allocated host array of `n` entries receiving solution `x`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_ldlt_solve_mat`

```c
LS_API ls_status_t ls_mg_sparse_ldlt_solve_mat(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_ldlt_t*   solver,
    size_t                 nrhs,
    const void*            b,
    void*                  x
);
```

Solve `A X = B` for `nrhs` dense column-major right-hand sides using a factorized
multi-GPU `L D Lᵀ` solver.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Factorized multi-GPU `LDLᵀ` handle.
- `nrhs` — Number of right-hand side columns (`>= 1`).
- `b` — Host column-major array of `n * nrhs` RHS entries (`const float*` or `const double*`).
- `x` — Pre-allocated host column-major array of `n * nrhs` entries receiving `X`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_ldlt_inertia`

```c
LS_API ls_status_t ls_mg_sparse_ldlt_inertia(
    const ls_mg_sparse_ldlt_t* solver,
    ls_inertia_t*              out_inertia
);
```

Retrieve the exact global matrix inertia `(n_pos, n_neg, n_zero)` summed across all
subdomain blocks and the separator of a factorized multi-GPU `L D Lᵀ` solver.

**Parameters**

- `solver` — Factorized multi-GPU `LDLᵀ` handle.
- `out_inertia` — Output struct receiving global inertia.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_INVALID_ARGUMENT`.

### `ls_mg_sparse_ldlt_destroy`

```c
LS_API void ls_mg_sparse_ldlt_destroy(ls_mg_sparse_ldlt_t* solver);
```

Destroy a multi-GPU sparse `L D Lᵀ` solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_mg_sparse_lu_analyze`

```c
LS_API ls_status_t ls_mg_sparse_lu_analyze(
    const ls_mg_context_t*      mg_ctx,
    ls_dtype_t                  dtype,
    size_t                      n,
    const int32_t*              row_ptr,
    const int32_t*              col_idx,
    const ls_sparse_lu_config_t* config,
    ls_mg_sparse_lu_t**         out_solver
);
```

Perform multi-GPU symbolic analysis for general nonsymmetric sparse LU factorization
across all GPUs in `mg_ctx`.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Matrix dimension `n`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_idx` — Host CSR column-index array of length `row_ptr[n]`.
- `config` — Optional sparse LU config (`NULL` uses `ls_sparse_lu_config_default()`).
- `out_solver` — Receives newly allocated multi-GPU LU solver handle (caller frees via `ls_mg_sparse_lu_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_lu_factorize`

```c
LS_API ls_status_t ls_mg_sparse_lu_factorize(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    size_t                 nnz,
    const void*            values
);
```

Numerically factorize a general nonsymmetric sparse matrix `A` across all GPUs in `mg_ctx`.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Analyzed multi-GPU LU handle.
- `nnz` — Number of stored nonzeros.
- `values` — Host array of `nnz` values (`const float*` or `const double*` matching `dtype`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_lu_solve`

```c
LS_API ls_status_t ls_mg_sparse_lu_solve(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    const void*            b,
    void*                  x
);
```

Solve `A x = b` for a single right-hand side using a factorized multi-GPU sparse LU solver.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Factorized multi-GPU LU handle.
- `b` — Host array of `n` RHS entries (`const float*` or `const double*` matching `dtype`).
- `x` — Pre-allocated host array of `n` entries receiving solution `x`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_lu_solve_mat_op`

```c
LS_API ls_status_t ls_mg_sparse_lu_solve_mat_op(
    const ls_mg_context_t* mg_ctx,
    ls_mg_sparse_lu_t*     solver,
    ls_transpose_t         trans,
    size_t                 nrhs,
    const void*            b,
    void*                  x
);
```

Solve `op(A) X = B` (`A X = B` or `Aᵀ X = B`) for `nrhs` dense column-major right-hand
sides using a factorized multi-GPU sparse LU solver.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `solver` — Factorized multi-GPU LU handle.
- `trans` — Transpose flag (`LS_NO_TRANS` or `LS_TRANS`).
- `nrhs` — Number of right-hand side columns (`>= 1`).
- `b` — Host column-major array of `n * nrhs` RHS entries (`const float*` or `const double*`).
- `x` — Pre-allocated host column-major array of `n * nrhs` entries receiving `X`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_sparse_lu_destroy`

```c
LS_API void ls_mg_sparse_lu_destroy(ls_mg_sparse_lu_t* solver);
```

Destroy a multi-GPU sparse LU solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_mg_csr_spmv`

```c
LS_API ls_status_t ls_mg_csr_spmv(
    const ls_mg_context_t* mg_ctx,
    ls_dtype_t             dtype,
    size_t                 n,
    const int32_t*         row_ptr,
    const int32_t*         col_idx,
    const void*            values,
    double                 alpha,
    const void*            x,
    double                 beta,
    void*                  y
);
```

Compute a row-partitioned multi-GPU sparse matrix-vector product `y ← α A x + β y`
across all devices in `mg_ctx` (cuSPARSE Mg parity).

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Square matrix dimension `n`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_idx` — Host CSR column-index array of length `row_ptr[n]`.
- `values` — Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
- `alpha` — Scalar multiplier `α`.
- `x` — Host input vector of length `n` (`const float*` or `const double*`).
- `beta` — Scalar multiplier `β`.
- `y` — Host input/output vector of length `n` (`float*` or `double*`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_csr_spmm`

```c
LS_API ls_status_t ls_mg_csr_spmm(
    const ls_mg_context_t* mg_ctx,
    ls_dtype_t             dtype,
    size_t                 n,
    size_t                 nrhs,
    const int32_t*         row_ptr,
    const int32_t*         col_idx,
    const void*            values,
    double                 alpha,
    const void*            b,
    double                 beta,
    void*                  c_out
);
```

Compute a row-partitioned multi-GPU sparse matrix-dense matrix product `C ← α A B + β C`
across all devices in `mg_ctx`.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Square matrix dimension `n`.
- `nrhs` — Number of columns in dense matrices `B` and `C`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_idx` — Host CSR column-index array of length `row_ptr[n]`.
- `values` — Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
- `alpha` — Scalar multiplier `α`.
- `b` — Host column-major dense input `B` (`n * nrhs` elements, matching `dtype`).
- `beta` — Scalar multiplier `β`.
- `c_out` — Host column-major dense input/output `C` (`n * nrhs` elements, matching `dtype`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_pcg_solve`

```c
LS_API ls_status_t ls_mg_pcg_solve(
    const ls_mg_context_t*     mg_ctx,
    ls_dtype_t                 dtype,
    ls_dist_precond_t          precond_kind,
    size_t                     n,
    const int32_t*             row_ptr,
    const int32_t*             col_idx,
    const void*                values,
    const void*                b,
    void*                      x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*         out_report
);
```

Solve a distributed SPD sparse system `A x = b` across all GPUs in `mg_ctx` using
Multi-GPU Preconditioned Conjugate Gradient (`PCG`) with halo exchanges and a distributed
preconditioner (`LS_DIST_PRECOND_*`).

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `precond_kind` — Distributed preconditioner choice (`LS_DIST_PRECOND_*`).
- `n` — Matrix dimension `n`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_idx` — Host CSR column-index array of length `row_ptr[n]`.
- `values` — Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
- `b` — Host RHS vector of length `n` (`const float*` or `const double*`).
- `x` — Host initial guess on entry, overwritten with solution `x` on exit.
- `config` — Optional iterative config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_gmres_solve`

```c
LS_API ls_status_t ls_mg_gmres_solve(
    const ls_mg_context_t* mg_ctx,
    ls_dtype_t             dtype,
    ls_dist_precond_t      precond_kind,
    size_t                 n,
    const int32_t*         row_ptr,
    const int32_t*         col_idx,
    const void*            values,
    const void*            b,
    void*                  x,
    const ls_gmres_config_t* config,
    ls_solve_report_t*     out_report
);
```

Solve a general nonsymmetric sparse system `A x = b` across all GPUs in `mg_ctx` using
Multi-GPU restarted right-preconditioned `GMRES(m)`.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `precond_kind` — Distributed preconditioner choice (`LS_DIST_PRECOND_*`).
- `n` — Matrix dimension `n`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_idx` — Host CSR column-index array of length `row_ptr[n]`.
- `values` — Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
- `b` — Host RHS vector of length `n` (`const float*` or `const double*`).
- `x` — Host initial guess on entry, overwritten with solution `x` on exit.
- `config` — Optional GMRES config (`NULL` uses `ls_gmres_config_default()`).
- `out_report` — Optional convergence report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mg_bicgstab_solve`

```c
LS_API ls_status_t ls_mg_bicgstab_solve(
    const ls_mg_context_t*     mg_ctx,
    ls_dtype_t                 dtype,
    ls_dist_precond_t          precond_kind,
    size_t                     n,
    const int32_t*             row_ptr,
    const int32_t*             col_idx,
    const void*                values,
    const void*                b,
    void*                      x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*         out_report
);
```

Solve a general nonsymmetric sparse system `A x = b` across all GPUs in `mg_ctx` using
Multi-GPU preconditioned `BiCGSTAB`.

**Parameters**

- `mg_ctx` — Multi-GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `precond_kind` — Distributed preconditioner choice (`LS_DIST_PRECOND_*`).
- `n` — Matrix dimension `n`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_idx` — Host CSR column-index array of length `row_ptr[n]`.
- `values` — Host array of `row_ptr[n]` nonzero values (`const float*` or `const double*`).
- `b` — Host RHS vector of length `n` (`const float*` or `const double*`).
- `x` — Host initial guess on entry, overwritten with solution `x` on exit.
- `config` — Optional iterative config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.
