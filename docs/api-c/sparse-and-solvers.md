---
outline: [2, 3]
---

# Sparse Formats, Direct, Banded & Krylov Solvers (C / C++)

CSR, BSR, SELL-C-σ, and Blocked-ELL sparse formats; SpBLAS; sparse multifrontal direct solvers (Cholesky, LDLᵀ, LU, QR); banded direct solvers; GPU preconditioners (AMG, Schwarz, ILU/IC, SPAI, Jacobi); and iterative Krylov solvers. (**243** functions.)

## Sections on This Page

- [Sparse CSR Matrix (`ls_csr_*`, 0-based `int32_t` indices)](#sparse-csr-matrix-ls-csr-0-based-int32-t-indices) (22 functions)
- [Sparse Direct Solvers (`SparseCholesky`, `SparseLdlt`, `SparseLu`, `SparseQr`)](#sparse-direct-solvers-sparsecholesky-sparseldlt-sparselu-sparseqr) (40 functions)
- [Preconditioners, CSR Transpose Pair & Krylov Iterative Solvers](#preconditioners-csr-transpose-pair-krylov-iterative-solvers) (25 functions)
- [BSR, QRCP/GELSD, Advanced Preconditioners, Krylov, Eigensolvers, Equilibration/RCM, Schur/GEEV, Dense LDL^T & Rank-1 Updates](#bsr-qrcp-gelsd-advanced-preconditioners-krylov-eigensolvers-equilibration-rcm-schur-geev-dense-ldl-t-rank-1-updates) (37 functions)
- [Generic Sparse Operations, Banded & Production Direct Solvers](#generic-sparse-operations-banded-production-direct-solvers) (102 functions)
- [Specialized GPU Sparse Formats (SELL-C-sigma, Blocked-ELL) & Overlapping Domain Decomposition (Additive Schwarz)](#specialized-gpu-sparse-formats-sell-c-sigma-blocked-ell-overlapping-domain-decomposition-additive-schwarz) (17 functions)

## Sparse CSR Matrix (`ls_csr_*`, 0-based `int32_t` indices) {#sparse-csr-matrix-ls-csr-0-based-int32-t-indices}

### `ls_csr_from_host_f64`

```c
LS_API ls_status_t ls_csr_from_host_f64(
    const ls_context_t* ctx,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    const double*       values,
    size_t              nnz,
    ls_csr_t**          out_csr
);
```

Upload a double-precision (`f64`) 0-based Compressed Sparse Row (CSR) matrix from host arrays.
Validates row pointer monotonicity and column index bounds.

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `nrows` — Number of rows `m`.
- `ncols` — Number of columns `n`.
- `row_ptr` — Host array of `nrows + 1` row offsets (`row_ptr[0] == 0`, `row_ptr[nrows] == nnz`).
- `col_ind` — Host array of `nnz` 0-based column indices in `[0, ncols)`.
- `values` — Host array of `nnz` `double` non-zero values.
- `nnz` — Number of stored non-zeros.
- `out_csr` — Receives the newly allocated `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_from_host_f32`

```c
LS_API ls_status_t ls_csr_from_host_f32(
    const ls_context_t* ctx,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    const float*        values,
    size_t              nnz,
    ls_csr_t**          out_csr
);
```

Upload a single-precision (`f32`) 0-based Compressed Sparse Row (CSR) matrix from host arrays.
Validates row pointer monotonicity and column index bounds.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows `m`.
- `ncols` — Number of columns `n`.
- `row_ptr` — Host array of `nrows + 1` row offsets (`row_ptr[0] == 0`, `row_ptr[nrows] == nnz`).
- `col_ind` — Host array of `nnz` 0-based column indices in `[0, ncols)`.
- `values` — Host array of `nnz` `float` non-zero values.
- `nnz` — Number of stored non-zeros.
- `out_csr` — Receives the newly allocated `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_from_symmetric_triangle_f64`

```c
LS_API ls_status_t ls_csr_from_symmetric_triangle_f64(
    const ls_context_t* ctx,
    size_t              n,
    ls_uplo_t           uplo,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    const double*       values,
    size_t              nnz,
    ls_csr_t**          out_csr
);
```

Construct a full symmetric `n × n` `f64` CSR matrix on GPU from a single stored triangle
(`LS_LOWER` or `LS_UPPER`), mirroring off-diagonal entries on the host before uploading.
Ideal for normal-equation / Hessian inputs stored in half-triangle format (e.g., Ceres Solver, FEM).

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `n` — Matrix dimension (`nrows == ncols == n`).
- `uplo` — Which triangle is provided (`LS_LOWER` or `LS_UPPER`).
- `row_ptr` — Host CSR row offsets of length `n + 1` for the stored triangle.
- `col_ind` — Host column indices of length `nnz` for the stored triangle.
- `values` — Host `double` values of length `nnz`.
- `nnz` — Number of stored entries in the triangle.
- `out_csr` — Receives the newly allocated full symmetric `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_from_symmetric_triangle_f32`

```c
LS_API ls_status_t ls_csr_from_symmetric_triangle_f32(
    const ls_context_t* ctx,
    size_t              n,
    ls_uplo_t           uplo,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    const float*        values,
    size_t              nnz,
    ls_csr_t**          out_csr
);
```

Construct a full symmetric `n × n` `f32` CSR matrix on GPU from a single stored triangle
(`LS_LOWER` or `LS_UPPER`), mirroring off-diagonal entries on the host before uploading.

**Parameters**

- `ctx` — GPU execution context.
- `n` — Matrix dimension (`nrows == ncols == n`).
- `uplo` — Which triangle is provided (`LS_LOWER` or `LS_UPPER`).
- `row_ptr` — Host CSR row offsets of length `n + 1` for the stored triangle.
- `col_ind` — Host column indices of length `nnz` for the stored triangle.
- `values` — Host `float` values of length `nnz`.
- `nnz` — Number of stored entries in the triangle.
- `out_csr` — Receives the newly allocated full symmetric `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_from_coo_f64`

```c
LS_API ls_status_t ls_csr_from_coo_f64(
    const ls_context_t* ctx,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      rows,
    const int32_t*      cols,
    const double*       values,
    size_t              num_triplets,
    ls_csr_t**          out_csr
);
```

Assemble a sorted `f64` CSR matrix on GPU from host COO triplets `(rows[k], cols[k], values[k])`.
Duplicate `(row, col)` entries are summed automatically (standard FEM assembly semantics).

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `rows` — Host array of `num_triplets` 0-based row indices.
- `cols` — Host array of `num_triplets` 0-based column indices.
- `values` — Host array of `num_triplets` `double` values.
- `num_triplets` — Number of input COO triplets.
- `out_csr` — Receives the newly allocated `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_from_coo_f32`

```c
LS_API ls_status_t ls_csr_from_coo_f32(
    const ls_context_t* ctx,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      rows,
    const int32_t*      cols,
    const float*        values,
    size_t              num_triplets,
    ls_csr_t**          out_csr
);
```

Assemble a sorted `f32` CSR matrix on GPU from host COO triplets `(rows[k], cols[k], values[k])`.
Duplicate `(row, col)` entries are summed automatically.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `rows` — Host array of `num_triplets` 0-based row indices.
- `cols` — Host array of `num_triplets` 0-based column indices.
- `values` — Host array of `num_triplets` `float` values.
- `num_triplets` — Number of input COO triplets.
- `out_csr` — Receives the newly allocated `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_update_values_f64`

```c
LS_API ls_status_t ls_csr_update_values_f64(const ls_context_t* ctx, ls_csr_t* csr, const double* values, size_t nnz);
```

Update numeric `f64` values of a GPU CSR matrix in-place from host memory without
reallocating buffers or invalidating its sparsity pattern ID (enables zero-reanalysis
numeric refactorization in sparse direct solvers).

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Target `LS_DTYPE_F64` CSR matrix (mutated in-place).
- `values` — Host array of `nnz` new `double` values matching the existing CSR index order.
- `nnz` — Must match `ls_csr_nnz`(csr).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_update_values_f32`

```c
LS_API ls_status_t ls_csr_update_values_f32(const ls_context_t* ctx, ls_csr_t* csr, const float* values, size_t nnz);
```

Update numeric `f32` values of a GPU CSR matrix in-place from host memory while preserving
its sparsity pattern ID (zero-allocation).

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Target `LS_DTYPE_F32` CSR matrix (mutated in-place).
- `values` — Host array of `nnz` new `float` values matching the existing CSR index order.
- `nnz` — Must match `ls_csr_nnz`(csr).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_update_values_device`

```c
LS_API ls_status_t ls_csr_update_values_device(const ls_context_t* ctx, ls_csr_t* csr, const ls_vec_t* values);
```

Update numeric values of a GPU CSR matrix in-place from a device-resident `ls_vec_t`
(zero host round-trip, preserves sparsity pattern ID).

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Target CSR matrix (mutated in-place).
- `values` — Device vector of length `nnz` with matching dtype.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_to_host_f64`

```c
LS_API ls_status_t ls_csr_to_host_f64(const ls_context_t* ctx, const ls_csr_t* csr, int32_t* out_row_ptr, int32_t* out_col_ind, double* out_values);
```

Download an `f64` GPU CSR matrix into caller-allocated host buffers.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Source `LS_DTYPE_F64` CSR matrix.
- `out_row_ptr` — Host buffer of length `nrows + 1` (receives 0-based row offsets).
- `out_col_ind` — Host buffer of length `nnz` (receives 0-based column indices).
- `out_values` — Host buffer of length `nnz` (receives `double` non-zero values).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_to_host_f32`

```c
LS_API ls_status_t ls_csr_to_host_f32(const ls_context_t* ctx, const ls_csr_t* csr, int32_t* out_row_ptr, int32_t* out_col_ind, float* out_values);
```

Download an `f32` GPU CSR matrix into caller-allocated host buffers.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Source `LS_DTYPE_F32` CSR matrix.
- `out_row_ptr` — Host buffer of length `nrows + 1` (receives 0-based row offsets).
- `out_col_ind` — Host buffer of length `nnz` (receives 0-based column indices).
- `out_values` — Host buffer of length `nnz` (receives `float` non-zero values).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_sort_indices`

```c
LS_API ls_status_t ls_csr_sort_indices(const ls_context_t* ctx, ls_csr_t* csr);
```

Sort column indices (and co-permute values) into ascending order within every row of `csr` in-place.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — CSR matrix sorted in-place.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_cast`

```c
LS_API ls_status_t ls_csr_cast(const ls_context_t* ctx, const ls_csr_t* src, ls_dtype_t dst_dtype, ls_csr_t** out_csr);
```

Allocate a new GPU CSR matrix with the same sparsity structure as `src` and values cast to `dst_dtype`.

**Parameters**

- `ctx` — GPU execution context.
- `src` — Source CSR matrix.
- `dst_dtype` — Target precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `out_csr` — Receives the newly allocated `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_extract_diagonal`

```c
LS_API ls_status_t ls_csr_extract_diagonal(const ls_context_t* ctx, const ls_csr_t* csr, ls_vec_t** out_diag);
```

Extract the main diagonal `d[i] = A(i, i)` (`0` for structurally absent diagonal entries)
of a CSR matrix into a new GPU vector of length `min(nrows, ncols)`.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Source CSR matrix.
- `out_diag` — Receives the newly allocated diagonal `ls_vec_t` handle; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_add_diagonal`

```c
LS_API ls_status_t ls_csr_add_diagonal(const ls_context_t* ctx, ls_csr_t* csr, double lambda, const ls_vec_t* diag_vec);
```

Shift existing diagonal entries of a CSR matrix in-place: `A(i, i) ← A(i, i) + λ · diag_vec[i]`
(or `A(i, i) ← A(i, i) + λ` when `diag_vec == NULL`). Preserves the CSR sparsity pattern.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — CSR matrix mutated in-place (must already contain structural diagonal entries).
- `lambda` — Scalar shift multiplier `λ`.
- `diag_vec` — Optional per-row scaling vector of length `min(nrows, ncols)` (may be `NULL`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_scale_cols`

```c
LS_API ls_status_t ls_csr_scale_cols(const ls_context_t* ctx, ls_csr_t* csr, const ls_vec_t* scales);
```

Right-scale columns of a CSR matrix in-place: `A(:, j) ← A(:, j) · scales[j]`.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — CSR matrix mutated in-place.
- `scales` — GPU vector of length `ncols` containing column scale factors.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_row_norms_sq`

```c
LS_API ls_status_t ls_csr_row_norms_sq(const ls_context_t* ctx, const ls_csr_t* csr, ls_vec_t* out_norms_sq);
```

Compute the squared Euclidean norm `out_norms_sq[i] = Σ_j A(i, j)²` of each row of `csr`.

**Parameters**

- `ctx` — GPU execution context.
- `csr` — Source CSR matrix.
- `out_norms_sq` — Pre-allocated GPU vector of length `nrows` overwritten with row squared norms.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_nrows`

```c
LS_API size_t      ls_csr_nrows(const ls_csr_t* csr);
```

Return the number of rows of a CSR matrix (`0` if `csr == NULL`).

**Parameters**

- `csr` — CSR matrix handle.

**Returns:** Row count.

### `ls_csr_ncols`

```c
LS_API size_t      ls_csr_ncols(const ls_csr_t* csr);
```

Return the number of columns of a CSR matrix (`0` if `csr == NULL`).

**Parameters**

- `csr` — CSR matrix handle.

**Returns:** Column count.

### `ls_csr_nnz`

```c
LS_API size_t      ls_csr_nnz(const ls_csr_t* csr);
```

Return the number of stored non-zero entries in a CSR matrix (`0` if `csr == NULL`).

**Parameters**

- `csr` — CSR matrix handle.

**Returns:** Stored non-zero count (`nnz`).

### `ls_csr_dtype`

```c
LS_API ls_dtype_t  ls_csr_dtype(const ls_csr_t* csr);
```

Return the floating-point element precision of a CSR matrix.

**Parameters**

- `csr` — CSR matrix handle.

**Returns:** `ls_dtype_t` (`LS_DTYPE_F32` or `LS_DTYPE_F64`).

### `ls_csr_destroy`

```c
LS_API void        ls_csr_destroy(ls_csr_t* csr);
```

Destroy a GPU CSR matrix and free its device buffers. Passing `NULL` is a safe no-op.

**Parameters**

- `csr` — CSR matrix handle (may be `NULL`).

## Sparse Direct Solvers (`SparseCholesky`, `SparseLdlt`, `SparseLu`, `SparseQr`) {#sparse-direct-solvers-sparsecholesky-sparseldlt-sparselu-sparseqr}

### `ls_sparse_cholesky_analyze`

```c
LS_API ls_status_t ls_sparse_cholesky_analyze(
    const ls_context_t*    ctx,
    ls_dtype_t             dtype,
    size_t                 n,
    const int32_t*         row_ptr,
    const int32_t*         col_ind,
    ls_ordering_t          ordering,
    ls_sparse_cholesky_t** out_solver
);
```

Perform symbolic analysis (fill-reducing ordering, elimination tree, supernode amalgamation,
and symbolic factor structure) for supernodal GPU sparse Cholesky (`P A Pᵀ = L Lᵀ`;
Liu 1990, Davis 2006) from host CSR index arrays.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Numeric working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Matrix dimension (`n × n` symmetric positive definite matrix).
- `row_ptr` — Host CSR row offsets of length `n + 1`.
- `col_ind` — Host CSR column indices of length `row_ptr[n]`.
- `ordering` — Fill-reducing permutation strategy (e.g., `LS_ORDERING_AMD` or `LS_ORDERING_NESTED_DISSECTION`).
- `out_solver` — Receives newly allocated `ls_sparse_cholesky_t` handle; free with `ls_sparse_cholesky_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_analyze_csr`

```c
LS_API ls_status_t ls_sparse_cholesky_analyze_csr(
    const ls_context_t*    ctx,
    ls_dtype_t             solver_dtype,
    const ls_csr_t*        a,
    ls_ordering_t          ordering,
    ls_sparse_cholesky_t** out_solver
);
```

Perform symbolic analysis for supernodal GPU sparse Cholesky directly from a GPU CSR matrix.
`solver_dtype` may differ from `a`'s dtype (e.g., pass `LS_DTYPE_F32` with an `f64` matrix `a`
to prepare for `ls_mixed_precision_sparse_cholesky_solve()`).

**Parameters**

- `ctx` — GPU execution context.
- `solver_dtype` — Working precision of the Cholesky factor (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `a` — Square `n × n` GPU CSR matrix defining the sparsity pattern.
- `ordering` — Fill-reducing permutation strategy (`ls_ordering_t`).
- `out_solver` — Receives newly allocated `ls_sparse_cholesky_t` handle; free with `ls_sparse_cholesky_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_factorize`

```c
LS_API ls_status_t ls_sparse_cholesky_factorize(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a);
```

Compute numeric supernodal sparse Cholesky factorization `P A Pᵀ = L Lᵀ` on GPU.
May be called repeatedly with updated numeric values sharing the analyzed sparsity pattern.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed `ls_sparse_cholesky_t` handle.
- `a` — Symmetric positive definite `n × n` CSR matrix matching the analyzed pattern and solver dtype.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_solve`

```c
LS_API ls_status_t ls_sparse_cholesky_solve(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_vec_t* b, ls_vec_t* x);
```

Solve `A x = b` via permuted forward and backward supernodal triangular solves
(`Pᵀ L⁻ᵀ L⁻¹ P b`) using a factorized `ls_sparse_cholesky_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_sparse_cholesky_t` handle.
- `b` — Right-hand side GPU vector of length `n`.
- `x` — Pre-allocated solution GPU vector of length `n` overwritten with `x`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_solve_mat`

```c
LS_API ls_status_t ls_sparse_cholesky_solve_mat(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_dense_t* b, ls_dense_t* x);
```

Solve multi-RHS SPD system `A X = B` using a factorized `ls_sparse_cholesky_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_sparse_cholesky_t` handle.
- `b` — Dense `n × nrhs` right-hand side matrix.
- `x` — Pre-allocated dense `n × nrhs` solution matrix overwritten with `X`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_dim`

```c
LS_API size_t      ls_sparse_cholesky_dim(const ls_sparse_cholesky_t* solver);
```

Return the matrix dimension `n` of a `ls_sparse_cholesky_t` handle (`0` if `solver == NULL`).

**Parameters**

- `solver` — Sparse Cholesky handle.

**Returns:** Matrix dimension `n`.

### `ls_sparse_cholesky_dtype`

```c
LS_API ls_dtype_t  ls_sparse_cholesky_dtype(const ls_sparse_cholesky_t* solver);
```

Return the working element dtype of a `ls_sparse_cholesky_t` handle.

**Parameters**

- `solver` — Sparse Cholesky handle.

**Returns:** `ls_dtype_t` (`LS_DTYPE_F32` or `LS_DTYPE_F64`).

### `ls_sparse_cholesky_is_factorized`

```c
LS_API int         ls_sparse_cholesky_is_factorized(const ls_sparse_cholesky_t* solver);
```

Query whether a `ls_sparse_cholesky_t` handle holds a valid numeric factorization.

**Parameters**

- `solver` — Sparse Cholesky handle.

**Returns:** `1` if factorized, `0` otherwise.

### `ls_sparse_cholesky_nnz_l`

```c
LS_API size_t      ls_sparse_cholesky_nnz_l(const ls_sparse_cholesky_t* solver);
```

Return the number of stored non-zeros in the symbolic/numeric Cholesky factor `L`.

**Parameters**

- `solver` — Sparse Cholesky handle.

**Returns:** Non-zero count of `L` (`0` if `solver == NULL`).

### `ls_sparse_cholesky_destroy`

```c
LS_API void        ls_sparse_cholesky_destroy(ls_sparse_cholesky_t* solver);
```

Destroy a `ls_sparse_cholesky_t` handle and release its GPU buffers. Passing `NULL` is a safe no-op.

**Parameters**

- `solver` — Sparse Cholesky handle (may be `NULL`).

### `ls_sparse_ldlt_analyze`

```c
LS_API ls_status_t ls_sparse_ldlt_analyze(
    const ls_context_t*     ctx,
    ls_dtype_t              dtype,
    size_t                  n,
    const int32_t*          row_ptr,
    const int32_t*          col_ind,
    ls_ordering_t           ordering,
    const ls_ldlt_config_t* config,
    ls_sparse_ldlt_t**      out_solver
);
```

Perform symbolic analysis for supernodal GPU sparse symmetric indefinite `L D Lᵀ` factorization
(`P A Pᵀ = L D Lᵀ` with Bunch-Kaufman 1×1 and 2×2 pivoting; Duff & Reid 1983, Hogg et al. 2016)
from host CSR index arrays.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Matrix dimension (`n × n` symmetric matrix).
- `row_ptr` — Host CSR row offsets of length `n + 1`.
- `col_ind` — Host CSR column indices.
- `ordering` — Fill-reducing permutation strategy (`ls_ordering_t`).
- `config` — Optional pivoting/regularization config; pass `NULL` to use `ls_ldlt_config_default()`.
- `out_solver` — Receives newly allocated `ls_sparse_ldlt_t` handle; free with `ls_sparse_ldlt_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_analyze_csr`

```c
LS_API ls_status_t ls_sparse_ldlt_analyze_csr(
    const ls_context_t*     ctx,
    ls_dtype_t              solver_dtype,
    const ls_csr_t*         a,
    ls_ordering_t           ordering,
    const ls_ldlt_config_t* config,
    ls_sparse_ldlt_t**      out_solver
);
```

Perform symbolic analysis for supernodal GPU sparse symmetric indefinite `L D Lᵀ` directly
from a GPU CSR matrix.

**Parameters**

- `ctx` — GPU execution context.
- `solver_dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `a` — Square `n × n` GPU CSR matrix defining the sparsity pattern.
- `ordering` — Fill-reducing permutation strategy (`ls_ordering_t`).
- `config` — Optional pivoting/regularization config; pass `NULL` for `ls_ldlt_config_default()`.
- `out_solver` — Receives newly allocated `ls_sparse_ldlt_t` handle; free with `ls_sparse_ldlt_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_factorize`

```c
LS_API ls_status_t ls_sparse_ldlt_factorize(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, ls_inertia_t* out_inertia);
```

Compute numeric sparse symmetric indefinite factorization `P A Pᵀ = L D Lᵀ` with 1×1 and
2×2 Bunch-Kaufman pivots and exact Sylvester inertia.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed `ls_sparse_ldlt_t` handle.
- `a` — Symmetric `n × n` CSR matrix matching the analyzed pattern and solver dtype.
- `out_inertia` — Optional pointer receiving exact eigenvalue counts `(n₊, n₋, n₀)`; may be `NULL`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_solve`

```c
LS_API ls_status_t ls_sparse_ldlt_solve(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_vec_t* b, ls_vec_t* x);
```

Solve symmetric indefinite system `A x = b` (`Pᵀ L⁻ᵀ D⁻¹ L⁻¹ P b`) using a factorized `ls_sparse_ldlt_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_sparse_ldlt_t` handle.
- `b` — Right-hand side GPU vector of length `n`.
- `x` — Pre-allocated solution GPU vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_solve_mat`

```c
LS_API ls_status_t ls_sparse_ldlt_solve_mat(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_dense_t* b, ls_dense_t* x);
```

Solve multi-RHS symmetric indefinite system `A X = B` using a factorized `ls_sparse_ldlt_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_sparse_ldlt_t` handle.
- `b` — Dense `n × nrhs` right-hand side matrix.
- `x` — Pre-allocated dense `n × nrhs` solution matrix.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_inertia`

```c
LS_API ls_status_t ls_sparse_ldlt_inertia(const ls_sparse_ldlt_t* solver, ls_inertia_t* out_inertia);
```

Retrieve the Sylvester inertia `(n₊, n₋, n₀)` computed during the most recent `ls_sparse_ldlt_factorize()`.

**Parameters**

- `solver` — Factorized `ls_sparse_ldlt_t` handle.
- `out_inertia` — Receives the exact inertia counts.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, or `LS_ERR_NULL_POINTER`.

### `ls_sparse_ldlt_dim`

```c
LS_API size_t      ls_sparse_ldlt_dim(const ls_sparse_ldlt_t* solver);
```

Return the matrix dimension `n` of a `ls_sparse_ldlt_t` handle (`0` if `solver == NULL`).

**Parameters**

- `solver` — Sparse `L D Lᵀ` handle.

**Returns:** Matrix dimension `n`.

### `ls_sparse_ldlt_dtype`

```c
LS_API ls_dtype_t  ls_sparse_ldlt_dtype(const ls_sparse_ldlt_t* solver);
```

Return the working element dtype of a `ls_sparse_ldlt_t` handle.

**Parameters**

- `solver` — Sparse `L D Lᵀ` handle.

**Returns:** `ls_dtype_t` (`LS_DTYPE_F32` or `LS_DTYPE_F64`).

### `ls_sparse_ldlt_is_factorized`

```c
LS_API int         ls_sparse_ldlt_is_factorized(const ls_sparse_ldlt_t* solver);
```

Query whether a `ls_sparse_ldlt_t` handle holds a valid numeric factorization.

**Parameters**

- `solver` — Sparse `L D Lᵀ` handle.

**Returns:** `1` if factorized, `0` otherwise.

### `ls_sparse_ldlt_destroy`

```c
LS_API void        ls_sparse_ldlt_destroy(ls_sparse_ldlt_t* solver);
```

Destroy a `ls_sparse_ldlt_t` handle and release its GPU buffers. Passing `NULL` is a safe no-op.

**Parameters**

- `solver` — Sparse `L D Lᵀ` handle (may be `NULL`).

### `ls_sparse_lu_analyze`

```c
LS_API ls_status_t ls_sparse_lu_analyze(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       n,
    const int32_t*               row_ptr,
    const int32_t*               col_ind,
    const ls_sparse_lu_config_t* config,
    ls_sparse_lu_t**             out_solver
);
```

Perform symbolic analysis for general non-symmetric GPU sparse LU factorization
(`P A Q = L U`; Li & Demmel 2003, Davis 2006) from host CSR index arrays.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `n` — Matrix dimension (`n × n`).
- `row_ptr` — Host CSR row offsets of length `n + 1`.
- `col_ind` — Host CSR column indices.
- `config` — Optional LU ordering/matching config; pass `NULL` to use `ls_sparse_lu_config_default()`.
- `out_solver` — Receives newly allocated `ls_sparse_lu_t` handle; free with `ls_sparse_lu_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_analyze_csr`

```c
LS_API ls_status_t ls_sparse_lu_analyze_csr(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_sparse_lu_config_t* config,
    ls_sparse_lu_t**             out_solver
);
```

Perform symbolic analysis for general non-symmetric GPU sparse LU directly from a GPU CSR matrix.
Inherits the working precision (`f32` or `f64`) from `a`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square `n × n` GPU CSR matrix defining the sparsity pattern.
- `config` — Optional LU ordering/matching config; pass `NULL` for `ls_sparse_lu_config_default()`.
- `out_solver` — Receives newly allocated `ls_sparse_lu_t` handle; free with `ls_sparse_lu_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_factorize`

```c
LS_API ls_status_t ls_sparse_lu_factorize(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a);
```

Compute numeric sparse LU factorization `P A Q = L U` on GPU, reusing the symbolic structure
stored in `solver`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed `ls_sparse_lu_t` handle.
- `a` — General square `n × n` CSR matrix matching the analyzed pattern and dtype.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_solve`

```c
LS_API ls_status_t ls_sparse_lu_solve(const ls_context_t* ctx, ls_sparse_lu_t* solver, ls_transpose_t trans, const ls_vec_t* b, ls_vec_t* x);
```

Solve `op(A) x = b` (`A x = b` or `Aᵀ x = b`) using a factorized `ls_sparse_lu_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_sparse_lu_t` handle.
- `trans` — `LS_NO_TRANS` for `A x = b` or `LS_TRANS` for `Aᵀ x = b`.
- `b` — Right-hand side GPU vector of length `n`.
- `x` — Pre-allocated solution GPU vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_solve_mat`

```c
LS_API ls_status_t ls_sparse_lu_solve_mat(const ls_context_t* ctx, ls_sparse_lu_t* solver, ls_transpose_t trans, const ls_dense_t* b, ls_dense_t* x);
```

Solve multi-RHS general system `op(A) X = B` using a factorized `ls_sparse_lu_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_sparse_lu_t` handle.
- `trans` — `LS_NO_TRANS` for `A X = B` or `LS_TRANS` for `Aᵀ X = B`.
- `b` — Dense `n × nrhs` right-hand side matrix.
- `x` — Pre-allocated dense `n × nrhs` solution matrix.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_dim`

```c
LS_API size_t      ls_sparse_lu_dim(const ls_sparse_lu_t* solver);
```

Return the matrix dimension `n` of a `ls_sparse_lu_t` handle (`0` if `solver == NULL`).

**Parameters**

- `solver` — Sparse LU handle.

**Returns:** Matrix dimension `n`.

### `ls_sparse_lu_dtype`

```c
LS_API ls_dtype_t  ls_sparse_lu_dtype(const ls_sparse_lu_t* solver);
```

Return the working element dtype of a `ls_sparse_lu_t` handle.

**Parameters**

- `solver` — Sparse LU handle.

**Returns:** `ls_dtype_t` (`LS_DTYPE_F32` or `LS_DTYPE_F64`).

### `ls_sparse_lu_is_factorized`

```c
LS_API int         ls_sparse_lu_is_factorized(const ls_sparse_lu_t* solver);
```

Query whether a `ls_sparse_lu_t` handle holds a valid numeric factorization.

**Parameters**

- `solver` — Sparse LU handle.

**Returns:** `1` if factorized, `0` otherwise.

### `ls_sparse_lu_nnz_lu`

```c
LS_API size_t      ls_sparse_lu_nnz_lu(const ls_sparse_lu_t* solver);
```

Return the combined non-zero count `nnz(L) + nnz(U)` of the sparse LU factors.

**Parameters**

- `solver` — Sparse LU handle.

**Returns:** Combined factor non-zero count (`0` if `solver == NULL`).

### `ls_sparse_lu_destroy`

```c
LS_API void        ls_sparse_lu_destroy(ls_sparse_lu_t* solver);
```

Destroy a `ls_sparse_lu_t` handle and release its GPU buffers. Passing `NULL` is a safe no-op.

**Parameters**

- `solver` — Sparse LU handle (may be `NULL`).

### `ls_sparse_qr_analyze`

```c
LS_API ls_status_t ls_sparse_qr_analyze(
    const ls_context_t* ctx,
    ls_dtype_t          dtype,
    size_t              nrows,
    size_t              ncols,
    const int32_t*      row_ptr,
    const int32_t*      col_ind,
    ls_ordering_t       ordering,
    ls_sparse_qr_t**    out_solver
);
```

Perform symbolic analysis (column fill-reducing ordering, column elimination tree, and
multifrontal Householder structure; Davis 2011) for sparse QR factorization `A P = Q R`
of an `nrows × ncols` (`nrows ≥ ncols`) matrix from host CSR index arrays.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `nrows` — Number of rows `m` (`m ≥ n`).
- `ncols` — Number of columns `n`.
- `row_ptr` — Host CSR row offsets of length `nrows + 1`.
- `col_ind` — Host CSR column indices.
- `ordering` — Fill-reducing column permutation (typically `LS_ORDERING_COLAMD`).
- `out_solver` — Receives newly allocated `ls_sparse_qr_t` handle; free with `ls_sparse_qr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_qr_analyze_csr`

```c
LS_API ls_status_t ls_sparse_qr_analyze_csr(
    const ls_context_t* ctx,
    const ls_csr_t*     a,
    ls_ordering_t       ordering,
    ls_sparse_qr_t**    out_solver
);
```

Perform symbolic analysis for multifrontal GPU sparse QR directly from a GPU CSR matrix.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Rectangular (`nrows ≥ ncols`) GPU CSR matrix.
- `ordering` — Fill-reducing column permutation (typically `LS_ORDERING_COLAMD`).
- `out_solver` — Receives newly allocated `ls_sparse_qr_t` handle; free with `ls_sparse_qr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_qr_factorize`

```c
LS_API ls_status_t ls_sparse_qr_factorize(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_csr_t* a);
```

Compute numeric multifrontal sparse Householder QR factorization `A P = Q R` on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed `ls_sparse_qr_t` handle.
- `a` — CSR matrix matching the analyzed dimensions, sparsity pattern, and dtype.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_qr_solve_ls`

```c
LS_API ls_status_t ls_sparse_qr_solve_ls(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_vec_t* b, ls_vec_t* x);
```

Solve the sparse linear least-squares problem `min_x ‖A x − b‖₂` via `x = P R⁻¹ Qᵀ b`
using a factorized `ls_sparse_qr_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_sparse_qr_t` handle.
- `b` — Right-hand side GPU vector of length `nrows`.
- `x` — Pre-allocated solution GPU vector of length `ncols`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_qr_solve_ls_mat`

```c
LS_API ls_status_t ls_sparse_qr_solve_ls_mat(const ls_context_t* ctx, ls_sparse_qr_t* solver, const ls_dense_t* b, ls_dense_t* x);
```

Solve the multi-RHS sparse linear least-squares problem `min_X ‖A X − B‖_F` using a factorized
`ls_sparse_qr_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_sparse_qr_t` handle.
- `b` — Dense `nrows × nrhs` right-hand side matrix.
- `x` — Pre-allocated dense `ncols × nrhs` solution matrix.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_qr_nrows`

```c
LS_API size_t      ls_sparse_qr_nrows(const ls_sparse_qr_t* solver);
```

Return the row count `nrows` of a `ls_sparse_qr_t` handle (`0` if `solver == NULL`).

**Parameters**

- `solver` — Sparse QR handle.

**Returns:** Row count.

### `ls_sparse_qr_ncols`

```c
LS_API size_t      ls_sparse_qr_ncols(const ls_sparse_qr_t* solver);
```

Return the column count `ncols` of a `ls_sparse_qr_t` handle (`0` if `solver == NULL`).

**Parameters**

- `solver` — Sparse QR handle.

**Returns:** Column count.

### `ls_sparse_qr_dtype`

```c
LS_API ls_dtype_t  ls_sparse_qr_dtype(const ls_sparse_qr_t* solver);
```

Return the working element dtype of a `ls_sparse_qr_t` handle.

**Parameters**

- `solver` — Sparse QR handle.

**Returns:** `ls_dtype_t` (`LS_DTYPE_F32` or `LS_DTYPE_F64`).

### `ls_sparse_qr_is_factorized`

```c
LS_API int         ls_sparse_qr_is_factorized(const ls_sparse_qr_t* solver);
```

Query whether a `ls_sparse_qr_t` handle holds a valid numeric factorization.

**Parameters**

- `solver` — Sparse QR handle.

**Returns:** `1` if factorized, `0` otherwise.

### `ls_sparse_qr_destroy`

```c
LS_API void        ls_sparse_qr_destroy(ls_sparse_qr_t* solver);
```

Destroy a `ls_sparse_qr_t` handle and release its GPU buffers. Passing `NULL` is a safe no-op.

**Parameters**

- `solver` — Sparse QR handle (may be `NULL`).

## Preconditioners, CSR Transpose Pair & Krylov Iterative Solvers {#preconditioners-csr-transpose-pair-krylov-iterative-solvers}

### `ls_precond_identity`

```c
LS_API ls_status_t ls_precond_identity(const ls_context_t* ctx, ls_dtype_t dtype, ls_precond_t** out_precond);
```

Create an identity (no-op) preconditioner `z ← r` for the specified element dtype.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_jacobi_from_csr`

```c
LS_API ls_status_t ls_precond_jacobi_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);
```

Create a Jacobi (diagonal inverse) preconditioner `z_i ← r_i / A(i, i)` extracted from a
square CSR matrix `A` (zero diagonals safely fall back to unit scaling).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix.
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_jacobi_from_diag`

```c
LS_API ls_status_t ls_precond_jacobi_from_diag(const ls_context_t* ctx, const ls_vec_t* diag, ls_precond_t** out_precond);
```

Create a Jacobi (diagonal inverse) preconditioner `z_i ← r_i / diag[i]` directly from a GPU vector.

**Parameters**

- `ctx` — GPU execution context.
- `diag` — Diagonal entries vector of length `n`.
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_ic0_from_csr`

```c
LS_API ls_status_t ls_precond_ic0_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);
```

Create a zero-fill Incomplete Cholesky `IC(0)` preconditioner (`A ≈ L Lᵀ` preserving the
sparsity pattern of `A`'s lower triangle; Saad 2003) with GPU level-scheduled triangular solves.
Ideal for SPD systems solved with PCG.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric positive definite CSR matrix.
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_ilu0_from_csr`

```c
LS_API ls_status_t ls_precond_ilu0_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_precond_t** out_precond);
```

Create a zero-fill Incomplete LU `ILU(0)` preconditioner (`A ≈ L U` preserving `A`'s
sparsity pattern; Saad 2003) with GPU level-scheduled triangular solves.
Ideal for general non-symmetric systems solved with GMRES or BiCGSTAB.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix.
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_block_jacobi_from_csr`

```c
LS_API ls_status_t ls_precond_block_jacobi_from_csr(const ls_context_t* ctx, const ls_csr_t* a, size_t block_size, ls_precond_t** out_precond);
```

Create a fixed-block-size Block-Jacobi preconditioner extracting `block_size × block_size`
diagonal blocks from `A` and inverting them via strided-batched GPU factorizations.
Ideal for vector-valued PDEs (elasticity, Navier-Stokes, bundle adjustment).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix.
- `block_size` — Diagonal block dimension `b ≥ 1`.
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_from_callback`

```c
LS_API ls_status_t ls_precond_from_callback(const ls_context_t* ctx, ls_dtype_t dtype, ls_apply_fn apply_fn, void* user_data, ls_precond_t** out_precond);
```

Wrap a user-supplied C callback (`z ← M⁻¹ r`) as an `ls_precond_t` handle usable with any
real Krylov solver or eigensolver.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `apply_fn` — Callback invoked to apply the preconditioner (`z ← M⁻¹ r`).
- `user_data` — Opaque caller pointer forwarded to `apply_fn` (must outlive the handle).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_UNSUPPORTED_PRECISION`.

### `ls_precond_refactorize`

```c
LS_API ls_status_t ls_precond_refactorize(const ls_context_t* ctx, ls_precond_t* precond, const ls_csr_t* a);
```

Update numeric values of an existing preconditioner in-place from a CSR matrix `a` sharing
the same sparsity pattern (avoids redoing symbolic analysis / level scheduling).

**Parameters**

- `ctx` — GPU execution context.
- `precond` — Preconditioner handle to refresh in-place.
- `a` — Updated square CSR matrix.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_apply`

```c
LS_API ls_status_t ls_precond_apply(const ls_context_t* ctx, const ls_precond_t* precond, const ls_vec_t* r, ls_vec_t* z);
```

Apply a preconditioner directly to a residual vector: `z ← M⁻¹ r`.

**Parameters**

- `ctx` — GPU execution context.
- `precond` — Preconditioner handle.
- `r` — Input residual GPU vector.
- `z` — Pre-allocated output GPU vector overwritten with `M⁻¹ r`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_destroy`

```c
LS_API void        ls_precond_destroy(ls_precond_t* precond);
```

Destroy a real `ls_precond_t` handle and release its GPU resources. Passing `NULL` is a safe no-op.

**Parameters**

- `precond` — Preconditioner handle (may be `NULL`).

### `ls_csr_transpose_pair_from_csr`

```c
LS_API ls_status_t ls_csr_transpose_pair_from_csr(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_transpose_pair_t** out_pair);
```

Construct an `ls_csr_transpose_pair_t` storing both `A` and its explicit CSR transpose `Aᵀ`
plus a GPU scatter map for zero-allocation numeric updates (consumed by `ls_cgnr_solve()`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Input rectangular or square CSR matrix `A`.
- `out_pair` — Receives newly allocated `ls_csr_transpose_pair_t` handle; free with `ls_csr_transpose_pair_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_transpose_pair_update_values_f64`

```c
LS_API ls_status_t ls_csr_transpose_pair_update_values_f64(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const double* values, size_t nnz);
```

Update numeric `f64` values of both `A` and `Aᵀ` inside a transpose pair from host memory
without reallocating or recomputing the transpose sparsity pattern.

**Parameters**

- `ctx` — GPU execution context.
- `pair` — Target `LS_DTYPE_F64` transpose pair (mutated in-place).
- `values` — Host array of `nnz` new `double` values in `A`'s CSR order.
- `nnz` — Must match the non-zero count of `A`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_transpose_pair_update_values_f32`

```c
LS_API ls_status_t ls_csr_transpose_pair_update_values_f32(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const float* values, size_t nnz);
```

Update numeric `f32` values of both `A` and `Aᵀ` inside a transpose pair from host memory.

**Parameters**

- `ctx` — GPU execution context.
- `pair` — Target `LS_DTYPE_F32` transpose pair (mutated in-place).
- `values` — Host array of `nnz` new `float` values in `A`'s CSR order.
- `nnz` — Must match the non-zero count of `A`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_transpose_pair_update_values_device`

```c
LS_API ls_status_t ls_csr_transpose_pair_update_values_device(const ls_context_t* ctx, ls_csr_transpose_pair_t* pair, const ls_vec_t* values);
```

Update numeric values of both `A` and `Aᵀ` inside a transpose pair from a device vector
(zero host round-trip).

**Parameters**

- `ctx` — GPU execution context.
- `pair` — Target transpose pair (mutated in-place).
- `values` — Device vector of length `nnz` with matching dtype.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_transpose_pair_destroy`

```c
LS_API void        ls_csr_transpose_pair_destroy(ls_csr_transpose_pair_t* pair);
```

Destroy an `ls_csr_transpose_pair_t` handle. Passing `NULL` is a safe no-op.

**Parameters**

- `pair` — Transpose pair handle (may be `NULL`).

### `ls_pcg_solve`

```c
LS_API ls_status_t ls_pcg_solve(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);
```

Preconditioned Conjugate Gradient (`PCG`; Hestenes & Stiefel 1952, Saad 2003) for symmetric
positive definite (SPD) sparse systems `A x = b`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square SPD CSR matrix `A`.
- `precond` — Optional SPD preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with the solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_pcg_solve_callback`

```c
LS_API ls_status_t ls_pcg_solve_callback(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       dim,
    ls_apply_fn                  apply_fn,
    void*                        user_data,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);
```

Matrix-free Preconditioned Conjugate Gradient (`PCG`; Saad 2003) for SPD linear operators
supplied as a C callback `y ← A x`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `dim` — Operator dimension `n`.
- `apply_fn` — Callback applying SPD operator `y ← A x`.
- `user_data` — Opaque pointer passed to `apply_fn`.
- `precond` — Optional SPD preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `dim`.
- `x` — Initial guess on entry, overwritten with the solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_cgnr_solve`

```c
LS_API ls_status_t ls_cgnr_solve(
    const ls_context_t*            ctx,
    const ls_csr_transpose_pair_t* pair,
    const ls_vec_t*                diag_damping,
    const ls_precond_t*            precond,
    const ls_vec_t*                b,
    ls_vec_t*                      x,
    const ls_iterative_config_t*   config,
    ls_solve_report_t*             out_report
);
```

Preconditioned Conjugate Gradient on the Normal Equations (`CGNR`; Saad 2003) solving
damped linear least-squares `(Aᵀ A + diag(d)²) x = Aᵀ b` without explicitly forming `Aᵀ A`.

**Parameters**

- `ctx` — GPU execution context.
- `pair` — CSR transpose pair holding `A` (`m × n`) and `Aᵀ` (`n × m`).
- `diag_damping` — Optional Tikhonov / Levenberg-Marquardt damping vector `d` of length `n` (`NULL` for undamped `Aᵀ A x = Aᵀ b`).
- `precond` — Optional SPD preconditioner of dimension `n` (`NULL` uses identity).
- `b` — Right-hand side vector of length `m`.
- `x` — Initial guess of length `n` on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_cgnr_solve_callback`

```c
LS_API ls_status_t ls_cgnr_solve_callback(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       nrows,
    size_t                       ncols,
    ls_apply_fn                  apply_fn,
    ls_apply_fn                  apply_t_fn,
    void*                        user_data,
    const ls_vec_t*              diag_damping,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);
```

Matrix-free `CGNR` solving `(Aᵀ A + diag(d)²) x = Aᵀ b` via user-supplied forward (`A x`)
and adjoint (`Aᵀ y`) callbacks.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `nrows` — Row dimension `m` of operator `A`.
- `ncols` — Column dimension `n` of operator `A`.
- `apply_fn` — Forward callback `y ← A x` (`ℝⁿ → ℝᵐ`).
- `apply_t_fn` — Adjoint callback `x ← Aᵀ y` (`ℝᵐ → ℝⁿ`).
- `user_data` — Opaque pointer passed to both callbacks.
- `diag_damping` — Optional damping vector `d` of length `ncols` (`NULL` for undamped).
- `precond` — Optional SPD preconditioner of dimension `ncols` (`NULL` uses identity).
- `b` — Right-hand side vector of length `nrows`.
- `x` — Initial guess of length `ncols` on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_bicgstab_solve`

```c
LS_API ls_status_t ls_bicgstab_solve(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);
```

Right-preconditioned Bi-Conjugate Gradient Stabilized (`BiCGSTAB`; van der Vorst 1992) for
general non-symmetric sparse linear systems `A x = b` with `O(1)` memory overhead per step.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square non-symmetric CSR matrix `A`.
- `precond` — Optional right preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_bicgstab_solve_callback`

```c
LS_API ls_status_t ls_bicgstab_solve_callback(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       dim,
    ls_apply_fn                  apply_fn,
    void*                        user_data,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);
```

Matrix-free right-preconditioned `BiCGSTAB` (van der Vorst 1992) for general non-symmetric
linear operators supplied as a callback `y ← A x`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `dim` — Operator dimension `n`.
- `apply_fn` — Callback applying `y ← A x`.
- `user_data` — Opaque pointer passed to `apply_fn`.
- `precond` — Optional right preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `dim`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gmres_solve`

```c
LS_API ls_status_t ls_gmres_solve(
    const ls_context_t*      ctx,
    const ls_csr_t*          a,
    const ls_precond_t*      precond,
    const ls_vec_t*          b,
    ls_vec_t*                x,
    const ls_gmres_config_t* config,
    ls_solve_report_t*       out_report
);
```

Restarted right-preconditioned Generalized Minimal Residual (`GMRES(m)`; Saad & Schultz 1986)
for general non-symmetric sparse linear systems `A x = b`, minimizing `‖b − A x‖₂` over the
Krylov subspace at every step.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `precond` — Optional right preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional GMRES config (`NULL` uses `ls_gmres_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gmres_solve_callback`

```c
LS_API ls_status_t ls_gmres_solve_callback(
    const ls_context_t*      ctx,
    ls_dtype_t               dtype,
    size_t                   dim,
    ls_apply_fn              apply_fn,
    void*                    user_data,
    const ls_precond_t*      precond,
    const ls_vec_t*          b,
    ls_vec_t*                x,
    const ls_gmres_config_t* config,
    ls_solve_report_t*       out_report
);
```

Matrix-free restarted right-preconditioned `GMRES(m)` (Saad & Schultz 1986) for general
non-symmetric operators supplied as a callback `y ← A x`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `dim` — Operator dimension `n`.
- `apply_fn` — Callback applying `y ← A x`.
- `user_data` — Opaque pointer passed to `apply_fn`.
- `precond` — Optional right preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `dim`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional GMRES config (`NULL` uses `ls_gmres_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.

### `ls_minres_solve`

```c
LS_API ls_status_t ls_minres_solve(
    const ls_context_t*          ctx,
    const ls_csr_t*              a,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);
```

Preconditioned Minimal Residual (`MINRES`; Paige & Saunders 1975) for symmetric indefinite
sparse linear systems `A x = b` (e.g., Stokes/Navier-Stokes saddle points, KKT systems).
Requires a symmetric positive definite (SPD) preconditioner `M`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric (possibly indefinite) CSR matrix `A`.
- `precond` — Optional SPD preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_minres_solve_callback`

```c
LS_API ls_status_t ls_minres_solve_callback(
    const ls_context_t*          ctx,
    ls_dtype_t                   dtype,
    size_t                       dim,
    ls_apply_fn                  apply_fn,
    void*                        user_data,
    const ls_precond_t*          precond,
    const ls_vec_t*              b,
    ls_vec_t*                    x,
    const ls_iterative_config_t* config,
    ls_solve_report_t*           out_report
);
```

Matrix-free Preconditioned `MINRES` (Paige & Saunders 1975) for symmetric indefinite linear
operators supplied as a callback `y ← A x`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `dim` — Operator dimension `n`.
- `apply_fn` — Callback applying symmetric operator `y ← A x`.
- `user_data` — Opaque pointer passed to `apply_fn`.
- `precond` — Optional SPD preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `dim`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional solver config (`NULL` uses `ls_iterative_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_CALLBACK_FAILED`, or `LS_ERR_DEVICE_ERROR`.

## BSR, QRCP/GELSD, Advanced Preconditioners, Krylov, Eigensolvers, Equilibration/RCM, Schur/GEEV, Dense LDL^T & Rank-1 Updates {#bsr-qrcp-gelsd-advanced-preconditioners-krylov-eigensolvers-equilibration-rcm-schur-geev-dense-ldl-t-rank-1-updates}

### `ls_bsr_create_f32`

```c
LS_API ls_status_t ls_bsr_create_f32(const ls_context_t* ctx, size_t num_block_rows, size_t num_block_cols, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const float* values, ls_bsr_t** out_bsr);
```

Upload a single-precision (`f32`) Block Sparse Row (BSR) matrix with uniform `block_size × block_size`
dense blocks (stored column-major per block) from host memory.

**Parameters**

- `ctx` — GPU execution context.
- `num_block_rows` — Number of block rows `m_b` (scalar rows = `m_b * block_size`).
- `num_block_cols` — Number of block columns `n_b` (scalar cols = `n_b * block_size`).
- `block_size` — Square dense block dimension `b ≥ 1`.
- `row_ptr` — Host block-row offsets of length `num_block_rows + 1`.
- `col_ind` — Host block-column indices of length `nnzb = row_ptr[num_block_rows]`.
- `values` — Host array of `nnzb * block_size * block_size` `float` entries.
- `out_bsr` — Receives newly allocated `ls_bsr_t` handle; free with `ls_bsr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_INVALID_ARG`, or `LS_ERR_DEVICE_ERROR`.

### `ls_bsr_create_f64`

```c
LS_API ls_status_t ls_bsr_create_f64(const ls_context_t* ctx, size_t num_block_rows, size_t num_block_cols, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const double* values, ls_bsr_t** out_bsr);
```

Upload a double-precision (`f64`) Block Sparse Row (BSR) matrix with uniform `block_size × block_size`
dense blocks from host memory.

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `num_block_rows` — Number of block rows `m_b`.
- `num_block_cols` — Number of block columns `n_b`.
- `block_size` — Square dense block dimension `b ≥ 1`.
- `row_ptr` — Host block-row offsets of length `num_block_rows + 1`.
- `col_ind` — Host block-column indices of length `nnzb = row_ptr[num_block_rows]`.
- `values` — Host array of `nnzb * block_size * block_size` `double` entries.
- `out_bsr` — Receives newly allocated `ls_bsr_t` handle; free with `ls_bsr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_CSR`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_bsr_destroy`

```c
LS_API void        ls_bsr_destroy(ls_bsr_t* a);
```

Destroy a real `ls_bsr_t` matrix and free its GPU memory. Passing `NULL` is a safe no-op.

**Parameters**

- `a` — BSR matrix handle (may be `NULL`).

### `ls_bsr_spmv`

```c
LS_API ls_status_t ls_bsr_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_bsr_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Block Sparse Row matrix-vector multiplication: `y ← α op(A) x + β y` (`BSR SpMV`).

**Parameters**

- `ctx` — GPU execution context.
- `trans` — `LS_NO_TRANS` or `LS_TRANS`.
- `alpha` — Scalar multiplier `α`.
- `a` — BSR matrix.
- `x` — Input GPU vector.
- `beta` — Scalar multiplier `β`.
- `y` — Output GPU vector updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_bsr_spmm`

```c
LS_API ls_status_t ls_bsr_spmm(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_bsr_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
```

Block Sparse Row matrix-dense multiplication: `C ← α op(A) B + β C` (`BSR SpMM`).

**Parameters**

- `ctx` — GPU execution context.
- `trans` — `LS_NO_TRANS` or `LS_TRANS`.
- `alpha` — Scalar multiplier `α`.
- `a` — BSR matrix.
- `b` — Dense right-hand factor matrix.
- `beta` — Scalar multiplier `β`.
- `c` — Dense destination matrix updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_geqp3`

```c
LS_API ls_status_t ls_geqp3(const ls_context_t* ctx, ls_dense_t* a, size_t* out_jpvt, size_t jpvt_len, ls_vec_t** out_tau);
```

Blocked Householder QR factorization with column pivoting (`A P = Q R`; LAPACK `GEQP3`,
Quintana-Ortí, Sun & Bischof 1998; Golub & Van Loan 2013). Overwrites `a` in-place with
`R` and Householder reflectors and writes the 0-based column permutation to `out_jpvt`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Dense `m × n` matrix overwritten in-place with `R` and reflectors.
- `out_jpvt` — Caller-allocated host array of length `jpvt_len` (`≥ n`) receiving 0-based column pivots `P`.
- `jpvt_len` — Length of `out_jpvt` buffer (must be `≥ ncols`).
- `out_tau` — Receives newly allocated `ls_vec_t` of length `min(m, n)` containing Householder scalars `τ`; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gelsd`

```c
LS_API ls_status_t ls_gelsd(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, double rcond, ls_vec_t** out_x, ls_vec_t** out_s, size_t* out_rank);
```

Minimum-norm linear least-squares solve `min_x ‖A x − b‖₂` for potentially rank-deficient
or underdetermined dense matrices via thin SVD (LAPACK `GELSD`; Golub & Van Loan 2013).
Singular values `s_i ≤ rcond · s_0` are treated as zero.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Dense `m × n` matrix (unmodified).
- `b` — Right-hand side vector of length `m`.
- `rcond` — Relative singular-value cutoff (`< 0.0` uses machine epsilon × `max(m, n)`).
- `out_x` — Receives newly allocated minimum-norm solution `ls_vec_t` of length `n`; free with `ls_vec_destroy()`.
- `out_s` — Optional pointer receiving newly allocated `ls_vec_t` of singular values (may be `NULL`); free with `ls_vec_destroy()`.
- `out_rank` — Optional pointer receiving effective numerical rank (may be `NULL`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mixed_precision_dense_lu_solve`

```c
LS_API ls_status_t ls_mixed_precision_dense_lu_solve(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_refinement_config_t* config, ls_refinement_report_t* out_report);
```

Solve a general non-symmetric `f64` dense system `A x = b` to full `f64` precision using
an `f32` LU factorization coupled with `f64` iterative refinement (Carson & Higham 2018).

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `a` — Square `n × n` `LS_DTYPE_F64` dense matrix (unmodified).
- `b` — `LS_DTYPE_F64` right-hand side vector of length `n`.
- `x` — Pre-allocated `LS_DTYPE_F64` solution vector of length `n`.
- `config` — Optional refinement config (`NULL` uses `ls_refinement_config_default()`).
- `out_report` — Optional convergence diagnostics (`NULL` discards report).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_amg`

```c
LS_API ls_status_t ls_precond_amg(const ls_context_t* ctx, const ls_csr_t* a, const ls_amg_config_t* config, ls_precond_t** out_precond);
```

Build a GPU Algebraic Multigrid (`AMG`) preconditioner (Smoothed Aggregation, Vaněk et al.
1996; or Classical Ruge-Stüben 1987) with V/W/K-cycles and Jacobi or Chebyshev smoothers.
Achieves mesh-independent `O(1)` Krylov iterations on elliptic PDEs.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `config` — Optional AMG configuration (`NULL` uses `ls_amg_config_default()`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_iluk`

```c
LS_API ls_status_t ls_precond_iluk(const ls_context_t* ctx, const ls_csr_t* a, const ls_iluk_config_t* config, ls_precond_t** out_precond);
```

Build a level-of-fill Incomplete LU `ILU(k)` preconditioner (Saad 2003) with optional
fill-reducing ordering and parallel fixed-point factorization (Chow & Patel 2015).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `config` — Optional `ILU(k)` configuration (`NULL` uses `ls_iluk_config_default()`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_ick`

```c
LS_API ls_status_t ls_precond_ick(const ls_context_t* ctx, const ls_csr_t* a, const ls_iluk_config_t* config, ls_precond_t** out_precond);
```

Build a level-of-fill Incomplete Cholesky `IC(k)` preconditioner for SPD matrices (Saad 2003).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square SPD CSR matrix `A`.
- `config` — Optional `IC(k)` configuration (`NULL` uses `ls_iluk_config_default()`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_ilut`

```c
LS_API ls_status_t ls_precond_ilut(const ls_context_t* ctx, const ls_csr_t* a, const ls_ilut_config_t* config, ls_precond_t** out_precond);
```

Build a dual-threshold Incomplete LU `ILUT(τ, p)` preconditioner (Saad 1994) with optional
partial pivoting (`ILUTP`), ordering, and Ruiz/MC64 equilibration.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `config` — Optional `ILUT` configuration (`NULL` uses `ls_ilut_config_default()`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_par_ilu0`

```c
LS_API ls_status_t ls_precond_par_ilu0(const ls_context_t* ctx, const ls_csr_t* a, const ls_par_ilu_config_t* config, ls_precond_t** out_precond);
```

Build a fine-grained parallel `ParILU(0)` preconditioner (Chow & Patel 2015) using asynchronous
GPU fixed-point sweeps for setup and optional Jacobi sweeps for high-throughput applies.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `config` — Optional `ParILU(0)` configuration (`NULL` uses `ls_par_ilu_config_default()`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_par_ic0`

```c
LS_API ls_status_t ls_precond_par_ic0(const ls_context_t* ctx, const ls_csr_t* a, const ls_par_ilu_config_t* config, ls_precond_t** out_precond);
```

Build a fine-grained parallel `ParIC(0)` Incomplete Cholesky preconditioner (Chow & Patel 2015)
for SPD CSR matrices.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square SPD CSR matrix `A`.
- `config` — Optional `ParIC(0)` configuration (`NULL` uses `ls_par_ilu_config_default()`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_spai`

```c
LS_API ls_status_t ls_precond_spai(const ls_context_t* ctx, const ls_csr_t* a, const ls_spai_config_t* config, ls_precond_t** out_precond);
```

Build a Sparse Approximate Inverse (`SPAI`; Grote & Huckle 1997) preconditioner minimizing
`‖A M − I‖_F` column-by-column; applies via pure parallel SpMV with zero triangular solves.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `config` — Optional SPAI configuration (`NULL` uses `ls_spai_config_default()`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_precond_ainv`

```c
LS_API ls_status_t ls_precond_ainv(const ls_context_t* ctx, const ls_csr_t* a, const ls_ainv_config_t* config, ls_precond_t** out_precond);
```

Build a Factorized Sparse Approximate Inverse (`AINV` / `SAINV`; Benzi, Meyer & Tůma 1996)
preconditioner `A⁻¹ ≈ Z D⁻¹ Wᵀ` (or `Z D⁻¹ Zᵀ` when symmetric); applies via pure SpMV products.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `config` — Optional AINV configuration (`NULL` uses `ls_ainv_config_default()`).
- `out_precond` — Receives newly allocated `ls_precond_t` handle; free with `ls_precond_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_fgmres_solve`

```c
LS_API ls_status_t ls_fgmres_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_gmres_config_t* config, ls_solve_report_t* out_report);
```

Flexible Generalized Minimal Residual (`FGMRES(m)`; Saad 1993) for general non-symmetric
sparse systems `A x = b`, permitting variable or nonlinear right preconditioners `M_k⁻¹`
(such as K-cycle AMG or inner Krylov solves).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `precond` — Optional right preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional GMRES config (`NULL` uses `ls_gmres_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_fcg_solve`

```c
LS_API ls_status_t ls_fcg_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_fcg_config_t* config, ls_solve_report_t* out_report);
```

Truncated Flexible Conjugate Gradient (`FCG(m)`; Notay 2000) for SPD sparse systems `A x = b`
paired with variable/nonlinear SPD preconditioners (e.g., K-cycle AMG or inexact inner solves).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square SPD CSR matrix `A`.
- `precond` — Optional preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional FCG config (`NULL` uses `ls_fcg_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_idrs_solve`

```c
LS_API ls_status_t ls_idrs_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_vec_t* b, ls_vec_t* x, const ls_idrs_config_t* config, ls_solve_report_t* out_report);
```

Right-preconditioned Induced Dimension Reduction (`IDR(s)`; Sonneveld & van Gijzen 2008)
short-recurrence Krylov solver for general non-symmetric sparse linear systems `A x = b`,
often outperforming BiCGSTAB with much less memory than GMRES.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `precond` — Optional right preconditioner (`NULL` uses identity).
- `b` — Right-hand side vector of length `n`.
- `x` — Initial guess on entry, overwritten with solution on exit.
- `config` — Optional IDR(s) config (`NULL` uses `ls_idrs_config_default()`).
- `out_report` — Optional convergence report (`NULL` discards diagnostics).

**Returns:** `LS_OK` on convergence, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_NUMERICAL_BREAKDOWN`, or `LS_ERR_DEVICE_ERROR`.

### `ls_lobpcg_solve`

```c
LS_API ls_status_t ls_lobpcg_solve(const ls_context_t* ctx, const ls_csr_t* a, const ls_precond_t* precond, const ls_lobpcg_config_t* config, double* out_eigenvalues, size_t eigenvalues_cap, ls_dense_t** out_eigenvectors, int* out_converged);
```

Locally Optimal Block Preconditioned Conjugate Gradient (`LOBPCG`; Knyazev 2001) computing
`k` extreme eigenpairs `A V = V diag(λ)` of a large symmetric CSR matrix using SpMM block
updates and an optional preconditioner (e.g., AMG or IC(0)).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric CSR matrix `A`.
- `precond` — Optional SPD preconditioner (`NULL` uses identity).
- `config` — LOBPCG configuration (must be non-NULL; initialize via `ls_lobpcg_config_default()`).
- `out_eigenvalues` — Caller-allocated host `double` buffer receiving computed eigenvalues.
- `eigenvalues_cap` — Capacity of `out_eigenvalues` (must be `≥ config->num_eigenvalues`).
- `out_eigenvectors` — Optional pointer receiving newly allocated `n × k` GPU `ls_dense_t` of eigenvectors (may be `NULL`); free with `ls_dense_destroy()`.
- `out_converged` — Optional flag set to `1` if all requested eigenpairs converged, `0` otherwise (may be `NULL`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_lanczos_eig`

```c
LS_API ls_status_t ls_lanczos_eig(const ls_context_t* ctx, const ls_csr_t* a, const ls_lanczos_config_t* config, double* out_eigenvalues, size_t eigenvalues_cap, ls_dense_t** out_eigenvectors, int* out_converged);
```

Thick-Restart Lanczos eigensolver (Wu & Simon 2000) computing `k` extreme eigenpairs of a
large symmetric sparse CSR matrix `A` with full reorthogonalization.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square symmetric CSR matrix `A`.
- `config` — Lanczos configuration (initialize via `ls_lanczos_config_default()`).
- `out_eigenvalues` — Caller-allocated host `double` buffer receiving computed eigenvalues.
- `eigenvalues_cap` — Capacity of `out_eigenvalues` (must be `≥ config->num_eigenvalues`).
- `out_eigenvectors` — Optional pointer receiving newly allocated `n × k` GPU `ls_dense_t` of eigenvectors (may be `NULL`); free with `ls_dense_destroy()`.
- `out_converged` — Optional flag set to `1` if converged, `0` otherwise (may be `NULL`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_arnoldi_eig`

```c
LS_API ls_status_t ls_arnoldi_eig(const ls_context_t* ctx, const ls_csr_t* a, const ls_arnoldi_config_t* config, double* out_re, double* out_im, size_t cap, size_t* out_count, ls_dense_t** out_eigenvectors, int* out_converged);
```

Krylov-Schur / Implicitly Restarted Arnoldi eigensolver (Stewart 2001) computing `k` targeted
complex eigenvalues `λ_j = out_re[j] + i · out_im[j]` and Schur/Ritz vectors of a general
non-symmetric real CSR matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square non-symmetric CSR matrix `A`.
- `config` — Arnoldi configuration (initialize via `ls_arnoldi_config_default()`).
- `out_re` — Caller-allocated host `double` array of length `cap` receiving real parts `Re(λ)`.
- `out_im` — Caller-allocated host `double` array of length `cap` receiving imaginary parts `Im(λ)`.
- `cap` — Capacity of `out_re` and `out_im` (may receive `k + 1` if a conjugate pair splits at boundary).
- `out_count` — Optional pointer receiving actual number of eigenvalues written (may be `NULL`).
- `out_eigenvectors` — Optional pointer receiving newly allocated `n × count` GPU `ls_dense_t` of real/packed Ritz vectors (may be `NULL`); free with `ls_dense_destroy()`.
- `out_converged` — Optional flag set to `1` if converged, `0` otherwise (may be `NULL`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_rsvd_csr`

```c
LS_API ls_status_t ls_rsvd_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_rsvd_config_t* config, ls_dense_t** out_u, ls_vec_t** out_s, ls_dense_t** out_vt);
```

Randomized truncated SVD `A ≈ U diag(s) Vᵀ` (Halko, Martinsson & Tropp 2011) of a sparse
`m × n` CSR matrix using GPU SpMM range sketches and subspace power iterations.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Sparse `m × n` CSR matrix.
- `config` — rSVD configuration specifying target rank `k`, oversampling `p`, and power iterations `q`.
- `out_u` — Receives newly allocated `m × k` dense left singular vectors `U`; free with `ls_dense_destroy()`.
- `out_s` — Receives newly allocated `ls_vec_t` of `k` descending singular values; free with `ls_vec_destroy()`.
- `out_vt` — Receives newly allocated `k × n` dense transposed right singular vectors `Vᵀ`; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, or `LS_ERR_DEVICE_ERROR`.

### `ls_rsvd_dense`

```c
LS_API ls_status_t ls_rsvd_dense(const ls_context_t* ctx, const ls_dense_t* a, const ls_rsvd_config_t* config, ls_dense_t** out_u, ls_vec_t** out_s, ls_dense_t** out_vt);
```

Randomized truncated SVD `A ≈ U diag(s) Vᵀ` (Halko, Martinsson & Tropp 2011) of a dense
`m × n` GPU matrix using GEMM range sketches and orthogonalized power iterations.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Dense `m × n` GPU matrix.
- `config` — rSVD configuration specifying target rank `k`, oversampling `p`, and power iterations `q`.
- `out_u` — Receives newly allocated `m × k` dense left singular vectors `U`; free with `ls_dense_destroy()`.
- `out_s` — Receives newly allocated `ls_vec_t` of `k` descending singular values; free with `ls_vec_destroy()`.
- `out_vt` — Receives newly allocated `k × n` dense transposed right singular vectors `Vᵀ`; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, or `LS_ERR_DEVICE_ERROR`.

### `ls_equilibrate_csr`

```c
LS_API ls_status_t ls_equilibrate_csr(const ls_context_t* ctx, const ls_csr_t* a, const ls_equilibration_config_t* config, ls_vec_t** out_row_scale, ls_vec_t** out_col_scale);
```

Compute diagonal row and column equilibration vectors `d_r`, `d_c` such that
`diag(d_r) A diag(d_c)` is well-balanced in `ℓ_∞`, `ℓ₂`, `ℓ₁`, or MC64 norm
(Ruiz 2001, Duff & Koster 2001, Knight 2008).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Input `m × n` CSR matrix (unmodified).
- `config` — Optional equilibration config (`NULL` uses `ls_equilibration_config_default()`).
- `out_row_scale` — Receives newly allocated row scaling `ls_vec_t` of length `m`; free with `ls_vec_destroy()`.
- `out_col_scale` — Receives newly allocated column scaling `ls_vec_t` of length `n`; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, or `LS_ERR_DEVICE_ERROR`.

### `ls_rcm_order_csr`

```c
LS_API ls_status_t ls_rcm_order_csr(size_t n, const int32_t* row_ptr, const int32_t* col_ind, size_t* out_perm);
```

Compute a Reverse Cuthill-McKee (`RCM`; George & Liu 1981) bandwidth-reducing permutation
on the host directly from CSR sparsity arrays (`A + Aᵀ` graph).

**Parameters**

- `n` — Matrix dimension (`n × n`).
- `row_ptr` — Host CSR row offsets of length `n + 1`.
- `col_ind` — Host CSR column indices.
- `out_perm` — Caller-allocated host array of length `n` receiving the 0-based permutation.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_INVALID_CSR`.

### `ls_gehrd`

```c
LS_API ls_status_t ls_gehrd(const ls_context_t* ctx, const ls_dense_t* a, ls_dense_t** out_h, ls_vec_t** out_tau);
```

Reduce a general square dense matrix `A` to upper Hessenberg form `A = Q H Qᵀ` via blocked
Householder similarity transformations (LAPACK `GEHRD`; Golub & Van Loan 2013).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square `n × n` dense matrix (unmodified).
- `out_h` — Receives newly allocated `n × n` matrix holding upper Hessenberg `H` and packed Householder reflectors; free with `ls_dense_destroy()`.
- `out_tau` — Receives newly allocated `ls_vec_t` of Householder scalar factors `τ`; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gees`

```c
LS_API ls_status_t ls_gees(const ls_context_t* ctx, const ls_dense_t* a, ls_schur_job_t job, ls_dense_t** out_t, ls_dense_t** out_q, ls_vec_t** out_re, ls_vec_t** out_im);
```

Compute the real Schur decomposition `A = Q T Qᵀ` of a general square real dense matrix
(LAPACK `GEES`; Francis double-shift QR algorithm, Golub & Van Loan 2013), where `T` is
quasi-upper-triangular (1×1 real and 2×2 complex-conjugate diagonal blocks) and `Q` is orthogonal.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square `n × n` real dense matrix (unmodified).
- `job` — `LS_SCHUR_ONLY` or `LS_SCHUR_AND_VECTORS`.
- `out_t` — Receives newly allocated `n × n` real Schur factor `T`; free with `ls_dense_destroy()`.
- `out_q` — Receives newly allocated `n × n` orthogonal Schur vectors `Q` (may be `NULL` when `job == LS_SCHUR_ONLY`); free with `ls_dense_destroy()`.
- `out_re` — Receives newly allocated `ls_vec_t` of `n` eigenvalue real parts; free with `ls_vec_destroy()`.
- `out_im` — Receives newly allocated `ls_vec_t` of `n` eigenvalue imaginary parts; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_geev`

```c
LS_API ls_status_t ls_geev(const ls_context_t* ctx, const ls_dense_t* a, ls_geev_job_t job_vl, ls_geev_job_t job_vr, ls_vec_t** out_re, ls_vec_t** out_im, ls_dense_t** out_vl, ls_dense_t** out_vr);
```

Compute all eigenvalues `λ_j = re_j + i · im_j` and optionally left/right eigenvectors of a
general non-symmetric real `n × n` dense matrix (LAPACK `GEEV`; Golub & Van Loan 2013).
Complex conjugate eigenvector pairs are packed in consecutive real/imaginary columns (LAPACK convention).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square `n × n` real dense matrix (unmodified).
- `job_vl` — `LS_GEEV_NONE` or `LS_GEEV_COMPUTE` for left eigenvectors (`v_Lᴴ A = λ v_Lᴴ`).
- `job_vr` — `LS_GEEV_NONE` or `LS_GEEV_COMPUTE` for right eigenvectors (`A v_R = λ v_R`).
- `out_re` — Receives newly allocated `ls_vec_t` of `n` eigenvalue real parts; free with `ls_vec_destroy()`.
- `out_im` — Receives newly allocated `ls_vec_t` of `n` eigenvalue imaginary parts; free with `ls_vec_destroy()`.
- `out_vl` — Receives newly allocated `n × n` left eigenvectors (may be `NULL` if `job_vl == LS_GEEV_NONE`); free with `ls_dense_destroy()`.
- `out_vr` — Receives newly allocated `n × n` right eigenvectors (may be `NULL` if `job_vr == LS_GEEV_NONE`); free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_ldlt_factor`

```c
LS_API ls_status_t ls_dense_ldlt_factor(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* a, ls_dense_ldlt_t** out_solver);
```

Compute dense symmetric indefinite Bunch-Kaufman factorization `P A Pᵀ = L D Lᵀ` with
1×1 and 2×2 diagonal blocks (LAPACK `SYTRF`; Bunch & Kaufman 1977) on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle of symmetric `a` referenced (`LS_LOWER` or `LS_UPPER`).
- `a` — Square `n × n` symmetric dense matrix (unmodified).
- `out_solver` — Receives newly allocated factorized `ls_dense_ldlt_t` handle; free with `ls_dense_ldlt_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_ldlt_solve`

```c
LS_API ls_status_t ls_dense_ldlt_solve(const ls_context_t* ctx, ls_dense_ldlt_t* solver, const ls_vec_t* b, ls_vec_t* x);
```

Solve a dense symmetric indefinite system `A x = b` using a factorized `ls_dense_ldlt_t` handle
(LAPACK `SYTRS`).

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized `ls_dense_ldlt_t` handle.
- `b` — Right-hand side vector of length `n`.
- `x` — Pre-allocated output vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_ldlt_inertia`

```c
LS_API ls_status_t ls_dense_ldlt_inertia(const ls_dense_ldlt_t* solver, ls_inertia_t* out_inertia);
```

Query exact Sylvester inertia `(n₊, n₋, n₀)` of a factorized `ls_dense_ldlt_t` handle.

**Parameters**

- `solver` — Factorized `ls_dense_ldlt_t` handle.
- `out_inertia` — Receives eigenvalue sign counts.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_dense_ldlt_destroy`

```c
LS_API void        ls_dense_ldlt_destroy(ls_dense_ldlt_t* solver);
```

Destroy a `ls_dense_ldlt_t` handle. Passing `NULL` is a safe no-op.

**Parameters**

- `solver` — Dense `L D Lᵀ` handle (may be `NULL`).

### `ls_cholupdate`

```c
LS_API ls_status_t ls_cholupdate(const ls_context_t* ctx, ls_uplo_t uplo, ls_dense_t* factor, const ls_vec_t* x, ls_update_sign_t sign);
```

Rank-1 Cholesky factor update or downdate in-place (`O(n²)`; Gill et al. 1974): given Cholesky
factor `L` (`L Lᵀ = A`) or `U` (`Uᵀ U = A`), updates it to represent `A + x xᵀ` (`LS_UPDATE_ADD`)
or `A − x xᵀ` (`LS_UPDATE_SUB`) via Givens/hyperbolic rotations.

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle containing the Cholesky factor (`LS_LOWER` or `LS_UPPER`).
- `factor` — Square `n × n` Cholesky factor updated in-place.
- `x` — Update vector of length `n`.
- `sign` — `LS_UPDATE_ADD` (`+ x xᵀ`) or `LS_UPDATE_SUB` (`− x xᵀ`).

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE` (if downdate breaks SPD), `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_qrupdate_rank1`

```c
LS_API ls_status_t ls_qrupdate_rank1(const ls_context_t* ctx, ls_dense_t* q, ls_dense_t* r, const ls_vec_t* u, const ls_vec_t* v);
```

Rank-1 QR factorization update in-place (`O(m n)`; Daniel, Gragg, Kaufman & Stewart 1976):
given explicit factors `Q` (`m × m`) and upper-triangular `R` (`m × n`) with `A = Q R`,
updates `Q` and `R` in-place to factorize `A + u vᵀ = Q' R'`.

**Parameters**

- `ctx` — GPU execution context.
- `q` — Orthogonal `m × m` factor updated in-place.
- `r` — Upper-triangular `m × n` factor updated in-place.
- `u` — Left rank-1 vector of length `m`.
- `v` — Right rank-1 vector of length `n`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_syevd_strided_batched`

```c
LS_API ls_status_t ls_syevd_strided_batched(const ls_context_t* ctx, ls_uplo_t uplo, ls_eig_job_t job, const ls_batched_t* a, ls_batched_t** out_w, ls_batched_t** out_q);
```

Strided-batched symmetric eigensolver: computes `A_i Q_i = Q_i diag(w_i)` across all slices
`i ∈ [0, batch_count)` in parallel on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle of each symmetric `A_i` referenced (`LS_LOWER` or `LS_UPPER`).
- `job` — `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
- `a` — Batched square `n × n` symmetric matrices (unmodified).
- `out_w` — Receives newly allocated batched `n × 1` ascending eigenvalues; free with `ls_batched_destroy()`.
- `out_q` — Receives newly allocated batched `n × n` orthonormal eigenvectors (may be `NULL` when `job == LS_EIG_VALUES_ONLY`); free with `ls_batched_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gesvd_strided_batched`

```c
LS_API ls_status_t ls_gesvd_strided_batched(const ls_context_t* ctx, ls_svd_job_t job, const ls_batched_t* a, ls_batched_t** out_u, ls_batched_t** out_s, ls_batched_t** out_vt);
```

Strided-batched thin Singular Value Decomposition: computes `A_i = U_i diag(s_i) V_iᵀ`
across all `m × n` slices in parallel on GPU (`k = min(m, n)`).

**Parameters**

- `ctx` — GPU execution context.
- `job` — `LS_SVD_VALUES_ONLY` or `LS_SVD_THIN_VECTORS`.
- `a` — Batched `m × n` dense matrices (unmodified).
- `out_u` — Receives newly allocated batched `m × k` left singular vectors (may be `NULL` when `job == LS_SVD_VALUES_ONLY`); free with `ls_batched_destroy()`.
- `out_s` — Receives newly allocated batched `k × 1` singular values; free with `ls_batched_destroy()`.
- `out_vt` — Receives newly allocated batched `k × n` transposed right singular vectors (may be `NULL` when `job == LS_SVD_VALUES_ONLY`); free with `ls_batched_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

## Generic Sparse Operations, Banded & Production Direct Solvers {#generic-sparse-operations-banded-production-direct-solvers}

### `ls_sparse_vec_create_f32`

```c
LS_API ls_status_t ls_sparse_vec_create_f32(const ls_context_t* ctx, size_t size, size_t nnz, const int32_t* indices, const float* values, ls_sparse_vec_t** out_vec);
```

Create a single-precision (`f32`) GPU sparse vector storing `nnz` indexed entries in a
vector space of ambient length `size`.

**Parameters**

- `ctx` — GPU execution context.
- `size` — Ambient vector dimension `n`.
- `nnz` — Number of stored nonzero entries.
- `indices` — Host array of `nnz` 0-based `int32_t` indices (`0 <= indices[k] < size`).
- `values` — Host array of `nnz` `float` values.
- `out_vec` — Receives newly allocated sparse vector handle (caller frees via `ls_sparse_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_vec_create_f64`

```c
LS_API ls_status_t ls_sparse_vec_create_f64(const ls_context_t* ctx, size_t size, size_t nnz, const int32_t* indices, const double* values, ls_sparse_vec_t** out_vec);
```

Create a double-precision (`f64`) GPU sparse vector storing `nnz` indexed entries in a
vector space of ambient length `size`.

**Parameters**

- `ctx` — GPU execution context.
- `size` — Ambient vector dimension `n`.
- `nnz` — Number of stored nonzero entries.
- `indices` — Host array of `nnz` 0-based `int32_t` indices (`0 <= indices[k] < size`).
- `values` — Host array of `nnz` `double` values.
- `out_vec` — Receives newly allocated sparse vector handle (caller frees via `ls_sparse_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_vec_destroy`

```c
LS_API void        ls_sparse_vec_destroy(ls_sparse_vec_t* vec);
```

Destroy a GPU sparse vector handle and release its device buffers.

**Parameters**

- `vec` — Handle to destroy (`NULL` is a safe no-op).

### `ls_gather_vec`

```c
LS_API ls_status_t ls_gather_vec(const ls_context_t* ctx, const ls_vec_t* y, ls_sparse_vec_t* x);
```

Gather elements from a dense GPU vector `y` into the stored positions of sparse vector `x`:
`x.values[k] ← y[x.indices[k]]` for `k = 0 .. nnz - 1`.

**Parameters**

- `ctx` — GPU execution context.
- `y` — Source dense vector of length `size`.
- `x` — Destination sparse vector whose index pattern selects the gathered entries.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_scatter_vec`

```c
LS_API ls_status_t ls_scatter_vec(const ls_context_t* ctx, const ls_sparse_vec_t* x, ls_vec_t* y);
```

Scatter nonzero values from sparse vector `x` into dense GPU vector `y`:
`y[x.indices[k]] ← x.values[k]` for `k = 0 .. nnz - 1` (other entries of `y` are untouched).

**Parameters**

- `ctx` — GPU execution context.
- `x` — Source sparse vector.
- `y` — Destination dense vector of length `size`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_spvv`

```c
LS_API ls_status_t ls_spvv(const ls_context_t* ctx, const ls_sparse_vec_t* x, const ls_vec_t* y, double* out_val);
```

Compute the sparse-dense inner product `∑_{k} x.values[k] * y[x.indices[k]]` (`SpVV`).

**Parameters**

- `ctx` — GPU execution context.
- `x` — Sparse vector.
- `y` — Dense vector of matching ambient length and dtype.
- `out_val` — Receives the scalar dot product (widened to `double`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_spvec_axpby`

```c
LS_API ls_status_t ls_spvec_axpby(const ls_context_t* ctx, double alpha, const ls_sparse_vec_t* x, double beta, ls_vec_t* y);
```

Compute the sparse-dense scaled addition `y ← α x + β y` (`AXPBY`), scaling `y` by `β`
and accumulating `α x.values[k]` into `y[x.indices[k]]`.

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α`.
- `x` — Sparse vector `x`.
- `beta` — Scalar multiplier `β`.
- `y` — Input/output dense vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_spvec_rot`

```c
LS_API ls_status_t ls_spvec_rot(const ls_context_t* ctx, ls_sparse_vec_t* x, ls_vec_t* y, double c, double s);
```

Apply a Givens plane rotation `(c, s)` to a sparse vector `x` and dense vector `y` at the
nonzero positions of `x`: `[x_i; y_i] ← [c  s; -s  c] [x_i; y_i]`.

**Parameters**

- `ctx` — GPU execution context.
- `x` — Input/output sparse vector.
- `y` — Input/output dense vector.
- `c` — Cosine of the rotation angle.
- `s` — Sine of the rotation angle.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_spsm_op`

```c
LS_API ls_status_t ls_csr_spsm_op(const ls_context_t* ctx, const ls_csr_t* a, ls_uplo_t uplo, ls_diag_t diag, ls_transpose_t trans, double alpha, const ls_dense_t* b, ls_dense_t* x);
```

Solve a sparse triangular system with multiple dense right-hand sides (`SpSM`):
`op(A) X = α B`, where `A` is a square triangular CSR matrix and `B`, `X` are dense
`n × nrhs` matrices.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square triangular CSR matrix `A`.
- `uplo` — `LS_LOWER` or `LS_UPPER` triangle of `A`.
- `diag` — `LS_NON_UNIT` or `LS_UNIT` diagonal.
- `trans` — Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
- `alpha` — Scalar multiplier `α`.
- `b` — Dense right-hand side matrix `B` (`n × nrhs`).
- `x` — Dense output solution matrix `X` (`n × nrhs`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr_spsm`

```c
LS_API ls_status_t ls_zcsr_spsm(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_uplo_t uplo, ls_diag_t diag, ls_complex64_t alpha, const ls_complex_dense_t* b, ls_complex_dense_t* x);
```

Solve a complex sparse triangular system with multiple dense right-hand sides (`zSpSM`):
`A X = α B`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square triangular complex CSR matrix `A`.
- `uplo` — `LS_LOWER` or `LS_UPPER` triangle of `A`.
- `diag` — `LS_NON_UNIT` or `LS_UNIT` diagonal.
- `alpha` — Complex scalar multiplier `α`.
- `b` — Complex dense right-hand side matrix `B` (`n × nrhs`).
- `x` — Complex dense output solution matrix `X` (`n × nrhs`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_sddmm`

```c
LS_API ls_status_t ls_csr_sddmm(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_dense_t* a, const ls_dense_t* b, double beta, ls_csr_t* c);
```

Sampled Dense-Dense Matrix Multiplication (`SDDMM`):
`C ← α (op(A) op(B)) ⊙ spy(C) + β C`,
evaluating inner products of rows of `op(A)` and columns of `op(B)` only at the existing
sparsity positions of CSR matrix `C` (widely used in graph neural networks, attention,
and matrix completion).

**Parameters**

- `ctx` — GPU execution context.
- `trans_a` — Transpose operation on `A`.
- `trans_b` — Transpose operation on `B`.
- `alpha` — Scalar multiplier `α`.
- `a` — Left dense matrix `A`.
- `b` — Right dense matrix `B`.
- `beta` — Scalar multiplier `β`.
- `c` — Input/output CSR matrix `C` defining the sampling mask and storing results.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr_sddmm`

```c
LS_API ls_status_t ls_zcsr_sddmm(const ls_context_t* ctx, ls_complex_op_t op_a, ls_complex_op_t op_b, ls_complex64_t alpha, const ls_complex_dense_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_csr_t* c);
```

Complex Sampled Dense-Dense Matrix Multiplication (`zSDDMM`):
`C ← α (op(A) op(B)) ⊙ spy(C) + β C`.

**Parameters**

- `ctx` — GPU execution context.
- `op_a` — Complex operation (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`) on `A`.
- `op_b` — Complex operation on `B`.
- `alpha` — Complex scalar multiplier `α`.
- `a` — Left complex dense matrix `A`.
- `b` — Right complex dense matrix `B`.
- `beta` — Complex scalar multiplier `β`.
- `c` — Input/output complex CSR matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_to_csc`

```c
LS_API ls_status_t ls_csr_to_csc(const ls_context_t* ctx, const ls_csr_t* a, ls_csc_t** out_csc);
```

Convert a real GPU CSR matrix `A` into Compressed Sparse Column (`CSC`) format.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source CSR matrix.
- `out_csc` — Receives newly allocated CSC matrix handle (caller frees via `ls_csc_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csc_to_csr`

```c
LS_API ls_status_t ls_csc_to_csr(const ls_context_t* ctx, const ls_csc_t* a, ls_csr_t** out_csr);
```

Convert a real GPU CSC matrix `A` into Compressed Sparse Row (`CSR`) format.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source CSC matrix.
- `out_csr` — Receives newly allocated CSR matrix handle (caller frees via `ls_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csc_destroy`

```c
LS_API void        ls_csc_destroy(ls_csc_t* a);
```

Destroy a GPU CSC matrix handle and release its device buffers.

**Parameters**

- `a` — Handle to destroy (`NULL` is a safe no-op).

### `ls_csc_spmv`

```c
LS_API ls_status_t ls_csc_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csc_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Compute the sparse matrix-vector product `y ← α op(A) x + β y` for a real CSC matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `trans` — Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
- `alpha` — Scalar multiplier `α`.
- `a` — Input CSC matrix `A`.
- `x` — Input vector `x`.
- `beta` — Scalar multiplier `β`.
- `y` — Input/output vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csc_spmm`

```c
LS_API ls_status_t ls_csc_spmm(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csc_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
```

Compute the sparse matrix-dense matrix product `C ← α op(A) B + β C` for a real CSC matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `trans` — Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
- `alpha` — Scalar multiplier `α`.
- `a` — Input CSC matrix `A`.
- `b` — Input dense matrix `B`.
- `beta` — Scalar multiplier `β`.
- `c` — Input/output dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_to_coo`

```c
LS_API ls_status_t ls_csr_to_coo(const ls_context_t* ctx, const ls_csr_t* a, ls_coo_t** out_coo);
```

Convert a real GPU CSR matrix `A` into Coordinate (`COO`) triplet format.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source CSR matrix.
- `out_coo` — Receives newly allocated COO matrix handle (caller frees via `ls_coo_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_coo_to_csr`

```c
LS_API ls_status_t ls_coo_to_csr(const ls_context_t* ctx, const ls_coo_t* a, ls_csr_t** out_csr);
```

Convert a real GPU COO matrix `A` into Compressed Sparse Row (`CSR`) format.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source COO matrix.
- `out_csr` — Receives newly allocated CSR matrix handle (caller frees via `ls_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_coo_destroy`

```c
LS_API void        ls_coo_destroy(ls_coo_t* a);
```

Destroy a GPU COO matrix handle and release its device buffers.

**Parameters**

- `a` — Handle to destroy (`NULL` is a safe no-op).

### `ls_coo_spmv`

```c
LS_API ls_status_t ls_coo_spmv(const ls_context_t* ctx, double alpha, const ls_coo_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Compute the sparse matrix-vector product `y ← α A x + β y` for a real COO matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α`.
- `a` — Input COO matrix `A`.
- `x` — Input vector `x`.
- `beta` — Scalar multiplier `β`.
- `y` — Input/output vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_to_dense`

```c
LS_API ls_status_t ls_csr_to_dense(const ls_context_t* ctx, const ls_csr_t* a, ls_dense_t** out_dense);
```

Convert a real GPU CSR matrix `A` into a column-major dense matrix.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source CSR matrix.
- `out_dense` — Receives newly allocated dense matrix (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_to_csr`

```c
LS_API ls_status_t ls_dense_to_csr(const ls_context_t* ctx, const ls_dense_t* a, double tol, ls_csr_t** out_csr);
```

Convert a real dense GPU matrix `A` into CSR format, retaining all entries with `|A_ij| > tol`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source dense matrix.
- `tol` — Drop threshold (`>= 0.0`; entries with `|A_ij| <= tol` are omitted).
- `out_csr` — Receives newly allocated CSR matrix (caller frees via `ls_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr_to_dense`

```c
LS_API ls_status_t ls_zcsr_to_dense(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_dense_t** out_dense);
```

Convert a complex GPU CSR matrix `A` into a column-major complex dense matrix.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source complex CSR matrix.
- `out_dense` — Receives newly allocated complex dense matrix (caller frees via `ls_complex_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zdense_to_csr`

```c
LS_API ls_status_t ls_zdense_to_csr(const ls_context_t* ctx, const ls_complex_dense_t* a, double tol, ls_complex_csr_t** out_csr);
```

Convert a complex dense GPU matrix `A` into complex CSR format, retaining all entries with
`|A_ij| > tol`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source complex dense matrix.
- `tol` — Magnitude drop threshold (`>= 0.0`).
- `out_csr` — Receives newly allocated complex CSR matrix (caller frees via `ls_complex_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_prune`

```c
LS_API ls_status_t ls_csr_prune(const ls_context_t* ctx, const ls_csr_t* a, double tol, ls_csr_t** out_csr);
```

Produce a pruned copy of a real CSR matrix `A` by dropping all entries with `|A_ij| <= tol`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source CSR matrix.
- `tol` — Drop threshold (`>= 0.0`).
- `out_csr` — Receives newly allocated pruned CSR matrix (caller frees via `ls_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_sorted_copy`

```c
LS_API ls_status_t ls_csr_sorted_copy(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_csr);
```

Produce a copy of a real CSR matrix `A` with column indices sorted in strictly ascending
order within every row.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source CSR matrix.
- `out_csr` — Receives newly allocated row-sorted CSR matrix (caller frees via `ls_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr_transpose`

```c
LS_API ls_status_t ls_zcsr_transpose(const ls_context_t* ctx, const ls_complex_csr_t* a, int conj, ls_complex_csr_t** out_at);
```

Compute the explicit transpose `Aᵀ` (`conj == 0`) or conjugate transpose `Aᴴ` (`conj != 0`)
of a complex CSR matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source complex CSR matrix (`m × n`).
- `conj` — Non-zero to conjugate entries (`Aᴴ`), zero for unconjugated transpose (`Aᵀ`).
- `out_at` — Receives newly allocated complex CSR matrix (`n × m`; caller frees via `ls_complex_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr_geam`

```c
LS_API ls_status_t ls_zcsr_geam(const ls_context_t* ctx, ls_complex64_t alpha, const ls_complex_csr_t* a, ls_complex64_t beta, const ls_complex_csr_t* b, ls_complex_csr_t** out_c);
```

Compute the complex sparse linear combination `C = α A + β B` of two conforming complex
CSR matrices.

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Complex scalar multiplier `α`.
- `a` — First complex CSR matrix `A`.
- `beta` — Complex scalar multiplier `β`.
- `b` — Second complex CSR matrix `B`.
- `out_c` — Receives newly allocated complex CSR matrix `C` (caller frees via `ls_complex_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr_spgemm`

```c
LS_API ls_status_t ls_zcsr_spgemm(const ls_context_t* ctx, const ls_complex_csr_t* a, const ls_complex_csr_t* b, ls_complex_csr_t** out_c);
```

Compute the complex sparse-sparse matrix product `C = A B` (`zSpGEMM`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Left complex CSR matrix `A` (`m × k`).
- `b` — Right complex CSR matrix `B` (`k × n`).
- `out_c` — Receives newly allocated complex CSR matrix `C` (`m × n`; caller frees via `ls_complex_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csc_from_csr`

```c
LS_API ls_status_t ls_complex_csc_from_csr(const ls_context_t* ctx, const ls_complex_csr_t* a, ls_complex_csc_t** out_csc);
```

Convert a complex GPU CSR matrix `A` into complex Compressed Sparse Column (`CSC`) format.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source complex CSR matrix.
- `out_csc` — Receives newly allocated complex CSC handle (caller frees via `ls_complex_csc_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csc_destroy`

```c
LS_API void        ls_complex_csc_destroy(ls_complex_csc_t* a);
```

Destroy a complex GPU CSC matrix handle.

**Parameters**

- `a` — Handle to destroy (`NULL` is a safe no-op).

### `ls_zcsc_spmv`

```c
LS_API ls_status_t ls_zcsc_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csc_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
```

Compute the complex CSC matrix-vector product `y ← α op(A) x + β y`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Complex operation (`LS_COMPLEX_NO_TRANS`, `LS_COMPLEX_TRANS`, or `LS_COMPLEX_CONJ_TRANS`).
- `alpha` — Complex scalar `α`.
- `a` — Input complex CSC matrix `A`.
- `x` — Input complex vector `x`.
- `beta` — Complex scalar `β`.
- `y` — Input/output complex vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsc_spmm`

```c
LS_API ls_status_t ls_zcsc_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csc_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);
```

Compute the complex CSC matrix-dense matrix product `C ← α op(A) B + β C`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Complex operation on `A`.
- `alpha` — Complex scalar `α`.
- `a` — Input complex CSC matrix `A`.
- `b` — Input complex dense matrix `B`.
- `beta` — Complex scalar `β`.
- `c` — Input/output complex dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_bsr_create_f32`

```c
LS_API ls_status_t ls_complex_bsr_create_f32(const ls_context_t* ctx, size_t mb, size_t nb, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const float* re, const float* im, ls_complex_bsr_t** out_bsr);
```

Create a single-precision complex (`c32`, split real/imaginary arrays) GPU Block Sparse
Row (`BSR`) matrix with uniform `block_size × block_size` dense blocks.

**Parameters**

- `ctx` — GPU execution context.
- `mb` — Number of block rows (matrix has `mb * block_size` rows).
- `nb` — Number of block columns (matrix has `nb * block_size` columns).
- `block_size` — Dense block dimension `b >= 1`.
- `row_ptr` — Host array of `mb + 1` block-row offsets (`nnzb = row_ptr[mb]`).
- `col_ind` — Host array of `nnzb` 0-based block-column indices.
- `re` — Host array of `nnzb * block_size * block_size` real parts (`float`).
- `im` — Host array of `nnzb * block_size * block_size` imaginary parts (`float`).
- `out_bsr` — Receives newly allocated complex BSR handle (caller frees via `ls_complex_bsr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_bsr_create_f64`

```c
LS_API ls_status_t ls_complex_bsr_create_f64(const ls_context_t* ctx, size_t mb, size_t nb, size_t block_size, const int32_t* row_ptr, const int32_t* col_ind, const double* re, const double* im, ls_complex_bsr_t** out_bsr);
```

Create a double-precision complex (`c64`, split real/imaginary arrays) GPU Block Sparse
Row (`BSR`) matrix with uniform `block_size × block_size` dense blocks.

**Parameters**

- `ctx` — GPU execution context.
- `mb` — Number of block rows.
- `nb` — Number of block columns.
- `block_size` — Dense block dimension `b >= 1`.
- `row_ptr` — Host array of `mb + 1` block-row offsets (`nnzb = row_ptr[mb]`).
- `col_ind` — Host array of `nnzb` 0-based block-column indices.
- `re` — Host array of `nnzb * block_size * block_size` real parts (`double`).
- `im` — Host array of `nnzb * block_size * block_size` imaginary parts (`double`).
- `out_bsr` — Receives newly allocated complex BSR handle (caller frees via `ls_complex_bsr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_bsr_destroy`

```c
LS_API void        ls_complex_bsr_destroy(ls_complex_bsr_t* a);
```

Destroy a complex GPU BSR matrix handle.

**Parameters**

- `a` — Handle to destroy (`NULL` is a safe no-op).

### `ls_zbsr_spmv`

```c
LS_API ls_status_t ls_zbsr_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_bsr_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
```

Compute the complex BSR matrix-vector product `y ← α op(A) x + β y`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Complex operation on `A`.
- `alpha` — Complex scalar `α`.
- `a` — Input complex BSR matrix `A`.
- `x` — Input complex vector `x`.
- `beta` — Complex scalar `β`.
- `y` — Input/output complex vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zbsr_spmm`

```c
LS_API ls_status_t ls_zbsr_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_bsr_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);
```

Compute the complex BSR matrix-dense matrix product `C ← α op(A) B + β C`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Complex operation on `A`.
- `alpha` — Complex scalar `α`.
- `a` — Input complex BSR matrix `A`.
- `b` — Input complex dense matrix `B`.
- `beta` — Complex scalar `β`.
- `c` — Input/output complex dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csr64_create_f32`

```c
LS_API ls_status_t ls_complex_csr64_create_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_ind, const float* re, const float* im, ls_complex_csr64_t** out_csr);
```

Create a single-precision complex (`c32`) GPU 64-bit indexed CSR matrix from split real
and imaginary arrays.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `nnz` — Number of stored nonzeros.
- `row_ptr` — Host array of `nrows + 1` `int64_t` offsets.
- `col_ind` — Host array of `nnz` `int64_t` column indices.
- `re` — Host array of `nnz` real parts (`float`).
- `im` — Host array of `nnz` imaginary parts (`float`).
- `out_csr` — Receives newly allocated complex 64-bit CSR handle (caller frees via `ls_complex_csr64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csr64_create_f64`

```c
LS_API ls_status_t ls_complex_csr64_create_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, size_t nnz, const int64_t* row_ptr, const int64_t* col_ind, const double* re, const double* im, ls_complex_csr64_t** out_csr);
```

Create a double-precision complex (`c64`) GPU 64-bit indexed CSR matrix from split real
and imaginary arrays.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `nnz` — Number of stored nonzeros.
- `row_ptr` — Host array of `nrows + 1` `int64_t` offsets.
- `col_ind` — Host array of `nnz` `int64_t` column indices.
- `re` — Host array of `nnz` real parts (`double`).
- `im` — Host array of `nnz` imaginary parts (`double`).
- `out_csr` — Receives newly allocated complex 64-bit CSR handle (caller frees via `ls_complex_csr64_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_complex_csr64_destroy`

```c
LS_API void        ls_complex_csr64_destroy(ls_complex_csr64_t* a);
```

Destroy a complex 64-bit GPU CSR matrix handle.

**Parameters**

- `a` — Handle to destroy (`NULL` is a safe no-op).

### `ls_zcsr64_spmv`

```c
LS_API ls_status_t ls_zcsr64_spmv(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr64_t* a, const ls_complex_vec_t* x, ls_complex64_t beta, ls_complex_vec_t* y);
```

Compute the complex 64-bit CSR matrix-vector product `y ← α op(A) x + β y`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Complex operation on `A`.
- `alpha` — Complex scalar `α`.
- `a` — Input complex 64-bit CSR matrix `A`.
- `x` — Input complex vector `x`.
- `beta` — Complex scalar `β`.
- `y` — Input/output complex vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zcsr64_spmm`

```c
LS_API ls_status_t ls_zcsr64_spmm(const ls_context_t* ctx, ls_complex_op_t op, ls_complex64_t alpha, const ls_complex_csr64_t* a, const ls_complex_dense_t* b, ls_complex64_t beta, ls_complex_dense_t* c);
```

Compute the complex 64-bit CSR matrix-dense matrix product `C ← α op(A) B + β C`.

**Parameters**

- `ctx` — GPU execution context.
- `op` — Complex operation on `A`.
- `alpha` — Complex scalar `α`.
- `a` — Input complex 64-bit CSR matrix `A`.
- `b` — Input complex dense matrix `B`.
- `beta` — Complex scalar `β`.
- `c` — Input/output complex dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gtsv2_nopivot`

```c
LS_API ls_status_t ls_gtsv2_nopivot(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x);
```

Solve a real tridiagonal system `T x = b` of order `m` without pivoting using parallel
cyclic reduction / Thomas elimination (suitable for diagonally dominant or SPD systems;
cuSPARSE `gtsv2_nopivot` parity).

**Parameters**

- `ctx` — GPU execution context.
- `m` — System dimension `m`.
- `dl` — Lower sub-diagonal vector of length `m` (`dl[0]` unused).
- `d` — Main diagonal vector of length `m`.
- `du` — Upper super-diagonal vector of length `m` (`du[m-1]` unused).
- `x` — Right-hand side `b` on entry, overwritten in place with solution `x` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gtsv2_nopivot_strided_batch`

```c
LS_API ls_status_t ls_gtsv2_nopivot_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x, size_t batch_count, size_t batch_stride);
```

Solve a strided batch of `batch_count` independent real tridiagonal systems of order `m`
without pivoting (`gtsv2StridedBatch_nopivot` parity; ideal for ADI PDE sweeps).

**Parameters**

- `ctx` — GPU execution context.
- `m` — Order of each tridiagonal system.
- `dl` — Packed lower diagonals (length `>= (batch_count - 1) * batch_stride + m`).
- `d` — Packed main diagonals.
- `du` — Packed upper diagonals.
- `x` — Packed right-hand sides on entry, overwritten with solutions on exit.
- `batch_count` — Number of tridiagonal systems in the batch.
- `batch_stride` — Element stride between consecutive systems (`>= m`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gtsv2`

```c
LS_API ls_status_t ls_gtsv2(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x);
```

Solve a general real tridiagonal system `T x = b` of order `m` with partial pivoting for
numerical stability on non-diagonally-dominant systems (cuSPARSE `gtsv2` parity).

**Parameters**

- `ctx` — GPU execution context.
- `m` — System dimension `m`.
- `dl` — Lower sub-diagonal vector of length `m` (`dl[0]` unused).
- `d` — Main diagonal vector of length `m`.
- `du` — Upper super-diagonal vector of length `m` (`du[m-1]` unused).
- `x` — Right-hand side `b` on entry, overwritten in place with solution `x` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gtsv2_strided_batch`

```c
LS_API ls_status_t ls_gtsv2_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, ls_vec_t* x, size_t batch_count, size_t batch_stride);
```

Solve a strided batch of `batch_count` general real tridiagonal systems of order `m`
with partial pivoting.

**Parameters**

- `ctx` — GPU execution context.
- `m` — Order of each tridiagonal system.
- `dl` — Packed lower diagonals.
- `d` — Packed main diagonals.
- `du` — Packed upper diagonals.
- `x` — Packed right-hand sides on entry, overwritten with solutions on exit.
- `batch_count` — Number of tridiagonal systems in the batch.
- `batch_stride` — Element stride between consecutive systems (`>= m`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgtsv2_nopivot`

```c
LS_API ls_status_t ls_zgtsv2_nopivot(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x);
```

Solve a complex tridiagonal system `T x = b` of order `m` without pivoting.

**Parameters**

- `ctx` — GPU execution context.
- `m` — System dimension `m`.
- `dl` — Complex lower sub-diagonal vector of length `m`.
- `d` — Complex main diagonal vector of length `m`.
- `du` — Complex upper super-diagonal vector of length `m`.
- `x` — Complex right-hand side `b` on entry, overwritten with solution `x` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgtsv2_nopivot_strided_batch`

```c
LS_API ls_status_t ls_zgtsv2_nopivot_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);
```

Solve a strided batch of `batch_count` complex tridiagonal systems of order `m` without
pivoting.

**Parameters**

- `ctx` — GPU execution context.
- `m` — Order of each tridiagonal system.
- `dl` — Packed complex lower diagonals.
- `d` — Packed complex main diagonals.
- `du` — Packed complex upper diagonals.
- `x` — Packed complex right-hand sides on entry, overwritten with solutions on exit.
- `batch_count` — Number of tridiagonal systems in the batch.
- `batch_stride` — Element stride between consecutive systems (`>= m`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgtsv2`

```c
LS_API ls_status_t ls_zgtsv2(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x);
```

Solve a general complex tridiagonal system `T x = b` of order `m` with partial pivoting.

**Parameters**

- `ctx` — GPU execution context.
- `m` — System dimension `m`.
- `dl` — Complex lower sub-diagonal vector of length `m`.
- `d` — Complex main diagonal vector of length `m`.
- `du` — Complex upper super-diagonal vector of length `m`.
- `x` — Complex right-hand side `b` on entry, overwritten with solution `x` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgtsv2_strided_batch`

```c
LS_API ls_status_t ls_zgtsv2_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);
```

Solve a strided batch of `batch_count` general complex tridiagonal systems of order `m`
with partial pivoting.

**Parameters**

- `ctx` — GPU execution context.
- `m` — Order of each tridiagonal system.
- `dl` — Packed complex lower diagonals.
- `d` — Packed complex main diagonals.
- `du` — Packed complex upper diagonals.
- `x` — Packed complex right-hand sides on entry, overwritten with solutions on exit.
- `batch_count` — Number of tridiagonal systems in the batch.
- `batch_stride` — Element stride between consecutive systems (`>= m`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gpsv_strided_batch`

```c
LS_API ls_status_t ls_gpsv_strided_batch(const ls_context_t* ctx, size_t m, const ls_vec_t* ds, const ls_vec_t* dl, const ls_vec_t* d, const ls_vec_t* du, const ls_vec_t* dw, ls_vec_t* x, size_t batch_count, size_t batch_stride);
```

Solve a strided batch of `batch_count` real pentadiagonal linear systems of order `m`
(diagonals at offsets `-2, -1, 0, +1, +2`; cuSPARSE `gpsvInterleavedBatch` / `gpsv` parity).

**Parameters**

- `ctx` — GPU execution context.
- `m` — Order of each pentadiagonal system.
- `ds` — Packed second lower sub-diagonals (offset `-2`; first 2 entries per slice unused).
- `dl` — Packed first lower sub-diagonals (offset `-1`; first entry per slice unused).
- `d` — Packed main diagonals (offset `0`).
- `du` — Packed first upper super-diagonals (offset `+1`; last entry per slice unused).
- `dw` — Packed second upper super-diagonals (offset `+2`; last 2 entries per slice unused).
- `x` — Packed right-hand sides on entry, overwritten with solutions on exit.
- `batch_count` — Number of pentadiagonal systems in the batch.
- `batch_stride` — Element stride between consecutive systems (`>= m`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_zgpsv_strided_batch`

```c
LS_API ls_status_t ls_zgpsv_strided_batch(const ls_context_t* ctx, size_t m, const ls_complex_vec_t* ds, const ls_complex_vec_t* dl, const ls_complex_vec_t* d, const ls_complex_vec_t* du, const ls_complex_vec_t* dw, ls_complex_vec_t* x, size_t batch_count, size_t batch_stride);
```

Solve a strided batch of `batch_count` complex pentadiagonal linear systems of order `m`.

**Parameters**

- `ctx` — GPU execution context.
- `m` — Order of each pentadiagonal system.
- `ds` — Packed complex second lower sub-diagonals (offset `-2`).
- `dl` — Packed complex first lower sub-diagonals (offset `-1`).
- `d` — Packed complex main diagonals (offset `0`).
- `du` — Packed complex first upper super-diagonals (offset `+1`).
- `dw` — Packed complex second upper super-diagonals (offset `+2`).
- `x` — Packed complex right-hand sides on entry, overwritten with solutions on exit.
- `batch_count` — Number of pentadiagonal systems in the batch.
- `batch_stride` — Element stride between consecutive systems (`>= m`).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_memory_estimates`

```c
LS_API ls_status_t ls_sparse_cholesky_memory_estimates(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_memory_estimate_t* out_est);
```

Query estimated host and device memory footprints for an analyzed sparse Cholesky solver
(cuDSS `MEMORY_ESTIMATES` parity).

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed sparse Cholesky solver handle.
- `out_est` — Output struct populated with permanent, peak, and hybrid memory estimates in bytes.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_sparse_cholesky_factor_nnz`

```c
LS_API ls_status_t ls_sparse_cholesky_factor_nnz(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, size_t* out_nnz);
```

Query the number of stored nonzeros `nnz(L)` in the symbolic/numeric sparse Cholesky factor.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed sparse Cholesky solver handle.
- `out_nnz` — Receives `nnz(L)`.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_sparse_cholesky_extract_diag`

```c
LS_API ls_status_t ls_sparse_cholesky_extract_diag(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_vec_t** out_diag);
```

Extract the diagonal vector `diag(L)` of a factorized sparse Cholesky solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse Cholesky solver handle.
- `out_diag` — Receives newly allocated vector containing `diag(L)` (caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT` if not factorized, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_logdet`

```c
LS_API ls_status_t ls_sparse_cholesky_logdet(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_logdet_result_t* out_logdet);
```

Compute the log-determinant `log det(A) = 2 ∑ log(L_ii)` from a factorized sparse Cholesky
solver in `O(n)` time without overflow.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse Cholesky solver handle.
- `out_logdet` — Output struct populated with `log_abs_det` and `sign = +1`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_selected_diag_inv`

```c
LS_API ls_status_t ls_sparse_cholesky_selected_diag_inv(const ls_context_t* ctx, const ls_sparse_cholesky_t* solver, ls_vec_t** out_diag_inv);
```

Compute the exact diagonal of the inverse `diag(A⁻¹)` from a factorized sparse Cholesky
solver using the Takahashi recursion (Takahashi, Fagan & Chin 1973; Erisman & Tinney 1975)
at cost comparable to a single factorization (used for marginal variances in Gaussian
processes, GMRFs, and uncertainty quantification).

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse Cholesky solver handle.
- `out_diag_inv` — Receives newly allocated vector containing `diag(A⁻¹)` in original matrix ordering (caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_factorize_shifted`

```c
LS_API ls_status_t ls_sparse_cholesky_factorize_shifted(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, double sigma);
```

Factorize the diagonally shifted SPD matrix `A + σ I` reusing the existing symbolic analysis
in `solver` without modifying `A` (ideal for Levenberg-Marquardt, shift-and-invert, and
Tikhonov regularization).

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed sparse Cholesky solver handle.
- `a` — Original sparse CSR matrix `A`.
- `sigma` — Scalar diagonal shift `σ`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_factorize_shifted_diag`

```c
LS_API ls_status_t ls_sparse_cholesky_factorize_shifted_diag(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_vec_t* d_shift);
```

Factorize the vector-shifted SPD matrix `A + diag(d_shift)` reusing the existing symbolic
analysis in `solver` (ideal for interior-point methods and diagonally scaled LM).

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed sparse Cholesky solver handle.
- `a` — Original sparse CSR matrix `A`.
- `d_shift` — Vector of length `n` added to the main diagonal of `A`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_solve_refined`

```c
LS_API ls_status_t ls_sparse_cholesky_solve_refined(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);
```

Solve `A x = b` with built-in iterative refinement using a factorized sparse Cholesky
solver, computing residuals against the original matrix `A` to restore full backward
accuracy.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse Cholesky solver handle.
- `a` — Original CSR matrix `A`.
- `b` — Right-hand side vector `b`.
- `x` — Output refined solution vector `x`.
- `config` — Optional IR config (`NULL` uses `ls_ir_config_default()`).
- `out_report` — Optional refinement report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_solve_mat_refined`

```c
LS_API ls_status_t ls_sparse_cholesky_solve_mat_refined(const ls_context_t* ctx, ls_sparse_cholesky_t* solver, const ls_csr_t* a, const ls_dense_t* b, ls_dense_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);
```

Solve `A X = B` for multiple dense right-hand sides with built-in iterative refinement
using a factorized sparse Cholesky solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse Cholesky solver handle.
- `a` — Original CSR matrix `A`.
- `b` — Dense right-hand side matrix `B` (`n × nrhs`).
- `x` — Dense output refined solution matrix `X` (`n × nrhs`).
- `config` — Optional IR config (`NULL` uses `ls_ir_config_default()`).
- `out_report` — Optional refinement report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_memory_estimates`

```c
LS_API ls_status_t ls_sparse_ldlt_memory_estimates(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_memory_estimate_t* out_est);
```

Query estimated host and device memory footprints for an analyzed sparse `L D Lᵀ` solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed sparse `LDLᵀ` solver handle.
- `out_est` — Output struct populated with memory estimates in bytes.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_sparse_ldlt_factor_nnz`

```c
LS_API ls_status_t ls_sparse_ldlt_factor_nnz(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, size_t* out_nnz);
```

Query the number of stored nonzeros `nnz(L)` in an analyzed/factorized sparse `L D Lᵀ` solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Sparse `LDLᵀ` solver handle.
- `out_nnz` — Receives `nnz(L)`.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_sparse_ldlt_logdet`

```c
LS_API ls_status_t ls_sparse_ldlt_logdet(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_logdet_result_t* out_logdet);
```

Compute `(log |det(A)|, sign(det(A)))` from the 1×1 and 2×2 block-diagonal factor `D` of a
factorized sparse `L D Lᵀ` solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse `LDLᵀ` solver handle.
- `out_logdet` — Output struct populated with `log_abs_det` and `sign` (`-1`, `0`, or `+1`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_selected_diag_inv`

```c
LS_API ls_status_t ls_sparse_ldlt_selected_diag_inv(const ls_context_t* ctx, const ls_sparse_ldlt_t* solver, ls_vec_t** out_diag_inv);
```

Compute the exact diagonal of the inverse `diag(A⁻¹)` from a factorized sparse `L D Lᵀ`
solver via the Takahashi selected-inversion recursion.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse `LDLᵀ` solver handle.
- `out_diag_inv` — Receives newly allocated vector containing `diag(A⁻¹)` (caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_factorize_shifted`

```c
LS_API ls_status_t ls_sparse_ldlt_factorize_shifted(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, double sigma, ls_inertia_t* out_inertia);
```

Factorize the shifted symmetric matrix `A + σ I` via sparse `L D Lᵀ` reusing the existing
symbolic analysis, and optionally return the exact inertia (useful for Sylvester's law
eigenvalue counting / spectrum slicing).

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed sparse `LDLᵀ` solver handle.
- `a` — Original symmetric CSR matrix `A`.
- `sigma` — Scalar diagonal shift `σ`.
- `out_inertia` — Optional output receiving inertia of `A + σ I` (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_ldlt_solve_refined`

```c
LS_API ls_status_t ls_sparse_ldlt_solve_refined(const ls_context_t* ctx, ls_sparse_ldlt_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);
```

Solve `A x = b` with built-in iterative refinement using a factorized sparse `L D Lᵀ` solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse `LDLᵀ` solver handle.
- `a` — Original symmetric CSR matrix `A`.
- `b` — Right-hand side vector `b`.
- `x` — Output refined solution vector `x`.
- `config` — Optional IR config (`NULL` uses `ls_ir_config_default()`).
- `out_report` — Optional refinement report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_memory_estimates`

```c
LS_API ls_status_t ls_sparse_lu_memory_estimates(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_memory_estimate_t* out_est);
```

Query estimated host and device memory footprints for an analyzed sparse LU solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed sparse LU solver handle.
- `out_est` — Output struct populated with memory estimates in bytes.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_sparse_lu_factor_nnz`

```c
LS_API ls_status_t ls_sparse_lu_factor_nnz(const ls_context_t* ctx, const ls_sparse_lu_t* solver, size_t* out_nnz);
```

Query the total number of stored nonzeros `nnz(L) + nnz(U)` in a sparse LU solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Sparse LU solver handle.
- `out_nnz` — Receives `nnz(L) + nnz(U)`.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_sparse_lu_extract_diag`

```c
LS_API ls_status_t ls_sparse_lu_extract_diag(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_vec_t** out_diag);
```

Extract the diagonal vector `diag(U)` of a factorized sparse LU solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse LU solver handle.
- `out_diag` — Receives newly allocated vector containing `diag(U)` (caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_logdet`

```c
LS_API ls_status_t ls_sparse_lu_logdet(const ls_context_t* ctx, const ls_sparse_lu_t* solver, ls_logdet_result_t* out_logdet);
```

Compute `(log |det(A)|, sign(det(A)))` from `diag(U)` and the permutation parities of a
factorized sparse LU solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse LU solver handle.
- `out_logdet` — Output struct populated with `log_abs_det` and `sign`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_factorize_shifted`

```c
LS_API ls_status_t ls_sparse_lu_factorize_shifted(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a, double sigma);
```

Factorize the diagonally shifted matrix `A + σ I` via sparse LU reusing the existing
symbolic structure in `solver`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed sparse LU solver handle.
- `a` — Original sparse CSR matrix `A`.
- `sigma` — Scalar diagonal shift `σ`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_lu_solve_refined`

```c
LS_API ls_status_t ls_sparse_lu_solve_refined(const ls_context_t* ctx, ls_sparse_lu_t* solver, const ls_csr_t* a, const ls_vec_t* b, ls_vec_t* x, const ls_ir_config_t* config, ls_ir_report_t* out_report);
```

Solve `A x = b` with built-in iterative refinement using a factorized sparse LU solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized sparse LU solver handle.
- `a` — Original sparse CSR matrix `A`.
- `b` — Right-hand side vector `b`.
- `x` — Output refined solution vector `x`.
- `config` — Optional IR config (`NULL` uses `ls_ir_config_default()`).
- `out_report` — Optional refinement report (`NULL` ignored).

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_schur_analyze`

```c
LS_API ls_status_t ls_sparse_schur_analyze(const ls_context_t* ctx, const ls_csr_t* a, const size_t* schur_indices, size_t num_schur, ls_schur_factor_kind_t kind, ls_ordering_t ordering, ls_sparse_schur_t** out_solver);
```

Perform symbolic analysis for partial sparse elimination computing the Schur complement
`S = A_SS - A_SI A_II⁻¹ A_IS` over the designated interface/Schur degrees of freedom
`schur_indices` (used in substructuring, domain decomposition, and bundle adjustment).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square sparse CSR matrix `A` (`n × n`).
- `schur_indices` — Host array of `num_schur` distinct 0-based DOF indices belonging to `S`.
- `num_schur` — Number of Schur-complement variables `|S|`.
- `kind` — Interior factorization type (`LS_SCHUR_CHOLESKY`, `LS_SCHUR_LDLT`, or `LS_SCHUR_LU`).
- `ordering` — Fill-reducing ordering for the interior block `A_II`.
- `out_solver` — Receives newly allocated Schur solver handle (caller frees via `ls_sparse_schur_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_schur_factorize`

```c
LS_API ls_status_t ls_sparse_schur_factorize(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_csr_t* a);
```

Factorize the interior block `A_II` and assemble the Schur complement
`S = A_SS - A_SI A_II⁻¹ A_IS` numerically.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed Schur solver handle.
- `a` — Sparse CSR matrix `A` matching the analyzed sparsity pattern.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_schur_complement_dense`

```c
LS_API ls_status_t ls_sparse_schur_complement_dense(const ls_context_t* ctx, const ls_sparse_schur_t* solver, ls_dense_t** out_schur);
```

Retrieve the assembled Schur complement `S` as a dense `|S| × |S|` GPU matrix.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized Schur solver handle.
- `out_schur` — Receives newly allocated dense matrix `S` (caller frees via `ls_dense_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_schur_complement_csr`

```c
LS_API ls_status_t ls_sparse_schur_complement_csr(const ls_context_t* ctx, const ls_sparse_schur_t* solver, double tol, ls_csr_t** out_schur);
```

Retrieve the assembled Schur complement `S` as a sparse CSR matrix, pruning entries with
`|S_ij| <= tol`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized Schur solver handle.
- `tol` — Drop tolerance (`>= 0.0`).
- `out_schur` — Receives newly allocated CSR matrix `S` (caller frees via `ls_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_schur_forward_eliminate`

```c
LS_API ls_status_t ls_sparse_schur_forward_eliminate(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_vec_t* b, ls_vec_t** out_rhs_s);
```

Perform forward Schur elimination on a full right-hand side `b = [b_I; b_S]`, returning
the reduced right-hand side `b̃_S = b_S - A_SI A_II⁻¹ b_I` of length `|S|`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized Schur solver handle.
- `b` — Full right-hand side vector `b` of length `n`.
- `out_rhs_s` — Receives newly allocated reduced RHS vector `b̃_S` of length `|S|` (caller frees via `ls_vec_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_schur_back_substitute`

```c
LS_API ls_status_t ls_sparse_schur_back_substitute(const ls_context_t* ctx, ls_sparse_schur_t* solver, const ls_vec_t* b, const ls_vec_t* x_s, ls_vec_t* x_full);
```

Back-substitute a solved Schur interface vector `x_S` (satisfying `S x_S = b̃_S`) to
recover the complete solution `x_full = [A_II⁻¹ (b_I - A_IS x_S); x_S]`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized Schur solver handle.
- `b` — Full right-hand side vector `b` of length `n`.
- `x_s` — Solved Schur interface vector `x_S` of length `|S|`.
- `x_full` — Pre-allocated output vector of length `n` receiving the full solution `x`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_schur_destroy`

```c
LS_API void        ls_sparse_schur_destroy(ls_sparse_schur_t* solver);
```

Destroy a sparse Schur complement solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_batched_sparse_cholesky_analyze_uniform`

```c
LS_API ls_status_t ls_batched_sparse_cholesky_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, ls_ordering_t ordering, ls_batched_sparse_cholesky_t** out_solver);
```

Perform shared symbolic analysis for a uniform batch of `batch_size` SPD sparse matrices
sharing the sparsity pattern of `template_mat` (cuDSS uniform batch parity).

**Parameters**

- `ctx` — GPU execution context.
- `template_mat` — Template SPD CSR matrix defining the shared sparsity structure.
- `batch_size` — Number of systems in the batch.
- `ordering` — Fill-reducing ordering strategy.
- `out_solver` — Receives newly allocated batched Cholesky handle (caller frees via `ls_batched_sparse_cholesky_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_cholesky_is_gpu_uniform`

```c
LS_API ls_status_t ls_batched_sparse_cholesky_is_gpu_uniform(const ls_context_t* ctx, const ls_batched_sparse_cholesky_t* solver, int* out_flag);
```

Query whether a batched sparse Cholesky handle is executing on the fused GPU uniform-batch
fast path (`*out_flag = 1`) or the fallback per-instance path (`*out_flag = 0`).

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Batched sparse Cholesky handle.
- `out_flag` — Receives `1` if GPU uniform-batch kernels are active, `0` otherwise.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_batched_sparse_cholesky_factorize_batch`

```c
LS_API ls_status_t ls_batched_sparse_cholesky_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_csr_t* const* matrices, size_t batch_size);
```

Numerically factorize a uniform batch of `batch_size` SPD CSR matrices given as an array
of handles.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed batched sparse Cholesky handle.
- `matrices` — Host array of `batch_size` CSR matrix pointers sharing the analyzed pattern.
- `batch_size` — Must match the analyzed batch size.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_cholesky_factorize_packed`

```c
LS_API ls_status_t ls_batched_sparse_cholesky_factorize_packed(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* packed_values);
```

Numerically factorize a uniform batch of SPD sparse matrices whose nonzero values are
packed contiguously into a single GPU vector of length `batch_size * nnz`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed batched sparse Cholesky handle.
- `packed_values` — Contiguous GPU vector containing `batch_size` slices of `nnz` values.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_cholesky_solve_packed`

```c
LS_API ls_status_t ls_batched_sparse_cholesky_solve_packed(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* packed_b, ls_vec_t* packed_x);
```

Solve a uniform batch of factorized SPD sparse systems with right-hand sides and outputs
packed contiguously in GPU vectors of length `batch_size * n`.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized batched sparse Cholesky handle.
- `packed_b` — Contiguous GPU vector of `batch_size` RHS vectors (length `batch_size * n`).
- `packed_x` — Contiguous output GPU vector receiving `batch_size` solutions.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_cholesky_solve_batch`

```c
LS_API ls_status_t ls_batched_sparse_cholesky_solve_batch(const ls_context_t* ctx, ls_batched_sparse_cholesky_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);
```

Solve a uniform batch of `batch_size` factorized SPD sparse systems given as arrays of
vector handles.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized batched sparse Cholesky handle.
- `rhs` — Host array of `batch_size` right-hand side vector handles.
- `x` — Host array of `batch_size` output solution vector handles.
- `batch_size` — Must match the analyzed batch size.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_cholesky_destroy`

```c
LS_API void        ls_batched_sparse_cholesky_destroy(ls_batched_sparse_cholesky_t* solver);
```

Destroy a batched sparse Cholesky solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_batched_sparse_ldlt_analyze_uniform`

```c
LS_API ls_status_t ls_batched_sparse_ldlt_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, ls_ordering_t ordering, const ls_ldlt_config_t* config, ls_batched_sparse_ldlt_t** out_solver);
```

Perform shared symbolic analysis for a uniform batch of `batch_size` symmetric indefinite
sparse matrices sharing the sparsity pattern of `template_mat`.

**Parameters**

- `ctx` — GPU execution context.
- `template_mat` — Template symmetric CSR matrix.
- `batch_size` — Number of systems in the batch.
- `ordering` — Fill-reducing ordering strategy.
- `config` — Optional `LDLᵀ` config (`NULL` uses `ls_ldlt_config_default()`).
- `out_solver` — Receives newly allocated batched `LDLᵀ` handle (caller frees via `ls_batched_sparse_ldlt_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_ldlt_factorize_batch`

```c
LS_API ls_status_t ls_batched_sparse_ldlt_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_ldlt_t* solver, const ls_csr_t* const* matrices, size_t batch_size);
```

Numerically factorize a uniform batch of `batch_size` symmetric indefinite CSR matrices.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed batched sparse `LDLᵀ` handle.
- `matrices` — Host array of `batch_size` symmetric CSR matrix pointers.
- `batch_size` — Must match the analyzed batch size.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_ldlt_solve_batch`

```c
LS_API ls_status_t ls_batched_sparse_ldlt_solve_batch(const ls_context_t* ctx, ls_batched_sparse_ldlt_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);
```

Solve a uniform batch of `batch_size` factorized symmetric indefinite sparse systems.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized batched sparse `LDLᵀ` handle.
- `rhs` — Host array of `batch_size` right-hand side vector handles.
- `x` — Host array of `batch_size` output solution vector handles.
- `batch_size` — Must match the analyzed batch size.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_ldlt_destroy`

```c
LS_API void        ls_batched_sparse_ldlt_destroy(ls_batched_sparse_ldlt_t* solver);
```

Destroy a batched sparse `L D Lᵀ` solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_batched_sparse_lu_analyze_uniform`

```c
LS_API ls_status_t ls_batched_sparse_lu_analyze_uniform(const ls_context_t* ctx, const ls_csr_t* template_mat, size_t batch_size, const ls_sparse_lu_config_t* config, ls_batched_sparse_lu_t** out_solver);
```

Perform shared symbolic analysis for a uniform batch of `batch_size` general nonsymmetric
sparse matrices sharing the sparsity pattern of `template_mat`.

**Parameters**

- `ctx` — GPU execution context.
- `template_mat` — Template general CSR matrix.
- `batch_size` — Number of systems in the batch.
- `config` — Optional sparse LU config (`NULL` uses `ls_sparse_lu_config_default()`).
- `out_solver` — Receives newly allocated batched LU handle (caller frees via `ls_batched_sparse_lu_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_lu_factorize_batch`

```c
LS_API ls_status_t ls_batched_sparse_lu_factorize_batch(const ls_context_t* ctx, ls_batched_sparse_lu_t* solver, const ls_csr_t* const* matrices, size_t batch_size);
```

Numerically factorize a uniform batch of `batch_size` general nonsymmetric CSR matrices.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed batched sparse LU handle.
- `matrices` — Host array of `batch_size` CSR matrix pointers.
- `batch_size` — Must match the analyzed batch size.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_lu_solve_batch`

```c
LS_API ls_status_t ls_batched_sparse_lu_solve_batch(const ls_context_t* ctx, ls_batched_sparse_lu_t* solver, const ls_vec_t* const* rhs, ls_vec_t* const* x, size_t batch_size);
```

Solve a uniform batch of `batch_size` factorized general nonsymmetric sparse systems.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized batched sparse LU handle.
- `rhs` — Host array of `batch_size` right-hand side vector handles.
- `x` — Host array of `batch_size` output solution vector handles.
- `batch_size` — Must match the analyzed batch size.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_sparse_lu_destroy`

```c
LS_API void        ls_batched_sparse_lu_destroy(ls_batched_sparse_lu_t* solver);
```

Destroy a batched sparse LU solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

### `ls_hybrid_sparse_cholesky_analyze`

```c
LS_API ls_status_t ls_hybrid_sparse_cholesky_analyze(const ls_context_t* ctx, const ls_csr_t* a, ls_ordering_t ordering, const ls_hybrid_memory_config_t* config, ls_hybrid_sparse_cholesky_t** out_solver);
```

Perform symbolic analysis for hybrid CPU-RAM / GPU-VRAM out-of-core supernodal sparse
Cholesky factorization (cuDSS hybrid memory mode parity), enabling factorizations whose
factor `L` exceeds device VRAM by paging supernodes between host and device memory.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square SPD CSR matrix `A`.
- `ordering` — Fill-reducing ordering strategy.
- `config` — Optional hybrid memory budget config (`NULL` uses `ls_hybrid_memory_config_default()`).
- `out_solver` — Receives newly allocated hybrid Cholesky handle (caller frees via `ls_hybrid_sparse_cholesky_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hybrid_sparse_cholesky_factorize`

```c
LS_API ls_status_t ls_hybrid_sparse_cholesky_factorize(const ls_context_t* ctx, ls_hybrid_sparse_cholesky_t* solver, const ls_csr_t* a);
```

Numerically factorize `A` using the hybrid out-of-core GPU/host sparse Cholesky solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Analyzed hybrid Cholesky handle.
- `a` — SPD CSR matrix `A` matching the analyzed sparsity pattern.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hybrid_sparse_cholesky_solve`

```c
LS_API ls_status_t ls_hybrid_sparse_cholesky_solve(const ls_context_t* ctx, ls_hybrid_sparse_cholesky_t* solver, const ls_vec_t* b, ls_vec_t* x);
```

Solve `A x = b` using a factorized hybrid out-of-core sparse Cholesky solver, streaming
paged supernodes onto the GPU as needed.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Factorized hybrid Cholesky handle.
- `b` — Right-hand side vector `b`.
- `x` — Output solution vector `x`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_hybrid_sparse_cholesky_stats`

```c
LS_API ls_status_t ls_hybrid_sparse_cholesky_stats(const ls_context_t* ctx, const ls_hybrid_sparse_cholesky_t* solver, ls_hybrid_stats_t* out_stats);
```

Retrieve memory-residency and paging statistics (device-resident vs. host-resident
supernodes and bytes transferred) for a hybrid out-of-core sparse Cholesky solver.

**Parameters**

- `ctx` — GPU execution context.
- `solver` — Hybrid Cholesky handle.
- `out_stats` — Output stats struct to populate.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_hybrid_sparse_cholesky_destroy`

```c
LS_API void        ls_hybrid_sparse_cholesky_destroy(ls_hybrid_sparse_cholesky_t* solver);
```

Destroy a hybrid out-of-core sparse Cholesky solver handle.

**Parameters**

- `solver` — Handle to destroy (`NULL` is a safe no-op).

## Specialized GPU Sparse Formats (SELL-C-sigma, Blocked-ELL) & Overlapping Domain Decomposition (Additive Schwarz) {#specialized-gpu-sparse-formats-sell-c-sigma-blocked-ell-overlapping-domain-decomposition-additive-schwarz}

### `ls_sellcs_config_default`

```c
LS_API ls_sellcs_config_t  ls_sellcs_config_default(void);
```

Return default `SELL-C-σ` format configuration (`slice_size = 32`, `sigma = 256`).

**Returns:** Default `ls_sellcs_config_t` value.

### `ls_schwarz_config_default`

```c
LS_API ls_schwarz_config_t ls_schwarz_config_default(void);
```

Return default two-level overlapping Schwarz preconditioner configuration.

**Returns:** Default `ls_schwarz_config_t` value.

### `ls_csr_to_sellcs`

```c
LS_API ls_status_t ls_csr_to_sellcs(const ls_context_t* ctx, const ls_csr_t* a, const ls_sellcs_config_t* config, ls_sellcs_t** out_sell);
```

Convert a real GPU CSR matrix `A` into Sliced ELLPACK (`SELL-C-σ`) format for coalesced,
low-divergence GPU `SpMV`/`SpMM` (Kreutzer et al. 2014).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source CSR matrix.
- `config` — Optional `SELL-C-σ` config (`NULL` uses `ls_sellcs_config_default()`).
- `out_sell` — Receives newly allocated `SELL-C-σ` handle (caller frees via `ls_sellcs_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sellcs_to_csr`

```c
LS_API ls_status_t ls_sellcs_to_csr(const ls_context_t* ctx, const ls_sellcs_t* sell, ls_csr_t** out_csr);
```

Convert a `SELL-C-σ` matrix back into standard CSR format (undoing any `σ`-window row
permutation).

**Parameters**

- `ctx` — GPU execution context.
- `sell` — Source `SELL-C-σ` matrix.
- `out_csr` — Receives newly allocated CSR matrix (caller frees via `ls_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sellcs_info`

```c
LS_API ls_status_t ls_sellcs_info(const ls_context_t* ctx, const ls_sellcs_t* sell, size_t* out_nrows, size_t* out_ncols, size_t* out_nnz, double* out_fill_ratio);
```

Query dimensions, nonzero count, and padding overhead (`stored_entries / nnz >= 1.0`)
of a `SELL-C-σ` matrix.

**Parameters**

- `ctx` — GPU execution context.
- `sell` — `SELL-C-σ` matrix handle.
- `out_nrows` — Optional output receiving row count (`NULL` ignored).
- `out_ncols` — Optional output receiving column count (`NULL` ignored).
- `out_nnz` — Optional output receiving logical nonzero count (`NULL` ignored).
- `out_fill_ratio` — Optional output receiving storage padding ratio `>= 1.0` (`NULL` ignored).

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_sellcs_destroy`

```c
LS_API void        ls_sellcs_destroy(ls_sellcs_t* sell);
```

Destroy a `SELL-C-σ` matrix handle and release its GPU buffers.

**Parameters**

- `sell` — Handle to destroy (`NULL` is a safe no-op).

### `ls_sellcs_spmv`

```c
LS_API ls_status_t ls_sellcs_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_sellcs_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Compute the `SELL-C-σ` sparse matrix-vector product `y ← α op(A) x + β y`.

**Parameters**

- `ctx` — GPU execution context.
- `trans` — Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
- `alpha` — Scalar multiplier `α`.
- `a` — Input `SELL-C-σ` matrix `A`.
- `x` — Input vector `x`.
- `beta` — Scalar multiplier `β`.
- `y` — Input/output vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sellcs_spmm`

```c
LS_API ls_status_t ls_sellcs_spmm(const ls_context_t* ctx, double alpha, const ls_sellcs_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
```

Compute the `SELL-C-σ` sparse matrix-dense matrix product `C ← α A B + β C`.

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α`.
- `a` — Input `SELL-C-σ` matrix `A`.
- `b` — Input dense matrix `B`.
- `beta` — Scalar multiplier `β`.
- `c` — Input/output dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_to_blocked_ell`

```c
LS_API ls_status_t ls_csr_to_blocked_ell(const ls_context_t* ctx, const ls_csr_t* a, size_t block_size, ls_blocked_ell_t** out_bell);
```

Convert a real GPU CSR matrix `A` into Blocked-ELLPACK (`Blocked-ELL`) format with
fixed `block_size × block_size` dense blocks (cuSPARSE `BlockedEll` parity, suited to
structured block sparsity and Tensor Core `SpMM`).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source CSR matrix.
- `block_size` — Uniform dense block dimension `b >= 1`.
- `out_bell` — Receives newly allocated Blocked-ELL handle (caller frees via `ls_blocked_ell_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_DEVICE_ERROR`.

### `ls_bsr_to_blocked_ell`

```c
LS_API ls_status_t ls_bsr_to_blocked_ell(const ls_context_t* ctx, const ls_bsr_t* a, ls_blocked_ell_t** out_bell);
```

Convert a real GPU BSR matrix `A` directly into Blocked-ELL format preserving its block size.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Source BSR matrix.
- `out_bell` — Receives newly allocated Blocked-ELL handle (caller frees via `ls_blocked_ell_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_blocked_ell_to_csr`

```c
LS_API ls_status_t ls_blocked_ell_to_csr(const ls_context_t* ctx, const ls_blocked_ell_t* bell, ls_csr_t** out_csr);
```

Convert a Blocked-ELL matrix back into standard CSR format.

**Parameters**

- `ctx` — GPU execution context.
- `bell` — Source Blocked-ELL matrix.
- `out_csr` — Receives newly allocated CSR matrix (caller frees via `ls_csr_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_blocked_ell_info`

```c
LS_API ls_status_t ls_blocked_ell_info(const ls_context_t* ctx, const ls_blocked_ell_t* bell, size_t* out_nrows, size_t* out_ncols, size_t* out_block_size, size_t* out_ell_cols);
```

Query dimensions, block size, and ELL column width (`ell_cols = max_blocks_per_row * block_size`)
of a Blocked-ELL matrix.

**Parameters**

- `ctx` — GPU execution context.
- `bell` — Blocked-ELL matrix handle.
- `out_nrows` — Optional output receiving row count (`NULL` ignored).
- `out_ncols` — Optional output receiving column count (`NULL` ignored).
- `out_block_size` — Optional output receiving dense block dimension (`NULL` ignored).
- `out_ell_cols` — Optional output receiving padded ELL column width (`NULL` ignored).

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_blocked_ell_destroy`

```c
LS_API void        ls_blocked_ell_destroy(ls_blocked_ell_t* bell);
```

Destroy a Blocked-ELL matrix handle and release its GPU buffers.

**Parameters**

- `bell` — Handle to destroy (`NULL` is a safe no-op).

### `ls_blocked_ell_spmv`

```c
LS_API ls_status_t ls_blocked_ell_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_blocked_ell_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Compute the Blocked-ELL sparse matrix-vector product `y ← α op(A) x + β y`.

**Parameters**

- `ctx` — GPU execution context.
- `trans` — Transpose operation (`LS_NO_TRANS` or `LS_TRANS`).
- `alpha` — Scalar multiplier `α`.
- `a` — Input Blocked-ELL matrix `A`.
- `x` — Input vector `x`.
- `beta` — Scalar multiplier `β`.
- `y` — Input/output vector `y`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_blocked_ell_spmm`

```c
LS_API ls_status_t ls_blocked_ell_spmm(const ls_context_t* ctx, double alpha, const ls_blocked_ell_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
```

Compute the Blocked-ELL sparse matrix-dense matrix product `C ← α A B + β C`.

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α`.
- `a` — Input Blocked-ELL matrix `A`.
- `b` — Input dense matrix `B`.
- `beta` — Scalar multiplier `β`.
- `c` — Input/output dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_k_way_partition_csr`

```c
LS_API ls_status_t ls_k_way_partition_csr(size_t n, const int32_t* row_ptr, const int32_t* col_ind, size_t k, size_t* out_part);
```

Partition the symmetrized adjacency graph of an `n × n` CSR matrix into `k` balanced
subdomains minimizing edge cut via multilevel k-way partitioning (Karypis & Kumar 1998).

**Parameters**

- `n` — Number of vertices / matrix dimension `n`.
- `row_ptr` — Host CSR row-pointer array of length `n + 1`.
- `col_ind` — Host CSR column-index array of length `row_ptr[n]`.
- `k` — Target number of partitions (`1 <= k <= n`).
- `out_part` — Pre-allocated host array of length `n` receiving partition IDs in `0 .. k-1`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARGUMENT`, or `LS_ERR_NULL_POINTER`.

### `ls_precond_schwarz`

```c
LS_API ls_status_t ls_precond_schwarz(const ls_context_t* ctx, const ls_csr_t* a, const ls_schwarz_config_t* config, ls_precond_t** out_p);
```

Construct an overlapping Additive / Restricted Additive Schwarz domain-decomposition
preconditioner `M⁻¹` (optionally two-level with Nicolaides, GenEO spectral, or Schur
interface coarse correction) for a square CSR matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square CSR matrix `A`.
- `config` — Optional Schwarz configuration (`NULL` uses `ls_schwarz_config_default()`).
- `out_p` — Receives newly allocated preconditioner handle (caller frees via `ls_precond_destroy()`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_SINGULAR_MATRIX`, or `LS_ERR_DEVICE_ERROR`.
