---
outline: [2, 3]
---

# Core, Dense, Batched & Tensor Cores (C / C++)

GPU execution contexts, vectors, column-major dense and strided-batched matrices, BLAS/LAPACK kernels, mixed-precision iterative refinement, and hardware Tensor Core routines. (**117** functions.)

## Sections on This Page

- [GPU Execution Context (`ls_context_*`)](#gpu-execution-context-ls-context) (8 functions)
- [GPU Vector (`ls_vec_*`)](#gpu-vector-ls-vec) (12 functions)
- [Dense Matrix (`ls_dense_*`, column-major on GPU)](#dense-matrix-ls-dense-column-major-on-gpu) (20 functions)
- [Strided-Batched Dense Matrix (`ls_batched_*`, column-major per slice)](#strided-batched-dense-matrix-ls-batched-column-major-per-slice) (10 functions)
- [BLAS Level 1 / 2 / 3 & Sparse Algebra](#blas-level-1-2-3-sparse-algebra) (18 functions)
- [Dense Direct Solvers, Eigensolvers & SVD](#dense-direct-solvers-eigensolvers-svd) (20 functions)
- [Strided-Batched Dense BLAS & Solvers](#strided-batched-dense-blas-solvers) (13 functions)
- [Mixed-Precision Iterative Refinement (f32 Factorization + f64 Accuracy)](#mixed-precision-iterative-refinement-f32-factorization-f64-accuracy) (3 functions)
- [Hardware Tensor Core & Low-Precision Mixed-Precision (f16 / bf16 / tf32)](#hardware-tensor-core-low-precision-mixed-precision-f16-bf16-tf32) (13 functions)

## GPU Execution Context (`ls_context_*`) {#gpu-execution-context-ls-context}

### `ls_backend_is_available`

```c
LS_API int          ls_backend_is_available(ls_backend_t backend);
```

Query whether a given GPU backend was compiled into this binary.

**Parameters**

- `backend` — Backend identifier (`LS_BACKEND_AUTO`, `LS_BACKEND_CUDA`, `LS_BACKEND_WGPU`, `LS_BACKEND_WGPU_SPIRV`).

**Returns:** `1` if the backend is compiled in and selectable, `0` otherwise.

### `ls_context_create`

```c
LS_API ls_status_t  ls_context_create(ls_backend_t backend, size_t device_index, ls_context_t** out_ctx);
```

Create a new GPU execution context on the specified backend and device index.

**Parameters**

- `backend` — GPU backend selector (use `LS_BACKEND_AUTO` to auto-select).
- `device_index` — Zero-based GPU adapter/device ordinal.
- `out_ctx` — Receives the newly created `ls_context_t` handle; free with `ls_context_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_BACKEND_UNAVAILABLE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_context_destroy`

```c
LS_API void         ls_context_destroy(ls_context_t* ctx);
```

Destroy a GPU execution context and release its device resources.
Passing `NULL` is a safe no-op. All GPU objects created from `ctx` should be destroyed first.

**Parameters**

- `ctx` — Context handle to destroy (may be `NULL`).

### `ls_context_backend`

```c
LS_API ls_backend_t ls_context_backend(const ls_context_t* ctx);
```

Query the concrete GPU backend associated with a live context.

**Parameters**

- `ctx` — Context handle.

**Returns:** Active `ls_backend_t` value (`LS_BACKEND_CUDA`, `LS_BACKEND_WGPU`, or `LS_BACKEND_WGPU_SPIRV`).

### `ls_context_supports_f64`

```c
LS_API int          ls_context_supports_f64(const ls_context_t* ctx);
```

Query whether the context's GPU backend and device support native IEEE 754 `f64` compute.

**Parameters**

- `ctx` — Context handle.

**Returns:** `1` if `LS_DTYPE_F64` operations are supported, `0` if only `LS_DTYPE_F32` is available.

### `ls_context_sync`

```c
LS_API ls_status_t  ls_context_sync(const ls_context_t* ctx);
```

Block the calling host thread until all previously submitted GPU kernels on `ctx` complete.

**Parameters**

- `ctx` — GPU execution context.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_context_flush`

```c
LS_API ls_status_t  ls_context_flush(const ls_context_t* ctx);
```

Flush queued GPU command buffers to the driver without blocking for completion.

**Parameters**

- `ctx` — GPU execution context.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_context_memory_cleanup`

```c
LS_API ls_status_t  ls_context_memory_cleanup(const ls_context_t* ctx);
```

Trigger reclamation of cached/pooled GPU staging and scratch buffers on `ctx`.

**Parameters**

- `ctx` — GPU execution context.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

## GPU Vector (`ls_vec_*`) {#gpu-vector-ls-vec}

### `ls_vec_create_zeros`

```c
LS_API ls_status_t ls_vec_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t len, ls_vec_t** out_vec);
```

Allocate a zero-initialized GPU vector of length `len` with element type `dtype`.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `len` — Number of elements.
- `out_vec` — Receives the newly allocated `ls_vec_t` handle; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_from_f64`

```c
LS_API ls_status_t ls_vec_from_f64(const ls_context_t* ctx, const double* data, size_t len, ls_vec_t** out_vec);
```

Create a double-precision (`LS_DTYPE_F64`) GPU vector initialized from host memory.

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `data` — Host buffer of `len` `double` values (may be `NULL` only when `len == 0`).
- `len` — Number of elements.
- `out_vec` — Receives the newly allocated `ls_vec_t` handle; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_from_f32`

```c
LS_API ls_status_t ls_vec_from_f32(const ls_context_t* ctx, const float* data, size_t len, ls_vec_t** out_vec);
```

Create a single-precision (`LS_DTYPE_F32`) GPU vector initialized from host memory.

**Parameters**

- `ctx` — GPU execution context.
- `data` — Host buffer of `len` `float` values (may be `NULL` only when `len == 0`).
- `len` — Number of elements.
- `out_vec` — Receives the newly allocated `ls_vec_t` handle; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_write_f64`

```c
LS_API ls_status_t ls_vec_write_f64(const ls_context_t* ctx, ls_vec_t* vec, const double* data, size_t len);
```

Overwrite an existing `f64` GPU vector in-place from a host `double` buffer.

**Parameters**

- `ctx` — GPU execution context.
- `vec` — Destination `LS_DTYPE_F64` GPU vector (mutated in-place).
- `data` — Host buffer of `len` `double` values.
- `len` — Number of elements (must match `ls_vec_len`(vec)).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_write_f32`

```c
LS_API ls_status_t ls_vec_write_f32(const ls_context_t* ctx, ls_vec_t* vec, const float* data, size_t len);
```

Overwrite an existing `f32` GPU vector in-place from a host `float` buffer.

**Parameters**

- `ctx` — GPU execution context.
- `vec` — Destination `LS_DTYPE_F32` GPU vector (mutated in-place).
- `data` — Host buffer of `len` `float` values.
- `len` — Number of elements (must match `ls_vec_len`(vec)).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_to_f64`

```c
LS_API ls_status_t ls_vec_to_f64(const ls_context_t* ctx, const ls_vec_t* vec, double* out_data, size_t len);
```

Download an `f64` GPU vector into caller-allocated host memory.

**Parameters**

- `ctx` — GPU execution context.
- `vec` — Source `LS_DTYPE_F64` GPU vector.
- `out_data` — Destination host buffer of length `len`.
- `len` — Number of elements (must match `ls_vec_len`(vec)).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_to_f32`

```c
LS_API ls_status_t ls_vec_to_f32(const ls_context_t* ctx, const ls_vec_t* vec, float* out_data, size_t len);
```

Download an `f32` GPU vector into caller-allocated host memory.

**Parameters**

- `ctx` — GPU execution context.
- `vec` — Source `LS_DTYPE_F32` GPU vector.
- `out_data` — Destination host buffer of length `len`.
- `len` — Number of elements (must match `ls_vec_len`(vec)).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_copy`

```c
LS_API ls_status_t ls_vec_copy(const ls_context_t* ctx, const ls_vec_t* src, ls_vec_t* dst);
```

Perform a device-to-device copy `dst ← src` between two GPU vectors of identical length and dtype.

**Parameters**

- `ctx` — GPU execution context.
- `src` — Source GPU vector.
- `dst` — Destination GPU vector (mutated in-place).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_cast`

```c
LS_API ls_status_t ls_vec_cast(const ls_context_t* ctx, const ls_vec_t* src, ls_dtype_t dst_dtype, ls_vec_t** out_vec);
```

Allocate a new GPU vector containing element-wise precision cast of `src` to `dst_dtype` (`f32 ↔ f64`).

**Parameters**

- `ctx` — GPU execution context.
- `src` — Source GPU vector.
- `dst_dtype` — Target precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `out_vec` — Receives the newly allocated `ls_vec_t` handle; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_vec_len`

```c
LS_API size_t      ls_vec_len(const ls_vec_t* vec);
```

Return the number of elements in a GPU vector (`0` if `vec == NULL`).

**Parameters**

- `vec` — GPU vector handle.

**Returns:** Vector length.

### `ls_vec_dtype`

```c
LS_API ls_dtype_t  ls_vec_dtype(const ls_vec_t* vec);
```

Return the floating-point element precision of a GPU vector.

**Parameters**

- `vec` — GPU vector handle.

**Returns:** `ls_dtype_t` (`LS_DTYPE_F32` or `LS_DTYPE_F64`).

### `ls_vec_destroy`

```c
LS_API void        ls_vec_destroy(ls_vec_t* vec);
```

Destroy a GPU vector and free its device memory. Passing `NULL` is a safe no-op.

**Parameters**

- `vec` — GPU vector handle (may be `NULL`).

## Dense Matrix (`ls_dense_*`, column-major on GPU) {#dense-matrix-ls-dense-column-major-on-gpu}

### `ls_dense_create_zeros`

```c
LS_API ls_status_t ls_dense_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t nrows, size_t ncols, ls_dense_t** out_mat);
```

Allocate a zero-initialized `nrows × ncols` column-major dense matrix on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `nrows` — Number of rows `m`.
- `ncols` — Number of columns `n`.
- `out_mat` — Receives the newly allocated `ls_dense_t` handle; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_from_col_major_f64`

```c
LS_API ls_status_t ls_dense_from_col_major_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* data, ls_dense_t** out_mat);
```

Upload an `nrows × ncols` double-precision dense matrix from column-major host memory (`A(i, j) = data[i + j * nrows]`).

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `data` — Column-major host array of length `nrows * ncols`.
- `out_mat` — Receives the newly allocated `ls_dense_t` handle; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_from_col_major_f32`

```c
LS_API ls_status_t ls_dense_from_col_major_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* data, ls_dense_t** out_mat);
```

Upload an `nrows × ncols` single-precision dense matrix from column-major host memory (`A(i, j) = data[i + j * nrows]`).

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `data` — Column-major host array of length `nrows * ncols`.
- `out_mat` — Receives the newly allocated `ls_dense_t` handle; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_from_row_major_f64`

```c
LS_API ls_status_t ls_dense_from_row_major_f64(const ls_context_t* ctx, size_t nrows, size_t ncols, const double* data, ls_dense_t** out_mat);
```

Upload an `nrows × ncols` double-precision dense matrix from row-major (C-order) host memory (`A(i, j) = data[i * ncols + j]`),
transposing to column-major layout on upload.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `data` — Row-major host array of length `nrows * ncols`.
- `out_mat` — Receives the newly allocated `ls_dense_t` handle; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_from_row_major_f32`

```c
LS_API ls_status_t ls_dense_from_row_major_f32(const ls_context_t* ctx, size_t nrows, size_t ncols, const float* data, ls_dense_t** out_mat);
```

Upload an `nrows × ncols` single-precision dense matrix from row-major (C-order) host memory (`A(i, j) = data[i * ncols + j]`),
transposing to column-major layout on upload.

**Parameters**

- `ctx` — GPU execution context.
- `nrows` — Number of rows.
- `ncols` — Number of columns.
- `data` — Row-major host array of length `nrows * ncols`.
- `out_mat` — Receives the newly allocated `ls_dense_t` handle; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_write_col_major_f64`

```c
LS_API ls_status_t ls_dense_write_col_major_f64(const ls_context_t* ctx, ls_dense_t* mat, const double* data, size_t len);
```

Overwrite an existing `f64` GPU dense matrix from column-major host data without reallocation.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Destination `LS_DTYPE_F64` dense matrix (mutated in-place).
- `data` — Column-major host array of `len` elements.
- `len` — Number of elements (must equal `nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_write_col_major_f32`

```c
LS_API ls_status_t ls_dense_write_col_major_f32(const ls_context_t* ctx, ls_dense_t* mat, const float* data, size_t len);
```

Overwrite an existing `f32` GPU dense matrix from column-major host data without reallocation.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Destination `LS_DTYPE_F32` dense matrix (mutated in-place).
- `data` — Column-major host array of `len` elements.
- `len` — Number of elements (must equal `nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_write_row_major_f64`

```c
LS_API ls_status_t ls_dense_write_row_major_f64(const ls_context_t* ctx, ls_dense_t* mat, const double* data, size_t len);
```

Overwrite an existing `f64` GPU dense matrix from row-major host data without reallocation.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Destination `LS_DTYPE_F64` dense matrix (mutated in-place).
- `data` — Row-major host array of `len` elements.
- `len` — Number of elements (must equal `nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_write_row_major_f32`

```c
LS_API ls_status_t ls_dense_write_row_major_f32(const ls_context_t* ctx, ls_dense_t* mat, const float* data, size_t len);
```

Overwrite an existing `f32` GPU dense matrix from row-major host data without reallocation.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Destination `LS_DTYPE_F32` dense matrix (mutated in-place).
- `data` — Row-major host array of `len` elements.
- `len` — Number of elements (must equal `nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_to_col_major_f64`

```c
LS_API ls_status_t ls_dense_to_col_major_f64(const ls_context_t* ctx, const ls_dense_t* mat, double* out_data, size_t len);
```

Download an `f64` GPU dense matrix into caller-allocated column-major host memory.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Source `LS_DTYPE_F64` dense matrix.
- `out_data` — Destination column-major host buffer of length `len`.
- `len` — Number of elements (must equal `nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_to_col_major_f32`

```c
LS_API ls_status_t ls_dense_to_col_major_f32(const ls_context_t* ctx, const ls_dense_t* mat, float* out_data, size_t len);
```

Download an `f32` GPU dense matrix into caller-allocated column-major host memory.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Source `LS_DTYPE_F32` dense matrix.
- `out_data` — Destination column-major host buffer of length `len`.
- `len` — Number of elements (must equal `nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_to_row_major_f64`

```c
LS_API ls_status_t ls_dense_to_row_major_f64(const ls_context_t* ctx, const ls_dense_t* mat, double* out_data, size_t len);
```

Download an `f64` GPU dense matrix into caller-allocated row-major (C-order) host memory.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Source `LS_DTYPE_F64` dense matrix.
- `out_data` — Destination row-major host buffer of length `len`.
- `len` — Number of elements (must equal `nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_to_row_major_f32`

```c
LS_API ls_status_t ls_dense_to_row_major_f32(const ls_context_t* ctx, const ls_dense_t* mat, float* out_data, size_t len);
```

Download an `f32` GPU dense matrix into caller-allocated row-major (C-order) host memory.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Source `LS_DTYPE_F32` dense matrix.
- `out_data` — Destination row-major host buffer of length `len`.
- `len` — Number of elements (must equal `nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_copy`

```c
LS_API ls_status_t ls_dense_copy(const ls_context_t* ctx, const ls_dense_t* src, ls_dense_t* dst);
```

Perform a device-to-device copy `dst ← src` between two dense matrices of identical shape and dtype.

**Parameters**

- `ctx` — GPU execution context.
- `src` — Source dense matrix.
- `dst` — Destination dense matrix (mutated in-place).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_cast`

```c
LS_API ls_status_t ls_dense_cast(const ls_context_t* ctx, const ls_dense_t* src, ls_dtype_t dst_dtype, ls_dense_t** out_mat);
```

Allocate a new GPU dense matrix containing the element-wise precision cast of `src` to `dst_dtype`.

**Parameters**

- `ctx` — GPU execution context.
- `src` — Source dense matrix.
- `dst_dtype` — Target precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `out_mat` — Receives the newly allocated `ls_dense_t` handle; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_add_diagonal`

```c
LS_API ls_status_t ls_dense_add_diagonal(const ls_context_t* ctx, ls_dense_t* mat, double lambda, const ls_vec_t* diag_vec);
```

Shift the main diagonal of a dense matrix in-place: `A(i, i) ← A(i, i) + λ · diag_vec[i]`
(or `A(i, i) ← A(i, i) + λ` when `diag_vec == NULL`). Useful for Levenberg-Marquardt
damping (`Jᵀ J + λ D`) and Tikhonov regularization.

**Parameters**

- `ctx` — GPU execution context.
- `mat` — Dense matrix updated in-place.
- `lambda` — Scalar multiplier `λ`.
- `diag_vec` — Optional per-diagonal-entry scaling vector of length `min(nrows, ncols)` (may be `NULL`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_nrows`

```c
LS_API size_t      ls_dense_nrows(const ls_dense_t* mat);
```

Return the number of rows of a dense GPU matrix (`0` if `mat == NULL`).

**Parameters**

- `mat` — Dense matrix handle.

**Returns:** Row count.

### `ls_dense_ncols`

```c
LS_API size_t      ls_dense_ncols(const ls_dense_t* mat);
```

Return the number of columns of a dense GPU matrix (`0` if `mat == NULL`).

**Parameters**

- `mat` — Dense matrix handle.

**Returns:** Column count.

### `ls_dense_dtype`

```c
LS_API ls_dtype_t  ls_dense_dtype(const ls_dense_t* mat);
```

Return the floating-point element precision of a dense GPU matrix.

**Parameters**

- `mat` — Dense matrix handle.

**Returns:** `ls_dtype_t` (`LS_DTYPE_F32` or `LS_DTYPE_F64`).

### `ls_dense_destroy`

```c
LS_API void        ls_dense_destroy(ls_dense_t* mat);
```

Destroy a dense GPU matrix and free its device memory. Passing `NULL` is a safe no-op.

**Parameters**

- `mat` — Dense matrix handle (may be `NULL`).

## Strided-Batched Dense Matrix (`ls_batched_*`, column-major per slice) {#strided-batched-dense-matrix-ls-batched-column-major-per-slice}

### `ls_batched_create_zeros`

```c
LS_API ls_status_t ls_batched_create_zeros(const ls_context_t* ctx, ls_dtype_t dtype, size_t batch_count, size_t nrows, size_t ncols, ls_batched_t** out_batched);
```

Allocate a zero-initialized strided batch of `batch_count` dense `nrows × ncols` matrices
stored contiguously on GPU (column-major within each slice, stride `nrows * ncols`).

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Element precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `batch_count` — Number of matrices in the batch.
- `nrows` — Rows per matrix slice.
- `ncols` — Columns per matrix slice.
- `out_batched` — Receives the newly allocated `ls_batched_t` handle; free with `ls_batched_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_from_col_major_f64`

```c
LS_API ls_status_t ls_batched_from_col_major_f64(const ls_context_t* ctx, size_t batch_count, size_t nrows, size_t ncols, const double* data, ls_batched_t** out_batched);
```

Upload a strided batch of `batch_count` double-precision `nrows × ncols` matrices from host memory,
laid out slice-by-slice in column-major order (`batch_count * nrows * ncols` total `double`s).

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `batch_count` — Number of matrices in the batch.
- `nrows` — Rows per matrix slice.
- `ncols` — Columns per matrix slice.
- `data` — Host array of length `batch_count * nrows * ncols`.
- `out_batched` — Receives the newly allocated `ls_batched_t` handle; free with `ls_batched_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_from_col_major_f32`

```c
LS_API ls_status_t ls_batched_from_col_major_f32(const ls_context_t* ctx, size_t batch_count, size_t nrows, size_t ncols, const float* data, ls_batched_t** out_batched);
```

Upload a strided batch of `batch_count` single-precision `nrows × ncols` matrices from host memory,
laid out slice-by-slice in column-major order (`batch_count * nrows * ncols` total `float`s).

**Parameters**

- `ctx` — GPU execution context.
- `batch_count` — Number of matrices in the batch.
- `nrows` — Rows per matrix slice.
- `ncols` — Columns per matrix slice.
- `data` — Host array of length `batch_count * nrows * ncols`.
- `out_batched` — Receives the newly allocated `ls_batched_t` handle; free with `ls_batched_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_to_col_major_f64`

```c
LS_API ls_status_t ls_batched_to_col_major_f64(const ls_context_t* ctx, const ls_batched_t* batched, double* out_data, size_t len);
```

Download an `f64` strided-batched GPU matrix into caller-allocated column-major-per-slice host memory.

**Parameters**

- `ctx` — GPU execution context.
- `batched` — Source `LS_DTYPE_F64` strided-batched matrix.
- `out_data` — Destination host array of length `len`.
- `len` — Total element count (must equal `batch_count * nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_to_col_major_f32`

```c
LS_API ls_status_t ls_batched_to_col_major_f32(const ls_context_t* ctx, const ls_batched_t* batched, float* out_data, size_t len);
```

Download an `f32` strided-batched GPU matrix into caller-allocated column-major-per-slice host memory.

**Parameters**

- `ctx` — GPU execution context.
- `batched` — Source `LS_DTYPE_F32` strided-batched matrix.
- `out_data` — Destination host array of length `len`.
- `len` — Total element count (must equal `batch_count * nrows * ncols`).

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_batch_count`

```c
LS_API size_t      ls_batched_batch_count(const ls_batched_t* batched);
```

Return the number of matrix slices in a strided-batched matrix (`0` if `batched == NULL`).

**Parameters**

- `batched` — Strided-batched matrix handle.

**Returns:** Batch count.

### `ls_batched_nrows`

```c
LS_API size_t      ls_batched_nrows(const ls_batched_t* batched);
```

Return the number of rows per slice in a strided-batched matrix (`0` if `batched == NULL`).

**Parameters**

- `batched` — Strided-batched matrix handle.

**Returns:** Rows per slice.

### `ls_batched_ncols`

```c
LS_API size_t      ls_batched_ncols(const ls_batched_t* batched);
```

Return the number of columns per slice in a strided-batched matrix (`0` if `batched == NULL`).

**Parameters**

- `batched` — Strided-batched matrix handle.

**Returns:** Columns per slice.

### `ls_batched_dtype`

```c
LS_API ls_dtype_t  ls_batched_dtype(const ls_batched_t* batched);
```

Return the floating-point element precision of a strided-batched matrix.

**Parameters**

- `batched` — Strided-batched matrix handle.

**Returns:** `ls_dtype_t` (`LS_DTYPE_F32` or `LS_DTYPE_F64`).

### `ls_batched_destroy`

```c
LS_API void        ls_batched_destroy(ls_batched_t* batched);
```

Destroy a strided-batched GPU matrix and free its device memory. Passing `NULL` is a safe no-op.

**Parameters**

- `batched` — Strided-batched matrix handle (may be `NULL`).

## BLAS Level 1 / 2 / 3 & Sparse Algebra {#blas-level-1-2-3-sparse-algebra}

### `ls_scal`

```c
LS_API ls_status_t ls_scal(const ls_context_t* ctx, double alpha, ls_vec_t* x);
```

Scale a GPU vector in-place: `x ← α x` (BLAS Level 1 `SCAL`).

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α` (cast to `x`'s dtype).
- `x` — GPU vector scaled in-place.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_axpy`

```c
LS_API ls_status_t ls_axpy(const ls_context_t* ctx, double alpha, const ls_vec_t* x, ls_vec_t* y);
```

Compute fused scaled vector addition in-place: `y ← α x + y` (BLAS Level 1 `AXPY`).

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α`.
- `x` — Source GPU vector.
- `y` — Destination GPU vector updated in-place (same length and dtype as `x`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_axpby`

```c
LS_API ls_status_t ls_axpby(const ls_context_t* ctx, double alpha, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Compute generalized linear combination in-place: `y ← α x + β y` (`AXPBY`).

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α` for `x`.
- `x` — Source GPU vector.
- `beta` — Scalar multiplier `β` for `y`.
- `y` — Destination GPU vector updated in-place (same length and dtype as `x`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dot`

```c
LS_API ls_status_t ls_dot(const ls_context_t* ctx, const ls_vec_t* x, const ls_vec_t* y, double* out_val);
```

Compute the real inner product `xᵀ y = Σ_i x_i y_i` on GPU (BLAS Level 1 `DOT`).

**Parameters**

- `ctx` — GPU execution context.
- `x` — First GPU vector.
- `y` — Second GPU vector (same length and dtype as `x`).
- `out_val` — Receives the scalar inner product promoted to `double`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_nrm2`

```c
LS_API ls_status_t ls_nrm2(const ls_context_t* ctx, const ls_vec_t* x, double* out_val);
```

Compute the Euclidean 2-norm `‖x‖₂ = √(Σ_i x_i²)` on GPU (BLAS Level 1 `NRM2`).

**Parameters**

- `ctx` — GPU execution context.
- `x` — Input GPU vector.
- `out_val` — Receives `‖x‖₂` promoted to `double`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_inf_norm`

```c
LS_API ls_status_t ls_inf_norm(const ls_context_t* ctx, const ls_vec_t* x, double* out_val);
```

Compute the infinity (max-absolute) norm `‖x‖_∞ = max_i |x_i|` on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `x` — Input GPU vector.
- `out_val` — Receives `‖x‖_∞` promoted to `double` (`0.0` for empty vectors).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_iamax`

```c
LS_API ls_status_t ls_iamax(const ls_context_t* ctx, const ls_vec_t* x, size_t* out_index, double* out_abs_val);
```

Find the 0-based index and magnitude of the element with maximum absolute value in `x`:
`k = argmax_i |x_i|` (BLAS Level 1 `IAMAX`, 0-based).

**Parameters**

- `ctx` — GPU execution context.
- `x` — Input GPU vector (must be non-empty).
- `out_index` — Receives the 0-based index `k` of the maximum-magnitude element.
- `out_abs_val` — Receives `|x_k|` promoted to `double` (may be `NULL`).

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_ARG`, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gemv`

```c
LS_API ls_status_t ls_gemv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_dense_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Dense general matrix-vector multiplication: `y ← α op(A) x + β y` (BLAS Level 2 `GEMV`),
where `op(A) = A` (`LS_NO_TRANS`) or `Aᵀ` (`LS_TRANS`).

**Parameters**

- `ctx` — GPU execution context.
- `trans` — Transpose operation applied to `a`.
- `alpha` — Scalar multiplier `α`.
- `a` — Dense `m × n` GPU matrix.
- `x` — Input vector (length `n` if `LS_NO_TRANS`, `m` if `LS_TRANS`).
- `beta` — Scalar multiplier `β` applied to `y`.
- `y` — Output vector updated in-place (length `m` if `LS_NO_TRANS`, `n` if `LS_TRANS`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_trsv`

```c
LS_API ls_status_t ls_trsv(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, const ls_dense_t* a, ls_vec_t* x);
```

Dense triangular vector solve in-place: `x ← op(A)⁻¹ x` (BLAS Level 2 `TRSV`).

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle of `a` referenced (`LS_LOWER` or `LS_UPPER`).
- `trans` — Transpose operation applied to `a` (`LS_NO_TRANS` or `LS_TRANS`).
- `diag` — Diagonal assumption (`LS_NON_UNIT` or `LS_UNIT`).
- `a` — Square `n × n` triangular dense matrix.
- `x` — Right-hand side vector of length `n` on entry, overwritten with the solution on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gemm`

```c
LS_API ls_status_t ls_gemm(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_dense_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
```

Dense general matrix-matrix multiplication: `C ← α op(A) op(B) + β C` (BLAS Level 3 `GEMM`;
Dongarra et al. 1990). Uses shared-memory tiled GPU kernels.

**Parameters**

- `ctx` — GPU execution context.
- `trans_a` — Transpose operation for `a`.
- `trans_b` — Transpose operation for `b`.
- `alpha` — Scalar multiplier `α`.
- `a` — Left dense matrix (`op(A)` is `m × k`).
- `b` — Right dense matrix (`op(B)` is `k × n`).
- `beta` — Scalar multiplier `β`.
- `c` — Destination `m × n` dense matrix updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_syrk`

```c
LS_API ls_status_t ls_syrk(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, double alpha, const ls_dense_t* a, double beta, ls_dense_t* c);
```

Symmetric rank-k update: `C ← α A Aᵀ + β C` (`LS_NO_TRANS`) or `C ← α Aᵀ A + β C` (`LS_TRANS`),
updating only the specified triangle `uplo` of symmetric matrix `C` (BLAS Level 3 `SYRK`).

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle of `c` to update (`LS_LOWER` or `LS_UPPER`).
- `trans` — `LS_NO_TRANS` for `A Aᵀ` (`A` is `n × k`), `LS_TRANS` for `Aᵀ A` (`A` is `k × n`).
- `alpha` — Scalar multiplier `α`.
- `a` — Input dense factor matrix.
- `beta` — Scalar multiplier `β`.
- `c` — Symmetric `n × n` dense matrix updated in-place in triangle `uplo`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_trsm`

```c
LS_API ls_status_t ls_trsm(const ls_context_t* ctx, ls_side_t side, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, double alpha, const ls_dense_t* a, ls_dense_t* b);
```

Dense triangular matrix solve with multiple right-hand sides in-place (BLAS Level 3 `TRSM`):
solves `op(A) X = α B` (`LS_LEFT`) or `X op(A) = α B` (`LS_RIGHT`), overwriting `B` with `X`.

**Parameters**

- `ctx` — GPU execution context.
- `side` — Whether triangular matrix `a` multiplies on `LS_LEFT` or `LS_RIGHT`.
- `uplo` — Triangle of `a` referenced (`LS_LOWER` or `LS_UPPER`).
- `trans` — Transpose operation applied to `a`.
- `diag` — Diagonal assumption (`LS_NON_UNIT` or `LS_UNIT`).
- `alpha` — Scalar multiplier `α` applied to `b`.
- `a` — Square triangular dense matrix.
- `b` — Right-hand side dense matrix on entry, overwritten with solution `X` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_spmv`

```c
LS_API ls_status_t ls_csr_spmv(const ls_context_t* ctx, ls_transpose_t trans, double alpha, const ls_csr_t* a, const ls_vec_t* x, double beta, ls_vec_t* y);
```

Sparse CSR matrix-vector multiplication: `y ← α op(A) x + β y` (`SpMV`).
Uses load-balanced GPU CSR kernels (merge-path / adaptive warp-per-row).

**Parameters**

- `ctx` — GPU execution context.
- `trans` — Transpose operation applied to `a` (`LS_NO_TRANS` or `LS_TRANS`).
- `alpha` — Scalar multiplier `α`.
- `a` — Sparse `m × n` CSR matrix.
- `x` — Input vector (length `n` if `LS_NO_TRANS`, `m` if `LS_TRANS`).
- `beta` — Scalar multiplier `β`.
- `y` — Output vector updated in-place (length `m` if `LS_NO_TRANS`, `n` if `LS_TRANS`).

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_spmm`

```c
LS_API ls_status_t ls_csr_spmm(const ls_context_t* ctx, ls_transpose_t trans_a, double alpha, const ls_csr_t* a, const ls_dense_t* b, double beta, ls_dense_t* c);
```

Sparse-dense matrix multiplication: `C ← α op(A) B + β C` (`SpMM`).

**Parameters**

- `ctx` — GPU execution context.
- `trans_a` — Transpose operation applied to sparse matrix `a`.
- `alpha` — Scalar multiplier `α`.
- `a` — Sparse CSR matrix (`op(A)` is `m × k`).
- `b` — Dense `k × n` GPU matrix.
- `beta` — Scalar multiplier `β`.
- `c` — Destination dense `m × n` GPU matrix updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_transpose`

```c
LS_API ls_status_t ls_csr_transpose(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_at);
```

Compute the explicit sparse CSR transpose `Aᵀ` of a GPU CSR matrix `A`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Input `m × n` CSR matrix.
- `out_at` — Receives newly allocated `n × m` transposed `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_geam`

```c
LS_API ls_status_t ls_csr_geam(const ls_context_t* ctx, double alpha, const ls_csr_t* a, double beta, const ls_csr_t* b, ls_csr_t** out_c);
```

Sparse matrix linear combination: `C ← α A + β B` (`SpGEAM`), merging sorted CSR sparsity
patterns of `A` and `B`.

**Parameters**

- `ctx` — GPU execution context.
- `alpha` — Scalar multiplier `α`.
- `a` — First `m × n` CSR matrix.
- `beta` — Scalar multiplier `β`.
- `b` — Second `m × n` CSR matrix (same shape and dtype as `a`).
- `out_c` — Receives newly allocated `m × n` `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_spgemm`

```c
LS_API ls_status_t ls_csr_spgemm(const ls_context_t* ctx, const ls_csr_t* a, const ls_csr_t* b, ls_csr_t** out_c);
```

Sparse matrix-matrix product `C ← A B` (`SpGEMM`, Gustavson row-by-row symbolic + numeric
algorithm; Davis 2006). Used in algebraic multigrid Galerkin coarse operators `R A P` and
normal-equation assembly.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Left `m × k` CSR matrix.
- `b` — Right `k × n` CSR matrix (matching dtype).
- `out_c` — Receives newly allocated `m × n` `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_gram`

```c
LS_API ls_status_t ls_csr_gram(const ls_context_t* ctx, const ls_csr_t* a, ls_csr_t** out_ata);
```

Compute the sparse Gram (normal-equations) matrix `G ← Aᵀ A` in CSR format directly from `A`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Input `m × n` CSR matrix (e.g., sparse Jacobian).
- `out_ata` — Receives newly allocated symmetric `n × n` `ls_csr_t` handle; free with `ls_csr_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

## Dense Direct Solvers, Eigensolvers & SVD {#dense-direct-solvers-eigensolvers-svd}

### `ls_potrf`

```c
LS_API ls_status_t ls_potrf(const ls_context_t* ctx, ls_uplo_t uplo, ls_dense_t* a);
```

Blocked GPU Cholesky factorization in-place (LAPACK `POTRF`; Golub & Van Loan 2013):
computes `A = L Lᵀ` (`LS_LOWER`) or `A = Uᵀ U` (`LS_UPPER`) for a symmetric positive
definite (SPD) dense matrix `A`, overwriting the referenced triangle with the factor.

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle of `a` containing the symmetric matrix and receiving the factor (`LS_LOWER` or `LS_UPPER`).
- `a` — Square `n × n` SPD dense matrix, overwritten in-place.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_potrs`

```c
LS_API ls_status_t ls_potrs(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* factor, ls_dense_t* b);
```

Solve a symmetric positive definite system `A X = B` with multiple right-hand sides in-place
using a Cholesky factor previously computed by `ls_potrf()` (LAPACK `POTRS`).

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle in which the Cholesky factor is stored (`LS_LOWER` or `LS_UPPER`).
- `factor` — Factorized `n × n` dense matrix from `ls_potrf()`.
- `b` — Dense `n × nrhs` right-hand side matrix on entry, overwritten with solution `X` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_potrs_vec`

```c
LS_API ls_status_t ls_potrs_vec(const ls_context_t* ctx, ls_uplo_t uplo, const ls_dense_t* factor, ls_vec_t* x);
```

Solve a symmetric positive definite system `A x = b` for a single right-hand side vector in-place
using a Cholesky factor previously computed by `ls_potrf()`.

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle in which the Cholesky factor is stored (`LS_LOWER` or `LS_UPPER`).
- `factor` — Factorized `n × n` dense matrix from `ls_potrf()`.
- `x` — Right-hand side vector of length `n` on entry, overwritten with solution `x` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_geqrf`

```c
LS_API ls_status_t ls_geqrf(const ls_context_t* ctx, ls_dense_t* a, ls_vec_t** out_tau);
```

Blocked Householder QR factorization in-place (LAPACK `GEQRF`; Golub & Van Loan 2013):
computes `A = Q R` for an `m × n` dense matrix (`m ≥ n`), storing `R` in the upper triangle
of `a`, Householder reflector vectors below the diagonal, and scalar factors `τ` in `out_tau`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Dense `m × n` matrix overwritten in-place with `R` and Householder reflectors.
- `out_tau` — Receives newly allocated `ls_vec_t` of length `min(m, n)` containing Householder scalars `τ`; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_ormqr`

```c
LS_API ls_status_t ls_ormqr(const ls_context_t* ctx, ls_transpose_t trans, const ls_dense_t* qr, const ls_vec_t* tau, ls_dense_t* c);
```

Multiply a dense matrix `C` on the left by the implicit orthogonal factor `Q` or `Qᵀ` produced
by `ls_geqrf()` in-place: `C ← op(Q) C` (LAPACK `ORMQR`).

**Parameters**

- `ctx` — GPU execution context.
- `trans` — `LS_NO_TRANS` to apply `Q`, or `LS_TRANS` to apply `Qᵀ`.
- `qr` — Factorized `m × k` matrix from `ls_geqrf()`.
- `tau` — Householder scalar vector from `ls_geqrf()`.
- `c` — Dense `m × nrhs` matrix updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_ormqr_vec`

```c
LS_API ls_status_t ls_ormqr_vec(const ls_context_t* ctx, ls_transpose_t trans, const ls_dense_t* qr, const ls_vec_t* tau, ls_vec_t* x);
```

Multiply a vector `x` by the implicit orthogonal factor `Q` or `Qᵀ` produced by `ls_geqrf()`
in-place: `x ← op(Q) x`.

**Parameters**

- `ctx` — GPU execution context.
- `trans` — `LS_NO_TRANS` to apply `Q`, or `LS_TRANS` to apply `Qᵀ`.
- `qr` — Factorized matrix from `ls_geqrf()`.
- `tau` — Householder scalar vector from `ls_geqrf()`.
- `x` — Vector of length `m` updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_qr_solve`

```c
LS_API ls_status_t ls_qr_solve(const ls_context_t* ctx, const ls_dense_t* a, const ls_vec_t* b, ls_vec_t** out_x);
```

Solve a full-column-rank linear least-squares problem `min_x ‖A x − b‖₂` (`m ≥ n`) via
Householder QR factorization without modifying `a` or `b`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Dense `m × n` design matrix (`m ≥ n`).
- `b` — Right-hand side vector of length `m`.
- `out_x` — Receives newly allocated solution `ls_vec_t` of length `n`; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_qr_solve_mat`

```c
LS_API ls_status_t ls_qr_solve_mat(const ls_context_t* ctx, const ls_dense_t* a, const ls_dense_t* b, ls_dense_t** out_x);
```

Solve a multi-RHS linear least-squares problem `min_X ‖A X − B‖_F` (`m ≥ n`) via Householder
QR factorization without modifying `a` or `b`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Dense `m × n` design matrix (`m ≥ n`).
- `b` — Dense `m × nrhs` right-hand side matrix.
- `out_x` — Receives newly allocated `n × nrhs` solution `ls_dense_t`; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_lu_solve`

```c
LS_API ls_status_t ls_lu_solve(const ls_context_t* ctx, ls_dense_t* a, ls_vec_t* x);
```

One-shot dense general linear solve `A x = b` via blocked LU factorization with partial
pivoting (`P A = L U`; LAPACK `GESV`). Overwrites `a` with the LU factors and `x` with the solution.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square `n × n` dense matrix (overwritten in-place with LU factors).
- `x` — Right-hand side vector of length `n` on entry, overwritten with solution `x` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_lu_solve_mat`

```c
LS_API ls_status_t ls_lu_solve_mat(const ls_context_t* ctx, ls_dense_t* a, ls_dense_t* b);
```

One-shot dense general multi-RHS linear solve `A X = B` via blocked LU factorization with
partial pivoting (`P A = L U`). Overwrites `a` with the LU factors and `b` with `X`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square `n × n` dense matrix (overwritten in-place with LU factors).
- `b` — Dense `n × nrhs` right-hand side matrix on entry, overwritten with solution `X` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_lu_create`

```c
LS_API ls_status_t ls_dense_lu_create(const ls_context_t* ctx, ls_dtype_t dtype, ls_dense_lu_t** out_lu);
```

Allocate an empty reusable `ls_dense_lu_t` handle for dense partial-pivoting LU factorizations.

**Parameters**

- `ctx` — GPU execution context.
- `dtype` — Working precision (`LS_DTYPE_F32` or `LS_DTYPE_F64`).
- `out_lu` — Receives newly allocated `ls_dense_lu_t` handle; free with `ls_dense_lu_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_UNSUPPORTED_PRECISION`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_lu_factorize`

```c
LS_API ls_status_t ls_dense_lu_factorize(const ls_context_t* ctx, ls_dense_lu_t* lu, const ls_dense_t* a);
```

Compute blocked LU factorization `P A = L U` with partial pivoting into reusable handle `lu`,
leaving input matrix `a` unmodified.

**Parameters**

- `ctx` — GPU execution context.
- `lu` — Reusable `ls_dense_lu_t` handle.
- `a` — Square `n × n` dense matrix with matching dtype.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_lu_solve`

```c
LS_API ls_status_t ls_dense_lu_solve(const ls_context_t* ctx, ls_dense_lu_t* lu, ls_transpose_t trans, const ls_vec_t* b, ls_vec_t* x);
```

Solve `op(A) x = b` using a factorized `ls_dense_lu_t` handle (LAPACK `GETRS`).

**Parameters**

- `ctx` — GPU execution context.
- `lu` — Factorized `ls_dense_lu_t` handle.
- `trans` — `LS_NO_TRANS` to solve `A x = b`, or `LS_TRANS` to solve `Aᵀ x = b`.
- `b` — Right-hand side vector of length `n`.
- `x` — Pre-allocated output vector of length `n` receiving the solution.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_lu_solve_mat`

```c
LS_API ls_status_t ls_dense_lu_solve_mat(const ls_context_t* ctx, ls_dense_lu_t* lu, ls_transpose_t trans, const ls_dense_t* b, ls_dense_t* x);
```

Solve multi-RHS system `op(A) X = B` using a factorized `ls_dense_lu_t` handle.

**Parameters**

- `ctx` — GPU execution context.
- `lu` — Factorized `ls_dense_lu_t` handle.
- `trans` — `LS_NO_TRANS` to solve `A X = B`, or `LS_TRANS` to solve `Aᵀ X = B`.
- `b` — Dense `n × nrhs` right-hand side matrix.
- `x` — Pre-allocated dense `n × nrhs` matrix receiving the solution `X`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_dense_lu_dim`

```c
LS_API size_t      ls_dense_lu_dim(const ls_dense_lu_t* lu);
```

Return the matrix dimension `n` of the last factorization stored in `lu` (`0` if unfactorized or `NULL`).

**Parameters**

- `lu` — Dense LU handle.

**Returns:** Dimension `n`.

### `ls_dense_lu_is_factorized`

```c
LS_API int         ls_dense_lu_is_factorized(const ls_dense_lu_t* lu);
```

Query whether `lu` holds a valid numeric factorization.

**Parameters**

- `lu` — Dense LU handle.

**Returns:** `1` if factorized, `0` otherwise.

### `ls_dense_lu_destroy`

```c
LS_API void        ls_dense_lu_destroy(ls_dense_lu_t* lu);
```

Destroy a `ls_dense_lu_t` handle and release its GPU factor buffers. Passing `NULL` is a safe no-op.

**Parameters**

- `lu` — Dense LU handle (may be `NULL`).

### `ls_syevd`

```c
LS_API ls_status_t ls_syevd(
    const ls_context_t* ctx,
    ls_eig_job_t        job,
    ls_uplo_t           uplo,
    const ls_dense_t*   a,
    ls_vec_t**          out_eigenvalues,
    ls_dense_t**        out_eigenvectors
);
```

Symmetric dense eigensolver `A V = V diag(λ)` (LAPACK `SYEVD`, Householder tridiagonalization +
divide-and-conquer; Cuppen 1981, Golub & Van Loan 2013). Eigenvalues are returned in ascending order.

**Parameters**

- `ctx` — GPU execution context.
- `job` — `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
- `uplo` — Triangle of symmetric `a` referenced (`LS_LOWER` or `LS_UPPER`).
- `a` — Square `n × n` symmetric dense matrix (unmodified).
- `out_eigenvalues` — Receives newly allocated `ls_vec_t` of `n` ascending real eigenvalues; free with `ls_vec_destroy()`.
- `out_eigenvectors` — Receives newly allocated `n × n` orthonormal eigenvector matrix `V` (columns are eigenvectors); may be `NULL` when `job == LS_EIG_VALUES_ONLY`; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_INVALID_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sygvd`

```c
LS_API ls_status_t ls_sygvd(
    const ls_context_t* ctx,
    ls_gen_eig_type_t   itype,
    ls_eig_job_t        job,
    ls_uplo_t           uplo,
    const ls_dense_t*   a,
    const ls_dense_t*   b,
    ls_vec_t**          out_eigenvalues,
    ls_dense_t**        out_eigenvectors
);
```

Generalized symmetric-definite eigensolver (LAPACK `SYGVD`), reducing the pencil via Cholesky
factorization of SPD matrix `B` to standard symmetric form and solving via `SYEVD`.
Supports `A x = λ B x` (`LS_GEN_EIG_AX_LAMBDA_BX`), `A B x = λ x` (`LS_GEN_EIG_ABX_LAMBDA_X`),
and `B A x = λ x` (`LS_GEN_EIG_BAX_LAMBDA_X`).

**Parameters**

- `ctx` — GPU execution context.
- `itype` — Generalized eigenproblem type (`ls_gen_eig_type_t`).
- `job` — `LS_EIG_VALUES_ONLY` or `LS_EIG_VALUES_AND_VECTORS`.
- `uplo` — Triangle of `a` and `b` referenced (`LS_LOWER` or `LS_UPPER`).
- `a` — Square `n × n` symmetric dense matrix.
- `b` — Square `n × n` symmetric positive definite (SPD) dense matrix.
- `out_eigenvalues` — Receives newly allocated `ls_vec_t` of `n` ascending real eigenvalues; free with `ls_vec_destroy()`.
- `out_eigenvectors` — Receives newly allocated `n × n` generalized eigenvector matrix; may be `NULL` when `job == LS_EIG_VALUES_ONLY`; free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_gesvd`

```c
LS_API ls_status_t ls_gesvd(
    const ls_context_t* ctx,
    ls_svd_job_t        job,
    const ls_dense_t*   a,
    ls_vec_t**          out_s,
    ls_dense_t**        out_u,
    ls_dense_t**        out_vt
);
```

Thin Singular Value Decomposition `A = U diag(s) Vᵀ` (LAPACK `GESVD`; Golub & Van Loan 2013)
of a general `m × n` dense matrix, with `k = min(m, n)` non-negative singular values sorted
in descending order (`s_0 ≥ s_1 ≥ … ≥ s_{k-1} ≥ 0`).

**Parameters**

- `ctx` — GPU execution context.
- `job` — `LS_SVD_VALUES_ONLY` or `LS_SVD_THIN_VECTORS`.
- `a` — Input `m × n` dense matrix (unmodified).
- `out_s` — Receives newly allocated `ls_vec_t` of `k = min(m, n)` singular values; free with `ls_vec_destroy()`.
- `out_u` — Receives newly allocated `m × k` left singular vectors `U` (may be `NULL` if `job == LS_SVD_VALUES_ONLY`); free with `ls_dense_destroy()`.
- `out_vt` — Receives newly allocated `k × n` transposed right singular vectors `Vᵀ` (may be `NULL` if `job == LS_SVD_VALUES_ONLY`); free with `ls_dense_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

## Strided-Batched Dense BLAS & Solvers {#strided-batched-dense-blas-solvers}

### `ls_gemm_strided_batched`

```c
LS_API ls_status_t ls_gemm_strided_batched(const ls_context_t* ctx, ls_transpose_t trans_a, ls_transpose_t trans_b, double alpha, const ls_batched_t* a, const ls_batched_t* b, double beta, ls_batched_t* c);
```

Strided-batched dense matrix multiplication: for each slice `i ∈ [0, batch_count)`,
`C_i ← α op(A_i) op(B_i) + β C_i`.

**Parameters**

- `ctx` — GPU execution context.
- `trans_a` — Transpose operation applied to each `A_i`.
- `trans_b` — Transpose operation applied to each `B_i`.
- `alpha` — Scalar multiplier `α`.
- `a` — Batched left matrices (`op(A_i)` is `m × k`).
- `b` — Batched right matrices (`op(B_i)` is `k × n`).
- `beta` — Scalar multiplier `β`.
- `c` — Batched destination `m × n` matrices updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_syrk_strided_batched`

```c
LS_API ls_status_t ls_syrk_strided_batched(const ls_context_t* ctx, ls_uplo_t uplo, ls_transpose_t trans, double alpha, const ls_batched_t* a, double beta, ls_batched_t* c);
```

Strided-batched symmetric rank-k update: for each slice `i`, computes
`C_i ← α A_i A_iᵀ + β C_i` (`LS_NO_TRANS`) or `C_i ← α A_iᵀ A_i + β C_i` (`LS_TRANS`).

**Parameters**

- `ctx` — GPU execution context.
- `uplo` — Triangle of each `C_i` updated (`LS_LOWER` or `LS_UPPER`).
- `trans` — Transpose operation applied to each `A_i`.
- `alpha` — Scalar multiplier `α`.
- `a` — Batched input matrices.
- `beta` — Scalar multiplier `β`.
- `c` — Batched symmetric destination matrices updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_trsm_strided_batched`

```c
LS_API ls_status_t ls_trsm_strided_batched(const ls_context_t* ctx, ls_side_t side, ls_uplo_t uplo, ls_transpose_t trans, ls_diag_t diag, double alpha, const ls_batched_t* a, ls_batched_t* b);
```

Strided-batched triangular matrix solve in-place: solves `op(A_i) X_i = α B_i` (`LS_LEFT`)
or `X_i op(A_i) = α B_i` (`LS_RIGHT`) across all slices simultaneously.

**Parameters**

- `ctx` — GPU execution context.
- `side` — `LS_LEFT` or `LS_RIGHT`.
- `uplo` — Triangle of each `A_i` referenced (`LS_LOWER` or `LS_UPPER`).
- `trans` — Transpose operation applied to each `A_i`.
- `diag` — Diagonal assumption (`LS_NON_UNIT` or `LS_UNIT`).
- `alpha` — Scalar multiplier `α`.
- `a` — Batched square triangular matrices.
- `b` — Batched right-hand sides on entry, overwritten with solutions `X_i` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_potrf_strided_batched`

```c
LS_API ls_status_t ls_potrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a);
```

Strided-batched lower Cholesky factorization in-place: computes `A_i = L_i L_iᵀ` for every
SPD slice `i ∈ [0, batch_count)` in parallel on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Batched square `n × n` SPD matrices overwritten in-place with lower Cholesky factors `L_i`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_potrs_strided_batched`

```c
LS_API ls_status_t ls_potrs_strided_batched(const ls_context_t* ctx, const ls_batched_t* l, ls_batched_t* b);
```

Strided-batched Cholesky multi-RHS solve in-place: solves `L_i L_iᵀ X_i = B_i` across all slices.

**Parameters**

- `ctx` — GPU execution context.
- `l` — Batched lower Cholesky factors from `ls_potrf_strided_batched()`.
- `b` — Batched `n × nrhs` right-hand sides on entry, overwritten with solutions `X_i` on exit.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_potrs_vec_strided_batched`

```c
LS_API ls_status_t ls_potrs_vec_strided_batched(const ls_context_t* ctx, const ls_batched_t* l, const ls_vec_t* r, ls_vec_t* z);
```

Strided-batched Cholesky vector solve on flat stacked vectors (ideal for block-Jacobi
preconditioning): solves `L_i L_iᵀ z_i = r_i` for `i = 0, …, batch_count - 1` where `r` and `z`
hold `batch_count * n` contiguous elements.

**Parameters**

- `ctx` — GPU execution context.
- `l` — Batched `n × n` lower Cholesky factors.
- `r` — Stacked input vector of length `batch_count * n`.
- `z` — Pre-allocated stacked output vector of length `batch_count * n`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_getrf_strided_batched`

```c
LS_API ls_status_t ls_getrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a, ls_batched_lu_pivots_t** out_pivots);
```

Strided-batched LU factorization with partial pivoting in-place: computes `P_i A_i = L_i U_i`
across all slices on GPU.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Batched square `n × n` matrices overwritten in-place with packed LU factors.
- `out_pivots` — Receives newly allocated `ls_batched_lu_pivots_t` handle; free with `ls_batched_lu_pivots_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_INVALID_MATRIX`, or `LS_ERR_DEVICE_ERROR`.

### `ls_getrs_strided_batched`

```c
LS_API ls_status_t ls_getrs_strided_batched(const ls_context_t* ctx, ls_transpose_t trans, const ls_batched_t* lu, const ls_batched_lu_pivots_t* pivots, ls_batched_t* b);
```

Strided-batched LU multi-RHS solve in-place: solves `op(A_i) X_i = B_i` using LU factors and
pivots from `ls_getrf_strided_batched()`.

**Parameters**

- `ctx` — GPU execution context.
- `trans` — `LS_NO_TRANS` or `LS_TRANS`.
- `lu` — Batched LU factors from `ls_getrf_strided_batched()`.
- `pivots` — Batched pivot indices from `ls_getrf_strided_batched()`.
- `b` — Batched `n × nrhs` right-hand sides on entry, overwritten with solutions on exit.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_getrs_vec_strided_batched`

```c
LS_API ls_status_t ls_getrs_vec_strided_batched(const ls_context_t* ctx, ls_transpose_t trans, const ls_batched_t* lu, const ls_batched_lu_pivots_t* pivots, const ls_vec_t* r, ls_vec_t* z);
```

Strided-batched LU vector solve on flat stacked vectors of length `batch_count * n`:
solves `op(A_i) z_i = r_i` for every slice `i`.

**Parameters**

- `ctx` — GPU execution context.
- `trans` — `LS_NO_TRANS` or `LS_TRANS`.
- `lu` — Batched `n × n` LU factors.
- `pivots` — Batched pivot indices from `ls_getrf_strided_batched()`.
- `r` — Stacked input vector of length `batch_count * n`.
- `z` — Pre-allocated stacked output vector of length `batch_count * n`.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_batched_lu_pivots_destroy`

```c
LS_API void        ls_batched_lu_pivots_destroy(ls_batched_lu_pivots_t* pivots);
```

Destroy a batched LU pivot array handle. Passing `NULL` is a safe no-op.

**Parameters**

- `pivots` — Batched pivot handle (may be `NULL`).

### `ls_geqrf_strided_batched`

```c
LS_API ls_status_t ls_geqrf_strided_batched(const ls_context_t* ctx, ls_batched_t* a, ls_vec_t** out_tau);
```

Strided-batched Householder QR factorization in-place: computes `A_i = Q_i R_i` for every
`m × n` slice `i ∈ [0, batch_count)`.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Batched `m × n` matrices overwritten in-place with `R_i` and Householder reflectors.
- `out_tau` — Receives newly allocated packed `ls_vec_t` of length `batch_count * min(m, n)` holding Householder scalars; free with `ls_vec_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_DEVICE_ERROR`.

### `ls_ormqr_strided_batched`

```c
LS_API ls_status_t ls_ormqr_strided_batched(const ls_context_t* ctx, ls_side_t side, ls_transpose_t trans, const ls_batched_t* qr, const ls_vec_t* tau, ls_batched_t* c);
```

Strided-batched orthogonal multiplication by implicit Householder `Q_i` factors in-place:
`C_i ← op(Q_i) C_i` (`LS_LEFT`) or `C_i ← C_i op(Q_i)` (`LS_RIGHT`).

**Parameters**

- `ctx` — GPU execution context.
- `side` — `LS_LEFT` or `LS_RIGHT`.
- `trans` — `LS_NO_TRANS` (`Q_i`) or `LS_TRANS` (`Q_iᵀ`).
- `qr` — Batched QR factors from `ls_geqrf_strided_batched()`.
- `tau` — Packed Householder scalars from `ls_geqrf_strided_batched()`.
- `c` — Batched dense matrices updated in-place.

**Returns:** `LS_OK` on success, `LS_ERR_DIMENSION_MISMATCH`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_qr_solve_strided_batched`

```c
LS_API ls_status_t ls_qr_solve_strided_batched(const ls_context_t* ctx, ls_batched_t* a, const ls_batched_t* b, ls_batched_t** out_x);
```

Strided-batched linear least-squares solve `min_{X_i} ‖A_i X_i − B_i‖_F` across all slices
via batched Householder QR. `a` and `b` may be overwritten with intermediate workspace data.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Batched `m × n` matrices (`m ≥ n`, mutated in-place).
- `b` — Batched `m × nrhs` right-hand side matrices (mutated in-place).
- `out_x` — Receives newly allocated batched `n × nrhs` solution `ls_batched_t`; free with `ls_batched_destroy()`.

**Returns:** `LS_OK` on success, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

## Mixed-Precision Iterative Refinement (f32 Factorization + f64 Accuracy) {#mixed-precision-iterative-refinement-f32-factorization-f64-accuracy}

### `ls_mixed_precision_dense_cholesky_solve`

```c
LS_API ls_status_t ls_mixed_precision_dense_cholesky_solve(
    const ls_context_t*           ctx,
    const ls_dense_t*             a_f64,
    const ls_vec_t*               b_f64,
    ls_vec_t*                     x_f64,
    const ls_refinement_config_t* config,
    ls_refinement_report_t*       out_report
);
```

Solve a dense symmetric positive definite `f64` system `A x = b` to full `f64` accuracy by
factorizing a cast `f32` copy via Cholesky (`L Lᵀ ≈ A`) and iterating `f64` residual
corrections `r_k = b − A x_k`, `x_{k+1} = x_k + (L Lᵀ)⁻¹ r_k` (Carson & Higham 2018).

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `a_f64` — Square `n × n` `LS_DTYPE_F64` SPD dense matrix (unmodified).
- `b_f64` — `LS_DTYPE_F64` right-hand side vector of length `n`.
- `x_f64` — Pre-allocated `LS_DTYPE_F64` solution vector of length `n`.
- `config` — Optional refinement config; pass `NULL` for `ls_refinement_config_default()`.
- `out_report` — Optional pointer receiving convergence diagnostics; may be `NULL`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mixed_precision_sparse_cholesky_solve`

```c
LS_API ls_status_t ls_mixed_precision_sparse_cholesky_solve(
    const ls_context_t*           ctx,
    const ls_csr_t*               a_f64,
    ls_sparse_cholesky_t*         solver_f32,
    const ls_vec_t*               b_f64,
    ls_vec_t*                     x_f64,
    const ls_refinement_config_t* config,
    ls_refinement_report_t*       out_report
);
```

Cast `a_f64` to `f32`, factorize into `solver_f32` (`LS_DTYPE_F32`), and solve `A x = b`
to full `f64` precision via iterative refinement (Carson & Higham 2018).

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `a_f64` — Square `n × n` `LS_DTYPE_F64` SPD CSR matrix.
- `solver_f32` — Analyzed `LS_DTYPE_F32` `ls_sparse_cholesky_t` handle (factorized in-place).
- `b_f64` — `LS_DTYPE_F64` right-hand side vector of length `n`.
- `x_f64` — Pre-allocated `LS_DTYPE_F64` solution vector of length `n`.
- `config` — Optional refinement config; pass `NULL` for `ls_refinement_config_default()`.
- `out_report` — Optional pointer receiving convergence diagnostics; may be `NULL`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mixed_precision_sparse_cholesky_refine`

```c
LS_API ls_status_t ls_mixed_precision_sparse_cholesky_refine(
    const ls_context_t*           ctx,
    const ls_csr_t*               a_f64,
    ls_sparse_cholesky_t*         solver_f32,
    const ls_vec_t*               b_f64,
    ls_vec_t*                     x_f64,
    const ls_refinement_config_t* config,
    ls_refinement_report_t*       out_report
);
```

Solve and refine `A x = b` to `f64` precision reusing an already-factorized `LS_DTYPE_F32`
`ls_sparse_cholesky_t` handle (avoids re-factorizing `A` for multiple right-hand sides).

**Parameters**

- `ctx` — GPU execution context (must support `f64`).
- `a_f64` — Square `n × n` `LS_DTYPE_F64` SPD CSR matrix matching `solver_f32`.
- `solver_f32` — Previously factorized `LS_DTYPE_F32` `ls_sparse_cholesky_t` handle.
- `b_f64` — `LS_DTYPE_F64` right-hand side vector of length `n`.
- `x_f64` — Pre-allocated `LS_DTYPE_F64` solution vector of length `n`.
- `config` — Optional refinement config; pass `NULL` for `ls_refinement_config_default()`.
- `out_report` — Optional pointer receiving convergence diagnostics; may be `NULL`.

**Returns:** `LS_OK` on success, `LS_ERR_NOT_FACTORIZED`, `LS_ERR_NON_CONVERGENCE`, `LS_ERR_DTYPE_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

## Hardware Tensor Core & Low-Precision Mixed-Precision (f16 / bf16 / tf32) {#hardware-tensor-core-low-precision-mixed-precision-f16-bf16-tf32}

### `ls_lowp_refinement_config_for_f64`

```c
LS_API ls_lowp_refinement_config_t ls_lowp_refinement_config_for_f64(ls_low_precision_t precision);
```

Return recommended low-precision iterative refinement configuration targeting full `f64`
accuracy using `GMRES-IR` and equilibration (Carson & Higham 2018).

**Parameters**

- `precision` — Low-precision compute format (`LS_LOWP_F16`, `BF16`, or `TF32`).

**Returns:** Recommended `ls_lowp_refinement_config_t` for `f64` systems.

### `ls_lowp_refinement_config_for_f32`

```c
LS_API ls_lowp_refinement_config_t ls_lowp_refinement_config_for_f32(ls_low_precision_t precision);
```

Return recommended low-precision iterative refinement configuration targeting full `f32`
accuracy.

**Parameters**

- `precision` — Low-precision compute format (`LS_LOWP_F16`, `BF16`, or `TF32`).

**Returns:** Recommended `ls_lowp_refinement_config_t` for `f32` systems.

### `ls_tensor_core_capabilities`

```c
LS_API ls_status_t ls_tensor_core_capabilities(const ls_context_t* ctx, ls_tensor_core_capabilities_t* out_caps);
```

Query detailed hardware Tensor Core / cooperative-matrix capabilities for the device
associated with `ctx`.

**Parameters**

- `ctx` — GPU execution context.
- `out_caps` — Output struct populated with supported mixed-precision MMA modes.

**Returns:** `LS_OK` on success or `LS_ERR_NULL_POINTER`.

### `ls_supports_tensor_core`

```c
LS_API int         ls_supports_tensor_core(const ls_context_t* ctx, ls_low_precision_t precision);
```

Check whether the GPU device in `ctx` natively supports hardware Tensor Core execution
for a specific low-precision format.

**Parameters**

- `ctx` — GPU execution context.
- `precision` — Low-precision format to test (`LS_LOWP_F16`, `BF16`, or `TF32`).

**Returns:** `1` if hardware-accelerated Tensor Core support is available, `0` otherwise (software/emulated fallback remains available on all backends).

### `ls_gemm_mixed`

```c
LS_API ls_status_t ls_gemm_mixed(
    const ls_context_t* ctx,
    ls_low_precision_t  precision,
    ls_transpose_t      trans_a,
    ls_transpose_t      trans_b,
    float               alpha,
    const ls_dense_t*   a,
    const ls_dense_t*   b,
    float               beta,
    ls_dense_t*         c
);
```

Mixed-precision Tensor Core dense matrix multiplication `C ← α op(A) op(B) + β C` on
`f32` matrices, down-converting tiles on the fly to `precision` (`f16`, `bf16`, or `tf32`)
and accumulating in `f32`.

**Parameters**

- `ctx` — GPU execution context.
- `precision` — Low-precision tile format (`LS_LOWP_F16`, `BF16`, or `TF32`).
- `trans_a` — Transpose operation on `A`.
- `trans_b` — Transpose operation on `B`.
- `alpha` — Scalar multiplier `α`.
- `a` — Left `f32` dense matrix `A`.
- `b` — Right `f32` dense matrix `B`.
- `beta` — Scalar multiplier `β`.
- `c` — Input/output `f32` dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH` (inputs must be `f32`), `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_spmm_mixed`

```c
LS_API ls_status_t ls_csr_spmm_mixed(
    const ls_context_t* ctx,
    ls_low_precision_t  precision,
    ls_transpose_t      trans_a,
    float               alpha,
    const ls_csr_t*     a,
    const ls_dense_t*   b,
    float               beta,
    ls_dense_t*         c
);
```

Mixed-precision Tensor Core sparse-dense matrix multiplication `C ← α op(A) B + β C` on
`f32` matrices with on-the-fly low-precision tiles and `f32` accumulation.

**Parameters**

- `ctx` — GPU execution context.
- `precision` — Low-precision tile format (`LS_LOWP_F16`, `BF16`, or `TF32`).
- `trans_a` — Transpose operation on `A`.
- `alpha` — Scalar multiplier `α`.
- `a` — Input `f32` CSR matrix `A`.
- `b` — Input `f32` dense matrix `B`.
- `beta` — Scalar multiplier `β`.
- `c` — Input/output `f32` dense matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_csr_sddmm_mixed`

```c
LS_API ls_status_t ls_csr_sddmm_mixed(
    const ls_context_t* ctx,
    ls_low_precision_t  precision,
    ls_transpose_t      trans_a,
    ls_transpose_t      trans_b,
    float               alpha,
    const ls_dense_t*   a,
    const ls_dense_t*   b,
    float               beta,
    ls_csr_t*           c
);
```

Mixed-precision Tensor Core Sampled Dense-Dense Matrix Multiplication (`SDDMM`):
`C ← α (op(A) op(B)) ⊙ spy(C) + β C` on `f32` matrices with low-precision inner tiles.

**Parameters**

- `ctx` — GPU execution context.
- `precision` — Low-precision tile format (`LS_LOWP_F16`, `BF16`, or `TF32`).
- `trans_a` — Transpose operation on `A`.
- `trans_b` — Transpose operation on `B`.
- `alpha` — Scalar multiplier `α`.
- `a` — Left `f32` dense matrix `A`.
- `b` — Right `f32` dense matrix `B`.
- `beta` — Scalar multiplier `β`.
- `c` — Input/output `f32` CSR matrix `C`.

**Returns:** `LS_OK` on success, `LS_ERR_DTYPE_MISMATCH`, `LS_ERR_DIMENSION_MISMATCH`, or `LS_ERR_DEVICE_ERROR`.

### `ls_sparse_cholesky_set_low_precision`

```c
LS_API ls_status_t ls_sparse_cholesky_set_low_precision(ls_sparse_cholesky_t* solver, ls_low_precision_t precision);
```

Enable or disable low-precision Tensor Core acceleration (`f16`, `bf16`, `tf32`, or
`LS_LOWP_NONE`) for dense supernodal Schur-complement updates inside an `f32` sparse
Cholesky solver handle.

**Parameters**

- `solver` — Analyzed `f32` sparse Cholesky solver handle.
- `precision` — Target low-precision mode (`LS_LOWP_NONE` restores standard `f32`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_INVALID_ARGUMENT`.

### `ls_sparse_lu_set_low_precision`

```c
LS_API ls_status_t ls_sparse_lu_set_low_precision(ls_sparse_lu_t* solver, ls_low_precision_t precision);
```

Enable or disable low-precision Tensor Core acceleration (`f16`, `bf16`, `tf32`, or
`LS_LOWP_NONE`) for dense supernodal updates inside an `f32` sparse LU solver handle.

**Parameters**

- `solver` — Analyzed `f32` sparse LU solver handle.
- `precision` — Target low-precision mode (`LS_LOWP_NONE` restores standard `f32`).

**Returns:** `LS_OK` on success, `LS_ERR_NULL_POINTER`, or `LS_ERR_INVALID_ARGUMENT`.

### `ls_mixed_precision_dense_cholesky_lowp_solve`

```c
LS_API ls_status_t ls_mixed_precision_dense_cholesky_lowp_solve(
    const ls_context_t*                ctx,
    const ls_dense_t*                  a,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);
```

Solve a dense SPD linear system `A x = b` (`f32` or `f64`) by factorizing `A` via
low-precision Tensor Core Cholesky (`f16`/`bf16`/`tf32`) and recovering full working
precision via `GMRES-IR` or classical iterative refinement (Carson & Higham 2018).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square SPD dense matrix `A` (`f32` or `f64`).
- `b` — Right-hand side vector `b` matching `a`'s dtype.
- `x` — Output solution vector `x` matching `a`'s dtype.
- `config` — Optional low-precision refinement config (`NULL` selects default for `a`'s dtype).
- `out_report` — Optional refinement report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mixed_precision_dense_lu_lowp_solve`

```c
LS_API ls_status_t ls_mixed_precision_dense_lu_lowp_solve(
    const ls_context_t*                ctx,
    const ls_dense_t*                  a,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);
```

Solve a general dense linear system `A x = b` (`f32` or `f64`) using low-precision Tensor
Core LU factorization (`f16`/`bf16`/`tf32`) accelerated to full working precision via
`GMRES-IR` or classical iterative refinement (Carson & Higham 2018).

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square general dense matrix `A` (`f32` or `f64`).
- `b` — Right-hand side vector `b`.
- `x` — Output solution vector `x`.
- `config` — Optional low-precision refinement config (`NULL` selects default).
- `out_report` — Optional refinement report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mixed_precision_sparse_cholesky_lowp_solve`

```c
LS_API ls_status_t ls_mixed_precision_sparse_cholesky_lowp_solve(
    const ls_context_t*                ctx,
    const ls_csr_t*                    a,
    ls_sparse_cholesky_t*              solver_f32,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);
```

Solve a sparse SPD linear system `A x = b` (`f32` or `f64`) using a Tensor Core low-precision
`f32` sparse Cholesky factorization `solver_f32` coupled with `GMRES-IR` / classical
iterative refinement to recover full working precision.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square SPD CSR matrix `A` (`f32` or `f64`).
- `solver_f32` — Analyzed `f32` sparse Cholesky solver handle (configured and factorized internally).
- `b` — Right-hand side vector `b` matching `a`'s dtype.
- `x` — Output solution vector `x` matching `a`'s dtype.
- `config` — Optional low-precision refinement config (`NULL` selects default).
- `out_report` — Optional refinement report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_NOT_POSITIVE_DEFINITE`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.

### `ls_mixed_precision_sparse_lu_lowp_solve`

```c
LS_API ls_status_t ls_mixed_precision_sparse_lu_lowp_solve(
    const ls_context_t*                ctx,
    const ls_csr_t*                    a,
    ls_sparse_lu_t*                    solver_f32,
    const ls_vec_t*                    b,
    ls_vec_t*                          x,
    const ls_lowp_refinement_config_t* config,
    ls_refinement_report_t*            out_report
);
```

Solve a general sparse linear system `A x = b` (`f32` or `f64`) using a Tensor Core
low-precision `f32` sparse LU factorization `solver_f32` coupled with `GMRES-IR` /
classical iterative refinement.

**Parameters**

- `ctx` — GPU execution context.
- `a` — Square general CSR matrix `A` (`f32` or `f64`).
- `solver_f32` — Analyzed `f32` sparse LU solver handle.
- `b` — Right-hand side vector `b` matching `a`'s dtype.
- `x` — Output solution vector `x` matching `a`'s dtype.
- `config` — Optional low-precision refinement config (`NULL` selects default).
- `out_report` — Optional refinement report (`NULL` ignored).

**Returns:** `LS_OK` on convergence, `LS_ERR_SINGULAR_MATRIX`, `LS_ERR_NON_CONVERGENCE`, or `LS_ERR_DEVICE_ERROR`.
