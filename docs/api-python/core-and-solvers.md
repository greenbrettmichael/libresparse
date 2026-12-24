---
outline: [2, 3]
---

# Core, Sparse Formats, Direct Solvers, Preconditioners & Krylov (Python)

GPU execution contexts, DLPack-enabled containers, sparse matrix formats (`CSR`, `SELL-C-σ`, `Blocked-ELL`), analyze-once/refactorize-many direct solvers, GPU preconditioners, and Krylov iterative solvers. (**21** public symbols.)

## Sections on This Page

- [Execution Context & GPU Containers](#execution-context-gpu-containers) (7 symbols)
- [Sparse Matrix Formats](#sparse-matrix-formats) (3 symbols)
- [Sparse Direct Solvers](#sparse-direct-solvers) (4 symbols)
- [GPU Preconditioners](#gpu-preconditioners) (1 symbol)
- [Iterative Krylov Solvers](#iterative-krylov-solvers) (6 symbols)

## Execution Context & GPU Containers {#execution-context-gpu-containers}

### `class Context`

```python
Context(backend="auto", device_id=0)
```

GPU execution context managing a CUDA, HIP/ROCm, Metal, Vulkan SPIR-V, or WebGPU client.

`Context` owns the device handle, command queue/stream, and CubeCL compute
runtime shared by all GPU containers (`DeviceVec`, `DenseMatrix`,
`CsrMatrix`, `SellCsMatrix`, `BlockedEllMatrix`) and solvers created
from it. Every GPU object retains a lightweight reference-counted handle to
its originating `Context`.

**Common Usage**

Instantiate one `Context` at application startup and pass it to container
constructors (`CsrMatrix.from_scipy`, `DeviceVec.from_numpy`,
`from_dlpack`, etc.). Operations between two GPU objects require that both
reside on the same backend and dtype.

**Backend Selection & `float64` Precision Rules**

- `"auto"`: Selects the highest-performance compiled backend in priority
  order: CUDA → HIP/ROCm → native Apple Metal → WGPU (SPIR-V / Metal MSL / WebGPU).
- `"cuda"`: NVIDIA CUDA backend on GPU `device_id`. Supports both
  `float32` and `float64` (`supports_f64 == True`) and zero-copy
  DLPack v1.0 GPU tensor exchange.
- `"hip"` / `"rocm"`: AMD HIP / ROCm backend on GPU `device_id`.
  Supports both `float32` and `float64`.
- `"metal"` / `"wgpu-msl"`: Apple Metal backend (prefers native Metal on
  macOS if compiled, otherwise WGPU Metal MSL). Supports `float32`.
- `"metal-native"`: Direct Apple Metal (`objc2-metal`) backend on macOS.
- `"wgpu-spirv"` / `"spirv"` / `"vulkan"`: Vulkan SPIR-V backend via
  WGPU (supports `float64` when the Vulkan device exposes `shaderFloat64`).
- `"wgpu"` / `"webgpu"`: Portable WebGPU / WGSL backend (`float32`).

**Parameters**

- **`backend`** (*str, default="auto"*) — GPU backend to initialize (case-insensitive).
- **`device_id`** (*int, default=0*) — Zero-based GPU device ordinal for CUDA and HIP/ROCm. Ignored on WGPU/Metal.

**Raises**

- **`ValueError`** — If `backend` is not a recognized backend identifier.
- **`RuntimeError`** — If the requested backend was not enabled at compile time, or if no GPU
  backend is compiled into `libresparse`.

#### `Context.__init__`

Create a new GPU execution context.

**Parameters**

- **`backend`** (*str, default="auto"*) — Target GPU backend: `"auto"`, `"cuda"`, `"hip"`/`"rocm"`,
  `"metal"`/`"wgpu-msl"`, `"metal-native"`,
  `"wgpu-spirv"`/`"spirv"`/`"vulkan"`, or `"wgpu"`/`"webgpu"`
  (case-insensitive).
- **`device_id`** (*int, default=0*) — Zero-based device index for CUDA and HIP/ROCm (ignored on WGPU/Metal).

**Returns**

- **`Context`** — Initialized GPU execution context.

**Raises**

- **`ValueError`** — If `backend` is unrecognized.
- **`RuntimeError`** — If the requested backend feature was not compiled in.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `backend` | property | Active GPU backend identifier. |
| `supports_f64` | property | Whether 64-bit IEEE floating-point (`float64`) is supported on this context. |

#### `Context.sync`

```python
def sync(self)
```

Block the calling host thread until all queued GPU operations complete.

Useful for accurate wall-clock benchmarking of asynchronous GPU kernels
and for synchronizing before external CUDA stream hand-offs.

**Returns**

- **`None`**

**Raises**

- **`RuntimeError`** — If device synchronization fails.

### `available_backends`

```python
libresparse.available_backends()
```

Return the list of GPU backends compiled into this `_libresparse` binary.

**Returns**

- **`list[str]`** — Subset of `["cuda", "hip", "metal-native", "metal", "wgpu-spirv", "wgpu"]`
  enabled at compile time.

### `active_flavor`

```python
libresparse.active_flavor()
```

Return the active native wheel flavor loaded by `libresparse`.

**Returns**

- **`str`** — One of `"local"`, `"cuda"`, `"hip"`, `"metal"`, `"spirv"`,
  or `"webgpu"`.

### `installed_flavors`

```python
libresparse.installed_flavors()
```

Return the list of installed native backend flavors discoverable in this environment.

**Returns**

- **`list[str]`** — Zero or more of `"local"`, `"cuda"`, `"hip"`, `"metal"`,
  `"spirv"`, and `"webgpu"`.

### `class DeviceVec`

GPU-resident 1D dense vector (`float32` or `float64`) with zero-copy DLPack v1.0 interop.

`DeviceVec` stores a contiguous 1D floating-point array in GPU memory and
serves as the primary vector container for SpMV (`CsrMatrix.spmv`,
`SellCsMatrix.spmv`, `BlockedEllMatrix.spmv`), direct solves
(`SparseCholesky.solve`, `SparseLdlt.solve`, `SparseLu.solve`,
`SparseQr.solve`), preconditioner application (`Preconditioner.apply`),
and Krylov solvers (`pcg`, `gmres`, `bicgstab`, `minres`).

**Zero-Copy DLPack v1.0 Interop**

`DeviceVec` implements `__dlpack__` and `__dlpack_device__`, and can
be constructed via `DeviceVec.from_dlpack` or `libresparse.from_dlpack`:

- On CUDA, exporting via `torch.from_dlpack(v)`, `cp.from_dlpack(v)`, or
  `jax.dlpack.from_dlpack(v)` shares the live `CUdeviceptr` with **zero
  copies**; importing a CUDA tensor copies GPU-to-GPU via `cuMemcpyDtoD_v2`
  with zero host round-trip.
- On non-CUDA backends (or when a CPU consumer such as `np.from_dlpack(v)`
  requests `dl_device=(1, 0)`), data is staged through host memory automatically.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `dtype` | property | Element scalar precision string (`"float32"` or `"float64"`). |
| `shape` | property | 1-tuple vector shape `(length,)`. |

#### `DeviceVec.zeros`

```python
@staticmethod
def zeros(ctx, length, dtype="float64")
```

Allocate a zero-initialized GPU vector.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`length`** (*int*) — Number of elements in the vector.
- **`dtype`** (*str, default="float64"*) — Floating-point precision: `"float32"` / `"f32"` or
  `"float64"` / `"f64"`.

**Returns**

- **`DeviceVec`** — GPU vector of shape `(length,)` initialized to zeros.

**Raises**

- **`ValueError`** — If `dtype` is not a supported floating-point string literal.
- **`RuntimeError`** — If `float64` is requested on a WGSL WGPU context without `float64`
  support.

#### `DeviceVec.from_numpy`

```python
@staticmethod
def from_numpy(ctx, arr)
```

Upload a contiguous 1D NumPy `float32` or `float64` array to the GPU.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`arr`** (*np.ndarray*) — 1D contiguous NumPy array of dtype `np.float32` or `np.float64`.
  For non-contiguous slices, pass `np.ascontiguousarray(arr)`.

**Returns**

- **`DeviceVec`** — GPU vector containing a copy of `arr` with matching dtype.

**Raises**

- **`TypeError`** — If `arr` is not a 1D NumPy `ndarray` of dtype `float32` or
  `float64`.
- **`ValueError`** — If `arr` is not contiguous in memory.
- **`RuntimeError`** — If `arr` has dtype `float64` on a WGSL WGPU context.

#### `DeviceVec.from_dlpack`

```python
@staticmethod
def from_dlpack(ctx, obj)
```

Import a 1D tensor via the DLPack v1.0 or legacy protocol.

Accepts any Python object implementing `__dlpack__` (PyTorch CUDA/CPU
tensors, CuPy, JAX, NumPy, or another `DeviceVec`) as well as a raw
DLPack `PyCapsule`. On CUDA contexts, contiguous CUDA tensors are
copied directly GPU-to-GPU via `cuMemcpyDtoD_v2` with zero host
round-trip.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`obj`** (*object*) — 1D DLPack producer object (`float32` or `float64`) or raw
  unconsumed DLPack `PyCapsule`.

**Returns**

- **`DeviceVec`** — GPU vector populated from `obj` on `ctx`.

**Raises**

- **`TypeError`** — If `obj` does not implement `__dlpack__` and is not a `PyCapsule`.
- **`ValueError`** — If the tensor is not 1D, has an unsupported dtype or device type,
  is a non-contiguous CUDA tensor, resides on a different CUDA device
  ordinal than `ctx`, or the capsule was already consumed.
- **`BufferError`** — If the DLPack capsule contains a null managed tensor pointer.
- **`RuntimeError`** — If `float64` is unsupported on `ctx`, if a CUDA tensor is
  imported without the `cuda` feature, or if device transfer fails.

#### `DeviceVec.to_numpy`

```python
def to_numpy(self)
```

Download this GPU vector to a 1D host NumPy array.

**Returns**

- **`np.ndarray`** — 1D NumPy array of shape `(len(self),)` and dtype `float32` or
  `float64` matching `self.dtype`.

**Raises**

- **`RuntimeError`** — If the device-to-host transfer fails.

#### `DeviceVec.__dlpack_device__`

```python
def __dlpack_device__(self)
```

Return the DLPack device tuple `(device_type, device_id)`.

**Returns**

- **`tuple[int, int]`** — `(2, device_id)` (`kDLCUDA`) on CUDA contexts, or `(1, 0)`
  (`kDLCPU`) on non-CUDA contexts (which export via host staging).

#### `DeviceVec.__dlpack__`

```python
def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None)
```

Export this vector as a DLPack v1.0 or legacy `PyCapsule`.

On CUDA contexts (when `dl_device` does not request CPU), pins the
underlying GPU buffer and exposes its live `CUdeviceptr` with zero
copies; the buffer is automatically unpinned when the consumer invokes
the DLPack deleter.

**Parameters**

- **`stream`** (*int or None, default=None*) — Optional consumer stream pointer (accepted for Array API compliance).
- **`max_version`** (*tuple[int, int] or None, default=None*) — Maximum `(major, minor)` DLPack version accepted by the consumer.
  Emits a `"dltensor_versioned"` v1.0 capsule when `major >= 1`,
  otherwise a legacy `"dltensor"` capsule.
- **`dl_device`** (*tuple[int, int] or None, default=None*) — Optional requested target `(device_type, device_id)`. When
  `device_type == 1` (`kDLCPU`), downloads to CPU and exports a
  host-backed capsule (e.g., for `numpy.from_dlpack`).
- **`copy`** (*bool or None, default=None*) — When `True` on CUDA, clones the GPU buffer before exporting so
  consumer mutations cannot alias `self`.

**Returns**

- **`PyCapsule`** — DLPack capsule (`"dltensor_versioned"` or `"dltensor"`) of shape
  `(len(self),)` and strides `(1,)`.

**Raises**

- **`RuntimeError`** — If pinning the CUDA buffer or staging to host memory fails.

#### `DeviceVec.__len__`

```python
def __len__(self)
```

Number of scalar elements in the vector.

**Returns**

- **`int`** — Vector length.

### `class DenseMatrix`

GPU-resident column-major 2D dense matrix (`float32` or `float64`) with DLPack v1.0 interop.

`DenseMatrix` stores an `nrows × ncols` matrix in Fortran / column-major
layout (`strides = (1, nrows)`), matching BLAS/LAPACK conventions. It is
used as the dense operand and output container for sparse-dense operations
(`CsrMatrix.spmm`, `CsrMatrix.sddmm_inplace`, `CsrMatrix.spsm`,
`SellCsMatrix.spmm`, `BlockedEllMatrix.spmm`), eigensolvers
(`lobpcg` eigenvectors), truncated SVD (`rsvd` `U` and `Vᵀ`),
randomized Nyström/ID/CUR, and Tensor Core mixed-precision GEMM.

**Zero-Copy DLPack v1.0 Interop**

`DenseMatrix` implements `__dlpack__` and `__dlpack_device__`, and can
be constructed via `DenseMatrix.from_dlpack` or `libresparse.from_dlpack`:

- Exporting on CUDA exposes the pinned `CUdeviceptr` with **zero copies**
  and Fortran strides `(1, nrows)` (understood natively by PyTorch, CuPy,
  JAX, and NumPy).
- Importing a Fortran-contiguous CUDA tensor copies directly GPU-to-GPU via
  `cuMemcpyDtoD_v2` with zero host round-trip. C-contiguous CUDA tensors
  and CPU tensors are automatically transposed into column-major storage.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `shape` | property | Matrix dimensions as `(nrows, ncols)`. |
| `nrows` | property | Number of rows in the matrix. |
| `ncols` | property | Number of columns in the matrix. |
| `dtype` | property | Element scalar precision string (`"float32"` or `"float64"`). |

#### `DenseMatrix.zeros`

```python
@staticmethod
def zeros(ctx, nrows, ncols, dtype="float64")
```

Allocate a zero-initialized column-major GPU dense matrix.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`nrows`** (*int*) — Number of rows.
- **`ncols`** (*int*) — Number of columns.
- **`dtype`** (*str, default="float64"*) — Floating-point precision: `"float32"` / `"f32"` or
  `"float64"` / `"f64"`.

**Returns**

- **`DenseMatrix`** — GPU matrix of shape `(nrows, ncols)` initialized to zeros.

**Raises**

- **`ValueError`** — If `dtype` is not a supported floating-point string literal.
- **`RuntimeError`** — If `float64` is requested on a WGSL WGPU context.

#### `DenseMatrix.from_numpy`

```python
@staticmethod
def from_numpy(ctx, arr)
```

Upload a 2D NumPy `float32` or `float64` array to GPU column-major storage.

Accepts any 2D NumPy array (C-contiguous, F-contiguous, or strided view)
and packs it into column-major order before uploading.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`arr`** (*np.ndarray*) — 2D NumPy array of shape `(nrows, ncols)` with dtype `np.float32`
  or `np.float64`.

**Returns**

- **`DenseMatrix`** — Column-major GPU dense matrix with matching shape and dtype.

**Raises**

- **`TypeError`** — If `arr` is not a 2D NumPy `ndarray` of dtype `float32` or
  `float64`.
- **`RuntimeError`** — If `arr` has dtype `float64` on a WGSL WGPU context, or if GPU
  upload fails.

#### `DenseMatrix.from_dlpack`

```python
@staticmethod
def from_dlpack(ctx, obj)
```

Import a 2D tensor via the DLPack v1.0 or legacy protocol.

Accepts any Python object implementing `__dlpack__` (PyTorch CUDA/CPU
tensors, CuPy, JAX, NumPy, or another `DenseMatrix`) as well as a raw
DLPack `PyCapsule`. Fortran-contiguous (column-major) CUDA tensors are
copied directly GPU-to-GPU via `cuMemcpyDtoD_v2` with zero host
round-trip; C-contiguous (row-major) CUDA tensors and CPU tensors are
automatically converted into column-major order.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`obj`** (*object*) — 2D DLPack producer object (`float32` or `float64`) or raw
  unconsumed DLPack `PyCapsule`.

**Returns**

- **`DenseMatrix`** — Column-major GPU matrix populated from `obj` on `ctx`.

**Raises**

- **`TypeError`** — If `obj` does not implement `__dlpack__` and is not a `PyCapsule`.
- **`ValueError`** — If the tensor is not 2D, has an unsupported dtype or device type,
  is neither C- nor F-contiguous on CUDA, resides on a different CUDA
  device ordinal than `ctx`, or the capsule was already consumed.
- **`BufferError`** — If the DLPack capsule contains a null managed tensor pointer.
- **`RuntimeError`** — If `float64` is unsupported on `ctx`, if a CUDA tensor is
  imported without the `cuda` feature, or if device transfer fails.

#### `DenseMatrix.to_numpy`

```python
def to_numpy(self)
```

Download this dense matrix to a 2D C-contiguous host NumPy array.

**Returns**

- **`np.ndarray`** — 2D C-order NumPy array of shape `(nrows, ncols)` and dtype
  `float32` or `float64` matching `self.dtype`.

**Raises**

- **`RuntimeError`** — If the device-to-host transfer or array construction fails.

#### `DenseMatrix.__dlpack_device__`

```python
def __dlpack_device__(self)
```

Return the DLPack device tuple `(device_type, device_id)`.

**Returns**

- **`tuple[int, int]`** — `(2, device_id)` (`kDLCUDA`) on CUDA contexts, or `(1, 0)`
  (`kDLCPU`) on non-CUDA contexts (which export via host staging).

#### `DenseMatrix.__dlpack__`

```python
def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None)
```

Export this column-major matrix as a DLPack v1.0 or legacy `PyCapsule`.

Exports with `shape = (nrows, ncols)` and Fortran column-major
`strides = (1, nrows)`. On CUDA (when `dl_device` does not request
CPU), pins the live `CUdeviceptr` with zero copies and releases it
automatically when the consumer invokes the DLPack deleter.

**Parameters**

- **`stream`** (*int or None, default=None*) — Optional consumer stream pointer (accepted for Array API compliance).
- **`max_version`** (*tuple[int, int] or None, default=None*) — Maximum `(major, minor)` DLPack version accepted by the consumer.
  Emits a `"dltensor_versioned"` v1.0 capsule when `major >= 1`,
  otherwise a legacy `"dltensor"` capsule.
- **`dl_device`** (*tuple[int, int] or None, default=None*) — Optional requested target `(device_type, device_id)`. When
  `device_type == 1` (`kDLCPU`), downloads to CPU and exports a
  host-backed capsule (e.g., for `numpy.from_dlpack`).
- **`copy`** (*bool or None, default=None*) — When `True` on CUDA, clones the GPU buffer before exporting so
  consumer mutations cannot alias `self`.

**Returns**

- **`PyCapsule`** — DLPack capsule with `shape=(nrows, ncols)` and
  `strides=(1, nrows)`.

**Raises**

- **`RuntimeError`** — If pinning the CUDA buffer or staging to host memory fails.

### `from_dlpack`

```python
libresparse.from_dlpack(ctx: Context, obj)
```

Import a 1D or 2D DLPack tensor as a GPU `DeviceVec` or `DenseMatrix`.

Dispatches automatically on tensor rank: 1D inputs are imported via
`DeviceVec.from_dlpack` and 2D inputs via `DenseMatrix.from_dlpack`.
Accepts any object implementing the DLPack v1.0 or legacy protocol
(`__dlpack__`) — including PyTorch CUDA/CPU tensors, CuPy arrays, JAX
arrays, NumPy arrays, and `libresparse` containers — as well as raw
DLPack `PyCapsule` objects.

On CUDA contexts, contiguous 1D CUDA tensors and Fortran-contiguous
(column-major) 2D CUDA tensors are transferred directly GPU-to-GPU via
`cuMemcpyDtoD_v2` with zero host round-trip. Row-major 2D CUDA tensors
and CPU tensors are automatically converted to column-major layout for
`DenseMatrix`.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context receiving the imported tensor.
- **`obj`** (*object*) — Any 1D or 2D array/tensor object exposing `__dlpack__` (with
  `float32` or `float64` single-lane IEEE dtype), or an unconsumed
  DLPack `PyCapsule`.

**Returns**

- **`DeviceVec or DenseMatrix`** — A GPU-resident `DeviceVec` if `obj` is 1D, or a column-major
  `DenseMatrix` if `obj` is 2D, matching the input dtype and residing
  on `ctx`.

**Raises**

- **`TypeError`** — If `obj` does not implement `__dlpack__` and is not a `PyCapsule`.
- **`ValueError`** — If the tensor rank is not 1 or 2, the dtype is not `float32` or
  `float64`, the CUDA tensor is non-contiguous, the CUDA device ordinal
  does not match `ctx`, the device type is unsupported, or the capsule
  was already consumed.
- **`BufferError`** — If a DLPack capsule contains a null managed tensor pointer.
- **`RuntimeError`** — If `float64` is requested on a WGSL WGPU context without `float64`
  support, or if a CUDA DLPack tensor is imported when compiled without
  the `cuda` feature.

**Notes**

When passing a raw `PyCapsule` without `ndim` or `shape` attributes,
this helper first attempts 1D import and falls back to 2D import; note that
DLPack capsules are single-use per specification, so passing the producer
tensor object (which exposes `ndim`/`shape`) is recommended over passing
a raw capsule.

**Examples**

```python
>>> import numpy as np
>>> import libresparse as ls
>>> ctx = ls.Context("auto")
>>> v = ls.from_dlpack(ctx, np.array([1.0, 2.0, 3.0], dtype=np.float32))
>>> isinstance(v, ls.DeviceVec)
True
>>> m = ls.from_dlpack(ctx, np.eye(4, dtype=np.float32))
>>> isinstance(m, ls.DenseMatrix)
True
```

## Sparse Matrix Formats {#sparse-matrix-formats}

### `class CsrMatrix`

GPU-resident Compressed Sparse Row (`CSR`) matrix with first-class `scipy.sparse` interop.

`CsrMatrix` is the primary general-purpose sparse matrix container in
`libresparse`, storing row pointers (`int32`), sorted column indices
(`int32`), and nonzero values (`float32` or `float64`) in GPU memory.
It is accepted directly by all sparse direct solvers (`SparseCholesky`,
`SparseLdlt`, `SparseLu`, `SparseQr`), preconditioners
(`Preconditioner`), Krylov solvers (`pcg`, `gmres`, `bicgstab`,
`minres`), eigensolvers (`lobpcg`), and randomized decompositions
(`rsvd`, `nystrom_approx`).

**Sparse Format Trade-Offs**

- `CsrMatrix`: Minimal memory footprint (no padding), canonical input for
  all solvers/preconditioners, ideal for irregular sparsity patterns and
  general SpMV/SpMM/SDDMM/SpSM.
- `SellCsMatrix` (via `to_sellcs`): Sliced ELLPACK (SELL-C-σ) sorts rows
  within windows of size `σ` to deliver coalesced warp-level memory access
  on GPUs when running repeated SpMV/SpMM on matrices with heterogeneous row
  lengths.
- `BlockedEllMatrix` (via `to_blocked_ell`): Dense `b × b` block
  storage tailored to multi-DOF PDE / FEM / CFD discretizations and
  high-throughput blocked SpMV/SpMM.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `shape` | property | Matrix dimensions as `(nrows, ncols)`. |
| `nnz` | property | Number of stored nonzero entries in the CSR matrix. |
| `dtype` | property | Element scalar precision string (`"float32"` or `"float64"`). |

#### `CsrMatrix.from_arrays`

```python
@staticmethod
def from_arrays(ctx, nrows, ncols, indptr, indices, data)
```

Upload a CSR sparse matrix from raw `(nrows, ncols, indptr, indices, data)` arrays.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`nrows`** (*int*) — Number of rows in the matrix.
- **`ncols`** (*int*) — Number of columns in the matrix.
- **`indptr`** (*np.ndarray or Sequence[int]*) — Row pointer array of length `nrows + 1` (`int32`, `int64`, or
  Python list of ints; cast to 32-bit indices internally).
- **`indices`** (*np.ndarray or Sequence[int]*) — Column index array of length `nnz` (`int32`, `int64`, or
  Python list of ints), sorted ascending within each row for canonical CSR.
- **`data`** (*np.ndarray*) — 1D NumPy array of length `nnz` with dtype `np.float32` or
  `np.float64`.

**Returns**

- **`CsrMatrix`** — GPU-resident CSR matrix with dtype matching `data`.

**Raises**

- **`TypeError`** — If `data` is not a 1D `float32` or `float64` NumPy array, or if
  `indptr`/`indices` cannot be converted to integer sequences.
- **`RuntimeError`** — If CSR invariants fail (invalid row pointers or out-of-range column
  indices) or if `float64` is unsupported on `ctx`.

#### `CsrMatrix.from_scipy`

```python
@staticmethod
def from_scipy(ctx, mat, dtype=None)
```

Ingest any `scipy.sparse` matrix or sparse array onto the GPU as canonical sorted CSR.

Calls `mat.tocsr()` followed by `sort_indices()` so `csr_matrix`,
`csc_matrix`, `coo_matrix`, `bsr_matrix`, and modern `*_array`
variants are all handled seamlessly.

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`mat`** (*scipy.sparse.spmatrix or scipy.sparse.sparray*) — Any SciPy sparse matrix/array supporting `.tocsr()` and
  `.sort_indices()`.
- **`dtype`** (*str or None, default=None*) — Optional precision override: `"float32"` / `"f32"` or
  `"float64"` / `"f64"`. When `None`, preserves `mat.dtype`.

**Returns**

- **`CsrMatrix`** — Canonical sorted GPU CSR matrix.

**Raises**

- **`ValueError`** — If `dtype` is provided and not a valid floating-point string literal.
- **`TypeError`** — If the resulting data array is not `float32` or `float64`.
- **`RuntimeError`** — If `float64` is requested on a WGSL WGPU context or validation fails.

#### `CsrMatrix.to_scipy`

```python
def to_scipy(self)
```

Download this GPU CSR matrix to a host `scipy.sparse.csr_matrix`.

**Returns**

- **`scipy.sparse.csr_matrix`** — Host SciPy CSR matrix with shape `self.shape` and dtype matching
  `self.dtype`.

**Raises**

- **`ImportError`** — If `scipy` is not installed in the Python environment.
- **`RuntimeError`** — If the device-to-host transfer fails.

#### `CsrMatrix.spmv`

```python
def spmv(self, x, alpha=1.0)
```

Compute the sparse matrix-vector product `y = α A x` (CSR SpMV) on GPU.

**Parameters**

- **`x`** (*DeviceVec*) — Input GPU vector of length `self.shape[1]` with matching backend
  and dtype.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α`.

**Returns**

- **`DeviceVec`** — Output GPU vector `y` of length `self.shape[0]`.

**Raises**

- **`TypeError`** — If `self` and `x` have mismatched backends or dtypes.
- **`RuntimeError`** — If dimensions do not match or kernel execution fails.

**References**

- Bell, N. & Garland, M. (2009). *Implementing sparse matrix-vector
  multiplication on throughput-oriented processors*. SC '09.

#### `CsrMatrix.spmm`

```python
def spmm(self, b, alpha=1.0)
```

Compute the sparse-dense matrix product `C = α A B` (CSR SpMM) on GPU.

**Parameters**

- **`b`** (*DenseMatrix*) — Dense GPU matrix of shape `(ncols, k)` with matching backend and dtype.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α`.

**Returns**

- **`DenseMatrix`** — Dense GPU matrix `C` of shape `(nrows, k)`.

**Raises**

- **`TypeError`** — If `self` and `b` have mismatched backends or dtypes.
- **`RuntimeError`** — If inner dimensions do not match or kernel execution fails.

**References**

- Hong, C. et al. (2019). *Adaptive sparse tiling for sparse matrix
  multiplication*. PPoPP '19.

#### `CsrMatrix.sddmm_inplace`

```python
def sddmm_inplace(self, a, b, alpha=1.0, beta=0.0, trans_a=False, trans_b=False)
```

Compute in-place Sampled Dense-Dense Matrix Multiplication (SDDMM) on GPU.

Updates the nonzero entries of `self` according to:

    self ← α · (op(A) op(B)) ⊙ pattern(self) + β · self

where `⊙ pattern(self)` restricts evaluation exclusively to the
stored sparsity pattern of `self`. Widely used in graph neural
networks (sparse attention), matrix completion, and factorized
recommender systems.

**Parameters**

- **`a`** (*DenseMatrix*) — Left dense factor `A` (shape `(m, k)` if `trans_a=False`, or
  `(k, m)` if `trans_a=True`).
- **`b`** (*DenseMatrix*) — Right dense factor `B` (shape `(k, n)` if `trans_b=False`, or
  `(n, k)` if `trans_b=True`).
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α` for the sampled product.
- **`beta`** (*float, default=0.0*) — Scalar multiplier `β` for the existing values of `self`.
- **`trans_a`** (*bool, default=False*) — If `True`, use `Aᵀ` in place of `A`.
- **`trans_b`** (*bool, default=False*) — If `True`, use `Bᵀ` in place of `B`.

**Returns**

- **`None`** — Modifies `self` in place.

**Raises**

- **`TypeError`** — If `self`, `a`, and `b` have mismatched backends or dtypes.
- **`RuntimeError`** — If matrix dimensions are incompatible or kernel execution fails.

**References**

- Nisa, I. et al. (2018). *Sampled dense matrix multiplication for
  high-performance machine learning*. HiPC 2018.

#### `CsrMatrix.spsm`

```python
def spsm(self, b, lower=True, unit_diag=False, alpha=1.0)
```

Solve a multi-RHS sparse triangular system `T X = α B` (SpSM) on GPU.

Performs level-set dependency analysis on the lower or upper triangular
part of `self` and solves for all `k` columns of `X` in parallel.

**Parameters**

- **`b`** (*DenseMatrix*) — Right-hand-side dense matrix `B` of shape `(n, k)` with matching
  backend and dtype.
- **`lower`** (*bool, default=True*) — If `True`, treat `self` as lower triangular (`L`); if `False`,
  treat `self` as upper triangular (`U`).
- **`unit_diag`** (*bool, default=False*) — If `True`, assume an implicit unit diagonal (`diag(T) = 1`) and
  ignore stored diagonal entries.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α` applied to `B`.

**Returns**

- **`DenseMatrix`** — Solution matrix `X` of shape `(n, k)`.

**Raises**

- **`TypeError`** — If `self` and `b` have mismatched backends or dtypes.
- **`RuntimeError`** — If `self` is non-square, singular (zero diagonal when
  `unit_diag=False`), or has incompatible dimensions with `b`.

**References**

- Naumov, M. (2011). *Parallel solution of sparse triangular linear
  systems in the preconditioned iterative methods on the GPU*. NVIDIA
  Technical Report NVR-2011-001.

#### `CsrMatrix.to_sellcs`

```python
def to_sellcs(self, slice_size=32, sigma=256)
```

Convert this CSR matrix into Sliced ELLPACK (`SELL-C-σ`) format.

**Parameters**

- **`slice_size`** (*int, default=32*) — Number of rows per slice `C` (typically 32 to match a GPU warp).
- **`sigma`** (*int, default=256*) — Sorting window length `σ` (number of rows sorted by row length to
  minimize padding; `1` disables sorting, larger values reduce padding).

**Returns**

- **`SellCsMatrix`** — Converted GPU `SELL-C-σ` sparse matrix.

**Raises**

- **`RuntimeError`** — If `slice_size` or `sigma` is invalid or conversion fails.

**References**

- Kreutzer, M., Hager, G., Wellein, G., Fehske, H., & Bishop, A. R.
  (2014). *A unified sparse matrix data format for efficient general
  sparse matrix-vector multiplication on modern processors with wide
  SIMD units*. SIAM J. Sci. Comput., 36(5), C401–C423.

#### `CsrMatrix.to_blocked_ell`

```python
def to_blocked_ell(self, block_size)
```

Convert this CSR matrix into Blocked-ELLPACK (`BlockedEllMatrix`) format.

**Parameters**

- **`block_size`** (*int*) — Square block dimension `b` (must divide both `nrows` and `ncols`
  or satisfy backend padding rules).

**Returns**

- **`BlockedEllMatrix`** — Converted GPU Blocked-ELLPACK sparse matrix with `b × b` blocks.

**Raises**

- **`RuntimeError`** — If `block_size` is zero or incompatible with matrix dimensions.

### `class SellCsMatrix`

GPU-resident Sliced ELLPACK (`SELL-C-σ`) sparse matrix.

`SellCsMatrix` partitions rows into warp-sized slices of `C` rows
(`slice_size`) and locally sorts rows within windows of `σ` rows
(`sigma`) by decreasing row length before padding each slice to its local
maximum row length. This yields coalesced GPU memory accesses and high
memory bandwidth during repeated SpMV and SpMM operations, while avoiding
the excessive padding of global ELLPACK on power-law or variable-degree
matrices.

**Common Usage**

Convert a `CsrMatrix` once via `SellCsMatrix.from_csr` (or
`csr.to_sellcs()`) when performing many matrix-vector or matrix-matrix
products (e.g., explicit time stepping, power iteration, or iterative
solvers). Inspect `fill_ratio` to verify low padding overhead (values
close to `1.0` indicate minimal zero-padding).

**References**

- Kreutzer, M., Hager, G., Wellein, G., Fehske, H., & Bishop, A. R. (2014).
  *A unified sparse matrix data format for efficient general sparse
  matrix-vector multiplication on modern processors with wide SIMD units*.
  SIAM J. Sci. Comput., 36(5), C401–C423.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `shape` | property | Matrix dimensions as `(nrows, ncols)`. |
| `fill_ratio` | property | Ratio of stored padded slots to true nonzero entries (`stored_slots / nnz ≥ 1.0`). |
| `dtype` | property | Element scalar precision string (`"float32"` or `"float64"`). |

#### `SellCsMatrix.from_csr`

```python
@staticmethod
def from_csr(csr, slice_size=32, sigma=256)
```

Convert a GPU `CsrMatrix` into `SELL-C-σ` format.

**Parameters**

- **`csr`** (*CsrMatrix*) — Source GPU CSR sparse matrix.
- **`slice_size`** (*int, default=32*) — Slice height `C` (number of rows grouped into each SIMD/warp
  slice; 32 matches a CUDA warp).
- **`sigma`** (*int, default=256*) — Sorting scope `σ` (number of consecutive rows sorted by row
  length before slicing; `1` disables sorting, larger multiples of
  `slice_size` reduce padding at the cost of permutation).

**Returns**

- **`SellCsMatrix`** — GPU `SELL-C-σ` matrix with the same shape, values, backend, and
  dtype as `csr`.

**Raises**

- **`RuntimeError`** — If `slice_size` or `sigma` is invalid or format conversion fails.

**References**

- Kreutzer, M. et al. (2014). *SIAM J. Sci. Comput.*, 36(5), C401–C423.

#### `SellCsMatrix.to_csr`

```python
def to_csr(self)
```

Convert this `SELL-C-σ` matrix back into canonical GPU `CsrMatrix` format.

Reverses any row permutation introduced by sorting scope `σ` and
strips padding entries.

**Returns**

- **`CsrMatrix`** — Equivalent GPU CSR matrix.

**Raises**

- **`RuntimeError`** — If format conversion fails.

#### `SellCsMatrix.spmv`

```python
def spmv(self, x, alpha=1.0)
```

Compute the sparse matrix-vector product `y = α A x` (SELL-C-σ SpMV) on GPU.

**Parameters**

- **`x`** (*DeviceVec*) — Input GPU vector of length `self.shape[1]` with matching backend
  and dtype.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α`.

**Returns**

- **`DeviceVec`** — Output GPU vector `y` of length `self.shape[0]`.

**Raises**

- **`TypeError`** — If `self` and `x` have mismatched backends or dtypes.
- **`RuntimeError`** — If dimensions do not match or kernel execution fails.

#### `SellCsMatrix.spmm`

```python
def spmm(self, b, alpha=1.0)
```

Compute the sparse-dense matrix product `C = α A B` (SELL-C-σ SpMM) on GPU.

**Parameters**

- **`b`** (*DenseMatrix*) — Dense GPU matrix of shape `(ncols, k)` with matching backend and dtype.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α`.

**Returns**

- **`DenseMatrix`** — Dense GPU matrix `C` of shape `(nrows, k)`.

**Raises**

- **`TypeError`** — If `self` and `b` have mismatched backends or dtypes.
- **`RuntimeError`** — If inner dimensions do not match or kernel execution fails.

### `class BlockedEllMatrix`

GPU-resident Blocked-ELLPACK (`CUSPARSE_FORMAT_BLOCKED_ELL`) sparse matrix.

`BlockedEllMatrix` stores sparse matrices composed of dense `b × b`
square blocks using a fixed number of block-columns per block-row (padded
with sentinel block-column indices). This layout amortizes index bandwidth
by `b²`, enables dense register/shared-memory blocking, and matches the
`cuSPARSE` Blocked-ELL format for high-throughput SpMV and SpMM.

**Common Usage**

Ideal for coupled multi-DOF finite element (FEM), finite volume (CFD),
structural mechanics (e.g., 3-DOF elasticity `b = 3` or 6-DOF shells
`b = 6`), and block-sparse deep learning workloads. Construct directly
from a `scipy.sparse.bsr_matrix` via `BlockedEllMatrix.from_scipy_bsr`
or from a `CsrMatrix` via `BlockedEllMatrix.from_csr`.

**References**

- NVIDIA cuSPARSE Documentation — *Blocked-ELL Storage Format*
  (`CUSPARSE_FORMAT_BLOCKED_ELL`).

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `shape` | property | Scalar matrix dimensions as `(nrows, ncols)`. |
| `block_size` | property | Square dense block dimension `b` (each stored block is `b × b`). |
| `dtype` | property | Element scalar precision string (`"float32"` or `"float64"`). |

#### `BlockedEllMatrix.from_csr`

```python
@staticmethod
def from_csr(csr, block_size)
```

Convert a GPU `CsrMatrix` into Blocked-ELLPACK format with square `block_size × block_size` blocks.

**Parameters**

- **`csr`** (*CsrMatrix*) — Source GPU CSR sparse matrix.
- **`block_size`** (*int*) — Square block dimension `b > 0`.

**Returns**

- **`BlockedEllMatrix`** — GPU Blocked-ELLPACK matrix with the same backend and dtype as `csr`.

**Raises**

- **`RuntimeError`** — If `block_size` is zero or incompatible with `csr.shape`, or if
  format conversion fails.

#### `BlockedEllMatrix.from_scipy_bsr`

```python
@staticmethod
def from_scipy_bsr(ctx, mat)
```

Ingest a `scipy.sparse.bsr_matrix` (or any SciPy sparse matrix via `.tobsr()`) directly.

Preserves the block structure of `mat` without unpacking to scalar CSR.
The matrix must have square blocks (`blocksize[0] == blocksize[1] > 0`).

**Parameters**

- **`ctx`** (*Context*) — Target GPU execution context.
- **`mat`** (*scipy.sparse.bsr_matrix or scipy.sparse.spmatrix*) — SciPy BSR matrix (or any sparse matrix implementing `.tobsr()`)
  with square blocks and `float32` or `float64` data.

**Returns**

- **`BlockedEllMatrix`** — GPU Blocked-ELLPACK matrix matching `mat`'s block size and dtype.

**Raises**

- **`ValueError`** — If `mat.tobsr().blocksize` is non-square or zero.
- **`TypeError`** — If the BSR data array is not `float32` or `float64`.
- **`RuntimeError`** — If `float64` is unsupported on `ctx` or BSR-to-Blocked-ELL
  conversion fails.

#### `BlockedEllMatrix.to_csr`

```python
def to_csr(self)
```

Convert this Blocked-ELLPACK matrix back into canonical GPU `CsrMatrix` format.

**Returns**

- **`CsrMatrix`** — Equivalent scalar GPU CSR matrix.

**Raises**

- **`RuntimeError`** — If format conversion fails.

#### `BlockedEllMatrix.spmv`

```python
def spmv(self, x, alpha=1.0)
```

Compute the sparse matrix-vector product `y = α A x` (Blocked-ELL SpMV) on GPU.

**Parameters**

- **`x`** (*DeviceVec*) — Input GPU vector of length `self.shape[1]` with matching backend
  and dtype.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α`.

**Returns**

- **`DeviceVec`** — Output GPU vector `y` of length `self.shape[0]`.

**Raises**

- **`TypeError`** — If `self` and `x` have mismatched backends or dtypes.
- **`RuntimeError`** — If dimensions do not match or kernel execution fails.

#### `BlockedEllMatrix.spmm`

```python
def spmm(self, b, alpha=1.0)
```

Compute the sparse-dense matrix product `C = α A B` (Blocked-ELL SpMM) on GPU.

**Parameters**

- **`b`** (*DenseMatrix*) — Dense GPU matrix of shape `(ncols, k)` with matching backend and dtype.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α`.

**Returns**

- **`DenseMatrix`** — Dense GPU matrix `C` of shape `(nrows, k)`.

**Raises**

- **`TypeError`** — If `self` and `b` have mismatched backends or dtypes.
- **`RuntimeError`** — If inner dimensions do not match or kernel execution fails.

## Sparse Direct Solvers {#sparse-direct-solvers}

### `class SparseCholesky`

GPU sparse direct solver supporting analyze-once, refactorize-many workflows.

Direct sparse solvers compute an exact matrix factorization on GPU after
fill-reducing symbolic analysis (elimination tree, supernodal/multifrontal
amalgamation). Once constructed via `factorize(A, ordering=...)`, the
symbolic analysis can be reused across any number of numerical updates with
identical sparsity pattern via `refactorize(A_new)` — ideal for Newton
iterations, interior-point KKT systems, implicit time integration, and
parameter sweeps — and solved for arbitrarily many right-hand sides via
`solve(b)`.

**Matrix Class Requirements (Direct Solver Family)**

- `SparseCholesky`: Symmetric Positive Definite (SPD) square `A`.
  Computes `P A Pᵀ = L Lᵀ` via multifrontal/supernodal Cholesky.
  Supports optional Tensor Core low-precision frontal Schur updates via
  `set_low_precision`.
- `SparseLdlt`: Symmetric Indefinite (e.g., saddle-point / KKT) square
  `A`. Computes `P A Pᵀ = L D Lᵀ` with Bunch–Kaufman 1×1 and 2×2
  block-diagonal pivoting in `D`.
- `SparseLu`: General nonsymmetric nonsingular square `A`. Computes
  `P A Q = L U` with partial pivoting and fill-reducing column/symmetric
  ordering. Supports optional Tensor Core low-precision frontal updates via
  `set_low_precision`.
- `SparseQr`: General rectangular (`m ≥ n`, full column rank) or square
  `A`. Computes `A P = Q R` via multifrontal Householder QR and solves
  linear least-squares problems `min_x ‖A x - b‖₂` in `solve(b)`.

**References**

- Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.
- Liu, J. W. H. (1992). *The multifrontal method for sparse matrix
  solution: theory and practice*. SIAM Review, 34(1), 82–109.
- Duff, I. S. & Reid, J. K. (1983). *The multifrontal solution of
  indefinite sparse symmetric linear equations*. ACM Trans. Math. Softw.,
  9(3), 302–325.
- Davis, T. A. (2011). *Algorithm 915, SuiteSparseQR: Multifrontal
  multithreaded rank-revealing sparse QR factorization*. ACM Trans. Math.
  Softw., 38(1).
- Golub, G. H. & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.).
  Johns Hopkins University Press.

#### `SparseCholesky.factorize`

```python
@staticmethod
def factorize(a, ordering="amd")
```

Perform fill-reducing symbolic analysis and numerical factorization of a GPU `CsrMatrix`.

**Parameters**

- **`a`** (*CsrMatrix*) — GPU sparse coefficient matrix satisfying the solver's structural
  and definiteness requirements (SPD for `SparseCholesky`,
  symmetric indefinite for `SparseLdlt`, square nonsingular for
  `SparseLu`, or `m ≥ n` full-column-rank for `SparseQr`).
- **`ordering`** (*str, default="amd"*) — Fill-reducing permutation algorithm (case-insensitive):
  - `"amd"`: Approximate Minimum Degree (recommended default for
    symmetric/general sparse matrices).
  - `"colamd"`: Column Approximate Minimum Degree (well-suited
    for nonsymmetric `SparseLu` and rectangular `SparseQr`).
  - `"nd"` / `"nested_dissection"` / `"nesteddissection"`:
    Nested Dissection (recommended for large 2D/3D PDE meshes).
  - `"natural"` / `"none"`: Identity permutation (no reordering).

**Returns**

- **`SparseCholesky or SparseLdlt or SparseLu or SparseQr`** — Factorized direct solver handle ready for `solve` and
  `refactorize`.

**Raises**

- **`ValueError`** — If `ordering` is not one of `"amd"`, `"colamd"`, `"nd"`,
  or `"natural"` (and accepted aliases).
- **`RuntimeError`** — If matrix dimensions are invalid, the matrix is numerically
  singular (or not SPD for `SparseCholesky`), or GPU factorization
  fails.

**References**

- Amestoy, P. R., Davis, T. A., & Duff, I. S. (1996). *An approximate
  minimum degree ordering algorithm*. SIAM J. Matrix Anal. Appl.,
  17(4), 886–905.
- Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.

#### `SparseCholesky.refactorize`

```python
def refactorize(self, a)
```

Numerically refactorize with updated matrix values sharing the exact same sparsity pattern.

Reuses the fill-reducing ordering, elimination tree, and symbolic
factor structure computed during `factorize`, avoiding repeated
symbolic analysis overhead in nonlinear or time-stepping loops.

**Parameters**

- **`a`** (*CsrMatrix*) — Updated GPU CSR matrix with the same shape, sparsity pattern,
  backend, and dtype as the matrix originally passed to
  `factorize`.

**Returns**

- **`None`** — Updates the stored numerical factors in place.

**Raises**

- **`TypeError`** — If `a` has a different backend or dtype than `self`.
- **`RuntimeError`** — If the sparsity pattern/dimensions changed, the updated matrix
  is singular (or not SPD for `SparseCholesky`), or numerical
  factorization fails.

#### `SparseCholesky.solve`

```python
def solve(self, b)
```

Solve `A x = b` (or least-squares `min_x ‖A x - b‖₂` for `SparseQr`) on GPU.

Applies the precomputed permutation and forward/backward triangular
(or Householder `Qᵀ` + triangular `R`) solves using the stored
numerical factorization.

**Parameters**

- **`b`** (*DeviceVec*) — Right-hand-side GPU vector of length `nrows` with matching
  backend and dtype.

**Returns**

- **`DeviceVec`** — Solution vector `x` of length `ncols` on GPU.

**Raises**

- **`TypeError`** — If `b` has a different backend or dtype than `self`.
- **`RuntimeError`** — If `len(b) != nrows` or the triangular solve fails.

#### `SparseCholesky.set_low_precision`

```python
def set_low_precision(self, precision=None)
```

Configure optional Tensor Core low-precision arithmetic for frontal Schur updates.

Available on `SparseCholesky` and `SparseLu`. Enables
hardware Tensor Core (`f16`, `bf16`, or `tf32`) GEMM/SYRK
updates on large frontal matrices during subsequent
`refactorize` calls on `float32` factorizations, typically
paired with iterative refinement
(`mixed_precision_sparse_*_lowp_solve`) to recover full
working accuracy.

**Parameters**

- **`precision`** (*str or None, default=None*) — Low-precision Tensor Core mode (case-insensitive):
  - `"f16"` / `"fp16"` / `"float16"` / `"half"`: IEEE FP16.
  - `"bf16"` / `"bfloat16"`: Brain Floating Point 16.
  - `"tf32"` / `"tensorfloat32"`: NVIDIA TensorFloat-32.
  - `None`: Disable low-precision updates and use full
    working precision.

**Returns**

- **`None`**

**Raises**

- **`ValueError`** — If `precision` is not `None` or one of the supported
  low-precision strings.

### `class SparseLdlt`

GPU sparse direct solver supporting analyze-once, refactorize-many workflows.

Direct sparse solvers compute an exact matrix factorization on GPU after
fill-reducing symbolic analysis (elimination tree, supernodal/multifrontal
amalgamation). Once constructed via `factorize(A, ordering=...)`, the
symbolic analysis can be reused across any number of numerical updates with
identical sparsity pattern via `refactorize(A_new)` — ideal for Newton
iterations, interior-point KKT systems, implicit time integration, and
parameter sweeps — and solved for arbitrarily many right-hand sides via
`solve(b)`.

**Matrix Class Requirements (Direct Solver Family)**

- `SparseCholesky`: Symmetric Positive Definite (SPD) square `A`.
  Computes `P A Pᵀ = L Lᵀ` via multifrontal/supernodal Cholesky.
  Supports optional Tensor Core low-precision frontal Schur updates via
  `set_low_precision`.
- `SparseLdlt`: Symmetric Indefinite (e.g., saddle-point / KKT) square
  `A`. Computes `P A Pᵀ = L D Lᵀ` with Bunch–Kaufman 1×1 and 2×2
  block-diagonal pivoting in `D`.
- `SparseLu`: General nonsymmetric nonsingular square `A`. Computes
  `P A Q = L U` with partial pivoting and fill-reducing column/symmetric
  ordering. Supports optional Tensor Core low-precision frontal updates via
  `set_low_precision`.
- `SparseQr`: General rectangular (`m ≥ n`, full column rank) or square
  `A`. Computes `A P = Q R` via multifrontal Householder QR and solves
  linear least-squares problems `min_x ‖A x - b‖₂` in `solve(b)`.

**References**

- Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.
- Liu, J. W. H. (1992). *The multifrontal method for sparse matrix
  solution: theory and practice*. SIAM Review, 34(1), 82–109.
- Duff, I. S. & Reid, J. K. (1983). *The multifrontal solution of
  indefinite sparse symmetric linear equations*. ACM Trans. Math. Softw.,
  9(3), 302–325.
- Davis, T. A. (2011). *Algorithm 915, SuiteSparseQR: Multifrontal
  multithreaded rank-revealing sparse QR factorization*. ACM Trans. Math.
  Softw., 38(1).
- Golub, G. H. & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.).
  Johns Hopkins University Press.

#### `SparseLdlt.factorize`

```python
@staticmethod
def factorize(a, ordering="amd")
```

Perform fill-reducing symbolic analysis and numerical factorization of a GPU `CsrMatrix`.

**Parameters**

- **`a`** (*CsrMatrix*) — GPU sparse coefficient matrix satisfying the solver's structural
  and definiteness requirements (SPD for `SparseCholesky`,
  symmetric indefinite for `SparseLdlt`, square nonsingular for
  `SparseLu`, or `m ≥ n` full-column-rank for `SparseQr`).
- **`ordering`** (*str, default="amd"*) — Fill-reducing permutation algorithm (case-insensitive):
  - `"amd"`: Approximate Minimum Degree (recommended default for
    symmetric/general sparse matrices).
  - `"colamd"`: Column Approximate Minimum Degree (well-suited
    for nonsymmetric `SparseLu` and rectangular `SparseQr`).
  - `"nd"` / `"nested_dissection"` / `"nesteddissection"`:
    Nested Dissection (recommended for large 2D/3D PDE meshes).
  - `"natural"` / `"none"`: Identity permutation (no reordering).

**Returns**

- **`SparseCholesky or SparseLdlt or SparseLu or SparseQr`** — Factorized direct solver handle ready for `solve` and
  `refactorize`.

**Raises**

- **`ValueError`** — If `ordering` is not one of `"amd"`, `"colamd"`, `"nd"`,
  or `"natural"` (and accepted aliases).
- **`RuntimeError`** — If matrix dimensions are invalid, the matrix is numerically
  singular (or not SPD for `SparseCholesky`), or GPU factorization
  fails.

**References**

- Amestoy, P. R., Davis, T. A., & Duff, I. S. (1996). *An approximate
  minimum degree ordering algorithm*. SIAM J. Matrix Anal. Appl.,
  17(4), 886–905.
- Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.

#### `SparseLdlt.refactorize`

```python
def refactorize(self, a)
```

Numerically refactorize with updated matrix values sharing the exact same sparsity pattern.

Reuses the fill-reducing ordering, elimination tree, and symbolic
factor structure computed during `factorize`, avoiding repeated
symbolic analysis overhead in nonlinear or time-stepping loops.

**Parameters**

- **`a`** (*CsrMatrix*) — Updated GPU CSR matrix with the same shape, sparsity pattern,
  backend, and dtype as the matrix originally passed to
  `factorize`.

**Returns**

- **`None`** — Updates the stored numerical factors in place.

**Raises**

- **`TypeError`** — If `a` has a different backend or dtype than `self`.
- **`RuntimeError`** — If the sparsity pattern/dimensions changed, the updated matrix
  is singular (or not SPD for `SparseCholesky`), or numerical
  factorization fails.

#### `SparseLdlt.solve`

```python
def solve(self, b)
```

Solve `A x = b` (or least-squares `min_x ‖A x - b‖₂` for `SparseQr`) on GPU.

Applies the precomputed permutation and forward/backward triangular
(or Householder `Qᵀ` + triangular `R`) solves using the stored
numerical factorization.

**Parameters**

- **`b`** (*DeviceVec*) — Right-hand-side GPU vector of length `nrows` with matching
  backend and dtype.

**Returns**

- **`DeviceVec`** — Solution vector `x` of length `ncols` on GPU.

**Raises**

- **`TypeError`** — If `b` has a different backend or dtype than `self`.
- **`RuntimeError`** — If `len(b) != nrows` or the triangular solve fails.

### `class SparseLu`

GPU sparse direct solver supporting analyze-once, refactorize-many workflows.

Direct sparse solvers compute an exact matrix factorization on GPU after
fill-reducing symbolic analysis (elimination tree, supernodal/multifrontal
amalgamation). Once constructed via `factorize(A, ordering=...)`, the
symbolic analysis can be reused across any number of numerical updates with
identical sparsity pattern via `refactorize(A_new)` — ideal for Newton
iterations, interior-point KKT systems, implicit time integration, and
parameter sweeps — and solved for arbitrarily many right-hand sides via
`solve(b)`.

**Matrix Class Requirements (Direct Solver Family)**

- `SparseCholesky`: Symmetric Positive Definite (SPD) square `A`.
  Computes `P A Pᵀ = L Lᵀ` via multifrontal/supernodal Cholesky.
  Supports optional Tensor Core low-precision frontal Schur updates via
  `set_low_precision`.
- `SparseLdlt`: Symmetric Indefinite (e.g., saddle-point / KKT) square
  `A`. Computes `P A Pᵀ = L D Lᵀ` with Bunch–Kaufman 1×1 and 2×2
  block-diagonal pivoting in `D`.
- `SparseLu`: General nonsymmetric nonsingular square `A`. Computes
  `P A Q = L U` with partial pivoting and fill-reducing column/symmetric
  ordering. Supports optional Tensor Core low-precision frontal updates via
  `set_low_precision`.
- `SparseQr`: General rectangular (`m ≥ n`, full column rank) or square
  `A`. Computes `A P = Q R` via multifrontal Householder QR and solves
  linear least-squares problems `min_x ‖A x - b‖₂` in `solve(b)`.

**References**

- Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.
- Liu, J. W. H. (1992). *The multifrontal method for sparse matrix
  solution: theory and practice*. SIAM Review, 34(1), 82–109.
- Duff, I. S. & Reid, J. K. (1983). *The multifrontal solution of
  indefinite sparse symmetric linear equations*. ACM Trans. Math. Softw.,
  9(3), 302–325.
- Davis, T. A. (2011). *Algorithm 915, SuiteSparseQR: Multifrontal
  multithreaded rank-revealing sparse QR factorization*. ACM Trans. Math.
  Softw., 38(1).
- Golub, G. H. & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.).
  Johns Hopkins University Press.

#### `SparseLu.factorize`

```python
@staticmethod
def factorize(a, ordering="amd")
```

Perform fill-reducing symbolic analysis and numerical factorization of a GPU `CsrMatrix`.

**Parameters**

- **`a`** (*CsrMatrix*) — GPU sparse coefficient matrix satisfying the solver's structural
  and definiteness requirements (SPD for `SparseCholesky`,
  symmetric indefinite for `SparseLdlt`, square nonsingular for
  `SparseLu`, or `m ≥ n` full-column-rank for `SparseQr`).
- **`ordering`** (*str, default="amd"*) — Fill-reducing permutation algorithm (case-insensitive):
  - `"amd"`: Approximate Minimum Degree (recommended default for
    symmetric/general sparse matrices).
  - `"colamd"`: Column Approximate Minimum Degree (well-suited
    for nonsymmetric `SparseLu` and rectangular `SparseQr`).
  - `"nd"` / `"nested_dissection"` / `"nesteddissection"`:
    Nested Dissection (recommended for large 2D/3D PDE meshes).
  - `"natural"` / `"none"`: Identity permutation (no reordering).

**Returns**

- **`SparseCholesky or SparseLdlt or SparseLu or SparseQr`** — Factorized direct solver handle ready for `solve` and
  `refactorize`.

**Raises**

- **`ValueError`** — If `ordering` is not one of `"amd"`, `"colamd"`, `"nd"`,
  or `"natural"` (and accepted aliases).
- **`RuntimeError`** — If matrix dimensions are invalid, the matrix is numerically
  singular (or not SPD for `SparseCholesky`), or GPU factorization
  fails.

**References**

- Amestoy, P. R., Davis, T. A., & Duff, I. S. (1996). *An approximate
  minimum degree ordering algorithm*. SIAM J. Matrix Anal. Appl.,
  17(4), 886–905.
- Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.

#### `SparseLu.refactorize`

```python
def refactorize(self, a)
```

Numerically refactorize with updated matrix values sharing the exact same sparsity pattern.

Reuses the fill-reducing ordering, elimination tree, and symbolic
factor structure computed during `factorize`, avoiding repeated
symbolic analysis overhead in nonlinear or time-stepping loops.

**Parameters**

- **`a`** (*CsrMatrix*) — Updated GPU CSR matrix with the same shape, sparsity pattern,
  backend, and dtype as the matrix originally passed to
  `factorize`.

**Returns**

- **`None`** — Updates the stored numerical factors in place.

**Raises**

- **`TypeError`** — If `a` has a different backend or dtype than `self`.
- **`RuntimeError`** — If the sparsity pattern/dimensions changed, the updated matrix
  is singular (or not SPD for `SparseCholesky`), or numerical
  factorization fails.

#### `SparseLu.solve`

```python
def solve(self, b)
```

Solve `A x = b` (or least-squares `min_x ‖A x - b‖₂` for `SparseQr`) on GPU.

Applies the precomputed permutation and forward/backward triangular
(or Householder `Qᵀ` + triangular `R`) solves using the stored
numerical factorization.

**Parameters**

- **`b`** (*DeviceVec*) — Right-hand-side GPU vector of length `nrows` with matching
  backend and dtype.

**Returns**

- **`DeviceVec`** — Solution vector `x` of length `ncols` on GPU.

**Raises**

- **`TypeError`** — If `b` has a different backend or dtype than `self`.
- **`RuntimeError`** — If `len(b) != nrows` or the triangular solve fails.

#### `SparseLu.set_low_precision`

```python
def set_low_precision(self, precision=None)
```

Configure optional Tensor Core low-precision arithmetic for frontal Schur updates.

Available on `SparseCholesky` and `SparseLu`. Enables
hardware Tensor Core (`f16`, `bf16`, or `tf32`) GEMM/SYRK
updates on large frontal matrices during subsequent
`refactorize` calls on `float32` factorizations, typically
paired with iterative refinement
(`mixed_precision_sparse_*_lowp_solve`) to recover full
working accuracy.

**Parameters**

- **`precision`** (*str or None, default=None*) — Low-precision Tensor Core mode (case-insensitive):
  - `"f16"` / `"fp16"` / `"float16"` / `"half"`: IEEE FP16.
  - `"bf16"` / `"bfloat16"`: Brain Floating Point 16.
  - `"tf32"` / `"tensorfloat32"`: NVIDIA TensorFloat-32.
  - `None`: Disable low-precision updates and use full
    working precision.

**Returns**

- **`None`**

**Raises**

- **`ValueError`** — If `precision` is not `None` or one of the supported
  low-precision strings.

### `class SparseQr`

GPU sparse direct solver supporting analyze-once, refactorize-many workflows.

Direct sparse solvers compute an exact matrix factorization on GPU after
fill-reducing symbolic analysis (elimination tree, supernodal/multifrontal
amalgamation). Once constructed via `factorize(A, ordering=...)`, the
symbolic analysis can be reused across any number of numerical updates with
identical sparsity pattern via `refactorize(A_new)` — ideal for Newton
iterations, interior-point KKT systems, implicit time integration, and
parameter sweeps — and solved for arbitrarily many right-hand sides via
`solve(b)`.

**Matrix Class Requirements (Direct Solver Family)**

- `SparseCholesky`: Symmetric Positive Definite (SPD) square `A`.
  Computes `P A Pᵀ = L Lᵀ` via multifrontal/supernodal Cholesky.
  Supports optional Tensor Core low-precision frontal Schur updates via
  `set_low_precision`.
- `SparseLdlt`: Symmetric Indefinite (e.g., saddle-point / KKT) square
  `A`. Computes `P A Pᵀ = L D Lᵀ` with Bunch–Kaufman 1×1 and 2×2
  block-diagonal pivoting in `D`.
- `SparseLu`: General nonsymmetric nonsingular square `A`. Computes
  `P A Q = L U` with partial pivoting and fill-reducing column/symmetric
  ordering. Supports optional Tensor Core low-precision frontal updates via
  `set_low_precision`.
- `SparseQr`: General rectangular (`m ≥ n`, full column rank) or square
  `A`. Computes `A P = Q R` via multifrontal Householder QR and solves
  linear least-squares problems `min_x ‖A x - b‖₂` in `solve(b)`.

**References**

- Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.
- Liu, J. W. H. (1992). *The multifrontal method for sparse matrix
  solution: theory and practice*. SIAM Review, 34(1), 82–109.
- Duff, I. S. & Reid, J. K. (1983). *The multifrontal solution of
  indefinite sparse symmetric linear equations*. ACM Trans. Math. Softw.,
  9(3), 302–325.
- Davis, T. A. (2011). *Algorithm 915, SuiteSparseQR: Multifrontal
  multithreaded rank-revealing sparse QR factorization*. ACM Trans. Math.
  Softw., 38(1).
- Golub, G. H. & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.).
  Johns Hopkins University Press.

#### `SparseQr.factorize`

```python
@staticmethod
def factorize(a, ordering="amd")
```

Perform fill-reducing symbolic analysis and numerical factorization of a GPU `CsrMatrix`.

**Parameters**

- **`a`** (*CsrMatrix*) — GPU sparse coefficient matrix satisfying the solver's structural
  and definiteness requirements (SPD for `SparseCholesky`,
  symmetric indefinite for `SparseLdlt`, square nonsingular for
  `SparseLu`, or `m ≥ n` full-column-rank for `SparseQr`).
- **`ordering`** (*str, default="amd"*) — Fill-reducing permutation algorithm (case-insensitive):
  - `"amd"`: Approximate Minimum Degree (recommended default for
    symmetric/general sparse matrices).
  - `"colamd"`: Column Approximate Minimum Degree (well-suited
    for nonsymmetric `SparseLu` and rectangular `SparseQr`).
  - `"nd"` / `"nested_dissection"` / `"nesteddissection"`:
    Nested Dissection (recommended for large 2D/3D PDE meshes).
  - `"natural"` / `"none"`: Identity permutation (no reordering).

**Returns**

- **`SparseCholesky or SparseLdlt or SparseLu or SparseQr`** — Factorized direct solver handle ready for `solve` and
  `refactorize`.

**Raises**

- **`ValueError`** — If `ordering` is not one of `"amd"`, `"colamd"`, `"nd"`,
  or `"natural"` (and accepted aliases).
- **`RuntimeError`** — If matrix dimensions are invalid, the matrix is numerically
  singular (or not SPD for `SparseCholesky`), or GPU factorization
  fails.

**References**

- Amestoy, P. R., Davis, T. A., & Duff, I. S. (1996). *An approximate
  minimum degree ordering algorithm*. SIAM J. Matrix Anal. Appl.,
  17(4), 886–905.
- Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.

#### `SparseQr.refactorize`

```python
def refactorize(self, a)
```

Numerically refactorize with updated matrix values sharing the exact same sparsity pattern.

Reuses the fill-reducing ordering, elimination tree, and symbolic
factor structure computed during `factorize`, avoiding repeated
symbolic analysis overhead in nonlinear or time-stepping loops.

**Parameters**

- **`a`** (*CsrMatrix*) — Updated GPU CSR matrix with the same shape, sparsity pattern,
  backend, and dtype as the matrix originally passed to
  `factorize`.

**Returns**

- **`None`** — Updates the stored numerical factors in place.

**Raises**

- **`TypeError`** — If `a` has a different backend or dtype than `self`.
- **`RuntimeError`** — If the sparsity pattern/dimensions changed, the updated matrix
  is singular (or not SPD for `SparseCholesky`), or numerical
  factorization fails.

#### `SparseQr.solve`

```python
def solve(self, b)
```

Solve `A x = b` (or least-squares `min_x ‖A x - b‖₂` for `SparseQr`) on GPU.

Applies the precomputed permutation and forward/backward triangular
(or Householder `Qᵀ` + triangular `R`) solves using the stored
numerical factorization.

**Parameters**

- **`b`** (*DeviceVec*) — Right-hand-side GPU vector of length `nrows` with matching
  backend and dtype.

**Returns**

- **`DeviceVec`** — Solution vector `x` of length `ncols` on GPU.

**Raises**

- **`TypeError`** — If `b` has a different backend or dtype than `self`.
- **`RuntimeError`** — If `len(b) != nrows` or the triangular solve fails.

## GPU Preconditioners {#gpu-preconditioners}

### `class Preconditioner`

GPU preconditioner approximating `M⁻¹ ≈ A⁻¹` for Krylov solvers and eigensolvers.

`Preconditioner` wraps a GPU-resident preconditioning operator created
through one of its static factory constructors and can be passed directly to
`pcg`, `gmres`, `bicgstab`, `minres`, and `lobpcg`, or applied
manually via `M.apply(r)`.

**Choosing a Preconditioner & Solver Pairing**

- `Preconditioner.amg(A)` (Smoothed-Aggregation Algebraic Multigrid):
  Optimal O(n) scalability for elliptic PDEs (Poisson, elasticity, diffusion).
  Pairs with `pcg` (SPD) or `gmres`/`bicgstab` (general).
- `Preconditioner.schwarz(A, ...)` (1- or 2-Level Overlapping Schwarz DDM):
  Strong domain-decomposition preconditioner with optional coarse spaces
  (Nicolaides, GenEO/spectral, Schur-interface). Use `variant="additive"`
  with `pcg` (symmetric) or `variant="restricted"` (RAS) with `gmres` /
  `bicgstab` (nonsymmetric, faster convergence).
- `Preconditioner.ic0(A)` (Zero-fill Incomplete Cholesky):
  Symmetric positive definite preconditioner; pairs with `pcg` and
  `minres`/`lobpcg`.
- `Preconditioner.ilu0(A)` (Zero-fill Incomplete LU):
  General-purpose nonsymmetric preconditioner; pairs with `gmres` and
  `bicgstab`.
- `Preconditioner.jacobi(A)` (Diagonal scaling `M = diag(A)`):
  O(n) setup and application; useful for diagonally dominant systems or as a
  baseline with `pcg`, `minres`, `gmres`, `bicgstab`, or `lobpcg`.
- `Preconditioner.nystrom(A, mu=..., rank=...)` (Randomized Nyström):
  Spectrally adaptive SPD preconditioner for regularized kernel / ridge /
  SPSD systems `(A + μ I) x = b` with rapid eigenvalue decay; pairs with
  `pcg`.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `kind` | property | Preconditioner algorithm identifier. |

#### `Preconditioner.amg`

```python
@staticmethod
def amg(a)
```

Build a GPU Algebraic Multigrid (`AmgPreconditioner`) V-cycle preconditioner.

Constructs a smoothed-aggregation AMG hierarchy directly from the CSR
graph using default strength-of-connection, Galerkin coarse operators
`A_c = Pᵀ A P`, and GPU smoothers. Ideal for elliptic PDE discretizations
paired with `pcg` (for SPD `A`) or `gmres` / `bicgstab`.

**Parameters**

- **`a`** (*CsrMatrix*) — Square GPU CSR matrix `A`.

**Returns**

- **`Preconditioner`** — AMG preconditioner with `kind == "amg"`.

**Raises**

- **`RuntimeError`** — If `a` is non-square or hierarchy construction fails.

**References**

- Vaněk, P., Mandel, J., & Brezina, M. (1996). *Algebraic multigrid by
  smoothed aggregation for second and fourth order elliptic problems*.
  Computing, 56(3), 179–196.
- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
  SIAM.

#### `Preconditioner.schwarz`

```python
@staticmethod
def schwarz(a, num_subdomains=0, overlap=1, variant="restricted", local_solver="auto", coarse_space="nicolaides", coarse_modes=2, multiplicative_coarse=False, use_gpu_batched=True)
```

Build a 1-level or 2-level Overlapping Schwarz Domain Decomposition preconditioner.

Partitions the adjacency graph of `A` into `num_subdomains` subdomains,
extends each by `overlap` graph hops, solves local subdomain problems
(in batched GPU mode when enabled), and optionally adds a global coarse
correction for mesh-independent convergence.

Note that Restricted Additive Schwarz (`variant="restricted"` / `"ras"`)
is nonsymmetric and should be paired with `gmres` or `bicgstab`; use
`variant="additive"` (`"as"`) with symmetric local/coarse solvers when
pairing with `pcg`.

**Parameters**

- **`a`** (*CsrMatrix*) — Square GPU CSR matrix `A`.
- **`num_subdomains`** (*int, default=0*) — Number of graph subdomains. `0` selects an automatic count based on
  matrix size.
- **`overlap`** (*int, default=1*) — Algebraic graph overlap distance `δ ≥ 0` (number of adjacency hops
  added around each non-overlapping subdomain).
- **`variant`** (*str, default="restricted"*) — Schwarz prolongation/restriction variant (case-insensitive):
  - `"restricted"` / `"ras"`: Restricted Additive Schwarz (RAS;
    typically fewest iterations with `gmres` / `bicgstab`).
  - `"additive"` / `"as"`: Classical Additive Schwarz (symmetric for
    SPD `A`; compatible with `pcg`).
  - `"scaled_additive"` / `"scaled"` / `"scaledadditive"`:
    Partition-of-unity scaled Additive Schwarz.
- **`local_solver`** (*str, default="auto"*) — Subdomain factorization method (case-insensitive): `"auto"`,
  `"cholesky"` / `"chol"`, or `"lu"`.
- **`coarse_space`** (*str, default="nicolaides"*) — Second-level coarse space (case-insensitive):
  - `"none"`: 1-level Schwarz only (no coarse correction).
  - `"nicolaides"`: Piecewise-constant Nicolaides coarse space (1 DOF
    per subdomain).
  - `"spectral"` / `"geneo"`: GenEO spectral coarse space capturing
    low-energy subdomain modes (robust for high-contrast coefficients).
  - `"schur_interface"` / `"schur"` / `"schurinterface"`:
    Interface Schur-complement coarse space.
- **`coarse_modes`** (*int, default=2*) — Number of coarse modes extracted per subdomain (used by spectral /
  GenEO coarse spaces).
- **`multiplicative_coarse`** (*bool, default=False*) — If `True`, applies the coarse correction multiplicatively (hybrid
  Schwarz); if `False`, adds it additively.
- **`use_gpu_batched`** (*bool, default=True*) — If `True`, executes local subdomain solves using GPU batched kernels.

**Returns**

- **`Preconditioner`** — Overlapping Schwarz preconditioner with `kind == "schwarz"`.

**Raises**

- **`ValueError`** — If `variant`, `local_solver`, or `coarse_space` is unrecognized.
- **`RuntimeError`** — If `a` is non-square or subdomain/coarse setup fails.

**References**

- Cai, X.-C. & Sarkis, M. (1999). *A restricted additive Schwarz
  preconditioner for general sparse linear systems*. SIAM J. Sci. Comput.,
  21(2), 792–797.
- Toselli, A. & Widlund, O. (2005). *Domain Decomposition Methods —
  Algorithms and Theory*. Springer.
- Spillane, N. et al. (2014). *Abstract robust coarse spaces for systems
  of PDEs via generalized eigenproblems in the overlaps (GenEO)*. Numer.
  Math., 126(4), 741–770.

#### `Preconditioner.ilu0`

```python
@staticmethod
def ilu0(a)
```

Build a GPU zero-fill Incomplete LU (`ILU(0)`) preconditioner.

Computes an approximate factorization `M = L U ≈ A` retaining the exact
sparsity pattern of `A` (no fill-in). Intended for general nonsymmetric
systems solved with `gmres` or `bicgstab`.

**Parameters**

- **`a`** (*CsrMatrix*) — Square GPU CSR matrix `A` with nonzero diagonal entries.

**Returns**

- **`Preconditioner`** — ILU(0) preconditioner with `kind == "ilu0"`.

**Raises**

- **`RuntimeError`** — If `a` is non-square, encounters a zero pivot, or setup fails.

**References**

- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.),
  Chapter 10. SIAM.

#### `Preconditioner.ic0`

```python
@staticmethod
def ic0(a)
```

Build a GPU zero-fill Incomplete Cholesky (`IC(0)`) preconditioner for SPD matrices.

Computes an approximate symmetric factorization `M = L Lᵀ ≈ A` preserving
the lower-triangular sparsity pattern of `A`. Ideal for Symmetric Positive
Definite systems paired with `pcg`, `minres`, or `lobpcg`.

**Parameters**

- **`a`** (*CsrMatrix*) — Square Symmetric Positive Definite GPU CSR matrix `A`.

**Returns**

- **`Preconditioner`** — IC(0) preconditioner with `kind == "ic0"`.

**Raises**

- **`RuntimeError`** — If `a` is non-square, encounters a non-positive pivot during
  factorization, or setup fails.

**References**

- Meijerink, J. A. & van der Vorst, H. A. (1977). *An iterative solution
  method for linear systems of which the coefficient matrix is a symmetric
  M-matrix*. Math. Comp., 31(137), 148–162.
- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.),
  Section 10.3. SIAM.

#### `Preconditioner.jacobi`

```python
@staticmethod
def jacobi(a)
```

Build a GPU diagonal Jacobi preconditioner `M = diag(A)`.

Applies element-wise scaling `z_i = r_i / A_{ii}` in O(n) work and
memory. Symmetric when `A` has positive diagonal entries; compatible
with `pcg`, `minres`, `gmres`, `bicgstab`, and `lobpcg`.

**Parameters**

- **`a`** (*CsrMatrix*) — Square GPU CSR matrix `A`.

**Returns**

- **`Preconditioner`** — Jacobi preconditioner with `kind == "jacobi"`.

**Raises**

- **`RuntimeError`** — If `a` is non-square or setup fails.

**References**

- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.),
  Section 4.1. SIAM.

#### `Preconditioner.nystrom`

```python
@staticmethod
def nystrom(a, mu=0.0, rank=16, oversampling=0, shift=None, power_iters=0, sketch="gaussian", seed=None)
```

Build a GPU Frangella–Tropp–Udell Randomized Nyström preconditioner for `(A + μ I)`.

Forms a low-rank Nyström approximation `A_nys = U Λ Uᵀ ≈ A` of an SPSD
matrix `A` via randomized sketching and builds the Sherman–Morrison–Woodbury
inverse preconditioner:

    M⁻¹ = (λ_min + μ) U (Λ + μ I)⁻¹ Uᵀ + (I - U Uᵀ)

Designed to pair with `pcg` (or directly via `nystrom_pcg`) for kernel
ridge regression, Gaussian processes, and regularized inverse problems with
decaying spectra.

**Parameters**

- **`a`** (*CsrMatrix or DenseMatrix*) — Symmetric Positive Semi-Definite (SPSD) GPU matrix `A`. (For
  matrix-free Python callables, call
  `nystrom_approx(...).to_preconditioner(mu)`.)
- **`mu`** (*float, default=0.0*) — Regularization shift `μ ≥ 0` in `(A + μ I) x = b`.
- **`rank`** (*int, default=16*) — Target Nyström sketch rank `ℓ`.
- **`oversampling`** (*int, default=0*) — Additional oversampling columns `p ≥ 0` beyond `rank`.
- **`shift`** (*float or None, default=None*) — Optional numerical stabilization shift applied before Cholesky of
  the sketch Gram matrix (`None` chooses an automatic machine-epsilon
  shift).
- **`power_iters`** (*int, default=0*) — Number of subspace power iterations `q ≥ 0` to sharpen slowly
  decaying spectra.
- **`sketch`** (*str, default="gaussian"*) — Test-matrix distribution (case-insensitive): `"gaussian"` /
  `"gauss"` or `"srht"` / `"hadamard"` (Subsampled Randomized
  Hadamard Transform).
- **`seed`** (*int or None, default=None*) — Optional 64-bit RNG seed for reproducible sketches.

**Returns**

- **`Preconditioner`** — Nyström preconditioner with `kind == "nystrom"`.

**Raises**

- **`TypeError`** — If `a` is neither a `CsrMatrix` nor a `DenseMatrix`.
- **`ValueError`** — If `sketch` is not `"gaussian"` or `"srht"` (or accepted aliases).
- **`RuntimeError`** — If `a` is non-square, `mu`/`rank` is invalid, or sketching fails.

**References**

- Frangella, Z., Tropp, J. A., & Udell, M. (2023). *Randomized Nyström
  preconditioning*. SIAM J. Matrix Anal. Appl., 44(2), 718–752.
- Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). *Fixed-rank
  approximation of a positive-semidefinite matrix from streaming data*.
  NeurIPS 2017.

#### `Preconditioner.apply`

```python
def apply(self, r)
```

Apply the preconditioner `z = M⁻¹ r` to a GPU vector.

**Parameters**

- **`r`** (*DeviceVec*) — Input residual vector of length `n` with matching backend and dtype.

**Returns**

- **`DeviceVec`** — Preconditioned vector `z = M⁻¹ r` of length `n` on GPU.

**Raises**

- **`TypeError`** — If `self` and `r` have mismatched backends or dtypes.
- **`RuntimeError`** — If `len(r) != n` or preconditioner application fails.

## Iterative Krylov Solvers {#iterative-krylov-solvers}

### `class SolveReport`

Convergence summary returned by iterative Krylov linear solvers.

Returned as the second element of the `(x, report)` tuple produced by
`pcg`, `gmres`, `bicgstab`, and `minres`.

**Attributes**

- **`converged`** (*bool*) — `True` if the stopping criterion `‖r‖₂ ≤ rtol · ‖b‖₂` was satisfied
  within `max_iters` iterations, `False` otherwise.
- **`iterations`** (*int*) — Number of Krylov iterations performed before termination.
- **`residual_norm`** (*float*) — Final residual 2-norm `‖b - A x‖₂` (reported in `float64`).
- **`initial_residual_norm`** (*float*) — Initial residual 2-norm `‖b - A x₀‖₂` (equal to `‖b‖₂` when starting
  from the zero initial guess `x₀ = 0`).

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `converged` | `bool` | Whether the iterative solver satisfied the convergence tolerance. |
| `iterations` | `int` | Total number of Krylov iterations executed. |
| `residual_norm` | `float` | Final Euclidean residual norm `‖b - A x‖₂`. |
| `initial_residual_norm` | `float` | Initial Euclidean residual norm `‖b - A x₀‖₂`. |

### `pcg`

```python
libresparse.pcg(a, b, precond=None, rtol=1e-8, max_iters=500)
```

Solve a symmetric positive definite (SPD) linear system `A x = b` on GPU
using Preconditioned Conjugate Gradient (PCG).

Starting from the zero initial guess `x₀ = 0`, iterates until the relative
residual satisfies `‖b - A x‖₂ ≤ rtol · ‖b‖₂` (with `atol = 0`) or
`max_iters` is reached. Requires `A` to be symmetric positive definite
and `precond` (when supplied) to be an SPD approximation `M ≈ A` (e.g.,
`Preconditioner.amg`, `Preconditioner.ic0`, `Preconditioner.jacobi`,
`Preconditioner.schwarz`, or `Preconditioner.nystrom`).

**Parameters**

- **`a`** (*CsrMatrix*) — Square `(n, n)` symmetric positive definite GPU CSR matrix `A`.
- **`b`** (*DeviceVec*) — Right-hand side vector `b` of length `n` on the same backend and
  dtype as `a`.
- **`precond`** (*Preconditioner, optional*) — Optional SPD preconditioner `M⁻¹` matching `a`'s backend and dtype.
  If `None`, the identity preconditioner is used.
- **`rtol`** (*float, optional*) — Relative residual tolerance `‖r‖₂ / ‖b‖₂`. Default is `1e-8`.
- **`max_iters`** (*int, optional*) — Maximum number of PCG iterations. Default is `500`.

**Returns**

- **`tuple[DeviceVec, SolveReport]`** — `(x, report)` where `x` is the approximate solution vector on the
  GPU and `report` summarizes convergence status, iteration count, and
  residual norms.

**Raises**

- **`TypeError`** — If `a`, `b`, and `precond` do not share the same backend and
  floating-point dtype.
- **`RuntimeError`** — If matrix/vector dimensions are incompatible or the solver encounters
  a numerical breakdown (e.g., non-SPD operator or preconditioner).

**References**

- Hestenes, M. R., & Stiefel, E. (1952). *Methods of conjugate gradients for
  solving linear systems*. Journal of Research of the National Bureau of
  Standards, 49(6), 409–436.
- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
  SIAM.

### `gmres`

```python
libresparse.gmres(a, b, precond=None, restart=30, rtol=1e-8, max_iters=500)
```

Solve a general nonsymmetric linear system `A x = b` on GPU using
restarted Generalized Minimal Residual (GMRES(`m`)).

Builds an Arnoldi orthonormal basis of dimension up to `restart` per
cycle and minimizes `‖b - A x‖₂` over the Krylov subspace starting from
`x₀ = 0` until `‖b - A x‖₂ ≤ rtol · ‖b‖₂` or `max_iters` total
iterations are reached. Pairs naturally with `Preconditioner.ilu0`,
`Preconditioner.schwarz`, `Preconditioner.amg`, or
`Preconditioner.jacobi`.

**Parameters**

- **`a`** (*CsrMatrix*) — Square `(n, n)` GPU CSR matrix `A` (may be nonsymmetric and
  indefinite).
- **`b`** (*DeviceVec*) — Right-hand side vector `b` of length `n` on the same backend and
  dtype as `a`.
- **`precond`** (*Preconditioner, optional*) — Optional preconditioner `M⁻¹` matching `a`'s backend and dtype.
  If `None`, the identity preconditioner is used.
- **`restart`** (*int, optional*) — Krylov subspace dimension `m` between GMRES restarts. Larger values
  improve convergence robustness at the cost of `O(m · n)` device memory
  and `O(m² · n)` orthogonalization work per cycle. Default is `30`.
- **`rtol`** (*float, optional*) — Relative residual tolerance `‖r‖₂ / ‖b‖₂`. Default is `1e-8`.
- **`max_iters`** (*int, optional*) — Maximum total number of inner GMRES iterations across all restart
  cycles. Default is `500`.

**Returns**

- **`tuple[DeviceVec, SolveReport]`** — `(x, report)` where `x` is the approximate solution vector on the
  GPU and `report` summarizes convergence status, iteration count, and
  residual norms.

**Raises**

- **`TypeError`** — If `a`, `b`, and `precond` do not share the same backend and
  floating-point dtype.
- **`RuntimeError`** — If matrix/vector dimensions are incompatible, `restart == 0`, or the
  solver fails.

**References**

- Saad, Y., & Schultz, M. H. (1986). *GMRES: A generalized minimal residual
  algorithm for solving nonsymmetric linear systems*. SIAM Journal on
  Scientific and Statistical Computing, 7(3), 856–869.
- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
  SIAM.

### `bicgstab`

```python
libresparse.bicgstab(a, b, precond=None, rtol=1e-8, max_iters=500)
```

Solve a general nonsymmetric linear system `A x = b` on GPU using
Preconditioned Bi-Conjugate Gradient Stabilized (BiCGSTAB).

Uses short-term recurrences with `O(n)` workspace (no Arnoldi basis
storage, unlike `gmres`) and performs two SpMV operations and two
preconditioner applications per iteration. Starts from `x₀ = 0` and stops
when `‖b - A x‖₂ ≤ rtol · ‖b‖₂` or `max_iters` is reached. Pairs well
with `Preconditioner.ilu0`, `Preconditioner.schwarz`, or
`Preconditioner.jacobi` when memory is tight; prefer `gmres` if
BiCGSTAB exhibits irregular residual oscillations or breakdown.

**Parameters**

- **`a`** (*CsrMatrix*) — Square `(n, n)` GPU CSR matrix `A` (may be nonsymmetric and
  indefinite).
- **`b`** (*DeviceVec*) — Right-hand side vector `b` of length `n` on the same backend and
  dtype as `a`.
- **`precond`** (*Preconditioner, optional*) — Optional preconditioner `M⁻¹` matching `a`'s backend and dtype.
  If `None`, the identity preconditioner is used.
- **`rtol`** (*float, optional*) — Relative residual tolerance `‖r‖₂ / ‖b‖₂`. Default is `1e-8`.
- **`max_iters`** (*int, optional*) — Maximum number of BiCGSTAB iterations. Default is `500`.

**Returns**

- **`tuple[DeviceVec, SolveReport]`** — `(x, report)` where `x` is the approximate solution vector on the
  GPU and `report` summarizes convergence status, iteration count, and
  residual norms.

**Raises**

- **`TypeError`** — If `a`, `b`, and `precond` do not share the same backend and
  floating-point dtype.
- **`RuntimeError`** — If matrix/vector dimensions are incompatible or the method encounters
  a breakdown.

**References**

- van der Vorst, H. A. (1992). *Bi-CGSTAB: A fast and smoothly converging
  variant of Bi-CG for the solution of nonsymmetric linear systems*. SIAM
  Journal on Scientific and Statistical Computing, 13(2), 631–644.
- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
  SIAM.

### `minres`

```python
libresparse.minres(a, b, precond=None, rtol=1e-8, max_iters=500)
```

Solve a symmetric (possibly indefinite) linear system `A x = b` on GPU
using Preconditioned Minimal Residual (MINRES).

Uses the symmetric Lanczos three-term recurrence with `O(n)` memory to
minimize the preconditioned residual norm monotonically at every step.
Ideal for symmetric indefinite saddle-point, Helmholtz, or KKT systems
where `pcg` cannot be used. When a preconditioner is supplied, it must be
symmetric positive definite (SPD) so that the `M⁻¹`-inner product remains
valid.

**Parameters**

- **`a`** (*CsrMatrix*) — Square `(n, n)` symmetric GPU CSR matrix `A` (may be indefinite).
- **`b`** (*DeviceVec*) — Right-hand side vector `b` of length `n` on the same backend and
  dtype as `a`.
- **`precond`** (*Preconditioner, optional*) — Optional SPD preconditioner `M⁻¹` matching `a`'s backend and dtype.
  If `None`, the identity preconditioner is used.
- **`rtol`** (*float, optional*) — Relative residual tolerance `‖r‖₂ / ‖b‖₂`. Default is `1e-8`.
- **`max_iters`** (*int, optional*) — Maximum number of MINRES iterations. Default is `500`.

**Returns**

- **`tuple[DeviceVec, SolveReport]`** — `(x, report)` where `x` is the approximate solution vector on the
  GPU and `report` summarizes convergence status, iteration count, and
  residual norms.

**Raises**

- **`TypeError`** — If `a`, `b`, and `precond` do not share the same backend and
  floating-point dtype.
- **`RuntimeError`** — If matrix/vector dimensions are incompatible or the solver fails.

**References**

- Paige, C. C., & Saunders, M. A. (1975). *Solution of sparse indefinite
  systems of linear equations*. SIAM Journal on Numerical Analysis, 12(4),
  617–629.
- Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
  SIAM.

### `nystrom_pcg`

```python
libresparse.nystrom_pcg(a, b, mu=0.0, rank=16, oversampling=0, shift=None, power_iters=0, sketch="gaussian", seed=None, tol=1e-8, max_iters=1000)
```

Solve `(A + μ I) x = b` on GPU using Frangella–Tropp–Udell Nyström-PCG.

Builds a randomized Nyström preconditioner for the symmetric positive
semi-definite operator `A` (plus regularization shift `μ >= 0`) and
solves `(A + μ I) x = b` via Preconditioned Conjugate Gradient on the
GPU. Achieves near-constant PCG iteration counts independent of condition
number whenever `rank ≳ d_eff(μ)` (Frangella, Tropp & Udell 2023).

Commonly used for large-scale kernel ridge regression, Gaussian process
inference, regularized graph Laplacian systems, and ill-conditioned Tikhonov
normal equations.

**Parameters**

- **`a`** (*CsrMatrix or DenseMatrix*) — Square `n × n` symmetric positive semi-definite GPU matrix.
- **`b`** (*DeviceVec*) — Right-hand side GPU vector of length `n` matching `a`'s backend and
  dtype.
- **`mu`** (*float, default=0.0*) — Non-negative Tikhonov / ridge regularization shift `μ` added to the
  diagonal of `A` (forming `A + μ I`).
- **`rank`** (*int, default=16*) — Nyström approximation rank `k`.
- **`oversampling`** (*int, default=0*) — Extra sketch columns `p >= 0` beyond `rank`.
- **`shift`** (*float, optional*) — Explicit stabilization shift `ν` for the Nyström Cholesky step; if
  `None`, chosen automatically.
- **`power_iters`** (*int, default=0*) — Number of subspace power iterations for sharpening the Nyström sketch.
- **`sketch`** (*str, default='gaussian'*) — Random sketch distribution: `'gaussian'` (alias `'gauss'`) or
  `'srht'` (alias `'hadamard'`).
- **`seed`** (*int, optional*) — Optional 64-bit RNG seed for reproducible sketching.
- **`tol`** (*float, default=1e-8*) — Relative residual stopping tolerance `rtol` for PCG.
- **`max_iters`** (*int, default=1000*) — Maximum number of PCG iterations.

**Returns**

- **`tuple[DeviceVec, SolveReport]`** — Solution vector `x` on GPU (same backend and dtype as `a`) and
  convergence diagnostics `SolveReport`.

**Raises**

- **`ValueError`** — If `sketch` is invalid.
- **`TypeError`** — If `a` is not a `CsrMatrix` or `DenseMatrix`, or if `a` and `b` have
  mismatched GPU backends or dtypes.
- **`RuntimeError`** — If `a` is non-square, `len(b) != n`, `mu < 0`, or GPU execution fails.

**References**

Frangella, Z., Tropp, J. A., & Udell, M. (2023). "Randomized Nyström
preconditioning." *SIAM Journal on Matrix Analysis and Applications*,
44(2), 718–752.

Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). "Fixed-rank
approximation of a positive-semidefinite matrix from streaming data."
*Advances in Neural Information Processing Systems (NeurIPS)*, 30.
