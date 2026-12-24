---
outline: [2, 3]
---

# Spectral, Tensors, Optimization, Tensor Cores & Multi-GPU (Python)

Eigensolvers, randomized SVD/Nyström/ID/CUR, stochastic trace & diagonal estimation, dense tensor decompositions (Tucker, CP, TT), nonlinear least-squares / JFNK / Anderson / ADMM optimization, mixed-precision Tensor Cores, and multi-GPU / distributed solvers. (**58** public symbols.)

## Sections on This Page

- [Spectral & Randomized Decompositions](#spectral-randomized-decompositions) (8 symbols)
- [Stochastic Trace & Diagonal Estimation](#stochastic-trace-diagonal-estimation) (7 symbols)
- [Tensor Decompositions](#tensor-decompositions) (10 symbols)
- [Nonlinear Solvers & Optimization](#nonlinear-solvers-optimization) (10 symbols)
- [Tensor Cores & Mixed Precision](#tensor-cores-mixed-precision) (11 symbols)
- [Multi-GPU & Distributed Linear Algebra](#multi-gpu-distributed-linear-algebra) (12 symbols)

## Spectral & Randomized Decompositions {#spectral-randomized-decompositions}

### `lobpcg`

```python
libresparse.lobpcg(a, k=4, largest=False, precond=None, tol=1e-6, max_iter=300)
```

Compute `k` extreme eigenpairs `A v = λ v` of a symmetric GPU
`CsrMatrix` via Locally Optimal Block Preconditioned Conjugate Gradient
(LOBPCG).

Simultaneously iterates on a block of `k` trial vectors using
Rayleigh-Ritz projection over the subspace `span{X, W, P}` (current
iterates, preconditioned residuals, and previous search directions).
Supplying a strong SPD preconditioner (such as `Preconditioner.amg` or
`Preconditioner.ic0`) dramatically accelerates convergence for interior
or smallest-algebraic eigenvalues of PDE and graph-Laplacian operators.

**Parameters**

- **`a`** (*CsrMatrix*) — Square `(n, n)` symmetric GPU CSR matrix `A`.
- **`k`** (*int, optional*) — Number of extreme eigenpairs to compute. Default is `4`.
- **`largest`** (*bool, optional*) — If `False` (default), compute the `k` algebraically smallest
  eigenvalues (`EigenTarget.SmallestAlgebraic`). If `True`, compute
  the `k` algebraically largest eigenvalues
  (`EigenTarget.LargestAlgebraic`).
- **`precond`** (*Preconditioner, optional*) — Optional SPD preconditioner `M⁻¹` matching `a`'s backend and dtype.
  If `None`, the identity preconditioner is used.
- **`tol`** (*float, optional*) — Residual convergence tolerance on each eigenpair `‖A vᵢ - λᵢ vᵢ‖₂`.
  Default is `1e-6`.
- **`max_iter`** (*int, optional*) — Maximum number of LOBPCG block iterations. Default is `300`.

**Returns**

- **`tuple[numpy.ndarray, DenseMatrix, int]`** — `(eigenvalues, eigenvectors, num_converged)` where:

  - `eigenvalues` is a 1-D `float64` NumPy array of length `k`.
  - `eigenvectors` is a GPU `DenseMatrix` of shape `(n, k)` in
    `a.dtype` whose columns are the corresponding approximate
    eigenvectors.
  - `num_converged` is the number of eigenpairs that met `tol`.

**Raises**

- **`TypeError`** — If `precond` does not match `a`'s backend and floating-point dtype.
- **`RuntimeError`** — If `a` is non-square, `k` is invalid, or the eigensolver fails.

**References**

- Knyazev, A. V. (2001). *Toward the optimal preconditioned eigensolver:
  Locally optimal block preconditioned conjugate gradient method*. SIAM
  Journal on Scientific Computing, 23(2), 517–541.

### `rsvd`

```python
libresparse.rsvd(a, rank=8, oversampling=6, power_iters=2)
```

Compute a rank-`rank` randomized truncated singular value decomposition
`A ≈ U diag(s) Vᵀ` of a sparse GPU `CsrMatrix`.

Implements the Halko–Martinsson–Tropp randomized range finder with
`oversampling` extra Gaussian sketch columns and `power_iters` subspace
power iterations `(A Aᵀ)^q A Ω` to sharpen singular-value decay before
projecting onto a small dense matrix and extracting the leading `rank`
singular triplets on the GPU.

**Parameters**

- **`a`** (*CsrMatrix*) — Sparse `(m, n)` GPU CSR matrix `A`.
- **`rank`** (*int, optional*) — Target truncation rank `k ≤ min(m, n)`. Default is `8`.
- **`oversampling`** (*int, optional*) — Number of additional sketch columns `p` beyond `rank` (sketch width
  `ℓ = rank + p`). Increasing `oversampling` reduces tail-spectrum
  approximation error. Default is `6`.
- **`power_iters`** (*int, optional*) — Number of subspace power iterations `q`. Use `q = 1` or `2`
  (default `2`) when singular values decay slowly; `q = 0` suffices
  for rapidly decaying spectra.

**Returns**

- **`tuple[DenseMatrix, DeviceVec, DenseMatrix]`** — `(u, s, vt)` on the same GPU backend and dtype as `a` where:

  - `u` is a `DenseMatrix` of shape `(m, rank)` with orthonormal
    left singular vectors.
  - `s` is a `DeviceVec` of length `rank` containing singular
    values in descending order.
  - `vt` is a `DenseMatrix` of shape `(rank, n)` whose rows are
    orthonormal right singular vectors.

**Raises**

- **`RuntimeError`** — If `rank` is zero, exceeds matrix dimensions, or the SVD computation
  fails.

**References**

- Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). *Finding structure
  with randomness: Probabilistic algorithms for constructing approximate
  matrix decompositions*. SIAM Review, 53(2), 217–288.

### `class NystromResult`

Result of a GPU Randomized Nyström low-rank approximation.

Stores the truncated eigendecomposition of the Nyström surrogate
`Â = U @ diag(eigenvalues) @ Uᵀ ≈ A` for an `n × n` symmetric positive
semi-definite (SPSD) linear operator `A`, where `U` is `n × k` with
orthonormal columns and `eigenvalues` are non-negative and sorted in
descending order.

Commonly used for scalable kernel ridge regression, Gaussian process
approximations, spectral clustering, effective-dimension estimation, and
constructing Frangella–Tropp–Udell Nyström preconditioners for
`(A + μ I) x = b` without re-sketching `A`.

**Attributes**

- **`nrows`** (*int*) — Ambient dimension `n` of the approximated square operator.
- **`rank`** (*int*) — Approximation rank `k`.
- **`eigenvalues`** (*DeviceVec*) — GPU-resident vector of length `k` holding the top approximate
  eigenvalues in descending order.
- **`eigenvalues_host`** (*list[float]*) — Host copy of the top `k` approximate eigenvalues in `float64`.
- **`eigenvectors`** (*DenseMatrix*) — GPU-resident `n × k` matrix `U` of orthonormal approximate
  eigenvectors.
- **`tail_eigenvalue`** (*float*) — Smallest retained approximate eigenvalue `λ_k` (or oversampled tail
  estimate) used to set the complementary spectrum in Nyström
  preconditioning.
- **`shift_used`** (*float*) — Numerical stabilization shift `ν` added during the Cholesky step of
  the shifted Nyström factorization.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `nrows` | property | Ambient operator dimension `n`. |
| `rank` | property | Approximation rank `k`. |
| `eigenvalues` | property | GPU-resident `DeviceVec` of the top `k` approximate eigenvalues (descending). |
| `eigenvalues_host` | property | Host list of the top `k` approximate eigenvalues in `float64`. |
| `eigenvectors` | property | GPU-resident `DenseMatrix` (`n x k`) of orthonormal approximate eigenvectors `U`. |
| `tail_eigenvalue` | property | Tail eigenvalue used for Frangella–Tropp–Udell preconditioning. |
| `shift_used` | property | Stabilization shift `nu` used during factorization. |

#### `NystromResult.effective_dimension`

```python
def effective_dimension(self, mu)
```

Estimate the effective dimension (degrees of freedom) `d_eff(μ)`.

Evaluates `d_eff(μ) = ∑_{i=1}^k λ_i / (λ_i + μ)` from the top `k`
approximate eigenvalues of `A`. Useful for diagnosing whether the
sketch rank `k` is large enough to achieve rapid Nyström-PCG
convergence (Frangella, Tropp & Udell 2023 show near-constant iteration
counts once `k ≳ d_eff(μ)`).

**Parameters**

- **`mu`** (*float*) — Non-negative Tikhonov / ridge regularization shift `μ`.

**Returns**

- **`float`** — Estimated effective dimension `d_eff(μ) ∈ [0, k]`.

**References**

Frangella, Z., Tropp, J. A., & Udell, M. (2023). "Randomized Nyström
preconditioning." *SIAM Journal on Matrix Analysis and Applications*,
44(2), 718–752.

#### `NystromResult.apply`

```python
def apply(self, x)
```

Apply the low-rank Nyström surrogate to a GPU vector: `y = Â x`.

Computes `y = U @ (diag(eigenvalues) @ (Uᵀ @ x))` in `O(n k)`
operations on the GPU without forming the dense `n × n` matrix.

**Parameters**

- **`x`** (*DeviceVec*) — Input GPU vector of length `nrows` matching this result's backend
  and dtype.

**Returns**

- **`DeviceVec`** — Output GPU vector of length `nrows`.

**Raises**

- **`TypeError`** — If `x` has a mismatched backend or dtype.
- **`RuntimeError`** — If `len(x) != nrows` or GPU execution fails.

#### `NystromResult.reconstruct_dense`

```python
def reconstruct_dense(self)
```

Materialize the dense `n × n` Nyström approximation on GPU.

Computes `Â = U @ diag(eigenvalues) @ Uᵀ` as a GPU `DenseMatrix`.
Intended for moderate `n` or verification; for large `n`, prefer
`apply` or `to_preconditioner`.

**Returns**

- **`DenseMatrix`** — Symmetric positive semi-definite GPU matrix of shape
  `(nrows, nrows)` with the same backend and dtype.

**Raises**

- **`RuntimeError`** — If GPU allocation or GEMM fails.

#### `NystromResult.to_preconditioner`

```python
def to_preconditioner(self, mu=0.0)
```

Build a GPU Nyström `Preconditioner` for `(A + μ I) x = b` without re-sketching.

Constructs the Frangella–Tropp–Udell randomized Nyström preconditioner
`P⁻¹ = (λ_k + μ) U (Λ + μ I)⁻¹ Uᵀ + (I - U Uᵀ)` directly from this
cached approximation. Especially useful when sweeping over multiple
regularization values `μ` (e.g., cross-validation in kernel ridge
regression or interior-point Newton steps) while reusing a single
randomized sketch of `A`.

**Parameters**

- **`mu`** (*float, default=0.0*) — Non-negative regularization shift `μ` for `(A + μ I)`.

**Returns**

- **`Preconditioner`** — GPU preconditioner compatible with `pcg_solve` and other Krylov
  solvers on the same backend and dtype.

**Raises**

- **`RuntimeError`** — If `mu` is invalid (e.g., negative or leads to a singular
  preconditioner) or GPU construction fails.

**References**

Frangella, Z., Tropp, J. A., & Udell, M. (2023). "Randomized Nyström
preconditioning." *SIAM Journal on Matrix Analysis and Applications*,
44(2), 718–752.

### `nystrom_approx`

```python
libresparse.nystrom_approx(a, rank=16, oversampling=0, shift=None, power_iters=0, sketch="gaussian", seed=None, ctx=None, dim=None, dtype="float64")
```

Compute a shifted/truncated GPU Randomized Nyström approximation `A ≈ U Λ Uᵀ`.

Forms a stabilized Nyström surrogate of an `n × n` symmetric positive
semi-definite (SPSD) linear operator `A` using a single randomized sketch
`Y = A Ω` (Tropp et al. 2017): applies a small stabilization shift `ν`
to `Ωᵀ Y`, computes its Cholesky factor, and extracts the top `rank`
approximate eigenpairs via GPU SVD/eigendecomposition.

Commonly used for scalable kernel methods, Gaussian processes, spectral
analysis, effective-dimension estimation, and building reusable Nyström
preconditioners (`NystromResult.to_preconditioner`).

**Parameters**

- **`a`** (*CsrMatrix or DenseMatrix or callable*) — Square `n × n` SPSD operator. May be a GPU `CsrMatrix`, a GPU
  `DenseMatrix`, or a matrix-free Python callable
  `matvec(x: DeviceVec) -> DeviceVec | ndarray` (in which case `ctx`
  and `dim` must be provided).
- **`rank`** (*int, default=16*) — Target truncation rank `k`.
- **`oversampling`** (*int, default=0*) — Extra sketch columns `p >= 0` (total sketch width `l = rank + p`)
  to improve spectral accuracy and estimate the tail eigenvalue.
- **`shift`** (*float, optional*) — Explicit Cholesky stabilization shift `ν >= 0`. If `None`, chosen
  automatically proportional to `ε_mach · ‖Y‖_F`.
- **`power_iters`** (*int, default=0*) — Number of subspace power iterations applied to sharpen the sketch for
  slowly decaying spectra.
- **`sketch`** (*str, default='gaussian'*) — Random test-matrix distribution: `'gaussian'` (alias `'gauss'`) or
  `'srht'` (alias `'hadamard'`; Subsampled Randomized Hadamard
  Transform).
- **`seed`** (*int, optional*) — Optional 64-bit RNG seed for reproducible sketch generation.
- **`ctx`** (*Context, optional*) — GPU execution context. Required when `a` is a matrix-free callable;
  ignored for `CsrMatrix` and `DenseMatrix`.
- **`dim`** (*int, optional*) — Operator dimension `n`. Required when `a` is a matrix-free callable;
  ignored for `CsrMatrix` and `DenseMatrix`.
- **`dtype`** (*str, default='float64'*) — Scalar dtype (`'float32'`/`'f32'` or `'float64'`/`'f64'`) used
  when `a` is a matrix-free callable.

**Returns**

- **`NystromResult`** — GPU-resident truncated eigendecomposition `U Λ Uᵀ` and metadata.

**Raises**

- **`ValueError`** — If `sketch` or `dtype` is invalid, or if `a` is callable without `ctx`
  or `dim`.
- **`TypeError`** — If `a` is not a `CsrMatrix`, `DenseMatrix`, or callable.
- **`RuntimeError`** — If `dtype='float64'` is requested on a backend without FP64 support, or
  if the operator is non-square / GPU factorization fails.

**References**

Tropp, J. A., Yurtsever, A., Udell, M., & Cevher, V. (2017). "Fixed-rank
approximation of a positive-semidefinite matrix from streaming data."
*Advances in Neural Information Processing Systems (NeurIPS)*, 30.

Frangella, Z., Tropp, J. A., & Udell, M. (2023). "Randomized Nyström
preconditioning." *SIAM Journal on Matrix Analysis and Applications*,
44(2), 718–752.

### `class IdResult`

Result of a GPU Interpolative Decomposition (ID).

Represents an interpretable, structure-preserving low-rank approximation of
an `m × n` matrix `A` using a subset of its actual columns or rows:

- **Column ID** (`side='column'`): `A ≈ C @ Z` where `C = A[:, J]`
  has shape `(m, k)` and `Z` has shape `(k, n)` with `Z[:, J] = I_k`.
- **Row ID** (`side='row'`): `A ≈ X @ R` where `R = A[I, :]` has
  shape `(k, n)` and `X` has shape `(m, k)` with `X[I, :] = I_k`.

Commonly used for interpretable feature/column subset selection, fast
matrix-vector products on compressed operators, hierarchical (H/HSS) matrix
compression, and building two-sided CUR factorizations.

**Attributes**

- **`side`** (*str*) — Decomposition side: `'column'` or `'row'`.
- **`nrows`** (*int*) — Number of rows `m` of the approximated matrix.
- **`ncols`** (*int*) — Number of columns `n` of the approximated matrix.
- **`shape`** (*tuple[int, int]*) — Matrix dimensions `(nrows, ncols)`.
- **`rank`** (*int*) — Selected skeleton rank `k`.
- **`numerical_rank`** (*int*) — Effective numerical rank used in the triangular interpolation solve
  (`<= rank`).
- **`indices`** (*list[int]*) — Selected 0-based skeleton column indices `J` (column ID) or row
  indices `I` (row ID).
- **`skeleton`** (*DenseMatrix*) — GPU-resident skeleton submatrix `C = A[:, J]` or `R = A[I, :]`.
- **`interp`** (*DenseMatrix*) — GPU-resident interpolation matrix `Z` or `X`.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `side` | property | Decomposition side: `'column'` or `'row'`. |
| `nrows` | property | Number of rows `m` of the approximated matrix. |
| `ncols` | property | Number of columns `n` of the approximated matrix. |
| `shape` | property | Shape `(nrows, ncols)` of the approximated matrix. |
| `rank` | property | Selected factorization rank `k`. |
| `numerical_rank` | property | Effective numerical rank used in the triangular solve (`<= rank`). |
| `indices` | property | Selected 0-based skeleton column or row indices. |
| `skeleton` | property | GPU skeleton submatrix (`C = A[:, J]` for column ID, `R = A[I, :]` for row ID). |
| `interp` | property | GPU interpolation matrix (`Z` for column ID, `X` for row ID). |

#### `IdResult.reconstruct`

```python
def reconstruct(self)
```

Materialize the dense low-rank ID approximation on GPU.

Computes `C @ Z` (for `side='column'`) or `X @ R` (for
`side='row'`) using GPU GEMM.

**Returns**

- **`DenseMatrix`** — GPU-resident dense matrix of shape `(nrows, ncols)` with the same
  dtype and backend as the input matrix.

**Raises**

- **`RuntimeError`** — If the GPU GEMM fails or memory allocation fails.

#### `IdResult.apply`

```python
def apply(self, x)
```

Apply the low-rank ID approximation to a GPU vector: `y = Â x`.

Evaluates `C @ (Z @ x)` (column ID) or `X @ (R @ x)` (row ID) in
`O((m + n) k)` operations without materializing the dense `m × n`
matrix.

**Parameters**

- **`x`** (*DeviceVec*) — Input GPU vector of length `ncols` matching this result's backend
  and dtype.

**Returns**

- **`DeviceVec`** — Output GPU vector of length `nrows`.

**Raises**

- **`TypeError`** — If `x` does not match this result's GPU backend or dtype.
- **`RuntimeError`** — If `len(x) != ncols` or GPU execution fails.

#### `IdResult.apply_transpose`

```python
def apply_transpose(self, x)
```

Apply the transposed low-rank ID approximation to a GPU vector: `y = Âᵀ x`.

Evaluates `Zᵀ @ (Cᵀ @ x)` (column ID) or `Rᵀ @ (Xᵀ @ x)` (row ID)
in `O((m + n) k)` operations on the GPU.

**Parameters**

- **`x`** (*DeviceVec*) — Input GPU vector of length `nrows` matching this result's backend
  and dtype.

**Returns**

- **`DeviceVec`** — Output GPU vector of length `ncols`.

**Raises**

- **`TypeError`** — If `x` does not match this result's GPU backend or dtype.
- **`RuntimeError`** — If `len(x) != nrows` or GPU execution fails.

### `class CurResult`

Result of a GPU two-sided CUR matrix decomposition (`A ≈ C @ U @ R`).

Factorizes an `m × n` matrix `A` into three GPU-resident dense factors:

- `C = A[:, J]` (`m × k_c`): actual columns of `A`.
- `U` (`k_c × k_r`): small core linking matrix computed via
  pseudoinverse least squares `U = C⁺ A R⁺` or intersection inversion
  `U = A[I, J]⁺`.
- `R = A[I, :]` (`k_r × n`): actual rows of `A`.

Commonly used for interpretable data analysis (genomics, recommender
systems, document-term matrices), preserving sparsity and non-negativity
of the original rows and columns, and fast low-rank matrix-vector products.

**Attributes**

- **`nrows`** (*int*) — Number of rows `m` of `A`.
- **`ncols`** (*int*) — Number of columns `n` of `A`.
- **`shape`** (*tuple[int, int]*) — Matrix dimensions `(nrows, ncols)`.
- **`col_rank`** (*int*) — Number of selected skeleton columns `k_c`.
- **`row_rank`** (*int*) — Number of selected skeleton rows `k_r`.
- **`col_indices`** (*list[int]*) — Selected 0-based column indices `J` of length `col_rank`.
- **`row_indices`** (*list[int]*) — Selected 0-based row indices `I` of length `row_rank`.
- **`c`** (*DenseMatrix*) — GPU-resident skeleton column matrix `C = A[:, J]` of shape `(m, k_c)`.
- **`u`** (*DenseMatrix*) — GPU-resident core linking matrix `U` of shape `(k_c, k_r)`.
- **`r`** (*DenseMatrix*) — GPU-resident skeleton row matrix `R = A[I, :]` of shape `(k_r, n)`.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `nrows` | property | Number of rows `m` of `A`. |
| `ncols` | property | Number of columns `n` of `A`. |
| `shape` | property | Shape `(nrows, ncols)` of `A`. |
| `col_rank` | property | Number of selected skeleton columns `k_c`. |
| `row_rank` | property | Number of selected skeleton rows `k_r`. |
| `col_indices` | property | Selected 0-based column indices `J`. |
| `row_indices` | property | Selected 0-based row indices `I`. |
| `c` | property | GPU skeleton column matrix `C = A[:, J]` (`m x k_c`). |
| `u` | property | GPU core linking matrix `U` (`k_c x k_r`). |
| `r` | property | GPU skeleton row matrix `R = A[I, :]` (`k_r x n`). |

#### `CurResult.reconstruct`

```python
def reconstruct(self)
```

Materialize the dense CUR approximation `C @ U @ R` on GPU.

Computes `(C @ U) @ R` on the GPU using two GEMM calls.

**Returns**

- **`DenseMatrix`** — GPU-resident dense matrix of shape `(nrows, ncols)` with the same
  dtype and backend as the input matrix.

**Raises**

- **`RuntimeError`** — If GPU memory allocation or GEMM fails.

#### `CurResult.apply`

```python
def apply(self, x)
```

Apply the low-rank CUR operator to a GPU vector: `y = C @ (U @ (R @ x))`.

Evaluates the matrix-vector product in `O((m + k_r) k_c + n k_r)`
operations without materializing the dense `m × n` matrix.

**Parameters**

- **`x`** (*DeviceVec*) — Input GPU vector of length `ncols` matching this result's backend
  and dtype.

**Returns**

- **`DeviceVec`** — Output GPU vector of length `nrows`.

**Raises**

- **`TypeError`** — If `x` does not match this result's GPU backend or dtype.
- **`RuntimeError`** — If `len(x) != ncols` or GPU execution fails.

#### `CurResult.apply_transpose`

```python
def apply_transpose(self, x)
```

Apply the transposed low-rank CUR operator to a GPU vector: `y = Rᵀ (Uᵀ (Cᵀ x))`.

Evaluates the transposed matrix-vector product in
`O((m + k_r) k_c + n k_r)` operations without materializing the dense
`m × n` matrix.

**Parameters**

- **`x`** (*DeviceVec*) — Input GPU vector of length `nrows` matching this result's backend
  and dtype.

**Returns**

- **`DeviceVec`** — Output GPU vector of length `ncols`.

**Raises**

- **`TypeError`** — If `x` does not match this result's GPU backend or dtype.
- **`RuntimeError`** — If `len(x) != nrows` or GPU execution fails.

### `interpolative_decomp`

```python
libresparse.interpolative_decomp(a, rank, side="column", method="randomized", oversampling=10, power_iters=2, tol=None, seed=None)
```

Compute a GPU Column or Row Interpolative Decomposition (ID) of a dense matrix.

Approximates a dense `m × n` matrix `A` by a rank-`k` factorization
built directly from actual columns or rows of `A`:

- Column ID (`side='column'`): `A ≈ A[:, J] P` where `J` indexes
  `k` skeleton columns and `P` is a `k × n` interpolation matrix with
  entries bounded in magnitude.
- Row ID (`side='row'`): `A ≈ Q A[I, :]` where `I` indexes `k`
  skeleton rows and `Q` is an `m × k` interpolation matrix.

Because the basis vectors are genuine columns or rows of `A`, ID
preserves structural properties such as sparsity and non-negativity, making
it ideal for data compression, kernel matrix approximation, and building
hierarchical / H-matrix representations.

**Parameters**

- **`a`** (*DenseMatrix*) — Input `m × n` dense GPU matrix (`float32` or `float64`).
- **`rank`** (*int*) — Target decomposition rank `k` (`1 <= k <= min(m, n)`).
- **`side`** (*str, default='column'*) — Decomposition orientation: `'column'` (alias `'col'`) for Column ID
  or `'row'` for Row ID.
- **`method`** (*str, default='randomized'*) — Pivoting algorithm: `'randomized'` (alias `'rand'`) for randomized
  range-finder + pivoted QR (Voronin & Martinsson 2017) or `'direct'`
  (aliases `'qr'`, `'geqp3'`) for direct column-pivoted QR on `A`.
- **`oversampling`** (*int, default=10*) — Gaussian sketch oversampling parameter `p` used when
  `method='randomized'`.
- **`power_iters`** (*int, default=2*) — Number of subspace power iterations `q` applied during randomized
  range finding to improve accuracy for slowly decaying singular values.
- **`tol`** (*float, optional*) — Optional relative truncation tolerance allowing early rank termination
  below `rank`.
- **`seed`** (*int, optional*) — Optional PRNG seed for deterministic randomized sketching.

**Returns**

- **`IdResult`** — GPU-resident Interpolative Decomposition containing skeleton indices,
  skeleton matrix, and interpolation matrix.

**Raises**

- **`ValueError`** — If `side` or `method` is unrecognized.
- **`RuntimeError`** — If `rank` is invalid or GPU decomposition fails.

**References**

Cheng, H., Gimbutas, Z., Martinsson, P.-G., & Rokhlin, V. (2005). "On the
compression of low rank matrices." *SIAM Journal on Scientific Computing*,
26(4), 1389–1404.

Voronin, S., & Martinsson, P.-G. (2017). "Efficient algorithms for CUR and
interpolative matrix decompositions." *Advances in Computational
Mathematics*, 43(3), 495–516.

### `cur_decomp`

```python
libresparse.cur_decomp(a, col_rank, row_rank=None, method="randomized", core_method="least_squares", oversampling=10, power_iters=2, tol=None, rcond=None, seed=None)
```

Compute a GPU two-sided CUR matrix decomposition `A ≈ C U R` of a dense matrix.

Approximates a dense `m × n` matrix `A` using actual columns and rows
selected from `A`:

- `C = A[:, J]` is an `m × k_c` matrix of selected skeleton columns,
- `R = A[I, :]` is a `k_r × n` matrix of selected skeleton rows, and
- `U` is a small `k_c × k_r` core coupling matrix.

CUR decompositions are directly interpretable in terms of original data
columns and rows and preserve structural properties such as sparsity and
non-negativity, making them well suited for scientific data analysis,
feature selection, and kernel / integral-operator compression.

**Parameters**

- **`a`** (*DenseMatrix*) — Input `m × n` dense GPU matrix (`float32` or `float64`).
- **`col_rank`** (*int*) — Target number of skeleton columns `k_c` (`1 <= k_c <= min(m, n)`).
- **`row_rank`** (*int, optional*) — Target number of skeleton rows `k_r` (defaults to `col_rank` when
  `None`).
- **`method`** (*str, default='randomized'*) — Skeleton-selection algorithm: `'randomized'` (alias `'rand'`) for
  randomized range-finder + pivoted QR (Voronin & Martinsson 2017) or
  `'direct'` (aliases `'qr'`, `'geqp3'`) for direct column-pivoted
  QR.
- **`core_method`** (*str, default='least_squares'*) — Strategy for computing the core matrix `U`:
  - `'least_squares'` (aliases `'ls'`, `'pinv'`): optimal
    Frobenius-norm fit `U = C⁺ A R⁺`.
  - `'intersection'` (alias `'cross'`): cross-approximation core
    `U = A[I, J]⁺` using only the intersection submatrix.
- **`oversampling`** (*int, default=10*) — Gaussian sketch oversampling parameter `p` when
  `method='randomized'`.
- **`power_iters`** (*int, default=2*) — Number of subspace power iterations `q` during randomized sketching.
- **`tol`** (*float, optional*) — Optional relative truncation tolerance for adaptive rank reduction.
- **`rcond`** (*float, optional*) — Optional relative singular-value cutoff for the truncated
  pseudoinverse used when computing `U`.
- **`seed`** (*int, optional*) — Optional PRNG seed for deterministic randomized sketching.

**Returns**

- **`CurResult`** — GPU-resident CUR factorization containing `c`, `u`, `r`, and skeleton
  index arrays `col_indices` and `row_indices`.

**Raises**

- **`ValueError`** — If `method` or `core_method` is unrecognized.
- **`RuntimeError`** — If ranks are invalid or GPU decomposition fails.

**References**

Mahoney, M. W., & Drineas, P. (2009). "CUR matrix decompositions for
improved data analysis." *Proceedings of the National Academy of Sciences*,
106(3), 697–702.

Voronin, S., & Martinsson, P.-G. (2017). "Efficient algorithms for CUR and
interpolative matrix decompositions." *Advances in Computational
Mathematics*, 43(3), 495–516.

## Stochastic Trace & Diagonal Estimation {#stochastic-trace-diagonal-estimation}

### `class TraceResult`

Result of a GPU stochastic trace estimate (`Hutch++`, `Hutch++ SLQ/expmv`, or `XTrace`).

Returned by `hutchpp_trace`, `hutchpp_trace_fun`, `hutchpp_trace_expmv`,
and `xtrace`. Commonly used for matrix-free log-determinant computation
(`log det(A) = tr(log(A))`), Gaussian process marginal likelihoods,
partition functions (`tr(exp(-β H))`), Estrada indices, von Neumann
entropy, and Hessian/Fisher trace diagnostics in scientific computing and
machine learning.

**Attributes**

- **`trace`** (*float*) — Total estimated trace `tr(A)` or `tr(f(A))` equal to
  `low_rank_trace + residual_trace`.
- **`std_error`** (*float*) — Estimated standard error of the stochastic trace estimate.
- **`low_rank_trace`** (*float*) — Exact trace contribution from the deflated low-rank subspace.
- **`residual_trace`** (*float*) — Stochastic Hutchinson / leave-one-out trace estimate of the deflated
  residual operator.
- **`matvecs`** (*int*) — Total number of matrix-vector products with `A` (or `f(A)`)
  consumed during estimation.
- **`sketch_rank`** (*int*) — Rank of the orthonormal sketch subspace used for variance reduction.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `trace` | `float` | Total estimated trace `tr(A)` or `tr(f(A))`. |
| `std_error` | `float` | Estimated standard error of `trace`. |
| `low_rank_trace` | `float` | Exact trace contribution from the deflated low-rank subspace. |
| `residual_trace` | `float` | Stochastic residual trace estimate on the orthogonal complement. |
| `matvecs` | `int` | Total number of matrix-vector products consumed. |
| `sketch_rank` | `int` | Rank of the orthonormal deflation subspace. |

### `class XTraceDiagResult`

Result of GPU joint `XTrace` + `XDiag` trace and diagonal estimation.

Returned by `xtrace_diag`. Simultaneously provides an unbiased,
exchangeability-based variance-reduced estimate of both `tr(A)` and the
full diagonal `diag(A)` from a single set of randomized matrix-vector
products. Commonly used for inverse-diagonal / marginal-variance
estimation, diagonal preconditioning of matrix-free operators, and graph
centrality / subgraph-counting metrics.

**Attributes**

- **`trace`** (*float*) — Estimated matrix trace `tr(A)`.
- **`trace_std_error`** (*float*) — Estimated standard error of `trace`.
- **`matvecs`** (*int*) — Total number of matrix-vector products consumed.
- **`sketch_rank`** (*int*) — Rank of the leave-one-out orthonormal sketch basis.
- **`diag`** (*DeviceVec*) — GPU-resident vector of length `n` containing the estimated diagonal
  entries of `A`.
- **`diag_std_error`** (*DeviceVec*) — GPU-resident vector of length `n` containing entrywise standard
  errors for `diag`.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `trace` | `float` | Estimated matrix trace `tr(A)`. |
| `trace_std_error` | `float` | Estimated standard error of `trace`. |
| `matvecs` | `int` | Total number of matrix-vector products consumed. |
| `sketch_rank` | `int` | Rank of the orthonormal sketch basis. |
| `diag` | property | Estimated diagonal vector `diag(A)` on the GPU. |
| `diag_std_error` | property | Entrywise standard error vector for `diag` on the GPU. |

### `hutchpp_trace`

```python
libresparse.hutchpp_trace(a, *, sketch_dim=None, num_probes=None, total_matvecs=None, power_iters=0, distribution="rademacher", seed=None, ctx=None, n=None, dtype="float64")
```

Estimate `tr(A)` on GPU using the variance-reduced `Hutch++` algorithm.

Combines a randomized range finder (computing an orthonormal basis `Q`
capturing the dominant eigenspace of `A`) with an exact projected trace
`tr(Qᵀ A Q)` and a classical Hutchinson estimate on the deflated residual
`(I - Q Qᵀ) A (I - Q Qᵀ)`. Achieves `O(1/m)` convergence in the number
of matrix-vector products `m`, improving quadratically over standard
Hutchinson's `O(1/√m)` rate for matrices with decaying spectra.

**Parameters**

- **`a`** (*CsrMatrix or DenseMatrix or callable*) — Square `n × n` linear operator. May be a GPU `CsrMatrix`, a GPU
  `DenseMatrix`, or a matrix-free Python callable `matvec(x: DeviceVec) -> DeviceVec | ndarray`
  (in which case `ctx` and `n` must be provided).
- **`sketch_dim`** (*int, optional*) — Number of sketching vectors used to construct the deflation subspace
  `Q`. Defaults to `16` when `total_matvecs` is `None`, or
  automatically budgeted from `total_matvecs`.
- **`num_probes`** (*int, optional*) — Number of Hutchinson probe vectors used for the deflated residual.
  Defaults to `16` when `total_matvecs` is `None`, or automatically
  budgeted from `total_matvecs`.
- **`total_matvecs`** (*int, optional*) — Optional total matvec budget `m` automatically partitioned between
  sketching and residual probing (roughly `m/3` each for `A S`,
  `A Q`, and residual probes). Explicit `sketch_dim` or `num_probes`
  override the corresponding split.
- **`power_iters`** (*int, default=0*) — Number of subspace power iterations applied to sharpen the deflation
  basis `Q` for matrices with slowly decaying singular values.
- **`distribution`** (*str, default='rademacher'*) — Random probe distribution: `'rademacher'` (alias `'rad'`; entries
  ±1), `'gaussian'` (aliases `'gauss'`, `'normal'`), or
  `'sphere'` (alias `'spherical'`; uniform on √n · S^(n-1)).
- **`seed`** (*int, optional*) — Optional 64-bit RNG seed for reproducible probe generation.
- **`ctx`** (*Context, optional*) — GPU execution context. Required when `a` is a matrix-free callable;
  ignored for `CsrMatrix` / `DenseMatrix`.
- **`n`** (*int, optional*) — Operator dimension `n`. Required when `a` is a matrix-free callable;
  ignored for `CsrMatrix` / `DenseMatrix`.
- **`dtype`** (*str, default='float64'*) — Scalar dtype (`'float32'`/`'f32'` or `'float64'`/`'f64'`) used
  when `a` is a matrix-free callable.

**Returns**

- **`TraceResult`** — Trace estimate, standard error, low-rank/residual breakdown, matvec
  count, and effective sketch rank.

**Raises**

- **`ValueError`** — If `distribution` or `dtype` is invalid, or if `a` is callable and
  `ctx` or `n` is omitted.
- **`TypeError`** — If `a` is not a `CsrMatrix`, `DenseMatrix`, or callable.
- **`RuntimeError`** — If `dtype='float64'` is requested on a backend without FP64 support,
  or if the GPU computation or callback fails.

**References**

Hutchinson, M. F. (1990). "A stochastic estimator of the trace of the
influence matrix for Laplacian smoothing splines." *Communications in
Statistics - Simulation and Computation*, 19(2), 433–450.

Meyer, R. A., Musco, C., Musco, C., & Woodruff, D. P. (2021). "Hutch++:
Optimal stochastic trace estimation." *Symposium on Simplicity in
Algorithms (SOSA)*, 142–155.

### `hutchpp_trace_fun`

```python
libresparse.hutchpp_trace_fun(a, func, *, param=0.0, sketch_dim=16, num_probes=16, lanczos_steps=25, power_iters=0, distribution="rademacher", sketch_function=None, seed=None)
```

Estimate `tr(f(A))` for a symmetric matrix on GPU via `Hutch++` + SLQ.

Combines `Hutch++` low-rank subspace deflation with batched GPU Stochastic
Lanczos Quadrature (SLQ, Ubaru–Chen–Saad 2017) to estimate the trace of an
implicit matrix function `f(A)` without forming `f(A)` explicitly.
Commonly used for log-determinants (`log det(A) = tr(log(A))`),
matrix square-root/power traces (Schatten norms), von Neumann entropy
(`-tr(A log A)`), matrix inverse traces, and partition functions
(`tr(exp(t A))`).

**Parameters**

- **`a`** (*CsrMatrix or DenseMatrix*) — Square symmetric `n × n` GPU matrix (must be SPD for `'log'`,
  `'sqrt'`, `'entropy'`, or fractional `'pow'`).
- **`func`** (*str or callable*) — Scalar function `f` applied to the spectrum of `A`. May be a
  built-in name:

  - `'log'` (alias `'logdet'`): `f(x) = ln(x)`
  - `'exp'`: `f(x) = exp(param * x)`
  - `'inv'` (alias `'inverse'`): `f(x) = 1 / x`
  - `'sqrt'`: `f(x) = √x`
  - `'pow'` (alias `'power'`): `f(x) = x^param`
  - `'entropy'` (alias `'von_neumann'`): `f(x) = -x ln(x)`

  Or any Python scalar callable `f(x: float) -> float`.
- **`param`** (*float, default=0.0*) — Scalar parameter used by `'exp'` (exponent scale `t`) and
  `'pow'` (exponent `p`). Ignored by other functions.
- **`sketch_dim`** (*int, default=16*) — Number of sketch vectors for the `Hutch++` deflation subspace `Q`.
- **`num_probes`** (*int, default=16*) — Number of deflated SLQ random probe vectors.
- **`lanczos_steps`** (*int, default=25*) — Number of Lanczos tridiagonalization steps per quadrature probe
  (determines Gauss quadrature order).
- **`power_iters`** (*int, default=0*) — Number of subspace power iterations applied to the deflation basis.
- **`distribution`** (*str, default='rademacher'*) — Random probe distribution: `'rademacher'` (alias `'rad'`),
  `'gaussian'` (aliases `'gauss'`, `'normal'`), or `'sphere'`
  (alias `'spherical'`).
- **`sketch_function`** (*bool, optional*) — If `True`, build the deflation sketch using `f(A) S` (via Lanczos)
  instead of `A S`; if `False`, sketch `A` directly; if `None`,
  choose automatically based on `func` (e.g., sketches `f(A)` when
  small eigenvalues dominate such as `'inv'` or `'log'`).
- **`seed`** (*int, optional*) — Optional 64-bit RNG seed for reproducible probe generation.

**Returns**

- **`TraceResult`** — Estimated `tr(f(A))`, standard error, low-rank/residual breakdown,
  total matvecs, and sketch rank.

**Raises**

- **`ValueError`** — If `func` is an unknown string or `distribution` is invalid.
- **`TypeError`** — If `a` is not a `CsrMatrix` or `DenseMatrix`, or `func` is neither a
  string nor a callable.
- **`RuntimeError`** — If `a` is non-square, `f(x)` evaluates to NaN/infinity on the
  spectrum, or GPU execution fails.

**References**

Ubaru, S., Chen, J., & Saad, Y. (2017). "Fast estimation of tr(f(A)) via
stochastic Lanczos quadrature." *SIAM Journal on Matrix Analysis and
Applications*, 38(4), 1075–1099.

Meyer, R. A., Musco, C., Musco, C., & Woodruff, D. P. (2021). "Hutch++:
Optimal stochastic trace estimation." *Symposium on Simplicity in
Algorithms (SOSA)*, 142–155.

### `hutchpp_trace_expmv`

```python
libresparse.hutchpp_trace_expmv(a, t, *, symmetric=True, krylov_dim=30, tol=1e-7, sketch_dim=None, num_probes=None, total_matvecs=None, power_iters=0, distribution="rademacher", seed=None)
```

Estimate `tr(exp(t A))` on GPU via `Hutch++` + Krylov `expmv`.

Evaluates the trace of the matrix exponential `tr(exp(t A))` (such as
quantum/statistical partition functions `Z(β) = tr(exp(-β H))`, heat
kernels, and graph Estrada indices `EE(G) = tr(exp(A))`) by applying
`Hutch++` deflation around GPU Expokit `expmv` (non-symmetric Arnoldi) or
`expmv_symmetric` (symmetric Lanczos) action evaluations.

**Parameters**

- **`a`** (*CsrMatrix or DenseMatrix*) — Square `n × n` GPU matrix (symmetric or general non-symmetric).
- **`t`** (*float*) — Scalar time / inverse-temperature multiplier in `exp(t A)`.
- **`symmetric`** (*bool, default=True*) — If `True`, use symmetric Lanczos `expmv_symmetric`; if `False`, use
  general Arnoldi `expmv` for non-symmetric matrices.
- **`krylov_dim`** (*int, default=30*) — Maximum Krylov subspace dimension per adaptive `expmv` substep.
- **`tol`** (*float, default=1e-7*) — Stopping tolerance for each Krylov `expmv` evaluation.
- **`sketch_dim`** (*int, optional*) — Number of `Hutch++` sketch vectors (defaults to `16` when
  `total_matvecs` is `None`).
- **`num_probes`** (*int, optional*) — Number of deflated Hutchinson probe vectors (defaults to `16` when
  `total_matvecs` is `None`).
- **`total_matvecs`** (*int, optional*) — Optional total budget of `expmv` evaluations automatically split across
  sketching and residual probing.
- **`power_iters`** (*int, default=0*) — Number of subspace power iterations applied to sharpen the deflation
  basis `Q`.
- **`distribution`** (*str, default='rademacher'*) — Random probe distribution: `'rademacher'` (alias `'rad'`),
  `'gaussian'` (aliases `'gauss'`, `'normal'`), or `'sphere'`
  (alias `'spherical'`).
- **`seed`** (*int, optional*) — Optional 64-bit RNG seed for reproducible probe generation.

**Returns**

- **`TraceResult`** — Estimated `tr(exp(t A))`, standard error, low-rank/residual
  breakdown, evaluation count, and sketch rank.

**Raises**

- **`ValueError`** — If `distribution` is invalid.
- **`TypeError`** — If `a` is not a `CsrMatrix` or `DenseMatrix`.
- **`RuntimeError`** — If `a` is non-square or GPU `expmv` execution fails.

**References**

Meyer, R. A., Musco, C., Musco, C., & Woodruff, D. P. (2021). "Hutch++:
Optimal stochastic trace estimation." *Symposium on Simplicity in
Algorithms (SOSA)*, 142–155.

### `xtrace`

```python
libresparse.xtrace(a, *, num_samples=None, total_matvecs=None, distribution="sphere", seed=None, ctx=None, n=None, dtype="float64")
```

Estimate `tr(A)` on GPU via the exchangeability-based `XTrace` algorithm.

Implements the `XTrace` estimator of Epperly, Tropp & Webber (2024), which
achieves near-optimal variance reduction by reusing every test vector via
leave-one-out low-rank deflation (exploiting exchangeability of the test
matrix columns) rather than splitting the matvec budget between separate
sketching and probing phases as in `Hutch++`. Typically reduces estimation
error by an order of magnitude relative to `Hutch++` at the same matvec
budget and produces an accurate empirical standard error estimate.

**Parameters**

- **`a`** (*CsrMatrix or DenseMatrix or callable*) — Square `n × n` linear operator. May be a GPU `CsrMatrix`, a GPU
  `DenseMatrix`, or a matrix-free Python callable
  `matvec(x: DeviceVec) -> DeviceVec | ndarray` (requires `ctx` and `n`).
- **`num_samples`** (*int, optional*) — Number of test vectors `m` (consuming `2 m` matvecs total: `m`
  for `Y = A Ω` and `m` for `A Q`). Defaults to `24` when
  `total_matvecs` is `None`.
- **`total_matvecs`** (*int, optional*) — Total matvec budget (automatically sets `num_samples ≈ total_matvecs // 2`).
  Overrides `num_samples` if specified.
- **`distribution`** (*str, default='sphere'*) — Test vector distribution: `'sphere'` (alias `'spherical'`; uniform
  on √n · S^(n-1), recommended by Epperly–Tropp–Webber),
  `'rademacher'` (alias `'rad'`), or `'gaussian'` (aliases
  `'gauss'`, `'normal'`).
- **`seed`** (*int, optional*) — Optional 64-bit RNG seed for reproducible probe generation.
- **`ctx`** (*Context, optional*) — GPU execution context. Required when `a` is a matrix-free callable.
- **`n`** (*int, optional*) — Operator dimension `n`. Required when `a` is a matrix-free callable.
- **`dtype`** (*str, default='float64'*) — Scalar dtype (`'float32'`/`'f32'` or `'float64'`/`'f64'`) used
  when `a` is a matrix-free callable.

**Returns**

- **`TraceResult`** — Unbiased trace estimate, empirical standard error, low-rank/residual
  components, matvec count, and sketch rank.

**Raises**

- **`ValueError`** — If `distribution` or `dtype` is invalid, or if `a` is callable without
  `ctx` or `n`.
- **`TypeError`** — If `a` is not a `CsrMatrix`, `DenseMatrix`, or callable.
- **`RuntimeError`** — If `dtype='float64'` is requested on a backend without FP64 support, or
  if GPU execution or callback fails.

**References**

Epperly, E. N., Tropp, J. A., & Webber, R. J. (2024). "XTrace: Making the
most of every sample in stochastic trace estimation." *SIAM Journal on
Matrix Analysis and Applications*, 45(1), 1–23.

### `xtrace_diag`

```python
libresparse.xtrace_diag(a, *, num_samples=None, total_matvecs=None, distribution="rademacher", symmetric=True, seed=None, ctx=None, n=None, dtype="float64")
```

Jointly estimate `tr(A)` and `diag(A)` on GPU via `XTrace` + `XDiag`.

Implements the exchangeability-based `XDiag` and `XTrace` estimators of
Epperly, Tropp & Webber (2024) on the GPU, reusing a single shared set of
randomized matvecs to produce both a variance-reduced trace estimate and
the full diagonal vector `diag(A)` with entrywise standard errors.

For non-symmetric matrices, set `symmetric=False` so the estimator
automatically forms `Aᵀ Q` (for `CsrMatrix` or `DenseMatrix`).

**Parameters**

- **`a`** (*CsrMatrix or DenseMatrix or callable*) — Square `n × n` linear operator. May be a GPU `CsrMatrix`, a GPU
  `DenseMatrix`, or a symmetric matrix-free Python callable
  `matvec(x: DeviceVec) -> DeviceVec | ndarray` (requires `ctx` and `n`).
- **`num_samples`** (*int, optional*) — Number of test vectors `m` (defaults to `24` when `total_matvecs`
  is `None`).
- **`total_matvecs`** (*int, optional*) — Total matvec budget (overrides `num_samples` when provided).
- **`distribution`** (*str, default='rademacher'*) — Test vector distribution: `'rademacher'` (alias `'rad'`; optimal
  zero-diagonal-variance choice for `XDiag`), `'gaussian'` (aliases
  `'gauss'`, `'normal'`), or `'sphere'` (alias `'spherical'`).
- **`symmetric`** (*bool, default=True*) — If `True`, assumes `A = Aᵀ`. If `False`, computes `Aᵀ Q` for
  general non-symmetric `CsrMatrix` or `DenseMatrix` inputs.
- **`seed`** (*int, optional*) — Optional 64-bit RNG seed for reproducible probe generation.
- **`ctx`** (*Context, optional*) — GPU execution context. Required when `a` is a matrix-free callable.
- **`n`** (*int, optional*) — Operator dimension `n`. Required when `a` is a matrix-free callable.
- **`dtype`** (*str, default='float64'*) — Scalar dtype (`'float32'`/`'f32'` or `'float64'`/`'f64'`) used
  when `a` is a matrix-free callable.

**Returns**

- **`XTraceDiagResult`** — Joint trace estimate (`trace`, `trace_std_error`) and GPU-resident
  diagonal vectors (`diag`, `diag_std_error`), plus `matvecs` and
  `sketch_rank`.

**Raises**

- **`ValueError`** — If `distribution` or `dtype` is invalid, if `a` is callable with
  `symmetric=False`, or if `a` is callable without `ctx` or `n`.
- **`TypeError`** — If `a` is not a `CsrMatrix`, `DenseMatrix`, or callable.
- **`RuntimeError`** — If `dtype='float64'` is requested on a backend without FP64 support, or
  if GPU execution or callback fails.

**References**

Epperly, E. N., Tropp, J. A., & Webber, R. J. (2024). "XTrace: Making the
most of every sample in stochastic trace estimation." *SIAM Journal on
Matrix Analysis and Applications*, 45(1), 1–23.

## Tensor Decompositions {#tensor-decompositions}

### `class DenseTensor`

GPU-resident N-way dense tensor for multilinear algebra and tensor decompositions.

Stores an arbitrary-order real tensor `T ∈ ℝ^(I₁ × I₂ × … × I_d)` on the GPU
in column-major (Fortran) mode ordering for zero-copy BLAS-3 contractions and
matricizations, while automatically converting to and from standard NumPy
C-order (row-major) arrays in `from_numpy` and `to_numpy`.

Commonly used as the input and core representation for Tucker decompositions
(`hosvd`, `tucker_hooi`), Canonical Polyadic decompositions (`cp_als`),
Tensor-Train compression (`tt_svd`), mode-n products (`ttm`), and MTTKRP
kernels (`mttkrp`).

**Attributes**

- **`shape`** (*tuple[int, ...]*) — Tuple of mode dimensions `(I₁, I₂, ..., I_d)`.
- **`ndim`** (*int*) — Tensor order (number of modes `d`).
- **`numel`** (*int*) — Total number of scalar entries `∏ I_k`.
- **`dtype`** (*str*) — Element data type, either `'float32'` or `'float64'`.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `shape` | property | Tuple of mode dimensions `(I₁, I₂, ..., I_d)`. |
| `ndim` | property | Tensor order (number of modes `d`). |
| `numel` | property | Total number of scalar elements `∏ I_k`. |
| `dtype` | property | Scalar element data type. |

#### `DenseTensor.zeros`

```python
@staticmethod
def zeros(ctx, shape, dtype="float64")
```

Allocate a zero-initialized GPU tensor of the given shape.

**Parameters**

- **`ctx`** (*Context*) — GPU execution context on which to allocate the tensor.
- **`shape`** (*Sequence[int]*) — Mode dimensions `(I₁, I₂, ..., I_d)` of the tensor.
- **`dtype`** (*str, default='float64'*) — Element data type: `'float64'` (alias `'f64'`) or
  `'float32'` (alias `'f32'`).

**Returns**

- **`DenseTensor`** — Zero-initialized GPU tensor with the requested `shape` and `dtype`.

**Raises**

- **`ValueError`** — If `dtype` is unrecognized or `'float64'` is requested on a WGPU
  backend without `wgpu-spirv` FP64 support.
- **`RuntimeError`** — If `shape` is invalid (e.g., empty or zero-sized mode) or GPU
  allocation fails.

#### `DenseTensor.from_numpy`

```python
@staticmethod
def from_numpy(ctx, array)
```

Upload an N-dimensional NumPy array (C-order) to the GPU as a `DenseTensor`.

Automatically converts standard NumPy row-major (C-order) layout to the
internal column-major GPU tensor layout while preserving the logical
shape `(I₁, I₂, ..., I_d)`.

**Parameters**

- **`ctx`** (*Context*) — GPU execution context on which to allocate the tensor.
- **`array`** (*numpy.ndarray*) — Input N-D NumPy array with dtype `float64` or `float32`.

**Returns**

- **`DenseTensor`** — GPU-resident tensor containing the uploaded values.

**Raises**

- **`TypeError`** — If `array` is not a `float64` or `float32` NumPy `ndarray`.
- **`ValueError`** — If `array` has dtype `float64` on a WGPU backend without
  `wgpu-spirv` FP64 support.
- **`RuntimeError`** — If `array` has an invalid shape or host-to-device upload fails.

#### `DenseTensor.to_numpy`

```python
def to_numpy(self)
```

Download this GPU tensor to a standard C-order NumPy `ndarray`.

Converts from the internal GPU column-major layout back to standard
NumPy row-major (C-order) memory layout with shape `self.shape`.

**Returns**

- **`numpy.ndarray`** — Contiguous NumPy array with shape `self.shape` and dtype
  `float32` or `float64`.

**Raises**

- **`RuntimeError`** — If device-to-host transfer fails.

#### `DenseTensor.unfold`

```python
def unfold(self, mode)
```

Compute the mode-`mode` matricization (unfolding) `X_(mode)` on GPU.

Arranges the mode-`mode` fibers of this tensor as columns of a GPU
`DenseMatrix` of shape `(I_mode, ∏_{k != mode} I_k)` following the
standard Kolda & Bader (2009) column ordering.

**Parameters**

- **`mode`** (*int*) — 0-based mode index `0 <= mode < ndim` to unfold along.

**Returns**

- **`DenseMatrix`** — GPU-resident matricized tensor of shape `(I_mode, numel // I_mode)`.

**Raises**

- **`RuntimeError`** — If `mode >= ndim` or GPU execution fails.

**References**

Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
applications." *SIAM Review*, 51(3), 455–500.

#### `DenseTensor.fold`

```python
@staticmethod
def fold(mat, mode, shape)
```

Fold a mode-`mode` matricization back into an N-way `DenseTensor` on GPU.

Exact inverse of `unfold(mode)`: reshapes and permutes a GPU
`DenseMatrix` of shape `(shape[mode], ∏_{k != mode} shape[k])` back
into a `DenseTensor` of shape `shape`.

**Parameters**

- **`mat`** (*DenseMatrix*) — Mode-`mode` unfolded matrix on GPU.
- **`mode`** (*int*) — 0-based mode index `0 <= mode < len(shape)`.
- **`shape`** (*Sequence[int]*) — Target tensor shape `(I₁, I₂, ..., I_d)`.

**Returns**

- **`DenseTensor`** — Folded GPU tensor with shape `shape` and the same dtype/backend as
  `mat`.

**Raises**

- **`RuntimeError`** — If `mode` is out of bounds or `mat.shape` does not match the
  unfolding dimensions of `shape`.

#### `DenseTensor.ttm`

```python
def ttm(self, mode, mat, trans=False)
```

Compute the mode-`mode` tensor-matrix product (TTM) on GPU.

Contracts mode `mode` of this tensor with matrix `M = op(mat)`:
`Y = X ×_{mode} M`, where `op(mat) = mat` if `trans=False` or
`matᵀ` if `trans=True`. If `op(mat)` has shape `(J, I_mode)`,
the output tensor has the same shape as `self` except dimension `mode`
becomes `J`.

**Parameters**

- **`mode`** (*int*) — 0-based mode index `0 <= mode < ndim` along which to contract.
- **`mat`** (*DenseMatrix*) — Contraction matrix on the same GPU backend and dtype as `self`.
  Must have `mat.ncols == self.shape[mode]` when `trans=False`,
  or `mat.nrows == self.shape[mode]` when `trans=True`.
- **`trans`** (*bool, default=False*) — If `True`, contract with `matᵀ` instead of `mat`.

**Returns**

- **`DenseTensor`** — Contracted GPU tensor with updated mode-`mode` dimension.

**Raises**

- **`ValueError`** — If `self` and `mat` have mismatched GPU backends or dtypes.
- **`RuntimeError`** — If `mode >= ndim`, dimensions do not conform, or GPU execution fails.

**References**

Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
applications." *SIAM Review*, 51(3), 455–500.

#### `DenseTensor.frobenius_norm`

```python
def frobenius_norm(self)
```

Compute the Frobenius norm `‖T‖_F = √(∑ T[i₁,…,i_d]²)` on GPU.

**Returns**

- **`float`** — Non-negative Frobenius norm as a Python `float`.

**Raises**

- **`RuntimeError`** — If the GPU reduction fails.

#### `DenseTensor.relative_error`

```python
def relative_error(self, other)
```

Compute the relative Frobenius error `‖self - other‖_F / ‖self‖_F` on GPU.

Convenient for evaluating the reconstruction accuracy of `TuckerResult`,
`CpResult`, and `TtResult` approximations against the original tensor.

**Parameters**

- **`other`** (*DenseTensor*) — Comparison tensor with the same shape, dtype, and GPU backend as
  `self`.

**Returns**

- **`float`** — Relative Frobenius error `‖self - other‖_F / ‖self‖_F`.

**Raises**

- **`ValueError`** — If `self` and `other` have mismatched GPU backends or dtypes.
- **`RuntimeError`** — If tensor shapes differ or GPU execution fails.

### `class TuckerResult`

GPU-resident Tucker tensor decomposition: `T ≈ G ×₁ U₁ ×₂ U₂ … ×_d U_d`.

Returned by `hosvd` and `tucker_hooi`. Represents a `d`-way tensor `T`
of shape `(I₁, …, I_d)` as a smaller `d`-way core tensor `G` of shape
`(R₁, …, R_d)` multiplied along each mode `n` by an orthonormal factor
matrix `U_n ∈ ℝ^(I_n × R_n)`. Widely used for multilinear dimensionality
reduction, scientific data compression, and denoising.

**Attributes**

- **`shape`** (*tuple of int*) — Shape `(I₁, …, I_d)` of the original tensor.
- **`ranks`** (*tuple of int*) — Multilinear Tucker ranks `(R₁, …, R_d)` (shape of `core`).
- **`iterations`** (*int*) — Number of HOOI sweeps performed (`0` for single-pass ST-HOSVD).
- **`converged`** (*bool*) — Whether HOOI met its convergence tolerance (`True` for ST-HOSVD).
- **`compression_ratio`** (*float*) — Ratio of original tensor element count to total stored Tucker entries
  (core plus all factor matrices).
- **`core`** (*DenseTensor*) — GPU-resident core tensor `G` of shape `ranks`.
- **`factors`** (*list of DenseMatrix*) — Orthonormal mode factor matrices `[U₁, …, U_d]` on GPU, where
  `U_n` has shape `(I_n, R_n)`.

**References**

Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
applications." *SIAM Review*, 51(3), 455–500.

De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000a). "A multilinear
singular value decomposition." *SIAM Journal on Matrix Analysis and
Applications*, 21(4), 1253–1278.

De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000b). "On the best
rank-1 and rank-(R₁, R₂, …, R_N) approximation of higher-order tensors."
*SIAM Journal on Matrix Analysis and Applications*, 21(4), 1324–1342.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `shape` | property | Shape `(I₁, …, I_d)` of the original decomposed tensor. |
| `ranks` | property | Multilinear Tucker ranks `(R₁, …, R_d)`, equal to `core.shape`. |
| `iterations` | property | Number of HOOI iterations executed (`0` for ST-HOSVD). |
| `converged` | property | Whether the decomposition converged within tolerance. |
| `compression_ratio` | property | Storage compression ratio `∏ I_n / (∏ R_n + ∑ I_n R_n)`. |
| `core` | property | Device-cloned GPU core tensor `G` of shape `ranks`. |
| `factors` | property | Device-cloned list of orthonormal mode factor matrices `[U₁, …, U_d]`. |

#### `TuckerResult.reconstruct`

```python
def reconstruct(self)
```

Reconstruct the full dense tensor `T̂ = G ×₁ U₁ … ×_d U_d` on GPU.

Contracts the core tensor with every mode factor matrix in sequence.

**Returns**

- **`DenseTensor`** — Reconstructed GPU tensor of shape `shape`.

**Raises**

- **`RuntimeError`** — If GPU contraction or allocation fails.

### `class CpResult`

GPU-resident CP (CANDECOMP/PARAFAC) tensor decomposition.

Returned by `cp_als`. Represents a `d`-way tensor `T` of shape
`(I₁, …, I_d)` as a weighted sum of `R` rank-1 outer products:

    T ≈ ∑_{r=1}^R λ_r · (a₁^(r) ∘ a₂^(r) ∘ … ∘ a_d^(r))

where `λ` is the weight vector of length `R` and each factor matrix
`A_n ∈ ℝ^(I_n × R)` has unit-norm columns. Widely used in chemometrics,
signal processing, latent factor analysis, and multi-way recommender
systems where unique, interpretable rank-1 components are desired.

**Attributes**

- **`shape`** (*tuple of int*) — Shape `(I₁, …, I_d)` of the original tensor.
- **`rank`** (*int*) — CP rank `R` (number of rank-1 components).
- **`iterations`** (*int*) — Number of alternating least-squares (ALS) sweeps executed.
- **`converged`** (*bool*) — Whether relative fit change fell below tolerance before `max_iters`.
- **`fit`** (*float*) — Explained-variance fit `1 - ‖T - T̂‖_F / ‖T‖_F ∈ (-∞, 1]`.
- **`weights`** (*DeviceVec*) — GPU vector `λ` of length `R` holding component magnitudes.
- **`factors`** (*list of DenseMatrix*) — Unit-column factor matrices `[A₁, …, A_d]` on GPU, where `A_n` has
  shape `(I_n, R)`.

**References**

Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
applications." *SIAM Review*, 51(3), 455–500.

Carroll, J. D., & Chang, J. J. (1970). "Analysis of individual differences
in multidimensional scaling via an N-way generalization of 'Eckart–Young'
decomposition." *Psychometrika*, 35(3), 283–319.

Harshman, R. A. (1970). "Foundations of the PARAFAC procedure: Models and
conditions for an 'explanatory' multimodal factor analysis." *UCLA Working
Papers in Phonetics*, 16, 1–84.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `shape` | property | Shape `(I₁, …, I_d)` of the original decomposed tensor. |
| `rank` | property | CP rank `R` (number of rank-1 outer-product components). |
| `iterations` | property | Number of CP-ALS iterations performed. |
| `converged` | property | Whether CP-ALS converged within tolerance before `max_iters`. |
| `fit` | property | Final explained-variance fit `1 - ‖T - T̂‖_F / ‖T‖_F`. |
| `weights` | property | Device-cloned GPU vector of component weights `λ` of length `rank`. |
| `factors` | property | Device-cloned list of unit-column factor matrices `[A₁, …, A_d]`. |

#### `CpResult.reconstruct`

```python
def reconstruct(self)
```

Reconstruct the full dense Kruskal tensor `T̂ = ⟦λ; A₁, …, A_d⟧` on GPU.

**Returns**

- **`DenseTensor`** — Reconstructed GPU tensor of shape `shape`.

**Raises**

- **`RuntimeError`** — If GPU reconstruction or allocation fails.

### `class TtResult`

GPU-resident Tensor-Train (TT / Matrix Product State) decomposition.

Returned by `tt_svd` and `tt_round` / `TtResult.round`. Represents a
`d`-way tensor `T` of shape `(I₁, …, I_d)` as a chain of 3-way core
tensors `G₁, …, G_d` of shapes `(r_{k-1}, I_k, r_k)` with boundary
ranks `r₀ = r_d = 1`:

    T(i₁, …, i_d) ≈ G₁[:, i₁, :] G₂[:, i₂, :] … G_d[:, i_d, :]

Storage grows linearly with dimension `d` as `O(d · I · r²)` rather
than exponentially, circumventing the curse of dimensionality for
high-dimensional PDEs, quantum many-body states (MPS), and stochastic
collocation.

**Attributes**

- **`shape`** (*tuple of int*) — Mode dimensions `(I₁, …, I_d)` of the represented tensor.
- **`ranks`** (*tuple of int*) — TT bond ranks `(r₀, r₁, …, r_d)` of length `ndim + 1` with
  `r₀ = r_d = 1`.
- **`ndim`** (*int*) — Tensor order `d` (number of TT cores).
- **`max_rank`** (*int*) — Maximum internal TT rank `max_k r_k`.
- **`compression_ratio`** (*float*) — Ratio of dense element count `∏ I_k` to total TT core entries
  `∑ r_{k-1} I_k r_k`.
- **`cores`** (*list of DenseTensor*) — GPU-resident 3-way core tensors `[G₁, …, G_d]`, where `G_k` has
  shape `(r_{k-1}, I_k, r_k)`.

**References**

Oseledets, I. V. (2011). "Tensor-Train decomposition." *SIAM Journal on
Scientific Computing*, 33(5), 2295–2317.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `shape` | property | Mode dimensions `(I₁, …, I_d)` of the represented tensor. |
| `ranks` | property | TT bond ranks `(r₀, r₁, …, r_d)` of length `ndim + 1` (`r₀ = r_d = 1`). |
| `ndim` | property | Tensor order `d` (number of modes / TT cores). |
| `max_rank` | property | Maximum TT bond rank `max_k r_k`. |
| `compression_ratio` | property | Storage compression ratio `∏ I_k / ∑ (r_{k-1} · I_k · r_k)`. |
| `cores` | property | Device-cloned list of 3-way TT cores `[G₁, …, G_d]` on GPU. |

#### `TtResult.reconstruct`

```python
def reconstruct(self)
```

Reconstruct the full dense tensor from the Tensor-Train cores on GPU.

Contracts all cores `G₁, …, G_d` sequentially along their bond
indices to materialize a dense tensor of shape `shape`.

**Returns**

- **`DenseTensor`** — Reconstructed GPU tensor of shape `shape`.

**Raises**

- **`RuntimeError`** — If GPU contraction or memory allocation fails.

#### `TtResult.frobenius_norm`

```python
def frobenius_norm(self)
```

Compute the Frobenius norm `‖T‖_F` directly in Tensor-Train format on GPU.

Contracts transfer matrices core-by-core in `O(d · I · r³)`
operations without materializing the full dense tensor.

**Returns**

- **`float`** — Frobenius norm `‖T‖_F = √⟨T, T⟩`.

**Raises**

- **`RuntimeError`** — If GPU contraction fails.

#### `TtResult.dot`

```python
def dot(self, other)
```

Compute the Frobenius inner product `⟨self, other⟩` directly in TT format on GPU.

Evaluates the inner product of two Tensor-Train tensors of identical
shape in `O(d · I · r³)` operations without forming dense tensors.

**Parameters**

- **`other`** (*TtResult*) — Second Tensor-Train tensor with the same shape, dtype, and GPU
  backend as `self`.

**Returns**

- **`float`** — Scalar inner product `∑_{i₁,…,i_d} self(i₁,…,i_d) · other(i₁,…,i_d)`.

**Raises**

- **`ValueError`** — If `self` and `other` have mismatched GPU backends or dtypes.
- **`RuntimeError`** — If shapes differ or GPU contraction fails.

#### `TtResult.round`

```python
def round(self, *, rel_tol=1e-6, max_rank=None, max_ranks=None, use_rsvd=False, oversampling=8, power_iters=1, seed=None)
```

Re-compress (round) this Tensor-Train tensor on GPU (Oseledets Algorithm 2).

Convenience method equivalent to `tt_round(self, ...)`. Performs a
right-to-left QR orthogonalization sweep followed by a left-to-right
SVD truncation sweep to reduce TT ranks while guaranteeing
`‖T - T_round‖_F <= rel_tol · ‖T‖_F` (unless further capped by
`max_rank` or `max_ranks`).

**Parameters**

- **`rel_tol`** (*float, default=1e-6*) — Target relative Frobenius truncation error `ε`.
- **`max_rank`** (*int, optional*) — Uniform upper bound on every internal TT bond rank.
- **`max_ranks`** (*sequence of int, optional*) — Per-bond upper bounds on internal TT ranks (length `ndim - 1` or
  `ndim + 1`).
- **`use_rsvd`** (*bool, default=False*) — If `True`, use randomized SVD during the truncation sweep.
- **`oversampling`** (*int, default=8*) — Randomized SVD oversampling parameter when `use_rsvd=True`.
- **`power_iters`** (*int, default=1*) — Randomized SVD power iterations when `use_rsvd=True`.
- **`seed`** (*int, optional*) — Optional PRNG seed for deterministic randomized SVD.

**Returns**

- **`TtResult`** — Re-compressed Tensor-Train tensor on GPU.

**Raises**

- **`RuntimeError`** — If rank bounds are invalid or GPU rounding fails.

### `hosvd`

```python
libresparse.hosvd(tensor, ranks=None, *, rel_tol=None, use_rsvd=False, oversampling=8, power_iters=1, seed=None)
```

Compute a Sequentially Truncated Higher-Order SVD (ST-HOSVD) Tucker decomposition on GPU.

Computes a Tucker factorization `T ≈ G ×₁ U₁ ×₂ U₂ … ×_d U_d` by
sequentially unfolding along each mode `n = 0, …, d - 1`, extracting the
leading left singular vectors `U_n`, and projecting the intermediate core
tensor before moving to the next mode. This single-pass quasi-optimal
decomposition satisfies `‖T - T̂‖_F <= √d · ‖T - T_best‖_F` and is
commonly used directly for multilinear compression or as the initialization
for `tucker_hooi`.

**Parameters**

- **`tensor`** (*DenseTensor*) — Input `d`-way GPU tensor of shape `(I₁, …, I_d)` (`float32` or
  `float64`).
- **`ranks`** (*sequence of int, optional*) — Target multilinear ranks `(R₁, …, R_d)` of length `tensor.ndim`.
  At least one of `ranks` or `rel_tol` must be provided.
- **`rel_tol`** (*float, optional*) — Target relative Frobenius truncation error `ε` for adaptive rank
  selection (each mode truncates to error `ε / √d`). When combined with
  `ranks`, both constraints are enforced.
- **`use_rsvd`** (*bool, default=False*) — If `True`, use randomized SVD for mode unfoldings instead of full SVD.
- **`oversampling`** (*int, default=8*) — Gaussian sketch oversampling parameter when `use_rsvd=True`.
- **`power_iters`** (*int, default=1*) — Subspace power iterations when `use_rsvd=True`.
- **`seed`** (*int, optional*) — Optional PRNG seed for deterministic randomized SVD.

**Returns**

- **`TuckerResult`** — GPU-resident Tucker decomposition containing `core`, orthonormal
  `factors`, `ranks`, and `compression_ratio`.

**Raises**

- **`ValueError`** — If both `ranks` and `rel_tol` are `None`.
- **`RuntimeError`** — If `ranks` length or bounds are invalid, or if GPU SVD / contraction
  fails.

**References**

De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000a). "A multilinear
singular value decomposition." *SIAM Journal on Matrix Analysis and
Applications*, 21(4), 1253–1278.

Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
applications." *SIAM Review*, 51(3), 455–500.

### `tucker_hooi`

```python
libresparse.tucker_hooi(tensor, ranks, *, max_iters=50, tol=1e-6, use_rsvd=False, oversampling=8, power_iters=1, seed=None)
```

Compute a Higher-Order Orthogonal Iteration (HOOI) Tucker decomposition on GPU.

Finds a locally optimal multilinear rank-`(R₁, …, R_d)` Tucker
approximation `T ≈ G ×₁ U₁ ×₂ U₂ … ×_d U_d` minimizing
`‖T - G ×₁ U₁ … ×_d U_d‖_F` over orthonormal factor matrices `U_n`.
Initializes from ST-HOSVD (`hosvd`) and alternates mode-by-mode subspace
projections until the relative change in core Frobenius norm falls below
`tol` or `max_iters` sweeps are completed.

**Parameters**

- **`tensor`** (*DenseTensor*) — Input `d`-way GPU tensor of shape `(I₁, …, I_d)` (`float32` or
  `float64`).
- **`ranks`** (*sequence of int*) — Target multilinear Tucker ranks `(R₁, …, R_d)` of length
  `tensor.ndim` with `1 <= R_n <= I_n`.
- **`max_iters`** (*int, default=50*) — Maximum number of alternating HOOI sweeps.
- **`tol`** (*float, default=1e-6*) — Convergence tolerance on relative core-norm improvement between sweeps.
- **`use_rsvd`** (*bool, default=False*) — If `True`, use randomized SVD for mode projections instead of full SVD.
- **`oversampling`** (*int, default=8*) — Gaussian sketch oversampling parameter when `use_rsvd=True`.
- **`power_iters`** (*int, default=1*) — Subspace power iterations when `use_rsvd=True`.
- **`seed`** (*int, optional*) — Optional PRNG seed for deterministic randomized SVD.

**Returns**

- **`TuckerResult`** — GPU-resident Tucker decomposition containing `core`, orthonormal
  `factors`, `iterations`, `converged`, and `compression_ratio`.

**Raises**

- **`RuntimeError`** — If `ranks` length or bounds are invalid, or if GPU SVD / contraction
  fails.

**References**

De Lathauwer, L., De Moor, B., & Vandewalle, J. (2000b). "On the best
rank-1 and rank-(R₁, R₂, …, R_N) approximation of higher-order tensors."
*SIAM Journal on Matrix Analysis and Applications*, 21(4), 1324–1342.

Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
applications." *SIAM Review*, 51(3), 455–500.

### `cp_als`

```python
libresparse.cp_als(tensor, rank, *, max_iters=100, tol=1e-6, init="hosvd", regularization=0.0, seed=None)
```

Compute a Canonical Polyadic Alternating Least Squares (CP-ALS) decomposition on GPU.

Approximates a `d`-way tensor `T` of shape `(I₁, …, I_d)` as a
weighted sum of `R` rank-1 outer products:

    T ≈ ∑_{r=1}^R λ_r · (a₁^(r) ∘ a₂^(r) ∘ … ∘ a_d^(r))

Alternates across modes `n = 0, …, d - 1`, forming the mode-`n` MTTKRP
and solving the `R × R` Gram normal equations (with optional Tikhonov
regularization) to update factor matrix `A_n` and normalize its columns
into weight vector `λ`.

**Parameters**

- **`tensor`** (*DenseTensor*) — Input `d`-way GPU tensor of shape `(I₁, …, I_d)` (`float32` or
  `float64`).
- **`rank`** (*int*) — Target CP rank `R >= 1` (number of rank-1 components).
- **`max_iters`** (*int, default=100*) — Maximum number of ALS sweeps.
- **`tol`** (*float, default=1e-6*) — Convergence tolerance on the relative change in explained-variance fit
  between consecutive sweeps.
- **`init`** (*str, default='hosvd'*) — Factor initialization strategy: `'hosvd'` (alias `'svd'`) for
  leading mode singular vectors, or `'random'` (alias `'rand'`) for
  random Gaussian factors.
- **`regularization`** (*float, default=0.0*) — Non-negative Tikhonov / ridge regularization added to the `R × R`
  Gram matrix diagonal in each mode update to stabilize ill-conditioned
  subproblems.
- **`seed`** (*int, optional*) — Optional PRNG seed for deterministic initialization when
  `init='random'`.

**Returns**

- **`CpResult`** — GPU-resident CP decomposition containing `weights`, unit-column
  `factors`, `fit`, `iterations`, and `converged`.

**Raises**

- **`ValueError`** — If `init` is unrecognized.
- **`RuntimeError`** — If `rank` is invalid or GPU ALS execution fails.

**References**

Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
applications." *SIAM Review*, 51(3), 455–500.

Carroll, J. D., & Chang, J. J. (1970). "Analysis of individual differences
in multidimensional scaling via an N-way generalization of 'Eckart–Young'
decomposition." *Psychometrika*, 35(3), 283–319.

Harshman, R. A. (1970). "Foundations of the PARAFAC procedure: Models and
conditions for an 'explanatory' multimodal factor analysis." *UCLA Working
Papers in Phonetics*, 16, 1–84.

### `tt_svd`

```python
libresparse.tt_svd(tensor, *, rel_tol=1e-6, max_rank=None, max_ranks=None, use_rsvd=False, oversampling=8, power_iters=1, seed=None)
```

Compute a Tensor-Train SVD (TT-SVD, Oseledets Algorithm 1) decomposition on GPU.

Decomposes a dense `d`-way tensor `T` into a Tensor-Train (Matrix
Product State) chain of 3-way cores `G₁, …, G_d` by sequential
left-to-right unfolding and truncated SVD. Each intermediate bond SVD
truncates singular values at threshold `δ = (rel_tol / √(d - 1)) · ‖T‖_F`,
guaranteeing a quasi-optimal global Frobenius error
`‖T - T_TT‖_F <= rel_tol · ‖T‖_F` (when not further restricted by
`max_rank` or `max_ranks`).

**Parameters**

- **`tensor`** (*DenseTensor*) — Input `d`-way GPU tensor of shape `(I₁, …, I_d)` (`float32` or
  `float64`).
- **`rel_tol`** (*float, default=1e-6*) — Target relative Frobenius accuracy `ε`.
- **`max_rank`** (*int, optional*) — Optional uniform cap on every internal TT bond rank `r_k`.
- **`max_ranks`** (*sequence of int, optional*) — Optional per-bond rank caps (length `ndim - 1` or `ndim + 1`).
- **`use_rsvd`** (*bool, default=False*) — If `True`, use randomized SVD at each unfolding step.
- **`oversampling`** (*int, default=8*) — Gaussian sketch oversampling parameter when `use_rsvd=True`.
- **`power_iters`** (*int, default=1*) — Subspace power iterations when `use_rsvd=True`.
- **`seed`** (*int, optional*) — Optional PRNG seed for deterministic randomized SVD.

**Returns**

- **`TtResult`** — GPU-resident Tensor-Train decomposition containing `cores`, `ranks`,
  `max_rank`, and `compression_ratio`.

**Raises**

- **`RuntimeError`** — If rank constraints are invalid or GPU SVD / reshaping fails.

**References**

Oseledets, I. V. (2011). "Tensor-Train decomposition." *SIAM Journal on
Scientific Computing*, 33(5), 2295–2317.

### `tt_round`

```python
libresparse.tt_round(tt, *, rel_tol=1e-6, max_rank=None, max_ranks=None, use_rsvd=False, oversampling=8, power_iters=1, seed=None)
```

Re-compress (round) a Tensor-Train tensor on GPU (Oseledets Algorithm 2).

Reduces inflated TT bond ranks (for instance after TT addition or Hadamard
products) without materializing the dense tensor. Performs a right-to-left
QR orthogonalization sweep followed by a left-to-right truncated SVD sweep
in `O(d · I · r³)` operations, guaranteeing
`‖T - T_round‖_F <= rel_tol · ‖T‖_F` (unless further capped by `max_rank`
or `max_ranks`).

**Parameters**

- **`tt`** (*TtResult*) — Input GPU-resident Tensor-Train tensor.
- **`rel_tol`** (*float, default=1e-6*) — Target relative Frobenius truncation error `ε`.
- **`max_rank`** (*int, optional*) — Optional uniform cap on every internal TT bond rank `r_k`.
- **`max_ranks`** (*sequence of int, optional*) — Optional per-bond rank caps (length `ndim - 1` or `ndim + 1`).
- **`use_rsvd`** (*bool, default=False*) — If `True`, use randomized SVD during the truncation sweep.
- **`oversampling`** (*int, default=8*) — Gaussian sketch oversampling parameter when `use_rsvd=True`.
- **`power_iters`** (*int, default=1*) — Subspace power iterations when `use_rsvd=True`.
- **`seed`** (*int, optional*) — Optional PRNG seed for deterministic randomized SVD.

**Returns**

- **`TtResult`** — Rounded GPU-resident Tensor-Train tensor with reduced bond ranks.

**Raises**

- **`RuntimeError`** — If rank constraints are invalid or GPU QR / SVD fails.

**References**

Oseledets, I. V. (2011). "Tensor-Train decomposition." *SIAM Journal on
Scientific Computing*, 33(5), 2295–2317.

### `mttkrp`

```python
libresparse.mttkrp(tensor, factors, mode)
```

Compute the Matricized Tensor Times Khatri–Rao Product (MTTKRP) on GPU.

Evaluates the mode-`n` matricized product

    M = T_(n) · (A_d ⊙ … ⊙ A_{n+1} ⊙ A_{n-1} ⊙ … ⊙ A₁)

where `T_(n)` is the mode-`n` unfolding of `tensor` and `⊙` denotes
the column-wise Khatri–Rao product of all factor matrices except mode
`mode`. MTTKRP is the core computational kernel of CP-ALS (`cp_als`) and
gradient-based CP optimization.

**Parameters**

- **`tensor`** (*DenseTensor*) — Input `d`-way GPU tensor of shape `(I₁, …, I_d)` (`float32` or
  `float64`).
- **`factors`** (*sequence of DenseMatrix*) — List of `d` GPU factor matrices `[A₁, …, A_d]` sharing the same
  backend and dtype as `tensor`, where `A_k` has shape `(I_k, R)`.
  (The `mode`-th entry is ignored in the Khatri–Rao product but must
  still have matching backend and dtype.)
- **`mode`** (*int*) — Target mode index `n ∈ [0, tensor.ndim)`.

**Returns**

- **`DenseMatrix`** — GPU matrix of shape `(I_n, R)` containing the mode-`n` MTTKRP.

**Raises**

- **`ValueError`** — If any factor matrix has a mismatched GPU backend or dtype.
- **`RuntimeError`** — If `mode` is out of range, factor dimensions are incompatible, or GPU
  execution fails.

**References**

Kolda, T. G., & Bader, B. W. (2009). "Tensor decompositions and
applications." *SIAM Review*, 51(3), 455–500.

## Nonlinear Solvers & Optimization {#nonlinear-solvers-optimization}

### `class NllsReport`

Convergence report for GPU nonlinear least-squares solvers.

Returned alongside the optimized parameter vector `x` by `nlls_lm_solve`
(Levenberg–Marquardt) and `nlls_dogleg_solve` (Powell's trust-region
dogleg). Commonly used to monitor bundle adjustment, SLAM, curve fitting,
and inverse-problem optimization convergence.

**Attributes**

- **`converged`** (*bool*) — `True` if a gradient, step, or cost stopping criterion was reached.
- **`termination`** (*str*) — Stopping reason: one of `'gradient_tol'`, `'step_tol'`,
  `'cost_tol'`, `'max_iters'`, or `'numerical_failure'`.
- **`iterations`** (*int*) — Number of outer trust-region / LM iterations executed.
- **`residual_evals`** (*int*) — Total calls to the residual callback `eval_residual`.
- **`jacobian_evals`** (*int*) — Total calls to the Jacobian callback `eval_jacobian`.
- **`linear_solves`** (*int*) — Total damped normal-equation or QR/Krylov linear subproblem solves.
- **`initial_cost`** (*float*) — Objective value `½ ∑ ρ(‖r_b(x₀)‖²)` at the initial guess `x₀`.
- **`final_cost`** (*float*) — Objective value at the returned iterate `x`.
- **`grad_norm`** (*float*) — Final infinity- or Euclidean-norm of the gradient `Jᵀ W r`.
- **`final_trust_param`** (*float*) — Final damping parameter `λ` (for Levenberg–Marquardt) or trust-region
  radius `Δ` (for Powell's dogleg).

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `converged` | `bool` | `True` if convergence tolerance was met before `max_iters`. |
| `termination` | `str` | Termination reason (`'gradient_tol'`, `'step_tol'`, `'cost_tol'`, `'max_iters'`, or `'numerical_failure'`). |
| `iterations` | `int` | Number of outer iterations completed. |
| `residual_evals` | `int` | Total residual callback evaluations. |
| `jacobian_evals` | `int` | Total Jacobian callback evaluations. |
| `linear_solves` | `int` | Total linear subproblem solves executed. |
| `initial_cost` | `float` | Initial robust least-squares objective value. |
| `final_cost` | `float` | Final robust least-squares objective value. |
| `grad_norm` | `float` | Final gradient norm `‖Jᵀ W r‖`. |
| `final_trust_param` | `float` | Final damping `λ` (LM) or trust-region radius `Δ` (Dogleg). |

### `nlls_lm_solve`

```python
libresparse.nlls_lm_solve(x0, eval_residual, eval_jacobian, num_residuals=None, residual_block_size=1, max_iters=100, grad_tol=1e-10, step_tol=1e-10, cost_tol=1e-10, initial_lambda=1e-3, jacobi_scaling=True, loss="trivial", loss_delta=1.0, linear_solver="auto", ordering="amd")
```

Solve a nonlinear least-squares problem on GPU using Levenberg–Marquardt.

Minimizes the (optionally robust M-estimated) nonlinear least-squares
objective `min_x ½ ∑_b ρ(‖r_b(x)‖₂²)` where `r(x) ∈ ℝ^m` is partitioned
into contiguous residual blocks of size `residual_block_size`. At each step
solves the damped Gauss–Newton system
`(Jᵀ W J + λ Dᵀ D) Δx = -Jᵀ W r` on the GPU with adaptive Nielsen/Moré
damping updates, optional Jacobi column scaling, and dense/sparse direct or
iterative linear subproblem solvers.

Commonly used for bundle adjustment, pose-graph SLAM, camera calibration,
nonlinear regression, and PDE parameter estimation.

**Parameters**

- **`x0`** (*DeviceVec*) — Initial parameter guess of length `n` on GPU (`float32` or
  `float64`). Not modified in place.
- **`eval_residual`** (*callable*) — Callback `eval_residual(x: DeviceVec) -> DeviceVec | numpy.ndarray`
  returning the length-`m` residual vector `r(x)`.
- **`eval_jacobian`** (*callable*) — Callback `eval_jacobian(x: DeviceVec) -> DenseMatrix | CsrMatrix | numpy.ndarray`
  returning the `m × n` Jacobian `J(x) = ∂r/∂x`.
- **`num_residuals`** (*int, optional*) — Residual dimension `m`. If `None`, inferred automatically via one
  evaluation of `eval_residual(x0)`.
- **`residual_block_size`** (*int, default=1*) — Size of each residual block for robust loss evaluation (clamped to
  `>= 1`).
- **`max_iters`** (*int, default=100*) — Maximum number of outer Levenberg–Marquardt iterations.
- **`grad_tol`** (*float, default=1e-10*) — Convergence threshold on the gradient norm `‖Jᵀ W r‖`.
- **`step_tol`** (*float, default=1e-10*) — Convergence threshold on the relative parameter step norm.
- **`cost_tol`** (*float, default=1e-10*) — Convergence threshold on the relative objective decrease.
- **`initial_lambda`** (*float, default=1e-3*) — Initial Levenberg–Marquardt damping factor `λ₀ > 0`.
- **`jacobi_scaling`** (*bool, default=True*) — If `True`, apply diagonal column equilibration `D = diag(‖J[:, j]‖₂)`
  to improve conditioning on poorly scaled parameters.
- **`loss`** (*str, default='trivial'*) — Robust M-estimator kernel: `'trivial'` (aliases `'none'`, `'l2'`),
  `'huber'`, `'cauchy'`, `'soft_l1'` (alias `'softl1'`),
  `'arctan'`, or `'tukey'`.
- **`loss_delta`** (*float, default=1.0*) — Robust loss scale parameter `δ > 0`.
- **`linear_solver`** (*str, default='auto'*) — Linear solver for the damped normal equations / augmented system:
  `'auto'`, `'dense_cholesky'` (alias `'dense_chol'`),
  `'dense_qr'`, `'sparse_cholesky'` (alias `'sparse_chol'`),
  `'sparse_qr'`, `'lsqr'`, or `'lsmr'`.
- **`ordering`** (*str, default='amd'*) — Fill-reducing ordering for sparse direct subproblem solvers:
  `'amd'`, `'colamd'`, `'nd'` (alias `'nested_dissection'`), or
  `'natural'` (alias `'none'`).

**Returns**

- **`tuple[DeviceVec, NllsReport]`** — Optimized parameter vector `x` on GPU and convergence diagnostics
  `NllsReport`.

**Raises**

- **`ValueError`** — If `loss`, `linear_solver`, or `ordering` is unrecognized.
- **`RuntimeError`** — If a callback raises an error, returns an unsupported/mismatched type,
  or the GPU solver fails.

**References**

Moré, J. J. (1978). "The Levenberg–Marquardt algorithm: Implementation and
theory." *Numerical Analysis*, Lecture Notes in Mathematics 630, Springer,
105–116.

Huber, P. J. (1964). "Robust estimation of a location parameter." *Annals
of Mathematical Statistics*, 35(1), 73–101.

### `nlls_dogleg_solve`

```python
libresparse.nlls_dogleg_solve(x0, eval_residual, eval_jacobian, num_residuals=None, residual_block_size=1, max_iters=100, grad_tol=1e-10, step_tol=1e-10, cost_tol=1e-10, initial_radius=100.0, jacobi_scaling=True, loss="trivial", loss_delta=1.0, linear_solver="auto", ordering="amd")
```

Solve a nonlinear least-squares problem on GPU using Powell's Trust-Region Dogleg.

Minimizes `min_x ½ ∑_b ρ(‖r_b(x)‖₂²)` using a piecewise-linear dogleg
path combining the Cauchy steepest-descent step and the full Gauss–Newton
step inside a dynamically adapted trust-region ball of radius `Δ`
(Powell 1970). Frequently requires fewer linear solves than
Levenberg–Marquardt when a rejected trust-region step only shrinks `Δ`
along the cached dogleg path without re-factorizing `Jᵀ W J`.

**Parameters**

- **`x0`** (*DeviceVec*) — Initial parameter guess of length `n` on GPU (`float32` or
  `float64`). Not modified in place.
- **`eval_residual`** (*callable*) — Callback `eval_residual(x: DeviceVec) -> DeviceVec | numpy.ndarray`
  returning the length-`m` residual vector `r(x)`.
- **`eval_jacobian`** (*callable*) — Callback `eval_jacobian(x: DeviceVec) -> DenseMatrix | CsrMatrix | numpy.ndarray`
  returning the `m × n` Jacobian `J(x) = ∂r/∂x`.
- **`num_residuals`** (*int, optional*) — Residual dimension `m`. If `None`, inferred automatically via one
  evaluation of `eval_residual(x0)`.
- **`residual_block_size`** (*int, default=1*) — Size of each residual block for robust loss evaluation (clamped to
  `>= 1`).
- **`max_iters`** (*int, default=100*) — Maximum number of outer trust-region iterations.
- **`grad_tol`** (*float, default=1e-10*) — Convergence threshold on the gradient norm `‖Jᵀ W r‖`.
- **`step_tol`** (*float, default=1e-10*) — Convergence threshold on the relative parameter step norm.
- **`cost_tol`** (*float, default=1e-10*) — Convergence threshold on the relative objective decrease.
- **`initial_radius`** (*float, default=100.0*) — Initial trust-region radius `Δ₀ > 0`.
- **`jacobi_scaling`** (*bool, default=True*) — If `True`, apply diagonal column equilibration `D = diag(‖J[:, j]‖₂)`.
- **`loss`** (*str, default='trivial'*) — Robust M-estimator kernel: `'trivial'` (aliases `'none'`, `'l2'`),
  `'huber'`, `'cauchy'`, `'soft_l1'` (alias `'softl1'`),
  `'arctan'`, or `'tukey'`.
- **`loss_delta`** (*float, default=1.0*) — Robust loss scale parameter `δ > 0`.
- **`linear_solver`** (*str, default='auto'*) — Linear solver for the Gauss–Newton step: `'auto'`,
  `'dense_cholesky'` (alias `'dense_chol'`), `'dense_qr'`,
  `'sparse_cholesky'` (alias `'sparse_chol'`), `'sparse_qr'`,
  `'lsqr'`, or `'lsmr'`.
- **`ordering`** (*str, default='amd'*) — Fill-reducing ordering for sparse direct subproblem solvers:
  `'amd'`, `'colamd'`, `'nd'` (alias `'nested_dissection'`), or
  `'natural'` (alias `'none'`).

**Returns**

- **`tuple[DeviceVec, NllsReport]`** — Optimized parameter vector `x` on GPU and convergence diagnostics
  `NllsReport`.

**Raises**

- **`ValueError`** — If `loss`, `linear_solver`, or `ordering` is unrecognized.
- **`RuntimeError`** — If a callback raises an error, returns an unsupported/mismatched type,
  or the GPU solver fails.

**References**

Powell, M. J. D. (1970). "A hybrid method for nonlinear equations." In
*Numerical Methods for Nonlinear Algebraic Equations*, Gordon and Breach,
87–114.

Huber, P. J. (1964). "Robust estimation of a location parameter." *Annals
of Mathematical Statistics*, 35(1), 73–101.

### `eval_robust_loss_and_weights`

```python
libresparse.eval_robust_loss_and_weights(residual, block_size=1, loss="trivial", delta=1.0)
```

Evaluate per-block robust IRLS loss cost and √(ρ'(s_b)) weights on GPU.

Groups the residual vector `r` into contiguous blocks `r_b` of size
`block_size`, computes squared block norms `s_b = ‖r_b‖₂²`, evaluates the
robust M-estimator objective `½ ∑_b ρ(s_b)`, and writes per-element IRLS
square-root weights `w_i = √(ρ'(s_b))` for use in iteratively reweighted
least squares (Huber 1964).

**Parameters**

- **`residual`** (*DeviceVec*) — 1D GPU residual vector of length `m` (must be divisible by
  `block_size`).
- **`block_size`** (*int, default=1*) — Number of consecutive residual components per measurement block (e.g.,
  `2` for 2D pixel reprojection errors, `3` for 3D point residuals).
- **`loss`** (*str, default='trivial'*) — Robust loss kernel (case-insensitive):

  - `'trivial'` (aliases `'none'`, `'l2'`): `ρ(s) = s`
  - `'huber'`: linear growth beyond threshold `δ`
  - `'cauchy'`: Lorentzian `δ² ln(1 + s / δ²)`
  - `'soft_l1'` (alias `'softl1'`): smooth L1 `2 δ² (√(1 + s/δ²) - 1)`
  - `'arctan'`: bounded `δ² arctan(s / δ²)`
  - `'tukey'`: redescending Tukey biweight with cutoff `δ`
- **`delta`** (*float, default=1.0*) — Scale / outlier threshold parameter `δ > 0` for non-trivial losses.

**Returns**

- **`tuple[float, DeviceVec]`** — Tuple `(cost, weights)` where `cost` is the scalar robust objective
  `½ ∑_b ρ(s_b)` and `weights` is a GPU `DeviceVec` of length `m`
  with the same backend and dtype as `residual`.

**Raises**

- **`ValueError`** — If `loss` is not a recognized robust loss name.
- **`RuntimeError`** — If `block_size == 0`, `len(residual)` is not a multiple of
  `block_size`, `delta <= 0` for non-trivial losses, or GPU execution fails.

**References**

Huber, P. J. (1964). "Robust estimation of a location parameter." *Annals
of Mathematical Statistics*, 35(1), 73–101.

### `class JfnkReport`

Convergence report for GPU Jacobian-Free Newton–Krylov (`jfnk_solve`).

Summarizes outer Newton iterations, inner Krylov iterations, residual and
Jacobian-vector product evaluations, and residual reduction when solving
nonlinear systems `F(x) = 0` (e.g., steady-state or implicit time-stepped
nonlinear PDEs).

**Attributes**

- **`converged`** (*bool*) — `True` if `‖F(x)‖₂ <= atol + rtol * ‖F(x₀)‖₂` within `max_iters`.
- **`iterations`** (*int*) — Number of outer inexact Newton iterations performed.
- **`function_evals`** (*int*) — Total evaluations of `F(x)` (including finite-difference JVPs and
  line-search trials).
- **`jvp_evals`** (*int*) — Total Jacobian-vector product evaluations `J(x) v`.
- **`linear_iters`** (*int*) — Cumulative inner Krylov iterations across all Newton steps.
- **`initial_residual`** (*float*) — Initial residual Euclidean norm `‖F(x₀)‖₂`.
- **`final_residual`** (*float*) — Final residual Euclidean norm `‖F(x)‖₂`.
- **`final_step_norm`** (*float*) — Euclidean norm `‖Δx‖₂` of the last accepted Newton update.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `converged` | `bool` | `True` if residual tolerance was satisfied within `max_iters`. |
| `iterations` | `int` | Number of outer Newton iterations executed. |
| `function_evals` | `int` | Total evaluations of the nonlinear residual `F(x)`. |
| `jvp_evals` | `int` | Total Jacobian-vector product evaluations `J(x) v`. |
| `linear_iters` | `int` | Cumulative inner Krylov solver iterations. |
| `initial_residual` | `float` | Initial residual norm `‖F(x₀)‖₂`. |
| `final_residual` | `float` | Final residual norm `‖F(x)‖₂`. |
| `final_step_norm` | `float` | Norm of the final accepted Newton step `‖Δx‖₂`. |

### `jfnk_solve`

```python
libresparse.jfnk_solve(x0, eval_residual, eval_jvp=None, precond=None, max_iters=50, atol=1e-10, rtol=1e-8, krylov="gmres", krylov_restart=30, max_krylov_iters=200, fd_scheme="forward", forcing="choice2", forcing_eta_0=0.5, forcing_eta_max=0.9)
```

Solve a nonlinear system `F(x) = 0` on GPU via Jacobian-Free Newton–Krylov (JFNK).

Uses an inexact Newton–Raphson outer loop with Eisenstat–Walker adaptive
forcing terms and backtracking line search, paired with a matrix-free GPU
Krylov solver (`GMRES`, `FGMRES`, or `BiCGSTAB`) that requires only
Jacobian-vector products `J(x) v`. By default, `J(x) v` is approximated
by finite differences of `F` (Knoll & Keyes 2004), or an exact analytic
`eval_jvp` callback may be supplied.

Commonly used for steady-state and implicit time-stepped nonlinear PDEs
(CFD, radiation-hydrodynamics, nonlinear elasticity, phase-field models)
where forming the full Jacobian matrix is expensive or impractical.

**Parameters**

- **`x0`** (*DeviceVec*) — Initial iterate of length `n` on GPU (`float32` or `float64`).
  Not modified in place.
- **`eval_residual`** (*callable*) — Callback `eval_residual(x: DeviceVec) -> DeviceVec | numpy.ndarray`
  evaluating the length-`n` nonlinear residual `F(x)`.
- **`eval_jvp`** (*callable, optional*) — Optional analytic Jacobian-vector product callback
  `eval_jvp(x: DeviceVec, v: DeviceVec) -> DeviceVec | numpy.ndarray`
  returning `J(x) v`. If `None`, finite differences (`fd_scheme`) are
  used automatically.
- **`precond`** (*Preconditioner, optional*) — Optional GPU right preconditioner matching `x0`'s backend and dtype.
- **`max_iters`** (*int, default=50*) — Maximum number of outer Newton iterations.
- **`atol`** (*float, default=1e-10*) — Absolute residual norm convergence tolerance.
- **`rtol`** (*float, default=1e-8*) — Relative residual norm convergence tolerance
  (`‖F(x)‖₂ <= atol + rtol * ‖F(x₀)‖₂`).
- **`krylov`** (*str, default='gmres'*) — Inner Krylov solver: `'gmres'`, `'fgmres'` (recommended for
  variable/nonlinear preconditioners), or `'bicgstab'`.
- **`krylov_restart`** (*int, default=30*) — Restart subspace size `m` for GMRES / FGMRES (clamped to `>= 1`).
- **`max_krylov_iters`** (*int, default=200*) — Maximum inner Krylov iterations per Newton step.
- **`fd_scheme`** (*str, default='forward'*) — Finite-difference JVP approximation when `eval_jvp=None`:
  `'forward'` (1 extra residual evaluation per JVP) or `'central'`
  (2 evaluations per JVP, second-order accurate).
- **`forcing`** (*str, default='choice2'*) — Eisenstat–Walker (1996) inexact Newton forcing-term schedule:
  `'fixed'` (constant `η = forcing_eta_0`), `'choice1'`, or
  `'choice2'` (quadratic convergence near root, `γ=0.9, α=2.0`).
- **`forcing_eta_0`** (*float, default=0.5*) — Initial (or fixed) inner Krylov relative forcing tolerance `η₀`.
- **`forcing_eta_max`** (*float, default=0.9*) — Upper cap `η_max` on adaptive Eisenstat–Walker forcing terms.

**Returns**

- **`tuple[DeviceVec, JfnkReport]`** — Converged solution vector `x` on GPU and diagnostic `JfnkReport`.

**Raises**

- **`ValueError`** — If `krylov`, `fd_scheme`, or `forcing` is unrecognized.
- **`TypeError`** — If `precond` has a different GPU backend or dtype than `x0`.
- **`RuntimeError`** — If a callback raises an error, returns a mismatched/unsupported type,
  or the GPU solver fails.

**References**

Knoll, D. A., & Keyes, D. E. (2004). "Jacobian-free Newton–Krylov methods:
a survey of approaches and applications." *Journal of Computational
Physics*, 193(2), 357–397.

Eisenstat, S. C., & Walker, H. F. (1996). "Choosing the forcing terms in an
inexact Newton method." *SIAM Journal on Scientific Computing*, 17(1),
16–32.

### `class AndersonReport`

Convergence report for GPU Type-II Anderson Acceleration (`AndersonAccelerator.solve`).

Tracks fixed-point residual norms `‖g(x) - x‖₂`, restart counts, and
safeguard fallbacks to damped Picard steps during accelerated fixed-point
iteration (e.g., SCF/DFT mixing, equilibrium solvers, proximal splitting).

**Attributes**

- **`converged`** (*bool*) — `True` if `‖g(x) - x‖₂ <= atol + rtol * ‖g(x₀) - x₀‖₂` within
  `max_iters`.
- **`iterations`** (*int*) — Number of fixed-point iterations completed.
- **`initial_residual`** (*float*) — Initial fixed-point residual norm `‖g(x₀) - x₀‖₂`.
- **`final_residual`** (*float*) — Final fixed-point residual norm `‖g(x) - x‖₂`.
- **`restarts`** (*int*) — Number of history resets triggered by periodic `restart_interval` or
  ill-conditioning (`max_cond`).
- **`safeguard_fallbacks`** (*int*) — Number of steps where the safeguard rejected an aggressive Anderson
  extrapolation and fell back to a damped Picard update.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `converged` | `bool` | `True` if fixed-point convergence tolerance was achieved. |
| `iterations` | `int` | Number of fixed-point iterations executed. |
| `initial_residual` | `float` | Initial fixed-point residual norm `‖g(x₀) - x₀‖₂`. |
| `final_residual` | `float` | Final fixed-point residual norm `‖g(x) - x‖₂`. |
| `restarts` | `int` | Number of Anderson history restarts triggered. |
| `safeguard_fallbacks` | `int` | Number of safeguard fallbacks to damped Picard steps. |

### `class AndersonAccelerator`

```python
AndersonAccelerator(ctx, dim, dtype="float64", history=10, beta=1.0, reg=1e-10, max_cond=1e12, safeguard_factor=Some(10.0), restart_interval=None, max_iters=200, atol=1e-10, rtol=1e-8)
```

GPU-resident Type-II Anderson Accelerator (`AA(m)`) for fixed-point problems.

Accelerates fixed-point iterations `x_{k+1} = g(x_k)` (equivalently
root-finding `f(x) = g(x) - x = 0`) by maintaining a sliding window of up
to `history` past iterates and residuals on the GPU and solving a small
regularized least-squares problem `min_γ ‖ΔF γ - f_k‖₂² + reg · ‖γ‖₂²`
to form an extrapolated next iterate (Walker & Ni 2011).

Includes conditioning monitoring (`max_cond`), residual-growth safeguarding
(`safeguard_factor`), and optional periodic restarts (`restart_interval`).
Commonly used for self-consistent field (SCF / DFT) mixing, Picard PDE
iterations, proximal splitting / ADMM acceleration, and nonlinear
equilibrium solvers.

Supports both single-step manual control (`step`) and a managed fixed-point
loop (`solve`).

**Attributes**

- **`dim`** (*int*) — Vector dimension `n`.
- **`depth`** (*int*) — Current number of stored history pairs `<= history`.

**References**

Walker, H. F., & Ni, P. (2011). "Anderson acceleration for fixed-point
iterations." *SIAM Journal on Numerical Analysis*, 49(4), 1715–1735.

#### `AndersonAccelerator.__init__`

Allocate a GPU-resident Type-II Anderson Accelerator (`AA(m)`).

**Parameters**

- **`ctx`** (*Context*) — GPU execution context on which history buffers are allocated.
- **`dim`** (*int*) — Problem vector dimension `n`.
- **`dtype`** (*str, default='float64'*) — Working scalar precision: `'float64'` (alias `'f64'`) or
  `'float32'` (alias `'f32'`).
- **`history`** (*int, default=10*) — Maximum Anderson window depth `m` (number of previous difference
  vectors retained; `0` reduces to damped Picard iteration).
- **`beta`** (*float, default=1.0*) — Relaxation / mixing parameter `β ∈ (0, 1]` applied to the
  extrapolated residual.
- **`reg`** (*float, default=1e-10*) — Tikhonov regularization added to the normal equations of the small
  `m × m` least-squares problem.
- **`max_cond`** (*float, default=1e12*) — Maximum allowed condition number of the history matrix before
  dropping oldest columns / restarting.
- **`safeguard_factor`** (*float, optional, default=10.0*) — If set, reject an Anderson step and fall back to damped Picard
  whenever the residual grows by more than this factor. Set to
  `None` to disable safeguarding.
- **`restart_interval`** (*int, optional*) — Optional fixed number of iterations between periodic history resets.
- **`max_iters`** (*int, default=200*) — Maximum iterations used by `solve`.
- **`atol`** (*float, default=1e-10*) — Absolute fixed-point residual tolerance used by `solve`.
- **`rtol`** (*float, default=1e-8*) — Relative fixed-point residual tolerance used by `solve`.

**Returns**

- **`AndersonAccelerator`** — Initialized GPU Anderson accelerator with empty history.

**Raises**

- **`ValueError`** — If `dtype` is invalid.
- **`RuntimeError`** — If `dtype='float64'` is requested on a backend without FP64
  support, or if configuration parameters / GPU allocation fail.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `depth` | property | Current number of stored history pairs `0 <= depth <= history`. |
| `dim` | property | Vector dimension `n` configured for this accelerator. |

#### `AndersonAccelerator.reset`

```python
def reset(self)
```

Clear the stored Anderson acceleration history without reallocating buffers.

Resets `depth` to `0` so the next `step` begins a fresh acceleration
window. Useful when restarting a fixed-point iteration or changing the
underlying problem while reusing GPU workspace.

#### `AndersonAccelerator.step`

```python
def step(self, x, g_x)
```

Perform one Type-II Anderson acceleration step on GPU.

Given the current iterate `x` and fixed-point evaluation `g_x = g(x)`,
computes the residual `f(x) = g(x) - x`, updates the sliding history
window, solves the small regularized least-squares subproblem, and
produces the extrapolated next iterate `x_next` (falling back to a
damped Picard step when safeguarding triggers).

**Parameters**

- **`x`** (*DeviceVec*) — Current iterate of length `dim` matching this accelerator's backend
  and dtype.
- **`g_x`** (*DeviceVec*) — Fixed-point map evaluation `g(x)` of length `dim` matching this
  accelerator's backend and dtype.

**Returns**

- **`tuple of (DeviceVec, float)`** — `(x_next, residual_norm)` where `x_next` is the next GPU iterate
  and `residual_norm = ‖g(x) - x‖₂`.

**Raises**

- **`TypeError`** — If `x` or `g_x` does not match this accelerator's backend or dtype.
- **`RuntimeError`** — If vector lengths do not equal `dim` or GPU execution fails.

#### `AndersonAccelerator.solve`

```python
def solve(self, x0, eval_g)
```

Solve a fixed-point problem `x = eval_g(x)` on GPU using Anderson acceleration.

Repeatedly invokes `eval_g` and applies Type-II Anderson acceleration
updates from initial iterate `x0` until `‖g(x) - x‖₂ <= atol + rtol · ‖g(x₀) - x₀‖₂`
or `max_iters` is reached.

**Parameters**

- **`x0`** (*DeviceVec*) — Initial iterate of length `dim` matching this accelerator's backend
  and dtype.
- **`eval_g`** (*callable*) — Python callable `eval_g(x) -> DeviceVec` (or 1D NumPy array)
  evaluating the fixed-point map `g(x)` of length `dim`.

**Returns**

- **`tuple of (DeviceVec, AndersonReport)`** — `(x_star, report)` where `x_star` is the final GPU iterate and
  `report` contains iteration count, residuals, safeguarding fallbacks,
  and restart statistics.

**Raises**

- **`TypeError`** — If `x0` does not match this accelerator's backend or dtype, or if
  `eval_g` returns an incompatible type.
- **`RuntimeError`** — If `eval_g` raises an exception, vector dimensions mismatch, or GPU
  execution fails.

### `class AdmmQpReport`

Diagnostic report for GPU ADMM Quadratic Programming (`AdmmQpSolver.solve`).

Reports termination status (including Farkas primal/dual infeasibility
certificates), ADMM iteration count, adaptive penalty `ρ` updates,
primal/dual KKT residuals, objective value, and solution polishing status
for convex QPs `min ½ xᵀ P x + qᵀ x` subject to `l <= A x <= u` (e.g.,
Model Predictive Control, portfolio optimization, robotics trajectory
optimization, and contact mechanics).

**Attributes**

- **`status`** (*str*) — Termination status: one of `'solved'`, `'solved_inaccurate'`,
  `'primal_infeasible'`, `'dual_infeasible'`, or
  `'max_iters_reached'`.
- **`iterations`** (*int*) — Total ADMM iterations performed.
- **`rho_updates`** (*int*) — Number of adaptive step-size `ρ` updates (and KKT refactorizations)
  performed.
- **`obj_val`** (*float*) — Primal objective value `½ xᵀ P x + qᵀ x` at the returned solution.
- **`prim_res`** (*float*) — Final primal feasibility residual `‖A x - z‖_∞`.
- **`dual_res`** (*float*) — Final dual stationarity residual `‖P x + q + Aᵀ y‖_∞`.
- **`polished`** (*bool*) — `True` if active-set KKT solution polishing succeeded and improved
  accuracy.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `status` | `str` | Termination status (`'solved'`, `'solved_inaccurate'`, `'primal_infeasible'`, `'dual_infeasible'`, or `'max_iters_reached'`). |
| `iterations` | `int` | Total ADMM iterations executed. |
| `rho_updates` | `int` | Number of adaptive penalty `ρ` updates performed. |
| `obj_val` | `float` | Primal objective value `½ xᵀ P x + qᵀ x` at the solution. |
| `prim_res` | `float` | Final primal residual norm `‖A x - z‖_∞`. |
| `dual_res` | `float` | Final dual residual norm `‖P x + q + Aᵀ y‖_∞`. |
| `polished` | `bool` | `True` if active-set KKT polishing succeeded. |

### `class AdmmQpSolver`

Reusable GPU ADMM convex Quadratic Programming (QP) solver (OSQP-style).

Solves sparse convex quadratic programs of the form:

    min_x  ½ xᵀ P x + qᵀ x
    s.t.   l <= A x <= u

where `P` is symmetric positive semidefinite (`n × n` CSR), `A` is
`m × n` CSR, `q ∈ ℝ^n`, and `l, u ∈ (ℝ ∪ {±∞})^m`. Equality
constraints are represented by `l_i == u_i`, and one-sided bounds by
setting `l_i = -inf` or `u_i = +inf`.

Uses Ruiz equilibration, a cached sparse LDLᵀ KKT factorization (reused
across ADMM iterations and parametric updates), adaptive penalty parameter
`ρ`, over-relaxation `α`, Farkas primal/dual infeasibility detection,
optional active-set solution polishing, and warm-starting. Ideal for model
predictive control (MPC), portfolio optimization, and constrained optimal
control where `q`, `l`, and `u` vary across solves.

**Attributes**

- **`num_vars`** (*int*) — Number of decision variables `n`.
- **`num_constraints`** (*int*) — Number of linear constraints `m`.

**References**

Stellato, B., Banjac, G., Goulart, P., Bemporad, A., & Boyd, S. (2020).
"OSQP: an operator splitting solver for quadratic programs." *Mathematical
Programming Computation*, 12(4), 637–672.

Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011).
"Distributed optimization and statistical learning via the alternating
direction method of multipliers." *Foundations and Trends in Machine
Learning*, 3(1), 1–122.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `num_vars` | property | Number of decision variables `n`. |
| `num_constraints` | property | Number of linear constraints `m`. |

#### `AdmmQpSolver.setup`

```python
@staticmethod
def setup(p, q, a, l, u, max_iters=4000, eps_abs=1e-5, eps_rel=1e-5, alpha=1.6, rho=0.1, adaptive_rho=True, check_interval=25, scaling_iters=10, polish=False, ordering="amd")
```

Set up and factorize a reusable GPU ADMM QP solver instance.

Performs Ruiz equilibration, constructs the quasi-definite KKT matrix,
and computes its initial sparse LDLᵀ factorization on GPU. Subsequent
calls to `solve`, `warm_start`, `update_q`, and `update_bounds` reuse
this factorization.

**Parameters**

- **`p`** (*CsrMatrix*) — Symmetric positive semidefinite quadratic cost matrix `P` of
  shape `(n, n)` on GPU (`float32` or `float64`).
- **`q`** (*DeviceVec*) — Linear cost vector `q` of length `n` matching the backend and
  dtype of `p`.
- **`a`** (*CsrMatrix*) — Constraint matrix `A` of shape `(m, n)` matching the backend
  and dtype of `p`.
- **`l`** (*DeviceVec*) — Lower constraint bounds `l` of length `m` (use `-inf` for
  unbounded below).
- **`u`** (*DeviceVec*) — Upper constraint bounds `u` of length `m` (use `+inf` for
  unbounded above).
- **`max_iters`** (*int, default=4000*) — Maximum number of ADMM iterations per `solve` call.
- **`eps_abs`** (*float, default=1e-5*) — Absolute primal and dual residual termination tolerance.
- **`eps_rel`** (*float, default=1e-5*) — Relative primal and dual residual termination tolerance.
- **`alpha`** (*float, default=1.6*) — ADMM over-relaxation parameter `α ∈ (0, 2)`.
- **`rho`** (*float, default=0.1*) — Initial augmented-Lagrangian penalty parameter `ρ > 0`.
- **`adaptive_rho`** (*bool, default=True*) — Whether to adaptively update `ρ` and refactorize the KKT matrix
  when primal and dual residuals become imbalanced.
- **`check_interval`** (*int, default=25*) — Frequency (in ADMM iterations) of termination, infeasibility, and
  adaptive-`ρ` checks.
- **`scaling_iters`** (*int, default=10*) — Number of Ruiz equilibration sweeps (`0` disables scaling).
- **`polish`** (*bool, default=False*) — Whether to attempt active-set KKT polishing after ADMM converges to
  obtain a high-accuracy solution.
- **`ordering`** (*str, default='amd'*) — Fill-reducing permutation for the sparse KKT LDLᵀ factorization:
  `'amd'`, `'colamd'`, `'nd'` (aliases `'nested_dissection'`,
  `'nesteddissection'`), or `'natural'` (alias `'none'`).

**Returns**

- **`AdmmQpSolver`** — Initialized GPU ADMM QP solver ready for `solve`.

**Raises**

- **`ValueError`** — If `ordering` is unrecognized.
- **`TypeError`** — If `p`, `q`, `a`, `l`, and `u` do not share the same GPU backend
  and dtype.
- **`RuntimeError`** — If matrix/vector dimensions are incompatible, `l_i > u_i`, or
  initial KKT factorization fails.

#### `AdmmQpSolver.solve`

```python
def solve(self)
```

Solve the configured convex QP on GPU using ADMM.

Runs ADMM iterations (with optional adaptive-`ρ` refactorizations,
Farkas infeasibility checks, and active-set polishing) starting from
the current solver state (zero initially, or warm-started via
`warm_start` or a previous `solve`).

**Returns**

- **`tuple of (DeviceVec, DeviceVec, DeviceVec, AdmmQpReport)`** — `(x, z, y, report)` where:
  - `x` is the primal decision vector of length `num_vars`,
  - `z` is the constraint slack vector `z ≈ A x` of length
    `num_constraints`,
  - `y` is the dual multiplier vector of length `num_constraints`, and
  - `report` is an `AdmmQpReport` with termination status, objective
    value, residuals, and iteration/polishing diagnostics.

**Raises**

- **`RuntimeError`** — If GPU execution or KKT refactorization fails.

#### `AdmmQpSolver.warm_start`

```python
def warm_start(self, x0=None, y0=None)
```

Warm-start primal `x` and/or dual `y` iterates on GPU before calling `solve`.

Accelerates convergence when solving sequences of closely related QPs
(e.g., receding-horizon MPC or homotopy continuation). Pass `None` to
leave either iterate unchanged.

**Parameters**

- **`x0`** (*DeviceVec, optional*) — Initial primal iterate of length `num_vars` matching the solver's
  backend and dtype.
- **`y0`** (*DeviceVec, optional*) — Initial dual iterate of length `num_constraints` matching the
  solver's backend and dtype.

**Raises**

- **`TypeError`** — If `x0` or `y0` does not match the solver's GPU backend or dtype.
- **`RuntimeError`** — If vector lengths are incompatible or GPU copy fails.

#### `AdmmQpSolver.reset_state`

```python
def reset_state(self)
```

Reset primal `x`, slack `z`, and dual `y` iterates to zero on GPU.

Preserves the Ruiz equilibration scaling and cached sparse KKT LDLᵀ
factorization so subsequent solves start cold without refactorizing.

#### `AdmmQpSolver.update_q`

```python
def update_q(self, new_q)
```

Update the linear objective vector `q` on GPU with zero KKT refactorization.

Applies the existing Ruiz equilibration scaling to `new_q` in place so
parametric QP families sharing `(P, A)` can be re-solved in
microseconds.

**Parameters**

- **`new_q`** (*DeviceVec*) — Replacement linear cost vector of length `num_vars` matching the
  solver's GPU backend and dtype.

**Raises**

- **`TypeError`** — If `new_q` does not match the solver's GPU backend or dtype.
- **`RuntimeError`** — If `len(new_q) != num_vars` or GPU update fails.

#### `AdmmQpSolver.update_bounds`

```python
def update_bounds(self, new_l, new_u)
```

Update the constraint bounds `(l, u)` on GPU.

Replaces both lower and upper constraint bounds without touching `P`
or `A`; triggers KKT refactorization only if constraint types switch
between equality (`l_i == u_i`) and inequality (`l_i < u_i`).

**Parameters**

- **`new_l`** (*DeviceVec*) — Replacement lower bounds of length `num_constraints` matching the
  solver's GPU backend and dtype.
- **`new_u`** (*DeviceVec*) — Replacement upper bounds of length `num_constraints` matching the
  solver's GPU backend and dtype.

**Raises**

- **`TypeError`** — If `new_l` or `new_u` does not match the solver's GPU backend or
  dtype.
- **`RuntimeError`** — If vector lengths do not equal `num_constraints`, `l_i > u_i`, or
  GPU update fails.

## Tensor Cores & Mixed Precision {#tensor-cores-mixed-precision}

### `class TensorCoreCapabilities`

Hardware Tensor Core / cooperative matrix capabilities of a GPU `Context`.

Reports which low-precision matrix multiply-accumulate (MMA) tile formats
are natively accelerated on the active CUDA or WGPU device. Commonly used
to select the fastest supported precision (`'f16'`, `'bf16'`, or `'tf32'`)
before invoking mixed-precision GEMM, SpMM, SDDMM, or iterative refinement.

**Attributes**

- **`f16_f32`** (*bool*) — `True` if FP16 inputs with FP32 accumulation are hardware-accelerated.
- **`bf16_f32`** (*bool*) — `True` if BF16 inputs with FP32 accumulation are hardware-accelerated.
- **`tf32_f32`** (*bool*) — `True` if TF32 inputs with FP32 accumulation are hardware-accelerated.
- **`f16_f16`** (*bool*) — `True` if FP16 inputs with FP16 accumulation are hardware-accelerated.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `f16_f32` | `bool` | `True` if FP16 inputs with FP32 accumulation are hardware-accelerated. |
| `bf16_f32` | `bool` | `True` if BF16 inputs with FP32 accumulation are hardware-accelerated. |
| `tf32_f32` | `bool` | `True` if TF32 inputs with FP32 accumulation are hardware-accelerated. |
| `f16_f16` | `bool` | `True` if FP16 inputs with FP16 accumulation are hardware-accelerated. |

#### `TensorCoreCapabilities.any`

```python
def any(self)
```

Return whether any hardware Tensor Core / cooperative matrix format is available.

**Returns**

- **`bool`** — `True` if at least one of `f16_f32`, `bf16_f32`, `tf32_f32`, or
  `f16_f16` is `True`; otherwise `False`.

### `class RefinementReport`

Convergence report for mixed-precision iterative refinement linear solvers.

Returned alongside the refined solution vector `x` by
`mixed_precision_dense_cholesky_lowp_solve`,
`mixed_precision_dense_lu_lowp_solve`,
`mixed_precision_sparse_cholesky_lowp_solve`, and
`mixed_precision_sparse_lu_lowp_solve` to diagnose accuracy and iteration
count after recovering FP32/FP64 precision from low-precision Tensor Core
factorizations.

**Attributes**

- **`iterations`** (*int*) — Number of outer iterative refinement (or GMRES-IR) steps performed.
- **`residual_norm`** (*float*) — Final absolute residual Euclidean norm `‖b - A x‖₂`.
- **`relative_residual`** (*float*) — Final relative residual `‖b - A x‖₂ / ‖b‖₂`.
- **`converged`** (*bool*) — `True` if the stopping tolerance (`rtol` / `atol`) was met within
  `max_iters`.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `iterations` | `int` | Number of outer iterative refinement steps performed. |
| `residual_norm` | `float` | Final absolute residual Euclidean norm `‖b - A x‖₂`. |
| `relative_residual` | `float` | Final relative residual `‖b - A x‖₂ / ‖b‖₂`. |
| `converged` | `bool` | `True` if convergence tolerance was satisfied within `max_iters`. |

### `tensor_core_capabilities`

```python
libresparse.tensor_core_capabilities(ctx)
```

Query hardware Tensor Core / cooperative matrix capabilities of a GPU `Context`.

Inspects the CUDA architecture or WGPU cooperative-matrix extensions of
`ctx` to determine which low-precision MMA formats (`f16`, `bf16`, `tf32`)
are natively accelerated in hardware.

**Parameters**

- **`ctx`** (*Context*) — Active GPU execution context.

**Returns**

- **`TensorCoreCapabilities`** — Capability flags (`f16_f32`, `bf16_f32`, `tf32_f32`, `f16_f16`).

### `supports_tensor_core`

```python
libresparse.supports_tensor_core(ctx, precision)
```

Check whether `ctx` supports hardware Tensor Core MMA for a given precision.

Queries whether FP32-accumulating hardware matrix multiply-accumulate
instructions are available on `ctx` for `precision`. When `False`, the
mixed-precision kernels (`gemm_mixed`, `csr_spmm_mixed`, `csr_sddmm_mixed`)
still execute via an accurate software-emulated quantized fallback.

**Parameters**

- **`ctx`** (*Context*) — Active GPU execution context.
- **`precision`** (*str*) — Low-precision input format: `'f16'` (aliases `'fp16'`, `'float16'`,
  `'half'`), `'bf16'` (alias `'bfloat16'`), or `'tf32'` (alias
  `'tensorfloat32'`). Case-insensitive.

**Returns**

- **`bool`** — `True` if native hardware Tensor Core MMA is supported for `precision`.

**Raises**

- **`ValueError`** — If `precision` is not one of the supported format strings.

### `gemm_mixed`

```python
libresparse.gemm_mixed(a, b, precision="tf32", trans_a=False, trans_b=False, alpha=1.0, beta=0.0, out=None)
```

Mixed-precision Tensor Core GEMM on `float32` GPU dense matrices.

Computes `C <- α · op(A) @ op(B) + β · C` by casting tiles of `A` and
`B` on the fly to the requested low-precision format (`f16`, `bf16`, or
`tf32`) and accumulating in FP32 using hardware Tensor Cores / cooperative
matrices when available (with a quantized FP32 software fallback otherwise).

**Parameters**

- **`a`** (*DenseMatrix*) — Left input matrix in `float32`. Shape `(m, k)` if `trans_a=False`,
  or `(k, m)` if `trans_a=True`.
- **`b`** (*DenseMatrix*) — Right input matrix in `float32` on the same backend as `a`. Shape
  `(k, n)` if `trans_b=False`, or `(n, k)` if `trans_b=True`.
- **`precision`** (*str, default='tf32'*) — Tile compute precision: `'tf32'` (10-bit mantissa, FP32 range),
  `'bf16'` (7-bit mantissa, FP32 range), or `'f16'` (10-bit mantissa,
  FP16 range). Case-insensitive aliases `'fp16'`, `'float16'`,
  `'half'`, `'bfloat16'`, `'tensorfloat32'` are also accepted.
- **`trans_a`** (*bool, default=False*) — If `True`, transpose `a` before multiplication (`op(A) = Aᵀ`).
- **`trans_b`** (*bool, default=False*) — If `True`, transpose `b` before multiplication (`op(B) = Bᵀ`).
- **`alpha`** (*float, default=1.0*) — Scalar multiplier for `op(A) @ op(B)`.
- **`beta`** (*float, default=0.0*) — Scalar multiplier for the existing entries of `out`.
- **`out`** (*DenseMatrix, optional*) — Optional pre-allocated `float32` output matrix of shape `(m, n)` on
  the same backend. If `None`, a zero-initialized `(m, n)` matrix is
  allocated.

**Returns**

- **`DenseMatrix`** — The `float32` result matrix `C` of shape `(m, n)` (the same
  object as `out` if provided).

**Raises**

- **`ValueError`** — If `precision` is unrecognized.
- **`TypeError`** — If `a`, `b`, or `out` are not `float32` `DenseMatrix` instances on
  the same GPU backend.
- **`RuntimeError`** — If matrix dimensions are incompatible or kernel execution fails.

**References**

Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
iterative refinement solvers." *Proceedings of SC18*, 603–613.

### `csr_spmm_mixed`

```python
libresparse.csr_spmm_mixed(a, b, precision="tf32", trans_a=False, alpha=1.0, beta=0.0, out=None)
```

Mixed-precision Tensor Core CSR SpMM on `float32` GPU matrices.

Computes `C <- α · op(A) @ B + β · C` for a sparse `CsrMatrix` `A` and
dense `DenseMatrix` `B`, quantizing tiles to `precision` (`f16`, `bf16`,
or `tf32`) with FP32 accumulation on Tensor Cores / cooperative matrices
when supported (falling back to quantized FP32 emulation otherwise).

**Parameters**

- **`a`** (*CsrMatrix*) — Sparse input matrix in `float32`. Shape `(m, k)` if
  `trans_a=False`, or `(k, m)` if `trans_a=True`.
- **`b`** (*DenseMatrix*) — Dense right-hand matrix in `float32` of shape `(k, n)` on the same
  backend as `a`.
- **`precision`** (*str, default='tf32'*) — Tile compute precision: `'tf32'`, `'bf16'`, or `'f16'`
  (case-insensitive aliases `'fp16'`, `'float16'`, `'half'`,
  `'bfloat16'`, `'tensorfloat32'` accepted).
- **`trans_a`** (*bool, default=False*) — If `True`, multiply by `Aᵀ` instead of `A`.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier for `op(A) @ B`.
- **`beta`** (*float, default=0.0*) — Scalar multiplier for existing entries in `out`.
- **`out`** (*DenseMatrix, optional*) — Optional pre-allocated `float32` output matrix of shape `(m, n)` on
  the same backend. If `None`, a zero-initialized matrix is allocated.

**Returns**

- **`DenseMatrix`** — The `float32` result matrix `C` of shape `(m, n)` (the same
  object as `out` if provided).

**Raises**

- **`ValueError`** — If `precision` is unrecognized.
- **`TypeError`** — If `a`, `b`, or `out` are not `float32` matrices on the same GPU
  backend.
- **`RuntimeError`** — If dimensions are incompatible or GPU kernel execution fails.

### `csr_sddmm_mixed`

```python
libresparse.csr_sddmm_mixed(a, b, c, precision="tf32", trans_a=False, trans_b=False, alpha=1.0, beta=0.0)
```

In-place mixed-precision Tensor Core CSR SDDMM on `float32` GPU matrices.

Computes the Sampled Dense-Dense Matrix Multiplication
`C <- α · (op(A) @ op(B)) ⊙ pattern(C) + β · C` in place on the nonzero
sparsity pattern of `c`, casting dense factor tiles to `precision`
(`f16`, `bf16`, or `tf32`) with FP32 accumulation. Commonly used in graph
neural networks (GNN attention), sparse transformers, and collaborative
filtering.

**Parameters**

- **`a`** (*DenseMatrix*) — Left dense factor in `float32`. Shape `(m, k)` if `trans_a=False`,
  or `(k, m)` if `trans_a=True`.
- **`b`** (*DenseMatrix*) — Right dense factor in `float32` on the same backend as `a`. Shape
  `(k, n)` if `trans_b=False`, or `(n, k)` if `trans_b=True`.
- **`c`** (*CsrMatrix*) — Target sparse matrix in `float32` of shape `(m, n)` on the same
  backend, updated in place on its existing sparsity pattern.
- **`precision`** (*str, default='tf32'*) — Tile compute precision: `'tf32'`, `'bf16'`, or `'f16'`
  (case-insensitive aliases accepted).
- **`trans_a`** (*bool, default=False*) — If `True`, transpose `a` (`op(A) = Aᵀ`).
- **`trans_b`** (*bool, default=False*) — If `True`, transpose `b` (`op(B) = Bᵀ`).
- **`alpha`** (*float, default=1.0*) — Scalar multiplier for the sampled product.
- **`beta`** (*float, default=0.0*) — Scalar multiplier for the prior values of `c`.

**Returns**

- **`None`** — Updates `c` in place on the GPU.

**Raises**

- **`ValueError`** — If `precision` is unrecognized.
- **`TypeError`** — If `a`, `b`, and `c` are not `float32` matrices on the same backend.
- **`RuntimeError`** — If matrix dimensions are incompatible or GPU execution fails.

### `mixed_precision_dense_cholesky_lowp_solve`

```python
libresparse.mixed_precision_dense_cholesky_lowp_solve(a, b, precision="tf32", strategy="gmres_ir", equilibrate=True, max_iters=None, gmres_restart=20, rtol=None, atol=0.0)
```

Solve dense SPD `A x = b` via low-precision Tensor Core Cholesky + iterative refinement.

Factorizes `A` (optionally diagonally equilibrated) in low precision
(`f16`, `bf16`, or `tf32`) using Tensor Core mixed-precision GEMM trailing
updates, then recovers full working precision (`float32` or `float64`)
via GMRES-based iterative refinement (GMRES-IR, Carson & Higham 2018;
Haidar et al. 2018) or classical iterative refinement.

**Parameters**

- **`a`** (*DenseMatrix*) — Square `n × n` symmetric positive definite GPU matrix in `float32`
  or `float64`.
- **`b`** (*DeviceVec*) — Right-hand side GPU vector of length `n` matching `a`'s backend and
  dtype.
- **`precision`** (*str, default='tf32'*) — Low-precision factorization arithmetic: `'tf32'`, `'bf16'`, or
  `'f16'` (case-insensitive aliases accepted).
- **`strategy`** (*str, default='gmres_ir'*) — Iterative refinement algorithm: `'gmres_ir'` (aliases `'gmres-ir'`,
  `'gmres'`; handles much higher condition numbers `κ(A)`) or
  `'classical'` (alias `'ir'`).
- **`equilibrate`** (*bool, default=True*) — If `True`, apply symmetric diagonal equilibration `D A D` before
  low-precision casting to prevent FP16 overflow/underflow.
- **`max_iters`** (*int, optional*) — Maximum number of outer iterative refinement iterations. If `None`,
  uses the precision-appropriate default.
- **`gmres_restart`** (*int, default=20*) — Inner GMRES restart dimension when `strategy='gmres_ir'` (clamped to
  `>= 1`).
- **`rtol`** (*float, optional*) — Target relative residual tolerance `‖b - A x‖₂ / ‖b‖₂`. If `None`,
  defaults near working-precision unit roundoff.
- **`atol`** (*float, default=0.0*) — Absolute residual tolerance `‖b - A x‖₂`.

**Returns**

- **`tuple[DeviceVec, RefinementReport]`** — Refined solution vector `x` (same backend and dtype as `a`) and
  convergence diagnostics `RefinementReport`.

**Raises**

- **`ValueError`** — If `precision` or `strategy` is unrecognized.
- **`TypeError`** — If `a` and `b` have mismatched backends or dtypes.
- **`RuntimeError`** — If `a` is non-square, not SPD, or GPU factorization/refinement fails.

**References**

Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
iterative refinement solvers." *Proceedings of SC18*, 603–613.

Carson, E., & Higham, N. J. (2018). "Accelerating the solution of linear
systems by iterative refinement in three precisions." *SIAM Journal on
Scientific Computing*, 40(2), A817–A847.

### `mixed_precision_dense_lu_lowp_solve`

```python
libresparse.mixed_precision_dense_lu_lowp_solve(a, b, precision="tf32", strategy="gmres_ir", equilibrate=True, max_iters=None, gmres_restart=20, rtol=None, atol=0.0)
```

Solve general dense `A x = b` via low-precision Tensor Core LU + iterative refinement.

Computes an LU factorization with partial pivoting in low precision
(`f16`, `bf16`, or `tf32`) accelerated by Tensor Core mixed-precision GEMM
Schur-complement updates, then refines the solution to full `float32` or
`float64` accuracy via GMRES-IR (Carson & Higham 2018; Haidar et al.
2018) or classical iterative refinement.

**Parameters**

- **`a`** (*DenseMatrix*) — General square `n × n` nonsingular GPU matrix in `float32` or
  `float64`.
- **`b`** (*DeviceVec*) — Right-hand side GPU vector of length `n` matching `a`'s backend and
  dtype.
- **`precision`** (*str, default='tf32'*) — Low-precision factorization arithmetic: `'tf32'`, `'bf16'`, or
  `'f16'` (case-insensitive aliases accepted).
- **`strategy`** (*str, default='gmres_ir'*) — Iterative refinement algorithm: `'gmres_ir'` (aliases `'gmres-ir'`,
  `'gmres'`) or `'classical'` (alias `'ir'`).
- **`equilibrate`** (*bool, default=True*) — If `True`, apply row/column equilibration before low-precision casting
  to keep entries within FP16/BF16 dynamic range.
- **`max_iters`** (*int, optional*) — Maximum number of outer iterative refinement iterations (defaults
  automatically when `None`).
- **`gmres_restart`** (*int, default=20*) — Inner GMRES restart dimension when `strategy='gmres_ir'` (clamped to
  `>= 1`).
- **`rtol`** (*float, optional*) — Target relative residual tolerance `‖b - A x‖₂ / ‖b‖₂` (defaults near
  working-precision machine epsilon when `None`).
- **`atol`** (*float, default=0.0*) — Absolute residual tolerance `‖b - A x‖₂`.

**Returns**

- **`tuple[DeviceVec, RefinementReport]`** — Refined solution vector `x` (same backend and dtype as `a`) and
  convergence diagnostics `RefinementReport`.

**Raises**

- **`ValueError`** — If `precision` or `strategy` is unrecognized.
- **`TypeError`** — If `a` and `b` have mismatched backends or dtypes.
- **`RuntimeError`** — If `a` is non-square, singular, or GPU factorization/refinement fails.

**References**

Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
iterative refinement solvers." *Proceedings of SC18*, 603–613.

Carson, E., & Higham, N. J. (2018). "Accelerating the solution of linear
systems by iterative refinement in three precisions." *SIAM Journal on
Scientific Computing*, 40(2), A817–A847.

### `mixed_precision_sparse_cholesky_lowp_solve`

```python
libresparse.mixed_precision_sparse_cholesky_lowp_solve(a, b, precision="tf32", ordering="amd", strategy="gmres_ir", equilibrate=True, max_iters=None, gmres_restart=20, rtol=None, atol=0.0, solver=None)
```

Solve a sparse SPD linear system `A x = b` via low-precision Tensor Core
supernodal Cholesky factorization and iterative refinement on GPU.

Factors a sparse symmetric positive definite CSR matrix `a` using
low-precision (`fp16`, `bf16`, or `tf32`) Tensor Core frontal-matrix
updates inside supernodal Cholesky, then refines the solution to full
working precision (`float32` or `float64`) via GMRES-IR or classical
iterative refinement. Useful for accelerating large 3D PDE and FEM SPD
solves where dense frontal-matrix GEMMs dominate runtime.

**Parameters**

- **`a`** (*CsrMatrix*) — Square `n × n` sparse SPD CSR matrix on GPU (`float32` or
  `float64`).
- **`b`** (*DeviceVec*) — Right-hand-side GPU vector of length `n` matching the backend and
  dtype of `a`.
- **`precision`** (*str, default='tf32'*) — Low-precision arithmetic for frontal-matrix Tensor Core GEMMs:
  `'tf32'` (alias `'tensorfloat32'`), `'bf16'` (alias
  `'bfloat16'`), or `'f16'` (aliases `'fp16'`, `'float16'`,
  `'half'`).
- **`ordering`** (*str, default='amd'*) — Fill-reducing permutation used when `solver` is `None`: `'amd'`,
  `'colamd'`, `'nd'` (aliases `'nested_dissection'`,
  `'nesteddissection'`), or `'natural'` (alias `'none'`).
- **`strategy`** (*str, default='gmres_ir'*) — Refinement algorithm: `'gmres_ir'` (aliases `'gmres-ir'`,
  `'gmres'`) or `'classical'` (alias `'ir'`).
- **`equilibrate`** (*bool, default=True*) — Whether to apply diagonal scaling before low-precision factorization to
  guard against overflow/underflow in reduced precision.
- **`max_iters`** (*int, optional*) — Maximum number of outer iterative-refinement sweeps (default selected
  from working precision).
- **`gmres_restart`** (*int, default=20*) — Inner GMRES restart dimension when `strategy='gmres_ir'`.
- **`rtol`** (*float, optional*) — Target relative residual tolerance `‖b - A x‖₂ / ‖b‖₂` (default
  selected from working precision).
- **`atol`** (*float, default=0.0*) — Target absolute residual tolerance `‖b - A x‖₂`.
- **`solver`** (*SparseCholesky, optional*) — Optional pre-analyzed `float32` `SparseCholesky` solver on the same
  GPU backend. When supplied, its symbolic analysis is reused instead of
  recomputing the fill-reducing ordering and elimination tree.

**Returns**

- **`tuple of (DeviceVec, RefinementReport)`** — `(x, report)` where `x` is the refined GPU solution vector of length
  `n` and `report` contains convergence and residual diagnostics.

**Raises**

- **`ValueError`** — If `precision`, `ordering`, or `strategy` is unrecognized.
- **`TypeError`** — If `a` and `b` have mismatched backends or dtypes, or if `solver` is
  not a `float32` `SparseCholesky` on the same backend.
- **`RuntimeError`** — If `a` is non-square, not positive definite, or GPU factorization /
  refinement fails.

**References**

Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
iterative refinement solvers." *Proceedings of SC18*, 603–613.

Carson, E., & Higham, N. J. (2018). "Accelerating the solution of linear
systems by iterative refinement in three precisions." *SIAM Journal on
Scientific Computing*, 40(2), A817–A847.

### `mixed_precision_sparse_lu_lowp_solve`

```python
libresparse.mixed_precision_sparse_lu_lowp_solve(a, b, precision="tf32", ordering="colamd", strategy="gmres_ir", equilibrate=True, max_iters=None, gmres_restart=20, rtol=None, atol=0.0, solver=None)
```

Solve a general non-symmetric sparse linear system `A x = b` via
low-precision Tensor Core supernodal LU factorization and iterative
refinement on GPU.

Factors a general non-symmetric sparse CSR matrix `a` using low-precision
(`fp16`, `bf16`, or `tf32`) Tensor Core frontal-matrix updates inside
supernodal LU, then recovers full working-precision accuracy (`float32`
or `float64`) via GMRES-IR or classical iterative refinement. Useful for
accelerating non-symmetric PDE, CFD, and circuit-simulation linear solves.

**Parameters**

- **`a`** (*CsrMatrix*) — Square `n × n` general sparse CSR matrix on GPU (`float32` or
  `float64`).
- **`b`** (*DeviceVec*) — Right-hand-side GPU vector of length `n` matching the backend and
  dtype of `a`.
- **`precision`** (*str, default='tf32'*) — Low-precision arithmetic for frontal-matrix Tensor Core GEMMs:
  `'tf32'` (alias `'tensorfloat32'`), `'bf16'` (alias
  `'bfloat16'`), or `'f16'` (aliases `'fp16'`, `'float16'`,
  `'half'`).
- **`ordering`** (*str, default='colamd'*) — Column fill-reducing permutation used when `solver` is `None`:
  `'colamd'`, `'amd'`, `'nd'` (aliases `'nested_dissection'`,
  `'nesteddissection'`), or `'natural'` (alias `'none'`).
- **`strategy`** (*str, default='gmres_ir'*) — Refinement algorithm: `'gmres_ir'` (aliases `'gmres-ir'`,
  `'gmres'`) or `'classical'` (alias `'ir'`).
- **`equilibrate`** (*bool, default=True*) — Whether to apply row/column equilibration before low-precision
  factorization to guard against overflow/underflow in reduced precision.
- **`max_iters`** (*int, optional*) — Maximum number of outer iterative-refinement sweeps (default selected
  from working precision).
- **`gmres_restart`** (*int, default=20*) — Inner GMRES restart dimension when `strategy='gmres_ir'`.
- **`rtol`** (*float, optional*) — Target relative residual tolerance `‖b - A x‖₂ / ‖b‖₂` (default
  selected from working precision).
- **`atol`** (*float, default=0.0*) — Target absolute residual tolerance `‖b - A x‖₂`.
- **`solver`** (*SparseLu, optional*) — Optional pre-analyzed `float32` `SparseLu` solver on the same GPU
  backend. When supplied, its symbolic analysis is reused instead of
  recomputing the ordering and elimination structure.

**Returns**

- **`tuple of (DeviceVec, RefinementReport)`** — `(x, report)` where `x` is the refined GPU solution vector of length
  `n` and `report` contains convergence and residual diagnostics.

**Raises**

- **`ValueError`** — If `precision`, `ordering`, or `strategy` is unrecognized.
- **`TypeError`** — If `a` and `b` have mismatched backends or dtypes, or if `solver` is
  not a `float32` `SparseLu` on the same backend.
- **`RuntimeError`** — If `a` is non-square, singular, or GPU factorization / refinement
  fails.

**References**

Haidar, A., Tomov, S., Dongarra, J., & Higham, N. J. (2018). "Harnessing
GPU Tensor Cores for fast FP16 arithmetic to speed up mixed-precision
iterative refinement solvers." *Proceedings of SC18*, 603–613.

Carson, E., & Higham, N. J. (2018). "Accelerating the solution of linear
systems by iterative refinement in three precisions." *SIAM Journal on
Scientific Computing*, 40(2), A817–A847.

## Multi-GPU & Distributed Linear Algebra {#multi-gpu-distributed-linear-algebra}

### `cuda_device_count`

```python
libresparse.cuda_device_count()
```

Return the number of visible CUDA GPUs on this host.

Useful for discovering available NVIDIA GPUs before constructing a
`MultiGpuContext` via `MultiGpuContext.from_cuda_ordinals` or
`MultiGpuContext.all_cuda_gpus`.

**Returns**

- **`int`** — Number of CUDA devices visible to the process, or `0` if `libresparse`
  was compiled without CUDA support.

**Raises**

- **`RuntimeError`** — If the CUDA driver query fails at runtime.

### `cuda_peer_matrix`

```python
libresparse.cuda_peer_matrix()
```

Return the `n × n` CUDA peer-to-peer (NVLink / PCIe P2P) accessibility matrix.

Entry `matrix[i][j]` is `True` if CUDA device `i` can directly access
memory on CUDA device `j` over NVLink or PCIe peer-to-peer transfers,
which enables the zero-host-staging P2P communication fast path inside
`MultiGpuContext`.

**Returns**

- **`list[list[bool]]`** — Boolean `n × n` peer accessibility matrix where `n = cuda_device_count()`,
  or an empty list if `libresparse` was compiled without CUDA support.

**Raises**

- **`RuntimeError`** — If querying CUDA peer capabilities fails at runtime.

### `mpi_is_available`

```python
libresparse.mpi_is_available()
```

Check whether a system MPI runtime (`libmpi.so`) can be dynamically loaded.

**Returns**

- **`bool`** — `True` if `libmpi.so` is discoverable and loadable at runtime; `False`
  otherwise.

### `class MultiGpuContext`

Single-node multi-GPU execution context for distributed sparse linear algebra.

Manages `P >= 1` GPU devices and an in-process SPMD communicator with an
automatic CUDA NVLink / PCIe peer-to-peer (P2P) fast path whenever multiple
distinct CUDA GPUs support direct peer memory access.

Commonly used to construct and run Nested Dissection multi-GPU direct
solvers (`MultiGpuSparseCholesky`, `MultiGpuSparseLdlt`, `MultiGpuSparseLu`),
1D row-partitioned sparse matrix operations (`mg_csr_spmv`, `mg_csr_spmm`),
and distributed preconditioned Krylov solvers (`mg_pcg_solve`,
`mg_gmres_solve`, `mg_bicgstab_solve`).

**Attributes**

- **`num_devices`** (*int*) — Number of logical GPU ranks `P` in this context.
- **`backend`** (*str*) — Active GPU backend: `'cuda'`, `'hip'`, `'metal-native'`,
  `'metal'`, `'wgpu-spirv'`, or `'wgpu'`.
- **`supports_f64`** (*bool*) — `True` if native double-precision (`float64`) kernels are supported.
- **`cuda_p2p_enabled`** (*bool*) — `True` if direct CUDA NVLink / PCIe peer-to-peer transfers are enabled
  between participating GPUs.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `num_devices` | property | Number of logical GPU ranks `P` managed by this context. |
| `backend` | property | Name of the active GPU backend. |
| `supports_f64` | property | Whether double-precision (`float64`) operations are supported on this context. |
| `cuda_p2p_enabled` | property | Whether direct CUDA NVLink / PCIe peer-to-peer memory transfers are active. |

#### `MultiGpuContext.from_cuda_ordinals`

```python
@staticmethod
def from_cuda_ordinals(ordinals)
```

Create a CUDA multi-GPU context over explicit CUDA device ordinals.

Enables NVLink / PCIe peer-to-peer access automatically between pairs
of distinct GPUs that support P2P. Repeating an ordinal (e.g.,
`[0, 0]`) creates multiple logical ranks on the same physical GPU for
testing or oversubscription.

**Parameters**

- **`ordinals`** (*Sequence[int]*) — Non-empty list of 0-based CUDA device ordinals (e.g., `[0, 1]`).

**Returns**

- **`MultiGpuContext`** — Initialized CUDA multi-GPU context.

**Raises**

- **`RuntimeError`** — If `libresparse` was compiled without CUDA support, if `ordinals`
  is empty or out of range, or if CUDA initialization fails.

#### `MultiGpuContext.all_cuda_gpus`

```python
@staticmethod
def all_cuda_gpus()
```

Create a CUDA multi-GPU context spanning all visible NVIDIA GPUs.

Equivalent to `MultiGpuContext.from_cuda_ordinals(list(range(cuda_device_count())))`.

**Returns**

- **`MultiGpuContext`** — Initialized CUDA context covering all visible GPUs.

**Raises**

- **`RuntimeError`** — If `libresparse` was compiled without CUDA support or no CUDA
  devices are available.

#### `MultiGpuContext.from_hip_ordinals`

```python
@staticmethod
def from_hip_ordinals(ordinals)
```

Create an AMD HIP / ROCm multi-GPU context over explicit HIP device ordinals.

**Parameters**

- **`ordinals`** (*Sequence[int]*) — Non-empty list of 0-based AMD HIP device ordinals (e.g., `[0, 1]`).

**Returns**

- **`MultiGpuContext`** — Initialized HIP multi-GPU context.

**Raises**

- **`RuntimeError`** — If `libresparse` was compiled without HIP/ROCm support or device
  initialization fails.

#### `MultiGpuContext.from_metal`

```python
@staticmethod
def from_metal(num_devices)
```

Create an Apple Metal multi-rank context with `num_devices` ranks.

Uses native Apple Metal (`metal-native`) on Apple platforms when compiled in,
otherwise falls back to WGPU Metal (`metal` / `wgpu-msl`).

**Parameters**

- **`num_devices`** (*int*) — Number of logical Metal ranks `P >= 1`.

#### `MultiGpuContext.from_wgpu`

```python
@staticmethod
def from_wgpu(num_devices)
```

Create a WGPU multi-rank context with `num_devices` ranks on `DefaultDevice`.

Useful for portable Vulkan / Metal / DX12 multi-rank domain
decomposition or testing multi-GPU algorithms on single-GPU hosts.

**Parameters**

- **`num_devices`** (*int*) — Number of logical WGPU ranks `P >= 1`.

**Returns**

- **`MultiGpuContext`** — Initialized WGPU multi-rank context.

**Raises**

- **`RuntimeError`** — If `libresparse` was compiled without WGPU support or device
  initialization fails.

#### `MultiGpuContext.auto`

```python
@staticmethod
def auto(num_devices = 2)
```

Automatically create a multi-GPU context using the best available backend.

Prefers CUDA, then AMD HIP/ROCm, then native Apple Metal, falling back
to WGPU (Vulkan SPIR-V / Metal MSL / WebGPU WGSL).

**Parameters**

- **`num_devices`** (*int, default=2*) — Number of logical GPU ranks `P >= 1`.

**Returns**

- **`MultiGpuContext`** — Initialized multi-GPU context.

**Raises**

- **`ValueError`** — If `num_devices == 0`.
- **`RuntimeError`** — If no supported GPU backend is available or initialization fails.

### `class MultiGpuSparseCholesky`

Multi-GPU multifrontal sparse Cholesky direct solver (`cuDSS MG` parity).

Solves large symmetric positive definite (SPD) sparse linear systems
`A X = B` across all GPUs in a `MultiGpuContext` using non-overlapping
Nested Dissection / Schur-complement domain decomposition: interior
subdomain blocks are factored concurrently on independent GPUs while the
global separator Schur complement is assembled and factored across devices.

Commonly used for 3D finite-element elasticity, structural mechanics,
thermal/diffusion PDEs, and SPD Hessian systems that exceed single-GPU
memory or benefit from multi-GPU factorization throughput. The symbolic
analysis (`analyze`) can be reused across many numerical `factorize` calls
with the same sparsity pattern.

**Attributes**

- **`dim`** (*int*) — Matrix dimension `n` (for an `n × n` system).
- **`dtype`** (*str*) — Factorization scalar dtype: `'float32'` or `'float64'`.
- **`separator_size`** (*int*) — Number of global Nested Dissection interface (separator) DOFs.

**References**

Smith, B., Bjørstad, P., & Gropp, W. (1996). *Domain Decomposition:
Parallel Multilevel Methods for Elliptic Partial Differential Equations*.
Cambridge University Press.

Toselli, A., & Widlund, O. (2005). *Domain Decomposition Methods —
Algorithms and Theory*. Springer.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `dim` | property | Matrix dimension `n` of the `n × n` SPD system. |
| `dtype` | property | Scalar data type of the factorization. |
| `separator_size` | property | Number of global Nested Dissection separator (interface) DOFs. |

#### `MultiGpuSparseCholesky.analyze`

```python
@staticmethod
def analyze(ctx, a, ordering = "amd", dtype = None)
```

Perform multi-GPU Nested Dissection symbolic analysis for an SPD matrix.

Partitions the adjacency graph of `a` across the ranks of `ctx` into
interior subdomains and a global separator, computes local fill-reducing
orderings, and allocates distributed factor structures. Only the sparsity
pattern of `a` is inspected during `analyze`.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context defining the participating devices.
- **`a`** (*scipy.sparse.spmatrix or sparray*) — Square `n × n` symmetric positive definite SciPy sparse matrix
  (converted via `a.tocsr()` with sorted indices).
- **`ordering`** (*str, default='amd'*) — Subdomain fill-reducing ordering: `'amd'`, `'colamd'`,
  `'nd'` (aliases `'nested_dissection'`, `'nesteddissection'`),
  or `'natural'` (alias `'none'`).
- **`dtype`** (*str, optional*) — Target scalar precision (`'float32'`/`'f32'` or
  `'float64'`/`'f64'`). If `None`, inferred from `a.data`
  (using `float64` when supported by `ctx`, else `float32`).

**Returns**

- **`MultiGpuSparseCholesky`** — Symbolically analyzed solver ready for `factorize`.

**Raises**

- **`ValueError`** — If `a` is not square, `ordering` is unknown, or `dtype` is invalid.
- **`RuntimeError`** — If `float64` is requested on a backend without FP64 support, or
  if symbolic analysis fails.

#### `MultiGpuSparseCholesky.factorize`

```python
def factorize(self, ctx, a_or_values)
```

Numerically factorize (or refactorize) the SPD matrix across all GPUs.

Reuses the symbolic Nested Dissection tree from `analyze`, performing
parallel local Cholesky factorizations on each subdomain GPU followed by
distributed Schur-complement assembly and factorization on the separator.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context matching the backend used in `analyze`.
- **`a_or_values`** (*scipy.sparse.spmatrix or sparray or numpy.ndarray*) — Either a SciPy sparse matrix with the same sparsity pattern as passed
  to `analyze` (converted via `tocsr()` with sorted indices), or a 1D
  NumPy array of CSR nonzero values matching the sorted CSR pattern.

**Returns**

- **`None`** — Stores the distributed Cholesky factors internally for `solve`.

**Raises**

- **`ValueError`** — If `ctx` has a different GPU backend than the solver.
- **`RuntimeError`** — If the matrix is not symmetric positive definite (non-positive pivot)
  or if GPU factorization fails.

#### `MultiGpuSparseCholesky.solve`

```python
def solve(self, ctx, b)
```

Solve `A X = B` across all GPUs using the distributed Cholesky factors.

Performs parallel local forward solves on each subdomain GPU, gathers
and solves the separator Schur-complement system, and scatters back to
execute parallel local backward solves. Supports both single right-hand
side vectors `(n,)` and multi-RHS dense matrices `(n, nrhs)`.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context matching this solver's backend.
- **`b`** (*numpy.ndarray*) — Right-hand side 1D array of shape `(n,)` or 2D array of shape
  `(n, nrhs)` (automatically cast to the solver's `dtype`).

**Returns**

- **`numpy.ndarray`** — Solution vector of shape `(n,)` or matrix of shape `(n, nrhs)`
  matching `b`'s dimensionality and the solver's `dtype`.

**Raises**

- **`ValueError`** — If `b` is not 1D or 2D, or `ctx` does not match the solver backend.
- **`RuntimeError`** — If `factorize` has not been called, `b` has wrong row dimension, or
  GPU execution fails.

### `class MultiGpuSparseLdlt`

Multi-GPU symmetric indefinite sparse `L D Lᵀ` direct solver with exact inertia.

Factorizes large symmetric indefinite sparse matrices `P A Pᵀ = L D Lᵀ`
(with 1×1 and 2×2 Bunch–Kaufman pivots in `D`) across all GPUs in a
`MultiGpuContext` using Nested Dissection domain decomposition, and reports
the exact global Sylvester inertia `(positive, negative, zero)` summed
across subdomains and the separator Schur complement.

Commonly used for KKT / saddle-point systems in interior-point optimization,
incompressible Stokes/Navier–Stokes mixed finite elements, shifted
Helmholtz/eigenvalue problems, and structural buckling analysis.

**Attributes**

- **`inertia`** (*tuple[int, int, int]*) — Global Sylvester inertia `(n_pos, n_neg, n_zero)` from the last
  `factorize` call.
- **`dim`** (*int*) — Matrix dimension `n`.
- **`dtype`** (*str*) — Factorization scalar dtype: `'float32'` or `'float64'`.
- **`separator_size`** (*int*) — Number of global Nested Dissection separator (interface) DOFs.

**References**

Smith, B., Bjørstad, P., & Gropp, W. (1996). *Domain Decomposition:
Parallel Multilevel Methods for Elliptic Partial Differential Equations*.
Cambridge University Press.

Toselli, A., & Widlund, O. (2005). *Domain Decomposition Methods —
Algorithms and Theory*. Springer.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `inertia` | property | Global Sylvester inertia `(positive, negative, zero)` from the last `factorize` call. |
| `dim` | property | Matrix order `n` (number of rows and columns). |
| `dtype` | property | Working scalar precision (`'float32'` or `'float64'`). |
| `separator_size` | property | Number of degrees of freedom in the top-level Nested Dissection Schur separator. |

#### `MultiGpuSparseLdlt.analyze`

```python
@staticmethod
def analyze(ctx, a, ordering = "amd", pivot_threshold = 0.01, static_reg = 0.0, dtype = None)
```

Perform multi-GPU Nested Dissection symbolic analysis for a symmetric indefinite matrix.

Computes the distributed elimination hierarchy and local fill-reducing
orderings from the sparsity pattern of `a`. The resulting symbolic
structure can be reused across repeated `factorize` calls with updated
numeric values (e.g., interior-point KKT iterations).

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context defining participating devices.
- **`a`** (*scipy.sparse.spmatrix or sparray*) — Square `n × n` symmetric SciPy sparse matrix (converted via
  `a.tocsr()` with sorted indices).
- **`ordering`** (*str, default='amd'*) — Subdomain fill-reducing ordering: `'amd'`, `'colamd'`,
  `'nd'` (alias `'nested_dissection'`), or `'natural'` (alias
  `'none'`).
- **`pivot_threshold`** (*float, default=0.01*) — Bunch–Kaufman threshold pivoting parameter `u ∈ (0, 0.5]` trading
  numerical stability against fill-in.
- **`static_reg`** (*float, default=0.0*) — Optional static diagonal regularization added to near-zero pivots
  (useful for rank-deficient KKT systems).
- **`dtype`** (*str, optional*) — Target scalar precision (`'float32'`/`'f32'` or
  `'float64'`/`'f64'`). If `None`, inferred from `a.data` and
  `ctx.supports_f64`.

**Returns**

- **`MultiGpuSparseLdlt`** — Symbolically analyzed symmetric indefinite solver ready for
  `factorize`.

**Raises**

- **`ValueError`** — If `a` is not square, `ordering` is unknown, or `dtype` is invalid.
- **`RuntimeError`** — If `float64` is requested on a backend without FP64 support, or
  if symbolic analysis fails.

#### `MultiGpuSparseLdlt.factorize`

```python
def factorize(self, ctx, a_or_values)
```

Numerically factorize (or refactorize) the symmetric indefinite matrix across GPUs.

Computes the distributed `P A Pᵀ = L D Lᵀ` factorization with
Bunch–Kaufman 1×1 / 2×2 pivoting on subdomain interiors and the Schur
complement separator, and returns the exact global Sylvester inertia.
May be called repeatedly with updated numeric values that share the
analyzed sparsity pattern.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU context matching the backend used in `analyze`.
- **`a_or_values`** (*scipy.sparse.spmatrix, sparray, or numpy.ndarray*) — Either a SciPy sparse matrix with the same sorted CSR pattern as
  passed to `analyze`, or a 1D NumPy array of CSR nonzero values.

**Returns**

- **`tuple of (int, int, int)`** — Exact global Sylvester inertia `(positive, negative, zero)`
  eigenvalue counts of `A`.

**Raises**

- **`ValueError`** — If `ctx` backend does not match the solver backend or value array
  extraction fails.
- **`RuntimeError`** — If numeric factorization fails on GPU.

#### `MultiGpuSparseLdlt.solve`

```python
def solve(self, ctx, b)
```

Solve `A X = B` for a single RHS vector or multiple RHS columns across GPUs.

Applies the distributed forward/diagonal/backward substitutions using
the cached `L D Lᵀ` factorization from the most recent `factorize`
call.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU context matching the solver backend.
- **`b`** (*numpy.ndarray*) — Right-hand side as a 1D array of shape `(n,)` or 2D array of
  shape `(n, nrhs)` (cast to the solver's working dtype).

**Returns**

- **`numpy.ndarray`** — Solution vector of shape `(n,)` or matrix of shape `(n, nrhs)`
  in the solver's working dtype.

**Raises**

- **`ValueError`** — If `b` is not 1D or 2D, or if `ctx` backend does not match the
  solver backend.
- **`RuntimeError`** — If `factorize` has not been called, dimensions do not match `dim`,
  or GPU solve fails.

### `class MultiGpuSparseLu`

Multi-GPU direct sparse LU solver for general non-symmetric linear systems.

Solves `A X = B` and `Aᵀ X = B` for general non-symmetric sparse
matrices `A` distributed across multiple GPUs using Nested Dissection
domain decomposition on the symmetrized graph `|A| + |Aᵀ|`, global
Hopcroft–Karp maximum-cardinality matching (to place large nonzeros onto
the diagonal), parallel subdomain sparse LU factorizations, and a
dense/batched Schur complement solve on the top-level separator.

Workflow: call `MultiGpuSparseLu.analyze` once for a sparsity pattern,
then `factorize` for each numeric matrix sharing that pattern, and `solve`
for one or more right-hand sides (with `trans='N'` or `trans='T'`).

**Attributes**

- **`dim`** (*int*) — Matrix order `n` (number of rows and columns).
- **`dtype`** (*str*) — Working scalar precision (`'float32'` or `'float64'`).
- **`separator_size`** (*int*) — Number of degrees of freedom in the top-level Nested Dissection Schur
  separator.

**References**

Smith, B., Bjørstad, P., & Gropp, W. (1996). *Domain Decomposition:
Parallel Multilevel Methods for Elliptic Partial Differential Equations*.
Cambridge University Press.

Toselli, A., & Widlund, O. (2005). *Domain Decomposition Methods —
Algorithms and Theory*. Springer.

**Properties & Attributes**

| Attribute | Type / Kind | Description |
| --- | --- | --- |
| `dim` | property | Matrix order `n` (number of rows and columns). |
| `dtype` | property | Working scalar precision (`'float32'` or `'float64'`). |
| `separator_size` | property | Number of degrees of freedom in the top-level Nested Dissection Schur separator. |

#### `MultiGpuSparseLu.analyze`

```python
@staticmethod
def analyze(ctx, a, ordering = "amd", use_matching = True, pivot_perturbation = 0.0, dtype = None)
```

Perform multi-GPU Nested Dissection symbolic analysis for a general sparse matrix.

Computes the optional global Hopcroft–Karp structural matching, builds
the multi-GPU Nested Dissection separator tree, and analyzes each
subdomain's local LU sparsity structure. Reusable across repeated
`factorize` calls sharing the same sparsity pattern.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context defining participating devices.
- **`a`** (*scipy.sparse.spmatrix or sparray*) — Square `n × n` general SciPy sparse matrix (converted via
  `a.tocsr()` with sorted indices).
- **`ordering`** (*str, default='amd'*) — Subdomain fill-reducing ordering: `'amd'`, `'colamd'`,
  `'nd'` (aliases `'nested_dissection'`, `'nesteddissection'`),
  or `'natural'` (alias `'none'`).
- **`use_matching`** (*bool, default=True*) — Whether to apply global Hopcroft–Karp bipartite matching to permute
  nonzeros onto the diagonal before factorization.
- **`pivot_perturbation`** (*float, default=0.0*) — Optional diagonal pivot perturbation threshold for guarding against
  tiny or zero pivots during static pivoting.
- **`dtype`** (*str, optional*) — Target scalar precision (`'float32'`/`'f32'` or
  `'float64'`/`'f64'`). If `None`, inferred from `a.data` and
  `ctx.supports_f64`.

**Returns**

- **`MultiGpuSparseLu`** — Symbolically analyzed non-symmetric solver ready for `factorize`.

**Raises**

- **`ValueError`** — If `a` is not square, `ordering` is unknown, or `dtype` is invalid.
- **`RuntimeError`** — If `float64` is requested on a backend without FP64 support, or
  if symbolic analysis fails.

#### `MultiGpuSparseLu.factorize`

```python
def factorize(self, ctx, a_or_values)
```

Numerically factorize (or refactorize) the general sparse matrix across GPUs.

Computes subdomain LU factorizations in parallel across the GPUs in
`ctx`, assembles and factorizes the Schur complement on the top-level
Nested Dissection separator, and caches the distributed factors for
repeated `solve` calls.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU context matching the backend used in `analyze`.
- **`a_or_values`** (*scipy.sparse.spmatrix, sparray, or numpy.ndarray*) — Either a SciPy sparse matrix with the same sorted CSR pattern as
  passed to `analyze`, or a 1D NumPy array of CSR nonzero values.

**Raises**

- **`ValueError`** — If `ctx` backend does not match the solver backend or value array
  extraction fails.
- **`RuntimeError`** — If the matrix is structurally or numerically singular or GPU
  factorization fails.

#### `MultiGpuSparseLu.solve`

```python
def solve(self, ctx, b, trans = "N")
```

Solve `A X = B` or `Aᵀ X = B` for 1D or 2D right-hand sides across GPUs.

Uses the distributed LU factorization cached by the most recent
`factorize` call. Supports both forward (`trans='N'`) and adjoint /
transpose (`trans='T'`) solves for sensitivity analysis and adjoint
PDE problems.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU context matching the solver backend.
- **`b`** (*numpy.ndarray*) — Right-hand side as a 1D array of shape `(n,)` or 2D array of
  shape `(n, nrhs)` (cast to the solver's working dtype).
- **`trans`** (*str, default='N'*) — Linear operator transpose mode: `'N'` (aliases `'no'`,
  `'notrans'`, `'no_trans'`) to solve `A X = B`, or `'T'`
  (aliases `'trans'`, `'transpose'`) to solve `Aᵀ X = B`
  (case-insensitive).

**Returns**

- **`numpy.ndarray`** — Solution vector of shape `(n,)` or matrix of shape `(n, nrhs)`
  in the solver's working dtype.

**Raises**

- **`ValueError`** — If `trans` is invalid, `b` is not 1D or 2D, or `ctx` backend does
  not match the solver backend.
- **`RuntimeError`** — If `factorize` has not been called, dimensions do not match `dim`,
  or GPU solve fails.

### `mg_csr_spmv`

```python
libresparse.mg_csr_spmv(ctx, a, x, alpha = 1.0, beta = 0.0, y = None, dtype = None)
```

Multi-GPU 1D row-partitioned sparse matrix-vector multiply: `y = α A x + β y`.

Uniformly partitions the rows of sparse matrix `A` and vectors `x, y`
across all GPUs in `ctx`, performs halo exchange of off-rank entries of
`x`, executes local CSR SpMV concurrently on each GPU, and gathers the
global result vector back to host memory.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context defining participating devices.
- **`a`** (*scipy.sparse.spmatrix or sparray*) — Square `n × n` SciPy sparse matrix (converted via `a.tocsr()` with
  sorted indices).
- **`x`** (*numpy.ndarray*) — 1D input vector of length `n`.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α` applied to `A x`.
- **`beta`** (*float, default=0.0*) — Scalar multiplier `β` applied to initial vector `y`.
- **`y`** (*numpy.ndarray, optional*) — Optional 1D initial vector of length `n` (defaults to zeros when
  `None`).
- **`dtype`** (*str, optional*) — Target scalar precision (`'float32'`/`'f32'` or
  `'float64'`/`'f64'`). If `None`, inferred from `a.data` and
  `ctx.supports_f64`.

**Returns**

- **`numpy.ndarray`** — 1D NumPy array of shape `(n,)` containing `α A x + β y` in the
  chosen working precision.

**Raises**

- **`ValueError`** — If `a` is not square, `dtype` is invalid, or vector extraction fails.
- **`RuntimeError`** — If `float64` is requested on a backend without FP64 support, vector
  lengths do not match `n`, or distributed GPU execution fails.

**References**

Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
SIAM.

### `mg_csr_spmm`

```python
libresparse.mg_csr_spmm(ctx, a, b, alpha = 1.0, beta = 0.0, c = None, dtype = None)
```

Multi-GPU 1D row-partitioned sparse matrix–dense matrix multiply: `C = α A B + β C`.

Uniformly partitions the rows of sparse matrix `A` and dense matrices
`B, C` across all GPUs in `ctx`, performs halo exchange of off-rank rows
of `B`, runs local CSR SpMM concurrently on each GPU, and gathers the
global dense matrix result back to host memory. Useful for block Krylov
solvers, subspace iteration, and graph neural network message passing.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context defining participating devices.
- **`a`** (*scipy.sparse.spmatrix or sparray*) — Square `n × n` SciPy sparse matrix (converted via `a.tocsr()` with
  sorted indices).
- **`b`** (*numpy.ndarray*) — 2D input dense matrix of shape `(n, nrhs)`.
- **`alpha`** (*float, default=1.0*) — Scalar multiplier `α` applied to `A B`.
- **`beta`** (*float, default=0.0*) — Scalar multiplier `β` applied to initial matrix `c`.
- **`c`** (*numpy.ndarray, optional*) — Optional 2D initial matrix of shape `(n, nrhs)` (defaults to zeros
  when `None`).
- **`dtype`** (*str, optional*) — Target scalar precision (`'float32'`/`'f32'` or
  `'float64'`/`'f64'`). If `None`, inferred from `a.data` and
  `ctx.supports_f64`.

**Returns**

- **`numpy.ndarray`** — 2D NumPy array of shape `(n, nrhs)` containing `α A B + β C` in the
  chosen working precision.

**Raises**

- **`ValueError`** — If `a` is not square, `dtype` is invalid, or dense matrix extraction
  fails.
- **`RuntimeError`** — If `float64` is requested on a backend without FP64 support, matrix
  dimensions mismatch, or distributed GPU execution fails.

**References**

Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
SIAM.

### `mg_pcg_solve`

```python
libresparse.mg_pcg_solve(ctx, a, b, precond = "block_jacobi_cholesky", x0 = None, max_iters = 1000, rtol = 1e-8, atol = 0.0, dtype = None)
```

Solve a sparse SPD linear system `A x = b` via multi-GPU distributed PCG.

Runs Preconditioned Conjugate Gradient across all GPUs in `ctx` using a 1D
uniform row partition of `A`, halo-exchanged distributed SpMV, all-reduce
inner products, and a distributed domain-decomposition preconditioner.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context defining participating devices.
- **`a`** (*scipy.sparse.spmatrix or sparray*) — Square `n × n` symmetric positive definite SciPy sparse matrix
  (converted via `a.tocsr()` with sorted indices).
- **`b`** (*numpy.ndarray*) — 1D right-hand-side vector of length `n`.
- **`precond`** (*str, default='block_jacobi_cholesky'*) — Distributed preconditioner (case-insensitive):
  - `'none'` (alias `'identity'`): unpreconditioned CG.
  - `'jacobi'` (alias `'diag'`): diagonal Jacobi scaling.
  - `'block_jacobi_ic0'` (aliases `'bj_ic0'`, `'ic0'`): subdomain
    incomplete Cholesky IC(0).
  - `'block_jacobi_ilu0'` (aliases `'bj_ilu0'`, `'ilu0'`):
    subdomain ILU(0).
  - `'block_jacobi_cholesky'` (aliases `'bj_cholesky'`,
    `'cholesky'`): exact subdomain sparse Cholesky (recommended SPD
    default).
  - `'block_jacobi_lu'` (aliases `'bj_lu'`, `'lu'`): exact
    subdomain sparse LU.
  - `'ras'` (alias `'schwarz'`): 1-layer Restricted Additive Schwarz
    (note: RAS is non-symmetric; prefer symmetric preconditioners for
    PCG).
- **`x0`** (*numpy.ndarray, optional*) — Optional 1D initial guess of length `n` (defaults to zeros).
- **`max_iters`** (*int, default=1000*) — Maximum number of PCG iterations.
- **`rtol`** (*float, default=1e-8*) — Relative residual convergence tolerance `‖b - A x‖₂ / ‖b‖₂`.
- **`atol`** (*float, default=0.0*) — Absolute residual convergence tolerance `‖b - A x‖₂`.
- **`dtype`** (*str, optional*) — Target scalar precision (`'float32'`/`'f32'` or
  `'float64'`/`'f64'`). If `None`, inferred from `a.data` and
  `ctx.supports_f64`.

**Returns**

- **`tuple of (numpy.ndarray, SolveReport)`** — `(x, report)` where `x` is the 1D NumPy solution array of shape
  `(n,)` and `report` contains convergence status, iteration count, and
  final residual norms.

**Raises**

- **`ValueError`** — If `precond` or `dtype` is invalid, `a` is not square, or vector
  extraction fails.
- **`RuntimeError`** — If `float64` is requested on a backend without FP64 support,
  preconditioner setup fails, or distributed GPU execution fails.

**References**

Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
SIAM.

Smith, B., Bjørstad, P., & Gropp, W. (1996). *Domain Decomposition:
Parallel Multilevel Methods for Elliptic Partial Differential Equations*.
Cambridge University Press.

### `mg_gmres_solve`

```python
libresparse.mg_gmres_solve(ctx, a, b, precond = "ras", x0 = None, max_iters = 1000, restart = 30, rtol = 1e-8, atol = 0.0, reorthogonalize = True, dtype = None)
```

Solve a general non-symmetric sparse linear system `A x = b` via
multi-GPU distributed Restarted GMRES(m).

Uses a 1D row-partitioned sparse matrix across all GPUs in `ctx`,
communication-avoiding single-collective CGS2 Arnoldi orthogonalization,
and a distributed domain-decomposition preconditioner (defaulting to
1-layer Restricted Additive Schwarz, Cai & Sarkis 1999).

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context defining participating devices.
- **`a`** (*scipy.sparse.spmatrix or sparray*) — Square `n × n` general SciPy sparse matrix (converted via
  `a.tocsr()` with sorted indices).
- **`b`** (*numpy.ndarray*) — 1D right-hand-side vector of length `n`.
- **`precond`** (*str, default='ras'*) — Distributed preconditioner (case-insensitive): `'ras'` (alias
  `'schwarz'`), `'none'` (alias `'identity'`), `'jacobi'` (alias
  `'diag'`), `'block_jacobi_ic0'` (`'bj_ic0'`, `'ic0'`),
  `'block_jacobi_ilu0'` (`'bj_ilu0'`, `'ilu0'`),
  `'block_jacobi_cholesky'` (`'bj_cholesky'`, `'cholesky'`), or
  `'block_jacobi_lu'` (`'bj_lu'`, `'lu'`).
- **`x0`** (*numpy.ndarray, optional*) — Optional 1D initial guess of length `n` (defaults to zeros).
- **`max_iters`** (*int, default=1000*) — Maximum total Arnoldi iterations across all restarts.
- **`restart`** (*int, default=30*) — Krylov subspace restart dimension `m >= 1`.
- **`rtol`** (*float, default=1e-8*) — Relative residual convergence tolerance `‖b - A x‖₂ / ‖b‖₂`.
- **`atol`** (*float, default=0.0*) — Absolute residual convergence tolerance `‖b - A x‖₂`.
- **`reorthogonalize`** (*bool, default=True*) — Whether to perform a second Classical Gram–Schmidt pass (CGS2) for
  near-machine-precision orthogonality of the Arnoldi basis.
- **`dtype`** (*str, optional*) — Target scalar precision (`'float32'`/`'f32'` or
  `'float64'`/`'f64'`). If `None`, inferred from `a.data` and
  `ctx.supports_f64`.

**Returns**

- **`tuple of (numpy.ndarray, SolveReport)`** — `(x, report)` where `x` is the 1D NumPy solution array of shape
  `(n,)` and `report` contains convergence diagnostics.

**Raises**

- **`ValueError`** — If `precond` or `dtype` is invalid, `a` is not square, or vector
  extraction fails.
- **`RuntimeError`** — If `float64` is requested on a backend without FP64 support,
  preconditioner setup fails, or distributed GPU execution fails.

**References**

Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
SIAM.

Cai, X.-C., & Sarkis, M. (1999). "A restricted additive Schwarz
preconditioner for general sparse linear systems." *SIAM Journal on
Scientific Computing*, 21(2), 792–797.

Toselli, A., & Widlund, O. (2005). *Domain Decomposition Methods —
Algorithms and Theory*. Springer.

### `mg_bicgstab_solve`

```python
libresparse.mg_bicgstab_solve(ctx, a, b, precond = "block_jacobi_ilu0", x0 = None, max_iters = 1000, rtol = 1e-8, atol = 0.0, dtype = None)
```

Solve a general non-symmetric sparse linear system `A x = b` via
multi-GPU distributed Preconditioned BiCGSTAB.

Runs short-recurrence Bi-Conjugate Gradient Stabilized iterations across
all GPUs in `ctx` with constant memory overhead per iteration (unlike
restarted GMRES), using halo-exchanged distributed SpMV and a distributed
domain-decomposition preconditioner.

**Parameters**

- **`ctx`** (*MultiGpuContext*) — Multi-GPU execution context defining participating devices.
- **`a`** (*scipy.sparse.spmatrix or sparray*) — Square `n × n` general SciPy sparse matrix (converted via
  `a.tocsr()` with sorted indices).
- **`b`** (*numpy.ndarray*) — 1D right-hand-side vector of length `n`.
- **`precond`** (*str, default='block_jacobi_ilu0'*) — Distributed preconditioner (case-insensitive):
  `'block_jacobi_ilu0'` (aliases `'bj_ilu0'`, `'ilu0'`),
  `'block_jacobi_lu'` (`'bj_lu'`, `'lu'`), `'ras'`
  (`'schwarz'`), `'block_jacobi_ic0'` (`'bj_ic0'`, `'ic0'`),
  `'block_jacobi_cholesky'` (`'bj_cholesky'`, `'cholesky'`),
  `'jacobi'` (`'diag'`), or `'none'` (`'identity'`).
- **`x0`** (*numpy.ndarray, optional*) — Optional 1D initial guess of length `n` (defaults to zeros).
- **`max_iters`** (*int, default=1000*) — Maximum number of BiCGSTAB iterations.
- **`rtol`** (*float, default=1e-8*) — Relative residual convergence tolerance `‖b - A x‖₂ / ‖b‖₂`.
- **`atol`** (*float, default=0.0*) — Absolute residual convergence tolerance `‖b - A x‖₂`.
- **`dtype`** (*str, optional*) — Target scalar precision (`'float32'`/`'f32'` or
  `'float64'`/`'f64'`). If `None`, inferred from `a.data` and
  `ctx.supports_f64`.

**Returns**

- **`tuple of (numpy.ndarray, SolveReport)`** — `(x, report)` where `x` is the 1D NumPy solution array of shape
  `(n,)` and `report` contains convergence diagnostics.

**Raises**

- **`ValueError`** — If `precond` or `dtype` is invalid, `a` is not square, or vector
  extraction fails.
- **`RuntimeError`** — If `float64` is requested on a backend without FP64 support,
  preconditioner setup fails, or distributed GPU execution fails.

**References**

Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.).
SIAM.

Cai, X.-C., & Sarkis, M. (1999). "A restricted additive Schwarz
preconditioner for general sparse linear systems." *SIAM Journal on
Scientific Computing*, 21(2), 792–797.
