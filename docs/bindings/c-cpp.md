# C / C++ ABI (`libresparse-capi`)

`capi/` exports a stable, panic-safe **C99 ABI** (`liblibresparse.so` / `liblibresparse.a`) with a single-header interface (`capi/include/libresparse.h`) and CMake support, designed for C/C++ scientific software such as Ceres Solver, FEM codes, and FFI wrappers.

## Building & Testing

```bash
# Build shared & static C libraries (CUDA + Vulkan SPIR-V)
cargo build --release -p libresparse-capi --features cuda,wgpu-spirv

# Compile & run the strict C99 test suite and C++17 Ceres-style LM example
cmake -S capi -B capi/build
cmake --build capi/build
ctest --test-dir capi/build --output-on-failure
```

## Full C / C++ API Reference

Browse the complete, searchable function-by-function C99 ABI documentation (all **673 `LS_API` functions**, **165 types/handles/enums/POD structs**, parameter specs, status codes, and ownership rules):

- [C / C++ API Overview, Types, Status Codes & Structs](/api-c/)
- [Core Containers, Dense BLAS/LAPACK, Batched & Tensor Cores](/api-c/core-and-dense)
- [Sparse Formats, SpBLAS, Sparse Direct, Banded, Preconditioners & Krylov](/api-c/sparse-and-solvers)
- [Spectral, Tensors, Trace, Complex, Matrix Functions, Optimization & Multi-GPU](/api-c/spectral-complex-opt)

## Coverage

`capi/include/libresparse.h` exposes opaque handles (`ls_context_t`, `ls_vec_t`, `ls_csr_t`, `ls_dense_t`, `ls_precond_t`, `ls_sparse_cholesky_t`, `ls_sparse_ldlt_t`, `ls_sparse_lu_t`, `ls_sparse_qr_t`, `ls_mg_context_t`, `ls_mg_sparse_cholesky_t`, etc.) with `ls_status_t` error codes and thread-local `ls_last_error_message()` diagnostics across:

- Runtime backend selection (`LS_BACKEND_AUTO`, `LS_BACKEND_CUDA`, `LS_BACKEND_WGPU_SPIRV`, `LS_BACKEND_WGPU`) and precision (`LS_DTYPE_F32`, `LS_DTYPE_F64`)
- Dense BLAS/LAPACK, Tensor Core mixed-precision GEMM/SpMM/SDDMM, strided & variable-size batched ops, rank updates
- Sparse CSR/CSR64/BSR/SELL-C-σ/Blocked-ELL algebra, sparse direct (`Cholesky`, `LDLᵀ`, `LU`, `QR`, banded `gtsv2`/`gpsv`, batched, Schur, hybrid OOC)
- Preconditioners (AMG, Schwarz, `ParIC(0)`/`ParILU(0)`, `IC(k)`/`ILU(k)`/`ILUT`, `SPAI`/`AINV`, `Nyström`) & Krylov solvers
- Spectral (`syevd`, `sygvd`, `gesvd`, `geev`, `LOBPCG`, `Lanczos`, `Arnoldi`, `rSVD`, `ID`/`CUR`, `Tucker`/`CP`/`TT`, `Hutch++`/`XTrace`/`XDiag`)
- Complex arithmetic, matrix functions & control (`expm`, `sqrtm`, `polar`, `logm`, `powm`, `sylvester`, `lyap`, `care`, `dare`)
- Optimization (`LM`, `Dogleg`, `JFNK`, `Anderson`, `ADMM QP`) & Multi-GPU (`ls_mg_*`)

## C99 Quickstart

```c
#include <stdio.h>
#include "libresparse.h"

int main(void) {
    ls_context_t *ctx = NULL;
    if (ls_context_create(LS_BACKEND_CUDA, 0, &ctx) != LS_OK) {
        fprintf(stderr, "init failed: %s\n", ls_last_error_message());
        return 1;
    }

    const int32_t row_ptr[] = {0, 2, 4};
    const int32_t col_ind[] = {0, 1, 0, 1};
    const double vals[] = {4.0, 1.0, 1.0, 3.0};
    const double rhs[]  = {1.0, 2.0};
    double sol[2] = {0.0, 0.0};

    ls_csr_t *a = NULL;
    ls_vec_t *b = NULL, *x = NULL;
    ls_sparse_cholesky_t *chol = NULL;

    ls_csr_from_host_f64(ctx, 2, 2, row_ptr, col_ind, vals, 4, &a);
    ls_vec_from_f64(ctx, rhs, 2, &b);
    ls_vec_create_zeros(ctx, LS_DTYPE_F64, 2, &x);

    ls_sparse_cholesky_analyze_csr(ctx, LS_DTYPE_F64, a, LS_ORDERING_AMD, &chol);
    ls_sparse_cholesky_factorize(ctx, chol, a);
    ls_sparse_cholesky_solve(ctx, chol, b, x);
    ls_vec_to_f64(ctx, x, sol, 2);

    printf("x = [%.6f, %.6f]\n", sol[0], sol[1]);

    ls_sparse_cholesky_destroy(chol);
    ls_vec_destroy(x);
    ls_vec_destroy(b);
    ls_csr_destroy(a);
    ls_context_destroy(ctx);
    return 0;
}
```
