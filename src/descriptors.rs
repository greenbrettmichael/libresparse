//! Zero-dependency BLAS/LAPACK layout descriptors ([`Transpose`], [`Uplo`], [`Diag`], [`Side`]).
//!
//! These lightweight `Copy` enums mirror standard BLAS, LAPACK, cuBLAS, and cuSPARSE operation
//! flags and are passed across dense BLAS-2/BLAS-3, sparse triangular solve, symmetric matrix
//! construction, and LAPACK factorization routines.

/// Matrix transposition specifier (matching BLAS `CBLAS_TRANSPOSE` / `cublasOperation_t`).
///
/// Commonly passed to matrix-vector and matrix-matrix products (`gemv`, `gemm`, `syrk`,
/// `csr_spmv_op`, `csr_spmm`, `bsr_spmv_op`) as well as triangular solves (`trsv`, `trsm`,
/// `csr_sptrsv`, `csr_spsm`) to apply either `A` or `Aᵀ` without explicitly transposing
/// device storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transpose {
    /// Use the matrix as-is: `op(A) = A`.
    NoTrans,
    /// Use the transpose of the matrix: `op(A) = Aᵀ`.
    Trans,
}

/// Triangular storage selector (matching BLAS `CBLAS_UPLO` / `cublasFillMode_t`).
///
/// Commonly used to specify which half of a symmetric or triangular matrix is referenced or
/// updated in routines such as `potrf_uplo`, `sytrf`, `syrk`, `trsv`, `trsm`, `csr_sptrsv`,
/// `CsrMatrix::from_symmetric_triangle`, and `CsrMatrix64::from_symmetric_triangle_i64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Uplo {
    /// Reference the lower triangle (`row >= col`, including the main diagonal).
    Lower,
    /// Reference the upper triangle (`row <= col`, including the main diagonal).
    Upper,
}

/// Diagonal type selector for triangular matrices (matching BLAS `CBLAS_DIAG` /
/// `cublasDiagType_t`).
///
/// Commonly passed to dense and sparse triangular solves (`trsv`, `trsm`, `csr_sptrsv`,
/// `csr_spsm`, `bsr_sptrsv`) — for example, [`Diag::Unit`] is used with the unit-lower
/// triangular factor `L` produced by LU or LDLᵀ factorization, while [`Diag::NonUnit`] is
/// used with Cholesky `L`/`U` or LU `U` factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Diag {
    /// Read and use the explicitly stored diagonal entries of the triangular matrix.
    NonUnit,
    /// Treat all diagonal entries as implicitly equal to `1.0` without reading them from memory.
    Unit,
}

/// Side selector for triangular matrix solves and Householder applications (matching BLAS
/// `CBLAS_SIDE` / `cublasSideMode_t`).
///
/// Commonly passed to `trsm`, `trsm_view`, `trsm_strided_batched`, `trsm_vbatched`, and
/// orthogonal transformations (`ormqr`) to choose whether the triangular or orthogonal operator
/// multiplies the right-hand side on the left or on the right.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// Multiply on the left: solve `op(A) X = α B` (where `A` is `m × m` and `B`, `X` are `m × n`).
    Left,
    /// Multiply on the right: solve `X op(A) = α B` (where `A` is `n × n` and `B`, `X` are `m × n`).
    Right,
}
