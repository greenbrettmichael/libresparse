//! Zero-dependency BLAS/LAPACK layout descriptors (`Transpose`, `Uplo`, `Diag`, `Side`).

/// Matrix transposition specifier (matching BLAS `CBLAS_TRANSPOSE` / `cublasOperation_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transpose {
    /// Use the matrix as-is ($A$).
    NoTrans,
    /// Use the transpose of the matrix ($A^T$).
    Trans,
}

/// Triangular storage selector (matching BLAS `CBLAS_UPLO` / `cublasFillMode_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Uplo {
    /// Lower triangle (`row >= col`).
    Lower,
    /// Upper triangle (`row <= col`).
    Upper,
}

/// Diagonal type selector for triangular matrices (matching BLAS `CBLAS_DIAG`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Diag {
    /// Use the explicitly stored diagonal entries of the matrix.
    NonUnit,
    /// Treat the diagonal entries as implicitly equal to `1.0` without reading them.
    Unit,
}

/// Side selector for triangular solve `trsm` (matching BLAS `CBLAS_SIDE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    /// Solve $\operatorname{op}(A)\, X = \alpha B$.
    Left,
    /// Solve $X\, \operatorname{op}(A) = \alpha B$.
    Right,
}
