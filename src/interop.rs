//! Ecosystem interoperability: pure-Rust Matrix Market (`.mtx`) loader and optional
//! feature-gated adapters for `nalgebra`, `sprs`, and `faer`.
//!
//! - **Matrix Market (`.mtx`)**: Always available with zero extra dependencies
//!   ([`CsrMatrix::from_matrix_market_str`], [`CsrMatrix::from_matrix_market_reader`],
//!   [`CsrMatrix::from_matrix_market_file`], and the matching [`DenseMatrix`] methods).
//!   Supports both `coordinate` (sparse) and `array` (dense) formats, `real`, `integer`, and
//!   `pattern` fields, and `general`, `symmetric`, and `skew-symmetric` symmetry qualifiers.
//! - **`nalgebra-interop`**: `DenseMatrix::{from_nalgebra, to_nalgebra}` and
//!   `DeviceVec::{from_nalgebra, to_nalgebra}` for host/GPU transfers with `nalgebra`.
//! - **`sprs-interop`**: `CsrMatrix::{from_sprs, to_sprs}` for CSR/CSC host/GPU transfers
//!   with `sprs`.
//! - **`faer-interop`**: `DenseMatrix::{from_faer, to_faer}`, `DeviceVec::{from_faer, to_faer}`,
//!   and `CsrMatrix::{from_faer, to_faer}` for host/GPU transfers with `faer`.
//!
//! # References
//! - Boisvert, R. F., Pozo, R., & Remington, K. A. (1997). *The Matrix Market Exchange Formats:
//!   Initial Design*. NIST Internal Report NISTIR 5935, National Institute of Standards and
//!   Technology.

use std::fs::File;
use std::io::{BufRead, BufReader, Cursor};
use std::path::Path;

use cubecl::prelude::*;

use crate::dense::DenseMatrix;
use crate::error::{LibreSparseError, Result};
use crate::radix_sort::coo_to_csr;
use crate::types::CsrMatrix;
#[cfg(any(feature = "nalgebra-interop", feature = "faer-interop"))]
use crate::types::DeviceVec;

// ============================================================================
// Pure-Rust Matrix Market (.mtx) Loader (Always Available)
// ============================================================================

/// Symmetry class declared in a Matrix Market (`%%MatrixMarket`) header banner.
///
/// Controls how stored triangular entries in a Matrix Market `.mtx` file are expanded when
/// assembling a full [`CsrMatrix`] or [`DenseMatrix`].
///
/// # References
/// - Boisvert, R. F., Pozo, R., & Remington, K. A. (1997). *The Matrix Market Exchange Formats:
///   Initial Design*. NISTIR 5935.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixMarketSymmetry {
    /// General (possibly non-symmetric or rectangular) matrix; all non-zero entries are stored
    /// explicitly without mirroring.
    General,
    /// Symmetric square matrix (`A[i, j] = A[j, i]`); the Matrix Market file stores only the
    /// lower triangle (including the diagonal), and off-diagonal entries are mirrored across
    /// the diagonal during loading.
    Symmetric,
    /// Skew-symmetric square matrix (`A[i, j] = −A[j, i]`, zero diagonal); the Matrix Market
    /// file stores only the strictly lower triangle, and off-diagonal entries are mirrored with
    /// negated sign during loading.
    SkewSymmetric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MmFormat {
    Coordinate,
    Array,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MmField {
    Real,
    Integer,
    Pattern,
}

#[derive(Debug, Clone, Copy)]
struct MmBanner {
    format: MmFormat,
    field: MmField,
    symmetry: MatrixMarketSymmetry,
}

fn parse_mm_banner(line: &str) -> Result<MmBanner> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.len() < 5 || !tokens[0].eq_ignore_ascii_case("%%MatrixMarket") {
        return Err(LibreSparseError::InvalidConfig(
            "Matrix Market file must begin with `%%MatrixMarket matrix <format> <field> <symmetry>`"
                .to_string(),
        ));
    }
    if !tokens[1].eq_ignore_ascii_case("matrix") {
        return Err(LibreSparseError::InvalidConfig(format!(
            "unsupported Matrix Market object `{}` (expected `matrix`)",
            tokens[1]
        )));
    }
    let format = match tokens[2].to_ascii_lowercase().as_str() {
        "coordinate" => MmFormat::Coordinate,
        "array" => MmFormat::Array,
        other => {
            return Err(LibreSparseError::InvalidConfig(format!(
                "unsupported Matrix Market format `{other}` (expected `coordinate` or `array`)"
            )));
        }
    };
    let field = match tokens[3].to_ascii_lowercase().as_str() {
        "real" => MmField::Real,
        "integer" => MmField::Integer,
        "pattern" => MmField::Pattern,
        other => {
            return Err(LibreSparseError::InvalidConfig(format!(
                "unsupported Matrix Market field `{other}` (expected `real`, `integer`, or `pattern`)"
            )));
        }
    };
    let symmetry = match tokens[4].to_ascii_lowercase().as_str() {
        "general" => MatrixMarketSymmetry::General,
        "symmetric" => MatrixMarketSymmetry::Symmetric,
        "skew-symmetric" => MatrixMarketSymmetry::SkewSymmetric,
        other => {
            return Err(LibreSparseError::InvalidConfig(format!(
                "unsupported Matrix Market symmetry `{other}` (expected `general`, `symmetric`, or `skew-symmetric`)"
            )));
        }
    };
    if format == MmFormat::Array && field == MmField::Pattern {
        return Err(LibreSparseError::InvalidConfig(
            "Matrix Market `array` format cannot use `pattern` field".to_string(),
        ));
    }
    Ok(MmBanner {
        format,
        field,
        symmetry,
    })
}

fn next_data_line<Rd: BufRead>(reader: &mut Rd, buf: &mut String) -> Result<Option<usize>> {
    loop {
        buf.clear();
        let bytes = reader.read_line(buf).map_err(|e| {
            LibreSparseError::InvalidConfig(format!("Matrix Market I/O error: {e}"))
        })?;
        if bytes == 0 {
            return Ok(None);
        }
        let trimmed = buf.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }
        return Ok(Some(bytes));
    }
}

#[inline]
fn cast_f64<F: Float + num_traits::Float>(v: f64, context: &str) -> Result<F> {
    <F as num_traits::NumCast>::from(v).ok_or_else(|| {
        LibreSparseError::InvalidConfig(format!(
            "Matrix Market value {v} cannot be represented in target float type ({context})"
        ))
    })
}

fn parse_scalar_token(tok: &str, field: MmField) -> Result<f64> {
    match field {
        MmField::Real => tok.parse::<f64>().map_err(|e| {
            LibreSparseError::InvalidConfig(format!(
                "invalid Matrix Market real value `{tok}`: {e}"
            ))
        }),
        MmField::Integer => tok.parse::<i64>().map(|v| v as f64).map_err(|e| {
            LibreSparseError::InvalidConfig(format!(
                "invalid Matrix Market integer value `{tok}`: {e}"
            ))
        }),
        MmField::Pattern => Ok(1.0),
    }
}

fn parse_mm_dense_array<Rd: BufRead, F: Float + num_traits::Float>(
    reader: &mut Rd,
    banner: MmBanner,
    nrows: usize,
    ncols: usize,
) -> Result<Vec<F>> {
    if banner.symmetry != MatrixMarketSymmetry::General && nrows != ncols {
        return Err(LibreSparseError::InvalidConfig(format!(
            "Matrix Market {:?} matrix must be square (got {nrows} x {ncols})",
            banner.symmetry
        )));
    }
    let total_entries = match banner.symmetry {
        MatrixMarketSymmetry::General => nrows.checked_mul(ncols),
        MatrixMarketSymmetry::Symmetric => nrows.checked_mul(nrows + 1).map(|x| x / 2),
        MatrixMarketSymmetry::SkewSymmetric => {
            nrows.checked_mul(nrows.saturating_sub(1)).map(|x| x / 2)
        }
    }
    .ok_or_else(|| {
        LibreSparseError::InvalidConfig(format!(
            "Matrix Market array dimensions {nrows} x {ncols} overflow usize"
        ))
    })?;

    let mut raw_vals = Vec::with_capacity(total_entries);
    let mut line = String::new();
    while raw_vals.len() < total_entries {
        if next_data_line(reader, &mut line)?.is_none() {
            return Err(LibreSparseError::InvalidConfig(format!(
                "Matrix Market array truncated: expected {total_entries} values, got {}",
                raw_vals.len()
            )));
        }
        for tok in line.split_whitespace() {
            if raw_vals.len() >= total_entries {
                break;
            }
            raw_vals.push(parse_scalar_token(tok, banner.field)?);
        }
    }

    let dense_len = nrows.checked_mul(ncols).ok_or_else(|| {
        LibreSparseError::InvalidConfig(format!(
            "Matrix Market dimensions {nrows} x {ncols} overflow usize"
        ))
    })?;
    let mut col_major = vec![F::new(0.0); dense_len];

    match banner.symmetry {
        MatrixMarketSymmetry::General => {
            for (dst, &v) in col_major.iter_mut().zip(raw_vals.iter()) {
                *dst = cast_f64::<F>(v, "array general")?;
            }
        }
        MatrixMarketSymmetry::Symmetric => {
            let mut idx = 0usize;
            for col in 0..ncols {
                for row in col..nrows {
                    let v = cast_f64::<F>(raw_vals[idx], "array symmetric")?;
                    idx += 1;
                    col_major[row + col * nrows] = v;
                    if row != col {
                        col_major[col + row * nrows] = v;
                    }
                }
            }
        }
        MatrixMarketSymmetry::SkewSymmetric => {
            let mut idx = 0usize;
            for col in 0..ncols {
                for row in (col + 1)..nrows {
                    let v = raw_vals[idx];
                    idx += 1;
                    col_major[row + col * nrows] = cast_f64::<F>(v, "array skew-symmetric")?;
                    col_major[col + row * nrows] = cast_f64::<F>(-v, "array skew-symmetric")?;
                }
            }
        }
    }

    Ok(col_major)
}

fn parse_mm_coordinate<Rd: BufRead, F: Float + num_traits::Float>(
    reader: &mut Rd,
    banner: MmBanner,
    nrows: usize,
    ncols: usize,
    nnz_declared: usize,
) -> Result<(Vec<i32>, Vec<i32>, Vec<F>)> {
    if banner.symmetry != MatrixMarketSymmetry::General && nrows != ncols {
        return Err(LibreSparseError::InvalidConfig(format!(
            "Matrix Market {:?} matrix must be square (got {nrows} x {ncols})",
            banner.symmetry
        )));
    }
    if nrows > i32::MAX as usize || ncols > i32::MAX as usize {
        return Err(LibreSparseError::InvalidConfig(format!(
            "Matrix Market dimensions ({nrows} x {ncols}) exceed i32::MAX"
        )));
    }

    let cap = if banner.symmetry == MatrixMarketSymmetry::General {
        nnz_declared
    } else {
        nnz_declared.saturating_mul(2)
    };
    let mut rows = Vec::with_capacity(cap);
    let mut cols = Vec::with_capacity(cap);
    let mut vals = Vec::with_capacity(cap);

    let mut line = String::new();
    for entry_idx in 0..nnz_declared {
        if next_data_line(reader, &mut line)?.is_none() {
            return Err(LibreSparseError::InvalidConfig(format!(
                "Matrix Market coordinate file truncated at entry {entry_idx}/{nnz_declared}"
            )));
        }
        let mut parts = line.split_whitespace();
        let r1: usize = parts
            .next()
            .ok_or_else(|| {
                LibreSparseError::InvalidConfig(format!(
                    "missing row index at Matrix Market entry {entry_idx}"
                ))
            })?
            .parse()
            .map_err(|e| {
                LibreSparseError::InvalidConfig(format!(
                    "invalid row index at Matrix Market entry {entry_idx}: {e}"
                ))
            })?;
        let c1: usize = parts
            .next()
            .ok_or_else(|| {
                LibreSparseError::InvalidConfig(format!(
                    "missing col index at Matrix Market entry {entry_idx}"
                ))
            })?
            .parse()
            .map_err(|e| {
                LibreSparseError::InvalidConfig(format!(
                    "invalid col index at Matrix Market entry {entry_idx}: {e}"
                ))
            })?;
        if r1 == 0 || r1 > nrows || c1 == 0 || c1 > ncols {
            return Err(LibreSparseError::InvalidConfig(format!(
                "Matrix Market entry {entry_idx} index ({r1}, {c1}) out of 1-based bounds ({nrows}, {ncols})"
            )));
        }
        let v_f64 = match banner.field {
            MmField::Pattern => 1.0,
            MmField::Real | MmField::Integer => {
                let tok = parts.next().ok_or_else(|| {
                    LibreSparseError::InvalidConfig(format!(
                        "missing value at Matrix Market entry {entry_idx}"
                    ))
                })?;
                parse_scalar_token(tok, banner.field)?
            }
        };

        let r0 = (r1 - 1) as i32;
        let c0 = (c1 - 1) as i32;
        let v = cast_f64::<F>(v_f64, "coordinate entry")?;
        rows.push(r0);
        cols.push(c0);
        vals.push(v);

        if r0 != c0 {
            match banner.symmetry {
                MatrixMarketSymmetry::General => {}
                MatrixMarketSymmetry::Symmetric => {
                    rows.push(c0);
                    cols.push(r0);
                    vals.push(v);
                }
                MatrixMarketSymmetry::SkewSymmetric => {
                    rows.push(c0);
                    cols.push(r0);
                    vals.push(cast_f64::<F>(-v_f64, "skew-symmetric mirror")?);
                }
            }
        }
    }

    Ok((rows, cols, vals))
}

impl<F: Float + CubeElement + num_traits::Float> CsrMatrix<F> {
    /// Loads a sparse [`CsrMatrix`] from a Matrix Market (`.mtx`) buffered reader.
    ///
    /// Parses the `%%MatrixMarket matrix <format> <field> <symmetry>` banner, skips blank and
    /// `%`-comment lines, and handles both `coordinate` (1-based sparse triplets assembled on
    /// GPU via [`coo_to_csr`]) and `array` (column-major dense entries filtered to explicit
    /// non-zeros) formats. Supports `real`, `integer`, and `pattern` (implicit `1.0`) fields as
    /// well as `general`, `symmetric`, and `skew-symmetric` symmetry declarations (expanding
    /// stored triangles into full matrices with sorted column indices and summed duplicate
    /// coordinates).
    ///
    /// # References
    /// - Boisvert, R. F., Pozo, R., & Remington, K. A. (1997). *The Matrix Market Exchange
    ///   Formats: Initial Design*. NISTIR 5935.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload and assemble the matrix on GPU.
    /// - `reader`: Any [`BufRead`] source containing valid Matrix Market text.
    ///
    /// # Returns
    /// A canonically sorted 0-based [`CsrMatrix`] residing in device memory.
    ///
    /// # Errors
    /// - [`LibreSparseError::EmptyInput`] if `reader` contains zero bytes.
    /// - [`LibreSparseError::InvalidConfig`] on I/O failure, malformed banner/dimensions,
    ///   unsupported format/field/symmetry, truncated data, out-of-range 1-based coordinates,
    ///   or dimension overflow.
    /// - [`LibreSparseError::InvalidCsr`] if assembled indices exceed `i32::MAX` or fail CSR
    ///   validation.
    /// - [`LibreSparseError::DeviceError`] if GPU COO-to-CSR assembly fails to read back the
    ///   unique entry count.
    pub fn from_matrix_market_reader<Rd: BufRead>(client: &Client, mut reader: Rd) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_matrix_market_reader")?;
        let mut header = String::new();
        let n = reader.read_line(&mut header).map_err(|e| {
            LibreSparseError::InvalidConfig(format!("Matrix Market I/O error: {e}"))
        })?;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput(
                "CsrMatrix::from_matrix_market_reader",
            ));
        }
        let banner = parse_mm_banner(&header)?;

        let mut size_line = String::new();
        if next_data_line(&mut reader, &mut size_line)?.is_none() {
            return Err(LibreSparseError::InvalidConfig(
                "Matrix Market file missing dimension line".to_string(),
            ));
        }
        let dims: Vec<&str> = size_line.split_whitespace().collect();

        match banner.format {
            MmFormat::Coordinate => {
                if dims.len() < 3 {
                    return Err(LibreSparseError::InvalidConfig(
                        "Matrix Market coordinate dimension line must have `nrows ncols nnz`"
                            .to_string(),
                    ));
                }
                let nrows: usize = dims[0].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market nrows: {e}"))
                })?;
                let ncols: usize = dims[1].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market ncols: {e}"))
                })?;
                let nnz: usize = dims[2].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market nnz: {e}"))
                })?;

                let (rows, cols, vals) =
                    parse_mm_coordinate::<Rd, F>(&mut reader, banner, nrows, ncols, nnz)?;
                coo_to_csr(client, nrows, ncols, &rows, &cols, &vals)
            }
            MmFormat::Array => {
                if dims.len() < 2 {
                    return Err(LibreSparseError::InvalidConfig(
                        "Matrix Market array dimension line must have `nrows ncols`".to_string(),
                    ));
                }
                let nrows: usize = dims[0].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market nrows: {e}"))
                })?;
                let ncols: usize = dims[1].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market ncols: {e}"))
                })?;
                let col_major = parse_mm_dense_array::<Rd, F>(&mut reader, banner, nrows, ncols)?;

                let zero = F::new(0.0);
                let mut row_ptr = Vec::with_capacity(nrows + 1);
                let mut col_ind = Vec::new();
                let mut values = Vec::new();
                row_ptr.push(0usize);
                for row in 0..nrows {
                    for col in 0..ncols {
                        let v = col_major[row + col * nrows];
                        if v != zero {
                            col_ind.push(col);
                            values.push(v);
                        }
                    }
                    row_ptr.push(col_ind.len());
                }
                Self::from_host_usize(client, nrows, ncols, &row_ptr, &col_ind, &values)
            }
        }
    }

    /// Loads a sparse [`CsrMatrix`] from an in-memory Matrix Market (`.mtx`) string.
    ///
    /// Convenience wrapper around [`Self::from_matrix_market_reader`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload and assemble the matrix on GPU.
    /// - `input`: UTF-8 string containing a complete Matrix Market document.
    ///
    /// # Returns
    /// A canonically sorted 0-based [`CsrMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Same errors as [`Self::from_matrix_market_reader`].
    pub fn from_matrix_market_str(client: &Client, input: &str) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_matrix_market_str")?;
        Self::from_matrix_market_reader(client, Cursor::new(input.as_bytes()))
    }

    /// Loads a sparse [`CsrMatrix`] from a Matrix Market (`.mtx`) file on disk.
    ///
    /// Opens `path` with a [`BufReader`] and delegates parsing to
    /// [`Self::from_matrix_market_reader`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload and assemble the matrix on GPU.
    /// - `path`: Filesystem path to a Matrix Market `.mtx` file.
    ///
    /// # Returns
    /// A canonically sorted 0-based [`CsrMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidConfig`] if `path` cannot be opened, or any error
    /// returned by [`Self::from_matrix_market_reader`].
    pub fn from_matrix_market_file(client: &Client, path: impl AsRef<Path>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_matrix_market_file")?;
        let file = File::open(path.as_ref()).map_err(|e| {
            LibreSparseError::InvalidConfig(format!(
                "failed to open Matrix Market file `{}`: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_matrix_market_reader(client, BufReader::new(file))
    }
}

impl<F: Float + CubeElement + num_traits::Float> DenseMatrix<F> {
    /// Loads a tightly packed column-major [`DenseMatrix`] from a Matrix Market (`.mtx`)
    /// buffered reader.
    ///
    /// Supports both `array` (column-major dense) and `coordinate` (sparse triplets scattered
    /// and summed into a dense column-major buffer) formats, `real` / `integer` / `pattern`
    /// fields, and `general` / `symmetric` / `skew-symmetric` symmetry (expanding stored
    /// lower triangles into full matrices).
    ///
    /// # References
    /// - Boisvert, R. F., Pozo, R., & Remington, K. A. (1997). *The Matrix Market Exchange
    ///   Formats: Initial Design*. NISTIR 5935.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the dense matrix to GPU.
    /// - `reader`: Any [`BufRead`] source containing valid Matrix Market text.
    ///
    /// # Returns
    /// A tightly packed (`ld == nrows`) column-major [`DenseMatrix`] residing in device memory.
    ///
    /// # Errors
    /// - [`LibreSparseError::EmptyInput`] if `reader` contains zero bytes.
    /// - [`LibreSparseError::InvalidConfig`] on I/O failure, malformed banner/dimensions,
    ///   unsupported format/field/symmetry, truncated data, out-of-range coordinates, or
    ///   dimension overflow.
    /// - [`LibreSparseError::InvalidMatrix`] if dense upload dimension multiplication overflows.
    pub fn from_matrix_market_reader<Rd: BufRead>(client: &Client, mut reader: Rd) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_matrix_market_reader")?;
        let mut header = String::new();
        let n = reader.read_line(&mut header).map_err(|e| {
            LibreSparseError::InvalidConfig(format!("Matrix Market I/O error: {e}"))
        })?;
        if n == 0 {
            return Err(LibreSparseError::EmptyInput(
                "DenseMatrix::from_matrix_market_reader",
            ));
        }
        let banner = parse_mm_banner(&header)?;

        let mut size_line = String::new();
        if next_data_line(&mut reader, &mut size_line)?.is_none() {
            return Err(LibreSparseError::InvalidConfig(
                "Matrix Market file missing dimension line".to_string(),
            ));
        }
        let dims: Vec<&str> = size_line.split_whitespace().collect();

        match banner.format {
            MmFormat::Array => {
                if dims.len() < 2 {
                    return Err(LibreSparseError::InvalidConfig(
                        "Matrix Market array dimension line must have `nrows ncols`".to_string(),
                    ));
                }
                let nrows: usize = dims[0].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market nrows: {e}"))
                })?;
                let ncols: usize = dims[1].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market ncols: {e}"))
                })?;
                let col_major = parse_mm_dense_array::<Rd, F>(&mut reader, banner, nrows, ncols)?;
                Self::from_col_major(client, nrows, ncols, &col_major)
            }
            MmFormat::Coordinate => {
                if dims.len() < 3 {
                    return Err(LibreSparseError::InvalidConfig(
                        "Matrix Market coordinate dimension line must have `nrows ncols nnz`"
                            .to_string(),
                    ));
                }
                let nrows: usize = dims[0].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market nrows: {e}"))
                })?;
                let ncols: usize = dims[1].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market ncols: {e}"))
                })?;
                let nnz: usize = dims[2].parse().map_err(|e| {
                    LibreSparseError::InvalidConfig(format!("invalid Matrix Market nnz: {e}"))
                })?;
                let (rows, cols, vals) =
                    parse_mm_coordinate::<Rd, F>(&mut reader, banner, nrows, ncols, nnz)?;
                let dense_len = nrows.checked_mul(ncols).ok_or_else(|| {
                    LibreSparseError::InvalidConfig(format!(
                        "Matrix Market dimensions {nrows} x {ncols} overflow usize"
                    ))
                })?;
                let mut col_major = vec![F::new(0.0); dense_len];
                for ((&r, &c), &v) in rows.iter().zip(cols.iter()).zip(vals.iter()) {
                    col_major[(r as usize) + (c as usize) * nrows] += v;
                }
                Self::from_col_major(client, nrows, ncols, &col_major)
            }
        }
    }

    /// Loads a column-major [`DenseMatrix`] from an in-memory Matrix Market (`.mtx`) string.
    ///
    /// Convenience wrapper around [`Self::from_matrix_market_reader`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the dense matrix to GPU.
    /// - `input`: UTF-8 string containing a complete Matrix Market document.
    ///
    /// # Returns
    /// A tightly packed column-major [`DenseMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Same errors as [`Self::from_matrix_market_reader`].
    pub fn from_matrix_market_str(client: &Client, input: &str) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_matrix_market_str")?;
        Self::from_matrix_market_reader(client, Cursor::new(input.as_bytes()))
    }

    /// Loads a column-major [`DenseMatrix`] from a Matrix Market (`.mtx`) file on disk.
    ///
    /// Opens `path` with a [`BufReader`] and delegates parsing to
    /// [`Self::from_matrix_market_reader`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the dense matrix to GPU.
    /// - `path`: Filesystem path to a Matrix Market `.mtx` file.
    ///
    /// # Returns
    /// A tightly packed column-major [`DenseMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidConfig`] if `path` cannot be opened, or any error
    /// returned by [`Self::from_matrix_market_reader`].
    pub fn from_matrix_market_file(client: &Client, path: impl AsRef<Path>) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_matrix_market_file")?;
        let file = File::open(path.as_ref()).map_err(|e| {
            LibreSparseError::InvalidConfig(format!(
                "failed to open Matrix Market file `{}`: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_matrix_market_reader(client, BufReader::new(file))
    }
}

// ============================================================================
// Optional `nalgebra` Interop (`--features nalgebra-interop`)
// ============================================================================

#[cfg(feature = "nalgebra-interop")]
impl<F: Float + CubeElement + nalgebra::Scalar> DenseMatrix<F> {
    /// Uploads any `nalgebra::Matrix` (`DMatrix`, `SMatrix`, `DMatrixView`, etc.) into a
    /// tightly packed column-major GPU [`DenseMatrix`].
    ///
    /// When `mat` has contiguous column-major strides (`row_stride == 1` and
    /// `col_stride == nrows`), uploads directly from the matrix's backing slice without an
    /// intermediate host staging buffer; otherwise packs entries into column-major order first.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload data to the GPU.
    /// - `mat`: Reference to any host `nalgebra::Matrix` of scalar type `F`.
    ///
    /// # Returns
    /// A tightly packed (`ld == mat.nrows()`) column-major [`DenseMatrix`] on device.
    pub fn from_nalgebra<RDim, CDim, S>(
        client: &Client,
        mat: &nalgebra::Matrix<F, RDim, CDim, S>,
    ) -> Self
    where
        RDim: nalgebra::Dim,
        CDim: nalgebra::Dim,
        S: nalgebra::Storage<F, RDim, CDim>,
    {
        let nrows = mat.nrows();
        let ncols = mat.ncols();
        let (rstride, cstride) = mat.strides();
        if rstride == 1 && (ncols <= 1 || cstride == nrows) {
            // Contiguous column-major storage: upload directly without host staging copy.
            let slice = unsafe { core::slice::from_raw_parts(mat.as_ptr(), nrows * ncols) };
            Self::from_col_major(client, nrows, ncols, slice)
                .expect("nalgebra contiguous slice length matches nrows * ncols")
        } else {
            let mut col_major = Vec::with_capacity(nrows * ncols);
            for col in 0..ncols {
                for row in 0..nrows {
                    col_major.push(mat[(row, col)]);
                }
            }
            Self::from_col_major(client, nrows, ncols, &col_major)
                .expect("packed col_major buffer matches nrows * ncols")
        }
    }

    /// Downloads this GPU [`DenseMatrix`] into a host `nalgebra::DMatrix<F>`.
    ///
    /// # Parameters
    /// - `self`: Device-resident column-major [`DenseMatrix`] to download.
    /// - `client`: CubeCL [`Client`] used to read device memory back to host.
    ///
    /// # Returns
    /// A host `nalgebra::DMatrix<F>` with shape `(self.nrows(), self.ncols())`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading back the GPU buffer fails.
    pub fn to_nalgebra(&self, client: &Client) -> Result<nalgebra::DMatrix<F>> {
        crate::context::require_float_support::<F>(client, "to_nalgebra")?;
        let data = self.to_col_major_vec(client)?;
        Ok(nalgebra::DMatrix::from_vec(
            self.nrows(),
            self.ncols(),
            data,
        ))
    }
}

#[cfg(feature = "nalgebra-interop")]
impl<F: Float + CubeElement + nalgebra::Scalar> DeviceVec<F> {
    /// Uploads any `nalgebra::Vector` (`DVector`, `SVector`, `DVectorView`, etc.) into a GPU
    /// [`DeviceVec`].
    ///
    /// Uploads directly from the backing slice when contiguous (`stride == 1`); otherwise packs
    /// strided elements into a contiguous host buffer before uploading.
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload data to the GPU.
    /// - `vec`: Reference to any host `nalgebra::Vector` of scalar type `F`.
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `vec.len()` residing in device memory.
    pub fn from_nalgebra<D, S>(client: &Client, vec: &nalgebra::Vector<F, D, S>) -> Self
    where
        D: nalgebra::Dim,
        S: nalgebra::Storage<F, D, nalgebra::U1>,
    {
        let n = vec.len();
        if vec.strides().0 == 1 {
            let slice = unsafe { core::slice::from_raw_parts(vec.as_ptr(), n) };
            Self::from_slice(client, slice)
        } else {
            let data: Vec<F> = vec.iter().copied().collect();
            Self::from_slice(client, &data)
        }
    }

    /// Downloads this GPU [`DeviceVec`] into a host `nalgebra::DVector<F>`.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`DeviceVec`] to download.
    /// - `client`: CubeCL [`Client`] used to read device memory back to host.
    ///
    /// # Returns
    /// A host `nalgebra::DVector<F>` of length `self.len()`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading back the GPU buffer fails.
    pub fn to_nalgebra(&self, client: &Client) -> Result<nalgebra::DVector<F>> {
        crate::context::require_float_support::<F>(client, "to_nalgebra")?;
        Ok(nalgebra::DVector::from_vec(self.to_vec(client)?))
    }
}

// ============================================================================
// Optional `sprs` Interop (`--features sprs-interop`)
// ============================================================================

#[cfg(feature = "sprs-interop")]
impl<F: Float + CubeElement> CsrMatrix<F> {
    /// Uploads a host `sprs::CsMat` or `sprs::CsMatView` (stored in either CSR or CSC format)
    /// into a GPU 0-based [`CsrMatrix`].
    ///
    /// If `mat` is stored in CSC format, it is automatically converted to CSR on the host
    /// before validation and upload via [`CsrMatrix::from_host_usize`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the sparse matrix to GPU.
    /// - `mat`: Reference to any `sprs::CsMatBase` (owned `CsMat` or borrowed `CsMatView`).
    ///
    /// # Returns
    /// A validated 0-based [`CsrMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if any row offset or column index exceeds
    /// `i32::MAX` or fails CSR structural validation.
    pub fn from_sprs<I, Iptr, IptrS, IndS, DataS>(
        client: &Client,
        mat: &sprs::CsMatBase<F, I, IptrS, IndS, DataS, Iptr>,
    ) -> Result<Self>
    where
        I: sprs::SpIndex,
        Iptr: sprs::SpIndex,
        IptrS: core::ops::Deref<Target = [Iptr]>,
        IndS: core::ops::Deref<Target = [I]>,
        DataS: core::ops::Deref<Target = [F]>,
    {
        crate::context::require_float_support::<F>(client, "from_sprs")?;
        let csr_owned;
        let view = if mat.is_csr() {
            mat.view()
        } else {
            csr_owned = mat.to_csr();
            csr_owned.view()
        };

        let nrows = view.rows();
        let ncols = view.cols();
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_ind = Vec::with_capacity(view.nnz());
        let mut values = Vec::with_capacity(view.nnz());
        row_ptr.push(0usize);
        for row_vec in view.outer_iterator() {
            for (col, &val) in row_vec.iter() {
                col_ind.push(col);
                values.push(val);
            }
            row_ptr.push(col_ind.len());
        }
        Self::from_host_usize(client, nrows, ncols, &row_ptr, &col_ind, &values)
    }

    /// Downloads this GPU [`CsrMatrix`] into a host `sprs::CsMat<F>` in CSR storage order.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`CsrMatrix`] to download.
    /// - `client`: CubeCL [`Client`] used to read device buffers back to host.
    ///
    /// # Returns
    /// A host `sprs::CsMat<F>` with identical dimensions, sparsity pattern, and values.
    ///
    /// # Errors
    /// - [`LibreSparseError::DeviceError`] if reading back the GPU buffers fails.
    /// - [`LibreSparseError::InvalidConfig`] if `sprs::CsMat::try_new` rejects the downloaded
    ///   arrays (for example, if `self` has unsorted rows not accepted by `sprs`).
    pub fn to_sprs(&self, client: &Client) -> Result<sprs::CsMat<F>> {
        crate::context::require_float_support::<F>(client, "to_sprs")?;
        let (row_ptr, col_ind, values) = self.to_host(client)?;
        let indptr: Vec<usize> = row_ptr.into_iter().map(|v| v as usize).collect();
        let indices: Vec<usize> = col_ind.into_iter().map(|v| v as usize).collect();
        sprs::CsMat::try_new((self.nrows(), self.ncols()), indptr, indices, values).map_err(|e| {
            LibreSparseError::InvalidConfig(format!("failed to construct sprs::CsMat: {e:?}"))
        })
    }
}

// ============================================================================
// Optional `faer` Interop (`--features faer-interop`)
// ============================================================================

#[cfg(feature = "faer-interop")]
impl<F: Float + CubeElement> DenseMatrix<F> {
    /// Uploads a host `faer::MatRef<'_, F>` (obtained via `mat.as_ref()`) into a tightly packed
    /// column-major GPU [`DenseMatrix`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the dense matrix to GPU.
    /// - `mat`: Borrowed `faer::MatRef<'_, F>` view of a host matrix.
    ///
    /// # Returns
    /// A tightly packed (`ld == mat.nrows()`) column-major [`DenseMatrix`] on device.
    pub fn from_faer(client: &Client, mat: faer::MatRef<'_, F>) -> Self {
        let nrows = mat.nrows();
        let ncols = mat.ncols();
        let mut col_major = Vec::with_capacity(nrows * ncols);
        for col in 0..ncols {
            for row in 0..nrows {
                col_major.push(mat[(row, col)]);
            }
        }
        Self::from_col_major(client, nrows, ncols, &col_major)
            .expect("packed col_major buffer matches nrows * ncols")
    }

    /// Downloads this GPU [`DenseMatrix`] into a host `faer::Mat<F>`.
    ///
    /// # Parameters
    /// - `self`: Device-resident column-major [`DenseMatrix`] to download.
    /// - `client`: CubeCL [`Client`] used to read device memory back to host.
    ///
    /// # Returns
    /// A host `faer::Mat<F>` of shape `(self.nrows(), self.ncols())`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading back the GPU buffer fails.
    pub fn to_faer(&self, client: &Client) -> Result<faer::Mat<F>> {
        crate::context::require_float_support::<F>(client, "to_faer")?;
        let data = self.to_col_major_vec(client)?;
        let nrows = self.nrows();
        let ncols = self.ncols();
        Ok(faer::Mat::from_fn(nrows, ncols, |r, c| data[r + c * nrows]))
    }
}

#[cfg(feature = "faer-interop")]
impl<F: Float + CubeElement> DeviceVec<F> {
    /// Uploads a host `faer::ColRef<'_, F>` (obtained via `col.as_ref()`) into a GPU
    /// [`DeviceVec`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the vector to GPU.
    /// - `vec`: Borrowed `faer::ColRef<'_, F>` column-vector view.
    ///
    /// # Returns
    /// A [`DeviceVec`] of length `vec.nrows()` residing in device memory.
    pub fn from_faer(client: &Client, vec: faer::ColRef<'_, F>) -> Self {
        let n = vec.nrows();
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            data.push(vec[i]);
        }
        Self::from_slice(client, &data)
    }

    /// Downloads this GPU [`DeviceVec`] into a host `faer::Col<F>`.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`DeviceVec`] to download.
    /// - `client`: CubeCL [`Client`] used to read device memory back to host.
    ///
    /// # Returns
    /// A host `faer::Col<F>` of length `self.len()`.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading back the GPU buffer fails.
    pub fn to_faer(&self, client: &Client) -> Result<faer::Col<F>> {
        crate::context::require_float_support::<F>(client, "to_faer")?;
        let data = self.to_vec(client)?;
        let n = data.len();
        Ok(faer::Col::from_fn(n, |i| data[i]))
    }
}

#[cfg(feature = "faer-interop")]
impl<F: Float + CubeElement> CsrMatrix<F> {
    /// Uploads a host `faer::sparse::SparseRowMatRef<'_, I, F>` (obtained via `mat.as_ref()`)
    /// into a GPU 0-based [`CsrMatrix`].
    ///
    /// # Parameters
    /// - `client`: CubeCL [`Client`] used to upload the sparse matrix to GPU.
    /// - `mat`: Borrowed `faer::sparse::SparseRowMatRef<'_, I, F>` CSR matrix view.
    ///
    /// # Returns
    /// A validated 0-based [`CsrMatrix`] residing in device memory.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::InvalidCsr`] if any row offset or column index exceeds
    /// `i32::MAX` or fails CSR structural validation.
    pub fn from_faer<I: faer::Index>(
        client: &Client,
        mat: faer::sparse::SparseRowMatRef<'_, I, F>,
    ) -> Result<Self> {
        crate::context::require_float_support::<F>(client, "from_faer")?;
        let nrows = mat.nrows();
        let ncols = mat.ncols();
        let sym = mat.symbolic();
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut col_ind = Vec::with_capacity(sym.compute_nnz());
        let mut values = Vec::with_capacity(sym.compute_nnz());
        row_ptr.push(0usize);
        for row in 0..nrows {
            let cols = mat.col_idx_of_row_raw(row);
            let vals = mat.val_of_row(row);
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                col_ind.push(c.zx());
                values.push(v);
            }
            row_ptr.push(col_ind.len());
        }
        Self::from_host_usize(client, nrows, ncols, &row_ptr, &col_ind, &values)
    }

    /// Downloads this GPU [`CsrMatrix`] into a host `faer::sparse::SparseRowMat<usize, F>`.
    ///
    /// # Parameters
    /// - `self`: Device-resident [`CsrMatrix`] to download.
    /// - `client`: CubeCL [`Client`] used to read device buffers back to host.
    ///
    /// # Returns
    /// A host `faer::sparse::SparseRowMat<usize, F>` with matching dimensions and entries.
    ///
    /// # Errors
    /// Returns [`LibreSparseError::DeviceError`] if reading back the GPU buffers fails.
    pub fn to_faer(&self, client: &Client) -> Result<faer::sparse::SparseRowMat<usize, F>> {
        crate::context::require_float_support::<F>(client, "to_faer")?;
        let (row_ptr, col_ind, values) = self.to_host(client)?;
        let row_ptr_u: Vec<usize> = row_ptr.into_iter().map(|v| v as usize).collect();
        let col_ind_u: Vec<usize> = col_ind.into_iter().map(|v| v as usize).collect();
        let sym = faer::sparse::SymbolicSparseRowMat::new_checked(
            self.nrows(),
            self.ncols(),
            row_ptr_u,
            None,
            col_ind_u,
        );
        Ok(faer::sparse::SparseRowMat::new(sym, values))
    }
}
