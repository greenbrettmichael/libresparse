//! C ABI status codes, thread-local error storage, panic guard, and pointer validation helpers.

use core::cell::RefCell;
use core::ffi::{c_char, c_int};
use std::ffi::CString;
use std::panic::{AssertUnwindSafe, catch_unwind};

use libresparse_core::LibreSparseError;

/// C ABI status code returned by all `libresparse` C functions (`0` = success, negative = error).
pub type LsStatus = i32;

pub const LS_OK: LsStatus = 0;
pub const LS_ERR_NULL_POINTER: LsStatus = -1;
pub const LS_ERR_INVALID_ARG: LsStatus = -2;
pub const LS_ERR_DIMENSION_MISMATCH: LsStatus = -3;
pub const LS_ERR_BACKEND_UNAVAILABLE: LsStatus = -4;
pub const LS_ERR_BACKEND_MISMATCH: LsStatus = -5;
pub const LS_ERR_DTYPE_MISMATCH: LsStatus = -6;
pub const LS_ERR_UNSUPPORTED_PRECISION: LsStatus = -7;
pub const LS_ERR_NOT_FACTORIZED: LsStatus = -8;
pub const LS_ERR_NOT_POSITIVE_DEFINITE: LsStatus = -9;
pub const LS_ERR_SINGULAR_MATRIX: LsStatus = -10;
pub const LS_ERR_NON_CONVERGENCE: LsStatus = -11;
pub const LS_ERR_NUMERICAL_BREAKDOWN: LsStatus = -12;
pub const LS_ERR_INVALID_CSR: LsStatus = -13;
pub const LS_ERR_INVALID_MATRIX: LsStatus = -14;
pub const LS_ERR_DEVICE_ERROR: LsStatus = -15;
pub const LS_ERR_CALLBACK_FAILED: LsStatus = -16;
pub const LS_ERR_PANIC: LsStatus = -99;

/// Internal error carrying both an [`LsStatus`] code and a detailed human-readable message.
#[derive(Debug)]
pub struct FfiError {
    pub code: LsStatus,
    pub message: String,
}

impl FfiError {
    #[inline]
    pub fn new(code: LsStatus, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    #[inline]
    pub fn null(name: &str) -> Self {
        Self::new(
            LS_ERR_NULL_POINTER,
            format!("null pointer argument: {name}"),
        )
    }

    #[inline]
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::new(LS_ERR_INVALID_ARG, msg)
    }

    #[inline]
    pub fn backend_unavailable(msg: impl Into<String>) -> Self {
        Self::new(LS_ERR_BACKEND_UNAVAILABLE, msg)
    }

    #[inline]
    pub fn backend_mismatch(context: &str) -> Self {
        Self::new(
            LS_ERR_BACKEND_MISMATCH,
            format!("{context}: handles belong to different GPU backends"),
        )
    }

    #[inline]
    pub fn dtype_mismatch(context: &str) -> Self {
        Self::new(
            LS_ERR_DTYPE_MISMATCH,
            format!("{context}: handles have mismatched scalar dtypes (f32 vs f64)"),
        )
    }
}

impl From<LibreSparseError> for FfiError {
    fn from(err: LibreSparseError) -> Self {
        let code = match &err {
            LibreSparseError::DimensionMismatch { .. } => LS_ERR_DIMENSION_MISMATCH,
            LibreSparseError::InvalidCsr(_) => LS_ERR_INVALID_CSR,
            LibreSparseError::InvalidConfig(_) => LS_ERR_INVALID_ARG,
            LibreSparseError::EmptyInput(_) => LS_ERR_INVALID_ARG,
            LibreSparseError::NotFactorized(_) => LS_ERR_NOT_FACTORIZED,
            LibreSparseError::NumericalBreakdown { .. } => LS_ERR_NUMERICAL_BREAKDOWN,
            LibreSparseError::NonConvergence { .. } => LS_ERR_NON_CONVERGENCE,
            LibreSparseError::InvalidMatrix(_) => LS_ERR_INVALID_MATRIX,
            LibreSparseError::NotPositiveDefinite { .. } => LS_ERR_NOT_POSITIVE_DEFINITE,
            LibreSparseError::BatchedNotPositiveDefinite { .. } => LS_ERR_NOT_POSITIVE_DEFINITE,
            LibreSparseError::SingularMatrix { .. } => LS_ERR_SINGULAR_MATRIX,
            LibreSparseError::UnsupportedPrecision(_) => LS_ERR_UNSUPPORTED_PRECISION,
            LibreSparseError::DeviceError(msg) if msg.contains("callback failed") => {
                LS_ERR_CALLBACK_FAILED
            }
            LibreSparseError::DeviceError(_) => LS_ERR_DEVICE_ERROR,
            _ => LS_ERR_DEVICE_ERROR,
        };
        Self {
            code,
            message: err.to_string(),
        }
    }
}

pub type FfiResult<T = ()> = Result<T, FfiError>;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

pub fn set_last_error(msg: &str) {
    let clean = msg.replace('\0', " ");
    let cstr = CString::new(clean).unwrap_or_default();
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = cstr;
    });
}

pub fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::default();
    });
}

/// Execute an FFI closure inside a panic guard and record any error message in TLS.
pub fn ffi_exec<F: FnOnce() -> FfiResult<()>>(f: F) -> LsStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            LS_OK
        }
        Ok(Err(err)) => {
            set_last_error(&err.message);
            err.code
        }
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("internal panic in libresparse: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("internal panic in libresparse: {s}")
            } else {
                "internal panic in libresparse".to_string()
            };
            set_last_error(&msg);
            LS_ERR_PANIC
        }
    }
}

/// Borrow a non-null C pointer as `&T`.
///
/// # Safety
/// Caller guarantees `ptr` is valid for reads for the returned lifetime when non-null.
#[inline]
pub unsafe fn ref_or_err<'a, T>(ptr: *const T, name: &str) -> FfiResult<&'a T> {
    if ptr.is_null() {
        Err(FfiError::null(name))
    } else {
        Ok(unsafe { &*ptr })
    }
}

/// Borrow a non-null C pointer as `&mut T`.
///
/// # Safety
/// Caller guarantees `ptr` is valid for exclusive reads/writes for the returned lifetime when non-null.
#[inline]
pub unsafe fn mut_or_err<'a, T>(ptr: *mut T, name: &str) -> FfiResult<&'a mut T> {
    if ptr.is_null() {
        Err(FfiError::null(name))
    } else {
        Ok(unsafe { &mut *ptr })
    }
}

/// Convert a C `(ptr, len)` pair into a Rust `&[T]` slice (allows null `ptr` iff `len == 0`).
///
/// # Safety
/// Caller guarantees `ptr` points to `len` initialized `T` elements when `len > 0`.
#[inline]
pub unsafe fn slice_or_err<'a, T>(ptr: *const T, len: usize, name: &str) -> FfiResult<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(FfiError::null(name));
    }
    Ok(unsafe { core::slice::from_raw_parts(ptr, len) })
}

/// Convert a C `(ptr, len)` pair into a Rust `&mut [T]` slice (allows null `ptr` iff `len == 0`).
///
/// # Safety
/// Caller guarantees `ptr` points to `len` writable `T` elements when `len > 0`.
#[inline]
pub unsafe fn mut_slice_or_err<'a, T>(
    ptr: *mut T,
    len: usize,
    name: &str,
) -> FfiResult<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(FfiError::null(name));
    }
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
}

/// Write a newly boxed handle into a non-null output pointer `out`.
///
/// # Safety
/// Caller guarantees `out` points to a valid `*mut T` slot when non-null.
#[inline]
pub unsafe fn write_out_handle<T>(out: *mut *mut T, value: T, name: &str) -> FfiResult<()> {
    if out.is_null() {
        return Err(FfiError::null(name));
    }
    unsafe {
        *out = Box::into_raw(Box::new(value));
    }
    Ok(())
}

/// Destroy a boxed opaque handle if non-null (null is a safe no-op).
///
/// # Safety
/// Caller guarantees `ptr` was allocated by `Box::into_raw` and has not already been freed.
#[inline]
pub unsafe fn destroy_handle<T>(ptr: *mut T) {
    if !ptr.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(ptr));
        }));
    }
}

/// Return a NUL-terminated UTF-8 string describing the most recent error on the calling thread,
/// or `""` if the last call succeeded or was cleared.
///
/// The returned pointer remains valid until the next `libresparse` call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn ls_last_error_message() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// Clear the calling thread's last error message.
#[unsafe(no_mangle)]
pub extern "C" fn ls_clear_last_error() {
    clear_last_error();
}

/// Return a short static human-readable name for an [`LsStatus`] code.
#[unsafe(no_mangle)]
pub extern "C" fn ls_status_name(status: LsStatus) -> *const c_char {
    let s: &'static [u8] = match status {
        LS_OK => b"LS_OK\0",
        LS_ERR_NULL_POINTER => b"LS_ERR_NULL_POINTER\0",
        LS_ERR_INVALID_ARG => b"LS_ERR_INVALID_ARG\0",
        LS_ERR_DIMENSION_MISMATCH => b"LS_ERR_DIMENSION_MISMATCH\0",
        LS_ERR_BACKEND_UNAVAILABLE => b"LS_ERR_BACKEND_UNAVAILABLE\0",
        LS_ERR_BACKEND_MISMATCH => b"LS_ERR_BACKEND_MISMATCH\0",
        LS_ERR_DTYPE_MISMATCH => b"LS_ERR_DTYPE_MISMATCH\0",
        LS_ERR_UNSUPPORTED_PRECISION => b"LS_ERR_UNSUPPORTED_PRECISION\0",
        LS_ERR_NOT_FACTORIZED => b"LS_ERR_NOT_FACTORIZED\0",
        LS_ERR_NOT_POSITIVE_DEFINITE => b"LS_ERR_NOT_POSITIVE_DEFINITE\0",
        LS_ERR_SINGULAR_MATRIX => b"LS_ERR_SINGULAR_MATRIX\0",
        LS_ERR_NON_CONVERGENCE => b"LS_ERR_NON_CONVERGENCE\0",
        LS_ERR_NUMERICAL_BREAKDOWN => b"LS_ERR_NUMERICAL_BREAKDOWN\0",
        LS_ERR_INVALID_CSR => b"LS_ERR_INVALID_CSR\0",
        LS_ERR_INVALID_MATRIX => b"LS_ERR_INVALID_MATRIX\0",
        LS_ERR_DEVICE_ERROR => b"LS_ERR_DEVICE_ERROR\0",
        LS_ERR_CALLBACK_FAILED => b"LS_ERR_CALLBACK_FAILED\0",
        LS_ERR_PANIC => b"LS_ERR_PANIC\0",
        _ => b"LS_ERR_UNKNOWN\0",
    };
    s.as_ptr().cast::<c_char>()
}

/// Convert a C integer boolean (`0` = false, non-zero = true) into a Rust `bool`.
#[inline]
pub fn c_bool(v: c_int) -> bool {
    v != 0
}
