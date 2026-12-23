//! DLPack v1.0 (`DLManagedTensorVersioned`) and legacy (`DLManagedTensor`) zero-copy GPU/CPU
//! tensor exchange for `libresparse` Python bindings.
//!
//! - **Export (`__dlpack__`)**:
//!   - On CUDA (`kDLCUDA = 2`), pins a [`libresparse::CudaBufferView`] inside the DLPack manager
//!     context and exposes its live `CUdeviceptr` directly with **zero copies** and automatic RAII
//!     unpinning when the consumer invokes the DLPack deleter.
//!   - On CPU (or when `dl_device=(1, 0)` is explicitly requested by a CPU consumer such as NumPy),
//!     exports a `kDLCPU = 1` tensor backed by an owned Rust `Vec<f32>` / `Vec<f64>`.
//! - **Import (`from_dlpack`)**:
//!   - Accepts any Python object implementing `__dlpack__` (PyTorch CUDA/CPU tensors, CuPy, JAX,
//!     NumPy, or another `libresparse` `DeviceVec` / `DenseMatrix`).
//!   - Supports both DLPack v1.0 (`"dltensor_versioned"`) and legacy (`"dltensor"`) PyCapsules.
//!   - When importing a `kDLCUDA` tensor into a CUDA context, copies directly GPU-to-GPU via
//!     `cuMemcpyDtoD_v2` (**zero host round-trip**).

use core::ffi::{CStr, c_char, c_void};
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi as pyffi;
use pyo3::prelude::*;

#[cfg(feature = "cuda")]
use libresparse::CudaBufferView;

// ============================================================================
// Standard DLPack v1.0 C ABI Structs (dlpack/dlpack.h)
// ============================================================================

pub const KDL_CPU: i32 = 1;
pub const KDL_CUDA: i32 = 2;

pub const KDL_FLOAT: u8 = 2;

pub const DLPACK_MAJOR_VERSION: u32 = 1;
pub const DLPACK_MINOR_VERSION: u32 = 0;

pub const DLPACK_CAPSULE_NAME: &CStr = c"dltensor";
pub const DLPACK_USED_CAPSULE_NAME: &CStr = c"used_dltensor";
pub const DLPACK_VERSIONED_CAPSULE_NAME: &CStr = c"dltensor_versioned";
pub const DLPACK_USED_VERSIONED_CAPSULE_NAME: &CStr = c"used_dltensor_versioned";

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

#[repr(C)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}

// ============================================================================
// Owned Backing Storage for Exported Capsules
// ============================================================================

#[allow(dead_code)] // Fields are retained solely to keep backing buffers alive until the DLPack deleter runs.
enum ExportBacking {
    CpuF32(Vec<f32>),
    CpuF64(Vec<f64>),
    #[cfg(feature = "cuda")]
    Cuda(CudaBufferView),
}

struct ExportContext {
    _backing: ExportBacking,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn versioned_deleter(managed: *mut DLManagedTensorVersioned) {
    if managed.is_null() {
        return;
    }
    unsafe {
        let ctx_ptr = (*managed).manager_ctx.cast::<ExportContext>();
        if !ctx_ptr.is_null() {
            drop(Box::from_raw(ctx_ptr));
        }
        drop(Box::from_raw(managed));
    }
}

unsafe extern "C" fn legacy_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    unsafe {
        let ctx_ptr = (*managed).manager_ctx.cast::<ExportContext>();
        if !ctx_ptr.is_null() {
            drop(Box::from_raw(ctx_ptr));
        }
        drop(Box::from_raw(managed));
    }
}

unsafe extern "C" fn capsule_destructor_versioned(capsule: *mut pyffi::PyObject) {
    unsafe {
        if pyffi::PyCapsule_IsValid(capsule, DLPACK_VERSIONED_CAPSULE_NAME.as_ptr()) != 0 {
            let ptr = pyffi::PyCapsule_GetPointer(capsule, DLPACK_VERSIONED_CAPSULE_NAME.as_ptr())
                .cast::<DLManagedTensorVersioned>();
            if !ptr.is_null()
                && let Some(del) = (*ptr).deleter
            {
                del(ptr);
            }
        }
    }
}

unsafe extern "C" fn capsule_destructor_legacy(capsule: *mut pyffi::PyObject) {
    unsafe {
        if pyffi::PyCapsule_IsValid(capsule, DLPACK_CAPSULE_NAME.as_ptr()) != 0 {
            let ptr = pyffi::PyCapsule_GetPointer(capsule, DLPACK_CAPSULE_NAME.as_ptr())
                .cast::<DLManagedTensor>();
            if !ptr.is_null()
                && let Some(del) = (*ptr).deleter
            {
                del(ptr);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_export_capsule<'py>(
    py: Python<'py>,
    backing: ExportBacking,
    data_ptr: *mut c_void,
    device: DLDevice,
    bits: u8,
    shape: Vec<i64>,
    strides: Vec<i64>,
    versioned: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ndim = shape.len() as i32;
    let mut ctx = Box::new(ExportContext {
        _backing: backing,
        shape,
        strides,
    });
    let shape_ptr = ctx.shape.as_mut_ptr();
    let strides_ptr = ctx.strides.as_mut_ptr();
    let ctx_raw = Box::into_raw(ctx).cast::<c_void>();

    let dl_tensor = DLTensor {
        data: data_ptr,
        device,
        ndim,
        dtype: DLDataType {
            code: KDL_FLOAT,
            bits,
            lanes: 1,
        },
        shape: shape_ptr,
        strides: strides_ptr,
        byte_offset: 0,
    };

    let cap_ptr = if versioned {
        let managed = Box::new(DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: ctx_raw,
            deleter: Some(versioned_deleter),
            flags: 0,
            dl_tensor,
        });
        let raw = Box::into_raw(managed).cast::<c_void>();
        unsafe {
            pyffi::PyCapsule_New(
                raw,
                DLPACK_VERSIONED_CAPSULE_NAME.as_ptr(),
                Some(capsule_destructor_versioned),
            )
        }
    } else {
        let managed = Box::new(DLManagedTensor {
            dl_tensor,
            manager_ctx: ctx_raw,
            deleter: Some(legacy_deleter),
        });
        let raw = Box::into_raw(managed).cast::<c_void>();
        unsafe {
            pyffi::PyCapsule_New(
                raw,
                DLPACK_CAPSULE_NAME.as_ptr(),
                Some(capsule_destructor_legacy),
            )
        }
    };

    if cap_ptr.is_null() {
        return Err(PyErr::fetch(py));
    }
    Ok(unsafe { Bound::from_owned_ptr(py, cap_ptr) })
}

/// Export a CPU `Vec<f32>` as a DLPack capsule (v1.0 when `versioned == true`).
pub fn export_cpu_f32<'py>(
    py: Python<'py>,
    mut data: Vec<f32>,
    shape: Vec<i64>,
    strides: Vec<i64>,
    versioned: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ptr = data.as_mut_ptr().cast::<c_void>();
    build_export_capsule(
        py,
        ExportBacking::CpuF32(data),
        ptr,
        DLDevice {
            device_type: KDL_CPU,
            device_id: 0,
        },
        32,
        shape,
        strides,
        versioned,
    )
}

/// Export a CPU `Vec<f64>` as a DLPack capsule (v1.0 when `versioned == true`).
pub fn export_cpu_f64<'py>(
    py: Python<'py>,
    mut data: Vec<f64>,
    shape: Vec<i64>,
    strides: Vec<i64>,
    versioned: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ptr = data.as_mut_ptr().cast::<c_void>();
    build_export_capsule(
        py,
        ExportBacking::CpuF64(data),
        ptr,
        DLDevice {
            device_type: KDL_CPU,
            device_id: 0,
        },
        64,
        shape,
        strides,
        versioned,
    )
}

/// Export a zero-copy pinned CUDA [`CudaBufferView`] as a DLPack capsule.
#[cfg(feature = "cuda")]
pub fn export_cuda_view<'py>(
    py: Python<'py>,
    view: CudaBufferView,
    bits: u8,
    shape: Vec<i64>,
    strides: Vec<i64>,
    versioned: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let ptr = view.cu_device_ptr() as *mut c_void;
    let dev = DLDevice {
        device_type: KDL_CUDA,
        device_id: view.device_id(),
    };
    build_export_capsule(
        py,
        ExportBacking::Cuda(view),
        ptr,
        dev,
        bits,
        shape,
        strides,
        versioned,
    )
}

// ============================================================================
// DLPack Consumer (Supports Both v1.0 Versioned & Legacy Capsules)
// ============================================================================

/// Precision extracted from a DLPack tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DlFloatKind {
    F32,
    F64,
}

/// Layout of a 2D tensor imported via DLPack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixOrder {
    ColMajor,
    RowMajor,
}

/// Consumed DLPack tensor payload ready to ingest into `libresparse`.
pub enum ImportedDlTensor {
    /// CPU-resident elements converted into contiguous Vec (column-major for 2D).
    CpuF32 {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    CpuF64 {
        shape: Vec<usize>,
        data: Vec<f64>,
    },
    /// CUDA-resident contiguous device pointer (`CUdeviceptr`, byte-offset already applied).
    /// Must be copied into CubeCL before the accompanying guard drops.
    CudaContiguous {
        ptr: u64,
        device_id: i32,
        dtype: DlFloatKind,
        shape: Vec<usize>,
        order: MatrixOrder,
        _guard: ConsumedCapsuleGuard,
    },
}

/// RAII guard that invokes the DLPack managed tensor deleter when dropped.
pub struct ConsumedCapsuleGuard {
    kind: ConsumedKind,
}

enum ConsumedKind {
    Versioned(*mut DLManagedTensorVersioned),
    Legacy(*mut DLManagedTensor),
}

// SAFETY: DLPack deleters are C callbacks that release producer-owned buffers on drop.
unsafe impl Send for ConsumedCapsuleGuard {}

impl Drop for ConsumedCapsuleGuard {
    fn drop(&mut self) {
        match self.kind {
            ConsumedKind::Versioned(ptr) => unsafe {
                if !ptr.is_null()
                    && let Some(del) = (*ptr).deleter
                {
                    del(ptr);
                }
            },
            ConsumedKind::Legacy(ptr) => unsafe {
                if !ptr.is_null()
                    && let Some(del) = (*ptr).deleter
                {
                    del(ptr);
                }
            },
        }
    }
}

/// Call `obj.__dlpack__(max_version=(1, 0))` (falling back to `obj.__dlpack__()` for older
/// producers) or accept a raw DLPack PyCapsule directly, then parse and consume it.
pub fn consume_dlpack(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<ImportedDlTensor> {
    let capsule = if unsafe {
        pyffi::PyCapsule_CheckExact(obj.as_ptr()) != 0
    } {
        obj.clone()
    } else if obj.hasattr("__dlpack__")? {
        let dlpack_fn = obj.getattr("__dlpack__")?;
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("max_version", (DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION))?;
        match dlpack_fn.call((), Some(&kwargs)) {
            Ok(cap) => cap,
            Err(err) if err.is_instance_of::<PyTypeError>(py) => dlpack_fn.call0()?,
            Err(err) => return Err(err),
        }
    } else {
        return Err(PyTypeError::new_err(
            "object does not implement the DLPack protocol (`__dlpack__`)",
        ));
    };

    let cap_ptr = capsule.as_ptr();
    let (dl_tensor_ref, guard) = unsafe {
        if pyffi::PyCapsule_IsValid(cap_ptr, DLPACK_VERSIONED_CAPSULE_NAME.as_ptr()) != 0 {
            let managed = pyffi::PyCapsule_GetPointer(
                cap_ptr,
                DLPACK_VERSIONED_CAPSULE_NAME.as_ptr(),
            )
            .cast::<DLManagedTensorVersioned>();
            if managed.is_null() {
                return Err(PyBufferError::new_err("null DLManagedTensorVersioned pointer"));
            }
            // Mark capsule as consumed per DLPack v1.0 specification.
            pyffi::PyCapsule_SetName(cap_ptr, DLPACK_USED_VERSIONED_CAPSULE_NAME.as_ptr());
            let guard = ConsumedCapsuleGuard {
                kind: ConsumedKind::Versioned(managed),
            };
            (&(*managed).dl_tensor, guard)
        } else if pyffi::PyCapsule_IsValid(cap_ptr, DLPACK_CAPSULE_NAME.as_ptr()) != 0 {
            let managed =
                pyffi::PyCapsule_GetPointer(cap_ptr, DLPACK_CAPSULE_NAME.as_ptr())
                    .cast::<DLManagedTensor>();
            if managed.is_null() {
                return Err(PyBufferError::new_err("null DLManagedTensor pointer"));
            }
            pyffi::PyCapsule_SetName(cap_ptr, DLPACK_USED_CAPSULE_NAME.as_ptr());
            let guard = ConsumedCapsuleGuard {
                kind: ConsumedKind::Legacy(managed),
            };
            (&(*managed).dl_tensor, guard)
        } else {
            let name_ptr = pyffi::PyCapsule_GetName(cap_ptr);
            let name = if name_ptr.is_null() {
                "<null>"
            } else {
                CStr::from_ptr(name_ptr as *const c_char)
                    .to_str()
                    .unwrap_or("<non-utf8>")
            };
            return Err(PyValueError::new_err(format!(
                "expected valid DLPack capsule (`dltensor_versioned` or `dltensor`), got `{name}`"
            )));
        }
    };

    // Validate dtype (IEEE float32 or float64, single lane).
    if dl_tensor_ref.dtype.code != KDL_FLOAT || dl_tensor_ref.dtype.lanes != 1 {
        return Err(PyValueError::new_err(format!(
            "DLPack tensor must be float32 or float64 (got code={}, bits={}, lanes={})",
            dl_tensor_ref.dtype.code, dl_tensor_ref.dtype.bits, dl_tensor_ref.dtype.lanes
        )));
    }
    let dtype = match dl_tensor_ref.dtype.bits {
        32 => DlFloatKind::F32,
        64 => DlFloatKind::F64,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported DLPack float width {other} bits (expected 32 or 64)"
            )));
        }
    };

    let ndim = dl_tensor_ref.ndim;
    if ndim != 1 && ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "libresparse DLPack import expects 1D or 2D tensor, got ndim={ndim}"
        )));
    }
    let shape: Vec<usize> = unsafe {
        core::slice::from_raw_parts(dl_tensor_ref.shape, ndim as usize)
            .iter()
            .map(|&s| s.max(0) as usize)
            .collect()
    };
    let strides: Option<Vec<i64>> = if dl_tensor_ref.strides.is_null() {
        None
    } else {
        Some(unsafe { core::slice::from_raw_parts(dl_tensor_ref.strides, ndim as usize).to_vec() })
    };

    let byte_ptr = (dl_tensor_ref.data as usize)
        .checked_add(dl_tensor_ref.byte_offset as usize)
        .ok_or_else(|| PyValueError::new_err("DLPack pointer + byte_offset overflow"))?;

    match dl_tensor_ref.device.device_type {
        KDL_CPU => {
            if ndim == 1 {
                let n = shape[0];
                let stride = strides.as_ref().map(|s| s[0]).unwrap_or(1);
                match dtype {
                    DlFloatKind::F32 => {
                        let base = byte_ptr as *const f32;
                        let mut out = Vec::with_capacity(n);
                        for i in 0..n {
                            out.push(unsafe { *base.offset((i as isize) * (stride as isize)) });
                        }
                        drop(guard);
                        Ok(ImportedDlTensor::CpuF32 { shape, data: out })
                    }
                    DlFloatKind::F64 => {
                        let base = byte_ptr as *const f64;
                        let mut out = Vec::with_capacity(n);
                        for i in 0..n {
                            out.push(unsafe { *base.offset((i as isize) * (stride as isize)) });
                        }
                        drop(guard);
                        Ok(ImportedDlTensor::CpuF64 { shape, data: out })
                    }
                }
            } else {
                // 2D CPU tensor -> extract directly into column-major order.
                let (nrows, ncols) = (shape[0], shape[1]);
                let (sr, sc) = match &strides {
                    Some(s) => (s[0] as isize, s[1] as isize),
                    None => (ncols as isize, 1isize), // DLPack NULL strides means C-contiguous
                };
                match dtype {
                    DlFloatKind::F32 => {
                        let base = byte_ptr as *const f32;
                        let mut out = Vec::with_capacity(nrows * ncols);
                        for c in 0..ncols {
                            for r in 0..nrows {
                                out.push(unsafe { *base.offset((r as isize) * sr + (c as isize) * sc) });
                            }
                        }
                        drop(guard);
                        Ok(ImportedDlTensor::CpuF32 { shape, data: out })
                    }
                    DlFloatKind::F64 => {
                        let base = byte_ptr as *const f64;
                        let mut out = Vec::with_capacity(nrows * ncols);
                        for c in 0..ncols {
                            for r in 0..nrows {
                                out.push(unsafe { *base.offset((r as isize) * sr + (c as isize) * sc) });
                            }
                        }
                        drop(guard);
                        Ok(ImportedDlTensor::CpuF64 { shape, data: out })
                    }
                }
            }
        }
        KDL_CUDA => {
            let order = if ndim == 1 {
                if let Some(s) = &strides
                    && shape[0] > 1
                    && s[0] != 1
                {
                    return Err(PyValueError::new_err(format!(
                        "CUDA 1D DLPack tensor must be contiguous (stride=1), got stride={}",
                        s[0]
                    )));
                }
                MatrixOrder::ColMajor
            } else {
                let (nrows, ncols) = (shape[0], shape[1]);
                match &strides {
                    None => MatrixOrder::RowMajor,
                    Some(s) => {
                        let is_col = (s[0] == 1 || nrows <= 1)
                            && (s[1] == nrows as i64 || ncols <= 1);
                        let is_row = (s[1] == 1 || ncols <= 1)
                            && (s[0] == ncols as i64 || nrows <= 1);
                        if is_col {
                            MatrixOrder::ColMajor
                        } else if is_row {
                            MatrixOrder::RowMajor
                        } else {
                            return Err(PyValueError::new_err(format!(
                                "CUDA 2D DLPack tensor must be C- or F-contiguous (shape={shape:?}, strides={s:?})"
                            )));
                        }
                    }
                }
            };
            Ok(ImportedDlTensor::CudaContiguous {
                ptr: byte_ptr as u64,
                device_id: dl_tensor_ref.device.device_id,
                dtype,
                shape,
                order,
                _guard: guard,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported DLPack device_type={other} (supported: kDLCPU=1, kDLCUDA=2)"
        ))),
    }
}
