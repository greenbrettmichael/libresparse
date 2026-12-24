"""libresparse: Portable GPU sparse and dense linear solvers with zero-copy DLPack v1.0 interop.

``libresparse`` provides high-performance GPU-accelerated sparse and dense linear algebra
for Python, powered by a Rust + CubeCL backend targeting all five GPU flavors:

- **NVIDIA CUDA** (``libresparse-cuda``, ``pip install "libresparse[cuda]"``)
- **AMD HIP / ROCm** (``libresparse-hip``, ``pip install "libresparse[hip]"``)
- **Apple Metal** (``libresparse-metal``, ``pip install "libresparse[metal]"``; default on macOS)
- **Vulkan SPIR-V** (``libresparse-spirv``, ``pip install "libresparse[spirv]"``; default on Linux/Windows)
- **WebGPU / WGSL** (``libresparse-webgpu``, ``pip install "libresparse[webgpu]"``)

Multiple backend flavor packages can be installed side-by-side without file conflicts.
Set ``LIBRESPARSE_BACKEND`` (e.g. ``cuda``, ``hip``, ``metal``, ``spirv``, or ``webgpu``)
before importing ``libresparse`` to force a specific installed flavor.

Execution Context & Precision Rules
-----------------------------------
Create a ``Context`` before allocating GPU containers:

- ``Context("auto")`` selects the highest-priority compiled backend
  (CUDA → HIP/ROCm → Metal → Vulkan SPIR-V → WebGPU/WGSL).
- ``"cuda"``, ``"hip"``/``"rocm"``, and ``"spirv"``/``"vulkan"``/``"wgpu-spirv"``
  support both ``float32`` and ``float64`` (``ctx.supports_f64 == True``).
- ``"metal"``/``"metal-native"``/``"wgpu-msl"`` and ``"webgpu"``/``"wgpu"``
  support ``float32`` (``ctx.supports_f64 == False``).

Core Functional Areas
---------------------
- **Backend Introspection**:
  ``available_backends``, ``active_flavor``, ``installed_flavors``.
- **GPU Containers & Zero-Copy DLPack v1.0**:
  ``Context``, ``DeviceVec``, ``DenseMatrix``, ``from_dlpack`` — interoperate with PyTorch,
  CuPy, JAX, and NumPy without host round-trips on CUDA.
- **Sparse Matrix Formats & SpBLAS**:
  ``CsrMatrix`` (SciPy ``csr``/``csc``/``coo``/``bsr`` interop, ``spmv``, ``spmm``,
  ``sddmm_inplace``, ``spsm``), ``SellCsMatrix`` (SELL-C-σ for high-bandwidth SpMV/SpMM),
  and ``BlockedEllMatrix`` (CUSPARSE Blocked-ELL for block-structured FEM/CFD systems).
- **Sparse Direct Solvers (Analyze-Once / Refactorize-Many)**:
  ``SparseCholesky`` (SPD, ``P A Pᵀ = L Lᵀ``), ``SparseLdlt`` (symmetric indefinite,
  ``P A Pᵀ = L D Lᵀ``), ``SparseLu`` (general nonsymmetric, ``P A Q = L U``), and
  ``SparseQr`` (rectangular/least-squares, ``A P = Q R``).
- **GPU Preconditioners & Iterative Krylov Solvers**:
  ``Preconditioner`` (``amg``, ``schwarz``, ``ilu0``, ``ic0``, ``jacobi``, ``nystrom``),
  ``SolveReport``, ``pcg``, ``gmres``, ``bicgstab``, ``minres``, ``nystrom_pcg``.
- **Spectral, Randomized & Stochastic Matrix Algorithms**:
  ``lobpcg``, ``rsvd``, ``nystrom_approx``, ``interpolative_decomp``, ``cur_decomp``,
  ``hutchpp_trace``, ``hutchpp_trace_fun``, ``hutchpp_trace_expmv``, ``xtrace``,
  ``xtrace_diag``.
- **Tensor Decompositions**:
  ``DenseTensor``, ``hosvd``, ``tucker_hooi``, ``cp_als``, ``tt_svd``, ``tt_round``,
  ``mttkrp``.
- **Nonlinear Solvers & Optimization**:
  ``nlls_lm_solve``, ``nlls_dogleg_solve``, ``eval_robust_loss_and_weights``,
  ``jfnk_solve``, ``AndersonAccelerator``, ``AdmmQpSolver``.
- **Hardware Tensor Core Mixed-Precision**:
  ``tensor_core_capabilities``, ``supports_tensor_core``, ``gemm_mixed``,
  ``csr_spmm_mixed``, ``csr_sddmm_mixed``, ``mixed_precision_*_lowp_solve``.
- **Multi-GPU & Distributed Linear Algebra**:
  ``MultiGpuContext``, ``MultiGpuSparseCholesky``, ``MultiGpuSparseLdlt``,
  ``MultiGpuSparseLu``, ``mg_csr_spmv``, ``mg_csr_spmm``, ``mg_pcg_solve``,
  ``mg_gmres_solve``, ``mg_bicgstab_solve``.

Examples
--------
>>> import numpy as np
>>> import scipy.sparse as sp
>>> import libresparse as ls
>>> ctx = ls.Context("auto")
>>> A_sp = sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(100, 100), format="csr")
>>> A = ls.CsrMatrix.from_scipy(ctx, A_sp)
>>> b = ls.DeviceVec.from_numpy(ctx, np.ones(100, dtype=np.float64))
>>> M = ls.Preconditioner.amg(A)
>>> x, report = ls.pcg(A, b, precond=M, rtol=1e-10)
>>> assert report.converged
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from types import ModuleType

__version__ = "0.1.0"

_FLAVOR_PACKAGES: tuple[tuple[str, str], ...] = (
    ("cuda", "libresparse_cuda._libresparse"),
    ("hip", "libresparse_hip._libresparse"),
    ("metal", "libresparse_metal._libresparse"),
    ("spirv", "libresparse_spirv._libresparse"),
    ("webgpu", "libresparse_webgpu._libresparse"),
)

_FLAVOR_ALIASES: dict[str, str] = {
    "cuda": "cuda",
    "hip": "hip",
    "rocm": "hip",
    "metal": "metal",
    "metal-native": "metal",
    "wgpu-msl": "metal",
    "spirv": "spirv",
    "vulkan": "spirv",
    "wgpu-spirv": "spirv",
    "webgpu": "webgpu",
    "wgpu": "webgpu",
}


def _spec_exists(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def installed_flavors() -> list[str]:
    """Return the list of installed native backend flavors discoverable in this environment.

    Returns
    -------
    list[str]
        Zero or more of ``"local"``, ``"cuda"``, ``"hip"``, ``"metal"``,
        ``"spirv"``, and ``"webgpu"``.
    """
    found: list[str] = []
    if _spec_exists("libresparse._libresparse"):
        found.append("local")
    for flavor, mod_name in _FLAVOR_PACKAGES:
        if _spec_exists(mod_name):
            found.append(flavor)
    return found


def _load_native_extension() -> tuple[str, ModuleType]:
    errors: list[str] = []
    requested = (
        os.environ.get("LIBRESPARSE_BACKEND")
        or os.environ.get("LIBRESPARSE_FLAVOR")
        or ""
    ).strip().lower()

    if requested and requested != "auto":
        canonical = _FLAVOR_ALIASES.get(requested)
        if canonical is None:
            valid = ", ".join(sorted(_FLAVOR_ALIASES))
            raise ImportError(
                f"Unknown LIBRESPARSE_BACKEND={requested!r}. "
                f"Expected 'auto' or one of: {valid}."
            )
        mod_name = dict(_FLAVOR_PACKAGES)[canonical]
        try:
            return canonical, importlib.import_module(mod_name)
        except (ImportError, OSError) as exc:
            errors.append(f"{mod_name}: {exc}")
        try:
            return "local", importlib.import_module("libresparse._libresparse")
        except (ImportError, OSError) as exc:
            errors.append(f"libresparse._libresparse: {exc}")
        raise ImportError(
            f"Requested libresparse backend flavor {canonical!r} is not installed. "
            f"Install it with `pip install libresparse-{canonical}` (or `pip install \"libresparse[{canonical}]\"`). "
            f"Details: {'; '.join(errors)}"
        )

    # Prefer an in-tree / editable local extension when present (e.g. `maturin develop`).
    if _spec_exists("libresparse._libresparse"):
        try:
            return "local", importlib.import_module("libresparse._libresparse")
        except (ImportError, OSError) as exc:
            errors.append(f"libresparse._libresparse: {exc}")

    for flavor, mod_name in _FLAVOR_PACKAGES:
        if _spec_exists(mod_name):
            try:
                return flavor, importlib.import_module(mod_name)
            except (ImportError, OSError) as exc:
                errors.append(f"{mod_name}: {exc}")

    detail = f" Import attempts failed: {'; '.join(errors)}" if errors else ""
    raise ImportError(
        "No compiled libresparse GPU backend package is installed. "
        "Install one of the flavor packages for your GPU:\n"
        "  - NVIDIA CUDA:   pip install 'libresparse[cuda]'   (or libresparse-cuda)\n"
        "  - AMD HIP/ROCm:  pip install 'libresparse[hip]'    (or libresparse-hip)\n"
        "  - Apple Metal:   pip install 'libresparse[metal]'  (or libresparse-metal)\n"
        "  - Vulkan SPIR-V: pip install 'libresparse[spirv]'  (or libresparse-spirv)\n"
        "  - WebGPU/WGSL:   pip install 'libresparse[webgpu]' (or libresparse-webgpu)"
        + detail
    )


_ACTIVE_FLAVOR, _libresparse = _load_native_extension()


def active_flavor() -> str:
    """Return the active native wheel flavor loaded by ``libresparse``.

    Returns
    -------
    str
        One of ``"local"``, ``"cuda"``, ``"hip"``, ``"metal"``, ``"spirv"``,
        or ``"webgpu"``.
    """
    return _ACTIVE_FLAVOR


AdmmQpReport = _libresparse.AdmmQpReport
AdmmQpSolver = _libresparse.AdmmQpSolver
AndersonAccelerator = _libresparse.AndersonAccelerator
AndersonReport = _libresparse.AndersonReport
BlockedEllMatrix = _libresparse.BlockedEllMatrix
Context = _libresparse.Context
CpResult = _libresparse.CpResult
CsrMatrix = _libresparse.CsrMatrix
CurResult = _libresparse.CurResult
DenseMatrix = _libresparse.DenseMatrix
DenseTensor = _libresparse.DenseTensor
DeviceVec = _libresparse.DeviceVec
IdResult = _libresparse.IdResult
JfnkReport = _libresparse.JfnkReport
MultiGpuContext = _libresparse.MultiGpuContext
MultiGpuSparseCholesky = _libresparse.MultiGpuSparseCholesky
MultiGpuSparseLdlt = _libresparse.MultiGpuSparseLdlt
MultiGpuSparseLu = _libresparse.MultiGpuSparseLu
NllsReport = _libresparse.NllsReport
NystromResult = _libresparse.NystromResult
Preconditioner = _libresparse.Preconditioner
RefinementReport = _libresparse.RefinementReport
SellCsMatrix = _libresparse.SellCsMatrix
SolveReport = _libresparse.SolveReport
SparseCholesky = _libresparse.SparseCholesky
SparseLdlt = _libresparse.SparseLdlt
SparseLu = _libresparse.SparseLu
SparseQr = _libresparse.SparseQr
TensorCoreCapabilities = _libresparse.TensorCoreCapabilities
TraceResult = _libresparse.TraceResult
TtResult = _libresparse.TtResult
TuckerResult = _libresparse.TuckerResult
XTraceDiagResult = _libresparse.XTraceDiagResult
available_backends = _libresparse.available_backends
bicgstab = _libresparse.bicgstab
cp_als = _libresparse.cp_als
csr_sddmm_mixed = _libresparse.csr_sddmm_mixed
csr_spmm_mixed = _libresparse.csr_spmm_mixed
cuda_device_count = _libresparse.cuda_device_count
cuda_peer_matrix = _libresparse.cuda_peer_matrix
cur_decomp = _libresparse.cur_decomp
eval_robust_loss_and_weights = _libresparse.eval_robust_loss_and_weights
gemm_mixed = _libresparse.gemm_mixed
gmres = _libresparse.gmres
hosvd = _libresparse.hosvd
hutchpp_trace = _libresparse.hutchpp_trace
hutchpp_trace_expmv = _libresparse.hutchpp_trace_expmv
hutchpp_trace_fun = _libresparse.hutchpp_trace_fun
interpolative_decomp = _libresparse.interpolative_decomp
jfnk_solve = _libresparse.jfnk_solve
lobpcg = _libresparse.lobpcg
mg_bicgstab_solve = _libresparse.mg_bicgstab_solve
mg_csr_spmm = _libresparse.mg_csr_spmm
mg_csr_spmv = _libresparse.mg_csr_spmv
mg_gmres_solve = _libresparse.mg_gmres_solve
mg_pcg_solve = _libresparse.mg_pcg_solve
minres = _libresparse.minres
mixed_precision_dense_cholesky_lowp_solve = (
    _libresparse.mixed_precision_dense_cholesky_lowp_solve
)
mixed_precision_dense_lu_lowp_solve = _libresparse.mixed_precision_dense_lu_lowp_solve
mixed_precision_sparse_cholesky_lowp_solve = (
    _libresparse.mixed_precision_sparse_cholesky_lowp_solve
)
mixed_precision_sparse_lu_lowp_solve = _libresparse.mixed_precision_sparse_lu_lowp_solve
mpi_is_available = _libresparse.mpi_is_available
mttkrp = _libresparse.mttkrp
nlls_dogleg_solve = _libresparse.nlls_dogleg_solve
nlls_lm_solve = _libresparse.nlls_lm_solve
nystrom_approx = _libresparse.nystrom_approx
nystrom_pcg = _libresparse.nystrom_pcg
pcg = _libresparse.pcg
rsvd = _libresparse.rsvd
supports_tensor_core = _libresparse.supports_tensor_core
tensor_core_capabilities = _libresparse.tensor_core_capabilities
tt_round = _libresparse.tt_round
tt_svd = _libresparse.tt_svd
tucker_hooi = _libresparse.tucker_hooi
xtrace = _libresparse.xtrace
xtrace_diag = _libresparse.xtrace_diag


def from_dlpack(ctx: Context, obj):
    """Import a 1D or 2D DLPack tensor as a GPU ``DeviceVec`` or ``DenseMatrix``.

    Dispatches automatically on tensor rank: 1D inputs are imported via
    ``DeviceVec.from_dlpack`` and 2D inputs via ``DenseMatrix.from_dlpack``.
    Accepts any object implementing the DLPack v1.0 or legacy protocol
    (``__dlpack__``) — including PyTorch CUDA/CPU tensors, CuPy arrays, JAX
    arrays, NumPy arrays, and ``libresparse`` containers — as well as raw
    DLPack ``PyCapsule`` objects.

    On CUDA contexts, contiguous 1D CUDA tensors and Fortran-contiguous
    (column-major) 2D CUDA tensors are transferred directly GPU-to-GPU via
    ``cuMemcpyDtoD_v2`` with zero host round-trip. Row-major 2D CUDA tensors
    and CPU tensors are automatically converted to column-major layout for
    ``DenseMatrix``.

    Parameters
    ----------
    ctx : Context
        Target GPU execution context receiving the imported tensor.
    obj : object
        Any 1D or 2D array/tensor object exposing ``__dlpack__`` (with
        ``float32`` or ``float64`` single-lane IEEE dtype), or an unconsumed
        DLPack ``PyCapsule``.

    Returns
    -------
    DeviceVec or DenseMatrix
        A GPU-resident ``DeviceVec`` if ``obj`` is 1D, or a column-major
        ``DenseMatrix`` if ``obj`` is 2D, matching the input dtype and residing
        on ``ctx``.

    Raises
    ------
    TypeError
        If ``obj`` does not implement ``__dlpack__`` and is not a ``PyCapsule``.
    ValueError
        If the tensor rank is not 1 or 2, the dtype is not ``float32`` or
        ``float64``, the CUDA tensor is non-contiguous, the CUDA device ordinal
        does not match ``ctx``, the device type is unsupported, or the capsule
        was already consumed.
    BufferError
        If a DLPack capsule contains a null managed tensor pointer.
    RuntimeError
        If ``float64`` is requested on a WGSL WGPU context without ``float64``
        support, or if a CUDA DLPack tensor is imported when compiled without
        the ``cuda`` feature.

    Notes
    -----
    When passing a raw ``PyCapsule`` without ``ndim`` or ``shape`` attributes,
    this helper first attempts 1D import and falls back to 2D import; note that
    DLPack capsules are single-use per specification, so passing the producer
    tensor object (which exposes ``ndim``/``shape``) is recommended over passing
    a raw capsule.

    Examples
    --------
    >>> import numpy as np
    >>> import libresparse as ls
    >>> ctx = ls.Context("auto")
    >>> v = ls.from_dlpack(ctx, np.array([1.0, 2.0, 3.0], dtype=np.float32))
    >>> isinstance(v, ls.DeviceVec)
    True
    >>> m = ls.from_dlpack(ctx, np.eye(4, dtype=np.float32))
    >>> isinstance(m, ls.DenseMatrix)
    True
    """
    ndim = getattr(obj, "ndim", None)
    if ndim is None and hasattr(obj, "shape"):
        ndim = len(obj.shape)
    if ndim == 1:
        return DeviceVec.from_dlpack(ctx, obj)
    if ndim == 2:
        return DenseMatrix.from_dlpack(ctx, obj)
    # Fallback when given a raw PyCapsule: try 1D then 2D.
    try:
        return DeviceVec.from_dlpack(ctx, obj)
    except ValueError:
        return DenseMatrix.from_dlpack(ctx, obj)


__all__ = [
    "__version__",
    "AdmmQpReport",
    "AdmmQpSolver",
    "AndersonAccelerator",
    "AndersonReport",
    "BlockedEllMatrix",
    "Context",
    "CpResult",
    "CsrMatrix",
    "CurResult",
    "DenseMatrix",
    "DenseTensor",
    "DeviceVec",
    "IdResult",
    "JfnkReport",
    "MultiGpuContext",
    "MultiGpuSparseCholesky",
    "MultiGpuSparseLdlt",
    "MultiGpuSparseLu",
    "NllsReport",
    "NystromResult",
    "Preconditioner",
    "RefinementReport",
    "SellCsMatrix",
    "SolveReport",
    "SparseCholesky",
    "SparseLdlt",
    "SparseLu",
    "SparseQr",
    "TensorCoreCapabilities",
    "TraceResult",
    "TtResult",
    "TuckerResult",
    "XTraceDiagResult",
    "active_flavor",
    "available_backends",
    "bicgstab",
    "cp_als",
    "csr_sddmm_mixed",
    "csr_spmm_mixed",
    "cuda_device_count",
    "cuda_peer_matrix",
    "cur_decomp",
    "eval_robust_loss_and_weights",
    "from_dlpack",
    "gemm_mixed",
    "gmres",
    "hosvd",
    "hutchpp_trace",
    "hutchpp_trace_expmv",
    "hutchpp_trace_fun",
    "installed_flavors",
    "interpolative_decomp",
    "jfnk_solve",
    "lobpcg",
    "mg_bicgstab_solve",
    "mg_csr_spmm",
    "mg_csr_spmv",
    "mg_gmres_solve",
    "mg_pcg_solve",
    "minres",
    "mixed_precision_dense_cholesky_lowp_solve",
    "mixed_precision_dense_lu_lowp_solve",
    "mixed_precision_sparse_cholesky_lowp_solve",
    "mixed_precision_sparse_lu_lowp_solve",
    "mpi_is_available",
    "mttkrp",
    "nlls_dogleg_solve",
    "nlls_lm_solve",
    "nystrom_approx",
    "nystrom_pcg",
    "pcg",
    "rsvd",
    "supports_tensor_core",
    "tensor_core_capabilities",
    "tt_round",
    "tt_svd",
    "tucker_hooi",
    "xtrace",
    "xtrace_diag",
]
