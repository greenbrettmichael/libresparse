"""libresparse: Portable GPU sparse and dense linear solvers with zero-copy DLPack v1.0 interop.

``libresparse`` provides high-performance GPU-accelerated sparse and dense linear algebra
for Python, powered by a Rust + CubeCL backend targeting NVIDIA CUDA, Vulkan SPIR-V
(``wgpu-spirv``), and WebGPU/WGSL (``wgpu``).

Execution Context & Precision Rules
-----------------------------------
Create a ``Context`` before allocating GPU containers:

- ``Context("auto")`` selects CUDA when compiled with the ``cuda`` feature, otherwise WGPU.
- ``"cuda"`` and ``"wgpu-spirv"`` support both ``float32`` and ``float64`` (``ctx.supports_f64 == True``).
- ``"wgpu"`` (WGSL) supports ``float32`` only (``ctx.supports_f64 == False``).

Core Functional Areas
---------------------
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

from libresparse._libresparse import (
    AdmmQpReport,
    AdmmQpSolver,
    AndersonAccelerator,
    AndersonReport,
    BlockedEllMatrix,
    Context,
    CpResult,
    CsrMatrix,
    CurResult,
    DenseMatrix,
    DenseTensor,
    DeviceVec,
    IdResult,
    JfnkReport,
    MultiGpuContext,
    MultiGpuSparseCholesky,
    MultiGpuSparseLdlt,
    MultiGpuSparseLu,
    NllsReport,
    NystromResult,
    Preconditioner,
    RefinementReport,
    SellCsMatrix,
    SolveReport,
    SparseCholesky,
    SparseLdlt,
    SparseLu,
    SparseQr,
    TensorCoreCapabilities,
    TraceResult,
    TtResult,
    TuckerResult,
    XTraceDiagResult,
    bicgstab,
    cp_als,
    csr_sddmm_mixed,
    csr_spmm_mixed,
    cuda_device_count,
    cuda_peer_matrix,
    cur_decomp,
    eval_robust_loss_and_weights,
    gemm_mixed,
    gmres,
    hosvd,
    hutchpp_trace,
    hutchpp_trace_expmv,
    hutchpp_trace_fun,
    interpolative_decomp,
    jfnk_solve,
    lobpcg,
    mg_bicgstab_solve,
    mg_csr_spmm,
    mg_csr_spmv,
    mg_gmres_solve,
    mg_pcg_solve,
    minres,
    mixed_precision_dense_cholesky_lowp_solve,
    mixed_precision_dense_lu_lowp_solve,
    mixed_precision_sparse_cholesky_lowp_solve,
    mixed_precision_sparse_lu_lowp_solve,
    mpi_is_available,
    mttkrp,
    nlls_dogleg_solve,
    nlls_lm_solve,
    nystrom_approx,
    nystrom_pcg,
    pcg,
    rsvd,
    supports_tensor_core,
    tensor_core_capabilities,
    tt_round,
    tt_svd,
    tucker_hooi,
    xtrace,
    xtrace_diag,
)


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
