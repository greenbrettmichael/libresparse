"""libresparse: Portable GPU sparse & dense linear solvers with zero-copy DLPack v1.0 interop."""

from libresparse._libresparse import (
    BlockedEllMatrix,
    Context,
    CsrMatrix,
    DenseMatrix,
    DeviceVec,
    Preconditioner,
    SellCsMatrix,
    SolveReport,
    SparseCholesky,
    SparseLdlt,
    SparseLu,
    SparseQr,
    bicgstab,
    gmres,
    lobpcg,
    minres,
    pcg,
    rsvd,
)


def from_dlpack(ctx: Context, obj):
    """Import a 1D or 2D DLPack tensor as a GPU ``DeviceVec`` or ``DenseMatrix``."""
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
    "BlockedEllMatrix",
    "Context",
    "CsrMatrix",
    "DenseMatrix",
    "DeviceVec",
    "Preconditioner",
    "SellCsMatrix",
    "SolveReport",
    "SparseCholesky",
    "SparseLdlt",
    "SparseLu",
    "SparseQr",
    "bicgstab",
    "from_dlpack",
    "gmres",
    "lobpcg",
    "minres",
    "pcg",
    "rsvd",
]
