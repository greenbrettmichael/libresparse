"""libresparse: Portable GPU sparse & dense linear solvers with zero-copy DLPack v1.0 interop."""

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
    NllsReport,
    NystromResult,
    Preconditioner,
    SellCsMatrix,
    SolveReport,
    SparseCholesky,
    SparseLdlt,
    SparseLu,
    SparseQr,
    TtResult,
    TuckerResult,
    bicgstab,
    cp_als,
    cur_decomp,
    eval_robust_loss_and_weights,
    gmres,
    hosvd,
    interpolative_decomp,
    jfnk_solve,
    lobpcg,
    minres,
    mttkrp,
    nlls_dogleg_solve,
    nlls_lm_solve,
    nystrom_approx,
    nystrom_pcg,
    pcg,
    rsvd,
    tt_round,
    tt_svd,
    tucker_hooi,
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
    "NllsReport",
    "NystromResult",
    "Preconditioner",
    "SellCsMatrix",
    "SolveReport",
    "SparseCholesky",
    "SparseLdlt",
    "SparseLu",
    "SparseQr",
    "TtResult",
    "TuckerResult",
    "bicgstab",
    "cp_als",
    "cur_decomp",
    "eval_robust_loss_and_weights",
    "from_dlpack",
    "gmres",
    "hosvd",
    "interpolative_decomp",
    "jfnk_solve",
    "lobpcg",
    "minres",
    "mttkrp",
    "nlls_dogleg_solve",
    "nlls_lm_solve",
    "nystrom_approx",
    "nystrom_pcg",
    "pcg",
    "rsvd",
    "tt_round",
    "tt_svd",
    "tucker_hooi",
]
