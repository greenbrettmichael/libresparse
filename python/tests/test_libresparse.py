"""End-to-end test suite for the `libresparse` Python bindings + DLPack v1.0 interop."""

import ctypes
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import libresparse as ls


def make_poisson_2d(nx: int, ny: int, dtype=np.float64) -> sp.csr_matrix:
    """2D 5-point Dirichlet Poisson SPD matrix of size nx*ny."""
    n = nx * ny
    rows, cols, data = [], [], []
    for iy in range(ny):
        for ix in range(nx):
            i = iy * nx + ix
            rows.append(i)
            cols.append(i)
            data.append(4.0)
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < nx and 0 <= jy < ny:
                    rows.append(i)
                    cols.append(jy * nx + jx)
                    data.append(-1.0)
    return sp.csr_matrix(
        (np.asarray(data, dtype=dtype), (rows, cols)), shape=(n, n)
    )


def make_high_contrast_2d(nx: int, ny: int, contrast: float = 1e6) -> sp.csr_matrix:
    """2D heterogeneous elliptic PDE with high-contrast conductive stripes."""
    n = nx * ny
    kappa = np.ones((ny, nx), dtype=np.float64)
    for iy in range(ny):
        for ix in range(nx):
            if (iy % 5 == 2 and ix % 6 != 0) or (ix % 6 == 3 and 2 <= iy < ny - 2):
                kappa[iy, ix] = contrast

    rows, cols, data = [], [], []
    for iy in range(ny):
        for ix in range(nx):
            i = iy * nx + ix
            diag = 0.0
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < nx and 0 <= jy < ny:
                    w = 2.0 * kappa[iy, ix] * kappa[jy, jx] / (kappa[iy, ix] + kappa[jy, jx])
                    rows.append(i)
                    cols.append(jy * nx + jx)
                    data.append(-w)
                    diag += w
                else:
                    diag += kappa[iy, ix]
            rows.append(i)
            cols.append(i)
            data.append(diag)
    return sp.csr_matrix((np.asarray(data, dtype=np.float64), (rows, cols)), shape=(n, n))


@pytest.fixture(scope="module")
def ctx():
    import os

    backend = os.environ.get("LIBRESPARSE_BACKEND", "auto")
    c = ls.Context(backend)
    assert c.backend in ("cuda", "hip", "metal", "metal-native", "wgpu", "wgpu-spirv")
    assert len(ls.available_backends()) >= 1
    assert ls.active_flavor() in ("local", "cuda", "hip", "metal", "spirv", "webgpu")
    assert len(ls.installed_flavors()) >= 1
    return c


def test_context_and_vectors(ctx):
    for dtype in (np.float32, np.float64):
        if dtype is np.float64 and not ctx.supports_f64:
            continue
        x_np = np.linspace(-2.5, 3.5, 64, dtype=dtype)
        x_dev = ls.DeviceVec.from_numpy(ctx, x_np)
        assert len(x_dev) == 64
        assert x_dev.shape == (64,)
        assert x_dev.dtype == ("float64" if dtype is np.float64 else "float32")
        np.testing.assert_allclose(x_dev.to_numpy(), x_np, rtol=0, atol=0)

        z = ls.DeviceVec.zeros(ctx, 17, dtype=x_dev.dtype)
        np.testing.assert_array_equal(z.to_numpy(), np.zeros(17, dtype=dtype))

    # DenseMatrix C-order and F-order round-trip
    rng = np.random.default_rng(42)
    for dtype in (np.float32, np.float64):
        if dtype is np.float64 and not ctx.supports_f64:
            continue
        m_c = np.ascontiguousarray(rng.standard_normal((13, 7)).astype(dtype))
        m_f = np.asfortranarray(m_c)
        dm_c = ls.DenseMatrix.from_numpy(ctx, m_c)
        dm_f = ls.DenseMatrix.from_numpy(ctx, m_f)
        assert dm_c.shape == (13, 7)
        np.testing.assert_allclose(dm_c.to_numpy(), m_c, rtol=0, atol=0)
        np.testing.assert_allclose(dm_f.to_numpy(), m_f, rtol=0, atol=0)
    ctx.sync()


def test_dlpack_v1_roundtrip(ctx):
    """Verify DLPack v1.0 protocol: numpy <-> GPU DeviceVec/DenseMatrix AND zero-copy GPU <-> GPU."""
    # 1. NumPy -> libresparse via DLPack (both 1D and 2D, C-order and F-order)
    x_np = np.arange(1, 33, dtype=np.float64 if ctx.supports_f64 else np.float32)
    x_gpu = ls.from_dlpack(ctx, x_np)
    assert isinstance(x_gpu, ls.DeviceVec)
    np.testing.assert_allclose(x_gpu.to_numpy(), x_np)

    a_c = np.ascontiguousarray(
        np.arange(1, 25, dtype=x_np.dtype).reshape(6, 4)
    )
    a_f = np.asfortranarray(a_c)
    da_c = ls.from_dlpack(ctx, a_c)
    da_f = ls.from_dlpack(ctx, a_f)
    assert isinstance(da_c, ls.DenseMatrix)
    np.testing.assert_allclose(da_c.to_numpy(), a_c)
    np.testing.assert_allclose(da_f.to_numpy(), a_f)

    # 2. Check __dlpack_device__ and DLPack v1.0 versioned capsule export
    dev_type, dev_id = x_gpu.__dlpack_device__()
    if ctx.backend == "cuda":
        assert dev_type == 2  # kDLCUDA
        assert dev_id == 0
    else:
        assert dev_type == 1  # kDLCPU

    # Inspect capsule name for DLPack v1.0 (`dltensor_versioned`) vs legacy (`dltensor`)
    pycapsule_get_name = ctypes.pythonapi.PyCapsule_GetName
    pycapsule_get_name.argtypes = [ctypes.py_object]
    pycapsule_get_name.restype = ctypes.c_char_p

    cap_v1 = x_gpu.__dlpack__(max_version=(1, 0))
    assert pycapsule_get_name(cap_v1) == b"dltensor_versioned"
    # Consume cap_v1 back into libresparse (GPU-to-GPU D2D on CUDA, zero host staging!)
    x_gpu_rt = ls.DeviceVec.from_dlpack(ctx, cap_v1)
    np.testing.assert_allclose(x_gpu_rt.to_numpy(), x_np)

    # Same GPU-to-GPU DLPack v1.0 round-trip for 2D DenseMatrix
    cap_mat_v1 = da_f.__dlpack__(max_version=(1, 0))
    assert pycapsule_get_name(cap_mat_v1) == b"dltensor_versioned"
    da_rt = ls.DenseMatrix.from_dlpack(ctx, cap_mat_v1)
    np.testing.assert_allclose(da_rt.to_numpy(), a_f)

    # Legacy DLPack capsule (max_version=None)
    cap_legacy = x_gpu.__dlpack__()
    assert pycapsule_get_name(cap_legacy) == b"dltensor"
    x_gpu_leg = ls.DeviceVec.from_dlpack(ctx, cap_legacy)
    np.testing.assert_allclose(x_gpu_leg.to_numpy(), x_np)

    # Export to CPU via dl_device=(1, 0) for np.from_dlpack interop
    cap_cpu = x_gpu.__dlpack__(max_version=(1, 0), dl_device=(1, 0))
    assert pycapsule_get_name(cap_cpu) == b"dltensor_versioned"
    x_via_cpu_dlpack = ls.DeviceVec.from_dlpack(ctx, cap_cpu)
    np.testing.assert_allclose(x_via_cpu_dlpack.to_numpy(), x_np)

    if ctx.backend != "cuda":
        # On CPU-backed DLPack devices, np.from_dlpack directly consumes the object
        np.testing.assert_allclose(np.from_dlpack(x_gpu), x_np)
        np.testing.assert_allclose(np.from_dlpack(da_f), a_f)


def test_sparse_formats_and_blas(ctx):
    """Test CsrMatrix (scipy interop, SpMV, SpMM, SDDMM, SpSM), SellCsMatrix, BlockedEllMatrix."""
    dtype = np.float64 if ctx.supports_f64 else np.float32
    tol = 1e-11 if dtype is np.float64 else 1e-4
    rng = np.random.default_rng(7)

    a_sp = make_poisson_2d(10, 10, dtype=dtype)
    a_gpu = ls.CsrMatrix.from_scipy(ctx, a_sp)
    assert a_gpu.shape == a_sp.shape
    assert a_gpu.nnz == a_sp.nnz

    # Round-trip to scipy (also test CSC and COO inputs)
    a_rt = a_gpu.to_scipy()
    np.testing.assert_allclose(a_rt.toarray(), a_sp.toarray(), rtol=0, atol=0)
    a_from_csc = ls.CsrMatrix.from_scipy(ctx, a_sp.tocsc())
    np.testing.assert_allclose(a_from_csc.to_scipy().toarray(), a_sp.toarray())
    a_from_coo = ls.CsrMatrix.from_scipy(ctx, a_sp.tocoo())
    np.testing.assert_allclose(a_from_coo.to_scipy().toarray(), a_sp.toarray())

    x_np = rng.standard_normal(a_sp.shape[1]).astype(dtype)
    b_np = rng.standard_normal((a_sp.shape[1], 5)).astype(dtype)
    x_gpu = ls.DeviceVec.from_numpy(ctx, x_np)
    b_gpu = ls.DenseMatrix.from_numpy(ctx, b_np)

    # CSR SpMV & SpMM
    y_csr = a_gpu.spmv(x_gpu, alpha=1.5).to_numpy()
    np.testing.assert_allclose(y_csr, 1.5 * (a_sp @ x_np), rtol=tol, atol=tol)
    c_csr = a_gpu.spmm(b_gpu, alpha=-0.75).to_numpy()
    np.testing.assert_allclose(c_csr, -0.75 * (a_sp @ b_np), rtol=tol, atol=tol)

    # SELL-C-σ
    sell = a_gpu.to_sellcs(slice_size=32, sigma=64)
    assert sell.shape == a_sp.shape
    assert sell.fill_ratio >= 1.0
    np.testing.assert_allclose(sell.spmv(x_gpu, alpha=1.5).to_numpy(), y_csr, rtol=tol, atol=tol)
    np.testing.assert_allclose(sell.spmm(b_gpu, alpha=-0.75).to_numpy(), c_csr, rtol=tol, atol=tol)
    np.testing.assert_allclose(sell.to_csr().to_scipy().toarray(), a_sp.toarray(), rtol=tol, atol=tol)

    # Blocked-ELL from CSR and from scipy.sparse.bsr_matrix
    bell = a_gpu.to_blocked_ell(block_size=8)
    assert bell.shape == a_sp.shape
    assert bell.block_size == 8
    np.testing.assert_allclose(bell.spmv(x_gpu, alpha=1.5).to_numpy(), y_csr, rtol=tol, atol=tol)
    np.testing.assert_allclose(bell.spmm(b_gpu, alpha=-0.75).to_numpy(), c_csr, rtol=tol, atol=tol)
    np.testing.assert_allclose(bell.to_csr().to_scipy().toarray(), a_sp.toarray(), rtol=tol, atol=tol)

    bsr_sp = sp.bsr_matrix(a_sp[:64, :64], blocksize=(8, 8))
    bell_bsr = ls.BlockedEllMatrix.from_scipy_bsr(ctx, bsr_sp)
    x64 = rng.standard_normal(64).astype(dtype)
    np.testing.assert_allclose(
        bell_bsr.spmv(ls.DeviceVec.from_numpy(ctx, x64)).to_numpy(),
        bsr_sp @ x64,
        rtol=tol,
        atol=tol,
    )

    # SDDMM: C_ij = alpha * (A @ B)_ij * spy(C) + beta * C_ij
    u_np = rng.standard_normal((a_sp.shape[0], 6)).astype(dtype)
    v_np = rng.standard_normal((6, a_sp.shape[1])).astype(dtype)
    c_sddmm = ls.CsrMatrix.from_scipy(ctx, a_sp.copy())
    c_sddmm.sddmm_inplace(
        ls.DenseMatrix.from_numpy(ctx, u_np),
        ls.DenseMatrix.from_numpy(ctx, v_np),
        alpha=2.0,
        beta=0.5,
    )
    uv = u_np @ v_np
    mask = (a_sp.toarray() != 0).astype(dtype)
    expected_sddmm = 2.0 * uv * mask + 0.5 * a_sp.toarray()
    np.testing.assert_allclose(c_sddmm.to_scipy().toarray(), expected_sddmm, rtol=tol, atol=tol)

    # SpSM: L X = B where L is lower triangular
    l_sp = sp.tril(a_sp).tocsr()
    l_gpu = ls.CsrMatrix.from_scipy(ctx, l_sp)
    x_spsm = l_gpu.spsm(b_gpu, lower=True, unit_diag=False, alpha=1.0).to_numpy()
    np.testing.assert_allclose(l_sp @ x_spsm, b_np, rtol=tol * 10, atol=tol * 10)


def test_direct_solvers(ctx):
    """Test SparseCholesky, SparseLdlt, SparseLu, SparseQr (factorize + refactorize + solve)."""
    dtype = np.float64 if ctx.supports_f64 else np.float32
    tol = 1e-8 if dtype is np.float64 else 1e-3
    rng = np.random.default_rng(123)

    a_sp = make_poisson_2d(10, 10, dtype=dtype)
    n = a_sp.shape[0]
    x_true = rng.standard_normal(n).astype(dtype)
    b_np = a_sp @ x_true
    a_gpu = ls.CsrMatrix.from_scipy(ctx, a_sp)
    b_gpu = ls.DeviceVec.from_numpy(ctx, b_np)

    for solver_cls, ordering in [
        (ls.SparseCholesky, "amd"),
        (ls.SparseLdlt, "amd"),
        (ls.SparseLu, "colamd"),
        (ls.SparseQr, "colamd"),
    ]:
        solver = solver_cls.factorize(a_gpu, ordering=ordering)
        x_got = solver.solve(b_gpu).to_numpy()
        np.testing.assert_allclose(x_got, x_true, rtol=tol, atol=tol)

        # Refactorize with scaled matrix (same sparsity pattern)
        a2_sp = a_sp * 2.0
        b2_gpu = ls.DeviceVec.from_numpy(ctx, a2_sp @ x_true)
        solver.refactorize(ls.CsrMatrix.from_scipy(ctx, a2_sp))
        x2_got = solver.solve(b2_gpu).to_numpy()
        np.testing.assert_allclose(x2_got, x_true, rtol=tol, atol=tol)


def test_preconditioners_and_krylov(ctx):
    """Test AMG, Schwarz (1-level/Nicolaides/Spectral/SchurInterface), ILU0, IC0, Jacobi + Krylov."""
    dtype = np.float64 if ctx.supports_f64 else np.float32
    rtol = 1e-8 if dtype is np.float64 else 1e-4
    sol_tol = 1e-6 if dtype is np.float64 else 5e-3
    rng = np.random.default_rng(99)

    a_sp = make_poisson_2d(14, 14, dtype=dtype)
    n = a_sp.shape[0]
    x_true = rng.standard_normal(n).astype(dtype)
    b_np = a_sp @ x_true
    a_gpu = ls.CsrMatrix.from_scipy(ctx, a_sp)
    b_gpu = ls.DeviceVec.from_numpy(ctx, b_np)

    # PCG with AMG, IC0, Jacobi, and Schwarz (ScaledAdditive + Nicolaides, Exact SchurInterface)
    for prec in [
        ls.Preconditioner.amg(a_gpu),
        ls.Preconditioner.ic0(a_gpu),
        ls.Preconditioner.jacobi(a_gpu),
        ls.Preconditioner.schwarz(
            a_gpu, num_subdomains=4, overlap=1, variant="scaled_additive", coarse_space="nicolaides"
        ),
        ls.Preconditioner.schwarz(
            a_gpu, num_subdomains=4, overlap=0, variant="additive", coarse_space="schur_interface"
        ),
    ]:
        x_sol, rep = ls.pcg(a_gpu, b_gpu, precond=prec, rtol=rtol, max_iters=300)
        assert rep.converged, f"PCG failed for {prec}: {rep}"
        np.testing.assert_allclose(x_sol.to_numpy(), x_true, rtol=sol_tol, atol=sol_tol)

    # GMRES & BiCGSTAB with RAS + Spectral and ILU0
    ras = ls.Preconditioner.schwarz(
        a_gpu, num_subdomains=4, overlap=1, variant="restricted", coarse_space="spectral"
    )
    x_gm, rep_gm = ls.gmres(a_gpu, b_gpu, precond=ras, restart=30, rtol=rtol, max_iters=300)
    assert rep_gm.converged
    np.testing.assert_allclose(x_gm.to_numpy(), x_true, rtol=sol_tol, atol=sol_tol)

    ilu = ls.Preconditioner.ilu0(a_gpu)
    x_bi, rep_bi = ls.bicgstab(a_gpu, b_gpu, precond=ilu, rtol=rtol, max_iters=300)
    assert rep_bi.converged
    np.testing.assert_allclose(x_bi.to_numpy(), x_true, rtol=sol_tol, atol=sol_tol)

    x_mr, rep_mr = ls.minres(a_gpu, b_gpu, precond=ls.Preconditioner.jacobi(a_gpu), rtol=rtol, max_iters=300)
    assert rep_mr.converged
    np.testing.assert_allclose(x_mr.to_numpy(), x_true, rtol=sol_tol, atol=sol_tol)

    # High-contrast 1e6 PDE with 2-level Spectral Schwarz vs 1-level Schwarz
    if ctx.supports_f64:
        a_hc_sp = make_high_contrast_2d(32, 32, contrast=1e6)
        xhc = rng.standard_normal(a_hc_sp.shape[0])
        bhc = ls.DeviceVec.from_numpy(ctx, a_hc_sp @ xhc)
        a_hc = ls.CsrMatrix.from_scipy(ctx, a_hc_sp)
        p1 = ls.Preconditioner.schwarz(
            a_hc, num_subdomains=16, overlap=1, variant="scaled_additive", coarse_space="none"
        )
        p2 = ls.Preconditioner.schwarz(
            a_hc,
            num_subdomains=16,
            overlap=1,
            variant="scaled_additive",
            coarse_space="spectral",
            coarse_modes=4,
        )
        _, r1 = ls.pcg(a_hc, bhc, precond=p1, rtol=1e-10, max_iters=500)
        x2, r2 = ls.pcg(a_hc, bhc, precond=p2, rtol=1e-10, max_iters=500)
        assert r2.converged
        assert r2.iterations < r1.iterations
        np.testing.assert_allclose(x2.to_numpy(), xhc, rtol=1e-5, atol=1e-5)


def test_lobpcg_and_rsvd(ctx):
    """Test GPU LOBPCG eigensolver and Randomized SVD against SciPy/NumPy."""
    dtype = np.float64 if ctx.supports_f64 else np.float32
    a_sp = make_poisson_2d(10, 10, dtype=dtype)
    a_gpu = ls.CsrMatrix.from_scipy(ctx, a_sp)

    # Smallest 3 eigenvalues
    evals, evecs, nconv = ls.lobpcg(
        a_gpu, k=3, largest=False, tol=1e-6 if dtype is np.float64 else 1e-3, max_iter=300
    )
    assert nconv == 3
    ref_evals, _ = spla.eigsh(a_sp.astype(np.float64), k=3, which="SM")
    np.testing.assert_allclose(
        np.sort(evals), np.sort(ref_evals), rtol=1e-4 if dtype is np.float64 else 1e-2
    )
    assert evecs.shape == (a_sp.shape[0], 3)

    # Randomized SVD on a low-rank-ish sparse matrix
    rng = np.random.default_rng(11)
    m_sp = sp.random(60, 48, density=0.15, format="csr", random_state=11, dtype=dtype)
    m_gpu = ls.CsrMatrix.from_scipy(ctx, m_sp)
    u, s, vt = ls.rsvd(m_gpu, rank=6, oversampling=8, power_iters=4)
    assert u.shape == (60, 6)
    assert len(s) == 6
    assert vt.shape == (6, 48)
    _, s_ref, _ = np.linalg.svd(m_sp.toarray(), full_matrices=False)
    np.testing.assert_allclose(s.to_numpy()[:4], s_ref[:4], rtol=2e-2)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_nlls(ctx, dtype):
    if dtype is np.float64 and not ctx.supports_f64:
        pytest.skip("backend does not support float64")
    tol = 1e-7 if dtype is np.float64 else 1e-3

    # 1. Robust loss kernel (Cauchy, block_size=2)
    r_np = np.array([0.5, 0.0, 3.0, 0.0], dtype=dtype)
    r_gpu = ls.DeviceVec.from_numpy(ctx, r_np)
    cost, w_gpu = ls.eval_robust_loss_and_weights(r_gpu, block_size=2, loss="cauchy", delta=1.0)
    np.testing.assert_allclose(cost, 0.5 * (np.log(1.25) + np.log(10.0)), rtol=1e-5)
    np.testing.assert_allclose(
        w_gpu.to_numpy(),
        np.array([1.0 / np.sqrt(1.25), 1.0 / np.sqrt(1.25), 1.0 / np.sqrt(10.0), 1.0 / np.sqrt(10.0)], dtype=dtype),
        rtol=1e-5,
    )

    # 2. Rosenbrock with LM (dense) & Dogleg (sparse CSR)
    x0 = ls.DeviceVec.from_numpy(ctx, np.array([-1.2, 1.0], dtype=dtype))

    def res_fn(x_dev):
        x = x_dev.to_numpy()
        return np.array([1.0 - x[0], 10.0 * (x[1] - x[0] * x[0])], dtype=dtype)

    def jac_dense_fn(x_dev):
        x = x_dev.to_numpy()
        return np.array([[-1.0, 0.0], [-20.0 * x[0], 10.0]], dtype=dtype)

    def jac_csr_fn(x_dev):
        x = x_dev.to_numpy()
        j_sp = sp.csr_matrix(np.array([[-1.0, 0.0], [-20.0 * x[0], 10.0]], dtype=dtype))
        return ls.CsrMatrix.from_scipy(ctx, j_sp)

    gtol = 1e-11 if dtype is np.float64 else 1e-5
    x_lm, rep_lm = ls.nlls_lm_solve(x0, res_fn, jac_dense_fn, grad_tol=gtol, step_tol=gtol, cost_tol=gtol)
    assert rep_lm.converged
    np.testing.assert_allclose(x_lm.to_numpy(), [1.0, 1.0], atol=tol)

    x_dl, rep_dl = ls.nlls_dogleg_solve(x0, res_fn, jac_csr_fn, grad_tol=gtol, step_tol=gtol, cost_tol=gtol)
    assert rep_dl.converged
    np.testing.assert_allclose(x_dl.to_numpy(), [1.0, 1.0], atol=tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_jfnk_and_anderson(ctx, dtype):
    if dtype is np.float64 and not ctx.supports_f64:
        pytest.skip("backend does not support float64")
    tol = 1e-7 if dtype is np.float64 else 1e-3

    # 1. JFNK nonlinear root-finding: F(x0, x1) = [x0^2 + x1 - 3, x0 + x1^2 - 5] => (1, 2)
    x0 = ls.DeviceVec.from_numpy(ctx, np.array([0.5, 1.5], dtype=dtype))

    def f_sys(x_dev):
        x = x_dev.to_numpy()
        return np.array([x[0] * x[0] + x[1] - 3.0, x[0] + x[1] * x[1] - 5.0], dtype=dtype)

    def jvp_sys(x_dev, v_dev):
        x = x_dev.to_numpy()
        v = v_dev.to_numpy()
        return np.array([2.0 * x[0] * v[0] + v[1], v[0] + 2.0 * x[1] * v[1]], dtype=dtype)

    atol = 1e-10 if dtype is np.float64 else 1e-5
    x_fd, rep_fd = ls.jfnk_solve(x0, f_sys, atol=atol, rtol=atol)
    assert rep_fd.converged
    np.testing.assert_allclose(x_fd.to_numpy(), [1.0, 2.0], atol=tol)

    x_an, rep_an = ls.jfnk_solve(x0, f_sys, eval_jvp=jvp_sys, atol=atol, rtol=atol)
    assert rep_an.converged
    np.testing.assert_allclose(x_an.to_numpy(), [1.0, 2.0], atol=tol)

    # 2. GPU Anderson Acceleration: g(x) = [0.6*x0 + 0.1*x1 + 0.5, 0.1*x0 + 0.7*x1 + 0.4]
    def g_map(x_dev):
        x = x_dev.to_numpy()
        return np.array([0.6 * x[0] + 0.1 * x[1] + 0.5, 0.1 * x[0] + 0.7 * x[1] + 0.4], dtype=dtype)

    dt_str = "float64" if dtype is np.float64 else "float32"
    aa = ls.AndersonAccelerator(ctx, 2, dtype=dt_str, history=5, atol=atol, rtol=atol)
    x0_aa = ls.DeviceVec.from_numpy(ctx, np.zeros(2, dtype=dtype))
    x_aa, rep_aa = aa.solve(x0_aa, g_map)
    assert rep_aa.converged
    np.testing.assert_allclose(x_aa.to_numpy(), [19.0 / 11.0, 21.0 / 11.0], atol=tol)
    aa.reset()
    assert aa.depth == 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_admm_qp(ctx, dtype):
    if dtype is np.float64 and not ctx.supports_f64:
        pytest.skip("backend does not support float64")
    tol = 1e-6 if dtype is np.float64 else 1e-3

    p_sp = sp.csr_matrix(np.array([[4.0, 1.0], [1.0, 2.0]], dtype=dtype))
    a_sp = sp.csr_matrix(np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=dtype))
    p_gpu = ls.CsrMatrix.from_scipy(ctx, p_sp)
    a_gpu = ls.CsrMatrix.from_scipy(ctx, a_sp)
    q_gpu = ls.DeviceVec.from_numpy(ctx, np.array([1.0, 1.0], dtype=dtype))
    l_gpu = ls.DeviceVec.from_numpy(ctx, np.array([1.0, 0.0, 0.0], dtype=dtype))
    u_gpu = ls.DeviceVec.from_numpy(ctx, np.array([1.0, 0.7, 0.7], dtype=dtype))

    eps = 1e-7 if dtype is np.float64 else 1e-4
    qp = ls.AdmmQpSolver.setup(p_gpu, q_gpu, a_gpu, l_gpu, u_gpu, eps_abs=eps, eps_rel=eps, polish=True)
    assert qp.num_vars == 2
    assert qp.num_constraints == 3

    x, z, y, rep = qp.solve()
    assert rep.status == "solved"
    np.testing.assert_allclose(x.to_numpy(), [0.3, 0.7], atol=tol)
    np.testing.assert_allclose(z.to_numpy(), [1.0, 0.3, 0.7], atol=tol)

    # Zero-refactorization update_q + warm_start
    q2_gpu = ls.DeviceVec.from_numpy(ctx, np.array([1.05, 0.95], dtype=dtype))
    qp.update_q(q2_gpu)
    qp.warm_start(x, y)
    x2, _, _, rep2 = qp.solve()
    assert rep2.status == "solved"
    assert len(x2) == 2


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_nystrom_approx_and_pcg(ctx, dtype):
    if dtype is np.float64 and not ctx.supports_f64:
        pytest.skip("backend does not support float64")
    n = 128
    # Smooth 1D RBF kernel matrix K_{ij} = exp(-(t_i - t_j)^2 / (2 * 0.25^2))
    t = np.linspace(0.0, 1.0, n, dtype=dtype)
    diff = t[:, None] - t[None, :]
    k_host = np.exp(-0.5 * (diff / dtype(0.25)) ** 2).astype(dtype)
    k_gpu = ls.DenseMatrix.from_numpy(ctx, k_host)

    # 1. Gaussian & SRHT Nyström approximation on DenseMatrix
    for sketch in ("gaussian", "srht"):
        res = ls.nystrom_approx(k_gpu, rank=16, oversampling=8, sketch=sketch, seed=42)
        assert res.nrows == n
        assert res.rank == 16
        assert res.eigenvalues.to_numpy().shape == (16,)
        assert res.eigenvectors.shape == (n, 16)
        k_hat = res.reconstruct_dense().to_numpy()
        rel_err = np.linalg.norm(k_host - k_hat, "fro") / np.linalg.norm(k_host, "fro")
        assert rel_err < (1e-4 if dtype is np.float64 else 5e-3), f"{sketch} rel_err={rel_err}"

        # Effective dimension & apply
        x_np = np.sin(np.arange(n, dtype=dtype) * dtype(0.1))
        x_gpu = ls.DeviceVec.from_numpy(ctx, x_np)
        y_gpu = res.apply(x_gpu)
        np.testing.assert_allclose(
            y_gpu.to_numpy(),
            k_hat @ x_np,
            rtol=1e-4 if dtype is np.float64 else 1e-2,
            atol=1e-5 if dtype is np.float64 else 1e-2,
        )
        assert res.effective_dimension(1e-2) > 0.0

    # 2. Nyström-PCG on (K + mu*I) x = b
    mu = 1e-3
    x_true = np.cos(np.linspace(0.0, 3.0, n, dtype=dtype)).astype(dtype)
    b_host = (k_host @ x_true + dtype(mu) * x_true).astype(dtype)
    b_gpu = ls.DeviceVec.from_numpy(ctx, b_host)
    tol = 1e-9 if dtype is np.float64 else 1e-4
    x_sol, rep = ls.nystrom_pcg(k_gpu, b_gpu, mu=mu, rank=24, oversampling=8, seed=7, tol=tol, max_iters=100)
    assert rep.converged
    assert rep.iterations < 25
    np.testing.assert_allclose(
        x_sol.to_numpy(),
        x_true,
        rtol=1e-5 if dtype is np.float64 else 5e-2,
        atol=1e-5 if dtype is np.float64 else 5e-2,
    )

    # 3. Preconditioner.nystrom with CsrMatrix + pcg
    diags = [-np.ones(n - 1, dtype=dtype), 2.5 * np.ones(n, dtype=dtype), -np.ones(n - 1, dtype=dtype)]
    a_sp = sp.diags(diags, [-1, 0, 1], format="csr", dtype=dtype)
    a_gpu = ls.CsrMatrix.from_scipy(ctx, a_sp)
    precond = ls.Preconditioner.nystrom(a_gpu, mu=0.0, rank=24, oversampling=8, seed=11)
    assert precond.kind == "nystrom"
    b_sp = ls.DeviceVec.from_numpy(ctx, (a_sp @ x_true).astype(dtype))
    x_sp, rep_sp = ls.pcg(a_gpu, b_sp, precond=precond, rtol=tol, max_iters=100)
    assert rep_sp.converged
    np.testing.assert_allclose(
        x_sp.to_numpy(),
        x_true,
        rtol=1e-5 if dtype is np.float64 else 5e-3,
        atol=1e-5 if dtype is np.float64 else 5e-3,
    )

    # 4. Matrix-free Python callable Nyström approximation
    dt_str = "float64" if dtype is np.float64 else "float32"

    def matvec_fn(v_dev):
        v = v_dev.to_numpy()
        return (k_host @ v).astype(dtype)

    res_mf = ls.nystrom_approx(
        matvec_fn, rank=16, oversampling=8, seed=42, ctx=ctx, dim=n, dtype=dt_str
    )
    k_hat_mf = res_mf.reconstruct_dense().to_numpy()
    rel_err_mf = np.linalg.norm(k_host - k_hat_mf, "fro") / np.linalg.norm(k_host, "fro")
    assert rel_err_mf < (1e-4 if dtype is np.float64 else 5e-3)
    p_mf = res_mf.to_preconditioner(mu)
    assert p_mf.kind == "nystrom"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tensor_decompositions(ctx, dtype):
    if dtype is np.float64 and not ctx.supports_f64:
        pytest.skip("backend does not support f64")

    rng = np.random.default_rng(12345)
    shape = (10, 9, 8)
    rank = 3

    # Build an exact rank-3 3D Kruskal tensor in standard NumPy C-order.
    factors_true = [rng.standard_normal((d, rank)).astype(dtype) for d in shape]
    x_np = np.einsum("ir,jr,kr->ijk", *factors_true).astype(dtype)

    x_gpu = ls.DenseTensor.from_numpy(ctx, x_np)
    assert x_gpu.shape == shape
    assert x_gpu.ndim == 3
    assert x_gpu.numel == int(np.prod(shape))
    np.testing.assert_allclose(
        x_gpu.to_numpy(),
        x_np,
        rtol=1e-12 if dtype is np.float64 else 1e-5,
        atol=1e-12 if dtype is np.float64 else 1e-5,
    )

    # Unfold / fold round-trip & TTM
    x1 = x_gpu.unfold(1)
    assert x1.shape == (9, 80)
    x_fold = ls.DenseTensor.fold(x1, 1, list(shape))
    assert x_gpu.relative_error(x_fold) < (1e-12 if dtype is np.float64 else 1e-5)

    m_np = rng.standard_normal((5, 9)).astype(dtype)
    m_gpu = ls.DenseMatrix.from_numpy(ctx, m_np)
    y_gpu = x_gpu.ttm(1, m_gpu)
    y_ref = np.einsum("lj,ijk->ilk", m_np, x_np)
    np.testing.assert_allclose(
        y_gpu.to_numpy(),
        y_ref,
        rtol=1e-10 if dtype is np.float64 else 1e-3,
        atol=1e-10 if dtype is np.float64 else 1e-3,
    )

    # ST-HOSVD and HOOI
    tol = 1e-9 if dtype is np.float64 else 1e-3
    tucker = ls.hosvd(x_gpu, ranks=[3, 3, 3])
    assert tucker.ranks == (3, 3, 3)
    assert tucker.compression_ratio > 5.0
    assert x_gpu.relative_error(tucker.reconstruct()) < tol

    tucker_adapt = ls.hosvd(x_gpu, rel_tol=1e-7 if dtype is np.float64 else 1e-3)
    assert all(r <= 3 for r in tucker_adapt.ranks)
    assert x_gpu.relative_error(tucker_adapt.reconstruct()) < (1e-6 if dtype is np.float64 else 2e-3)

    hooi = ls.tucker_hooi(x_gpu, ranks=[3, 3, 3], max_iters=20, tol=1e-7)
    assert x_gpu.relative_error(hooi.reconstruct()) < tol

    # MTTKRP & CP-ALS
    f_gpus = [ls.DenseMatrix.from_numpy(ctx, f) for f in factors_true]
    m0 = ls.mttkrp(x_gpu, f_gpus, 0).to_numpy()
    m0_ref = np.einsum("ijk,jr,kr->ir", x_np, factors_true[1], factors_true[2])
    np.testing.assert_allclose(
        m0,
        m0_ref,
        rtol=1e-10 if dtype is np.float64 else 1e-3,
        atol=1e-10 if dtype is np.float64 else 1e-3,
    )

    cp = ls.cp_als(x_gpu, rank=3, max_iters=200, tol=1e-8)
    assert cp.rank == 3
    assert cp.fit > (0.9999 if dtype is np.float64 else 0.995)
    assert x_gpu.relative_error(cp.reconstruct()) < (1e-5 if dtype is np.float64 else 5e-3)

    # TT-SVD, compressed norm/dot, and TT-rounding
    tt_tol = 1e-10 if dtype is np.float64 else 1e-4
    tt = ls.tt_svd(x_gpu, rel_tol=tt_tol)
    assert tt.ranks[0] == 1 and tt.ranks[-1] == 1
    assert tt.max_rank <= 3
    assert x_gpu.relative_error(tt.reconstruct()) < tol
    dense_nrm = x_gpu.frobenius_norm()
    np.testing.assert_allclose(tt.frobenius_norm(), dense_nrm, rtol=tol)
    np.testing.assert_allclose(tt.dot(tt), dense_nrm ** 2, rtol=tol * 10)

    tt_r = tt.round(rel_tol=tt_tol, max_rank=3)
    assert x_gpu.relative_error(tt_r.reconstruct()) < tol


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_id_and_cur(ctx, dtype):
    if dtype is np.float64 and not ctx.supports_f64:
        pytest.skip("backend does not support f64")

    rng = np.random.default_rng(314159)
    m, n, r = 48, 36, 6
    u = rng.standard_normal((m, r))
    v = rng.standard_normal((n, r))
    a_np = (u @ v.T).astype(dtype)
    a_gpu = ls.DenseMatrix.from_numpy(ctx, a_np)
    tol = 1e-10 if dtype is np.float64 else 1e-3

    # Column ID (direct & randomized)
    for method in ("direct", "randomized"):
        id_col = ls.interpolative_decomp(
            a_gpu, rank=r, side="column", method=method, oversampling=6, power_iters=2
        )
        assert id_col.side == "column"
        assert id_col.shape == (m, n)
        assert id_col.rank == r
        assert id_col.numerical_rank == r
        idx = id_col.indices
        assert len(idx) == r and len(set(idx)) == r
        np.testing.assert_allclose(id_col.skeleton.to_numpy(), a_np[:, idx], rtol=0, atol=0)
        z_np = id_col.interp.to_numpy()
        np.testing.assert_allclose(z_np[:, idx], np.eye(r, dtype=dtype), rtol=0, atol=0)
        rec = id_col.reconstruct().to_numpy()
        rel_err = np.linalg.norm(a_np - rec) / np.linalg.norm(a_np)
        assert rel_err < tol

    # Row ID (randomized)
    id_row = ls.interpolative_decomp(
        a_gpu, rank=r, side="row", method="randomized", oversampling=6, power_iters=2
    )
    assert id_row.side == "row"
    ridx = id_row.indices
    np.testing.assert_allclose(id_row.skeleton.to_numpy(), a_np[ridx, :], rtol=0, atol=0)
    x_np = id_row.interp.to_numpy()
    np.testing.assert_allclose(x_np[ridx, :], np.eye(r, dtype=dtype), rtol=0, atol=0)
    rel_err = np.linalg.norm(a_np - id_row.reconstruct().to_numpy()) / np.linalg.norm(a_np)
    assert rel_err < tol

    # Fast apply / apply_transpose
    vec_x = rng.standard_normal(n).astype(dtype)
    vec_w = rng.standard_normal(m).astype(dtype)
    x_gpu = ls.DeviceVec.from_numpy(ctx, vec_x)
    w_gpu = ls.DeviceVec.from_numpy(ctx, vec_w)
    y_id = id_row.apply(x_gpu).to_numpy()
    z_id = id_row.apply_transpose(w_gpu).to_numpy()
    assert np.linalg.norm(a_np @ vec_x - y_id) / np.linalg.norm(a_np @ vec_x) < tol
    assert np.linalg.norm(a_np.T @ vec_w - z_id) / np.linalg.norm(a_np.T @ vec_w) < tol

    # CUR (least_squares & intersection, plus oversampled rows)
    for core_method in ("least_squares", "intersection"):
        cur = ls.cur_decomp(
            a_gpu,
            col_rank=r,
            method="direct",
            core_method=core_method,
        )
        assert cur.shape == (m, n)
        assert cur.col_rank == r and cur.row_rank == r
        np.testing.assert_allclose(cur.c.to_numpy(), a_np[:, cur.col_indices], rtol=0, atol=0)
        np.testing.assert_allclose(cur.r.to_numpy(), a_np[cur.row_indices, :], rtol=0, atol=0)
        rec = cur.reconstruct().to_numpy()
        assert np.linalg.norm(a_np - rec) / np.linalg.norm(a_np) < tol
        y_cur = cur.apply(x_gpu).to_numpy()
        z_cur = cur.apply_transpose(w_gpu).to_numpy()
        assert np.linalg.norm(a_np @ vec_x - y_cur) / np.linalg.norm(a_np @ vec_x) < tol
        assert np.linalg.norm(a_np.T @ vec_w - z_cur) / np.linalg.norm(a_np.T @ vec_w) < tol

    cur_over = ls.cur_decomp(
        a_gpu, col_rank=r, row_rank=r + 4, method="randomized", oversampling=6, power_iters=1
    )
    assert cur_over.col_rank == r and cur_over.row_rank == r + 4
    rec_over = cur_over.reconstruct().to_numpy()
    assert np.linalg.norm(a_np - rec_over) / np.linalg.norm(a_np) < tol


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_trace_and_diag(ctx, dtype):
    if dtype is np.float64 and not ctx.supports_f64:
        pytest.skip("backend does not support f64")

    rng = np.random.default_rng(2025)
    n, r = 48, 6
    u = rng.standard_normal((n, r))
    lams = np.array([10.0, 7.0, 5.0, 3.0, 2.0, 1.0])
    a_np = ((u * lams) @ u.T).astype(dtype)
    exact_tr = float(np.trace(a_np))
    exact_diag = np.diag(a_np).astype(np.float64)
    a_gpu = ls.DenseMatrix.from_numpy(ctx, a_np)
    exact_tol = 1e-10 if dtype is np.float64 else 1e-3

    # 1. Exact low-rank Hutch++, XTrace, XDiag on DenseMatrix & matrix-free callable
    hpp = ls.hutchpp_trace(a_gpu, sketch_dim=12, num_probes=12)
    assert abs(hpp.trace - exact_tr) / abs(exact_tr) < exact_tol

    xt = ls.xtrace(a_gpu, num_samples=14, distribution="sphere")
    assert abs(xt.trace - exact_tr) / abs(exact_tr) < exact_tol
    assert xt.sketch_rank == r

    xd = ls.xtrace_diag(a_gpu, num_samples=14)
    assert abs(xd.trace - exact_tr) / abs(exact_tr) < exact_tol
    est_diag = xd.diag.to_numpy().astype(np.float64)
    assert np.linalg.norm(est_diag - exact_diag) / np.linalg.norm(exact_diag) < exact_tol

    # Matrix-free Python callable
    def matvec_fn(x_dev):
        x_np = x_dev.to_numpy()
        return (a_np @ x_np).astype(dtype)

    dt_name = "float64" if dtype is np.float64 else "float32"
    hpp_mf = ls.hutchpp_trace(matvec_fn, sketch_dim=12, num_probes=12, ctx=ctx, n=n, dtype=dt_name)
    assert abs(hpp_mf.trace - exact_tr) / abs(exact_tr) < exact_tol
    xt_mf = ls.xtrace(matvec_fn, num_samples=14, ctx=ctx, n=n, dtype=dt_name)
    assert abs(xt_mf.trace - exact_tr) / abs(exact_tr) < exact_tol
    xd_mf = ls.xtrace_diag(matvec_fn, num_samples=14, ctx=ctx, n=n, dtype=dt_name)
    est_mf_diag = xd_mf.diag.to_numpy().astype(np.float64)
    assert np.linalg.norm(est_mf_diag - exact_diag) / np.linalg.norm(exact_diag) < exact_tol

    # 2. Non-symmetric low-rank XDiag (symmetric=False)
    v = rng.standard_normal((n, r))
    ns_np = ((u * lams) @ v.T).astype(dtype)
    ns_diag = np.diag(ns_np).astype(np.float64)
    ns_gpu = ls.DenseMatrix.from_numpy(ctx, ns_np)
    xd_ns = ls.xtrace_diag(ns_gpu, num_samples=14, symmetric=False)
    assert np.linalg.norm(xd_ns.diag.to_numpy().astype(np.float64) - ns_diag) / np.linalg.norm(ns_diag) < exact_tol

    # 3. Sparse SPD CSR: Hutch++, SLQ (built-in 'log' & custom Python callable), expmv, XTrace, XDiag
    n_sp = 64
    diags = [-0.5 * np.ones(n_sp - 1), 4.0 * np.ones(n_sp), -0.5 * np.ones(n_sp - 1)]
    sp_mat = sp.diags(diags, [-1, 0, 1], format="csr").astype(dtype)
    csr_gpu = ls.CsrMatrix.from_scipy(ctx, sp_mat)
    sp_eigs = np.linalg.eigvalsh(sp_mat.toarray().astype(np.float64))

    exact_logdet = float(np.sum(np.log(sp_eigs)))
    res_log = ls.hutchpp_trace_fun(csr_gpu, "log", sketch_dim=14, num_probes=16, lanczos_steps=20)
    assert abs(res_log.trace - exact_logdet) / abs(exact_logdet) < 3e-2

    exact_custom = float(np.sum(1.0 / (1.0 + sp_eigs)))
    res_custom = ls.hutchpp_trace_fun(
        csr_gpu, lambda x: 1.0 / (1.0 + x), sketch_dim=14, num_probes=16, lanczos_steps=20
    )
    assert abs(res_custom.trace - exact_custom) / abs(exact_custom) < 5e-2

    exact_exp = float(np.sum(np.exp(0.1 * sp_eigs)))
    res_exp = ls.hutchpp_trace_expmv(csr_gpu, 0.1, symmetric=True, krylov_dim=16, total_matvecs=48)
    assert abs(res_exp.trace - exact_exp) / abs(exact_exp) < 5e-2

    res_sp_xt = ls.xtrace(csr_gpu, num_samples=20)
    assert abs(res_sp_xt.trace - 4.0 * n_sp) / (4.0 * n_sp) < 5e-2

    res_sp_xd = ls.xtrace_diag(csr_gpu, num_samples=24, symmetric=False)
    assert abs(res_sp_xd.trace - 4.0 * n_sp) / (4.0 * n_sp) < 1e-1


def test_tensor_core_mixed_ops(ctx):
    caps = ls.tensor_core_capabilities(ctx)
    assert ls.supports_tensor_core(ctx, "f16") == caps.f16_f32
    assert ls.supports_tensor_core(ctx, "bf16") == caps.bf16_f32
    assert ls.supports_tensor_core(ctx, "tf32") == caps.tf32_f32
    assert caps.any() == (caps.f16_f32 or caps.bf16_f32 or caps.tf32_f32 or caps.f16_f16)

    rng = np.random.default_rng(77)
    m, n, k = 48, 32, 40
    a_np = (rng.integers(-4, 5, size=(m, k)) * 0.25).astype(np.float32)
    b_np = (rng.integers(-4, 5, size=(k, n)) * 0.25).astype(np.float32)
    c_ref = 1.5 * (a_np @ b_np)

    a_gpu = ls.DenseMatrix.from_numpy(ctx, a_np)
    b_gpu = ls.DenseMatrix.from_numpy(ctx, b_np)

    for prec in ("f16", "bf16", "tf32"):
        c_gpu = ls.gemm_mixed(a_gpu, b_gpu, precision=prec, alpha=1.5)
        err = np.linalg.norm(c_gpu.to_numpy() - c_ref) / np.linalg.norm(c_ref)
        assert err < 1e-2

    # Mixed-precision CSR SpMM & SDDMM
    sp_a = sp.diags(
        [-0.5 * np.ones(m - 1), 4.0 * np.ones(m), -0.5 * np.ones(m - 1)],
        [-1, 0, 1],
        format="csr",
    ).astype(np.float32)
    b_sq = (rng.integers(-4, 5, size=(m, n)) * 0.25).astype(np.float32)
    sp_gpu = ls.CsrMatrix.from_scipy(ctx, sp_a)
    bsq_gpu = ls.DenseMatrix.from_numpy(ctx, b_sq)
    spmm_ref = sp_a @ b_sq
    for prec in ("f16", "bf16", "tf32"):
        out = ls.csr_spmm_mixed(sp_gpu, bsq_gpu, precision=prec)
        err = np.linalg.norm(out.to_numpy() - spmm_ref) / np.linalg.norm(spmm_ref)
        assert err < 1e-2

    sdd_pat = sp.diags(
        [1.0, 1.0, 1.0],
        [-1, 0, 1],
        shape=(m, n),
        format="csr",
    ).astype(np.float32)
    sdd_gpu = ls.CsrMatrix.from_scipy(ctx, sdd_pat)
    ls.csr_sddmm_mixed(a_gpu, b_gpu, sdd_gpu, precision="f16", alpha=1.5)
    sdd_out = sdd_gpu.to_scipy()
    sdd_ref = sdd_pat.multiply(c_ref)
    assert np.linalg.norm(sdd_out.data - sdd_ref.data) / np.linalg.norm(sdd_ref.data) < 1e-2


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tensor_core_lowp_refinement(ctx, dtype):
    if dtype is np.float64 and not ctx.supports_f64:
        pytest.skip("backend does not support f64")

    n = 48
    sp_mat = sp.diags(
        [-1.0 * np.ones(n - 1), 5.0 * np.ones(n), -1.0 * np.ones(n - 1)],
        [-1, 0, 1],
        format="csr",
    ).astype(dtype)
    a_np = sp_mat.toarray().astype(dtype)
    x_true = np.sin(np.arange(1, n + 1, dtype=np.float64) * 0.31).astype(dtype)
    b_np = (a_np @ x_true).astype(dtype)

    a_dense = ls.DenseMatrix.from_numpy(ctx, a_np)
    a_csr = ls.CsrMatrix.from_scipy(ctx, sp_mat)
    b_vec = ls.DeviceVec.from_numpy(ctx, b_np)
    tol = 1e-10 if dtype is np.float64 else 1e-4

    # Test reusable f32 solver + set_low_precision hook
    a_csr32 = ls.CsrMatrix.from_scipy(ctx, sp_mat.astype(np.float32))
    chol32 = ls.SparseCholesky.factorize(a_csr32)
    chol32.set_low_precision("tf32")
    chol32.set_low_precision(None)
    lu32 = ls.SparseLu.factorize(a_csr32)
    lu32.set_low_precision("f16")
    lu32.set_low_precision(None)

    for prec in ("f16", "bf16", "tf32"):
        x1, rep1 = ls.mixed_precision_dense_cholesky_lowp_solve(a_dense, b_vec, precision=prec)
        assert rep1.converged
        assert np.linalg.norm(x1.to_numpy() - x_true) / np.linalg.norm(x_true) < tol

        x2, rep2 = ls.mixed_precision_dense_lu_lowp_solve(a_dense, b_vec, precision=prec)
        assert rep2.converged
        assert np.linalg.norm(x2.to_numpy() - x_true) / np.linalg.norm(x_true) < tol

        x3, rep3 = ls.mixed_precision_sparse_cholesky_lowp_solve(
            a_csr, b_vec, precision=prec, solver=chol32
        )
        assert rep3.converged
        assert np.linalg.norm(x3.to_numpy() - x_true) / np.linalg.norm(x_true) < tol

        x4, rep4 = ls.mixed_precision_sparse_lu_lowp_solve(
            a_csr, b_vec, precision=prec, solver=lu32
        )
        assert rep4.converged
        assert np.linalg.norm(x4.to_numpy() - x_true) / np.linalg.norm(x_true) < tol


def _grid_2d_csr(nx: int, ny: int, diag: float = 4.5, nonsym: bool = False, dtype=np.float64):
    n = nx * ny
    rows, cols, vals = [], [], []
    for iy in range(ny):
        for ix in range(nx):
            r = iy * nx + ix
            if iy > 0:
                rows.append(r); cols.append(r - nx); vals.append(-1.2 if nonsym else -1.0)
            if ix > 0:
                rows.append(r); cols.append(r - 1); vals.append(-1.3 if nonsym else -1.0)
            rows.append(r); cols.append(r); vals.append(diag)
            if ix + 1 < nx:
                rows.append(r); cols.append(r + 1); vals.append(-0.7 if nonsym else -1.0)
            if iy + 1 < ny:
                rows.append(r); cols.append(r + nx); vals.append(-0.8 if nonsym else -1.0)
    return sp.csr_matrix((np.array(vals, dtype=dtype), (rows, cols)), shape=(n, n))


def test_multi_gpu_distributed_spblas_and_krylov():
    _ = ls.mpi_is_available()
    n_cuda = ls.cuda_device_count()
    peers = ls.cuda_peer_matrix()
    assert len(peers) == n_cuda

    mg = ls.MultiGpuContext.auto(2)
    assert mg.num_devices == 2
    dtype = np.float64 if mg.supports_f64 else np.float32
    tol = 1e-9 if dtype is np.float64 else 1e-4

    a = _grid_2d_csr(12, 12, diag=4.5, nonsym=False, dtype=dtype)
    n = a.shape[0]
    x_true = np.sin(np.arange(1, n + 1, dtype=np.float64) * 0.23).astype(dtype) + dtype(1.0)
    b = (a @ x_true).astype(dtype)

    # SpMV
    y = ls.mg_csr_spmv(mg, a, x_true)
    assert np.linalg.norm(y - b) / np.linalg.norm(b) < tol
    if not mg.supports_f64:
        a64 = _grid_2d_csr(4, 4, diag=4.5, nonsym=False, dtype=np.float64)
        with pytest.raises(RuntimeError):
            ls.mg_csr_spmv(mg, a64, np.ones(a64.shape[0], dtype=np.float64), dtype="float64")

    # SpMM (nrhs = 3)
    bmat = np.column_stack([x_true, 2.0 * x_true, -0.5 * x_true]).astype(dtype)
    c_ref = a @ bmat
    c_out = ls.mg_csr_spmm(mg, a, bmat)
    assert np.linalg.norm(c_out - c_ref) / np.linalg.norm(c_ref) < tol

    # PCG with Block-Jacobi Cholesky
    rtol = 1e-10 if dtype is np.float64 else 1e-5
    x_pcg, rep_pcg = ls.mg_pcg_solve(mg, a, b, precond="block_jacobi_cholesky", rtol=rtol)
    assert rep_pcg.converged
    assert np.linalg.norm(x_pcg - x_true) / np.linalg.norm(x_true) < (1e-7 if dtype is np.float64 else 1e-3)

    # GMRES with 1-layer algebraic overlap RAS
    x_gm, rep_gm = ls.mg_gmres_solve(mg, a, b, precond="ras", restart=30, rtol=rtol)
    assert rep_gm.converged
    assert np.linalg.norm(x_gm - x_true) / np.linalg.norm(x_true) < (1e-7 if dtype is np.float64 else 1e-3)

    # BiCGSTAB with Block-Jacobi ILU(0)
    a_ns = _grid_2d_csr(12, 12, diag=4.5, nonsym=True, dtype=dtype)
    b_ns = (a_ns @ x_true).astype(dtype)
    x_bc, rep_bc = ls.mg_bicgstab_solve(mg, a_ns, b_ns, precond="block_jacobi_ilu0", rtol=rtol)
    assert rep_bc.converged
    assert np.linalg.norm(x_bc - x_true) / np.linalg.norm(x_true) < (1e-7 if dtype is np.float64 else 1e-3)


def test_multi_gpu_distributed_direct_solvers():
    mg = ls.MultiGpuContext.auto(2)
    dtype = np.float64 if mg.supports_f64 else np.float32
    tol = 1e-9 if dtype is np.float64 else 5e-3

    # 1. Multi-GPU Cholesky (1D + 2D multi-RHS + refactorization)
    a_spd = _grid_2d_csr(12, 12, diag=4.5, nonsym=False, dtype=dtype)
    n = a_spd.shape[0]
    x_true = np.cos(np.arange(1, n + 1, dtype=np.float64) * 0.17).astype(dtype) + dtype(0.5)
    b = (a_spd @ x_true).astype(dtype)
    b2 = np.column_stack([b, 2.0 * b]).astype(dtype)

    chol = ls.MultiGpuSparseCholesky.analyze(mg, a_spd, ordering="amd")
    assert chol.dim == n and chol.separator_size > 0
    chol.factorize(mg, a_spd)
    x_sol = chol.solve(mg, b)
    assert np.linalg.norm(x_sol - x_true) / np.linalg.norm(x_true) < tol
    x_mat = chol.solve(mg, b2)
    assert x_mat.shape == (n, 2)
    assert np.linalg.norm(x_mat[:, 1] - 2.0 * x_true) / np.linalg.norm(2.0 * x_true) < tol

    # 2. Multi-GPU Symmetric Indefinite LDL^T + exact global inertia
    a_ind = _grid_2d_csr(12, 12, diag=0.7, nonsym=False, dtype=dtype)
    b_ind = (a_ind @ x_true).astype(dtype)
    ldlt = ls.MultiGpuSparseLdlt.analyze(mg, a_ind, ordering="amd")
    pos, neg, zero = ldlt.factorize(mg, a_ind)
    assert pos > 0 and neg > 0 and pos + neg + zero == n
    assert ldlt.inertia == (pos, neg, zero)
    x_ind = ldlt.solve(mg, b_ind)
    assert np.linalg.norm(x_ind - x_true) / np.linalg.norm(x_true) < tol

    # 3. Multi-GPU Non-Symmetric LU (NoTrans + Trans + 2D multi-RHS)
    a_lu = _grid_2d_csr(12, 12, diag=4.5, nonsym=True, dtype=dtype)
    b_lu = (a_lu @ x_true).astype(dtype)
    b_lut = (a_lu.T @ x_true).astype(dtype)
    lu = ls.MultiGpuSparseLu.analyze(mg, a_lu, ordering="amd")
    lu.factorize(mg, a_lu)
    x_lu = lu.solve(mg, b_lu, trans="N")
    assert np.linalg.norm(x_lu - x_true) / np.linalg.norm(x_true) < tol
    x_lut = lu.solve(mg, b_lut, trans="T")
    assert np.linalg.norm(x_lut - x_true) / np.linalg.norm(x_true) < tol


