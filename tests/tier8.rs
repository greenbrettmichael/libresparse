//! Comprehensive Tier 8 integration tests for `libresparse`:
//! - GPU Parallel Graph Multi-Coloring (`gpu_graph_coloring`) & Spectral Radius (`estimate_spectral_radius`)
//! - GPU-Native Smoothers (`L1JacobiSmoother`, `ChebyshevSmoother`, `MulticolorGsSmoother`)
//! - Smoothed-Aggregation & Classical PMIS Algebraic Multigrid (`AmgPreconditioner`, V/W/K cycles,
//!   Chebyshev / L1-Jacobi / Multicolor-GS smoothers, DenseCholesky & SparseCholesky coarse solves,
//!   `refactorize`, mesh-independent convergence)
//! - BSR Algebra & Preconditioner Completeness (`bsr_spmm`, `BsrTriangularAnalysis` + `bsr_sptrsv`,
//!   `BsrIc0Preconditioner`, `BsrIlu0Preconditioner`, `BsrSpgemmPlan` + `bsr_spgemm` + `bsr_gram`)
//!
//! Runs across CUDA (`f32`/`f64`), WGPU-SPIRV (`f32`/`f64`), and WGPU (`f32`).

#![cfg(any(feature = "cuda", feature = "wgpu"))]

use cubecl::prelude::*;
use libresparse::{
    AmgConfig, AmgCycle, AmgPreconditioner, AmgSmootherKind, BsrIc0Preconditioner,
    BsrIlu0Preconditioner, BsrMatrix, BsrSpgemmPlan, BsrTriangularAnalysis, ChebyshevConfig,
    ChebyshevSmoother, CoarseSolverKind, CsrMatrix, DenseMatrix, DeviceVec, Diag, FcgConfig,
    GmresConfig, IdentityPreconditioner, IterativeConfig, L1JacobiSmoother, LibreSparseError,
    MulticolorGsConfig, MulticolorGsSmoother, Preconditioner, Smoother, SweepDirection, Transpose,
    Uplo, bicgstab_solve, bsr_gram, bsr_spgemm, bsr_spmm, bsr_spmv, bsr_sptrsv, csr_gram,
    csr_spgemm, csr_spmv, estimate_spectral_radius, fcg_solve, fgmres_solve, gmres_solve,
    gpu_graph_coloring, nrm2, pcg_solve,
};

trait TestFloat: Float + CubeElement + num_traits::Float {
    fn from_f64_lossy(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn is_f64() -> bool;
}

impl TestFloat for f32 {
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn to_f64_val(self) -> f64 {
        self as f64
    }
    fn is_f64() -> bool {
        false
    }
}

impl TestFloat for f64 {
    fn from_f64_lossy(v: f64) -> Self {
        v
    }
    fn to_f64_val(self) -> f64 {
        self
    }
    fn is_f64() -> bool {
        true
    }
}

fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn det_val(seed: u64) -> f64 {
    let u = ((splitmix64(seed) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

fn rel_err<F: TestFloat>(got: &[F], expected: &[F]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (g, e) in got.iter().zip(expected.iter()) {
        let diff = g.to_f64_val() - e.to_f64_val();
        num += diff * diff;
        den += e.to_f64_val() * e.to_f64_val();
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

/// Build a 2D 5-point anisotropic / variable-coefficient SPD Poisson CSR matrix on an `nx x ny`
/// grid (Dirichlet boundary conditions).
fn build_2d_poisson<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    kx: f64,
    ky: f64,
    diag_shift: f64,
) -> CsrMatrix<R, F> {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);

    for iy in 0..ny {
        for ix in 0..nx {
            let row = iy * nx + ix;
            let mut entries = Vec::with_capacity(5);
            if iy > 0 {
                entries.push(((iy - 1) * nx + ix, -ky));
            }
            if ix > 0 {
                entries.push((iy * nx + (ix - 1), -kx));
            }
            entries.push((row, 2.0 * (kx + ky) + diag_shift));
            if ix + 1 < nx {
                entries.push((iy * nx + (ix + 1), -kx));
            }
            if iy + 1 < ny {
                entries.push(((iy + 1) * nx + ix, -ky));
            }
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                ci.push(c as i32);
                vals.push(F::from_f64_lossy(v));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

/// Build a 3D 7-point SPD Poisson CSR matrix on an `nx x ny x nz` grid.
fn build_3d_poisson<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    nz: usize,
) -> CsrMatrix<R, F> {
    let n = nx * ny * nz;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    rp.push(0i32);

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let row = (iz * ny + iy) * nx + ix;
                let mut entries = Vec::with_capacity(7);
                if iz > 0 {
                    entries.push((((iz - 1) * ny + iy) * nx + ix, -1.0));
                }
                if iy > 0 {
                    entries.push(((iz * ny + (iy - 1)) * nx + ix, -1.0));
                }
                if ix > 0 {
                    entries.push(((iz * ny + iy) * nx + (ix - 1), -1.0));
                }
                entries.push((row, 6.0));
                if ix + 1 < nx {
                    entries.push(((iz * ny + iy) * nx + (ix + 1), -1.0));
                }
                if iy + 1 < ny {
                    entries.push(((iz * ny + (iy + 1)) * nx + ix, -1.0));
                }
                if iz + 1 < nz {
                    entries.push((((iz + 1) * ny + iy) * nx + ix, -1.0));
                }
                entries.sort_unstable_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    ci.push(c as i32);
                    vals.push(F::from_f64_lossy(v));
                }
                rp.push(ci.len() as i32);
            }
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

/// Build a coupled multi-DOF 2D block-SPD BSR matrix (e.g., 2D vector PDE / elasticity stencil)
/// with `nx x ny` nodes and `b x b` blocks per node.
fn build_block_2d_spd<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    b: usize,
    scale: f64,
) -> BsrMatrix<R, F> {
    let mb = nx * ny;
    let b2 = b * b;
    let mut rp = Vec::with_capacity(mb + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);

    // Off-diagonal symmetric coupling block K_off (negative definite-like).
    let mut k_off = vec![0.0f64; b2];
    for r in 0..b {
        for c in 0..b {
            k_off[r * b + c] = if r == c {
                -scale
            } else {
                -0.15 * scale / (b as f64)
            };
        }
    }
    // Diagonal SPD block K_diag = 4.5 * I + cross-DOF coupling (strictly block diagonally dominant).
    let mut k_diag = vec![0.0f64; b2];
    for r in 0..b {
        for c in 0..b {
            k_diag[r * b + c] = if r == c {
                (4.6 + 0.2 * (r as f64)) * scale
            } else {
                0.25 * scale / (b as f64)
            };
        }
    }

    for iy in 0..ny {
        for ix in 0..nx {
            let brow = iy * nx + ix;
            let mut nbs = Vec::with_capacity(5);
            if iy > 0 {
                nbs.push(((iy - 1) * nx + ix, false));
            }
            if ix > 0 {
                nbs.push((iy * nx + (ix - 1), false));
            }
            nbs.push((brow, true));
            if ix + 1 < nx {
                nbs.push((iy * nx + (ix + 1), false));
            }
            if iy + 1 < ny {
                nbs.push(((iy + 1) * nx + ix, false));
            }
            nbs.sort_unstable_by_key(|&(c, _)| c);
            for (c, is_diag) in nbs {
                ci.push(c as i32);
                let blk = if is_diag { &k_diag } else { &k_off };
                for &v in blk {
                    vals.push(F::from_f64_lossy(v));
                }
            }
            rp.push(ci.len() as i32);
        }
    }

    BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap()
}

/// Build a non-symmetric block-structured 2D convection-diffusion BSR matrix.
fn build_block_2d_nonsym<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
    b: usize,
    conv: f64,
) -> BsrMatrix<R, F> {
    let mb = nx * ny;
    let mut rp = Vec::with_capacity(mb + 1);
    let mut ci = Vec::new();
    let mut vals = Vec::new();
    rp.push(0i32);

    for iy in 0..ny {
        for ix in 0..nx {
            let brow = iy * nx + ix;
            let mut nbs: Vec<(usize, f64)> = Vec::with_capacity(5);
            if iy > 0 {
                nbs.push(((iy - 1) * nx + ix, -1.0 - conv));
            }
            if ix > 0 {
                nbs.push((iy * nx + (ix - 1), -1.0 - 0.5 * conv));
            }
            nbs.push((brow, 4.5 + 1.5 * conv));
            if ix + 1 < nx {
                nbs.push((iy * nx + (ix + 1), -1.0 + 0.5 * conv));
            }
            if iy + 1 < ny {
                nbs.push(((iy + 1) * nx + ix, -1.0 + conv));
            }
            nbs.sort_unstable_by_key(|&(c, _)| c);
            for (c, w) in nbs {
                ci.push(c as i32);
                for r in 0..b {
                    for col in 0..b {
                        let v = if r == col {
                            w
                        } else if c == brow {
                            if r < col { 0.35 } else { -0.15 }
                        } else if r < col {
                            -0.08
                        } else {
                            0.05
                        };
                        vals.push(F::from_f64_lossy(v));
                    }
                }
            }
            rp.push(ci.len() as i32);
        }
    }

    BsrMatrix::from_host(client, mb, mb, b, &rp, &ci, &vals).unwrap()
}

fn build_rhs_from_true<R: Runtime, F: TestFloat>(
    client: &ComputeClient<R>,
    a: &CsrMatrix<R, F>,
    seed: u64,
) -> (Vec<F>, DeviceVec<R, F>) {
    let n = a.nrows();
    let x_true_host: Vec<F> = (0..n)
        .map(|i| F::from_f64_lossy(det_val(seed + i as u64)))
        .collect();
    let x_true = DeviceVec::from_slice(client, &x_true_host);
    let mut b = DeviceVec::zeros(client, n);
    csr_spmv(client, F::new(1.0), a, &x_true, F::new(0.0), &mut b).unwrap();
    (x_true_host, b)
}

// ============================================================================
// 1. GPU Graph Multi-Coloring & Spectral Radius Tests
// ============================================================================

fn check_graph_coloring_and_spectral<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    // 2D 5-point grid
    let a2d = build_2d_poisson::<R, F>(client, 24, 24, 1.0, 1.0, 0.0);
    let c2d = gpu_graph_coloring(client, &a2d).unwrap();
    assert_eq!(c2d.len(), 24 * 24);
    assert!(
        c2d.num_colors() >= 2 && c2d.num_colors() <= 8,
        "2D 5-pt coloring used {} colors",
        c2d.num_colors()
    );
    let (rp, ci) = a2d.pattern_to_host(client).unwrap();
    for row in 0..a2d.nrows() {
        for &col in &ci[rp[row] as usize..rp[row + 1] as usize] {
            let col = col as usize;
            if col != row {
                assert_ne!(
                    c2d.colors()[row],
                    c2d.colors()[col],
                    "adjacent nodes {row} and {col} share color {}",
                    c2d.colors()[row]
                );
            }
        }
    }

    // 3D 7-point grid
    let a3d = build_3d_poisson::<R, F>(client, 8, 8, 8);
    let c3d = gpu_graph_coloring(client, &a3d).unwrap();
    assert!(
        c3d.num_colors() >= 2 && c3d.num_colors() <= 12,
        "3D 7-pt coloring used {} colors",
        c3d.num_colors()
    );
    let (rp3, ci3) = a3d.pattern_to_host(client).unwrap();
    for row in 0..a3d.nrows() {
        for &col in &ci3[rp3[row] as usize..rp3[row + 1] as usize] {
            let col = col as usize;
            if col != row {
                assert_ne!(c3d.colors()[row], c3d.colors()[col]);
            }
        }
    }

    // Non-symmetric CSR pattern (should auto-symmetrize A + A^T)
    let ns = CsrMatrix::<R, F>::from_host(
        client,
        4,
        4,
        &[0, 2, 4, 5, 6],
        &[0, 1, 1, 2, 2, 3],
        &[
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(-1.0),
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(-1.0),
            F::from_f64_lossy(2.0),
            F::from_f64_lossy(2.0),
        ],
    )
    .unwrap();
    let c_ns = gpu_graph_coloring(client, &ns).unwrap();
    assert_ne!(c_ns.colors()[0], c_ns.colors()[1]);
    assert_ne!(c_ns.colors()[1], c_ns.colors()[2]);

    // Spectral radius of D^{-1} A for 2D 5-point Poisson is <= 2.0 (close to 2.0 for 24x24).
    let inv_d = DeviceVec::from_slice(client, &[F::from_f64_lossy(0.25); 24 * 24]);
    let lam = estimate_spectral_radius(client, &a2d, &inv_d, 12).unwrap();
    assert!(
        lam > 1.85 && lam < 2.05,
        "expected lambda_max(D^-1 A) ~= 2.0, got {lam}"
    );
}

// ============================================================================
// 2. GPU-Native Smoothers Tests (L1-Jacobi, Chebyshev, Multicolor GS/SOR)
// ============================================================================

fn check_smoothers<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let a = build_2d_poisson::<R, F>(client, 20, 20, 1.0, 1.0, 0.0);
    let (x_true, b) = build_rhs_from_true(client, &a, 100);
    let b_norm = nrm2(client, &b).unwrap().to_f64_val();
    let tol = if F::is_f64() { 1e-8 } else { 1e-4 };
    let cfg = IterativeConfig {
        max_iters: 400,
        rtol: tol,
        atol: 0.0,
        check_interval: 5,
    };

    // --- L1-Jacobi ---
    let mut l1 = L1JacobiSmoother::from_csr(client, &a).unwrap();
    let mut x = DeviceVec::<R, F>::zeros(client, a.nrows());
    l1.smooth(client, &a, &b, &mut x, 5, true, SweepDirection::Forward)
        .unwrap();
    let mut r = b.clone_device(client);
    csr_spmv(client, F::new(-1.0), &a, &x, F::new(1.0), &mut r).unwrap();
    assert!(nrm2(client, &r).unwrap().to_f64_val() < b_norm);

    let mut x_pcg = DeviceVec::<R, F>::zeros(client, a.nrows());
    let rep_l1 = pcg_solve(client, &a, &l1, &b, &mut x_pcg, &cfg).unwrap();
    assert!(rep_l1.converged, "L1-Jacobi PCG did not converge");
    assert!(rel_err(&x_pcg.to_vec(client).unwrap(), &x_true) < tol * 50.0);
    l1.update_values(client, &a).unwrap();

    // --- Chebyshev ---
    let mut cheb = ChebyshevSmoother::from_csr_with_config(
        client,
        &a,
        ChebyshevConfig {
            degree: 3,
            lower_ratio: 0.08,
            ..ChebyshevConfig::default()
        },
    )
    .unwrap();
    assert!(cheb.lambda_max() > 1.8 && cheb.lambda_max() < 2.1);

    let mut x_c = DeviceVec::<R, F>::zeros(client, a.nrows());
    cheb.smooth(client, &a, &b, &mut x_c, 2, true, SweepDirection::Symmetric)
        .unwrap();
    let mut r_c = b.clone_device(client);
    csr_spmv(client, F::new(-1.0), &a, &x_c, F::new(1.0), &mut r_c).unwrap();
    assert!(nrm2(client, &r_c).unwrap().to_f64_val() < 0.7 * b_norm);

    let mut x_cheb_pcg = DeviceVec::<R, F>::zeros(client, a.nrows());
    let rep_cheb = pcg_solve(client, &a, &cheb, &b, &mut x_cheb_pcg, &cfg).unwrap();
    assert!(rep_cheb.converged, "Chebyshev PCG did not converge");
    assert!(
        rep_cheb.iterations < rep_l1.iterations,
        "Chebyshev ({}) should take fewer PCG iterations than L1-Jacobi ({})",
        rep_cheb.iterations,
        rep_l1.iterations
    );
    assert!(rel_err(&x_cheb_pcg.to_vec(client).unwrap(), &x_true) < tol * 50.0);
    cheb.update_values(client, &a).unwrap();

    // --- Multicolor Gauss-Seidel / SSOR ---
    let mut mcgs = MulticolorGsSmoother::from_csr_with_config(
        client,
        &a,
        MulticolorGsConfig {
            omega: 1.1,
            apply_sweeps: 1,
            symmetric_apply: true,
        },
    )
    .unwrap();
    assert!(mcgs.num_colors() >= 2 && mcgs.num_colors() <= 8);

    let mut x_gs = DeviceVec::<R, F>::zeros(client, a.nrows());
    let rep_gs = pcg_solve(client, &a, &mcgs, &b, &mut x_gs, &cfg).unwrap();
    assert!(rep_gs.converged, "Multicolor SSOR PCG did not converge");
    assert!(
        rep_gs.iterations < rep_l1.iterations,
        "Multicolor SSOR ({}) should beat L1-Jacobi ({})",
        rep_gs.iterations,
        rep_l1.iterations
    );
    assert!(rel_err(&x_gs.to_vec(client).unwrap(), &x_true) < tol * 50.0);
    mcgs.update_values(client, &a).unwrap();
}

// ============================================================================
// 3. Smoothed-Aggregation AMG Tests (Mesh Independence, Cycles, Smoothers, Refactorize)
// ============================================================================

fn check_amg_smoothed_aggregation<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-8 } else { 1e-4 };
    let pcg_cfg = IterativeConfig {
        max_iters: 120,
        rtol: tol,
        atol: 0.0,
        check_interval: 2,
    };

    // Mesh-independence test across 24x24, 48x48, and 64x64 2D Poisson grids.
    let mut iters_by_grid = Vec::new();
    for &(nx, ny) in &[(24usize, 24usize), (48, 48), (64, 64)] {
        let a = build_2d_poisson::<R, F>(client, nx, ny, 1.0, 1.0, 0.0);
        let (x_true, b) = build_rhs_from_true(client, &a, 200 + nx as u64);

        let amg = AmgPreconditioner::from_csr(client, &a).unwrap();
        assert!(amg.num_levels() >= 2, "expected >= 2 AMG levels for {nx}x{ny}");
        assert!(
            amg.stats().operator_complexity < 3.0,
            "operator complexity too high: {}",
            amg.stats().operator_complexity
        );

        let mut x = DeviceVec::<R, F>::zeros(client, a.nrows());
        let rep = pcg_solve(client, &a, &amg, &b, &mut x, &pcg_cfg).unwrap();
        assert!(
            rep.converged,
            "SA-AMG PCG failed on {nx}x{ny} (rel_res={})",
            rep.relative_residual
        );
        let err = rel_err(&x.to_vec(client).unwrap(), &x_true);
        assert!(err < tol * 200.0, "SA-AMG rel_err={err} on {nx}x{ny}");
        iters_by_grid.push(rep.iterations);
    }
    assert!(
        iters_by_grid[2] <= 35,
        "SA-AMG should converge mesh-independently in <= 35 iters on 64x64, got {:?}",
        iters_by_grid
    );

    // 3D Poisson 12x12x12 with L1-Jacobi, Multicolor-GS, and SparseCholesky coarse solver.
    let a3d = build_3d_poisson::<R, F>(client, 12, 12, 12);
    let (x3_true, b3) = build_rhs_from_true(client, &a3d, 333);

    for smoother in [
        AmgSmootherKind::L1Jacobi { damping: 1.0 },
        AmgSmootherKind::MulticolorGs { omega: 1.0 },
        AmgSmootherKind::Chebyshev {
            degree: 2,
            lower_ratio: 0.08,
        },
    ] {
        let cfg = AmgConfig {
            smoother,
            ..AmgConfig::smoothed_aggregation()
        };
        let amg = AmgPreconditioner::from_csr_with_config(client, &a3d, cfg).unwrap();
        let mut x = DeviceVec::<R, F>::zeros(client, a3d.nrows());
        let rep = pcg_solve(client, &a3d, &amg, &b3, &mut x, &pcg_cfg).unwrap();
        assert!(rep.converged, "3D SA-AMG ({smoother:?}) failed");
        assert!(rel_err(&x.to_vec(client).unwrap(), &x3_true) < tol * 200.0);
    }

    // W-cycle (PCG) and K-cycle (FCG + FGMRES, with unsmoothed aggregation).
    let a_aniso = build_2d_poisson::<R, F>(client, 40, 40, 1.0, 10.0, 0.0);
    let (xa_true, ba) = build_rhs_from_true(client, &a_aniso, 404);

    let amg_w = AmgPreconditioner::from_csr_with_config(
        client,
        &a_aniso,
        AmgConfig {
            cycle: AmgCycle::W,
            max_coarse_size: 48,
            ..AmgConfig::smoothed_aggregation()
        },
    )
    .unwrap();
    let mut xw = DeviceVec::<R, F>::zeros(client, a_aniso.nrows());
    let rep_w = pcg_solve(client, &a_aniso, &amg_w, &ba, &mut xw, &pcg_cfg).unwrap();
    assert!(rep_w.converged, "SA-AMG W-cycle failed on anisotropic 2D PDE");
    assert!(rel_err(&xw.to_vec(client).unwrap(), &xa_true) < tol * 300.0);

    let amg_k = AmgPreconditioner::from_csr_with_config(
        client,
        &a_aniso,
        AmgConfig {
            cycle: AmgCycle::K,
            smooth_prolongator: false,
            max_coarse_size: 48,
            ..AmgConfig::smoothed_aggregation()
        },
    )
    .unwrap();
    let mut xk = DeviceVec::<R, F>::zeros(client, a_aniso.nrows());
    let rep_k = fcg_solve(
        client,
        &a_aniso,
        &amg_k,
        &ba,
        &mut xk,
        &FcgConfig {
            max_iters: 80,
            rtol: tol,
            atol: 0.0,
            truncation: 10,
        },
    )
    .unwrap();
    assert!(rep_k.converged, "SA-AMG K-cycle FCG failed");
    assert!(rel_err(&xk.to_vec(client).unwrap(), &xa_true) < tol * 300.0);

    let mut xkf = DeviceVec::<R, F>::zeros(client, a_aniso.nrows());
    let rep_kf = fgmres_solve(
        client,
        &a_aniso,
        &amg_k,
        &ba,
        &mut xkf,
        &GmresConfig {
            restart: 30,
            max_iters: 90,
            rtol: tol,
            atol: 0.0,
            reorthogonalize: true,
        },
    )
    .unwrap();
    assert!(rep_kf.converged, "SA-AMG K-cycle FGMRES failed");
    assert!(rel_err(&xkf.to_vec(client).unwrap(), &xa_true) < tol * 300.0);

    // SparseCholesky coarse solver path + refactorize test.
    let a1 = build_2d_poisson::<R, F>(client, 32, 32, 1.0, 1.0, 0.0);
    let mut amg_sp = AmgPreconditioner::from_csr_with_config(
        client,
        &a1,
        AmgConfig {
            max_coarse_size: 128,
            dense_coarse_threshold: 8, // force SparseCholesky coarse solver
            ..AmgConfig::smoothed_aggregation()
        },
    )
    .unwrap();
    assert_eq!(amg_sp.stats().coarse_solver, CoarseSolverKind::SparseCholesky);

    // Refactorize with shifted/scaled coefficients on the same sparsity pattern.
    let a2 = build_2d_poisson::<R, F>(client, 32, 32, 1.5, 2.5, 0.1);
    let (x2_true, b2) = build_rhs_from_true(client, &a2, 505);
    amg_sp.refactorize(client, &a2).unwrap();
    let mut x2 = DeviceVec::<R, F>::zeros(client, a2.nrows());
    let rep2 = pcg_solve(client, &a2, &amg_sp, &b2, &mut x2, &pcg_cfg).unwrap();
    assert!(rep2.converged, "SA-AMG refactorize PCG failed");
    assert!(rel_err(&x2.to_vec(client).unwrap(), &x2_true) < tol * 200.0);

    // Edge cases: tiny 4x4 matrix, diagonal matrix, non-square error.
    let a_tiny = build_2d_poisson::<R, F>(client, 2, 2, 1.0, 1.0, 0.0);
    let amg_tiny = AmgPreconditioner::from_csr(client, &a_tiny).unwrap();
    assert_eq!(amg_tiny.num_levels(), 1);
    let (xt, bt) = build_rhs_from_true(client, &a_tiny, 606);
    let mut x_out = DeviceVec::<R, F>::zeros(client, 4);
    amg_tiny.apply(client, &bt, &mut x_out).unwrap();
    assert!(rel_err(&x_out.to_vec(client).unwrap(), &xt) < tol * 10.0);

    let rect = CsrMatrix::<R, F>::from_host(
        client,
        2,
        3,
        &[0, 1, 2],
        &[0, 1],
        &[F::from_f64_lossy(1.0), F::from_f64_lossy(1.0)],
    )
    .unwrap();
    assert!(matches!(
        AmgPreconditioner::from_csr(client, &rect),
        Err(LibreSparseError::DimensionMismatch { .. })
    ));
}

// ============================================================================
// 4. Classical Ruge–Stüben PMIS AMG Tests
// ============================================================================

fn check_amg_classical<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-8 } else { 1e-4 };
    let pcg_cfg = IterativeConfig {
        max_iters: 120,
        rtol: tol,
        atol: 0.0,
        check_interval: 2,
    };

    let a2d = build_2d_poisson::<R, F>(client, 48, 48, 1.0, 1.0, 0.0);
    let (x_true, b) = build_rhs_from_true(client, &a2d, 707);

    let mut amg = AmgPreconditioner::from_csr_with_config(client, &a2d, AmgConfig::classical())
        .unwrap();
    assert!(amg.num_levels() >= 2, "Classical PMIS should build >= 2 levels");
    let mut x = DeviceVec::<R, F>::zeros(client, a2d.nrows());
    let rep = pcg_solve(client, &a2d, &amg, &b, &mut x, &pcg_cfg).unwrap();
    assert!(
        rep.converged && rep.iterations <= 40,
        "Classical PMIS AMG PCG failed/slow: converged={}, iters={}",
        rep.converged,
        rep.iterations
    );
    assert!(rel_err(&x.to_vec(client).unwrap(), &x_true) < tol * 200.0);

    // Refactorize classical AMG on updated values.
    let a2d_mod = build_2d_poisson::<R, F>(client, 48, 48, 2.0, 1.5, 0.05);
    let (xm_true, bm) = build_rhs_from_true(client, &a2d_mod, 708);
    amg.refactorize(client, &a2d_mod).unwrap();
    let mut xm = DeviceVec::<R, F>::zeros(client, a2d_mod.nrows());
    let repm = pcg_solve(client, &a2d_mod, &amg, &bm, &mut xm, &pcg_cfg).unwrap();
    assert!(repm.converged, "Classical PMIS refactorize failed");
    assert!(rel_err(&xm.to_vec(client).unwrap(), &xm_true) < tol * 200.0);

    // Classical AMG + MulticolorGs on 3D Poisson 10x10x10.
    let a3d = build_3d_poisson::<R, F>(client, 10, 10, 10);
    let (x3_true, b3) = build_rhs_from_true(client, &a3d, 709);
    let amg3 = AmgPreconditioner::from_csr_with_config(
        client,
        &a3d,
        AmgConfig {
            smoother: AmgSmootherKind::MulticolorGs { omega: 1.0 },
            ..AmgConfig::classical()
        },
    )
    .unwrap();
    let mut x3 = DeviceVec::<R, F>::zeros(client, a3d.nrows());
    let rep3 = pcg_solve(client, &a3d, &amg3, &b3, &mut x3, &pcg_cfg).unwrap();
    assert!(rep3.converged, "3D Classical PMIS + MulticolorGs failed");
    assert!(rel_err(&x3.to_vec(client).unwrap(), &x3_true) < tol * 200.0);
}

// ============================================================================
// 5. BSR SpMM Tests
// ============================================================================

fn check_bsr_spmm<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

    for &b_sz in &[1usize, 3, 4, 6, 10] {
        let a = build_block_2d_nonsym::<R, F>(client, 5, 4, b_sz, 0.25);
        let a_csr = a.to_csr(client).unwrap();
        let m = a.nrows();
        let k = a.ncols();

        for &nrhs in &[1usize, 3, 4, 7] {
            let b_host: Vec<F> = (0..k * nrhs)
                .map(|i| F::from_f64_lossy(det_val(800 + (b_sz * 100 + i) as u64)))
                .collect();
            let b_mat = DenseMatrix::from_col_major(client, k, nrhs, &b_host).unwrap();

            // Test NoTrans with beta = 0 overwriting NaN!
            let nan_host = vec![F::from_f64_lossy(f64::NAN); m * nrhs];
            let mut c_bsr = DenseMatrix::from_col_major(client, m, nrhs, &nan_host).unwrap();
            let mut c_csr = DenseMatrix::zeros(client, m, nrhs);

            let alpha = F::from_f64_lossy(1.75);
            bsr_spmm(
                client,
                Transpose::NoTrans,
                alpha,
                &a,
                &b_mat,
                F::new(0.0),
                &mut c_bsr,
            )
            .unwrap();
            libresparse::csr_spmm(
                client,
                Transpose::NoTrans,
                alpha,
                &a_csr,
                &b_mat,
                F::new(0.0),
                &mut c_csr,
            )
            .unwrap();

            let got = c_bsr.to_col_major_vec(client).unwrap();
            let exp = c_csr.to_col_major_vec(client).unwrap();
            assert!(
                rel_err(&got, &exp) < tol,
                "bsr_spmm NoTrans b={b_sz} nrhs={nrhs} err={}",
                rel_err(&got, &exp)
            );

            // Test Trans with non-zero beta!
            let beta = F::from_f64_lossy(-0.6);
            bsr_spmm(
                client,
                Transpose::Trans,
                alpha,
                &a,
                &b_mat,
                beta,
                &mut c_bsr,
            )
            .unwrap();
            libresparse::csr_spmm(
                client,
                Transpose::Trans,
                alpha,
                &a_csr,
                &b_mat,
                beta,
                &mut c_csr,
            )
            .unwrap();
            let got_t = c_bsr.to_col_major_vec(client).unwrap();
            let exp_t = c_csr.to_col_major_vec(client).unwrap();
            assert!(
                rel_err(&got_t, &exp_t) < tol,
                "bsr_spmm Trans b={b_sz} nrhs={nrhs} err={}",
                rel_err(&got_t, &exp_t)
            );
        }
    }
}

// ============================================================================
// 6. BSR SpTRSV Tests (All 4 Uplo x Diag combinations)
// ============================================================================

fn check_bsr_sptrsv<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

    for &b_sz in &[1usize, 3, 4, 6] {
        let base = build_block_2d_spd::<R, F>(client, 10, 10, b_sz, 1.0);
        let (rp, ci, vals) = base.to_host(client).unwrap();
        let mb = base.num_block_rows();
        let b2 = b_sz * b_sz;
        let n = base.nrows();

        let x_true_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(900 + i as u64)))
            .collect();
        let x_true = DeviceVec::from_slice(client, &x_true_host);

        for &uplo in &[Uplo::Lower, Uplo::Upper] {
            for &diag in &[Diag::NonUnit, Diag::Unit] {
                // Extract exact triangular BSR matrix matching (uplo, diag).
                let mut t_rp = Vec::with_capacity(mb + 1);
                let mut t_ci = Vec::new();
                let mut t_vals = Vec::new();
                t_rp.push(0i32);

                for brow in 0..mb {
                    for blk in rp[brow] as usize..rp[brow + 1] as usize {
                        let bcol = ci[blk] as usize;
                        let keep = match uplo {
                            Uplo::Lower => bcol <= brow,
                            Uplo::Upper => bcol >= brow,
                        };
                        if !keep {
                            continue;
                        }
                        t_ci.push(bcol as i32);
                        let src = &vals[blk * b2..(blk + 1) * b2];
                        let off_scale = if diag == Diag::Unit {
                            F::from_f64_lossy(0.2)
                        } else {
                            F::from_f64_lossy(1.0)
                        };
                        if bcol == brow {
                            for r in 0..b_sz {
                                for c in 0..b_sz {
                                    let v = if r == c {
                                        if diag == Diag::Unit {
                                            F::from_f64_lossy(1.0)
                                        } else {
                                            src[r * b_sz + c]
                                        }
                                    } else if (uplo == Uplo::Lower && c < r)
                                        || (uplo == Uplo::Upper && c > r)
                                    {
                                        src[r * b_sz + c] * off_scale
                                    } else {
                                        F::new(0.0)
                                    };
                                    t_vals.push(v);
                                }
                            }
                        } else {
                            for &v in src {
                                t_vals.push(v * off_scale);
                            }
                        }
                    }
                    t_rp.push(t_ci.len() as i32);
                }

                let t_mat = BsrMatrix::from_host(client, mb, mb, b_sz, &t_rp, &t_ci, &t_vals).unwrap();
                let mut rhs = DeviceVec::zeros(client, n);
                bsr_spmv(client, F::new(1.0), &t_mat, &x_true, F::new(0.0), &mut rhs).unwrap();

                let analysis = BsrTriangularAnalysis::analyze_bsr(client, &t_mat, uplo).unwrap();
                let mut x = DeviceVec::zeros(client, n);
                bsr_sptrsv(client, &analysis, diag, &t_mat, &rhs, &mut x).unwrap();

                let err = rel_err(&x.to_vec(client).unwrap(), &x_true_host);
                assert!(
                    err < tol,
                    "bsr_sptrsv b={b_sz} {uplo:?} {diag:?} err={err}"
                );
            }
        }
    }
}

// ============================================================================
// 7. BSR-IC(0) & BSR-ILU(0) Preconditioner Tests
// ============================================================================

fn check_bsr_preconditioners<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-9 } else { 1e-4 };
    let pcg_cfg = IterativeConfig {
        max_iters: 300,
        rtol: tol,
        atol: 0.0,
        check_interval: 2,
    };

    for &b_sz in &[3usize, 4] {
        // --- BSR-IC(0) with PCG ---
        let a_spd = build_block_2d_spd::<R, F>(client, 16, 16, b_sz, 1.0);
        let n = a_spd.nrows();
        let x_true_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(det_val(1100 + i as u64)))
            .collect();
        let x_true = DeviceVec::from_slice(client, &x_true_host);
        let mut rhs = DeviceVec::zeros(client, n);
        bsr_spmv(client, F::new(1.0), &a_spd, &x_true, F::new(0.0), &mut rhs).unwrap();

        let mut x_id = DeviceVec::zeros(client, n);
        let rep_id =
            pcg_solve(client, &a_spd, &IdentityPreconditioner, &rhs, &mut x_id, &pcg_cfg).unwrap();

        let mut bsr_ic0 = BsrIc0Preconditioner::from_bsr(client, &a_spd).unwrap();
        let mut x_ic0 = DeviceVec::zeros(client, n);
        let rep_ic0 = pcg_solve(client, &a_spd, &bsr_ic0, &rhs, &mut x_ic0, &pcg_cfg).unwrap();
        assert!(rep_ic0.converged, "BSR-IC(0) PCG b={b_sz} failed");
        assert!(
            rep_ic0.iterations * 2 < rep_id.iterations,
            "BSR-IC(0) ({}) should dramatically beat unpreconditioned ({})",
            rep_ic0.iterations,
            rep_id.iterations
        );
        assert!(rel_err(&x_ic0.to_vec(client).unwrap(), &x_true_host) < tol * 50.0);

        // Refactorize with scaled SPD matrix.
        let a_spd2 = build_block_2d_spd::<R, F>(client, 16, 16, b_sz, 2.5);
        let mut rhs2 = DeviceVec::zeros(client, n);
        bsr_spmv(client, F::new(1.0), &a_spd2, &x_true, F::new(0.0), &mut rhs2).unwrap();
        bsr_ic0.refactorize(client, &a_spd2).unwrap();
        let mut x_ic0_2 = DeviceVec::zeros(client, n);
        let rep_ic0_2 =
            pcg_solve(client, &a_spd2, &bsr_ic0, &rhs2, &mut x_ic0_2, &pcg_cfg).unwrap();
        assert!(rep_ic0_2.converged);
        assert!(rel_err(&x_ic0_2.to_vec(client).unwrap(), &x_true_host) < tol * 50.0);

        // --- BSR-ILU(0) with GMRES and BiCGSTAB ---
        let a_ns = build_block_2d_nonsym::<R, F>(client, 14, 14, b_sz, 0.35);
        let n_ns = a_ns.nrows();
        let xns_true_host: Vec<F> = (0..n_ns)
            .map(|i| F::from_f64_lossy(det_val(1200 + i as u64)))
            .collect();
        let xns_true = DeviceVec::from_slice(client, &xns_true_host);
        let mut rhs_ns = DeviceVec::zeros(client, n_ns);
        bsr_spmv(client, F::new(1.0), &a_ns, &xns_true, F::new(0.0), &mut rhs_ns).unwrap();

        let mut bsr_ilu0 = BsrIlu0Preconditioner::from_bsr(client, &a_ns).unwrap();
        let mut x_gmres = DeviceVec::zeros(client, n_ns);
        let rep_g = gmres_solve(
            client,
            &a_ns,
            &bsr_ilu0,
            &rhs_ns,
            &mut x_gmres,
            &GmresConfig {
                restart: 30,
                max_iters: 150,
                rtol: tol,
                atol: 0.0,
                reorthogonalize: true,
            },
        )
        .unwrap();
        assert!(rep_g.converged, "BSR-ILU(0) GMRES b={b_sz} failed");
        assert!(rel_err(&x_gmres.to_vec(client).unwrap(), &xns_true_host) < tol * 50.0);

        let mut x_bicg = DeviceVec::zeros(client, n_ns);
        let rep_b =
            bicgstab_solve(client, &a_ns, &bsr_ilu0, &rhs_ns, &mut x_bicg, &pcg_cfg).unwrap();
        assert!(rep_b.converged, "BSR-ILU(0) BiCGSTAB b={b_sz} failed");
        assert!(rel_err(&x_bicg.to_vec(client).unwrap(), &xns_true_host) < tol * 50.0);

        // Refactorize BSR-ILU(0).
        let a_ns2 = build_block_2d_nonsym::<R, F>(client, 14, 14, b_sz, 0.55);
        let mut rhs_ns2 = DeviceVec::zeros(client, n_ns);
        bsr_spmv(client, F::new(1.0), &a_ns2, &xns_true, F::new(0.0), &mut rhs_ns2).unwrap();
        bsr_ilu0.refactorize(client, &a_ns2).unwrap();
        let mut x_g2 = DeviceVec::zeros(client, n_ns);
        let rep_g2 = gmres_solve(
            client,
            &a_ns2,
            &bsr_ilu0,
            &rhs_ns2,
            &mut x_g2,
            &GmresConfig {
                restart: 30,
                max_iters: 150,
                rtol: tol,
                atol: 0.0,
                reorthogonalize: true,
            },
        )
        .unwrap();
        assert!(rep_g2.converged);
        assert!(rel_err(&x_g2.to_vec(client).unwrap(), &xns_true_host) < tol * 50.0);
    }

    // Non-SPD check for BsrIc0Preconditioner
    let neg_diag = BsrMatrix::<R, F>::from_host(
        client,
        1,
        1,
        2,
        &[0, 1],
        &[0],
        &[
            F::from_f64_lossy(-2.0),
            F::from_f64_lossy(0.0),
            F::from_f64_lossy(0.0),
            F::from_f64_lossy(2.0),
        ],
    )
    .unwrap();
    assert!(matches!(
        BsrIc0Preconditioner::from_bsr(client, &neg_diag),
        Err(LibreSparseError::NotPositiveDefinite { .. })
    ));
}

// ============================================================================
// 8. BSR SpGEMM & Gram Tests (Sorted, Unsorted, Plan Reuse)
// ============================================================================

fn check_bsr_spgemm_and_gram<R: Runtime, F: TestFloat>(client: &ComputeClient<R>) {
    let tol = if F::is_f64() { 1e-11 } else { 1e-4 };

    for &b_sz in &[2usize, 3, 4, 6] {
        let a = build_block_2d_nonsym::<R, F>(client, 5, 4, b_sz, 0.2);
        let b = build_block_2d_spd::<R, F>(client, 5, 4, b_sz, 1.3);

        let plan = BsrSpgemmPlan::analyze(client, &a, &b).unwrap();
        let mut c_bsr = plan.compute(client, &a, &b).unwrap();

        let a_csr = a.to_csr(client).unwrap();
        let b_csr = b.to_csr(client).unwrap();
        let c_csr_ref = csr_spgemm(client, &a_csr, &b_csr).unwrap();
        let c_from_bsr = c_bsr.to_csr(client).unwrap();

        // Compare via SpMV on deterministic probe vector to verify mathematical equality regardless
        // of explicit stored zeros inside dense blocks.
        let probe: Vec<F> = (0..b.ncols())
            .map(|i| F::from_f64_lossy(det_val(1400 + i as u64)))
            .collect();
        let x = DeviceVec::from_slice(client, &probe);
        let mut y_bsr = DeviceVec::zeros(client, a.nrows());
        let mut y_csr = DeviceVec::zeros(client, a.nrows());
        let mut y_from = DeviceVec::zeros(client, a.nrows());
        bsr_spmv(client, F::new(1.0), &c_bsr, &x, F::new(0.0), &mut y_bsr).unwrap();
        csr_spmv(client, F::new(1.0), &c_csr_ref, &x, F::new(0.0), &mut y_csr).unwrap();
        csr_spmv(client, F::new(1.0), &c_from_bsr, &x, F::new(0.0), &mut y_from).unwrap();
        assert!(
            rel_err(&y_bsr.to_vec(client).unwrap(), &y_csr.to_vec(client).unwrap()) < tol,
            "bsr_spgemm b={b_sz} mismatch"
        );
        assert!(
            rel_err(&y_from.to_vec(client).unwrap(), &y_csr.to_vec(client).unwrap()) < tol
        );

        // Test zero-allocation update_values with modified B.
        let b2 = build_block_2d_spd::<R, F>(client, 5, 4, b_sz, 2.7);
        plan.update_values(client, &a, &b2, &mut c_bsr).unwrap();
        let b2_csr = b2.to_csr(client).unwrap();
        let c2_ref = csr_spgemm(client, &a_csr, &b2_csr).unwrap();
        bsr_spmv(client, F::new(1.0), &c_bsr, &x, F::new(0.0), &mut y_bsr).unwrap();
        csr_spmv(client, F::new(1.0), &c2_ref, &x, F::new(0.0), &mut y_csr).unwrap();
        assert!(
            rel_err(&y_bsr.to_vec(client).unwrap(), &y_csr.to_vec(client).unwrap()) < tol,
            "BsrSpgemmPlan::update_values b={b_sz} mismatch"
        );

        // Test bsr_gram (A^T A).
        let g_bsr = bsr_gram(client, &a).unwrap();
        let g_csr = csr_gram(client, &a_csr).unwrap();
        bsr_spmv(client, F::new(1.0), &g_bsr, &x, F::new(0.0), &mut y_bsr).unwrap();
        csr_spmv(client, F::new(1.0), &g_csr, &x, F::new(0.0), &mut y_csr).unwrap();
        assert!(
            rel_err(&y_bsr.to_vec(client).unwrap(), &y_csr.to_vec(client).unwrap()) < tol,
            "bsr_gram b={b_sz} mismatch"
        );
    }

    // Test rectangular BSR SpGEMM with unsorted col_ind in B!
    let b_sz = 3;
    let b2 = b_sz * b_sz;
    let a_vals: Vec<F> = (0..3 * b2)
        .map(|i| F::from_f64_lossy(det_val(1500 + i as u64)))
        .collect();
    let a_rect = BsrMatrix::from_host(client, 2, 3, b_sz, &[0, 2, 3], &[0, 2, 1], &a_vals).unwrap();
    // Unsorted col_ind in row 0 of B: [2, 0]
    let b_vals: Vec<F> = (0..4 * b2)
        .map(|i| F::from_f64_lossy(det_val(1600 + i as u64)))
        .collect();
    let b_unsorted =
        BsrMatrix::from_host(client, 3, 4, b_sz, &[0, 2, 3, 4], &[2, 0, 3, 1], &b_vals).unwrap();
    let c_rect = bsr_spgemm(client, &a_rect, &b_unsorted).unwrap();
    assert_eq!(c_rect.num_block_rows(), 2);
    assert_eq!(c_rect.num_block_cols(), 4);

    let c_ref = csr_spgemm(
        client,
        &a_rect.to_csr(client).unwrap(),
        &b_unsorted.to_csr(client).unwrap(),
    )
    .unwrap();
    let x = DeviceVec::from_slice(
        client,
        &(0..12)
            .map(|i| F::from_f64_lossy(det_val(1700 + i as u64)))
            .collect::<Vec<_>>(),
    );
    let mut y1 = DeviceVec::zeros(client, 6);
    let mut y2 = DeviceVec::zeros(client, 6);
    bsr_spmv(client, F::new(1.0), &c_rect, &x, F::new(0.0), &mut y1).unwrap();
    csr_spmv(client, F::new(1.0), &c_ref, &x, F::new(0.0), &mut y2).unwrap();
    assert!(rel_err(&y1.to_vec(client).unwrap(), &y2.to_vec(client).unwrap()) < tol);
}

// ============================================================================
// Backend Test Instantiations
// ============================================================================

macro_rules! tier8_suite {
    ($mod_name:ident, $runtime:ty, $device:expr, $float:ty) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn graph_coloring_and_spectral() {
                let client = <$runtime>::client(&$device);
                check_graph_coloring_and_spectral::<$runtime, $float>(&client);
            }

            #[test]
            fn smoothers_standalone_and_pcg() {
                let client = <$runtime>::client(&$device);
                check_smoothers::<$runtime, $float>(&client);
            }

            #[test]
            fn amg_smoothed_aggregation() {
                let client = <$runtime>::client(&$device);
                check_amg_smoothed_aggregation::<$runtime, $float>(&client);
            }

            #[test]
            fn amg_classical_pmis() {
                let client = <$runtime>::client(&$device);
                check_amg_classical::<$runtime, $float>(&client);
            }

            #[test]
            fn bsr_spmm() {
                let client = <$runtime>::client(&$device);
                check_bsr_spmm::<$runtime, $float>(&client);
            }

            #[test]
            fn bsr_sptrsv() {
                let client = <$runtime>::client(&$device);
                check_bsr_sptrsv::<$runtime, $float>(&client);
            }

            #[test]
            fn bsr_ic0_and_ilu0() {
                let client = <$runtime>::client(&$device);
                check_bsr_preconditioners::<$runtime, $float>(&client);
            }

            #[test]
            fn bsr_spgemm_and_gram() {
                let client = <$runtime>::client(&$device);
                check_bsr_spgemm_and_gram::<$runtime, $float>(&client);
            }
        }
    };
}

#[cfg(feature = "cuda")]
tier8_suite!(
    cuda_f64,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaDevice::new(0),
    f64
);

#[cfg(feature = "cuda")]
tier8_suite!(
    cuda_f32,
    cubecl::cuda::CudaRuntime,
    cubecl::cuda::CudaDevice::new(0),
    f32
);

#[cfg(feature = "wgpu-spirv")]
tier8_suite!(
    wgpu_spirv_f64,
    cubecl::wgpu::WgpuRuntime,
    cubecl::wgpu::WgpuDevice::default(),
    f64
);

#[cfg(feature = "wgpu")]
tier8_suite!(
    wgpu_f32,
    cubecl::wgpu::WgpuRuntime,
    cubecl::wgpu::WgpuDevice::default(),
    f32
);
