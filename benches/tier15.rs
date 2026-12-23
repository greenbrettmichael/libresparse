//! Tier 15 GPU benchmark suite for `libresparse`:
//! Complete `cuSPARSE` 12.x & `cuDSS` 0.7.x Drop-In Parity.
//!
//! Workloads (matched identically in `benches/tier15_cuda_baseline.cpp`):
//! 1. Pillar 1 — `cuSPARSE` `SpVV`, `SpSM` & `SDDMM`:
//!    - `spvv`: `nnz = 262,144` sparse vector dot into `n = 2,097,152` dense vector
//!    - `csr_spsm`: 2D `256x256` (`n = 65,536`, 511 DAG levels) lower triangular solve, `nrhs = 8, 32`
//!    - `csr_sddmm`: `65,536 x 65,536` (`16 nnz/row` = `1.05M` nnz), `k = 32, 64`
//! 2. Pillar 2 — Format Conversions & Complex Sparse Parity:
//!    - `csr_to_csc`: 2D `512x512` (`n = 262,144`, `1.31M` nnz)
//!    - `zcsr_spgemm` & `zcsr_transpose`: 2D `256x256` (`n = 65,536`, `327K` nnz)
//! 3. Pillar 3 — GPU Banded Direct Solvers:
//!    - `gtsv2_nopivot`: single tridiagonal `m = 262,144`
//!    - `gtsv2`: pivoted tridiagonal `m = 65,536`
//!    - `gtsv2_nopivot_strided_batch`: `batch = 1024`, `m = 1024` (`1.05M` eqs)
//!    - `gpsv_strided_batch`: pentadiagonal `batch = 512`, `m = 1024` (`524K` eqs)
//! 4. Pillar 4 — `cuDSS` Diagnostics, IR, Shifted Refactor & Takahashi Selected Inverse:
//!    - 2D `256x256` (`n = 65,536`) & 3D `24^3` (`n = 13,824`):
//!      `solve_refined` (2 IR steps), `logdet`, `selected_diag_inv`, `factorize_shifted`
//! 5. Pillar 5 — Batched Uniform Direct, Schur Complement & Hybrid Out-of-Core:
//!    - `BatchedSparseCholesky` (packed GPU uniform):
//!      `batch = 64` x `32x32` (`n = 1,024` each) & `batch = 32` x `64x64` (`n = 4,096` each)
//!    - `SparseSchurSolver`: 2D `128x128` (`n = 16,384`) with `m_s = 256` boundary DOFs
//!    - `HybridSparseCholesky`: 3D `24^3` (`n = 13,824`) in-core vs forced hybrid-slab mode
//!
//! Run sequentially across backends:
//! - `cargo bench --bench tier15 --features cuda`
//! - `cargo bench --bench tier15 --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench tier15 --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    BatchedSparseCholesky, Complex, ComplexCsrMatrix, CsrMatrix, CsrTriangularAnalysis,
    DenseMatrix, DeviceVec, Diag, HybridMemoryConfig, HybridSparseCholesky, IrConfig, Ordering,
    SchurFactorKind, SparseCholesky, SparseSchurSolver, SparseVec, Transpose, Uplo, csr_sddmm,
    csr_spsm, csr_to_csc, gpsv_strided_batch, gtsv2, gtsv2_nopivot, gtsv2_nopivot_strided_batch,
    spvv, zcsr_spgemm, zcsr_transpose,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
    fn to_f64_val(self) -> f64 {
        self as f64
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
    fn from_f64_lossy(v: f64) -> Self {
        v
    }
    fn to_f64_val(self) -> f64 {
        self
    }
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

fn sync_device<R: Runtime>(client: &ComputeClient<R>) {
    cubecl::future::block_on(client.sync()).expect("device sync failed");
}

fn time_op<R: Runtime>(
    client: &ComputeClient<R>,
    warmup: usize,
    iters: usize,
    mut f: impl FnMut(),
) -> f64 {
    for _ in 0..warmup {
        f();
    }
    sync_device(client);
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        sync_device(client);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median_ms(times)
}

/// 2D 5-point SPD Laplacian `nx x ny` (`diag = 4.01`, off-diag = `-1.0`).
fn build_2d_laplacian<F: BenchFloat>(nx: usize, ny: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    row_ptr.push(0);
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;
            if y > 0 {
                col_ind.push((i - nx) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if x > 0 {
                col_ind.push((i - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            col_ind.push(i as i32);
            vals.push(F::from_f64_lossy(4.01));
            if x + 1 < nx {
                col_ind.push((i + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if y + 1 < ny {
                col_ind.push((i + nx) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (n, row_ptr, col_ind, vals)
}

/// Lower triangle of 2D 5-point Laplacian (`diag = 4.0`, sub-diags = `-0.5`).
fn build_2d_lower_tri<F: BenchFloat>(nx: usize, ny: usize) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(3 * n);
    let mut vals = Vec::with_capacity(3 * n);
    row_ptr.push(0);
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;
            if y > 0 {
                col_ind.push((i - nx) as i32);
                vals.push(F::from_f64_lossy(-0.5));
            }
            if x > 0 {
                col_ind.push((i - 1) as i32);
                vals.push(F::from_f64_lossy(-0.5));
            }
            col_ind.push(i as i32);
            vals.push(F::from_f64_lossy(4.0));
            row_ptr.push(col_ind.len() as i32);
        }
    }
    (n, row_ptr, col_ind, vals)
}

/// 3D 7-point SPD Laplacian `nx x ny x nz` (`diag = 6.01`, off-diag = `-1.0`).
fn build_3d_laplacian<F: BenchFloat>(
    nx: usize,
    ny: usize,
    nz: usize,
) -> (usize, Vec<i32>, Vec<i32>, Vec<F>) {
    let n = nx * ny * nz;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(7 * n);
    let mut vals = Vec::with_capacity(7 * n);
    row_ptr.push(0);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = (z * ny + y) * nx + x;
                if z > 0 {
                    col_ind.push((i - nx * ny) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y > 0 {
                    col_ind.push((i - nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if x > 0 {
                    col_ind.push((i - 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                col_ind.push(i as i32);
                vals.push(F::from_f64_lossy(6.01));
                if x + 1 < nx {
                    col_ind.push((i + 1) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if y + 1 < ny {
                    col_ind.push((i + nx) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                if z + 1 < nz {
                    col_ind.push((i + nx * ny) as i32);
                    vals.push(F::from_f64_lossy(-1.0));
                }
                row_ptr.push(col_ind.len() as i32);
            }
        }
    }
    (n, row_ptr, col_ind, vals)
}

/// Deterministic `n x n` sparse pattern with `deg` sorted nonzeros per row (for SDDMM).
fn build_sddmm_pattern<F: BenchFloat>(n: usize, deg: usize) -> (Vec<i32>, Vec<i32>, Vec<F>) {
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_ind = Vec::with_capacity(n * deg);
    let mut vals = Vec::with_capacity(n * deg);
    row_ptr.push(0);
    let mut cols = Vec::with_capacity(deg);
    for r in 0..n {
        cols.clear();
        for t in 0..deg {
            let c = (r.wrapping_mul(1315423911) ^ (t.wrapping_mul(2654435761))) % n;
            cols.push(c as i32);
        }
        cols.sort_unstable();
        cols.dedup();
        for &c in &cols {
            col_ind.push(c);
            vals.push(F::from_f64_lossy(0.0));
        }
        row_ptr.push(col_ind.len() as i32);
    }
    (row_ptr, col_ind, vals)
}

fn bench_pillar1<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!("\n--- Pillar 1: SpVV, Multi-RHS SpSM & SDDMM ({}) ---", F::NAME);

    // 1. SpVV: nnz = 262,144 into n = 2,097,152
    let n_vec = 2_097_152usize;
    let nnz_sv = 262_144usize;
    let sv_idx: Vec<i32> = (0..nnz_sv).map(|i| (i * 8) as i32).collect();
    let sv_val: Vec<F> = (0..nnz_sv)
        .map(|i| F::from_f64_lossy(1.0 + (i % 7) as f64 * 0.1))
        .collect();
    let y_host: Vec<F> = (0..n_vec)
        .map(|i| F::from_f64_lossy(0.5 + (i % 13) as f64 * 0.05))
        .collect();
    let sv = SparseVec::from_host(client, n_vec, &sv_idx, &sv_val).unwrap();
    let y_vec = DeviceVec::from_slice(client, &y_host);
    let t_spvv = time_op(client, 3, 15, || {
        let _ = spvv(client, &sv, &y_vec).unwrap();
    });
    println!(
        "  SpVV (nnz=262K, n=2.1M):             {:.3} ms",
        t_spvv
    );

    // 2. SpSM: 2D 256x256 lower triangular (n=65,536, nnz~196K, 511 levels), nrhs=8 and 32
    let (n, rp, ci, vals) = build_2d_lower_tri::<F>(256, 256);
    let l_mat = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
    let ana = CsrTriangularAnalysis::analyze_csr(client, &l_mat, Uplo::Lower).unwrap();
    for &nrhs in &[8usize, 32] {
        let b_host: Vec<F> = (0..n * nrhs)
            .map(|i| F::from_f64_lossy(1.0 + (i % 11) as f64 * 0.1))
            .collect();
        let b_mat = DenseMatrix::from_col_major(client, n, nrhs, &b_host).unwrap();
        let mut x_mat = DenseMatrix::<R, F>::zeros(client, n, nrhs);
        let t_spsm = time_op(client, 2, 10, || {
            csr_spsm(
                client,
                &ana,
                &l_mat,
                Diag::NonUnit,
                F::from_f64_lossy(1.0),
                &b_mat,
                &mut x_mat,
            )
            .unwrap();
        });
        let gflops = (2.0 * (ci.len() as f64) * (nrhs as f64)) / (t_spsm * 1e6);
        println!(
            "  SpSM 2D-256^2 L (nrhs={:>2}):          {:.3} ms  ({:.1} GF/s)",
            nrhs, t_spsm, gflops
        );
    }

    // 3. SDDMM: 65,536 x 65,536 (16 nnz/row ~ 1.05M nnz), k = 32 and 64
    let n_sd = 65_536usize;
    let (srp, sci, svals) = build_sddmm_pattern::<F>(n_sd, 16);
    let nnz_sd = sci.len();
    let mut c_csr = CsrMatrix::from_host(client, n_sd, n_sd, &srp, &sci, &svals).unwrap();
    for &k in &[32usize, 64] {
        let a_host: Vec<F> = (0..n_sd * k)
            .map(|i| F::from_f64_lossy(((i % 19) as f64 - 9.0) * 0.05))
            .collect();
        let b_host: Vec<F> = (0..n_sd * k)
            .map(|i| F::from_f64_lossy(((i % 23) as f64 - 11.0) * 0.04))
            .collect();
        let a_dense = DenseMatrix::from_col_major(client, n_sd, k, &a_host).unwrap();
        let b_dense = DenseMatrix::from_col_major(client, n_sd, k, &b_host).unwrap();
        let t_sddmm = time_op(client, 2, 10, || {
            csr_sddmm(
                client,
                Transpose::NoTrans,
                Transpose::Trans,
                F::from_f64_lossy(1.0),
                &a_dense,
                &b_dense,
                F::from_f64_lossy(0.0),
                &mut c_csr,
            )
            .unwrap();
        });
        let gflops = (2.0 * (nnz_sd as f64) * (k as f64)) / (t_sddmm * 1e6);
        println!(
            "  SDDMM 65Kx65K (1.05M nnz, k={:>2}):     {:.3} ms  ({:.1} GF/s)",
            k, t_sddmm, gflops
        );
    }
}

fn bench_pillar2<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n--- Pillar 2: Format Conversions & Complex Sparse ({}) ---",
        F::NAME
    );

    // 1. CSR -> CSC on 2D 512x512 (n=262,144, nnz=1.31M)
    let (n512, rp512, ci512, v512) = build_2d_laplacian::<F>(512, 512);
    let a512 = CsrMatrix::from_host(client, n512, n512, &rp512, &ci512, &v512).unwrap();
    let t_csc = time_op(client, 2, 10, || {
        let _ = csr_to_csc(client, &a512).unwrap();
    });
    println!(
        "  csr_to_csc 2D-512^2 (1.31M nnz):     {:.3} ms",
        t_csc
    );

    // 2. Complex zcsr_transpose & zcsr_spgemm on 2D 256x256 (n=65,536, nnz=327K)
    let (n256, rp256, ci256, v256) = build_2d_laplacian::<F>(256, 256);
    let zv: Vec<Complex<F>> = v256
        .iter()
        .enumerate()
        .map(|(i, &re)| Complex::new(re, F::from_f64_lossy(0.25 * ((i % 5) as f64 - 2.0))))
        .collect();
    let za = ComplexCsrMatrix::from_host(client, n256, n256, &rp256, &ci256, &zv).unwrap();
    let t_ztr = time_op(client, 2, 10, || {
        let _ = zcsr_transpose(client, &za, true).unwrap();
    });
    let t_zspg = time_op(client, 2, 8, || {
        let _ = zcsr_spgemm(client, &za, &za).unwrap();
    });
    println!(
        "  zcsr_transpose 2D-256^2 (327K nnz):  {:.3} ms",
        t_ztr
    );
    println!(
        "  zcsr_spgemm A*A 2D-256^2 (850K C):   {:.3} ms",
        t_zspg
    );
}

fn bench_pillar3<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n--- Pillar 3: GPU Banded Direct Solvers ({}) ---",
        F::NAME
    );

    // 1. gtsv2_nopivot: m = 262,144
    let m_big = 262_144usize;
    let dl_h = vec![F::from_f64_lossy(-1.0); m_big];
    let d_h = vec![F::from_f64_lossy(4.0); m_big];
    let du_h = vec![F::from_f64_lossy(-1.0); m_big];
    let rhs_h: Vec<F> = (0..m_big)
        .map(|i| F::from_f64_lossy(1.0 + (i % 17) as f64 * 0.1))
        .collect();
    let dl = DeviceVec::from_slice(client, &dl_h);
    let d = DeviceVec::from_slice(client, &d_h);
    let du = DeviceVec::from_slice(client, &du_h);
    let mut x = DeviceVec::from_slice(client, &rhs_h);
    let t_nopiv = time_op(client, 2, 10, || {
        gtsv2_nopivot(client, m_big, &dl, &d, &du, &mut x).unwrap();
    });
    println!(
        "  gtsv2_nopivot (m=262,144):           {:.3} ms",
        t_nopiv
    );

    // 2. gtsv2 (pivoted): m = 65,536
    let m_piv = 65_536usize;
    let dl_p = DeviceVec::from_slice(client, &dl_h[..m_piv]);
    let d_p = DeviceVec::from_slice(client, &d_h[..m_piv]);
    let du_p = DeviceVec::from_slice(client, &du_h[..m_piv]);
    let mut x_p = DeviceVec::from_slice(client, &rhs_h[..m_piv]);
    let t_piv = time_op(client, 2, 8, || {
        gtsv2(client, m_piv, &dl_p, &d_p, &du_p, &mut x_p).unwrap();
    });
    println!(
        "  gtsv2 pivoted (m=65,536):            {:.3} ms",
        t_piv
    );

    // 3. gtsv2_nopivot_strided_batch: batch=1024, m=1024 (1.05M eqs)
    let b_cnt = 1024usize;
    let m_b = 1024usize;
    let tot = b_cnt * m_b;
    let dl_b = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); tot]);
    let d_b = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(4.0); tot]);
    let du_b = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); tot]);
    let rhs_b: Vec<F> = (0..tot)
        .map(|i| F::from_f64_lossy(1.0 + (i % 13) as f64 * 0.1))
        .collect();
    let mut x_b = DeviceVec::from_slice(client, &rhs_b);
    let t_batch = time_op(client, 2, 10, || {
        gtsv2_nopivot_strided_batch(client, m_b, &dl_b, &d_b, &du_b, &mut x_b, b_cnt, m_b)
            .unwrap();
    });
    let eq_per_s = (tot as f64) / (t_batch * 1e3); // Meq/s
    println!(
        "  gtsv2_nopivot_batch (1024x1024):     {:.3} ms  ({:.1} Meq/s)",
        t_batch, eq_per_s
    );

    // 4. gpsv_strided_batch: pentadiagonal batch=512, m=1024 (524K eqs)
    let pb_cnt = 512usize;
    let pm = 1024usize;
    let ptot = pb_cnt * pm;
    let ds_p = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(0.2); ptot]);
    let dl_p5 = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); ptot]);
    let d_p5 = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(6.0); ptot]);
    let du_p5 = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(-1.0); ptot]);
    let dw_p = DeviceVec::from_slice(client, &vec![F::from_f64_lossy(0.2); ptot]);
    let mut x_p5 = DeviceVec::from_slice(client, &rhs_b[..ptot]);
    let t_penta = time_op(client, 2, 10, || {
        gpsv_strided_batch(
            client, pm, &ds_p, &dl_p5, &d_p5, &du_p5, &dw_p, &mut x_p5, pb_cnt, pm,
        )
        .unwrap();
    });
    println!(
        "  gpsv_strided_batch (512x1024):       {:.3} ms  ({:.1} Meq/s)",
        t_penta,
        (ptot as f64) / (t_penta * 1e3)
    );
}

fn bench_pillar4<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n--- Pillar 4: cuDSS Diagnostics, IR, Shifted Refactor & Takahashi ({}) ---",
        F::NAME
    );

    for &(label, nx, ny, nz) in &[("2D-256^2 (65.5K)", 256, 256, 1), ("3D-24^3 (13.8K)", 24, 24, 24)] {
        let (n, rp, ci, vals) = if nz == 1 {
            build_2d_laplacian::<F>(nx, ny)
        } else {
            build_3d_laplacian::<F>(nx, ny, nz)
        };
        let a = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let mut solver = SparseCholesky::analyze_csr(client, &a, Ordering::NestedDissection).unwrap();
        solver.factorize(client, &a).unwrap();
        let b_host: Vec<F> = (0..n)
            .map(|i| F::from_f64_lossy(1.0 + (i % 19) as f64 * 0.05))
            .collect();
        let b = DeviceVec::from_slice(client, &b_host);
        let mut x = DeviceVec::<R, F>::zeros(client, n);

        let t_slv = time_op(client, 2, 8, || {
            solver.solve(client, &b, &mut x).unwrap();
        });
        let ir_cfg = IrConfig {
            max_steps: 2,
            rtol: 0.0, // force exact 2 IR steps to match CUDSS_CONFIG_IR_N_STEPS=2
        };
        let t_ir = time_op(client, 2, 8, || {
            let _ = solver.solve_refined(client, &a, &b, &mut x, &ir_cfg).unwrap();
        });
        let t_shift = time_op(client, 1, 5, || {
            solver
                .factorize_shifted(client, &a, F::from_f64_lossy(0.5))
                .unwrap();
        });
        let t_logdet = time_op(client, 2, 8, || {
            let _ = solver.logdet(client).unwrap();
        });
        let t_tak = time_op(client, 1, 3, || {
            let _ = solver.selected_diag_inv(client).unwrap();
        });
        println!(
            "  {} | slv={:.3} ms  IR(2)={:.3} ms  shift_fac={:.3} ms  logdet={:.3} ms  takahashi={:.3} ms  (L_nnz={})",
            label,
            t_slv,
            t_ir,
            t_shift,
            t_logdet,
            t_tak,
            solver.factor_nnz()
        );
    }
}

fn bench_pillar5<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>) {
    println!(
        "\n--- Pillar 5: Batched Direct, Schur Complement & Hybrid Out-of-Core ({}) ---",
        F::NAME
    );

    // 1. BatchedSparseCholesky (uniform packed GPU): (64 x 32^2) and (32 x 64^2)
    for &(batch, nx) in &[(64usize, 32usize), (32usize, 64usize)] {
        let (n, rp, ci, vals) = build_2d_laplacian::<F>(nx, nx);
        let nnz = ci.len();
        let tmpl = CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap();
        let mut bchol =
            BatchedSparseCholesky::analyze_uniform(client, &tmpl, batch, Ordering::Amd).unwrap();
        let mut packed_vals = Vec::with_capacity(batch * nnz);
        for b in 0..batch {
            let shift = 1.0 + 0.01 * (b as f64);
            for &v in &vals {
                packed_vals.push(F::from_f64_lossy(v.to_f64_val() * shift));
            }
        }
        let packed_v_dev = DeviceVec::from_slice(client, &packed_vals);
        let packed_b_host: Vec<F> = (0..batch * n)
            .map(|i| F::from_f64_lossy(1.0 + (i % 13) as f64 * 0.05))
            .collect();
        let packed_b_dev = DeviceVec::from_slice(client, &packed_b_host);
        let mut packed_x_dev = DeviceVec::<R, F>::zeros(client, batch * n);

        let t_bfac = time_op(client, 2, 8, || {
            bchol.factorize_packed_values(client, &packed_v_dev).unwrap();
        });
        let t_bslv = time_op(client, 2, 8, || {
            bchol
                .solve_packed(client, &packed_b_dev, &mut packed_x_dev)
                .unwrap();
        });
        println!(
            "  BatchedChol ({:>2}x{}^2, gpu={}): fac={:.3} ms  slv={:.3} ms  tot={:.3} ms",
            batch,
            nx,
            bchol.is_gpu_uniform_batched(),
            t_bfac,
            t_bslv,
            t_bfac + t_bslv
        );
    }

    // 2. SparseSchurSolver: 2D 128x128 (n=16,384) with m_s = 256 interface DOFs (last 2 rows)
    let (n128, rp128, ci128, v128) = build_2d_laplacian::<F>(128, 128);
    let a128 = CsrMatrix::from_host(client, n128, n128, &rp128, &ci128, &v128).unwrap();
    let schur_idx: Vec<usize> = ((n128 - 256)..n128).collect();
    let mut schur = SparseSchurSolver::analyze(
        client,
        &a128,
        &schur_idx,
        SchurFactorKind::Cholesky,
        Ordering::NestedDissection,
    )
    .unwrap();
    let t_schur = time_op(client, 1, 5, || {
        schur.factorize(client, &a128).unwrap();
    });
    println!(
        "  SparseSchur 2D-128^2 (m_s=256):      fac+S={:.3} ms",
        t_schur
    );

    // 3. HybridSparseCholesky: 3D 24^3 (n=13,824) in-core vs forced hybrid-slabs (2 MB limit)
    let (n3d, rp3d, ci3d, v3d) = build_3d_laplacian::<F>(24, 24, 24);
    let a3d = CsrMatrix::from_host(client, n3d, n3d, &rp3d, &ci3d, &v3d).unwrap();
    let b3d_h: Vec<F> = (0..n3d).map(|i| F::from_f64_lossy(1.0 + (i % 7) as f64)).collect();
    let b3d = DeviceVec::from_slice(client, &b3d_h);
    let mut x3d = DeviceVec::<R, F>::zeros(client, n3d);

    let cfg_incore = HybridMemoryConfig {
        device_memory_limit_bytes: 512 * 1024 * 1024,
        enable_hybrid_mode: true,
    };
    let mut h_in =
        HybridSparseCholesky::analyze_csr(client, &a3d, Ordering::NestedDissection, cfg_incore)
            .unwrap();
    let t_in_fac = time_op(client, 1, 5, || {
        h_in.factorize(client, &a3d).unwrap();
    });
    let t_in_slv = time_op(client, 1, 5, || {
        h_in.solve(client, &b3d, &mut x3d).unwrap();
    });

    let cfg_hyb = HybridMemoryConfig {
        device_memory_limit_bytes: 2 * 1024 * 1024,
        enable_hybrid_mode: true,
    };
    let mut h_ooc =
        HybridSparseCholesky::analyze_csr(client, &a3d, Ordering::NestedDissection, cfg_hyb)
            .unwrap();
    let t_hyb_fac = time_op(client, 1, 5, || {
        h_ooc.factorize(client, &a3d).unwrap();
    });
    let t_hyb_slv = time_op(client, 1, 5, || {
        h_ooc.solve(client, &b3d, &mut x3d).unwrap();
    });
    let st = h_ooc.stats();
    println!(
        "  HybridChol 3D-24^3 in-core:          fac={:.3} ms  slv={:.3} ms",
        t_in_fac, t_in_slv
    );
    println!(
        "  HybridChol 3D-24^3 OOC (2MB limit):  fac={:.3} ms  slv={:.3} ms  (slabs={}, peak={:.1} MB)",
        t_hyb_fac,
        t_hyb_slv,
        st.num_slabs,
        st.peak_device_bytes as f64 / (1024.0 * 1024.0)
    );
}

fn run_all<R: Runtime, F: BenchFloat>(backend: &str, client: &ComputeClient<R>) {
    println!(
        "\n========================================================================\n\
         libresparse Tier 15 Benchmark — {} ({})\n\
         ========================================================================",
        backend,
        F::NAME
    );
    bench_pillar1::<R, F>(client);
    bench_pillar2::<R, F>(client);
    bench_pillar3::<R, F>(client);
    bench_pillar4::<R, F>(client);
    bench_pillar5::<R, F>(client);
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let device = cubecl::cuda::CudaDevice::new(0);
        let client = cubecl::cuda::CudaRuntime::client(&device);
        run_all::<cubecl::cuda::CudaRuntime, f64>("CUDA", &client);
        run_all::<cubecl::cuda::CudaRuntime, f32>("CUDA", &client);
    }

    #[cfg(all(not(feature = "cuda"), feature = "wgpu-spirv"))]
    {
        let device = cubecl::wgpu::WgpuDevice::default();
        let client = cubecl::wgpu::WgpuRuntime::client(&device);
        run_all::<cubecl::wgpu::WgpuRuntime, f64>("WGPU-SPIRV", &client);
        run_all::<cubecl::wgpu::WgpuRuntime, f32>("WGPU-SPIRV", &client);
    }

    #[cfg(all(not(feature = "cuda"), not(feature = "wgpu-spirv"), feature = "wgpu"))]
    {
        let device = cubecl::wgpu::WgpuDevice::default();
        let client = cubecl::wgpu::WgpuRuntime::client(&device);
        run_all::<cubecl::wgpu::WgpuRuntime, f32>("WGPU (WGSL)", &client);
    }
}
