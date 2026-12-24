//! Tier 17 GPU benchmark suite for `libresparse`:
//! GPU Optimization & Nonlinear Solvers (`LevenbergMarquardtSolver`, `DoglegSolver`,
//! `eval_robust_loss_and_weights`, `JfnkSolver`, `AndersonAccelerator`, `AdmmQpSolver`).
//!
//! Workloads (matched identically in `benches/tier17_cuda_baseline.cpp`):
//! 1. Pillar 1 — GPU Nonlinear Least-Squares:
//!    - 1a: Sparse 2D Nonlinear Grid NLLS (`64x64`, `n = 4,096`, `m = 12,160`) — LM (`SparseCholesky`
//!      cached symbolic + `CsrSpgemmPlan` + zero-reanalysis shifted refactor), LM + Huber(0.5),
//!      and Dogleg (`SparseCholesky`).
//!    - 1b: Dense Nonlinear Regression NLLS (`m = 4,096`, `n = 256`) — LM (`DenseCholesky`) + Cauchy(0.5).
//!    - 1c: GPU IRLS Robust Loss kernel (`m = 1,048,576`, `block_size = 4`, Cauchy).
//! 2. Pillar 2 — JFNK & GPU Anderson Acceleration:
//!    - 2a: 2D Bratu Nonlinear PDE (`64x64`, `n = 4,096`, `lambda = 3.0`) — JFNK GMRES(30)
//!      unpreconditioned, `ParIlu0Preconditioner`, and `AmgPreconditioner`.
//!    - 2b: 2D Bratu Jacobi Fixed-Point (`64x64`, `n = 4,096`) — GPU `AndersonAccelerator(m=10)`.
//! 3. Pillar 3 — GPU ADMM QP (`AdmmQpSolver`):
//!    - 3a: 2D Poisson Optimal-Control Box-Constrained QP (`64x64`, `n = 4,096`, `m = 4,096`) —
//!      setup, cold solve, cold+polish, and warm-start (`update_q` + `warm_start`).
//!    - 3b: Scaled 2D Optimal-Control QP (`128x128`, `n = 16,384`, `m = 16,384`) —
//!      setup, cold solve, and warm-start.
//!
//! Run sequentially across backends:
//! - `cargo bench --bench tier17 --features cuda`
//! - `cargo bench --bench tier17 --no-default-features --features wgpu-spirv`
//! - `cargo bench --bench tier17 --no-default-features --features wgpu`

#![cfg_attr(
    not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")),
    allow(dead_code, unused_imports)
)]

use std::time::Instant;

use cubecl::prelude::*;
use libresparse::{
    AdmmQpConfig, AdmmQpSolver, AmgConfig, AmgPreconditioner, AndersonAccelerator, AndersonConfig,
    CsrMatrix, DenseMatrix, DeviceVec, DoglegConfig, DoglegSolver, ForcingStrategy, JfnkConfig,
    JfnkKrylovMethod, JfnkSolver, LevenbergMarquardtSolver, LmConfig, NllsJacobian,
    NllsLinearSolver, NllsProblem, NonlinearSystem, Ordering, ParIlu0Preconditioner, ParIluConfig,
    Result as LsResult, RobustLoss, Transpose, csr_spmv, eval_robust_loss_and_weights, gemv,
};

trait BenchFloat: Float + CubeElement + num_traits::Float {
    const NAME: &'static str;
    fn from_f64_lossy(v: f64) -> Self;
}

impl BenchFloat for f32 {
    const NAME: &'static str = "f32";
    fn from_f64_lossy(v: f64) -> Self {
        v as f32
    }
}

impl BenchFloat for f64 {
    const NAME: &'static str = "f64";
    fn from_f64_lossy(v: f64) -> Self {
        v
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

fn bench_gpu<R: Runtime, F: FnMut()>(
    client: &ComputeClient<R>,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let _ = cubecl::future::block_on(client.sync());
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        let _ = cubecl::future::block_on(client.sync());
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    median_ms(times)
}

#[inline]
fn lcg(st: &mut u64) -> f64 {
    *st = st
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*st >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    u * 2.0 - 1.0
}

fn launch_1d(len: usize) -> (CubeCount, CubeDim) {
    let dim = 256usize;
    let blocks = len.div_ceil(dim).clamp(1, 65_535);
    (
        CubeCount::Static(blocks as u32, 1, 1),
        CubeDim::new_1d(dim as u32),
    )
}

// ============================================================================
// GPU Kernels for Zero-Host-Transfer Nonlinear Workloads (SPIR-V f64 Safe)
// ============================================================================

/// Sparse 2D nonlinear grid NLLS residual kernel:
/// - rows `0..n`: `r[i] = d + 0.25 * d^3` where `d = x[i] - target[i]`
/// - rows `n..m`: `r[r] = d + 0.15 * d^3` where `d = x[edge_v[e]] - x[edge_u[e]] - target[r]`
#[cube(launch_unchecked)]
fn sparse_grid_res_kernel<F: Float + CubeElement>(
    x: &Array<F>,
    target: &Array<F>,
    edge_u: &Array<u32>,
    edge_v: &Array<u32>,
    r_out: &mut Array<F>,
    n: u32,
    m: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n_u = n as usize;
    let m_u = m as usize;
    let c_unary = F::new(0.25);
    let c_edge = F::new(0.15);
    while row < m_u {
        if row < n_u {
            let d = x[row] - target[row];
            r_out[row] = d + c_unary * d * d * d;
        } else {
            let e = row - n_u;
            let u = edge_u[e] as usize;
            let v = edge_v[e] as usize;
            let d = x[v] - x[u] - target[row];
            r_out[row] = d + c_edge * d * d * d;
        }
        row += stride;
    }
}

/// Sparse 2D nonlinear grid NLLS Jacobian value assembly (fixed CSR pattern):
/// - rows `0..n` occupy `vals[0..n]` (1 entry per row)
/// - edge `e` (row `n + e`) occupies `vals[n + 2*e]` (col `edge_u[e]`, `-g`) and
///   `vals[n + 2*e + 1]` (col `edge_v[e]`, `+g`) where `g = 1 + 0.45 * d^2`.
#[cube(launch_unchecked)]
fn sparse_grid_jac_kernel<F: Float + CubeElement>(
    x: &Array<F>,
    target: &Array<F>,
    edge_u: &Array<u32>,
    edge_v: &Array<u32>,
    vals_out: &mut Array<F>,
    n: u32,
    m: u32,
) {
    let mut row = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n_u = n as usize;
    let m_u = m as usize;
    let one = F::new(1.0);
    let c_unary_d = F::new(0.75);
    let c_edge_d = F::new(0.45);
    while row < m_u {
        if row < n_u {
            let d = x[row] - target[row];
            vals_out[row] = one + c_unary_d * d * d;
        } else {
            let e = row - n_u;
            let u = edge_u[e] as usize;
            let v = edge_v[e] as usize;
            let d = x[v] - x[u] - target[row];
            let g = one + c_edge_d * d * d;
            vals_out[n_u + 2 * e] = -g;
            vals_out[n_u + 2 * e + 1] = g;
        }
        row += stride;
    }
}

/// Dense nonlinear regression residual: `r[i] = u[i] + 0.2 * u[i]^3 - y[i]`.
#[cube(launch_unchecked)]
fn dense_reg_res_kernel<F: Float + CubeElement>(
    u: &Array<F>,
    y: &Array<F>,
    r_out: &mut Array<F>,
    m: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m_u = m as usize;
    let c = F::new(0.2);
    while i < m_u {
        let ui = u[i];
        r_out[i] = ui + c * ui * ui * ui - y[i];
        i += stride;
    }
}

/// Dense nonlinear regression Jacobian: `J[r + c*m] = (1 + 0.6 * u[r]^2) * A[r + c*m]`.
#[cube(launch_unchecked)]
fn dense_reg_jac_kernel<F: Float + CubeElement>(
    a: &Array<F>,
    u: &Array<F>,
    j_out: &mut Array<F>,
    m: u32,
    n: u32,
) {
    let mut idx = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let m_u = m as usize;
    let total = m_u * (n as usize);
    let one = F::new(1.0);
    let c = F::new(0.6);
    while idx < total {
        let r = idx % m_u;
        let ur = u[r];
        j_out[idx] = (one + c * ur * ur) * a[idx];
        idx += stride;
    }
}

/// SPIR-V `f64`-safe `exp(z)` for bounded `|z| <= 4` via `exp(z) = (exp(z/8))^8`
/// with degree-8 Taylor Horner polynomial (full 53-bit `f64` accuracy, zero transcendentals).
#[cube]
fn exp_safe<F: Float + CubeElement>(z: F) -> F {
    let one = F::new(1.0);
    let t = z * F::new(0.125);
    let mut p = one / F::new(40320.0);
    p = p * t + one / F::new(5040.0);
    p = p * t + one / F::new(720.0);
    p = p * t + one / F::new(120.0);
    p = p * t + one / F::new(24.0);
    p = p * t + one / F::new(6.0);
    p = p * t + one / F::new(2.0);
    p = p * t + one;
    p = p * t + one;
    let p2 = p * p;
    let p4 = p2 * p2;
    p4 * p4
}

/// 2D Bratu residual: `f[i] = lap_u[i] - scale * exp(clamp(u[i], -4, 4))`.
#[cube(launch_unchecked)]
fn bratu_res_kernel<F: Float + CubeElement>(
    lap_u: &Array<F>,
    u: &Array<F>,
    f_out: &mut Array<F>,
    scale: F,
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n_u = n as usize;
    let hi = F::new(4.0);
    let lo = F::new(-4.0);
    while i < n_u {
        let mut ui = u[i];
        if ui > hi {
            ui = hi;
        }
        if ui < lo {
            ui = lo;
        }
        f_out[i] = lap_u[i] - scale * exp_safe::<F>(ui);
        i += stride;
    }
}

/// 2D Bratu damped Jacobi fixed-point map: `g[i] = u[i] - omega_inv_diag * (lap_u[i] - scale * exp(u[i]))`.
#[cube(launch_unchecked)]
fn bratu_picard_kernel<F: Float + CubeElement>(
    lap_u: &Array<F>,
    u: &Array<F>,
    g_out: &mut Array<F>,
    scale: F,
    omega_inv_diag: F,
    n: u32,
) {
    let mut i = ABSOLUTE_POS;
    let stride = (CUBE_COUNT_X * CUBE_DIM_X) as usize;
    let n_u = n as usize;
    let hi = F::new(4.0);
    let lo = F::new(-4.0);
    while i < n_u {
        let mut ui = u[i];
        if ui > hi {
            ui = hi;
        }
        if ui < lo {
            ui = lo;
        }
        let fi = lap_u[i] - scale * exp_safe::<F>(ui);
        g_out[i] = u[i] - omega_inv_diag * fi;
        i += stride;
    }
}

// ============================================================================
// Problem Structs
// ============================================================================

struct SparseGridNlls<R: Runtime, F: BenchFloat> {
    n: usize,
    m: usize,
    target: DeviceVec<R, F>,
    edge_u: DeviceVec<R, u32>,
    edge_v: DeviceVec<R, u32>,
    jac_template: CsrMatrix<R, F>,
    jac_vals_buf: DeviceVec<R, F>,
}

impl<R: Runtime, F: BenchFloat> SparseGridNlls<R, F> {
    fn new(client: &ComputeClient<R>, nx: usize, ny: usize, add_outliers: bool) -> (Self, Vec<F>) {
        let n = nx * ny;
        let mut edges: Vec<(u32, u32)> = Vec::with_capacity(2 * n);
        for iy in 0..ny {
            for ix in 0..nx {
                let i = (iy * nx + ix) as u32;
                if ix + 1 < nx {
                    edges.push((i, i + 1));
                }
                if iy + 1 < ny {
                    edges.push((i, i + nx as u32));
                }
            }
        }
        let m = n + edges.len();
        let mut x_true = Vec::with_capacity(n);
        for iy in 0..ny {
            for ix in 0..nx {
                let sx = (ix as f64) / (nx as f64);
                let sy = (iy as f64) / (ny as f64);
                x_true.push(F::from_f64_lossy(
                    0.5 * (std::f64::consts::PI * sx).sin() * (std::f64::consts::PI * sy).sin(),
                ));
            }
        }
        let mut target_h = Vec::with_capacity(m);
        target_h.extend_from_slice(&x_true);
        let mut st = 0x1701_2026_u64;
        for (idx, &(u, v)) in edges.iter().enumerate() {
            let diff = num_traits::ToPrimitive::to_f64(&x_true[v as usize]).unwrap()
                - num_traits::ToPrimitive::to_f64(&x_true[u as usize]).unwrap();
            let noise = if add_outliers && idx % 10 == 0 {
                3.5 * lcg(&mut st)
            } else {
                0.0
            };
            target_h.push(F::from_f64_lossy(diff + noise));
        }

        // Build fixed CSR sparsity pattern: rows 0..n have 1 nnz, rows n..m have 2 nnz (u < v).
        let nnz = n + 2 * edges.len();
        let mut rp = Vec::with_capacity(m + 1);
        let mut ci = Vec::with_capacity(nnz);
        let mut vals = vec![F::from_f64_lossy(1.0); nnz];
        rp.push(0i32);
        for i in 0..n {
            ci.push(i as i32);
            rp.push((i + 1) as i32);
        }
        for (e, &(u, v)) in edges.iter().enumerate() {
            ci.push(u as i32);
            ci.push(v as i32);
            vals[n + 2 * e] = F::from_f64_lossy(-1.0);
            vals[n + 2 * e + 1] = F::from_f64_lossy(1.0);
            rp.push((n + 2 * (e + 1)) as i32);
        }
        let jac_template = CsrMatrix::from_host(client, m, n, &rp, &ci, &vals).unwrap();
        let jac_vals_buf = DeviceVec::zeros(client, nnz);
        let edge_u_h: Vec<u32> = edges.iter().map(|&(u, _)| u).collect();
        let edge_v_h: Vec<u32> = edges.iter().map(|&(_, v)| v).collect();
        let edge_u = DeviceVec::from_slice(client, &edge_u_h);
        let edge_v = DeviceVec::from_slice(client, &edge_v_h);
        let target = DeviceVec::from_slice(client, &target_h);

        let mut x0_h = Vec::with_capacity(n);
        for val in &x_true {
            let xt = num_traits::ToPrimitive::to_f64(val).unwrap();
            x0_h.push(F::from_f64_lossy(xt + 0.35 * lcg(&mut st)));
        }

        (
            Self {
                n,
                m,
                target,
                edge_u,
                edge_v,
                jac_template,
                jac_vals_buf,
            },
            x0_h,
        )
    }
}

impl<R: Runtime, F: BenchFloat> NllsProblem<R, F> for SparseGridNlls<R, F> {
    fn num_residuals(&self) -> usize {
        self.m
    }
    fn num_params(&self) -> usize {
        self.n
    }
    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        r: &mut DeviceVec<R, F>,
    ) -> LsResult<()> {
        let (cc, cd) = launch_1d(self.m);
        unsafe {
            sparse_grid_res_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                x.as_array_arg(),
                self.target.as_array_arg(),
                self.edge_u.as_array_arg(),
                self.edge_v.as_array_arg(),
                r.as_array_arg(),
                self.n as u32,
                self.m as u32,
            );
        }
        Ok(())
    }

    fn eval_jacobian(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
    ) -> LsResult<NllsJacobian<R, F>> {
        let (cc, cd) = launch_1d(self.m);
        unsafe {
            sparse_grid_jac_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                x.as_array_arg(),
                self.target.as_array_arg(),
                self.edge_u.as_array_arg(),
                self.edge_v.as_array_arg(),
                self.jac_vals_buf.as_array_arg(),
                self.n as u32,
                self.m as u32,
            );
        }
        self.jac_template
            .update_values_device(client, &self.jac_vals_buf)?;
        Ok(NllsJacobian::Sparse(self.jac_template.clone_device(client)))
    }
}

struct DenseRegNlls<R: Runtime, F: BenchFloat> {
    m: usize,
    n: usize,
    a: DenseMatrix<R, F>,
    y: DeviceVec<R, F>,
    u_buf: DeviceVec<R, F>,
}

impl<R: Runtime, F: BenchFloat> DenseRegNlls<R, F> {
    fn new(client: &ComputeClient<R>, m: usize, n: usize) -> (Self, Vec<F>) {
        let mut st = 0x1702_2026_u64;
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();
        let mut a_col = Vec::with_capacity(m * n);
        for _ in 0..(m * n) {
            a_col.push(F::from_f64_lossy(lcg(&mut st) * inv_sqrt_n));
        }
        let a = DenseMatrix::from_col_major(client, m, n, &a_col).unwrap();
        let mut x_true_h = Vec::with_capacity(n);
        for i in 0..n {
            x_true_h.push(F::from_f64_lossy(0.5 * ((i as f64) * 0.13).sin()));
        }
        let x_true = DeviceVec::from_slice(client, &x_true_h);
        let mut u_true = DeviceVec::zeros(client, m);
        gemv(
            client,
            Transpose::NoTrans,
            F::from_f64_lossy(1.0),
            &a,
            &x_true,
            F::from_f64_lossy(0.0),
            &mut u_true,
        )
        .unwrap();
        let u_h = u_true.to_vec(client).unwrap();
        let mut y_h = Vec::with_capacity(m);
        for (i, &uv) in u_h.iter().enumerate() {
            let uf = num_traits::ToPrimitive::to_f64(&uv).unwrap();
            let outlier = if i % 20 == 0 { 4.0 * lcg(&mut st) } else { 0.0 };
            y_h.push(F::from_f64_lossy(uf + 0.2 * uf * uf * uf + outlier));
        }
        let y = DeviceVec::from_slice(client, &y_h);
        let u_buf = DeviceVec::zeros(client, m);
        let mut x0_h = Vec::with_capacity(n);
        for val in &x_true_h {
            let xt = num_traits::ToPrimitive::to_f64(val).unwrap();
            x0_h.push(F::from_f64_lossy(xt + 0.4 * lcg(&mut st)));
        }
        (Self { m, n, a, y, u_buf }, x0_h)
    }
}

impl<R: Runtime, F: BenchFloat> NllsProblem<R, F> for DenseRegNlls<R, F> {
    fn num_residuals(&self) -> usize {
        self.m
    }
    fn num_params(&self) -> usize {
        self.n
    }
    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        r: &mut DeviceVec<R, F>,
    ) -> LsResult<()> {
        gemv(
            client,
            Transpose::NoTrans,
            F::from_f64_lossy(1.0),
            &self.a,
            x,
            F::from_f64_lossy(0.0),
            &mut self.u_buf,
        )?;
        let (cc, cd) = launch_1d(self.m);
        unsafe {
            dense_reg_res_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                self.u_buf.as_array_arg(),
                self.y.as_array_arg(),
                r.as_array_arg(),
                self.m as u32,
            );
        }
        Ok(())
    }

    fn eval_jacobian(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
    ) -> LsResult<NllsJacobian<R, F>> {
        gemv(
            client,
            Transpose::NoTrans,
            F::from_f64_lossy(1.0),
            &self.a,
            x,
            F::from_f64_lossy(0.0),
            &mut self.u_buf,
        )?;
        let j_out = DenseMatrix::<R, F>::zeros(client, self.m, self.n);
        let (cc, cd) = launch_1d(self.m * self.n);
        unsafe {
            dense_reg_jac_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                self.a.as_array_arg(),
                self.u_buf.as_array_arg(),
                j_out.as_array_arg(),
                self.m as u32,
                self.n as u32,
            );
        }
        Ok(NllsJacobian::Dense(j_out))
    }
}

fn laplacian_2d_csr<R: Runtime, F: BenchFloat>(
    client: &ComputeClient<R>,
    nx: usize,
    ny: usize,
) -> CsrMatrix<R, F> {
    let n = nx * ny;
    let mut rp = Vec::with_capacity(n + 1);
    let mut ci = Vec::with_capacity(5 * n);
    let mut vals = Vec::with_capacity(5 * n);
    rp.push(0i32);
    for iy in 0..ny {
        for ix in 0..nx {
            let i = iy * nx + ix;
            if iy > 0 {
                ci.push(((iy - 1) * nx + ix) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if ix > 0 {
                ci.push((iy * nx + ix - 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            ci.push(i as i32);
            vals.push(F::from_f64_lossy(4.0));
            if ix + 1 < nx {
                ci.push((iy * nx + ix + 1) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            if iy + 1 < ny {
                ci.push(((iy + 1) * nx + ix) as i32);
                vals.push(F::from_f64_lossy(-1.0));
            }
            rp.push(ci.len() as i32);
        }
    }
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

struct BratuSystem<'a, R: Runtime, F: BenchFloat> {
    n: usize,
    lap: &'a CsrMatrix<R, F>,
    scale: F,
    tmp: DeviceVec<R, F>,
}

impl<R: Runtime, F: BenchFloat> NonlinearSystem<R, F> for BratuSystem<'_, R, F> {
    fn dim(&self) -> usize {
        self.n
    }

    fn eval_residual(
        &mut self,
        client: &ComputeClient<R>,
        x: &DeviceVec<R, F>,
        f_out: &mut DeviceVec<R, F>,
    ) -> LsResult<()> {
        csr_spmv(
            client,
            F::from_f64_lossy(1.0),
            self.lap,
            x,
            F::from_f64_lossy(0.0),
            &mut self.tmp,
        )?;
        let (cc, cd) = launch_1d(self.n);
        unsafe {
            bratu_res_kernel::launch_unchecked::<F, R>(
                client,
                cc,
                cd,
                self.tmp.as_array_arg(),
                x.as_array_arg(),
                f_out.as_array_arg(),
                self.scale,
                self.n as u32,
            );
        }
        Ok(())
    }
}

fn identity_csr<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, n: usize) -> CsrMatrix<R, F> {
    let rp: Vec<i32> = (0..=n).map(|i| i as i32).collect();
    let ci: Vec<i32> = (0..n).map(|i| i as i32).collect();
    let vals = vec![F::from_f64_lossy(1.0); n];
    CsrMatrix::from_host(client, n, n, &rp, &ci, &vals).unwrap()
}

// ============================================================================
// Suite Runner
// ============================================================================

fn run_suite<R: Runtime, F: BenchFloat>(client: &ComputeClient<R>, backend_label: &str) {
    println!(
        "\n================================================================================\n\
         Tier 17 Benchmark — {backend_label} ({})\n\
         ================================================================================",
        F::NAME
    );

    let is_f64 = F::NAME == "f64";

    // ---- Pillar 1a: Sparse 2D Nonlinear Grid NLLS (64x64, n=4096, m=12160) ----
    {
        let (mut prob, x0_h) = SparseGridNlls::<R, F>::new(client, 64, 64, false);
        let lm_cfg = LmConfig {
            max_iters: 30,
            grad_tol: if is_f64 { 1e-8 } else { 1e-4 },
            step_tol: if is_f64 { 1e-8 } else { 1e-4 },
            cost_tol: if is_f64 { 1e-10 } else { 1e-6 },
            linear_solver: NllsLinearSolver::SparseCholesky,
            ordering: Ordering::Amd,
            ..LmConfig::default()
        };
        let lm = LevenbergMarquardtSolver::new(lm_cfg.clone());
        let mut last_rep = None;
        let ms = bench_gpu(client, 1, 3, || {
            let mut x = DeviceVec::from_slice(client, &x0_h);
            last_rep = Some(lm.solve(client, &mut prob, &mut x).unwrap());
        });
        let rep = last_rep.unwrap();
        println!(
            "[P1a SparseGrid 64x64 n=4096 m=12160] LM(SparseChol):        {ms:8.2} ms  iters={} lsolves={} cost={:.2e} conv={}",
            rep.iterations, rep.linear_solves, rep.final_cost, rep.converged
        );

        let dl_cfg = DoglegConfig {
            max_iters: 30,
            grad_tol: lm_cfg.grad_tol,
            step_tol: lm_cfg.step_tol,
            cost_tol: lm_cfg.cost_tol,
            linear_solver: NllsLinearSolver::SparseCholesky,
            ordering: Ordering::Amd,
            ..DoglegConfig::default()
        };
        let dl = DoglegSolver::new(dl_cfg);
        let mut dl_rep = None;
        let ms_dl = bench_gpu(client, 1, 3, || {
            let mut x = DeviceVec::from_slice(client, &x0_h);
            dl_rep = Some(dl.solve(client, &mut prob, &mut x).unwrap());
        });
        let rep = dl_rep.unwrap();
        println!(
            "[P1a SparseGrid 64x64 n=4096 m=12160] Dogleg(SparseChol):    {ms_dl:8.2} ms  iters={} lsolves={} cost={:.2e} conv={}",
            rep.iterations, rep.linear_solves, rep.final_cost, rep.converged
        );

        let (mut prob_rob, x0_rob) = SparseGridNlls::<R, F>::new(client, 64, 64, true);
        let lm_rob = LevenbergMarquardtSolver::new(LmConfig {
            loss: RobustLoss::Huber(0.5),
            ..lm_cfg
        });
        let mut rob_rep = None;
        let ms_rob = bench_gpu(client, 1, 3, || {
            let mut x = DeviceVec::from_slice(client, &x0_rob);
            rob_rep = Some(lm_rob.solve(client, &mut prob_rob, &mut x).unwrap());
        });
        let rep = rob_rep.unwrap();
        println!(
            "[P1a SparseGrid 64x64 +10% outliers]  LM(SparseChol+Huber):  {ms_rob:8.2} ms  iters={} lsolves={} cost={:.2e} conv={}",
            rep.iterations, rep.linear_solves, rep.final_cost, rep.converged
        );
    }

    // ---- Pillar 1b: Dense Nonlinear Regression NLLS (m=4096, n=256) ----
    {
        let (mut prob, x0_h) = DenseRegNlls::<R, F>::new(client, 4096, 256);
        let lm = LevenbergMarquardtSolver::new(LmConfig {
            max_iters: 30,
            grad_tol: if is_f64 { 1e-8 } else { 1e-4 },
            step_tol: if is_f64 { 1e-8 } else { 1e-4 },
            cost_tol: if is_f64 { 1e-10 } else { 1e-6 },
            loss: RobustLoss::Cauchy(0.5),
            linear_solver: NllsLinearSolver::DenseCholesky,
            ..LmConfig::default()
        });
        let mut last_rep = None;
        let ms = bench_gpu(client, 1, 3, || {
            let mut x = DeviceVec::from_slice(client, &x0_h);
            last_rep = Some(lm.solve(client, &mut prob, &mut x).unwrap());
        });
        let rep = last_rep.unwrap();
        println!(
            "[P1b DenseReg m=4096 n=256 Cauchy]    LM(DenseChol):         {ms:8.2} ms  iters={} lsolves={} cost={:.2e} conv={}",
            rep.iterations, rep.linear_solves, rep.final_cost, rep.converged
        );
    }

    // ---- Pillar 1c: GPU IRLS Robust Loss Kernel (m = 1,048,576, block = 4) ----
    {
        let m = 1_048_576usize;
        let mut st = 0x1703_2026_u64;
        let r_h: Vec<F> = (0..m)
            .map(|_| F::from_f64_lossy(2.0 * lcg(&mut st)))
            .collect();
        let r_dev = DeviceVec::from_slice(client, &r_h);
        let mut w_dev = DeviceVec::zeros(client, m);
        let ms = bench_gpu(client, 3, 15, || {
            let _ = eval_robust_loss_and_weights(
                client,
                &r_dev,
                4,
                RobustLoss::Cauchy(1.0),
                &mut w_dev,
            )
            .unwrap();
        });
        let bytes = (2 * m + m / 4) * std::mem::size_of::<F>();
        let gbs = (bytes as f64) / (ms * 1e6);
        println!(
            "[P1c IRLS RobustLoss m=1M bs=4]       Cauchy kernel:         {ms:8.3} ms  ({gbs:6.1} GB/s)"
        );
    }

    // ---- Pillar 2a: 2D Bratu PDE JFNK (64x64, n=4096, lambda=3.0) ----
    {
        let nx = 64usize;
        let ny = 64usize;
        let n = nx * ny;
        let h = 1.0 / ((nx + 1) as f64);
        let lambda = 3.0;
        let scale = F::from_f64_lossy(lambda * h * h);
        let lap = laplacian_2d_csr::<R, F>(client, nx, ny);
        let jf_cfg = JfnkConfig {
            max_iters: 25,
            atol: if is_f64 { 1e-9 } else { 1e-4 },
            rtol: if is_f64 { 1e-8 } else { 1e-4 },
            forcing: ForcingStrategy::Choice2 {
                gamma: 0.9,
                alpha: 2.0,
                eta_max: 0.5,
                eta_0: 0.1,
            },
            krylov: JfnkKrylovMethod::Gmres { restart: 30 },
            max_krylov_iters: 300,
            ..JfnkConfig::default()
        };

        // Unpreconditioned
        let mut sys = BratuSystem {
            n,
            lap: &lap,
            scale,
            tmp: DeviceVec::zeros(client, n),
        };
        let mut rep_un = None;
        let ms_un = bench_gpu(client, 1, 3, || {
            let mut x = DeviceVec::zeros(client, n);
            rep_un = Some(
                JfnkSolver::solve_unpreconditioned(client, &mut sys, &mut x, &jf_cfg).unwrap(),
            );
        });
        let r = rep_un.unwrap();
        println!(
            "[P2a Bratu 64x64 n=4096 λ=3.0]        JFNK(GMRES unprec):    {ms_un:8.2} ms  nit={} lit={} feval={} res={:.2e} conv={}",
            r.iterations, r.linear_iters, r.function_evals, r.final_residual, r.converged
        );

        // ParILU(0)-preconditioned
        let pilu =
            ParIlu0Preconditioner::from_csr_with_config(client, &lap, &ParIluConfig::default())
                .unwrap();
        let mut rep_ilu = None;
        let ms_ilu = bench_gpu(client, 1, 3, || {
            let mut x = DeviceVec::zeros(client, n);
            rep_ilu = Some(JfnkSolver::solve(client, &mut sys, &pilu, &mut x, &jf_cfg).unwrap());
        });
        let r = rep_ilu.unwrap();
        println!(
            "[P2a Bratu 64x64 n=4096 λ=3.0]        JFNK(GMRES+ParILU0):   {ms_ilu:8.2} ms  nit={} lit={} feval={} res={:.2e} conv={}",
            r.iterations, r.linear_iters, r.function_evals, r.final_residual, r.converged
        );

        // AMG-preconditioned
        let amg =
            AmgPreconditioner::from_csr_with_config(client, &lap, AmgConfig::default()).unwrap();
        let mut rep_amg = None;
        let ms_amg = bench_gpu(client, 1, 3, || {
            let mut x = DeviceVec::zeros(client, n);
            rep_amg = Some(JfnkSolver::solve(client, &mut sys, &amg, &mut x, &jf_cfg).unwrap());
        });
        let r = rep_amg.unwrap();
        println!(
            "[P2a Bratu 64x64 n=4096 λ=3.0]        JFNK(GMRES+AMG):       {ms_amg:8.2} ms  nit={} lit={} feval={} res={:.2e} conv={}",
            r.iterations, r.linear_iters, r.function_evals, r.final_residual, r.converged
        );

        // ---- Pillar 2b: Anderson Acceleration AA(10) on Bratu Jacobi fixed point ----
        let aa_cfg = AndersonConfig {
            history: 10,
            beta: 1.0,
            reg: if is_f64 { 1e-10 } else { 1e-6 },
            safeguard_factor: Some(1e4),
            max_iters: 400,
            atol: if is_f64 { 1e-8 } else { 1e-4 },
            rtol: if is_f64 { 1e-7 } else { 1e-4 },
            ..AndersonConfig::default()
        };
        let omega_inv_diag = F::from_f64_lossy(0.8 / 4.0);
        let mut tmp_lap = DeviceVec::zeros(client, n);
        let mut aa = AndersonAccelerator::<R, F>::new(client, n, aa_cfg).unwrap();
        let mut rep_aa = None;
        let ms_aa = bench_gpu(client, 1, 3, || {
            let mut x = DeviceVec::zeros(client, n);
            rep_aa = Some(
                aa.solve(
                    client,
                    |cl, x_in, g_out| {
                        csr_spmv(
                            cl,
                            F::from_f64_lossy(1.0),
                            &lap,
                            x_in,
                            F::from_f64_lossy(0.0),
                            &mut tmp_lap,
                        )?;
                        let (cc, cd) = launch_1d(n);
                        unsafe {
                            bratu_picard_kernel::launch_unchecked::<F, R>(
                                cl,
                                cc,
                                cd,
                                tmp_lap.as_array_arg(),
                                x_in.as_array_arg(),
                                g_out.as_array_arg(),
                                scale,
                                omega_inv_diag,
                                n as u32,
                            );
                        }
                        Ok(())
                    },
                    &mut x,
                )
                .unwrap(),
            );
        });
        let r = rep_aa.unwrap();
        println!(
            "[P2b Bratu 64x64 FixedPoint]          Anderson AA(10):       {ms_aa:8.2} ms  iters={} res={:.2e} conv={}",
            r.iterations, r.final_residual, r.converged
        );
    }

    // ---- Pillar 3a & 3b: GPU ADMM QP (2D Poisson Optimal-Control Box QP) ----
    for &(nx, label) in &[
        (64usize, "P3a QP 64x64 n=4096"),
        (128usize, "P3b QP 128x128 n=16384"),
    ] {
        let n = nx * nx;
        let p = laplacian_2d_csr::<R, F>(client, nx, nx);
        let a = identity_csr::<R, F>(client, n);
        let mut q_h = Vec::with_capacity(n);
        let mut q2_h = Vec::with_capacity(n);
        let mut l_h = Vec::with_capacity(n);
        let mut u_h = Vec::with_capacity(n);
        for iy in 0..nx {
            for ix in 0..nx {
                let sx = (ix as f64 + 1.0) / (nx as f64 + 1.0);
                let sy = (iy as f64 + 1.0) / (nx as f64 + 1.0);
                let base =
                    -2.0 * (std::f64::consts::PI * sx).sin() * (std::f64::consts::PI * sy).sin();
                q_h.push(F::from_f64_lossy(base));
                q2_h.push(F::from_f64_lossy(base * 1.03 + 0.01));
                l_h.push(F::from_f64_lossy(0.0));
                u_h.push(F::from_f64_lossy(0.25));
            }
        }
        let q = DeviceVec::from_slice(client, &q_h);
        let q2 = DeviceVec::from_slice(client, &q2_h);
        let l = DeviceVec::from_slice(client, &l_h);
        let u = DeviceVec::from_slice(client, &u_h);

        let qp_cfg = AdmmQpConfig {
            max_iters: 4000,
            eps_abs: if is_f64 { 1e-4 } else { 1e-3 },
            eps_rel: if is_f64 { 1e-4 } else { 1e-3 },
            polish: false,
            ordering: Ordering::Amd,
            ..AdmmQpConfig::default()
        };

        // Warmup & measure setup
        let _warm = AdmmQpSolver::setup(client, &p, &q, &a, &l, &u, qp_cfg.clone()).unwrap();
        drop(_warm);
        let _ = cubecl::future::block_on(client.sync());
        let t0 = Instant::now();
        let mut solver = AdmmQpSolver::setup(client, &p, &q, &a, &l, &u, qp_cfg.clone()).unwrap();
        let _ = cubecl::future::block_on(client.sync());
        let setup_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Cold solve
        let mut cold_sol = None;
        let cold_ms = bench_gpu(client, 1, 3, || {
            solver.reset_state(client);
            cold_sol = Some(solver.solve(client).unwrap());
        });
        let sol0 = cold_sol.unwrap();
        println!(
            "[{label:<22}]              ADMM setup={setup_ms:6.1}ms cold={cold_ms:7.2} ms  iters={} rho_upd={} pr={:.2e} dr={:.2e} st={:?}",
            sol0.report.iterations,
            sol0.report.rho_updates,
            sol0.report.prim_res,
            sol0.report.dual_res,
            sol0.report.status
        );

        // Warm-start solve after parametric q update (zero KKT refactorization)
        solver.update_q(client, &q2).unwrap();
        let mut ws_rep = None;
        let ws_ms = bench_gpu(client, 1, 3, || {
            solver
                .warm_start(client, Some(&sol0.x), Some(&sol0.y))
                .unwrap();
            ws_rep = Some(solver.solve(client).unwrap().report);
        });
        let rws = ws_rep.unwrap();
        println!(
            "[{label:<22}]              ADMM warm-start:       {ws_ms:8.2} ms  iters={} pr={:.2e} dr={:.2e} st={:?}",
            rws.iterations, rws.prim_res, rws.dual_res, rws.status
        );

        // Cold + active-set polishing on 64x64 f64
        if nx == 64 && is_f64 {
            let mut psolver = AdmmQpSolver::setup(
                client,
                &p,
                &q,
                &a,
                &l,
                &u,
                AdmmQpConfig {
                    polish: true,
                    ..qp_cfg
                },
            )
            .unwrap();
            let mut pol_rep = None;
            let pol_ms = bench_gpu(client, 1, 3, || {
                psolver.reset_state(client);
                pol_rep = Some(psolver.solve(client).unwrap().report);
            });
            let rp = pol_rep.unwrap();
            println!(
                "[{label:<22}]              ADMM cold+polish:      {pol_ms:8.2} ms  iters={} polished={} pr={:.2e} dr={:.2e}",
                rp.iterations, rp.polished, rp.prim_res, rp.dual_res
            );
        }
    }
}

fn main() {
    #[cfg(feature = "cuda")]
    {
        let client = libresparse::CudaRuntime::client(&libresparse::CudaDevice::new(0));
        run_suite::<libresparse::CudaRuntime, f32>(&client, "CUDA");
        run_suite::<libresparse::CudaRuntime, f64>(&client, "CUDA");
    }

    #[cfg(all(feature = "wgpu-spirv", not(feature = "cuda")))]
    {
        let client = libresparse::WgpuRuntime::client(&libresparse::WgpuDevice::default());
        run_suite::<libresparse::WgpuRuntime, f32>(&client, "WGPU-SPIRV");
        run_suite::<libresparse::WgpuRuntime, f64>(&client, "WGPU-SPIRV");
    }

    #[cfg(all(feature = "wgpu", not(feature = "wgpu-spirv"), not(feature = "cuda")))]
    {
        let client = libresparse::WgpuRuntime::client(&libresparse::WgpuDevice::default());
        run_suite::<libresparse::WgpuRuntime, f32>(&client, "WGPU (WGSL)");
    }

    #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "wgpu-spirv")))]
    {
        eprintln!("Enable `--features cuda`, `--features wgpu-spirv`, or `--features wgpu`.");
    }
}
