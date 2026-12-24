# Optimization & Nonlinear Solvers

`libresparse` provides GPU-native solvers for nonlinear least-squares (bundle adjustment / SLAM / parameter estimation), large nonlinear PDE systems, and convex quadratic programming.

## Nonlinear Least-Squares (`LevenbergMarquardtSolver`, `DoglegSolver`)

- Implements trust-region **Levenberg–Marquardt** (`LmConfig`) and **Powell's Dogleg** (`DoglegConfig`) over the `NllsProblem` trait (`NllsJacobian::Dense` or `NllsJacobian::Sparse`).
- **Zero-reanalysis sparse normal equations**: Reuses symbolic Cholesky ordering across LM damping updates (`SparseCholesky`, `DenseCholesky`, or iterative `PCG`).
- **GPU Robust Losses (IRLS)**: `RobustLoss::Trivial`, `Huber`, `SoftL1`, `Cauchy`, `Arctan`, `Tukey` via fused GPU reduction `eval_robust_loss_and_weights` (**321 GB/s** `f32` / **180 GB/s** `f64`).

## Nonlinear Systems (`JfnkSolver`, `AndersonAccelerator`)

- **Jacobian-Free Newton–Krylov (`JfnkSolver`)**:
  - Matrix-free finite-difference Jacobian-vector products (`FiniteDiffScheme::Forward` / `Central`) with Eisenstat–Walker inexact forcing (`ForcingStrategy`) and Armijo backtracking line search.
  - Pluggable Krylov (`GMRES`, `FGMRES`, `BiCGSTAB`) and any `libresparse` preconditioner (`ParIlu0`, `AmgPreconditioner`).
  - On the 2D Bratu nonlinear PDE ($64^2$, $\lambda=3.0$), `JfnkSolver` beats unpreconditioned native CUDA by **3.83×** unpreconditioned and **56.4×** with `AmgPreconditioner` (**30.2×** on Vulkan SPIR-V, **11.6×** on WebGPU WGSL `f32`).
- **Anderson Acceleration (`AndersonAccelerator`)**:
  - Depth-$m$ fixed-point acceleration using GPU incremental thin QR with Givens column deletion (`qr_insert_col` / `qr_delete_col`).

## Convex Quadratic Programming (`AdmmQpSolver`)

- OSQP-style primal-dual **ADMM** solver for sparse convex QPs:
  $$\min_x \tfrac{1}{2} x^T P x + q^T x \quad \text{s.t.} \quad l \le A x \le u$$
- Features GPU Ruiz equilibration, adaptive $\rho$ with zero-reanalysis `SparseLdlt::factorize_shifted_diag`, sub-millisecond `update_q` / `update_bounds` warm-starting, and optional active-set polishing to machine precision (`pr = 0.0`, `dr = 1.78e-15`).
- Beats native `cuDSS 0.7.0` ADMM by **2.40×** (`CUDA`) and **2.36×** (`Vulkan SPIR-V`) on warm-start solves (`64²` optimal-control box QP, `f64`).
