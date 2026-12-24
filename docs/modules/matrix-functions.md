# Matrix Functions & Control Theory

`libresparse` includes GPU-resident dense & sparse matrix functions alongside continuous/discrete linear matrix equations and algebraic Riccati solvers for optimal control and model order reduction.

## Dense & Sparse Matrix Functions

| Function | Routines | Algorithm & Highlights |
|---|---|---|
| **Matrix Exponential** | `expm`, `zexpm` | Higham scaling-and-squaring Padé approximant (**1.03×** vs native CUDA at `n=512 f64`) |
| **Fréchet Derivative** | `expm_frechet` | Al-Mohy & Higham (2009) coupled Padé (**1.40×** at `n=128`, **1.09×** at `n=512`) |
| **Sparse Exponential Action** | `expmv`, `expmv_symmetric`, `zexpmv` | Arnoldi / Lanczos / Schrödinger $e^{-itH}\psi$ Krylov propagator on `CsrMatrix` & `CsrMatrix64` |
| **Matrix Square Root** | `sqrtm`, `zsqrtm` | Scaled Denman–Beavers iteration with quadratic convergence |
| **Polar Decomposition** | `polar` | QR/Cholesky-accelerated QDWH (**2.71×** in `f64`, **3.97×** in `f32` vs `cuSOLVER gesvd`) |
| **Matrix Logarithm** | `logm`, `zlogm` | Inverse scaling-and-squaring + Gauss–Legendre Padé quadrature |
| **Fractional Matrix Power** | `powm`, `zpowm` | Principal $A^p$ for arbitrary real exponents $p \in \mathbb{R}$ |

## Linear Matrix Equations & Riccati Solvers

- **Dense Sylvester & Lyapunov**:
  - `sylvester` ($A X + X B = C$, Bartels–Stewart via real Schur `gees`)
  - `dsylvester` ($A X B + X = C$, discrete Sylvester)
  - `lyap` ($A X + X A^T + Q = 0$), `lyap_chol` (Hammarling Cholesky factor $X = U^T U$), `dlyap` ($A X A^T - X + Q = 0$, Barraud)
- **Algebraic Riccati Equations (LQR / Kalman Filter)**:
  - `care`: Continuous-time $A^T X + X A - X B R^{-1} B^T X + Q = 0$ via GPU Matrix Sign Function (`CareMethod::SignFunction`) or Laub Hamiltonian Schur (`CareMethod::HamiltonianSchur`).
  - `dare`: Discrete-time Algebraic Riccati Equation via GPU Structure-Preserving Doubling Algorithm (SDA), achieving machine-precision residuals ($2 \times 10^{-16}$) at parity (`1.00×`) with native CUDA.
- **Large-Scale Sparse Low-Rank Equations**:
  - `lyap_low_rank_eksm` (Extended Krylov Subspace Method)
  - `lyap_low_rank_adi` (Cholesky-Factored Low-Rank ADI with adaptive Wachspress/Ritz shifts)
  - `sylvester_low_rank_eksm`

```rust
use libresparse::prelude::*;

fn solve_lqr<R: Backend>(
    ctx: &GpuContext<R>,
    a: &DenseMatrix<R, f64>,
    b: &DenseMatrix<R, f64>,
    q: &DenseMatrix<R, f64>,
    r: &DenseMatrix<R, f64>,
) -> libresparse::Result<RiccatiResult<R, f64>> {
    care(ctx, a, b, q, r, &RiccatiConfig::default())
}
```
