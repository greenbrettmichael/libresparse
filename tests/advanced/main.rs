//! Integration test suite: complex solvers, matrix functions, control equations, nonlinear/NLLS/ADMM-QP optimization, tensors, and multi-GPU distributed solvers.

#![cfg(any(feature = "cuda", feature = "wgpu"))]

#[macro_use]
#[path = "../common/mod.rs"]
mod common;

mod admm_qp;
mod complex;
mod control_equations;
mod distributed;
mod matfun;
mod nlls;
mod nonlinear;
mod tensor;
