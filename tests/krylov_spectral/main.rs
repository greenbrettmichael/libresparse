//! Integration test suite: Krylov solvers, preconditioners, AMG/smoothers, Schwarz, sparse spectral, Nystrom, ID/CUR, and trace estimation.

#![cfg(any(feature = "cuda", feature = "wgpu"))]

#[macro_use]
#[path = "../common/mod.rs"]
mod common;

mod amg_and_smoothers;
mod id_cur;
mod krylov_and_refinement;
mod nystrom;
mod preconditioners;
mod schwarz;
mod sparse_spectral;
mod trace;
