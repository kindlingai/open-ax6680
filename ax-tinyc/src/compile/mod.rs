//! Generates assembly modules for the AX8860P from kernel descriptions.

mod kernel;
mod matmul;
mod schedule;
mod stream;

pub use matmul::{CodeTable, MatMul};
