//! Generates assembly modules for the AX8860P from kernel descriptions.

mod fused;
mod kernel;
mod matmul;
mod schedule;
mod stream;

pub use fused::{Fused, Stage};
pub use matmul::{CodeTable, FloatType, Format, MatMul};
