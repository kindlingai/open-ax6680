//! Generates assembly modules for the AX8860P from kernel descriptions.

mod function;
mod fused;
mod kernel;
mod matmul;
mod schedule;
mod stream;
mod vector;

pub use fused::{Activation, Fused, Stage};
pub use matmul::{CodeTable, FloatType, Format, MatMul};
