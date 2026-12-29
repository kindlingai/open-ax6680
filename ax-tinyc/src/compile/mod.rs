//! Generates assembly modules for the AX8860P from kernel descriptions.

mod echo;
mod experts;
mod function;
mod fused;
mod kernel;
mod lang;
mod matmul;
mod schedule;
mod stream;
mod vector;

pub use echo::Echo;
pub use experts::Experts;
pub use fused::{Activation, Fused, Stage};
pub use lang::{Param, Source};
pub use matmul::{CodeTable, FloatType, Format, MatMul};
