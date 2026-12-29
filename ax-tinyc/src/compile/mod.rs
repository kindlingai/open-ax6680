//! Generates assembly modules for the AX8860P from kernel descriptions.

mod channel;
mod echo;
mod experts;
mod function;
mod fused;
mod kernel;
mod lang;
mod matmul;
mod ring;
mod schedule;
mod stream;
mod vector;

pub use channel::{ChannelBuilder, Lines};
pub use echo::Echo;
pub use experts::Experts;
pub use fused::{Activation, Fused, Stage};
pub use lang::{Command, Commands, Flag, Param, Source};
pub use matmul::{CodeTable, FloatType, Format, MatMul};
pub use ring::{Collective, Ring, BUFFER};
