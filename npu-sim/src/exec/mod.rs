//! Runs the instruction streams of a kernel and calculates its output.
//!
//! The units accept only register values with a known function. All other values are errors, so
//! a kernel never gives output that is only a guess. There is no model of time here.
//!
//! The order in which a CONV unit adds products in fp32 is not known. The simulator adds them in
//! f64, so a bf16 result can be the value next to the result of the device. S8 results are equal.

mod approx;
mod chip;
mod conv;
mod dau;
mod dram;
mod number;
mod order;
mod teng;
mod transfer;

pub use chip::{Chip, Kernel, Launch, SyncRegisters, SHARED_BASE};
pub use dram::Dram;
pub use npu_client::{Memory, ADDRESS_UNIT};
