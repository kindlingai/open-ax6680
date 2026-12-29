//! A language for kernels. The source gives the tensors, the jobs and their units. The compiler
//! finds addresses, register values and waits.

mod jobs;
mod parse;
mod run;
mod token;
mod value;

pub use run::{Param, Source};
