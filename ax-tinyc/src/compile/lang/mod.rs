//! A language for kernels. The source gives the tensors, the jobs and their units. The compiler
//! finds addresses, register values and waits.

mod channels;
mod jobs;
mod parse;
mod resident;
mod run;
mod token;
mod value;

pub use resident::{Command, Commands, Flag};
pub use run::{Param, Source};
