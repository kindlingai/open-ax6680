//! Compiles a kernel description to an `.axmodel` for the AX8860P.

mod container;
mod kernel;
mod matmul;
mod schedule;
mod stream;

pub use matmul::MatMulW4A8;

impl MatMulW4A8 {
    pub fn compile(&self) -> Result<Vec<u8>, String> {
        let mut cores = Vec::new();
        for core in 0..self.cores {
            cores.push(schedule::schedule(&self.lower(core)?)?);
        }
        Ok(container::axmodel(&self.signature(), &cores))
    }
}
