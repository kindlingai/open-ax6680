//! A kernel that stays on the device and answers the host through DRAM.

use super::fused::{pointers, shared_regions};
use super::kernel::{Job, Kernel, Repeat, View, BEAT_BYTES, OCM_END, OCM_START};
use super::matmul::{place, SDMA_UNITS};
use super::schedule::schedule;
use super::vector::{read, write};
use crate::asm::{Argument, ElementType, Module};

/// Copies 32 bytes from `bell` to `answer` again and again. The kernel stops when the first
/// 32-bit value in `bell` is 0, or after `times` copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Echo {
    pub times: u32,
}

impl Echo {
    pub fn module(&self) -> Result<Module, String> {
        if self.times == 0 {
            return Err("times must be 1 or more".into());
        }
        let argument = |name: &str| Argument {
            name: name.into(),
            element: ElementType::U8,
            shape: vec![1, BEAT_BYTES],
        };
        let mut module = Module {
            name: "echo".into(),
            ocm: OCM_START..OCM_END,
            inputs: vec![argument("bell")],
            outputs: vec![argument("answer")],
            shared: shared_regions(0),
            constants: Vec::new(),
            fixed: Vec::new(),
            pointers: None,
            link: None,
            cores: Vec::new(),
        };
        let mut kernel = Kernel::default();
        kernel.next_segment();
        let [load_unit, store_unit] = SDMA_UNITS;
        let bell = place(&mut kernel, load_unit, pointers(&module, "bell")?)?;
        let answer = place(&mut kernel, load_unit, pointers(&module, "answer")?)?;
        let data = kernel.tensor(BEAT_BYTES)?;
        let line = View::line(data.address, BEAT_BYTES);
        let load = Job::Load {
            from: bell.address(),
            offset: Some(bell.offset.id),
            after: None,
            source: View::line(0, BEAT_BYTES),
            to: write(data, line.clone()),
        };
        kernel.push(load_unit, load);
        let store = Job::Store {
            from: read(data, line),
            to: answer.address(),
            offset: Some(answer.offset.id),
            target: View::line(0, BEAT_BYTES),
        };
        kernel.push(store_unit, store);
        kernel.set_repeat(Repeat {
            times: self.times,
            run: data.address,
        });
        let core = schedule(&module, &kernel)?;
        module.cores.push(core);
        Ok(module)
    }
}
