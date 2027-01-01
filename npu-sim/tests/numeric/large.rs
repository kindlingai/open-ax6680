//! Tensors larger than 4 GB.

use npu_client::protocol::Range;
use npu_sim::exec::{Chip, Dram, Kernel};
use npu_tinyc::{asm::write_axmodel, compile::Source};
use std::collections::BTreeMap;

/// The tensors start here. Each word depends on its address. The words before are 0.
const X: u64 = 1 << 33;
const Y: u64 = 1 << 35;

/// Keeps what a kernel stores.
#[derive(Default)]
struct Sparse(BTreeMap<u64, u32>);

impl Sparse {
    fn word(address: u64) -> u32 {
        match address {
            X.. => (address / 4) as u32 ^ (address >> 32) as u32,
            _ => 0,
        }
    }
}

impl Dram for Sparse {
    fn check(&mut self, _: u64, _: u64) -> Result<(), String> {
        Ok(())
    }

    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        let words = ranges
            .iter()
            .flat_map(|r| (r.address..r.address + r.bytes).step_by(4));
        Ok(words.flat_map(|a| Self::word(a).to_le_bytes()).collect())
    }

    fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String> {
        let words = ranges
            .iter()
            .flat_map(|r| (r.address..r.address + r.bytes).step_by(4));
        let values = data
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        self.0.extend(words.zip(values));
        Ok(())
    }
}

/// As on the chip, the address of a line is a sum with 64 bits.
#[test]
fn lines_can_be_more_than_4_gb_apart() {
    let text = "kernel k\ninput x s32[5, 4, 1 << 26]\noutput y s32[5, 4, 1 << 26]\n\
                segment {\n    a = load x[:, :, 64..+8]\n    y[:, :, 128..+8] = store a\n}\n";
    let module = Source::parse(text).unwrap().module(&[]).unwrap();
    let kernel = Kernel::from_axmodel(&write_axmodel(&module).unwrap()).unwrap();
    let regions = kernel.inputs().iter().chain(kernel.outputs());
    let address = |name: &str| match name {
        "x" => X,
        "y" => Y,
        _ => 1 << 12,
    };
    let arguments: Vec<u64> = regions.map(|region| address(&region.name)).collect();
    let mut memory = Sparse::default();
    Chip::default()
        .run(&kernel, &arguments, &mut memory)
        .unwrap();
    assert_eq!(memory.0.len(), 5 * 4 * 8);
    for line in 0..20 {
        let (from, to) = (X + (line << 28) + 256, Y + (line << 28) + 512);
        for at in (0..32).step_by(4) {
            assert_eq!(memory.0[&(to + at)], Sparse::word(from + at), "line {line}");
        }
    }
}
