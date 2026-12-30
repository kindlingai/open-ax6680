//! Values of the DAU units, which change the order of data.

use super::transfer::BEAT;
use crate::timing::unit::Regs;
use ax_tinyc::regs::dau_core;

const REG_ZEROS_LEN: u8 = 0x5;
const REG_DATA_LEN: u8 = 0x6;
const REG_SWAPS: u8 = 0x9;
const SWAPS: usize = 8;

/// A transpose that the compiler uses for group scales.
struct Transpose {
    swaps: [u32; SWAPS],
    element: usize,
    /// Groups in a row of the input, and rows that the unit transposes together.
    groups: usize,
    outputs: usize,
}

const TRANSPOSES: [Transpose; 2] = [
    Transpose {
        swaps: [0x1b1, 0x1a0, 0, 0, 0, 0, 0, 0],
        element: 4,
        groups: 4,
        outputs: 8,
    },
    Transpose {
        swaps: [0x1c7, 0x1b3, 0x1a1, 0x190, 0, 0, 0, 0],
        element: 1,
        groups: 32,
        outputs: 16,
    },
];

pub fn run(regs: &Regs, input: &[u8]) -> Result<Vec<u8>, String> {
    const PACK: u32 = 0;
    const TRANSPOSE: u32 = 1;
    const ADD_ZEROS: u32 = 2;
    match regs.get(dau_core::MODE)? {
        PACK => {
            let bytes = regs.count(dau_core::OUT_BEATS_M1)? as usize * BEAT;
            let beats = input.len() / BEAT;
            if bytes > input.len() || !bytes.is_multiple_of(beats) {
                return Err(format!("DAU packs {beats} beats into {bytes} bytes"));
            }
            let used = bytes / beats;
            let lines = input.chunks_exact(BEAT).map(|line| &line[..used]);
            Ok(lines.collect::<Vec<_>>().concat())
        }
        TRANSPOSE => {
            let mut swaps = [0; SWAPS];
            for (index, swap) in (0..).zip(&mut swaps) {
                *swap = regs.get(REG_SWAPS + index)?;
            }
            let known = TRANSPOSES.iter().find(|t| t.swaps == swaps);
            let known = known.ok_or_else(|| format!("the DAU swaps {swaps:x?} are not known"))?;
            known.run(input)
        }
        ADD_ZEROS => {
            let zeros = regs.get(REG_ZEROS_LEN)? as usize / 2;
            let data = regs.get(REG_DATA_LEN)? as usize / 2;
            let data = input.get(..data).ok_or("DAU has too little data")?;
            let mut out = vec![0; zeros];
            out.extend_from_slice(data);
            out.resize(out.len().next_multiple_of(BEAT), 0);
            Ok(out)
        }
        mode => Err(format!("the DAU mode {mode} is not known")),
    }
}

impl Transpose {
    /// Each output beat has the scales of the same groups for all rows of a block.
    fn run(&self, input: &[u8]) -> Result<Vec<u8>, String> {
        let block = self.outputs * self.groups * self.element;
        if !input.len().is_multiple_of(block) {
            return Err(format!("DAU transposes {} bytes", input.len()));
        }
        let mut out = Vec::with_capacity(input.len());
        for block in input.chunks_exact(block) {
            for group in 0..self.groups {
                for output in 0..self.outputs {
                    let at = (output * self.groups + group) * self.element;
                    out.extend_from_slice(&block[at..at + self.element]);
                }
            }
        }
        Ok(out)
    }
}
