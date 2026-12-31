//! Values of the DAU units, which change the order of data.

use super::transfer::BEAT;
use crate::timing::unit::Regs;
use npu_tinyc::regs::dau_core;

const REG_ZEROS_LEN: u8 = 0x5;
const REG_DATA_LEN: u8 = 0x6;
const REG_SWAPS: u8 = 0x9;
const SWAPS: usize = 8;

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
            let mut data = input.to_vec();
            for swap in swaps.into_iter().filter(|&swap| swap != 0) {
                data = separate(swap, &data)?;
            }
            Ok(data)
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

/// One step of a transpose. In each block, the elements with an even position go before the elements
/// with an odd position.
fn separate(swap: u32, input: &[u8]) -> Result<Vec<u8>, String> {
    const ENABLED: u32 = 0x180;
    let element = 1 << (swap >> 4 & 7);
    let block = 2 * BEAT * ((swap & 0xf) as usize + 1);
    if swap & !0x7f != ENABLED || element > BEAT / 2 {
        return Err(format!("the DAU swap {swap:#x} is not known"));
    }
    if !input.len().is_multiple_of(block) {
        return Err(format!("DAU transposes {} bytes", input.len()));
    }
    let mut out = Vec::with_capacity(input.len());
    for block in input.chunks_exact(block) {
        for first in [0, element] {
            for pair in block[first..].chunks(2 * element) {
                out.extend_from_slice(&pair[..element]);
            }
        }
    }
    Ok(out)
}
