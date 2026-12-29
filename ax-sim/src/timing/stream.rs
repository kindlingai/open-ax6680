//! Instruction stream of one port or one compute core.

use super::cost::Costs;
use super::unit::{Regs, REG_START};
use ax_tinyc::isa::{Decoded, SyncOp};
use std::collections::VecDeque;

/// OCM contents that the simulator knows: the microcode chunks.
#[derive(Clone, Debug, Default)]
pub struct Ocm {
    chunks: Vec<(usize, Vec<u8>)>,
}

impl Ocm {
    pub fn load(&mut self, dst: usize, raw: &[u8]) {
        self.chunks.push((dst, raw.to_vec()));
    }

    /// Bytes at an address. The last chunk that covers the address wins.
    pub fn read(&self, addr: usize, len: usize) -> Option<&[u8]> {
        for (dst, raw) in self.chunks.iter().rev() {
            if let Some(at) = addr.checked_sub(*dst) {
                if let Some(bytes) = raw.get(at..at + len) {
                    return Some(bytes);
                }
            }
        }
        None
    }

    fn read_u32(&self, addr: usize) -> Option<u32> {
        let bytes = self.read(addr, 4)?;
        Some(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
    }
}

/// General registers. A register that depends on run-time data is unknown.
#[derive(Clone, Debug)]
pub struct Gprs([Option<u32>; 64]);

impl Default for Gprs {
    fn default() -> Self {
        let mut gprs = [None; 64];
        gprs[0] = Some(0);
        Self(gprs)
    }
}

impl Gprs {
    pub fn get(&self, index: u8) -> Option<u32> {
        self.0[index as usize]
    }

    pub fn add(&mut self, kind: u8, x: u8, y: u8, imm: u32) -> Result<(), String> {
        const SET_GPR_AND_IMM: u8 = 2;
        if kind != SET_GPR_AND_IMM {
            return Err(format!("ADD type {kind} is not supported"));
        }
        self.0[x as usize] = self.get(y).map(|v| v.wrapping_add(imm));
        Ok(())
    }
}

/// An instruction that changes or reads state outside the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Start(u32),
    Sync(SyncOp),
    Wait { disable: u8 },
}

/// The runtime gives all cores the same base for the shared registers, so the base does not
/// change which registers are the same.
pub fn check_sync(op: &SyncOp) -> Result<(), String> {
    if op.value_from_gpr {
        return Err("SYNC with a value from a register is not supported".into());
    }
    match (op.group == SyncOp::SHARED_GROUP, op.addr_base_gpr != 0) {
        (true, false) => Err("SYNC of a shared register without the base from the runtime".into()),
        (false, true) => Err("SYNC with a base register is not supported".into()),
        _ => Ok(()),
    }
}

/// Result of a run of local instructions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Local {
    /// The stream reached `action` after `cycles`.
    Reached { action: Action, cycles: f64 },
    /// The stream has no more instructions.
    Empty,
}

#[derive(Clone, Debug)]
pub struct Stream {
    queue: VecDeque<Decoded>,
    pub regs: Regs,
    gprs: Gprs,
}

impl Default for Stream {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            regs: Regs([None; 256]),
            gprs: Gprs::default(),
        }
    }
}

impl Stream {
    pub fn push(&mut self, insts: impl IntoIterator<Item = Decoded>) {
        self.queue.extend(insts);
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Run up to and including the next instruction that acts outside the stream.
    pub fn run_local(&mut self, ocm: &Ocm, costs: &Costs) -> Result<Local, String> {
        let mut cycles = 0.0;
        while let Some(inst) = self.queue.pop_front() {
            cycles += costs.inst;
            match inst {
                Decoded::Nop => cycles -= costs.inst,
                Decoded::Sleep { cycles_m1 } => cycles += f64::from(cycles_m1),
                Decoded::Ldi { eu: 0, addr, value } => {
                    self.regs.0[addr as usize] = Some(value);
                    if addr == REG_START {
                        return Ok(Local::Reached {
                            action: Action::Start(value),
                            cycles,
                        });
                    }
                }
                Decoded::Mv {
                    eu: 0,
                    gpr_start,
                    addr,
                    count_m1,
                    wr_en: u32::MAX,
                } => {
                    for i in 0..=count_m1 {
                        if addr + i == REG_START {
                            return Err("MV to the start register is not supported".into());
                        }
                        self.regs.0[(addr + i) as usize] = self.gprs.get(gpr_start + i);
                    }
                }
                Decoded::Add {
                    kind,
                    gpr_x,
                    gpr_y,
                    imm,
                } => {
                    self.gprs.add(kind, gpr_x, gpr_y, imm)?;
                }
                Decoded::Ldm {
                    gpr_start,
                    base_gpr,
                    count_m1,
                    offset_4b,
                    wr_start_en: false,
                    ..
                } => {
                    cycles += costs.unit;
                    for i in 0..=count_m1 {
                        let offset = 4 * (offset_4b as usize + i as usize);
                        self.gprs.0[(gpr_start + i) as usize] = match self.gprs.get(base_gpr) {
                            Some(base) => ocm.read_u32(base as usize + offset),
                            None => None,
                        };
                    }
                }
                Decoded::Sync(op) => {
                    check_sync(&op)?;
                    return Ok(Local::Reached {
                        action: Action::Sync(op),
                        cycles,
                    });
                }
                Decoded::Wait { disable } => {
                    return Ok(Local::Reached {
                        action: Action::Wait { disable },
                        cycles,
                    });
                }
                other => return Err(format!("stream instruction {other:?} is not supported")),
            }
        }
        Ok(Local::Empty)
    }
}
