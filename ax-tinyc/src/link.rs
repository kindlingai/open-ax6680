//! Instructions of NeuLink, the engine that moves data between chips.
//!
//! NeuLink has its own programs, one for each channel. They use the opcodes of the dispatcher,
//! but there are 128 general registers and the fields are in different places. The layouts come
//! from the kernels that Axera publishes under the MIT licence.

use crate::isa::Opcode;

pub const GPRS: u8 = 128;
/// Programs that can run at the same time.
pub const CHANNELS: usize = 2;

/// An instruction of a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkInst {
    Nop,
    /// Write a constant to a general register.
    Set {
        gpr: u8,
        value: u32,
    },
    /// Write a constant to a register of the engine.
    Ldi {
        addr: u8,
        value: u32,
    },
    /// Copy general registers to registers of the engine.
    Mv {
        addr: u8,
        gpr: u8,
        count_m1: u8,
    },
    /// Read words of 4 bytes. The address is in a pair of general registers, and `offset` is in
    /// words. The read completes after the writes before it to the same memory.
    Load {
        gpr: u8,
        count_m1: u8,
        base: u8,
        offset: u32,
    },
    Sync(LinkSync),
    /// Wait for the parts of the engine that `START` names.
    Wait {
        parts: u8,
    },
    /// Add a constant to a general register.
    AddImm {
        gpr: u8,
        value: u32,
    },
    /// Go forward if a general register is 0. The distance is in pairs of instructions, from the
    /// pair of this instruction.
    BranchZ {
        gpr: u8,
        distance: u32,
    },
    /// Go forward or back, with a distance as for `BranchZ`.
    Jump {
        forward: bool,
        distance: u32,
    },
    /// A word with no known function.
    Word(u64),
    Interrupt,
    Exit,
}

/// A write to a sync register, or a wait until one has a value or more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkSync {
    pub wait: bool,
    /// The base is the address of a register of another chip, and not the index of a register
    /// of this chip.
    pub remote: bool,
    pub reg: u16,
    /// First of the pair of general registers that hold the base.
    pub base: u8,
    pub value: u16,
}

/// A field of an instruction word: its first bit and its width.
type Field = (u32, u32);

const OPCODE: Field = (0, 8);
const WAIT: Field = (8, 1);
const FORWARD: Field = (8, 1);
const ADD_KIND: Field = (8, 2);
const COUNT: Field = (8, 8);
const LOAD_COUNT: Field = (8, 7);
const ENGINE_ADDR: Field = (16, 8);
const BASE: Field = (15, 7);
const GPR: Field = (23, 7);
const MV_GPR: Field = (25, 7);
const HIGH: Field = (32, 32);
const REG: Field = (32, 9);
const REMOTE: Field = (41, 1);
const VALUE: Field = (48, 16);
const ALL_REGISTERS: u32 = u32::MAX;

fn put((shift, width): Field, value: u32) -> Result<u64, String> {
    if u64::from(value) >> width != 0 {
        return Err(format!("{value:#x} does not fit in {width} bits"));
    }
    Ok(u64::from(value) << shift)
}

fn get(word: u64, (shift, width): Field) -> u32 {
    (word >> shift & ((1 << width) - 1)) as u32
}

impl LinkInst {
    pub fn encode(self) -> Result<u64, String> {
        let word = |op: Opcode, fields: &[(Field, u32)]| {
            let mut word = put(OPCODE, op as u32)?;
            for &(field, value) in fields {
                word |= put(field, value)?;
            }
            Ok(word)
        };
        match self {
            Self::Nop => word(Opcode::Nop, &[]),
            Self::Set { gpr, value } => word(Opcode::Add, &[(GPR, gpr.into()), (HIGH, value)]),
            Self::Ldi { addr, value } => {
                word(Opcode::Ldi, &[(ENGINE_ADDR, addr.into()), (HIGH, value)])
            }
            Self::Mv {
                addr,
                gpr,
                count_m1,
            } => word(
                Opcode::Mv,
                &[
                    (COUNT, count_m1.into()),
                    (ENGINE_ADDR, addr.into()),
                    (MV_GPR, gpr.into()),
                    (HIGH, ALL_REGISTERS),
                ],
            ),
            Self::Load {
                gpr,
                count_m1,
                base,
                offset,
            } => word(
                Opcode::Ldm,
                &[
                    (LOAD_COUNT, count_m1.into()),
                    (GPR, gpr.into()),
                    (BASE, base.into()),
                    (HIGH, offset),
                ],
            ),
            Self::Sync(sync) => word(
                Opcode::Sync,
                &[
                    (WAIT, sync.wait.into()),
                    (GPR, sync.base.into()),
                    (REG, sync.reg.into()),
                    (REMOTE, sync.remote.into()),
                    (VALUE, sync.value.into()),
                ],
            ),
            Self::Wait { parts } => word(Opcode::Wait, &[(COUNT, parts.into())]),
            Self::AddImm { gpr, value } => word(
                Opcode::Add,
                &[(ADD_KIND, 1), (GPR, gpr.into()), (HIGH, value)],
            ),
            Self::BranchZ { gpr, distance } => {
                word(Opcode::BranchZ, &[(BASE, gpr.into()), (HIGH, distance)])
            }
            Self::Jump { forward, distance } => {
                word(Opcode::Jump, &[(FORWARD, forward.into()), (HIGH, distance)])
            }
            Self::Word(word) => Ok(word),
            Self::Interrupt => word(Opcode::Interrupt, &[]),
            Self::Exit => word(Opcode::Exit, &[]),
        }
    }

    pub fn decode(word: u64) -> Result<Self, String> {
        let byte = |field: Field| get(word, field) as u8;
        let value = get(word, HIGH);
        let is = |op: Opcode| get(word, OPCODE) == op as u32;
        let inst = if is(Opcode::Nop) {
            Self::Nop
        } else if is(Opcode::Add) && get(word, ADD_KIND) == 1 {
            Self::AddImm {
                gpr: byte(GPR),
                value,
            }
        } else if is(Opcode::BranchZ) {
            Self::BranchZ {
                gpr: byte(BASE),
                distance: value,
            }
        } else if is(Opcode::Jump) {
            Self::Jump {
                forward: get(word, FORWARD) == 1,
                distance: value,
            }
        } else if is(Opcode::Add) {
            Self::Set {
                gpr: byte(GPR),
                value,
            }
        } else if is(Opcode::Ldi) {
            Self::Ldi {
                addr: byte(ENGINE_ADDR),
                value,
            }
        } else if is(Opcode::Mv) {
            Self::Mv {
                addr: byte(ENGINE_ADDR),
                gpr: byte(MV_GPR),
                count_m1: byte(COUNT),
            }
        } else if is(Opcode::Ldm) {
            Self::Load {
                gpr: byte(GPR),
                count_m1: byte(LOAD_COUNT),
                base: byte(BASE),
                offset: value,
            }
        } else if is(Opcode::Sync) {
            Self::Sync(LinkSync {
                wait: get(word, WAIT) == 1,
                remote: get(word, REMOTE) == 1,
                reg: get(word, REG) as u16,
                base: byte(GPR),
                value: get(word, VALUE) as u16,
            })
        } else if is(Opcode::Wait) {
            Self::Wait { parts: byte(COUNT) }
        } else if is(Opcode::Interrupt) {
            Self::Interrupt
        } else if is(Opcode::Exit) {
            Self::Exit
        } else {
            return Err(format!("unknown NeuLink instruction {word:#018x}"));
        };
        if inst.encode()? != word {
            return Err(format!(
                "NeuLink word {word:#018x} has unknown bits: {inst:?}"
            ));
        }
        Ok(inst)
    }
}
