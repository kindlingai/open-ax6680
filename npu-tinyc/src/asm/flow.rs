//! The paths through the dispatcher programs of a core. They show which code is in OCM when a
//! program starts a stream.

use std::collections::{BTreeMap, BTreeSet};

use crate::axmodel::{load_chunks, Chunk};
use crate::isa::{Decoded, Inst};

/// A dispatcher program, and the instructions that can come after each instruction.
pub struct Flow {
    pub decoded: Vec<Decoded>,
    pub chunks: Vec<Chunk>,
    next: Vec<Vec<usize>>,
}

impl Flow {
    pub fn new(words: &[u8], insts: &[Inst]) -> Result<Self, String> {
        let decoded: Result<Vec<Decoded>, String> = insts.iter().map(|i| i.decode()).collect();
        let decoded = decoded?;
        Ok(Self {
            chunks: load_chunks(words, &decoded)?,
            next: successors(&decoded)?,
            decoded,
        })
    }

    /// Change the copies in OCM if the instruction starts a copy.
    fn copy_code(&self, at: usize, resident: &mut BTreeSet<usize>) {
        let Some(index) = self.chunks.iter().position(|c| c.start_inst == at) else {
            return;
        };
        let new = &self.chunks[index];
        resident.retain(|&old| {
            let old = &self.chunks[old];
            old.dst + old.raw.len() <= new.dst || new.dst + new.raw.len() <= old.dst
        });
        resident.insert(index);
    }
}

/// Target of an instruction that jumps by a constant distance.
pub fn jump_target(at: usize, inst: &Decoded) -> Result<Option<usize>, String> {
    let (forward, imm) = match *inst {
        Decoded::BranchZ { imm, .. } => (true, imm),
        Decoded::Jump {
            proc_addr_type: false,
            inc_dec,
            imm,
            ..
        } => (inc_dec, imm),
        _ => return Ok(None),
    };
    let target = if forward {
        at.checked_add(imm as usize)
    } else {
        at.checked_sub(imm as usize)
    };
    target
        .map(Some)
        .ok_or_else(|| format!("instruction {at} jumps out of the program"))
}

/// The instructions that can come after each instruction. Only padding can follow the exit.
fn successors(decoded: &[Decoded]) -> Result<Vec<Vec<usize>>, String> {
    let end = decoded.iter().rposition(|d| matches!(d, Decoded::Exit));
    let end = end.ok_or("the program has no exit")?;
    if decoded[end..]
        .iter()
        .skip(1)
        .any(|d| !matches!(d, Decoded::Nop))
    {
        return Err("the program continues after its exit".into());
    }
    let mut all = Vec::new();
    for (at, inst) in decoded[..=end].iter().enumerate() {
        let mut next = Vec::new();
        next.extend(jump_target(at, inst)?);
        match inst {
            Decoded::Exit
            | Decoded::Jump {
                proc_addr_type: false,
                ..
            } => {}
            // A register selects one of the jumps that follow.
            Decoded::Jump { .. } => {
                let table = decoded[at + 1..].iter();
                let entries = table.take_while(|d| matches!(d, Decoded::Jump { .. }));
                next.extend((1..=entries.count()).map(|i| at + i));
            }
            _ => next.push(at + 1),
        }
        if next.iter().any(|&n| n > end) {
            return Err(format!("instruction {at} jumps out of the program"));
        }
        all.push(next);
    }
    all.resize(decoded.len(), Vec::new());
    Ok(all)
}

/// What a program knows about the value of a general register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Known {
    Value(u32),
    NotZero,
}

type Registers = BTreeMap<u8, Known>;

/// The values to follow: 0 and the constants of the programs. The number of states is finite,
/// because other values that are not 0 become `NotZero`.
fn constants(flows: &[Flow]) -> BTreeSet<u32> {
    let mut constants = BTreeSet::from([0]);
    for inst in flows.iter().flat_map(|f| &f.decoded) {
        if let Decoded::Add { imm, .. } = inst {
            constants.insert(*imm);
        }
    }
    constants
}

/// The registers when the program goes from `at` to `to`. `None` if it cannot go there.
fn follow(
    registers: &Registers,
    constants: &BTreeSet<u32>,
    at: usize,
    inst: &Decoded,
    to: usize,
) -> Option<Registers> {
    let mut after = registers.clone();
    match *inst {
        Decoded::BranchZ { gpr, .. } => {
            let zero = to != at + 1;
            let known = registers.get(&gpr);
            if known.is_some_and(|k| (*k == Known::Value(0)) != zero) {
                return None;
            }
            let new = if zero {
                Known::Value(0)
            } else {
                Known::NotZero
            };
            after.entry(gpr).or_insert(new);
        }
        Decoded::Add {
            kind, gpr_x, imm, ..
        } => {
            let value = match (kind, after.remove(&gpr_x)) {
                (0, _) => Some(imm),
                (1, Some(Known::Value(old))) => Some(old.wrapping_add(imm)),
                _ => None,
            };
            if let Some(value) = value {
                let known = if constants.contains(&value) {
                    Known::Value(value)
                } else {
                    Known::NotZero
                };
                after.insert(gpr_x, known);
            }
        }
        Decoded::Ldm {
            gpr_start,
            count_m1,
            ..
        } => after.retain(|gpr, _| !(gpr_start..=gpr_start + count_m1).contains(gpr)),
        _ => {}
    }
    Some(after)
}

/// Place of each program of a core, and the registers that they share.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct State {
    at: Vec<usize>,
    registers: Registers,
}

/// The copies of each program whose code is in OCM.
type Resident = Vec<BTreeSet<usize>>;

impl State {
    /// The states that can come after this one. A barrier waits for the other programs, so the
    /// order of the programs between two barriers has no effect.
    fn next(&self, flows: &[Flow], constants: &BTreeSet<u32>) -> Vec<Self> {
        let inst = |program: usize| &flows[program].decoded[self.at[program]];
        let programs = 0..self.at.len();
        let mut can_run = programs
            .clone()
            .filter(|&p| !matches!(inst(p), Decoded::Barrier | Decoded::Exit));
        let Some(program) = can_run.next() else {
            let mut after = self.clone();
            for p in programs {
                if matches!(inst(p), Decoded::Barrier) {
                    after.at[p] += 1;
                }
            }
            return if after == *self {
                Vec::new()
            } else {
                vec![after]
            };
        };
        let at = self.at[program];
        let mut all = Vec::new();
        for &to in &flows[program].next[at] {
            if let Some(registers) = follow(&self.registers, constants, at, inst(program), to) {
                let mut after = self.at.clone();
                after[program] = to;
                all.push(Self {
                    at: after,
                    registers,
                });
            }
        }
        all
    }
}

/// The copies whose code can be in OCM at each instruction of each program. A copy replaces
/// those that it overlaps. For an instruction that never executes, all copies are possible.
pub fn resident_chunks(flows: &[Flow]) -> Vec<Resident> {
    let constants = constants(flows);
    let start = State {
        at: vec![0; flows.len()],
        registers: Registers::new(),
    };
    let mut states: BTreeMap<State, Resident> = BTreeMap::new();
    states.insert(start.clone(), vec![BTreeSet::new(); flows.len()]);
    let mut work = vec![start];
    while let Some(state) = work.pop() {
        let mut after = states[&state].clone();
        for (program, flow) in flows.iter().enumerate() {
            flow.copy_code(state.at[program], &mut after[program]);
        }
        for to in state.next(flows, &constants) {
            let new = !states.contains_key(&to);
            let resident = states.entry(to.clone()).or_default();
            resident.resize(flows.len(), BTreeSet::new());
            let mut changed = new;
            for (all, added) in resident.iter_mut().zip(&after) {
                let before = all.len();
                all.extend(added);
                changed |= all.len() != before;
            }
            if changed {
                work.push(to);
            }
        }
    }
    let mut found = Vec::new();
    for flow in flows {
        found.push(vec![None::<BTreeSet<usize>>; flow.decoded.len()]);
    }
    for (state, resident) in states {
        for (program, chunks) in resident.into_iter().enumerate() {
            let at = state.at[program];
            found[program][at].get_or_insert_default().extend(chunks);
        }
    }
    let mut all = Vec::new();
    for (flow, found) in flows.iter().zip(found) {
        let every = || (0..flow.chunks.len()).collect();
        let resident = found.into_iter().map(|r| r.unwrap_or_else(every));
        all.push(resident.collect());
    }
    all
}
