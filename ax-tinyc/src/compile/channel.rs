//! Builds the program of one NeuLink channel from copies, sums and signals.

use super::fused::shared_regions;
use super::kernel::View;
use super::schedule::{COMPUTE, IO};
use crate::asm::{
    AddressHalf, Channel, ChipAddress, Core, Link, LinkStatement, Module, Program, Statement,
    CORE_SHARED_MEMORY,
};
use crate::isa::Inst;
use crate::link::{LinkInst, LinkSync, CHANNELS};
use crate::regs::link as reg;

/// The runtime puts the base of the shared sync registers in this pair of registers. Kernels
/// from Axera use the same pair.
const SYNC_BASE: u8 = 72;
/// A register for values that the program does not use.
const UNUSED: u8 = SYNC_BASE + 2;
/// Registers for which no function is known. Kernels from Axera write 0 to them.
const JOB_ZEROS: [u8; 2] = [0x02, 0x1e];
const ADD_ZERO: u8 = 0x10;

const PART_SOURCE: u32 = 1;
const PART_ADDEND: u32 = 2;
const PART_TARGET: u32 = 4;
const OP_COPY: u32 = 0;
const OP_ADD_BF16: u32 = 2;

/// Nested loops of lines that the engine has registers for.
const LOOPS: usize = 4;

/// Lines in the memory of a chip. Dimension 0 is the inner one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lines {
    at: ChipAddress,
    offset: u32,
    line_bytes: u32,
    strides: [u32; LOOPS],
    counts: [u32; LOOPS],
}

impl Lines {
    pub fn new(at: ChipAddress, view: &View) -> Result<Self, String> {
        if view.loops.len() > LOOPS {
            return Err(format!(
                "a transfer has {LOOPS} dimensions of lines, not {}",
                view.loops.len()
            ));
        }
        let mut lines = Self {
            at,
            offset: view.address,
            line_bytes: view.line_bytes,
            strides: [0; LOOPS],
            counts: [1; LOOPS],
        };
        for (index, one) in view.loops.iter().enumerate() {
            lines.strides[index] = one.stride;
            lines.counts[index] = one.count;
        }
        Ok(lines)
    }
}

/// First register of a stream of the engine. The registers of all streams have the same order.
#[derive(Clone, Copy)]
enum Stream {
    Source = reg::SOURCE_LINE_BYTES_M1 as isize,
    Addend = reg::ADDEND_LINE_BYTES_M1 as isize,
    Target = reg::TARGET_LINE_BYTES_M1 as isize,
}

/// A program for a channel of `chip`.
pub struct ChannelBuilder {
    chip: u8,
    /// Addresses in general registers. Address `n` is in registers `2n` and `2n + 1`.
    addresses: Vec<ChipAddress>,
    insts: Vec<LinkInst>,
}

impl ChannelBuilder {
    pub fn new(chip: u8) -> Self {
        Self {
            chip,
            addresses: Vec::new(),
            insts: Vec::new(),
        }
    }

    /// The pair of registers that holds an address.
    fn base(&mut self, address: &ChipAddress) -> Result<u8, String> {
        let known = self.addresses.iter().position(|a| a == address);
        let index = known.unwrap_or(self.addresses.len());
        let base = 2 * index as u8;
        if base >= SYNC_BASE {
            return Err("the channel has no more registers for addresses".into());
        }
        if known.is_none() {
            self.addresses.push(address.clone());
        }
        Ok(base)
    }

    fn ldi(&mut self, addr: u8, value: u32) {
        self.insts.push(LinkInst::Ldi { addr, value });
    }

    fn stream(&mut self, stream: Stream, lines: &Lines) -> Result<(), String> {
        let minus_one = |value: u32| {
            value
                .checked_sub(1)
                .ok_or("a NeuLink transfer has a size of 0")
        };
        let gpr = self.base(&lines.at)?;
        let first = stream as u8;
        let at = |known: u8| first + known - reg::SOURCE_LINE_BYTES_M1;
        self.ldi(first, minus_one(lines.line_bytes)?);
        self.insts.push(LinkInst::Mv {
            addr: at(reg::SOURCE_BASE_LO),
            gpr,
            count_m1: 1,
        });
        self.ldi(at(reg::SOURCE_ADDRESS), lines.offset);
        for (addr, &stride) in (at(reg::SOURCE_STRIDE0)..).zip(&lines.strides) {
            self.ldi(addr, stride);
        }
        for (addr, &count) in (at(reg::SOURCE_COUNT0_M1)..).zip(&lines.counts) {
            self.ldi(addr, minus_one(count)?);
        }
        self.ldi(at(reg::SOURCE_COUNT3_M1 + 1), 0);
        Ok(())
    }

    fn start(&mut self, op: u32, parts: u32) {
        self.ldi(reg::OP, op);
        for addr in JOB_ZEROS {
            self.ldi(addr, 0);
        }
        if parts & PART_ADDEND != 0 {
            self.ldi(ADD_ZERO, 0);
        }
        self.ldi(reg::START, parts);
        self.insts.push(LinkInst::Wait { parts: parts as u8 });
    }

    /// Copy `source` to `target`. The data is in the target when this is complete.
    pub fn copy(&mut self, source: &Lines, target: &Lines) -> Result<(), String> {
        self.stream(Stream::Source, source)?;
        self.stream(Stream::Target, target)?;
        self.start(OP_COPY, PART_SOURCE | PART_TARGET);
        self.fence(&target.at)
    }

    /// Write the BF16 sum of `source` and `addend` to `target`.
    pub fn add_bf16(
        &mut self,
        source: &Lines,
        addend: &Lines,
        target: &Lines,
    ) -> Result<(), String> {
        self.stream(Stream::Source, source)?;
        self.stream(Stream::Addend, addend)?;
        self.stream(Stream::Target, target)?;
        self.start(OP_ADD_BF16, PART_SOURCE | PART_ADDEND | PART_TARGET);
        self.fence(&target.at)
    }

    /// Wait for the writes to a memory. A read of a memory comes after the writes before it.
    pub fn fence(&mut self, memory: &ChipAddress) -> Result<(), String> {
        let base = self.base(memory)?;
        self.insts.push(LinkInst::Load { gpr: UNUSED, base });
        Ok(())
    }

    /// Set a signal of this chip or of another chip.
    pub fn post(&mut self, signal: &ChipAddress, value: u16) -> Result<(), String> {
        let sync = LinkSync {
            wait: false,
            remote: signal.chip != self.chip,
            reg: 0,
            base: self.base(signal)?,
            value,
        };
        self.insts.push(LinkInst::Sync(sync));
        Ok(())
    }

    /// Wait until a signal of this chip has the value or more.
    pub fn wait(&mut self, signal: &ChipAddress, value: u16) -> Result<(), String> {
        if signal.chip != self.chip {
            return Err(format!("chip {} cannot wait for {signal:?}", self.chip));
        }
        let sync = LinkSync {
            wait: true,
            remote: false,
            reg: 0,
            base: self.base(signal)?,
            value,
        };
        self.insts.push(LinkInst::Sync(sync));
        Ok(())
    }

    /// Wait for a shared register, or set it.
    fn shared(&mut self, wait: bool, reg: u16, value: u16) {
        self.insts.push(LinkInst::Sync(LinkSync {
            wait,
            remote: false,
            reg,
            base: SYNC_BASE,
            value,
        }));
    }

    /// Wait for a core to set a shared register to 1, and set it to 0 for the next run.
    pub fn wait_for_core(&mut self, reg: u16) {
        self.shared(true, reg, 1);
        self.shared(false, reg, 0);
    }

    pub fn finish(mut self, id: u8) -> Channel {
        self.shared(false, complete(id), 1);
        let mut insts = Vec::new();
        for (index, address) in self.addresses.into_iter().enumerate() {
            for high in [false, true] {
                insts.push(LinkStatement {
                    inst: LinkInst::Set {
                        gpr: 2 * index as u8 + u8::from(high),
                        value: 0,
                    },
                    address: Some(AddressHalf {
                        of: address.clone(),
                        high,
                    }),
                });
            }
        }
        insts.extend(self.insts.into_iter().map(LinkStatement::from));
        insts.push(LinkInst::Interrupt.into());
        insts.push(LinkInst::Exit.into());
        Channel { id, insts }
    }
}

/// The shared register that a channel sets when it is complete. The registers before these start
/// the channels.
fn complete(id: u8) -> u16 {
    CHANNELS as u16 + u16::from(id)
}

/// Add the channels to a module, and a core that starts them. The driver waits only for the core,
/// so the core waits for the channels.
pub fn connect(module: &mut Module, channels: Vec<Channel>) -> Result<(), String> {
    /// First of the pair of registers for the base of the shared sync registers.
    const BASE: u8 = 4;
    let registers = channels.iter().map(|c| u32::from(complete(c.id)) + 1).max();
    module.shared = shared_regions(registers.ok_or("the kernel has no channel")?);
    let pointer = module.pointer(CORE_SHARED_MEMORY)?;
    let mut insts = vec![Inst::ldm_dispatcher(BASE, 0, 0, 2 * pointer)];
    for channel in &channels {
        insts.push(Inst::sync(0, 1, channel.id.into(), BASE, 0, 0, false, 1));
    }
    for channel in &channels {
        for (wait, value) in [(1, 1), (0, 0)] {
            let reg = complete(channel.id);
            insts.push(Inst::sync(wait, 1, reg, BASE, 0, 0, false, value));
        }
    }
    insts.extend([Inst::barrier(), Inst::exit()]);
    let program = |vnpu, insts: Vec<Inst>| Program {
        vnpu,
        statements: insts.into_iter().map(Statement::from).collect(),
    };
    // The driver needs two programs and one interrupt for each core.
    let interrupt = vec![Inst::barrier(), Inst::interrupt(), Inst::exit()];
    module.cores = vec![Core {
        code: Vec::new(),
        programs: vec![program(COMPUTE, insts), program(IO, interrupt)],
    }];
    module.link = Some(Link {
        sync_base: SYNC_BASE,
        channels,
    });
    Ok(())
}
