//! Collective operations on a ring of chips. A chip reads and writes only the memory of its two
//! neighbors, so the chips need links only between neighbors.

use super::channel::{ChannelBuilder, Lines, SYNC_BASE};
use super::fused::shared_regions;
use super::kernel::{OCM_END, OCM_START};
use crate::asm::{
    Argument, ChipAddress, Core, ElementType, Link, Module, Program, Statement, CORE_SHARED_MEMORY,
};
use crate::isa::Inst;
use crate::link::CHANNELS;

/// Name of the buffer. All chips have one, with the same size.
pub const BUFFER: &str = "buffer";
/// A chip sets this signal of the chip before it when that chip can use its memory.
const READY: &str = "ready";
/// A chip sets this signal of the chip after it to the number of parts that are complete.
const PARTS: &str = "parts";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collective {
    /// Chip `n` supplies part `n` of the buffer. All chips get all parts.
    AllGather,
    /// All chips get the BF16 sum of the buffers.
    AllReduce,
}

/// A collective operation. Each chip runs the module that `module` gives for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ring {
    pub collective: Collective,
    pub chips: u8,
    /// Size of the buffer. Each chip has an equal part of it.
    pub bytes: u32,
    /// Bytes that the engine moves as one line.
    pub line_bytes: u32,
    /// Lines in each dimension of a transfer.
    pub lines: u32,
    /// Channel 1 sends its half of the data around the ring in the other direction.
    pub channels: u8,
}

/// The part of a ring that one channel of one chip does. In channel 1 the order of the chips is
/// opposite, so `position` counts from chip 0 in the direction of the channel.
struct Direction<'a> {
    ring: &'a Ring,
    channel: u8,
    position: u8,
    /// Bytes of each part that this channel moves.
    bytes: u32,
    builder: ChannelBuilder,
}

impl Ring {
    fn check(&self) -> Result<(), String> {
        if self.chips < 2 {
            return Err("a ring needs 2 or more chips".into());
        }
        if !(1..=CHANNELS).contains(&usize::from(self.channels)) {
            return Err(format!(
                "NeuLink has {CHANNELS} channels, not {}",
                self.channels
            ));
        }
        if self.bytes == 0 || self.line_bytes == 0 || self.lines == 0 {
            return Err("a ring has a size of 0".into());
        }
        let shares = u32::from(self.chips) * u32::from(self.channels);
        let bits = match self.collective {
            Collective::AllGather => ElementType::U8.bits(),
            Collective::AllReduce => ElementType::BF16.bits(),
        };
        let element = bits as u32 / 8;
        if !self.bytes.is_multiple_of(shares * element) {
            return Err(format!(
                "{} bytes do not divide into {shares} equal shares of whole elements",
                self.bytes
            ));
        }
        if !self.line_bytes.is_multiple_of(element) {
            return Err(format!(
                "a line of {} bytes splits an element",
                self.line_bytes
            ));
        }
        Ok(())
    }

    fn link(&self, chip: u8) -> Result<Link, String> {
        let mut channels = Vec::new();
        for channel in 0..self.channels {
            let mut direction = Direction {
                ring: self,
                channel,
                position: self.chip(channel, chip.into()),
                bytes: self.bytes / u32::from(self.chips) / u32::from(self.channels),
                builder: ChannelBuilder::new(chip),
            };
            direction.build()?;
            channels.push(direction.builder.finish(channel));
        }
        Ok(Link {
            sync_base: SYNC_BASE,
            channels,
        })
    }

    /// The chip at a position of a channel. This also gives the position of a chip.
    fn chip(&self, channel: u8, position: u32) -> u8 {
        let chips = u32::from(self.chips);
        let position = position % chips;
        let chip = match channel {
            0 => position,
            _ => (chips - position) % chips,
        };
        chip as u8
    }

    /// The kernel for one chip. The addresses have no values until the chips are connected.
    pub fn module(&self, chip: u8) -> Result<Module, String> {
        self.check()?;
        if chip >= self.chips {
            return Err(format!("chip {chip} is not in a ring of {}", self.chips));
        }
        let (element, bits) = match self.collective {
            Collective::AllGather => (ElementType::U8, 8),
            Collective::AllReduce => (ElementType::BF16, 16),
        };
        let buffer = |name: &str| Argument {
            name: name.into(),
            element,
            shape: vec![self.bytes / (bits / 8)],
        };
        let mut module = Module {
            name: match self.collective {
                Collective::AllGather => "all_gather".into(),
                Collective::AllReduce => "all_reduce".into(),
            },
            ocm: OCM_START..OCM_END,
            inputs: vec![buffer(BUFFER)],
            outputs: Vec::new(),
            shared: shared_regions(self.channels.into()),
            constants: Vec::new(),
            fixed: Vec::new(),
            pointers: None,
            cores: Vec::new(),
            link: Some(self.link(chip)?),
        };
        module.cores.push(self.starter(&module)?);
        Ok(module)
    }

    /// A core that starts the channels.
    fn starter(&self, module: &Module) -> Result<Core, String> {
        const BASE: u8 = 4;
        let pointer = module.pointer(CORE_SHARED_MEMORY)?;
        let mut insts = vec![Inst::ldm_dispatcher(BASE, 0, 0, 2 * pointer)];
        for channel in 0..self.channels {
            let reg = channel.into();
            insts.push(Inst::sync(0, 1, reg, BASE, 0, 0, false, 1));
        }
        insts.push(Inst::exit());
        let program = Program {
            vnpu: 1,
            statements: insts.into_iter().map(Statement::from).collect(),
        };
        Ok(Core {
            code: Vec::new(),
            programs: vec![program],
        })
    }
}

impl Direction<'_> {
    fn build(&mut self) -> Result<(), String> {
        let steps = self.ring.chips - 1;
        let before = self
            .ring
            .chip(self.channel, self.position_after(steps.into()));
        let ready = self.signal(READY, 0);
        let ready_before = self.signal_of(READY, before);
        self.builder.wait_for_core(self.channel.into());
        // The chip after this one sets `ready`, so its `parts` signal is 0 for this run.
        self.builder.post(&ready_before, 1)?;
        self.builder.wait(&ready, 1)?;
        self.builder.post(&ready, 0)?;
        let mut complete = 0;
        let mut first = u32::from(self.position);
        if self.ring.collective == Collective::AllReduce {
            self.reduce(before, &mut complete)?;
            first += 1;
        }
        self.gather(first, &mut complete)?;
        let parts = self.signal(PARTS, 0);
        self.builder.post(&parts, 0)
    }

    /// Add the parts of the chip before this one. After the last step, the part after the
    /// position of this chip has the sum of all chips.
    fn reduce(&mut self, before: u8, complete: &mut u16) -> Result<(), String> {
        let here = self.ring.chip(self.channel, self.position.into());
        for step in 0..u32::from(self.ring.chips) - 1 {
            // The part that the next chip reads in this step is complete.
            *complete += 1;
            self.tell_and_wait(*complete)?;
            let part = self.position_after(2 * u32::from(self.ring.chips) - 1 - step);
            for (theirs, ours) in self.lines(part, before).iter().zip(self.lines(part, here)) {
                self.builder.add_bf16(theirs, &ours, &ours)?;
            }
        }
        Ok(())
    }

    /// Send the complete parts around the ring. The first one is part `first`.
    fn gather(&mut self, first: u32, complete: &mut u16) -> Result<(), String> {
        let chips = u32::from(self.ring.chips);
        let here = self.ring.chip(self.channel, self.position.into());
        let after = self.ring.chip(self.channel, self.position_after(1));
        for step in 0..chips - 1 {
            let part = first + chips - step;
            for (ours, theirs) in self.lines(part, here).iter().zip(self.lines(part, after)) {
                self.builder.copy(ours, &theirs)?;
            }
            *complete += 1;
            self.tell_and_wait(*complete)?;
            self.builder.fence(&buffer(here))?;
        }
        Ok(())
    }

    fn position_after(&self, steps: u32) -> u32 {
        u32::from(self.position) + steps
    }

    fn signal(&self, name: &str, steps: u32) -> ChipAddress {
        self.signal_of(
            name,
            self.ring.chip(self.channel, self.position_after(steps)),
        )
    }

    fn signal_of(&self, name: &str, chip: u8) -> ChipAddress {
        ChipAddress {
            name: format!("{name}{}", self.channel),
            chip,
        }
    }

    /// Tell the next chip that a step is complete, and wait for the chip before this one.
    fn tell_and_wait(&mut self, step: u16) -> Result<(), String> {
        let (after, here) = (self.signal(PARTS, 1), self.signal(PARTS, 0));
        self.builder.post(&after, step)?;
        self.builder.wait(&here, step)
    }

    /// The bytes of a part that this channel moves, as transfers of full lines and of the
    /// remaining bytes.
    fn lines(&self, part: u32, chip: u8) -> Vec<Lines> {
        let Ring {
            line_bytes, lines, ..
        } = *self.ring;
        let part = self.ring.chip(self.channel, part);
        let share = u32::from(part) * u32::from(self.ring.channels) + u32::from(self.channel);
        let mut offset = share * self.bytes;
        let end = offset + self.bytes;
        let mut transfers = Vec::new();
        while offset < end {
            let mut left = (end - offset) / line_bytes;
            let mut transfer = Lines {
                at: buffer(chip),
                offset,
                line_bytes: line_bytes.min(end - offset),
                strides: [0; 4],
                counts: [1; 4],
            };
            let mut size = transfer.line_bytes;
            for (stride, count) in transfer.strides.iter_mut().zip(&mut transfer.counts) {
                if left <= 1 {
                    break;
                }
                *stride = size;
                *count = left.min(lines);
                size *= *count;
                left /= lines;
            }
            offset += size;
            transfers.push(transfer);
        }
        transfers
    }
}

fn buffer(chip: u8) -> ChipAddress {
    ChipAddress {
        name: BUFFER.into(),
        chip,
    }
}
