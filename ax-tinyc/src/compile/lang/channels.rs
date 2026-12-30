//! Statements that move data between chips. A NeuLink channel runs them in order.

use super::parse::{Expr, Job as Call, Stmt};
use super::run::Machine;
use super::value::{same_sizes, Place, Slice, Value};
use crate::asm::{ChipAddress, ElementType};
use crate::compile::channel::{ChannelBuilder, Lines};
use crate::compile::fused::exchange_registers;
use crate::compile::kernel::Handshake;
use crate::link::CHANNELS;
use std::collections::{BTreeMap, BTreeSet};

type Result<T> = std::result::Result<T, String>;

/// The channels of a kernel.
#[derive(Default)]
pub(super) struct Channels {
    /// The number of this chip.
    chip: Option<u8>,
    /// The channel that has an open block.
    open: Option<u8>,
    pub programs: BTreeMap<u8, ChannelBuilder>,
    /// Channels with a block after this number of segments.
    current: (usize, BTreeSet<u8>),
}

impl Channels {
    fn chip(&self) -> Result<u8> {
        self.chip
            .ok_or_else(|| "a kernel with channels needs the number of its chip: chip 0".into())
    }

    fn builder(&mut self) -> Result<&mut ChannelBuilder> {
        let text = "this statement must be in a channel";
        let program = self.open.and_then(|id| self.programs.get_mut(&id));
        program.ok_or_else(|| text.into())
    }

    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }
}

/// The shared register of a core for the start of a channel, or for its end. The first registers
/// are for the exchanges between cores.
fn register(cores: u32, channel: u8, end: bool, core: u32) -> u16 {
    let position = 2 * u32::from(channel) + u32::from(end);
    (exchange_registers(cores) + position * cores + core) as u16
}

/// Shared registers of a kernel that uses the channels before `channels`.
pub(super) fn shared_registers(cores: u32, channels: u8) -> u32 {
    exchange_registers(cores) + 2 * u32::from(channels) * cores
}

fn chip_number(value: &Value) -> Result<u8> {
    let number = value.int()?;
    u8::try_from(number).map_err(|_| format!("{number} is not the number of a chip"))
}

impl Machine<'_> {
    /// Set the number of the chip that this kernel is for.
    pub fn chip(&mut self, number: &Expr) -> Result<()> {
        let number = chip_number(&self.eval(number)?)?;
        match self.channels.chip.replace(number) {
            Some(_) => Err("the kernel has the number of its chip already".into()),
            None => Ok(()),
        }
    }

    pub fn signal(&mut self, name: &str, count: Option<&Expr>) -> Result<()> {
        let value = match count {
            Some(count) => Value::Signals(name.into(), self.eval(count)?.size()?),
            None => Value::Signal(ChipAddress {
                name: name.into(),
                chip: self.channels.chip()?,
            }),
        };
        self.define(name, value, 0)
    }

    /// One signal of an array.
    pub fn signal_at(&self, name: &str, count: u32, index: u32) -> Result<Value> {
        if index >= count {
            return Err(format!("no signal {index} in an array of {count}"));
        }
        Ok(Value::Signal(ChipAddress {
            name: format!("{name}{index}"),
            chip: self.channels.chip()?,
        }))
    }

    /// The same data or signal of another chip.
    pub fn on_chip(&mut self, value: Value, chip: &Expr) -> Result<Value> {
        let chip = chip_number(&self.eval(chip)?)?;
        match value {
            Value::Signal(signal) => Ok(Value::Signal(ChipAddress { chip, ..signal })),
            Value::Tensor(slice) => {
                let Place::Dram(argument) = slice.place else {
                    return Err("only an input or an output can be on another chip".into());
                };
                let place = Place::OnChip(argument, chip);
                Ok(Value::Tensor(Slice { place, ..slice }))
            }
            other => Err(format!("{} cannot be on another chip", other.kind())),
        }
    }

    pub fn channel(&mut self, id: &Expr, body: &[Stmt]) -> Result<()> {
        let id = self.eval(id)?.size()?;
        if id as usize >= CHANNELS {
            return Err(format!("NeuLink has {CHANNELS} channels, not channel {id}"));
        }
        if self.bound.is_some() {
            return Err("a command cannot have channels".into());
        }
        if self.in_when || self.kernel.repeat().is_some() {
            return Err("a channel must not be in a when or after a repeat".into());
        }
        let id = id as u8;
        self.header.channels = self.header.channels.max(id + 1);
        if self.module.is_none() {
            return Ok(());
        }
        let segments = self.kernel.segments().len();
        let current = &mut self.channels.current;
        if current.0 != segments {
            *current = (segments, BTreeSet::new());
        }
        if !current.1.insert(id) {
            return Err(format!("channel {id} has a block here already"));
        }
        let (core, cores) = (self.core, self.cores());
        self.kernel.run_channel(Handshake {
            start: register(cores, id, false, core),
            complete: register(cores, id, true, core),
        });
        let chip = self.channels.chip()?;
        let programs = &mut self.channels.programs;
        let program = programs
            .entry(id)
            .or_insert_with(|| ChannelBuilder::new(chip));
        program.wait_for_cores((0..cores).map(|core| register(cores, id, false, core)));
        self.channels.open = Some(id);
        self.inner_block(body)?;
        let program = self.channels.builder()?;
        program.start_cores((0..cores).map(|core| register(cores, id, true, core)));
        self.channels.open = None;
        Ok(())
    }

    /// Set a signal, or wait until a signal of this chip has the value or more.
    pub fn sync(&mut self, signal: &Expr, value: &Expr, waits: bool) -> Result<()> {
        let signal = self.eval(signal)?.signal()?;
        let value = self.eval(value)?.int()?;
        let value = u16::try_from(value).map_err(|_| format!("a signal cannot hold {value}"))?;
        let builder = self.channels.builder()?;
        match waits {
            true => builder.wait(&signal, value),
            false => builder.post(&signal, value),
        }
    }

    pub fn fence(&mut self, memory: &Expr) -> Result<()> {
        let memory = self.eval(memory)?.tensor()?;
        let at = self.memory(&memory)?;
        self.channels.builder()?.fence(&at)
    }

    fn memory(&self, slice: &Slice) -> Result<ChipAddress> {
        let (argument, chip) = match slice.place {
            Place::Dram(argument) => (argument, self.channels.chip()?),
            Place::OnChip(argument, chip) => (argument, chip),
            _ => return Err("a channel can use only inputs and outputs".into()),
        };
        Ok(ChipAddress {
            name: self.argument_name(argument).into(),
            chip,
        })
    }

    /// Add a transfer. The last dimension of a tensor is one line of the transfer.
    pub fn link_job(&mut self, call: &Call, target: &Slice) -> Result<()> {
        if call.unit.is_some() {
            return Err("the job of a channel cannot select a unit".into());
        }
        let mut lines = Vec::new();
        for operand in &call.operands {
            let slice = self.eval(operand)?.tensor()?;
            same_sizes(&slice, target)?;
            lines.push(self.lines(&slice)?);
        }
        let to = self.lines(target)?;
        let builder = self.channels.builder()?;
        match (call.op.as_str(), lines.as_slice()) {
            ("link.copy", [from]) => builder.copy(from, &to),
            ("link.add", [first, second]) => match target.element.whole() {
                Some(ElementType::BF16) => builder.add_bf16(first, second, &to),
                _ => Err(format!(
                    "link.add needs bf16, not {}",
                    target.element.name()
                )),
            },
            (op, _) => Err(format!(
                "a channel has no job {op} with {} operands",
                lines.len()
            )),
        }
    }

    fn lines(&self, slice: &Slice) -> Result<Lines> {
        Lines::new(self.memory(slice)?, &slice.rows()?)
    }
}
