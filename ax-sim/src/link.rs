//! Executes kernels with NeuLink programs on connected chips.
//!
//! The model has no times. A caller selects which channel or chip continues and when a write
//! arrives, so a test can check that a kernel gives the correct data in each order.

use crate::exec::{Dram, Kernel, Launch, SyncRegisters, SHARED_BASE};
use ax_client::protocol::Range;
use ax_tinyc::asm::{write_axmodel, ChipAddress, Link, Module, CORE_SHARED_MEMORY};
use ax_tinyc::link::{LinkInst, LinkSync, GPRS};
use ax_tinyc::regs::link as reg;

/// Selects one of a number of choices. The result must be less than the number.
pub type Choose<'a> = &'a mut dyn FnMut(usize) -> usize;

const MEMORY: u64 = 1 << 63;
const REMOTE_SIGNAL: u64 = 1 << 62;
const CHIP_SHIFT: u32 = 48;
const BUFFER_SHIFT: u32 = 40;
/// The first sync registers of a chip are for the runtime.
const FIRST_SIGNAL: u64 = 0x80;
const SIGNAL_BYTES: u64 = 4;
const SHARED_REGISTER_BYTES: u64 = 2;
/// A write arrives in one of this number of steps. A job has fewer instructions, so a later job
/// can start before the write arrives.
const ARRIVAL_ODDS: usize = 256;

/// The inputs and outputs of the kernel of a chip, and then their byte offset.
struct Buffers(Vec<Vec<u8>>);

struct Chip {
    buffers: Buffers,
    signals: Vec<u16>,
    /// Sync registers that the cores and the channels share, and the number that the kernel has.
    shared: SyncRegisters,
    shared_count: u64,
}

/// Memory and signals. All chips have the same buffers and signals.
struct State {
    buffers: Vec<String>,
    signals: Vec<String>,
    chips: Vec<Chip>,
}

/// Chips that run one kernel each.
pub struct Fabric {
    state: State,
    kernels: Vec<Kernel>,
    links: Vec<Link>,
}

/// A program and its registers.
struct Thread {
    chip: usize,
    insts: Vec<LinkInst>,
    at: usize,
    gprs: [u32; GPRS as usize],
    regs: [u32; 256],
    /// The data of a job that reads its sources before it stops.
    result: Option<Write>,
}

/// Data that is not in memory yet.
struct Write {
    thread: usize,
    chip: usize,
    buffer: usize,
    lines: Vec<(usize, Vec<u8>)>,
}

fn bf16_to_f32(bytes: &[u8]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16)
}

/// Round to the nearest BF16 value, and to the even one if there are two.
fn f32_to_bf16(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    let odd = bits >> 16 & 1;
    (((bits + 0x7fff + odd) >> 16) as u16).to_le_bytes()
}

fn add_bf16(source: &[u8], addend: &[u8]) -> Vec<u8> {
    let mut sums = Vec::new();
    for (a, b) in source.chunks_exact(2).zip(addend.chunks_exact(2)) {
        sums.extend(f32_to_bf16(bf16_to_f32(a) + bf16_to_f32(b)));
    }
    sums
}

impl Buffers {
    /// The buffer that has all bytes of a range of physical addresses, and the position in it.
    fn find(&mut self, range: &Range) -> Result<&mut [u8], String> {
        let start = (range.address & ((1 << BUFFER_SHIFT) - 1)) as usize;
        let buffer = (range.address >> BUFFER_SHIFT).checked_sub(1);
        let buffer = buffer.and_then(|index| self.0.get_mut(index as usize));
        let bytes = buffer.and_then(|b| b.get_mut(start..start + range.bytes as usize));
        bytes.ok_or_else(|| format!("no buffer has all of {range:x?}"))
    }
}

impl Dram for Buffers {
    fn check(&mut self, address: u64, bytes: u64) -> Result<(), String> {
        self.find(&Range { address, bytes }).map(|_| ())
    }

    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        let mut data = Vec::new();
        for range in &ranges {
            data.extend_from_slice(self.find(range)?);
        }
        Ok(data)
    }

    fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String> {
        let mut rest = data.as_slice();
        for range in &ranges {
            let part = rest.split_off(..range.bytes as usize);
            let part = part.ok_or("a write has less data than its ranges")?;
            self.find(range)?.copy_from_slice(part);
        }
        Ok(())
    }
}

impl Thread {
    fn pair(&self, base: u8) -> u64 {
        let at = usize::from(base);
        u64::from(self.gprs[at]) | u64::from(self.gprs[at + 1]) << 32
    }

    /// Offsets of the lines of a stream. Its registers start at `first`.
    fn lines(&self, first: u8) -> (u64, usize, Vec<usize>) {
        let get = |known: u8| self.regs[usize::from(first + known - reg::SOURCE_LINE_BYTES_M1)];
        let base = u64::from(get(reg::SOURCE_BASE_LO)) | u64::from(get(reg::SOURCE_BASE_HI)) << 32;
        let mut offsets = vec![get(reg::SOURCE_ADDRESS) as usize];
        for dimension in 0..4 {
            let stride = get(reg::SOURCE_STRIDE0 + dimension) as usize;
            let count = get(reg::SOURCE_COUNT0_M1 + dimension) as usize + 1;
            let inner = std::mem::take(&mut offsets);
            for index in 0..count {
                offsets.extend(inner.iter().map(|at| at + index * stride));
            }
        }
        (base, get(reg::SOURCE_LINE_BYTES_M1) as usize + 1, offsets)
    }
}

impl Fabric {
    /// Chips that run `modules`, one module for each chip. The memory contains zeros.
    pub fn new(modules: &[Module]) -> Result<Self, String> {
        let first = modules.first().ok_or("there are no chips")?;
        let names = first.inputs.iter().chain(&first.outputs);
        let mut state = State {
            buffers: names.map(|a| a.name.clone()).collect(),
            signals: Vec::new(),
            chips: Vec::new(),
        };
        let mut links = Vec::new();
        for module in modules {
            let link = module.link.clone();
            links.push(link.ok_or("a module has no NeuLink program")?);
        }
        for statement in links
            .iter()
            .flat_map(|l| &l.channels)
            .flat_map(|c| &c.insts)
        {
            let Some(half) = &statement.address else {
                continue;
            };
            let name = &half.of.name;
            if !state.buffers.contains(name) && !state.signals.contains(name) {
                state.signals.push(name.clone());
            }
        }
        let mut kernels = Vec::new();
        for module in modules {
            let arguments = || module.inputs.iter().chain(&module.outputs);
            if !arguments().map(|a| &a.name).eq(&state.buffers) {
                return Err("the chips have different buffers".into());
            }
            let shared = module.shared.iter().find(|r| r.name == CORE_SHARED_MEMORY);
            let shared = shared.ok_or("the cores and the channels have no shared registers")?;
            let mut buffers = Vec::new();
            for argument in arguments() {
                buffers.push(vec![0; argument.bytes() as usize]);
            }
            // The byte offset of all tensors.
            buffers.push(vec![0; size_of::<u64>()]);
            state.chips.push(Chip {
                buffers: Buffers(buffers),
                signals: vec![0; state.signals.len()],
                shared: SyncRegisters::new(),
                shared_count: shared.bytes / SHARED_REGISTER_BYTES,
            });
            // The part of the kernel for the cores.
            let cores = Module {
                link: None,
                ..module.clone()
            };
            kernels.push(Kernel::from_axmodel(&write_axmodel(&cores)?)?);
        }
        Ok(Self {
            state,
            kernels,
            links,
        })
    }

    pub fn buffer(&mut self, chip: usize, name: &str) -> Option<&mut Vec<u8>> {
        let index = self.state.buffers.iter().position(|b| b == name)?;
        self.state.chips.get_mut(chip)?.buffers.0.get_mut(index)
    }

    /// Run the kernels `runs` times. A chip starts again when its own programs are complete.
    pub fn run(&mut self, runs: u32, choose: Choose) -> Result<(), String> {
        let state = &mut self.state;
        let mut threads = Vec::new();
        for (chip, link) in self.links.iter().enumerate() {
            let mut link = link.clone();
            link.bind(|of| state.address(chip, of));
            for channel in link.channels {
                let mut gprs = [0; GPRS as usize];
                gprs[usize::from(link.sync_base)] = SHARED_BASE;
                threads.push(Thread {
                    chip,
                    insts: channel.insts.into_iter().map(|s| s.inst).collect(),
                    at: 0,
                    gprs,
                    regs: [0; 256],
                    result: None,
                });
            }
        }
        let mut launches = Vec::new();
        for kernel in &self.kernels {
            launches.push(state.launch(launches.len(), kernel)?);
        }
        let mut left = vec![runs; launches.len()];
        let mut writes = Vec::new();
        loop {
            for (chip, left) in left.iter_mut().enumerate() {
                let own = || threads.iter().filter(|t| t.chip == chip);
                let exited = own().all(|t| t.insts[t.at] == LinkInst::Exit);
                if *left > 0 && exited && launches[chip].is_done() {
                    *left -= 1;
                    if *left > 0 {
                        launches[chip] = state.launch(chip, &self.kernels[chip])?;
                        let own = threads.iter_mut().filter(|t| t.chip == chip);
                        own.for_each(|t| t.at = 0);
                    }
                }
            }
            if left.iter().all(|&l| l == 0) {
                break;
            }
            // Try the channels and the cores of the chips, from a random one. A write can also
            // arrive.
            let count = threads.len() + launches.len();
            let first = choose(count);
            let mut moved = false;
            for index in (first..count).chain(0..first) {
                moved = match threads.get_mut(index) {
                    Some(thread) => state.step(index, thread, &mut writes, choose)?,
                    None => {
                        let chip = index - threads.len();
                        let Chip {
                            shared, buffers, ..
                        } = &mut state.chips[chip];
                        launches[chip].step(shared, buffers)?
                    }
                };
                if moved {
                    break;
                }
            }
            if !writes.is_empty() && (!moved || choose(ARRIVAL_ODDS) == 0) {
                let write = writes.swap_remove(choose(writes.len()));
                state.store(write);
            } else if !moved {
                return Err("all channels and cores wait".into());
            }
        }
        for write in writes {
            state.store(write);
        }
        Ok(())
    }
}

impl State {
    /// Start the cores of a chip.
    fn launch<'a>(&mut self, chip: usize, kernel: &'a Kernel) -> Result<Launch<'a>, String> {
        let mut arguments = Vec::new();
        for region in kernel.inputs().iter().chain(kernel.outputs()) {
            let buffer = self.buffers.iter().position(|b| *b == region.name);
            // The other regions are the offsets of the tensors.
            let buffer = buffer.unwrap_or(self.buffers.len());
            arguments.push((buffer as u64 + 1) << BUFFER_SHIFT);
        }
        Launch::new(kernel, &arguments, &mut self.chips[chip].buffers)
    }

    /// The address that a program of `chip` uses. The address of a signal of the same chip is
    /// the index of its sync register.
    fn address(&self, chip: usize, of: &ChipAddress) -> Option<u64> {
        let owner = u64::from(of.chip) << CHIP_SHIFT;
        if let Some(index) = self.buffers.iter().position(|b| *b == of.name) {
            return Some(MEMORY | owner | (index as u64) << BUFFER_SHIFT);
        }
        let index = self.signals.iter().position(|s| *s == of.name)? as u64;
        if usize::from(of.chip) == chip {
            return Some(FIRST_SIGNAL + index);
        }
        Some(REMOTE_SIGNAL | owner | index * SIGNAL_BYTES)
    }

    /// Chip and buffer at the base address of a stream.
    fn memory(&self, base: u64) -> Result<(usize, usize), String> {
        let chip = (base & !MEMORY) >> CHIP_SHIFT;
        let buffer = base >> BUFFER_SHIFT & 0xff;
        let known = chip < self.chips.len() as u64 && buffer < self.buffers.len() as u64;
        if base & MEMORY == 0 || base as u32 != 0 || !known {
            return Err(format!("no chip has memory at {base:#x}"));
        }
        Ok((chip as usize, buffer as usize))
    }

    fn sync_register(&mut self, thread: &Thread, sync: LinkSync) -> Result<&mut u16, String> {
        let base = thread.pair(sync.base);
        let unknown = || format!("no chip has the sync register {base:#x}+{}", sync.reg);
        let at = base + u64::from(sync.reg) * if sync.remote { SIGNAL_BYTES } else { 1 };
        let (chip, index) = if !sync.remote {
            if at < FIRST_SIGNAL {
                let chip = &mut self.chips[thread.chip];
                let shared = u64::from(SHARED_BASE)..u64::from(SHARED_BASE) + chip.shared_count;
                return match shared.contains(&at) {
                    true => Ok(chip.shared.entry(at as u32).or_insert(0)),
                    false => Err(unknown()),
                };
            }
            (thread.chip, at - FIRST_SIGNAL)
        } else if base & REMOTE_SIGNAL != 0 {
            let chip = (base & !REMOTE_SIGNAL) >> CHIP_SHIFT;
            (chip as usize, u64::from(at as u32) / SIGNAL_BYTES)
        } else {
            return Err(unknown());
        };
        let chip = self.chips.get_mut(chip).ok_or_else(unknown)?;
        chip.signals.get_mut(index as usize).ok_or_else(unknown)
    }

    fn read(&self, (base, line, offsets): &(u64, usize, Vec<usize>)) -> Result<Vec<u8>, String> {
        let (chip, buffer) = self.memory(*base)?;
        let memory = &self.chips[chip].buffers.0[buffer];
        let mut data = Vec::new();
        for &at in offsets {
            let line = memory.get(at..at + line);
            data.extend(line.ok_or("a transfer reads after the end of its buffer")?);
        }
        Ok(data)
    }

    fn job(&self, index: usize, thread: &Thread) -> Result<Write, String> {
        let source = self.read(&thread.lines(reg::SOURCE_LINE_BYTES_M1))?;
        let parts = thread.regs[usize::from(reg::START)];
        let data = match (parts, thread.regs[usize::from(reg::OP)]) {
            (5, 0) => source,
            (7, 2) => add_bf16(
                &source,
                &self.read(&thread.lines(reg::ADDEND_LINE_BYTES_M1))?,
            ),
            (parts, op) => return Err(format!("unknown job: start {parts}, operation {op}")),
        };
        let (base, line, offsets) = thread.lines(reg::TARGET_LINE_BYTES_M1);
        let (chip, buffer) = self.memory(base)?;
        if data.len() != line * offsets.len() {
            return Err("the streams of a transfer have different sizes".into());
        }
        let end = offsets.iter().max().map_or(0, |last| last + line);
        if end > self.chips[chip].buffers.0[buffer].len() {
            return Err("a transfer writes after the end of its buffer".into());
        }
        let lines = offsets.into_iter().zip(data.chunks(line).map(Into::into));
        Ok(Write {
            thread: index,
            chip,
            buffer,
            lines: lines.collect(),
        })
    }

    fn store(&mut self, write: Write) {
        let memory = &mut self.chips[write.chip].buffers.0[write.buffer];
        for (at, line) in write.lines {
            memory[at..at + line.len()].copy_from_slice(&line);
        }
    }

    /// Execute one instruction of a thread. The result is false if it must wait.
    fn step(
        &mut self,
        index: usize,
        thread: &mut Thread,
        writes: &mut Vec<Write>,
        choose: Choose,
    ) -> Result<bool, String> {
        match thread.insts[thread.at] {
            LinkInst::Nop | LinkInst::Interrupt => {}
            LinkInst::Word(word) => return Err(format!("{word:#x} has no known function")),
            LinkInst::AddImm { gpr, value } => {
                let gpr = &mut thread.gprs[usize::from(gpr)];
                *gpr = gpr.wrapping_add(value);
            }
            LinkInst::BranchZ { gpr, distance } => {
                if thread.gprs[usize::from(gpr)] == 0 {
                    thread.at = (thread.at / 2 + distance as usize) * 2;
                    return Ok(true);
                }
            }
            LinkInst::Jump { forward, distance } => {
                let pair = match forward {
                    true => thread.at / 2 + distance as usize,
                    false => thread.at / 2 - distance as usize,
                };
                thread.at = 2 * pair;
                return Ok(true);
            }
            LinkInst::Exit => return Ok(false),
            LinkInst::Set { gpr, value } => thread.gprs[usize::from(gpr)] = value,
            LinkInst::Ldi { addr, value } => {
                thread.regs[usize::from(addr)] = value;
                // A job can read its sources at any time before it stops.
                if addr == reg::START && choose(2) == 0 {
                    thread.result = Some(self.job(index, thread)?);
                }
            }
            LinkInst::Mv {
                addr,
                gpr,
                count_m1,
            } => {
                for at in 0..=usize::from(count_m1) {
                    thread.regs[usize::from(addr) + at] = thread.gprs[usize::from(gpr) + at];
                }
            }
            LinkInst::Wait { .. } => {
                let write = match thread.result.take() {
                    Some(write) => write,
                    None => self.job(index, thread)?,
                };
                writes.push(write);
            }
            LinkInst::Load {
                gpr,
                count_m1,
                base,
                offset,
            } => {
                let memory = self.memory(thread.pair(base))?;
                for write in std::mem::take(writes) {
                    if write.thread == index && (write.chip, write.buffer) == memory {
                        self.store(write);
                    } else {
                        writes.push(write);
                    }
                }
                let buffer = &self.chips[memory.0].buffers.0[memory.1];
                let words = buffer.chunks_exact(4).skip(offset as usize);
                let count = usize::from(count_m1) + 1;
                if words.len() < count {
                    return Err("a load reads after the end of its buffer".into());
                }
                for (gpr, word) in thread.gprs[usize::from(gpr)..]
                    .iter_mut()
                    .zip(words.take(count))
                {
                    *gpr = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                }
            }
            LinkInst::Sync(sync) => {
                let register = self.sync_register(thread, sync)?;
                if sync.wait && *register < sync.value {
                    return Ok(false);
                }
                if !sync.wait {
                    *register = sync.value;
                }
            }
        }
        thread.at += 1;
        Ok(true)
    }
}
