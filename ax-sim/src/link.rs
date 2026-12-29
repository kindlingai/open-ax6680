//! Executes the NeuLink programs of kernels that run on connected chips.
//!
//! The model has no times. A caller selects which channel continues and when a write arrives, so
//! a test can check that a program gives the correct data in each order.

use ax_tinyc::asm::{ChipAddress, Module};
use ax_tinyc::isa::Decoded;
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
/// A write arrives in one of this number of steps. A job has fewer instructions, so a later job
/// can start before the write arrives.
const ARRIVAL_ODDS: usize = 256;

struct Chip {
    buffers: Vec<Vec<u8>>,
    signals: Vec<u16>,
    shared: Vec<u16>,
}

/// Chips with memory and signals. All chips have the same buffers and signals.
pub struct Fabric {
    buffers: Vec<String>,
    signals: Vec<String>,
    chips: Vec<Chip>,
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

/// The value of a shared register that each run starts with, from the cores.
type CorePosts = Vec<(usize, u16)>;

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

fn core_posts(module: &Module) -> Result<CorePosts, String> {
    let mut posts = Vec::new();
    let programs = module.cores.iter().flat_map(|c| &c.programs);
    for statement in programs.flat_map(|p| &p.statements) {
        if let Decoded::Sync(op) = statement.inst.decode()? {
            if !op.wait && op.group == 1 && !op.value_from_gpr {
                posts.push((usize::from(op.reg), op.value));
            }
        }
    }
    Ok(posts)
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
        let buffers: Vec<String> = first.inputs.iter().map(|a| a.name.clone()).collect();
        let mut signals = Vec::new();
        for link in modules.iter().filter_map(|m| m.link.as_ref()) {
            for half in link.channels.iter().flat_map(|c| &c.insts) {
                let Some(half) = &half.address else { continue };
                if !buffers.contains(&half.of.name) && !signals.contains(&half.of.name) {
                    signals.push(half.of.name.clone());
                }
            }
        }
        let mut chips = Vec::new();
        for module in modules {
            let names = module.inputs.iter().map(|a| &a.name);
            if !names.eq(&buffers) {
                return Err("the chips have different buffers".into());
            }
            chips.push(Chip {
                buffers: module
                    .inputs
                    .iter()
                    .map(|a| vec![0; a.bytes() as usize])
                    .collect(),
                signals: vec![0; signals.len()],
                shared: Vec::new(),
            });
        }
        Ok(Self {
            buffers,
            signals,
            chips,
        })
    }

    pub fn buffer(&mut self, chip: usize, name: &str) -> Option<&mut Vec<u8>> {
        let index = self.buffers.iter().position(|b| b == name)?;
        self.chips.get_mut(chip)?.buffers.get_mut(index)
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
                let shared = &mut self.chips[thread.chip].shared;
                return shared.get_mut(at as usize).ok_or_else(unknown);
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
        let memory = &self.chips[chip].buffers[buffer];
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
        if end > self.chips[chip].buffers[buffer].len() {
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
        let memory = &mut self.chips[write.chip].buffers[write.buffer];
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
            LinkInst::Load { base, .. } => {
                let memory = self.memory(thread.pair(base))?;
                for write in std::mem::take(writes) {
                    if write.thread == index && (write.chip, write.buffer) == memory {
                        self.store(write);
                    } else {
                        writes.push(write);
                    }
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

    /// Run the modules `runs` times. A chip starts again when its own programs are complete.
    pub fn run(&mut self, modules: &[Module], runs: u32, choose: Choose) -> Result<(), String> {
        let mut threads = Vec::new();
        let mut posts = Vec::new();
        for (chip, module) in modules.iter().enumerate() {
            let mut link = module
                .link
                .clone()
                .ok_or("a module has no NeuLink program")?;
            link.bind(|of| self.address(chip, of));
            posts.push(core_posts(module)?);
            for channel in link.channels {
                threads.push(Thread {
                    chip,
                    insts: channel.insts.into_iter().map(|s| s.inst).collect(),
                    at: 0,
                    gprs: [0; GPRS as usize],
                    regs: [0; 256],
                    result: None,
                });
            }
        }
        let mut left = vec![runs; modules.len()];
        let mut writes = Vec::new();
        for chip in 0..modules.len() {
            self.start(chip, &posts[chip]);
        }
        loop {
            for (chip, left) in left.iter_mut().enumerate() {
                let exited = |t: &Thread| t.insts[t.at] == LinkInst::Exit;
                if *left > 0 && threads.iter().filter(|t| t.chip == chip).all(exited) {
                    *left -= 1;
                    if *left > 0 {
                        self.start(chip, &posts[chip]);
                        threads
                            .iter_mut()
                            .filter(|t| t.chip == chip)
                            .for_each(|t| t.at = 0);
                    }
                }
            }
            if left.iter().all(|&l| l == 0) {
                break;
            }
            // Try the threads from a random one. A write can also arrive.
            let first = choose(threads.len());
            let mut moved = false;
            for index in (first..threads.len()).chain(0..first) {
                let thread = &mut threads[index];
                if self.step(index, thread, &mut writes, choose)? {
                    moved = true;
                    break;
                }
            }
            if !writes.is_empty() && (!moved || choose(ARRIVAL_ODDS) == 0) {
                let write = writes.swap_remove(choose(writes.len()));
                self.store(write);
            } else if !moved {
                return Err("all channels wait".into());
            }
        }
        for write in writes {
            self.store(write);
        }
        Ok(())
    }

    fn start(&mut self, chip: usize, posts: &CorePosts) {
        let shared = &mut self.chips[chip].shared;
        for &(reg, value) in posts {
            if shared.len() <= reg {
                shared.resize(reg + 1, 0);
            }
            shared[reg] = value;
        }
    }
}
