//! Turns jobs into instruction streams, and streams into dispatcher programs.

use super::kernel::{ConvJob, DramAddress, Job, Kernel, Pass, Read, TensorId, View, Write};
use super::stream::{Stream, REG_CRC};
use crate::axmodel::{compressed_crc, crc32_mpeg2, idma};
use crate::isa::{AddType, EuId, Inst};
use crate::lz;
use std::collections::BTreeMap;

/// Streams of a CONV or SDMA unit.
const CONV_INPUT: usize = 0;
const CONV_SUMS: usize = 1;
const CONV_WEIGHTS: usize = 2;
const CONV_CORE: usize = 3;
const CONV_OUTPUT: usize = 4;
const SDMA_SOURCE: usize = 0;
const SDMA_OCM_SOURCE: usize = 1;
const SDMA_CORE: usize = 2;
const SDMA_TARGET: usize = 3;
const SLOTS: usize = 5;

/// Virtual NPUs of a core. Each one runs a dispatcher program.
const IO: u8 = 0;
const COMPUTE: u8 = 1;

/// OCM ranges for the microcode of the two dispatcher programs.
const IO_CODE: std::ops::Range<u32> = 0x800..0xbc00;
const COMPUTE_CODE: std::ops::Range<u32> = 0xbc00..super::kernel::OCM_START;
const CODE_UNIT: usize = 32;

/// Microcode of one core, in the layout of the container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreCode {
    pub words: Vec<u64>,
    pub programs: Vec<ProgramSpan>,
}

/// Byte range of a dispatcher program in the microcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramSpan {
    pub vnpu: u8,
    pub offset: u32,
    pub bytes: u32,
}

struct Unit {
    streams: [Stream; SLOTS],
    /// Jobs of this unit that wrote to OCM.
    writes_done: u16,
    conv_jobs: u32,
}

#[derive(Default)]
struct Scheduler {
    units: BTreeMap<u8, Unit>,
    /// The writes that complete each tensor: a unit and its count.
    writers: Vec<(TensorId, u8, u16)>,
    /// The writes that show that a job has read each tensor. An SDMA unit does not count its
    /// DRAM writes, so its reads have none.
    readers: Vec<(TensorId, Option<(u8, u16)>)>,
    dram_bytes: u32,
}

/// Each unit counts its completed OCM writes in its own sync register.
fn sync_reg(eu: u8) -> Result<u16, String> {
    match eu {
        1..=4 => Ok(2 + u16::from(eu)),
        9..=10 => Ok(u16::from(eu) - 2),
        _ => Err(format!("unit {eu} has no sync register")),
    }
}

impl Scheduler {
    fn unit(&mut self, eu: EuId) -> &mut Unit {
        self.units.entry(eu as u8).or_insert_with(|| Unit {
            streams: Default::default(),
            writes_done: 0,
            conv_jobs: 0,
        })
    }

    fn stream(&mut self, eu: EuId, slot: usize) -> &mut Stream {
        &mut self.unit(eu).streams[slot]
    }

    /// Make a stream wait for all writes to a tensor.
    fn await_tensor(&mut self, eu: EuId, slot: usize, tensor: TensorId) -> Result<(), String> {
        let mut last = BTreeMap::new();
        for (written, writer, count) in &self.writers {
            if *written == tensor {
                last.insert(*writer, *count);
            }
        }
        if last.is_empty() {
            return Err(format!("{tensor:?} is read before a job writes it"));
        }
        for (writer, count) in last {
            self.stream(eu, slot).wait_for(sync_reg(writer)?, count);
        }
        Ok(())
    }

    /// Before a write: if jobs read the old data of the tensor, wait for them and drop it.
    fn await_readers(&mut self, eu: EuId, slot: usize, tensor: TensorId) -> Result<(), String> {
        let mut last = BTreeMap::new();
        for (read, done) in &self.readers {
            if *read == tensor {
                let (reader, count) = done.ok_or("a tensor of an SDMA read is written again")?;
                last.insert(reader, count);
            }
        }
        if last.is_empty() {
            return Ok(());
        }
        for (reader, count) in last {
            self.stream(eu, slot).wait_for(sync_reg(reader)?, count);
        }
        self.readers.retain(|(read, _)| *read != tensor);
        self.writers.retain(|(written, _, _)| *written != tensor);
        Ok(())
    }

    fn post_write(&mut self, eu: EuId, slot: usize, tensor: TensorId) -> Result<u16, String> {
        let unit = self.unit(eu);
        let count = unit
            .writes_done
            .checked_add(1)
            .ok_or("sync register overflow")?;
        unit.writes_done = count;
        unit.streams[slot].post(sync_reg(eu as u8)?, count);
        self.writers.push((tensor, eu as u8, count));
        Ok(count)
    }

    fn read(&mut self, eu: EuId, slot: usize, read: &Read) -> Result<(), String> {
        self.await_tensor(eu, slot, read.tensor)?;
        self.stream(eu, slot).ocm_transfer(&read.view)
    }

    fn dram(
        &mut self,
        (eu, slot): (EuId, usize),
        at: &DramAddress,
        offset: Option<TensorId>,
        view: &View,
    ) -> Result<(), String> {
        if let Some(tensor) = offset {
            self.await_tensor(eu, slot, tensor)?;
            self.readers.push((tensor, None));
        }
        self.dram_bytes += view.bytes();
        self.stream(eu, slot).dram_transfer(at, view)
    }

    fn job(&mut self, eu: EuId, job: &Job) -> Result<(), String> {
        const FROM_OCM: u32 = 1;
        const FROM_DRAM: u32 = 2;
        match job {
            Job::Load {
                from,
                offset,
                source,
                to: Write { tensor, view },
            } => {
                self.dram((eu, SDMA_SOURCE), from, *offset, source)?;
                sdma_core(self.stream(eu, SDMA_CORE), FROM_DRAM, source, view)?;
                self.await_readers(eu, SDMA_TARGET, *tensor)?;
                self.stream(eu, SDMA_TARGET).system_ocm_transfer(view)?;
                self.post_write(eu, SDMA_TARGET, *tensor)?;
                Ok(())
            }
            Job::Store {
                from,
                to,
                offset,
                target,
            } => {
                self.read(eu, SDMA_OCM_SOURCE, from)?;
                self.readers.push((from.tensor, None));
                sdma_core(self.stream(eu, SDMA_CORE), FROM_OCM, &from.view, target)?;
                self.dram((eu, SDMA_TARGET), to, *offset, target)
            }
            Job::Conv(conv) => self.conv(eu, conv),
        }
    }

    fn conv(&mut self, eu: EuId, conv: &ConvJob) -> Result<(), String> {
        let mut reads = vec![
            (CONV_INPUT, &conv.input),
            (CONV_WEIGHTS, &conv.weights),
            (CONV_WEIGHTS, &conv.params),
        ];
        if let Pass::Last { sums } = &conv.pass {
            reads.push((CONV_SUMS, sums));
        }
        for (slot, read) in &reads {
            self.read(eu, *slot, read)?;
        }
        let unit = self.unit(eu);
        let bank = unit.conv_jobs % 2;
        unit.conv_jobs += 1;
        conv_core(&mut unit.streams[CONV_CORE], conv, bank);

        let Write { tensor, view } = &conv.output;
        if let Pass::Middle = conv.pass {
            self.await_tensor(eu, CONV_OUTPUT, *tensor)?;
            self.stream(eu, CONV_OUTPUT).ocm_add(view)?;
        } else {
            self.await_readers(eu, CONV_OUTPUT, *tensor)?;
            self.stream(eu, CONV_OUTPUT).ocm_transfer(view)?;
        }
        let done = self.post_write(eu, CONV_OUTPUT, *tensor)?;
        for (_, read) in reads {
            self.readers.push((read.tensor, Some((eu as u8, done))));
        }
        Ok(())
    }
}

fn sdma_core(stream: &mut Stream, source: u32, from: &View, to: &View) -> Result<(), String> {
    if from.beats() != to.beats() {
        return Err(format!(
            "a copy reads {} beats but writes {}",
            from.beats(),
            to.beats()
        ));
    }
    let beats = from.beats() - 1;
    let from_dram = source == 2;
    stream.set(0x2, source);
    stream.set(0x3, if from_dram { beats } else { 0 });
    stream.set(0x4, if from_dram { 0 } else { beats });
    stream.set(0x5, beats);
    stream.set(REG_CRC, 0);
    stream.start(1);
    stream.wait_idle();
    Ok(())
}

/// Fields of the CONV core registers.
mod conv {
    pub const CHANNEL_BLOCK: u32 = 16;
    pub const INPUT_BLOCK: u32 = 32;
    pub const REG_IDLE_MASK: u8 = 0x2;
    pub const IGNORE_LOAD: u32 = 1;
    pub const IGNORE_COMPUTE: u32 = 2;
    pub const START_COMPUTE: u32 = 1;
    pub const START_LOAD: u32 = 2;
    /// Load flags: what to load, the bank, and the enable of the read port.
    pub const LOAD_WEIGHTS: u32 = 0x101;
    pub const LOAD_PARAMS: u32 = 0x102;
    pub const LOAD_BANK: u32 = 7;
    /// Compute reads weights from bank 0 or 1.
    pub const COMPUTE: u32 = 0x8000_0000;
    pub const COMPUTE_BANK: u32 = 30;
    /// Enables of the read ports: input and weights, and partial sums.
    pub const PORTS: u32 = 5;
    pub const SUMS_PORT: u32 = 2;
    /// Writes 32-bit partial sums and not S8 results.
    pub const PARTIAL_OUTPUT: u32 = 0x0600_0000;
    pub const S4_WEIGHTS: u32 = 0x1c00_0000;
    /// Pass bits: do not add to earlier sums, add the sums of the port, and do not scale.
    pub const NO_SUMS: u32 = 1 << 22;
    pub const ADD_SUMS: u32 = 1 << 23;
    pub const PARTIAL: u32 = 1 << 28;
    /// Input channels that the array buffer holds. It holds as many whole rows as fit.
    pub const BUFFER_CHANNELS: u32 = 4096;
    pub const BUFFER_ROWS: u32 = 16;
    /// Mode for a batch that is shorter than the array.
    pub const SINGLE_ROW: u32 = 0xc000_0000;
    pub const BATCH: u32 = 12;
}

fn conv_core(stream: &mut Stream, job: &ConvJob, bank: u32) {
    let in_blocks = job.input_channels / conv::INPUT_BLOCK;
    let out_blocks = job.output_channels / conv::CHANNEL_BLOCK;
    let batch = (job.batch - 1) << conv::BATCH;
    let mut mode = conv::S4_WEIGHTS | (job.input_channels / 4 - 8);
    if job.batch == 1 {
        mode |= conv::SINGLE_ROW;
    }
    let (pass, partial_output) = match job.pass {
        Pass::Whole => (conv::NO_SUMS, 0),
        Pass::First => (conv::NO_SUMS | conv::PARTIAL, conv::PARTIAL_OUTPUT),
        Pass::Middle => (conv::PARTIAL, conv::PARTIAL_OUTPUT),
        Pass::Last { .. } => (conv::ADD_SUMS, 0),
    };
    let rows = conv::BUFFER_CHANNELS / job.input_channels;
    let compute = conv::COMPUTE | partial_output | (bank << conv::COMPUTE_BANK);

    stream.set(0x4, ((out_blocks - 1) << 13) | (in_blocks - 1));
    stream.set(0x5, conv::LOAD_WEIGHTS | (bank << conv::LOAD_BANK));
    stream.set(0x6, job.weights.view.beats() - 1);
    for addr in 0x7..=0xe {
        stream.set(addr, 0);
    }
    stream.start(conv::START_LOAD);
    stream.set(conv::REG_IDLE_MASK, conv::IGNORE_COMPUTE);
    stream.wait_idle();
    stream.set(0x5, conv::LOAD_PARAMS | (bank << conv::LOAD_BANK));
    stream.set(0x6, job.params.view.beats() - 1);
    stream.start(conv::START_LOAD);
    stream.wait_idle();
    stream.set(conv::REG_IDLE_MASK, conv::IGNORE_LOAD);
    stream.wait_idle();
    let mut ports = conv::PORTS;
    if let Pass::Last { sums } = &job.pass {
        ports |= conv::SUMS_PORT;
        stream.set(0x16, sums.view.beats() - 1);
    }
    for (addr, value) in [
        (0x3, ports),
        (0xf, batch),
        (0x10, compute),
        (0x11, mode),
        (0x12, pass | batch),
        (0x13, (rows << conv::BUFFER_ROWS) | 0x80),
        (0x14, 1.0f32.to_bits()),
        (0x15, job.input.view.beats() - 1),
        (0x17, job.output.view.beats() - 1),
        (REG_CRC, 0),
    ] {
        stream.set(addr, value);
    }
    stream.start(conv::START_COMPUTE);
}

/// One dispatcher program with its microcode, before the source offset is known.
struct Dispatcher {
    vnpu: u8,
    code: std::ops::Range<u32>,
    microcode: Vec<u8>,
    body: Vec<Inst>,
}

fn dispatcher(
    vnpu: u8,
    code: std::ops::Range<u32>,
    units: &[(u8, &Unit)],
    prologue: Vec<Inst>,
) -> Result<Dispatcher, String> {
    const FIFO: u8 = 0x40;
    const FIFO_REGS: u8 = 3;
    const DOORBELL: u8 = 0x52;
    let scratch = 14 + vnpu;
    let mut microcode = Vec::new();
    let mut body = prologue;
    let mut enabled = 0u16;
    for (eu, _) in units {
        enabled |= 1 << (eu - 1);
    }
    body.push(Inst::wait_auth(enabled));
    for (eu, unit) in units {
        let eu = EuId::from_index(*eu)?;
        body.push(Inst::mv(eu, 0, 0, 0, u32::MAX));
        for (slot, stream) in unit.streams.iter().enumerate() {
            if stream.is_empty() {
                continue;
            }
            let start = code.start as usize + microcode.len();
            for inst in stream.insts() {
                microcode.extend(inst.0.to_le_bytes());
            }
            microcode.resize(microcode.len().next_multiple_of(CODE_UNIT), 0);
            let units = (code.start as usize + microcode.len() - start) / CODE_UNIT;
            let fifo = FIFO + FIFO_REGS * slot as u8;
            let address = (start / CODE_UNIT) as i32;
            body.push(Inst::add(AddType::SetGprAndImm, scratch, 0, address));
            body.push(Inst::mv(eu, scratch, fifo, 0, u32::MAX));
            body.push(Inst::ldi(eu, fifo + 1, units as u32 - 1));
            body.push(Inst::ldi(eu, DOORBELL, 1 << slot));
        }
    }
    if microcode.len() > code.len() {
        return Err(format!(
            "a program has {} bytes of microcode, but its OCM range has {}",
            microcode.len(),
            code.len()
        ));
    }
    Ok(Dispatcher {
        vnpu,
        code,
        microcode,
        body,
    })
}

/// Instructions that copy the compressed microcode at `source` to OCM.
fn copy_microcode(program: &Dispatcher, source: usize, packed: &[u8]) -> Vec<Inst> {
    let set = |addr, value| Inst::ldi(EuId::Dispatcher, addr, value);
    let base = |gpr, addr| Inst::mv(EuId::Dispatcher, gpr, addr, 0, u32::MAX);
    vec![
        base(1, 0x4),
        base(2, 0x5),
        base(0, 0x7),
        set(idma::SRC, source as u32),
        set(idma::DST, program.code.start),
        set(idma::COMPRESSED_LEN_M1, packed.len() as u32 - 1),
        set(idma::RAW_LEN_M1, program.microcode.len() as u32 - 1),
        set(idma::LZ_ENABLE, 1),
        set(idma::COMPRESSED_CRC, compressed_crc(packed)),
        set(idma::RAW_CRC, crc32_mpeg2(&program.microcode)),
        set(idma::START, 1),
    ]
}

/// Schedule the jobs of a kernel on one core.
pub fn schedule(kernel: &Kernel) -> Result<CoreCode, String> {
    const REG_DRAM_BYTES: u8 = 0x3;
    const WAIT_IDMA: u8 = 1;
    const WAIT_UNITS: u8 = 2;
    let mut scheduler = Scheduler::default();
    for (eu, job) in &kernel.jobs {
        scheduler.job(*eu, job)?;
    }
    let mut compute = Vec::new();
    let mut io = Vec::new();
    for (eu, unit) in &scheduler.units {
        let is_sdma = *eu == EuId::Sdma0 as u8 || *eu == EuId::Sdma1 as u8;
        if is_sdma { &mut io } else { &mut compute }.push((*eu, unit));
    }
    let traffic = Inst::ldi(EuId::Dispatcher, REG_DRAM_BYTES, scheduler.dram_bytes);
    let io = dispatcher(IO, IO_CODE, &io, vec![traffic])?;
    let compute = dispatcher(COMPUTE, COMPUTE_CODE, &compute, Vec::new())?;

    let mut bytes = Vec::new();
    let mut copies = Vec::new();
    for program in [&io, &compute] {
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let packed = lz::compress(&program.microcode, &[]);
        copies.push(copy_microcode(program, bytes.len(), &packed));
        bytes.extend(packed);
    }
    bytes.resize(bytes.len().next_multiple_of(CODE_UNIT), 0);

    let mut programs = Vec::new();
    for (program, copy) in [(&compute, &copies[1]), (&io, &copies[0])] {
        let mut insts = vec![Inst::wait_idle(WAIT_IDMA), Inst::barrier()];
        insts.extend(copy);
        insts.extend([Inst::barrier(), Inst::wait_idle(WAIT_IDMA)]);
        insts.extend(&program.body);
        insts.extend([
            Inst::wait_idle(WAIT_UNITS),
            Inst::barrier(),
            Inst::barrier(),
        ]);
        if program.vnpu == IO {
            insts.push(Inst::interrupt());
        }
        insts.push(Inst::exit());
        let offset = bytes.len() as u32;
        for inst in &insts {
            bytes.extend(inst.0.to_le_bytes());
        }
        programs.push(ProgramSpan {
            vnpu: program.vnpu,
            offset,
            bytes: bytes.len() as u32 - offset,
        });
    }
    programs.sort_by_key(|p| p.vnpu);
    let mut words = Vec::new();
    for word in bytes.chunks_exact(8) {
        words.push(u64::from_le_bytes(word.try_into().expect("8 bytes")));
    }
    Ok(CoreCode { words, programs })
}
