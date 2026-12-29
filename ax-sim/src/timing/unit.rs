//! Execution units: which stream feeds which port, and the size of each job.

use super::cost::{Costs, BEAT_BYTES};

pub const UNITS: usize = 16;
pub const SLOTS: usize = 5;

/// Register that starts a job when a stream writes it.
pub const REG_START: u8 = 0x0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum UnitKind {
    Conv,
    Teng,
    Sdma,
    Dau,
}

/// The function of one instruction stream of a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Port {
    ReadOcm,
    WriteOcm,
    /// SDMA source and destination streams. A register selects DRAM or OCM.
    ReadSystem,
    WriteSystem,
    Core,
}

impl UnitKind {
    pub fn of(eu: usize) -> Result<Self, String> {
        match eu {
            1..=4 => Ok(Self::Conv),
            5..=8 => Ok(Self::Teng),
            9..=10 => Ok(Self::Sdma),
            11..=14 => Ok(Self::Dau),
            _ => Err(format!("execution unit {eu} has no timing model")),
        }
    }

    pub fn port(self, slot: usize) -> Result<Port, String> {
        use Port::*;
        let ports: &[Port] = match self {
            Self::Conv | Self::Teng => &[ReadOcm, ReadOcm, ReadOcm, Core, WriteOcm],
            Self::Sdma => &[ReadSystem, ReadOcm, Core, WriteSystem],
            Self::Dau => &[ReadOcm, Core, WriteOcm],
        };
        ports
            .get(slot)
            .copied()
            .ok_or_else(|| format!("{self:?} has no stream {slot}"))
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Conv => "CONV",
            Self::Teng => "TENG",
            Self::Sdma => "SDMA",
            Self::Dau => "DAU",
        }
    }
}

/// Register file of one stream. A register that depends on run-time data is unknown.
#[derive(Clone, Debug)]
pub struct Regs(pub [Option<u32>; 256]);

impl Regs {
    pub fn get(&self, addr: u8) -> Result<u32, String> {
        self.0[addr as usize].ok_or_else(|| format!("register {addr:#x} has no known value"))
    }

    /// Value of a register that holds a count minus one.
    fn count(&self, addr: u8) -> Result<u64, String> {
        Ok(u64::from(self.get(addr)?) + 1)
    }
}

/// Beats of the transfer that the registers of a DMA stream describe.
pub fn transfer_beats(port: Port, regs: &Regs) -> Result<u64, String> {
    const LINE_BYTES: u8 = 0x2;
    let first_loop = match port {
        Port::ReadSystem | Port::WriteSystem => 0xa,
        _ => 0x9,
    };
    let mut beats = regs.count(LINE_BYTES)?.div_ceil(BEAT_BYTES);
    for addr in first_loop..first_loop + 4 {
        beats *= regs.count(addr)?;
    }
    Ok(beats)
}

/// Whether the registers of a DMA stream select DRAM.
pub fn uses_dram(port: Port, regs: &Regs) -> Result<bool, String> {
    const REG_TARGET: u8 = 0xe;
    const TARGET_OCM: u32 = 0;
    const TARGET_DRAM: u32 = 0x40;
    if !matches!(port, Port::ReadSystem | Port::WriteSystem) {
        return Ok(false);
    }
    match regs.get(REG_TARGET)? {
        TARGET_OCM => Ok(false),
        TARGET_DRAM => Ok(true),
        other => Err(format!("DMA target {other:#x} is not supported")),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    /// Stream index and beats of each port.
    pub ports: Vec<(usize, u64)>,
    pub cycles: f64,
    pub latency: f64,
    /// CONV loads weights and computes at the same time, on different lanes.
    pub lane: usize,
}

pub const LANES: usize = 2;
pub const LANE_COMPUTE: usize = 0;
pub const LANE_LOAD: usize = 1;

/// The job that a write of `value` to the start register of a core stream begins.
pub fn core_job(kind: UnitKind, value: u32, regs: &Regs, costs: &Costs) -> Result<Job, String> {
    match kind {
        UnitKind::Sdma => sdma_job(regs, costs),
        UnitKind::Conv => conv_job(value, regs, costs),
        UnitKind::Teng => teng_job(regs, costs),
        UnitKind::Dau => dau_job(regs, costs),
    }
}

fn sdma_job(regs: &Regs, costs: &Costs) -> Result<Job, String> {
    const FROM_OCM: u32 = 1 << 0;
    const FROM_DRAM: u32 = 1 << 1;
    /// The job fills the decoder table and writes no data.
    const LOADS_TABLE: u32 = 1 << 8;
    let flags = regs.get(0x2)?;
    let mut ports = Vec::new();
    let mut cycles = 0u64;
    if flags & FROM_DRAM != 0 {
        let beats = regs.count(0x3)?;
        ports.push((0, beats));
        cycles = cycles.max(beats);
    }
    if flags & FROM_OCM != 0 {
        let beats = regs.count(0x4)?;
        ports.push((1, beats));
        cycles = cycles.max(beats);
    }
    if flags & LOADS_TABLE == 0 {
        let output = regs.count(0x5)?;
        ports.push((3, output));
        cycles = cycles.max(output);
    }
    Ok(Job {
        ports,
        cycles: cycles as f64,
        latency: costs.unit,
        lane: LANE_COMPUTE,
    })
}

fn conv_job(value: u32, regs: &Regs, costs: &Costs) -> Result<Job, String> {
    const START_COMPUTE: u32 = 1;
    const START_LOAD: u32 = 2;
    match value {
        START_LOAD => {
            const LOADS_WEIGHTS: u32 = 1;
            let read = regs.count(0x6)?;
            let mut cycles = read as f64;
            if regs.get(0x5)? & LOADS_WEIGHTS != 0 {
                let layout = regs.get(0x4)?;
                let input_blocks = (layout & 0x1fff) + 1;
                let output_blocks = ((layout >> 13) & 0x7) + 1;
                let pairs = f64::from(input_blocks * output_blocks);
                cycles = cycles.max(pairs * costs.conv_block_pair);
            }
            Ok(Job {
                ports: vec![(2, read)],
                cycles,
                latency: costs.unit,
                lane: LANE_LOAD,
            })
        }
        START_COMPUTE => {
            const SECOND_INPUT: u32 = 2;
            let input = regs.count(0x15)?;
            let output = regs.count(0x17)?;
            let mut ports = vec![(0, input), (4, output)];
            let mut cycles = input.max(output);
            if regs.get(0x3)? & SECOND_INPUT != 0 {
                let second = regs.count(0x16)?;
                ports.push((1, second));
                cycles = cycles.max(second);
            }
            Ok(Job {
                ports,
                cycles: cycles as f64,
                latency: costs.unit,
                lane: LANE_COMPUTE,
            })
        }
        _ => Err(format!("CONV start value {value} is not supported")),
    }
}

fn teng_job(regs: &Regs, costs: &Costs) -> Result<Job, String> {
    const FIRST_INPUT: u32 = 5;
    const OUTPUT: u32 = 1 << 8;
    let flags = regs.get(0x2)?;
    let mut ports = Vec::new();
    let mut cycles = 0u64;
    for channel in 0..3u8 {
        if flags & (1 << (FIRST_INPUT + u32::from(channel))) != 0 {
            let beats = regs.count(0x3 + channel)?;
            ports.push((channel as usize, beats));
            cycles = cycles.max(beats);
        }
    }
    if flags & OUTPUT != 0 {
        let beats = regs.count(0x6)?;
        ports.push((4, beats));
        cycles = cycles.max(beats);
    }
    Ok(Job {
        ports,
        cycles: cycles as f64,
        latency: costs.unit,
        lane: LANE_COMPUTE,
    })
}

fn dau_job(regs: &Regs, costs: &Costs) -> Result<Job, String> {
    let input = regs.count(0x11)?;
    let output = regs.count(0x12)?;
    Ok(Job {
        ports: vec![(0, input), (2, output)],
        cycles: input.max(output) as f64,
        latency: costs.unit,
        lane: LANE_COMPUTE,
    })
}
