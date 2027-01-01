//! Execution units: which stream feeds which port, and the size of each job.

use super::cost::{Costs, BEAT_BYTES};
use super::dram::{row_changes, Channels, DramTransfer};
use npu_tinyc::regs::{conv_core, dau_core, ocm_dma, sdma_core, system_dma, teng_core};
pub use npu_tinyc::unit::{Port, UnitKind};

pub const UNITS: usize = 16;
pub const SLOTS: usize = 5;

/// Register that starts a job when a stream writes it.
pub const REG_START: u8 = ocm_dma::START;

/// Register file of one stream. A register that depends on run-time data is unknown.
#[derive(Clone, Debug)]
pub struct Regs(pub [Option<u32>; 256]);

impl Regs {
    pub fn get(&self, addr: u8) -> Result<u32, String> {
        self.0[addr as usize].ok_or_else(|| format!("register {addr:#x} has no known value"))
    }

    /// Value of a register that holds a count minus one.
    pub fn count(&self, addr: u8) -> Result<u64, String> {
        Ok(u64::from(self.get(addr)?) + 1)
    }
}

/// Beats of the transfer that the registers of a DMA stream describe.
pub fn transfer_beats(port: Port, regs: &Regs) -> Result<u64, String> {
    let first_loop = match port {
        Port::ReadSystem | Port::WriteSystem => system_dma::COUNT0_M1,
        _ => ocm_dma::COUNT0_M1,
    };
    let mut beats = regs.count(ocm_dma::LINE_BYTES_M1)?.div_ceil(BEAT_BYTES);
    for addr in first_loop..first_loop + 4 {
        beats *= regs.count(addr)?;
    }
    Ok(beats)
}

/// The DRAM transfer that the registers of a system stream describe. The model does not have the
/// addresses of the tensors. It uses the channels for tensors that start at a multiple of 4096.
/// `address` is the part of the address that does not depend on the runtime.
pub fn dram_transfer(
    port: Port,
    regs: &Regs,
    address: u32,
    costs: &Costs,
) -> Result<DramTransfer, String> {
    let line_bytes = regs.count(system_dma::LINE_BYTES_M1)?;
    let (mut lines, mut loops) = (1, Vec::new());
    for i in 0..4 {
        let count = regs.count(system_dma::COUNT0_M1 + i)?;
        lines *= count;
        // The stride of a loop with one iteration has no effect.
        if count > 1 {
            loops.push((regs.get(system_dma::STRIDE0 + i)? as i32, count));
        }
    }
    Ok(DramTransfer {
        bytes: (transfer_beats(port, regs)? * BEAT_BYTES) as f64,
        time: costs.dram_time(lines, line_bytes),
        least: row_changes(address.into(), line_bytes, &loops, costs),
        channels: Channels::of_lines(address.into(), line_bytes, &loops),
    })
}

/// Whether the registers of a DMA stream select DRAM.
pub fn uses_dram(port: Port, regs: &Regs) -> Result<bool, String> {
    const TARGET_OCM: u32 = 0;
    const TARGET_DRAM: u32 = 0x40;
    if !matches!(port, Port::ReadSystem | Port::WriteSystem) {
        return Ok(false);
    }
    match regs.get(system_dma::TARGET)? {
        TARGET_OCM => Ok(false),
        TARGET_DRAM => Ok(true),
        other => Err(format!("DMA target {other:#x} is not supported")),
    }
}

/// Whether a write of `value` to the start register of a DMA stream begins a transfer that gets
/// its addresses from the core of the unit. The job of the core includes this transfer.
pub fn is_selected(port: Port, value: u32, regs: &Regs) -> Result<bool, String> {
    const START_SELECTED: u32 = 2;
    if value != START_SELECTED {
        return Ok(false);
    }
    match uses_dram(port, regs)? {
        true => Ok(true),
        false => Err("the core of the unit can select rows only in DRAM".into()),
    }
}

/// How an SDMA core uses a list of row numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    Gather,
    Scatter,
}

impl Select {
    pub fn from_flags(flags: u32) -> Option<Self> {
        const GATHER: u32 = 0x23;
        const SCATTER: u32 = 0x43;
        match flags {
            GATHER => Some(Self::Gather),
            SCATTER => Some(Self::Scatter),
            _ => None,
        }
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
    /// The rows that the job loads from DRAM with a list. `ports` does not have their stream.
    pub selected: Option<DramTransfer>,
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
    let flags = regs.get(sdma_core::FLAGS)?;
    if let Some(select) = Select::from_flags(flags) {
        let system = regs.count(sdma_core::DRAM_BEATS_M1)?;
        let ocm = regs.count(sdma_core::OCM_BEATS_M1)?;
        let rows = regs.count(sdma_core::LINES_M1)?;
        let (ports, data, latency, selected) = match select {
            Select::Gather => {
                let bytes = system * BEAT_BYTES;
                let transfer = DramTransfer {
                    bytes: bytes as f64,
                    time: costs.dram_time(rows, bytes.div_ceil(rows)),
                    least: 0.0,
                    channels: Channels::EVEN,
                };
                let ports = vec![(1, ocm), (3, system)];
                (ports, system, costs.unit, Some(transfer))
            }
            Select::Scatter => {
                let ports = vec![(0, system), (1, ocm)];
                (ports, ocm, costs.unit + costs.dram_latency, None)
            }
        };
        return Ok(Job {
            ports,
            cycles: (data as f64).max(rows as f64 * costs.selected_row),
            latency,
            lane: LANE_COMPUTE,
            selected,
        });
    }
    let mut ports = Vec::new();
    let mut cycles = 0u64;
    if flags & FROM_DRAM != 0 {
        let beats = regs.count(sdma_core::DRAM_BEATS_M1)?;
        ports.push((0, beats));
        cycles = cycles.max(beats);
    }
    if flags & FROM_OCM != 0 {
        let beats = regs.count(sdma_core::OCM_BEATS_M1)?;
        ports.push((1, beats));
        cycles = cycles.max(beats);
    }
    if flags & LOADS_TABLE == 0 {
        let output = regs.count(sdma_core::OUT_BEATS_M1)?;
        ports.push((3, output));
        cycles = cycles.max(output);
    }
    Ok(Job {
        ports,
        cycles: cycles as f64,
        latency: costs.unit,
        lane: LANE_COMPUTE,
        selected: None,
    })
}

fn conv_job(value: u32, regs: &Regs, costs: &Costs) -> Result<Job, String> {
    const START_COMPUTE: u32 = 1;
    const START_LOAD: u32 = 2;
    match value {
        START_LOAD => {
            const LOADS_WEIGHTS: u32 = 1;
            let read = regs.count(conv_core::LOAD_BEATS_M1)?;
            let mut cycles = read as f64;
            if regs.get(conv_core::LOAD_FLAGS)? & LOADS_WEIGHTS != 0 {
                let layout = regs.get(conv_core::LOAD_SHAPE)?;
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
                selected: None,
            })
        }
        START_COMPUTE => {
            const SECOND_INPUT: u32 = 2;
            let input = regs.count(conv_core::IN_BEATS_M1)?;
            let output = regs.count(conv_core::OUT_BEATS_M1)?;
            let mut ports = vec![(0, input), (4, output)];
            let mut cycles = input.max(output);
            if regs.get(conv_core::PORTS)? & SECOND_INPUT != 0 {
                let second = regs.count(conv_core::SUMS_BEATS_M1)?;
                ports.push((1, second));
                cycles = cycles.max(second);
            }
            Ok(Job {
                ports,
                cycles: cycles as f64,
                latency: costs.conv_latency,
                lane: LANE_COMPUTE,
                selected: None,
            })
        }
        _ => Err(format!("CONV start value {value} is not supported")),
    }
}

fn teng_job(regs: &Regs, costs: &Costs) -> Result<Job, String> {
    const FIRST_INPUT: u32 = 5;
    const OUTPUT: u32 = 1 << 8;
    const REDUCE: u32 = 0x3;
    const FP: u32 = 0x4;
    const FUNCTION: u32 = 0x3c0;
    const EXP2: u32 = 0x1c0;
    let flags = regs.get(teng_core::FLAGS)?;
    let mut ports = Vec::new();
    let mut cycles = 0u64;
    for channel in 0..3u8 {
        if flags & (1 << (FIRST_INPUT + u32::from(channel))) != 0 {
            let beats = regs.count(teng_core::IN0_BEATS_M1 + channel)?;
            ports.push((channel as usize, beats));
            cycles = cycles.max(beats);
        }
    }
    if flags & OUTPUT != 0 {
        let beats = regs.count(teng_core::OUT_BEATS_M1)?;
        ports.push((4, beats));
        cycles = cycles.max(beats);
    }
    let beat = if flags & REDUCE == REDUCE {
        costs.teng_reduce
    } else if flags & FP != 0 && regs.get(teng_core::FP_OP)? & FUNCTION == EXP2 {
        costs.teng_exp2
    } else {
        1.0
    };
    Ok(Job {
        ports,
        cycles: cycles as f64 * beat,
        latency: costs.unit,
        lane: LANE_COMPUTE,
        selected: None,
    })
}

fn dau_job(regs: &Regs, costs: &Costs) -> Result<Job, String> {
    let input = regs.count(dau_core::IN_BEATS_M1)?;
    let output = regs.count(dau_core::OUT_BEATS_M1)?;
    Ok(Job {
        ports: vec![(0, input), (2, output)],
        cycles: input.max(output) as f64,
        latency: costs.unit,
        lane: LANE_COMPUTE,
        selected: None,
    })
}
