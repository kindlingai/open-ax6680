//! Jobs of the FP part of the TENG units, and the stages that use them.

use super::function::{Function, TABLE_BYTES};
use super::kernel::{
    FunctionJob, Job, Kernel, Read, Tensor, VectorJob, VectorOp, View, Write, BEAT_BYTES,
};
use super::matmul::{load_constant, pick, place, Rows, SDMA_UNITS, TENG_UNITS};
use super::stream::Stream;
use crate::asm::ArgumentPointers;
use crate::regs::teng_core;
use std::ops::Range;

const BF16_BYTES: u32 = 2;

/// Flags of the core: the FP part, one bit for each input port, and the output port.
const FP: u32 = 0x4;
const IN0: u32 = 0x20;
const OUT: u32 = 0x100;

/// Data types of the ports.
const U8: u32 = 2 << 26;
const BF16: u32 = 5 << 26;

const LOAD_TABLE: u32 = 0x4400;
const USE_TABLE: u32 = 0x4040;
/// The vendor compiler uses this value for tables with 24-bit points.
const TABLE_MODE: u32 = 0x3b00;
/// Fraction bits of the table input, and of the output as a negative number.
const TABLE_FRACTION_BITS: u32 = 0xed13;

/// Registers of data types that the jobs do not use, and of the repeats of an input. They must
/// be 0.
const UNUSED: [Range<u8>; 4] = [0x8..0x11, 0x27..0x29, 0x34..0x39, 0x4a..0x4b];

const PORTS: [(u8, u8, u8); 3] = [
    (
        teng_core::IN0_BEATS_M1,
        teng_core::IN0_TYPE,
        teng_core::IN0_ELEMENTS_M1,
    ),
    (
        teng_core::IN1_BEATS_M1,
        teng_core::IN1_TYPE,
        teng_core::IN1_ELEMENTS_M1,
    ),
    (
        teng_core::IN2_BEATS_M1,
        teng_core::IN2_TYPE,
        teng_core::IN2_ELEMENTS_M1,
    ),
];

/// Run one job. Each port has the type of its elements and their number in a line.
fn run(
    stream: &mut Stream,
    op: u32,
    inputs: &[(u32, u32, &View)],
    output: Option<(u32, u32, &View)>,
) {
    let mut flags = FP | output.map_or(0, |_| OUT);
    for port in 0..inputs.len() {
        flags |= IN0 << port;
    }
    stream.set(teng_core::FLAGS, flags);
    for addr in UNUSED.into_iter().flatten() {
        stream.set(addr, 0);
    }
    for (port, (beats, element, elements)) in PORTS.into_iter().enumerate() {
        let (value, count) = match inputs.get(port) {
            Some(&(element, count, view)) => {
                stream.set(beats, view.beats() - 1);
                (element, count - 1)
            }
            None => (0, 0),
        };
        stream.set(element, value);
        stream.set(elements, count);
    }
    let (element, count) = match output {
        Some((element, count, view)) => {
            stream.set(teng_core::OUT_BEATS_M1, view.beats() - 1);
            (element, count - 1)
        }
        None => (0, 0),
    };
    stream.set(teng_core::OUT_TYPE, element);
    stream.set(teng_core::OUT_ELEMENTS_M1, count);
    stream.set(teng_core::FP_OP, op);
    stream.set(teng_core::CRC, 0);
    stream.start(1);
    stream.wait_idle();
}

/// The type and the elements of a line of BF16 data.
fn bf16(view: &View) -> (u32, u32, &View) {
    (BF16, view.line_bytes / BF16_BYTES, view)
}

fn check_sizes(inputs: &[Read], output: &View) -> Result<(), String> {
    let size = |view: &View| (view.line_bytes, view.lines());
    if inputs.iter().any(|i| size(&i.view) != size(output)) {
        return Err("the inputs and the output of a vector job have different sizes".into());
    }
    Ok(())
}

pub(super) fn vector_core(stream: &mut Stream, job: &VectorJob) -> Result<(), String> {
    check_sizes(&job.inputs, &job.output.view)?;
    let (op, ports) = match job.op {
        VectorOp::Multiply => (0x4002, 2),
    };
    if job.inputs.len() != ports {
        return Err(format!("{:?} has {ports} inputs", job.op));
    }
    let inputs: Vec<_> = job.inputs.iter().map(|i| bf16(&i.view)).collect();
    run(stream, op, &inputs, Some(bf16(&job.output.view)));
    Ok(())
}

/// Load the table, then calculate the function.
pub(super) fn function_core(stream: &mut Stream, job: &FunctionJob) -> Result<(), String> {
    check_sizes(std::slice::from_ref(&job.input), &job.output.view)?;
    let table = &job.table.view;
    run(stream, LOAD_TABLE, &[(U8, table.line_bytes, table)], None);
    let outside = job.function.outside();
    let [low_slope, high_slope] = outside.slopes;
    for (addr, value) in [
        (teng_core::TABLE_MODE, TABLE_MODE),
        (teng_core::TABLE_FRACTION_BITS, TABLE_FRACTION_BITS),
        (teng_core::TABLE_LOW_SLOPE, low_slope.to_bits()),
        (teng_core::TABLE_HIGH_SLOPE, high_slope.to_bits()),
        (teng_core::TABLE_LOW, outside.low.0.to_bits()),
        (teng_core::TABLE_LOW_VALUE, outside.low.1.to_bits()),
        (teng_core::TABLE_HIGH, outside.high.0.to_bits()),
        (teng_core::TABLE_HIGH_VALUE, outside.high.1.to_bits()),
    ] {
        stream.set(addr, value);
    }
    let input = bf16(&job.input.view);
    run(stream, USE_TABLE, &[input], Some(bf16(&job.output.view)));
    Ok(())
}

/// The table of SiLU, with zeros at its end to keep later constants in whole beats.
pub(super) fn silu_table() -> Vec<u8> {
    let mut table = Function::Silu.table();
    table.resize(TABLE_BYTES.next_multiple_of(BEAT_BYTES) as usize, 0);
    table
}

/// Multiplies SiLU of the first half of each row by the second half.
pub(super) struct SiluGate {
    pub input: Tensor,
    pub rows: Rows,
    /// Elements in a row of the result.
    pub width: u32,
    pub constants: u32,
    /// Start of the table in the constants.
    pub table_at: u32,
    pub keep_output: bool,
    pub output: Option<ArgumentPointers>,
}

impl SiluGate {
    /// Add the jobs to the open segment. Returns the results if later segments use them.
    pub fn lower(&self, kernel: &mut Kernel) -> Result<Option<Tensor>, String> {
        let input = self.input;
        let batch = self.rows.count;
        let row = self.width * BF16_BYTES;
        let bytes = batch * row;
        let mut table = load_constant(kernel, Some(self.constants), self.table_at, &silu_table())?;
        table.view.line_bytes = TABLE_BYTES;
        let gates = kernel.tensor(bytes)?;
        let results = match self.keep_output {
            true => kernel.kept_tensor(bytes)?,
            false => kernel.tensor(bytes)?,
        };
        let part_rows = batch.div_ceil(TENG_UNITS.len() as u32);
        for part in 0..batch.div_ceil(part_rows) {
            let unit = pick(&TENG_UNITS, part);
            let first = part * part_rows;
            let rows = part_rows.min(batch - first);
            let view = |start, stride| View::rows(start + first * stride, row, stride, rows);
            let gate = view(gates.address, row);
            let function = FunctionJob {
                function: Function::Silu,
                table: table.clone(),
                input: read(input, view(input.address, 2 * row)),
                output: write(gates, gate.clone()),
            };
            kernel.push(unit, Job::Function(function));
            let factor = view(input.address + row, 2 * row);
            let multiply = VectorJob {
                op: VectorOp::Multiply,
                inputs: vec![read(gates, gate), read(input, factor)],
                output: write(results, view(results.address, row)),
            };
            kernel.push(unit, Job::Vector(multiply));
        }
        if let Some(output) = self.output {
            let output = place(kernel, SDMA_UNITS[0], output)?;
            let store = Job::Store {
                from: read(results, View::line(results.address, bytes)),
                to: output.address(),
                offset: Some(output.offset.id),
                target: View::line(self.rows.first * row, bytes),
            };
            kernel.push(SDMA_UNITS[0], store);
        }
        Ok(self.keep_output.then_some(results))
    }
}

fn read(tensor: Tensor, view: View) -> Read {
    let tensor = tensor.id;
    Read { tensor, view }
}

fn write(tensor: Tensor, view: View) -> Write {
    let tensor = tensor.id;
    Write { tensor, view }
}
