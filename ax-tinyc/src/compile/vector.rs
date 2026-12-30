//! Jobs of the FP part of the TENG units, and the stages that use them.

use super::function::{Function, TABLE_BYTES};
use super::kernel::{FunctionJob, Join, VectorJob, VectorOp, View, BEAT_BYTES};
use super::matmul::FloatType;
use super::stream::Stream;
use crate::regs::teng_core;
use std::ops::Range;

const BF16_BYTES: u32 = 2;
const FP32_BYTES: u32 = 4;

/// Flags of the core: the sum of rows, the FP part, one bit for each input port, and the output
/// port.
const SUM: u32 = 0x3;
const FP: u32 = 0x4;
const IN0: u32 = 0x20;
const OUT: u32 = 0x100;

/// Data types of the ports.
const U8: u32 = 2 << 26;
const BF16: u32 = 5 << 26;
const FP32: u32 = 7 << 26;
/// One FP32 element that the port repeats.
const REPEATED_FP32: u32 = 0xf << 26;

const LOAD_TABLE: u32 = 0x4400;
const USE_TABLE: u32 = 0x4040;
const EXP2: u32 = 0x41c0;
const LOG2: u32 = 0x4240;
/// Multiplies ports 0 and 1 before the function.
const MULTIPLY: u32 = 0x2;
/// Joins the value of the function with port 2.
const JOIN_VALUE: u32 = 0x2010;
/// The vendor compiler uses this value for tables with 24-bit points.
const TABLE_MODE: u32 = 0x3b00;
/// Fraction bits of the table input, and of the output as a negative number.
const TABLE_FRACTION_BITS: u32 = 0xed13;
/// The table has values for fractions of 24 bits.
const FRACTION_MODE: u32 = 0x800;
const EXP2_FRACTION_BITS: u32 = 0x18;
const LOG2_FRACTION_BITS: u32 = 0xe800;

/// Registers that must be 0 for these jobs.
const UNUSED: [Range<u8>; 6] = [
    0xc..0xd,
    0xe..0xf,
    0x10..0x11,
    0x27..0x29,
    0x34..0x39,
    0x4a..0x4b,
];
/// The code of a join. To join the elements of a row, the low bits are their number minus 1.
const REG_JOIN: u8 = 0x2a;
const JOIN_CODE: u32 = 24;
const JOIN_ROW: u32 = 1 << 28;
/// How a sum adds the FP32 elements of a beat. The first two registers depend on the rows.
const REG_SUM_UNUSED: u8 = 0x11;
const REG_SUM_ROWS: u8 = 0x12;
const SUM_ORDER: [(u8, u32); 12] = [
    (0x13, 0),
    (0x14, 0x40),
    (0x15, 0),
    (0x16, 0),
    (0x17, 0x1c3),
    (0x18, 0x1b1),
    (0x19, 0x1a0),
    (0x1a, 0),
    (0x1b, 0),
    (0x1c, 0),
    (0x1d, 0),
    (0x1e, 0),
];

/// Repeats one row of an input for all rows.
const REPEAT_ROW: u32 = 1 << 31;
/// Repeats one BF16 element for all elements of a row.
const REPEAT_BF16: u32 = 0x1a00_0000;
/// Repeats two copies of one FP32 element.
const REPEAT_FP32: u32 = 0x1b00_0000;
/// Elements in one beat.
const BEAT_FP32: u32 = BEAT_BYTES / FP32_BYTES;
const BEAT_BF16: u32 = BEAT_BYTES / BF16_BYTES;

struct PortRegisters {
    beats: u8,
    element: u8,
    elements: u8,
    repeat_row: u8,
    repeat_element: u8,
}

const PORTS: [PortRegisters; 3] = [
    PortRegisters {
        beats: teng_core::IN0_BEATS_M1,
        element: teng_core::IN0_TYPE,
        elements: teng_core::IN0_ELEMENTS_M1,
        repeat_row: 0x8,
        repeat_element: 0xb,
    },
    PortRegisters {
        beats: teng_core::IN1_BEATS_M1,
        element: teng_core::IN1_TYPE,
        elements: teng_core::IN1_ELEMENTS_M1,
        repeat_row: 0x9,
        repeat_element: 0xd,
    },
    PortRegisters {
        beats: teng_core::IN2_BEATS_M1,
        element: teng_core::IN2_TYPE,
        elements: teng_core::IN2_ELEMENTS_M1,
        repeat_row: 0xa,
        repeat_element: 0xf,
    },
];

/// Data at one port of the unit.
#[derive(Clone, Copy)]
struct PortData<'a> {
    element: u32,
    elements: u32,
    /// Rows to make from each element. The input has one beat for each element.
    repeat: Option<u32>,
    view: &'a View,
}

/// Run one job. An input is None if the job does not use its port.
fn run(
    stream: &mut Stream,
    (part, op): (u32, u32),
    inputs: &[Option<PortData>],
    output: Option<PortData>,
) {
    let mut flags = part | output.map_or(0, |_| OUT);
    for (port, input) in inputs.iter().enumerate() {
        flags |= input.map_or(0, |_| IN0 << port);
    }
    stream.set(teng_core::FLAGS, flags);
    for addr in UNUSED.into_iter().flatten() {
        stream.set(addr, 0);
    }
    for (port, registers) in PORTS.iter().enumerate() {
        let data = inputs.get(port).copied().flatten();
        if let Some(data) = data {
            stream.set(registers.beats, data.view.beats() - 1);
        }
        let repeat = data.and_then(|d| Some((d.repeat?, d)));
        let (rows, elements) = repeat.map_or((0, 0), |(rows, data)| {
            // A result with one row does not repeat the row.
            let row = if rows > 1 { REPEAT_ROW | (rows - 1) } else { 0 };
            let kind = match data.element {
                REPEATED_FP32 => REPEAT_FP32,
                _ => REPEAT_BF16,
            };
            (row, kind | (data.elements - 1))
        });
        stream.set(registers.repeat_row, rows);
        stream.set(registers.repeat_element, elements);
        stream.set(registers.element, data.map_or(0, |d| d.element));
        stream.set(registers.elements, data.map_or(0, |d| d.elements - 1));
    }
    if let Some(data) = output {
        stream.set(teng_core::OUT_BEATS_M1, data.view.beats() - 1);
    }
    stream.set(teng_core::OUT_TYPE, output.map_or(0, |d| d.element));
    stream.set(
        teng_core::OUT_ELEMENTS_M1,
        output.map_or(0, |d| d.elements - 1),
    );
    stream.set(teng_core::FP_OP, op);
    stream.set(teng_core::CRC, 0);
    stream.start(1);
    stream.wait_idle();
}

pub(super) fn element_bytes(float: FloatType) -> u32 {
    match float {
        FloatType::Bf16 => BF16_BYTES,
        FloatType::Fp32 => FP32_BYTES,
    }
}

fn data(float: FloatType, view: &View) -> PortData<'_> {
    PortData {
        element: match float {
            FloatType::Bf16 => BF16,
            FloatType::Fp32 => FP32,
        },
        elements: view.line_bytes / element_bytes(float),
        repeat: None,
        view,
    }
}

/// An input that has the size of the output, one element for each row, or one element for all rows.
fn input<'a>(float: FloatType, view: &'a View, output: &PortData) -> Result<PortData<'a>, String> {
    let whole = data(float, view);
    let rows = output.view.lines();
    if (whole.elements, view.lines()) == (output.elements, rows) {
        return Ok(whole);
    }
    let repeat = rows / view.lines();
    if whole.elements != 1 || (view.lines() != 1 && repeat != 1) {
        return Err("an input of a vector job has a different size from the output".into());
    }
    // The unit repeats a value until it has full beats.
    let (element, elements) = match float {
        FloatType::Bf16 => (BF16, output.elements.next_multiple_of(BEAT_BF16)),
        FloatType::Fp32 => {
            let pairs = output.elements.div_ceil(2);
            (REPEATED_FP32, pairs.next_multiple_of(BEAT_FP32))
        }
    };
    Ok(PortData {
        element,
        elements,
        repeat: Some(repeat),
        view,
    })
}

pub(super) fn vector_core(stream: &mut Stream, job: &VectorJob) -> Result<(), String> {
    let op = match job.op {
        VectorOp::Multiply => 0x4002,
        VectorOp::Divide => 0x4008,
        VectorOp::Join(_) | VectorOp::JoinRow(_) => 0x4010,
        VectorOp::MultiplyJoin(_) => 0x4012,
        VectorOp::SquareRoot => 0x40c0,
        VectorOp::Reciprocal => 0x4140,
        VectorOp::SumSquares => 0x4016,
    };
    let ports = job.op.ports();
    if job.inputs.len() != ports.len() {
        return Err(format!("{:?} has {} inputs", job.op, ports.len()));
    }
    let output = data(job.output.0, &job.output.1.view);
    let mut inputs = [None; PORTS.len()];
    for (&port, (float, read)) in ports.iter().zip(&job.inputs) {
        inputs[port] = Some(match job.op.is_reduction() {
            true => data(*float, &read.view),
            false => input(*float, &read.view, &output)?,
        });
    }
    match job.op {
        VectorOp::JoinRow(join) => row_registers(stream, job, join, output.elements)?,
        VectorOp::SumSquares => row_registers(stream, job, Join::Add, output.elements)?,
        VectorOp::Join(join) | VectorOp::MultiplyJoin(join) => {
            stream.set(REG_JOIN, (join as u32) << JOIN_CODE)
        }
        VectorOp::SquareRoot | VectorOp::Reciprocal => {
            stream.set(REG_JOIN, 0);
            for (addr, value) in [
                (teng_core::TABLE_MODE, 0),
                (teng_core::TABLE_FRACTION_BITS, 0),
                (teng_core::TABLE_LOW_SLOPE, 0),
                (teng_core::TABLE_HIGH_SLOPE, 0),
                (teng_core::TABLE_LOW, f32::NEG_INFINITY.to_bits()),
                (teng_core::TABLE_LOW_VALUE, 0),
                (teng_core::TABLE_HIGH, f32::INFINITY.to_bits()),
                (teng_core::TABLE_HIGH_VALUE, 0),
            ] {
                stream.set(addr, value);
            }
        }
        VectorOp::Multiply | VectorOp::Divide => stream.set(REG_JOIN, 0),
    }
    let part = if job.op.is_reduction() { FP | SUM } else { FP };
    run(stream, (part, op), &inputs, Some(output));
    Ok(())
}

fn row_registers(
    stream: &mut Stream,
    job: &VectorJob,
    join: Join,
    rows: u32,
) -> Result<(), String> {
    let mut floats = job.inputs.iter().map(|(float, _)| *float);
    if !floats.all(|float| float == FloatType::Fp32) || rows > BEAT_FP32 {
        return Err(format!(
            "a sum has fp32 inputs and {BEAT_FP32} rows or less"
        ));
    }
    let (_, first) = job.inputs.first().ok_or("a sum needs an input")?;
    let elements = first.view.beats() * BEAT_FP32 / rows;
    let mode = JOIN_ROW | (join as u32) << JOIN_CODE;
    stream.set(REG_JOIN, mode | (elements - 1));
    stream.set(REG_SUM_UNUSED, BEAT_FP32 - rows);
    stream.set(REG_SUM_ROWS, rows);
    for (addr, value) in SUM_ORDER {
        stream.set(addr, value);
    }
    Ok(())
}

/// Load the table, then calculate the function.
pub(super) fn function_core(stream: &mut Stream, job: &FunctionJob) -> Result<(), String> {
    let output = data(job.output.0, &job.output.1.view);
    let mut inputs = [None; PORTS.len()];
    for (port, (float, read)) in job.inputs() {
        inputs[port] = Some(input(*float, &read.view, &output)?);
    }
    let (op, mode, fraction_bits) = match job.function {
        Function::Silu | Function::Sigmoid => (USE_TABLE, TABLE_MODE, TABLE_FRACTION_BITS),
        Function::Exp2 => (EXP2, FRACTION_MODE, EXP2_FRACTION_BITS),
        Function::Log2 => (LOG2, FRACTION_MODE, LOG2_FRACTION_BITS),
    };
    let op = op | job.factor.as_ref().map_or(0, |_| MULTIPLY);
    let op = op | job.bound.as_ref().map_or(0, |_| JOIN_VALUE);
    let table = PortData {
        element: U8,
        elements: job.table.view.line_bytes,
        repeat: None,
        view: &job.table.view,
    };
    run(stream, (FP, LOAD_TABLE), &[Some(table)], None);
    let outside = job.function.outside();
    let [low_slope, high_slope] = outside.slopes;
    for (addr, value) in [
        (teng_core::TABLE_MODE, mode),
        (teng_core::TABLE_FRACTION_BITS, fraction_bits),
        (teng_core::TABLE_LOW_SLOPE, low_slope.to_bits()),
        (teng_core::TABLE_HIGH_SLOPE, high_slope.to_bits()),
        (teng_core::TABLE_LOW, outside.low.0.to_bits()),
        (teng_core::TABLE_LOW_VALUE, outside.low.1.to_bits()),
        (teng_core::TABLE_HIGH, outside.high.0.to_bits()),
        (teng_core::TABLE_HIGH_VALUE, outside.high.1.to_bits()),
    ] {
        stream.set(addr, value);
    }
    if let Some((join, _)) = job.bound {
        stream.set(REG_JOIN, (join as u32) << JOIN_CODE);
    }
    run(stream, (FP, op), &inputs, Some(output));
    Ok(())
}

/// The table of a function, with zeros at its end to keep later constants in whole beats.
pub(super) fn function_table(function: Function) -> Vec<u8> {
    let mut table = function.table();
    table.resize(TABLE_BYTES.next_multiple_of(BEAT_BYTES) as usize, 0);
    table
}
