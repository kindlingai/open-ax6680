//! Values of the TENG units: table lookups and arithmetic on vectors.

use super::approx;
use super::number::Float;
use super::transfer::BEAT;
use crate::timing::unit::Regs;
use npu_tinyc::regs::teng_core;

const PORTS: usize = 3;
const LOOKUP: u32 = 0x8;
const FP: u32 = 0x4;
const SUM: u32 = 0x3;
const OUT: u32 = 0x100;
/// The code of a join, and the number of the elements that a job joins in a row.
const REG_JOIN: u8 = 0x2a;
const JOIN_CODE: u32 = 24;

/// The last tables that a unit loaded.
#[derive(Default)]
pub struct Teng {
    lookup: Vec<u8>,
    function: Vec<u8>,
}

fn unknown(what: &str, value: u32) -> String {
    format!("the TENG {what} {value:#x} is not known")
}

impl Teng {
    /// Gives the data for the output stream.
    pub fn run(&mut self, regs: &Regs, inputs: &[Vec<u8>; PORTS]) -> Result<Vec<u8>, String> {
        let flags = regs.get(teng_core::FLAGS)?;
        let has_output = flags & OUT != 0;
        if regs.get(teng_core::CRC)? != 0 {
            return Err("a CRC of TENG data is not known".into());
        }
        match flags & 0x1f {
            LOOKUP => self.look_up(regs, &inputs[0], has_output),
            FP => self.arithmetic(regs, inputs, has_output),
            part if part == FP | SUM => join_rows(regs, &inputs[0]),
            part => Err(unknown("part", part)),
        }
    }

    fn look_up(&mut self, regs: &Regs, input: &[u8], has_output: bool) -> Result<Vec<u8>, String> {
        const LOAD_TABLE: u32 = 0x22_0000;
        const LOOK_UP: u32 = 0x24_0000;
        const REG_ENTRY_MODE: u8 = 0x3f;
        const ENTRY_16_BITS: u32 = 0x2000_0000;
        const ENTRIES: usize = 256;
        let elements = regs.count(teng_core::LUT_LEN_M1)? as usize;
        match (regs.get(teng_core::LUT_MODE)?, has_output) {
            (LOAD_TABLE, false) if elements == ENTRIES && input.len() == 2 * ENTRIES => {
                self.lookup = input.to_vec();
                Ok(Vec::new())
            }
            (LOOK_UP, true) => {
                let mode = regs.get(REG_ENTRY_MODE)?;
                if mode != ENTRY_16_BITS {
                    return Err(unknown("entry mode", mode));
                }
                if self.lookup.is_empty() {
                    return Err("a TENG lookup starts before the load of its table".into());
                }
                let mut out = Vec::with_capacity(2 * input.len());
                for row in input.chunks(elements.next_multiple_of(BEAT)) {
                    let codes = row.get(..elements).ok_or("TENG has too few codes")?;
                    for &code in codes {
                        let at = 2 * usize::from(code);
                        out.extend_from_slice(&self.lookup[at..at + 2]);
                    }
                    out.resize(out.len().next_multiple_of(BEAT), 0);
                }
                Ok(out)
            }
            (mode, _) => Err(unknown("lookup mode", mode)),
        }
    }

    fn arithmetic(
        &mut self,
        regs: &Regs,
        inputs: &[Vec<u8>; PORTS],
        has_output: bool,
    ) -> Result<Vec<u8>, String> {
        const LOAD_TABLE: u32 = 0x4400;
        let op = regs.get(teng_core::FP_OP)?;
        if op == LOAD_TABLE && !has_output {
            let bytes = regs.count(teng_core::IN0_ELEMENTS_M1)? as usize;
            let table = inputs[0]
                .get(..bytes)
                .ok_or("the TENG table is too short")?;
            self.function = table.to_vec();
            return Ok(Vec::new());
        }
        let float = float(regs.get(teng_core::OUT_TYPE)?)?;
        let elements = regs.count(teng_core::OUT_ELEMENTS_M1)? as usize;
        let row = (elements * float.bytes()).next_multiple_of(BEAT);
        let rows = regs.count(teng_core::OUT_BEATS_M1)? as usize * BEAT / row;
        let op = Op::new(op, regs, &self.function)?;
        let mut ports = Vec::new();
        for (port, data) in inputs.iter().enumerate() {
            ports.push(match op.uses(port) {
                true => port_values(regs, port, data, (rows, elements))?,
                false if data.is_empty() => Vec::new(),
                false => return Err(format!("TENG does not use port {port} for this job")),
            });
        }
        let mut out = Vec::with_capacity(rows * row);
        for start in (0..rows * elements).step_by(elements) {
            for at in start..start + elements {
                let value = |port: usize| ports[port].get(at).copied().unwrap_or(0.0);
                let result = op.value([value(0), value(1), value(2)].map(input_value))?;
                float.write(unit_value(result).into(), &mut out);
            }
            out.resize(out.len().next_multiple_of(BEAT), 0);
        }
        Ok(out)
    }
}

fn float(element: u32) -> Result<Float, String> {
    const BF16: u32 = 5 << 26;
    const FP32: u32 = 7 << 26;
    match element {
        BF16 => Ok(Float::Bf16),
        FP32 => Ok(Float::Fp32),
        _ => Err(unknown("data type", element)),
    }
}

/// The value that the unit uses for an input. A NaN is an infinity with the same sign.
fn input_value(value: f32) -> f32 {
    if value.is_nan() {
        f32::INFINITY.copysign(value)
    } else {
        unit_value(value)
    }
}

/// The value that the unit gives. It has no NaN and no subnormal values.
fn unit_value(value: f32) -> f32 {
    if value.is_nan() {
        f32::INFINITY
    } else if value.is_subnormal() {
        0.0f32.copysign(value)
    } else {
        value
    }
}

/// How the unit makes one value from two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Join {
    Add,
    Subtract,
    Minimum,
    Maximum,
}

impl Join {
    fn new(code: u32) -> Result<Self, String> {
        match code {
            0 => Ok(Self::Add),
            1 => Ok(Self::Subtract),
            2 => Ok(Self::Minimum),
            3 => Ok(Self::Maximum),
            _ => Err(unknown("join", code)),
        }
    }

    fn values(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Add => a + b,
            Self::Subtract => a - b,
            // The host decides the sign of f64::min(-0.0, 0.0). Use -0 < +0 on all hosts.
            Self::Minimum if a == b => {
                if a.is_sign_negative() {
                    a
                } else {
                    b
                }
            }
            Self::Maximum if a == b => {
                if a.is_sign_negative() {
                    b
                } else {
                    a
                }
            }
            Self::Minimum => a.min(b),
            Self::Maximum => a.max(b),
        }
    }
}

/// The values of a port, for each position of the output.
fn port_values(
    regs: &Regs,
    port: usize,
    data: &[u8],
    (rows, elements): (usize, usize),
) -> Result<Vec<f32>, String> {
    const REPEATED_FP32: u32 = 0xf << 26;
    const REPEAT_ROW: u32 = 1 << 31;
    const REPEAT_BF16: u32 = 0x1a00_0000;
    const REPEAT_FP32: u32 = 0x1b00_0000;
    const REPEAT_KIND: u32 = 0xff00_0000;
    let port = port as u8;
    let element = regs.get(teng_core::IN0_TYPE + 2 * port)?;
    let repeat = regs.get(0xb + 2 * port)?;
    let repeat_row = regs.get(0x8 + port)?;
    let mut out = Vec::with_capacity(rows * elements);
    if repeat == 0 && repeat_row == 0 {
        let float = float(element)?;
        let count = regs.count(teng_core::IN0_ELEMENTS_M1 + 2 * port)? as usize;
        let bytes = elements * float.bytes();
        if count != elements || data.len() != rows * bytes.next_multiple_of(BEAT) {
            return Err(format!(
                "TENG port {port} has a different size from the output"
            ));
        }
        for row in data.chunks_exact(bytes.next_multiple_of(BEAT)) {
            out.extend(float.read(&row[..bytes]));
        }
        return Ok(out);
    }
    let float = match (repeat & REPEAT_KIND, element) {
        (REPEAT_BF16, _) => float(element)?,
        (REPEAT_FP32, REPEATED_FP32) => Float::Fp32,
        _ => return Err(unknown("repeat mode", repeat)),
    };
    let count = (repeat & !REPEAT_KIND) as usize + 1;
    let bytes = count * float.bytes();
    // The unit completes one beat, but not the last one of many.
    if bytes > BEAT && !bytes.is_multiple_of(BEAT) {
        return Err(format!(
            "TENG port {port} repeats a value {count} times, which is not full beats"
        ));
    }
    let times = match repeat_row {
        0 => 1,
        _ => (repeat_row & !REPEAT_ROW) as usize + 1,
    };
    if data.len() / BEAT * times != rows {
        return Err(format!("TENG port {port} does not repeat for all rows"));
    }
    for beat in data.chunks_exact(BEAT) {
        let value = float.read(&beat[..float.bytes()])[0];
        out.resize(out.len() + times * elements, value);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Function {
    Table,
    Exp2,
    Log2,
}

/// An operation on the values at one position of the ports.
enum Op<'a> {
    /// The product of ports 0 and 1, or port 0, then port 2.
    Arithmetic {
        multiply: bool,
        join: Option<Join>,
    },
    Divide,
    SquareRoot,
    Reciprocal,
    Function {
        function: Function,
        multiply: bool,
        /// Joins the value of the function with port 2.
        join: Option<Join>,
        table: Table<'a>,
    },
}

impl<'a> Op<'a> {
    fn new(op: u32, regs: &Regs, table: &'a [u8]) -> Result<Self, String> {
        const MULTIPLY: u32 = 0x2;
        const JOIN: u32 = 0x10;
        const JOIN_VALUE: u32 = 0x2010;
        let multiply = op & MULTIPLY != 0;
        let join = match op & JOIN {
            0 => None,
            _ => Some(Join::new(regs.get(REG_JOIN)? >> JOIN_CODE)?),
        };
        let mut kind = op & !MULTIPLY;
        if kind & JOIN_VALUE == JOIN_VALUE {
            kind &= !JOIN_VALUE;
        }
        let function = match kind {
            0x4000 if multiply => return Ok(Self::Arithmetic { multiply, join }),
            0x4010 => return Ok(Self::Arithmetic { multiply, join }),
            0x4008 if !multiply => return Ok(Self::Divide),
            0x40c0 if !multiply => return Ok(Self::SquareRoot),
            0x4140 if !multiply => return Ok(Self::Reciprocal),
            0x4040 => Function::Table,
            0x41c0 => Function::Exp2,
            0x4240 => Function::Log2,
            _ => return Err(unknown("operation", op)),
        };
        Ok(Self::Function {
            function,
            multiply,
            join,
            table: Table::new(function, regs, table)?,
        })
    }

    fn uses(&self, port: usize) -> bool {
        let (second, third) = match *self {
            Self::Divide => (true, false),
            Self::SquareRoot | Self::Reciprocal => (false, false),
            Self::Arithmetic { multiply, join } | Self::Function { multiply, join, .. } => {
                (multiply, join.is_some())
            }
        };
        [true, second, third][port]
    }

    fn value(&self, [a, b, c]: [f32; PORTS]) -> Result<f32, String> {
        Ok(match self {
            Self::Arithmetic { multiply, join } => {
                let factor = if *multiply { b } else { 1.0 };
                // The unit rounds the product before the sum.
                match join {
                    None => a * factor,
                    Some(join) => join.values(unit_value(a * factor).into(), c.into()) as f32,
                }
            }
            Self::Divide => a / b,
            Self::SquareRoot => f32::from_bits(approx::square_root(a.to_bits())),
            Self::Reciprocal => f32::from_bits(approx::reciprocal(a.to_bits())),
            Self::Function {
                function,
                multiply,
                join,
                table,
            } => {
                let x = if *multiply { a * b } else { a };
                let value = unit_value(table.function(*function, x)?);
                join.map_or(value, |join| join.values(value.into(), c.into()) as f32)
            }
        })
    }
}

/// A function between points. `npu_tinyc::compile` makes the tables.
struct Table<'a> {
    data: &'a [u8],
    slopes: [f32; 2],
    low: (f32, f32),
    high: (f32, f32),
}

impl<'a> Table<'a> {
    const SEGMENTS: usize = 16;
    const POINTS: usize = 32;
    const FRACTION_BITS: u32 = 24;

    fn new(function: Function, regs: &Regs, data: &'a [u8]) -> Result<Self, String> {
        let mode = regs.get(teng_core::TABLE_MODE)?;
        let bits = regs.get(teng_core::TABLE_FRACTION_BITS)?;
        let known = match function {
            Function::Table => (0x3b00, 0xed13),
            Function::Exp2 => (0x800, 0x18),
            Function::Log2 => (0x800, 0xe800),
        };
        if (mode, bits) != known {
            return Err(unknown("table mode", mode));
        }
        let points = Self::SEGMENTS * (Self::POINTS + 1);
        if data.len() != 8 * Self::SEGMENTS + 3 * points {
            return Err("a TENG function starts before the load of its table".into());
        }
        let real = |register| regs.get(register).map(f32::from_bits);
        Ok(Self {
            data,
            slopes: [
                real(teng_core::TABLE_LOW_SLOPE)?,
                real(teng_core::TABLE_HIGH_SLOPE)?,
            ],
            low: (
                real(teng_core::TABLE_LOW)?,
                real(teng_core::TABLE_LOW_VALUE)?,
            ),
            high: (
                real(teng_core::TABLE_HIGH)?,
                real(teng_core::TABLE_HIGH_VALUE)?,
            ),
        })
    }

    fn word(&self, at: usize) -> u32 {
        u32::from_le_bytes(self.data[at..at + 4].try_into().expect("4 bytes"))
    }

    fn point(&self, index: usize) -> f64 {
        let at = 8 * Self::SEGMENTS + 3 * index;
        let bytes = &self.data[at..at + 3];
        f64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]))
    }

    /// Interpolate between the points next to a 24-bit input. The result is an integer too.
    fn interpolate(&self, x: u32) -> f64 {
        const RATE_BITS: u32 = 32;
        let next = (0..Self::SEGMENTS).position(|s| self.word(4 * s) > x);
        let segment = next.map_or(Self::SEGMENTS, |n| n).saturating_sub(1);
        let offset = u64::from(x.saturating_sub(self.word(4 * segment)));
        let at = offset * u64::from(self.word(4 * (Self::SEGMENTS + segment)));
        let index = ((at >> RATE_BITS) as usize).min(Self::POINTS - 1);
        let part = f64::from(at as u32) / (1u64 << RATE_BITS) as f64;
        let low = self.point(segment * Self::POINTS + index);
        let high = match index + 1 {
            Self::POINTS => self.point(Self::SEGMENTS * Self::POINTS + segment),
            next => self.point(segment * Self::POINTS + next),
        };
        (low + (high - low) * part).round_ties_even()
    }

    fn function(&self, function: Function, x: f32) -> Result<f32, String> {
        const ONE: f64 = (1u64 << Table::FRACTION_BITS) as f64;
        if x.is_nan() {
            return Ok(x);
        }
        match function {
            Function::Table => {
                const ZERO: f64 = (1 << 23) as f64;
                const UNIT: f64 = (1 << 19) as f64;
                if x < self.low.0 {
                    return Ok(self.low.1 + self.slopes[0] * (x - self.low.0));
                }
                if x >= self.high.0 {
                    return Ok(self.high.1 + self.slopes[1] * (x - self.high.0));
                }
                let fixed = (ZERO + f64::from(x) * UNIT).round_ties_even();
                Ok(((self.interpolate(fixed as u32) - ZERO) / UNIT) as f32)
            }
            Function::Exp2 => {
                let whole = x.floor();
                let fraction = f64::from(x - whole) * ONE;
                let value = 1.0 + self.interpolate(fraction as u32) / ONE;
                Ok((value * f64::from(whole).exp2()) as f32)
            }
            Function::Log2 => {
                if !x.is_normal() || x < 0.0 {
                    return Err(format!("the TENG logarithm of {x} is not known"));
                }
                const MANTISSA_BITS: u32 = 23;
                let exponent = (x.to_bits() >> MANTISSA_BITS) as i32 - 127;
                let mantissa = x.to_bits() & ((1 << MANTISSA_BITS) - 1);
                let value = self.interpolate(mantissa << 1) / ONE;
                Ok((f64::from(exponent) + value) as f32)
            }
        }
    }
}

/// Joins all elements of each row, or their squares. The input has one beat of each row before the
/// next beat of the first row.
fn join_rows(regs: &Regs, input: &[u8]) -> Result<Vec<u8>, String> {
    const REG_SUM_ROWS: u8 = 0x12;
    const ROW: u32 = 1 << 28;
    const ELEMENTS: u32 = (1 << JOIN_CODE) - 1;
    const BEAT_ELEMENTS: usize = BEAT / 4;
    let squares = match regs.get(teng_core::FP_OP)? {
        0x4010 => false,
        0x4016 => true,
        op => return Err(unknown("sum", op)),
    };
    if float(regs.get(teng_core::IN0_TYPE)?)? != Float::Fp32 {
        return Err("a TENG sum of values that are not fp32 is not known".into());
    }
    let mode = regs.get(REG_JOIN)?;
    if mode & ROW == 0 {
        return Err(unknown("sum mode", mode));
    }
    let join = Join::new((mode & !ROW) >> JOIN_CODE)?;
    let rows = regs.get(REG_SUM_ROWS)? as usize;
    let elements = (mode & ELEMENTS) as usize + 1;
    if input.len() != rows * elements * 4 || !(1..=BEAT_ELEMENTS).contains(&rows) {
        return Err(format!("TENG adds {rows} rows of {elements} elements"));
    }
    // Each row has a sum of every fourth element.
    const LANES: usize = 4;
    // One zero in a row of zeros with the other sign does not change the result.
    let keeps = matches!(join, Join::Minimum | Join::Maximum);
    let values = |a: f32, b: f32| match keeps && a == b {
        true => a,
        false => unit_value(join.values(a.into(), b.into()) as f32),
    };
    let mut sums = vec![[None; LANES]; rows];
    for (index, beat) in input.chunks_exact(BEAT).enumerate() {
        for (i, value) in Float::Fp32.read(beat).into_iter().enumerate() {
            let value = input_value(value);
            let value = if squares {
                unit_value(value * value)
            } else {
                value
            };
            let sum = &mut sums[index % rows][i % LANES];
            *sum = Some(sum.map_or(value, |sum| values(sum, value)));
        }
    }
    let float = float(regs.get(teng_core::OUT_TYPE)?)?;
    let mut out = Vec::new();
    for lanes in sums {
        let [a, b, c, d] = lanes.map(|sum| sum.expect("a row has a beat or more"));
        float.write(values(values(a, c), values(b, d)).into(), &mut out);
    }
    out.resize(BEAT, 0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::Join;

    #[test]
    fn zero_ties_have_one_order() {
        for (a, b) in [(0.0, -0.0), (-0.0, 0.0)] {
            assert!(Join::Minimum.values(a, b).is_sign_negative());
            assert!(Join::Maximum.values(a, b).is_sign_positive());
        }
    }
}
