//! Values of the CONV units: products of activations and weights.

use super::number::{fp8, Float, FP4};
use super::transfer::BEAT;
use crate::timing::unit::Regs;
use crate::{conv_lut_lookup, unpack_conv_weight_lut};
use npu_tinyc::regs::conv_core;

const LOADS_WEIGHTS: u32 = 1;
const BANK_OF_LOAD: u32 = 7;
const BANK_OF_COMPUTE: u32 = 30;
/// The array writes partial sums for this many rows or more.
const PARTIAL_ROWS: usize = 8;
const REG_SCALE: u8 = 0x14;

/// Blocks of input channels times blocks of output channels that the weight memory holds. Each bank
/// has one half.
const WEIGHT_BLOCKS: u32 = 768;
/// Size of the buffer of a bank for the offsets and the scales.
const PARAMS_BUFFER_BYTES: usize = 16 << 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Weights {
    S4,
    Table,
    Bf16,
    Fp4,
    Fp8,
}

/// Types of the activations, weights and scales of a product.
#[derive(Clone, Copy)]
struct Format {
    s8_input: bool,
    weights: Weights,
    /// Weights that one scale is for. None if an output has one scale.
    group: Option<usize>,
    scale: Scale,
    input_block: usize,
    output_block: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scale {
    Fp32,
    Bf16,
    Fp8,
    E8m0,
}

impl Scale {
    fn read(self, bytes: &[u8]) -> Vec<f64> {
        const E8M0_BIAS: i32 = 127;
        match self {
            Self::Fp32 => Float::Fp32.read(bytes).into_iter().map(f64::from).collect(),
            Self::Bf16 => Float::Bf16.read(bytes).into_iter().map(f64::from).collect(),
            Self::Fp8 => bytes.iter().map(|&b| f64::from(fp8(b))).collect(),
            Self::E8m0 => {
                let value = |&b: &u8| 2f64.powi(i32::from(b) - E8M0_BIAS);
                bytes.iter().map(value).collect()
            }
        }
    }
}

/// Fields of the registers that have the types.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Codes {
    input: u32,
    weights: u32,
    group: u32,
    scale: u32,
}

impl Codes {
    fn load_shape(self) -> u32 {
        self.weights << 20 | self.input << 25 | self.group << 28
    }

    fn compute(self, results: u32) -> u32 {
        // Known kernels do not set this bit for these weights. Its function is not known.
        let multiply = u32::from(!matches!(self.weights, 6 | 12 | 15));
        let types = self.input << 16 | self.weights << 19 | self.scale << 27;
        types | results << 24 | multiply << 31
    }

    fn format(self) -> Result<Format, String> {
        let unknown = || {
            let Self {
                input,
                weights,
                group,
                scale,
            } = self;
            format!("CONV types are not known: input {input}, weights {weights}, group {group}, scale {scale}")
        };
        let (weights, input_block, output_block) =
            match (self.input, self.weights, self.group, self.scale) {
                (0, 0, 0 | 4, 0) | (0, 0, 2..=4, 3) => (Weights::S4, 32, 16),
                (6, 8, 1, 0 | 2 | 3) | (6, 8, 2, 3) | (6, 8, 4, 0 | 3) => (Weights::Table, 16, 16),
                (6, 6, 0, 0) => (Weights::Bf16, 16, 8),
                (6, 4, 2, 0 | 3) | (6, 4, 4, 0) | (6, 15, 2, 5) => (Weights::Fp8, 16, 16),
                (6, 12, 2, 5) | (6, 18, 1, 3) => (Weights::Fp4, 32, 16),
                _ => return Err(unknown()),
            };
        let scale = match self.scale {
            0 => Scale::Fp32,
            2 => Scale::Bf16,
            3 => Scale::Fp8,
            5 => Scale::E8m0,
            _ => return Err(unknown()),
        };
        let group = match (self.weights, self.group) {
            (_, 0) => None,
            // Each input block has a scale.
            (15, _) => Some(input_block),
            (_, group) => Some(8 << group),
        };
        Ok(Format {
            s8_input: self.input == 0,
            weights,
            group,
            scale,
            input_block,
            output_block,
        })
    }
}

/// Weights and parameters for one product.
#[derive(Default)]
struct Bank {
    shape: u32,
    values: [u32; 8],
    weights: Vec<u8>,
    params_flags: u32,
    params: Vec<u8>,
}

/// Blocks of input channels and of output channels in the load shape.
fn blocks(shape: u32) -> (u32, u32) {
    ((shape & 0x1fff) + 1, (shape >> 13 & 0xf) + 1)
}

#[derive(Default)]
pub struct Conv {
    banks: [Bank; 2],
}

fn expect(what: &str, value: u32, known: u32) -> Result<(), String> {
    match value == known {
        true => Ok(()),
        false => Err(format!("CONV {what} is {value:#x}, not {known:#x}")),
    }
}

impl Conv {
    pub fn load(&mut self, regs: &Regs, data: Vec<u8>) -> Result<(), String> {
        let flags = regs.get(conv_core::LOAD_FLAGS)?;
        let shape = regs.get(conv_core::LOAD_SHAPE)?;
        if flags & LOADS_WEIGHTS != 0 {
            self.check_space(shape)?;
        }
        let bank = &mut self.banks[(flags >> BANK_OF_LOAD & 1) as usize];
        if flags & LOADS_WEIGHTS == 0 {
            if data.len() > PARAMS_BUFFER_BYTES {
                return Err(format!(
                    "a CONV bank does not hold {} bytes of parameters",
                    data.len()
                ));
            }
            bank.params_flags = flags & !(1 << BANK_OF_LOAD);
            bank.params = data;
            return Ok(());
        }
        expect("weight load", flags & !(1 << BANK_OF_LOAD), 0x101)?;
        bank.shape = shape;
        for (index, value) in (0..).zip(&mut bank.values) {
            *value = regs.get(conv_core::WEIGHT_LUT0 + index)?;
        }
        bank.weights = data;
        Ok(())
    }

    /// The weights of one load can use both halves of the memory if there is no other load.
    fn check_space(&self, shape: u32) -> Result<(), String> {
        let loaded = self.banks.iter().filter(|bank| !bank.weights.is_empty());
        let mut shapes: Vec<_> = loaded.map(|bank| bank.shape).collect();
        let most = match shapes.is_empty() {
            true => WEIGHT_BLOCKS,
            false => WEIGHT_BLOCKS / 2,
        };
        shapes.push(shape);
        for (in_blocks, out_blocks) in shapes.into_iter().map(blocks) {
            if in_blocks * out_blocks > most {
                return Err(format!(
                    "CONV has space for {most} blocks of weights, not {in_blocks} x {out_blocks}"
                ));
            }
        }
        Ok(())
    }

    /// Gives the data for the output stream.
    pub fn compute(&self, regs: &Regs, input: &[u8], sums: &[u8]) -> Result<Vec<u8>, String> {
        let compute = regs.get(conv_core::COMPUTE)?;
        let bank = &self.banks[(compute >> BANK_OF_COMPUTE & 1) as usize];
        let job = Job::new(regs, bank, compute & !(1 << BANK_OF_COMPUTE))?;
        job.run(bank, input, sums)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Results {
    Partial,
    S8,
    Float(Float),
}

struct Job {
    format: Format,
    rows: usize,
    inputs: usize,
    outputs: usize,
    results: Results,
    adds_sums: bool,
}

impl Job {
    /// Read the registers. All of them must have the values of a known job.
    fn new(regs: &Regs, bank: &Bank, compute: u32) -> Result<Self, String> {
        /// The blocks of input channels and of output channels.
        const SIZES: u32 = 0x1_ffff;
        const BATCH: u32 = 12;
        const ROWS_M1: u32 = 0x3ff;
        const ARRAY_ROWS: u32 = 8;
        const NO_SUMS: u32 = 1 << 22;
        const ADD_SUMS: u32 = 1 << 23;
        const PARTIAL: u32 = 1 << 28;
        const S8_OUTPUT: u32 = 0;
        const BF16_OUTPUT: u32 = 4;
        const FP32_OUTPUT: u32 = 6;
        const LOAD_PARAMS: u32 = 0x102;
        const PADDING_OF_S8: u32 = 0x80;
        const INPUT_AND_WEIGHTS: u32 = 5;
        const SUMS: u32 = 2;

        let shape = bank.shape;
        let codes = Codes {
            input: shape >> 25 & 7,
            weights: shape >> 20 & 0x1f,
            group: shape >> 28 & 7,
            scale: bank.params_flags >> 10 & 7,
        };
        let format = codes.format()?;
        expect("load", shape & !SIZES, codes.load_shape())?;
        let (in_blocks, out_blocks) = blocks(shape);
        let load_params = LOAD_PARAMS | codes.scale << 10;
        expect("parameter load", bank.params_flags, load_params)?;

        let batch = regs.get(conv_core::BATCH)?;
        let rows = (batch >> BATCH & ROWS_M1) + 1;
        let batch_field = (rows - 1) << BATCH;
        expect("batch", batch, codes.group << 28 | batch_field)?;
        let array_rows = rows.min(ARRAY_ROWS).next_power_of_two();
        let repeat = (ARRAY_ROWS / array_rows).ilog2();
        let mode = repeat << 30 | (out_blocks - 1) << 26 | (8 * in_blocks - 8);
        expect("mode", regs.get(conv_core::MODE)?, mode)?;
        expect("scale", regs.get(REG_SCALE)?, 1.0f32.to_bits())?;
        expect("CRC", regs.get(conv_core::CRC)?, 0)?;
        let buffer = regs.get(conv_core::BUFFER)? & 0xffff;
        let padding = if format.s8_input { PADDING_OF_S8 } else { 0 };
        expect("buffer", buffer, padding)?;

        let pass = regs.get(conv_core::PASS)?;
        let (partial, adds_sums) = match pass.wrapping_sub(batch_field) {
            NO_SUMS => (false, false),
            ADD_SUMS => (false, true),
            // The output stream adds the sums of a middle pass.
            flags if flags == NO_SUMS | PARTIAL || flags == PARTIAL => (true, false),
            _ => return Err(format!("the CONV pass {pass:#x} is not known")),
        };
        let ports = INPUT_AND_WEIGHTS | if adds_sums { SUMS } else { 0 };
        expect("ports", regs.get(conv_core::PORTS)?, ports)?;
        let code = compute >> 24 & 7;
        expect("computation", compute, codes.compute(code))?;
        let results = match (code, partial) {
            (FP32_OUTPUT, true) => Results::Partial,
            (FP32_OUTPUT, false) => Results::Float(Float::Fp32),
            (BF16_OUTPUT, false) => Results::Float(Float::Bf16),
            (S8_OUTPUT, false) if format.s8_input => Results::S8,
            _ => return Err(format!("the CONV result type {code} is not known")),
        };
        Ok(Self {
            format,
            rows: rows as usize,
            inputs: in_blocks as usize * format.input_block,
            outputs: out_blocks as usize * format.output_block,
            results,
            adds_sums,
        })
    }

    fn run(&self, bank: &Bank, input: &[u8], sums: &[u8]) -> Result<Vec<u8>, String> {
        let input: Vec<f64> = match self.format.s8_input {
            true => input.iter().map(|&b| f64::from(b as i8)).collect(),
            false => Float::Bf16.read(input).into_iter().map(f64::from).collect(),
        };
        if input.len() != self.rows * self.inputs {
            return Err(format!(
                "CONV reads {} activations for {} rows of {}",
                input.len(),
                self.rows,
                self.inputs
            ));
        }
        let (offsets, scales) = bank
            .params
            .split_at_checked(self.outputs * Float::Fp32.bytes())
            .ok_or("CONV has no offsets")?;
        if offsets.iter().any(|&b| b != 0) {
            return Err("offsets of CONV results are not known".into());
        }
        let weights = self.weights(bank, scales)?;
        let output_scales = match self.format.group {
            None => Some(Float::Fp32.read(scales)),
            Some(_) => None,
        };
        if output_scales
            .as_ref()
            .is_some_and(|s| s.len() != self.outputs)
        {
            return Err("CONV does not have one scale for each output".into());
        }
        let sums = Float::Fp32.read(sums);
        if self.adds_sums && sums.len() < self.rows * self.outputs {
            return Err("CONV does not have partial sums for all rows".into());
        }

        let mut out = Vec::new();
        for (row, input) in input.chunks_exact(self.inputs).enumerate() {
            for (output, weights) in weights.chunks_exact(self.inputs).enumerate() {
                // Partial sums have the scale of the output, so each pass multiplies first.
                let mut sum = dot(input, weights);
                if let Some(scales) = &output_scales {
                    sum = f64::from(sum as f32 * scales[output]);
                }
                if self.adds_sums {
                    sum += f64::from(sums[row * self.outputs + output]);
                }
                match self.results {
                    Results::Partial => out.extend((sum as f32).to_le_bytes()),
                    Results::S8 => out.push((sum as f32).round_ties_even() as i8 as u8),
                    Results::Float(float) => float.write(sum, &mut out),
                }
            }
        }
        if self.results == Results::Partial {
            let rows = self.rows.next_multiple_of(PARTIAL_ROWS);
            out.resize(rows * self.outputs * Float::Fp32.bytes(), 0);
        }
        Ok(out)
    }

    /// Weights with their group scales, as rows of `inputs` for each output.
    fn weights(&self, bank: &Bank, scales: &[u8]) -> Result<Vec<f64>, String> {
        let line_inputs = match self.format.weights {
            Weights::Bf16 => BEAT / 2,
            Weights::Fp8 => BEAT,
            Weights::S4 | Weights::Table | Weights::Fp4 => 2 * BEAT,
        };
        let group = self.format.output_block;
        let lines = self.inputs / line_inputs;
        let bytes = self.outputs * lines * BEAT;
        if !self.inputs.is_multiple_of(line_inputs) || bank.weights.len() != bytes {
            return Err(format!(
                "CONV loads {} bytes for {} inputs and {} outputs",
                bank.weights.len(),
                self.inputs,
                self.outputs
            ));
        }
        let table = unpack_conv_weight_lut(&bank.values);
        let scales = Scales::new(self, scales)?;
        let mut out = Vec::with_capacity(self.outputs * self.inputs);
        for output in 0..self.outputs {
            for input in 0..self.inputs {
                let line = output / group * lines + input / line_inputs;
                let line = (line * group + output % group) * BEAT;
                let at = input % line_inputs;
                let code = || bank.weights[line + at / 2] >> (4 * (at % 2)) & 0xf;
                let weight = match self.format.weights {
                    Weights::Bf16 => {
                        let at = line + 2 * at;
                        Float::Bf16.read(&bank.weights[at..at + 2])[0]
                    }
                    Weights::Fp8 => fp8(bank.weights[line + at]),
                    Weights::Table => conv_lut_lookup(&table, code()),
                    Weights::Fp4 => FP4[code() as usize],
                    Weights::S4 => f32::from(((code() << 4) as i8) >> 4),
                };
                let weight = f64::from(weight);
                out.push(weight * scales.get(output, input));
            }
        }
        Ok(out)
    }
}

/// Group scales in the order of the parameters: all outputs for the first input block, then the
/// next input block.
struct Scales {
    /// None if an output has one scale. The job uses it later.
    group: Option<usize>,
    /// Groups that have their scales next to each other for each output.
    joined: usize,
    outputs: usize,
    values: Vec<f64>,
}

impl Scales {
    fn new(job: &Job, bytes: &[u8]) -> Result<Self, String> {
        let outputs = job.outputs;
        let mut scales = Self {
            group: job.format.group,
            joined: 1,
            outputs,
            values: Vec::new(),
        };
        let Some(group) = job.format.group else {
            return Ok(scales);
        };
        scales.joined = (job.format.input_block / group).max(1);
        scales.values = job.format.scale.read(bytes);
        let count = job.inputs / group * outputs;
        if !job.inputs.is_multiple_of(group) || scales.values.len() != count {
            return Err(format!(
                "CONV has {} group scales, not {count}",
                scales.values.len()
            ));
        }
        Ok(scales)
    }

    fn get(&self, output: usize, input: usize) -> f64 {
        let Some(size) = self.group else {
            return 1.0;
        };
        let group = input / size;
        let row = group / self.joined * self.outputs + output;
        self.values[row * self.joined + group % self.joined]
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    const LANES: usize = 16;
    let mut sums = [0.0; LANES];
    for (a, b) in a.chunks_exact(LANES).zip(b.chunks_exact(LANES)) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    sums.iter().sum()
}
