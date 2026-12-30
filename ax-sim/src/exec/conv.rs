//! Values of the CONV units: products of activations and weights.

use super::number::{fp8, Float, FP4};
use super::transfer::BEAT;
use crate::timing::unit::Regs;
use crate::{conv_lut_lookup, unpack_conv_weight_lut};
use ax_tinyc::regs::conv_core;

const LOADS_WEIGHTS: u32 = 1;
const BANK_OF_LOAD: u32 = 7;
const BANK_OF_COMPUTE: u32 = 30;
/// Bytes of the offsets before the scales.
const OFFSET_BYTES: usize = 512;
/// The array writes partial sums for this many rows or more.
const PARTIAL_ROWS: usize = 8;
const REG_SCALE: u8 = 0x14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    S8,
    Group128,
    Group16,
    Bf16,
    Nvfp4,
}

/// The register values of a format, without the sizes, the bank and the result type.
struct Fields {
    format: Format,
    load_shape: u32,
    load_params: u32,
    batch: u32,
    compute: u32,
    partial: u32,
    buffer: u32,
    input_block: usize,
    output_block: usize,
}

const FORMATS: [Fields; 5] = [
    Fields {
        format: Format::S8,
        load_shape: 0,
        load_params: 0x102,
        batch: 0,
        compute: 0x8000_0000,
        partial: 0x8600_0000,
        buffer: 0x80,
        input_block: 32,
        output_block: 16,
    },
    Fields {
        format: Format::Group128,
        load_shape: 0x4c80_0000,
        load_params: 0x102,
        batch: 0x4000_0000,
        compute: 0x8446_0000,
        partial: 0x8646_0000,
        buffer: 0,
        input_block: 16,
        output_block: 16,
    },
    Fields {
        format: Format::Group16,
        load_shape: 0x1c80_0000,
        load_params: 0xd02,
        batch: 0x1000_0000,
        compute: 0x9c46_0000,
        partial: 0x9e46_0000,
        buffer: 0,
        input_block: 16,
        output_block: 16,
    },
    Fields {
        format: Format::Bf16,
        load_shape: 0x0c60_0000,
        load_params: 0x102,
        batch: 0,
        compute: 0x0436_0000,
        partial: 0x0636_0000,
        buffer: 0,
        input_block: 16,
        output_block: 8,
    },
    Fields {
        format: Format::Nvfp4,
        load_shape: 0x1d20_0000,
        load_params: 0xd02,
        batch: 0x1000_0000,
        compute: 0x9c96_0000,
        partial: 0x9e96_0000,
        buffer: 0,
        input_block: 32,
        output_block: 16,
    },
];

/// Weights and parameters for one product.
#[derive(Default)]
struct Bank {
    shape: u32,
    values: [u32; 8],
    weights: Vec<u8>,
    params_flags: u32,
    params: Vec<u8>,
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
        let bank = &mut self.banks[(flags >> BANK_OF_LOAD & 1) as usize];
        if flags & LOADS_WEIGHTS == 0 {
            bank.params_flags = flags & !(1 << BANK_OF_LOAD);
            bank.params = data;
            return Ok(());
        }
        expect("weight load", flags & !(1 << BANK_OF_LOAD), 0x101)?;
        bank.shape = regs.get(conv_core::LOAD_SHAPE)?;
        for (index, value) in (0..).zip(&mut bank.values) {
            *value = regs.get(conv_core::WEIGHT_LUT0 + index)?;
        }
        bank.weights = data;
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
        const FP32_OUTPUT: u32 = 0x0200_0000;
        const INPUT_AND_WEIGHTS: u32 = 5;
        const SUMS: u32 = 2;

        let shape = bank.shape;
        let fields = FORMATS.iter().find(|f| f.load_shape == shape & !SIZES);
        let fields = fields.ok_or_else(|| format!("the CONV load {shape:#x} is not known"))?;
        let in_blocks = (shape & 0x1fff) + 1;
        let out_blocks = (shape >> 13 & 0xf) + 1;
        expect("parameter load", bank.params_flags, fields.load_params)?;

        let batch = regs.get(conv_core::BATCH)?;
        let rows = (batch >> BATCH & ROWS_M1) + 1;
        let batch_field = (rows - 1) << BATCH;
        expect("batch", batch, fields.batch | batch_field)?;
        let array_rows = rows.min(ARRAY_ROWS).next_power_of_two();
        let repeat = (ARRAY_ROWS / array_rows).ilog2();
        let mode = repeat << 30 | (out_blocks - 1) << 26 | (8 * in_blocks - 8);
        expect("mode", regs.get(conv_core::MODE)?, mode)?;
        expect("scale", regs.get(REG_SCALE)?, 1.0f32.to_bits())?;
        expect("CRC", regs.get(conv_core::CRC)?, 0)?;
        let buffer = regs.get(conv_core::BUFFER)? & 0xffff;
        expect("buffer", buffer, fields.buffer)?;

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
        let results = if partial {
            expect("computation", compute, fields.partial)?;
            Results::Partial
        } else if fields.format == Format::S8 {
            expect("computation", compute, fields.compute)?;
            Results::S8
        } else {
            expect("computation", compute & !FP32_OUTPUT, fields.compute)?;
            Results::Float(match compute & FP32_OUTPUT {
                0 => Float::Bf16,
                _ => Float::Fp32,
            })
        };
        Ok(Self {
            format: fields.format,
            rows: rows as usize,
            inputs: in_blocks as usize * fields.input_block,
            outputs: out_blocks as usize * fields.output_block,
            results,
            adds_sums,
        })
    }

    fn run(&self, bank: &Bank, input: &[u8], sums: &[u8]) -> Result<Vec<u8>, String> {
        let input: Vec<f64> = match self.format {
            Format::S8 => input.iter().map(|&b| f64::from(b as i8)).collect(),
            _ => Float::Bf16.read(input).into_iter().map(f64::from).collect(),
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
            .split_at_checked(OFFSET_BYTES)
            .ok_or("CONV has no offsets")?;
        if offsets.iter().any(|&b| b != 0) {
            return Err("offsets of CONV results are not known".into());
        }
        let weights = self.weights(bank, scales)?;
        let output_scales = match self.format {
            Format::S8 | Format::Bf16 => Some(Float::Fp32.read(scales)),
            Format::Group128 | Format::Group16 | Format::Nvfp4 => None,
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
        const LINE_INPUTS: usize = 2 * BEAT;
        const WIDE_LINE_INPUTS: usize = BEAT / 2;
        let (line_inputs, group) = match self.format {
            Format::Bf16 => (WIDE_LINE_INPUTS, 8),
            _ => (LINE_INPUTS, 16),
        };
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
        let s4 = |code: u8| f64::from(((code << 4) as i8) >> 4);
        let table = unpack_conv_weight_lut(&bank.values);
        let scales = Scales::new(self, scales)?;
        let mut out = Vec::with_capacity(self.outputs * self.inputs);
        for output in 0..self.outputs {
            for input in 0..self.inputs {
                let line = output / group * lines + input / line_inputs;
                let line = (line * group + output % group) * BEAT;
                let at = input % line_inputs;
                let weight = if self.format == Format::Bf16 {
                    let at = line + 2 * at;
                    f64::from(Float::Bf16.read(&bank.weights[at..at + 2])[0])
                } else {
                    let code = bank.weights[line + at / 2] >> (4 * (at % 2)) & 0xf;
                    match self.format {
                        Format::Group128 | Format::Group16 => {
                            f64::from(conv_lut_lookup(&table, code))
                        }
                        Format::Nvfp4 => f64::from(FP4[code as usize]),
                        Format::S8 | Format::Bf16 => s4(code),
                    }
                };
                out.push(weight * scales.get(output, input));
            }
        }
        Ok(out)
    }
}

/// Group scales in the order of the parameters.
enum Scales {
    None,
    /// The scales of all outputs for a group, then the next group.
    Groups {
        group: usize,
        outputs: usize,
        values: Vec<f32>,
    },
    /// A beat has the scales of two groups for 16 outputs.
    Nvfp4 {
        outputs: usize,
        values: Vec<f32>,
    },
}

impl Scales {
    fn new(job: &Job, bytes: &[u8]) -> Result<Self, String> {
        let outputs = job.outputs;
        let (scales, count) = match job.format {
            Format::S8 | Format::Bf16 => return Ok(Self::None),
            Format::Group128 | Format::Group16 => {
                let (group, values) = match job.format {
                    Format::Group128 => (128, Float::Fp32.read(bytes)),
                    _ => (16, bytes.iter().map(|&b| fp8(b)).collect()),
                };
                let scales = Self::Groups {
                    group,
                    outputs,
                    values,
                };
                (scales, job.inputs / group)
            }
            Format::Nvfp4 => {
                let values = bytes.iter().map(|&b| fp8(b)).collect();
                (Self::Nvfp4 { outputs, values }, job.inputs / 16)
            }
        };
        let (Self::Groups { values, .. } | Self::Nvfp4 { values, .. }) = &scales else {
            return Ok(scales);
        };
        if values.len() != count * outputs {
            return Err(format!(
                "CONV has {} group scales, not {}",
                values.len(),
                count * outputs
            ));
        }
        Ok(scales)
    }

    fn get(&self, output: usize, input: usize) -> f64 {
        match self {
            Self::None => 1.0,
            Self::Groups {
                group,
                outputs,
                values,
            } => f64::from(values[input / group * outputs + output]),
            Self::Nvfp4 { outputs, values } => {
                let group = input / 16;
                let beat = group / 2 * (outputs / 16) + output / 16;
                f64::from(values[beat * BEAT + group % 2 * 16 + output % 16])
            }
        }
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
