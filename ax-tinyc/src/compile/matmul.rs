//! Lowers `out[batch, outputs] = a[batch, inputs] * w[outputs, inputs]` with S8 activations
//! and S4 weights to the jobs of each core.

use super::container::{Argument, ArgumentPointers, ElementType, Signature};
use super::kernel::{ConvJob, DramAddress, Job, Kernel, Loop, Pass, Read, Tensor, View, Write};
use crate::axmodel::crc32_mpeg2;
use crate::isa::EuId;

/// Product of S8 activations and S4 weights with S8 results.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatMulW4A8 {
    pub cores: u32,
    pub batch: u32,
    pub inputs: u32,
    pub outputs: u32,
    /// Activation scale times weight scale, divided by output scale.
    pub scale: f32,
}

/// Output channels of one CONV product. The array computes them together.
const JOB_OUTPUTS: u32 = 128;
/// Output channels that one store writes: the results of two CONV units.
const TILE_OUTPUTS: u32 = 2 * JOB_OUTPUTS;
/// Input channels that one CONV weight bank holds.
const BANK_INPUTS: u32 = 1536;
/// Input channels of one weight line.
const LINE_INPUTS: u32 = 64;
/// The CONV registers are known for passes of this many input channels or more.
const MIN_PASS_INPUTS: u32 = 512;
/// The array writes the partial sums of this many rows or more.
const MIN_PARTIAL_ROWS: u32 = 8;
/// Partial sum tensors for each CONV unit: one in use, and one for the next outputs.
const PARTIALS_PER_UNIT: u32 = 2;

const CONV_UNITS: [EuId; 4] = [EuId::Conv3, EuId::Conv2, EuId::Conv1, EuId::Conv0];
const SDMA_UNITS: [EuId; 2] = [EuId::Sdma1, EuId::Sdma0];

impl MatMulW4A8 {
    fn check(&self) -> Result<(), String> {
        // The container format is known for these two only.
        if self.cores != 1 && self.cores != 4 {
            return Err(format!(
                "{} cores are not supported: use 1 or 4",
                self.cores
            ));
        }
        if self.inputs < MIN_PASS_INPUTS || !self.inputs.is_multiple_of(LINE_INPUTS) {
            return Err(format!(
                "inputs must be a multiple of {LINE_INPUTS}, and {MIN_PASS_INPUTS} or more"
            ));
        }
        let step = TILE_OUTPUTS * self.cores;
        if self.outputs == 0 || !self.outputs.is_multiple_of(step) {
            return Err(format!("outputs must be a multiple of {step}"));
        }
        // The CONV mode register is known for these two shapes only.
        if self.batch != 1 && self.batch != 64 {
            return Err(format!(
                "batch {} is not supported: use 1 or 64",
                self.batch
            ));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err("scale must be a positive number".into());
        }
        Ok(())
    }

    fn weight_row_bytes(&self) -> u32 {
        self.inputs / 2
    }

    /// Zero offsets, then scales, for the channels of one CONV product.
    fn params(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for value in [0.0, self.scale] {
            for _ in 0..JOB_OUTPUTS {
                out.extend(value.to_le_bytes());
            }
        }
        out
    }

    pub fn signature(&self) -> Signature {
        let argument = |name, element, shape: [u32; 2]| Argument {
            name,
            element,
            shape: shape.to_vec(),
        };
        Signature {
            name: "matmul_w4a8",
            inputs: vec![
                argument("a", ElementType::S8, [self.batch, self.inputs]),
                argument(
                    "w",
                    ElementType::U8,
                    [self.outputs, self.weight_row_bytes()],
                ),
            ],
            output: argument("out", ElementType::S8, [self.batch, self.outputs]),
            params: self.params(),
        }
    }

    /// Start and width of the input channels of each pass.
    fn passes(&self) -> Vec<(u32, u32)> {
        let mut passes = Vec::new();
        let mut start = 0;
        while start < self.inputs {
            let left = self.inputs - start;
            let mut width = left.min(BANK_INPUTS);
            // Leave sufficient channels for the last pass.
            if left > width && left - width < MIN_PASS_INPUTS {
                width = left - MIN_PASS_INPUTS;
            }
            passes.push((start, width));
            start += width;
        }
        passes
    }

    /// Jobs that calculate the outputs of one core.
    pub fn lower(&self, core: u32) -> Result<Kernel, String> {
        self.check()?;
        let signature = self.signature();
        let mut kernel = Kernel::default();
        let input = self.load_input(&mut kernel, signature.argument(0))?;
        let params = load_params(&mut kernel, &signature)?;
        let weights = signature.argument(1);
        let weights_offset = load_offset(&mut kernel, SDMA_UNITS[0], weights)?;
        let output = signature.output_pointers();
        let passes = self.passes();

        let tiles = self.outputs / self.cores / TILE_OUTPUTS;
        let first_tile = core * tiles;
        let products = 2 * tiles;
        let mut results = Vec::new();
        for _ in 0..tiles {
            results.push(kernel.tensor(self.batch * TILE_OUTPUTS)?);
        }
        let mut partials = Vec::new();
        if passes.len() > 1 {
            for _ in 0..products.min(PARTIALS_PER_UNIT * CONV_UNITS.len() as u32) {
                partials.push(kernel.tensor(self.partial_bytes())?);
            }
        }
        let banks = kernel.tensors_that_fit(JOB_OUTPUTS * self.weight_row_bytes(), products)?;

        for product in 0..products {
            let bank = banks[product as usize % banks.len()];
            let index = 2 * first_tile + product;
            self.load_weights(&mut kernel, weights, weights_offset, index, bank);
            let result = results[product as usize / 2];
            let address = result.address + product % 2 * JOB_OUTPUTS;
            let result = Write {
                tensor: result.id,
                view: View::rows(address, JOB_OUTPUTS, TILE_OUTPUTS, self.batch),
            };
            let unit = pick(&CONV_UNITS, product);
            for (pass, &(start, width)) in passes.iter().enumerate() {
                let (pass, output) = if passes.len() == 1 {
                    (Pass::Whole, result.clone())
                } else {
                    let sums = partials[product as usize % partials.len()];
                    let view = View::line(sums.address, self.partial_bytes());
                    let (tensor, at) = (sums.id, view.clone());
                    let partial = Write { tensor, view };
                    if pass == 0 {
                        (Pass::First, partial)
                    } else if pass + 1 < passes.len() {
                        (Pass::Middle, partial)
                    } else {
                        let sums = Read { tensor, view: at };
                        (Pass::Last { sums }, result.clone())
                    }
                };
                let job = ConvJob {
                    pass,
                    weights: Read {
                        tensor: bank.id,
                        view: self.weight_order(bank.address + start / 2, width),
                    },
                    params: Read {
                        tensor: params.id,
                        view: View::line(params.address, signature.params.len() as u32),
                    },
                    input: Read {
                        tensor: input.id,
                        view: View::rows(input.address + start, width, self.inputs, self.batch),
                    },
                    output,
                    batch: self.batch,
                    input_channels: width,
                    output_channels: JOB_OUTPUTS,
                };
                kernel.jobs.push((unit, Job::Conv(job)));
            }
        }

        // An SDMA unit runs its jobs in order. A store that waits for a product must not
        // delay the load of other weights.
        let offset = load_offset(&mut kernel, SDMA_UNITS[0], output)?;
        for (tile, result) in results.iter().enumerate() {
            let start = (first_tile + tile as u32) * TILE_OUTPUTS;
            let store = Job::Store {
                from: Read {
                    tensor: result.id,
                    view: View::rows(result.address, TILE_OUTPUTS, TILE_OUTPUTS, self.batch),
                },
                to: at(output, offset),
                offset: Some(offset.id),
                target: View::rows(start, TILE_OUTPUTS, self.outputs, self.batch),
            };
            kernel.jobs.push((pick(&SDMA_UNITS, tile as u32), store));
        }
        Ok(kernel)
    }

    fn partial_bytes(&self) -> u32 {
        JOB_OUTPUTS * self.batch.max(MIN_PARTIAL_ROWS) * size_of::<f32>() as u32
    }

    /// Load the activations. Both SDMA units share the rows of a batch.
    fn load_input(
        &self,
        kernel: &mut Kernel,
        pointers: ArgumentPointers,
    ) -> Result<Tensor, String> {
        let offset = load_offset(kernel, SDMA_UNITS[1], pointers)?;
        let input = kernel.tensor(self.batch * self.inputs)?;
        let parts = if self.batch == 1 {
            1
        } else {
            SDMA_UNITS.len() as u32
        };
        let bytes = self.batch * self.inputs / parts;
        for part in 0..parts {
            let load = Job::Load {
                from: at(pointers, offset),
                offset: Some(offset.id),
                source: View::line(part * bytes, bytes),
                to: Write {
                    tensor: input.id,
                    view: View::line(input.address + part * bytes, bytes),
                },
            };
            kernel.jobs.push((pick(&SDMA_UNITS, part), load));
        }
        Ok(input)
    }

    fn load_weights(
        &self,
        kernel: &mut Kernel,
        pointers: ArgumentPointers,
        offset: Tensor,
        index: u32,
        bank: Tensor,
    ) {
        let bytes = JOB_OUTPUTS * self.weight_row_bytes();
        let load = Job::Load {
            from: at(pointers, offset),
            offset: Some(offset.id),
            source: View::line(index * bytes, bytes),
            to: Write {
                tensor: bank.id,
                view: View::line(bank.address, bytes),
            },
        };
        kernel.jobs.push((pick(&SDMA_UNITS, index), load));
    }

    /// The array takes one line of input channels for 16 output channels at a time.
    fn weight_order(&self, address: u32, inputs: u32) -> View {
        const GROUP: u32 = 16;
        const LINE: u32 = super::kernel::BEAT_BYTES;
        let row = self.weight_row_bytes();
        View {
            address,
            line_bytes: LINE,
            loops: vec![
                Loop {
                    stride: row,
                    count: GROUP,
                },
                Loop {
                    stride: LINE,
                    count: inputs / LINE_INPUTS,
                },
                Loop {
                    stride: row * GROUP,
                    count: JOB_OUTPUTS / GROUP,
                },
            ],
        }
    }
}

fn pick(units: &[EuId], index: u32) -> EuId {
    units[index as usize % units.len()]
}

fn at(pointers: ArgumentPointers, offset: Tensor) -> DramAddress {
    DramAddress {
        pointer: pointers.data,
        offset_at: Some(offset.address),
        crc: 0,
    }
}

/// Load the byte offset that the runtime supplies for an argument.
fn load_offset(
    kernel: &mut Kernel,
    unit: EuId,
    pointers: ArgumentPointers,
) -> Result<Tensor, String> {
    const BYTES: u32 = 4;
    let tensor = kernel.tensor(BYTES)?;
    let load = Job::Load {
        from: DramAddress {
            pointer: pointers.offset,
            offset_at: None,
            crc: 0,
        },
        offset: None,
        source: View::line(0, BYTES),
        to: Write {
            tensor: tensor.id,
            view: View::line(tensor.address, BYTES),
        },
    };
    kernel.jobs.push((unit, load));
    Ok(tensor)
}

fn load_params(kernel: &mut Kernel, signature: &Signature) -> Result<Tensor, String> {
    let bytes = signature.params.len() as u32;
    let tensor = kernel.tensor(bytes)?;
    let load = Job::Load {
        from: DramAddress {
            pointer: signature.params_pointer(),
            offset_at: None,
            crc: crc32_mpeg2(&signature.params),
        },
        offset: None,
        source: View::line(0, bytes),
        to: Write {
            tensor: tensor.id,
            view: View::line(tensor.address, bytes),
        },
    };
    kernel.jobs.push((SDMA_UNITS[1], load));
    Ok(tensor)
}
