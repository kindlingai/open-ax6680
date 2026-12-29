//! Lowers `out[batch, outputs] = a[batch, inputs] * w[outputs, inputs]` with S8 activations
//! and S4 weights to the jobs of each core. The weights can be codes of a table.

use super::fused::{Fused, Stage};
use super::kernel::{
    ConvJob, DramAddress, Job, Kernel, LookupJob, Loop, Pass, Read, Tensor, TensorId, View, Write,
    BEAT_BYTES,
};
use crate::asm::{Argument, ArgumentPointers, ElementType, Module};
use crate::axmodel::crc32_mpeg2;
use crate::isa::EuId;

/// Four S4 weights for each value of a code byte. The first weight is in the low bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeTable(pub [u16; 256]);

impl CodeTable {
    fn bytes(&self) -> Vec<u8> {
        self.0
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect()
    }
}

/// Product of S8 activations and S4 weights with S8 results.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatMul {
    pub cores: u32,
    pub batch: u32,
    pub inputs: u32,
    pub outputs: u32,
    /// Activation scale times weight scale, divided by output scale.
    pub scale: f32,
    /// With a table, each byte of the weight argument is a code for four weights. Without a
    /// table, it holds two S4 weights.
    pub codes: Option<CodeTable>,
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
/// Output channels that one TENG job looks up.
const LOOKUP_ROWS: u32 = 64;

const CONV_UNITS: [EuId; 4] = [EuId::Conv3, EuId::Conv2, EuId::Conv1, EuId::Conv0];
const TENG_UNITS: [EuId; 4] = [EuId::Teng0, EuId::Teng1, EuId::Teng2, EuId::Teng3];
pub(super) const SDMA_UNITS: [EuId; 2] = [EuId::Sdma1, EuId::Sdma0];

/// Where a matmul finds its activations.
#[derive(Clone, Copy)]
pub(super) enum Input {
    Dram {
        pointers: ArgumentPointers,
        /// The load starts when this tensor is complete.
        after: Option<TensorId>,
        /// Later segments also use the loaded activations.
        keep: bool,
    },
    Ocm(Tensor),
}

/// Where the data of a matmul is.
pub(super) struct Places {
    pub input: Input,
    pub weights: ArgumentPointers,
    pub constants: u32,
    /// Start of the data of this matmul in the constants.
    pub constants_at: u32,
    /// Later segments use the results in OCM.
    pub keep_output: bool,
    pub output: Option<ArgumentPointers>,
}

/// The activations and the results of a matmul in OCM.
pub(super) struct InOcm {
    pub input: Tensor,
    /// One tensor with all results, if later segments use it.
    pub output: Option<Tensor>,
}

/// A value in DRAM and the tensor that holds its loaded byte offset.
#[derive(Clone, Copy)]
struct Placed {
    pointers: ArgumentPointers,
    offset: Tensor,
}

impl Placed {
    fn address(&self) -> DramAddress {
        DramAddress {
            pointer: self.pointers.data,
            offset_at: Some(self.offset.address),
            crc: 0,
        }
    }
}

/// OCM for the weights of one CONV product, and for their codes.
struct Bank {
    weights: Tensor,
    codes: Option<Tensor>,
}

impl MatMul {
    pub(super) fn check(&self) -> Result<(), String> {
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

    /// Bytes of S4 weights for one output channel.
    fn weight_row_bytes(&self) -> u32 {
        self.inputs / 2
    }

    /// Bytes of the weight argument for one output channel.
    fn argument_row_bytes(&self) -> u32 {
        match self.codes {
            Some(_) => self.inputs / 4,
            None => self.weight_row_bytes(),
        }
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

    /// The kernel as an assembly module with the inputs `a` and `w` and the output `out`.
    pub fn module(&self) -> Result<Module, String> {
        let stage = Stage {
            matmul: *self,
            input: "a".into(),
            weights: "w".into(),
            output: "out".into(),
        };
        let fused = Fused {
            name: "matmul".into(),
            stages: vec![stage],
            outputs: vec!["out".into()],
        };
        fused.module()
    }

    /// The code table, then the parameters of the products.
    pub(super) fn constants(&self) -> Vec<u8> {
        let mut constants = self.codes.map_or(Vec::new(), |table| table.bytes());
        constants.extend(self.params());
        constants
    }

    pub(super) fn input_argument(&self, name: &str) -> Argument {
        Argument {
            name: name.into(),
            element: ElementType::S8,
            shape: vec![self.batch, self.inputs],
        }
    }

    pub(super) fn weights_argument(&self, name: &str) -> Argument {
        Argument {
            name: name.into(),
            element: ElementType::U8,
            shape: vec![self.outputs, self.argument_row_bytes()],
        }
    }

    pub(super) fn output_argument(&self, name: &str) -> Argument {
        Argument {
            name: name.into(),
            element: ElementType::S8,
            shape: vec![self.batch, self.outputs],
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

    /// Add the jobs that calculate the outputs of one core to the open segment.
    pub(super) fn lower(
        &self,
        kernel: &mut Kernel,
        places: &Places,
        core: u32,
    ) -> Result<InOcm, String> {
        let input = match places.input {
            Input::Ocm(tensor) => tensor,
            Input::Dram {
                pointers,
                after,
                keep,
            } => {
                let activations = place(kernel, SDMA_UNITS[1], pointers)?;
                self.load_input(kernel, activations, after, keep)?
            }
        };
        let (constants, mut constants_at) = (places.constants, places.constants_at);
        let mut table = None;
        if let Some(codes) = self.codes {
            let bytes = codes.bytes();
            table = Some(load_constant(kernel, constants, constants_at, &bytes)?);
            constants_at += bytes.len() as u32;
        }
        let params = load_constant(kernel, constants, constants_at, &self.params())?;
        let weights = place(kernel, SDMA_UNITS[0], places.weights)?;
        let passes = self.passes();

        let tiles = self.outputs / self.cores / TILE_OUTPUTS;
        let first_tile = core * tiles;
        let products = 2 * tiles;
        let mut results = Vec::new();
        let mut kept = None;
        let mut result_stride = TILE_OUTPUTS;
        if places.keep_output {
            let all = kernel.kept_tensor(self.batch * self.outputs)?;
            for tile in 0..tiles {
                let address = all.address + (first_tile + tile) * TILE_OUTPUTS;
                results.push(Tensor { address, ..all });
            }
            result_stride = self.outputs;
            kept = Some(all);
        } else {
            for _ in 0..tiles {
                results.push(kernel.tensor(self.batch * TILE_OUTPUTS)?);
            }
        }
        let mut partials = Vec::new();
        if passes.len() > 1 {
            for _ in 0..products.min(PARTIALS_PER_UNIT * CONV_UNITS.len() as u32) {
                partials.push(kernel.tensor(self.partial_bytes())?);
            }
        }
        let banks = self.banks(kernel, products)?;

        for product in 0..products {
            let bank = &banks[product as usize % banks.len()];
            let index = 2 * first_tile + product;
            self.load_weights(kernel, weights, index, bank);
            if let (Some(table), Some(codes)) = (&table, bank.codes) {
                self.look_up(kernel, table, codes, bank.weights, index);
            }
            let result = results[product as usize / 2];
            let address = result.address + product % 2 * JOB_OUTPUTS;
            let result = Write {
                tensor: result.id,
                view: View::rows(address, JOB_OUTPUTS, result_stride, self.batch),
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
                        tensor: bank.weights.id,
                        view: self.weight_order(bank.weights.address + start / 2, width),
                    },
                    params: params.clone(),
                    input: Read {
                        tensor: input.id,
                        view: View::rows(input.address + start, width, self.inputs, self.batch),
                    },
                    output,
                    batch: self.batch,
                    input_channels: width,
                    output_channels: JOB_OUTPUTS,
                };
                kernel.push(unit, Job::Conv(job));
            }
        }

        let in_ocm = InOcm {
            input,
            output: kept,
        };
        // An SDMA unit runs its jobs in order. A store that waits for a product must not
        // delay the load of other weights.
        let Some(output) = places.output else {
            return Ok(in_ocm);
        };
        let output = place(kernel, SDMA_UNITS[0], output)?;
        for (tile, result) in results.iter().enumerate() {
            let start = (first_tile + tile as u32) * TILE_OUTPUTS;
            let store = Job::Store {
                from: Read {
                    tensor: result.id,
                    view: View::rows(result.address, TILE_OUTPUTS, result_stride, self.batch),
                },
                to: output.address(),
                offset: Some(output.offset.id),
                target: View::rows(start, TILE_OUTPUTS, self.outputs, self.batch),
            };
            kernel.push(pick(&SDMA_UNITS, tile as u32), store);
        }
        Ok(in_ocm)
    }

    fn partial_bytes(&self) -> u32 {
        JOB_OUTPUTS * self.batch.max(MIN_PARTIAL_ROWS) * size_of::<f32>() as u32
    }

    /// Tensors for the weights of `products`, or of as many as fit. Later products use them
    /// again.
    fn banks(&self, kernel: &mut Kernel, products: u32) -> Result<Vec<Bank>, String> {
        let mut sizes = vec![JOB_OUTPUTS * self.weight_row_bytes()];
        if self.codes.is_some() {
            sizes.push(JOB_OUTPUTS * self.code_stride());
        }
        let mut banks = Vec::new();
        for group in kernel.groups_that_fit(&sizes, products)? {
            banks.push(Bank {
                weights: group[0],
                codes: group.get(1).copied(),
            });
        }
        Ok(banks)
    }

    /// Bytes from one row of codes to the next in OCM.
    fn code_stride(&self) -> u32 {
        self.argument_row_bytes().next_multiple_of(BEAT_BYTES)
    }

    /// Load the activations. Both SDMA units share the rows of a batch.
    fn load_input(
        &self,
        kernel: &mut Kernel,
        activations: Placed,
        after: Option<TensorId>,
        keep: bool,
    ) -> Result<Tensor, String> {
        let bytes = self.batch * self.inputs;
        let input = if keep {
            kernel.kept_tensor(bytes)?
        } else {
            kernel.tensor(bytes)?
        };
        let parts = if self.batch == 1 {
            1
        } else {
            SDMA_UNITS.len() as u32
        };
        let bytes = self.batch * self.inputs / parts;
        for part in 0..parts {
            let load = Job::Load {
                from: activations.address(),
                offset: Some(activations.offset.id),
                after,
                source: View::line(part * bytes, bytes),
                to: Write {
                    tensor: input.id,
                    view: View::line(input.address + part * bytes, bytes),
                },
            };
            kernel.push(pick(&SDMA_UNITS, part), load);
        }
        Ok(input)
    }

    fn load_weights(&self, kernel: &mut Kernel, weights: Placed, index: u32, bank: &Bank) {
        let row = self.argument_row_bytes();
        let bytes = JOB_OUTPUTS * row;
        let (source, to) = match bank.codes {
            Some(codes) => {
                let view = View::rows(codes.address, row, self.code_stride(), JOB_OUTPUTS);
                let source = View::rows(index * bytes, row, row, JOB_OUTPUTS);
                (
                    source,
                    Write {
                        tensor: codes.id,
                        view,
                    },
                )
            }
            None => {
                let view = View::line(bank.weights.address, bytes);
                let tensor = bank.weights.id;
                (View::line(index * bytes, bytes), Write { tensor, view })
            }
        };
        let load = Job::Load {
            from: weights.address(),
            offset: Some(weights.offset.id),
            after: None,
            source,
            to,
        };
        kernel.push(pick(&SDMA_UNITS, index), load);
    }

    /// Replace the codes of one product with S4 weights. Two TENG units share the rows.
    fn look_up(
        &self,
        kernel: &mut Kernel,
        table: &Read,
        codes: Tensor,
        weights: Tensor,
        index: u32,
    ) {
        let parts = JOB_OUTPUTS / LOOKUP_ROWS;
        for part in 0..parts {
            let first = part * LOOKUP_ROWS;
            let rows = |address, line, stride| {
                View::rows(address + first * stride, line, stride, LOOKUP_ROWS)
            };
            let row = self.weight_row_bytes();
            let job = LookupJob {
                table: table.clone(),
                codes: Read {
                    tensor: codes.id,
                    view: rows(codes.address, self.argument_row_bytes(), self.code_stride()),
                },
                output: Write {
                    tensor: weights.id,
                    view: rows(weights.address, row, row),
                },
            };
            let unit = pick(&TENG_UNITS, index * parts + part);
            kernel.push(unit, Job::Lookup(job));
        }
    }

    /// The array takes one line of input channels for 16 output channels at a time.
    fn weight_order(&self, address: u32, inputs: u32) -> View {
        const GROUP: u32 = 16;
        const LINE: u32 = BEAT_BYTES;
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

/// Load the byte offset that the runtime supplies for an argument.
fn place(kernel: &mut Kernel, unit: EuId, pointers: ArgumentPointers) -> Result<Placed, String> {
    const BYTES: u32 = 4;
    let offset = kernel.tensor(BYTES)?;
    let load = Job::Load {
        from: DramAddress {
            pointer: pointers.offset,
            offset_at: None,
            crc: 0,
        },
        offset: None,
        after: None,
        source: View::line(0, BYTES),
        to: Write {
            tensor: offset.id,
            view: View::line(offset.address, BYTES),
        },
    };
    kernel.push(unit, load);
    Ok(Placed { pointers, offset })
}

/// Load `data`, which is at `start` in the constants.
fn load_constant(
    kernel: &mut Kernel,
    pointer: u32,
    start: u32,
    data: &[u8],
) -> Result<Read, String> {
    let bytes = data.len() as u32;
    let tensor = kernel.tensor(bytes)?;
    let view = View::line(tensor.address, bytes);
    let load = Job::Load {
        from: DramAddress {
            pointer,
            offset_at: None,
            crc: crc32_mpeg2(data),
        },
        offset: None,
        after: None,
        source: View::line(start, bytes),
        to: Write {
            tensor: tensor.id,
            view: view.clone(),
        },
    };
    kernel.push(SDMA_UNITS[1], load);
    Ok(Read {
        tensor: tensor.id,
        view,
    })
}
