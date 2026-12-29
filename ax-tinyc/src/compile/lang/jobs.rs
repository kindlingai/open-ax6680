//! Operations of the kernel language. Each one makes one job for a unit.

use super::parse::{Element, Expr, Job as Call};
use super::run::Machine;
use super::value::{copy_views, Place, Slice};
use crate::asm::{ElementType, PARAMS};
use crate::compile::function::{Function, TABLE_BYTES};
use crate::compile::fused::pointers;
use crate::compile::kernel::{
    Arrange, ArrangeJob, ConvJob, DramAddress, FunctionJob, Job, Loop, Pass, Read, TensorId,
    VectorJob, VectorOp, View, Write, BEAT_BYTES,
};
use crate::compile::matmul::{
    load_constant, partial_bytes, place, weight_order, FloatType, Format, MatMul, CONV_UNITS,
    DAU_UNITS, JOB_OUTPUTS, LINE_INPUTS, MAX_ROWS, MIN_PASS_INPUTS, SDMA_UNITS, TENG_UNITS,
};
use crate::compile::vector::function_table;
use crate::DEFAULT_S4_LUT_FP8_E4M3;

type Result<T> = std::result::Result<T, String>;

const S32: Element = Element::Whole(ElementType::S32);
const U8: Element = Element::Whole(ElementType::U8);
const BF16: Element = Element::Whole(ElementType::BF16);
const FP32: Element = Element::Whole(ElementType::FP32);
const FP8: Element = Element::Whole(ElementType::FP8_E4M3);
/// Bytes of the zero offsets before the scales of a product.
const ZERO_BYTES: u32 = JOB_OUTPUTS * size_of::<f32>() as u32;
/// Input channels that a transpose arranges the scales of.
const TRANSPOSE_INPUTS: u32 = 512;
/// The largest number of input channels in one weight bank of a CONV unit.
const BANK_INPUTS: u32 = 1536;

/// The data of a constant, and the type of the tensor that a load of it gives.
pub(super) fn constant(function: &str, operands: &[f32]) -> Result<(Vec<u8>, Element, Vec<u32>)> {
    let table = function
        .strip_prefix("teng.")
        .and_then(|name| name.strip_suffix("_table"));
    if let (Some(function), []) = (table.and_then(Function::parse), operands) {
        return Ok((function_table(function), U8, vec![TABLE_BYTES]));
    }
    match (function, operands) {
        // One element has the same value in a full beat.
        ("teng.value", [value]) => {
            let bits = (value.to_bits() >> 16) as u16;
            if f32::from_bits(u32::from(bits) << 16) != *value {
                return Err(format!("bf16 cannot hold {value}"));
            }
            let beat = BEAT_BYTES as usize / size_of::<u16>();
            Ok((bits.to_le_bytes().repeat(beat), BF16, vec![1]))
        }
        ("sdma.words", [_, ..]) => {
            let mut data = Vec::new();
            for &operand in operands {
                let word = operand as i32;
                if word as f32 != operand {
                    return Err(format!(
                        "{operand} is not an s32 value that is exact in fp32"
                    ));
                }
                data.extend(word.to_le_bytes());
            }
            data.resize(data.len().next_multiple_of(BEAT_BYTES as usize), 0);
            Ok((data, S32, vec![operands.len() as u32]))
        }
        ("conv.scale", [scale]) => {
            if !scale.is_finite() || *scale <= 0.0 {
                return Err("a scale must be a positive number".into());
            }
            Ok((MatMul::params(*scale), FP32, vec![2, JOB_OUTPUTS]))
        }
        _ => Err(format!(
            "no constant {function} has {} arguments",
            operands.len()
        )),
    }
}

fn read(slice: &Slice, view: View) -> Result<Read> {
    let tensor = slice.ocm()?;
    Ok(Read { tensor, view })
}

fn write(slice: &Slice, view: View) -> Result<Write> {
    let tensor = slice.ocm()?;
    Ok(Write { tensor, view })
}

fn expect_shape(name: &str, slice: &Slice, element: Element, shape: &[u32]) -> Result<()> {
    // A size of 1 does not change the data.
    let used = |shape: &[u32]| -> Vec<u32> { shape.iter().copied().filter(|&n| n > 1).collect() };
    if slice.element != element || used(&slice.shape()) != used(shape) {
        return Err(format!(
            "{name} is {}{:?}, but this job needs {}{shape:?}",
            slice.element.name(),
            slice.shape(),
            element.name()
        ));
    }
    Ok(())
}

impl Machine<'_> {
    /// The DRAM address in two s32 elements in OCM, with the low half first. As in the
    /// pointers of the runtime, it is the physical address divided by 32.
    fn loaded_address(&mut self, at: Option<&Expr>) -> Result<(DramAddress, TensorId)> {
        let at = at.ok_or("the data has no address: use at")?;
        let at = self.eval(at)?.tensor()?;
        let view = at.line()?;
        if at.element != S32 || at.elements() != 2 || !view.address.is_multiple_of(8) {
            return Err("an address must be two s32 elements, such as addresses[0, :]".into());
        }
        let address = DramAddress {
            pointer_at: view.address,
            offset_at: None,
            crc: 0,
        };
        Ok((address, at.ocm()?))
    }

    /// Add one job. Its results go to `target`, or to a new tensor.
    pub fn job(&mut self, call: &Call, target: Option<Slice>, keep: bool) -> Result<Slice> {
        let mut operands = Vec::new();
        for operand in &call.operands {
            operands.push(self.operand(operand)?);
        }
        let op = call.op.as_str();
        if call.at.is_some() && op != "load" && op != "store" {
            return Err("only a load or a store can have an address".into());
        }
        match (op, operands.as_slice()) {
            ("load", [from]) => self.load(call, from, target, keep),
            ("store", [from]) => {
                let target = target.ok_or("the target of a store must be a part of an output")?;
                self.store(call, from, target)
            }
            ("dau.pack", [input]) => self.pack(call, input, target, keep),
            ("dau.transpose", [input]) => self.transpose(call, input, target, keep),
            ("dau.add_zeros", [input]) => self.add_zeros(call, input, target, keep),
            ("teng.mul", _) => self.vector(call, VectorOp::Multiply, &operands, target, keep),
            ("teng.add", _) => self.vector(call, VectorOp::Add, &operands, target, keep),
            ("teng.mul_add", _) => {
                self.vector(call, VectorOp::MultiplyAdd, &operands, target, keep)
            }
            ("teng.silu", [table, input]) => {
                self.function(call, Function::Silu, [table, input], target, keep)
            }
            ("teng.sigmoid", [table, input]) => {
                self.function(call, Function::Sigmoid, [table, input], target, keep)
            }
            _ => match op.strip_prefix("conv.") {
                Some(kind) => {
                    let target = target.ok_or("a product needs a target, such as y[..] = ...")?;
                    self.conv(call, kind, &operands, target)
                }
                None => Err(format!("no job {op} has {} operands", operands.len())),
            },
        }
    }

    /// The target of a job, or a new tensor with the type and shape of the results.
    fn target(
        &mut self,
        target: Option<Slice>,
        element: Element,
        shape: &[u32],
        keep: bool,
    ) -> Result<Slice> {
        match target {
            Some(target) => {
                expect_shape("the target", &target, element, shape)?;
                Ok(target)
            }
            None => self.allocate(element, shape, keep),
        }
    }

    fn load(
        &mut self,
        call: &Call,
        from: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        let module = self.module.ok_or("a load must be in a segment")?;
        let argument = match from.place {
            Place::Dram(argument) => Some(argument),
            Place::Layout => None,
            Place::Constant(index) => {
                let whole = self.constant_type(index);
                if (from.element, from.shape()) != whole || target.is_some() || keep {
                    return Err("a constant needs a load of its own, such as t = load table".into());
                }
                let constant = self.constant(index).clone();
                let pointer = Some(module.pointer(PARAMS)?);
                let loaded =
                    load_constant(&mut self.kernel, pointer, constant.start, &constant.data)?;
                return Ok(Slice {
                    place: Place::Ocm(loaded.tensor),
                    start_bits: u64::from(loaded.view.address) * 8,
                    ..from.clone()
                });
            }
            Place::Ocm(_) => return Err("the data is in OCM already".into()),
        };
        let is_output = argument.is_some_and(|a| a >= module.inputs.len());
        if argument.is_some_and(|a| self.stored.contains(&a)) {
            return Err("a segment cannot load an output that it stores".into());
        }
        let unit = self.unit("sdma", &SDMA_UNITS, call.unit.as_ref())?;
        let (address, loaded) = self.dram_address(call, argument)?;
        // Another core can write the data at a loaded address.
        let after = self.exchanged.filter(|_| is_output || argument.is_none());
        let to = self.target(target, from.element, &from.shape(), keep)?;
        let (source, view) = copy_views(from, &to)?;
        let job = Job::Load {
            from: address,
            offset: Some(loaded),
            after,
            source,
            to: write(&to, view)?,
        };
        self.kernel.push(unit, job);
        if is_output && self.exchanged.is_some() {
            self.agreed.insert(to.ocm()?);
        }
        Ok(to)
    }

    fn store(&mut self, call: &Call, from: &Slice, target: Slice) -> Result<Slice> {
        let module = self.module.ok_or("a store must be in a segment")?;
        let argument = match target.place {
            Place::Dram(argument) if argument >= module.inputs.len() => Some(argument),
            Place::Layout => None,
            _ => return Err("the target of a store must be a part of an output".into()),
        };
        let unit = self.unit("store", &SDMA_UNITS, call.unit.as_ref())?;
        let (address, loaded) = self.dram_address(call, argument)?;
        let (source, view) = copy_views(from, &target)?;
        let job = Job::Store {
            from: read(from, source)?,
            to: address,
            offset: Some(loaded),
            target: view,
        };
        self.kernel.push(unit, job);
        self.stored.extend(argument);
        Ok(target)
    }

    /// The address of an input or output, or of a layout. Also returns the tensor that the
    /// address depends on.
    fn dram_address(
        &mut self,
        call: &Call,
        argument: Option<usize>,
    ) -> Result<(DramAddress, TensorId)> {
        match argument {
            Some(_) if call.at.is_some() => Err("only a layout can have an address".into()),
            Some(argument) => {
                let placed = self.placed(argument)?;
                Ok((placed.address(), placed.offset.id))
            }
            None => self.loaded_address(call.at.as_deref()),
        }
    }

    /// The byte offset of a DRAM tensor. The first use in a segment loads it.
    fn placed(&mut self, argument: usize) -> Result<crate::compile::matmul::Placed> {
        if let Some(placed) = self.placed.get(&argument) {
            return Ok(*placed);
        }
        let module = self.module.ok_or("a load must be in a segment")?;
        let pointers = pointers(module, self.argument_name(argument))?;
        let unit = SDMA_UNITS[usize::from(argument == 0)];
        let placed = place(&mut self.kernel, unit, pointers)?;
        self.placed.insert(argument, placed);
        Ok(placed)
    }

    fn arrange(&mut self, call: &Call, arrange: Arrange, input: Read, output: Write) -> Result<()> {
        let unit = self.unit("dau", &DAU_UNITS, call.unit.as_ref())?;
        let job = ArrangeJob {
            arrange,
            input,
            output,
        };
        self.kernel.push(unit, Job::Arrange(job));
        Ok(())
    }

    fn pack(
        &mut self,
        call: &Call,
        input: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        let from = input.rows()?;
        if from.line_bytes >= BEAT_BYTES || !BEAT_BYTES.is_multiple_of(from.line_bytes) {
            return Err(format!(
                "only rows shorter than {BEAT_BYTES} bytes need a pack"
            ));
        }
        let to = self.target(target, input.element, &input.shape(), keep)?;
        to.line()?;
        let (from, view) = (read(input, from)?, write(&to, to.rows()?)?);
        self.arrange(call, Arrange::Pack, from, view)?;
        Ok(to)
    }

    fn transpose(
        &mut self,
        call: &Call,
        input: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        /// Outputs that are next to each other in one beat of the results.
        const NEXT_OUTPUTS: u32 = 16;
        let (format, group) = match input.element {
            FP32 => (group128(FloatType::Bf16), 128),
            FP8 => (nvfp4(FloatType::Bf16), 16),
            other => return Err(format!("a transpose of {} is not known", other.name())),
        };
        let groups = TRANSPOSE_INPUTS / group;
        expect_shape("the input", input, input.element, &[JOB_OUTPUTS, groups])?;
        let to = self.target(target, input.element, &[groups, JOB_OUTPUTS], keep)?;
        let element_bytes = input.element.bits() / 8;
        let row = groups * element_bytes;
        let block = NEXT_OUTPUTS.min(BEAT_BYTES / element_bytes);
        let blocks = JOB_OUTPUTS / block;
        let view = View {
            address: to.line()?.address,
            line_bytes: BEAT_BYTES,
            loops: vec![
                Loop {
                    stride: blocks * BEAT_BYTES,
                    count: block * row / BEAT_BYTES,
                },
                Loop {
                    stride: BEAT_BYTES,
                    count: blocks,
                },
            ],
        };
        let from = match row < BEAT_BYTES {
            true => input.line().map_err(|e| format!("{e}: use dau.pack"))?,
            false => input.rows()?,
        };
        let (from, view) = (read(input, from)?, write(&to, view)?);
        self.arrange(call, Arrange::Transpose(format), from, view)?;
        Ok(to)
    }

    fn add_zeros(
        &mut self,
        call: &Call,
        input: &Slice,
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        let from = input.line()?;
        let bytes = ZERO_BYTES + from.line_bytes;
        let to = self.target(target, U8, &[bytes], keep)?;
        let (from, view) = (read(input, from)?, write(&to, to.line()?)?);
        self.arrange(call, Arrange::AddZeros, from, view)?;
        Ok(to)
    }

    fn vector(
        &mut self,
        call: &Call,
        op: VectorOp,
        inputs: &[Slice],
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        if inputs.len() != op.ports().len() {
            return Err(format!("{} needs {} operands", call.op, op.ports().len()));
        }
        let largest = inputs.iter().max_by_key(|i| i.elements());
        let shape = largest.ok_or("a job needs an operand")?.shape();
        let mut reads = Vec::new();
        for input in inputs {
            // An operand with one element has the same value at all positions.
            if input.elements() != 1 || input.element != BF16 {
                expect_shape("an operand", input, BF16, &shape)?;
            }
            reads.push(read(input, input.rows()?)?);
        }
        let to = self.target(target, BF16, &shape, keep)?;
        let job = VectorJob {
            op,
            inputs: reads,
            output: write(&to, to.rows()?)?,
        };
        let unit = self.unit("teng", &TENG_UNITS, call.unit.as_ref())?;
        self.kernel.push(unit, Job::Vector(job));
        Ok(to)
    }

    fn function(
        &mut self,
        call: &Call,
        function: Function,
        [table, input]: [&Slice; 2],
        target: Option<Slice>,
        keep: bool,
    ) -> Result<Slice> {
        expect_shape("the table", table, U8, &[TABLE_BYTES])?;
        expect_shape("the input", input, BF16, &input.shape())?;
        let to = self.target(target, BF16, &input.shape(), keep)?;
        let job = FunctionJob {
            function,
            table: read(table, table.line()?)?,
            input: read(input, input.rows()?)?,
            output: write(&to, to.rows()?)?,
        };
        let unit = self.unit("teng", &TENG_UNITS, call.unit.as_ref())?;
        self.kernel.push(unit, Job::Function(job));
        Ok(to)
    }

    fn conv(
        &mut self,
        call: &Call,
        kind: &str,
        operands: &[Slice],
        target: Slice,
    ) -> Result<Slice> {
        let (format, position) = match kind.split_once('.') {
            Some((format, position)) => (format, position),
            None => (kind, "whole"),
        };
        let (input, weights, params, sums) = match (position, operands) {
            ("last", [input, weights, params, sums]) => (input, weights, params, Some(sums)),
            ("whole" | "first" | "middle", [input, weights, params]) => {
                (input, weights, params, None)
            }
            _ => {
                return Err(format!(
                    "no job {} has {} operands",
                    call.op,
                    operands.len()
                ))
            }
        };
        let [batch, inputs] = input.shape()[..] else {
            return Err("the input of a product must have the shape [rows, inputs]".into());
        };
        if batch > MAX_ROWS {
            return Err(format!("a product can have {MAX_ROWS} rows or fewer"));
        }
        let has_sums = matches!(position, "first" | "middle");
        let results = match target.element {
            FP32 => FloatType::Fp32,
            _ => FloatType::Bf16,
        };
        let s8 = Element::Whole(ElementType::S8);
        let (format, input_type, weight_type, output_type) = match format {
            "s8" => (Format::S8 { scale: 1.0 }, s8, Element::S4, s8),
            "g128" => (group128(results), BF16, Element::S4, target.element),
            "nvfp4" => (nvfp4(results), BF16, Element::Fp4, target.element),
            _ => return Err(format!("{format} is not a format of a product")),
        };
        let (least, most, step) = match format {
            Format::S8 { .. } => (MIN_PASS_INPUTS, BANK_INPUTS, LINE_INPUTS),
            Format::Group128 { .. } => (128, TRANSPOSE_INPUTS, 128),
            Format::Nvfp4 { .. } => (LINE_INPUTS, TRANSPOSE_INPUTS, LINE_INPUTS),
        };
        if !(least..=most).contains(&inputs) || !inputs.is_multiple_of(step) {
            return Err(format!(
                "a product of this format has from {least} to {most} inputs, in steps of {step}"
            ));
        }
        expect_shape("the input", input, input_type, &[batch, inputs])?;
        expect_shape("the weights", weights, weight_type, &[JOB_OUTPUTS, inputs])?;
        let params_view = params.line()?;
        let params_bytes = ZERO_BYTES + JOB_OUTPUTS * format.scale_bytes(inputs);
        if params_view.line_bytes != params_bytes {
            return Err(format!(
                "the scales have {} bytes, but this product needs {params_bytes}",
                params_view.line_bytes
            ));
        }
        let sums_view = |slice: &Slice| {
            let view = slice.line()?;
            if view.line_bytes != partial_bytes(batch) {
                return Err(format!(
                    "partial sums of {batch} rows need {} bytes",
                    partial_bytes(batch)
                ));
            }
            Ok(view)
        };
        let output = if has_sums {
            write(&target, sums_view(&target)?)?
        } else {
            let output_type = match output_type {
                BF16 | FP32 => output_type,
                _ if output_type == s8 && input_type == s8 => s8,
                _ => return Err("the results must be bf16 or fp32".into()),
            };
            expect_shape("the target", &target, output_type, &[batch, JOB_OUTPUTS])?;
            write(&target, target.rows()?)?
        };
        let pass = match (position, sums) {
            ("last", Some(sums)) => Pass::Last {
                sums: read(sums, sums_view(sums)?)?,
            },
            ("first", _) => Pass::First,
            ("middle", _) => Pass::Middle,
            _ => Pass::Whole,
        };
        // The rows of a weight tensor are next to each other, or in a larger tensor.
        let row = weights.dims.first().map_or(0, |d| d.stride_bits / 8);
        let job = ConvJob {
            format,
            pass,
            weights: read(weights, weight_order(weights.address()?, row, inputs))?,
            params: read(params, params_view)?,
            input: read(input, input.rows()?)?,
            output,
            batch,
            input_channels: inputs,
            output_channels: JOB_OUTPUTS,
        };
        let unit = self.unit("conv", &CONV_UNITS, call.unit.as_ref())?;
        self.kernel.push(unit, Job::Conv(job));
        Ok(target)
    }
}

fn group128(results: FloatType) -> Format {
    Format::Group128 {
        values: DEFAULT_S4_LUT_FP8_E4M3,
        results,
    }
}

fn nvfp4(results: FloatType) -> Format {
    Format::Nvfp4 { results }
}
