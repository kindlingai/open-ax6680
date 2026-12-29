//! The sum of gated experts for one token: `y += out_scale * down(silu(s * gate(x)) * s * up(x))`.
//! Each core calculates complete experts, and then the cores add their sums.

use super::function::Function;
use super::fused::{exchange, exchange_registers, pointers, shared_regions};
use super::kernel::{
    Job, Kernel, Read, Tensor, VectorJob, VectorOp, View, BEAT_BYTES, OCM_END, OCM_START,
};
use super::matmul::{
    pick, place, CodeTable, Format, Input, Keep, MatMul, Places, Rows, SDMA_UNITS, TENG_UNITS,
};
use super::schedule::schedule;
use super::vector::{function_table, load_silu_table, read, write, SiluGate};
use crate::asm::{Argument, ElementType, Module, PARAMS};

const BF16_BYTES: u32 = 2;
const ONE_ROW: Rows = Rows { first: 0, count: 1 };
/// Scales of an expert: one for the results of the gate and of the other factor, and one for its
/// output.
const SCALES: u32 = 2;

/// Experts that run in one launch. The arguments of expert `i` are `gate_up{i}`, `down{i}`,
/// `gate_up_scales{i}` and `down_scales{i}`. The first half of the `gate_up` outputs is the gate.
/// `scales` is `[experts + shared, 2, 16]`, and only the first of the 16 elements is used.
///
/// All cores work on a shared expert. Each core has `inner / cores` of its inner channels, and
/// `i` in the names of the arguments is `{expert}_{core}`. Shared experts are after the others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Experts {
    pub cores: u32,
    /// Experts that run on one core each.
    pub experts: u32,
    pub shared: u32,
    /// Channels of the input and of the output.
    pub hidden: u32,
    /// Channels between the gate and the output.
    pub inner: u32,
    pub format: Format,
    pub codes: Option<CodeTable>,
    /// Weight bytes that one DRAM load can get for more than one product. Larger loads have a
    /// lower total time, but the products must wait longer for their weights.
    pub load_bytes: u32,
}

/// An expert, or the part of a shared expert that one core calculates.
struct Part {
    /// Identifies the arguments.
    name: String,
    core: u32,
    /// Index in the scales.
    slot: u32,
    gate_up: MatMul,
    down: MatMul,
}

impl Experts {
    fn matmul(&self, inputs: u32, outputs: u32) -> MatMul {
        MatMul {
            cores: 1,
            batch: 1,
            inputs,
            outputs,
            format: self.format,
            codes: self.codes,
        }
    }

    fn part(&self, name: String, core: u32, slot: u32, inner: u32) -> Part {
        Part {
            name,
            core,
            slot,
            gate_up: self.matmul(self.hidden, 2 * inner),
            down: self.matmul(inner, self.hidden),
        }
    }

    fn parts(&self) -> Vec<Part> {
        let mut parts = Vec::new();
        for expert in 0..self.experts {
            let core = expert % self.cores;
            parts.push(self.part(expert.to_string(), core, expert, self.inner));
        }
        for expert in self.experts..self.experts + self.shared {
            for core in 0..self.cores {
                let name = format!("{expert}_{core}");
                parts.push(self.part(name, core, expert, self.inner / self.cores));
            }
        }
        parts
    }

    fn check(&self) -> Result<(), String> {
        let all = self.matmul(self.hidden, self.hidden);
        if !all.has_scales() || self.format.output() != ElementType::BF16 {
            return Err("experts need a format with group scales and BF16 results".into());
        }
        if self.cores != 1 && self.cores != 4 {
            return Err(format!(
                "{} cores are not supported: use 1 or 4",
                self.cores
            ));
        }
        if self.experts < self.cores && self.shared == 0 {
            return Err("each core needs an expert".into());
        }
        if self.shared > 0 && !self.inner.is_multiple_of(self.cores) {
            return Err("the cores cannot divide the inner channels of a shared expert".into());
        }
        for part in self.parts() {
            part.gate_up.check()?;
            part.down.check()?;
        }
        if !self
            .hidden
            .is_multiple_of(self.cores * BEAT_BYTES / BF16_BYTES)
        {
            return Err("the cores cannot divide the output into full beats".into());
        }
        Ok(())
    }

    fn header(&self) -> Result<Module, String> {
        let bf16 = |name: &str, shape| Argument {
            name: name.into(),
            element: ElementType::BF16,
            shape,
        };
        let slots = self.experts + self.shared;
        let scales = vec![slots, SCALES, BEAT_BYTES / BF16_BYTES];
        let mut inputs = vec![bf16("x", vec![1, self.hidden]), bf16("scales", scales)];
        for part in self.parts() {
            for (matmul, name) in [(part.gate_up, "gate_up"), (part.down, "down")] {
                inputs.push(matmul.weights_argument(&format!("{name}{}", part.name)));
                let scales = matmul.scales_argument(&format!("{name}_scales{}", part.name));
                inputs.push(scales.ok_or("the format has no scales")?);
            }
        }
        let mut outputs = vec![bf16("y", vec![1, self.hidden])];
        if self.cores > 1 {
            outputs.push(bf16("sums", vec![self.cores, self.hidden]));
        }
        let mut constants = self.constants();
        constants.extend(function_table(Function::Silu));
        Ok(Module {
            name: "experts".into(),
            ocm: OCM_START..OCM_END,
            inputs,
            outputs,
            shared: shared_regions(exchange_registers(self.cores)),
            constants,
            fixed: Vec::new(),
            pointers: None,
            link: None,
            cores: Vec::new(),
        })
    }

    /// The constants of all matmuls. The table for SiLU is after them.
    fn constants(&self) -> Vec<u8> {
        self.matmul(self.hidden, self.hidden).constants()
    }

    pub fn module(&self) -> Result<Module, String> {
        self.check()?;
        let mut module = self.header()?;
        for core in 0..self.cores {
            let mut kernel = Kernel::default();
            self.lower(&mut kernel, &module, core)?;
            let core = schedule(&module, &kernel)?;
            module.cores.push(core);
        }
        Ok(module)
    }

    fn lower(&self, kernel: &mut Kernel, module: &Module, core: u32) -> Result<(), String> {
        kernel.next_segment();
        let constants = module.pointer(PARAMS)?;
        let x = place(kernel, SDMA_UNITS[1], pointers(module, "x")?)?;
        let all = self.matmul(self.hidden, self.hidden);
        let x = all.load_input(kernel, x, ONE_ROW, None, false)?;
        let table_at = self.constants().len() as u32;
        let table = load_silu_table(kernel, constants, table_at)?;
        let scales = self.load_scales(kernel, module)?;

        let mut parts = self.parts();
        parts.retain(|part| part.core == core);
        // The weights and the other data of the parts have equal shares of OCM.
        let share = kernel.free_bytes() / parts.len() as u32;
        let results = (2 * 2 * self.inner + 2 * self.inner + 2 * self.hidden) * BF16_BYTES;
        let weights = share.saturating_sub(results) / 3;
        let mut sum: Option<Tensor> = None;
        for (index, part) in parts.iter().enumerate() {
            let scale = |which| {
                let address = scales.address + (part.slot * SCALES + which) * BEAT_BYTES;
                read(scales, View::line(address, BF16_BYTES))
            };
            let places = |name: &str, input, weight_bytes| -> Result<Places, String> {
                Ok(Places {
                    input: Input::Ocm(input),
                    weights: pointers(module, &format!("{name}{}", part.name))?,
                    scales: Some(pointers(module, &format!("{name}_scales{}", part.name))?),
                    constants: Some(constants),
                    constants_at: 0,
                    activation: None,
                    keep: Some(Keep::Segment),
                    output: None,
                    weight_bytes,
                    load_bytes: self.load_bytes,
                })
            };
            let from = places("gate_up", x, 2 * weights)?;
            let factors = part.gate_up.lower(kernel, &from, ONE_ROW, 0)?;
            let gate = SiluGate {
                input: factors.output.ok_or("the factors are not in OCM")?,
                scale: Some(scale(0)),
                rows: ONE_ROW,
                width: part.down.inputs,
                table: table.clone(),
                unit: index as u32,
                keep: Some(Keep::Segment),
                output: None,
            };
            let gated = gate.lower(kernel)?.ok_or("the products are not in OCM")?;
            let from = places("down", gated, weights)?;
            let result = part.down.lower(kernel, &from, ONE_ROW, 0)?;
            let result = result.output.ok_or("the results are not in OCM")?;
            let whole = |tensor: Tensor| self.part_of(tensor, 0, self.hidden);
            let next = kernel.tensor(self.hidden * BF16_BYTES)?;
            let mut inputs = vec![whole(result), scale(1)];
            inputs.extend(sum.map(whole));
            let job = VectorJob {
                op: match sum {
                    Some(_) => VectorOp::MultiplyAdd,
                    None => VectorOp::Multiply,
                },
                inputs,
                output: write(next, whole(next).view),
            };
            kernel.push(pick(&TENG_UNITS, index as u32), Job::Vector(job));
            sum = Some(next);
        }
        let sum = sum.ok_or("a core has no expert")?;
        if self.cores == 1 {
            return self.store(kernel, module, ("y", 0), self.part_of(sum, 0, self.hidden));
        }
        let own = core * self.hidden;
        self.store(
            kernel,
            module,
            ("sums", own),
            self.part_of(sum, 0, self.hidden),
        )?;
        self.add_sums(kernel, module, core)
    }

    /// Consecutive BF16 elements of a tensor.
    fn part_of(&self, tensor: Tensor, first: u32, elements: u32) -> Read {
        let address = tensor.address + first * BF16_BYTES;
        read(tensor, View::line(address, elements * BF16_BYTES))
    }

    fn load_scales(&self, kernel: &mut Kernel, module: &Module) -> Result<Tensor, String> {
        let bytes = (self.experts + self.shared) * SCALES * BEAT_BYTES;
        let from = place(kernel, SDMA_UNITS[0], pointers(module, "scales")?)?;
        let scales = kernel.tensor(bytes)?;
        let load = Job::Load {
            from: from.address(),
            offset: Some(from.offset.id),
            after: None,
            source: View::line(0, bytes),
            to: write(scales, View::line(scales.address, bytes)),
        };
        kernel.push(SDMA_UNITS[0], load);
        Ok(scales)
    }

    /// Write elements to an output, from the position in `to`.
    fn store(
        &self,
        kernel: &mut Kernel,
        module: &Module,
        to: (&str, u32),
        from: Read,
    ) -> Result<(), String> {
        let output = place(kernel, SDMA_UNITS[0], pointers(module, to.0)?)?;
        let target = View::line(to.1 * BF16_BYTES, from.view.line_bytes);
        let store = Job::Store {
            from,
            to: output.address(),
            offset: Some(output.offset.id),
            target,
        };
        kernel.push(SDMA_UNITS[0], store);
        Ok(())
    }

    /// Add the sums of all cores. Each core calculates its part of the output.
    fn add_sums(&self, kernel: &mut Kernel, module: &Module, core: u32) -> Result<(), String> {
        kernel.next_segment();
        let done = exchange(kernel, module, core, self.cores, 1)?;
        let from = place(kernel, SDMA_UNITS[1], pointers(module, "sums")?)?;
        let width = self.hidden / self.cores;
        let bytes = width * BF16_BYTES;
        let mut sum: Option<Tensor> = None;
        for other in 0..self.cores {
            let part = kernel.tensor(bytes)?;
            let at = (other * self.hidden + core * width) * BF16_BYTES;
            let load = Job::Load {
                from: from.address(),
                offset: Some(from.offset.id),
                after: Some(done),
                source: View::line(at, bytes),
                to: write(part, View::line(part.address, bytes)),
            };
            kernel.push(pick(&SDMA_UNITS, other), load);
            let Some(old) = sum else {
                sum = Some(part);
                continue;
            };
            let next = kernel.tensor(bytes)?;
            let add = VectorJob {
                op: VectorOp::Add,
                inputs: vec![self.part_of(old, 0, width), self.part_of(part, 0, width)],
                output: write(next, View::line(next.address, bytes)),
            };
            kernel.push(TENG_UNITS[0], Job::Vector(add));
            sum = Some(next);
        }
        let sum = sum.ok_or("the kernel has no cores")?;
        self.store(
            kernel,
            module,
            ("y", core * width),
            self.part_of(sum, 0, width),
        )
    }
}
