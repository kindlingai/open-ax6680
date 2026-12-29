//! Joins matmuls in one kernel. Each stage is a segment of the kernel, so its microcode and its
//! tensors replace those of the stage before it.

use super::function::Function;
use super::kernel::{Exchange, Job, Kernel, Tensor, TensorId, OCM_END, OCM_START};
use super::matmul::{Input, Keep, MatMul, Places, SDMA_UNITS};
use super::schedule::schedule;
use super::vector::function_table;
use crate::asm::{
    pointer_names, Argument, ArgumentPointers, ElementType, Module, SharedRegion,
    CORE_SHARED_MEMORY, PARAMS,
};
use std::collections::{HashMap, HashSet};

/// A calculation on the results of a matmul, in the same segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    /// SiLU of the first half of the outputs, times the second half. The weights of the first
    /// half are the gate, and those of the second half are the other factor.
    SiluGate,
}

/// A matmul and the names of its data. Stages with the same input name share the input.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub matmul: MatMul,
    /// An argument of the kernel, or the output of an earlier stage.
    pub input: String,
    pub weights: String,
    /// The group scales, if the format of the matmul has them.
    pub scales: Option<String>,
    pub activation: Option<Activation>,
    pub output: String,
}

impl Stage {
    /// Data that the stage reads from the constants of the kernel.
    fn constants(&self) -> Vec<u8> {
        let mut constants = self.matmul.constants();
        if let Some(Activation::SiluGate) = self.activation {
            constants.extend(function_table(Function::Silu));
        }
        constants
    }

    fn output_argument(&self) -> Result<Argument, String> {
        let mut output = self.matmul.output_argument(&self.output);
        if let Some(Activation::SiluGate) = self.activation {
            if output.element != ElementType::BF16 {
                return Err(format!(
                    "the activation of {} needs BF16 results",
                    self.output
                ));
            }
            // Each core has the results for only a part of the outputs.
            if self.matmul.cores != 1 {
                return Err(format!("the activation of {} needs one core", self.output));
            }
            output.shape[1] /= 2;
        }
        Ok(output)
    }

    /// Bytes of OCM for each row that the activation uses.
    fn activation_row(&self, output: &Argument) -> u32 {
        // One tensor for SiLU of the gate, and one for the product.
        let tensors = self.activation.map_or(0, |Activation::SiluGate| 2);
        tensors * output.bytes() as u32 / self.matmul.batch
    }
}

/// Matmuls that run one after the other in one launch.
#[derive(Clone, Debug, PartialEq)]
pub struct Fused {
    pub name: String,
    pub stages: Vec<Stage>,
    /// Stage outputs that the kernel writes to DRAM. A core cannot read the OCM of another core,
    /// so with more than one core, a stage can only use an earlier output that is in this list.
    pub outputs: Vec<String>,
}

/// Shared sync registers for each core, and the one that an exchange uses. The vendor compiler
/// has one register for each TENG and SDMA unit, and `SDMA1` is the last of them.
const SHARED_REGISTERS: u32 = 6;
const EXCHANGE_REGISTER: u32 = 5;
/// The vendor compiler reserves the registers of four cores in all kernels that use them.
const RESERVED_REGISTERS: u32 = 4 * SHARED_REGISTERS;
const SHARED_REGISTER_BYTES: u64 = 2;

/// Sync registers that a kernel for `cores` cores declares.
pub(super) fn exchange_registers(cores: u32) -> u32 {
    if cores > 1 {
        RESERVED_REGISTERS
    } else {
        0
    }
}

/// Memory that each kernel of the vendor compiler declares.
pub(super) fn shared_regions(sync_registers: u32) -> Vec<SharedRegion> {
    let region = |name: &str, bytes, kind| SharedRegion {
        name: name.into(),
        bytes,
        kind,
    };
    let mut regions = vec![region("shmem", 6 << 20, 2)];
    if sync_registers > 0 {
        let bytes = SHARED_REGISTER_BYTES * u64::from(sync_registers);
        regions.push(region(CORE_SHARED_MEMORY, bytes, 3));
    }
    regions
}

/// Add an argument. Stages that use the same argument must agree on its shape.
fn add_argument(arguments: &mut Vec<Argument>, new: Argument) -> Result<(), String> {
    match arguments.iter().find(|a| a.name == new.name) {
        Some(old) if *old != new => Err(format!(
            "stages use {} as {:?} and as {:?}",
            new.name, old.shape, new.shape
        )),
        Some(_) => Ok(()),
        None => {
            arguments.push(new);
            Ok(())
        }
    }
}

impl Fused {
    fn cores(&self) -> Result<u32, String> {
        let first = self.stages.first().ok_or("a kernel needs a stage")?;
        Ok(first.matmul.cores)
    }

    fn is_used_after(&self, name: &str, stage: usize) -> bool {
        self.stages[stage + 1..].iter().any(|s| s.input == name)
    }

    /// The module without code, and the start of the constants of each stage.
    fn header(&self) -> Result<(Module, Vec<u32>), String> {
        let cores = self.cores()?;
        let mut module = Module {
            name: self.name.clone(),
            ocm: OCM_START..OCM_END,
            inputs: Vec::new(),
            outputs: Vec::new(),
            shared: shared_regions(exchange_registers(cores)),
            constants: Vec::new(),
            fixed: Vec::new(),
            pointers: None,
            cores: Vec::new(),
            link: None,
        };
        let mut produced: HashMap<&str, Argument> = HashMap::new();
        let mut constants: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut starts = Vec::new();
        for (index, stage) in self.stages.iter().enumerate() {
            let matmul = &stage.matmul;
            matmul.check()?;
            if matmul.cores != cores {
                return Err("all stages must use the same number of cores".into());
            }
            let input = matmul.input_argument(&stage.input);
            match produced.get(stage.input.as_str()) {
                Some(output) if *output != input => {
                    return Err(format!(
                        "{} has the shape {:?}, but a stage reads {:?}",
                        stage.input, output.shape, input.shape
                    ));
                }
                Some(_) => {}
                None => add_argument(&mut module.inputs, input)?,
            }
            add_argument(&mut module.inputs, matmul.weights_argument(&stage.weights))?;
            let scales = stage.scales.as_deref();
            let scales = scales.and_then(|name| matmul.scales_argument(name));
            if scales.is_some() != stage.scales.is_some() || scales.is_some() != matmul.has_scales()
            {
                return Err(format!(
                    "the scales of {} do not agree with its format",
                    stage.output
                ));
            }
            if let Some(scales) = scales {
                add_argument(&mut module.inputs, scales)?;
            }
            let output = stage.output_argument()?;
            let stored = self.outputs.contains(&stage.output);
            let used = self.is_used_after(&stage.output, index);
            if used && cores > 1 && !stored {
                return Err(format!(
                    "{} must be an output of the kernel, because other cores read it",
                    stage.output
                ));
            }
            if !used && !stored {
                return Err(format!("nothing uses {}", stage.output));
            }
            if stored {
                module.outputs.push(output.clone());
            }
            if produced.insert(&stage.output, output).is_some() {
                return Err(format!("two stages write {}", stage.output));
            }
            let data = stage.constants();
            let next = module.constants.len() as u32;
            let start = *constants.entry(data.clone()).or_insert(next);
            if start == next {
                module.constants.extend(data);
            }
            starts.push(start);
        }
        for name in &self.outputs {
            if !produced.contains_key(name.as_str()) {
                return Err(format!("no stage writes {name}"));
            }
        }
        let mut names = HashSet::new();
        for name in pointer_names(&module) {
            if names.contains(&name) {
                return Err(format!("the name {name} has two uses"));
            }
            names.insert(name);
        }
        Ok((module, starts))
    }

    /// The kernel as an assembly module.
    pub fn module(&self) -> Result<Module, String> {
        let (mut module, constants) = self.header()?;
        for core in 0..self.cores()? {
            let kernel = self.lower(&module, &constants, core)?;
            let core = schedule(&module, &kernel)?;
            module.cores.push(core);
        }
        Ok(module)
    }

    fn lower(&self, module: &Module, constants: &[u32], core: u32) -> Result<Kernel, String> {
        let cores = self.cores()?;
        let mut kernel = Kernel::default();
        let mut in_ocm: HashMap<&str, Tensor> = HashMap::new();
        // Stage outputs that other cores can be writing.
        let mut unsynced: HashSet<&str> = HashSet::new();
        let mut exchanges = 0;
        for (index, stage) in self.stages.iter().enumerate() {
            kernel.next_segment();
            let extra = stage.activation_row(&stage.output_argument()?);
            let tiles = stage.matmul.row_tiles(kernel.free_bytes(), extra)?;
            let mut after = None;
            if unsynced.contains(stage.input.as_str()) {
                exchanges += 1;
                after = Some(exchange(&mut kernel, module, core, cores, exchanges)?);
                unsynced.clear();
            }
            // OCM holds one part of the batch at a time.
            let used_after = |name| tiles.len() == 1 && self.is_used_after(name, index);
            for (part, &rows) in tiles.iter().enumerate() {
                if part > 0 {
                    kernel.next_segment();
                }
                let input = match in_ocm.get(stage.input.as_str()) {
                    Some(&tensor) => Input::Ocm(tensor),
                    None => Input::Dram {
                        pointers: pointers(module, &stage.input)?,
                        // The first part waits for the other cores.
                        after: after.take(),
                        keep: used_after(&stage.input),
                    },
                };
                let stored = self.outputs.contains(&stage.output);
                let scales = stage.scales.as_ref();
                let places = Places {
                    input,
                    weights: pointers(module, &stage.weights)?,
                    scales: scales.map(|name| pointers(module, name)).transpose()?,
                    constants: (!module.constants.is_empty())
                        .then(|| module.pointer(PARAMS))
                        .transpose()?,
                    constants_at: constants[index],
                    activation: stage.activation,
                    keep: (cores == 1 && used_after(&stage.output)).then_some(Keep::Kernel),
                    output: stored
                        .then(|| pointers(module, &stage.output))
                        .transpose()?,
                    weight_bytes: u32::MAX,
                    load_bytes: 0,
                };
                if !stored && places.keep.is_none() {
                    return Err(format!(
                        "{} must be an output of the kernel, because its batch does not fit in OCM",
                        stage.output
                    ));
                }
                let result = stage.matmul.lower(&mut kernel, &places, rows, core)?;
                if used_after(&stage.input) {
                    in_ocm.insert(&stage.input, result.input);
                }
                match result.output {
                    Some(tensor) => {
                        in_ocm.insert(&stage.output, tensor);
                    }
                    // A core completes its own writes before the next segment starts.
                    None if cores == 1 => {}
                    None => {
                        unsynced.insert(&stage.output);
                    }
                }
            }
        }
        Ok(kernel)
    }
}

/// DRAM pointers of an argument or an output of the kernel.
pub(super) fn pointers(module: &Module, name: &str) -> Result<ArgumentPointers, String> {
    let mut arguments = module.inputs.iter().chain(&module.outputs);
    let argument = arguments
        .find(|a| a.name == name)
        .ok_or_else(|| format!("{name} is not in DRAM"))?;
    module.argument_pointers(argument)
}

/// Wait for the outputs of all cores. Returns the tensor that shows that the wait is complete.
pub(super) fn exchange(
    kernel: &mut Kernel,
    module: &Module,
    core: u32,
    cores: u32,
    count: u16,
) -> Result<TensorId, String> {
    let register = |core| (core * SHARED_REGISTERS + EXCHANGE_REGISTER) as u16;
    let done = kernel.tensor_id();
    let others = (0..cores).filter(|&other| other != core);
    let exchange = Exchange {
        base: module.pointer(CORE_SHARED_MEMORY)?,
        register: register(core),
        other_registers: others.map(register).collect(),
        count,
        done,
        clear: None,
        after_all: false,
    };
    kernel.push(SDMA_UNITS[0], Job::Exchange(exchange));
    Ok(done)
}
