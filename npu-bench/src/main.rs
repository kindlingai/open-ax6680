//! Runs `.axmodel` kernels on a maix2027 device.
mod cases;
mod device;
mod replay;

use cases::{Case, Random, CASES};
use device::{Device, Kernel};
use npu_tinyc::asm::{write_axmodel, Module};
use npu_tinyc::axmodel::crc32_mpeg2;
use npu_tinyc::compile::Source;
use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage:
  npu-bench <model.axmodel> [runs]   measure the time of a kernel, with inputs of zeros
  npu-bench test [name]...           run kernels from the compiler, and compare their output
  npu-bench run <kernel.mxk> [-D <name>=<value>]...
                                    compile a kernel, and show its time and output checksums
  npu-bench replay <folder> <results> [runs]
                                    run saved launches, and compare their output
  npu-bench list                     show the names of the kernels for `test`";

const WARMUP_RUNS: usize = 5;
const BENCH_RUNS: usize = 50;
/// Kernels with a synchronization error can give correct output in most runs.
const TEST_RUNS: usize = 200;

/// Times of all runs in microseconds, from the shortest to the longest.
struct Times(Vec<f64>);

impl Times {
    fn new(mut times: Vec<f64>) -> Self {
        times.sort_by(f64::total_cmp);
        Self(times)
    }
}

impl std::fmt::Display for Times {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let at = |percent| self.0[(self.0.len() - 1) * percent / 100];
        write!(f, "min {:.1} med {:.1} p95 {:.1} us", at(0), at(50), at(95))
    }
}

fn timed_run(kernel: &mut Kernel) -> Result<f64, String> {
    let start = Instant::now();
    kernel.run()?;
    Ok(start.elapsed().as_secs_f64() * 1e6)
}

fn bench(device: &Device, path: &str, runs: usize) -> Result<(), String> {
    if runs == 0 {
        return Err("the number of runs must be 1 or more".into());
    }
    let axmodel = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut kernel = Kernel::load(device, &axmodel)?;
    for _ in 0..WARMUP_RUNS {
        kernel.run()?;
    }
    let mut times = Vec::new();
    for _ in 0..runs {
        times.push(timed_run(&mut kernel)?);
    }
    println!("{path}: {}", Times::new(times));
    Ok(())
}

/// Run a kernel with random inputs. Gives the checksums of its outputs and a list of errors.
fn check(device: &Device, name: &str, module: &Module) -> Result<(Vec<u32>, Vec<String>), String> {
    let mut kernel = Kernel::load(device, &write_axmodel(module)?)?;
    let mut random = Random::new(1);
    for (tensor, argument) in kernel.inputs.iter_mut().zip(&module.inputs) {
        if tensor.name != argument.name || tensor.data().len() as u64 != argument.bytes() {
            return Err(format!("the runtime has a different input {}", tensor.name));
        }
        random.fill(argument.element, tensor.data())?;
    }
    let mut times = Vec::new();
    let mut first: Vec<Vec<u8>> = Vec::new();
    let mut different = 0;
    for _ in 0..TEST_RUNS {
        // Output from the run before must not hide a write that did not occur.
        for output in &mut kernel.outputs {
            output.data().fill(0xa5);
        }
        times.push(timed_run(&mut kernel)?);
        let outputs = kernel.outputs.iter_mut();
        if first.is_empty() {
            first = outputs.map(|o| o.data().to_vec()).collect();
        } else if outputs.zip(&first).any(|(o, f)| o.data() != f) {
            different += 1;
        }
    }
    println!("{name}: {}", Times::new(times));
    let mut errors = Vec::new();
    if different > 0 {
        errors.push(format!("{different} runs gave different output"));
    }
    let sums: Vec<u32> = first.iter().map(|o| crc32_mpeg2(o)).collect();
    for tensor in kernel.inputs.iter().chain(&kernel.outputs) {
        if !tensor.guard_is_intact() {
            errors.push(format!("the kernel wrote after the end of {}", tensor.name));
        }
    }
    Ok((sums, errors))
}

/// Run one case. The result is a list of the errors that it found.
fn test(device: &Device, case: &Case) -> Result<Vec<String>, String> {
    let (sums, mut errors) = check(device, case.name, &(case.kernel)()?)?;
    if sums != case.outputs {
        errors.push(format!(
            "output checksums {sums:#010x?}, expected {:#010x?}",
            case.outputs
        ));
    }
    Ok(errors)
}

/// Compile and run a kernel in the kernel language.
fn run_source(device: &Device, args: &[String]) -> Result<bool, String> {
    let (path, rest) = args.split_first().ok_or(USAGE)?;
    let mut definitions = Vec::new();
    for pair in rest.chunks(2) {
        match pair {
            [flag, definition] if flag == "-D" => definitions.push(definition.as_str()),
            _ => return Err(USAGE.into()),
        }
    }
    let module = Source::read(path.as_ref()).and_then(|source| source.module(&definitions));
    let module = module.map_err(|e| format!("{path}: {e}"))?;
    let name = [&[path.as_str()], definitions.as_slice()]
        .concat()
        .join(" ");
    let (sums, errors) = check(device, &name, &module)?;
    println!("{name}: checksums {sums:08x?}");
    for error in &errors {
        println!("{name}: FAILED: {error}");
    }
    Ok(errors.is_empty())
}

fn test_all(device: &Device, names: &[String]) -> Result<bool, String> {
    if let Some(name) = names.iter().find(|n| CASES.iter().all(|c| c.name != **n)) {
        return Err(format!("no kernel has the name {name}"));
    }
    let mut good = true;
    for case in CASES {
        if !names.is_empty() && names.iter().all(|n| n != case.name) {
            continue;
        }
        // If the device stops, the last line shows the kernel.
        println!("{}", case.name);
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        let errors = test(device, case).map_err(|e| format!("{}: {e}", case.name))?;
        good &= errors.is_empty();
        for error in errors {
            println!("{}: FAILED: {error}", case.name);
        }
    }
    Ok(good)
}

fn run(args: &[String]) -> Result<bool, String> {
    let (command, rest) = args.split_first().ok_or(USAGE)?;
    if command == "list" {
        CASES.iter().for_each(|case| println!("{}", case.name));
        return Ok(true);
    }
    let device = Device::open()?;
    println!("runtime {}", device.version()?);
    if command == "test" {
        return test_all(&device, rest);
    }
    if command == "run" {
        return run_source(&device, rest);
    }
    let (names, rest) = match command.as_str() {
        "replay" if rest.len() >= 2 => rest.split_at(2),
        "replay" => return Err(USAGE.into()),
        _ => rest.split_at(0),
    };
    let runs = match rest {
        [] => BENCH_RUNS,
        [runs] => runs.parse().map_err(|e| format!("{runs}: {e}"))?,
        _ => return Err(USAGE.into()),
    };
    if let [folder, results] = names {
        return replay::replay_all(&device, folder, results, runs);
    }
    bench(&device, command, runs)?;
    Ok(true)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use npu_sim::exec::{Chip, Kernel, Memory, ADDRESS_UNIT};
    use npu_sim::fp8_e4m3_to_f32;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[test]
    fn all_cases_compile_and_have_random_inputs() {
        for case in CASES {
            let module = (case.kernel)().expect(case.name);
            write_axmodel(&module).expect(case.name);
            assert_eq!(case.outputs.len(), module.outputs.len(), "{}", case.name);
            for input in &module.inputs {
                let mut data = vec![0; input.bytes() as usize];
                let filled = Random::new(1).fill(input.element, &mut data);
                filled.expect(case.name);
            }
        }
    }

    /// Inputs and outputs of a case by name.
    type Tensors = HashMap<String, Vec<u8>>;

    /// Run a case in the simulator with the inputs of `npu-bench test`. Gives the checksums of the
    /// outputs, and all tensors.
    fn simulate(case: &Case) -> Result<(Vec<u32>, Tensors), String> {
        let mut memory = Memory::new();
        let module = (case.kernel)()?;
        let kernel = Kernel::from_axmodel(&write_axmodel(&module)?)?;
        let mut random = Random::new(1);
        let mut tensors = Tensors::new();
        let mut arguments = Vec::new();
        for region in kernel.inputs().iter().chain(kernel.outputs()) {
            let (address, _) = memory.alloc(region.bytes, ADDRESS_UNIT, false)?;
            arguments.push(address);
            let mut data = vec![0; region.bytes as usize];
            if let Some(input) = module.inputs.iter().find(|i| i.name == region.name) {
                random.fill(input.element, &mut data)?;
                memory.write(address, &data)?;
            }
            tensors.insert(region.name.clone(), data);
        }
        Chip::default().run(&kernel, &arguments, &mut memory)?;
        let mut sums = Vec::new();
        let addresses = &arguments[kernel.inputs().len()..];
        for (region, &address) in kernel.outputs().iter().zip(addresses) {
            let data = tensors.get_mut(&region.name).ok_or("no output")?;
            memory.read(address, data)?;
            sums.push(crc32_mpeg2(data));
        }
        Ok((sums, tensors))
    }

    /// The bf16 results of these cases go through a second product with group scales. There, the
    /// order of the additions in the device has an effect on the last bit.
    const NOT_EQUAL: [&str; 3] = [
        "fused_g128_gate_up_down",
        "experts_nvfp4_1c_3",
        "experts_nvfp4_4c_9",
    ];

    #[test]
    fn the_simulator_gives_the_output_of_the_device() {
        const THREADS: usize = 4;
        let next = AtomicUsize::new(0);
        let work = || {
            while let Some(case) = CASES.get(next.fetch_add(1, Ordering::Relaxed)) {
                let (sums, _) = simulate(case).expect(case.name);
                let known = NOT_EQUAL.contains(&case.name);
                assert_eq!(sums != case.outputs, known, "{}: {sums:x?}", case.name);
            }
        };
        thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(work);
            }
        });
    }

    fn bf16(bytes: &[u8]) -> Vec<f64> {
        let words = bytes.chunks_exact(2);
        let bits = words.map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
        bits.map(|b| f32::from_bits(b).into()).collect()
    }

    /// The product of NVFP4 weights and a vector.
    fn product(tensors: &Tensors, name: &str, expert: usize, x: &[f64]) -> Vec<f64> {
        const VALUES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        const GROUP: usize = 16;
        let weights = &tensors[&format!("{name}{expert}")];
        let scales = &tensors[&format!("{name}_scales{expert}")];
        let mut out = vec![0.0; 2 * weights.len() / x.len()];
        for (row, out) in out.iter_mut().enumerate() {
            for (column, value) in x.iter().enumerate() {
                let at = row * x.len() + column;
                let code = weights[at / 2] >> (4 * (at % 2)) & 0xf;
                let sign = if code < 8 { 1.0 } else { -1.0 };
                let scale = f64::from(fp8_e4m3_to_f32(scales[at / GROUP]));
                *out += value * sign * VALUES[(code & 7) as usize] * scale;
            }
        }
        out
    }

    #[test]
    fn experts_agree_with_a_calculation_in_f64() {
        const SCALES: usize = 32;
        let case = CASES.iter().find(|c| c.name == "experts_nvfp4_1c_3");
        let (_, tensors) = simulate(case.unwrap()).unwrap();
        let x = bf16(&tensors["x"]);
        let mut want = vec![0.0; x.len()];
        for (expert, scales) in bf16(&tensors["scales"]).chunks_exact(SCALES).enumerate() {
            let (scale, out_scale) = (scales[0], scales[SCALES / 2]);
            let both = product(&tensors, "gate_up", expert, &x);
            let (gates, ups) = both.split_at(both.len() / 2);
            let gated = gates.iter().zip(ups).map(|(gate, up)| {
                let gate = gate * scale;
                gate / (1.0 + (-gate).exp()) * scale * up
            });
            let down = product(&tensors, "down", expert, &gated.collect::<Vec<_>>());
            for (want, down) in want.iter_mut().zip(down) {
                *want += out_scale * down;
            }
        }
        let squares = |v: &mut dyn Iterator<Item = f64>| v.map(|v| v * v).sum::<f64>();
        let got = bf16(&tensors["y"]);
        let error = squares(&mut got.iter().zip(&want).map(|(g, w)| g - w));
        let ratio = (error / squares(&mut want.iter().copied())).sqrt();
        assert!(ratio < 0.01, "{ratio}");
    }
}
