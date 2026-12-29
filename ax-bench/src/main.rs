//! Runs `.axmodel` kernels on an AX8860P device.
mod cases;
mod device;

use ax_tinyc::asm::{write_axmodel, Module};
use ax_tinyc::axmodel::crc32_mpeg2;
use ax_tinyc::compile::Source;
use cases::{Case, Random, CASES};
use device::{Device, Kernel};
use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage:
  ax-bench <model.axmodel> [runs]   measure the time of a kernel, with inputs of zeros
  ax-bench test [name]...           run kernels from the compiler, and compare their output
  ax-bench run <kernel.axk> [-D <name>=<value>]...
                                    compile a kernel, and show its time and output checksums
  ax-bench list                     show the names of the kernels for `test`";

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
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let module = Source::parse(&text).and_then(|source| source.module(&definitions));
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
    let runs = match rest {
        [] => BENCH_RUNS,
        [runs] => runs.parse().map_err(|e| format!("{runs}: {e}"))?,
        _ => return Err(USAGE.into()),
    };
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
}
