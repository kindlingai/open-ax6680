use npu_client::protocol::DEFAULT_ADDRESS;
use npu_sim::server::Times;
use npu_sim::timing::{simulate, Costs, Launch, Report};
use std::io::Write;
use std::net::TcpListener;
use std::process::ExitCode;

const USAGE: &str =
    "usage: npu-sim [--launch <how>] [--set <cost>=<value>]... [--host-ms <ms>] <kernel.axmodel>...
       npu-sim serve [<address>:<port>] [--times <file> [--set <cost>=<value>]...]

Predicts the time of each kernel. With --host-ms, the kernels are one pass of a model and
the last lines give the wall time of a pass with that much host work.
  --launch   how the program starts a kernel: engine or interpreter for synchronous runs through
             these libraries, or queue for tasks that wait in the queue of the interpreter. The
             default is interpreter.
  --set      replace a cost of the timing model, in cycles of 1 ns. until_passes is the number of
             times that a segment with `until` runs, and its default is 1

serve runs kernels on the CPU for programs that use the npu-client library in place of
libax_sys.so, libax_engine.so and libax_interpreter.so. The programs find the server with the
variable NPU_SIM_SERVER=<host>:<port>. The default for both is 127.0.0.1:8860. With port 0, the
system selects a port. With --times, the file gets the name and the predicted time in us
of each run, with the branches that the run took.";

struct Args {
    costs: Costs,
    host_ms: Option<f64>,
    kernels: Vec<String>,
}

fn parse_number(text: &str) -> Result<f64, String> {
    text.parse().map_err(|_| format!("not a number: {text}"))
}

fn set_cost(costs: &mut Costs, setting: &str) -> Result<(), String> {
    let (name, number) = setting
        .split_once('=')
        .ok_or("--set needs <cost>=<value>")?;
    costs.set(name, parse_number(number)?)
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut out = Args {
        costs: Costs::MAIX2027,
        host_ms: None,
        kernels: Vec::new(),
    };
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--set" => set_cost(&mut out.costs, &value()?)?,
            "--launch" => {
                let launch = match value()?.as_str() {
                    "engine" => Launch::Engine,
                    "interpreter" => Launch::Interpreter,
                    "queue" => Launch::Queue,
                    other => return Err(format!("unknown launch: {other}")),
                };
                out.costs = out.costs.with_launch(launch);
            }
            "--host-ms" => out.host_ms = Some(parse_number(&value()?)?),
            option if option.starts_with('-') => return Err(format!("unknown option: {option}")),
            _ => out.kernels.push(arg),
        }
    }
    if out.kernels.is_empty() {
        return Err("no kernel given".into());
    }
    Ok(out)
}

fn print_report(path: &str, report: &Report) {
    let us = |cycles: f64| cycles / 1e3;
    println!("{path}: {:.1} us", us(report.total));
    println!("  launch      {:9.1} us", us(report.launch));
    for (core, cycles) in report.core_cycles.iter().enumerate() {
        println!("  core {core}      {:9.1} us", us(*cycles));
    }
    println!("  microcode   {:9.1} us", us(report.idma_busy));
    for (unit, busy) in &report.unit_busy {
        println!("  {:<4} busy   {:9.1} us", unit.name(), us(*busy));
    }
    let megabytes = report.dram_bytes / 1e6;
    println!(
        "  DRAM busy   {:9.1} us, {megabytes:.2} MB",
        us(report.dram_busy)
    );
}

fn run(args: &Args) -> Result<(), String> {
    let mut npu_ms = 0.0;
    for path in &args.kernels {
        let axmodel = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let report = simulate(&axmodel, &args.costs).map_err(|e| format!("{path}: {e}"))?;
        npu_ms += report.total / 1e6;
        print_report(path, &report);
    }
    if let Some(host_ms) = args.host_ms {
        let wall_ms = npu_ms + host_ms;
        println!("pass: NPU {npu_ms:.3} ms + host {host_ms:.3} ms = {wall_ms:.3} ms");
        println!("host share: {:.1}%", 100.0 * host_ms / wall_ms);
    }
    Ok(())
}

fn serve(mut words: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut address, mut file) = (DEFAULT_ADDRESS.to_string(), None);
    let mut costs = Costs::MAIX2027;
    while let Some(word) = words.next() {
        match word.as_str() {
            "--times" => {
                let path = words.next().ok_or("--times needs a file")?;
                file = Some(std::fs::File::create(&path).map_err(|e| format!("{path}: {e}"))?);
            }
            "--set" => set_cost(&mut costs, &words.next().ok_or("--set needs a value")?)?,
            option if option.starts_with('-') => return Err(format!("unknown option: {option}")),
            _ => address = word,
        }
    }
    let describe = |error: std::io::Error| format!("{address}: {error}");
    let listener = TcpListener::bind(&address).map_err(describe)?;
    println!("listening on {}", listener.local_addr().map_err(describe)?);
    // A program can wait for this line in a pipe.
    std::io::stdout().flush().map_err(describe)?;
    npu_sim::server::serve(&listener, file.map(|file| Times { file, costs })).map_err(describe)
}

fn finish(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let mut words = std::env::args().skip(1).peekable();
    if words.next_if(|word| word == "serve").is_some() {
        return finish(serve(words));
    }
    let args = match parse_args(words) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("{error}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    finish(run(&args))
}
