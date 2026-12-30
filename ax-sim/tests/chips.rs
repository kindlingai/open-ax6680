use ax_sim::link::Fabric;
use ax_tinyc::asm::{self, LinkStatement, Module};
use ax_tinyc::compile::Source;
use ax_tinyc::isa::{Decoded, SyncOp};
use ax_tinyc::link::LinkInst;

/// A xorshift generator, so that a failure occurs again with the same seed.
fn random(seed: u64) -> impl FnMut(usize) -> usize {
    let mut state = seed + 1;
    move |choices| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % choices as u64) as usize
    }
}

macro_rules! files {
    ($($name:literal),*) => {
        &[$(($name, include_str!(concat!("../../ax-bench/kernels/", $name)))),*]
    };
}

const FILES: &[(&str, &str)] = files![
    "ring.axk",
    "pairs.axk",
    "all_gather_ring.axk",
    "all_reduce_ring.axk",
    "halving.axk",
    "all_reduce_halving.axk",
    "all_reduce_exchange.axk",
    "matmul.axk",
    "matmul_all_reduce.axk"
];

fn read(name: &str) -> Result<String, String> {
    let file = FILES.iter().find(|(file, _)| *file == name);
    Ok(file.ok_or_else(|| format!("no file {name}"))?.1.into())
}

fn source(text: &str) -> Source {
    Source::with_files(text, &read).expect("a source")
}

/// The modules of `chips` chips with the same parameters.
fn on_chips(source: &Source, chips: usize, definitions: &[&str]) -> Vec<Module> {
    let mut out = Vec::new();
    for rank in 0..chips {
        let rank = format!("rank={rank}");
        let module = source.module(&[definitions, &[&rank]].concat());
        out.push(module.unwrap_or_else(|e| panic!("{definitions:?} {rank}: {e}")));
    }
    out
}

/// The modules of all chips. `size` is the parameter that sets the number of chips.
fn modules(file: &str, chips: usize, size: &str, channels: u32) -> Vec<Module> {
    let source = source(&read(file).expect(file));
    let channels = format!("channels={channels}");
    on_chips(&source, chips, &[size, &channels, "lines=3", "width=2"])
}

fn bf16(value: usize) -> [u8; 2] {
    (((value as f32).to_bits() >> 16) as u16).to_le_bytes()
}

/// Run a sum two times and compare the memory of all chips with the correct result.
fn check_sum(modules: &[Module], seed: u64) -> Result<(), String> {
    let mut fabric = Fabric::new(modules)?;
    let name = &modules[0].inputs[0].name;
    let mut expected = Vec::new();
    for chip in 0..modules.len() {
        let data = fabric.buffer(chip, name).ok_or("no data")?;
        for (element, bytes) in data.chunks_exact_mut(2).enumerate() {
            bytes.copy_from_slice(&bf16(element % 5 + chip));
        }
    }
    let chips = modules.len();
    for element in 0..modules[0].inputs[0].bytes() as usize / 2 {
        // The second run adds the results of the first run.
        let sum: usize = (0..chips).map(|chip| element % 5 + chip).sum();
        expected.extend(bf16(chips * sum));
    }
    run(&mut fabric, modules.len(), seed, name, &expected)
}

/// Run an all-gather two times and compare the memory of all chips with the correct result.
fn check_gather(modules: &[Module], seed: u64) -> Result<(), String> {
    let mut fabric = Fabric::new(modules)?;
    let name = &modules[0].inputs[0].name;
    let bytes = modules[0].inputs[0].bytes() as usize;
    let part = bytes / modules.len();
    let expected: Vec<u8> = (0..bytes)
        .map(|at| (at % 7 + at / part + 1) as u8)
        .collect();
    for chip in 0..modules.len() {
        let own = chip * part..(chip + 1) * part;
        let data = fabric.buffer(chip, name).ok_or("no data")?;
        data[own.clone()].copy_from_slice(&expected[own]);
    }
    run(&mut fabric, modules.len(), seed, name, &expected)
}

fn run(
    fabric: &mut Fabric,
    chips: usize,
    seed: u64,
    name: &str,
    expected: &[u8],
) -> Result<(), String> {
    fabric.run(2, &mut random(seed))?;
    for chip in 0..chips {
        if *fabric.buffer(chip, name).ok_or("no data")? != expected {
            return Err(format!("chip {chip} has incorrect data"));
        }
    }
    Ok(())
}

type Check = fn(&[Module], u64) -> Result<(), String>;

/// A file, the parameter for the number of chips, valid values of it, and the check.
const KERNELS: &[(&str, &str, &[(usize, usize)], Check)] = &[
    (
        "all_gather_ring.axk",
        "chips",
        &[(2, 2), (4, 4), (5, 5)],
        check_gather,
    ),
    (
        "all_reduce_ring.axk",
        "chips",
        &[(2, 2), (4, 4), (5, 5)],
        check_sum,
    ),
    (
        "all_reduce_halving.axk",
        "rounds",
        &[(1, 2), (2, 4), (3, 8)],
        check_sum,
    ),
    (
        "all_reduce_exchange.axk",
        "rounds",
        &[(1, 2), (2, 4), (3, 8)],
        check_sum,
    ),
];

#[test]
fn collectives_give_correct_data_in_all_orders() {
    for (file, size, values, check) in KERNELS {
        for &(value, chips) in *values {
            for channels in [1, 2] {
                let modules = modules(file, chips, &format!("{size}={value}"), channels);
                for seed in 0..200 {
                    let result = check(&modules, seed);
                    result.unwrap_or_else(|e| panic!("{file} {chips} {channels} {seed}: {e}"));
                }
            }
        }
    }
}

/// Each instruction that puts events in order is necessary. The model must find the error when
/// one type of them is not there.
#[test]
fn the_model_finds_missing_synchronization() {
    let is_fence = |s: &LinkStatement| matches!(s.inst, LinkInst::Load { .. });
    let is_wait = |s: &LinkStatement| matches!(s.inst, LinkInst::Sync(sync) if sync.wait);
    let removed: [&dyn Fn(&LinkStatement) -> bool; 2] = [&is_fence, &is_wait];
    for (file, size) in [
        ("all_reduce_ring.axk", "chips=4"),
        ("all_reduce_halving.axk", "rounds=2"),
        ("all_reduce_exchange.axk", "rounds=2"),
    ] {
        for remove in removed {
            let mut modules = modules(file, 4, size, 2);
            for link in modules.iter_mut().filter_map(|m| m.link.as_mut()) {
                for channel in &mut link.channels {
                    channel.insts.retain(|s| !remove(s));
                }
            }
            assert!(
                (0..200).any(|seed| check_sum(&modules, seed).is_err()),
                "{file}"
            );
        }
    }
}

/// Each core gives its data to the next core two times, and after each time, the chips add their
/// data.
const TWO_SUMS: &str = "kernel two_sums
param n_cores = 4 in [1, 4]
param rank = 0
let rounds = 1
let channels = 2
cores n_cores
input x bf16[cores, 64]
output y bf16[cores, 64]
output z bf16[cores, 64]
chip rank
include \"halving.axk\"
let next = (core + 1) % cores
segment {
    a = load x[core]
    y[next, :] = store a
}
all_reduce(bf16[4, 1, 16 * cores] of y)
segment {
    b = load y[core]
    z[next, :] = store b
}
all_reduce(bf16[4, 1, 16 * cores] of z)
";

fn check_two_sums(modules: &[Module], cores: usize, seed: u64) -> Result<(), String> {
    const ROW: usize = 64;
    let mut fabric = Fabric::new(modules)?;
    let mut want = vec![0; cores * ROW];
    for chip in 0..2 {
        let data = fabric.buffer(chip, "x").ok_or("no data")?;
        for (element, bytes) in data.chunks_exact_mut(2).enumerate() {
            let value = element % 7 + 3 * chip;
            bytes.copy_from_slice(&bf16(value));
            // The second sum adds the same data from both chips.
            want[(element + 2 * ROW) % (cores * ROW)] += 2 * value;
        }
    }
    let want: Vec<u8> = want.into_iter().flat_map(bf16).collect();
    run(&mut fabric, 2, seed, "z", &want)
}

#[test]
fn cores_and_channels_run_in_turn() {
    let source = source(TWO_SUMS);
    for cores in [1, 4] {
        let mut modules = on_chips(&source, 2, &[&format!("n_cores={cores}")]);
        for seed in 0..200 {
            let result = check_two_sums(&modules, cores, seed);
            result.unwrap_or_else(|e| panic!("{cores} {seed}: {e}"));
        }
        // The cores must wait for the channels.
        for core in modules.iter_mut().flat_map(|m| &mut m.cores) {
            for program in &mut core.programs {
                program.statements.retain(|s| {
                    let sync = s.inst.decode().expect("an instruction");
                    !matches!(sync, Decoded::Sync(op) if op.wait && op.group == SyncOp::SHARED_GROUP)
                });
            }
        }
        assert!((0..200).any(|seed| check_two_sums(&modules, cores, seed).is_err()));
    }
}

#[test]
fn a_product_and_the_sum_of_all_chips_run_in_one_launch() {
    const ROWS: usize = 3;
    const INPUTS: usize = 512;
    const OUTPUTS: usize = 1024;
    /// FP4 codes and FP8 scales for the values that this test uses.
    const VALUES: [f32; 4] = [0.0, 0.5, 1.0, 1.5];
    const ONE: u8 = 0x38;
    let source = source(&read("matmul_all_reduce.axk").expect("a file"));
    let sizes = [
        format!("batch={ROWS}"),
        format!("inputs={INPUTS}"),
        format!("outputs={OUTPUTS}"),
    ];
    for (rounds, cores) in [(1, 4), (2, 1), (2, 4)] {
        let chips = 1 << rounds;
        let machine = [format!("rounds={rounds}"), format!("n_cores={cores}")];
        let all: Vec<&str> = sizes.iter().chain(&machine).map(String::as_str).collect();
        let modules = on_chips(&source, chips, &all);
        let mut fabric = Fabric::new(&modules).expect("chips");
        let mut next = random(rounds + cores);
        let mut want = vec![0.0; ROWS * OUTPUTS];
        for chip in 0..chips {
            let codes: Vec<usize> = (0..INPUTS * OUTPUTS).map(|_| next(VALUES.len())).collect();
            // Each row has few inputs that are not 0, so the sums are exact.
            let inputs: Vec<usize> = (0..ROWS * INPUTS)
                .map(|_| usize::from(next(64) == 0))
                .collect();
            for (at, want) in want.iter_mut().enumerate() {
                let x = &inputs[at / OUTPUTS * INPUTS..][..INPUTS];
                let w = &codes[at % OUTPUTS * INPUTS..][..INPUTS];
                *want += x
                    .iter()
                    .zip(w)
                    .map(|(&x, &w)| x as f32 * VALUES[w])
                    .sum::<f32>();
            }
            let packed = codes.chunks_exact(2).map(|w| (w[0] | w[1] << 4) as u8);
            *fabric.buffer(chip, "w").expect("w") = packed.collect();
            *fabric.buffer(chip, "x").expect("x") = inputs.into_iter().flat_map(bf16).collect();
            fabric.buffer(chip, "scales").expect("scales").fill(ONE);
        }
        let want: Vec<u8> = want
            .iter()
            .flat_map(|v| v.to_le_bytes()[2..].to_vec())
            .collect();
        for seed in 0..5 {
            let result = run(&mut fabric, chips, seed, "out", &want);
            result.unwrap_or_else(|e| panic!("{rounds} {cores} {seed}: {e}"));
        }
    }
}

/// The assembler keeps the names of the addresses in the text, and needs values for the kernel.
#[test]
fn channels_convert_both_ways() {
    let mut module = modules("all_reduce_halving.axk", 4, "rounds=2", 2).swap_remove(1);
    let text = asm::print(&module).expect("print");
    assert_eq!(asm::parse(&text).expect("parse"), module);
    assert!(asm::write_axmodel(&module).is_err());
    let link = module.link.as_mut().expect("link");
    link.bind(|of| Some(u64::from(of.chip) << 40 | of.name.len() as u64));
    let axmodel = asm::write_axmodel(&module).expect("assemble");
    let again = asm::read_axmodel(&axmodel).expect("disassemble");
    assert_eq!(again.link, module.link);
}

#[test]
fn incorrect_channels_give_the_reason() {
    for (lines, reason) in [
        ("channel 2 {\n}", "NeuLink has 2 channels"),
        ("channel 0 {\n}\nchannel 0 {\n}", "has a block here already"),
        ("channel 0 {\nawait s@1 >= 1\n}", "chip 0 cannot wait"),
        ("channel 0 {\npost s = 65536\n}", "cannot hold 65536"),
        ("channel 0 {\na = load x\n}", "must not be in a channel"),
        (
            "channel 0 {\nx[:]@1 = link.copy(x[:, 0])\n}",
            "is not possible",
        ),
        ("channel 0 {\nx[:]@1 = teng.add(x, x)\n}", "no job teng.add"),
        ("post s = 1", "must be in a channel"),
        ("segment {\na = load x@1\n}", "only a channel"),
        (
            "segment {\nkeep a = load y\n}\nwhen a[0] {\nsegment {\nb = load x\n}\nchannel 0 {\n}\n}",
            "not be in a when",
        ),
        (
            "segment {\nkeep a = load y\n}\nchannel 0 {\n}\nrepeat 2 while a[0]",
            "cannot have a repeat",
        ),
        ("let a = bf16[64] of x", "is not all data of bf16[2, 64]"),
    ] {
        let source = format!("kernel k\ninput x bf16[2, 64]\ninput y s32[8]\nchip 0\nsignal s\n{lines}\n");
        let error = Source::parse(&source).and_then(|s| s.module(&[]));
        let error = error.expect_err(lines);
        assert!(error.contains(reason), "{lines}: {error}");
    }
}
