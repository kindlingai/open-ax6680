use ax_sim::link::Fabric;
use ax_tinyc::asm::{self, LinkStatement, Module};
use ax_tinyc::compile::Source;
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
    "all_reduce_halving.axk",
    "all_reduce_exchange.axk"
];

fn read(name: &str) -> Result<String, String> {
    let file = FILES.iter().find(|(file, _)| *file == name);
    Ok(file.ok_or_else(|| format!("no file {name}"))?.1.into())
}

/// The modules of all chips. `size` is the parameter that sets the number of chips.
fn modules(file: &str, chips: usize, size: &str, channels: u32) -> Vec<Module> {
    let source = Source::with_files(&read(file).expect(file), &read).expect(file);
    let mut out = Vec::new();
    for rank in 0..chips {
        let (rank, channels) = (format!("rank={rank}"), format!("channels={channels}"));
        let module = source.module(&[size, &rank, &channels, "lines=3", "width=2"]);
        out.push(module.unwrap_or_else(|e| panic!("{file} {size} {rank}: {e}")));
    }
    out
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
    run(&mut fabric, modules, seed, name, &expected)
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
    run(&mut fabric, modules, seed, name, &expected)
}

fn run(
    fabric: &mut Fabric,
    modules: &[Module],
    seed: u64,
    name: &str,
    expected: &[u8],
) -> Result<(), String> {
    fabric.run(modules, 2, &mut random(seed))?;
    for chip in 0..modules.len() {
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
        ("channel 0 {\n}\nchannel 0 {\n}", "has channel 0 already"),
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
        ("segment {\na = load x\n}\nchannel 0 {\n}", "no segments"),
    ] {
        let source = format!("kernel k\ninput x bf16[2, 64]\nchip 0\nsignal s\n{lines}\n");
        let error = Source::parse(&source).and_then(|s| s.module(&[]));
        let error = error.expect_err(lines);
        assert!(error.contains(reason), "{lines}: {error}");
    }
}
