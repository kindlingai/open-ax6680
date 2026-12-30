//! Kernels in the kernel language.
use ax_sim::timing::{simulate, Costs};
use ax_tinyc::asm::{pointer_names, write_axmodel, Module, PARAMS};
use ax_tinyc::axmodel::{core_programs, find_core_streams};
use ax_tinyc::compile::{FloatType, Format, MatMul, Source};
use ax_tinyc::isa::Decoded;
use ax_tinyc::kernels::{ECHO, EXPERT_SLOTS_NVFP4, MATMUL_NVFP4, QWEN4_RESIDENT};
use ax_tinyc::regs::system_dma;
use std::collections::HashSet;

const SIZES: [&str; 4] = ["n_cores=4", "batch=64", "inputs=2048", "outputs=4096"];

fn time(module: &Module) -> f64 {
    let axmodel = write_axmodel(module).expect("a kernel");
    simulate(&axmodel, &Costs::AX8860P).expect("a time").total
}

#[test]
fn a_matmul_is_as_fast_as_the_built_in_one() {
    let matmul = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::Nvfp4 {
            results: FloatType::Bf16,
        },
        codes: None,
    };
    let source = Source::parse(MATMUL_NVFP4).expect("a source");
    let ratio =
        time(&source.module(&SIZES).expect("a module")) / time(&matmul.module().expect("a module"));
    assert!(ratio < 1.01, "{ratio}");
}

/// A source with one segment, and part of the error that it must give.
#[test]
fn incorrect_sources_give_the_line_and_the_reason() {
    for (segment, error) in [
        ("a = load y", "line 7: no value has the name y"),
        ("a = load x[0..9]", "line 7: 0..9 is not in 0..8"),
        (
            "out[:] = store x",
            "line 7: a unit can use only data in OCM",
        ),
        (
            "a = load x\n b = teng.mul(a[..4], a)",
            "line 8: an operand is bf16[4]",
        ),
        ("buffer a bf16[1 << 26]", "line 7: tensors need"),
        (
            "a = load x on sdma[2]",
            "line 7: sdma[2] cannot run this job",
        ),
    ] {
        let source = format!(
            "kernel k\nparam n = 8 in 8..=64 step 8\ninput x bf16[n]\noutput out bf16[n]\n\n\
             segment {{\n {segment}\n}}"
        );
        let found = Source::parse(&source)
            .and_then(|s| s.module(&[]))
            .map(|_| ());
        let found = found.expect_err(segment);
        assert!(found.contains(error), "{segment}: {found}");
    }
}

#[test]
fn a_definition_must_have_a_name_and_a_valid_value() {
    let source = Source::parse(MATMUL_NVFP4).expect("a source");
    for definition in ["batch=0", "inputs=1000", "n_cores=2", "rows=4", "batch"] {
        assert!(source.params(&[definition]).is_err(), "{definition}");
    }
}

#[test]
fn cores_that_exchange_data_must_stop_together() {
    let source = Source::parse(ECHO).expect("a source");
    for cores in ["n_cores=1", "n_cores=4"] {
        let module = source.module(&[cores]).expect("a module");
        write_axmodel(&module).expect("a kernel");
    }
    let own_flag = ECHO.replace("while run[0]", "while data[0]");
    let source = Source::parse(&own_flag).expect("a source");
    let error = source.module(&["n_cores=4"]).map(|_| ()).expect_err("own");
    assert!(
        error.contains("all cores must have the same flag"),
        "{error}"
    );
}

/// A kernel that gets its commands and its addresses from DRAM.
const COMMANDS: &str = "kernel k
cores 4
input unused s32[8]
output command s32[8]
output addresses s32[1, 2]
if core == 0 {
    segment until go[0] {
        keep go = load unused
        command[:] = store go
    }
}
segment {
    exchange
    keep words = load command
    keep table = load addresses
}
when words[1] {
    segment {
        let block = bf16[4, 64] at table[0, :]
        a = load block[core, :]
        b = teng.add(a, a)
        block[core, :] = store b
    }
}
repeat 100 while words[0]
";

#[test]
fn commands_and_addresses_come_from_dram() {
    let build = |source: &str| {
        let module = Source::parse(source)?.module(&[])?;
        write_axmodel(&module).map(|_| ())
    };
    build(COMMANDS).expect("a kernel");
    for (from, to, error) in [
        ("] at table[0, :]", "]", "expected at"),
        ("at table[0, :]", "at words", "two s32 elements"),
        ("at table[0, :]", "at table", ""),
        (
            "    segment {\n        let",
            "    segment {\n        exchange\n        let",
            "",
        ),
        ("when words[1]", "when table[0, :]", "one s32 element"),
        (
            "when words[1] {",
            "when words[2] {\n segment {\n again = load addresses\n }\n }\n when words[1] {",
            "",
        ),
        (
            "segment until go[0] {",
            "segment until go {",
            "one s32 element",
        ),
    ] {
        assert!(COMMANDS.contains(from), "{from}");
        let result = build(&COMMANDS.replacen(from, to, 1));
        match error {
            "" => result.expect(to),
            _ => assert!(result.expect_err(to).contains(error), "{to}"),
        }
    }
}

#[test]
fn a_when_can_be_in_another_when() {
    let source = COMMANDS
        .replace("when words[1] {", "when words[2] {\nwhen words[1] {")
        .replace(
            "\nrepeat",
            "\nsegment {\nagain = load addresses\n}\n}\nrepeat",
        );
    let module = Source::parse(&source).expect("a source");
    let module = module.module(&[]).expect("a module");
    let axmodel = write_axmodel(&module).expect("a kernel");

    // The other program of the core can read a register until the next barrier.
    for core in find_core_streams(&axmodel).expect("the cores") {
        for program in core_programs(&axmodel, &core).expect("the programs") {
            let mut tested = HashSet::new();
            for inst in program.insts {
                match inst {
                    Decoded::Barrier => tested.clear(),
                    Decoded::BranchZ { gpr, .. } => {
                        tested.insert(gpr);
                    }
                    Decoded::Ldm { gpr_start, .. } => assert!(!tested.contains(&gpr_start)),
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn a_kept_tensor_belongs_to_the_block_that_has_its_segment() {
    // Each block needs more than half of OCM.
    let source = "kernel k
input x u8[1024]
output y u8[1024]
def copy() {
    segment {
        keep buffer big u8[4 * 1024 * 1024]
        big[..1024] = load x
    }
    segment {
        y[:] = store big[..1024]
    }
}
copy()
copy()
";
    let build = |source: &str| Source::parse(source)?.module(&[]).map(|_| ());
    build(source).expect("the second group uses the memory of the first");
    let outside = format!("{source}segment {{\n    y[:] = store big[..1024]\n}}\n");
    let error = build(&outside).expect_err("a name of the group");
    assert!(error.contains("no value has the name big"), "{error}");
}

#[test]
fn the_resident_kernel_compiles_for_all_batches() {
    let source = Source::parse(QWEN4_RESIDENT).expect("a source");
    let small = ["n_cores=1", "experts=3", "vocabulary=6144", "drafter=0"];
    for definitions in [&[][..], &["batch=1"], &small] {
        let module = source.module(definitions).expect("a module");
        write_axmodel(&module).expect("a kernel");
    }
}

#[test]
fn a_vector_operand_can_have_one_element_for_each_row() {
    let build = |factor: &str| {
        let source = format!(
            "kernel k\ninput x bf16[4, 64]\noutput y bf16[4, 64]\nsegment {{\n a = load x\n \
             b = teng.mul(a, a[{factor}])\n y[:] = store b\n}}"
        );
        Source::parse(&source)?.module(&[]).map(|_| ())
    };
    for factor in ["0, 0", "0, :", ":, ..1"] {
        build(factor).expect(factor);
    }
    for factor in ["..3, ..1", ":, ..2", "..2, :"] {
        let error = build(factor).expect_err(factor);
        assert!(error.contains("an operand is"), "{factor}: {error}");
    }
}

#[test]
fn a_lookup_gives_four_weights_for_each_code() {
    let build = |codes: &str, weights: &str| {
        let source = format!(
            "kernel k\ninput t u8[512]\ninput c u8[{codes}]\noutput y fp4[{weights}]\n\
             segment {{\n table = load t\n codes = load c\n buffer w fp4[{weights}]\n \
             w[:] = teng.lookup(table, codes)\n y[:] = store w\n}}"
        );
        Source::parse(&source)?.module(&[]).map(|_| ())
    };
    build("128, 512", "128, 2048").expect("one row for all codes");
    build("256, 512", "256, 2048").expect("more codes than one row can have");
    let error = build("128, 512", "128, 1024").expect_err("two weights for each code");
    assert!(error.contains("the target is"), "{error}");
}

#[test]
fn a_sum_gives_one_value_for_each_row() {
    let build = |rows: &str, shape: &str| {
        let source = format!(
            "kernel k\ninput x fp32[4, 64]\noutput y fp32[{shape}]\nsegment {{\n a = load x\n \
             buffer b fp32[{shape}]\n b[:] = teng.sum_squares(a[{rows}, :])\n y[:] = store b\n}}"
        );
        Source::parse(&source)?.module(&[]).map(|_| ())
    };
    build("..2", "2, 1").expect("two rows");
    build(":", "4, 1").expect("four rows");
    let error = build("0", "1, 1").expect_err("one row");
    assert!(error.contains("a sum needs two rows or more"), "{error}");
}

const RESIDENT: &str = "kernel k
param batch = 2 in 1..=8
cores 4
resident {
    run small = \"product_nvfp4.axk\" (n_cores = 4, batch, outputs = 512)
    run mix = \"hyper_mix_nvfp4.axk\" (batch)
    run sums = \"expert_slots_nvfp4.axk\" (batch, experts = 3)
}
";

#[test]
fn a_resident_block_gives_each_kernel_its_own_words() {
    let source = Source::parse(RESIDENT).expect("a source");
    for group in 1..=3 {
        let definitions = [format!("command_group={group}")];
        let definitions = [definitions[0].as_str()];
        let commands = source.commands(&definitions).expect("commands");
        let names: Vec<_> = commands.commands.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["small", "mix", "sums"]);
        let mut words = vec![0, 1, 2];
        for command in &commands.commands {
            assert_eq!(command.table % 2, 0);
            words.extend(command.select.last());
            words.extend([command.table, command.table + 1]);
            words.extend(command.flags.iter().flat_map(|f| f.word..f.word + f.count));
        }
        let used = words.len();
        words.sort_unstable();
        words.dedup();
        assert_eq!(
            words.len(),
            used,
            "two parts of a command use the same word"
        );
        assert!(words.iter().all(|w| *w < commands.words));
        let module = source.module(&definitions).expect("a module");
        write_axmodel(&module).expect("a kernel");
    }
}

#[test]
fn the_resident_kernel_clears_the_command_with_zeros() {
    let module = Source::parse(RESIDENT).expect("a source");
    let module = module.module(&[]).expect("a module");
    let names = pointer_names(&module);
    let pointer = names.iter().position(|n| n == PARAMS).expect("constants") as u32 * 8;

    // Core 0 loads the zeros before the constants of all commands.
    let streams = module.cores[0].code.iter().flat_map(|c| &c.streams);
    let mut from_constants = false;
    let start = streams.flat_map(|s| &s.insts).find_map(|inst| {
        match inst.decode().expect("an instruction") {
            Decoded::Ldm { offset_4b, .. } => {
                from_constants = offset_4b * 4 == pointer;
                None
            }
            Decoded::Ldi { addr, value, .. } if addr == system_dma::ADDRESS && from_constants => {
                Some(value as usize)
            }
            _ => None,
        }
    });
    let start = start.expect("a load of a constant");
    assert_eq!(module.constants[start..start + 32], [0; 32]);
}

#[test]
fn incorrect_resident_blocks_give_the_reason() {
    for (from, to, error) in [
        ("resident {", "if 1 {", "run must be in a resident block"),
        ("run mix", "run small", "the name small is in use"),
        (
            "outputs = 512",
            "outputs = 512, width = 1",
            "no parameter width",
        ),
        ("n_cores = 4", "n_cores = 1", "command small: cores = 1"),
        (
            "resident {",
            "input x s32[8]\nresident {",
            "no tensors and segments of its own",
        ),
        (
            "    run sums",
            "    run state = \"recurrent_state_bf16.axk\" (inputs = 272)\n    run sums",
            "inputs",
        ),
        (
            "    run sums",
            "    resident {\n    }\n    run sums",
            "cannot be in another one",
        ),
    ] {
        assert!(RESIDENT.contains(from), "{from}");
        let source = Source::parse(&RESIDENT.replacen(from, to, 1)).expect(to);
        let found = source.module(&[]).map(|_| ()).expect_err(to);
        assert!(found.contains(error), "{to}: {found}");
    }
    let source = Source::parse(EXPERT_SLOTS_NVFP4).expect("a source");
    let found = source.module(&[]).map(|_| ()).expect_err("flags");
    assert!(found.contains("can have flags"), "{found}");
}

#[test]
fn microcode_does_not_replace_the_pointers_of_many_inputs() {
    let source = "kernel k
for i in 0..200 {
    input x[i] u8[1024]
}
output y u8[1024]
segment {
    last = load x[199]
    y[:] = store last
}
";
    let module = Source::parse(source).expect("a source");
    let mut module = module.module(&[]).expect("a module");
    write_axmodel(&module).expect("a kernel");
    module.cores[0].code[0].ocm[0] = 0x800;
    let error = write_axmodel(&module).expect_err("an overlap");
    assert!(error.contains("DRAM pointers"), "{error}");
}
