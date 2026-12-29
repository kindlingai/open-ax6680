//! Kernels in the kernel language.
use ax_sim::timing::{simulate, Costs};
use ax_tinyc::asm::{write_axmodel, Module};
use ax_tinyc::compile::{FloatType, Format, MatMul, Source};
use ax_tinyc::kernels::{ECHO, MATMUL_NVFP4};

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
