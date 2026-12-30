//! Products with 4-bit weights and group scales.
use crate::simulator::{bf16, Simulator};
use ax_sim::fp8_e4m3_to_f32;
use ax_tinyc::asm::Module;
use ax_tinyc::compile::{FloatType, Format, MatMul, Source};
use ax_tinyc::pack_lut_fp8_e4m3;

const VALUES: [f32; 16] = [
    -8.0, -5.5, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.625, 1.125, 1.75, 2.5, 3.5, 5.0, 9.0,
];
const PRODUCT_OUTPUTS: usize = 128;
const GROUP: usize = 16;

/// Run a kernel. `inputs` has the data of each input of the module. The byte offsets stay 0.
fn run(module: &Module, inputs: &[&[u8]]) -> Vec<f32> {
    let mut simulator = Simulator::new(module);
    for (input, data) in module.inputs.iter().zip(inputs) {
        simulator.set(&input.name, data);
    }
    simulator.run();
    simulator.fp32(&module.outputs[0].name)
}

/// Activations, weight codes and scales, and the product of them.
struct Example {
    activations: Vec<u8>,
    codes: Vec<u8>,
    scales: Vec<u8>,
    product: Vec<f32>,
}

fn example(batch: usize, inputs: usize, outputs: usize) -> Example {
    // The values are small multiples of powers of two, so fp32 sums are exact.
    let activation = |row: usize, input: usize| ((row * 7 + input * 3) % 17) as f32 - 8.0;
    let code = |output: usize, input: usize| (output * 5 + input * 11 + input / 16) % 16;
    let scale = |output: usize, group: usize| 0x30 + ((output * 3 + group * 5) % 16) as u8;
    let mut activations = Vec::new();
    let mut product = Vec::new();
    for row in 0..batch {
        for input in 0..inputs {
            activations.extend(&activation(row, input).to_le_bytes()[2..]);
        }
        for output in 0..outputs {
            let mut sum = 0.0;
            for input in 0..inputs {
                // The code is a signed number, and the table starts at the code -8.
                let value = VALUES[(code(output, input) + 8) % 16];
                let scale = fp8_e4m3_to_f32(scale(output, input / GROUP));
                sum += activation(row, input) * value * scale;
            }
            product.push(sum);
        }
    }
    let mut codes = Vec::new();
    for output in 0..outputs {
        for input in (0..inputs).step_by(2) {
            codes.push((code(output, input) | code(output, input + 1) << 4) as u8);
        }
    }
    let mut scales = Vec::new();
    for first in (0..outputs).step_by(PRODUCT_OUTPUTS) {
        for group in 0..inputs / GROUP {
            scales.extend((first..first + PRODUCT_OUTPUTS).map(|output| scale(output, group)));
        }
    }
    Example {
        activations,
        codes,
        scales,
        product,
    }
}

impl Example {
    fn check(&self, module: &Module) {
        let out = run(module, &[&self.activations, &self.codes, &self.scales]);
        assert!(out == self.product, "the product is not correct");
    }
}

#[test]
fn a_matmul_uses_a_table_and_a_scale_for_each_16_inputs() {
    let matmul = MatMul {
        cores: 4,
        batch: 3,
        inputs: 2048,
        outputs: 1024,
        format: Format::group16(
            pack_lut_fp8_e4m3(&VALUES).expect("a table"),
            FloatType::Fp32,
        ),
        codes: None,
    };
    example(3, 2048, 1024).check(&matmul.module().expect("a module"));
}

/// The weights of the core do not fit in OCM together, so loads wait for products.
#[test]
fn a_matmul_can_use_its_weight_buffers_again() {
    let matmul = MatMul {
        cores: 1,
        batch: 1,
        inputs: 1024,
        outputs: 16384,
        format: Format::group16(
            pack_lut_fp8_e4m3(&VALUES).expect("a table"),
            FloatType::Fp32,
        ),
        codes: None,
    };
    example(1, 1024, 16384).check(&matmul.module().expect("a module"));
}

const PRODUCT: &str = "kernel product
param table = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
input a bf16[2, 768]
input w s4[128, 768]
input scales fp8[48, 128]
output out fp32[2, 128]
segment {
    x = load a
    weights = load w
    params = dau.add_zeros(load scales)
    buffer y fp32[2, 128]
    y[:] = conv.g16(x, weights, params, table)
    out[:] = store y
}
";

#[test]
fn a_source_can_have_the_table_as_a_parameter() {
    let source = Source::parse(PRODUCT).expect("a source");
    let module = source.module(&[&format!("table={VALUES:?}")]);
    example(2, 768, 128).check(&module.expect("a module"));
}

#[test]
fn incorrect_tables_are_errors() {
    let build = |text: &str, table: &str| Source::parse(text)?.module(&[table]).map(|_| ());
    let long = |last: &str| format!("table=[{}{last}]", "0, ".repeat(15));
    for (table, error) in [
        (long("0.3"), "fp8 cannot hold 0.3"),
        ("table=[1, 2]".into(), "table must be a list of 16 numbers"),
        ("table=1".into(), "table must be a list of 16 numbers"),
        ("table=[1, x]".into(), "is not <name>=<number>"),
    ] {
        let found = build(PRODUCT, &table).expect_err(error);
        assert!(found.contains(error), "{found}");
    }
    let text = PRODUCT.replace("conv.g16", "conv.nvfp4");
    let found = build(&text, &long("0")).expect_err("a format with fixed values");
    assert!(found.contains("does not use a list"), "{found}");
}

/// An NVFP4 product with its scales in the order of the unit. A chip gave the same order.
const NVFP4: &str = "kernel product
input a bf16[1, 64]
input w fp4[128, 64]
input scales fp8[2, 128, 2]
output out fp32[1, 128]
segment {
    x = load a
    weights = load w
    params = dau.add_zeros(load scales)
    buffer y fp32[1, 128]
    y[:] = conv.nvfp4(x, weights, params)
    out[:] = store y
}
";

#[test]
fn nvfp4_has_the_scales_of_two_groups_next_to_each_other() {
    const ONE: u8 = 0x22;
    let module = Source::parse(NVFP4).expect("a source").module(&[]);
    let module = module.expect("a module");
    let scales: Vec<u8> = (0..512).map(|at| 0x20 + (at % 61) as u8).collect();
    for group in 0..4 {
        let mut activations = [0.0; 64];
        activations[group * GROUP + 5] = 1.0;
        let out = run(&module, &[&bf16(&activations), &[ONE; 128 * 32], &scales]);
        let first = group / 2 * 256 + group % 2;
        let used = scales[first..].iter().step_by(2).take(PRODUCT_OUTPUTS);
        assert_eq!(out, used.map(|&b| fp8_e4m3_to_f32(b)).collect::<Vec<_>>());
    }
}

/// A product of S8 activations with more inputs than a weight bank holds.
#[test]
fn a_matmul_of_s8_activations_has_a_scale_for_each_group() {
    let (batch, inputs, outputs) = (9, 2048, 1024);
    let activation = |row: usize, input: usize| ((row * 7 + input * 3) % 19) as i8 - 9;
    let code = |output: usize, input: usize| (output * 5 + input * 11 + input / 16) % 16;
    let scale = |output: usize, group: usize| 0x30 + ((output * 3 + group * 5) % 16) as u8;
    let mut activations = Vec::new();
    for row in 0..batch {
        activations.extend((0..inputs).map(|input| activation(row, input) as u8));
    }
    let mut codes = Vec::new();
    for output in 0..outputs {
        let pairs = (0..inputs).step_by(2);
        codes.extend(pairs.map(|i| (code(output, i) | code(output, i + 1) << 4) as u8));
    }
    for (name, group) in [("s8_g128_fp8", 128), ("s8_g64_fp8", 64)] {
        let format = Format::named(name, [0; 8], FloatType::Fp32);
        let matmul = MatMul {
            cores: 4,
            batch: batch as u32,
            inputs: inputs as u32,
            outputs: outputs as u32,
            format: format.expect("a format"),
            codes: None,
        };
        let mut scales = Vec::new();
        for first in (0..outputs).step_by(PRODUCT_OUTPUTS) {
            for group in 0..inputs / group {
                scales.extend((first..first + PRODUCT_OUTPUTS).map(|o| scale(o, group)));
            }
        }
        let mut product = Vec::new();
        for row in 0..batch {
            for output in 0..outputs {
                let mut sum = 0.0;
                for input in 0..inputs {
                    let weight = (code(output, input) as f32 + 8.0) % 16.0 - 8.0;
                    let scale = fp8_e4m3_to_f32(scale(output, input / group));
                    sum += f32::from(activation(row, input)) * weight * scale;
                }
                product.push(sum);
            }
        }
        let module = matmul.module().expect("a module");
        let out = run(&module, &[&activations, &codes, &scales]);
        assert!(out == product, "{name}");
    }
}
