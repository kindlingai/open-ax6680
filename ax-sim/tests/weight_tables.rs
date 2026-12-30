//! Products with custom weight values, in the numeric simulator.
use ax_sim::exec::{Chip, Kernel, Memory, ADDRESS_UNIT};
use ax_sim::fp8_e4m3_to_f32;
use ax_tinyc::asm::{write_axmodel, Module};
use ax_tinyc::compile::{FloatType, Format, MatMul, Source};
use ax_tinyc::pack_lut_fp8_e4m3;

const VALUES: [f32; 16] = [
    -8.0, -5.5, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.625, 1.125, 1.75, 2.5, 3.5, 5.0, 9.0,
];
const PRODUCT_OUTPUTS: usize = 128;
const GROUP: usize = 16;

/// Run a kernel. `inputs` has the data of each input of the module. The byte offsets stay 0.
fn run(module: &Module, inputs: &[&[u8]]) -> Vec<f32> {
    let mut memory = Memory::new();
    let axmodel = write_axmodel(module).expect("a kernel");
    let kernel = Kernel::from_axmodel(&axmodel).expect("an image");
    let mut arguments = Vec::new();
    for region in kernel.inputs().iter().chain(kernel.outputs()) {
        let block = memory.alloc(region.bytes, ADDRESS_UNIT, false);
        let (address, _) = block.expect("memory");
        if let Some(index) = module.inputs.iter().position(|i| i.name == region.name) {
            assert_eq!(region.bytes, inputs[index].len() as u64, "{}", region.name);
            memory.write(address, inputs[index]).expect("an input");
        }
        arguments.push(address);
    }
    Chip::default()
        .run(&kernel, &arguments, &mut memory)
        .expect("a run");
    let mut out = vec![0; kernel.outputs()[0].bytes as usize];
    memory
        .read(arguments[kernel.inputs().len()], &mut out)
        .expect("an output");
    let words = out.chunks_exact(4);
    words
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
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
        format: Format::Group16 {
            values: pack_lut_fp8_e4m3(&VALUES).expect("a table"),
            results: FloatType::Fp32,
        },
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
        format: Format::Group16 {
            values: pack_lut_fp8_e4m3(&VALUES).expect("a table"),
            results: FloatType::Fp32,
        },
        codes: None,
    };
    example(1, 1024, 16384).check(&matmul.module().expect("a module"));
}

const PRODUCT: &str = "kernel product
param table = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
input a bf16[2, 1536]
input w s4[128, 1536]
input scales fp8[96, 128]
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
    example(2, 1536, 128).check(&module.expect("a module"));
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
