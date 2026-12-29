use ax_sim::timing::{simulate, Costs};
use ax_tinyc::asm::write_axmodel;
use ax_tinyc::compile::{Format, Fused, MatMul, Stage};

const SQUARE: MatMul = MatMul {
    cores: 4,
    batch: 64,
    inputs: 2048,
    outputs: 2048,
    format: Format::S8 { scale: 0.05 },
    codes: None,
};

fn stage(matmul: MatMul, input: &str, weights: &str, output: &str) -> Stage {
    Stage {
        matmul,
        input: input.into(),
        weights: weights.into(),
        scales: None,
        activation: None,
        output: output.into(),
    }
}

/// Two stages that read `x`, then one that reads the output of the first.
fn fused(cores: u32) -> Fused {
    let first = MatMul { cores, ..SQUARE };
    let other_scale = MatMul {
        format: Format::S8 { scale: 0.01 },
        ..first
    };
    Fused {
        name: "fused".into(),
        stages: vec![
            stage(first, "x", "w0", "gate"),
            stage(other_scale, "x", "w1", "up"),
            stage(first, "gate", "w2", "down"),
        ],
        outputs: vec!["gate".into(), "up".into(), "down".into()],
    }
}

fn time(axmodel: &[u8]) -> f64 {
    simulate(axmodel, &Costs::AX8860P).expect("simulate").total
}

#[test]
fn a_fused_kernel_saves_the_other_launches() {
    for cores in [1, 4] {
        let kernel = fused(cores);
        let mut apart = 0.0;
        for stage in &kernel.stages {
            let module = stage.matmul.module().expect("generate");
            apart += time(&write_axmodel(&module).expect("assemble"));
        }
        let module = kernel.module().expect("generate");
        let together = time(&write_axmodel(&module).expect("assemble"));
        let launches = 2.0 * Costs::AX8860P.launch(cores as usize, 0);
        assert!(together < apart - launches, "{cores}: {together} {apart}");
        // The scales of each stage are in the kernel one time.
        let scales = 2 * SQUARE_CONSTANT_BYTES;
        assert_eq!(module.constants.len(), scales);
    }
}

/// A zero offset and a scale for each of the 128 outputs of a product.
const SQUARE_CONSTANT_BYTES: usize = 128 * 2 * size_of::<f32>();

#[test]
fn incorrect_stages_are_errors() {
    let not_stored = |k: &mut Fused| drop(k.outputs.remove(0));
    let unused = |k: &mut Fused| drop(k.outputs.pop());
    let unknown = |k: &mut Fused| k.outputs.push("y".into());
    let written_twice = |k: &mut Fused| k.stages[1].output = "gate".into();
    let other_shape = |k: &mut Fused| k.stages[2].matmul.inputs = 1024;
    let other_cores = |k: &mut Fused| k.stages[1].matmul.cores = 1;
    let two_uses = |k: &mut Fused| k.stages[1].weights = "x_offset".into();
    let no_scales = |k: &mut Fused| k.stages[2].scales = Some("s".into());
    let empty = |k: &mut Fused| k.stages.clear();
    let changes: [fn(&mut Fused); 9] = [
        not_stored,
        unused,
        unknown,
        written_twice,
        other_shape,
        other_cores,
        two_uses,
        no_scales,
        empty,
    ];
    for (index, change) in changes.into_iter().enumerate() {
        let mut kernel = fused(4);
        change(&mut kernel);
        assert!(kernel.module().is_err(), "change {index}");
    }
}
