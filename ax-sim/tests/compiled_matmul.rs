use ax_sim::timing::{simulate, Costs};
use ax_tinyc::asm::write_axmodel;
use ax_tinyc::compile::{CodeTable, FloatType, Format, MatMul};
use ax_tinyc::DEFAULT_S4_LUT_FP8_E4M3;

const ONE_CORE: MatMul = MatMul {
    cores: 1,
    batch: 1,
    inputs: 1024,
    outputs: 1024,
    format: Format::S8 { scale: 0.025 },
    codes: None,
};
/// Two passes over full weight banks, one short pass, and four cores.
const WIDE: MatMul = MatMul {
    cores: 4,
    inputs: 4096,
    outputs: 4096,
    ..ONE_CORE
};
/// The weights of a core do not fit in OCM together.
const REUSED_BANKS: MatMul = MatMul {
    batch: 64,
    outputs: 16384,
    ..WIDE
};

/// The TENG units expand codes to S4 weights. The table does not change the time.
const CODED: MatMul = MatMul {
    batch: 1,
    inputs: 5440,
    codes: Some(CodeTable([0; 256])),
    ..REUSED_BANKS
};

const GROUP128: MatMul = MatMul {
    format: Format::Group128 {
        values: DEFAULT_S4_LUT_FP8_E4M3,
        results: FloatType::Fp32,
    },
    ..WIDE
};
const NVFP4: MatMul = MatMul {
    outputs: 16384,
    format: Format::Nvfp4 {
        results: FloatType::Fp32,
    },
    ..WIDE
};

/// Time of the vendor compiler's kernel for the same product in this simulator, without the
/// launch.
const VENDOR_CYCLES: [(MatMul, f64); 9] = [
    (ONE_CORE, 12_700.0),
    (
        MatMul {
            batch: 64,
            ..ONE_CORE
        },
        16_500.0,
    ),
    (WIDE, 51_600.0),
    (REUSED_BANKS, 183_500.0),
    (CODED, 133_900.0),
    (GROUP128, 65_100.0),
    (
        MatMul {
            batch: 64,
            ..GROUP128
        },
        79_800.0,
    ),
    (NVFP4, 199_500.0),
    (MatMul { batch: 64, ..NVFP4 }, 225_000.0),
];

#[test]
fn compiled_matmul_runs_as_fast_as_the_vendor_kernel() {
    for (matmul, vendor) in VENDOR_CYCLES {
        let module = matmul.module().expect("generate");
        let axmodel = write_axmodel(&module).expect("assemble");
        let report = simulate(&axmodel, &Costs::AX8860P).expect("simulate");
        assert_eq!(report.core_cycles.len(), matmul.cores as usize);
        for cycles in report.core_cycles {
            assert!(
                cycles < 1.03 * vendor,
                "{matmul:?}: {cycles} cycles, vendor {vendor}"
            );
        }
    }
}

#[test]
fn unsupported_shapes_are_errors() {
    for matmul in [
        MatMul {
            cores: 2,
            ..ONE_CORE
        },
        MatMul {
            batch: 0,
            ..ONE_CORE
        },
        MatMul {
            inputs: 4112,
            ..NVFP4
        },
        MatMul {
            inputs: 448,
            ..ONE_CORE
        },
        MatMul {
            inputs: 1000,
            ..ONE_CORE
        },
        MatMul {
            outputs: 1280,
            ..WIDE
        },
        MatMul {
            format: Format::S8 { scale: 0.0 },
            ..ONE_CORE
        },
    ] {
        assert!(matmul.module().is_err(), "{matmul:?}");
    }
}

#[test]
fn a_batch_that_does_not_fit_is_divided() {
    let time = |batch| {
        let matmul = MatMul {
            batch,
            cores: 1,
            inputs: 1024,
            outputs: 256,
            ..GROUP128
        };
        let module = matmul.module().expect("generate");
        let axmodel = write_axmodel(&module).expect("assemble");
        let time = simulate(&axmodel, &Costs::AX8860P).expect("simulate");
        time.total - Costs::AX8860P.launch(1, 0)
    };
    // OCM holds 750 rows of this product, but not 1500.
    let ratio = time(1500) / time(750);
    assert!((1.8..2.2).contains(&ratio), "{ratio}");
}
