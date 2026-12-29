use ax_sim::timing::{simulate, Costs};
use ax_tinyc::asm::write_axmodel;
use ax_tinyc::compile::{CodeTable, MatMul};

const ONE_CORE: MatMul = MatMul {
    cores: 1,
    batch: 1,
    inputs: 1024,
    outputs: 1024,
    scale: 0.025,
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

/// Time of the vendor compiler's kernel for the same product in this simulator, without the
/// launch.
const VENDOR_CYCLES: [(MatMul, f64); 5] = [
    (ONE_CORE, 12_700.0),
    (
        MatMul {
            batch: 64,
            ..ONE_CORE
        },
        16_500.0,
    ),
    (WIDE, 50_300.0),
    (REUSED_BANKS, 178_400.0),
    (CODED, 130_600.0),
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
            batch: 2,
            ..ONE_CORE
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
            scale: 0.0,
            ..ONE_CORE
        },
    ] {
        assert!(matmul.module().is_err(), "{matmul:?}");
    }
}
