use ax_sim::timing::{simulate, Costs};
use ax_tinyc::axmodel::{core_programs, find_core_streams};
use ax_tinyc::compile::MatMulW4A8;

const ONE_CORE: MatMulW4A8 = MatMulW4A8 {
    cores: 1,
    batch: 1,
    inputs: 1024,
    outputs: 1024,
    scale: 0.025,
};
/// Two passes over full weight banks, one short pass, and four cores.
const WIDE: MatMulW4A8 = MatMulW4A8 {
    cores: 4,
    inputs: 4096,
    outputs: 4096,
    ..ONE_CORE
};
/// The weights of a core do not fit in OCM together.
const REUSED_BANKS: MatMulW4A8 = MatMulW4A8 {
    batch: 64,
    outputs: 16384,
    ..WIDE
};

/// Time of the vendor compiler's kernel for the same product in this simulator, without the
/// launch.
const VENDOR_CYCLES: [(MatMulW4A8, f64); 4] = [
    (ONE_CORE, 12_700.0),
    (
        MatMulW4A8 {
            batch: 64,
            ..ONE_CORE
        },
        16_500.0,
    ),
    (WIDE, 50_300.0),
    (REUSED_BANKS, 178_400.0),
];

#[test]
fn compiled_matmul_runs_as_fast_as_the_vendor_kernel() {
    for (matmul, vendor) in VENDOR_CYCLES {
        let axmodel = matmul.compile().expect("compile");
        for core in find_core_streams(&axmodel).expect("cores") {
            for program in core_programs(&axmodel, &core).expect("programs") {
                assert!(program.chunks.iter().all(|c| c.crc_ok));
            }
        }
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
        MatMulW4A8 {
            cores: 2,
            ..ONE_CORE
        },
        MatMulW4A8 {
            batch: 2,
            ..ONE_CORE
        },
        MatMulW4A8 {
            inputs: 448,
            ..ONE_CORE
        },
        MatMulW4A8 {
            inputs: 1000,
            ..ONE_CORE
        },
        MatMulW4A8 {
            outputs: 1280,
            ..WIDE
        },
        MatMulW4A8 {
            scale: 0.0,
            ..ONE_CORE
        },
    ] {
        assert!(matmul.compile().is_err(), "{matmul:?}");
    }
}
