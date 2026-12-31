use npu_tinyc::asm::{parse, print, read_axmodel, write_axmodel, Module};
use npu_tinyc::compile::{Format, MatMul};

/// A loop that runs one of two copies of its code. All names are those that the disassembler
/// gives, so the text of the assembled kernel must be the same.
const LOOP: &str = "\
.axasm 1
.kernel loop
.ocm 0x65c00, 0x700000
.input x, BF16, 8, 1024
.input n, S32, 1
.output out, FP4_E2M1, 3, 5
.shared shmem, 0x600000, 2
.constants 00 01 02 ff

.core

.code code0, 0xbc00, 0x1dc00
.stream teng0.in0.1, teng0.in0
    await s7, 1
    ldi line_bytes_m1, 0x1ff
    mv base, r0
    ldi 0x7f, 3
    ldi start, 1
    wait 0
.stream teng0.core.1, teng0.core
    nop
    ldi flags, 0x28

.program 1
    ldi idma_src, source(code0)
    ldi idma_dst, ocm(code0)
    ldi idma_packed_len_m1, packed_len_m1(code0)
    ldi idma_raw_len_m1, raw_len_m1(code0)
    ldi idma_lz, 1
    ldi idma_packed_crc, packed_crc(code0)
    ldi idma_raw_crc, raw_crc(code0)
    ldi idma_start, 1
    ldi idma_dst, ocm(code0#1)
    ldi idma_start, 1
    ldm r4, [r0 + 0x6f8040]
L1:
    bz r4, offset(L2)
    add.setr r15, r0, line(teng0.in0.1#1)
    mv teng0.fifo0_address, r15
    ldi teng0.fifo0_lines_m1, lines_m1(teng0.in0.1)
    ldi teng0.doorbell, 1
    add.setr r15, r0, line(teng0.core.1)
    mv teng0.fifo3_address, r15
    ldi teng0.fifo3_lines_m1, lines_m1(teng0.core.1)
    ldi teng0.doorbell, 8
    add.imm r4, 0xffffffff
    jump.dec r63, offset(L1)
L2:
    exit

.program 0
    irq
    exit
";

#[test]
fn text_and_axmodel_convert_both_ways() {
    let axmodel = write_axmodel(&parse(LOOP).expect("parse")).expect("assemble");
    let module = read_axmodel(&axmodel).expect("disassemble");
    assert_eq!(print(&module).expect("print"), LOOP);
}

#[test]
fn incorrect_modules_are_errors() {
    for (old, new) in [
        (".axasm 1\n", ""),
        (".kernel loop\n", ""),
        (".input n, S32, 1", ".input n, S32"),
        (
            ".stream teng0.core.1, teng0.core",
            ".stream teng0.in0.1, teng0.core",
        ),
        (
            "teng0.core.1, teng0.core\n",
            "teng0.core.1, teng0.weights\n",
        ),
        (
            "    ldi flags, 0x28\n\n.program",
            "    ldi flags, lines_m1(teng0.in0.1)\n\n.program",
        ),
        ("line(teng0.in0.1#1)", "line(teng0.in0.1#2)"),
        ("jump.dec r63, offset(L1)", "jump.inc r63, offset(L1)"),
        ("bz r4, offset(L2)", "bz r4, offset(L3)"),
        ("L2:\n", "L1:\n"),
        ("    exit\n", ""),
        ("    exit\n", "    exit\nL3:\n"),
    ] {
        let text = LOOP.replacen(old, new, 1);
        assert_ne!(text, LOOP, "{old}");
        let result = parse(&text).and_then(|module| write_axmodel(&module));
        assert!(result.is_err(), "{old} -> {new}");
    }
}

#[test]
fn stored_code_has_the_same_instructions() {
    let matmul = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::S8 { scale: 1.0 },
        codes: None,
    };
    let compressed = matmul.module().expect("a module");
    let mut stored = compressed.clone();
    for core in &mut stored.cores {
        core.code.iter_mut().for_each(|code| code.stored = true);
    }
    let text = print(&stored).expect("print");
    assert_eq!(parse(&text).expect("parse"), stored);
    let [small, large] = [&compressed, &stored].map(|m| write_axmodel(m).expect("assemble"));
    assert!(small.len() < large.len());
    let mut read = read_axmodel(&large).expect("disassemble");
    let sections = |m: &mut Module| -> Vec<bool> {
        let code = m.cores.iter_mut().flat_map(|c| &mut c.code);
        code.map(|c| std::mem::take(&mut c.stored)).collect()
    };
    assert!(sections(&mut read).iter().all(|stored| *stored));
    assert_eq!(read, read_axmodel(&small).expect("disassemble"));
}
