.axasm 1
.kernel p02_vector_kv
.ocm 0x65c00, 0x700000
.input table, BF16, 1024, 576
.input index, FP32, 1, 512
.output out, BF16, 512, 576
.shared shmem, 0x600000, 2

.core

.code io0.0, 0x800
.stream sdma0.source.0, sdma0.source
    await s8, 1
    ldi line_bytes_m1, 0x7ff
    ldm r2..r3, [r0 + 0x18]
    mv base_lo, r2..r3
    ldm r4, [r0 + 0x6f8000]
    add.setr r5, r4, 0
    mv address, r5
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi target, 0x40
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldm r6..r7, [r0 + 0x10]
    mv base_lo, r6..r7
    ldi address, 0
    ldi start, 1
    wait 0
.stream sdma0.core.0, sdma0.core
    ldi flags, 2
    ldi dram_beats_m1, 0x3f
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0x3f
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
.stream sdma0.target.0, sdma0.target
    ldi line_bytes_m1, 0x7ff
    mv base_lo, r0..r1
    ldi address, 0x6f8020
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi target, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s7, 1
    ldi line_bytes_m1, 3
    ldi address, 0x6f8820
    ldi start, 1
    wait 0
    post s7, 2
.stream sdma1.source.0, sdma1.source
    ldi line_bytes_m1, 3
    ldm r2..r3, [r0 + 0x20]
    mv base_lo, r2..r3
    ldi address, 0
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi target, 0x40
    ldi crc, 0
    ldi start, 1
    wait 0
    await s7, 2
    ldi line_bytes_m1, 0x11ffff
    ldm r4..r5, [r0 + 8]
    mv base_lo, r4..r5
    ldm r6, [r0 + 0x6f8820]
    add.setr r7, r6, 0
    mv address, r7
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldm r8..r9, [r0 + 0x30]
    mv base_lo, r8..r9
    ldi address, 0
    ldi start, 1
    wait 0
.stream sdma1.ocm_source.0, sdma1.ocm_source
    await s9, 1
    ldi line_bytes_m1, 0x8ffff
    mv base, r0
    ldi address, 0x185c00
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
.stream sdma1.core.0, sdma1.core
    ldi flags, 2
    ldi dram_beats_m1, 0
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0x8fff
    ldi out_beats_m1, 0x8fff
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0x47ff
    ldi out_beats_m1, 0x47ff
    ldi start, 1
    wait 0
.stream sdma1.target.0, sdma1.target
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8000
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi target, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s8, 1
    ldi line_bytes_m1, 0x11ffff
    ldi address, 0x65c00
    ldi start, 1
    wait 0
    post s8, 2
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi start, 1
    wait 0
    post s8, 3
    await s8, 3
    ldi line_bytes_m1, 0x8ffff
    ldm r38..r39, [r0 + 0x28]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f8840]
    add.setr r41, r40, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0

.code compute0.0, 0xbc00
.stream teng0.in0.0, teng0.in0
    await s8, 2
    await s7, 1
    ldi line_bytes_m1, 3
    mv base, r0
    ldi address, 0
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 2047
    ldi address, 0x6f8020
    ldi start, 1
    wait 0
.stream teng0.in1.0, teng0.in1
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 2
    wait 0
.stream teng0.core.0, teng0.core
    ldi flags, 0x120
    ldi 0x08, 0
    ldi 0x09, 0
    ldi 0x0a, 0
    ldi 0x0b, 0
    ldi 0x0c, 0
    ldi 0x0d, 0
    ldi 0x0e, 0
    ldi 0x0f, 0
    ldi 0x10, 0
    ldi in0_beats_m1, 0
    ldi out_beats_m1, 0
    ldi 0x4a, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi flags, 0x560
    ldi in0_beats_m1, 63
    ldi in1_beats_m1, 18431
    ldi out_beats_m1, 18431
    mv 0x40, r0
    ldi 0x41, 0x65c00
    ldi 0x42, 1152
    ldi 0x43, 0
    ldi 0x44, 1151
    ldi 0x45, 511
    ldi start, 1
    wait 0
.stream teng0.output.0, teng0.output
    ldi line_bytes_m1, 3
    mv base, r0
    ldi address, 0
    ldi stride0, 0
    ldi stride1, 0
    ldi stride2, 0
    ldi stride3, 0
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1151
    ldi address, 0x185c00
    ldi stride0, 1152
    ldi count0_m1, 511
    ldi start, 1
    wait 0
    post s9, 1
.program 1
    wait 1
    barrier
    mv idma_src_base_lo, r1
    mv idma_src_base_hi, r2
    mv idma_dst_base, r0
    ldi idma_src, source(compute0.0)
    ldi idma_dst, ocm(compute0.0)
    ldi idma_packed_len_m1, packed_len_m1(compute0.0)
    ldi idma_raw_len_m1, raw_len_m1(compute0.0)
    ldi idma_lz, 1
    ldi idma_packed_crc, packed_crc(compute0.0)
    ldi idma_raw_crc, raw_crc(compute0.0)
    ldi idma_start, 1
    barrier
    wait 1
    waitauth teng0
    mv teng0.ocm_base, r0
    add.setr r15, r0, line(teng0.in0.0)
    mv teng0.fifo0_address, r15
    ldi teng0.fifo0_lines_m1, lines_m1(teng0.in0.0)
    ldi teng0.doorbell, 1
    add.setr r15, r0, line(teng0.in1.0)
    mv teng0.fifo1_address, r15
    ldi teng0.fifo1_lines_m1, lines_m1(teng0.in1.0)
    ldi teng0.doorbell, 2
    add.setr r15, r0, line(teng0.core.0)
    mv teng0.fifo3_address, r15
    ldi teng0.fifo3_lines_m1, lines_m1(teng0.core.0)
    ldi teng0.doorbell, 8
    add.setr r15, r0, line(teng0.output.0)
    mv teng0.fifo4_address, r15
    ldi teng0.fifo4_lines_m1, lines_m1(teng0.output.0)
    ldi teng0.doorbell, 0x10
    wait 2
    barrier
    barrier
    exit

.program 0
    wait 1
    barrier
    mv idma_src_base_lo, r1
    mv idma_src_base_hi, r2
    mv idma_dst_base, r0
    ldi idma_src, source(io0.0)
    ldi idma_dst, ocm(io0.0)
    ldi idma_packed_len_m1, packed_len_m1(io0.0)
    ldi idma_raw_len_m1, raw_len_m1(io0.0)
    ldi idma_lz, 1
    ldi idma_packed_crc, packed_crc(io0.0)
    ldi idma_raw_crc, raw_crc(io0.0)
    ldi idma_start, 1
    barrier
    wait 1
    ldi dram_bytes, 0x1b0860
    waitauth sdma0, sdma1
    mv sdma0.ocm_base, r0
    add.setr r14, r0, line(sdma0.source.0)
    mv sdma0.fifo0_address, r14
    ldi sdma0.fifo0_lines_m1, lines_m1(sdma0.source.0)
    ldi sdma0.doorbell, 1
    add.setr r14, r0, line(sdma0.core.0)
    mv sdma0.fifo2_address, r14
    ldi sdma0.fifo2_lines_m1, lines_m1(sdma0.core.0)
    ldi sdma0.doorbell, 4
    add.setr r14, r0, line(sdma0.target.0)
    mv sdma0.fifo3_address, r14
    ldi sdma0.fifo3_lines_m1, lines_m1(sdma0.target.0)
    ldi sdma0.doorbell, 8
    mv sdma1.ocm_base, r0
    add.setr r14, r0, line(sdma1.source.0)
    mv sdma1.fifo0_address, r14
    ldi sdma1.fifo0_lines_m1, lines_m1(sdma1.source.0)
    ldi sdma1.doorbell, 1
    add.setr r14, r0, line(sdma1.ocm_source.0)
    mv sdma1.fifo1_address, r14
    ldi sdma1.fifo1_lines_m1, lines_m1(sdma1.ocm_source.0)
    ldi sdma1.doorbell, 2
    add.setr r14, r0, line(sdma1.core.0)
    mv sdma1.fifo2_address, r14
    ldi sdma1.fifo2_lines_m1, lines_m1(sdma1.core.0)
    ldi sdma1.doorbell, 4
    add.setr r14, r0, line(sdma1.target.0)
    mv sdma1.fifo3_address, r14
    ldi sdma1.fifo3_lines_m1, lines_m1(sdma1.target.0)
    ldi sdma1.doorbell, 8
    wait 2
    barrier
    barrier
    irq
    exit
