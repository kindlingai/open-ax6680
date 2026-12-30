.axasm 1
.kernel p04_gather_small
.ocm 0x65c00, 0x700000
.input table, BF16, 64, 128
.input index, FP32, 1, 32
.output out, BF16, 32, 128
.shared shmem, 0x600000, 2

.core

.code io0.0, 0x800
.stream sdma0.source.0, sdma0.source
    await s8, 1
    ldi line_bytes_m1, 0x7f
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
    ldi start, 2
    wait 0
.stream sdma0.ocm_source.0, sdma0.ocm_source
    await s7, 2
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
    ldi line_bytes_m1, 127
    ldi address, 0x6f8020
    ldi start, 1
    wait 0
.stream sdma0.core.0, sdma0.core
    ldi flags, 2
    ldi dram_beats_m1, 3
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 3
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi flags, 0x23
    ldi dram_beats_m1, 255
    ldi ocm_beats_m1, 3
    ldi out_beats_m1, 255
    ldi 0x08, 0x10000ff
    ldm r50..r51, [r0 + 8]
    mv 0x09, r50..r51
    ldm r52, [r0 + 0x6f80a0]
    mv 0x0b, r52
    ldi 0x0c, 0
    ldi 0x0d, 256
    ldi 0x0e, 31
    ldi 0x0f, 0
    ldi 0x10, 63
    ldi 0x11, 0
    ldi 0x12, 31
    ldi 0x13, 0
    ldi start, 1
    wait 0
.stream sdma0.target.0, sdma0.target
    ldi line_bytes_m1, 0x7f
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
    ldi address, 0x6f80a0
    ldi start, 1
    wait 0
    post s7, 2
    ldi line_bytes_m1, 3
    ldi address, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x1fff
    ldi address, 0x6f80c0
    ldi start, 1
    wait 0
    post s7, 3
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
    ldm r4..r5, [r0 + 0x30]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
.stream sdma1.ocm_source.0, sdma1.ocm_source
    await s7, 3
    ldi line_bytes_m1, 0x1fff
    mv base, r0
    ldi address, 0x6f80c0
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
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0xff
    ldi out_beats_m1, 0xff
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
    ldi address, 0x6fa0c0
    ldi start, 1
    wait 0
    post s8, 2
    await s8, 2
    ldi line_bytes_m1, 0x1fff
    ldm r38..r39, [r0 + 0x28]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6fa0c0]
    add.setr r41, r40, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0

.program 1
    wait 1
    barrier
    barrier
    wait 1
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
    ldi dram_bytes, 0x40e0
    waitauth sdma0, sdma1
    mv sdma0.ocm_base, r0
    add.setr r14, r0, line(sdma0.source.0)
    mv sdma0.fifo0_address, r14
    ldi sdma0.fifo0_lines_m1, lines_m1(sdma0.source.0)
    ldi sdma0.doorbell, 1
    add.setr r14, r0, line(sdma0.ocm_source.0)
    mv sdma0.fifo1_address, r14
    ldi sdma0.fifo1_lines_m1, lines_m1(sdma0.ocm_source.0)
    ldi sdma0.doorbell, 2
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
