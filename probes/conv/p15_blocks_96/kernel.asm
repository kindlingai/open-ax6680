.axasm 1
.kernel p15_blocks_96
.ocm 0x65c00, 0x700000
.input a, BF16, 104, 1536
.input w, U8, 384, 768
.input params, U8, 3, 2048
.output out, FP32, 3, 104, 128
.shared shmem, 0x600000, 2

.core

.code io0.0, 0x800
.stream sdma0.source.0, sdma0.source
    ldi line_bytes_m1, 3
    ldm r2..r3, [r0 + 0x10]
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
    await s8, 2
    ldi line_bytes_m1, 0x47fff
    ldm r4..r5, [r0 + 0x18]
    mv base_lo, r4..r5
    ldm r6, [r0 + 0x6f8020]
    add.setr r7, r6, 0
    mv address, r7
    ldi start, 1
    wait 0
.stream sdma0.ocm_source.0, sdma0.ocm_source
    await s3, 2
    ldi line_bytes_m1, 0xcfff
    mv base, r0
    ldi address, 0x108c00
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
.stream sdma0.core.0, sdma0.core
    ldi flags, 2
    ldi dram_beats_m1, 0
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0x23ff
    ldi out_beats_m1, 0x23ff
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi dram_beats_m1, 0
    ldi ocm_beats_m1, 0x67f
    ldi out_beats_m1, 0x67f
    ldi start, 1
    wait 0
.stream sdma0.target.0, sdma0.target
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
    post s7, 1
    ldi line_bytes_m1, 0x47fff
    ldi address, 0xb3c00
    ldi start, 1
    wait 0
    post s7, 2
    await s8, 5
    ldi line_bytes_m1, 0xcfff
    ldm r38..r39, [r0 + 0x38]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f9860]
    add.setr r41, r40, 0xd000
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0
.stream sdma1.source.0, sdma1.source
    await s7, 1
    ldi line_bytes_m1, 0x4dfff
    ldm r2..r3, [r0 + 8]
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
    ldm r6..r7, [r0 + 0x20]
    mv base_lo, r6..r7
    ldi address, 0
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x30]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    await s8, 3
    ldi line_bytes_m1, 0x17ff
    ldm r10..r11, [r0 + 0x28]
    mv base_lo, r10..r11
    ldm r12, [r0 + 0x6f8040]
    add.setr r5, r12, 0
    mv address, r5
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldm r2..r3, [r0 + 0x40]
    mv base_lo, r2..r3
    ldi address, 0
    ldi start, 1
    wait 0
.stream sdma1.ocm_source.0, sdma1.ocm_source
    await s3, 1
    ldi line_bytes_m1, 0xcfff
    mv base, r0
    ldi address, 0xfbc00
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    await s3, 3
    ldi address, 0x115c00
    ldi start, 1
    wait 0
.stream sdma1.core.0, sdma1.core
    ldi flags, 2
    ldi dram_beats_m1, 0x26ff
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0x26ff
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0xbf
    ldi out_beats_m1, 0xbf
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0x67f
    ldi out_beats_m1, 0x67f
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
.stream sdma1.target.0, sdma1.target
    ldi line_bytes_m1, 0x4dfff
    mv base_lo, r0..r1
    ldi address, 0x65c00
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi target, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s8, 1
    ldi line_bytes_m1, 3
    ldi address, 0x6f8020
    ldi start, 1
    wait 0
    post s8, 2
    ldi address, 0x6f8040
    ldi start, 1
    wait 0
    post s8, 3
    ldi line_bytes_m1, 0x17ff
    ldi address, 0x6f8060
    ldi start, 1
    wait 0
    post s8, 4
    ldi line_bytes_m1, 3
    ldi address, 0x6f9860
    ldi start, 1
    wait 0
    post s8, 5
    await s8, 5
    ldi line_bytes_m1, 0xcfff
    ldm r38..r39, [r0 + 0x38]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f9860]
    add.setr r41, r40, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0
    mv base_lo, r38..r39
    add.setr r41, r40, 0x1a000
    mv address, r41
    ldi start, 1
    wait 0

.code compute0.0, 0xbc00
.stream conv0.input.0, conv0.input
    await s8, 1
    ldi line_bytes_m1, 0xbff
    mv base, r0
    ldi address, 0x65c00
    ldi stride0, 0xc00
    ldi count0_m1, 0x67
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
.stream conv0.weights.0, conv0.weights
    await s7, 2
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0xb3c00
    ldi stride0, 0x300
    ldi stride1, 0x20
    ldi stride2, 0x3000
    ldi count0_m1, 0xf
    ldi count1_m1, 0x17
    ldi count2_m1, 7
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    await s8, 4
    ldi line_bytes_m1, 0x7ff
    ldi address, 0x6f8060
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x1f
    ldi address, 0xcbc00
    ldi count0_m1, 0xf
    ldi count1_m1, 0x17
    ldi count2_m1, 7
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x7ff
    ldi address, 0x6f8860
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x1f
    ldi address, 0xe3c00
    ldi count0_m1, 0xf
    ldi count1_m1, 0x17
    ldi count2_m1, 7
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x7ff
    ldi address, 0x6f9060
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi start, 1
    wait 0
.stream conv0.core.0, conv0.core
    ldi load_shape, 0x4c80e05f
    ldi load_flags, 0x101
    ldi load_beats_m1, 0xbff
    ldi weight_lut0, 0xce00d0
    ldi weight_lut1, 0xca00cc
    ldi weight_lut2, 0xc400c8
    ldi weight_lut3, 0xb800c0
    ldi weight_lut4, 0x380000
    ldi weight_lut5, 0x440040
    ldi weight_lut6, 0x4a0048
    ldi weight_lut7, 0x4e004c
    ldi start, 2
    ldi idle_mask, 2
    wait 0
    ldi load_flags, 0xd02
    ldi load_beats_m1, 0x3f
    ldi start, 2
    wait 0
    ldi idle_mask, 1
    wait 0
    ldi ports, 5
    ldi batch, 0x40067000
    ldi compute, 0x9e460000
    ldi mode, 0x1c0002f8
    ldi pass, 0x467000
    ldi buffer, 0x10000
    ldi 0x14, 0x3f800000
    ldi in_beats_m1, 0x26ff
    ldi out_beats_m1, 0x67f
    ldi crc, 0
    ldi start, 1
    ldi load_flags, 0x181
    ldi load_beats_m1, 0xbff
    ldi start, 2
    ldi idle_mask, 2
    wait 0
    ldi load_flags, 0xd82
    ldi load_beats_m1, 0x3f
    ldi start, 2
    wait 0
    ldi idle_mask, 1
    wait 0
    ldi compute, 0xde460000
    ldi start, 1
    ldi load_flags, 0x101
    ldi load_beats_m1, 0xbff
    ldi start, 2
    ldi idle_mask, 2
    wait 0
    ldi load_flags, 0xd02
    ldi load_beats_m1, 0x3f
    ldi start, 2
    wait 0
    ldi idle_mask, 1
    wait 0
    ldi compute, 0x9e460000
    ldi start, 1
.stream conv0.output.0, conv0.output
    ldi line_bytes_m1, 0x1ff
    mv base, r0
    ldi address, 0xfbc00
    ldi stride0, 0x200
    ldi count0_m1, 0x67
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s3, 1
    ldi address, 0x108c00
    ldi start, 1
    wait 0
    post s3, 2
    ldi address, 0x115c00
    ldi start, 1
    wait 0
    post s3, 3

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
    waitauth conv0
    mv conv0.ocm_base, r0
    add.setr r15, r0, line(conv0.input.0)
    mv conv0.fifo0_address, r15
    ldi conv0.fifo0_lines_m1, lines_m1(conv0.input.0)
    ldi conv0.doorbell, 1
    add.setr r15, r0, line(conv0.weights.0)
    mv conv0.fifo2_address, r15
    ldi conv0.fifo2_lines_m1, lines_m1(conv0.weights.0)
    ldi conv0.doorbell, 4
    add.setr r15, r0, line(conv0.core.0)
    mv conv0.fifo3_address, r15
    ldi conv0.fifo3_lines_m1, lines_m1(conv0.core.0)
    ldi conv0.doorbell, 8
    add.setr r15, r0, line(conv0.output.0)
    mv conv0.fifo4_address, r15
    ldi conv0.fifo4_lines_m1, lines_m1(conv0.output.0)
    ldi conv0.doorbell, 0x10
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
    ldi dram_bytes, 0xbe880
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
