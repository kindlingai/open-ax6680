.axasm 1
.kernel one_value
.ocm 0x65c00, 0x700000
.input t, FP32, 4, 64
.input u, FP32, 4, 64
.input a, FP32, 4, 1
.input b, BF16, 4, 1
.output o8_1_fp32_mul, FP32, 1, 8
.output o8_1_fp32_add, FP32, 1, 8
.output o8_1_fp32_mul_add, FP32, 1, 8
.output o8_1_bf16_mul, FP32, 1, 8
.output o8_1_bf16_add, FP32, 1, 8
.output o8_1_bf16_mul_add, FP32, 1, 8
.output o8_3_fp32_mul, FP32, 3, 8
.output o8_3_fp32_add, FP32, 3, 8
.output o8_3_fp32_mul_add, FP32, 3, 8
.output o8_3_bf16_mul, FP32, 3, 8
.output o8_3_bf16_add, FP32, 3, 8
.output o8_3_bf16_mul_add, FP32, 3, 8
.output o16_1_fp32_mul, FP32, 1, 16
.output o16_1_fp32_add, FP32, 1, 16
.output o16_1_fp32_mul_add, FP32, 1, 16
.output o16_1_bf16_mul, FP32, 1, 16
.output o16_1_bf16_add, FP32, 1, 16
.output o16_1_bf16_mul_add, FP32, 1, 16
.output o16_3_fp32_mul, FP32, 3, 16
.output o16_3_fp32_add, FP32, 3, 16
.output o16_3_fp32_mul_add, FP32, 3, 16
.output o16_3_bf16_mul, FP32, 3, 16
.output o16_3_bf16_add, FP32, 3, 16
.output o16_3_bf16_mul_add, FP32, 3, 16
.output o24_1_fp32_mul, FP32, 1, 24
.output o24_1_fp32_add, FP32, 1, 24
.output o24_1_fp32_mul_add, FP32, 1, 24
.output o24_1_bf16_mul, FP32, 1, 24
.output o24_1_bf16_add, FP32, 1, 24
.output o24_1_bf16_mul_add, FP32, 1, 24
.output o24_3_fp32_mul, FP32, 3, 24
.output o24_3_fp32_add, FP32, 3, 24
.output o24_3_fp32_mul_add, FP32, 3, 24
.output o24_3_bf16_mul, FP32, 3, 24
.output o24_3_bf16_add, FP32, 3, 24
.output o24_3_bf16_mul_add, FP32, 3, 24
.output o40_1_fp32_mul, FP32, 1, 40
.output o40_1_fp32_add, FP32, 1, 40
.output o40_1_fp32_mul_add, FP32, 1, 40
.output o40_1_bf16_mul, FP32, 1, 40
.output o40_1_bf16_add, FP32, 1, 40
.output o40_1_bf16_mul_add, FP32, 1, 40
.output o40_3_fp32_mul, FP32, 3, 40
.output o40_3_fp32_add, FP32, 3, 40
.output o40_3_fp32_mul_add, FP32, 3, 40
.output o40_3_bf16_mul, FP32, 3, 40
.output o40_3_bf16_add, FP32, 3, 40
.output o40_3_bf16_mul_add, FP32, 3, 40
.output o56_1_fp32_mul, FP32, 1, 56
.output o56_1_fp32_add, FP32, 1, 56
.output o56_1_fp32_mul_add, FP32, 1, 56
.output o56_1_bf16_mul, FP32, 1, 56
.output o56_1_bf16_add, FP32, 1, 56
.output o56_1_bf16_mul_add, FP32, 1, 56
.output o56_3_fp32_mul, FP32, 3, 56
.output o56_3_fp32_add, FP32, 3, 56
.output o56_3_fp32_mul_add, FP32, 3, 56
.output o56_3_bf16_mul, FP32, 3, 56
.output o56_3_bf16_add, FP32, 3, 56
.output o56_3_bf16_mul_add, FP32, 3, 56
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
    ldi line_bytes_m1, 0x3ff
    ldm r4..r5, [r0 + 0x18]
    mv base_lo, r4..r5
    ldm r6, [r0 + 0x6f8820]
    add.setr r7, r6, 0
    mv address, r7
    ldi start, 1
    wait 0
    await s8, 5
    ldi line_bytes_m1, 7
    ldm r8..r9, [r0 + 0x38]
    mv base_lo, r8..r9
    ldm r10, [r0 + 0x6f88a0]
    add.setr r7, r10, 0
    mv address, r7
    ldi start, 1
    wait 0
.stream sdma0.ocm_source.0, sdma0.ocm_source
    await s11, 1
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8900
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    await s15, 1
    ldi address, 0x6f8980
    ldi start, 1
    wait 0
    await s11, 2
    ldi address, 0x6f8a00
    ldi start, 1
    wait 0
    await s15, 2
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f8ac0
    ldi start, 1
    wait 0
    await s11, 3
    ldi address, 0x6f8bc0
    ldi start, 1
    wait 0
    await s15, 3
    ldi address, 0x6f8cc0
    ldi start, 1
    wait 0
    await s11, 4
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8da0
    ldi start, 1
    wait 0
    await s15, 4
    ldi address, 0x6f8e60
    ldi start, 1
    wait 0
    await s11, 5
    ldi address, 0x6f8f20
    ldi start, 1
    wait 0
    await s15, 5
    ldi line_bytes_m1, 0xbf
    ldi address, 0x6f9060
    ldi start, 1
    wait 0
    await s11, 6
    ldi address, 0x6f9220
    ldi start, 1
    wait 0
    await s15, 6
    ldi address, 0x6f93e0
    ldi start, 1
    wait 0
    await s11, 7
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f9540
    ldi start, 1
    wait 0
    await s15, 7
    ldi address, 0x6f9640
    ldi start, 1
    wait 0
    await s11, 8
    ldi address, 0x6f9740
    ldi start, 1
    wait 0
    await s15, 8
    ldi line_bytes_m1, 0x11f
    ldi address, 0x6f9900
    ldi start, 1
    wait 0
    await s11, 9
    ldi address, 0x6f9b80
    ldi start, 1
    wait 0
    await s15, 9
    ldi address, 0x6f9e00
    ldi start, 1
    wait 0
    await s11, 0xa
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6fa000
    ldi start, 1
    wait 0
    await s15, 0xa
    ldi address, 0x6fa180
    ldi start, 1
    wait 0
    await s11, 0xb
    ldi address, 0x6fa300
    ldi start, 1
    wait 0
    await s15, 0xb
    ldi line_bytes_m1, 0x1df
    ldi address, 0x6fa5c0
    ldi start, 1
    wait 0
    await s11, 0xc
    ldi address, 0x6fa9c0
    ldi start, 1
    wait 0
    await s15, 0xc
    ldi address, 0x6fadc0
    ldi start, 1
    wait 0
    await s11, 0xd
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6fb0c0
    ldi start, 1
    wait 0
    await s15, 0xd
    ldi address, 0x6fb2c0
    ldi start, 1
    wait 0
    await s11, 0xe
    ldi address, 0x6fb4c0
    ldi start, 1
    wait 0
    await s15, 0xe
    ldi line_bytes_m1, 0x29f
    ldi address, 0x6fb880
    ldi start, 1
    wait 0
    await s11, 0xf
    ldi address, 0x6fbe00
    ldi start, 1
    wait 0
    await s15, 0xf
    ldi address, 0x6fc380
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
    ldi dram_beats_m1, 0x1f
    ldi out_beats_m1, 0x1f
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 2
    ldi out_beats_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 1
    ldi out_beats_m1, 1
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 5
    ldi out_beats_m1, 5
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 2
    ldi out_beats_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 8
    ldi out_beats_m1, 8
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 4
    ldi out_beats_m1, 4
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 0xe
    ldi out_beats_m1, 0xe
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 6
    ldi out_beats_m1, 6
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi ocm_beats_m1, 0x14
    ldi out_beats_m1, 0x14
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
.stream sdma0.target.0, sdma0.target
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8400
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi target, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s7, 1
    ldi line_bytes_m1, 0x3ff
    ldi address, 0x6f8420
    ldi start, 1
    wait 0
    post s7, 2
    ldi line_bytes_m1, 7
    ldi address, 0x6f8880
    ldi start, 1
    wait 0
    post s7, 3
    await s8, 7
    ldi line_bytes_m1, 0x1f
    ldm r38..r39, [r0 + 0x58]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f8920]
    add.setr r41, r40, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0
    await s8, 9
    ldm r42..r43, [r0 + 0x78]
    mv base_lo, r42..r43
    ldm r44, [r0 + 0x6f89a0]
    add.setr r41, r44, 0
    mv address, r41
    ldi start, 1
    wait 0
    await s8, 0xb
    ldm r45..r46, [r0 + 0x98]
    mv base_lo, r45..r46
    ldm r47, [r0 + 0x6f8a20]
    add.setr r41, r47, 0
    mv address, r41
    ldi start, 1
    wait 0
    await s8, 0xd
    ldi line_bytes_m1, 0x5f
    ldm r48..r49, [r0 + 0xb8]
    mv base_lo, r48..r49
    ldm r38, [r0 + 0x6f8b20]
    add.setr r41, r38, 0
    mv address, r41
    ldi start, 1
    wait 0
    await s8, 0xf
    ldm r39..r40, [r0 + 0xd8]
    mv base_lo, r39..r40
    ldm r41, [r0 + 0x6f8c20]
    add.setr r42, r41, 0
    mv address, r42
    ldi start, 1
    wait 0
    await s8, 0x11
    ldm r43..r44, [r0 + 0xf8]
    mv base_lo, r43..r44
    ldm r45, [r0 + 0x6f8d20]
    add.setr r42, r45, 0
    mv address, r42
    ldi start, 1
    wait 0
    await s8, 0x13
    ldi line_bytes_m1, 0x3f
    ldm r46..r47, [r0 + 0x118]
    mv base_lo, r46..r47
    ldm r48, [r0 + 0x6f8de0]
    add.setr r42, r48, 0
    mv address, r42
    ldi start, 1
    wait 0
    await s8, 0x15
    ldm r38..r39, [r0 + 0x138]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f8ea0]
    add.setr r42, r40, 0
    mv address, r42
    ldi start, 1
    wait 0
    await s8, 0x17
    ldm r41..r42, [r0 + 0x158]
    mv base_lo, r41..r42
    ldm r43, [r0 + 0x6f8f60]
    add.setr r44, r43, 0
    mv address, r44
    ldi start, 1
    wait 0
    await s8, 0x19
    ldi line_bytes_m1, 0xbf
    ldm r45..r46, [r0 + 0x178]
    mv base_lo, r45..r46
    ldm r47, [r0 + 0x6f9120]
    add.setr r44, r47, 0
    mv address, r44
    ldi start, 1
    wait 0
    await s8, 0x1b
    ldm r48..r49, [r0 + 0x198]
    mv base_lo, r48..r49
    ldm r38, [r0 + 0x6f92e0]
    add.setr r44, r38, 0
    mv address, r44
    ldi start, 1
    wait 0
    await s8, 0x1d
    ldm r39..r40, [r0 + 0x1b8]
    mv base_lo, r39..r40
    ldm r41, [r0 + 0x6f94a0]
    add.setr r44, r41, 0
    mv address, r44
    ldi start, 1
    wait 0
    await s8, 0x1f
    ldi line_bytes_m1, 0x5f
    ldm r42..r43, [r0 + 0x1d8]
    mv base_lo, r42..r43
    ldm r44, [r0 + 0x6f95a0]
    add.setr r45, r44, 0
    mv address, r45
    ldi start, 1
    wait 0
    await s8, 0x21
    ldm r46..r47, [r0 + 0x1f8]
    mv base_lo, r46..r47
    ldm r48, [r0 + 0x6f96a0]
    add.setr r45, r48, 0
    mv address, r45
    ldi start, 1
    wait 0
    await s8, 0x23
    ldm r38..r39, [r0 + 0x218]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f97a0]
    add.setr r45, r40, 0
    mv address, r45
    ldi start, 1
    wait 0
    await s8, 0x25
    ldi line_bytes_m1, 0x11f
    ldm r41..r42, [r0 + 0x238]
    mv base_lo, r41..r42
    ldm r43, [r0 + 0x6f9a20]
    add.setr r45, r43, 0
    mv address, r45
    ldi start, 1
    wait 0
    await s8, 0x27
    ldm r44..r45, [r0 + 0x258]
    mv base_lo, r44..r45
    ldm r46, [r0 + 0x6f9ca0]
    add.setr r47, r46, 0
    mv address, r47
    ldi start, 1
    wait 0
    await s8, 0x29
    ldm r48..r49, [r0 + 0x278]
    mv base_lo, r48..r49
    ldm r38, [r0 + 0x6f9f20]
    add.setr r47, r38, 0
    mv address, r47
    ldi start, 1
    wait 0
    await s8, 0x2b
    ldi line_bytes_m1, 0x9f
    ldm r39..r40, [r0 + 0x298]
    mv base_lo, r39..r40
    ldm r41, [r0 + 0x6fa0a0]
    add.setr r47, r41, 0
    mv address, r47
    ldi start, 1
    wait 0
    await s8, 0x2d
    ldm r42..r43, [r0 + 0x2b8]
    mv base_lo, r42..r43
    ldm r44, [r0 + 0x6fa220]
    add.setr r47, r44, 0
    mv address, r47
    ldi start, 1
    wait 0
    await s8, 0x2f
    ldm r45..r46, [r0 + 0x2d8]
    mv base_lo, r45..r46
    ldm r47, [r0 + 0x6fa3a0]
    add.setr r48, r47, 0
    mv address, r48
    ldi start, 1
    wait 0
    await s8, 0x31
    ldi line_bytes_m1, 0x1df
    ldm r38..r39, [r0 + 0x2f8]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6fa7a0]
    add.setr r48, r40, 0
    mv address, r48
    ldi start, 1
    wait 0
    await s8, 0x33
    ldm r41..r42, [r0 + 0x318]
    mv base_lo, r41..r42
    ldm r43, [r0 + 0x6faba0]
    add.setr r48, r43, 0
    mv address, r48
    ldi start, 1
    wait 0
    await s8, 0x35
    ldm r44..r45, [r0 + 0x338]
    mv base_lo, r44..r45
    ldm r46, [r0 + 0x6fafa0]
    add.setr r48, r46, 0
    mv address, r48
    ldi start, 1
    wait 0
    await s8, 0x37
    ldi line_bytes_m1, 0xdf
    ldm r47..r48, [r0 + 0x358]
    mv base_lo, r47..r48
    ldm r49, [r0 + 0x6fb1a0]
    add.setr r38, r49, 0
    mv address, r38
    ldi start, 1
    wait 0
    await s8, 0x39
    ldm r39..r40, [r0 + 0x378]
    mv base_lo, r39..r40
    ldm r41, [r0 + 0x6fb3a0]
    add.setr r38, r41, 0
    mv address, r38
    ldi start, 1
    wait 0
    await s8, 0x3b
    ldm r42..r43, [r0 + 0x398]
    mv base_lo, r42..r43
    ldm r44, [r0 + 0x6fb5a0]
    add.setr r38, r44, 0
    mv address, r38
    ldi start, 1
    wait 0
    await s8, 0x3d
    ldi line_bytes_m1, 0x29f
    ldm r45..r46, [r0 + 0x3b8]
    mv base_lo, r45..r46
    ldm r47, [r0 + 0x6fbb20]
    add.setr r38, r47, 0
    mv address, r38
    ldi start, 1
    wait 0
    await s8, 0x3f
    ldm r48..r49, [r0 + 0x3d8]
    mv base_lo, r48..r49
    ldm r38, [r0 + 0x6fc0a0]
    add.setr r39, r38, 0
    mv address, r39
    ldi start, 1
    wait 0
    await s8, 0x41
    ldm r40..r41, [r0 + 0x3f8]
    mv base_lo, r40..r41
    ldm r42, [r0 + 0x6fc620]
    add.setr r39, r42, 0
    mv address, r39
    ldi start, 1
    wait 0
.stream sdma1.source.0, sdma1.source
    await s7, 1
    ldi line_bytes_m1, 0x3ff
    ldm r2..r3, [r0 + 8]
    mv base_lo, r2..r3
    ldm r4, [r0 + 0x6f8400]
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
    ldi line_bytes_m1, 0xf
    ldm r10..r11, [r0 + 0x28]
    mv base_lo, r10..r11
    ldm r12, [r0 + 0x6f8860]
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
    ldm r4..r5, [r0 + 0x50]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x60]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x70]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x80]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x90]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0xa0]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0xb0]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0xc0]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0xd0]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0xe0]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0xf0]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x100]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0x110]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x120]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x130]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x140]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x150]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x160]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0x170]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x180]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x190]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x1a0]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x1b0]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x1c0]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0x1d0]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x1e0]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x1f0]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x200]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x210]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x220]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0x230]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x240]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x250]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x260]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x270]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x280]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0x290]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x2a0]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x2b0]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x2c0]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x2d0]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x2e0]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0x2f0]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x300]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x310]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x320]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x330]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x340]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0x350]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x360]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x370]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x380]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x390]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x3a0]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
    ldm r4..r5, [r0 + 0x3b0]
    mv base_lo, r4..r5
    ldi start, 1
    wait 0
    ldm r6..r7, [r0 + 0x3c0]
    mv base_lo, r6..r7
    ldi start, 1
    wait 0
    ldm r8..r9, [r0 + 0x3d0]
    mv base_lo, r8..r9
    ldi start, 1
    wait 0
    ldm r10..r11, [r0 + 0x3e0]
    mv base_lo, r10..r11
    ldi start, 1
    wait 0
    ldm r12..r13, [r0 + 0x3f0]
    mv base_lo, r12..r13
    ldi start, 1
    wait 0
    ldm r2..r3, [r0 + 0x400]
    mv base_lo, r2..r3
    ldi start, 1
    wait 0
.stream sdma1.ocm_source.0, sdma1.ocm_source
    await s9, 1
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f88c0
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    await s13, 1
    ldi address, 0x6f8940
    ldi start, 1
    wait 0
    await s9, 2
    ldi address, 0x6f89c0
    ldi start, 1
    wait 0
    await s13, 2
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f8a40
    ldi start, 1
    wait 0
    await s9, 3
    ldi address, 0x6f8b40
    ldi start, 1
    wait 0
    await s13, 3
    ldi address, 0x6f8c40
    ldi start, 1
    wait 0
    await s9, 4
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8d40
    ldi start, 1
    wait 0
    await s13, 4
    ldi address, 0x6f8e00
    ldi start, 1
    wait 0
    await s9, 5
    ldi address, 0x6f8ec0
    ldi start, 1
    wait 0
    await s13, 5
    ldi line_bytes_m1, 0xbf
    ldi address, 0x6f8f80
    ldi start, 1
    wait 0
    await s9, 6
    ldi address, 0x6f9140
    ldi start, 1
    wait 0
    await s13, 6
    ldi address, 0x6f9300
    ldi start, 1
    wait 0
    await s9, 7
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f94c0
    ldi start, 1
    wait 0
    await s13, 7
    ldi address, 0x6f95c0
    ldi start, 1
    wait 0
    await s9, 8
    ldi address, 0x6f96c0
    ldi start, 1
    wait 0
    await s13, 8
    ldi line_bytes_m1, 0x11f
    ldi address, 0x6f97c0
    ldi start, 1
    wait 0
    await s9, 9
    ldi address, 0x6f9a40
    ldi start, 1
    wait 0
    await s13, 9
    ldi address, 0x6f9cc0
    ldi start, 1
    wait 0
    await s9, 0xa
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6f9f40
    ldi start, 1
    wait 0
    await s13, 0xa
    ldi address, 0x6fa0c0
    ldi start, 1
    wait 0
    await s9, 0xb
    ldi address, 0x6fa240
    ldi start, 1
    wait 0
    await s13, 0xb
    ldi line_bytes_m1, 0x1df
    ldi address, 0x6fa3c0
    ldi start, 1
    wait 0
    await s9, 0xc
    ldi address, 0x6fa7c0
    ldi start, 1
    wait 0
    await s13, 0xc
    ldi address, 0x6fabc0
    ldi start, 1
    wait 0
    await s9, 0xd
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6fafc0
    ldi start, 1
    wait 0
    await s13, 0xd
    ldi address, 0x6fb1c0
    ldi start, 1
    wait 0
    await s9, 0xe
    ldi address, 0x6fb3c0
    ldi start, 1
    wait 0
    await s13, 0xe
    ldi line_bytes_m1, 0x29f
    ldi address, 0x6fb5c0
    ldi start, 1
    wait 0
    await s9, 0xf
    ldi address, 0x6fbb40
    ldi start, 1
    wait 0
    await s13, 0xf
    ldi address, 0x6fc0c0
    ldi start, 1
    wait 0
.stream sdma1.core.0, sdma1.core
    ldi flags, 2
    ldi dram_beats_m1, 0x1f
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0x1f
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 2
    ldi out_beats_m1, 2
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 2
    ldi out_beats_m1, 2
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 2
    ldi out_beats_m1, 2
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 1
    ldi out_beats_m1, 1
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 1
    ldi out_beats_m1, 1
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 1
    ldi out_beats_m1, 1
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 5
    ldi out_beats_m1, 5
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 5
    ldi out_beats_m1, 5
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 5
    ldi out_beats_m1, 5
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 2
    ldi out_beats_m1, 2
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 2
    ldi out_beats_m1, 2
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 2
    ldi out_beats_m1, 2
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 8
    ldi out_beats_m1, 8
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 8
    ldi out_beats_m1, 8
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 8
    ldi out_beats_m1, 8
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 4
    ldi out_beats_m1, 4
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 4
    ldi out_beats_m1, 4
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 4
    ldi out_beats_m1, 4
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0xe
    ldi out_beats_m1, 0xe
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0xe
    ldi out_beats_m1, 0xe
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0xe
    ldi out_beats_m1, 0xe
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 6
    ldi out_beats_m1, 6
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 6
    ldi out_beats_m1, 6
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 6
    ldi out_beats_m1, 6
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0x14
    ldi out_beats_m1, 0x14
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0x14
    ldi out_beats_m1, 0x14
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0x14
    ldi out_beats_m1, 0x14
    ldi start, 1
    wait 0
    ldi flags, 2
    ldi ocm_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
.stream sdma1.target.0, sdma1.target
    ldi line_bytes_m1, 0x3ff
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
    ldi line_bytes_m1, 3
    ldi address, 0x6f8820
    ldi start, 1
    wait 0
    post s8, 2
    ldi address, 0x6f8860
    ldi start, 1
    wait 0
    post s8, 3
    ldi line_bytes_m1, 0xf
    ldi address, 0x6f8840
    ldi start, 1
    wait 0
    post s8, 4
    ldi line_bytes_m1, 3
    ldi address, 0x6f88a0
    ldi start, 1
    wait 0
    post s8, 5
    ldi address, 0x6f88e0
    ldi start, 1
    wait 0
    post s8, 6
    await s8, 6
    ldi line_bytes_m1, 0x1f
    ldm r38..r39, [r0 + 0x48]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f88e0]
    add.setr r41, r40, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8920
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 7
    ldi address, 0x6f8960
    ldi start, 1
    wait 0
    post s8, 8
    await s8, 8
    ldi line_bytes_m1, 0x1f
    ldm r42..r43, [r0 + 0x68]
    mv base_lo, r42..r43
    ldm r44, [r0 + 0x6f8960]
    add.setr r41, r44, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f89a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 9
    ldi address, 0x6f89e0
    ldi start, 1
    wait 0
    post s8, 0xa
    await s8, 0xa
    ldi line_bytes_m1, 0x1f
    ldm r45..r46, [r0 + 0x88]
    mv base_lo, r45..r46
    ldm r47, [r0 + 0x6f89e0]
    add.setr r41, r47, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8a20
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0xb
    ldi address, 0x6f8aa0
    ldi start, 1
    wait 0
    post s8, 0xc
    await s8, 0xc
    ldi line_bytes_m1, 0x5f
    ldm r48..r49, [r0 + 0xa8]
    mv base_lo, r48..r49
    ldm r38, [r0 + 0x6f8aa0]
    add.setr r41, r38, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8b20
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0xd
    ldi address, 0x6f8ba0
    ldi start, 1
    wait 0
    post s8, 0xe
    await s8, 0xe
    ldi line_bytes_m1, 0x5f
    ldm r39..r40, [r0 + 0xc8]
    mv base_lo, r39..r40
    ldm r41, [r0 + 0x6f8ba0]
    add.setr r42, r41, 0
    mv address, r42
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8c20
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0xf
    ldi address, 0x6f8ca0
    ldi start, 1
    wait 0
    post s8, 0x10
    await s8, 0x10
    ldi line_bytes_m1, 0x5f
    ldm r43..r44, [r0 + 0xe8]
    mv base_lo, r43..r44
    ldm r45, [r0 + 0x6f8ca0]
    add.setr r42, r45, 0
    mv address, r42
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8d20
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x11
    ldi address, 0x6f8d80
    ldi start, 1
    wait 0
    post s8, 0x12
    await s8, 0x12
    ldi line_bytes_m1, 0x3f
    ldm r46..r47, [r0 + 0x108]
    mv base_lo, r46..r47
    ldm r48, [r0 + 0x6f8d80]
    add.setr r42, r48, 0
    mv address, r42
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8de0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x13
    ldi address, 0x6f8e40
    ldi start, 1
    wait 0
    post s8, 0x14
    await s8, 0x14
    ldi line_bytes_m1, 0x3f
    ldm r38..r39, [r0 + 0x128]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f8e40]
    add.setr r42, r40, 0
    mv address, r42
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8ea0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x15
    ldi address, 0x6f8f00
    ldi start, 1
    wait 0
    post s8, 0x16
    await s8, 0x16
    ldi line_bytes_m1, 0x3f
    ldm r41..r42, [r0 + 0x148]
    mv base_lo, r41..r42
    ldm r43, [r0 + 0x6f8f00]
    add.setr r44, r43, 0
    mv address, r44
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f8f60
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x17
    ldi address, 0x6f9040
    ldi start, 1
    wait 0
    post s8, 0x18
    await s8, 0x18
    ldi line_bytes_m1, 0xbf
    ldm r45..r46, [r0 + 0x168]
    mv base_lo, r45..r46
    ldm r47, [r0 + 0x6f9040]
    add.setr r44, r47, 0
    mv address, r44
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f9120
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x19
    ldi address, 0x6f9200
    ldi start, 1
    wait 0
    post s8, 0x1a
    await s8, 0x1a
    ldi line_bytes_m1, 0xbf
    ldm r48..r49, [r0 + 0x188]
    mv base_lo, r48..r49
    ldm r38, [r0 + 0x6f9200]
    add.setr r44, r38, 0
    mv address, r44
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f92e0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x1b
    ldi address, 0x6f93c0
    ldi start, 1
    wait 0
    post s8, 0x1c
    await s8, 0x1c
    ldi line_bytes_m1, 0xbf
    ldm r39..r40, [r0 + 0x1a8]
    mv base_lo, r39..r40
    ldm r41, [r0 + 0x6f93c0]
    add.setr r44, r41, 0
    mv address, r44
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f94a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x1d
    ldi address, 0x6f9520
    ldi start, 1
    wait 0
    post s8, 0x1e
    await s8, 0x1e
    ldi line_bytes_m1, 0x5f
    ldm r42..r43, [r0 + 0x1c8]
    mv base_lo, r42..r43
    ldm r44, [r0 + 0x6f9520]
    add.setr r45, r44, 0
    mv address, r45
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f95a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x1f
    ldi address, 0x6f9620
    ldi start, 1
    wait 0
    post s8, 0x20
    await s8, 0x20
    ldi line_bytes_m1, 0x5f
    ldm r46..r47, [r0 + 0x1e8]
    mv base_lo, r46..r47
    ldm r48, [r0 + 0x6f9620]
    add.setr r45, r48, 0
    mv address, r45
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f96a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x21
    ldi address, 0x6f9720
    ldi start, 1
    wait 0
    post s8, 0x22
    await s8, 0x22
    ldi line_bytes_m1, 0x5f
    ldm r38..r39, [r0 + 0x208]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6f9720]
    add.setr r45, r40, 0
    mv address, r45
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f97a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x23
    ldi address, 0x6f98e0
    ldi start, 1
    wait 0
    post s8, 0x24
    await s8, 0x24
    ldi line_bytes_m1, 0x11f
    ldm r41..r42, [r0 + 0x228]
    mv base_lo, r41..r42
    ldm r43, [r0 + 0x6f98e0]
    add.setr r45, r43, 0
    mv address, r45
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f9a20
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x25
    ldi address, 0x6f9b60
    ldi start, 1
    wait 0
    post s8, 0x26
    await s8, 0x26
    ldi line_bytes_m1, 0x11f
    ldm r44..r45, [r0 + 0x248]
    mv base_lo, r44..r45
    ldm r46, [r0 + 0x6f9b60]
    add.setr r47, r46, 0
    mv address, r47
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f9ca0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x27
    ldi address, 0x6f9de0
    ldi start, 1
    wait 0
    post s8, 0x28
    await s8, 0x28
    ldi line_bytes_m1, 0x11f
    ldm r48..r49, [r0 + 0x268]
    mv base_lo, r48..r49
    ldm r38, [r0 + 0x6f9de0]
    add.setr r47, r38, 0
    mv address, r47
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6f9f20
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x29
    ldi address, 0x6f9fe0
    ldi start, 1
    wait 0
    post s8, 0x2a
    await s8, 0x2a
    ldi line_bytes_m1, 0x9f
    ldm r39..r40, [r0 + 0x288]
    mv base_lo, r39..r40
    ldm r41, [r0 + 0x6f9fe0]
    add.setr r47, r41, 0
    mv address, r47
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fa0a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x2b
    ldi address, 0x6fa160
    ldi start, 1
    wait 0
    post s8, 0x2c
    await s8, 0x2c
    ldi line_bytes_m1, 0x9f
    ldm r42..r43, [r0 + 0x2a8]
    mv base_lo, r42..r43
    ldm r44, [r0 + 0x6fa160]
    add.setr r47, r44, 0
    mv address, r47
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fa220
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x2d
    ldi address, 0x6fa2e0
    ldi start, 1
    wait 0
    post s8, 0x2e
    await s8, 0x2e
    ldi line_bytes_m1, 0x9f
    ldm r45..r46, [r0 + 0x2c8]
    mv base_lo, r45..r46
    ldm r47, [r0 + 0x6fa2e0]
    add.setr r48, r47, 0
    mv address, r48
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fa3a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x2f
    ldi address, 0x6fa5a0
    ldi start, 1
    wait 0
    post s8, 0x30
    await s8, 0x30
    ldi line_bytes_m1, 0x1df
    ldm r38..r39, [r0 + 0x2e8]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6fa5a0]
    add.setr r48, r40, 0
    mv address, r48
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fa7a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x31
    ldi address, 0x6fa9a0
    ldi start, 1
    wait 0
    post s8, 0x32
    await s8, 0x32
    ldi line_bytes_m1, 0x1df
    ldm r41..r42, [r0 + 0x308]
    mv base_lo, r41..r42
    ldm r43, [r0 + 0x6fa9a0]
    add.setr r48, r43, 0
    mv address, r48
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6faba0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x33
    ldi address, 0x6fada0
    ldi start, 1
    wait 0
    post s8, 0x34
    await s8, 0x34
    ldi line_bytes_m1, 0x1df
    ldm r44..r45, [r0 + 0x328]
    mv base_lo, r44..r45
    ldm r46, [r0 + 0x6fada0]
    add.setr r48, r46, 0
    mv address, r48
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fafa0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x35
    ldi address, 0x6fb0a0
    ldi start, 1
    wait 0
    post s8, 0x36
    await s8, 0x36
    ldi line_bytes_m1, 0xdf
    ldm r47..r48, [r0 + 0x348]
    mv base_lo, r47..r48
    ldm r49, [r0 + 0x6fb0a0]
    add.setr r38, r49, 0
    mv address, r38
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fb1a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x37
    ldi address, 0x6fb2a0
    ldi start, 1
    wait 0
    post s8, 0x38
    await s8, 0x38
    ldi line_bytes_m1, 0xdf
    ldm r39..r40, [r0 + 0x368]
    mv base_lo, r39..r40
    ldm r41, [r0 + 0x6fb2a0]
    add.setr r38, r41, 0
    mv address, r38
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fb3a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x39
    ldi address, 0x6fb4a0
    ldi start, 1
    wait 0
    post s8, 0x3a
    await s8, 0x3a
    ldi line_bytes_m1, 0xdf
    ldm r42..r43, [r0 + 0x388]
    mv base_lo, r42..r43
    ldm r44, [r0 + 0x6fb4a0]
    add.setr r38, r44, 0
    mv address, r38
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fb5a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x3b
    ldi address, 0x6fb860
    ldi start, 1
    wait 0
    post s8, 0x3c
    await s8, 0x3c
    ldi line_bytes_m1, 0x29f
    ldm r45..r46, [r0 + 0x3a8]
    mv base_lo, r45..r46
    ldm r47, [r0 + 0x6fb860]
    add.setr r38, r47, 0
    mv address, r38
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fbb20
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x3d
    ldi address, 0x6fbde0
    ldi start, 1
    wait 0
    post s8, 0x3e
    await s8, 0x3e
    ldi line_bytes_m1, 0x29f
    ldm r48..r49, [r0 + 0x3c8]
    mv base_lo, r48..r49
    ldm r38, [r0 + 0x6fbde0]
    add.setr r39, r38, 0
    mv address, r39
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fc0a0
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x3f
    ldi address, 0x6fc360
    ldi start, 1
    wait 0
    post s8, 0x40
    await s8, 0x40
    ldi line_bytes_m1, 0x29f
    ldm r40..r41, [r0 + 0x3e8]
    mv base_lo, r40..r41
    ldm r42, [r0 + 0x6fc360]
    add.setr r39, r42, 0
    mv address, r39
    ldi target, 0x40
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    mv base_lo, r0..r1
    ldi address, 0x6fc620
    ldi target, 0
    ldi start, 1
    wait 0
    post s8, 0x41

.code compute0.0, 0xbc00
.stream teng0.in0.0, teng0.in0
    await s8, 1
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8000
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi stride0, 0x100
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x3f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x5f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x9f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0xdf
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
.stream teng0.in1.0, teng0.in1
    await s8, 4
    ldi line_bytes_m1, 3
    mv base, r0
    ldi address, 0x6f8840
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi stride0, 4
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
.stream teng0.in2.0, teng0.in2
    await s7, 3
    ldi line_bytes_m1, 1
    mv base, r0
    ldi address, 0x6f8880
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x1f
    ldi address, 0x6f8420
    ldi stride0, 0x100
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8420
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f8420
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6f8420
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6f8420
    ldi count0_m1, 2
    ldi start, 1
    wait 0
.stream teng0.core.0, teng0.core
    ldi 0x2a, 0
    ldi flags, 0x164
    ldi 0x0c, 0
    ldi 0x0e, 0
    ldi 0x10, 0
    ldi 0x27, 0
    ldi 0x28, 0
    ldi 0x34, 0
    ldi 0x35, 0
    ldi 0x36, 0
    ldi 0x37, 0
    ldi 0x38, 0
    ldi 0x4a, 0
    ldi in0_beats_m1, 0
    ldi 0x08, 0
    ldi 0x0b, 0
    ldi in0_type, 0x1c000000
    ldi in0_elements_m1, 7
    ldi in1_beats_m1, 0
    ldi 0x09, 0
    ldi 0x0d, 0x1b000007
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 7
    ldi 0x0a, 0
    ldi 0x0f, 0
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 0
    ldi out_type, 0x1c000000
    ldi out_elements_m1, 7
    ldi fp_op, 0x4002
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0f, 0x1a00000f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0xf
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 2
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1b000007
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 7
    ldi in2_beats_m1, 2
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 7
    ldi out_beats_m1, 2
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 1
    ldi in0_elements_m1, 0xf
    ldi in1_beats_m1, 0
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 1
    ldi out_elements_m1, 0xf
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0f, 0x1a00000f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0xf
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 5
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1b000007
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 7
    ldi in2_beats_m1, 5
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi out_beats_m1, 5
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 2
    ldi in0_elements_m1, 0x17
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1b00000f
    ldi in1_elements_m1, 0xf
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 2
    ldi out_elements_m1, 0x17
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0f, 0x1a00001f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x1f
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 8
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1b00000f
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 0xf
    ldi in2_beats_m1, 8
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x17
    ldi out_beats_m1, 8
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 4
    ldi in0_elements_m1, 0x27
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1b000017
    ldi in1_elements_m1, 0x17
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 4
    ldi out_elements_m1, 0x27
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0f, 0x1a00002f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x2f
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 0xe
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1b000017
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 0x17
    ldi in2_beats_m1, 0xe
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x27
    ldi out_beats_m1, 0xe
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 6
    ldi in0_elements_m1, 0x37
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1b00001f
    ldi in1_elements_m1, 0x1f
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 6
    ldi out_elements_m1, 0x37
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0f, 0x1a00003f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x3f
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 0x14
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1b00001f
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 0x1f
    ldi in2_beats_m1, 0x14
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x37
    ldi out_beats_m1, 0x14
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
.stream teng0.output.0, teng0.output
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f88c0
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s9, 1
    ldi address, 0x6f89c0
    ldi start, 1
    wait 0
    post s9, 2
    ldi address, 0x6f8b40
    ldi stride0, 0x20
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s9, 3
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8d40
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s9, 4
    ldi address, 0x6f8ec0
    ldi start, 1
    wait 0
    post s9, 5
    ldi address, 0x6f9140
    ldi stride0, 0x40
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s9, 6
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f94c0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s9, 7
    ldi address, 0x6f96c0
    ldi start, 1
    wait 0
    post s9, 8
    ldi address, 0x6f9a40
    ldi stride0, 0x60
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s9, 9
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6f9f40
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s9, 0xa
    ldi address, 0x6fa240
    ldi start, 1
    wait 0
    post s9, 0xb
    ldi address, 0x6fa7c0
    ldi stride0, 0xa0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s9, 0xc
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6fafc0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s9, 0xd
    ldi address, 0x6fb3c0
    ldi start, 1
    wait 0
    post s9, 0xe
    ldi address, 0x6fbb40
    ldi stride0, 0xe0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s9, 0xf
.stream teng1.in0.0, teng1.in0
    await s8, 1
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8000
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi stride0, 0x100
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x3f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x5f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x9f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0xdf
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
.stream teng1.in1.0, teng1.in1
    await s7, 3
    ldi line_bytes_m1, 1
    mv base, r0
    ldi address, 0x6f8880
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi stride0, 2
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
.stream teng1.in2.0, teng1.in2
    await s8, 4
    ldi line_bytes_m1, 3
    mv base, r0
    ldi address, 0x6f8840
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    await s7, 2
    ldi line_bytes_m1, 0x1f
    ldi address, 0x6f8420
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8420
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f8420
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6f8420
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6f8420
    ldi start, 1
    wait 0
.stream teng1.core.0, teng1.core
    ldi 0x2a, 0
    ldi flags, 0x1a4
    ldi 0x0c, 0
    ldi 0x0e, 0
    ldi 0x10, 0
    ldi 0x27, 0
    ldi 0x28, 0
    ldi 0x34, 0
    ldi 0x35, 0
    ldi 0x36, 0
    ldi 0x37, 0
    ldi 0x38, 0
    ldi 0x4a, 0
    ldi in0_beats_m1, 0
    ldi 0x08, 0
    ldi 0x0b, 0
    ldi in0_type, 0x1c000000
    ldi in0_elements_m1, 7
    ldi 0x09, 0
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0a, 0
    ldi 0x0f, 0x1b000007
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 7
    ldi out_beats_m1, 0
    ldi out_type, 0x1c000000
    ldi out_elements_m1, 7
    ldi fp_op, 0x4010
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1a00000f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0xf
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 2
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 2
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 1
    ldi in0_elements_m1, 0xf
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi 0x0f, 0x1b000007
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 7
    ldi out_beats_m1, 1
    ldi out_elements_m1, 0xf
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1a00000f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0xf
    ldi in2_beats_m1, 1
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0xf
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 5
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 5
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 2
    ldi in0_elements_m1, 0x17
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0f, 0x1b00000f
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 0xf
    ldi out_beats_m1, 2
    ldi out_elements_m1, 0x17
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1a00001f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0x1f
    ldi in2_beats_m1, 2
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x17
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 8
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 8
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 4
    ldi in0_elements_m1, 0x27
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0f, 0x1b000017
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 0x17
    ldi out_beats_m1, 4
    ldi out_elements_m1, 0x27
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1a00002f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0x2f
    ldi in2_beats_m1, 4
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x27
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 0xe
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 0xe
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 6
    ldi in0_elements_m1, 0x37
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0f, 0x1b00001f
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 0x1f
    ldi out_beats_m1, 6
    ldi out_elements_m1, 0x37
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1a00003f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0x3f
    ldi in2_beats_m1, 6
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x37
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 0x14
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 0x14
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
.stream teng1.output.0, teng1.output
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8900
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s11, 1
    ldi address, 0x6f8a00
    ldi start, 1
    wait 0
    post s11, 2
    ldi address, 0x6f8bc0
    ldi stride0, 0x20
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s11, 3
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8da0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s11, 4
    ldi address, 0x6f8f20
    ldi start, 1
    wait 0
    post s11, 5
    ldi address, 0x6f9220
    ldi stride0, 0x40
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s11, 6
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f9540
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s11, 7
    ldi address, 0x6f9740
    ldi start, 1
    wait 0
    post s11, 8
    ldi address, 0x6f9b80
    ldi stride0, 0x60
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s11, 9
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6fa000
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s11, 0xa
    ldi address, 0x6fa300
    ldi start, 1
    wait 0
    post s11, 0xb
    ldi address, 0x6fa9c0
    ldi stride0, 0xa0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s11, 0xc
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6fb0c0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s11, 0xd
    ldi address, 0x6fb4c0
    ldi start, 1
    wait 0
    post s11, 0xe
    ldi address, 0x6fbe00
    ldi stride0, 0xe0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s11, 0xf
.stream teng2.in0.0, teng2.in0
    await s8, 1
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8000
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi stride0, 0x100
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x3f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x5f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x9f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0xdf
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
.stream teng2.in1.0, teng2.in1
    await s8, 4
    ldi line_bytes_m1, 3
    mv base, r0
    ldi address, 0x6f8840
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi stride0, 4
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
.stream teng2.in2.0, teng2.in2
    await s7, 2
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8420
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    await s7, 3
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi stride0, 2
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8420
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f8420
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6f8420
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6f8420
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 1
    ldi address, 0x6f8880
    ldi count0_m1, 2
    ldi start, 1
    wait 0
.stream teng2.core.0, teng2.core
    ldi 0x2a, 0
    ldi flags, 0x1e4
    ldi 0x0c, 0
    ldi 0x0e, 0
    ldi 0x10, 0
    ldi 0x27, 0
    ldi 0x28, 0
    ldi 0x34, 0
    ldi 0x35, 0
    ldi 0x36, 0
    ldi 0x37, 0
    ldi 0x38, 0
    ldi 0x4a, 0
    ldi in0_beats_m1, 0
    ldi 0x08, 0
    ldi 0x0b, 0
    ldi in0_type, 0x1c000000
    ldi in0_elements_m1, 7
    ldi in1_beats_m1, 0
    ldi 0x09, 0
    ldi 0x0d, 0x1b000007
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 7
    ldi in2_beats_m1, 0
    ldi 0x0a, 0
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 7
    ldi out_beats_m1, 0
    ldi out_type, 0x1c000000
    ldi out_elements_m1, 7
    ldi fp_op, 0x4012
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 2
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 2
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 2
    ldi 0x0f, 0x1a00000f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0xf
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 1
    ldi in0_elements_m1, 0xf
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1b000007
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 7
    ldi in2_beats_m1, 1
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi out_beats_m1, 1
    ldi out_elements_m1, 0xf
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 5
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 5
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 2
    ldi 0x0f, 0x1a00000f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0xf
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 2
    ldi in0_elements_m1, 0x17
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1b00000f
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 0xf
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x17
    ldi out_beats_m1, 2
    ldi out_elements_m1, 0x17
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 8
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 8
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi 0x0f, 0x1a00001f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x1f
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 4
    ldi in0_elements_m1, 0x27
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1b000017
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 0x17
    ldi in2_beats_m1, 4
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x27
    ldi out_beats_m1, 4
    ldi out_elements_m1, 0x27
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 0xe
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 0xe
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 2
    ldi 0x0f, 0x1a00002f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x2f
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in0_beats_m1, 6
    ldi in0_elements_m1, 0x37
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1b00001f
    ldi in1_type, 0x3c000000
    ldi in1_elements_m1, 0x1f
    ldi in2_beats_m1, 6
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x37
    ldi out_beats_m1, 6
    ldi out_elements_m1, 0x37
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 0x14
    ldi in1_beats_m1, 2
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 0x14
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 2
    ldi 0x0f, 0x1a00003f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x3f
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
.stream teng2.output.0, teng2.output
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8940
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s13, 1
    ldi address, 0x6f8a40
    ldi stride0, 0x20
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s13, 2
    ldi address, 0x6f8c40
    ldi start, 1
    wait 0
    post s13, 3
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8e00
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s13, 4
    ldi address, 0x6f8f80
    ldi stride0, 0x40
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s13, 5
    ldi address, 0x6f9300
    ldi start, 1
    wait 0
    post s13, 6
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f95c0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s13, 7
    ldi address, 0x6f97c0
    ldi stride0, 0x60
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s13, 8
    ldi address, 0x6f9cc0
    ldi start, 1
    wait 0
    post s13, 9
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6fa0c0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s13, 0xa
    ldi address, 0x6fa3c0
    ldi stride0, 0xa0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s13, 0xb
    ldi address, 0x6fabc0
    ldi start, 1
    wait 0
    post s13, 0xc
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6fb1c0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s13, 0xd
    ldi address, 0x6fb5c0
    ldi stride0, 0xe0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s13, 0xe
    ldi address, 0x6fc0c0
    ldi start, 1
    wait 0
    post s13, 0xf
.stream teng3.in0.0, teng3.in0
    await s8, 1
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8000
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi stride0, 0x100
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x3f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x5f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x9f
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0xdf
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
.stream teng3.in1.0, teng3.in1
    await s7, 3
    ldi line_bytes_m1, 1
    mv base, r0
    ldi address, 0x6f8880
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi stride0, 2
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
.stream teng3.in2.0, teng3.in2
    await s8, 4
    ldi line_bytes_m1, 3
    mv base, r0
    ldi address, 0x6f8840
    ldi stride0, 4
    ldi count0_m1, 2
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    await s7, 2
    ldi line_bytes_m1, 0x1f
    ldi address, 0x6f8420
    ldi stride0, 0x100
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi stride0, 4
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8420
    ldi stride0, 0x100
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi stride0, 4
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f8420
    ldi stride0, 0x100
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi stride0, 4
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6f8420
    ldi stride0, 0x100
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 3
    ldi address, 0x6f8840
    ldi stride0, 4
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6f8420
    ldi stride0, 0x100
    ldi start, 1
    wait 0
.stream teng3.core.0, teng3.core
    ldi 0x2a, 0
    ldi flags, 0x164
    ldi 0x0c, 0
    ldi 0x0e, 0
    ldi 0x10, 0
    ldi 0x27, 0
    ldi 0x28, 0
    ldi 0x34, 0
    ldi 0x35, 0
    ldi 0x36, 0
    ldi 0x37, 0
    ldi 0x38, 0
    ldi 0x4a, 0
    ldi in0_beats_m1, 0
    ldi 0x08, 0
    ldi 0x0b, 0
    ldi in0_type, 0x1c000000
    ldi in0_elements_m1, 7
    ldi in1_beats_m1, 0
    ldi 0x09, 0
    ldi 0x0d, 0x1a00000f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0xf
    ldi 0x0a, 0
    ldi 0x0f, 0
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 0
    ldi out_type, 0x1c000000
    ldi out_elements_m1, 7
    ldi fp_op, 0x4002
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 2
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 2
    ldi 0x0f, 0x1b000007
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 7
    ldi out_beats_m1, 2
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1a00000f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0xf
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 1
    ldi in0_elements_m1, 0xf
    ldi in1_beats_m1, 0
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 1
    ldi out_elements_m1, 0xf
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 5
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi 0x0f, 0x1b000007
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 7
    ldi out_beats_m1, 5
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1a00000f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0xf
    ldi in2_beats_m1, 5
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0xf
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 2
    ldi in0_elements_m1, 0x17
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1a00001f
    ldi in1_elements_m1, 0x1f
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 2
    ldi out_elements_m1, 0x17
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 8
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 2
    ldi 0x0f, 0x1b00000f
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 0xf
    ldi out_beats_m1, 8
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1a00001f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0x1f
    ldi in2_beats_m1, 8
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x17
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 4
    ldi in0_elements_m1, 0x27
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1a00002f
    ldi in1_elements_m1, 0x2f
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 4
    ldi out_elements_m1, 0x27
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 0xe
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 2
    ldi 0x0f, 0x1b000017
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 0x17
    ldi out_beats_m1, 0xe
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1a00002f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0x2f
    ldi in2_beats_m1, 0xe
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x27
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
    ldi flags, 0x164
    ldi in0_beats_m1, 6
    ldi in0_elements_m1, 0x37
    ldi in1_beats_m1, 0
    ldi 0x0d, 0x1a00003f
    ldi in1_elements_m1, 0x3f
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 6
    ldi out_elements_m1, 0x37
    ldi fp_op, 0x4002
    ldi start, 1
    wait 0
    ldi flags, 0x1a4
    ldi in0_beats_m1, 0x14
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 2
    ldi 0x0f, 0x1b00001f
    ldi in2_type, 0x3c000000
    ldi in2_elements_m1, 0x1f
    ldi out_beats_m1, 0x14
    ldi fp_op, 0x4010
    ldi start, 1
    wait 0
    ldi flags, 0x1e4
    ldi in1_beats_m1, 2
    ldi 0x0d, 0x1a00003f
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0x3f
    ldi in2_beats_m1, 0x14
    ldi 0x0f, 0
    ldi in2_type, 0x1c000000
    ldi in2_elements_m1, 0x37
    ldi fp_op, 0x4012
    ldi start, 1
    wait 0
.stream teng3.output.0, teng3.output
    ldi line_bytes_m1, 0x1f
    mv base, r0
    ldi address, 0x6f8980
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s15, 1
    ldi address, 0x6f8ac0
    ldi stride0, 0x20
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s15, 2
    ldi address, 0x6f8cc0
    ldi start, 1
    wait 0
    post s15, 3
    ldi line_bytes_m1, 0x3f
    ldi address, 0x6f8e60
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s15, 4
    ldi address, 0x6f9060
    ldi stride0, 0x40
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s15, 5
    ldi address, 0x6f93e0
    ldi start, 1
    wait 0
    post s15, 6
    ldi line_bytes_m1, 0x5f
    ldi address, 0x6f9640
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s15, 7
    ldi address, 0x6f9900
    ldi stride0, 0x60
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s15, 8
    ldi address, 0x6f9e00
    ldi start, 1
    wait 0
    post s15, 9
    ldi line_bytes_m1, 0x9f
    ldi address, 0x6fa180
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s15, 0xa
    ldi address, 0x6fa5c0
    ldi stride0, 0xa0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s15, 0xb
    ldi address, 0x6fadc0
    ldi start, 1
    wait 0
    post s15, 0xc
    ldi line_bytes_m1, 0xdf
    ldi address, 0x6fb2c0
    ldi count0_m1, 0
    ldi start, 1
    wait 0
    post s15, 0xd
    ldi address, 0x6fb880
    ldi stride0, 0xe0
    ldi count0_m1, 2
    ldi start, 1
    wait 0
    post s15, 0xe
    ldi address, 0x6fc380
    ldi start, 1
    wait 0
    post s15, 0xf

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
    waitauth teng0, teng1, teng2, teng3
    mv teng0.ocm_base, r0
    add.setr r15, r0, line(teng0.in0.0)
    mv teng0.fifo0_address, r15
    ldi teng0.fifo0_lines_m1, lines_m1(teng0.in0.0)
    ldi teng0.doorbell, 1
    add.setr r15, r0, line(teng0.in1.0)
    mv teng0.fifo1_address, r15
    ldi teng0.fifo1_lines_m1, lines_m1(teng0.in1.0)
    ldi teng0.doorbell, 2
    add.setr r15, r0, line(teng0.in2.0)
    mv teng0.fifo2_address, r15
    ldi teng0.fifo2_lines_m1, lines_m1(teng0.in2.0)
    ldi teng0.doorbell, 4
    add.setr r15, r0, line(teng0.core.0)
    mv teng0.fifo3_address, r15
    ldi teng0.fifo3_lines_m1, lines_m1(teng0.core.0)
    ldi teng0.doorbell, 8
    add.setr r15, r0, line(teng0.output.0)
    mv teng0.fifo4_address, r15
    ldi teng0.fifo4_lines_m1, lines_m1(teng0.output.0)
    ldi teng0.doorbell, 0x10
    mv teng1.ocm_base, r0
    add.setr r15, r0, line(teng1.in0.0)
    mv teng1.fifo0_address, r15
    ldi teng1.fifo0_lines_m1, lines_m1(teng1.in0.0)
    ldi teng1.doorbell, 1
    add.setr r15, r0, line(teng1.in1.0)
    mv teng1.fifo1_address, r15
    ldi teng1.fifo1_lines_m1, lines_m1(teng1.in1.0)
    ldi teng1.doorbell, 2
    add.setr r15, r0, line(teng1.in2.0)
    mv teng1.fifo2_address, r15
    ldi teng1.fifo2_lines_m1, lines_m1(teng1.in2.0)
    ldi teng1.doorbell, 4
    add.setr r15, r0, line(teng1.core.0)
    mv teng1.fifo3_address, r15
    ldi teng1.fifo3_lines_m1, lines_m1(teng1.core.0)
    ldi teng1.doorbell, 8
    add.setr r15, r0, line(teng1.output.0)
    mv teng1.fifo4_address, r15
    ldi teng1.fifo4_lines_m1, lines_m1(teng1.output.0)
    ldi teng1.doorbell, 0x10
    mv teng2.ocm_base, r0
    add.setr r15, r0, line(teng2.in0.0)
    mv teng2.fifo0_address, r15
    ldi teng2.fifo0_lines_m1, lines_m1(teng2.in0.0)
    ldi teng2.doorbell, 1
    add.setr r15, r0, line(teng2.in1.0)
    mv teng2.fifo1_address, r15
    ldi teng2.fifo1_lines_m1, lines_m1(teng2.in1.0)
    ldi teng2.doorbell, 2
    add.setr r15, r0, line(teng2.in2.0)
    mv teng2.fifo2_address, r15
    ldi teng2.fifo2_lines_m1, lines_m1(teng2.in2.0)
    ldi teng2.doorbell, 4
    add.setr r15, r0, line(teng2.core.0)
    mv teng2.fifo3_address, r15
    ldi teng2.fifo3_lines_m1, lines_m1(teng2.core.0)
    ldi teng2.doorbell, 8
    add.setr r15, r0, line(teng2.output.0)
    mv teng2.fifo4_address, r15
    ldi teng2.fifo4_lines_m1, lines_m1(teng2.output.0)
    ldi teng2.doorbell, 0x10
    mv teng3.ocm_base, r0
    add.setr r15, r0, line(teng3.in0.0)
    mv teng3.fifo0_address, r15
    ldi teng3.fifo0_lines_m1, lines_m1(teng3.in0.0)
    ldi teng3.doorbell, 1
    add.setr r15, r0, line(teng3.in1.0)
    mv teng3.fifo1_address, r15
    ldi teng3.fifo1_lines_m1, lines_m1(teng3.in1.0)
    ldi teng3.doorbell, 2
    add.setr r15, r0, line(teng3.in2.0)
    mv teng3.fifo2_address, r15
    ldi teng3.fifo2_lines_m1, lines_m1(teng3.in2.0)
    ldi teng3.doorbell, 4
    add.setr r15, r0, line(teng3.core.0)
    mv teng3.fifo3_address, r15
    ldi teng3.fifo3_lines_m1, lines_m1(teng3.core.0)
    ldi teng3.doorbell, 8
    add.setr r15, r0, line(teng3.output.0)
    mv teng3.fifo4_address, r15
    ldi teng3.fifo4_lines_m1, lines_m1(teng3.output.0)
    ldi teng3.doorbell, 0x10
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
    ldi dram_bytes, 0x4640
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
