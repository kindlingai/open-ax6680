.axasm 1
.kernel p13_clamped_gate
.ocm 0x65c00, 0x700000
.input a, BF16, 8, 64
.input b, BF16, 8, 64
.input c, BF16, 8, 64
.output y, BF16, 8, 64
.shared shmem, 0x600000, 2
.constants 00 00 20 41 00 00 20 41 00 00 20 41 00 00 20 41 00 00 20 41 00 00 20 41 00 00 20 41 00 00 20 41
.constants 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41 20 41
.constants 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1 20 c1
.constants 00 00 80 3f 00 00 80 3f 00 00 80 3f 00 00 80 3f 00 00 80 3f 00 00 80 3f 00 00 80 3f 00 00 80 3f
.constants 00 00 30 00 17 d9 4f 00 5e ba 5d 00 23 db 67 00 f0 a7 72 00 7b 14 77 00 66 66 7a 00 ba 49 7d 00
.constants 00 00 80 00 52 b8 82 00 a6 9b 85 00 91 ed 88 00 1d 5a 8d 00 e9 26 98 00 ae 47 a2 00 f6 28 b0 00
.constants 39 01 01 00 34 4e 02 00 d9 28 03 00 85 f6 02 00 b8 3b 07 00 7a a3 09 00 91 14 0b 00 a5 cc 0b 00
.constants c3 c3 0b 00 91 14 0b 00 7a a3 09 00 b7 3b 07 00 85 f6 02 00 d9 28 03 00 34 4e 02 00 49 01 01 00
.constants 12 ff 7f f6 fe 7f d6 fe 7f b3 fe 7f 8c fe 7f 60 fe 7f 2f fe 7f f9 fd 7f bc fd 7f 78 fd 7f 2d fd
.constants 7f d9 fc 7f 7b fc 7f 13 fc 7f 9e fb 7f 1d fb 7f 8d fa 7f ed f9 7f 3b f9 7f 75 f8 7f 99 f7 7f a4
.constants f6 7f 95 f5 7f 67 f4 7f 19 f3 7f a6 f1 7f 0b f0 7f 44 ee 7f 4c ec 7f 1d ea 7f b4 e7 7f 0a e5 7f
.constants 18 e2 7f b7 e0 7f 47 df 7f c7 dd 7f 35 dc 7f 93 da 7f de d8 7f 17 d7 7f 3c d5 7f 4c d3 7f 48 d1
.constants 7f 2d cf 7f fc cc 7f b3 ca 7f 52 c8 7f d7 c5 7f 42 c3 7f 92 c0 7f c5 bd 7f db ba 7f d3 b7 7f ac
.constants b4 7f 64 b1 7f fb ad 7f 6f aa 7f bf a6 7f eb a2 7f f1 9e 7f d0 9a 7f 87 96 7f 14 92 7f 77 8d 7f
.constants ae 88 7f 14 85 7f 62 81 7f 97 7d 7f b3 79 7f b5 75 7f 9d 71 7f 6b 6d 7f 1e 69 7f b5 64 7f 32 60
.constants 7f 92 5b 7f d6 56 7f fd 51 7f 07 4d 7f f4 47 7f c4 42 7f 76 3d 7f 0a 38 7f 80 32 7f d8 2c 7f 12
.constants 27 7f 2d 21 7f 2a 1b 7f 09 15 7f ca 0e 7f 6d 08 7f f2 01 7f 5a fb 7e a4 f4 7e d2 ed 7e e4 e6 7e
.constants da df 7e 3b d8 7e 7f d0 7e a6 c8 7e b2 c0 7e a3 b8 7e 7d b0 7e 3f a8 7e ed 9f 7e 88 97 7e 12 8f
.constants 7e 8f 86 7e ff 7d 7e 67 75 7e c9 6c 7e 29 64 7e 8a 5b 7e f1 52 7e 60 4a 7e dd 41 7e 6c 39 7e 12
.constants 31 7e d4 28 7e b9 20 7e c5 18 7e ff 10 7e 6d 09 7e 17 02 7e 03 fb 7d 39 f4 7d c1 ed 7d a2 e7 7d
.constants e7 e1 7d ac df 7d 84 dd 7d 6f db 7d 6e d9 7d 82 d7 7d aa d5 7d e9 d3 7d 3e d2 7d ab d0 7d 2f cf
.constants 7d cd cd 7d 83 cc 7d 54 cb 7d 3f ca 7d 46 c9 7d 69 c8 7d aa c7 7d 08 c7 7d 84 c6 7d 20 c6 7d dc
.constants c5 7d b9 c5 7d b8 c5 7d d9 c5 7d 1d c6 7d 86 c6 7d 13 c7 7d c6 c7 7d a0 c8 7d a1 c9 7d ca ca 7d
.constants 1c cc 7d 35 cd 7d 66 ce 7d af cf 7d 11 d1 7d 8b d2 7d 1f d4 7d cd d5 7d 95 d7 7d 77 d9 7d 73 db
.constants 7d 8b dd 7d be df 7d 0d e2 7d 78 e4 7d 00 e7 7d a4 e9 7d 66 ec 7d 45 ef 7d 42 f2 7d 5d f5 7d 97
.constants f8 7d ef fb 7d 67 ff 7d fe 02 7e b5 06 7e 8d 0a 7e 85 0e 7e 9d 12 7e d8 16 7e 33 1b 7e b1 1f 7e
.constants 50 24 7e 72 28 7e ae 2c 7e 05 31 7e 76 35 7e 02 3a 7e a9 3e 7e 6c 43 7e 4a 48 7e 44 4d 7e 59 52
.constants 7e 8b 57 7e d9 5c 7e 43 62 7e ca 67 7e 6e 6d 7e 2f 73 7e 0d 79 7e 08 7f 7e 21 85 7e 58 8b 7e ac
.constants 91 7e 1e 98 7e af 9e 7e 5d a5 7e 2a ac 7e 16 b3 7e 20 ba 7e 49 c1 7e 92 c8 7e f9 cf 7e 7f d7 7e
.constants 25 df 7e 71 e6 7e d8 ed 7e 5b f5 7e fa fc 7e b6 04 7f 8d 0c 7f 81 14 7f 91 1c 7f be 24 7f 07 2d
.constants 7f 6d 35 7f f0 3d 7f 90 46 7f 4c 4f 7f 25 58 7f 1b 61 7f 2e 6a 7f 5f 73 7f ac 7c 7f 16 86 7f 9e
.constants 8f 7f 43 99 7f 05 a3 7f e4 ac 7f e1 b6 7f fb c0 7f 32 cb 7f 87 d5 7f f9 df 7f 89 ea 7f 36 f5 7f
.constants 00 00 80 f0 0a 80 fe 15 80 29 21 80 72 2c 80 d8 37 80 5c 43 80 fe 4e 80 bd 5a 80 99 66 80 93 72
.constants 80 aa 7e 80 df 8a 80 31 97 80 a1 a3 80 2d b0 80 d7 bc 80 9e c9 80 83 d6 80 84 e3 80 a2 f0 80 dd
.constants fd 80 35 0b 81 aa 18 81 3c 26 81 ea 33 81 b5 41 81 9c 4f 81 a0 5d 81 c0 6b 81 fc 79 81 54 88 81
.constants c9 96 81 40 a6 81 d7 b5 81 8d c5 81 62 d5 81 56 e5 81 69 f5 81 9b 05 82 eb 15 82 5a 26 82 e7 36
.constants 82 92 47 82 5b 58 82 42 69 82 46 7a 82 68 8b 82 a8 9c 82 04 ae 82 7d bf 82 13 d1 82 c6 e2 82 95
.constants f4 82 81 06 83 88 18 83 ab 2a 83 ea 3c 83 45 4f 83 bb 61 83 4b 74 83 f7 86 83 be 99 83 9f ac 83
.constants 9a bf 83 8c d5 83 a1 eb 83 d7 01 84 2f 18 84 a8 2e 84 42 45 84 fc 5b 84 d7 72 84 d1 89 84 eb a0
.constants 84 25 b8 84 7d cf 84 f3 e6 84 88 fe 84 3b 16 85 0b 2e 85 f8 45 85 02 5e 85 28 76 85 6b 8e 85 c9
.constants a6 85 43 bf 85 d7 d7 85 87 f0 85 50 09 86 34 22 86 31 3b 86 48 54 86 77 6d 86 c0 86 86 20 a0 86
.constants 98 b9 86 ad db 86 ea fd 86 50 20 87 dd 42 87 91 65 87 6a 88 87 68 ab 87 8a ce 87 d0 f1 87 37 15
.constants 88 c1 38 88 6b 5c 88 35 80 88 1e a4 88 27 c8 88 4c ec 88 8f 10 89 ee 34 89 69 59 89 fe 7d 89 ad
.constants a2 89 76 c7 89 57 ec 89 51 11 8a 61 36 8a 88 5b 8a c5 80 8a 17 a6 8a 7d cb 8a f8 f0 8a 85 16 8b
.constants 25 3c 8b 4a 98 8b d1 f4 8b b1 51 8c e4 ae 8c 60 0c 8d 1e 6a 8d 17 c8 8d 45 26 8e a0 84 8e 23 e3
.constants 8e c8 41 8f 88 a0 8f 60 ff 8f 4a 5e 90 41 bd 90 42 1c 91 47 7b 91 4d da 91 51 39 92 50 98 92 45
.constants f7 92 2f 56 93 0b b5 93 d6 13 94 8e 72 94 31 d1 94 be 2f 95 32 8e 95 8c ec 95 ca 4a 96 ed a8 96
.constants f1 06 97 00 5f 97 f4 b6 97 cc 0e 98 86 66 98 24 be 98 a4 15 99 07 6d 99 4c c4 99 72 1b 9a 7a 72
.constants 9a 64 c9 9a 30 20 9b dd 76 9b 6d cd 9b de 23 9c 31 7a 9c 67 d0 9c 7f 26 9d 7b 7c 9d 59 d2 9d 1a
.constants 28 9e c0 7d 9e 49 d3 9e b7 28 9f 09 7e 9f 41 d3 9f 5e 28 a0 61 7d a0 4b d2 a0 1c 27 a1 d3 7b a1
.constants 73 d0 a1 45 44 a2 ec b7 a2 68 2b a3 bb 9e a3 e5 11 a4 e9 84 a4 c7 f7 a4 80 6a a5 15 dd a5 88 4f
.constants a6 da c1 a6 0b 34 a7 1c a6 a7 10 18 a8 e6 89 a8 a1 fb a8 3f 6d a9 c4 de a9 2f 50 aa 82 c1 aa bd
.constants 32 ab e1 a3 ab ef 14 ac e9 85 ac ce f6 ac 9f 67 ad 5e d8 ad 0a 49 ae a5 b9 ae 2f 2a af a9 9a af
.constants 14 0b b0 bd 0c b1 20 0e b2 41 0f b3 26 10 b4 d7 10 b5 56 11 b6 a9 11 b7 d4 11 b8 da 11 b9 bf 11
.constants ba 87 11 bb 34 11 bc c8 10 bd 46 10 be b0 0f bf 09 0f c0 51 0e c1 8b 0d c2 b7 0c c3 d8 0b c4 ee
.constants 0a c5 fa 09 c6 fe 08 c7 fa 07 c8 ef 06 c9 de 05 ca c7 04 cb ab 03 cc 8a 02 cd 66 01 ce 3e 00 cf
.constants 18 e2 7f ae 88 7f da df 7e e7 e1 7d 1c cc 7d 50 24 7e 25 df 7e 00 00 80 c9 96 81 9a bf 83 98 b9
.constants 86 25 3c 8b f1 06 97 73 d0 a1 14 0b b0 12 ff cf 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00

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
    ldm r6, [r0 + 0x6f8420]
    add.setr r7, r6, 0
    mv address, r7
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x1f
    ldm r8..r9, [r0 + 0x48]
    mv base_lo, r8..r9
    ldi address, 0
    ldi crc, 0xd25f4dd6
    ldi start, 1
    wait 0
    mv base_lo, r8..r9
    ldi address, 0x20
    ldi crc, 0x7f19bd9
    ldi start, 1
    wait 0
    mv base_lo, r8..r9
    ldi address, 0x40
    ldi crc, 0x265996c
    ldi start, 1
    wait 0
    ldi line_bytes_m1, 0x6bf
    mv base_lo, r8..r9
    ldi address, 0x80
    ldi crc, 0xf570466d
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
    ldi start, 1
    wait 0
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0x35
    ldi out_beats_m1, 0x35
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
    ldi line_bytes_m1, 0x3ff
    ldi address, 0x6f8440
    ldi start, 1
    wait 0
    post s7, 2
    ldi line_bytes_m1, 0x1f
    ldi address, 0x6f8c60
    ldi start, 1
    wait 0
    post s7, 3
    ldi address, 0x6f8c80
    ldi start, 1
    wait 0
    post s7, 4
    ldi address, 0x6f8ca0
    ldi start, 1
    wait 0
    post s7, 5
    ldi line_bytes_m1, 0x6bf
    ldi address, 0x6f8cc0
    ldi start, 1
    wait 0
    post s7, 6
.stream sdma1.source.0, sdma1.source
    await s7, 1
    ldi line_bytes_m1, 0x3ff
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
    ldi line_bytes_m1, 0x3ff
    ldm r10..r11, [r0 + 0x28]
    mv base_lo, r10..r11
    ldm r12, [r0 + 0x6f8840]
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
    await s15, 1
    ldi line_bytes_m1, 0x3ff
    mv base, r0
    ldi address, 0x6f9f80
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
    ldi dram_beats_m1, 0x1f
    ldi out_beats_m1, 0x1f
    ldi start, 1
    wait 0
    ldi dram_beats_m1, 0
    ldi out_beats_m1, 0
    ldi start, 1
    wait 0
    ldi flags, 1
    ldi ocm_beats_m1, 0x1f
    ldi out_beats_m1, 0x1f
    ldi start, 1
    wait 0
.stream sdma1.target.0, sdma1.target
    ldi line_bytes_m1, 0x3ff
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
    post s8, 1
    ldi line_bytes_m1, 3
    ldi address, 0x6f8420
    ldi start, 1
    wait 0
    post s8, 2
    ldi address, 0x6f8840
    ldi start, 1
    wait 0
    post s8, 3
    ldi line_bytes_m1, 0x3ff
    ldi address, 0x6f8860
    ldi start, 1
    wait 0
    post s8, 4
    ldi line_bytes_m1, 3
    ldi address, 0x6fa380
    ldi start, 1
    wait 0
    post s8, 5
    await s8, 5
    ldi line_bytes_m1, 0x3ff
    ldm r38..r39, [r0 + 0x38]
    mv base_lo, r38..r39
    ldm r40, [r0 + 0x6fa380]
    add.setr r41, r40, 0
    mv address, r41
    ldi target, 0x40
    ldi start, 1
    wait 0

.code compute0.0, 0xbc00
.stream teng0.in0.0, teng0.in0
    await s7, 6
    ldi line_bytes_m1, 0x6af
    mv base, r0
    ldi address, 0x6f8cc0
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    await s8, 1
    ldi line_bytes_m1, 0x7f
    ldi address, 0x6f8020
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi start, 1
    wait 0
.stream teng0.in2.0, teng0.in2
    await s7, 4
    ldi line_bytes_m1, 1
    mv base, r0
    ldi address, 0x6f8c80
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng0.core.0, teng0.core
    ldi flags, 0x24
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
    ldi in0_beats_m1, 0x35
    ldi 0x08, 0
    ldi 0x0b, 0
    ldi in0_type, 0x8000000
    ldi in0_elements_m1, 0x6af
    ldi 0x09, 0
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi 0x0a, 0
    ldi 0x0f, 0
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_type, 0
    ldi out_elements_m1, 0
    ldi fp_op, 0x4400
    ldi crc, 0
    ldi start, 1
    wait 0
    ldi table_mode, 0x3b00
    ldi table_fraction_bits, 0xed13
    ldi table_low_slope, 0
    ldi table_high_slope, 0x3f800000
    ldi table_low, 0xc1200000
    ldi table_low_value, 0xb9ee0000
    ldi table_high, 0x411ffff0
    ldi table_high_value, 0x411ffe14
    ldi 0x2a, 0x2000000
    ldi flags, 0x1a4
    ldi in0_beats_m1, 0x1f
    ldi in0_type, 0x14000000
    ldi in0_elements_m1, 0x3f
    ldi in2_beats_m1, 0
    ldi 0x0a, 0x80000007
    ldi 0x0f, 0x1a00003f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x3f
    ldi out_beats_m1, 0x1f
    ldi out_type, 0x14000000
    ldi out_elements_m1, 0x3f
    ldi fp_op, 0x6050
    ldi start, 1
    wait 0
.stream teng0.output.0, teng0.output
    ldi line_bytes_m1, 0x7f
    mv base, r0
    ldi address, 0x6f9380
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s9, 1
.stream teng1.in0.0, teng1.in0
    await s8, 4
    ldi line_bytes_m1, 0x7f
    mv base, r0
    ldi address, 0x6f8860
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng1.in2.0, teng1.in2
    await s7, 5
    ldi line_bytes_m1, 1
    mv base, r0
    ldi address, 0x6f8ca0
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng1.core.0, teng1.core
    ldi 0x2a, 0x3000000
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
    ldi in0_beats_m1, 0x1f
    ldi 0x08, 0
    ldi 0x0b, 0
    ldi in0_type, 0x14000000
    ldi in0_elements_m1, 0x3f
    ldi 0x09, 0
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0a, 0x80000007
    ldi 0x0f, 0x1a00003f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x3f
    ldi out_beats_m1, 0x1f
    ldi out_type, 0x14000000
    ldi out_elements_m1, 0x3f
    ldi fp_op, 0x4010
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng1.output.0, teng1.output
    ldi line_bytes_m1, 0x7f
    mv base, r0
    ldi address, 0x6f9780
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s11, 1
.stream teng2.in0.0, teng2.in0
    await s11, 1
    ldi line_bytes_m1, 0x7f
    mv base, r0
    ldi address, 0x6f9780
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng2.in2.0, teng2.in2
    await s7, 4
    ldi line_bytes_m1, 1
    mv base, r0
    ldi address, 0x6f8c80
    ldi count0_m1, 0
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng2.core.0, teng2.core
    ldi 0x2a, 0x2000000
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
    ldi in0_beats_m1, 0x1f
    ldi 0x08, 0
    ldi 0x0b, 0
    ldi in0_type, 0x14000000
    ldi in0_elements_m1, 0x3f
    ldi 0x09, 0
    ldi 0x0d, 0
    ldi in1_type, 0
    ldi in1_elements_m1, 0
    ldi in2_beats_m1, 0
    ldi 0x0a, 0x80000007
    ldi 0x0f, 0x1a00003f
    ldi in2_type, 0x14000000
    ldi in2_elements_m1, 0x3f
    ldi out_beats_m1, 0x1f
    ldi out_type, 0x14000000
    ldi out_elements_m1, 0x3f
    ldi fp_op, 0x4010
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng2.output.0, teng2.output
    ldi line_bytes_m1, 0x7f
    mv base, r0
    ldi address, 0x6f9b80
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s13, 1
.stream teng3.in0.0, teng3.in0
    await s9, 1
    ldi line_bytes_m1, 0x7f
    mv base, r0
    ldi address, 0x6f9380
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng3.in1.0, teng3.in1
    await s13, 1
    ldi line_bytes_m1, 0x7f
    mv base, r0
    ldi address, 0x6f9b80
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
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
    ldi in0_beats_m1, 0x1f
    ldi 0x08, 0
    ldi 0x0b, 0
    ldi in0_type, 0x14000000
    ldi in0_elements_m1, 0x3f
    ldi in1_beats_m1, 0x1f
    ldi 0x09, 0
    ldi 0x0d, 0
    ldi in1_type, 0x14000000
    ldi in1_elements_m1, 0x3f
    ldi 0x0a, 0
    ldi 0x0f, 0
    ldi in2_type, 0
    ldi in2_elements_m1, 0
    ldi out_beats_m1, 0x1f
    ldi out_type, 0x14000000
    ldi out_elements_m1, 0x3f
    ldi fp_op, 0x4002
    ldi crc, 0
    ldi start, 1
    wait 0
.stream teng3.output.0, teng3.output
    ldi line_bytes_m1, 0x7f
    mv base, r0
    ldi address, 0x6f9f80
    ldi stride0, 0x80
    ldi count0_m1, 7
    ldi count1_m1, 0
    ldi count2_m1, 0
    ldi count3_m1, 0
    ldi write_mode, 0
    ldi crc, 0
    ldi start, 1
    wait 0
    post s15, 1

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
    ldi dram_bytes, 0x17a0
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
