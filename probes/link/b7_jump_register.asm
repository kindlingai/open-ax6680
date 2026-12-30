.axasm 1
.kernel link_probe
.ocm 0x65c00, 0x700000
.input table, BF16, 64, 32
.input flag, S32, 16
.output out, BF16, 64, 32
.shared shmem, 0x600000, 2
.shared _sys_global_sm_base, 0x20, 3

.core

.program 1
    wait 1
    ldm r7, [r0 + 0x38]
    barrier
    post g1.s0+r7, 1
    await g1.s1+r7, 1
    post g1.s1+r7, 0
    barrier
    barrier
    exit

.program 0
    wait 1
    barrier
    barrier
    barrier
    irq
    exit

.link r72

.channel 0
    add.set r0, lo(out@0)
    add.set r1, hi(out@0)
    add.set r2, lo(table@0)
    add.set r3, hi(table@0)
    add.set r4, lo(flag@0)
    add.set r5, hi(flag@0)
    add.set r71, 0
    add.set r70, 64
    add.set r8, 0
    add.set r9, 0
    add.set r10, 0
    add.set r11, 0
    add.set r12, 0
    add.set r13, 0
    add.set r14, 0
    add.set r15, 0
    add.set r16, 0
    add.set r17, 0
    add.set r18, 0
    add.set r19, 0
    add.set r20, 0
    add.set r21, 0
    add.set r22, 0
    add.set r23, 0
    await s0+r72, 1
    post s0+r72, 0
    add.set r8, 2
    word 0x00000002000401a5
    add.set r9, 64
    add.set r10, 64
    add.set r11, 64
    add.set r12, 64
    add.set r13, 64
    add.set r14, 64
    add.set r15, 64
    add.set r8, 0
    ldi source_line_bytes_m1, 63
    mv source_base_lo, r2..r3
    mv source_address, r8
    ldi source_stride0, 0
    ldi source_stride1, 0
    ldi source_stride2, 0
    ldi source_stride3, 0
    ldi source_count0_m1, 0
    ldi source_count1_m1, 0
    ldi source_count2_m1, 0
    ldi source_count3_m1, 0
    ldi 0x0f, 0
    ldi target_line_bytes_m1, 63
    mv target_base_lo, r0..r1
    ldi target_address, 0
    ldi target_stride0, 0
    ldi target_stride1, 0
    ldi target_stride2, 0
    ldi target_stride3, 0
    ldi target_count0_m1, 0
    ldi target_count1_m1, 0
    ldi target_count2_m1, 0
    ldi target_count3_m1, 0
    ldi 0x2b, 0
    ldi op, 0
    ldi 0x02, 0
    ldi 0x1e, 0
    ldi start, 5
    wait 5
    ldm r74, [r0]
    ldi source_line_bytes_m1, 63
    mv source_base_lo, r2..r3
    mv source_address, r9
    ldi source_stride0, 0
    ldi source_stride1, 0
    ldi source_stride2, 0
    ldi source_stride3, 0
    ldi source_count0_m1, 0
    ldi source_count1_m1, 0
    ldi source_count2_m1, 0
    ldi source_count3_m1, 0
    ldi 0x0f, 0
    ldi target_line_bytes_m1, 63
    mv target_base_lo, r0..r1
    ldi target_address, 64
    ldi target_stride0, 0
    ldi target_stride1, 0
    ldi target_stride2, 0
    ldi target_stride3, 0
    ldi target_count0_m1, 0
    ldi target_count1_m1, 0
    ldi target_count2_m1, 0
    ldi target_count3_m1, 0
    ldi 0x2b, 0
    ldi op, 0
    ldi 0x02, 0
    ldi 0x1e, 0
    ldi start, 5
    wait 5
    ldm r74, [r0]
    ldi source_line_bytes_m1, 63
    mv source_base_lo, r2..r3
    mv source_address, r10
    ldi source_stride0, 0
    ldi source_stride1, 0
    ldi source_stride2, 0
    ldi source_stride3, 0
    ldi source_count0_m1, 0
    ldi source_count1_m1, 0
    ldi source_count2_m1, 0
    ldi source_count3_m1, 0
    ldi 0x0f, 0
    ldi target_line_bytes_m1, 63
    mv target_base_lo, r0..r1
    ldi target_address, 128
    ldi target_stride0, 0
    ldi target_stride1, 0
    ldi target_stride2, 0
    ldi target_stride3, 0
    ldi target_count0_m1, 0
    ldi target_count1_m1, 0
    ldi target_count2_m1, 0
    ldi target_count3_m1, 0
    ldi 0x2b, 0
    ldi op, 0
    ldi 0x02, 0
    ldi 0x1e, 0
    ldi start, 5
    wait 5
    ldm r74, [r0]
    ldi source_line_bytes_m1, 63
    mv source_base_lo, r2..r3
    mv source_address, r11
    ldi source_stride0, 0
    ldi source_stride1, 0
    ldi source_stride2, 0
    ldi source_stride3, 0
    ldi source_count0_m1, 0
    ldi source_count1_m1, 0
    ldi source_count2_m1, 0
    ldi source_count3_m1, 0
    ldi 0x0f, 0
    ldi target_line_bytes_m1, 63
    mv target_base_lo, r0..r1
    ldi target_address, 192
    ldi target_stride0, 0
    ldi target_stride1, 0
    ldi target_stride2, 0
    ldi target_stride3, 0
    ldi target_count0_m1, 0
    ldi target_count1_m1, 0
    ldi target_count2_m1, 0
    ldi target_count3_m1, 0
    ldi 0x2b, 0
    ldi op, 0
    ldi 0x02, 0
    ldi 0x1e, 0
    ldi start, 5
    wait 5
    ldm r74, [r0]
    ldi source_line_bytes_m1, 63
    mv source_base_lo, r2..r3
    mv source_address, r12
    ldi source_stride0, 0
    ldi source_stride1, 0
    ldi source_stride2, 0
    ldi source_stride3, 0
    ldi source_count0_m1, 0
    ldi source_count1_m1, 0
    ldi source_count2_m1, 0
    ldi source_count3_m1, 0
    ldi 0x0f, 0
    ldi target_line_bytes_m1, 63
    mv target_base_lo, r0..r1
    ldi target_address, 256
    ldi target_stride0, 0
    ldi target_stride1, 0
    ldi target_stride2, 0
    ldi target_stride3, 0
    ldi target_count0_m1, 0
    ldi target_count1_m1, 0
    ldi target_count2_m1, 0
    ldi target_count3_m1, 0
    ldi 0x2b, 0
    ldi op, 0
    ldi 0x02, 0
    ldi 0x1e, 0
    ldi start, 5
    wait 5
    ldm r74, [r0]
    ldi source_line_bytes_m1, 63
    mv source_base_lo, r2..r3
    mv source_address, r13
    ldi source_stride0, 0
    ldi source_stride1, 0
    ldi source_stride2, 0
    ldi source_stride3, 0
    ldi source_count0_m1, 0
    ldi source_count1_m1, 0
    ldi source_count2_m1, 0
    ldi source_count3_m1, 0
    ldi 0x0f, 0
    ldi target_line_bytes_m1, 63
    mv target_base_lo, r0..r1
    ldi target_address, 320
    ldi target_stride0, 0
    ldi target_stride1, 0
    ldi target_stride2, 0
    ldi target_stride3, 0
    ldi target_count0_m1, 0
    ldi target_count1_m1, 0
    ldi target_count2_m1, 0
    ldi target_count3_m1, 0
    ldi 0x2b, 0
    ldi op, 0
    ldi 0x02, 0
    ldi 0x1e, 0
    ldi start, 5
    wait 5
    ldm r74, [r0]
    ldi source_line_bytes_m1, 63
    mv source_base_lo, r2..r3
    mv source_address, r14
    ldi source_stride0, 0
    ldi source_stride1, 0
    ldi source_stride2, 0
    ldi source_stride3, 0
    ldi source_count0_m1, 0
    ldi source_count1_m1, 0
    ldi source_count2_m1, 0
    ldi source_count3_m1, 0
    ldi 0x0f, 0
    ldi target_line_bytes_m1, 63
    mv target_base_lo, r0..r1
    ldi target_address, 384
    ldi target_stride0, 0
    ldi target_stride1, 0
    ldi target_stride2, 0
    ldi target_stride3, 0
    ldi target_count0_m1, 0
    ldi target_count1_m1, 0
    ldi target_count2_m1, 0
    ldi target_count3_m1, 0
    ldi 0x2b, 0
    ldi op, 0
    ldi 0x02, 0
    ldi 0x1e, 0
    ldi start, 5
    wait 5
    ldm r74, [r0]
    ldi source_line_bytes_m1, 63
    mv source_base_lo, r2..r3
    mv source_address, r15
    ldi source_stride0, 0
    ldi source_stride1, 0
    ldi source_stride2, 0
    ldi source_stride3, 0
    ldi source_count0_m1, 0
    ldi source_count1_m1, 0
    ldi source_count2_m1, 0
    ldi source_count3_m1, 0
    ldi 0x0f, 0
    ldi target_line_bytes_m1, 63
    mv target_base_lo, r0..r1
    ldi target_address, 448
    ldi target_stride0, 0
    ldi target_stride1, 0
    ldi target_stride2, 0
    ldi target_stride3, 0
    ldi target_count0_m1, 0
    ldi target_count1_m1, 0
    ldi target_count2_m1, 0
    ldi target_count3_m1, 0
    ldi 0x2b, 0
    ldi op, 0
    ldi 0x02, 0
    ldi 0x1e, 0
    ldi start, 5
    wait 5
    ldm r74, [r0]
    ldm r74, [r0]
    post s1+r72, 1
    irq
    exit
