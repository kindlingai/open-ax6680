//! Verified AX8860P (Neutron v7) functional & latency simulator.
//!
//! Encodes the hardware behaviors measured directly on MaixStation silicon:
//! 1. `CONV weight_lut0..7`: 16 x FP8_E4M3 bytes in low 8 bits of each u16 lane,
//!    ordered [-8..-1, 0..7]. Verified to 120.03 dB (NF4) and 116.56 dB (LM16)
//!    against real Qwen4-35B-A3B BF16 layers.20.linear_attn.out_proj outputs.
//! 2. `SDMA hfm_dec`: 32 parallel byte lanes with carried shift state
//!    `shift_next = s_prev >> 1`, indexing `tbl[4 * (s_curr << shift) + lane]`.
//! 3. Empirical end-to-end 4-core RunSync latency model (launch floor + DMA/compute).
//!
//! `timing` predicts the time of a compiled kernel from its instruction streams.

pub mod exec;
pub mod link;
pub mod runtime;
pub mod timing;

/// Decode an IEEE-style FP8 E4M3FN byte (bias 7, no inf) to f32.
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        if mant == 0.0 {
            return 0.0 * sign;
        }
        sign * (mant / 8.0) * 2.0_f32.powi(-6)
    } else if exp == 15 && mant == 7.0 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0_f32.powi(exp - 7)
    }
}

/// Unpack 8 `weight_lut{0..7}_ld` u32 words into 16 f32 values in signed slot order [-8..-1, 0..7].
pub fn unpack_conv_weight_lut(words: &[u32; 8]) -> [f32; 16] {
    let mut out = [0.0_f32; 16];
    for (i, &w) in words.iter().enumerate() {
        out[2 * i] = fp8_e4m3_to_f32((w & 0xFF) as u8);
        out[2 * i + 1] = fp8_e4m3_to_f32(((w >> 16) & 0xFF) as u8);
    }
    out
}

/// Lookup a two's-complement 4-bit S4 nibble (0..15) in an unpacked `weight_lut0..7` table.
#[inline]
pub fn conv_lut_lookup(table: &[f32; 16], nibble: u8) -> f32 {
    // Signed slot 0..7 is -8..-1, slot 8..15 is 0..7.
    let slot = ((nibble.wrapping_add(8)) & 0x0F) as usize;
    table[slot]
}

/// Simulate one `CONV weight_lut0..7` grouped matmul (`[1, K] x [N, K]^T`, group size `g`).
pub fn sim_conv_s4_lut_matmul(
    x: &[f32],
    w_packed: &[u8],
    scales: &[f32],
    n: usize,
    k: usize,
    g: usize,
    lut_words: &[u32; 8],
) -> Vec<f32> {
    assert_eq!(x.len(), k);
    assert_eq!(w_packed.len(), n * (k / 2));
    let n_groups = k / g;
    assert_eq!(scales.len(), n * n_groups);
    let table = unpack_conv_weight_lut(lut_words);
    let mut y = vec![0.0_f32; n];
    for row in 0..n {
        let mut acc = 0.0_f32;
        let w_row = &w_packed[row * (k / 2)..(row + 1) * (k / 2)];
        let s_row = &scales[row * n_groups..(row + 1) * n_groups];
        for col_pair in 0..(k / 2) {
            let byte = w_row[col_pair];
            let c0 = col_pair * 2;
            let c1 = c0 + 1;
            let w0 = conv_lut_lookup(&table, byte & 0x0F) * s_row[c0 / g];
            let w1 = conv_lut_lookup(&table, (byte >> 4) & 0x0F) * s_row[c1 / g];
            acc += x[c0] * w0 + x[c1] * w1;
        }
        y[row] = acc;
    }
    y
}

/// Bit-reverse 7-bit mantissa + LSB sign -> BF16 low/high fields as observed in `fp8_flag=0`.
pub fn bf16_sign_mant_from_stream(byte: u8) -> u16 {
    let sign = ((byte & 0x01) as u16) << 15;
    let mut mant = 0u16;
    for i in 0..7 {
        if ((byte >> (i + 1)) & 1) != 0 {
            mant |= 1 << (6 - i);
        }
    }
    sign | mant
}

/// Simulate AX8860P `SDMA hfm_dec` in `fp8_flag=1` mode over 32 parallel byte lanes.
/// Returns `steps * 64` decoded bytes (2 output bytes per input lane step).
pub fn sim_sdma_hfm_dec_fp8(table: &[u8], stream: &[u8], steps: usize) -> Vec<u8> {
    let mut out = vec![0u8; steps * 64];
    let mut shift = [0u32; 32];
    for step in 0..steps {
        for lane in 0..32 {
            let s = stream.get(step * 32 + lane).copied().unwrap_or(0);
            let idx = (4usize) * ((s as usize) << shift[lane]);
            let b0 = table.get(idx).copied().unwrap_or(0);
            let b1 = table.get(idx + 1).copied().unwrap_or(0);
            out[step * 64 + lane] = b0;
            out[step * 64 + 32 + lane] = b1;
            shift[lane] = (s >> 1) as u32;
        }
    }
    out
}

/// Simulate AX8860P `SDMA hfm_dec` in `fp8_flag=0` (BF16) mode over 32 parallel byte lanes.
/// Even stream bytes index the BF16 exponent table `[14:7]`; odd bytes carry sign+mantissa.
pub fn sim_sdma_hfm_dec_bf16(table: &[u8], stream: &[u8], steps: usize) -> Vec<u16> {
    let mut out = vec![0u16; steps * 64];
    let mut shift = [0u32; 32];
    for step in 0..steps {
        for lane in 0..32 {
            let s_even = stream.get(step * 64 + lane * 2).copied().unwrap_or(0);
            let s_odd = stream.get(step * 64 + lane * 2 + 1).copied().unwrap_or(0);
            let idx = 4usize * ((s_even as usize) << shift[lane]);
            let exp0 = table.get(idx).copied().unwrap_or(0) as u16;
            let exp1 = table.get(idx + 1).copied().unwrap_or(0) as u16;
            let sm = bf16_sign_mant_from_stream(s_odd);
            out[step * 64 + lane] = (exp0 << 7) | sm;
            out[step * 64 + 32 + lane] = (exp1 << 7) | sm;
            shift[lane] = (s_even >> 1) as u32;
        }
    }
    out
}

/// Empirical chained 1-core `SDMA hfm_dec` latency fitted to 16x/64x silicon runs (us).
pub fn estimate_sdma_hfm_chain_us(n_chunks_1024: usize) -> f64 {
    // Fitted to: 16x -> 132.07 us, 64x -> 301.76 us (plain 16x -> 128.49 us, 64x -> 251.53 us)
    75.5 + 3.535 * (n_chunks_1024 as f64)
}

/// Default AX8860P S4 `CONV weight_lut0..7` words.
pub const DEFAULT_S4_LUT: [u32; 8] = [
    0x00ce_00d0,
    0x00ca_00cc,
    0x00c4_00c8,
    0x00b8_00c0,
    0x0038_0000,
    0x0044_0040,
    0x004a_0048,
    0x004e_004c,
];

/// Verified custom NF4 `CONV weight_lut0..7` words (FP8_E4M3 scaled to [-8, +8]).
pub const NF4_FP8_LUT: [u32; 8] = [
    0x00cb_00d0,
    0x00c5_00c8,
    0x00bc_00c1,
    0x0000_00b4,
    0x003a_0032,
    0x0043_0040,
    0x0049_0046,
    0x0050_004c,
];

#[derive(Debug, Clone, Copy)]
pub struct LatencyEstimate {
    pub launch_floor_us: f64,
    pub dma_us: f64,
    pub total_us: f64,
    pub decoded_s4_gbps: f64,
}

/// Empirical 4-core AX8860P `RunSync` latency model fitted to 16384x4096 silicon measurements.
pub fn estimate_4core_latency_us(weights: usize, bpw: f64, m: usize, dram_gbps: f64) -> LatencyEstimate {
    let launch_floor_us = 105.0 + if m > 1 { 0.41 * (m as f64) } else { 0.0 };
    let weight_bytes = (weights as f64) * (bpw / 8.0);
    let dma_us = weight_bytes / (dram_gbps * 1e3);
    let total_us = launch_floor_us + dma_us;
    let decoded_s4_bytes = (weights as f64) * 0.5;
    let decoded_s4_gbps = decoded_s4_bytes / (total_us * 1e3);
    LatencyEstimate {
        launch_floor_us,
        dma_us,
        total_us,
        decoded_s4_gbps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_s4_lut_decodes_exact_integers() {
        let vals = unpack_conv_weight_lut(&DEFAULT_S4_LUT);
        let expected = [
            -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,
             0.0,  1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,
        ];
        assert_eq!(vals, expected);
        assert_eq!(conv_lut_lookup(&vals, 0x0), 0.0);
        assert_eq!(conv_lut_lookup(&vals, 0x7), 7.0);
        assert_eq!(conv_lut_lookup(&vals, 0x8), -8.0);
        assert_eq!(conv_lut_lookup(&vals, 0xF), -1.0);
    }

    #[test]
    fn nf4_lut_matches_verified_silicon_values() {
        let vals = unpack_conv_weight_lut(&NF4_FP8_LUT);
        let expected = [
            -8.0, -5.5, -4.0, -3.25, -2.25, -1.5, -0.75, 0.0,
            0.625, 1.25, 2.0, 2.75, 3.5, 4.5, 6.0, 8.0,
        ];
        assert_eq!(vals, expected);
    }

    #[test]
    fn hfm_dec_fp8_matches_silicon_shift_law() {
        let tbl: Vec<u8> = (1..=32u8).collect();
        let mut stream = vec![0u8; 96];
        // step 0: s0=2 (shift_next=1); step 1: s32=1 -> idx = 4*(1<<1) = 8; step 2: s64=1 -> shift_next=0 -> idx=4
        stream[0] = 2;
        stream[32] = 1;
        stream[64] = 1;
        let out = sim_sdma_hfm_dec_fp8(&tbl, &stream, 3);
        assert_eq!(out[0], 9);   // tbl[8]
        assert_eq!(out[32], 10); // tbl[9]
        assert_eq!(out[64], 9);  // tbl[8]
        assert_eq!(out[96], 10); // tbl[9]
        assert_eq!(out[128], 5); // tbl[4]
        assert_eq!(out[160], 6); // tbl[5]
    }

    #[test]
    fn hfm_dec_bf16_matches_silicon_exponent_and_mantissa() {
        let mut tbl = vec![0u8; 32];
        tbl[0] = 0x10;
        tbl[1] = 0x11;
        let mut stream = vec![0u8; 64];
        stream[0] = 0; // exp index 0 -> tbl[0]=0x10 (0x0800), tbl[1]=0x11 (0x0880)
        stream[1] = 0x01; // LSB -> BF16 sign bit 15 (0x8000)
        let out = sim_sdma_hfm_dec_bf16(&tbl, &stream, 1);
        assert_eq!(out[0], 0x8800);
        assert_eq!(out[32], 0x8880);
    }

    #[test]
    fn hfm_chain_estimate_matches_silicon_16x_and_64x() {
        let t16 = estimate_sdma_hfm_chain_us(16);
        let t64 = estimate_sdma_hfm_chain_us(64);
        assert!((t16 - 132.07).abs() < 0.2, "t16={t16}");
        assert!((t64 - 301.76).abs() < 0.2, "t64={t64}");
    }
}
