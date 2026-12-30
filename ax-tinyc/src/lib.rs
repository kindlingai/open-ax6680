//! Tiny direct AX8860P (Neutron v7) EU descriptor encoder and binary patcher.
//! Offsets verified directly against axnn-9.0 __cfg_t on aarch64.

pub mod asm;
pub mod axmodel;
pub mod compile;
pub mod isa;
pub mod kernels;
pub mod link;
pub mod lz;
pub mod regs;
pub mod unit;

pub const CONV_CFG_SIZE: usize = 460;
pub const CONV_LOAD_WEIGHT_EN_OFF: usize = 0x148;
pub const CONV_WEIGHT_LUT0_OFF: usize = 0x154; // 8x u32 LE through 0x173

pub const SDMA_CFG_SIZE: usize = 376;
pub const SDMA_DF_DEC_EN_OFF: usize = 0x0bc;
pub const SDMA_HFM_DEC_EN_OFF: usize = 0x0bf;
pub const SDMA_HFM_FETCH_EN_OFF: usize = 0x0c0;
pub const SDMA_HFM_FP8_FLAG_OFF: usize = 0x0d8;
pub const SDMA_HFM_NUM_TOTAL_OFF: usize = 0x0dc; // u32 LE

pub const TENG_CFG_SIZE: usize = 828;
pub const TENG_LUT_FETCH_EN_OFF: usize = 0x1f0;
pub const TENG_LUT_CALC_EN_OFF: usize = 0x1f1;

/// Default S4 [-8..+7] CONV weight LUT words emitted by conv_common.gen_lut_table.
pub const DEFAULT_S4_LUT_BF16: [u32; 8] = [
    0xc0e0_c100,
    0xc0a0_c0c0,
    0xc040_c080,
    0xbf80_c000,
    0x3f80_0000,
    0x4040_4000,
    0x40a0_4080,
    0x40e0_40c0,
];

pub const DEFAULT_S4_LUT_FP8_E4M3: [u32; 8] = [
    0x00ce_00d0,
    0x00ca_00cc,
    0x00c4_00c8,
    0x00b8_00c0,
    0x0038_0000,
    0x0044_0040,
    0x004a_0048,
    0x004e_004c,
];

/// NF4 16-level codebook packed as BF16 and FP8_E4M3 for CONV weight_lut0..7.
pub const NF4_LUT_BF16: [u32; 8] = [
    0xbf32_bf80,
    0xbeca_bf06,
    0xbe3d_be92,
    0x0000_bdba,
    0x3e25_3da3,
    0x3ead_3e7c,
    0x3f10_3ee2,
    0x3f80_3f39,
];

/// NF4 * 8.0 16-level codebook packed as FP8_E4M3 (silicon-verified 20.41 dB / 120.03 dB vs sim).
pub const NF4_LUT_FP8_E4M3: [u32; 8] = [
    0x00cb_00d0,
    0x00c5_00c8,
    0x00bc_00c1,
    0x0000_00b4,
    0x003a_0032,
    0x0043_0040,
    0x0049_0046,
    0x0050_004c,
];

/// Per-layer Lloyd-Max 16-level codebook packed as FP8_E4M3
/// (silicon-verified 20.14 dB vs BF16 / 116.56 dB vs sim).
pub const LM16_LUT_FP8_E4M3: [u32; 8] = [
    0x00cc_00d0,
    0x00c5_00c9,
    0x00bd_00c2,
    0x00ab_00b8,
    0x0037_0029,
    0x0042_003d,
    0x0049_0045,
    0x0050_004c,
];

/// Convert f32 to BF16 (round-to-nearest-even).
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Pack 16 f32 weights into 8 little-endian u32 BF16 CONV weight_lut words.
pub fn pack_lut_bf16(vals: &[f32; 16]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for i in 0..8 {
        let lo = f32_to_bf16(vals[2 * i]) as u32;
        let hi = f32_to_bf16(vals[2 * i + 1]) as u32;
        out[i] = lo | (hi << 16);
    }
    out
}

/// The FP8_E4M3 bits of a value, if FP8_E4M3 can hold it.
pub fn f32_to_fp8_e4m3(x: f32) -> Option<u8> {
    let sign = u8::from(x.is_sign_negative()) << 7;
    // The bits 0x7f are NaN. Smaller bits are in the order of their values.
    let value = |bits: u8| match (bits >> 3, bits & 7) {
        (0, mantissa) => f32::from(mantissa) / 512.0,
        (exponent, mantissa) => f32::from(8 + mantissa) * 2f32.powi(i32::from(exponent) - 10),
    };
    (0..0x7f).find(|&b| value(b) == x.abs()).map(|b| b | sign)
}

/// Pack 16 weight values, from the code -8 to the code 7, into FP8_E4M3 CONV weight_lut words.
pub fn pack_lut_fp8_e4m3(values: &[f32]) -> Result<[u32; 8], String> {
    if values.len() != 16 {
        return Err(format!("a table has 16 values, not {}", values.len()));
    }
    let mut out = [0; 8];
    for (index, &value) in values.iter().enumerate() {
        let bits = f32_to_fp8_e4m3(value).ok_or_else(|| format!("fp8 cannot hold {value}"))?;
        out[index / 2] |= u32::from(bits) << (16 * (index % 2));
    }
    Ok(out)
}

/// Replace all occurrences of a 32-byte default CONV weight_lut signature in a binary image.
/// Returns the number of patched sites.
pub fn patch_conv_weight_lut(blob: &mut [u8], needle: &[u32; 8], replacement: &[u32; 8]) -> usize {
    let mut pat = [0u8; 32];
    let mut rep = [0u8; 32];
    for i in 0..8 {
        pat[4 * i..4 * i + 4].copy_from_slice(&needle[i].to_le_bytes());
        rep[4 * i..4 * i + 4].copy_from_slice(&replacement[i].to_le_bytes());
    }
    let mut count = 0usize;
    let mut pos = 0usize;
    while pos + 32 <= blob.len() {
        if &blob[pos..pos + 32] == &pat {
            blob[pos..pos + 32].copy_from_slice(&rep);
            count += 1;
            pos += 32;
        } else {
            pos += 4;
        }
    }
    count
}

/// Patch hfm_dec fields inside a raw 376-byte npu_sdma_cfg_t descriptor.
pub fn patch_sdma_hfm(
    desc: &mut [u8],
    fetch_en: bool,
    dec_en: bool,
    fp8_flag: bool,
    num_total: u32,
) {
    assert_eq!(
        desc.len(),
        SDMA_CFG_SIZE,
        "expected 376-byte npu_sdma_cfg_t"
    );
    desc[SDMA_HFM_DEC_EN_OFF] = u8::from(dec_en);
    desc[SDMA_HFM_FETCH_EN_OFF] = u8::from(fetch_en);
    desc[SDMA_HFM_FP8_FLAG_OFF] = u8::from(fp8_flag);
    desc[SDMA_HFM_NUM_TOTAL_OFF..SDMA_HFM_NUM_TOTAL_OFF + 4]
        .copy_from_slice(&num_total.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_s4_bf16_matches_axnn() {
        let s4: [f32; 16] = [
            -8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.,
        ];
        assert_eq!(pack_lut_bf16(&s4), DEFAULT_S4_LUT_BF16);
    }

    #[test]
    fn patch_conv_lut_rewrites_all_sites() {
        let mut buf = vec![0u8; CONV_CFG_SIZE];
        for i in 0..8 {
            let off = CONV_WEIGHT_LUT0_OFF + 4 * i;
            buf[off..off + 4].copy_from_slice(&DEFAULT_S4_LUT_FP8_E4M3[i].to_le_bytes());
        }
        assert_eq!(
            patch_conv_weight_lut(&mut buf, &DEFAULT_S4_LUT_FP8_E4M3, &NF4_LUT_FP8_E4M3),
            1
        );
        assert_eq!(
            patch_conv_weight_lut(&mut buf, &DEFAULT_S4_LUT_FP8_E4M3, &NF4_LUT_FP8_E4M3),
            0
        );
        let got0 = u32::from_le_bytes(
            buf[CONV_WEIGHT_LUT0_OFF..CONV_WEIGHT_LUT0_OFF + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(got0, NF4_LUT_FP8_E4M3[0]);
    }

    #[test]
    fn patch_sdma_hfm_sets_exact_offsets() {
        let mut desc = vec![0u8; SDMA_CFG_SIZE];
        patch_sdma_hfm(&mut desc, true, true, false, 65536);
        assert_eq!(desc[SDMA_HFM_FETCH_EN_OFF], 1);
        assert_eq!(desc[SDMA_HFM_DEC_EN_OFF], 1);
        assert_eq!(desc[SDMA_HFM_FP8_FLAG_OFF], 0);
        assert_eq!(
            u32::from_le_bytes(
                desc[SDMA_HFM_NUM_TOTAL_OFF..SDMA_HFM_NUM_TOTAL_OFF + 4]
                    .try_into()
                    .unwrap()
            ),
            65536
        );
    }
}
