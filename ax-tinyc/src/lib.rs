//! Kernel compiler, assembler and disassembler for the AX8860P (Neutron v7).

pub mod asm;
pub mod axmodel;
pub mod compile;
pub mod isa;
pub mod link;
pub mod lz;
pub mod regs;
pub mod unit;

/// The weight values -8 to 7 as FP8_E4M3 CONV weight_lut words.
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

/// Convert f32 to BF16 (round-to-nearest-even).
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_table_has_all_integers() {
        let values: Vec<f32> = (-8..8).map(|v| v as f32).collect();
        assert_eq!(pack_lut_fp8_e4m3(&values), Ok(DEFAULT_S4_LUT_FP8_E4M3));
    }
}
