//! Simulators for the AX8860P (Neutron v7).
//!
//! `exec` calculates the results of a kernel, `timing` predicts its time, and `link` runs the
//! NeuLink programs of several chips. `server` runs kernels for other programs.

pub mod exec;
pub mod hfm;
pub mod link;
pub mod server;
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

#[cfg(test)]
mod tests {
    use super::*;
    use ax_tinyc::DEFAULT_S4_LUT_FP8_E4M3;

    #[test]
    fn a_code_selects_its_signed_value() {
        let table = unpack_conv_weight_lut(&DEFAULT_S4_LUT_FP8_E4M3);
        for code in -8i8..8 {
            assert_eq!(conv_lut_lookup(&table, code as u8 & 0xf), f32::from(code));
        }
    }
}
