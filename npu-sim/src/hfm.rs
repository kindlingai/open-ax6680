//! The Huffman decoder of the SDMA units. `exec` does not run it.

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

/// Simulate maix2027 `SDMA hfm_dec` in `fp8_flag=1` mode over 32 parallel byte lanes.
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

/// Simulate maix2027 `SDMA hfm_dec` in `fp8_flag=0` (BF16) mode over 32 parallel byte lanes.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hfm_dec_fp8_matches_silicon_shift_law() {
        let tbl: Vec<u8> = (1..=32u8).collect();
        let mut stream = vec![0u8; 96];
        // step 0: s0=2 (shift_next=1); step 1: s32=1 -> idx = 4*(1<<1) = 8; step 2: s64=1 -> shift_next=0 -> idx=4
        stream[0] = 2;
        stream[32] = 1;
        stream[64] = 1;
        let out = sim_sdma_hfm_dec_fp8(&tbl, &stream, 3);
        assert_eq!(out[0], 9); // tbl[8]
        assert_eq!(out[32], 10); // tbl[9]
        assert_eq!(out[64], 9); // tbl[8]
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
}
