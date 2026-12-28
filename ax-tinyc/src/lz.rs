//! AX8860P (Neutron v7) microcode LZ77 codec.
//!
//! Stream encoding:
//! - `op < 0x80`: literal run of `(op + 1)` bytes (`1..=128`).
//! - `op >= 0x80`: back-reference match:
//!   - `dhi = (op >> 5) & 0x03`
//!   - `lf = op & 0x1f`
//!   - `dist = (dhi << 8) | b1` (`1..=1023`)
//!   - `len = if lf == 31 { 34 + b2 } else { 3 + lf }` (`3..=289`)

pub const MAX_LIT_LEN: usize = 128;
pub const MIN_MATCH_LEN: usize = 3;
pub const MAX_SHORT_MATCH_LEN: usize = 33;
pub const MAX_MATCH_LEN: usize = 289;
pub const MAX_DIST: usize = 1023;

/// Decompress an AX8860P LZ77 microcode byte stream.
pub fn decompress(input: &[u8]) -> Result<Vec<u8>, String> {
    decompress_inner(input, false)
}

/// Decompress an AX8860P LZ77 microcode stream that may be followed by zero-byte alignment padding.
pub fn decompress_padded(input: &[u8]) -> Result<Vec<u8>, String> {
    decompress_inner(input, true)
}

fn decompress_inner(input: &[u8], stop_at_zero_pad: bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 4);
    let mut i = 0usize;
    while i < input.len() {
        if stop_at_zero_pad && input[i..].iter().all(|&b| b == 0) {
            break;
        }
        let op = input[i];
        i += 1;
        if op < 0x80 {
            let n = (op as usize) + 1;
            if i + n > input.len() {
                return Err(format!(
                    "truncated literal run at offset {:#x}: need {n} bytes, have {}",
                    i - 1,
                    input.len() - i
                ));
            }
            out.extend_from_slice(&input[i..i + n]);
            i += n;
        } else {
            let lf = (op & 0x1f) as usize;
            let dhi = ((op >> 5) & 0x03) as usize;
            if i >= input.len() {
                return Err(format!("truncated match distance at offset {:#x}", i - 1));
            }
            let b1 = input[i] as usize;
            i += 1;
            let dist = (dhi << 8) | b1;
            let len = if lf == 31 {
                if i >= input.len() {
                    return Err(format!("truncated extended match length at offset {:#x}", i - 2));
                }
                let b2 = input[i] as usize;
                i += 1;
                34 + b2
            } else {
                MIN_MATCH_LEN + lf
            };
            if dist == 0 || dist > MAX_DIST {
                return Err(format!(
                    "invalid match distance {dist:#x} at offset {:#x} (out_len={:#x})",
                    i,
                    out.len()
                ));
            }
            for _ in 0..len {
                let b = if dist <= out.len() {
                    out[out.len() - dist]
                } else {
                    // The AX8860P LZ77 ring buffer is zero-initialized before stream start;
                    // back-references reaching before byte 0 read 0x00.
                    0
                };
                out.push(b);
            }
        }
    }
    Ok(out)
}

/// Compress raw bytes using the AX8860P LZ77 format (greedy longest-match).
pub fn compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut pos = 0usize;
    let mut lit_start = 0usize;

    let flush_literals = |out: &mut Vec<u8>, start: usize, end: usize| {
        let mut p = start;
        while p < end {
            let chunk = (end - p).min(MAX_LIT_LEN);
            out.push((chunk - 1) as u8);
            out.extend_from_slice(&input[p..p + chunk]);
            p += chunk;
        }
    };

    while pos < input.len() {
        let max_d = pos.min(MAX_DIST);
        let max_l = (input.len() - pos).min(MAX_MATCH_LEN);
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if max_l >= MIN_MATCH_LEN {
            for d in 1..=max_d {
                let s = pos - d;
                if input[s] != input[pos]
                    || input[s + 1] != input[pos + 1]
                    || input[s + 2] != input[pos + 2]
                {
                    continue;
                }
                let mut l = MIN_MATCH_LEN;
                while l < max_l && input[s + l] == input[pos + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = d;
                    if l == MAX_MATCH_LEN {
                        break;
                    }
                }
            }
        }

        if best_len >= MIN_MATCH_LEN {
            flush_literals(&mut out, lit_start, pos);
            let dhi = ((best_dist >> 8) & 0x03) as u8;
            let dlo = (best_dist & 0xff) as u8;
            if best_len <= MAX_SHORT_MATCH_LEN {
                let lf = (best_len - MIN_MATCH_LEN) as u8;
                out.push(0x80 | (dhi << 5) | lf);
                out.push(dlo);
            } else {
                out.push(0x80 | (dhi << 5) | 0x1f);
                out.push(dlo);
                out.push((best_len - 34) as u8);
            }
            pos += best_len;
            lit_start = pos;
        } else {
            pos += 1;
        }
    }

    flush_literals(&mut out, lit_start, input.len());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_synthetic_patterns() {
        let mut data = Vec::new();
        // Repeated zero-padded LDI sequence.
        for r in 0x05u8..0x10 {
            data.extend_from_slice(&[0xa1, 0x00, r, 0x00, 0x00, 0x00, 0x00, 0x00]);
        }
        // Long overlapping match (> 289 bytes).
        data.extend_from_slice(&vec![0x5a; 400]);
        // Incompressible pseudo-random bytes (> 128 bytes).
        let mut x = 0x1234_5678u32;
        for _ in 0..200 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            data.push(x as u8);
        }
        let comp = compress(&data);
        let decomp = decompress(&comp).expect("decompress");
        assert_eq!(decomp, data);
    }
}
