//! AX8860P (Neutron v7) microcode LZ77 codec.
//!
//! Stream encoding:
//! - `op < 0x80`: literal run of `(op + 1)` bytes (`1..=128`).
//! - `op >= 0x80`: back-reference match:
//!   - `lf = op & 0x1f`
//!   - `dist = (b1 << 2) | ((op >> 5) & 0x03)` (`1..=1023`)
//!   - `len = if lf == 31 { 34 + b2 } else { 3 + lf }` (`3..=289`)
//!
//! The decoder window is `WINDOW` bytes. It is zero at reset and keeps its contents
//! from one chunk to the next chunk of the same dispatcher program.

pub const MAX_LIT_LEN: usize = 128;
pub const MIN_MATCH_LEN: usize = 3;
pub const MAX_SHORT_MATCH_LEN: usize = 33;
pub const MAX_MATCH_LEN: usize = 289;
pub const MAX_DIST: usize = 1023;
pub const WINDOW: usize = 1024;

/// Decompress one microcode chunk. `history` is the output of the chunks before it.
pub fn decompress(input: &[u8], history: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = history.to_vec();
    let mut i = 0usize;
    let byte = |at: usize, what: &str| {
        input
            .get(at)
            .copied()
            .ok_or_else(|| format!("truncated {what} at offset {at:#x}"))
    };
    while i < input.len() {
        let op = input[i];
        if op < 0x80 {
            let end = i + 2 + op as usize;
            let run = input
                .get(i + 1..end)
                .ok_or_else(|| format!("truncated literal run at offset {i:#x}"))?;
            out.extend_from_slice(run);
            i = end;
            continue;
        }
        let lf = (op & 0x1f) as usize;
        let dist = ((byte(i + 1, "match distance")? as usize) << 2) | ((op >> 5) & 0x03) as usize;
        if dist == 0 {
            return Err(format!("match distance is zero at offset {i:#x}"));
        }
        let len = if lf == 31 {
            i += 1;
            34 + byte(i + 1, "match length")? as usize
        } else {
            MIN_MATCH_LEN + lf
        };
        i += 2;
        for _ in 0..len {
            let b = match out.len().checked_sub(dist) {
                Some(at) => out[at],
                None => 0,
            };
            out.push(b);
        }
    }
    out.drain(..history.len());
    Ok(out)
}

/// Compress raw bytes with a greedy longest match. `history` is the decoder window contents.
pub fn compress(raw: &[u8], history: &[u8]) -> Vec<u8> {
    let input: &[u8] = &[history, raw].concat();
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = history.len();
    let mut lit_start = pos;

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
            let low = (best_dist & 0x03) as u8;
            let high = (best_dist >> 2) as u8;
            if best_len <= MAX_SHORT_MATCH_LEN {
                let lf = (best_len - MIN_MATCH_LEN) as u8;
                out.push(0x80 | (low << 5) | lf);
                out.push(high);
            } else {
                out.push(0x80 | (low << 5) | 0x1f);
                out.push(high);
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
        for history in [&[][..], &data[..90]] {
            let comp = compress(&data, history);
            assert_eq!(decompress(&comp, history).expect("decompress"), data);
        }
    }

    #[test]
    fn distance_low_bits_are_in_the_opcode() {
        // Literal `0..=9`, then a 3-byte match at distance 7 = (1 << 2) | 3.
        let mut stream = vec![9u8];
        stream.extend(0..10u8);
        stream.extend([0x80 | (3 << 5), 1]);
        let out = decompress(&stream, &[]).expect("decompress");
        assert_eq!(out[10..], [3, 4, 5]);
    }

    #[test]
    fn match_reads_the_previous_chunk() {
        let out = decompress(&[0x80, 1], &[7, 8, 9, 10]).expect("decompress");
        assert_eq!(out, [7, 8, 9]);
    }
}
