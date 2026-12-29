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
//!
//! The hardware does not decode all streams that this format permits. It can read the window
//! before it writes the last bytes there, so a match with a distance of 12 or less can give
//! incorrect data. The hardware does not report this error.

pub const MAX_LIT_LEN: usize = 128;
pub const MIN_MATCH_LEN: usize = 3;
pub const MAX_SHORT_MATCH_LEN: usize = 33;
pub const MAX_MATCH_LEN: usize = 289;
pub const MAX_DIST: usize = 1023;
pub const WINDOW: usize = 1024;

/// Limits of `compress`, from the matches that occur in kernels of the vendor compiler. There, a
/// match that overlaps its own output has a distance of 32 or more, no match starts in the last
/// 13 bytes of a chunk, and none ends in the last 6. No sequence has more than 51 matches without
/// literals, and no match reads a previous chunk that is smaller than the window. The hardware
/// stopped in a chunk with 71 matches in sequence that also read such a small chunk.
const MIN_DIST: usize = 32;
const MIN_USED_MATCH_LEN: usize = 4;
const LAST_MATCH_START: usize = 14;
const LAST_LITERALS: usize = 7;
const MAX_MATCH_RUN: usize = 50;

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

fn push_literals(out: &mut Vec<u8>, bytes: &[u8]) {
    for run in bytes.chunks(MAX_LIT_LEN) {
        out.push((run.len() - 1) as u8);
        out.extend_from_slice(run);
    }
}

/// Put raw bytes in the compressed format without matches.
pub fn store(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(stored_bytes(raw.len()));
    push_literals(&mut out, raw);
    out
}

/// Length of the result of `store`.
pub fn stored_bytes(raw: usize) -> usize {
    raw + raw.div_ceil(MAX_LIT_LEN)
}

/// Compress raw bytes with a greedy longest match. `previous` is the chunk before this one.
pub fn compress(raw: &[u8], previous: &[u8]) -> Vec<u8> {
    let start = previous.len().checked_sub(WINDOW);
    let history = start.map_or(&[][..], |start| &previous[start..]);
    let input: &[u8] = &[history, raw].concat();
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = history.len();
    let mut lit_start = pos;
    let mut run = 0;

    while pos < input.len() {
        let max_d = pos.min(MAX_DIST);
        let left = input.len() - pos;
        let max_l = match left {
            LAST_MATCH_START.. if run < MAX_MATCH_RUN => (left - LAST_LITERALS).min(MAX_MATCH_LEN),
            _ => 0,
        };
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if max_l >= MIN_USED_MATCH_LEN {
            for d in MIN_DIST..=max_d {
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

        if best_len >= MIN_USED_MATCH_LEN {
            push_literals(&mut out, &input[lit_start..pos]);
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
            run += 1;
        } else {
            pos += 1;
            run = 0;
        }
    }

    push_literals(&mut out, &input[lit_start..]);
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
        for previous in [&[][..], &data[..90], &[data.clone(), data.clone()].concat()] {
            let comp = compress(&data, previous);
            assert_eq!(decompress(&comp, previous).expect("decompress"), data);
        }
    }

    /// Distances and ends of the matches in a stream, and the size of its output.
    fn matches(stream: &[u8]) -> (Vec<(usize, usize)>, usize) {
        let (mut found, mut at, mut size) = (Vec::new(), 0, 0);
        while let Some(&op) = stream.get(at) {
            if op < 0x80 {
                size += op as usize + 1;
                at += op as usize + 2;
                continue;
            }
            let long = op & 0x1f == 0x1f;
            let len = match long {
                true => 34 + stream[at + 2] as usize,
                false => MIN_MATCH_LEN + (op & 0x1f) as usize,
            };
            size += len;
            let dist = (stream[at + 1] as usize) << 2 | (op >> 5 & 3) as usize;
            found.push((dist, size));
            at += 2 + usize::from(long);
        }
        (found, size)
    }

    #[test]
    fn the_hardware_can_decode_all_matches() {
        // Instructions repeat at distances of 8 bytes, and zeros at a distance of 1 byte.
        let mut code = Vec::new();
        for value in 0..200u64 {
            code.extend(((value % 7) << 32 | (value % 16) << 16 | 0xa1).to_le_bytes());
        }
        code.extend([0; 64]);
        let (found, size) = matches(&compress(&code, &[]));
        assert!(!found.is_empty());
        for (dist, end) in found {
            assert!(dist >= 32 && end + 7 <= size, "{dist} {end}");
        }
        // A chunk that is smaller than the window has no effect on the next one.
        assert_eq!(compress(&code, &code[..WINDOW - 1]), compress(&code, &[]));
        assert_ne!(compress(&code, &code[..WINDOW]), compress(&code, &[]));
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
