//! Minimal `.axmodel` container parser and register-level CONV `weight_lut0..7` patcher.
//!
//! Container layout (verified against Pulsar2 / axnn-9.0 `.axmodel` files):
//! 1. ONNX `ModelProto` protobuf:
//!    - field 7 (`GraphProto`) -> field 5 (`TensorProto` named `"npu_0_dot_neu"`) -> field 9 (`raw_data`).
//! 2. `raw_data` is a FlatBuffer whose root table field 7 is a vector of `NPUCoreInfo` tables.
//! 3. Each core table's field 0 points to a microcode header:
//!    - `+0x08`: `u32` total bytes (`f0_size`, includes trailing alignment padding)
//!    - `+0x0c`: `u32` instruction count (`vec_u32`, stream length = `vec_u32 * 8`)
//!    - `+0x10`: microcode bytes = LZ77 stream `[0..tail_start]` + uncompressed 8-byte
//!      dispatcher tail starting at `tail_wait = 0x20`-aligned `WAIT 1; BARRIER`.

use crate::lz;

const TAIL_WAIT_SIG: [u8; 16] = [
    0xa3, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xae, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Located `npu_0_dot_neu` FlatBuffer byte range inside an `.axmodel` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DotNeuSpan {
    pub offset: usize,
    pub len: usize,
}

/// Located microcode stream inside one `NPUCoreInfo` entry of the FlatBuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreStreamSpan {
    pub core_index: usize,
    /// Offset of the microcode stream bytes relative to the `.axmodel` file start.
    pub file_offset: usize,
    /// Total stream byte length (`vec_u32 * 8`).
    pub stream_len: usize,
    /// Length of the LZ77-compressed prefix before the uncompressed dispatcher tail.
    pub lz_len: usize,
    /// Start offset (within the stream) of the `WAIT 1; BARRIER` tail signature.
    pub tail_wait: usize,
}

/// Summary of an `.axmodel` `weight_lut0..7` patch operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchReport {
    pub cores_patched: usize,
    pub sites_patched: usize,
}

fn read_varint(buf: &[u8], mut i: usize, end: usize) -> Result<(u64, usize), String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while i < end {
        let b = buf[i];
        i += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok((val, i));
        }
        shift += 7;
        if shift >= 64 {
            return Err("protobuf varint overflow".into());
        }
    }
    Err("truncated protobuf varint".into())
}

fn skip_pb_field(buf: &[u8], wt: u64, mut i: usize, end: usize) -> Result<usize, String> {
    match wt {
        0 => Ok(read_varint(buf, i, end)?.1),
        1 => {
            i += 8;
            if i > end {
                return Err("truncated protobuf fixed64".into());
            }
            Ok(i)
        }
        2 => {
            let (ln, next) = read_varint(buf, i, end)?;
            let next = next.checked_add(ln as usize).ok_or("protobuf length overflow")?;
            if next > end {
                return Err("truncated protobuf bytes".into());
            }
            Ok(next)
        }
        5 => {
            i += 4;
            if i > end {
                return Err("truncated protobuf fixed32".into());
            }
            Ok(i)
        }
        _ => Err(format!("unsupported protobuf wire type: {wt}")),
    }
}

/// Find the `raw_data` FlatBuffer span of the `"npu_0_dot_neu"` initializer tensor.
pub fn find_dot_neu_span(axmodel: &[u8]) -> Result<DotNeuSpan, String> {
    let mut i = 0usize;
    let mut graph_range = None;
    while i < axmodel.len() {
        let (tag, next) = read_varint(axmodel, i, axmodel.len())?;
        let fn_num = tag >> 3;
        let wt = tag & 7;
        if fn_num == 7 && wt == 2 {
            let (ln, start) = read_varint(axmodel, next, axmodel.len())?;
            let end = start + ln as usize;
            if end > axmodel.len() {
                return Err("truncated GraphProto".into());
            }
            graph_range = Some((start, end));
            break;
        }
        i = skip_pb_field(axmodel, wt, next, axmodel.len())?;
    }
    let (mut g, g_end) = graph_range.ok_or("missing GraphProto (field 7) in .axmodel")?;
    while g < g_end {
        let (tag, next) = read_varint(axmodel, g, g_end)?;
        let fn_num = tag >> 3;
        let wt = tag & 7;
        if fn_num == 5 && wt == 2 {
            let (ln, t_start) = read_varint(axmodel, next, g_end)?;
            let t_end = t_start + ln as usize;
            if t_end > g_end {
                return Err("truncated TensorProto initializer".into());
            }
            let mut is_dot_neu = false;
            let mut raw_span = None;
            let mut t = t_start;
            while t < t_end {
                let (ttag, tnext) = read_varint(axmodel, t, t_end)?;
                let tfn = ttag >> 3;
                let twt = ttag & 7;
                if (tfn == 8 || tfn == 9) && twt == 2 {
                    let (tln, d_start) = read_varint(axmodel, tnext, t_end)?;
                    let d_end = d_start + tln as usize;
                    if d_end > t_end {
                        return Err("truncated TensorProto bytes".into());
                    }
                    if tfn == 8 && &axmodel[d_start..d_end] == b"npu_0_dot_neu" {
                        is_dot_neu = true;
                    } else if tfn == 9 {
                        raw_span = Some(DotNeuSpan {
                            offset: d_start,
                            len: d_end - d_start,
                        });
                    }
                    t = d_end;
                } else {
                    t = skip_pb_field(axmodel, twt, tnext, t_end)?;
                }
            }
            if is_dot_neu {
                return raw_span.ok_or_else(|| "npu_0_dot_neu missing raw_data (field 9)".into());
            }
            g = t_end;
        } else {
            g = skip_pb_field(axmodel, wt, next, g_end)?;
        }
    }
    Err("missing npu_0_dot_neu initializer in .axmodel".into())
}

fn fb_u16(fb: &[u8], off: usize) -> Result<u16, String> {
    let bytes = fb.get(off..off + 2).ok_or("FlatBuffer u16 out of bounds")?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn fb_u32(fb: &[u8], off: usize) -> Result<u32, String> {
    let bytes = fb.get(off..off + 4).ok_or("FlatBuffer u32 out of bounds")?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn fb_i32(fb: &[u8], off: usize) -> Result<i32, String> {
    let bytes = fb.get(off..off + 4).ok_or("FlatBuffer i32 out of bounds")?;
    Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Locate all `NPUCoreInfo` microcode streams inside an `.axmodel`.
pub fn find_core_streams(axmodel: &[u8]) -> Result<Vec<CoreStreamSpan>, String> {
    let span = find_dot_neu_span(axmodel)?;
    let fb = &axmodel[span.offset..span.offset + span.len];
    let root = fb_u32(fb, 0)? as usize;
    let vt_rel = fb_i32(fb, root)? as isize;
    let vt_pos = (root as isize - vt_rel) as usize;
    let vt_size = fb_u16(fb, vt_pos)? as usize;
    if vt_size < 4 + 2 * 8 {
        return Err("unexpected DotNeu root vtable size".into());
    }
    let f7_off = fb_u16(fb, vt_pos + 4 + 2 * 7)? as usize;
    if f7_off == 0 {
        return Err("DotNeu root table missing core vector (field 7)".into());
    }
    let vec_ptr = root + f7_off;
    let vec_pos = vec_ptr + fb_u32(fb, vec_ptr)? as usize;
    let count = fb_u32(fb, vec_pos)? as usize;
    let mut cores = Vec::with_capacity(count);

    for ci in 0..count {
        let ep = vec_pos + 4 + 4 * ci;
        let tbl = ep + fb_u32(fb, ep)? as usize;
        let tp0_ptr = tbl + 0x0c;
        let tp0 = tp0_ptr + fb_u32(fb, tp0_ptr)? as usize;
        let vec_u32 = fb_u32(fb, tp0 + 0x0c)? as usize;
        let stream_len = vec_u32 * 8;
        let st_off = tp0 + 0x10;
        let raw = fb
            .get(st_off..st_off + stream_len)
            .ok_or("core microcode stream out of bounds")?;
        let tail_wait = find_subslice(raw, &TAIL_WAIT_SIG)
            .ok_or_else(|| format!("core {ci} missing uncompressed WAIT 1; BARRIER tail"))?;
        let lz_len = tail_wait.saturating_sub(0x20);
        cores.push(CoreStreamSpan {
            core_index: ci,
            file_offset: span.offset + st_off,
            stream_len,
            lz_len,
            tail_wait,
        });
    }
    Ok(cores)
}

/// Replace `0x000700a1..0x000e00a1` `weight_lut0..7` register writes inside a decompressed
/// microcode stream.
///
/// Handles both:
/// - Full 64-byte `(reg, val)` sequences (`0x000700a1..0x000e00a1`).
/// - `axnn-9.0` streams where `weight_lut4` (`0x000b00a1`) contains a 7-byte LZ back-reference
///   placeholder immediately preceding the two high-halfword bytes of `weight_lut4`.
pub fn patch_decompressed_weight_lut(
    stream: &mut [u8],
    needle: &[u32; 8],
    replacement: &[u32; 8],
) -> usize {
    let mut full_pat = [0u8; 64];
    let mut full_rep = [0u8; 64];
    for i in 0..8 {
        let reg = 0x0007_00a1u32 + ((i as u32) << 16);
        full_pat[8 * i..8 * i + 4].copy_from_slice(&reg.to_le_bytes());
        full_pat[8 * i + 4..8 * i + 8].copy_from_slice(&needle[i].to_le_bytes());
        full_rep[8 * i..8 * i + 4].copy_from_slice(&reg.to_le_bytes());
        full_rep[8 * i + 4..8 * i + 8].copy_from_slice(&replacement[i].to_le_bytes());
    }

    let mut count = 0usize;
    let mut pos = 0usize;
    while pos + 64 <= stream.len() {
        if &stream[pos..pos + 64] == &full_pat {
            stream[pos..pos + 64].copy_from_slice(&full_rep);
            count += 1;
            pos += 64;
        } else {
            pos += 1;
        }
    }
    if count > 0 {
        return count;
    }

    // Fallback for axnn-9.0 streams where `lut0..lut3` and `lut5..lut7` are explicit `(reg, val)`
    // pairs around the 7-byte LZ slot inside `lut3`/`lut4`.
    let mut pos = 0usize;
    while pos + 64 <= stream.len() {
        let match_head = &stream[pos..pos + 28] == &full_pat[0..28]
            && stream[pos + 28] == full_pat[28];
        let match_tail = &stream[pos + 40..pos + 64] == &full_pat[40..64];
        if match_head && match_tail {
            stream[pos..pos + 28].copy_from_slice(&full_rep[0..28]);
            stream[pos + 28] = full_rep[28];
            stream[pos + 40..pos + 64].copy_from_slice(&full_rep[40..64]);
            count += 1;
            pos += 64;
        } else {
            pos += 1;
        }
    }
    count
}

/// Decompress each core's LZ77 stream, patch `weight_lut0..7` register writes, recompress,
/// and write the result back into `axmodel` in place (padding with zero bytes up to `tail_wait`).
pub fn patch_axmodel_weight_lut(
    axmodel: &mut [u8],
    needle: &[u32; 8],
    replacement: &[u32; 8],
) -> Result<PatchReport, String> {
    let cores = find_core_streams(axmodel)?;
    let mut cores_patched = 0usize;
    let mut sites_patched = 0usize;

    for core in cores {
        let start = core.file_offset;
        let lz_slice = &axmodel[start..start + core.tail_wait];
        let mut decomp = lz::decompress_padded(lz_slice)?;
        let n = patch_decompressed_weight_lut(&mut decomp, needle, replacement);
        if n == 0 {
            continue;
        }
        let recomp = lz::compress(&decomp);
        if recomp.len() > core.tail_wait {
            return Err(format!(
                "core {} recompressed stream ({} B) exceeds uncompressed tail offset ({} B)",
                core.core_index,
                recomp.len(),
                core.tail_wait
            ));
        }
        axmodel[start..start + recomp.len()].copy_from_slice(&recomp);
        axmodel[start + recomp.len()..start + core.tail_wait].fill(0);
        cores_patched += 1;
        sites_patched += n;
    }

    Ok(PatchReport {
        cores_patched,
        sites_patched,
    })
}

/// Extract all explicit `(0x000700a1..0x000a00a1, 0x000c00a1..0x000e00a1)` register-write values
/// from the decompressed microcode stream of each core.
pub fn extract_weight_lut_writes(axmodel: &[u8]) -> Result<Vec<(usize, Vec<[u32; 8]>)>, String> {
    let cores = find_core_streams(axmodel)?;
    let mut out = Vec::with_capacity(cores.len());
    for core in cores {
        let start = core.file_offset;
        let decomp = lz::decompress_padded(&axmodel[start..start + core.tail_wait])?;
        let mut sites = Vec::new();
        let mut pos = 0usize;
        while pos + 64 <= decomp.len() {
            let mut ok = true;
            for i in [0usize, 1, 2, 3, 5, 6, 7] {
                let reg = 0x0007_00a1u32 + ((i as u32) << 16);
                if decomp[pos + 8 * i..pos + 8 * i + 4] != reg.to_le_bytes() {
                    ok = false;
                    break;
                }
            }
            if ok {
                let mut words = [0u32; 8];
                for i in 0..8 {
                    let off = pos + 8 * i + 4;
                    words[i] = u32::from_le_bytes([
                        decomp[off],
                        decomp[off + 1],
                        decomp[off + 2],
                        decomp[off + 3],
                    ]);
                }
                sites.push(words);
                pos += 64;
            } else {
                pos += 1;
            }
        }
        out.push((core.core_index, sites));
    }
    Ok(out)
}
