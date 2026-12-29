use ax_tinyc::{
    axmodel::{core_programs, find_core_streams, patch_axmodel_weight_lut, PatchReport},
    DEFAULT_S4_LUT_FP8_E4M3, NF4_LUT_FP8_E4M3,
};
use std::path::Path;

fn fixture(name: &str) -> Option<Vec<u8>> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    if !p.exists() {
        return None;
    }
    Some(std::fs::read(p).expect("read fixture"))
}

/// Microcode of all chunks. Fails if a chunk does not agree with its CRCs.
fn microcode(axmodel: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for core in find_core_streams(axmodel).expect("cores") {
        for program in core_programs(axmodel, &core).expect("programs") {
            for chunk in program.chunks {
                assert!(chunk.crc_ok, "core {} chunk {:#x}", core.core_index, chunk.src);
                out.push(chunk.raw);
            }
        }
    }
    out
}

#[test]
fn s4_patched_to_nf4_has_the_microcode_of_the_compiled_nf4_kernel() {
    let (Some(mut s4), Some(nf4)) = (fixture("qkv_s4_m1.axmodel"), fixture("qkv_nf4_m1.axmodel"))
    else {
        return;
    };
    let report = patch_axmodel_weight_lut(&mut s4, &DEFAULT_S4_LUT_FP8_E4M3, &NF4_LUT_FP8_E4M3)
        .expect("patch s4 to nf4");
    assert_eq!(report, PatchReport { cores_patched: 4, sites_patched: 16 });
    assert_eq!(microcode(&s4), microcode(&nf4));
}
