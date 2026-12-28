use ax_tinyc::{
    axmodel::{
        extract_weight_lut_writes, find_core_streams, patch_axmodel_weight_lut,
    },
    lz, DEFAULT_S4_LUT_FP8_E4M3, LM16_LUT_FP8_E4M3, NF4_LUT_FP8_E4M3,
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

#[test]
fn qkv_s4_noop_patch_roundtrips_all_cores() {
    let Some(original) = fixture("qkv_s4_m1.axmodel") else {
        return;
    };
    let cores = find_core_streams(&original).expect("find_core_streams");
    assert_eq!(cores.len(), 4);

    // Every core's LZ stream decompresses and recompresses losslessly.
    for core in &cores {
        let raw_lz = &original[core.file_offset..core.file_offset + core.tail_wait];
        let decomp = lz::decompress_padded(raw_lz).expect("decompress");
        let recomp = lz::compress(&decomp);
        let decomp2 = lz::decompress(&recomp).expect("decompress recomp");
        assert_eq!(decomp, decomp2, "core {} roundtrip mismatch", core.core_index);
    }

    let mut patched = original.clone();
    let report = patch_axmodel_weight_lut(
        &mut patched,
        &DEFAULT_S4_LUT_FP8_E4M3,
        &DEFAULT_S4_LUT_FP8_E4M3,
    )
    .expect("noop patch");
    assert_eq!(report.cores_patched, 4);
    assert_eq!(report.sites_patched, 16);
    assert_eq!(patched.len(), original.len());

    let orig_luts = extract_weight_lut_writes(&original).expect("extract orig");
    let patched_luts = extract_weight_lut_writes(&patched).expect("extract patched");
    assert_eq!(orig_luts, patched_luts);
}

#[test]
fn qkv_s4_patched_to_nf4_matches_qkv_nf4_register_writes() {
    let Some(mut s4) = fixture("qkv_s4_m1.axmodel") else {
        return;
    };
    let Some(nf4) = fixture("qkv_nf4_m1.axmodel") else {
        return;
    };

    let report = patch_axmodel_weight_lut(&mut s4, &DEFAULT_S4_LUT_FP8_E4M3, &NF4_LUT_FP8_E4M3)
        .expect("patch s4 -> nf4");
    assert_eq!(report.cores_patched, 4);
    assert_eq!(report.sites_patched, 16);
    assert_eq!(s4.len(), nf4.len());

    let got = extract_weight_lut_writes(&s4).expect("extract patched s4");
    let want = extract_weight_lut_writes(&nf4).expect("extract reference nf4");
    assert_eq!(got.len(), want.len());
    for ((ci_g, sites_g), (ci_w, sites_w)) in got.iter().zip(want.iter()) {
        assert_eq!(ci_g, ci_w);
        assert_eq!(sites_g.len(), sites_w.len());
        for (g, w) in sites_g.iter().zip(sites_w.iter()) {
            // Check explicit lut0..lut2, lut5..lut7 words and low byte of lut3.
            assert_eq!(g[0], w[0], "core {ci_g} lut0");
            assert_eq!(g[1], w[1], "core {ci_g} lut1");
            assert_eq!(g[2], w[2], "core {ci_g} lut2");
            assert_eq!(g[3] & 0xff, w[3] & 0xff, "core {ci_g} lut3 lo");
            assert_eq!(g[5], w[5], "core {ci_g} lut5");
            assert_eq!(g[6], w[6], "core {ci_g} lut6");
            assert_eq!(g[7], w[7], "core {ci_g} lut7");
        }
    }
}

#[test]
fn qkv_s4_patched_to_lm16_updates_all_sites() {
    let Some(mut s4) = fixture("qkv_s4_m1.axmodel") else {
        return;
    };
    let report = patch_axmodel_weight_lut(&mut s4, &DEFAULT_S4_LUT_FP8_E4M3, &LM16_LUT_FP8_E4M3)
        .expect("patch s4 -> lm16");
    assert_eq!(report.cores_patched, 4);
    assert_eq!(report.sites_patched, 16);

    let got = extract_weight_lut_writes(&s4).expect("extract patched lm16");
    let mut matched = 0usize;
    for (ci, sites) in got {
        let mut core_matched = 0usize;
        for w in sites {
            if w[0] == LM16_LUT_FP8_E4M3[0]
                && w[1] == LM16_LUT_FP8_E4M3[1]
                && w[2] == LM16_LUT_FP8_E4M3[2]
                && (w[3] & 0xff) == (LM16_LUT_FP8_E4M3[3] & 0xff)
                && w[5] == LM16_LUT_FP8_E4M3[5]
                && w[6] == LM16_LUT_FP8_E4M3[6]
                && w[7] == LM16_LUT_FP8_E4M3[7]
            {
                core_matched += 1;
            }
        }
        assert_eq!(core_matched, 4, "core {ci}");
        matched += core_matched;
    }
    assert_eq!(matched, 16);
}
