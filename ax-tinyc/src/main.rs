//! CLI wrapper for ax-tinyc: patch CONV weight_lut0..7 inside any compiled .axmodel.
use ax_tinyc::{
    axmodel::patch_axmodel_weight_lut, patch_conv_weight_lut, DEFAULT_S4_LUT_BF16,
    DEFAULT_S4_LUT_FP8_E4M3, LM16_LUT_FP8_E4M3, NF4_LUT_BF16, NF4_LUT_FP8_E4M3,
};
use std::env;
use std::fs;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: ax-tinyc <in.axmodel> <out.axmodel> <nf4-fp8|lm16-fp8|nf4-bf16>");
        std::process::exit(2);
    }
    let mut data = fs::read(&args[1]).expect("read input");
    match args[3].as_str() {
        "nf4-fp8" => {
            let rep = patch_axmodel_weight_lut(&mut data, &DEFAULT_S4_LUT_FP8_E4M3, &NF4_LUT_FP8_E4M3)
                .expect("patch axmodel");
            println!(
                "patched {} site(s) across {} core(s) -> {}",
                rep.sites_patched, rep.cores_patched, args[2]
            );
        }
        "lm16-fp8" => {
            let rep = patch_axmodel_weight_lut(&mut data, &DEFAULT_S4_LUT_FP8_E4M3, &LM16_LUT_FP8_E4M3)
                .expect("patch axmodel");
            println!(
                "patched {} site(s) across {} core(s) -> {}",
                rep.sites_patched, rep.cores_patched, args[2]
            );
        }
        "nf4-bf16" => {
            let n = patch_conv_weight_lut(&mut data, &DEFAULT_S4_LUT_BF16, &NF4_LUT_BF16);
            println!("patched {n} raw BF16 weight_lut0..7 site(s) -> {}", args[2]);
        }
        other => {
            eprintln!("unknown mode: {other}");
            std::process::exit(2);
        }
    }
    fs::write(&args[2], &data).expect("write output");
}
