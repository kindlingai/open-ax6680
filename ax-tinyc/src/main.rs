//! CLI wrapper for ax-tinyc: patch CONV weight_lut0..7 in a compiled .axmodel, or compile
//! a matmul.
use ax_tinyc::{
    axmodel::patch_axmodel_weight_lut, compile::MatMulW4A8, patch_conv_weight_lut, DEFAULT_S4_LUT_BF16,
    DEFAULT_S4_LUT_FP8_E4M3, LM16_LUT_FP8_E4M3, NF4_LUT_BF16, NF4_LUT_FP8_E4M3,
};
use std::env;
use std::fs;

const USAGE: &str = "usage:
  ax-tinyc <in.axmodel> <out.axmodel> <nf4-fp8|lm16-fp8|nf4-bf16>
  ax-tinyc matmul-w4a8 <cores> <batch> <inputs> <outputs> <scale> <out.axmodel>";

fn matmul(args: &[String]) -> Result<(), String> {
    let [cores, batch, inputs, outputs, scale, path] = args else {
        return Err(USAGE.into());
    };
    let size = |text: &String| text.parse().map_err(|_| format!("not a size: {text}"));
    let matmul = MatMulW4A8 {
        cores: size(cores)?,
        batch: size(batch)?,
        inputs: size(inputs)?,
        outputs: size(outputs)?,
        scale: scale.parse().map_err(|_| format!("not a number: {scale}"))?,
    };
    let axmodel = matmul.compile()?;
    fs::write(path, &axmodel).map_err(|e| format!("{path}: {e}"))?;
    println!("wrote {} bytes to {path}", axmodel.len());
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.get(1).is_some_and(|a| a == "matmul-w4a8") {
        if let Err(error) = matmul(&args[2..]) {
            eprintln!("{error}");
            std::process::exit(2);
        }
        return;
    }
    if args.len() != 4 {
        eprintln!("{USAGE}");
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
