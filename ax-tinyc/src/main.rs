//! CLI wrapper for ax-tinyc: patch CONV weight_lut0..7 in a compiled .axmodel, generate a
//! matmul, or convert a kernel to and from assembly text.
use ax_tinyc::{
    asm,
    axmodel::patch_axmodel_weight_lut, compile::{CodeTable, MatMul}, patch_conv_weight_lut, DEFAULT_S4_LUT_BF16,
    DEFAULT_S4_LUT_FP8_E4M3, LM16_LUT_FP8_E4M3, NF4_LUT_BF16, NF4_LUT_FP8_E4M3,
};
use std::env;
use std::fs;

const USAGE: &str = "usage:
  ax-tinyc asm <in.asm> <out.axmodel>
  ax-tinyc disasm <in.axmodel> <out.asm>
  ax-tinyc <in.axmodel> <out.axmodel> <nf4-fp8|lm16-fp8|nf4-bf16>
  ax-tinyc matmul <cores> <batch> <inputs> <outputs> <scale> <s4|code table file> <out.asm>";

fn code_table(path: &str) -> Result<CodeTable, String> {
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut entries = Vec::new();
    for entry in bytes.chunks(2) {
        let entry = entry.try_into().map_err(|_| format!("{path} has an odd size"))?;
        entries.push(u16::from_le_bytes(entry));
    }
    let table = entries.try_into();
    let table = table.map_err(|e: Vec<u16>| format!("{path} has {} entries, not 256", e.len()))?;
    Ok(CodeTable(table))
}

fn matmul(args: &[String]) -> Result<(), String> {
    let [cores, batch, inputs, outputs, scale, weights, path] = args else {
        return Err(USAGE.into());
    };
    let size = |text: &String| text.parse().map_err(|_| format!("not a size: {text}"));
    let matmul = MatMul {
        cores: size(cores)?,
        batch: size(batch)?,
        inputs: size(inputs)?,
        outputs: size(outputs)?,
        scale: scale.parse().map_err(|_| format!("not a number: {scale}"))?,
        codes: match weights.as_str() {
            "s4" => None,
            path => Some(code_table(path)?),
        },
    };
    let text = asm::print(&matmul.module()?)?;
    fs::write(path, text).map_err(|e| format!("{path}: {e}"))
}

fn assemble(args: &[String]) -> Result<(), String> {
    let [input, output] = args else {
        return Err(USAGE.into());
    };
    let text = fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let module = asm::parse(&text).map_err(|e| format!("{input}: {e}"))?;
    let axmodel = asm::write_axmodel(&module).map_err(|e| format!("{input}: {e}"))?;
    fs::write(output, axmodel).map_err(|e| format!("{output}: {e}"))
}

fn disassemble(args: &[String]) -> Result<(), String> {
    let [input, output] = args else {
        return Err(USAGE.into());
    };
    let axmodel = fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let module = asm::read_axmodel(&axmodel).map_err(|e| format!("{input}: {e}"))?;
    let text = asm::print(&module).map_err(|e| format!("{input}: {e}"))?;
    fs::write(output, text).map_err(|e| format!("{output}: {e}"))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let command = match args.get(1).map(String::as_str) {
        Some("matmul") => Some(matmul(&args[2..])),
        Some("asm") => Some(assemble(&args[2..])),
        Some("disasm") => Some(disassemble(&args[2..])),
        _ => None,
    };
    if let Some(result) = command {
        if let Err(error) = result {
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
