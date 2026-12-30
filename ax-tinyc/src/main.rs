//! CLI wrapper for ax-tinyc: patch CONV weight_lut0..7 in a compiled .axmodel, generate a
//! matmul, or convert a kernel to and from assembly text.
use ax_tinyc::{
    asm::{self, ChipAddress},
    axmodel::patch_axmodel_weight_lut,
    compile::{CodeTable, Collective, FloatType, Format, MatMul, Ring, Source},
    pack_lut_fp8_e4m3, patch_conv_weight_lut, DEFAULT_S4_LUT_BF16, DEFAULT_S4_LUT_FP8_E4M3,
    LM16_LUT_FP8_E4M3, NF4_LUT_BF16, NF4_LUT_FP8_E4M3,
};
use std::collections::HashMap;
use std::env;
use std::fs;

const USAGE: &str = "usage:
  ax-tinyc build <in.axk> <out.axmodel> [-D <name>=<value>]...
  ax-tinyc params <in.axk> [-D <name>=<value>]...
  ax-tinyc commands <in.axk> [-D <name>=<value>]...
  ax-tinyc asm <in.asm> <out.axmodel> [addresses file]
  ax-tinyc disasm <in.axmodel> <out.asm>
  ax-tinyc <in.axmodel> <out.axmodel> <nf4-fp8|lm16-fp8|nf4-bf16>
  ax-tinyc matmul <cores> <batch> <inputs> <outputs> <format> <plain|code table file> <out.asm>
  ax-tinyc ring <all-gather|all-reduce> <chips> <chip> <bytes> <channels> <out.asm>

matmul formats:
  s8:<scale>       S8 activations and results, S4 weights, one scale
  g128:<results>   BF16 activations, S4 weights, an FP32 scale for each 128 inputs
  g16:<results>    BF16 activations, S4 weights, an FP8 scale for each 16 inputs, with the shape
                   [outputs / 128, inputs / 16, 128]
  nvfp4:<results>  BF16 activations, FP4 weights, an FP8 scale for each 16 inputs
The results are bf16 or fp32. After the results, g128 and g16 can have the 16 values of the weight
codes -8 to 7, such as g16:bf16:-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7. Each must be an exact
FP8_E4M3 value.

An addresses file has a line <name>@<chip> <address> for each address in the NeuLink programs.
The address of a signal of the same chip is the index of its sync register.";

/// Bytes in a line and lines in a dimension of a NeuLink transfer. Kernels from Axera use them.
const LINK_LINE_BYTES: u32 = 10240;
const LINK_LINES: u32 = 256;

fn code_table(path: &str) -> Result<CodeTable, String> {
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut entries = Vec::new();
    for entry in bytes.chunks(2) {
        let entry = entry
            .try_into()
            .map_err(|_| format!("{path} has an odd size"))?;
        entries.push(u16::from_le_bytes(entry));
    }
    let table = entries.try_into();
    let table = table.map_err(|e: Vec<u16>| format!("{path} has {} entries, not 256", e.len()))?;
    Ok(CodeTable(table))
}

fn format(text: &str) -> Result<Format, String> {
    let unknown = || format!("unknown format: {text}");
    let (name, value) = text.split_once(':').ok_or_else(unknown)?;
    let (value, table) = match value.split_once(':') {
        Some((value, table)) if matches!(name, "g128" | "g16") => (value, Some(table)),
        _ => (value, None),
    };
    let values = match table {
        Some(table) => {
            let numbers: Result<Vec<f32>, _> = table.split(',').map(str::parse).collect();
            pack_lut_fp8_e4m3(&numbers.map_err(|e| format!("{table}: {e}"))?)?
        }
        None => DEFAULT_S4_LUT_FP8_E4M3,
    };
    let results = || match value {
        "bf16" => Ok(FloatType::Bf16),
        "fp32" => Ok(FloatType::Fp32),
        _ => Err(unknown()),
    };
    match name {
        "s8" => Ok(Format::S8 {
            scale: value
                .parse()
                .map_err(|_| format!("not a number: {value}"))?,
        }),
        "g128" => Ok(Format::Group128 {
            values,
            results: results()?,
        }),
        "g16" => Ok(Format::Group16 {
            values,
            results: results()?,
        }),
        "nvfp4" => Ok(Format::Nvfp4 {
            results: results()?,
        }),
        _ => Err(unknown()),
    }
}

fn matmul(args: &[String]) -> Result<(), String> {
    let [cores, batch, inputs, outputs, numbers, weights, path] = args else {
        return Err(USAGE.into());
    };
    let size = |text: &String| text.parse().map_err(|_| format!("not a size: {text}"));
    let matmul = MatMul {
        cores: size(cores)?,
        batch: size(batch)?,
        inputs: size(inputs)?,
        outputs: size(outputs)?,
        format: format(numbers)?,
        codes: match weights.as_str() {
            "plain" => None,
            path => Some(code_table(path)?),
        },
    };
    let text = asm::print(&matmul.module()?)?;
    fs::write(path, text).map_err(|e| format!("{path}: {e}"))
}

/// The values after each `-D`.
fn definitions(args: &[String]) -> Result<Vec<&str>, String> {
    let mut out = Vec::new();
    for pair in args.chunks(2) {
        match pair {
            [flag, definition] if flag == "-D" => out.push(definition.as_str()),
            _ => return Err(USAGE.into()),
        }
    }
    Ok(out)
}

fn read_source(path: &str) -> Result<Source, String> {
    Source::read(path.as_ref()).map_err(|e| format!("{path}: {e}"))
}

fn build(args: &[String]) -> Result<(), String> {
    let [input, output, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    let module = read_source(input)?.module(&definitions(rest)?);
    let module = module.map_err(|e| format!("{input}: {e}"))?;
    let axmodel = asm::write_axmodel(&module)?;
    fs::write(output, axmodel).map_err(|e| format!("{output}: {e}"))
}

fn params(args: &[String]) -> Result<(), String> {
    let [input, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    let params = read_source(input)?.params(&definitions(rest)?);
    for param in params.map_err(|e| format!("{input}: {e}"))? {
        println!("{} = {}    # {}", param.name, param.value, param.domain);
    }
    Ok(())
}

fn commands(args: &[String]) -> Result<(), String> {
    let [input, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    let commands = read_source(input)?.commands(&definitions(rest)?);
    let commands = commands.map_err(|e| format!("{input}: {e}"))?;
    println!("{} words", commands.words);
    for command in commands.commands {
        let (name, select, table) = (command.name, command.select, command.table);
        println!(
            "{name}: set words {select:?} to 1, table address in words {table} and {}",
            table + 1
        );
        let tensors = command.inputs.iter().map(|a| ("input", a));
        let tensors = tensors.chain(command.outputs.iter().map(|a| ("output", a)));
        for (row, (kind, tensor)) in tensors.enumerate() {
            println!(
                "  row {row}: {kind} {} {:?}{:?}",
                tensor.name, tensor.element, tensor.shape
            );
        }
        for flag in command.flags {
            println!(
                "  flag {}: {} words from {}",
                flag.name, flag.count, flag.word
            );
        }
    }
    Ok(())
}

fn ring(args: &[String]) -> Result<(), String> {
    let [collective, chips, chip, bytes, channels, path] = args else {
        return Err(USAGE.into());
    };
    let size = |text: &String| {
        text.parse::<u32>()
            .map_err(|_| format!("not a size: {text}"))
    };
    let small = |text: &String| u8::try_from(size(text)?).map_err(|_| format!("too large: {text}"));
    let ring = Ring {
        collective: match collective.as_str() {
            "all-gather" => Collective::AllGather,
            "all-reduce" => Collective::AllReduce,
            _ => return Err(format!("unknown collective: {collective}")),
        },
        chips: small(chips)?,
        bytes: size(bytes)?,
        line_bytes: LINK_LINE_BYTES,
        lines: LINK_LINES,
        channels: small(channels)?,
    };
    let text = asm::print(&ring.module(small(chip)?)?)?;
    fs::write(path, text).map_err(|e| format!("{path}: {e}"))
}

fn addresses(path: &str) -> Result<HashMap<ChipAddress, u64>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut addresses = HashMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let incorrect = || format!("{path}: expected <name>@<chip> <address>, not {line}");
        let (of, value) = line.split_once(' ').ok_or_else(incorrect)?;
        let (name, chip) = of.split_once('@').ok_or_else(incorrect)?;
        let digits = value.trim().strip_prefix("0x").ok_or_else(incorrect)?;
        let of = ChipAddress {
            name: name.into(),
            chip: chip.parse().map_err(|_| incorrect())?,
        };
        let value = u64::from_str_radix(digits, 16).map_err(|_| incorrect())?;
        if addresses.insert(of, value).is_some() {
            return Err(format!("{path} has two addresses for {name}@{chip}"));
        }
    }
    Ok(addresses)
}

fn assemble(args: &[String]) -> Result<(), String> {
    let (input, output, table) = match args {
        [input, output] => (input, output, None),
        [input, output, table] => (input, output, Some(table)),
        _ => return Err(USAGE.into()),
    };
    let text = fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let mut module = asm::parse(&text).map_err(|e| format!("{input}: {e}"))?;
    if let Some(table) = table {
        let addresses = addresses(table)?;
        let link = module.link.as_mut();
        let link = link.ok_or_else(|| format!("{input} has no NeuLink programs"))?;
        link.bind(|of| addresses.get(of).copied());
    }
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
        Some("build") => Some(build(&args[2..])),
        Some("params") => Some(params(&args[2..])),
        Some("commands") => Some(commands(&args[2..])),
        Some("ring") => Some(ring(&args[2..])),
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
            let rep =
                patch_axmodel_weight_lut(&mut data, &DEFAULT_S4_LUT_FP8_E4M3, &NF4_LUT_FP8_E4M3)
                    .expect("patch axmodel");
            println!(
                "patched {} site(s) across {} core(s) -> {}",
                rep.sites_patched, rep.cores_patched, args[2]
            );
        }
        "lm16-fp8" => {
            let rep =
                patch_axmodel_weight_lut(&mut data, &DEFAULT_S4_LUT_FP8_E4M3, &LM16_LUT_FP8_E4M3)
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
