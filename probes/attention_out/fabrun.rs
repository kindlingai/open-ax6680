//! fabrun <kernel.axk> <dir> <chips> [definitions]...: reads <chip>/in_<name>.bin, writes
//! <chip>/sim_<name>.bin. Each chip has the parameter `rank`.
use ax_sim::link::Fabric;
use ax_tinyc::compile::Source;
use std::{env, fs, path::Path};
fn main() -> Result<(), String> {
    let a: Vec<String> = env::args().collect();
    let (dir, chips) = (Path::new(&a[2]), a[3].parse::<usize>().map_err(|e| e.to_string())?);
    let from = Path::new(&a[1]).parent().ok_or("no directory")?;
    let read = |name: &str| fs::read_to_string(from.join(name)).map_err(|e| format!("{name}: {e}"));
    let text = fs::read_to_string(&a[1]).map_err(|e| e.to_string())?;
    let source = Source::with_files(&text, &read)?;
    let mut modules = Vec::new();
    for rank in 0..chips {
        let rank = format!("rank={rank}");
        let mut d: Vec<&str> = a[4..].iter().map(String::as_str).collect();
        d.push(&rank);
        modules.push(source.module(&d)?);
    }
    let mut fabric = Fabric::new(&modules)?;
    for chip in 0..chips {
        for t in modules[chip].inputs.iter().chain(&modules[chip].outputs) {
            if let Ok(d) = fs::read(dir.join(format!("{chip}/in_{}.bin", t.name))) {
                let to = fabric.buffer(chip, &t.name).ok_or("no buffer")?;
                if to.len() < d.len() {
                    return Err(format!("{} has {} bytes, not {}", t.name, to.len(), d.len()));
                }
                to[..d.len()].copy_from_slice(&d);
            }
        }
    }
    let mut state = 88172645463325252u64;
    fabric.run(1, &mut |n| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    })?;
    for chip in 0..chips {
        for t in &modules[chip].outputs {
            let d = fabric.buffer(chip, &t.name).ok_or("no buffer")?;
            fs::write(dir.join(format!("{chip}/sim_{}.bin", t.name)), d).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
