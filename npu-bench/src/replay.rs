//! Runs saved launches, and compares their output with the saved output.
//!
//! Each case is a folder with `k.axmodel` and `args`. Each line of `args` has the use (`in`, `out`
//! or `memory`), name, element type, bytes, buffer number, and byte offset in that buffer. Tensors
//! with the same buffer number share memory. The kernel does not get `memory` as an argument.
//! `pre_<use>_<name>.bin` has the bytes before the launch, and `want_<name>.bin` those after it.
//! Without the first file, the bytes are 0. Without the second, there is no comparison.
use crate::device::{Device, Kernel, Tensor};
use crate::{timed_run, Times};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The largest relative RMS error of a float output.
const TOLERANCE: f64 = 0.003;

struct Argument {
    /// `in`, `out` or `memory`.
    usage: String,
    name: String,
    element: String,
    bytes: usize,
    buffer: usize,
    offset: usize,
    before: Vec<u8>,
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn arguments(folder: &Path) -> Result<Vec<Argument>, String> {
    let text = read(&folder.join("args"))?;
    let text = String::from_utf8(text).map_err(|e| e.to_string())?;
    let mut arguments = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let [usage, name, element, bytes, buffer, offset] = fields[..] else {
            return Err(format!("{}: {line}", folder.display()));
        };
        let number = |s: &str| s.parse::<usize>().map_err(|e| format!("{line}: {e}"));
        let bytes = number(bytes)?;
        let path = folder.join(format!("pre_{usage}_{name}.bin"));
        let before = match path.exists() {
            true => read(&path)?,
            false => vec![0; bytes],
        };
        if before.len() != bytes {
            return Err(format!("{name} has {} saved bytes", before.len()));
        }
        arguments.push(Argument {
            usage: usage.into(),
            name: name.into(),
            element: element.into(),
            bytes,
            buffer: number(buffer)?,
            offset: number(offset)?,
            before,
        });
    }
    Ok(arguments)
}

/// Values of a float type, or nothing for other types.
fn floats(element: &str, bytes: &[u8]) -> Option<Vec<f32>> {
    let values = match element {
        "FP32" => {
            let words = bytes.chunks_exact(4);
            let words = words.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            words.collect()
        }
        "BF16" => {
            let halves = bytes.chunks_exact(2);
            let words = halves.map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
            words.map(f32::from_bits).collect()
        }
        _ => return None,
    };
    Some(values)
}

/// The difference of an output from the saved output.
struct Difference {
    bytes: usize,
    /// Elements that the kernel must not change, but changed.
    stray: usize,
    /// Elements that are finite in only one output, or infinite with the other sign.
    kind: usize,
    error: f64,
    is_float: bool,
}

impl Difference {
    fn new(element: &str, got: &[u8], want: &[u8], before: &[u8]) -> Self {
        let bytes = got.iter().zip(want).filter(|(g, w)| g != w).count();
        let mut difference = Self {
            bytes,
            stray: 0,
            kind: 0,
            error: 0.0,
            is_float: false,
        };
        let (Some(got), Some(want), Some(before)) = (
            floats(element, got),
            floats(element, want),
            floats(element, before),
        ) else {
            return difference;
        };
        difference.is_float = true;
        let (mut off, mut all) = (0.0, 0.0);
        for ((g, w), b) in got.iter().zip(&want).zip(&before) {
            if w.to_bits() == b.to_bits() {
                difference.stray += usize::from(g.to_bits() != w.to_bits());
            } else if w.is_finite() && g.is_finite() {
                off += f64::from(g - w).powi(2);
                all += f64::from(*w).powi(2);
            } else if !(w.is_nan() && g.is_nan() || w == g) {
                difference.kind += 1;
            }
        }
        if off > 0.0 {
            difference.error = (off / all).sqrt();
        }
        difference
    }

    fn is_good(&self) -> bool {
        match self.is_float {
            true => self.stray == 0 && self.kind == 0 && self.error <= TOLERANCE,
            false => self.bytes == 0,
        }
    }
}

impl std::fmt::Display for Difference {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let Self {
            bytes,
            stray,
            kind,
            error,
            ..
        } = self;
        write!(
            f,
            "bytes={bytes} stray={stray} kind={kind} error={error:.2e}"
        )
    }
}

fn restore<'a>(
    arguments: impl IntoIterator<Item = &'a Argument>,
    buffers: &mut BTreeMap<usize, Tensor>,
) {
    for a in arguments {
        let buffer = buffers.get_mut(&a.buffer).expect("a buffer");
        buffer.data()[a.offset..a.offset + a.bytes].copy_from_slice(&a.before);
    }
}

/// Run one case. The result is whether the output is good, and a line for the results.
fn replay(device: &Device, folder: &Path, runs: usize) -> Result<(bool, String), String> {
    let arguments = arguments(folder)?;
    let mut sizes = BTreeMap::new();
    for a in &arguments {
        let size: &mut usize = sizes.entry(a.buffer).or_default();
        *size = (*size).max(a.offset + a.bytes);
    }
    let mut buffers = BTreeMap::new();
    for (buffer, size) in sizes {
        buffers.insert(buffer, Tensor::alloc(device, buffer.to_string(), size)?);
    }
    restore(&arguments, &mut buffers);
    let mut kernel = Kernel::open(device, &read(&folder.join("k.axmodel"))?)?;
    for a in &arguments {
        let part = buffers[&a.buffer].part(a.offset, a.bytes);
        match a.usage.as_str() {
            "in" => kernel.bind(false, part),
            "out" => kernel.bind(true, part),
            "memory" => {}
            other => return Err(format!("the use of {} is {other}", a.name)),
        }
    }
    let first = timed_run(&mut kernel)?;
    let (mut good, mut details) = (true, String::new());
    for a in &arguments {
        let want = folder.join(format!("want_{}.bin", a.name));
        if !want.exists() {
            continue;
        }
        let data = buffers.get_mut(&a.buffer).expect("a buffer").data();
        let got = &data[a.offset..a.offset + a.bytes];
        let want = read(&want)?;
        let difference = Difference::new(&a.element, got, &want, &a.before);
        if difference.bytes > 0 {
            let path = folder.join(format!("got_{}.bin", a.name));
            fs::write(&path, got).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        good &= difference.is_good();
        details += &format!(" {}:{difference}", a.name);
    }
    for buffer in buffers.values() {
        if !buffer.guard_is_intact() {
            good = false;
            details += &format!(" wrote after buffer {}", buffer.name);
        }
    }
    let mut times = vec![first];
    // A write to a buffer that the kernel only reads removes the program from the CPU caches, and
    // then the launch is slower.
    let is_written = |a: &Argument| {
        arguments
            .iter()
            .any(|b| b.usage == "out" && b.buffer == a.buffer)
    };
    let is_read = |a: &Argument| {
        arguments
            .iter()
            .any(|b| b.usage != "out" && b.buffer == a.buffer)
    };
    let changed = arguments.iter().filter(|&a| is_written(a) && is_read(a));
    let changed: Vec<&Argument> = changed.collect();
    for _ in 1..runs {
        restore(changed.iter().copied(), &mut buffers);
        times.push(timed_run(&mut kernel)?);
    }
    let word = if good { "ok" } else { "BAD" };
    Ok((good, format!("{word} {}{details}", Times::new(times))))
}

/// Run each case in `root`. Cases that `results` names do not run again, so after a device reset
/// the same command continues with the next case.
pub fn replay_all(device: &Device, root: &str, results: &str, runs: usize) -> Result<bool, String> {
    let mut folders: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(root).map_err(|e| format!("{root}: {e}"))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.join("k.axmodel").exists() {
            folders.push(path);
        }
    }
    folders.sort();
    let open = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(results);
    let mut file = open.map_err(|e| format!("{results}: {e}"))?;
    let known = String::from_utf8(read(results.as_ref())?).map_err(|e| e.to_string())?;
    let known: Vec<&str> = known.lines().filter_map(|l| l.split(' ').next()).collect();
    let mut bad = 0;
    for folder in &folders {
        let name = folder.file_name().expect("a name").to_string_lossy();
        if known.contains(&name.as_ref()) {
            continue;
        }
        // If the device stops, this line shows the kernel.
        writeln!(file, "{name} starts").map_err(|e| e.to_string())?;
        let (good, line) = replay(device, folder, runs).map_err(|e| format!("{name}: {e}"))?;
        bad += usize::from(!good);
        println!("{name} {line}");
        writeln!(file, "{name} {line}").map_err(|e| e.to_string())?;
    }
    println!("{} cases, {bad} bad", folders.len());
    Ok(bad == 0)
}

#[cfg(test)]
mod tests {
    use super::Difference;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn differences_have_their_kind() {
        let before = bytes(&[0.0, 7.0, 0.0, 0.0]);
        let want = bytes(&[1.0, 7.0, f32::NAN, f32::INFINITY]);
        let good = |got: &[f32]| Difference::new("FP32", &bytes(got), &want, &before).is_good();
        assert!(good(&[1.001, 7.0, -f32::NAN, f32::INFINITY]));
        assert!(!good(&[1.01, 7.0, f32::NAN, f32::INFINITY]));
        assert!(!good(&[1.0, 7.5, f32::NAN, f32::INFINITY]));
        assert!(!good(&[1.0, 7.0, 0.0, f32::INFINITY]));
        assert!(!good(&[1.0, 7.0, f32::NAN, f32::NEG_INFINITY]));
        assert!(!Difference::new("S32", &[1], &[2], &[0]).is_good());
    }
}
