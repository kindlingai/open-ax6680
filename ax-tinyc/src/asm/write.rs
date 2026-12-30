//! Assembles a module to an `.axmodel`.

use super::container::{self, CoreCode, LinkCode, ProgramSpan, CORE_SHARED_MEMORY};
use super::{link, Code, Copy, Core, Link, Module, Statement, Symbol, LINE_BYTES};
use crate::axmodel::{compressed_crc, crc32_mpeg2, extend_history};
use crate::isa::{Decoded, Inst};
use crate::lz;
use crate::regs::dispatcher;
use std::collections::BTreeMap;

struct Packed {
    raw: Vec<u8>,
    data: Vec<u8>,
    source: usize,
}

struct Layout<'a> {
    core: &'a Core,
    /// Compressed code by section name.
    packed: BTreeMap<&'a str, Packed>,
}

fn microcode(code: &Code) -> Result<Vec<u8>, String> {
    if code
        .ocm
        .iter()
        .any(|&at| !(at as usize).is_multiple_of(LINE_BYTES))
    {
        return Err(format!(
            "{} is not at a multiple of {LINE_BYTES}",
            code.name
        ));
    }
    let mut raw = Vec::new();
    for stream in &code.streams {
        if stream.insts.is_empty() {
            return Err(format!("{} has no instructions", stream.label));
        }
        for inst in &stream.insts {
            raw.extend(inst.to_le_bytes());
        }
        raw.resize(raw.len().next_multiple_of(LINE_BYTES), 0);
    }
    if raw.is_empty() {
        return Err(format!("{} has no streams", code.name));
    }
    Ok(raw)
}

fn immediate(value: usize, what: &str) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| format!("{what} does not fit in 32 bits"))
}

/// Names of the sections that a program copies, in the order of the copies.
fn copies(statements: &[Statement]) -> Result<Vec<&str>, String> {
    let mut source = None;
    let mut names = Vec::new();
    for statement in statements {
        let Decoded::Ldi { eu: 0, addr, .. } = statement.inst.decode()? else {
            continue;
        };
        if let (dispatcher::IDMA_SRC, Some(Symbol::Source(name))) = (addr, &statement.symbol) {
            source = Some(name.as_str());
        }
        if addr == dispatcher::IDMA_START {
            names.push(source.ok_or("a copy starts before source() gives its code")?);
        }
    }
    Ok(names)
}

fn has_jumps(statements: &[Statement]) -> Result<bool, String> {
    for statement in statements {
        if let Decoded::Jump { .. } | Decoded::BranchZ { .. } = statement.inst.decode()? {
            return Ok(true);
        }
    }
    Ok(false)
}

impl<'a> Layout<'a> {
    /// Compress each section. A section can refer to those that its program copies before it,
    /// if there is only one order of the copies.
    fn new(core: &'a Core) -> Result<Self, String> {
        let mut data = BTreeMap::new();
        for program in &core.programs {
            let mut history = Vec::new();
            let names = copies(&program.statements)?;
            let jumps = has_jumps(&program.statements)?;
            let mut done = Vec::new();
            for &name in &names {
                if done.contains(&name) {
                    continue;
                }
                done.push(name);
                let code = core.code.iter().find(|c| c.name == name);
                let code = code.ok_or_else(|| format!("no .code has the name {name}"))?;
                let raw = microcode(code)?;
                let one_copy = names.iter().filter(|n| **n == name).count() == 1;
                let known: &[u8] = if one_copy && !jumps { &history } else { &[] };
                let packed = if code.stored {
                    lz::store(&raw)
                } else {
                    lz::compress(&raw, known)
                };
                extend_history(&mut history, &raw);
                if data.insert(name, (raw, packed)).is_some() {
                    return Err(format!("two programs copy {name}"));
                }
            }
        }
        let mut packed = BTreeMap::new();
        let mut source = 0usize;
        for code in &core.code {
            let name = code.name.as_str();
            let section = data.remove(name);
            let (raw, data) = section.ok_or_else(|| format!("no program copies {name}"))?;
            let end = source + data.len();
            packed.insert(name, Packed { raw, data, source });
            source = end.next_multiple_of(8);
        }
        Ok(Self { core, packed })
    }

    fn packed(&self, name: &str) -> Result<&Packed, String> {
        let section = self.packed.get(name);
        section.ok_or_else(|| format!("no .code has the name {name}"))
    }

    /// The section of a stream, then its position in the section and its length in FIFO lines.
    fn stream(&self, label: &str) -> Result<(&Code, usize, usize), String> {
        for code in &self.core.code {
            let mut line = 0;
            for stream in &code.streams {
                if stream.label == label {
                    return Ok((code, line, stream.lines()));
                }
                line += stream.lines();
            }
        }
        Err(format!("no .stream has the name {label}"))
    }

    fn value(&self, symbol: &Symbol) -> Result<u32, String> {
        match symbol {
            Symbol::Source(name) => immediate(self.packed(name)?.source, name),
            Symbol::PackedLenM1(name) => immediate(self.packed(name)?.data.len() - 1, name),
            Symbol::RawLenM1(name) => immediate(self.packed(name)?.raw.len() - 1, name),
            Symbol::PackedCrc(name) => Ok(compressed_crc(&self.packed(name)?.data)),
            Symbol::RawCrc(name) => Ok(crc32_mpeg2(&self.packed(name)?.raw)),
            Symbol::Ocm(Copy { name, place }) => {
                let code = self.core.code.iter().find(|c| c.name == *name);
                address(
                    code.ok_or_else(|| format!("no .code has the name {name}"))?,
                    *place,
                )
            }
            Symbol::Line(Copy { name, place }) => {
                let (code, line, _) = self.stream(name)?;
                immediate(address(code, *place)? as usize / LINE_BYTES + line, name)
            }
            Symbol::LinesM1(label) => immediate(self.stream(label)?.2 - 1, label),
            Symbol::Offset(label) => Err(format!("this instruction cannot use offset({label})")),
        }
    }

    fn resolve(&self, statements: &[Statement], at: usize) -> Result<Inst, String> {
        const IMMEDIATE: u32 = 32;
        let statement = &statements[at];
        let value = match (&statement.symbol, statement.inst.decode()?) {
            (None, _) => return Ok(statement.inst),
            (Some(Symbol::Offset(label)), Decoded::Jump { inc_dec, .. }) => {
                distance(statements, at, label, inc_dec)?
            }
            (Some(Symbol::Offset(label)), Decoded::BranchZ { .. }) => {
                distance(statements, at, label, true)?
            }
            (Some(symbol), _) => self.value(symbol)?,
        };
        let low = statement.inst.0 & u64::from(u32::MAX);
        Ok(Inst(low | u64::from(value) << IMMEDIATE))
    }
}

fn address(code: &Code, place: usize) -> Result<u32, String> {
    let address = code.ocm.get(place);
    address
        .copied()
        .ok_or_else(|| format!("{} has no address {place}", code.name))
}

/// Instructions from `at` to a label, in the direction of the jump.
fn distance(
    statements: &[Statement],
    at: usize,
    label: &str,
    forward: bool,
) -> Result<u32, String> {
    let mut targets = Vec::new();
    for (target, statement) in statements.iter().enumerate() {
        if statement.label.as_deref() == Some(label) {
            targets.push(target);
        }
    }
    let [target] = targets[..] else {
        return Err(format!("the label {label} occurs {} times", targets.len()));
    };
    let distance = if forward {
        target.checked_sub(at)
    } else {
        at.checked_sub(target)
    };
    let distance = distance.ok_or_else(|| format!("{label} is in the other direction"))?;
    immediate(distance, label)
}

fn assemble_core(core: &Core) -> Result<CoreCode, String> {
    let layout = Layout::new(core)?;
    let mut bytes = Vec::new();
    for code in &core.code {
        let packed = layout.packed(&code.name)?;
        bytes.resize(packed.source, 0);
        bytes.extend(&packed.data);
    }
    bytes.resize(bytes.len().next_multiple_of(LINE_BYTES), 0);
    // The driver rejects a core with fewer programs.
    if core.programs.len() < 2 {
        return Err("a core needs two programs".into());
    }
    let mut programs = Vec::new();
    for program in &core.programs {
        let ends = program.statements.iter().filter(|s| s.inst == Inst::exit());
        if ends.count() != 1 {
            return Err(format!("program {} needs one exit", program.vnpu));
        }
        bytes.resize(bytes.len().next_multiple_of(LINE_BYTES), 0);
        let offset = bytes.len();
        for at in 0..program.statements.len() {
            let inst = layout.resolve(&program.statements, at)?;
            bytes.extend(inst.to_le_bytes());
        }
        programs.push(ProgramSpan {
            vnpu: program.vnpu,
            offset: immediate(offset, "a program offset")?,
            bytes: immediate(bytes.len() - offset, "a program")?,
        });
    }
    programs.sort_by_key(|p| p.vnpu);
    let mut words = Vec::new();
    for word in bytes.chunks_exact(8) {
        words.push(u64::from_le_bytes(word.try_into().expect("8 bytes")));
    }
    Ok(CoreCode { words, programs })
}

fn assemble_link(module: &Module, link: &Link) -> Result<LinkCode, String> {
    if !module.shared.iter().any(|r| r.name == CORE_SHARED_MEMORY) {
        return Err(format!(
            "NeuLink needs the shared region {CORE_SHARED_MEMORY}"
        ));
    }
    link::assemble(link)
}

/// An order of the pointers must have the same names as the usual order.
fn check_pointers(module: &Module) -> Result<(), String> {
    let mut names = container::pointer_names(module);
    let mut usual = container::usual_pointer_names(module);
    names.sort_unstable();
    usual.sort_unstable();
    if names != usual {
        return Err(format!("the pointers are {names:?}, not {usual:?}"));
    }
    let end = size_of::<u64>() * names.len();
    for code in module.cores.iter().flat_map(|core| &core.code) {
        if let Some(&start) = code.ocm.iter().find(|&&start| (start as usize) < end) {
            let name = &code.name;
            return Err(format!(
                "{name} is at {start:#x}, but the DRAM pointers use {end:#x} bytes"
            ));
        }
    }
    Ok(())
}

pub fn write_axmodel(module: &Module) -> Result<Vec<u8>, String> {
    let mut cores = Vec::new();
    for (index, core) in module.cores.iter().enumerate() {
        cores.push(assemble_core(core).map_err(|e| format!("core {index}: {e}"))?);
    }
    if cores.is_empty() {
        return Err("the kernel has no cores".into());
    }
    check_pointers(module)?;
    let link = module.link.as_ref().map(|link| assemble_link(module, link));
    let link = link.transpose()?;
    Ok(container::axmodel(module, &cores, link.as_ref()))
}
