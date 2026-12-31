//! Text of a module.

use super::inst::{parse_inst, parse_number, print_inst, register_range};
use super::link::{parse_link, print_link, Channel, Link};
use super::{
    Argument, Code, Core, ElementType, FixedData, Module, Program, SharedRegion, StreamCode,
};
use crate::isa::EuId;
use crate::link::GPRS;
use crate::regs::Space;
use crate::unit::UnitKind;
use std::fmt::Write;
use std::ops::Range;

/// Last word of a `.code` line whose data is not compressed.
const STORED: &str = "stored";

const VERSION: &str = "1";
const BYTES_IN_LINE: usize = 32;

fn check_name(name: &str) -> Result<&str, String> {
    let valid = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    if name.is_empty() || !name.chars().all(valid) {
        return Err(format!("incorrect name: {name:?}"));
    }
    Ok(name)
}

fn stream_name(eu: EuId, slot: usize) -> Result<String, String> {
    let kind = UnitKind::of(eu)?;
    let stream = kind.streams().get(slot);
    let (name, _) = stream.ok_or_else(|| format!("{kind:?} has no stream {slot}"))?;
    Ok(format!("{}.{name}", eu.name()))
}

fn parse_stream_name(text: &str) -> Result<(EuId, usize), String> {
    let (unit, name) = text
        .split_once('.')
        .ok_or_else(|| format!("expected unit.stream, not {text}"))?;
    let eu = EuId::parse(unit)?;
    let streams = UnitKind::of(eu)?.streams();
    let slot = streams.iter().position(|(n, _)| *n == name);
    Ok((
        eu,
        slot.ok_or_else(|| format!("{unit} has no stream {name}"))?,
    ))
}

pub fn print(module: &Module) -> Result<String, String> {
    let mut out = String::new();
    let mut line = |text: String| {
        out.push_str(&text);
        out.push('\n');
    };
    line(format!(".axasm {VERSION}"));
    line(format!(".kernel {}", check_name(&module.name)?));
    line(format!(
        ".ocm {:#x}, {:#x}",
        module.ocm.start, module.ocm.end
    ));
    for (directive, arguments) in [(".input", &module.inputs), (".output", &module.outputs)] {
        for argument in arguments {
            let name = check_name(&argument.name)?;
            let mut text = format!("{directive} {name}, {}", argument.element.name());
            for size in &argument.shape {
                write!(text, ", {size}").expect("write to a string");
            }
            line(text);
        }
    }
    for region in &module.shared {
        let name = check_name(&region.name)?;
        line(format!(
            ".shared {name}, {:#x}, {}",
            region.bytes, region.kind
        ));
    }
    for bytes in module.constants.chunks(BYTES_IN_LINE) {
        line(format!(".constants {}", print_bytes(bytes)));
    }
    for fixed in &module.fixed {
        let name = check_name(&fixed.name)?;
        for bytes in fixed.bytes.chunks(BYTES_IN_LINE) {
            line(format!(".fixed {name}, {}", print_bytes(bytes)));
        }
    }
    if let Some(names) = &module.pointers {
        line(format!(".pointers {}", names.join(", ")));
    }
    for core in &module.cores {
        line("\n.core".into());
        for code in &core.code {
            let mut text = format!("\n.code {}", check_name(&code.name)?);
            for address in &code.ocm {
                write!(text, ", {address:#x}").expect("write to a string");
            }
            if code.stored {
                text.push_str(", ");
                text.push_str(STORED);
            }
            line(text);
            for stream in &code.streams {
                let label = check_name(&stream.label)?;
                let name = stream_name(stream.eu, stream.slot)?;
                line(format!(".stream {label}, {name}"));
                let space = Space::of_stream(stream.kind()?, stream.slot)?;
                for inst in &stream.insts {
                    let text = print_inst(space, &(*inst).into());
                    line(format!(
                        "    {}",
                        text.map_err(|e| format!("{label}: {e}"))?
                    ));
                }
            }
        }
        for program in &core.programs {
            line(format!("\n.program {}", program.vnpu));
            for statement in &program.statements {
                if let Some(label) = &statement.label {
                    line(format!("{}:", check_name(label)?));
                }
                line(format!("    {}", print_inst(Space::Dispatcher, statement)?));
            }
        }
    }
    if let Some(link) = &module.link {
        line(format!("\n.link r{}", link.sync_base));
        for channel in &link.channels {
            line(format!("\n.channel {}", channel.id));
            for statement in &channel.insts {
                line(format!("    {}", print_link(statement)));
            }
        }
    }
    Ok(out)
}

fn print_bytes(bytes: &[u8]) -> String {
    let hex: Vec<String> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    hex.join(" ")
}

fn parse_bytes(hex: &str) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    for byte in hex.split(' ') {
        let value = u8::from_str_radix(byte, 16)
            .ok()
            .filter(|_| byte.len() == 2);
        bytes.push(value.ok_or_else(|| format!("not a hexadecimal byte: {byte}"))?);
    }
    Ok(bytes)
}

/// Declarations before the first core.
#[derive(Default)]
struct Header {
    version: bool,
    name: Option<String>,
    ocm: Option<Range<u32>>,
    inputs: Vec<Argument>,
    outputs: Vec<Argument>,
    shared: Vec<SharedRegion>,
    constants: Vec<u8>,
    fixed: Vec<FixedData>,
    pointers: Option<Vec<String>>,
}

fn set_once<T>(slot: &mut Option<T>, value: T) -> Result<(), String> {
    match slot.replace(value) {
        Some(_) => Err("this directive can occur only once".into()),
        None => Ok(()),
    }
}

fn argument(operands: &[&str]) -> Result<Argument, String> {
    let [name, element, shape @ ..] = operands else {
        return Err("expected a name, a type and a shape".into());
    };
    let types = ElementType::ALL.iter();
    let element = types.copied().find(|e| e.name() == *element);
    let shape: Result<Vec<u32>, String> = shape.iter().map(|n| parse_number(n)).collect();
    let shape = shape?;
    if shape.is_empty() || shape.contains(&0) {
        return Err("a shape needs one size or more, and no size can be 0".into());
    }
    Ok(Argument {
        name: check_name(name)?.into(),
        element: element.ok_or("unknown element type")?,
        shape,
    })
}

impl Header {
    fn directive(&mut self, name: &str, rest: &str) -> Result<(), String> {
        let operands: Vec<&str> = rest.split(',').map(str::trim).collect();
        match (name, operands.as_slice()) {
            (".kernel", [name]) => set_once(&mut self.name, check_name(name)?.into()),
            (".ocm", [start, end]) => {
                let range = parse_number(start)?..parse_number(end)?;
                if range.is_empty() {
                    return Err("the OCM range is empty".into());
                }
                set_once(&mut self.ocm, range)
            }
            (".input", operands) => {
                self.inputs.push(argument(operands)?);
                Ok(())
            }
            (".output", operands) => {
                self.outputs.push(argument(operands)?);
                Ok(())
            }
            (".shared", [name, bytes, kind]) => {
                self.shared.push(SharedRegion {
                    name: check_name(name)?.into(),
                    bytes: parse_number(bytes)?.into(),
                    kind: u8::try_from(parse_number(kind)?).map_err(|_| "kind is too large")?,
                });
                Ok(())
            }
            (".constants", [hex]) => {
                self.constants.extend(parse_bytes(hex)?);
                Ok(())
            }
            (".fixed", [name, hex]) => {
                let bytes = parse_bytes(hex)?;
                match self.fixed.last_mut().filter(|f| f.name == *name) {
                    Some(fixed) => fixed.bytes.extend(bytes),
                    None => self.fixed.push(FixedData {
                        name: check_name(name)?.into(),
                        bytes,
                    }),
                }
                Ok(())
            }
            (".pointers", names) => {
                let names: Result<Vec<String>, String> =
                    names.iter().map(|n| Ok(check_name(n)?.into())).collect();
                set_once(&mut self.pointers, names?)
            }
            _ => Err(format!("incorrect directive: {name} {rest}")),
        }
    }

    fn module(self, cores: Vec<Core>, link: Option<Link>) -> Result<Module, String> {
        Ok(Module {
            name: self.name.ok_or(".kernel is missing")?,
            ocm: self.ocm.ok_or(".ocm is missing")?,
            inputs: self.inputs,
            outputs: self.outputs,
            shared: self.shared,
            constants: self.constants,
            fixed: self.fixed,
            pointers: self.pointers,
            cores,
            link,
        })
    }
}

/// Where the instructions of the next lines go.
enum Section {
    Header,
    Core,
    Code,
    Stream(Space),
    Program,
    Link,
    Channel,
}

struct Parser {
    /// Label for the next statement of a program.
    label: Option<String>,
    header: Header,
    cores: Vec<Core>,
    link: Option<Link>,
    section: Section,
}

impl Parser {
    fn core(&mut self) -> Result<&mut Core, String> {
        self.cores
            .last_mut()
            .ok_or_else(|| "expected .core first".into())
    }

    fn directive(&mut self, name: &str, rest: &str) -> Result<(), String> {
        let operands: Vec<&str> = rest.split(',').map(str::trim).collect();
        match (name, operands.as_slice()) {
            (".axasm", [version]) => {
                if *version != VERSION || self.header.version {
                    return Err(format!("expected one .axasm {VERSION}"));
                }
                self.header.version = true;
            }
            _ if !self.header.version => return Err(format!("expected .axasm {VERSION} first")),
            (".core", [""]) => {
                self.cores.push(Core::default());
                self.section = Section::Core;
            }
            (".code", [name, ocm @ ..]) if !ocm.is_empty() => {
                let (ocm, stored) = match ocm {
                    [ocm @ .., last] if *last == STORED => (ocm, true),
                    _ => (ocm, false),
                };
                let ocm: Result<Vec<u32>, String> = ocm.iter().map(|n| parse_number(n)).collect();
                let code = Code {
                    name: check_name(name)?.into(),
                    ocm: ocm?,
                    stored,
                    streams: Vec::new(),
                };
                let core = self.core()?;
                if core.code.iter().any(|c| c.name == code.name) {
                    return Err(format!("{name} occurs more than once"));
                }
                core.code.push(code);
                self.section = Section::Code;
            }
            (".stream", [label, stream]) => {
                if !matches!(self.section, Section::Code | Section::Stream(_)) {
                    return Err("expected .code first".into());
                }
                let (eu, slot) = parse_stream_name(stream)?;
                let label: String = check_name(label)?.into();
                let core = self.core()?;
                let mut streams = core.code.iter().flat_map(|c| &c.streams);
                if streams.any(|s| s.label == label) {
                    return Err(format!("{label} occurs more than once"));
                }
                let code = core.code.last_mut().ok_or("expected .code first")?;
                code.streams.push(StreamCode {
                    label,
                    eu,
                    slot,
                    insts: Vec::new(),
                });
                self.section = Section::Stream(Space::of_stream(UnitKind::of(eu)?, slot)?);
            }
            (".program", [vnpu]) => {
                let vnpu = u8::try_from(parse_number(vnpu)?).map_err(|_| "number is too large")?;
                let core = self.core()?;
                if core.programs.iter().any(|p| p.vnpu == vnpu) {
                    return Err(format!("program {vnpu} occurs more than once"));
                }
                core.programs.push(Program {
                    vnpu,
                    statements: Vec::new(),
                });
                self.section = Section::Program;
            }
            (".link", [base]) => {
                let (sync_base, _) = register_range(base, GPRS, 0)?;
                let link = Link {
                    sync_base,
                    channels: Vec::new(),
                };
                set_once(&mut self.link, link)?;
                self.section = Section::Link;
            }
            (".channel", [id]) if matches!(self.section, Section::Link | Section::Channel) => {
                let id = u8::try_from(parse_number(id)?).map_err(|_| "number is too large")?;
                let link = self.link.as_mut().ok_or("expected .link first")?;
                if link.channels.iter().any(|c| c.id == id) {
                    return Err(format!("channel {id} occurs more than once"));
                }
                link.channels.push(Channel {
                    id,
                    insts: Vec::new(),
                });
                self.section = Section::Channel;
            }
            _ if matches!(self.section, Section::Header) => self.header.directive(name, rest)?,
            _ => return Err(format!("incorrect directive: {name} {rest}")),
        }
        Ok(())
    }

    fn line(&mut self, line: &str) -> Result<(), String> {
        if line.starts_with('.') {
            if let Some(label) = &self.label {
                return Err(format!("no instruction comes after the label {label}"));
            }
            let (name, rest) = line.split_once(' ').unwrap_or((line, ""));
            return self.directive(name, rest.trim());
        }
        match self.section {
            Section::Stream(space) => {
                let statement = parse_inst(space, line)?;
                if statement.symbol.is_some() {
                    return Err("only a program can use symbols".into());
                }
                let code = self.core()?.code.last_mut();
                let stream = code.and_then(|c| c.streams.last_mut());
                let stream = stream.ok_or("expected .stream first")?;
                stream.insts.push(statement.inst);
            }
            Section::Program => {
                if let Some(label) = line.strip_suffix(':') {
                    return set_once(&mut self.label, check_name(label)?.into())
                        .map_err(|_| "an instruction can have only one label".into());
                }
                let mut statement = parse_inst(Space::Dispatcher, line)?;
                statement.label = self.label.take();
                let program = self.core()?.programs.last_mut();
                let program = program.ok_or("expected .program first")?;
                program.statements.push(statement);
            }
            Section::Channel => {
                let channel = self.link.as_mut().and_then(|l| l.channels.last_mut());
                let channel = channel.ok_or("expected .channel first")?;
                channel.insts.push(parse_link(line)?);
            }
            _ => return Err("an instruction must be in a .stream, .program or .channel".into()),
        }
        Ok(())
    }
}

pub fn parse(text: &str) -> Result<Module, String> {
    let mut parser = Parser {
        label: None,
        header: Header::default(),
        cores: Vec::new(),
        link: None,
        section: Section::Header,
    };
    for (index, line) in text.lines().enumerate() {
        let code = line.split_once(';').map_or(line, |(code, _)| code).trim();
        if !code.is_empty() {
            parser
                .line(code)
                .map_err(|e| format!("line {}: {e}", index + 1))?;
        }
    }
    if let Some(label) = parser.label {
        return Err(format!("no instruction comes after the label {label}"));
    }
    parser.header.module(parser.cores, parser.link)
}
