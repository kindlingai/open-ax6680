//! Disassembles an `.axmodel` to a module.

use super::container::{usual_pointer_names, CORE_SHARED_MEMORY, NEU_TENSOR, PARAMS};
use super::flow::{jump_target, resident_chunks, Flow};
use super::link::{Channel, Link};
use super::{
    Argument, Code, Copy, Core, ElementType, FixedData, Module, Program, SharedRegion, Statement,
    StreamCode, Symbol, LINE_BYTES, LINE_INSTS,
};
use crate::axmodel::{
    fb_field, fb_follow, fb_tables, fb_u32, find_dot_neu_span, has_link_programs, read_varint,
    skip_pb_field, Chunk, LINK_FIELD,
};
use crate::isa::{AddType, Decoded, EuId, Inst};
use crate::link::LinkInst;
use crate::regs::{dispatcher, unit};
use crate::unit::UnitKind;
use std::collections::{BTreeMap, BTreeSet};

enum Value<'a> {
    Number(u64),
    Bytes(&'a [u8]),
}

/// Fields of a protobuf message that are numbers or byte strings.
fn message(buf: &[u8]) -> Result<Vec<(u64, Value<'_>)>, String> {
    let mut fields = Vec::new();
    let mut at = 0;
    while at < buf.len() {
        let (tag, next) = read_varint(buf, at, buf.len())?;
        let end = skip_pb_field(buf, tag & 7, next, buf.len())?;
        let (number, start) = match tag & 7 {
            0 | 2 => read_varint(buf, next, buf.len())?,
            other => return Err(format!("unexpected protobuf wire type {other}")),
        };
        let value = match tag & 7 {
            0 => Value::Number(number),
            _ => Value::Bytes(&buf[start..end]),
        };
        fields.push((tag >> 3, value));
        at = end;
    }
    Ok(fields)
}

fn bytes_field<'a>(buf: &'a [u8], number: u64) -> Result<Vec<&'a [u8]>, String> {
    let mut found = Vec::new();
    for (n, value) in message(buf)? {
        if let (true, Value::Bytes(bytes)) = (n == number, value) {
            found.push(bytes);
        }
    }
    Ok(found)
}

fn only<T>(mut items: Vec<T>, what: &str) -> Result<T, String> {
    match (items.pop(), items.len()) {
        (Some(item), 0) => Ok(item),
        _ => Err(format!("expected one {what}")),
    }
}

fn number_field(buf: &[u8], number: u64) -> Result<u64, String> {
    let mut found = Vec::new();
    for (n, value) in message(buf)? {
        if let (true, Value::Number(value)) = (n == number, value) {
            found.push(value);
        }
    }
    only(found, "number")
}

fn string(bytes: &[u8]) -> Result<String, String> {
    String::from_utf8(bytes.to_vec()).map_err(|_| "a name is not UTF-8".into())
}

/// A `ValueInfoProto`: a name, an element type and a shape.
fn argument(info: &[u8]) -> Result<Argument, String> {
    let name = string(only(bytes_field(info, 1)?, "argument name")?)?;
    let kind = only(bytes_field(info, 2)?, "argument type")?;
    let tensor = only(bytes_field(kind, 1)?, "tensor type")?;
    let onnx = number_field(tensor, 1)?;
    let element = ElementType::ALL.iter().find(|e| e.onnx() == onnx);
    let mut shape = Vec::new();
    for size in bytes_field(only(bytes_field(tensor, 2)?, "shape")?, 1)? {
        let size = number_field(size, 1)?;
        shape.push(u32::try_from(size).map_err(|_| format!("{name} has a size of {size}"))?);
    }
    Ok(Argument {
        element: *element.ok_or_else(|| format!("{name} has unknown element type {onnx}"))?,
        name,
        shape,
    })
}

pub(super) fn fb_string(fb: &[u8], table: usize, field: usize) -> Result<String, String> {
    string(fb_bytes(fb, table, field)?)
}

pub(super) fn fb_bytes(fb: &[u8], table: usize, field: usize) -> Result<&[u8], String> {
    let at = fb_follow(fb, table, field)?;
    let len = fb_u32(fb, at)? as usize;
    fb.get(at + 4..at + 4 + len)
        .ok_or_else(|| "a FlatBuffer vector is out of bounds".into())
}

/// Number in a field that a table does not store when it is 0.
pub(super) fn fb_number(fb: &[u8], table: usize, field: usize, size: usize) -> Result<u64, String> {
    let Some(at) = fb_field(fb, table, field)? else {
        return Ok(0);
    };
    let bytes = fb
        .get(at..at + size)
        .ok_or("a FlatBuffer number is out of bounds")?;
    Ok(bytes.iter().rev().fold(0, |n, b| n << 8 | u64::from(*b)))
}

fn fb_number32(fb: &[u8], table: usize, field: usize) -> Result<u32, String> {
    Ok(fb_number(fb, table, field, 4)? as u32)
}

/// Code of one core during disassembly.
#[derive(Default)]
struct CoreReader {
    core: Core,
    /// Streams of each unit and slot until now, to make their labels.
    labels: BTreeMap<(u8, usize), usize>,
}

/// Where a program wrote the registers of one FIFO.
#[derive(Clone, Copy, Default)]
struct Fifo {
    address: Option<usize>,
    lines: Option<usize>,
}

/// A stream in a section: byte offset, FIFO lines, and its code.
struct Found {
    offset: usize,
    lines: usize,
    code: StreamCode,
}

/// Compressed code that a program copies to one or more addresses.
struct Section {
    source: usize,
    name: String,
    raw: Vec<u8>,
    stored: bool,
    ocm: Vec<u32>,
    streams: Vec<Found>,
}

fn decode(bytes: &[u8]) -> Vec<Inst> {
    let mut insts = Vec::new();
    for word in bytes.chunks_exact(8) {
        insts.push(Inst(u64::from_le_bytes(word.try_into().expect("8 bytes"))));
    }
    insts
}

fn set_symbol(statement: &mut Statement, symbol: Symbol) -> Result<(), String> {
    if statement.symbol.as_ref().is_some_and(|s| *s != symbol) {
        return Err(format!(
            "one instruction gives {symbol:?} and another value"
        ));
    }
    statement.inst = Inst(statement.inst.0 & u64::from(u32::MAX));
    statement.symbol = Some(symbol);
    Ok(())
}

impl CoreReader {
    fn label(&mut self, eu: EuId, slot: usize) -> Result<String, String> {
        let streams = UnitKind::of(eu)?.streams();
        let (name, _) = streams
            .get(slot)
            .ok_or_else(|| format!("{} has no stream {slot}", eu.name()))?;
        let count = self.labels.entry((eu as u8, slot)).or_default();
        *count += 1;
        Ok(format!("{}.{name}.{count}", eu.name()))
    }

    /// Group the copies of a program by their source. Also gives the section of each copy.
    fn sections(&self, chunks: &[Chunk]) -> Result<(Vec<Section>, Vec<usize>), String> {
        let mut sections: Vec<Section> = Vec::new();
        let mut of_chunk = Vec::new();
        for chunk in chunks {
            let known = sections.iter().position(|s| s.source == chunk.src);
            let index = known.unwrap_or(sections.len());
            let name = format!("code{}", self.core.code.len() + index);
            if !chunk.crc_ok {
                return Err(format!("{name} has an incorrect CRC"));
            }
            if known.is_none() {
                sections.push(Section {
                    source: chunk.src,
                    name,
                    raw: chunk.raw.clone(),
                    stored: chunk.stored,
                    ocm: Vec::new(),
                    streams: Vec::new(),
                });
            }
            let section = &mut sections[index];
            if section.raw != chunk.raw {
                return Err(format!("the copies of {} are different", section.name));
            }
            let at = u32::try_from(chunk.dst).map_err(|_| "incorrect OCM address")?;
            if !section.ocm.contains(&at) {
                section.ocm.push(at);
            }
            of_chunk.push(index);
        }
        Ok((sections, of_chunk))
    }

    fn program(
        &mut self,
        vnpu: u8,
        insts: &[Inst],
        flow: &Flow,
        resident: &[BTreeSet<usize>],
    ) -> Result<(), String> {
        let Flow {
            decoded, chunks, ..
        } = flow;
        let (mut sections, of_chunk) = self.sections(chunks)?;
        let mut statements: Vec<Statement> = insts.iter().map(|&i| i.into()).collect();
        name_targets(&mut statements, decoded)?;

        let mut idma = BTreeMap::new();
        let mut gprs = BTreeMap::new();
        let mut fifos: BTreeMap<(u8, u8), Fifo> = BTreeMap::new();
        let mut copies = of_chunk.iter().zip(chunks);
        for (at, inst) in decoded.iter().enumerate() {
            match *inst {
                Decoded::Ldi { eu: 0, addr, .. } => {
                    idma.insert(addr, at);
                    if addr == dispatcher::IDMA_START {
                        let (&section, chunk) = copies.next().ok_or("a copy has no code")?;
                        name_copy(&mut statements, &idma, &sections[section], chunk)?;
                    }
                }
                Decoded::Add { kind, gpr_x, .. } => {
                    gprs.insert(gpr_x, (kind == AddType::SetGprAndImm as u8).then_some(at));
                }
                Decoded::Mv {
                    eu,
                    gpr_start,
                    addr,
                    count_m1: 0,
                    ..
                } if is_fifo(addr) == Some(0) => {
                    let set = gprs.get(&gpr_start).copied().flatten();
                    fifos.entry((eu, addr)).or_default().address = set;
                }
                Decoded::Ldi { eu, addr, .. } if is_fifo(addr) == Some(1) => {
                    fifos.entry((eu, addr - 1)).or_default().lines = Some(at);
                }
                Decoded::Ldi { eu, addr, value } if addr == unit::DOORBELL => {
                    for slot in (0..32usize).filter(|s| value & (1 << s) != 0) {
                        let key = (eu, unit::FIFO0_ADDRESS + 3 * slot as u8);
                        let fifo = fifos.get(&key).copied().unwrap_or_default();
                        let (Some(address), Some(lines)) = (fifo.address, fifo.lines) else {
                            return Err(format!("instruction {at} starts an unknown stream"));
                        };
                        let start = insts[address].0 as usize >> 32;
                        let count = (insts[lines].0 as usize >> 32) + 1;
                        let range = start * LINE_BYTES..(start + count) * LINE_BYTES;
                        let mut found = Vec::new();
                        for &index in &resident[at] {
                            let chunk = &chunks[index];
                            let end = chunk.dst + chunk.raw.len();
                            if chunk.dst <= range.start && range.end <= end {
                                found.push((of_chunk[index], chunk.dst));
                            }
                        }
                        found.sort_unstable();
                        found.dedup();
                        let [(index, base)] = found[..] else {
                            let count = found.len();
                            return Err(format!("instruction {at}: {count} sections can hold it"));
                        };
                        let section = &mut sections[index];
                        let place = section.ocm.iter().position(|&o| o as usize == base);
                        let place = place.ok_or("a copy has no address")?;
                        let offset = range.start - base;
                        let eu = EuId::from_index(eu)?;
                        let label = self.stream(section, (eu, slot), offset, count)?;
                        let line = Copy {
                            name: label.clone(),
                            place,
                        };
                        set_symbol(&mut statements[address], Symbol::Line(line))?;
                        set_symbol(&mut statements[lines], Symbol::LinesM1(label))?;
                    }
                }
                _ => {}
            }
        }
        for section in sections {
            let streams = in_order(section.streams, section.raw.len());
            self.core.code.push(Code {
                streams: streams.map_err(|e| format!("{}: {e}", section.name))?,
                name: section.name,
                ocm: section.ocm,
                stored: section.stored,
            });
        }
        self.core.programs.push(Program { vnpu, statements });
        Ok(())
    }

    /// Label of a stream that a program starts. A loop can start a stream many times.
    fn stream(
        &mut self,
        section: &mut Section,
        (eu, slot): (EuId, usize),
        offset: usize,
        lines: usize,
    ) -> Result<String, String> {
        for known in &section.streams {
            let same_unit = known.code.eu == eu && known.code.slot == slot;
            if same_unit && known.offset == offset && known.lines == lines {
                return Ok(known.code.label.clone());
            }
        }
        let label = self.label(eu, slot)?;
        let bytes = &section.raw[offset..offset + lines * LINE_BYTES];
        section.streams.push(Found {
            offset,
            lines,
            code: StreamCode {
                label: label.clone(),
                eu,
                slot,
                insts: without_padding(decode(bytes)),
            },
        });
        Ok(label)
    }
}

/// Give a label to each jump target, in the order of the program.
fn name_targets(statements: &mut [Statement], decoded: &[Decoded]) -> Result<(), String> {
    let mut targets = BTreeMap::new();
    for (at, inst) in decoded.iter().enumerate() {
        if let Some(target) = jump_target(at, inst)? {
            targets.entry(target).or_insert_with(Vec::new).push(at);
        }
    }
    for (index, (target, jumps)) in targets.into_iter().enumerate() {
        let label = format!("L{}", index + 1);
        for at in jumps {
            set_symbol(&mut statements[at], Symbol::Offset(label.clone()))?;
        }
        statements[target].label = Some(label);
    }
    Ok(())
}

/// 0 for the address register of a FIFO, 1 for its length.
fn is_fifo(addr: u8) -> Option<u8> {
    (unit::FIFO0_ADDRESS..=unit::FIFO5_LINES_M1)
        .contains(&addr)
        .then(|| (addr - unit::FIFO0_ADDRESS) % 3)
}

/// Remove the `nop` instructions that the assembler adds again.
fn without_padding(mut insts: Vec<Inst>) -> Vec<Inst> {
    for _ in 1..LINE_INSTS {
        if insts.last() == Some(&Inst::nop()) {
            insts.pop();
        }
    }
    insts
}

/// The streams must fill the section, because text has no other place for its bytes.
fn in_order(mut found: Vec<Found>, bytes: usize) -> Result<Vec<StreamCode>, String> {
    found.sort_by_key(|f| f.offset);
    let mut streams = Vec::new();
    let mut end = 0;
    for stream in found {
        if stream.offset != end {
            return Err(format!("no stream uses the bytes at {end:#x}"));
        }
        end += stream.lines * LINE_BYTES;
        streams.push(stream.code);
    }
    if end != bytes {
        return Err(format!("no stream uses the bytes at {end:#x}"));
    }
    Ok(streams)
}

fn name_copy(
    statements: &mut [Statement],
    registers: &BTreeMap<u8, usize>,
    section: &Section,
    chunk: &Chunk,
) -> Result<(), String> {
    let name = section.name.as_str();
    let place = section.ocm.iter().position(|&o| o as usize == chunk.dst);
    let copy = Copy {
        name: name.into(),
        place: place.ok_or("a copy has no address")?,
    };
    for (addr, symbol) in [
        (dispatcher::IDMA_SRC, Symbol::Source(name.into())),
        (dispatcher::IDMA_DST, Symbol::Ocm(copy)),
        (
            dispatcher::IDMA_PACKED_LEN_M1,
            Symbol::PackedLenM1(name.into()),
        ),
        (dispatcher::IDMA_RAW_LEN_M1, Symbol::RawLenM1(name.into())),
        (dispatcher::IDMA_PACKED_CRC, Symbol::PackedCrc(name.into())),
        (dispatcher::IDMA_RAW_CRC, Symbol::RawCrc(name.into())),
    ] {
        let at = registers.get(&addr);
        let at = at.ok_or_else(|| format!("{name} has no value for register {addr:#x}"))?;
        set_symbol(&mut statements[*at], symbol)?;
    }
    Ok(())
}

fn read_core(fb: &[u8], table: usize) -> Result<Core, String> {
    let microcode = fb_follow(fb, table, 0)?;
    let at = fb_follow(fb, microcode, 1)?;
    let len = fb_u32(fb, at)? as usize * 8;
    let words = fb
        .get(at + 4..at + 4 + len)
        .ok_or("microcode is out of bounds")?;
    let mut spans = Vec::new();
    for program in fb_tables(fb, fb_follow(fb, microcode, 0)?)? {
        let vnpu = fb_number(fb, program, 0, 1)? as u8;
        let bytes = fb_number32(fb, program, 1)? as usize;
        let offset = fb_number32(fb, program, 2)? as usize;
        spans.push((offset, bytes, vnpu));
    }
    spans.sort_unstable();
    let mut programs = Vec::new();
    let mut flows = Vec::new();
    for (offset, bytes, vnpu) in spans {
        let program = words.get(offset..offset + bytes);
        let insts = decode(program.ok_or("a dispatcher program is out of bounds")?);
        let flow = Flow::new(words, &insts);
        flows.push(flow.map_err(|e| format!("program {vnpu}: {e}"))?);
        programs.push((vnpu, insts));
    }
    let resident = resident_chunks(&flows);
    let mut reader = CoreReader::default();
    for (index, (vnpu, insts)) in programs.iter().enumerate() {
        let result = reader.program(*vnpu, insts, &flows[index], &resident[index]);
        result.map_err(|e| format!("program {vnpu}: {e}"))?;
    }
    Ok(reader.core)
}

fn read_link(fb: &[u8], table: usize) -> Result<Link, String> {
    let code = fb_tables(fb, fb_follow(fb, table, 1)?)?;
    let code = only(code, "NeuLink")?;
    let pointer = only(fb_tables(fb, fb_follow(fb, code, 1)?)?, "NeuLink pointer")?;
    let name = fb_string(fb, pointer, 0)?;
    if name != CORE_SHARED_MEMORY {
        return Err(format!("unexpected NeuLink pointer {name}"));
    }
    let base = fb_number32(fb, pointer, 1)? * 2;
    let microcode = fb_follow(fb, code, 0)?;
    let at = fb_follow(fb, microcode, 1)?;
    let len = fb_u32(fb, at)? as usize * 8;
    let words = fb
        .get(at + 4..at + 4 + len)
        .ok_or("NeuLink microcode is out of bounds")?;
    let mut channels = Vec::new();
    for program in fb_tables(fb, fb_follow(fb, microcode, 0)?)? {
        let id = fb_number(fb, program, 0, 1)? as u8;
        let bytes = fb_number32(fb, program, 1)? as usize;
        let offset = fb_number32(fb, program, 2)? as usize;
        let program = words.get(offset..offset + bytes);
        let program = program.ok_or("a NeuLink program is out of bounds")?;
        let mut insts = Vec::new();
        for inst in decode(program) {
            insts.push(LinkInst::decode(inst.0)?.into());
        }
        channels.push(Channel { id, insts });
    }
    Ok(Link {
        sync_base: u8::try_from(base).map_err(|_| "incorrect NeuLink pointer")?,
        channels,
    })
}

/// Check that a list of the container agrees with the one that the writer makes.
fn check_names(what: &str, found: &[String], expected: &[String]) -> Result<(), String> {
    if found != expected {
        return Err(format!("{what} are {found:?}, not {expected:?}"));
    }
    Ok(())
}

/// The container gives the size of each argument in bytes. It must agree with the shape.
fn check_sizes(fb: &[u8], tensors: usize, arguments: &[Argument]) -> Result<(), String> {
    let mut sizes = BTreeMap::new();
    for tensor in fb_tables(fb, tensors)? {
        sizes.insert(fb_string(fb, tensor, 0)?, tensor);
    }
    for argument in arguments {
        let name = &argument.name;
        let tensor = sizes
            .get(name)
            .ok_or_else(|| format!("{name} has no size"))?;
        let bytes = fb_number(fb, *tensor, 2, 8)?;
        if bytes != argument.bytes() {
            return Err(format!(
                "{name} has {bytes} bytes, not {}",
                argument.bytes()
            ));
        }
    }
    Ok(())
}

/// The inputs and the outputs that the container declares.
pub fn read_arguments(axmodel: &[u8]) -> Result<(Vec<Argument>, Vec<Argument>), String> {
    let graph = only(bytes_field(axmodel, 7)?, "graph")?;
    let arguments = |field| -> Result<Vec<Argument>, String> {
        let infos = bytes_field(graph, field)?;
        infos.into_iter().map(argument).collect()
    };
    Ok((arguments(11)?, arguments(12)?))
}

pub fn read_axmodel(axmodel: &[u8]) -> Result<Module, String> {
    let graph = only(bytes_field(axmodel, 7)?, "graph")?;
    let node = only(bytes_field(graph, 1)?, "node")?;
    let node_inputs: Result<Vec<String>, String> =
        bytes_field(node, 1)?.into_iter().map(string).collect();
    let (inputs, outputs) = read_arguments(axmodel)?;
    let mut names: Vec<String> = inputs.iter().map(|a| a.name.clone()).collect();
    names.push(NEU_TENSOR.into());
    check_names("the node inputs", &node_inputs?, &names)?;

    let span = find_dot_neu_span(axmodel)?;
    let fb = &axmodel[span.offset..span.offset + span.len];
    let root = fb_u32(fb, 0)? as usize;
    let memory = fb_follow(fb, root, 5)?;
    if !fb_tables(fb, fb_follow(fb, memory, 2)?)?.is_empty() {
        return Err("swap memory is not supported".into());
    }
    check_sizes(fb, fb_follow(fb, memory, 0)?, &inputs)?;
    check_sizes(fb, fb_follow(fb, memory, 1)?, &outputs)?;
    let mut shared = Vec::new();
    for region in fb_tables(fb, fb_follow(fb, memory, 4)?)? {
        shared.push(SharedRegion {
            name: fb_string(fb, region, 0)?,
            bytes: fb_number(fb, region, 2, 8)?,
            kind: fb_number(fb, region, 3, 1)? as u8,
        });
    }
    let mut constants = Vec::new();
    let mut fixed = Vec::new();
    for constant in fb_tables(fb, fb_follow(fb, root, 6)?)? {
        let name = fb_string(fb, constant, 1)?;
        let bytes = fb_bytes(fb, constant, 0)?.to_vec();
        if name == PARAMS {
            constants.extend(bytes);
        } else {
            fixed.push(FixedData { name, bytes });
        }
    }

    let mut module = Module {
        name: fb_string(fb, root, 4)?,
        ocm: 0..0,
        inputs,
        outputs,
        shared,
        constants,
        fixed,
        pointers: None,
        cores: Vec::new(),
        link: None,
    };
    let usual = usual_pointer_names(&module);
    for (index, core) in fb_tables(fb, fb_follow(fb, root, 7)?)?
        .into_iter()
        .enumerate()
    {
        let mut names = Vec::new();
        for pointer in fb_tables(fb, fb_follow(fb, core, 2)?)? {
            names.push(fb_string(fb, pointer, 0)?);
        }
        let order = (names != usual).then_some(names);
        if index > 0 && order != module.pointers {
            return Err("the cores have different DRAM pointers".into());
        }
        module.pointers = order;
        let ocm = fb_follow(fb, core, 1)?;
        let start = fb_number32(fb, ocm, 1)?;
        let range = start..start + fb_number32(fb, ocm, 0)?;
        if index > 0 && range != module.ocm {
            return Err("the cores have different OCM ranges".into());
        }
        module.ocm = range;
        let core = read_core(fb, core).map_err(|e| format!("core {index}: {e}"))?;
        module.cores.push(core);
    }
    if has_link_programs(axmodel)? {
        module.link = Some(read_link(fb, fb_follow(fb, root, LINK_FIELD)?)?);
    }
    Ok(module)
}
