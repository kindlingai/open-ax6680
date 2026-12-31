//! Text of one instruction. Each instruction word has exactly one text form.

use super::{Copy, Statement, Symbol};
use crate::isa::{AddType, Decoded, EuId, Inst, SyncOp};
use crate::regs::Space;

const ALL_REGISTERS: u32 = u32::MAX;
const GPRS: u8 = 64;
/// Unit bits of `waitauth`: bit 0 is unit 1.
const AUTH_UNITS: u8 = 15;

macro_rules! symbols {
    ($($name:literal => $variant:ident,)*) => {
        impl Symbol {
            fn parse(name: &str, label: &str) -> Result<Self, String> {
                match name {
                    $($name => Ok(Self::$variant(Operand::parse(label)?)),)*
                    _ => Err(format!("unknown function: {name}")),
                }
            }

            fn print(&self) -> String {
                match self { $(Self::$variant(label) => format!(concat!($name, "({})"), label.print()),)* }
            }
        }
    };
}

/// Text of the operand of a symbol.
trait Operand: Sized {
    fn parse(text: &str) -> Result<Self, String>;
    fn print(&self) -> String;
}

impl Operand for String {
    fn parse(text: &str) -> Result<Self, String> {
        Ok(text.into())
    }

    fn print(&self) -> String {
        self.clone()
    }
}

/// `name` is the first address of a section, and `name#1` is the second.
impl Operand for Copy {
    fn parse(text: &str) -> Result<Self, String> {
        let (name, place) = match text.split_once('#') {
            Some((name, place)) => (name, parse_number(place)? as usize),
            None => (text, 0),
        };
        Ok(Self {
            name: name.into(),
            place,
        })
    }

    fn print(&self) -> String {
        match self.place {
            0 => self.name.clone(),
            place => format!("{}#{place}", self.name),
        }
    }
}

symbols! {
    "source" => Source,
    "packed_len_m1" => PackedLenM1,
    "raw_len_m1" => RawLenM1,
    "packed_crc" => PackedCrc,
    "raw_crc" => RawCrc,
    "ocm" => Ocm,
    "line" => Line,
    "lines_m1" => LinesM1,
    "offset" => Offset,
}

/// Small numbers are decimal, others are hexadecimal.
pub(super) fn number(value: u32) -> String {
    if value < 10 {
        format!("{value}")
    } else {
        format!("{value:#x}")
    }
}

pub(super) fn parse_number(text: &str) -> Result<u32, String> {
    let parsed = match text.strip_prefix("0x") {
        Some(hex) if !hex.starts_with('+') => u32::from_str_radix(hex, 16).ok(),
        None if text.starts_with(|c: char| c.is_ascii_digit()) => text.parse().ok(),
        _ => None,
    };
    parsed.ok_or_else(|| format!("not a 32-bit number: {text}"))
}

fn field<T: TryFrom<u32>>(text: &str, max: u32) -> Result<T, String> {
    let value = parse_number(text)?;
    if value > max {
        return Err(format!("{text} is more than {max:#x}"));
    }
    T::try_from(value).map_err(|_| format!("{text} is too large"))
}

/// `registers` is the number of general registers that the instruction can select.
fn register_index(text: &str, registers: u8) -> Result<u8, String> {
    let index = text
        .strip_prefix('r')
        .and_then(|n| n.parse::<u8>().ok())
        .filter(|&n| n < registers && text == format!("r{n}"));
    index.ok_or_else(|| format!("expected a register r0 to r{}, not {text}", registers - 1))
}

fn gpr(text: &str) -> Result<u8, String> {
    register_index(text, GPRS)
}

/// A register or a range such as `r2..r3`: the first register and the count minus one.
pub(super) fn register_range(
    text: &str,
    registers: u8,
    max_count_m1: u8,
) -> Result<(u8, u8), String> {
    let (first, last) = text.split_once("..").unwrap_or((text, text));
    let first = register_index(first, registers)?;
    let last = register_index(last, registers)?;
    let count_m1 = last
        .checked_sub(first)
        .filter(|&n| n <= max_count_m1)
        .ok_or_else(|| format!("incorrect register range: {text}"))?;
    Ok((first, count_m1))
}

fn gpr_range(text: &str, max_count_m1: u8) -> Result<(u8, u8), String> {
    register_range(text, GPRS, max_count_m1)
}

pub(super) fn print_range(first: u8, count_m1: u8) -> String {
    if count_m1 == 0 {
        format!("r{first}")
    } else {
        format!("r{first}..r{}", first + count_m1)
    }
}

/// `[r1 + 0x20]`, with an offset in bytes. The instruction holds it in words.
fn memory(text: &str) -> Result<(u8, u32), String> {
    let error = || format!("expected [register + byte offset], not {text}");
    let inner = text
        .strip_prefix('[')
        .and_then(|t| t.strip_suffix(']'))
        .ok_or_else(error)?;
    let (base, offset) = inner.split_once(" + ").ok_or_else(error)?;
    let offset = parse_number(offset)?;
    if !offset.is_multiple_of(4) {
        return Err(format!("offset {offset:#x} is not a multiple of 4"));
    }
    Ok((gpr(base)?, offset / 4))
}

fn print_memory(base: u8, words: u32) -> Result<String, String> {
    let bytes = words
        .checked_mul(4)
        .ok_or("the byte offset of a memory access is too large")?;
    Ok(format!("[r{base} + {}]", number(bytes)))
}

/// The operands of one line.
pub(super) struct Operands<'a> {
    all: Vec<&'a str>,
    next: usize,
}

impl<'a> Operands<'a> {
    pub(super) fn new(text: &'a str) -> Result<Self, String> {
        let mut all = Vec::new();
        if !text.is_empty() {
            all.extend(text.split(',').map(str::trim));
        }
        if all.iter().any(|o| o.is_empty()) {
            return Err("an operand is empty".into());
        }
        Ok(Self { all, next: 0 })
    }

    fn optional(&mut self) -> Option<&'a str> {
        let operand = self.all.get(self.next).copied();
        self.next += usize::from(operand.is_some());
        operand
    }

    pub(super) fn take(&mut self) -> Result<&'a str, String> {
        self.optional()
            .ok_or_else(|| "an operand is missing".into())
    }

    pub(super) fn finish(&self) -> Result<(), String> {
        match self.all.get(self.next) {
            Some(extra) => Err(format!("unexpected operand: {extra}")),
            None => Ok(()),
        }
    }
}

/// `space` gives the registers of a stream. A dispatcher program uses `Space::Dispatcher`.
fn register(space: Space, text: &str) -> Result<(EuId, u8), String> {
    let (eu, space, name) = match text.split_once('.') {
        Some((unit, name)) if space == Space::Dispatcher => (EuId::parse(unit)?, Space::Unit, name),
        Some(_) => return Err(format!("a stream cannot write to another unit: {text}")),
        None => (EuId::Dispatcher, space, text),
    };
    let addr = match space.address(name) {
        Some(addr) => addr,
        None if name.starts_with("0x") => field(name, u32::from(u8::MAX))?,
        None => return Err(format!("unknown register: {text}")),
    };
    Ok((eu, addr))
}

fn print_register(space: Space, eu: u8, addr: u8) -> Result<String, String> {
    let named = |space: Space| space.name(addr).unwrap_or(format!("{addr:#04x}"));
    if eu == EuId::Dispatcher as u8 {
        return Ok(named(space));
    }
    if space != Space::Dispatcher {
        return Err(format!("a stream writes to unit {eu}"));
    }
    let unit = EuId::from_index(eu)?.name();
    Ok(format!("{unit}.{}", named(Space::Unit)))
}

/// `s7`, `g1.s7` or `s7+r2`: group, register and base register.
fn sync_register(text: &str) -> Result<(u8, u16, u8), String> {
    let (group, rest) = match text.strip_prefix("g1.") {
        Some(rest) => (1, rest),
        None => (0, text),
    };
    let (reg, base) = match rest.split_once('+') {
        Some((reg, base)) => (reg, gpr(base)?),
        None => (rest, 0),
    };
    let reg = reg
        .strip_prefix('s')
        .ok_or_else(|| format!("expected a sync register, not {text}"))?;
    Ok((group, field(reg, 0x1ff)?, base))
}

fn print_sync_register(group: u8, reg: u16, base: u8) -> String {
    let group = if group == 1 { "g1." } else { "" };
    let base = if base == 0 {
        String::new()
    } else {
        format!("+r{base}")
    };
    format!("{group}s{reg}{base}")
}

/// `5`, `r3.lo+5` or `r3.hi+5`.
fn sync_value(text: &str) -> Result<(Option<(u8, bool)>, u16), String> {
    let max = u32::from(u16::MAX);
    let Some((source, value)) = text.split_once('+') else {
        return Ok((None, field(text, max)?));
    };
    let (register, half) = source
        .split_once('.')
        .ok_or_else(|| format!("expected .lo or .hi in {text}"))?;
    let high = match half {
        "lo" => false,
        "hi" => true,
        _ => return Err(format!("expected .lo or .hi in {text}")),
    };
    Ok((Some((gpr(register)?, high)), field(value, max)?))
}

fn immediate(text: &str) -> Result<(u32, Option<Symbol>), String> {
    let Some((name, rest)) = text.split_once('(') else {
        return Ok((parse_number(text)?, None));
    };
    let label = rest
        .strip_suffix(')')
        .ok_or_else(|| format!("expected ) at the end of {text}"))?;
    Ok((0, Some(Symbol::parse(name, label)?)))
}

pub fn parse_inst(space: Space, line: &str) -> Result<Statement, String> {
    let (mnemonic, rest) = line.split_once(' ').unwrap_or((line, ""));
    let mut ops = Operands::new(rest.trim())?;
    let mut symbol = None;
    let mut value = |text: &str| -> Result<u32, String> {
        let (value, name) = immediate(text)?;
        symbol = name;
        Ok(value)
    };
    let inst = match mnemonic {
        "nop" => Inst::nop(),
        "barrier" => Inst::barrier(),
        "exit" => Inst::exit(),
        "irq" => Inst::interrupt(),
        "wait" => Inst::wait_idle(field(ops.take()?, 0xff)?),
        "waitauth" => {
            let mut units = 0u16;
            while let Some(unit) = ops.optional() {
                let bit = (EuId::parse(unit)? as u8)
                    .checked_sub(1)
                    .ok_or("the dispatcher is not a unit")?;
                units |= 1 << bit;
            }
            Inst::wait_auth(units)
        }
        "sleep" => {
            let cycles = parse_number(ops.take()?)?;
            Inst::sleep(cycles.checked_sub(1).ok_or("sleep needs 1 cycle or more")?)
        }
        "ldi" => {
            let (eu, addr) = register(space, ops.take()?)?;
            Inst::ldi(eu, addr, value(ops.take()?)?)
        }
        "mv" => {
            let (eu, addr) = register(space, ops.take()?)?;
            let (first, count_m1) = gpr_range(ops.take()?, 0x1f)?;
            let mask = ops.optional().map_or(Ok(ALL_REGISTERS), parse_number)?;
            Inst::mv(eu, first, addr, count_m1, mask)
        }
        "ldm" | "stm" => {
            let (first, count_m1) = gpr_range(ops.take()?, GPRS - 1)?;
            let (base, words) = memory(ops.take()?)?;
            if mnemonic == "stm" {
                Inst::stm(first, base, count_m1, words)
            } else {
                let start = ops.optional().map(|text| {
                    let value = text
                        .strip_prefix("start=")
                        .ok_or_else(|| format!("expected start=, not {text}"))?;
                    field(value, 3)
                });
                let start = start.transpose()?;
                let start_value = start.unwrap_or(0);
                Inst::ldm_eu(first, base, count_m1, words, start.is_some(), start_value)
            }
        }
        "add.set" => Inst::add(
            AddType::SetImm,
            gpr(ops.take()?)?,
            0,
            value(ops.take()?)? as i32,
        ),
        "add.imm" => Inst::add(
            AddType::AddImm,
            gpr(ops.take()?)?,
            0,
            value(ops.take()?)? as i32,
        ),
        "add.setr" => {
            let (to, from) = (gpr(ops.take()?)?, gpr(ops.take()?)?);
            Inst::add(AddType::SetGprAndImm, to, from, value(ops.take()?)? as i32)
        }
        "add.gpr" => Inst::add(AddType::AddGpr, gpr(ops.take()?)?, gpr(ops.take()?)?, 0),
        "post" | "await" => {
            let (group, reg, base) = sync_register(ops.take()?)?;
            let (source, count) = sync_value(ops.take()?)?;
            let (from, high) = source.unwrap_or((0, false));
            let waits = u8::from(mnemonic == "await");
            let high = u8::from(high);
            Inst::sync(waits, group, reg, base, from, high, source.is_some(), count)
        }
        "sem.post" | "sem.await" => {
            let (group, reg, base) = sync_register(ops.take()?)?;
            Inst::semaphore(u8::from(mnemonic == "sem.await"), group, base, reg)
        }
        "bz" => Inst::branchz(gpr(ops.take()?)?, value(ops.take()?)?),
        "jump.dec" | "jump.inc" | "jump.dec.proc" | "jump.inc.proc" => {
            let register = gpr(ops.take()?)?;
            let proc = mnemonic.ends_with(".proc");
            let inc = mnemonic.starts_with("jump.inc");
            Inst::jump(register, proc, inc, value(ops.take()?)?)
        }
        _ => return Err(format!("unknown instruction: {mnemonic}")),
    };
    ops.finish()?;
    Ok(Statement {
        label: None,
        inst,
        symbol,
    })
}

pub fn print_inst(space: Space, statement: &Statement) -> Result<String, String> {
    let imm = |value: u32| match &statement.symbol {
        Some(symbol) => symbol.print(),
        None => number(value),
    };
    let text = match statement.inst.decode()? {
        Decoded::Nop => "nop".into(),
        Decoded::Barrier => "barrier".into(),
        Decoded::Exit => "exit".into(),
        Decoded::Interrupt => "irq".into(),
        Decoded::Wait { disable } => format!("wait {disable}"),
        Decoded::WaitAuth { eus } => {
            let mut units = Vec::new();
            for bit in 0..AUTH_UNITS {
                if eus & (1 << bit) != 0 {
                    units.push(EuId::from_index(bit + 1)?.name());
                }
            }
            format!("waitauth {}", units.join(", ")).trim_end().into()
        }
        Decoded::Sleep { cycles_m1 } => {
            let cycles = cycles_m1
                .checked_add(1)
                .ok_or("the sleep time is too long")?;
            format!("sleep {}", number(cycles))
        }
        Decoded::Ldi { eu, addr, value } => {
            format!("ldi {}, {}", print_register(space, eu, addr)?, imm(value))
        }
        Decoded::Mv {
            eu,
            gpr_start,
            addr,
            count_m1,
            wr_en,
        } => {
            let to = print_register(space, eu, addr)?;
            let from = print_range(gpr_start, count_m1);
            if wr_en == ALL_REGISTERS {
                format!("mv {to}, {from}")
            } else {
                format!("mv {to}, {from}, {}", number(wr_en))
            }
        }
        Decoded::Ldm {
            gpr_start,
            base_gpr,
            count_m1,
            offset_4b,
            wr_start_en,
            start_value,
        } => {
            let to = print_range(gpr_start, count_m1);
            let from = print_memory(base_gpr, offset_4b)?;
            if wr_start_en {
                format!("ldm {to}, {from}, start={start_value}")
            } else {
                format!("ldm {to}, {from}")
            }
        }
        Decoded::Stm {
            gpr_start,
            base_gpr,
            count_m1,
            offset_4b,
        } => {
            let from = print_range(gpr_start, count_m1);
            format!("stm {from}, {}", print_memory(base_gpr, offset_4b)?)
        }
        Decoded::Add {
            kind,
            gpr_x,
            gpr_y,
            imm: value,
        } => match kind {
            0 => format!("add.set r{gpr_x}, {}", imm(value)),
            1 => format!("add.imm r{gpr_x}, {}", imm(value)),
            2 => format!("add.setr r{gpr_x}, r{gpr_y}, {}", imm(value)),
            _ => format!("add.gpr r{gpr_x}, r{gpr_y}"),
        },
        Decoded::Sync(op) => print_sync(&op),
        Decoded::Semaphore {
            kind,
            group,
            addr_base_gpr,
            reg,
        } => {
            let name = if kind == 1 { "sem.await" } else { "sem.post" };
            format!("{name} {}", print_sync_register(group, reg, addr_base_gpr))
        }
        Decoded::BranchZ { gpr, imm: value } => format!("bz r{gpr}, {}", imm(value)),
        Decoded::Jump {
            gpr,
            proc_addr_type,
            inc_dec,
            imm: value,
        } => {
            let step = if inc_dec { "inc" } else { "dec" };
            let proc = if proc_addr_type { ".proc" } else { "" };
            format!("jump.{step}{proc} r{gpr}, {}", imm(value))
        }
    };
    // The text must give the same word again. If not, the word has bits that no field holds.
    let again = parse_inst(space, &text)?;
    let mut word = statement.inst.0;
    if statement.symbol.is_some() {
        word &= u64::from(u32::MAX);
    }
    if again.inst.0 != word || again.symbol != statement.symbol {
        return Err(format!("word {word:#018x} has unknown bits: {text}"));
    }
    Ok(text)
}

fn print_sync(op: &SyncOp) -> String {
    let name = if op.wait { "await" } else { "post" };
    let register = print_sync_register(op.group, op.reg, op.addr_base_gpr);
    let value = number(u32::from(op.value));
    if op.value_from_gpr {
        let half = if op.value_high { "hi" } else { "lo" };
        format!("{name} {register}, r{}.{half}+{value}", op.value_gpr)
    } else {
        format!("{name} {register}, {value}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unit::UnitKind;

    /// The words come from an encoder that does not depend on this module.
    #[test]
    fn all_opcodes_convert_both_ways() {
        let core = Space::Core(UnitKind::Conv);
        for (space, text, word) in [
            (core, "nop", 0x0000_0000_0000_0000),
            (core, "add.set r0, 0x10", 0x0000_0010_0000_00ab),
            (core, "add.imm r0, 4", 0x0000_0004_0000_01ab),
            (core, "add.setr r1, r0, 8", 0x0000_0008_0100_02ab),
            (core, "add.gpr r2, r1", 0x0000_0000_0200_83ab),
            (
                Space::Dispatcher,
                "ldi conv0.0x55, 0xbf32bf80",
                0xbf32_bf80_0055_01a1,
            ),
            (core, "ldi in_beats_m1, 0x2f", 0x0000_002f_0015_00a1),
            (core, "ldm r0..r3, [r1 + 0x40]", 0x0000_0010_0000_83a7),
            (
                core,
                "ldm r0..r7, [r1 + 0x80], start=0",
                0x0000_0020_0080_87a7,
            ),
            (core, "stm r0..r3, [r1 + 0x40]", 0x0000_0010_0000_83ac),
            (
                Space::Dispatcher,
                "mv conv0.0x55, r0..r7, 0xff",
                0x0000_00ff_0154_e1a8,
            ),
            (core, "post g1.s16, 1", 0x0001_0210_0000_00a2),
            (core, "sem.post s16", 0x0000_0010_0000_00af),
            (core, "wait 0", 0x0000_0000_0000_00a3),
            (
                core,
                "waitauth conv1, conv2, conv3, teng0",
                0x0000_0000_0000_1eaa,
            ),
            (core, "sleep 0x10", 0x0000_000f_0000_00a4),
            (core, "bz r0, 4", 0x0000_0004_0000_00a6),
            (core, "jump.inc r0, 2", 0x0000_0002_0000_01a5),
            (core, "barrier", 0x0000_0000_0000_00ae),
            (core, "irq", 0x0000_0000_0000_00a9),
            (core, "exit", 0x0000_0000_0000_00ad),
        ] {
            let parsed = parse_inst(space, text).expect(text);
            assert_eq!(parsed, Inst(word).into(), "{text}");
            assert_eq!(print_inst(space, &parsed).expect(text), text);
        }
    }

    #[test]
    fn incorrect_lines_are_errors() {
        for text in [
            "",
            "NOP",
            "nop 1",
            "ldi start",
            "ldi start, 1, 2",
            "ldi start,, 1",
            "ldi start, 0x100000000",
            "ldi begin, 1",
            "ldi conv0.start, 1",
            "wait 256",
            "mv start, r3..r1",
            "add.imm r64, 1",
            "ldm r0, [r1 + 3]",
            "post s512, 1",
            "await s1, 65536",
            "sleep 0",
        ] {
            assert!(parse_inst(Space::OcmDma, text).is_err(), "{text}");
        }
        let unknown_bits = Inst(Inst::nop().0 | 1 << 40);
        assert!(print_inst(Space::OcmDma, &unknown_bits.into()).is_err());
    }
}
