//! Programs of NeuLink in a module: their text and their microcode.

use super::container::LinkCode;
use super::inst::{number, parse_number, print_range, register_range, Operands};
use super::LINE_INSTS;
use crate::link::{LinkInst, LinkSync, GPRS};
use crate::regs::Space;

const WORD_BYTES: u32 = 4;

/// The NeuLink section of a kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    /// First of the pair of general registers in which the runtime puts the base of the sync
    /// registers that NeuLink and the cores share.
    pub sync_base: u8,
    pub channels: Vec<Channel>,
}

/// The program of one channel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Channel {
    pub id: u8,
    pub insts: Vec<LinkStatement>,
}

/// An instruction. An address half replaces the value of `Set`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkStatement {
    pub inst: LinkInst,
    pub address: Option<AddressHalf>,
}

impl From<LinkInst> for LinkStatement {
    fn from(inst: LinkInst) -> Self {
        Self {
            inst,
            address: None,
        }
    }
}

/// Memory or a signal of one chip. Its address is known when the chips are connected.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ChipAddress {
    pub name: String,
    pub chip: u8,
}

/// 32 bits of the address of a `ChipAddress`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddressHalf {
    pub of: ChipAddress,
    pub high: bool,
}

impl AddressHalf {
    fn parse(text: &str) -> Result<Option<Self>, String> {
        let Some((half, rest)) = text.split_once('(') else {
            return Ok(None);
        };
        let high = match half {
            "lo" => false,
            "hi" => true,
            _ => return Err(format!("unknown function: {half}")),
        };
        let of = rest.strip_suffix(')').and_then(|r| r.split_once('@'));
        let (name, chip) = of.ok_or_else(|| format!("expected {half}(name@chip), not {text}"))?;
        Ok(Some(Self {
            of: ChipAddress {
                name: name.into(),
                chip: small(chip)?,
            },
            high,
        }))
    }

    fn print(&self) -> String {
        let half = if self.high { "hi" } else { "lo" };
        format!("{half}({}@{})", self.of.name, self.of.chip)
    }
}

impl Link {
    /// Replace the addresses that `find` knows with their values.
    pub fn bind(&mut self, find: impl Fn(&ChipAddress) -> Option<u64>) {
        for statement in self.channels.iter_mut().flat_map(|c| &mut c.insts) {
            let Some(half) = &statement.address else {
                continue;
            };
            let (Some(address), LinkInst::Set { value, .. }) =
                (find(&half.of), &mut statement.inst)
            else {
                continue;
            };
            *value = if half.high {
                (address >> 32) as u32
            } else {
                address as u32
            };
            statement.address = None;
        }
    }
}

fn small(text: &str) -> Result<u8, String> {
    u8::try_from(parse_number(text)?).map_err(|_| format!("{text} is more than 255"))
}

fn gpr(text: &str) -> Result<u8, String> {
    Ok(register_range(text, GPRS, 0)?.0)
}

fn engine_register(text: &str) -> Result<u8, String> {
    match Space::Link.address(text) {
        Some(addr) => Ok(addr),
        None if text.starts_with("0x") => small(text),
        None => Err(format!("unknown register: {text}")),
    }
}

fn print_engine_register(addr: u8) -> String {
    Space::Link.name(addr).unwrap_or(format!("{addr:#04x}"))
}

/// `s2+r72` is a register of this chip, and `remote.s0+r6` is one of another chip.
fn sync(text: &str, value: &str, wait: bool) -> Result<LinkSync, String> {
    let (remote, rest) = match text.strip_prefix("remote.") {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let parts = rest.strip_prefix('s').and_then(|r| r.split_once('+'));
    let (reg, base) = parts.ok_or_else(|| format!("expected s0+r0, not {text}"))?;
    let half = |text: &str| {
        u16::try_from(parse_number(text)?).map_err(|_| format!("{text} is more than 0xffff"))
    };
    Ok(LinkSync {
        wait,
        remote,
        reg: half(reg)?,
        base: gpr(base)?,
        value: half(value)?,
    })
}

pub fn parse_link(line: &str) -> Result<LinkStatement, String> {
    let (mnemonic, rest) = line.split_once(' ').unwrap_or((line, ""));
    let mut ops = Operands::new(rest.trim())?;
    let mut address = None;
    let inst = match mnemonic {
        "nop" => LinkInst::Nop,
        "word" => {
            let text = ops.take()?;
            let hex = text.strip_prefix("0x").unwrap_or(text);
            let word = u64::from_str_radix(hex, 16);
            LinkInst::Word(word.map_err(|e| format!("{text}: {e}"))?)
        }
        "add.imm" => LinkInst::AddImm {
            gpr: gpr(ops.take()?)?,
            value: parse_number(ops.take()?)?,
        },
        "bz" => LinkInst::BranchZ {
            gpr: gpr(ops.take()?)?,
            distance: parse_number(ops.take()?)?,
        },
        "jump.inc" | "jump.dec" => LinkInst::Jump {
            forward: mnemonic == "jump.inc",
            distance: parse_number(ops.take()?)?,
        },
        "irq" => LinkInst::Interrupt,
        "exit" => LinkInst::Exit,
        "wait" => LinkInst::Wait {
            parts: small(ops.take()?)?,
        },
        "add.set" => {
            let gpr = gpr(ops.take()?)?;
            let text = ops.take()?;
            address = AddressHalf::parse(text)?;
            let value = match address {
                Some(_) => 0,
                None => parse_number(text)?,
            };
            LinkInst::Set { gpr, value }
        }
        "ldi" => LinkInst::Ldi {
            addr: engine_register(ops.take()?)?,
            value: parse_number(ops.take()?)?,
        },
        "mv" => {
            let addr = engine_register(ops.take()?)?;
            let (gpr, count_m1) = register_range(ops.take()?, GPRS, GPRS - 1)?;
            LinkInst::Mv {
                addr,
                gpr,
                count_m1,
            }
        }
        "ldm" => {
            let (gpr_first, count_m1) = register_range(ops.take()?, GPRS, GPRS - 1)?;
            let from = ops.take()?;
            let inner = from.strip_prefix('[').and_then(|t| t.strip_suffix(']'));
            let inner = inner.ok_or_else(|| format!("expected [register], not {from}"))?;
            let (base, offset) = match inner.split_once(" + ") {
                Some((base, offset)) => (base, parse_number(offset)?),
                None => (inner, 0),
            };
            if !offset.is_multiple_of(WORD_BYTES) {
                return Err(format!("{offset} is not a multiple of {WORD_BYTES}"));
            }
            LinkInst::Load {
                gpr: gpr_first,
                count_m1,
                base: gpr(base)?,
                offset: offset / WORD_BYTES,
            }
        }
        "post" | "await" => {
            let register = ops.take()?;
            LinkInst::Sync(sync(register, ops.take()?, mnemonic == "await")?)
        }
        _ => return Err(format!("unknown NeuLink instruction: {mnemonic}")),
    };
    ops.finish()?;
    inst.encode()?;
    Ok(LinkStatement { inst, address })
}

pub fn print_link(statement: &LinkStatement) -> String {
    match statement.inst {
        LinkInst::Nop => "nop".into(),
        LinkInst::Interrupt => "irq".into(),
        LinkInst::Word(word) => format!("word {word:#018x}"),
        LinkInst::AddImm { gpr, value } => format!("add.imm r{gpr}, {}", number(value)),
        LinkInst::BranchZ { gpr, distance } => format!("bz r{gpr}, {}", number(distance)),
        LinkInst::Jump { forward, distance } => {
            let step = if forward { "inc" } else { "dec" };
            format!("jump.{step} {}", number(distance))
        }
        LinkInst::Exit => "exit".into(),
        LinkInst::Wait { parts } => format!("wait {parts}"),
        LinkInst::Set { gpr, value } => {
            let value = match &statement.address {
                Some(half) => half.print(),
                None => number(value),
            };
            format!("add.set r{gpr}, {value}")
        }
        LinkInst::Ldi { addr, value } => {
            format!("ldi {}, {}", print_engine_register(addr), number(value))
        }
        LinkInst::Mv {
            addr,
            gpr,
            count_m1,
        } => format!(
            "mv {}, {}",
            print_engine_register(addr),
            print_range(gpr, count_m1)
        ),
        LinkInst::Load {
            gpr,
            count_m1,
            base,
            offset,
        } => {
            let to = print_range(gpr, count_m1);
            match offset {
                0 => format!("ldm {to}, [r{base}]"),
                _ => format!("ldm {to}, [r{base} + {}]", number(offset * WORD_BYTES)),
            }
        }
        LinkInst::Sync(sync) => {
            let name = if sync.wait { "await" } else { "post" };
            let remote = if sync.remote { "remote." } else { "" };
            let value = number(sync.value.into());
            format!("{name} {remote}s{}+r{}, {value}", sync.reg, sync.base)
        }
    }
}

/// Words of a program.
fn words(channel: &Channel) -> Result<Vec<u64>, String> {
    let exits = channel.insts.iter().filter(|s| s.inst == LinkInst::Exit);
    if exits.count() != 1 {
        return Err(format!("NeuLink channel {} needs one exit", channel.id));
    }
    let mut words = Vec::new();
    for statement in &channel.insts {
        if let Some(half) = &statement.address {
            return Err(format!("{} has no value", half.print()));
        }
        words.push(statement.inst.encode()?);
    }
    Ok(words)
}

/// Microcode of all channels, one after the other.
pub(super) fn assemble(link: &Link) -> Result<LinkCode, String> {
    if !link.sync_base.is_multiple_of(2) {
        return Err("the base of the sync registers needs an even register".into());
    }
    let mut code = LinkCode {
        words: Vec::new(),
        programs: Vec::new(),
        sync_base: link.sync_base,
    };
    for channel in &link.channels {
        let words = words(channel)?;
        let [offset, bytes] = [&code.words, &words].map(|w| u32::try_from(size_of_val(&w[..])));
        let too_long = |_| "the NeuLink programs are too long";
        let span = (
            channel.id,
            offset.map_err(too_long)?,
            bytes.map_err(too_long)?,
        );
        code.programs.push(span);
        code.words.extend(words);
        // NeuLink cannot start a program that is not at a full line.
        let aligned = code.words.len().next_multiple_of(LINE_INSTS);
        code.words.resize(aligned, 0);
    }
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_start_at_full_lines() {
        let channel = |id| Channel {
            id,
            insts: vec![LinkInst::Exit.into()],
        };
        let link = Link {
            sync_base: 72,
            channels: vec![channel(0), channel(1)],
        };
        let code = assemble(&link).expect("two programs");
        assert_eq!(code.programs, [(0, 0, 8), (1, 32, 8)]);
    }
}
