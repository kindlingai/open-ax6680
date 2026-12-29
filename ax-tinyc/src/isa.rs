//! Complete Neutron v7 (AX8860P) 64-bit dispatcher instruction encoder and assembler.
//! Bit layouts verified against axnn-9.0 axnn.backend.ax8860.instructions.

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opcode {
    Nop = 0,
    Ldi = 161,
    Sync = 162,
    Wait = 163,
    Sleep = 164,
    Jump = 165,
    BranchZ = 166,
    Ldm = 167,
    Mv = 168,
    Interrupt = 169,
    WaitAuth = 170,
    Add = 171,
    Stm = 172,
    Exit = 173,
    Barrier = 174,
    Semaphore = 175,
}

/// Fields of one decoded instruction word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decoded {
    Nop,
    Ldi { eu: u8, addr: u8, value: u32 },
    Sync(SyncOp),
    Wait { disable: u8 },
    Sleep { cycles_m1: u32 },
    Jump,
    BranchZ,
    Ldm { gpr_start: u8, base_gpr: u8, count_m1: u8, offset_4b: u32, wr_start_en: bool },
    Mv { eu: u8, gpr_start: u8, addr: u8, count_m1: u8, wr_en: u32 },
    Interrupt,
    WaitAuth { eus: u16 },
    Add { kind: u8, gpr_x: u8, gpr_y: u8, imm: u32 },
    Stm,
    Exit,
    Barrier,
    Semaphore,
}

/// A write to a sync register (`wait == false`) or a wait on one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncOp {
    pub wait: bool,
    pub group: u8,
    pub reg: u16,
    pub value: u16,
    pub addr_base_gpr: u8,
    pub value_from_gpr: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EuId {
    Dispatcher = 0,
    Conv0 = 1,
    Conv1 = 2,
    Conv2 = 3,
    Conv3 = 4,
    Teng0 = 5,
    Teng1 = 6,
    Teng2 = 7,
    Teng3 = 8,
    Sdma0 = 9,
    Sdma1 = 10,
    Dau0 = 11,
    Dau1 = 12,
    Dau2 = 13,
    Dau3 = 14,
    Cf0 = 15,
}

impl EuId {
    pub fn from_index(index: u8) -> Result<Self, String> {
        use EuId::*;
        [
            Dispatcher, Conv0, Conv1, Conv2, Conv3, Teng0, Teng1, Teng2, Teng3, Sdma0, Sdma1, Dau0,
            Dau1, Dau2, Dau3, Cf0,
        ]
        .get(index as usize)
        .copied()
        .ok_or_else(|| format!("no execution unit {index}"))
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "disp" | "dispatcher" => Ok(Self::Dispatcher),
            "conv0" => Ok(Self::Conv0),
            "conv1" => Ok(Self::Conv1),
            "conv2" => Ok(Self::Conv2),
            "conv3" => Ok(Self::Conv3),
            "teng0" => Ok(Self::Teng0),
            "teng1" => Ok(Self::Teng1),
            "teng2" => Ok(Self::Teng2),
            "teng3" => Ok(Self::Teng3),
            "sdma0" => Ok(Self::Sdma0),
            "sdma1" => Ok(Self::Sdma1),
            "dau0" => Ok(Self::Dau0),
            "dau1" => Ok(Self::Dau1),
            "dau2" => Ok(Self::Dau2),
            "dau3" => Ok(Self::Dau3),
            "cf0" => Ok(Self::Cf0),
            _ => Err(format!("unknown EU: {s}")),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddType {
    SetImm = 0,
    AddImm = 1,
    SetGprAndImm = 2,
    AddGpr = 3,
}

#[inline]
fn bits(val: u64, shift: u32, width: u32) -> u64 {
    (val & ((1u64 << width) - 1)) << shift
}

/// Encodes one 64-bit Neutron v7 instruction word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst(pub u64);

impl Inst {
    pub fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    pub fn decode(self) -> Result<Decoded, String> {
        let get = |shift: u32, width: u32| (self.0 >> shift) & ((1u64 << width) - 1);
        let high = (self.0 >> 32) as u32;
        Ok(match get(0, 8) {
            0 => Decoded::Nop,
            161 => Decoded::Ldi { eu: get(8, 5) as u8, addr: get(16, 8) as u8, value: high },
            162 => Decoded::Sync(SyncOp {
                wait: get(8, 1) == 1,
                group: get(41, 1) as u8,
                reg: get(32, 9) as u16,
                value: get(48, 16) as u16,
                addr_base_gpr: get(24, 6) as u8,
                value_from_gpr: get(22, 1) == 1,
            }),
            163 => Decoded::Wait { disable: get(8, 8) as u8 },
            164 => Decoded::Sleep { cycles_m1: high },
            165 => Decoded::Jump,
            166 => Decoded::BranchZ,
            167 => Decoded::Ldm {
                gpr_start: get(24, 6) as u8,
                base_gpr: get(15, 6) as u8,
                count_m1: get(8, 6) as u8,
                offset_4b: high,
                wr_start_en: get(23, 1) == 1,
            },
            168 => Decoded::Mv {
                eu: get(8, 5) as u8,
                gpr_start: get(26, 6) as u8,
                addr: get(18, 8) as u8,
                count_m1: get(13, 5) as u8,
                wr_en: high,
            },
            169 => Decoded::Interrupt,
            170 => Decoded::WaitAuth { eus: get(8, 16) as u16 },
            171 => Decoded::Add {
                kind: get(8, 2) as u8,
                gpr_x: get(24, 6) as u8,
                gpr_y: get(15, 6) as u8,
                imm: high,
            },
            172 => Decoded::Stm,
            173 => Decoded::Exit,
            174 => Decoded::Barrier,
            175 => Decoded::Semaphore,
            op => return Err(format!("unknown opcode {op} in word {:#018x}", self.0)),
        })
    }

    pub fn nop() -> Self {
        Self(bits(Opcode::Nop as u64, 0, 8))
    }

    pub fn barrier() -> Self {
        Self(bits(Opcode::Barrier as u64, 0, 8))
    }

    pub fn exit() -> Self {
        Self(bits(Opcode::Exit as u64, 0, 8))
    }

    pub fn interrupt() -> Self {
        Self(bits(Opcode::Interrupt as u64, 0, 8))
    }

    pub fn wait_idle(disable: u8) -> Self {
        Self(bits(Opcode::Wait as u64, 0, 8) | bits(disable as u64, 8, 8))
    }

    pub fn wait_auth(enabled_eu: u16) -> Self {
        Self(bits(Opcode::WaitAuth as u64, 0, 8) | bits(enabled_eu as u64, 8, 16))
    }

    pub fn sleep(cycles_m1: u32) -> Self {
        Self(bits(Opcode::Sleep as u64, 0, 8) | bits(cycles_m1 as u64, 32, 32))
    }

    pub fn ldi(eu: EuId, addr: u8, value: u32) -> Self {
        Self(
            bits(Opcode::Ldi as u64, 0, 8)
                | bits(eu as u64, 8, 5)
                | bits(addr as u64, 16, 8)
                | bits(value as u64, 32, 32),
        )
    }

    pub fn ldm_dispatcher(gpr_start: u8, base_gpr: u8, count_m1: u8, offset_4b: u32) -> Self {
        Self(
            bits(Opcode::Ldm as u64, 0, 8)
                | bits(count_m1 as u64, 8, 6)
                | bits(base_gpr as u64, 15, 6)
                | bits(gpr_start as u64, 24, 6)
                | bits(offset_4b as u64, 32, 32),
        )
    }

    pub fn ldm_eu(
        gpr_start: u8,
        base_gpr: u8,
        count_m1: u8,
        offset_4b: u32,
        wr_start_en: bool,
        reg_value: u8,
    ) -> Self {
        Self(
            bits(Opcode::Ldm as u64, 0, 8)
                | bits(count_m1 as u64, 8, 6)
                | bits(base_gpr as u64, 15, 6)
                | bits(u64::from(wr_start_en), 23, 1)
                | bits(gpr_start as u64, 24, 6)
                | bits(reg_value as u64, 30, 2)
                | bits(offset_4b as u64, 32, 32),
        )
    }

    pub fn stm(gpr_start: u8, base_gpr: u8, count_m1: u8, offset_4b: u32) -> Self {
        Self(
            bits(Opcode::Stm as u64, 0, 8)
                | bits(count_m1 as u64, 8, 6)
                | bits(base_gpr as u64, 15, 6)
                | bits(gpr_start as u64, 24, 6)
                | bits(offset_4b as u64, 32, 32),
        )
    }

    pub fn mv(eu: EuId, gpr_start: u8, addr: u8, count_m1: u8, wr_en: u32) -> Self {
        Self(
            bits(Opcode::Mv as u64, 0, 8)
                | bits(eu as u64, 8, 5)
                | bits(count_m1 as u64, 13, 5)
                | bits(addr as u64, 18, 8)
                | bits(gpr_start as u64, 26, 6)
                | bits(wr_en as u64, 32, 32),
        )
    }

    pub fn add(add_type: AddType, gpr_x: u8, gpr_y: u8, imm: i32) -> Self {
        Self(
            bits(Opcode::Add as u64, 0, 8)
                | bits(add_type as u64, 8, 2)
                | bits(gpr_y as u64, 15, 6)
                | bits(gpr_x as u64, 24, 6)
                | bits(imm as u32 as u64, 32, 32),
        )
    }

    pub fn jump(gpr_idx: u8, proc_addr_type: bool, inc_dec: bool, imm: u32) -> Self {
        Self(
            bits(Opcode::Jump as u64, 0, 8)
                | bits(u64::from(inc_dec), 8, 1)
                | bits(u64::from(proc_addr_type), 9, 1)
                | bits(gpr_idx as u64, 15, 6)
                | bits(imm as u64, 32, 32),
        )
    }

    pub fn branchz(gpr_idx: u8, imm: u32) -> Self {
        Self(
            bits(Opcode::BranchZ as u64, 0, 8)
                | bits(gpr_idx as u64, 15, 6)
                | bits(imm as u64, 32, 32),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sync(
        sync_type: u8,
        sync_group: u8,
        sync_reg_addr: u16,
        addr_base_gpr: u8,
        value_base_gpr: u8,
        high_low: u8,
        sync_base_value_en: bool,
        value: u16,
    ) -> Self {
        Self(
            bits(Opcode::Sync as u64, 0, 8)
                | bits(sync_type as u64, 8, 1)
                | bits(value_base_gpr as u64, 15, 6)
                | bits(high_low as u64, 21, 1)
                | bits(u64::from(sync_base_value_en), 22, 1)
                | bits(addr_base_gpr as u64, 24, 6)
                | bits(sync_reg_addr as u64, 32, 9)
                | bits(sync_group as u64, 41, 1)
                | bits(value as u64, 48, 16),
        )
    }

    pub fn semaphore(sem_type: u8, sync_group: u8, addr_base_gpr: u8, sync_reg_addr: u16) -> Self {
        Self(
            bits(Opcode::Semaphore as u64, 0, 8)
                | bits(sem_type as u64, 8, 1)
                | bits(addr_base_gpr as u64, 24, 6)
                | bits(sync_reg_addr as u64, 32, 9)
                | bits(sync_group as u64, 41, 1),
        )
    }
}

fn parse_gpr(s: &str) -> Result<u8, String> {
    let n: u8 = s
        .strip_prefix('r')
        .or_else(|| s.strip_prefix('R'))
        .ok_or_else(|| format!("expected GPR (r0..r63), got {s}"))?
        .parse()
        .map_err(|_| format!("bad GPR index: {s}"))?;
    if n >= 64 {
        return Err(format!("GPR out of range (0..63): {s}"));
    }
    Ok(n)
}

fn parse_u32(s: &str) -> Result<u32, String> {
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(h, 16).map_err(|_| format!("bad hex u32: {s}"))
    } else {
        s.parse::<u32>().map_err(|_| format!("bad u32: {s}"))
    }
}

fn parse_i32(s: &str) -> Result<i32, String> {
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(h, 16)
            .map(|v| v as i32)
            .map_err(|_| format!("bad hex i32: {s}"))
    } else {
        s.parse::<i32>().map_err(|_| format!("bad i32: {s}"))
    }
}

/// Assemble Neutron v7 text assembly covering all 16 hardware opcodes.
pub fn assemble(src: &str) -> Result<Vec<Inst>, String> {
    let mut out = Vec::new();
    for (lineno, raw) in src.lines().enumerate() {
        let line = raw.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let toks: Vec<&str> = line
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
            .collect();
        let err = |msg: String| format!("line {}: {msg}", lineno + 1);
        let inst = match toks[0].to_ascii_lowercase().as_str() {
            "nop" => Inst::nop(),
            "barrier" => Inst::barrier(),
            "exit" => Inst::exit(),
            "irq" | "interrupt" => Inst::interrupt(),
            "wait" => Inst::wait_idle(parse_u32(toks.get(1).copied().unwrap_or("0")).map_err(err)? as u8),
            "waitauth" => Inst::wait_auth(parse_u32(toks[1]).map_err(err)? as u16),
            "sleep" => Inst::sleep(parse_u32(toks[1]).map_err(err)?.saturating_sub(1)),
            "ldi" => {
                if toks.len() != 4 {
                    return Err(err("usage: ldi <eu>, <addr>, <u32>".into()));
                }
                Inst::ldi(
                    EuId::parse(toks[1]).map_err(err)?,
                    parse_u32(toks[2]).map_err(err)? as u8,
                    parse_u32(toks[3]).map_err(err)?,
                )
            }
            "ldm.disp" => {
                if toks.len() != 5 {
                    return Err(err("usage: ldm.disp <gpr_start>, <base_gpr>, <count>, <offset_4b>".into()));
                }
                Inst::ldm_dispatcher(
                    parse_gpr(toks[1]).map_err(err)?,
                    parse_gpr(toks[2]).map_err(err)?,
                    (parse_u32(toks[3]).map_err(err)?.saturating_sub(1)) as u8,
                    parse_u32(toks[4]).map_err(err)?,
                )
            }
            "ldm.eu" => {
                if toks.len() < 5 {
                    return Err(err("usage: ldm.eu <gpr_start>, <base_gpr>, <count>, <offset_4b> [start]".into()));
                }
                let kick = toks.get(5).is_some_and(|t| t.eq_ignore_ascii_case("start"));
                Inst::ldm_eu(
                    parse_gpr(toks[1]).map_err(err)?,
                    parse_gpr(toks[2]).map_err(err)?,
                    (parse_u32(toks[3]).map_err(err)?.saturating_sub(1)) as u8,
                    parse_u32(toks[4]).map_err(err)?,
                    kick,
                    0,
                )
            }
            "stm" => {
                if toks.len() != 5 {
                    return Err(err("usage: stm <gpr_start>, <base_gpr>, <count>, <offset_4b>".into()));
                }
                Inst::stm(
                    parse_gpr(toks[1]).map_err(err)?,
                    parse_gpr(toks[2]).map_err(err)?,
                    (parse_u32(toks[3]).map_err(err)?.saturating_sub(1)) as u8,
                    parse_u32(toks[4]).map_err(err)?,
                )
            }
            "mv" => {
                if toks.len() != 6 {
                    return Err(err("usage: mv <eu>, <gpr_start>, <addr>, <count>, <wr_mask>".into()));
                }
                Inst::mv(
                    EuId::parse(toks[1]).map_err(err)?,
                    parse_gpr(toks[2]).map_err(err)?,
                    parse_u32(toks[3]).map_err(err)? as u8,
                    (parse_u32(toks[4]).map_err(err)?.saturating_sub(1)) as u8,
                    parse_u32(toks[5]).map_err(err)?,
                )
            }
            "add.set" => Inst::add(AddType::SetImm, parse_gpr(toks[1]).map_err(err)?, 0, parse_i32(toks[2]).map_err(err)?),
            "add.imm" => Inst::add(AddType::AddImm, parse_gpr(toks[1]).map_err(err)?, 0, parse_i32(toks[2]).map_err(err)?),
            "add.setr" => Inst::add(
                AddType::SetGprAndImm,
                parse_gpr(toks[1]).map_err(err)?,
                parse_gpr(toks[2]).map_err(err)?,
                parse_i32(toks[3]).map_err(err)?,
            ),
            "add.gpr" => Inst::add(AddType::AddGpr, parse_gpr(toks[1]).map_err(err)?, parse_gpr(toks[2]).map_err(err)?, 0),
            "bz" | "branchz" => Inst::branchz(parse_gpr(toks[1]).map_err(err)?, parse_u32(toks[2]).map_err(err)?),
            "jump" => Inst::jump(
                parse_gpr(toks[1]).map_err(err)?,
                parse_u32(toks[2]).map_err(err)? != 0,
                toks[3].eq_ignore_ascii_case("inc"),
                parse_u32(toks[4]).map_err(err)?,
            ),
            "sync" => Inst::sync(
                parse_u32(toks[1]).map_err(err)? as u8,
                parse_u32(toks[2]).map_err(err)? as u8,
                parse_u32(toks[3]).map_err(err)? as u16,
                0,
                0,
                0,
                false,
                parse_u32(toks[4]).map_err(err)? as u16,
            ),
            "sem" | "semaphore" => Inst::semaphore(
                parse_u32(toks[1]).map_err(err)? as u8,
                parse_u32(toks[2]).map_err(err)? as u8,
                parse_gpr(toks[3]).map_err(err)?,
                parse_u32(toks[4]).map_err(err)? as u16,
            ),
            other => return Err(err(format!("unknown mnemonic: {other}"))),
        };
        out.push(inst);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_all_16_opcodes() {
        let asm = "\
            ; Neutron v7 smoke program
            nop
            add.set r0, 16
            add.imm r0, 4
            add.setr r1, r0, 8
            add.gpr r2, r1
            ldi conv0, 0x55, 0xbf32bf80
            ldm.disp r0, r1, 4, 0x10
            ldm.eu r0, r1, 8, 0x20, start
            stm r0, r1, 4, 0x10
            mv conv0, r0, 0x55, 8, 0xff
            sync 0, 1, 0x10, 0x1
            sem 0, 0, r0, 0x10
            wait 0
            waitauth 0x001e
            sleep 16
            bz r0, 4
            jump r0, 0, inc, 2
            barrier
            irq
            exit
        ";
        let words = assemble(asm).expect("assemble");
        let expected: &[(&str, u64)] = &[
            ("nop", 0x0000_0000_0000_0000),
            ("add_set", 0x0000_0010_0000_00ab),
            ("add_imm", 0x0000_0004_0000_01ab),
            ("add_setr", 0x0000_0008_0100_02ab),
            ("add_gpr", 0x0000_0000_0200_83ab),
            ("ldi", 0xbf32_bf80_0055_01a1),
            ("ldm_disp", 0x0000_0010_0000_83a7),
            ("ldm_eu", 0x0000_0020_0080_87a7),
            ("stm", 0x0000_0010_0000_83ac),
            ("mv", 0x0000_00ff_0154_e1a8),
            ("sync", 0x0001_0210_0000_00a2),
            ("sem", 0x0000_0010_0000_00af),
            ("wait", 0x0000_0000_0000_00a3),
            ("waitauth", 0x0000_0000_0000_1eaa),
            ("sleep", 0x0000_000f_0000_00a4),
            ("bz", 0x0000_0004_0000_00a6),
            ("jump", 0x0000_0002_0000_01a5),
            ("barrier", 0x0000_0000_0000_00ae),
            ("irq", 0x0000_0000_0000_00a9),
            ("exit", 0x0000_0000_0000_00ad),
        ];
        assert_eq!(words.len(), expected.len());
        for (i, (name, want)) in expected.iter().enumerate() {
            assert_eq!(
                words[i].0, *want,
                "mismatch at {name}: got {:#018x}, want {:#018x}",
                words[i].0, want
            );
        }
    }
}
