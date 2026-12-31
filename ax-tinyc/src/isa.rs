//! The 64-bit dispatcher instructions of the AX8860P (Neutron v7).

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
    Ldi {
        eu: u8,
        addr: u8,
        value: u32,
    },
    Sync(SyncOp),
    Wait {
        disable: u8,
    },
    Sleep {
        cycles_m1: u32,
    },
    Jump {
        gpr: u8,
        proc_addr_type: bool,
        inc_dec: bool,
        imm: u32,
    },
    BranchZ {
        gpr: u8,
        imm: u32,
    },
    Ldm {
        gpr_start: u8,
        base_gpr: u8,
        count_m1: u8,
        offset_4b: u32,
        wr_start_en: bool,
        start_value: u8,
    },
    Mv {
        eu: u8,
        gpr_start: u8,
        addr: u8,
        count_m1: u8,
        wr_en: u32,
    },
    Interrupt,
    WaitAuth {
        eus: u16,
    },
    Add {
        kind: u8,
        gpr_x: u8,
        gpr_y: u8,
        imm: u32,
    },
    Stm {
        gpr_start: u8,
        base_gpr: u8,
        count_m1: u8,
        offset_4b: u32,
    },
    Exit,
    Barrier,
    Semaphore {
        kind: u8,
        group: u8,
        addr_base_gpr: u8,
        reg: u16,
    },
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
    pub value_gpr: u8,
    /// Use the high half of the general register and not the low half.
    pub value_high: bool,
}

impl SyncOp {
    /// The group of the registers that all cores share. Each core has its own group 0.
    pub const SHARED_GROUP: u8 = 1;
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
    const ALL: [(Self, &'static str); 16] = [
        (Self::Dispatcher, "dispatcher"),
        (Self::Conv0, "conv0"),
        (Self::Conv1, "conv1"),
        (Self::Conv2, "conv2"),
        (Self::Conv3, "conv3"),
        (Self::Teng0, "teng0"),
        (Self::Teng1, "teng1"),
        (Self::Teng2, "teng2"),
        (Self::Teng3, "teng3"),
        (Self::Sdma0, "sdma0"),
        (Self::Sdma1, "sdma1"),
        (Self::Dau0, "dau0"),
        (Self::Dau1, "dau1"),
        (Self::Dau2, "dau2"),
        (Self::Dau3, "dau3"),
        (Self::Cf0, "cf0"),
    ];

    pub fn from_index(index: u8) -> Result<Self, String> {
        let unit = Self::ALL.get(index as usize);
        unit.map(|(eu, _)| *eu)
            .ok_or_else(|| format!("no execution unit {index}"))
    }

    pub fn name(self) -> &'static str {
        Self::ALL[self as usize].1
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let unit = Self::ALL.iter().find(|(_, name)| *name == s);
        unit.map(|(eu, _)| *eu)
            .ok_or_else(|| format!("unknown unit: {s}"))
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
            161 => Decoded::Ldi {
                eu: get(8, 5) as u8,
                addr: get(16, 8) as u8,
                value: high,
            },
            162 => Decoded::Sync(SyncOp {
                wait: get(8, 1) == 1,
                group: get(41, 1) as u8,
                reg: get(32, 9) as u16,
                value: get(48, 16) as u16,
                addr_base_gpr: get(24, 6) as u8,
                value_from_gpr: get(22, 1) == 1,
                value_gpr: get(15, 6) as u8,
                value_high: get(21, 1) == 1,
            }),
            163 => Decoded::Wait {
                disable: get(8, 8) as u8,
            },
            164 => Decoded::Sleep { cycles_m1: high },
            165 => Decoded::Jump {
                gpr: get(15, 6) as u8,
                proc_addr_type: get(9, 1) == 1,
                inc_dec: get(8, 1) == 1,
                imm: high,
            },
            166 => Decoded::BranchZ {
                gpr: get(15, 6) as u8,
                imm: high,
            },
            167 => Decoded::Ldm {
                gpr_start: get(24, 6) as u8,
                base_gpr: get(15, 6) as u8,
                count_m1: get(8, 6) as u8,
                offset_4b: high,
                wr_start_en: get(23, 1) == 1,
                start_value: get(30, 2) as u8,
            },
            168 => Decoded::Mv {
                eu: get(8, 5) as u8,
                gpr_start: get(26, 6) as u8,
                addr: get(18, 8) as u8,
                count_m1: get(13, 5) as u8,
                wr_en: high,
            },
            169 => Decoded::Interrupt,
            170 => Decoded::WaitAuth {
                eus: get(8, 16) as u16,
            },
            171 => Decoded::Add {
                kind: get(8, 2) as u8,
                gpr_x: get(24, 6) as u8,
                gpr_y: get(15, 6) as u8,
                imm: high,
            },
            172 => Decoded::Stm {
                gpr_start: get(24, 6) as u8,
                base_gpr: get(15, 6) as u8,
                count_m1: get(8, 6) as u8,
                offset_4b: high,
            },
            173 => Decoded::Exit,
            174 => Decoded::Barrier,
            175 => Decoded::Semaphore {
                kind: get(8, 1) as u8,
                group: get(41, 1) as u8,
                addr_base_gpr: get(24, 6) as u8,
                reg: get(32, 9) as u16,
            },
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
