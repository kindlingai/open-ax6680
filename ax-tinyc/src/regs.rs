//! Registers with a known function. The suffix `_m1` marks a count minus one.
//!
//! Assembly text uses the names in lower case. A register without a name has a number.

use crate::unit::{Port, UnitKind};

macro_rules! registers {
    ($($(#[$doc:meta])* $space:ident { $($name:ident = $addr:literal,)* })*) => {
        $(
            $(#[$doc])*
            pub mod $space {
                $(pub const $name: u8 = $addr;)*
                pub(super) const NAMES: &[(u8, &str)] = &[$(($addr, stringify!($name)),)*];
            }
        )*
    };
}

registers! {
    /// The dispatcher's own registers. They control its instruction DMA.
    dispatcher {
        IDMA_START = 0x0,
        IDMA_LZ = 0x1,
        DRAM_BYTES = 0x3,
        IDMA_SRC_BASE_LO = 0x4,
        IDMA_SRC_BASE_HI = 0x5,
        IDMA_SRC = 0x6,
        IDMA_DST_BASE = 0x7,
        IDMA_DST = 0x8,
        IDMA_PACKED_LEN_M1 = 0x9,
        IDMA_RAW_LEN_M1 = 0xa,
        IDMA_PACKED_CRC = 0xb,
        IDMA_RAW_CRC = 0xc,
    }
    /// Registers of a unit that the dispatcher writes. A FIFO takes an address and a length in
    /// lines of 32 bytes.
    unit {
        OCM_BASE = 0x0,
        FIFO0_ADDRESS = 0x40,
        FIFO0_LINES_M1 = 0x41,
        FIFO1_ADDRESS = 0x43,
        FIFO1_LINES_M1 = 0x44,
        FIFO2_ADDRESS = 0x46,
        FIFO2_LINES_M1 = 0x47,
        FIFO3_ADDRESS = 0x49,
        FIFO3_LINES_M1 = 0x4a,
        FIFO4_ADDRESS = 0x4c,
        FIFO4_LINES_M1 = 0x4d,
        DOORBELL = 0x52,
    }
    /// A stream that moves data between OCM and its unit.
    ocm_dma {
        START = 0x0,
        CRC = 0x1,
        LINE_BYTES_M1 = 0x2,
        BASE = 0x3,
        ADDRESS = 0x4,
        STRIDE0 = 0x5,
        STRIDE1 = 0x6,
        STRIDE2 = 0x7,
        STRIDE3 = 0x8,
        COUNT0_M1 = 0x9,
        COUNT1_M1 = 0xa,
        COUNT2_M1 = 0xb,
        COUNT3_M1 = 0xc,
        WRITE_MODE = 0xd,
    }
    /// A stream that moves data between DRAM or OCM and an SDMA unit.
    system_dma {
        START = 0x0,
        CRC = 0x1,
        LINE_BYTES_M1 = 0x2,
        BASE_LO = 0x3,
        BASE_HI = 0x4,
        ADDRESS = 0x5,
        STRIDE0 = 0x6,
        STRIDE1 = 0x7,
        STRIDE2 = 0x8,
        STRIDE3 = 0x9,
        COUNT0_M1 = 0xa,
        COUNT1_M1 = 0xb,
        COUNT2_M1 = 0xc,
        COUNT3_M1 = 0xd,
        TARGET = 0xe,
    }
    sdma_core {
        START = 0x0,
        CRC = 0x1,
        FLAGS = 0x2,
        DRAM_BEATS_M1 = 0x3,
        OCM_BEATS_M1 = 0x4,
        OUT_BEATS_M1 = 0x5,
    }
    conv_core {
        START = 0x0,
        CRC = 0x1,
        IDLE_MASK = 0x2,
        PORTS = 0x3,
        LOAD_SHAPE = 0x4,
        LOAD_FLAGS = 0x5,
        LOAD_BEATS_M1 = 0x6,
        WEIGHT_LUT0 = 0x7,
        WEIGHT_LUT1 = 0x8,
        WEIGHT_LUT2 = 0x9,
        WEIGHT_LUT3 = 0xa,
        WEIGHT_LUT4 = 0xb,
        WEIGHT_LUT5 = 0xc,
        WEIGHT_LUT6 = 0xd,
        WEIGHT_LUT7 = 0xe,
        BATCH = 0xf,
        COMPUTE = 0x10,
        MODE = 0x11,
        PASS = 0x12,
        BUFFER = 0x13,
        IN_BEATS_M1 = 0x15,
        SUMS_BEATS_M1 = 0x16,
        OUT_BEATS_M1 = 0x17,
    }
    teng_core {
        START = 0x0,
        CRC = 0x1,
        FLAGS = 0x2,
        IN0_BEATS_M1 = 0x3,
        IN1_BEATS_M1 = 0x4,
        IN2_BEATS_M1 = 0x5,
        OUT_BEATS_M1 = 0x6,
        IN0_TYPE = 0x1f,
        IN0_ELEMENTS_M1 = 0x20,
        IN1_TYPE = 0x21,
        IN1_ELEMENTS_M1 = 0x22,
        IN2_TYPE = 0x23,
        IN2_ELEMENTS_M1 = 0x24,
        OUT_TYPE = 0x25,
        OUT_ELEMENTS_M1 = 0x26,
        FP_OP = 0x29,
        TABLE_MODE = 0x2b,
        TABLE_FRACTION_BITS = 0x2c,
        TABLE_LOW_SLOPE = 0x2d,
        TABLE_HIGH_SLOPE = 0x2e,
        TABLE_LOW = 0x2f,
        TABLE_LOW_VALUE = 0x30,
        TABLE_HIGH = 0x31,
        TABLE_HIGH_VALUE = 0x32,
        LUT_MODE = 0x39,
        LUT_LEN_M1 = 0x3d,
    }
    dau_core {
        START = 0x0,
        MODE = 0x1,
        IN_BEATS_M1 = 0x11,
        OUT_BEATS_M1 = 0x12,
    }
}

/// The registers that an instruction can write. An instruction in a stream writes the
/// registers of its stream. A dispatcher instruction names a unit or writes its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Dispatcher,
    Unit,
    OcmDma,
    SystemDma,
    Core(UnitKind),
}

impl Space {
    pub fn of_stream(kind: UnitKind, slot: usize) -> Result<Self, String> {
        Ok(match kind.port(slot)? {
            Port::ReadOcm | Port::WriteOcm => Self::OcmDma,
            Port::ReadSystem | Port::WriteSystem => Self::SystemDma,
            Port::Core => Self::Core(kind),
        })
    }

    fn names(self) -> &'static [(u8, &'static str)] {
        match self {
            Self::Dispatcher => dispatcher::NAMES,
            Self::Unit => unit::NAMES,
            Self::OcmDma => ocm_dma::NAMES,
            Self::SystemDma => system_dma::NAMES,
            Self::Core(UnitKind::Conv) => conv_core::NAMES,
            Self::Core(UnitKind::Teng) => teng_core::NAMES,
            Self::Core(UnitKind::Sdma) => sdma_core::NAMES,
            Self::Core(UnitKind::Dau) => dau_core::NAMES,
        }
    }

    pub fn name(self, addr: u8) -> Option<String> {
        let known = self.names().iter().find(|(a, _)| *a == addr);
        known.map(|(_, name)| name.to_ascii_lowercase())
    }

    pub fn address(self, name: &str) -> Option<u8> {
        let known = self
            .names()
            .iter()
            .find(|(_, n)| n.to_ascii_lowercase() == name);
        known.map(|(addr, _)| *addr)
    }
}
