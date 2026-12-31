//! Execution units, and the function of each of their instruction streams.

use crate::isa::EuId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum UnitKind {
    Conv,
    Teng,
    Sdma,
    Dau,
}

/// The function of one instruction stream of a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Port {
    ReadOcm,
    WriteOcm,
    /// SDMA source and destination streams. A register selects DRAM or OCM.
    ReadSystem,
    WriteSystem,
    Core,
}

impl UnitKind {
    pub fn of(eu: EuId) -> Result<Self, String> {
        use EuId::*;
        match eu {
            Conv0 | Conv1 | Conv2 | Conv3 => Ok(Self::Conv),
            Teng0 | Teng1 | Teng2 | Teng3 => Ok(Self::Teng),
            Sdma0 | Sdma1 => Ok(Self::Sdma),
            Dau0 | Dau1 | Dau2 | Dau3 => Ok(Self::Dau),
            Dispatcher | Cf0 => Err(format!("{} has no known streams", eu.name())),
        }
    }

    /// Name and function of each stream, in the order of the instruction FIFOs.
    pub fn streams(self) -> &'static [(&'static str, Port)] {
        use Port::*;
        match self {
            Self::Conv => &[
                ("input", ReadOcm),
                ("sums", ReadOcm),
                ("weights", ReadOcm),
                ("core", Core),
                ("output", WriteOcm),
            ],
            Self::Teng => &[
                ("in0", ReadOcm),
                ("in1", ReadOcm),
                ("in2", ReadOcm),
                ("core", Core),
                ("output", WriteOcm),
                ("output1", WriteOcm),
            ],
            Self::Sdma => &[
                ("source", ReadSystem),
                ("ocm_source", ReadOcm),
                ("core", Core),
                ("target", WriteSystem),
            ],
            Self::Dau => &[("input", ReadOcm), ("core", Core), ("output", WriteOcm)],
        }
    }

    pub fn port(self, slot: usize) -> Result<Port, String> {
        let stream = self.streams().get(slot);
        let (_, port) = stream.ok_or_else(|| format!("{self:?} has no stream {slot}"))?;
        Ok(*port)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Conv => "CONV",
            Self::Teng => "TENG",
            Self::Sdma => "SDMA",
            Self::Dau => "DAU",
        }
    }
}
