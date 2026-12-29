//! Tensors, jobs and OCM allocation of a kernel for one core.

use crate::isa::EuId;

pub const BEAT_BYTES: u32 = 32;
/// OCM for tensors. The microcode uses the addresses below it.
pub const OCM_START: u32 = 0x65c00;
pub const OCM_END: u32 = 0x70_0000;
/// Tensors that fit go in the last part of OCM, away from the weights.
const SMALL_START: u32 = 0x6f_8000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DramAddress {
    /// Index in the table of DRAM pointers.
    pub pointer: u32,
    /// OCM address of a loaded byte offset that the runtime supplies.
    pub offset_at: Option<u32>,
    pub crc: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop {
    pub stride: u32,
    pub count: u32,
}

/// Lines of bytes in nested loops. The first loop is the innermost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub address: u32,
    pub line_bytes: u32,
    pub loops: Vec<Loop>,
}

impl View {
    pub fn line(address: u32, bytes: u32) -> Self {
        Self {
            address,
            line_bytes: bytes,
            loops: Vec::new(),
        }
    }

    /// `rows` lines. A single row has no stride.
    pub fn rows(address: u32, line_bytes: u32, stride: u32, rows: u32) -> Self {
        let mut view = Self::line(address, line_bytes);
        if rows > 1 {
            view.loops.push(Loop {
                stride,
                count: rows,
            });
        }
        view
    }

    pub fn lines(&self) -> u32 {
        self.loops.iter().map(|l| l.count).product()
    }

    pub fn beats(&self) -> u32 {
        self.lines() * self.line_bytes.div_ceil(BEAT_BYTES)
    }

    pub fn bytes(&self) -> u32 {
        self.beats() * BEAT_BYTES
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TensorId(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub id: TensorId,
    pub address: u32,
}

/// Data that a job reads from one OCM tensor.
#[derive(Clone, Debug)]
pub struct Read {
    pub tensor: TensorId,
    pub view: View,
}

#[derive(Clone, Debug)]
pub struct Write {
    pub tensor: TensorId,
    pub view: View,
}

/// Position of a product in the chain that covers all input channels of an output.
#[derive(Clone, Debug)]
pub enum Pass {
    /// The only product of its outputs.
    Whole,
    /// Writes partial sums.
    First,
    /// Adds to the partial sums in its output tensor.
    Middle,
    /// Adds the partial sums from OCM and writes the results.
    Last { sums: Read },
}

/// One weight bank of a CONV unit, then a product with it.
#[derive(Clone, Debug)]
pub struct ConvJob {
    pub pass: Pass,
    pub weights: Read,
    pub params: Read,
    pub input: Read,
    pub output: Write,
    pub batch: u32,
    pub input_channels: u32,
    pub output_channels: u32,
}

/// Replaces each byte of `codes` with its 16-bit entry of `table`.
#[derive(Clone, Debug)]
pub struct LookupJob {
    pub table: Read,
    pub codes: Read,
    pub output: Write,
}

#[derive(Clone, Debug)]
pub enum Job {
    /// `offset` is the tensor that holds the loaded byte offset of `from`.
    Load {
        from: DramAddress,
        offset: Option<TensorId>,
        source: View,
        to: Write,
    },
    Store {
        from: Read,
        to: DramAddress,
        offset: Option<TensorId>,
        target: View,
    },
    Conv(ConvJob),
    Lookup(LookupJob),
}

#[derive(Clone, Debug, Default)]
pub struct Kernel {
    /// Jobs with their units. The order must be valid for execution one by one.
    pub jobs: Vec<(EuId, Job)>,
    tensors: usize,
    small_used: u32,
    main_used: u32,
}

impl Kernel {
    pub fn tensor(&mut self, bytes: u32) -> Result<Tensor, String> {
        let bytes = bytes.next_multiple_of(BEAT_BYTES);
        let id = TensorId(self.tensors);
        self.tensors += 1;
        if SMALL_START + self.small_used + bytes <= OCM_END {
            let address = SMALL_START + self.small_used;
            self.small_used += bytes;
            return Ok(Tensor { id, address });
        }
        let address = OCM_START + self.main_used;
        self.main_used += bytes;
        if address + bytes > SMALL_START {
            return Err(format!(
                "tensors need {} bytes of OCM, but {} are available",
                self.main_used,
                SMALL_START - OCM_START
            ));
        }
        Ok(Tensor { id, address })
    }

    /// At most `count` groups of tensors with the sizes in `bytes`, as many as fit in the main
    /// part of OCM. A job can write new data to a tensor again when no SDMA job reads the old
    /// data.
    pub fn groups_that_fit(
        &mut self,
        bytes: &[u32],
        count: u32,
    ) -> Result<Vec<Vec<Tensor>>, String> {
        let free = SMALL_START - OCM_START - self.main_used;
        let group: u32 = bytes.iter().map(|b| b.next_multiple_of(BEAT_BYTES)).sum();
        let mut groups = Vec::new();
        for _ in 0..count.min((free / group).max(1)) {
            let tensors: Result<Vec<Tensor>, String> =
                bytes.iter().map(|&b| self.tensor(b)).collect();
            groups.push(tensors?);
        }
        Ok(groups)
    }
}
