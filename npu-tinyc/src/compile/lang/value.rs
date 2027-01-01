//! Values of the kernel language.

use super::jobs::S32;
use super::parse::Element;
use crate::asm::ChipAddress;
use crate::compile::kernel::{Loop, TensorId, View, BEAT_BYTES};

/// Elements at equal distances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim {
    pub count: u32,
    pub stride_bits: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// An input or output, with its index.
    Dram(usize),
    /// The input or output with this index in the memory of another chip.
    OnChip(usize, u8),
    /// A constant, with its index.
    Constant(usize),
    /// Data in DRAM. Its pointer is in a tensor, at this OCM address.
    At(TensorId, u32),
    /// Data in DRAM. A tensor has the number of bytes to it, at this OCM address.
    From(RowsOf, TensorId, u32),
    /// Rows of data in DRAM that a list in OCM selects.
    Selected(Selection),
    Ocm(TensorId),
}

/// The DRAM tensor of a selection or of a start. The values are the same as in `Place`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsOf {
    Dram(usize),
    Constant(usize),
    At(TensorId, u32),
}

impl RowsOf {
    pub fn place(self) -> Place {
        match self {
            Self::Dram(argument) => Place::Dram(argument),
            Self::Constant(index) => Place::Constant(index),
            Self::At(tensor, pointer_at) => Place::At(tensor, pointer_at),
        }
    }
}

/// The first dimension of the slice is the list of `order`. Its stride is from one row of the
/// DRAM tensor to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    pub rows_of: RowsOf,
    /// The tensor with a number of bytes to row 0, and its OCM address.
    pub start: Option<(TensorId, u32)>,
    pub order: TensorId,
    pub order_at: u32,
    pub count: u32,
    /// Rows of the DRAM tensor.
    pub total: u32,
}

/// A tensor, or a part of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    pub place: Place,
    pub element: Element,
    /// Bits from the start of OCM, or from the start of the DRAM tensor.
    pub start_bits: u64,
    pub dims: Vec<Dim>,
}

/// The dimensions of a tensor without space between its elements.
pub fn dense(element: Element, shape: &[u32]) -> Vec<Dim> {
    let mut stride_bits = u64::from(element.bits());
    let mut dims = Vec::new();
    for &count in shape.iter().rev() {
        dims.push(Dim { count, stride_bits });
        stride_bits *= u64::from(count);
    }
    dims.reverse();
    dims
}

pub fn whole_bytes(bits: u64) -> Result<u32, String> {
    if !bits.is_multiple_of(8) {
        return Err("a part of a tensor must have full bytes".into());
    }
    u32::try_from(bits / 8).map_err(|_| "the part is too large".into())
}

/// Bytes from one line to the next. The registers have a sign and 32 bits.
fn distance(bits: u64) -> Result<u32, String> {
    match whole_bytes(bits)? {
        bytes if i32::try_from(bytes).is_ok() => Ok(bytes),
        _ => Err("the distance between two lines must be less than 2 GB".into()),
    }
}

impl Slice {
    pub fn shape(&self) -> Vec<u32> {
        self.dims.iter().map(|d| d.count).collect()
    }

    pub fn elements(&self) -> u64 {
        self.dims.iter().map(|d| u64::from(d.count)).product()
    }

    pub fn address(&self) -> Result<u32, String> {
        if !self.start_bits.is_multiple_of(8) {
            return Err("a part of a tensor must start at a full byte".into());
        }
        // The address register has 32 bits. Loops, lists and loaded starts can go farther.
        u32::try_from(self.start_bits / 8).map_err(|_| {
            "a part can start at most 4 GB after the start of its tensor: \
             use a list of rows or a start in OCM"
                .into()
        })
    }

    pub fn ocm(&self) -> Result<TensorId, String> {
        match self.place {
            Place::Ocm(id) => Ok(id),
            Place::Dram(_)
            | Place::OnChip(..)
            | Place::Constant(_)
            | Place::At(..)
            | Place::From(..)
            | Place::Selected(_) => {
                Err("a unit can use only data in OCM: use load or store".into())
            }
        }
    }

    /// The same data with another shape. The element can be different, but not the number of bits.
    pub fn reshape(self, element: Element, shape: &[u32]) -> Result<Self, String> {
        self.line()?;
        let bits = |element: Element, count: u64| u64::from(element.bits()) * count;
        let wanted = shape.iter().map(|&n| u64::from(n)).product();
        if bits(element, wanted) != bits(self.element, self.elements()) {
            return Err(format!(
                "{}{shape:?} is not all data of {}{:?}",
                element.name(),
                self.element.name(),
                self.shape()
            ));
        }
        if !self.start_bits.is_multiple_of(element.bits().into()) {
            return Err(format!(
                "the data does not start at a full {} element",
                element.name()
            ));
        }
        Ok(Self {
            element,
            dims: dense(element, shape),
            ..self
        })
    }

    /// The place of data with this address. An address is two s32 elements in OCM, with the low
    /// half first. As in the pointers of the runtime, it is the physical address divided by 32.
    pub fn pointer(&self) -> Result<Place, String> {
        let view = self.line()?;
        if self.element != S32 || self.elements() != 2 || !view.address.is_multiple_of(8) {
            return Err("an address must be two s32 elements, such as addresses[0, :]".into());
        }
        Ok(Place::At(self.ocm()?, view.address))
    }

    /// Data of this DRAM tensor that starts after the number of bytes in `start`.
    pub fn after(&self, start: &Slice) -> Result<Place, String> {
        let rows_of = match self.place {
            Place::Dram(argument) => RowsOf::Dram(argument),
            Place::Constant(index) => RowsOf::Constant(index),
            Place::At(tensor, pointer_at) => RowsOf::At(tensor, pointer_at),
            _ => return Err("a start can add only to data in DRAM".into()),
        };
        let view = start.line()?;
        if start.element != S32 || start.elements() != 1 || !view.address.is_multiple_of(4) {
            return Err("a start must be one s32 element, such as starts[0]".into());
        }
        Ok(Place::From(rows_of, start.ocm()?, view.address))
    }

    /// The rows of this DRAM tensor with the numbers in `order`. The first dimension has them.
    pub fn select(mut self, order: &Slice, total: u32) -> Result<Self, String> {
        let (rows_of, start) = match self.place {
            Place::Dram(argument) => (RowsOf::Dram(argument), None),
            Place::Constant(index) => (RowsOf::Constant(index), None),
            Place::At(tensor, pointer_at) => (RowsOf::At(tensor, pointer_at), None),
            Place::From(rows_of, start, start_at) => (rows_of, Some((start, start_at))),
            _ => return Err("a list can select rows only from data in DRAM".into()),
        };
        let list = order.line()?;
        if order.element != S32 || !list.address.is_multiple_of(BEAT_BYTES) {
            return Err("the numbers of rows must be a loaded s32 tensor".into());
        }
        if !list.line_bytes.is_multiple_of(BEAT_BYTES) {
            return Err("the number of selected rows must be a multiple of 8".into());
        }
        let selection = Selection {
            rows_of,
            start,
            order: order.ocm()?,
            order_at: list.address,
            count: list.line_bytes / size_of::<u32>() as u32,
            total,
        };
        self.place = Place::Selected(selection);
        let (_, row_bytes, stride) = self.selected_row()?;
        let all_full = [self.address()?, row_bytes, stride]
            .iter()
            .all(|bytes| bytes.is_multiple_of(BEAT_BYTES));
        if !all_full {
            return Err(format!(
                "a selected row must have full beats of {BEAT_BYTES} bytes"
            ));
        }
        Ok(self)
    }

    /// The slice, with the place of the DRAM tensor that it selects rows of.
    pub fn whole(&self) -> Self {
        let place = match self.place {
            Place::Selected(selection) => match selection.start {
                Some((start, start_at)) => Place::From(selection.rows_of, start, start_at),
                None => selection.rows_of.place(),
            },
            other => other,
        };
        Self {
            place,
            ..self.clone()
        }
    }

    /// The address of row 0, the bytes of a row, and the bytes from one row to the next.
    pub fn selected_row(&self) -> Result<(u32, u32, u32), String> {
        let (rows, row) = self.dims.split_first().ok_or("a selection has no rows")?;
        let row = Self {
            dims: row.to_vec(),
            ..self.clone()
        };
        let stride = distance(rows.stride_bits)?;
        Ok((self.address()?, row.line()?.line_bytes, stride))
    }

    /// Dimensions that have more than one element.
    fn used_dims(&self) -> Vec<Dim> {
        self.dims.iter().copied().filter(|d| d.count > 1).collect()
    }

    /// Dimensions after the last space between elements. All dimensions are in `used_dims`.
    fn joined(&self) -> usize {
        let mut next = u64::from(self.element.bits());
        let mut joined = 0;
        for dim in self.used_dims().iter().rev() {
            if dim.stride_bits != next {
                break;
            }
            next *= u64::from(dim.count);
            joined += 1;
        }
        joined
    }

    /// A view with one line for the last `joined` of the used dimensions.
    fn view(&self, joined: usize) -> Result<View, String> {
        let mut dims = self.used_dims();
        let line = dims.split_off(dims.len() - joined);
        let elements: u64 = line.iter().map(|d| u64::from(d.count)).product();
        let mut loops = Vec::new();
        for dim in dims.iter().rev() {
            loops.push(Loop {
                stride: distance(dim.stride_bits)?,
                count: dim.count,
            });
        }
        Ok(View {
            address: self.address()?,
            line_bytes: whole_bytes(elements * u64::from(self.element.bits()))?,
            loops,
        })
    }

    /// One line for each row. The last dimension is the row.
    pub fn rows(&self) -> Result<View, String> {
        let row = self.dims.last().map_or(1, |d| d.count);
        let joined = usize::from(row > 1);
        if self.joined() < joined {
            return Err("the elements of a row must be next to each other".into());
        }
        self.view(joined)
    }

    /// All data in one line.
    pub fn line(&self) -> Result<View, String> {
        let view = self.view(self.joined())?;
        if !view.loops.is_empty() {
            return Err("the data must be in one block without spaces".into());
        }
        Ok(view)
    }
}

/// Give an error if a copy from one part to the other is not possible.
pub fn same_sizes(from: &Slice, to: &Slice) -> Result<(), String> {
    let sizes = |slice: &Slice| -> Vec<u32> { slice.used_dims().iter().map(|d| d.count).collect() };
    if sizes(from) != sizes(to) || from.element != to.element {
        return Err(format!(
            "a copy from {}{:?} to {}{:?} is not possible",
            from.element.name(),
            from.shape(),
            to.element.name(),
            to.shape()
        ));
    }
    Ok(())
}

/// Views for a copy. Both have the longest lines that are possible.
pub fn copy_views(from: &Slice, to: &Slice) -> Result<(View, View), String> {
    same_sizes(from, to)?;
    let joined = from.joined().min(to.joined());
    Ok((from.view(joined)?, to.view(joined)?))
}

#[derive(Clone, Debug)]
pub enum Value {
    Int(i64),
    Float(f32),
    Range(i64, i64),
    List(Vec<f32>),
    Tensor(Slice),
    Signal(ChipAddress),
    /// Signals with one name, and the number of them.
    Signals(String, u32),
    /// Tensors with one name. An empty position has no tensor yet.
    Array(Vec<Option<Slice>>),
    /// A kept tensor, before the kernel has its segments.
    Later,
}

impl Value {
    pub fn int(&self) -> Result<i64, String> {
        match self {
            Self::Int(value) => Ok(*value),
            _ => Err(format!("expected an integer, not {}", self.kind())),
        }
    }

    pub fn size(&self) -> Result<u32, String> {
        let value = self.int()?;
        u32::try_from(value).map_err(|_| format!("{value} is not a valid size"))
    }

    pub fn tensor(self) -> Result<Slice, String> {
        match self {
            Self::Tensor(slice) => Ok(slice),
            _ => Err(format!("expected a tensor, not {}", self.kind())),
        }
    }

    pub fn signal(self) -> Result<ChipAddress, String> {
        match self {
            Self::Signal(signal) => Ok(signal),
            _ => Err(format!("expected a signal, not {}", self.kind())),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::Int(_) => "an integer",
            Self::Float(_) => "a number with a fraction",
            Self::Range(..) => "a range",
            Self::List(_) => "a list",
            Self::Tensor(_) => "a tensor",
            Self::Later => "a tensor of a segment",
            Self::Array(_) => "an array of tensors",
            Self::Signal(_) => "a signal",
            Self::Signals(..) => "an array of signals",
        }
    }
}
