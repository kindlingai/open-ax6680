//! Values of the kernel language.

use super::jobs::S32;
use super::parse::Element;
use crate::asm::ChipAddress;
use crate::compile::kernel::{Loop, TensorId, View};

/// Elements at equal distances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim {
    pub count: u32,
    pub stride_bits: u32,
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
    Ocm(TensorId),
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
    let mut stride_bits = element.bits();
    let mut dims = Vec::new();
    for &count in shape.iter().rev() {
        dims.push(Dim { count, stride_bits });
        stride_bits *= count;
    }
    dims.reverse();
    dims
}

fn whole_bytes(bits: u32) -> Result<u32, String> {
    if !bits.is_multiple_of(8) {
        return Err("a part of a tensor must have full bytes".into());
    }
    Ok(bits / 8)
}

impl Slice {
    pub fn shape(&self) -> Vec<u32> {
        self.dims.iter().map(|d| d.count).collect()
    }

    pub fn elements(&self) -> u32 {
        self.dims.iter().map(|d| d.count).product()
    }

    pub fn address(&self) -> Result<u32, String> {
        if !self.start_bits.is_multiple_of(8) {
            return Err("a part of a tensor must start at a full byte".into());
        }
        u32::try_from(self.start_bits / 8).map_err(|_| "the address is too large".into())
    }

    pub fn ocm(&self) -> Result<TensorId, String> {
        match self.place {
            Place::Ocm(id) => Ok(id),
            Place::Dram(_) | Place::OnChip(..) | Place::Constant(_) | Place::At(..) => {
                Err("a unit can use only data in OCM: use load or store".into())
            }
        }
    }

    /// The same data with another shape.
    pub fn reshape(self, element: Element, shape: &[u32]) -> Result<Self, String> {
        self.line()?;
        if element != self.element || shape.iter().product::<u32>() != self.elements() {
            return Err(format!(
                "{}{shape:?} is not all data of {}{:?}",
                element.name(),
                self.element.name(),
                self.shape()
            ));
        }
        let dims = dense(element, shape);
        Ok(Self { dims, ..self })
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

    /// Dimensions that have more than one element.
    fn used_dims(&self) -> Vec<Dim> {
        self.dims.iter().copied().filter(|d| d.count > 1).collect()
    }

    /// Dimensions after the last space between elements. All dimensions are in `used_dims`.
    fn joined(&self) -> usize {
        let mut next = self.element.bits();
        let mut joined = 0;
        for dim in self.used_dims().iter().rev() {
            if dim.stride_bits != next {
                break;
            }
            next *= dim.count;
            joined += 1;
        }
        joined
    }

    /// A view with one line for the last `joined` of the used dimensions.
    fn view(&self, joined: usize) -> Result<View, String> {
        let mut dims = self.used_dims();
        let line = dims.split_off(dims.len() - joined);
        let elements: u32 = line.iter().map(|d| d.count).product();
        let mut loops = Vec::new();
        for dim in dims.iter().rev() {
            loops.push(Loop {
                stride: whole_bytes(dim.stride_bits)?,
                count: dim.count,
            });
        }
        Ok(View {
            address: self.address()?,
            line_bytes: whole_bytes(elements * self.element.bits())?,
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
            Self::Array(_) => "an array of tensors",
            Self::Signal(_) => "a signal",
            Self::Signals(..) => "an array of signals",
        }
    }
}
