//! Number formats of the units.

use crate::fp8_e4m3_to_f32;

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round to the nearest value. A tie goes to the even value.
pub fn to_bf16(value: f64) -> u16 {
    let near = value as f32;
    let bits = near.to_bits();
    if near.is_nan() {
        return (bits >> 16) as u16 | 0x40;
    }
    // Round to odd first, so that the second step does not round a value again.
    let exact = f64::from(near);
    let odd = match bits & 1 == 1 || exact == value || near.is_infinite() {
        true => bits,
        false if exact.abs() < value.abs() => bits + 1,
        false => bits - 1,
    };
    let high = (odd >> 16) as u16;
    let low = odd & 0xffff;
    high + u16::from(low > 0x8000 || (low == 0x8000 && high & 1 == 1))
}

/// Values of FP4_E2M1 codes.
pub const FP4: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Element type of a FP port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Float {
    Bf16,
    Fp32,
}

impl Float {
    pub fn bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::Fp32 => 4,
        }
    }

    pub fn read(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            Self::Bf16 => {
                let words = bytes.chunks_exact(2);
                let words = words.map(|b| u16::from_le_bytes([b[0], b[1]]));
                words.map(bf16_to_f32).collect()
            }
            Self::Fp32 => {
                let words = bytes.chunks_exact(4);
                let word = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("4 bytes"));
                words.map(word).collect()
            }
        }
    }

    pub fn write(self, value: f64, out: &mut Vec<u8>) {
        match self {
            Self::Bf16 => out.extend(to_bf16(value).to_le_bytes()),
            Self::Fp32 => out.extend((value as f32).to_le_bytes()),
        }
    }
}

pub fn fp8(bits: u8) -> f32 {
    fp8_e4m3_to_f32(bits)
}
