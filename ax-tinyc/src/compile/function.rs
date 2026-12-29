//! Tables for the TENG units, which calculate a function of one variable by interpolation.

/// A function between `-RANGE` and `RANGE`. It is linear outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Function {
    Silu,
    Sigmoid,
}

const SEGMENTS: usize = 16;
/// Points at equal distances in each segment.
const POINTS: usize = 32;
const RANGE: f64 = 10.0;
/// Inputs and outputs of the table are 24-bit integers: `ZERO + value * ONE`.
const ZERO: i64 = 1 << 23;
const ONE: f64 = (1 << 19) as f64;
/// The table has `POINTS / width` of each segment as an integer with this number of fraction bits.
const RATE_BITS: u32 = 32;
/// Bytes of a table: starts and rates of the segments, points, and ends of the segments.
pub(super) const TABLE_BYTES: u32 = ((4 + 4 + 3) * SEGMENTS + 3 * SEGMENTS * POINTS) as u32;

/// The straight lines outside the table.
pub(super) struct Outside {
    pub slopes: [f32; 2],
    /// Limits of the table, and the values there.
    pub low: (f32, f32),
    pub high: (f32, f32),
}

fn fixed(value: f64) -> i64 {
    ZERO + (value * ONE).round() as i64
}

fn real(fixed: i64) -> f64 {
    (fixed - ZERO) as f64 / ONE
}

impl Function {
    /// The function with this name in the kernel language.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "silu" => Some(Self::Silu),
            "sigmoid" => Some(Self::Sigmoid),
            _ => None,
        }
    }

    fn value(self, x: f64) -> f64 {
        match self {
            Self::Silu => x / (1.0 + (-x).exp()),
            Self::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        }
    }

    pub fn outside(self) -> Outside {
        let slopes = match self {
            Self::Silu => [0.0, 1.0],
            Self::Sigmoid => [0.0, 0.0],
        };
        // The table does not include its high limit.
        let high = f32::from_bits((RANGE as f32).to_bits() - 16);
        let value = |x: f32| real(fixed(self.value(f64::from(x)))) as f32;
        let low = -RANGE as f32;
        Outside {
            slopes,
            low: (low, value(low)),
            high: (high, value(high)),
        }
    }

    /// Limits of the segments. The error of interpolation is almost equal in all segments.
    fn limits(self) -> [i64; SEGMENTS + 1] {
        const STEPS: usize = 20_000;
        const STEP: f64 = 2.0 * RANGE / STEPS as f64;
        /// A segment must not be too wide where the function is almost linear.
        const MIN_CURVE: f64 = 1e-3;
        let mut sums = vec![0.0];
        let mut sum = 0.0;
        for step in 0..STEPS {
            let x = -RANGE + (step as f64 + 0.5) * STEP;
            let [before, at, after] = [x - STEP, x, x + STEP].map(|x| self.value(x));
            let curve = (before - 2.0 * at + after).abs() / (STEP * STEP);
            sum += (curve + MIN_CURVE).sqrt();
            sums.push(sum);
        }
        let mut limits = [fixed(RANGE); SEGMENTS + 1];
        for (segment, limit) in limits.iter_mut().take(SEGMENTS).enumerate() {
            let share = sum * segment as f64 / SEGMENTS as f64;
            let step = sums.partition_point(|&s| s < share);
            *limit = fixed(-RANGE + step as f64 * STEP);
        }
        limits
    }

    pub fn table(self) -> Vec<u8> {
        let limits = self.limits();
        let mut out = Vec::new();
        for start in &limits[..SEGMENTS] {
            out.extend((*start as u32).to_le_bytes());
        }
        for pair in limits.windows(2) {
            let rate = (POINTS as f64 * (1u64 << RATE_BITS) as f64) / (pair[1] - pair[0]) as f64;
            out.extend((rate.round() as u32).to_le_bytes());
        }
        let mut point = |x: f64| {
            let bytes = (fixed(self.value(x)) as u32).to_le_bytes();
            out.extend(&bytes[..3]);
        };
        for pair in limits.windows(2) {
            let (start, end) = (real(pair[0]), real(pair[1]));
            for index in 0..POINTS {
                point(start + (end - start) * index as f64 / POINTS as f64);
            }
        }
        for end in &limits[1..] {
            point(real(*end));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Interpolate as the hardware does.
    fn interpolate(table: &[u8], x: f64) -> f64 {
        let word = |at: usize| u32::from_le_bytes(table[at..at + 4].try_into().expect("4 bytes"));
        let point = |index: usize| {
            let at = 8 * SEGMENTS + 3 * index;
            real(i64::from(u32::from_le_bytes([
                table[at],
                table[at + 1],
                table[at + 2],
                0,
            ])))
        };
        let x = fixed(x) as u32;
        let next = (0..SEGMENTS).position(|s| word(4 * s) > x);
        let segment = next.map_or(SEGMENTS, |n| n) - 1;
        let offset = u64::from(x - word(4 * segment));
        let at = offset * u64::from(word(4 * (SEGMENTS + segment)));
        let index = (at >> RATE_BITS) as usize;
        let part = at as u32 as f64 / (1u64 << RATE_BITS) as f64;
        let low = point(segment * POINTS + index);
        let high = match index + 1 {
            POINTS => point(SEGMENTS * POINTS + segment),
            next => point(segment * POINTS + next),
        };
        low + (high - low) * part
    }

    #[test]
    fn interpolation_agrees_with_the_function() {
        for function in [Function::Silu, Function::Sigmoid] {
            let table = function.table();
            assert_eq!(table.len(), TABLE_BYTES as usize);
            let mut worst = 0.0f64;
            for step in 0..100_000 {
                let x = -RANGE + step as f64 * RANGE / 50_000.0;
                let error = interpolate(&table, x) - function.value(x);
                worst = worst.max(error.abs());
            }
            assert!(worst < 1e-4, "{function:?}: {worst}");
        }
    }
}
