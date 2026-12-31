//! DRAM as a set of transfers that share the rates of its channels.

use super::cost::BEAT_BYTES;

/// Channels of the DRAM. Address bits 9 to 11 select one.
const CHANNELS: usize = 8;
const CHANNEL_BYTES: u64 = 512;
/// The channels repeat after this number of beats.
const PERIOD: usize = CHANNELS * (CHANNEL_BYTES / BEAT_BYTES) as usize;

/// The part of a transfer that each channel has. The sum is 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channels([f64; CHANNELS]);

impl Channels {
    /// `loops` has the stride and the number of iterations of each loop. All sizes are in bytes.
    pub fn of_lines(address: u64, line_bytes: u64, loops: &[(u64, u64)]) -> Self {
        let beat = |bytes: u64| (bytes / BEAT_BYTES) as usize % PERIOD;
        let mut starts = [0.0; PERIOD];
        starts[beat(address)] = 1.0;
        for &(stride, count) in loops.iter().filter(|(_, count)| *count > 1) {
            starts = repeat(&starts, beat(stride), count);
        }
        let beats = repeat(&starts, 1, line_bytes.div_ceil(BEAT_BYTES));
        let total: f64 = beats.iter().sum();
        let mut parts = [0.0; CHANNELS];
        for (part, beats) in parts.iter_mut().zip(beats.chunks(PERIOD / CHANNELS)) {
            *part = beats.iter().sum::<f64>() / total;
        }
        Self(parts)
    }
}

/// The number of times that each position occurs if all positions occur `count` times.
fn repeat(positions: &[f64; PERIOD], stride: usize, count: u64) -> [f64; PERIOD] {
    let mut out = [0.0; PERIOD];
    let (rounds, rest) = (count / PERIOD as u64, count % PERIOD as u64);
    for (at, times) in positions.iter().enumerate().filter(|(_, n)| **n > 0.0) {
        for i in 0..PERIOD.min(count as usize) {
            let here = rounds + u64::from((i as u64) < rest);
            out[(at + i * stride) % PERIOD] += times * here as f64;
        }
    }
    out
}

/// Transfer in progress. `owner` comes back when the transfer is complete.
#[derive(Clone, Debug)]
struct Flow<T> {
    owner: T,
    bytes_left: f64,
    channels: Channels,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DramTransfer {
    pub bytes: f64,
    /// Time in bytes at the full rate.
    pub time: f64,
    pub channels: Channels,
}

#[derive(Clone, Debug)]
pub struct Dram<T> {
    rate: f64,
    flows: Vec<Flow<T>>,
    updated: f64,
    pub bytes_moved: f64,
    pub busy: f64,
}

/// Bytes below this count are rounding error.
const EPSILON: f64 = 1e-6;

impl<T> Dram<T> {
    pub fn new(rate: f64) -> Self {
        Self {
            rate,
            flows: Vec::new(),
            updated: 0.0,
            bytes_moved: 0.0,
            busy: 0.0,
        }
    }

    /// The rate of each transfer, up to the rate of its port. The transfers of a channel get equal
    /// parts of its rate, and one that needs less leaves the remainder to the others. A transfer
    /// is as fast as its slowest channel lets it be.
    fn rates(&self) -> Vec<f64> {
        let mut rates = vec![BEAT_BYTES as f64; self.flows.len()];
        for channel in 0..CHANNELS {
            let mut needs = Vec::new();
            for (at, flow) in self.flows.iter().enumerate() {
                let part = flow.channels.0[channel];
                if part > 0.0 {
                    needs.push((rates[at] * part, at, part));
                }
            }
            needs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut left = self.rate / CHANNELS as f64;
            for (i, &(need, at, part)) in needs.iter().enumerate() {
                let share = left / (needs.len() - i) as f64;
                if need > share {
                    rates[at] = share / part;
                }
                left -= need.min(share);
            }
        }
        rates
    }

    fn advance(&mut self, now: f64) {
        if !self.flows.is_empty() {
            let elapsed = now - self.updated;
            let rates = self.rates();
            for (flow, rate) in self.flows.iter_mut().zip(rates) {
                flow.bytes_left -= rate * elapsed;
            }
            self.busy += elapsed;
        }
        self.updated = now;
    }

    pub fn add(&mut self, now: f64, owner: T, transfer: &DramTransfer) {
        self.advance(now);
        self.bytes_moved += transfer.bytes;
        self.flows.push(Flow {
            owner,
            bytes_left: transfer.time,
            channels: transfer.channels,
        });
    }

    /// Time of the next completion if no transfer starts before it.
    pub fn next_done(&self) -> Option<f64> {
        let mut least = None::<f64>;
        for (flow, rate) in self.flows.iter().zip(self.rates()) {
            let time = flow.bytes_left.max(0.0) / rate;
            least = Some(least.map_or(time, |l| l.min(time)));
        }
        least.map(|time| self.updated + time)
    }

    /// Remove the transfers that are complete at `now`.
    pub fn take_done(&mut self, now: f64) -> Vec<T> {
        self.advance(now);
        let mut done = Vec::new();
        let mut i = 0;
        while i < self.flows.len() {
            if self.flows[i].bytes_left <= EPSILON {
                done.push(self.flows.remove(i).owner);
            } else {
                i += 1;
            }
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::super::cost::Costs;
    use super::*;

    fn transfer(time: f64, channels: Channels) -> DramTransfer {
        DramTransfer {
            bytes: time,
            time,
            channels,
        }
    }

    #[test]
    fn transfers_share_the_rate_and_speed_up_when_one_completes() {
        let mut dram = Dram::new(40.0);
        let all = Channels::of_lines(0, 4096, &[]);
        dram.add(0.0, 'a', &transfer(200.0, all));
        dram.add(0.0, 'b', &transfer(520.0, all));
        assert_eq!(dram.next_done(), Some(10.0));
        assert_eq!(dram.take_done(10.0), ['a']);
        // 'b' has 320 bytes left and now moves at the port rate of 32.
        assert_eq!(dram.next_done(), Some(20.0));
        assert_eq!(dram.take_done(20.0), ['b']);
        assert_eq!(dram.bytes_moved, 720.0);
    }

    #[test]
    fn a_stride_can_leave_channels_without_work() {
        // Measured GB/s of loads with lines of 256 bytes.
        for (cores, stride, measured) in [
            (4, 1024, 93.5),
            (4, 2048, 51.6),
            (4, 4096, 27.75),
            (1, 2048, 46.7),
            (1, 4096, 25.5),
        ] {
            let costs = Costs::AX8860P;
            let mut dram = Dram::new(costs.dram_bytes);
            let lines = 1024;
            let time = costs.dram_time(lines, 256);
            let channels = Channels::of_lines(0, 256, &[(stride, lines)]);
            for sdma in 0..2 * cores {
                dram.add(0.0, sdma, &transfer(time, channels));
            }
            let time = dram.next_done().expect("transfers");
            let rate = (2 * cores * lines * 256) as f64 / time;
            assert!((rate / measured - 1.0).abs() < 0.16, "{stride}: {rate}");
        }
        let odd = Channels::of_lines(0, 256, &[(4096 + 256, 1024)]);
        assert_eq!(odd, Channels::of_lines(512, 4096, &[]));
    }
}
