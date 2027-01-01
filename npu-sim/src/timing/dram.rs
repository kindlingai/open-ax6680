//! DRAM as a set of transfers that share the rates of its channels.

use super::cost::{Costs, BEAT_BYTES};

/// Channels of the DRAM. Address bits 9 to 11 select one.
const CHANNELS: usize = 8;
const CHANNEL_BYTES: u64 = 512;
/// The channels repeat after this number of beats.
const PERIOD: usize = CHANNELS * (CHANNEL_BYTES / BEAT_BYTES) as usize;

/// The part of a transfer that each channel has. The sum is 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channels([f64; CHANNELS]);

impl Channels {
    /// For rows at any address.
    pub const EVEN: Self = Self([1.0 / CHANNELS as f64; CHANNELS]);

    /// `loops` has the stride and the number of iterations of each loop. All sizes are in bytes.
    pub fn of_lines(address: u64, line_bytes: u64, loops: &[(i32, u64)]) -> Self {
        let beat = |bytes: u64| (bytes / BEAT_BYTES) as usize % PERIOD;
        let mut starts = [0.0; PERIOD];
        starts[beat(address)] = 1.0;
        for &(stride, count) in loops.iter().filter(|(_, count)| *count > 1) {
            // Two's complement keeps the position in a period.
            starts = repeat(&starts, beat(i64::from(stride) as u64), count);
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

/// Banks of all channels. Address bits 9 to 18 select one, and the bits above select its row.
const BANKS: u64 = 1024;

/// Time of a transfer that waits for the rows of the banks. Each bank must complete a row before
/// it opens the next one.
pub fn row_changes(address: u64, line_bytes: u64, loops: &[(i32, u64)], costs: &Costs) -> f64 {
    let line_time = costs.dram_time(1, line_bytes) / BEAT_BYTES as f64;
    let length = |&(stride, count): &(i32, u64)| u64::from(stride.unsigned_abs()) * (count - 1);
    let span = loops.iter().map(length).sum::<u64>() + line_bytes;
    // Lines in such a span have no bank with two rows, or each bank has time for its row.
    if span <= (BANKS - 1) * CHANNEL_BYTES || line_time >= costs.dram_row_change {
        return 0.0;
    }
    let mut banks = vec![(None, 0.0_f64); BANKS as usize];
    let lines: u64 = loops.iter().map(|(_, count)| count).product();
    let mut now = 0.0_f64;
    for line in 0..lines {
        let (mut index, mut first) = (line, address as i64);
        for &(stride, count) in loops {
            first += i64::from(stride) * (index % count) as i64;
            index /= count;
        }
        // A line can start before the address. Whole rows of all banks keep its bank.
        let first = first.rem_euclid(1 << 48) as u64;
        let parts = first / CHANNEL_BYTES..=(first + line_bytes - 1) / CHANNEL_BYTES;
        for part in parts.clone() {
            let (row, ready) = banks[(part % BANKS) as usize];
            if row != Some(part / BANKS) {
                now = now.max(ready);
            }
        }
        for part in parts {
            let bank = &mut banks[(part % BANKS) as usize];
            if bank.0 != Some(part / BANKS) {
                *bank = (Some(part / BANKS), now + costs.dram_row_change);
            }
        }
        now += line_time;
    }
    now
}

/// Transfer in progress. `owner` comes back when the transfer is complete.
#[derive(Clone, Debug)]
struct Flow<T> {
    owner: T,
    /// Bytes that each channel must still move.
    left: [f64; CHANNELS],
    /// The transfer is not complete before this time.
    until: f64,
}

impl<T> Flow<T> {
    fn is_moved(&self) -> bool {
        self.left == [0.0; CHANNELS]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DramTransfer {
    pub bytes: f64,
    /// Time in bytes at the full rate.
    pub time: f64,
    /// Least time in cycles.
    pub least: f64,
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

    /// The rate of each transfer in each channel. A transfer asks its channels for the rate of its
    /// port, in proportion to the bytes that they must still move. A channel that cannot do all
    /// that the transfers ask gives each the same fraction. The other channels do not wait for it.
    fn rates(&self) -> Vec<[f64; CHANNELS]> {
        let mut rates = Vec::with_capacity(self.flows.len());
        let mut asked = [0.0; CHANNELS];
        for flow in &self.flows {
            let all: f64 = flow.left.iter().sum();
            let port = BEAT_BYTES as f64 / all.max(EPSILON);
            let rate = flow.left.map(|left| port * left);
            for (sum, rate) in asked.iter_mut().zip(rate) {
                *sum += rate;
            }
            rates.push(rate);
        }
        let most = self.rate / CHANNELS as f64;
        for rate in &mut rates {
            for (rate, asked) in rate.iter_mut().zip(asked) {
                *rate *= (most / asked.max(EPSILON)).min(1.0);
            }
        }
        rates
    }

    fn advance(&mut self, now: f64) {
        if !self.flows.is_empty() {
            let elapsed = now - self.updated;
            let rates = self.rates();
            for (flow, rate) in self.flows.iter_mut().zip(rates) {
                for (left, rate) in flow.left.iter_mut().zip(rate) {
                    *left -= rate * elapsed;
                    if *left <= EPSILON {
                        *left = 0.0;
                    }
                }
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
            left: transfer.channels.0.map(|part| part * transfer.bytes),
            until: now + transfer.least.max(transfer.time / BEAT_BYTES as f64),
        });
    }

    /// Time at which a channel next completes its part of a transfer, if no transfer starts
    /// before it. The rates change at this time.
    pub fn next_change(&self) -> Option<f64> {
        let mut least = None::<f64>;
        for (flow, rates) in self.flows.iter().zip(self.rates()) {
            let wait = (flow.until - self.updated).max(0.0);
            let mut time = flow.is_moved().then_some(wait);
            for (left, rate) in flow.left.iter().zip(rates) {
                if *left > 0.0 {
                    let part = left / rate;
                    time = Some(time.map_or(part, |t| t.min(part)));
                }
            }
            let time = time.unwrap_or(0.0);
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
            if self.flows[i].is_moved() && self.flows[i].until <= now + EPSILON {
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
            least: 0.0,
            channels,
        }
    }

    #[test]
    fn transfers_share_the_rate_and_speed_up_when_one_completes() {
        let mut dram = Dram::new(40.0);
        let all = Channels::of_lines(0, 4096, &[]);
        dram.add(0.0, 'a', &transfer(200.0, all));
        dram.add(0.0, 'b', &transfer(520.0, all));
        assert_eq!(dram.next_change(), Some(10.0));
        assert_eq!(dram.take_done(10.0), ['a']);
        // 'b' has 320 bytes left and now moves at the port rate of 32.
        assert_eq!(dram.next_change(), Some(20.0));
        assert_eq!(dram.take_done(20.0), ['b']);
        assert_eq!(dram.bytes_moved, 720.0);
    }

    #[test]
    fn rows_of_one_bank_wait_for_each_other() {
        // Measured time for each line of 256 bytes. The other lines take 8 ns or less.
        let costs = Costs::MAIX2027;
        for (stride, measured) in [(1 << 17, 16.0), (1 << 18, 32.0), (1 << 19, 64.0)] {
            let time = row_changes(0, 256, &[(stride, 256)], &costs) / 256.0;
            assert!((time / measured - 1.0).abs() < 0.05, "{stride}: {time}");
        }
        assert_eq!(row_changes(0, 256, &[(1 << 10, 256)], &costs), 0.0);
        let ahead = row_changes(0, 256, &[(1 << 19, 256)], &costs);
        assert_eq!(row_changes(0, 256, &[(-(1 << 19), 256)], &costs), ahead);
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
            let costs = Costs::MAIX2027;
            let mut dram = Dram::new(costs.dram_bytes);
            let lines = 1024;
            let time = costs.dram_time(lines, 256);
            let channels = Channels::of_lines(0, 256, &[(stride, lines)]);
            for sdma in 0..2 * cores {
                dram.add(0.0, sdma, &transfer(time, channels));
            }
            let time = dram.next_change().expect("transfers");
            let rate = (2 * cores * lines * 256) as f64 / time;
            assert!((rate / measured - 1.0).abs() < 0.16, "{stride}: {rate}");
        }
        let odd = Channels::of_lines(0, 256, &[(4096 + 256, 1024)]);
        assert_eq!(odd, Channels::of_lines(512, 4096, &[]));
    }
}
