//! DRAM as a set of transfers that share one rate.

use super::cost::BEAT_BYTES;

/// Transfer in progress. `owner` comes back when the transfer is complete.
#[derive(Clone, Debug)]
struct Flow<T> {
    owner: T,
    bytes_left: f64,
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

    /// Each transfer gets an equal share of the rate, up to the rate of its port.
    fn share(&self) -> f64 {
        (self.rate / self.flows.len() as f64).min(BEAT_BYTES as f64)
    }

    fn advance(&mut self, now: f64) {
        if !self.flows.is_empty() {
            let elapsed = now - self.updated;
            let moved = self.share() * elapsed;
            for flow in &mut self.flows {
                flow.bytes_left -= moved;
            }
            self.busy += elapsed;
        }
        self.updated = now;
    }

    /// `cost` is the time of the transfer, in bytes at the full rate.
    pub fn add(&mut self, now: f64, owner: T, bytes: f64, cost: f64) {
        self.advance(now);
        self.bytes_moved += bytes;
        self.flows.push(Flow {
            owner,
            bytes_left: cost,
        });
    }

    /// Time of the next completion if no transfer starts before it.
    pub fn next_done(&self) -> Option<f64> {
        let mut least = None::<f64>;
        for flow in &self.flows {
            least = Some(least.map_or(flow.bytes_left, |l| l.min(flow.bytes_left)));
        }
        least.map(|bytes| self.updated + bytes.max(0.0) / self.share())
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
    use super::*;

    #[test]
    fn transfers_share_the_rate_and_speed_up_when_one_completes() {
        let mut dram = Dram::new(40.0);
        dram.add(0.0, 'a', 200.0, 200.0);
        dram.add(0.0, 'b', 520.0, 520.0);
        assert_eq!(dram.next_done(), Some(10.0));
        assert_eq!(dram.take_done(10.0), ['a']);
        // 'b' has 320 bytes left and now moves at the port rate of 32.
        assert_eq!(dram.next_done(), Some(20.0));
        assert_eq!(dram.take_done(20.0), ['b']);
        assert_eq!(dram.bytes_moved, 720.0);
    }
}
