//! Transfers of the DMA streams, and the data between a stream and its unit.

use super::dram::{add_range, AddressSpace};
use super::order::{Access, Clock, Order};
use crate::timing::unit::{uses_dram, Port, Regs};
use npu_client::ADDRESS_UNIT;
use npu_tinyc::axmodel::crc32_mpeg2;
use npu_tinyc::regs::{ocm_dma, system_dma};
use std::collections::VecDeque;
use std::sync::Arc;

pub const BEAT: usize = 32;
const LOOPS: usize = 4;

/// Data that goes from a stream to its unit or back. Each line starts a new beat.
#[derive(Default)]
pub struct Fifo {
    data: Vec<u8>,
    start: usize,
    pushed: usize,
    taken: usize,
    /// The accesses that made the data, with the position after the data.
    sources: VecDeque<(usize, Arc<Clock>)>,
}

impl Fifo {
    pub fn len(&self) -> usize {
        self.data.len() - self.start
    }

    pub fn push(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
        self.data.resize(self.data.len().next_multiple_of(BEAT), 0);
        self.pushed += bytes.len().next_multiple_of(BEAT);
    }

    /// Set the accesses that made the data since the last call.
    pub fn made_after(&mut self, clock: &Clock) {
        self.sources
            .push_back((self.pushed, Arc::new(clock.clone())));
    }

    /// Take data. `clock` gets the accesses that made it.
    pub fn take(&mut self, bytes: usize, clock: &mut Clock) -> &[u8] {
        if bytes == 0 {
            return &[];
        }
        self.taken += bytes;
        while let Some((end, source)) = self.sources.front() {
            clock.join(source);
            let left = end.saturating_sub(self.taken);
            let is_last = *end >= self.taken;
            if left == 0 {
                self.sources.pop_front();
            }
            if is_last {
                break;
            }
        }
        if self.start > self.data.len() / 2 {
            self.data.drain(..self.start);
            self.start = 0;
        }
        let start = self.start;
        self.start += bytes;
        &self.data[start..self.start]
    }
}

/// How a CONV output stream combines its data with the data in OCM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Combine {
    Replace,
    AddFp32,
}

/// One transfer, from the registers of its stream.
pub struct Transfer {
    line_bytes: usize,
    address: u32,
    /// The registers have a sign.
    strides: [i32; LOOPS],
    counts: [u32; LOOPS],
    /// The base address in DRAM, or `None` for OCM.
    dram: Option<u64>,
    combine: Combine,
    crc: u32,
    /// Lines that are complete.
    done: u32,
    lines: u32,
}

impl Transfer {
    pub fn new(port: Port, regs: &Regs) -> Result<Self, String> {
        let system = matches!(port, Port::ReadSystem | Port::WriteSystem);
        let (address, stride, count) = match system {
            true => (
                system_dma::ADDRESS,
                system_dma::STRIDE0,
                system_dma::COUNT0_M1,
            ),
            false => (ocm_dma::ADDRESS, ocm_dma::STRIDE0, ocm_dma::COUNT0_M1),
        };
        let mut counts = [0; LOOPS];
        let mut strides = [0; LOOPS];
        for level in 0..LOOPS {
            counts[level] = regs.get(count + level as u8)? + 1;
            // The stride of a loop with one iteration has no effect.
            if counts[level] > 1 {
                strides[level] = regs.get(stride + level as u8)? as i32;
            }
        }
        let base = match system {
            true => {
                let low = regs.get(system_dma::BASE_LO)?;
                u64::from(regs.get(system_dma::BASE_HI)?) << 32 | u64::from(low)
            }
            false => u64::from(regs.get(ocm_dma::BASE)?),
        };
        let dram = uses_dram(port, regs)?.then_some(base.wrapping_mul(ADDRESS_UNIT));
        if dram.is_none() && base != 0 {
            return Err(format!("the OCM base of the stream is {base:#x}"));
        }
        Ok(Self {
            line_bytes: regs.get(ocm_dma::LINE_BYTES_M1)? as usize + 1,
            address: regs.get(address)?,
            strides,
            counts,
            dram,
            combine: match system {
                true => Combine::Replace,
                false => combine(port, regs)?,
            },
            crc: regs.get(ocm_dma::CRC)?,
            done: 0,
            lines: counts.iter().product(),
        })
    }

    /// Bytes from the base to the next line. The sum has 64 bits.
    fn next_offset(&self) -> i64 {
        let mut index = self.done;
        let mut offset = i64::from(self.address);
        for (&stride, count) in self.strides.iter().zip(self.counts) {
            offset += i64::from(stride) * i64::from(index % count);
            index /= count;
        }
        offset
    }

    /// Read all lines.
    pub fn read(
        mut self,
        ocm: &[u8],
        (order, thread): (&mut Order, usize),
        memory: &mut AddressSpace,
        fifo: &mut Fifo,
    ) -> Result<(), String> {
        order.tick(thread)?;
        let mut data = Vec::new();
        let mut ranges = Vec::new();
        while self.done < self.lines {
            let offset = self.next_offset();
            match self.dram {
                Some(base) => {
                    let address = base.wrapping_add_signed(offset);
                    add_range(&mut ranges, address, self.line_bytes as u64);
                }
                None => {
                    let range = ocm_range(ocm, offset, self.line_bytes)?;
                    order.access(thread, Access::Read, &range)?;
                    data.extend_from_slice(&ocm[range]);
                }
            }
            self.done += 1;
        }
        if self.dram.is_some() {
            data = memory.load((&mut *order, thread), ranges)?;
        }
        let mut all = Vec::new();
        for line in data.chunks_exact(self.line_bytes) {
            fifo.push(line);
            // The CRC includes the zeros that fill the last beat of a line.
            if self.crc != 0 {
                all.extend_from_slice(line);
                all.resize(all.len().next_multiple_of(BEAT), 0);
            }
        }
        fifo.made_after(order.clock(thread));
        if self.crc != 0 && crc32_mpeg2(&all) != self.crc {
            return Err("the data does not have the CRC of the transfer".into());
        }
        Ok(())
    }

    /// Write the lines that the unit has produced. Gives whether it wrote a line.
    pub fn write(
        &mut self,
        ocm: &mut [u8],
        (order, thread): (&mut Order, usize),
        memory: &mut AddressSpace,
        fifo: &mut Fifo,
    ) -> Result<bool, String> {
        let padded = self.line_bytes.next_multiple_of(BEAT);
        let before = self.done;
        let (mut ranges, mut data) = (Vec::new(), Vec::new());
        while self.done < self.lines && fifo.len() >= padded {
            let offset = self.next_offset();
            order.tick(thread)?;
            let line = &fifo.take(padded, order.clock(thread))[..self.line_bytes];
            match (self.dram, self.combine) {
                (Some(base), _) => {
                    let address = base.wrapping_add_signed(offset);
                    add_range(&mut ranges, address, self.line_bytes as u64);
                    data.extend_from_slice(line);
                }
                (None, Combine::Replace) => {
                    let range = ocm_range(ocm, offset, self.line_bytes)?;
                    order.write(thread, &range, [&ocm[range.clone()], line])?;
                    ocm[range].copy_from_slice(line);
                }
                (None, Combine::AddFp32) => {
                    let range = ocm_range(ocm, offset, self.line_bytes)?;
                    order.access(thread, Access::Write, &range)?;
                    add_fp32(&mut ocm[range], line);
                }
            }
            self.done += 1;
        }
        if !ranges.is_empty() {
            memory.store((&mut *order, thread), ranges, data)?;
        }
        Ok(self.done > before)
    }

    pub fn is_done(&self) -> bool {
        self.done == self.lines
    }
}

fn combine(port: Port, regs: &Regs) -> Result<Combine, String> {
    const REPLACE: u32 = 0;
    const ADD_PARTIAL_SUMS: u32 = 0xb;
    /// Reads 16-bit weights in the order of the CONV array.
    const WIDE_WEIGHTS: u32 = 0x40;
    match (port, regs.get(ocm_dma::WRITE_MODE)?) {
        (_, REPLACE) | (Port::ReadOcm, WIDE_WEIGHTS) => Ok(Combine::Replace),
        (Port::WriteOcm, ADD_PARTIAL_SUMS) => Ok(Combine::AddFp32),
        (_, mode) => Err(format!("the stream mode {mode:#x} is not known")),
    }
}

pub fn ocm_range(
    ocm: &[u8],
    address: impl Into<i64>,
    bytes: usize,
) -> Result<std::ops::Range<usize>, String> {
    let address = address.into();
    let start = usize::try_from(address).ok();
    match start.and_then(|start| Some(start..start.checked_add(bytes)?)) {
        Some(range) if range.end <= ocm.len() => Ok(range),
        _ => Err(format!("{bytes} bytes at {address:#x} are out of OCM")),
    }
}

fn add_fp32(sums: &mut [u8], more: &[u8]) {
    let word = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("4 bytes"));
    for (sum, more) in sums.chunks_exact_mut(4).zip(more.chunks_exact(4)) {
        let total = word(sum) + word(more);
        sum.copy_from_slice(&total.to_le_bytes());
    }
}
