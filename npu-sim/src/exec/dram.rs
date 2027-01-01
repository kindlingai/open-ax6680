//! The DRAM that a kernel uses while it runs.

use super::order::{Access, Order, DRAM_BEAT};
use npu_client::protocol::Range;
use npu_client::Memory;

/// Memory outside of the chip. Each call has the ranges of one transfer.
pub trait Dram {
    fn check(&mut self, address: u64, bytes: u64) -> Result<(), String>;
    /// Give the bytes of all ranges, one after the other.
    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String>;
    fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String>;
}

impl Dram for Memory {
    fn check(&mut self, address: u64, bytes: u64) -> Result<(), String> {
        Memory::check(self, address, bytes)
    }

    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        self.read_all(&ranges)
    }

    fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String> {
        self.write_all(&ranges, &data)
    }
}

/// First physical address of the constants and shared memory of kernels. The addresses of
/// tensors are smaller.
pub const KERNEL_MEMORY: u64 = 1 << 52;

/// The memory of a kernel, and the memory of its tensors.
pub struct AddressSpace<'a> {
    pub kernel: &'a Memory,
    pub tensors: &'a mut dyn Dram,
}

impl AddressSpace<'_> {
    /// Whether the ranges of a transfer are in the memory of the kernel.
    fn is_in_kernel(ranges: &[Range]) -> bool {
        ranges.first().is_some_and(|r| r.address >= KERNEL_MEMORY)
    }

    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        match Self::is_in_kernel(&ranges) {
            true => self.kernel.read_all(&ranges),
            false => self.tensors.read(ranges),
        }
    }

    /// A load must wait for the stores to its bytes.
    pub fn load(
        &mut self,
        (order, thread): (&mut Order, usize),
        ranges: Vec<Range>,
    ) -> Result<Vec<u8>, String> {
        match order.dram(thread, Access::Read, &ranges).first() {
            Some(conflict) => Err(conflict.error()),
            None => self.read(ranges),
        }
    }

    /// A store must wait for other stores to its bytes, if they have other values.
    pub fn store(
        &mut self,
        (order, thread): (&mut Order, usize),
        ranges: Vec<Range>,
        data: Vec<u8>,
    ) -> Result<(), String> {
        for conflict in order.dram(thread, Access::Write, &ranges) {
            let mut at = 0;
            for range in &ranges {
                let offset = conflict.address.checked_sub(range.address);
                if let Some(offset) = offset.filter(|&offset| offset < range.bytes) {
                    at += offset as usize;
                    break;
                }
                at += range.bytes as usize;
            }
            let beat = Range {
                address: conflict.address,
                bytes: DRAM_BEAT,
            };
            if self.read(vec![beat])? != data[at..at + DRAM_BEAT as usize] {
                return Err(conflict.error());
            }
        }
        match Self::is_in_kernel(&ranges) {
            true => self.kernel.write_all(&ranges, &data),
            false => self.tensors.write(ranges, data),
        }
    }
}

/// Add a range. Ranges without space between them become one.
pub fn add_range(ranges: &mut Vec<Range>, address: u64, bytes: u64) {
    match ranges.last_mut() {
        Some(last) if last.address + last.bytes == address => last.bytes += bytes,
        _ => ranges.push(Range { address, bytes }),
    }
}
