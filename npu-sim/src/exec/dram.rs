//! The DRAM that a kernel uses while it runs.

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

    pub fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        match Self::is_in_kernel(&ranges) {
            true => self.kernel.read_all(&ranges),
            false => self.tensors.read(ranges),
        }
    }

    pub fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String> {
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
