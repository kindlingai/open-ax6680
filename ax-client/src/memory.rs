//! DRAM that the host and the chip share.

use crate::protocol::Range;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::ptr::copy_nonoverlapping;
use std::sync::atomic::{fence, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard};

/// The smallest alignment of a physical address. A DRAM pointer counts units of this size.
pub const ADDRESS_UNIT: u64 = 32;
const PAGE: u64 = 4096;
const FIRST_ADDRESS: u64 = 1 << 32;

struct Block {
    /// What the CPU sees. Cached memory has a second copy, because the chip does not see the
    /// contents of the CPU cache.
    host: *mut u8,
    device: *mut u8,
    layout: Layout,
}

// SAFETY: a block owns its memory. The host and the chip share the contents as on the device.
unsafe impl Send for Block {}
unsafe impl Sync for Block {}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: `Memory::alloc` made both copies with this layout.
        unsafe {
            if self.device != self.host {
                dealloc(self.device, self.layout);
            }
            dealloc(self.host, self.layout);
        }
    }
}

struct Blocks {
    by_address: BTreeMap<u64, Block>,
    end: u64,
}

/// All allocations. An access outside of them is an error, and not a read of other data.
pub struct Memory(RwLock<Blocks>);

impl Default for Memory {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
enum View {
    Host,
    Device,
}

impl Memory {
    pub const fn new() -> Self {
        Self::starting_at(FIRST_ADDRESS)
    }

    /// Memory where all physical addresses are `first` or more.
    pub const fn starting_at(first: u64) -> Self {
        Self(RwLock::new(Blocks {
            by_address: BTreeMap::new(),
            end: first,
        }))
    }

    fn blocks(&self) -> RwLockReadGuard<'_, Blocks> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Allocate zeros. Gives the physical address and the address for the host.
    pub fn alloc(&self, bytes: u64, align: u64, cached: bool) -> Result<(u64, *mut u8), String> {
        let align = align.max(PAGE);
        let size = usize::try_from(bytes).map_err(|e| e.to_string())?;
        if size == 0 {
            return Err("an allocation of 0 bytes".into());
        }
        let layout = Layout::from_size_align(size, align as usize).map_err(|e| e.to_string())?;
        // SAFETY: the size is not 0.
        let new = || match unsafe { alloc_zeroed(layout) } {
            pointer if pointer.is_null() => Err(format!("no memory for {bytes} bytes")),
            pointer => Ok(pointer),
        };
        let host = new()?;
        let mut block = Block {
            host,
            device: host,
            layout,
        };
        if cached {
            block.device = new()?;
        }
        let mut blocks = self.0.write().unwrap_or_else(PoisonError::into_inner);
        // A page that no block uses is after each block.
        let address = blocks.end.next_multiple_of(align);
        blocks.end = address + bytes.next_multiple_of(PAGE) + PAGE;
        blocks.by_address.insert(address, block);
        Ok((address, host))
    }

    pub fn free(&self, address: u64) -> Result<(), String> {
        let mut blocks = self.0.write().unwrap_or_else(PoisonError::into_inner);
        let block = blocks.by_address.remove(&address);
        block
            .map(drop)
            .ok_or_else(|| format!("no allocation starts at {address:#x}"))
    }

    /// Call `access` with the memory at an address, if one block has all of it.
    fn with<T>(
        &self,
        address: u64,
        bytes: usize,
        access: impl FnOnce(&Block, usize) -> T,
    ) -> Result<T, String> {
        let blocks = self.blocks();
        let below = blocks.by_address.range(..=address).next_back();
        if let Some((start, block)) = below {
            let offset = (address - start) as usize;
            if offset
                .checked_add(bytes)
                .is_some_and(|end| end <= block.layout.size())
            {
                return Ok(access(block, offset));
            }
        }
        Err(format!(
            "{bytes} bytes at the physical address {address:#x} are not in one allocation"
        ))
    }

    /// Check that one allocation has all bytes of a tensor.
    pub fn check(&self, address: u64, bytes: u64) -> Result<(), String> {
        self.with(address, bytes as usize, |_, _| ())
    }

    pub fn read(&self, address: u64, out: &mut [u8]) -> Result<(), String> {
        self.with(address, out.len(), |block, offset| {
            // SAFETY: `with` checked the range.
            unsafe { copy(block.device.add(offset), out.as_mut_ptr(), out.len()) };
        })?;
        fence(Ordering::SeqCst);
        Ok(())
    }

    pub fn write(&self, address: u64, data: &[u8]) -> Result<(), String> {
        fence(Ordering::SeqCst);
        self.with(address, data.len(), |block, offset| {
            // SAFETY: `with` checked the range.
            unsafe { copy(data.as_ptr(), block.device.add(offset), data.len()) };
        })
    }

    /// Read ranges one after the other.
    pub fn read_all(&self, ranges: &[Range]) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        for range in ranges {
            self.check(range.address, range.bytes)?;
            let start = out.len();
            out.resize(start + range.bytes as usize, 0);
            self.read(range.address, &mut out[start..])?;
        }
        Ok(out)
    }

    /// Write data to ranges one after the other.
    pub fn write_all(&self, ranges: &[Range], mut data: &[u8]) -> Result<(), String> {
        for range in ranges {
            let split = data.split_at_checked(range.bytes as usize);
            let (part, rest) = split.ok_or("the data is shorter than its ranges")?;
            self.write(range.address, part)?;
            data = rest;
        }
        Ok(())
    }

    fn move_cache(&self, address: u64, bytes: u64, to: View) -> Result<(), String> {
        fence(Ordering::SeqCst);
        self.with(address, bytes as usize, |block, offset| {
            if block.host == block.device {
                return;
            }
            let (source, target) = match to {
                View::Device => (block.host, block.device),
                View::Host => (block.device, block.host),
            };
            // SAFETY: `with` checked the range, and the copies do not overlap.
            unsafe { copy(source.add(offset), target.add(offset), bytes as usize) };
        })?;
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Make writes of the CPU visible to the chip.
    pub fn flush(&self, address: u64, bytes: u64) -> Result<(), String> {
        self.move_cache(address, bytes, View::Device)
    }

    /// Make writes of the chip visible to the CPU.
    pub fn invalidate(&self, address: u64, bytes: u64) -> Result<(), String> {
        self.move_cache(address, bytes, View::Host)
    }
}

/// Copy bytes that another thread can change. A host and a kernel use words as flags, so whole
/// words must not be divided.
///
/// # Safety
/// The ranges must be valid and must not overlap.
unsafe fn copy(source: *const u8, target: *mut u8, bytes: usize) {
    const FLAG_BYTES: usize = 64;
    const WORD: usize = size_of::<u32>();
    let aligned = source.align_offset(WORD) == 0 && target.align_offset(WORD) == 0;
    if bytes > FLAG_BYTES || !aligned || !bytes.is_multiple_of(WORD) {
        return copy_nonoverlapping(source, target, bytes);
    }
    for at in (0..bytes).step_by(WORD) {
        let value = source.add(at).cast::<u32>().read_volatile();
        target.add(at).cast::<u32>().write_volatile(value);
    }
}
