//! The C functions of the vendor runtime, with the simulator in place of the device.
//!
//! One shared library has the functions of `libax_sys.so`, `libax_engine.so` and
//! `libax_interpreter.so`. `ax-sim install` makes links with these names. A process that opens
//! the links gets one copy of the library, so all functions use the same memory and chip.
//!
//! The error codes of the vendor are not known. All errors give `ERROR`, and the reason goes to
//! stderr.

mod engine;
mod install;
mod interpreter;
mod sys;

pub use install::install;

use crate::exec::{Chip, Kernel, Memory, ADDRESS_UNIT};
use std::ffi::{c_int, c_void};
use std::sync::{Mutex, MutexGuard, PoisonError};

const OK: c_int = 0;
const ERROR: c_int = -1;

static MEMORY: Memory = Memory::new();
/// The chip runs one kernel at a time.
static CHIP: Mutex<Option<Chip>> = Mutex::new(None);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn report(function: &str, result: Result<(), String>) -> c_int {
    match result {
        Ok(()) => OK,
        Err(error) => {
            eprintln!("ax-sim: {function}: {error}");
            ERROR
        }
    }
}

fn run(kernel: &Kernel, arguments: &[u64]) -> Result<(), String> {
    let mut chip = lock(&CHIP);
    let result = chip.get_or_insert_default().run(kernel, arguments);
    result.map_err(|e| format!("{}: {e}", kernel.name()))
}

/// Write a result of a C function.
///
/// # Safety
/// `target` must be null or valid.
unsafe fn give<T>(target: *mut T, value: T) -> Result<(), String> {
    if target.is_null() {
        return Err("a pointer for a result is null".into());
    }
    target.write(value);
    Ok(())
}

/// # Safety
/// `data` must be null or have `bytes` bytes.
unsafe fn bytes_at<'a>(data: *const c_void, bytes: u32) -> Result<&'a [u8], String> {
    if data.is_null() {
        return Err("the pointer to the kernel is null".into());
    }
    Ok(std::slice::from_raw_parts(data.cast(), bytes as usize))
}

/// The number of calls to an initialization function without a call to its opposite.
struct Users(Mutex<u32>);

impl Users {
    const fn new() -> Self {
        Self(Mutex::new(0))
    }

    fn add(&self) {
        *lock(&self.0) += 1;
    }

    fn remove(&self, init: &str) -> Result<(), String> {
        let mut users = lock(&self.0);
        *users = users.checked_sub(1).ok_or_else(|| before(init))?;
        Ok(())
    }

    fn check(&self, init: &str) -> Result<(), String> {
        match *lock(&self.0) {
            0 => Err(before(init)),
            _ => Ok(()),
        }
    }
}

fn before(init: &str) -> String {
    format!("the program did not call {init} first")
}

/// Check a buffer from a caller. Gives its physical address.
fn buffer(name: &str, address: u64, size: u64, needed: u64) -> Result<u64, String> {
    if size < needed {
        return Err(format!("{name} has {size} bytes, not {needed}"));
    }
    if address == 0 || !address.is_multiple_of(ADDRESS_UNIT) {
        return Err(format!(
            "the physical address {address:#x} of {name} is 0 or not a multiple of {ADDRESS_UNIT}"
        ));
    }
    Ok(address)
}
