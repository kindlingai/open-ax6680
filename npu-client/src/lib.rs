//! The C functions of the vendor runtime, for kernels that run in a simulator server.
//!
//! One shared library has the functions of `libax_sys.so`, `libax_engine.so` and
//! `libax_interpreter.so`. The memory of the kernels is in this process, and `npu-sim serve` runs
//! the kernels. `NPU_SIM_SERVER` has the host name and port of the server.
//!
//! Each process has a chip of its own in the server.
//!
//! The error codes of the vendor are not known. All errors give `ERROR`, and the reason goes to
//! stderr.

pub mod engine;
pub mod interpreter;
mod memory;
pub mod protocol;
mod server;
pub mod sys;

pub use memory::{Memory, ADDRESS_UNIT};

use protocol::{Loaded, Region, Request};
use server::Server;
use std::ffi::{c_int, c_void};
use std::sync::{Mutex, MutexGuard, PoisonError};

const OK: c_int = 0;
const ERROR: c_int = -1;

static MEMORY: Memory = Memory::new();
static SERVER: Server = Server::new();

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn report(function: &str, result: Result<(), String>) -> c_int {
    match result {
        Ok(()) => OK,
        Err(error) => {
            eprintln!("npu-client: {function}: {error}");
            ERROR
        }
    }
}

/// A kernel in the server.
struct Kernel(Loaded);

impl Kernel {
    fn load(request: &Request) -> Result<Self, String> {
        SERVER.load(request, &MEMORY).map(Self)
    }

    /// The tensors in the order of the arguments of a run.
    fn regions(&self) -> impl Iterator<Item = &Region> {
        self.0.inputs.iter().chain(&self.0.outputs)
    }

    fn run(&self, arguments: Vec<u64>) -> Result<(), String> {
        SERVER.run(self.0.kernel, arguments, &MEMORY)
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if let Err(error) = SERVER.unload(self.0.kernel, &MEMORY) {
            eprintln!("npu-client: release of a kernel: {error}");
        }
    }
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
fn buffer(region: &Region, address: u64, size: u64) -> Result<u64, String> {
    let (name, needed) = (&region.name, region.bytes);
    if size < needed {
        return Err(format!("{name} has {size} bytes, not {needed}"));
    }
    if address == 0 || !address.is_multiple_of(ADDRESS_UNIT) {
        return Err(format!(
            "the physical address {address:#x} of {name} is 0 or not a multiple of {ADDRESS_UNIT}"
        ));
    }
    let found = MEMORY.check(address, needed);
    found.map(|()| address).map_err(|e| format!("{name}: {e}"))
}
