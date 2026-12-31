//! `libax_sys.so`: memory that the CPU and the NPU can use.

use super::{give, report, Users, MEMORY};
use std::ffi::{c_char, c_int, c_void};

const INIT: &str = "AX_SYS_Init";
pub(crate) static USERS: Users = Users::new();

#[no_mangle]
pub extern "C" fn AX_SYS_Init() -> c_int {
    USERS.add();
    super::OK
}

#[no_mangle]
pub extern "C" fn AX_SYS_Deinit() -> c_int {
    report("AX_SYS_Deinit", USERS.remove(INIT))
}

unsafe fn alloc(
    physical: *mut u64,
    host: *mut *mut c_void,
    (bytes, align): (u64, u32),
    cached: bool,
) -> Result<(), String> {
    USERS.check(INIT)?;
    let (address, pointer) = MEMORY.alloc(bytes, align.into(), cached)?;
    give(physical, address)?;
    give(host, pointer.cast())
}

/// # Safety
/// The first two pointers must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn AX_SYS_MemAlloc(
    physical: *mut u64,
    host: *mut *mut c_void,
    bytes: u64,
    align: u32,
    _token: *const c_char,
) -> c_int {
    let result = alloc(physical, host, (bytes, align), false);
    report("AX_SYS_MemAlloc", result)
}

/// # Safety
/// The first two pointers must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn AX_SYS_MemAllocCached(
    physical: *mut u64,
    host: *mut *mut c_void,
    bytes: u64,
    align: u32,
    _token: *const c_char,
) -> c_int {
    let result = alloc(physical, host, (bytes, align), true);
    report("AX_SYS_MemAllocCached", result)
}

#[no_mangle]
pub extern "C" fn AX_SYS_MemFree(physical: u64, _host: *mut c_void) -> c_int {
    report("AX_SYS_MemFree", MEMORY.free(physical))
}

#[no_mangle]
pub extern "C" fn AX_SYS_MflushCache(physical: u64, _host: *mut c_void, bytes: u64) -> c_int {
    report("AX_SYS_MflushCache", MEMORY.flush(physical, bytes))
}

#[no_mangle]
pub extern "C" fn AX_SYS_MinvalidateCache(physical: u64, _host: *mut c_void, bytes: u64) -> c_int {
    let result = MEMORY.invalidate(physical, bytes);
    report("AX_SYS_MinvalidateCache", result)
}
