//! Minimal pure-Rust AX8860P runtime probe and .axmodel benchmarker.
//! Loads libax_engine.so via dlopen (zero Python at runtime).
use libloading::{Library, Symbol};
use std::env;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs;
use std::ptr;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct AxEngineNpuAttr {
    e_hard_mode: i32,
}

#[repr(C)]
struct AxEngineIoBuffer {
    phy_addr: u64,
    p_vir_addr: *mut c_void,
    n_size: u32,
}

#[repr(C)]
struct AxEngineIo {
    p_inputs: *mut AxEngineIoBuffer,
    n_input_size: u32,
    p_outputs: *mut AxEngineIoBuffer,
    n_output_size: u32,
    n_batch_size: u32,
}

type InitFn = unsafe extern "C" fn(*const AxEngineNpuAttr) -> c_int;
type DeinitFn = unsafe extern "C" fn() -> c_int;
type GetVersionFn = unsafe extern "C" fn() -> *const c_char;
type CreateHandleFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32) -> c_int;
type DestroyHandleFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CreateCtxFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetModelTypeFn = unsafe extern "C" fn(*const c_void, u32, *mut i32) -> c_int;

fn main() {
    let args: Vec<String> = env::args().collect();
    let lib_path = env::var("AX_ENGINE_LIB").unwrap_or_else(|_| "libax_engine.so".into());
    println!("ax-bench: loading {lib_path}");

    let lib = unsafe { Library::new(&lib_path) }.unwrap_or_else(|e| {
        eprintln!("dlopen failed for {lib_path}: {e}");
        std::process::exit(1);
    });

    unsafe {
        let get_ver: Symbol<GetVersionFn> = lib.get(b"AX_ENGINE_GetVersion\0").unwrap();
        let ver = get_ver();
        if !ver.is_null() {
            println!("AX_ENGINE_GetVersion: {}", CStr::from_ptr(ver).to_string_lossy());
        }

        let init: Symbol<InitFn> = lib.get(b"AX_ENGINE_Init\0").unwrap();
        let deinit: Symbol<DeinitFn> = lib.get(b"AX_ENGINE_Deinit\0").unwrap();
        let attr = AxEngineNpuAttr { e_hard_mode: 0 };
        let rc = init(&attr);
        println!("AX_ENGINE_Init(VNPU_DISABLE=0) -> rc={rc:#x}");
        if rc != 0 {
            std::process::exit(2);
        }

        if args.len() >= 2 {
            let model_path = &args[1];
            let data = fs::read(model_path).expect("read axmodel");
            println!("loaded {model_path} ({} bytes)", data.len());

            if let Ok(get_mt) = lib.get::<GetModelTypeFn>(b"AX_ENGINE_GetModelType\0") {
                let mut mt: i32 = -1;
                let mrc = get_mt(data.as_ptr() as *const c_void, data.len() as u32, &mut mt);
                println!("AX_ENGINE_GetModelType -> rc={mrc:#x}, type={mt}");
            }

            let create_handle: Symbol<CreateHandleFn> = lib.get(b"AX_ENGINE_CreateHandle\0").unwrap();
            let destroy_handle: Symbol<DestroyHandleFn> = lib.get(b"AX_ENGINE_DestroyHandle\0").unwrap();
            let create_ctx: Symbol<CreateCtxFn> = lib.get(b"AX_ENGINE_CreateContext\0").unwrap();

            let mut handle: *mut c_void = ptr::null_mut();
            let t0 = Instant::now();
            let rc = create_handle(&mut handle, data.as_ptr() as *const c_void, data.len() as u32);
            println!("AX_ENGINE_CreateHandle -> rc={rc:#x}, handle={handle:?} ({:?})", t0.elapsed());
            if rc == 0 && !handle.is_null() {
                let crc = create_ctx(handle);
                println!("AX_ENGINE_CreateContext -> rc={crc:#x}");
                let _ = destroy_handle(handle);
            }
        } else {
            println!("usage: ax-bench <model.axmodel>");
        }

        let _ = deinit();
        println!("AX_ENGINE_Deinit done");
    }
    let _ = (CString::new("").unwrap(), std::mem::size_of::<AxEngineIo>());
}
