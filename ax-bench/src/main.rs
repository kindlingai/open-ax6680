//! Pure-Rust AX8860P runtime probe and .axmodel benchmarker.
//! Loads libax_sys.so and libax_engine.so via dlopen (zero Python at runtime).
use libloading::{Library, Symbol};
use std::env;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::fs;
use std::ptr;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct AxEngineNpuAttr {
    e_hard_mode: i32,
    reserve: [u32; 8],
}

#[repr(C)]
struct AxEngineIoMeta {
    p_name: *mut c_char,
    p_shape: *mut i32,
    n_shape_size: u8,
    e_layout: i32,
    e_memory_type: i32,
    e_data_type: i32,
    p_extra_meta: *mut c_void,
    n_size: u64,
    n_quantization_value: u32,
    p_stride: *mut i32,
    u64_reserved: [u64; 8],
}

#[repr(C)]
struct AxEngineIoInfo {
    p_inputs: *mut AxEngineIoMeta,
    n_input_size: u32,
    p_outputs: *mut AxEngineIoMeta,
    n_output_size: u32,
    n_max_batch_size: u32,
    b_dynamic_batch_size: i32,
    u64_reserved: [u64; 11],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AxEngineIoBuffer {
    phy_addr: u64,
    p_vir_addr: *mut c_void,
    n_size: u64,
    p_stride: *mut i32,
    n_stride_size: u8,
    u64_reserved: [u64; 11],
}

impl Default for AxEngineIoBuffer {
    fn default() -> Self {
        Self {
            phy_addr: 0,
            p_vir_addr: ptr::null_mut(),
            n_size: 0,
            p_stride: ptr::null_mut(),
            n_stride_size: 0,
            u64_reserved: [0u64; 11],
        }
    }
}

#[repr(C)]
struct AxEngineIo {
    p_inputs: *mut AxEngineIoBuffer,
    n_input_size: u32,
    p_outputs: *mut AxEngineIoBuffer,
    n_output_size: u32,
    n_batch_size: u32,
    p_io_setting: *mut c_void,
    u64_reserved: [u64; 11],
}

type SysInitFn = unsafe extern "C" fn() -> c_int;
type SysDeinitFn = unsafe extern "C" fn() -> c_int;
type MemAllocFn = unsafe extern "C" fn(*mut u64, *mut *mut c_void, u64, u32, *const c_char) -> c_int;
type MemFreeFn = unsafe extern "C" fn(u64, *mut c_void) -> c_int;

type InitFn = unsafe extern "C" fn(*const AxEngineNpuAttr) -> c_int;
type DeinitFn = unsafe extern "C" fn() -> c_int;
type GetVersionFn = unsafe extern "C" fn() -> *const c_char;
type CreateHandleFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32) -> c_int;
type DestroyHandleFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CreateCtxFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetIoInfoFn = unsafe extern "C" fn(*mut c_void, *mut *mut AxEngineIoInfo) -> c_int;
type RunSyncFn = unsafe extern "C" fn(*mut c_void, *mut AxEngineIo) -> c_int;

fn main() {
    let args: Vec<String> = env::args().collect();
    let sys_path = env::var("AX_SYS_LIB").unwrap_or_else(|_| "/opt/lib/libax_sys.so".into());
    let lib_path = env::var("AX_ENGINE_LIB").unwrap_or_else(|_| "/opt/lib/libax_engine.so".into());
    let iters: usize = env::var("AX_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(50);
    let warmup: usize = env::var("AX_WARMUP").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let dump_out = env::var("AX_DUMP_OUT").ok().as_deref() == Some("1");

    let sys_lib = unsafe { Library::new(&sys_path) }.unwrap_or_else(|e| {
        eprintln!("dlopen failed for {sys_path}: {e}");
        std::process::exit(1);
    });
    let lib = unsafe { Library::new(&lib_path) }.unwrap_or_else(|e| {
        eprintln!("dlopen failed for {lib_path}: {e}");
        std::process::exit(1);
    });

    unsafe {
        let sys_init: Symbol<SysInitFn> = sys_lib.get(b"AX_SYS_Init\0").unwrap();
        let sys_deinit: Symbol<SysDeinitFn> = sys_lib.get(b"AX_SYS_Deinit\0").unwrap();
        let mem_alloc: Symbol<MemAllocFn> = sys_lib.get(b"AX_SYS_MemAlloc\0").unwrap();
        let mem_free: Symbol<MemFreeFn> = sys_lib.get(b"AX_SYS_MemFree\0").unwrap();

        let src = sys_init();
        if src != 0 {
            eprintln!("AX_SYS_Init failed: {src:#x}");
            std::process::exit(2);
        }

        let get_ver: Symbol<GetVersionFn> = lib.get(b"AX_ENGINE_GetVersion\0").unwrap();
        let init: Symbol<InitFn> = lib.get(b"AX_ENGINE_Init\0").unwrap();
        let deinit: Symbol<DeinitFn> = lib.get(b"AX_ENGINE_Deinit\0").unwrap();
        let create_handle: Symbol<CreateHandleFn> = lib.get(b"AX_ENGINE_CreateHandle\0").unwrap();
        let destroy_handle: Symbol<DestroyHandleFn> = lib.get(b"AX_ENGINE_DestroyHandle\0").unwrap();
        let create_ctx: Symbol<CreateCtxFn> = lib.get(b"AX_ENGINE_CreateContext\0").unwrap();
        let get_io_info: Symbol<GetIoInfoFn> = lib.get(b"AX_ENGINE_GetIOInfo\0").unwrap();
        let run_sync: Symbol<RunSyncFn> = lib.get(b"AX_ENGINE_RunSync\0").unwrap();

        let ver = get_ver();
        if !ver.is_null() {
            println!("AX_ENGINE_GetVersion: {}", CStr::from_ptr(ver).to_string_lossy());
        }

        let attr = AxEngineNpuAttr { e_hard_mode: 0, reserve: [0; 8] };
        let rc = init(&attr);
        if rc != 0 {
            eprintln!("AX_ENGINE_Init failed: {rc:#x}");
            let _ = sys_deinit();
            std::process::exit(3);
        }

        if args.len() < 2 {
            println!("usage: ax-bench <model.axmodel> [iters]");
            let _ = deinit();
            let _ = sys_deinit();
            return;
        }
        let n_iters = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(iters);

        let model_path = &args[1];
        let data = fs::read(model_path).expect("read axmodel");
        let mut handle: *mut c_void = ptr::null_mut();
        let rc = create_handle(&mut handle, data.as_ptr() as *const c_void, data.len() as u32);
        if rc != 0 || handle.is_null() {
            eprintln!("CreateHandle failed for {model_path}: {rc:#x}");
            let _ = deinit();
            let _ = sys_deinit();
            std::process::exit(4);
        }
        let crc = create_ctx(handle);
        if crc != 0 {
            eprintln!("CreateContext failed: {crc:#x}");
            let _ = destroy_handle(handle);
            let _ = deinit();
            let _ = sys_deinit();
            std::process::exit(5);
        }

        let mut io_info_ptr: *mut AxEngineIoInfo = ptr::null_mut();
        let irc = get_io_info(handle, &mut io_info_ptr);
        if irc != 0 || io_info_ptr.is_null() {
            eprintln!("GetIOInfo failed: {irc:#x}");
            let _ = destroy_handle(handle);
            let _ = deinit();
            let _ = sys_deinit();
            std::process::exit(6);
        }
        let io_info = &*io_info_ptr;
        let nin = io_info.n_input_size as usize;
        let nout = io_info.n_output_size as usize;

        let mut in_bufs = vec![AxEngineIoBuffer::default(); nin];
        let mut out_bufs = vec![AxEngineIoBuffer::default(); nout];
        let tok = b"ax_bench\0".as_ptr() as *const c_char;

        let mut total_in_bytes = 0u64;
        for i in 0..nin {
            let meta = &*io_info.p_inputs.add(i);
            let sz = meta.n_size.max(64);
            total_in_bytes += sz;
            let mut phy = 0u64;
            let mut vir: *mut c_void = ptr::null_mut();
            let arc = mem_alloc(&mut phy, &mut vir, sz, 128, tok);
            assert_eq!(arc, 0, "AX_SYS_MemAlloc input[{i}] ({sz} B) failed: {arc:#x}");
            ptr::write_bytes(vir as *mut u8, 0, sz as usize);
            in_bufs[i].phy_addr = phy;
            in_bufs[i].p_vir_addr = vir;
            in_bufs[i].n_size = sz;
        }
        let mut total_out_bytes = 0u64;
        for i in 0..nout {
            let meta = &*io_info.p_outputs.add(i);
            let sz = meta.n_size.max(64);
            total_out_bytes += sz;
            let mut phy = 0u64;
            let mut vir: *mut c_void = ptr::null_mut();
            let arc = mem_alloc(&mut phy, &mut vir, sz, 128, tok);
            assert_eq!(arc, 0, "AX_SYS_MemAlloc output[{i}] ({sz} B) failed: {arc:#x}");
            ptr::write_bytes(vir as *mut u8, 0, sz as usize);
            out_bufs[i].phy_addr = phy;
            out_bufs[i].p_vir_addr = vir;
            out_bufs[i].n_size = sz;
        }

        let mut io = AxEngineIo {
            p_inputs: in_bufs.as_mut_ptr(),
            n_input_size: nin as u32,
            p_outputs: out_bufs.as_mut_ptr(),
            n_output_size: nout as u32,
            n_batch_size: 0,
            p_io_setting: ptr::null_mut(),
            u64_reserved: [0u64; 11],
        };

        for _ in 0..warmup {
            let rrc = run_sync(handle, &mut io);
            assert_eq!(rrc, 0, "RunSync warmup failed: {rrc:#x}");
        }

        let mut times_us = Vec::with_capacity(n_iters);
        for _ in 0..n_iters {
            let t0 = Instant::now();
            let rrc = run_sync(handle, &mut io);
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            assert_eq!(rrc, 0, "RunSync iter failed: {rrc:#x}");
            times_us.push(dt);
        }
        times_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let min = times_us[0];
        let med = times_us[times_us.len() / 2];
        let p95 = times_us[(times_us.len() * 95) / 100];
        let gbps = ((total_in_bytes + total_out_bytes) as f64) / (med * 1e3);
        let name = model_path.rsplit('/').next().unwrap_or(model_path);
        println!(
            "BENCH {name:30} | in={total_in_bytes:7}B out={total_out_bytes:6}B | min={min:7.1}us med={med:7.1}us p95={p95:7.1}us | eff={gbps:6.1} GB/s"
        );
        if dump_out && nout > 0 {
            let p = out_bufs[0].p_vir_addr as *const f32;
            let n = (out_bufs[0].n_size as usize / 4).min(16);
            let slice = std::slice::from_raw_parts(p, n);
            println!("  out0[0..{n}]: {:?}", slice);
        }

        for b in &in_bufs {
            let _ = mem_free(b.phy_addr, b.p_vir_addr);
        }
        for b in &out_bufs {
            let _ = mem_free(b.phy_addr, b.p_vir_addr);
        }
        let _ = destroy_handle(handle);
        let _ = deinit();
        let _ = sys_deinit();
    }
}
