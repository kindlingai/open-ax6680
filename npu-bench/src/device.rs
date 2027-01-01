//! Access to the runtime libraries of the device.
use libloading::Library;
use std::env;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;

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
pub struct AxEngineIoBuffer {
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
type MemAllocFn =
    unsafe extern "C" fn(*mut u64, *mut *mut c_void, u64, u32, *const c_char) -> c_int;
type MemFreeFn = unsafe extern "C" fn(u64, *mut c_void) -> c_int;

type InitFn = unsafe extern "C" fn(*const AxEngineNpuAttr) -> c_int;
type DeinitFn = unsafe extern "C" fn() -> c_int;
type GetVersionFn = unsafe extern "C" fn() -> *const c_char;
type CreateHandleFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32) -> c_int;
type DestroyHandleFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CreateCtxFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetIoInfoFn = unsafe extern "C" fn(*mut c_void, *mut *mut AxEngineIoInfo) -> c_int;
type RunSyncFn = unsafe extern "C" fn(*mut c_void, *mut AxEngineIo) -> c_int;

const ALIGN: u32 = 4096;
/// Bytes after each tensor that a kernel must not change.
const GUARD_BYTES: usize = 4096;
const GUARD: u8 = 0xa5;

fn check(call: &str, code: c_int) -> Result<(), String> {
    match code {
        0 => Ok(()),
        _ => Err(format!("{call} failed: {code:#x}")),
    }
}

/// Get the address of a library function.
///
/// # Safety
/// `F` must be the type of the function.
unsafe fn symbol<F: Copy>(library: &Library, name: &str) -> Result<F, String> {
    let found = library.get::<F>(name.as_bytes());
    found.map(|f| *f).map_err(|e| format!("{name}: {e}"))
}

fn open(variable: &str, default: &str) -> Result<Library, String> {
    let path = env::var(variable).unwrap_or_else(|_| default.into());
    // SAFETY: the vendor libraries have no unsafe initialization.
    unsafe { Library::new(&path) }.map_err(|e| format!("{path}: {e}"))
}

/// The runtime libraries, after initialization.
pub struct Device {
    sys: Library,
    engine: Library,
}

impl Device {
    pub fn open() -> Result<Self, String> {
        let sys = open("NPU_SYS_LIB", "/opt/lib/libax_sys.so")?;
        let engine = open("NPU_ENGINE_LIB", "/opt/lib/libax_engine.so")?;
        let attr = AxEngineNpuAttr {
            e_hard_mode: 0,
            reserve: [0; 8],
        };
        // SAFETY: the types agree with the vendor headers.
        unsafe {
            check("AX_SYS_Init", symbol::<SysInitFn>(&sys, "AX_SYS_Init")?())?;
            let init = symbol::<InitFn>(&engine, "AX_ENGINE_Init")?(&attr);
            if init != 0 {
                symbol::<SysDeinitFn>(&sys, "AX_SYS_Deinit")?();
            }
            check("AX_ENGINE_Init", init)?;
        }
        Ok(Self { sys, engine })
    }

    pub fn version(&self) -> Result<String, String> {
        // SAFETY: the function returns a static string or null.
        unsafe {
            let version = symbol::<GetVersionFn>(&self.engine, "AX_ENGINE_GetVersion")?();
            if version.is_null() {
                return Err("AX_ENGINE_GetVersion gave no version".into());
            }
            Ok(CStr::from_ptr(version).to_string_lossy().into_owned())
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: the types agree with the vendor headers, and `open` initialized both libraries.
        unsafe {
            if let Ok(deinit) = symbol::<DeinitFn>(&self.engine, "AX_ENGINE_Deinit") {
                deinit();
            }
            if let Ok(deinit) = symbol::<SysDeinitFn>(&self.sys, "AX_SYS_Deinit") {
                deinit();
            }
        }
    }
}

/// Device memory of one input or output.
pub struct Tensor<'a> {
    device: &'a Device,
    pub name: String,
    phys: u64,
    bytes: &'a mut [u8],
}

impl<'a> Tensor<'a> {
    /// # Safety
    /// `meta` must be from the runtime.
    unsafe fn new(device: &'a Device, meta: &AxEngineIoMeta) -> Result<Self, String> {
        let name = CStr::from_ptr(meta.p_name).to_string_lossy().into_owned();
        Self::alloc(device, name, meta.n_size as usize)
    }

    /// Memory of zeros.
    pub fn alloc(device: &'a Device, name: String, data: usize) -> Result<Self, String> {
        let size = data + GUARD_BYTES;
        let (mut phys, mut address) = (0, ptr::null_mut());
        // SAFETY: the type agrees with the vendor header, and the memory has `size` bytes.
        let bytes = unsafe {
            let alloc = symbol::<MemAllocFn>(&device.sys, "AX_SYS_MemAlloc")?;
            let token = c"npu_bench".as_ptr();
            let code = alloc(&mut phys, &mut address, size as u64, ALIGN, token);
            check(&format!("AX_SYS_MemAlloc of {name} ({size} bytes)"), code)?;
            std::slice::from_raw_parts_mut(address.cast::<u8>(), size)
        };
        bytes.fill(0);
        bytes[data..].fill(GUARD);
        Ok(Self {
            device,
            name,
            phys,
            bytes,
        })
    }

    pub fn data(&mut self) -> &mut [u8] {
        let size = self.bytes.len() - GUARD_BYTES;
        &mut self.bytes[..size]
    }

    /// The kernel did not write after the end of the tensor.
    pub fn guard_is_intact(&self) -> bool {
        let guard = &self.bytes[self.bytes.len() - GUARD_BYTES..];
        guard.iter().all(|&b| b == GUARD)
    }

    /// A part of the memory as a kernel argument.
    pub fn part(&self, offset: usize, bytes: usize) -> AxEngineIoBuffer {
        let data = &self.bytes[offset..offset + bytes];
        AxEngineIoBuffer {
            phy_addr: self.phys + offset as u64,
            p_vir_addr: data.as_ptr().cast_mut().cast(),
            n_size: bytes as u64,
            ..Default::default()
        }
    }

    fn whole(&self) -> AxEngineIoBuffer {
        self.part(0, self.bytes.len() - GUARD_BYTES)
    }
}

impl Drop for Tensor<'_> {
    fn drop(&mut self) {
        // SAFETY: `new` allocated the memory.
        unsafe {
            if let Ok(free) = symbol::<MemFreeFn>(&self.device.sys, "AX_SYS_MemFree") {
                free(self.phys, self.bytes.as_mut_ptr().cast());
            }
        }
    }
}

/// A kernel in the runtime, and the memory of its tensors.
pub struct Kernel<'a> {
    device: &'a Device,
    handle: *mut c_void,
    run: RunSyncFn,
    pub inputs: Vec<Tensor<'a>>,
    pub outputs: Vec<Tensor<'a>>,
    /// The arguments of a launch: inputs, then outputs.
    bound: [Vec<AxEngineIoBuffer>; 2],
}

impl<'a> Kernel<'a> {
    /// Load a kernel and make memory for its tensors.
    pub fn load(device: &'a Device, axmodel: &[u8]) -> Result<Self, String> {
        let mut kernel = Self::open(device, axmodel)?;
        // SAFETY: the types agree with the vendor headers.
        unsafe {
            let mut info = ptr::null_mut();
            let io_info = symbol::<GetIoInfoFn>(&device.engine, "AX_ENGINE_GetIOInfo")?;
            check("AX_ENGINE_GetIOInfo", io_info(kernel.handle, &mut info))?;
            let info = &*info;
            for i in 0..info.n_input_size as usize {
                let meta = &*info.p_inputs.add(i);
                kernel.inputs.push(Tensor::new(device, meta)?);
            }
            for i in 0..info.n_output_size as usize {
                let meta = &*info.p_outputs.add(i);
                kernel.outputs.push(Tensor::new(device, meta)?);
            }
        }
        kernel.bound = [&kernel.inputs, &kernel.outputs]
            .map(|tensors| tensors.iter().map(Tensor::whole).collect());
        Ok(kernel)
    }

    /// Load a kernel that has no arguments yet.
    pub fn open(device: &'a Device, axmodel: &[u8]) -> Result<Self, String> {
        let engine = &device.engine;
        // SAFETY: the types agree with the vendor headers.
        unsafe {
            let create = symbol::<CreateHandleFn>(engine, "AX_ENGINE_CreateHandle")?;
            let mut kernel = Self {
                device,
                handle: ptr::null_mut(),
                run: symbol(engine, "AX_ENGINE_RunSync")?,
                inputs: Vec::new(),
                outputs: Vec::new(),
                bound: [Vec::new(), Vec::new()],
            };
            let bytes = u32::try_from(axmodel.len()).map_err(|e| e.to_string())?;
            let code = create(&mut kernel.handle, axmodel.as_ptr().cast(), bytes);
            check("AX_ENGINE_CreateHandle", code)?;
            let context = symbol::<CreateCtxFn>(engine, "AX_ENGINE_CreateContext")?;
            check("AX_ENGINE_CreateContext", context(kernel.handle))?;
            Ok(kernel)
        }
    }

    /// Add the next input or output. Its memory must stay until the last run.
    pub fn bind(&mut self, is_output: bool, part: AxEngineIoBuffer) {
        self.bound[usize::from(is_output)].push(part);
    }

    pub fn run(&mut self) -> Result<(), String> {
        let [inputs, outputs] = &mut self.bound;
        let mut io = AxEngineIo {
            p_inputs: inputs.as_mut_ptr(),
            n_input_size: inputs.len() as u32,
            p_outputs: outputs.as_mut_ptr(),
            n_output_size: outputs.len() as u32,
            n_batch_size: 0,
            p_io_setting: ptr::null_mut(),
            u64_reserved: [0; 11],
        };
        // SAFETY: the handle and all buffers stay valid until the call returns.
        check("AX_ENGINE_RunSync", unsafe {
            (self.run)(self.handle, &mut io)
        })
    }
}

impl Drop for Kernel<'_> {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        // SAFETY: `load` made the handle.
        unsafe {
            let destroy = symbol(&self.device.engine, "AX_ENGINE_DestroyHandle");
            if let Ok(destroy) = destroy.map(|f: DestroyHandleFn| f) {
                destroy(self.handle);
            }
        }
    }
}
