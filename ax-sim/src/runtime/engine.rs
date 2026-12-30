//! `libax_engine.so`: kernels in `.axmodel` files.

use super::{buffer, bytes_at, give, lock, report, sys, Users, MEMORY};
use crate::exec::{Kernel, ADDRESS_UNIT};
use ax_tinyc::asm::{read_arguments, Argument};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

const INIT: &str = "AX_ENGINE_Init";
static USERS: Users = Users::new();
static MODELS: Mutex<Option<HashMap<usize, Arc<Model>>>> = Mutex::new(None);

#[repr(C)]
pub struct AxEngineNpuAttr {
    e_hard_mode: i32,
    reserve: [u32; 8],
}

#[repr(C)]
pub struct AxEngineIoMeta {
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
pub struct AxEngineIoInfo {
    p_inputs: *mut AxEngineIoMeta,
    n_input_size: u32,
    p_outputs: *mut AxEngineIoMeta,
    n_output_size: u32,
    n_max_batch_size: u32,
    b_dynamic_batch_size: i32,
    u64_reserved: [u64; 11],
}

#[repr(C)]
pub struct AxEngineIoBuffer {
    phy_addr: u64,
    p_vir_addr: *mut c_void,
    n_size: u64,
    p_stride: *mut i32,
    n_stride_size: u8,
    u64_reserved: [u64; 11],
}

#[repr(C)]
pub struct AxEngineIo {
    p_inputs: *mut AxEngineIoBuffer,
    n_input_size: u32,
    p_outputs: *mut AxEngineIoBuffer,
    n_output_size: u32,
    n_batch_size: u32,
    p_io_setting: *mut c_void,
    u64_reserved: [u64; 11],
}

/// Descriptions of tensors, and the memory that they point to.
struct Metas {
    metas: Vec<AxEngineIoMeta>,
    _names: Vec<CString>,
    _shapes: Vec<Vec<i32>>,
}

impl Metas {
    fn new(arguments: &[Argument]) -> Result<Self, String> {
        let (mut metas, mut names, mut shapes) = (Vec::new(), Vec::new(), Vec::new());
        for argument in arguments {
            let name = CString::new(argument.name.as_str()).map_err(|e| e.to_string())?;
            let mut shape: Vec<i32> = argument.shape.iter().map(|&d| d as i32).collect();
            metas.push(AxEngineIoMeta {
                p_name: name.as_ptr().cast_mut(),
                p_shape: shape.as_mut_ptr(),
                n_shape_size: shape.len() as u8,
                // The vendor values of the next three fields are not known.
                e_layout: 0,
                e_memory_type: 0,
                e_data_type: 0,
                p_extra_meta: null_mut(),
                n_size: argument.bytes(),
                n_quantization_value: 0,
                p_stride: null_mut(),
                u64_reserved: [0; 8],
            });
            names.push(name);
            shapes.push(shape);
        }
        Ok(Self {
            metas,
            _names: names,
            _shapes: shapes,
        })
    }
}

/// Where the runtime finds a tensor of a kernel.
enum Source {
    Input(usize),
    Output(usize),
    /// Offsets of all tensors are 0.
    Zeros,
}

struct Model {
    kernel: Kernel<'static>,
    sources: Vec<Source>,
    zeros: u64,
    info: AxEngineIoInfo,
    _inputs: Metas,
    _outputs: Metas,
}

// SAFETY: nothing changes a model after its creation.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // `new` made the allocation, so there is no error.
        let _ = MEMORY.free(self.zeros);
    }
}

impl Model {
    fn new(axmodel: &[u8]) -> Result<Self, String> {
        const OFFSET_BYTES: u64 = 4;
        let kernel = Kernel::from_axmodel(&MEMORY, axmodel)?;
        let (inputs, outputs) = read_arguments(axmodel)?;
        let find = |all: &[Argument], name: &str| all.iter().position(|a| a.name == name);
        let mut sources = Vec::new();
        for region in kernel.inputs() {
            sources.push(match find(&inputs, &region.name) {
                Some(index) => Source::Input(index),
                None if region.name.ends_with("_offset") && region.bytes == OFFSET_BYTES => {
                    Source::Zeros
                }
                None => return Err(format!("the file does not declare {}", region.name)),
            });
        }
        for region in kernel.outputs() {
            let index = find(&outputs, &region.name);
            let index = index.ok_or_else(|| format!("the file does not declare {}", region.name));
            sources.push(Source::Output(index?));
        }
        let (mut inputs, mut outputs) = (Metas::new(&inputs)?, Metas::new(&outputs)?);
        let info = AxEngineIoInfo {
            p_inputs: inputs.metas.as_mut_ptr(),
            n_input_size: inputs.metas.len() as u32,
            p_outputs: outputs.metas.as_mut_ptr(),
            n_output_size: outputs.metas.len() as u32,
            n_max_batch_size: 0,
            b_dynamic_batch_size: 0,
            u64_reserved: [0; 11],
        };
        let (zeros, _) = MEMORY.alloc(OFFSET_BYTES, ADDRESS_UNIT, false)?;
        Ok(Self {
            kernel,
            sources,
            zeros,
            info,
            _inputs: inputs,
            _outputs: outputs,
        })
    }

    /// # Safety
    /// The pointers in `io` must be valid.
    unsafe fn run(&self, io: &AxEngineIo) -> Result<(), String> {
        if io.n_batch_size > 1 {
            return Err("batches of the runtime are not supported".into());
        }
        let counts = (io.n_input_size, io.n_output_size);
        let known = (self.info.n_input_size, self.info.n_output_size);
        if counts != known {
            return Err(format!("the tensor counts are {counts:?}, not {known:?}"));
        }
        let regions = self.kernel.inputs().iter().chain(self.kernel.outputs());
        let mut arguments = Vec::new();
        for (region, source) in regions.zip(&self.sources) {
            let given = match *source {
                Source::Input(index) => &*io.p_inputs.add(index),
                Source::Output(index) => &*io.p_outputs.add(index),
                Source::Zeros => {
                    arguments.push(self.zeros);
                    continue;
                }
            };
            let (address, size) = (given.phy_addr, given.n_size);
            arguments.push(buffer(&region.name, address, size, region.bytes)?);
        }
        super::run(&self.kernel, &arguments)
    }
}

fn model(handle: *mut c_void) -> Result<Arc<Model>, String> {
    let models = lock(&MODELS);
    let model = models.as_ref().and_then(|m| m.get(&(handle as usize)));
    model
        .cloned()
        .ok_or_else(|| "the handle is not valid".into())
}

#[no_mangle]
pub extern "C" fn AX_ENGINE_GetVersion() -> *const c_char {
    concat!("ax-sim ", env!("CARGO_PKG_VERSION"), "\0")
        .as_ptr()
        .cast()
}

#[no_mangle]
pub extern "C" fn AX_ENGINE_Init(_attr: *const AxEngineNpuAttr) -> c_int {
    let result = sys::USERS.check("AX_SYS_Init").map(|()| USERS.add());
    report("AX_ENGINE_Init", result)
}

#[no_mangle]
pub extern "C" fn AX_ENGINE_Deinit() -> c_int {
    report("AX_ENGINE_Deinit", USERS.remove(INIT))
}

/// # Safety
/// `handle` must be valid for a write, and `data` must have `bytes` bytes.
#[no_mangle]
pub unsafe extern "C" fn AX_ENGINE_CreateHandle(
    handle: *mut *mut c_void,
    data: *const c_void,
    bytes: u32,
) -> c_int {
    let create = || {
        USERS.check(INIT)?;
        let model = Arc::new(Model::new(bytes_at(data, bytes)?)?);
        let key = Arc::as_ptr(&model);
        give(handle, key.cast_mut().cast())?;
        let mut models = lock(&MODELS);
        models.get_or_insert_default().insert(key as usize, model);
        Ok(())
    };
    report("AX_ENGINE_CreateHandle", create())
}

#[no_mangle]
pub extern "C" fn AX_ENGINE_DestroyHandle(handle: *mut c_void) -> c_int {
    let destroy = || {
        let model = model(handle)?;
        let mut models = lock(&MODELS);
        models.get_or_insert_default().remove(&(handle as usize));
        drop(models);
        drop(model);
        Ok(())
    };
    report("AX_ENGINE_DestroyHandle", destroy())
}

#[no_mangle]
pub extern "C" fn AX_ENGINE_CreateContext(handle: *mut c_void) -> c_int {
    report("AX_ENGINE_CreateContext", model(handle).map(drop))
}

/// # Safety
/// `info` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn AX_ENGINE_GetIOInfo(
    handle: *mut c_void,
    info: *mut *mut AxEngineIoInfo,
) -> c_int {
    let result = model(handle).and_then(|m| give(info, (&raw const m.info).cast_mut()));
    report("AX_ENGINE_GetIOInfo", result)
}

/// # Safety
/// `io` and the pointers in it must be valid.
#[no_mangle]
pub unsafe extern "C" fn AX_ENGINE_RunSync(handle: *mut c_void, io: *mut AxEngineIo) -> c_int {
    let run = || model(handle)?.run(io.as_ref().ok_or("the tensors are null")?);
    report("AX_ENGINE_RunSync", run())
}
