//! `libax_interpreter.so`: kernels without a container, and streams of tasks.
//!
//! The tasks of a stream run in order. The priority of a stream has no effect here.

use super::{buffer, bytes_at, give, lock, report, Kernel, Users, ERROR, SERVER};
use crate::protocol::Request;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr::null;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;

const INIT: &str = "AX_NPU_Init_with_attr";
const PRIORITIES: u8 = 3;
static USERS: Users = Users::new();
static MODELS: Mutex<Option<HashMap<u32, Arc<Model>>>> = Mutex::new(None);
static STREAMS: Mutex<Option<HashMap<u16, Sender<Task>>>> = Mutex::new(None);
static NEXT: AtomicU32 = AtomicU32::new(1);

#[repr(C)]
pub struct AxNpuIoMeta {
    pub name: *const c_char,
    pub size: u64,
    pub offset: u64,
    /// 0 for an input.
    pub io_type: u32,
    pub mem_type: u32,
    pub flags: u8,
    pub _pad: [u8; 15],
}

#[repr(C)]
pub struct AxNpuIoInfo {
    pub io_meta: *const AxNpuIoMeta,
    pub io_num: u32,
    pub _pad0: u32,
    pub io_meta_copy: *const AxNpuIoMeta,
    pub io_num_copy: u32,
    pub _pad1: u32,
    /// The type of this data is not known, so it is null here.
    pub io_specs: *const c_void,
    pub _reserved: u64,
    pub total_specs: u32,
    pub specs_off: u32,
    pub input_num: u32,
    pub input_off: u32,
    pub output_num: u32,
    pub output_off: u32,
    pub swap_num: u32,
    pub swap_off: u32,
    pub param_num: u32,
    pub param_off: u32,
    pub shared_num: u32,
    pub shared_off: u32,
}

#[repr(C)]
pub struct AxNpuStreamAttr {
    pub priority: u8,
    pub stream_type: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AxNpuStreamId {
    pub id: u16,
    pub priority: u8,
    pub stream_type: u8,
}

#[repr(C)]
pub struct AxNpuIoBuf {
    pub phy_addr: u64,
    pub vir_addr: *mut c_void,
    pub size: u64,
}

type FinishCallback = unsafe extern "C" fn(
    handle: u32,
    task_id: u32,
    thread_idx: u32,
    status: i32,
    user_data: *mut c_void,
);

#[repr(C)]
pub struct AxNpuTask {
    pub io_bufs: *const AxNpuIoBuf,
    pub io_count: u32,
    pub _pad: u32,
    pub finish_cb: Option<FinishCallback>,
    pub user_data: *mut c_void,
}

#[repr(C)]
pub struct AxNpuTaskAttr {
    pub reserved0: u32,
    pub priority: u32,
    pub stream_id: AxNpuStreamId,
    pub reserved1: u32,
}

struct Model {
    kernel: Kernel,
    info: AxNpuIoInfo,
    _metas: Vec<AxNpuIoMeta>,
    _names: Vec<CString>,
}

// SAFETY: nothing changes a model after its creation.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    fn new(neu: &[u8]) -> Result<Self, String> {
        let kernel = Kernel::load(&Request::LoadNeu(neu.to_vec()))?;
        let inputs = kernel.0.inputs.len();
        let (mut metas, mut names) = (Vec::new(), Vec::new());
        for (index, region) in kernel.regions().enumerate() {
            let name = CString::new(region.name.as_str()).map_err(|e| e.to_string())?;
            metas.push(AxNpuIoMeta {
                name: name.as_ptr(),
                size: region.bytes,
                offset: 0,
                io_type: (index >= inputs).into(),
                mem_type: 0,
                flags: 0,
                _pad: [0; 15],
            });
            names.push(name);
        }
        let (count, inputs) = (metas.len() as u32, inputs as u32);
        let info = AxNpuIoInfo {
            io_meta: metas.as_ptr(),
            io_num: count,
            _pad0: 0,
            io_meta_copy: metas.as_ptr(),
            io_num_copy: count,
            _pad1: 0,
            io_specs: null(),
            _reserved: 0,
            total_specs: count,
            specs_off: 0,
            input_num: inputs,
            input_off: 0,
            output_num: count - inputs,
            output_off: inputs,
            swap_num: 0,
            swap_off: 0,
            param_num: 0,
            param_off: 0,
            shared_num: 0,
            shared_off: 0,
        };
        Ok(Self {
            kernel,
            info,
            _metas: metas,
            _names: names,
        })
    }
}

struct Task {
    id: u32,
    handle: u32,
    model: Arc<Model>,
    arguments: Vec<u64>,
    finish: Option<FinishCallback>,
    user_data: *mut c_void,
}

// SAFETY: the runtime gives the user data only to the callback, as the vendor library does.
unsafe impl Send for Task {}

fn work(tasks: Receiver<Task>) {
    for task in tasks {
        let result = task.model.kernel.run(task.arguments);
        let status = report("a task of a stream", result);
        // The caller can release the kernel as soon as the callback starts.
        drop(task.model);
        if let Some(finish) = task.finish {
            // SAFETY: the caller gave this callback and its data.
            unsafe { finish(task.handle, task.id, 0, status, task.user_data) };
        }
    }
}

fn model(handle: u32) -> Result<Arc<Model>, String> {
    let models = lock(&MODELS);
    let model = models.as_ref().and_then(|m| m.get(&handle));
    model
        .cloned()
        .ok_or_else(|| "the handle is not valid".into())
}

#[no_mangle]
pub extern "C" fn AX_NPU_Init_with_attr(_attr: *const c_void) -> c_int {
    let result = SERVER.connect().map(|()| USERS.add());
    report("AX_NPU_Init_with_attr", result)
}

/// # Safety
/// `handle` must be valid for a write, and `neu` must have `bytes` bytes.
#[no_mangle]
pub unsafe extern "C" fn AX_NPU_Create_handle(
    handle: *mut u32,
    neu: *const c_void,
    bytes: u32,
    _attr: *const c_void,
) -> c_int {
    let create = || {
        USERS.check(INIT)?;
        let model = Arc::new(Model::new(bytes_at(neu, bytes)?)?);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        give(handle, id)?;
        lock(&MODELS).get_or_insert_default().insert(id, model);
        Ok(())
    };
    report("AX_NPU_Create_handle", create())
}

#[no_mangle]
pub extern "C" fn AX_NPU_Destroy_handle(handle: u32) -> c_int {
    let model = lock(&MODELS).get_or_insert_default().remove(&handle);
    let result = model.map(drop).ok_or_else(|| "no such handle".into());
    report("AX_NPU_Destroy_handle", result)
}

#[no_mangle]
pub extern "C" fn AX_NPU_Get_io_info(handle: u32) -> *const AxNpuIoInfo {
    match model(handle) {
        // The table keeps the model until the call to `AX_NPU_Destroy_handle`.
        Ok(model) => &raw const model.info,
        Err(error) => {
            report("AX_NPU_Get_io_info", Err(error));
            null()
        }
    }
}

/// # Safety
/// `attr` must be null or valid, and `stream` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn AX_NPU_Create_stream(
    attr: *const AxNpuStreamAttr,
    stream: *mut AxNpuStreamId,
) -> c_int {
    let create = || {
        USERS.check(INIT)?;
        let attr = attr.as_ref().ok_or("the attributes are null")?;
        if attr.priority >= PRIORITIES || attr.stream_type != 0 {
            let AxNpuStreamAttr {
                priority,
                stream_type,
            } = attr;
            return Err(format!("priority {priority} of type {stream_type}"));
        }
        let mut streams = lock(&STREAMS);
        let streams = streams.get_or_insert_default();
        let id = (1..=u16::MAX).find(|id| !streams.contains_key(id));
        let id = id.ok_or("there are too many streams")?;
        give(
            stream,
            AxNpuStreamId {
                id,
                priority: attr.priority,
                stream_type: attr.stream_type,
            },
        )?;
        let (sender, tasks) = channel();
        let worker = thread::Builder::new().name(format!("npu-client stream {id}"));
        let worker = worker.spawn(move || work(tasks));
        worker.map_err(|e| e.to_string())?;
        streams.insert(id, sender);
        Ok(())
    };
    report("AX_NPU_Create_stream", create())
}

/// The tasks that are in the stream still run.
///
/// # Safety
/// `stream` must be null or valid.
#[no_mangle]
pub unsafe extern "C" fn AX_NPU_Destroy_stream(stream: *const AxNpuStreamId) -> c_int {
    let destroy = || {
        let id = stream.as_ref().ok_or("the stream is null")?.id;
        let sender = lock(&STREAMS).get_or_insert_default().remove(&id);
        sender.map(drop).ok_or_else(|| "no such stream".into())
    };
    report("AX_NPU_Destroy_stream", destroy())
}

/// # Safety
/// The pointers, and the pointers in the task, must be valid.
#[no_mangle]
pub unsafe extern "C" fn AX_NPU_Create_task(
    handle: u32,
    task: *const AxNpuTask,
    attr: *const AxNpuTaskAttr,
    task_id: *mut u32,
) -> c_int {
    let create = || {
        let model = model(handle)?;
        let task = task.as_ref().ok_or("the task is null")?;
        let attr = attr.as_ref().ok_or("the attributes are null")?;
        if task.io_count != model.info.io_num {
            let (given, known) = (task.io_count, model.info.io_num);
            return Err(format!("the task has {given} tensors, not {known}"));
        }
        let mut arguments = Vec::new();
        for (index, region) in model.kernel.regions().enumerate() {
            let given = &*task.io_bufs.add(index);
            arguments.push(buffer(region, given.phy_addr, given.size)?);
        }
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        give(task_id, id)?;
        let task = Task {
            id,
            handle,
            model,
            arguments,
            finish: task.finish_cb,
            user_data: task.user_data,
        };
        let streams = lock(&STREAMS);
        let stream = streams.as_ref().and_then(|s| s.get(&attr.stream_id.id));
        let stream = stream.ok_or("no such stream")?;
        let sent = stream.send(task);
        sent.map_err(|_| "the stream stopped".into())
    };
    report("AX_NPU_Create_task", create())
}

/// What the device does with the other tasks of the stream is not known, so this is an error.
#[no_mangle]
pub extern "C" fn AX_NPU_Cancel_task(_task_id: u32) -> c_int {
    report("AX_NPU_Cancel_task", Err("not supported".into()));
    ERROR
}

const _: () = assert!(size_of::<AxNpuIoMeta>() == 0x30);
const _: () = assert!(size_of::<AxNpuIoInfo>() == 0x60);
const _: () = assert!(size_of::<AxNpuTask>() == 0x20);
const _: () = assert!(size_of::<AxNpuTaskAttr>() == 0x10);
