//! A program that uses the client library, and a server.
use npu_client::interpreter::*;
use npu_client::sys::*;
use npu_tinyc::asm::{write_axmodel, Module};
use npu_tinyc::axmodel::find_dot_neu_span;
use npu_tinyc::compile::{Format, MatMul, Source};
use std::ffi::{c_int, c_void, CStr};
use std::net::TcpListener;
use std::ptr::{null, null_mut};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Once;
use std::thread;
use std::time::{Duration, Instant};

const ECHO: &str = include_str!("../../npu-bench/kernels/echo.mxk");
const OK: c_int = 0;
const WIDTH: usize = 1024;
const FIRST_WEIGHT: u8 = 0x01;

unsafe fn alloc(bytes: usize, cached: bool) -> (AxNpuIoBuf, &'static mut [u8]) {
    let (mut physical, mut host) = (0, null_mut());
    let size = bytes as u64;
    let call = if cached {
        AX_SYS_MemAllocCached
    } else {
        AX_SYS_MemAlloc
    };
    assert_eq!(call(&mut physical, &mut host, size, 128, null()), OK);
    let buffer = AxNpuIoBuf {
        phy_addr: physical,
        vir_addr: host,
        size,
    };
    (buffer, std::slice::from_raw_parts_mut(host.cast(), bytes))
}

unsafe extern "C" fn finish(_: u32, id: u32, _: u32, status: i32, sender: *mut c_void) {
    let sender = &*sender.cast::<Sender<(u32, i32)>>();
    sender.send((id, status)).expect("the test waits");
}

/// Start a server for all tests of this process.
fn start_server() {
    static START: Once = Once::new();
    START.call_once(|| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::env::set_var("NPU_SIM_SERVER", address.to_string());
        thread::spawn(move || npu_sim::server::serve(&listener, None));
    });
}

/// A kernel with a stream for its tasks.
struct Program {
    handle: u32,
    buffers: Vec<AxNpuIoBuf>,
    stream: AxNpuStreamId,
    sender: Box<Sender<(u32, i32)>>,
    done: Receiver<(u32, i32)>,
}

impl Program {
    /// Tensors that are not in `tensors` get zeros.
    unsafe fn new(module: &Module, tensors: &[(&str, &AxNpuIoBuf)]) -> Self {
        let axmodel = write_axmodel(module).unwrap();
        let neu = find_dot_neu_span(&axmodel).unwrap();
        let neu = &axmodel[neu.offset..neu.offset + neu.len];
        assert_eq!(AX_NPU_Init_with_attr(null()), OK);
        let mut handle = 0;
        let bytes = neu.len() as u32;
        let created = AX_NPU_Create_handle(&mut handle, neu.as_ptr().cast(), bytes, null());
        assert_eq!(created, OK);
        let info = &*AX_NPU_Get_io_info(handle);
        let mut buffers = Vec::new();
        for index in 0..info.io_num as usize {
            let meta = &*info.io_meta.add(index);
            let name = CStr::from_ptr(meta.name).to_str().unwrap();
            let (phy_addr, size) = match tensors.iter().find(|(n, _)| *n == name) {
                Some((_, buffer)) => (buffer.phy_addr, buffer.size),
                None => (alloc(meta.size as usize, false).0.phy_addr, meta.size),
            };
            buffers.push(AxNpuIoBuf {
                phy_addr,
                vir_addr: null_mut(),
                size,
            });
        }
        let mut stream = AxNpuStreamId {
            id: 0,
            priority: 0,
            stream_type: 0,
        };
        let attr = AxNpuStreamAttr {
            priority: 1,
            stream_type: 0,
        };
        assert_eq!(AX_NPU_Create_stream(&attr, &mut stream), OK);
        let (sender, done) = channel();
        Self {
            handle,
            buffers,
            stream,
            sender: Box::new(sender),
            done,
        }
    }

    unsafe fn start(&self) -> u32 {
        let task = AxNpuTask {
            io_bufs: self.buffers.as_ptr(),
            io_count: self.buffers.len() as u32,
            _pad: 0,
            finish_cb: Some(finish),
            user_data: (&raw const *self.sender).cast_mut().cast(),
        };
        let attr = AxNpuTaskAttr {
            reserved0: 0,
            priority: 1,
            stream_id: self.stream,
            reserved1: 0,
        };
        let mut id = 0;
        assert_eq!(AX_NPU_Create_task(self.handle, &task, &attr, &mut id), OK);
        id
    }

    unsafe fn close(self) {
        assert_eq!(AX_NPU_Destroy_stream(&self.stream), OK);
        assert_eq!(AX_NPU_Destroy_handle(self.handle), OK);
    }
}

/// Output 0 is `2 * input 0`, and all other outputs are 0.
#[test]
fn a_stream_runs_a_kernel_with_the_memory_that_the_device_sees() {
    start_server();
    let matmul = MatMul {
        cores: 1,
        batch: 1,
        inputs: WIDTH as u32,
        outputs: WIDTH as u32,
        format: Format::S8 { scale: 2.0 },
        codes: None,
    };
    // SAFETY: all pointers stay valid until the last callback.
    unsafe {
        assert_eq!(AX_SYS_Init(), OK);
        let (x, x_bytes) = alloc(WIDTH, true);
        let (weights, weight_bytes) = alloc(WIDTH * WIDTH / 2, false);
        let (y, y_bytes) = alloc(WIDTH, false);
        weight_bytes[0] = FIRST_WEIGHT;
        let tensors = [("a", &x), ("w", &weights), ("out", &y)];
        let program = Program::new(&matmul.module().unwrap(), &tensors);
        let run = || {
            let id = program.start();
            assert_eq!(program.done.recv().unwrap(), (id, OK));
            y_bytes[0]
        };
        x_bytes[0] = 21;
        assert_eq!(run(), 0, "the data is only in the CPU cache");
        let input = x.phy_addr;
        assert_eq!(AX_SYS_MflushCache(input, null_mut(), WIDTH as u64), OK);
        assert_eq!(run(), 42);
        program.close();
        assert_ne!(AX_SYS_MflushCache(input, null_mut(), 1 << 20), OK);
    }
}

#[test]
fn a_kernel_sees_memory_that_the_host_changes_while_it_runs() {
    const WAIT: Duration = Duration::from_secs(20);
    start_server();
    let source = Source::parse(ECHO).unwrap();
    let module = source.module(&["n_cores=4", "times=2147483647"]).unwrap();
    // SAFETY: all pointers stay valid until the callback, and the shared words are volatile.
    unsafe {
        assert_eq!(AX_SYS_Init(), OK);
        let (bell, _) = alloc(4 * 32, false);
        let (answer, _) = alloc(4 * 32, false);
        let program = Program::new(&module, &[("bell", &bell), ("answer", &answer)]);
        let (bell, answer) = (bell.vir_addr.cast::<u32>(), answer.vir_addr.cast::<u32>());
        bell.write_volatile(1);
        let id = program.start();
        for value in [1, 2, 3] {
            bell.write_volatile(value);
            let start = Instant::now();
            while answer.read_volatile() != value {
                assert!(start.elapsed() < WAIT, "no answer to {value}");
                thread::yield_now();
            }
        }
        assert!(program.done.try_recv().is_err(), "the kernel must not end");
        bell.write_volatile(0);
        assert_eq!(program.done.recv_timeout(WAIT).unwrap(), (id, OK));
        program.close();
    }
}
