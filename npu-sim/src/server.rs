//! Runs kernels for programs that use the client library.
//!
//! Each session is one program and has a chip of its own. The program keeps the memory of the
//! tensors, and a run asks for each part of it at the time of its transfer. So a program can
//! write to that memory while a kernel runs.

use crate::exec::{Chip, Dram, Kernel};
use crate::timing::{simulate_path, Branches, Costs};
use npu_client::protocol::{Answer, Connection, Contents, Loaded, Range, Region, Request, Tensor};
use npu_tinyc::asm::{read_arguments, Argument};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::thread;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The chip and the kernels of one program. The last connection of the program releases them.
#[derive(Default)]
struct Session {
    /// The chip runs one kernel at a time.
    chip: Mutex<Chip>,
    kernels: Mutex<Kernels>,
}

#[derive(Default)]
struct Kernels {
    last: u32,
    by_number: HashMap<u32, Arc<Source>>,
}

/// A kernel, and the file that it is from if it has the description of its tensors.
struct Source {
    kernel: Kernel,
    axmodel: Option<Vec<u8>>,
}

/// A file that gets the predicted time of each run.
pub struct Times {
    pub file: File,
    pub costs: Costs,
}

impl Times {
    fn add(&mut self, name: &str, axmodel: &[u8], branches: &Branches) -> Result<(), String> {
        let report = simulate_path(axmodel, &self.costs, branches)?;
        let line = writeln!(self.file, "{name}\t{:.1}", report.total / 1e3);
        line.map_err(|error| format!("the file of the times: {error}"))
    }
}

#[derive(Default)]
struct Sessions {
    last: u64,
    by_number: HashMap<u64, Weak<Session>>,
}

impl Sessions {
    /// Find a session. The number 0 makes a new one.
    fn find(&mut self, number: u64) -> Result<(u64, Arc<Session>), String> {
        if number != 0 {
            let session = self.by_number.get(&number).and_then(Weak::upgrade);
            let session = session.ok_or("the session ended")?;
            return Ok((number, session));
        }
        self.by_number
            .retain(|_, session| session.strong_count() > 0);
        self.last += 1;
        let session = Arc::new(Session::default());
        self.by_number.insert(self.last, Arc::downgrade(&session));
        Ok((self.last, session))
    }
}

/// The memory of the tensors of a run.
struct Remote<'a>(&'a mut Connection);

fn lost(error: io::Error) -> String {
    format!("the connection to the client failed: {error}")
}

impl Dram for Remote<'_> {
    /// The client checks the tensors before it sends the request.
    fn check(&mut self, _address: u64, _bytes: u64) -> Result<(), String> {
        Ok(())
    }

    fn read(&mut self, ranges: Vec<Range>) -> Result<Vec<u8>, String> {
        let bytes: u64 = ranges.iter().map(|r| r.bytes).sum();
        self.0.send(&Answer::Read(ranges)).map_err(lost)?;
        let data = self.0.receive::<Contents>().map_err(lost)??;
        match data.len() as u64 == bytes {
            true => Ok(data),
            false => Err(format!("the client sent {} bytes, not {bytes}", data.len())),
        }
    }

    fn write(&mut self, ranges: Vec<Range>, data: Vec<u8>) -> Result<(), String> {
        self.0.send(&Answer::Write(ranges, data)).map_err(lost)
    }
}

impl Session {
    fn load(&self, source: Source, declared: [Vec<Argument>; 2]) -> Loaded {
        let regions = |regions: &[npu_tinyc::asm::Region]| -> Vec<Region> {
            let region = |r: &npu_tinyc::asm::Region| Region {
                name: r.name.clone(),
                bytes: r.bytes,
            };
            regions.iter().map(region).collect()
        };
        let [declared_inputs, declared_outputs] = declared.map(|arguments| {
            let tensor = |argument: Argument| Tensor {
                bytes: argument.bytes(),
                name: argument.name,
                shape: argument.shape,
            };
            arguments.into_iter().map(tensor).collect()
        });
        let mut kernels = lock(&self.kernels);
        kernels.last += 1;
        let loaded = Loaded {
            kernel: kernels.last,
            inputs: regions(source.kernel.inputs()),
            outputs: regions(source.kernel.outputs()),
            declared_inputs,
            declared_outputs,
        };
        kernels.by_number.insert(loaded.kernel, Arc::new(source));
        loaded
    }

    fn answer(
        &self,
        request: Request,
        connection: &mut Connection,
        times: Option<&Mutex<Times>>,
    ) -> Result<Answer, String> {
        const NO_KERNEL: &str = "the server does not have the kernel";
        match request {
            Request::LoadAxmodel(axmodel) => {
                let kernel = Kernel::from_axmodel(&axmodel)?;
                let (inputs, outputs) = read_arguments(&axmodel)?;
                let axmodel = times.map(|_| axmodel);
                let source = Source { kernel, axmodel };
                Ok(Answer::Loaded(self.load(source, [inputs, outputs])))
            }
            Request::LoadNeu(neu) => {
                let kernel = Kernel::new(&neu)?;
                let axmodel = None;
                let source = Source { kernel, axmodel };
                Ok(Answer::Loaded(self.load(source, Default::default())))
            }
            Request::Unload(number) => {
                let kernel = lock(&self.kernels).by_number.remove(&number);
                kernel.map(|_| Answer::Done).ok_or_else(|| NO_KERNEL.into())
            }
            Request::Run { kernel, arguments } => {
                let source = lock(&self.kernels).by_number.get(&kernel).cloned();
                let source = source.ok_or(NO_KERNEL)?;
                let Source { kernel, axmodel } = &*source;
                let error = |e| format!("{}: {e}", kernel.name());
                let result = lock(&self.chip).run(kernel, &arguments, &mut Remote(connection));
                let branches = result.map_err(error)?;
                if let (Some(times), Some(axmodel)) = (times, axmodel) {
                    let added = lock(times).add(kernel.name(), axmodel, &branches);
                    added.map_err(error)?;
                }
                Ok(Answer::Done)
            }
        }
    }
}

/// Answer the requests of a connection until the client closes it.
fn work(
    stream: TcpStream,
    sessions: &Mutex<Sessions>,
    times: Option<&Mutex<Times>>,
) -> io::Result<()> {
    let mut connection = Connection::new(stream)?;
    let Some(session) = connection.accept(|number| lock(sessions).find(number))? else {
        return Ok(());
    };
    loop {
        let request = match connection.receive() {
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            request => request?,
        };
        let answer = session.answer(request, &mut connection, times);
        connection.send(&answer.unwrap_or_else(Answer::Failed))?;
    }
}

/// Serve programs until the listener fails.
pub fn serve(listener: &TcpListener, times: Option<Times>) -> io::Result<()> {
    let times = Arc::new(times.map(Mutex::new));
    let sessions = Arc::new(Mutex::new(Sessions::default()));
    loop {
        let (stream, client) = listener.accept()?;
        let (sessions, times) = (sessions.clone(), times.clone());
        thread::Builder::new()
            .name(format!("client {client}"))
            .spawn(move || {
                if let Err(error) = work(stream, &sessions, times.as_ref().as_ref()) {
                    eprintln!("npu-sim: client {client}: {error}");
                }
            })?;
    }
}
