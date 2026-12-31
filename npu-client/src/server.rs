//! The simulator server, from the side of the client.

use super::lock;
use crate::memory::Memory;
use crate::protocol::{Answer, Connection, Loaded, Request, DEFAULT_ADDRESS};
use std::net::TcpStream;
use std::sync::Mutex;

/// The variable with the host name and port of the server.
const ADDRESS: &str = "NPU_SIM_SERVER";

/// Connections of one session. Each call uses one connection from its start to its end, so
/// threads can load and run kernels at the same time.
pub struct Server {
    session: Mutex<Option<u64>>,
    idle: Mutex<Vec<Connection>>,
}

impl Server {
    pub const fn new() -> Self {
        Self {
            session: Mutex::new(None),
            idle: Mutex::new(Vec::new()),
        }
    }

    fn open(&self) -> Result<Connection, String> {
        let address = match std::env::var(ADDRESS) {
            Ok(address) => address,
            Err(std::env::VarError::NotPresent) => DEFAULT_ADDRESS.into(),
            Err(error) => return Err(format!("{ADDRESS}: {error}")),
        };
        // The first connection makes the session, and other threads wait for it.
        let mut session = lock(&self.session);
        let stream = TcpStream::connect(&address).map_err(|e| {
            format!("no server at {address}: {e}. Start `npu-sim serve`, or set {ADDRESS}")
        })?;
        let joined = Connection::new(stream).and_then(|mut connection| {
            let joined = connection.join(session.unwrap_or(0))?;
            Ok((connection, joined))
        });
        let (connection, joined) = joined.map_err(|e| format!("{address}: {e}"))?;
        *session = Some(joined.map_err(|e| format!("{address}: {e}"))?);
        Ok(connection)
    }

    /// Make a connection if there is none, so a program finds a problem at its start.
    pub fn connect(&self) -> Result<(), String> {
        let connection = lock(&self.idle).pop();
        let connection = connection.map_or_else(|| self.open(), Ok)?;
        lock(&self.idle).push(connection);
        Ok(())
    }

    /// Send a request, and give the server the memory that it asks for until its last answer.
    fn call(&self, request: &Request, memory: &Memory) -> Result<Answer, String> {
        let connection = lock(&self.idle).pop();
        let mut connection = connection.map_or_else(|| self.open(), Ok)?;
        // After an I/O error, the connection is not used again.
        let lost = |e| format!("the connection to the server failed: {e}");
        connection.send(request).map_err(lost)?;
        let mut written = Ok(());
        loop {
            match connection.receive().map_err(lost)? {
                Answer::Read(ranges) => {
                    let contents = written.clone().and_then(|()| memory.read_all(&ranges));
                    connection.send(&contents).map_err(lost)?;
                }
                Answer::Write(ranges, data) => {
                    written = written.and_then(|()| memory.write_all(&ranges, &data));
                }
                answer => {
                    lock(&self.idle).push(connection);
                    written?;
                    return match answer {
                        Answer::Failed(error) => Err(error),
                        answer => Ok(answer),
                    };
                }
            }
        }
    }

    pub fn load(&self, request: &Request, memory: &Memory) -> Result<Loaded, String> {
        match self.call(request, memory)? {
            Answer::Loaded(loaded) => Ok(loaded),
            _ => Err("the server did not load the kernel".into()),
        }
    }

    pub fn run(&self, kernel: u32, arguments: Vec<u64>, memory: &Memory) -> Result<(), String> {
        let request = Request::Run { kernel, arguments };
        self.call(&request, memory).map(drop)
    }

    pub fn unload(&self, kernel: u32, memory: &Memory) -> Result<(), String> {
        self.call(&Request::Unload(kernel), memory).map(drop)
    }
}
