//! Messages between a client and a simulator server.
//!
//! The first message of a connection has `MAGIC`, `VERSION` and the session, or 0 for a new one.
//! The server answers with the session. All connections of a session use the same chip.
//!
//! Then the client sends a request and reads the answer. The memory of the kernels is in the
//! client. While a kernel runs, the server sends requests for that memory on the connection of
//! the run.
//!
//! Numbers are little-endian. The length of a list or of data is a `u64` before it.

use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::TcpStream;

pub const MAGIC: [u8; 8] = *b"npusim\r\n";
pub const VERSION: u32 = 1;
pub const DEFAULT_ADDRESS: &str = "127.0.0.1:8860";

/// Bytes at a physical address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub address: u64,
    pub bytes: u64,
}

/// Memory of a kernel, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub name: String,
    pub bytes: u64,
}

/// A tensor that an `.axmodel` file declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub bytes: u64,
    pub shape: Vec<u32>,
}

/// The arguments of a run are the addresses of `inputs`, then of `outputs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loaded {
    pub kernel: u32,
    pub inputs: Vec<Region>,
    pub outputs: Vec<Region>,
    /// Tensors of the container. A kernel without a container has none.
    pub declared_inputs: Vec<Tensor>,
    pub declared_outputs: Vec<Tensor>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Request {
    /// The answer is `Answer::Loaded`.
    LoadAxmodel(Vec<u8>),
    /// The same for the `neu` FlatBuffer of a kernel.
    LoadNeu(Vec<u8>),
    /// The answer is `Answer::Done`.
    Unload(u32),
    /// The answer is `Answer::Done`, after requests for memory.
    Run { kernel: u32, arguments: Vec<u64> },
}

#[derive(Debug, PartialEq, Eq)]
pub enum Answer {
    Failed(String),
    Done,
    Loaded(Loaded),
    /// The client must send `Memory`.
    Read(Vec<Range>),
    /// The client sends nothing. An error in a write is the answer to the next read.
    Write(Vec<Range>, Vec<u8>),
}

/// What a client sends for `Answer::Read`: the bytes of all ranges, or an error.
pub type Contents = Result<Vec<u8>, String>;

/// One part of a message.
pub trait Part: Sized {
    fn send(&self, to: &mut impl Write) -> io::Result<()>;
    fn receive(from: &mut impl Read) -> io::Result<Self>;
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("invalid {what}"))
}

macro_rules! numbers {
    ($($number:ty)*) => {$(
        impl Part for $number {
            fn send(&self, to: &mut impl Write) -> io::Result<()> {
                to.write_all(&self.to_le_bytes())
            }

            fn receive(from: &mut impl Read) -> io::Result<Self> {
                let mut bytes = [0; size_of::<Self>()];
                from.read_exact(&mut bytes)?;
                Ok(Self::from_le_bytes(bytes))
            }
        }
    )*};
}

numbers!(u32 u64);

/// A structure is its fields in order.
macro_rules! fields {
    ($($name:ident { $($field:ident)* })*) => {$(
        impl Part for $name {
            fn send(&self, to: &mut impl Write) -> io::Result<()> {
                $(self.$field.send(to)?;)*
                Ok(())
            }

            fn receive(from: &mut impl Read) -> io::Result<Self> {
                Ok(Self { $($field: Part::receive(from)?),* })
            }
        }
    )*};
}

fields! {
    Range { address bytes }
    Region { name bytes }
    Tensor { name bytes shape }
    Loaded { kernel inputs outputs declared_inputs declared_outputs }
}

/// An enumeration is the number of the variant, then the fields of the variant.
macro_rules! variants {
    ($($name:ident { $($number:literal $variant:ident $(($($tuple:ident)*))? $({$($field:ident)*})?)* })*) => {$(
        impl Part for $name {
            fn send(&self, to: &mut impl Write) -> io::Result<()> {
                match self {
                    $(Self::$variant $(($($tuple),*))? $({$($field),*})? => {
                        let number: u32 = $number;
                        number.send(to)?;
                        $($($tuple.send(to)?;)*)?
                        $($($field.send(to)?;)*)?
                    })*
                }
                Ok(())
            }

            fn receive(from: &mut impl Read) -> io::Result<Self> {
                match u32::receive(from)? {
                    $($number => {
                        $($(let $tuple = Part::receive(from)?;)*)?
                        $($(let $field = Part::receive(from)?;)*)?
                        Ok(Self::$variant $(($($tuple),*))? $({$($field),*})?)
                    })*
                    _ => Err(invalid(stringify!($name))),
                }
            }
        }
    )*};
}

variants! {
    Request { 1 LoadAxmodel(file) 2 LoadNeu(file) 3 Unload(kernel) 4 Run { kernel arguments } }
    Answer { 0 Failed(error) 1 Done 2 Loaded(kernel) 3 Read(ranges) 4 Write(ranges data) }
}

impl Part for Vec<u8> {
    fn send(&self, to: &mut impl Write) -> io::Result<()> {
        (self.len() as u64).send(to)?;
        to.write_all(self)
    }

    fn receive(from: &mut impl Read) -> io::Result<Self> {
        let bytes = u64::receive(from)?;
        let mut out = Vec::new();
        let size = usize::try_from(bytes).map_err(|_| invalid("length"))?;
        out.try_reserve_exact(size).map_err(|_| invalid("length"))?;
        if from.take(bytes).read_to_end(&mut out)? as u64 != bytes {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(out)
    }
}

impl Part for String {
    fn send(&self, to: &mut impl Write) -> io::Result<()> {
        (self.len() as u64).send(to)?;
        to.write_all(self.as_bytes())
    }

    fn receive(from: &mut impl Read) -> io::Result<Self> {
        Self::from_utf8(Part::receive(from)?).map_err(|_| invalid("text"))
    }
}

macro_rules! lists {
    ($($item:ty)*) => {$(
        impl Part for Vec<$item> {
            fn send(&self, to: &mut impl Write) -> io::Result<()> {
                (self.len() as u64).send(to)?;
                self.iter().try_for_each(|item| item.send(to))
            }

            fn receive(from: &mut impl Read) -> io::Result<Self> {
                (0..u64::receive(from)?).map(|_| Part::receive(from)).collect()
            }
        }
    )*};
}

lists!(u32 u64 Range Region Tensor);

impl Part for Contents {
    fn send(&self, to: &mut impl Write) -> io::Result<()> {
        match self {
            Ok(data) => {
                0u32.send(to)?;
                data.send(to)
            }
            Err(error) => {
                1u32.send(to)?;
                error.send(to)
            }
        }
    }

    fn receive(from: &mut impl Read) -> io::Result<Self> {
        match u32::receive(from)? {
            0 => Ok(Ok(Part::receive(from)?)),
            1 => Ok(Err(Part::receive(from)?)),
            _ => Err(invalid("contents of memory")),
        }
    }
}

/// A connection. The two sides send messages in turn.
pub struct Connection {
    from: BufReader<TcpStream>,
    to: BufWriter<TcpStream>,
}

impl Connection {
    pub fn new(stream: TcpStream) -> io::Result<Self> {
        // Most messages are small, and the other side waits for them.
        stream.set_nodelay(true)?;
        Ok(Self {
            from: BufReader::new(stream.try_clone()?),
            to: BufWriter::new(stream),
        })
    }

    pub fn send(&mut self, message: &impl Part) -> io::Result<()> {
        message.send(&mut self.to)?;
        self.to.flush()
    }

    pub fn receive<T: Part>(&mut self) -> io::Result<T> {
        T::receive(&mut self.from)
    }

    /// Start a connection from the side of the client. Gives the session.
    pub fn join(&mut self, session: u64) -> io::Result<Result<u64, String>> {
        self.to.write_all(&MAGIC)?;
        VERSION.send(&mut self.to)?;
        self.send(&session)?;
        match self.receive()? {
            0u64 => Ok(Err(self.receive()?)),
            session => Ok(Ok(session)),
        }
    }

    /// The other side of `join`. `find` gives the number of the session, and a value for it.
    pub fn accept<T>(
        &mut self,
        find: impl FnOnce(u64) -> Result<(u64, T), String>,
    ) -> io::Result<Option<T>> {
        let mut magic = [0; MAGIC.len()];
        self.from.read_exact(&mut magic)?;
        if magic != MAGIC {
            return Err(invalid("start of a connection"));
        }
        let found = match self.receive()? {
            VERSION => find(self.receive()?),
            other => Err(format!(
                "the client has version {other} of the protocol, and the server has {VERSION}"
            )),
        };
        match found {
            Ok((session, value)) => {
                self.send(&session)?;
                Ok(Some(value))
            }
            Err(error) => {
                0u64.send(&mut self.to)?;
                self.send(&error)?;
                Ok(None)
            }
        }
    }
}
