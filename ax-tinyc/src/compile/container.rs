//! Writes a compiled kernel as an `.axmodel`: an ONNX model with one `neu mode` node.

use super::kernel::{Pointer, OCM_END, OCM_START};
use super::schedule::CoreCode;
use flatbuffers::{FlatBufferBuilder, TableFinishedWIPOffset, WIPOffset};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementType {
    U8,
    S8,
}

impl ElementType {
    fn onnx(self) -> u64 {
        match self {
            Self::U8 => 2,
            Self::S8 => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::U8 => "U8",
            Self::S8 => "S8",
        }
    }
}

/// A tensor in DRAM that the caller supplies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Argument {
    pub name: &'static str,
    pub element: ElementType,
    pub shape: Vec<u32>,
}

impl Argument {
    fn bytes(&self) -> u64 {
        self.shape.iter().map(|&n| u64::from(n)).product()
    }
}

/// Arguments of a kernel in the order of its DRAM pointers.
///
/// The runtime supplies shared memory, then each argument and the byte offset in it, then
/// the constants.
#[derive(Clone, Debug)]
pub struct Signature {
    pub name: &'static str,
    pub inputs: Vec<Argument>,
    pub output: Argument,
    pub params: Vec<u8>,
}

/// Pointers to an argument and to its byte offset.
#[derive(Clone, Copy, Debug)]
pub struct ArgumentPointers {
    pub data: Pointer,
    pub offset: Pointer,
}

impl Signature {
    pub fn argument(&self, index: usize) -> ArgumentPointers {
        let data = 1 + 2 * index as u32;
        ArgumentPointers {
            data: Pointer(data),
            offset: Pointer(data + 1),
        }
    }

    pub fn output_pointers(&self) -> ArgumentPointers {
        self.argument(self.inputs.len())
    }

    pub fn params_pointer(&self) -> Pointer {
        Pointer(1 + 2 * (self.inputs.len() as u32 + 1))
    }
}

type Table = WIPOffset<TableFinishedWIPOffset>;

enum Field {
    U8(u8),
    U32(u32),
    U64(u64),
    Ref(u32),
}

fn table(fbb: &mut FlatBufferBuilder, fields: &[(u16, Field)]) -> Table {
    let start = fbb.start_table();
    for (index, field) in fields {
        let slot = 4 + 2 * index;
        match field {
            Field::U8(v) => fbb.push_slot_always(slot, *v),
            Field::U32(v) => fbb.push_slot_always(slot, *v),
            Field::U64(v) => fbb.push_slot_always(slot, *v),
            Field::Ref(at) => fbb.push_slot_always(slot, Table::new(*at)),
        }
    }
    WIPOffset::new(fbb.end_table(start).value())
}

fn tables(fbb: &mut FlatBufferBuilder, items: &[Table]) -> Field {
    Field::Ref(fbb.create_vector(items).value())
}

fn text(fbb: &mut FlatBufferBuilder, value: &str) -> Field {
    Field::Ref(fbb.create_string(value).value())
}

/// Name and size of a DRAM tensor.
fn tensor(fbb: &mut FlatBufferBuilder, name: &str, bytes: u64) -> Table {
    let name = text(fbb, name);
    table(fbb, &[(0, name), (2, Field::U64(bytes))])
}

fn core_table(
    fbb: &mut FlatBufferBuilder,
    signature: &Signature,
    code: &CoreCode,
    multicore: bool,
) -> Table {
    let words = Field::Ref(fbb.create_vector(&code.words).value());
    let mut programs = Vec::new();
    for span in &code.programs {
        let fields = [
            (0, Field::U8(span.vnpu)),
            (1, Field::U32(span.bytes)),
            (2, Field::U32(span.offset)),
        ];
        programs.push(table(fbb, &fields));
    }
    let programs = tables(fbb, &programs);
    let microcode = table(fbb, &[(0, programs), (1, words)]);
    let ocm = [
        (0, Field::U32(OCM_END - OCM_START)),
        (1, Field::U32(OCM_START)),
    ];
    let ocm = table(fbb, &ocm);

    let mut names = vec![SHARED_MEMORY.to_string()];
    for argument in signature.inputs.iter().chain([&signature.output]) {
        names.push(argument.name.to_string());
        names.push(offset_name(argument));
    }
    names.push(PARAMS.to_string());
    if multicore {
        names.push(CORE_SHARED_MEMORY.to_string());
    }
    let mut pointers = Vec::new();
    for (index, name) in names.iter().enumerate() {
        let name = text(fbb, name);
        pointers.push(table(fbb, &[(0, name), (1, Field::U32(index as u32))]));
    }
    let pointers = tables(fbb, &pointers);
    let fields = [
        (0, Field::Ref(microcode.value())),
        (1, Field::Ref(ocm.value())),
        (2, pointers),
    ];
    table(fbb, &fields)
}

const SHARED_MEMORY: &str = "shmem";
/// Memory for data that cores share. A kernel for many cores must declare it.
const CORE_SHARED_MEMORY: &str = "_sys_global_sm_base";
const PARAMS: &str = "params";
const NEU_TENSOR: &str = "npu_0_dot_neu";

fn offset_name(argument: &Argument) -> String {
    format!("{}_offset", argument.name)
}

fn neu(signature: &Signature, cores: &[CoreCode]) -> Vec<u8> {
    const OFFSET_BYTES: u64 = 4;
    const SHARED_MEMORY_BYTES: u64 = 6 << 20;
    const SHARED_MEMORY_KIND: u8 = 2;
    const CORE_SHARED_MEMORY_BYTES: u64 = 0x30;
    const CORE_SHARED_MEMORY_KIND: u8 = 3;
    const TARGET_AX8860P: u8 = 4;
    let fbb = &mut FlatBufferBuilder::new();
    let multicore = cores.len() > 1;
    let mut core_tables = Vec::new();
    for code in cores {
        core_tables.push(core_table(fbb, signature, code, multicore));
    }
    let core_tables = tables(fbb, &core_tables);

    let contents = Field::Ref(fbb.create_vector(&signature.params).value());
    let name = text(fbb, PARAMS);
    let constants = [table(fbb, &[(0, contents), (1, name)])];
    let constants = tables(fbb, &constants);

    let mut inputs = Vec::new();
    for argument in &signature.inputs {
        inputs.push(tensor(fbb, argument.name, argument.bytes()));
        inputs.push(tensor(fbb, &offset_name(argument), OFFSET_BYTES));
    }
    inputs.push(tensor(fbb, &offset_name(&signature.output), OFFSET_BYTES));
    let inputs = tables(fbb, &inputs);
    let outputs = [tensor(fbb, signature.output.name, signature.output.bytes())];
    let outputs = tables(fbb, &outputs);
    let swaps = tables(fbb, &[]);
    let params = [tensor(fbb, PARAMS, signature.params.len() as u64)];
    let params = tables(fbb, &params);
    let mut regions = vec![(SHARED_MEMORY, SHARED_MEMORY_BYTES, SHARED_MEMORY_KIND)];
    if multicore {
        regions.push((
            CORE_SHARED_MEMORY,
            CORE_SHARED_MEMORY_BYTES,
            CORE_SHARED_MEMORY_KIND,
        ));
    }
    let mut shared = Vec::new();
    for (name, bytes, kind) in regions {
        let name = text(fbb, name);
        let fields = [(0, name), (2, Field::U64(bytes)), (3, Field::U8(kind))];
        shared.push(table(fbb, &fields));
    }
    let shared = tables(fbb, &shared);
    let memory = table(
        fbb,
        &[
            (0, inputs),
            (1, outputs),
            (2, swaps),
            (3, params),
            (4, shared),
        ],
    );

    let version = table(fbb, &[(0, Field::U8(1)), (1, Field::U8(1))]);
    let target = table(fbb, &[(0, Field::U8(TARGET_AX8860P))]);
    let name = text(fbb, signature.name);
    let fields = [
        (0, Field::Ref(version.value())),
        (1, Field::Ref(target.value())),
        (3, Field::U8(1)),
        (4, name),
        (5, Field::Ref(memory.value())),
        (6, constants),
        (7, core_tables),
    ];
    let root = table(fbb, &fields);
    fbb.finish_minimal(root);
    fbb.finished_data().to_vec()
}

/// Protobuf message in construction.
#[derive(Default)]
struct Message(Vec<u8>);

impl Message {
    fn varint(&mut self, mut value: u64) {
        while value >= 0x80 {
            self.0.push(value as u8 | 0x80);
            value >>= 7;
        }
        self.0.push(value as u8);
    }

    fn number(mut self, field: u64, value: u64) -> Self {
        self.varint(field << 3);
        self.varint(value);
        self
    }

    fn bytes(mut self, field: u64, value: &[u8]) -> Self {
        self.varint((field << 3) | 2);
        self.varint(value.len() as u64);
        self.0.extend_from_slice(value);
        self
    }

    fn text(self, field: u64, value: &str) -> Self {
        self.bytes(field, value.as_bytes())
    }

    fn message(self, field: u64, value: Message) -> Self {
        self.bytes(field, &value.0)
    }
}

/// ONNX `AttributeProto`.
fn text_attribute(name: &str, value: &str) -> Message {
    const TYPE_STRING: u64 = 3;
    Message::default()
        .text(1, name)
        .text(4, value)
        .number(20, TYPE_STRING)
}

/// ONNX `ValueInfoProto`.
fn value_info(argument: &Argument) -> Message {
    let mut shape = Message::default();
    for &size in &argument.shape {
        shape = shape.message(1, Message::default().number(1, u64::from(size)));
    }
    let tensor = Message::default()
        .number(1, argument.element.onnx())
        .message(2, shape);
    Message::default()
        .text(1, argument.name)
        .message(2, Message::default().message(1, tensor))
}

fn node(signature: &Signature) -> Message {
    const TYPE_INT: u64 = 2;
    let mut node = Message::default();
    for input in &signature.inputs {
        node = node.text(1, input.name);
    }
    let output = &signature.output;
    let outputs_info = format!(
        "{{\"{}\": [\"{}\", {:?}]}}",
        output.name,
        output.element.name(),
        output.shape
    );
    node.text(1, NEU_TENSOR)
        .text(2, output.name)
        .text(3, "npu_0")
        .text(4, "neu mode")
        .message(5, text_attribute("neu_name", "npu_0"))
        .message(5, text_attribute("npu_graph_info", "null"))
        .message(5, text_attribute("outputs_info", &outputs_info))
        .message(
            5,
            Message::default()
                .text(1, "version")
                .number(3, 0)
                .number(20, TYPE_INT),
        )
}

/// Write the model file for a kernel.
pub fn axmodel(signature: &Signature, cores: &[CoreCode]) -> Vec<u8> {
    const IR_VERSION: u64 = 10;
    const OPSET: u64 = 18;
    const TENSOR_UINT8: u64 = 2;
    /// Format version of the container: a small protobuf message in base64.
    const EXTRA_DATA: &str = "EgEwIgAoCQ==";
    let neu = neu(signature, cores);
    let tensor = Message::default()
        .number(1, neu.len() as u64)
        .number(2, TENSOR_UINT8)
        .text(8, NEU_TENSOR)
        .bytes(9, &neu);
    let mut graph = Message::default()
        .message(1, node(signature))
        .text(2, "ax-model")
        .message(5, tensor);
    for input in &signature.inputs {
        graph = graph.message(11, value_info(input));
    }
    graph = graph.message(12, value_info(&signature.output));
    for argument in signature.inputs.iter().chain([&signature.output]) {
        graph = graph.message(13, value_info(argument));
    }
    let extra = Message::default().text(1, "extra_data").text(2, EXTRA_DATA);
    Message::default()
        .number(1, IR_VERSION)
        .text(2, "ax-tinyc")
        .message(7, graph)
        .message(8, Message::default().text(1, "").number(2, OPSET))
        .message(14, extra)
        .0
}
