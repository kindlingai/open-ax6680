//! Resident blocks. The kernel stays on the device, and the host selects which commands of the
//! block run. Each command is a kernel of its own, with addresses from a table.

use super::parse::{Domain, Expr, ExprKind, Item, Stmt};
use super::run::{Header, Machine};
use super::value::{Dim, Place, Slice, Value};
use crate::asm::{Argument, ChipAddress};
use std::collections::HashMap;

type Result<T> = std::result::Result<T, String>;

/// Statements that the compiler adds to a resident block.
pub(super) const START: &str = "resident_start.axk";
pub(super) const COMMAND: &str = "resident_command.axk";
pub(super) const END: &str = "resident_end.axk";
pub(super) const FILES: [(&str, &str); 3] = [
    (START, include_str!("resident_start.axk")),
    (COMMAND, include_str!("resident_command.axk")),
    (END, include_str!("resident_end.axk")),
];

/// Elements for the start, the flag to continue, and the number from the host.
const FIRST_WORDS: u32 = 3;
/// Elements in one beat, and table rows in one beat.
const WORD_BEAT: u32 = 8;
const ROW_BEAT: u32 = 4;

/// Elements of a command that the host sets to a value that is not 0, to turn on a part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flag {
    pub name: String,
    /// The first element, and the number of elements.
    pub word: u32,
    pub count: u32,
}

/// One kernel that the host can select.
#[derive(Clone, Debug)]
pub struct Command {
    pub name: String,
    /// The host sets all these elements to 1 to run the command.
    pub select: Vec<u32>,
    /// The first of two elements with the address of the table, low half first. An address is the
    /// physical address divided by 32. A row of the table is the address of one tensor, in the
    /// same form. The rows are the inputs, the outputs, and then the data of other chips. The
    /// addresses of other chips are those that NeuLink uses.
    pub table: u32,
    /// Rows of the table. Rows after the last tensor can have any value.
    pub rows: u32,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    /// Inputs and outputs of other chips.
    pub remote: Vec<ChipAddress>,
    pub flags: Vec<Flag>,
}

/// The commands of a kernel, in the order in which they run. The host writes the tensor `command`:
/// element 0 is the start and is the last one to write, element 1 is 0 to stop the kernel after
/// this command, and element 2 is a number for the host. Each core writes all elements to its row
/// of `done` when the command is complete.
#[derive(Clone, Debug)]
pub struct Commands {
    /// Elements in a command.
    pub words: u32,
    pub commands: Vec<Command>,
    /// The number of this chip, if a command has it.
    pub chip: Option<u8>,
    /// NeuLink channels that the commands use, from channel 0.
    pub channels: u8,
}

/// A command before the compiler knows its kernel.
#[derive(Clone, Debug)]
pub(super) struct Selected {
    name: String,
    file: String,
    definitions: HashMap<String, Value>,
}

/// Where a kernel finds its tensors and flags, when a command runs it.
pub(super) struct Bound {
    pub table: Slice,
    flags: Slice,
    /// Inputs and outputs of the command. The rows for other chips are after them.
    arguments: usize,
    remote: Vec<ChipAddress>,
}

impl Bound {
    /// The place of a tensor. Its address is in this row of the table.
    pub fn pointer(&self, row: u64) -> Result<Place> {
        let mut address = self.table.clone();
        address.start_bits += row * u64::from(address.dims[0].stride_bits);
        address.dims.remove(0);
        address.pointer()
    }

    /// The row of a tensor of the command.
    pub fn row(&self, place: Place) -> Option<usize> {
        (0..self.arguments).find(|&row| self.pointer(row as u64) == Ok(place))
    }

    /// The row for data of another chip.
    pub fn remote_row(&self, of: &ChipAddress) -> Option<usize> {
        let index = self.remote.iter().position(|r| r == of)?;
        Some(self.arguments + index)
    }
}

impl Commands {
    /// Gives the elements to the commands. The kernel tests one element for each group, and the
    /// elements of the commands only in the groups that the host selects.
    fn new(headers: Vec<(String, Header)>, group: u32, chip: Option<u8>) -> Self {
        let count = headers.len() as u32;
        let groups = match count.div_ceil(group) {
            1 => 0,
            groups => groups,
        };
        let first = FIRST_WORDS + groups;
        // An address starts at an even element.
        let tables = (first + count).next_multiple_of(2);
        let mut words = tables + 2 * count;
        let mut commands = Vec::new();
        let mut channels = 0;
        for (at, (name, header)) in (0..).zip(headers) {
            let mut select = vec![first + at];
            if groups > 0 {
                select.insert(0, FIRST_WORDS + at / group);
            }
            let mut flags = Vec::new();
            for (name, count) in header.flags {
                flags.push(Flag {
                    name,
                    word: words,
                    count,
                });
                words += count;
            }
            let rows = header.inputs.len() + header.outputs.len() + header.remote.len();
            channels = channels.max(header.channels);
            commands.push(Command {
                name,
                select,
                table: tables + 2 * at,
                rows: (rows as u32).next_multiple_of(ROW_BEAT),
                inputs: header.inputs,
                outputs: header.outputs,
                remote: header.remote,
                flags,
            });
        }
        Self {
            words: words.next_multiple_of(WORD_BEAT),
            commands,
            chip,
            channels,
        }
    }
}

/// The smallest number with a square of `value` or more.
fn root_ceil(value: u32) -> u32 {
    let root = value.isqrt();
    root + u32::from(root * root < value)
}

impl Machine<'_> {
    pub fn select(&mut self, name: &str, file: &str, values: &[(String, Expr)]) -> Result<()> {
        let mut definitions = HashMap::new();
        for (parameter, value) in values {
            let value = self.eval(value)?;
            if !matches!(value, Value::Int(_) | Value::Float(_)) {
                return Err(format!("{parameter} must be a number"));
            }
            if definitions.insert(parameter.clone(), value).is_some() {
                return Err(format!("{parameter} is defined more than once"));
            }
        }
        let selected = self.selected.as_mut();
        let selected = selected.ok_or("run must be in a resident block")?;
        if selected.iter().any(|s| s.name == name) {
            return Err(format!("the name {name} is in use"));
        }
        selected.push(Selected {
            name: name.into(),
            file: file.into(),
            definitions,
        });
        Ok(())
    }

    /// Elements of the command that turn on parts of this kernel.
    pub fn flag(&mut self, name: &str, count: u32) -> Result<()> {
        let first: u32 = self.header.flags.iter().map(|(_, count)| count).sum();
        self.header.flags.push((name.into(), count));
        if count == 0 {
            return Err("a flag needs one element or more".into());
        }
        if self.module.is_none() {
            return Ok(());
        }
        let bound = self.bound.as_ref();
        let bound = bound.ok_or("only a kernel in a resident block can have flags")?;
        let mut flags = bound.flags.clone();
        flags.start_bits += u64::from(first * flags.dims[0].stride_bits);
        flags.dims[0].count = count;
        self.define(name, Value::Tensor(flags), 0)
    }

    /// Run the kernel of a command with its own names and parameters.
    fn run_selected(&mut self, selected: &Selected, bound: Option<Bound>) -> Result<Header> {
        let cores = self.cores();
        let constants = std::mem::take(&mut self.header.constants);
        let header = Header {
            constants,
            ..Header::default()
        };
        let outer_header = std::mem::replace(&mut self.header, header);
        let outer_definitions =
            std::mem::replace(&mut self.definitions, selected.definitions.clone());
        let outer_scopes = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        let outer_groups = std::mem::take(&mut self.groups);
        self.bound = bound;
        let outer_whens = std::mem::take(&mut self.whens);
        let outer_chip = self.channels.chip.take();

        let files = self.files;
        let result = self
            .block(&files[&selected.file])
            .and_then(|()| self.check_definitions())
            .and_then(|()| match self.cores() {
                own if own == cores => Ok(()),
                own => Err(format!("cores = {own}, but the other kernels have {cores}")),
            });

        self.bound = None;
        self.whens = outer_whens;
        let chip = std::mem::replace(&mut self.channels.chip, outer_chip);
        self.groups = outer_groups;
        self.scopes = outer_scopes;
        self.definitions = outer_definitions;
        let mut header = std::mem::replace(&mut self.header, outer_header);
        self.header.constants = std::mem::take(&mut header.constants);
        result
            .and_then(|()| self.channels.agree(chip))
            .map_err(|e| format!("command {}: {e}", selected.name))?;
        Ok(header)
    }

    fn fixed_block(&mut self, file: &str) -> Result<()> {
        let files = self.files;
        self.block(&files[file]).map_err(|e| format!("{file}: {e}"))
    }

    pub fn resident(&mut self, body: &[Stmt]) -> Result<()> {
        if self.selected.is_some() || self.bound.is_some() {
            return Err("a resident block cannot be in another one".into());
        }
        self.selected = Some(Vec::new());
        self.inner_block(body)?;
        let selected = self.selected.take().ok_or("no resident block is open")?;
        if selected.is_empty() {
            return Err("a resident block needs one kernel or more".into());
        }
        let own = &self.header;
        if !own.inputs.is_empty() || !own.outputs.is_empty() || !self.kernel.segments().is_empty() {
            return Err(
                "a kernel with a resident block has no tensors and segments of its own".into(),
            );
        }
        let count = selected.len() as u32;
        let group = self.commands_in_group(count)?;
        let commands = match self.commands {
            Some(commands) => commands.clone(),
            None => {
                let mut headers = Vec::new();
                for one in &selected {
                    headers.push((one.name.clone(), self.run_selected(one, None)?));
                }
                Commands::new(headers, group, self.channels.chip)
            }
        };
        self.define("command_words", Value::Int(commands.words.into()), 0)?;
        self.fixed_block(START)?;
        self.header.channels = commands.channels;
        if self.module.is_some() {
            self.start_loops(&commands)?;
            let all: Vec<_> = selected.iter().zip(&commands.commands).collect();
            for some in all.chunks(group as usize) {
                let (_, first) = some[0];
                let run = |machine: &mut Self| {
                    for (one, command) in some {
                        machine.run_command(one, command)?;
                    }
                    Ok(())
                };
                match first.select[..] {
                    [group, _] => self.when_word(group, run)?,
                    _ => run(self)?,
                }
            }
        }
        if self.module.is_some() {
            self.end_loops(&commands)?;
        }
        self.header.commands = Some(commands);
        self.fixed_block(END)
    }

    fn command_word(&mut self, word: u32) -> Result<Slice> {
        let words = self.find("words").cloned().ok_or("no command is loaded")?;
        let at = |value: u32| Expr {
            kind: ExprKind::Int(value.into()),
        };
        self.index(words, &[Item::At(at(word))])?.tensor()
    }

    fn when_word(&mut self, word: u32, run: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        self.when(|machine| machine.command_word(word), run)
    }

    fn run_command(&mut self, selected: &Selected, command: &Command) -> Result<()> {
        let word = command.select.last().ok_or("a command has no element")?;
        self.when_word(*word, |machine| {
            let scope = machine.innermost();
            for (name, value) in [
                ("command_rows", command.rows),
                ("command_address", command.table),
            ] {
                machine.define(name, Value::Int(value.into()), scope)?;
            }
            machine.fixed_block(COMMAND)?;
            let table = machine.find("command_table").cloned();
            let table = table.ok_or("the command has no table")?.tensor()?;
            let mut flags = machine.command_word(0)?;
            // The flags are next to each other from the first one.
            flags.dims = vec![Dim {
                count: 1,
                stride_bits: u32::BITS,
            }];
            if let Some(first) = command.flags.first() {
                flags.start_bits += u64::from(first.word * u32::BITS);
            }
            let positions = machine.channels.positions();
            let bound = Bound {
                table,
                flags,
                arguments: command.inputs.len() + command.outputs.len(),
                remote: command.remote.clone(),
            };
            machine.run_selected(selected, Some(bound))?;
            machine.channels.end_command(&positions, command.table)
        })
    }

    /// Commands in a group. The default gives the smallest number of tests for one command.
    fn commands_in_group(&mut self, count: u32) -> Result<u32> {
        let int = |value: u32| {
            Box::new(Expr {
                kind: ExprKind::Int(value.into()),
            })
        };
        let domain = Domain::Range {
            least: int(1),
            most: int(count),
            step: None,
        };
        self.param("command_group", &int(root_ceil(count)), &domain)?;
        let group = self.find("command_group").cloned();
        group.ok_or("no value has the name command_group")?.size()
    }
}
