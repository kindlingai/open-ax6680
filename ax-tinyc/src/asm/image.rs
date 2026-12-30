//! The parts of a kernel that the runtime uses to start it.

use super::read::{fb_bytes, fb_number, fb_string};
use super::FixedData;
use crate::axmodel::{fb_field, fb_follow, fb_tables, fb_u32, LINK_FIELD};
use crate::isa::Inst;

/// Name and size of a tensor in DRAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    pub name: String,
    pub bytes: u64,
}

/// Microcode of one core.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreImage {
    /// Names of the DRAM pointers that the runtime writes at OCM address 0, in order.
    pub pointers: Vec<String>,
    /// Compressed stream code, then the dispatcher programs.
    pub code: Vec<u8>,
    pub programs: Vec<Vec<Inst>>,
}

/// The contents of the `neu` FlatBuffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub name: String,
    /// The tensors and their byte offsets, in the order in which the runtime expects them.
    pub inputs: Vec<Region>,
    pub outputs: Vec<Region>,
    pub shared: Vec<Region>,
    pub constants: Vec<FixedData>,
    pub cores: Vec<CoreImage>,
}

/// The tables in an optional vector field.
fn tables(fb: &[u8], table: usize, field: usize) -> Result<Vec<usize>, String> {
    match fb_field(fb, table, field)? {
        Some(_) => fb_tables(fb, fb_follow(fb, table, field)?),
        None => Ok(Vec::new()),
    }
}

fn regions(fb: &[u8], memory: usize, field: usize) -> Result<Vec<Region>, String> {
    let mut regions = Vec::new();
    for table in tables(fb, memory, field)? {
        regions.push(Region {
            name: fb_string(fb, table, 0)?,
            bytes: fb_number(fb, table, 2, 8)?,
        });
    }
    Ok(regions)
}

fn core(fb: &[u8], table: usize) -> Result<CoreImage, String> {
    let mut pointers = Vec::new();
    for pointer in tables(fb, table, 2)? {
        pointers.push((fb_number(fb, pointer, 1, 4)?, fb_string(fb, pointer, 0)?));
    }
    pointers.sort();
    if (0u64..).zip(&pointers).any(|(at, (index, _))| at != *index) {
        return Err("the DRAM pointers do not have consecutive positions".into());
    }
    let microcode = fb_follow(fb, table, 0)?;
    let words = fb_follow(fb, microcode, 1)?;
    let bytes = fb_u32(fb, words)? as usize * 8;
    let code = fb.get(words + 4..words + 4 + bytes);
    let code = code.ok_or("the microcode is out of bounds")?;
    let mut programs = Vec::new();
    for program in tables(fb, microcode, 0)? {
        let bytes = fb_number(fb, program, 1, 4)? as usize;
        let start = fb_number(fb, program, 2, 4)? as usize;
        let words = code.get(start..start + bytes);
        let mut insts = Vec::new();
        for word in words.ok_or("a program is out of bounds")?.chunks_exact(8) {
            insts.push(Inst(u64::from_le_bytes(word.try_into().expect("8 bytes"))));
        }
        programs.push(insts);
    }
    Ok(CoreImage {
        pointers: pointers.into_iter().map(|(_, name)| name).collect(),
        code: code.to_vec(),
        programs,
    })
}

/// Read the `neu` FlatBuffer of a kernel. `axmodel::find_dot_neu_span` finds it in an `.axmodel`.
pub fn read_image(neu: &[u8]) -> Result<Image, String> {
    const NAME: usize = 4;
    const MEMORY: usize = 5;
    const CONSTANTS: usize = 6;
    const CORES: usize = 7;
    let root = fb_u32(neu, 0)? as usize;
    if fb_field(neu, root, LINK_FIELD)?.is_some() {
        return Err("a kernel with NeuLink programs has no image for one chip".into());
    }
    let memory = fb_follow(neu, root, MEMORY)?;
    let mut constants = Vec::new();
    for constant in tables(neu, root, CONSTANTS)? {
        constants.push(FixedData {
            name: fb_string(neu, constant, 1)?,
            bytes: fb_bytes(neu, constant, 0)?.to_vec(),
        });
    }
    let mut cores = Vec::new();
    for table in tables(neu, root, CORES)? {
        cores.push(core(neu, table)?);
    }
    Ok(Image {
        name: fb_string(neu, root, NAME)?,
        inputs: regions(neu, memory, 0)?,
        outputs: regions(neu, memory, 1)?,
        shared: regions(neu, memory, 4)?,
        constants,
        cores,
    })
}
