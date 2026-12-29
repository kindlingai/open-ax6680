use ax_sim::link::Fabric;
use ax_tinyc::asm::{self, LinkStatement, Module};
use ax_tinyc::compile::{Collective, Ring, BUFFER};
use ax_tinyc::link::LinkInst;

/// A xorshift generator, so that a failure occurs again with the same seed.
fn random(seed: u64) -> impl FnMut(usize) -> usize {
    let mut state = seed + 1;
    move |choices| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % choices as u64) as usize
    }
}

fn ring(collective: Collective, chips: u8, channels: u8) -> Ring {
    Ring {
        collective,
        chips,
        bytes: u32::from(chips) * 2 * 26,
        line_bytes: 4,
        lines: 2,
        channels,
    }
}

fn bf16(value: f32) -> [u8; 2] {
    ((value.to_bits() >> 16) as u16).to_le_bytes()
}

/// Run a ring two times and compare the memory of all chips with the correct result.
fn check(ring: &Ring, modules: &[Module], seed: u64) -> Result<(), String> {
    let mut fabric = Fabric::new(modules)?;
    let elements = ring.bytes as usize / 2;
    let part = elements / usize::from(ring.chips);
    let mut expected = Vec::new();
    for chip in 0..usize::from(ring.chips) {
        let buffer = fabric.buffer(chip, BUFFER).ok_or("no buffer")?;
        for element in 0..elements {
            let value = (element % 5 + chip) as f32;
            let owner = element / part == chip;
            if ring.collective == Collective::AllReduce || owner {
                buffer[2 * element..][..2].copy_from_slice(&bf16(value));
            }
        }
    }
    let chips = usize::from(ring.chips);
    for element in 0..elements {
        let value = match ring.collective {
            Collective::AllGather => element % 5 + element / part,
            // The second run adds the results of the first run.
            Collective::AllReduce => chips * (0..chips).map(|c| element % 5 + c).sum::<usize>(),
        };
        expected.extend(bf16(value as f32));
    }
    fabric.run(modules, 2, &mut random(seed))?;
    for chip in 0..chips {
        if *fabric.buffer(chip, BUFFER).ok_or("no buffer")? != expected {
            return Err(format!("chip {chip} has incorrect data"));
        }
    }
    Ok(())
}

fn modules(ring: &Ring) -> Vec<Module> {
    let all = (0..ring.chips).map(|chip| ring.module(chip));
    all.collect::<Result<_, _>>().expect("compile")
}

#[test]
fn rings_give_correct_data_in_all_orders() {
    for collective in [Collective::AllGather, Collective::AllReduce] {
        for (chips, channels) in [(2, 1), (2, 2), (3, 2), (4, 2), (5, 1)] {
            let ring = ring(collective, chips, channels);
            let modules = modules(&ring);
            for seed in 0..200 {
                let result = check(&ring, &modules, seed);
                result.unwrap_or_else(|e| panic!("{ring:?}, seed {seed}: {e}"));
            }
        }
    }
}

/// Each instruction that puts events in order is necessary. The model must find the error when
/// one type of them is not there.
#[test]
fn the_model_finds_missing_synchronization() {
    let is_fence = |s: &LinkStatement| matches!(s.inst, LinkInst::Load { .. });
    let is_wait = |s: &LinkStatement| matches!(s.inst, LinkInst::Sync(sync) if sync.wait);
    let removed: [&dyn Fn(&LinkStatement) -> bool; 2] = [&is_fence, &is_wait];
    for remove in removed {
        let ring = ring(Collective::AllReduce, 4, 2);
        let mut modules = modules(&ring);
        for link in modules.iter_mut().filter_map(|m| m.link.as_mut()) {
            for channel in &mut link.channels {
                channel.insts.retain(|s| !remove(s));
            }
        }
        assert!((0..200).any(|seed| check(&ring, &modules, seed).is_err()));
    }
}

/// The assembler keeps the names of the addresses in the text, and needs values for the kernel.
#[test]
fn ring_kernels_convert_both_ways() {
    let mut module = ring(Collective::AllReduce, 4, 2)
        .module(1)
        .expect("compile");
    let text = asm::print(&module).expect("print");
    assert_eq!(asm::parse(&text).expect("parse"), module);
    assert!(asm::write_axmodel(&module).is_err());
    let link = module.link.as_mut().expect("link");
    link.bind(|of| Some(u64::from(of.chip) << 40 | of.name.len() as u64));
    let axmodel = asm::write_axmodel(&module).expect("assemble");
    let again = asm::read_axmodel(&axmodel).expect("disassemble");
    assert_eq!(again.link, module.link);
}
