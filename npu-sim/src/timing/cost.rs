//! Time constants of the timing model. One cycle is one nanosecond at the 1 GHz core clock.

/// Bytes that one DMA port moves in a cycle.
pub const BEAT_BYTES: u64 = 32;

/// How a program starts a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    /// A synchronous run through `libax_engine.so`.
    Engine,
    /// A synchronous run through `libax_interpreter.so`.
    Interpreter,
    /// One of many tasks that wait in the queue of `libax_interpreter.so`.
    Queue,
}

/// Constants of the timing model, in cycles.
///
/// The values are a fit to the median times of 756 kernels on a maix2027, with their buffers in the
/// caches of the CPU, and to those of a resident kernel that needs no launch. These are not from
/// the fit:
///
/// - `until_passes`: the data of the kernel gives it, so the user must set it.
/// - `dram_line_gap` and `dram_line_least`: from loads with lines of 64 bytes to 640 KiB.
/// - `dram_row_change`: from loads with lines of 256 bytes, 128 KiB to 4 MiB apart.
/// - `store_buffer`: from 60 kernels of the vendor compiler.
/// - The launch through `Engine` and `Queue`: from 205 matmul and expert kernels.
#[derive(Clone, Debug, PartialEq)]
pub struct Costs {
    /// One dispatcher or stream instruction.
    pub inst: f64,
    /// One jump or branch of a dispatcher program to an instruction that is not the next one.
    pub jump: f64,
    /// One jump of a dispatcher program to an instruction before it.
    pub jump_back: f64,
    /// Time from the start of a unit job, or of a register load from OCM, to its first result.
    pub unit: f64,
    /// Time of TENG for each beat that it adds or compares along a row.
    pub teng_reduce: f64,
    /// Time of TENG for each beat of `exp2`.
    pub teng_exp2: f64,
    /// Time to load the weights of one pair of input and output channel blocks into CONV.
    pub conv_block_pair: f64,
    /// Time from the start of a CONV product to its first result.
    pub conv_latency: f64,
    /// Time from the start of a microcode copy to its first output.
    pub idma_latency: f64,
    /// Output rate of the microcode decompressor, in bytes for each cycle.
    pub idma_bytes: f64,
    /// Time from the start of an SDMA transfer to its first DRAM data.
    pub dram_latency: f64,
    /// DRAM rate that all cores share, in bytes for each cycle. Each channel has an equal part.
    pub dram_bytes: f64,
    /// Bytes that each SDMA unit can have on the way to DRAM when it completes a store.
    pub store_buffer: f64,
    /// Bytes of DRAM time that each line of a transfer uses in addition to its data.
    pub dram_line_gap: f64,
    /// Least DRAM time of one line of a transfer, in bytes.
    pub dram_line_least: f64,
    /// Least time between two rows of one DRAM bank.
    pub dram_row_change: f64,
    /// Time to load or store one row that a list selects, if this is longer than its data needs.
    pub selected_row: f64,
    /// Time to launch a kernel on one core and see its completion.
    pub launch_first_core: f64,
    /// Time between the starts of two cores.
    pub launch_next_core: f64,
    /// More launch time for each buffer that the runtime gives to the kernel.
    pub launch_buffer: f64,
    /// The number of times that a segment with `until` runs.
    pub until_passes: f64,
}

impl Costs {
    pub const MAIX2027: Costs = Costs {
        inst: 1.0,
        jump: 210.0,
        jump_back: 700.0,
        unit: 96.0,
        teng_reduce: 4.0,
        teng_exp2: 2.0,
        conv_block_pair: 6.2,
        conv_latency: 750.0,
        idma_latency: 630.0,
        idma_bytes: 4.7,
        dram_latency: 74.0,
        dram_bytes: 216.0,
        store_buffer: 65_536.0,
        dram_line_gap: 28.0,
        dram_line_least: 126.0,
        dram_row_change: 64.0,
        selected_row: 2.0,
        launch_first_core: 0.0,
        launch_next_core: 0.0,
        launch_buffer: 0.0,
        until_passes: 1.0,
    }
    .with_launch(Launch::Interpreter);

    /// The same costs with a different launch.
    pub const fn with_launch(mut self, launch: Launch) -> Self {
        (
            self.launch_first_core,
            self.launch_next_core,
            self.launch_buffer,
        ) = match launch {
            Launch::Engine => (103_300.0, 4_400.0, 1_150.0),
            Launch::Interpreter => (79_500.0, 5_100.0, 320.0),
            Launch::Queue => (27_700.0, 3_800.0, 110.0),
        };
        self
    }

    /// Time of a launch without the kernel. The first core starts at its end.
    pub fn launch(&self, buffers: usize) -> f64 {
        self.launch_first_core + self.launch_buffer * buffers as f64
    }

    /// Time from the start of the first core to the start of this core. The runtime starts one
    /// core after the other.
    pub fn core_start(&self, core: usize) -> f64 {
        self.launch_next_core * core as f64
    }

    /// Names and values that `set` accepts.
    fn fields(&mut self) -> [(&'static str, &mut f64); 21] {
        [
            ("inst", &mut self.inst),
            ("jump", &mut self.jump),
            ("jump_back", &mut self.jump_back),
            ("unit", &mut self.unit),
            ("teng_reduce", &mut self.teng_reduce),
            ("teng_exp2", &mut self.teng_exp2),
            ("conv_block_pair", &mut self.conv_block_pair),
            ("conv_latency", &mut self.conv_latency),
            ("idma_latency", &mut self.idma_latency),
            ("idma_bytes", &mut self.idma_bytes),
            ("dram_latency", &mut self.dram_latency),
            ("dram_bytes", &mut self.dram_bytes),
            ("store_buffer", &mut self.store_buffer),
            ("dram_line_gap", &mut self.dram_line_gap),
            ("dram_line_least", &mut self.dram_line_least),
            ("dram_row_change", &mut self.dram_row_change),
            ("selected_row", &mut self.selected_row),
            ("launch_first_core", &mut self.launch_first_core),
            ("launch_next_core", &mut self.launch_next_core),
            ("launch_buffer", &mut self.launch_buffer),
            ("until_passes", &mut self.until_passes),
        ]
    }

    /// DRAM time of a transfer, in bytes at the DRAM rate.
    pub fn dram_time(&self, lines: u64, line_bytes: u64) -> f64 {
        let line = line_bytes as f64 + self.dram_line_gap;
        lines as f64 * line.max(self.dram_line_least)
    }

    pub fn set(&mut self, name: &str, value: f64) -> Result<(), String> {
        for (field, slot) in self.fields() {
            if field == name {
                *slot = value;
                return Ok(());
            }
        }
        Err(format!("unknown cost: {name}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_lines_use_more_dram_time() {
        // Measured times of the same data in lines of 64, 128, 256 and 655,360 bytes.
        let block = 104.0;
        for (line, time) in [(64, 204.0), (128, 130.0), (256, 114.0), (655_360, block)] {
            let cost = Costs::MAIX2027.dram_time(1, line) / line as f64;
            assert!((cost * block / time - 1.0).abs() < 0.03, "{line}: {cost}");
        }
    }
}
