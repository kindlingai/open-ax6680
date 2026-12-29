//! Time constants of the timing model. One cycle is one nanosecond at the 1 GHz core clock.

/// Bytes that one DMA port moves in a cycle.
pub const BEAT_BYTES: u64 = 32;

/// Constants of the timing model, in cycles.
///
/// All values except `inst` are a least-squares fit to kernel times measured on an AX8860P.
#[derive(Clone, Debug, PartialEq)]
pub struct Costs {
    /// One dispatcher or stream instruction.
    pub inst: f64,
    /// Time from the start of a unit job, or of a register load from OCM, to its first result.
    pub unit: f64,
    /// Time to load the weights of one pair of input and output channel blocks into CONV.
    pub conv_block_pair: f64,
    /// Output rate of the microcode decompressor, in bytes for each cycle.
    pub idma_bytes: f64,
    /// Time from the start of an SDMA transfer to its first DRAM data.
    pub dram_latency: f64,
    /// DRAM rate that all cores share, in bytes for each cycle.
    pub dram_bytes: f64,
    /// Time to launch a kernel on one core and see its completion.
    pub launch_first_core: f64,
    /// More launch time for each other core.
    pub launch_next_core: f64,
}

impl Costs {
    pub const AX8860P: Costs = Costs {
        inst: 1.0,
        unit: 96.0,
        conv_block_pair: 8.4,
        idma_bytes: 4.4,
        dram_latency: 84.0,
        dram_bytes: 216.0,
        launch_first_core: 107_000.0,
        launch_next_core: 2_100.0,
    };

    pub fn launch(&self, cores: usize) -> f64 {
        self.launch_first_core + self.launch_next_core * (cores as f64 - 1.0)
    }

    /// Names and values that `set` accepts.
    fn fields(&mut self) -> [(&'static str, &mut f64); 8] {
        [
            ("inst", &mut self.inst),
            ("unit", &mut self.unit),
            ("conv_block_pair", &mut self.conv_block_pair),
            ("idma_bytes", &mut self.idma_bytes),
            ("dram_latency", &mut self.dram_latency),
            ("dram_bytes", &mut self.dram_bytes),
            ("launch_first_core", &mut self.launch_first_core),
            ("launch_next_core", &mut self.launch_next_core),
        ]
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
