//! AX6680/AX8860P hardware NPU profiler (`/proc/ax_proc/npu/top_detail`) and
//! Neutron v7 `.axmodel` ISA histogram/correlation library.

pub mod svg;

use ax_tinyc::{
    axmodel::{extract_weight_lut_writes, find_core_streams},
    isa::Opcode,
    lz,
};
use std::collections::BTreeMap;
use std::fmt::Write;

/// One parsed row from `/proc/ax_proc/npu/top_detail`.
#[derive(Clone, Debug, PartialEq)]
pub struct TaskSample {
    pub task_id: u64,
    pub start_us: u64,
    pub waiting_us: u64,
    pub prepare_ns: u64,
    pub running_ns: u64,
    pub queue: u32,
    pub model_name: String,
    pub status: String,
    pub finish_ns: u64,
    pub task_gap_us: f64,
}

/// Summary statistics over a slice of f64 values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub count: usize,
    pub min: f64,
    pub median: f64,
    pub p95: f64,
    pub max: f64,
    pub sum: f64,
}

impl Stats {
    pub fn from_values(mut values: Vec<f64>) -> Self {
        if values.is_empty() {
            return Self {
                count: 0,
                min: 0.0,
                median: 0.0,
                p95: 0.0,
                max: 0.0,
                sum: 0.0,
            };
        }
        values.sort_by(|a, b| a.total_cmp(b));
        let sum = values.iter().sum();
        let count = values.len();
        let min = values[0];
        let max = values[count - 1];
        let median = if count % 2 == 1 {
            values[count / 2]
        } else {
            0.5 * (values[count / 2 - 1] + values[count / 2])
        };
        let p95_idx = ((count - 1) as f64 * 0.95).round() as usize;
        let p95 = values[p95_idx.min(count - 1)];
        Self {
            count,
            min,
            median,
            p95,
            max,
            sum,
        }
    }
}

/// Aggregated timing metrics for one `model-name/handle`.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSummary {
    pub model_name: String,
    pub running_ms: Stats,
    pub waiting_us: Stats,
    pub prepare_us: Stats,
    pub finish_us: Stats,
    pub task_gap_us: Stats,
}

/// Aggregated summary of an entire `top_detail` capture.
#[derive(Clone, Debug, PartialEq)]
pub struct ProfileSummary {
    pub total_tasks: usize,
    pub span_us: f64,
    pub busy_us: f64,
    pub utilization_pct: f64,
    pub kernels: Vec<KernelSummary>,
}

/// Parse `/proc/ax_proc/npu/top_detail` text into task samples.
///
/// Expected columns:
/// `task_id start-time(us) waiting-time(us) prepare-time(ns) running-time(ns) queue model-name/handle status finish-time(ns) task-gap(us)`
pub fn parse_top_detail(input: &str) -> Vec<TaskSample> {
    let mut out = Vec::new();
    for line in input.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 9 {
            continue;
        }
        let Ok(task_id) = cols[0].parse::<u64>() else {
            continue;
        };
        let Ok(start_us) = cols[1].parse::<u64>() else {
            continue;
        };
        let Ok(waiting_us) = cols[2].parse::<u64>() else {
            continue;
        };
        let Ok(prepare_ns) = cols[3].parse::<u64>() else {
            continue;
        };
        let Ok(running_ns) = cols[4].parse::<u64>() else {
            continue;
        };
        let Ok(queue) = cols[5].parse::<u32>() else {
            continue;
        };
        // MaixStation truncates the 21-char model-name column flush against status
        // (e.g. "dec_loop40_longctx_vaCOMPLETED") with no whitespace separator.
        let (model_name, status, fin_idx) = if cols.len() >= 10 {
            (cols[6].to_string(), cols[7].to_string(), 8)
        } else {
            let mut split = None;
            for st in ["COMPLETED", "FAILED", "TIMEOUT", "ABORTED", "RUNNING"] {
                if let Some(name) = cols[6].strip_suffix(st) {
                    if !name.is_empty() {
                        split = Some((name.to_string(), st.to_string()));
                        break;
                    }
                }
            }
            let Some((name, st)) = split else {
                continue;
            };
            (name, st, 7)
        };
        if cols.len() < fin_idx + 2 {
            continue;
        }
        let Ok(finish_ns) = cols[fin_idx].parse::<u64>() else {
            continue;
        };
        let Ok(task_gap_us) = cols[fin_idx + 1].parse::<f64>() else {
            continue;
        };
        out.push(TaskSample {
            task_id,
            start_us,
            waiting_us,
            prepare_ns,
            running_ns,
            queue,
            model_name,
            status,
            finish_ns,
            task_gap_us,
        });
    }
    out
}

/// Aggregate per-kernel statistics and overall NPU utilization.
pub fn summarize_profile(samples: &[TaskSample]) -> ProfileSummary {
    if samples.is_empty() {
        return ProfileSummary {
            total_tasks: 0,
            span_us: 0.0,
            busy_us: 0.0,
            utilization_pct: 0.0,
            kernels: Vec::new(),
        };
    }

    let mut groups: BTreeMap<&str, Vec<&TaskSample>> = BTreeMap::new();
    let mut min_start = f64::INFINITY;
    let mut max_end = f64::NEG_INFINITY;
    let mut busy_us = 0.0f64;

    for s in samples {
        groups.entry(s.model_name.as_str()).or_default().push(s);
        let start = s.start_us as f64;
        let dur_us = s.running_ns as f64 / 1000.0;
        if start < min_start {
            min_start = start;
        }
        if start + dur_us > max_end {
            max_end = start + dur_us;
        }
        busy_us += dur_us;
    }

    let span_us = (max_end - min_start).max(0.0);
    let utilization_pct = if span_us > 0.0 {
        (busy_us / span_us) * 100.0
    } else {
        0.0
    };

    let mut kernels = Vec::with_capacity(groups.len());
    for (name, items) in groups {
        let running_ms = Stats::from_values(items.iter().map(|s| s.running_ns as f64 / 1e6).collect());
        let waiting_us = Stats::from_values(items.iter().map(|s| s.waiting_us as f64).collect());
        let prepare_us = Stats::from_values(items.iter().map(|s| s.prepare_ns as f64 / 1e3).collect());
        let finish_us = Stats::from_values(items.iter().map(|s| s.finish_ns as f64 / 1e3).collect());
        let task_gap_us = Stats::from_values(items.iter().map(|s| s.task_gap_us).collect());
        kernels.push(KernelSummary {
            model_name: name.to_string(),
            running_ms,
            waiting_us,
            prepare_us,
            finish_us,
            task_gap_us,
        });
    }
    kernels.sort_by(|a, b| b.running_ms.sum.total_cmp(&a.running_ms.sum));

    ProfileSummary {
        total_tasks: samples.len(),
        span_us,
        busy_us,
        utilization_pct,
        kernels,
    }
}

/// Neutron v7 instruction histogram over a decompressed microcode stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IsaHistogram {
    pub total_insts: usize,
    pub conv: usize,
    pub teng: usize,
    pub sdma: usize,
    pub dau: usize,
    pub other_eu: usize,
    pub wait: usize,
    pub barrier: usize,
    pub sync: usize,
    pub semaphore: usize,
    pub ldm: usize,
    pub stm: usize,
    pub mv: usize,
    pub add: usize,
    pub jump: usize,
    pub branchz: usize,
    pub sleep: usize,
    pub interrupt: usize,
    pub exit: usize,
    pub nop: usize,
    pub unknown: usize,
}

impl IsaHistogram {
    fn record_eu(&mut self, eu: u8) {
        match eu {
            1..=4 => self.conv += 1,
            5..=8 => self.teng += 1,
            9..=10 => self.sdma += 1,
            11..=14 => self.dau += 1,
            _ => self.other_eu += 1,
        }
    }

    pub fn record_word(&mut self, word: u64) {
        self.total_insts += 1;
        let op = (word & 0xff) as u8;
        let eu = ((word >> 8) & 0x1f) as u8;
        if op == Opcode::Nop as u8 {
            self.nop += 1;
        } else if op == Opcode::Ldi as u8 {
            self.record_eu(eu);
        } else if op == Opcode::Sync as u8 {
            self.sync += 1;
        } else if op == Opcode::Wait as u8 || op == Opcode::WaitAuth as u8 {
            self.wait += 1;
        } else if op == Opcode::Sleep as u8 {
            self.sleep += 1;
        } else if op == Opcode::Jump as u8 {
            self.jump += 1;
        } else if op == Opcode::BranchZ as u8 {
            self.branchz += 1;
        } else if op == Opcode::Ldm as u8 {
            self.ldm += 1;
        } else if op == Opcode::Mv as u8 {
            self.mv += 1;
            self.record_eu(eu);
        } else if op == Opcode::Interrupt as u8 {
            self.interrupt += 1;
        } else if op == Opcode::Add as u8 {
            self.add += 1;
        } else if op == Opcode::Stm as u8 {
            self.stm += 1;
        } else if op == Opcode::Exit as u8 {
            self.exit += 1;
        } else if op == Opcode::Barrier as u8 {
            self.barrier += 1;
        } else if op == Opcode::Semaphore as u8 {
            self.semaphore += 1;
        } else {
            self.unknown += 1;
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.total_insts += other.total_insts;
        self.conv += other.conv;
        self.teng += other.teng;
        self.sdma += other.sdma;
        self.dau += other.dau;
        self.other_eu += other.other_eu;
        self.wait += other.wait;
        self.barrier += other.barrier;
        self.sync += other.sync;
        self.semaphore += other.semaphore;
        self.ldm += other.ldm;
        self.stm += other.stm;
        self.mv += other.mv;
        self.add += other.add;
        self.jump += other.jump;
        self.branchz += other.branchz;
        self.sleep += other.sleep;
        self.interrupt += other.interrupt;
        self.exit += other.exit;
        self.nop += other.nop;
        self.unknown += other.unknown;
    }
}

/// Per-core microcode summary for an `.axmodel`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreIsaSummary {
    pub core_index: usize,
    pub compressed_bytes: usize,
    pub decompressed_bytes: usize,
    pub lut_sites: usize,
    pub hist: IsaHistogram,
}

/// Whole-model microcode summary for an `.axmodel`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelIsaSummary {
    pub cores: Vec<CoreIsaSummary>,
    pub totals: IsaHistogram,
    pub total_compressed_bytes: usize,
    pub total_decompressed_bytes: usize,
    pub total_lut_sites: usize,
}

/// Disassemble and summarize all `NPUCoreInfo` microcode streams inside an `.axmodel`.
pub fn summarize_axmodel(axmodel: &[u8]) -> Result<ModelIsaSummary, String> {
    let cores = find_core_streams(axmodel)?;
    let lut_writes = extract_weight_lut_writes(axmodel)?;
    let mut lut_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for (ci, sites) in lut_writes {
        lut_counts.insert(ci, sites.len());
    }

    let mut core_summaries = Vec::with_capacity(cores.len());
    let mut totals = IsaHistogram::default();
    let mut total_compressed_bytes = 0usize;
    let mut total_decompressed_bytes = 0usize;
    let mut total_lut_sites = 0usize;

    for core in cores {
        let start = core.file_offset;
        let comp = &axmodel[start..start + core.tail_wait];
        let mut comp_len = comp.len();
        while comp_len > 0 && comp[comp_len - 1] == 0 {
            comp_len -= 1;
        }
        let decomp = lz::decompress_padded(comp)?;
        let mut hist = IsaHistogram::default();
        let mut off = 0usize;
        while off + 8 <= decomp.len() {
            let word = u64::from_le_bytes([
                decomp[off],
                decomp[off + 1],
                decomp[off + 2],
                decomp[off + 3],
                decomp[off + 4],
                decomp[off + 5],
                decomp[off + 6],
                decomp[off + 7],
            ]);
            hist.record_word(word);
            off += 8;
        }
        let lut_sites = lut_counts.get(&core.core_index).copied().unwrap_or(0);
        totals.add_assign(&hist);
        total_compressed_bytes += comp_len;
        total_decompressed_bytes += decomp.len();
        total_lut_sites += lut_sites;
        core_summaries.push(CoreIsaSummary {
            core_index: core.core_index,
            compressed_bytes: comp_len,
            decompressed_bytes: decomp.len(),
            lut_sites,
            hist,
        });
    }

    Ok(ModelIsaSummary {
        cores: core_summaries,
        totals,
        total_compressed_bytes,
        total_decompressed_bytes,
        total_lut_sites,
    })
}

/// Format a human-readable `/proc/ax_proc/npu/top_detail` summary report.
pub fn format_profile_report(prof: &ProfileSummary) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "NPU profile: {} task(s), span={:.3} ms, busy={:.3} ms, util={:.2}%",
        prof.total_tasks,
        prof.span_us / 1000.0,
        prof.busy_us / 1000.0,
        prof.utilization_pct
    );
    let _ = writeln!(
        out,
        "{:<24} {:>5} {:>29} {:>10} {:>10} {:>10} {:>10}",
        "kernel", "cnt", "run_ms(min/med/p95/max)", "wait(us)", "prep(us)", "fin(us)", "gap(us)"
    );
    for k in &prof.kernels {
        let run = format!(
            "{:.3}/{:.3}/{:.3}/{:.3}",
            k.running_ms.min, k.running_ms.median, k.running_ms.p95, k.running_ms.max
        );
        let _ = writeln!(
            out,
            "{:<24} {:>5} {:>29} {:>10.2} {:>10.2} {:>10.2} {:>10.2}",
            k.model_name,
            k.running_ms.count,
            run,
            k.waiting_us.median,
            k.prepare_us.median,
            k.finish_us.median,
            k.task_gap_us.median
        );
    }
    out
}

/// Format a human-readable per-core Neutron v7 ISA summary report.
pub fn format_isa_report(isa: &ModelIsaSummary) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "axmodel ISA: {} core(s), comp={} B, decomp={} B, weight_lut sites={}",
        isa.cores.len(),
        isa.total_compressed_bytes,
        isa.total_decompressed_bytes,
        isa.total_lut_sites
    );
    let _ = writeln!(
        out,
        "{:<6} {:>7} {:>7} {:>4} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5} {:>5} {:>7}",
        "core", "comp_B", "dec_B", "lut", "CONV", "TENG", "SDMA", "WAIT", "BARR", "NOP", "UNK", "TOTAL"
    );
    for c in &isa.cores {
        let h = &c.hist;
        let _ = writeln!(
            out,
            "{:<6} {:>7} {:>7} {:>4} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5} {:>5} {:>7}",
            format!("c{}", c.core_index),
            c.compressed_bytes,
            c.decompressed_bytes,
            c.lut_sites,
            h.conv,
            h.teng,
            h.sdma,
            h.wait,
            h.barrier,
            h.nop,
            h.unknown,
            h.total_insts
        );
    }
    let t = &isa.totals;
    let _ = writeln!(
        out,
        "{:<6} {:>7} {:>7} {:>4} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5} {:>5} {:>7}",
        "total",
        isa.total_compressed_bytes,
        isa.total_decompressed_bytes,
        isa.total_lut_sites,
        t.conv,
        t.teng,
        t.sdma,
        t.wait,
        t.barrier,
        t.nop,
        t.unknown,
        t.total_insts
    );
    out
}

/// Format a side-by-side correlation between measured `top_detail` timings and `.axmodel` ISA counts.
pub fn format_correlation_report(
    prof: &ProfileSummary,
    isa: &ModelIsaSummary,
    bytes: Option<u64>,
) -> String {
    let mut out = format_profile_report(prof);
    out.push('\n');
    out.push_str(&format_isa_report(isa));
    out.push('\n');
    if let Some(primary) = prof.kernels.first() {
        let med_us = primary.running_ms.median * 1000.0;
        let op_per_us = if med_us > 0.0 {
            isa.totals.total_insts as f64 / med_us
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "correlation (primary={}): med={:.3} ms, insts={}, op/us={:.3}",
            primary.model_name, primary.running_ms.median, isa.totals.total_insts, op_per_us
        );
        if let Some(b) = bytes {
            let bytes_per_ms = if primary.running_ms.median > 0.0 {
                b as f64 / primary.running_ms.median
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "throughput: {} B / {:.3} ms = {:.1} B/ms ({:.3} GB/s)",
                b,
                primary.running_ms.median,
                bytes_per_ms,
                bytes_per_ms / 1e6
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ax_tinyc::isa::{EuId, Inst};

    const SAMPLE_TOP_DETAIL: &str = "\
task_id start-time(us) waiting-time(us) prepare-time(ns) running-time(ns) queue model-name/handle status finish-time(ns) task-gap(us)
51576832  2173795499  47  42750  17644125  0  dec_loop40_longctx_va  COMPLETED  25791  2088.750
51577856  2173813381  25  29084   2442833  0  dec_head_value/7       COMPLETED  37708   181.209
51577857  2173816000  21  28000   2500000  0  dec_head_value/7       COMPLETED  35000   175.000
";

    #[test]
    fn parses_and_summarizes_top_detail() {
        let samples = parse_top_detail(SAMPLE_TOP_DETAIL);
        assert_eq!(samples.len(), 3);
        let prof = summarize_profile(&samples);
        assert_eq!(prof.total_tasks, 3);
        assert_eq!(prof.kernels.len(), 2);
        assert_eq!(prof.kernels[0].model_name, "dec_loop40_longctx_va");
        assert_eq!(prof.kernels[0].running_ms.count, 1);
        assert!((prof.kernels[0].running_ms.median - 17.644125).abs() < 1e-6);
        assert_eq!(prof.kernels[1].model_name, "dec_head_value/7");
        assert_eq!(prof.kernels[1].running_ms.count, 2);
        assert!((prof.utilization_pct - (22586.958 / 23001.0 * 100.0)).abs() < 0.05);
    }

    #[test]
    fn isa_histogram_classifies_neutron_opcodes() {
        let words = [
            Inst::ldi(EuId::Conv0, 7, 0x00ce_00d0),
            Inst::ldi(EuId::Teng0, 1, 0),
            Inst::ldi(EuId::Sdma0, 2, 0),
            Inst::wait_idle(1),
            Inst::barrier(),
            Inst::nop(),
            Inst(0x0000_0000_0000_00ff),
        ];
        let mut h = IsaHistogram::default();
        for w in words {
            h.record_word(w.0);
        }
        assert_eq!(h.total_insts, 7);
        assert_eq!(h.conv, 1);
        assert_eq!(h.teng, 1);
        assert_eq!(h.sdma, 1);
        assert_eq!(h.wait, 1);
        assert_eq!(h.barrier, 1);
        assert_eq!(h.nop, 1);
        assert_eq!(h.unknown, 1);
    }

    #[test]
    fn parses_glued_status_column() {
        let raw = "\
51576832  2173795499  47  42750  17644125  0  dec_loop40_longctx_vaCOMPLETED 25791  2088.750
51577856  2173813381  25  29084   2442833  0  dec_head_value/7     COMPLETED 37708   181.209
";
        let samples = parse_top_detail(raw);
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].model_name, "dec_loop40_longctx_va");
        assert_eq!(samples[0].status, "COMPLETED");
        assert_eq!(samples[0].running_ns, 17_644_125);
        assert_eq!(samples[1].model_name, "dec_head_value/7");
    }

    #[test]
    fn renders_timeline_svg_with_gaps_and_legend() {
        let raw = "\
51576832  2173795499  47  42750  17644125  0  dec_loop40_longctx_vaCOMPLETED 25791  2088.750
51577856  2173813381  25  29084   2442833  0  dec_head_value/7     COMPLETED 37708   181.209
51578880  2173817896  48  53875  17625666  0  dec_loop40_longctx_vaCOMPLETED 29834  2104.333
";
        let samples = parse_top_detail(raw);
        let out = svg::render_timeline_svg(&samples, "Test Timeline");
        assert!(out.starts_with("<svg"));
        assert!(out.contains("Test Timeline"));
        assert!(out.contains("dec_loop40_longctx_va"));
        assert!(out.contains("dec_head_value/7"));
        assert!(out.contains("2.1 ms"));
        assert!(out.contains("util="));
        assert!(out.trim_end().ends_with("</svg>"));
    }
}
