//! Zero-dependency SVG Gantt timeline renderer for `/proc/ax_proc/npu/top_detail` traces.

use crate::{summarize_profile, TaskSample};
use std::collections::BTreeMap;
use std::fmt::Write;

const PALETTE: &[&str] = &[
    "#38bdf8", "#34d399", "#f59e0b", "#a78bfa", "#fb7185", "#2dd4bf", "#f472b6", "#60a5fa",
    "#a3e635", "#fb923c",
];

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn nice_tick_step(span_ms: f64) -> f64 {
    let target = (span_ms / 10.0).max(0.5);
    let mag = 10f64.powf(target.log10().floor());
    let norm = target / mag;
    if norm <= 1.0 {
        mag
    } else if norm <= 2.0 {
        2.0 * mag
    } else if norm <= 5.0 {
        5.0 * mag
    } else {
        10.0 * mag
    }
}

/// Render a dark-theme Gantt/timeline SVG from parsed `top_detail` samples.
pub fn render_timeline_svg(samples: &[TaskSample], title: &str) -> String {
    let width = 1280.0f64;
    let pad_l = 48.0f64;
    let pad_r = 40.0f64;
    let plot_w = width - pad_l - pad_r;
    let header_h = 84.0f64;
    let track_y = header_h + 26.0;
    let track_h = 56.0f64;
    let axis_y = track_y + track_h + 22.0;

    let prof = summarize_profile(samples);
    let legend_rows = prof.kernels.len().max(1);
    let legend_y = axis_y + 44.0;
    let row_h = 26.0f64;
    let height = legend_y + 34.0 + (legend_rows as f64) * row_h + 24.0;

    let mut out = String::with_capacity(8192);
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width:.0}\" height=\"{height:.0}\" viewBox=\"0 0 {width:.0} {height:.0}\" font-family=\"ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace\">"
    );
    let _ = writeln!(
        out,
        "  <rect width=\"{width:.0}\" height=\"{height:.0}\" fill=\"#0f172a\"/>"
    );

    // Header
    let span_ms = prof.span_us / 1000.0;
    let busy_ms = prof.busy_us / 1000.0;
    let idle_ms = (span_ms - busy_ms).max(0.0);
    let _ = writeln!(
        out,
        "  <text x=\"{pad_l:.0}\" y=\"38\" fill=\"#f1f5f9\" font-size=\"20\" font-weight=\"700\">{}</text>",
        escape_xml(title)
    );
    let _ = writeln!(
        out,
        "  <text x=\"{pad_l:.0}\" y=\"62\" fill=\"#94a3b8\" font-size=\"13\">tasks={}  |  span={span_ms:.2} ms  |  busy={busy_ms:.2} ms  |  idle={idle_ms:.2} ms  |  util={:.2}%</text>",
        prof.total_tasks, prof.utilization_pct
    );

    // Timeline background panel
    let _ = writeln!(
        out,
        "  <rect x=\"{pad_l:.1}\" y=\"{track_y:.1}\" width=\"{plot_w:.1}\" height=\"{track_h:.1}\" rx=\"6\" fill=\"#1e293b\" stroke=\"#334155\" stroke-width=\"1\"/>"
    );

    if samples.is_empty() || span_ms <= 0.0 {
        let _ = writeln!(
            out,
            "  <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"14\" text-anchor=\"middle\">No NPU tasks found in trace</text>",
            pad_l + plot_w / 2.0,
            track_y + track_h / 2.0 + 5.0
        );
        let _ = writeln!(out, "</svg>");
        return out;
    }

    // Stable kernel -> color mapping (ordered by kernel summary, i.e., descending busy time).
    let mut color_map: BTreeMap<&str, &str> = BTreeMap::new();
    for (idx, k) in prof.kernels.iter().enumerate() {
        color_map.insert(k.model_name.as_str(), PALETTE[idx % PALETTE.len()]);
    }

    let mut sorted: Vec<&TaskSample> = samples.iter().collect();
    sorted.sort_by_key(|s| s.start_us);
    let t0_us = sorted[0].start_us as f64;
    let x_of_ms = |ms: f64| pad_l + (ms / span_ms) * plot_w;

    // Grid lines and ms axis ticks
    let step_ms = nice_tick_step(span_ms);
    let mut t = 0.0f64;
    while t <= span_ms + step_ms * 0.001 {
        let x = x_of_ms(t.min(span_ms));
        let _ = writeln!(
            out,
            "  <line x1=\"{x:.2}\" y1=\"{:.1}\" x2=\"{x:.2}\" y2=\"{:.1}\" stroke=\"#334155\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>",
            track_y - 6.0,
            track_y + track_h + 6.0
        );
        let label = if step_ms >= 1.0 && (t - t.round()).abs() < 1e-6 {
            format!("{:.0}", t)
        } else {
            format!("{:.1}", t)
        };
        let _ = writeln!(
            out,
            "  <text x=\"{x:.2}\" y=\"{axis_y:.1}\" fill=\"#94a3b8\" font-size=\"11\" text-anchor=\"middle\">{label}</text>"
        );
        t += step_ms;
    }
    let _ = writeln!(
        out,
        "  <line x1=\"{pad_l:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#475569\" stroke-width=\"1\"/>",
        track_y + track_h + 6.0,
        pad_l + plot_w,
        track_y + track_h + 6.0
    );
    let _ = writeln!(
        out,
        "  <text x=\"{:.1}\" y=\"{axis_y:.1}\" fill=\"#64748b\" font-size=\"11\" text-anchor=\"start\">ms</text>",
        pad_l + plot_w + 8.0
    );

    // Idle gaps and task bars
    let mut prev_end_ms = 0.0f64;
    let bar_y = track_y + 6.0;
    let bar_h = track_h - 12.0;

    for s in &sorted {
        let start_ms = (s.start_us as f64 - t0_us) / 1000.0;
        let dur_ms = s.running_ns as f64 / 1e6;
        let end_ms = start_ms + dur_ms;

        if start_ms > prev_end_ms {
            let gap_ms = start_ms - prev_end_ms;
            let gx = x_of_ms(prev_end_ms);
            let gw = (x_of_ms(start_ms) - gx).max(0.5);
            let _ = writeln!(
                out,
                "  <rect x=\"{gx:.2}\" y=\"{:.1}\" width=\"{gw:.2}\" height=\"{:.1}\" fill=\"#ef4444\" fill-opacity=\"0.18\"/>",
                bar_y + 4.0,
                bar_h - 8.0
            );
            if gap_ms >= 1.0 && gw >= 26.0 {
                let _ = writeln!(
                    out,
                    "  <text x=\"{:.2}\" y=\"{:.1}\" fill=\"#fca5a5\" font-size=\"10\" font-weight=\"600\" text-anchor=\"middle\">{gap_ms:.1} ms</text>",
                    gx + gw / 2.0,
                    track_y - 10.0
                );
            } else if gap_ms >= 1.0 {
                let _ = writeln!(
                    out,
                    "  <title>idle gap {gap_ms:.2} ms</title>"
                );
            }
        }

        let x = x_of_ms(start_ms);
        let w = (x_of_ms(end_ms) - x).max(1.0);
        let color = color_map.get(s.model_name.as_str()).copied().unwrap_or("#38bdf8");
        let _ = writeln!(
            out,
            "  <g><title>{}: start={start_ms:.3} ms, dur={dur_ms:.3} ms, wait={} us, gap={:.1} us</title><rect x=\"{x:.2}\" y=\"{bar_y:.1}\" width=\"{w:.2}\" height=\"{bar_h:.1}\" rx=\"3\" fill=\"{color}\" stroke=\"#0f172a\" stroke-width=\"0.75\"/></g>",
            escape_xml(&s.model_name),
            s.waiting_us,
            s.task_gap_us
        );
        if w >= 42.0 {
            let _ = writeln!(
                out,
                "  <text x=\"{:.2}\" y=\"{:.1}\" fill=\"#0f172a\" font-size=\"10\" font-weight=\"700\" text-anchor=\"middle\">{dur_ms:.1}ms</text>",
                x + w / 2.0,
                bar_y + bar_h / 2.0 + 3.5
            );
        }

        if end_ms > prev_end_ms {
            prev_end_ms = end_ms;
        }
    }

    // Legend table
    let _ = writeln!(
        out,
        "  <rect x=\"{pad_l:.1}\" y=\"{legend_y:.1}\" width=\"{plot_w:.1}\" height=\"{:.1}\" rx=\"6\" fill=\"#1e293b\" stroke=\"#334155\" stroke-width=\"1\"/>",
        34.0 + (legend_rows as f64) * row_h + 6.0
    );
    let hy = legend_y + 22.0;
    let _ = writeln!(
        out,
        "  <text x=\"{:.1}\" y=\"{hy:.1}\" fill=\"#94a3b8\" font-size=\"11\" font-weight=\"700\">KERNEL</text>",
        pad_l + 32.0
    );
    let _ = writeln!(
        out,
        "  <text x=\"{:.1}\" y=\"{hy:.1}\" fill=\"#94a3b8\" font-size=\"11\" font-weight=\"700\" text-anchor=\"end\">CNT</text>",
        pad_l + 340.0
    );
    let _ = writeln!(
        out,
        "  <text x=\"{:.1}\" y=\"{hy:.1}\" fill=\"#94a3b8\" font-size=\"11\" font-weight=\"700\" text-anchor=\"end\">MED (ms)</text>",
        pad_l + 460.0
    );
    let _ = writeln!(
        out,
        "  <text x=\"{:.1}\" y=\"{hy:.1}\" fill=\"#94a3b8\" font-size=\"11\" font-weight=\"700\" text-anchor=\"end\">MIN / MAX (ms)</text>",
        pad_l + 650.0
    );
    let _ = writeln!(
        out,
        "  <text x=\"{:.1}\" y=\"{hy:.1}\" fill=\"#94a3b8\" font-size=\"11\" font-weight=\"700\" text-anchor=\"end\">% BUSY</text>",
        pad_l + 770.0
    );
    let _ = writeln!(
        out,
        "  <text x=\"{:.1}\" y=\"{hy:.1}\" fill=\"#94a3b8\" font-size=\"11\" font-weight=\"700\" text-anchor=\"end\">AVG GAP (ms)</text>",
        pad_l + 920.0
    );
    let _ = writeln!(
        out,
        "  <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#334155\" stroke-width=\"1\"/>",
        pad_l + 12.0,
        legend_y + 30.0,
        pad_l + plot_w - 12.0,
        legend_y + 30.0
    );

    for (idx, k) in prof.kernels.iter().enumerate() {
        let ry = legend_y + 30.0 + (idx as f64) * row_h + 18.0;
        let color = PALETTE[idx % PALETTE.len()];
        let pct_busy = if busy_ms > 0.0 {
            (k.running_ms.sum / busy_ms) * 100.0
        } else {
            0.0
        };
        let avg_gap_ms = if k.task_gap_us.count > 0 {
            (k.task_gap_us.sum / k.task_gap_us.count as f64) / 1000.0
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"12\" height=\"12\" rx=\"2\" fill=\"{color}\"/>",
            pad_l + 14.0,
            ry - 10.0
        );
        let _ = writeln!(
            out,
            "  <text x=\"{:.1}\" y=\"{ry:.1}\" fill=\"#e2e8f0\" font-size=\"12\">{}</text>",
            pad_l + 32.0,
            escape_xml(&k.model_name)
        );
        let _ = writeln!(
            out,
            "  <text x=\"{:.1}\" y=\"{ry:.1}\" fill=\"#cbd5e1\" font-size=\"12\" text-anchor=\"end\">{}</text>",
            pad_l + 340.0,
            k.running_ms.count
        );
        let _ = writeln!(
            out,
            "  <text x=\"{:.1}\" y=\"{ry:.1}\" fill=\"#cbd5e1\" font-size=\"12\" text-anchor=\"end\">{:.3}</text>",
            pad_l + 460.0,
            k.running_ms.median
        );
        let _ = writeln!(
            out,
            "  <text x=\"{:.1}\" y=\"{ry:.1}\" fill=\"#cbd5e1\" font-size=\"12\" text-anchor=\"end\">{:.3} / {:.3}</text>",
            pad_l + 650.0,
            k.running_ms.min,
            k.running_ms.max
        );
        let _ = writeln!(
            out,
            "  <text x=\"{:.1}\" y=\"{ry:.1}\" fill=\"#cbd5e1\" font-size=\"12\" text-anchor=\"end\">{pct_busy:.1}%</text>",
            pad_l + 770.0
        );
        let _ = writeln!(
            out,
            "  <text x=\"{:.1}\" y=\"{ry:.1}\" fill=\"#cbd5e1\" font-size=\"12\" text-anchor=\"end\">{avg_gap_ms:.3}</text>",
            pad_l + 920.0
        );
    }

    let _ = writeln!(
        out,
        "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"12\" height=\"10\" rx=\"2\" fill=\"#ef4444\" fill-opacity=\"0.28\" stroke=\"#ef4444\" stroke-width=\"0.6\"/>",
        pad_l + plot_w - 170.0,
        track_y - 19.0
    );
    let _ = writeln!(
        out,
        "  <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#fca5a5\" font-size=\"11\">idle gap (&gt;=1ms labeled)</text>",
        pad_l + plot_w - 152.0,
        track_y - 10.0
    );

    let _ = writeln!(out, "</svg>");
    out
}
