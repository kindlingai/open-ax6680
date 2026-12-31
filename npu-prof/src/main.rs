//! CLI for maix2027 `/proc/ax_proc/npu/top_detail` profiling vs `.axmodel` ISA analysis.

use npu_prof::{
    format_correlation_report, format_isa_report, format_profile_report, parse_top_detail,
    summarize_axmodel, summarize_profile, svg::render_timeline_svg,
};
use std::env;
use std::fs;
use std::io::{self, Read};

fn read_text(path: &str) -> String {
    if path == "-" {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf).expect("read stdin");
        buf
    } else {
        fs::read_to_string(path).expect("read profile file")
    }
}

fn usage() -> ! {
    eprintln!(
        "usage:\n  \
         npu-prof profile [top_detail_file|-]\n  \
         npu-prof isa <model.axmodel>\n  \
         npu-prof correlate <top_detail_file|-> <model.axmodel> [--bytes <u64>]\n  \
         npu-prof svg <top_detail_file|-> <out.svg> [--title \"...\"]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    match args[1].as_str() {
        "profile" => {
            let path = args.get(2).map(String::as_str).unwrap_or("-");
            let text = read_text(path);
            let samples = parse_top_detail(&text);
            let summary = summarize_profile(&samples);
            print!("{}", format_profile_report(&summary));
        }
        "isa" => {
            if args.len() != 3 {
                usage();
            }
            let data = fs::read(&args[2]).expect("read axmodel");
            let summary = summarize_axmodel(&data).expect("summarize axmodel");
            print!("{}", format_isa_report(&summary));
        }
        "correlate" => {
            if args.len() < 4 {
                usage();
            }
            let mut bytes = None;
            let mut i = 4usize;
            while i < args.len() {
                if args[i] == "--bytes" && i + 1 < args.len() {
                    bytes = Some(args[i + 1].parse::<u64>().expect("parse --bytes"));
                    i += 2;
                } else {
                    usage();
                }
            }
            let text = read_text(&args[2]);
            let samples = parse_top_detail(&text);
            let prof = summarize_profile(&samples);
            let data = fs::read(&args[3]).expect("read axmodel");
            let isa = summarize_axmodel(&data).expect("summarize axmodel");
            print!("{}", format_correlation_report(&prof, &isa, bytes));
        }
        "svg" => {
            if args.len() < 4 {
                usage();
            }
            let mut title = "maix2027 NPU Timeline".to_string();
            let mut i = 4usize;
            while i < args.len() {
                if args[i] == "--title" && i + 1 < args.len() {
                    title = args[i + 1].clone();
                    i += 2;
                } else {
                    usage();
                }
            }
            let text = read_text(&args[2]);
            let samples = parse_top_detail(&text);
            let out = render_timeline_svg(&samples, &title);
            fs::write(&args[3], out).expect("write svg");
            let prof = summarize_profile(&samples);
            print!("{}", format_profile_report(&prof));
        }
        _ => usage(),
    }
}
