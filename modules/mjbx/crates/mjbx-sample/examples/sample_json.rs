//! Test bridge, not the CLI: read a `SampleRequest` as JSON, write the `Sampled` result as JSON.
//!
//! `cargo run --release -p mjbx-sample --example sample_json -- <request.json> <out.json>`
//!
//! The `.npz` reader / writer and the `mjbx` CLI are package D2; this bridge exists so the Python contract
//! check (`modules/mjbx/tools/sample_contract_check.py`) can load the output through `Reference600` today.
//! Exit codes: 0 written, 1 sampler error (message on stderr), 2 usage or file error.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        eprintln!("usage: sample_json <request.json> <out.json>");
        return ExitCode::from(2);
    }
    let text = match std::fs::read_to_string(&args[0]) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot read {}: {e}", args[0]);
            return ExitCode::from(2);
        }
    };
    let req: mjbx_sample::SampleRequest = match serde_json::from_str(&text) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("request is not a SampleRequest: {e}");
            return ExitCode::from(2);
        }
    };
    let out = match mjbx_sample::sample(&req) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("sampler error: {e}");
            return ExitCode::from(1);
        }
    };
    let json = match serde_json::to_string(&out) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("cannot serialise the result: {e}");
            return ExitCode::from(1);
        }
    };
    if let Err(e) = std::fs::write(&args[1], json) {
        eprintln!("cannot write {}: {e}", args[1]);
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}
