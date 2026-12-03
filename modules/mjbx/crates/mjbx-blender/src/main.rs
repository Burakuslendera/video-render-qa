//! The `mjbx-blender` executable: a thin shell around [`mjbx_blender::cli::run`] (the command line itself is
//! documented there).
use std::io::Write;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = mjbx_blender::cli::run(&args);
    // a closed pipe must not turn a result into a panic
    let _ = std::io::stdout().write_all(out.stdout.as_bytes());
    let _ = std::io::stderr().write_all(out.stderr.as_bytes());
    ExitCode::from(out.code)
}
