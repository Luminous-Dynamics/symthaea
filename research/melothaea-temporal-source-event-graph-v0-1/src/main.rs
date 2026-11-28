use std::error::Error;
use std::fs;
use std::io::{Error as IoError, ErrorKind};
use std::process;

use melothaea_temporal_source_event_graph::{evaluate, Bundle};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| IoError::new(ErrorKind::InvalidInput, "usage: evaluator <bundle.json>"))?;
    let source = fs::read_to_string(path)?;
    let bundle: Bundle = serde_json::from_str(&source)?;
    let report = evaluate(&bundle)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[allow(dead_code)]
fn _process_exit_code_is_explicit() -> i32 {
    process::ExitCode::SUCCESS.code().unwrap_or(0) as i32
}
