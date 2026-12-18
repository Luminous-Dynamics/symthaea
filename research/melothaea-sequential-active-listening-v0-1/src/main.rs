use std::error::Error;
use std::fs;
use std::io::{Error as IoError, ErrorKind};

use melothaea_sequential_active_listening::{ProblemV1, plan};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or_else(|| {
        IoError::new(
            ErrorKind::InvalidInput,
            "usage: active-listening-planner <problem.json>",
        )
    })?;
    let source = fs::read_to_string(path)?;
    let problem: ProblemV1 = serde_json::from_str(&source)?;
    let report = plan(&problem)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
