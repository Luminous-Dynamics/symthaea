use std::error::Error;
use std::fs;
use std::io::{Error as IoError, ErrorKind};

use melothaea_conditional_evidence::{replay, ReplayRequestV1};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or_else(|| {
        IoError::new(
            ErrorKind::InvalidInput,
            "usage: conditional-evidence-replay <request.json>",
        )
    })?;
    let source = fs::read_to_string(path)?;
    let request: ReplayRequestV1 = serde_json::from_str(&source)?;
    let report = replay(&request)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
