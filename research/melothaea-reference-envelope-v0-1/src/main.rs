use std::error::Error;
use std::fs;
use std::io::{Error as IoError, ErrorKind};

use melothaea_reference_envelope::{validate_reference_bundle, ReferenceBundleV1};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| IoError::new(ErrorKind::InvalidInput, "usage: reference-validator <bundle.json>"))?;
    let source = fs::read_to_string(path)?;
    let bundle: ReferenceBundleV1 = serde_json::from_str(&source)?;
    let report = validate_reference_bundle(&bundle)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
