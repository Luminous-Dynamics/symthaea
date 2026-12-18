use std::error::Error;
use std::fs;
use std::io::{Error as IoError, ErrorKind};

use melothaea_property_effect_evaluator::{evaluate, PropertyEffectCaseV1};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or_else(|| {
        IoError::new(
            ErrorKind::InvalidInput,
            "usage: property-effect-evaluator <case.json>",
        )
    })?;
    let source = fs::read_to_string(path)?;
    let case: PropertyEffectCaseV1 = serde_json::from_str(&source)?;
    let report = evaluate(&case)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
