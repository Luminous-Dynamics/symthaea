use std::error::Error;
use std::fs;
use std::io::{Error as IoError, ErrorKind};

use melothaea_compositional_claim_bundles::{evaluate, ClaimBundleV1};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or_else(|| {
        IoError::new(
            ErrorKind::InvalidInput,
            "usage: claim-bundle-evaluator <bundle.json>",
        )
    })?;
    let source = fs::read_to_string(path)?;
    let bundle: ClaimBundleV1 = serde_json::from_str(&source)?;
    let report = evaluate(&bundle)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
