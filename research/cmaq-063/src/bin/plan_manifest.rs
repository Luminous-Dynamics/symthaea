#![forbid(unsafe_code)]

use std::error::Error;
use std::fs::{self, File};
use std::io::BufWriter;

use cmaq_063_unified_qualification::{parse_and_validate, write_plan_jsonl};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let usage = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "usage: plan_manifest <manifest.json> <plan.jsonl>",
        )
    };
    let manifest_path = args.next().ok_or_else(usage)?;
    let plan_path = args.next().ok_or_else(usage)?;
    if args.next().is_some() {
        return Err(usage().into());
    }

    let json = fs::read_to_string(&manifest_path)?;
    let manifest = parse_and_validate(&json).map_err(|error| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, error)
    })?;
    let output = BufWriter::new(File::create(&plan_path)?);
    let summary = write_plan_jsonl(&manifest, output).map_err(|error| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, error)
    })?;
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}
