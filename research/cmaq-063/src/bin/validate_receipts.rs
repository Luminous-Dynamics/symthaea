#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::fs::File;
use std::io::BufReader;

use cmaq_063_unified_qualification::{
    PlanSummary, parse_and_validate, read_execution_receipts_jsonl, validate_execution_receipts,
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let usage = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "usage: validate_receipts <manifest.json> <plan-summary.json> <execution-receipts.jsonl>",
        )
    };
    let manifest_path = args.next().ok_or_else(usage)?;
    let plan_summary_path = args.next().ok_or_else(usage)?;
    let receipts_path = args.next().ok_or_else(usage)?;
    if args.next().is_some() {
        return Err(usage().into());
    }

    let manifest_json = fs::read_to_string(&manifest_path)?;
    let manifest = parse_and_validate(&manifest_json)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    let plan_json = fs::read_to_string(&plan_summary_path)?;
    let plan_summary: PlanSummary = serde_json::from_str(&plan_json)?;
    let receipts = read_execution_receipts_jsonl(BufReader::new(File::open(receipts_path)?))
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;

    let summary =
        validate_execution_receipts(&manifest, &plan_summary, &receipts).map_err(|issues| {
            let detail = issues
                .into_iter()
                .map(|issue| issue.to_string())
                .collect::<Vec<_>>()
                .join("\n");
            std::io::Error::new(std::io::ErrorKind::InvalidData, detail)
        })?;
    println!("{}", serde_json::to_string(&summary)?);
    Ok(())
}
