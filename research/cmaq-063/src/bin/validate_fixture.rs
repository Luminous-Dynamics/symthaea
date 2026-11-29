#![forbid(unsafe_code)]

use std::error::Error;

use cmaq_063_unified_qualification::parse_and_validate;

fn main() -> Result<(), Box<dyn Error>> {
    let fixture = include_str!("../../fixtures/minimal-smoke.json");
    let manifest = parse_and_validate(fixture)?;
    println!(
        "schema={}, experiment={}, arms={}, scenarios={}, cells={}, manifest_sha256={}",
        manifest.schema_version,
        manifest.experiment_id,
        manifest.arms.len(),
        manifest.scenarios.len(),
        manifest.cells.len(),
        manifest.manifest_sha256()?,
    );
    Ok(())
}
