use std::fs;
use std::path::PathBuf;

use sym_rsi_activesci_adapter_reference::validate_compatibility_fixtures;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let manifest = fs::read(root.join("fixtures/compatibility_manifest_v0.json"))?;
    let chem = fs::read(root.join("fixtures/chem_noise27.json"))?;
    let grn_examples = fs::read(root.join("fixtures/grn_examples5.json"))?;
    let grn_noise = fs::read(root.join("fixtures/grn_prompt_noise18.json"))?;

    let parsed = validate_compatibility_fixtures(
        &manifest,
        &chem,
        &grn_examples,
        &grn_noise,
    )?;
    println!(
        "validated={} upstream_commit={} scope={}",
        parsed.adapter_id,
        parsed.upstream.commit,
        parsed.status
    );
    Ok(())
}
