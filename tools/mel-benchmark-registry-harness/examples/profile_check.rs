use mel_benchmark_registry_harness::{
    validate_catalog_v1, validate_profile_v1, validate_run_v1, BenchmarkCatalogV1,
    BenchmarkProfileV1, BenchmarkRunV1,
};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs;
use std::path::PathBuf;

fn fixture(name: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join(name),
    )?)
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let profile_bytes = fixture("internal-synthetic-profile-v1.json")?;
    let profile: BenchmarkProfileV1 = serde_json::from_slice(&profile_bytes)?;
    validate_profile_v1(&profile)?;

    let run: BenchmarkRunV1 =
        serde_json::from_slice(&fixture("internal-synthetic-run-v1.json")?)?;
    validate_run_v1(&profile, &sha256(&profile_bytes), &run)?;

    let catalog: BenchmarkCatalogV1 =
        serde_json::from_slice(&fixture("catalog-v1.json")?)?;
    validate_catalog_v1(&catalog)?;

    println!(
        "profile={} run={} benchmarks={} products={}",
        profile.profile_id,
        run.run_id,
        catalog.external_benchmarks.len(),
        catalog.product_capability_comparators.len()
    );
    Ok(())
}
