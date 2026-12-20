use mel_hear_030_modality_parity::{audit_sidecar, Sidecar};
use std::env;
use std::fs;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let path = env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(
                "benchmarks/mel/registry/mel-hear-030-modality-parity-synthetic-v0.json",
            )
        });
    let bytes = fs::read(&path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    let sidecar: Sidecar = serde_json::from_slice(&bytes)
        .map_err(|error| format!("sidecar JSON is invalid: {error}"))?;
    let report = audit_sidecar(&sidecar)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report)
            .map_err(|error| format!("could not serialize report: {error}"))?
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("mel-hear-030-modality-parity: {error}");
            ExitCode::FAILURE
        }
    }
}
