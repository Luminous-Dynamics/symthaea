// SPDX-License-Identifier: AGPL-3.0-or-later
use aero_commons_evidence::{
    audit_bundle_directory, audit_fixture_directory,
    write_synthetic_component_lifecycle_demo,
};
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(all_passed) => {
            if all_passed {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("aero-commons-evidence: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .join("../..")
        .canonicalize()
        .map_err(|error| format!("resolve repository root: {error}"))?;

    let mut schema_path = repo_root.join("schemas/aero-commons/evidence-record-0.1.schema.json");
    let mut fixtures_path = repo_root.join("schemas/aero-commons/fixtures");
    let mut bundle_path: Option<PathBuf> = None;
    let mut write_demo_path: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--schema" => {
                schema_path = PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--schema requires a path".to_owned())?,
                );
            }
            "--fixtures" => {
                fixtures_path = PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--fixtures requires a directory".to_owned())?,
                );
            }
            "--bundle" => {
                bundle_path = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--bundle requires a directory".to_owned())?,
                ));
            }
            "--write-demo" => {
                write_demo_path = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--write-demo requires a new directory path".to_owned())?,
                ));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: aero-commons-evidence [--schema PATH] [--fixtures DIRECTORY]\n\
                     or: aero-commons-evidence [--schema PATH] --bundle DIRECTORY\n\
                     or: aero-commons-evidence [--schema PATH] --write-demo NEW_DIRECTORY\n\
                     Defaults point to schemas/aero-commons in the repository root."
                );
                return Ok(true);
            }
            unknown => return Err(format!("unknown argument: {unknown}")),
        }
    }

    if let Some(demo_path) = write_demo_path {
        let report = write_synthetic_component_lifecycle_demo(&demo_path, &schema_path)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|error| format!("serialize synthetic demo report: {error}"))?
        );
        Ok(report.all_passed)
    } else if let Some(bundle_path) = bundle_path {
        let report = audit_bundle_directory(&schema_path, &bundle_path)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|error| format!("serialize bundle report: {error}"))?
        );
        Ok(report.all_passed)
    } else {
        let report = audit_fixture_directory(&schema_path, &fixtures_path)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|error| format!("serialize audit report: {error}"))?
        );
        Ok(report.all_passed)
    }
}
