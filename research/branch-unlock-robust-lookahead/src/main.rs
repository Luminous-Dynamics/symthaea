use branch_unlock_robust_lookahead::evaluate_fixture_dir;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let directory = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../docs/research/discovery-assurance/fixtures/branch-unlock-v1")
        });
    match evaluate_fixture_dir(&directory) {
        Ok(value) => match serde_json::to_string_pretty(&value) {
            Ok(output) => {
                println!("{output}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("cannot serialize policy result: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("branch-unlock-reference-policy: {error}");
            ExitCode::FAILURE
        }
    }
}
