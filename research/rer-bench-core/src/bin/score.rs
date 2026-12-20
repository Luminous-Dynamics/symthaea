use rer_bench_core::run::evaluate_run_with_trusted_manifest;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let has_expected_flag = args
        .first()
        .and_then(|value| value.to_str())
        == Some("--dataset-manifest-sha256");
    if args.len() != 3 || !has_expected_flag {
        eprintln!(
            "usage: rer-bench-core score --dataset-manifest-sha256 <trusted-64-char-sha256> <run-input.json>"
        );
        return ExitCode::from(2);
    }

    let Some(trusted_digest) = args[1].to_str() else {
        eprintln!("trusted manifest digest must be UTF-8");
        return ExitCode::from(2);
    };
    let input_path = &args[2];

    let input = match fs::read(input_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("failed to read run input: {error}");
            return ExitCode::from(2);
        }
    };

    let score = match evaluate_run_with_trusted_manifest(&input, trusted_digest) {
        Ok(score) => score,
        Err(error) => {
            eprintln!("run rejected: {error}");
            return ExitCode::from(2);
        }
    };

    let output = match serde_json::to_vec_pretty(&score) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("failed to serialize score artifact: {error}");
            return ExitCode::from(2);
        }
    };

    let mut stdout = io::stdout().lock();
    if let Err(error) = stdout.write_all(&output).and_then(|_| stdout.write_all(b"\n")) {
        eprintln!("failed to write score artifact: {error}");
        return ExitCode::from(2);
    }

    ExitCode::SUCCESS
}
