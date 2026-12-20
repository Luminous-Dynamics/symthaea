use rer_bench_core::run::evaluate_run_with_trusted_manifest;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let expected = [
        "--dataset-manifest",
        "--dataset-manifest-sha256",
    ];
    let valid = args.len() == 5
        && args[0].to_str() == Some(expected[0])
        && args[2].to_str() == Some(expected[1]);
    if !valid {
        eprintln!(
            "usage: rer-bench-core score --dataset-manifest <evaluator-only-manifest.json> \
             --dataset-manifest-sha256 <trusted-64-char-sha256> <candidate-run.json>"
        );
        return ExitCode::from(2);
    }

    let Some(trusted_digest) = args[3].to_str() else {
        eprintln!("trusted manifest digest must be UTF-8");
        return ExitCode::from(2);
    };

    let manifest = match fs::read(&args[1]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("failed to read evaluator-only dataset manifest: {error}");
            return ExitCode::from(2);
        }
    };
    let input = match fs::read(&args[4]) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("failed to read candidate run input: {error}");
            return ExitCode::from(2);
        }
    };

    let score = match evaluate_run_with_trusted_manifest(&input, &manifest, trusted_digest) {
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
