use rer_bench_core::run::evaluate_run;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;

fn main() -> ExitCode {
    let Some(path) = env::args_os().nth(1) else {
        eprintln!("usage: rer-bench-core score <run-input.json>");
        return ExitCode::from(2);
    };

    let input = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!("failed to read run input: {error}");
            return ExitCode::from(2);
        }
    };

    let score = match evaluate_run(&input) {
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
