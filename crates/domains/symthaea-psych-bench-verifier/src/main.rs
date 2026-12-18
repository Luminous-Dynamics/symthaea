use std::{env, fs, process};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 3 {
        eprintln!("usage: psychbench-receipt-verifier <manifest.json> <report.json> <cost-model.json>");
        process::exit(2);
    }
    let read = |path: &str| fs::read(path).map_err(|error| format!("{}: {}", path, error));
    let result = (|| {
        let manifest = read(&args[0])?;
        let report = read(&args[1])?;
        let costs = read(&args[2])?;
        symthaea_psych_bench_verifier::verify_bundle(&manifest, &report, &costs)
    })();
    match result {
        Ok(summary) => match serde_json::to_string_pretty(&summary) {
            Ok(json) => println!("{json}"),
            Err(error) => { eprintln!("could not serialize verification receipt: {error}"); process::exit(1); }
        },
        Err(error) => { eprintln!("verification failed: {error}"); process::exit(1); }
    }
}
