use std::{env, fs, path::PathBuf};

use symthaea_psych_bench::benchmarks::metacognition::selective_prediction_task::{evaluate_policy, fixture_items};
use symthaea_psych_bench::benchmarks::metacognition::{SelectivePredictionBaseline, SelectivePredictionCostModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let output = args
        .windows(2)
        .find(|pair| pair[0] == "--output-dir")
        .map(|pair| PathBuf::from(&pair[1]))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "required argument: --output-dir <path>",
            )
        })?;
    fs::create_dir_all(&output)?;
    let items = fixture_items();
    let costs = SelectivePredictionCostModel::default();
    let report = evaluate_policy(
        &items,
        SelectivePredictionBaseline::PremiseAndFreshnessAware,
        costs,
    )?;
    fs::write(output.join("manifest.json"), serde_json::to_vec_pretty(&items)?)?;
    fs::write(output.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    fs::write(output.join("cost-model.json"), serde_json::to_vec_pretty(&costs)?)?;
    Ok(())
}
