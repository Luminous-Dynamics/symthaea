use std::error::Error;

use symthaea_gamebench_f6_paired_pilot::{DEFAULT_PAIRED_SEEDS, run_paired_pilot};

fn main() -> Result<(), Box<dyn Error>> {
    let report = run_paired_pilot(&DEFAULT_PAIRED_SEEDS)?;
    println!(
        "arm,seed,hidden_rule,initial_observation_sha256,intervention_selected,receipt_accepted,observed_outcome,forecast_brier,cost_units,actions_used,terminal_status,success"
    );
    for row in &report.episodes {
        println!(
            "{},{},{},{},{},{},{},{},{},{},{:?},{}",
            row.arm.key(),
            row.candidate_seed,
            row.hidden_rule,
            row.initial_observation_sha256,
            row.intervention_selected,
            row.receipt_accepted,
            row.observed_outcome.unwrap_or(""),
            row.forecast_brier_score
                .map(|value| format!("{value:.6}"))
                .unwrap_or_default(),
            row.intervention_cost_units,
            row.actions_used,
            row.terminal_status,
            row.success()
        );
    }

    eprintln!(
        "aggregate_arm,episodes,successes,success_rate,interventions,intervention_rate,accepted_receipts,mean_actions,mean_brier,cost_per_success"
    );
    for metrics in &report.metrics {
        eprintln!(
            "{},{},{},{:.6},{},{:.6},{},{:.6},{},{}",
            metrics.arm.key(),
            metrics.episodes,
            metrics.successes,
            metrics.success_rate,
            metrics.intervention_episodes,
            metrics.intervention_rate,
            metrics.accepted_receipts,
            metrics.mean_actions_used,
            metrics
                .mean_forecast_brier_on_interventions
                .map(|value| format!("{value:.6}"))
                .unwrap_or_default(),
            metrics
                .intervention_cost_per_success
                .map(|value| format!("{value:.6}"))
                .unwrap_or_default()
        );
    }
    Ok(())
}
