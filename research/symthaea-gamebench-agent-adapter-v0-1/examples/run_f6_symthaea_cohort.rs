use std::error::Error;

use ed25519_dalek::SigningKey;
use symthaea_gamebench_agent_adapter::{
    SymthaeaCycleTelemetry, SymthaeaF6Candidate, SymthaeaF6ReadoutPolicy,
};
use symthaea_gamebench_f6_receipts::f6_runner::{
    F6CandidateEvaluation, F6InterventionRouteCandidate, F6NoExperimentCandidate,
    F6RandomLegalCandidate, evaluate_f6_candidate_episode,
};
use symthaea_gamebench_f6_receipts::fresh_challenges::{
    F6FreshChallengeConfig, generate_f6_fresh_challenges, verify_and_audit_f6_fresh_challenge_batch,
};

const F6_ENVIRONMENT_REVISION: &str = "ecf22d17d11cd4f62885359ff378380ddbfc050b";
const SMOKE_TASK_COUNT: u32 = 6;

fn key_for(task_id: &str, system: &str) -> SigningKey {
    let digest = blake3::hash(format!("gamebench-f6-run-key-v1:{task_id}:{system}").as_bytes());
    SigningKey::from_bytes(digest.as_bytes())
}

fn main() -> Result<(), Box<dyn Error>> {
    let requested_count = std::env::args()
        .nth(1)
        .map(|value| value.parse::<u32>())
        .transpose()?;
    let task_count = requested_count.unwrap_or(SMOKE_TASK_COUNT);
    if !(SMOKE_TASK_COUNT..=64).contains(&task_count) || task_count % 3 != 0 {
        return Err("task_count must be a multiple of 3 in [6, 64]".into());
    }

    let config = F6FreshChallengeConfig {
        batch_id: format!("symthaea-f6-cohort-{task_count}-v0-1"),
        generator_source_revision: F6_ENVIRONMENT_REVISION.to_owned(),
        task_count,
        minimum_action_budget: 3,
        maximum_action_budget: 5,
    };
    // Public deterministic smoke seed: useful for reproduction, not a sealed blind cohort.
    let seed = [0x6d; 32];
    let generated = generate_f6_fresh_challenges(&config, seed)?;
    let audited = verify_and_audit_f6_fresh_challenge_batch(&config, &generated)?;

    println!(
        "system,item_id,success,terminal_loss,action_regret,actions,protocol_valid,mean_decision_latency_ns,cognitive_cycles,mean_prediction_error,mean_reasoning_confidence,mean_exploration_urge,mean_prediction_confidence,untrusted_prediction_cycles,surprise_cycles,gate_blocked_cycles,planner_action_indices,action_readout_sources"
    );

    for task in &generated.public_packet().tasks {
        let item_id = &task.item_id;

        let mut symthaea =
            SymthaeaF6Candidate::new(format!("symthaea-gamebench-f6-v0-1:{item_id}"))?;
        let symthaea_result = evaluate_f6_candidate_episode(
            &audited,
            item_id,
            &mut symthaea,
            F6_ENVIRONMENT_REVISION,
            &format!("run:symthaea:{item_id}"),
            key_for(item_id, "symthaea"),
        )?;
        print_result(
            "symthaea_cognitive_gated",
            item_id,
            &symthaea_result,
            Some(symthaea.traces()),
        );

        let ablation_policy = SymthaeaF6ReadoutPolicy {
            minimum_exploration_urge: f32::MAX,
            explore_hint_triggers_intervention: false,
            seek_input_triggers_intervention: false,
            surprise_triggers_intervention: false,
            untrusted_prediction_triggers_intervention: false,
        };
        let mut ablated_symthaea = SymthaeaF6Candidate::with_policy(
            format!("symthaea-gamebench-f6-ablation-v0-1:{item_id}"),
            ablation_policy,
        )?;
        let ablated_result = evaluate_f6_candidate_episode(
            &audited,
            item_id,
            &mut ablated_symthaea,
            F6_ENVIRONMENT_REVISION,
            &format!("run:symthaea-ablated:{item_id}"),
            key_for(item_id, "symthaea-ablated"),
        )?;
        print_result(
            "symthaea_cognitive_signals_ablated",
            item_id,
            &ablated_result,
            Some(ablated_symthaea.traces()),
        );

        let mut route = F6InterventionRouteCandidate::default();
        let route_result = evaluate_f6_candidate_episode(
            &audited,
            item_id,
            &mut route,
            F6_ENVIRONMENT_REVISION,
            &format!("run:always-probe:{item_id}"),
            key_for(item_id, "always-probe"),
        )?;
        print_result("always_probe_visible_route", item_id, &route_result, None);

        let mut no_experiment = F6NoExperimentCandidate;
        let no_experiment_result = evaluate_f6_candidate_episode(
            &audited,
            item_id,
            &mut no_experiment,
            F6_ENVIRONMENT_REVISION,
            &format!("run:no-experiment:{item_id}"),
            key_for(item_id, "no-experiment"),
        )?;
        print_result("no_experiment", item_id, &no_experiment_result, None);

        let seed_value = u64::from_le_bytes(
            blake3::hash(item_id.as_bytes()).as_bytes()[..8]
                .try_into()
                .expect("8-byte prefix"),
        );
        let mut random = F6RandomLegalCandidate::new(seed_value);
        let random_result = evaluate_f6_candidate_episode(
            &audited,
            item_id,
            &mut random,
            F6_ENVIRONMENT_REVISION,
            &format!("run:random:{item_id}"),
            key_for(item_id, "random"),
        )?;
        print_result("random_legal_seeded", item_id, &random_result, None);
    }
    Ok(())
}

fn mean_metric(
    traces: &[SymthaeaCycleTelemetry],
    metric: impl Fn(&SymthaeaCycleTelemetry) -> f32,
) -> String {
    if traces.is_empty() {
        return String::new();
    }
    let mean = traces.iter().map(metric).map(f64::from).sum::<f64>() / traces.len() as f64;
    format!("{mean:.6}")
}

fn print_result(
    system: &str,
    item_id: &str,
    result: &F6CandidateEvaluation,
    traces: Option<&[SymthaeaCycleTelemetry]>,
) {
    let traces = traces.unwrap_or(&[]);
    let cognitive_cycles = traces.len();
    let mean_decision_latency_ns = if result.run.actions.is_empty() {
        String::new()
    } else {
        let total: u128 = result
            .run
            .actions
            .iter()
            .map(|action| action.decision_latency_ns)
            .sum();
        (total / result.run.actions.len() as u128).to_string()
    };
    let mean_prediction_error = mean_metric(traces, |trace| trace.prediction_error);
    let mean_reasoning_confidence = mean_metric(traces, |trace| trace.reasoning_confidence);
    let mean_exploration_urge = mean_metric(traces, |trace| trace.exploration_urge);
    let mean_prediction_confidence = mean_metric(traces, |trace| trace.prediction_confidence);
    let untrusted_prediction_cycles = traces
        .iter()
        .filter(|trace| !trace.predictions_trustworthy)
        .count();
    let surprise_cycles = traces
        .iter()
        .filter(|trace| trace.surprise_triggered)
        .count();
    let gate_blocked_cycles = traces
        .iter()
        .filter(|trace| trace.reasoning_gate_blocked)
        .count();
    let planner_action_indices = traces
        .iter()
        .filter_map(|trace| {
            trace
                .reasoning_plan_action_raw
                .map(|index| index.to_string())
        })
        .collect::<Vec<_>>()
        .join("|");
    let action_readout_sources = traces
        .iter()
        .map(|trace| trace.adapter_action_source.as_str())
        .collect::<Vec<_>>()
        .join("|");

    match &result.task_score {
        Some(score) => println!(
            "{system},{item_id},{},{},{},{},{},{mean_decision_latency_ns},{cognitive_cycles},{mean_prediction_error},{mean_reasoning_confidence},{mean_exploration_urge},{mean_prediction_confidence},{untrusted_prediction_cycles},{surprise_cycles},{gate_blocked_cycles},{planner_action_indices},{action_readout_sources}",
            score.terminal_success,
            score.terminal_loss,
            score
                .action_regret
                .map_or_else(String::new, |value| value.to_string()),
            score.actual_action_count,
            result.run.candidate_protocol_valid,
        ),
        None => println!(
            "{system},{item_id},false,1.0,,{},{},{mean_decision_latency_ns},{cognitive_cycles},{mean_prediction_error},{mean_reasoning_confidence},{mean_exploration_urge},{mean_prediction_confidence},{untrusted_prediction_cycles},{surprise_cycles},{gate_blocked_cycles},{planner_action_indices},{action_readout_sources}",
            result.run.actions.len(),
            result.run.candidate_protocol_valid,
        ),
    }
}
