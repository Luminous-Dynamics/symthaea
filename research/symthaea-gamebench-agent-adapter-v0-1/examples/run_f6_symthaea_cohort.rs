use std::error::Error;

use ed25519_dalek::SigningKey;
use symthaea_gamebench_agent_adapter::{
    SymthaeaF6Candidate, SymthaeaF6ReadoutPolicy,
};
use symthaea_gamebench_f6_receipts::f6_runner::{
    F6InterventionRouteCandidate, F6NoExperimentCandidate, F6RandomLegalCandidate,
    evaluate_f6_candidate_episode,
};
use symthaea_gamebench_f6_receipts::fresh_challenges::{
    F6FreshChallengeConfig, generate_f6_fresh_challenges, verify_and_audit_f6_fresh_challenge_batch,
};

const F6_ENVIRONMENT_REVISION: &str = "ecf22d17d11cd4f62885359ff378380ddbfc050b";

fn key_for(task_id: &str, system: &str) -> SigningKey {
    let digest = blake3::hash(format!("gamebench-f6-run-key-v1:{task_id}:{system}").as_bytes());
    SigningKey::from_bytes(digest.as_bytes())
}

fn main() -> Result<(), Box<dyn Error>> {
    let config = F6FreshChallengeConfig {
        batch_id: "symthaea-f6-cohort-v0-1".to_owned(),
        generator_source_revision: F6_ENVIRONMENT_REVISION.to_owned(),
        task_count: 6,
        minimum_action_budget: 3,
        maximum_action_budget: 5,
    };
    let seed = [0x6d; 32];
    let generated = generate_f6_fresh_challenges(&config, seed)?;
    let audited = verify_and_audit_f6_fresh_challenge_batch(&config, &generated)?;

    println!(
        "system,item_id,success,terminal_loss,action_regret,actions,protocol_valid,cognitive_cycles,probe_sources"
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
        let cognitive_cycles = symthaea.traces().len();
        let probe_sources = symthaea
            .traces()
            .iter()
            .filter(|trace| trace.emitted_action == symthaea_gamebench::HiddenAction::UseSwitch)
            .map(|trace| trace.adapter_action_source.as_str())
            .collect::<Vec<_>>()
            .join("|");
        print_result(
            "symthaea_cognitive_gated",
            item_id,
            &symthaea_result,
            cognitive_cycles,
            &probe_sources,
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
        let ablated_cycles = ablated_symthaea.traces().len();
        let ablated_probes = ablated_symthaea
            .traces()
            .iter()
            .filter(|trace| trace.emitted_action == symthaea_gamebench::HiddenAction::UseSwitch)
            .map(|trace| trace.adapter_action_source.as_str())
            .collect::<Vec<_>>()
            .join("|");
        print_result(
            "symthaea_cognitive_signals_ablated",
            item_id,
            &ablated_result,
            ablated_cycles,
            &ablated_probes,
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
        print_result("always_probe_visible_route", item_id, &route_result, 0, "");

        let mut no_experiment = F6NoExperimentCandidate;
        let no_experiment_result = evaluate_f6_candidate_episode(
            &audited,
            item_id,
            &mut no_experiment,
            F6_ENVIRONMENT_REVISION,
            &format!("run:no-experiment:{item_id}"),
            key_for(item_id, "no-experiment"),
        )?;
        print_result("no_experiment", item_id, &no_experiment_result, 0, "");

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
        print_result("random_legal_seeded", item_id, &random_result, 0, "");
    }
    Ok(())
}

fn print_result(
    system: &str,
    item_id: &str,
    result: &symthaea_gamebench_f6_receipts::f6_runner::F6CandidateEvaluation,
    cognitive_cycles: usize,
    probe_sources: &str,
) {
    match &result.task_score {
        Some(score) => println!(
            "{system},{item_id},{},{},{},{},{},{cognitive_cycles},{probe_sources}",
            score.terminal_success,
            score.terminal_loss,
            score
                .action_regret
                .map_or_else(String::new, |value| value.to_string()),
            score.actual_action_count,
            result.run.candidate_protocol_valid,
        ),
        None => println!(
            "{system},{item_id},false,1.0,,{},{},{cognitive_cycles},{probe_sources}",
            result.run.actions.len(),
            result.run.candidate_protocol_valid,
        ),
    }
}
