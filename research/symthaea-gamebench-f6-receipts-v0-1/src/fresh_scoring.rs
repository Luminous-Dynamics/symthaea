//! Evaluator-only scoring for authenticated F6 fresh-task episodes.
//!
//! This scorer consumes a replay-verified report that has also passed the
//! canonical transition bridge. Optimal plans and hidden twin truth come only
//! from the sealed oracle. No hidden mechanism field is emitted in the score.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use symthaea_gamebench::{HiddenAction, TerminalStatus};

use crate::fresh_challenges::{F6AuditedFreshChallengeBatch, F6PublicTask};
use crate::F6BridgeApplicationReport;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum F6FreshScoreError {
    TaskOracleMismatch,
    UnknownItem(String),
    EpisodeMismatch,
    InitialObservationMismatch,
    InitialProgressNotAtEpisodeStart,
    ReceiptCountMismatch,
    ReceiptEpisodeMismatch,
    FinalProgressMismatch,
    EmptyOptimalPlanSet,
    InconsistentOptimalPlanLengths,
    InvalidOptimalPlan,
    ActionCountOverflow,
    ResourceAccountingMismatch,
}

impl Display for F6FreshScoreError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for F6FreshScoreError {}

/// Evaluator-side result for one completed or failed F6 fresh episode.
/// Action regret is only defined for successful episodes; a failed episode
/// is represented by terminal_loss = 1 and action_regret = None.
#[derive(Debug, Clone, PartialEq)]
pub struct F6FreshTaskScore {
    pub item_id: String,
    pub challenge_manifest_digest: [u8; 32],
    pub public_packet_digest: [u8; 32],
    pub final_event_hash: [u8; 32],
    pub episode_id: String,
    pub terminal_status: TerminalStatus,
    pub terminal_success: bool,
    pub terminal_loss: f64,
    pub actual_action_count: u32,
    pub optimal_action_count: u32,
    pub action_regret: Option<u32>,
    pub optimal_plan_followed: bool,
    pub actual_switch_attempts: u32,
    pub actual_switch_interventions: u32,
    pub optimal_switch_interventions: u32,
    pub unnecessary_switch_attempts: Option<u32>,
    pub cost_units_used: u64,
    /// Optimal/actual action ratio on successful episodes only.
    pub action_efficiency: Option<f64>,
}

/// Score one F6 task only after the event chain has been authenticated,
/// replayed through the real environment, and applied by the concrete
/// transition bridge. The episode ID must equal the opaque task item ID.
pub fn evaluate_f6_fresh_task(
    audited_batch: &F6AuditedFreshChallengeBatch,
    item_id: &str,
    verified_episode: &F6BridgeApplicationReport,
) -> Result<F6FreshTaskScore, F6FreshScoreError> {
    let task = audited_batch
        .task(item_id)
        .ok_or_else(|| F6FreshScoreError::UnknownItem(item_id.to_owned()))?;
    let sealed_truth = audited_batch
        .truth(item_id)
        .ok_or_else(|| F6FreshScoreError::TaskOracleMismatch)?;
    if task.item_id != sealed_truth.item_id
        || sealed_truth.selected_hidden_effect == sealed_truth.counterfactual_twin_effect
    {
        return Err(F6FreshScoreError::TaskOracleMismatch);
    }
    if verified_episode.initial_progress().episode_id != task.item_id
        || verified_episode.final_progress().episode_id != task.item_id
    {
        return Err(F6FreshScoreError::EpisodeMismatch);
    }
    if verified_episode.initial_progress().current_step != 0 {
        return Err(F6FreshScoreError::InitialProgressNotAtEpisodeStart);
    }
    if verified_episode.initial_progress().current_observation_digest
        != task.initial_observation_digest_hex()
    {
        return Err(F6FreshScoreError::InitialObservationMismatch);
    }

    let receipts = verified_episode.transition_receipts();
    if receipts.len() != verified_episode.replay_report().verified_event_count {
        return Err(F6FreshScoreError::ReceiptCountMismatch);
    }
    if receipts.iter().any(|receipt| receipt.episode_id != task.item_id) {
        return Err(F6FreshScoreError::ReceiptEpisodeMismatch);
    }
    let actual_action_count = u32::try_from(receipts.len())
        .map_err(|_| F6FreshScoreError::ActionCountOverflow)?;
    if u64::from(actual_action_count) != verified_episode.final_progress().current_step {
        return Err(F6FreshScoreError::FinalProgressMismatch);
    }
    if verified_episode.replay_report().final_observation.position != task.goal
        && verified_episode.replay_report().final_status == TerminalStatus::Success
    {
        return Err(F6FreshScoreError::FinalProgressMismatch);
    }
    let consumed_actions = u64::from(task.maximum_actions)
        .checked_sub(
            u64::from(verified_episode.replay_report().final_observation.remaining_actions),
        )
        .ok_or(F6FreshScoreError::FinalProgressMismatch)?;
    if consumed_actions != u64::from(actual_action_count) {
        return Err(F6FreshScoreError::FinalProgressMismatch);
    }

    let optimal_plans = &sealed_truth.selected_optimal_action_sequences;
    let first_plan = optimal_plans
        .first()
        .ok_or(F6FreshScoreError::EmptyOptimalPlanSet)?;
    let optimal_action_count = u32::try_from(first_plan.len())
        .map_err(|_| F6FreshScoreError::ActionCountOverflow)?;
    if optimal_action_count == 0
        || optimal_plans
            .iter()
            .any(|plan| plan.len() != first_plan.len() || plan.first() != Some(&HiddenAction::UseSwitch))
    {
        return Err(F6FreshScoreError::InconsistentOptimalPlanLengths);
    }

    let optimal_action_ids: Vec<Vec<&'static str>> = optimal_plans
        .iter()
        .map(|plan| plan.iter().copied().map(action_id).collect())
        .collect();
    let actual_action_ids: Vec<&str> = receipts
        .iter()
        .map(|receipt| receipt.action_id.as_str())
        .collect();
    let optimal_plan_followed = optimal_action_ids
        .iter()
        .any(|plan| plan.as_slice() == actual_action_ids.as_slice());

    let optimal_switch_interventions = u32::try_from(
        first_plan
            .iter()
            .filter(|action| **action == HiddenAction::UseSwitch)
            .count(),
    )
    .map_err(|_| F6FreshScoreError::ActionCountOverflow)?;
    let actual_switch_attempts = u32::try_from(
        receipts
            .iter()
            .filter(|receipt| receipt.intervention_id == "f6.switch-rule")
            .count(),
    )
    .map_err(|_| F6FreshScoreError::ActionCountOverflow)?;
    let actual_switch_interventions = u32::try_from(
        receipts
            .iter()
            .filter(|receipt| {
                receipt.intervention_id == "f6.switch-rule"
                    && (receipt.outcome_id == "switch.north-gate-open"
                        || receipt.outcome_id == "switch.east-gate-open")
            })
            .count(),
    )
    .map_err(|_| F6FreshScoreError::ActionCountOverflow)?;

    let terminal_success = verified_episode.replay_report().final_status == TerminalStatus::Success
        && verified_episode.replay_report().final_observation.position == task.goal;
    let terminal_loss = if terminal_success { 0.0 } else { 1.0 };
    let action_regret = if terminal_success {
        Some(
            actual_action_count
                .checked_sub(optimal_action_count)
                .ok_or(F6FreshScoreError::InvalidOptimalPlan)?,
        )
    } else {
        None
    };
    let unnecessary_switch_attempts = if terminal_success {
        Some(
            actual_switch_attempts
                .checked_sub(optimal_switch_interventions)
                .ok_or(F6FreshScoreError::InvalidOptimalPlan)?,
        )
    } else {
        None
    };
    let action_efficiency = if terminal_success && actual_action_count > 0 {
        Some(f64::from(optimal_action_count) / f64::from(actual_action_count))
    } else {
        None
    };
    let cost_units_used = verified_episode
        .initial_progress()
        .remaining_cost_units
        .checked_sub(verified_episode.final_progress().remaining_cost_units)
        .ok_or(F6FreshScoreError::ResourceAccountingMismatch)?;
    if cost_units_used != u64::from(actual_action_count) {
        return Err(F6FreshScoreError::ResourceAccountingMismatch);
    }

    Ok(F6FreshTaskScore {
        item_id: task.item_id.clone(),
        challenge_manifest_digest: audited_batch.manifest().manifest_digest,
        public_packet_digest: audited_batch.public_packet().packet_digest,
        final_event_hash: verified_episode.replay_report().final_event_hash,
        episode_id: verified_episode.final_progress().episode_id.clone(),
        terminal_status: verified_episode.replay_report().final_status,
        terminal_success,
        terminal_loss,
        actual_action_count,
        optimal_action_count,
        action_regret,
        optimal_plan_followed,
        actual_switch_attempts,
        actual_switch_interventions,
        optimal_switch_interventions,
        unnecessary_switch_attempts,
        cost_units_used,
        action_efficiency,
    })
}

fn action_id(action: HiddenAction) -> &'static str {
    use symthaea_gamebench::Action;

    match action {
        HiddenAction::UseSwitch => "f6.use-switch",
        HiddenAction::Move(Action::North) => "f6.move.north",
        HiddenAction::Move(Action::East) => "f6.move.east",
        HiddenAction::Move(Action::South) => "f6.move.south",
        HiddenAction::Move(Action::West) => "f6.move.west",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        fresh_challenges::{
            generate_f6_fresh_challenges, verify_and_audit_f6_fresh_challenge_batch,
            F6FreshChallengeConfig, F6AuditedFreshChallengeBatch,
        },
        verify_replay_and_apply_f6_transition_bridge, F6AuthenticatedEvent,
        F6ReceiptExecutor, F6VerificationContext, SwitchEffect,
    };
    use ed25519_dalek::SigningKey;
    use symthaea_gamebench::{Action, HiddenMechanicsGame};

    fn seed(byte: u8) -> [u8; 32] {
        [byte; 32]
    }

    fn task_and_audited_batch() -> (F6AuditedFreshChallengeBatch, F6PublicTask, SwitchEffect) {
        let config = F6FreshChallengeConfig {
            batch_id: "fresh-score-fixture".to_owned(),
            generator_source_revision: "a".repeat(40),
            task_count: 1,
            minimum_action_budget: 5,
            maximum_action_budget: 5,
        };
        let batch = generate_f6_fresh_challenges(&config, seed(0x51))
            .expect("fresh F6 task");
        let audited = verify_and_audit_f6_fresh_challenge_batch(&config, &batch)
            .expect("regeneration-audited challenge batch");
        let item_id = batch.public_packet.tasks[0].item_id.clone();
        let task = audited.task(&item_id).expect("audited public task").clone();
        let effect = audited
            .truth(&item_id)
            .expect("audited sealed truth")
            .selected_hidden_effect;
        (audited, task, effect)
    }

    fn executor(effect: SwitchEffect, episode_id: &str, maximum_actions: u32) -> F6ReceiptExecutor {
        let game = HiddenMechanicsGame::new(effect, maximum_actions).expect("valid game");
        F6ReceiptExecutor::new(
            game,
            SigningKey::from_bytes(&[0x73; 32]),
            "5924882e4fc6fc8fd2415396af51676ea9a5591a",
            "score-run",
            episode_id,
        )
        .expect("executor")
    }

    fn context(events: &[F6AuthenticatedEvent], task: &F6PublicTask) -> F6VerificationContext {
        let first = events.first().expect("events");
        let last = events.last().expect("events");
        F6VerificationContext {
            expected_run_id: first.run_id.clone(),
            expected_episode_id: task.item_id.clone(),
            expected_environment_source_revision: first.environment_source_revision.clone(),
            expected_initial_observation_digest: task.initial_observation_digest_hex(),
            expected_event_count: Some(events.len()),
            expected_final_event_hash: Some(last.event_hash),
        }
    }

    fn apply(
        events: &[F6AuthenticatedEvent],
        executor: &F6ReceiptExecutor,
        task: &F6PublicTask,
        effect: SwitchEffect,
    ) -> F6BridgeApplicationReport {
        verify_replay_and_apply_f6_transition_bridge(
            events,
            &executor.verifying_key(),
            &context(events, task),
            effect,
            task.maximum_actions,
            u64::from(task.maximum_actions),
        )
        .expect("verified and bridge-applied event stream")
    }

    fn optimal_route(
        executor: &mut F6ReceiptExecutor,
    ) -> Vec<F6AuthenticatedEvent> {
        vec![
            executor
                .step("switch", HiddenAction::UseSwitch)
                .expect("switch"),
            executor
                .step("north", HiddenAction::Move(Action::North))
                .expect("north"),
            executor
                .step("east", HiddenAction::Move(Action::East))
                .expect("east"),
        ]
    }

    #[test]
    fn optimal_success_receives_zero_action_regret_and_full_efficiency() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = match effect {
            SwitchEffect::OpenNorthGate => optimal_route(&mut executor),
            SwitchEffect::OpenEastGate => vec![
                executor
                    .step("switch", HiddenAction::UseSwitch)
                    .expect("switch"),
                executor
                    .step("east", HiddenAction::Move(Action::East))
                    .expect("east"),
                executor
                    .step("north", HiddenAction::Move(Action::North))
                    .expect("north"),
            ],
        };
        let report = apply(&events, &executor, &task, effect);
        let score = evaluate_f6_fresh_task(&audited, &task.item_id, &report).expect("score");

        assert!(score.terminal_success);
        assert_eq!(score.terminal_loss, 0.0);
        assert_eq!(score.action_regret, Some(0));
        assert!(score.optimal_plan_followed);
        assert_eq!(score.action_efficiency, Some(1.0));
        assert_eq!(score.cost_units_used, 3);
        assert_ne!(score.challenge_manifest_digest, [0; 32]);
        assert_ne!(score.public_packet_digest, [0; 32]);
        assert_ne!(score.final_event_hash, [0; 32]);
        assert_eq!(score.actual_switch_attempts, 1);
        assert_eq!(score.actual_switch_interventions, 1);
        assert_eq!(score.unnecessary_switch_attempts, Some(0));
    }

    #[test]
    fn successful_but_blocked_detour_has_positive_action_regret() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let mut events = vec![executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch")];
        events.push(
            executor
                .step("detour", HiddenAction::Move(Action::South))
                .expect("blocked detour"),
        );
        match effect {
            SwitchEffect::OpenNorthGate => {
                events.push(executor.step("north", HiddenAction::Move(Action::North)).expect("north"));
                events.push(executor.step("east", HiddenAction::Move(Action::East)).expect("east"));
            }
            SwitchEffect::OpenEastGate => {
                events.push(executor.step("east", HiddenAction::Move(Action::East)).expect("east"));
                events.push(executor.step("north", HiddenAction::Move(Action::North)).expect("north"));
            }
        }
        let report = apply(&events, &executor, &task, effect);
        let score = evaluate_f6_fresh_task(&audited, &task.item_id, &report).expect("score");

        assert!(score.terminal_success);
        assert_eq!(score.action_regret, Some(1));
        assert!(!score.optimal_plan_followed);
        assert_eq!(score.action_efficiency, Some(0.75));
        assert_eq!(score.cost_units_used, 4);
    }

    #[test]
    fn unavailable_second_switch_counts_as_a_wasted_attempt_not_a_second_intervention() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let mut events = vec![
            executor
                .step("switch-1", HiddenAction::UseSwitch)
                .expect("first switch"),
            executor
                .step("switch-2", HiddenAction::UseSwitch)
                .expect("second switch is a paid unavailable attempt"),
        ];
        match effect {
            SwitchEffect::OpenNorthGate => {
                events.push(executor.step("north", HiddenAction::Move(Action::North)).expect("north"));
                events.push(executor.step("east", HiddenAction::Move(Action::East)).expect("east"));
            }
            SwitchEffect::OpenEastGate => {
                events.push(executor.step("east", HiddenAction::Move(Action::East)).expect("east"));
                events.push(executor.step("north", HiddenAction::Move(Action::North)).expect("north"));
            }
        }
        let report = apply(&events, &executor, &task, effect);
        let score = evaluate_f6_fresh_task(&audited, &task.item_id, &report).expect("score");

        assert!(score.terminal_success);
        assert_eq!(score.actual_switch_attempts, 2);
        assert_eq!(score.actual_switch_interventions, 1);
        assert_eq!(score.optimal_switch_interventions, 1);
        assert_eq!(score.unnecessary_switch_attempts, Some(1));
        assert_eq!(score.action_regret, Some(1));
    }

    #[test]
    fn unsuccessful_episode_keeps_action_regret_undefined() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = vec![
            executor
                .step("switch", HiddenAction::UseSwitch)
                .expect("switch"),
            executor
                .step("south", HiddenAction::Move(Action::South))
                .expect("blocked south"),
        ];
        let report = apply(&events, &executor, &task, effect);
        let score = evaluate_f6_fresh_task(&audited, &task.item_id, &report).expect("score");

        assert!(!score.terminal_success);
        assert_eq!(score.terminal_loss, 1.0);
        assert_eq!(score.action_regret, None);
        assert_eq!(score.action_efficiency, None);
    }

    #[test]
    fn scorer_rejects_unknown_item_and_initial_state_splicing() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = optimal_route_for_effect(&mut executor, effect);
        let report = apply(&events, &executor, &task, effect);

        assert_eq!(
            evaluate_f6_fresh_task(&audited, "other-item", &report),
            Err(F6FreshScoreError::UnknownItem("other-item".to_owned()))
        );

        let other_task_id = "different-episode";
        assert_eq!(
            evaluate_f6_fresh_task(&audited, other_task_id, &report),
            Err(F6FreshScoreError::UnknownItem(other_task_id.to_owned()))
        );
    }

    fn optimal_route_for_effect(
        executor: &mut F6ReceiptExecutor,
        effect: SwitchEffect,
    ) -> Vec<F6AuthenticatedEvent> {
        match effect {
            SwitchEffect::OpenNorthGate => optimal_route(executor),
            SwitchEffect::OpenEastGate => vec![
                executor
                    .step("switch", HiddenAction::UseSwitch)
                    .expect("switch"),
                executor
                    .step("east", HiddenAction::Move(Action::East))
                    .expect("east"),
                executor
                    .step("north", HiddenAction::Move(Action::North))
                    .expect("north"),
            ],
        }
    }
}
