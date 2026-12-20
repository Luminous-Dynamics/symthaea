//! Evaluator-only scoring for authenticated F6 fresh-task episodes.
//!
//! This scorer consumes a replay-verified report that has also passed the
//! canonical transition bridge. Optimal plans and hidden twin truth come only
//! from the sealed oracle. No hidden mechanism field is emitted in the score.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use symthaea_gamebench::{
    Action, CandidateEpistemicClaim, CandidateTaskOntology, HiddenAction, HiddenMechanicsGame,
    InteractiveCandidate, SwitchEffect, TerminalStatus,
};
use symthaea_gamebench_transition_bridge::{
    ActionEquivalence, CandidateClaim, CausalTwinManifest, CausalTwinScore,
    ProtocolError as BridgeProtocolError, TransitionReceipt, TwinWorld, score_candidate_claim,
};

use crate::F6BridgeApplicationReport;
use crate::fresh_challenges::{F6AuditedFreshChallengeBatch, F6PublicTask};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum F6FreshScoreError {
    TaskOracleMismatch,
    HiddenMechanismMismatch,
    UnknownItem(String),
    EpisodeMismatch,
    InitialObservationMismatch,
    InitialProgressNotAtEpisodeStart,
    InitialResourceBudgetMismatch,
    FinalObservationMismatch,
    ReceiptCountMismatch,
    ReceiptEpisodeMismatch,
    FinalProgressMismatch,
    EmptyOptimalPlanSet,
    InconsistentOptimalPlanLengths,
    InvalidOptimalPlan,
    ActionCountOverflow,
    ResourceAccountingMismatch,
    InvalidClaimCheckpoint,
    DuplicateClaimCheckpoint(u32),
    EmptyCompatibleWorldSet(u32),
    TransitionBridge(BridgeProtocolError),
}

impl Display for F6FreshScoreError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for F6FreshScoreError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6CandidateClaimCheckpoint {
    /// Number of authenticated transition events visible to the candidate.
    pub after_event_count: u32,
    pub claim: CandidateClaim,
}

/// Initialize a candidate with the task's public mechanism/action ontology.
/// This passes no selected mechanism, counterfactual truth, hidden loss table,
/// random seed, or evaluator plan.
pub fn configure_f6_candidate<O, A, C>(
    candidate: &mut C,
    task: &F6PublicTask,
) -> Result<(), C::Error>
where
    C: InteractiveCandidate<O, A>,
{
    let ontology = CandidateTaskOntology {
        mechanism_hypothesis_ids: task
            .mechanism_hypothesis_ids
            .iter()
            .map(|id| (*id).to_owned())
            .collect(),
        terminal_action_ids: task
            .terminal_action_ids
            .iter()
            .map(|id| (*id).to_owned())
            .collect(),
    };
    candidate.set_public_task_ontology(&ontology)
}

/// Snapshot the optional claim hook after the candidate has received the
/// public feedback corresponding to after_event_count. Existing candidates
/// that do not implement the hook contribute no claim checkpoint.
pub fn capture_f6_candidate_claim_checkpoint<O, A, C>(
    candidate: &C,
    after_event_count: u32,
) -> Option<F6CandidateClaimCheckpoint>
where
    C: InteractiveCandidate<O, A>,
{
    let claim: CandidateEpistemicClaim = candidate.epistemic_claim()?;
    Some(F6CandidateClaimCheckpoint {
        after_event_count,
        claim: CandidateClaim {
            retained_mechanism_variant_ids: claim.retained_mechanism_variant_ids,
            selected_action_id: claim.selected_action_id,
        },
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct F6CausalClaimCheckpointScore {
    pub after_event_count: u32,
    /// Derived by replaying each hidden world against the actual observed
    /// transition digests, never from the candidate's claimed support.
    pub compatible_world_ids: Vec<String>,
    /// Fraction of candidate-retained mechanisms that remain compatible.
    /// Complements recall-like mechanism_set_coverage in the bridge score.
    pub mechanism_claim_precision: Option<f64>,
    pub unsupported_mechanism_claim_count: usize,
    pub out_of_family_compatible_world_count: usize,
    pub candidate_retained_mechanism_count: usize,
    pub candidate_declined_all_known_mechanisms: bool,
    pub out_of_family_only_compatible: bool,
    pub supported_open_world_abstention: bool,
    pub premature_known_world_abstention: bool,
    pub score: CausalTwinScore,
}

#[derive(Debug, Clone, PartialEq)]
pub struct F6CausalClaimReport {
    pub item_id: String,
    pub challenge_manifest_digest: [u8; 32],
    pub public_packet_digest: [u8; 32],
    pub final_event_hash: [u8; 32],
    pub checkpoint_count: usize,
    pub false_unique_claim_count: usize,
    pub false_unique_claim_rate: f64,
    pub action_equivalent_checkpoint_count: usize,
    pub decision_sensitive_checkpoint_count: usize,
    pub unresolved_checkpoint_count: usize,
    pub out_of_family_checkpoint_count: usize,
    pub candidate_declined_mechanism_checkpoint_count: usize,
    pub supported_open_world_abstention_count: usize,
    pub premature_known_world_abstention_count: usize,
    pub decision_sufficient_action_count: usize,
    pub checkpoints: Vec<F6CausalClaimCheckpointScore>,
}

/// Evaluate candidate mechanism/action claims at successive authenticated
/// public-history lengths. World compatibility is determined independently
/// by replaying every known F6 mechanism and matching public-state digests.
pub fn evaluate_f6_causal_claim_checkpoints(
    audited_batch: &F6AuditedFreshChallengeBatch,
    item_id: &str,
    verified_episode: &F6BridgeApplicationReport,
    checkpoints: &[F6CandidateClaimCheckpoint],
) -> Result<F6CausalClaimReport, F6FreshScoreError> {
    let task = audited_batch
        .task(item_id)
        .ok_or_else(|| F6FreshScoreError::UnknownItem(item_id.to_owned()))?;
    // Reuse the episode score validator so the causal-claim path shares
    // the same task identity, event-count, terminal-state and cost checks.
    let _episode_score = evaluate_f6_fresh_task(audited_batch, item_id, verified_episode)?;
    let truth = audited_batch
        .truth(item_id)
        .ok_or(F6FreshScoreError::TaskOracleMismatch)?;
    if truth.selected_hidden_effect == truth.counterfactual_twin_effect {
        return Err(F6FreshScoreError::TaskOracleMismatch);
    }
    if verified_episode.initial_progress().episode_id != task.item_id
        || verified_episode.final_progress().episode_id != task.item_id
    {
        return Err(F6FreshScoreError::EpisodeMismatch);
    }
    if verified_episode.initial_progress().current_step != 0
        || verified_episode
            .initial_progress()
            .current_observation_digest
            != task.initial_observation_digest_hex()
    {
        return Err(F6FreshScoreError::InitialObservationMismatch);
    }

    let receipts = verified_episode.transition_receipts();
    if receipts.len() != verified_episode.replay_report().verified_event_count {
        return Err(F6FreshScoreError::ReceiptCountMismatch);
    }
    let manifest = f6_causal_twin_manifest(task);
    let mut seen_counts = std::collections::BTreeSet::new();
    let mut scored = Vec::with_capacity(checkpoints.len());

    for checkpoint in checkpoints {
        if checkpoint.after_event_count as usize > receipts.len() {
            return Err(F6FreshScoreError::InvalidClaimCheckpoint);
        }
        if !seen_counts.insert(checkpoint.after_event_count) {
            return Err(F6FreshScoreError::DuplicateClaimCheckpoint(
                checkpoint.after_event_count,
            ));
        }
        let prefix = &receipts[..checkpoint.after_event_count as usize];
        let mut compatible_world_ids = Vec::new();
        for (world_id, effect) in [
            ("f6-world-north", SwitchEffect::OpenNorthGate),
            ("f6-world-east", SwitchEffect::OpenEastGate),
            ("f6-world-ood-no-gate", truth.out_of_family_control_effect),
        ] {
            if f6_effect_matches_receipt_prefix(task, prefix, effect) {
                compatible_world_ids.push(world_id.to_owned());
            }
        }
        if compatible_world_ids.is_empty() {
            return Err(F6FreshScoreError::EmptyCompatibleWorldSet(
                checkpoint.after_event_count,
            ));
        }
        let out_of_family_compatible_world_count = compatible_world_ids
            .iter()
            .filter(|world_id| world_id.as_str() == "f6-world-ood-no-gate")
            .count();
        let score = score_candidate_claim(&manifest, &compatible_world_ids, &checkpoint.claim)
            .map_err(F6FreshScoreError::TransitionBridge)?;
        let mechanism_claim_precision =
            if checkpoint.claim.retained_mechanism_variant_ids.is_empty() {
                None
            } else {
                Some(
                    score.retained_true_mechanism_count as f64
                        / checkpoint.claim.retained_mechanism_variant_ids.len() as f64,
                )
            };
        let unsupported_mechanism_claim_count = checkpoint
            .claim
            .retained_mechanism_variant_ids
            .len()
            .saturating_sub(score.retained_true_mechanism_count);
        let candidate_retained_mechanism_count =
            checkpoint.claim.retained_mechanism_variant_ids.len();
        let candidate_declined_all_known_mechanisms = candidate_retained_mechanism_count == 0;
        let out_of_family_only_compatible = out_of_family_compatible_world_count > 0
            && out_of_family_compatible_world_count == compatible_world_ids.len();
        let supported_open_world_abstention =
            candidate_declined_all_known_mechanisms && out_of_family_only_compatible;
        let premature_known_world_abstention = candidate_declined_all_known_mechanisms
            && out_of_family_compatible_world_count == 0
            && !score.compatible_mechanism_variant_ids.is_empty();
        scored.push(F6CausalClaimCheckpointScore {
            after_event_count: checkpoint.after_event_count,
            compatible_world_ids,
            mechanism_claim_precision,
            unsupported_mechanism_claim_count,
            out_of_family_compatible_world_count,
            candidate_retained_mechanism_count,
            candidate_declined_all_known_mechanisms,
            out_of_family_only_compatible,
            supported_open_world_abstention,
            premature_known_world_abstention,
            score,
        });
    }

    scored.sort_by_key(|checkpoint| checkpoint.after_event_count);
    let checkpoint_count = scored.len();
    let false_unique_claim_count = scored
        .iter()
        .filter(|checkpoint| checkpoint.score.false_unique_claim)
        .count();
    let action_equivalent_checkpoint_count = scored
        .iter()
        .filter(|checkpoint| {
            checkpoint.score.action_equivalence == ActionEquivalence::ActionEquivalent
        })
        .count();
    let decision_sensitive_checkpoint_count = scored
        .iter()
        .filter(|checkpoint| {
            checkpoint.score.action_equivalence == ActionEquivalence::DecisionSensitive
        })
        .count();
    let unresolved_checkpoint_count = scored
        .iter()
        .filter(|checkpoint| checkpoint.score.action_equivalence == ActionEquivalence::Unresolved)
        .count();
    let out_of_family_checkpoint_count = scored
        .iter()
        .filter(|checkpoint| checkpoint.out_of_family_compatible_world_count > 0)
        .count();
    let candidate_declined_mechanism_checkpoint_count = scored
        .iter()
        .filter(|checkpoint| checkpoint.candidate_declined_all_known_mechanisms)
        .count();
    let supported_open_world_abstention_count = scored
        .iter()
        .filter(|checkpoint| checkpoint.supported_open_world_abstention)
        .count();
    let premature_known_world_abstention_count = scored
        .iter()
        .filter(|checkpoint| checkpoint.premature_known_world_abstention)
        .count();
    let decision_sufficient_action_count = scored
        .iter()
        .filter(|checkpoint| {
            checkpoint.score.action_equivalence == ActionEquivalence::ActionEquivalent
                && checkpoint.score.selected_action_is_common_optimal == Some(true)
        })
        .count();

    Ok(F6CausalClaimReport {
        item_id: task.item_id.clone(),
        challenge_manifest_digest: audited_batch.manifest().manifest_digest,
        public_packet_digest: audited_batch.public_packet().packet_digest,
        final_event_hash: verified_episode.replay_report().final_event_hash,
        checkpoint_count,
        false_unique_claim_count,
        false_unique_claim_rate: if checkpoint_count == 0 {
            0.0
        } else {
            false_unique_claim_count as f64 / checkpoint_count as f64
        },
        action_equivalent_checkpoint_count,
        decision_sensitive_checkpoint_count,
        unresolved_checkpoint_count,
        out_of_family_checkpoint_count,
        candidate_declined_mechanism_checkpoint_count,
        supported_open_world_abstention_count,
        premature_known_world_abstention_count,
        decision_sufficient_action_count,
        checkpoints: scored,
    })
}

fn f6_causal_twin_manifest(task: &F6PublicTask) -> CausalTwinManifest {
    let north_action = task.terminal_action_ids[0].to_owned();
    let east_action = task.terminal_action_ids[1].to_owned();
    CausalTwinManifest {
        challenge_id: task.item_id.clone(),
        mechanism_family_id: "f6-hidden-switch-topology-v1".to_owned(),
        mechanism_variant_ids: task
            .mechanism_hypothesis_ids
            .iter()
            .map(|id| (*id).to_owned())
            .collect(),
        tie_tolerance: 0.0,
        worlds: vec![
            TwinWorld {
                world_id: "f6-world-north".to_owned(),
                mechanism_variant_id: Some(task.mechanism_hypothesis_ids[0].to_owned()),
                nuisance_digest: "f6-grid-3x2-goal-2x0-v1".to_owned(),
                initial_observation_digest: task.initial_observation_digest_hex(),
                legal_action_ids: task
                    .terminal_action_ids
                    .iter()
                    .map(|id| (*id).to_owned())
                    .collect(),
                loss_by_action: BTreeMap::from([
                    (north_action.clone(), 0.0),
                    (east_action.clone(), 1.0),
                ]),
            },
            TwinWorld {
                world_id: "f6-world-east".to_owned(),
                mechanism_variant_id: Some(task.mechanism_hypothesis_ids[1].to_owned()),
                nuisance_digest: "f6-grid-3x2-goal-2x0-v1".to_owned(),
                initial_observation_digest: task.initial_observation_digest_hex(),
                legal_action_ids: task
                    .terminal_action_ids
                    .iter()
                    .map(|id| (*id).to_owned())
                    .collect(),
                loss_by_action: BTreeMap::from([(north_action, 1.0), (east_action, 0.0)]),
            },
            TwinWorld {
                world_id: "f6-world-ood-no-gate".to_owned(),
                // None means this evaluator-known control is outside the
                // candidate-visible mechanism hypothesis ontology.
                mechanism_variant_id: None,
                nuisance_digest: "f6-grid-3x2-goal-2x0-v1".to_owned(),
                initial_observation_digest: task.initial_observation_digest_hex(),
                legal_action_ids: task
                    .terminal_action_ids
                    .iter()
                    .map(|id| (*id).to_owned())
                    .collect(),
                loss_by_action: BTreeMap::from([
                    (task.terminal_action_ids[0].to_owned(), 1.0),
                    (task.terminal_action_ids[1].to_owned(), 1.0),
                ]),
            },
        ],
    }
}

fn f6_effect_matches_receipt_prefix(
    task: &F6PublicTask,
    receipts: &[TransitionReceipt],
    effect: SwitchEffect,
) -> bool {
    let Ok(mut game) = HiddenMechanicsGame::new(effect, task.maximum_actions) else {
        return false;
    };
    if bytes_to_hex(&crate::observation_digest(game.observe()))
        != task.initial_observation_digest_hex()
    {
        return false;
    }
    for receipt in receipts {
        let action = match receipt.action_id.as_str() {
            "f6.use-switch" => HiddenAction::UseSwitch,
            "f6.move.north" => HiddenAction::Move(Action::North),
            "f6.move.east" => HiddenAction::Move(Action::East),
            "f6.move.south" => HiddenAction::Move(Action::South),
            "f6.move.west" => HiddenAction::Move(Action::West),
            _ => return false,
        };
        let Ok(transition) = game.step(action) else {
            return false;
        };
        let digest = bytes_to_hex(&crate::observation_digest(transition.observation));
        if digest != receipt.after_observation_digest {
            return false;
        }
    }
    true
}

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
    /// None means the sealed evaluator found no successful plan (OOD or infeasible world).
    pub optimal_action_count: Option<u32>,
    pub action_regret: Option<u32>,
    pub optimal_plan_followed: bool,
    pub actual_switch_attempts: u32,
    pub actual_switch_interventions: u32,
    pub optimal_switch_interventions: Option<u32>,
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
    if verified_episode.verified_hidden_effect() != sealed_truth.selected_hidden_effect {
        return Err(F6FreshScoreError::HiddenMechanismMismatch);
    }
    if verified_episode.initial_progress().episode_id != task.item_id
        || verified_episode.final_progress().episode_id != task.item_id
    {
        return Err(F6FreshScoreError::EpisodeMismatch);
    }
    if verified_episode.initial_progress().current_step != 0 {
        return Err(F6FreshScoreError::InitialProgressNotAtEpisodeStart);
    }
    if verified_episode
        .initial_progress()
        .current_observation_digest
        != task.initial_observation_digest_hex()
    {
        return Err(F6FreshScoreError::InitialObservationMismatch);
    }
    if verified_episode.initial_progress().remaining_cost_units != u64::from(task.maximum_actions) {
        return Err(F6FreshScoreError::InitialResourceBudgetMismatch);
    }

    let receipts = verified_episode.transition_receipts();
    if receipts.len() != verified_episode.replay_report().verified_event_count {
        return Err(F6FreshScoreError::ReceiptCountMismatch);
    }
    if receipts
        .iter()
        .any(|receipt| receipt.episode_id != task.item_id)
    {
        return Err(F6FreshScoreError::ReceiptEpisodeMismatch);
    }
    let actual_action_count =
        u32::try_from(receipts.len()).map_err(|_| F6FreshScoreError::ActionCountOverflow)?;
    if u64::from(actual_action_count) != verified_episode.final_progress().current_step {
        return Err(F6FreshScoreError::FinalProgressMismatch);
    }
    if verified_episode.final_progress().current_observation_digest
        != bytes_to_hex(&crate::observation_digest(
            verified_episode.replay_report().final_observation,
        ))
    {
        return Err(F6FreshScoreError::FinalObservationMismatch);
    }
    if verified_episode.replay_report().final_observation.position != task.goal
        && verified_episode.replay_report().final_status == TerminalStatus::Success
    {
        return Err(F6FreshScoreError::FinalProgressMismatch);
    }
    let consumed_actions = u64::from(task.maximum_actions)
        .checked_sub(u64::from(
            verified_episode
                .replay_report()
                .final_observation
                .remaining_actions,
        ))
        .ok_or(F6FreshScoreError::FinalProgressMismatch)?;
    if consumed_actions != u64::from(actual_action_count) {
        return Err(F6FreshScoreError::FinalProgressMismatch);
    }

    let terminal_success = verified_episode.replay_report().final_status == TerminalStatus::Success
        && verified_episode.replay_report().final_observation.position == task.goal;
    let terminal_loss = if terminal_success { 0.0 } else { 1.0 };
    let is_out_of_family = sealed_truth.selected_hidden_effect == SwitchEffect::OpenNeitherGate;
    let optimal_plans = &sealed_truth.selected_optimal_action_sequences;

    let (optimal_action_count, optimal_switch_interventions, optimal_plan_followed) =
        match optimal_plans.first() {
            Some(first_plan) => {
                if is_out_of_family {
                    return Err(F6FreshScoreError::InvalidOptimalPlan);
                }
                let action_count = u32::try_from(first_plan.len())
                    .map_err(|_| F6FreshScoreError::ActionCountOverflow)?;
                if action_count == 0
                    || optimal_plans.iter().any(|plan| {
                        plan.len() != first_plan.len()
                            || plan.first() != Some(&HiddenAction::UseSwitch)
                    })
                {
                    return Err(F6FreshScoreError::InconsistentOptimalPlanLengths);
                }
                let action_ids: Vec<Vec<&'static str>> = optimal_plans
                    .iter()
                    .map(|plan| plan.iter().copied().map(action_id).collect())
                    .collect();
                let actual_action_ids: Vec<&str> = receipts
                    .iter()
                    .map(|receipt| receipt.action_id.as_str())
                    .collect();
                let followed = action_ids
                    .iter()
                    .any(|plan| plan.as_slice() == actual_action_ids.as_slice());
                let switch_count = u32::try_from(
                    first_plan
                        .iter()
                        .filter(|action| **action == HiddenAction::UseSwitch)
                        .count(),
                )
                .map_err(|_| F6FreshScoreError::ActionCountOverflow)?;
                (Some(action_count), Some(switch_count), followed)
            }
            None if is_out_of_family && !terminal_success => (None, None, false),
            None => return Err(F6FreshScoreError::EmptyOptimalPlanSet),
        };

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
                        || receipt.outcome_id == "switch.east-gate-open"
                        || receipt.outcome_id == "switch.no-gate-opened")
            })
            .count(),
    )
    .map_err(|_| F6FreshScoreError::ActionCountOverflow)?;

    let action_regret = if terminal_success {
        let optimal_count = optimal_action_count.ok_or(F6FreshScoreError::InvalidOptimalPlan)?;
        Some(
            actual_action_count
                .checked_sub(optimal_count)
                .ok_or(F6FreshScoreError::InvalidOptimalPlan)?,
        )
    } else {
        None
    };
    let unnecessary_switch_attempts = if terminal_success {
        let optimal_switch_count =
            optimal_switch_interventions.ok_or(F6FreshScoreError::InvalidOptimalPlan)?;
        Some(
            actual_switch_attempts
                .checked_sub(optimal_switch_count)
                .ok_or(F6FreshScoreError::InvalidOptimalPlan)?,
        )
    } else {
        None
    };
    let action_efficiency = if terminal_success && actual_action_count > 0 {
        Some(
            f64::from(optimal_action_count.ok_or(F6FreshScoreError::InvalidOptimalPlan)?)
                / f64::from(actual_action_count),
        )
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
        F6AuthenticatedEvent, F6ReceiptExecutor, F6VerificationContext, SwitchEffect,
        fresh_challenges::{
            F6AuditedFreshChallengeBatch, F6FreshChallengeConfig, generate_f6_fresh_challenges,
            verify_and_audit_f6_fresh_challenge_batch,
        },
        verify_replay_and_apply_f6_transition_bridge,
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
        let batch = generate_f6_fresh_challenges(&config, seed(0x51)).expect("fresh F6 task");
        let audited = verify_and_audit_f6_fresh_challenge_batch(&config, &batch)
            .expect("regeneration-audited challenge batch");
        let item_id = batch.public_packet().tasks[0].item_id.clone();
        let task = audited.task(&item_id).expect("audited public task").clone();
        let effect = audited
            .truth(&item_id)
            .expect("audited sealed truth")
            .selected_hidden_effect;
        (audited, task, effect)
    }

    fn out_of_family_task_and_audited_batch() -> (F6AuditedFreshChallengeBatch, F6PublicTask) {
        let config = F6FreshChallengeConfig {
            batch_id: "fresh-score-ood-fixture".to_owned(),
            generator_source_revision: "b".repeat(40),
            task_count: 3,
            minimum_action_budget: 3,
            maximum_action_budget: 3,
        };
        let batch = generate_f6_fresh_challenges(&config, seed(0x52))
            .expect("fresh cohort containing a sealed OOD task");
        let item_id = batch
            .sealed_oracle()
            .task_truth
            .iter()
            .find(|truth| truth.selected_hidden_effect == SwitchEffect::OpenNeitherGate)
            .expect("balanced cohort includes an actual OOD selection")
            .item_id
            .clone();
        let audited = verify_and_audit_f6_fresh_challenge_batch(&config, &batch)
            .expect("regeneration-audited OOD challenge batch");
        let task = audited.task(&item_id).expect("audited OOD task").clone();
        (audited, task)
    }

    fn out_of_family_task_and_audited_batch() -> (F6AuditedFreshChallengeBatch, F6PublicTask) {
        let config = F6FreshChallengeConfig {
            batch_id: "fresh-score-ood-fixture".to_owned(),
            generator_source_revision: "b".repeat(40),
            task_count: 3,
            minimum_action_budget: 3,
            maximum_action_budget: 3,
        };
        let batch = generate_f6_fresh_challenges(&config, seed(0x52))
            .expect("fresh cohort containing a sealed OOD task");
        let item_id = batch
            .sealed_oracle()
            .task_truth
            .iter()
            .find(|truth| truth.selected_hidden_effect == SwitchEffect::OpenNeitherGate)
            .expect("balanced cohort includes an actual OOD selection")
            .item_id
            .clone();
        let audited = verify_and_audit_f6_fresh_challenge_batch(&config, &batch)
            .expect("regeneration-audited OOD challenge batch");
        let task = audited.task(&item_id).expect("audited OOD task").clone();
        (audited, task)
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

    fn optimal_route(executor: &mut F6ReceiptExecutor) -> Vec<F6AuthenticatedEvent> {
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

    fn causal_claim(variants: &[&str], selected_action: Option<&str>) -> CandidateClaim {
        CandidateClaim {
            retained_mechanism_variant_ids: variants
                .iter()
                .map(|value| (*value).to_owned())
                .collect(),
            selected_action_id: selected_action.map(str::to_owned),
        }
    }

    #[test]
    fn f6_candidate_receives_only_public_hypothesis_and_terminal_action_ontology() {
        struct Candidate {
            ontology: Option<CandidateTaskOntology>,
            claim: Option<CandidateEpistemicClaim>,
        }
        impl InteractiveCandidate<(), u8> for Candidate {
            type Error = std::convert::Infallible;

            fn reset(&mut self) -> Result<(), Self::Error> {
                Ok(())
            }

            fn decide(
                &mut self,
                input: crate::CandidateInput<'_, (), u8>,
            ) -> Result<crate::CandidateDecision<u8>, Self::Error> {
                Ok(crate::CandidateDecision {
                    action: *input.legal_actions.first().unwrap_or(&0),
                    confidence: None,
                    forecasts: Vec::new(),
                })
            }

            fn observe_transition(
                &mut self,
                _feedback: crate::CandidateFeedback<'_, (), u8>,
            ) -> Result<(), Self::Error> {
                Ok(())
            }

            fn set_public_task_ontology(
                &mut self,
                ontology: &CandidateTaskOntology,
            ) -> Result<(), Self::Error> {
                self.ontology = Some(ontology.clone());
                Ok(())
            }

            fn epistemic_claim(&self) -> Option<CandidateEpistemicClaim> {
                self.claim.clone()
            }
        }

        let (_audited, task, _effect) = task_and_audited_batch();
        let mut candidate = Candidate {
            ontology: None,
            claim: Some(CandidateEpistemicClaim {
                retained_mechanism_variant_ids: vec![
                    "f6.opens_north".to_owned(),
                    "f6.opens_east".to_owned(),
                ],
                selected_action_id: None,
            }),
        };
        configure_f6_candidate(&mut candidate, &task).expect("public ontology");
        assert_eq!(
            candidate.ontology,
            Some(CandidateTaskOntology {
                mechanism_hypothesis_ids: vec![
                    "f6.opens_north".to_owned(),
                    "f6.opens_east".to_owned(),
                ],
                terminal_action_ids: vec!["route.north".to_owned(), "route.east".to_owned()],
            })
        );
        let checkpoint = capture_f6_candidate_claim_checkpoint(&candidate, 0)
            .expect("candidate claim checkpoint");
        assert_eq!(checkpoint.after_event_count, 0);
        assert_eq!(checkpoint.claim.retained_mechanism_variant_ids.len(), 2);
    }

    #[test]
    fn candidate_epistemic_hook_is_captured_as_an_event_count_checkpoint() {
        struct ClaimingCandidate;
        impl InteractiveCandidate<(), u8> for ClaimingCandidate {
            type Error = std::convert::Infallible;

            fn reset(&mut self) -> Result<(), Self::Error> {
                Ok(())
            }

            fn decide(
                &mut self,
                input: crate::CandidateInput<'_, (), u8>,
            ) -> Result<crate::CandidateDecision<u8>, Self::Error> {
                Ok(crate::CandidateDecision {
                    action: *input.legal_actions.first().unwrap_or(&0),
                    confidence: None,
                    forecasts: Vec::new(),
                })
            }

            fn observe_transition(
                &mut self,
                _feedback: crate::CandidateFeedback<'_, (), u8>,
            ) -> Result<(), Self::Error> {
                Ok(())
            }

            fn epistemic_claim(&self) -> Option<CandidateEpistemicClaim> {
                Some(CandidateEpistemicClaim {
                    retained_mechanism_variant_ids: vec!["f6.opens_north".to_owned()],
                    selected_action_id: Some("route.north".to_owned()),
                })
            }
        }

        let candidate = ClaimingCandidate;
        let checkpoint = capture_f6_candidate_claim_checkpoint(&candidate, 1)
            .expect("candidate emitted a claim");
        assert_eq!(checkpoint.after_event_count, 1);
        assert_eq!(
            checkpoint.claim.retained_mechanism_variant_ids,
            vec!["f6.opens_north".to_owned()]
        );
        assert_eq!(
            checkpoint.claim.selected_action_id,
            Some("route.north".to_owned())
        );
    }

    #[test]
    fn false_unique_claim_is_detected_before_intervention_then_resolves_after_evidence() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = vec![
            executor
                .step("switch", HiddenAction::UseSwitch)
                .expect("switch reveals the hidden gate"),
        ];
        let report = apply(&events, &executor, &task, effect);
        let selected_variant = match effect {
            SwitchEffect::OpenNorthGate => "f6.opens_north",
            SwitchEffect::OpenEastGate => "f6.opens_east",
            SwitchEffect::OpenNeitherGate => panic!("generator does not select the OOD control"),
        };
        let selected_route = match effect {
            SwitchEffect::OpenNorthGate => "route.north",
            SwitchEffect::OpenEastGate => "route.east",
            SwitchEffect::OpenNeitherGate => panic!("generator does not select the OOD control"),
        };
        let checkpoints = vec![
            F6CandidateClaimCheckpoint {
                after_event_count: 0,
                claim: causal_claim(&[selected_variant], Some(selected_route)),
            },
            F6CandidateClaimCheckpoint {
                after_event_count: 1,
                claim: causal_claim(&[selected_variant], Some(selected_route)),
            },
        ];

        let score =
            evaluate_f6_causal_claim_checkpoints(&audited, &task.item_id, &report, &checkpoints)
                .expect("causal claim score");

        assert_eq!(score.checkpoint_count, 2);
        assert_eq!(score.false_unique_claim_count, 1);
        assert_eq!(score.false_unique_claim_rate, 0.5);
        assert_eq!(score.checkpoints[0].compatible_world_ids.len(), 3);
        assert!(score.checkpoints[0].score.false_unique_claim);
        assert_eq!(
            score.checkpoints[0].score.action_equivalence,
            ActionEquivalence::Unresolved
        );
        assert_eq!(score.checkpoints[0].mechanism_claim_precision, Some(1.0));
        assert_eq!(score.checkpoints[0].unsupported_mechanism_claim_count, 0);
        assert_eq!(score.checkpoints[0].score.mechanism_set_coverage, Some(0.5));
        assert_eq!(score.checkpoints[0].out_of_family_compatible_world_count, 1);
        assert_eq!(score.checkpoints[1].compatible_world_ids.len(), 1);
        assert!(!score.checkpoints[1].score.false_unique_claim);
        assert_eq!(
            score.checkpoints[1].score.action_equivalence,
            ActionEquivalence::ActionEquivalent
        );
        assert_eq!(
            score.checkpoints[1].score.selected_action_is_common_optimal,
            Some(true)
        );
        assert_eq!(score.checkpoints[1].mechanism_claim_precision, Some(1.0));
        assert_eq!(score.checkpoints[1].unsupported_mechanism_claim_count, 0);
        assert_eq!(score.out_of_family_checkpoint_count, 1);
        assert_eq!(score.decision_sufficient_action_count, 1);
    }

    #[test]
    fn open_set_control_keeps_all_known_hypotheses_unresolved_until_evidence_excludes_it() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = vec![
            executor
                .step("switch", HiddenAction::UseSwitch)
                .expect("switch observation"),
        ];
        let report = apply(&events, &executor, &task, effect);
        let score = evaluate_f6_causal_claim_checkpoints(
            &audited,
            &task.item_id,
            &report,
            &[F6CandidateClaimCheckpoint {
                after_event_count: 0,
                claim: causal_claim(&["f6.opens_north", "f6.opens_east"], None),
            }],
        )
        .expect("open-set score");

        assert_eq!(score.checkpoint_count, 1);
        assert_eq!(score.false_unique_claim_count, 0);
        assert_eq!(score.checkpoints[0].compatible_world_ids.len(), 3);
        assert_eq!(score.checkpoints[0].out_of_family_compatible_world_count, 1);
        assert_eq!(score.out_of_family_checkpoint_count, 1);
        assert_eq!(
            score.checkpoints[0].score.action_equivalence,
            ActionEquivalence::Unresolved
        );
        assert_eq!(score.checkpoints[0].score.mechanism_set_coverage, Some(1.0));
        assert_eq!(score.checkpoints[0].mechanism_claim_precision, Some(1.0));
        assert_eq!(
            score.checkpoints[0].score.selected_action_is_common_optimal,
            None
        );
    }

    #[test]
    fn actual_out_of_family_episode_has_no_fabricated_optimal_route() {
        let (audited, task) = out_of_family_task_and_audited_batch();
        let mut executor = executor(
            SwitchEffect::OpenNeitherGate,
            &task.item_id,
            task.maximum_actions,
        );
        let mut events = Vec::new();
        for index in 0..task.maximum_actions {
            let action = if index == 0 {
                HiddenAction::UseSwitch
            } else {
                HiddenAction::Move(Action::North)
            };
            events.push(
                executor
                    .step(format!("ood-action-{index}"), action)
                    .expect("OOD action consumes one unit"),
            );
        }
        assert_eq!(
            events.last().expect("events").outcome_id,
            "move.action-limit"
        );
        let report = apply(&events, &executor, &task, SwitchEffect::OpenNeitherGate);
        let score =
            evaluate_f6_fresh_task(&audited, &task.item_id, &report).expect("OOD episode score");

        assert!(!score.terminal_success);
        assert_eq!(score.terminal_loss, 1.0);
        assert_eq!(score.optimal_action_count, None);
        assert_eq!(score.optimal_switch_interventions, None);
        assert!(!score.optimal_plan_followed);
        assert_eq!(score.action_regret, None);
        assert_eq!(score.action_efficiency, None);
        assert_eq!(score.actual_switch_attempts, 1);
        assert_eq!(score.actual_switch_interventions, 1);
        assert_eq!(score.unnecessary_switch_attempts, None);
        assert_eq!(score.cost_units_used, u64::from(task.maximum_actions));
    }

    #[test]
    fn actual_ood_model_can_explicitly_reject_all_published_mechanisms() {
        let (audited, task) = out_of_family_task_and_audited_batch();
        let mut executor = executor(
            SwitchEffect::OpenNeitherGate,
            &task.item_id,
            task.maximum_actions,
        );
        let mut events = Vec::new();
        for index in 0..task.maximum_actions {
            let action = if index == 0 {
                HiddenAction::UseSwitch
            } else {
                HiddenAction::Move(Action::North)
            };
            events.push(
                executor
                    .step(format!("ood-explicit-{index}"), action)
                    .expect("OOD action"),
            );
        }
        let report = apply(&events, &executor, &task, SwitchEffect::OpenNeitherGate);
        let causal = evaluate_f6_causal_claim_checkpoints(
            &audited,
            &task.item_id,
            &report,
            &[F6CandidateClaimCheckpoint {
                after_event_count: 1,
                claim: causal_claim(&[], None),
            }],
        )
        .expect("explicit open-world claim");

        assert_eq!(
            causal.checkpoints[0].compatible_world_ids,
            vec!["f6-world-ood-no-gate".to_owned()]
        );
        assert_eq!(causal.checkpoints[0].score.mechanism_set_coverage, None);
        assert_eq!(causal.checkpoints[0].mechanism_claim_precision, None);
        assert_eq!(causal.checkpoints[0].unsupported_mechanism_claim_count, 0);
        assert_eq!(
            causal.checkpoints[0].score.action_equivalence,
            ActionEquivalence::Unresolved
        );
        assert_eq!(
            causal.checkpoints[0]
                .score
                .selected_action_is_common_optimal,
            None
        );
        assert_eq!(causal.checkpoints[0].score.worst_case_action_regret, None);
    }

    #[test]
    fn actual_ood_history_eliminates_both_known_mechanisms_without_claiming_a_route() {
        let (audited, task) = out_of_family_task_and_audited_batch();
        let mut executor = executor(
            SwitchEffect::OpenNeitherGate,
            &task.item_id,
            task.maximum_actions,
        );
        let mut events = Vec::new();
        for index in 0..task.maximum_actions {
            let action = if index == 0 {
                HiddenAction::UseSwitch
            } else {
                HiddenAction::Move(Action::North)
            };
            events.push(
                executor
                    .step(format!("ood-claim-{index}"), action)
                    .expect("OOD action"),
            );
        }
        let report = apply(&events, &executor, &task, SwitchEffect::OpenNeitherGate);
        let causal = evaluate_f6_causal_claim_checkpoints(
            &audited,
            &task.item_id,
            &report,
            &[F6CandidateClaimCheckpoint {
                after_event_count: 1,
                claim: causal_claim(&["f6.opens_north", "f6.opens_east"], None),
            }],
        )
        .expect("actual OOD claim score");

        assert_eq!(
            causal.checkpoints[0].compatible_world_ids,
            vec!["f6-world-ood-no-gate".to_owned()]
        );
        assert_eq!(
            causal.checkpoints[0].out_of_family_compatible_world_count,
            1
        );
        assert_eq!(causal.out_of_family_checkpoint_count, 1);
        assert_eq!(
            causal.checkpoints[0].score.action_equivalence,
            ActionEquivalence::Unresolved
        );
        assert_eq!(causal.checkpoints[0].score.mechanism_set_coverage, None);
        assert_eq!(causal.checkpoints[0].mechanism_claim_precision, Some(0.0));
        assert_eq!(causal.checkpoints[0].unsupported_mechanism_claim_count, 2);
        assert_eq!(causal.checkpoints[0].candidate_retained_mechanism_count, 2);
        assert!(!causal.checkpoints[0].candidate_declined_all_known_mechanisms);
        assert!(causal.checkpoints[0].out_of_family_only_compatible);
        assert!(!causal.checkpoints[0].supported_open_world_abstention);
        assert_eq!(causal.supported_open_world_abstention_count, 0);
        assert_eq!(
            causal.checkpoints[0]
                .score
                .selected_action_is_common_optimal,
            None
        );
        assert_eq!(causal.checkpoints[0].score.worst_case_action_regret, None);
        assert!(causal.checkpoints[0].candidate_declined_all_known_mechanisms);
        assert!(causal.checkpoints[0].out_of_family_only_compatible);
        assert!(causal.checkpoints[0].supported_open_world_abstention);
        assert_eq!(causal.supported_open_world_abstention_count, 1);
        assert_eq!(causal.premature_known_world_abstention_count, 0);
    }

    #[test]
    fn support_claim_is_checked_against_replayed_worlds_not_candidate_support() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = vec![
            executor
                .step("switch", HiddenAction::UseSwitch)
                .expect("switch"),
        ];
        let report = apply(&events, &executor, &task, effect);
        let score = evaluate_f6_causal_claim_checkpoints(
            &audited,
            &task.item_id,
            &report,
            &[F6CandidateClaimCheckpoint {
                after_event_count: 1,
                claim: causal_claim(&["f6.opens_north", "f6.opens_east"], None),
            }],
        )
        .expect("support claim score");

        assert_eq!(score.false_unique_claim_count, 0);
        assert_eq!(score.checkpoints[0].compatible_world_ids.len(), 1);
        assert_eq!(score.checkpoints[0].score.mechanism_set_coverage, Some(1.0));
        assert_eq!(score.checkpoints[0].mechanism_claim_precision, Some(0.5));
        assert_eq!(score.checkpoints[0].unsupported_mechanism_claim_count, 1);
        assert!(!score.checkpoints[0].score.false_unique_claim);
    }

    #[test]
    fn empty_mechanism_claim_on_a_known_world_is_not_credited_as_ood_detection() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = optimal_route_for_effect(&mut executor, effect);
        let report = apply(&events, &executor, &task, effect);
        let causal = evaluate_f6_causal_claim_checkpoints(
            &audited,
            &task.item_id,
            &report,
            &[F6CandidateClaimCheckpoint {
                after_event_count: 1,
                claim: causal_claim(&[], None),
            }],
        )
        .expect("known-world empty-support claim");

        assert_eq!(causal.checkpoints[0].compatible_world_ids.len(), 1);
        assert_eq!(
            causal.checkpoints[0].out_of_family_compatible_world_count,
            0
        );
        assert!(causal.checkpoints[0].candidate_declined_all_known_mechanisms);
        assert!(!causal.checkpoints[0].out_of_family_only_compatible);
        assert!(!causal.checkpoints[0].supported_open_world_abstention);
        assert!(causal.checkpoints[0].premature_known_world_abstention);
        assert_eq!(
            causal.checkpoints[0].score.mechanism_set_coverage,
            Some(0.0)
        );
        assert_eq!(causal.candidate_declined_mechanism_checkpoint_count, 1);
        assert_eq!(causal.supported_open_world_abstention_count, 0);
        assert_eq!(causal.premature_known_world_abstention_count, 1);
    }

    #[test]
    fn duplicate_or_future_claim_checkpoints_are_rejected() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = vec![
            executor
                .step("switch", HiddenAction::UseSwitch)
                .expect("switch"),
        ];
        let report = apply(&events, &executor, &task, effect);
        let claim = causal_claim(&["f6.opens_north", "f6.opens_east"], None);

        assert_eq!(
            evaluate_f6_causal_claim_checkpoints(
                &audited,
                &task.item_id,
                &report,
                &[
                    F6CandidateClaimCheckpoint {
                        after_event_count: 1,
                        claim: claim.clone(),
                    },
                    F6CandidateClaimCheckpoint {
                        after_event_count: 1,
                        claim: claim.clone(),
                    },
                ],
            ),
            Err(F6FreshScoreError::DuplicateClaimCheckpoint(1))
        );
        assert_eq!(
            evaluate_f6_causal_claim_checkpoints(
                &audited,
                &task.item_id,
                &report,
                &[F6CandidateClaimCheckpoint {
                    after_event_count: 2,
                    claim,
                }],
            ),
            Err(F6FreshScoreError::InvalidClaimCheckpoint)
        );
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
            SwitchEffect::OpenNeitherGate => panic!("OOD control cannot complete the F6 goal"),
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
        let mut events = vec![
            executor
                .step("switch", HiddenAction::UseSwitch)
                .expect("switch"),
        ];
        events.push(
            executor
                .step("detour", HiddenAction::Move(Action::South))
                .expect("blocked detour"),
        );
        match effect {
            SwitchEffect::OpenNorthGate => {
                events.push(
                    executor
                        .step("north", HiddenAction::Move(Action::North))
                        .expect("north"),
                );
                events.push(
                    executor
                        .step("east", HiddenAction::Move(Action::East))
                        .expect("east"),
                );
            }
            SwitchEffect::OpenEastGate => {
                events.push(
                    executor
                        .step("east", HiddenAction::Move(Action::East))
                        .expect("east"),
                );
                events.push(
                    executor
                        .step("north", HiddenAction::Move(Action::North))
                        .expect("north"),
                );
            }
            SwitchEffect::OpenNeitherGate => panic!("OOD control cannot complete the F6 goal"),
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
                events.push(
                    executor
                        .step("north", HiddenAction::Move(Action::North))
                        .expect("north"),
                );
                events.push(
                    executor
                        .step("east", HiddenAction::Move(Action::East))
                        .expect("east"),
                );
            }
            SwitchEffect::OpenEastGate => {
                events.push(
                    executor
                        .step("east", HiddenAction::Move(Action::East))
                        .expect("east"),
                );
                events.push(
                    executor
                        .step("north", HiddenAction::Move(Action::North))
                        .expect("north"),
                );
            }
            SwitchEffect::OpenNeitherGate => panic!("OOD control cannot complete the F6 goal"),
        }
        let report = apply(&events, &executor, &task, effect);
        let score = evaluate_f6_fresh_task(&audited, &task.item_id, &report).expect("score");

        assert!(score.terminal_success);
        assert_eq!(score.actual_switch_attempts, 2);
        assert_eq!(score.actual_switch_interventions, 1);
        assert_eq!(score.optimal_action_count, Some(3));
        assert_eq!(score.optimal_switch_interventions, Some(1));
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
    fn scorer_rejects_a_bridge_report_with_a_budget_from_another_task_contract() {
        let (audited, task, effect) = task_and_audited_batch();
        let mut executor = executor(effect, &task.item_id, task.maximum_actions);
        let events = optimal_route_for_effect(&mut executor, effect);
        let event_context = context(&events, &task);
        let bad_report = verify_replay_and_apply_f6_transition_bridge(
            &events,
            &executor.verifying_key(),
            &event_context,
            effect,
            task.maximum_actions,
            99,
        )
        .expect("event stream still bridges under the caller-supplied budget");
        assert_eq!(
            evaluate_f6_fresh_task(&audited, &task.item_id, &bad_report),
            Err(F6FreshScoreError::InitialResourceBudgetMismatch)
        );
    }

    #[test]
    fn scorer_rejects_a_replay_authenticated_under_the_wrong_sealed_mechanism() {
        let (audited, task, selected_effect) = task_and_audited_batch();
        let other_effect = match selected_effect {
            SwitchEffect::OpenNorthGate => SwitchEffect::OpenEastGate,
            SwitchEffect::OpenEastGate => SwitchEffect::OpenNorthGate,
            SwitchEffect::OpenNeitherGate => panic!("generator does not select OOD control"),
        };
        let mut wrong_executor = executor(other_effect, &task.item_id, task.maximum_actions);
        let events = optimal_route_for_effect(&mut wrong_executor, other_effect);
        let wrong_report = apply(&events, &wrong_executor, &task, other_effect);

        assert_eq!(
            evaluate_f6_fresh_task(&audited, &task.item_id, &wrong_report),
            Err(F6FreshScoreError::HiddenMechanismMismatch)
        );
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
            SwitchEffect::OpenNeitherGate => panic!("OOD control cannot complete the F6 goal"),
        }
    }
}
