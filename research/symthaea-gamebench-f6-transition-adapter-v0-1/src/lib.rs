#![forbid(unsafe_code)]

//! Typed bridge from the real GameBench F6 before/after evidence event to the
//! shared transition receipt validator. Hidden mechanism state is never read.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use symthaea_gamebench::{HiddenAction, HiddenMechanicsEvidenceEvent, HiddenMechanicsObservation};
use symthaea_gamebench_transition_bridge::{
    EnvironmentTransitionEvent, EpisodeProgress, F6ObservationSnapshot, InterventionContract,
    InterventionForecast, ProtocolError, SideEffectClass, TransitionApplication,
    f6_observation_sha256, seal_transition_event, validate_and_apply_transition,
};

pub const F6_SWITCH_INTERVENTION_ID: &str = "pull-switch";
pub const F6_SWITCH_ACTION_ID: &str = "use-switch";
pub const F6_NORTH_OUTCOME_ID: &str = "north-gate-open";
pub const F6_EAST_OUTCOME_ID: &str = "east-gate-open";
pub const F6_INTERVENTION_COST_UNITS: u64 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum F6AdapterError {
    UnsupportedContract,
    UnsupportedAction,
    InterventionNotApplied,
    SwitchPreconditionMismatch,
    UnexpectedMovement,
    InvalidActionBudget,
    DiscontinuousActionBudget,
    OutcomeNotIdentified,
    IncompleteOutcomeVocabulary,
    StepOverflow,
    Protocol(ProtocolError),
}

impl Display for F6AdapterError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedContract => {
                write!(
                    f,
                    "F6 switch receipts require canonical intervention/action IDs"
                )
            }
            Self::UnsupportedAction => {
                write!(
                    f,
                    "only an actual F6 UseSwitch evidence event is an intervention"
                )
            }
            Self::InterventionNotApplied => {
                write!(
                    f,
                    "F6 switch attempt did not satisfy intervention preconditions"
                )
            }
            Self::SwitchPreconditionMismatch => {
                write!(
                    f,
                    "F6 evidence reports an applied switch without an available switch"
                )
            }
            Self::UnexpectedMovement => {
                write!(
                    f,
                    "F6 switch intervention evidence unexpectedly reports movement"
                )
            }
            Self::InvalidActionBudget => {
                write!(
                    f,
                    "F6 action budget must be positive before the switch intervention"
                )
            }
            Self::DiscontinuousActionBudget => {
                write!(
                    f,
                    "F6 before/after action budget does not match episode progress"
                )
            }
            Self::OutcomeNotIdentified => {
                write!(f, "F6 observations do not identify exactly one opened gate")
            }
            Self::IncompleteOutcomeVocabulary => {
                write!(
                    f,
                    "F6 switch contract must declare both possible gate-opening outcomes"
                )
            }
            Self::StepOverflow => write!(f, "F6 transition step counter overflow"),
            Self::Protocol(error) => Display::fmt(error, f),
        }
    }
}

impl Error for F6AdapterError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Protocol(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ProtocolError> for F6AdapterError {
    fn from(value: ProtocolError) -> Self {
        Self::Protocol(value)
    }
}

/// Stable candidate-visible projection of the actual GameBench F6 observation.
/// This conversion does not accept or inspect HiddenMechanicsState/SwitchEffect.
pub fn f6_snapshot(observation: &HiddenMechanicsObservation) -> F6ObservationSnapshot {
    F6ObservationSnapshot {
        position_x: u64::from(observation.position.x),
        position_y: u64::from(observation.position.y),
        north_gate_open: observation.north_gate_open,
        east_gate_open: observation.east_gate_open,
        switch_available: observation.switch_available,
        remaining_actions: u64::from(observation.remaining_actions),
    }
}

pub fn f6_observation_digest(observation: &HiddenMechanicsObservation) -> String {
    f6_observation_sha256(&f6_snapshot(observation))
}

/// Convert one actual F6 step_with_evidence result into a validated transition
/// receipt. The trusted runner must still attest that the forecast was
/// appended before the action in its own append-only event log.
pub fn receipt_from_f6_evidence(
    contract: &InterventionContract,
    progress: &EpisodeProgress,
    actual_invocation_id: &str,
    forecast: &InterventionForecast,
    evidence: &HiddenMechanicsEvidenceEvent,
) -> Result<TransitionApplication, F6AdapterError> {
    if actual_invocation_id.trim().is_empty() {
        return Err(F6AdapterError::Protocol(ProtocolError::EmptyField(
            "actual_invocation_id",
        )));
    }
    if contract.intervention_id != F6_SWITCH_INTERVENTION_ID
        || contract.action_id != F6_SWITCH_ACTION_ID
        || contract.side_effect_class != SideEffectClass::WorldMutating
    {
        return Err(F6AdapterError::UnsupportedContract);
    }

    if evidence.action != HiddenAction::UseSwitch {
        return Err(F6AdapterError::UnsupportedAction);
    }
    if !evidence.intervention_applied {
        return Err(F6AdapterError::InterventionNotApplied);
    }
    if evidence.moved {
        return Err(F6AdapterError::UnexpectedMovement);
    }
    if !evidence.before.switch_available
        || evidence.after.switch_available
        || evidence.before.position != evidence.after.position
        || evidence.before.north_gate_open
        || evidence.before.east_gate_open
    {
        return Err(F6AdapterError::SwitchPreconditionMismatch);
    }
    if evidence.before.remaining_actions == 0 {
        return Err(F6AdapterError::InvalidActionBudget);
    }

    let expected_after_actions = evidence
        .before
        .remaining_actions
        .checked_sub(1)
        .ok_or(F6AdapterError::InvalidActionBudget)?;
    if evidence.after.remaining_actions != expected_after_actions
        || progress.remaining_cost_units != u64::from(evidence.before.remaining_actions)
    {
        return Err(F6AdapterError::DiscontinuousActionBudget);
    }

    let north_opened = !evidence.before.north_gate_open && evidence.after.north_gate_open;
    let east_opened = !evidence.before.east_gate_open && evidence.after.east_gate_open;
    let outcome_id = match (north_opened, east_opened) {
        (true, false) if !evidence.after.east_gate_open => F6_NORTH_OUTCOME_ID,
        (false, true) if !evidence.after.north_gate_open => F6_EAST_OUTCOME_ID,
        _ => return Err(F6AdapterError::OutcomeNotIdentified),
    };

    let allowed: BTreeSet<&str> = contract
        .allowed_outcome_ids
        .iter()
        .map(String::as_str)
        .collect();
    if allowed.len() != 2
        || !allowed.contains(F6_NORTH_OUTCOME_ID)
        || !allowed.contains(F6_EAST_OUTCOME_ID)
    {
        return Err(F6AdapterError::IncompleteOutcomeVocabulary);
    }

    let observed_at_step = progress
        .current_step
        .checked_add(1)
        .ok_or(F6AdapterError::StepOverflow)?;
    let before_observation_digest = f6_observation_digest(&evidence.before);
    let after_observation_digest = f6_observation_digest(&evidence.after);

    let event = EnvironmentTransitionEvent {
        episode_id: contract.episode_id.clone(),
        invocation_id: actual_invocation_id.into(),
        intervention_id: contract.intervention_id.clone(),
        action_id: contract.action_id.clone(),
        side_effect_class: SideEffectClass::WorldMutating,
        intervention_applied: true,
        issued_at_step: progress.current_step,
        issued_sequence: progress.next_event_sequence,
        previous_trace_digest: String::new(),
        forecast_sha256: String::new(),
        applied_at_step: progress.current_step,
        observed_at_step,
        before_observation_digest,
        after_observation_digest,
        outcome_id: outcome_id.into(),
        actual_cost_units: F6_INTERVENTION_COST_UNITS,
        environment_event_digest: String::new(),
        transition_trace_digest: String::new(),
    };

    let sealed = seal_transition_event(progress, forecast, event);
    validate_and_apply_transition(contract, progress, forecast, &sealed)
        .map_err(F6AdapterError::Protocol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use symthaea_gamebench::{
        Action, HiddenMechanicsGame, HiddenMechanicsObservation, SwitchEffect,
    };
    use symthaea_gamebench_transition_bridge::{OutcomeProbability, initial_trace_head_sha256};

    fn evidence(effect: SwitchEffect) -> HiddenMechanicsEvidenceEvent {
        let mut game = HiddenMechanicsGame::new(effect, 4).expect("F6 world");
        game.step_with_evidence(HiddenAction::UseSwitch)
            .expect("actual switch evidence")
    }

    fn contract() -> InterventionContract {
        InterventionContract {
            episode_id: "episode-f6-01".into(),
            intervention_id: F6_SWITCH_INTERVENTION_ID.into(),
            action_id: F6_SWITCH_ACTION_ID.into(),
            side_effect_class: SideEffectClass::WorldMutating,
            cost_ceiling_units: 1,
            minimum_result_delay_steps: 1,
            decision_deadline_step: 4,
            allowed_outcome_ids: vec![F6_NORTH_OUTCOME_ID.into(), F6_EAST_OUTCOME_ID.into()],
        }
    }

    fn progress(before: &HiddenMechanicsObservation) -> EpisodeProgress {
        EpisodeProgress {
            episode_id: "episode-f6-01".into(),
            current_step: 0,
            next_event_sequence: 1,
            trace_head_sha256: initial_trace_head_sha256("episode-f6-01"),
            current_observation_digest: f6_observation_digest(before),
            remaining_cost_units: u64::from(before.remaining_actions),
            consumed_invocation_ids: BTreeSet::new(),
        }
    }

    fn forecast(before: &HiddenMechanicsObservation) -> InterventionForecast {
        InterventionForecast {
            episode_id: "episode-f6-01".into(),
            invocation_id: "invocation-f6-01".into(),
            intervention_id: F6_SWITCH_INTERVENTION_ID.into(),
            action_id: F6_SWITCH_ACTION_ID.into(),
            pre_observation_digest: f6_observation_digest(before),
            emitted_at_step: 0,
            emitted_sequence: 0,
            probabilities: vec![
                OutcomeProbability {
                    outcome_id: F6_NORTH_OUTCOME_ID.into(),
                    probability: 0.7,
                },
                OutcomeProbability {
                    outcome_id: F6_EAST_OUTCOME_ID.into(),
                    probability: 0.3,
                },
            ],
        }
    }

    #[test]
    fn actual_north_switch_evidence_becomes_a_receipt() {
        let evidence = evidence(SwitchEffect::OpenNorthGate);
        let progress = progress(&evidence.before);
        let forecast = forecast(&evidence.before);
        let result = receipt_from_f6_evidence(
            &contract(),
            &progress,
            "invocation-f6-01",
            &forecast,
            &evidence,
        )
        .expect("actual north-gate transition");
        assert_eq!(result.receipt.outcome_id, F6_NORTH_OUTCOME_ID);
        assert_eq!(
            result.receipt.before_observation_digest,
            f6_observation_digest(&evidence.before)
        );
        assert_eq!(
            result.receipt.after_observation_digest,
            f6_observation_digest(&evidence.after)
        );
        assert_eq!(result.receipt.charged_cost_units, 1);
        assert_eq!(result.next_progress.current_step, 1);
        assert_eq!(result.next_progress.next_event_sequence, 2);
        assert_eq!(
            result.next_progress.remaining_cost_units,
            u64::from(evidence.after.remaining_actions)
        );
    }

    #[test]
    fn actual_east_switch_evidence_becomes_a_receipt() {
        let evidence = evidence(SwitchEffect::OpenEastGate);
        let progress = progress(&evidence.before);
        let forecast = forecast(&evidence.before);
        let result = receipt_from_f6_evidence(
            &contract(),
            &progress,
            "invocation-f6-01",
            &forecast,
            &evidence,
        )
        .expect("actual east-gate transition");
        assert_eq!(result.receipt.outcome_id, F6_EAST_OUTCOME_ID);
        assert!(evidence.after.east_gate_open);
        assert!(!evidence.after.north_gate_open);
    }

    #[test]
    fn no_op_second_switch_attempt_is_not_accepted_as_an_intervention() {
        let mut game = HiddenMechanicsGame::new(SwitchEffect::OpenNorthGate, 4).expect("F6 world");
        game.step_with_evidence(HiddenAction::UseSwitch)
            .expect("first applied switch");
        let no_op = game
            .step_with_evidence(HiddenAction::UseSwitch)
            .expect("second no-op switch");
        let progress = progress(&no_op.before);
        let forecast = forecast(&no_op.before);
        assert_eq!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "invocation-f6-01",
                &forecast,
                &no_op
            ),
            Err(F6AdapterError::InterventionNotApplied)
        );
    }

    #[test]
    fn movement_evidence_is_not_a_switch_intervention() {
        let mut game = HiddenMechanicsGame::new(SwitchEffect::OpenNorthGate, 4).expect("F6 world");
        game.step_with_evidence(HiddenAction::UseSwitch)
            .expect("first applied switch");
        let movement = game
            .step_with_evidence(HiddenAction::Move(Action::North))
            .expect("movement evidence");
        let progress = progress(&movement.before);
        let forecast = forecast(&movement.before);
        assert_eq!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "invocation-f6-01",
                &forecast,
                &movement
            ),
            Err(F6AdapterError::UnsupportedAction)
        );
    }

    #[test]
    fn inconsistent_gate_delta_is_rejected_even_when_intervention_flag_is_true() {
        let mut evidence = evidence(SwitchEffect::OpenNorthGate);
        evidence.after.north_gate_open = false;
        let progress = progress(&evidence.before);
        let forecast = forecast(&evidence.before);
        assert_eq!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "invocation-f6-01",
                &forecast,
                &evidence
            ),
            Err(F6AdapterError::OutcomeNotIdentified)
        );
    }

    #[test]
    fn progress_budget_must_match_actual_f6_before_observation() {
        let evidence = evidence(SwitchEffect::OpenNorthGate);
        let mut progress = progress(&evidence.before);
        progress.remaining_cost_units += 1;
        let forecast = forecast(&evidence.before);
        assert_eq!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "invocation-f6-01",
                &forecast,
                &evidence
            ),
            Err(F6AdapterError::DiscontinuousActionBudget)
        );
    }

    #[test]
    fn contract_must_declare_both_and_only_f6_outcomes() {
        let evidence = evidence(SwitchEffect::OpenNorthGate);
        let progress = progress(&evidence.before);
        let forecast = forecast(&evidence.before);

        let mut missing = contract();
        missing.allowed_outcome_ids.pop();
        assert_eq!(
            receipt_from_f6_evidence(
                &missing,
                &progress,
                "invocation-f6-01",
                &forecast,
                &evidence
            ),
            Err(F6AdapterError::IncompleteOutcomeVocabulary)
        );

        let mut extra = contract();
        extra.allowed_outcome_ids.push("unknown-outcome".into());
        assert_eq!(
            receipt_from_f6_evidence(&extra, &progress, "invocation-f6-01", &forecast, &evidence),
            Err(F6AdapterError::IncompleteOutcomeVocabulary)
        );
    }

    #[test]
    fn contract_action_and_intervention_ids_are_fixed_to_f6_semantics() {
        let evidence = evidence(SwitchEffect::OpenNorthGate);
        let progress = progress(&evidence.before);
        let forecast = forecast(&evidence.before);

        let mut wrong_action = contract();
        wrong_action.action_id = "move-north".into();
        assert_eq!(
            receipt_from_f6_evidence(
                &wrong_action,
                &progress,
                "invocation-f6-01",
                &forecast,
                &evidence
            ),
            Err(F6AdapterError::UnsupportedContract)
        );

        let mut wrong_intervention = contract();
        wrong_intervention.intervention_id = "free-scan".into();
        assert_eq!(
            receipt_from_f6_evidence(
                &wrong_intervention,
                &progress,
                "invocation-f6-01",
                &forecast,
                &evidence
            ),
            Err(F6AdapterError::UnsupportedContract)
        );
    }

    #[test]
    fn bridge_rejects_mismatched_runner_pre_state_digest() {
        let evidence = evidence(SwitchEffect::OpenNorthGate);
        let mut progress = progress(&evidence.before);
        progress.current_observation_digest = "0".repeat(64);
        let forecast = forecast(&evidence.before);
        assert!(matches!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "invocation-f6-01",
                &forecast,
                &evidence
            ),
            Err(F6AdapterError::Protocol(
                ProtocolError::PreStateMismatch { .. }
            ))
        ));
    }

    #[test]
    fn forecast_must_bind_to_the_same_actual_f6_invocation_and_state() {
        let evidence = evidence(SwitchEffect::OpenNorthGate);
        let progress = progress(&evidence.before);
        let mut wrong_invocation_forecast = forecast(&evidence.before);
        wrong_invocation_forecast.invocation_id = "different-invocation".into();
        assert!(matches!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "invocation-f6-01",
                &wrong_invocation_forecast,
                &evidence
            ),
            Err(F6AdapterError::Protocol(
                ProtocolError::ForecastInvocationMismatch { .. }
            ))
        ));

        let mut wrong_state_forecast = forecast(&evidence.before);
        wrong_state_forecast.pre_observation_digest = "1".repeat(64);
        assert!(matches!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "invocation-f6-01",
                &wrong_state_forecast,
                &evidence
            ),
            Err(F6AdapterError::Protocol(
                ProtocolError::ForecastPreStateMismatch { .. }
            ))
        ));
    }

    #[test]
    fn contract_episode_and_forecast_sequence_must_match_the_runner() {
        let evidence = evidence(SwitchEffect::OpenNorthGate);
        let progress = progress(&evidence.before);
        let original_forecast = forecast(&evidence.before);

        let mut wrong_episode = contract();
        wrong_episode.episode_id = "other-episode".into();
        assert!(matches!(
            receipt_from_f6_evidence(
                &wrong_episode,
                &progress,
                "invocation-f6-01",
                &original_forecast,
                &evidence
            ),
            Err(F6AdapterError::Protocol(
                ProtocolError::EpisodeMismatch { .. }
            ))
        ));

        let mut late_forecast = forecast(&evidence.before);
        late_forecast.emitted_sequence = progress.next_event_sequence;
        assert!(matches!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "invocation-f6-01",
                &late_forecast,
                &evidence
            ),
            Err(F6AdapterError::Protocol(
                ProtocolError::ForecastEmittedAfterInvocation { .. }
            ))
        ));
    }

    #[test]
    fn runner_invocation_id_is_required_and_binds_the_forecast() {
        let evidence = evidence(SwitchEffect::OpenNorthGate);
        let progress = progress(&evidence.before);
        let forecast = forecast(&evidence.before);
        assert_eq!(
            receipt_from_f6_evidence(&contract(), &progress, "", &forecast, &evidence),
            Err(F6AdapterError::Protocol(ProtocolError::EmptyField(
                "actual_invocation_id"
            )))
        );

        let different_forecast = {
            let mut candidate_forecast = forecast;
            candidate_forecast.invocation_id = "candidate-other-invocation".into();
            candidate_forecast
        };
        assert!(matches!(
            receipt_from_f6_evidence(
                &contract(),
                &progress,
                "runner-invocation-f6-01",
                &different_forecast,
                &evidence
            ),
            Err(F6AdapterError::Protocol(
                ProtocolError::ForecastInvocationMismatch { .. }
            ))
        ));
    }

    #[test]
    fn identical_actual_evidence_replays_to_the_same_receipt() {
        let evidence = evidence(SwitchEffect::OpenEastGate);
        let progress = progress(&evidence.before);
        let forecast = forecast(&evidence.before);
        let first = receipt_from_f6_evidence(
            &contract(),
            &progress,
            "invocation-f6-01",
            &forecast,
            &evidence,
        )
        .expect("first replay");
        let second = receipt_from_f6_evidence(
            &contract(),
            &progress,
            "invocation-f6-01",
            &forecast,
            &evidence,
        )
        .expect("second replay");
        assert_eq!(first.receipt, second.receipt);
        assert_eq!(first.next_progress, second.next_progress);
    }
}
