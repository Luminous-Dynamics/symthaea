//! Direct execution bridge from GameBench's observation-only candidate API
//! to authenticated F6 transitions. The candidate never receives the game,
//! hidden switch effect, seed, signing key, or evaluator oracle.

use symthaea_gamebench::{
    Action, CandidateDecision, CandidateEpistemicClaim, CandidateFeedback, CandidateInput,
    CandidateTaskOntology, HiddenAction, HiddenMechanicsObservation, InteractiveCandidate,
    TerminalStatus, validate_decision,
};

use crate::fresh_challenges::F6PublicTask;
use crate::fresh_scoring::F6CandidateClaimCheckpoint;
use crate::{F6AuthenticatedEvent, F6ReceiptExecutor, F6VerificationContext};

const LEGAL_ACTIONS: [HiddenAction; 5] = [
    HiddenAction::UseSwitch,
    HiddenAction::Move(Action::North),
    HiddenAction::Move(Action::East),
    HiddenAction::Move(Action::South),
    HiddenAction::Move(Action::West),
];

/// Evaluator-supplied run identity loaded from the trusted run manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6InteractiveRunIdentity {
    pub run_id: String,
    pub environment_source_revision: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum F6InteractiveCandidateStatus {
    Completed,
    InvalidRunIdentity,
    InitialObservationMismatch,
    ResetFailed(String),
    OntologyFailed(String),
    DecisionFailed(String),
    InvalidDecision(String),
    FeedbackFailed(String),
    ReceiptFailed(String),
    DecisionCountOverflow,
}

#[derive(Debug, Clone, PartialEq)]
pub struct F6CandidateDecisionRecord {
    pub episode_step: u32,
    pub decision: CandidateDecision<HiddenAction>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct F6InteractiveCandidateTrace {
    pub episode_id: String,
    pub initial_observation: HiddenMechanicsObservation,
    pub final_observation: HiddenMechanicsObservation,
    pub final_status: Option<TerminalStatus>,
    pub decisions: Vec<F6CandidateDecisionRecord>,
    pub events: Vec<F6AuthenticatedEvent>,
    pub claim_checkpoints: Vec<F6CandidateClaimCheckpoint>,
    pub status: F6InteractiveCandidateStatus,
    pub verifying_key_bytes: [u8; 32],
    pub verification_context: Option<F6VerificationContext>,
}

/// Run a real typed candidate against the evaluator-owned F6 receipt executor.
/// Only observation, offered actions, remaining budget, and public ontology cross
/// the boundary. A transition is signed only after decision validation passes.
pub fn run_f6_interactive_candidate<C>(
    candidate: &mut C,
    mut executor: F6ReceiptExecutor,
    task: &F6PublicTask,
    run_identity: &F6InteractiveRunIdentity,
) -> F6InteractiveCandidateTrace
where
    C: InteractiveCandidate<HiddenMechanicsObservation, HiddenAction>,
{
    let initial = executor.observe();
    let mut trace = F6InteractiveCandidateTrace {
        episode_id: task.item_id.clone(),
        initial_observation: initial,
        final_observation: initial,
        final_status: None,
        decisions: Vec::new(),
        events: Vec::new(),
        claim_checkpoints: Vec::new(),
        status: F6InteractiveCandidateStatus::Completed,
        verifying_key_bytes: executor.verifying_key().to_bytes(),
        verification_context: None,
    };

    if run_identity.run_id.trim().is_empty()
        || run_identity.environment_source_revision.trim().is_empty()
    {
        trace.status = F6InteractiveCandidateStatus::InvalidRunIdentity;
        return finalize(trace, task, run_identity);
    }

    if initial != task.initial_observation || initial.remaining_actions != task.maximum_actions {
        trace.status = F6InteractiveCandidateStatus::InitialObservationMismatch;
        return finalize(trace, task, run_identity);
    }
    if let Err(error) = candidate.reset() {
        trace.status = F6InteractiveCandidateStatus::ResetFailed(error.to_string());
        return finalize(trace, task, run_identity);
    }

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
    if let Err(error) = candidate.set_public_task_ontology(&ontology) {
        trace.status = F6InteractiveCandidateStatus::OntologyFailed(error.to_string());
        return finalize(trace, task, run_identity);
    }

    let mut observation = initial;
    while observation.remaining_actions > 0 {
        let episode_step = task.maximum_actions - observation.remaining_actions;
        let decision = match candidate.decide(CandidateInput {
            observation: &observation,
            legal_actions: &LEGAL_ACTIONS,
            remaining_actions: observation.remaining_actions,
            episode_step,
        }) {
            Ok(decision) => decision,
            Err(error) => {
                trace.status = F6InteractiveCandidateStatus::DecisionFailed(error.to_string());
                break;
            }
        };

        if let Err(error) = validate_decision(&decision, &LEGAL_ACTIONS) {
            trace.decisions.push(F6CandidateDecisionRecord {
                episode_step,
                decision,
            });
            trace.status = F6InteractiveCandidateStatus::InvalidDecision(error.to_string());
            break;
        }
        let action = decision.action;
        trace.decisions.push(F6CandidateDecisionRecord {
            episode_step,
            decision,
        });

        let invocation_id = format!("{}-candidate-{episode_step:04}", task.item_id);
        let event = match executor.step(invocation_id, action) {
            Ok(event) => event,
            Err(error) => {
                trace.status = F6InteractiveCandidateStatus::ReceiptFailed(error.to_string());
                break;
            }
        };
        let next_observation = event.after_observation;
        let next_status = event.terminal_status;
        trace.events.push(event);

        if let Err(error) = candidate.observe_transition(CandidateFeedback {
            previous_observation: &observation,
            action: &action,
            next_observation: &next_observation,
        }) {
            trace.status = F6InteractiveCandidateStatus::FeedbackFailed(error.to_string());
            trace.final_observation = next_observation;
            trace.final_status = Some(next_status);
            break;
        }

        if let Some(claim) = candidate.epistemic_claim() {
            let Ok(after_event_count) = u32::try_from(trace.events.len()) else {
                trace.status = F6InteractiveCandidateStatus::DecisionCountOverflow;
                trace.final_observation = next_observation;
                trace.final_status = Some(next_status);
                break;
            };
            trace
                .claim_checkpoints
                .push(to_checkpoint(claim, after_event_count));
        }

        observation = next_observation;
        trace.final_observation = next_observation;
        trace.final_status = Some(next_status);
        if next_status != TerminalStatus::Running {
            break;
        }
    }

    finalize(trace, task, run_identity)
}

fn to_checkpoint(
    claim: CandidateEpistemicClaim,
    after_event_count: u32,
) -> F6CandidateClaimCheckpoint {
    F6CandidateClaimCheckpoint {
        after_event_count,
        claim: symthaea_gamebench_transition_bridge::CandidateClaim {
            retained_mechanism_variant_ids: claim.retained_mechanism_variant_ids,
            selected_action_id: claim.selected_action_id,
        },
    }
}

fn finalize(
    mut trace: F6InteractiveCandidateTrace,
    task: &F6PublicTask,
    run_identity: &F6InteractiveRunIdentity,
) -> F6InteractiveCandidateTrace {
    trace.verification_context =
        trace
            .events
            .first()
            .zip(trace.events.last())
            .map(|(_, last)| F6VerificationContext {
                expected_run_id: run_identity.run_id.clone(),
                expected_episode_id: task.item_id.clone(),
                expected_environment_source_revision: run_identity.environment_source_revision.clone(),
                expected_initial_observation_digest: task.initial_observation_digest_hex(),
                expected_event_count: Some(trace.events.len()),
                expected_final_event_hash: Some(last.event_hash),
            });
    trace
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify_replay_and_apply_f6_transition_bridge;
    use ed25519_dalek::{SigningKey, VerifyingKey};
    use std::convert::Infallible;
    use symthaea_gamebench::{HiddenMechanicsGame, Position, SwitchEffect};

    #[derive(Default)]
    struct RouteCandidate {
        claim: Option<CandidateEpistemicClaim>,
        ontology: Option<CandidateTaskOntology>,
        feedback_count: usize,
    }

    impl InteractiveCandidate<HiddenMechanicsObservation, HiddenAction> for RouteCandidate {
        type Error = Infallible;

        fn reset(&mut self) -> Result<(), Self::Error> {
            self.claim = None;
            self.feedback_count = 0;
            Ok(())
        }

        fn set_public_task_ontology(
            &mut self,
            ontology: &CandidateTaskOntology,
        ) -> Result<(), Self::Error> {
            self.ontology = Some(ontology.clone());
            Ok(())
        }

        fn decide(
            &mut self,
            input: CandidateInput<'_, HiddenMechanicsObservation, HiddenAction>,
        ) -> Result<CandidateDecision<HiddenAction>, Self::Error> {
            let obs = input.observation;
            let action = if obs.switch_available {
                HiddenAction::UseSwitch
            } else if obs.north_gate_open {
                if obs.position == Position::new(1, 1) {
                    HiddenAction::Move(Action::North)
                } else {
                    HiddenAction::Move(Action::East)
                }
            } else if obs.east_gate_open {
                if obs.position == Position::new(1, 1) {
                    HiddenAction::Move(Action::East)
                } else {
                    HiddenAction::Move(Action::North)
                }
            } else {
                HiddenAction::Move(Action::North)
            };
            Ok(CandidateDecision {
                action,
                confidence: Some(0.8),
                forecasts: Vec::new(),
            })
        }

        fn observe_transition(
            &mut self,
            feedback: CandidateFeedback<'_, HiddenMechanicsObservation, HiddenAction>,
        ) -> Result<(), Self::Error> {
            self.feedback_count += 1;
            let (variants, action) = if feedback.next_observation.north_gate_open {
                (
                    vec!["f6.opens_north".to_owned()],
                    Some("route.north".to_owned()),
                )
            } else if feedback.next_observation.east_gate_open {
                (
                    vec!["f6.opens_east".to_owned()],
                    Some("route.east".to_owned()),
                )
            } else if !feedback.next_observation.switch_available {
                (Vec::new(), None)
            } else {
                (
                    vec!["f6.opens_north".to_owned(), "f6.opens_east".to_owned()],
                    None,
                )
            };
            self.claim = Some(CandidateEpistemicClaim {
                retained_mechanism_variant_ids: variants,
                selected_action_id: action,
            });
            Ok(())
        }

        fn epistemic_claim(&self) -> Option<CandidateEpistemicClaim> {
            self.claim.clone()
        }
    }

    struct InvalidCandidate;

    impl InteractiveCandidate<HiddenMechanicsObservation, HiddenAction> for InvalidCandidate {
        type Error = Infallible;

        fn reset(&mut self) -> Result<(), Self::Error> {
            Ok(())
        }

        fn decide(
            &mut self,
            _input: CandidateInput<'_, HiddenMechanicsObservation, HiddenAction>,
        ) -> Result<CandidateDecision<HiddenAction>, Self::Error> {
            Ok(CandidateDecision {
                action: HiddenAction::Move(Action::North),
                confidence: Some(1.5),
                forecasts: Vec::new(),
            })
        }

        fn observe_transition(
            &mut self,
            _feedback: CandidateFeedback<'_, HiddenMechanicsObservation, HiddenAction>,
        ) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    fn task(maximum_actions: u32) -> F6PublicTask {
        let initial_observation =
            HiddenMechanicsGame::new(SwitchEffect::OpenNorthGate, maximum_actions)
                .expect("fixture game")
                .observe();
        F6PublicTask {
            item_id: "interactive-runner-test-task".into(),
            grid_width: 3,
            grid_height: 2,
            goal: Position::new(2, 0),
            initial_observation,
            maximum_actions,
            legal_action_ids: [
                "f6.use-switch",
                "f6.move.north",
                "f6.move.east",
                "f6.move.south",
                "f6.move.west",
            ],
            mechanism_hypothesis_ids: ["f6.opens_north", "f6.opens_east"],
            terminal_action_ids: ["route.north", "route.east"],
            payload_digest: [0; 32],
        }
    }

    fn executor(effect: SwitchEffect, task: &F6PublicTask) -> F6ReceiptExecutor {
        F6ReceiptExecutor::new(
            HiddenMechanicsGame::new(effect, task.maximum_actions).expect("game"),
            SigningKey::from_bytes(&[0x51; 32]),
            "interactive-runner-test-source-revision",
            "interactive-runner-test-run",
            task.item_id.clone(),
        )
        .expect("receipt executor")
    }

    fn run_identity() -> F6InteractiveRunIdentity {
        F6InteractiveRunIdentity {
            run_id: "interactive-runner-test-run".to_owned(),
            environment_source_revision: "interactive-runner-test-source-revision".to_owned(),
        }
    }

    #[test]
    fn typed_candidate_produces_replayable_north_route() {
        let task = task(5);
        let mut candidate = RouteCandidate::default();
        let trace = run_f6_interactive_candidate(
            &mut candidate,
            executor(SwitchEffect::OpenNorthGate, &task),
            &task,
            &run_identity(),
        );
        assert_eq!(trace.status, F6InteractiveCandidateStatus::Completed);
        assert_eq!(trace.final_status, Some(TerminalStatus::Success));
        assert_eq!(trace.events.len(), 3);
        assert_eq!(trace.decisions.len(), 3);
        assert_eq!(trace.claim_checkpoints.len(), 3);
        assert_eq!(trace.claim_checkpoints[0].after_event_count, 1);
        assert_eq!(
            trace.claim_checkpoints[0]
                .claim
                .retained_mechanism_variant_ids,
            vec!["f6.opens_north".to_owned()]
        );
        assert_eq!(candidate.feedback_count, 3);
        assert_eq!(
            candidate
                .ontology
                .as_ref()
                .map(|ontology| &ontology.terminal_action_ids),
            Some(&vec!["route.north".to_owned(), "route.east".to_owned()])
        );

        let context = trace.verification_context.as_ref().expect("context");
        let key = VerifyingKey::from_bytes(&trace.verifying_key_bytes).expect("public key");
        let report = verify_replay_and_apply_f6_transition_bridge(
            &trace.events,
            &key,
            context,
            SwitchEffect::OpenNorthGate,
            task.maximum_actions,
            u64::from(task.maximum_actions),
        )
        .expect("independent replay and bridge application");
        assert_eq!(report.replay_report().verified_event_count, 3);
    }

    #[test]
    fn typed_candidate_preserves_out_of_family_abstention() {
        let task = task(5);
        let mut candidate = RouteCandidate::default();
        let trace = run_f6_interactive_candidate(
            &mut candidate,
            executor(SwitchEffect::OpenNeitherGate, &task),
            &task,
            &run_identity(),
        );
        assert_eq!(trace.status, F6InteractiveCandidateStatus::Completed);
        assert_eq!(trace.final_status, Some(TerminalStatus::ActionLimit));
        assert_eq!(trace.events.len(), 5);
        assert!(
            trace.claim_checkpoints[0]
                .claim
                .retained_mechanism_variant_ids
                .is_empty()
        );
        assert_eq!(trace.claim_checkpoints[0].claim.selected_action_id, None);
        let context = trace.verification_context.as_ref().expect("context");
        let key = VerifyingKey::from_bytes(&trace.verifying_key_bytes).expect("public key");
        let report = verify_replay_and_apply_f6_transition_bridge(
            &trace.events,
            &key,
            context,
            SwitchEffect::OpenNeitherGate,
            task.maximum_actions,
            u64::from(task.maximum_actions),
        )
        .expect("out-of-family replay and bridge");
        assert_eq!(
            report.replay_report().final_status,
            TerminalStatus::ActionLimit
        );
    }

    #[test]
    fn invalid_candidate_is_rejected_before_execution_or_signing() {
        let task = task(5);
        let trace = run_f6_interactive_candidate(
            &mut InvalidCandidate,
            executor(SwitchEffect::OpenNorthGate, &task),
            &task,
            &run_identity(),
        );
        assert!(matches!(
            trace.status,
            F6InteractiveCandidateStatus::InvalidDecision(_)
        ));
        assert!(trace.events.is_empty());
        assert_eq!(trace.decisions.len(), 1);
        assert!(trace.verification_context.is_none());
    }
}
