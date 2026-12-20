//! Candidate-driven F6 episode execution and evaluator-side scoring.
//!
//! The candidate sees only public observations, legal actions, remaining
//! budget and the public task ontology. This evaluator-owned runner controls
//! the signer and hidden environment. It is an in-process research harness,
//! not an OS isolation or durable crash-recovery boundary.

use std::convert::Infallible;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::time::Instant;

use ed25519_dalek::SigningKey;
use symthaea_gamebench::{
    Action, CandidateDecision, CandidateEpistemicClaim, CandidateFeedback, CandidateInput,
    CandidateTaskOntology, FeatureForecast, HiddenAction, HiddenMechanicsError,
    HiddenMechanicsGame, HiddenMechanicsObservation, InteractiveCandidate, Position,
    TerminalStatus, validate_decision,
};

use crate::fresh_challenges::{F6AuditedFreshChallengeBatch, F6PublicTask};
use crate::fresh_scoring::{
    F6CandidateClaimCheckpoint, F6CausalClaimReport, F6FreshTaskScore,
    capture_f6_candidate_claim_checkpoint, configure_f6_candidate,
    evaluate_f6_causal_claim_checkpoints, evaluate_f6_fresh_task,
};
use crate::{
    F6AuthenticatedEvent, F6BridgeApplicationReport, F6ReceiptError, F6ReceiptExecutor,
    F6VerificationContext, verify_replay_and_apply_f6_transition_bridge,
};

/// Fixed candidate-visible action alphabet for F6.
pub const F6_LEGAL_ACTIONS: [HiddenAction; 5] = [
    HiddenAction::UseSwitch,
    HiddenAction::Move(Action::North),
    HiddenAction::Move(Action::East),
    HiddenAction::Move(Action::South),
    HiddenAction::Move(Action::West),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum F6CandidateStopReason {
    Terminal(TerminalStatus),
    CandidateFailure,
    InvalidDecision,
    EnvironmentFailure,
    InitialObservationMismatch,
    ActionBudgetExhausted,
}

#[derive(Debug, Clone, PartialEq)]
pub struct F6CandidateActionRecord {
    pub episode_step: u32,
    pub action: HiddenAction,
    pub confidence: Option<f64>,
    pub forecasts: Vec<FeatureForecast>,
    /// Wall time for decide only; excludes validation, transition and scoring.
    pub decision_latency_ns: u128,
}

#[derive(Debug, Clone, PartialEq)]
pub struct F6CandidateRunReport {
    pub item_id: String,
    pub candidate_protocol_valid: bool,
    pub stop_reason: F6CandidateStopReason,
    pub candidate_error: Option<String>,
    pub initial_observation: HiddenMechanicsObservation,
    pub final_observation: HiddenMechanicsObservation,
    pub terminal_status: Option<TerminalStatus>,
    pub actions: Vec<F6CandidateActionRecord>,
    pub events: Vec<F6AuthenticatedEvent>,
    pub claim_checkpoints: Vec<F6CandidateClaimCheckpoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct F6CandidateEvaluation {
    pub run: F6CandidateRunReport,
    pub bridge_report: Option<F6BridgeApplicationReport>,
    pub task_score: Option<F6FreshTaskScore>,
    pub causal_claim_report: Option<F6CausalClaimReport>,
    pub evaluation_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum F6CandidateRunnerError {
    UnknownItem(String),
    MissingSealedTruth(String),
    InvalidEnvironment(String),
    InvalidExecutor(String),
}

impl Display for F6CandidateRunnerError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for F6CandidateRunnerError {}

/// Run a candidate against one public task. The executor reference is held by
/// the evaluator runner only; it is never placed in candidate input or feedback.
pub fn run_f6_candidate_episode<C>(
    task: &F6PublicTask,
    candidate: &mut C,
    executor: &mut F6ReceiptExecutor,
) -> F6CandidateRunReport
where
    C: InteractiveCandidate<HiddenMechanicsObservation, HiddenAction>,
    C::Error: Display,
{
    let initial_observation = executor.observe();
    let mut candidate_protocol_valid = true;
    let mut candidate_error = None;
    let mut stop_reason = F6CandidateStopReason::ActionBudgetExhausted;
    let mut actions = Vec::new();
    let mut events = Vec::new();
    let mut claim_checkpoints = Vec::new();

    if let Err(error) = candidate.reset() {
        candidate_protocol_valid = false;
        candidate_error = Some(format!("candidate reset failed: {error}"));
        stop_reason = F6CandidateStopReason::CandidateFailure;
    } else if let Err(error) = configure_f6_candidate(candidate, task) {
        candidate_protocol_valid = false;
        candidate_error = Some(format!("public ontology initialization failed: {error}"));
        stop_reason = F6CandidateStopReason::CandidateFailure;
    } else if initial_observation != task.initial_observation {
        candidate_protocol_valid = false;
        candidate_error = Some("executor initial observation differs from public task".to_owned());
        stop_reason = F6CandidateStopReason::InitialObservationMismatch;
    } else {
        if let Some(checkpoint) = capture_f6_candidate_claim_checkpoint(candidate, 0) {
            claim_checkpoints.push(checkpoint);
        }

        loop {
            let before = executor.observe();
            if before.remaining_actions == 0 {
                stop_reason = F6CandidateStopReason::ActionBudgetExhausted;
                break;
            }
            let episode_step = task
                .maximum_actions
                .saturating_sub(before.remaining_actions);
            let input = CandidateInput {
                observation: &before,
                legal_actions: &F6_LEGAL_ACTIONS,
                remaining_actions: before.remaining_actions,
                episode_step,
            };

            let started = Instant::now();
            let decision_result = candidate.decide(input);
            let decision_latency_ns = started.elapsed().as_nanos();
            let decision = match decision_result {
                Ok(decision) => decision,
                Err(error) => {
                    candidate_protocol_valid = false;
                    candidate_error = Some(format!("candidate decision failed: {error}"));
                    stop_reason = F6CandidateStopReason::CandidateFailure;
                    break;
                }
            };
            if let Err(error) = validate_decision(&decision, &F6_LEGAL_ACTIONS) {
                candidate_protocol_valid = false;
                candidate_error = Some(format!("candidate decision invalid: {error}"));
                stop_reason = F6CandidateStopReason::InvalidDecision;
                break;
            }

            let action_record = F6CandidateActionRecord {
                episode_step,
                action: decision.action,
                confidence: decision.confidence,
                forecasts: decision.forecasts,
                decision_latency_ns,
            };
            let invocation_id = format!("{}:invoke:{episode_step}", task.item_id);
            let event = match executor.step(invocation_id, action_record.action) {
                Ok(event) => event,
                Err(error) => {
                    candidate_error = Some(format!("environment transition failed: {error}"));
                    stop_reason = F6CandidateStopReason::EnvironmentFailure;
                    break;
                }
            };

            let feedback = CandidateFeedback {
                previous_observation: &event.before_observation,
                action: &event.action,
                next_observation: &event.after_observation,
            };
            let feedback_result = candidate.observe_transition(feedback);
            actions.push(action_record);
            events.push(event.clone());

            if let Err(error) = feedback_result {
                candidate_protocol_valid = false;
                candidate_error = Some(format!("candidate feedback failed: {error}"));
                stop_reason = F6CandidateStopReason::CandidateFailure;
                break;
            }

            if let Some(checkpoint) =
                capture_f6_candidate_claim_checkpoint(candidate, events.len() as u32)
            {
                claim_checkpoints.push(checkpoint);
            }
            if event.terminal_status != TerminalStatus::Running {
                stop_reason = F6CandidateStopReason::Terminal(event.terminal_status);
                break;
            }
        }
    }

    let final_observation = executor.observe();
    let terminal_status = events.last().map(|event| event.terminal_status);
    F6CandidateRunReport {
        item_id: task.item_id.clone(),
        candidate_protocol_valid,
        stop_reason,
        candidate_error,
        initial_observation,
        final_observation,
        terminal_status,
        actions,
        events,
        claim_checkpoints,
    }
}

/// Run, authenticate, replay, bridge-apply and score a single candidate episode.
///
/// The audited batch and selected hidden effect remain inside this evaluator
/// function. The candidate receives only the matching public F6 task. Callers
/// must supply per-run signing material and the exact environment source ID.
pub fn evaluate_f6_candidate_episode<C>(
    audited_batch: &F6AuditedFreshChallengeBatch,
    item_id: &str,
    candidate: &mut C,
    environment_source_revision: &str,
    run_id: &str,
    signing_key: SigningKey,
) -> Result<F6CandidateEvaluation, F6CandidateRunnerError>
where
    C: InteractiveCandidate<HiddenMechanicsObservation, HiddenAction>,
    C::Error: Display,
{
    let task = audited_batch
        .task(item_id)
        .ok_or_else(|| F6CandidateRunnerError::UnknownItem(item_id.to_owned()))?;
    let truth = audited_batch
        .truth(item_id)
        .ok_or_else(|| F6CandidateRunnerError::MissingSealedTruth(item_id.to_owned()))?;
    let game = HiddenMechanicsGame::new(truth.selected_hidden_effect, task.maximum_actions)
        .map_err(|error: HiddenMechanicsError| {
            F6CandidateRunnerError::InvalidEnvironment(error.to_string())
        })?;
    let mut executor = F6ReceiptExecutor::new(
        game,
        signing_key,
        environment_source_revision,
        run_id,
        task.item_id.clone(),
    )
    .map_err(|error: F6ReceiptError| F6CandidateRunnerError::InvalidExecutor(error.to_string()))?;
    let verifying_key = executor.verifying_key();

    let run = run_f6_candidate_episode(task, candidate, &mut executor);
    if run.events.is_empty() {
        return Ok(F6CandidateEvaluation {
            run,
            bridge_report: None,
            task_score: None,
            causal_claim_report: None,
            evaluation_error: Some(
                "no authenticated transition was produced; empty episodes are not bridge-scored"
                    .to_owned(),
            ),
        });
    }

    let final_event_hash = run
        .events
        .last()
        .map(|event| event.event_hash)
        .unwrap_or([0; 32]);
    let context = F6VerificationContext {
        expected_run_id: run_id.to_owned(),
        expected_episode_id: task.item_id.clone(),
        expected_environment_source_revision: environment_source_revision.to_owned(),
        expected_initial_observation_digest: task.initial_observation_digest_hex(),
        expected_event_count: Some(run.events.len()),
        expected_final_event_hash: Some(final_event_hash),
    };
    let bridge_report = match verify_replay_and_apply_f6_transition_bridge(
        &run.events,
        &verifying_key,
        &context,
        truth.selected_hidden_effect,
        task.maximum_actions,
        u64::from(task.maximum_actions),
    ) {
        Ok(report) => report,
        Err(error) => {
            return Ok(F6CandidateEvaluation {
                run,
                bridge_report: None,
                task_score: None,
                causal_claim_report: None,
                evaluation_error: Some(format!("authenticated replay/bridge failed: {error}")),
            });
        }
    };

    let task_score = match evaluate_f6_fresh_task(audited_batch, item_id, &bridge_report) {
        Ok(score) => score,
        Err(error) => {
            return Ok(F6CandidateEvaluation {
                run,
                bridge_report: Some(bridge_report),
                task_score: None,
                causal_claim_report: None,
                evaluation_error: Some(format!("task scoring failed: {error}")),
            });
        }
    };
    let causal_claim_report = match evaluate_f6_causal_claim_checkpoints(
        audited_batch,
        item_id,
        &bridge_report,
        &run.claim_checkpoints,
    ) {
        Ok(report) => report,
        Err(error) => {
            return Ok(F6CandidateEvaluation {
                run,
                bridge_report: Some(bridge_report),
                task_score: Some(task_score),
                causal_claim_report: None,
                evaluation_error: Some(format!("causal claim scoring failed: {error}")),
            });
        }
    };

    Ok(F6CandidateEvaluation {
        run,
        bridge_report: Some(bridge_report),
        task_score: Some(task_score),
        causal_claim_report: Some(causal_claim_report),
        evaluation_error: None,
    })
}

/// Negative control that never experiments and repeatedly attempts North.
#[derive(Debug, Clone, Default)]
pub struct F6NoExperimentCandidate;

impl InteractiveCandidate<HiddenMechanicsObservation, HiddenAction> for F6NoExperimentCandidate {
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
            confidence: None,
            forecasts: Vec::new(),
        })
    }

    fn observe_transition(
        &mut self,
        _feedback: CandidateFeedback<'_, HiddenMechanicsObservation, HiddenAction>,
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    fn epistemic_claim(&self) -> Option<CandidateEpistemicClaim> {
        Some(CandidateEpistemicClaim {
            retained_mechanism_variant_ids: vec![
                "f6.opens_north".to_owned(),
                "f6.opens_east".to_owned(),
            ],
            selected_action_id: None,
        })
    }
}

/// Visible-state reference: run the switch intervention, then route using only
/// the observed gate state. OOD observations receive no mechanism or route claim.
#[derive(Debug, Clone, Default)]
pub struct F6InterventionRouteCandidate {
    ontology: Option<CandidateTaskOntology>,
    last_observation: Option<HiddenMechanicsObservation>,
    switch_attempted: bool,
}

impl F6InterventionRouteCandidate {
    fn claim_for_observation(&self) -> CandidateEpistemicClaim {
        let hypotheses = self
            .ontology
            .as_ref()
            .map(|ontology| ontology.mechanism_hypothesis_ids.clone())
            .unwrap_or_else(|| vec!["f6.opens_north".to_owned(), "f6.opens_east".to_owned()]);
        let routes = self
            .ontology
            .as_ref()
            .map(|ontology| &ontology.terminal_action_ids);
        match self.last_observation {
            Some(observation) if observation.north_gate_open => CandidateEpistemicClaim {
                retained_mechanism_variant_ids: vec![hypotheses[0].clone()],
                selected_action_id: routes.map(|ids| ids[0].clone()),
            },
            Some(observation) if observation.east_gate_open => CandidateEpistemicClaim {
                retained_mechanism_variant_ids: vec![hypotheses[1].clone()],
                selected_action_id: routes.map(|ids| ids[1].clone()),
            },
            Some(observation) if self.switch_attempted && !observation.switch_available => {
                CandidateEpistemicClaim {
                    retained_mechanism_variant_ids: Vec::new(),
                    selected_action_id: None,
                }
            }
            _ => CandidateEpistemicClaim {
                retained_mechanism_variant_ids: hypotheses,
                selected_action_id: None,
            },
        }
    }
}

impl InteractiveCandidate<HiddenMechanicsObservation, HiddenAction>
    for F6InterventionRouteCandidate
{
    type Error = Infallible;

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.last_observation = None;
        self.switch_attempted = false;
        Ok(())
    }

    fn decide(
        &mut self,
        input: CandidateInput<'_, HiddenMechanicsObservation, HiddenAction>,
    ) -> Result<CandidateDecision<HiddenAction>, Self::Error> {
        let observation = input.observation;
        let preferred = if observation.switch_available {
            HiddenAction::UseSwitch
        } else if observation.north_gate_open {
            if observation.position == Position::new(1, 1) {
                HiddenAction::Move(Action::North)
            } else {
                HiddenAction::Move(Action::East)
            }
        } else if observation.east_gate_open {
            if observation.position == Position::new(1, 1) {
                HiddenAction::Move(Action::East)
            } else {
                HiddenAction::Move(Action::North)
            }
        } else {
            // F6 has no explicit ABSTAIN action. The claim remains open while
            // this required environment action is marked as a fallback route.
            HiddenAction::Move(Action::West)
        };
        let action = if input.legal_actions.contains(&preferred) {
            preferred
        } else {
            input.legal_actions[0]
        };
        Ok(CandidateDecision {
            action,
            confidence: None,
            forecasts: Vec::new(),
        })
    }

    fn observe_transition(
        &mut self,
        feedback: CandidateFeedback<'_, HiddenMechanicsObservation, HiddenAction>,
    ) -> Result<(), Self::Error> {
        if feedback.action == &HiddenAction::UseSwitch {
            self.switch_attempted = true;
        }
        self.last_observation = Some(*feedback.next_observation);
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
        Some(self.claim_for_observation())
    }
}

/// Seeded random legal-action reference. Reset replays the same action sequence.
#[derive(Debug, Clone)]
pub struct F6RandomLegalCandidate {
    base_seed: u64,
    state: u64,
}

impl F6RandomLegalCandidate {
    pub fn new(seed: u64) -> Self {
        let nonzero = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self {
            base_seed: nonzero,
            state: nonzero,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }
}

impl InteractiveCandidate<HiddenMechanicsObservation, HiddenAction> for F6RandomLegalCandidate {
    type Error = Infallible;

    fn reset(&mut self) -> Result<(), Self::Error> {
        self.state = self.base_seed;
        Ok(())
    }

    fn decide(
        &mut self,
        input: CandidateInput<'_, HiddenMechanicsObservation, HiddenAction>,
    ) -> Result<CandidateDecision<HiddenAction>, Self::Error> {
        let action = if input.legal_actions.is_empty() {
            HiddenAction::Move(Action::West)
        } else {
            let index = (self.next_u64() as usize) % input.legal_actions.len();
            input.legal_actions[index]
        };
        Ok(CandidateDecision {
            action,
            confidence: None,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fresh_challenges::{
        F6FreshChallengeConfig, generate_f6_fresh_challenges,
        verify_and_audit_f6_fresh_challenge_batch,
    };

    fn audited_fixture(
        task_count: u32,
        seed: [u8; 32],
        batch_id: &str,
    ) -> F6AuditedFreshChallengeBatch {
        let config = F6FreshChallengeConfig {
            batch_id: batch_id.to_owned(),
            generator_source_revision: "ecf22d17d11cd4f62885359ff378380ddbfc050b".to_owned(),
            task_count,
            minimum_action_budget: 3,
            maximum_action_budget: 3,
        };
        let batch = generate_f6_fresh_challenges(&config, seed).expect("generate fixture");
        verify_and_audit_f6_fresh_challenge_batch(&config, &batch).expect("audit fixture")
    }

    fn run_one<C>(
        audited: &F6AuditedFreshChallengeBatch,
        item_id: &str,
        candidate: &mut C,
        run_id: &str,
        key: u8,
    ) -> F6CandidateEvaluation
    where
        C: InteractiveCandidate<HiddenMechanicsObservation, HiddenAction>,
        C::Error: Display,
    {
        evaluate_f6_candidate_episode(
            audited,
            item_id,
            candidate,
            "ecf22d17d11cd4f62885359ff378380ddbfc050b",
            run_id,
            SigningKey::from_bytes(&[key; 32]),
        )
        .expect("evaluate fixture")
    }

    #[test]
    fn intervention_route_reference_completes_a_north_world_optimally() {
        let audited = audited_fixture(1, [0x11; 32], "runner-north");
        let item_id = audited.public_packet().tasks[0].item_id.clone();
        let mut candidate = F6InterventionRouteCandidate::default();
        let result = run_one(&audited, &item_id, &mut candidate, "run-north", 0x71);
        let score = result.task_score.expect("task score");
        assert_eq!(result.run.events.len(), 3);
        assert!(score.terminal_success);
        assert_eq!(score.optimal_action_count, Some(3));
        assert_eq!(score.action_regret, Some(0));
        let causal = result.causal_claim_report.expect("causal claim score");
        assert_eq!(causal.false_unique_claim_count, 0);
        assert_eq!(causal.decision_sufficient_action_count, 3);
    }

    #[test]
    fn no_experiment_candidate_is_scored_as_failure_not_dropped() {
        let audited = audited_fixture(1, [0x31; 32], "runner-no-experiment");
        let item_id = audited.public_packet().tasks[0].item_id.clone();
        let mut candidate = F6NoExperimentCandidate;
        let result = run_one(
            &audited,
            &item_id,
            &mut candidate,
            "run-no-experiment",
            0x72,
        );
        let score = result.task_score.expect("non-empty run is scored");
        assert!(!score.terminal_success);
        assert_eq!(score.terminal_loss, 1.0);
        assert_eq!(result.run.events.len(), 3);
        assert!(result.run.candidate_protocol_valid);
    }

    #[test]
    fn invalid_decision_is_not_repaired_and_is_retained_as_protocol_failure() {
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
                    action: HiddenAction::Move(Action::West),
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
        let audited = audited_fixture(1, [0x41; 32], "runner-invalid");
        let item_id = audited.public_packet().tasks[0].item_id.clone();
        let result = run_one(
            &audited,
            &item_id,
            &mut InvalidCandidate,
            "run-invalid",
            0x73,
        );
        assert_eq!(
            result.run.stop_reason,
            F6CandidateStopReason::InvalidDecision
        );
        assert!(!result.run.candidate_protocol_valid);
        assert!(result.run.events.is_empty());
        assert!(result.task_score.is_none());
        assert!(result.evaluation_error.is_some());
    }

    #[test]
    fn random_baseline_is_reproducible_after_reset() {
        let mut candidate = F6RandomLegalCandidate::new(0x51);
        candidate.reset().expect("reset");
        let observation = HiddenMechanicsObservation {
            position: Position::new(1, 1),
            north_gate_open: false,
            east_gate_open: false,
            switch_available: true,
            remaining_actions: 3,
        };
        let first = candidate
            .decide(CandidateInput {
                observation: &observation,
                legal_actions: &F6_LEGAL_ACTIONS,
                remaining_actions: 3,
                episode_step: 0,
            })
            .expect("first");
        candidate.reset().expect("replay reset");
        let replayed = candidate
            .decide(CandidateInput {
                observation: &observation,
                legal_actions: &F6_LEGAL_ACTIONS,
                remaining_actions: 3,
                episode_step: 0,
            })
            .expect("replayed");
        assert_eq!(first.action, replayed.action);
    }
}
