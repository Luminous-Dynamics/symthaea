//! Authenticated event capture and replay for the real GameBench F6 environment.
//!
//! This crate wraps the authoritative HiddenMechanicsGame::step transition.
//! It does not implement or duplicate the F6 simulator. The event contains only
//! candidate-visible action/observation data and never serializes SwitchEffect.
//!
//! IMPORTANT: the signing key must live in an executor process that is not
//! accessible to the candidate. Rust privacy is not process isolation.

pub mod fresh_challenges;
pub mod fresh_scoring;
pub mod interactive_runner;

pub use interactive_runner::{
    F6CandidateDecisionRecord, F6InteractiveCandidateStatus, F6InteractiveCandidateTrace,
    F6InteractiveRunIdentity, run_f6_interactive_candidate,
};

use std::collections::BTreeSet;

use symthaea_gamebench_transition_bridge::{
    EnvironmentTransitionEvent as BridgeEnvironmentTransitionEvent,
    EpisodeProgress as BridgeEpisodeProgress, InterventionContract as BridgeInterventionContract,
    ProtocolError as BridgeProtocolError, SideEffectClass as BridgeSideEffectClass,
    TransitionReceipt as BridgeTransitionReceipt, validate_and_apply_transition,
};

use blake3::Hasher;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use symthaea_gamebench::{
    HiddenAction, HiddenMechanicsGame, HiddenMechanicsObservation, HiddenMechanicsTransition,
    SwitchEffect, TerminalStatus,
};

pub const F6_EVENT_SCHEMA_VERSION: u16 = 1;
const EVENT_DOMAIN: &[u8] = b"symthaea:gamebench:f6-transition-event:v1\n";
const OBSERVATION_DOMAIN: &[u8] = b"symthaea:gamebench:f6-observation:v1\n";
const TRACE_DOMAIN: &[u8] = b"symthaea:gamebench:f6-transition-trace:v1\n";
const ZERO_HASH: [u8; 32] = [0; 32];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum F6SideEffectClass {
    WorldMutating,
}

/// One environment-produced event. All fields are committed by event_hash
/// and signed by the run-scoped executor key. Hidden mechanism truth is absent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6AuthenticatedEvent {
    pub schema_version: u16,
    pub environment_source_revision: String,
    pub run_id: String,
    pub episode_id: String,
    pub sequence: u64,
    pub invocation_id: String,
    pub action: HiddenAction,
    pub action_id: String,
    pub intervention_id: String,
    pub side_effect_class: F6SideEffectClass,
    pub issued_at_step: u32,
    pub applied_at_step: u32,
    pub observed_at_step: u32,
    pub before_observation: HiddenMechanicsObservation,
    pub after_observation: HiddenMechanicsObservation,
    pub before_observation_digest: [u8; 32],
    pub after_observation_digest: [u8; 32],
    pub transition_trace_digest: [u8; 32],
    pub outcome_id: String,
    pub moved: bool,
    pub rule_intervened: bool,
    pub terminal_status: TerminalStatus,
    pub resource_unit: String,
    pub actual_cost_units: u64,
    pub remaining_resource_before: u32,
    pub remaining_resource_after: u32,
    pub previous_event_hash: [u8; 32],
    pub event_hash: [u8; 32],
    pub signature: [u8; 64],
}

impl F6AuthenticatedEvent {
    /// Hexadecimal representation for the domain-specific transition adapter.
    /// This is the full signed event commitment, not an independent signature.
    pub fn event_digest_hex(&self) -> String {
        bytes_to_hex(&self.event_hash)
    }

    /// A distinct commitment to transition semantics inside the signed event.
    /// Its authenticity still derives from the enclosing event signature.
    pub fn transition_trace_digest_hex(&self) -> String {
        bytes_to_hex(&self.transition_trace_digest)
    }

    pub fn before_observation_digest_hex(&self) -> String {
        bytes_to_hex(&self.before_observation_digest)
    }

    pub fn after_observation_digest_hex(&self) -> String {
        bytes_to_hex(&self.after_observation_digest)
    }

    /// Versioned canonical binary encoding. No Debug/JSON serialization is used.
    /// Option-like fields are not present in v1; every field has one exact encoding.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(512);
        bytes.extend_from_slice(EVENT_DOMAIN);
        bytes.extend_from_slice(&self.schema_version.to_be_bytes());
        write_string(&mut bytes, &self.environment_source_revision);
        write_string(&mut bytes, &self.run_id);
        write_string(&mut bytes, &self.episode_id);
        bytes.extend_from_slice(&self.sequence.to_be_bytes());
        write_string(&mut bytes, &self.invocation_id);
        bytes.push(action_tag(self.action));
        write_string(&mut bytes, &self.action_id);
        write_string(&mut bytes, &self.intervention_id);
        bytes.push(side_effect_tag(self.side_effect_class));
        bytes.extend_from_slice(&self.issued_at_step.to_be_bytes());
        bytes.extend_from_slice(&self.applied_at_step.to_be_bytes());
        bytes.extend_from_slice(&self.observed_at_step.to_be_bytes());
        write_observation(&mut bytes, self.before_observation);
        write_observation(&mut bytes, self.after_observation);
        bytes.extend_from_slice(&self.before_observation_digest);
        bytes.extend_from_slice(&self.after_observation_digest);
        bytes.extend_from_slice(&self.transition_trace_digest);
        write_string(&mut bytes, &self.outcome_id);
        bytes.push(self.moved as u8);
        bytes.push(self.rule_intervened as u8);
        bytes.push(status_tag(self.terminal_status));
        write_string(&mut bytes, &self.resource_unit);
        bytes.extend_from_slice(&self.actual_cost_units.to_be_bytes());
        bytes.extend_from_slice(&self.remaining_resource_before.to_be_bytes());
        bytes.extend_from_slice(&self.remaining_resource_after.to_be_bytes());
        bytes.extend_from_slice(&self.previous_event_hash);
        bytes
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum F6ReceiptError {
    EmptyIdentifier(&'static str),
    EmptyEventStream,
    DuplicateInvocation(String),
    SequenceExhausted,
    SequenceOutOfRange(u64),
    ResourceContinuityMismatch { sequence: u64 },
    ObservationResourceMismatch { sequence: u64 },
    EventCountMismatch { expected: usize, actual: usize },
    FinalHashMismatch,
    InitialObservationMismatch,
    TransitionBridge(BridgeProtocolError),
    GameStepRejected(String),
    UnsupportedSchema(u16),
    SequenceMismatch { expected: u64, actual: u64 },
    PreviousHashMismatch { sequence: u64 },
    EventHashMismatch { sequence: u64 },
    InvalidSignature { sequence: u64 },
    ObservationDigestMismatch { sequence: u64 },
    TransitionTraceDigestMismatch { sequence: u64 },
    EventInvariantViolation { sequence: u64, reason: &'static str },
    RunMismatch { sequence: u64 },
    EpisodeMismatch { sequence: u64 },
    EnvironmentRevisionMismatch { sequence: u64 },
    ReplayMismatch { sequence: u64 },
}

impl std::fmt::Display for F6ReceiptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for F6ReceiptError {}

impl From<BridgeProtocolError> for F6ReceiptError {
    fn from(value: BridgeProtocolError) -> Self {
        Self::TransitionBridge(value)
    }
}

/// Trusted verifier inputs loaded from the run manifest, not copied from
/// candidate-controlled event data. Optional terminal checkpoints make truncation
/// detectable when the canonical run ledger knows the complete episode extent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6VerificationContext {
    pub expected_run_id: String,
    pub expected_episode_id: String,
    pub expected_environment_source_revision: String,
    /// Independently committed initial observation digest from the task/run manifest.
    pub expected_initial_observation_digest: String,
    pub expected_event_count: Option<usize>,
    pub expected_final_event_hash: Option<[u8; 32]>,
}

/// Shape-compatible projection for PR #14259's domain transition contract.
/// It is emitted only by verify_f6_replay_and_project after signature, chain,
/// trusted-context and deterministic replay checks succeed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6TransitionBridgeProjection {
    pub episode_id: String,
    pub invocation_id: String,
    pub intervention_id: String,
    pub action_id: String,
    pub side_effect_class: F6SideEffectClass,
    pub issued_at_step: u64,
    pub applied_at_step: u64,
    pub observed_at_step: u64,
    pub before_observation_digest: String,
    pub after_observation_digest: String,
    pub outcome_id: String,
    pub actual_cost_units: u64,
    pub environment_event_digest: String,
    pub transition_trace_digest: String,
}

/// A verified batch contains the replay report and bridge-ready public
/// transition projections. Private fields prevent unverified construction
/// through the public API; this is still not a process-security boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6VerifiedTransitionBatch {
    replay_report: F6ReplayReport,
    transitions: Vec<F6TransitionBridgeProjection>,
}

impl F6VerifiedTransitionBatch {
    pub fn replay_report(&self) -> &F6ReplayReport {
        &self.replay_report
    }

    pub fn transitions(&self) -> &[F6TransitionBridgeProjection] {
        &self.transitions
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F6ReplayReport {
    pub verified_event_count: usize,
    pub final_observation: HiddenMechanicsObservation,
    pub final_status: TerminalStatus,
    pub final_event_hash: [u8; 32],
}

/// Executor-side wrapper around the actual F6 game. It owns the signing key
/// and is intended to run outside the candidate process.
pub struct F6ReceiptExecutor {
    game: HiddenMechanicsGame,
    signing_key: SigningKey,
    environment_source_revision: String,
    run_id: String,
    episode_id: String,
    next_sequence: u64,
    previous_event_hash: [u8; 32],
    consumed_invocation_ids: BTreeSet<String>,
}

impl F6ReceiptExecutor {
    pub fn new(
        game: HiddenMechanicsGame,
        signing_key: SigningKey,
        environment_source_revision: impl Into<String>,
        run_id: impl Into<String>,
        episode_id: impl Into<String>,
    ) -> Result<Self, F6ReceiptError> {
        let environment_source_revision = environment_source_revision.into();
        let run_id = run_id.into();
        let episode_id = episode_id.into();
        require_nonempty("environment_source_revision", &environment_source_revision)?;
        require_nonempty("run_id", &run_id)?;
        require_nonempty("episode_id", &episode_id)?;
        Ok(Self {
            game,
            signing_key,
            environment_source_revision,
            run_id,
            episode_id,
            next_sequence: 0,
            previous_event_hash: ZERO_HASH,
            consumed_invocation_ids: BTreeSet::new(),
        })
    }

    /// Candidate-visible observation only. No hidden mechanic accessor is added.
    pub fn observe(&self) -> HiddenMechanicsObservation {
        self.game.observe()
    }

    /// Public key for the independent verifier. Never expose the signing key.
    pub fn verifying_key(&self) -> VerifyingKey {
        self.signing_key.verifying_key()
    }

    /// Executes exactly one call to the authoritative F6 transition function.
    /// Duplicate invocation IDs are rejected before the environment is mutated.
    pub fn step(
        &mut self,
        invocation_id: impl Into<String>,
        action: HiddenAction,
    ) -> Result<F6AuthenticatedEvent, F6ReceiptError> {
        let invocation_id = invocation_id.into();
        require_nonempty("invocation_id", &invocation_id)?;
        if self.consumed_invocation_ids.contains(&invocation_id) {
            return Err(F6ReceiptError::DuplicateInvocation(invocation_id));
        }
        let following_sequence = self
            .next_sequence
            .checked_add(1)
            .ok_or(F6ReceiptError::SequenceExhausted)?;

        let before = self.game.observe();
        let transition = self
            .game
            .step(action)
            .map_err(|error| F6ReceiptError::GameStepRejected(error.to_string()))?;

        let mut event = build_event(F6EventContext {
            environment_source_revision: &self.environment_source_revision,
            run_id: &self.run_id,
            episode_id: &self.episode_id,
            sequence: self.next_sequence,
            invocation_id: &invocation_id,
            action,
            previous_event_hash: self.previous_event_hash,
            before,
            transition,
        });
        event.event_hash = hash_event(&event);
        event.signature = self.signing_key.sign(&event.event_hash).to_bytes();

        self.previous_event_hash = event.event_hash;
        self.next_sequence = following_sequence;
        self.consumed_invocation_ids.insert(invocation_id);
        Ok(event)
    }
}

/// Verify event structure, canonical hash, chain linkage, and executor signature.
/// This does not prove that the environment code is faithful; use replay below.
pub fn verify_f6_chain(
    events: &[F6AuthenticatedEvent],
    verifying_key: &VerifyingKey,
    context: &F6VerificationContext,
) -> Result<(), F6ReceiptError> {
    if events.is_empty() {
        return Err(F6ReceiptError::EmptyEventStream);
    }
    require_nonempty("expected_run_id", &context.expected_run_id)?;
    require_nonempty("expected_episode_id", &context.expected_episode_id)?;
    require_nonempty(
        "expected_environment_source_revision",
        &context.expected_environment_source_revision,
    )?;
    require_nonempty(
        "expected_initial_observation_digest",
        &context.expected_initial_observation_digest,
    )?;
    let mut previous_hash = ZERO_HASH;
    let mut expected_sequence = 0u64;
    let mut previous_remaining_resource: Option<u32> = None;
    let mut consumed_invocations = BTreeSet::new();

    for event in events {
        if expected_sequence == 0
            && event.before_observation_digest_hex() != context.expected_initial_observation_digest
        {
            return Err(F6ReceiptError::InitialObservationMismatch);
        }
        if event.sequence != expected_sequence {
            return Err(F6ReceiptError::SequenceMismatch {
                expected: expected_sequence,
                actual: event.sequence,
            });
        }
        if event.previous_event_hash != previous_hash {
            return Err(F6ReceiptError::PreviousHashMismatch {
                sequence: event.sequence,
            });
        }
        if event.run_id != context.expected_run_id {
            return Err(F6ReceiptError::RunMismatch {
                sequence: event.sequence,
            });
        }
        if event.episode_id != context.expected_episode_id {
            return Err(F6ReceiptError::EpisodeMismatch {
                sequence: event.sequence,
            });
        }
        if event.environment_source_revision != context.expected_environment_source_revision {
            return Err(F6ReceiptError::EnvironmentRevisionMismatch {
                sequence: event.sequence,
            });
        }

        verify_event(event, verifying_key)?;
        if !consumed_invocations.insert(event.invocation_id.as_str()) {
            return Err(F6ReceiptError::DuplicateInvocation(
                event.invocation_id.clone(),
            ));
        }
        if previous_remaining_resource
            .is_some_and(|remaining| remaining != event.remaining_resource_before)
        {
            return Err(F6ReceiptError::ResourceContinuityMismatch {
                sequence: event.sequence,
            });
        }
        previous_remaining_resource = Some(event.remaining_resource_after);
        previous_hash = event.event_hash;
        expected_sequence = expected_sequence
            .checked_add(1)
            .ok_or(F6ReceiptError::SequenceExhausted)?;
    }
    if let Some(expected_count) = context.expected_event_count
        && events.len() != expected_count
    {
        return Err(F6ReceiptError::EventCountMismatch {
            expected: expected_count,
            actual: events.len(),
        });
    }
    if context
        .expected_final_event_hash
        .is_some_and(|expected_hash| previous_hash != expected_hash)
    {
        return Err(F6ReceiptError::FinalHashMismatch);
    }
    Ok(())
}

/// Verify provenance and independently replay all actions through the real F6
/// HiddenMechanicsGame::step implementation under evaluator-held hidden truth.
pub fn verify_f6_replay(
    events: &[F6AuthenticatedEvent],
    verifying_key: &VerifyingKey,
    context: &F6VerificationContext,
    evaluator_hidden_effect: SwitchEffect,
    max_actions: u32,
) -> Result<F6ReplayReport, F6ReceiptError> {
    verify_f6_chain(events, verifying_key, context)?;
    let mut game = HiddenMechanicsGame::new(evaluator_hidden_effect, max_actions)
        .map_err(|error| F6ReceiptError::GameStepRejected(error.to_string()))?;
    let mut previous_event_hash = ZERO_HASH;

    for event in events {
        let before = game.observe();
        let transition = game
            .step(event.action)
            .map_err(|_| F6ReceiptError::ReplayMismatch {
                sequence: event.sequence,
            })?;
        let expected = build_event(F6EventContext {
            environment_source_revision: &event.environment_source_revision,
            run_id: &event.run_id,
            episode_id: &event.episode_id,
            sequence: event.sequence,
            invocation_id: &event.invocation_id,
            action: event.action,
            previous_event_hash,
            before,
            transition,
        });
        if expected.canonical_bytes() != event.canonical_bytes() {
            return Err(F6ReceiptError::ReplayMismatch {
                sequence: event.sequence,
            });
        }
        previous_event_hash = event.event_hash;
    }

    Ok(F6ReplayReport {
        verified_event_count: events.len(),
        final_observation: game.observe(),
        final_status: game.status(),
        final_event_hash: previous_event_hash,
    })
}

/// Verify the full event chain against trusted run context, replay every
/// action through the authoritative F6 implementation, and only then emit
/// projections matching the transition bridge's field contract.
pub fn verify_f6_replay_and_project(
    events: &[F6AuthenticatedEvent],
    verifying_key: &VerifyingKey,
    context: &F6VerificationContext,
    evaluator_hidden_effect: SwitchEffect,
    max_actions: u32,
) -> Result<F6VerifiedTransitionBatch, F6ReceiptError> {
    let replay_report = verify_f6_replay(
        events,
        verifying_key,
        context,
        evaluator_hidden_effect,
        max_actions,
    )?;
    let transitions = events
        .iter()
        .map(|event| F6TransitionBridgeProjection {
            episode_id: event.episode_id.clone(),
            invocation_id: event.invocation_id.clone(),
            intervention_id: event.intervention_id.clone(),
            action_id: event.action_id.clone(),
            side_effect_class: event.side_effect_class,
            issued_at_step: u64::from(event.issued_at_step),
            applied_at_step: u64::from(event.applied_at_step),
            observed_at_step: u64::from(event.observed_at_step),
            before_observation_digest: event.before_observation_digest_hex(),
            after_observation_digest: event.after_observation_digest_hex(),
            outcome_id: event.outcome_id.clone(),
            actual_cost_units: event.actual_cost_units,
            environment_event_digest: event.event_digest_hex(),
            transition_trace_digest: event.transition_trace_digest_hex(),
        })
        .collect();

    Ok(F6VerifiedTransitionBatch {
        replay_report,
        transitions,
    })
}

/// Result of passing a replay-verified F6 event stream through the actual
/// transition bridge. The bridge is the canonical authority for monotonic
/// progress, invocation consumption, observation continuity and cost budgets.
#[derive(Clone, PartialEq, Eq)]
pub struct F6BridgeApplicationReport {
    replay_report: F6ReplayReport,
    initial_progress: BridgeEpisodeProgress,
    final_progress: BridgeEpisodeProgress,
    transition_receipts: Vec<BridgeTransitionReceipt>,
    evaluator_hidden_effect: SwitchEffect,
}

impl std::fmt::Debug for F6BridgeApplicationReport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("F6BridgeApplicationReport")
            .field("replay_report", &self.replay_report)
            .field("initial_progress", &self.initial_progress)
            .field("final_progress", &self.final_progress)
            .field("transition_receipts", &self.transition_receipts)
            .field("evaluator_hidden_effect", &"<evaluator-only>")
            .finish()
    }
}

impl F6BridgeApplicationReport {
    pub(crate) fn verified_hidden_effect(&self) -> SwitchEffect {
        self.evaluator_hidden_effect
    }
}

impl F6BridgeApplicationReport {
    pub fn replay_report(&self) -> &F6ReplayReport {
        &self.replay_report
    }

    pub fn initial_progress(&self) -> &BridgeEpisodeProgress {
        &self.initial_progress
    }

    pub fn final_progress(&self) -> &BridgeEpisodeProgress {
        &self.final_progress
    }

    pub fn transition_receipts(&self) -> &[BridgeTransitionReceipt] {
        &self.transition_receipts
    }
}

/// Authenticate and replay the complete F6 event stream first, then convert
/// each verified transition into the concrete #14259 bridge type and apply it
/// using validate_and_apply_transition. The initial observation digest is
/// supplied by trusted run/task context, not inferred from candidate events.
pub fn verify_replay_and_apply_f6_transition_bridge(
    events: &[F6AuthenticatedEvent],
    verifying_key: &VerifyingKey,
    context: &F6VerificationContext,
    evaluator_hidden_effect: SwitchEffect,
    max_actions: u32,
    initial_cost_budget_units: u64,
) -> Result<F6BridgeApplicationReport, F6ReceiptError> {
    let verified = verify_f6_replay_and_project(
        events,
        verifying_key,
        context,
        evaluator_hidden_effect,
        max_actions,
    )?;
    if verified.transitions().is_empty() {
        return Err(F6ReceiptError::EmptyEventStream);
    }
    let initial_progress = BridgeEpisodeProgress {
        episode_id: context.expected_episode_id.clone(),
        current_step: 0,
        current_observation_digest: context.expected_initial_observation_digest.clone(),
        remaining_cost_units: initial_cost_budget_units,
        consumed_invocation_ids: BTreeSet::new(),
    };
    let mut progress = initial_progress.clone();
    let mut transition_receipts = Vec::with_capacity(verified.transitions().len());

    for transition in verified.transitions() {
        let allowed_outcome_ids: Vec<String> = match transition.action_id.as_str() {
            "f6.use-switch" => vec![
                "switch.north-gate-open".to_owned(),
                "switch.east-gate-open".to_owned(),
                "switch.no-gate-opened".to_owned(),
                "switch.unavailable".to_owned(),
            ],
            "f6.move.north" | "f6.move.east" | "f6.move.south" | "f6.move.west" => vec![
                "move.goal-reached".to_owned(),
                "move.action-limit".to_owned(),
                "move.completed".to_owned(),
                "move.blocked".to_owned(),
            ],
            _ => {
                return Err(F6ReceiptError::EventInvariantViolation {
                    sequence: transition.issued_at_step,
                    reason: "transition bridge projection has an unknown F6 action",
                });
            }
        };
        let contract = BridgeInterventionContract {
            episode_id: transition.episode_id.clone(),
            intervention_id: transition.intervention_id.clone(),
            action_id: transition.action_id.clone(),
            side_effect_class: BridgeSideEffectClass::WorldMutating,
            cost_ceiling_units: 1,
            minimum_result_delay_steps: 1,
            decision_deadline_step: u64::from(max_actions),
            allowed_outcome_ids,
        };
        let event = BridgeEnvironmentTransitionEvent {
            episode_id: transition.episode_id.clone(),
            invocation_id: transition.invocation_id.clone(),
            intervention_id: transition.intervention_id.clone(),
            action_id: transition.action_id.clone(),
            side_effect_class: BridgeSideEffectClass::WorldMutating,
            issued_at_step: transition.issued_at_step,
            applied_at_step: transition.applied_at_step,
            observed_at_step: transition.observed_at_step,
            before_observation_digest: transition.before_observation_digest.clone(),
            after_observation_digest: transition.after_observation_digest.clone(),
            outcome_id: transition.outcome_id.clone(),
            actual_cost_units: transition.actual_cost_units,
            environment_event_digest: transition.environment_event_digest.clone(),
            transition_trace_digest: transition.transition_trace_digest.clone(),
        };
        let applied = validate_and_apply_transition(&contract, &progress, &event)?;
        progress = applied.next_progress;
        transition_receipts.push(applied.receipt);
    }

    if transition_receipts.len() != verified.replay_report().verified_event_count {
        return Err(F6ReceiptError::EventInvariantViolation {
            sequence: transition_receipts.len() as u64,
            reason: "transition bridge receipt count differs from verified event count",
        });
    }

    Ok(F6BridgeApplicationReport {
        replay_report: verified.replay_report().clone(),
        initial_progress,
        final_progress: progress,
        transition_receipts,
        evaluator_hidden_effect,
    })
}

fn verify_event(
    event: &F6AuthenticatedEvent,
    verifying_key: &VerifyingKey,
) -> Result<(), F6ReceiptError> {
    if event.schema_version != F6_EVENT_SCHEMA_VERSION {
        return Err(F6ReceiptError::UnsupportedSchema(event.schema_version));
    }
    for (field, value) in [
        (
            "environment_source_revision",
            event.environment_source_revision.as_str(),
        ),
        ("run_id", event.run_id.as_str()),
        ("episode_id", event.episode_id.as_str()),
        ("invocation_id", event.invocation_id.as_str()),
        ("action_id", event.action_id.as_str()),
        ("intervention_id", event.intervention_id.as_str()),
        ("outcome_id", event.outcome_id.as_str()),
        ("resource_unit", event.resource_unit.as_str()),
    ] {
        require_nonempty(field, value)?;
    }

    let (expected_action_id, expected_intervention_id) = action_identity(event.action);
    if event.action_id != expected_action_id || event.intervention_id != expected_intervention_id {
        return Err(F6ReceiptError::EventInvariantViolation {
            sequence: event.sequence,
            reason: "action/intervention identity mismatch",
        });
    }
    if event.side_effect_class != F6SideEffectClass::WorldMutating {
        return Err(F6ReceiptError::EventInvariantViolation {
            sequence: event.sequence,
            reason: "unsupported side-effect class",
        });
    }
    let expected_step = u32::try_from(event.sequence)
        .map_err(|_| F6ReceiptError::SequenceOutOfRange(event.sequence))?;
    if event.issued_at_step != expected_step
        || event.applied_at_step != expected_step
        || event.observed_at_step != expected_step.saturating_add(1)
    {
        return Err(F6ReceiptError::EventInvariantViolation {
            sequence: event.sequence,
            reason: "F6 logical step does not match event sequence",
        });
    }
    if event.before_observation.remaining_actions != event.remaining_resource_before
        || event.after_observation.remaining_actions != event.remaining_resource_after
    {
        return Err(F6ReceiptError::ObservationResourceMismatch {
            sequence: event.sequence,
        });
    }
    if event.resource_unit != "action"
        || event.actual_cost_units != 1
        || event.remaining_resource_before.checked_sub(1) != Some(event.remaining_resource_after)
    {
        return Err(F6ReceiptError::EventInvariantViolation {
            sequence: event.sequence,
            reason: "F6 action resource accounting mismatch",
        });
    }
    if event.before_observation_digest != observation_digest(event.before_observation)
        || event.after_observation_digest != observation_digest(event.after_observation)
    {
        return Err(F6ReceiptError::ObservationDigestMismatch {
            sequence: event.sequence,
        });
    }
    if event.outcome_id
        != outcome_id(
            event.action,
            event.moved,
            event.rule_intervened,
            event.terminal_status,
            event.after_observation,
        )
    {
        return Err(F6ReceiptError::EventInvariantViolation {
            sequence: event.sequence,
            reason: "public outcome vocabulary mismatch",
        });
    }
    if event.transition_trace_digest != hash_transition_trace(event) {
        return Err(F6ReceiptError::TransitionTraceDigestMismatch {
            sequence: event.sequence,
        });
    }
    if event.event_hash != hash_event(event) {
        return Err(F6ReceiptError::EventHashMismatch {
            sequence: event.sequence,
        });
    }
    let signature = Signature::from_bytes(&event.signature);
    verifying_key
        .verify_strict(&event.event_hash, &signature)
        .map_err(|_| F6ReceiptError::InvalidSignature {
            sequence: event.sequence,
        })
}

struct F6EventContext<'a> {
    environment_source_revision: &'a str,
    run_id: &'a str,
    episode_id: &'a str,
    sequence: u64,
    invocation_id: &'a str,
    action: HiddenAction,
    previous_event_hash: [u8; 32],
    before: HiddenMechanicsObservation,
    transition: HiddenMechanicsTransition,
}

fn build_event(context: F6EventContext<'_>) -> F6AuthenticatedEvent {
    let F6EventContext {
        environment_source_revision,
        run_id,
        episode_id,
        sequence,
        invocation_id,
        action,
        previous_event_hash,
        before,
        transition,
    } = context;
    let (action_id, intervention_id) = action_identity(action);
    let mut event = F6AuthenticatedEvent {
        schema_version: F6_EVENT_SCHEMA_VERSION,
        environment_source_revision: environment_source_revision.to_owned(),
        run_id: run_id.to_owned(),
        episode_id: episode_id.to_owned(),
        sequence,
        invocation_id: invocation_id.to_owned(),
        action,
        action_id: action_id.to_owned(),
        intervention_id: intervention_id.to_owned(),
        side_effect_class: F6SideEffectClass::WorldMutating,
        issued_at_step: transition.state.elapsed_actions.saturating_sub(1),
        applied_at_step: transition.state.elapsed_actions.saturating_sub(1),
        observed_at_step: transition.state.elapsed_actions,
        before_observation: before,
        after_observation: transition.observation,
        before_observation_digest: observation_digest(before),
        after_observation_digest: observation_digest(transition.observation),
        transition_trace_digest: ZERO_HASH,
        outcome_id: outcome_id(
            action,
            transition.moved,
            transition.rule_intervened,
            transition.status,
            transition.observation,
        )
        .to_owned(),
        moved: transition.moved,
        rule_intervened: transition.rule_intervened,
        terminal_status: transition.status,
        resource_unit: "action".to_owned(),
        actual_cost_units: 1,
        remaining_resource_before: before.remaining_actions,
        remaining_resource_after: transition.observation.remaining_actions,
        previous_event_hash,
        event_hash: ZERO_HASH,
        signature: [0; 64],
    };
    event.transition_trace_digest = hash_transition_trace(&event);
    event
}

fn action_identity(action: HiddenAction) -> (&'static str, &'static str) {
    match action {
        HiddenAction::UseSwitch => ("f6.use-switch", "f6.switch-rule"),
        HiddenAction::Move(symthaea_gamebench::Action::North) => ("f6.move.north", "f6.movement"),
        HiddenAction::Move(symthaea_gamebench::Action::East) => ("f6.move.east", "f6.movement"),
        HiddenAction::Move(symthaea_gamebench::Action::South) => ("f6.move.south", "f6.movement"),
        HiddenAction::Move(symthaea_gamebench::Action::West) => ("f6.move.west", "f6.movement"),
    }
}

fn outcome_id(
    action: HiddenAction,
    moved: bool,
    rule_intervened: bool,
    status: TerminalStatus,
    observation: HiddenMechanicsObservation,
) -> &'static str {
    match action {
        HiddenAction::UseSwitch if rule_intervened => {
            if observation.north_gate_open && !observation.east_gate_open {
                "switch.north-gate-open"
            } else if observation.east_gate_open && !observation.north_gate_open {
                "switch.east-gate-open"
            } else {
                "switch.no-gate-opened"
            }
        }
        HiddenAction::UseSwitch => "switch.unavailable",
        HiddenAction::Move(_) if status == TerminalStatus::Success => "move.goal-reached",
        HiddenAction::Move(_) if status == TerminalStatus::ActionLimit => "move.action-limit",
        HiddenAction::Move(_) if moved => "move.completed",
        HiddenAction::Move(_) => "move.blocked",
    }
}

fn action_tag(action: HiddenAction) -> u8 {
    match action {
        HiddenAction::UseSwitch => 0,
        HiddenAction::Move(symthaea_gamebench::Action::North) => 1,
        HiddenAction::Move(symthaea_gamebench::Action::East) => 2,
        HiddenAction::Move(symthaea_gamebench::Action::South) => 3,
        HiddenAction::Move(symthaea_gamebench::Action::West) => 4,
    }
}

fn side_effect_tag(side_effect: F6SideEffectClass) -> u8 {
    match side_effect {
        F6SideEffectClass::WorldMutating => 1,
    }
}

fn status_tag(status: TerminalStatus) -> u8 {
    match status {
        TerminalStatus::Running => 0,
        TerminalStatus::Success => 1,
        TerminalStatus::ActionLimit => 2,
    }
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(char::from(HEX[usize::from(*byte >> 4)]));
        output.push(char::from(HEX[usize::from(*byte & 0x0f)]));
    }
    output
}

fn write_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_be_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn write_observation(bytes: &mut Vec<u8>, observation: HiddenMechanicsObservation) {
    bytes.extend_from_slice(&observation.position.x.to_be_bytes());
    bytes.extend_from_slice(&observation.position.y.to_be_bytes());
    bytes.push(observation.north_gate_open as u8);
    bytes.push(observation.east_gate_open as u8);
    bytes.push(observation.switch_available as u8);
    bytes.extend_from_slice(&observation.remaining_actions.to_be_bytes());
}

fn observation_digest(observation: HiddenMechanicsObservation) -> [u8; 32] {
    let mut hasher = Hasher::new();
    hasher.update(OBSERVATION_DOMAIN);
    let mut bytes = Vec::with_capacity(11);
    write_observation(&mut bytes, observation);
    hasher.update(&bytes);
    *hasher.finalize().as_bytes()
}

/// A transition-only commitment, separate from the full run/event envelope.
/// It binds action, timing, observed state change, outcome and resource charge.
fn hash_transition_trace(event: &F6AuthenticatedEvent) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(256);
    bytes.extend_from_slice(TRACE_DOMAIN);
    bytes.extend_from_slice(&event.sequence.to_be_bytes());
    write_string(&mut bytes, &event.invocation_id);
    bytes.push(action_tag(event.action));
    bytes.push(side_effect_tag(event.side_effect_class));
    bytes.extend_from_slice(&event.issued_at_step.to_be_bytes());
    bytes.extend_from_slice(&event.applied_at_step.to_be_bytes());
    bytes.extend_from_slice(&event.observed_at_step.to_be_bytes());
    write_observation(&mut bytes, event.before_observation);
    write_observation(&mut bytes, event.after_observation);
    write_string(&mut bytes, &event.outcome_id);
    bytes.push(event.moved as u8);
    bytes.push(event.rule_intervened as u8);
    bytes.push(status_tag(event.terminal_status));
    write_string(&mut bytes, &event.resource_unit);
    bytes.extend_from_slice(&event.actual_cost_units.to_be_bytes());
    bytes.extend_from_slice(&event.remaining_resource_before.to_be_bytes());
    bytes.extend_from_slice(&event.remaining_resource_after.to_be_bytes());
    *blake3::hash(&bytes).as_bytes()
}

fn hash_event(event: &F6AuthenticatedEvent) -> [u8; 32] {
    *blake3::hash(&event.canonical_bytes()).as_bytes()
}

fn require_nonempty(field: &'static str, value: &str) -> Result<(), F6ReceiptError> {
    if value.trim().is_empty() {
        Err(F6ReceiptError::EmptyIdentifier(field))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symthaea_gamebench::{Action, Position};

    fn verification_context(events: &[F6AuthenticatedEvent]) -> F6VerificationContext {
        let first = events.first().expect("non-empty event fixture");
        let last = events.last().expect("non-empty event fixture");
        F6VerificationContext {
            expected_run_id: first.run_id.clone(),
            expected_episode_id: first.episode_id.clone(),
            expected_environment_source_revision: first.environment_source_revision.clone(),
            expected_initial_observation_digest: first.before_observation_digest_hex(),
            expected_event_count: Some(events.len()),
            expected_final_event_hash: Some(last.event_hash),
        }
    }

    fn executor(effect: SwitchEffect) -> F6ReceiptExecutor {
        let game = HiddenMechanicsGame::new(effect, 8).expect("valid F6 world");
        let signing_key = SigningKey::from_bytes(&[0x5a; 32]);
        F6ReceiptExecutor::new(
            game,
            signing_key,
            "5924882e4fc6fc8fd2415396af51676ea9a5591a",
            "run-1",
            "episode-1",
        )
        .expect("valid receipt executor")
    }

    fn successful_north_route_events(
        executor: &mut F6ReceiptExecutor,
    ) -> Vec<F6AuthenticatedEvent> {
        vec![
            executor
                .step("switch", HiddenAction::UseSwitch)
                .expect("switch"),
            executor
                .step("north", HiddenAction::Move(Action::North))
                .expect("move north"),
            executor
                .step("east", HiddenAction::Move(Action::East))
                .expect("move east"),
        ]
    }

    #[test]
    fn out_of_family_no_gate_switch_outcome_is_accepted_by_the_concrete_bridge() {
        let mut executor = F6ReceiptExecutor::new(
            HiddenMechanicsGame::new(SwitchEffect::OpenNeitherGate, 8)
                .expect("out-of-family world"),
            SigningKey::from_bytes(&[0x44; 32]),
            "5924882e4fc6fc8fd2415396af51676ea9a5591a",
            "out-of-family-run",
            "ood-episode",
        )
        .expect("executor");
        let event = executor
            .step("no-gate-switch", HiddenAction::UseSwitch)
            .expect("no-gate intervention");
        assert_eq!(event.outcome_id, "switch.no-gate-opened");
        let events = std::slice::from_ref(&event);
        let context = verification_context(events);
        let report = verify_replay_and_apply_f6_transition_bridge(
            events,
            &executor.verifying_key(),
            &context,
            SwitchEffect::OpenNeitherGate,
            8,
            8,
        )
        .expect("valid out-of-family event is bridge-applied");
        assert_eq!(
            report.transition_receipts()[0].outcome_id,
            "switch.no-gate-opened"
        );
        assert!(!report.replay_report().final_observation.north_gate_open);
        assert!(!report.replay_report().final_observation.east_gate_open);
    }

    #[test]
    fn concrete_transition_bridge_applies_only_authenticated_replayed_f6_events() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let events = successful_north_route_events(&mut executor);
        let context = verification_context(&events);
        let report = verify_replay_and_apply_f6_transition_bridge(
            &events,
            &executor.verifying_key(),
            &context,
            SwitchEffect::OpenNorthGate,
            8,
            8,
        )
        .expect("bridge applies replay-verified events");

        assert_eq!(report.replay_report().final_status, TerminalStatus::Success);
        assert_eq!(report.transition_receipts().len(), 3);
        assert_eq!(report.initial_progress().current_step, 0);
        assert_eq!(report.final_progress().current_step, 3);
        assert_eq!(report.final_progress().remaining_cost_units, 5);
        assert_eq!(
            report.final_progress().current_observation_digest,
            events[2].after_observation_digest_hex()
        );
        assert_eq!(
            report.final_progress().consumed_invocation_ids,
            BTreeSet::from(["switch".to_owned(), "north".to_owned(), "east".to_owned(),])
        );
        assert_eq!(
            report.transition_receipts()[0].environment_event_digest,
            events[0].event_digest_hex()
        );
    }

    #[test]
    fn bridge_rejects_cost_overrun_without_returning_partial_progress() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let events = successful_north_route_events(&mut executor);
        let context = verification_context(&events);
        assert!(matches!(
            verify_replay_and_apply_f6_transition_bridge(
                &events,
                &executor.verifying_key(),
                &context,
                SwitchEffect::OpenNorthGate,
                8,
                2,
            ),
            Err(F6ReceiptError::TransitionBridge(
                BridgeProtocolError::CostOverBudget {
                    remaining: 0,
                    actual: 1
                }
            ))
        ));
    }

    #[test]
    fn trusted_initial_observation_mismatch_fails_before_bridge_application() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let event = executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch");
        let events = std::slice::from_ref(&event);
        let mut context = verification_context(events);
        context.expected_initial_observation_digest = "attacker-selected-state".to_owned();
        assert!(matches!(
            verify_replay_and_apply_f6_transition_bridge(
                events,
                &executor.verifying_key(),
                &context,
                SwitchEffect::OpenNorthGate,
                8,
                8,
            ),
            Err(F6ReceiptError::InitialObservationMismatch)
        ));
    }

    #[test]
    fn paired_hidden_worlds_have_identical_pre_state_but_publicly_distinct_events() {
        let mut north = executor(SwitchEffect::OpenNorthGate);
        let mut east = executor(SwitchEffect::OpenEastGate);
        assert_eq!(north.observe(), east.observe());

        let north_event = north
            .step("invocation-1", HiddenAction::UseSwitch)
            .expect("north switch");
        let east_event = east
            .step("invocation-1", HiddenAction::UseSwitch)
            .expect("east switch");

        assert_ne!(
            north_event.after_observation_digest,
            east_event.after_observation_digest
        );
        assert_eq!(north_event.outcome_id, "switch.north-gate-open");
        assert_eq!(east_event.outcome_id, "switch.east-gate-open");
        assert!(!format!("{north_event:?}").contains("OpenNorthGate"));
        assert!(!format!("{east_event:?}").contains("OpenEastGate"));
    }

    #[test]
    fn signed_hash_chain_and_independent_replay_agree() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let first = executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch");
        let second = executor
            .step("north", HiddenAction::Move(Action::North))
            .expect("move north");
        let third = executor
            .step("east", HiddenAction::Move(Action::East))
            .expect("move east");
        let events = vec![first, second, third];

        let context = verification_context(&events);
        verify_f6_chain(&events, &executor.verifying_key(), &context)
            .expect("valid signatures and chain");
        let replay = verify_f6_replay(
            &events,
            &executor.verifying_key(),
            &context,
            SwitchEffect::OpenNorthGate,
            8,
        )
        .expect("deterministic authoritative replay");
        assert_eq!(replay.verified_event_count, 3);
        assert_eq!(replay.final_status, TerminalStatus::Success);
        assert_eq!(replay.final_observation.position, Position::new(2, 0));
        assert_eq!(replay.final_event_hash, events[2].event_hash);
    }

    #[test]
    fn verified_replay_emits_bridge_compatible_transition_projection() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let event = executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch");
        let events = std::slice::from_ref(&event);
        let context = verification_context(events);
        let batch = verify_f6_replay_and_project(
            events,
            &executor.verifying_key(),
            &context,
            SwitchEffect::OpenNorthGate,
            8,
        )
        .expect("verified transition projection");
        assert_eq!(batch.replay_report().verified_event_count, 1);
        assert_eq!(batch.transitions().len(), 1);
        let transition = &batch.transitions()[0];
        assert_eq!(transition.episode_id, "episode-1");
        assert_eq!(transition.invocation_id, "switch");
        assert_eq!(transition.action_id, "f6.use-switch");
        assert_eq!(transition.intervention_id, "f6.switch-rule");
        assert_eq!(transition.issued_at_step, 0);
        assert_eq!(transition.applied_at_step, 0);
        assert_eq!(transition.observed_at_step, 1);
        assert_eq!(transition.outcome_id, "switch.north-gate-open");
        assert_eq!(transition.actual_cost_units, 1);
        assert_eq!(transition.environment_event_digest.len(), 64);
        assert_eq!(transition.transition_trace_digest.len(), 64);
    }

    #[test]
    fn wrong_evaluator_hidden_rule_fails_replay() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let event = executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch");
        let events = std::slice::from_ref(&event);
        let context = verification_context(events);
        assert!(matches!(
            verify_f6_replay(
                events,
                &executor.verifying_key(),
                &context,
                SwitchEffect::OpenEastGate,
                8,
            ),
            Err(F6ReceiptError::ReplayMismatch { sequence: 0 })
        ));
    }

    #[test]
    fn tampered_outcome_or_observation_is_rejected() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let event = executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch");

        let mut bad_outcome = event.clone();
        bad_outcome.outcome_id = "switch.east-gate-open".to_owned();
        let bad_outcome_events = vec![bad_outcome];
        let bad_outcome_context = verification_context(&bad_outcome_events);
        assert!(matches!(
            verify_f6_chain(
                &bad_outcome_events,
                &executor.verifying_key(),
                &bad_outcome_context,
            ),
            Err(F6ReceiptError::EventHashMismatch { sequence: 0 })
                | Err(F6ReceiptError::EventInvariantViolation { sequence: 0, .. })
                | Err(F6ReceiptError::TransitionTraceDigestMismatch { sequence: 0 })
        ));

        let mut bad_observation = event.clone();
        bad_observation.after_observation.north_gate_open = false;
        let bad_observation_events = vec![bad_observation];
        let bad_observation_context = verification_context(&bad_observation_events);
        assert!(matches!(
            verify_f6_chain(
                &bad_observation_events,
                &executor.verifying_key(),
                &bad_observation_context,
            ),
            Err(F6ReceiptError::ObservationDigestMismatch { sequence: 0 })
        ));
    }

    #[test]
    fn transition_trace_commitment_and_adapter_digests_are_stable_hex() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let event = executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch");

        assert_eq!(event.event_digest_hex().len(), 64);
        assert_eq!(event.transition_trace_digest_hex().len(), 64);
        assert_eq!(event.before_observation_digest_hex().len(), 64);
        assert_eq!(event.after_observation_digest_hex().len(), 64);
        assert_ne!(
            event.event_digest_hex(),
            event.transition_trace_digest_hex()
        );
        assert!(
            event
                .event_digest_hex()
                .bytes()
                .all(|byte| { byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte) })
        );

        // Even a holder of the signing key cannot silently rewrite transition
        // semantics while leaving the transition-specific commitment unchanged.
        let mut altered_trace = event;
        altered_trace.moved = true;
        altered_trace.event_hash = hash_event(&altered_trace);
        altered_trace.signature = executor
            .signing_key
            .sign(&altered_trace.event_hash)
            .to_bytes();
        let events = std::slice::from_ref(&altered_trace);
        assert!(matches!(
            verify_f6_chain(
                events,
                &executor.verifying_key(),
                &verification_context(events),
            ),
            Err(F6ReceiptError::TransitionTraceDigestMismatch { sequence: 0 })
        ));
    }

    #[test]
    fn wrong_key_replay_and_duplicate_invocations_fail_closed() {
        let mut executor = executor(SwitchEffect::OpenEastGate);
        let event = executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch");
        let wrong_key = SigningKey::from_bytes(&[0x33; 32]).verifying_key();
        let event_slice = std::slice::from_ref(&event);
        let event_context = verification_context(event_slice);
        assert!(matches!(
            verify_f6_chain(event_slice, &wrong_key, &event_context),
            Err(F6ReceiptError::InvalidSignature { sequence: 0 })
        ));

        let after_first = executor.observe();
        assert!(matches!(
            executor.step("switch", HiddenAction::Move(Action::East)),
            Err(F6ReceiptError::DuplicateInvocation(_))
        ));
        assert_eq!(executor.observe(), after_first);
    }

    #[test]
    fn every_f6_action_costs_exactly_one_action_budget_unit() {
        let mut executor = executor(SwitchEffect::OpenEastGate);
        let before = executor.observe().remaining_actions;
        let event = executor
            .step("switch", HiddenAction::UseSwitch)
            .expect("switch");
        assert_eq!(event.resource_unit, "action");
        assert_eq!(event.actual_cost_units, 1);
        assert_eq!(event.remaining_resource_before, before);
        assert_eq!(event.remaining_resource_after, before - 1);
        assert_eq!(event.issued_at_step, event.applied_at_step);
        assert_eq!(event.observed_at_step, event.issued_at_step + 1);
    }

    #[test]
    fn reordered_duplicate_or_spliced_events_are_rejected() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let first = executor
            .step("one", HiddenAction::UseSwitch)
            .expect("switch");
        let second = executor
            .step("two", HiddenAction::Move(Action::North))
            .expect("move");
        assert!(matches!(
            verify_f6_chain(
                &[second.clone(), first.clone()],
                &executor.verifying_key(),
                &verification_context(&[second.clone(), first.clone()]),
            ),
            Err(F6ReceiptError::SequenceMismatch { .. })
        ));
        assert!(matches!(
            verify_f6_chain(
                &[first.clone(), second.clone(), second.clone()],
                &executor.verifying_key(),
                &verification_context(&[first.clone(), second.clone(), second]),
            ),
            Err(F6ReceiptError::SequenceMismatch { .. })
                | Err(F6ReceiptError::PreviousHashMismatch { .. })
        ));
    }

    #[test]
    fn trusted_run_context_and_end_checkpoint_reject_truncation() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let first = executor
            .step("one", HiddenAction::UseSwitch)
            .expect("switch");
        let second = executor
            .step("two", HiddenAction::Move(Action::North))
            .expect("move");
        let events = vec![first, second];
        let context = verification_context(&events);

        assert!(matches!(
            verify_f6_chain(&events[..1], &executor.verifying_key(), &context),
            Err(F6ReceiptError::EventCountMismatch {
                expected: 2,
                actual: 1
            })
        ));

        let mut wrong_run = context.clone();
        wrong_run.expected_run_id = "other-run".to_owned();
        assert!(matches!(
            verify_f6_chain(&events, &executor.verifying_key(), &wrong_run),
            Err(F6ReceiptError::RunMismatch { sequence: 0 })
        ));
    }

    #[test]
    fn verifier_rejects_duplicate_invocation_and_non_contiguous_resource_chain() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let first = executor
            .step("one", HiddenAction::UseSwitch)
            .expect("switch");
        let mut second = executor
            .step("two", HiddenAction::Move(Action::North))
            .expect("move");

        second.invocation_id = first.invocation_id.clone();
        second.transition_trace_digest = hash_transition_trace(&second);
        second.event_hash = hash_event(&second);
        second.signature = executor.signing_key.sign(&second.event_hash).to_bytes();
        let duplicate_events = vec![first.clone(), second.clone()];
        assert!(matches!(
            verify_f6_chain(
                &duplicate_events,
                &executor.verifying_key(),
                &verification_context(&duplicate_events),
            ),
            Err(F6ReceiptError::DuplicateInvocation(_))
        ));

        second.invocation_id = "two".to_owned();
        second.before_observation.remaining_actions = 6;
        second.remaining_resource_before = 6;
        second.before_observation_digest = observation_digest(second.before_observation);
        second.after_observation.remaining_actions = 5;
        second.remaining_resource_after = 5;
        second.after_observation_digest = observation_digest(second.after_observation);
        second.transition_trace_digest = hash_transition_trace(&second);
        second.event_hash = hash_event(&second);
        second.signature = executor.signing_key.sign(&second.event_hash).to_bytes();
        let discontinuous_events = vec![first, second];
        assert!(matches!(
            verify_f6_chain(
                &discontinuous_events,
                &executor.verifying_key(),
                &verification_context(&discontinuous_events),
            ),
            Err(F6ReceiptError::ResourceContinuityMismatch { sequence: 1 })
        ));
    }

    #[test]
    fn blocked_actions_are_recorded_as_real_costly_transitions() {
        let mut executor = executor(SwitchEffect::OpenNorthGate);
        let event = executor
            .step("blocked-north", HiddenAction::Move(Action::North))
            .expect("blocked move is still an environment step");
        assert!(!event.moved);
        assert_eq!(event.outcome_id, "move.blocked");
        assert_eq!(event.actual_cost_units, 1);
        let events = std::slice::from_ref(&event);
        let context = verification_context(events);
        verify_f6_replay(
            events,
            &executor.verifying_key(),
            &context,
            SwitchEffect::OpenNorthGate,
            8,
        )
        .expect("blocked action is replayable");
    }
}
