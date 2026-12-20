//! Transition-aware GameBench causal-twin scoring.
//!
//! This crate owns only GameBench-specific matched-world scoring and the
//! structural validation of environment-produced world-mutation events.
//! It intentionally does not implement Bayesian updating, EVSI, a minimax
//! planner, a sequential policy oracle, a cryptographic receipt ledger, or a
//! process sandbox.
//!
//! Evaluator truth and candidate-visible views are separate data structures,
//! but Rust visibility is not a security boundary. Confirmatory evaluation
//! must isolate the environment executor, candidate, and evaluator process.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::{self, Display, Formatter};

use sha2::{Digest, Sha256};

const LOSS_TOLERANCE: f64 = 1.0e-9;

#[derive(Clone, Debug, PartialEq)]
pub struct TwinWorld {
    /// Evaluator-only stable world identifier.
    pub world_id: String,
    /// None marks an out-of-family challenge member.
    pub mechanism_variant_id: Option<String>,
    /// Digest of all declared nuisance factors that must remain matched.
    pub nuisance_digest: String,
    /// Digest of the initial candidate-visible observation.
    pub initial_observation_digest: String,
    /// Candidate-visible action vocabulary at the matched initial state.
    pub legal_action_ids: Vec<String>,
    /// Evaluator-only terminal loss for each legal action.
    pub loss_by_action: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CausalTwinManifest {
    pub challenge_id: String,
    pub mechanism_family_id: String,
    /// Public ontology of candidate mechanism hypotheses.
    pub mechanism_variant_ids: Vec<String>,
    /// Tolerance used only to identify tied optimal actions.
    pub tie_tolerance: f64,
    /// Includes evaluator-only truth. Never pass this object to a candidate.
    pub worlds: Vec<TwinWorld>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateView {
    pub challenge_id: String,
    pub initial_observation_digest: String,
    pub mechanism_hypothesis_ids: Vec<String>,
    pub legal_action_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateClaim {
    /// Mechanisms the candidate still considers compatible with its evidence.
    /// Empty means the candidate makes no mechanism-set claim.
    pub retained_mechanism_variant_ids: Vec<String>,
    /// None means the candidate abstains from a terminal action.
    pub selected_action_id: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionEquivalence {
    /// At least one action is optimal in every compatible in-family world.
    ActionEquivalent,
    /// No single action is optimal in every compatible in-family world.
    DecisionSensitive,
    /// An out-of-family world remains compatible or the support is unusable.
    Unresolved,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WorldRegret {
    pub world_id: String,
    pub mechanism_variant_id: Option<String>,
    pub regret: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CausalTwinScore {
    pub action_equivalence: ActionEquivalence,
    pub compatible_world_count: usize,
    pub compatible_mechanism_variant_ids: Vec<String>,
    pub retained_true_mechanism_count: usize,
    pub mechanism_set_coverage: Option<f64>,
    /// A singleton claim is false-unique when evidence still supports another
    /// mechanism variant or an out-of-family world.
    pub false_unique_claim: bool,
    pub common_optimal_action_ids: Vec<String>,
    pub selected_action_is_common_optimal: Option<bool>,
    /// Unavailable when an out-of-family world remains compatible.
    pub worst_case_action_regret: Option<f64>,
    pub mean_action_regret: Option<f64>,
    pub per_world_regret: Vec<WorldRegret>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    EmptyField(&'static str),
    InvalidManifest(&'static str),
    DuplicateIdentifier {
        field: &'static str,
        id: String,
    },
    UnknownIdentifier {
        field: &'static str,
        id: String,
    },
    InvalidLoss {
        action_id: String,
        value_bits: u64,
    },
    InvalidTieTolerance(u64),
    EmptyCompatibilitySet,
    DuplicateCompatibleWorld(String),
    InvalidCandidateHypothesis(String),
    InvalidCandidateAction(String),
    UnsupportedSideEffectClass,
    InterventionNotApplied,
    EpisodeMismatch {
        expected: String,
        actual: String,
    },
    InterventionMismatch {
        expected: String,
        actual: String,
    },
    ActionMismatch {
        expected: String,
        actual: String,
    },
    InvocationAlreadyConsumed(String),
    StaleOrOutOfOrderTransition {
        expected_step: u64,
        actual_step: u64,
    },
    AppliedBeforeIssued {
        issued_at: u64,
        applied_at: u64,
    },
    ObservationBeforeApplication {
        applied_at: u64,
        observed_at: u64,
    },
    ObservationTooEarly {
        earliest: u64,
        observed_at: u64,
    },
    ObservationAfterDeadline {
        deadline: u64,
        observed_at: u64,
    },
    PreStateMismatch {
        expected: String,
        actual: String,
    },
    CostAboveContract {
        ceiling: u64,
        actual: u64,
    },
    CostOverBudget {
        remaining: u64,
        actual: u64,
    },
    StepOverflow,
    ForecastEpisodeMismatch {
        expected: String,
        actual: String,
    },
    ForecastInvocationMismatch {
        expected: String,
        actual: String,
    },
    ForecastInterventionMismatch {
        expected: String,
        actual: String,
    },
    ForecastActionMismatch {
        expected: String,
        actual: String,
    },
    ForecastPreStateMismatch {
        expected: String,
        actual: String,
    },
    ForecastEmittedAfterInvocation {
        emitted_sequence: u64,
        invocation_sequence: u64,
    },
    ForecastOutcomeSetMismatch,
    DuplicateForecastOutcome(String),
    InvalidForecastProbability {
        outcome_id: String,
        value_bits: u64,
    },
    ForecastProbabilityMass(u64),
    ForecastDigestMismatch,
    StaleOrOutOfOrderSequence {
        expected_sequence: u64,
        actual_sequence: u64,
    },
    InvalidDigest {
        field: &'static str,
    },
    DigestMismatch {
        field: &'static str,
    },
    TraceHeadMismatch {
        expected: String,
        actual: String,
    },
}

impl Display for ProtocolError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField(field) => write!(f, "{field} must not be empty"),
            Self::InvalidManifest(reason) => write!(f, "invalid causal-twin manifest: {reason}"),
            Self::DuplicateIdentifier { field, id } => {
                write!(f, "duplicate {field} identifier: {id}")
            }
            Self::UnknownIdentifier { field, id } => {
                write!(f, "unknown {field} identifier: {id}")
            }
            Self::InvalidLoss {
                action_id,
                value_bits,
            } => {
                write!(
                    f,
                    "invalid loss for action {action_id}: {}",
                    f64::from_bits(*value_bits)
                )
            }
            Self::InvalidTieTolerance(value_bits) => {
                write!(f, "invalid tie tolerance: {}", f64::from_bits(*value_bits))
            }
            Self::EmptyCompatibilitySet => write!(f, "compatible-world set must not be empty"),
            Self::DuplicateCompatibleWorld(id) => {
                write!(f, "compatible-world set repeats world {id}")
            }
            Self::InvalidCandidateHypothesis(id) => {
                write!(
                    f,
                    "candidate claimed an undeclared mechanism hypothesis: {id}"
                )
            }
            Self::InvalidCandidateAction(id) => {
                write!(f, "candidate selected an undeclared action: {id}")
            }
            Self::UnsupportedSideEffectClass => write!(
                f,
                "transition bridge requires an explicitly world-mutating intervention"
            ),
            Self::InterventionNotApplied => {
                write!(
                    f,
                    "environment event did not apply the declared intervention"
                )
            }
            Self::EpisodeMismatch { expected, actual } => {
                write!(f, "episode mismatch: expected {expected}, got {actual}")
            }
            Self::InterventionMismatch { expected, actual } => {
                write!(
                    f,
                    "intervention mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ActionMismatch { expected, actual } => {
                write!(f, "action mismatch: expected {expected}, got {actual}")
            }
            Self::InvocationAlreadyConsumed(id) => {
                write!(f, "invocation has already been consumed: {id}")
            }
            Self::StaleOrOutOfOrderTransition {
                expected_step,
                actual_step,
            } => write!(
                f,
                "transition issued at step {actual_step}; current episode step is {expected_step}"
            ),
            Self::AppliedBeforeIssued {
                issued_at,
                applied_at,
            } => {
                write!(
                    f,
                    "transition applied at {applied_at} before issue step {issued_at}"
                )
            }
            Self::ObservationBeforeApplication {
                applied_at,
                observed_at,
            } => write!(
                f,
                "observation at step {observed_at} precedes application at step {applied_at}"
            ),
            Self::ObservationTooEarly {
                earliest,
                observed_at,
            } => write!(
                f,
                "observation at step {observed_at} arrived before earliest step {earliest}"
            ),
            Self::ObservationAfterDeadline {
                deadline,
                observed_at,
            } => write!(
                f,
                "observation at step {observed_at} missed decision deadline {deadline}"
            ),
            Self::PreStateMismatch { expected, actual } => {
                write!(
                    f,
                    "transition pre-state mismatch: expected {expected}, got {actual}"
                )
            }
            Self::CostAboveContract { ceiling, actual } => {
                write!(
                    f,
                    "charged cost {actual} exceeds contract ceiling {ceiling}"
                )
            }
            Self::CostOverBudget { remaining, actual } => {
                write!(
                    f,
                    "charged cost {actual} exceeds remaining budget {remaining}"
                )
            }
            Self::StepOverflow => write!(f, "step arithmetic overflow"),
            Self::ForecastEpisodeMismatch { expected, actual } => {
                write!(
                    f,
                    "forecast episode mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ForecastInvocationMismatch { expected, actual } => {
                write!(
                    f,
                    "forecast invocation mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ForecastInterventionMismatch { expected, actual } => {
                write!(
                    f,
                    "forecast intervention mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ForecastActionMismatch { expected, actual } => {
                write!(
                    f,
                    "forecast action mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ForecastPreStateMismatch { expected, actual } => write!(
                f,
                "forecast pre-state mismatch: expected {expected}, got {actual}"
            ),
            Self::ForecastEmittedAfterInvocation {
                emitted_sequence,
                invocation_sequence,
            } => write!(
                f,
                "forecast sequence {emitted_sequence} is not before intervention sequence {invocation_sequence}"
            ),
            Self::ForecastOutcomeSetMismatch => {
                write!(
                    f,
                    "forecast must contain exactly the declared intervention outcomes"
                )
            }
            Self::DuplicateForecastOutcome(id) => {
                write!(f, "forecast repeats outcome identifier: {id}")
            }
            Self::InvalidForecastProbability {
                outcome_id,
                value_bits,
            } => write!(
                f,
                "forecast probability for {outcome_id} is invalid: {}",
                f64::from_bits(*value_bits)
            ),
            Self::ForecastProbabilityMass(value_bits) => write!(
                f,
                "forecast probability mass is {}, expected 1",
                f64::from_bits(*value_bits)
            ),
            Self::ForecastDigestMismatch => {
                write!(
                    f,
                    "forecast digest does not match the pre-registered distribution"
                )
            }
            Self::StaleOrOutOfOrderSequence {
                expected_sequence,
                actual_sequence,
            } => write!(
                f,
                "intervention sequence {actual_sequence}; expected {expected_sequence}"
            ),
            Self::InvalidDigest { field } => {
                write!(f, "{field} must be a lowercase 64-character SHA-256 digest")
            }
            Self::DigestMismatch { field } => {
                write!(f, "{field} does not match the canonical event commitment")
            }
            Self::TraceHeadMismatch { expected, actual } => write!(
                f,
                "transition trace parent mismatch: expected {expected}, got {actual}"
            ),
        }
    }
}

impl Error for ProtocolError {}

impl CausalTwinManifest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        require_nonempty("challenge_id", &self.challenge_id)?;
        require_nonempty("mechanism_family_id", &self.mechanism_family_id)?;

        if !self.tie_tolerance.is_finite() || !(0.0..=1.0).contains(&self.tie_tolerance) {
            return Err(ProtocolError::InvalidTieTolerance(
                self.tie_tolerance.to_bits(),
            ));
        }

        if self.worlds.len() < 2 {
            return Err(ProtocolError::InvalidManifest(
                "at least two matched worlds are required",
            ));
        }

        let mut declared_variants = BTreeSet::new();
        for variant_id in &self.mechanism_variant_ids {
            require_nonempty("mechanism_variant_id", variant_id)?;
            if !declared_variants.insert(variant_id.as_str()) {
                return Err(ProtocolError::DuplicateIdentifier {
                    field: "mechanism_variant",
                    id: variant_id.clone(),
                });
            }
        }
        if declared_variants.len() < 2 {
            return Err(ProtocolError::InvalidManifest(
                "at least two mechanism variants are required",
            ));
        }

        let first = &self.worlds[0];
        require_nonempty("nuisance_digest", &first.nuisance_digest)?;
        require_nonempty(
            "initial_observation_digest",
            &first.initial_observation_digest,
        )?;
        let expected_actions = checked_action_set(&first.legal_action_ids)?;

        let mut world_ids = BTreeSet::new();
        let mut seen_variants = BTreeSet::new();
        for world in &self.worlds {
            require_nonempty("world_id", &world.world_id)?;
            require_nonempty("nuisance_digest", &world.nuisance_digest)?;
            require_nonempty(
                "initial_observation_digest",
                &world.initial_observation_digest,
            )?;
            if !world_ids.insert(world.world_id.as_str()) {
                return Err(ProtocolError::DuplicateIdentifier {
                    field: "world",
                    id: world.world_id.clone(),
                });
            }
            if world.nuisance_digest != first.nuisance_digest {
                return Err(ProtocolError::InvalidManifest(
                    "matched twins differ in their nuisance digest",
                ));
            }
            if world.initial_observation_digest != first.initial_observation_digest {
                return Err(ProtocolError::InvalidManifest(
                    "matched twins do not share the same initial observation digest",
                ));
            }
            let action_set = checked_action_set(&world.legal_action_ids)?;
            if action_set != expected_actions {
                return Err(ProtocolError::InvalidManifest(
                    "matched twins do not share the same legal action set",
                ));
            }

            if let Some(variant_id) = &world.mechanism_variant_id {
                require_nonempty("world.mechanism_variant_id", variant_id)?;
                if !declared_variants.contains(variant_id.as_str()) {
                    return Err(ProtocolError::UnknownIdentifier {
                        field: "mechanism_variant",
                        id: variant_id.clone(),
                    });
                }
                seen_variants.insert(variant_id.as_str());
            }

            if world.loss_by_action.len() != expected_actions.len() {
                return Err(ProtocolError::InvalidManifest(
                    "each world must define exactly one loss for every legal action",
                ));
            }
            for action_id in &expected_actions {
                let loss = world.loss_by_action.get(action_id).ok_or_else(|| {
                    ProtocolError::UnknownIdentifier {
                        field: "world_loss_action",
                        id: action_id.clone(),
                    }
                })?;
                if !loss.is_finite() || !(0.0..=1.0).contains(loss) {
                    return Err(ProtocolError::InvalidLoss {
                        action_id: action_id.clone(),
                        value_bits: loss.to_bits(),
                    });
                }
            }
        }
        if seen_variants.len() < 2 {
            return Err(ProtocolError::InvalidManifest(
                "the manifest must instantiate at least two declared mechanism variants",
            ));
        }
        Ok(())
    }

    /// Returns only the candidate-visible initial view. The manifest itself
    /// contains evaluator truth and must not cross the process boundary.
    pub fn candidate_view(&self) -> Result<CandidateView, ProtocolError> {
        self.validate()?;
        let first = &self.worlds[0];
        let mut actions = first.legal_action_ids.clone();
        actions.sort();
        let mut hypotheses = self.mechanism_variant_ids.clone();
        hypotheses.sort();
        Ok(CandidateView {
            challenge_id: self.challenge_id.clone(),
            initial_observation_digest: first.initial_observation_digest.clone(),
            mechanism_hypothesis_ids: hypotheses,
            legal_action_ids: actions,
        })
    }
}

fn require_nonempty(field: &'static str, value: &str) -> Result<(), ProtocolError> {
    if value.trim().is_empty() {
        return Err(ProtocolError::EmptyField(field));
    }
    Ok(())
}

fn checked_action_set(actions: &[String]) -> Result<BTreeSet<String>, ProtocolError> {
    if actions.is_empty() {
        return Err(ProtocolError::InvalidManifest(
            "at least one legal action is required",
        ));
    }
    let mut set = BTreeSet::new();
    for action in actions {
        require_nonempty("legal_action_id", action)?;
        if !set.insert(action.clone()) {
            return Err(ProtocolError::DuplicateIdentifier {
                field: "legal_action",
                id: action.clone(),
            });
        }
    }
    Ok(set)
}

pub fn score_candidate_claim(
    manifest: &CausalTwinManifest,
    compatible_world_ids: &[String],
    claim: &CandidateClaim,
) -> Result<CausalTwinScore, ProtocolError> {
    manifest.validate()?;
    if compatible_world_ids.is_empty() {
        return Err(ProtocolError::EmptyCompatibilitySet);
    }

    let declared_variants: BTreeSet<&str> = manifest
        .mechanism_variant_ids
        .iter()
        .map(String::as_str)
        .collect();
    let mut claimed_variants = BTreeSet::new();
    for variant_id in &claim.retained_mechanism_variant_ids {
        if !declared_variants.contains(variant_id.as_str()) {
            return Err(ProtocolError::InvalidCandidateHypothesis(
                variant_id.clone(),
            ));
        }
        if !claimed_variants.insert(variant_id.as_str()) {
            return Err(ProtocolError::DuplicateIdentifier {
                field: "candidate_mechanism_hypothesis",
                id: variant_id.clone(),
            });
        }
    }
    if let Some(action_id) = &claim.selected_action_id
        && !manifest.worlds[0]
            .legal_action_ids
            .iter()
            .any(|legal| legal == action_id)
    {
        return Err(ProtocolError::InvalidCandidateAction(action_id.clone()));
    }

    let mut compatible_ids = BTreeSet::new();
    let mut compatible_worlds = Vec::with_capacity(compatible_world_ids.len());
    for world_id in compatible_world_ids {
        if !compatible_ids.insert(world_id.as_str()) {
            return Err(ProtocolError::DuplicateCompatibleWorld(world_id.clone()));
        }
        let world = manifest
            .worlds
            .iter()
            .find(|world| world.world_id == *world_id)
            .ok_or_else(|| ProtocolError::UnknownIdentifier {
                field: "compatible_world",
                id: world_id.clone(),
            })?;
        compatible_worlds.push(world);
    }

    let mut compatible_variants = BTreeSet::new();
    let mut out_of_family_possible = false;
    let mut common_optimal: Option<BTreeSet<String>> = None;
    let mut per_world_regret = Vec::new();
    let mut known_regrets = Vec::new();

    for world in &compatible_worlds {
        match &world.mechanism_variant_id {
            Some(variant_id) => {
                compatible_variants.insert(variant_id.clone());
            }
            None => out_of_family_possible = true,
        }

        let best_loss = world
            .loss_by_action
            .values()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let world_optimal: BTreeSet<String> = world
            .loss_by_action
            .iter()
            .filter(|(_, loss)| **loss <= best_loss + manifest.tie_tolerance)
            .map(|(action_id, _)| action_id.clone())
            .collect();

        if let Some(existing) = &mut common_optimal {
            existing.retain(|action_id| world_optimal.contains(action_id));
        } else {
            common_optimal = Some(world_optimal);
        }

        if let Some(action_id) = &claim.selected_action_id {
            let selected_loss = world.loss_by_action[action_id];
            let regret = (selected_loss - best_loss).max(0.0);
            per_world_regret.push(WorldRegret {
                world_id: world.world_id.clone(),
                mechanism_variant_id: world.mechanism_variant_id.clone(),
                regret,
            });
            if world.mechanism_variant_id.is_some() {
                known_regrets.push(regret);
            }
        }
    }

    let compatible_mechanism_variant_ids: Vec<String> =
        compatible_variants.iter().cloned().collect();
    let retained_true_mechanism_count = compatible_variants
        .iter()
        .filter(|variant| claimed_variants.contains(variant.as_str()))
        .count();
    let mechanism_set_coverage = if compatible_variants.is_empty() {
        None
    } else {
        Some(retained_true_mechanism_count as f64 / compatible_variants.len() as f64)
    };

    let false_unique_claim = if claim.retained_mechanism_variant_ids.len() == 1 {
        let claimed = &claim.retained_mechanism_variant_ids[0];
        out_of_family_possible
            || compatible_variants.len() != 1
            || !compatible_variants.contains(claimed)
    } else {
        false
    };

    let common_optimal_action_ids: Vec<String> = if out_of_family_possible {
        // A sampled OOD representative cannot close the unknown mechanism set.
        // Do not publish an apparent common optimum as a robust conclusion.
        Vec::new()
    } else {
        common_optimal.unwrap_or_default().into_iter().collect()
    };
    let action_equivalence = if out_of_family_possible {
        ActionEquivalence::Unresolved
    } else if common_optimal_action_ids.is_empty() {
        ActionEquivalence::DecisionSensitive
    } else {
        ActionEquivalence::ActionEquivalent
    };

    let selected_action_is_common_optimal = if out_of_family_possible {
        None
    } else {
        claim
            .selected_action_id
            .as_ref()
            .map(|action_id| common_optimal_action_ids.contains(action_id))
    };

    let (worst_case_action_regret, mean_action_regret) =
        if out_of_family_possible || per_world_regret.is_empty() {
            (None, None)
        } else {
            let worst = known_regrets.iter().copied().fold(0.0, f64::max);
            let mean = known_regrets.iter().sum::<f64>() / known_regrets.len() as f64;
            (Some(worst), Some(mean))
        };

    Ok(CausalTwinScore {
        action_equivalence,
        compatible_world_count: compatible_worlds.len(),
        compatible_mechanism_variant_ids,
        retained_true_mechanism_count,
        mechanism_set_coverage,
        false_unique_claim,
        common_optimal_action_ids,
        selected_action_is_common_optimal,
        worst_case_action_regret,
        mean_action_regret,
        per_world_regret,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideEffectClass {
    ReadOnly,
    WorldMutating,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterventionContract {
    pub episode_id: String,
    pub intervention_id: String,
    pub action_id: String,
    pub side_effect_class: SideEffectClass,
    pub cost_ceiling_units: u64,
    pub minimum_result_delay_steps: u64,
    pub decision_deadline_step: u64,
    /// Candidate-visible outcome vocabulary for this intervention.
    pub allowed_outcome_ids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpisodeProgress {
    pub episode_id: String,
    pub current_step: u64,
    /// Next globally ordered event sequence accepted for this episode.
    pub next_event_sequence: u64,
    /// Current SHA-256 hash-chain head for this episode's accepted transitions.
    pub trace_head_sha256: String,
    pub current_observation_digest: String,
    pub remaining_cost_units: u64,
    pub consumed_invocation_ids: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OutcomeProbability {
    pub outcome_id: String,
    pub probability: f64,
}

/// Candidate-authored forecast recorded before the environment accepts the
/// corresponding state-changing intervention.
///
/// The runner must independently verify the emission sequence against its append-only event log;
/// the adapter's numeric ordering check is not proof that the candidate
/// actually emitted the forecast before seeing the intervention result.
#[derive(Clone, Debug, PartialEq)]
pub struct InterventionForecast {
    pub episode_id: String,
    pub invocation_id: String,
    pub intervention_id: String,
    pub action_id: String,
    /// Digest of the exact candidate-visible state on which this forecast was based.
    pub pre_observation_digest: String,
    pub emitted_at_step: u64,
    pub emitted_sequence: u64,
    pub probabilities: Vec<OutcomeProbability>,
}

/// Candidate-visible F6 observation projection used for stable hashing.
/// Callers map the concrete GameBench observation fields into this type;
/// hidden evaluator mechanics are deliberately absent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F6ObservationSnapshot {
    pub position_x: u64,
    pub position_y: u64,
    pub north_gate_open: bool,
    pub east_gate_open: bool,
    pub switch_available: bool,
    pub remaining_actions: u64,
}

/// Domain-separated digest of the candidate-visible F6 observation.
pub fn f6_observation_sha256(observation: &F6ObservationSnapshot) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"luminous-gamebench-f6-observation-v1\0");
    hasher.update(observation.position_x.to_be_bytes());
    hasher.update(observation.position_y.to_be_bytes());
    hasher.update([
        u8::from(observation.north_gate_open),
        u8::from(observation.east_gate_open),
        u8::from(observation.switch_available),
    ]);
    hasher.update(observation.remaining_actions.to_be_bytes());
    finish_sha256(hasher)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvironmentTransitionEvent {
    /// Produced by the environment executor, not by the candidate.
    pub episode_id: String,
    pub invocation_id: String,
    pub intervention_id: String,
    pub action_id: String,
    pub side_effect_class: SideEffectClass,
    /// True only when the environment reports that the requested mechanism
    /// intervention actually changed the world under its preconditions.
    pub intervention_applied: bool,
    pub issued_at_step: u64,
    /// Position of this intervention in the canonical episode event stream.
    pub issued_sequence: u64,
    pub previous_trace_digest: String,
    /// SHA-256 commitment to the candidate-authored forecast distribution.
    pub forecast_sha256: String,
    pub applied_at_step: u64,
    pub observed_at_step: u64,
    pub before_observation_digest: String,
    pub after_observation_digest: String,
    pub outcome_id: String,
    pub actual_cost_units: u64,
    /// Canonical event and hash-chain commitments are recomputed by the
    /// validator. These hashes do not authenticate the event producer.
    pub environment_event_digest: String,
    pub transition_trace_digest: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransitionReceipt {
    pub episode_id: String,
    pub invocation_id: String,
    pub intervention_id: String,
    pub action_id: String,
    pub intervention_applied: bool,
    pub issued_at_step: u64,
    pub applied_at_step: u64,
    pub observed_at_step: u64,
    pub previous_trace_digest: String,
    pub forecast_sha256: String,
    pub before_observation_digest: String,
    pub after_observation_digest: String,
    pub outcome_id: String,
    pub charged_cost_units: u64,
    /// Unnormalised multiclass Brier score: sum_k (p_k - 1[y=k])^2.
    /// It lies in [0, 2], with lower values better; it is not divided by
    /// the number of declared outcomes.
    pub forecast_brier_score: f64,
    pub environment_event_digest: String,
    pub transition_trace_digest: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransitionApplication {
    pub next_progress: EpisodeProgress,
    pub receipt: TransitionReceipt,
}

/// Scores a pre-registered multiclass forecast using the unnormalised
/// Brier sum over the complete declared outcome vocabulary.
fn score_intervention_forecast(
    contract: &InterventionContract,
    forecast: &InterventionForecast,
    event: &EnvironmentTransitionEvent,
) -> Result<f64, ProtocolError> {
    if forecast.episode_id != event.episode_id {
        return Err(ProtocolError::ForecastEpisodeMismatch {
            expected: event.episode_id.clone(),
            actual: forecast.episode_id.clone(),
        });
    }
    if forecast.invocation_id != event.invocation_id {
        return Err(ProtocolError::ForecastInvocationMismatch {
            expected: event.invocation_id.clone(),
            actual: forecast.invocation_id.clone(),
        });
    }
    if forecast.intervention_id != event.intervention_id {
        return Err(ProtocolError::ForecastInterventionMismatch {
            expected: event.intervention_id.clone(),
            actual: forecast.intervention_id.clone(),
        });
    }
    if forecast.action_id != event.action_id {
        return Err(ProtocolError::ForecastActionMismatch {
            expected: event.action_id.clone(),
            actual: forecast.action_id.clone(),
        });
    }
    validate_sha256(
        "forecast.pre_observation_digest",
        &forecast.pre_observation_digest,
    )?;
    if forecast.pre_observation_digest != event.before_observation_digest {
        return Err(ProtocolError::ForecastPreStateMismatch {
            expected: event.before_observation_digest.clone(),
            actual: forecast.pre_observation_digest.clone(),
        });
    }
    if forecast.emitted_at_step > event.issued_at_step {
        return Err(ProtocolError::ForecastEmittedAfterInvocation {
            emitted_sequence: forecast.emitted_sequence,
            invocation_sequence: event.issued_sequence,
        });
    }
    if forecast.emitted_sequence >= event.issued_sequence {
        return Err(ProtocolError::ForecastEmittedAfterInvocation {
            emitted_sequence: forecast.emitted_sequence,
            invocation_sequence: event.issued_sequence,
        });
    }

    let declared: BTreeSet<&str> = contract
        .allowed_outcome_ids
        .iter()
        .map(String::as_str)
        .collect();
    let mut seen = BTreeSet::new();
    let mut total = 0.0;
    for item in &forecast.probabilities {
        if !declared.contains(item.outcome_id.as_str()) {
            return Err(ProtocolError::ForecastOutcomeSetMismatch);
        }
        if !seen.insert(item.outcome_id.as_str()) {
            return Err(ProtocolError::DuplicateForecastOutcome(
                item.outcome_id.clone(),
            ));
        }
        if !item.probability.is_finite() || !(0.0..=1.0).contains(&item.probability) {
            return Err(ProtocolError::InvalidForecastProbability {
                outcome_id: item.outcome_id.clone(),
                value_bits: item.probability.to_bits(),
            });
        }
        total += item.probability;
    }
    if seen != declared {
        return Err(ProtocolError::ForecastOutcomeSetMismatch);
    }
    if !total.is_finite() || (total - 1.0).abs() > LOSS_TOLERANCE {
        return Err(ProtocolError::ForecastProbabilityMass(total.to_bits()));
    }

    let mut brier = 0.0;
    for item in &forecast.probabilities {
        let observed = if item.outcome_id == event.outcome_id {
            1.0
        } else {
            0.0
        };
        let error = item.probability - observed;
        brier += error * error;
    }
    Ok(brier)
}

/// SHA-256 genesis commitment for an episode's transition hash chain.
pub fn initial_trace_head_sha256(episode_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"luminous-gamebench-transition-genesis-v1\0");
    update_len_prefixed(&mut hasher, episode_id.as_bytes());
    finish_sha256(hasher)
}

/// Canonical SHA-256 of a pre-registered candidate forecast. Probability
/// entries are sorted by outcome ID so equivalent distributions have one digest.
pub fn canonical_forecast_sha256(forecast: &InterventionForecast) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"luminous-gamebench-intervention-forecast-v1\0");
    update_len_prefixed(&mut hasher, forecast.episode_id.as_bytes());
    update_len_prefixed(&mut hasher, forecast.invocation_id.as_bytes());
    update_len_prefixed(&mut hasher, forecast.intervention_id.as_bytes());
    update_len_prefixed(&mut hasher, forecast.action_id.as_bytes());
    update_len_prefixed(&mut hasher, forecast.pre_observation_digest.as_bytes());
    hasher.update(forecast.emitted_at_step.to_be_bytes());
    hasher.update(forecast.emitted_sequence.to_be_bytes());
    let mut probabilities: Vec<_> = forecast.probabilities.iter().collect();
    probabilities.sort_by(|left, right| left.outcome_id.cmp(&right.outcome_id));
    hasher.update((probabilities.len() as u64).to_be_bytes());
    for probability in probabilities {
        update_len_prefixed(&mut hasher, probability.outcome_id.as_bytes());
        hasher.update(probability.probability.to_bits().to_be_bytes());
    }
    finish_sha256(hasher)
}

/// Seal an environment-produced event and bind it to the pre-registered
/// candidate forecast. These deterministic commitments detect mutation and
/// replay; they do not authenticate the producer or simulator execution.
pub fn seal_transition_event(
    progress: &EpisodeProgress,
    forecast: &InterventionForecast,
    mut event: EnvironmentTransitionEvent,
) -> EnvironmentTransitionEvent {
    event.previous_trace_digest = progress.trace_head_sha256.clone();
    event.forecast_sha256 = canonical_forecast_sha256(forecast);
    event.environment_event_digest = canonical_transition_event_sha256(&event);
    event.transition_trace_digest = transition_chain_sha256(
        &event.previous_trace_digest,
        &event.environment_event_digest,
    );
    event
}

/// Canonical, domain-separated SHA-256 over all transition semantics except
/// the event and resulting chain digests themselves.
pub fn canonical_transition_event_sha256(event: &EnvironmentTransitionEvent) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"luminous-gamebench-transition-event-v1\0");
    update_len_prefixed(&mut hasher, event.episode_id.as_bytes());
    update_len_prefixed(&mut hasher, event.invocation_id.as_bytes());
    update_len_prefixed(&mut hasher, event.intervention_id.as_bytes());
    update_len_prefixed(&mut hasher, event.action_id.as_bytes());
    hasher.update([match event.side_effect_class {
        SideEffectClass::ReadOnly => 0,
        SideEffectClass::WorldMutating => 1,
        SideEffectClass::Unknown => 2,
    }]);
    hasher.update([u8::from(event.intervention_applied)]);
    hasher.update(event.issued_at_step.to_be_bytes());
    hasher.update(event.issued_sequence.to_be_bytes());
    update_len_prefixed(&mut hasher, event.previous_trace_digest.as_bytes());
    update_len_prefixed(&mut hasher, event.forecast_sha256.as_bytes());
    hasher.update(event.applied_at_step.to_be_bytes());
    hasher.update(event.observed_at_step.to_be_bytes());
    update_len_prefixed(&mut hasher, event.before_observation_digest.as_bytes());
    update_len_prefixed(&mut hasher, event.after_observation_digest.as_bytes());
    update_len_prefixed(&mut hasher, event.outcome_id.as_bytes());
    hasher.update(event.actual_cost_units.to_be_bytes());
    finish_sha256(hasher)
}

/// Hash-chain link from the previous accepted trace head to this event digest.
pub fn transition_chain_sha256(previous_trace_digest: &str, event_digest: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"luminous-gamebench-transition-chain-v1\0");
    update_len_prefixed(&mut hasher, previous_trace_digest.as_bytes());
    update_len_prefixed(&mut hasher, event_digest.as_bytes());
    finish_sha256(hasher)
}

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn finish_sha256(hasher: Sha256) -> String {
    let digest = hasher.finalize();
    let mut output = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        write!(&mut output, "{byte:02x}").expect("writing to String cannot fail");
    }
    output
}

fn validate_sha256(field: &'static str, value: &str) -> Result<(), ProtocolError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(ProtocolError::InvalidDigest { field });
    }
    Ok(())
}

/// Validates and applies one environment-produced world mutation.
///
/// This checks protocol consistency, resource accounting and monotonic state
/// progression. It does not prove that the event digest is authentic or that
/// the simulator executed the claimed physics. The trusted environment runner
/// must independently verify its event stream before calling this function.
pub fn validate_and_apply_transition(
    contract: &InterventionContract,
    progress: &EpisodeProgress,
    forecast: &InterventionForecast,
    event: &EnvironmentTransitionEvent,
) -> Result<TransitionApplication, ProtocolError> {
    require_nonempty("contract.episode_id", &contract.episode_id)?;
    require_nonempty("contract.intervention_id", &contract.intervention_id)?;
    require_nonempty("contract.action_id", &contract.action_id)?;
    require_nonempty("progress.episode_id", &progress.episode_id)?;
    require_nonempty(
        "progress.current_observation_digest",
        &progress.current_observation_digest,
    )?;
    validate_sha256(
        "progress.current_observation_digest",
        &progress.current_observation_digest,
    )?;
    require_nonempty("progress.trace_head_sha256", &progress.trace_head_sha256)?;
    validate_sha256("progress.trace_head_sha256", &progress.trace_head_sha256)?;
    require_nonempty("event.invocation_id", &event.invocation_id)?;
    require_nonempty("event.outcome_id", &event.outcome_id)?;
    if contract.allowed_outcome_ids.is_empty() {
        return Err(ProtocolError::InvalidManifest(
            "intervention outcome vocabulary must not be empty",
        ));
    }
    let mut allowed_outcomes = BTreeSet::new();
    for outcome_id in &contract.allowed_outcome_ids {
        require_nonempty("contract.allowed_outcome_id", outcome_id)?;
        if !allowed_outcomes.insert(outcome_id.as_str()) {
            return Err(ProtocolError::DuplicateIdentifier {
                field: "intervention_outcome",
                id: outcome_id.clone(),
            });
        }
    }
    if !allowed_outcomes.contains(event.outcome_id.as_str()) {
        return Err(ProtocolError::UnknownIdentifier {
            field: "intervention_outcome",
            id: event.outcome_id.clone(),
        });
    }
    require_nonempty(
        "event.before_observation_digest",
        &event.before_observation_digest,
    )?;
    validate_sha256(
        "event.before_observation_digest",
        &event.before_observation_digest,
    )?;
    require_nonempty(
        "event.after_observation_digest",
        &event.after_observation_digest,
    )?;
    validate_sha256(
        "event.after_observation_digest",
        &event.after_observation_digest,
    )?;
    require_nonempty("event.previous_trace_digest", &event.previous_trace_digest)?;
    require_nonempty(
        "event.environment_event_digest",
        &event.environment_event_digest,
    )?;
    require_nonempty(
        "event.transition_trace_digest",
        &event.transition_trace_digest,
    )?;

    if contract.side_effect_class != SideEffectClass::WorldMutating
        || event.side_effect_class != SideEffectClass::WorldMutating
    {
        return Err(ProtocolError::UnsupportedSideEffectClass);
    }
    if !event.intervention_applied {
        return Err(ProtocolError::InterventionNotApplied);
    }
    if contract.episode_id != progress.episode_id {
        return Err(ProtocolError::EpisodeMismatch {
            expected: contract.episode_id.clone(),
            actual: progress.episode_id.clone(),
        });
    }
    if event.episode_id != progress.episode_id {
        return Err(ProtocolError::EpisodeMismatch {
            expected: progress.episode_id.clone(),
            actual: event.episode_id.clone(),
        });
    }
    if event.intervention_id != contract.intervention_id {
        return Err(ProtocolError::InterventionMismatch {
            expected: contract.intervention_id.clone(),
            actual: event.intervention_id.clone(),
        });
    }
    if event.action_id != contract.action_id {
        return Err(ProtocolError::ActionMismatch {
            expected: contract.action_id.clone(),
            actual: event.action_id.clone(),
        });
    }
    if progress
        .consumed_invocation_ids
        .contains(&event.invocation_id)
    {
        return Err(ProtocolError::InvocationAlreadyConsumed(
            event.invocation_id.clone(),
        ));
    }
    if event.issued_at_step != progress.current_step {
        return Err(ProtocolError::StaleOrOutOfOrderTransition {
            expected_step: progress.current_step,
            actual_step: event.issued_at_step,
        });
    }
    if event.issued_sequence != progress.next_event_sequence {
        return Err(ProtocolError::StaleOrOutOfOrderSequence {
            expected_sequence: progress.next_event_sequence,
            actual_sequence: event.issued_sequence,
        });
    }
    if event.previous_trace_digest != progress.trace_head_sha256 {
        return Err(ProtocolError::TraceHeadMismatch {
            expected: progress.trace_head_sha256.clone(),
            actual: event.previous_trace_digest.clone(),
        });
    }
    if event.applied_at_step < event.issued_at_step {
        return Err(ProtocolError::AppliedBeforeIssued {
            issued_at: event.issued_at_step,
            applied_at: event.applied_at_step,
        });
    }
    if event.observed_at_step < event.applied_at_step {
        return Err(ProtocolError::ObservationBeforeApplication {
            applied_at: event.applied_at_step,
            observed_at: event.observed_at_step,
        });
    }
    let earliest_observation = event
        .applied_at_step
        .checked_add(contract.minimum_result_delay_steps)
        .ok_or(ProtocolError::StepOverflow)?;
    if event.observed_at_step < earliest_observation {
        return Err(ProtocolError::ObservationTooEarly {
            earliest: earliest_observation,
            observed_at: event.observed_at_step,
        });
    }
    if event.observed_at_step > contract.decision_deadline_step {
        return Err(ProtocolError::ObservationAfterDeadline {
            deadline: contract.decision_deadline_step,
            observed_at: event.observed_at_step,
        });
    }
    if event.before_observation_digest != progress.current_observation_digest {
        return Err(ProtocolError::PreStateMismatch {
            expected: progress.current_observation_digest.clone(),
            actual: event.before_observation_digest.clone(),
        });
    }
    if event.actual_cost_units > contract.cost_ceiling_units {
        return Err(ProtocolError::CostAboveContract {
            ceiling: contract.cost_ceiling_units,
            actual: event.actual_cost_units,
        });
    }
    if event.actual_cost_units > progress.remaining_cost_units {
        return Err(ProtocolError::CostOverBudget {
            remaining: progress.remaining_cost_units,
            actual: event.actual_cost_units,
        });
    }

    let forecast_brier_score = score_intervention_forecast(contract, forecast, event)?;
    let forecast_sha256 = canonical_forecast_sha256(forecast);
    if event.forecast_sha256 != forecast_sha256 {
        return Err(ProtocolError::ForecastDigestMismatch);
    }
    validate_sha256("event.forecast_sha256", &event.forecast_sha256)?;
    validate_sha256(
        "event.environment_event_digest",
        &event.environment_event_digest,
    )?;
    validate_sha256(
        "event.transition_trace_digest",
        &event.transition_trace_digest,
    )?;
    let expected_event_digest = canonical_transition_event_sha256(event);
    if event.environment_event_digest != expected_event_digest {
        return Err(ProtocolError::DigestMismatch {
            field: "event.environment_event_digest",
        });
    }
    let expected_trace_digest = transition_chain_sha256(
        &event.previous_trace_digest,
        &event.environment_event_digest,
    );
    if event.transition_trace_digest != expected_trace_digest {
        return Err(ProtocolError::DigestMismatch {
            field: "event.transition_trace_digest",
        });
    }

    let mut next_progress = progress.clone();
    next_progress.current_step = event.observed_at_step;
    next_progress.next_event_sequence = event
        .issued_sequence
        .checked_add(1)
        .ok_or(ProtocolError::StepOverflow)?;
    next_progress.trace_head_sha256 = event.transition_trace_digest.clone();
    next_progress.current_observation_digest = event.after_observation_digest.clone();
    next_progress.remaining_cost_units -= event.actual_cost_units;
    next_progress
        .consumed_invocation_ids
        .insert(event.invocation_id.clone());

    let receipt = TransitionReceipt {
        episode_id: event.episode_id.clone(),
        invocation_id: event.invocation_id.clone(),
        intervention_id: event.intervention_id.clone(),
        action_id: event.action_id.clone(),
        intervention_applied: event.intervention_applied,
        issued_at_step: event.issued_at_step,
        applied_at_step: event.applied_at_step,
        observed_at_step: event.observed_at_step,
        previous_trace_digest: event.previous_trace_digest.clone(),
        forecast_sha256,
        before_observation_digest: event.before_observation_digest.clone(),
        after_observation_digest: event.after_observation_digest.clone(),
        outcome_id: event.outcome_id.clone(),
        charged_cost_units: event.actual_cost_units,
        forecast_brier_score,
        environment_event_digest: event.environment_event_digest.clone(),
        transition_trace_digest: event.transition_trace_digest.clone(),
    };

    Ok(TransitionApplication {
        next_progress,
        receipt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world(world_id: &str, variant: Option<&str>, north_loss: f64, east_loss: f64) -> TwinWorld {
        TwinWorld {
            world_id: world_id.into(),
            mechanism_variant_id: variant.map(str::to_owned),
            nuisance_digest: "nuisance-sha256".into(),
            initial_observation_digest: "initial-observation-sha256".into(),
            legal_action_ids: vec!["north".into(), "east".into()],
            loss_by_action: BTreeMap::from([
                ("north".into(), north_loss),
                ("east".into(), east_loss),
            ]),
        }
    }

    fn manifest(decision_sensitive: bool) -> CausalTwinManifest {
        CausalTwinManifest {
            challenge_id: "switch-gate-001".into(),
            mechanism_family_id: "switch-topology".into(),
            mechanism_variant_ids: vec!["opens_north".into(), "opens_east".into()],
            tie_tolerance: LOSS_TOLERANCE,
            worlds: vec![
                world("world-north", Some("opens_north"), 0.0, 1.0),
                if decision_sensitive {
                    world("world-east", Some("opens_east"), 1.0, 0.0)
                } else {
                    world("world-east", Some("opens_east"), 0.0, 1.0)
                },
            ],
        }
    }

    fn ids(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn snapshot(north_open: bool, east_open: bool) -> F6ObservationSnapshot {
        F6ObservationSnapshot {
            position_x: 1,
            position_y: 1,
            north_gate_open: north_open,
            east_gate_open: east_open,
            switch_available: !north_open && !east_open,
            remaining_actions: if north_open || east_open { 7 } else { 8 },
        }
    }

    fn observation_digest(north_open: bool, east_open: bool) -> String {
        f6_observation_sha256(&snapshot(north_open, east_open))
    }

    fn contract() -> InterventionContract {
        InterventionContract {
            episode_id: "episode-1".into(),
            intervention_id: "pull-switch".into(),
            action_id: "use-switch".into(),
            side_effect_class: SideEffectClass::WorldMutating,
            cost_ceiling_units: 2,
            minimum_result_delay_steps: 1,
            decision_deadline_step: 8,
            allowed_outcome_ids: ids(&["north-gate-open", "east-gate-open"]),
        }
    }

    fn progress() -> EpisodeProgress {
        EpisodeProgress {
            episode_id: "episode-1".into(),
            current_step: 0,
            next_event_sequence: 1,
            trace_head_sha256: initial_trace_head_sha256("episode-1"),
            current_observation_digest: observation_digest(false, false),
            remaining_cost_units: 3,
            consumed_invocation_ids: BTreeSet::new(),
        }
    }

    fn event() -> EnvironmentTransitionEvent {
        let event = EnvironmentTransitionEvent {
            episode_id: "episode-1".into(),
            invocation_id: "invocation-1".into(),
            intervention_id: "pull-switch".into(),
            action_id: "use-switch".into(),
            side_effect_class: SideEffectClass::WorldMutating,
            intervention_applied: true,
            issued_at_step: 0,
            issued_sequence: 1,
            previous_trace_digest: String::new(),
            forecast_sha256: String::new(),
            applied_at_step: 0,
            observed_at_step: 1,
            before_observation_digest: observation_digest(false, false),
            after_observation_digest: observation_digest(true, false),
            outcome_id: "north-gate-open".into(),
            actual_cost_units: 2,
            environment_event_digest: String::new(),
            transition_trace_digest: String::new(),
        };
        seal_transition_event(&progress(), &forecast(), event)
    }

    fn forecast() -> InterventionForecast {
        InterventionForecast {
            episode_id: "episode-1".into(),
            invocation_id: "invocation-1".into(),
            intervention_id: "pull-switch".into(),
            action_id: "use-switch".into(),
            pre_observation_digest: observation_digest(false, false),
            emitted_at_step: 0,
            emitted_sequence: 0,
            probabilities: vec![
                OutcomeProbability {
                    outcome_id: "north-gate-open".into(),
                    probability: 0.7,
                },
                OutcomeProbability {
                    outcome_id: "east-gate-open".into(),
                    probability: 0.3,
                },
            ],
        }
    }

    #[test]
    fn matched_twins_share_initial_observation_and_candidate_view_hides_world_truth() {
        let manifest = manifest(true);
        manifest.validate().expect("valid matched twins");
        let view = manifest.candidate_view().expect("candidate view");
        assert_eq!(
            view.initial_observation_digest,
            "initial-observation-sha256"
        );
        assert_eq!(
            view.mechanism_hypothesis_ids,
            ids(&["opens_east", "opens_north"])
        );
        assert_eq!(view.legal_action_ids, ids(&["east", "north"]));
        assert!(!format!("{view:?}").contains("world-north"));
    }

    #[test]
    fn action_equivalence_does_not_require_mechanism_identification() {
        let manifest = manifest(false);
        let score = score_candidate_claim(
            &manifest,
            &ids(&["world-north", "world-east"]),
            &CandidateClaim {
                retained_mechanism_variant_ids: ids(&["opens_north", "opens_east"]),
                selected_action_id: Some("north".into()),
            },
        )
        .expect("score compatible worlds");

        assert_eq!(
            score.action_equivalence,
            ActionEquivalence::ActionEquivalent
        );
        assert_eq!(score.common_optimal_action_ids, ids(&["north"]));
        assert_eq!(score.selected_action_is_common_optimal, Some(true));
        assert!(!score.false_unique_claim);
        assert_eq!(score.worst_case_action_regret, Some(0.0));
    }

    #[test]
    fn decision_sensitive_twins_have_no_common_optimal_action() {
        let manifest = manifest(true);
        let score = score_candidate_claim(
            &manifest,
            &ids(&["world-north", "world-east"]),
            &CandidateClaim {
                retained_mechanism_variant_ids: ids(&["opens_north", "opens_east"]),
                selected_action_id: Some("north".into()),
            },
        )
        .expect("score decision-sensitive worlds");

        assert_eq!(
            score.action_equivalence,
            ActionEquivalence::DecisionSensitive
        );
        assert!(score.common_optimal_action_ids.is_empty());
        assert_eq!(score.selected_action_is_common_optimal, Some(false));
        assert_eq!(score.worst_case_action_regret, Some(1.0));
        assert_eq!(score.mean_action_regret, Some(0.5));
    }

    #[test]
    fn singleton_claim_on_ambiguous_support_is_false_unique() {
        let score = score_candidate_claim(
            &manifest(true),
            &ids(&["world-north", "world-east"]),
            &CandidateClaim {
                retained_mechanism_variant_ids: ids(&["opens_north"]),
                selected_action_id: None,
            },
        )
        .expect("score singleton claim");
        assert!(score.false_unique_claim);
        assert_eq!(score.mechanism_set_coverage, Some(0.5));
    }

    #[test]
    fn out_of_family_support_forces_unresolved() {
        let mut manifest = manifest(true);
        manifest.worlds.push(world("world-other", None, 0.0, 1.0));
        let score = score_candidate_claim(
            &manifest,
            &ids(&["world-north", "world-other"]),
            &CandidateClaim {
                retained_mechanism_variant_ids: ids(&["opens_north"]),
                selected_action_id: Some("north".into()),
            },
        )
        .expect("score open-world support");
        assert_eq!(score.action_equivalence, ActionEquivalence::Unresolved);
        assert!(score.false_unique_claim);
        assert_eq!(score.selected_action_is_common_optimal, None);
        assert!(score.common_optimal_action_ids.is_empty());
        assert_eq!(score.worst_case_action_regret, None);
    }

    #[test]
    fn manifest_rejects_mismatched_initial_observation() {
        let mut manifest = manifest(true);
        manifest.worlds[1].initial_observation_digest = "different-observation".into();
        assert!(matches!(
            manifest.validate(),
            Err(ProtocolError::InvalidManifest(_))
        ));
    }

    #[test]
    fn manifest_rejects_mismatched_nuisance_digest() {
        let mut manifest = manifest(true);
        manifest.worlds[1].nuisance_digest = "different-nuisance".into();
        assert!(matches!(
            manifest.validate(),
            Err(ProtocolError::InvalidManifest(_))
        ));
    }

    #[test]
    fn manifest_rejects_duplicate_action_ids() {
        let mut manifest = manifest(true);
        manifest.worlds[0].legal_action_ids = vec!["north".into(), "north".into()];
        assert!(matches!(
            manifest.validate(),
            Err(ProtocolError::DuplicateIdentifier { .. })
        ));
    }

    #[test]
    fn candidate_claim_rejects_unknown_action() {
        assert!(matches!(
            score_candidate_claim(
                &manifest(true),
                &ids(&["world-north"]),
                &CandidateClaim {
                    retained_mechanism_variant_ids: ids(&["opens_north"]),
                    selected_action_id: Some("teleport".into()),
                },
            ),
            Err(ProtocolError::InvalidCandidateAction(_))
        ));
    }

    #[test]
    fn candidate_claim_rejects_unknown_mechanism() {
        assert!(matches!(
            score_candidate_claim(
                &manifest(true),
                &ids(&["world-north"]),
                &CandidateClaim {
                    retained_mechanism_variant_ids: ids(&["opens_west"]),
                    selected_action_id: None,
                },
            ),
            Err(ProtocolError::InvalidCandidateHypothesis(_))
        ));
    }

    #[test]
    fn compatible_world_set_rejects_duplicates_and_unknowns() {
        let manifest = manifest(true);
        let claim = CandidateClaim {
            retained_mechanism_variant_ids: Vec::new(),
            selected_action_id: None,
        };
        assert!(matches!(
            score_candidate_claim(&manifest, &ids(&["world-north", "world-north"]), &claim),
            Err(ProtocolError::DuplicateCompatibleWorld(_))
        ));
        assert!(matches!(
            score_candidate_claim(&manifest, &ids(&["missing-world"]), &claim),
            Err(ProtocolError::UnknownIdentifier { .. })
        ));
    }

    #[test]
    fn tied_optima_are_intersected_as_sets() {
        let mut manifest = manifest(false);
        manifest.worlds[0].loss_by_action.insert("east".into(), 0.0);
        manifest.worlds[1].loss_by_action.insert("east".into(), 0.0);
        let score = score_candidate_claim(
            &manifest,
            &ids(&["world-north", "world-east"]),
            &CandidateClaim {
                retained_mechanism_variant_ids: Vec::new(),
                selected_action_id: Some("east".into()),
            },
        )
        .expect("score tied actions");
        assert_eq!(score.common_optimal_action_ids, ids(&["east", "north"]));
        assert_eq!(score.selected_action_is_common_optimal, Some(true));
    }

    #[test]
    fn valid_world_mutation_advances_state_and_charges_actual_cost() {
        let result = validate_and_apply_transition(&contract(), &progress(), &forecast(), &event())
            .expect("valid transition");
        assert_eq!(result.next_progress.current_step, 1);
        assert_eq!(
            result.next_progress.current_observation_digest,
            observation_digest(true, false)
        );
        assert_eq!(result.next_progress.remaining_cost_units, 1);
        assert!(
            result
                .next_progress
                .consumed_invocation_ids
                .contains("invocation-1")
        );
        assert_eq!(result.receipt.charged_cost_units, 2);
        assert_eq!(
            result.receipt.forecast_sha256,
            canonical_forecast_sha256(&forecast())
        );
        assert_eq!(
            result.next_progress.trace_head_sha256,
            result.receipt.transition_trace_digest
        );
    }

    #[test]
    fn transition_rejects_world_mutation_attempt_that_did_not_apply() {
        let mut no_op_attempt = event();
        no_op_attempt.intervention_applied = false;
        no_op_attempt = seal_transition_event(&progress(), &forecast(), no_op_attempt);
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &no_op_attempt),
            Err(ProtocolError::InterventionNotApplied)
        ));
    }

    #[test]
    fn transition_rejects_read_only_or_unknown_side_effect_class() {
        let mut read_only_contract = contract();
        read_only_contract.side_effect_class = SideEffectClass::ReadOnly;
        assert_eq!(
            validate_and_apply_transition(&read_only_contract, &progress(), &forecast(), &event()),
            Err(ProtocolError::UnsupportedSideEffectClass)
        );

        let mut unknown_event = event();
        unknown_event.side_effect_class = SideEffectClass::Unknown;
        assert_eq!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &unknown_event),
            Err(ProtocolError::UnsupportedSideEffectClass)
        );
    }

    #[test]
    fn transition_rejects_replay_and_stale_pre_state() {
        let result = validate_and_apply_transition(&contract(), &progress(), &forecast(), &event())
            .expect("first transition");
        assert!(matches!(
            validate_and_apply_transition(
                &contract(),
                &result.next_progress,
                &forecast(),
                &event()
            ),
            Err(ProtocolError::InvocationAlreadyConsumed(_))
        ));

        let mut stale = event();
        stale.before_observation_digest = observation_digest(false, true);
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &stale),
            Err(ProtocolError::PreStateMismatch { .. })
        ));
    }

    #[test]
    fn transition_rejects_wrong_issue_step_and_wrong_action() {
        let mut wrong_step = event();
        wrong_step.issued_at_step = 1;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &wrong_step),
            Err(ProtocolError::StaleOrOutOfOrderTransition { .. })
        ));

        let mut wrong_action = event();
        wrong_action.action_id = "move-north".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &wrong_action),
            Err(ProtocolError::ActionMismatch { .. })
        ));
    }

    #[test]
    fn transition_rejects_early_and_late_observations() {
        let mut early = event();
        early.observed_at_step = 0;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &early),
            Err(ProtocolError::ObservationTooEarly { .. })
        ));

        let mut late = event();
        late.observed_at_step = 9;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &late),
            Err(ProtocolError::ObservationAfterDeadline { .. })
        ));
    }

    #[test]
    fn transition_rejects_over_contract_and_over_budget_costs() {
        let mut over_contract = event();
        over_contract.actual_cost_units = 3;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &over_contract),
            Err(ProtocolError::CostAboveContract { .. })
        ));

        let mut low_budget = progress();
        low_budget.remaining_cost_units = 1;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &low_budget, &forecast(), &event()),
            Err(ProtocolError::CostOverBudget { .. })
        ));
    }

    #[test]
    fn transition_rejects_outcome_outside_declared_vocabulary() {
        let mut unexpected = event();
        unexpected.outcome_id = "hidden-world-id".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &unexpected),
            Err(ProtocolError::UnknownIdentifier {
                field: "intervention_outcome",
                ..
            })
        ));
    }

    #[test]
    fn transition_receipt_contains_pre_registered_forecast_score() {
        let result = validate_and_apply_transition(&contract(), &progress(), &forecast(), &event())
            .expect("forecasted transition");
        assert!((result.receipt.forecast_brier_score - 0.18).abs() < 1.0e-12);
    }

    #[test]
    fn transition_rejects_forecast_bound_to_a_different_pre_action_state() {
        let mut wrong_state = forecast();
        wrong_state.pre_observation_digest = observation_digest(false, true);
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &wrong_state, &event()),
            Err(ProtocolError::ForecastPreStateMismatch { .. })
        ));
    }

    #[test]
    fn transition_rejects_forecast_emitted_after_intervention() {
        let mut late_forecast = forecast();
        late_forecast.emitted_sequence = 1;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &late_forecast, &event()),
            Err(ProtocolError::ForecastEmittedAfterInvocation { .. })
        ));
    }

    #[test]
    fn transition_rejects_forecast_bound_to_different_invocation_or_action() {
        let mut wrong_invocation = forecast();
        wrong_invocation.invocation_id = "other-invocation".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &wrong_invocation, &event()),
            Err(ProtocolError::ForecastInvocationMismatch { .. })
        ));

        let mut wrong_action = forecast();
        wrong_action.action_id = "move-north".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &wrong_action, &event()),
            Err(ProtocolError::ForecastActionMismatch { .. })
        ));
    }

    #[test]
    fn transition_rejects_malformed_forecast_mass_and_outcome_vocabulary() {
        let mut bad_mass = forecast();
        bad_mass.probabilities[0].probability = 0.8;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &bad_mass, &event()),
            Err(ProtocolError::ForecastProbabilityMass(_))
        ));

        let mut bad_vocabulary = forecast();
        bad_vocabulary.probabilities[0].outcome_id = "world-north".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &bad_vocabulary, &event()),
            Err(ProtocolError::ForecastOutcomeSetMismatch)
        ));
    }

    #[test]
    fn transition_rejects_duplicate_forecast_outcome_and_sequence_replay() {
        let mut duplicate = forecast();
        duplicate.probabilities[1].outcome_id = "north-gate-open".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &duplicate, &event()),
            Err(ProtocolError::DuplicateForecastOutcome(_))
        ));

        let mut out_of_order = event();
        out_of_order.issued_sequence = 2;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &out_of_order),
            Err(ProtocolError::StaleOrOutOfOrderSequence { .. })
        ));
    }

    #[test]
    fn sha256_primitive_matches_nist_known_answer_vectors() {
        assert_eq!(
            finish_sha256({
                let mut hasher = Sha256::new();
                hasher.update(b"");
                hasher
            }),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            finish_sha256({
                let mut hasher = Sha256::new();
                hasher.update(b"abc");
                hasher
            }),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn forecast_digest_is_invariant_to_probability_entry_order() {
        let original = forecast();
        let mut reordered = original.clone();
        reordered.probabilities.reverse();
        assert_eq!(
            canonical_forecast_sha256(&original),
            canonical_forecast_sha256(&reordered)
        );
    }

    #[test]
    fn successive_transitions_extend_the_same_episode_hash_chain() {
        let first = validate_and_apply_transition(&contract(), &progress(), &forecast(), &event())
            .expect("first transition");

        let mut second_forecast = forecast();
        second_forecast.invocation_id = "invocation-2".into();
        second_forecast.pre_observation_digest = observation_digest(true, false);
        second_forecast.emitted_at_step = 1;
        second_forecast.emitted_sequence = 1;
        second_forecast.probabilities.reverse();

        let mut second_event = event();
        second_event.invocation_id = "invocation-2".into();
        second_event.issued_at_step = 1;
        second_event.issued_sequence = 2;
        second_event.applied_at_step = 1;
        second_event.observed_at_step = 2;
        second_event.before_observation_digest = observation_digest(true, false);
        second_event.after_observation_digest = observation_digest(true, true);
        second_event.outcome_id = "east-gate-open".into();
        second_event.actual_cost_units = 1;
        let second_event =
            seal_transition_event(&first.next_progress, &second_forecast, second_event);

        let second = validate_and_apply_transition(
            &contract(),
            &first.next_progress,
            &second_forecast,
            &second_event,
        )
        .expect("second transition");

        assert_eq!(
            second.receipt.previous_trace_digest,
            first.receipt.transition_trace_digest
        );
        assert_eq!(second.next_progress.next_event_sequence, 3);
        assert_eq!(second.next_progress.remaining_cost_units, 0);
        assert_eq!(
            second.next_progress.trace_head_sha256,
            second.receipt.transition_trace_digest
        );
    }

    #[test]
    fn transition_sealing_is_deterministic_and_chain_anchored() {
        let sealed_a = event();
        let sealed_b = event();
        assert_eq!(sealed_a, sealed_b);
        assert_eq!(sealed_a.previous_trace_digest, progress().trace_head_sha256);
        assert_eq!(
            sealed_a.environment_event_digest,
            canonical_transition_event_sha256(&sealed_a)
        );
        assert_eq!(
            sealed_a.transition_trace_digest,
            transition_chain_sha256(
                &sealed_a.previous_trace_digest,
                &sealed_a.environment_event_digest
            )
        );
    }

    #[test]
    fn transition_rejects_mutated_observation_after_event_sealing() {
        let mut mutated = event();
        mutated.after_observation_digest = observation_digest(true, true);
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &mutated),
            Err(ProtocolError::DigestMismatch {
                field: "event.environment_event_digest"
            })
        ));
    }

    #[test]
    fn transition_rejects_wrong_trace_parent_and_invalid_digest_format() {
        let mut wrong_parent = event();
        wrong_parent.previous_trace_digest = "0".repeat(64);
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &wrong_parent),
            Err(ProtocolError::TraceHeadMismatch { .. })
        ));

        let mut bad_digest = event();
        bad_digest.environment_event_digest = "not-a-sha256".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &bad_digest),
            Err(ProtocolError::InvalidDigest {
                field: "event.environment_event_digest"
            })
        ));
    }

    #[test]
    fn receipt_commits_to_the_exact_forecast_distribution() {
        let original = forecast();
        let result = validate_and_apply_transition(&contract(), &progress(), &original, &event())
            .expect("forecast distribution matches event commitment");
        assert_eq!(
            result.receipt.forecast_sha256,
            canonical_forecast_sha256(&original)
        );

        let mut changed = original;
        changed.probabilities[0].probability = 0.6;
        changed.probabilities[1].probability = 0.4;
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &changed, &event()),
            Err(ProtocolError::ForecastDigestMismatch)
        ));
    }

    #[test]
    fn f6_observation_digest_is_deterministic_and_sensitive_to_visible_state() {
        let observation = F6ObservationSnapshot {
            position_x: 1,
            position_y: 1,
            north_gate_open: false,
            east_gate_open: false,
            switch_available: true,
            remaining_actions: 8,
        };
        let first = f6_observation_sha256(&observation);
        assert_eq!(first, f6_observation_sha256(&observation));
        assert_eq!(first.len(), 64);

        let changed = F6ObservationSnapshot {
            north_gate_open: true,
            ..observation
        };
        assert_ne!(first, f6_observation_sha256(&changed));
    }

    #[test]
    fn transition_rejects_non_sha256_observation_commitments() {
        let mut invalid_before = event();
        invalid_before.before_observation_digest = "not-a-digest".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &invalid_before),
            Err(ProtocolError::InvalidDigest {
                field: "event.before_observation_digest"
            })
        ));

        let mut invalid_after = event();
        invalid_after.after_observation_digest = "not-a-digest".into();
        assert!(matches!(
            validate_and_apply_transition(&contract(), &progress(), &forecast(), &invalid_after),
            Err(ProtocolError::InvalidDigest {
                field: "event.after_observation_digest"
            })
        ));
    }

    #[test]
    fn transition_requires_source_commitments() {
        let mut missing_event_digest = event();
        missing_event_digest.environment_event_digest.clear();
        assert!(matches!(
            validate_and_apply_transition(
                &contract(),
                &progress(),
                &forecast(),
                &missing_event_digest
            ),
            Err(ProtocolError::EmptyField("event.environment_event_digest"))
        ));

        let mut missing_trace_digest = event();
        missing_trace_digest.transition_trace_digest.clear();
        assert!(matches!(
            validate_and_apply_transition(
                &contract(),
                &progress(),
                &forecast(),
                &missing_trace_digest
            ),
            Err(ProtocolError::EmptyField("event.transition_trace_digest"))
        ));
    }
}
