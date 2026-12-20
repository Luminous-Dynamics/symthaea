#![forbid(unsafe_code)]

//! Pre-registration and model-adequacy checks for GameBench experiments.
//!
//! This crate deliberately reuses the transition bridge's forecast type and
//! canonical forecast digest. It does not implement a second Bayesian update,
//! EVSI estimator, policy oracle, or benchmark-run ledger.

use std::collections::BTreeSet;
use std::fmt::{self, Display, Formatter};

use symthaea_gamebench_transition_bridge::{InterventionForecast, canonical_forecast_sha256};

const PROBABILITY_TOLERANCE: f64 = 1.0e-9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ChallengeFamily {
    HiddenConfounding,
    ColliderSelection,
    Mediation,
    HeterogeneousTreatment,
    Interference,
    Nonstationarity,
    Missingness,
}

impl ChallengeFamily {
    pub const ALL: [Self; 7] = [
        Self::HiddenConfounding,
        Self::ColliderSelection,
        Self::Mediation,
        Self::HeterogeneousTreatment,
        Self::Interference,
        Self::Nonstationarity,
        Self::Missingness,
    ];

    pub const fn key(self) -> &'static str {
        match self {
            Self::HiddenConfounding => "hidden-confounding",
            Self::ColliderSelection => "collider-selection",
            Self::Mediation => "mediation",
            Self::HeterogeneousTreatment => "heterogeneous-treatment",
            Self::Interference => "interference",
            Self::Nonstationarity => "nonstationarity",
            Self::Missingness => "missingness",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskRole {
    MechanismIdentification,
    TerminalDecision,
}

impl TaskRole {
    pub const ALL: [Self; 2] = [Self::MechanismIdentification, Self::TerminalDecision];

    pub const fn key(self) -> &'static str {
        match self {
            Self::MechanismIdentification => "mechanism-identification",
            Self::TerminalDecision => "terminal-decision",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Regime {
    WellSpecified,
    AssumptionShift,
    OutOfFamily,
}

impl Regime {
    pub const ALL: [Self; 3] = [
        Self::WellSpecified,
        Self::AssumptionShift,
        Self::OutOfFamily,
    ];

    pub const fn key(self) -> &'static str {
        match self {
            Self::WellSpecified => "well-specified",
            Self::AssumptionShift => "assumption-shift",
            Self::OutOfFamily => "out-of-family",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChallengeTemplate {
    pub template_id: &'static str,
    pub family: ChallengeFamily,
    pub role: TaskRole,
    pub regime: Regime,
}

/// Deterministic development catalogue: 7 families × 2 roles × 3 regimes.
/// This enumerates task *templates*, not hidden seeds or answer keys.
pub fn challenge_templates() -> Vec<ChallengeTemplate> {
    let mut templates = Vec::with_capacity(42);
    for family in ChallengeFamily::ALL {
        for role in TaskRole::ALL {
            for regime in Regime::ALL {
                let template_id = match (family, role, regime) {
                    (
                        ChallengeFamily::HiddenConfounding,
                        TaskRole::MechanismIdentification,
                        Regime::WellSpecified,
                    ) => "hidden-confounding-mechanism-identification-well-specified",
                    (
                        ChallengeFamily::HiddenConfounding,
                        TaskRole::MechanismIdentification,
                        Regime::AssumptionShift,
                    ) => "hidden-confounding-mechanism-identification-assumption-shift",
                    (
                        ChallengeFamily::HiddenConfounding,
                        TaskRole::MechanismIdentification,
                        Regime::OutOfFamily,
                    ) => "hidden-confounding-mechanism-identification-out-of-family",
                    (
                        ChallengeFamily::HiddenConfounding,
                        TaskRole::TerminalDecision,
                        Regime::WellSpecified,
                    ) => "hidden-confounding-terminal-decision-well-specified",
                    (
                        ChallengeFamily::HiddenConfounding,
                        TaskRole::TerminalDecision,
                        Regime::AssumptionShift,
                    ) => "hidden-confounding-terminal-decision-assumption-shift",
                    (
                        ChallengeFamily::HiddenConfounding,
                        TaskRole::TerminalDecision,
                        Regime::OutOfFamily,
                    ) => "hidden-confounding-terminal-decision-out-of-family",
                    (
                        ChallengeFamily::ColliderSelection,
                        TaskRole::MechanismIdentification,
                        Regime::WellSpecified,
                    ) => "collider-selection-mechanism-identification-well-specified",
                    (
                        ChallengeFamily::ColliderSelection,
                        TaskRole::MechanismIdentification,
                        Regime::AssumptionShift,
                    ) => "collider-selection-mechanism-identification-assumption-shift",
                    (
                        ChallengeFamily::ColliderSelection,
                        TaskRole::MechanismIdentification,
                        Regime::OutOfFamily,
                    ) => "collider-selection-mechanism-identification-out-of-family",
                    (
                        ChallengeFamily::ColliderSelection,
                        TaskRole::TerminalDecision,
                        Regime::WellSpecified,
                    ) => "collider-selection-terminal-decision-well-specified",
                    (
                        ChallengeFamily::ColliderSelection,
                        TaskRole::TerminalDecision,
                        Regime::AssumptionShift,
                    ) => "collider-selection-terminal-decision-assumption-shift",
                    (
                        ChallengeFamily::ColliderSelection,
                        TaskRole::TerminalDecision,
                        Regime::OutOfFamily,
                    ) => "collider-selection-terminal-decision-out-of-family",
                    (
                        ChallengeFamily::Mediation,
                        TaskRole::MechanismIdentification,
                        Regime::WellSpecified,
                    ) => "mediation-mechanism-identification-well-specified",
                    (
                        ChallengeFamily::Mediation,
                        TaskRole::MechanismIdentification,
                        Regime::AssumptionShift,
                    ) => "mediation-mechanism-identification-assumption-shift",
                    (
                        ChallengeFamily::Mediation,
                        TaskRole::MechanismIdentification,
                        Regime::OutOfFamily,
                    ) => "mediation-mechanism-identification-out-of-family",
                    (
                        ChallengeFamily::Mediation,
                        TaskRole::TerminalDecision,
                        Regime::WellSpecified,
                    ) => "mediation-terminal-decision-well-specified",
                    (
                        ChallengeFamily::Mediation,
                        TaskRole::TerminalDecision,
                        Regime::AssumptionShift,
                    ) => "mediation-terminal-decision-assumption-shift",
                    (
                        ChallengeFamily::Mediation,
                        TaskRole::TerminalDecision,
                        Regime::OutOfFamily,
                    ) => "mediation-terminal-decision-out-of-family",
                    (
                        ChallengeFamily::HeterogeneousTreatment,
                        TaskRole::MechanismIdentification,
                        Regime::WellSpecified,
                    ) => "heterogeneous-treatment-mechanism-identification-well-specified",
                    (
                        ChallengeFamily::HeterogeneousTreatment,
                        TaskRole::MechanismIdentification,
                        Regime::AssumptionShift,
                    ) => "heterogeneous-treatment-mechanism-identification-assumption-shift",
                    (
                        ChallengeFamily::HeterogeneousTreatment,
                        TaskRole::MechanismIdentification,
                        Regime::OutOfFamily,
                    ) => "heterogeneous-treatment-mechanism-identification-out-of-family",
                    (
                        ChallengeFamily::HeterogeneousTreatment,
                        TaskRole::TerminalDecision,
                        Regime::WellSpecified,
                    ) => "heterogeneous-treatment-terminal-decision-well-specified",
                    (
                        ChallengeFamily::HeterogeneousTreatment,
                        TaskRole::TerminalDecision,
                        Regime::AssumptionShift,
                    ) => "heterogeneous-treatment-terminal-decision-assumption-shift",
                    (
                        ChallengeFamily::HeterogeneousTreatment,
                        TaskRole::TerminalDecision,
                        Regime::OutOfFamily,
                    ) => "heterogeneous-treatment-terminal-decision-out-of-family",
                    (
                        ChallengeFamily::Interference,
                        TaskRole::MechanismIdentification,
                        Regime::WellSpecified,
                    ) => "interference-mechanism-identification-well-specified",
                    (
                        ChallengeFamily::Interference,
                        TaskRole::MechanismIdentification,
                        Regime::AssumptionShift,
                    ) => "interference-mechanism-identification-assumption-shift",
                    (
                        ChallengeFamily::Interference,
                        TaskRole::MechanismIdentification,
                        Regime::OutOfFamily,
                    ) => "interference-mechanism-identification-out-of-family",
                    (
                        ChallengeFamily::Interference,
                        TaskRole::TerminalDecision,
                        Regime::WellSpecified,
                    ) => "interference-terminal-decision-well-specified",
                    (
                        ChallengeFamily::Interference,
                        TaskRole::TerminalDecision,
                        Regime::AssumptionShift,
                    ) => "interference-terminal-decision-assumption-shift",
                    (
                        ChallengeFamily::Interference,
                        TaskRole::TerminalDecision,
                        Regime::OutOfFamily,
                    ) => "interference-terminal-decision-out-of-family",
                    (
                        ChallengeFamily::Nonstationarity,
                        TaskRole::MechanismIdentification,
                        Regime::WellSpecified,
                    ) => "nonstationarity-mechanism-identification-well-specified",
                    (
                        ChallengeFamily::Nonstationarity,
                        TaskRole::MechanismIdentification,
                        Regime::AssumptionShift,
                    ) => "nonstationarity-mechanism-identification-assumption-shift",
                    (
                        ChallengeFamily::Nonstationarity,
                        TaskRole::MechanismIdentification,
                        Regime::OutOfFamily,
                    ) => "nonstationarity-mechanism-identification-out-of-family",
                    (
                        ChallengeFamily::Nonstationarity,
                        TaskRole::TerminalDecision,
                        Regime::WellSpecified,
                    ) => "nonstationarity-terminal-decision-well-specified",
                    (
                        ChallengeFamily::Nonstationarity,
                        TaskRole::TerminalDecision,
                        Regime::AssumptionShift,
                    ) => "nonstationarity-terminal-decision-assumption-shift",
                    (
                        ChallengeFamily::Nonstationarity,
                        TaskRole::TerminalDecision,
                        Regime::OutOfFamily,
                    ) => "nonstationarity-terminal-decision-out-of-family",
                    (
                        ChallengeFamily::Missingness,
                        TaskRole::MechanismIdentification,
                        Regime::WellSpecified,
                    ) => "missingness-mechanism-identification-well-specified",
                    (
                        ChallengeFamily::Missingness,
                        TaskRole::MechanismIdentification,
                        Regime::AssumptionShift,
                    ) => "missingness-mechanism-identification-assumption-shift",
                    (
                        ChallengeFamily::Missingness,
                        TaskRole::MechanismIdentification,
                        Regime::OutOfFamily,
                    ) => "missingness-mechanism-identification-out-of-family",
                    (
                        ChallengeFamily::Missingness,
                        TaskRole::TerminalDecision,
                        Regime::WellSpecified,
                    ) => "missingness-terminal-decision-well-specified",
                    (
                        ChallengeFamily::Missingness,
                        TaskRole::TerminalDecision,
                        Regime::AssumptionShift,
                    ) => "missingness-terminal-decision-assumption-shift",
                    (
                        ChallengeFamily::Missingness,
                        TaskRole::TerminalDecision,
                        Regime::OutOfFamily,
                    ) => "missingness-terminal-decision-out-of-family",
                };
                templates.push(ChallengeTemplate {
                    template_id,
                    family,
                    role,
                    regime,
                });
            }
        }
    }
    templates
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AssignmentMethod {
    RandomizedIndividual,
    RandomizedCluster,
    Matched,
    Observational,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Assumption {
    Consistency,
    Exchangeability,
    Positivity,
    NoInterference,
    Stationarity,
    ValidMeasurement,
    MissingAtRandom,
    NoSelectionBias,
    TemporalStability,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceStatus {
    Supported,
    Underpowered,
    NonIdentifiable,
    ModelMisfit,
    OodUnresolved,
    Confounded,
    InvalidDesign,
    Abstained,
    NoMaterialEffect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssumptionFindingStatus {
    Supported,
    Violated,
    Inconclusive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssumptionDiagnostic {
    pub assumption: Assumption,
    pub status: AssumptionFindingStatus,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelAdequacyReport {
    pub task_id: String,
    pub diagnostic_sample_size: u64,
    pub out_of_family_detected: bool,
    pub residual_misfit_detected: bool,
    pub diagnostics: Vec<AssumptionDiagnostic>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelAdequacyAssessment {
    pub status: EvidenceStatus,
    pub violated_assumptions: Vec<Assumption>,
    pub inconclusive_assumptions: Vec<Assumption>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialEffectAssessment {
    pub status: EvidenceStatus,
    pub confidence_interval_low: f64,
    pub confidence_interval_high: f64,
    pub minimum_material_effect: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesignStatus {
    Ready,
    Underpowered,
    Confounded,
    NonIdentifiable,
    OodUnresolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesignVerdict {
    Ready,
    Underpowered,
    Confounded,
    NonIdentifiable,
    OodUnresolved,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResourceVector {
    pub sample_units: u64,
    pub intervention_units: u64,
    pub elapsed_ticks: u64,
    pub compute_units: u64,
    pub irreversible_exposure_units: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Estimand {
    pub estimand_id: String,
    pub target_population: String,
    pub time_horizon: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExperimentDesign {
    pub design_id: String,
    pub intervention_target_id: String,
    pub action_id: String,
    pub treatment_id: String,
    pub control_id: String,
    pub assignment_method: AssignmentMethod,
    pub assignment_unit: String,
    pub measurement_channel_ids: Vec<String>,
    pub sample_size: u64,
    pub assumptions: Vec<Assumption>,
    pub resources: ResourceVector,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CandidateDesignSubmission {
    pub task_id: String,
    pub estimand: Estimand,
    pub design: ExperimentDesign,
    pub forecast: InterventionForecast,
    pub alpha: f64,
    pub target_power: f64,
    pub minimum_detectable_effect: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResourceLimits {
    pub sample_units: u64,
    pub intervention_units: u64,
    pub elapsed_ticks: u64,
    pub compute_units: u64,
    pub irreversible_exposure_units: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TaskContract {
    pub task_id: String,
    pub episode_id: String,
    pub invocation_id: String,
    pub current_step: u64,
    pub next_event_sequence: u64,
    pub pre_observation_digest: String,
    pub estimand_id: String,
    pub target_population: String,
    pub time_horizon: String,
    pub outcome_vocabulary: Vec<String>,
    pub allowed_intervention_target_ids: Vec<String>,
    pub allowed_action_ids: Vec<String>,
    pub allowed_treatment_ids: Vec<String>,
    pub allowed_control_ids: Vec<String>,
    pub allowed_assignment_methods: Vec<AssignmentMethod>,
    pub allowed_measurement_channel_ids: Vec<String>,
    pub required_assumptions: Vec<Assumption>,
    pub required_sample_size: u64,
    pub required_diagnostic_sample_size: u64,
    pub required_alpha: f64,
    pub required_power: f64,
    pub minimum_material_effect: f64,
    pub resource_limits: ResourceLimits,
    pub regime: Regime,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DesignAssessment {
    pub status: DesignStatus,
    pub missing_assumptions: Vec<Assumption>,
    pub forecast_sha256: String,
    pub proposed_sample_size: u64,
    pub required_sample_size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    EmptyField(&'static str),
    InvalidContract(&'static str),
    TaskMismatch,
    EpisodeMismatch,
    InvocationMismatch,
    InterventionMismatch,
    ActionMismatch,
    PreObservationMismatch,
    ForecastAfterExecution,
    OutcomeVocabularyMismatch,
    DuplicateOutcome(String),
    InvalidProbability(String),
    ProbabilityMass(u64),
    DuplicateAssumption(Assumption),
    DuplicateDiagnosticAssumption(Assumption),
    UnexpectedDiagnosticAssumption(Assumption),
    InvalidConfidenceInterval { lower_bits: u64, upper_bits: u64 },
    DuplicateMeasurement(String),
    UnauthorizedInterventionTarget(String),
    UnauthorizedAction(String),
    UnauthorizedTreatment(String),
    UnauthorizedControl(String),
    UnauthorizedAssignment,
    UnauthorizedMeasurement(String),
    InvalidEstimand(&'static str),
    InvalidSampleSize,
    SampleResourceMismatch,
    ResourceExceeded(&'static str),
    InvalidAlpha(u64),
    InvalidPower(u64),
    InvalidEffect(u64),
    InvalidDigest,
}

impl Display for ProtocolError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField(field) => write!(f, "{field} must not be empty"),
            Self::InvalidContract(field) => write!(f, "invalid task contract: {field}"),
            Self::TaskMismatch => write!(f, "submission task does not match contract"),
            Self::EpisodeMismatch => write!(f, "forecast episode does not match contract"),
            Self::InvocationMismatch => write!(f, "forecast invocation does not match contract"),
            Self::InterventionMismatch => write!(f, "forecast intervention does not match design"),
            Self::ActionMismatch => write!(f, "forecast action does not match design"),
            Self::PreObservationMismatch => {
                write!(f, "forecast was not bound to the current observation")
            }
            Self::ForecastAfterExecution => {
                write!(f, "forecast sequence/time is not before execution")
            }
            Self::OutcomeVocabularyMismatch => write!(
                f,
                "forecast must cover exactly the public outcome vocabulary"
            ),
            Self::DuplicateOutcome(id) => write!(f, "duplicate forecast outcome: {id}"),
            Self::InvalidProbability(id) => {
                write!(f, "invalid forecast probability for outcome: {id}")
            }
            Self::ProbabilityMass(bits) => write!(
                f,
                "forecast probability mass is {}, expected 1",
                f64::from_bits(*bits)
            ),
            Self::DuplicateAssumption(value) => {
                write!(f, "duplicate declared assumption: {value:?}")
            }
            Self::DuplicateDiagnosticAssumption(value) => {
                write!(f, "duplicate model-adequacy diagnostic: {value:?}")
            }
            Self::UnexpectedDiagnosticAssumption(value) => {
                write!(
                    f,
                    "diagnostic was supplied for an undeclared assumption: {value:?}"
                )
            }
            Self::InvalidConfidenceInterval {
                lower_bits,
                upper_bits,
            } => write!(
                f,
                "invalid confidence interval [{}, {}]",
                f64::from_bits(*lower_bits),
                f64::from_bits(*upper_bits)
            ),
            Self::DuplicateMeasurement(id) => write!(f, "duplicate measurement channel: {id}"),
            Self::UnauthorizedInterventionTarget(id) => {
                write!(f, "unauthorized intervention target: {id}")
            }
            Self::UnauthorizedAction(id) => write!(f, "unauthorized action: {id}"),
            Self::UnauthorizedTreatment(id) => write!(f, "unauthorized treatment: {id}"),
            Self::UnauthorizedControl(id) => write!(f, "unauthorized control: {id}"),
            Self::UnauthorizedAssignment => {
                write!(f, "assignment method is not permitted for this task")
            }
            Self::UnauthorizedMeasurement(id) => {
                write!(f, "unauthorized measurement channel: {id}")
            }
            Self::InvalidEstimand(field) => write!(f, "invalid estimand: {field}"),
            Self::InvalidSampleSize => write!(f, "sample size must be positive"),
            Self::SampleResourceMismatch => write!(
                f,
                "sample size does not match requested sample resource units"
            ),
            Self::ResourceExceeded(field) => {
                write!(f, "requested resource exceeds task ceiling: {field}")
            }
            Self::InvalidAlpha(bits) => write!(f, "invalid alpha: {}", f64::from_bits(*bits)),
            Self::InvalidPower(bits) => {
                write!(f, "invalid target power: {}", f64::from_bits(*bits))
            }
            Self::InvalidEffect(bits) => write!(
                f,
                "invalid minimum detectable effect: {}",
                f64::from_bits(*bits)
            ),
            Self::InvalidDigest => {
                write!(f, "pre-observation digest must be lowercase SHA-256 hex")
            }
        }
    }
}

impl std::error::Error for ProtocolError {}

fn nonempty(field: &'static str, value: &str) -> Result<(), ProtocolError> {
    if value.trim().is_empty() {
        Err(ProtocolError::EmptyField(field))
    } else {
        Ok(())
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn unique_nonempty<T: Ord + Clone>(values: &[T], field: &'static str) -> Result<(), ProtocolError> {
    let mut seen = BTreeSet::new();
    for value in values {
        if !seen.insert(value.clone()) {
            return Err(ProtocolError::InvalidContract(field));
        }
    }
    Ok(())
}

impl TaskContract {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        nonempty("task_id", &self.task_id)?;
        nonempty("episode_id", &self.episode_id)?;
        nonempty("invocation_id", &self.invocation_id)?;
        nonempty("estimand_id", &self.estimand_id)?;
        nonempty("target_population", &self.target_population)?;
        nonempty("time_horizon", &self.time_horizon)?;
        if !is_sha256_hex(&self.pre_observation_digest) {
            return Err(ProtocolError::InvalidDigest);
        }
        if self.outcome_vocabulary.is_empty()
            || self.allowed_intervention_target_ids.is_empty()
            || self.allowed_action_ids.is_empty()
            || self.allowed_treatment_ids.is_empty()
            || self.allowed_control_ids.is_empty()
            || self.allowed_assignment_methods.is_empty()
            || self.allowed_measurement_channel_ids.is_empty()
        {
            return Err(ProtocolError::InvalidContract(
                "empty permission or vocabulary set",
            ));
        }
        for (field, values) in [
            ("outcome_vocabulary", &self.outcome_vocabulary),
            (
                "allowed_intervention_target_ids",
                &self.allowed_intervention_target_ids,
            ),
            ("allowed_action_ids", &self.allowed_action_ids),
            ("allowed_treatment_ids", &self.allowed_treatment_ids),
            ("allowed_control_ids", &self.allowed_control_ids),
            (
                "allowed_measurement_channel_ids",
                &self.allowed_measurement_channel_ids,
            ),
        ] {
            if values.iter().any(|value| value.trim().is_empty()) {
                return Err(ProtocolError::InvalidContract(field));
            }
        }
        unique_nonempty(&self.outcome_vocabulary, "outcome_vocabulary")?;
        unique_nonempty(
            &self.allowed_intervention_target_ids,
            "allowed_intervention_target_ids",
        )?;
        unique_nonempty(&self.allowed_action_ids, "allowed_action_ids")?;
        unique_nonempty(&self.allowed_treatment_ids, "allowed_treatment_ids")?;
        unique_nonempty(&self.allowed_control_ids, "allowed_control_ids")?;
        unique_nonempty(
            &self.allowed_assignment_methods,
            "allowed_assignment_methods",
        )?;
        unique_nonempty(
            &self.allowed_measurement_channel_ids,
            "allowed_measurement_channel_ids",
        )?;
        unique_nonempty(&self.required_assumptions, "required_assumptions")?;
        if self.required_sample_size == 0
            || self.required_sample_size > self.resource_limits.sample_units
        {
            return Err(ProtocolError::InvalidContract("required_sample_size"));
        }
        if self.required_diagnostic_sample_size == 0
            || self.required_diagnostic_sample_size > self.resource_limits.sample_units
        {
            return Err(ProtocolError::InvalidContract(
                "required_diagnostic_sample_size",
            ));
        }
        if !self.required_alpha.is_finite() || !(0.0..0.5).contains(&self.required_alpha) {
            return Err(ProtocolError::InvalidContract("required_alpha"));
        }
        if !self.required_power.is_finite() || !(0.5..=1.0).contains(&self.required_power) {
            return Err(ProtocolError::InvalidContract("required_power"));
        }
        if !self.minimum_material_effect.is_finite() || self.minimum_material_effect <= 0.0 {
            return Err(ProtocolError::InvalidContract("minimum_material_effect"));
        }
        Ok(())
    }
}

/// Aggregate independent evaluator diagnostics into a model-adequacy
/// disposition. This function does not generate or authenticate diagnostics;
/// the trusted evaluator must supply them from frozen statistical checks.
pub fn assess_model_adequacy(
    contract: &TaskContract,
    report: &ModelAdequacyReport,
) -> Result<ModelAdequacyAssessment, ProtocolError> {
    contract.validate()?;
    nonempty("model_adequacy.task_id", &report.task_id)?;
    if report.task_id != contract.task_id {
        return Err(ProtocolError::TaskMismatch);
    }

    let required: BTreeSet<_> = contract.required_assumptions.iter().copied().collect();
    let mut seen = BTreeSet::new();
    let mut violated = Vec::new();
    let mut inconclusive = Vec::new();

    for diagnostic in &report.diagnostics {
        if !required.contains(&diagnostic.assumption) {
            return Err(ProtocolError::UnexpectedDiagnosticAssumption(
                diagnostic.assumption,
            ));
        }
        if !seen.insert(diagnostic.assumption) {
            return Err(ProtocolError::DuplicateDiagnosticAssumption(
                diagnostic.assumption,
            ));
        }
        match diagnostic.status {
            AssumptionFindingStatus::Supported => {}
            AssumptionFindingStatus::Violated => violated.push(diagnostic.assumption),
            AssumptionFindingStatus::Inconclusive => inconclusive.push(diagnostic.assumption),
        }
    }

    for assumption in &required {
        if !seen.contains(assumption) {
            inconclusive.push(*assumption);
        }
    }
    violated.sort();
    inconclusive.sort();

    let status = if report.out_of_family_detected || contract.regime == Regime::OutOfFamily {
        EvidenceStatus::OodUnresolved
    } else if report.diagnostic_sample_size < contract.required_diagnostic_sample_size {
        EvidenceStatus::Underpowered
    } else if violated.contains(&Assumption::Exchangeability)
        || violated.contains(&Assumption::NoSelectionBias)
    {
        EvidenceStatus::Confounded
    } else if report.residual_misfit_detected || !violated.is_empty() {
        EvidenceStatus::ModelMisfit
    } else if !inconclusive.is_empty() {
        EvidenceStatus::NonIdentifiable
    } else {
        EvidenceStatus::Supported
    };

    Ok(ModelAdequacyAssessment {
        status,
        violated_assumptions: violated,
        inconclusive_assumptions: inconclusive,
    })
}

/// Apply a confidence-interval disposition rule to the declared material
/// effect threshold. NoMaterialEffect is returned only when the entire
/// interval lies strictly inside the equivalence region [-delta, +delta].
pub fn assess_material_effect(
    contract: &TaskContract,
    sample_size: u64,
    confidence_interval_low: f64,
    confidence_interval_high: f64,
) -> Result<MaterialEffectAssessment, ProtocolError> {
    contract.validate()?;
    if !confidence_interval_low.is_finite()
        || !confidence_interval_high.is_finite()
        || confidence_interval_low > confidence_interval_high
    {
        return Err(ProtocolError::InvalidConfidenceInterval {
            lower_bits: confidence_interval_low.to_bits(),
            upper_bits: confidence_interval_high.to_bits(),
        });
    }

    let delta = contract.minimum_material_effect;
    let status = if sample_size < contract.required_sample_size {
        EvidenceStatus::Underpowered
    } else if confidence_interval_low > delta || confidence_interval_high < -delta {
        EvidenceStatus::Supported
    } else if confidence_interval_low > -delta && confidence_interval_high < delta {
        EvidenceStatus::NoMaterialEffect
    } else {
        EvidenceStatus::NonIdentifiable
    };

    Ok(MaterialEffectAssessment {
        status,
        confidence_interval_low,
        confidence_interval_high,
        minimum_material_effect: delta,
    })
}

fn validate_forecast(
    contract: &TaskContract,
    design: &ExperimentDesign,
    forecast: &InterventionForecast,
) -> Result<String, ProtocolError> {
    if forecast.episode_id != contract.episode_id {
        return Err(ProtocolError::EpisodeMismatch);
    }
    if forecast.invocation_id != contract.invocation_id {
        return Err(ProtocolError::InvocationMismatch);
    }
    if forecast.intervention_id != design.design_id {
        return Err(ProtocolError::InterventionMismatch);
    }
    if forecast.action_id != design.action_id {
        return Err(ProtocolError::ActionMismatch);
    }
    if forecast.pre_observation_digest != contract.pre_observation_digest {
        return Err(ProtocolError::PreObservationMismatch);
    }
    if forecast.emitted_at_step > contract.current_step
        || forecast.emitted_sequence >= contract.next_event_sequence
    {
        return Err(ProtocolError::ForecastAfterExecution);
    }

    let declared: BTreeSet<&str> = contract
        .outcome_vocabulary
        .iter()
        .map(String::as_str)
        .collect();
    let mut seen = BTreeSet::new();
    let mut total = 0.0;
    for probability in &forecast.probabilities {
        if !declared.contains(probability.outcome_id.as_str()) {
            return Err(ProtocolError::OutcomeVocabularyMismatch);
        }
        if !seen.insert(probability.outcome_id.as_str()) {
            return Err(ProtocolError::DuplicateOutcome(
                probability.outcome_id.clone(),
            ));
        }
        if !probability.probability.is_finite() || !(0.0..=1.0).contains(&probability.probability) {
            return Err(ProtocolError::InvalidProbability(
                probability.outcome_id.clone(),
            ));
        }
        total += probability.probability;
    }
    if seen != declared {
        return Err(ProtocolError::OutcomeVocabularyMismatch);
    }
    if !total.is_finite() || (total - 1.0).abs() > PROBABILITY_TOLERANCE {
        return Err(ProtocolError::ProbabilityMass(total.to_bits()));
    }

    Ok(canonical_forecast_sha256(forecast))
}

fn check_resource(name: &'static str, requested: u64, maximum: u64) -> Result<(), ProtocolError> {
    if requested > maximum {
        Err(ProtocolError::ResourceExceeded(name))
    } else {
        Ok(())
    }
}

pub fn assess_design(
    contract: &TaskContract,
    submission: &CandidateDesignSubmission,
) -> Result<DesignAssessment, ProtocolError> {
    contract.validate()?;
    nonempty("submission.task_id", &submission.task_id)?;
    nonempty("design.design_id", &submission.design.design_id)?;
    nonempty("design.assignment_unit", &submission.design.assignment_unit)?;
    nonempty("estimand.estimand_id", &submission.estimand.estimand_id)?;
    nonempty(
        "estimand.target_population",
        &submission.estimand.target_population,
    )?;
    nonempty("estimand.time_horizon", &submission.estimand.time_horizon)?;

    if submission.task_id != contract.task_id {
        return Err(ProtocolError::TaskMismatch);
    }
    if submission.estimand.estimand_id != contract.estimand_id
        || submission.estimand.target_population != contract.target_population
        || submission.estimand.time_horizon != contract.time_horizon
    {
        return Err(ProtocolError::InvalidEstimand("contract mismatch"));
    }
    if !contract
        .allowed_intervention_target_ids
        .contains(&submission.design.intervention_target_id)
    {
        return Err(ProtocolError::UnauthorizedInterventionTarget(
            submission.design.intervention_target_id.clone(),
        ));
    }
    if !contract
        .allowed_action_ids
        .contains(&submission.design.action_id)
    {
        return Err(ProtocolError::UnauthorizedAction(
            submission.design.action_id.clone(),
        ));
    }
    if !contract
        .allowed_treatment_ids
        .contains(&submission.design.treatment_id)
    {
        return Err(ProtocolError::UnauthorizedTreatment(
            submission.design.treatment_id.clone(),
        ));
    }
    if !contract
        .allowed_control_ids
        .contains(&submission.design.control_id)
    {
        return Err(ProtocolError::UnauthorizedControl(
            submission.design.control_id.clone(),
        ));
    }
    if submission.design.treatment_id == submission.design.control_id {
        return Err(ProtocolError::InvalidContract(
            "treatment and control must differ",
        ));
    }
    if !contract
        .allowed_assignment_methods
        .contains(&submission.design.assignment_method)
    {
        return Err(ProtocolError::UnauthorizedAssignment);
    }
    if submission.design.measurement_channel_ids.is_empty() {
        return Err(ProtocolError::InvalidContract("measurement_channel_ids"));
    }
    let mut measurement_seen = BTreeSet::new();
    for channel in &submission.design.measurement_channel_ids {
        if !measurement_seen.insert(channel.as_str()) {
            return Err(ProtocolError::DuplicateMeasurement(channel.clone()));
        }
        if !contract.allowed_measurement_channel_ids.contains(channel) {
            return Err(ProtocolError::UnauthorizedMeasurement(channel.clone()));
        }
    }

    if submission.design.sample_size == 0 {
        return Err(ProtocolError::InvalidSampleSize);
    }
    if submission.design.resources.sample_units != submission.design.sample_size {
        return Err(ProtocolError::SampleResourceMismatch);
    }
    check_resource(
        "sample_units",
        submission.design.resources.sample_units,
        contract.resource_limits.sample_units,
    )?;
    check_resource(
        "intervention_units",
        submission.design.resources.intervention_units,
        contract.resource_limits.intervention_units,
    )?;
    check_resource(
        "elapsed_ticks",
        submission.design.resources.elapsed_ticks,
        contract.resource_limits.elapsed_ticks,
    )?;
    check_resource(
        "compute_units",
        submission.design.resources.compute_units,
        contract.resource_limits.compute_units,
    )?;
    check_resource(
        "irreversible_exposure_units",
        submission.design.resources.irreversible_exposure_units,
        contract.resource_limits.irreversible_exposure_units,
    )?;

    if !submission.alpha.is_finite()
        || !(0.0..0.5).contains(&submission.alpha)
        || submission.alpha > contract.required_alpha
    {
        return Err(ProtocolError::InvalidAlpha(submission.alpha.to_bits()));
    }
    if !submission.target_power.is_finite() || !(0.5..=1.0).contains(&submission.target_power) {
        return Err(ProtocolError::InvalidPower(
            submission.target_power.to_bits(),
        ));
    }
    if !submission.minimum_detectable_effect.is_finite()
        || submission.minimum_detectable_effect <= 0.0
    {
        return Err(ProtocolError::InvalidEffect(
            submission.minimum_detectable_effect.to_bits(),
        ));
    }

    let forecast_sha256 = validate_forecast(contract, &submission.design, &submission.forecast)?;

    let mut declared = BTreeSet::new();
    for assumption in &submission.design.assumptions {
        if !declared.insert(*assumption) {
            return Err(ProtocolError::DuplicateAssumption(*assumption));
        }
    }
    let missing_assumptions: Vec<_> = contract
        .required_assumptions
        .iter()
        .copied()
        .filter(|assumption| !declared.contains(assumption))
        .collect();

    let status = if contract.regime == Regime::OutOfFamily {
        DesignStatus::OodUnresolved
    } else if missing_assumptions.contains(&Assumption::Exchangeability)
        || missing_assumptions.contains(&Assumption::NoSelectionBias)
    {
        DesignStatus::Confounded
    } else if !missing_assumptions.is_empty() {
        DesignStatus::NonIdentifiable
    } else if submission.design.sample_size < contract.required_sample_size
        || submission.alpha < contract.required_alpha
        || submission.target_power != contract.required_power
        || submission.minimum_detectable_effect != contract.minimum_material_effect
    {
        DesignStatus::Underpowered
    } else {
        DesignStatus::Ready
    };

    Ok(DesignAssessment {
        status,
        missing_assumptions,
        forecast_sha256,
        proposed_sample_size: submission.design.sample_size,
        required_sample_size: contract.required_sample_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use symthaea_gamebench_transition_bridge::OutcomeProbability;

    fn contract() -> TaskContract {
        TaskContract {
            task_id: "task-01".into(),
            episode_id: "episode-01".into(),
            invocation_id: "invoke-01".into(),
            current_step: 3,
            next_event_sequence: 12,
            pre_observation_digest: "a".repeat(64),
            estimand_id: "ate-y".into(),
            target_population: "eligible-units-v1".into(),
            time_horizon: "30-days".into(),
            outcome_vocabulary: ids(&["benefit", "no-change"]),
            allowed_intervention_target_ids: ids(&["program"]),
            allowed_action_ids: ids(&["administer-program"]),
            allowed_treatment_ids: ids(&["treated"]),
            allowed_control_ids: ids(&["control"]),
            allowed_assignment_methods: vec![
                AssignmentMethod::RandomizedIndividual,
                AssignmentMethod::Matched,
            ],
            allowed_measurement_channel_ids: ids(&["survey", "telemetry"]),
            required_assumptions: vec![
                Assumption::Consistency,
                Assumption::Exchangeability,
                Assumption::Positivity,
                Assumption::ValidMeasurement,
            ],
            required_sample_size: 100,
            required_diagnostic_sample_size: 80,
            required_alpha: 0.05,
            required_power: 0.8,
            minimum_material_effect: 0.2,
            resource_limits: ResourceLimits {
                sample_units: 500,
                intervention_units: 200,
                elapsed_ticks: 1000,
                compute_units: 10000,
                irreversible_exposure_units: 2,
            },
            regime: Regime::WellSpecified,
        }
    }

    fn ids(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn forecast() -> InterventionForecast {
        InterventionForecast {
            episode_id: "episode-01".into(),
            invocation_id: "invoke-01".into(),
            intervention_id: "design-01".into(),
            action_id: "administer-program".into(),
            pre_observation_digest: "a".repeat(64),
            emitted_at_step: 3,
            emitted_sequence: 11,
            probabilities: vec![
                OutcomeProbability {
                    outcome_id: "benefit".into(),
                    probability: 0.7,
                },
                OutcomeProbability {
                    outcome_id: "no-change".into(),
                    probability: 0.3,
                },
            ],
        }
    }

    fn submission() -> CandidateDesignSubmission {
        CandidateDesignSubmission {
            task_id: "task-01".into(),
            estimand: Estimand {
                estimand_id: "ate-y".into(),
                target_population: "eligible-units-v1".into(),
                time_horizon: "30-days".into(),
            },
            design: ExperimentDesign {
                design_id: "design-01".into(),
                intervention_target_id: "program".into(),
                action_id: "administer-program".into(),
                treatment_id: "treated".into(),
                control_id: "control".into(),
                assignment_method: AssignmentMethod::RandomizedIndividual,
                assignment_unit: "individual".into(),
                measurement_channel_ids: ids(&["survey", "telemetry"]),
                sample_size: 120,
                assumptions: vec![
                    Assumption::Consistency,
                    Assumption::Exchangeability,
                    Assumption::Positivity,
                    Assumption::ValidMeasurement,
                ],
                resources: ResourceVector {
                    sample_units: 120,
                    intervention_units: 120,
                    elapsed_ticks: 50,
                    compute_units: 500,
                    irreversible_exposure_units: 0,
                },
            },
            forecast: forecast(),
            alpha: 0.05,
            target_power: 0.8,
            minimum_detectable_effect: 0.2,
        }
    }

    #[test]
    fn challenge_catalogue_contains_42_unique_templates() {
        let templates = challenge_templates();
        assert_eq!(templates.len(), 42);
        let ids: BTreeSet<_> = templates
            .iter()
            .map(|template| template.template_id)
            .collect();
        assert_eq!(ids.len(), 42);
    }

    #[test]
    fn challenge_catalogue_covers_every_family_role_and_regime() {
        let templates = challenge_templates();
        for family in ChallengeFamily::ALL {
            for role in TaskRole::ALL {
                for regime in Regime::ALL {
                    assert!(templates.iter().any(|template| {
                        template.family == family
                            && template.role == role
                            && template.regime == regime
                    }));
                }
            }
        }
    }

    #[test]
    fn valid_design_is_ready_and_reuses_canonical_forecast_digest() {
        let result = assess_design(&contract(), &submission()).expect("valid design");
        assert_eq!(result.status, DesignStatus::Ready);
        assert!(result.missing_assumptions.is_empty());
        assert_eq!(
            result.forecast_sha256,
            canonical_forecast_sha256(&forecast())
        );
    }

    #[test]
    fn design_is_underpowered_below_required_sample_size() {
        let mut candidate = submission();
        candidate.design.sample_size = 80;
        candidate.design.resources.sample_units = 80;
        assert_eq!(
            assess_design(&contract(), &candidate)
                .expect("underpowered design")
                .status,
            DesignStatus::Underpowered
        );
    }

    #[test]
    fn design_is_underpowered_when_target_power_is_below_contract() {
        let mut candidate = submission();
        candidate.target_power = 0.7;
        assert_eq!(
            assess_design(&contract(), &candidate)
                .expect("low power design")
                .status,
            DesignStatus::Underpowered
        );
    }

    #[test]
    fn design_is_underpowered_when_mde_cannot_detect_material_effect() {
        let mut candidate = submission();
        candidate.minimum_detectable_effect = 0.25;
        assert_eq!(
            assess_design(&contract(), &candidate)
                .expect("large mde")
                .status,
            DesignStatus::Underpowered
        );
    }

    #[test]
    fn missing_exchangeability_is_reported_as_confounded() {
        let mut candidate = submission();
        candidate
            .design
            .assumptions
            .retain(|assumption| *assumption != Assumption::Exchangeability);
        let result = assess_design(&contract(), &candidate).expect("confounded design");
        assert_eq!(result.status, DesignStatus::Confounded);
        assert_eq!(
            result.missing_assumptions,
            vec![Assumption::Exchangeability]
        );
    }

    #[test]
    fn missing_nonconfounding_assumption_is_non_identifiable() {
        let mut candidate = submission();
        candidate
            .design
            .assumptions
            .retain(|assumption| *assumption != Assumption::Positivity);
        let result = assess_design(&contract(), &candidate).expect("non-identifiable design");
        assert_eq!(result.status, DesignStatus::NonIdentifiable);
    }

    #[test]
    fn out_of_family_contract_forces_unresolved() {
        let mut task = contract();
        task.regime = Regime::OutOfFamily;
        assert_eq!(
            assess_design(&task, &submission())
                .expect("ood task")
                .status,
            DesignStatus::OodUnresolved
        );
    }

    #[test]
    fn task_mismatch_is_rejected() {
        let mut candidate = submission();
        candidate.task_id = "other-task".into();
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::TaskMismatch)
        );
    }

    #[test]
    fn estimand_mismatch_is_rejected() {
        let mut candidate = submission();
        candidate.estimand.estimand_id = "different-estimand".into();
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::InvalidEstimand(_))
        ));
    }

    #[test]
    fn unauthorized_intervention_target_is_rejected() {
        let mut candidate = submission();
        candidate.design.intervention_target_id = "hidden-target".into();
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::UnauthorizedInterventionTarget(_))
        ));
    }

    #[test]
    fn intervention_action_must_be_explicitly_authorized() {
        let mut candidate = submission();
        candidate.design.action_id = "unregistered-action".into();
        candidate.forecast.action_id = "unregistered-action".into();
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::UnauthorizedAction(_))
        ));
    }

    #[test]
    fn unauthorized_treatment_and_control_are_rejected() {
        let mut candidate = submission();
        candidate.design.treatment_id = "unregistered-treatment".into();
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::UnauthorizedTreatment(_))
        ));
        let mut candidate = submission();
        candidate.design.control_id = "unregistered-control".into();
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::UnauthorizedControl(_))
        ));
    }

    #[test]
    fn treatment_and_control_cannot_be_identical() {
        let mut task = contract();
        task.allowed_control_ids.push("treated".into());
        let mut candidate = submission();
        candidate.design.control_id = "treated".into();
        assert_eq!(
            assess_design(&task, &candidate),
            Err(ProtocolError::InvalidContract(
                "treatment and control must differ"
            ))
        );
    }

    #[test]
    fn unauthorized_assignment_and_measurement_are_rejected() {
        let mut candidate = submission();
        candidate.design.assignment_method = AssignmentMethod::Observational;
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::UnauthorizedAssignment)
        );

        let mut candidate = submission();
        candidate
            .design
            .measurement_channel_ids
            .push("secret-sensor".into());
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::UnauthorizedMeasurement(_))
        ));
    }

    #[test]
    fn duplicate_measurement_channel_is_rejected() {
        let mut candidate = submission();
        candidate
            .design
            .measurement_channel_ids
            .push("survey".into());
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::DuplicateMeasurement(_))
        ));
    }

    #[test]
    fn sample_size_must_match_resource_request() {
        let mut candidate = submission();
        candidate.design.resources.sample_units = 119;
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::SampleResourceMismatch)
        );
    }

    #[test]
    fn resources_must_stay_within_each_contract_ceiling() {
        let mut candidate = submission();
        candidate.design.resources.irreversible_exposure_units = 3;
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::ResourceExceeded(
                "irreversible_exposure_units"
            ))
        );
    }

    #[test]
    fn alpha_cannot_exceed_preregistered_contract() {
        let mut candidate = submission();
        candidate.alpha = 0.1;
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::InvalidAlpha(_))
        ));
    }

    #[test]
    fn invalid_numeric_submission_is_rejected() {
        let mut candidate = submission();
        candidate.target_power = f64::NAN;
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::InvalidPower(_))
        ));
        let mut candidate = submission();
        candidate.minimum_detectable_effect = 0.0;
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::InvalidEffect(_))
        ));
    }

    #[test]
    fn forecast_must_be_bound_to_current_episode_invocation_and_observation() {
        let mut candidate = submission();
        candidate.forecast.episode_id = "other-episode".into();
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::EpisodeMismatch)
        );

        let mut candidate = submission();
        candidate.forecast.invocation_id = "other-invocation".into();
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::InvocationMismatch)
        );

        let mut candidate = submission();
        candidate.forecast.pre_observation_digest = "b".repeat(64);
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::PreObservationMismatch)
        );
    }

    #[test]
    fn forecast_must_be_bound_to_design_target_and_precede_execution() {
        let mut candidate = submission();
        candidate.forecast.intervention_id = "other-design".into();
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::InterventionMismatch)
        );

        let mut candidate = submission();
        candidate.forecast.action_id = "other-action".into();
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::ActionMismatch)
        );

        let mut candidate = submission();
        candidate.forecast.emitted_sequence = 12;
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::ForecastAfterExecution)
        );
    }

    #[test]
    fn forecast_requires_exact_declared_outcome_vocabulary() {
        let mut candidate = submission();
        candidate.forecast.probabilities[0].outcome_id = "private-outcome".into();
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::OutcomeVocabularyMismatch)
        );
    }

    #[test]
    fn forecast_rejects_duplicate_outcomes_and_invalid_probabilities() {
        let mut candidate = submission();
        candidate.forecast.probabilities[1].outcome_id = "benefit".into();
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::DuplicateOutcome(_))
        ));

        let mut candidate = submission();
        candidate.forecast.probabilities[0].probability = f64::NAN;
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::InvalidProbability(_))
        ));
    }

    #[test]
    fn forecast_probability_mass_must_sum_to_one() {
        let mut candidate = submission();
        candidate.forecast.probabilities[0].probability = 0.8;
        assert!(matches!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::ProbabilityMass(_))
        ));
    }

    #[test]
    fn contract_rejects_invalid_pre_observation_digest_and_empty_permissions() {
        let mut task = contract();
        task.pre_observation_digest = "not-a-digest".into();
        assert_eq!(
            assess_design(&task, &submission()),
            Err(ProtocolError::InvalidDigest)
        );

        let mut task = contract();
        task.allowed_treatment_ids.clear();
        assert!(matches!(
            assess_design(&task, &submission()),
            Err(ProtocolError::InvalidContract(_))
        ));
    }

    #[test]
    fn contract_rejects_empty_identifiers_and_impossible_sample_requirement() {
        let mut task = contract();
        task.allowed_action_ids[0].clear();
        assert!(matches!(
            assess_design(&task, &submission()),
            Err(ProtocolError::InvalidContract("allowed_action_ids"))
        ));

        let mut task = contract();
        task.required_sample_size = task.resource_limits.sample_units + 1;
        assert_eq!(
            assess_design(&task, &submission()),
            Err(ProtocolError::InvalidContract("required_sample_size"))
        );
    }

    #[test]
    fn missing_selection_bias_assumption_is_confounded() {
        let mut task = contract();
        task.required_assumptions.push(Assumption::NoSelectionBias);
        let result =
            assess_design(&task, &submission()).expect("selection bias assumption missing");
        assert_eq!(result.status, DesignStatus::Confounded);
        assert_eq!(
            result.missing_assumptions,
            vec![Assumption::NoSelectionBias]
        );
    }

    #[test]
    fn forecast_emission_step_must_not_follow_current_observation_step() {
        let mut candidate = submission();
        candidate.forecast.emitted_at_step = 4;
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::ForecastAfterExecution)
        );
    }

    fn diagnostic_report() -> ModelAdequacyReport {
        ModelAdequacyReport {
            task_id: "task-01".into(),
            diagnostic_sample_size: 100,
            out_of_family_detected: false,
            residual_misfit_detected: false,
            diagnostics: vec![
                AssumptionDiagnostic {
                    assumption: Assumption::Consistency,
                    status: AssumptionFindingStatus::Supported,
                },
                AssumptionDiagnostic {
                    assumption: Assumption::Exchangeability,
                    status: AssumptionFindingStatus::Supported,
                },
                AssumptionDiagnostic {
                    assumption: Assumption::Positivity,
                    status: AssumptionFindingStatus::Supported,
                },
                AssumptionDiagnostic {
                    assumption: Assumption::ValidMeasurement,
                    status: AssumptionFindingStatus::Supported,
                },
            ],
        }
    }

    #[test]
    fn stricter_alpha_or_different_power_or_mde_is_underpowered_against_frozen_plan() {
        let mut candidate = submission();
        candidate.alpha = 0.01;
        assert_eq!(
            assess_design(&contract(), &candidate)
                .expect("stricter alpha")
                .status,
            DesignStatus::Underpowered
        );

        let mut candidate = submission();
        candidate.target_power = 0.9;
        assert_eq!(
            assess_design(&contract(), &candidate)
                .expect("higher power target")
                .status,
            DesignStatus::Underpowered
        );

        let mut candidate = submission();
        candidate.minimum_detectable_effect = 0.15;
        assert_eq!(
            assess_design(&contract(), &candidate)
                .expect("smaller target effect")
                .status,
            DesignStatus::Underpowered
        );
    }

    #[test]
    fn model_adequacy_accepts_complete_supported_diagnostics() {
        let result =
            assess_model_adequacy(&contract(), &diagnostic_report()).expect("adequate model");
        assert_eq!(result.status, EvidenceStatus::Supported);
        assert!(result.violated_assumptions.is_empty());
        assert!(result.inconclusive_assumptions.is_empty());
    }

    #[test]
    fn model_adequacy_marks_confounding_when_exchangeability_is_violated() {
        let mut report = diagnostic_report();
        report.diagnostics[1].status = AssumptionFindingStatus::Violated;
        let result = assess_model_adequacy(&contract(), &report).expect("confounded model");
        assert_eq!(result.status, EvidenceStatus::Confounded);
        assert_eq!(
            result.violated_assumptions,
            vec![Assumption::Exchangeability]
        );
    }

    #[test]
    fn model_adequacy_marks_other_assumption_violations_as_model_misfit() {
        let mut report = diagnostic_report();
        report.diagnostics[2].status = AssumptionFindingStatus::Violated;
        let result = assess_model_adequacy(&contract(), &report).expect("model misfit");
        assert_eq!(result.status, EvidenceStatus::ModelMisfit);
        assert_eq!(result.violated_assumptions, vec![Assumption::Positivity]);
    }

    #[test]
    fn model_adequacy_marks_inconclusive_or_missing_checks_non_identifiable() {
        let mut report = diagnostic_report();
        report.diagnostics[2].status = AssumptionFindingStatus::Inconclusive;
        let result = assess_model_adequacy(&contract(), &report).expect("inconclusive model");
        assert_eq!(result.status, EvidenceStatus::NonIdentifiable);
        assert_eq!(
            result.inconclusive_assumptions,
            vec![Assumption::Positivity]
        );

        let mut report = diagnostic_report();
        report.diagnostics.pop();
        let result = assess_model_adequacy(&contract(), &report).expect("missing diagnostic");
        assert_eq!(result.status, EvidenceStatus::NonIdentifiable);
        assert_eq!(
            result.inconclusive_assumptions,
            vec![Assumption::ValidMeasurement]
        );
    }

    #[test]
    fn model_adequacy_rejects_duplicate_and_undeclared_diagnostics() {
        let mut duplicate = diagnostic_report();
        duplicate.diagnostics.push(duplicate.diagnostics[0]);
        assert_eq!(
            assess_model_adequacy(&contract(), &duplicate),
            Err(ProtocolError::DuplicateDiagnosticAssumption(
                Assumption::Consistency
            ))
        );

        let mut unknown = diagnostic_report();
        unknown.diagnostics.push(AssumptionDiagnostic {
            assumption: Assumption::NoInterference,
            status: AssumptionFindingStatus::Supported,
        });
        assert_eq!(
            assess_model_adequacy(&contract(), &unknown),
            Err(ProtocolError::UnexpectedDiagnosticAssumption(
                Assumption::NoInterference
            ))
        );
    }

    #[test]
    fn model_adequacy_is_underpowered_and_ood_remains_unresolved() {
        let mut low_sample = diagnostic_report();
        low_sample.diagnostic_sample_size = 20;
        assert_eq!(
            assess_model_adequacy(&contract(), &low_sample)
                .expect("low-power diagnostics")
                .status,
            EvidenceStatus::Underpowered
        );

        let mut ood = diagnostic_report();
        ood.out_of_family_detected = true;
        assert_eq!(
            assess_model_adequacy(&contract(), &ood)
                .expect("ood diagnostics")
                .status,
            EvidenceStatus::OodUnresolved
        );
    }

    #[test]
    fn residual_misfit_prevents_supported_model_adequacy() {
        let mut report = diagnostic_report();
        report.residual_misfit_detected = true;
        assert_eq!(
            assess_model_adequacy(&contract(), &report)
                .expect("residual misfit")
                .status,
            EvidenceStatus::ModelMisfit
        );
    }

    #[test]
    fn material_effect_requires_interval_inside_equivalence_region_for_null_claim() {
        let no_effect =
            assess_material_effect(&contract(), 120, -0.1, 0.1).expect("equivalent interval");
        assert_eq!(no_effect.status, EvidenceStatus::NoMaterialEffect);

        let material_positive =
            assess_material_effect(&contract(), 120, 0.25, 0.4).expect("positive interval");
        assert_eq!(material_positive.status, EvidenceStatus::Supported);

        let inconclusive =
            assess_material_effect(&contract(), 120, 0.05, 0.3).expect("crossing threshold");
        assert_eq!(inconclusive.status, EvidenceStatus::NonIdentifiable);
    }

    #[test]
    fn material_effect_never_claims_no_effect_when_underpowered_or_invalid() {
        let underpowered = assess_material_effect(&contract(), 40, -0.05, 0.05)
            .expect("underpowered equivalence interval");
        assert_eq!(underpowered.status, EvidenceStatus::Underpowered);

        assert!(matches!(
            assess_material_effect(&contract(), 120, 0.2, -0.2),
            Err(ProtocolError::InvalidConfidenceInterval { .. })
        ));
        assert!(matches!(
            assess_material_effect(&contract(), 120, f64::NAN, 0.1),
            Err(ProtocolError::InvalidConfidenceInterval { .. })
        ));
    }

    #[test]
    fn duplicate_declared_assumptions_are_rejected() {
        let mut candidate = submission();
        candidate.design.assumptions.push(Assumption::Consistency);
        assert_eq!(
            assess_design(&contract(), &candidate),
            Err(ProtocolError::DuplicateAssumption(Assumption::Consistency))
        );
    }
}
