//! Candidate-visible query, forecast and observation contracts.
//!
//! This module references action offers and evidence-prefix digests minted by
//! existing Symthaea owners. It does not mint permissions, contact an oracle,
//! evaluate mechanism truth, or treat predictive fit as mechanism recovery.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const QUERY_SCHEMA_VERSION: u16 = 1;
pub const PROBABILITY_SCALE: u32 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskDomain {
    Chem,
    Grn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryKind {
    EnzymeAssay,
    GrnIntervention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryRegime {
    MechanismDisambiguation,
    ParameterRefinement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcquisitionSemantics {
    PosteriorBackedEig,
    Evsi,
    RobustMinimax,
    HypothesisDisagreement,
    HeuristicProxy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum QueryParameterValueV1 {
    NumericMicros(i64),
    Integer(i64),
    Boolean(bool),
    Category(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParameterConstraintV1 {
    NumericMicros { minimum: i64, maximum: i64 },
    Integer { minimum: i64, maximum: i64 },
    Boolean,
    Category { allowed_values: Vec<String> },
}

impl PermittedQueryOfferV1 {
    /// Validate the authority-supplied offer before it is used as a constraint.
    pub fn validate(&self) -> Result<(), QueryValidationError> {
        require_nonempty(&self.offer_id)?;
        require_nonempty(&self.task_id)?;
        require_sha256(&self.action_payload_sha256)?;
        let domain_kind_matches = matches!(
            (self.domain, self.kind),
            (TaskDomain::Chem, QueryKind::EnzymeAssay)
                | (TaskDomain::Grn, QueryKind::GrnIntervention)
        );
        if !domain_kind_matches
            || self.stage == 0
            || self.max_cost_units == 0
            || self.parameter_constraints.is_empty()
        {
            return Err(QueryValidationError::InvalidOffer);
        }
        for (name, constraint) in &self.parameter_constraints {
            require_nonempty(name)?;
            constraint.validate()?;
        }
        Ok(())
    }
}

impl ParameterConstraintV1 {
    fn validate(&self) -> Result<(), QueryValidationError> {
        match self {
            Self::NumericMicros { minimum, maximum } | Self::Integer { minimum, maximum }
                if minimum > maximum =>
            {
                Err(QueryValidationError::InvalidParameterBounds)
            }
            Self::Category { allowed_values } => {
                let mut unique = BTreeSet::new();
                if allowed_values.is_empty()
                    || allowed_values.iter().any(|value| value.trim().is_empty())
                    || allowed_values
                        .iter()
                        .any(|value| !unique.insert(value.as_str()))
                {
                    Err(QueryValidationError::InvalidParameterBounds)
                } else {
                    Ok(())
                }
            }
            _ => Ok(()),
        }
    }

    fn accepts(&self, value: &QueryParameterValueV1) -> bool {
        match (self, value) {
            (
                Self::NumericMicros { minimum, maximum },
                QueryParameterValueV1::NumericMicros(value),
            )
            | (Self::Integer { minimum, maximum }, QueryParameterValueV1::Integer(value)) => {
                value >= minimum && value <= maximum
            }
            (Self::Boolean, QueryParameterValueV1::Boolean(_)) => true,
            (Self::Category { allowed_values }, QueryParameterValueV1::Category(value)) => {
                allowed_values.iter().any(|allowed| allowed == value)
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermittedQueryOfferV1 {
    /// Existing AgentView offer; this adapter never creates or broadens offers.
    pub offer_id: String,
    pub action_payload_sha256: String,
    pub task_id: String,
    pub domain: TaskDomain,
    pub kind: QueryKind,
    pub stage: u32,
    pub max_cost_units: u64,
    /// Exact parameter names/ranges from the upstream permitted offer.
    pub parameter_constraints: BTreeMap<String, ParameterConstraintV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismHypothesisRef {
    pub hypothesis_id: String,
    pub scoped_claim_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictedOutcomeV1 {
    pub outcome_label: String,
    pub probability_micros: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismForecast {
    pub hypothesis_id: String,
    pub outcomes: Vec<PredictedOutcomeV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcquisitionMathEvidenceV1 {
    pub prior_sha256: Option<String>,
    pub observation_model_sha256: Option<String>,
    pub posterior_update_sha256: Option<String>,
    pub outcome_partition_sha256: Option<String>,
    pub utility_or_loss_sha256: Option<String>,
    pub cost_model_sha256: Option<String>,
    /// Robust/minimax references must identify the declared ambiguity set and risk model.
    pub ambiguity_set_sha256: Option<String>,
    pub risk_measure_sha256: Option<String>,
    /// Candidate-reported worst-case risk and preregistered maximum, both on a 0..1e6 scale.
    /// These values are evidence claims; an independent evaluator must recompute them.
    pub worst_case_risk_estimate_micros: Option<u32>,
    pub maximum_acceptable_risk_micros: Option<u32>,
}

impl AcquisitionMathEvidenceV1 {
    fn validate_for(&self, semantics: AcquisitionSemantics) -> Result<(), QueryValidationError> {
        match semantics {
            AcquisitionSemantics::PosteriorBackedEig => {
                require_digest(self.prior_sha256.as_deref())?;
                require_digest(self.observation_model_sha256.as_deref())?;
                require_digest(self.posterior_update_sha256.as_deref())?;
                require_digest(self.outcome_partition_sha256.as_deref())?;
                require_digest(self.cost_model_sha256.as_deref())?;
            }
            AcquisitionSemantics::Evsi => {
                require_digest(self.prior_sha256.as_deref())?;
                require_digest(self.observation_model_sha256.as_deref())?;
                require_digest(self.posterior_update_sha256.as_deref())?;
                require_digest(self.outcome_partition_sha256.as_deref())?;
                require_digest(self.utility_or_loss_sha256.as_deref())?;
                require_digest(self.cost_model_sha256.as_deref())?;
            }
            AcquisitionSemantics::RobustMinimax => {
                require_digest(self.outcome_partition_sha256.as_deref())?;
                require_digest(self.utility_or_loss_sha256.as_deref())?;
                require_digest(self.cost_model_sha256.as_deref())?;
                require_digest(self.ambiguity_set_sha256.as_deref())?;
                require_digest(self.risk_measure_sha256.as_deref())?;
                let estimate = self
                    .worst_case_risk_estimate_micros
                    .ok_or(QueryValidationError::MissingAcquisitionMathEvidence)?;
                let maximum = self
                    .maximum_acceptable_risk_micros
                    .ok_or(QueryValidationError::MissingAcquisitionMathEvidence)?;
                if estimate > PROBABILITY_SCALE || maximum > PROBABILITY_SCALE || estimate > maximum
                {
                    return Err(QueryValidationError::InvalidRiskBound);
                }
            }
            AcquisitionSemantics::PosteriorBackedEig
            | AcquisitionSemantics::Evsi
            | AcquisitionSemantics::HypothesisDisagreement
            | AcquisitionSemantics::HeuristicProxy => {
                if self.ambiguity_set_sha256.is_some()
                    || self.risk_measure_sha256.is_some()
                    || self.worst_case_risk_estimate_micros.is_some()
                    || self.maximum_acceptable_risk_micros.is_some()
                {
                    return Err(QueryValidationError::UnexpectedRobustEvidence);
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateQueryV1 {
    pub schema_version: u16,
    pub task_id: String,
    pub domain: TaskDomain,
    pub kind: QueryKind,
    pub regime: QueryRegime,
    pub stage: u32,
    pub decision_time_ms: u64,
    pub offer_id: String,
    pub offer_payload_sha256: String,
    pub evidence_prefix_sha256: String,
    /// Typed numeric, integer, boolean or categorical parameters as offered by AgentView.
    pub selected_parameters: BTreeMap<String, QueryParameterValueV1>,
    pub estimated_cost_units: u64,
    pub acquisition_semantics: AcquisitionSemantics,
    pub acquisition_math: AcquisitionMathEvidenceV1,
    pub hypotheses: Vec<MechanismHypothesisRef>,
    /// Required only after a single mechanism has been retained for parameter refinement.
    pub retained_mechanism_posterior_sha256: Option<String>,
    pub forecasts: Vec<MechanismForecast>,
}

impl CandidateQueryV1 {
    pub fn validate_against(
        &self,
        offer: &PermittedQueryOfferV1,
    ) -> Result<(), QueryValidationError> {
        offer.validate()?;
        if self.schema_version != QUERY_SCHEMA_VERSION {
            return Err(QueryValidationError::UnsupportedSchema);
        }
        require_nonempty(&self.task_id)?;
        require_nonempty(&self.offer_id)?;
        if self.stage == 0 || self.stage != offer.stage {
            return Err(QueryValidationError::StageMismatch);
        }
        let domain_kind_matches = matches!(
            (self.domain, self.kind),
            (TaskDomain::Chem, QueryKind::EnzymeAssay)
                | (TaskDomain::Grn, QueryKind::GrnIntervention)
        );
        if self.task_id != offer.task_id
            || self.domain != offer.domain
            || self.kind != offer.kind
            || !domain_kind_matches
        {
            return Err(QueryValidationError::TaskOrDomainMismatch);
        }
        if !valid_sha256(&self.offer_payload_sha256)
            || self.offer_payload_sha256 != offer.action_payload_sha256
            || self.offer_id != offer.offer_id
        {
            return Err(QueryValidationError::OfferMismatch);
        }
        if !valid_sha256(&self.evidence_prefix_sha256) {
            return Err(QueryValidationError::InvalidEvidencePrefix);
        }
        if self.estimated_cost_units == 0 || self.estimated_cost_units > offer.max_cost_units {
            return Err(QueryValidationError::BudgetExceeded);
        }
        self.acquisition_math
            .validate_for(self.acquisition_semantics)?;

        let offered: BTreeSet<&str> = offer
            .parameter_constraints
            .keys()
            .map(String::as_str)
            .collect();
        let selected: BTreeSet<&str> = self
            .selected_parameters
            .keys()
            .map(String::as_str)
            .collect();
        if offered != selected || self.selected_parameters.is_empty() {
            return Err(QueryValidationError::ParameterSetMismatch);
        }
        for (name, constraint) in &offer.parameter_constraints {
            constraint.validate()?;
            if !constraint.accepts(&self.selected_parameters[name]) {
                return Err(QueryValidationError::ParameterOutOfBounds(name.clone()));
            }
        }

        match self.regime {
            QueryRegime::MechanismDisambiguation => {
                if self.hypotheses.len() < 2 || self.retained_mechanism_posterior_sha256.is_some() {
                    return Err(QueryValidationError::InsufficientCompetingHypotheses);
                }
            }
            QueryRegime::ParameterRefinement => {
                if self.hypotheses.len() != 1 {
                    return Err(QueryValidationError::MissingMechanismHypothesis);
                }
                require_sha256(
                    self.retained_mechanism_posterior_sha256
                        .as_deref()
                        .unwrap_or_default(),
                )?;
            }
        }
        let mut hypothesis_ids = BTreeSet::new();
        for hypothesis in &self.hypotheses {
            require_nonempty(&hypothesis.hypothesis_id)?;
            require_sha256(&hypothesis.scoped_claim_sha256)?;
            if !hypothesis_ids.insert(hypothesis.hypothesis_id.as_str()) {
                return Err(QueryValidationError::DuplicateHypothesis);
            }
        }

        if self.forecasts.len() != self.hypotheses.len()
            || (self.acquisition_semantics == AcquisitionSemantics::HypothesisDisagreement
                && self.forecasts.len() < 2)
        {
            return Err(QueryValidationError::MissingHypothesisForecasts);
        }
        if self.acquisition_semantics == AcquisitionSemantics::HypothesisDisagreement
            && self.regime != QueryRegime::MechanismDisambiguation
        {
            return Err(QueryValidationError::WrongAcquisitionRegime);
        }
        let mut forecast_ids = BTreeSet::new();
        for forecast in &self.forecasts {
            require_nonempty(&forecast.hypothesis_id)?;
            if !hypothesis_ids.contains(forecast.hypothesis_id.as_str()) {
                return Err(QueryValidationError::ForecastForUnknownHypothesis);
            }
            if !forecast_ids.insert(forecast.hypothesis_id.as_str()) {
                return Err(QueryValidationError::DuplicateHypothesisForecast);
            }
            validate_distribution(&forecast.outcomes)?;
        }
        if !self.forecasts.is_empty() && forecast_ids.len() != hypothesis_ids.len() {
            return Err(QueryValidationError::IncompleteHypothesisForecastSet);
        }
        if let Some(first) = self.forecasts.first() {
            let expected_labels: BTreeSet<&str> = first
                .outcomes
                .iter()
                .map(|outcome| outcome.outcome_label.as_str())
                .collect();
            for forecast in self.forecasts.iter().skip(1) {
                let actual_labels: BTreeSet<&str> = forecast
                    .outcomes
                    .iter()
                    .map(|outcome| outcome.outcome_label.as_str())
                    .collect();
                if actual_labels != expected_labels {
                    return Err(QueryValidationError::OutcomePartitionMismatch);
                }
            }
        }
        if self.acquisition_semantics == AcquisitionSemantics::HypothesisDisagreement
            && self.hypothesis_disagreement_micros()? == 0
        {
            return Err(QueryValidationError::NoDiscriminatingPower);
        }
        Ok(())
    }

    /// Maximum pairwise total-variation distance across the shared forecast partition.
    /// This is a disagreement statistic, not EIG, not a causal effect and not proof of
    /// optimality. Scale is integer micros on [0, 1_000_000].
    pub fn hypothesis_disagreement_micros(&self) -> Result<u32, QueryValidationError> {
        if self.forecasts.len() < 2 {
            return Err(QueryValidationError::MissingHypothesisForecasts);
        }
        for forecast in &self.forecasts {
            validate_distribution(&forecast.outcomes)?;
        }
        let labels: BTreeSet<&str> = self.forecasts[0]
            .outcomes
            .iter()
            .map(|outcome| outcome.outcome_label.as_str())
            .collect();
        let mut maximum = 0_u64;
        for left_index in 0..self.forecasts.len() {
            for right_index in (left_index + 1)..self.forecasts.len() {
                let left = &self.forecasts[left_index];
                let right = &self.forecasts[right_index];
                let right_by_label: BTreeMap<&str, u32> = right
                    .outcomes
                    .iter()
                    .map(|outcome| (outcome.outcome_label.as_str(), outcome.probability_micros))
                    .collect();
                let mut l1 = 0_u64;
                for outcome in &left.outcomes {
                    let right_probability = right_by_label
                        .get(outcome.outcome_label.as_str())
                        .ok_or(QueryValidationError::OutcomePartitionMismatch)?;
                    l1 += u64::from(outcome.probability_micros.abs_diff(*right_probability));
                }
                if labels.len() != right.outcomes.len() {
                    return Err(QueryValidationError::OutcomePartitionMismatch);
                }
                maximum = maximum.max(l1 / 2);
            }
        }
        u32::try_from(maximum).map_err(|_| QueryValidationError::InvalidProbabilityDistribution)
    }

    /// Digest of the exact selected query, excluding no candidate-visible fields.
    pub fn payload_sha256(&self) -> Result<String, QueryValidationError> {
        let bytes = serde_json::to_vec(self).map_err(|_| QueryValidationError::Serialization)?;
        let mut hasher = Sha256::new();
        hasher.update(b"sym-rsi-activesci-query-v1\0");
        hasher.update(&bytes);
        Ok(encode_hex(&hasher.finalize()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationDisposition {
    Observed,
    Failed,
    TimedOut,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationReceiptV1 {
    pub task_id: String,
    pub query_payload_sha256: String,
    pub oracle_receipt_ref: String,
    pub oracle_receipt_sha256: String,
    pub disposition: ObservationDisposition,
    pub observed_at_ms: Option<u64>,
    pub available_at_ms: Option<u64>,
    /// Candidate-visible numeric measurements only; hidden law/graph labels are not allowed.
    pub numeric_measurements: BTreeMap<String, f64>,
    pub terminal_reason: Option<String>,
}

impl ObservationReceiptV1 {
    pub fn validate_against(&self, query: &CandidateQueryV1) -> Result<(), QueryValidationError> {
        if self.task_id != query.task_id {
            return Err(QueryValidationError::TaskOrDomainMismatch);
        }
        require_sha256(&self.query_payload_sha256)?;
        if self.query_payload_sha256 != query.payload_sha256()? {
            return Err(QueryValidationError::OfferMismatch);
        }
        require_nonempty(&self.oracle_receipt_ref)?;
        require_sha256(&self.oracle_receipt_sha256)?;
        match self.disposition {
            ObservationDisposition::Observed => {
                let observed = self
                    .observed_at_ms
                    .ok_or(QueryValidationError::MissingObservationTime)?;
                let available = self
                    .available_at_ms
                    .ok_or(QueryValidationError::MissingAvailabilityTime)?;
                if observed < query.decision_time_ms
                    || available < observed
                    || available < query.decision_time_ms
                {
                    return Err(QueryValidationError::ObservationTimeRegression);
                }
                if self.numeric_measurements.is_empty()
                    || self
                        .numeric_measurements
                        .values()
                        .any(|value| !value.is_finite())
                    || self
                        .numeric_measurements
                        .keys()
                        .any(|name| name.trim().is_empty())
                    || self.terminal_reason.is_some()
                {
                    return Err(QueryValidationError::InvalidMeasurement);
                }
            }
            ObservationDisposition::Failed | ObservationDisposition::TimedOut => {
                if !self.numeric_measurements.is_empty()
                    || self.observed_at_ms.is_some()
                    || self.available_at_ms.is_some()
                    || self
                        .terminal_reason
                        .as_deref()
                        .is_none_or(|reason| reason.trim().is_empty())
                {
                    return Err(QueryValidationError::FailedAttemptHasMeasurement);
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentifiabilityDisposition {
    Identifiable,
    NonIdentifiable,
    Unresolved,
    NotEvaluated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictiveFitDisposition {
    BetterThanBaseline,
    EqualToBaseline,
    WorseThanBaseline,
    NotEvaluated,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanismAdjudicationRefV1 {
    /// Evaluator-owned status; never populate this in the candidate-visible query.
    pub identifiability: IdentifiabilityDisposition,
    /// Predictive fit is separate from structural/mechanistic recovery.
    pub predictive_fit: PredictiveFitDisposition,
    pub mechanism_result_artifact_sha256: Option<String>,
    pub evaluator_receipt_sha256: Option<String>,
}

impl MechanismAdjudicationRefV1 {
    pub fn validate(&self) -> Result<(), QueryValidationError> {
        match self.identifiability {
            IdentifiabilityDisposition::NotEvaluated => {
                if self.mechanism_result_artifact_sha256.is_some()
                    || self.evaluator_receipt_sha256.is_some()
                {
                    return Err(QueryValidationError::UnevaluatedHasResult);
                }
            }
            _ => {
                require_sha256(
                    self.mechanism_result_artifact_sha256
                        .as_deref()
                        .unwrap_or_default(),
                )?;
                require_sha256(self.evaluator_receipt_sha256.as_deref().unwrap_or_default())?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryValidationError {
    UnsupportedSchema,
    InvalidOffer,
    EmptyIdentifier,
    StageMismatch,
    TaskOrDomainMismatch,
    OfferMismatch,
    InvalidEvidencePrefix,
    BudgetExceeded,
    ParameterSetMismatch,
    InvalidParameterBounds,
    ParameterOutOfBounds(String),
    WrongAcquisitionRegime,
    InsufficientCompetingHypotheses,
    MissingMechanismHypothesis,
    DuplicateHypothesis,
    MissingHypothesisForecasts,
    ForecastForUnknownHypothesis,
    DuplicateHypothesisForecast,
    IncompleteHypothesisForecastSet,
    OutcomePartitionMismatch,
    NoDiscriminatingPower,
    InvalidProbabilityDistribution,
    InvalidRiskBound,
    UnexpectedRobustEvidence,
    MissingAcquisitionMathEvidence,
    InvalidDigest,
    Serialization,
    MissingObservationTime,
    MissingAvailabilityTime,
    ObservationTimeRegression,
    InvalidMeasurement,
    FailedAttemptHasMeasurement,
    UnevaluatedHasResult,
}

impl std::fmt::Display for QueryValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for QueryValidationError {}

fn validate_distribution(values: &[PredictedOutcomeV1]) -> Result<(), QueryValidationError> {
    if values.is_empty() {
        return Err(QueryValidationError::InvalidProbabilityDistribution);
    }
    let mut labels = BTreeSet::new();
    let mut sum = 0_u64;
    for value in values {
        require_nonempty(&value.outcome_label)?;
        if value.probability_micros > PROBABILITY_SCALE
            || !labels.insert(value.outcome_label.as_str())
        {
            return Err(QueryValidationError::InvalidProbabilityDistribution);
        }
        sum += u64::from(value.probability_micros);
    }
    if sum != u64::from(PROBABILITY_SCALE) {
        return Err(QueryValidationError::InvalidProbabilityDistribution);
    }
    Ok(())
}

fn require_nonempty(value: &str) -> Result<(), QueryValidationError> {
    if value.trim().is_empty() {
        Err(QueryValidationError::EmptyIdentifier)
    } else {
        Ok(())
    }
}

fn require_digest(value: Option<&str>) -> Result<(), QueryValidationError> {
    match value {
        Some(value) => require_sha256(value),
        None => Err(QueryValidationError::MissingAcquisitionMathEvidence),
    }
}

fn require_sha256(value: &str) -> Result<(), QueryValidationError> {
    if valid_sha256(value) {
        Ok(())
    } else {
        Err(QueryValidationError::InvalidDigest)
    }
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        result.push(HEX[(byte >> 4) as usize] as char);
        result.push(HEX[(byte & 0x0f) as usize] as char);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(ch: char) -> String {
        ch.to_string().repeat(64)
    }

    fn offer() -> PermittedQueryOfferV1 {
        PermittedQueryOfferV1 {
            offer_id: "agentview-query-offer-1".into(),
            action_payload_sha256: h('a'),
            task_id: "chem-task-1".into(),
            domain: TaskDomain::Chem,
            kind: QueryKind::EnzymeAssay,
            stage: 1,
            max_cost_units: 4,
            parameter_constraints: BTreeMap::from([
                (
                    "substrate_micros".into(),
                    ParameterConstraintV1::NumericMicros {
                        minimum: 0,
                        maximum: 10_000_000,
                    },
                ),
                (
                    "inhibitor_micros".into(),
                    ParameterConstraintV1::NumericMicros {
                        minimum: 0,
                        maximum: 5_000_000,
                    },
                ),
            ]),
        }
    }

    fn query() -> CandidateQueryV1 {
        CandidateQueryV1 {
            schema_version: QUERY_SCHEMA_VERSION,
            task_id: "chem-task-1".into(),
            domain: TaskDomain::Chem,
            kind: QueryKind::EnzymeAssay,
            regime: QueryRegime::MechanismDisambiguation,
            stage: 1,
            decision_time_ms: 100,
            offer_id: "agentview-query-offer-1".into(),
            offer_payload_sha256: h('a'),
            evidence_prefix_sha256: h('b'),
            selected_parameters: BTreeMap::from([
                (
                    "substrate_micros".into(),
                    QueryParameterValueV1::NumericMicros(5_000_000),
                ),
                (
                    "inhibitor_micros".into(),
                    QueryParameterValueV1::NumericMicros(1_000_000),
                ),
            ]),
            estimated_cost_units: 2,
            acquisition_semantics: AcquisitionSemantics::HypothesisDisagreement,
            acquisition_math: AcquisitionMathEvidenceV1 {
                prior_sha256: None,
                observation_model_sha256: None,
                posterior_update_sha256: None,
                outcome_partition_sha256: None,
                utility_or_loss_sha256: None,
                cost_model_sha256: None,
                ambiguity_set_sha256: None,
                risk_measure_sha256: None,
                worst_case_risk_estimate_micros: None,
                maximum_acceptable_risk_micros: None,
            },
            hypotheses: vec![
                MechanismHypothesisRef {
                    hypothesis_id: "mechanism-a".into(),
                    scoped_claim_sha256: h('c'),
                },
                MechanismHypothesisRef {
                    hypothesis_id: "mechanism-b".into(),
                    scoped_claim_sha256: h('d'),
                },
            ],
            retained_mechanism_posterior_sha256: None,
            forecasts: vec![
                MechanismForecast {
                    hypothesis_id: "mechanism-a".into(),
                    outcomes: vec![
                        PredictedOutcomeV1 {
                            outcome_label: "low".into(),
                            probability_micros: 900_000,
                        },
                        PredictedOutcomeV1 {
                            outcome_label: "high".into(),
                            probability_micros: 100_000,
                        },
                    ],
                },
                MechanismForecast {
                    hypothesis_id: "mechanism-b".into(),
                    outcomes: vec![
                        PredictedOutcomeV1 {
                            outcome_label: "low".into(),
                            probability_micros: 100_000,
                        },
                        PredictedOutcomeV1 {
                            outcome_label: "high".into(),
                            probability_micros: 900_000,
                        },
                    ],
                },
            ],
        }
    }

    #[test]
    fn authority_offer_rejects_zero_budget_and_domain_kind_conflict() {
        let mut invalid = offer();
        invalid.max_cost_units = 0;
        assert_eq!(invalid.validate(), Err(QueryValidationError::InvalidOffer));
        let mut invalid = offer();
        invalid.kind = QueryKind::GrnIntervention;
        assert_eq!(invalid.validate(), Err(QueryValidationError::InvalidOffer));
    }

    #[test]
    fn permitted_chem_query_with_competing_forecasts_is_valid() {
        assert!(query().validate_against(&offer()).is_ok());
    }

    #[test]
    fn disagreement_uses_common_partition_and_pairwise_total_variation() {
        let candidate = query();
        assert_eq!(candidate.hypothesis_disagreement_micros().unwrap(), 800_000);
        assert!(candidate.validate_against(&offer()).is_ok());
    }

    #[test]
    fn disagreement_rejects_different_outcome_partitions() {
        let mut candidate = query();
        candidate.forecasts[1].outcomes[1].outcome_label = "other".into();
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::OutcomePartitionMismatch)
        );
    }

    #[test]
    fn disagreement_rejects_identical_forecasts() {
        let mut candidate = query();
        candidate.forecasts[1].outcomes = candidate.forecasts[0].outcomes.clone();
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::NoDiscriminatingPower)
        );
    }

    #[test]
    fn robust_minimax_requires_ambiguity_set_and_bounded_worst_case_risk() {
        let mut candidate = query();
        candidate.acquisition_semantics = AcquisitionSemantics::RobustMinimax;
        candidate.acquisition_math = AcquisitionMathEvidenceV1 {
            prior_sha256: None,
            observation_model_sha256: None,
            posterior_update_sha256: None,
            outcome_partition_sha256: Some(h('a')),
            utility_or_loss_sha256: Some(h('b')),
            cost_model_sha256: Some(h('c')),
            ambiguity_set_sha256: Some(h('d')),
            risk_measure_sha256: Some(h('e')),
            worst_case_risk_estimate_micros: Some(200_000),
            maximum_acceptable_risk_micros: Some(250_000),
        };
        assert!(candidate.validate_against(&offer()).is_ok());
        candidate.acquisition_math.worst_case_risk_estimate_micros = Some(300_000);
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::InvalidRiskBound)
        );
        candidate.acquisition_math.worst_case_risk_estimate_micros = Some(200_000);
        candidate.acquisition_math.ambiguity_set_sha256 = None;
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::MissingAcquisitionMathEvidence)
        );
    }

    #[test]
    fn task_domain_and_query_kind_must_be_compatible() {
        let mut candidate = query();
        candidate.kind = QueryKind::GrnIntervention;
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::TaskOrDomainMismatch)
        );
    }

    #[test]
    fn query_cannot_change_upstream_offer_payload_or_identity() {
        let mut candidate = query();
        candidate.offer_payload_sha256 = h('e');
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::OfferMismatch)
        );
    }

    #[test]
    fn query_parameter_names_and_ranges_are_exact() {
        let mut candidate = query();
        candidate
            .selected_parameters
            .insert("not_offered".into(), QueryParameterValueV1::Integer(1));
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::ParameterSetMismatch)
        );
        let mut candidate = query();
        candidate.selected_parameters.insert(
            "substrate_micros".into(),
            QueryParameterValueV1::NumericMicros(10_000_001),
        );
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::ParameterOutOfBounds(
                "substrate_micros".into()
            ))
        );
    }

    #[test]
    fn mechanism_disambiguation_requires_multiple_hypotheses() {
        let mut candidate = query();
        candidate.hypotheses.pop();
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::InsufficientCompetingHypotheses)
        );
    }

    #[test]
    fn forecasts_must_cover_hypotheses_and_be_normalized() {
        let mut candidate = query();
        candidate.forecasts.pop();
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::IncompleteHypothesisForecastSet)
        );
        let mut candidate = query();
        candidate.forecasts[0].outcomes[0].probability_micros = 800_000;
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::InvalidProbabilityDistribution)
        );
    }

    #[test]
    fn true_eig_requires_prior_likelihood_posterior_partition_and_cost() {
        let mut candidate = query();
        candidate.acquisition_semantics = AcquisitionSemantics::PosteriorBackedEig;
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::MissingAcquisitionMathEvidence)
        );
        candidate.acquisition_math = AcquisitionMathEvidenceV1 {
            prior_sha256: Some(h('a')),
            observation_model_sha256: Some(h('b')),
            posterior_update_sha256: Some(h('c')),
            outcome_partition_sha256: Some(h('d')),
            utility_or_loss_sha256: None,
            cost_model_sha256: Some(h('e')),
            ambiguity_set_sha256: None,
            risk_measure_sha256: None,
            worst_case_risk_estimate_micros: None,
            maximum_acceptable_risk_micros: None,
        };
        assert!(candidate.validate_against(&offer()).is_ok());
    }

    #[test]
    fn hypothesis_disagreement_is_not_mislabeled_as_eig() {
        let candidate = query();
        assert_eq!(
            candidate.acquisition_semantics,
            AcquisitionSemantics::HypothesisDisagreement
        );
        assert!(candidate.acquisition_math.prior_sha256.is_none());
    }

    #[test]
    fn grn_interventions_can_use_permitted_categorical_parameters() {
        let mut candidate = query();
        let mut offer = offer();
        candidate.task_id = "grn-task-1".into();
        candidate.domain = TaskDomain::Grn;
        candidate.kind = QueryKind::GrnIntervention;
        offer.task_id = "grn-task-1".into();
        offer.domain = TaskDomain::Grn;
        offer.kind = QueryKind::GrnIntervention;
        offer.parameter_constraints = BTreeMap::from([
            (
                "target_gene".into(),
                ParameterConstraintV1::Category {
                    allowed_values: vec!["gene-a".into(), "gene-b".into()],
                },
            ),
            (
                "intervention_level".into(),
                ParameterConstraintV1::Integer {
                    minimum: 0,
                    maximum: 3,
                },
            ),
        ]);
        candidate.selected_parameters = BTreeMap::from([
            (
                "target_gene".into(),
                QueryParameterValueV1::Category("gene-a".into()),
            ),
            (
                "intervention_level".into(),
                QueryParameterValueV1::Integer(2),
            ),
        ]);
        assert!(candidate.validate_against(&offer).is_ok());
    }

    #[test]
    fn parameter_refinement_requires_a_retained_mechanism_posterior() {
        let mut candidate = query();
        candidate.regime = QueryRegime::ParameterRefinement;
        candidate.acquisition_semantics = AcquisitionSemantics::HeuristicProxy;
        candidate.hypotheses.truncate(1);
        candidate.forecasts.truncate(1);
        assert_eq!(
            candidate.validate_against(&offer()),
            Err(QueryValidationError::MissingAcquisitionMathEvidence)
        );
        candidate.retained_mechanism_posterior_sha256 = Some(h('9'));
        assert!(candidate.validate_against(&offer()).is_ok());
    }

    #[test]
    fn valid_observation_receipt_binds_exact_query_and_available_measurements() {
        let query = query();
        let observation = ObservationReceiptV1 {
            task_id: query.task_id.clone(),
            query_payload_sha256: query.payload_sha256().unwrap(),
            oracle_receipt_ref: "oracle:obs-1".into(),
            oracle_receipt_sha256: h('e'),
            disposition: ObservationDisposition::Observed,
            observed_at_ms: Some(110),
            available_at_ms: Some(120),
            numeric_measurements: BTreeMap::from([("rate".into(), 0.5)]),
            terminal_reason: None,
        };
        assert!(observation.validate_against(&query).is_ok());
    }

    #[test]
    fn observation_receipt_cannot_be_replayed_for_a_different_query() {
        let query = query();
        let mut observation = ObservationReceiptV1 {
            task_id: query.task_id.clone(),
            query_payload_sha256: query.payload_sha256().unwrap(),
            oracle_receipt_ref: "oracle:obs-1".into(),
            oracle_receipt_sha256: h('e'),
            disposition: ObservationDisposition::Observed,
            observed_at_ms: Some(110),
            available_at_ms: Some(120),
            numeric_measurements: BTreeMap::from([("rate".into(), 0.5)]),
            terminal_reason: None,
        };
        observation.query_payload_sha256 = h('f');
        assert_eq!(
            observation.validate_against(&query),
            Err(QueryValidationError::OfferMismatch)
        );
    }

    #[test]
    fn failed_observation_receipt_cannot_carry_numeric_science_result() {
        let query = query();
        let observation = ObservationReceiptV1 {
            task_id: query.task_id.clone(),
            query_payload_sha256: query.payload_sha256().unwrap(),
            oracle_receipt_ref: "oracle:failed-1".into(),
            oracle_receipt_sha256: h('e'),
            disposition: ObservationDisposition::Failed,
            observed_at_ms: None,
            available_at_ms: None,
            numeric_measurements: BTreeMap::from([("rate".into(), 0.5)]),
            terminal_reason: Some("oracle backend failed".into()),
        };
        assert_eq!(
            observation.validate_against(&query),
            Err(QueryValidationError::FailedAttemptHasMeasurement)
        );
    }

    #[test]
    fn observed_measurement_must_follow_the_prospective_decision() {
        let query = query();
        let observation = ObservationReceiptV1 {
            task_id: query.task_id.clone(),
            query_payload_sha256: query.payload_sha256().unwrap(),
            oracle_receipt_ref: "oracle:obs-1".into(),
            oracle_receipt_sha256: h('e'),
            disposition: ObservationDisposition::Observed,
            observed_at_ms: Some(99),
            available_at_ms: Some(101),
            numeric_measurements: BTreeMap::from([("rate".into(), 0.5)]),
            terminal_reason: None,
        };
        assert_eq!(
            observation.validate_against(&query),
            Err(QueryValidationError::ObservationTimeRegression)
        );
    }

    #[test]
    fn query_digest_changes_when_selected_intervention_changes() {
        let mut first = query();
        let mut second = query();
        second.selected_parameters.insert(
            "inhibitor_micros".into(),
            QueryParameterValueV1::NumericMicros(2_000_000),
        );
        assert_ne!(
            first.payload_sha256().unwrap(),
            second.payload_sha256().unwrap()
        );
        first.selected_parameters.insert(
            "inhibitor_micros".into(),
            QueryParameterValueV1::NumericMicros(2_000_000),
        );
        assert_eq!(
            first.payload_sha256().unwrap(),
            second.payload_sha256().unwrap()
        );
    }
}
