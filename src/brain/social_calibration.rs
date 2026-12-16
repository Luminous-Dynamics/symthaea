// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Outcome-verified, domain-scoped calibration for social predictions.
//!
//! Predictive calibration is deliberately separate from relationship trust,
//! familiarity, identity, authorization, and consent. A calibrated forecast is
//! evidence about predictive performance within one declared scope; it is not
//! a general reputation score or permission to cooperate or act.

use std::collections::{HashMap, HashSet, VecDeque};

/// Maximum UTF-8 byte length for caller-supplied identity, scope and evaluation IDs.
const MAX_CALIBRATION_ID_BYTES: usize = 256;
/// Maximum UTF-8 byte length for an outcome-evidence reference.
const MAX_OUTCOME_EVIDENCE_REF_BYTES: usize = 512;

/// Policy for the rolling calibration window.
///
/// These are explicit, configurable research defaults, not universal safety thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationPolicy {
    /// Minimum outcome count before a scope can meet policy.
    pub min_observations: usize,
    /// Number of equal-width bins used for expected calibration error.
    pub bins: usize,
    /// Number of most recent outcomes used for rolling metrics.
    pub rolling_window: usize,
    /// Maximum number of directed (forecaster, target, scope) ledgers retained.
    pub max_scopes: usize,
    /// Maximum unique evaluation-unit IDs retained in each directed scope.
    pub max_evaluation_units: usize,
    /// Maximum concurrently pending forecasts retained in each directed scope.
    pub max_pending_forecasts_per_scope: usize,
    /// Maximum Brier score accepted by the configured policy.
    pub max_brier_score: f64,
    /// Maximum expected calibration error accepted by the configured policy.
    pub max_expected_calibration_error: f64,
}

impl Default for CalibrationPolicy {
    fn default() -> Self {
        Self {
            min_observations: 30,
            bins: 10,
            rolling_window: 256,
            max_scopes: 256,
            max_evaluation_units: 4_096,
            max_pending_forecasts_per_scope: 128,
            max_brier_score: 0.20,
            max_expected_calibration_error: 0.10,
        }
    }
}

impl CalibrationPolicy {
    fn is_valid(&self) -> bool {
        self.min_observations > 0
            && self.bins > 0
            && self.rolling_window > 0
            && self.min_observations <= self.rolling_window
            && self.max_scopes > 0
            && self.max_evaluation_units >= self.rolling_window
            && self.max_pending_forecasts_per_scope > 0
            && self.max_pending_forecasts_per_scope <= self.max_evaluation_units
            && self.max_brier_score.is_finite()
            && (0.0..=1.0).contains(&self.max_brier_score)
            && self.max_expected_calibration_error.is_finite()
            && (0.0..=1.0).contains(&self.max_expected_calibration_error)
    }
}

/// Failure while recording or constructing scoped prediction calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationError {
    /// The forecast author identifier is empty.
    EmptyForecasterId,
    /// The forecast target identifier is empty.
    EmptyTargetId,
    /// The versioned task/domain scope is empty.
    EmptyScope,
    /// The unique evaluation-unit identifier is empty.
    EmptyEvaluationUnit,
    /// The forecast probability is non-finite or outside the inclusive [0, 1] range.
    InvalidProbability,
    /// This evaluation unit has already been recorded for this directed scope.
    DuplicateEvaluationUnit,
    /// The per-scope retained evaluation-unit limit has been reached.
    EvaluationUnitCapacityExceeded,
    /// The registry's directed-scope limit has been reached.
    ScopeCapacityExceeded,
    /// The supplied policy has inconsistent or out-of-range parameters.
    InvalidPolicy,
    /// A caller-supplied identifier exceeds the bounded byte length.
    IdentifierTooLong,
    /// An outcome-evidence reference is empty.
    EmptyOutcomeEvidenceRef,
    /// An outcome-evidence reference exceeds the bounded byte length.
    OutcomeEvidenceRefTooLong,
    /// No unresolved forecast exists for the requested evaluation unit.
    ForecastNotFound,
    /// The per-scope pending forecast limit has been reached.
    PendingForecastCapacityExceeded,
    /// The same outcome-evidence reference was already used for another forecast.
    DuplicateOutcomeEvidenceRef,
}

/// Summary calculated only from the current rolling window.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationSummary {
    /// Number of outcomes in the current rolling window.
    pub observations: usize,
    /// Mean forecast probability in the current window.
    pub mean_forecast_probability: f64,
    /// Empirical event frequency in the current window.
    pub observed_frequency: f64,
    /// Mean squared probability error; lower is better.
    pub brier_score: f64,
    /// Equal-width-bin expected calibration error; lower is better.
    pub expected_calibration_error: f64,
    /// Configured maximum number of recent outcomes retained for metrics.
    pub rolling_window: usize,
}

/// A calibration result, never an authorization result.
#[derive(Debug, Clone, PartialEq)]
pub enum CalibrationDisposition {
    /// No outcomes have been recorded for this directed scope.
    NoData,
    /// The outcome count is below the configured minimum.
    InsufficientData { observed: usize, required: usize },
    /// Metrics are available but at least one configured threshold is not met.
    OutsidePolicy {
        brier_score: f64,
        expected_calibration_error: f64,
    },
    /// Metrics meet the configured scoped policy; this is not a trust or permission result.
    MeetsPolicy {
        brier_score: f64,
        expected_calibration_error: f64,
    },
}

/// A calibrated-quality assessment. MeetsPolicy is only a scoped metric result.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationAssessment {
    /// Explicit result of evaluating this directed scope.
    pub disposition: CalibrationDisposition,
    /// Metrics are absent when no outcomes have been recorded.
    pub summary: Option<CalibrationSummary>,
}

impl CalibrationAssessment {
    /// Whether the current scoped calibration meets the configured metrics.
    /// This must not be used as an authorization or blanket cooperation check.
    pub fn meets_policy(&self) -> bool {
        matches!(
            &self.disposition,
            CalibrationDisposition::MeetsPolicy { .. }
        )
    }
}

fn validate_calibration_ids(
    forecaster_id: &str,
    target_id: &str,
    scope: &str,
    evaluation_unit_id: &str,
) -> Result<(), CalibrationError> {
    if forecaster_id.trim().is_empty() {
        return Err(CalibrationError::EmptyForecasterId);
    }
    if target_id.trim().is_empty() {
        return Err(CalibrationError::EmptyTargetId);
    }
    if scope.trim().is_empty() {
        return Err(CalibrationError::EmptyScope);
    }
    if evaluation_unit_id.trim().is_empty() {
        return Err(CalibrationError::EmptyEvaluationUnit);
    }
    if [forecaster_id, target_id, scope, evaluation_unit_id]
        .iter()
        .any(|value| value.len() > MAX_CALIBRATION_ID_BYTES)
    {
        return Err(CalibrationError::IdentifierTooLong);
    }
    Ok(())
}

fn validate_probability(probability: f64) -> Result<(), CalibrationError> {
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(CalibrationError::InvalidProbability);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct ForecastOutcome {
    probability: f64,
    occurred: bool,
}

#[derive(Debug, Default)]
struct ScopeLedger {
    /// Prevent the same decision/evaluation unit from being counted twice.
    seen_evaluation_units: HashSet<String>,
    /// Probability forecasts that have been issued but not yet resolved.
    pending_forecasts: HashMap<String, f64>,
    /// Outcome-evidence references already consumed by a resolved forecast.
    seen_outcome_evidence_refs: HashSet<String>,
    /// Evidence reference retained for each resolved evaluation unit.
    resolution_evidence_refs: HashMap<String, String>,
    /// Recent observations used for rolling metrics.
    outcomes: VecDeque<ForecastOutcome>,
}

/// Calibration registry keyed by (forecaster, target, and explicit scope).
///
/// Callers should version scopes when task distribution, measurement process,
/// model/tool profile, or outcome definition materially changes. Calibration
/// is never transferred across scopes automatically. Agent IDs are caller-supplied;
/// the caller must bind them to an authenticated identity/transport context.
#[derive(Debug)]
pub struct SocialPredictionCalibration {
    policy: CalibrationPolicy,
    scopes: HashMap<(String, String, String), ScopeLedger>,
}

impl Default for SocialPredictionCalibration {
    fn default() -> Self {
        Self::new(CalibrationPolicy::default()).expect("default calibration policy is valid")
    }
}

impl SocialPredictionCalibration {
    /// Construct a bounded calibration registry with a validated policy.
    pub fn new(policy: CalibrationPolicy) -> Result<Self, CalibrationError> {
        if !policy.is_valid() {
            return Err(CalibrationError::InvalidPolicy);
        }
        Ok(Self {
            policy,
            scopes: HashMap::new(),
        })
    }

    /// Issue a probability forecast before the event is resolved.
    ///
    /// The probability is the forecaster's probability that the binary event
    /// will occur. The evaluation-unit ID is reserved immediately, preventing
    /// duplicate pending forecasts and capacity overcommitment. New runtime
    /// callers should use this with `resolve_forecast`; `record_outcome` is
    /// retained for validated historical/batch imports.
    pub fn issue_forecast(
        &mut self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
        evaluation_unit_id: &str,
        forecast_probability: f64,
    ) -> Result<(), CalibrationError> {
        validate_calibration_ids(forecaster_id, target_id, scope, evaluation_unit_id)?;
        validate_probability(forecast_probability)?;

        let key = (
            forecaster_id.to_owned(),
            target_id.to_owned(),
            scope.to_owned(),
        );
        if !self.scopes.contains_key(&key) && self.scopes.len() >= self.policy.max_scopes {
            return Err(CalibrationError::ScopeCapacityExceeded);
        }
        let ledger = self.scopes.entry(key).or_default();

        if ledger.seen_evaluation_units.contains(evaluation_unit_id)
            || ledger.pending_forecasts.contains_key(evaluation_unit_id)
        {
            return Err(CalibrationError::DuplicateEvaluationUnit);
        }
        if ledger.seen_evaluation_units.len() + ledger.pending_forecasts.len()
            >= self.policy.max_evaluation_units
        {
            return Err(CalibrationError::EvaluationUnitCapacityExceeded);
        }
        if ledger.pending_forecasts.len() >= self.policy.max_pending_forecasts_per_scope {
            return Err(CalibrationError::PendingForecastCapacityExceeded);
        }

        ledger
            .pending_forecasts
            .insert(evaluation_unit_id.to_owned(), forecast_probability);
        Ok(())
    }

    /// Resolve an issued forecast against one independently identified outcome record.
    ///
    /// A resolution is accepted once, only for a previously issued forecast.
    /// The evidence reference is retained with the evaluation unit and cannot be
    /// reused for another forecast in the same directed scope. This layer checks
    /// reference presence and reuse; the caller remains responsible for authenticating
    /// and verifying the referenced evidence before calling this method.
    pub fn resolve_forecast(
        &mut self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
        evaluation_unit_id: &str,
        occurred: bool,
        outcome_evidence_ref: &str,
    ) -> Result<(), CalibrationError> {
        validate_calibration_ids(forecaster_id, target_id, scope, evaluation_unit_id)?;
        if outcome_evidence_ref.trim().is_empty() {
            return Err(CalibrationError::EmptyOutcomeEvidenceRef);
        }
        if outcome_evidence_ref.len() > MAX_OUTCOME_EVIDENCE_REF_BYTES {
            return Err(CalibrationError::OutcomeEvidenceRefTooLong);
        }

        let key = (
            forecaster_id.to_owned(),
            target_id.to_owned(),
            scope.to_owned(),
        );
        let ledger = self
            .scopes
            .get_mut(&key)
            .ok_or(CalibrationError::ForecastNotFound)?;

        if ledger.seen_evaluation_units.contains(evaluation_unit_id) {
            return Err(CalibrationError::DuplicateEvaluationUnit);
        }
        let probability = *ledger
            .pending_forecasts
            .get(evaluation_unit_id)
            .ok_or(CalibrationError::ForecastNotFound)?;

        if ledger
            .seen_outcome_evidence_refs
            .contains(outcome_evidence_ref)
        {
            return Err(CalibrationError::DuplicateOutcomeEvidenceRef);
        }
        if ledger.seen_evaluation_units.len() >= self.policy.max_evaluation_units {
            return Err(CalibrationError::EvaluationUnitCapacityExceeded);
        }

        ledger
            .seen_evaluation_units
            .insert(evaluation_unit_id.to_owned());
        ledger
            .seen_outcome_evidence_refs
            .insert(outcome_evidence_ref.to_owned());
        ledger.resolution_evidence_refs.insert(
            evaluation_unit_id.to_owned(),
            outcome_evidence_ref.to_owned(),
        );
        ledger.pending_forecasts.remove(evaluation_unit_id);
        ledger.outcomes.push_back(ForecastOutcome {
            probability,
            occurred,
        });
        while ledger.outcomes.len() > self.policy.rolling_window {
            ledger.outcomes.pop_front();
        }

        Ok(())
    }

    /// Retrieve the outcome-evidence reference retained for a resolved evaluation unit.
    #[must_use]
    pub fn resolution_evidence_ref(
        &self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
        evaluation_unit_id: &str,
    ) -> Option<&str> {
        self.scopes
            .get(&(
                forecaster_id.to_owned(),
                target_id.to_owned(),
                scope.to_owned(),
            ))?
            .resolution_evidence_refs
            .get(evaluation_unit_id)
            .map(String::as_str)
    }

    /// Record a forecast and its subsequently observed binary outcome atomically.
    ///
    /// This method is for validated historical/batch imports. For live runtime
    /// forecasts, use `issue_forecast` followed by `resolve_forecast` so that
    /// resolution cannot precede issuance and an evidence reference is retained.
    ///
    /// evaluation_unit_id identifies the independent decision being scored,
    /// not a message, retry, agent count, or forwarding event.
    pub fn record_outcome(
        &mut self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
        evaluation_unit_id: &str,
        forecast_probability: f64,
        occurred: bool,
    ) -> Result<(), CalibrationError> {
        validate_calibration_ids(forecaster_id, target_id, scope, evaluation_unit_id)?;
        validate_probability(forecast_probability)?;

        let key = (
            forecaster_id.to_owned(),
            target_id.to_owned(),
            scope.to_owned(),
        );
        if !self.scopes.contains_key(&key) && self.scopes.len() >= self.policy.max_scopes {
            return Err(CalibrationError::ScopeCapacityExceeded);
        }
        let ledger = self.scopes.entry(key).or_default();

        if ledger.seen_evaluation_units.contains(evaluation_unit_id)
            || ledger.pending_forecasts.contains_key(evaluation_unit_id)
        {
            return Err(CalibrationError::DuplicateEvaluationUnit);
        }
        if ledger.seen_evaluation_units.len() + ledger.pending_forecasts.len()
            >= self.policy.max_evaluation_units
        {
            return Err(CalibrationError::EvaluationUnitCapacityExceeded);
        }

        ledger
            .seen_evaluation_units
            .insert(evaluation_unit_id.to_owned());
        ledger.outcomes.push_back(ForecastOutcome {
            probability: forecast_probability,
            occurred,
        });
        while ledger.outcomes.len() > self.policy.rolling_window {
            ledger.outcomes.pop_front();
        }

        Ok(())
    }

    /// Return rolling calibration metrics for one directed forecaster-target pair and exact scope.
    #[must_use]
    pub fn summary(
        &self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
    ) -> Option<CalibrationSummary> {
        let ledger = self.scopes.get(&(
            forecaster_id.to_owned(),
            target_id.to_owned(),
            scope.to_owned(),
        ))?;
        if ledger.outcomes.is_empty() {
            return None;
        }

        let observations = ledger.outcomes.len();
        let mut probability_sum = 0.0;
        let mut outcome_sum = 0.0;
        let mut brier_sum = 0.0;
        let mut bin_counts = vec![0usize; self.policy.bins];
        let mut bin_probability_sums = vec![0.0f64; self.policy.bins];
        let mut bin_outcome_sums = vec![0.0f64; self.policy.bins];

        for record in &ledger.outcomes {
            let outcome = if record.occurred { 1.0 } else { 0.0 };
            probability_sum += record.probability;
            outcome_sum += outcome;
            brier_sum += (record.probability - outcome).powi(2);

            let bin =
                ((record.probability * self.policy.bins as f64) as usize).min(self.policy.bins - 1);
            bin_counts[bin] += 1;
            bin_probability_sums[bin] += record.probability;
            bin_outcome_sums[bin] += outcome;
        }

        let expected_calibration_error = bin_counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0)
            .map(|(bin, count)| {
                let count_f = *count as f64;
                let mean_probability = bin_probability_sums[bin] / count_f;
                let observed_frequency = bin_outcome_sums[bin] / count_f;
                count_f / observations as f64 * (mean_probability - observed_frequency).abs()
            })
            .sum();

        Some(CalibrationSummary {
            observations,
            mean_forecast_probability: probability_sum / observations as f64,
            observed_frequency: outcome_sum / observations as f64,
            brier_score: brier_sum / observations as f64,
            expected_calibration_error,
            rolling_window: self.policy.rolling_window,
        })
    }

    /// Assess forecast quality under the configured policy.
    ///
    /// No data and insufficient data are explicit states; neither is treated
    /// as zero error or a positive trust signal.
    #[must_use]
    pub fn assess(
        &self,
        forecaster_id: &str,
        target_id: &str,
        scope: &str,
    ) -> CalibrationAssessment {
        let Some(summary) = self.summary(forecaster_id, target_id, scope) else {
            return CalibrationAssessment {
                disposition: CalibrationDisposition::NoData,
                summary: None,
            };
        };

        let disposition = if summary.observations < self.policy.min_observations {
            CalibrationDisposition::InsufficientData {
                observed: summary.observations,
                required: self.policy.min_observations,
            }
        } else if summary.brier_score <= self.policy.max_brier_score
            && summary.expected_calibration_error <= self.policy.max_expected_calibration_error
        {
            CalibrationDisposition::MeetsPolicy {
                brier_score: summary.brier_score,
                expected_calibration_error: summary.expected_calibration_error,
            }
        } else {
            CalibrationDisposition::OutsidePolicy {
                brier_score: summary.brier_score,
                expected_calibration_error: summary.expected_calibration_error,
            }
        };

        CalibrationAssessment {
            disposition,
            summary: Some(summary),
        }
    }

    #[must_use]
    /// Return the policy governing this registry.
    pub fn policy(&self) -> CalibrationPolicy {
        self.policy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_policy() -> CalibrationPolicy {
        CalibrationPolicy {
            min_observations: 5,
            bins: 5,
            rolling_window: 10,
            max_scopes: 8,
            max_evaluation_units: 100,
            max_pending_forecasts_per_scope: 8,
            max_brier_score: 0.20,
            max_expected_calibration_error: 0.10,
        }
    }

    #[test]
    fn no_data_is_not_a_positive_assessment() {
        let registry = SocialPredictionCalibration::default();
        let assessment = registry.assess("self", "target-a", "navigation/v1");
        assert_eq!(assessment.disposition, CalibrationDisposition::NoData);
        assert!(!assessment.meets_policy());
    }

    #[test]
    fn insufficient_evidence_is_explicit() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        for index in 0..4 {
            registry
                .record_outcome(
                    "self",
                    "target-a",
                    "navigation/v1",
                    &format!("task-{index}"),
                    0.9,
                    true,
                )
                .unwrap();
        }

        let assessment = registry.assess("self", "target-a", "navigation/v1");
        assert_eq!(
            assessment.disposition,
            CalibrationDisposition::InsufficientData {
                observed: 4,
                required: 5
            }
        );
    }

    #[test]
    fn calibrated_forecasts_meet_policy() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        for index in 0..10 {
            registry
                .record_outcome(
                    "self",
                    "target-a",
                    "navigation/v1",
                    &format!("task-{index}"),
                    0.9,
                    index < 9,
                )
                .unwrap();
        }

        let assessment = registry.assess("self", "target-a", "navigation/v1");
        assert!(assessment.meets_policy());
        let summary = assessment.summary.unwrap();
        assert!((summary.brier_score - 0.09).abs() < 1e-12);
        assert!(summary.expected_calibration_error < 1e-12);
    }

    #[test]
    fn confidently_wrong_forecasts_fail_policy() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        for index in 0..10 {
            registry
                .record_outcome(
                    "self",
                    "target-a",
                    "navigation/v1",
                    &format!("task-{index}"),
                    0.9,
                    false,
                )
                .unwrap();
        }

        let assessment = registry.assess("self", "target-a", "navigation/v1");
        assert!(matches!(
            assessment.disposition,
            CalibrationDisposition::OutsidePolicy { .. }
        ));
    }

    #[test]
    fn duplicate_evaluation_unit_cannot_inflate_sample_count() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        registry
            .record_outcome("self", "target-a", "navigation/v1", "task-1", 0.9, true)
            .unwrap();
        assert_eq!(
            registry.record_outcome("self", "target-a", "navigation/v1", "task-1", 0.9, true),
            Err(CalibrationError::DuplicateEvaluationUnit)
        );
        assert_eq!(
            registry
                .summary("self", "target-a", "navigation/v1")
                .unwrap()
                .observations,
            1
        );
    }

    #[test]
    fn invalid_probabilities_are_rejected() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        assert_eq!(
            registry.record_outcome(
                "self",
                "target-a",
                "navigation/v1",
                "task-1",
                f64::NAN,
                true
            ),
            Err(CalibrationError::InvalidProbability)
        );
        assert_eq!(
            registry.record_outcome("self", "target-a", "navigation/v1", "task-2", 1.01, true),
            Err(CalibrationError::InvalidProbability)
        );
        assert!(
            registry
                .summary("self", "target-a", "navigation/v1")
                .is_none()
        );
    }

    #[test]
    fn calibration_is_isolated_by_forecaster_target_and_scope() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        for index in 0..10 {
            registry
                .record_outcome(
                    "self",
                    "target-a",
                    "navigation/v1",
                    &format!("a-{index}"),
                    0.9,
                    true,
                )
                .unwrap();
            registry
                .record_outcome(
                    "self",
                    "target-a",
                    "medical/v1",
                    &format!("m-{index}"),
                    0.1,
                    false,
                )
                .unwrap();
            registry
                .record_outcome(
                    "self",
                    "target-b",
                    "navigation/v1",
                    &format!("b-{index}"),
                    0.1,
                    false,
                )
                .unwrap();
        }

        assert!(
            registry
                .assess("self", "target-a", "navigation/v1")
                .meets_policy()
        );
        assert!(
            registry
                .assess("self", "target-a", "medical/v1")
                .meets_policy()
        );
        assert!(
            registry
                .assess("self", "target-b", "navigation/v1")
                .meets_policy()
        );
        assert!(registry.summary("self", "target-b", "medical/v1").is_none());
    }

    #[test]
    fn calibration_is_isolated_by_forecaster() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        for index in 0..10 {
            registry
                .record_outcome(
                    "self",
                    "target",
                    "navigation/v1",
                    &format!("self-{index}"),
                    0.9,
                    true,
                )
                .unwrap();
            registry
                .record_outcome(
                    "peer-a",
                    "target",
                    "navigation/v1",
                    &format!("peer-{index}"),
                    0.1,
                    false,
                )
                .unwrap();
        }

        assert!(
            registry
                .assess("self", "target", "navigation/v1")
                .meets_policy()
        );
        assert!(
            registry
                .assess("peer-a", "target", "navigation/v1")
                .meets_policy()
        );
        assert!(
            registry
                .summary("peer-b", "target", "navigation/v1")
                .is_none()
        );
    }

    #[test]
    fn rolling_window_detects_recent_calibration_collapse() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        for index in 0..10 {
            registry
                .record_outcome(
                    "self",
                    "target-a",
                    "navigation/v1",
                    &format!("good-{index}"),
                    0.9,
                    true,
                )
                .unwrap();
        }
        assert!(
            registry
                .assess("self", "target-a", "navigation/v1")
                .meets_policy()
        );

        for index in 0..10 {
            registry
                .record_outcome(
                    "self",
                    "target-a",
                    "navigation/v1",
                    &format!("bad-{index}"),
                    0.9,
                    false,
                )
                .unwrap();
        }

        let summary = registry
            .summary("self", "target-a", "navigation/v1")
            .unwrap();
        assert_eq!(summary.observations, 10);
        assert!((summary.brier_score - 0.81).abs() < 1e-12);
        assert!(
            !registry
                .assess("self", "target-a", "navigation/v1")
                .meets_policy()
        );
    }

    #[test]
    fn duplicate_protection_survives_window_eviction() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        registry
            .record_outcome("self", "target-a", "navigation/v1", "task-0", 0.9, true)
            .unwrap();
        for index in 1..=10 {
            registry
                .record_outcome(
                    "self",
                    "target-a",
                    "navigation/v1",
                    &format!("task-{index}"),
                    0.9,
                    true,
                )
                .unwrap();
        }
        assert_eq!(
            registry.record_outcome("self", "target-a", "navigation/v1", "task-0", 0.9, true),
            Err(CalibrationError::DuplicateEvaluationUnit)
        );
    }

    #[test]
    fn live_forecast_must_be_issued_before_resolution() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        assert_eq!(
            registry.resolve_forecast(
                "self",
                "target-a",
                "navigation/v1",
                "decision-1",
                true,
                "evidence://1"
            ),
            Err(CalibrationError::ForecastNotFound)
        );
        assert!(
            registry
                .summary("self", "target-a", "navigation/v1")
                .is_none()
        );
    }

    #[test]
    fn pending_forecast_is_not_scored_until_evidence_backed_resolution() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        registry
            .issue_forecast("self", "target-a", "navigation/v1", "decision-1", 0.9)
            .unwrap();

        assert!(
            registry
                .summary("self", "target-a", "navigation/v1")
                .is_none()
        );
        assert_eq!(
            registry.issue_forecast("self", "target-a", "navigation/v1", "decision-1", 0.1),
            Err(CalibrationError::DuplicateEvaluationUnit)
        );
        assert_eq!(
            registry.resolve_forecast("self", "target-a", "navigation/v1", "decision-1", true, " "),
            Err(CalibrationError::EmptyOutcomeEvidenceRef)
        );
        assert!(
            registry
                .summary("self", "target-a", "navigation/v1")
                .is_none()
        );

        registry
            .resolve_forecast(
                "self",
                "target-a",
                "navigation/v1",
                "decision-1",
                true,
                "sha256:outcome-1",
            )
            .unwrap();
        let summary = registry
            .summary("self", "target-a", "navigation/v1")
            .unwrap();
        assert_eq!(summary.observations, 1);
        assert!((summary.brier_score - 0.01).abs() < 1e-12);
        assert_eq!(
            registry.resolution_evidence_ref("self", "target-a", "navigation/v1", "decision-1"),
            Some("sha256:outcome-1")
        );
    }

    #[test]
    fn forecast_resolution_is_one_shot_and_evidence_refs_cannot_be_reused() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        registry
            .issue_forecast("self", "target-a", "navigation/v1", "decision-1", 0.9)
            .unwrap();
        registry
            .resolve_forecast(
                "self",
                "target-a",
                "navigation/v1",
                "decision-1",
                true,
                "sha256:shared",
            )
            .unwrap();
        assert_eq!(
            registry.resolve_forecast(
                "self",
                "target-a",
                "navigation/v1",
                "decision-1",
                true,
                "sha256:other"
            ),
            Err(CalibrationError::DuplicateEvaluationUnit)
        );

        registry
            .issue_forecast("self", "target-a", "navigation/v1", "decision-2", 0.9)
            .unwrap();
        assert_eq!(
            registry.resolve_forecast(
                "self",
                "target-a",
                "navigation/v1",
                "decision-2",
                true,
                "sha256:shared"
            ),
            Err(CalibrationError::DuplicateOutcomeEvidenceRef)
        );
        assert!(
            registry
                .summary("self", "target-a", "navigation/v1")
                .unwrap()
                .observations
                == 1
        );
    }

    #[test]
    fn pending_forecast_capacity_and_total_id_capacity_are_bounded() {
        let policy = CalibrationPolicy {
            max_pending_forecasts_per_scope: 1,
            max_evaluation_units: 2,
            rolling_window: 2,
            min_observations: 1,
            ..small_policy()
        };
        let mut registry = SocialPredictionCalibration::new(policy).unwrap();
        registry
            .issue_forecast("self", "target-a", "navigation/v1", "decision-1", 0.9)
            .unwrap();
        assert_eq!(
            registry.issue_forecast("self", "target-a", "navigation/v1", "decision-2", 0.9),
            Err(CalibrationError::PendingForecastCapacityExceeded)
        );
        registry
            .resolve_forecast(
                "self",
                "target-a",
                "navigation/v1",
                "decision-1",
                true,
                "sha256:one",
            )
            .unwrap();
        registry
            .issue_forecast("self", "target-a", "navigation/v1", "decision-2", 0.9)
            .unwrap();
        assert_eq!(
            registry.issue_forecast("self", "target-a", "navigation/v1", "decision-3", 0.9),
            Err(CalibrationError::EvaluationUnitCapacityExceeded)
        );
    }

    #[test]
    fn overlong_calibration_identifiers_and_evidence_refs_are_rejected() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        let too_long = "x".repeat(MAX_CALIBRATION_ID_BYTES + 1);
        assert_eq!(
            registry.issue_forecast(&too_long, "target-a", "navigation/v1", "decision", 0.5),
            Err(CalibrationError::IdentifierTooLong)
        );
        registry
            .issue_forecast("self", "target-a", "navigation/v1", "decision", 0.5)
            .unwrap();
        let long_ref = "r".repeat(MAX_OUTCOME_EVIDENCE_REF_BYTES + 1);
        assert_eq!(
            registry.resolve_forecast(
                "self",
                "target-a",
                "navigation/v1",
                "decision",
                true,
                &long_ref
            ),
            Err(CalibrationError::OutcomeEvidenceRefTooLong)
        );
        assert!(
            registry
                .summary("self", "target-a", "navigation/v1")
                .is_none()
        );
    }

    #[test]
    fn scope_capacity_is_bounded() {
        let mut registry = SocialPredictionCalibration::new(CalibrationPolicy {
            max_scopes: 1,
            ..small_policy()
        })
        .unwrap();

        registry
            .record_outcome("self", "target-a", "navigation/v1", "task-1", 0.9, true)
            .unwrap();
        assert_eq!(
            registry.record_outcome("self", "target-b", "navigation/v1", "task-2", 0.9, true),
            Err(CalibrationError::ScopeCapacityExceeded)
        );
    }

    #[test]
    fn evaluation_unit_capacity_is_bounded() {
        let mut registry = SocialPredictionCalibration::new(CalibrationPolicy {
            min_observations: 2,
            rolling_window: 2,
            max_evaluation_units: 2,
            max_pending_forecasts_per_scope: 2,
            ..small_policy()
        })
        .unwrap();

        registry
            .record_outcome("self", "target", "navigation/v1", "task-1", 0.9, true)
            .unwrap();
        registry
            .record_outcome("self", "target", "navigation/v1", "task-2", 0.9, true)
            .unwrap();
        assert_eq!(
            registry.record_outcome("self", "target", "navigation/v1", "task-3", 0.9, true),
            Err(CalibrationError::EvaluationUnitCapacityExceeded)
        );
    }

    #[test]
    fn empty_identifiers_and_invalid_policies_are_rejected() {
        let mut registry = SocialPredictionCalibration::new(small_policy()).unwrap();
        assert_eq!(
            registry.record_outcome("", "target", "scope", "task-0", 0.5, true),
            Err(CalibrationError::EmptyForecasterId)
        );
        assert_eq!(
            registry.record_outcome("self", "", "scope", "task-1", 0.5, true),
            Err(CalibrationError::EmptyTargetId)
        );
        assert_eq!(
            registry.record_outcome("self", "target", "", "task-2", 0.5, true),
            Err(CalibrationError::EmptyScope)
        );
        assert!(matches!(
            SocialPredictionCalibration::new(CalibrationPolicy {
                bins: 0,
                ..small_policy()
            }),
            Err(CalibrationError::InvalidPolicy)
        ));
        assert!(matches!(
            SocialPredictionCalibration::new(CalibrationPolicy {
                min_observations: 11,
                rolling_window: 10,
                ..small_policy()
            }),
            Err(CalibrationError::InvalidPolicy)
        ));
    }
}
