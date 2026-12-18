// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Deterministic, budget-aware selection of the next observation.
//!
//! This crate chooses among observations that have already been made
//! available and authorized by their owning adapters. It does not capture
//! screens, request consent, grant permissions, run models, or execute
//! desktop actions. The estimated information gain is a policy input; the
//! evaluator must measure realized information gain independently.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;

/// Observation channel that can acquire additional information.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationModality {
    /// Refresh the full selected desktop/window frame.
    Screenshot,
    /// Acquire a higher-resolution region of an existing frame.
    ScreenCrop,
    /// Query the operating-system accessibility tree.
    AccessibilityTree,
    /// Run text extraction over a frame or region.
    Ocr,
    /// Invoke a vision-language model.
    VisionLanguageModel,
    /// Query a structured application state interface.
    ApplicationState,
    /// Read a bounded terminal/process result.
    TerminalOutput,
}

/// Decision objective used to value the next observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionObjective {
    /// Reduce predictive uncertainty measured in bits.
    InformationGain,
    /// Reduce expected loss for the current decision, normalized to [0, 1].
    ///
    /// This is useful when uncertainty about some facts is irrelevant to the
    /// action at hand. The planner must estimate expected decision-loss change,
    /// not simply reuse entropy reduction.
    DecisionLossReduction,
}

/// Candidate measurement with estimated benefit, resource cost, and external
/// permission state.
///
/// `expected_information_gain_bits` is a prediction used for scheduling,
/// not a ground-truth score. It must be evaluated against realized outcomes.
/// `consent_valid` and `scope_authorized` are supplied by the permission
/// owner; this policy can only reject candidates, never grant permission.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationCandidate {
    /// Stable identifier within one decision cycle.
    pub id: String,
    /// Observation channel.
    pub modality: ObservationModality,
    /// Predicted reduction in decision-relevant uncertainty, in bits.
    pub expected_information_gain_bits: f64,
    /// Optional reduction in normalized expected decision loss, in [0, 1].
    /// Required when the policy objective is DecisionLossReduction.
    pub expected_decision_loss_reduction: Option<f64>,
    /// Predicted wall-clock cost in milliseconds.
    pub expected_latency_ms: f64,
    /// Maximum expected source bytes read or transferred.
    pub observation_bytes: u64,
    /// Number of model calls required by the observation.
    pub model_calls: u32,
    /// Estimated privacy exposure in [0, 1].
    pub privacy_exposure: f64,
    /// Whether the sensor/provider is currently available.
    pub available: bool,
    /// Whether capture/data consent is currently valid.
    pub consent_valid: bool,
    /// Whether the requested source and operation are within granted scope.
    pub scope_authorized: bool,
}

/// Hard resource ceilings for one observation decision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationBudget {
    /// Maximum allowed observation latency in milliseconds.
    pub max_latency_ms: f64,
    /// Maximum source bytes to inspect or transfer.
    pub max_observation_bytes: u64,
    /// Maximum model calls allowed for the next observation.
    pub max_model_calls: u32,
    /// Maximum privacy exposure score in [0, 1].
    pub max_privacy_exposure: f64,
    /// Minimum predicted information gain when objective is InformationGain.
    pub minimum_information_gain_bits: f64,
    /// Minimum normalized decision-loss reduction when that objective is selected.
    pub minimum_decision_loss_reduction: f64,
}

/// Relative weights for normalizing resource costs against the declared
/// observation budget. All values must be finite and non-negative; at least
/// one must be positive.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationCostWeights {
    /// Weight assigned to latency fraction.
    pub latency: f64,
    /// Weight assigned to observation-byte fraction.
    pub bytes: f64,
    /// Weight assigned to model-call fraction.
    pub model_calls: f64,
    /// Weight assigned to privacy-exposure fraction.
    pub privacy: f64,
}

/// Policy settings for one observation decision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActivePerceptionPolicy {
    /// Hard ceilings.
    pub budget: ObservationBudget,
    /// Objective used to rank feasible observations.
    pub objective: SelectionObjective,
    /// Relative cost weights.
    pub weights: ObservationCostWeights,
}

impl ActivePerceptionPolicy {
    /// Validate that all hard ceilings and weights are usable.
    pub fn validate(&self) -> Result<(), PolicyError> {
        let b = self.budget;
        let w = self.weights;
        let weight_sum = w.latency + w.bytes + w.model_calls + w.privacy;
        if !b.max_latency_ms.is_finite()
            || b.max_latency_ms <= 0.0
            || b.max_observation_bytes == 0
            || b.max_model_calls == 0
            || !b.max_privacy_exposure.is_finite()
            || !(0.0..=1.0).contains(&b.max_privacy_exposure)
            || !b.minimum_information_gain_bits.is_finite()
            || b.minimum_information_gain_bits < 0.0
            || !b.minimum_decision_loss_reduction.is_finite()
            || !(0.0..=1.0).contains(&b.minimum_decision_loss_reduction)
            || !w.latency.is_finite()
            || !w.bytes.is_finite()
            || !w.model_calls.is_finite()
            || !w.privacy.is_finite()
            || w.latency < 0.0
            || w.bytes < 0.0
            || w.model_calls < 0.0
            || w.privacy < 0.0
            || !weight_sum.is_finite()
            || weight_sum <= 0.0
        {
            return Err(PolicyError::InvalidBudget);
        }
        Ok(())
    }
}

/// Why an observation candidate was not selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectionReason {
    /// The modality/provider is unavailable.
    Unavailable,
    /// The capture/data consent is missing or has been revoked.
    ConsentInvalid,
    /// The requested source/action is outside the granted scope.
    OutOfScope,
    /// The selected information or decision-value objective is below threshold.
    InsufficientExpectedValue,
    /// One or more resource ceilings would be exceeded.
    BudgetExceeded,
    /// Another feasible candidate had a higher deterministic utility score.
    LowerUtility,
}

/// Candidate together with the reason it was not selected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedObservation {
    /// Candidate identifier.
    pub candidate_id: String,
    /// Rejection reason.
    pub reason: RejectionReason,
}

/// Selected observation and its predicted efficiency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationChoice {
    /// Selected candidate identifier.
    pub candidate_id: String,
    /// Selected observation channel.
    pub modality: ObservationModality,
    /// Predicted information gain, even when it is not the selected objective.
    pub expected_information_gain_bits: f64,
    /// Optional predicted normalized decision-loss reduction.
    pub expected_decision_loss_reduction: Option<f64>,
    /// Objective that determined this choice.
    pub objective: SelectionObjective,
    /// Predicted value under the selected objective.
    pub predicted_objective_value: f64,
    /// Weighted normalized resource cost.
    pub normalized_cost: f64,
    /// Predicted selected-objective value per normalized cost unit.
    pub utility_score: f64,
    /// Resource ceilings used by this selection.
    pub expected_latency_ms: f64,
    /// Resource ceilings used by this selection.
    pub observation_bytes: u64,
    /// Model calls expected.
    pub model_calls: u32,
    /// Estimated privacy exposure.
    pub privacy_exposure: f64,
}

/// Result of evaluating all candidates for one observation cycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionReport {
    /// Best feasible observation under the configured weighted-utility policy,
    /// or None when the policy should abstain.
    pub selected: Option<ObservationChoice>,
    /// Non-dominated feasible observations across value, latency, bytes,
    /// model calls, and privacy exposure. These expose trade-offs hidden by
    /// a single weighted score.
    pub pareto_frontier: Vec<ObservationChoice>,
    /// Rejected candidates and their reasons.
    pub rejected: Vec<RejectedObservation>,
}

/// Invalid policy or candidate data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyError {
    /// A hard ceiling or cost weight is invalid.
    InvalidBudget,
    /// Candidate values are invalid or non-finite.
    InvalidCandidate,
    /// Candidate ID is empty or duplicated in the same decision cycle.
    InvalidCandidateId,
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBudget => write!(f, "active-perception budget or weights are invalid"),
            Self::InvalidCandidate => write!(f, "observation candidate contains invalid values"),
            Self::InvalidCandidateId => write!(f, "observation candidate IDs must be non-empty and unique"),
        }
    }
}

impl std::error::Error for PolicyError {}

#[derive(Debug)]
struct ScoredCandidate<'a> {
    candidate: &'a ObservationCandidate,
    normalized_cost: f64,
    predicted_objective_value: f64,
    utility_score: f64,
}

/// Choose exactly one next observation using a deterministic, greedy
/// selected-objective-value-per-normalized-cost policy.
///
/// The report also returns the Pareto frontier of feasible candidates across
/// value and resource dimensions. This makes the trade-offs visible even when
/// scalar weights select one preferred candidate.
///
/// This is an intentionally transparent baseline, not an optimal solution to
/// the multi-dimensional knapsack problem. The caller should ingest the
/// observation, update its belief, recompute candidate estimates, and call
/// this function again. A None selection means stop/abstain for this cycle.
pub fn select_next_observation(
    candidates: &[ObservationCandidate],
    policy: ActivePerceptionPolicy,
) -> Result<SelectionReport, PolicyError> {
    policy.validate()?;

    let mut ids = HashSet::with_capacity(candidates.len());
    let mut rejected = Vec::new();
    let mut eligible = Vec::new();

    for candidate in candidates {
        if candidate.id.trim().is_empty() || !ids.insert(candidate.id.as_str()) {
            return Err(PolicyError::InvalidCandidateId);
        }
        if !candidate.expected_information_gain_bits.is_finite()
            || candidate.expected_information_gain_bits < 0.0
            || candidate.expected_decision_loss_reduction.is_some_and(|value| {
                !value.is_finite() || !(0.0..=1.0).contains(&value)
            })
            || !candidate.expected_latency_ms.is_finite()
            || candidate.expected_latency_ms < 0.0
            || !candidate.privacy_exposure.is_finite()
            || !(0.0..=1.0).contains(&candidate.privacy_exposure)
        {
            return Err(PolicyError::InvalidCandidate);
        }

        let mut reason = if !candidate.available {
            Some(RejectionReason::Unavailable)
        } else if !candidate.consent_valid {
            Some(RejectionReason::ConsentInvalid)
        } else if !candidate.scope_authorized {
            Some(RejectionReason::OutOfScope)
        } else if exceeds_budget(candidate, policy.budget) {
            Some(RejectionReason::BudgetExceeded)
        } else {
            None
        };

        let objective_value = if reason.is_none() {
            let value = match policy.objective {
                SelectionObjective::InformationGain => Some(candidate.expected_information_gain_bits),
                SelectionObjective::DecisionLossReduction => {
                    candidate.expected_decision_loss_reduction
                }
            }
            .ok_or(PolicyError::InvalidCandidate)?;
            let minimum = match policy.objective {
                SelectionObjective::InformationGain => policy.budget.minimum_information_gain_bits,
                SelectionObjective::DecisionLossReduction => {
                    policy.budget.minimum_decision_loss_reduction
                }
            };
            if value < minimum {
                reason = Some(RejectionReason::InsufficientExpectedValue);
            }
            Some(value)
        } else {
            None
        };

        if let Some(reason) = reason {
            rejected.push(RejectedObservation {
                candidate_id: candidate.id.clone(),
                reason,
            });
            continue;
        }

        let normalized_cost = normalized_cost(candidate, policy);
        let predicted_objective_value =
            objective_value.expect("eligible candidate has an objective value");
        let denominator = normalized_cost.max(f64::EPSILON);
        let utility_score = (predicted_objective_value / denominator).min(f64::MAX);

        eligible.push(ScoredCandidate {
            candidate,
            normalized_cost,
            predicted_objective_value,
            utility_score,
        });
    }

    eligible.sort_by(|left, right| {
        right
            .utility_score
            .total_cmp(&left.utility_score)
            .then_with(|| left.candidate.id.cmp(&right.candidate.id))
    });

    let selected = eligible.first().map(|best| observation_choice(best, policy));

    let pareto_frontier = eligible
        .iter()
        .enumerate()
        .filter(|(index, candidate)| {
            !eligible.iter().enumerate().any(|(other_index, other)| {
                other_index != *index && dominates(other, candidate)
            })
        })
        .map(|(_, candidate)| observation_choice(candidate, policy))
        .collect();

    for lower in eligible.iter().skip(1) {
        rejected.push(RejectedObservation {
            candidate_id: lower.candidate.id.clone(),
            reason: RejectionReason::LowerUtility,
        });
    }

    Ok(SelectionReport {
        selected,
        pareto_frontier,
        rejected,
    })
}

fn observation_choice(
    candidate: &ScoredCandidate<'_>,
    policy: ActivePerceptionPolicy,
) -> ObservationChoice {
    ObservationChoice {
        candidate_id: candidate.candidate.id.clone(),
        modality: candidate.candidate.modality,
        expected_information_gain_bits: candidate.candidate.expected_information_gain_bits,
        expected_decision_loss_reduction: candidate.candidate.expected_decision_loss_reduction,
        objective: policy.objective,
        predicted_objective_value: candidate.predicted_objective_value,
        normalized_cost: candidate.normalized_cost,
        utility_score: candidate.utility_score,
        expected_latency_ms: candidate.candidate.expected_latency_ms,
        observation_bytes: candidate.candidate.observation_bytes,
        model_calls: candidate.candidate.model_calls,
        privacy_exposure: candidate.candidate.privacy_exposure,
    }
}

/// Returns true when left is no worse than right on the selected objective
/// and every resource dimension, and strictly better on at least one. For
/// exact ties, the lexicographically smaller candidate ID dominates to keep
/// the frontier deterministic and free of duplicate-equivalent points.
fn dominates(left: &ScoredCandidate<'_>, right: &ScoredCandidate<'_>) -> bool {
    let value_cmp = left
        .predicted_objective_value
        .total_cmp(&right.predicted_objective_value);
    let latency_cmp = left
        .candidate
        .expected_latency_ms
        .total_cmp(&right.candidate.expected_latency_ms);
    let bytes_cmp = left
        .candidate
        .observation_bytes
        .cmp(&right.candidate.observation_bytes);
    let calls_cmp = left.candidate.model_calls.cmp(&right.candidate.model_calls);
    let privacy_cmp = left
        .candidate
        .privacy_exposure
        .total_cmp(&right.candidate.privacy_exposure);

    let no_worse = value_cmp != std::cmp::Ordering::Less
        && latency_cmp != std::cmp::Ordering::Greater
        && bytes_cmp != std::cmp::Ordering::Greater
        && calls_cmp != std::cmp::Ordering::Greater
        && privacy_cmp != std::cmp::Ordering::Greater;
    if !no_worse {
        return false;
    }

    let strictly_better = value_cmp == std::cmp::Ordering::Greater
        || latency_cmp == std::cmp::Ordering::Less
        || bytes_cmp == std::cmp::Ordering::Less
        || calls_cmp == std::cmp::Ordering::Less
        || privacy_cmp == std::cmp::Ordering::Less;

    strictly_better || left.candidate.id < right.candidate.id
}

fn exceeds_budget(candidate: &ObservationCandidate, budget: ObservationBudget) -> bool {
    candidate.expected_latency_ms > budget.max_latency_ms
        || candidate.observation_bytes > budget.max_observation_bytes
        || candidate.model_calls > budget.max_model_calls
        || candidate.privacy_exposure > budget.max_privacy_exposure
}

fn normalized_cost(
    candidate: &ObservationCandidate,
    policy: ActivePerceptionPolicy,
) -> f64 {
    let budget = policy.budget;
    let weights = policy.weights;

    let latency_cost = weights.latency * candidate.expected_latency_ms / budget.max_latency_ms;
    let byte_cost = weights.bytes * candidate.observation_bytes as f64
        / budget.max_observation_bytes as f64;
    let model_cost = weights.model_calls * candidate.model_calls as f64
        / budget.max_model_calls as f64;
    let privacy_cost = if budget.max_privacy_exposure > 0.0 {
        weights.privacy * candidate.privacy_exposure / budget.max_privacy_exposure
    } else {
        0.0
    };

    latency_cost + byte_cost + model_cost + privacy_cost
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> ActivePerceptionPolicy {
        ActivePerceptionPolicy {
            budget: ObservationBudget {
                max_latency_ms: 1_000.0,
                max_observation_bytes: 10_000_000,
                max_model_calls: 4,
                max_privacy_exposure: 1.0,
                minimum_information_gain_bits: 0.1,
                minimum_decision_loss_reduction: 0.05,
            },
            objective: SelectionObjective::InformationGain,
            weights: ObservationCostWeights {
                latency: 1.0,
                bytes: 1.0,
                model_calls: 1.0,
                privacy: 1.0,
            },
        }
    }

    fn candidate(id: &str, modality: ObservationModality, gain: f64) -> ObservationCandidate {
        ObservationCandidate {
            id: id.to_string(),
            modality,
            expected_information_gain_bits: gain,
            expected_decision_loss_reduction: Some((gain / 10.0).min(1.0)),
            expected_latency_ms: 100.0,
            observation_bytes: 100_000,
            model_calls: 0,
            privacy_exposure: 0.0,
            available: true,
            consent_valid: true,
            scope_authorized: true,
        }
    }

    #[test]
    fn selects_highest_information_gain_per_normalized_cost() {
        let mut expensive_vlm = candidate("vlm", ObservationModality::VisionLanguageModel, 2.0);
        expensive_vlm.expected_latency_ms = 800.0;
        expensive_vlm.observation_bytes = 4_000_000;
        expensive_vlm.model_calls = 1;

        let mut cheap_accessibility = candidate("atspi", ObservationModality::AccessibilityTree, 1.2);
        cheap_accessibility.expected_latency_ms = 40.0;
        cheap_accessibility.observation_bytes = 20_000;

        let report = select_next_observation(&[expensive_vlm, cheap_accessibility], policy()).unwrap();
        assert_eq!(report.selected.unwrap().candidate_id, "atspi");
        assert_eq!(report.rejected[0].candidate_id, "vlm");
        assert_eq!(report.rejected[0].reason, RejectionReason::LowerUtility);
    }

    #[test]
    fn pareto_frontier_excludes_candidates_dominated_on_every_dimension() {
        let mut best = candidate("best", ObservationModality::AccessibilityTree, 2.0);
        best.expected_latency_ms = 50.0;
        best.observation_bytes = 50_000;
        best.model_calls = 0;
        best.privacy_exposure = 0.0;

        let mut dominated = candidate("dominated", ObservationModality::VisionLanguageModel, 1.0);
        dominated.expected_latency_ms = 200.0;
        dominated.observation_bytes = 500_000;
        dominated.model_calls = 2;
        dominated.privacy_exposure = 0.5;

        let report = select_next_observation(&[dominated, best], policy()).unwrap();
        assert_eq!(report.selected.as_ref().unwrap().candidate_id, "best");
        assert_eq!(report.pareto_frontier.len(), 1);
        assert_eq!(report.pareto_frontier[0].candidate_id, "best");
    }

    #[test]
    fn pareto_frontier_preserves_real_tradeoffs_hidden_by_scalar_weights() {
        let mut low_latency = candidate("low-latency", ObservationModality::AccessibilityTree, 0.5);
        low_latency.expected_latency_ms = 20.0;
        low_latency.observation_bytes = 500_000;

        let mut high_value = candidate("high-value", ObservationModality::VisionLanguageModel, 2.0);
        high_value.expected_latency_ms = 300.0;
        high_value.observation_bytes = 100_000;
        high_value.model_calls = 1;

        let report = select_next_observation(&[low_latency, high_value], policy()).unwrap();
        assert_eq!(report.pareto_frontier.len(), 2);
        let ids: BTreeSet<_> = report
            .pareto_frontier
            .iter()
            .map(|choice| choice.candidate_id.as_str())
            .collect();
        assert!(ids.contains("low-latency"));
        assert!(ids.contains("high-value"));
    }

    #[test]
    fn pareto_frontier_deduplicates_equivalent_candidates_deterministically() {
        let first = candidate("a", ObservationModality::Ocr, 1.0);
        let second = candidate("b", ObservationModality::Screenshot, 1.0);
        let report = select_next_observation(&[second, first], policy()).unwrap();
        assert_eq!(report.pareto_frontier.len(), 1);
        assert_eq!(report.pareto_frontier[0].candidate_id, "a");
    }

    #[test]
    fn decision_loss_objective_can_override_entropy_greedy_choice() {
        let mut expensive_vlm = candidate("vlm", ObservationModality::VisionLanguageModel, 1.0);
        expensive_vlm.expected_latency_ms = 250.0;
        expensive_vlm.observation_bytes = 1_000_000;
        expensive_vlm.model_calls = 1;
        expensive_vlm.expected_decision_loss_reduction = Some(0.95);

        let mut cheap_accessibility =
            candidate("atspi", ObservationModality::AccessibilityTree, 1.5);
        cheap_accessibility.expected_latency_ms = 100.0;
        cheap_accessibility.observation_bytes = 100_000;
        cheap_accessibility.expected_decision_loss_reduction = Some(0.1);

        let information_report =
            select_next_observation(&[expensive_vlm.clone(), cheap_accessibility.clone()], policy())
                .unwrap();
        assert_eq!(information_report.selected.unwrap().candidate_id, "atspi");

        let mut risk_policy = policy();
        risk_policy.objective = SelectionObjective::DecisionLossReduction;
        let decision_report =
            select_next_observation(&[expensive_vlm, cheap_accessibility], risk_policy).unwrap();
        let selected = decision_report.selected.unwrap();
        assert_eq!(selected.candidate_id, "vlm");
        assert_eq!(selected.objective, SelectionObjective::DecisionLossReduction);
        assert_eq!(selected.expected_information_gain_bits, 1.0);
        assert_eq!(selected.expected_decision_loss_reduction, Some(0.95));
        assert_eq!(selected.predicted_objective_value, 0.95);
    }

    #[test]
    fn information_gain_objective_does_not_require_decision_loss_estimate() {
        let mut no_loss_estimate = candidate(
            "entropy-only",
            ObservationModality::Ocr,
            0.8,
        );
        no_loss_estimate.expected_decision_loss_reduction = None;
        let report = select_next_observation(&[no_loss_estimate], policy()).unwrap();
        let choice = report.selected.unwrap();
        assert_eq!(choice.objective, SelectionObjective::InformationGain);
        assert_eq!(choice.expected_decision_loss_reduction, None);
        assert_eq!(choice.predicted_objective_value, 0.8);
    }

    #[test]
    fn decision_loss_objective_applies_its_own_minimum_threshold() {
        let mut low_value = candidate(
            "low-decision-value",
            ObservationModality::AccessibilityTree,
            8.0,
        );
        low_value.expected_decision_loss_reduction = Some(0.02);
        let mut risk_policy = policy();
        risk_policy.objective = SelectionObjective::DecisionLossReduction;
        risk_policy.budget.minimum_decision_loss_reduction = 0.05;

        let report = select_next_observation(&[low_value], risk_policy).unwrap();
        assert_eq!(report.selected, None);
        assert_eq!(report.rejected[0].reason, RejectionReason::InsufficientExpectedValue);
    }

    #[test]
    fn decision_loss_objective_requires_a_normalized_loss_estimate() {
        let mut missing = candidate(
            "missing-loss",
            ObservationModality::AccessibilityTree,
            1.0,
        );
        missing.expected_decision_loss_reduction = None;
        let mut risk_policy = policy();
        risk_policy.objective = SelectionObjective::DecisionLossReduction;

        assert_eq!(
            select_next_observation(&[missing], risk_policy),
            Err(PolicyError::InvalidCandidate)
        );
    }

    #[test]
    fn consent_and_scope_are_hard_gates_not_cost_weights() {
        let mut no_consent = candidate("no-consent", ObservationModality::Screenshot, 10.0);
        no_consent.consent_valid = false;
        let mut out_of_scope = candidate("out-of-scope", ObservationModality::Ocr, 10.0);
        out_of_scope.scope_authorized = false;
        let allowed = candidate("allowed", ObservationModality::TerminalOutput, 1.0);

        let report = select_next_observation(&[no_consent, out_of_scope, allowed], policy()).unwrap();
        assert_eq!(report.selected.unwrap().candidate_id, "allowed");
        assert!(report.rejected.iter().any(|r| r.reason == RejectionReason::ConsentInvalid));
        assert!(report.rejected.iter().any(|r| r.reason == RejectionReason::OutOfScope));
    }

    #[test]
    fn unavailable_sensor_is_not_selected() {
        let mut candidate = candidate("offline-vlm", ObservationModality::VisionLanguageModel, 9.0);
        candidate.available = false;
        let report = select_next_observation(&[candidate], policy()).unwrap();
        assert_eq!(report.selected, None);
        assert_eq!(report.rejected[0].reason, RejectionReason::Unavailable);
    }

    #[test]
    fn hard_resource_limits_are_enforced_before_utility_ranking() {
        let mut too_expensive = candidate("huge-screen", ObservationModality::Screenshot, 100.0);
        too_expensive.observation_bytes = 20_000_000;
        let feasible = candidate("crop", ObservationModality::ScreenCrop, 0.5);

        let report = select_next_observation(&[too_expensive, feasible], policy()).unwrap();
        assert_eq!(report.selected.unwrap().candidate_id, "crop");
        assert_eq!(report.rejected[0].reason, RejectionReason::BudgetExceeded);
    }

    #[test]
    fn no_positive_expected_gain_causes_abstention() {
        let mut no_gain = candidate("no-gain", ObservationModality::Ocr, 0.0);
        no_gain.expected_information_gain_bits = 0.05;
        let report = select_next_observation(&[no_gain], policy()).unwrap();
        assert_eq!(report.selected, None);
        assert_eq!(report.rejected[0].reason, RejectionReason::InsufficientExpectedValue);
    }

    #[test]
    fn candidate_ids_must_be_unique_and_non_empty() {
        let first = candidate("same", ObservationModality::Ocr, 1.0);
        let second = candidate("same", ObservationModality::Screenshot, 1.0);
        assert_eq!(
            select_next_observation(&[first, second], policy()),
            Err(PolicyError::InvalidCandidateId)
        );
        assert_eq!(
            select_next_observation(&[candidate(" ", ObservationModality::Ocr, 1.0)], policy()),
            Err(PolicyError::InvalidCandidateId)
        );
    }

    #[test]
    fn non_finite_candidate_values_fail_closed() {
        let mut invalid = candidate("nan", ObservationModality::Ocr, 1.0);
        invalid.expected_information_gain_bits = f64::NAN;
        assert_eq!(
            select_next_observation(&[invalid], policy()),
            Err(PolicyError::InvalidCandidate)
        );
    }

    #[test]
    fn policy_rejects_zero_or_non_finite_resource_weights() {
        let mut invalid = policy();
        invalid.weights = ObservationCostWeights {
            latency: 0.0,
            bytes: 0.0,
            model_calls: 0.0,
            privacy: 0.0,
        };
        assert_eq!(select_next_observation(&[], invalid), Err(PolicyError::InvalidBudget));

        let mut invalid_latency = policy();
        invalid_latency.budget.max_latency_ms = f64::INFINITY;
        assert_eq!(select_next_observation(&[], invalid_latency), Err(PolicyError::InvalidBudget));
    }

    #[test]
    fn deterministic_tie_break_uses_candidate_id() {
        let mut first = candidate("z-candidate", ObservationModality::Ocr, 1.0);
        let mut second = candidate("a-candidate", ObservationModality::Screenshot, 1.0);
        first.expected_latency_ms = 100.0;
        second.expected_latency_ms = 100.0;

        let report = select_next_observation(&[first, second], policy()).unwrap();
        assert_eq!(report.selected.unwrap().candidate_id, "a-candidate");
    }

    #[test]
    fn selection_respects_model_call_and_privacy_budgets() {
        let mut expensive = candidate("cloud-vlm", ObservationModality::VisionLanguageModel, 10.0);
        expensive.model_calls = 5;
        let mut private = candidate("full-desktop", ObservationModality::Screenshot, 9.0);
        private.privacy_exposure = 0.8;
        let mut conservative = policy();
        conservative.budget.max_privacy_exposure = 0.2;

        let report = select_next_observation(&[expensive, private], conservative).unwrap();
        assert_eq!(report.selected, None);
        assert_eq!(report.rejected.len(), 2);
        assert!(report.rejected.iter().all(|r| r.reason == RejectionReason::BudgetExceeded));
    }
}
