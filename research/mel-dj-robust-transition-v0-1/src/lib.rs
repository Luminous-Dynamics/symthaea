//! MEL-DJ-012: deterministic robust transition decision kernel.
//!
//! This crate evaluates finite sets of jointly admissible musical scenarios.
//! It does not infer probabilities, estimate EVSI, process audio, or authorize
//! playback. Probability-based evidence acquisition is accepted only when a
//! caller supplies an explicitly calibrated, in-domain, receipt-bound offer.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, serde::Deserialize)]
pub enum Disposition {
    RobustlyQualified,
    ConditionallyQualified,
    EvidenceAcquisitionRecommended,
    Abstained,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, serde::Deserialize)]
pub enum LikelihoodStatus {
    NotUsed,
    CalibratedInDomain,
    Uncalibrated,
    OutOfDomain,
    Invalid,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, serde::Deserialize)]
pub enum ScenarioSetStatus {
    AdmittedComplete,
    Incomplete,
    Rejected,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub scenario_id: String,
    pub hypothesis_ids: Vec<String>,
    pub evidence_complete: bool,
    pub hard_constraints_pass: bool,
    pub required_claims_supported: bool,
    pub failure_codes: Vec<String>,
    /// Integer outcome units (for example, milli-units); never probabilities.
    pub soft_outcomes: BTreeMap<String, i64>,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementOffer {
    pub action_id: String,
    pub likelihood_status: LikelihoodStatus,
    /// Net predicted decision value in a caller-declared integer unit.
    /// Positive values are necessary but not sufficient for admission.
    pub net_decision_value: i64,
    /// Must cover every applicable hard resource limit independently.
    pub hard_budgets_feasible: bool,
    /// Explicitly declares that this action can resolve/narrow an incomplete
    /// joint-scenario admission gap. Ignored for already admitted complete sets.
    pub addresses_scenario_set_gap: bool,
    /// External receipt binds action, source, support, model/configuration and cost.
    /// Presence is checked here; authenticity belongs to the canonical owner.
    pub evidence_receipt_id: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateInput {
    pub candidate_id: String,
    /// Status supplied by the canonical joint-scenario admission owner.
    pub scenario_set_status: ScenarioSetStatus,
    /// Receipt identifier from the owner that admitted the complete joint set.
    /// This crate checks presence, not cryptographic authenticity.
    pub scenario_set_receipt_id: String,
    pub scenarios: Vec<Scenario>,
    pub measurement_offer: Option<MeasurementOffer>,
    /// Set only when selecting this candidate requires calibrated probabilities.
    pub requires_probability_based_selection: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioResult {
    pub scenario_id: String,
    pub hypothesis_ids: Vec<String>,
    pub evidence_complete: bool,
    pub hard_constraints_pass: bool,
    pub required_claims_supported: bool,
    pub feasible: bool,
    pub failure_codes: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OutcomeEnvelope {
    pub minimum: Option<i64>,
    pub maximum: Option<i64>,
    pub covered_scenarios: usize,
    pub total_scenarios: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionReceipt {
    pub candidate_id: String,
    pub scenario_set_status: ScenarioSetStatus,
    pub scenario_set_receipt_id: String,
    pub disposition: Disposition,
    pub reason_codes: Vec<String>,
    pub supporting_scenario_ids: Vec<String>,
    pub invalidating_scenario_ids: Vec<String>,
    pub scenarios: Vec<ScenarioResult>,
    pub outcome_envelopes: BTreeMap<String, OutcomeEnvelope>,
    pub recommended_measurement_action: Option<String>,
    pub measurement_evidence_receipt_id: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InputError {
    EmptyCandidateId,
    EmptyScenarioSet,
    EmptyScenarioId,
    DuplicateScenarioId(String),
    EmptyHypothesisSet(String),
    EmptyHypothesisId(String),
    DuplicateHypothesisId {
        scenario_id: String,
        hypothesis_id: String,
    },
    EmptyMeasurementActionId,
    MissingScenarioSetReceipt,
    MissingMeasurementReceipt,
}

impl fmt::Display for InputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCandidateId => write!(formatter, "candidate_id must not be empty"),
            Self::EmptyScenarioSet => write!(formatter, "scenario set must not be empty"),
            Self::EmptyScenarioId => write!(formatter, "scenario_id must not be empty"),
            Self::DuplicateScenarioId(id) => {
                write!(formatter, "duplicate scenario_id: {id}")
            }
            Self::EmptyHypothesisSet(id) => {
                write!(formatter, "scenario {id} has no hypothesis IDs")
            }
            Self::EmptyHypothesisId(id) => {
                write!(formatter, "scenario {id} has an empty hypothesis ID")
            }
            Self::DuplicateHypothesisId {
                scenario_id,
                hypothesis_id,
            } => write!(
                formatter,
                "scenario {scenario_id} repeats hypothesis ID {hypothesis_id}"
            ),
            Self::EmptyMeasurementActionId => {
                write!(formatter, "measurement action ID must not be empty")
            }
            Self::MissingScenarioSetReceipt => {
                write!(formatter, "joint scenario-set admission receipt must not be empty")
            }
            Self::MissingMeasurementReceipt => {
                write!(formatter, "measurement evidence receipt must not be empty")
            }
        }
    }
}

impl Error for InputError {}

fn validate_input(input: &CandidateInput) -> Result<(), InputError> {
    if input.candidate_id.trim().is_empty() {
        return Err(InputError::EmptyCandidateId);
    }
    if input.scenario_set_receipt_id.trim().is_empty() {
        return Err(InputError::MissingScenarioSetReceipt);
    }
    if input.scenarios.is_empty() {
        return Err(InputError::EmptyScenarioSet);
    }

    let mut scenario_ids = BTreeSet::new();
    for scenario in &input.scenarios {
        if scenario.scenario_id.trim().is_empty() {
            return Err(InputError::EmptyScenarioId);
        }
        if !scenario_ids.insert(scenario.scenario_id.as_str()) {
            return Err(InputError::DuplicateScenarioId(
                scenario.scenario_id.clone(),
            ));
        }
        if scenario.hypothesis_ids.is_empty() {
            return Err(InputError::EmptyHypothesisSet(
                scenario.scenario_id.clone(),
            ));
        }

        let mut hypothesis_ids = BTreeSet::new();
        for hypothesis_id in &scenario.hypothesis_ids {
            if hypothesis_id.trim().is_empty() {
                return Err(InputError::EmptyHypothesisId(
                    scenario.scenario_id.clone(),
                ));
            }
            if !hypothesis_ids.insert(hypothesis_id.as_str()) {
                return Err(InputError::DuplicateHypothesisId {
                    scenario_id: scenario.scenario_id.clone(),
                    hypothesis_id: hypothesis_id.clone(),
                });
            }
        }
    }

    if let Some(offer) = &input.measurement_offer {
        if offer.action_id.trim().is_empty() {
            return Err(InputError::EmptyMeasurementActionId);
        }
        if offer.evidence_receipt_id.trim().is_empty() {
            return Err(InputError::MissingMeasurementReceipt);
        }
    }

    Ok(())
}

fn measurement_is_eligible(offer: &MeasurementOffer) -> bool {
    offer.likelihood_status == LikelihoodStatus::CalibratedInDomain
        && offer.net_decision_value > 0
        && offer.hard_budgets_feasible
        && !offer.evidence_receipt_id.trim().is_empty()
}

fn build_outcome_envelopes(scenarios: &[Scenario]) -> BTreeMap<String, OutcomeEnvelope> {
    let dimensions: BTreeSet<String> = scenarios
        .iter()
        .flat_map(|scenario| scenario.soft_outcomes.keys().cloned())
        .collect();

    dimensions
        .into_iter()
        .map(|dimension| {
            let values: Vec<i64> = scenarios
                .iter()
                .filter_map(|scenario| scenario.soft_outcomes.get(&dimension).copied())
                .collect();
            let covered_scenarios = values.len();
            let total_scenarios = scenarios.len();

            let (minimum, maximum) = if covered_scenarios == total_scenarios {
                (
                    values.iter().min().copied(),
                    values.iter().max().copied(),
                )
            } else {
                // A partial range must not masquerade as a full-envelope bound.
                (None, None)
            };

            (
                dimension,
                OutcomeEnvelope {
                    minimum,
                    maximum,
                    covered_scenarios,
                    total_scenarios,
                },
            )
        })
        .collect()
}

/// Evaluate one candidate against all jointly admissible scenarios.
///
/// This function does not multiply independent hypothesis lists together.
/// The caller supplies the coherent joint scenario set and its provenance.
/// No probability is inferred from scenario count or annotator agreement.
pub fn evaluate(input: &CandidateInput) -> Result<DecisionReceipt, InputError> {
    validate_input(input)?;

    let mut normalized = input.scenarios.clone();
    for scenario in &mut normalized {
        scenario.hypothesis_ids.sort();
        scenario.failure_codes.sort();
        scenario.failure_codes.dedup();
    }
    normalized.sort_by_key(|scenario| scenario.scenario_id.clone());

    let scenario_results: Vec<ScenarioResult> = normalized
        .iter()
        .map(|scenario| {
            let feasible = scenario.evidence_complete
                && scenario.hard_constraints_pass
                && scenario.required_claims_supported;

            let mut failure_codes = scenario.failure_codes.clone();
            if !scenario.evidence_complete {
                failure_codes.push("evidence_incomplete".to_string());
            }
            if !scenario.hard_constraints_pass {
                failure_codes.push("hard_constraint_failed".to_string());
            }
            if !scenario.required_claims_supported {
                failure_codes.push("required_claim_not_supported".to_string());
            }
            failure_codes.sort();
            failure_codes.dedup();

            ScenarioResult {
                scenario_id: scenario.scenario_id.clone(),
                hypothesis_ids: scenario.hypothesis_ids.clone(),
                evidence_complete: scenario.evidence_complete,
                hard_constraints_pass: scenario.hard_constraints_pass,
                required_claims_supported: scenario.required_claims_supported,
                feasible,
                failure_codes,
            }
        })
        .collect();

    let scenario_set_admitted =
        input.scenario_set_status == ScenarioSetStatus::AdmittedComplete;
    let scenario_set_rejected = input.scenario_set_status == ScenarioSetStatus::Rejected;
    let all_evidence_complete = scenario_results
        .iter()
        .all(|scenario| scenario.evidence_complete);
    let feasible_count = scenario_results
        .iter()
        .filter(|scenario| scenario.feasible)
        .count();
    let all_feasible = feasible_count == scenario_results.len();

    let mut reason_codes = Vec::new();
    let mut recommended_measurement_action = None;

    let eligible_measurement = input
        .measurement_offer
        .as_ref()
        .filter(|offer| measurement_is_eligible(offer));

    let disposition = if scenario_set_admitted && all_evidence_complete && all_feasible {
        reason_codes.push("all_jointly_admissible_scenarios_feasible".to_string());
        Disposition::RobustlyQualified
    } else if input.scenario_set_status == ScenarioSetStatus::Incomplete
        && eligible_measurement.is_some()
    {
        let offer = eligible_measurement.expect("eligible measurement checked");
        reason_codes.push("joint_scenario_set_incomplete".to_string());
        reason_codes.push("calibrated_measurement_has_positive_net_value".to_string());
        reason_codes.push("all_hard_resource_budgets_feasible".to_string());
        recommended_measurement_action = Some(offer.action_id.clone());
        Disposition::EvidenceAcquisitionRecommended
    } else if scenario_set_rejected {
        reason_codes.push("joint_scenario_set_rejected".to_string());
        Disposition::Abstained
    } else if !scenario_set_admitted {
        reason_codes.push("joint_scenario_set_not_admitted_complete".to_string());
        Disposition::Abstained
    } else if let Some(offer) = eligible_measurement {
        reason_codes.push("calibrated_measurement_has_positive_net_value".to_string());
        reason_codes.push("all_hard_resource_budgets_feasible".to_string());
        recommended_measurement_action = Some(offer.action_id.clone());
        Disposition::EvidenceAcquisitionRecommended
    } else if input.requires_probability_based_selection {
        reason_codes.push("probability_model_not_qualified_for_selection".to_string());
        Disposition::Abstained
    } else if !all_evidence_complete {
        reason_codes.push("admissible_scenario_evidence_incomplete".to_string());
        Disposition::Abstained
    } else if feasible_count > 0 {
        reason_codes.push("candidate_valid_only_for_admissible_scenario_subset".to_string());
        Disposition::ConditionallyQualified
    } else {
        reason_codes.push("no_feasible_scenario".to_string());
        Disposition::Abstained
    };

    let supporting_scenario_ids: Vec<String> = scenario_results
        .iter()
        .filter(|scenario| scenario.feasible)
        .map(|scenario| scenario.scenario_id.clone())
        .collect();
    let invalidating_scenario_ids: Vec<String> = scenario_results
        .iter()
        .filter(|scenario| !scenario.feasible)
        .map(|scenario| scenario.scenario_id.clone())
        .collect();

    reason_codes.sort();
    reason_codes.dedup();

    let measurement_evidence_receipt_id = recommended_measurement_action
        .as_ref()
        .and_then(|_| input.measurement_offer.as_ref())
        .map(|offer| offer.evidence_receipt_id.clone());

    Ok(DecisionReceipt {
        candidate_id: input.candidate_id.clone(),
        scenario_set_status: input.scenario_set_status.clone(),
        scenario_set_receipt_id: input.scenario_set_receipt_id.clone(),
        disposition,
        reason_codes,
        supporting_scenario_ids,
        invalidating_scenario_ids,
        scenarios: scenario_results,
        outcome_envelopes: build_outcome_envelopes(&normalized),
        recommended_measurement_action,
        measurement_evidence_receipt_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureRoot {
        schema_version: String,
        fixture_kind: String,
        claim_ceiling: String,
        note: String,
        cases: Vec<FixtureCase>,
    }

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixtureCase {
        case_id: String,
        candidate_id: String,
        purpose: String,
        scenario_set_status: ScenarioSetStatus,
        scenario_set_receipt_id: String,
        requires_probability_based_selection: bool,
        scenarios: Vec<Scenario>,
        measurement_offer: Option<MeasurementOffer>,
        expected_disposition: Disposition,
        expected_reason_codes: Vec<String>,
        #[serde(default)]
        expected_equivalent_to_case_id: Option<String>,
    }

    fn scenario(
        id: &str,
        hypotheses: &[&str],
        evidence_complete: bool,
        hard_pass: bool,
        claims_supported: bool,
    ) -> Scenario {
        Scenario {
            scenario_id: id.to_string(),
            hypothesis_ids: hypotheses.iter().map(|value| value.to_string()).collect(),
            evidence_complete,
            hard_constraints_pass: hard_pass,
            required_claims_supported: claims_supported,
            failure_codes: Vec::new(),
            soft_outcomes: BTreeMap::new(),
        }
    }

    fn candidate(scenarios: Vec<Scenario>) -> CandidateInput {
        CandidateInput {
            candidate_id: "candidate-a".to_string(),
            scenario_set_status: ScenarioSetStatus::AdmittedComplete,
            scenario_set_receipt_id: "fixture-admission-receipt".to_string(),
            scenarios,
            measurement_offer: None,
            requires_probability_based_selection: false,
        }
    }

    fn calibrated_offer() -> MeasurementOffer {
        MeasurementOffer {
            action_id: "inspect-vocal-onset".to_string(),
            likelihood_status: LikelihoodStatus::CalibratedInDomain,
            net_decision_value: 25,
            hard_budgets_feasible: true,
            addresses_scenario_set_gap: false,
            evidence_receipt_id: "measurement-receipt-v1".to_string(),
        }
    }

    #[test]
    fn checked_in_json_fixtures_replay_through_the_rust_oracle() {
        let fixture: FixtureRoot = serde_json::from_str(include_str!(
            "../../../benchmarks/mel/fixtures/mel-dj-012-robust-transition-v0-1/cases.json"
        ))
        .expect("checked-in fixture JSON must deserialize strictly");

        assert_eq!(fixture.schema_version, "mel-dj-012-synthetic-oracle-v0.1");
        assert_eq!(fixture.fixture_kind, "synthetic_exact_scenario_envelope");
        assert_eq!(
            fixture.claim_ceiling,
            "algorithmic_disposition_correctness_only"
        );
        assert!(!fixture.note.is_empty());
        assert!(!fixture.cases.is_empty());

        let mut receipts = BTreeMap::new();
        for case in &fixture.cases {
            assert!(!case.purpose.is_empty(), "case {} has no purpose", case.case_id);
            let input = CandidateInput {
                candidate_id: case.candidate_id.clone(),
                scenario_set_status: case.scenario_set_status.clone(),
                scenario_set_receipt_id: case.scenario_set_receipt_id.clone(),
                scenarios: case.scenarios.clone(),
                measurement_offer: case.measurement_offer.clone(),
                requires_probability_based_selection: case
                    .requires_probability_based_selection,
            };
            let receipt = evaluate(&input)
                .unwrap_or_else(|error| panic!("case {} rejected input: {error}", case.case_id));
            assert_eq!(
                receipt.disposition, case.expected_disposition,
                "unexpected disposition for {}",
                case.case_id
            );

            let mut expected_reasons = case.expected_reason_codes.clone();
            expected_reasons.sort();
            expected_reasons.dedup();
            assert_eq!(
                receipt.reason_codes, expected_reasons,
                "unexpected reason codes for {}",
                case.case_id
            );
            receipts.insert(case.case_id.clone(), receipt);
        }

        for case in &fixture.cases {
            if let Some(equivalent_id) = &case.expected_equivalent_to_case_id {
                let current = receipts
                    .get(&case.case_id)
                    .expect("current fixture receipt exists");
                let equivalent = receipts
                    .get(equivalent_id)
                    .unwrap_or_else(|| panic!("missing equivalent fixture {equivalent_id}"));
                assert_eq!(current.disposition, equivalent.disposition);
                assert_eq!(current.reason_codes, equivalent.reason_codes);
                assert_eq!(
                    current.supporting_scenario_ids,
                    equivalent.supporting_scenario_ids
                );
                assert_eq!(
                    current.invalidating_scenario_ids,
                    equivalent.invalidating_scenario_ids
                );
                assert_eq!(current.scenarios, equivalent.scenarios);
                assert_eq!(current.outcome_envelopes, equivalent.outcome_envelopes);
                assert_eq!(
                    current.recommended_measurement_action,
                    equivalent.recommended_measurement_action
                );
                assert_eq!(
                    current.measurement_evidence_receipt_id,
                    equivalent.measurement_evidence_receipt_id
                );
                assert_eq!(
                    current.scenario_set_receipt_id,
                    equivalent.scenario_set_receipt_id
                );
            }
        }
    }

    #[test]
    fn all_joint_scenarios_feasible_is_robust() {
        let input = candidate(vec![
            scenario("omega-a", &["grid-a", "phrase-a"], true, true, true),
            scenario("omega-b", &["grid-b", "phrase-b"], true, true, true),
        ]);

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::RobustlyQualified);
        assert_eq!(
            result.supporting_scenario_ids,
            vec!["omega-a".to_string(), "omega-b".to_string()]
        );
        assert!(result.invalidating_scenario_ids.is_empty());
    }

    #[test]
    fn one_valid_subset_is_conditional_not_robust() {
        let input = candidate(vec![
            scenario("omega-a", &["grid-a"], true, true, true),
            scenario("omega-b", &["grid-b"], true, false, true),
        ]);

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::ConditionallyQualified);
        assert_eq!(result.supporting_scenario_ids, vec!["omega-a".to_string()]);
        assert_eq!(result.invalidating_scenario_ids, vec!["omega-b".to_string()]);
    }

    #[test]
    fn no_feasible_scenario_abstains() {
        let input = candidate(vec![
            scenario("omega-a", &["grid-a"], true, false, true),
            scenario("omega-b", &["grid-b"], true, false, true),
        ]);

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::Abstained);
        assert!(result.reason_codes.contains(&"no_feasible_scenario".to_string()));
    }

    #[test]
    fn calibrated_receipt_bound_measurement_can_be_recommended() {
        let mut input = candidate(vec![
            scenario("omega-a", &["phrase-a"], true, true, false),
            scenario("omega-b", &["phrase-b"], true, true, false),
        ]);
        input.measurement_offer = Some(calibrated_offer());

        let result = evaluate(&input).expect("valid input");

        assert_eq!(
            result.disposition,
            Disposition::EvidenceAcquisitionRecommended
        );
        assert_eq!(
            result.recommended_measurement_action,
            Some("inspect-vocal-onset".to_string())
        );
        assert_eq!(
            result.measurement_evidence_receipt_id,
            Some("measurement-receipt-v1".to_string())
        );
    }

    #[test]
    fn uncalibrated_likelihood_cannot_drive_probability_based_selection() {
        let mut input = candidate(vec![
            scenario("omega-a", &["phrase-a"], true, true, true),
            scenario("omega-b", &["phrase-b"], true, false, true),
        ]);
        input.requires_probability_based_selection = true;
        let mut offer = calibrated_offer();
        offer.likelihood_status = LikelihoodStatus::Uncalibrated;
        input.measurement_offer = Some(offer);

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::Abstained);
        assert!(result
            .reason_codes
            .contains(&"probability_model_not_qualified_for_selection".to_string()));
        assert!(result.recommended_measurement_action.is_none());
    }

    #[test]
    fn evidence_overrides_soft_preference_and_hard_gate_never_does() {
        let mut valid = scenario("omega-valid", &["grid-a"], true, true, true);
        valid.soft_outcomes.insert("preference".to_string(), -10_000);
        let mut invalid = scenario("omega-invalid", &["grid-b"], true, false, true);
        invalid.soft_outcomes.insert("preference".to_string(), 1_000_000);

        let result = evaluate(&candidate(vec![valid, invalid])).expect("valid input");

        assert_eq!(result.disposition, Disposition::ConditionallyQualified);
        assert_eq!(result.supporting_scenario_ids, vec!["omega-valid".to_string()]);
    }

    #[test]
    fn input_permutation_does_not_change_structural_receipt() {
        let first = candidate(vec![
            scenario("omega-a", &["grid-a", "phrase-a"], true, true, true),
            scenario("omega-b", &["grid-b", "phrase-b"], true, true, true),
        ]);
        let second = candidate(vec![
            scenario("omega-b", &["phrase-b", "grid-b"], true, true, true),
            scenario("omega-a", &["phrase-a", "grid-a"], true, true, true),
        ]);

        let first_result = evaluate(&first).expect("valid input");
        let second_result = evaluate(&second).expect("valid input");

        assert_eq!(first_result, second_result);
    }

    #[test]
    fn incomplete_scenario_evidence_cannot_be_called_robust() {
        let input = candidate(vec![
            scenario("omega-a", &["grid-a"], true, true, true),
            scenario("omega-b", &["grid-b"], false, true, true),
        ]);

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::Abstained);
        assert!(result
            .reason_codes
            .contains(&"admissible_scenario_evidence_incomplete".to_string()));
    }

    #[test]
    fn resource_overrun_or_unbound_measurement_is_not_recommended() {
        let mut input = candidate(vec![
            scenario("omega-a", &["phrase-a"], true, true, false),
            scenario("omega-b", &["phrase-b"], true, true, false),
        ]);
        let mut offer = calibrated_offer();
        offer.hard_budgets_feasible = false;
        input.measurement_offer = Some(offer);

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::Abstained);
        assert!(result.recommended_measurement_action.is_none());
    }

    #[test]
    fn partial_outcome_coverage_is_not_reported_as_a_full_range() {
        let mut first = scenario("omega-a", &["grid-a"], true, true, true);
        first.soft_outcomes.insert("energy".to_string(), 120);
        let second = scenario("omega-b", &["grid-b"], true, true, true);

        let result = evaluate(&candidate(vec![first, second])).expect("valid input");
        let envelope = result
            .outcome_envelopes
            .get("energy")
            .expect("energy envelope exists");

        assert_eq!(envelope.covered_scenarios, 1);
        assert_eq!(envelope.total_scenarios, 2);
        assert_eq!(envelope.minimum, None);
        assert_eq!(envelope.maximum, None);
    }

    #[test]
    fn duplicate_scenario_ids_are_rejected() {
        let input = candidate(vec![
            scenario("same", &["grid-a"], true, true, true),
            scenario("same", &["grid-b"], true, true, true),
        ]);

        assert_eq!(
            evaluate(&input),
            Err(InputError::DuplicateScenarioId("same".to_string()))
        );
    }

    #[test]
    fn empty_scenario_set_is_rejected() {
        let input = candidate(Vec::new());

        assert_eq!(evaluate(&input), Err(InputError::EmptyScenarioSet));
    }

    #[test]
    fn robust_candidate_does_not_need_an_uncalibrated_optional_measurement() {
        let mut input = candidate(vec![
            scenario("omega-a", &["grid-a"], true, true, true),
            scenario("omega-b", &["grid-b"], true, true, true),
        ]);
        let mut offer = calibrated_offer();
        offer.likelihood_status = LikelihoodStatus::Uncalibrated;
        input.measurement_offer = Some(offer);

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::RobustlyQualified);
    }

    #[test]
    fn incomplete_joint_scenario_set_cannot_be_called_robust() {
        let mut input = candidate(vec![
            scenario("omega-a", &["grid-a"], true, true, true),
            scenario("omega-b", &["grid-b"], true, true, true),
        ]);
        input.scenario_set_status = ScenarioSetStatus::Incomplete;

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::Abstained);
        assert!(result
            .reason_codes
            .contains(&"joint_scenario_set_not_admitted_complete".to_string()));
    }

    #[test]
    fn incomplete_scenario_set_can_request_qualified_measurement() {
        let mut input = candidate(vec![
            scenario("omega-a", &["phrase-a"], true, true, true),
            scenario("omega-b", &["phrase-b"], true, true, true),
        ]);
        input.scenario_set_status = ScenarioSetStatus::Incomplete;
        let mut offer = calibrated_offer();
        offer.addresses_scenario_set_gap = true;
        input.measurement_offer = Some(offer);

        let result = evaluate(&input).expect("valid input");

        assert_eq!(
            result.disposition,
            Disposition::EvidenceAcquisitionRecommended
        );
        assert!(result
            .reason_codes
            .contains(&"joint_scenario_set_incomplete".to_string()));
    }

    #[test]
    fn incomplete_scenario_set_requires_gap_relevant_measurement() {
        let mut input = candidate(vec![
            scenario("omega-a", &["grid-a"], true, true, true),
            scenario("omega-b", &["grid-b"], true, true, true),
        ]);
        input.scenario_set_status = ScenarioSetStatus::Incomplete;
        input.measurement_offer = Some(calibrated_offer());

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::Abstained);
        assert!(result
            .reason_codes
            .contains(&"joint_scenario_set_not_admitted_complete".to_string()));
    }

    #[test]
    fn rejected_scenario_set_cannot_recommend_measurement() {
        let mut input = candidate(vec![
            scenario("omega-a", &["phrase-a"], true, true, false),
            scenario("omega-b", &["phrase-b"], true, true, false),
        ]);
        input.scenario_set_status = ScenarioSetStatus::Rejected;
        input.measurement_offer = Some(calibrated_offer());

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::Abstained);
        assert!(result
            .reason_codes
            .contains(&"joint_scenario_set_rejected".to_string()));
        assert!(result.recommended_measurement_action.is_none());
    }

    #[test]
    fn measurement_offer_requires_receipt_reference() {
        let mut input = candidate(vec![scenario(
            "omega-a",
            &["phrase-a"],
            true,
            true,
            false,
        )]);
        let mut offer = calibrated_offer();
        offer.evidence_receipt_id.clear();
        input.measurement_offer = Some(offer);

        assert_eq!(evaluate(&input), Err(InputError::MissingMeasurementReceipt));
    }

    #[test]
    fn scenario_set_admission_requires_receipt_reference() {
        let mut input = candidate(vec![scenario(
            "omega-a",
            &["grid-a"],
            true,
            true,
            true,
        )]);
        input.scenario_set_receipt_id.clear();

        assert_eq!(evaluate(&input), Err(InputError::MissingScenarioSetReceipt));
    }


    #[test]
    fn incomplete_scenario_set_cannot_be_conditionally_qualified() {
        let mut input = candidate(vec![
            scenario("omega-valid", &["grid-a"], true, true, true),
            scenario("omega-invalid", &["grid-b"], true, false, true),
        ]);
        input.scenario_set_status = ScenarioSetStatus::Incomplete;

        let result = evaluate(&input).expect("valid input");

        assert_eq!(result.disposition, Disposition::Abstained);
        assert!(result
            .reason_codes
            .contains(&"joint_scenario_set_not_admitted_complete".to_string()));
    }

}
