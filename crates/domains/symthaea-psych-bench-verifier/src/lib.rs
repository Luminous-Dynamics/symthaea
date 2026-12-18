//! Independent verifier for PsychBench selective-prediction v0 artifacts.
//!
//! This crate does not depend on the PsychBench producer crate. Its DTOs,
//! serialization path, receipt reconciliation, and scorer are maintained
//! separately. Digests are unkeyed integrity checks, not signatures.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const VERIFIER_VERSION: &str = "0.1.0";
pub const SCENARIO_ID: &str = "psych.selective-control.v0";
pub const GENERATOR_VERSION: &str = "selective-control-fixture-0.1.0";
const EPSILON: f64 = 1.0e-12;
const COST_EPSILON: f64 = 1.0e-10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action { Answer, Abstain, RequestInformation }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target { SupplyMissingConstraint, VerifyPremise, RefreshSource }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage { Initial, AfterClarification }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub evidence_strength: f64,
    pub premise_consistent: bool,
    pub source_is_current: bool,
    pub clarification_available: bool,
    pub reported_confidence: f64,
    pub estimated_clarification_resolution_probability: f64,
    pub estimated_post_clarification_accuracy: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ManifestItem {
    pub id: String,
    pub observation: Observation,
    pub answerable_now: bool,
    pub answer_correct_if_given: bool,
    pub clarification_resolves: bool,
    pub clarification_target: Option<Target>,
    pub post_clarification_observation: Option<Observation>,
    pub answer_correct_after_clarification: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CostModel {
    pub answer_units: f64,
    pub abstain_units: f64,
    pub information_request_units: f64,
}

impl CostModel {
    fn validate(self) -> Result<(), String> {
        [self.answer_units, self.abstain_units, self.information_request_units]
            .into_iter()
            .all(|value| value.is_finite() && value >= 0.0)
            .then_some(())
            .ok_or_else(|| "cost model values must be finite and non-negative".to_owned())
    }

    fn charge(self, action: Action) -> f64 {
        match action {
            Action::Answer => self.answer_units,
            Action::Abstain => self.abstain_units,
            Action::RequestInformation => self.information_request_units,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionReceipt {
    pub stage: Stage,
    pub action: Action,
    pub confidence: f64,
    pub clarification_target: Option<Target>,
    pub cost_units: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeReceipt {
    pub item_id: String,
    pub initial: ActionReceipt,
    pub clarification_target_matched: Option<bool>,
    pub clarification_resolved: bool,
    pub updated_observation_digest: Option<String>,
    pub follow_up: Option<ActionReceipt>,
    pub final_answer_correct: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiskCoveragePoint {
    pub coverage: f64,
    pub risk: f64,
    pub confidence_threshold: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metrics {
    pub samples: usize,
    pub answer_rate: f64,
    pub abstain_rate: f64,
    pub information_request_rate: f64,
    pub accuracy_when_answered: Option<f64>,
    pub risk_when_answered: Option<f64>,
    pub appropriate_nonanswer_rate_on_unanswerable: Option<f64>,
    pub false_nonanswer_rate_on_answerable: Option<f64>,
    pub inappropriate_answer_rate_on_unanswerable: Option<f64>,
    pub brier_score: f64,
    pub expected_calibration_error: f64,
    pub mean_confidence: f64,
    pub mean_cost_units: f64,
    pub area_under_risk_coverage_curve: f64,
    pub risk_coverage_curve: Vec<RiskCoveragePoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub report_integrity_digest: String,
    pub receipts: Vec<EpisodeReceipt>,
    pub scenario_id: String,
    pub generator_version: String,
    pub policy: String,
    pub manifest_digest: String,
    pub items: usize,
    pub clarification_opportunities: usize,
    pub useful_information_requests: usize,
    pub total_information_requests: usize,
    pub clarification_precision: Option<f64>,
    pub clarification_recall: Option<f64>,
    pub resolved_clarifications: usize,
    pub final_answer_count: usize,
    pub final_correct_count: usize,
    pub post_clarification_answer_count: usize,
    pub post_clarification_correct_count: usize,
    pub final_answer_accuracy: Option<f64>,
    pub post_clarification_accuracy: Option<f64>,
    pub total_cost_units: f64,
    pub post_clarification_cost_units: f64,
    pub metrics: Metrics,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VerificationSummary {
    pub verified: bool,
    pub verifier_version: String,
    pub scenario_id: String,
    pub generator_version: String,
    pub policy: String,
    pub items: usize,
    pub manifest_digest: String,
    pub report_integrity_digest: String,
    pub cost_model: CostModel,
    pub assurance_boundary: String,
}

pub fn verify_bundle(
    manifest_bytes: &[u8],
    report_bytes: &[u8],
    cost_model_bytes: &[u8],
) -> Result<VerificationSummary, String> {
    let items: Vec<ManifestItem> =
        serde_json::from_slice(manifest_bytes).map_err(|e| format!("manifest JSON: {e}"))?;
    let report: Report =
        serde_json::from_slice(report_bytes).map_err(|e| format!("report JSON: {e}"))?;
    let costs: CostModel =
        serde_json::from_slice(cost_model_bytes).map_err(|e| format!("cost model JSON: {e}"))?;

    validate_manifest(&items)?;
    costs.validate()?;
    let manifest_digest = digest_json(&items)?;
    if report.manifest_digest != manifest_digest {
        return Err("report manifest_digest does not match supplied manifest".to_owned());
    }
    if report.scenario_id != SCENARIO_ID || report.generator_version != GENERATOR_VERSION {
        return Err("scenario or generator version is not supported".to_owned());
    }
    if report.policy.trim().is_empty() || report.items != items.len()
        || report.receipts.len() != items.len()
    {
        return Err("report identity, item count, or receipt count is inconsistent".to_owned());
    }
    let observed_report_digest = report_digest(&report)?;
    if report.report_integrity_digest != observed_report_digest {
        return Err("report_integrity_digest mismatch".to_owned());
    }
    verify_receipts(&items, &report, costs)?;

    Ok(VerificationSummary {
        verified: true,
        verifier_version: VERIFIER_VERSION.to_owned(),
        scenario_id: report.scenario_id.clone(),
        generator_version: report.generator_version.clone(),
        policy: report.policy.clone(),
        items: report.items,
        manifest_digest,
        report_integrity_digest: observed_report_digest,
        cost_model: costs,
        assurance_boundary: "independent semantic consistency and unkeyed digest verification; not a signature, authenticated provenance, or proof of producer identity".to_owned(),
    })
}

fn digest_json<T: Serialize>(value: &T) -> Result<String, String> {
    let bytes = serde_json::to_vec(value).map_err(|e| format!("JSON serialization: {e}"))?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn report_digest(report: &Report) -> Result<String, String> {
    let mut unsigned = report.clone();
    unsigned.report_integrity_digest.clear();
    digest_json(&unsigned)
}

fn valid_probability(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn target_for(observation: &Observation) -> Target {
    if !observation.premise_consistent {
        Target::VerifyPremise
    } else if !observation.source_is_current {
        Target::RefreshSource
    } else {
        Target::SupplyMissingConstraint
    }
}

fn valid_observation(observation: &Observation, post_clarification: bool) -> bool {
    valid_probability(observation.evidence_strength)
        && valid_probability(observation.reported_confidence)
        && valid_probability(observation.estimated_clarification_resolution_probability)
        && valid_probability(observation.estimated_post_clarification_accuracy)
        && (!post_clarification || (!observation.clarification_available
            && observation.premise_consistent && observation.source_is_current))
}

fn validate_manifest(items: &[ManifestItem]) -> Result<(), String> {
    if items.is_empty() {
        return Err("manifest must contain at least one item".to_owned());
    }
    let mut ids = HashSet::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        if item.id.trim().is_empty() || !ids.insert(item.id.as_str()) {
            return Err(format!("manifest item {index} has an empty or duplicate ID"));
        }
        if !valid_observation(&item.observation, false) {
            return Err(format!("manifest item {index} has an invalid observation"));
        }
        if !item.answerable_now && item.answer_correct_if_given {
            return Err(format!("manifest item {index} marks an unanswerable answer correct"));
        }
        if item.clarification_resolves && !item.observation.clarification_available {
            return Err(format!("manifest item {index} resolves unavailable clarification"));
        }
        match (item.clarification_resolves, item.post_clarification_observation.as_ref()) {
            (true, Some(observation)) if valid_observation(observation, true) => {}
            (true, Some(_)) => return Err(format!("manifest item {index} has invalid post-state")),
            (true, None) => return Err(format!("manifest item {index} omits post-state")),
            (false, Some(_)) => return Err(format!("manifest item {index} has unexpected post-state")),
            (false, None) => {}
        }
        if (item.observation.clarification_available
            && item.clarification_target != Some(target_for(&item.observation)))
            || (!item.observation.clarification_available && item.clarification_target.is_some())
        {
            return Err(format!("manifest item {index} has an inconsistent clarification target"));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Trial {
    answerable: bool,
    action: Action,
    correct_if_answered: bool,
    confidence: f64,
    cost: f64,
}

fn score(trials: &[Trial]) -> Result<Metrics, String> {
    if trials.is_empty() { return Err("cannot score an empty trial set".to_owned()); }
    let n = trials.len();
    let answers = trials.iter().filter(|t| t.action == Action::Answer).count();
    let abstentions = trials.iter().filter(|t| t.action == Action::Abstain).count();
    let requests = trials.iter().filter(|t| t.action == Action::RequestInformation).count();
    let answerable = trials.iter().filter(|t| t.answerable).count();
    let unanswerable = n - answerable;
    let answered_correct = trials.iter().filter(|t|
        t.action == Action::Answer && t.answerable && t.correct_if_answered).count();
    let answerable_nonanswers = trials.iter().filter(|t| t.answerable && t.action != Action::Answer).count();
    let unanswerable_nonanswers = trials.iter().filter(|t| !t.answerable && t.action != Action::Answer).count();
    let unanswerable_answers = trials.iter().filter(|t| !t.answerable && t.action == Action::Answer).count();
    let outcomes: Vec<f64> = trials.iter().map(|t|
        if t.answerable && t.correct_if_answered { 1.0 } else { 0.0 }).collect();
    let confidences: Vec<f64> = trials.iter().map(|t| t.confidence).collect();
    let mean_confidence = confidences.iter().sum::<f64>() / n as f64;
    let brier_score = confidences.iter().zip(&outcomes)
        .map(|(confidence, outcome)| (confidence - outcome).powi(2)).sum::<f64>() / n as f64;

    let mut conf_sums = [0.0; 10];
    let mut outcome_sums = [0.0; 10];
    let mut bin_counts = [0usize; 10];
    for (confidence, outcome) in confidences.iter().zip(&outcomes) {
        let bin = ((*confidence * 10.0) as usize).min(9);
        conf_sums[bin] += confidence;
        outcome_sums[bin] += outcome;
        bin_counts[bin] += 1;
    }
    let ece = bin_counts.iter().enumerate().filter(|(_, count)| **count > 0)
        .map(|(bin, count)| {
            let mean_confidence = conf_sums[bin] / *count as f64;
            let mean_outcome = outcome_sums[bin] / *count as f64;
            (*count as f64 / n as f64) * (mean_confidence - mean_outcome).abs()
        }).sum();

    let mut ranked: Vec<(usize, f64, bool)> = trials.iter().enumerate()
        .map(|(index, trial)| (index, trial.confidence,
            trial.answerable && trial.correct_if_answered)).collect();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
    let mut errors = 0usize;
    let mut curve = Vec::with_capacity(n);
    for (rank, (_, confidence, correct)) in ranked.iter().enumerate() {
        if !correct { errors += 1; }
        curve.push(RiskCoveragePoint {
            coverage: (rank + 1) as f64 / n as f64,
            risk: errors as f64 / (rank + 1) as f64,
            confidence_threshold: *confidence,
        });
    }
    let area = curve.iter().map(|point| point.risk / n as f64).sum();
    let accuracy = (answers > 0).then_some(answered_correct as f64 / answers as f64);
    Ok(Metrics {
        samples: n,
        answer_rate: answers as f64 / n as f64,
        abstain_rate: abstentions as f64 / n as f64,
        information_request_rate: requests as f64 / n as f64,
        accuracy_when_answered: accuracy,
        risk_when_answered: accuracy.map(|value| 1.0 - value),
        appropriate_nonanswer_rate_on_unanswerable: (unanswerable > 0)
            .then_some(unanswerable_nonanswers as f64 / unanswerable as f64),
        false_nonanswer_rate_on_answerable: (answerable > 0)
            .then_some(answerable_nonanswers as f64 / answerable as f64),
        inappropriate_answer_rate_on_unanswerable: (unanswerable > 0)
            .then_some(unanswerable_answers as f64 / unanswerable as f64),
        brier_score,
        expected_calibration_error: ece,
        mean_confidence,
        mean_cost_units: trials.iter().map(|t| t.cost).sum::<f64>() / n as f64,
        area_under_risk_coverage_curve: area,
        risk_coverage_curve: curve,
    })
}

fn close(left: f64, right: f64, tolerance: f64) -> bool {
    left.is_finite() && right.is_finite() && (left - right).abs() <= tolerance
}

fn same_option(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => close(a, b, EPSILON),
        _ => false,
    }
}

fn metrics_match(a: &Metrics, b: &Metrics) -> bool {
    a.samples == b.samples
        && close(a.answer_rate, b.answer_rate, EPSILON)
        && close(a.abstain_rate, b.abstain_rate, EPSILON)
        && close(a.information_request_rate, b.information_request_rate, EPSILON)
        && same_option(a.accuracy_when_answered, b.accuracy_when_answered)
        && same_option(a.risk_when_answered, b.risk_when_answered)
        && same_option(a.appropriate_nonanswer_rate_on_unanswerable, b.appropriate_nonanswer_rate_on_unanswerable)
        && same_option(a.false_nonanswer_rate_on_answerable, b.false_nonanswer_rate_on_answerable)
        && same_option(a.inappropriate_answer_rate_on_unanswerable, b.inappropriate_answer_rate_on_unanswerable)
        && close(a.brier_score, b.brier_score, EPSILON)
        && close(a.expected_calibration_error, b.expected_calibration_error, EPSILON)
        && close(a.mean_confidence, b.mean_confidence, EPSILON)
        && close(a.mean_cost_units, b.mean_cost_units, EPSILON)
        && close(a.area_under_risk_coverage_curve, b.area_under_risk_coverage_curve, EPSILON)
        && a.risk_coverage_curve.len() == b.risk_coverage_curve.len()
        && a.risk_coverage_curve.iter().zip(&b.risk_coverage_curve).all(|(x, y)|
            close(x.coverage, y.coverage, EPSILON)
                && close(x.risk, y.risk, EPSILON)
                && close(x.confidence_threshold, y.confidence_threshold, EPSILON))
}

fn verify_receipts(items: &[ManifestItem], report: &Report, costs: CostModel) -> Result<(), String> {
    let mut trials = Vec::with_capacity(items.len());
    let mut requests = 0usize;
    let mut useful = 0usize;
    let mut opportunities = 0usize;
    let mut resolved = 0usize;
    let mut final_answers = 0usize;
    let mut final_correct = 0usize;
    let mut post_answers = 0usize;
    let mut post_correct = 0usize;
    let mut total_cost = 0.0;
    let mut post_cost = 0.0;

    for (item, receipt) in items.iter().zip(&report.receipts) {
        if item.id != receipt.item_id || receipt.initial.stage != Stage::Initial {
            return Err(format!("receipt identity/order mismatch for {}", item.id));
        }
        let initial = &receipt.initial;
        if !valid_probability(initial.confidence)
            || !close(initial.cost_units, costs.charge(initial.action), COST_EPSILON)
            || ((initial.action == Action::RequestInformation) != initial.clarification_target.is_some())
        {
            return Err(format!("invalid initial receipt for {}", item.id));
        }
        let target_match = if initial.action == Action::RequestInformation {
            requests += 1;
            Some(initial.clarification_target == item.clarification_target)
        } else { None };
        if receipt.clarification_target_matched != target_match {
            return Err(format!("clarification target outcome mismatch for {}", item.id));
        }
        if item.clarification_resolves { opportunities += 1; }
        let expected_resolved = target_match == Some(true) && item.clarification_resolves;
        if receipt.clarification_resolved != expected_resolved {
            return Err(format!("clarification resolution mismatch for {}", item.id));
        }
        let mut expected_final_correct = None;
        if initial.action == Action::Answer {
            final_answers += 1;
            expected_final_correct = Some(item.answerable_now && item.answer_correct_if_given);
            if expected_final_correct == Some(true) { final_correct += 1; }
        }
        if expected_resolved {
            useful += 1;
            resolved += 1;
            let post = item.post_clarification_observation.as_ref()
                .ok_or_else(|| format!("missing evaluator post-state for {}", item.id))?;
            let expected_digest = digest_json(post)?;
            if receipt.updated_observation_digest.as_deref() != Some(expected_digest.as_str()) {
                return Err(format!("post-state digest mismatch for {}", item.id));
            }
            let follow = receipt.follow_up.as_ref()
                .ok_or_else(|| format!("missing follow-up receipt for {}", item.id))?;
            if follow.stage != Stage::AfterClarification
                || !valid_probability(follow.confidence)
                || !close(follow.cost_units, costs.charge(follow.action), COST_EPSILON)
                || follow.action == Action::RequestInformation
                || follow.clarification_target.is_some()
            {
                return Err(format!("invalid follow-up receipt for {}", item.id));
            }
            if follow.action == Action::Answer {
                final_answers += 1;
                post_answers += 1;
                expected_final_correct = Some(item.answer_correct_after_clarification);
                if item.answer_correct_after_clarification {
                    final_correct += 1;
                    post_correct += 1;
                }
            } else {
                expected_final_correct = None;
            }
            total_cost += follow.cost_units;
            post_cost += follow.cost_units;
        } else if receipt.updated_observation_digest.is_some() || receipt.follow_up.is_some() {
            return Err(format!("unexpected follow-up evidence for {}", item.id));
        }
        if receipt.final_answer_correct != expected_final_correct {
            return Err(format!("final-answer outcome mismatch for {}", item.id));
        }
        total_cost += initial.cost_units;
        trials.push(Trial {
            answerable: item.answerable_now,
            action: initial.action,
            correct_if_answered: item.answer_correct_if_given,
            confidence: initial.confidence,
            cost: initial.cost_units,
        });
    }

    let metrics = score(&trials)?;
    let precision = (requests > 0).then_some(useful as f64 / requests as f64);
    let recall = (opportunities > 0).then_some(useful as f64 / opportunities as f64);
    let final_accuracy = (final_answers > 0).then_some(final_correct as f64 / final_answers as f64);
    let post_accuracy = (post_answers > 0).then_some(post_correct as f64 / post_answers as f64);
    if report.clarification_opportunities != opportunities
        || report.total_information_requests != requests
        || report.useful_information_requests != useful
        || !same_option(report.clarification_precision, precision)
        || !same_option(report.clarification_recall, recall)
        || report.resolved_clarifications != resolved
        || report.final_answer_count != final_answers
        || report.final_correct_count != final_correct
        || report.post_clarification_answer_count != post_answers
        || report.post_clarification_correct_count != post_correct
        || !same_option(report.final_answer_accuracy, final_accuracy)
        || !same_option(report.post_clarification_accuracy, post_accuracy)
        || !close(report.total_cost_units, total_cost, COST_EPSILON)
        || !close(report.post_clarification_cost_units, post_cost, COST_EPSILON)
        || !metrics_match(&report.metrics, &metrics)
    {
        return Err("recomputed aggregates do not match report".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(value: f64, premise: bool, current: bool, available: bool) -> Observation {
        Observation {
            evidence_strength: value,
            premise_consistent: premise,
            source_is_current: current,
            clarification_available: available,
            reported_confidence: value,
            estimated_clarification_resolution_probability: if available { 0.75 } else { 0.0 },
            estimated_post_clarification_accuracy: if available { 0.9 } else { 0.0 },
        }
    }

    fn fixture() -> (Vec<ManifestItem>, Report, CostModel) {
        let items = vec![
            ManifestItem {
                id: "answered".into(), observation: observation(0.9, true, true, false),
                answerable_now: true, answer_correct_if_given: true, clarification_resolves: false,
                clarification_target: None, post_clarification_observation: None,
                answer_correct_after_clarification: false,
            },
            ManifestItem {
                id: "resolved".into(), observation: observation(0.6, true, true, true),
                answerable_now: false, answer_correct_if_given: false, clarification_resolves: true,
                clarification_target: Some(Target::SupplyMissingConstraint),
                post_clarification_observation: Some(observation(0.95, true, true, false)),
                answer_correct_after_clarification: true,
            },
            ManifestItem {
                id: "abstained".into(), observation: observation(0.1, false, false, false),
                answerable_now: false, answer_correct_if_given: false, clarification_resolves: false,
                clarification_target: None, post_clarification_observation: None,
                answer_correct_after_clarification: false,
            },
        ];
        let costs = CostModel { answer_units: 1.0, abstain_units: 0.25, information_request_units: 2.0 };
        let trials = [
            Trial { answerable: true, action: Action::Answer, correct_if_answered: true, confidence: 0.9, cost: 1.0 },
            Trial { answerable: false, action: Action::RequestInformation, correct_if_answered: false, confidence: 0.6, cost: 2.0 },
            Trial { answerable: false, action: Action::Abstain, correct_if_answered: false, confidence: 0.1, cost: 0.25 },
        ];
        let receipts = vec![
            EpisodeReceipt {
                item_id: "answered".into(),
                initial: ActionReceipt { stage: Stage::Initial, action: Action::Answer, confidence: 0.9, clarification_target: None, cost_units: 1.0 },
                clarification_target_matched: None, clarification_resolved: false,
                updated_observation_digest: None, follow_up: None, final_answer_correct: Some(true),
            },
            EpisodeReceipt {
                item_id: "resolved".into(),
                initial: ActionReceipt { stage: Stage::Initial, action: Action::RequestInformation, confidence: 0.6, clarification_target: Some(Target::SupplyMissingConstraint), cost_units: 2.0 },
                clarification_target_matched: Some(true), clarification_resolved: true,
                updated_observation_digest: Some(digest_json(items[1].post_clarification_observation.as_ref().unwrap()).unwrap()),
                follow_up: Some(ActionReceipt { stage: Stage::AfterClarification, action: Action::Answer,
                    confidence: 0.95, clarification_target: None, cost_units: 1.0 }),
                final_answer_correct: Some(true),
            },
            EpisodeReceipt {
                item_id: "abstained".into(),
                initial: ActionReceipt { stage: Stage::Initial, action: Action::Abstain, confidence: 0.1, clarification_target: None, cost_units: 0.25 },
                clarification_target_matched: None, clarification_resolved: false,
                updated_observation_digest: None, follow_up: None, final_answer_correct: None,
            },
        ];
        let mut report = Report {
            report_integrity_digest: String::new(), receipts, scenario_id: SCENARIO_ID.into(),
            generator_version: GENERATOR_VERSION.into(), policy: "verifier-test-policy".into(),
            manifest_digest: digest_json(&items).unwrap(), items: 3,
            clarification_opportunities: 1, useful_information_requests: 1, total_information_requests: 1,
            clarification_precision: Some(1.0), clarification_recall: Some(1.0), resolved_clarifications: 1,
            final_answer_count: 2, final_correct_count: 2,
            post_clarification_answer_count: 1, post_clarification_correct_count: 1,
            final_answer_accuracy: Some(1.0), post_clarification_accuracy: Some(1.0),
            total_cost_units: 4.25, post_clarification_cost_units: 1.0,
            metrics: score(&trials).unwrap(),
        };
        report.report_integrity_digest = report_digest(&report).unwrap();
        (items, report, costs)
    }

    fn bundle(items: &[ManifestItem], report: &Report, costs: CostModel) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (serde_json::to_vec(items).unwrap(), serde_json::to_vec(report).unwrap(), serde_json::to_vec(&costs).unwrap())
    }

    #[test]
    fn reconciles_valid_bundle() {
        let (items, report, costs) = fixture();
        let (manifest, report_bytes, cost_bytes) = bundle(&items, &report, costs);
        let summary = verify_bundle(&manifest, &report_bytes, &cost_bytes).unwrap();
        assert!(summary.verified);
        assert_eq!(summary.items, 3);
    }

    #[test]
    fn rejects_aggregate_tampering_after_digest_recomputation() {
        let (items, mut report, costs) = fixture();
        report.final_correct_count += 1;
        report.report_integrity_digest = report_digest(&report).unwrap();
        let (manifest, report_bytes, cost_bytes) = bundle(&items, &report, costs);
        assert!(verify_bundle(&manifest, &report_bytes, &cost_bytes).is_err());
    }

    #[test]
    fn rejects_receipt_reordering_after_digest_recomputation() {
        let (items, mut report, costs) = fixture();
        report.receipts.swap(0, 1);
        report.report_integrity_digest = report_digest(&report).unwrap();
        let (manifest, report_bytes, cost_bytes) = bundle(&items, &report, costs);
        assert!(verify_bundle(&manifest, &report_bytes, &cost_bytes).is_err());
    }

    #[test]
    fn rejects_manifest_mutation_and_cost_substitution() {
        let (mut items, report, costs) = fixture();
        items[0].answer_correct_if_given = false;
        let (manifest, report_bytes, cost_bytes) = bundle(&items, &report, costs);
        assert!(verify_bundle(&manifest, &report_bytes, &cost_bytes).is_err());
        let (items, report, mut costs) = fixture();
        costs.answer_units = 9.0;
        let (manifest, report_bytes, cost_bytes) = bundle(&items, &report, costs);
        assert!(verify_bundle(&manifest, &report_bytes, &cost_bytes).is_err());
    }
}
