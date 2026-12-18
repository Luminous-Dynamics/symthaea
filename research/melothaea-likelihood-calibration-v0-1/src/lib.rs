//! Held-out conditional likelihood calibration and achieved-EVSI evaluator.
//!
//! Normalization is a structural property, not a calibration certificate.
//! This crate scores forecasts against observed outcomes, keeps operational
//! strata separate, rejects source-master leakage, and compares predicted
//! EVSI with realized decision-loss reduction.
//!
//! It does not fit/authenticate a production model, acquire audio, validate
//! receipt authority, or prove that a hypothesis space is physically complete.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

const PROBABILITY_TOLERANCE: f64 = 1.0e-9;
const MAX_FORECASTS: usize = 100_000;
const MAX_TRIALS: usize = 100_000;
const MAX_OUTCOMES: usize = 64;
const MAX_STRATA: usize = 4_096;
const SHA256_HEX_LENGTH: usize = 64;
const LOGIT_EPSILON: f64 = 1.0e-12;

#[derive(Debug, Clone, PartialEq)]
pub struct OutcomeProbabilityV1 {
    pub outcome_id: String,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LikelihoodForecastV1 {
    pub sample_id: String,
    pub source_master_id: String,
    pub action_id: String,
    pub hypothesis_id: String,
    pub environment_stratum: String,
    pub outcomes: Vec<OutcomeProbabilityV1>,
    pub observed_outcome_id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecisionTrialV1 {
    pub sample_id: String,
    pub source_master_id: String,
    pub action_id: String,
    pub hypothesis_id: String,
    pub predicted_evsi: f64,
    pub baseline_realized_loss: f64,
    pub post_measurement_realized_loss: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActionOutcomeSpaceV1 {
    pub action_id: String,
    /// Authoritative, complete, sorted outcome vocabulary from the frozen action catalogue.
    pub outcome_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationRequestV1 {
    pub model_sha256: String,
    pub action_catalog_sha256: String,
    pub calibration_manifest_sha256: String,
    pub evaluation_manifest_sha256: String,
    pub calibration_source_master_ids: Vec<String>,
    pub action_outcome_spaces: Vec<ActionOutcomeSpaceV1>,
    pub minimum_stratum_samples: usize,
    pub top_label_ece_bins: usize,
    pub forecasts: Vec<LikelihoodForecastV1>,
    pub decision_trials: Vec<DecisionTrialV1>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationStatusV1 {
    Estimable,
    NotEstimable,
    ImpossibleObservedOutcome,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationMetricsV1 {
    pub sample_count: usize,
    pub status: CalibrationStatusV1,
    pub mean_negative_log_likelihood: Option<f64>,
    /// Mean sum_k (p_k - 1[y=k])^2; range [0,2].
    pub mean_multiclass_brier_score: Option<f64>,
    /// Fixed-width top-label ECE; not a classwise calibration metric.
    pub top_label_ece: Option<f64>,
    pub top_label_max_bin_error: Option<f64>,
    /// Logistic diagnostic: logit(P(correct)) = intercept + slope * logit(confidence).
    pub top_label_calibration_intercept: Option<f64>,
    pub top_label_calibration_slope: Option<f64>,
    pub impossible_observed_outcome_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct CalibrationStratumKeyV1 {
    pub action_id: String,
    pub hypothesis_id: String,
    pub environment_stratum: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationStratumV1 {
    pub key: CalibrationStratumKeyV1,
    pub metrics: CalibrationMetricsV1,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AchievedEvsiMetricsV1 {
    pub trial_count: usize,
    pub mean_predicted_evsi: Option<f64>,
    pub mean_achieved_loss_reduction: Option<f64>,
    pub predicted_minus_achieved_bias: Option<f64>,
    pub mean_absolute_predicted_achieved_error: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationReportV1 {
    pub schema_version: &'static str,
    pub model_sha256: String,
    pub action_catalog_sha256: String,
    pub calibration_manifest_sha256: String,
    pub evaluation_manifest_sha256: String,
    pub overall: CalibrationMetricsV1,
    pub strata: Vec<CalibrationStratumV1>,
    pub achieved_evsi: AchievedEvsiMetricsV1,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalibrationError {
    InvalidDigest(&'static str),
    InvalidRequest(&'static str),
    DuplicateIdentifier(&'static str),
    TooManyItems(&'static str),
    SourceMasterLeakage(String),
    InvalidProbability,
    ProbabilityNotNormalized,
    InvalidOutcomeSupport,
    UnknownObservedOutcome,
    InvalidLossOrEvsi,
    UnlinkedDecisionTrial,
    DecisionTrialSourceMismatch,
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDigest(field) => write!(f, "{field} must be lowercase SHA-256"),
            Self::InvalidRequest(reason) => write!(f, "invalid calibration request: {reason}"),
            Self::DuplicateIdentifier(field) => write!(f, "duplicate identifier: {field}"),
            Self::TooManyItems(field) => write!(f, "too many items: {field}"),
            Self::SourceMasterLeakage(id) => write!(f, "calibration/evaluation source-master overlap: {id}"),
            Self::InvalidProbability => write!(f, "probabilities must be finite and in [0,1]"),
            Self::ProbabilityNotNormalized => write!(f, "probabilities must sum to one without renormalization"),
            Self::InvalidOutcomeSupport => write!(f, "outcome support must be complete, unique and sorted per action"),
            Self::UnknownObservedOutcome => write!(f, "observed outcome is outside the declared support"),
            Self::InvalidLossOrEvsi => write!(f, "losses and predicted EVSI must be finite and non-negative"),
            Self::UnlinkedDecisionTrial => write!(f, "decision trial does not link to an evaluation forecast"),
            Self::DecisionTrialSourceMismatch => write!(f, "decision-trial source master differs from its forecast"),
        }
    }
}

impl Error for CalibrationError {}

fn valid_id(value: &str) -> bool {
    !value.trim().is_empty()
}

fn valid_sha256(value: &str) -> bool {
    value.len() == SHA256_HEX_LENGTH
        && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_digest(value: &str, field: &'static str) -> Result<(), CalibrationError> {
    if valid_sha256(value) { Ok(()) } else { Err(CalibrationError::InvalidDigest(field)) }
}

fn finite_nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn validate_request(request: &CalibrationRequestV1) -> Result<(), CalibrationError> {
    validate_digest(&request.model_sha256, "model_sha256")?;
    validate_digest(&request.action_catalog_sha256, "action_catalog_sha256")?;
    validate_digest(&request.calibration_manifest_sha256, "calibration_manifest_sha256")?;
    validate_digest(&request.evaluation_manifest_sha256, "evaluation_manifest_sha256")?;

    if request.forecasts.is_empty() {
        return Err(CalibrationError::InvalidRequest("at least one held-out forecast is required"));
    }
    if request.forecasts.len() > MAX_FORECASTS {
        return Err(CalibrationError::TooManyItems("forecasts"));
    }
    if request.decision_trials.len() > MAX_TRIALS {
        return Err(CalibrationError::TooManyItems("decision trials"));
    }
    if request.minimum_stratum_samples == 0 {
        return Err(CalibrationError::InvalidRequest("minimum_stratum_samples must be positive"));
    }
    if request.top_label_ece_bins == 0 || request.top_label_ece_bins > 100 {
        return Err(CalibrationError::InvalidRequest("top_label_ece_bins must be in 1..=100"));
    }

    let mut calibration_masters = BTreeSet::new();
    for master in &request.calibration_source_master_ids {
        if !valid_id(master) {
            return Err(CalibrationError::InvalidRequest("calibration source-master ID is empty"));
        }
        if !calibration_masters.insert(master.as_str()) {
            return Err(CalibrationError::DuplicateIdentifier("calibration source master"));
        }
    }

    if request.calibration_source_master_ids.is_empty() {
        return Err(CalibrationError::InvalidRequest("calibration source-master manifest must be non-empty"));
    }

    let mut forecast_keys_seen: BTreeSet<(&str, &str, &str)> = BTreeSet::new();
    let mut action_supports: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for action in &request.action_outcome_spaces {
        if !valid_id(&action.action_id) || action.outcome_ids.is_empty()
            || action.outcome_ids.len() > MAX_OUTCOMES
            || action.outcome_ids.iter().any(|id| !valid_id(id))
            || action.outcome_ids.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(CalibrationError::InvalidOutcomeSupport);
        }
        let values: Vec<&str> = action.outcome_ids.iter().map(String::as_str).collect();
        if action_supports.insert(action.action_id.as_str(), values).is_some() {
            return Err(CalibrationError::DuplicateIdentifier("action outcome space"));
        }
    }
    if action_supports.is_empty() {
        return Err(CalibrationError::InvalidRequest("action outcome catalogue must be non-empty"));
    }

    let mut seen_action_ids = BTreeSet::new();
    let mut strata = BTreeSet::new();
    let mut forecast_sources: BTreeMap<(&str, &str, &str), &str> = BTreeMap::new();

    for forecast in &request.forecasts {
        if !valid_id(&forecast.sample_id) || !valid_id(&forecast.source_master_id)
            || !valid_id(&forecast.action_id) || !valid_id(&forecast.hypothesis_id)
            || !valid_id(&forecast.environment_stratum)
        {
            return Err(CalibrationError::InvalidRequest("forecast identifiers must be non-empty"));
        }
        let forecast_key = (
            forecast.sample_id.as_str(),
            forecast.action_id.as_str(),
            forecast.hypothesis_id.as_str(),
        );
        if !forecast_keys_seen.insert(forecast_key) {
            return Err(CalibrationError::DuplicateIdentifier("sample/action/hypothesis forecast"));
        }
        if calibration_masters.contains(forecast.source_master_id.as_str()) {
            return Err(CalibrationError::SourceMasterLeakage(forecast.source_master_id.clone()));
        }
        if forecast.outcomes.is_empty() || forecast.outcomes.len() > MAX_OUTCOMES {
            return Err(CalibrationError::TooManyItems("outcome support"));
        }

        let mut ids = Vec::with_capacity(forecast.outcomes.len());
        let mut seen = BTreeSet::new();
        let mut probability_sum = 0.0f64;
        for outcome in &forecast.outcomes {
            if !valid_id(&outcome.outcome_id) || !seen.insert(outcome.outcome_id.as_str()) {
                return Err(CalibrationError::InvalidOutcomeSupport);
            }
            if !outcome.probability.is_finite() || !(0.0..=1.0).contains(&outcome.probability) {
                return Err(CalibrationError::InvalidProbability);
            }
            probability_sum += outcome.probability;
            if !probability_sum.is_finite() {
                return Err(CalibrationError::InvalidProbability);
            }
            ids.push(outcome.outcome_id.as_str());
        }
        if ids.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(CalibrationError::InvalidOutcomeSupport);
        }
        if (probability_sum - 1.0).abs() > PROBABILITY_TOLERANCE {
            return Err(CalibrationError::ProbabilityNotNormalized);
        }
        if !ids.iter().any(|id| *id == forecast.observed_outcome_id) {
            return Err(CalibrationError::UnknownObservedOutcome);
        }

        let Some(expected) = action_supports.get(forecast.action_id.as_str()) else {
            return Err(CalibrationError::InvalidOutcomeSupport);
        };
        if expected.as_slice() != ids.as_slice() {
            return Err(CalibrationError::InvalidOutcomeSupport);
        }
        seen_action_ids.insert(forecast.action_id.as_str());

        let key = (forecast.sample_id.as_str(), forecast.action_id.as_str(), forecast.hypothesis_id.as_str());
        forecast_sources.insert(key, forecast.source_master_id.as_str());
        strata.insert(CalibrationStratumKeyV1 {
            action_id: forecast.action_id.clone(),
            hypothesis_id: forecast.hypothesis_id.clone(),
            environment_stratum: forecast.environment_stratum.clone(),
        });
    }

    if seen_action_ids.len() != action_supports.len() {
        return Err(CalibrationError::InvalidOutcomeSupport);
    }
    if strata.len() > MAX_STRATA {
        return Err(CalibrationError::TooManyItems("calibration strata"));
    }

    let mut trial_keys = BTreeSet::new();
    for trial in &request.decision_trials {
        if !valid_id(&trial.sample_id) || !valid_id(&trial.source_master_id)
            || !valid_id(&trial.action_id) || !valid_id(&trial.hypothesis_id)
        {
            return Err(CalibrationError::InvalidRequest("decision-trial identifiers must be non-empty"));
        }
        if calibration_masters.contains(trial.source_master_id.as_str()) {
            return Err(CalibrationError::SourceMasterLeakage(trial.source_master_id.clone()));
        }
        let key = (trial.sample_id.as_str(), trial.action_id.as_str(), trial.hypothesis_id.as_str());
        let Some(source_master) = forecast_sources.get(&key) else {
            return Err(CalibrationError::UnlinkedDecisionTrial);
        };
        if *source_master != trial.source_master_id {
            return Err(CalibrationError::DecisionTrialSourceMismatch);
        }
        if !trial_keys.insert(key) {
            return Err(CalibrationError::DuplicateIdentifier("decision trial"));
        }
        if !finite_nonnegative(trial.predicted_evsi)
            || !finite_nonnegative(trial.baseline_realized_loss)
            || !finite_nonnegative(trial.post_measurement_realized_loss)
        {
            return Err(CalibrationError::InvalidLossOrEvsi);
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct TopLabelDatum {
    confidence: f64,
    correct: bool,
}

fn metrics(rows: &[&LikelihoodForecastV1], bins: usize, minimum_samples: usize) -> CalibrationMetricsV1 {
    let count = rows.len();
    if count < minimum_samples {
        return CalibrationMetricsV1 {
            sample_count: count,
            status: CalibrationStatusV1::NotEstimable,
            mean_negative_log_likelihood: None,
            mean_multiclass_brier_score: None,
            top_label_ece: None,
            top_label_max_bin_error: None,
            top_label_calibration_intercept: None,
            top_label_calibration_slope: None,
            impossible_observed_outcome_count: 0,
        };
    }

    let mut nll_total = 0.0f64;
    let mut impossible_count = 0usize;
    let mut brier_total = 0.0f64;
    let mut top_label = Vec::with_capacity(count);
    for row in rows {
        let mut predicted_index = 0usize;
        for index in 1..row.outcomes.len() {
            if row.outcomes[index].probability > row.outcomes[predicted_index].probability {
                predicted_index = index;
            }
        }
        let mut row_brier = 0.0f64;
        let mut observed_probability = None;
        for outcome in &row.outcomes {
            let target = if outcome.outcome_id == row.observed_outcome_id { 1.0 } else { 0.0 };
            let delta = outcome.probability - target;
            row_brier += delta * delta;
            if target == 1.0 { observed_probability = Some(outcome.probability); }
        }
        brier_total += row_brier;
        match observed_probability {
            Some(0.0) | None => impossible_count += 1,
            Some(probability) => nll_total -= probability.ln(),
        }
        top_label.push(TopLabelDatum {
            confidence: row.outcomes[predicted_index].probability,
            correct: row.outcomes[predicted_index].outcome_id == row.observed_outcome_id,
        });
    }

    let mut bin_count = vec![0usize; bins];
    let mut confidence_sum = vec![0.0f64; bins];
    let mut correct_sum = vec![0.0f64; bins];
    for datum in &top_label {
        let bin = ((datum.confidence * bins as f64).floor() as usize).min(bins - 1);
        bin_count[bin] += 1;
        confidence_sum[bin] += datum.confidence;
        correct_sum[bin] += if datum.correct { 1.0 } else { 0.0 };
    }

    let mut ece = 0.0f64;
    let mut max_error = 0.0f64;
    for index in 0..bins {
        if bin_count[index] > 0 {
            let n = bin_count[index] as f64;
            let error = (confidence_sum[index] / n - correct_sum[index] / n).abs();
            ece += n / count as f64 * error;
            max_error = max_error.max(error);
        }
    }

    let fit = top_label_calibration_fit(&top_label);
    CalibrationMetricsV1 {
        sample_count: count,
        status: if impossible_count > 0 { CalibrationStatusV1::ImpossibleObservedOutcome } else { CalibrationStatusV1::Estimable },
        mean_negative_log_likelihood: if impossible_count == 0 { Some(nll_total / count as f64) } else { None },
        mean_multiclass_brier_score: Some(brier_total / count as f64),
        top_label_ece: Some(ece),
        top_label_max_bin_error: Some(max_error),
        top_label_calibration_intercept: fit.map(|x| x.0),
        top_label_calibration_slope: fit.map(|x| x.1),
        impossible_observed_outcome_count: impossible_count,
    }
}

/// Diagnostic fit over top-label correctness, not a recalibration operation.
fn top_label_calibration_fit(data: &[TopLabelDatum]) -> Option<(f64, f64)> {
    if data.len() < 20 || data.iter().all(|x| x.correct) || data.iter().all(|x| !x.correct) {
        return None;
    }
    let logit = |p: f64| {
        let value = p.clamp(LOGIT_EPSILON, 1.0 - LOGIT_EPSILON);
        (value / (1.0 - value)).ln()
    };
    let features: Vec<(f64, f64)> = data.iter()
        .map(|x| (logit(x.confidence), if x.correct { 1.0 } else { 0.0 }))
        .collect();
    let (mut intercept, mut slope) = (0.0f64, 1.0f64);
    for _ in 0..50 {
        let (mut g0, mut g1, mut h00, mut h01, mut h11) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (x, y) in &features {
            let z = intercept + slope * x;
            let q = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let exp_z = z.exp();
                exp_z / (1.0 + exp_z)
            };
            let weight = (q * (1.0 - q)).max(1.0e-12);
            let residual = y - q;
            g0 += residual;
            g1 += residual * x;
            h00 += weight;
            h01 += weight * x;
            h11 += weight * x * x;
        }
        let determinant = h00 * h11 - h01 * h01;
        if !determinant.is_finite() || determinant <= 1.0e-14 { return None; }
        let d0 = (g0 * h11 - g1 * h01) / determinant;
        let d1 = (g1 * h00 - g0 * h01) / determinant;
        intercept += d0;
        slope += d1;
        if !intercept.is_finite() || !slope.is_finite() || intercept.abs() > 50.0 || slope.abs() > 50.0 {
            return None;
        }
        if d0.abs().max(d1.abs()) < 1.0e-8 { return Some((intercept, slope)); }
    }
    None
}

fn achieved_evsi(trials: &[DecisionTrialV1]) -> AchievedEvsiMetricsV1 {
    if trials.is_empty() {
        return AchievedEvsiMetricsV1 {
            trial_count: 0,
            mean_predicted_evsi: None,
            mean_achieved_loss_reduction: None,
            predicted_minus_achieved_bias: None,
            mean_absolute_predicted_achieved_error: None,
        };
    }
    let mut ordered_trials: Vec<&DecisionTrialV1> = trials.iter().collect();
    ordered_trials.sort_by(|left, right| {
        (&left.sample_id, &left.action_id, &left.hypothesis_id)
            .cmp(&(&right.sample_id, &right.action_id, &right.hypothesis_id))
    });
    let mut predicted = 0.0f64;
    let mut achieved = 0.0f64;
    let mut absolute_error = 0.0f64;
    for trial in ordered_trials {
        let realized = trial.baseline_realized_loss - trial.post_measurement_realized_loss;
        predicted += trial.predicted_evsi;
        achieved += realized;
        absolute_error += (trial.predicted_evsi - realized).abs();
    }
    let n = trials.len() as f64;
    let predicted_mean = predicted / n;
    let achieved_mean = achieved / n;
    AchievedEvsiMetricsV1 {
        trial_count: trials.len(),
        mean_predicted_evsi: Some(predicted_mean),
        mean_achieved_loss_reduction: Some(achieved_mean),
        predicted_minus_achieved_bias: Some(predicted_mean - achieved_mean),
        mean_absolute_predicted_achieved_error: Some(absolute_error / n),
    }
}

/// Score held-out conditional forecasts and optional paired decision trials.
pub fn evaluate_likelihood_calibration(
    request: &CalibrationRequestV1,
) -> Result<CalibrationReportV1, CalibrationError> {
    validate_request(request)?;
    let mut all_rows: Vec<&LikelihoodForecastV1> = request.forecasts.iter().collect();
    all_rows.sort_by(|left, right| {
        (&left.sample_id, &left.action_id, &left.hypothesis_id, &left.environment_stratum)
            .cmp(&(&right.sample_id, &right.action_id, &right.hypothesis_id, &right.environment_stratum))
    });
    let overall = metrics(&all_rows, request.top_label_ece_bins, 1);

    let mut grouped: BTreeMap<CalibrationStratumKeyV1, Vec<&LikelihoodForecastV1>> = BTreeMap::new();
    for row in &request.forecasts {
        grouped.entry(CalibrationStratumKeyV1 {
            action_id: row.action_id.clone(),
            hypothesis_id: row.hypothesis_id.clone(),
            environment_stratum: row.environment_stratum.clone(),
        }).or_default().push(row);
    }
    let strata = grouped.into_iter().map(|(key, mut rows)| {
        rows.sort_by(|left, right| left.sample_id.cmp(&right.sample_id));
        CalibrationStratumV1 {
            key,
            metrics: metrics(&rows, request.top_label_ece_bins, request.minimum_stratum_samples),
        }
    }).collect();

    Ok(CalibrationReportV1 {
        schema_version: "mel-hear-020-likelihood-calibration-v0.1",
        model_sha256: request.model_sha256.clone(),
        action_catalog_sha256: request.action_catalog_sha256.clone(),
        calibration_manifest_sha256: request.calibration_manifest_sha256.clone(),
        evaluation_manifest_sha256: request.evaluation_manifest_sha256.clone(),
        overall,
        strata,
        achieved_evsi: achieved_evsi(&request.decision_trials),
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ActionOutcomeSpaceV1, CalibrationError, CalibrationRequestV1, CalibrationStatusV1,
        DecisionTrialV1, LikelihoodForecastV1, OutcomeProbabilityV1,
        evaluate_likelihood_calibration,
    };

    const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    fn row(sample: &str, master: &str, action: &str, hypothesis: &str, environment: &str,
        p_positive: f64, observed: &str) -> LikelihoodForecastV1 {
        LikelihoodForecastV1 {
            sample_id: sample.to_owned(),
            source_master_id: master.to_owned(),
            action_id: action.to_owned(),
            hypothesis_id: hypothesis.to_owned(),
            environment_stratum: environment.to_owned(),
            outcomes: vec![
                OutcomeProbabilityV1 { outcome_id: "negative".to_owned(), probability: 1.0 - p_positive },
                OutcomeProbabilityV1 { outcome_id: "positive".to_owned(), probability: p_positive },
            ],
            observed_outcome_id: observed.to_owned(),
        }
    }

    fn request(forecasts: Vec<LikelihoodForecastV1>) -> CalibrationRequestV1 {
        CalibrationRequestV1 {
            model_sha256: A.to_owned(),
            action_catalog_sha256: B.to_owned(),
            calibration_manifest_sha256: A.to_owned(),
            evaluation_manifest_sha256: B.to_owned(),
            calibration_source_master_ids: vec!["training-master".to_owned()],
            action_outcome_spaces: vec![ActionOutcomeSpaceV1 {
                action_id: "window".to_owned(),
                outcome_ids: vec!["negative".to_owned(), "positive".to_owned()],
            }],
            minimum_stratum_samples: 2,
            top_label_ece_bins: 5,
            forecasts,
            decision_trials: Vec::new(),
        }
    }

    #[test]
    fn proper_scores_are_known_for_a_binary_forecast() {
        let input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
            row("s2", "m2", "window", "event", "room-a", 0.2, "negative"),
        ]);
        let report = evaluate_likelihood_calibration(&input).unwrap();
        assert!(report.overall.mean_negative_log_likelihood.unwrap() > 0.0);
        assert!((report.overall.mean_multiclass_brier_score.unwrap() - 0.08).abs() < 1.0e-12);
    }

    #[test]
    fn normalized_but_wrong_forecasts_receive_poor_proper_scores() {
        let input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.99, "negative"),
            row("s2", "m2", "window", "event", "room-a", 0.99, "negative"),
        ]);
        let report = evaluate_likelihood_calibration(&input).unwrap();
        assert!(report.overall.mean_negative_log_likelihood.unwrap() > 4.0);
        assert!(report.overall.mean_multiclass_brier_score.unwrap() > 0.9);
        assert_eq!(report.overall.status, CalibrationStatusV1::Estimable);
    }

    #[test]
    fn impossible_observed_outcome_is_not_clipped() {
        let input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.0, "positive"),
        ]);
        let report = evaluate_likelihood_calibration(&input).unwrap();
        assert_eq!(report.overall.status, CalibrationStatusV1::ImpossibleObservedOutcome);
        assert_eq!(report.overall.impossible_observed_outcome_count, 1);
        assert_eq!(report.overall.mean_negative_log_likelihood, None);
    }

    #[test]
    fn source_master_overlap_rejects_even_when_clip_id_differs() {
        let input = request(vec![
            row("derived-crop", "training-master", "window", "event", "room-a", 0.8, "positive"),
        ]);
        assert_eq!(evaluate_likelihood_calibration(&input),
            Err(CalibrationError::SourceMasterLeakage("training-master".to_owned())));
    }

    #[test]
    fn probability_mass_is_not_renormalized() {
        let mut input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
        ]);
        input.forecasts[0].outcomes[0].probability = 0.1;
        input.forecasts[0].outcomes[1].probability = 0.8;
        assert_eq!(evaluate_likelihood_calibration(&input), Err(CalibrationError::ProbabilityNotNormalized));
    }

    #[test]
    fn missing_observed_outcome_support_rejects() {
        let mut input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
        ]);
        input.forecasts[0].outcomes.pop();
        assert_eq!(evaluate_likelihood_calibration(&input), Err(CalibrationError::InvalidOutcomeSupport));
    }

    #[test]
    fn outcome_vocabulary_must_be_stable_for_each_action() {
        let mut changed = row("s2", "m2", "window", "event", "room-a", 0.2, "negative");
        changed.outcomes[1].outcome_id = "other".to_owned();
        let input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
            changed,
        ]);
        assert_eq!(evaluate_likelihood_calibration(&input), Err(CalibrationError::InvalidOutcomeSupport));
    }

    #[test]
    fn duplicate_forecast_keys_reject() {
        let input = request(vec![
            row("same", "m1", "window", "h", "room-a", 0.8, "positive"),
            row("same", "m2", "window", "h", "room-a", 0.2, "negative"),
        ]);
        assert_eq!(evaluate_likelihood_calibration(&input),
            Err(CalibrationError::DuplicateIdentifier("sample/action/hypothesis forecast")));
    }

    #[test]
    fn one_source_sample_can_be_forecast_under_multiple_actions() {
        let mut input = request(vec![
            row("same", "m1", "window", "h", "room-a", 0.8, "positive"),
            row("same", "m1", "stereo", "h", "room-a", 0.7, "positive"),
        ]);
        input.action_outcome_spaces.push(super::ActionOutcomeSpaceV1 {
            action_id: "stereo".to_owned(),
            outcome_ids: vec!["negative".to_owned(), "positive".to_owned()],
        });
        let report = evaluate_likelihood_calibration(&input).unwrap();
        assert_eq!(report.overall.sample_count, 2);
    }

    #[test]
    fn underpowered_strata_are_not_estimable() {
        let input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
            row("s2", "m2", "window", "event", "room-b", 0.2, "negative"),
        ]);
        let report = evaluate_likelihood_calibration(&input).unwrap();
        assert_eq!(report.strata.len(), 2);
        assert!(report.strata.iter().all(|x| x.metrics.status == CalibrationStatusV1::NotEstimable));
        assert!(report.strata.iter().all(|x| x.metrics.top_label_ece.is_none()));
    }

    #[test]
    fn fixed_bin_top_label_ece_detects_overconfidence() {
        let input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.99, "negative"),
            row("s2", "m2", "window", "event", "room-a", 0.99, "negative"),
        ]);
        let report = evaluate_likelihood_calibration(&input).unwrap();
        assert!(report.overall.top_label_ece.unwrap() > 0.4);
    }

    #[test]
    fn logistic_fit_is_withheld_for_small_samples() {
        let input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
            row("s2", "m2", "window", "event", "room-a", 0.2, "negative"),
        ]);
        let report = evaluate_likelihood_calibration(&input).unwrap();
        assert_eq!(report.overall.top_label_calibration_intercept, None);
        assert_eq!(report.overall.top_label_calibration_slope, None);
    }

    #[test]
    fn achieved_evsi_can_be_negative_and_is_kept_separate() {
        let mut input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
            row("s2", "m2", "window", "event", "room-a", 0.2, "negative"),
        ]);
        input.decision_trials = vec![
            DecisionTrialV1 {
                sample_id: "s1".to_owned(), source_master_id: "m1".to_owned(),
                action_id: "window".to_owned(), hypothesis_id: "event".to_owned(),
                predicted_evsi: 0.2, baseline_realized_loss: 1.0, post_measurement_realized_loss: 0.0,
            },
            DecisionTrialV1 {
                sample_id: "s2".to_owned(), source_master_id: "m2".to_owned(),
                action_id: "window".to_owned(), hypothesis_id: "event".to_owned(),
                predicted_evsi: 0.2, baseline_realized_loss: 0.0, post_measurement_realized_loss: 1.0,
            },
        ];
        let report = evaluate_likelihood_calibration(&input).unwrap();
        assert!((report.achieved_evsi.mean_predicted_evsi.unwrap() - 0.2).abs() < 1.0e-12);
        assert!(report.achieved_evsi.mean_achieved_loss_reduction.unwrap().abs() < 1.0e-12);
        assert!((report.achieved_evsi.predicted_minus_achieved_bias.unwrap() - 0.2).abs() < 1.0e-12);
    }

    #[test]
    fn decision_trials_must_link_to_the_same_source_forecast() {
        let mut input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
        ]);
        input.decision_trials.push(DecisionTrialV1 {
            sample_id: "s1".to_owned(), source_master_id: "different-master".to_owned(),
            action_id: "window".to_owned(), hypothesis_id: "event".to_owned(),
            predicted_evsi: 0.1, baseline_realized_loss: 0.5, post_measurement_realized_loss: 0.2,
        });
        assert_eq!(evaluate_likelihood_calibration(&input), Err(CalibrationError::DecisionTrialSourceMismatch));
    }

    #[test]
    fn decision_trials_must_link_to_an_existing_forecast() {
        let mut input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
        ]);
        input.decision_trials.push(DecisionTrialV1 {
            sample_id: "missing".to_owned(), source_master_id: "m2".to_owned(),
            action_id: "window".to_owned(), hypothesis_id: "event".to_owned(),
            predicted_evsi: 0.1, baseline_realized_loss: 0.5, post_measurement_realized_loss: 0.2,
        });
        assert_eq!(evaluate_likelihood_calibration(&input), Err(CalibrationError::UnlinkedDecisionTrial));
    }

    #[test]
    fn invalid_digest_rejects() {
        let mut input = request(vec![
            row("s1", "m1", "window", "event", "room-a", 0.8, "positive"),
        ]);
        input.model_sha256 = "bad".to_owned();
        assert_eq!(evaluate_likelihood_calibration(&input), Err(CalibrationError::InvalidDigest("model_sha256")));
    }
}
